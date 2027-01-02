"""Budget-capped Frozen Top-Down Hierarchical Knowledge Catalog for Layer 2.

Renders a deterministic two-level overview (space -> topic bucket -> top pages)
from ``KnowledgeRepository.count_catalog_topics`` (exact unbounded ``GROUP BY``
counts across all visible active non-saved-ask pages) and
``KnowledgeRepository.list_catalog_entries`` (deterministic non-recency SQL
ordering). Stored snapshot fingerprints intentionally cover only rendered
metadata ``(reference, topic_path, title, summary_sha256, sensitive)`` plus exact topic
counts — never ``revision`` or ``updated_at_utc`` — so body-only page edits
keep the frozen Layer-2 snapshot byte-identical with zero ``<kb_delta>`` noise.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Optional

from custom_agents.turn_provenance import neutralize_fence_tags, wrap_knowledge_catalog_block
from custom_messages.records.knowledge import KnowledgeCatalogEntry
from ua_kernel.knowledge.vocabulary import KnowledgeSpace
from ua_kernel.memory_sensitivity import SENSITIVE_LABEL

DEFAULT_KB_CATALOG_TOKEN_BUDGET = 4_000
MIN_KB_CATALOG_TOKEN_BUDGET = 2_000
MAX_KB_CATALOG_TOKEN_BUDGET = 6_000
SMALL_MODEL_WINDOW_THRESHOLD_TOKENS = 65_536
DEFAULT_KB_CATALOG_MAX_EXPANDED_PAGES = 120
DEFAULT_KB_CATALOG_MAX_SUMMARY_CHARS = 140

TokenEstimator = Callable[[str], int]


def _default_estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, len(text) // 4)


def _single_line(text: str) -> str:
    return " ".join(part.strip() for part in str(text or "").splitlines() if part.strip())


def _compact_summary(summary: str, *, max_chars: int) -> str:
    clean = _single_line(neutralize_fence_tags(summary))
    if not clean:
        return ""
    if max_chars > 3 and len(clean) > max_chars:
        return clean[: max_chars - 3].rstrip() + "..."
    return clean[:max_chars]


def _summary_sha256(rendered_summary: str) -> str:
    if not rendered_summary:
        return ""
    return hashlib.sha256(rendered_summary.encode("utf-8")).hexdigest()


def _space_sort_rank(space: str) -> int:
    return 0 if space == KnowledgeSpace.PERSONAL.value else 1


def _topic_display_label(space: str, topic_path: str) -> str:
    if topic_path:
        return topic_path
    return f"{space} (uncategorized)"


def topic_label(space: str, topic_path: str, *, sensitive: bool) -> str:
    """A topic as the prompt names it, marked when it holds a sensitive personal page."""

    return f"{SENSITIVE_LABEL} {topic_path}" if sensitive and topic_path else _topic_display_label(space, topic_path)


def _format_page_line(entry: KnowledgeCatalogEntry, *, max_summary_chars: int) -> tuple[str, str, str]:
    """Return ``(rendered_line, compact_summary, summary_sha256)`` without revision or timestamp."""

    reference = f"{entry.space.value}/{entry.slug}"
    title = _single_line(neutralize_fence_tags(entry.title)) or entry.slug
    compact_sum = _compact_summary(entry.summary, max_chars=max_summary_chars)
    sum_sha = _summary_sha256(compact_sum)
    # A personal page others in a group chat must not hear about, unreviewed ones included.
    mark = f"{SENSITIVE_LABEL} " if entry.sensitive else ""
    if compact_sum:
        line = f"  - {reference} — {mark}{title}: {compact_sum}"
    else:
        line = f"  - {reference} — {mark}{title}"
    return line, compact_sum, sum_sha


@dataclass(frozen=True)
class KnowledgeCatalogConfig:
    """Budget and expansion knobs for the Layer-2 Hierarchical Knowledge Catalog."""

    enabled: bool = True
    token_budget: int = DEFAULT_KB_CATALOG_TOKEN_BUDGET
    max_expanded_pages: int = DEFAULT_KB_CATALOG_MAX_EXPANDED_PAGES
    max_summary_chars: int = DEFAULT_KB_CATALOG_MAX_SUMMARY_CHARS

    def effective_token_budget(self, context_window_tokens: Optional[int] = None) -> int:
        base = max(MIN_KB_CATALOG_TOKEN_BUDGET, min(int(self.token_budget), MAX_KB_CATALOG_TOKEN_BUDGET))
        if context_window_tokens is None or int(context_window_tokens) <= 0:
            return base
        window = int(context_window_tokens)
        if window <= SMALL_MODEL_WINDOW_THRESHOLD_TOKENS:
            return min(base, max(400, min(MIN_KB_CATALOG_TOKEN_BUDGET, window // 12)))
        return base

    @classmethod
    def from_raw(cls, raw: object) -> KnowledgeCatalogConfig:
        if isinstance(raw, cls):
            return raw
        if not isinstance(raw, Mapping):
            return cls()
        return cls(
            enabled=bool(raw.get("enabled", True)),
            token_budget=int(raw.get("token_budget", DEFAULT_KB_CATALOG_TOKEN_BUDGET)),
            max_expanded_pages=max(1, int(raw.get("max_expanded_pages", DEFAULT_KB_CATALOG_MAX_EXPANDED_PAGES))),
            max_summary_chars=max(20, int(raw.get("max_summary_chars", DEFAULT_KB_CATALOG_MAX_SUMMARY_CHARS))),
        )


def build_knowledge_catalog_snapshot(
    *,
    topic_counts: Sequence[tuple[str, str, int, bool]],
    entries: Sequence[KnowledgeCatalogEntry],
    config: Optional[KnowledgeCatalogConfig] = None,
    context_window_tokens: Optional[int] = None,
    estimate_tokens_fn: Optional[TokenEstimator] = None,
) -> dict[str, Any]:
    """Build a deterministic, budget-capped Layer-2 catalog snapshot payload.

    Returns a canonical dict suitable for embedding under
    ``snapshot_doc["kb_catalog"]``:
    - ``total_pages``: exact sum of ``topic_counts`` across all visible active pages;
    - ``topic_counts``: sorted list of ``{"space", "topic_path", "count", "sensitive"}``;
    - ``expanded_pages``: deterministic list of rendered page dicts containing
      ``page_id``, ``reference``, ``space``, ``topic_path``, ``title``,
      ``summary_sha256``, and ``line`` (no ``revision`` or ``updated_at_utc``);
    - ``rendered_text``: budget-capped ``<knowledge_catalog read_only="true">``
      block (empty string when ``total_pages == 0``).
    """

    cfg = config or KnowledgeCatalogConfig()
    estimator = estimate_tokens_fn or _default_estimate_tokens
    budget = cfg.effective_token_budget(context_window_tokens)

    normalized_counts: list[dict[str, Any]] = []
    for raw_space, raw_topic, raw_count, holds_sensitive in topic_counts:
        count = int(raw_count)
        if count <= 0:
            continue
        space = str(raw_space or "").strip().lower()
        topic = str(raw_topic or "").strip()
        # A topic's name can tell what its sensitive pages are about; "uncategorized" tells nothing.
        normalized_counts.append(
            {"space": space, "topic_path": topic, "count": count, "sensitive": bool(holds_sensitive and topic)}
        )
    normalized_counts.sort(key=lambda item: (_space_sort_rank(item["space"]), item["topic_path"]))

    total_pages = sum(item["count"] for item in normalized_counts)
    if total_pages == 0:
        return {
            "total_pages": 0,
            "topic_counts": [],
            "expanded_pages": [],
            "rendered_text": "",
        }

    # Index candidate entries by (space, topic_path), preserving the repository's
    # deterministic non-recency ordering within each bucket.
    entries_by_bucket: dict[tuple[str, str], list[KnowledgeCatalogEntry]] = {}
    for entry in entries:
        bucket = (entry.space.value, str(entry.topic_path or "").strip())
        entries_by_bucket.setdefault(bucket, []).append(entry)

    # Reserve overhead for outer wrapper, header, and space headings.
    header_lines = [
        "## Knowledge Catalog",
        'Browse topics below. Use knowledge_search(query="...", topic_path="...") or knowledge_read(page="...") for full page text.',
    ]
    wrapper_overhead_tokens = estimator(wrap_knowledge_catalog_block("\n".join(header_lines))) + 32
    remaining_tokens = max(0, budget - wrapper_overhead_tokens)

    # Pass 1: Include a strict sorted prefix of topic headers within the budget.
    # Stop at the first topic that would overflow once at least one topic is shown,
    # count it and every later topic into the overflow summary line, and reserve
    # that line's exact token cost before Pass 2 expands individual pages.
    shown_buckets: list[dict[str, Any]] = []
    overflow_line = ""
    spaces_seen: set[str] = set()
    for idx, item in enumerate(normalized_counts):
        space = item["space"]
        topic = item["topic_path"]
        count = item["count"]
        extra_cost = 0
        if space not in spaces_seen:
            extra_cost += estimator(f"\n### {space.title()} Knowledge (9999 pages)") + 2
        label = topic_label(space, topic, sensitive=item["sensitive"])
        unit = "page" if count == 1 else "pages"
        topic_line = f"- {label} ({count} {unit})"
        line_cost = estimator(topic_line) + 1
        has_more_after = (idx + 1) < len(normalized_counts)
        if has_more_after:
            rem_topics = len(normalized_counts) - (idx + 1)
            rem_pages = sum(other["count"] for other in normalized_counts[idx + 1 :])
            t_word = "topic" if rem_topics == 1 else "topics"
            p_word = "page" if rem_pages == 1 else "pages"
            candidate_overflow = (
                f'- ... and {rem_topics} more {t_word} ({rem_pages} {p_word}); '
                'use knowledge_search(query="...") to browse.'
            )
            overflow_reserve = estimator(candidate_overflow) + 1
        else:
            overflow_reserve = 0
        if shown_buckets and (extra_cost + line_cost + overflow_reserve) > remaining_tokens:
            omitted_topics_count = len(normalized_counts) - idx
            omitted_pages_count = sum(other["count"] for other in normalized_counts[idx:])
            topic_word = "topic" if omitted_topics_count == 1 else "topics"
            page_word = "page" if omitted_pages_count == 1 else "pages"
            overflow_line = (
                f'- ... and {omitted_topics_count} more {topic_word} ({omitted_pages_count} {page_word}); '
                'use knowledge_search(query="...") to browse.'
            )
            remaining_tokens = max(0, remaining_tokens - (estimator(overflow_line) + 1))
            break
        spaces_seen.add(space)
        shown_buckets.append(item)
        remaining_tokens = max(0, remaining_tokens - extra_cost - line_cost)

    # Pass 2: Distribute remaining token budget across shown topics in
    # deterministic round-robin order so every visible topic gets top pages shown.
    expanded_by_bucket: dict[tuple[str, str], list[dict[str, Any]]] = {
        (item["space"], item["topic_path"]): [] for item in shown_buckets
    }
    total_expanded = 0
    max_expanded = max(1, int(cfg.max_expanded_pages))
    round_index = 0
    while remaining_tokens > 0 and total_expanded < max_expanded:
        progressed = False
        for item in shown_buckets:
            if total_expanded >= max_expanded or remaining_tokens <= 0:
                break
            bucket_key = (item["space"], item["topic_path"])
            candidates = entries_by_bucket.get(bucket_key) or []
            if round_index >= len(candidates):
                continue
            entry = candidates[round_index]
            line, _compact_sum, sum_sha = _format_page_line(
                entry, max_summary_chars=cfg.max_summary_chars
            )
            cost = estimator(line) + 1
            if cost > remaining_tokens:
                continue
            expanded_by_bucket[bucket_key].append(
                {
                    "page_id": str(entry.page_id),
                    "reference": f"{entry.space.value}/{entry.slug}",
                    "space": entry.space.value,
                    "topic_path": str(entry.topic_path or "").strip(),
                    "title": _single_line(neutralize_fence_tags(entry.title)) or entry.slug,
                    "summary_sha256": sum_sha,
                    "line": line,
                    "sensitive": entry.sensitive,
                }
            )
            remaining_tokens = max(0, remaining_tokens - cost)
            total_expanded += 1
            progressed = True
        if not progressed:
            break
        round_index += 1

    # Assemble deterministic rendered markdown body grouped by space -> topic.
    body_lines: list[str] = list(header_lines)
    ordered_expanded: list[dict[str, Any]] = []
    totals_by_space: dict[str, int] = {}
    for item in normalized_counts:
        totals_by_space[item["space"]] = totals_by_space.get(item["space"], 0) + item["count"]

    current_space: Optional[str] = None
    for item in shown_buckets:
        space = item["space"]
        topic = item["topic_path"]
        count = item["count"]
        if space != current_space:
            current_space = space
            space_total = totals_by_space.get(space, 0)
            space_unit = "page" if space_total == 1 else "pages"
            space_heading = "Personal Knowledge" if space == KnowledgeSpace.PERSONAL.value else "Team Knowledge"
            body_lines.append("")
            body_lines.append(f"### {space_heading} ({space_total} {space_unit})")
        label = topic_label(space, topic, sensitive=item["sensitive"])
        unit = "page" if count == 1 else "pages"
        body_lines.append(f"- {label} ({count} {unit})")
        bucket_expanded = expanded_by_bucket.get((space, topic)) or []
        for page_dict in bucket_expanded:
            body_lines.append(page_dict["line"])
            ordered_expanded.append(page_dict)
        hidden_in_bucket = count - len(bucket_expanded)
        if hidden_in_bucket > 0:
            if topic:
                more_line = (
                    f'  - (+{hidden_in_bucket} more in {topic}; '
                    f'use knowledge_search(query="...", topic_path="{topic}"))'
                )
            else:
                more_line = (
                    f'  - (+{hidden_in_bucket} more uncategorized in {space}; '
                    f'use knowledge_search(query="...", space="{space}"))'
                )
            if estimator(more_line) <= remaining_tokens:
                body_lines.append(more_line)
                remaining_tokens = max(0, remaining_tokens - estimator(more_line))

    if overflow_line:
        body_lines.append(overflow_line)

    rendered = wrap_knowledge_catalog_block("\n".join(body_lines))
    return {
        "total_pages": total_pages,
        "topic_counts": normalized_counts,
        "expanded_pages": ordered_expanded,
        "rendered_text": rendered,
    }


def load_knowledge_catalog_snapshot(
    *,
    knowledge_repository: Any,
    team_id: str,
    verified_person: Optional[str],
    config: Optional[KnowledgeCatalogConfig] = None,
    context_window_tokens: Optional[int] = None,
    estimate_tokens_fn: Optional[TokenEstimator] = None,
) -> dict[str, Any]:
    """Query ``knowledge_repository`` and build the Layer-2 Knowledge Catalog snapshot.

    Personal pages are included strictly for ``verified_person``; an empty or
    ``None`` ``verified_person`` reads team pages only.
    """

    cfg = config or KnowledgeCatalogConfig()
    reader_person_id = str(verified_person or "").strip()
    topic_counts = knowledge_repository.count_catalog_topics(
        team_id=str(team_id),
        reader_person_id=reader_person_id,
    )
    if not topic_counts:
        return {
            "total_pages": 0,
            "topic_counts": [],
            "expanded_pages": [],
            "rendered_text": "",
        }
    # Fetch up to max(max_expanded_pages * 4, 1000) deterministic non-recency entries
    # (metadata only, never page bodies) so round-robin selection spans topics fairly.
    fetch_limit = max(int(cfg.max_expanded_pages) * 4, 1000)
    entries = knowledge_repository.list_catalog_entries(
        team_id=str(team_id),
        reader_person_id=reader_person_id,
        limit=fetch_limit,
    )
    return build_knowledge_catalog_snapshot(
        topic_counts=topic_counts,
        entries=entries,
        config=cfg,
        context_window_tokens=context_window_tokens,
        estimate_tokens_fn=estimate_tokens_fn,
    )


__all__ = [
    "DEFAULT_KB_CATALOG_MAX_EXPANDED_PAGES",
    "DEFAULT_KB_CATALOG_MAX_SUMMARY_CHARS",
    "DEFAULT_KB_CATALOG_TOKEN_BUDGET",
    "KnowledgeCatalogConfig",
    "MAX_KB_CATALOG_TOKEN_BUDGET",
    "MIN_KB_CATALOG_TOKEN_BUDGET",
    "SMALL_MODEL_WINDOW_THRESHOLD_TOKENS",
    "build_knowledge_catalog_snapshot",
    "load_knowledge_catalog_snapshot",
]
