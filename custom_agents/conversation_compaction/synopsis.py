"""Shared conversation synopsis capping, newest-wins deduplication, rendering, and epoch deltas."""

from __future__ import annotations

import json
import re
from collections.abc import Collection, Mapping, Sequence
from typing import Any

# Maximum entries kept per synopsis list field (newest entries retained).
MAX_SYNOPSIS_LIST_ENTRIES = 40

# Ordered (markdown heading, synopsis_json key, prompt render limit) for every list field.
# Rendered sections slice items[-limit:] in chronological order (oldest-of-the-newest to newest)
# so recent goals, decisions, and facts always appear before Current State and Recent Raw Turns.
SYNOPSIS_MARKDOWN_SECTIONS: tuple[tuple[str, str, int], ...] = (
    ("Goals", "goals", 8),
    ("Decisions", "decisions", 8),
    ("Decision Rationales", "rationales", 8),
    ("Constraints", "constraints", 8),
    ("Active Assumptions", "active_assumptions", 8),
    ("Important Facts", "important_facts", 12),
    ("Tool Results", "tool_results", 8),
    ("Artifacts", "artifacts", 8),
    ("Rejected Approaches", "rejected_approaches", 8),
    ("Open Risks", "open_risks", 8),
    ("Open Questions", "open_questions", 8),
)

SYNOPSIS_LIST_FIELDS: tuple[str, ...] = tuple(key for _, key, _ in SYNOPSIS_MARKDOWN_SECTIONS)


def _coerce_synopsis_entry(value: Any) -> str:
    """Convert any stored synopsis list item into a clean, deterministic string."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, Mapping):
        return json.dumps(dict(value), sort_keys=True, ensure_ascii=True, default=str)
    if isinstance(value, (list, tuple)):
        return json.dumps(list(value), sort_keys=True, ensure_ascii=True, default=str)
    return str(value).strip()


def _normalize_entry_key(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def dedupe_newest_wins(values: Sequence[Any]) -> list[str]:
    """Deduplicate entries keeping each repeated item's latest position in chronological order."""
    seen: set[str] = set()
    kept_reversed: list[str] = []
    for raw_value in reversed(values):
        coerced = _coerce_synopsis_entry(raw_value)
        normalized = _normalize_entry_key(coerced)
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        kept_reversed.append(coerced)
    kept_reversed.reverse()
    return kept_reversed


def cap_synopsis_list(
    values: Sequence[Any],
    *,
    max_entries: int = MAX_SYNOPSIS_LIST_ENTRIES,
) -> tuple[list[str], bool]:
    """Deduplicate with newest-wins semantics and cap to the newest ``max_entries`` items."""
    deduped = dedupe_newest_wins(values)
    if max_entries <= 0:
        return ([], bool(deduped))
    if len(deduped) > max_entries:
        return (deduped[-max_entries:], True)
    return (deduped, False)


def normalize_synopsis_lists(
    synopsis: Mapping[str, Any],
    *,
    max_entries: int = MAX_SYNOPSIS_LIST_ENTRIES,
) -> tuple[dict[str, Any], set[str]]:
    """Return a shallow copy with all 11 synopsis list fields newest-wins deduped and capped."""
    normalized = dict(synopsis or {})
    trimmed_fields: set[str] = set()
    for field in SYNOPSIS_LIST_FIELDS:
        if field not in normalized:
            continue
        raw_items = normalized.get(field)
        items = list(raw_items) if isinstance(raw_items, (list, tuple)) else []
        capped, trimmed = cap_synopsis_list(items, max_entries=max_entries)
        normalized[field] = capped
        if trimmed:
            trimmed_fields.add(field)
    return normalized, trimmed_fields


def detect_rolling_trimmed_fields(
    previous_synopsis: Mapping[str, Any],
    capped_synopsis: Mapping[str, Any],
    *,
    max_entries: int = MAX_SYNOPSIS_LIST_ENTRIES,
) -> set[str]:
    """Detect fields at capacity where a compliant LLM dropped older entries to stay within the cap."""
    if max_entries <= 0:
        return set()
    trimmed: set[str] = set()
    for field in SYNOPSIS_LIST_FIELDS:
        capped_raw = capped_synopsis.get(field) or []
        if not isinstance(capped_raw, (list, tuple)):
            continue
        previous_raw = previous_synopsis.get(field) or []
        previous_deduped = (
            dedupe_newest_wins(previous_raw)
            if isinstance(previous_raw, (list, tuple))
            else []
        )
        if max(len(previous_deduped), len(capped_raw)) < max_entries:
            continue
        union = dedupe_newest_wins([*previous_deduped, *capped_raw])
        if len(union) > max_entries:
            trimmed.add(field)
    return trimmed


def render_synopsis_markdown(synopsis: Mapping[str, Any]) -> str:
    """Render the newest 8 entries per list (12 for important_facts) in chronological order."""
    sections: list[str] = []
    for heading, key, limit in SYNOPSIS_MARKDOWN_SECTIONS:
        raw_items = synopsis.get(key) or []
        if not isinstance(raw_items, (list, tuple)):
            continue
        items = [item for item in (_coerce_synopsis_entry(v) for v in raw_items) if item]
        if items:
            newest = items[-limit:] if limit > 0 else []
            if newest:
                sections.append(f"### {heading}\n" + "\n".join(f"- {item}" for item in newest))
    current_state = _coerce_synopsis_entry(synopsis.get("current_state"))
    if current_state:
        sections.append(f"### Current State\n- {current_state}")
    next_step_intent = _coerce_synopsis_entry(synopsis.get("next_step_intent"))
    if next_step_intent:
        sections.append(f"### Next Step Intent\n- {next_step_intent}")
    return "\n\n".join(sections)


def build_context_epoch_delta(
    previous_synopsis: Mapping[str, Any],
    merged_synopsis: Mapping[str, Any],
    *,
    compacted_turns: Sequence[Mapping[str, Any]],
    trimmed_fields: Collection[str] = (),
) -> dict[str, Any]:
    """Build compact per-epoch delta summary_json without copying the full accumulated synopsis."""
    added: dict[str, list[str]] = {}
    for field in SYNOPSIS_LIST_FIELDS:
        prev_raw = previous_synopsis.get(field) or []
        merged_raw = merged_synopsis.get(field) or []
        if not isinstance(merged_raw, (list, tuple)):
            continue
        prev_keys = {
            _normalize_entry_key(_coerce_synopsis_entry(item))
            for item in (prev_raw if isinstance(prev_raw, (list, tuple)) else [])
        }
        prev_keys.discard("")
        new_items = [
            coerced
            for raw in merged_raw
            if (coerced := _coerce_synopsis_entry(raw))
            and _normalize_entry_key(coerced) not in prev_keys
        ]
        if new_items:
            added[field] = new_items

    delta: dict[str, Any] = {
        "delta_version": 1,
        "compacted_turn_indexes": [
            int(turn["turn_index"])
            for turn in compacted_turns
            if turn.get("turn_index") is not None
        ],
        "added": added,
        "current_state": _coerce_synopsis_entry(merged_synopsis.get("current_state")),
        "next_step_intent": _coerce_synopsis_entry(merged_synopsis.get("next_step_intent")),
    }
    sorted_trimmed = sorted({str(field) for field in trimmed_fields if field})
    if sorted_trimmed:
        delta["trimmed_fields"] = sorted_trimmed
    return delta


def build_manual_epoch_summary_json(
    synopsis: Mapping[str, Any],
    *,
    through_turn_index: int,
) -> dict[str, Any]:
    """Build compact metadata for a manual context epoch instead of copying synopsis_json."""
    list_counts = {
        field: len(items)
        for field in SYNOPSIS_LIST_FIELDS
        if isinstance((items := synopsis.get(field)), (list, tuple)) and items
    }
    return {
        "delta_version": 1,
        "mode": "manual",
        "through_turn_index": int(through_turn_index),
        "summary_list_counts": list_counts,
        "current_state": _coerce_synopsis_entry(synopsis.get("current_state")),
        "next_step_intent": _coerce_synopsis_entry(synopsis.get("next_step_intent")),
    }
