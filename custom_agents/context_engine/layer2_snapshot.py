"""Canonical frozen Layer-2 epoch snapshots and bounded Last-Write-Wins context deltas.

Layer-2 context (SOUL.md / workspace scope, instance delivery setup, team routing,
person role, and domain-grouped coremem/usermem facts) freezes deterministically per
epoch so system-prompt prefixes stay byte-identical across routine turns.

Routine mid-epoch additions or fact edits append compact ``<context_delta rev="k">``
entries via compare-and-swap on ``(context_epoch_id, snapshot_revision, delta_rev)``
without modifying the frozen Layer-2 block. Explicit memory deletions or retractions,
section line removals or rewrites, person departures, delta-cap overflows, and batch
compactions immediately force a clean snapshot rebake so retracted rules physically
disappear from the frozen snapshot.

Persistence safety rules:
- Only top-level, unfocused, undegraded turns matching the conversation thread's
  bound owner and owning agent type, with ``coremem`` loaded (and ``usermem`` loaded
  whenever an owner is present), reconcile or write the stored epoch snapshot.
- Delegated workers, turns for another owner or agent type, focused recovery/plan-step
  turns, overflow-degraded turns, and turns where required memory banks were not loaded
  receive an ephemeral in-memory snapshot and never overwrite or rebake the stored epoch.
- Memory banks are loaded via a fresh callback strictly after reading the current epoch
  (and again after every CAS conflict), and conversations without an active epoch first
  commit an empty placeholder epoch marked ``rebake_required`` before loading banks and
  rebaking in place so concurrent deletions always have an active row to invalidate.
- Facts are compared by ``(fact_uuid, fact_sha256, summary_sha256)`` and dates are
  formatted using the snapshot's pinned ``display_timezone``, so cross-timezone
  requests never create spurious deltas.
"""

from __future__ import annotations

from collections import Counter
import hashlib
import json
import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Optional

from custom_agents.turn_provenance import (
    neutralize_fence_tags,
    wrap_knowledge_catalog_block,
    wrap_recalled_memory_block,
)
from storage.conversation_repository import ContextEpochConflictError
from storage.pinned_memory_repository import COREMEM_BANK, USERMEM_BANK, fact_text_sha256
from time_presentation import format_user_date, resolve_user_timezone
from ua_kernel.memory_sensitivity import SENSITIVE_LABEL, SENSITIVE_MEMORY_RULE, shown_as_sensitive

logger = logging.getLogger(__name__)

LAYER2_SNAPSHOT_SCHEMA_VERSION = 1
DEFAULT_FRONTIER_MAX_DELTAS = 5
DEFAULT_SMALL_MODEL_MAX_DELTAS = 3
DEFAULT_SMALL_MODEL_WINDOW_THRESHOLD = 65_536
FACT_SUMMARY_MARKER = "[summary]"

ORDERED_LAYER2_SECTION_KEYS: tuple[str, ...] = (
    "workspace_user_context",
    "instance_delivery_context",
    "team_routing_context",
    "person_role_context",
)

BankReadStatus = Literal["loaded", "skipped", "error"]
MemoryBankLoader = Callable[[], tuple[Sequence[Any], Sequence[Any], Mapping[str, BankReadStatus]]]
KBCatalogLoader = Callable[[], tuple[Optional[Mapping[str, Any]], BankReadStatus]]
KBRemovedPagesChecker = Callable[[Sequence[str]], Mapping[str, tuple[str, str, str, bool]]]
DreamTopicMapLoader = Callable[[Sequence[str]], tuple[Optional[Mapping[str, Any]], BankReadStatus]]
DreamRemovedTopicsChecker = Callable[[Sequence[str]], Mapping[str, tuple[str, bool, bool]]]

_UNSET: Any = object()


class _KBCatalogReadError(Exception):
    """Internal signal that a transient KB read failed during Layer-2 reconciliation."""


class _DreamTopicMapReadError(Exception):
    """Internal signal that a transient Dream topic read failed during Layer-2 reconciliation."""


def neutralize_context_delta_tags(text: str) -> str:
    """Neutralize literal structural fence and delta tags inside content text."""

    return neutralize_fence_tags(text)


@dataclass(frozen=True)
class Layer2SnapshotConfig:
    max_deltas_per_epoch: int = DEFAULT_FRONTIER_MAX_DELTAS
    small_model_max_deltas_per_epoch: int = DEFAULT_SMALL_MODEL_MAX_DELTAS
    small_model_window_threshold_tokens: int = DEFAULT_SMALL_MODEL_WINDOW_THRESHOLD

    def effective_delta_cap(self, context_window_tokens: Optional[int]) -> int:
        if (
            context_window_tokens is not None
            and int(context_window_tokens) > 0
            and int(context_window_tokens) <= self.small_model_window_threshold_tokens
        ):
            return max(1, int(self.small_model_max_deltas_per_epoch))
        return max(1, int(self.max_deltas_per_epoch))


@dataclass(frozen=True)
class Layer2FactEntry:
    bank: str
    memory_id: int
    fact_uuid: str
    domain: str
    fact_sha256: str
    summary_sha256: str
    valid_from_utc: str
    invalid_after_utc: Optional[str]
    rendered_text: str
    line: str
    sensitive: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "bank": self.bank,
            "memory_id": int(self.memory_id),
            "fact_uuid": self.fact_uuid,
            "domain": self.domain,
            "fact_sha256": self.fact_sha256,
            "summary_sha256": self.summary_sha256,
            "valid_from_utc": self.valid_from_utc,
            "invalid_after_utc": self.invalid_after_utc,
            "rendered_text": self.rendered_text,
            "line": self.line,
            "sensitive": self.sensitive,
        }


@dataclass(frozen=True)
class Layer2ReconcileResult:
    snapshot_doc: dict[str, Any]
    snapshot_sha256: str
    snapshot_text: str
    deltas: list[dict[str, Any]] = field(default_factory=list)
    delta_rev: int = 0
    snapshot_revision: int = 0
    context_epoch_id: Optional[str] = None
    rebaked: bool = False
    rebake_reason: Optional[str] = None
    persisted: bool = False
    ephemeral_reason: Optional[str] = None


def _single_line_text(value: str) -> str:
    return " ".join(part.strip() for part in str(value or "").splitlines() if part.strip())


def _non_empty_lines(value: str) -> list[str]:
    return [line.strip() for line in str(value or "").splitlines() if line.strip()]


def _normalize_group_label(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    return " ".join(value.strip().lower().split())


def _domain_group_key(row: Any) -> tuple[int, str]:
    metadata = getattr(row, "metadata", None)
    if isinstance(metadata, Mapping):
        for field_name in ("domain", "category"):
            label = _normalize_group_label(metadata.get(field_name))
            if label:
                return (0, label)
    raw_tags = getattr(row, "tags", None)
    if isinstance(raw_tags, (list, tuple, set, frozenset)):
        normalized_tags = sorted(label for tag in raw_tags if (label := _normalize_group_label(tag)))
        if normalized_tags:
            return (0, normalized_tags[0])
    return (1, "")


def _fact_sort_key(row: Any) -> tuple[tuple[int, str], int, str]:
    try:
        memory_id = int(getattr(row, "memory_id", 0))
    except (TypeError, ValueError):
        memory_id = 0
    return (_domain_group_key(row), memory_id, str(getattr(row, "fact_uuid", "") or ""))


def build_fact_entries(
    rows: Sequence[Any],
    *,
    bank: str,
    display_timezone_name: Optional[str],
    min_summary_chars: int = 240,
) -> list[dict[str, Any]]:
    """Build canonical, domain-sorted Layer-2 fact entries pinned to ``display_timezone_name``."""

    resolved_tz = resolve_user_timezone(display_timezone_name)
    entries: list[dict[str, Any]] = []
    for row in sorted(rows, key=_fact_sort_key):
        raw_fact = str(getattr(row, "fact_text", "") or "")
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
        valid_from = str(getattr(row, "valid_from_utc", "") or "")
        invalid_after = getattr(row, "invalid_after_utc", None)
        since_date = format_user_date(valid_from, display_timezone=resolved_tz)
        if invalid_after:
            until_date = format_user_date(str(invalid_after), display_timezone=resolved_tz)
            date_span = f"since {since_date}, until {until_date}"
        else:
            date_span = f"since {since_date}"
        memory_id = int(getattr(row, "memory_id", 0))
        fact_uuid = str(getattr(row, "fact_uuid", "") or "")
        domain = _domain_group_key(row)[1]
        summary_sha = (
            hashlib.sha256(single_line_summary.encode("utf-8")).hexdigest()
            if use_summary
            else ""
        )
        sensitive = bank == USERMEM_BANK and shown_as_sensitive(getattr(row, "sensitivity", None))
        mark = f"{SENSITIVE_LABEL} " if sensitive else ""
        entry = Layer2FactEntry(
            bank=bank,
            memory_id=memory_id,
            fact_uuid=fact_uuid,
            domain=domain,
            fact_sha256=fact_text_sha256(raw_fact),
            summary_sha256=summary_sha,
            valid_from_utc=valid_from,
            invalid_after_utc=str(invalid_after) if invalid_after else None,
            rendered_text=rendered_text,
            line=f"[{memory_id}] {mark}{rendered_text} ({date_span})",
            sensitive=sensitive,
        )
        entries.append(entry.to_dict())
    return entries


def build_layer2_snapshot_document(
    *,
    agent_type: str,
    owner_canonical_user_id: Optional[str],
    display_timezone: Optional[str],
    sections: Mapping[str, str],
    coremem_facts: Sequence[Mapping[str, Any]] = (),
    usermem_facts: Sequence[Mapping[str, Any]] = (),
    kb_catalog: Optional[Mapping[str, Any]] = None,
    dream_topic_map: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Construct a deterministic, zero-non-determinism Layer-2 snapshot document."""

    ordered_sections = {
        key: str(sections.get(key) or "")
        for key in ORDERED_LAYER2_SECTION_KEYS
        if str(sections.get(key) or "").strip()
    }
    doc: dict[str, Any] = {
        "schema_version": LAYER2_SNAPSHOT_SCHEMA_VERSION,
        "agent_type": str(agent_type or "").strip(),
        "owner_canonical_user_id": str(owner_canonical_user_id or "").strip() or None,
        "display_timezone": str(display_timezone or "UTC").strip() or "UTC",
        "sections": ordered_sections,
        "banks": {
            COREMEM_BANK: [dict(item) for item in coremem_facts],
            USERMEM_BANK: [dict(item) for item in usermem_facts],
        },
    }
    if kb_catalog is not None:
        doc["kb_catalog"] = {
            "total_pages": int(kb_catalog.get("total_pages") or 0),
            "topic_counts": [dict(item) for item in (kb_catalog.get("topic_counts") or ())],
            "expanded_pages": [dict(item) for item in (kb_catalog.get("expanded_pages") or ())],
            "rendered_text": str(kb_catalog.get("rendered_text") or ""),
        }
    if dream_topic_map is not None:
        doc["dream_topic_map"] = {
            "topics": [dict(item) for item in (dream_topic_map.get("topics") or ())],
            "rendered_text": str(dream_topic_map.get("rendered_text") or ""),
        }
    return doc


def canonical_snapshot_sha256(snapshot_doc: Mapping[str, Any]) -> str:
    """Compute a deterministic SHA-256 hex digest of a Layer-2 snapshot document."""
    encoded = json.dumps(
        snapshot_doc,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=str,
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _marks_pages_or_topics(snapshot_doc: Mapping[str, Any]) -> bool:
    """Whether a frozen snapshot shows a knowledge page or topic marked sensitive."""

    for section, entries in (("kb_catalog", "expanded_pages"), ("kb_catalog", "topic_counts"), ("dream_topic_map", "topics")):
        raw = snapshot_doc.get(section)
        if isinstance(raw, Mapping) and any(
            isinstance(entry, Mapping) and entry.get("sensitive") for entry in raw.get(entries) or ()
        ):
            return True
    return False


def _shows_sensitive_rule(snapshot_doc: Mapping[str, Any]) -> bool:
    """Whether the frozen prompt explains the mark (``render_layer2_snapshot``)."""

    banks = snapshot_doc.get("banks")
    has_personal_facts = isinstance(banks, Mapping) and bool(banks.get(USERMEM_BANK))
    return has_personal_facts or _marks_pages_or_topics(snapshot_doc)


def render_layer2_snapshot(
    snapshot_doc: Mapping[str, Any],
    *,
    exclude_sections: Sequence[str] = (),
) -> str:
    """Render a frozen Layer-2 snapshot document into deterministic prompt text."""

    excluded = set(exclude_sections or ())
    parts: list[str] = []
    sections = snapshot_doc.get("sections") if isinstance(snapshot_doc.get("sections"), Mapping) else {}
    for key in ORDERED_LAYER2_SECTION_KEYS:
        if key in excluded:
            continue
        text = neutralize_context_delta_tags(str(sections.get(key) or "").strip())
        if text:
            parts.append(text)

    banks = snapshot_doc.get("banks") if isinstance(snapshot_doc.get("banks"), Mapping) else {}
    for bank, heading in ((COREMEM_BANK, "## Core Memory"), (USERMEM_BANK, "## User Memory")):
        if bank in excluded:
            continue
        facts = banks.get(bank) or []
        if not facts:
            continue
        lines = [
            heading,
            f'Use read_memory_facts(bank="{bank}", memory_ids=[...]) for full text of {FACT_SUMMARY_MARKER} facts, tags, or metadata.',
        ]
        if bank == USERMEM_BANK:
            lines.append(SENSITIVE_MEMORY_RULE)
        for fact in facts:
            line = neutralize_context_delta_tags(str(fact.get("line") or "").strip())
            if line:
                lines.append(line)
        wrapped = wrap_recalled_memory_block(bank, "\n".join(lines))
        if wrapped:
            parts.append(wrapped)

    shows_usermem = USERMEM_BANK not in excluded and bool(banks.get(USERMEM_BANK))
    if not shows_usermem and _marks_pages_or_topics(snapshot_doc):
        # Nobody reads the rule under User Memory when the person has no facts.
        parts.append(f"## Sensitive Memories\n{SENSITIVE_MEMORY_RULE}")

    kb_catalog = snapshot_doc.get("kb_catalog") if isinstance(snapshot_doc.get("kb_catalog"), Mapping) else None
    if kb_catalog and "kb_catalog" not in excluded and "knowledge_recall" not in excluded:
        rendered_kb = str(kb_catalog.get("rendered_text") or "").strip()
        if rendered_kb:
            if rendered_kb.lower().startswith("<knowledge_catalog"):
                parts.append(rendered_kb)
            else:
                parts.append(wrap_knowledge_catalog_block(rendered_kb))

    dream_map = (
        snapshot_doc.get("dream_topic_map")
        if isinstance(snapshot_doc.get("dream_topic_map"), Mapping)
        else None
    )
    if dream_map and "dream_topic_map" not in excluded:
        rendered_dream = str(dream_map.get("rendered_text") or "").strip()
        if rendered_dream:
            parts.append(rendered_dream)

    return "\n\n".join(parts)


def render_context_deltas(deltas: Sequence[Mapping[str, Any]]) -> str:
    """Render accumulated bounded Last-Write-Wins ``<context_delta>``, ``<kb_delta>``, and ``<topic_delta>`` entries."""

    blocks: list[str] = []
    for delta in sorted(deltas, key=lambda item: int(item.get("rev") or 0)):
        rev = int(delta.get("rev") or 0)
        lines: list[str] = []
        kb_lines: list[str] = []
        topic_lines: list[str] = []
        for change in delta.get("changes") or ():
            if not isinstance(change, Mapping):
                continue
            kind = str(change.get("kind") or "")
            if kind == "fact":
                bank = str(change.get("bank") or "")
                memory_id = change.get("memory_id")
                line = neutralize_context_delta_tags(str(change.get("line") or "").strip())
                if line:
                    lines.append(f"[{bank}:{memory_id}] {line}")
            elif kind == "section":
                sec_name = str(change.get("section") or "")
                added_lines = change.get("added_lines")
                if isinstance(added_lines, list):
                    raw_text = "\n".join(str(item).strip() for item in added_lines if str(item).strip())
                else:
                    raw_text = str(change.get("text") or "").strip()
                text = neutralize_context_delta_tags(raw_text)
                if text:
                    lines.append(f"[section:{sec_name}]\n{text}")
            elif kind == "kb_page":
                action = str(change.get("action") or "update").strip() or "update"
                space = str(change.get("space") or "").strip()
                topic = str(change.get("topic_path") or "").strip()
                topic_label = neutralize_context_delta_tags(topic or f"{space} (uncategorized)")
                raw_line = neutralize_context_delta_tags(str(change.get("line") or "").strip()).lstrip("- ")
                if raw_line:
                    kb_lines.append(f"[kb:{action}] ({topic_label}) {raw_line}")
            elif kind == "kb_topic":
                space = str(change.get("space") or "").strip()
                topic = str(change.get("topic_path") or "").strip()
                count = int(change.get("count") or 0)
                mark = f"{SENSITIVE_LABEL} " if change.get("sensitive") else ""
                topic_label = mark + neutralize_context_delta_tags(topic or f"{space} (uncategorized)")
                unit = "page" if count == 1 else "pages"
                kb_lines.append(f"[kb:topic] {topic_label}: {count} {unit}")
            elif kind == "dream_topic":
                action = str(change.get("action") or "update").strip() or "update"
                raw_line = neutralize_context_delta_tags(str(change.get("line") or "").strip()).lstrip("- ")
                if raw_line:
                    topic_lines.append(f"[topic:{action}] {raw_line}")
        if lines:
            body = "\n".join(lines)
            blocks.append(f'<context_delta rev="{rev}">\n{body}\n</context_delta>')
        if kb_lines:
            kb_body = "\n".join(kb_lines)
            blocks.append(f'<kb_delta rev="{rev}">\n{kb_body}\n</kb_delta>')
        if topic_lines:
            topic_body = "\n".join(topic_lines)
            blocks.append(f'<topic_delta rev="{rev}">\n{topic_body}\n</topic_delta>')
    return "\n\n".join(blocks)


def consolidate_active_deltas(deltas: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Compute the Last-Write-Wins net active override list since rev=0 for Layer-4 brief consolidation."""

    by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for delta in sorted(deltas, key=lambda item: int(item.get("rev") or 0)):
        rev = int(delta.get("rev") or 0)
        for change in delta.get("changes") or ():
            if not isinstance(change, Mapping):
                continue
            kind = str(change.get("kind") or "")
            if kind == "fact":
                bank = str(change.get("bank") or "")
                memory_id = str(change.get("memory_id") or "")
                key = ("fact", f"{bank}:{memory_id}")
                by_key[key] = {
                    "rev": rev,
                    "kind": "fact",
                    "key": f"{bank}:{memory_id}",
                    "bank": bank,
                    "memory_id": change.get("memory_id"),
                    "fact_uuid": change.get("fact_uuid"),
                    "line": neutralize_context_delta_tags(str(change.get("line") or "").strip()),
                }
            elif kind == "section":
                sec_name = str(change.get("section") or "")
                key = ("section", sec_name)
                added_lines = change.get("added_lines")
                if isinstance(added_lines, list):
                    clean_added = [
                        neutralize_context_delta_tags(str(line).strip())
                        for line in added_lines
                        if str(line).strip()
                    ]
                    prev = by_key.get(key)
                    merged = (
                        list(prev.get("added_lines") or [])
                        if prev and isinstance(prev.get("added_lines"), list)
                        else []
                    )
                    for item in clean_added:
                        if item not in merged:
                            merged.append(item)
                    by_key[key] = {
                        "rev": rev,
                        "kind": "section",
                        "key": sec_name,
                        "section": sec_name,
                        "added_lines": merged,
                        "text": "\n".join(merged),
                    }
                else:
                    by_key[key] = {
                        "rev": rev,
                        "kind": "section",
                        "key": sec_name,
                        "section": sec_name,
                        "text": neutralize_context_delta_tags(str(change.get("text") or "").strip()),
                    }
            elif kind == "kb_page":
                page_id = str(change.get("page_id") or "")
                key = ("kb_page", page_id)
                by_key[key] = {
                    "rev": rev,
                    "kind": "kb_page",
                    "key": f"kb_page:{page_id}",
                    "action": str(change.get("action") or "update"),
                    "page_id": page_id,
                    "reference": str(change.get("reference") or ""),
                    "space": str(change.get("space") or ""),
                    "topic_path": str(change.get("topic_path") or ""),
                    "title": str(change.get("title") or ""),
                    "summary_sha256": str(change.get("summary_sha256") or ""),
                    "line": neutralize_context_delta_tags(str(change.get("line") or "").strip()),
                    "sensitive": bool(change.get("sensitive")),
                }
            elif kind == "kb_topic":
                space = str(change.get("space") or "")
                topic_path = str(change.get("topic_path") or "")
                key = ("kb_topic", f"{space}:{topic_path}")
                by_key[key] = {
                    "rev": rev,
                    "kind": "kb_topic",
                    "key": f"kb_topic:{space}:{topic_path}",
                    "space": space,
                    "topic_path": topic_path,
                    "count": int(change.get("count") or 0),
                    "sensitive": bool(change.get("sensitive")),
                }
            elif kind == "dream_topic":
                tid = str(change.get("topic_id") or "")
                key = ("dream_topic", tid)
                by_key[key] = {
                    "rev": rev,
                    "kind": "dream_topic",
                    "key": f"dream_topic:{tid}",
                    "action": str(change.get("action") or "update"),
                    "topic_id": tid,
                    "title": str(change.get("title") or ""),
                    "active_decisions_sha256": str(change.get("active_decisions_sha256") or ""),
                    "line": neutralize_context_delta_tags(str(change.get("line") or "").strip()),
                    "sensitive": bool(change.get("sensitive")),
                }
    return sorted(by_key.values(), key=lambda item: (int(item.get("rev") or 0), str(item.get("key") or "")))


def _section_lines_sha256(lines: Sequence[str]) -> str:
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


def _is_ordered_subsequence(subseq: Sequence[str], seq: Sequence[str]) -> bool:
    it = iter(seq)
    return all(any(item == target for item in it) for target in subseq)


def _effective_state(
    base_snapshot: Mapping[str, Any],
    deltas: Sequence[Mapping[str, Any]],
) -> tuple[
    dict[str, str],
    dict[str, str],
    dict[str, dict[int, dict[str, Any]]],
    dict[tuple[str, str], tuple[int, bool]],
    dict[str, dict[str, Any]],
    bool,
    dict[str, dict[str, Any]],
    bool,
]:
    """Apply active deltas in rev order on top of ``base_snapshot`` using Last-Write-Wins semantics."""

    sections = dict(base_snapshot.get("sections") or {})
    section_live_hashes: dict[str, str] = {}
    banks_raw = base_snapshot.get("banks") if isinstance(base_snapshot.get("banks"), Mapping) else {}
    banks: dict[str, dict[int, dict[str, Any]]] = {
        COREMEM_BANK: {},
        USERMEM_BANK: {},
    }
    for bank in (COREMEM_BANK, USERMEM_BANK):
        for entry in banks_raw.get(bank) or ():
            if isinstance(entry, Mapping):
                banks[bank][int(entry.get("memory_id") or 0)] = dict(entry)

    has_base_kb_catalog = isinstance(base_snapshot.get("kb_catalog"), Mapping)
    kb_raw = base_snapshot.get("kb_catalog") if has_base_kb_catalog else {}
    kb_topics: dict[tuple[str, str], tuple[int, bool]] = {}
    for item in (kb_raw.get("topic_counts") or ()) if isinstance(kb_raw, Mapping) else ():
        if isinstance(item, Mapping):
            kb_topics[(str(item.get("space") or ""), str(item.get("topic_path") or ""))] = (
                int(item.get("count") or 0), bool(item.get("sensitive"))
            )
    kb_pages: dict[str, dict[str, Any]] = {}
    for entry in (kb_raw.get("expanded_pages") or ()) if isinstance(kb_raw, Mapping) else ():
        if isinstance(entry, Mapping):
            pid = str(entry.get("page_id") or "")
            if pid:
                kb_pages[pid] = dict(entry)

    has_base_dream_map = isinstance(base_snapshot.get("dream_topic_map"), Mapping)
    dream_raw = base_snapshot.get("dream_topic_map") if has_base_dream_map else {}
    dream_topics: dict[str, dict[str, Any]] = {}
    for entry in (dream_raw.get("topics") or ()) if isinstance(dream_raw, Mapping) else ():
        if isinstance(entry, Mapping):
            tid = str(entry.get("topic_id") or "")
            if tid:
                dream_topics[tid] = dict(entry)

    for delta in sorted(deltas, key=lambda item: int(item.get("rev") or 0)):
        for change in delta.get("changes") or ():
            if not isinstance(change, Mapping):
                continue
            kind = str(change.get("kind") or "")
            if kind == "fact":
                bank = str(change.get("bank") or "")
                if bank in banks:
                    banks[bank][int(change.get("memory_id") or 0)] = dict(change)
            elif kind == "section":
                sec_name = str(change.get("section") or "")
                if sec_name in ORDERED_LAYER2_SECTION_KEYS:
                    added_lines = change.get("added_lines")
                    if isinstance(added_lines, list):
                        addition = "\n".join(str(line).strip() for line in added_lines if str(line).strip())
                        existing_text = str(sections.get(sec_name) or "").strip()
                        if existing_text and addition:
                            sections[sec_name] = f"{existing_text}\n{addition}"
                        elif addition:
                            sections[sec_name] = addition
                    else:
                        sections[sec_name] = str(change.get("text") or "")
                    live_hash = str(change.get("live_sha256") or "").strip()
                    if live_hash:
                        section_live_hashes[sec_name] = live_hash
            elif kind == "kb_topic":
                space = str(change.get("space") or "")
                topic_path = str(change.get("topic_path") or "")
                kb_topics[(space, topic_path)] = (int(change.get("count") or 0), bool(change.get("sensitive")))
            elif kind == "kb_page":
                pid = str(change.get("page_id") or "")
                if pid:
                    kb_pages[pid] = dict(change)
            elif kind == "dream_topic":
                tid = str(change.get("topic_id") or "")
                if tid:
                    dream_topics[tid] = dict(change)
    return (
        sections,
        section_live_hashes,
        banks,
        kb_topics,
        kb_pages,
        has_base_kb_catalog,
        dream_topics,
        has_base_dream_map,
    )


def _fact_fingerprint(entry: Mapping[str, Any]) -> tuple[str, str, str, str, Optional[str], bool]:
    """Compare facts strictly by stable content hashes and validity bounds, ignoring timezone rendering."""
    return (
        str(entry.get("fact_uuid") or ""),
        str(entry.get("fact_sha256") or ""),
        str(entry.get("summary_sha256") or ""),
        str(entry.get("valid_from_utc") or ""),
        entry.get("invalid_after_utc"),
        bool(entry.get("sensitive")),
    )


def _kb_page_fingerprint(entry: Mapping[str, Any]) -> tuple[str, str, str, str, bool]:
    """Compare rendered KB catalog pages strictly by rendered metadata, ignoring revision/updated_at."""

    return (
        str(entry.get("reference") or ""),
        str(entry.get("topic_path") or ""),
        str(entry.get("title") or ""),
        str(entry.get("summary_sha256") or ""),
        bool(entry.get("sensitive")),
    )


def _dream_topic_fingerprint(entry: Mapping[str, Any]) -> tuple[str, str, str, bool]:
    """Compare Layer-2 Dream topics strictly by (topic_id, title, active_decisions_sha256, sensitive)."""

    return (
        str(entry.get("topic_id") or ""),
        str(entry.get("title") or ""),
        str(entry.get("active_decisions_sha256") or ""),
        bool(entry.get("sensitive")),
    )


def _diff_against_effective(
    *,
    base_snapshot: Mapping[str, Any],
    deltas: Sequence[Mapping[str, Any]],
    live_snapshot: Mapping[str, Any],
    bank_status: Mapping[str, BankReadStatus],
    kb_catalog_status: BankReadStatus = "skipped",
    kb_catalog_disabled: bool = False,
    check_removed_kb_pages: Optional[KBRemovedPagesChecker] = None,
    dream_topic_map_status: BankReadStatus = "skipped",
    check_removed_dream_topics: Optional[DreamRemovedTopicsChecker] = None,
    live_owner: Optional[str] = None,
) -> tuple[Optional[str], list[dict[str, Any]]]:
    """Compare live Layer-2 state against effective epoch state.

    Returns ``(rebake_reason, delta_changes)``. A non-empty ``rebake_reason`` means
    an explicit deletion or section retraction/rewrite occurred and requires an
    immediate clean snapshot rebake.
    """

    (
        eff_sections,
        eff_section_hashes,
        eff_banks,
        eff_kb_topics,
        eff_kb_pages,
        has_base_kb_catalog,
        eff_dream_topics,
        has_base_dream_map,
    ) = _effective_state(base_snapshot, deltas)
    base_sections = base_snapshot.get("sections") if isinstance(base_snapshot.get("sections"), Mapping) else {}
    live_sections = live_snapshot.get("sections") if isinstance(live_snapshot.get("sections"), Mapping) else {}
    live_banks_raw = live_snapshot.get("banks") if isinstance(live_snapshot.get("banks"), Mapping) else {}

    changes: list[dict[str, Any]] = []
    rule_shown = _shows_sensitive_rule(base_snapshot)

    for sec_key in ORDERED_LAYER2_SECTION_KEYS:
        prev_lines = _non_empty_lines(eff_sections.get(sec_key) or "")
        live_lines = _non_empty_lines(live_sections.get(sec_key) or "")
        if prev_lines == live_lines:
            continue
        live_hash = _section_lines_sha256(live_lines)
        # If an earlier delta inserted lines into the middle of the section, the live section's
        # exact line hash still matches the recorded delta hash even though appended lines differ in order.
        if sec_key in eff_section_hashes and eff_section_hashes[sec_key] == live_hash:
            continue
        if not prev_lines:
            changes.append(
                {
                    "kind": "section",
                    "section": sec_key,
                    "added_lines": live_lines,
                    "text": "\n".join(live_lines),
                    "live_sha256": live_hash,
                }
            )
            continue
        # Only allow a section delta when every earlier non-empty line is still present,
        # the baseline's own lines keep their original relative order, and new lines were added;
        # any deletion, replacement, or baseline reorder forces a clean rebake.
        base_lines = _non_empty_lines(base_sections.get(sec_key) or "")
        remaining_prev = Counter(prev_lines)
        added_lines: list[str] = []
        for line in live_lines:
            if remaining_prev[line] > 0:
                remaining_prev[line] -= 1
            else:
                added_lines.append(line)
        if (
            any(count > 0 for count in remaining_prev.values())
            or not added_lines
            or not _is_ordered_subsequence(base_lines, live_lines)
        ):
            return f"section_retracted:{sec_key}", []
        changes.append(
            {
                "kind": "section",
                "section": sec_key,
                "added_lines": added_lines,
                "text": "\n".join(added_lines),
                "live_sha256": live_hash,
            }
        )

    for bank in (COREMEM_BANK, USERMEM_BANK):
        status = bank_status.get(bank, "skipped")
        if status != "loaded":
            # Only a verified successful read can prove a deletion or addition.
            continue
        prev_by_id = eff_banks.get(bank, {})
        live_list = [dict(item) for item in (live_banks_raw.get(bank) or ())]
        live_by_id = {int(item.get("memory_id") or 0): item for item in live_list}
        live_uuids = {str(item.get("fact_uuid") or "") for item in live_list if item.get("fact_uuid")}

        for prev_id, prev_entry in prev_by_id.items():
            prev_uuid = str(prev_entry.get("fact_uuid") or "")
            if prev_uuid and prev_uuid not in live_uuids:
                return f"memory_deleted:{bank}", []
            live_match = live_by_id.get(prev_id)
            if live_match is None:
                return f"memory_deleted:{bank}", []
            if prev_uuid and str(live_match.get("fact_uuid") or "") != prev_uuid:
                # Same display memory_id now belongs to a different fact_uuid -> old fact was deleted.
                return f"memory_deleted:{bank}", []

        for live_id, live_entry in sorted(live_by_id.items()):
            prev_entry = prev_by_id.get(live_id)
            # A frozen line without the mark, or a section frozen before it held any fact (so without
            # the rule that explains the mark), must not stay in the prompt beside a marked fact.
            if live_entry.get("sensitive") and (
                not prev_by_id if prev_entry is None else not prev_entry.get("sensitive")
            ):
                return f"memory_marked_sensitive:{bank}", []
            if prev_entry is None or _fact_fingerprint(prev_entry) != _fact_fingerprint(live_entry):
                changes.append(
                    {
                        "kind": "fact",
                        "bank": bank,
                        "memory_id": live_id,
                        "fact_uuid": live_entry.get("fact_uuid"),
                        "domain": live_entry.get("domain", ""),
                        "fact_sha256": live_entry.get("fact_sha256", ""),
                        "summary_sha256": live_entry.get("summary_sha256", ""),
                        "valid_from_utc": live_entry.get("valid_from_utc", ""),
                        "invalid_after_utc": live_entry.get("invalid_after_utc"),
                        "rendered_text": live_entry.get("rendered_text", ""),
                        "line": live_entry.get("line", ""),
                        "sensitive": bool(live_entry.get("sensitive")),
                    }
                )

    if kb_catalog_disabled and has_base_kb_catalog:
        return "kb_catalog_disabled", []

    if kb_catalog_status == "loaded":
        live_kb = live_snapshot.get("kb_catalog") if isinstance(live_snapshot.get("kb_catalog"), Mapping) else {}
        live_total_pages = int(live_kb.get("total_pages") or 0)
        if not has_base_kb_catalog and live_total_pages > 0:
            # Legacy pre-catalog snapshot upgrades cleanly by rebaking once.
            return "kb_catalog_init", []

        live_kb_topics: dict[tuple[str, str], tuple[int, bool]] = {}
        for item in live_kb.get("topic_counts") or ():
            if isinstance(item, Mapping):
                live_kb_topics[(str(item.get("space") or ""), str(item.get("topic_path") or ""))] = (
                    int(item.get("count") or 0), bool(item.get("sensitive"))
                )
        for topic_key, (prev_count, _prev_sensitive) in eff_kb_topics.items():
            if live_kb_topics.get(topic_key, (0, False))[0] < prev_count:
                return "kb_topic_count_decreased", []

        live_kb_pages: dict[str, dict[str, Any]] = {}
        for entry in live_kb.get("expanded_pages") or ():
            if isinstance(entry, Mapping):
                pid = str(entry.get("page_id") or "")
                if pid:
                    live_kb_pages[pid] = dict(entry)

        missing_page_ids = sorted(pid for pid in eff_kb_pages if pid not in live_kb_pages)
        if missing_page_ids:
            if not callable(check_removed_kb_pages):
                return "kb_page_removed", []
            try:
                statuses = check_removed_kb_pages(missing_page_ids)
            except Exception as exc:
                raise _KBCatalogReadError(str(exc)) from exc
            expected_owner = str(live_owner or "").strip()
            for pid in missing_page_ids:
                info = statuses.get(pid)
                if info is None:
                    return "kb_page_removed", []
                status_val, space_val, owner_val, now_sensitive = info
                if str(status_val) != "active":
                    return "kb_page_removed", []
                if str(space_val) == "personal" and str(owner_val or "").strip() != expected_owner:
                    return "kb_page_removed", []
                if now_sensitive and not eff_kb_pages[pid].get("sensitive"):
                    return "kb_page_marked_sensitive", []

        for topic_key, (live_count, live_sensitive) in sorted(live_kb_topics.items()):
            prev_topic = eff_kb_topics.get(topic_key)
            if live_sensitive and (not rule_shown if prev_topic is None else not prev_topic[1]):
                return "kb_topic_marked_sensitive", []
            if prev_topic != (live_count, live_sensitive):
                changes.append(
                    {
                        "kind": "kb_topic",
                        "space": topic_key[0],
                        "topic_path": topic_key[1],
                        "count": live_count,
                        "sensitive": live_sensitive,
                    }
                )

        for pid, live_entry in sorted(live_kb_pages.items()):
            prev_entry = eff_kb_pages.get(pid)
            # As for facts: no older unmarked line, and no mark without the rule that explains it.
            if live_entry.get("sensitive") and (
                not rule_shown if prev_entry is None else not prev_entry.get("sensitive")
            ):
                return "kb_page_marked_sensitive", []
            if prev_entry is None:
                changes.append(
                    {
                        "kind": "kb_page",
                        "action": "add",
                        "page_id": pid,
                        "reference": str(live_entry.get("reference") or ""),
                        "space": str(live_entry.get("space") or ""),
                        "topic_path": str(live_entry.get("topic_path") or ""),
                        "title": str(live_entry.get("title") or ""),
                        "summary_sha256": str(live_entry.get("summary_sha256") or ""),
                        "line": str(live_entry.get("line") or ""),
                        "sensitive": bool(live_entry.get("sensitive")),
                    }
                )
            elif _kb_page_fingerprint(prev_entry) != _kb_page_fingerprint(live_entry):
                changes.append(
                    {
                        "kind": "kb_page",
                        "action": "update",
                        "page_id": pid,
                        "reference": str(live_entry.get("reference") or ""),
                        "space": str(live_entry.get("space") or ""),
                        "topic_path": str(live_entry.get("topic_path") or ""),
                        "title": str(live_entry.get("title") or ""),
                        "summary_sha256": str(live_entry.get("summary_sha256") or ""),
                        "line": str(live_entry.get("line") or ""),
                        "sensitive": bool(live_entry.get("sensitive")),
                    }
                )

    if dream_topic_map_status == "loaded":
        live_dream_raw = (
            live_snapshot.get("dream_topic_map")
            if isinstance(live_snapshot.get("dream_topic_map"), Mapping)
            else {}
        )
        live_dream_list = [
            dict(entry)
            for entry in (live_dream_raw.get("topics") or ())
            if isinstance(entry, Mapping) and str(entry.get("topic_id") or "").strip()
        ]
        if not has_base_dream_map and live_dream_list:
            return "dream_topic_map_init", []

        live_dream_by_id = {str(entry["topic_id"]): entry for entry in live_dream_list}
        missing_topic_ids = sorted(tid for tid in eff_dream_topics if tid not in live_dream_by_id)
        if missing_topic_ids:
            if not callable(check_removed_dream_topics):
                return "dream_topic_removed", []
            try:
                statuses = check_removed_dream_topics(missing_topic_ids)
            except Exception as exc:
                raise _DreamTopicMapReadError(str(exc)) from exc
            for tid in missing_topic_ids:
                info = statuses.get(tid)
                if info is None:
                    return "dream_topic_removed", []
                status_val, tainted_val, now_sensitive = info
                if bool(tainted_val):
                    return "dream_topic_tainted", []
                if str(status_val) == "merged":
                    return "dream_topic_merged", []
                if str(status_val) not in {"active", "dormant"}:
                    return "dream_topic_removed", []
                if now_sensitive and not eff_dream_topics[tid].get("sensitive"):
                    return "dream_topic_marked_sensitive", []
                # Dormant or budget-evicted untainted topics do NOT trigger rebake;
                # the frozen epoch prefix stays byte-identical until normal rebake.

        for tid, live_entry in sorted(live_dream_by_id.items()):
            prev_entry = eff_dream_topics.get(tid)
            rendered_delta_line = str(live_entry.get("delta_line") or live_entry.get("line") or "")
            if live_entry.get("sensitive") and (
                not rule_shown if prev_entry is None else not prev_entry.get("sensitive")
            ):
                return "dream_topic_marked_sensitive", []
            if prev_entry is None:
                changes.append(
                    {
                        "kind": "dream_topic",
                        "action": "add",
                        "topic_id": tid,
                        "title": str(live_entry.get("title") or ""),
                        "active_decisions_sha256": str(live_entry.get("active_decisions_sha256") or ""),
                        "line": rendered_delta_line,
                        "sensitive": bool(live_entry.get("sensitive")),
                    }
                )
            elif _dream_topic_fingerprint(prev_entry) != _dream_topic_fingerprint(live_entry):
                changes.append(
                    {
                        "kind": "dream_topic",
                        "action": "update",
                        "topic_id": tid,
                        "title": str(live_entry.get("title") or ""),
                        "active_decisions_sha256": str(live_entry.get("active_decisions_sha256") or ""),
                        "line": rendered_delta_line,
                        "sensitive": bool(live_entry.get("sensitive")),
                    }
                )

    return None, changes


class Layer2SnapshotManager:
    """Reconcile live Layer-2 context against the conversation's frozen epoch snapshot."""

    def __init__(
        self,
        *,
        config: Layer2SnapshotConfig | None = None,
        logger_: Optional[logging.Logger] = None,
    ) -> None:
        self.config = config or Layer2SnapshotConfig()
        self.logger = logger_ or logger

    def reconcile(
        self,
        *,
        store: Any,
        conversation_id: Optional[str],
        latest_epoch: Optional[Mapping[str, Any]],
        agent_type: str,
        owner_canonical_user_id: Optional[str],
        request_timezone: Optional[str],
        sections: Mapping[str, str],
        load_memory_banks: MemoryBankLoader,
        load_kb_catalog: Optional[KBCatalogLoader] = None,
        check_removed_kb_pages: Optional[KBRemovedPagesChecker] = None,
        kb_catalog_disabled: bool = False,
        load_dream_topic_map: Optional[DreamTopicMapLoader] = None,
        check_removed_dream_topics: Optional[DreamRemovedTopicsChecker] = None,
        require_coremem: bool = True,
        require_usermem: bool = True,
        thread: Optional[Mapping[str, Any]] = None,
        expected_owner_canonical_user_id: Any = _UNSET,
        expected_agent_type: Optional[str] = None,
        min_summary_chars: int = 240,
        context_window_tokens: Optional[int] = None,
        is_top_level: bool = True,
        is_focused: bool = False,
        degraded_sections: Sequence[str] = (),
        max_cas_retries: int = 2,
    ) -> Layer2ReconcileResult:
        """Reconcile live Layer-2 inputs against durable epoch state with strict CAS and fail-safe scoping."""

        def _load_catalog() -> tuple[Optional[Mapping[str, Any]], BankReadStatus]:
            if load_kb_catalog is None:
                return None, "skipped"
            return load_kb_catalog()

        def _load_dream_map(pinned_topic_ids: Sequence[str] = ()) -> tuple[Optional[Mapping[str, Any]], BankReadStatus]:
            if load_dream_topic_map is None:
                return None, "skipped"
            return load_dream_topic_map(pinned_topic_ids)

        degraded_set = set(degraded_sections or ())
        resolved_thread = self._resolve_thread(
            store=store,
            conversation_id=conversation_id,
            thread=thread,
        )
        bound_owner, bound_agent_type = self._resolve_bound_scope(
            store=store,
            thread=resolved_thread,
            expected_owner_canonical_user_id=expected_owner_canonical_user_id,
            expected_agent_type=expected_agent_type,
        )
        live_owner = str(owner_canonical_user_id or "").strip() or None
        can_persist_scope, scope_reason = self._scope_persistence_eligibility(
            store=store,
            conversation_id=conversation_id,
            thread=resolved_thread,
            bound_owner=bound_owner,
            bound_agent_type=bound_agent_type,
            agent_type=agent_type,
            owner_canonical_user_id=live_owner,
            is_top_level=is_top_level,
            is_focused=is_focused,
            degraded_sections=degraded_set,
            has_explicit_scope=(
                expected_owner_canonical_user_id is not _UNSET and bool(str(expected_agent_type or "").strip())
            ),
        )

        # If this is an overflow-degraded turn on an eligible conversation with a matching stored
        # snapshot, render that frozen snapshot minus the degraded sections without mutating the epoch.
        if (
            not can_persist_scope
            and degraded_set
            and isinstance(latest_epoch, Mapping)
            and isinstance(latest_epoch.get("base_snapshot_json"), Mapping)
            and not latest_epoch.get("rebake_required")
            and self._snapshot_matches_scope(
                latest_epoch["base_snapshot_json"],
                agent_type=agent_type,
                owner_canonical_user_id=live_owner,
            )
        ):
            stored_doc = dict(latest_epoch["base_snapshot_json"])
            excluded = sorted(degraded_set | ({"kb_catalog"} if kb_catalog_disabled else set()))
            return Layer2ReconcileResult(
                snapshot_doc=stored_doc,
                snapshot_sha256=str(latest_epoch.get("base_snapshot_sha256") or canonical_snapshot_sha256(stored_doc)),
                snapshot_text=render_layer2_snapshot(stored_doc, exclude_sections=excluded),
                deltas=list(latest_epoch.get("deltas") or []),
                delta_rev=int(latest_epoch.get("delta_rev") or 0),
                snapshot_revision=int(latest_epoch.get("snapshot_revision") or 0),
                context_epoch_id=latest_epoch.get("context_epoch_id"),
                rebaked=False,
                persisted=False,
                ephemeral_reason=scope_reason,
            )

        if not can_persist_scope:
            coremem_rows, usermem_rows, _bank_status = load_memory_banks()
            kb_catalog, _kb_status = _load_catalog()
            dream_map, _dream_status = _load_dream_map()
            return self._ephemeral_result(
                agent_type=agent_type,
                owner_canonical_user_id=live_owner,
                display_timezone=request_timezone,
                sections=sections,
                coremem_rows=coremem_rows,
                usermem_rows=usermem_rows,
                kb_catalog=kb_catalog,
                dream_topic_map=dream_map,
                min_summary_chars=min_summary_chars,
                degraded_sections=degraded_set,
                context_epoch_id=(latest_epoch or {}).get("context_epoch_id") if isinstance(latest_epoch, Mapping) else None,
                ephemeral_reason=scope_reason,
            )

        # Eligible top-level, unfocused, undegraded turn matching the thread's owner and owning agent type.
        delta_cap = self.config.effective_delta_cap(context_window_tokens)
        current_epoch: Optional[Mapping[str, Any]] = latest_epoch

        # If no active epoch exists yet, verify memory bank readiness and first commit an empty
        # placeholder epoch marked rebake_required so any concurrent deletion has an active row
        # to invalidate before we read memory banks and rebake the first frozen snapshot in place.
        if not isinstance(current_epoch, Mapping):
            pre_coremem, pre_usermem, pre_status = load_memory_banks()
            pre_kb, pre_kb_status = _load_catalog()
            pre_dream, pre_dream_status = _load_dream_map()
            banks_ok, bank_reason = self._bank_status_eligibility(
                bank_status=pre_status,
                owner_canonical_user_id=live_owner,
                kb_catalog_status=pre_kb_status,
                dream_topic_map_status=pre_dream_status,
                require_coremem=require_coremem,
                require_usermem=require_usermem,
            )
            if not banks_ok:
                return self._ephemeral_result(
                    agent_type=agent_type,
                    owner_canonical_user_id=live_owner,
                    display_timezone=request_timezone,
                    sections=sections,
                    coremem_rows=pre_coremem,
                    usermem_rows=pre_usermem,
                    kb_catalog=pre_kb,
                    dream_topic_map=pre_dream,
                    min_summary_chars=min_summary_chars,
                    degraded_sections=degraded_set,
                    context_epoch_id=None,
                    ephemeral_reason=bank_reason,
                )
            try:
                current_epoch = store.commit_context_epoch(
                    conversation_id=str(conversation_id),
                    trigger="snapshot_init",
                    expected_epoch_id=None,
                    through_turn_index=0,
                    preserved_suffix_start_turn=1,
                    owner_canonical_user_id=bound_owner,
                    base_snapshot_sha256=None,
                    base_snapshot_json=None,
                    delta_rev=0,
                    deltas=[],
                    rebake_required=True,
                    rebake_reason="snapshot_init",
                )
            except ContextEpochConflictError:
                current_epoch = store.get_latest_context_epoch(str(conversation_id))

        last_coremem_rows: Sequence[Any] = ()
        last_usermem_rows: Sequence[Any] = ()
        last_kb_catalog: Optional[Mapping[str, Any]] = None
        last_dream_map: Optional[Mapping[str, Any]] = None
        for _attempt in range(max(1, int(max_cas_retries)) + 1):
            if not isinstance(current_epoch, Mapping):
                current_epoch = store.get_latest_context_epoch(str(conversation_id))
                if not isinstance(current_epoch, Mapping):
                    break

            # Always load memory banks, KB catalog, and Dream topic map strictly AFTER reading
            # current_epoch (including on CAS retries) so a conflict retry never writes stale rows.
            stored_doc_peek = current_epoch.get("base_snapshot_json")
            stored_deltas_peek = list(current_epoch.get("deltas") or [])
            is_mid_epoch = isinstance(stored_doc_peek, Mapping) and not bool(current_epoch.get("rebake_required"))
            pinned_dream_ids: tuple[str, ...] = ()
            if is_mid_epoch:
                _eff = _effective_state(stored_doc_peek, stored_deltas_peek)
                pinned_dream_ids = tuple(_eff[6].keys())
            coremem_rows, usermem_rows, bank_status = load_memory_banks()
            kb_catalog, kb_catalog_status = _load_catalog()
            dream_map, dream_map_status = _load_dream_map(pinned_dream_ids)
            last_coremem_rows = coremem_rows
            last_usermem_rows = usermem_rows
            last_kb_catalog = kb_catalog
            last_dream_map = dream_map
            banks_ok, bank_reason = self._bank_status_eligibility(
                bank_status=bank_status,
                owner_canonical_user_id=live_owner,
                kb_catalog_status=kb_catalog_status,
                kb_catalog_disabled=kb_catalog_disabled,
                has_stored_kb_catalog=bool(
                    isinstance(current_epoch.get("base_snapshot_json"), Mapping)
                    and isinstance(current_epoch["base_snapshot_json"].get("kb_catalog"), Mapping)
                ),
                dream_topic_map_status=dream_map_status,
                require_coremem=require_coremem,
                require_usermem=require_usermem,
            )
            if not banks_ok:
                return self._ephemeral_result(
                    agent_type=agent_type,
                    owner_canonical_user_id=live_owner,
                    display_timezone=request_timezone,
                    sections=sections,
                    coremem_rows=coremem_rows,
                    usermem_rows=usermem_rows,
                    kb_catalog=kb_catalog,
                    dream_topic_map=dream_map,
                    min_summary_chars=min_summary_chars,
                    degraded_sections=degraded_set,
                    context_epoch_id=current_epoch.get("context_epoch_id"),
                    ephemeral_reason=bank_reason,
                )

            epoch_id = str(current_epoch.get("context_epoch_id") or "")
            snap_rev = int(current_epoch.get("snapshot_revision") or 0)
            delta_rev = int(current_epoch.get("delta_rev") or 0)
            stored_doc = current_epoch.get("base_snapshot_json")
            stored_deltas = list(current_epoch.get("deltas") or [])

            # Case 1: Existing epoch has no frozen snapshot yet (placeholder, upgraded row, or wiped)
            # or explicitly requires a rebake.
            if not isinstance(stored_doc, Mapping) or bool(current_epoch.get("rebake_required")):
                reason = str(current_epoch.get("rebake_reason") or "snapshot_init")
                fresh_doc = self._build_live_doc(
                    agent_type=agent_type,
                    owner_canonical_user_id=live_owner,
                    display_timezone=request_timezone,
                    sections=sections,
                    coremem_rows=coremem_rows,
                    usermem_rows=usermem_rows,
                    kb_catalog=kb_catalog if kb_catalog_status == "loaded" else None,
                    dream_topic_map=dream_map if dream_map_status == "loaded" else None,
                    min_summary_chars=min_summary_chars,
                )
                fresh_sha = canonical_snapshot_sha256(fresh_doc)
                try:
                    committed = store.commit_context_epoch(
                        conversation_id=str(conversation_id),
                        trigger="snapshot_rebake",
                        expected_epoch_id=epoch_id,
                        expected_snapshot_revision=snap_rev,
                        expected_delta_rev=delta_rev,
                        owner_canonical_user_id=bound_owner,
                        base_snapshot_sha256=fresh_sha,
                        base_snapshot_json=fresh_doc,
                        delta_rev=0,
                        deltas=[],
                        in_place_snapshot_only=True,
                    )
                    return self._result_from_epoch(committed, rebaked=True, rebake_reason=reason)
                except ContextEpochConflictError:
                    current_epoch = store.get_latest_context_epoch(str(conversation_id))
                    continue

            # Guard against any pre-existing stored snapshot from an incompatible owner/agent.
            if not self._snapshot_matches_scope(
                stored_doc,
                agent_type=agent_type,
                owner_canonical_user_id=live_owner,
            ):
                return self._ephemeral_result(
                    agent_type=agent_type,
                    owner_canonical_user_id=live_owner,
                    display_timezone=request_timezone,
                    sections=sections,
                    coremem_rows=coremem_rows,
                    usermem_rows=usermem_rows,
                    kb_catalog=kb_catalog,
                    dream_topic_map=dream_map,
                    min_summary_chars=min_summary_chars,
                    degraded_sections=degraded_set,
                    context_epoch_id=epoch_id,
                    ephemeral_reason="stored_snapshot_scope_mismatch",
                )

            # Case 2: Stored snapshot exists -> diff live state against (base + deltas).
            pinned_tz = self._pinned_timezone(current_epoch, fallback_timezone=request_timezone)
            live_doc = self._build_live_doc(
                agent_type=agent_type,
                owner_canonical_user_id=live_owner,
                display_timezone=pinned_tz,
                sections=sections,
                coremem_rows=coremem_rows,
                usermem_rows=usermem_rows,
                kb_catalog=kb_catalog if kb_catalog_status == "loaded" else None,
                dream_topic_map=dream_map if dream_map_status == "loaded" else None,
                min_summary_chars=min_summary_chars,
            )
            try:
                rebake_reason, delta_changes = _diff_against_effective(
                    base_snapshot=stored_doc,
                    deltas=stored_deltas,
                    live_snapshot=live_doc,
                    bank_status=bank_status,
                    kb_catalog_status=kb_catalog_status,
                    kb_catalog_disabled=kb_catalog_disabled,
                    check_removed_kb_pages=check_removed_kb_pages,
                    dream_topic_map_status=dream_map_status,
                    check_removed_dream_topics=check_removed_dream_topics,
                    live_owner=live_owner,
                )
            except (_KBCatalogReadError, _DreamTopicMapReadError) as exc:
                self.logger.warning(
                    "Transient read failed during Layer-2 removal verification; "
                    "using ephemeral snapshot and preserving stored epoch. "
                    "event=layer2_removal_check_failed conversation_id=%s error=%s",
                    conversation_id,
                    exc,
                )
                return self._ephemeral_result(
                    agent_type=agent_type,
                    owner_canonical_user_id=live_owner,
                    display_timezone=request_timezone,
                    sections=sections,
                    coremem_rows=coremem_rows,
                    usermem_rows=usermem_rows,
                    kb_catalog=kb_catalog,
                    dream_topic_map=dream_map,
                    min_summary_chars=min_summary_chars,
                    degraded_sections=degraded_set,
                    context_epoch_id=epoch_id,
                    ephemeral_reason=(
                        "dream_topic_map_read_error"
                        if isinstance(exc, _DreamTopicMapReadError)
                        else "kb_catalog_read_error"
                    ),
                )

            # No changes -> reuse frozen snapshot and deltas byte-identically.
            if rebake_reason is None and not delta_changes:
                return self._result_from_epoch(current_epoch, rebaked=False)

            # Routine mid-epoch addition/edit within delta cap -> append bounded LWW delta.
            if rebake_reason is None and (delta_rev + 1) <= delta_cap:
                try:
                    updated = store.append_context_epoch_delta(
                        conversation_id=str(conversation_id),
                        context_epoch_id=epoch_id,
                        expected_snapshot_revision=snap_rev,
                        expected_delta_rev=delta_rev,
                        delta_entry={"changes": delta_changes},
                    )
                    return self._result_from_epoch(updated, rebaked=False)
                except ContextEpochConflictError:
                    current_epoch = store.get_latest_context_epoch(str(conversation_id))
                    continue

            # Explicit deletion/retraction or delta-cap overflow -> immediate clean rebake.
            effective_reason = rebake_reason or "delta_cap_overflow"
            rebake_dream_map = dream_map
            if pinned_dream_ids and dream_map_status == "loaded":
                fresh_dream_map, fresh_dream_status = _load_dream_map(())
                if fresh_dream_status == "loaded":
                    rebake_dream_map = fresh_dream_map
                else:
                    self.logger.warning(
                        "Second Dream topic map read failed during Layer-2 rebake; "
                        "reusing already-loaded topic map to preserve cache stability. "
                        "event=layer2_dream_rebake_read_fallback conversation_id=%s",
                        conversation_id,
                    )
            fresh_doc = self._build_live_doc(
                agent_type=agent_type,
                owner_canonical_user_id=live_owner,
                display_timezone=request_timezone,
                sections=sections,
                coremem_rows=coremem_rows,
                usermem_rows=usermem_rows,
                kb_catalog=kb_catalog if kb_catalog_status == "loaded" else None,
                dream_topic_map=rebake_dream_map if dream_map_status == "loaded" else None,
                min_summary_chars=min_summary_chars,
            )
            fresh_sha = canonical_snapshot_sha256(fresh_doc)
            try:
                committed = store.commit_context_epoch(
                    conversation_id=str(conversation_id),
                    trigger="snapshot_rebake",
                    expected_epoch_id=epoch_id,
                    expected_snapshot_revision=snap_rev,
                    expected_delta_rev=delta_rev,
                    owner_canonical_user_id=bound_owner,
                    base_snapshot_sha256=fresh_sha,
                    base_snapshot_json=fresh_doc,
                    delta_rev=0,
                    deltas=[],
                    in_place_snapshot_only=True,
                )
                self.logger.info(
                    "Forced immediate Layer-2 snapshot rebake. event=layer2_snapshot_rebaked "
                    "conversation_id=%s context_epoch_id=%s reason=%s snapshot_sha256=%s",
                    conversation_id,
                    committed.get("context_epoch_id") or "-",
                    effective_reason,
                    fresh_sha[:16],
                )
                return self._result_from_epoch(committed, rebaked=True, rebake_reason=effective_reason)
            except ContextEpochConflictError:
                current_epoch = store.get_latest_context_epoch(str(conversation_id))
                continue

        # Exhausted CAS retries -> return clean ephemeral live snapshot rather than stalling the turn.
        self.logger.warning(
            "Layer-2 snapshot CAS retries exhausted; using ephemeral live snapshot for this turn. "
            "event=layer2_snapshot_cas_exhausted conversation_id=%s",
            conversation_id,
        )
        return self._ephemeral_result(
            agent_type=agent_type,
            owner_canonical_user_id=live_owner,
            display_timezone=request_timezone,
            sections=sections,
            coremem_rows=last_coremem_rows,
            usermem_rows=last_usermem_rows,
            kb_catalog=last_kb_catalog,
            dream_topic_map=last_dream_map,
            min_summary_chars=min_summary_chars,
            degraded_sections=degraded_set,
            context_epoch_id=(current_epoch or {}).get("context_epoch_id") if isinstance(current_epoch, Mapping) else None,
            ephemeral_reason="cas_retries_exhausted",
        )

    @staticmethod
    def _resolve_thread(
        *,
        store: Any,
        conversation_id: Optional[str],
        thread: Optional[Mapping[str, Any]],
    ) -> Optional[Mapping[str, Any]]:
        if isinstance(thread, Mapping):
            return thread
        if conversation_id and store is not None and callable(getattr(store, "get_thread", None)):
            fetched = store.get_thread(str(conversation_id))
            if isinstance(fetched, Mapping):
                return fetched
        return None

    @staticmethod
    def _resolve_bound_scope(
        *,
        store: Any,
        thread: Optional[Mapping[str, Any]],
        expected_owner_canonical_user_id: Any,
        expected_agent_type: Optional[str],
    ) -> tuple[Optional[str], str]:
        if expected_owner_canonical_user_id is not _UNSET:
            bound_owner = str(expected_owner_canonical_user_id or "").strip() or None
        elif isinstance(thread, Mapping):
            bound_owner = str(thread.get("owner_canonical_user_id") or "").strip() or None
        else:
            bound_owner = None

        bound_agent_type = str(expected_agent_type or "").strip()
        if not bound_agent_type and isinstance(thread, Mapping):
            bound_agent_type = str(thread.get("owner_named_agent_type") or "").strip()
        if (
            not bound_agent_type
            and isinstance(thread, Mapping)
            and thread.get("root_task_id")
            and store is not None
            and callable(getattr(store, "get_turn_by_task_id", None))
        ):
            root_turn = store.get_turn_by_task_id(str(thread["root_task_id"]))
            if isinstance(root_turn, Mapping):
                bound_agent_type = str(root_turn.get("owner_named_agent_type") or "").strip()

        return bound_owner, bound_agent_type

    @staticmethod
    def _build_live_doc(
        *,
        agent_type: str,
        owner_canonical_user_id: Optional[str],
        display_timezone: Optional[str],
        sections: Mapping[str, str],
        coremem_rows: Sequence[Any],
        usermem_rows: Sequence[Any],
        min_summary_chars: int,
        kb_catalog: Optional[Mapping[str, Any]] = None,
        dream_topic_map: Optional[Mapping[str, Any]] = None,
    ) -> dict[str, Any]:
        return build_layer2_snapshot_document(
            agent_type=agent_type,
            owner_canonical_user_id=owner_canonical_user_id,
            display_timezone=display_timezone,
            sections=sections,
            coremem_facts=build_fact_entries(
                coremem_rows,
                bank=COREMEM_BANK,
                display_timezone_name=display_timezone,
                min_summary_chars=min_summary_chars,
            ),
            usermem_facts=build_fact_entries(
                usermem_rows,
                bank=USERMEM_BANK,
                display_timezone_name=display_timezone,
                min_summary_chars=min_summary_chars,
            ),
            kb_catalog=kb_catalog,
            dream_topic_map=dream_topic_map,
        )

    def _ephemeral_result(
        self,
        *,
        agent_type: str,
        owner_canonical_user_id: Optional[str],
        display_timezone: Optional[str],
        sections: Mapping[str, str],
        coremem_rows: Sequence[Any],
        usermem_rows: Sequence[Any],
        min_summary_chars: int,
        degraded_sections: set[str],
        context_epoch_id: Optional[str],
        ephemeral_reason: Optional[str],
        kb_catalog: Optional[Mapping[str, Any]] = None,
        dream_topic_map: Optional[Mapping[str, Any]] = None,
    ) -> Layer2ReconcileResult:
        live_doc = self._build_live_doc(
            agent_type=agent_type,
            owner_canonical_user_id=owner_canonical_user_id,
            display_timezone=display_timezone,
            sections=sections,
            coremem_rows=coremem_rows,
            usermem_rows=usermem_rows,
            kb_catalog=kb_catalog,
            dream_topic_map=dream_topic_map,
            min_summary_chars=min_summary_chars,
        )
        return Layer2ReconcileResult(
            snapshot_doc=live_doc,
            snapshot_sha256=canonical_snapshot_sha256(live_doc),
            snapshot_text=render_layer2_snapshot(live_doc, exclude_sections=sorted(degraded_sections)),
            deltas=[],
            delta_rev=0,
            snapshot_revision=0,
            context_epoch_id=context_epoch_id,
            rebaked=False,
            persisted=False,
            ephemeral_reason=ephemeral_reason,
        )

    @staticmethod
    def _pinned_timezone(
        epoch: Optional[Mapping[str, Any]],
        *,
        fallback_timezone: Optional[str],
    ) -> Optional[str]:
        if isinstance(epoch, Mapping):
            stored = epoch.get("base_snapshot_json")
            if isinstance(stored, Mapping):
                tz = str(stored.get("display_timezone") or "").strip()
                if tz:
                    return tz
        return fallback_timezone

    @staticmethod
    def _snapshot_matches_scope(
        stored_doc: Mapping[str, Any],
        *,
        agent_type: str,
        owner_canonical_user_id: Optional[str],
    ) -> bool:
        stored_agent = str(stored_doc.get("agent_type") or "").strip()
        live_agent = str(agent_type or "").strip()
        if stored_agent and live_agent and stored_agent != live_agent:
            return False
        stored_owner = str(stored_doc.get("owner_canonical_user_id") or "").strip()
        live_owner = str(owner_canonical_user_id or "").strip()
        return stored_owner == live_owner

    @staticmethod
    def _scope_persistence_eligibility(
        *,
        store: Any,
        conversation_id: Optional[str],
        thread: Optional[Mapping[str, Any]],
        bound_owner: Optional[str],
        bound_agent_type: str,
        agent_type: str,
        owner_canonical_user_id: Optional[str],
        is_top_level: bool,
        is_focused: bool,
        degraded_sections: set[str],
        has_explicit_scope: bool,
    ) -> tuple[bool, Optional[str]]:
        if not conversation_id:
            return False, "no_conversation_id"
        if not is_top_level:
            return False, "delegated_subtask"
        if is_focused:
            return False, "focused_turn"
        if degraded_sections:
            return False, "degraded_recovery_turn"
        if store is None or not callable(getattr(store, "commit_context_epoch", None)):
            return False, "store_unsupported"
        if thread is None and not has_explicit_scope:
            return False, "thread_not_found"
        if str(bound_owner or "") != str(owner_canonical_user_id or ""):
            return False, "owner_mismatch"
        live_agent_type = str(agent_type or "").strip()
        if not bound_agent_type:
            return False, "owner_agent_type_unknown"
        if live_agent_type != bound_agent_type:
            return False, "agent_type_mismatch"
        return True, None

    @staticmethod
    def _bank_status_eligibility(
        *,
        bank_status: Mapping[str, BankReadStatus],
        owner_canonical_user_id: Optional[str],
        kb_catalog_status: BankReadStatus = "skipped",
        kb_catalog_disabled: bool = False,
        has_stored_kb_catalog: bool = False,
        dream_topic_map_status: BankReadStatus = "skipped",
        require_coremem: bool = True,
        require_usermem: bool = True,
    ) -> tuple[bool, Optional[str]]:
        coremem_status = bank_status.get(COREMEM_BANK)
        usermem_status = bank_status.get(USERMEM_BANK)
        if coremem_status == "error" or usermem_status == "error":
            return False, "memory_read_error"
        if kb_catalog_status == "error":
            return False, "kb_catalog_read_error"
        if dream_topic_map_status == "error":
            return False, "dream_topic_map_read_error"
        if require_coremem and coremem_status != "loaded":
            return False, "memory_not_loaded"
        if require_usermem and owner_canonical_user_id and usermem_status != "loaded":
            return False, "memory_not_loaded"
        if (
            coremem_status != "loaded"
            and usermem_status != "loaded"
            and kb_catalog_status != "loaded"
            and dream_topic_map_status != "loaded"
            and not (kb_catalog_disabled and has_stored_kb_catalog)
        ):
            return False, "memory_not_loaded"
        return True, None

    @staticmethod
    def _result_from_epoch(
        epoch: Mapping[str, Any],
        *,
        rebaked: bool,
        rebake_reason: Optional[str] = None,
    ) -> Layer2ReconcileResult:
        doc = dict(epoch.get("base_snapshot_json") or {})
        sha = str(epoch.get("base_snapshot_sha256") or canonical_snapshot_sha256(doc))
        return Layer2ReconcileResult(
            snapshot_doc=doc,
            snapshot_sha256=sha,
            snapshot_text=render_layer2_snapshot(doc),
            deltas=list(epoch.get("deltas") or []),
            delta_rev=int(epoch.get("delta_rev") or 0),
            snapshot_revision=int(epoch.get("snapshot_revision") or 0),
            context_epoch_id=epoch.get("context_epoch_id"),
            rebaked=rebaked,
            rebake_reason=rebake_reason,
            persisted=True,
        )


__all__ = [
    "BankReadStatus",
    "DEFAULT_FRONTIER_MAX_DELTAS",
    "DEFAULT_SMALL_MODEL_MAX_DELTAS",
    "DEFAULT_SMALL_MODEL_WINDOW_THRESHOLD",
    "DreamRemovedTopicsChecker",
    "DreamTopicMapLoader",
    "KBCatalogLoader",
    "KBRemovedPagesChecker",
    "LAYER2_SNAPSHOT_SCHEMA_VERSION",
    "Layer2FactEntry",
    "Layer2ReconcileResult",
    "Layer2SnapshotConfig",
    "Layer2SnapshotManager",
    "MemoryBankLoader",
    "ORDERED_LAYER2_SECTION_KEYS",
    "build_fact_entries",
    "build_layer2_snapshot_document",
    "canonical_snapshot_sha256",
    "consolidate_active_deltas",
    "neutralize_context_delta_tags",
    "render_context_deltas",
    "render_layer2_snapshot",
]
