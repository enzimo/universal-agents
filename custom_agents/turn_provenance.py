"""Structural recall-loop fencing and turn provenance utilities.

Injected memory banks, knowledge catalog summaries, and mid-epoch deltas are
wrapped in explicit read-only XML-style fences so downstream memory-review
extraction can strip recalled context structurally before scanning for new
person-authored facts. Neutralizing literal fence tags inside stored content
prevents untrusted text from closing or forging those wrappers.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

CONTEXT_DELTA_TAG = "context_delta"
KB_DELTA_TAG = "kb_delta"
RECALLED_MEMORY_TAG = "recalled_memory"
KNOWLEDGE_CATALOG_TAG = "knowledge_catalog"

STRUCTURAL_FENCE_TAGS: tuple[str, ...] = (
    CONTEXT_DELTA_TAG,
    KB_DELTA_TAG,
    RECALLED_MEMORY_TAG,
    KNOWLEDGE_CATALOG_TAG,
)

_FENCE_TAG_PATTERN_CACHE: dict[tuple[str, ...], tuple[re.Pattern[str], re.Pattern[str]]] = {}


def _compile_fence_patterns(tags: Sequence[str]) -> tuple[re.Pattern[str], re.Pattern[str]]:
    key = tuple(sorted({str(tag).strip().lower() for tag in tags if str(tag).strip()}))
    cached = _FENCE_TAG_PATTERN_CACHE.get(key)
    if cached is not None:
        return cached
    alternation = "|".join(re.escape(tag) for tag in key)
    full_re = re.compile(rf"<\s*(/?)\s*((?:{alternation})\b[^>]*)>", re.IGNORECASE)
    partial_re = re.compile(rf"<\s*(/?)\s*((?:{alternation})\b)", re.IGNORECASE)
    compiled = (full_re, partial_re)
    _FENCE_TAG_PATTERN_CACHE[key] = compiled
    return compiled


def neutralize_fence_tags(
    text: str,
    *,
    tags: Sequence[str] = STRUCTURAL_FENCE_TAGS,
) -> str:
    """Neutralize literal structural fence or delta tags inside rendered content."""

    raw = str(text or "")
    if not raw or not tags:
        return raw
    full_re, partial_re = _compile_fence_patterns(tags)
    neutralized = full_re.sub(
        lambda match: f"&lt;{match.group(1)}{match.group(2)}&gt;",
        raw,
    )
    return partial_re.sub(
        lambda match: f"&lt;{match.group(1)}{match.group(2)}",
        neutralized,
    )


def wrap_recalled_memory_block(bank: str, body: str) -> str:
    """Wrap a rendered recalled memory bank in a read-only structural fence."""

    clean_bank = re.sub(r"[^a-zA-Z0-9_-]", "", str(bank or "").strip()) or "memory"
    safe_body = neutralize_fence_tags(body).strip()
    if not safe_body:
        return ""
    return f'<recalled_memory bank="{clean_bank}" read_only="true">\n{safe_body}\n</recalled_memory>'


def wrap_knowledge_catalog_block(body: str) -> str:
    """Wrap a rendered knowledge catalog or recall block in a read-only structural fence."""

    safe_body = neutralize_fence_tags(body).strip()
    if not safe_body:
        return ""
    return f'<knowledge_catalog read_only="true">\n{safe_body}\n</knowledge_catalog>'


_STRIP_BLOCK_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(
        rf"<\s*{re.escape(tag)}\b[^>]*>.*?<\s*/\s*{re.escape(tag)}\s*>",
        re.IGNORECASE | re.DOTALL,
    )
    for tag in STRUCTURAL_FENCE_TAGS
)
_STRIP_UNCLOSED_PATTERN = re.compile(
    rf"<\s*(?:{'|'.join(re.escape(tag) for tag in STRUCTURAL_FENCE_TAGS)})\b[^>]*>.*\Z",
    re.IGNORECASE | re.DOTALL,
)
_STRIP_STRAY_TAG_PATTERN = re.compile(
    rf"<\s*/?\s*(?:{'|'.join(re.escape(tag) for tag in STRUCTURAL_FENCE_TAGS)})\b[^>]*>",
    re.IGNORECASE,
)


def strip_recall_loop_fences(text: str) -> str:
    """Remove fenced recalled-memory, knowledge-catalog, and delta blocks from text.

    Used before extracting new memory candidates so recalled facts or catalog
    summaries echoed into prompts or transcripts never feed back into memory.
    """

    cleaned = str(text or "")
    if not cleaned:
        return ""
    for pattern in _STRIP_BLOCK_PATTERNS:
        cleaned = pattern.sub("", cleaned)
    cleaned = _STRIP_UNCLOSED_PATTERN.sub("", cleaned)
    cleaned = _STRIP_STRAY_TAG_PATTERN.sub("", cleaned)
    # Collapse excess blank lines created by stripped blocks.
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


__all__ = [
    "CONTEXT_DELTA_TAG",
    "KB_DELTA_TAG",
    "KNOWLEDGE_CATALOG_TAG",
    "RECALLED_MEMORY_TAG",
    "STRUCTURAL_FENCE_TAGS",
    "neutralize_fence_tags",
    "strip_recall_loop_fences",
    "wrap_knowledge_catalog_block",
    "wrap_recalled_memory_block",
]
