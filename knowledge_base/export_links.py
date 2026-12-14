"""Code-aware ``[[wikilink]]`` parsing, redirect resolution, and vault rewriting.

Shared by the Markdown vault exporter and the static HTML exporter so both
resolve free-text targets, ``team/`` prefixes, redirects, table rows, and
code blocks identically to ``knowledge_base.text``.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass

from markdown_it import MarkdownIt

from knowledge_base.text import slugify
from knowledge_base.vocabulary import KnowledgeSpace

# Accepts both `[[target|label]]` and Obsidian's table-escaped `[[target\|label]]`.
WIKILINK_RE = re.compile(r"\[\[([^\[\]|\n]{1,200}?)(?:\\?\|([^\[\]\n]{0,200}))?\]\]")
_UNESCAPED_PIPE_RE = re.compile(r"(?<!\\)\|")
_LINE_SPLIT_RE = re.compile(r"[^\r\n]*(?:\r\n|\r|\n|$)")
_MAX_REDIRECT_HOPS = 5

# Block-only CommonMark + GFM table parser so table rows, fenced/indented code blocks,
# and inline text boundaries always agree with the HTML renderer (C25).
_BLOCK_PARSER = MarkdownIt("commonmark", {"html": False, "linkify": False}).enable("table")
_BLOCK_PARSER.core.ruler.disable(["inline"])

PageTarget = tuple[KnowledgeSpace, str]


@dataclass(frozen=True)
class ParsedWikilink:
    """One valid ``[[wikilink]]`` found outside code spans and fenced code blocks."""

    raw: str
    raw_target: str
    label: str
    target_space: KnowledgeSpace
    target_slug: str


def parse_wikilink_parts(
    source_space: KnowledgeSpace,
    raw_target: str,
    raw_label: str | None = None,
    *,
    raw: str = "",
) -> ParsedWikilink | None:
    """Resolve one ``[[target|label]]`` using ``knowledge_base.text`` space and slug rules."""

    written = raw_target.strip()
    if not written:
        return None
    if "/" in written:
        space_part, _, rest = written.partition("/")
        space_slug = slugify(space_part)
        try:
            target_space = KnowledgeSpace(space_slug)
        except ValueError:
            return None
        target_slug = slugify(rest)
    else:
        target_space = source_space
        target_slug = slugify(written)
    if not target_slug:
        return None
    if target_space is KnowledgeSpace.PERSONAL and source_space is KnowledgeSpace.TEAM:
        return None
    label = raw_label.strip() if raw_label is not None and raw_label.strip() else written
    return ParsedWikilink(
        raw=raw or (f"[[{raw_target}|{raw_label}]]" if raw_label is not None else f"[[{raw_target}]]"),
        raw_target=written,
        label=label,
        target_space=target_space,
        target_slug=target_slug,
    )


def resolve_redirect_target(
    source_space: KnowledgeSpace,
    target: PageTarget,
    redirects: Mapping[PageTarget, PageTarget],
) -> PageTarget:
    """Follow merged-page redirects with a hop bound and team/personal space guard."""

    current = target
    seen: set[PageTarget] = set()
    for _ in range(_MAX_REDIRECT_HOPS):
        if current in seen:
            break
        seen.add(current)
        next_target = redirects.get(current)
        if next_target is None:
            break
        if source_space is KnowledgeSpace.TEAM and next_target[0] is KnowledgeSpace.PERSONAL:
            break
        current = next_target
    return current


def _split_markdown_lines(body: str) -> list[str]:
    """Split ``body`` on CR/LF boundaries matching ``markdown-it-py`` line numbers."""

    lines = _LINE_SPLIT_RE.findall(body)
    if lines and lines[-1] == "":
        lines.pop()
    return lines


def _escape_wikilink_pipes_text(plain: str) -> str:
    def _escape_match(match: re.Match[str]) -> str:
        label = match.group(2)
        if label is None:
            return match.group(0)
        safe_label = _UNESCAPED_PIPE_RE.sub(r"\\|", label)
        return f"[[{match.group(1)}\\|{safe_label}]]"

    return WIKILINK_RE.sub(_escape_match, plain)


def _transform_non_fence_segment(
    segment: str,
    replace_plain: Callable[[str], str],
) -> str:
    """Apply ``replace_plain`` only outside inline backtick code spans."""

    parts: list[str] = []
    pos = 0
    length = len(segment)
    while pos < length:
        tick_start = segment.find("`", pos)
        if tick_start == -1:
            parts.append(replace_plain(segment[pos:]))
            break
        if tick_start > pos:
            parts.append(replace_plain(segment[pos:tick_start]))
        tick_end = tick_start
        while tick_end < length and segment[tick_end] == "`":
            tick_end += 1
        delim = segment[tick_start:tick_end]
        close = _find_closing_backticks(segment, tick_end, len(delim))
        if close == -1:
            # Unmatched backtick run: treat backticks as literal text and continue after them.
            parts.append(delim)
            pos = tick_end
            continue
        parts.append(segment[tick_start : close + len(delim)])
        pos = close + len(delim)
    return "".join(parts)


def _find_closing_backticks(text: str, start: int, delim_len: int) -> int:
    pos = start
    length = len(text)
    while pos < length:
        idx = text.find("`", pos)
        if idx == -1:
            return -1
        end = idx
        while end < length and text[end] == "`":
            end += 1
        if end - idx == delim_len:
            return idx
        pos = end
    return -1


def _classify_markdown_blocks(body: str, lines: list[str]) -> tuple[list[tuple[int, int]], set[int]]:
    """Return sorted disjoint inline-text line spans and GFM table-row line indices."""

    tokens = _BLOCK_PARSER.parse(body)
    if "[[" in body and "|" in body:
        # Escaping wikilink pipes on non-code lines lets markdown-it recognize table header
        # rows whose own wikilink aliases carry unescaped '|'.
        code_lines = {
            line_no
            for tok in tokens
            if tok.type in {"fence", "code_block"} and tok.map
            for line_no in range(tok.map[0], tok.map[1])
        }
        probe_lines = [
            line
            if (idx in code_lines or "[[" not in line or "|" not in line)
            else _transform_non_fence_segment(line, _escape_wikilink_pipes_text)
            for idx, line in enumerate(lines)
        ]
        probe = "".join(probe_lines)
        if probe != body:
            tokens = _BLOCK_PARSER.parse(probe)

    table_lines = {
        line_no
        for tok in tokens
        if tok.type == "tr_open" and tok.map
        for line_no in range(tok.map[0], tok.map[1])
    }
    inline_spans = sorted({(tok.map[0], tok.map[1]) for tok in tokens if tok.type == "inline" and tok.map})
    return inline_spans, table_lines


def _transform_outside_code_with_context(
    body: str,
    replace_plain: Callable[[str, bool], str],
) -> str:
    """Transform Markdown inside parsed inline blocks, preserving code blocks and inline code spans."""

    if not body:
        return ""
    lines = _split_markdown_lines(body)
    inline_spans, table_lines = _classify_markdown_blocks(body, lines)
    if not inline_spans:
        return body

    output: list[str] = []
    cursor = 0
    total = len(lines)
    for start, end in inline_spans:
        clamped_start = max(cursor, min(start, total))
        clamped_end = max(clamped_start, min(end, total))
        if clamped_start > cursor:
            output.extend(lines[cursor:clamped_start])
        if clamped_end > clamped_start:
            in_table = clamped_start in table_lines
            segment = "".join(lines[clamped_start:clamped_end])
            output.append(
                _transform_non_fence_segment(
                    segment,
                    lambda plain, flag=in_table: replace_plain(plain, flag),
                )
            )
            cursor = clamped_end
    if cursor < total:
        output.extend(lines[cursor:])
    return "".join(output)


def transform_outside_code(body: str, replace_plain: Callable[[str], str]) -> str:
    """Transform Markdown text while leaving fenced/indented code blocks and inline code spans untouched."""

    return _transform_outside_code_with_context(body, lambda plain, _in_table: replace_plain(plain))


def extract_wikilinks(source_space: KnowledgeSpace, body: str) -> list[ParsedWikilink]:
    """Extract all valid ``[[wikilinks]]`` outside code blocks and inline code spans, in order."""

    if "[[" not in body:
        return []
    found: list[ParsedWikilink] = []

    def _collect(plain: str) -> str:
        for match in WIKILINK_RE.finditer(plain):
            parsed = parse_wikilink_parts(
                source_space,
                match.group(1),
                match.group(2),
                raw=match.group(0),
            )
            if parsed is not None:
                found.append(parsed)
        return plain

    transform_outside_code(body, _collect)
    return found


def protect_table_wikilinks(body: str) -> str:
    """Escape wikilink label pipes on GFM table rows so table parsers keep the cell intact."""

    if "[[" not in body or "|" not in body:
        return body

    def _protect(plain: str, in_table_row: bool) -> str:
        if not in_table_row:
            return plain
        return _escape_wikilink_pipes_text(plain)

    return _transform_outside_code_with_context(body, _protect)


def rewrite_vault_wikilinks(
    source_space: KnowledgeSpace,
    body: str,
    *,
    vault_paths: Mapping[PageTarget, str],
    redirects: Mapping[PageTarget, PageTarget],
) -> str:
    """Rewrite resolved ``[[wikilinks]]`` to explicit vault paths with original words as alias.

    Links inside code spans or fenced/indented code blocks stay untouched. Links on
    GFM table rows use ``\\|`` so Obsidian keeps the table cell intact. Links whose
    targets are missing or outside the export stay as plain unresolved links.
    """

    if "[[" not in body:
        return body

    def _replace_plain(plain: str, in_table_row: bool) -> str:
        def _replace_match(match: re.Match[str]) -> str:
            parsed = parse_wikilink_parts(
                source_space,
                match.group(1),
                match.group(2),
                raw=match.group(0),
            )
            if parsed is None:
                return match.group(0)
            resolved = resolve_redirect_target(
                source_space,
                (parsed.target_space, parsed.target_slug),
                redirects,
            )
            vault_target = vault_paths.get(resolved)
            if vault_target is None:
                return match.group(0)
            if parsed.label == vault_target:
                return f"[[{vault_target}]]"
            if in_table_row:
                safe_label = _UNESCAPED_PIPE_RE.sub(r"\\|", parsed.label)
                return f"[[{vault_target}\\|{safe_label}]]"
            return f"[[{vault_target}|{parsed.label}]]"

        return WIKILINK_RE.sub(_replace_match, plain)

    return _transform_outside_code_with_context(body, _replace_plain)
