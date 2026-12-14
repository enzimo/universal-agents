"""Code-aware ``[[wikilink]]`` parsing, redirect resolution, and vault rewriting.

Shared by the Markdown vault exporter and the static HTML exporter so both
resolve free-text targets, ``team/`` prefixes, redirects, table rows, and
code blocks identically to ``knowledge_base.text``.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass

from knowledge_base.text import slugify
from knowledge_base.vocabulary import KnowledgeSpace

# Accepts both `[[target|label]]` and Obsidian's table-escaped `[[target\|label]]`.
WIKILINK_RE = re.compile(r"\[\[([^\[\]|\n]{1,200}?)(?:\\?\|([^\[\]\n]{0,200}))?\]\]")
_FENCE_OPEN_RE = re.compile(r"^[ ]{0,3}(`{3,}|~{3,})")
_BLOCKQUOTE_PREFIX_RE = re.compile(r"^(?:[ ]{0,3}>[ ]?)+")
_TABLE_ALIGN_CELL_RE = re.compile(r"^[ \t]*:?-{1,}:?[ \t]*$")
_UNESCAPED_PIPE_RE = re.compile(r"(?<!\\)\|")
_MAX_REDIRECT_HOPS = 5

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


def _is_closing_fence(line: str, fence_char: str, fence_len: int) -> bool:
    stripped = line.lstrip(" ")
    leading_spaces = len(line) - len(stripped)
    if leading_spaces > 3:
        return False
    body = stripped.rstrip("\r\n")
    trimmed = body.rstrip(" \t")
    return len(trimmed) >= fence_len and all(ch == fence_char for ch in trimmed)


def _strip_blockquote_prefix(line: str) -> str:
    return _BLOCKQUOTE_PREFIX_RE.sub("", line)


def _is_table_delimiter_line(line: str) -> bool:
    stripped = _strip_blockquote_prefix(line).strip()
    if "|" not in stripped or "-" not in stripped:
        return False
    inner = stripped.strip("|")
    if not inner:
        return False
    return all(bool(_TABLE_ALIGN_CELL_RE.match(cell)) for cell in inner.split("|"))


def _table_row_flags(lines: list[str]) -> list[bool]:
    """Identify header and body rows of GFM tables inside one non-blank line block."""

    flags = [False] * len(lines)
    idx = 0
    total = len(lines)
    while idx + 1 < total:
        header = _strip_blockquote_prefix(lines[idx]).strip()
        if "|" in header and _is_table_delimiter_line(lines[idx + 1]):
            flags[idx] = True
            row = idx + 2
            while row < total:
                row_text = _strip_blockquote_prefix(lines[row]).strip()
                if not row_text or "|" not in row_text:
                    break
                flags[row] = True
                row += 1
            idx = row
            continue
        idx += 1
    return flags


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


def _opening_fence(line: str) -> tuple[str, int] | None:
    match = _FENCE_OPEN_RE.match(line)
    if match is None:
        return None
    fence = match.group(1)
    # CommonMark: backtick info strings cannot contain backticks.
    if fence[0] == "`" and "`" in line[match.end() :]:
        return None
    return fence[0], len(fence)


def _transform_paragraph_block(
    lines: list[str],
    replace_plain: Callable[[str, bool], str],
) -> str:
    """Transform one non-blank block, distinguishing GFM table rows from normal text."""

    flags = _table_row_flags(lines)
    if not any(flags):
        return _transform_non_fence_segment(
            "".join(lines),
            lambda plain: replace_plain(plain, False),
        )
    parts: list[str] = []
    normal_chunk: list[str] = []
    for line, is_table_row in zip(lines, flags):
        if is_table_row:
            if normal_chunk:
                parts.append(
                    _transform_non_fence_segment(
                        "".join(normal_chunk),
                        lambda plain: replace_plain(plain, False),
                    )
                )
                normal_chunk.clear()
            parts.append(
                _transform_non_fence_segment(
                    line,
                    lambda plain: replace_plain(plain, True),
                )
            )
        else:
            normal_chunk.append(line)
    if normal_chunk:
        parts.append(
            _transform_non_fence_segment(
                "".join(normal_chunk),
                lambda plain: replace_plain(plain, False),
            )
        )
    return "".join(parts)


def _flush_paragraph_block(
    output: list[str],
    block_buffer: list[str],
    replace_plain: Callable[[str, bool], str],
) -> None:
    if not block_buffer:
        return
    output.append(_transform_paragraph_block(block_buffer, replace_plain))
    block_buffer.clear()


def _transform_outside_code_with_context(
    body: str,
    replace_plain: Callable[[str, bool], str],
) -> str:
    """Transform Markdown outside code fences and inline code spans, scoped per blank-line block."""

    if not body:
        return ""
    output: list[str] = []
    block_buffer: list[str] = []
    fence_char = ""
    fence_len = 0

    for line in body.splitlines(keepends=True):
        if fence_char:
            output.append(line)
            if _is_closing_fence(line, fence_char, fence_len):
                fence_char, fence_len = "", 0
            continue
        opened = _opening_fence(line)
        if opened is not None:
            _flush_paragraph_block(output, block_buffer, replace_plain)
            fence_char, fence_len = opened
            output.append(line)
            continue
        if not line.strip():
            # Flush at blank lines so unmatched backticks never pair across paragraphs.
            _flush_paragraph_block(output, block_buffer, replace_plain)
            output.append(line)
            continue
        block_buffer.append(line)

    _flush_paragraph_block(output, block_buffer, replace_plain)
    return "".join(output)


def transform_outside_code(body: str, replace_plain: Callable[[str], str]) -> str:
    """Transform Markdown text while leaving fenced code blocks and inline code spans untouched."""

    return _transform_outside_code_with_context(body, lambda plain, _in_table: replace_plain(plain))


def extract_wikilinks(source_space: KnowledgeSpace, body: str) -> list[ParsedWikilink]:
    """Extract all valid ``[[wikilinks]]`` outside code spans and fenced code blocks, in order."""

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

    def _protect(plain: str, in_table_row: bool) -> str:
        if not in_table_row:
            return plain

        def _escape_match(match: re.Match[str]) -> str:
            label = match.group(2)
            if label is None:
                return match.group(0)
            safe_label = _UNESCAPED_PIPE_RE.sub(r"\\|", label)
            return f"[[{match.group(1)}\\|{safe_label}]]"

        return WIKILINK_RE.sub(_escape_match, plain)

    return _transform_outside_code_with_context(body, _protect)


def rewrite_vault_wikilinks(
    source_space: KnowledgeSpace,
    body: str,
    *,
    vault_paths: Mapping[PageTarget, str],
    redirects: Mapping[PageTarget, PageTarget],
) -> str:
    """Rewrite resolved ``[[wikilinks]]`` to explicit vault paths with original words as alias.

    Links inside code spans or fenced code blocks stay untouched. Links on GFM
    table rows use ``\\|`` so Obsidian keeps the table cell intact. Links whose
    targets are missing or outside the export stay as plain unresolved links.
    """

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
