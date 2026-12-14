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
from markdown_it.rules_block import StateBlock

from knowledge_base.text import slugify
from knowledge_base.vocabulary import KnowledgeSpace

# Accepts both `[[target|label]]` and Obsidian's table-escaped `[[target\|label]]`.
WIKILINK_RE = re.compile(r"\[\[([^\[\]|\n]{1,200}?)(?:\\?\|([^\[\]\n]{0,200}))?\]\]")
_UNESCAPED_PIPE_RE = re.compile(r"(?<!\\)\|")
_LINE_SPLIT_RE = re.compile(r"[^\r\n]*(?:\r\n|\r|\n|$)")
_MAX_REDIRECT_HOPS = 5

# Shared nesting cap matching markdown-it's default preset so deeply nested lists/quotes
# (beyond CommonMark preset's 20-level cap, which stops at 10 list levels) never drop text (C29).
MARKDOWN_MAX_NESTING = 100


def math_block_rule(state: StateBlock, start_line: int, end_line: int, silent: bool) -> bool:
    """Block rule recognizing ``$$ ... $$`` math blocks (shared by link scanner and HTML export)."""

    pos = state.bMarks[start_line] + state.tShift[start_line]
    maximum = state.eMarks[start_line]
    first = state.src[pos:maximum].strip()
    if not first.startswith("$$"):
        return False
    if first != "$$" and first.endswith("$$") and len(first) > 4:
        if silent:
            return True
        token = state.push("offline_math_block", "div", 0)
        token.content = first[2:-2].strip()
        token.map = [start_line, start_line + 1]
        state.line = start_line + 1
        return True
    if first != "$$":
        return False
    next_line = start_line + 1
    found = False
    while next_line < end_line:
        line_pos = state.bMarks[next_line] + state.tShift[next_line]
        line_max = state.eMarks[next_line]
        if state.src[line_pos:line_max].strip() == "$$":
            found = True
            break
        next_line += 1
    if not found:
        return False
    if silent:
        return True
    lines = [
        state.src[state.bMarks[idx] : state.eMarks[idx]]
        for idx in range(start_line + 1, next_line)
    ]
    token = state.push("offline_math_block", "div", 0)
    token.content = "\n".join(lines).strip()
    token.map = [start_line, next_line + 1]
    state.line = next_line + 1
    return True


def find_inline_math_end(src: str, start: int, pos_max: int) -> int:
    """Find the closing ``$`` for an inline math span starting after ``$`` at ``start - 1``."""

    end = start
    while end < pos_max:
        ch = src[end]
        if ch == "\n":
            return -1
        if ch == "$" and src[end - 1] != "\\":
            if src[end - 1] in (" ", "\t"):
                return -1
            # Standard Pandoc/KaTeX guard so currency amounts like "$5-$10" are not parsed as math.
            if end + 1 < pos_max and src[end + 1].isdigit():
                return -1
            return end
        end += 1
    return -1


def match_inline_math_end(src: str, pos: int, pos_max: int) -> int:
    """Return closing ``$`` index if ``src[pos]`` starts an inline math span, else ``-1``."""

    if src[pos] != "$" or (pos > 0 and src[pos - 1] == "\\"):
        return -1
    if pos + 1 >= pos_max or src[pos + 1] in ("$", " ", "\t", "\n"):
        return -1
    end = find_inline_math_end(src, pos + 1, pos_max)
    if end == -1 or end == pos + 1:
        return -1
    return end


# Block-only CommonMark + GFM table + math-block parser so table rows, fenced/indented
# code blocks, math blocks, and inline text boundaries agree with the HTML renderer (C25, C29, C32).
_BLOCK_PARSER = MarkdownIt(
    "commonmark",
    {"html": False, "linkify": False, "maxNesting": MARKDOWN_MAX_NESTING},
).enable("table")
_BLOCK_PARSER.block.ruler.before(
    "fence",
    "offline_math_block",
    math_block_rule,
    {"alt": ["paragraph", "reference", "blockquote"]},
)
_BLOCK_PARSER.core.ruler.disable(["inline"])

PageTarget = tuple[KnowledgeSpace, str]


@dataclass(frozen=True)
class MarkdownBlockLayout:
    """Pre-classified inline spans and GFM table-row lines for one Markdown body (C30)."""

    lines: tuple[str, ...]
    inline_spans: tuple[tuple[int, int], ...]
    table_lines: frozenset[int]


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


def _next_inline_verbatim_pos(segment: str, start: int) -> int:
    tick = segment.find("`", start)
    dollar = segment.find("$", start)
    if tick == -1:
        return dollar
    if dollar == -1:
        return tick
    return tick if tick < dollar else dollar


def _match_inline_verbatim_end(segment: str, special: int, length: int) -> tuple[int, int]:
    """Return ``(span_end, next_scan)`` for a `` ` `` or ``$`` delimiter (``span_end=-1`` if unmatched)."""

    if segment[special] == "`":
        tick_end = special
        while tick_end < length and segment[tick_end] == "`":
            tick_end += 1
        close = _find_closing_backticks(segment, tick_end, tick_end - special)
        if close == -1:
            return -1, tick_end
        end = close + (tick_end - special)
        return end, end
    close = match_inline_math_end(segment, special, length)
    if close == -1:
        return -1, special + 1
    return close + 1, close + 1


def _transform_non_fence_segment(
    segment: str,
    replace_plain: Callable[[str], str],
) -> str:
    """Apply ``replace_plain`` only outside inline backtick code spans and ``$...$`` math spans."""

    parts: list[str] = []
    plain_start = 0
    scan = 0
    length = len(segment)
    while scan < length:
        special = _next_inline_verbatim_pos(segment, scan)
        if special == -1:
            break
        span_end, next_scan = _match_inline_verbatim_end(segment, special, length)
        if span_end == -1:
            scan = next_scan
            continue
        if special > plain_start:
            parts.append(replace_plain(segment[plain_start:special]))
        parts.append(segment[special:span_end])
        plain_start = span_end
        scan = span_end
    if plain_start < length:
        parts.append(replace_plain(segment[plain_start:]))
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


def _split_table_row_cells(row: str) -> list[str]:
    """Split a GFM table row on unescaped ``|`` without splitting inside ``[[target|label]]`` (C32)."""

    cells: list[str] = []
    start = 0
    pos = 0
    length = len(row)
    while pos < length:
        ch = row[pos]
        if ch == "[" and pos + 1 < length and row[pos + 1] == "[":
            match = WIKILINK_RE.match(row, pos)
            if match is not None:
                pos = match.end()
                continue
        if ch == "|" and not (pos > 0 and row[pos - 1] == "\\"):
            cells.append(row[start:pos])
            start = pos + 1
        pos += 1
    cells.append(row[start:])
    return cells


def _transform_table_row_cells(
    row: str,
    replace_plain: Callable[[str], str],
) -> str:
    """Apply ``_transform_non_fence_segment`` to each GFM table cell independently (C32)."""

    return "|".join(
        _transform_non_fence_segment(cell, replace_plain)
        for cell in _split_table_row_cells(row)
    )


def classify_markdown_blocks(body: str) -> MarkdownBlockLayout:
    """Classify inline-text line spans and GFM table-row lines once for a Markdown body (C30)."""

    lines = _split_markdown_lines(body)
    tokens = _BLOCK_PARSER.parse(body)
    if "[[" in body and "|" in body:
        # Escaping wikilink pipes on non-verbatim lines lets markdown-it recognize table header
        # rows whose own wikilink aliases carry unescaped '|'.
        verbatim_lines = {
            line_no
            for tok in tokens
            if tok.type in {"fence", "code_block", "offline_math_block"} and tok.map
            for line_no in range(tok.map[0], tok.map[1])
        }
        probe_lines = [
            line
            if (idx in verbatim_lines or "[[" not in line or "|" not in line)
            else _transform_table_row_cells(line, _escape_wikilink_pipes_text)
            for idx, line in enumerate(lines)
        ]
        probe = "".join(probe_lines)
        if probe != body:
            tokens = _BLOCK_PARSER.parse(probe)

    table_lines = frozenset(
        line_no
        for tok in tokens
        if tok.type == "tr_open" and tok.map
        for line_no in range(tok.map[0], tok.map[1])
    )
    inline_spans = tuple(
        sorted({(tok.map[0], tok.map[1]) for tok in tokens if tok.type == "inline" and tok.map})
    )
    return MarkdownBlockLayout(
        lines=tuple(lines),
        inline_spans=inline_spans,
        table_lines=table_lines,
    )


def _transform_outside_code_with_context(
    body: str,
    replace_plain: Callable[[str, bool], str],
    *,
    layout: MarkdownBlockLayout | None = None,
) -> str:
    """Transform Markdown inside parsed inline blocks, preserving code and math spans/blocks."""

    if not body:
        return ""
    resolved_layout = layout if layout is not None else classify_markdown_blocks(body)
    if not resolved_layout.inline_spans:
        return body

    lines = resolved_layout.lines
    output: list[str] = []
    cursor = 0
    total = len(lines)
    for start, end in resolved_layout.inline_spans:
        clamped_start = max(cursor, min(start, total))
        clamped_end = max(clamped_start, min(end, total))
        if clamped_start > cursor:
            output.extend(lines[cursor:clamped_start])
        if clamped_end > clamped_start:
            in_table = clamped_start in resolved_layout.table_lines
            segment = "".join(lines[clamped_start:clamped_end])
            transform = _transform_table_row_cells if in_table else _transform_non_fence_segment
            output.append(
                transform(
                    segment,
                    lambda plain, flag=in_table: replace_plain(plain, flag),
                )
            )
            cursor = clamped_end
    if cursor < total:
        output.extend(lines[cursor:])
    return "".join(output)


def transform_outside_code(
    body: str,
    replace_plain: Callable[[str], str],
    *,
    layout: MarkdownBlockLayout | None = None,
) -> str:
    """Transform Markdown text while leaving code blocks, math blocks, and inline code/math untouched."""

    return _transform_outside_code_with_context(
        body,
        lambda plain, _in_table: replace_plain(plain),
        layout=layout,
    )


def extract_wikilinks(
    source_space: KnowledgeSpace,
    body: str,
    *,
    layout: MarkdownBlockLayout | None = None,
) -> list[ParsedWikilink]:
    """Extract all valid ``[[wikilinks]]`` outside code and math spans/blocks, in order."""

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

    transform_outside_code(body, _collect, layout=layout)
    return found


def protect_table_wikilinks(
    body: str,
    *,
    layout: MarkdownBlockLayout | None = None,
) -> str:
    """Escape wikilink label pipes on GFM table rows so table parsers keep the cell intact."""

    if "[[" not in body or "|" not in body:
        return body

    def _protect(plain: str, in_table_row: bool) -> str:
        if not in_table_row:
            return plain
        return _escape_wikilink_pipes_text(plain)

    return _transform_outside_code_with_context(body, _protect, layout=layout)


def rewrite_vault_wikilinks(
    source_space: KnowledgeSpace,
    body: str,
    *,
    vault_paths: Mapping[PageTarget, str],
    redirects: Mapping[PageTarget, PageTarget],
    layout: MarkdownBlockLayout | None = None,
) -> str:
    """Rewrite resolved ``[[wikilinks]]`` to explicit vault paths with original words as alias.

    Links inside code or math spans/blocks stay untouched. Links on GFM table rows
    use ``\\|`` so Obsidian keeps the table cell intact. Links whose targets are
    missing or outside the export stay as plain unresolved links.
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

    return _transform_outside_code_with_context(body, _replace_plain, layout=layout)
