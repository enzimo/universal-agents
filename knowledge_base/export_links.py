"""Code-aware ``[[wikilink]]`` parsing, redirect resolution, and vault rewriting.

Shared by the Markdown vault exporter and the static HTML exporter so both
resolve free-text targets, ``team/`` prefixes, redirects, table rows, and
code blocks identically to ``knowledge_base.text``.
"""

from __future__ import annotations

from bisect import bisect_left
import logging
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from markdown_it import MarkdownIt
from markdown_it.rules_block import StateBlock

from knowledge_base.text import slugify
from knowledge_base.vocabulary import KnowledgeSpace

logger = logging.getLogger(__name__)

# Accepts both `[[target|label]]` and Obsidian's table-escaped `[[target\|label]]`.
WIKILINK_RE = re.compile(r"\[\[([^\[\]|\r\n]{1,200}?)(?:\\?\|([^\[\]\r\n]{0,200}))?\]\]")
FOOTNOTE_DEF_RE = re.compile(r"^\[\^([A-Za-z0-9_-]{1,64})\]:[ \t]*(.*)$")
FOOTNOTE_REF_RE = re.compile(r"^\[\^([A-Za-z0-9_-]{1,64})\]")
_FOOTNOTE_CONT_INDENT_RE = re.compile(r"^(?: {1,4}|\t)")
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


def footnote_def_rule(state: StateBlock, start_line: int, end_line: int, silent: bool) -> bool:
    """Block rule recognizing ``[^id]: ...`` footnote definitions (matches JS parser.mjs, C57)."""

    if state.sCount[start_line] - state.blkIndent >= 4:
        return False
    pos = state.bMarks[start_line] + state.tShift[start_line]
    maximum = state.eMarks[start_line]
    first_line = state.src[pos:maximum]
    match = FOOTNOTE_DEF_RE.match(first_line)
    if match is None:
        return False
    if silent:
        return True

    fn_id = match.group(1)
    content_lines = [match.group(2)]
    next_line = start_line + 1
    while next_line < end_line:
        line_start = state.bMarks[next_line]
        line_max = state.eMarks[next_line]
        trimmed = state.src[line_start + state.tShift[next_line] : line_max]
        if not trimmed.strip():
            break
        if state.sCount[next_line] - state.blkIndent >= 2:
            if state.blkIndent > 0:
                content_lines.append(trimmed)
            else:
                raw_line = state.src[line_start:line_max]
                content_lines.append(_FOOTNOTE_CONT_INDENT_RE.sub("", raw_line))
            next_line += 1
            continue
        break

    open_tok = state.push("footnote_def_open", "div", 1)
    open_tok.block = True
    open_tok.map = [start_line, next_line]
    open_tok.meta = {"id": fn_id}

    inline_tok = state.push("inline", "", 0)
    inline_tok.content = "\n".join(content_lines).strip()
    inline_tok.map = [start_line, next_line]
    inline_tok.children = []

    close_tok = state.push("footnote_def_close", "div", -1)
    close_tok.block = True
    close_tok.meta = {"id": fn_id}

    state.line = next_line
    return True


def has_odd_preceding_backslashes(text: str, pos: int) -> bool:
    """Return True when ``text`` has an odd number of immediately preceding backslashes."""

    count = 0
    idx = pos - 1
    while idx >= 0 and text[idx] == "\\":
        count += 1
        idx -= 1
    return (count % 2) == 1


_has_odd_preceding_backslashes = has_odd_preceding_backslashes


def find_inline_math_end(src: str, start: int, pos_max: int) -> int:
    """Find the closing ``$`` for an inline math span starting after ``$`` at ``start - 1``."""

    end = start
    while end < pos_max:
        ch = src[end]
        if ch in ("\n", "\r"):
            return -1
        if ch == "$" and not _has_odd_preceding_backslashes(src, end):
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

    if src[pos] != "$" or _has_odd_preceding_backslashes(src, pos):
        return -1
    if pos + 1 >= pos_max or src[pos + 1] in ("$", " ", "\t", "\n", "\r"):
        return -1
    end = find_inline_math_end(src, pos + 1, pos_max)
    if end == -1 or end == pos + 1:
        return -1
    return end


def precompile_markdown_parser(md: MarkdownIt) -> None:
    """Pre-compile rule and link-address tables at import so concurrent threads never race (C53, C54).

    Builds all four ``Ruler.getRules`` caches plus ``mdurl``'s ``encode_cache``
    and ``decode_cache`` (via ``normalizeLink`` / ``normalizeLinkText``) before
    worker threads invoke the shared parsers.
    """

    for ruler in (md.core.ruler, md.block.ruler, md.inline.ruler, md.inline.ruler2):
        ruler.getRules("")
    md.normalizeLink("http://a/")
    md.normalizeLinkText("http://a/")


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
_BLOCK_PARSER.block.ruler.before(
    "reference",
    "footnote_def",
    footnote_def_rule,
    {"alt": ["paragraph", "reference", "blockquote"]},
)
_BLOCK_PARSER.core.ruler.disable(["inline"])
precompile_markdown_parser(_BLOCK_PARSER)

PageTarget = tuple[KnowledgeSpace, str]


@dataclass(frozen=True)
class MarkdownBlockLayout:
    """Pre-classified inline spans and GFM table-row positions for one Markdown body (C30, C34, C35)."""

    line_count: int
    inline_spans: tuple[tuple[int, int], ...]
    table_lines: frozenset[int]
    table_escape_lines: frozenset[int] = frozenset()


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
    cleaned_label = raw_label.replace("\\|", "|").strip() if raw_label is not None else ""
    label = cleaned_label if cleaned_label else written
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


def _next_cached_inline_token_pos(
    segment: str,
    start: int,
    next_pos: dict[str, int],
) -> int:
    """Return the earliest index of `` ` ``, ``$``, or ``[[`` at/after ``start``, updating ``next_pos`` (C37).

    ``next_pos`` caches the next known index per marker (``-2`` uninitialized,
    ``-1`` absent for the remainder of ``segment``), so a missing marker is
    searched only once instead of rescanning to the end of a long paragraph.
    """

    best = -1
    for needle in ("`", "$", "[["):
        pos = next_pos[needle]
        if pos == -1:
            continue
        if pos < start:
            pos = segment.find(needle, start)
            next_pos[needle] = pos
        if pos != -1 and (best == -1 or pos < best):
            best = pos
    return best


def _index_backtick_runs(text: str, start: int) -> dict[int, list[int]]:
    """Index every backtick run in ``text[start:]`` by length in one linear pass (C36)."""

    runs: dict[int, list[int]] = {}
    pos = start
    length = len(text)
    while pos < length:
        idx = text.find("`", pos)
        if idx == -1:
            break
        end = idx + 1
        while end < length and text[end] == "`":
            end += 1
        runs.setdefault(end - idx, []).append(idx)
        pos = end
    return runs


def _find_closing_backticks_indexed(
    runs: dict[int, list[int]],
    start: int,
    delim_len: int,
) -> int:
    positions = runs.get(delim_len)
    if not positions:
        return -1
    idx = bisect_left(positions, start)
    return positions[idx] if idx < len(positions) else -1


def _match_backtick_span_end(
    segment: str,
    special: int,
    length: int,
    backtick_runs: dict[int, list[int]],
) -> tuple[int, int]:
    if _has_odd_preceding_backslashes(segment, special):
        return -1, special + 1
    tick_end = special
    while tick_end < length and segment[tick_end] == "`":
        tick_end += 1
    delim_len = tick_end - special
    close = _find_closing_backticks_indexed(backtick_runs, tick_end, delim_len)
    if close == -1:
        return -1, tick_end
    end = close + delim_len
    return end, end


def _match_inline_token_end(
    segment: str,
    special: int,
    length: int,
    backtick_runs: dict[int, list[int]] | None,
) -> tuple[int, int]:
    """Return ``(verbatim_end, next_scan)`` for ``[[``, `` ` ``, or ``$`` (``verbatim_end=-1`` if plain)."""

    ch = segment[special]
    if ch == "[":
        if _has_odd_preceding_backslashes(segment, special):
            # Emit the escaped '[' verbatim so replace_plain never sees '[['.
            return special + 1, special + 1
        match = WIKILINK_RE.match(segment, special)
        return -1, (match.end() if match is not None else special + 1)
    if ch == "`":
        return _match_backtick_span_end(segment, special, length, backtick_runs or {})
    close = match_inline_math_end(segment, special, length)
    if close == -1:
        return -1, special + 1
    return close + 1, close + 1


def _transform_non_fence_segment(
    segment: str,
    replace_plain: Callable[[str], str],
) -> str:
    """Apply ``replace_plain`` outside inline code/math spans and escaped ``\\[[`` (C32, C35, C36, C37)."""

    parts: list[str] = []
    plain_start = 0
    scan = 0
    length = len(segment)
    backtick_runs: dict[int, list[int]] | None = None
    next_pos: dict[str, int] = {"`": -2, "$": -2, "[[": -2}
    while scan < length:
        special = _next_cached_inline_token_pos(segment, scan, next_pos)
        if special == -1:
            break
        if segment[special] == "`" and backtick_runs is None:
            backtick_runs = _index_backtick_runs(segment, special)
        span_end, next_scan = _match_inline_token_end(segment, special, length, backtick_runs)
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


def _split_table_row_cells(row: str) -> list[str]:
    """Split a GFM table row on unescaped ``|`` without splitting inside ``[[target|label]]`` (C32, C38)."""

    cells: list[str] = []
    start = 0
    pos = 0
    length = len(row)
    while pos < length:
        ch = row[pos]
        if ch == "[" and pos + 1 < length and row[pos + 1] == "[":
            if not _has_odd_preceding_backslashes(row, pos):
                match = WIKILINK_RE.match(row, pos)
                if match is not None:
                    pos = match.end()
                    continue
        # GFM / markdown-it treats '|' in a table row as escaped whenever the immediately
        # preceding character is '\', regardless of backslash parity (C38).
        if ch == "|" and (pos == 0 or row[pos - 1] != "\\"):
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


def _extract_table_lines(tokens: list[Any]) -> frozenset[int]:
    return frozenset(
        line_no
        for tok in tokens
        if tok.type == "tr_open" and tok.map
        for line_no in range(tok.map[0], tok.map[1])
    )


def classify_markdown_blocks(body: str) -> MarkdownBlockLayout:
    """Classify inline-text line spans and GFM table-row lines once for a Markdown body (C30, C34, C35)."""

    lines = _split_markdown_lines(body)
    tokens = _BLOCK_PARSER.parse(body)
    raw_table_lines = _extract_table_lines(tokens)
    if "[[" in body and "|" in body:
        # Escaping wikilink pipes on non-verbatim lines lets markdown-it recognize table header
        # rows whose own wikilink aliases carry unescaped '|', and reject false table headers
        # whose only '|' lives inside a wikilink alias (C35).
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

    table_lines = _extract_table_lines(tokens)
    inline_spans = tuple(
        sorted({(tok.map[0], tok.map[1]) for tok in tokens if tok.type == "inline" and tok.map})
    )
    return MarkdownBlockLayout(
        line_count=len(lines),
        inline_spans=inline_spans,
        table_lines=table_lines,
        table_escape_lines=table_lines | raw_table_lines,
    )


def _resolve_block_layout(
    body: str,
    line_count: int,
    layout: MarkdownBlockLayout | None,
) -> MarkdownBlockLayout:
    if layout is None:
        return classify_markdown_blocks(body)
    if layout.line_count != line_count:
        logger.warning(
            "event=markdown_block_layout_line_count_mismatch expected=%d actual=%d",
            layout.line_count,
            line_count,
        )
        return classify_markdown_blocks(body)
    return layout


def _spans_for_transform(
    layout: MarkdownBlockLayout,
    *,
    include_false_table_lines: bool,
) -> tuple[tuple[int, int], ...]:
    if not include_false_table_lines or not layout.table_escape_lines:
        return layout.inline_spans
    covered = {ln for start, end in layout.inline_spans for ln in range(start, end)}
    missing = [ln for ln in layout.table_escape_lines if ln not in covered]
    if not missing:
        return layout.inline_spans
    return tuple(sorted((*layout.inline_spans, *((ln, ln + 1) for ln in missing))))


def _transform_outside_code_with_context(
    body: str,
    replace_plain: Callable[[str, bool], str],
    *,
    layout: MarkdownBlockLayout | None = None,
    include_false_table_lines: bool = False,
) -> str:
    """Transform Markdown inside parsed inline blocks, preserving code and math spans/blocks."""

    if not body:
        return ""
    lines = _split_markdown_lines(body)
    resolved_layout = _resolve_block_layout(body, len(lines), layout)
    spans = _spans_for_transform(
        resolved_layout,
        include_false_table_lines=include_false_table_lines,
    )
    if not spans:
        return body

    output: list[str] = []
    cursor = 0
    total = len(lines)
    for start, end in spans:
        clamped_start = max(cursor, min(start, total))
        clamped_end = max(clamped_start, min(end, total))
        if clamped_start > cursor:
            output.extend(lines[cursor:clamped_start])
        if clamped_end > clamped_start:
            in_table = clamped_start in resolved_layout.table_lines
            needs_table_flag = in_table or (
                include_false_table_lines
                and any(
                    line_no in resolved_layout.table_escape_lines
                    for line_no in range(clamped_start, clamped_end)
                )
            )
            segment = "".join(lines[clamped_start:clamped_end])
            transform = _transform_table_row_cells if in_table else _transform_non_fence_segment
            output.append(
                transform(
                    segment,
                    lambda plain, flag=needs_table_flag: replace_plain(plain, flag),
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

    return _transform_outside_code_with_context(
        body,
        _protect,
        layout=layout,
        include_false_table_lines=True,
    )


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
