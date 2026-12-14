"""Code-aware ``[[wikilink]]`` parsing, redirect resolution, and vault rewriting.

Shared by the Markdown vault exporter and the static HTML exporter so both
resolve free-text targets, ``team/`` prefixes, redirects, and code blocks
identically to ``knowledge_base.text``.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass

from knowledge_base.text import slugify
from knowledge_base.vocabulary import KnowledgeSpace

WIKILINK_RE = re.compile(r"\[\[([^\[\]|\n]{1,200})(?:\|([^\[\]\n]{0,200}))?\]\]")
_FENCE_OPEN_RE = re.compile(r"^[ ]{0,3}(`{3,}|~{3,})")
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
    if len(body) < fence_len or any(ch != fence_char for ch in body.rstrip(" \t")):
        return False
    return len(body.rstrip(" \t")) >= fence_len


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


def transform_outside_code(body: str, replace_plain: Callable[[str], str]) -> str:
    """Transform Markdown text while leaving fenced code blocks and inline code spans untouched."""

    if not body:
        return ""
    output: list[str] = []
    plain_buffer: list[str] = []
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
            if plain_buffer:
                output.append(_transform_non_fence_segment("".join(plain_buffer), replace_plain))
                plain_buffer.clear()
            fence_char, fence_len = opened
            output.append(line)
            continue
        plain_buffer.append(line)

    if plain_buffer:
        output.append(_transform_non_fence_segment("".join(plain_buffer), replace_plain))
    return "".join(output)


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


def rewrite_vault_wikilinks(
    source_space: KnowledgeSpace,
    body: str,
    *,
    vault_paths: Mapping[PageTarget, str],
    redirects: Mapping[PageTarget, PageTarget],
) -> str:
    """Rewrite resolved ``[[wikilinks]]`` to explicit vault paths with original words as alias.

    Links inside code spans or fenced code blocks stay untouched. Links whose
    targets are missing or outside the export stay as plain unresolved links.
    """

    def _replace_plain(plain: str) -> str:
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
            return f"[[{vault_target}|{parsed.label}]]"

        return WIKILINK_RE.sub(_replace_match, plain)

    return transform_outside_code(body, _replace_plain)
