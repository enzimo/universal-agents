"""Page and generated-site design vocabulary, narrow front-matter parsing, and validation.

Front matter is defined narrowly (C07):
- Optional leading UTF-8 BOM (``\\ufeff``)
- Opening ``---`` line (optional trailing spaces/tabs) followed by LF or CRLF
- Closing ``---`` line within ``front_matter_max_lines`` (50 lines) and
  ``front_matter_max_bytes`` (8192 bytes)
- Content that parses as a YAML mapping under the pinned failsafe subset

A bounded ``--- ... ---`` block whose root is a YAML mapping that violates the
failsafe YAML subset (for example anchors, aliases, explicit tags, duplicate
keys, or excessive depth/items) is reported as unreadable front matter rather
than raising during parsing (C15). Bounded blocks containing disallowed control
or non-standard line-break characters or ordinary prose/syntax errors stay
ordinary page text on read so existing pages are never hidden or truncated
(C23). On write, ``validate_page_design`` refuses any unreadable or unparseable
bounded block that defines a top-level ``design`` key (C15, C24), while leaving
unrelated blocks editable; ``strip_front_matter`` hides unreadable mappings on
display and ``render_merged_front_matter`` / ``merge_front_matter`` preserve an
unreadable mapping's lines as comments inside the single exporter block (C23).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path
import re
from typing import Any

import yaml

from visual_language.yaml_subset import (
    YamlSubsetError,
    parse_yaml_mapping_or_none,
    parse_yaml_subset,
    strip_ascii_whitespace,
    utf8_byte_length,
)

_REGISTRY_PATH = Path(__file__).resolve().parent / "registry.json"
_DELIM_RE = re.compile(r"^---[ \t]*$")
_TOP_DESIGN_KEY_RE = re.compile(r"""^(?:design|"design"|'design')[ \t]*:(.*)$""")
_UNSAFE_REWRITE_MESSAGE = (
    "This page's front matter is written in a form the Design panel cannot change safely. "
    "Edit the design: lines in the Markdown source."
)


class DesignValidationError(ValueError):
    """Raised when a page or site ``design`` block is invalid."""


@dataclass(frozen=True)
class PageDesign:
    """Normalized five-field visual design resolved against ``registry.json``."""

    style: str
    accent: str
    cover: str
    type: str
    layout: str

    def to_dict(self) -> dict[str, str]:
        return {
            "style": self.style,
            "accent": self.accent,
            "cover": self.cover,
            "type": self.type,
            "layout": self.layout,
        }

    def to_yaml_lines(self) -> list[str]:
        return [
            "design:",
            f"  style: {self.style}",
            f"  accent: {self.accent}",
            f"  cover: {self.cover}",
            f"  type: {self.type}",
            f"  layout: {self.layout}",
        ]


@dataclass(frozen=True)
class FrontMatterResult:
    """Outcome of scanning a Markdown document for leading YAML front matter."""

    has_front_matter: bool
    raw_front_matter: str
    data: dict[str, Any]
    body: str
    bom: str
    newline: str
    unreadable_reason: str | None = None


@dataclass(frozen=True)
class _RawFrontMatterSplit:
    bom: str
    newline: str
    open_line: str
    raw_block: str
    close_line: str
    body: str


@lru_cache(maxsize=1)
def load_registry() -> dict[str, Any]:
    """Load and cache the canonical shared visual-language registry."""
    loaded = json.loads(_REGISTRY_PATH.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError("Visual language registry must be a JSON object.")
    return loaded


def _split_lines_keepends(text: str) -> list[str]:
    """Split ``text`` into lines preserving exact ``\\r\\n`` / ``\\n`` endings."""
    if not text:
        return []
    lines: list[str] = []
    start = 0
    length = len(text)
    idx = 0
    while idx < length:
        ch = text[idx]
        if ch == "\r":
            step = 2 if (idx + 1 < length and text[idx + 1] == "\n") else 1
            lines.append(text[start : idx + step])
            idx += step
            start = idx
        elif ch == "\n":
            lines.append(text[start : idx + 1])
            idx += 1
            start = idx
        else:
            idx += 1
    if start < length:
        lines.append(text[start:])
    return lines


def _strip_line_ending(line: str) -> str:
    if line.endswith("\r\n"):
        return line[:-2]
    if line.endswith(("\n", "\r")):
        return line[:-1]
    return line


def _line_ending_of(line: str) -> str:
    if line.endswith("\r\n"):
        return "\r\n"
    if line.endswith("\n"):
        return "\n"
    if line.endswith("\r"):
        return "\r"
    return ""


def _strip_leading_blank_line(body: str) -> str:
    if body.startswith("\r\n"):
        return body[2:]
    if body.startswith("\n"):
        return body[1:]
    return body


def _find_closing_delimiter_index(
    lines: list[str],
    *,
    max_lines: int,
    max_bytes: int,
) -> int | None:
    block_bytes = 0
    for idx in range(1, len(lines)):
        line = lines[idx]
        if _DELIM_RE.match(_strip_line_ending(line)):
            return idx
        if (idx - 1) >= max_lines:
            return None
        block_bytes += utf8_byte_length(line)
        if block_bytes > max_bytes:
            return None
    return None


def _split_leading_front_matter_raw(text: str) -> _RawFrontMatterSplit | None:
    """Locate a leading ``--- ... ---`` candidate within strict line and byte bounds."""
    if not isinstance(text, str) or not text:
        return None
    bom = "\ufeff" if text.startswith("\ufeff") else ""
    without_bom = text[1:] if bom else text
    lines = _split_lines_keepends(without_bom)
    if len(lines) < 2:
        return None

    first_line = lines[0]
    first_ending = _line_ending_of(first_line)
    if not first_ending or not _DELIM_RE.match(_strip_line_ending(first_line)):
        return None

    limits = load_registry()["limits"]
    close_idx = _find_closing_delimiter_index(
        lines,
        max_lines=int(limits["front_matter_max_lines"]),
        max_bytes=int(limits["front_matter_max_bytes"]),
    )
    if close_idx is None:
        return None
    return _RawFrontMatterSplit(
        bom=bom,
        newline="\r\n" if first_ending == "\r\n" else "\n",
        open_line=first_line,
        raw_block="".join(lines[1:close_idx]),
        close_line=lines[close_idx],
        body="".join(lines[close_idx + 1 :]),
    )


def _leading_indent(line: str) -> int:
    count = 0
    for ch in line:
        if ch in (" ", "\t"):
            count += 1
        else:
            break
    return count


_YAML_NODE_PREFIX_RE = re.compile(r"^(?:(?:&[^\s,\[\]{}]+|![^\s,\[\]{}]*)[ \t]+)+")
_YAML_DIRECTIVE_OR_MARKER_RE = re.compile(r"^(?:%|---(?:[ \t]|$)|\.\.\.(?:[ \t]|$))")


@lru_cache(maxsize=16)
def _top_level_key_patterns(key: str) -> tuple[re.Pattern[str], re.Pattern[str]]:
    escaped = re.escape(key)
    key_token = f"""(?:{escaped}|"{escaped}"|'{escaped}')"""
    top_or_explicit = re.compile(
        rf"""^(?:{key_token}[ \t]*:|\?[ \t]+{key_token}(?:[ \t]*(?:#.*)?$))"""
    )
    flow = re.compile(rf"""(?:^|[{{,])[ \t]*(?:(?:&[^\s,\[\]{{}}]+|![^\s,\[\]{{}}]*)[ \t]+)*{key_token}[ \t]*:""")
    return top_or_explicit, flow


def _strip_yaml_node_prefixes(text: str) -> str:
    """Strip leading YAML anchor (`&a`) or tag (`!tag` / `!!str`) prefixes."""
    return _YAML_NODE_PREFIX_RE.sub("", text.lstrip("\ufeff"))


def raw_block_mentions_top_level_key(raw_block: str, key: str) -> bool:
    """Return True when a raw front-matter block defines ``key`` at the top level."""
    meaningful: list[str] = []
    for raw_line in _split_lines_keepends(raw_block):
        plain = _strip_line_ending(raw_line)
        trimmed = strip_ascii_whitespace(plain)
        if not trimmed or trimmed.startswith("#"):
            continue
        meaningful.append(plain)
    if not meaningful:
        return False
    # Skip leading YAML directives (`%YAML`, `%TAG`) and document markers (`---`)
    # so they cannot hide a top-level flow or block key from unreadable-block checks.
    content_lines = [
        line
        for line in meaningful
        if not _YAML_DIRECTIVE_OR_MARKER_RE.match(strip_ascii_whitespace(line))
    ]
    if not content_lines:
        return False
    top_or_explicit_re, flow_re = _top_level_key_patterns(key)
    first_unwrapped = _strip_yaml_node_prefixes(strip_ascii_whitespace(content_lines[0]))
    if first_unwrapped.startswith("{"):
        return bool(flow_re.search(" ".join(content_lines)))
    # Use the first line's indentation as well as the minimum indentation so an
    # unindented broken continuation line inside an indented block cannot mask a
    # top-level key at the mapping's actual column, while still ignoring nested
    # keys deeper than the first top-level mapping line.
    first_indent = _leading_indent(content_lines[0])
    min_indent = min(_leading_indent(line) for line in content_lines)
    top_indents = {first_indent, min_indent}
    for line in content_lines:
        indent = _leading_indent(line)
        if indent not in top_indents:
            continue
        candidate = _strip_yaml_node_prefixes(line[indent:])
        if top_or_explicit_re.match(candidate):
            return True
    return False


def _raw_block_mentions_design_key(raw_block: str) -> bool:
    """Return True when an unreadable front-matter block defines a top-level ``design`` key."""
    return raw_block_mentions_top_level_key(raw_block, "design")


def parse_front_matter(text: str) -> FrontMatterResult:
    """Parse leading YAML front matter into absent, valid, or unreadable states.

    - No bounded ``--- ... ---`` mapping (or ordinary prose/horizontal rule):
      ``has_front_matter=False, unreadable_reason=None``.
    - Valid failsafe YAML mapping: ``has_front_matter=True, unreadable_reason=None``.
    - Bounded block that violates the failsafe YAML subset (anchors, aliases,
      tags, duplicate keys, disallowed characters, or exceeded limits):
      ``has_front_matter=True, unreadable_reason=<plain reason>, data={}``.
    """
    source = str(text or "")
    bom = "\ufeff" if source.startswith("\ufeff") else ""
    newline = "\r\n" if "\r\n" in source else "\n"
    raw = _split_leading_front_matter_raw(source)
    if raw is None:
        return FrontMatterResult(
            has_front_matter=False,
            raw_front_matter="",
            data={},
            body=source,
            bom=bom,
            newline=newline,
            unreadable_reason=None,
        )

    limits = load_registry()["limits"]
    try:
        is_mapping, parsed = parse_yaml_mapping_or_none(
            raw.raw_block,
            max_bytes=int(limits["front_matter_max_bytes"]),
            max_depth=int(limits["yaml_max_depth"]),
            max_nodes=int(limits["yaml_max_nodes"]),
            allow_leading_bom=False,
        )
    except YamlSubsetError as exc:
        return FrontMatterResult(
            has_front_matter=True,
            raw_front_matter=raw.raw_block,
            data={},
            body=raw.body,
            bom=raw.bom,
            newline=raw.newline,
            unreadable_reason=str(exc),
        )

    if not is_mapping or parsed is None:
        return FrontMatterResult(
            has_front_matter=False,
            raw_front_matter="",
            data={},
            body=source,
            bom=bom,
            newline=newline,
            unreadable_reason=None,
        )

    return FrontMatterResult(
        has_front_matter=True,
        raw_front_matter=raw.raw_block,
        data=parsed,
        body=raw.body,
        bom=raw.bom,
        newline=raw.newline,
        unreadable_reason=None,
    )


def strip_front_matter(text: str) -> str:
    """Return ``text`` without a leading front-matter block (readable or unreadable)."""
    parsed = parse_front_matter(text)
    if not parsed.has_front_matter:
        return parsed.body
    return _strip_leading_blank_line(parsed.body)


def _format_choices(names: Any) -> str:
    return ", ".join(sorted(str(name) for name in names))


def _validate_design_mapping(raw_design: Any, *, context_label: str) -> PageDesign:
    registry = load_registry()
    if not isinstance(raw_design, Mapping):
        raise DesignValidationError(
            f"{context_label} 'design' must be a mapping with keys: "
            f"{', '.join(registry['design_keys'])}."
        )

    allowed_keys = tuple(registry["design_keys"])
    allowed_set = set(allowed_keys)
    unknown = [str(key) for key in raw_design.keys() if str(key) not in allowed_set]
    if unknown:
        raise DesignValidationError(
            f"Unknown {context_label.lower()} design field(s): {', '.join(unknown)}. "
            f"Allowed fields: {', '.join(allowed_keys)}."
        )

    styles = registry["styles"]
    accents = registry["accents"]
    covers = registry["covers"]
    types = registry["types"]
    layouts = registry["layouts"]

    def _expect_choice(field: str, allowed: Mapping[str, Any], default: str) -> str:
        if field not in raw_design:
            return default
        value = raw_design[field]
        if not isinstance(value, str) or not strip_ascii_whitespace(value):
            raise DesignValidationError(
                f"{context_label} design '{field}' must be a non-empty name. "
                f"Choose one of: {_format_choices(allowed.keys())}."
            )
        cleaned = strip_ascii_whitespace(value)
        if cleaned not in allowed:
            raise DesignValidationError(
                f"Unknown {context_label.lower()} design {field} '{cleaned}'. "
                f"Choose one of: {_format_choices(allowed.keys())}."
            )
        return cleaned

    style = _expect_choice("style", styles, str(registry["default_style"]))
    style_defaults = styles[style]
    accent = _expect_choice("accent", accents, str(style_defaults["accent"]))
    cover = _expect_choice("cover", covers, str(style_defaults["cover"]))
    type_name = _expect_choice("type", types, str(style_defaults["type"]))
    layout = _expect_choice("layout", layouts, str(style_defaults["layout"]))

    return PageDesign(
        style=style,
        accent=accent,
        cover=cover,
        type=type_name,
        layout=layout,
    )


def _refuse_unparsed_design_block(body: str) -> None:
    """Refuse a bounded ``--- ... ---`` block that failed to parse when it has a ``design:`` key (C24)."""
    raw = _split_leading_front_matter_raw(str(body or ""))
    if raw is None or not _raw_block_mentions_design_key(raw.raw_block):
        return
    limits = load_registry()["limits"]
    try:
        parse_yaml_subset(
            raw.raw_block,
            max_bytes=int(limits["front_matter_max_bytes"]),
            max_depth=int(limits["yaml_max_depth"]),
            max_nodes=int(limits["yaml_max_nodes"]),
            require_mapping=True,
            allow_leading_bom=False,
        )
    except YamlSubsetError as exc:
        raise DesignValidationError(f"Invalid page front matter: {exc}") from exc


def validate_page_design(body: str) -> PageDesign | None:
    """Validate optional ``design:`` front matter on a knowledge page write.

    Returns ``None`` when the page has no front matter, no ``design`` key, or
    unreadable/unparseable front matter without a top-level ``design`` key
    (C15, C23). Raises ``DesignValidationError`` with a plain-language message
    when a ``design`` block is unreadable, has YAML syntax or character errors,
    or uses unknown fields/values (C15, C24).
    """
    parsed = parse_front_matter(body)
    if not parsed.has_front_matter:
        _refuse_unparsed_design_block(body)
        return None
    if parsed.unreadable_reason is not None:
        if _raw_block_mentions_design_key(parsed.raw_front_matter):
            raise DesignValidationError(
                f"Invalid page front matter: {parsed.unreadable_reason}"
            )
        return None
    if "design" not in parsed.data:
        return None
    return _validate_design_mapping(parsed.data["design"], context_label="Page")


def resolve_page_design_lenient(body: str) -> PageDesign | None:
    """Resolve a page's ``design:`` block for reading, ignoring unknown values."""
    parsed = parse_front_matter(body)
    if (
        not parsed.has_front_matter
        or parsed.unreadable_reason is not None
        or "design" not in parsed.data
    ):
        return None
    raw_design = parsed.data["design"]
    if not isinstance(raw_design, Mapping):
        return None

    registry = load_registry()
    styles = registry["styles"]
    accents = registry["accents"]
    covers = registry["covers"]
    types = registry["types"]
    layouts = registry["layouts"]

    raw_style = raw_design.get("style")
    cleaned_style = strip_ascii_whitespace(raw_style) if isinstance(raw_style, str) else ""
    style = cleaned_style if cleaned_style in styles else str(registry["default_style"])
    defaults = styles[style]

    def _pick(field: str, allowed: Mapping[str, Any], fallback: str) -> str:
        val = raw_design.get(field)
        if isinstance(val, str):
            cleaned = strip_ascii_whitespace(val)
            if cleaned in allowed:
                return cleaned
        return fallback

    return PageDesign(
        style=style,
        accent=_pick("accent", accents, str(defaults["accent"])),
        cover=_pick("cover", covers, str(defaults["cover"])),
        type=_pick("type", types, str(defaults["type"])),
        layout=_pick("layout", layouts, str(defaults["layout"])),
    )


def validate_site_design(raw: Any) -> PageDesign | None:
    """Validate an optional ``design`` object on a generated single-page site spec."""
    if raw is None:
        return None
    return _validate_design_mapping(raw, context_label="Site")


def _comment_out_yaml_block(heading: str, raw_block: str) -> str:
    """Preserve raw or replaced YAML lines as ``# `` comments inside the exporter block (C23, C30)."""
    lines = [heading]
    for raw_line in _split_lines_keepends(raw_block):
        plain = _strip_line_ending(raw_line)
        lines.append(f"# {plain}" if plain else "#")
    return "\n".join(lines) + "\n"


def _extract_yaml_comments(raw_block: str) -> list[str]:
    """Extract full-line and inline YAML ``# ...`` comments from a readable block (F18)."""
    comments: list[str] = []
    for raw_line in _split_lines_keepends(raw_block):
        plain = _strip_line_ending(raw_line)
        trimmed = strip_ascii_whitespace(plain)
        if not trimmed:
            continue
        if trimmed.startswith("#"):
            comments.append(trimmed)
            continue
        in_single = False
        in_double = False
        escaped = False
        idx = 0
        length = len(plain)
        while idx < length:
            ch = plain[idx]
            if escaped:
                escaped = False
                idx += 1
                continue
            if in_double:
                if ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_double = False
                idx += 1
                continue
            if in_single:
                if ch == "'":
                    if idx + 1 < length and plain[idx + 1] == "'":
                        idx += 2
                        continue
                    in_single = False
                idx += 1
                continue
            if ch == '"':
                in_double = True
            elif ch == "'":
                in_single = True
            elif ch == "#" and (idx == 0 or plain[idx - 1] in (" ", "\t")):
                comment = plain[idx:].rstrip(" \t")
                if comment:
                    comments.append(comment)
                break
            idx += 1
    return comments


def _transform_yaml_strings(value: Any, transform: Callable[[str], str]) -> Any:
    """Recursively apply ``transform`` to string values inside parsed YAML front matter (F18)."""
    if isinstance(value, str):
        return transform(value)
    if isinstance(value, list):
        return [_transform_yaml_strings(item, transform) for item in value]
    if isinstance(value, dict):
        return {k: _transform_yaml_strings(v, transform) for k, v in value.items()}
    return value


def render_merged_front_matter(
    exporter_fields: Mapping[str, Any],
    page_body: str,
    *,
    value_transform: Callable[[str], str] | None = None,
) -> tuple[str, str]:
    """Build one merged YAML front-matter block and return ``(front_matter, stripped_body)``.

    Exporter keys take precedence; non-conflicting readable page keys (including
    ``design``) are merged into the single block, while page keys replaced by
    exporter fields and YAML comments from readable page front matter are kept
    as ``# `` comments (C30, F18). When ``value_transform`` is supplied, string
    values in non-``design`` readable page front matter are transformed (for
    example, vault wikilink rewriting) before serialization. When the page had
    unreadable YAML mapping front matter (anchors, tags, duplicate keys, or
    exceeded limits), its original lines are kept as ``# `` comments inside that
    same block so nothing is silently lost on export (C23).
    """
    merged: dict[str, Any] = dict(exporter_fields)
    parsed = parse_front_matter(page_body)
    if not parsed.has_front_matter:
        dumped = yaml.safe_dump(merged, sort_keys=False, allow_unicode=True)
        return f"---\n{dumped}---\n\n", parsed.body

    comment_blocks: list[str] = []
    if parsed.unreadable_reason is None:
        overridden: dict[str, Any] = {}
        for key, value in parsed.data.items():
            transformed = (
                _transform_yaml_strings(value, value_transform)
                if value_transform is not None and key != "design"
                else value
            )
            if key not in merged:
                merged[key] = transformed
            else:
                overridden[key] = transformed
        page_comments = _extract_yaml_comments(parsed.raw_front_matter)
        if page_comments:
            comment_blocks.append("\n".join(page_comments) + "\n")
        if overridden:
            overridden_yaml = yaml.safe_dump(overridden, sort_keys=False, allow_unicode=True)
            comment_blocks.append(
                _comment_out_yaml_block(
                    "# page front matter keys replaced by the export:",
                    overridden_yaml,
                )
            )
    else:
        comment_blocks.append(
            _comment_out_yaml_block(
                "# original front matter, not readable by this version:",
                parsed.raw_front_matter,
            )
        )

    preserved_comments = "".join(comment_blocks)
    dumped = yaml.safe_dump(merged, sort_keys=False, allow_unicode=True)
    return f"---\n{dumped}{preserved_comments}---\n\n", _strip_leading_blank_line(parsed.body)


def merge_front_matter(exporter_fields: Mapping[str, Any], page_body: str) -> str:
    """Render one merged YAML front-matter block followed by the stripped page body."""
    front_matter, body = render_merged_front_matter(exporter_fields, page_body)
    return f"{front_matter}{body}"


def _step_flow_char(
    ch: str,
    state: tuple[int, bool, bool, bool],
) -> tuple[bool, tuple[int, bool, bool, bool]]:
    """Advance one character of a YAML flow mapping scanner; returns ``(stop, next_state)``."""
    brace_depth, in_single, in_double, escaped = state
    if escaped:
        return (False, (brace_depth, in_single, in_double, False))
    if in_double:
        return (False, (brace_depth, False, ch != '"', ch == "\\"))
    if in_single:
        return (False, (brace_depth, ch != "'", False, False))
    if ch == "#":
        return (True, state)
    if ch == '"':
        return (False, (brace_depth, False, True, False))
    if ch == "'":
        return (False, (brace_depth, True, False, False))
    delta = 1 if ch == "{" else (-1 if ch == "}" else 0)
    return (False, (brace_depth + delta, False, False, False))


def _scan_flow_line_braces(
    scan_line: str,
    start_col: int,
    brace_depth: int,
    in_single: bool,
    in_double: bool,
) -> tuple[int, bool, bool]:
    state = (brace_depth, in_single, in_double, False)
    for ch in scan_line[start_col:]:
        stop, state = _step_flow_char(ch, state)
        if stop:
            break
    return state[0], state[1], state[2]


def _scan_flow_mapping_end(lines: list[str], start_idx: int) -> int:
    brace_depth = 0
    in_single = False
    in_double = False
    scan_idx = start_idx
    while scan_idx < len(lines):
        scan_line = _strip_line_ending(lines[scan_idx])
        start_col = scan_line.find(":") + 1 if scan_idx == start_idx else 0
        brace_depth, in_single, in_double = _scan_flow_line_braces(
            scan_line, start_col, brace_depth, in_single, in_double
        )
        scan_idx += 1
        if brace_depth <= 0:
            break
    return scan_idx


def _scan_indented_block_end(lines: list[str], start_idx: int) -> int:
    last_indented = start_idx
    for scan_idx in range(start_idx + 1, len(lines)):
        candidate = _strip_line_ending(lines[scan_idx])
        if not strip_ascii_whitespace(candidate):
            continue
        if candidate[0] in (" ", "\t"):
            last_indented = scan_idx
            continue
        break
    return last_indented + 1


def _find_top_level_design_span(lines: list[str]) -> tuple[int, int] | None:
    """Find ``[start, end)`` line indices for a column-0 ``design:`` entry.

    Only consumes lines strictly belonging to the ``design:`` key/value so
    comments and unrelated keys above and below survive byte for byte.
    """
    for idx, line in enumerate(lines):
        plain = _strip_line_ending(line)
        if not plain or plain[0] in (" ", "\t", "#", "-"):
            continue
        match = _TOP_DESIGN_KEY_RE.match(plain)
        if not match:
            continue
        rest = strip_ascii_whitespace(match.group(1))
        rest_no_comment = (
            strip_ascii_whitespace(rest.split("#", 1)[0])
            if not rest.startswith(('"', "'"))
            else rest
        )
        if rest_no_comment.startswith("{"):
            return (idx, _scan_flow_mapping_end(lines, idx))
        if rest_no_comment and rest_no_comment not in ("|", "|-", "|+", ">", ">-", ">+"):
            return (idx, idx + 1)
        return (idx, _scan_indented_block_end(lines, idx))
    return None


def _prepend_design_block(source: str, design: PageDesign) -> tuple[str, str]:
    bom = "\ufeff" if source.startswith("\ufeff") else ""
    without_bom = source[1:] if bom else source
    nl = "\r\n" if "\r\n" in without_bom else "\n"
    block = nl.join(["---", *design.to_yaml_lines(), "---"])
    if not without_bom:
        return f"{bom}{block}{nl}", ""
    if without_bom.startswith(("\r\n", "\n")):
        return f"{bom}{block}{nl}{without_bom}", without_bom
    return f"{bom}{block}{nl}{nl}{without_bom}", f"{nl}{without_bom}"


def _verify_rewritten_front_matter(
    *,
    original: FrontMatterResult,
    candidate: str,
    expected_design: PageDesign | None,
    expected_body: str,
) -> None:
    """Re-parse a rewritten document and refuse if any front-matter invariant broke (C16)."""
    other_keys = {key: value for key, value in original.data.items() if key != "design"}
    after = parse_front_matter(candidate)

    if expected_design is None:
        if not other_keys:
            if after.has_front_matter or after.body != expected_body:
                raise DesignValidationError(_UNSAFE_REWRITE_MESSAGE)
            return
        if (
            not after.has_front_matter
            or after.unreadable_reason is not None
            or "design" in after.data
            or after.data != other_keys
            or after.body != expected_body
        ):
            raise DesignValidationError(_UNSAFE_REWRITE_MESSAGE)
        return

    if not after.has_front_matter or after.unreadable_reason is not None:
        raise DesignValidationError(_UNSAFE_REWRITE_MESSAGE)
    after_other = {key: value for key, value in after.data.items() if key != "design"}
    if after_other != other_keys or after.body != expected_body:
        raise DesignValidationError(_UNSAFE_REWRITE_MESSAGE)
    if after.data.get("design") != expected_design.to_dict():
        raise DesignValidationError(_UNSAFE_REWRITE_MESSAGE)


def _normalize_optional_design(
    design: Mapping[str, Any] | PageDesign | None,
) -> PageDesign | None:
    if design is None:
        return None
    if isinstance(design, PageDesign):
        return design
    return _validate_design_mapping(design, context_label="Page")


def _build_updated_front_matter_lines(
    raw_lines: list[str],
    replacement_lines: list[str],
    *,
    nl: str,
    had_design_key: bool,
) -> list[str] | None:
    span = _find_top_level_design_span(raw_lines)
    if span is not None:
        start_idx, end_idx = span
        return raw_lines[:start_idx] + replacement_lines + raw_lines[end_idx:]
    if not replacement_lines:
        if had_design_key:
            raise DesignValidationError(_UNSAFE_REWRITE_MESSAGE)
        return None
    updated = list(raw_lines)
    if updated and not _line_ending_of(updated[-1]):
        updated[-1] = f"{updated[-1]}{nl}"
    updated.extend(replacement_lines)
    return updated


def _check_front_matter_bounds(lines: list[str]) -> None:
    """Refuse rewrites that would exceed the front-matter line or byte bounds (C25)."""
    limits = load_registry()["limits"]
    max_lines = int(limits["front_matter_max_lines"])
    max_bytes = int(limits["front_matter_max_bytes"])
    if len(lines) > max_lines or utf8_byte_length("".join(lines)) > max_bytes:
        kb = max_bytes // 1024
        raise DesignValidationError(
            f"This page's front matter is too long to add a design "
            f"(limit {max_lines} lines, {kb} KB). Shorten the front matter first."
        )


def rewrite_design_front_matter(
    text: str,
    design: Mapping[str, Any] | PageDesign | None,
) -> str:
    """Rewrite or insert only the ``design:`` block in page front matter.

    Preserves BOM, CRLF/LF line endings, comments, and all unrelated keys above
    and below byte for byte (C08). Checks front-matter size bounds before
    building (C25) and re-parses the result before returning so unusual YAML
    layouts raise a plain ``DesignValidationError`` instead of corrupting the
    page (C16).
    """
    source = str(text or "")
    normalized_design = _normalize_optional_design(design)
    parsed = parse_front_matter(source)
    if parsed.unreadable_reason is not None:
        raise DesignValidationError(_UNSAFE_REWRITE_MESSAGE)

    raw = _split_leading_front_matter_raw(source) if parsed.has_front_matter else None
    if raw is None:
        raw_unparsed = _split_leading_front_matter_raw(source)
        if raw_unparsed is not None and _raw_block_mentions_design_key(raw_unparsed.raw_block):
            raise DesignValidationError(_UNSAFE_REWRITE_MESSAGE)
        if normalized_design is None:
            return source
        candidate, expected_body = _prepend_design_block(source, normalized_design)
        _verify_rewritten_front_matter(
            original=parsed,
            candidate=candidate,
            expected_design=normalized_design,
            expected_body=expected_body,
        )
        return candidate

    nl = raw.newline
    replacement_lines = (
        [f"{line}{nl}" for line in normalized_design.to_yaml_lines()]
        if normalized_design is not None
        else []
    )
    new_lines = _build_updated_front_matter_lines(
        _split_lines_keepends(raw.raw_block),
        replacement_lines,
        nl=nl,
        had_design_key="design" in parsed.data,
    )
    if new_lines is None:
        return source
    _check_front_matter_bounds(new_lines)

    if not any(strip_ascii_whitespace(_strip_line_ending(line)) for line in new_lines):
        candidate = f"{raw.bom}{_strip_leading_blank_line(raw.body)}"
        expected_body = candidate
    else:
        candidate = f"{raw.bom}{raw.open_line}{''.join(new_lines)}{raw.close_line}{raw.body}"
        expected_body = raw.body

    _verify_rewritten_front_matter(
        original=parsed,
        candidate=candidate,
        expected_design=normalized_design,
        expected_body=expected_body,
    )
    return candidate
