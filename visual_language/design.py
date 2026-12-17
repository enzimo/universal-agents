"""Page and generated-site design vocabulary, narrow front-matter parsing, and validation.

Front matter is defined narrowly (C07):
- Optional leading UTF-8 BOM (``\\ufeff``)
- Opening ``---`` line (optional trailing spaces/tabs) followed by LF or CRLF
- Closing ``---`` line within ``front_matter_max_lines`` (50 lines) and
  ``front_matter_max_bytes`` (8192 bytes)
- Content that parses as a YAML mapping under the pinned failsafe subset

Anything else (including a page that opens with a Markdown horizontal rule
``---``) is treated as ordinary page text and is never refused.
"""

from __future__ import annotations

from collections.abc import Mapping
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
)

_REGISTRY_PATH = Path(__file__).resolve().parent / "registry.json"
_DELIM_RE = re.compile(r"^---[ \t]*$")
_TOP_DESIGN_KEY_RE = re.compile(r"""^(?:design|"design"|'design')[ \t]*:(.*)$""")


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
    return json.loads(_REGISTRY_PATH.read_text(encoding="utf-8"))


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
            if idx + 1 < length and text[idx + 1] == "\n":
                lines.append(text[start : idx + 2])
                idx += 2
            else:
                lines.append(text[start : idx + 1])
                idx += 1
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
    max_lines = int(limits["front_matter_max_lines"])
    max_bytes = int(limits["front_matter_max_bytes"])

    block_lines: list[str] = []
    block_bytes = 0
    for idx in range(1, len(lines)):
        line = lines[idx]
        if _DELIM_RE.match(_strip_line_ending(line)):
            raw_block = "".join(block_lines)
            body = "".join(lines[idx + 1 :])
            newline = "\r\n" if first_ending == "\r\n" else "\n"
            return _RawFrontMatterSplit(
                bom=bom,
                newline=newline,
                open_line=first_line,
                raw_block=raw_block,
                close_line=line,
                body=body,
            )
        if len(block_lines) >= max_lines:
            return None
        block_bytes += len(line.encode("utf-8"))
        if block_bytes > max_bytes:
            return None
        block_lines.append(line)
    return None


def parse_front_matter(text: str) -> FrontMatterResult:
    """Parse leading YAML front matter if present and a valid failsafe mapping.

    Raises ``DesignValidationError`` when a bounded front-matter mapping uses
    forbidden YAML features (anchors, aliases, tags, duplicate keys, or
    excessive nesting). Pages without front matter or opening with a Markdown
    horizontal rule return ``has_front_matter=False`` and the untouched text.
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
        )

    limits = load_registry()["limits"]
    try:
        is_mapping, parsed = parse_yaml_mapping_or_none(
            raw.raw_block,
            max_bytes=int(limits["front_matter_max_bytes"]),
            max_depth=int(limits["yaml_max_depth"]),
            max_nodes=int(limits["yaml_max_nodes"]),
        )
    except YamlSubsetError as exc:
        raise DesignValidationError(f"Invalid page front matter: {exc}") from exc

    if not is_mapping or parsed is None:
        return FrontMatterResult(
            has_front_matter=False,
            raw_front_matter="",
            data={},
            body=source,
            bom=bom,
            newline=newline,
        )

    return FrontMatterResult(
        has_front_matter=True,
        raw_front_matter=raw.raw_block,
        data=parsed,
        body=raw.body,
        bom=raw.bom,
        newline=raw.newline,
    )


def strip_front_matter(text: str) -> str:
    """Return ``text`` without a valid leading front-matter block.

    If a legacy page carries malformed front matter that fails strict subset
    checks, returns ``text`` unchanged rather than raising during display.
    """
    try:
        parsed = parse_front_matter(text)
    except DesignValidationError:
        return str(text or "")
    if not parsed.has_front_matter:
        return parsed.body
    body = parsed.body
    if body.startswith("\r\n"):
        return body[2:]
    if body.startswith("\n"):
        return body[1:]
    return body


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
        if not isinstance(value, str) or not value.strip():
            raise DesignValidationError(
                f"{context_label} design '{field}' must be a non-empty name. "
                f"Choose one of: {_format_choices(allowed.keys())}."
            )
        cleaned = value.strip()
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


def validate_page_design(body: str) -> PageDesign | None:
    """Validate optional ``design:`` front matter on a knowledge page write.

    Returns ``None`` when the page has no front matter or no ``design`` key.
    Raises ``DesignValidationError`` with a plain-language message when front
    matter uses forbidden YAML features or ``design`` is not a valid mapping.
    """
    parsed = parse_front_matter(body)
    if not parsed.has_front_matter or "design" not in parsed.data:
        return None
    return _validate_design_mapping(parsed.data["design"], context_label="Page")


def resolve_page_design_lenient(body: str) -> PageDesign | None:
    """Resolve a page's ``design:`` block for reading, ignoring unknown values."""
    try:
        parsed = parse_front_matter(body)
    except DesignValidationError:
        return None
    if not parsed.has_front_matter or "design" not in parsed.data:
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
    style = (
        raw_style.strip()
        if isinstance(raw_style, str) and raw_style.strip() in styles
        else str(registry["default_style"])
    )
    defaults = styles[style]

    def _pick(field: str, allowed: Mapping[str, Any], fallback: str) -> str:
        val = raw_design.get(field)
        if isinstance(val, str) and val.strip() in allowed:
            return val.strip()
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


def merge_front_matter_fields(
    exporter_fields: Mapping[str, Any],
    page_body: str,
) -> tuple[dict[str, Any], str]:
    """Merge page front matter with authoritative exporter fields.

    Returns ``(merged_fields, stripped_body)`` where exporter keys take
    precedence and non-conflicting page keys (including ``design``) are
    preserved in one front-matter block.
    """
    merged: dict[str, Any] = dict(exporter_fields)
    try:
        parsed = parse_front_matter(page_body)
    except DesignValidationError:
        return merged, str(page_body or "")

    if not parsed.has_front_matter:
        return merged, parsed.body

    for key, value in parsed.data.items():
        if key not in merged:
            merged[key] = value
    body = parsed.body
    if body.startswith("\r\n"):
        body = body[2:]
    elif body.startswith("\n"):
        body = body[1:]
    return merged, body


def merge_front_matter(exporter_fields: Mapping[str, Any], page_body: str) -> str:
    """Render one merged YAML front-matter block followed by the stripped page body."""
    merged, body = merge_front_matter_fields(exporter_fields, page_body)
    dumped = yaml.safe_dump(merged, sort_keys=False, allow_unicode=True)
    return f"---\n{dumped}---\n\n{body}"


def _find_top_level_design_span(lines: list[str]) -> tuple[int, int] | None:
    """Find ``[start, end)`` line indices for the top-level ``design:`` entry.

    Only consumes lines strictly belonging to the ``design:`` key/value so
    comments and unrelated keys above and below survive byte for byte.
    """
    count = len(lines)
    idx = 0
    while idx < count:
        plain = _strip_line_ending(lines[idx])
        if not plain or plain[0] in (" ", "\t", "#", "-"):
            idx += 1
            continue
        match = _TOP_DESIGN_KEY_RE.match(plain)
        if not match:
            idx += 1
            continue

        rest = match.group(1).strip()
        # Strip inline comment from unquoted flow/empty check.
        rest_no_comment = rest.split("#", 1)[0].strip() if not rest.startswith(('"', "'")) else rest

        # Single-line or multi-line flow mapping: design: {style: studio}
        if rest_no_comment.startswith("{"):
            brace_depth = 0
            in_single = False
            in_double = False
            scan_idx = idx
            while scan_idx < count:
                scan_line = _strip_line_ending(lines[scan_idx])
                j = scan_line.find(":") + 1 if scan_idx == idx else 0
                escaped = False
                while j < len(scan_line):
                    ch = scan_line[j]
                    if escaped:
                        escaped = False
                    elif in_double:
                        if ch == "\\":
                            escaped = True
                        elif ch == '"':
                            in_double = False
                    elif in_single:
                        if ch == "'":
                            in_single = False
                    else:
                        if ch == '"':
                            in_double = True
                        elif ch == "'":
                            in_single = True
                        elif ch == "#":
                            break
                        elif ch == "{":
                            brace_depth += 1
                        elif ch == "}":
                            brace_depth -= 1
                    j += 1
                scan_idx += 1
                if brace_depth <= 0:
                    break
            return (idx, scan_idx)

        # Single-line scalar value (e.g. design: studio) with no nested block.
        if rest_no_comment and rest_no_comment not in ("|", "|-", "|+", ">", ">-", ">+"):
            return (idx, idx + 1)

        # Nested block mapping or block scalar: consume indented lines only,
        # stopping before any trailing blank lines or column-0 comments/keys.
        end = idx + 1
        last_indented = idx
        scan_idx = idx + 1
        while scan_idx < count:
            candidate = _strip_line_ending(lines[scan_idx])
            if not candidate.strip():
                scan_idx += 1
                continue
            if candidate[0] in (" ", "\t"):
                last_indented = scan_idx
                scan_idx += 1
                continue
            break
        end = last_indented + 1
        return (idx, end)
    return None


def rewrite_design_front_matter(
    text: str,
    design: Mapping[str, Any] | PageDesign | None,
) -> str:
    """Rewrite or insert only the ``design:`` block in page front matter.

    Preserves BOM, CRLF/LF line endings, comments, and all unrelated keys above
    and below byte for byte (C08).
    """
    source = str(text or "")
    normalized_design: PageDesign | None = None
    if design is not None:
        normalized_design = (
            design
            if isinstance(design, PageDesign)
            else _validate_design_mapping(design, context_label="Page")
        )

    parsed = parse_front_matter(source)
    raw = _split_leading_front_matter_raw(source) if parsed.has_front_matter else None

    if raw is None:
        if normalized_design is None:
            return source
        bom = "\ufeff" if source.startswith("\ufeff") else ""
        without_bom = source[1:] if bom else source
        nl = "\r\n" if "\r\n" in without_bom else "\n"
        block = nl.join(["---", *normalized_design.to_yaml_lines(), "---"])
        if not without_bom:
            return f"{bom}{block}{nl}"
        sep = nl if without_bom.startswith(("\r\n", "\n")) else f"{nl}{nl}"
        return f"{bom}{block}{sep}{without_bom}"

    nl = raw.newline
    raw_lines = _split_lines_keepends(raw.raw_block)
    span = _find_top_level_design_span(raw_lines)
    replacement_lines = (
        [f"{line}{nl}" for line in normalized_design.to_yaml_lines()]
        if normalized_design is not None
        else []
    )

    if span is not None:
        start_idx, end_idx = span
        new_lines = raw_lines[:start_idx] + replacement_lines + raw_lines[end_idx:]
    else:
        if not replacement_lines:
            return source
        new_lines = list(raw_lines)
        if new_lines and not _line_ending_of(new_lines[-1]):
            new_lines[-1] = f"{new_lines[-1]}{nl}"
        new_lines.extend(replacement_lines)

    # If removing `design:` leaves an empty front-matter block with no other
    # lines or comments, remove the delimiters cleanly.
    if not any(_strip_line_ending(line).strip() for line in new_lines):
        body = raw.body
        if body.startswith("\r\n"):
            body = body[2:]
        elif body.startswith("\n"):
            body = body[1:]
        return f"{raw.bom}{body}"

    return f"{raw.bom}{raw.open_line}{''.join(new_lines)}{raw.close_line}{raw.body}"
