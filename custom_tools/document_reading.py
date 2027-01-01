"""Pure document classification, paging, and outline extraction helpers.

Used by ``custom_tools.user_attachment_tools`` to decide how an inspected file
is read (plain text, sandboxed ``anydoc`` conversion to Markdown, or metadata
only), slice long text and converted Markdown into exact consecutive parts, and
build bounded heading outlines for navigation.

Design invariants:
- Known filename suffixes decide before MIME types so mislabeled files (such as
  ``.csv`` sent with ``application/vnd.ms-excel``) keep their expected format.
- Text paging returns each character once inside ``lines`` plus
  ``last_line_has_newline`` rather than duplicating the slice in a separate
  ``text`` field, keeping maximum-size parts comfortably under the per-call
  tool-result token limit while still allowing exact character-for-character
  reassembly.
- PDFs go through the same sandboxed ``anydoc`` conversion as Office files and
  carry an explicit note that page numbers are not included and scanned pages
  are not OCRed.
"""

from __future__ import annotations

import html
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

TEXT_CONTENT_TYPES: frozenset[str] = frozenset(
    {
        "application/json",
        "application/xml",
        "text/csv",
        "text/html",
        "text/markdown",
        "text/plain",
        "text/xml",
    }
)
TEXT_SUFFIXES: frozenset[str] = frozenset(
    {".csv", ".html", ".json", ".md", ".txt", ".xml", ".yaml", ".yml"}
)
_STRUCTURED_TEXT_SUFFIXES: frozenset[str] = frozenset(
    {".csv", ".json", ".xml", ".yaml", ".yml"}
)
_STRUCTURED_TEXT_CONTENT_TYPES: frozenset[str] = frozenset(
    {
        "application/json",
        "application/xml",
        "text/csv",
        "text/xml",
    }
)

# Extensions converted via sandboxed `anydoc`. Each entry maps a lowercase
# suffix to (safe_staging_extension, canonical_format_name). `.csv` stays in
# TEXT_SUFFIXES so existing text_excerpt calls remain unchanged.
CONVERTIBLE_SUFFIX_TO_FORMAT: dict[str, tuple[str, str]] = {
    ".doc": (".doc", "doc"),
    ".docx": (".docx", "docx"),
    ".docm": (".docm", "docx"),
    ".odt": (".odt", "odt"),
    ".pdf": (".pdf", "pdf"),
    ".rtf": (".rtf", "rtf"),
    ".epub": (".epub", "epub"),
    ".ppt": (".ppt", "ppt"),
    ".pps": (".pps", "ppt"),
    ".pot": (".pot", "ppt"),
    ".pptx": (".pptx", "pptx"),
    ".pptm": (".pptm", "pptx"),
    ".ppsx": (".ppsx", "pptx"),
    ".ppsm": (".ppsm", "pptx"),
    ".odp": (".odp", "odp"),
    ".xls": (".xls", "xlsx"),
    ".xlsx": (".xlsx", "xlsx"),
    ".xlsm": (".xlsm", "xlsx"),
    ".xlsb": (".xlsb", "xlsx"),
    ".ods": (".ods", "ods"),
}

# MIME types used only when the filename has no recognized suffix.
CONVERTIBLE_CONTENT_TYPES: dict[str, tuple[str, str]] = {
    "application/msword": (".doc", "doc"),
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": (
        ".docx",
        "docx",
    ),
    "application/vnd.ms-word.document.macroenabled.12": (".docm", "docx"),
    "application/vnd.oasis.opendocument.text": (".odt", "odt"),
    "application/pdf": (".pdf", "pdf"),
    "application/rtf": (".rtf", "rtf"),
    "text/rtf": (".rtf", "rtf"),
    "application/epub+zip": (".epub", "epub"),
    "application/vnd.ms-powerpoint": (".ppt", "ppt"),
    "application/vnd.openxmlformats-officedocument.presentationml.presentation": (
        ".pptx",
        "pptx",
    ),
    "application/vnd.ms-powerpoint.presentation.macroenabled.12": (".pptm", "pptx"),
    "application/vnd.openxmlformats-officedocument.presentationml.slideshow": (
        ".ppsx",
        "pptx",
    ),
    "application/vnd.ms-powerpoint.slideshow.macroenabled.12": (".ppsm", "pptx"),
    "application/vnd.oasis.opendocument.presentation": (".odp", "odp"),
    "application/vnd.ms-excel": (".xls", "xlsx"),
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": (
        ".xlsx",
        "xlsx",
    ),
    "application/vnd.ms-excel.sheet.macroenabled.12": (".xlsm", "xlsx"),
    "application/vnd.ms-excel.sheet.binary.macroenabled.12": (".xlsb", "xlsx"),
    "application/vnd.oasis.opendocument.spreadsheet": (".ods", "ods"),
}

PDF_CONVERSION_NOTE = (
    "PDF text was converted to Markdown without page numbers. "
    "Scanned or image-only pages are not OCRed and may be missing."
)

MAX_OUTLINE_ENTRIES = 30
MAX_OUTLINE_TITLE_CHARS = 120

_ATX_HEADING_RE = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.+)$")
# Bounded inner match prevents quadratic scanning on malformed unclosed tags.
_HTML_HEADING_RE = re.compile(
    r"<h([1-6])(?:\s[^<>]{0,200})?>(.{1,500}?)</h\1>",
    re.IGNORECASE | re.DOTALL,
)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WHITESPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class DocumentClassification:
    """How ``inspect_user_attachment`` should read a file."""

    mode: Literal["text", "convertible", "metadata_only"]
    staging_extension: str = ""
    format_name: str = ""
    is_pdf: bool = False


def normalize_content_type(content_type: str) -> str:
    """Return the lowercase media type without parameters."""

    return str(content_type or "").split(";", 1)[0].strip().lower()


def classify_document(
    *, filename: str = "", content_type: str = ""
) -> DocumentClassification:
    """Classify a file as text, sandbox-convertible document, or metadata only.

    A recognized filename suffix decides first so files like ``report.csv``
    uploaded with ``application/vnd.ms-excel`` stay plain text, while ``.rtf``
    sent as ``text/plain`` converts through ``anydoc``. The MIME type is used
    only when the filename has no recognized suffix.
    """

    suffix = Path(str(filename or "")).suffix.lower()
    if suffix in TEXT_SUFFIXES:
        return DocumentClassification(mode="text")
    convertible = CONVERTIBLE_SUFFIX_TO_FORMAT.get(suffix)
    if convertible is not None:
        ext, fmt = convertible
        return DocumentClassification(
            mode="convertible",
            staging_extension=ext,
            format_name=fmt,
            is_pdf=(fmt == "pdf"),
        )

    normalized_ct = normalize_content_type(content_type)
    convertible = CONVERTIBLE_CONTENT_TYPES.get(normalized_ct)
    if convertible is not None:
        ext, fmt = convertible
        return DocumentClassification(
            mode="convertible",
            staging_extension=ext,
            format_name=fmt,
            is_pdf=(fmt == "pdf"),
        )
    if normalized_ct.startswith("text/") or normalized_ct in TEXT_CONTENT_TYPES:
        return DocumentClassification(mode="text")
    return DocumentClassification(mode="metadata_only")


def validate_start_char(value: Any) -> int:
    """Validate a 0-based character offset; rejects booleans, non-ints, and negatives."""

    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError("start_char must be a non-negative integer.")
    return value


def _split_lf_keepends(text: str) -> list[str]:
    """Split ``text`` strictly on ``\\n``, keeping the trailing ``\\n`` on each piece.

    Splitting only on LF (not ``str.splitlines``) preserves ``\\r`` and Unicode
    line separators inside line text so ``lines`` + ``last_line_has_newline``
    always reassembles the exact original string.
    """

    if not text:
        return []
    parts = text.split("\n")
    if parts[-1] == "":
        return [part + "\n" for part in parts[:-1]]
    return [part + "\n" for part in parts[:-1]] + [parts[-1]]


def reassemble_text_part(part: Mapping[str, Any]) -> str:
    """Reconstruct the exact text slice from a ``page_text`` result."""

    lines = part.get("lines") or []
    if not lines:
        return ""
    joined = "\n".join(str(entry["text"]) for entry in lines)
    if part.get("last_line_has_newline"):
        return joined + "\n"
    return joined


def _outline_mode_for_text(*, content_type: str, suffix: str) -> str | None:
    lower_suffix = suffix.lower()
    if lower_suffix in _STRUCTURED_TEXT_SUFFIXES:
        return None
    if lower_suffix == ".md":
        return "markdown"
    if lower_suffix == ".html":
        return "html"

    normalized_ct = normalize_content_type(content_type)
    if normalized_ct in _STRUCTURED_TEXT_CONTENT_TYPES:
        return None
    if normalized_ct == "text/markdown":
        return "markdown"
    if normalized_ct == "text/html":
        return "html"
    return "markdown"


def page_text(
    data: bytes,
    *,
    start_char: int = 0,
    max_chars: int,
    max_lines: int,
    content_type: str = "",
    suffix: str = "",
) -> dict[str, Any]:
    """Return one paged slice of UTF-8 text without duplicating the text payload."""

    offset = validate_start_char(start_char)
    if isinstance(max_chars, bool) or not isinstance(max_chars, int) or max_chars < 1:
        raise ValueError("max_chars must be a positive integer.")
    if isinstance(max_lines, bool) or not isinstance(max_lines, int) or max_lines < 1:
        raise ValueError("max_lines must be a positive integer.")

    text = data.decode("utf-8", errors="replace")
    total_chars = len(text)
    total_lines = 0 if not text else text.count("\n") + (0 if text.endswith("\n") else 1)

    if offset > 0 and offset >= total_chars:
        return {
            "line_count_returned": 0,
            "max_lines": max_lines,
            "max_chars": max_chars,
            "truncated": False,
            "lines": [],
            "last_line_has_newline": False,
            "start_char": offset,
            "end_char": offset,
            "returned_chars": 0,
            "total_chars": total_chars,
            "total_lines": total_lines,
            "next_start_char": None,
            "past_end": True,
            "message": (
                f"start_char ({offset}) is at or past the end of the document "
                f"({total_chars} characters)."
            ),
        }

    line_number = 1 + text.count("\n", 0, offset)
    window = text[offset : offset + max_chars]
    lines: list[dict[str, Any]] = []
    consumed = 0
    last_line_has_newline = False
    for idx, piece in enumerate(_split_lf_keepends(window)):
        if idx >= max_lines:
            break
        consumed += len(piece)
        if piece.endswith("\n"):
            line_text = piece[:-1]
            last_line_has_newline = True
        else:
            line_text = piece
            last_line_has_newline = False
        lines.append({"line": line_number + idx, "text": line_text})

    end_char = offset + consumed
    truncated = end_char < total_chars
    result: dict[str, Any] = {
        "line_count_returned": len(lines),
        "max_lines": max_lines,
        "max_chars": max_chars,
        "truncated": truncated,
        "lines": lines,
        "last_line_has_newline": last_line_has_newline,
        "start_char": offset,
        "end_char": end_char,
        "returned_chars": consumed,
        "total_chars": total_chars,
        "total_lines": total_lines,
        "next_start_char": end_char if truncated else None,
        "past_end": False,
    }
    if offset == 0 and truncated:
        outline_mode = _outline_mode_for_text(content_type=content_type, suffix=suffix)
        if outline_mode is not None:
            outline = extract_outline(text, mode=outline_mode)
            if outline:
                result["outline"] = outline
    return result


def page_markdown(
    text: str,
    *,
    start_char: int = 0,
    max_chars: int,
    is_pdf: bool = False,
) -> dict[str, Any]:
    """Return one paged slice of converted Markdown text."""

    offset = validate_start_char(start_char)
    if isinstance(max_chars, bool) or not isinstance(max_chars, int) or max_chars < 1:
        raise ValueError("max_chars must be a positive integer.")

    total_chars = len(text)
    if offset > 0 and offset >= total_chars:
        result: dict[str, Any] = {
            "start_char": offset,
            "end_char": offset,
            "returned_chars": 0,
            "total_chars": total_chars,
            "max_chars": max_chars,
            "truncated": False,
            "next_start_char": None,
            "past_end": True,
            "text": "",
            "message": (
                f"start_char ({offset}) is at or past the end of the document "
                f"({total_chars} characters)."
            ),
        }
        if is_pdf:
            result["note"] = PDF_CONVERSION_NOTE
        return result

    chunk = text[offset : offset + max_chars]
    end_char = offset + len(chunk)
    truncated = end_char < total_chars
    result = {
        "start_char": offset,
        "end_char": end_char,
        "returned_chars": len(chunk),
        "total_chars": total_chars,
        "max_chars": max_chars,
        "truncated": truncated,
        "next_start_char": end_char if truncated else None,
        "past_end": False,
        "text": chunk,
    }
    if offset == 0 and truncated:
        outline = extract_outline(text, mode="markdown")
        if outline:
            result["outline"] = outline
    if is_pdf:
        result["note"] = PDF_CONVERSION_NOTE
    return result


def _clean_outline_title(raw: str) -> str:
    cleaned = _WHITESPACE_RE.sub(" ", raw).strip()
    if len(cleaned) > MAX_OUTLINE_TITLE_CHARS:
        return cleaned[: MAX_OUTLINE_TITLE_CHARS - 3].rstrip() + "..."
    return cleaned


def _strip_atx_closing_hashes(title: str) -> str:
    trimmed = title.rstrip(" \t")
    without_hashes = trimmed.rstrip("#")
    if without_hashes == trimmed:
        return trimmed
    if without_hashes == "":
        return ""
    if without_hashes[-1] in (" ", "\t"):
        return without_hashes.rstrip(" \t")
    return trimmed


def _fence_marker(line: str) -> tuple[str, int] | None:
    stripped = line.lstrip(" ")
    if len(line) - len(stripped) > 3:
        return None
    if stripped.startswith("```"):
        count = len(stripped) - len(stripped.lstrip("`"))
        if "`" not in stripped[count:]:
            return ("`", count)
    elif stripped.startswith("~~~"):
        count = len(stripped) - len(stripped.lstrip("~"))
        return ("~", count)
    return None


def _is_fence_close(line: str, fence_char: str, fence_len: int) -> bool:
    stripped = line.lstrip(" ")
    if len(line) - len(stripped) > 3:
        return False
    if not stripped.startswith(fence_char * fence_len):
        return False
    rest = stripped.lstrip(fence_char)
    return rest.strip(" \t") == ""


def _setext_level(line: str) -> int | None:
    stripped = line.lstrip(" ")
    if len(line) - len(stripped) > 3:
        return None
    core = stripped.rstrip(" \t")
    if len(core) < 3:
        return None
    if core.strip("=") == "":
        return 1
    if core.strip("-") == "":
        return 2
    return None


def _is_setext_heading_candidate(line: str) -> bool:
    stripped = line.lstrip(" ")
    if not stripped or len(line) - len(stripped) > 3:
        return False
    return not stripped.startswith(("#", ">", "|", "- ", "* ", "+ "))


def _extract_markdown_outline(text: str) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    pos = 0
    length = len(text)
    in_fence: tuple[str, int] | None = None
    prev_line: str | None = None
    prev_offset = 0

    while pos < length and len(entries) < MAX_OUTLINE_ENTRIES:
        nl = text.find("\n", pos)
        if nl == -1:
            raw_line = text[pos:]
            next_pos = length
        else:
            raw_line = text[pos:nl]
            next_pos = nl + 1
        line = raw_line[:-1] if raw_line.endswith("\r") else raw_line

        if in_fence is not None:
            if _is_fence_close(line, in_fence[0], in_fence[1]):
                in_fence = None
            pos = next_pos
            continue

        fence = _fence_marker(line)
        if fence is not None:
            in_fence = fence
            prev_line = None
            pos = next_pos
            continue

        if prev_line is not None:
            level = _setext_level(line)
            if level is not None and _is_setext_heading_candidate(prev_line):
                title = _clean_outline_title(prev_line)
                if title:
                    entries.append(
                        {"level": level, "title": title, "start_char": prev_offset}
                    )
                prev_line = None
                pos = next_pos
                continue

        atx = _ATX_HEADING_RE.match(line)
        if atx is not None:
            title = _clean_outline_title(_strip_atx_closing_hashes(atx.group(2)))
            if title:
                entries.append(
                    {"level": len(atx.group(1)), "title": title, "start_char": pos}
                )
            prev_line = None
            pos = next_pos
            continue

        if line.strip():
            prev_line = line
            prev_offset = pos
        else:
            prev_line = None
        pos = next_pos

    return entries


def _extract_html_outline(text: str) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for match in _HTML_HEADING_RE.finditer(text):
        if len(entries) >= MAX_OUTLINE_ENTRIES:
            break
        raw_inner = _HTML_TAG_RE.sub(" ", match.group(2))
        title = _clean_outline_title(html.unescape(raw_inner))
        if not title:
            continue
        entries.append(
            {
                "level": int(match.group(1)),
                "title": title,
                "start_char": match.start(),
            }
        )
    return entries


def extract_outline(
    text: str, *, mode: str = "markdown"
) -> list[dict[str, Any]]:
    """Extract up to ``MAX_OUTLINE_ENTRIES`` headings with 0-based ``start_char`` offsets."""

    if not text:
        return []
    if mode == "html":
        return _extract_html_outline(text)
    if mode == "markdown":
        return _extract_markdown_outline(text)
    return []


__all__ = [
    "CONVERTIBLE_CONTENT_TYPES",
    "CONVERTIBLE_SUFFIX_TO_FORMAT",
    "DocumentClassification",
    "MAX_OUTLINE_ENTRIES",
    "MAX_OUTLINE_TITLE_CHARS",
    "PDF_CONVERSION_NOTE",
    "TEXT_CONTENT_TYPES",
    "TEXT_SUFFIXES",
    "classify_document",
    "extract_outline",
    "normalize_content_type",
    "page_markdown",
    "page_text",
    "reassemble_text_part",
    "validate_start_char",
]
