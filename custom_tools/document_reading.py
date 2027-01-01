"""Pure document classification, paging, and outline extraction helpers.

Used by ``custom_tools.user_attachment_tools`` to decide how an inspected file
is read (plain text, sandboxed ``anydoc`` conversion to Markdown, or metadata
only), slice long text and converted Markdown into exact consecutive parts, and
build bounded heading outlines for navigation.

Design invariants:
- Known filename suffixes decide before MIME types so mislabeled files (such as
  ``.csv`` sent with ``application/vnd.ms-excel``) keep their expected format.
  When a ``text/*`` upload carries a legacy OLE binary suffix (``.doc``,
  ``.pot``, ``.ppt``, ``.pps``, ``.xls``) and its leading bytes are inspected,
  non-OLE plain-text files such as ``README.doc`` or gettext ``messages.pot``
  stay plain text while real OLE binaries convert through ``anydoc``.
- Text paging returns each character once inside ``lines`` plus
  ``last_line_has_newline`` rather than duplicating the slice in a separate
  ``text`` field, keeping maximum-size parts comfortably under the per-call
  tool-result token limit while still allowing exact character-for-character
  reassembly.
- PDFs go through the same sandboxed ``anydoc`` conversion as Office files and
  carry an explicit note that there are no page markers, printed page numbers,
  headers, and footers are kept as ordinary text (and may be joined to nearby
  sentences), and scanned pages are not OCRed.
- Outline extraction is strictly linear and bounded to the first
  ``MAX_OUTLINE_SCAN_CHARS`` characters so crafted inputs cannot stall the
  agent process.
"""

from __future__ import annotations

import html
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from access_control.call_arg_rules.common import validate_start_char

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

# Legacy OLE2 compound-document magic bytes, known convertible container
# signatures, and legacy suffixes that occasionally collide with plain-text
# filenames (such as README.doc or gettext .pot files).
OLE_COMPOUND_SIGNATURE: bytes = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"
RTF_SIGNATURE: bytes = b"{\\rtf"
ZIP_SIGNATURE: bytes = b"PK\x03\x04"
PDF_SIGNATURE: bytes = b"%PDF-"
CONVERTIBLE_MAGIC_SIGNATURES: tuple[bytes, ...] = (
    OLE_COMPOUND_SIGNATURE,
    RTF_SIGNATURE,
    ZIP_SIGNATURE,
    PDF_SIGNATURE,
)
LEGACY_OLE_SUFFIXES: frozenset[str] = frozenset(
    {".doc", ".pot", ".ppt", ".pps", ".xls"}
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
    "PDF text has no page markers. Printed page numbers, headers, and footers "
    "are kept as ordinary text and may be joined to nearby sentences. "
    "Scanned or image-only pages are not OCRed and may be missing."
)

MAX_OUTLINE_ENTRIES = 30
MAX_OUTLINE_TITLE_CHARS = 120
MAX_OUTLINE_SCAN_CHARS = 1_000_000
MAX_HTML_OPEN_TAG_ATTR_CHARS = 200
MAX_HTML_HEADING_INNER_CHARS = 500
MAX_HTML_FAILED_CANDIDATES = 500
MAX_FRONT_MATTER_LINES = 100
MAX_FRONT_MATTER_CHARS = 16_384

_ATX_HEADING_RE = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.+)$")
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


def _classification_from_bytes(header: bytes) -> DocumentClassification | None:
    """Classify unambiguous convertible formats directly from leading magic bytes."""

    if header.startswith(PDF_SIGNATURE):
        return DocumentClassification(
            mode="convertible",
            staging_extension=".pdf",
            format_name="pdf",
            is_pdf=True,
        )
    if header.startswith(RTF_SIGNATURE):
        return DocumentClassification(
            mode="convertible",
            staging_extension=".rtf",
            format_name="rtf",
            is_pdf=False,
        )
    return None


def classify_document(
    *,
    filename: str = "",
    content_type: str = "",
    header: bytes | None = None,
) -> DocumentClassification:
    """Classify a file as text, sandbox-convertible document, or metadata only.

    A recognized filename suffix decides first so files like ``report.csv``
    uploaded with ``application/vnd.ms-excel`` stay plain text, while ``.rtf``
    sent as ``text/plain`` converts through ``anydoc``. When leading ``header``
    bytes are provided, unambiguous convertible signatures (``%PDF-``,
    ``{\\rtf``) decide before falling back to plain text, and a legacy OLE
    suffix (``.doc``, ``.pot``, ``.ppt``, ``.pps``, ``.xls``) with a non-
    convertible ``text/*`` MIME type stays plain text only when its header does
    not start with a known convertible container signature (OLE2, RTF, ZIP, or
    PDF) so files like ``README.doc`` and gettext ``messages.pot`` keep working
    while RTF/OOXML/PDF files wearing a ``.doc`` extension still convert.
    """

    suffix = Path(str(filename or "")).suffix.lower()
    normalized_ct = normalize_content_type(content_type)
    if suffix in TEXT_SUFFIXES:
        return DocumentClassification(mode="text")
    convertible = CONVERTIBLE_SUFFIX_TO_FORMAT.get(suffix)
    if convertible is not None:
        if header is not None:
            from_bytes = _classification_from_bytes(header)
            if from_bytes is not None:
                return from_bytes
        if (
            suffix in LEGACY_OLE_SUFFIXES
            and normalized_ct.startswith("text/")
            and normalized_ct not in CONVERTIBLE_CONTENT_TYPES
            and header is not None
            and not any(header.startswith(sig) for sig in CONVERTIBLE_MAGIC_SIGNATURES)
        ):
            return DocumentClassification(mode="text")
        if normalized_ct == "text/rtf" and suffix in LEGACY_OLE_SUFFIXES:
            ext, fmt = CONVERTIBLE_CONTENT_TYPES[normalized_ct]
        else:
            ext, fmt = convertible
        return DocumentClassification(
            mode="convertible",
            staging_extension=ext,
            format_name=fmt,
            is_pdf=(fmt == "pdf"),
        )

    convertible = CONVERTIBLE_CONTENT_TYPES.get(normalized_ct)
    if convertible is not None:
        if header is not None:
            from_bytes = _classification_from_bytes(header)
            if from_bytes is not None:
                return from_bytes
        ext, fmt = convertible
        return DocumentClassification(
            mode="convertible",
            staging_extension=ext,
            format_name=fmt,
            is_pdf=(fmt == "pdf"),
        )
    if header is not None:
        from_bytes = _classification_from_bytes(header)
        if from_bytes is not None:
            return from_bytes
    if normalized_ct.startswith("text/") or normalized_ct in TEXT_CONTENT_TYPES:
        return DocumentClassification(mode="text")
    return DocumentClassification(mode="metadata_only")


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
    if lower_suffix in {".md", ".markdown"}:
        return "markdown"
    if lower_suffix in {".html", ".htm"}:
        return "html"
    if lower_suffix == ".txt":
        return "atx"

    normalized_ct = normalize_content_type(content_type)
    if normalized_ct == "text/markdown":
        return "markdown"
    if normalized_ct == "text/html":
        return "html"
    if not lower_suffix and normalized_ct == "text/plain":
        return "atx"
    return None


def _attach_outline(result: dict[str, Any], text: str, *, mode: str) -> None:
    outline, scanned_chars, partial = _extract_outline_with_coverage(text, mode=mode)
    if outline:
        result["outline"] = outline
    if partial:
        result["outline_partial"] = True
        result["outline_scanned_chars"] = scanned_chars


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
            _attach_outline(result, text, mode=outline_mode)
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
        _attach_outline(result, text, mode="markdown")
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
    if len(line) - len(stripped) > 3 or not stripped or stripped[0] != fence_char:
        return False
    rest = stripped.lstrip(fence_char)
    count = len(stripped) - len(rest)
    return count >= fence_len and rest.strip(" \t") == ""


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


def _skip_front_matter(text: str, scan_limit: int) -> int:
    """Return the offset right after a leading YAML/TOML front matter block, or 0."""

    nl = text.find("\n", 0, scan_limit)
    if nl == -1:
        return 0
    first = text[:nl]
    if first.endswith("\r"):
        first = first[:-1]
    if first.startswith("\ufeff"):
        first = first[1:]
    first = first.rstrip(" \t")
    if first == "---":
        closers = ("---", "...")
    elif first == "+++":
        closers = ("+++",)
    else:
        return 0

    pos = nl + 1
    limit = min(scan_limit, MAX_FRONT_MATTER_CHARS)
    seen_body_line = False
    for line_index in range(MAX_FRONT_MATTER_LINES):
        if pos >= limit:
            return 0
        next_nl = text.find("\n", pos, limit)
        if next_nl == -1:
            raw = text[pos:limit]
            next_pos = limit
        else:
            raw = text[pos:next_nl]
            next_pos = next_nl + 1
        line = raw[:-1] if raw.endswith("\r") else raw
        if line_index == 0 and (not line.strip() or _ATX_HEADING_RE.match(line)):
            # A horizontal rule followed by a blank line or heading is not front matter.
            return 0
        if line.rstrip(" \t") in closers:
            return next_pos if seen_body_line else 0
        if line.strip():
            seen_body_line = True
        pos = next_pos
    return 0


def _extract_markdown_outline(
    text: str,
    *,
    allow_setext: bool = True,
    max_scan_chars: int = MAX_OUTLINE_SCAN_CHARS,
) -> tuple[list[dict[str, Any]], int, bool]:
    entries: list[dict[str, Any]] = []
    scan_limit = min(len(text), max_scan_chars)
    pos = _skip_front_matter(text, scan_limit) if allow_setext else 0
    in_fence: tuple[str, int] | None = None
    prev_line: str | None = None
    prev_offset = 0

    while pos < scan_limit and len(entries) < MAX_OUTLINE_ENTRIES:
        nl = text.find("\n", pos, scan_limit)
        if nl == -1:
            raw_line = text[pos:scan_limit]
            next_pos = scan_limit
        else:
            raw_line = text[pos:nl]
            next_pos = nl + 1
        line = raw_line[:-1] if raw_line.endswith("\r") else raw_line
        if pos == 0 and line.startswith("\ufeff"):
            line = line[1:]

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

        if allow_setext and prev_line is not None:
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

        if allow_setext and line.strip():
            prev_line = line
            prev_offset = pos
        else:
            prev_line = None
        pos = next_pos

    return entries, pos, pos < len(text)


def _match_html_heading_open(text: str, pos: int, scan_limit: int) -> tuple[int, int] | None:
    """If ``text[pos:]`` starts an ``<h1..h6 ...>`` tag, return ``(level, body_start)``."""

    if pos + 3 >= scan_limit:
        return None
    if text[pos + 1] not in ("h", "H"):
        return None
    level_ch = text[pos + 2]
    if level_ch not in "123456":
        return None
    after = text[pos + 3]
    if after == ">":
        return int(level_ch), pos + 4
    if after not in (" ", "\t", "\r", "\n"):
        return None
    attr_end = min(scan_limit, pos + 4 + MAX_HTML_OPEN_TAG_ATTR_CHARS)
    gt = text.find(">", pos + 4, attr_end)
    if gt == -1:
        return None
    if text.find("<", pos + 4, gt) != -1:
        return None
    return int(level_ch), gt + 1


def _extract_html_outline(
    text: str,
    *,
    max_scan_chars: int = MAX_OUTLINE_SCAN_CHARS,
) -> tuple[list[dict[str, Any]], int, bool]:
    entries: list[dict[str, Any]] = []
    scan_limit = min(len(text), max_scan_chars)
    pos = 0
    failed_candidates = 0

    while pos < scan_limit and len(entries) < MAX_OUTLINE_ENTRIES:
        lt = text.find("<", pos, scan_limit)
        if lt == -1:
            pos = scan_limit
            break
        opened = _match_html_heading_open(text, lt, scan_limit)
        if opened is None:
            pos = lt + 1
            continue
        level, body_start = opened
        close_tag = f"</h{level}>"
        close_limit = min(scan_limit, body_start + MAX_HTML_HEADING_INNER_CHARS + len(close_tag))
        window = text[body_start:close_limit]
        close_idx = window.lower().find(close_tag)
        if close_idx == -1:
            failed_candidates += 1
            pos = body_start
            if failed_candidates >= MAX_HTML_FAILED_CANDIDATES:
                break
            continue

        raw_inner = _HTML_TAG_RE.sub(" ", window[:close_idx])
        title = _clean_outline_title(html.unescape(raw_inner))
        pos = body_start + close_idx + len(close_tag)
        if title:
            entries.append({"level": level, "title": title, "start_char": lt})

    return entries, pos, pos < len(text)


def _extract_outline_with_coverage(
    text: str,
    *,
    mode: str = "markdown",
    max_scan_chars: int = MAX_OUTLINE_SCAN_CHARS,
) -> tuple[list[dict[str, Any]], int, bool]:
    if not text:
        return [], 0, False
    if mode == "html":
        return _extract_html_outline(text, max_scan_chars=max_scan_chars)
    if mode == "markdown":
        return _extract_markdown_outline(
            text, allow_setext=True, max_scan_chars=max_scan_chars
        )
    if mode == "atx":
        return _extract_markdown_outline(
            text, allow_setext=False, max_scan_chars=max_scan_chars
        )
    return [], len(text), False


def extract_outline(
    text: str,
    *,
    mode: str = "markdown",
    max_scan_chars: int = MAX_OUTLINE_SCAN_CHARS,
) -> list[dict[str, Any]]:
    """Extract up to ``MAX_OUTLINE_ENTRIES`` headings with 0-based ``start_char`` offsets."""

    entries, _, _ = _extract_outline_with_coverage(
        text, mode=mode, max_scan_chars=max_scan_chars
    )
    return entries


__all__ = [
    "CONVERTIBLE_CONTENT_TYPES",
    "CONVERTIBLE_SUFFIX_TO_FORMAT",
    "DocumentClassification",
    "LEGACY_OLE_SUFFIXES",
    "MAX_HTML_FAILED_CANDIDATES",
    "MAX_OUTLINE_ENTRIES",
    "MAX_OUTLINE_SCAN_CHARS",
    "MAX_OUTLINE_TITLE_CHARS",
    "OLE_COMPOUND_SIGNATURE",
    "PDF_CONVERSION_NOTE",
    "TEXT_CONTENT_TYPES",
    "TEXT_SUFFIXES",
    "classify_document",
    "extract_outline",
    "normalize_content_type",
    "page_markdown",
    "page_text",
    "reassemble_text_part",
]
