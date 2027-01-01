"""Tests for document classification, paging, outlines, and sandboxed conversion."""

from __future__ import annotations

import hashlib
import json
import os
import stat
import sys
import threading
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from access_control.call_arg_rules.common import validate_start_char
from custom_agents.token_estimation import estimate_tokens
from custom_agents.tool_result_hygiene import classify_tool_result_text
from custom_tools.code_sandbox import (
    CODE_SANDBOX_OFF,
    ENV_CODE_SANDBOX_EXTRA_READ_PATHS,
    ENV_CODE_SANDBOX_EXTRA_WRITE_PATHS,
    ENV_CODE_SANDBOX_MODE,
    document_conversion_sandbox_refusal,
)
from custom_tools.document_conversion import (
    DEFAULT_CONVERSION_TIMEOUT_SECONDS,
    MAX_CONCURRENT_CONVERSIONS,
    MAX_CONVERSION_MEMORY_BYTES,
    MAX_CONVERTED_MARKDOWN_BYTES,
    REASON_ANYDOC_UNAVAILABLE,
    REASON_CONVERSION_BUSY,
    REASON_CONVERSION_CANCELLED,
    REASON_CONVERSION_FAILED,
    REASON_CONVERSION_START_FAILED,
    REASON_CONVERSION_TIMEOUT,
    REASON_DOCUMENT_TOO_COMPLEX,
    REASON_OUTPUT_TOO_LARGE,
    REASON_PDF_NO_TEXT,
    REASON_SANDBOX_UNAVAILABLE,
    REASON_SOURCE_CHECK_FAILED,
    REASON_SOURCE_DELETED,
    REASON_TEMP_STORAGE_UNAVAILABLE,
    anydoc_binary_hash,
    convert_document_to_markdown,
)
from custom_tools.document_reading import (
    CONVERTIBLE_CONTENT_TYPES,
    CONVERTIBLE_SUFFIX_TO_FORMAT,
    MAX_OUTLINE_ENTRIES,
    MAX_OUTLINE_SCAN_CHARS,
    MAX_OUTLINE_TITLE_CHARS,
    OLE_COMPOUND_SIGNATURE,
    PDF_CONVERSION_NOTE,
    TEXT_SUFFIXES,
    classify_document,
    extract_outline,
    page_markdown,
    page_text,
    reassemble_text_part,
)
from custom_tools.task_uploads import tool_result
from default_values import AGENT_DEFAULTS


def _require_strict_sandbox() -> None:
    refusal = document_conversion_sandbox_refusal({ENV_CODE_SANDBOX_MODE: "required"})
    if refusal is not None:
        pytest.skip(f"Strict Landlock+seccomp sandbox unavailable on this host: {refusal.message}")


def _write_fake_anydoc(path: Path, body: str) -> Path:
    script = f"#!{sys.executable}\n{body}"
    path.write_text(script, encoding="utf-8")
    path.chmod(0o755)
    return path


# --- Format classification ------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("filename", "expected_ext", "expected_fmt", "expected_pdf"),
    [
        ("report.doc", ".doc", "doc", False),
        ("report.docx", ".docx", "docx", False),
        ("macro.docm", ".docm", "docx", False),
        ("letter.odt", ".odt", "odt", False),
        ("manual.pdf", ".pdf", "pdf", True),
        ("NOTES.RTF", ".rtf", "rtf", False),
        ("book.epub", ".epub", "epub", False),
        ("deck.ppt", ".ppt", "ppt", False),
        ("show.pps", ".pps", "ppt", False),
        ("template.pot", ".pot", "ppt", False),
        ("slides.pptx", ".pptx", "pptx", False),
        ("slides.pptm", ".pptm", "pptx", False),
        ("slides.ppsx", ".ppsx", "pptx", False),
        ("slides.ppsm", ".ppsm", "pptx", False),
        ("deck.odp", ".odp", "odp", False),
        ("budget.xls", ".xls", "xlsx", False),
        ("budget.xlsx", ".xlsx", "xlsx", False),
        ("budget.xlsm", ".xlsm", "xlsx", False),
        ("budget.xlsb", ".xlsb", "xlsx", False),
        ("budget.ods", ".ods", "ods", False),
    ],
)
def test_classify_convertible_suffixes(
    filename: str, expected_ext: str, expected_fmt: str, expected_pdf: bool
) -> None:
    classified = classify_document(filename=filename, content_type="application/octet-stream")
    assert classified.mode == "convertible"
    assert classified.staging_extension == expected_ext
    assert classified.format_name == expected_fmt
    assert classified.is_pdf is expected_pdf


def test_classify_suffix_decides_before_mime_type() -> None:
    """Known suffixes decide first so Windows .csv uploads labeled as Excel stay text."""

    csv_as_excel = classify_document(
        filename="report.csv",
        content_type="application/vnd.ms-excel",
    )
    assert csv_as_excel.mode == "text"

    txt_as_rtf = classify_document(filename="plain.txt", content_type="text/rtf")
    assert txt_as_rtf.mode == "text"

    rtf_as_plain = classify_document(
        filename="memo.rtf",
        content_type="text/plain",
        header=b"{\\rtf1\\ansi hello}",
    )
    assert rtf_as_plain.mode == "convertible"
    assert rtf_as_plain.staging_extension == ".rtf"
    assert rtf_as_plain.format_name == "rtf"

    for suffix in TEXT_SUFFIXES:
        assert (
            classify_document(
                filename=f"sample{suffix}",
                content_type="application/vnd.ms-excel",
            ).mode
            == "text"
        )


def test_classify_legacy_ole_suffix_with_text_mime_respects_magic_bytes() -> None:
    """Plain-text README.doc and messages.pot stay text unless they carry the OLE signature."""

    for name in ("README.doc", "messages.pot", "notes.ppt", "table.xls"):
        plain = classify_document(
            filename=name,
            content_type="text/plain; charset=utf-8",
            header=b'msgid "hello"\nmsgstr "world"\n',
        )
        assert plain.mode == "text"

        ole = classify_document(
            filename=name,
            content_type="text/plain",
            header=OLE_COMPOUND_SIGNATURE + b"\x00\x00",
        )
        assert ole.mode == "convertible"

        # Non-text MIME types always convert even without OLE header bytes.
        binary_ct = classify_document(
            filename=name,
            content_type="application/octet-stream",
            header=b"not ole",
        )
        assert binary_ct.mode == "convertible"

    # RTF, OOXML ZIP, and PDF bytes wearing a .doc extension stay convertible even with text/* MIME types.
    rtf_doc_text_rtf = classify_document(
        filename="memo.doc",
        content_type="text/rtf",
        header=b"{\\rtf1\\ansi Hello}",
    )
    assert rtf_doc_text_rtf.mode == "convertible"
    assert rtf_doc_text_rtf.format_name == "rtf"

    rtf_doc_text_rtf_no_header = classify_document(
        filename="memo.doc",
        content_type="text/rtf",
    )
    assert rtf_doc_text_rtf_no_header.mode == "convertible"
    assert rtf_doc_text_rtf_no_header.format_name == "rtf"

    rtf_doc_text_plain = classify_document(
        filename="memo.doc",
        content_type="text/plain",
        header=b"{\\rtf1\\ansi Hello}",
    )
    assert rtf_doc_text_plain.mode == "convertible"
    assert rtf_doc_text_plain.format_name == "rtf"

    zip_doc_text_plain = classify_document(
        filename="memo.doc",
        content_type="text/plain",
        header=b"PK\x03\x04\x14\x00\x00\x00",
    )
    assert zip_doc_text_plain.mode == "convertible"

    pdf_doc_text_plain = classify_document(
        filename="memo.doc",
        content_type="text/plain",
        header=b"%PDF-1.7\n",
    )
    assert pdf_doc_text_plain.mode == "convertible"
    assert pdf_doc_text_plain.is_pdf is True

    # Extensionless text/plain files with PDF or RTF bytes decide by their bytes before falling back to text.
    extless_rtf = classify_document(
        filename="attachment",
        content_type="text/plain",
        header=b"{\\rtf1\\ansi Body}",
    )
    assert extless_rtf.mode == "convertible"
    assert extless_rtf.format_name == "rtf"

    extless_pdf = classify_document(
        filename="attachment",
        content_type="text/plain",
        header=b"%PDF-1.4\n",
    )
    assert extless_pdf.mode == "convertible"
    assert extless_pdf.is_pdf is True


def test_classify_uses_mime_type_when_suffix_is_missing_or_unknown() -> None:
    for content_type, (expected_ext, expected_fmt) in CONVERTIBLE_CONTENT_TYPES.items():
        classified = classify_document(
            filename="attachment",
            content_type=f"{content_type}; charset=utf-8",
        )
        assert classified.mode == "convertible"
        assert classified.staging_extension == expected_ext
        assert classified.format_name == expected_fmt
        assert classified.is_pdf is (expected_fmt == "pdf")

    assert classify_document(filename="README", content_type="text/plain; charset=utf-8").mode == "text"
    assert classify_document(filename="data.bin", content_type="application/json").mode == "text"
    assert classify_document(filename="photo.png", content_type="image/png").mode == "metadata_only"
    assert classify_document(filename="archive.zip", content_type="application/zip").mode == "metadata_only"
    assert len(CONVERTIBLE_SUFFIX_TO_FORMAT) == 20


# --- start_char validation ------------------------------------------------------------------------


def test_validate_start_char_rejects_invalid_values() -> None:
    assert validate_start_char(0) == 0
    assert validate_start_char(42) == 42

    for bad in (-1, -100, True, False, 1.5, "0", "10", None):
        with pytest.raises(ValueError, match="start_char"):
            validate_start_char(bad)


# --- Text paging ----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "max_chars", "max_lines"),
    [
        ("alpha\nbeta\ngamma\ndelta\n", 7, 10),
        ("alpha\nbeta\ngamma\ndelta", 5, 2),
        ("line1\r\nline2\r\nline3\r\n", 4, 10),
        ("a\rb\u2028c\nd\n\ne", 3, 2),
        ("one very long line without any line breaks at all 0123456789", 11, 5),
        ("\n\n\n", 1, 1),
        ("Überraschung! Größe, Maße & Straße.\nZweite Zeile: äöüß €\n", 9, 2),
        ("Привет мир\n中文测试\n日本語テスト\n", 8, 2),
        ("exact", 5, 1),
        ("exact\n", 6, 1),
    ],
)
def test_page_text_consecutive_parts_reconstruct_exact_document(
    text: str, max_chars: int, max_lines: int
) -> None:
    data = text.encode("utf-8")
    collected: list[str] = []
    start = 0
    steps = 0

    while True:
        part = page_text(data, start_char=start, max_chars=max_chars, max_lines=max_lines)
        assert "text" not in part  # Never duplicate characters in a second field
        assert part["start_char"] == start
        assert part["total_chars"] == len(text)
        assert part["past_end"] is False
        piece = reassemble_text_part(part)
        assert len(piece) == part["returned_chars"]
        assert part["end_char"] == start + part["returned_chars"]
        assert piece == text[part["start_char"] : part["end_char"]]
        collected.append(piece)
        steps += 1
        assert steps <= len(text) + 2
        if not part["truncated"]:
            assert part["next_start_char"] is None
            assert part["end_char"] == len(text)
            break
        assert part["next_start_char"] == part["end_char"]
        start = part["next_start_char"]

    assert "".join(collected) == text


def test_page_text_preserves_existing_fields_and_line_numbers() -> None:
    text = "first line\nsecond line\nthird line\n"
    first = page_text(text.encode("utf-8"), start_char=0, max_chars=15, max_lines=80)
    assert first["lines"] == [
        {"line": 1, "text": "first line"},
        {"line": 2, "text": "seco"},
    ]
    assert first["line_count_returned"] == 2
    assert first["max_lines"] == 80
    assert first["max_chars"] == 15
    assert first["truncated"] is True
    assert first["last_line_has_newline"] is False
    assert first["total_lines"] == 3
    assert first["next_start_char"] == 15

    second = page_text(text.encode("utf-8"), start_char=15, max_chars=100, max_lines=80)
    assert second["lines"] == [
        {"line": 2, "text": "nd line"},
        {"line": 3, "text": "third line"},
    ]
    assert second["last_line_has_newline"] is True
    assert second["truncated"] is False
    assert second["next_start_char"] is None
    assert reassemble_text_part(first) + reassemble_text_part(second) == text


def test_page_text_empty_and_past_end() -> None:
    empty = page_text(b"", start_char=0, max_chars=100, max_lines=10)
    assert empty["past_end"] is False
    assert empty["lines"] == []
    assert empty["total_chars"] == 0
    assert empty["total_lines"] == 0
    assert empty["truncated"] is False
    assert empty["next_start_char"] is None

    empty_past = page_text(b"", start_char=1, max_chars=100, max_lines=10)
    assert empty_past["past_end"] is True
    assert empty_past["lines"] == []
    assert "past the end" in empty_past["message"]

    data = b"hello\n"
    at_end = page_text(data, start_char=6, max_chars=100, max_lines=10)
    assert at_end["past_end"] is True
    assert at_end["returned_chars"] == 0
    assert at_end["total_chars"] == 6
    assert at_end["next_start_char"] is None
    assert "6" in at_end["message"]


@pytest.mark.parametrize(
    ("label", "line_template"),
    [
        (
            "english",
            "Section {i:03d}: quarterly operational summary covering latency, retries, and capacity.\n",
        ),
        (
            "german",
            "Abschnitt {i:03d}: Übersicht über Größe, Maße, Prüfung und Änderungen der Straße.\n",
        ),
        (
            "russian",
            "Раздел {i:03d}: подробный квартальный отчёт о задержках, повторах и нагрузке системы.\n",
        ),
        (
            "chinese",
            "第{i:03d}节：本季度系统延迟、重试策略、容量规划与稳定性审计详细说明记录内容。\n",
        ),
        (
            "japanese",
            "第{i:03d}節：四半期ごとの遅延、再試行、容量計画および運用監視の詳細レポートです。\n",
        ),
    ],
)
def test_page_text_max_part_stays_below_default_tool_result_limit(
    label: str, line_template: str
) -> None:
    """A maximum-size 12,000-char / 200-line text part stays under the default 9,000-token limit."""

    del label
    text = "".join(line_template.format(i=i) for i in range(400))
    part = page_text(
        text.encode("utf-8"),
        start_char=0,
        max_chars=12000,
        max_lines=200,
        content_type="text/plain",
        suffix=".txt",
    )
    wrapped = tool_result(
        "success",
        {
            "attachment": {
                "attachment_id": "att_big",
                "filename": "notes.txt",
                "content_type": "text/plain",
                "kind": "document",
                "size_bytes": len(text.encode("utf-8")),
                "sha256": "a" * 64,
            },
            "bytes_returned_inline": 0,
            "binary_bytes_included": False,
            "inspection": {"kind": "text_excerpt", **part},
        },
    )
    rendered = wrapped["content"][0]["text"]
    limit = AGENT_DEFAULTS.max_tool_result_tokens_per_call.value
    assert limit is not None
    tokens = estimate_tokens(rendered)
    assert tokens < limit, f"estimated {tokens} tokens >= default limit {limit}"
    decision = classify_tool_result_text(
        rendered,
        estimate_tokens=estimate_tokens,
        max_tokens_per_call=limit,
    )
    assert decision is None, f"unexpected hygiene offload: {decision}"


def test_tool_result_replaces_lone_surrogates_and_preserves_utf8() -> None:
    wrapped = tool_result(
        "success",
        {"filename": "bad\udcffname_отчёт_文档.txt", "text": "日本語テスト"},
    )
    rendered = wrapped["content"][0]["text"]
    # Encodes cleanly as strict UTF-8 and preserves non-ASCII without \uXXXX bloat.
    encoded = rendered.encode("utf-8")
    assert b"\\u" not in encoded
    parsed = json.loads(rendered)
    assert parsed["filename"] == "bad\ufffdname_отчёт_文档.txt"
    assert parsed["text"] == "日本語テスト"


# --- Markdown paging ------------------------------------------------------------------------------


def test_page_markdown_consecutive_parts_and_pdf_note() -> None:
    markdown = "# Report\n\n" + "".join(
        f"## Section {i}\n\nParagraph content for section {i} with details.\n\n"
        for i in range(1, 30)
    )
    pieces: list[str] = []
    start = 0
    first_part = None
    while True:
        part = page_markdown(markdown, start_char=start, max_chars=250, is_pdf=True)
        if first_part is None:
            first_part = part
        else:
            assert "outline" not in part
        assert part["note"] == PDF_CONVERSION_NOTE
        assert "page_spans" not in part
        assert "page_count" not in part
        pieces.append(part["text"])
        if not part["truncated"]:
            assert part["next_start_char"] is None
            break
        start = part["next_start_char"]

    assert "".join(pieces) == markdown
    assert first_part is not None and "outline" in first_part
    for entry in first_part["outline"]:
        assert "page" not in entry
        assert markdown[entry["start_char"] :].startswith("#")

    past = page_markdown(markdown, start_char=len(markdown) + 5, max_chars=250, is_pdf=True)
    assert past["past_end"] is True
    assert past["text"] == ""
    assert past["note"] == PDF_CONVERSION_NOTE
    assert "past the end" in past["message"]

    non_pdf = page_markdown("# Short\n\nBody.\n", start_char=0, max_chars=250, is_pdf=False)
    assert "note" not in non_pdf
    assert "outline" not in non_pdf
    assert non_pdf["truncated"] is False


@pytest.mark.parametrize(
    ("heading_template", "body_line"),
    [
        (
            "## Abschnitt {i:02d}: Ausführlicher Bericht über Größe und Maße\n\n",
            "Übersicht über Größe, Maße, Prüfung und Änderungen der Straße.\n",
        ),
        (
            "## Раздел {i:02d}: Подробный квартальный отчёт о работе службы\n\n",
            "Подробное описание архитектуры, отказоустойчивости, журналов и резервного копирования.\n",
        ),
        (
            "## 第{i:02d}章：系统架构设计与长期容量规划详细说明\n\n",
            "本节详细介绍分布式消息队列、缓存淘汰策略、安全沙箱隔离以及故障恢复流程。\n",
        ),
        (
            "## 第{i:02d}章：四半期運用レビューとセキュリティ監査報告\n\n",
            "本節ではファイル変換サンドボックス、権限境界、保持期間管理の詳細を説明します。\n",
        ),
    ],
)
def test_page_markdown_max_part_with_full_outline_stays_below_default_tool_result_limit(
    heading_template: str, body_line: str
) -> None:
    sections = "".join(
        heading_template.format(i=i) + (body_line * 12) + "\n"
        for i in range(1, MAX_OUTLINE_ENTRIES + 5)
    )
    part = page_markdown(sections, start_char=0, max_chars=12000, is_pdf=True)
    assert len(part["outline"]) == MAX_OUTLINE_ENTRIES
    # Use the exact inspect_user_attachment 'converted_markdown' payload shape (no 'cached' field).
    inspection = {"kind": "converted_markdown", "format": "pdf", **part}
    assert "cached" not in inspection
    wrapped = tool_result(
        "success",
        {
            "attachment": {
                "attachment_id": "att_token_budget_check",
                "filename": "long_multilingual_report.pdf",
                "content_type": "application/pdf",
                "kind": "document",
                "size_bytes": len(sections.encode("utf-8")),
                "sha256": hashlib.sha256(sections.encode("utf-8")).hexdigest(),
            },
            "bytes_returned_inline": 0,
            "binary_bytes_included": False,
            "inspection": inspection,
        },
    )
    rendered = wrapped["content"][0]["text"]
    limit = AGENT_DEFAULTS.max_tool_result_tokens_per_call.value
    assert limit is not None
    tokens = estimate_tokens(rendered)
    assert tokens < limit, f"estimated {tokens} tokens >= default limit {limit}"
    assert (
        classify_tool_result_text(
            rendered,
            estimate_tokens=estimate_tokens,
            max_tokens_per_call=limit,
        )
        is None
    )


# --- Outlines -------------------------------------------------------------------------------------


def test_extract_markdown_outline_handles_atx_setext_fences_front_matter_and_bom() -> None:
    doc = (
        "\ufeff---\n"
        "title: My post\n"
        "date: 2026-01-01\n"
        "---\n"
        "Title Line\n"
        "==========\n"
        "\n"
        "```python\n"
        "# Not a heading inside backtick fence\n"
        "Not Setext\n"
        "---\n"
        "```\n"
        "\n"
        "~~~md\n"
        "## Not a heading inside tilde fence\n"
        "~~~\n"
        "\n"
        "## Overview ##\n"
        "### C# Notes\n"
        "Subheading\n"
        "---\n"
        "- list item\n"
        "---\n"
        "#### " + ("X" * 200) + "\n"
    )
    outline = extract_outline(doc, mode="markdown")
    assert [(e["level"], e["title"]) for e in outline[:4]] == [
        (1, "Title Line"),
        (2, "Overview"),
        (3, "C# Notes"),
        (2, "Subheading"),
    ]
    assert len(outline) == 5
    assert len(outline[4]["title"]) == MAX_OUTLINE_TITLE_CHARS
    assert outline[4]["title"].endswith("...")

    # Every start_char jumps directly to the heading text in the source document.
    assert doc[outline[0]["start_char"] :].startswith("Title Line")
    assert doc[outline[1]["start_char"] :].startswith("## Overview")
    assert doc[outline[2]["start_char"] :].startswith("### C# Notes")
    assert doc[outline[3]["start_char"] :].startswith("Subheading")
    assert doc[outline[4]["start_char"] :].startswith("#### XXXX")

    # Leading BOM before an ATX heading keeps start_char at 0.
    bom_doc = "\ufeff# First Heading\n\nBody.\n## Second\n"
    bom_outline = extract_outline(bom_doc, mode="markdown")
    assert bom_outline == [
        {"level": 1, "title": "First Heading", "start_char": 0},
        {"level": 2, "title": "Second", "start_char": bom_doc.index("## Second")},
    ]

    many = "".join(f"# Heading {i}\nBody.\n" for i in range(MAX_OUTLINE_ENTRIES + 20))
    capped = extract_outline(many, mode="markdown")
    assert len(capped) == MAX_OUTLINE_ENTRIES
    assert capped[-1]["title"] == f"Heading {MAX_OUTLINE_ENTRIES - 1}"


def test_outline_mode_avoids_code_comments_and_log_separators() -> None:
    python_src = "# set the path\nimport os\n" + ("x = 1\n" * 100)
    py_part = page_text(
        python_src.encode("utf-8"),
        start_char=0,
        max_chars=50,
        max_lines=10,
        content_type="text/x-python",
        suffix=".py",
    )
    assert "outline" not in py_part

    py_no_suffix = page_text(
        python_src.encode("utf-8"),
        start_char=0,
        max_chars=50,
        max_lines=10,
        content_type="text/x-python",
        suffix="",
    )
    assert "outline" not in py_no_suffix

    log_doc = "2026-01-01 INFO started\n-----\n" + ("line\n" * 100)
    log_part = page_text(
        log_doc.encode("utf-8"),
        start_char=0,
        max_chars=50,
        max_lines=10,
        content_type="text/plain",
        suffix=".log",
    )
    assert "outline" not in log_part

    # Plain .txt ignores '-----' Setext underlines while keeping explicit '#' headings.
    txt_doc = "Header line\n-----\n# Real Section\n" + ("body line\n" * 100)
    txt_part = page_text(
        txt_doc.encode("utf-8"),
        start_char=0,
        max_chars=50,
        max_lines=10,
        content_type="text/plain",
        suffix=".txt",
    )
    assert txt_part["outline"] == [
        {"level": 1, "title": "Real Section", "start_char": txt_doc.index("# Real Section")}
    ]


def test_extract_html_outline_and_structured_text_suppression() -> None:
    doc = (
        "<html><body>\n"
        '<h1 class="top">Main &amp; <span>Title</span></h1>\n'
        "<p>Intro paragraph.</p>\n"
        "<h2>Second Section</h2>\n"
        "<p>" + ("word " * 100) + "</p>\n"
        "</body></html>"
    )
    part = page_text(
        doc.encode("utf-8"),
        start_char=0,
        max_chars=120,
        max_lines=20,
        content_type="text/html",
        suffix=".html",
    )
    assert part["truncated"] is True
    assert part["outline"] == [
        {"level": 1, "title": "Main & Title", "start_char": doc.index("<h1")},
        {"level": 2, "title": "Second Section", "start_char": doc.index("<h2")},
    ]
    assert "outline_partial" not in part

    # Structured data formats do not emit spurious outlines.
    csv_doc = "# comment\ncol1,col2\n" + ("1,2\n" * 100)
    csv_part = page_text(
        csv_doc.encode("utf-8"),
        start_char=0,
        max_chars=50,
        max_lines=10,
        content_type="text/csv",
        suffix=".csv",
    )
    assert "outline" not in csv_part


def test_outline_extraction_is_linear_on_crafted_fence_and_unclosed_html() -> None:
    """Crafted long fences and unclosed <h1> tags finish quickly without stalling other threads."""

    # (1) Long opening fence followed by many short lines (formerly quadratic).
    crafted_md = ("`" * 200_000) + ("\n" * 100_000) + "# After\n"
    started = time.monotonic()
    md_outline = extract_outline(crafted_md, mode="markdown")
    md_elapsed = time.monotonic() - started
    assert md_outline == []
    assert md_elapsed < 1.0, f"fence scan took {md_elapsed:.2f}s"

    # (2) 4 MiB of unclosed <h1> tags must stop early and never stall another thread.
    crafted_html = "<h1>" * 1_000_000
    ticks: list[float] = []
    stop_heartbeat = threading.Event()

    def heartbeat() -> None:
        while not stop_heartbeat.is_set():
            ticks.append(time.monotonic())
            time.sleep(0.01)

    worker = threading.Thread(target=heartbeat, daemon=True)
    worker.start()
    try:
        t0 = time.monotonic()
        part = page_text(
            crafted_html.encode("utf-8"),
            start_char=0,
            max_chars=200,
            max_lines=20,
            content_type="text/html",
            suffix=".html",
        )
        html_elapsed = time.monotonic() - t0
    finally:
        stop_heartbeat.set()
        worker.join(timeout=1.0)

    assert html_elapsed < 1.0, f"HTML outline scan took {html_elapsed:.2f}s"
    if len(ticks) >= 2:
        max_gap = max(b - a for a, b in zip(ticks, ticks[1:]))
        assert max_gap < 0.5, f"heartbeat thread stalled for {max_gap:.2f}s"
    assert "outline" not in part
    assert part["outline_partial"] is True
    assert part["outline_scanned_chars"] < len(crafted_html)

    # (3) A long Markdown document exceeding MAX_OUTLINE_SCAN_CHARS reports partial coverage.
    long_md = "# Intro\n\n" + ("a" * (MAX_OUTLINE_SCAN_CHARS + 5_000)) + "\n# Tail\n"
    long_part = page_markdown(long_md, start_char=0, max_chars=200)
    assert long_part["outline"] == [{"level": 1, "title": "Intro", "start_char": 0}]
    assert long_part["outline_partial"] is True
    assert long_part["outline_scanned_chars"] == MAX_OUTLINE_SCAN_CHARS


# --- Sandboxed conversion and cache ----------------------------------------------------------------


def test_conversion_runs_inside_strict_sandbox_and_caches_by_content_and_binary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _require_strict_sandbox()

    secret_file = tmp_path / "secret.txt"
    secret_file.write_text("TOP_SECRET_VALUE", encoding="utf-8")
    outside_write = tmp_path / "escape.txt"
    cache_dir = tmp_path / "converted_documents"

    # Put a host secret in os.environ and operator extra paths in settings_env;
    # neither may reach the converter inside the sandbox.
    monkeypatch.setenv("OPENAI_API_KEY", "sk-never-leak-me")
    settings_env = {
        ENV_CODE_SANDBOX_MODE: "required",
        ENV_CODE_SANDBOX_EXTRA_READ_PATHS: json.dumps([str(tmp_path)]),
        ENV_CODE_SANDBOX_EXTRA_WRITE_PATHS: json.dumps([str(tmp_path)]),
    }

    fake_anydoc = _write_fake_anydoc(
        tmp_path / "fake_anydoc.py",
        f"""
import errno, os, socket, sys
args = sys.argv[1:]
in_path = args[0]
out_path = args[args.index("--output") + 1]

# 1. Must not see host secret env vars, and must receive allocator/thread bounds.
assert "OPENAI_API_KEY" not in os.environ, "secret env leaked"
assert os.environ.get("MALLOC_ARENA_MAX") == "1", f"expected MALLOC_ARENA_MAX=1, got {{os.environ.get('MALLOC_ARENA_MAX')!r}}"
assert os.environ.get("RAYON_NUM_THREADS") == "2", f"expected RAYON_NUM_THREADS=2, got {{os.environ.get('RAYON_NUM_THREADS')!r}}"

# 2. Must not read secret file outside input dir (even though settings_env listed tmp_path).
try:
    open({str(secret_file)!r}, "rb").read()
    raise AssertionError("escaped sandbox read")
except PermissionError:
    pass

# 3. Must not write outside out_dir.
try:
    open({str(outside_write)!r}, "w").write("nope")
    raise AssertionError("escaped sandbox write")
except PermissionError:
    pass

# 4. Must not open TCP or UDP sockets (seccomp socket filter).
for sock_type in (socket.SOCK_STREAM, socket.SOCK_DGRAM):
    try:
        s = socket.socket(socket.AF_INET, sock_type)
        s.close()
        raise AssertionError("socket was allowed")
    except OSError as exc:
        assert exc.errno == errno.EPERM, f"unexpected errno {{exc.errno}}"

# 5. Must read staged input and write output.md.
raw = open(in_path, "rb").read().decode("utf-8")
with open(out_path, "w", encoding="utf-8") as out:
    out.write("# Converted v1\\n\\n" + raw + "\\n")
""",
    )

    doc_bytes = b"Quarterly report body"
    spawned_pids: list[int] = []
    first = convert_document_to_markdown(
        doc_bytes,
        staging_extension=".docx",
        cache_dir=cache_dir,
        anydoc_binary=fake_anydoc,
        settings_env=settings_env,
        on_spawn=spawned_pids.append,
    )
    assert first.ok is True
    assert first.cached is False
    assert len(spawned_pids) == 1
    assert first.markdown == "# Converted v1\n\nQuarterly report body\n"
    assert first.content_sha256 == hashlib.sha256(doc_bytes).hexdigest()
    assert not outside_write.exists()

    # Cache file exists inside cache_dir/<sha256>/<version_hash>.md.
    cached_file = cache_dir / first.content_sha256 / f"{first.version_hash}.md"
    assert cached_file.is_file()
    assert stat.S_IMODE(cache_dir.stat().st_mode) == 0o700

    # Second call with identical bytes hits cache without spawning the converter again.
    second = convert_document_to_markdown(
        doc_bytes,
        staging_extension=".docx",
        cache_dir=cache_dir,
        anydoc_binary=fake_anydoc,
        settings_env=settings_env,
        on_spawn=spawned_pids.append,
    )
    assert second.ok is True
    assert second.cached is True
    assert len(spawned_pids) == 1
    assert second.markdown == first.markdown

    # Altered bytes compute their own SHA-256 and never collide with doc_bytes' cache.
    altered_bytes = b"Forged workspace copy"
    altered = convert_document_to_markdown(
        altered_bytes,
        staging_extension=".docx",
        cache_dir=cache_dir,
        anydoc_binary=fake_anydoc,
        settings_env=settings_env,
    )
    assert altered.ok is True
    assert altered.cached is False
    assert altered.content_sha256 != first.content_sha256
    assert "Forged workspace copy" in altered.markdown
    # Reading original bytes again still gets original text.
    original_again = convert_document_to_markdown(
        doc_bytes,
        staging_extension=".docx",
        cache_dir=cache_dir,
        anydoc_binary=fake_anydoc,
        settings_env=settings_env,
    )
    assert original_again.ok is True
    assert original_again.cached is True
    assert original_again.markdown == first.markdown

    # Updating the converter binary changes its SHA-256 cache key even without a version bump.
    old_hash = anydoc_binary_hash(fake_anydoc)
    _write_fake_anydoc(
        fake_anydoc,
        """
import sys
args = sys.argv[1:]
in_path = args[0]
out_path = args[args.index("--output") + 1]
raw = open(in_path, "rb").read().decode("utf-8")
with open(out_path, "w", encoding="utf-8") as out:
    out.write("# Converted v2 (patched)\\n\\n" + raw + "\\n")
""",
    )
    assert anydoc_binary_hash(fake_anydoc) != old_hash
    rebuilt = convert_document_to_markdown(
        doc_bytes,
        staging_extension=".docx",
        cache_dir=cache_dir,
        anydoc_binary=fake_anydoc,
        settings_env=settings_env,
    )
    assert rebuilt.ok is True
    assert rebuilt.cached is False
    assert rebuilt.version_hash != first.version_hash
    assert rebuilt.markdown == "# Converted v2 (patched)\n\nQuarterly report body\n"


def test_conversion_refuses_when_anydoc_or_sandbox_unavailable_never_runs_unconfined(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Missing anydoc binary.
    missing = convert_document_to_markdown(
        b"data",
        staging_extension=".docx",
        anydoc_binary=tmp_path / "does-not-exist",
    )
    assert missing.ok is False
    assert missing.reason == REASON_ANYDOC_UNAVAILABLE
    assert missing.next_step

    # Sandbox disabled: converter must NEVER execute.
    marker = tmp_path / "ran_unconfined.txt"
    fake_anydoc = _write_fake_anydoc(
        tmp_path / "fake_anydoc.py",
        f"open({str(marker)!r}, 'w').write('RAN')\n",
    )
    refused_off = convert_document_to_markdown(
        b"data",
        staging_extension=".docx",
        anydoc_binary=fake_anydoc,
        settings_env={ENV_CODE_SANDBOX_MODE: CODE_SANDBOX_OFF},
    )
    assert refused_off.ok is False
    assert refused_off.reason == REASON_SANDBOX_UNAVAILABLE
    assert refused_off.next_step
    assert not marker.exists()

    # Landlock ABI < 4 or missing seccomp also refuses without running unconfined.
    monkeypatch.setattr(
        "custom_tools.code_sandbox.landlock_abi",
        lambda: 3,
    )
    refused_abi = convert_document_to_markdown(
        b"data",
        staging_extension=".docx",
        anydoc_binary=fake_anydoc,
        settings_env={ENV_CODE_SANDBOX_MODE: "required"},
    )
    assert refused_abi.ok is False
    assert refused_abi.reason == REASON_SANDBOX_UNAVAILABLE
    assert not marker.exists()


def test_conversion_handles_timeout_cancel_output_limit_memory_limit_and_pdf_no_text(
    tmp_path: Path,
) -> None:
    from old_file_cleanup import CONVERSION_STAGING_PREFIX, converted_documents_staging_dir

    _require_strict_sandbox()
    cache_dir = tmp_path / "cache"
    staging_dir = converted_documents_staging_dir(cache_dir)
    settings_env = {ENV_CODE_SANDBOX_MODE: "required"}

    def _assert_no_staging_leftovers() -> None:
        if staging_dir.exists():
            assert list(staging_dir.glob(f"{CONVERSION_STAGING_PREFIX}*")) == []

    # 1. Timeout.
    slow_bin = _write_fake_anydoc(
        tmp_path / "slow_anydoc.py",
        "import time\ntime.sleep(10)\n",
    )
    timed_out = convert_document_to_markdown(
        b"slow",
        staging_extension=".docx",
        cache_dir=cache_dir,
        anydoc_binary=slow_bin,
        settings_env=settings_env,
        timeout_seconds=0.3,
    )
    assert timed_out.ok is False
    assert timed_out.reason == REASON_CONVERSION_TIMEOUT
    assert timed_out.next_step
    assert not list(cache_dir.rglob("*.md"))
    _assert_no_staging_leftovers()

    # 2. Cancellation (both before start and mid-flight).
    cancel = threading.Event()
    cancel.set()
    cancelled = convert_document_to_markdown(
        b"cancel",
        staging_extension=".docx",
        cache_dir=cache_dir,
        anydoc_binary=slow_bin,
        settings_env=settings_env,
        cancel_event=cancel,
    )
    assert cancelled.ok is False
    assert cancelled.reason == REASON_CONVERSION_CANCELLED
    _assert_no_staging_leftovers()

    cancel_live = threading.Event()
    cancel_thread = threading.Thread(target=lambda: (time.sleep(0.1), cancel_live.set()), daemon=True)
    cancel_thread.start()
    cancelled_live = convert_document_to_markdown(
        b"cancel-live",
        staging_extension=".docx",
        cache_dir=cache_dir,
        anydoc_binary=slow_bin,
        settings_env=settings_env,
        cancel_event=cancel_live,
    )
    cancel_thread.join(timeout=2.0)
    assert cancelled_live.ok is False
    assert cancelled_live.reason == REASON_CONVERSION_CANCELLED
    _assert_no_staging_leftovers()

    # 3. Output limit (RLIMIT_FSIZE / SIGXFSZ) — must not cache partial output.
    big_out_bin = _write_fake_anydoc(
        tmp_path / "big_out_anydoc.py",
        """
import sys
out_path = sys.argv[sys.argv.index("--output") + 1]
with open(out_path, "wb") as f:
    for _ in range(200):
        f.write(b"x" * 1024)
        f.flush()
""",
    )
    too_large = convert_document_to_markdown(
        b"big-out",
        staging_extension=".docx",
        cache_dir=cache_dir,
        anydoc_binary=big_out_bin,
        settings_env=settings_env,
        max_output_bytes=4096,
    )
    assert too_large.ok is False
    assert too_large.reason == REASON_OUTPUT_TOO_LARGE
    assert too_large.next_step
    assert not list(cache_dir.rglob("*.md"))

    # 3b. Exact output size boundary: max_output_bytes succeeds, max_output_bytes + 1 fails.
    exact_out_bin = _write_fake_anydoc(
        tmp_path / "exact_out_anydoc.py",
        """
import sys
in_path = sys.argv[1]
out_path = sys.argv[sys.argv.index("--output") + 1]
count = int(open(in_path, "rb").read().decode("utf-8"))
with open(out_path, "wb") as f:
    f.write(b"a" * count)
""",
    )
    exact_ok = convert_document_to_markdown(
        b"4096",
        staging_extension=".docx",
        cache_dir=cache_dir,
        anydoc_binary=exact_out_bin,
        settings_env=settings_env,
        max_output_bytes=4096,
    )
    assert exact_ok.ok is True
    assert len(exact_ok.markdown) == 4096
    _assert_no_staging_leftovers()

    one_over = convert_document_to_markdown(
        b"4097",
        staging_extension=".docx",
        cache_dir=cache_dir,
        anydoc_binary=exact_out_bin,
        settings_env=settings_env,
        max_output_bytes=4096,
    )
    assert one_over.ok is False
    assert one_over.reason == REASON_OUTPUT_TOO_LARGE
    assert not (cache_dir / one_over.content_sha256).exists()

    # 4. Memory limit (RLIMIT_AS) — stand-in allocates past limit -> document_too_complex.
    mem_hog_bin = _write_fake_anydoc(
        tmp_path / "mem_hog_anydoc.py",
        """
buf = bytearray(200 * 1024 * 1024)
print(len(buf))
""",
    )
    too_complex = convert_document_to_markdown(
        b"complex",
        staging_extension=".docx",
        cache_dir=cache_dir,
        anydoc_binary=mem_hog_bin,
        settings_env=settings_env,
        max_memory_bytes=128 * 1024 * 1024,
    )
    assert too_complex.ok is False
    assert too_complex.reason == REASON_DOCUMENT_TOO_COMPLEX
    assert too_complex.next_step
    assert not (cache_dir / too_complex.content_sha256).exists()

    # 5. Image-only PDF returns dedicated pdf_no_extractable_text reason without caching.
    no_text_pdf_bin = _write_fake_anydoc(
        tmp_path / "no_text_pdf.py",
        """
import sys
sys.stderr.write("anydoc: PDF has no extractable text (ImageOnly, 4 pages): OCR is required\\n")
sys.exit(1)
""",
    )
    no_text = convert_document_to_markdown(
        b"%PDF-1.4 scanned",
        staging_extension=".pdf",
        is_pdf=True,
        cache_dir=cache_dir,
        anydoc_binary=no_text_pdf_bin,
        settings_env=settings_env,
    )
    assert no_text.ok is False
    assert no_text.reason == REASON_PDF_NO_TEXT
    assert "OCR" in no_text.error
    assert no_text.next_step
    assert not (cache_dir / no_text.content_sha256).exists()

    # 6. Generic failure sanitizes sandbox temp paths from diagnostic detail.
    fail_bin = _write_fake_anydoc(
        tmp_path / "fail_anydoc.py",
        """
import sys
sys.stderr.write(f"anydoc: corrupted zip in {sys.argv[1]}\\n")
sys.exit(1)
""",
    )
    failed = convert_document_to_markdown(
        b"corrupt",
        staging_extension=".docx",
        cache_dir=cache_dir,
        anydoc_binary=fail_bin,
        settings_env=settings_env,
    )
    assert failed.ok is False
    assert failed.reason == REASON_CONVERSION_FAILED
    assert "ua-anydoc-" not in failed.detail
    assert "corrupted zip" in failed.detail
    inspection = failed.to_error_inspection()
    assert inspection["kind"] == "conversion_error"
    assert inspection["reason"] == REASON_CONVERSION_FAILED
    _assert_no_staging_leftovers()


def test_conversion_host_errors_and_non_scanned_pdf_empty_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """spawn_error and ENOSPC ask to try again; only image-only PDFs are called scanned."""

    from custom_tools.shell_execution import ProcessResult

    _require_strict_sandbox()
    cache_dir = tmp_path / "cache"
    settings_env = {ENV_CODE_SANDBOX_MODE: "required"}

    # (1) spawn_error handled before stderr markers (even with ENOMEM text in stderr).
    dummy_bin = _write_fake_anydoc(tmp_path / "dummy.py", "pass\n")
    monkeypatch.setattr(
        "custom_tools.document_conversion.run_process",
        lambda *_a, **_kw: ProcessResult(
            exit_code=1,
            stdout="",
            stderr="[Errno 12] Cannot allocate memory",
            termination_reason="spawn_error",
            duration_seconds=0.01,
        ),
    )
    spawn_failed = convert_document_to_markdown(
        b"doc-spawn-err",
        staging_extension=".docx",
        cache_dir=cache_dir,
        anydoc_binary=dummy_bin,
        settings_env=settings_env,
    )
    assert spawn_failed.ok is False
    assert spawn_failed.reason == REASON_CONVERSION_START_FAILED
    assert "try inspecting the file again shortly" in spawn_failed.next_step.lower()
    assert "too large or complex" not in spawn_failed.error.lower()

    # (2) os error 28 / ENOSPC maps to temp_storage_unavailable with try again shortly.
    monkeypatch.setattr(
        "custom_tools.document_conversion.run_process",
        lambda *_a, **_kw: ProcessResult(
            exit_code=1,
            stdout="",
            stderr="anydoc: No space left on device (os error 28)\n",
            termination_reason="exited",
            duration_seconds=0.02,
        ),
    )
    enospc = convert_document_to_markdown(
        b"doc-enospc",
        staging_extension=".docx",
        cache_dir=cache_dir,
        anydoc_binary=dummy_bin,
        settings_env=settings_env,
    )
    assert enospc.ok is False
    assert enospc.reason == REASON_TEMP_STORAGE_UNAVAILABLE
    assert "try inspecting the file again shortly" in enospc.next_step.lower()

    # TextBased PDF with 'no extractable text' must NOT be called scanned.
    monkeypatch.setattr(
        "custom_tools.document_conversion.run_process",
        lambda *_a, **_kw: ProcessResult(
            exit_code=1,
            stdout="",
            stderr="anydoc: unsupported input: PDF has no extractable text (TextBased, 2 pages): OCR is required\n",
            termination_reason="exited",
            duration_seconds=0.02,
        ),
    )
    text_empty = convert_document_to_markdown(
        b"%PDF-1.4 text-based-empty",
        staging_extension=".pdf",
        is_pdf=True,
        cache_dir=cache_dir,
        anydoc_binary=dummy_bin,
        settings_env=settings_env,
    )
    assert text_empty.ok is False
    assert text_empty.reason == REASON_CONVERSION_FAILED
    assert "scanned" not in text_empty.error.lower()
    assert "copy_to_workspace=true" in text_empty.next_step

    # ImageBased / Scanned PDFs are reported as pdf_no_extractable_text (scanned/image-only).
    for pdf_type in ("ImageBased", "Scanned"):
        monkeypatch.setattr(
            "custom_tools.document_conversion.run_process",
            lambda *_a, _t=pdf_type, **_kw: ProcessResult(
                exit_code=1,
                stdout="",
                stderr=f"anydoc: unsupported input: PDF has no extractable text ({_t}, 2 pages): OCR is required\n",
                termination_reason="exited",
                duration_seconds=0.02,
            ),
        )
        scanned = convert_document_to_markdown(
            f"%PDF-1.4 {pdf_type}".encode("ascii"),
            staging_extension=".pdf",
            is_pdf=True,
            cache_dir=cache_dir,
            anydoc_binary=dummy_bin,
            settings_env=settings_env,
        )
        assert scanned.ok is False
        assert scanned.reason == REASON_PDF_NO_TEXT
        assert "scanned" in scanned.error.lower()

    # Exit 0 with blank output on a PDF must NOT claim the PDF is scanned.
    monkeypatch.undo()
    blank_pdf_bin = _write_fake_anydoc(
        tmp_path / "blank_pdf.py",
        """
import sys
out_path = sys.argv[sys.argv.index("--output") + 1]
with open(out_path, "w", encoding="utf-8") as f:
    f.write("   \\n")
""",
    )
    blank_res = convert_document_to_markdown(
        b"%PDF-1.4 blank-output",
        staging_extension=".pdf",
        is_pdf=True,
        cache_dir=cache_dir,
        anydoc_binary=blank_pdf_bin,
        settings_env=settings_env,
    )
    assert blank_res.ok is False
    assert blank_res.reason == REASON_CONVERSION_FAILED
    assert "scanned" not in blank_res.error.lower()


def test_conversion_sandbox_policy_limits_and_default_semaphore_peak(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify default sandbox policy limits and peak concurrency enforced by the default semaphore."""

    from custom_tools import document_conversion

    _require_strict_sandbox()
    cache_dir = tmp_path / "cache"
    settings_env = {ENV_CODE_SANDBOX_MODE: "required"}

    captured_policies: list[dict[str, Any]] = []
    real_run_process = document_conversion.run_process

    def _spy_run_process(request: Any, **kwargs: Any) -> Any:
        # argv is (python, -I, -S, code_sandbox_exec.py, policy_json, anydoc, ...)
        captured_policies.append(json.loads(request.argv[4]))
        return real_run_process(request, **kwargs)

    monkeypatch.setattr(document_conversion, "run_process", _spy_run_process)

    ok_bin = _write_fake_anydoc(
        tmp_path / "policy_anydoc.py",
        """
import sys
out_path = sys.argv[sys.argv.index("--output") + 1]
with open(out_path, "w", encoding="utf-8") as f:
    f.write("# Policy verified\\n")
""",
    )
    res = convert_document_to_markdown(
        b"policy-check-bytes",
        staging_extension=".docx",
        cache_dir=cache_dir,
        anydoc_binary=ok_bin,
        settings_env=settings_env,
    )
    assert res.ok is True
    assert len(captured_policies) == 1
    policy = captured_policies[0]
    assert policy["network"] is False
    assert policy["block_sockets"] is True
    assert policy["max_file_bytes"] == MAX_CONVERTED_MARKDOWN_BYTES + 1
    assert policy["max_memory_bytes"] == MAX_CONVERSION_MEMORY_BYTES
    assert policy["max_cpu_seconds"] > DEFAULT_CONVERSION_TIMEOUT_SECONDS
    assert policy["parent_pid"] == os.getpid()
    assert len(policy["write"]) == 1 and policy["write"][0].endswith("/out")
    assert any(p.endswith("/in") for p in policy["read"])
    assert str(cache_dir.resolve()) not in policy["read"]
    assert str(cache_dir.resolve()) not in policy["write"]

    # Peak concurrent executions using the default module-level _CONVERSION_SEMAPHORE.
    monkeypatch.setattr(document_conversion, "run_process", real_run_process)
    slow_ok_bin = _write_fake_anydoc(
        tmp_path / "peak_anydoc.py",
        """
import sys, time
time.sleep(0.2)
out_path = sys.argv[sys.argv.index("--output") + 1]
with open(out_path, "w", encoding="utf-8") as f:
    f.write("# Concurrent\\n")
""",
    )
    state_lock = threading.Lock()
    active = 0
    peak = 0
    barrier = threading.Barrier(5)

    def _counting_run_process(request: Any, **kwargs: Any) -> Any:
        nonlocal active, peak
        with state_lock:
            active += 1
            peak = max(peak, active)
        try:
            return real_run_process(request, **kwargs)
        finally:
            with state_lock:
                active -= 1

    monkeypatch.setattr(document_conversion, "run_process", _counting_run_process)
    outcomes: list[Any] = []

    def _worker(idx: int) -> None:
        barrier.wait(timeout=5.0)
        outcomes.append(
            convert_document_to_markdown(
                f"concurrent-doc-{idx}".encode("utf-8"),
                staging_extension=".docx",
                cache_dir=cache_dir,
                anydoc_binary=slow_ok_bin,
                settings_env=settings_env,
                timeout_seconds=10.0,
            )
        )

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=15.0)

    assert len(outcomes) == 5 and all(o.ok for o in outcomes)
    assert peak == MAX_CONCURRENT_CONVERSIONS


def test_conversion_evicts_cache_when_source_deleted_mid_conversion_and_rejects_symlink_output(
    tmp_path: Path,
) -> None:
    _require_strict_sandbox()
    cache_dir = tmp_path / "cache"
    settings_env = {ENV_CODE_SANDBOX_MODE: "required"}

    ok_bin = _write_fake_anydoc(
        tmp_path / "ok_anydoc.py",
        """
import sys
out_path = sys.argv[sys.argv.index("--output") + 1]
with open(out_path, "w", encoding="utf-8") as f:
    f.write("# Secret doc\\n\\nSensitive content.\\n")
""",
    )

    # Simulate upload deletion finishing before conversion writes cache.
    res = convert_document_to_markdown(
        b"ephemeral-upload",
        staging_extension=".docx",
        cache_dir=cache_dir,
        anydoc_binary=ok_bin,
        settings_env=settings_env,
        verify_source_live=lambda: False,
    )
    assert res.ok is False
    assert res.reason == REASON_SOURCE_DELETED
    assert not (cache_dir / res.content_sha256).exists()

    # Expired cache entry is not served past max_cache_age_seconds.
    fresh = convert_document_to_markdown(
        b"age-test",
        staging_extension=".docx",
        cache_dir=cache_dir,
        anydoc_binary=ok_bin,
        settings_env=settings_env,
    )
    assert fresh.ok is True
    assert fresh.cached is False
    cached_file = cache_dir / fresh.content_sha256 / f"{fresh.version_hash}.md"
    old_mtime = time.time() - 600
    os.utime(cached_file, (old_mtime, old_mtime))

    expired_reconvert = convert_document_to_markdown(
        b"age-test",
        staging_extension=".docx",
        cache_dir=cache_dir,
        anydoc_binary=ok_bin,
        settings_env=settings_env,
        max_cache_age_seconds=60.0,
    )
    assert expired_reconvert.ok is True
    assert expired_reconvert.cached is False

    # Hostile converter planting a symlink at output.md is refused safely.
    symlink_bin = _write_fake_anydoc(
        tmp_path / "symlink_anydoc.py",
        """
import os, sys
out_path = sys.argv[sys.argv.index("--output") + 1]
os.symlink("/etc/hostname", out_path)
""",
    )
    sym_res = convert_document_to_markdown(
        b"symlink-attack",
        staging_extension=".docx",
        cache_dir=cache_dir,
        anydoc_binary=symlink_bin,
        settings_env=settings_env,
    )
    assert sym_res.ok is False
    assert sym_res.reason == REASON_CONVERSION_FAILED
    assert not (cache_dir / sym_res.content_sha256).exists()


def test_conversion_semaphore_bounds_concurrency_and_honors_cancel(tmp_path: Path) -> None:
    _require_strict_sandbox()
    settings_env = {ENV_CODE_SANDBOX_MODE: "required"}
    ok_bin = _write_fake_anydoc(
        tmp_path / "ok_anydoc.py",
        """
import sys
out_path = sys.argv[sys.argv.index("--output") + 1]
with open(out_path, "w", encoding="utf-8") as f:
    f.write("# OK\\n")
""",
    )

    sem = threading.BoundedSemaphore(1)
    assert sem.acquire(blocking=False)
    cancel = threading.Event()
    results: list[Any] = []

    def worker() -> None:
        results.append(
            convert_document_to_markdown(
                b"queued-doc",
                staging_extension=".docx",
                anydoc_binary=ok_bin,
                settings_env=settings_env,
                cancel_event=cancel,
                semaphore=sem,
                timeout_seconds=5.0,
            )
        )

    thread = threading.Thread(target=worker)
    thread.start()
    time.sleep(0.1)
    assert thread.is_alive()
    cancel.set()
    thread.join(timeout=2.0)
    sem.release()

    assert len(results) == 1
    assert results[0].ok is False
    assert results[0].reason == REASON_CONVERSION_CANCELLED


def test_conversion_failure_classification_covers_anydoc_limits_sandbox_exit_temp_error_liveness_error_and_misnamed_pdf(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every conversion failure mode returns the right reason and next step without raising."""

    _require_strict_sandbox()
    cache_dir = tmp_path / "cache"
    settings_env = {ENV_CODE_SANDBOX_MODE: "required"}

    # (1) anydoc's own safety limits (max_xml_nodes / max_xml_depth) -> document_too_complex.
    for limit_name in ("max_xml_nodes", "max_xml_depth"):
        limit_bin = _write_fake_anydoc(
            tmp_path / f"limit_{limit_name}.py",
            f"""
import sys
sys.stderr.write("anydoc: resource limit exceeded ({limit_name}): exceeded configured limit\\n")
sys.exit(1)
""",
        )
        res = convert_document_to_markdown(
            f"limit-{limit_name}".encode(),
            staging_extension=".docx",
            cache_dir=cache_dir,
            anydoc_binary=limit_bin,
            settings_env=settings_env,
        )
        assert res.ok is False
        assert res.reason == REASON_DOCUMENT_TOO_COMPLEX
        assert "damaged" not in res.next_step.lower()
        assert res.next_step

    # (2) Sandbox launcher exit 126 with 'code sandbox: ' stderr -> sandbox_unavailable.
    launcher_fail_bin = _write_fake_anydoc(
        tmp_path / "launcher_fail.py",
        """
import sys
sys.stderr.write("code sandbox: could not apply the Landlock ruleset (errno 13)\\n")
sys.exit(126)
""",
    )
    launcher_res = convert_document_to_markdown(
        b"launcher-126",
        staging_extension=".docx",
        cache_dir=cache_dir,
        anydoc_binary=launcher_fail_bin,
        settings_env=settings_env,
    )
    assert launcher_res.ok is False
    assert launcher_res.reason == REASON_SANDBOX_UNAVAILABLE
    assert "damaged" not in launcher_res.next_step.lower()
    assert launcher_res.next_step

    # (3) Unwritable temporary folder returns structured temp_storage_unavailable without raising.
    ok_bin = _write_fake_anydoc(
        tmp_path / "ok_anydoc.py",
        """
import sys
out_path = sys.argv[sys.argv.index("--output") + 1]
with open(out_path, "w", encoding="utf-8") as f:
    f.write("# OK\\n")
""",
    )
    ro_tmp = tmp_path / "ro_tmp"
    ro_tmp.mkdir(mode=0o500)
    try:
        monkeypatch.setattr("custom_tools.document_conversion.tempfile.gettempdir", lambda: str(ro_tmp))
        temp_res = convert_document_to_markdown(
            b"unwritable-temp",
            staging_extension=".docx",
            cache_dir=cache_dir,
            anydoc_binary=ok_bin,
            settings_env=settings_env,
        )
    finally:
        ro_tmp.chmod(0o700)
    assert temp_res.ok is False
    assert temp_res.reason == REASON_TEMP_STORAGE_UNAVAILABLE
    assert "damaged" not in temp_res.next_step.lower()
    assert temp_res.next_step
    monkeypatch.undo()

    # (4) Raising verify_source_live still evicts cache, but returns source_check_failed (not source_deleted).
    def _boom() -> bool:
        raise TimeoutError("NATS request timed out")

    live_err = convert_document_to_markdown(
        b"liveness-timeout",
        staging_extension=".docx",
        cache_dir=cache_dir,
        anydoc_binary=ok_bin,
        settings_env=settings_env,
        verify_source_live=_boom,
    )
    assert live_err.ok is False
    assert live_err.reason == REASON_SOURCE_CHECK_FAILED
    assert "deleted" not in live_err.error.lower()
    assert "again" in live_err.next_step.lower()
    assert not (cache_dir / live_err.content_sha256).exists()

    # (5) Content-detected image-only PDF named .doc (is_pdf=False) still gets pdf_no_extractable_text.
    misnamed_pdf_bin = _write_fake_anydoc(
        tmp_path / "misnamed_pdf.py",
        """
import sys
sys.stderr.write("anydoc: unsupported input: PDF has no extractable text (ImageOnly, 3 pages): OCR is required\\n")
sys.exit(1)
""",
    )
    misnamed_res = convert_document_to_markdown(
        b"%PDF-1.4 image-only named doc",
        staging_extension=".doc",
        is_pdf=False,
        cache_dir=cache_dir,
        anydoc_binary=misnamed_pdf_bin,
        settings_env=settings_env,
    )
    assert misnamed_res.ok is False
    assert misnamed_res.reason == REASON_PDF_NO_TEXT
    assert "OCR" in misnamed_res.error


def test_conversion_slot_wait_does_not_steal_conversion_timeout_and_reports_busy(
    tmp_path: Path,
) -> None:
    """Waiting for a slot uses its own timer; the document gets its full timeout once started."""

    _require_strict_sandbox()
    settings_env = {ENV_CODE_SANDBOX_MODE: "required"}
    medium_bin = _write_fake_anydoc(
        tmp_path / "medium_anydoc.py",
        """
import sys, time
time.sleep(0.45)
out_path = sys.argv[sys.argv.index("--output") + 1]
with open(out_path, "w", encoding="utf-8") as f:
    f.write("# Converted after wait\\n")
""",
    )

    sem = threading.BoundedSemaphore(1)
    assert sem.acquire(blocking=False)

    def _release_late() -> None:
        time.sleep(0.5)
        sem.release()

    releaser = threading.Thread(target=_release_late, daemon=True)
    releaser.start()
    # Wait is 0.5s + conversion is 0.45s = 0.95s > timeout_seconds (0.8s).
    # Must succeed because the 0.8s conversion limit starts only after acquiring the slot.
    res = convert_document_to_markdown(
        b"queued-then-converted",
        staging_extension=".docx",
        anydoc_binary=medium_bin,
        settings_env=settings_env,
        timeout_seconds=0.8,
        slot_wait_timeout_seconds=2.0,
        semaphore=sem,
    )
    releaser.join(timeout=2.0)
    assert res.ok is True, res
    assert "Converted after wait" in res.markdown

    # When the slot never frees within slot_wait_timeout_seconds, report conversion_busy.
    assert sem.acquire(blocking=False)
    try:
        busy = convert_document_to_markdown(
            b"never-gets-slot",
            staging_extension=".docx",
            anydoc_binary=medium_bin,
            settings_env=settings_env,
            timeout_seconds=5.0,
            slot_wait_timeout_seconds=0.15,
            semaphore=sem,
        )
    finally:
        sem.release()
    assert busy.ok is False
    assert busy.reason == REASON_CONVERSION_BUSY
    assert "again shortly" in busy.next_step.lower()


# --- End-to-end inspect_user_attachment integration ------------------------------------------------


def _make_tool_test_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    attachments: list[Any],
    blob_payloads: dict[str, bytes],
    *,
    person: str = "alice",
    task_id: str = "task_doc_1",
    parent_task_id: str | None = None,
) -> tuple[Any, Any]:
    from types import SimpleNamespace
    from custom_agents.agent_runtime_state import AgentStoreRegistry, AgentTurnExecutionState
    from custom_agents.task_operation_runtime import TaskOperationRuntime
    from custom_messages.contracts.task_v1 import Task
    from custom_messages.enums import MessageMetaType
    from custom_transport.protocol1.blob_errors import BlobDeleted
    from storage.config import resolve_storage_settings
    from tests.broker_access_support import signed_task_token
    from tests.change_approval_support import use_signed_contexts
    from tests.task_work_support import set_agent_ref
    from ua_kernel.instance_layout import InstanceLayout

    use_signed_contexts(monkeypatch)
    layout = InstanceLayout.at(tmp_path / "instance")
    layout.ensure_directories()

    class _LiveMemoryBlobStore:
        def __init__(self, initial: dict[str, bytes]) -> None:
            self.payloads = dict(initial)

        async def get(self, ref: dict[str, Any], *, max_bytes: int | None = None) -> bytes:
            del max_bytes
            sha = str(ref["sha256"])
            if sha not in self.payloads:
                raise BlobDeleted(f"Blob {sha} was deleted.")
            return self.payloads[sha]

        async def exists(self, ref: dict[str, Any]) -> bool:
            sha = str(ref["sha256"])
            data = self.payloads.get(sha)
            return data is not None and len(data) == int(ref["size"])

    blob_store = _LiveMemoryBlobStore(blob_payloads)
    team = "team_doc_reading"
    task = Task(
        task_id=task_id,
        parent_task_id=parent_task_id,
        task_type=MessageMetaType.REQUEST,
        problem_statement="Read attachments.",
        attachments=attachments,
    )
    signed = signed_task_token(person, team_id=team, roles=("member",), root_task_id=task_id)
    meta = SimpleNamespace(gateway_context=SimpleNamespace(canonical_user_id=person, task_context=signed))
    task_manager = SimpleNamespace(
        operations_runtime=TaskOperationRuntime(),
        current_task_id=task_id,
        get_task_info=lambda tid: SimpleNamespace(task=task, meta=meta) if tid == task_id else None,
        storage_settings=resolve_storage_settings(
            {"backend": "sqlite", "sqlite": {"path": str(layout.root / "manager.db")}}
        ),
        runtime_operations_coordinator=SimpleNamespace(resolve_root_task_id=lambda tid: tid),
    )
    set_agent_ref(
        SimpleNamespace(
            team_id=team,
            authorization_config={"enabled": False},
            task_manager=task_manager,
            instance_root=str(layout.root),
            workspace_dir=str(layout.workspaces_dir),
            stores=AgentStoreRegistry(),
            blob_store=blob_store,
            turn_execution=AgentTurnExecutionState(),
            test_task_id=task_id,
        )
    )
    return layout, blob_store


def _blob_attachment(att_id: str, filename: str, data: bytes, content_type: str) -> tuple[Any, str]:
    from custom_messages.contracts.attachments_v1 import UserTaskAttachment

    att = UserTaskAttachment(
        attachment_id=att_id,
        filename=filename,
        content_type=content_type,
        kind="document",
        size_bytes=len(data),
        sha256=hashlib.sha256(data).hexdigest(),
        storage_refs=[],
    ).to_blob_attachment()
    ref = att.blob_ref()
    assert ref is not None
    return att, str(ref["sha256"])


def test_inspect_user_attachment_pages_text_pdf_office_handles_eviction_and_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """End-to-end tool checks for paging, sandboxed conversion, cache isolation, eviction, and stop."""

    from types import SimpleNamespace
    from custom_tools.runtime_context import _agent_ctx
    from custom_tools.tool_stop import ToolStop
    from custom_tools.user_attachment_tools import inspect_user_attachment
    from ua_kernel.ports.tool_stop import TOOL_STOP_STATE_KEY

    _require_strict_sandbox()
    monkeypatch.setenv(ENV_CODE_SANDBOX_MODE, "required")

    # Stand-in anydoc binary that converts staged bytes into Markdown with headings.
    fake_anydoc = _write_fake_anydoc(
        tmp_path / "anydoc",
        """
import os, sys
in_path = sys.argv[1]
out_path = sys.argv[sys.argv.index("--output") + 1]
raw = open(in_path, "rb").read()
ext = os.path.splitext(in_path)[1].lower()
if raw.startswith(b"SLEEP:"):
    import time
    time.sleep(10)
if raw.startswith(b"WAITFILE:"):
    import time
    # Signal start via output.md? No, just sleep briefly so the test thread can delete the blob.
    time.sleep(0.35)
text = raw.decode("utf-8", errors="replace")
with open(out_path, "w", encoding="utf-8") as f:
    f.write(f"# Converted {ext}\\n\\n" + text + "\\n\\n## Details\\n\\nEnd of document.\\n")
""",
    )
    monkeypatch.setattr("custom_tools.document_conversion.resolve_anydoc_binary", lambda _p=None: str(fake_anydoc))

    long_txt = "# Alpha\n\n" + ("Line of plain text content.\n" * 60) + "## Beta\n\nFinal line.\n"
    docx_bytes = ("Quarterly numbers " * 80).encode("utf-8")
    pdf_bytes = ("PDF chapter text " * 80).encode("utf-8")
    readme_doc_bytes = b"Plain text README named .doc\nSecond line.\n"
    real_ole_doc_bytes = OLE_COMPOUND_SIGNATURE + b"OLE binary content"
    race_docx_bytes = b"WAITFILE:ephemeral upload deleted mid conversion"
    slow_docx_bytes = b"SLEEP:cancelled conversion"

    specs = [
        ("att_txt", "notes.md", long_txt.encode("utf-8"), "text/markdown"),
        ("att_docx", "report.docx", docx_bytes, "application/vnd.openxmlformats-officedocument.wordprocessingml.document"),
        ("att_pdf", "manual.pdf", pdf_bytes, "application/pdf"),
        ("att_readme_doc", "README.doc", readme_doc_bytes, "text/plain"),
        ("att_ole_doc", "legacy.doc", real_ole_doc_bytes, "text/plain"),
        ("att_race", "race.docx", race_docx_bytes, "application/vnd.openxmlformats-officedocument.wordprocessingml.document"),
        ("att_slow", "slow.docx", slow_docx_bytes, "application/vnd.openxmlformats-officedocument.wordprocessingml.document"),
    ]
    attachments = []
    payloads: dict[str, bytes] = {}
    b64_by_id: dict[str, str] = {}
    for att_id, fname, raw, ct in specs:
        att, b64_sha = _blob_attachment(att_id, fname, raw, ct)
        attachments.append(att)
        payloads[b64_sha] = raw
        b64_by_id[att_id] = b64_sha

    layout, blob_store = _make_tool_test_env(tmp_path, monkeypatch, attachments, payloads)
    try:
        # 1. Invalid start_char returns a plain error.
        bad_start = inspect_user_attachment._tool_func(attachment_id="att_txt", start_char=-5)
        assert bad_start["status"] == "error"
        assert "start_char" in json.loads(bad_start["content"][0]["text"])["error"]
        bad_bool = inspect_user_attachment._tool_func(attachment_id="att_txt", start_char=True)  # type: ignore[arg-type]
        assert bad_bool["status"] == "error"

        # 2. Page through long text file in consecutive parts -> exact reconstruction + outline + past_end.
        reconstructed_txt: list[str] = []
        cursor = 0
        first_txt_insp: dict[str, Any] = {}
        while True:
            res = inspect_user_attachment._tool_func(
                attachment_id="att_txt", start_char=cursor, max_chars=400, max_lines=15
            )
            assert res["status"] == "success"
            insp = json.loads(res["content"][0]["text"])["inspection"]
            assert insp["kind"] == "text_excerpt"
            if cursor == 0:
                first_txt_insp = insp
            reconstructed_txt.append(reassemble_text_part(insp))
            if not insp["truncated"]:
                assert insp["next_start_char"] is None
                break
            cursor = insp["next_start_char"]
        assert "".join(reconstructed_txt) == long_txt
        assert [e["title"] for e in first_txt_insp["outline"]] == ["Alpha", "Beta"]
        past = json.loads(
            inspect_user_attachment._tool_func(attachment_id="att_txt", start_char=len(long_txt) + 10)["content"][0]["text"]
        )["inspection"]
        assert past["past_end"] is True
        assert past["returned_chars"] == 0

        # 3. Office (.docx) converts in sandbox, caches on first read, reuses cache on page 2+.
        # 'cached' is omitted from the tool result and logged instead.
        docx_parts: list[str] = []
        cursor = 0
        with caplog.at_level("INFO", logger="custom_tools.user_attachment_tools"):
            while True:
                res = inspect_user_attachment._tool_func(
                    attachment_id="att_docx", start_char=cursor, max_chars=500
                )
                assert res["status"] == "success"
                insp = json.loads(res["content"][0]["text"])["inspection"]
                assert insp["kind"] == "converted_markdown"
                assert insp["format"] == "docx"
                assert "cached" not in insp
                docx_parts.append(insp["text"])
                if not insp["truncated"]:
                    break
                cursor = insp["next_start_char"]
        conv_logs = [
            rec.getMessage()
            for rec in caplog.records
            if "event=document_conversion_completed" in rec.getMessage()
        ]
        assert len(conv_logs) == len(docx_parts) and len(conv_logs) > 1
        assert "cached=False" in conv_logs[0]
        assert all("cached=True" in msg for msg in conv_logs[1:])
        assert "".join(docx_parts).startswith("# Converted .docx\n\nQuarterly numbers")

        # 4. PDF pages through sandboxed anydoc conversion with PDF_CONVERSION_NOTE.
        pdf_res = json.loads(
            inspect_user_attachment._tool_func(attachment_id="att_pdf", start_char=0, max_chars=400)["content"][0]["text"]
        )["inspection"]
        assert pdf_res["kind"] == "converted_markdown"
        assert pdf_res["format"] == "pdf"
        assert pdf_res["note"] == PDF_CONVERSION_NOTE
        assert pdf_res["truncated"] is True
        assert pdf_res["next_start_char"] == 400

        # 5. text/plain README.doc stays text_excerpt; text/plain OLE legacy.doc converts.
        readme_insp = json.loads(
            inspect_user_attachment._tool_func(attachment_id="att_readme_doc")["content"][0]["text"]
        )["inspection"]
        assert readme_insp["kind"] == "text_excerpt"
        assert reassemble_text_part(readme_insp) == readme_doc_bytes.decode("utf-8")

        ole_insp = json.loads(
            inspect_user_attachment._tool_func(attachment_id="att_ole_doc")["content"][0]["text"]
        )["inspection"]
        assert ole_insp["kind"] == "converted_markdown"
        assert ole_insp["format"] == "doc"

        # 6. copy_to_workspace + agent tampering with workspace copy never poisons original upload cache.
        copied_payload = json.loads(
            inspect_user_attachment._tool_func(attachment_id="att_docx", copy_to_workspace=True)["content"][0]["text"]
        )
        ws_copy = Path(copied_payload["workspace_path"])
        ws_copy.write_bytes(b"TAMPERED BY AGENT CODE")
        tampered_insp = json.loads(
            inspect_user_attachment._tool_func(path=str(ws_copy))["content"][0]["text"]
        )["inspection"]
        assert "TAMPERED BY AGENT CODE" in tampered_insp["text"]
        # Re-reading original upload by attachment_id still returns the genuine content!
        genuine_insp = json.loads(
            inspect_user_attachment._tool_func(attachment_id="att_docx")["content"][0]["text"]
        )["inspection"]
        assert "Quarterly numbers" in genuine_insp["text"]
        assert "TAMPERED" not in genuine_insp["text"]

        # 7. Deletion mid-conversion returns upload_unavailable and evicts cache.
        race_hex = hashlib.sha256(race_docx_bytes).hexdigest()

        def _delete_mid_flight() -> None:
            time.sleep(0.1)
            blob_store.payloads.pop(b64_by_id["att_race"], None)

        deleter = threading.Thread(target=_delete_mid_flight, daemon=True)
        deleter.start()
        race_res = inspect_user_attachment._tool_func(attachment_id="att_race")
        deleter.join(timeout=2.0)
        assert race_res["status"] == "error"
        assert json.loads(race_res["content"][0]["text"])["result"] == "upload_unavailable"
        assert not (layout.converted_documents_dir / race_hex).exists()

        # 8. Reading an already-deleted upload also evicts any pre-existing converted cache.
        docx_hex = hashlib.sha256(docx_bytes).hexdigest()
        assert (layout.converted_documents_dir / docx_hex).is_dir()
        blob_store.payloads.pop(b64_by_id["att_docx"], None)
        gone_res = inspect_user_attachment._tool_func(attachment_id="att_docx")
        assert gone_res["status"] == "error"
        assert json.loads(gone_res["content"][0]["text"])["result"] == "upload_unavailable"
        assert not (layout.converted_documents_dir / docx_hex).exists()

        # 9. ToolStop cancellation stops a slow conversion promptly.
        tool_stop = ToolStop(agent_id="agent_1", task_id="task_doc_1")
        ctx = SimpleNamespace(
            invocation_state={TOOL_STOP_STATE_KEY: tool_stop},
            tool_use={"toolUseId": "tu_cancel_1"},
        )

        def _cancel_soon() -> None:
            time.sleep(0.15)
            tool_stop.request("user_stopped")

        canceller = threading.Thread(target=_cancel_soon, daemon=True)
        canceller.start()
        t0 = time.monotonic()
        cancel_res = inspect_user_attachment._tool_func(attachment_id="att_slow", tool_context=ctx)
        elapsed = time.monotonic() - t0
        canceller.join(timeout=2.0)
        assert elapsed < 3.0
        cancel_insp = json.loads(cancel_res["content"][0]["text"])["inspection"]
        assert cancel_insp["kind"] == "conversion_error"
        assert cancel_insp["reason"] == REASON_CONVERSION_CANCELLED

        # 10. Another task without att_pdf in scope cannot read its cached conversion.
        _make_tool_test_env(
            tmp_path,
            monkeypatch,
            attachments=[],
            blob_payloads=blob_store.payloads,
            person="bob",
            task_id="task_bob_other",
        )
        denied = inspect_user_attachment._tool_func(attachment_id="att_pdf")
        assert denied["status"] == "error"
        assert json.loads(denied["content"][0]["text"])["result"] == "unknown_attachment_id"
    finally:
        _agent_ctx.set(None)


# --- Real anydoc end-to-end tests ------------------------------------------------------------------

UA_ANYDOC_BINARY_ENV = "UA_ANYDOC_BINARY"
_REPO_ROOT = Path(__file__).resolve().parents[1]


def _is_executable_file(path: Path) -> bool:
    return path.is_file() and os.access(path, os.X_OK)


def _resolve_real_anydoc_for_test(
    *,
    repo_root: Path | None = None,
    env: Mapping[str, str] | None = None,
) -> tuple[str, bool]:
    """Return ``(binary_path, needs_resolve_override)`` for the real anydoc executable.

    Resolution order mirrors ``tests/cedar_test_support.py``:
    1. Explicit ``UA_ANYDOC_BINARY`` override (fails immediately if missing or non-executable).
    2. ``CARGO_TARGET_DIR`` (``debug`` then ``release``).
    3. This checkout's ``target/debug`` then ``target/release``.
    4. ``PATH`` (``needs_resolve_override=False`` so production PATH lookup is exercised).

    Skips with a clear reason only when none of those locations provide ``anydoc``.
    """

    import shutil

    root = (repo_root or _REPO_ROOT).resolve()
    source_env = os.environ if env is None else env

    raw = str(source_env.get(UA_ANYDOC_BINARY_ENV) or "").strip()
    if raw:
        candidate = Path(raw).expanduser()
        if not _is_executable_file(candidate):
            pytest.fail(
                f"{UA_ANYDOC_BINARY_ENV} points to a missing or non-executable binary: {candidate}"
            )
        return str(candidate.resolve()), True

    raw_cargo_target = str(source_env.get("CARGO_TARGET_DIR") or "").strip()
    if raw_cargo_target:
        target_dir = Path(raw_cargo_target).expanduser()
        if not target_dir.is_absolute():
            target_dir = root / target_dir
        for profile in ("debug", "release"):
            candidate = target_dir / profile / "anydoc"
            if _is_executable_file(candidate):
                return str(candidate.resolve()), True

    for profile in ("debug", "release"):
        candidate = root / "target" / profile / "anydoc"
        if _is_executable_file(candidate):
            return str(candidate.resolve()), True

    if env is None:
        found = shutil.which("anydoc")
    else:
        path_env = str(source_env.get("PATH") or "")
        found = shutil.which("anydoc", path=path_env) if path_env else None
    if found:
        return os.path.realpath(found), False

    pytest.skip(
        f"Real anydoc binary not found via {UA_ANYDOC_BINARY_ENV}, CARGO_TARGET_DIR, "
        f"checkout target/, or PATH"
    )


def _escape_pdf_literal(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _build_minimal_pdf(pages: list[list[str]]) -> bytes:
    """Build a valid multi-page PDF 1.4 with Type1 Helvetica text (no third-party libraries)."""

    # Object 1: Catalog, Object 2: Pages, Object 3: Font Helvetica
    # For page i (0-based): page obj = 4 + 2*i, content obj = 5 + 2*i.
    objects: list[bytes] = []
    kids = " ".join(f"{4 + 2 * i} 0 R" for i in range(len(pages)))
    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    objects.append(f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>".encode("ascii"))
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    for i, lines in enumerate(pages):
        page_obj_id = 4 + 2 * i
        content_obj_id = page_obj_id + 1
        stream_ops = ["BT", "/F1 11 Tf", "72 740 Td", "14 TL"]
        for idx, line in enumerate(lines):
            escaped = _escape_pdf_literal(line)
            if idx == 0:
                stream_ops.append(f"({escaped}) Tj")
            else:
                stream_ops.append(f"T* ({escaped}) Tj")
        stream_ops.append("ET")
        stream_bytes = ("\n".join(stream_ops) + "\n").encode("latin-1")
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_obj_id} 0 R >>".encode("ascii")
        )
        objects.append(
            f"<< /Length {len(stream_bytes)} >>\nstream\n".encode("ascii")
            + stream_bytes
            + b"endstream"
        )

    out = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = [0]
    for obj_num, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out.extend(f"{obj_num} 0 obj\n".encode("ascii"))
        out.extend(body)
        out.extend(b"\nendobj\n")
    xref_start = len(out)
    out.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    out.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        out.extend(f"{offset:010d} 00000 n \n".encode("ascii"))
    out.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref_start}\n%%EOF\n".encode("ascii")
    )
    return bytes(out)


def _build_image_only_pdf() -> bytes:
    """Build a valid 1-page PDF containing only a drawn vector rectangle and zero text."""

    stream_bytes = b"q 100 0 0 100 72 620 cm 0 0 1 1 re f Q\n"
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R >>",
        f"<< /Length {len(stream_bytes)} >>\nstream\n".encode("ascii") + stream_bytes + b"endstream",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = [0]
    for obj_num, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out.extend(f"{obj_num} 0 obj\n".encode("ascii"))
        out.extend(body)
        out.extend(b"\nendobj\n")
    xref_start = len(out)
    out.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    out.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        out.extend(f"{offset:010d} 00000 n \n".encode("ascii"))
    out.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref_start}\n%%EOF\n".encode("ascii")
    )
    return bytes(out)


def _build_minimal_docx(heading: str, body: str) -> bytes:
    """Build a minimal valid OOXML .docx archive using only the standard library."""

    import io
    import zipfile
    from xml.sax.saxutils import escape

    content_types = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/word/document.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
        "</Types>"
    )
    rels = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
        'Target="word/document.xml"/>'
        "</Relationships>"
    )
    document_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        "<w:body>"
        '<w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr>'
        f"<w:r><w:t>{escape(heading)}</w:t></w:r></w:p>"
        f"<w:p><w:r><w:t>{escape(body)}</w:t></w:r></w:p>"
        "</w:body></w:document>"
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("_rels/.rels", rels)
        zf.writestr("word/document.xml", document_xml)
    return buf.getvalue()


def _touch_executable(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    path.chmod(0o755)
    return path


def test_resolve_real_anydoc_discovery_order_and_missing_override(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    missing = tmp_path / "does-not-exist-anydoc"

    # 1. Explicit UA_ANYDOC_BINARY fails immediately if missing or non-executable.
    with pytest.raises(pytest.fail.Exception, match=UA_ANYDOC_BINARY_ENV):
        _resolve_real_anydoc_for_test(repo_root=repo_root, env={UA_ANYDOC_BINARY_ENV: str(missing)})

    non_exec = tmp_path / "non-exec-anydoc"
    non_exec.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    non_exec.chmod(0o644)
    with pytest.raises(pytest.fail.Exception, match=UA_ANYDOC_BINARY_ENV):
        _resolve_real_anydoc_for_test(repo_root=repo_root, env={UA_ANYDOC_BINARY_ENV: str(non_exec)})

    # 2. Skips cleanly when none of UA_ANYDOC_BINARY, CARGO_TARGET_DIR, target/, or PATH has anydoc.
    with pytest.raises(pytest.skip.Exception, match="CARGO_TARGET_DIR"):
        _resolve_real_anydoc_for_test(repo_root=repo_root, env={})

    # 3. PATH fallback exercises production lookup (needs_override=False).
    path_bin_dir = tmp_path / "path_bin"
    path_anydoc = _touch_executable(path_bin_dir / "anydoc")
    assert _resolve_real_anydoc_for_test(
        repo_root=repo_root,
        env={"PATH": str(path_bin_dir)},
    ) == (str(path_anydoc.resolve()), False)

    # 4. Checkout target/release then target/debug take precedence over PATH.
    target_release = _touch_executable(repo_root / "target" / "release" / "anydoc")
    assert _resolve_real_anydoc_for_test(
        repo_root=repo_root,
        env={"PATH": str(path_bin_dir)},
    ) == (str(target_release.resolve()), True)

    target_debug = _touch_executable(repo_root / "target" / "debug" / "anydoc")
    assert _resolve_real_anydoc_for_test(
        repo_root=repo_root,
        env={"PATH": str(path_bin_dir)},
    ) == (str(target_debug.resolve()), True)

    # 5. CARGO_TARGET_DIR (relative or absolute) takes precedence over checkout target/.
    cargo_rel_release = _touch_executable(repo_root / "custom-target" / "release" / "anydoc")
    assert _resolve_real_anydoc_for_test(
        repo_root=repo_root,
        env={"CARGO_TARGET_DIR": "custom-target", "PATH": str(path_bin_dir)},
    ) == (str(cargo_rel_release.resolve()), True)

    _touch_executable(tmp_path / "cargo-abs" / "release" / "anydoc")
    cargo_debug = _touch_executable(tmp_path / "cargo-abs" / "debug" / "anydoc")
    assert _resolve_real_anydoc_for_test(
        repo_root=repo_root,
        env={"CARGO_TARGET_DIR": str(tmp_path / "cargo-abs"), "PATH": str(path_bin_dir)},
    ) == (str(cargo_debug.resolve()), True)

    # 6. Explicit UA_ANYDOC_BINARY overrides CARGO_TARGET_DIR, target/, and PATH.
    override_bin = _touch_executable(tmp_path / "explicit" / "anydoc")
    assert _resolve_real_anydoc_for_test(
        repo_root=repo_root,
        env={
            UA_ANYDOC_BINARY_ENV: str(override_bin),
            "CARGO_TARGET_DIR": str(tmp_path / "cargo-abs"),
            "PATH": str(path_bin_dir),
        },
    ) == (str(override_bin.resolve()), True)


def _build_minimal_xlsx(sheet_name: str, header_a: str, header_b: str, val_a: str, val_b: str) -> bytes:
    """Build a minimal valid OOXML .xlsx workbook using only the standard library."""

    import io
    import zipfile
    from xml.sax.saxutils import escape

    content_types = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/xl/workbook.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
        '<Override PartName="/xl/worksheets/sheet1.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
        "</Types>"
    )
    rels = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
        'Target="xl/workbook.xml"/>'
        "</Relationships>"
    )
    workbook = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        f'<sheets><sheet name="{escape(sheet_name)}" sheetId="1" r:id="rId1"/></sheets>'
        "</workbook>"
    )
    wb_rels = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
        'Target="worksheets/sheet1.xml"/>'
        "</Relationships>"
    )
    sheet = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        "<sheetData>"
        '<row r="1">'
        f'<c r="A1" t="inlineStr"><is><t>{escape(header_a)}</t></is></c>'
        f'<c r="B1" t="inlineStr"><is><t>{escape(header_b)}</t></is></c>'
        "</row>"
        '<row r="2">'
        f'<c r="A2" t="inlineStr"><is><t>{escape(val_a)}</t></is></c>'
        f'<c r="B2" t="inlineStr"><is><t>{escape(val_b)}</t></is></c>'
        "</row>"
        "</sheetData></worksheet>"
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("_rels/.rels", rels)
        zf.writestr("xl/workbook.xml", workbook)
        zf.writestr("xl/_rels/workbook.xml.rels", wb_rels)
        zf.writestr("xl/worksheets/sheet1.xml", sheet)
    return buf.getvalue()


def _build_minimal_pptx(title: str, bullet: str) -> bytes:
    """Build a minimal valid OOXML .pptx presentation using only the standard library."""

    import io
    import zipfile
    from xml.sax.saxutils import escape

    content_types = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/ppt/presentation.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml"/>'
        '<Override PartName="/ppt/slides/slide1.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.presentationml.slide+xml"/>'
        "</Types>"
    )
    rels = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
        'Target="ppt/presentation.xml"/>'
        "</Relationships>"
    )
    presentation = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<p:presentation xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        '<p:sldIdLst><p:sldId id="256" r:id="rId1"/></p:sldIdLst>'
        "</p:presentation>"
    )
    pres_rels = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" '
        'Target="slides/slide1.xml"/>'
        "</Relationships>"
    )
    slide = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
        'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
        "<p:cSld><p:spTree>"
        "<p:nvGrpSpPr><p:cNvPr id=\"1\" name=\"\"/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>"
        "<p:grpSpPr/>"
        "<p:sp>"
        "<p:nvSpPr><p:cNvPr id=\"2\" name=\"Title\"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr>"
        "<p:spPr/>"
        "<p:txBody><a:bodyPr/><a:lstStyle/>"
        f"<a:p><a:r><a:t>{escape(title)}</a:t></a:r></a:p>"
        f"<a:p><a:r><a:t>{escape(bullet)}</a:t></a:r></a:p>"
        "</p:txBody>"
        "</p:sp>"
        "</p:spTree></p:cSld></p:sld>"
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("_rels/.rels", rels)
        zf.writestr("ppt/presentation.xml", presentation)
        zf.writestr("ppt/_rels/presentation.xml.rels", pres_rels)
        zf.writestr("ppt/slides/slide1.xml", slide)
    return buf.getvalue()


def _build_minimal_odt(heading: str, body: str) -> bytes:
    """Build a minimal valid OpenDocument .odt archive using only the standard library."""

    import io
    import zipfile
    from xml.sax.saxutils import escape

    manifest = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<manifest:manifest xmlns:manifest="urn:oasis:names:tc:opendocument:xmlns:manifest:1.0">'
        '<manifest:file-entry manifest:full-path="/" manifest:media-type="application/vnd.oasis.opendocument.text"/>'
        '<manifest:file-entry manifest:full-path="content.xml" manifest:media-type="text/xml"/>'
        "</manifest:manifest>"
    )
    content = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<office:document-content '
        'xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" '
        'xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0" '
        'office:version="1.2">'
        "<office:body><office:text>"
        f'<text:h text:outline-level="1">{escape(heading)}</text:h>'
        f"<text:p>{escape(body)}</text:p>"
        "</office:text></office:body></office:document-content>"
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("mimetype", "application/vnd.oasis.opendocument.text", compress_type=zipfile.ZIP_STORED)
        zf.writestr("META-INF/manifest.xml", manifest)
        zf.writestr("content.xml", content)
    return buf.getvalue()


def _build_minimal_epub(title: str, body: str) -> bytes:
    """Build a minimal valid EPUB archive using only the standard library."""

    import io
    import zipfile
    from xml.sax.saxutils import escape

    container = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
        "<rootfiles>"
        '<rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/>'
        "</rootfiles></container>"
    )
    opf = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="uid">'
        '<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">'
        '<dc:identifier id="uid">urn:uuid:11111111-1111-1111-1111-111111111111</dc:identifier>'
        f"<dc:title>{escape(title)}</dc:title>"
        "<dc:language>en</dc:language>"
        "</metadata>"
        "<manifest>"
        '<item id="ch1" href="chapter1.xhtml" media-type="application/xhtml+xml"/>'
        "</manifest>"
        '<spine><itemref idref="ch1"/></spine>'
        "</package>"
    )
    chapter = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<html xmlns="http://www.w3.org/1999/xhtml"><head><title>Ch1</title></head>'
        f"<body><h1>{escape(title)}</h1><p>{escape(body)}</p></body></html>"
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("mimetype", "application/epub+zip", compress_type=zipfile.ZIP_STORED)
        zf.writestr("META-INF/container.xml", container)
        zf.writestr("OEBPS/content.opf", opf)
        zf.writestr("OEBPS/chapter1.xhtml", chapter)
    return buf.getvalue()


def test_real_anydoc_end_to_end_400_page_pdf_docx_and_image_only_pdf(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Real anydoc inside Landlock+seccomp converts 400-page/edge PDFs, Office/ODF/RTF/EPUB files, and rejects image-only PDFs."""

    from custom_tools.runtime_context import _agent_ctx
    from custom_tools.user_attachment_tools import inspect_user_attachment

    _require_strict_sandbox()
    real_anydoc, needs_override = _resolve_real_anydoc_for_test()
    if needs_override:
        monkeypatch.setattr(
            "custom_tools.document_conversion.resolve_anydoc_binary",
            lambda _binary_path=None: real_anydoc,
        )
    monkeypatch.setenv(ENV_CODE_SANDBOX_MODE, "required")

    # Build a 400-page PDF with 25 lines per page (~1 MB) so conversion exercises the
    # allocator/thread-pool bounds (MALLOC_ARENA_MAX/RAYON_NUM_THREADS) under the default
    # 512 MiB RLIMIT_AS.
    page_count = 400
    entry_lines_per_page = 24
    pages = [
        [
            f"Section {i:03d}: Operations Digest",
            *(
                f"Entry {i:03d}-{j:02d}: Quarterly metrics for region {(i + j) % 7 + 1} "
                f"verified ledger reconciliation cleanly across cohort {(i * 3 + j) % 11 + 1}."
                for j in range(1, entry_lines_per_page + 1)
            ),
        ]
        for i in range(1, page_count + 1)
    ]
    pdf_bytes = _build_minimal_pdf(pages)
    # PDF whose pages start with "Page N ..." joined to text at normal line spacing,
    # and a multi-page PDF with only 2 lines per page — no text may be lost.
    page_prefix_pdf = _build_minimal_pdf(
        [
            [
                "Page 1 of 3 Executive Summary",
                "Revenue grew 18 percent year over year across all core regions.",
                "Operating margin held steady despite infrastructure upgrades.",
            ],
            [
                "Page 2 Detailed Financial Notes",
                "Capital spending stayed inside the approved quarterly budget.",
                "Deferred obligations decreased by four million dollars.",
            ],
            [
                "Page 3 Appendix and Risks",
                "Supply chain lead times returned to baseline expectations.",
                "Customer renewal rates remained above ninety-five percent.",
            ],
        ]
    )
    two_line_pdf = _build_minimal_pdf(
        [
            [f"Page {n} Status Bulletin", f"Milestone item {n} verified cleanly for deployment."]
            for n in range(1, 6)
        ]
    )
    docx_bytes = _build_minimal_docx(
        "Quarterly Briefing",
        "All sandboxed document conversion checks completed cleanly.",
    )
    xlsx_bytes = _build_minimal_xlsx("Metrics", "Region", "Revenue", "North", "4200")
    pptx_bytes = _build_minimal_pptx("Board Deck", "Sandboxed presentation extraction succeeded.")
    odt_bytes = _build_minimal_odt("ODT Summary", "OpenDocument text conversion verified cleanly.")
    rtf_bytes = (
        b"{\\rtf1\\ansi\\deff0 {\\fonttbl{\\f0 Arial;}}\\f0\\fs24 "
        b"RTF Quarterly Memo\\par All RTF conversion checks passed.\\par}"
    )
    epub_bytes = _build_minimal_epub("EPUB Handbook", "Sandboxed EPUB chapter body verified.")
    image_pdf_bytes = _build_image_only_pdf()

    attachments: list[Any] = []
    payloads: dict[str, bytes] = {}
    for att_id, filename, ctype, raw in (
        ("att_real_pdf", "operations_400p.pdf", "application/pdf", pdf_bytes),
        ("att_page_prefix_pdf", "page_prefix.pdf", "application/pdf", page_prefix_pdf),
        ("att_two_line_pdf", "two_line_pages.pdf", "application/pdf", two_line_pdf),
        (
            "att_real_docx",
            "briefing.docx",
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            docx_bytes,
        ),
        (
            "att_real_xlsx",
            "metrics.xlsx",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            xlsx_bytes,
        ),
        (
            "att_real_pptx",
            "deck.pptx",
            "application/vnd.openxmlformats-officedocument.presentationml.presentation",
            pptx_bytes,
        ),
        (
            "att_real_odt",
            "summary.odt",
            "application/vnd.oasis.opendocument.text",
            odt_bytes,
        ),
        ("att_real_rtf", "memo.rtf", "application/rtf", rtf_bytes),
        ("att_rtf_as_doc", "legacy_rtf.doc", "text/plain", rtf_bytes),
        ("att_real_epub", "handbook.epub", "application/epub+zip", epub_bytes),
        ("att_real_img_pdf", "scanned_only.pdf", "application/pdf", image_pdf_bytes),
    ):
        att, b64 = _blob_attachment(att_id, filename, raw, ctype)
        attachments.append(att)
        payloads[b64] = raw

    layout, _blob_store = _make_tool_test_env(tmp_path, monkeypatch, attachments, payloads)
    try:
        # 1. 400-page PDF at default limits with all cores available, paged completely in parts.
        parts: list[str] = []
        cursor = 0
        total_chars = -1
        caplog.clear()
        with caplog.at_level("INFO", logger="custom_tools.user_attachment_tools"):
            while True:
                res = inspect_user_attachment._tool_func(
                    attachment_id="att_real_pdf", start_char=cursor, max_chars=12000
                )
                assert res["status"] == "success", res
                insp = json.loads(res["content"][0]["text"])["inspection"]
                assert insp["kind"] == "converted_markdown", insp
                assert insp["format"] == "pdf"
                assert insp["note"] == PDF_CONVERSION_NOTE
                assert "cached" not in insp
                assert insp["start_char"] == cursor
                if cursor == 0:
                    total_chars = insp["total_chars"]
                else:
                    assert insp["total_chars"] == total_chars
                parts.append(insp["text"])
                if not insp["truncated"]:
                    assert insp["next_start_char"] is None
                    break
                assert insp["next_start_char"] == insp["end_char"]
                cursor = insp["next_start_char"]

        reconstructed = "".join(parts)
        assert len(reconstructed) == total_chars
        assert len(parts) > 1
        pdf_logs = [
            rec.getMessage()
            for rec in caplog.records
            if "event=document_conversion_completed" in rec.getMessage()
        ]
        assert len(pdf_logs) == len(parts)
        assert "cached=False" in pdf_logs[0]
        assert all("cached=True" in msg for msg in pdf_logs[1:])

        # Reconstructed text must match the cached .md file on disk exactly and contain every page marker in order.
        pdf_sha_hex = hashlib.sha256(pdf_bytes).hexdigest()
        cache_files = list((layout.converted_documents_dir / pdf_sha_hex).glob("*.md"))
        assert len(cache_files) == 1
        assert reconstructed == cache_files[0].read_text(encoding="utf-8")
        last_pos = -1
        for i in range(1, page_count + 1):
            for entry_idx in (1, entry_lines_per_page):
                marker = f"Entry {i:03d}-{entry_idx:02d}:"
                pos = reconstructed.find(marker, last_pos + 1)
                assert pos > last_pos, f"Missing or out-of-order marker {marker}"
                last_pos = pos

        past = json.loads(
            inspect_user_attachment._tool_func(
                attachment_id="att_real_pdf", start_char=total_chars + 100
            )["content"][0]["text"]
        )["inspection"]
        assert past["past_end"] is True
        assert past["returned_chars"] == 0

        # 1b. PDF with "Page N ..." joined to text preserves every heading and body line.
        prefix_insp = json.loads(
            inspect_user_attachment._tool_func(attachment_id="att_page_prefix_pdf")["content"][0]["text"]
        )["inspection"]
        assert prefix_insp["kind"] == "converted_markdown", prefix_insp
        for expected in (
            "Page 1 of 3 Executive Summary",
            "Revenue grew 18 percent",
            "Page 2 Detailed Financial Notes",
            "Capital spending stayed inside",
            "Page 3 Appendix and Risks",
            "Customer renewal rates remained",
        ):
            assert expected in prefix_insp["text"], f"Lost text {expected!r} in:\n{prefix_insp['text']}"

        # 1c. 5-page PDF with only 2 lines per page preserves every line on every page.
        two_line_insp = json.loads(
            inspect_user_attachment._tool_func(attachment_id="att_two_line_pdf")["content"][0]["text"]
        )["inspection"]
        assert two_line_insp["kind"] == "converted_markdown", two_line_insp
        for n in range(1, 6):
            assert f"Page {n} Status Bulletin" in two_line_insp["text"]
            assert f"Milestone item {n} verified cleanly" in two_line_insp["text"]

        # 2. Additional supported formats (.docx, .xlsx, .pptx, .odt, .rtf, .doc-with-RTF-bytes, .epub).
        for att_id, expected_fmt, expected_snippets in (
            (
                "att_real_docx",
                "docx",
                ("Quarterly Briefing", "sandboxed document conversion checks completed cleanly"),
            ),
            ("att_real_xlsx", "xlsx", ("Region", "Revenue", "North", "4200")),
            ("att_real_pptx", "pptx", ("Board Deck", "Sandboxed presentation extraction succeeded")),
            ("att_real_odt", "odt", ("ODT Summary", "OpenDocument text conversion verified cleanly")),
            ("att_real_rtf", "rtf", ("RTF Quarterly Memo", "All RTF conversion checks passed")),
            ("att_rtf_as_doc", "rtf", ("RTF Quarterly Memo", "All RTF conversion checks passed")),
            ("att_real_epub", "epub", ("EPUB Handbook", "Sandboxed EPUB chapter body verified")),
        ):
            fmt_res = inspect_user_attachment._tool_func(attachment_id=att_id)
            assert fmt_res["status"] == "success", (att_id, fmt_res)
            fmt_insp = json.loads(fmt_res["content"][0]["text"])["inspection"]
            assert fmt_insp["kind"] == "converted_markdown", (att_id, fmt_insp)
            assert fmt_insp["format"] == expected_fmt
            assert "cached" not in fmt_insp
            for snippet in expected_snippets:
                assert snippet in fmt_insp["text"], (att_id, snippet, fmt_insp["text"])

        # 3. Image-only PDF returns pdf_no_extractable_text.
        img_res = inspect_user_attachment._tool_func(attachment_id="att_real_img_pdf")
        assert img_res["status"] == "success", img_res
        img_insp = json.loads(img_res["content"][0]["text"])["inspection"]
        assert img_insp["kind"] == "conversion_error", img_insp
        assert img_insp["reason"] == REASON_PDF_NO_TEXT
    finally:
        _agent_ctx.set(None)


def test_live_conversion_holds_staging_lock_against_concurrent_sweep(tmp_path: Path) -> None:
    """A concurrent sweep during a real conversion removes expired/abandoned data without harming the live folder."""

    import shutil

    from old_file_cleanup import (
        CONVERSION_STAGING_LOCK_FILENAME,
        CONVERSION_STAGING_PREFIX,
        CONVERTED_DOCUMENTS_MAX_AGE_DAYS,
        SECONDS_PER_DAY,
        converted_documents_staging_dir,
        ensure_private_staging_dir,
        sweep_converted_documents,
    )

    _require_strict_sandbox()
    cache_dir = tmp_path / "cache"
    staging_root = ensure_private_staging_dir(converted_documents_staging_dir(cache_dir))

    # Populate an expired cache entry and an abandoned staging folder alongside the live run.
    expired_md = cache_dir / ("e" * 64) / "v1.md"
    expired_md.parent.mkdir(parents=True, exist_ok=True)
    expired_md.write_text("expired", encoding="utf-8")
    old_ts = time.time() - (CONVERTED_DOCUMENTS_MAX_AGE_DAYS + 2) * SECONDS_PER_DAY
    os.utime(expired_md, (old_ts, old_ts))

    abandoned = staging_root / f"{CONVERSION_STAGING_PREFIX}abandoned"
    (abandoned / "in").mkdir(parents=True, exist_ok=True)
    (abandoned / "in" / "document.docx").write_bytes(b"stale")
    (abandoned / CONVERSION_STAGING_LOCK_FILENAME).write_text("999999\n", encoding="utf-8")

    # Stand-in converter signals readiness inside its sandboxed out/ folder, waits for go, then converts.
    slow_bin = _write_fake_anydoc(
        tmp_path / "slow_locked_anydoc.py",
        """
import os, sys, time
in_path = sys.argv[1]
out_path = sys.argv[sys.argv.index("--output") + 1]
out_dir = os.path.dirname(out_path)
with open(os.path.join(out_dir, "started"), "w", encoding="utf-8") as f:
    f.write("ready\\n")
go_path = os.path.join(out_dir, "go")
deadline = time.monotonic() + 5.0
while not os.path.exists(go_path):
    if not os.path.isdir(out_dir) or time.monotonic() > deadline:
        sys.stderr.write("staging folder disappeared or timed out\\n")
        sys.exit(1)
    time.sleep(0.02)
with open(in_path, "rb") as src:
    payload = src.read().decode("utf-8")
with open(out_path, "w", encoding="utf-8") as dst:
    dst.write(f"# Survived sweep\\n\\n{payload}\\n")
""",
    )

    results: list[Any] = []

    def _run_conversion() -> None:
        results.append(
            convert_document_to_markdown(
                b"live-conversion-body",
                staging_extension=".docx",
                cache_dir=cache_dir,
                anydoc_binary=slow_bin,
                settings_env={ENV_CODE_SANDBOX_MODE: "required"},
                timeout_seconds=10.0,
            )
        )

    thread = threading.Thread(target=_run_conversion)
    thread.start()
    live_dir: Path | None = None
    try:
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            candidates = [
                p
                for p in staging_root.glob(f"{CONVERSION_STAGING_PREFIX}*")
                if p != abandoned and (p / "out" / "started").is_file()
            ]
            if candidates:
                live_dir = candidates[0]
                break
            time.sleep(0.02)
        assert live_dir is not None, "live conversion never created its staging folder"

        sweep = sweep_converted_documents(cache_dir, max_age_days=CONVERTED_DOCUMENTS_MAX_AGE_DAYS)
        assert sweep.failures == 0
        assert not expired_md.exists() and not expired_md.parent.exists()
        assert not abandoned.exists()
        assert live_dir.is_dir() and (live_dir / "in" / "document.docx").is_file()

        (live_dir / "out" / "go").write_text("go\n", encoding="utf-8")
        thread.join(timeout=10.0)
        assert not thread.is_alive()
        assert len(results) == 1
        assert results[0].ok is True, results[0]
        assert "# Survived sweep" in results[0].markdown
        assert "live-conversion-body" in results[0].markdown
        assert not live_dir.exists()
    finally:
        if live_dir is not None and (live_dir / "out").is_dir():
            try:
                (live_dir / "out" / "go").write_text("go\n", encoding="utf-8")
            except OSError:
                pass
        thread.join(timeout=5.0)
        shutil.rmtree(staging_root, ignore_errors=True)


def test_conversion_cpu_limit_reports_conversion_timeout_and_uses_transient_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """RLIMIT_CPU delivers SIGXCPU -> conversion_timeout; transient sandbox refusals use the flag, not text."""

    from custom_tools import document_conversion
    from custom_tools.code_sandbox import SandboxRefusal
    from runtime_settings.code_sandbox_contract import CodeSandboxUnavailable

    _require_strict_sandbox()
    settings_env = {ENV_CODE_SANDBOX_MODE: "required"}

    # 1. Busy converter hitting RLIMIT_CPU gets SIGXCPU -> conversion_timeout (not document_too_complex).
    cpu_spin_bin = _write_fake_anydoc(
        tmp_path / "cpu_spin_anydoc.py",
        "x = 0\nwhile True:\n    x += 1\n",
    )
    monkeypatch.setattr(document_conversion, "_conversion_cpu_limit_seconds", lambda _t: 1)
    cpu_res = convert_document_to_markdown(
        b"cpu-spin-doc",
        staging_extension=".docx",
        anydoc_binary=cpu_spin_bin,
        settings_env=settings_env,
        timeout_seconds=10.0,
    )
    assert cpu_res.ok is False
    assert cpu_res.reason == REASON_CONVERSION_TIMEOUT
    monkeypatch.undo()

    # 2. document_conversion_sandbox_refusal transient flag drives next_step without searching text.
    ok_bin = _write_fake_anydoc(tmp_path / "ok_flag_anydoc.py", "import sys\nsys.exit(0)\n")
    monkeypatch.setattr(
        document_conversion,
        "document_conversion_sandbox_refusal",
        lambda _env: SandboxRefusal(message="probe busy right now", transient=True),
    )
    transient_refusal = convert_document_to_markdown(
        b"flag-transient-1",
        staging_extension=".docx",
        anydoc_binary=ok_bin,
        settings_env=settings_env,
    )
    assert transient_refusal.ok is False
    assert transient_refusal.reason == REASON_SANDBOX_UNAVAILABLE
    assert "try inspecting the file again shortly" in transient_refusal.next_step.lower()

    monkeypatch.setattr(
        document_conversion,
        "document_conversion_sandbox_refusal",
        lambda _env: SandboxRefusal(message="please try again never", transient=False),
    )
    perm_refusal = convert_document_to_markdown(
        b"flag-permanent-1",
        staging_extension=".docx",
        anydoc_binary=ok_bin,
        settings_env=settings_env,
    )
    assert perm_refusal.ok is False
    assert perm_refusal.reason == REASON_SANDBOX_UNAVAILABLE
    assert "try inspecting the file again shortly" not in perm_refusal.next_step.lower()
    monkeypatch.undo()

    # 3. CodeSandboxUnavailable.transient drives next_step without searching exception text.
    monkeypatch.setattr(document_conversion, "document_conversion_sandbox_refusal", lambda _env: None)
    monkeypatch.setattr(
        document_conversion,
        "prepare_sandboxed_command",
        lambda *_a, **_kw: (_ for _ in ()).throw(
            CodeSandboxUnavailable("probe busy right now", transient=True)
        ),
    )
    transient_exc = convert_document_to_markdown(
        b"flag-transient-2",
        staging_extension=".docx",
        anydoc_binary=ok_bin,
        settings_env=settings_env,
    )
    assert transient_exc.ok is False
    assert transient_exc.reason == REASON_SANDBOX_UNAVAILABLE
    assert "try inspecting the file again shortly" in transient_exc.next_step.lower()

    monkeypatch.setattr(
        document_conversion,
        "prepare_sandboxed_command",
        lambda *_a, **_kw: (_ for _ in ()).throw(
            CodeSandboxUnavailable("please try again never", transient=False)
        ),
    )
    perm_exc = convert_document_to_markdown(
        b"flag-permanent-2",
        staging_extension=".docx",
        anydoc_binary=ok_bin,
        settings_env=settings_env,
    )
    assert perm_exc.ok is False
    assert perm_exc.reason == REASON_SANDBOX_UNAVAILABLE
    assert "try inspecting the file again shortly" not in perm_exc.next_step.lower()
