"""Tests for document classification, paging, outlines, and sandboxed conversion."""

from __future__ import annotations

import hashlib
import json
import os
import stat
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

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
    REASON_ANYDOC_UNAVAILABLE,
    REASON_CONVERSION_CANCELLED,
    REASON_CONVERSION_FAILED,
    REASON_CONVERSION_TIMEOUT,
    REASON_DOCUMENT_TOO_COMPLEX,
    REASON_OUTPUT_TOO_LARGE,
    REASON_PDF_NO_TEXT,
    REASON_SANDBOX_UNAVAILABLE,
    REASON_SOURCE_DELETED,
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
    validate_start_char,
)
from custom_tools.task_uploads import tool_result
from default_values import AGENT_DEFAULTS


def _require_strict_sandbox() -> None:
    refusal = document_conversion_sandbox_refusal({ENV_CODE_SANDBOX_MODE: "required"})
    if refusal is not None:
        pytest.skip(f"Strict Landlock+seccomp sandbox unavailable on this host: {refusal}")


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
    wrapped = tool_result("success", {"inspection": {"kind": "document_markdown", **part}})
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


# --- Sandboxed conversion and cache (Checkpoint 3: A2, A3, A4, C02-C04, C07) ----------------------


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

# 1. Must not see host secret env vars.
assert "OPENAI_API_KEY" not in os.environ, "secret env leaked"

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

    # C03: Altered bytes compute their own SHA-256 and never collide with doc_bytes' cache.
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

    # C07: Updating the converter binary changes its SHA-256 cache key even without a version bump.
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
    _require_strict_sandbox()
    cache_dir = tmp_path / "cache"
    settings_env = {ENV_CODE_SANDBOX_MODE: "required"}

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

    # 2. Cancellation.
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

    # C04: Simulate upload deletion finishing before conversion writes cache.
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
