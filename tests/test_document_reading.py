"""Tests for document classification, paged text/Markdown reading, and outlines."""

from __future__ import annotations

import pytest

from custom_agents.token_estimation import estimate_tokens
from custom_agents.tool_result_hygiene import classify_tool_result_text
from custom_tools.document_reading import (
    CONVERTIBLE_CONTENT_TYPES,
    CONVERTIBLE_SUFFIX_TO_FORMAT,
    MAX_OUTLINE_ENTRIES,
    MAX_OUTLINE_TITLE_CHARS,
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

    rtf_as_plain = classify_document(filename="memo.rtf", content_type="text/plain")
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


def test_page_markdown_max_part_stays_below_default_tool_result_limit() -> None:
    markdown = "# Bericht\n\n" + (
        "Übersicht über Größe, Maße, Prüfung und Änderungen der Straße.\n" * 400
    )
    part = page_markdown(markdown, start_char=0, max_chars=12000, is_pdf=True)
    wrapped = tool_result("success", {"inspection": {"kind": "document_markdown", **part}})
    rendered = wrapped["content"][0]["text"]
    limit = AGENT_DEFAULTS.max_tool_result_tokens_per_call.value
    assert limit is not None
    tokens = estimate_tokens(rendered)
    assert tokens < limit
    assert (
        classify_tool_result_text(
            rendered,
            estimate_tokens=estimate_tokens,
            max_tokens_per_call=limit,
        )
        is None
    )


# --- Outlines -------------------------------------------------------------------------------------


def test_extract_markdown_outline_handles_atx_setext_fences_and_bounds() -> None:
    doc = (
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

    many = "".join(f"# Heading {i}\nBody.\n" for i in range(MAX_OUTLINE_ENTRIES + 20))
    capped = extract_outline(many, mode="markdown")
    assert len(capped) == MAX_OUTLINE_ENTRIES
    assert capped[-1]["title"] == f"Heading {MAX_OUTLINE_ENTRIES - 1}"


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
