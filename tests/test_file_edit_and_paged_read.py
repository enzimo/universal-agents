"""Unit and integration tests for paged ``file_read`` and targeted ``file_edit``."""

from __future__ import annotations

import json
import os

import pytest

from custom_tools import file_access
from custom_tools.non_interactive_file_tools import file_edit, file_read, file_write
from custom_tools.path_policy import PROTECTED_RUNTIME_CONTROL_DENIED
from ua_kernel.instance_layout import InstanceLayout
from tests.test_file_access import _swap_after_check
from tests.test_workspace_scope_policy import as_person
from tests.test_workspace_scope_policy import layout as _scope_layout

layout = _scope_layout


def _text(result: dict) -> str:
    return result["content"][0]["text"]


# -- Paged file_read ----------------------------------------------------------


def test_file_read_whole_file_behavior_unchanged_without_line_range(layout: InstanceLayout) -> None:
    as_person(layout, "alice")
    target = layout.person_dir("alice") / "plain.txt"
    target.write_text("alpha\nbeta\ngamma\n", encoding="utf-8")

    result = file_read(path="plain.txt")

    assert result["status"] == "success"
    assert _text(result) == f"Path: {target.resolve()}\n\nalpha\nbeta\ngamma\n"


def test_file_read_pages_50_lines_from_100000_line_file_with_continuation_hint(
    layout: InstanceLayout,
) -> None:
    as_person(layout, "alice")
    huge = layout.person_dir("alice") / "huge.log"
    with huge.open("w", encoding="utf-8") as fh:
        for idx in range(1, 100_001):
            fh.write(f"record-{idx:06d}\n")

    result = file_read(path="huge.log", start_line=50_001, end_line=50_050)

    assert result["status"] == "success"
    body = _text(result)
    assert f"Path: {huge.resolve()}" in body
    assert "lines 50001-50050 of 100000; pass start_line=50051 to continue" in body
    lines = body.split("\n\n", 1)[1].splitlines()
    assert len(lines) == 50
    assert lines[0] == "50001: record-050001"
    assert lines[-1] == "50050: record-050050"
    assert "record-000001" not in body
    assert "record-100000" not in body


def test_file_read_single_bound_defaults_and_eof_omits_continuation_hint(
    layout: InstanceLayout,
) -> None:
    as_person(layout, "alice")
    sample = layout.person_dir("alice") / "numbered.txt"
    sample.write_text("\n".join(f"line-{i}" for i in range(1, 251)) + "\n", encoding="utf-8")

    # Only end_line given -> defaults start_line=1.
    head = file_read(path="numbered.txt", end_line=3)
    assert head["status"] == "success"
    assert "lines 1-3 of 250; pass start_line=4 to continue" in _text(head)
    assert "1: line-1\n2: line-2\n3: line-3" in _text(head)

    # Only start_line given -> uses DEFAULT_PAGED_READ_LINES window and hints continuation.
    mid = file_read(path="numbered.txt", start_line=10)
    assert mid["status"] == "success"
    expected_end = 10 + file_access.DEFAULT_PAGED_READ_LINES - 1
    assert f"lines 10-{expected_end} of 250; pass start_line={expected_end + 1} to continue" in _text(mid)

    # Reading through final line -> no continuation hint.
    tail = file_read(path="numbered.txt", start_line=248, end_line=300)
    assert tail["status"] == "success"
    assert "lines 248-250 of 250\n\n248: line-248\n249: line-249\n250: line-250" in _text(tail)
    assert "pass start_line=" not in _text(tail)


def test_file_read_paged_edge_cases_past_eof_empty_invalid_range_and_symlink(
    layout: InstanceLayout, monkeypatch: pytest.MonkeyPatch
) -> None:
    as_person(layout, "alice")
    short = layout.person_dir("alice") / "short.txt"
    short.write_text("one\ntwo\n", encoding="utf-8")
    empty = layout.person_dir("alice") / "empty.txt"
    empty.write_text("", encoding="utf-8")

    # Past EOF
    past = file_read(path="short.txt", start_line=10, end_line=20)
    assert past["status"] == "success"
    assert "lines none" in _text(past)
    assert "file has 2 lines" in _text(past)

    # Empty file
    empty_res = file_read(path="empty.txt", start_line=1, end_line=10)
    assert empty_res["status"] == "success"
    assert "0-0 of 0" in _text(empty_res)

    # Invalid ranges
    for kwargs in (
        {"start_line": 0},
        {"start_line": -5},
        {"end_line": 0},
        {"start_line": 5, "end_line": 3},
        {"start_line": True},
        {"end_line": False},
    ):
        err = file_read(path="short.txt", **kwargs)
        assert err["status"] == "error", kwargs

    # Symlink out of person's folder refused
    link = layout.person_dir("alice") / "bad_link.txt"
    link.symlink_to(layout.soul_path)
    denied = file_read(path=str(link), start_line=1, end_line=5)
    assert (denied["status"], denied["reason_code"]) == ("error", PROTECTED_RUNTIME_CONTROL_DENIED)

    # Link swapped between path check and safe_open refused
    docs = layout.person_dir("alice") / "docs"
    docs.mkdir()
    (docs / "SOUL.md").write_text("mine\n", encoding="utf-8")
    _swap_after_check(monkeypatch, docs, layout.control_dir)
    swapped = file_read(path="docs/SOUL.md", start_line=1, end_line=5)
    assert (swapped["status"], swapped["reason_code"]) == ("error", file_access.LINK_NOT_FOLLOWED)
    assert "soul" not in _text(swapped)


# -- Targeted file_edit -------------------------------------------------------


def test_file_edit_schema_is_strict_and_clean() -> None:
    schema = file_edit.tool_spec["inputSchema"]["json"]
    assert "$defs" not in schema
    assert "anyOf" not in json.dumps(schema)
    assert schema["required"] == ["path"]
    edit_items = schema["properties"]["edits"]["items"]
    assert edit_items["type"] == "object"
    assert set(edit_items["required"]) == {"old_text", "new_text"}
    assert edit_items["additionalProperties"] is False


def test_file_edit_single_shorthand_single_dict_and_multi_edit(layout: InstanceLayout) -> None:
    as_person(layout, "alice")
    target = layout.person_dir("alice") / "app.py"
    target.write_text("a = 1\nb = 2\nc = 3\n", encoding="utf-8")

    # Shorthand old_text/new_text
    r1 = file_edit(path="app.py", old_text="a = 1", new_text="a = 10")
    assert r1["status"] == "success"
    assert target.read_text(encoding="utf-8") == "a = 10\nb = 2\nc = 3\n"

    # Single dict in edits
    r2 = file_edit(path="app.py", edits={"old_text": "b = 2", "new_text": "b = 20"})
    assert r2["status"] == "success"
    assert target.read_text(encoding="utf-8") == "a = 10\nb = 20\nc = 3\n"

    # Ordered multi-edit including deletion (new_text="")
    r3 = file_edit(
        path="app.py",
        edits=[
            {"old_text": "a = 10", "new_text": "a = 100"},
            {"old_text": "c = 3\n", "new_text": ""},
        ],
    )
    assert r3["status"] == "success"
    assert "Applied 2 edit(s)" in _text(r3)
    assert target.read_text(encoding="utf-8") == "a = 100\nb = 20\n"


def test_file_edit_counts_overlapping_matches_and_refuses_ambiguous(layout: InstanceLayout) -> None:
    as_person(layout, "alice")
    target = layout.person_dir("alice") / "overlap.txt"
    target.write_text("aaa\n", encoding="utf-8")

    res = file_edit(path="overlap.txt", old_text="aa", new_text="bb")

    assert res["status"] == "error"
    assert "matched 2 times" in _text(res)
    assert target.read_text(encoding="utf-8") == "aaa\n"

    # Second overlapping pattern: "aba" in "ababa" -> 2 matches
    target.write_text("ababa\n", encoding="utf-8")
    res2 = file_edit(path="overlap.txt", old_text="aba", new_text="xyz")
    assert res2["status"] == "error"
    assert "matched 2 times" in _text(res2)
    assert target.read_text(encoding="utf-8") == "ababa\n"


def test_file_edit_multi_edit_is_atomic_on_failure(layout: InstanceLayout) -> None:
    as_person(layout, "alice")
    target = layout.person_dir("alice") / "atomic.py"
    original = "x = 1\ny = 2\ny = 2\n"
    target.write_text(original, encoding="utf-8")

    # Edit 1 would succeed, edit 2 is ambiguous -> file must stay completely untouched.
    res = file_edit(
        path="atomic.py",
        edits=[
            {"old_text": "x = 1", "new_text": "x = 99"},
            {"old_text": "y = 2", "new_text": "y = 20"},
        ],
    )
    assert res["status"] == "error"
    assert "Edit 2 failed" in _text(res)
    assert target.read_text(encoding="utf-8") == original

    # Edit 1 would succeed, edit 2 missing -> file must stay completely untouched.
    res2 = file_edit(
        path="atomic.py",
        edits=[
            {"old_text": "x = 1", "new_text": "x = 99"},
            {"old_text": "z = 3", "new_text": "z = 30"},
        ],
    )
    assert res2["status"] == "error"
    assert "Edit 2 failed" in _text(res2)
    assert target.read_text(encoding="utf-8") == original


def test_file_edit_returns_numbered_closest_region_on_zero_matches(layout: InstanceLayout) -> None:
    as_person(layout, "alice")
    target = layout.person_dir("alice") / "module.py"
    lines = [f"# filler line {i}" for i in range(1, 30)]
    lines.extend(
        [
            "def compute_total(items):",
            "    subtotal = sum(item.price for item in items)",
            "    return subtotal * 1.08",
        ]
    )
    lines.extend(f"# trailing line {i}" for i in range(1, 30))
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")

    res = file_edit(
        path="module.py",
        old_text="def compute_total(items):\n    subtotal = sum(item.cost for item in items)\n    return subtotal * 1.08",
        new_text="def compute_total(items):\n    return 0",
    )

    assert res["status"] == "error"
    msg = _text(res)
    assert "Closest region" in msg
    assert "30: def compute_total(items):" in msg
    assert "31:     subtotal = sum(item.price for item in items)" in msg


def test_file_edit_preserves_crlf_and_mixed_line_endings(layout: InstanceLayout) -> None:
    as_person(layout, "alice")
    crlf_file = layout.person_dir("alice") / "win.txt"
    crlf_file.write_bytes(b"first\r\nsecond\r\nthird\r\n")

    # Multiline LF old_text/new_text against CRLF file preserves CRLF.
    r1 = file_edit(path="win.txt", old_text="first\nsecond", new_text="FIRST\nSECOND")
    assert r1["status"] == "success"
    assert crlf_file.read_bytes() == b"FIRST\r\nSECOND\r\nthird\r\n"

    # Single-line old_text with multiline LF new_text against CRLF file preserves CRLF.
    r2 = file_edit(path="win.txt", old_text="third", new_text="third_a\nthird_b")
    assert r2["status"] == "success"
    assert crlf_file.read_bytes() == b"FIRST\r\nSECOND\r\nthird_a\r\nthird_b\r\n"

    # Mixed line endings: untouched lines keep their exact original endings.
    mixed = layout.person_dir("alice") / "mixed.txt"
    mixed.write_bytes(b"crlf_top\r\nlf_mid\ncrlf_bot\r\n")
    r3 = file_edit(path="mixed.txt", old_text="lf_mid", new_text="lf_mid_1\nlf_mid_2")
    assert r3["status"] == "success"
    assert mixed.read_bytes() == b"crlf_top\r\nlf_mid_1\nlf_mid_2\ncrlf_bot\r\n"


def test_file_edit_refuses_empty_old_text_missing_edits_symlinks_and_hard_links(
    layout: InstanceLayout, monkeypatch: pytest.MonkeyPatch
) -> None:
    as_person(layout, "alice")
    target = layout.person_dir("alice") / "sample.txt"
    target.write_text("hello\n", encoding="utf-8")

    # Validation refusals
    assert file_edit(path="sample.txt")["status"] == "error"
    assert file_edit(path="sample.txt", old_text="", new_text="x")["status"] == "error"
    assert file_edit(path="sample.txt", edits=[])["status"] == "error"
    assert file_edit(path="sample.txt", edits=[{"old_text": "", "new_text": "x"}])["status"] == "error"
    assert file_edit(path="sample.txt", edits=[{"old_text": "hello", "new_text": "hi"}], old_text="hello", new_text="hi")["status"] == "error"
    assert file_edit(path="missing.txt", old_text="a", new_text="b")["status"] == "error"

    # Symlink to control file refused
    link = layout.person_dir("alice") / "control_link.txt"
    link.symlink_to(layout.soul_path)
    r_link = file_edit(path=str(link), old_text="soul", new_text="pwned")
    assert (r_link["status"], r_link["reason_code"]) == ("error", PROTECTED_RUNTIME_CONTROL_DENIED)
    assert layout.soul_path.read_text(encoding="utf-8") == "soul"

    # Hard-linked file refused
    os.link(layout.person_dir("bob") / "notes.txt", layout.person_dir("alice") / "hard.txt")
    r_hard = file_edit(path="hard.txt", old_text="bob", new_text="hacked")
    assert (r_hard["status"], r_hard["reason_code"]) == ("error", file_access.SEVERAL_HARD_LINKS)
    assert (layout.person_dir("bob") / "notes.txt").read_text(encoding="utf-8") == "bob"

    # Swapped symlink between check and open refused
    docs = layout.person_dir("alice") / "docs"
    docs.mkdir()
    (docs / "SOUL.md").write_text("mine\n", encoding="utf-8")
    _swap_after_check(monkeypatch, docs, layout.control_dir)
    r_swap = file_edit(path="docs/SOUL.md", old_text="mine", new_text="replaced")
    assert (r_swap["status"], r_swap["reason_code"]) == ("error", file_access.LINK_NOT_FOLLOWED)
    assert layout.soul_path.read_text(encoding="utf-8") == "soul"


def test_file_edit_enforces_change_ledger_conflict_like_file_write(tmp_path) -> None:
    from tests.broker_access_support import forget_task_context_keys
    from tests.task_work_support import set_agent_ref
    from tests.test_phase4_change_ledger_r1c_r1d import ALICE, _make_file_agent_env

    layout, _settings, _reqs, _cases, make_file_agent = _make_file_agent_env(tmp_path, "file_edit_ledger.db")
    try:
        agent_a = make_file_agent("edit_a")
        agent_b = make_file_agent("edit_b")

        shared = layout.person_dir(ALICE) / "shared.txt"
        shared.write_text("version = 1\n", encoding="utf-8")

        # Request B writes the file first via file_write.
        set_agent_ref(agent_b)
        assert file_write(path="shared.txt", content="version = 2\n")["status"] == "success"

        # Request A tries to edit the same file via file_edit -> refused with change_conflict!
        set_agent_ref(agent_a)
        refused = file_edit(path="shared.txt", old_text="version = 2", new_text="version = 3")
        assert refused["status"] == "error"
        assert refused["reason_code"] == "change_conflict"
        assert "case_id" in refused
        assert shared.read_text(encoding="utf-8") == "version = 2\n"
    finally:
        set_agent_ref(None)
        forget_task_context_keys()
