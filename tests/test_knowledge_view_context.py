"""Protocol 1.4 knowledge_view contract, schema parity, and validator tests (A4, C12)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from custom_messages.contracts.knowledge_view_v1 import (
    KNOWLEDGE_VIEW_BLOCK_ID_PATTERN,
    KNOWLEDGE_VIEW_BLOCK_LABEL_MAX_CHARS,
    KNOWLEDGE_VIEW_MAX_BLOCKS,
    KNOWLEDGE_VIEW_PAGE_PATTERN,
    KNOWLEDGE_VIEW_REVISION_MAX,
    KNOWLEDGE_VIEW_REVISION_MIN,
    KNOWLEDGE_VIEW_SECTION_HEADING_MAX_CHARS,
    KNOWLEDGE_VIEW_SECTION_SLUG_PATTERN,
    KNOWLEDGE_VIEW_SELECTION_CHAR_COUNT_MAX,
    KNOWLEDGE_VIEW_SELECTION_MAX_CHARS,
    KNOWLEDGE_VIEW_TITLE_MAX_CHARS,
    KnowledgeView,
    KnowledgeViewBlock,
    KnowledgeViewSelection,
    KnowledgeViewValidationError,
    decode_knowledge_view,
    encode_knowledge_view,
    parse_knowledge_view,
)
from custom_messages.wire import kinds
from custom_messages.wire.frame import FrameRefused
from knowledge_base.text import SLUG_MAX_CHARS
from tests import message_contract_support as fixtures
from ua_kernel.knowledge.vocabulary import KNOWLEDGE_SLUG_MAX_CHARS, KnowledgeSpace

REPO_ROOT = Path(__file__).resolve().parents[1]
COMMON_SCHEMA_PATH = REPO_ROOT / "contracts" / "messages" / "v1" / "schemas" / "common.schema.json"


def _valid_view_dict(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "page": "team/release-process",
        "revision": 7,
        "title": "Release Process",
        "section_heading": "Canary rollout",
        "section_slug": "canary-rollout",
        "section_pinned": True,
        "blocks_in_view": [
            {"id": "b-canary-1", "label": "Start at 5% traffic."},
            {"id": "b-canary-2", "label": "Roll back if error rate exceeds 1%."},
        ],
        "selection": {
            "text": "error rate exceeds 1%",
            "block_id": "b-canary-2",
            "char_count": 21,
            "shortened": False,
        },
    }
    base.update(overrides)
    return base


def test_knowledge_view_python_limits_match_common_schema_and_slug_max_chars() -> None:
    """C12: knowledge_view_v1 bounds and patterns stay locked to common.schema.json and SLUG_MAX_CHARS."""

    assert KNOWLEDGE_SLUG_MAX_CHARS == SLUG_MAX_CHARS == 80

    common = json.loads(COMMON_SCHEMA_PATH.read_text(encoding="utf-8"))
    defs = common["$defs"]
    kv = defs["knowledge_view"]["properties"]
    block = defs["knowledge_view_block"]["properties"]
    sel = defs["knowledge_view_selection"]["properties"]

    assert kv["page"]["pattern"] == KNOWLEDGE_VIEW_PAGE_PATTERN
    assert kv["revision"]["minimum"] == KNOWLEDGE_VIEW_REVISION_MIN
    assert kv["revision"]["maximum"] == KNOWLEDGE_VIEW_REVISION_MAX
    assert kv["title"]["maxLength"] == KNOWLEDGE_VIEW_TITLE_MAX_CHARS
    assert kv["section_heading"]["maxLength"] == KNOWLEDGE_VIEW_SECTION_HEADING_MAX_CHARS
    assert kv["section_slug"]["pattern"] == KNOWLEDGE_VIEW_SECTION_SLUG_PATTERN
    assert kv["blocks_in_view"]["maxItems"] == KNOWLEDGE_VIEW_MAX_BLOCKS

    assert block["id"]["pattern"] == KNOWLEDGE_VIEW_BLOCK_ID_PATTERN
    assert block["label"]["maxLength"] == KNOWLEDGE_VIEW_BLOCK_LABEL_MAX_CHARS

    assert sel["text"]["maxLength"] == KNOWLEDGE_VIEW_SELECTION_MAX_CHARS
    assert sel["block_id"]["pattern"] == KNOWLEDGE_VIEW_BLOCK_ID_PATTERN
    assert sel["char_count"]["maximum"] == KNOWLEDGE_VIEW_SELECTION_CHAR_COUNT_MAX


def test_protocol_14_knowledge_view_wire_examples_verify_across_all_four_kinds() -> None:
    """A4 + C06: Protocol 1.4 carries optional knowledge_view on task.request, task.answer, task.steer, and tasks.steer."""

    assert kinds.PROTOCOL == "1.4"

    req = fixtures.example_frame("task.request", "for-person-with-knowledge-view")
    v_req = fixtures.verify(json.dumps(req).encode(), req)
    assert v_req.body is not None
    assert v_req.body.knowledge_view.page == "team/release-process"
    assert v_req.body.knowledge_view.revision == 7
    assert v_req.body.knowledge_view.selection.char_count == 49

    ans = fixtures.example_frame("task.answer", "with-knowledge-view")
    v_ans = fixtures.verify(json.dumps(ans).encode(), ans)
    assert v_ans.body is not None
    assert v_ans.body.knowledge_view.page == "team/release-process"
    assert v_ans.body.knowledge_view.section_slug == "canary-rollout"

    steer = fixtures.example_frame("task.steer", "guidance-with-knowledge-view")
    v_steer = fixtures.verify(json.dumps(steer).encode(), steer)
    assert v_steer.body is not None
    assert v_steer.body.action.knowledge_view.selection.text == "error rate exceeds 1%"

    t_steer = fixtures.example_frame("tasks.steer", "with-knowledge-view")
    v_t_steer = fixtures.verify(json.dumps(t_steer).encode(), t_steer)
    assert v_t_steer.body is not None
    assert v_t_steer.body.knowledge_view.page == "personal/my-notes"
    assert v_t_steer.body.knowledge_view.section_pinned is True


def test_protocol_14_wire_refuses_invalid_knowledge_view_payloads() -> None:
    req = fixtures.example_frame("task.request", "for-person-with-knowledge-view")

    bad_extra = json.loads(json.dumps(req))
    bad_extra["body"]["knowledge_view"]["extra_field"] = "nope"
    with pytest.raises(FrameRefused) as err:
        fixtures.verify(fixtures.resign(bad_extra), bad_extra)
    assert (err.value.code, err.value.at) == ("invalid_body", "/body/knowledge_view/extra_field")

    bad_page = json.loads(json.dumps(req))
    bad_page["body"]["knowledge_view"]["page"] = "team/" + ("a" * (SLUG_MAX_CHARS + 1))
    with pytest.raises(FrameRefused) as err2:
        fixtures.verify(fixtures.resign(bad_page), bad_page)
    assert (err2.value.code, err2.value.at) == ("invalid_body", "/body/knowledge_view/page")

    bad_blocks = json.loads(json.dumps(req))
    bad_blocks["body"]["knowledge_view"]["blocks_in_view"] = [
        {"id": f"b-{i}", "label": f"Block {i}"} for i in range(KNOWLEDGE_VIEW_MAX_BLOCKS + 1)
    ]
    with pytest.raises(FrameRefused) as err3:
        fixtures.verify(fixtures.resign(bad_blocks), bad_blocks)
    assert (err3.value.code, err3.value.at) == ("invalid_body", "/body/knowledge_view/blocks_in_view")


def test_parse_encode_and_decode_knowledge_view_round_trip_and_canonicalization() -> None:
    full = parse_knowledge_view(_valid_view_dict())
    assert full.space is KnowledgeSpace.TEAM
    assert full.slug == "release-process"
    assert full.revision == 7
    assert full.section_pinned is True
    assert len(full.blocks_in_view) == 2
    assert full.selection is not None and full.selection.block_id == "b-canary-2"

    encoded = encode_knowledge_view(full)
    assert encoded == _valid_view_dict()
    assert decode_knowledge_view(encoded) == full

    # Default values omit optional keys so canonical encoding stays idempotent.
    minimal = parse_knowledge_view({"page": "personal/a", "revision": 1, "section_pinned": False, "blocks_in_view": []})
    assert minimal.space is KnowledgeSpace.PERSONAL
    assert minimal.slug == "a"
    assert encode_knowledge_view(minimal) == {"page": "personal/a", "revision": 1}
    assert decode_knowledge_view({"page": "personal/a", "revision": 1}) == minimal

    # Max-length slug (80 chars) is accepted.
    max_slug = "team/" + ("a" * SLUG_MAX_CHARS)
    assert parse_knowledge_view({"page": max_slug, "revision": 1}).slug == "a" * SLUG_MAX_CHARS

    # Re-parsing a KnowledgeView instance works cleanly.
    assert parse_knowledge_view(full) == full


@pytest.mark.parametrize(
    ("raw", "expected_fragment"),
    [
        ("not-a-dict", "must be a JSON object"),
        (["team/ops"], "must be a JSON object"),
        ({"revision": 1}, "missing required field: page"),
        ({"page": "team/ops"}, "missing required field: revision"),
        ({"page": "other/ops", "revision": 1}, "'team/<slug>' or 'personal/<slug>'"),
        ({"page": "team/" + ("a" * (SLUG_MAX_CHARS + 1)), "revision": 1}, "at most 80 characters"),
        ({"page": "team/ops", "revision": True}, "whole number"),
        ({"page": "team/ops", "revision": 0}, "between 1 and"),
        ({"page": "team/ops", "revision": 1_000_000_001}, "between 1 and"),
        ({"page": "team/ops", "revision": 1, "unknown_key": 1}, "unsupported field: unknown_key"),
        ({"page": "team/ops", "revision": 1, "section_pinned": "yes"}, "true or false"),
        ({"page": "team/ops", "revision": 1, "section_slug": "Bad Slug"}, "Section slug"),
        ({"page": "team/ops", "revision": 1, "blocks_in_view": "bad"}, "must be a list"),
        (
            {
                "page": "team/ops",
                "revision": 1,
                "blocks_in_view": [{"id": f"b-{i}", "label": "ok"} for i in range(KNOWLEDGE_VIEW_MAX_BLOCKS + 1)],
            },
            "limit 20",
        ),
        (
            {
                "page": "team/ops",
                "revision": 1,
                "blocks_in_view": [{"id": "b-1", "label": "ok", "extra": 1}],
            },
            "unsupported field",
        ),
        (
            {
                "page": "team/ops",
                "revision": 1,
                "selection": {
                    "text": "x" * (KNOWLEDGE_VIEW_SELECTION_MAX_CHARS + 1),
                    "char_count": KNOWLEDGE_VIEW_SELECTION_MAX_CHARS + 1,
                    "shortened": True,
                },
            },
            "limit 4000",
        ),
        (
            {
                "page": "team/ops",
                "revision": 1,
                "selection": {"text": "hello world", "char_count": 3, "shortened": False},
            },
            "cannot be smaller than the selected text",
        ),
        (
            {
                "page": "team/ops",
                "revision": 1,
                "selection": {"text": "hello", "char_count": True, "shortened": False},
            },
            "whole number",
        ),
        (
            {
                "page": "team/ops",
                "revision": 1,
                "selection": {"text": "hello", "char_count": 5, "shortened": "no"},
            },
            "true or false",
        ),
        (
            {"page": "team/ops", "revision": 1, "title": "Bad \ud800 surrogate"},
            "invalid character sequence",
        ),
        (
            {
                "page": "team/ops",
                "revision": 1,
                "selection": {"text": "Bad \udfff surrogate", "char_count": 15, "shortened": False},
            },
            "invalid character sequence",
        ),
    ],
)
def test_parse_knowledge_view_refuses_invalid_inputs_plainly(raw: Any, expected_fragment: str) -> None:
    with pytest.raises(KnowledgeViewValidationError, match=expected_fragment):
        parse_knowledge_view(raw)
    assert encode_knowledge_view(raw) is None
    assert decode_knowledge_view(raw) is None


def test_encode_and_decode_handle_none_cleanly() -> None:
    assert encode_knowledge_view(None) is None
    assert decode_knowledge_view(None) is None
    model = KnowledgeView(
        page="team/ops",
        revision=2,
        blocks_in_view=[KnowledgeViewBlock(id="b-1", label="Intro")],
        selection=KnowledgeViewSelection(text="Intro", char_count=5, shortened=False),
    )
    assert decode_knowledge_view(encode_knowledge_view(model)) == model
