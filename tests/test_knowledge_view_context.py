"""Protocol 1.4 knowledge_view contract, schema parity, and validator tests (A4, C12)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import MISSING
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
from custom_messages.contracts.task_v1 import Task, TaskQuery, TaskSteering
from custom_messages.enums import MessageMetaType, TaskSteeringType
from custom_messages.wire import kinds, models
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
    assert block["label"]["maxLength"] == KNOWLEDGE_VIEW_BLOCK_LABEL_MAX_CHARS == 80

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

    timeout_steer = fixtures.example_frame("task.steer", "guidance-timeout-with-knowledge-view")
    v_timeout = fixtures.verify(json.dumps(timeout_steer).encode(), timeout_steer)
    assert v_timeout.body is not None
    assert v_timeout.body.action.source == "person_after_timeout"
    assert v_timeout.body.action.knowledge_view.selection.text == "error rate exceeds 1%"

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

    bad_count = json.loads(json.dumps(req))
    bad_count["body"]["knowledge_view"]["selection"]["char_count"] = 5
    with pytest.raises(FrameRefused) as err4:
        fixtures.verify(fixtures.resign(bad_count), bad_count)
    assert (err4.value.code, err4.value.at) == ("invalid_body", "/body/knowledge_view/selection/char_count")


def test_protocol_14_wire_enforces_knowledge_view_sender_and_origin_rules() -> None:
    """C36: wire verification refuses knowledge_view on delegations, agent answers, and non-team_services steers."""

    kv = {"page": "team/release-process", "revision": 7}

    delegation = json.loads(json.dumps(fixtures.example_frame("task.request", "delegation")))
    delegation["body"]["knowledge_view"] = kv
    with pytest.raises(FrameRefused) as err_del:
        fixtures.verify(fixtures.resign(delegation), delegation)
    assert (err_del.value.code, err_del.value.at) == ("invalid_body", "/body/knowledge_view")

    peer_answer = json.loads(json.dumps(fixtures.example_frame("task.answer", "peer")))
    peer_answer["body"]["knowledge_view"] = kv
    with pytest.raises(FrameRefused) as err_ans:
        fixtures.verify(fixtures.resign(peer_answer), peer_answer)
    assert (err_ans.value.code, err_ans.value.at) == ("invalid_body", "/body/knowledge_view")

    lead_steer = json.loads(json.dumps(fixtures.example_frame("task.steer", "guidance")))
    lead_steer["body"]["action"]["knowledge_view"] = kv
    with pytest.raises(FrameRefused) as err_steer:
        fixtures.verify(fixtures.resign(lead_steer), lead_steer)
    assert (err_steer.value.code, err_steer.value.at) == ("invalid_body", "/body/action/knowledge_view")

    svc_lead_source = json.loads(json.dumps(fixtures.example_frame("task.steer", "guidance-with-knowledge-view")))
    svc_lead_source["body"]["action"]["source"] = "lead"
    with pytest.raises(FrameRefused) as err_src:
        fixtures.verify(fixtures.resign(svc_lead_source), svc_lead_source)
    assert (err_src.value.code, err_src.value.at) == ("invalid_body", "/body/action/knowledge_view")

    # C37: person_after_timeout from team_services is allowed (carries the person's message after hold expiry).
    svc_timeout_source = json.loads(json.dumps(fixtures.example_frame("task.steer", "guidance-with-knowledge-view")))
    svc_timeout_source["body"]["action"]["source"] = "person_after_timeout"
    v_timeout_ok = fixtures.verify(fixtures.resign(svc_timeout_source), svc_timeout_source)
    assert v_timeout_ok.body is not None
    assert v_timeout_ok.body.action.source == "person_after_timeout"
    assert decode_knowledge_view(v_timeout_ok.body.action.knowledge_view) is not None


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
            {
                "page": "team/ops",
                "revision": 1,
                "blocks_in_view": ["not-an-object"],
            },
            "Each visible block must be an object with id and label",
        ),
        (
            {
                "page": "team/ops",
                "revision": 1,
                "selection": "not-an-object",
            },
            "Knowledge view selection must be an object",
        ),
        (
            {"page": "team/ops", "revision": 1, "title": "   "},
            "Knowledge page title cannot be empty",
        ),
        (
            {"page": "team/ops", "revision": 1, "section_heading": "   "},
            "Section heading cannot be empty",
        ),
        (
            {
                "page": "team/ops",
                "revision": 1,
                "blocks_in_view": [{"id": "b-1", "label": "   "}],
            },
            "Block label cannot be empty",
        ),
        (
            {"page": "team/ops", "revision": 1, "title": "Line 1\nLine 2"},
            "cannot contain line breaks or control characters",
        ),
        (
            {"page": "team/ops", "revision": 1, "section_heading": "Head\r\nBreak"},
            "cannot contain line breaks or control characters",
        ),
        (
            {"page": "team/ops", "revision": 1, "section_heading": "Head\u2028Break"},
            "cannot contain line breaks or control characters",
        ),
        (
            {
                "page": "team/ops",
                "revision": 1,
                "blocks_in_view": [{"id": "b-1", "label": "Two\nLines"}],
            },
            "cannot contain line breaks or control characters",
        ),
        (
            {
                "page": "team/ops",
                "revision": 1,
                "blocks_in_view": [{"id": "b-1", "label": "x" * (KNOWLEDGE_VIEW_BLOCK_LABEL_MAX_CHARS + 1)}],
            },
            "limit 80",
        ),
        (
            {
                "page": "team/ops",
                "revision": 1,
                "selection": {"text": "a\x00b", "char_count": 3, "shortened": False},
            },
            "unsupported control characters",
        ),
        (
            {
                "page": "team/ops",
                "revision": 1,
                "selection": {"text": "a\x1b[31mb", "char_count": 7, "shortened": False},
            },
            "unsupported control characters",
        ),
        (
            {
                "page": "team/ops",
                "revision": 1,
                "selection": {"text": "a\x7fb", "char_count": 3, "shortened": False},
            },
            "unsupported control characters",
        ),
        (
            {
                "page": "team/ops",
                "revision": 1,
                "selection": {"text": "a\x85b", "char_count": 3, "shortened": False},
            },
            "unsupported control characters",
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
    with pytest.raises(KnowledgeViewValidationError, match=expected_fragment) as exc_info:
        parse_knowledge_view(raw)
    assert "KnowledgeViewBlock" not in str(exc_info.value)
    assert "KnowledgeViewSelection" not in str(exc_info.value)
    with pytest.raises(KnowledgeViewValidationError, match=expected_fragment):
        encode_knowledge_view(raw)
    with pytest.raises(KnowledgeViewValidationError, match=expected_fragment):
        decode_knowledge_view(raw)


def test_selection_allows_tabs_and_newlines_only() -> None:
    """C34: tabs, line feeds, and carriage returns are allowed inside selection text."""

    view = parse_knowledge_view(
        {
            "page": "team/ops",
            "revision": 3,
            "selection": {
                "text": "Line 1\n\tLine 2\r\nLine 3",
                "char_count": 22,
                "shortened": False,
            },
        }
    )
    assert view.selection is not None
    assert view.selection.text == "Line 1\n\tLine 2\r\nLine 3"


def test_encode_and_decode_accept_wire_models_and_never_silently_drop_errors() -> None:
    """C33: decode_knowledge_view and encode_knowledge_view accept wire models and raise on bad input."""

    assert encode_knowledge_view(None) is None
    assert decode_knowledge_view(None) is None

    # Wire model instances from VerifiedFrame.body decode identically to their mapping.
    req = fixtures.example_frame("task.request", "for-person-with-knowledge-view")
    verified = fixtures.verify(json.dumps(req).encode(), req)
    assert verified.body is not None
    wire_kv = verified.body.knowledge_view
    assert isinstance(wire_kv, models.KnowledgeView)
    from_wire = decode_knowledge_view(wire_kv)
    from_mapping = decode_knowledge_view(req["body"]["knowledge_view"])
    assert from_wire == from_mapping
    assert encode_knowledge_view(wire_kv) == encode_knowledge_view(from_mapping)

    # Minimal wire model with MISSING optional fields also decodes cleanly.
    minimal_wire = models.KnowledgeView.model_validate({"page": "team/ops", "revision": 2})
    assert decode_knowledge_view(minimal_wire) == KnowledgeView(page="team/ops", revision=2)
    assert encode_knowledge_view(minimal_wire) == {"page": "team/ops", "revision": 2}

    # Wire model with char_count < len(text) is refused at decode/encode, never dropped.
    bad_wire = models.KnowledgeView.model_validate(
        {
            "page": "team/ops",
            "revision": 2,
            "selection": {"text": "longer than three", "char_count": 3, "shortened": False},
        }
    )
    with pytest.raises(KnowledgeViewValidationError, match="cannot be smaller than the selected text"):
        decode_knowledge_view(bad_wire)
    with pytest.raises(KnowledgeViewValidationError, match="cannot be smaller than the selected text"):
        encode_knowledge_view(bad_wire)

    # Unsupported types including pydantic.MISSING raise instead of returning None.
    for bad_input in ("team/x", 42, MISSING):
        with pytest.raises(KnowledgeViewValidationError):
            decode_knowledge_view(bad_input)
        with pytest.raises(KnowledgeViewValidationError):
            encode_knowledge_view(bad_input)

    model = KnowledgeView(
        page="team/ops",
        revision=2,
        blocks_in_view=[KnowledgeViewBlock(id="b-1", label="Intro")],
        selection=KnowledgeViewSelection(text="Intro", char_count=5, shortened=False),
    )
    assert decode_knowledge_view(encode_knowledge_view(model)) == model


def test_task_query_and_steering_models_carry_optional_knowledge_view() -> None:
    """Lead ruling Choice A: Task, TaskQuery, and TaskSteering accept optional knowledge_view."""

    view = parse_knowledge_view(_valid_view_dict())

    # Omitted knowledge_view defaults to None for older stored JSON.
    old_task = Task.model_validate(
        {"task_id": "t-old", "task_type": MessageMetaType.REQUEST, "problem_statement": "Old request"}
    )
    assert old_task.knowledge_view is None
    old_query = TaskQuery.model_validate(
        {"query_type": MessageMetaType.RESPONSE, "message": "Old answer"}
    )
    assert old_query.knowledge_view is None
    old_steer = TaskSteering.model_validate(
        {
            "steering_type": TaskSteeringType.PROACTIVE_GUIDANCE,
            "target_task_id": "t-old",
            "guidance_text": "Old steer",
        }
    )
    assert old_steer.knowledge_view is None

    # Present knowledge_view round-trips cleanly through JSON.
    task = Task(
        task_id="t-1",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Explain rollback",
        knowledge_view=view,
    )
    assert Task.model_validate_json(task.model_dump_json()).knowledge_view == view

    query = TaskQuery(
        query_type=MessageMetaType.RESPONSE,
        message="Update this section",
        knowledge_view=view,
    )
    assert TaskQuery.model_validate_json(query.model_dump_json()).knowledge_view == view

    steer = TaskSteering(
        steering_type=TaskSteeringType.PROACTIVE_GUIDANCE,
        target_task_id="t-1",
        guidance_text="Check the threshold",
        knowledge_view=view,
    )
    assert TaskSteering.model_validate_json(steer.model_dump_json()).knowledge_view == view


def test_agent_decoders_decode_knowledge_view_and_enforce_origin_and_sender_guards() -> None:
    """A4 + CG-4: agent decoders restore knowledge_view on person_request / gateway answer and block leaks."""

    from dataclasses import replace

    from assistant_gateway.protocol1_work import build_task_answer_body, build_task_request_body
    from custom_agents.protocol1_work import (
        TaskRequestBindingError,
        decode_task_answer_envelope,
        decode_task_request_envelope,
    )

    # 1. Inline task.request from gateway decodes knowledge_view onto Task.
    req = fixtures.example_frame("task.request", "for-person-with-knowledge-view")
    v_req = fixtures.verify(json.dumps(req).encode(), req)
    decoded_req = decode_task_request_envelope(
        v_req,
        receiver_agent_id="lead",
        person_resolver=lambda _pref: "user_alice",
    )
    assert isinstance(decoded_req.envelope.msg_content, Task)
    assert decoded_req.envelope.msg_content.knowledge_view == decode_knowledge_view(req["body"]["knowledge_view"])

    # 2. knowledge_view_override restores the view from an offloaded work.root_request blob on person_request.
    req_no_inline = json.loads(json.dumps(req))
    del req_no_inline["body"]["knowledge_view"]
    v_req_no_inline = fixtures.verify(fixtures.resign(req_no_inline), req_no_inline)
    override_view = _valid_view_dict()
    decoded_override = decode_task_request_envelope(
        v_req_no_inline,
        receiver_agent_id="lead",
        person_resolver=lambda _pref: "user_alice",
        knowledge_view_override=override_view,
    )
    assert isinstance(decoded_override.envelope.msg_content, Task)
    assert decoded_override.envelope.msg_content.knowledge_view == parse_knowledge_view(override_view)

    # 3. CG-4: delegation ignores knowledge_view_override and refuses inline body.knowledge_view.
    del_frame = fixtures.example_frame("task.request", "delegation")
    v_del = fixtures.verify(json.dumps(del_frame).encode(), del_frame)
    decoded_del = decode_task_request_envelope(
        v_del,
        receiver_agent_id="researcher-2",
        person_resolver=lambda _pref: "user_alice",
        knowledge_view_override=override_view,
    )
    assert isinstance(decoded_del.envelope.msg_content, Task)
    assert decoded_del.envelope.msg_content.knowledge_view is None

    forged_del_body = v_del.body.model_copy(  # type: ignore[union-attr]
        update={"knowledge_view": models.KnowledgeView.model_validate({"page": "team/ops", "revision": 1})}
    )
    forged_v_del = replace(v_del, body=forged_del_body)
    with pytest.raises(TaskRequestBindingError, match="only when work.origin is person_request"):
        decode_task_request_envelope(
            forged_v_del,
            receiver_agent_id="researcher-2",
            person_resolver=lambda _pref: "user_alice",
        )

    # 4. Gateway task.answer decodes knowledge_view onto TaskQuery; non-gateway task.answer refuses it.
    ans = fixtures.example_frame("task.answer", "with-knowledge-view")
    v_ans = fixtures.verify(json.dumps(ans).encode(), ans)
    decoded_ans = decode_task_answer_envelope(
        v_ans,
        receiver_agent_id="lead",
        person_resolver=lambda _pref: "user_alice",
    )
    assert isinstance(decoded_ans.envelope.msg_content, TaskQuery)
    assert decoded_ans.envelope.msg_content.knowledge_view == decode_knowledge_view(ans["body"]["knowledge_view"])

    peer_ans = fixtures.example_frame("task.answer", "peer")
    v_peer_ans = fixtures.verify(json.dumps(peer_ans).encode(), peer_ans)
    forged_peer_body = v_peer_ans.body.model_copy(  # type: ignore[union-attr]
        update={"knowledge_view": models.KnowledgeView.model_validate({"page": "team/ops", "revision": 1})}
    )
    with pytest.raises(ValueError, match="only from a gateway host"):
        decode_task_answer_envelope(
            replace(v_peer_ans, body=forged_peer_body),
            receiver_agent_id="researcher-2",
            person_resolver=lambda _pref: "user_alice",
        )

    # 5. Gateway wire body builders attach knowledge_view on person_request/task.answer and refuse non-person origins.
    view = parse_knowledge_view(override_view)
    req_body = build_task_request_body(
        task_id="t-1",
        instructions="Explain this",
        delivery_ref="dr_1234567890abcdef",
        reply_edge="web",
        knowledge_view=view,
    )
    assert req_body["knowledge_view"] == encode_knowledge_view(view)
    with pytest.raises(ValueError, match="only when work.origin is person_request"):
        build_task_request_body(
            task_id="t-sched",
            instructions="Run cron",
            delivery_ref="dr_1234567890abcdef",
            reply_edge="web",
            delivery_mode="cron",
            knowledge_view=view,
        )
    ans_body = build_task_answer_body(
        question_id="q-1",
        task_id="t-1",
        text="Yes, update that paragraph.",
        knowledge_view=view,
    )
    assert ans_body["knowledge_view"] == encode_knowledge_view(view)
