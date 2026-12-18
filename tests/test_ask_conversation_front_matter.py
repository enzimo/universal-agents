"""Unit tests for ``visual_language.ask_conversation`` front-matter schema, budget, and serialization."""

from __future__ import annotations

import pytest

from knowledge_base.text import link_targets, written_links
from ua_kernel.knowledge.vocabulary import KnowledgeSpace
from visual_language.ask_conversation import (
    ASK_CONVERSATION_MAX_FRONT_MATTER_BYTES,
    ASK_CONVERSATION_MAX_PAGES,
    ASK_CONVERSATION_MAX_PROPOSALS,
    AskConversationLastPage,
    AskConversationMeta,
    AskConversationProposal,
    AskConversationValidationError,
    ask_conversation_part_slug,
    fit_ask_conversation_meta,
    is_saved_ask_conversation_body,
    render_ask_conversation_front_matter,
    resolve_ask_conversation_lenient,
    validate_ask_conversation_front_matter,
    validate_ask_conversation_slug,
)
from visual_language.yaml_subset import utf8_byte_length


def _sample_meta(**overrides) -> AskConversationMeta:
    base = dict(
        thread_id="a1b2c3d4e5f6",
        conversation_id="conv_01",
        started_at="2026-12-17T21:00:00Z",
        ended_at="2026-12-17T21:12:00Z",
        message_count=4,
        thread_name="Ask · Knowledge · Release process",
        last_page=AskConversationLastPage(
            link="[[team/release-process]]",
            revision=7,
            title="Release Process",
        ),
        pages=("[[team/release-process]]", "[[personal/notes]]"),
        proposals=(
            AskConversationProposal(
                id="kb_contrib_123",
                page="[[team/release-process]]",
                title="Clarify rollback checklist",
            ),
        ),
    )
    base.update(overrides)
    return AskConversationMeta(**base)


def test_round_trip_valid_meta_and_links_counted() -> None:
    meta = _sample_meta()
    front_matter = render_ask_conversation_front_matter(meta)
    page_body = f"{front_matter}## You · 2026-12-17 21:00 UTC\n\nHow do we roll back?\n"

    assert is_saved_ask_conversation_body(page_body)
    parsed = validate_ask_conversation_front_matter(page_body)
    assert parsed == meta
    assert resolve_ask_conversation_lenient(page_body) == meta
    assert parsed.to_summary_dict() == {
        "started_at": "2026-12-17T21:00:00Z",
        "ended_at": "2026-12-17T21:12:00Z",
        "message_count": 4,
        "last_page_title": "Release Process",
    }

    # Links in front matter keep counting as links (existing invariant).
    targets = link_targets(KnowledgeSpace.PERSONAL, page_body)
    assert (KnowledgeSpace.TEAM, "release-process") in targets
    assert (KnowledgeSpace.PERSONAL, "notes") in targets
    assert any(written == "team/release-process" for written, _ in written_links(page_body))


def test_serializer_round_trip_with_yaml_special_characters() -> None:
    tricky_title = """- [Deploy]: "quoted" 'single' #hash ]] {braces}, \\slash"""
    tricky_thread = """[Ask] #1: "Can we use - dashes & ]]?" 'yes'"""
    meta = _sample_meta(
        thread_name=tricky_thread,
        last_page=AskConversationLastPage(
            link="[[team/release-process]]",
            revision=2,
            title=tricky_title,
        ),
        proposals=(
            AskConversationProposal(
                id="kb_contrib_99",
                page="[[team/release-process]]",
                title=tricky_title,
            ),
        ),
    )
    rendered = render_ask_conversation_front_matter(meta)
    reparsed = validate_ask_conversation_front_matter(rendered + "Body text.\n")
    assert reparsed == meta
    assert reparsed.thread_name == tricky_thread
    assert reparsed.last_page is not None and reparsed.last_page.title == tricky_title
    assert reparsed.proposals[0].title == tricky_title


def test_fit_meta_caps_150_pages_60_proposals_and_40_parts_under_budget() -> None:
    many_pages = tuple(f"[[team/very-long-page-slug-number-{i:03d}-documentation]]" for i in range(150))
    many_proposals = tuple(
        AskConversationProposal(
            id=f"kb_contrib_{i:03d}",
            page=f"[[team/very-long-page-slug-number-{i:03d}-documentation]]",
            title=f"Update section {i} with detailed operational rollback procedures",
        )
        for i in range(60)
    )
    meta = _sample_meta(
        pages=many_pages,
        proposals=many_proposals,
        part=20,
        part_count=40,
        previous_part="[[personal/ask-20261217-2100-a1b2c3d4-part-19]]",
        next_part="[[personal/ask-20261217-2100-a1b2c3d4-part-21]]",
    )

    fitted = fit_ask_conversation_meta(meta)
    assert len(fitted.pages) <= ASK_CONVERSATION_MAX_PAGES
    assert len(fitted.proposals) <= ASK_CONVERSATION_MAX_PROPOSALS
    assert len(fitted.pages) + fitted.pages_omitted == 150
    assert len(fitted.proposals) + fitted.proposals_omitted == 60
    assert fitted.part == 20 and fitted.part_count == 40

    rendered = render_ask_conversation_front_matter(fitted)
    assert utf8_byte_length(rendered) <= ASK_CONVERSATION_MAX_FRONT_MATTER_BYTES + 16
    assert validate_ask_conversation_front_matter(rendered + "Content.\n") == fitted


def test_fit_meta_handles_tight_budget_for_minimum_max_body_chars() -> None:
    meta = _sample_meta(
        thread_name="Ask · Knowledge · " + "Long Topic Name " * 5,
        last_page=AskConversationLastPage(
            link="[[team/release-process]]",
            revision=12,
            title="Very Long Page Title About Operational Procedures And Rollbacks",
        ),
        pages=tuple(f"[[team/page-{i}]]" for i in range(15)),
        proposals=tuple(
            AskConversationProposal(id=f"kb_contrib_{i}", page=f"[[team/page-{i}]]", title=f"Proposal {i}")
            for i in range(8)
        ),
        part=2,
        part_count=5,
        previous_part="[[personal/ask-20261217-2100-a1b2c3d4]]",
        next_part="[[personal/ask-20261217-2100-a1b2c3d4-part-3]]",
    )
    # Fits comfortably inside a 500-byte front-matter budget (leaving >= 480 chars when max_body_chars=1000).
    fitted = fit_ask_conversation_meta(meta, max_bytes=500)
    rendered = render_ask_conversation_front_matter(fitted, max_bytes=500)
    assert utf8_byte_length(rendered) <= 520
    reparsed = validate_ask_conversation_front_matter(rendered + "Hello.\n", max_bytes=500)
    assert reparsed == fitted
    assert reparsed.pages_omitted == 15 - len(reparsed.pages)
    assert reparsed.proposals_omitted == 8 - len(reparsed.proposals)

    # Even with maximum 80-character slugs for last_page, previous_part, and next_part, fits within 650 bytes.
    max_slug = "a" * 80
    long_slug_meta = _sample_meta(
        last_page=AskConversationLastPage(link=f"[[team/{max_slug}]]", revision=3, title="T" * 120),
        pages=tuple(f"[[team/p-{i}]]" for i in range(10)),
        part=2,
        part_count=5,
        previous_part=f"[[personal/{max_slug}]]",
        next_part=f"[[personal/{max_slug}]]",
    )
    fitted_long = fit_ask_conversation_meta(long_slug_meta, max_bytes=650)
    rendered_long = render_ask_conversation_front_matter(fitted_long, max_bytes=650)
    assert utf8_byte_length(rendered_long) <= 670
    assert validate_ask_conversation_front_matter(rendered_long + "Hello.\n", max_bytes=650) == fitted_long


@pytest.mark.parametrize(
    "body",
    [
        "---\nask_conversation:\n  thread_id: &a abc123\n  x: *a\n---\nBody\n",
        "---\nask_conversation:\n  thread_id: abc123\n  thread_id: def456\n---\nBody\n",
        "---\nask_conversation: !custom foo\n---\nBody\n",
        "---\n{ask_conversation: {thread_id: abc123}}\n---\nBody\n",
        "---\n? ask_conversation\n: {thread_id: abc123}\n---\nBody\n",
        "---\nask_conversation:\n  bad: \x07bell\n---\nBody\n",
    ],
)
def test_is_saved_ask_conversation_body_detects_malformed_and_unreadable_blocks(body: str) -> None:
    assert is_saved_ask_conversation_body(body) is True
    with pytest.raises(AskConversationValidationError):
        validate_ask_conversation_front_matter(body)


def test_is_saved_ask_conversation_body_ignores_ordinary_pages_and_prose() -> None:
    assert is_saved_ask_conversation_body("# Heading\n\nask_conversation: not front matter\n") is False
    assert is_saved_ask_conversation_body("---\ndesign:\n  style: studio\n---\n\nBody.\n") is False
    assert resolve_ask_conversation_lenient("# Plain page") is None


@pytest.mark.parametrize(
    ("overrides", "expected_fragment"),
    [
        ({"thread_id": "BAD ID!"}, "thread_id"),
        ({"started_at": "2026-12-17T21:15:00Z", "ended_at": "2026-12-17T21:00:00Z"}, "earlier than started_at"),
        ({"started_at": "2026-12-17T21:00:00"}, "timezone"),
        ({"message_count": 0}, "at least 1"),
        ({"part": 1, "part_count": None}, "both part and part_count"),
        ({"part": 2, "part_count": 2}, "previous_part"),
        ({"part": 1, "part_count": 2}, "next_part"),
        (
            {"part": 1, "part_count": 2, "previous_part": "[[personal/p0]]", "next_part": "[[personal/p2]]"},
            "must not include previous_part",
        ),
        (
            {"part": 2, "part_count": 2, "previous_part": "[[team/not-personal]]"},
            "[[personal/<slug>]]",
        ),
        (
            {"part": 2, "part_count": 2, "previous_part": "[[personal/p1]]", "next_part": "[[personal/p3]]"},
            "must not include next_part",
        ),
    ],
)
def test_validation_refuses_invalid_fields_and_part_invariants(overrides: dict, expected_fragment: str) -> None:
    meta = _sample_meta(**overrides)
    with pytest.raises(AskConversationValidationError, match=expected_fragment.replace("[", r"\[").replace("]", r"\]")):
        render_ask_conversation_front_matter(meta)


def test_validation_refuses_extra_top_level_key_and_unknown_nested_key() -> None:
    with_design = (
        "---\n"
        "design:\n  style: studio\n"
        "ask_conversation:\n"
        '  thread_id: "a1b2c3d4"\n'
        '  started_at: "2026-12-17T21:00:00Z"\n'
        '  ended_at: "2026-12-17T21:05:00Z"\n'
        "  message_count: 2\n"
        '  thread_name: "Ask"\n'
        "---\n\nBody.\n"
    )
    with pytest.raises(AskConversationValidationError, match="only contain"):
        validate_ask_conversation_front_matter(with_design)

    unknown_nested = (
        "---\n"
        "ask_conversation:\n"
        '  thread_id: "a1b2c3d4"\n'
        '  started_at: "2026-12-17T21:00:00Z"\n'
        '  ended_at: "2026-12-17T21:05:00Z"\n'
        "  message_count: 2\n"
        '  thread_name: "Ask"\n'
        '  sneaky: "value"\n'
        "---\n\nBody.\n"
    )
    with pytest.raises(AskConversationValidationError, match="Unknown ask_conversation"):
        validate_ask_conversation_front_matter(unknown_nested)


def test_fit_normalizes_long_and_unclean_text_fields_before_render() -> None:
    """C19: fit_ask_conversation_meta must sanitize control chars and cap every text field so render succeeds."""
    meta = _sample_meta(
        thread_name="Ask\t·\ufeff " + ("Thread Name " * 20),  # > 120 chars with tab & BOM
        last_page=AskConversationLastPage(
            link="[[team/release-process]]",
            revision=4,
            title="Release\t\ufeff " + ("Guide " * 45),  # > 240 chars with tab & BOM
        ),
        proposals=(
            AskConversationProposal(
                id="kb_contrib_1",
                page="[[team/release-process]]",
                title="Proposal\t\ufeff " + ("Details " * 130),  # > 1000 chars with tab & BOM
            ),
        ),
    )

    fitted = fit_ask_conversation_meta(meta)
    rendered = render_ask_conversation_front_matter(fitted)
    reparsed = validate_ask_conversation_front_matter(rendered + "Body.\n")
    assert reparsed == fitted
    assert len(reparsed.thread_name) <= 120
    assert "\t" not in reparsed.thread_name and "\ufeff" not in reparsed.thread_name
    assert reparsed.last_page is not None
    assert len(reparsed.last_page.title) <= 160
    assert "\t" not in reparsed.last_page.title and "\ufeff" not in reparsed.last_page.title
    assert len(reparsed.proposals) == 1
    assert len(reparsed.proposals[0].title) <= 160
    assert "\t" not in reparsed.proposals[0].title and "\ufeff" not in reparsed.proposals[0].title


def test_part_slug_helper_and_slug_validation_enforce_part_and_neighbor_links() -> None:
    """C17: single source of truth for part slugs and neighbor links."""
    base = "ask-20261217-2100-abc123"
    assert ask_conversation_part_slug(base) == base
    assert ask_conversation_part_slug(base, 1) == base
    assert ask_conversation_part_slug(base, 2) == f"{base}-part-2"
    assert ask_conversation_part_slug(base, 3) == f"{base}-part-3"

    with pytest.raises(AskConversationValidationError):
        ask_conversation_part_slug(f"{base}-part-1", 1)

    p1_meta = _sample_meta(part=1, part_count=3, next_part=f"[[personal/{base}-part-2]]")
    p2_meta = _sample_meta(
        part=2,
        part_count=3,
        previous_part=f"[[personal/{base}]]",
        next_part=f"[[personal/{base}-part-3]]",
    )
    p3_meta = _sample_meta(part=3, part_count=3, previous_part=f"[[personal/{base}-part-2]]")
    assert validate_ask_conversation_slug(base, p1_meta) == base
    assert validate_ask_conversation_slug(f"{base}-part-2", p2_meta) == base
    assert validate_ask_conversation_slug(f"{base}-part-3", p3_meta) == base

    # Part 1 cannot use -part-1.
    with pytest.raises(AskConversationValidationError, match="without '-part-<number>'"):
        validate_ask_conversation_slug(f"{base}-part-1", p1_meta)

    # Part 2 cannot use an unrelated slug.
    with pytest.raises(AskConversationValidationError, match="ending in '-part-2'"):
        validate_ask_conversation_slug("ask-odd-slug", p2_meta)

    # Neighbor link mismatch is refused.
    bad_next = _sample_meta(part=1, part_count=2, next_part="[[personal/ask-wrong-part-2]]")
    with pytest.raises(AskConversationValidationError, match="next_part"):
        validate_ask_conversation_slug(base, bad_next)
    bad_prev = _sample_meta(part=2, part_count=2, previous_part="[[personal/ask-wrong]]")
    with pytest.raises(AskConversationValidationError, match="previous_part"):
        validate_ask_conversation_slug(f"{base}-part-2", bad_prev)


def test_validator_enforces_wire_timestamp_and_safe_integer_bounds() -> None:
    """C23: reject lowercase 'z', pre-1970 timestamps, and integers above 2^53 - 1."""
    base_body = render_ask_conversation_front_matter(_sample_meta()) + "Body.\n"

    # Lowercase trailing 'z' is refused so stored timestamps never fail wire formatting.
    lowercase_z = base_body.replace('"2026-12-17T21:00:00Z"', '"2026-12-17T21:00:00z"')
    with pytest.raises(AskConversationValidationError, match="ISO-8601 UTC timestamp"):
        validate_ask_conversation_front_matter(lowercase_z)
    assert resolve_ask_conversation_lenient(lowercase_z) is None

    # Pre-1970 UTC timestamp (direct or shifted by offset) is refused to match common.schema.json.
    pre_epoch = base_body.replace('"2026-12-17T21:00:00Z"', '"1969-12-31T23:59:59Z"')
    with pytest.raises(AskConversationValidationError, match="between 1970 and 9999"):
        validate_ask_conversation_front_matter(pre_epoch)

    shifted_pre_epoch = base_body.replace('"2026-12-17T21:00:00Z"', '"1970-01-01T00:30:00+02:00"')
    with pytest.raises(AskConversationValidationError, match="between 1970 and 9999"):
        validate_ask_conversation_front_matter(shifted_pre_epoch)

    # Whole numbers above 2^53 - 1 (9007199254740991) are refused to match ask_conversation_summary.
    huge_count = base_body.replace("message_count: 4", "message_count: 9007199254740992")
    with pytest.raises(AskConversationValidationError, match="9007199254740991"):
        validate_ask_conversation_front_matter(huge_count)

    huge_rev = base_body.replace("revision: 7", "revision: 9007199254740992")
    with pytest.raises(AskConversationValidationError, match="9007199254740991"):
        validate_ask_conversation_front_matter(huge_rev)

    # Boundary values (1970-01-01T00:00:00Z and 9007199254740991) are accepted.
    max_safe = (
        base_body.replace('"2026-12-17T21:00:00Z"', '"1970-01-01T00:00:00Z"')
        .replace("message_count: 4", "message_count: 9007199254740991")
    )
    parsed = validate_ask_conversation_front_matter(max_safe)
    assert parsed.started_at == "1970-01-01T00:00:00Z"
    assert parsed.message_count == 9007199254740991
