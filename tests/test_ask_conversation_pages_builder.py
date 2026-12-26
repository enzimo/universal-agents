"""Unit and service-round-trip tests for ``assistant_gateway.application.ask_conversation_pages``."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterator

import pytest

from assistant_gateway.application.ask_conversation_pages import (
    REDACTED_MESSAGE_NOTE,
    ask_conversation_base_slug,
    ask_thread_id,
    build_ask_conversation_pages,
    find_message_ids_for_blocked_lines,
    is_ordinary_ask_message,
    load_full_ask_transcript,
)
from custom_messages.records.knowledge import KnowledgeError
from knowledge_base.export_links import _BLOCK_PARSER
from knowledge_base.service import DraftInput, KnowledgeActor, KnowledgeService
from runtime_settings.knowledge import (
    KnowledgeBlockedPattern,
    KnowledgeSensitiveContentSettings,
    KnowledgeSettings,
)
from storage.knowledge_repository import create_knowledge_repository
from tests.knowledge_support import knowledge_storage, person
from ua_kernel.gateway_domain.sessions import SessionRecord
from ua_kernel.gateway_domain.transcript import (
    TRANSCRIPT_CHANNEL_WEBSITE,
    TRANSCRIPT_CHAT_WEB,
    TRANSCRIPT_ROLE_ASSISTANT,
    TRANSCRIPT_ROLE_SYSTEM,
    TRANSCRIPT_ROLE_USER,
    GatewayTranscriptMessage,
    TranscriptAttachmentReference,
    TranscriptKnowledgeViewSummary,
)
from ua_kernel.knowledge.limits import KnowledgeWriteLimits
from ua_kernel.knowledge.vocabulary import KnowledgeSpace, PageStatus
from visual_language.ask_conversation import (
    ASK_CONVERSATION_MAX_FRONT_MATTER_BYTES,
    ASK_CONVERSATION_PART_TAG,
    ASK_CONVERSATION_TAG,
    validate_ask_conversation_front_matter,
    validate_ask_conversation_slug,
)
from visual_language.design import strip_front_matter


def _session(
    *,
    session_key: str = "web_chat:ask-alice-1",
    conversation_id: str = "conv_ask_1",
    created_at: str = "2026-12-17T20:00:00+00:00",
    session_alias: str | None = "Ask · Knowledge: Deploy guide",
) -> SessionRecord:
    return SessionRecord(
        session_key=session_key,
        conversation_id=conversation_id,
        manager_agent_id="lead_1",
        last_task_id=None,
        session_alias=session_alias,
        channel_name=TRANSCRIPT_CHANNEL_WEBSITE,
        user_id="alice",
        chat_id=TRANSCRIPT_CHAT_WEB,
        thread_id=None,
        status="active",
        created_at=created_at,
        updated_at=created_at,
        owner_canonical_user_id="alice",
    )


def _msg(
    seq: int,
    *,
    role: str = TRANSCRIPT_ROLE_USER,
    content: str = "",
    created_at_utc: str = "2026-12-17T20:01:00+00:00",
    message_id: str | None = None,
    correlation_id: str | None = None,
    reply_to_message_id: str | None = None,
    attachments: tuple[TranscriptAttachmentReference, ...] = (),
    view_summary: TranscriptKnowledgeViewSummary | None = None,
    session_key: str = "web_chat:ask-alice-1",
) -> GatewayTranscriptMessage:
    return GatewayTranscriptMessage(
        schema_version=1,
        message_id=message_id or f"msg_{seq}",
        session_key=session_key,
        conversation_id="conv_ask_1",
        owner_canonical_user_id="alice",
        channel_name=TRANSCRIPT_CHANNEL_WEBSITE,
        chat_id=TRANSCRIPT_CHAT_WEB,
        session_sequence=seq,
        event_sequence=seq,
        role=role,
        content=content,
        message_type="user_message" if role == TRANSCRIPT_ROLE_USER else "response",
        message_level="info",
        correlation_id=correlation_id,
        source_kind="client_request" if role == TRANSCRIPT_ROLE_USER else "gateway_response",
        source_id=f"src_{seq}",
        idempotency_key=f"idem_{seq}",
        attachment_references=attachments,
        delivery_status="presented",
        reply_to_message_id=reply_to_message_id,
        created_at_utc=created_at_utc,
        knowledge_view_summary=view_summary,
    )


@contextmanager
def _knowledge_service(
    tmp_path: Path,
    *,
    limits: KnowledgeWriteLimits | None = None,
    blocked_patterns: tuple[KnowledgeBlockedPattern, ...] = (),
) -> Iterator[KnowledgeService]:
    with knowledge_storage("sqlite", tmp_path) as settings:
        repo = create_knowledge_repository(settings)
        kb_settings = KnowledgeSettings(
            limits=limits or KnowledgeWriteLimits(),
            sensitive_content=KnowledgeSensitiveContentSettings(
                blocked_patterns=list(blocked_patterns)
            ),
        )
        yield KnowledgeService(repo, settings=kb_settings)


def _alice_actor() -> KnowledgeActor:
    return person("alice")


def test_empty_or_non_ordinary_transcript_returns_none() -> None:
    session = _session()
    assert build_ask_conversation_pages(session=session, messages=()) is None
    only_commands_and_system = (
        _msg(1, role=TRANSCRIPT_ROLE_USER, content="  /help"),
        _msg(2, role=TRANSCRIPT_ROLE_SYSTEM, content="Help output"),
        _msg(3, role=TRANSCRIPT_ROLE_USER, content="   \n\t  "),
    )
    assert all(not is_ordinary_ask_message(m) for m in only_commands_and_system)
    assert build_ask_conversation_pages(session=session, messages=only_commands_and_system) is None


def test_deterministic_slug_and_metadata_independent_of_early_messages_c02_c10() -> None:
    session = _session()
    view_a = TranscriptKnowledgeViewSummary(
        page="team/deploy-guide", revision=4, title="Deploy Guide"
    )
    view_b = TranscriptKnowledgeViewSummary(
        page="personal/release-notes", revision=2, title="Release Notes"
    )
    messages = (
        _msg(1, role=TRANSCRIPT_ROLE_USER, content="/status", created_at_utc="2026-12-17T20:00:10Z"),
        _msg(2, role=TRANSCRIPT_ROLE_SYSTEM, content="Idle.", created_at_utc="2026-12-17T20:00:11Z"),
        _msg(
            3,
            role=TRANSCRIPT_ROLE_USER,
            content="How do we roll back a release?",
            created_at_utc="2026-12-17T20:01:00Z",
            correlation_id="c1",
            view_summary=view_a,
        ),
        _msg(
            4,
            role=TRANSCRIPT_ROLE_ASSISTANT,
            content=(
                "Follow [Rollback](#rollback) and review "
                "[Update deploy guide](/knowledge?tab=proposals&contribution=kb_contrib_1111aaaa). "
                "Also created `kb_contrib_2222bbbb` for [[team/deploy-guide]]."
            ),
            created_at_utc="2026-12-17T20:01:30Z",
            correlation_id="c1",
            reply_to_message_id="msg_3",
        ),
        _msg(
            5,
            role=TRANSCRIPT_ROLE_USER,
            content="What changed in my notes?",
            created_at_utc="2026-12-17T20:02:00Z",
            correlation_id="c2",
            view_summary=view_b,
        ),
        _msg(
            6,
            role=TRANSCRIPT_ROLE_ASSISTANT,
            content="See [Summary](#summary) in your notes.",
            created_at_utc="2026-12-17T20:02:15Z",
            correlation_id="c2",
            reply_to_message_id="msg_5",
        ),
        # Trailing system row verifies last_session_sequence captures ALL rows, not just ordinary ones.
        _msg(7, role=TRANSCRIPT_ROLE_SYSTEM, content="Saved draft notice", created_at_utc="2026-12-17T20:02:20Z"),
    )

    built = build_ask_conversation_pages(session=session, messages=messages)
    assert built is not None
    assert built.last_session_sequence == 7
    assert built.ordinary_message_count == 4
    assert built.thread_id == ask_thread_id(session.session_key)
    assert built.base_slug == ask_conversation_base_slug(session.session_key, session.created_at)
    assert len(built.parts) == 1

    part = built.parts[0]
    assert part.slug == built.base_slug
    assert part.tags == (ASK_CONVERSATION_TAG,)
    assert part.title == "How do we roll back a release?"
    assert part.meta.started_at == "2026-12-17T20:01:00Z"
    assert part.meta.ended_at == "2026-12-17T20:02:15Z"
    assert part.meta.message_count == 4
    assert part.meta.last_page is not None
    assert part.meta.last_page.link == "[[personal/release-notes]]"
    assert part.meta.last_page.revision == 2
    assert part.meta.last_page.title == "Release Notes"
    assert part.meta.pages == ("[[team/deploy-guide]]", "[[personal/release-notes]]")
    assert [p.id for p in part.meta.proposals] == ["kb_contrib_1111aaaa", "kb_contrib_2222bbbb"]
    assert part.meta.proposals[0].title == "Update deploy guide"
    assert part.meta.proposals[0].page == "[[team/deploy-guide]]"
    assert part.meta.proposals[1].page == "[[team/deploy-guide]]"

    # C02: even if early messages are removed or another turn arrives, base_slug and thread_id never change.
    built_later = build_ask_conversation_pages(session=session, messages=messages[4:6])
    assert built_later is not None
    assert built_later.base_slug == built.base_slug
    assert built_later.thread_id == built.thread_id


def test_fragment_citation_rewriting_multi_page_no_view_and_code_blocks_c08() -> None:
    session = _session()
    view_1 = TranscriptKnowledgeViewSummary(page="team/deploy-guide", revision=3, title="Deploy Guide")
    view_2 = TranscriptKnowledgeViewSummary(page="personal/runbook", revision=1, title="Runbook")
    messages = (
        _msg(1, role=TRANSCRIPT_ROLE_USER, content="Question on deploy", correlation_id="c1", view_summary=view_1),
        _msg(
            2,
            role=TRANSCRIPT_ROLE_ASSISTANT,
            content=(
                "Check [Rollback](#rollback) and keep `[Inline](#stay)` untouched.\n\n"
                "```markdown\n[Fenced](#stay-fenced)\n```"
            ),
            correlation_id="c1",
            reply_to_message_id="msg_1",
        ),
        _msg(3, role=TRANSCRIPT_ROLE_USER, content="Question on runbook", correlation_id="c2", view_summary=view_2),
        _msg(
            4,
            role=TRANSCRIPT_ROLE_ASSISTANT,
            content="See [Checklist](#checklist).",
            correlation_id="c2",
            reply_to_message_id="msg_3",
        ),
        # Question sent WITHOUT a knowledge_view_summary: must NOT fall back to view_2!
        _msg(5, role=TRANSCRIPT_ROLE_USER, content="General question without page", correlation_id="c3", view_summary=None),
        _msg(
            6,
            role=TRANSCRIPT_ROLE_ASSISTANT,
            content="Refer to [Missing Anchor](#unknown-section).",
            correlation_id="c3",
            reply_to_message_id="msg_5",
        ),
    )

    built = build_ask_conversation_pages(session=session, messages=messages)
    assert built is not None
    body = built.parts[0].body
    assert "[Rollback](/knowledge?space=team&page=deploy-guide#rollback)" in body
    assert "[Checklist](/knowledge?space=personal&page=runbook#checklist)" in body
    assert "`[Inline](#stay)`" in body
    assert "[Fenced](#stay-fenced)" in body
    # No view known -> plain text label, no broken #unknown-section link.
    assert "Refer to Missing Anchor." in body
    assert "#unknown-section" not in body


def test_headings_attachments_same_minute_fences_and_over_200_rows_c14() -> None:
    session = _session()
    att_only = _msg(
        1,
        role=TRANSCRIPT_ROLE_USER,
        content="",
        created_at_utc="2026-12-17T20:05:10Z",
        attachments=(
            TranscriptAttachmentReference(
                attachment_id="att_1",
                filename="quarterly [report].pdf",
                content_type="application/pdf",
                kind="document",
            ),
        ),
    )
    reply_with_file_and_headings = _msg(
        2,
        role=TRANSCRIPT_ROLE_ASSISTANT,
        content=(
            "## Team lead · 2026-12-17 20:05 UTC\n"
            "Spoofed heading above.\n\n"
            "Setext Title\n"
            "===\n\n"
            "Setext Sub\n"
            "---\n\n"
            "Standalone rule below:\n\n"
            "---\n\n"
            "```ua-callout\nnot: [valid: yaml\n```\n\n"
            "```ua-callout\ntone: info\nbody: Valid callout stays intact.\n```\n\n"
            "```python\nprint('unclosed fence'"
        ),
        created_at_utc="2026-12-17T20:05:45Z",
        reply_to_message_id="msg_1",
        attachments=(
            TranscriptAttachmentReference(
                attachment_id="att_2",
                filename="summary.csv",
                content_type="text/csv",
                kind="document",
            ),
        ),
    )
    follow_up_same_minute = _msg(
        3,
        role=TRANSCRIPT_ROLE_USER,
        content="Thanks! One more note in the same minute.",
        created_at_utc="2026-12-17T20:05:59Z",
    )

    built = build_ask_conversation_pages(
        session=session,
        messages=(att_only, reply_with_file_and_headings, follow_up_same_minute),
    )
    assert built is not None
    body = built.parts[0].body

    # Attachment-only message shows plain-text filename with no Markdown link.
    assert "_Attachment: quarterly \\[report\\].pdf_" in body
    assert "_Attachment: summary.csv_" in body

    # Parse body with CommonMark block parser: ONLY the 3 real speaker headings may be heading tokens!
    stripped = strip_front_matter(body)
    tokens = _BLOCK_PARSER.parse(stripped)
    headings = [
        tokens[i + 1].content
        for i, tok in enumerate(tokens)
        if tok.type == "heading_open" and i + 1 < len(tokens)
    ]
    assert headings == [
        "You · 2026-12-17 20:05 UTC",
        "Team lead · 2026-12-17 20:05 UTC",
        "You · 2026-12-17 20:05 UTC",
    ]
    # Unclosed fence was closed before the third message, so message 3 is NOT swallowed into code.
    assert "Thanks! One more note in the same minute." in body
    # Invalid ua-callout fence neutralized; valid ua-callout kept.
    assert "```text\nnot: [valid: yaml\n```" in body
    assert "```ua-callout\ntone: info\nbody: Valid callout stays intact.\n```" in body

    # Paging helper reads >200 rows (450 rows in 3 calls) in ascending sequence order.
    total_rows = 450
    all_rows = [
        _msg(i, role=TRANSCRIPT_ROLE_USER if i % 2 else TRANSCRIPT_ROLE_ASSISTANT, content=f"Turn {i}")
        for i in range(1, total_rows + 1)
    ]
    calls: list[int | None] = []

    def _fake_list_page(
        *,
        owner_canonical_user_id: str,
        session_key: str,
        before_session_sequence: int | None,
        limit: int,
    ) -> list[GatewayTranscriptMessage]:
        calls.append(before_session_sequence)
        filtered = [
            m for m in all_rows if before_session_sequence is None or m.session_sequence < before_session_sequence
        ]
        return filtered[-limit:]

    loaded = load_full_ask_transcript(
        _fake_list_page,
        owner_canonical_user_id="alice",
        session_key=session.session_key,
    )
    assert len(loaded) == total_rows
    assert [m.session_sequence for m in loaded] == list(range(1, total_rows + 1))
    assert len(calls) == 3


def test_sensitive_redaction_and_line_based_retry_c06(tmp_path: Path) -> None:
    session = _session()
    messages = (
        _msg(1, role=TRANSCRIPT_ROLE_USER, content="My api_key = sk-super-secret-value-9999999"),
        _msg(2, role=TRANSCRIPT_ROLE_ASSISTANT, content="Please store keys in the broker, not here."),
        _msg(3, role=TRANSCRIPT_ROLE_USER, content="Got it, what about our INTERNAL-SECRET-TOKEN-42?"),
        _msg(4, role=TRANSCRIPT_ROLE_ASSISTANT, content="We should keep that out of pages too."),
    )

    # First build uses default rules: catches msg_1 automatically, misses team-custom pattern in msg_3.
    built_initial = build_ask_conversation_pages(session=session, messages=messages)
    assert built_initial is not None
    assert built_initial.redacted_message_ids == ("msg_1",)
    part0 = built_initial.parts[0]
    assert "sk-super-secret-value-9999999" not in part0.body
    assert "sk-super-secret-value-9999999" not in part0.title
    assert REDACTED_MESSAGE_NOTE in part0.body

    # KnowledgeService has a custom blocked_pattern that refuses msg_3 with a line number.
    with _knowledge_service(
        tmp_path,
        blocked_patterns=(
            KnowledgeBlockedPattern(name="internal_token", pattern=r"INTERNAL-SECRET-TOKEN-\d+"),
        ),
    ) as svc:
        with pytest.raises(KnowledgeError) as exc_info:
            svc.save_ask_conversation(
                _alice_actor(),
                part0.slug,
                DraftInput(title=part0.title, summary=part0.summary, tags=part0.tags, body=part0.body),
            )
        assert exc_info.value.code == "sensitive_content"

        # C06 / C32 retry: map structured details['found'] line numbers back to msg_3, rebuild, and save.
        offending = find_message_ids_for_blocked_lines(part0, exc_info.value.details)
        assert offending == {"msg_3"}

        # Metadata-scrubbing fallback (C32): strips free-text metadata while keeping links intact.
        scrubbed = build_ask_conversation_pages(
            session=session,
            messages=messages,
            extra_redacted_message_ids=offending,
            scrub_free_text_metadata=True,
        )
        assert scrubbed is not None
        assert scrubbed.parts[0].title == "Saved Ask conversation"
        assert scrubbed.parts[0].meta.thread_name == "Ask conversation"

        built_retry = build_ask_conversation_pages(
            session=session,
            messages=messages,
            extra_redacted_message_ids=offending,
        )
        assert built_retry is not None
        assert set(built_retry.redacted_message_ids) == {"msg_1", "msg_3"}
        retry_part = built_retry.parts[0]
        assert "INTERNAL-SECRET-TOKEN-42" not in retry_part.body
        saved = svc.save_ask_conversation(
            _alice_actor(),
            retry_part.slug,
            DraftInput(
                title=retry_part.title,
                summary=retry_part.summary,
                tags=retry_part.tags,
                body=retry_part.body,
            ),
        )
        assert saved.page.slug == retry_part.slug


def test_c06_stress_150_pages_60_proposals_40_parts_min_body_1000_and_c09_history(
    tmp_path: Path,
) -> None:
    """C06 + C09: 150 distinct pages, 60 proposals, 40+ parts at max_body_chars=1000, round-trip into KnowledgeService."""

    limits = KnowledgeWriteLimits(max_body_chars=1000)
    session = _session(
        session_key="web_chat:ask-stress-1",
        session_alias='Ask · Knowledge: "Quotes": #hash - [lead] ]]',
    )
    base_time = datetime(2026, 12, 17, 20, 0, tzinfo=timezone.utc)
    messages: list[GatewayTranscriptMessage] = []
    seq = 0
    for idx in range(1, 151):
        seq += 1
        t_u = (base_time + timedelta(seconds=seq * 10)).strftime("%Y-%m-%dT%H:%M:%SZ")
        messages.append(
            _msg(
                seq,
                role=TRANSCRIPT_ROLE_USER,
                content=f"Question {idx}: explain section details for topic {idx} in plain terms.",
                created_at_utc=t_u,
                correlation_id=f"c_{idx}",
                view_summary=TranscriptKnowledgeViewSummary(
                    page=f"team/page-topic-{idx:03d}",
                    revision=idx,
                    title=f'Topic {idx}: "Title" # {idx} - [check] ]]',
                ),
                session_key=session.session_key,
            )
        )
        if idx <= 60:
            seq += 1
            t_a = (base_time + timedelta(seconds=seq * 10)).strftime("%Y-%m-%dT%H:%M:%SZ")
            messages.append(
                _msg(
                    seq,
                    role=TRANSCRIPT_ROLE_ASSISTANT,
                    content=(
                        f"Answer {idx} with [Proposal {idx}: \"fix\" # {idx}]"
                        f"(/knowledge?tab=proposals&contribution=kb_contrib_stress_{idx:03d}) "
                        f"for [[team/page-topic-{idx:03d}]]."
                    ),
                    created_at_utc=t_a,
                    correlation_id=f"c_{idx}",
                    reply_to_message_id=f"msg_{seq - 1}",
                    session_key=session.session_key,
                )
            )

    built = build_ask_conversation_pages(session=session, messages=messages, limits=limits)
    assert built is not None
    assert len(built.parts) >= 40
    assert built.ordinary_message_count == 210

    # Save order is last-to-first (C09).
    save_order = built.parts_in_save_order()
    assert save_order[0].part == len(built.parts)
    assert save_order[-1].part == 1

    with _knowledge_service(tmp_path, limits=limits) as svc:
        actor = _alice_actor()
        for part in save_order:
            assert len(part.body) <= 1000
            assert len(part.title) <= limits.max_title_chars
            assert len(part.summary) <= limits.max_summary_chars
            meta = validate_ask_conversation_front_matter(
                part.body, max_bytes=ASK_CONVERSATION_MAX_FRONT_MATTER_BYTES
            )
            validate_ask_conversation_slug(part.slug, meta)
            assert meta.pages_omitted > 0
            assert meta.proposals_omitted > 0
            if part.part == 1:
                assert part.tags == (ASK_CONVERSATION_TAG,)
                assert meta.previous_part == ""
                assert meta.next_part == f"[[personal/{built.base_slug}-part-2]]"
            else:
                assert part.tags == (ASK_CONVERSATION_PART_TAG,)
                assert meta.previous_part != ""
            svc.save_ask_conversation(
                actor,
                part.slug,
                DraftInput(title=part.title, summary=part.summary, tags=part.tags, body=part.body),
            )

        # Also save a second 1-part conversation with tricky YAML characters in its title.
        tricky_session = _session(
            session_key="web_chat:ask-tricky-2",
            created_at="2026-12-17T21:00:00Z",
            session_alias='- [Quoted]: "Title" #1 ]]',
        )
        tricky_built = build_ask_conversation_pages(
            session=tricky_session,
            messages=(
                _msg(
                    1,
                    role=TRANSCRIPT_ROLE_USER,
                    content='- [Why]: does "quoting" # work with ]]?',
                    created_at_utc="2026-12-17T21:01:00Z",
                    view_summary=TranscriptKnowledgeViewSummary(
                        page="team/yaml-edge",
                        revision=7,
                        title='- [Page]: "Quotes" # and ]]',
                    ),
                    session_key=tricky_session.session_key,
                ),
                _msg(
                    2,
                    role=TRANSCRIPT_ROLE_ASSISTANT,
                    content="Because every scalar is JSON-escaped in YAML 1.2.",
                    created_at_utc="2026-12-17T21:01:20Z",
                    reply_to_message_id="msg_1",
                    session_key=tricky_session.session_key,
                ),
            ),
            limits=limits,
        )
        assert tricky_built is not None
        assert len(tricky_built.parts) == 1
        tricky_part = tricky_built.parts[0]
        svc.save_ask_conversation(
            actor,
            tricky_part.slug,
            DraftInput(
                title=tricky_part.title,
                summary=tricky_part.summary,
                tags=tricky_part.tags,
                body=tricky_part.body,
            ),
        )

        # C09: History query with tag=ask-conversation returns 2 conversations (not 40+ parts!).
        history_hits, total = svc.browse(
            actor,
            query="",
            space=KnowledgeSpace.PERSONAL.value,
            status=PageStatus.ACTIVE,
            tag=ASK_CONVERSATION_TAG,
            limit=25,
        )
        assert total == 2
        assert len(history_hits) == 2
        assert {hit.page.slug for hit in history_hits} == {built.base_slug, tricky_built.base_slug}


def test_split_shrink_from_3_parts_to_2_archives_stale_part_3_c02(tmp_path: Path) -> None:
    """C02: when a re-save shrinks 3 parts to 2, saving last-to-first updates Parts 2 & 1 and archives Part 3."""

    limits = KnowledgeWriteLimits(max_body_chars=1000)
    session = _session(session_key="web_chat:ask-shrink-1")
    msgs_3_parts = tuple(
        _msg(
            i,
            role=TRANSCRIPT_ROLE_USER if i % 2 else TRANSCRIPT_ROLE_ASSISTANT,
            content=f"Message {i}: " + ("steady details about deployment safety. " * 3),
            created_at_utc=f"2026-12-17T20:{i:02d}:00Z",
            session_key=session.session_key,
        )
        for i in range(1, 13)
    )
    built_3 = build_ask_conversation_pages(session=session, messages=msgs_3_parts, limits=limits)
    assert built_3 is not None
    assert len(built_3.parts) >= 3

    # Shrink to fewer messages (producing strictly fewer parts, >= 2).
    msgs_2_parts = msgs_3_parts[:6]
    built_2 = build_ask_conversation_pages(session=session, messages=msgs_2_parts, limits=limits)
    assert built_2 is not None
    assert 2 <= len(built_2.parts) < len(built_3.parts)
    assert built_2.base_slug == built_3.base_slug

    with _knowledge_service(tmp_path, limits=limits) as svc:
        actor = _alice_actor()
        for part in built_3.parts_in_save_order():
            svc.save_ask_conversation(
                actor,
                part.slug,
                DraftInput(title=part.title, summary=part.summary, tags=part.tags, body=part.body),
            )
        # Re-save with identical content creates no new revision (idempotent retry).
        part1_before = svc.read(actor, f"personal/{built_3.base_slug}").page.revision
        svc.save_ask_conversation(
            actor,
            built_3.parts[0].slug,
            DraftInput(
                title=built_3.parts[0].title,
                summary=built_3.parts[0].summary,
                tags=built_3.parts[0].tags,
                body=built_3.parts[0].body,
            ),
        )
        assert svc.read(actor, f"personal/{built_3.base_slug}").page.revision == part1_before

        # Re-save the shrunken conversation last-to-first: Part 1 archives stale trailing parts.
        for part in built_2.parts_in_save_order():
            svc.save_ask_conversation(
                actor,
                part.slug,
                DraftInput(title=part.title, summary=part.summary, tags=part.tags, body=part.body),
            )
        active_hits, active_total = svc.browse(
            actor,
            query="",
            space=KnowledgeSpace.PERSONAL.value,
            status=PageStatus.ACTIVE,
            limit=50,
        )
        assert active_total == len(built_2.parts)
        assert {hit.page.slug for hit in active_hits} == {p.slug for p in built_2.parts}
        stale_slug = built_3.parts[-1].slug
        stale_page = svc.read(actor, f"personal/{stale_slug}").page
        assert stale_page.status is PageStatus.ARCHIVED


def test_oversized_single_message_with_ua_fence_splits_cleanly(tmp_path: Path) -> None:
    limits = KnowledgeWriteLimits(max_body_chars=1000)
    session = _session(session_key="web_chat:ask-oversized-1")
    long_callout = "```ua-callout\ntone: info\nbody: >\n" + ("  Detail line for callout.\n" * 45) + "```"
    built = build_ask_conversation_pages(
        session=session,
        messages=(
            _msg(1, role=TRANSCRIPT_ROLE_USER, content="Show me a long example."),
            _msg(2, role=TRANSCRIPT_ROLE_ASSISTANT, content=long_callout, reply_to_message_id="msg_1"),
        ),
        limits=limits,
    )
    assert built is not None
    assert len(built.parts) >= 2
    with _knowledge_service(tmp_path, limits=limits) as svc:
        for part in built.parts_in_save_order():
            assert len(part.body) <= 1000
            svc.save_ask_conversation(
                _alice_actor(),
                part.slug,
                DraftInput(title=part.title, summary=part.summary, tags=part.tags, body=part.body),
            )


@pytest.mark.parametrize(
    ("session_key", "expected_thread_id"),
    [
        ("session_seed_107559", "ask_a8a4142817261585"),
        ("session_seed_241126", "ask_2436258448294987"),
    ],
    ids=["hex_bounded_card_thread_id", "all_digit_card_thread_id"],
)
def test_generated_card_like_ask_thread_id_saves_while_real_cards_still_redact(
    tmp_path: Path,
    session_key: str,
    expected_thread_id: str,
) -> None:
    assert ask_thread_id(session_key) == expected_thread_id
    session = _session(session_key=session_key, conversation_id="conversation_id_a1b2c3d4e5f6")
    messages = (
        _msg(1, role=TRANSCRIPT_ROLE_USER, content="Summarize the rollout steps.", session_key=session_key),
        _msg(
            2,
            role=TRANSCRIPT_ROLE_ASSISTANT,
            content="Follow the checklist on [[team/deploy-guide]].",
            reply_to_message_id="msg_1",
            session_key=session_key,
        ),
    )
    built = build_ask_conversation_pages(session=session, messages=messages)
    assert built is not None
    assert built.thread_id == expected_thread_id
    part = built.parts[0]
    assert f'  thread_id: "{expected_thread_id}"' in part.body

    with _knowledge_service(tmp_path) as svc:
        saved = svc.save_ask_conversation(
            _alice_actor(),
            part.slug,
            DraftInput(title=part.title, summary=part.summary, tags=part.tags, body=part.body),
        )
        assert saved.page is not None
        assert validate_ask_conversation_front_matter(saved.page.body).thread_id == expected_thread_id

        # Real card in message text is still blocked by KnowledgeService (exact line preserved).
        body_with_card = part.body + "\n\nMy Visa is 4111 1111 1111 1111"
        with pytest.raises(KnowledgeError) as err:
            svc.save_ask_conversation(
                _alice_actor(),
                part.slug,
                DraftInput(title=part.title, summary=part.summary, tags=part.tags, body=body_with_card),
            )
        assert err.value.code == "sensitive_content"
        expected_line = body_with_card.count("\n") + 1
        assert err.value.details["found"][0]["line"] == expected_line
