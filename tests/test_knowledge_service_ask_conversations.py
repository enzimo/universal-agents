"""Unit tests for KnowledgeService saved Ask conversation pages, read-only guards, and overlap exclusion."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from custom_messages.records.knowledge import (
    CODE_EXISTS,
    CODE_INVALID,
    CODE_NOT_ALLOWED,
    CODE_SENSITIVE,
    KnowledgeError,
)
from knowledge_base.service import PERSONAL_OVERLAP_KIND, DraftInput, KnowledgeService
from runtime_settings.knowledge import KnowledgeSettings
from storage.knowledge_repository import create_knowledge_repository
from storage.operation_outcomes import CommandOutcome
from tests.knowledge_support import agent, knowledge_storage, person
from ua_kernel.knowledge.vocabulary import PageStatus
from visual_language.ask_conversation import (
    ASK_CONVERSATION_PART_TAG,
    ASK_CONVERSATION_TAG,
    AskConversationLastPage,
    AskConversationMeta,
    render_ask_conversation_front_matter,
)


class _AdvancingClock:
    def __init__(self) -> None:
        self.current = datetime(2026, 12, 17, 21, 0, 0, tzinfo=timezone.utc)

    def __call__(self) -> datetime:
        self.current += timedelta(seconds=1)
        return self.current


@pytest.fixture
def svc(tmp_path):
    clock = _AdvancingClock()
    with knowledge_storage("sqlite", tmp_path) as settings:
        repository = create_knowledge_repository(settings)
        yield KnowledgeService(
            repository,
            settings=KnowledgeSettings(),
            clock=clock,
        )


def _saved_draft(
    *,
    thread_id: str = "a1b2c3d4e5f6",
    title: str = "How does rollback work?",
    body_text: str = "## You · 2026-12-17 21:00 UTC\n\nHow does rollback work?\n",
    message_count: int = 2,
    ended_at: str = "2026-12-17T21:05:00Z",
    part: int | None = None,
    part_count: int | None = None,
    previous_part: str = "",
    next_part: str = "",
    tags: list[str] | None = None,
) -> DraftInput:
    meta = AskConversationMeta(
        thread_id=thread_id,
        started_at="2026-12-17T21:00:00Z",
        ended_at=ended_at,
        message_count=message_count,
        thread_name="Ask · Knowledge · Rollback",
        last_page=AskConversationLastPage(
            link="[[team/release]]",
            revision=1,
            title="Release",
        ),
        pages=("[[team/release]]",),
        part=part,
        part_count=part_count,
        previous_part=previous_part,
        next_part=next_part,
    )
    default_tag = ASK_CONVERSATION_PART_TAG if (part is not None and part >= 2) else ASK_CONVERSATION_TAG
    return DraftInput(
        title=title,
        body=render_ask_conversation_front_matter(meta) + body_text,
        tags=tags if tags is not None else [default_tag],
    )


def test_save_ask_conversation_creates_personal_page_searchable_by_person_and_agent(svc: KnowledgeService) -> None:
    alice = person("alice")
    alice_agent = agent("w1", person="alice")
    bob = person("bob")

    saved = svc.save_ask_conversation(alice, "ask-20261217-2100-a1b2c3", _saved_draft())
    assert saved.page is not None
    assert saved.page.reference() == "personal/ask-20261217-2100-a1b2c3"
    assert saved.page.revision == 1
    assert saved.page.tags == (ASK_CONVERSATION_TAG,)

    # Agents working for Alice can search and read the saved conversation page (A7).
    hits = svc.search(alice_agent, query="rollback", space="all")
    assert [hit.page.reference() for hit in hits] == ["personal/ask-20261217-2100-a1b2c3"]
    assert svc.read(alice_agent, "personal/ask-20261217-2100-a1b2c3").page.title == "How does rollback work?"

    # Another person cannot see Alice's saved conversation.
    assert svc.search(bob, query="rollback", space="all") == []


def test_save_ask_conversation_refuses_agents_system_invalid_slug_and_wrong_tags(svc: KnowledgeService) -> None:
    alice = person("alice")
    draft = _saved_draft()

    for forbidden_actor in (agent("w1", person="alice"), agent("sys")):
        with pytest.raises(KnowledgeError) as err:
            svc.save_ask_conversation(forbidden_actor, "ask-20261217-2100-a1b2c3", draft)
        assert err.value.code == CODE_NOT_ALLOWED

    for bad_slug in ("personal/ask-1", "Ask Upper", ""):
        with pytest.raises(KnowledgeError) as err:
            svc.save_ask_conversation(alice, bad_slug, draft)
        assert err.value.code == CODE_INVALID

    # C09: Part 1 must carry ask-conversation (not ask-conversation-part); Part 2 vice versa.
    with pytest.raises(KnowledgeError) as wrong_part1:
        svc.save_ask_conversation(alice, "ask-20261217-2100-a1b2c3", _saved_draft(tags=[ASK_CONVERSATION_PART_TAG]))
    assert wrong_part1.value.code == CODE_INVALID

    part2_wrong_tag = _saved_draft(
        part=2,
        part_count=2,
        previous_part="[[personal/ask-20261217-2100-a1b2c3]]",
        tags=[ASK_CONVERSATION_TAG],
    )
    with pytest.raises(KnowledgeError) as wrong_part2:
        svc.save_ask_conversation(alice, "ask-20261217-2100-a1b2c3-part-2", part2_wrong_tag)
    assert wrong_part2.value.code == CODE_INVALID

    # Blocked sensitive content is still refused by the trusted save path.
    secret_draft = _saved_draft(body_text="Token: ghp_1234567890abcdef1234567890abcdef1234\n")
    with pytest.raises(KnowledgeError) as secret_err:
        svc.save_ask_conversation(alice, "ask-20261217-2100-secret", secret_draft)
    assert secret_err.value.code == CODE_SENSITIVE


def test_save_ask_conversation_idempotent_retry_replace_and_trailing_part_archival(svc: KnowledgeService) -> None:
    alice = person("alice")
    base_slug = "ask-20261217-2100-a1b2c3"

    # Initial 3-part save (saved last-to-first per C09).
    p3 = svc.save_ask_conversation(
        alice,
        f"{base_slug}-part-3",
        _saved_draft(part=3, part_count=3, previous_part=f"[[personal/{base_slug}-part-2]]", body_text="Part 3."),
    ).page
    p2 = svc.save_ask_conversation(
        alice,
        f"{base_slug}-part-2",
        _saved_draft(
            part=2,
            part_count=3,
            previous_part=f"[[personal/{base_slug}]]",
            next_part=f"[[personal/{base_slug}-part-3]]",
            body_text="Part 2.",
        ),
    ).page
    p1_draft = _saved_draft(
        part=1,
        part_count=3,
        next_part=f"[[personal/{base_slug}-part-2]]",
        body_text="Part 1.",
    )
    p1 = svc.save_ask_conversation(alice, base_slug, p1_draft).page
    assert p1.revision == 1 and p2.revision == 1 and p3.revision == 1

    # Identical retry produces no new revision (C02).
    p1_retry = svc.save_ask_conversation(alice, base_slug, p1_draft).page
    assert p1_retry.revision == 1

    # Different thread_id cannot overwrite the same slug.
    with pytest.raises(KnowledgeError) as collision:
        svc.save_ask_conversation(alice, base_slug, _saved_draft(thread_id="ffff00001111"))
    assert collision.value.code == CODE_EXISTS

    # Ordinary page at another slug cannot be overwritten either.
    svc.write(alice, "personal/ordinary", DraftInput(title="Ordinary", body="Regular notes."))
    with pytest.raises(KnowledgeError) as ordinary_collision:
        svc.save_ask_conversation(alice, "ordinary", _saved_draft())
    assert ordinary_collision.value.code == CODE_EXISTS

    # Retry after conversation changed and shrank from 3 parts to 2 parts (C02):
    # replaces Parts 1 & 2 with revision 2 and archives trailing Part 3.
    p2_updated = svc.save_ask_conversation(
        alice,
        f"{base_slug}-part-2",
        _saved_draft(
            part=2,
            part_count=2,
            previous_part=f"[[personal/{base_slug}]]",
            message_count=6,
            ended_at="2026-12-17T21:10:00Z",
            body_text="Part 2 updated with extra message.",
        ),
    ).page
    p1_updated = svc.save_ask_conversation(
        alice,
        base_slug,
        _saved_draft(
            part=1,
            part_count=2,
            next_part=f"[[personal/{base_slug}-part-2]]",
            message_count=6,
            ended_at="2026-12-17T21:10:00Z",
            body_text="Part 1 updated.",
        ),
    ).page
    assert p2_updated.revision == 2
    assert p1_updated.revision == 2
    p3_after = svc.read(alice, f"personal/{base_slug}-part-3").page
    assert p3_after.status is PageStatus.ARCHIVED


def test_read_only_enforcement_on_all_change_paths_and_archive_restore(svc: KnowledgeService) -> None:
    alice = person("alice")
    alice_agent = agent("w1", person="alice")
    saved = svc.save_ask_conversation(alice, "ask-20261217-2100-readonly", _saved_draft()).page
    ordinary = svc.write(alice, "personal/other", DraftInput(title="Other", body="Ordinary page.")).page

    # Active saved page refuses write, add_note, revert, merge (source & target), freeze, unfreeze for people & agents.
    for actor in (alice, alice_agent):
        with pytest.raises(KnowledgeError) as edit_err:
            svc.write(actor, saved.reference(), DraftInput(title="Changed", body="Edited"), base_revision=saved.revision)
        assert edit_err.value.code == CODE_NOT_ALLOWED

        with pytest.raises(KnowledgeError) as note_err:
            svc.add_note(actor, saved.reference(), "Adding a note.")
        assert note_err.value.code == CODE_NOT_ALLOWED

        with pytest.raises(KnowledgeError) as merge_src_err:
            svc.merge(
                actor,
                saved.reference(),
                ordinary.reference(),
                DraftInput(body="Merged."),
                base_revision=ordinary.revision,
                source_revision=saved.revision,
            )
        assert merge_src_err.value.code == CODE_NOT_ALLOWED

        with pytest.raises(KnowledgeError) as merge_tgt_err:
            svc.merge(
                actor,
                ordinary.reference(),
                saved.reference(),
                DraftInput(body="Merged."),
                base_revision=saved.revision,
                source_revision=ordinary.revision,
            )
        assert merge_tgt_err.value.code == CODE_NOT_ALLOWED

        with pytest.raises(KnowledgeError) as freeze_err:
            svc.freeze(actor, saved.reference(), minutes=10)
        assert freeze_err.value.code == CODE_NOT_ALLOWED

        with pytest.raises(KnowledgeError) as unfreeze_err:
            svc.unfreeze(actor, saved.reference())
        assert unfreeze_err.value.code == CODE_NOT_ALLOWED

    # Archive is allowed (A3, C05).
    archived = svc.archive(alice, saved.reference(), base_revision=saved.revision, reason="Tidy up").page
    assert archived.status is PageStatus.ARCHIVED

    # Revert is still refused even when multiple revisions exist.
    with pytest.raises(KnowledgeError) as revert_err:
        svc.revert(alice, saved.reference(), to_revision=1, base_revision=archived.revision, reason="Undo")
    assert revert_err.value.code == CODE_NOT_ALLOWED

    # Restoring an archived saved page WITH any content/tag/title edit is refused (C05).
    for edited_draft in (
        DraftInput(title="Different Title", summary=archived.summary, tags=list(archived.tags), body=archived.body),
        DraftInput(title=archived.title, summary=archived.summary, tags=list(archived.tags), body=archived.body + "\nExtra"),
        DraftInput(title=archived.title, summary=archived.summary, tags=[ASK_CONVERSATION_TAG, "extra"], body=archived.body),
    ):
        with pytest.raises(KnowledgeError) as restore_edit_err:
            svc.write(alice, saved.reference(), edited_draft, base_revision=archived.revision)
        assert restore_edit_err.value.code == CODE_NOT_ALLOWED

    # Restoring an archived saved page with unchanged title, tags, summary, and body succeeds (C05).
    restored = svc.write(
        alice,
        saved.reference(),
        DraftInput(
            title=archived.title,
            summary=archived.summary,
            tags=list(archived.tags),
            body=archived.body,
        ),
        base_revision=archived.revision,
    ).page
    assert restored.status is PageStatus.ACTIVE
    assert restored.body == saved.body

    # And after restore, it remains read-only.
    with pytest.raises(KnowledgeError) as still_readonly:
        svc.write(alice, saved.reference(), DraftInput(body="Try again"), base_revision=restored.revision)
    assert still_readonly.value.code == CODE_NOT_ALLOWED


def test_ordinary_writes_merges_and_contributions_cannot_smuggle_block_or_reserved_tags(svc: KnowledgeService) -> None:
    alice = person("alice")
    alice_agent = agent("w1", person="alice")
    valid_draft = _saved_draft()

    # Valid ask_conversation block refused on ordinary write (personal & team, person & agent).
    for actor, ref in (
        (alice, "personal/smuggled"),
        (alice_agent, "personal/smuggled"),
        (alice, "team/smuggled"),
        (alice_agent, "team/smuggled"),
    ):
        with pytest.raises(KnowledgeError) as err:
            svc.write(actor, ref, valid_draft)
        assert err.value.code == CODE_NOT_ALLOWED

    # Malformed/unreadable ask_conversation block also refused.
    malformed = DraftInput(
        title="Sneaky",
        body="---\nask_conversation:\n  thread_id: &a foo\n  x: *a\n---\nBody.\n",
    )
    with pytest.raises(KnowledgeError) as bad_err:
        svc.write(alice, "personal/sneaky", malformed)
    assert bad_err.value.code == CODE_NOT_ALLOWED

    # Reserved tags refused on ordinary write (prevents bypassing _personal_overlap, C03).
    for reserved_tag in (ASK_CONVERSATION_TAG, ASK_CONVERSATION_PART_TAG):
        with pytest.raises(KnowledgeError) as tag_err:
            svc.write(alice, "personal/fake-tag", DraftInput(title="Fake", body="Private secret.", tags=[reserved_tag]))
        assert tag_err.value.code == CODE_NOT_ALLOWED

    # Merge cannot inject an ask_conversation block into an ordinary target.
    p1 = svc.write(alice, "personal/m1", DraftInput(title="M1", body="One.")).page
    p2 = svc.write(alice, "personal/m2", DraftInput(title="M2", body="Two.")).page
    with pytest.raises(KnowledgeError) as merge_err:
        svc.merge(
            alice,
            p1.reference(),
            p2.reference(),
            DraftInput(body=valid_draft.body),
            base_revision=p2.revision,
            source_revision=p1.revision,
        )
    assert merge_err.value.code == CODE_NOT_ALLOWED

    # Publishing a contribution with edited reserved tag or ask_conversation block is refused.
    pending = svc.write(alice_agent, "team/proposal-check", DraftInput(title="Check", body="Normal team doc.")).contribution
    assert pending is not None
    with pytest.raises(KnowledgeError) as pub_block_err:
        svc.publish_contribution(alice, pending.contribution_id, draft=DraftInput(body=valid_draft.body))
    assert pub_block_err.value.code == CODE_NOT_ALLOWED
    with pytest.raises(KnowledgeError) as pub_tag_err:
        svc.publish_contribution(alice, pending.contribution_id, draft=DraftInput(tags=[ASK_CONVERSATION_TAG]))
    assert pub_tag_err.value.code == CODE_NOT_ALLOWED


def test_personal_overlap_excludes_saved_ask_pages_and_keeps_100_real_personal_pages(svc: KnowledgeService) -> None:
    alice = person("alice")
    alice_agent = agent("w1", person="alice")

    # Team page that the Ask conversation will quote verbatim.
    team_body = (
        "Production deployments require canary verification across staging clusters "
        "before promoting release artifacts to customer regions."
    )
    team_page = svc.write(agent("sys"), "team/release", DraftInput(title="Release", body=team_body)).page

    # Save an Ask conversation quoting the team page.
    svc.save_ask_conversation(
        alice,
        "ask-20261217-2100-quote1",
        _saved_draft(body_text=f"## Team lead · 2026-12-17 21:01 UTC\n\n{team_body}\n"),
    )

    # Person editing team/release gets NO personal_memory_overlap refusal (C03).
    updated = svc.write(
        alice,
        "team/release",
        DraftInput(title="Release", body=team_body + " Run smoke checks after promote."),
        base_revision=team_page.revision,
    )
    assert updated.page is not None
    assert updated.review_kinds == ()

    # Agent editing team/release for Alice gets NO personal_memory_overlap review flag (C03).
    proposed = svc.write(
        alice_agent,
        "team/release",
        DraftInput(title="Release", body=team_body + " Also verify metrics dashboards."),
        base_revision=updated.page.revision,
    )
    assert proposed.contribution is not None
    assert PERSONAL_OVERLAP_KIND not in proposed.contribution.review_kinds

    # Now verify that >100 newer saved Ask pages do NOT push an older real personal page out of the 100-page window (C03).
    svc.write(
        alice,
        "personal/real-private-note",
        DraftInput(title="Health", body="Private cardiology appointment scheduled every Thursday afternoon."),
    )
    for idx in range(105):
        svc.save_ask_conversation(
            alice,
            f"ask-20261217-2100-bulk{idx:03d}",
            _saved_draft(thread_id=f"bulk{idx:04d}", body_text=f"## You · 2026-12-17 21:00 UTC\n\nQuestion {idx}\n"),
        )

    overlap_attempt = svc.write(
        alice_agent,
        "team/offsite",
        DraftInput(title="Offsite", body="Note: cardiology appointment scheduled every Thursday afternoon."),
    )
    assert overlap_attempt.contribution is not None
    assert PERSONAL_OVERLAP_KIND in overlap_attempt.contribution.review_kinds


def test_unchanged_retry_stores_command_outcome_receipt_without_bumping_revision(svc: KnowledgeService) -> None:
    """C16: saving the exact same draft under two retry keys stores both receipts with one revision."""
    alice = person("alice")
    slug = "ask-20261217-2100-retry01"
    draft = _saved_draft(thread_id="retry01a", body_text="## You · 2026-12-17 21:00 UTC\n\nHi.\n")

    recorded: list[tuple[str, str]] = []

    def _outcome(retry_key: str) -> CommandOutcome:
        return CommandOutcome(
            team_id=alice.team_id,
            retry_key=retry_key,
            person_id=alice.work_person_id,
            kind="knowledge.save_ask_conversation",
            body_digest=f"digest-{retry_key}",
            now=datetime(2026, 12, 17, 21, 5, 0, tzinfo=timezone.utc),
            reply_for=lambda page: (recorded.append((retry_key, page.page_id)) or {"receipt": {"page_id": page.page_id}}),
        )

    outcome1 = _outcome("retry-key-1")
    outcome2 = _outcome("retry-key-2")
    first = svc.save_ask_conversation(alice, slug, draft, command_outcome=outcome1).page
    assert first is not None and first.revision == 1

    # Second call with a DIFFERENT retry key and identical content stores a receipt without bumping revision.
    second = svc.save_ask_conversation(alice, slug, draft, command_outcome=outcome2).page
    assert second is not None and second.revision == 1
    assert recorded == [("retry-key-1", first.page_id), ("retry-key-2", first.page_id)]

    # Both retry keys are durably persisted in operation_outcomes.
    stored1 = svc._repository.stored_command_outcome(outcome1)
    stored2 = svc._repository.stored_command_outcome(outcome2)
    assert stored1 is not None and stored1.reply == {"receipt": {"page_id": first.page_id}}
    assert stored2 is not None and stored2.reply == {"receipt": {"page_id": first.page_id}}


def test_part_slug_rules_and_shrink_then_grow_restores_part(svc: KnowledgeService) -> None:
    """C17: refuse mismatched part slugs/links; shrinking archives part 3 and growing back restores it."""
    alice = person("alice")
    base = "ask-20261217-2100-grow01"

    # Case 1: Part 1 at <base>-part-1 is refused.
    bad_p1 = _saved_draft(thread_id="grow01a", part=1, part_count=2, next_part=f"[[personal/{base}-part-2]]")
    with pytest.raises(KnowledgeError) as err1:
        svc.save_ask_conversation(alice, f"{base}-part-1", bad_p1)
    assert err1.value.code == CODE_INVALID

    # Case 2: Part 2 at unrelated slug is refused.
    bad_p2 = _saved_draft(thread_id="grow01a", part=2, part_count=2, previous_part=f"[[personal/{base}]]")
    with pytest.raises(KnowledgeError) as err2:
        svc.save_ask_conversation(alice, "ask-odd-slug", bad_p2)
    assert err2.value.code == CODE_INVALID

    # Save 3 parts, shrink to 2 (part 3 archived), then grow back to 3 (part 3 restored with new text).
    svc.save_ask_conversation(
        alice, f"{base}-part-3",
        _saved_draft(thread_id="grow01a", part=3, part_count=3, previous_part=f"[[personal/{base}-part-2]]", body_text="Part 3 v1"),
    )
    svc.save_ask_conversation(
        alice, f"{base}-part-2",
        _saved_draft(
            thread_id="grow01a", part=2, part_count=3,
            previous_part=f"[[personal/{base}]]", next_part=f"[[personal/{base}-part-3]]", body_text="Part 2 v1",
        ),
    )
    svc.save_ask_conversation(
        alice, base,
        _saved_draft(thread_id="grow01a", part=1, part_count=3, next_part=f"[[personal/{base}-part-2]]", body_text="Part 1 v1"),
    )

    # Shrink to 2 parts.
    svc.save_ask_conversation(
        alice, f"{base}-part-2",
        _saved_draft(thread_id="grow01a", part=2, part_count=2, previous_part=f"[[personal/{base}]]", body_text="Part 2 v2"),
    )
    svc.save_ask_conversation(
        alice, base,
        _saved_draft(thread_id="grow01a", part=1, part_count=2, next_part=f"[[personal/{base}-part-2]]", body_text="Part 1 v2"),
    )
    assert svc.read(alice, f"personal/{base}-part-3").page.status is PageStatus.ARCHIVED

    # Grow back to 3 parts: part 3 is restored to ACTIVE with the new text.
    restored_p3 = svc.save_ask_conversation(
        alice, f"{base}-part-3",
        _saved_draft(thread_id="grow01a", part=3, part_count=3, previous_part=f"[[personal/{base}-part-2]]", body_text="Part 3 v3"),
    ).page
    assert restored_p3 is not None
    assert restored_p3.status is PageStatus.ACTIVE
    assert "Part 3 v3" in restored_p3.body


def test_pre_upgrade_page_with_reserved_tag_and_no_block_remains_editable(svc: KnowledgeService) -> None:
    """C18: an existing page that had the ask-conversation tag before upgrade is not locked read-only."""
    alice = person("alice")

    # Create ordinary personal and team pages, then inject the ask-conversation tag directly in SQL
    # to simulate pages written before this release.
    personal_page = svc.write(alice, "personal/legacy-note", DraftInput(title="Legacy", body="Old notes.")).page
    team_page = svc.write(alice, "team/legacy-team", DraftInput(title="Legacy Team", body="Old team notes.")).page
    with svc._repository._write() as conn:
        p = svc._repository._dialect.bind
        for page_id in (personal_page.page_id, team_page.page_id):
            conn.execute(
                f"UPDATE knowledge_pages SET tags_json = {p} WHERE page_id = {p}",
                ('["ask-conversation"]', page_id),
            )

    # Adding a note still works because read-only comes from the block alone.
    note_res = svc.add_note(alice, personal_page.reference(), "Still editable")
    assert note_res.note is not None

    # Editing while keeping an already-present pre-upgrade reserved tag succeeds (F20).
    edited_keeping_tag = svc.write(
        alice,
        personal_page.reference(),
        DraftInput(title="Legacy", body="Updated notes keeping tag."),
        base_revision=personal_page.revision,
    ).page
    assert edited_keeping_tag is not None and edited_keeping_tag.tags == (ASK_CONVERSATION_TAG,)

    # Adding a reserved tag to an ordinary page that did not already have it is still refused.
    ordinary_fresh = svc.write(alice, "personal/ordinary-fresh", DraftInput(title="Fresh", body="Normal.")).page
    assert ordinary_fresh is not None
    with pytest.raises(KnowledgeError, match="reserved") as add_err:
        svc.write(
            alice,
            ordinary_fresh.reference(),
            DraftInput(title="Fresh", body="Normal.", tags=[ASK_CONVERSATION_TAG]),
            base_revision=ordinary_fresh.revision,
        )
    assert add_err.value.code == CODE_NOT_ALLOWED

    # Removing the reserved tag also works on both personal and team pages.
    edited_personal = svc.write(
        alice,
        personal_page.reference(),
        DraftInput(title="Legacy", body="Updated notes.", tags=["notes"]),
        base_revision=edited_keeping_tag.revision,
    ).page
    assert edited_personal is not None and edited_personal.tags == ("notes",)

    edited_team = svc.write(
        alice,
        team_page.reference(),
        DraftInput(title="Legacy Team", body="Updated team notes.", tags=[]),
        base_revision=team_page.revision,
    ).page
    assert edited_team is not None and edited_team.tags == ()


def test_saved_ask_page_normalizes_crlf_so_browser_lf_restore_succeeds(svc: KnowledgeService) -> None:
    """C20: CRLF line endings in saved text are normalized to LF so browser restore with LF succeeds."""
    alice = person("alice")
    base_draft = _saved_draft(thread_id="crlf01a", body_text="## You · 2026-12-17 21:00 UTC\r\n\r\nLine 1\r\nLine 2\r\n")
    crlf_draft = DraftInput(
        title=base_draft.title,
        tags=base_draft.tags,
        body=(base_draft.body or "").replace("\n", "\r\n"),
    )

    saved = svc.save_ask_conversation(alice, "ask-20261217-2100-crlf01", crlf_draft).page
    assert saved is not None
    assert "\r" not in saved.body

    archived = svc.archive(alice, saved.reference(), base_revision=saved.revision, reason="Archive").page
    # Classic Knowledge editor submits LF line endings.
    restored = svc.write(
        alice,
        saved.reference(),
        DraftInput(
            title=archived.title,
            summary=archived.summary,
            tags=list(archived.tags),
            body=archived.body.replace("\r\n", "\n"),
        ),
        base_revision=archived.revision,
    ).page
    assert restored is not None
    assert restored.status is PageStatus.ACTIVE
    assert restored.body == saved.body


def test_permanent_delete_saved_ask_pages_clears_revisions_notes_links_and_fts(tmp_path) -> None:
    """Narrow permanent delete removes saved Ask pages (active + archived), revisions, notes, links, events, and FTS."""

    import sqlite3
    from ua_kernel.ports.knowledge import (
        SAVED_ASK_DELETE_REASON_HISTORY_CLEANUP,
        SAVED_ASK_DELETE_REASON_PERSON_REMOVAL,
    )

    clock = _AdvancingClock()
    with knowledge_storage("sqlite", tmp_path) as settings:
        repo = create_knowledge_repository(settings)
        service = KnowledgeService(repo, settings=KnowledgeSettings(), clock=clock)
        alice = person("alice")
        bob = person("bob")

        service.write(alice, "team/handbook", DraftInput(title="Handbook", body="Team handbook text."))
        alice_ordinary = service.write(
            alice,
            "personal/my-notes",
            DraftInput(title="My notes", body="Ordinary personal note about zephyrordinary."),
        ).page
        assert alice_ordinary is not None

        # Create a 3-revision saved Ask page (save, archive, restore -> 3 revisions) plus an archived second saved Ask page.
        saved_one = service.save_ask_conversation(
            alice,
            "ask-20261217-2100-rollback-a1b2c3",
            _saved_draft(
                thread_id="a1b2c3d4e5f6",
                title="Rollback question",
                body_text="## You\n\nExplain zephyralpha with [[team/handbook]].\n",
            ),
        ).page
        assert saved_one is not None
        service.archive(alice, saved_one.reference(), base_revision=saved_one.revision, reason="test archive")
        archived_one = service.read(alice, saved_one.reference()).page
        service.write(
            alice,
            saved_one.reference(),
            DraftInput(
                title=archived_one.title,
                summary=archived_one.summary,
                tags=list(archived_one.tags),
                body=archived_one.body,
            ),
            base_revision=archived_one.revision,
        )

        saved_two = service.save_ask_conversation(
            alice,
            "ask-20261217-2110-second-b2c3d4",
            _saved_draft(
                thread_id="b2c3d4e5f607",
                title="Second question",
                body_text="## You\n\nExplain zephyrbeta.\n",
            ),
        ).page
        assert saved_two is not None
        service.archive(alice, saved_two.reference(), base_revision=saved_two.revision, reason="test archive")

        bob_saved = service.save_ask_conversation(
            bob,
            "ask-20261217-2120-bob-c3d4e5",
            _saved_draft(
                thread_id="c3d4e5f60708",
                title="Bob question",
                body_text="## You\n\nExplain zephyrbob.\n",
            ),
        ).page
        assert bob_saved is not None

        # Seed a legacy note row on saved_one to prove notes are permanently deleted too.
        with sqlite3.connect(settings.sqlite_path) as conn:
            conn.execute(
                """
                INSERT INTO knowledge_notes (
                    note_id, page_id, team_id, space, owner_person_id, body, status,
                    actor_kind, actor_id, actor_agent_type, actor_display_name,
                    work_person_id, task_id, work_id, contribution_id, created_at_utc
                ) VALUES (?, ?, ?, 'personal', ?, 'legacy note', 'open',
                          'person', ?, '', 'Alice', ?, '', '', '', '2026-12-17T21:05:00Z')
                """,
                ("note_saved_1", saved_one.page_id, alice.team_id, alice.work_person_id, alice.actor_id, alice.work_person_id),
            )
            conn.commit()

        listed = service.list_person_saved_ask_pages(team_id=alice.team_id, owner_person_id=alice.work_person_id)
        assert {p.page_id for p in listed} == {saved_one.page_id, saved_two.page_id}

        # Delete only saved_one via history_cleanup reason.
        deleted = service.permanently_delete_saved_ask_pages(
            team_id=alice.team_id,
            owner_person_id=alice.work_person_id,
            reason=SAVED_ASK_DELETE_REASON_HISTORY_CLEANUP,
            page_ids=[saved_one.page_id],
        )
        assert deleted.pages_deleted == 1
        assert deleted.revisions_deleted == 3
        assert deleted.notes_deleted == 1
        assert deleted.links_deleted >= 1
        assert deleted.page_ids == (saved_one.page_id,)

        # FTS search and all child tables are cleared for saved_one.
        assert service.search(alice, query="zephyralpha") == []
        assert repo.get_page_by_id(saved_one.page_id) is None
        with sqlite3.connect(settings.sqlite_path) as conn:
            for table in (
                "knowledge_pages",
                "knowledge_revisions",
                "knowledge_notes",
                "knowledge_links",
                "knowledge_write_events",
            ):
                count = conn.execute(f"SELECT COUNT(*) FROM {table} WHERE page_id = ?", (saved_one.page_id,)).fetchone()[0]
                assert count == 0, f"Expected 0 remaining rows in {table}"

        # Retry is idempotent (0 deleted).
        retry = service.permanently_delete_saved_ask_pages(
            team_id=alice.team_id,
            owner_person_id=alice.work_person_id,
            reason=SAVED_ASK_DELETE_REASON_HISTORY_CLEANUP,
            page_ids=[saved_one.page_id],
        )
        assert retry.pages_deleted == 0

        # saved_two (archived), alice's ordinary page, team handbook, and bob's saved page are untouched.
        assert repo.get_page_by_id(saved_two.page_id) is not None
        assert repo.get_page_by_id(alice_ordinary.page_id) is not None
        assert repo.get_page_by_id(bob_saved.page_id) is not None

        # Person removal deletes all remaining saved Ask pages of alice (including archived saved_two)
        # while keeping alice's ordinary personal page and bob's saved page untouched.
        removed = service.permanently_delete_saved_ask_pages(
            team_id=alice.team_id,
            owner_person_id=alice.work_person_id,
            reason=SAVED_ASK_DELETE_REASON_PERSON_REMOVAL,
        )
        assert removed.pages_deleted == 1
        assert removed.page_ids == (saved_two.page_id,)
        assert repo.get_page_by_id(saved_two.page_id) is None
        assert repo.get_page_by_id(alice_ordinary.page_id) is not None
        assert repo.get_page_by_id(bob_saved.page_id) is not None
        assert service.search(alice, query="zephyrordinary") != []
        assert service.search(bob, query="zephyrbob") != []

        # Second person_removal sweep is a no-op.
        removed_again = service.permanently_delete_saved_ask_pages(
            team_id=alice.team_id,
            owner_person_id=alice.work_person_id,
            reason=SAVED_ASK_DELETE_REASON_PERSON_REMOVAL,
        )
        assert removed_again.pages_deleted == 0


def test_permanent_delete_saved_ask_pages_refuses_ordinary_team_other_person_and_invalid_reasons(
    svc: KnowledgeService,
) -> None:
    """Narrow permanent delete fails closed on non-saved pages, other people's pages, team pages, and bad reasons."""

    from ua_kernel.ports.knowledge import SAVED_ASK_DELETE_REASON_HISTORY_CLEANUP

    alice = person("alice")
    bob = person("bob")

    team_page = svc.write(alice, "team/guide", DraftInput(title="Guide", body="Team guide.")).page
    ordinary = svc.write(alice, "personal/notes", DraftInput(title="Notes", body="Ordinary note.")).page
    bob_saved = svc.save_ask_conversation(
        bob,
        "ask-20261217-2130-bob-d4e5f6",
        _saved_draft(thread_id="d4e5f6070809", title="Bob chat"),
    ).page
    assert team_page and ordinary and bob_saved

    # Invalid reason refused.
    with pytest.raises(KnowledgeError) as exc_reason:
        svc.permanently_delete_saved_ask_pages(
            team_id=alice.team_id,
            owner_person_id=alice.work_person_id,
            reason="manual_delete",
            page_ids=[ordinary.page_id],
        )
    assert exc_reason.value.code == CODE_NOT_ALLOWED

    # history_cleanup requires explicit page_ids (never unbounded).
    with pytest.raises(KnowledgeError) as exc_unbounded:
        svc.permanently_delete_saved_ask_pages(
            team_id=alice.team_id,
            owner_person_id=alice.work_person_id,
            reason=SAVED_ASK_DELETE_REASON_HISTORY_CLEANUP,
            page_ids=None,
        )
    assert exc_unbounded.value.code == CODE_NOT_ALLOWED

    # Refuses ordinary personal page, team page, and another person's saved Ask page.
    for forbidden_id in (ordinary.page_id, team_page.page_id, bob_saved.page_id):
        with pytest.raises(KnowledgeError) as exc_target:
            svc.permanently_delete_saved_ask_pages(
                team_id=alice.team_id,
                owner_person_id=alice.work_person_id,
                reason=SAVED_ASK_DELETE_REASON_HISTORY_CLEANUP,
                page_ids=[forbidden_id],
            )
        assert exc_target.value.code == CODE_NOT_ALLOWED

    # Nothing was deleted.
    assert svc.read(alice, "team/guide").page.page_id == team_page.page_id
    assert svc.read(alice, "personal/notes").page.page_id == ordinary.page_id
    assert svc.read(bob, bob_saved.reference()).page.page_id == bob_saved.page_id


def test_permanent_delete_saved_ask_pages_not_exposed_in_agent_tools_or_wire_kinds() -> None:
    """Permanent saved-Ask deletion must never be exposed as an agent tool or wire command."""

    from custom_tools.providers import knowledge as knowledge_tools
    from team_services.knowledge import KNOWLEDGE_KINDS

    assert not any("delete" in kind or "purge" in kind for kind in KNOWLEDGE_KINDS)
    tool_names = {getattr(fn, "__name__", "") for fn in knowledge_tools.PROVIDER.tools}
    assert not any("delete" in name or "purge" in name for name in tool_names)


def test_f3_f20_pre_upgrade_key_only_and_tag_only_pages_stay_ordinary_in_overlap_and_never_deleted(
    svc: KnowledgeService,
) -> None:
    """F3/F20: pre-upgrade pages with only ask_conversation: key or only reserved tag stay ordinary, editable, overlap-checked, and never deleted."""

    from custom_messages.records.knowledge import KnowledgeActor
    from knowledge_base.service import PERSONAL_OVERLAP_KIND
    from ua_kernel.knowledge.vocabulary import ActorKind
    from ua_kernel.ports.knowledge import SAVED_ASK_DELETE_REASON_PERSON_REMOVAL

    alice = person("alice")
    lead = KnowledgeActor(
        team_id=alice.team_id,
        kind=ActorKind.AGENT,
        actor_id="lead_1",
        agent_type="TeamLead",
        work_person_id="alice",
    )

    # Simulate base-schema (0.10.0) pages written before this feature:
    # (1) Personal page with raw top-level ask_conversation: key (no reserved tag, non-matching block).
    # (2) Team page with raw top-level ask_conversation: key.
    # (3) Personal page with ONLY the ask-conversation tag (no ask_conversation: block).
    p_key = svc.write(
        alice,
        "personal/my-ask-notes",
        DraftInput(title="My ask notes", body="Temporary placeholder."),
    ).page
    t_key = svc.write(
        alice,
        "team/interview-prep",
        DraftInput(title="Interview prep", body="Temporary team placeholder."),
    ).page
    p_tag = svc.write(
        alice,
        "personal/cardiology-notes",
        DraftInput(
            title="Cardiology notes",
            body="Private cardiology appointment scheduled every Thursday afternoon with Dr Patel.",
        ),
    ).page
    assert p_key and t_key and p_tag

    key_only_personal_body = (
        "---\nask_conversation: my personal interview checklist\n---\n\n"
        "Private orthodontic appointment scheduled every Tuesday morning in downtown clinic."
    )
    key_only_team_body = "---\nask_conversation: interview questions\n---\n\nAsk about architecture."
    with svc._repository._write() as conn:
        p = svc._repository._dialect.bind
        conn.execute(
            f"UPDATE knowledge_pages SET body = {p} WHERE page_id = {p}",
            (key_only_personal_body, p_key.page_id),
        )
        conn.execute(
            f"UPDATE knowledge_pages SET body = {p} WHERE page_id = {p}",
            (key_only_team_body, t_key.page_id),
        )
        conn.execute(
            f"UPDATE knowledge_pages SET tags_json = {p} WHERE page_id = {p}",
            ('["ask-conversation"]', p_tag.page_id),
        )

    # All three remain editable (body edit preserving existing pre-upgrade front matter, and notes).
    p_key_edited = svc.write(
        alice,
        p_key.reference(),
        DraftInput(
            title="My ask notes updated",
            body=(
                "---\nask_conversation: my personal interview checklist\n---\n\n"
                "Private orthodontic appointment scheduled every Tuesday morning in downtown clinic.\nUpdated."
            ),
        ),
        base_revision=p_key.revision,
    ).page
    assert p_key_edited is not None and p_key_edited.revision == 2

    t_key_edited = svc.write(
        alice,
        t_key.reference(),
        DraftInput(
            title="Interview prep updated",
            body="---\nask_conversation: interview questions\n---\n\nAsk about reliability.",
        ),
        base_revision=t_key.revision,
    ).page
    assert t_key_edited is not None and t_key_edited.revision == 2
    assert svc.add_note(alice, t_key.reference(), "Good team page note").note is not None

    p_tag_edited = svc.write(
        alice,
        p_tag.reference(),
        DraftInput(
            title="Cardiology notes",
            body="Private cardiology appointment scheduled every Thursday afternoon with Dr Patel. Follow up.",
        ),
        base_revision=p_tag.revision,
    ).page
    assert p_tag_edited is not None and p_tag_edited.tags == (ASK_CONVERSATION_TAG,)

    # Both pre-upgrade personal pages stay IN the personal-text overlap check!
    overlap_tag = svc.write(
        lead,
        "team/schedule-summary-tag",
        DraftInput(
            title="Schedule summary",
            body="Private cardiology appointment scheduled every Thursday afternoon with Dr Patel.",
        ),
    )
    assert overlap_tag.contribution is not None
    assert PERSONAL_OVERLAP_KIND in overlap_tag.review_kinds

    overlap_key = svc.write(
        lead,
        "team/schedule-summary-key",
        DraftInput(
            title="Schedule summary 2",
            body="Private orthodontic appointment scheduled every Tuesday morning in downtown clinic.",
        ),
    )
    assert overlap_key.contribution is not None
    assert PERSONAL_OVERLAP_KIND in overlap_key.review_kinds

    # None of the three count as saved Ask pages for listing or permanent deletion on person removal.
    assert svc.list_person_saved_ask_pages(team_id=alice.team_id, owner_person_id="alice") == []
    deleted = svc.permanently_delete_saved_ask_pages(
        team_id=alice.team_id,
        owner_person_id="alice",
        reason=SAVED_ASK_DELETE_REASON_PERSON_REMOVAL,
    )
    assert deleted.pages_deleted == 0
    assert svc.read(alice, p_key.reference()).page.page_id == p_key.page_id
    assert svc.read(alice, p_tag.reference()).page.page_id == p_tag.page_id
    assert svc.read(alice, t_key.reference()).page.page_id == t_key.page_id


def test_f27_trailing_part_archival_and_part1_receipt_commit_atomically(
    svc: KnowledgeService,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """F27: a crash during trailing-part archival rolls back Part 1 and receipt so retry completes atomically."""

    from datetime import datetime, timezone
    from storage.operation_outcomes import CommandOutcome
    from ua_kernel.knowledge.vocabulary import ChangeKind

    alice = person("alice")
    base_slug = "ask-20261218-1300-shrink-112233"
    part2_slug = f"{base_slug}-part-2"

    # First save a 2-part conversation.
    svc.save_ask_conversation(
        alice,
        part2_slug,
        _saved_draft(
            thread_id="112233445566",
            title="Shrink test (Part 2 of 2)",
            part=2,
            part_count=2,
            previous_part=f"[[personal/{base_slug}]]",
            tags=[ASK_CONVERSATION_PART_TAG],
        ),
    )
    svc.save_ask_conversation(
        alice,
        base_slug,
        _saved_draft(
            thread_id="112233445566",
            title="Shrink test (Part 1 of 2)",
            part=1,
            part_count=2,
            next_part=f"[[personal/{part2_slug}]]",
            tags=[ASK_CONVERSATION_TAG],
        ),
    )
    assert svc.read(alice, f"personal/{part2_slug}").page.status is PageStatus.ACTIVE

    # Shrink to 1 part with a command_outcome, injecting a transient DB failure during trailing-part archival.
    outcome = CommandOutcome(
        team_id=alice.team_id,
        retry_key="idem-f27-shrink-1",
        person_id="alice",
        kind="knowledge.save_ask_conversation",
        body_digest="sha256:f27",
        now=datetime(2026, 12, 18, 13, 0, tzinfo=timezone.utc),
        reply_for=lambda page: {"outcome": "ok", "page_id": page.page_id, "revision": page.revision},
    )
    real_apply = svc._repository._apply_page_change
    fail_once = True

    def _flaky_apply(conn: object, change: object, **kwargs: object) -> object:
        nonlocal fail_once
        if fail_once and getattr(change, "change_kind", None) is ChangeKind.ARCHIVE:
            fail_once = False
            raise RuntimeError("transient db error during trailing archival")
        return real_apply(conn, change, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(svc._repository, "_apply_page_change", _flaky_apply)

    single_draft = _saved_draft(
        thread_id="112233445566",
        title="Shrink test",
        tags=[ASK_CONVERSATION_TAG],
    )
    with pytest.raises(RuntimeError, match="transient db error"):
        svc.save_ask_conversation(alice, base_slug, single_draft, command_outcome=outcome)

    # Entire transaction rolled back: Part 1 stays at rev 1, Part 2 stays ACTIVE, receipt is absent.
    assert svc.read(alice, f"personal/{base_slug}").page.revision == 1
    assert svc.read(alice, f"personal/{part2_slug}").page.status is PageStatus.ACTIVE
    assert svc._repository.stored_command_outcome(outcome) is None

    # Replay with the same command_outcome archives Part 2 AND commits Part 1 + receipt atomically.
    replayed = svc.save_ask_conversation(alice, base_slug, single_draft, command_outcome=outcome)
    assert replayed.page is not None
    assert replayed.page.revision == 2
    assert svc.read(alice, f"personal/{part2_slug}").page.status is PageStatus.ARCHIVED
    assert svc._repository.stored_command_outcome(outcome) is not None


def test_c44_replayed_older_part1_command_does_not_archive_newer_save_parts(
    svc: KnowledgeService,
) -> None:
    """C44: replaying an older Part 1 command after a newer save wrote more parts must never archive them."""

    from datetime import datetime, timezone
    from storage.operation_outcomes import CommandOutcome, OutcomeAlreadyStored

    alice = person("alice")
    base_slug = "ask-20261218-1305-replay-445566"
    part2_slug = f"{base_slug}-part-2"
    part3_slug = f"{base_slug}-part-3"

    # Initial 2-part save with old_outcome.
    svc.save_ask_conversation(
        alice,
        part2_slug,
        _saved_draft(
            thread_id="445566778899",
            title="Replay test (Part 2 of 2)",
            part=2,
            part_count=2,
            previous_part=f"[[personal/{base_slug}]]",
            tags=[ASK_CONVERSATION_PART_TAG],
        ),
    )
    old_part1_draft = _saved_draft(
        thread_id="445566778899",
        title="Replay test (Part 1 of 2)",
        part=1,
        part_count=2,
        next_part=f"[[personal/{part2_slug}]]",
        tags=[ASK_CONVERSATION_TAG],
    )
    old_outcome = CommandOutcome(
        team_id=alice.team_id,
        retry_key="idem-c44-old-2parts",
        person_id="alice",
        kind="knowledge.save_ask_conversation",
        body_digest="sha256:c44-old",
        now=datetime(2026, 12, 18, 13, 5, tzinfo=timezone.utc),
        reply_for=lambda page: {"outcome": "ok", "page_id": page.page_id, "revision": page.revision},
    )
    first = svc.save_ask_conversation(alice, base_slug, old_part1_draft, command_outcome=old_outcome)
    assert first.page is not None
    assert first.page.revision == 1

    # Newer save expands the conversation to 3 parts.
    svc.save_ask_conversation(
        alice,
        part3_slug,
        _saved_draft(
            thread_id="445566778899",
            title="Replay test (Part 3 of 3)",
            part=3,
            part_count=3,
            previous_part=f"[[personal/{part2_slug}]]",
            tags=[ASK_CONVERSATION_PART_TAG],
        ),
    )
    svc.save_ask_conversation(
        alice,
        part2_slug,
        _saved_draft(
            thread_id="445566778899",
            title="Replay test (Part 2 of 3)",
            part=2,
            part_count=3,
            previous_part=f"[[personal/{base_slug}]]",
            next_part=f"[[personal/{part3_slug}]]",
            tags=[ASK_CONVERSATION_PART_TAG],
        ),
    )
    new_outcome = CommandOutcome(
        team_id=alice.team_id,
        retry_key="idem-c44-new-3parts",
        person_id="alice",
        kind="knowledge.save_ask_conversation",
        body_digest="sha256:c44-new",
        now=datetime(2026, 12, 18, 13, 6, tzinfo=timezone.utc),
        reply_for=lambda page: {"outcome": "ok", "page_id": page.page_id, "revision": page.revision},
    )
    second = svc.save_ask_conversation(
        alice,
        base_slug,
        _saved_draft(
            thread_id="445566778899",
            title="Replay test (Part 1 of 3)",
            part=1,
            part_count=3,
            next_part=f"[[personal/{part2_slug}]]",
            tags=[ASK_CONVERSATION_TAG],
        ),
        command_outcome=new_outcome,
    )
    assert second.page is not None
    assert second.page.revision == 2
    assert svc.read(alice, f"personal/{part3_slug}").page.status is PageStatus.ACTIVE

    # Replay the older 2-part command directly: it MUST raise OutcomeAlreadyStored BEFORE any archival,
    # leaving Part 3 active and Part 1 at revision 2.
    with pytest.raises(OutcomeAlreadyStored) as exc_info:
        svc.save_ask_conversation(alice, base_slug, old_part1_draft, command_outcome=old_outcome)
    assert exc_info.value.reply["revision"] == 1
    assert svc.read(alice, f"personal/{part3_slug}").page.status is PageStatus.ACTIVE
    assert svc.read(alice, f"personal/{base_slug}").page.revision == 2


def test_save_ask_conversation_allows_generated_card_like_thread_ids_and_blocks_raw_card_thread_id(
    svc: KnowledgeService,
) -> None:
    alice = person("alice")

    # Hex-letter-bounded and all-digit generated ask_<16hex> thread_ids save cleanly,
    # and can also be archived and restored unchanged without hitting sensitive_content (C11).
    for slug_suffix, thread_id in (
        ("diners", "ask_c36487679880218d"),
        ("alldig", "ask_4111111111111111"),
    ):
        slug = f"ask-20261217-2100-{slug_suffix}"
        saved = svc.save_ask_conversation(
            alice,
            slug,
            _saved_draft(thread_id=thread_id),
        )
        assert saved.page is not None
        archived = svc.archive(
            alice,
            saved.page.reference(),
            base_revision=saved.page.revision,
            reason="Archive for restore check",
        ).page
        assert archived.status is PageStatus.ARCHIVED
        restored = svc.write(
            alice,
            archived.reference(),
            DraftInput(
                title=archived.title,
                summary=archived.summary,
                tags=list(archived.tags),
                body=archived.body,
            ),
            base_revision=archived.revision,
            change_summary="Restore saved Ask conversation",
        ).page
        assert restored.status is PageStatus.ACTIVE

    # A non-generated raw card number smuggled into thread_id is still refused.
    with pytest.raises(KnowledgeError) as err:
        svc.save_ask_conversation(
            alice,
            "ask-20261217-2100-rawcard",
            _saved_draft(thread_id="4111111111111111"),
        )
    assert err.value.code == CODE_SENSITIVE
