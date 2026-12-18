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
