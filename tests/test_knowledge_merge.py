"""Merging knowledge pages, merged names leading to their target, and freezes, on SQLite and PostgreSQL."""

from __future__ import annotations


import pytest

from custom_messages.records.knowledge import (
    CODE_CONFLICT,
    CODE_INVALID,
    CODE_MERGED,
    CODE_REVIEW_REQUIRED,
    CODE_SCOPE,
    CODE_SENSITIVE,
    KnowledgeError,
)
from knowledge_base.service import DraftInput, KnowledgeService
from ua_kernel.knowledge.vocabulary import ChangeKind, ContributionStatus, PageStatus
from runtime_settings.knowledge import KnowledgeSettings
from ua_kernel.knowledge.limits import KnowledgeWriteLimits
from storage.knowledge_repository import create_knowledge_repository
from tests.knowledge_support import BACKENDS, NOW, agent, knowledge_storage


class Clock:
    def __init__(self) -> None:
        self.now = NOW

    def __call__(self):
        return self.now


@pytest.fixture(params=BACKENDS)
def store(request, tmp_path):
    with knowledge_storage(request.param, tmp_path) as settings:
        yield create_knowledge_repository(settings)


def service(store, clock=None, **limits) -> KnowledgeService:
    settings = KnowledgeSettings(limits=KnowledgeWriteLimits(**limits)) if limits else KnowledgeSettings()
    return KnowledgeService(store, settings=settings, clock=clock or Clock())


def draft(body: str, title: str = "") -> DraftInput:
    return DraftInput(title=title, body=body)


SYSTEM = agent("sys", agent_type="KnowledgeCuratorAgent")


def _two_pages(svc: KnowledgeService):
    kept = svc.write(SYSTEM, "team/release-process", draft("Tag, then deploy.", "Release process")).page
    extra = svc.write(SYSTEM, "team/release-steps", draft("Run CI before tagging.", "Release steps")).page
    return kept, extra


def _merge(svc, actor, kept, extra, body="Run CI, tag, then deploy.", **fields):
    return svc.merge(
        actor, extra.reference(), kept.reference(), DraftInput(body=body, **fields),
        base_revision=kept.revision, source_revision=extra.revision,
    )


def test_a_merge_keeps_one_page_and_the_old_name_leads_to_it(store):
    svc = service(store)
    kept, extra = _two_pages(svc)
    linking = svc.write(SYSTEM, "team/handbook", draft("See [[release-steps]].", "Handbook")).page
    svc.add_note(SYSTEM, extra.reference(), "Tag from main only.")
    proposal = svc.write(agent("w", person="alice"), extra.reference(), draft("Run CI twice."), base_revision=extra.revision)

    result = _merge(svc, SYSTEM, kept, extra, title="Releasing")

    assert (result.target.revision, result.target.title, result.target.body) == (2, "Releasing", "Run CI, tag, then deploy.")
    assert result.source.status is PageStatus.ARCHIVED and result.source.revision == 2
    [target_entry] = store.list_revisions(kept.page_id, limit=1)
    [source_entry] = store.list_revisions(extra.page_id, limit=1)
    # Fixed history text from trusted code, naming the other page.
    assert (target_entry.change_kind, target_entry.change_summary) == (
        ChangeKind.MERGE, "Merged Release steps (team/release-steps) into this page"
    )
    assert (source_entry.change_kind, source_entry.change_summary) == (
        ChangeKind.MERGE, "Merged into Releasing (team/release-process)"
    )
    assert source_entry.body == "Run CI before tagging.", "the source keeps its text in its archived revision"

    view = svc.read(SYSTEM, "team/release-steps")
    assert view.page.page_id == kept.page_id and view.redirected_from == "team/release-steps"
    assert [n.body for n in view.open_notes] == ["Tag from main only."], "open notes moved to the target"
    assert [p.page_id for p in view.backlinks] == [linking.page_id], "links to the old name count as links here"
    assert svc.history(SYSTEM, "team/release-steps")[0].page_id == kept.page_id
    assert svc.problems(SYSTEM).broken_links == []
    assert [hit.page.reference() for hit in svc.search(SYSTEM, query="deploy")] == ["team/release-process"]

    # The pending proposal for the old page now targets the kept page, proposed
    # against its text before the merge, so publishing it unchanged conflicts.
    moved = store.get_contribution(proposal.contribution.contribution_id)
    assert (moved.page_id, moved.slug, moved.base_revision, moved.status) == (
        kept.page_id, "release-process", kept.revision, ContributionStatus.PENDING
    )
    curator_for_alice = agent("curator", person="alice", agent_type="KnowledgeCuratorAgent")
    with pytest.raises(KnowledgeError) as conflict:
        svc.publish_contribution(curator_for_alice, moved.contribution_id)
    assert conflict.value.code == CODE_CONFLICT
    published = svc.publish_contribution(
        curator_for_alice, moved.contribution_id, draft=draft("Run CI twice, tag, then deploy."), base_revision=2
    )
    assert published.page.page_id == kept.page_id and published.page.revision == 3


def test_stale_revisions_change_nothing(store):
    svc = service(store)
    kept, extra = _two_pages(svc)
    svc.write(SYSTEM, extra.reference(), draft("Run CI, then tag."), base_revision=extra.revision)
    with pytest.raises(KnowledgeError) as stale_source:
        _merge(svc, SYSTEM, kept, extra)
    assert stale_source.value.code == CODE_CONFLICT and stale_source.value.details["current_revision"] == 2
    with pytest.raises(KnowledgeError) as stale_target:
        svc.merge(SYSTEM, extra.reference(), kept.reference(), draft("x"), base_revision=7, source_revision=2)
    assert stale_target.value.code == CODE_CONFLICT
    assert store.get_page_by_id(kept.page_id).revision == 1
    assert store.get_page_by_id(extra.page_id).status is PageStatus.ACTIVE
    assert store.get_redirect_target(extra.key) is None


def test_merged_text_is_checked_like_any_write(store):
    svc = service(store)
    kept, extra = _two_pages(svc)
    with pytest.raises(KnowledgeError) as secret:
        _merge(svc, SYSTEM, kept, extra, body="Deploy with password: hunter22hunter")
    assert secret.value.code == CODE_SENSITIVE
    with pytest.raises(KnowledgeError) as flagged:
        _merge(svc, SYSTEM, kept, extra, body="Ask ana@example.com before tagging.")
    assert flagged.value.code == CODE_REVIEW_REQUIRED, "work for nobody cannot put contact details on team pages"
    with pytest.raises(KnowledgeError) as empty:
        _merge(svc, SYSTEM, kept, extra, body="  ")
    assert empty.value.code == CODE_INVALID
    assert store.get_page_by_id(extra.page_id).status is PageStatus.ACTIVE


def test_a_persons_run_merges_only_their_own_pages(store):
    svc = service(store)
    kept, extra = _two_pages(svc)
    curator_for_alice = agent("curator", person="alice", agent_type="KnowledgeCuratorAgent")
    with pytest.raises(KnowledgeError) as team:
        _merge(svc, curator_for_alice, kept, extra)
    assert team.value.code == CODE_SCOPE

    tea = svc.write(curator_for_alice, "personal/tea", draft("Green tea.", "Tea")).page
    more = svc.write(curator_for_alice, "personal/tea-notes", draft("Sencha first.", "Tea notes")).page
    merged = _merge(svc, curator_for_alice, tea, more, body="Green tea, sencha first.")
    assert merged.target.reference() == "personal/tea"
    assert svc.read(curator_for_alice, "personal/tea-notes").page.page_id == tea.page_id
    # Another person's work cannot reach Alice's merged name: personal/ is always their own space.
    with pytest.raises(KnowledgeError):
        svc.read(agent("w", person="bob"), "personal/tea-notes")

    with pytest.raises(KnowledgeError) as across:
        svc.merge(curator_for_alice, "personal/tea", "team/release-process", draft("x"), base_revision=1, source_revision=2)
    assert across.value.code == CODE_INVALID and "same space" in across.value.message
    with pytest.raises(KnowledgeError) as itself:
        svc.merge(SYSTEM, "team/release-process", "team/release-process", draft("x"), base_revision=1, source_revision=1)
    assert itself.value.code == CODE_INVALID


def test_a_merged_name_is_never_reused_for_a_new_page_but_edits_reach_the_target(store):
    svc = service(store)
    kept, extra = _two_pages(svc)
    _merge(svc, SYSTEM, kept, extra)
    with pytest.raises(KnowledgeError) as reused:
        svc.write(SYSTEM, "team/release-steps", draft("A new topic.", "Release steps"))
    assert reused.value.code == CODE_MERGED and reused.value.details["redirects_to"] == "team/release-process"
    # A proposed new page whose title makes the merged name is refused when published.
    proposal = svc.write(agent("w", person="alice"), "team/other", draft("New steps.", "Release steps")).contribution
    with pytest.raises(KnowledgeError) as published:
        svc.publish_contribution(agent("c", person="alice"), proposal.contribution_id)
    assert published.value.code == CODE_MERGED
    edited = svc.write(SYSTEM, "team/release-steps", draft("Edited by the old name."), base_revision=2).page
    assert edited.page_id == kept.page_id and edited.revision == 3
    noted = svc.add_note(SYSTEM, "team/release-steps", "A note by the old name.")
    assert noted.note.page_id == kept.page_id
