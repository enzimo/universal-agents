"""Who may write where, and what stays private: the knowledge service's rules."""

from __future__ import annotations

import pytest

from custom_messages.records.knowledge import (
    CODE_INVALID,
    CODE_NOT_FOUND,
    CODE_REVIEW_REQUIRED,
    CODE_SCOPE,
    CODE_SENSITIVE,
    KnowledgeError,
)
from knowledge_base.service import PERSONAL_OVERLAP_KIND, DraftInput, KnowledgeService
from ua_kernel.knowledge.vocabulary import ContributionKind, ContributionStatus
from runtime_settings.knowledge import KnowledgeSettings
from storage.knowledge_repository import create_knowledge_repository
from tests.knowledge_support import agent, knowledge_storage, person

ALICE_MEMORY = "Alice is recovering from knee surgery and prefers no stairs"


@pytest.fixture
def svc(tmp_path):
    with knowledge_storage("sqlite", tmp_path) as settings:
        repository = create_knowledge_repository(settings)
        yield KnowledgeService(
            repository,
            settings=KnowledgeSettings(),
            personal_texts=lambda person_id: [ALICE_MEMORY] if person_id == "alice" else [],
        )


def draft(body: str, title: str = "Page") -> DraftInput:
    return DraftInput(title=title, body=body)


def test_personal_always_means_the_actors_own_person(svc):
    alice, bob = agent("w1", person="alice"), agent("w2", person="bob")
    svc.write(alice, "personal/travel", draft("Window seats."))
    svc.write(bob, "personal/travel", draft("Aisle seats."))
    assert svc.read(alice, "personal/travel").page.body == "Window seats."
    assert svc.read(bob, "personal/travel").page.body == "Aisle seats."
    with pytest.raises(KnowledgeError) as nobody:
        svc.write(agent("sys"), "personal/travel", draft("x"))
    assert nobody.value.code == CODE_SCOPE
    with pytest.raises(KnowledgeError) as no_space:
        svc.read(agent("sys"), "travel")
    assert no_space.value.code == CODE_INVALID


def test_team_changes_from_a_persons_work_wait_for_review_and_stay_private(svc):
    system = agent("sys")
    page = svc.write(system, "team/ci", draft("CI runs on push.")).page
    alice = agent("w1", person="alice")
    result = svc.write(alice, "team/ci", draft("CI runs on push and nightly."), base_revision=page.revision)
    assert result.pending and result.contribution.kind is ContributionKind.EDIT
    assert svc.read(system, "team/ci").page.body == "CI runs on push."
    new = svc.write(alice, "team/new-page", draft("Brand new."))
    assert new.pending and new.contribution.kind is ContributionKind.CREATE
    with pytest.raises(KnowledgeError):
        svc.read(system, "team/new-page")
    # Visible in Alice's work only.
    assert svc.read(alice, "team/ci").pending_contributions[0].contribution_id == result.contribution.contribution_id
    assert svc.read(agent("w2", person="bob"), "team/ci").pending_contributions == []
    assert svc.list_contributions(agent("w2", person="bob")) == []


def test_another_persons_work_cannot_see_or_decide_a_contribution(svc):
    system = agent("sys")
    page = svc.write(system, "team/ci", draft("CI.")).page
    pending = svc.write(agent("w1", person="alice"), "team/ci", draft("Changed."), base_revision=page.revision).contribution
    bob_curator = agent("curator", person="bob", agent_type="KnowledgeCuratorAgent")
    for attempt in (
        lambda: svc.get_contribution(bob_curator, pending.contribution_id),
        lambda: svc.publish_contribution(bob_curator, pending.contribution_id),
        lambda: svc.reject_contribution(bob_curator, pending.contribution_id, reason="no"),
        lambda: svc.publish_contribution(system, pending.contribution_id),
    ):
        with pytest.raises(KnowledgeError) as refused:
            attempt()
        assert refused.value.code == CODE_NOT_FOUND
    with pytest.raises(KnowledgeError) as missing:
        svc.get_contribution(agent("w1", person="alice"), "kb_contrib_missing")
    assert missing.value.message.startswith("There is no contribution") and refused.value.code == missing.value.code


def test_overlap_with_personal_memories_is_flagged_for_review(svc):
    alice = agent("w1", person="alice")
    svc.write(alice, "personal/health", draft("Doctor visit every Monday morning at the clinic."))
    page = svc.write(agent("sys"), "team/offsite", draft("Offsite plan.")).page
    copied_memory = svc.write(
        alice, "team/offsite", draft("Offsite plan. Alice is recovering from knee surgery."), base_revision=page.revision
    )
    assert PERSONAL_OVERLAP_KIND in copied_memory.contribution.review_kinds
    copied_page = svc.write(alice, "team/schedule", draft("Standup moved: doctor visit every Monday morning."))
    assert PERSONAL_OVERLAP_KIND in copied_page.contribution.review_kinds
    unrelated = svc.write(alice, "team/tools", draft("We use ruff for linting."))
    assert unrelated.contribution.review_kinds == ()


def test_system_work_cannot_publish_contact_details_and_people_must_confirm(svc):
    with pytest.raises(KnowledgeError) as system:
        svc.write(agent("sys"), "team/vendor", draft("Support: help@vendor.example.com"))
    assert system.value.code == CODE_REVIEW_REQUIRED and system.value.details["review_kinds"] == ["email_address"]
    alice = person("alice")
    with pytest.raises(KnowledgeError) as unconfirmed:
        svc.write(alice, "team/vendor", draft("Support: help@vendor.example.com"))
    assert unconfirmed.value.code == CODE_REVIEW_REQUIRED
    saved = svc.write(alice, "team/vendor", draft("Support: help@vendor.example.com"), confirm_review=True)
    assert saved.page.revision == 1 and saved.review_kinds == ("email_address",)
    # Contact details in a person's own space need no review.
    assert svc.write(agent("w1", person="alice"), "personal/contacts", draft("Dentist: +1 415-555-0132")).page


def test_blocked_content_is_refused_in_every_space_and_again_when_publishing(svc):
    alice = agent("w1", person="alice")
    for reference in ("personal/creds", "team/creds"):
        with pytest.raises(KnowledgeError) as refused:
            svc.write(alice, reference, draft("db password: hunter22"))
        assert refused.value.code == CODE_SENSITIVE
        assert "hunter22" not in refused.value.message
    pending = svc.write(alice, "team/howto", draft("Ask the team lead.")).contribution
    curator = agent("curator", person="alice", agent_type="KnowledgeCuratorAgent")
    with pytest.raises(KnowledgeError) as on_publish:
        svc.publish_contribution(curator, pending.contribution_id, draft=DraftInput(body="Token: ghp_abcdefghijklmnopqrstuvwxyz0123"))
    assert on_publish.value.code == CODE_SENSITIVE
    assert svc.get_contribution(curator, pending.contribution_id).status is ContributionStatus.PENDING


def test_team_pages_never_link_into_a_personal_space(svc):
    system = agent("sys")
    svc.write(agent("w1", person="alice"), "personal/secret-plan", draft("Mine."))
    svc.write(system, "team/plan", draft("See [[personal/secret-plan]] and [[team/roadmap]] and [[roadmap]]."))
    view = svc.read(agent("w1", person="alice"), "personal/secret-plan")
    assert view.backlinks == []


def test_change_summaries_and_archive_reasons_are_checked_like_page_text(svc):
    system = agent("sys")
    page = svc.write(system, "team/db", draft("How to reach the database.")).page
    with pytest.raises(KnowledgeError) as summary:
        svc.write(system, "team/db", draft("Updated."), base_revision=page.revision, change_summary="new password: hunter22")
    assert summary.value.code == CODE_SENSITIVE
    with pytest.raises(KnowledgeError) as reason:
        svc.archive(system, "team/db", base_revision=page.revision, reason="token ghp_abcdefghijklmnopqrstuvwxyz0123 rotated")
    assert reason.value.code == CODE_SENSITIVE
    with pytest.raises(KnowledgeError) as contact:
        svc.archive(system, "team/db", base_revision=page.revision, reason="Ask alice@example.com")
    assert contact.value.code == CODE_REVIEW_REQUIRED


def test_publishing_writes_a_fixed_history_entry_and_names_new_pages_from_the_reviewed_title(svc):
    alice = agent("w1", person="alice")
    curator = agent("curator", person="alice", agent_type="KnowledgeCuratorAgent")
    page = svc.write(agent("sys"), "team/ci", draft("CI runs on push.")).page
    edit = svc.write(alice, "team/ci", draft("CI runs on push and nightly."), base_revision=page.revision,
                     change_summary="Alice asked for this after her surgery").contribution
    svc.publish_contribution(curator, edit.contribution_id)
    history = svc.history(agent("sys"), "team/ci")[1]
    assert history[0].change_summary == "Edit published after review"
    assert all("surgery" not in revision.change_summary for revision in history)

    # A proposed page name is never published unless the reviewer repeats it.
    named = svc.write(alice, "team/alices-surgery-release-notes", draft("Tag before deploying.", title="Alice's notes")).contribution
    published = svc.publish_contribution(curator, named.contribution_id, draft=DraftInput(title="Release tagging")).page
    assert published.reference() == "team/release-tagging"
    assert svc.history(agent("sys"), "team/release-tagging")[1][0].change_summary == "New page published after review"
    with pytest.raises(KnowledgeError):
        svc.read(agent("sys"), "team/alices-surgery-release-notes")
    chosen = svc.write(alice, "team/x", draft("Rotate on-call weekly.", title="On-call")).contribution
    assert svc.publish_contribution(curator, chosen.contribution_id, page="on-call-rota").page.reference() == "team/on-call-rota"
    note = svc.add_note(alice, "team/ci", "Weekly run is slow.").contribution
    with pytest.raises(KnowledgeError) as only_new:
        svc.publish_contribution(curator, note.contribution_id, page="other")
    assert only_new.value.code == CODE_INVALID


def test_the_person_publishes_a_new_page_under_the_proposed_name_so_links_between_proposals_work(svc):
    alice = agent("w1", person="alice")
    index = svc.write(alice, "team/useful-tools", draft("See [[team/tool-dnd-kit]].", title="Useful tools")).contribution
    tool = svc.write(alice, "team/tool-dnd-kit", draft("Drag and drop.", title="dnd-kit")).contribution
    assert svc.publish_contribution(person("alice"), tool.contribution_id).page.reference() == "team/tool-dnd-kit"
    # An edited title does not rename the page; an explicit name still does.
    published = svc.publish_contribution(person("alice"), index.contribution_id, draft=DraftInput(title="Tools we use"))
    assert published.page.reference() == "team/useful-tools"
    assert svc.page_links(published.page, published.page.body)[0].exists
    renamed = svc.write(alice, "team/x", draft("Rotate weekly.", title="On-call")).contribution
    assert svc.publish_contribution(person("alice"), renamed.contribution_id, page="on-call-rota").page.reference() == "team/on-call-rota"


@pytest.mark.parametrize("page,tags", [("team/123-45-6789", []),("safe", ["password: hunter22"]), ("safe", ["123///45///6789"])])
def test_publishing_rechecks_reviewed_metadata_and_keeps_a_refused_contribution_pending(svc, page, tags):
    alice = agent("writer", person="alice")
    pending = svc.write(alice, "team/proposal", DraftInput(title="Safe title", body="Safe text.")).contribution
    curator = agent("curator", person="alice", agent_type="KnowledgeCuratorAgent")
    with pytest.raises(KnowledgeError) as refused:
        svc.publish_contribution(curator, pending.contribution_id, page=page, draft=DraftInput(tags=tags))
    assert refused.value.code == CODE_SENSITIVE
    assert "hunter22" not in str(refused.value.payload())
    assert svc.get_contribution(alice, pending.contribution_id).status is ContributionStatus.PENDING
    assert svc.search(agent("sys"), query="") == []


def test_metadata_cannot_hide_a_configured_blocked_pattern_by_normalizing_it(tmp_path):
    with knowledge_storage("sqlite", tmp_path) as settings:
        svc = KnowledgeService(
            create_knowledge_repository(settings),
            settings=KnowledgeSettings(sensitive_content={"blocked_patterns": [{"name": "project", "pattern": "bluebird"}]}),
        )
        with pytest.raises(KnowledgeError) as refused:
            svc.write(agent("sys"), "team/BLUEBIRD", DraftInput(title="Safe", body="Safe."))
        assert refused.value.code == CODE_SENSITIVE


def test_a_reviewed_page_name_cannot_choose_a_personal_space(svc):
    alice = agent("writer", person="alice")
    pending = svc.write(alice, "team/proposal", DraftInput(title="Safe", body="Safe.")).contribution
    with pytest.raises(KnowledgeError) as refused:
        svc.publish_contribution(person("alice"), pending.contribution_id, page="personal/proposal")
    assert refused.value.code == CODE_INVALID
    assert svc.get_contribution(alice, pending.contribution_id).status is ContributionStatus.PENDING


def test_topic_path_validation_topic_only_edit_and_preservation_across_all_lifecycle_ops(svc):
    """Topic paths validate strictly, allow topic-only edits under agent limits, and survive archive/restore/revert/merge/publish."""
    system = agent("sys")
    alice = agent("w1", person="alice")
    curator = agent("curator", person="alice", agent_type="KnowledgeCuratorAgent")

    # Cross-space, traversal, and overly deep paths are rejected.
    for bad in ("personal/ops", "team/../secret", "team/a/b/c/d", "team/"):
        with pytest.raises(KnowledgeError) as err:
            svc.write(system, "team/bad-topic", DraftInput(title="Bad", body="Text.", topic_path=bad))
        assert err.value.code == CODE_INVALID

    # System actor cannot filter personal/ topic paths.
    with pytest.raises(KnowledgeError) as scope_err:
        svc.search(system, query="", topic_path="personal/travel")
    assert scope_err.value.code == CODE_SCOPE

    # Conflicting space and topic_path are refused.
    with pytest.raises(KnowledgeError) as conflict_err:
        svc.search(alice, query="", space="team", topic_path="personal/travel")
    assert conflict_err.value.code == CODE_INVALID

    # Sensitive content in topic_path is refused via _page_texts and pre-normalization check.
    with pytest.raises(KnowledgeError) as sensitive_err:
        svc.write(system, "team/sec", DraftInput(title="Sec", body="Safe.", topic_path="team/123-45-6789"))
    assert sensitive_err.value.code == CODE_SENSITIVE

    # Topic-only edit on an existing uncategorized page succeeds under agent limits (not refused by _check_repeat).
    created = svc.write(system, "team/runbook", DraftInput(title="Runbook", body="Steps to ship.")).page
    assert created.topic_path == ""
    categorized = svc.write(
        system,
        "team/runbook",
        DraftInput(topic_path="engineering/deployments"),
        base_revision=created.revision,
        change_summary="Categorize page",
    ).page
    assert categorized.topic_path == "team/engineering/deployments"
    assert categorized.revision == 2

    # Archive and restore preserve topic_path.
    archived = svc.archive(system, "team/runbook", base_revision=categorized.revision, reason="Temporary pause").page
    assert archived.topic_path == "team/engineering/deployments"
    restored = svc.write(system, "team/runbook", DraftInput(), base_revision=archived.revision).page
    assert restored.topic_path == "team/engineering/deployments"

    # Edit topic, then revert back to revision 2 restores revision 2's topic_path.
    retopic = svc.write(
        system,
        "team/runbook",
        DraftInput(topic_path="team/ops/releases"),
        base_revision=restored.revision,
    ).page
    assert retopic.topic_path == "team/ops/releases"
    reverted = svc.revert(
        system,
        "team/runbook",
        to_revision=2,
        base_revision=retopic.revision,
        reason="Restore engineering topic",
    ).page
    assert reverted.topic_path == "team/engineering/deployments"

    # Merge preserves both source's archived topic_path and target's topic_path.
    dup = svc.write(
        system,
        "team/runbook-old",
        DraftInput(title="Old Runbook", body="Old steps.", topic_path="team/legacy/deploys"),
    ).page
    merged = svc.merge(
        system,
        "team/runbook-old",
        "team/runbook",
        DraftInput(body="Merged steps."),
        base_revision=reverted.revision,
        source_revision=dup.revision,
    )
    assert merged.source.topic_path == "team/legacy/deploys"
    assert merged.target.topic_path == "team/engineering/deployments"

    # Contribution proposal and publication preserve topic_path.
    contrib = svc.write(
        alice,
        "team/new-topic-page",
        DraftInput(title="New Topic Page", body="Useful team steps.", topic_path="team/platform/ci"),
    ).contribution
    assert contrib is not None and contrib.topic_path == "team/platform/ci"
    published = svc.publish_contribution(curator, contrib.contribution_id).page
    assert published is not None and published.topic_path == "team/platform/ci"


def test_publish_revert_and_merge_preserve_topics_across_upgrade_sequences(svc):
    """Publishing an uncategorized pending edit, reverting to an earlier uncategorized rev, or merging into an uncategorized target keeps topics intact."""
    system = agent("sys")
    alice = agent("w1", person="alice")
    curator = agent("curator", person="alice", agent_type="KnowledgeCuratorAgent")

    # 1. Pending edit created before categorization (topic_path="") published after page gets categorized keeps the page's topic.
    v1 = svc.write(system, "team/release-plan", DraftInput(title="Release Plan", body="Initial steps.")).page
    assert v1.topic_path == ""
    pending_edit = svc.write(
        alice,
        "team/release-plan",
        DraftInput(body="Initial steps with canary checks."),
        base_revision=v1.revision,
    ).contribution
    assert pending_edit is not None and pending_edit.topic_path == ""
    v2 = svc.write(
        system,
        "team/release-plan",
        DraftInput(topic_path="team/engineering/releases"),
        base_revision=v1.revision,
    ).page
    assert v2.revision == 2 and v2.topic_path == "team/engineering/releases"
    published = svc.publish_contribution(
        curator,
        pending_edit.contribution_id,
        draft=DraftInput(body="Merged steps with canary checks."),
        base_revision=v2.revision,
    ).page
    assert published is not None and published.topic_path == "team/engineering/releases"

    # 2. Reverting a bad body edit back to uncategorized rev 1 keeps the current topic and reports topic_preserved=True.
    bad_edit = svc.write(
        system,
        "team/release-plan",
        DraftInput(body="Accidental bad body."),
        base_revision=published.revision,
    ).page
    revert_res = svc.revert(
        system,
        "team/release-plan",
        to_revision=1,
        base_revision=bad_edit.revision,
        reason="Undo bad body edit",
    )
    assert revert_res.page is not None
    assert revert_res.page.body == "Initial steps."
    assert revert_res.page.topic_path == "team/engineering/releases"
    assert revert_res.topic_preserved is True

    # 3. Merging a categorized source into an uncategorized target inherits source's topic; explicit override also works.
    target_uncat = svc.write(system, "team/deploy-target", DraftInput(title="Deploy Target", body="Target text.")).page
    src_cat = svc.write(
        system,
        "team/deploy-source",
        DraftInput(title="Deploy Source", body="Source text.", topic_path="team/ops/deploys"),
    ).page
    merged = svc.merge(
        system,
        "team/deploy-source",
        "team/deploy-target",
        DraftInput(body="Combined text."),
        base_revision=target_uncat.revision,
        source_revision=src_cat.revision,
    )
    assert merged.target.topic_path == "team/ops/deploys"
    assert merged.source.topic_path == "team/ops/deploys"

    # 4. A CREATE proposal with no topic_path merged into an existing categorized page
    # keeps the existing page's topic unless draft.topic_path overrides it.
    create_contrib = svc.write(
        alice,
        "team/merge-target-page",
        DraftInput(title="Merge Target", body="Proposed body."),
    ).contribution
    assert create_contrib is not None and create_contrib.topic_path == ""
    existing_cat = svc.write(
        system,
        "team/merge-target-page",
        DraftInput(title="Merge Target", body="Existing body.", topic_path="team/engineering/architecture"),
    ).page
    published_merge = svc.publish_contribution(
        curator,
        create_contrib.contribution_id,
        draft=DraftInput(body="Combined existing and proposed body."),
        base_revision=existing_cat.revision,
        page="team/merge-target-page",
    ).page
    assert published_merge is not None
    assert published_merge.page_id == existing_cat.page_id
    assert published_merge.topic_path == "team/engineering/architecture"

    # 5. An intentional topic clear (proposed against a categorized revision) still clears.
    clear_contrib = svc.write(
        alice,
        "team/merge-target-page",
        DraftInput(topic_path=""),
        base_revision=published_merge.revision,
    ).contribution
    assert clear_contrib is not None
    assert svc.effective_contribution_topic(clear_contrib, published_merge) == ""
    cleared = svc.publish_contribution(
        curator,
        clear_contrib.contribution_id,
        base_revision=published_merge.revision,
    ).page
    assert cleared is not None and cleared.topic_path == ""


def test_cross_team_actor_cannot_read_publish_reject_or_withdraw_another_teams_contribution(svc):
    from dataclasses import replace

    team_b_system = replace(agent("sys"), team_id="team_other")
    team_b_alice = replace(agent("w1", person="alice"), team_id="team_other")
    team_b_person = replace(person("alice"), team_id="team_other")
    team_a_person = person("alice")
    team_a_curator = agent("curator", person="alice", agent_type="KnowledgeCuratorAgent")

    existing_b = svc.write(team_b_system, "team/ci", draft("Team B CI.")).page
    create_contrib = svc.write(team_b_alice, "team/secret-plan", draft("Team B private plan.")).contribution
    edit_contrib = svc.write(
        team_b_alice, "team/ci", draft("Team B updated CI."), base_revision=existing_b.revision
    ).contribution
    assert create_contrib is not None and edit_contrib is not None

    for actor in (team_a_person, team_a_curator):
        for contrib_id in (create_contrib.contribution_id, edit_contrib.contribution_id):
            for attempt in (
                lambda a=actor, cid=contrib_id: svc.get_contribution(a, cid),
                lambda a=actor, cid=contrib_id: svc.publish_contribution(a, cid),
                lambda a=actor, cid=contrib_id: svc.reject_contribution(a, cid, reason="wrong team"),
                lambda a=actor, cid=contrib_id: svc.withdraw_contribution(a, cid),
            ):
                with pytest.raises(KnowledgeError) as refused:
                    attempt()
                assert refused.value.code == CODE_NOT_FOUND

    # Neither team's pages nor Team B's pending contributions were altered.
    with pytest.raises(KnowledgeError) as missing_in_a:
        svc.read(team_a_person, "team/secret-plan")
    assert missing_in_a.value.code == CODE_NOT_FOUND
    assert svc.read(team_b_system, "team/ci").page.body == "Team B CI."
    assert svc.get_contribution(team_b_person, create_contrib.contribution_id).status is ContributionStatus.PENDING
    assert svc.get_contribution(team_b_person, edit_contrib.contribution_id).status is ContributionStatus.PENDING
