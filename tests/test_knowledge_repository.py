"""The knowledge store on real SQLite and PostgreSQL: one contract, both databases."""

from __future__ import annotations

from datetime import timedelta

import pytest

from custom_messages.records.knowledge import (
    CODE_CONFLICT,
    CODE_EXISTS,
    CODE_FROZEN,
    CODE_LIMIT,
    CODE_NOT_PENDING,
    KnowledgeError,
)
from knowledge_base.service import DraftInput, KnowledgeService
from ua_kernel.knowledge.vocabulary import ContributionStatus, KnowledgeSpace
from runtime_settings.knowledge import KnowledgeSettings
from ua_kernel.knowledge.limits import KnowledgeWriteLimits
from storage.knowledge_repository import (
    KNOWLEDGE_TABLE_COLUMNS,
    create_knowledge_repository,
)
from tests.knowledge_support import BACKENDS, NOW, agent, knowledge_storage, person


class Clock:
    def __init__(self) -> None:
        self.now = NOW

    def __call__(self):
        return self.now

    def advance(self, **delta) -> None:
        self.now = self.now + timedelta(**delta)


@pytest.fixture(params=BACKENDS)
def store(request, tmp_path):
    with knowledge_storage(request.param, tmp_path) as settings:
        yield create_knowledge_repository(settings)


def service(repository, clock=None, **limits) -> KnowledgeService:
    settings = KnowledgeSettings(limits=KnowledgeWriteLimits(**limits)) if limits else KnowledgeSettings()
    return KnowledgeService(repository, settings=settings, clock=clock or Clock())


def draft(body: str, title: str = "Release process", **fields) -> DraftInput:
    return DraftInput(title=title, body=body, **fields)


def test_columns_match_the_created_tables(store):
    for table, columns in KNOWLEDGE_TABLE_COLUMNS.items():
        rows = store.export_rows(table)
        assert rows == []
    # Insert one of everything and compare the stored columns with the declared ones.
    svc = service(store)
    system = agent("sys")
    page = svc.write(system, "team/release", draft("Run [[ci]] first.")).page
    svc.add_note(system, "team/release", "Also tag it.")
    svc.write(agent("w", person="alice"), "team/release", draft("Changed."), base_revision=page.revision)
    old = svc.write(system, "team/release-steps", draft("Tag.", title="Release steps")).page
    svc.merge(system, "team/release-steps", "team/release", draft("Run [[ci]] first, then tag."),
              base_revision=page.revision, source_revision=old.revision)
    for table, columns in KNOWLEDGE_TABLE_COLUMNS.items():
        rows = store.export_rows(table)
        assert rows, table
        assert tuple(rows[0]) == columns, table


def test_create_edit_and_stale_edit(store):
    svc = service(store)
    system = agent("sys")
    created = svc.write(system, "team/Release Process", draft("Tag, then deploy.", tags=["Release", "release", "CI"])).page
    assert (created.reference(), created.revision, created.tags) == ("team/release-process", 1, ("release", "ci"))
    edited = svc.write(system, "team/release-process", draft("Tag, test, then deploy."), base_revision=1).page
    assert edited.revision == 2 and edited.title == "Release process"
    with pytest.raises(KnowledgeError) as stale:
        svc.write(agent("other"), "team/release-process", draft("Mine."), base_revision=1)
    assert stale.value.code == CODE_CONFLICT and stale.value.details["current_revision"] == 2
    with pytest.raises(KnowledgeError) as exists:
        svc.write(system, "team/release-process", draft("Again."))
    assert exists.value.code == CODE_EXISTS
    revisions = store.list_revisions(edited.page_id, limit=10)
    assert [r.revision for r in revisions] == [2, 1]
    assert store.get_revision(edited.page_id, 1).body == "Tag, then deploy."


def test_search_ranks_all_words_then_widens_and_respects_spaces(store):
    svc = service(store)
    system = agent("sys")
    alice = agent("w", person="alice")
    bob = agent("w2", person="bob")
    svc.write(system, "team/deploy", draft("How to deploy the gateway with docker compose.", title="Deploying"))
    svc.write(system, "team/backup", draft("Nightly backups of the database.", title="Backups"))
    svc.write(alice, "personal/notes", draft("Alice deploys on Fridays.", title="My deploy notes"))

    both = [hit.page.reference() for hit in svc.search(alice, query="deploy")]
    assert set(both) == {"team/deploy", "personal/notes"}
    assert [hit.page.reference() for hit in svc.search(bob, query="deploy")] == ["team/deploy"]
    assert [hit.page.reference() for hit in svc.search(system, query="deploy")] == ["team/deploy"]
    # Stemming: "deploying" finds "deploy".
    assert "team/deploy" in [hit.page.reference() for hit in svc.search(system, query="deploying gateway")]
    # No page has both words, so the search widens to either word.
    widened = {hit.page.reference() for hit in svc.search(system, query="docker backups")}
    assert widened == {"team/deploy", "team/backup"}
    hit = svc.search(system, query="docker")[0]
    assert "[docker]" in hit.snippet.lower()
    # An empty query lists recent pages; query syntax is never passed through.
    assert len(svc.search(system, query="")) == 2
    assert svc.search(system, query='deploy" OR "x*') is not None


def test_backlinks_show_only_pages_the_reader_may_see(store):
    svc = service(store)
    system = agent("sys")
    alice = agent("w", person="alice")
    svc.write(system, "team/ci", draft("CI.", title="CI"))
    svc.write(system, "team/release", draft("See [[ci]].", title="Release"))
    svc.write(alice, "personal/mine", draft("I use [[team/ci]] daily.", title="Mine"))
    team_page = store.get_page(svc.page_key(system, "team/ci"))
    by_alice = {p.reference() for p in store.backlinks(team_page, reader_person_id="alice", limit=10)}
    by_bob = {p.reference() for p in store.backlinks(team_page, reader_person_id="bob", limit=10)}
    assert by_alice == {"team/release", "personal/mine"}
    assert by_bob == {"team/release"}
    by_nobody = {p.reference() for p in store.backlinks(team_page, reader_person_id="", limit=10)}
    assert by_nobody == {"team/release"}
    assert [p.reference() for p in svc.read(system, "team/ci").backlinks] == ["team/release"]


def test_hourly_write_limit_counts_every_write_of_one_agent(store):
    clock = Clock()
    svc = service(store, clock, writes_per_agent_per_hour=3)
    worker = agent("sys")
    svc.write(worker, "team/a", draft("A."))
    svc.write(worker, "team/b", draft("B."))
    svc.add_note(worker, "team/a", "note")
    with pytest.raises(KnowledgeError) as limited:
        svc.write(worker, "team/c", draft("C."))
    assert limited.value.code == CODE_LIMIT and limited.value.details["limit"] == "writes_per_agent_per_hour"
    # Refusals do not count, other agents are unaffected, and the hour passes.
    svc.write(agent("other"), "team/c", draft("C."))
    clock.advance(minutes=61)
    svc.write(worker, "team/d", draft("D."))


def test_edit_war_freezes_the_page_for_agents_but_not_people(store):
    clock = Clock()
    svc = service(store, clock, edit_war_edits=4, page_edits_per_agent=10, edit_war_freeze_minutes=60)
    agents = [agent("a"), agent("b")]
    page = svc.write(agents[0], "team/hot", draft("v0")).page
    for index in range(4):
        page = svc.write(agents[index % 2], "team/hot", draft(f"v{index + 1}"), base_revision=page.revision).page
    with pytest.raises(KnowledgeError) as frozen:
        svc.write(agents[0], "team/hot", draft("v5"), base_revision=page.revision)
    assert frozen.value.code == CODE_FROZEN
    stored = store.get_page_by_id(page.page_id)
    assert stored.frozen_until_utc and stored.revision == page.revision
    with pytest.raises(KnowledgeError) as still:
        svc.write(agent("c"), "team/hot", draft("v5"), base_revision=page.revision)
    assert still.value.code == CODE_FROZEN
    # Notes still work, and a person may edit a frozen page.
    svc.add_note(agent("c"), "team/hot", "I think v2 was right.")
    svc.write(person("alice"), "team/hot", draft("Settled."), base_revision=page.revision)
    clock.advance(minutes=61)
    current = store.get_page_by_id(page.page_id)
    svc.write(agents[0], "team/hot", draft("After the freeze."), base_revision=current.revision)


def test_contributions_are_private_and_publish_once(store):
    svc = service(store)
    system = agent("sys")
    page = svc.write(system, "team/ci", draft("CI runs on push.", title="CI")).page
    alice_work = agent("w", person="alice")
    proposed = svc.write(alice_work, "team/ci", draft("CI runs on push and nightly."), base_revision=page.revision)
    assert proposed.pending and store.get_page_by_id(page.page_id).revision == 1
    contribution = proposed.contribution
    assert [c.contribution_id for c in svc.list_contributions(alice_work)] == [contribution.contribution_id]
    assert svc.list_contributions(agent("w2", person="bob")) == []
    curator = agent("curator", person="alice", agent_type="KnowledgeCuratorAgent")
    published = svc.publish_contribution(curator, contribution.contribution_id)
    assert published.page.revision == 2 and "nightly" in published.page.body
    assert store.get_contribution(contribution.contribution_id).status is ContributionStatus.PUBLISHED
    with pytest.raises(KnowledgeError) as again:
        svc.publish_contribution(curator, contribution.contribution_id)
    assert again.value.code == CODE_NOT_PENDING
    revision = store.get_revision(page.page_id, 2)
    assert revision.contribution_id == contribution.contribution_id and revision.work_person_id == "alice"


def test_transfer_rows_round_trip_with_ids(store, tmp_path):
    svc = service(store)
    svc.write(agent("sys"), "team/ci", draft("CI. See [[release]].", title="CI"))
    svc.write(agent("w", person="alice"), "personal/mine", draft("Mine.", title="Mine"))
    exported = {table: store.export_rows(table) for table in KNOWLEDGE_TABLE_COLUMNS}
    target_settings = None
    from storage.config import resolve_storage_settings

    target_settings = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / "target.db")}})
    target = create_knowledge_repository(target_settings)
    for table, rows in exported.items():
        assert target.import_rows(table, rows) == len(rows)
        assert target.import_rows(table, rows) == 0  # already there: kept as is
    copied = KnowledgeService(target, settings=KnowledgeSettings())
    assert [hit.page.reference() for hit in copied.search(agent("x"), query="ci")] == ["team/ci"]
    assert copied.read(agent("w", person="alice"), "personal/mine").page.space is KnowledgeSpace.PERSONAL


def test_export_snapshot_enforces_space_person_and_redirect_isolation(store):
    from ua_kernel.knowledge.vocabulary import NoteStatus
    from tests.knowledge_support import TEAM

    clock = Clock()
    svc = service(store, clock=clock)
    alice = person("alice")
    bob = person("bob")

    # Team active page (2 revisions + open & resolved note), archived page, and merged team redirect.
    release = svc.write(alice, "team/release", draft("Release v1.", title="Release")).page
    clock.advance(minutes=5)
    release = svc.write(alice, "team/release", draft("Release v2.", title="Release"), base_revision=release.revision).page
    svc.add_note(alice, "team/release", "Open team note.")
    closed = svc.add_note(alice, "team/release", "Resolved team note.").note
    assert closed is not None
    store.resolve_note(closed.note_id, team_id=TEAM, status=NoteStatus.RESOLVED, actor=alice, now=clock())

    retired = svc.write(alice, "team/retired", draft("Old guide.", title="Retired")).page
    svc.archive(alice, "team/retired", base_revision=retired.revision, reason="Replaced")

    legacy_team = svc.write(alice, "team/old-release", draft("Legacy.", title="Old release")).page
    svc.merge(
        alice,
        "team/old-release",
        "team/release",
        draft("Release v3.", title="Release"),
        base_revision=release.revision,
        source_revision=legacy_team.revision,
    )

    # Two people both merge a personal page with the same source slug to different targets.
    alice_target = svc.write(alice, "personal/alice-plan", draft("Alice plan.", title="Alice Plan")).page
    alice_old = svc.write(alice, "personal/old-plan", draft("Alice old.", title="Old Plan")).page
    svc.merge(
        alice,
        "personal/old-plan",
        "personal/alice-plan",
        draft("Alice merged plan.", title="Alice Plan"),
        base_revision=alice_target.revision,
        source_revision=alice_old.revision,
    )
    svc.add_note(alice, "personal/alice-plan", "Alice private note.")

    bob_target = svc.write(bob, "personal/bob-plan", draft("Bob plan.", title="Bob Plan")).page
    bob_old = svc.write(bob, "personal/old-plan", draft("Bob old.", title="Old Plan")).page
    svc.merge(
        bob,
        "personal/old-plan",
        "personal/bob-plan",
        draft("Bob merged plan.", title="Bob Plan"),
        base_revision=bob_target.revision,
        source_revision=bob_old.revision,
    )
    svc.add_note(bob, "personal/bob-plan", "Bob private note.")

    # Alice snapshot with archived, notes, and history: gets team + Alice only, no Bob, no merged source pages.
    alice_snap = store.export_snapshot(
        team_id=TEAM,
        spaces=(KnowledgeSpace.TEAM, KnowledgeSpace.PERSONAL),
        owner_person_id="alice",
        include_archived=True,
        include_notes=True,
        include_history=True,
    )
    alice_refs = {(p.space, p.slug) for p in alice_snap.pages}
    assert alice_refs == {
        (KnowledgeSpace.TEAM, "release"),
        (KnowledgeSpace.TEAM, "retired"),
        (KnowledgeSpace.PERSONAL, "alice-plan"),
    }
    assert (KnowledgeSpace.TEAM, "old-release") not in alice_refs
    assert (KnowledgeSpace.PERSONAL, "old-plan") not in alice_refs
    assert (KnowledgeSpace.PERSONAL, "bob-plan") not in alice_refs
    assert alice_snap.redirects == {
        (KnowledgeSpace.TEAM, "old-release"): (KnowledgeSpace.TEAM, "release"),
        (KnowledgeSpace.PERSONAL, "old-plan"): (KnowledgeSpace.PERSONAL, "alice-plan"),
    }
    release_page = next(p for p in alice_snap.pages if p.slug == "release")
    assert [n.body for n in alice_snap.notes_by_page_id[release_page.page_id]] == ["Open team note."]
    assert [r.revision for r in alice_snap.revisions_by_page_id[release_page.page_id]] == [1, 2, 3]
    alice_personal_page = next(p for p in alice_snap.pages if p.slug == "alice-plan")
    assert [n.body for n in alice_snap.notes_by_page_id[alice_personal_page.page_id]] == ["Alice private note."]
    assert bob_target.page_id not in alice_snap.notes_by_page_id
    assert bob_target.page_id not in alice_snap.revisions_by_page_id

    # Bob personal-only snapshot: sees ONLY Bob's personal redirect and page, never Alice's.
    bob_snap = store.export_snapshot(
        team_id=TEAM,
        spaces=(KnowledgeSpace.PERSONAL,),
        owner_person_id="bob",
        include_archived=True,
        include_notes=True,
        include_history=False,
    )
    assert [(p.space, p.slug) for p in bob_snap.pages] == [(KnowledgeSpace.PERSONAL, "bob-plan")]
    assert bob_snap.redirects == {
        (KnowledgeSpace.PERSONAL, "old-plan"): (KnowledgeSpace.PERSONAL, "bob-plan"),
    }
    assert bob_snap.revisions_by_page_id == {}

    # Team-only active snapshot excludes archived pages and all personal redirects.
    team_snap = store.export_snapshot(
        team_id=TEAM,
        spaces=(KnowledgeSpace.TEAM,),
        include_archived=False,
        include_notes=False,
        include_history=False,
    )
    assert [(p.space, p.slug) for p in team_snap.pages] == [(KnowledgeSpace.TEAM, "release")]
    assert team_snap.redirects == {
        (KnowledgeSpace.TEAM, "old-release"): (KnowledgeSpace.TEAM, "release"),
    }
    assert team_snap.notes_by_page_id == {}
    assert team_snap.revisions_by_page_id == {}


def test_topic_path_prefix_search_catalog_queries_and_snapshot_invalidation(tmp_path):
    """Topic-path scoping, GROUP BY catalog counts, deterministic non-recency ordering, and archive/merge Layer-2 invalidation."""
    from storage.conversation_repository import create_conversation_repository

    with knowledge_storage("sqlite", tmp_path) as settings:
        store = create_knowledge_repository(settings)
        conv_repo = create_conversation_repository(settings, artifacts_dir=tmp_path / "artifacts")
        svc = KnowledgeService(store, settings=KnowledgeSettings())
        system = agent("sys")
        team_id = system.team_id
        alice = person("alice")
        bob = person("bob")

        # Seed a conversation with a stored Layer-2 snapshot for Alice and another for Bob.
        conv_repo.ensure_thread(
            conversation_id="conv_alice",
            team_id=team_id,
            owner_agent_id="lead_1",
            owner_agent_name="TeamLead",
            requester_name="Alice",
            requester_id="alice",
            root_task_id="task_a1",
            owner_canonical_user_id="alice",
            owner_named_agent_type="TeamArchitect",
        )
        conv_repo.commit_context_epoch(
            conversation_id="conv_alice",
            trigger="snapshot_init",
            expected_epoch_id=None,
            through_turn_index=0,
            preserved_suffix_start_turn=1,
            owner_canonical_user_id="alice",
            base_snapshot_sha256="sha_a",
            base_snapshot_json={"schema_version": 1, "agent_type": "TeamArchitect", "owner_canonical_user_id": "alice"},
            delta_rev=0,
            deltas=[],
        )
        conv_repo.ensure_thread(
            conversation_id="conv_bob",
            team_id=team_id,
            owner_agent_id="lead_1",
            owner_agent_name="TeamLead",
            requester_name="Bob",
            requester_id="bob",
            root_task_id="task_b1",
            owner_canonical_user_id="bob",
            owner_named_agent_type="TeamArchitect",
        )
        conv_repo.commit_context_epoch(
            conversation_id="conv_bob",
            trigger="snapshot_init",
            expected_epoch_id=None,
            through_turn_index=0,
            preserved_suffix_start_turn=1,
            owner_canonical_user_id="bob",
            base_snapshot_sha256="sha_b",
            base_snapshot_json={"schema_version": 1, "agent_type": "TeamArchitect", "owner_canonical_user_id": "bob"},
            delta_rev=0,
            deltas=[],
        )

        # Create pages across adjacent topic prefixes to verify exact-or-descendant scoping.
        p_eng = svc.write(
            system,
            "team/deploy-runbook",
            DraftInput(title="Deploy Runbook", body="Canary deploy steps.", page_type="how-to", topic_path="team/eng/deploy"),
        ).page
        svc.write(
            system,
            "team/eng-overview",
            DraftInput(title="Eng Overview", body="Canary engineering overview.", page_type="decision", topic_path="eng"),
        )
        svc.write(
            system,
            "team/engineering-guide",
            DraftInput(title="Engineering Guide", body="Canary guide for engineering.", topic_path="team/engineering"),
        )
        p_alice = svc.write(
            alice,
            "personal/flight-rules",
            DraftInput(title="Flight Rules", body="Canary airline rule.", topic_path="personal/travel"),
        ).page
        svc.write(
            bob,
            "personal/bob-travel",
            DraftInput(title="Bob Travel", body="Canary bob rule.", topic_path="personal/travel"),
        )

        # Exact-or-descendant prefix: team/eng matches team/eng and team/eng/deploy, NOT team/engineering.
        eng_hits = svc.search(system, query="canary", topic_path="team/eng")
        assert {h.page.slug for h in eng_hits} == {"deploy-runbook", "eng-overview"}
        assert all(h.page.topic_path.startswith("team/eng") for h in eng_hits)
        sub_hits = svc.search(system, query="canary", topic_path="team/eng/deploy")
        assert [h.page.slug for h in sub_hits] == ["deploy-runbook"]

        # Unbounded GROUP BY counts and deterministic non-recency catalog entries enforce per-person isolation.
        alice_counts = dict(((sp, tp), cnt) for sp, tp, cnt in store.count_catalog_topics(team_id=team_id, reader_person_id="alice"))
        assert alice_counts == {
            ("personal", "personal/travel"): 1,
            ("team", "team/eng"): 1,
            ("team", "team/eng/deploy"): 1,
            ("team", "team/engineering"): 1,
        }
        sys_counts = dict(((sp, tp), cnt) for sp, tp, cnt in store.count_catalog_topics(team_id=team_id, reader_person_id=""))
        assert ("personal", "personal/travel") not in sys_counts
        assert sum(sys_counts.values()) == 3

        entries = store.list_catalog_entries(team_id=team_id, reader_person_id="alice")
        assert [e.reference() for e in entries] == [
            "personal/flight-rules",
            "team/eng-overview",
            "team/deploy-runbook",
            "team/engineering-guide",
        ]
        statuses = store.get_pages_status_by_ids(team_id=team_id, page_ids=[p_eng.page_id, p_alice.page_id, "missing"])
        assert statuses == {
            p_eng.page_id: ("active", "team", ""),
            p_alice.page_id: ("active", "personal", "alice"),
        }

        # Archiving Alice's personal page invalidates Alice's Layer-2 snapshot only (not Bob's).
        svc.archive(alice, "personal/flight-rules", base_revision=p_alice.revision, reason="Retired rule")
        alice_epoch = conv_repo.get_latest_context_epoch("conv_alice")
        bob_epoch = conv_repo.get_latest_context_epoch("conv_bob")
        assert alice_epoch["rebake_required"] is True
        assert alice_epoch["rebake_reason"] == "kb_page_removed:personal"
        assert bob_epoch["rebake_required"] is False

        # Archiving a team page invalidates every team conversation's Layer-2 snapshot.
        svc.archive(system, "team/deploy-runbook", base_revision=p_eng.revision, reason="Replaced")
        bob_epoch_after = conv_repo.get_latest_context_epoch("conv_bob")
        assert bob_epoch_after["rebake_required"] is True
        assert bob_epoch_after["rebake_reason"] == "kb_page_removed:team"
