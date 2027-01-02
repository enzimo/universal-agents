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


@pytest.mark.parametrize("backend", BACKENDS)
def test_topic_path_prefix_search_catalog_queries_and_snapshot_invalidation(backend, tmp_path):
    """Topic-path scoping, GROUP BY catalog counts, deterministic ordering, and archive/merge/publish/saved-ask Layer-2 invalidation."""
    from storage.conversation_repository import create_conversation_repository
    from visual_language.ask_conversation import ASK_CONVERSATION_TAG

    with knowledge_storage(backend, tmp_path) as settings:
        store = create_knowledge_repository(settings)
        conv_repo = create_conversation_repository(settings, artifacts_dir=tmp_path / "artifacts")
        svc = KnowledgeService(store, settings=KnowledgeSettings())
        system = agent("sys")
        team_id = system.team_id
        alice = person("alice")
        alice_agent = agent("w_alice", person="alice")
        curator = agent("curator", person="alice", agent_type="KnowledgeCuratorAgent")
        bob = person("bob")

        def _seed_snapshot(conv_id: str, owner: str, task_id: str) -> None:
            conv_repo.ensure_thread(
                conversation_id=conv_id,
                team_id=team_id,
                owner_agent_id="lead_1",
                owner_agent_name="TeamLead",
                requester_name=owner.title(),
                requester_id=owner,
                root_task_id=task_id,
                owner_canonical_user_id=owner,
                owner_named_agent_type="TeamArchitect",
            )
            conv_repo.commit_context_epoch(
                conversation_id=conv_id,
                trigger="snapshot_init",
                expected_epoch_id=None,
                through_turn_index=0,
                preserved_suffix_start_turn=1,
                owner_canonical_user_id=owner,
                base_snapshot_sha256=f"sha_{conv_id}",
                base_snapshot_json={"schema_version": 1, "agent_type": "TeamArchitect", "owner_canonical_user_id": owner},
                delta_rev=0,
                deltas=[],
            )

        _seed_snapshot("conv_alice", "alice", "task_a1")
        _seed_snapshot("conv_bob", "bob", "task_b1")

        # Create pages across adjacent topic prefixes to verify exact-or-descendant scoping.
        p_eng = svc.write(
            system,
            "team/deploy-runbook",
            DraftInput(title="Deploy Runbook", body="Canary deploy steps.", page_type="how-to", topic_path="team/eng/deploy"),
        ).page
        p_overview = svc.write(
            system,
            "team/eng-overview",
            DraftInput(title="Eng Overview", body="Canary engineering overview.", page_type="decision", topic_path="eng"),
        ).page
        p_extra = svc.write(
            system,
            "team/engineering-guide",
            DraftInput(title="Engineering Guide", body="Canary guide for engineering.", topic_path="team/engineering"),
        ).page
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

        # Saved Ask conversation page is excluded from catalog and archiving it does NOT invalidate Layer-2 snapshots.
        ask_body = (
            "---\n"
            "ask_conversation:\n"
            "  thread_id: thr_saved_1\n"
            "  thread_name: Deploy Q&A\n"
            "  started_at: '2026-10-01T10:00:00Z'\n"
            "  ended_at: '2026-10-01T10:05:00Z'\n"
            "  message_count: 2\n"
            "---\n\n"
            "### Question\nHow do we deploy?\n"
        )
        saved_ask = svc.save_ask_conversation(
            alice,
            "saved-ask-1",
            DraftInput(title="Saved Ask 1", body=ask_body, tags=[ASK_CONVERSATION_TAG]),
        ).page
        svc.archive(alice, "personal/saved-ask-1", base_revision=saved_ask.revision, reason="Clean up saved ask")
        assert conv_repo.get_latest_context_epoch("conv_alice")["rebake_required"] is False

        # Exact-or-descendant prefix: team/eng matches team/eng and team/eng/deploy, NOT team/engineering.
        eng_hits = svc.search(system, query="canary", topic_path="team/eng")
        assert {h.page.slug for h in eng_hits} == {"deploy-runbook", "eng-overview"}
        assert all(h.page.topic_path.startswith("team/eng") for h in eng_hits)
        sub_hits = svc.search(system, query="canary", topic_path="team/eng/deploy")
        assert [h.page.slug for h in sub_hits] == ["deploy-runbook"]

        # Unbounded GROUP BY counts and deterministic non-recency catalog entries enforce per-person isolation.
        alice_counts = dict(((sp, tp), cnt) for sp, tp, cnt, _sensitive in store.count_catalog_topics(team_id=team_id, reader_person_id="alice"))
        assert alice_counts == {
            ("personal", "personal/travel"): 1,
            ("team", "team/eng"): 1,
            ("team", "team/eng/deploy"): 1,
            ("team", "team/engineering"): 1,
        }
        sys_counts = dict(((sp, tp), cnt) for sp, tp, cnt, _sensitive in store.count_catalog_topics(team_id=team_id, reader_person_id=""))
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
            p_eng.page_id: ("active", "team", "", False),
            p_alice.page_id: ("active", "personal", "alice", True),
        }

        # Archiving Alice's ordinary personal page invalidates Alice's Layer-2 snapshot only (not Bob's).
        svc.archive(alice, "personal/flight-rules", base_revision=p_alice.revision, reason="Retired rule")
        alice_epoch = conv_repo.get_latest_context_epoch("conv_alice")
        bob_epoch = conv_repo.get_latest_context_epoch("conv_bob")
        assert alice_epoch["rebake_required"] is True
        assert alice_epoch["rebake_reason"] == "kb_page_removed:personal"
        assert bob_epoch["rebake_required"] is False

        # Archiving a team page via published archive proposal invalidates team Layer-2 snapshots.
        archive_proposal = svc.archive(
            alice_agent, "team/deploy-runbook", base_revision=p_eng.revision, reason="Replaced"
        ).contribution
        assert archive_proposal is not None
        svc.publish_contribution(curator, archive_proposal.contribution_id)
        bob_epoch_after = conv_repo.get_latest_context_epoch("conv_bob")
        assert bob_epoch_after["rebake_required"] is True
        assert bob_epoch_after["rebake_reason"] == "kb_page_removed:team"

        # Merging a team page into another also invalidates team Layer-2 snapshots.
        _seed_snapshot("conv_merge_check", "bob", "task_b2")
        assert conv_repo.get_latest_context_epoch("conv_merge_check")["rebake_required"] is False
        svc.merge(
            system,
            "team/engineering-guide",
            "team/eng-overview",
            DraftInput(body="Merged engineering overview."),
            base_revision=p_overview.revision,
            source_revision=p_extra.revision,
        )
        merged_epoch = conv_repo.get_latest_context_epoch("conv_merge_check")
        assert merged_epoch["rebake_required"] is True
        assert merged_epoch["rebake_reason"] == "kb_page_removed:team"


def test_knowledge_repository_upgrades_legacy_tables_without_topic_path_in_place(tmp_path):
    """Opening KnowledgeRepository over pre-topic-path tables adds topic_path='' and preserves existing rows."""
    import sqlite3
    from storage.config import resolve_storage_settings

    db_path = tmp_path / "legacy_kb.db"
    with sqlite3.connect(str(db_path)) as conn:
        conn.executescript(
            """
            CREATE TABLE knowledge_pages (
                page_id TEXT PRIMARY KEY,
                team_id TEXT NOT NULL,
                space TEXT NOT NULL,
                owner_person_id TEXT NOT NULL DEFAULT '',
                slug TEXT NOT NULL,
                title TEXT NOT NULL,
                page_type TEXT NOT NULL,
                summary TEXT NOT NULL DEFAULT '',
                tags_json TEXT NOT NULL DEFAULT '[]',
                body TEXT NOT NULL,
                status TEXT NOT NULL,
                revision INTEGER NOT NULL,
                fingerprint TEXT NOT NULL,
                frozen_until_utc TEXT,
                created_at_utc TEXT NOT NULL,
                updated_at_utc TEXT NOT NULL,
                updated_by_kind TEXT NOT NULL,
                updated_by_id TEXT NOT NULL DEFAULT '',
                updated_by_agent_type TEXT NOT NULL DEFAULT '',
                UNIQUE (team_id, space, owner_person_id, slug)
            );
            CREATE TABLE knowledge_revisions (
                revision_id TEXT PRIMARY KEY,
                page_id TEXT NOT NULL,
                revision INTEGER NOT NULL,
                team_id TEXT NOT NULL,
                space TEXT NOT NULL,
                owner_person_id TEXT NOT NULL DEFAULT '',
                title TEXT NOT NULL,
                page_type TEXT NOT NULL,
                summary TEXT NOT NULL DEFAULT '',
                tags_json TEXT NOT NULL DEFAULT '[]',
                body TEXT NOT NULL,
                status TEXT NOT NULL,
                fingerprint TEXT NOT NULL,
                change_kind TEXT NOT NULL,
                change_summary TEXT NOT NULL DEFAULT '',
                actor_kind TEXT NOT NULL,
                actor_id TEXT NOT NULL DEFAULT '',
                actor_agent_type TEXT NOT NULL DEFAULT '',
                actor_display_name TEXT NOT NULL DEFAULT '',
                work_person_id TEXT NOT NULL DEFAULT '',
                task_id TEXT NOT NULL DEFAULT '',
                work_id TEXT NOT NULL DEFAULT '',
                contribution_id TEXT NOT NULL DEFAULT '',
                created_at_utc TEXT NOT NULL,
                UNIQUE (page_id, revision)
            );
            CREATE TABLE knowledge_contributions (
                contribution_id TEXT PRIMARY KEY,
                team_id TEXT NOT NULL,
                owner_person_id TEXT NOT NULL,
                kind TEXT NOT NULL,
                page_id TEXT NOT NULL DEFAULT '',
                slug TEXT NOT NULL,
                base_revision INTEGER NOT NULL DEFAULT 0,
                title TEXT NOT NULL DEFAULT '',
                page_type TEXT NOT NULL DEFAULT '',
                summary TEXT NOT NULL DEFAULT '',
                tags_json TEXT NOT NULL DEFAULT '[]',
                body TEXT NOT NULL DEFAULT '',
                change_summary TEXT NOT NULL DEFAULT '',
                review_kinds_json TEXT NOT NULL DEFAULT '[]',
                status TEXT NOT NULL,
                actor_kind TEXT NOT NULL,
                actor_id TEXT NOT NULL DEFAULT '',
                actor_agent_type TEXT NOT NULL DEFAULT '',
                actor_display_name TEXT NOT NULL DEFAULT '',
                task_id TEXT NOT NULL DEFAULT '',
                work_id TEXT NOT NULL DEFAULT '',
                created_at_utc TEXT NOT NULL,
                decided_at_utc TEXT,
                decided_by_kind TEXT NOT NULL DEFAULT '',
                decided_by_id TEXT NOT NULL DEFAULT '',
                decision_reason TEXT NOT NULL DEFAULT '',
                published_revision INTEGER NOT NULL DEFAULT 0
            );
            CREATE VIRTUAL TABLE knowledge_pages_fts USING fts5(
                title, summary, tags_json, body, content='knowledge_pages', content_rowid='rowid',
                tokenize='porter unicode61 remove_diacritics 2'
            );
            CREATE TRIGGER knowledge_pages_fts_insert AFTER INSERT ON knowledge_pages BEGIN
                INSERT INTO knowledge_pages_fts(rowid, title, summary, tags_json, body)
                VALUES (new.rowid, new.title, new.summary, new.tags_json, new.body);
            END;
            CREATE TRIGGER knowledge_pages_fts_delete AFTER DELETE ON knowledge_pages BEGIN
                INSERT INTO knowledge_pages_fts(knowledge_pages_fts, rowid, title, summary, tags_json, body)
                VALUES ('delete', old.rowid, old.title, old.summary, old.tags_json, old.body);
            END;
            CREATE TRIGGER knowledge_pages_fts_update AFTER UPDATE ON knowledge_pages BEGIN
                INSERT INTO knowledge_pages_fts(knowledge_pages_fts, rowid, title, summary, tags_json, body)
                VALUES ('delete', old.rowid, old.title, old.summary, old.tags_json, old.body);
                INSERT INTO knowledge_pages_fts(rowid, title, summary, tags_json, body)
                VALUES (new.rowid, new.title, new.summary, new.tags_json, new.body);
            END;
            """
        )
        from knowledge_base.text import text_fingerprint

        system = agent("sys")
        team_id = system.team_id
        fp = text_fingerprint("Legacy Guide", "reference", "Old summary", "", "Legacy body text.", "active")
        conn.execute(
            """
            INSERT INTO knowledge_pages VALUES (
                'kpage_leg1', ?, 'team', '', 'legacy-guide', 'Legacy Guide', 'reference',
                'Old summary', '[]', 'Legacy body text.', 'active', 1, ?, NULL,
                '2026-09-01T00:00:00.000000Z', '2026-09-01T00:00:00.000000Z', 'system', 'sys', ''
            )
            """,
            (team_id, fp),
        )
        conn.execute(
            """
            INSERT INTO knowledge_revisions VALUES (
                'krev_leg1', 'kpage_leg1', 1, ?, 'team', '', 'Legacy Guide', 'reference',
                'Old summary', '[]', 'Legacy body text.', 'active', ?, 'create', 'Initial',
                'system', 'sys', '', '', '', '', '', '', '2026-09-01T00:00:00.000000Z'
            )
            """,
            (team_id, fp),
        )
        conn.execute(
            """
            INSERT INTO knowledge_contributions VALUES (
                'kcon_leg1', ?, 'alice', 'edit', 'kpage_leg1', 'legacy-guide', 1,
                'Legacy Guide', 'reference', 'Old summary', '[]', 'Proposed body.', 'Update', '[]',
                'pending', 'agent', 'w1', 'Worker', '', 't1', 'w1', '2026-09-01T01:00:00.000000Z',
                NULL, '', '', '', 0
            )
            """,
            (team_id,),
        )
        conn.commit()

    settings = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(db_path)}})
    repo = create_knowledge_repository(settings)
    svc = KnowledgeService(repo, settings=KnowledgeSettings())

    page = svc.read(system, "team/legacy-guide").page
    assert page.topic_path == ""
    revs = svc.history(system, "team/legacy-guide")[1]
    assert revs[0].topic_path == ""
    contrib = repo.get_contribution("kcon_leg1")
    assert contrib is not None and contrib.topic_path == ""

    # Topic-only edit succeeds cleanly after upgrade with agent limits enabled.
    categorized = svc.write(
        system,
        "team/legacy-guide",
        DraftInput(topic_path="team/platform/guides"),
        base_revision=page.revision,
    ).page
    assert categorized is not None
    assert categorized.topic_path == "team/platform/guides"
    assert categorized.revision == 2


def test_list_catalog_entries_partitions_by_topic_so_uncategorized_pages_never_starve_topics(
    store,
) -> None:
    """Windowed per-topic partitioning guarantees categorized topics receive candidate rows even with many uncategorized pages."""
    svc = service(store)
    author = person("alice")

    for idx in range(25):
        svc.write(
            author,
            f"team/legacy-page-{idx:02d}",
            DraftInput(title=f"Legacy Page {idx:02d}", body=f"Legacy content {idx}."),
        )
    svc.write(
        author,
        "team/release-policy",
        DraftInput(
            title="Release Policy",
            body="Release body.",
            page_type="decision",
            topic_path="team/engineering/releases",
        ),
    )
    svc.write(
        author,
        "team/incident-runbook",
        DraftInput(
            title="Incident Runbook",
            body="Runbook body.",
            page_type="how-to",
            topic_path="team/ops/incidents",
        ),
    )

    entries = store.list_catalog_entries(
        team_id=author.team_id,
        reader_person_id="",
        limit=12,
        per_topic_limit=5,
    )
    topics_returned = {entry.topic_path for entry in entries}
    assert "" in topics_returned
    assert "team/engineering/releases" in topics_returned
    assert "team/ops/incidents" in topics_returned
    # Per-topic cap limits uncategorized pages to at most 5 rows.
    assert sum(1 for entry in entries if entry.topic_path == "") <= 5
    # Output remains deterministically ordered by topic_path ascending.
    assert [entry.topic_path for entry in entries] == sorted(entry.topic_path for entry in entries)


def test_decide_contribution_and_set_frozen_until_enforce_team_scope(store) -> None:
    from dataclasses import replace

    clock = Clock()
    svc = service(store, clock=clock)
    alice_agent = agent("w", person="alice")
    page = svc.write(person("alice"), "team/shared", draft("Initial.", title="Shared")).page
    assert page is not None
    proposal = svc.write(alice_agent, "team/shared", draft("Updated."), base_revision=page.revision).contribution
    assert proposal is not None

    other_team_actor = replace(person("alice"), team_id="team_other")
    with pytest.raises(KnowledgeError) as wrong_team:
        store.decide_contribution(
            proposal.contribution_id,
            status=ContributionStatus.REJECTED,
            actor=other_team_actor,
            reason="cross-team attempt",
            now=clock(),
        )
    assert wrong_team.value.code == CODE_NOT_PENDING
    assert store.get_contribution(proposal.contribution_id).status is ContributionStatus.PENDING

    store.set_frozen_until(page.page_id, "2099-01-01T00:00:00.000000Z", actor=other_team_actor, now=clock())
    assert store.get_page_by_id(page.page_id).frozen_until_utc is None
