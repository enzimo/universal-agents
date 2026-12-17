"""Tests for knowledge revision milestones (20/50/100), zero revision pruning, and curator reporting (M1)."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from custom_agents.knowledge_curation_runtime import prepare_knowledge_curation_schedule
from custom_messages.contracts.access_v2 import AccessNoticeKind, AccessNoticeV1
from custom_messages.contracts.schedule_v1 import ScheduledMessage
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import ScheduleManagementClass, SystemScheduleKind
from custom_tools.providers.knowledge_curation import knowledge_problems
from tests.knowledge_support import BACKENDS, knowledge_storage
from tests.task_work_support import set_agent_ref
from knowledge_base.milestones import (
    KNOWLEDGE_REVISION_MILESTONES,
    LOWEST_REVISION_MILESTONE,
    highest_crossed_milestone,
    reconcile_revision_milestones,
    revision_milestone_notice_id,
)
from custom_messages.records.knowledge import KnowledgeActor
from knowledge_base.service import DraftInput, KnowledgeService
from ua_kernel.knowledge.vocabulary import ActorKind, KnowledgeSpace, PageStatus
from runtime_settings.knowledge import KnowledgeSettings
from storage.access_repository import AccessRepository
from storage.config import SqliteStorageSettings, StorageSettings
from storage.knowledge_repository import create_knowledge_repository
from storage.read_only import read_only_repositories
from storage.retention_rules import RETENTION_RULES
from custom_agents.agent_runtime_state import AgentStoreRegistry

TEAM_ID = "team_milestones"
NOW = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)


def _storage(tmp_path: Path, name: str = "task_history.db") -> StorageSettings:
    return StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / name)))


def _person(person_id: str = "usr_alice") -> KnowledgeActor:
    return KnowledgeActor(
        kind=ActorKind.PERSON,
        actor_id=person_id,
        team_id=TEAM_ID,
        work_person_id=person_id,
    )


def _write_n_revisions(
    service: KnowledgeService,
    actor: KnowledgeActor,
    reference: str,
    count: int,
    *,
    title: str = "Release Playbook",
    body_prefix: str = "Revision body",
) -> str:
    page = service.write(
        actor,
        reference,
        DraftInput(title=title, body=f"{body_prefix} 1"),
        base_revision=0,
        change_summary="initial",
    ).page
    assert page is not None
    for rev in range(2, count + 1):
        page = service.write(
            actor,
            reference,
            DraftInput(body=f"{body_prefix} {rev}"),
            base_revision=rev - 1,
            change_summary=f"edit {rev}",
        ).page
        assert page is not None
    return page.page_id


def test_knowledge_revisions_are_never_in_retention_rules() -> None:
    """Owner decision #6: zero pruning of knowledge_revisions."""

    for rule in RETENTION_RULES:
        assert rule.table != "knowledge_revisions"
        assert "knowledge_revisions" not in rule.related_tables


def test_write_path_emits_silent_admin_notices_at_20_50_100_and_keeps_all_revisions(tmp_path: Path) -> None:
    storage = _storage(tmp_path)
    repo = create_knowledge_repository(storage)
    access = AccessRepository(storage)
    service = KnowledgeService(
        repo,
        settings=KnowledgeSettings(),
        send_notice_once=access.create_notice_if_absent,
        clock=lambda: NOW,
    )

    page_id = _write_n_revisions(service, _person(), "team/release-playbook", 105)

    # All 105 revisions remain intact in knowledge_revisions (zero pruning).
    revisions = repo.list_revisions(page_id, limit=200)
    assert len(revisions) == 105
    assert revisions[0].revision == 105
    assert revisions[-1].revision == 1

    # Exactly three silent admin Inbox notices: 20, 50, 100.
    notices = [n for n, _read in access.notices_for(TEAM_ID, person_id="usr_admin", roles=("admin",))]
    milestone_notices = [n for n in notices if n.notice_id.startswith("kb_rev_milestone:")]
    assert len(milestone_notices) == 3
    expected_ids = {revision_milestone_notice_id(page_id, m) for m in KNOWLEDGE_REVISION_MILESTONES}
    assert {n.notice_id for n in milestone_notices} == expected_ids
    for notice in milestone_notices:
        assert notice.kind is AccessNoticeKind.KNOWLEDGE_NEEDS_ATTENTION
        assert notice.recipient_roles == ("admin",)
        assert notice.recipient_person_id is None
        assert "team/release-playbook" in notice.title

    # Re-running reconciliation across fresh repository instances (restart) emits zero duplicates.
    fresh_repo = create_knowledge_repository(storage)
    fresh_access = AccessRepository(storage)
    assert (
        reconcile_revision_milestones(
            fresh_repo, team_id=TEAM_ID, send_notice_once=fresh_access.create_notice_if_absent, now=NOW
        )
        == 0
    )

    # Even after access_notices are pruned (e.g. 180-day read notice cleanup), markers prevent re-emission.
    with sqlite3.connect(str(tmp_path / "task_history.db")) as conn:
        conn.execute("DELETE FROM access_notices")
        conn.commit()
    assert (
        reconcile_revision_milestones(
            fresh_repo, team_id=TEAM_ID, send_notice_once=fresh_access.create_notice_if_absent, now=NOW
        )
        == 0
    )
    assert fresh_access.notices_for(TEAM_ID, person_id="usr_admin", roles=("admin",)) == []


@pytest.mark.parametrize("backend", BACKENDS)
def test_preexisting_120_revision_page_reconciles_with_single_highest_milestone_notice(
    backend: str, tmp_path: Path
) -> None:
    with knowledge_storage(backend, tmp_path) as storage:
        repo = create_knowledge_repository(storage)
        access = AccessRepository(storage)
        # Create 120 revisions without send_notice_once to simulate a pre-existing upgraded page.
        service = KnowledgeService(repo, settings=KnowledgeSettings(), clock=lambda: NOW)
        page_id = _write_n_revisions(service, _person(), "team/legacy-runbook", 120, title="Legacy Runbook")

        emitted = reconcile_revision_milestones(
            repo, team_id=TEAM_ID, send_notice_once=access.create_notice_if_absent, now=NOW
        )
        assert emitted == 1
        notices = [n for n, _read in access.notices_for(TEAM_ID, person_id="usr_admin", roles=("admin",))]
        assert len(notices) == 1
        assert notices[0].notice_id == revision_milestone_notice_id(page_id, 100)
        assert "120 revisions" in notices[0].summary
        assert "100-revision milestone" in notices[0].summary
        assert "Knowledge Curator's report" in notices[0].summary

        # Second reconciliation emits nothing.
        assert (
            reconcile_revision_milestones(
                repo, team_id=TEAM_ID, send_notice_once=access.create_notice_if_absent, now=NOW
            )
            == 0
        )


@pytest.mark.parametrize("backend", BACKENDS)
def test_write_failure_in_notice_delivery_does_not_fail_write_and_reconciliation_recovers(
    backend: str, tmp_path: Path
) -> None:
    with knowledge_storage(backend, tmp_path) as storage:
        repo = create_knowledge_repository(storage)
        access = AccessRepository(storage)

        def flaky_sender(notice: AccessNoticeV1) -> bool:
            raise RuntimeError("transient access store failure")

        service = KnowledgeService(
            repo,
            settings=KnowledgeSettings(),
            send_notice_once=flaky_sender,
            clock=lambda: NOW,
        )
        page_id = _write_n_revisions(service, _person(), "team/flaky-write", 20)
        assert repo.get_page_by_id(page_id) is not None
        assert repo.get_page_by_id(page_id).revision == 20  # type: ignore[union-attr]
        # Marker was NOT recorded because sending failed.
        assert repo.max_announced_revision_milestone(team_id=TEAM_ID, page_id=page_id) == 0

        # Reconciliation recovers and emits once.
        assert (
            reconcile_revision_milestones(
                repo, team_id=TEAM_ID, send_notice_once=access.create_notice_if_absent, now=NOW
            )
            == 1
        )
        assert repo.max_announced_revision_milestone(team_id=TEAM_ID, page_id=page_id) == 20


def test_crash_between_notice_store_and_marker_deduplicates_without_duplicate_notice(tmp_path: Path) -> None:
    storage = _storage(tmp_path)
    repo = create_knowledge_repository(storage)
    access = AccessRepository(storage)
    service = KnowledgeService(repo, settings=KnowledgeSettings(), clock=lambda: NOW)
    page_id = _write_n_revisions(service, _person(), "team/crash-recovery", 50)

    # Simulate notice stored in access_notices before a crash prevented marker write.
    first_emitted = reconcile_revision_milestones(
        repo, team_id=TEAM_ID, send_notice_once=access.create_notice_if_absent, now=NOW
    )
    assert first_emitted == 1
    with sqlite3.connect(str(tmp_path / "task_history.db")) as conn:
        conn.execute("DELETE FROM knowledge_revision_milestone_notices")
        conn.commit()

    # Re-running reconciliation finds the deterministic notice_id already in access_notices (0 new notices)
    # and restores the marker.
    assert (
        reconcile_revision_milestones(
            repo, team_id=TEAM_ID, send_notice_once=access.create_notice_if_absent, now=NOW
        )
        == 0
    )
    assert repo.max_announced_revision_milestone(team_id=TEAM_ID, page_id=page_id) == 50
    assert len(access.notices_for(TEAM_ID, person_id="usr_admin", roles=("admin",))) == 1


def test_personal_page_milestone_notice_hides_private_slug_and_title(tmp_path: Path) -> None:
    storage = _storage(tmp_path)
    repo = create_knowledge_repository(storage)
    access = AccessRepository(storage)
    service = KnowledgeService(
        repo,
        settings=KnowledgeSettings(),
        send_notice_once=access.create_notice_if_absent,
        clock=lambda: NOW,
    )
    page_id = _write_n_revisions(
        service,
        _person("usr_alice"),
        "personal/secret-salary-notes",
        20,
        title="Private Salary Negotiation",
    )

    notices = [n for n, _read in access.notices_for(TEAM_ID, person_id="usr_admin", roles=("admin",))]
    assert len(notices) == 1
    notice = notices[0]
    assert notice.notice_id == revision_milestone_notice_id(page_id, 20)
    assert page_id in notice.summary
    assert "secret-salary-notes" not in notice.title
    assert "secret-salary-notes" not in notice.summary
    assert "Private Salary Negotiation" not in notice.title
    assert "Private Salary Negotiation" not in notice.summary
    assert "Knowledge Curator's report" not in notice.summary

    # F9: HighRevisionPage rows for PERSONAL pages clear slug and title at the repository boundary.
    high_rows = repo.high_revision_pages(team_id=TEAM_ID, min_revision=20, limit=50)
    assert len(high_rows) == 1
    assert high_rows[0].slug == ""
    assert high_rows[0].title == ""
    stats = repo.knowledge_base_stats(team_id=TEAM_ID)
    assert stats.high_revision_count == 1
    assert stats.high_revision_pages[0].slug == ""
    assert stats.high_revision_pages[0].title == ""


def test_archive_and_merge_trigger_milestone_and_status_filtering_is_explicit(tmp_path: Path) -> None:
    storage = _storage(tmp_path)
    repo = create_knowledge_repository(storage)
    access = AccessRepository(storage)
    service = KnowledgeService(
        repo,
        settings=KnowledgeSettings(),
        send_notice_once=access.create_notice_if_absent,
        clock=lambda: NOW,
    )
    # 19 edits, then archive -> revision 20 triggers notice.
    archived_id = _write_n_revisions(service, _person(), "team/archived-topic", 19, title="Archived Topic")
    assert access.notices_for(TEAM_ID, person_id="usr_admin", roles=("admin",)) == []
    service.archive(_person(), "team/archived-topic", base_revision=19, reason="replaced")
    notices = [n for n, _read in access.notices_for(TEAM_ID, person_id="usr_admin", roles=("admin",))]
    assert len(notices) == 1
    assert notices[0].notice_id == revision_milestone_notice_id(archived_id, 20)
    assert "Knowledge Curator's report" not in notices[0].summary

    # Merge: two 19-revision pages merged together bump BOTH source and target to revision 20
    # and emit milestone-20 notices for both pages (C07).
    merge_src_id = _write_n_revisions(service, _person(), "team/merge-source", 19, title="Merge Source")
    merge_tgt_id = _write_n_revisions(service, _person(), "team/merge-target", 19, title="Merge Target")
    service.merge(
        _person(),
        "team/merge-source",
        "team/merge-target",
        DraftInput(body="Combined content from source and target"),
        base_revision=19,
        source_revision=19,
    )
    notice_ids = {n.notice_id for n, _read in access.notices_for(TEAM_ID, person_id="usr_admin", roles=("admin",))}
    assert revision_milestone_notice_id(merge_src_id, 20) in notice_ids
    assert revision_milestone_notice_id(merge_tgt_id, 20) in notice_ids

    # Active team page with 22 revisions + personal page with 21 revisions.
    wide_prefix = "Grüße 日本語 ✓"  # 11 chars, 26 UTF-8 bytes
    active_id = _write_n_revisions(
        service, _person(), "team/active-topic", 22, title="Active Topic", body_prefix=wide_prefix
    )
    personal_id = _write_n_revisions(service, _person(), "personal/my-notes", 21, title="My Notes")

    # Curator page_problems includes ONLY active team pages >= 20 revisions (merge-target + active-topic;
    # archived-topic and merge-source are archived; personal/my-notes is personal).
    problems = repo.page_problems(team_id=TEAM_ID, stale_before=NOW - timedelta(days=180), limit=50)
    assert problems.high_revision_pages == [("team/active-topic", 22), ("team/merge-target", 20)]

    # high_revision_pages() and knowledge_base_stats() include all pages (active + archived, team + personal).
    all_high = repo.high_revision_pages(team_id=TEAM_ID, min_revision=LOWEST_REVISION_MILESTONE, limit=50)
    by_id = {p.page_id: p for p in all_high}
    assert set(by_id) == {active_id, archived_id, merge_src_id, merge_tgt_id, personal_id}
    assert by_id[archived_id].status is PageStatus.ARCHIVED
    assert by_id[merge_src_id].status is PageStatus.ARCHIVED
    assert by_id[merge_tgt_id].status is PageStatus.ACTIVE
    assert by_id[active_id].status is PageStatus.ACTIVE
    assert by_id[personal_id].space is KnowledgeSpace.PERSONAL

    stats = repo.knowledge_base_stats(team_id=TEAM_ID)
    assert stats.page_count == 5
    team_bytes = repo.team_knowledge_text_bytes(team_id=TEAM_ID)
    # Multi-byte UTF-8 check: verify SqlDialect.text_bytes counts UTF-8 bytes, not SQLite char LENGTH (C07).
    # For the 22 revisions of team/active-topic + current page row, wide_prefix appears 23 times:
    # 23 * (26 - 11) = 345 extra bytes over character count alone.
    with sqlite3.connect(str(tmp_path / "task_history.db")) as conn:
        char_len_pages = conn.execute(
            "SELECT COALESCE(SUM(LENGTH(title)+LENGTH(summary)+LENGTH(tags_json)+LENGTH(body)), 0) "
            "FROM knowledge_pages WHERE team_id=? AND space='team'",
            (TEAM_ID,),
        ).fetchone()[0]
        char_len_revs = conn.execute(
            "SELECT COALESCE(SUM(LENGTH(title)+LENGTH(summary)+LENGTH(tags_json)+LENGTH(body)+LENGTH(change_summary)), 0) "
            "FROM knowledge_revisions WHERE team_id=? AND space='team'",
            (TEAM_ID,),
        ).fetchone()[0]
    expected_extra_utf8 = 23 * (len(wide_prefix.encode("utf-8")) - len(wide_prefix))
    assert team_bytes == char_len_pages + char_len_revs + expected_extra_utf8
    assert stats.text_bytes > team_bytes


def test_curator_tool_and_schedule_prompt_report_high_revision_pages_without_waking_quiet_kb(tmp_path: Path) -> None:
    storage = _storage(tmp_path)
    repo = create_knowledge_repository(storage)
    service = KnowledgeService(repo, settings=KnowledgeSettings(), clock=lambda: NOW)
    _write_n_revisions(service, _person(), "team/busy-guide", 25, title="Busy Guide")

    curator = SimpleNamespace(
        id="curator_1",
        team_id=TEAM_ID,
        named_agent_type="KnowledgeCuratorAgent",
        name="Curator",
        knowledge_config={"enabled": True},
        logger=None,
        task_manager=SimpleNamespace(storage_settings=storage),
        stores=AgentStoreRegistry(
            knowledge_repository=repo,
            pinned_memory_repository=None,
        ),
    )

    set_agent_ref(curator)
    try:
        raw_result = knowledge_problems()
    finally:
        set_agent_ref(None)
    tool_result = json.loads(raw_result) if isinstance(raw_result, str) else raw_result
    assert tool_result["ok"] is True
    assert tool_result["high_revision_pages"] == [{"page": "team/busy-guide", "revisions": 25}]

    schedule = ScheduledMessage(
        schedule_id="sched_kb_team",
        name="knowledge_curation_team",
        management_class=ScheduleManagementClass.SYSTEM,
        system_schedule_kind=SystemScheduleKind.KNOWLEDGE_CURATION_TEAM,
        claim_team_id=TEAM_ID,
        claim_named_agent_type="KnowledgeCuratorAgent",
        interval_ms=86400 * 1000,
        payload=Task(task_type="request", problem_statement="placeholder"),
    )
    # Quiet KB: high-revision pages alone must NOT wake the curator LLM every day.
    assert prepare_knowledge_curation_schedule(curator, "sched_kb_team", schedule) is None

    # When other curation work exists (an open note), the prompt includes the high-revision count.
    service.add_note(_person(), "team/busy-guide", "Needs cleanup")
    prepared = prepare_knowledge_curation_schedule(curator, "sched_kb_team", schedule)
    assert prepared is not None
    assert "high-revision pages (20+ revisions): 1" in prepared.payload.problem_statement


def test_read_only_stats_on_db_without_knowledge_tables_returns_zero_without_creating_tables(tmp_path: Path) -> None:
    db_path = tmp_path / "empty.db"
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute("CREATE TABLE other (id INTEGER PRIMARY KEY)")
        conn.commit()
    storage = _storage(tmp_path, name="empty.db")
    with read_only_repositories():
        repo = create_knowledge_repository(storage)
        stats = repo.knowledge_base_stats(team_id=TEAM_ID)
        assert stats.page_count == 0
        assert stats.text_bytes == 0
        assert stats.high_revision_pages == ()
        assert repo.team_knowledge_text_bytes(team_id=TEAM_ID) == 0
        assert repo.high_revision_pages(team_id=TEAM_ID) == []
        assert repo.announced_revision_milestones(team_id=TEAM_ID) == {}

    with sqlite3.connect(str(db_path)) as conn:
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
    assert tables == {"other"}
    assert highest_crossed_milestone(19) is None
    assert highest_crossed_milestone(20) == 20
    assert highest_crossed_milestone(99) == 50
    assert highest_crossed_milestone(120) == 100
