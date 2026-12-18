"""Tests for team-owned data measurement, team_storage_usage repository, step notices, and Status breakdown (M2)."""

from __future__ import annotations

import asyncio
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from runtime_settings.instance_config import GatewayInstanceConfig
from assistant_gateway.status_page import StatusPage
from assistant_gateway.storage_usage import (
    GIGABYTE,
    STALE_AFTER,
    TEAM_STALE_FINDING_ID,
    TEAM_SUMMARY_FINDING_ID,
    StorageUsageNotices,
    team_usage_notice_id,
)
from custom_agents.storage_usage_runtime import (
    _memory_graph_text_bytes,
    measure_team_manager_side,
    record_manager_usage,
)
from custom_messages.contracts.access_v2 import AccessNoticeKind, PersonStanding, TeamPersonV1
from custom_messages.contracts.status_v1 import StatusSeverity
from custom_messages.records.knowledge import KnowledgeActor
from knowledge_base.service import DraftInput, KnowledgeService
from ua_kernel.knowledge.vocabulary import ActorKind
from ua_kernel.instance_layout import InstanceLayout
from runtime_settings.knowledge import KnowledgeSettings
from storage.access_repository import AccessRepository
from ua_kernel.storage_backends import STORAGE_BACKEND_POSTGRES
from storage.config import PostgresStorageSettings, SqliteStorageSettings, StorageSettings
from storage.knowledge_repository import create_knowledge_repository
from storage.memory_graph_repository import create_memory_graph_repository
from storage.person_storage_usage_repository import (
    AGENTS_WORKSPACE,
    FOLDER,
    MEMORY_GRAPH,
    TEAM_KNOWLEDGE,
    TEAM_WORKSPACE,
    Announcement,
    PersonStorageUsageRepository,
    StorageSide,
)
from storage.postgres_connection import DatabaseRow
from storage.read_only import repositories_are_read_only
from tests.knowledge_support import BACKENDS, knowledge_storage
from custom_agents.agent_runtime_state import AgentStoreRegistry

TEAM = "team_alpha"
NOW = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)
WIDE = "Grüße 日本語 ✓"  # 11 chars, 26 UTF-8 bytes


def _storage(tmp_path: Path, name: str = "task_history.db") -> StorageSettings:
    return StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / name)))


@pytest.mark.parametrize("backend", BACKENDS)
def test_team_storage_usage_repository_persists_bigint_and_preserves_watermark(backend: str, tmp_path: Path) -> None:
    with knowledge_storage(backend, tmp_path) as storage:
        store = PersonStorageUsageRepository(storage)
        assert store.team_usage(TEAM) is None

        big = 6 * GIGABYTE
        store.record_team_usage(
            TEAM,
            {TEAM_KNOWLEDGE: big, MEMORY_GRAPH: 500, TEAM_WORKSPACE: 100, AGENTS_WORKSPACE: 400},
            measured_at=NOW,
        )
        row = store.team_usage(TEAM)
        assert row is not None
        assert row.total == big + 1000
        assert row.announcement == Announcement(0, 0)

        assert store.record_team_announcement(TEAM, Announcement(5 * GIGABYTE, 1)) is True
        # Re-recording team usage updates bytes and measured_at while preserving announcement watermark.
        store.record_team_usage(
            TEAM,
            {TEAM_KNOWLEDGE: big + 200, MEMORY_GRAPH: 500, TEAM_WORKSPACE: 100, AGENTS_WORKSPACE: 400},
            measured_at=NOW + timedelta(days=1),
        )
        refreshed = store.team_usage(TEAM)
        assert refreshed is not None
        assert refreshed.total == big + 1200
        assert refreshed.announcement == Announcement(5 * GIGABYTE, 1)

        with pytest.raises(ValueError, match="does not measure"):
            store.record_team_usage(TEAM, {"unknown": 1}, measured_at=NOW)
        with pytest.raises(ValueError, match="negative"):
            store.record_team_usage(TEAM, {TEAM_KNOWLEDGE: -5}, measured_at=NOW)


def test_measure_team_manager_side_counts_all_four_categories_without_following_symlinks(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    layout = InstanceLayout.at(tmp_path / "instance")
    storage = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(layout.task_database_path)))

    # 1. Team knowledge page + revision (plus a personal page that must NOT be counted in team_knowledge).
    kb_repo = create_knowledge_repository(storage)
    kb_svc = KnowledgeService(kb_repo, settings=KnowledgeSettings(), clock=lambda: NOW)
    actor = KnowledgeActor(kind=ActorKind.PERSON, actor_id="usr_alice", team_id=TEAM, work_person_id="usr_alice")
    kb_svc.write(actor, "team/handbook", DraftInput(title="Handbook", body=WIDE), base_revision=0)
    kb_svc.write(actor, "personal/diary", DraftInput(title="Diary", body="secret " * 500), base_revision=0)

    # 2. Memory graph (memory_episodes + memory_claims).
    create_memory_graph_repository(storage)
    with sqlite3.connect(str(layout.task_database_path)) as conn:
        conn.execute(
            """
            INSERT INTO memory_episodes (
                episode_id, subject_id, source_kind, request_text, final_answer_text,
                event_time, created_at, updated_at
            ) VALUES ('ep_1', 'team', 'chat', ?, ?, '2026-12-01T00:00:00Z', '2026-12-01T00:00:00Z', '2026-12-01T00:00:00Z')
            """,
            (WIDE, "answer"),
        )
        conn.commit()

    # 3. workspaces/team and workspaces/agents with real files AND symlinks to large external files.
    outside = tmp_path / "outside_secret_blob.bin"
    outside.write_bytes(b"Z" * 50_000)
    layout.team_dir.mkdir(parents=True, exist_ok=True)
    layout.agents_dir.mkdir(parents=True, exist_ok=True)
    (layout.team_dir / "doc.txt").write_bytes(b"A" * 123)
    (layout.team_dir / "escape_link.bin").symlink_to(outside)
    (layout.agents_dir / "artifact.txt").write_bytes(b"B" * 456)
    (layout.agents_dir / "dir_link").symlink_to(tmp_path)

    measured = measure_team_manager_side(team_id=TEAM, storage_settings=storage, layout=layout)

    assert measured[TEAM_KNOWLEDGE] == kb_repo.team_knowledge_text_bytes(team_id=TEAM)
    assert measured[TEAM_KNOWLEDGE] > 0
    assert measured[MEMORY_GRAPH] == len(WIDE.encode("utf-8")) + len(b"answer")
    assert measured[TEAM_WORKSPACE] == 123
    assert measured[AGENTS_WORKSPACE] == 456

    # A symlink replacing workspaces/team itself counts 0 and logs a warning without following it.
    (layout.team_dir / "doc.txt").unlink()
    (layout.team_dir / "escape_link.bin").unlink()
    layout.team_dir.rmdir()
    outside_dir = tmp_path / "outside_dir"
    outside_dir.mkdir()
    (outside_dir / "huge.bin").write_bytes(b"Y" * 10_000)
    layout.team_dir.symlink_to(outside_dir)

    with caplog.at_level("WARNING", logger="custom_agents.storage_usage_runtime"):
        measured_symlink = measure_team_manager_side(team_id=TEAM, storage_settings=storage, layout=layout)
    assert measured_symlink[TEAM_WORKSPACE] == 0
    assert "event=team_storage_usage_folder_unmeasured" in caplog.text


def test_measure_team_manager_side_and_record_manager_usage_do_not_create_tables_when_disabled(
    tmp_path: Path,
) -> None:
    """C02: disabled knowledge/memory stores stay untouched (zero tables created)."""

    layout = InstanceLayout.at(tmp_path / "instance")
    layout.dbs_dir.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(str(layout.task_database_path)) as conn:
        conn.execute("CREATE TABLE sentinel (id INTEGER PRIMARY KEY)")
        conn.commit()
    storage = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(layout.task_database_path)))

    measured = measure_team_manager_side(team_id=TEAM, storage_settings=storage, layout=layout)
    assert measured == {TEAM_KNOWLEDGE: 0, MEMORY_GRAPH: 0, TEAM_WORKSPACE: 0, AGENTS_WORKSPACE: 0}

    with sqlite3.connect(str(layout.task_database_path)) as conn:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
    assert tables == {"sentinel"}

    # record_manager_usage with stores.knowledge_repository=None must not create knowledge tables either.
    agent = SimpleNamespace(
        id="lead_1",
        team_id=TEAM,
        instance_root=str(layout.root),
        workspace_dir=str(layout.workspaces_dir),
        task_manager=SimpleNamespace(storage_settings=storage, task_archive_repository=None),
        stores=AgentStoreRegistry(
            knowledge_repository=None,
            conversation_store=None,
        ),
    )
    record_manager_usage(agent, now=NOW)
    with sqlite3.connect(str(layout.task_database_path)) as conn:
        tables_after = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
    assert "knowledge_pages" not in tables_after
    assert "knowledge_revision_milestone_notices" not in tables_after
    assert "team_storage_usage" in tables_after


def test_record_manager_usage_reconciles_knowledge_milestones_when_enabled(tmp_path: Path) -> None:
    layout = InstanceLayout.at(tmp_path / "instance")
    storage = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(layout.task_database_path)))
    kb_repo = create_knowledge_repository(storage)
    kb_svc = KnowledgeService(kb_repo, settings=KnowledgeSettings(), clock=lambda: NOW)
    actor = KnowledgeActor(kind=ActorKind.PERSON, actor_id="usr_alice", team_id=TEAM, work_person_id="usr_alice")
    page = kb_svc.write(actor, "team/reconcile-me", DraftInput(title="Reconcile", body="v1"), base_revision=0).page
    assert page is not None
    for rev in range(2, 25):
        page = kb_svc.write(actor, "team/reconcile-me", DraftInput(body=f"v{rev}"), base_revision=rev - 1).page
        assert page is not None

    agent = SimpleNamespace(
        id="lead_1",
        team_id=TEAM,
        instance_root=str(layout.root),
        workspace_dir=str(layout.workspaces_dir),
        task_manager=SimpleNamespace(storage_settings=storage, task_archive_repository=None),
        stores=AgentStoreRegistry(
            knowledge_repository=kb_repo,
            conversation_store=None,
        ),
    )
    record_manager_usage(agent, now=NOW)
    access = AccessRepository(storage)
    notices = [n for n, _read in access.notices_for(TEAM, person_id="usr_admin", roles=("admin",))]
    assert len(notices) == 1
    assert notices[0].notice_id == f"kb_rev_milestone:{page.page_id}:20"


def test_team_step_notices_crossing_watermark_reset_off_independence_and_stale_skip(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    storage = _storage(tmp_path)
    usage_repo = PersonStorageUsageRepository(storage)
    access = AccessRepository(storage)
    clock = [NOW]

    loop = StorageUsageNotices(
        team_id=TEAM,
        step_gb=0,  # person notices OFF must NOT disable team notices!
        team_step_gb=5,
        people=list,
        measure=dict,
        store=lambda: usage_repo,
        send_notice_once=access.create_notice_if_absent,
        now=lambda: clock[0],
    )

    # 1. Below 5 GB -> no notice.
    usage_repo.record_team_usage(
        TEAM,
        {TEAM_KNOWLEDGE: 2 * GIGABYTE, MEMORY_GRAPH: 1 * GIGABYTE, TEAM_WORKSPACE: 0, AGENTS_WORKSPACE: 0},
        measured_at=clock[0],
    )
    assert loop.check() == 0

    # 2. Cross 5 GB (6 GB total) -> 1 silent admin Inbox notice.
    usage_repo.record_team_usage(
        TEAM,
        {
            TEAM_KNOWLEDGE: 3 * GIGABYTE,
            MEMORY_GRAPH: 2 * GIGABYTE,
            TEAM_WORKSPACE: 600_000_000,
            AGENTS_WORKSPACE: 400_000_000,
        },
        measured_at=clock[0],
    )
    assert loop.check() == 1
    # Re-checking (or restarting) does NOT duplicate.
    assert loop.check() == 0
    notices = [n for n, _read in access.notices_for(TEAM, person_id="usr_admin", roles=("admin",))]
    assert len(notices) == 1
    assert notices[0].kind is AccessNoticeKind.STORAGE_USAGE
    assert notices[0].recipient_roles == ("admin",)
    assert notices[0].recipient_person_id is None
    assert notices[0].title == "Team-owned stored data passed 5 GB"
    assert "Team knowledge pages and revisions: 3 GB" in notices[0].summary
    assert "Memory graph (memory_* tables): 2 GB" in notices[0].summary

    # 3. Drop below 5 GB -> lowers watermark without emitting a notice.
    usage_repo.record_team_usage(
        TEAM,
        {TEAM_KNOWLEDGE: 2 * GIGABYTE, MEMORY_GRAPH: 1 * GIGABYTE, TEAM_WORKSPACE: 0, AGENTS_WORKSPACE: 0},
        measured_at=clock[0],
    )
    assert loop.check() == 0
    row = usage_repo.team_usage(TEAM)
    assert row is not None and row.announcement == Announcement(0, 1)

    # 4. Re-cross 5 GB -> emits a NEW notice with announcement number 2.
    usage_repo.record_team_usage(
        TEAM,
        {TEAM_KNOWLEDGE: 5 * GIGABYTE + 100, MEMORY_GRAPH: 0, TEAM_WORKSPACE: 0, AGENTS_WORKSPACE: 0},
        measured_at=clock[0],
    )
    assert loop.check() == 1
    assert len(access.notices_for(TEAM, person_id="usr_admin", roles=("admin",))) == 2

    # 5. team_step_gb = 0 turns team notices off.
    loop.team_step_gb = 0
    usage_repo.record_team_usage(
        TEAM,
        {TEAM_KNOWLEDGE: 20 * GIGABYTE, MEMORY_GRAPH: 0, TEAM_WORKSPACE: 0, AGENTS_WORKSPACE: 0},
        measured_at=clock[0],
    )
    assert loop.check() == 0
    assert len(access.notices_for(TEAM, person_id="usr_admin", roles=("admin",))) == 2

    # 6. Stale team measurement (> STALE_AFTER) skips announcing and warns (C04).
    loop.team_step_gb = 5
    clock[0] = NOW + STALE_AFTER + timedelta(hours=1)
    with caplog.at_level("WARNING", logger="assistant_gateway.storage_usage"):
        assert loop.check() == 0
    assert "event=team_storage_usage_totals_stale" in caplog.text
    stale = loop.team_stale_finding()
    assert stale is not None
    assert stale.finding_id == TEAM_STALE_FINDING_ID
    assert stale.severity is StatusSeverity.WARNING


def test_team_usage_notice_id_is_bounded_and_scoped_per_team() -> None:
    """C04: distinct teams never collide and very long team IDs stay <= 120 chars."""

    long_team = "team_" + "x" * 100
    nid_a = team_usage_notice_id("team_a", 5 * GIGABYTE, 1)
    nid_b = team_usage_notice_id("team_b", 5 * GIGABYTE, 1)
    nid_long = team_usage_notice_id(long_team, 10_000 * GIGABYTE, 99_999)
    assert nid_a != nid_b
    assert len(nid_long) <= 120


def test_status_page_displays_team_storage_breakdown(tmp_path: Path) -> None:
    config = GatewayInstanceConfig.create(
        instance_name="status_team_usage",
        instance_root=str(tmp_path / "instance"),
        team_id=TEAM,
        timezone="UTC",
    )
    usage_repo = PersonStorageUsageRepository(config.manager_storage_settings)
    usage_repo.record_team_usage(
        TEAM,
        {
            TEAM_KNOWLEDGE: 1_200_000_000,
            MEMORY_GRAPH: 800_000_000,
            TEAM_WORKSPACE: 500_000_000,
            AGENTS_WORKSPACE: 100_000_000,
        },
        measured_at=NOW,
    )
    store_opens = 0

    def _open_store() -> PersonStorageUsageRepository:
        nonlocal store_opens
        store_opens += 1
        return usage_repo

    usage = StorageUsageNotices(
        team_id=TEAM,
        step_gb=5,
        team_step_gb=5,
        people=list,
        measure=dict,
        store=_open_store,
        send_notice_once=lambda _n: True,
        now=lambda: NOW,
    )
    access = AccessRepository(config.manager_storage_settings)

    async def _ok_keys() -> dict[str, object]:
        return {"endpoints": []}

    page = StatusPage(
        config=config,
        model_key_status=_ok_keys,
        send_notice_once=access.create_notice_if_absent,
        now=lambda: NOW,
        open_access_store=lambda: access,
        person_storage_totals=usage.status_findings,
    )
    report = asyncio.run(page.report())
    assert store_opens == 1, "C08: status_findings() opens the usage store once per Status check"
    by_id = {f.finding_id: f for f in report.findings}
    assert TEAM_SUMMARY_FINDING_ID in by_id
    summary_finding = by_id[TEAM_SUMMARY_FINDING_ID]
    assert summary_finding.severity is StatusSeverity.NOTE
    assert "2.6 GB" in summary_finding.title
    assert "Team knowledge pages and revisions: 1.2 GB" in summary_finding.details
    assert "Memory graph (memory_* tables): 800 MB" in summary_finding.details
    assert "Team workspace (workspaces/team): 500 MB" in summary_finding.details
    assert "Agents workspace (workspaces/agents): 100 MB" in summary_finding.details


def test_memory_graph_text_bytes_postgres_read_only_and_42p01_rollback() -> None:
    """F6: Postgres memory_* scan enforces read_only_repositories, uses octet_length, and rolls back 42P01."""

    class _MissingTableError(Exception):
        sqlstate = "42P01"

    class _FakeCursor:
        def __init__(self, row: DatabaseRow) -> None:
            self._row = row

        def fetchone(self) -> DatabaseRow:
            return self._row

    executed_sql: list[str] = []
    rollbacks = {"count": 0}
    closed = {"done": False}
    aborted = {"state": False}
    read_only_seen: list[bool] = []

    class _FakePgConn:
        def execute(self, sql: str):
            if aborted["state"]:
                raise RuntimeError("25P02: current transaction is aborted")
            executed_sql.append(sql)
            if "FROM memory_entities" in sql:
                aborted["state"] = True
                raise _MissingTableError('relation "memory_entities" does not exist')
            return _FakeCursor(DatabaseRow(["total"], (100,)))

        def rollback(self) -> None:
            rollbacks["count"] += 1
            aborted["state"] = False

        def close(self) -> None:
            closed["done"] = True

    def fake_connect(dsn: str):
        read_only_seen.append(repositories_are_read_only())
        return _FakePgConn()

    pg_settings = StorageSettings(
        backend=STORAGE_BACKEND_POSTGRES,
        postgres=PostgresStorageSettings(dsn="postgresql://user:pass@localhost/ua"),
    )
    with patch("custom_agents.storage_usage_runtime.connect_postgres", side_effect=fake_connect):
        total = _memory_graph_text_bytes(pg_settings)

    assert read_only_seen == [True]
    assert rollbacks["count"] == 1
    assert closed["done"] is True
    assert all("octet_length(" in sql for sql in executed_sql)
    # 7 memory_* tables minus 1 missing table = 6 tables * 100 bytes each.
    assert total == 600


def test_team_step_gb_zero_independent_of_person_step_gb_positive(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """F7: person_step_gb > 0 with team_step_gb == 0 sends person notice, suppresses team notices/stale warning, and notes off."""

    storage = _storage(tmp_path)
    usage_repo = PersonStorageUsageRepository(storage)
    access = AccessRepository(storage)
    alice = TeamPersonV1(
        person_id="usr_alice",
        person_ref="p-" + "a" * 22,
        team_id=TEAM,
        display_name="Alice",
        roles=("member",),
        standing=PersonStanding.ACTIVE,
        changed_at_utc=NOW - timedelta(days=10),
    )
    # Alice has 6 GB on manager side (fresh); team has 20 GB and is stale (> STALE_AFTER).
    usage_repo.record_side(TEAM, StorageSide.MANAGER, {"usr_alice": {FOLDER: 6 * GIGABYTE}}, measured_at=NOW)
    usage_repo.record_team_usage(
        TEAM,
        {TEAM_KNOWLEDGE: 20 * GIGABYTE, MEMORY_GRAPH: 0, TEAM_WORKSPACE: 0, AGENTS_WORKSPACE: 0},
        measured_at=NOW - STALE_AFTER - timedelta(days=1),
    )

    loop = StorageUsageNotices(
        team_id=TEAM,
        step_gb=5,
        team_step_gb=0,
        people=lambda: [alice],
        measure=lambda _ids: {"usr_alice": {}},
        store=lambda: usage_repo,
        send_notice_once=access.create_notice_if_absent,
        now=lambda: NOW,
    )

    with caplog.at_level("INFO", logger="assistant_gateway.storage_usage"):
        sent = loop.check()

    assert sent == 1
    assert "event=team_storage_usage_disabled" in caplog.text
    alice_notices = [n for n, _read in access.notices_for(TEAM, person_id="usr_alice", roles=("member",))]
    admin_notices = [n for n, _read in access.notices_for(TEAM, person_id="usr_admin", roles=("admin",))]
    assert len(alice_notices) == 1
    assert alice_notices[0].recipient_person_id == "usr_alice"
    assert admin_notices == []
    assert loop.team_stale_finding() is None
    summary_finding = loop.team_storage_finding()
    assert summary_finding is not None
    assert "turned off (gateway.storage_warnings.team_step_gb = 0)" in summary_finding.summary
