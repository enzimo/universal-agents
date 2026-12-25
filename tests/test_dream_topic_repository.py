"""Tests for storage/dream_topic_repository.py on SQLite 3 and real PostgreSQL 17."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
from typing import Any, Iterator
from uuid import uuid4

import pytest

from storage.artifact_repository import (
    REF_KIND_CONTEXT_EPOCH,
    RETENTION_TASK,
    create_artifact_repository,
)
from storage.config import StorageSettings, resolve_storage_settings
from storage.conversation_repository import create_conversation_repository
from storage.dream_topic_repository import (
    DreamCueInput,
    DreamDecisionMutation,
    DreamRedirectCycleError,
    DreamScopeError,
    DreamTopicRepository,
    DreamTopicStateChangedError,
    create_dream_topic_repository,
)
from storage.history_cleanup_repository import (
    HistoryCleanupPlanV1,
    HistoryCleanupRepository,
    select_conversation_turns,
)
from storage.person_departure_repository import PersonDepartureRepository

TEAM = "team_dream_repo"
ALICE = "alice_dream"
BOB = "bob_dream"
NOW = datetime(2026, 12, 20, 12, 0, 0, tzinfo=timezone.utc)

ALL_DREAM_TABLES = (
    "dream_topic_threads",
    "dream_topic_episodes",
    "dream_topic_decisions",
    "dream_topic_edges",
    "dream_tag_aliases",
    "dream_topic_cues",
    "dream_index_version",
    "dream_topic_held_rows",
)


def _iso(offset_hours: float = 0.0) -> str:
    return (NOW + timedelta(hours=offset_hours)).isoformat()


@contextmanager
def _postgres_storage() -> Iterator[StorageSettings]:
    from psycopg.conninfo import make_conninfo
    from storage.postgres_connection import connect_postgres

    dsn = os.environ.get("LIVE_TEST_POSTGRES_DSN", "").strip()
    if not dsn:
        pytest.skip("LIVE_TEST_POSTGRES_DSN is required for real PostgreSQL Dream repository tests")
    schema = "dream_repo_test_" + uuid4().hex
    with connect_postgres(dsn) as conn:
        conn.execute(f"CREATE SCHEMA {schema}")
        conn.commit()
    try:
        yield resolve_storage_settings(
            {
                "backend": "postgres",
                "postgres": {"dsn": make_conninfo(dsn, options=f"-csearch_path={schema}")},
            }
        )
    finally:
        with connect_postgres(dsn) as conn:
            conn.execute(f"DROP SCHEMA {schema} CASCADE")
            conn.commit()


@pytest.fixture(
    params=[
        "sqlite",
        pytest.param("postgres", marks=[pytest.mark.live, pytest.mark.postgres]),
    ]
)
def storage_settings(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[StorageSettings]:
    if request.param == "sqlite":
        yield resolve_storage_settings(
            {"backend": "sqlite", "sqlite": {"path": str(tmp_path / "task_history.db")}}
        )
    else:
        with _postgres_storage() as pg_settings:
            yield pg_settings


def _scan_all_dream_tables_for_marker(repo: DreamTopicRepository, marker: str) -> list[tuple[str, str]]:
    """Scan every text column of every dream_* table for a substring marker (true-deletion proof)."""

    needle = marker.casefold()
    hits: list[tuple[str, str]] = []
    with repo._connect() as conn:
        for table in ALL_DREAM_TABLES:
            rows = conn.execute(f"SELECT * FROM {table}").fetchall()
            for row in rows:
                for key in row.keys():
                    val = row[key]
                    if val is None or isinstance(val, (bytes, bytearray, memoryview)):
                        continue
                    if needle in str(val).casefold():
                        hits.append((table, f"{key}={val!r}"))
    return hits


def _count_rows_for_owner(repo: DreamTopicRepository, owner: str) -> dict[str, int]:
    b = repo.dialect.bind
    counts: dict[str, int] = {}
    with repo._connect() as conn:
        for table in ALL_DREAM_TABLES:
            if table == "dream_topic_held_rows":
                row = conn.execute(
                    f"SELECT COUNT(*) FROM {table} WHERE person_id = {b}",
                    (owner,),
                ).fetchone()
            else:
                row = conn.execute(
                    f"SELECT COUNT(*) FROM {table} WHERE owner_scope_key = {b}",
                    (owner,),
                ).fetchone()
            counts[table] = int(row[0] or 0)
    return counts


def _seed_conversation_with_turns(
    settings: StorageSettings,
    artifacts_dir: Path,
    *,
    person: str,
    conversation_id: str,
    turns: list[tuple[str, str]],
    base_offset_hours: float = -48.0,
) -> list[str]:
    conv_repo = create_conversation_repository(settings, artifacts_dir=artifacts_dir)
    conv_repo.ensure_thread(
        conversation_id=conversation_id,
        team_id=TEAM,
        owner_agent_id="lead_1",
        owner_agent_name="TeamArchitect",
        requester_name=person,
        requester_id=person,
        root_task_id=f"{conversation_id}_t1",
        subject_preview=turns[0][0][:80] if turns else "thread",
        owner_canonical_user_id=person,
    )
    task_ids: list[str] = []
    for idx, (problem, answer) in enumerate(turns, start=1):
        tid = f"{conversation_id}_t{idx}"
        task_ids.append(tid)
        conv_repo.append_turn(
            conversation_id=conversation_id,
            task_id=tid,
            followup_to_task_id=None,
            owner_agent_id="lead_1",
            owner_named_agent_type="TeamArchitect",
            requester_name=person,
            requester_id=person,
            requester_type="user_req",
            correlation_id=f"corr_{tid}",
            problem_text=problem,
            task_status="completed",
            owner_canonical_user_id=person,
        )
        conv_repo.update_turn_completion(
            task_id=tid,
            task_status="completed",
            final_answer_text=answer,
            turn_summary_text=answer,
        )
        ts = _iso(base_offset_hours + idx)
        with conv_repo._connect() as conn:
            conn.begin_write()
            b = conv_repo._dialect.bind
            conn.execute(
                f"UPDATE conversation_task_links SET created_at = {b}, updated_at = {b} "
                f"WHERE conversation_id = {b} AND task_id = {b}",
                (ts, ts, conversation_id, tid),
            )
            conn.commit()
    return task_ids


def _seed_active_epoch_snapshot(
    settings: StorageSettings,
    artifacts_dir: Path,
    *,
    conversation_id: str,
    person: str,
    through_turn: int = 1,
) -> str:
    conv_repo = create_conversation_repository(settings, artifacts_dir=artifacts_dir)
    epoch = conv_repo.commit_context_epoch(
        conversation_id=conversation_id,
        trigger="test",
        through_turn_index=through_turn,
        preserved_suffix_start_turn=through_turn + 1,
        latest_task_id=f"{conversation_id}_t{through_turn}",
        summary_json={"summary_markdown": "epoch summary"},
        summary_markdown="epoch summary",
        rehydration_manifest={},
        source_lengths_before={},
        source_lengths_after={},
        pre_compact_estimated_tokens=200,
        post_compact_estimated_tokens=80,
        compactor_type="heuristic",
        created_by_agent_id="lead_1",
        owner_canonical_user_id=person,
        base_snapshot_sha256="sha_initial",
        base_snapshot_json={"schema_version": 1, "sections": {}},
    )
    return str(epoch["context_epoch_id"])


def _run_cleanup_for_conversations(
    settings: StorageSettings,
    *,
    person: str,
    conversation_ids: list[str],
    limit_at: str,
    selected_at: str,
    excluded: tuple[str, ...] = ("active_other",),
    older_than: Any = None,
    turn_task_ids: list[str] = (),
) -> dict[str, int]:
    cleanup_repo = HistoryCleanupRepository(settings)
    sel, _excl = select_conversation_turns(
        cleanup_repo.person_turns(person, conversation_ids),
        limit_at=limit_at,
        selected_at=selected_at,
        excluded=excluded,
    )
    plan = HistoryCleanupPlanV1(
        order_id=f"ord_{uuid4().hex[:10]}",
        team_id=TEAM,
        person_id=person,
        actor_agent_id="lead_1",
        actor_agent_type="TeamArchitect",
        source_task_id=f"src_{uuid4().hex[:6]}",
        authority_mode="agreement",
        what="conversations",
        older_than=older_than,
        created_at=_iso(0),
        expires_at=_iso(24),
        selected_at=selected_at,
        conversations=tuple(sel),
    )
    cleanup_repo.save_plan(plan, at=NOW)
    cleanup_repo.start_deleting(plan.order_id, approval={"mode": "agreement"}, artifact_paths=[], at=NOW)
    return cleanup_repo.delete_manager_records(plan, task_ids=[], turn_task_ids=list(turn_task_ids))


def test_dream_schema_scope_crud_redirects_decisions_cues_and_version(
    storage_settings: StorageSettings,
    tmp_path: Path,
) -> None:
    art_dir = tmp_path / "art"
    repo = create_dream_topic_repository(storage_settings)

    # Removed unguarded paths stay absent.
    assert not hasattr(repo, "attach_episode")
    conv_repo = create_conversation_repository(storage_settings, artifacts_dir=art_dir)
    assert not hasattr(conv_repo, "mark_turns_dream_consolidated")

    # Non-personal scope and empty owner fail closed.
    with pytest.raises(DreamScopeError):
        repo.create_topic(team_id=TEAM, owner_scope_key=ALICE, title="Team Shared", scope_kind="team")
    with pytest.raises(DreamScopeError):
        repo.create_topic(team_id=TEAM, owner_scope_key="", title="Missing Owner")

    # Nullable optional int8 embedding bytes round-trip cleanly on SQLite BLOB & Postgres BYTEA.
    raw_emb = bytes([12, 240, 7, 128])
    t1 = repo.create_topic(
        team_id=TEAM,
        owner_scope_key=ALICE,
        title="Postgres Connection Pooling",
        tags=("postgres", "infra"),
        card_embedding=raw_emb,
        card_embedding_scale=0.125,
        card_embedding_dim=4,
    )
    assert t1.card_embedding == raw_emb
    assert t1.card_embedding_scale == pytest.approx(0.125)
    assert t1.card_embedding_dim == 4
    assert t1.epoch_inserted_seq == 1

    t2 = repo.create_topic(
        team_id=TEAM,
        owner_scope_key=ALICE,
        title="Pool Sizing Notes",
        tags=("pg-pool",),
    )
    assert t2.card_embedding is None
    assert t2.epoch_inserted_seq == 2

    # Seed real source turns for decision verification.
    _seed_conversation_with_turns(
        storage_settings,
        art_dir,
        person=ALICE,
        conversation_id="conv_a",
        turns=[("d1", "a1"), ("d2", "a2"), ("d3", "a3")],
    )
    ids_a = repo.record_decision(
        team_id=TEAM,
        owner_scope_key=ALICE,
        topic_id=t1.topic_id,
        decision=DreamDecisionMutation(
            decision_key="pool_size",
            decision_text="Use max 4 idle connections per DSN",
            action="active",
            source_conversation_id="conv_a",
            source_turn_index=1,
            valid_from_utc=_iso(-10),
        ),
    )
    ids_b = repo.record_decision(
        team_id=TEAM,
        owner_scope_key=ALICE,
        topic_id=t1.topic_id,
        decision=DreamDecisionMutation(
            decision_key="pool_size",
            decision_text="Use max 8 idle connections per DSN",
            action="supersede",
            source_conversation_id="conv_a",
            source_turn_index=2,
            valid_from_utc=_iso(-5),
        ),
    )
    decs = repo.list_decisions(team_id=TEAM, owner_scope_key=ALICE, topic_id=t1.topic_id)
    by_id = {d.decision_id: d for d in decs}
    assert by_id[ids_a[0]].status == "superseded"
    assert by_id[ids_a[0]].superseded_by_decision_id == ids_b[0]
    assert by_id[ids_a[0]].valid_until_utc == _iso(-5)
    assert by_id[ids_b[0]].status == "active"

    # Retraction immediately forces Layer-2 rebake.
    _seed_conversation_with_turns(
        storage_settings, art_dir, person=ALICE, conversation_id="conv_l2", turns=[("hello", "hi")]
    )
    _seed_active_epoch_snapshot(storage_settings, art_dir, conversation_id="conv_l2", person=ALICE)
    repo.record_decision(
        team_id=TEAM,
        owner_scope_key=ALICE,
        topic_id=t1.topic_id,
        decision=DreamDecisionMutation(
            decision_key="pool_size",
            decision_text="Retract custom idle limit",
            action="retract",
            retraction_reason="Use default pooling instead",
            source_conversation_id="conv_a",
            source_turn_index=3,
            valid_from_utc=_iso(-1),
        ),
    )
    latest_epoch = conv_repo.get_latest_context_epoch("conv_l2")
    assert latest_epoch is not None and latest_epoch["rebake_required"] is True
    assert latest_epoch["rebake_reason"] == "dream_decision_retracted"
    retracted = repo.list_retracted_or_superseded_decisions(
        team_id=TEAM, owner_scope_key=ALICE, topic_ids=[t1.topic_id]
    )
    assert {d.status for d in retracted} == {"superseded", "retracted"}

    # Commit tainted episode on t2 (cues must not be stored) and clean episode on t1.
    _seed_conversation_with_turns(
        storage_settings,
        art_dir,
        person=ALICE,
        conversation_id="conv_merge",
        turns=[("t1", "a1"), ("t2", "a2"), ("t3", "a3"), ("t4", "a4")],
    )
    res2 = repo.commit_episode_with_turn_guards(
        team_id=TEAM,
        owner_scope_key=ALICE,
        conversation_id="conv_merge",
        turn_indices=[1, 4],
        topic_id=t2.topic_id,
        episode_title="Pool Sizing Notes",
        episode_summary="Checked connection pool behavior.",
        cues=[DreamCueInput(cue_word="pgbouncer", origin="confirmed", source_conversation_id="conv_merge", source_turn_index=4)],
        external_content_tainted=True,
        taint_sources=("web_fetch",),
    )
    assert res2.committed and res2.episode_id
    assert repo.list_cues(team_id=TEAM, owner_scope_key=ALICE, episode_id=res2.episode_id) == []

    _seed_conversation_with_turns(
        storage_settings,
        art_dir,
        person=ALICE,
        conversation_id="conv_clean",
        turns=[("c1", "r1"), ("c2", "r2"), ("c3", "r3"), ("c4", "r4"), ("c5", "r5")],
    )
    res1 = repo.commit_episode_with_turn_guards(
        team_id=TEAM,
        owner_scope_key=ALICE,
        conversation_id="conv_clean",
        turn_indices=[2, 5],
        topic_id=t1.topic_id,
        episode_title="Postgres Connection Pooling",
        episode_summary="Clean discussion.",
        cues=[DreamCueInput(cue_word="idlepool", origin="dream", source_conversation_id="conv_clean", source_turn_index=2)],
    )
    assert res1.committed and res1.episode_id
    assert len(repo.list_cues(team_id=TEAM, owner_scope_key=ALICE, episode_id=res1.episode_id)) == 1

    ver_pre_edge = repo.get_index_version(team_id=TEAM, owner_scope_key=ALICE)
    edge = repo.add_edge(team_id=TEAM, owner_scope_key=ALICE, src_topic_id=t1.topic_id, dst_topic_id=t2.topic_id, relation="related")
    assert edge.relation == "related"
    ver_post_edge = repo.get_index_version(team_id=TEAM, owner_scope_key=ALICE)
    assert ver_pre_edge and ver_post_edge and ver_post_edge.version > ver_pre_edge.version

    alias = repo.upsert_tag_alias(
        team_id=TEAM,
        owner_scope_key=ALICE,
        alias_tag="pg-pool",
        canonical_tag="postgres",
        topic_id=t2.topic_id,
        episode_id=res2.episode_id,
    )
    assert alias.canonical_tag == "postgres"

    merged = repo.merge_topics(
        team_id=TEAM,
        owner_scope_key=ALICE,
        source_topic_id=t2.topic_id,
        target_topic_id=t1.topic_id,
    )
    assert merged.topic_id == t1.topic_id
    assert merged.external_content_tainted is True
    assert "web_fetch" in merged.taint_sources
    resolved_id, hops = repo.resolve_topic_id(team_id=TEAM, owner_scope_key=ALICE, topic_id=t2.topic_id)
    assert resolved_id == t1.topic_id and hops == (t2.topic_id,)
    assert repo.get_topic(team_id=TEAM, owner_scope_key=ALICE, topic_id=t2.topic_id).topic_id == t1.topic_id

    with pytest.raises(DreamRedirectCycleError):
        repo.merge_topics(team_id=TEAM, owner_scope_key=ALICE, source_topic_id=t1.topic_id, target_topic_id=t2.topic_id)

    # Owner isolation: Bob cannot see Alice's topic or version.
    assert repo.get_topic(team_id=TEAM, owner_scope_key=BOB, topic_id=t1.topic_id) is None
    assert repo.get_index_version(team_id=TEAM, owner_scope_key=BOB) is None


def test_merged_topic_cleanup_and_tainted_retraction_cleanup_erase_all_deleted_text(
    storage_settings: StorageSettings,
    tmp_path: Path,
) -> None:
    """Verify merged source stubs hold zero text, target deletion drops redirects, and tainted retractions erase cleanly."""

    art_dir = tmp_path / "art"
    repo = create_dream_topic_repository(storage_settings)

    # Part A: Merge source topic 'zebramark plan' into 'Billing', clean source then clean target.
    _seed_conversation_with_turns(
        storage_settings, art_dir, person=ALICE, conversation_id="conv_src", turns=[("zebramark plan details", "ok")], base_offset_hours=-72.0
    )
    _seed_conversation_with_turns(
        storage_settings, art_dir, person=ALICE, conversation_id="conv_dst", turns=[("Billing invoice notes", "ok")], base_offset_hours=-12.0
    )
    r_src = repo.commit_episode_with_turn_guards(
        team_id=TEAM,
        owner_scope_key=ALICE,
        conversation_id="conv_src",
        turn_indices=[1],
        topic_id=None,
        create_title="zebramark plan",
        episode_title="zebramark plan",
        episode_summary="Detailed zebramark plan summary.",
        tags=("zebramark",),
    )
    r_dst = repo.commit_episode_with_turn_guards(
        team_id=TEAM,
        owner_scope_key=ALICE,
        conversation_id="conv_dst",
        turn_indices=[1],
        topic_id=None,
        create_title="Billing",
        episode_title="Billing",
        episode_summary="Billing summary.",
        tags=("billing",),
    )
    assert r_src.topic_id and r_dst.topic_id
    repo.merge_topics(team_id=TEAM, owner_scope_key=ALICE, source_topic_id=r_src.topic_id, target_topic_id=r_dst.topic_id)

    # Clean source conversation -> zero occurrences of 'zebramark' anywhere (including merged redirect row!).
    _run_cleanup_for_conversations(
        storage_settings,
        person=ALICE,
        conversation_ids=["conv_src"],
        limit_at=_iso(1),
        selected_at=_iso(1),
        turn_task_ids=["conv_src_t1"],
    )
    assert _scan_all_dream_tables_for_marker(repo, "zebramark") == []
    assert repo.get_topic(team_id=TEAM, owner_scope_key=ALICE, topic_id=r_dst.topic_id) is not None

    # Clean target conversation too -> both target and redirect row are completely deleted!
    _run_cleanup_for_conversations(
        storage_settings,
        person=ALICE,
        conversation_ids=["conv_dst"],
        limit_at=_iso(1),
        selected_at=_iso(1),
        turn_task_ids=["conv_dst_t1"],
    )
    assert _scan_all_dream_tables_for_marker(repo, "zebramark") == []
    assert _count_rows_for_owner(repo, ALICE)["dream_topic_threads"] == 0

    # Part B: Tainted retraction from conversation B on a clean decision from conversation A.
    _seed_conversation_with_turns(
        storage_settings, art_dir, person=ALICE, conversation_id="conv_dec_a", turns=[("Use Postgres", "ok")], base_offset_hours=-48.0
    )
    _seed_conversation_with_turns(
        storage_settings, art_dir, person=ALICE, conversation_id="conv_ret_b", turns=[("Retract due to vendor leak", "ok")], base_offset_hours=-24.0
    )
    r_a = repo.commit_episode_with_turn_guards(
        team_id=TEAM,
        owner_scope_key=ALICE,
        conversation_id="conv_dec_a",
        turn_indices=[1],
        topic_id=None,
        create_title="Database Choice",
        episode_title="Database Choice",
        episode_summary="Selected Postgres.",
        decisions=[
            DreamDecisionMutation(
                decision_key="db_engine",
                decision_text="Use Postgres",
                action="active",
                source_conversation_id="conv_dec_a",
                source_turn_index=1,
                valid_from_utc=_iso(-48),
            )
        ],
    )
    assert r_a.committed and r_a.topic_id
    r_b = repo.commit_episode_with_turn_guards(
        team_id=TEAM,
        owner_scope_key=ALICE,
        conversation_id="conv_ret_b",
        turn_indices=[1],
        topic_id=r_a.topic_id,
        episode_title="Database Choice",
        episode_summary="Saw vendor issue.",
        external_content_tainted=True,
        taint_sources=("web_fetch",),
        decisions=[
            DreamDecisionMutation(
                decision_key="db_engine",
                decision_text="Retract Postgres",
                action="retract",
                retraction_reason="zebramark vendor leak",
                source_conversation_id="conv_ret_b",
                source_turn_index=1,
                external_content_tainted=True,
                taint_sources=("web_fetch",),
                valid_from_utc=_iso(-24),
            )
        ],
    )
    assert r_b.committed
    before_decs = repo.list_decisions(team_id=TEAM, owner_scope_key=ALICE, topic_id=r_a.topic_id)
    assert len(before_decs) == 1
    assert before_decs[0].status == "retracted"
    assert before_decs[0].external_content_tainted is True
    assert before_decs[0].retraction_external_content_tainted is True
    assert before_decs[0].retraction_source_conversation_id == "conv_ret_b"

    # Clean conversation B -> retraction reason & taint erased, decision reactivated cleanly, topic untainted!
    _run_cleanup_for_conversations(
        storage_settings,
        person=ALICE,
        conversation_ids=["conv_ret_b"],
        limit_at=_iso(1),
        selected_at=_iso(1),
        turn_task_ids=["conv_ret_b_t1"],
    )
    assert _scan_all_dream_tables_for_marker(repo, "zebramark") == []
    after_decs = repo.list_decisions(team_id=TEAM, owner_scope_key=ALICE, topic_id=r_a.topic_id)
    assert len(after_decs) == 1
    assert after_decs[0].status == "active"
    assert after_decs[0].retraction_reason is None
    assert after_decs[0].external_content_tainted is False
    assert after_decs[0].retraction_external_content_tainted is False
    rebuilt_topic = repo.get_topic(team_id=TEAM, owner_scope_key=ALICE, topic_id=r_a.topic_id)
    assert rebuilt_topic is not None and rebuilt_topic.external_content_tainted is False


def test_bitemporal_out_of_order_decisions_restatements_and_supersession_cleanup(
    storage_settings: StorageSettings,
    tmp_path: Path,
) -> None:
    """Verify new-then-old ordering, valid_until >= valid_from, restatement promotion, and supersession reactivation."""

    art_dir = tmp_path / "art"
    repo = create_dream_topic_repository(storage_settings)

    # 1. New-then-old supersede and old retraction must not displace newer decision.
    _seed_conversation_with_turns(
        storage_settings, art_dir, person=ALICE, conversation_id="conv_new", turns=[("Use Postgres", "ok")]
    )
    _seed_conversation_with_turns(
        storage_settings, art_dir, person=ALICE, conversation_id="conv_old", turns=[("Use MySQL", "ok"), ("Retract MySQL", "ok")]
    )
    r_new = repo.commit_episode_with_turn_guards(
        team_id=TEAM,
        owner_scope_key=ALICE,
        conversation_id="conv_new",
        turn_indices=[1],
        topic_id=None,
        create_title="Storage Engine",
        episode_title="Storage Engine",
        episode_summary="Chose Postgres on Dec 20.",
        decisions=[
            DreamDecisionMutation(
                decision_key="engine",
                decision_text="Use Postgres",
                action="active",
                source_conversation_id="conv_new",
                source_turn_index=1,
                valid_from_utc="2026-12-20T10:00:00+00:00",
            )
        ],
    )
    assert r_new.committed and r_new.topic_id

    # Older turn (Dec 1) arrives later -> inserted as already superseded, valid_until = Dec 20 >= Dec 1!
    r_old = repo.commit_episode_with_turn_guards(
        team_id=TEAM,
        owner_scope_key=ALICE,
        conversation_id="conv_old",
        turn_indices=[1],
        topic_id=r_new.topic_id,
        episode_title="Storage Engine",
        episode_summary="Earlier chose MySQL on Dec 1.",
        decisions=[
            DreamDecisionMutation(
                decision_key="engine",
                decision_text="Use MySQL",
                action="supersede",
                source_conversation_id="conv_old",
                source_turn_index=1,
                valid_from_utc="2026-12-01T10:00:00+00:00",
            )
        ],
    )
    assert r_old.committed
    decs = repo.list_decisions(team_id=TEAM, owner_scope_key=ALICE, topic_id=r_new.topic_id)
    by_text = {d.decision_text: d for d in decs}
    assert by_text["Use Postgres"].status == "active"
    assert by_text["Use Postgres"].valid_until_utc is None
    assert by_text["Use MySQL"].status == "superseded"
    assert by_text["Use MySQL"].superseded_by_decision_id == by_text["Use Postgres"].decision_id
    assert by_text["Use MySQL"].valid_until_utc == "2026-12-20T10:00:00+00:00"
    assert by_text["Use MySQL"].valid_until_utc >= by_text["Use MySQL"].valid_from_utc

    # Old retraction (Dec 5) retracts ONLY MySQL (valid on Dec 5), NEVER Postgres (Dec 20)!
    r_old_ret = repo.commit_episode_with_turn_guards(
        team_id=TEAM,
        owner_scope_key=ALICE,
        conversation_id="conv_old",
        turn_indices=[2],
        topic_id=r_new.topic_id,
        episode_title="Storage Engine",
        episode_summary="Retracted MySQL on Dec 5.",
        decisions=[
            DreamDecisionMutation(
                decision_key="engine",
                decision_text="Drop MySQL",
                action="retract",
                retraction_reason="Dropped MySQL on Dec 5",
                source_conversation_id="conv_old",
                source_turn_index=2,
                valid_from_utc="2026-12-05T10:00:00+00:00",
            )
        ],
    )
    assert r_old_ret.committed
    decs_after_ret = {d.decision_text: d for d in repo.list_decisions(team_id=TEAM, owner_scope_key=ALICE, topic_id=r_new.topic_id)}
    assert decs_after_ret["Use Postgres"].status == "active"
    assert decs_after_ret["Use MySQL"].status == "retracted"
    assert decs_after_ret["Use MySQL"].valid_until_utc == "2026-12-05T10:00:00+00:00"
    for d in decs_after_ret.values():
        if d.valid_until_utc is not None:
            assert d.valid_until_utc >= d.valid_from_utc

    # 2. Restatement preservation: A and B both state 'Use Redis'; cleaning A keeps decision active via B!
    _seed_conversation_with_turns(
        storage_settings, art_dir, person=ALICE, conversation_id="conv_rs_a", turns=[("Use Redis", "ok")], base_offset_hours=-40.0
    )
    _seed_conversation_with_turns(
        storage_settings, art_dir, person=ALICE, conversation_id="conv_rs_b", turns=[("Still use Redis", "ok")], base_offset_hours=-20.0
    )
    _seed_conversation_with_turns(
        storage_settings, art_dir, person=ALICE, conversation_id="conv_rs_c", turns=[("Switch to Valkey", "ok")], base_offset_hours=-5.0
    )
    ra = repo.commit_episode_with_turn_guards(
        team_id=TEAM,
        owner_scope_key=ALICE,
        conversation_id="conv_rs_a",
        turn_indices=[1],
        topic_id=None,
        create_title="Cache Tier",
        episode_title="Cache Tier",
        episode_summary="Picked Redis.",
        decisions=[
            DreamDecisionMutation(
                decision_key="cache",
                decision_text="Use Redis",
                action="active",
                source_conversation_id="conv_rs_a",
                source_turn_index=1,
                valid_from_utc=_iso(-40),
            )
        ],
    )
    assert ra.committed and ra.topic_id
    rb = repo.commit_episode_with_turn_guards(
        team_id=TEAM,
        owner_scope_key=ALICE,
        conversation_id="conv_rs_b",
        turn_indices=[1],
        topic_id=ra.topic_id,
        episode_title="Cache Tier",
        episode_summary="Confirmed Redis.",
        decisions=[
            DreamDecisionMutation(
                decision_key="cache",
                decision_text="Use Redis",
                action="active",
                source_conversation_id="conv_rs_b",
                source_turn_index=1,
                valid_from_utc=_iso(-20),
            )
        ],
    )
    assert rb.committed
    # Clean A -> Redis survives because B's restatement is promoted!
    _run_cleanup_for_conversations(
        storage_settings,
        person=ALICE,
        conversation_ids=["conv_rs_a"],
        limit_at=_iso(1),
        selected_at=_iso(1),
        turn_task_ids=["conv_rs_a_t1"],
    )
    cache_decs = repo.list_decisions(team_id=TEAM, owner_scope_key=ALICE, topic_id=ra.topic_id)
    assert len(cache_decs) == 1
    assert cache_decs[0].decision_text == "Use Redis"
    assert cache_decs[0].status == "active"
    assert cache_decs[0].source_conversation_id == "conv_rs_b"

    # 3. Superseding v2 (from C) deleted -> v1 (from B) reactivated with zero dangling superseded_by_decision_id!
    rc = repo.commit_episode_with_turn_guards(
        team_id=TEAM,
        owner_scope_key=ALICE,
        conversation_id="conv_rs_c",
        turn_indices=[1],
        topic_id=ra.topic_id,
        episode_title="Cache Tier",
        episode_summary="Switched to Valkey.",
        decisions=[
            DreamDecisionMutation(
                decision_key="cache",
                decision_text="Use Valkey",
                action="supersede",
                source_conversation_id="conv_rs_c",
                source_turn_index=1,
                valid_from_utc=_iso(-5),
            )
        ],
    )
    assert rc.committed
    _run_cleanup_for_conversations(
        storage_settings,
        person=ALICE,
        conversation_ids=["conv_rs_c"],
        limit_at=_iso(1),
        selected_at=_iso(1),
        turn_task_ids=["conv_rs_c_t1"],
    )
    reactivated = repo.list_decisions(team_id=TEAM, owner_scope_key=ALICE, topic_id=ra.topic_id)
    assert len(reactivated) == 1
    assert reactivated[0].decision_text == "Use Redis"
    assert reactivated[0].status == "active"
    assert reactivated[0].superseded_by_decision_id is None
    assert reactivated[0].valid_until_utc is None


def test_stale_summary_version_guard_deleted_topic_id_slug_dedup_and_guards(
    storage_settings: StorageSettings,
    tmp_path: Path,
) -> None:
    """Verify optimistic version guard, deleted topic_id refusal, duplicate slug dedup, source-turn cue guards, and cross-person edge/alias checks."""

    art_dir = tmp_path / "art"
    repo = create_dream_topic_repository(storage_settings)

    # 1. Stale pre-built summary rejected when cleanup happens between summary read and commit.
    _seed_conversation_with_turns(storage_settings, art_dir, person=ALICE, conversation_id="c_1", turns=[("secret_c1_token", "ok")], base_offset_hours=-60.0)
    _seed_conversation_with_turns(storage_settings, art_dir, person=ALICE, conversation_id="c_2", turns=[("keep_c2", "ok")], base_offset_hours=-30.0)
    _seed_conversation_with_turns(storage_settings, art_dir, person=ALICE, conversation_id="c_3", turns=[("new_c3", "ok")], base_offset_hours=-5.0)
    r1 = repo.commit_episode_with_turn_guards(
        team_id=TEAM, owner_scope_key=ALICE, conversation_id="c_1", turn_indices=[1], topic_id=None,
        create_title="Kafka Cluster", episode_title="Kafka Cluster", episode_summary="Discussed secret_c1_token.",
    )
    r2 = repo.commit_episode_with_turn_guards(
        team_id=TEAM, owner_scope_key=ALICE, conversation_id="c_2", turn_indices=[1], topic_id=r1.topic_id,
        episode_title="Kafka Cluster", episode_summary="Discussed keep_c2.",
    )
    assert r1.topic_id and r2.index_version
    observed_token = r2.index_version.token

    # Cleanup deletes c_1 between summary read and c_3 commit!
    _run_cleanup_for_conversations(
        storage_settings, person=ALICE, conversation_ids=["c_1"], limit_at=_iso(1), selected_at=_iso(1), turn_task_ids=["c_1_t1"]
    )
    # Missing expected_index_version when passing rebuilt_summary_text fails closed.
    with pytest.raises(ValueError):
        repo.commit_episode_with_turn_guards(
            team_id=TEAM, owner_scope_key=ALICE, conversation_id="c_3", turn_indices=[1], topic_id=r1.topic_id,
            episode_summary="c_3", rebuilt_summary_text="stale summary with secret_c1_token",
        )
    # Stale expected_index_version rejects cleanly; secret_c1_token never returns!
    r3_stale = repo.commit_episode_with_turn_guards(
        team_id=TEAM, owner_scope_key=ALICE, conversation_id="c_3", turn_indices=[1], topic_id=r1.topic_id,
        episode_summary="c_3", rebuilt_summary_text="stale summary with secret_c1_token",
        expected_index_version=observed_token,
    )
    assert r3_stale.committed is False and r3_stale.reason == "topic_state_changed"
    assert _scan_all_dream_tables_for_marker(repo, "secret_c1_token") == []

    # update_topic also requires and checks expected_index_version for summary_text/card_embedding.
    with pytest.raises(ValueError):
        repo.update_topic(team_id=TEAM, owner_scope_key=ALICE, topic_id=r1.topic_id, summary_text="no ver")
    with pytest.raises(DreamTopicStateChangedError):
        repo.update_topic(
            team_id=TEAM, owner_scope_key=ALICE, topic_id=r1.topic_id, summary_text="stale",
            expected_index_version=observed_token,
        )

    # 2. Refusing a topic_id that was deleted meanwhile (never recreates under deleted ID).
    temp_topic = repo.create_topic(team_id=TEAM, owner_scope_key=ALICE, title="Temp Deleted")
    repo.delete_topic(team_id=TEAM, owner_scope_key=ALICE, topic_id=temp_topic.topic_id)
    r_deleted_tid = repo.commit_episode_with_turn_guards(
        team_id=TEAM, owner_scope_key=ALICE, conversation_id="c_3", turn_indices=[1], topic_id=temp_topic.topic_id,
        episode_summary="Must fail",
    )
    assert r_deleted_tid.committed is False and r_deleted_tid.reason == "topic_not_found"
    assert repo.get_topic(team_id=TEAM, owner_scope_key=ALICE, topic_id=temp_topic.topic_id) is None

    # 3. Duplicate slug deduplication: two creators of slug 'kafka-ops' produce strictly 1 topic!
    _seed_conversation_with_turns(storage_settings, art_dir, person=ALICE, conversation_id="c_k1", turns=[("kafka ops 1", "ok")])
    _seed_conversation_with_turns(storage_settings, art_dir, person=ALICE, conversation_id="c_k2", turns=[("kafka ops 2", "ok")])
    rk1 = repo.commit_episode_with_turn_guards(
        team_id=TEAM, owner_scope_key=ALICE, conversation_id="c_k1", turn_indices=[1], topic_id=None,
        create_title="Kafka Ops", create_slug="kafka-ops", episode_summary="ep1",
    )
    rk2 = repo.commit_episode_with_turn_guards(
        team_id=TEAM, owner_scope_key=ALICE, conversation_id="c_k2", turn_indices=[1], topic_id=None,
        create_title="Kafka Ops", create_slug="kafka-ops", episode_summary="ep2",
    )
    assert rk1.committed and rk2.committed
    assert rk1.topic_id == rk2.topic_id
    kafka_topics = [t for t in repo.list_topics(team_id=TEAM, owner_scope_key=ALICE) if t.slug == "kafka-ops"]
    assert len(kafka_topics) == 1

    # 4. C16: add_cues rejects empty source turn and cleaned/foreign source turns.
    with pytest.raises(ValueError):
        repo.add_cues(
            team_id=TEAM, owner_scope_key=ALICE, topic_id=rk1.topic_id, episode_id=rk1.episode_id,
            cues=[DreamCueInput(cue_word="badcue", origin="confirmed", source_conversation_id="", source_turn_index=0)],
        )
    # Cleaned c_1 turn returns 0 (not inserted).
    assert repo.add_cues(
        team_id=TEAM, owner_scope_key=ALICE, topic_id=rk1.topic_id, episode_id=rk1.episode_id,
        cues=[DreamCueInput(cue_word="ghostcue", origin="confirmed", source_conversation_id="c_1", source_turn_index=1)],
    ) == 0

    # 5. C17: Cross-person and nonexistent topic/episode IDs refused in add_edge and upsert_tag_alias.
    bob_topic = repo.create_topic(team_id=TEAM, owner_scope_key=BOB, title="Bob Private")
    with pytest.raises(KeyError):
        repo.add_edge(team_id=TEAM, owner_scope_key=ALICE, src_topic_id=bob_topic.topic_id, dst_topic_id=rk1.topic_id)
    with pytest.raises(KeyError):
        repo.add_edge(team_id=TEAM, owner_scope_key=ALICE, src_topic_id=rk1.topic_id, dst_topic_id="dtopic_nonexistent")
    with pytest.raises(KeyError):
        repo.upsert_tag_alias(
            team_id=TEAM, owner_scope_key=ALICE, alias_tag="steal", canonical_tag="bob", topic_id=bob_topic.topic_id
        )
    with pytest.raises(KeyError):
        repo.upsert_tag_alias(
            team_id=TEAM, owner_scope_key=ALICE, alias_tag="badep", canonical_tag="kafka", topic_id=rk1.topic_id, episode_id="dep_missing"
        )


def test_atomic_episode_commit_blocks_cleanup_departure_and_overlapping_races(
    storage_settings: StorageSettings,
    tmp_path: Path,
) -> None:
    art_dir = tmp_path / "artifacts"
    repo = create_dream_topic_repository(storage_settings)
    conv_repo = create_conversation_repository(storage_settings, artifacts_dir=art_dir)
    dep_repo = PersonDepartureRepository(storage_settings)

    _seed_conversation_with_turns(
        storage_settings,
        art_dir,
        person=ALICE,
        conversation_id="conv_race",
        turns=[(f"Turn {i} topic auth", f"Answer {i}") for i in range(1, 7)],
    )
    res1 = repo.commit_episode_with_turn_guards(
        team_id=TEAM,
        owner_scope_key=ALICE,
        conversation_id="conv_race",
        turn_indices=[1, 2, 3, 4, 5],
        topic_id=None,
        create_title="Auth Migration",
        episode_title="Auth Migration",
        episode_summary="Migrated auth tokens.",
        decisions=[
            DreamDecisionMutation(
                decision_key="token_format",
                decision_text="Use Ed25519 JWTs",
                source_conversation_id="conv_race",
                source_turn_index=2,
            )
        ],
        cues=[DreamCueInput(cue_word="ed25519", origin="dream", source_conversation_id="conv_race", source_turn_index=2)],
    )
    assert res1.committed is True and res1.topic_id is not None

    candidates = conv_repo.list_dream_consolidation_candidates(
        owner_canonical_user_id=ALICE, team_id=TEAM, conversation_id="conv_race"
    )
    assert [int(t["turn_index"]) for t in candidates] == [6]

    res_overlap = repo.commit_episode_with_turn_guards(
        team_id=TEAM,
        owner_scope_key=ALICE,
        conversation_id="conv_race",
        turn_indices=[1, 2, 3, 4, 5, 6],
        topic_id=res1.topic_id,
        episode_title="Auth Migration",
        episode_summary="Duplicate overlap.",
    )
    assert res_overlap.committed is False and res_overlap.reason == "turn_already_consolidated"
    assert len(repo.list_episodes(team_id=TEAM, owner_scope_key=ALICE, topic_id=res1.topic_id)) == 1

    # Cleanup committed between read and commit -> rejected.
    _seed_conversation_with_turns(
        storage_settings,
        art_dir,
        person=ALICE,
        conversation_id="conv_deleted_mid",
        turns=[("Secret turn 1", "Ans 1"), ("Secret turn 2", "Ans 2")],
        base_offset_hours=-100.0,
    )
    _run_cleanup_for_conversations(
        storage_settings,
        person=ALICE,
        conversation_ids=["conv_deleted_mid"],
        limit_at=_iso(1),
        selected_at=_iso(1),
        turn_task_ids=["conv_deleted_mid_t1", "conv_deleted_mid_t2"],
    )
    res_after_cleanup = repo.commit_episode_with_turn_guards(
        team_id=TEAM,
        owner_scope_key=ALICE,
        conversation_id="conv_deleted_mid",
        turn_indices=[1, 2],
        topic_id=None,
        create_title="Deleted Secret",
        episode_summary="Must not be written.",
    )
    assert res_after_cleanup.committed is False
    assert _scan_all_dream_tables_for_marker(repo, "Deleted Secret") == []

    # Departure hold committed between read and commit -> rejected.
    _seed_conversation_with_turns(
        storage_settings,
        art_dir,
        person=BOB,
        conversation_id="conv_bob_depart",
        turns=[("Bob work turn", "Bob answer")],
    )
    dep_repo.hold_person_records(TEAM, BOB, at=NOW)
    res_after_hold = repo.commit_episode_with_turn_guards(
        team_id=TEAM,
        owner_scope_key=BOB,
        conversation_id="conv_bob_depart",
        turn_indices=[1],
        topic_id=None,
        create_title="Bob Ghost Topic",
        episode_summary="Must not be written.",
    )
    assert res_after_hold.committed is False
    assert _count_rows_for_owner(repo, BOB)["dream_topic_threads"] == 0


def test_history_cleanup_true_deletion_partial_and_dragged_thread_cues(
    storage_settings: StorageSettings,
    tmp_path: Path,
) -> None:
    art_dir = tmp_path / "artifacts"
    repo = create_dream_topic_repository(storage_settings)
    conv_repo = create_conversation_repository(storage_settings, artifacts_dir=art_dir)
    cleanup_repo = HistoryCleanupRepository(storage_settings)

    _seed_conversation_with_turns(
        storage_settings,
        art_dir,
        person=ALICE,
        conversation_id="conv_partial",
        turns=[
            ("Old turn 1 xylophone_secret_marker", "Answer 1"),
            ("Old turn 2 xylophone_secret_marker", "Answer 2"),
            ("Recent turn 3 survivor_detail", "Answer 3"),
        ],
        base_offset_hours=-72.0,
    )
    with conv_repo._connect() as conn:
        conn.begin_write()
        b = conv_repo._dialect.bind
        recent_ts = _iso(-2.0)
        conn.execute(
            f"UPDATE conversation_task_links SET created_at = {b}, updated_at = {b} "
            f"WHERE conversation_id = {b} AND turn_index = 3",
            (recent_ts, recent_ts, "conv_partial"),
        )
        conn.commit()

    _seed_conversation_with_turns(
        storage_settings, art_dir, person=ALICE, conversation_id="conv_intact", turns=[("Intact billing", "ok")], base_offset_hours=-4.0
    )
    _seed_conversation_with_turns(
        storage_settings, art_dir, person=ALICE, conversation_id="conv_active_l2", turns=[("Active chat", "ok")], base_offset_hours=-1.0
    )
    _seed_active_epoch_snapshot(storage_settings, art_dir, conversation_id="conv_active_l2", person=ALICE)
    _seed_conversation_with_turns(
        storage_settings, art_dir, person=ALICE, conversation_id="conv_dragged", turns=[("Dragging with quartz_dragged_marker", "ok")], base_offset_hours=-96.0
    )

    res_intact = repo.commit_episode_with_turn_guards(
        team_id=TEAM,
        owner_scope_key=ALICE,
        conversation_id="conv_intact",
        turn_indices=[1],
        topic_id=None,
        create_title="Billing Architecture",
        episode_title="Billing Architecture",
        episode_summary="Intact billing episode summary.",
        tags=("billing",),
        decisions=[
            DreamDecisionMutation(
                decision_key="invoice_currency",
                decision_text="Bill in USD",
                source_conversation_id="conv_intact",
                source_turn_index=1,
            )
        ],
        cues=[DreamCueInput(cue_word="invoicing", origin="dream", source_conversation_id="conv_intact", source_turn_index=1)],
    )
    assert res_intact.committed and res_intact.topic_id and res_intact.episode_id and res_intact.index_version

    res_partial = repo.commit_episode_with_turn_guards(
        team_id=TEAM,
        owner_scope_key=ALICE,
        conversation_id="conv_partial",
        turn_indices=[1, 2, 3],
        topic_id=res_intact.topic_id,
        episode_title="xylophone_secret_marker title",
        episode_summary="Discussed xylophone_secret_marker in turns 1-2 and survivor_detail in turn 3.",
        tags=("xylophone_secret_marker", "billing"),
        decisions=[
            DreamDecisionMutation(
                decision_key="legacy_gateway",
                decision_text="Use xylophone_secret_marker gateway",
                source_conversation_id="conv_partial",
                source_turn_index=1,
            )
        ],
        cues=[DreamCueInput(cue_word="xylophone_secret_marker", origin="confirmed", source_conversation_id="conv_partial", source_turn_index=2)],
        aliases=[("xylophone_secret_marker", "xylophone_secret_marker")],
        card_embedding=b"\x01\x02\x03\x04",
        card_embedding_scale=0.5,
        card_embedding_dim=4,
        expected_index_version=res_intact.index_version.token,
    )
    assert res_partial.committed and res_partial.index_version
    repo.update_topic(
        team_id=TEAM,
        owner_scope_key=ALICE,
        topic_id=res_intact.topic_id,
        title="Billing xylophone_secret_marker",
        summary_text="Summary mentioning xylophone_secret_marker",
        expected_index_version=res_partial.index_version.token,
    )

    added_drag = repo.add_cues(
        team_id=TEAM,
        owner_scope_key=ALICE,
        topic_id=res_intact.topic_id,
        episode_id=res_intact.episode_id,
        cues=[
            DreamCueInput(
                cue_word="quartz_dragged_marker",
                origin="confirmed",
                weight=1.5,
                source_conversation_id="conv_dragged",
                source_turn_index=1,
            )
        ],
    )
    assert added_drag == 1
    ver_before = repo.get_index_version(team_id=TEAM, owner_scope_key=ALICE)
    assert ver_before is not None

    cutoff_date = (NOW - timedelta(days=1)).date()
    cutoff_iso = datetime(cutoff_date.year, cutoff_date.month, cutoff_date.day, tzinfo=timezone.utc).isoformat()
    sel, _excl = select_conversation_turns(
        cleanup_repo.person_turns(ALICE, ["conv_partial", "conv_dragged", "conv_intact", "conv_active_l2"]),
        limit_at=cutoff_iso,
        selected_at=_iso(0),
        excluded=("conv_active_l2",),
    )
    by_conv = {item.conversation_id: item for item in sel}
    assert by_conv["conv_partial"].whole is False and by_conv["conv_partial"].through_turn_index == 2
    assert by_conv["conv_dragged"].whole is True

    _run_cleanup_for_conversations(
        storage_settings,
        person=ALICE,
        conversation_ids=["conv_partial", "conv_dragged", "conv_intact", "conv_active_l2"],
        limit_at=cutoff_iso,
        selected_at=_iso(0),
        excluded=("conv_active_l2",),
        older_than=cutoff_date,
        turn_task_ids=["conv_partial_t1", "conv_partial_t2", "conv_dragged_t1"],
    )

    assert _scan_all_dream_tables_for_marker(repo, "xylophone_secret_marker") == []
    assert _scan_all_dream_tables_for_marker(repo, "quartz_dragged_marker") == []

    surviving_turns = conv_repo.get_conversation_turns(conversation_id="conv_partial")
    assert len(surviving_turns) == 1 and surviving_turns[0]["turn_index"] == 3
    assert surviving_turns[0]["dream_consolidated_at_utc"] is None
    assert surviving_turns[0]["dream_episode_id"] is None

    rebuilt = repo.get_topic(team_id=TEAM, owner_scope_key=ALICE, topic_id=res_intact.topic_id)
    assert rebuilt is not None
    assert rebuilt.title == "Billing Architecture"
    assert rebuilt.card_embedding is None
    assert [c.cue_word for c in repo.list_cues(team_id=TEAM, owner_scope_key=ALICE, topic_id=res_intact.topic_id)] == ["invoicing"]

    ver_after = repo.get_index_version(team_id=TEAM, owner_scope_key=ALICE)
    assert ver_after is not None and ver_after.version > ver_before.version
    l2_epoch = conv_repo.get_latest_context_epoch("conv_active_l2")
    assert l2_epoch is not None and l2_epoch["rebake_required"] is True


def test_person_departure_hold_restore_purge_zero_residual_rows(
    storage_settings: StorageSettings,
    tmp_path: Path,
) -> None:
    art_dir = tmp_path / "art"
    repo = create_dream_topic_repository(storage_settings)
    dep_repo = PersonDepartureRepository(storage_settings)

    _seed_conversation_with_turns(
        storage_settings, art_dir, person=ALICE, conversation_id="conv_a1", turns=[("t1", "a1"), ("t2", "a2"), ("t3", "a3")]
    )
    alice_t1 = repo.create_topic(
        team_id=TEAM,
        owner_scope_key=ALICE,
        title="Alice Roadmap",
        tags=("roadmap",),
        card_embedding=b"\x0a\x14\x1e\x28",
        card_embedding_scale=0.25,
        card_embedding_dim=4,
    )
    alice_t2 = repo.create_topic(team_id=TEAM, owner_scope_key=ALICE, title="Alice Infra", tags=("infra",))
    res_ep = repo.commit_episode_with_turn_guards(
        team_id=TEAM,
        owner_scope_key=ALICE,
        conversation_id="conv_a1",
        turn_indices=[1, 3],
        topic_id=alice_t1.topic_id,
        episode_title="Alice Roadmap",
        episode_summary="Planned Q4 launch.",
        decisions=[
            DreamDecisionMutation(
                decision_key="launch",
                decision_text="Ship in Oct",
                source_conversation_id="conv_a1",
                source_turn_index=1,
                valid_from_utc=_iso(-10),
            ),
            DreamDecisionMutation(
                decision_key="launch",
                decision_text="Retract Oct ship",
                action="retract",
                retraction_reason="Delayed to Nov",
                source_conversation_id="conv_a1",
                source_turn_index=3,
                external_content_tainted=True,
                taint_sources=("web_fetch",),
                valid_from_utc=_iso(-2),
            ),
        ],
        cues=[DreamCueInput(cue_word="roadmap_cue", origin="confirmed", source_conversation_id="conv_a1", source_turn_index=3)],
    )
    assert res_ep.committed and res_ep.episode_id
    repo.add_edge(team_id=TEAM, owner_scope_key=ALICE, src_topic_id=alice_t1.topic_id, dst_topic_id=alice_t2.topic_id, relation="depends_on")
    repo.upsert_tag_alias(
        team_id=TEAM,
        owner_scope_key=ALICE,
        alias_tag="q4-plan",
        canonical_tag="roadmap",
        topic_id=alice_t1.topic_id,
        episode_id=res_ep.episode_id,
    )
    bob_t1 = repo.create_topic(team_id=TEAM, owner_scope_key=BOB, title="Bob Private Topic", tags=("bob",))
    old_alice_ver = repo.get_index_version(team_id=TEAM, owner_scope_key=ALICE)
    assert old_alice_ver is not None

    dep_repo.hold_person_records(TEAM, ALICE, at=NOW)
    alice_held_counts = _count_rows_for_owner(repo, ALICE)
    for live_tbl in ALL_DREAM_TABLES[:-1]:
        assert alice_held_counts[live_tbl] == 0
    assert alice_held_counts["dream_topic_held_rows"] > 0
    assert repo.get_topic(team_id=TEAM, owner_scope_key=BOB, topic_id=bob_t1.topic_id) is not None

    dep_repo.restore_person_records(TEAM, ALICE)
    restored_t1 = repo.get_topic(team_id=TEAM, owner_scope_key=ALICE, topic_id=alice_t1.topic_id)
    assert restored_t1 is not None and restored_t1.card_embedding == b"\x0a\x14\x1e\x28"
    restored_decs = repo.list_decisions(team_id=TEAM, owner_scope_key=ALICE, topic_id=alice_t1.topic_id)
    assert len(restored_decs) == 1
    assert restored_decs[0].retraction_source_conversation_id == "conv_a1"
    assert restored_decs[0].retraction_external_content_tainted is True
    assert _count_rows_for_owner(repo, ALICE)["dream_topic_held_rows"] == 0
    restored_ver = repo.get_index_version(team_id=TEAM, owner_scope_key=ALICE)
    assert restored_ver is not None and restored_ver.generation_id != old_alice_ver.generation_id

    dep_repo.hold_person_records(TEAM, ALICE, at=NOW + timedelta(days=1))
    dep_repo.delete_held_rows(TEAM, ALICE)
    post_purge = _count_rows_for_owner(repo, ALICE)
    assert all(count == 0 for count in post_purge.values()), f"Residual rows after purge: {post_purge}"
    assert repo.get_topic(team_id=TEAM, owner_scope_key=BOB, topic_id=bob_t1.topic_id) is not None

    repo.create_topic(team_id=TEAM, owner_scope_key=ALICE, title="Alice Fresh Start")
    new_ver = repo.get_index_version(team_id=TEAM, owner_scope_key=ALICE)
    assert new_ver is not None and new_ver.generation_id != restored_ver.generation_id and new_ver.version == 1


@pytest.mark.live
@pytest.mark.postgres
def test_postgres_concurrent_history_cleanup_and_departure_hold_no_deadlock(
    tmp_path: Path,
) -> None:
    """Real PostgreSQL 17 lock-order test: Alice cleanup (with compacted epoch artifact ref) vs Bob departure hold."""

    with _postgres_storage() as pg_settings:
        art_dir = tmp_path / "pg_art"
        art_dir.mkdir(parents=True, exist_ok=True)
        dream_repo = create_dream_topic_repository(pg_settings)
        cleanup_repo = HistoryCleanupRepository(pg_settings)
        dep_repo = PersonDepartureRepository(pg_settings)
        art_repo = create_artifact_repository(pg_settings)

        for iteration in range(4):
            alice_id = f"{ALICE}_{iteration}"
            bob_id = f"{BOB}_{iteration}"
            alice_conv = f"conv_pg_alice_{iteration}"
            bob_conv = f"conv_pg_bob_{iteration}"

            _seed_conversation_with_turns(
                pg_settings, art_dir, person=alice_id, conversation_id=alice_conv, turns=[("Alice old", "Ans")], base_offset_hours=-72.0
            )
            epoch_id = _seed_active_epoch_snapshot(pg_settings, art_dir, conversation_id=alice_conv, person=alice_id)
            art_file = art_dir / f"alice_ep_{iteration}.txt"
            art_file.write_text("epoch artifact", encoding="utf-8")
            art_repo.register_artifact(
                team_id=TEAM,
                owner_canonical_user_id=alice_id,
                owner_agent_id="lead_1",
                storage_path=str(art_file),
                source_task_id=f"{alice_conv}_t1",
                source_conversation_id=alice_conv,
                artifact_kind="tool_result",
                retention_class=RETENTION_TASK,
                initial_refs=[(REF_KIND_CONTEXT_EPOCH, epoch_id)],
            )
            dream_repo.commit_episode_with_turn_guards(
                team_id=TEAM,
                owner_scope_key=alice_id,
                conversation_id=alice_conv,
                turn_indices=[1],
                topic_id=None,
                create_title="Alice Topic",
                episode_summary="Alice summary.",
            )

            _seed_conversation_with_turns(
                pg_settings, art_dir, person=bob_id, conversation_id=bob_conv, turns=[("Bob chat", "Bob ans")], base_offset_hours=-12.0
            )
            bob_file = art_dir / f"bob_art_{iteration}.txt"
            bob_file.write_text("bob artifact", encoding="utf-8")
            art_repo.register_artifact(
                team_id=TEAM,
                owner_canonical_user_id=bob_id,
                owner_agent_id="lead_1",
                storage_path=str(bob_file),
                source_task_id=f"{bob_conv}_t1",
                source_conversation_id=bob_conv,
                artifact_kind="tool_result",
                retention_class=RETENTION_TASK,
            )
            dream_repo.commit_episode_with_turn_guards(
                team_id=TEAM,
                owner_scope_key=bob_id,
                conversation_id=bob_conv,
                turn_indices=[1],
                topic_id=None,
                create_title="Bob Topic",
                episode_summary="Bob summary.",
            )

            sel, _ = select_conversation_turns(
                cleanup_repo.person_turns(alice_id, [alice_conv]),
                limit_at=_iso(1),
                selected_at=_iso(1),
                excluded=("active_other",),
            )
            plan = HistoryCleanupPlanV1(
                order_id=f"ord_pg_{iteration}_{uuid4().hex[:6]}",
                team_id=TEAM,
                person_id=alice_id,
                actor_agent_id="lead_1",
                actor_agent_type="TeamArchitect",
                source_task_id=f"src_pg_{iteration}",
                authority_mode="agreement",
                what="conversations",
                created_at=_iso(0),
                expires_at=_iso(24),
                selected_at=_iso(1),
                conversations=tuple(sel),
            )
            cleanup_repo.save_plan(plan, at=NOW)
            cleanup_repo.start_deleting(plan.order_id, approval={"mode": "agreement"}, artifact_paths=[], at=NOW)

            def _run_cleanup() -> dict[str, int]:
                return cleanup_repo.delete_manager_records(
                    plan, task_ids=[], turn_task_ids=[f"{alice_conv}_t1"]
                )

            def _run_hold() -> int:
                return dep_repo.hold_person_records(TEAM, bob_id, at=NOW)

            with ThreadPoolExecutor(max_workers=2) as pool:
                f1 = pool.submit(_run_cleanup)
                f2 = pool.submit(_run_hold)
                cleanup_res = f1.result(timeout=20)
                hold_res = f2.result(timeout=20)

            assert cleanup_res.get("dream_topic_threads", 0) >= 1
            assert hold_res >= 1
            assert _count_rows_for_owner(dream_repo, alice_id)["dream_topic_threads"] == 0
            assert _count_rows_for_owner(dream_repo, bob_id)["dream_topic_threads"] == 0


def test_history_cleanup_lock_order_dream_before_artifact(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Assert delete_manager_records locks conversation_threads -> DREAM_TOPIC_WRITE_LOCK_KEY -> ARTIFACT_REPOSITORY_WRITE_LOCK_KEY."""

    settings = resolve_storage_settings(
        {"backend": "sqlite", "sqlite": {"path": str(tmp_path / "lock_order.db")}}
    )
    art_dir = tmp_path / "art"
    art_dir.mkdir(parents=True, exist_ok=True)
    create_dream_topic_repository(settings)
    cleanup_repo = HistoryCleanupRepository(settings)
    art_repo = create_artifact_repository(settings)

    _seed_conversation_with_turns(
        settings, art_dir, person=ALICE, conversation_id="conv_lo", turns=[("hello", "world")], base_offset_hours=-48.0
    )
    epoch_id = _seed_active_epoch_snapshot(settings, art_dir, conversation_id="conv_lo", person=ALICE)
    art_file = art_dir / "lo.txt"
    art_file.write_text("data", encoding="utf-8")
    art_repo.register_artifact(
        team_id=TEAM,
        owner_canonical_user_id=ALICE,
        owner_agent_id="lead_1",
        storage_path=str(art_file),
        source_task_id="conv_lo_t1",
        source_conversation_id="conv_lo",
        artifact_kind="tool_result",
        retention_class=RETENTION_TASK,
        initial_refs=[(REF_KIND_CONTEXT_EPOCH, epoch_id)],
    )
    sel, _ = select_conversation_turns(
        cleanup_repo.person_turns(ALICE, ["conv_lo"]),
        limit_at=_iso(1),
        selected_at=_iso(1),
        excluded=("other",),
    )
    plan = HistoryCleanupPlanV1(
        order_id=f"ord_lo_{uuid4().hex[:8]}",
        team_id=TEAM,
        person_id=ALICE,
        actor_agent_id="lead_1",
        actor_agent_type="TeamArchitect",
        source_task_id="src_lo",
        authority_mode="agreement",
        what="conversations",
        created_at=_iso(0),
        expires_at=_iso(24),
        selected_at=_iso(1),
        conversations=tuple(sel),
    )
    cleanup_repo.save_plan(plan, at=NOW)
    cleanup_repo.start_deleting(plan.order_id, approval={"mode": "agreement"}, artifact_paths=[], at=NOW)

    events: list[str] = []
    import storage.artifact_repository as art_mod
    import storage.history_cleanup_repository as hc_mod

    orig_lock_threads = hc_mod.lock_conversation_threads_for_snapshot_clear_in_tx
    orig_dream_lock = hc_mod.acquire_dream_topic_write_lock_in_tx
    orig_art_lock = art_mod.acquire_artifact_write_lock_in_tx

    def spy_threads(*args: Any, **kwargs: Any) -> None:
        events.append("conversation_threads")
        return orig_lock_threads(*args, **kwargs)

    def spy_dream(*args: Any, **kwargs: Any) -> None:
        events.append("dream_lock")
        return orig_dream_lock(*args, **kwargs)

    def spy_art(*args: Any, **kwargs: Any) -> None:
        events.append("artifact_lock")
        return orig_art_lock(*args, **kwargs)

    monkeypatch.setattr(hc_mod, "lock_conversation_threads_for_snapshot_clear_in_tx", spy_threads)
    monkeypatch.setattr(hc_mod, "acquire_dream_topic_write_lock_in_tx", spy_dream)
    monkeypatch.setattr(art_mod, "acquire_artifact_write_lock_in_tx", spy_art)

    cleanup_repo.delete_manager_records(plan, task_ids=[], turn_task_ids=["conv_lo_t1"])
    assert events.index("conversation_threads") < events.index("dream_lock") < events.index("artifact_lock")
