"""Tests for storage/dream_topic_repository.py on SQLite 3 and real PostgreSQL 17."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import itertools
import os
from pathlib import Path
from typing import Any, Iterator, Sequence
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


def _owner_ver(repo: DreamTopicRepository, owner: str) -> tuple[str, int]:
    ver = repo.get_index_version(team_id=TEAM, owner_scope_key=owner)
    return ver.token if ver is not None else ("", 0)


def _seed_topic_for_test(
    settings: StorageSettings,
    artifacts_dir: Path,
    repo: DreamTopicRepository,
    *,
    owner: str,
    title: str,
    tags: Sequence[str] = (),
    card_embedding: Any = ...,
    card_embedding_scale: Any = ...,
    card_embedding_dim: Any = ...,
) -> Any:
    """Test helper creating a topic strictly through the source-turn-verified episode commit path."""

    cid = f"conv_seed_{uuid4().hex[:10]}"
    _seed_conversation_with_turns(
        settings, artifacts_dir, person=owner, conversation_id=cid, turns=[(title, "ok")], base_offset_hours=-72.0
    )
    kwargs: dict[str, Any] = {}
    if card_embedding is not ...:
        kwargs["card_embedding"] = card_embedding
        kwargs["card_embedding_scale"] = card_embedding_scale
        kwargs["card_embedding_dim"] = card_embedding_dim
        kwargs["expected_index_version"] = _owner_ver(repo, owner)
    res = repo.commit_episode_with_turn_guards(
        team_id=TEAM,
        owner_scope_key=owner,
        conversation_id=cid,
        turn_indices=[1],
        topic_id=None,
        create_title=title,
        episode_title=title,
        episode_summary=f"Seed episode for {title}.",
        tags=tags,
        **kwargs,
    )
    assert res.committed and res.topic_id
    topic = repo.get_topic(team_id=TEAM, owner_scope_key=owner, topic_id=res.topic_id)
    assert topic is not None
    return topic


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
    assert not hasattr(repo, "create_topic")
    conv_repo = create_conversation_repository(storage_settings, artifacts_dir=art_dir)
    assert not hasattr(conv_repo, "mark_turns_dream_consolidated")

    # Non-personal scope and empty owner fail closed.
    with pytest.raises(DreamScopeError):
        repo.commit_episode_with_turn_guards(
            team_id=TEAM,
            owner_scope_key=ALICE,
            conversation_id="conv_scope",
            turn_indices=[1],
            topic_id=None,
            create_title="Team Shared",
            scope_kind="team",
        )
    with pytest.raises(DreamScopeError):
        repo.commit_episode_with_turn_guards(
            team_id=TEAM,
            owner_scope_key="",
            conversation_id="conv_scope",
            turn_indices=[1],
            topic_id=None,
            create_title="Missing Owner",
        )

    # Nullable optional int8 embedding bytes round-trip cleanly on SQLite BLOB & Postgres BYTEA.
    raw_emb = bytes([12, 240, 7, 128])
    t1 = _seed_topic_for_test(
        storage_settings,
        art_dir,
        repo,
        owner=ALICE,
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

    t2 = _seed_topic_for_test(
        storage_settings,
        art_dir,
        repo,
        owner=ALICE,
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
    assert len(before_decs) == 2
    assert_row = next(d for d in before_decs if d.statement_kind == "assert")
    retract_row = next(d for d in before_decs if d.statement_kind == "retract")
    assert assert_row.status == "retracted"
    assert assert_row.external_content_tainted is False
    assert retract_row.status == "retracted"
    assert retract_row.retraction_reason == "zebramark vendor leak"
    assert retract_row.external_content_tainted is True
    assert retract_row.source_conversation_id == "conv_ret_b"
    tainted_topic = repo.get_topic(team_id=TEAM, owner_scope_key=ALICE, topic_id=r_a.topic_id)
    assert tainted_topic is not None and tainted_topic.external_content_tainted is True

    # Clean conversation B -> retraction row & taint erased, original assertion reactivated cleanly, topic untainted!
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
    assert after_decs[0].statement_kind == "assert"
    assert after_decs[0].status == "active"
    assert after_decs[0].retraction_reason is None
    assert after_decs[0].valid_until_utc is None
    assert after_decs[0].external_content_tainted is False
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
    decs_after_ret = {
        d.decision_text: d
        for d in repo.list_decisions(
            team_id=TEAM, owner_scope_key=ALICE, topic_id=r_new.topic_id, statement_kinds=("assert",)
        )
    }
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

    # update_topic requires and checks expected_index_version for EVERY text, metadata, and embedding field.
    for field_kwargs in (
        {"title": "stale_secret_c1_title"},
        {"slug": "stale-secret-slug"},
        {"summary_text": "no ver"},
        {"open_loops": ("stale_secret_c1_loop",)},
        {"tags": ("stale_secret_c1_tag",)},
        {"linked_records": {"conversation_ids": ["c_1"]}},
        {"taint_sources": ("web_fetch",)},
        {"card_embedding": b"\x01\x02"},
    ):
        with pytest.raises(ValueError):
            repo.update_topic(team_id=TEAM, owner_scope_key=ALICE, topic_id=r1.topic_id, **field_kwargs)
        with pytest.raises(DreamTopicStateChangedError):
            repo.update_topic(
                team_id=TEAM,
                owner_scope_key=ALICE,
                topic_id=r1.topic_id,
                expected_index_version=observed_token,
                **field_kwargs,
            )
    assert _scan_all_dream_tables_for_marker(repo, "stale_secret_c1") == []

    # Cleaning an UNCONSOLIDATED conversation still bumps dream_index_version so stale update_topic fails closed!
    _seed_conversation_with_turns(
        storage_settings,
        art_dir,
        person=ALICE,
        conversation_id="c_uncons",
        turns=[("unconsolidated_secret_text", "ok")],
        base_offset_hours=-80.0,
    )
    ver_before_uncons_clean = _owner_ver(repo, ALICE)
    _run_cleanup_for_conversations(
        storage_settings,
        person=ALICE,
        conversation_ids=["c_uncons"],
        limit_at=_iso(1),
        selected_at=_iso(1),
        turn_task_ids=["c_uncons_t1"],
    )
    assert _owner_ver(repo, ALICE) != ver_before_uncons_clean
    with pytest.raises(DreamTopicStateChangedError):
        repo.update_topic(
            team_id=TEAM,
            owner_scope_key=ALICE,
            topic_id=r1.topic_id,
            title="unconsolidated_secret_text",
            expected_index_version=ver_before_uncons_clean,
        )
    assert _scan_all_dream_tables_for_marker(repo, "unconsolidated_secret_text") == []

    # 2. Refusing a topic_id that was deleted meanwhile (never recreates under deleted ID).
    temp_topic = _seed_topic_for_test(storage_settings, art_dir, repo, owner=ALICE, title="Temp Deleted")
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

    # 4. Source-turn guards: add_cues rejects empty source turn and cleaned/foreign source turns.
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

    # 5. Cross-person, missing-episode, and nonexistent topic/episode IDs refused in add_edge and upsert_tag_alias.
    bob_topic = _seed_topic_for_test(storage_settings, art_dir, repo, owner=BOB, title="Bob Private")
    with pytest.raises(KeyError):
        repo.add_edge(team_id=TEAM, owner_scope_key=ALICE, src_topic_id=bob_topic.topic_id, dst_topic_id=rk1.topic_id)
    with pytest.raises(KeyError):
        repo.add_edge(team_id=TEAM, owner_scope_key=ALICE, src_topic_id=rk1.topic_id, dst_topic_id="dtopic_nonexistent")
    with pytest.raises(ValueError):
        repo.upsert_tag_alias(
            team_id=TEAM, owner_scope_key=ALICE, alias_tag="noep", canonical_tag="kafka", topic_id=rk1.topic_id, episode_id=""
        )
    with pytest.raises(KeyError):
        repo.upsert_tag_alias(
            team_id=TEAM,
            owner_scope_key=ALICE,
            alias_tag="steal",
            canonical_tag="bob",
            topic_id=bob_topic.topic_id,
            episode_id=rk1.episode_id,
        )
    with pytest.raises(KeyError):
        repo.upsert_tag_alias(
            team_id=TEAM, owner_scope_key=ALICE, alias_tag="badep", canonical_tag="kafka", topic_id=rk1.topic_id, episode_id="dep_missing"
        )

    # Alias anchored to c_k1's episode is completely erased from dream_tag_aliases AND pretokenized_text upon cleanup.
    repo.upsert_tag_alias(
        team_id=TEAM,
        owner_scope_key=ALICE,
        alias_tag="obsidianaliasmarker",
        canonical_tag="kafka",
        topic_id=rk1.topic_id,
        episode_id=rk1.episode_id,
    )
    _run_cleanup_for_conversations(
        storage_settings,
        person=ALICE,
        conversation_ids=["c_k1"],
        limit_at=_iso(1),
        selected_at=_iso(1),
        turn_task_ids=["c_k1_t1"],
    )
    assert _scan_all_dream_tables_for_marker(repo, "obsidianaliasmarker") == []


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
    alice_t1 = _seed_topic_for_test(
        storage_settings,
        art_dir,
        repo,
        owner=ALICE,
        title="Alice Roadmap",
        tags=("roadmap",),
        card_embedding=b"\x0a\x14\x1e\x28",
        card_embedding_scale=0.25,
        card_embedding_dim=4,
    )
    alice_t2 = _seed_topic_for_test(
        storage_settings,
        art_dir,
        repo,
        owner=ALICE,
        title="Alice Infra",
        tags=("infra",),
    )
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
    bob_t1 = _seed_topic_for_test(
        storage_settings,
        art_dir,
        repo,
        owner=BOB,
        title="Bob Private Topic",
        tags=("bob",),
    )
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
    assert len(restored_decs) == 2
    restored_assert = next(d for d in restored_decs if d.statement_kind == "assert")
    restored_retract = next(d for d in restored_decs if d.statement_kind == "retract")
    assert restored_assert.status == "retracted"
    assert restored_retract.source_conversation_id == "conv_a1"
    assert restored_retract.external_content_tainted is True
    assert restored_retract.retraction_reason == "Delayed to Nov"
    assert _count_rows_for_owner(repo, ALICE)["dream_topic_held_rows"] == 0
    restored_ver = repo.get_index_version(team_id=TEAM, owner_scope_key=ALICE)
    assert restored_ver is not None and restored_ver.generation_id != old_alice_ver.generation_id

    dep_repo.hold_person_records(TEAM, ALICE, at=NOW + timedelta(days=1))
    dep_repo.delete_held_rows(TEAM, ALICE)
    post_purge = _count_rows_for_owner(repo, ALICE)
    assert all(count == 0 for count in post_purge.values()), f"Residual rows after purge: {post_purge}"
    assert repo.get_topic(team_id=TEAM, owner_scope_key=BOB, topic_id=bob_t1.topic_id) is not None

    _seed_topic_for_test(storage_settings, art_dir, repo, owner=ALICE, title="Alice Fresh Start")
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


def _normalized_decision_timeline(
    repo: DreamTopicRepository,
    *,
    owner: str,
    topic_id: str,
) -> list[tuple[str, str, str, str, Any, Any]]:
    """Return an ID-independent canonical projection of a topic's decision timeline."""

    decs = repo.list_decisions(team_id=TEAM, owner_scope_key=owner, topic_id=topic_id)
    by_id = {d.decision_id: d for d in decs}
    return [
        (
            d.statement_kind,
            d.decision_text,
            d.status,
            d.valid_from_utc,
            d.valid_until_utc,
            by_id[d.superseded_by_decision_id].decision_text if d.superseded_by_decision_id else None,
        )
        for d in decs
    ]


def test_decision_timeline_permutation_invariance_and_cleanup_equivalence(
    storage_settings: StorageSettings,
    tmp_path: Path,
) -> None:
    """Verify arrival-order invariance across all 6 scenarios, all 24 permutations, and per-turn cleanup."""

    art_dir = tmp_path / "art_perm"
    repo = create_dream_topic_repository(storage_settings)

    def _run_sequence(
        label: str,
        events: list[tuple[Any, ...]],
        *,
        clean_conv_tags: Sequence[str] = (),
    ) -> list[tuple[str, str, str, str, Any, Any]]:
        """Commit (tag, action, text, valid_from_utc[, target_decision_text]) events in order and optionally clean."""

        owner = f"{ALICE}_{label}"
        topic = _seed_topic_for_test(storage_settings, art_dir, repo, owner=owner, title=f"DB Choice {label}")
        conv_map: dict[str, str] = {}
        for ev in events:
            tag, action, text, vf = ev[0], ev[1], ev[2], ev[3]
            target_text = ev[4] if len(ev) > 4 else None
            cid = f"conv_{label}_{tag}"
            conv_map[tag] = cid
            _seed_conversation_with_turns(
                storage_settings, art_dir, person=owner, conversation_id=cid, turns=[(text, "ok")], base_offset_hours=-48.0
            )
            res = repo.commit_episode_with_turn_guards(
                team_id=TEAM,
                owner_scope_key=owner,
                conversation_id=cid,
                turn_indices=[1],
                topic_id=topic.topic_id,
                episode_title=f"DB Choice {label}",
                episode_summary=f"Turn {tag}: {text}",
                decisions=[
                    DreamDecisionMutation(
                        decision_key="db",
                        decision_text=text,
                        action=action,
                        retraction_reason=text if action == "retract" else None,
                        target_decision_text=target_text,
                        source_conversation_id=cid,
                        source_turn_index=1,
                        valid_from_utc=vf,
                    )
                ],
            )
            assert res.committed is True
        if clean_conv_tags:
            cids = [conv_map[t] for t in clean_conv_tags]
            tids = [f"{cid}_t1" for cid in cids]
            _run_cleanup_for_conversations(
                storage_settings,
                person=owner,
                conversation_ids=cids,
                limit_at=_iso(1),
                selected_at=_iso(1),
                turn_task_ids=tids,
            )
        return _normalized_decision_timeline(repo, owner=owner, topic_id=topic.topic_id)

    d16 = "2026-12-16T10:00:00+00:00"
    d17 = "2026-12-17T10:00:00+00:00"
    d18 = "2026-12-18T10:00:00+00:00"
    d18b = "2026-12-18T18:00:00+00:00"
    d19 = "2026-12-19T10:00:00+00:00"

    # Scenario 1: Postgres (16), Postgres restate (19), late MySQL (18) -> Postgres active, identical to date order.
    s1_ooo = _run_sequence(
        "s1_ooo",
        [("p16", "active", "Use Postgres", d16), ("p19", "active", "Use Postgres", d19), ("m18", "supersede", "Use MySQL", d18)],
    )
    s1_ord = _run_sequence(
        "s1_ord",
        [("p16", "active", "Use Postgres", d16), ("m18", "supersede", "Use MySQL", d18), ("p19", "active", "Use Postgres", d19)],
    )
    assert s1_ooo == s1_ord
    assert [row[1] for row in s1_ooo if row[2] == "active"] == ["Use Postgres"]

    # Scenario 2: Postgres (16), Postgres restate (19), late retract (18) -> Postgres restated on 19 stays active.
    s2 = _run_sequence(
        "s2",
        [("p16", "active", "Use Postgres", d16), ("p19", "active", "Use Postgres", d19), ("r18", "retract", "Drop DB", d18)],
    )
    assert [row[1] for row in s2 if row[2] == "active"] == ["Use Postgres"]

    # Scenario 3: Retract (19) consolidated BEFORE Postgres (16) -> retraction kept, Postgres retracted, nothing active.
    s3 = _run_sequence(
        "s3",
        [("r19", "retract", "Drop DB", d19), ("p16", "active", "Use Postgres", d16)],
    )
    assert [row for row in s3 if row[2] == "active"] == []
    assert any(row[0] == "assert" and row[1] == "Use Postgres" and row[2] == "retracted" for row in s3)

    # Scenario 4: Postgres (16), retract (19), late MySQL (18) -> nothing active because retraction on 19 came after 18.
    s4 = _run_sequence(
        "s4",
        [("p16", "active", "Use Postgres", d16), ("r19", "retract", "Drop DB", d19), ("m18", "supersede", "Use MySQL", d18)],
    )
    assert [row for row in s4 if row[2] == "active"] == []

    # Scenario 5: Two retractions (18 and 19); cleaning 19 leaves 18 intact so Postgres stays retracted.
    s5 = _run_sequence(
        "s5",
        [("p16", "active", "Use Postgres", d16), ("r18", "retract", "Drop 18", d18), ("r19", "retract", "Drop 19", d19)],
        clean_conv_tags=("r19",),
    )
    assert [row for row in s5 if row[2] == "active"] == []
    assert any(row[0] == "assert" and row[1] == "Use Postgres" and row[2] == "retracted" and row[4] == d18 for row in s5)

    # Scenario 6: Postgres (16), MySQL (18), retract (19); cleaning ONLY MySQL (18) keeps retract (19) and Postgres stays retracted.
    s6 = _run_sequence(
        "s6",
        [("p16", "active", "Use Postgres", d16), ("m18", "supersede", "Use MySQL", d18), ("r19", "retract", "Drop DB", d19)],
        clean_conv_tags=("m18",),
    )
    assert [row for row in s6 if row[2] == "active"] == []
    assert any(row[0] == "assert" and row[1] == "Use Postgres" and row[2] == "retracted" and row[4] == d19 for row in s6)

    # Exhaustive permutation test: all 4! = 24 arrival orders of [assert, supersede, retract, restate] yield identical state.
    four_turns = [
        ("t1", "active", "Use Postgres", d16),
        ("t2", "supersede", "Use MySQL", d18),
        ("t3", "retract", "Drop DB", d18b),
        ("t4", "active", "Use Postgres", d19),
    ]
    baseline = _run_sequence("perm_base", four_turns)
    for perm_idx, perm in enumerate(itertools.permutations(four_turns)):
        actual = _run_sequence(f"perm_{perm_idx}", list(perm))
        assert actual == baseline, f"Order-dependent mismatch on permutation {perm_idx}: {perm}"

    # Per-turn cleanup equivalence: cleaning each turn from a full build equals a fresh build from the remaining 3 turns.
    for drop_idx, dropped in enumerate(four_turns):
        remaining = [ev for idx, ev in enumerate(four_turns) if idx != drop_idx]
        after_clean = _run_sequence(f"clean_drop_{drop_idx}", four_turns, clean_conv_tags=(dropped[0],))
        fresh_build = _run_sequence(f"fresh_drop_{drop_idx}", remaining)
        assert after_clean == fresh_build, f"Cleanup mismatch after dropping {dropped[0]}"

    # Targeted retraction after a switch: 'Use MySQL' (16) -> 'Use Postgres' (17) -> 'Drop MySQL' (18, target='Use MySQL').
    # 'Use Postgres' stays active across all 6 arrival orders; cleaning 'Use Postgres' lets 'Drop MySQL' close 'Use MySQL'.
    targeted_turns = [
        ("m16", "active", "Use MySQL", d16, None),
        ("p17", "supersede", "Use Postgres", d17, None),
        ("r18", "retract", "Drop MySQL", d18, "Use MySQL"),
    ]
    targeted_base = _run_sequence("tgt_base", targeted_turns)
    assert [row[1] for row in targeted_base if row[2] == "active"] == ["Use Postgres"]
    for perm_idx, perm in enumerate(itertools.permutations(targeted_turns)):
        actual = _run_sequence(f"tgt_perm_{perm_idx}", list(perm))
        assert actual == targeted_base, f"Targeted retraction mismatch on permutation {perm_idx}: {perm}"
    for drop_idx, dropped in enumerate(targeted_turns):
        remaining = [ev for idx, ev in enumerate(targeted_turns) if idx != drop_idx]
        after_clean = _run_sequence(f"tgt_clean_{drop_idx}", targeted_turns, clean_conv_tags=(dropped[0],))
        fresh_build = _run_sequence(f"tgt_fresh_{drop_idx}", remaining)
        assert after_clean == fresh_build, f"Targeted cleanup mismatch after dropping {dropped[0]}"
        if dropped[0] == "p17":
            assert [row for row in after_clean if row[2] == "active"] == []


def test_same_turn_decision_ordering_is_deterministic(
    storage_settings: StorageSettings,
    tmp_path: Path,
) -> None:
    """Two decisions on the same key within one turn must always resolve in statement order, never random ID order."""

    art_dir = tmp_path / "art_same_turn"
    repo = create_dream_topic_repository(storage_settings)
    fixed_ts = "2026-12-18T12:00:00+00:00"

    # Part A: Single commit batch repeated 30 times.
    for run in range(30):
        owner = f"{ALICE}_st_batch_{run}"
        cid = f"conv_stb_{run}"
        _seed_conversation_with_turns(
            storage_settings, art_dir, person=owner, conversation_id=cid, turns=[("Use first. Actually, use second.", "ok")]
        )
        res = repo.commit_episode_with_turn_guards(
            team_id=TEAM,
            owner_scope_key=owner,
            conversation_id=cid,
            turn_indices=[1],
            topic_id=None,
            create_title="Same Turn Batch",
            episode_summary="Changed mind within one turn.",
            decisions=[
                DreamDecisionMutation(
                    decision_key="choice",
                    decision_text="first",
                    action="active",
                    source_conversation_id=cid,
                    source_turn_index=1,
                    valid_from_utc=fixed_ts,
                ),
                DreamDecisionMutation(
                    decision_key="choice",
                    decision_text="second",
                    action="supersede",
                    source_conversation_id=cid,
                    source_turn_index=1,
                    valid_from_utc=fixed_ts,
                ),
            ],
            now_utc=fixed_ts,
        )
        assert res.committed and res.topic_id
        decs = repo.list_decisions(team_id=TEAM, owner_scope_key=owner, topic_id=res.topic_id)
        assert len(decs) == 2
        assert decs[0].decision_text == "first" and decs[0].status == "superseded"
        assert decs[0].superseded_by_decision_id == decs[1].decision_id
        assert decs[1].decision_text == "second" and decs[1].status == "active"
        assert decs[0].statement_order < decs[1].statement_order

    # Part B: Sequential record_decision calls on the same turn repeated 15 times.
    for run in range(15):
        owner = f"{ALICE}_st_seq_{run}"
        cid = f"conv_sts_{run}"
        _seed_conversation_with_turns(
            storage_settings, art_dir, person=owner, conversation_id=cid, turns=[("Use first. Actually, use second.", "ok")]
        )
        topic = _seed_topic_for_test(storage_settings, art_dir, repo, owner=owner, title="Same Turn Seq")
        repo.record_decision(
            team_id=TEAM,
            owner_scope_key=owner,
            topic_id=topic.topic_id,
            decision=DreamDecisionMutation(
                decision_key="choice",
                decision_text="first",
                action="active",
                source_conversation_id=cid,
                source_turn_index=1,
                valid_from_utc=fixed_ts,
            ),
            now_utc=fixed_ts,
        )
        repo.record_decision(
            team_id=TEAM,
            owner_scope_key=owner,
            topic_id=topic.topic_id,
            decision=DreamDecisionMutation(
                decision_key="choice",
                decision_text="second",
                action="supersede",
                source_conversation_id=cid,
                source_turn_index=1,
                valid_from_utc=fixed_ts,
            ),
            now_utc=fixed_ts,
        )
        decs = repo.list_decisions(team_id=TEAM, owner_scope_key=owner, topic_id=topic.topic_id)
        assert len(decs) == 2
        assert decs[0].decision_text == "first" and decs[0].status == "superseded"
        assert decs[1].decision_text == "second" and decs[1].status == "active"
        assert decs[0].statement_order < decs[1].statement_order


def test_delete_merged_topic_by_old_id_deletes_canonical_content(
    storage_settings: StorageSettings,
    tmp_path: Path,
) -> None:
    """Calling delete_topic on a merged source topic ID resolves the redirect and removes all canonical content."""

    art_dir = tmp_path / "art_del_merge"
    repo = create_dream_topic_repository(storage_settings)

    _seed_conversation_with_turns(
        storage_settings, art_dir, person=ALICE, conversation_id="conv_ma", turns=[("alpha_merge_marker", "ok")]
    )
    _seed_conversation_with_turns(
        storage_settings, art_dir, person=ALICE, conversation_id="conv_mb", turns=[("beta_merge_marker", "ok")]
    )
    ra = repo.commit_episode_with_turn_guards(
        team_id=TEAM,
        owner_scope_key=ALICE,
        conversation_id="conv_ma",
        turn_indices=[1],
        topic_id=None,
        create_title="Alpha Topic",
        episode_title="Alpha Topic",
        episode_summary="Contains alpha_merge_marker.",
        decisions=[
            DreamDecisionMutation(
                decision_key="alpha_dec",
                decision_text="Keep alpha_merge_marker",
                source_conversation_id="conv_ma",
                source_turn_index=1,
            )
        ],
        cues=[DreamCueInput(cue_word="alphacue", origin="dream", source_conversation_id="conv_ma", source_turn_index=1)],
        aliases=[("alphaalias", "alpha")],
    )
    rb = repo.commit_episode_with_turn_guards(
        team_id=TEAM,
        owner_scope_key=ALICE,
        conversation_id="conv_mb",
        turn_indices=[1],
        topic_id=None,
        create_title="Beta Topic",
        episode_title="Beta Topic",
        episode_summary="Contains beta_merge_marker.",
        decisions=[
            DreamDecisionMutation(
                decision_key="beta_dec",
                decision_text="Keep beta_merge_marker",
                source_conversation_id="conv_mb",
                source_turn_index=1,
            )
        ],
    )
    assert ra.committed and rb.committed and ra.topic_id and rb.topic_id

    repo.merge_topics(team_id=TEAM, owner_scope_key=ALICE, source_topic_id=ra.topic_id, target_topic_id=rb.topic_id)

    # Deleting via the merged source ID resolves to B and removes BOTH B, A's redirect stub, and all content.
    assert repo.delete_topic(team_id=TEAM, owner_scope_key=ALICE, topic_id=ra.topic_id) is True
    assert repo.get_topic(team_id=TEAM, owner_scope_key=ALICE, topic_id=ra.topic_id, resolve_redirect=False) is None
    assert repo.get_topic(team_id=TEAM, owner_scope_key=ALICE, topic_id=rb.topic_id, resolve_redirect=False) is None
    assert _scan_all_dream_tables_for_marker(repo, "alpha_merge_marker") == []
    assert _scan_all_dream_tables_for_marker(repo, "beta_merge_marker") == []
    assert _scan_all_dream_tables_for_marker(repo, "alphacue") == []
    assert _scan_all_dream_tables_for_marker(repo, "alphaalias") == []
    counts = _count_rows_for_owner(repo, ALICE)
    for tbl in ("dream_topic_threads", "dream_topic_episodes", "dream_topic_decisions", "dream_topic_cues", "dream_tag_aliases", "dream_topic_edges"):
        assert counts[tbl] == 0
    # Second delete returns False cleanly.
    assert repo.delete_topic(team_id=TEAM, owner_scope_key=ALICE, topic_id=ra.topic_id) is False


def test_missing_valid_from_uses_source_turn_created_at_not_consolidation_order(
    storage_settings: StorageSettings,
    tmp_path: Path,
) -> None:
    """Omitting valid_from_utc derives the decision timestamp from the verified source turn's created_at."""

    art_dir = tmp_path / "art_auto_vf"
    repo = create_dream_topic_repository(storage_settings)
    conv_repo = create_conversation_repository(storage_settings, artifacts_dir=art_dir)

    _seed_conversation_with_turns(
        storage_settings,
        art_dir,
        person=ALICE,
        conversation_id="conv_recent",
        turns=[("Use Postgres", "ok")],
        base_offset_hours=-3.0,
    )
    _seed_conversation_with_turns(
        storage_settings,
        art_dir,
        person=ALICE,
        conversation_id="conv_two_weeks_ago",
        turns=[("Use MySQL", "ok")],
        base_offset_hours=-336.0,
    )
    recent_turn = conv_repo.get_conversation_turns(conversation_id="conv_recent")[0]
    older_turn = conv_repo.get_conversation_turns(conversation_id="conv_two_weeks_ago")[0]

    # Consolidate NEWEST conversation first with valid_from_utc=None.
    r_new = repo.commit_episode_with_turn_guards(
        team_id=TEAM,
        owner_scope_key=ALICE,
        conversation_id="conv_recent",
        turn_indices=[1],
        topic_id=None,
        create_title="Database Engine",
        episode_title="Database Engine",
        episode_summary="Recent Postgres choice.",
        decisions=[
            DreamDecisionMutation(
                decision_key="db",
                decision_text="Use Postgres",
                action="active",
                source_conversation_id="conv_recent",
                source_turn_index=1,
            )
        ],
    )
    assert r_new.committed and r_new.topic_id

    # Consolidate OLDER conversation second with valid_from_utc=None -> Postgres MUST stay active!
    r_old = repo.commit_episode_with_turn_guards(
        team_id=TEAM,
        owner_scope_key=ALICE,
        conversation_id="conv_two_weeks_ago",
        turn_indices=[1],
        topic_id=r_new.topic_id,
        episode_title="Database Engine",
        episode_summary="Earlier MySQL choice.",
        decisions=[
            DreamDecisionMutation(
                decision_key="db",
                decision_text="Use MySQL",
                action="supersede",
                source_conversation_id="conv_two_weeks_ago",
                source_turn_index=1,
            )
        ],
    )
    assert r_old.committed

    decs = {
        d.decision_text: d
        for d in repo.list_decisions(team_id=TEAM, owner_scope_key=ALICE, topic_id=r_new.topic_id)
    }
    assert decs["Use Postgres"].status == "active"
    assert decs["Use Postgres"].valid_from_utc == recent_turn["created_at"]
    assert decs["Use MySQL"].status == "superseded"
    assert decs["Use MySQL"].superseded_by_decision_id == decs["Use Postgres"].decision_id
    assert decs["Use MySQL"].valid_from_utc == older_turn["created_at"]
    assert decs["Use MySQL"].valid_until_utc == recent_turn["created_at"]


def test_closed_decision_badges_skip_restatements_and_merge_tainted_retraction(
    storage_settings: StorageSettings,
    tmp_path: Path,
) -> None:
    """Restatements produce zero closed badges and never consume limit; tainted retractions yield one tainted badge."""

    art_dir = tmp_path / "art_badges"
    repo = create_dream_topic_repository(storage_settings)

    topic = _seed_topic_for_test(storage_settings, art_dir, repo, owner=ALICE, title="Core Infra")

    # State 'Use Postgres' on 4 separate days -> 1 active + 3 superseded restatements -> 0 closed badges!
    for day in range(1, 5):
        cid = f"conv_restate_{day}"
        _seed_conversation_with_turns(
            storage_settings,
            art_dir,
            person=ALICE,
            conversation_id=cid,
            turns=[("Use Postgres", "ok")],
            base_offset_hours=-120.0 + day * 24.0,
        )
        res = repo.commit_episode_with_turn_guards(
            team_id=TEAM,
            owner_scope_key=ALICE,
            conversation_id=cid,
            turn_indices=[1],
            topic_id=topic.topic_id,
            episode_summary=f"Confirmed Postgres day {day}.",
            decisions=[
                DreamDecisionMutation(
                    decision_key="db",
                    decision_text="Use Postgres",
                    action="active",
                    source_conversation_id=cid,
                    source_turn_index=1,
                    valid_from_utc=f"2026-12-1{day}T10:00:00+00:00",
                )
            ],
        )
        assert res.committed

    assert (
        repo.list_retracted_or_superseded_decisions(
            team_id=TEAM, owner_scope_key=ALICE, topic_ids=[topic.topic_id]
        )
        == []
    )

    # Now assert untainted 'Use Redis' and retract it via a tainted retraction -> strictly 1 badge, marked tainted!
    _seed_conversation_with_turns(
        storage_settings, art_dir, person=ALICE, conversation_id="conv_redis_a", turns=[("Use Redis", "ok")], base_offset_hours=-72.0
    )
    _seed_conversation_with_turns(
        storage_settings, art_dir, person=ALICE, conversation_id="conv_redis_b", turns=[("Drop Redis", "ok")], base_offset_hours=-24.0
    )
    r_assert = repo.commit_episode_with_turn_guards(
        team_id=TEAM,
        owner_scope_key=ALICE,
        conversation_id="conv_redis_a",
        turn_indices=[1],
        topic_id=topic.topic_id,
        episode_summary="Picked Redis.",
        decisions=[
            DreamDecisionMutation(
                decision_key="cache",
                decision_text="Use Redis",
                action="active",
                source_conversation_id="conv_redis_a",
                source_turn_index=1,
                valid_from_utc="2026-12-10T10:00:00+00:00",
            )
        ],
    )
    r_ret = repo.commit_episode_with_turn_guards(
        team_id=TEAM,
        owner_scope_key=ALICE,
        conversation_id="conv_redis_b",
        turn_indices=[1],
        topic_id=topic.topic_id,
        episode_summary="Retracted Redis after vendor report.",
        external_content_tainted=True,
        taint_sources=("web_fetch",),
        decisions=[
            DreamDecisionMutation(
                decision_key="cache",
                decision_text="Drop Redis",
                action="retract",
                retraction_reason="Vendor security advisory",
                source_conversation_id="conv_redis_b",
                source_turn_index=1,
                external_content_tainted=True,
                taint_sources=("web_fetch",),
                valid_from_utc="2026-12-11T10:00:00+00:00",
            )
        ],
    )
    assert r_assert.committed and r_ret.committed
    retract_row_id = r_ret.decision_ids[0]

    # Even with limit=1, the 3 earlier restatements do NOT push out the real retraction!
    badges = repo.list_retracted_or_superseded_decisions(
        team_id=TEAM, owner_scope_key=ALICE, topic_ids=[topic.topic_id], limit=1
    )
    assert len(badges) == 1
    badge = badges[0]
    assert badge.statement_kind == "assert"
    assert badge.decision_text == "Use Redis"
    assert badge.status == "retracted"
    assert badge.retracted_by_decision_id == retract_row_id
    assert badge.retraction_reason == "Vendor security advisory"
    assert badge.external_content_tainted is True
    assert "web_fetch" in badge.taint_sources


def test_non_latin_topics_decisions_and_cues_do_not_collide(
    storage_settings: StorageSettings,
    tmp_path: Path,
) -> None:
    """Topics and decision keys in Cyrillic, CJK, or symbols must get distinct slugs/keys and tokenize cleanly."""

    art_dir = tmp_path / "art_unicode"
    repo = create_dream_topic_repository(storage_settings)

    # 1. Two unrelated Russian topics must stay separate and retain distinct Russian decision keys.
    _seed_conversation_with_turns(
        storage_settings, art_dir, person=ALICE, conversation_id="conv_ru_db", turns=[("Миграция базы данных", "ok")]
    )
    _seed_conversation_with_turns(
        storage_settings, art_dir, person=ALICE, conversation_id="conv_ru_hol", turns=[("Планы на отпуск", "ok")]
    )
    ru_db = repo.commit_episode_with_turn_guards(
        team_id=TEAM,
        owner_scope_key=ALICE,
        conversation_id="conv_ru_db",
        turn_indices=[1],
        topic_id=None,
        create_title="Миграция базы данных",
        episode_title="Миграция базы данных",
        episode_summary="Переводим хранилище на Postgres во Франкфурте.",
        decisions=[
            DreamDecisionMutation(
                decision_key="база данных",
                decision_text="Использовать Postgres",
                source_conversation_id="conv_ru_db",
                source_turn_index=1,
            ),
            DreamDecisionMutation(
                decision_key="регион",
                decision_text="Франкфурт",
                source_conversation_id="conv_ru_db",
                source_turn_index=1,
            ),
        ],
    )
    ru_hol = repo.commit_episode_with_turn_guards(
        team_id=TEAM,
        owner_scope_key=ALICE,
        conversation_id="conv_ru_hol",
        turn_indices=[1],
        topic_id=None,
        create_title="Планы на отпуск",
        episode_title="Планы на отпуск",
        episode_summary="Поездка в горы летом.",
    )
    assert ru_db.committed and ru_hol.committed
    assert ru_db.topic_id != ru_hol.topic_id
    t_ru_db = repo.get_topic(team_id=TEAM, owner_scope_key=ALICE, topic_id=ru_db.topic_id)
    t_ru_hol = repo.get_topic(team_id=TEAM, owner_scope_key=ALICE, topic_id=ru_hol.topic_id)
    assert t_ru_db is not None and t_ru_hol is not None
    assert t_ru_db.slug != t_ru_hol.slug
    assert "миграция" in t_ru_db.pretokenized_text
    assert "отпуск" in t_ru_hol.pretokenized_text

    ru_decs = repo.list_decisions(team_id=TEAM, owner_scope_key=ALICE, topic_id=ru_db.topic_id)
    assert len(ru_decs) == 2
    assert all(d.status == "active" for d in ru_decs)
    assert {d.decision_text for d in ru_decs} == {"Использовать Postgres", "Франкфурт"}

    # 2. Two unrelated Chinese topics produce distinct slugs and non-empty bigram pretokenized_text.
    _seed_conversation_with_turns(
        storage_settings, art_dir, person=ALICE, conversation_id="conv_zh_1", turns=[("数据库迁移", "ok")]
    )
    _seed_conversation_with_turns(
        storage_settings, art_dir, person=ALICE, conversation_id="conv_zh_2", turns=[("假期计划", "ok")]
    )
    zh_1 = repo.commit_episode_with_turn_guards(
        team_id=TEAM,
        owner_scope_key=ALICE,
        conversation_id="conv_zh_1",
        turn_indices=[1],
        topic_id=None,
        create_title="数据库迁移",
        episode_summary="使用Postgres进行数据库迁移",
    )
    zh_2 = repo.commit_episode_with_turn_guards(
        team_id=TEAM,
        owner_scope_key=ALICE,
        conversation_id="conv_zh_2",
        turn_indices=[1],
        topic_id=None,
        create_title="假期计划",
        episode_summary="夏季海滩假期计划",
    )
    assert zh_1.committed and zh_2.committed and zh_1.topic_id != zh_2.topic_id
    t_zh_1 = repo.get_topic(team_id=TEAM, owner_scope_key=ALICE, topic_id=zh_1.topic_id)
    assert t_zh_1 is not None and "数据" in t_zh_1.pretokenized_text and "迁移" in t_zh_1.pretokenized_text

    # 3. Symbol-only titles hash deterministically, never collide with other symbols, and reuse on repeat!
    _seed_conversation_with_turns(
        storage_settings, art_dir, person=ALICE, conversation_id="conv_sym_1", turns=[("🔥🚀", "ok")]
    )
    _seed_conversation_with_turns(
        storage_settings, art_dir, person=ALICE, conversation_id="conv_sym_1b", turns=[("🔥🚀 again", "ok")]
    )
    _seed_conversation_with_turns(
        storage_settings, art_dir, person=ALICE, conversation_id="conv_sym_2", turns=[("⚡", "ok")]
    )
    sym_1 = repo.commit_episode_with_turn_guards(
        team_id=TEAM, owner_scope_key=ALICE, conversation_id="conv_sym_1", turn_indices=[1], topic_id=None, create_title="🔥🚀"
    )
    sym_1_again = repo.commit_episode_with_turn_guards(
        team_id=TEAM, owner_scope_key=ALICE, conversation_id="conv_sym_1b", turn_indices=[1], topic_id=None, create_title="🔥🚀"
    )
    sym_2 = repo.commit_episode_with_turn_guards(
        team_id=TEAM, owner_scope_key=ALICE, conversation_id="conv_sym_2", turn_indices=[1], topic_id=None, create_title="⚡"
    )
    assert sym_1.committed and sym_1_again.committed and sym_2.committed
    assert sym_1_again.topic_id == sym_1.topic_id
    assert sym_1.topic_id != sym_2.topic_id

    # 3b. Emoji WITH variation selector U+FE0F (red heart vs gear) must NOT collide as titles or decision keys,
    # and 'Deploy' with and without the gear emoji must reuse ONE topic!
    heart = "\u2764\ufe0f"
    gear = "\u2699\ufe0f"
    _seed_conversation_with_turns(storage_settings, art_dir, person=ALICE, conversation_id="conv_em_h", turns=[(heart, "ok")])
    _seed_conversation_with_turns(storage_settings, art_dir, person=ALICE, conversation_id="conv_em_g", turns=[(gear, "ok")])
    em_h = repo.commit_episode_with_turn_guards(
        team_id=TEAM,
        owner_scope_key=ALICE,
        conversation_id="conv_em_h",
        turn_indices=[1],
        topic_id=None,
        create_title=heart,
        episode_summary="Gift ideas.",
        decisions=[
            DreamDecisionMutation(decision_key=heart, decision_text="Book the dinner", source_conversation_id="conv_em_h", source_turn_index=1),
            DreamDecisionMutation(decision_key=gear, decision_text="Use Postgres", source_conversation_id="conv_em_h", source_turn_index=1),
        ],
    )
    em_g = repo.commit_episode_with_turn_guards(
        team_id=TEAM,
        owner_scope_key=ALICE,
        conversation_id="conv_em_g",
        turn_indices=[1],
        topic_id=None,
        create_title=gear,
        episode_summary="Engine settings.",
    )
    assert em_h.committed and em_g.committed and em_h.topic_id != em_g.topic_id
    em_decs = repo.list_decisions(team_id=TEAM, owner_scope_key=ALICE, topic_id=em_h.topic_id)
    assert len(em_decs) == 2 and all(d.status == "active" for d in em_decs)

    _seed_conversation_with_turns(storage_settings, art_dir, person=ALICE, conversation_id="conv_dep_1", turns=[("Deploy", "ok")])
    _seed_conversation_with_turns(storage_settings, art_dir, person=ALICE, conversation_id="conv_dep_2", turns=[(f"Deploy {gear}", "ok")])
    dep_1 = repo.commit_episode_with_turn_guards(
        team_id=TEAM, owner_scope_key=ALICE, conversation_id="conv_dep_1", turn_indices=[1], topic_id=None, create_title="Deploy"
    )
    dep_2 = repo.commit_episode_with_turn_guards(
        team_id=TEAM, owner_scope_key=ALICE, conversation_id="conv_dep_2", turn_indices=[1], topic_id=None, create_title=f"Deploy {gear}"
    )
    assert dep_1.committed and dep_2.committed and dep_1.topic_id == dep_2.topic_id

    # 4. Combining-mark scripts (Hindi PIN vs PAN, Hindi database, Thai year vs crab) stay distinct!
    _seed_conversation_with_turns(
        storage_settings, art_dir, person=ALICE, conversation_id="conv_hi_pin", turns=[("पिन", "ok")]
    )
    _seed_conversation_with_turns(
        storage_settings, art_dir, person=ALICE, conversation_id="conv_hi_pan", turns=[("पैन", "ok")]
    )
    hi_pin = repo.commit_episode_with_turn_guards(
        team_id=TEAM,
        owner_scope_key=ALICE,
        conversation_id="conv_hi_pin",
        turn_indices=[1],
        topic_id=None,
        create_title="पिन",
        episode_summary="डेबिट कार्ड पिन रीसेट",
        decisions=[
            DreamDecisionMutation(
                decision_key="पिन",
                decision_text="डेबिट कार्ड पिन बदला",
                source_conversation_id="conv_hi_pin",
                source_turn_index=1,
            ),
            DreamDecisionMutation(
                decision_key="पैन",
                decision_text="पैन टैक्स आवेदन भेजा",
                source_conversation_id="conv_hi_pin",
                source_turn_index=1,
            ),
        ],
    )
    hi_pan = repo.commit_episode_with_turn_guards(
        team_id=TEAM,
        owner_scope_key=ALICE,
        conversation_id="conv_hi_pan",
        turn_indices=[1],
        topic_id=None,
        create_title="पैन",
        episode_summary="टैक्स कार्ड पैन आवेदन",
    )
    assert hi_pin.committed and hi_pan.committed
    assert hi_pin.topic_id != hi_pan.topic_id
    hi_decs = repo.list_decisions(team_id=TEAM, owner_scope_key=ALICE, topic_id=hi_pin.topic_id)
    assert len(hi_decs) == 2 and all(d.status == "active" for d in hi_decs)
    assert {d.decision_key for d in hi_decs} == {"पिन", "पैन"}

    _seed_conversation_with_turns(
        storage_settings, art_dir, person=ALICE, conversation_id="conv_th_year", turns=[("ปี", "ok")]
    )
    _seed_conversation_with_turns(
        storage_settings, art_dir, person=ALICE, conversation_id="conv_th_crab", turns=[("ปู", "ok")]
    )
    th_year = repo.commit_episode_with_turn_guards(
        team_id=TEAM, owner_scope_key=ALICE, conversation_id="conv_th_year", turn_indices=[1], topic_id=None, create_title="ปี"
    )
    th_crab = repo.commit_episode_with_turn_guards(
        team_id=TEAM, owner_scope_key=ALICE, conversation_id="conv_th_crab", turn_indices=[1], topic_id=None, create_title="ปู"
    )
    assert th_year.committed and th_crab.committed and th_year.topic_id != th_crab.topic_id
    t_th_year = repo.get_topic(team_id=TEAM, owner_scope_key=ALICE, topic_id=th_year.topic_id)
    t_th_crab = repo.get_topic(team_id=TEAM, owner_scope_key=ALICE, topic_id=th_crab.topic_id)
    assert t_th_year is not None and t_th_crab is not None
    assert t_th_year.slug != t_th_crab.slug
    assert t_th_year.pretokenized_text != t_th_crab.pretokenized_text


def test_returned_decision_not_reported_as_closed_and_unmatched_retraction_is_logged(
    storage_settings: StorageSettings,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify returning to a prior decision omits it from closed badges, and unmatched retractions log clearly."""

    art_dir = tmp_path / "art_ret_active"
    repo = create_dream_topic_repository(storage_settings)
    conv_repo = create_conversation_repository(storage_settings, artifacts_dir=art_dir)

    # Sequence 1: Postgres -> MySQL -> Postgres: active is Postgres, closed badges must ONLY include MySQL.
    topic1 = _seed_topic_for_test(storage_settings, art_dir, repo, owner=ALICE, title="DB Return Switch")
    for tag, action, text, vf in (
        ("a", "active", "Use Postgres", "2026-12-10T10:00:00+00:00"),
        ("b", "supersede", "Use MySQL", "2026-12-11T10:00:00+00:00"),
        ("c", "supersede", "Use Postgres", "2026-12-12T10:00:00+00:00"),
    ):
        cid = f"conv_sw_{tag}"
        _seed_conversation_with_turns(storage_settings, art_dir, person=ALICE, conversation_id=cid, turns=[(text, "ok")])
        res = repo.commit_episode_with_turn_guards(
            team_id=TEAM,
            owner_scope_key=ALICE,
            conversation_id=cid,
            turn_indices=[1],
            topic_id=topic1.topic_id,
            episode_summary=text,
            decisions=[
                DreamDecisionMutation(
                    decision_key="db",
                    decision_text=text,
                    action=action,
                    source_conversation_id=cid,
                    source_turn_index=1,
                    valid_from_utc=vf,
                )
            ],
        )
        assert res.committed
    badges1 = repo.list_retracted_or_superseded_decisions(
        team_id=TEAM, owner_scope_key=ALICE, topic_ids=[topic1.topic_id]
    )
    assert [b.decision_text for b in badges1] == ["Use MySQL"]

    # Sequence 2: Postgres -> retract -> Postgres: active is Postgres, closed badges must be EMPTY!
    topic2 = _seed_topic_for_test(storage_settings, art_dir, repo, owner=ALICE, title="DB Return Retract")
    for tag, action, text, vf in (
        ("a", "active", "Use Postgres", "2026-12-10T10:00:00+00:00"),
        ("b", "retract", "Drop Postgres", "2026-12-11T10:00:00+00:00"),
        ("c", "active", "Use Postgres", "2026-12-12T10:00:00+00:00"),
    ):
        cid = f"conv_rr_{tag}"
        _seed_conversation_with_turns(storage_settings, art_dir, person=ALICE, conversation_id=cid, turns=[(text, "ok")])
        res = repo.commit_episode_with_turn_guards(
            team_id=TEAM,
            owner_scope_key=ALICE,
            conversation_id=cid,
            turn_indices=[1],
            topic_id=topic2.topic_id,
            episode_summary=text,
            decisions=[
                DreamDecisionMutation(
                    decision_key="db",
                    decision_text=text,
                    action=action,
                    source_conversation_id=cid,
                    source_turn_index=1,
                    valid_from_utc=vf,
                )
            ],
        )
        assert res.committed
    badges2 = repo.list_retracted_or_superseded_decisions(
        team_id=TEAM, owner_scope_key=ALICE, topic_ids=[topic2.topic_id]
    )
    assert badges2 == []

    # Sequence 3: Unmatched targeted retraction leaves active intact, reports unmatched_retraction_ids,
    # does not invalidate Layer-2, and emits a structured warning WITHOUT leaking private user text into logs.
    _seed_conversation_with_turns(storage_settings, art_dir, person=ALICE, conversation_id="conv_l2_u", turns=[("hi", "ok")])
    _seed_active_epoch_snapshot(storage_settings, art_dir, conversation_id="conv_l2_u", person=ALICE)
    _seed_conversation_with_turns(storage_settings, art_dir, person=ALICE, conversation_id="conv_unm", turns=[("Drop", "ok")])
    with caplog.at_level("WARNING"):
        r_unm = repo.commit_episode_with_turn_guards(
            team_id=TEAM,
            owner_scope_key=ALICE,
            conversation_id="conv_unm",
            turn_indices=[1],
            topic_id=topic2.topic_id,
            episode_summary="Unmatched target retraction.",
            decisions=[
                DreamDecisionMutation(
                    decision_key="private_life_choice",
                    decision_text="Drop plan",
                    action="retract",
                    target_decision_text="Leave my husband",
                    source_conversation_id="conv_unm",
                    source_turn_index=1,
                    valid_from_utc="2026-12-15T10:00:00+00:00",
                )
            ],
        )
    assert r_unm.committed is True
    assert r_unm.unmatched_retraction_ids == r_unm.decision_ids
    assert r_unm.layer2_invalidated is False
    unmatched_logs = [rec.getMessage() for rec in caplog.records if "dream_retraction_unmatched" in rec.getMessage()]
    assert len(unmatched_logs) == 1
    assert "has_target=True" in unmatched_logs[0]
    assert "Leave my husband" not in caplog.text
    assert "private_life_choice" not in caplog.text
    ep_l2 = conv_repo.get_latest_context_epoch("conv_l2_u")
    assert ep_l2 is not None and ep_l2["rebake_required"] is False
    active_after = [
        d for d in repo.list_decisions(team_id=TEAM, owner_scope_key=ALICE, topic_id=topic2.topic_id)
        if d.statement_kind == "assert" and d.status == "active"
    ]
    assert [d.decision_text for d in active_after] == ["Use Postgres"]


def test_long_conversation_over_100_episodes_continues_newest_topic_and_retracts_on_sqlite_and_postgres(
    storage_settings: StorageSettings,
    tmp_path: Path,
) -> None:
    """After >100 episodes in one conversation, list_episodes(order_by='newest') keeps follow-ups on the newest topic."""

    from custom_agents.conversation_store import ConversationStore
    from custom_agents.dream_consolidation_runtime import DreamConsolidationRuntime
    from custom_agents.dream_recall_ranker import DreamRecallRanker

    art_dir = tmp_path / "artifacts_101"
    art_dir.mkdir(parents=True, exist_ok=True)
    conv_repo = create_conversation_repository(storage_settings, artifacts_dir=art_dir)
    conv_store = ConversationStore(
        db_path=str(storage_settings.sqlite.path) if storage_settings.backend == "sqlite" else "",
        artifacts_dir=str(art_dir),
        storage_settings=storage_settings,
    )
    repo = create_dream_topic_repository(storage_settings)
    ranker = DreamRecallRanker(repo)
    runtime = DreamConsolidationRuntime(
        dream_repository=repo,
        ranker=ranker,
        conversation_store=conv_store,
    )

    cid = "conv_long_104"
    conv_repo.ensure_thread(
        conversation_id=cid,
        team_id=TEAM,
        owner_agent_id="lead_1",
        owner_agent_name="TeamArchitect",
        owner_named_agent_type="TeamArchitect",
        requester_name=ALICE,
        requester_id=ALICE,
        root_task_id=f"{cid}_t1",
        subject_preview="Long lived chat",
        owner_canonical_user_id=ALICE,
    )

    def _add_and_sweep(idx: int, text: str) -> None:
        tid = f"{cid}_t{idx}"
        conv_repo.append_turn(
            conversation_id=cid,
            task_id=tid,
            followup_to_task_id=None,
            owner_agent_id="lead_1",
            owner_named_agent_type="TeamArchitect",
            requester_name=ALICE,
            requester_id=ALICE,
            requester_type="user_req",
            correlation_id=f"corr_{tid}",
            problem_text=text,
            task_status="completed",
            owner_canonical_user_id=ALICE,
        )
        conv_repo.update_turn_completion(
            task_id=tid,
            task_status="completed",
            final_answer_text="Done.",
            turn_summary_text="Done.",
            external_content_tainted=False,
            origin_class="person",
        )
        res = runtime.consolidate_conversation(
            team_id=TEAM,
            owner_scope_key=ALICE,
            conversation_id=cid,
            now_utc=_iso(-200.0 + idx * 0.5),
        )
        assert res.episodes_committed == 1

    # Consolidate 101 episodes of Alpha Garden, then switch to Billing Engine and follow up!
    for i in range(1, 102):
        _add_and_sweep(i, f"topic: Alpha Garden\nWater bed number {i} in the greenhouse.")

    _add_and_sweep(102, "topic: Billing Engine\nWe decided to use Stripe for payments")
    _add_and_sweep(103, "Compare the fees for European cards")
    _add_and_sweep(104, "Let's drop Stripe")

    newest_eps = repo.list_episodes(
        team_id=TEAM,
        owner_scope_key=ALICE,
        conversation_id=cid,
        limit=100,
        order_by="newest",
    )
    assert len(newest_eps) == 100
    assert max(newest_eps[0].turn_indices) == 104

    topics_by_slug = {
        t.slug: t for t in repo.list_topics(team_id=TEAM, owner_scope_key=ALICE, include_tainted=True)
    }
    assert set(topics_by_slug.keys()) == {"alpha-garden", "billing-engine"}
    assert topics_by_slug["alpha-garden"].touch_count == 101
    assert topics_by_slug["billing-engine"].touch_count == 3

    billing_decs = repo.list_decisions(
        team_id=TEAM,
        owner_scope_key=ALICE,
        topic_id=topics_by_slug["billing-engine"].topic_id,
        statement_kinds=("assert",),
    )
    assert [d.decision_text for d in billing_decs if d.status == "active"] == []
    assert [d.decision_text for d in billing_decs if d.status == "retracted"] == ["Use Stripe for payments"]


def test_deleted_origin_conversation_leaves_zero_inherited_title_or_retraction_text_on_sqlite_and_postgres(
    storage_settings: StorageSettings,
    tmp_path: Path,
) -> None:
    """Deleting a topic's origin conversation removes its title and decision text from surviving episodes and retractions."""

    from custom_agents.conversation_store import ConversationStore
    from custom_agents.dream_consolidation_runtime import DreamConsolidationRuntime
    from custom_agents.dream_recall_ranker import DreamRecallRanker

    art_dir = tmp_path / "artifacts_del_origin"
    art_dir.mkdir(parents=True, exist_ok=True)
    conv_repo = create_conversation_repository(storage_settings, artifacts_dir=art_dir)
    conv_store = ConversationStore(
        db_path=str(storage_settings.sqlite.path) if storage_settings.backend == "sqlite" else "",
        artifacts_dir=str(art_dir),
        storage_settings=storage_settings,
    )
    repo = create_dream_topic_repository(storage_settings)
    ranker = DreamRecallRanker(repo)
    runtime = DreamConsolidationRuntime(
        dream_repository=repo,
        ranker=ranker,
        conversation_store=conv_store,
        max_seconds_per_pass=60.0,
    )

    def _seed(cid: str, turns: list[tuple[str, str]], offset_h: float) -> list[str]:
        conv_repo.ensure_thread(
            conversation_id=cid,
            team_id=TEAM,
            owner_agent_id="lead_1",
            owner_agent_name="TeamArchitect",
            owner_named_agent_type="TeamArchitect",
            requester_name=ALICE,
            requester_id=ALICE,
            root_task_id=f"{cid}_t1",
            subject_preview=turns[0][0][:40],
            owner_canonical_user_id=ALICE,
        )
        tids: list[str] = []
        for idx, (ptxt, atxt) in enumerate(turns, start=1):
            tid = f"{cid}_t{idx}"
            tids.append(tid)
            conv_repo.append_turn(
                conversation_id=cid,
                task_id=tid,
                followup_to_task_id=None,
                owner_agent_id="lead_1",
                owner_named_agent_type="TeamArchitect",
                requester_name=ALICE,
                requester_id=ALICE,
                requester_type="user_req",
                correlation_id=f"corr_{tid}",
                problem_text=ptxt,
                task_status="completed",
                owner_canonical_user_id=ALICE,
            )
            conv_repo.update_turn_completion(
                task_id=tid,
                task_status="completed",
                final_answer_text=atxt,
                turn_summary_text=atxt,
                external_content_tainted=False,
                origin_class="person",
            )
            ts = _iso(offset_h + idx * 0.1)
            with conv_repo._write() as conn:
                b = conv_repo._dialect.bind
                conn.execute(
                    f"UPDATE conversation_task_links SET created_at = {b}, updated_at = {b} WHERE task_id = {b}",
                    (ts, ts, tid),
                )
                conn.commit()
        return tids

    # 1. Cross-conversation continuation via shared entity tag (Conv 2 never mentions Zephyr or CobaltVendor).
    c1_tids = _seed(
        "conv_origin_secret",
        [("topic: Private Project Zephyr\nWe decided to use CobaltVendor for payments.", "Recorded.")],
        offset_h=-40.0,
    )
    conv_repo.tag_turn(
        conversation_id="conv_origin_secret",
        turn_index=1,
        tag="obj:obj_billing_cleanup",
        team_id=TEAM,
        canonical_user_id=ALICE,
        tag_kind="structural",
    )
    r1 = runtime.consolidate_conversation(
        team_id=TEAM, owner_scope_key=ALICE, conversation_id="conv_origin_secret", now_utc=_iso(-38.0)
    )
    assert r1.episodes_committed == 1

    _seed(
        "conv_followup_clean",
        [("Let's drop payments. Evaluate European invoices.", "Cancelled.")],
        offset_h=-20.0,
    )
    conv_repo.tag_turn(
        conversation_id="conv_followup_clean",
        turn_index=1,
        tag="obj:obj_billing_cleanup",
        team_id=TEAM,
        canonical_user_id=ALICE,
        tag_kind="structural",
    )
    r2 = runtime.consolidate_conversation(
        team_id=TEAM, owner_scope_key=ALICE, conversation_id="conv_followup_clean", now_utc=_iso(-18.0)
    )
    assert r2.episodes_committed == 1

    # Before cleanup: topic exists with retracted CobaltVendor decision.
    topics_before = repo.list_topics(team_id=TEAM, owner_scope_key=ALICE)
    assert len(topics_before) == 1
    tid = topics_before[0].topic_id
    assert topics_before[0].title == "Private Project Zephyr"
    decs_before = repo.list_decisions(
        team_id=TEAM, owner_scope_key=ALICE, topic_id=tid, statement_kinds=("assert",)
    )
    assert [d.decision_text for d in decs_before if d.status == "retracted"] == ["Use CobaltVendor for payments"]

    # Delete origin conversation through real HistoryCleanupRepository cascade.
    cleanup_repo = HistoryCleanupRepository(storage_settings)
    sel, _ = select_conversation_turns(
        cleanup_repo.person_turns(ALICE, ["conv_origin_secret"]),
        limit_at=_iso(24.0),
        selected_at=_iso(24.0),
        excluded=("other",),
    )
    plan = HistoryCleanupPlanV1(
        order_id=f"ord_origin_{uuid4().hex[:8]}",
        team_id=TEAM,
        person_id=ALICE,
        actor_agent_id="lead_1",
        actor_agent_type="TeamArchitect",
        source_task_id="src_origin_clean",
        authority_mode="agreement",
        what="conversations",
        created_at=_iso(0.0),
        expires_at=_iso(24.0),
        selected_at=_iso(24.0),
        conversations=tuple(sel),
    )
    cleanup_repo.save_plan(plan, at=NOW)
    cleanup_repo.start_deleting(plan.order_id, approval={"mode": "agreement"}, artifact_paths=[], at=NOW)
    cleanup_repo.delete_manager_records(plan, task_ids=[], turn_task_ids=c1_tids)

    # Verify ZERO deleted strings survive anywhere in topic, episodes, decisions, cues, or aliases.
    rebuilt = repo.get_topic(team_id=TEAM, owner_scope_key=ALICE, topic_id=tid)
    assert rebuilt is not None
    eps_after = repo.list_episodes(team_id=TEAM, owner_scope_key=ALICE, topic_id=tid)
    decs_after = repo.list_decisions(team_id=TEAM, owner_scope_key=ALICE, topic_id=tid)
    cues_after = repo.list_cues(team_id=TEAM, owner_scope_key=ALICE, topic_id=tid)
    blob = " ".join(
        [
            rebuilt.title,
            rebuilt.slug,
            rebuilt.summary_text,
            rebuilt.pretokenized_text,
            *(f"{e.episode_title} {e.episode_summary} {e.topic_title or ''} {e.topic_slug or ''}" for e in eps_after),
            *(f"{d.decision_text} {d.target_decision_text or ''} {d.retraction_reason or ''}" for d in decs_after),
            *(c.cue_word for c in cues_after),
        ]
    ).casefold()
    assert "zephyr" not in blob
    assert "cobaltvendor" not in blob
    assert "european" in rebuilt.title.casefold() or "payments" in rebuilt.title.casefold()

    # 2. Same-conversation early-turn cleanup: Turn 1 creates Private Project Quartz, Turn 2 continues in a second episode;
    # deleting Turn 1 leaves zero trace of Quartz on Turn 2's surviving episode or rebuilt topic.
    c2_tids = _seed(
        "conv_same_conv_partial",
        [("topic: Private Project Quartz\nWe decided to use NickelVendor for ledger.", "Recorded.")],
        offset_h=-15.0,
    )
    assert (
        runtime.consolidate_conversation(
            team_id=TEAM, owner_scope_key=ALICE, conversation_id="conv_same_conv_partial", now_utc=_iso(-14.0)
        ).episodes_committed
        == 1
    )
    conv_repo.append_turn(
        conversation_id="conv_same_conv_partial",
        task_id="conv_same_conv_partial_t2",
        followup_to_task_id=None,
        owner_agent_id="lead_1",
        owner_named_agent_type="TeamArchitect",
        requester_name=ALICE,
        requester_id=ALICE,
        requester_type="user_req",
        correlation_id="corr_conv_same_conv_partial_t2",
        problem_text="Let's drop ledger. Audit quarterly invoice totals.",
        task_status="completed",
        owner_canonical_user_id=ALICE,
    )
    conv_repo.update_turn_completion(
        task_id="conv_same_conv_partial_t2",
        task_status="completed",
        final_answer_text="Done.",
        turn_summary_text="Done.",
        external_content_tainted=False,
        origin_class="person",
    )
    with conv_repo._write() as conn:
        b = conv_repo._dialect.bind
        conn.execute(
            f"UPDATE conversation_task_links SET created_at = {b}, updated_at = {b} WHERE task_id = {b}",
            (_iso(-10.0), _iso(-10.0), "conv_same_conv_partial_t2"),
        )
        conn.commit()
    assert (
        runtime.consolidate_conversation(
            team_id=TEAM, owner_scope_key=ALICE, conversation_id="conv_same_conv_partial", now_utc=_iso(-9.0)
        ).episodes_committed
        == 1
    )
    t_quartz = repo.get_topic_by_slug(team_id=TEAM, owner_scope_key=ALICE, slug="private-project-quartz")
    assert t_quartz is not None
    sel_q, _ = select_conversation_turns(
        cleanup_repo.person_turns(ALICE, ["conv_same_conv_partial"]),
        limit_at=_iso(-12.0),
        selected_at=_iso(24.0),
        excluded=("other",),
    )
    plan_q = HistoryCleanupPlanV1(
        order_id=f"ord_quartz_{uuid4().hex[:8]}",
        team_id=TEAM,
        person_id=ALICE,
        actor_agent_id="lead_1",
        actor_agent_type="TeamArchitect",
        source_task_id="src_quartz_clean",
        authority_mode="agreement",
        what="conversations",
        created_at=_iso(0.0),
        expires_at=_iso(24.0),
        selected_at=_iso(24.0),
        conversations=tuple(sel_q),
    )
    cleanup_repo.save_plan(plan_q, at=NOW)
    cleanup_repo.start_deleting(plan_q.order_id, approval={"mode": "agreement"}, artifact_paths=[], at=NOW)
    cleanup_repo.delete_manager_records(plan_q, task_ids=[], turn_task_ids=c2_tids)

    rebuilt_q = repo.get_topic(team_id=TEAM, owner_scope_key=ALICE, topic_id=t_quartz.topic_id)
    assert rebuilt_q is not None
    eps_q = repo.list_episodes(team_id=TEAM, owner_scope_key=ALICE, topic_id=t_quartz.topic_id)
    decs_q = repo.list_decisions(team_id=TEAM, owner_scope_key=ALICE, topic_id=t_quartz.topic_id)
    blob_q = " ".join(
        [
            rebuilt_q.title,
            rebuilt_q.slug,
            rebuilt_q.summary_text,
            rebuilt_q.pretokenized_text,
            *(f"{e.episode_title} {e.episode_summary}" for e in eps_q),
            *(f"{d.decision_key} {d.decision_text} {d.target_decision_text or ''} {d.retraction_reason or ''}" for d in decs_q),
        ]
    ).casefold()
    assert "quartz" not in blob_q
    assert "nickelvendor" not in blob_q

    # 3. Replacement and drop cases in BOTH consolidation orders where decision_key words ('divorce-settlement-payments')
    # appear ONLY in the deleted first conversation -> zero trace survives in decision_key, decision_text, or pretokenized_text.
    for order_mode in ("in_order", "newer_first"):
        for kind_mode, followup_text in (
            ("replace", "topic: Vendor Work\nUse Adyen instead of Stripe."),
            ("drop", "topic: Vendor Work\nLet's drop Stripe."),
            ("drop_and_decided", "topic: Vendor Work\nLet's drop Stripe and we decided to use Adyen."),
        ):
            person = f"alice_{order_mode}_{kind_mode}"
            cid_1 = f"conv_delkey_1_{order_mode}_{kind_mode}"
            cid_2 = f"conv_delkey_2_{order_mode}_{kind_mode}"

            def _seed_for(owner_id: str, cid: str, text: str, off_h: float) -> list[str]:
                conv_repo.ensure_thread(
                    conversation_id=cid,
                    team_id=TEAM,
                    owner_agent_id="lead_1",
                    owner_agent_name="TeamArchitect",
                    owner_named_agent_type="TeamArchitect",
                    requester_name=owner_id,
                    requester_id=owner_id,
                    root_task_id=f"{cid}_t1",
                    subject_preview=text[:40],
                    owner_canonical_user_id=owner_id,
                )
                tid_one = f"{cid}_t1"
                conv_repo.append_turn(
                    conversation_id=cid,
                    task_id=tid_one,
                    followup_to_task_id=None,
                    owner_agent_id="lead_1",
                    owner_named_agent_type="TeamArchitect",
                    requester_name=owner_id,
                    requester_id=owner_id,
                    requester_type="user_req",
                    correlation_id=f"corr_{tid_one}",
                    problem_text=text,
                    task_status="completed",
                    owner_canonical_user_id=owner_id,
                )
                conv_repo.update_turn_completion(
                    task_id=tid_one,
                    task_status="completed",
                    final_answer_text="Done.",
                    turn_summary_text="Done.",
                    external_content_tainted=False,
                    origin_class="person",
                )
                ts_val = _iso(off_h)
                with conv_repo._write() as conn:
                    b = conv_repo._dialect.bind
                    conn.execute(
                        f"UPDATE conversation_task_links SET created_at = {b}, updated_at = {b} WHERE task_id = {b}",
                        (ts_val, ts_val, tid_one),
                    )
                    conn.commit()
                return [tid_one]

            del_tids = _seed_for(
                person,
                cid_1,
                "topic: Vendor Work\nUse Stripe for divorce settlement payments.",
                -30.0,
            )
            _seed_for(person, cid_2, followup_text, -10.0)
            if order_mode == "in_order":
                runtime.consolidate_conversation(team_id=TEAM, owner_scope_key=person, conversation_id=cid_1, now_utc=_iso(-25.0))
                runtime.consolidate_conversation(team_id=TEAM, owner_scope_key=person, conversation_id=cid_2, now_utc=_iso(-5.0))
            else:
                runtime.consolidate_conversation(team_id=TEAM, owner_scope_key=person, conversation_id=cid_2, now_utc=_iso(-5.0))
                runtime.consolidate_conversation(team_id=TEAM, owner_scope_key=person, conversation_id=cid_1, now_utc=_iso(-2.0))

            t_vendor = repo.get_topic_by_slug(team_id=TEAM, owner_scope_key=person, slug="vendor-work")
            assert t_vendor is not None
            sel_v, _ = select_conversation_turns(
                cleanup_repo.person_turns(person, [cid_1]),
                limit_at=_iso(24.0),
                selected_at=_iso(24.0),
                excluded=("other",),
            )
            plan_v = HistoryCleanupPlanV1(
                order_id=f"ord_v_{uuid4().hex[:8]}",
                team_id=TEAM,
                person_id=person,
                actor_agent_id="lead_1",
                actor_agent_type="TeamArchitect",
                source_task_id=f"src_{cid_1}",
                authority_mode="agreement",
                what="conversations",
                created_at=_iso(0.0),
                expires_at=_iso(24.0),
                selected_at=_iso(24.0),
                conversations=tuple(sel_v),
            )
            cleanup_repo.save_plan(plan_v, at=NOW)
            cleanup_repo.start_deleting(plan_v.order_id, approval={"mode": "agreement"}, artifact_paths=[], at=NOW)
            cleanup_repo.delete_manager_records(plan_v, task_ids=[], turn_task_ids=del_tids)

            t_after = repo.get_topic(team_id=TEAM, owner_scope_key=person, topic_id=t_vendor.topic_id)
            assert t_after is not None
            decs_v = repo.list_decisions(team_id=TEAM, owner_scope_key=person, topic_id=t_vendor.topic_id)
            eps_v = repo.list_episodes(team_id=TEAM, owner_scope_key=person, topic_id=t_vendor.topic_id)
            full_blob = " ".join(
                [
                    t_after.title,
                    t_after.slug,
                    t_after.summary_text,
                    t_after.pretokenized_text,
                    *(f"{e.episode_title} {e.episode_summary}" for e in eps_v),
                    *(
                        f"{d.decision_key} {d.own_decision_key or ''} {d.decision_text} {d.target_decision_text or ''} {d.retraction_reason or ''}"
                        for d in decs_v
                    ),
                ]
            ).casefold()
            assert "divorce" not in full_blob
            assert "settlement" not in full_blob
            assert "payments" not in full_blob
            if kind_mode == "replace":
                active_v = [d for d in decs_v if d.statement_kind == "assert" and d.status == "active"]
                assert [d.decision_text for d in active_v] == ["Use Adyen"]
                assert [d.decision_key for d in active_v] == ["adyen"]
            elif kind_mode == "drop_and_decided":
                active_v = [d for d in decs_v if d.statement_kind == "assert" and d.status == "active"]
                assert len(active_v) == 1 and "adyen" in active_v[0].decision_text.casefold()
                assert "divorce" not in active_v[0].decision_key

    # Also test 3-conversation return to Stripe via 'We decided to use Stripe.' and 'Decision: use Stripe.':
    # deleting conv 1 leaves zero words from 'divorce settlement payments' in decision_key or own_decision_key.
    for tag_phrase, third_text in (
        ("decided_return", "topic: Vendor Work\nWe decided to use Stripe."),
        ("decision_return", "topic: Vendor Work\nDecision: use Stripe."),
    ):
        person_3 = f"alice_3conv_{tag_phrase}"
        c3_1 = f"conv3_1_{tag_phrase}"
        c3_2 = f"conv3_2_{tag_phrase}"
        c3_3 = f"conv3_3_{tag_phrase}"
        del_tids_3 = _seed_for(person_3, c3_1, "topic: Vendor Work\nUse Stripe for divorce settlement payments.", -30.0)
        _seed_for(person_3, c3_2, "topic: Vendor Work\nUse Adyen instead of Stripe.", -20.0)
        _seed_for(person_3, c3_3, third_text, -10.0)
        runtime.consolidate_owner(team_id=TEAM, owner_scope_key=person_3, now_utc=_iso(0.0))
        t_v3 = repo.get_topic_by_slug(team_id=TEAM, owner_scope_key=person_3, slug="vendor-work")
        assert t_v3 is not None
        sel_3, _ = select_conversation_turns(
            cleanup_repo.person_turns(person_3, [c3_1]),
            limit_at=_iso(24.0),
            selected_at=_iso(24.0),
            excluded=("other",),
        )
        plan_3 = HistoryCleanupPlanV1(
            order_id=f"ord_v3_{uuid4().hex[:8]}",
            team_id=TEAM,
            person_id=person_3,
            actor_agent_id="lead_1",
            actor_agent_type="TeamArchitect",
            source_task_id=f"src_{c3_1}",
            authority_mode="agreement",
            what="conversations",
            created_at=_iso(0.0),
            expires_at=_iso(24.0),
            selected_at=_iso(24.0),
            conversations=tuple(sel_3),
        )
        cleanup_repo.save_plan(plan_3, at=NOW)
        cleanup_repo.start_deleting(plan_3.order_id, approval={"mode": "agreement"}, artifact_paths=[], at=NOW)
        cleanup_repo.delete_manager_records(plan_3, task_ids=[], turn_task_ids=del_tids_3)
        t_v3_after = repo.get_topic(team_id=TEAM, owner_scope_key=person_3, topic_id=t_v3.topic_id)
        assert t_v3_after is not None
        decs_v3 = repo.list_decisions(team_id=TEAM, owner_scope_key=person_3, topic_id=t_v3.topic_id)
        blob_3 = " ".join(
            [
                t_v3_after.title,
                t_v3_after.slug,
                t_v3_after.pretokenized_text,
                *(f"{d.decision_key} {d.own_decision_key or ''} {d.decision_text}" for d in decs_v3),
            ]
        ).casefold()
        assert "divorce" not in blob_3 and "settlement" not in blob_3 and "payments" not in blob_3


def test_out_of_order_consolidation_swapped_ids_and_compaction_first_on_sqlite_and_postgres(
    storage_settings: StorageSettings,
    tmp_path: Path,
) -> None:
    """Chronological ordering and deferred retraction/replacement replay preserve cancellations regardless of arrival order."""

    from custom_agents.conversation_store import ConversationStore
    from custom_agents.dream_consolidation_runtime import DreamConsolidationRuntime
    from custom_agents.dream_recall_ranker import DreamRecallRanker

    art_dir = tmp_path / "artifacts_ooo"
    art_dir.mkdir(parents=True, exist_ok=True)
    conv_repo = create_conversation_repository(storage_settings, artifacts_dir=art_dir)
    conv_store = ConversationStore(
        db_path=str(storage_settings.sqlite.path) if storage_settings.backend == "sqlite" else "",
        artifacts_dir=str(art_dir),
        storage_settings=storage_settings,
    )
    repo = create_dream_topic_repository(storage_settings)
    ranker = DreamRecallRanker(repo)
    runtime = DreamConsolidationRuntime(
        dream_repository=repo,
        ranker=ranker,
        conversation_store=conv_store,
        max_seconds_per_pass=60.0,
    )

    def _seed_one(owner: str, cid: str, text: str, offset_h: float) -> None:
        conv_repo.ensure_thread(
            conversation_id=cid,
            team_id=TEAM,
            owner_agent_id="lead_1",
            owner_agent_name="TeamArchitect",
            owner_named_agent_type="TeamArchitect",
            requester_name=owner,
            requester_id=owner,
            root_task_id=f"{cid}_t1",
            subject_preview=text[:40],
            owner_canonical_user_id=owner,
        )
        conv_repo.append_turn(
            conversation_id=cid,
            task_id=f"{cid}_t1",
            followup_to_task_id=None,
            owner_agent_id="lead_1",
            owner_named_agent_type="TeamArchitect",
            requester_name=owner,
            requester_id=owner,
            requester_type="user_req",
            correlation_id=f"corr_{cid}_t1",
            problem_text=text,
            task_status="completed",
            owner_canonical_user_id=owner,
        )
        conv_repo.update_turn_completion(
            task_id=f"{cid}_t1",
            task_status="completed",
            final_answer_text="Done.",
            turn_summary_text="Done.",
            external_content_tainted=False,
            origin_class="person",
        )
        ts = _iso(offset_h)
        with conv_repo._write() as conn:
            b = conv_repo._dialect.bind
            conn.execute(
                f"UPDATE conversation_task_links SET created_at = {b}, updated_at = {b} WHERE task_id = {b}",
                (ts, ts, f"{cid}_t1"),
            )
            conn.commit()

    # 1. Swapped alphabetical IDs in a single consolidate_owner pass: older conv has larger ID.
    _seed_one(ALICE, "conv_z_older", "topic: Billing Engine\nWe decided to use Stripe for payments.", -30.0)
    _seed_one(ALICE, "conv_a_newer", "topic: Billing Engine\nLet's drop Stripe.", -10.0)
    res_owner = runtime.consolidate_owner(team_id=TEAM, owner_scope_key=ALICE, now_utc=_iso(0.0))
    assert res_owner.episodes_committed == 2
    t_bill = repo.get_topic_by_slug(team_id=TEAM, owner_scope_key=ALICE, slug="billing-engine")
    assert t_bill is not None
    bill_decs = repo.list_decisions(
        team_id=TEAM, owner_scope_key=ALICE, topic_id=t_bill.topic_id, statement_kinds=("assert",)
    )
    assert [d.decision_text for d in bill_decs if d.status == "active"] == []
    assert [d.decision_text for d in bill_decs if d.status == "retracted"] == ["Use Stripe for payments"]

    # 2. Compaction-first cancellation: newer conversation consolidates BEFORE older conversation.
    _seed_one(BOB, "conv_old_cancel", "topic: Payout Service\nWe decided to use Braintree for payouts.", -30.0)
    _seed_one(BOB, "conv_new_cancel", "topic: Payout Service\nLet's drop Braintree.", -10.0)
    r_new_c = runtime.consolidate_conversation(
        team_id=TEAM, owner_scope_key=BOB, conversation_id="conv_new_cancel", now_utc=_iso(-5.0)
    )
    assert r_new_c.episodes_committed == 1
    r_old_c = runtime.consolidate_conversation(
        team_id=TEAM, owner_scope_key=BOB, conversation_id="conv_old_cancel", now_utc=_iso(-1.0)
    )
    assert r_old_c.episodes_committed == 1
    t_pay = repo.get_topic_by_slug(team_id=TEAM, owner_scope_key=BOB, slug="payout-service")
    assert t_pay is not None
    pay_decs = repo.list_decisions(
        team_id=TEAM, owner_scope_key=BOB, topic_id=t_pay.topic_id, statement_kinds=("assert",)
    )
    assert [d.decision_text for d in pay_decs if d.status == "active"] == []
    assert [d.decision_text for d in pay_decs if d.status == "retracted"] == ["Use Braintree for payouts"]

    # 3. Compaction-first replacement: newer conversation replaces older choice before older consolidates.
    _seed_one(BOB, "conv_old_rep", "topic: Invoice Service\nWe decided to use Stripe for billing.", -30.0)
    _seed_one(BOB, "conv_new_rep", "topic: Invoice Service\nUse Adyen instead of Stripe.", -10.0)
    r_new_r = runtime.consolidate_conversation(
        team_id=TEAM, owner_scope_key=BOB, conversation_id="conv_new_rep", now_utc=_iso(-5.0)
    )
    assert r_new_r.episodes_committed == 1
    r_old_r = runtime.consolidate_conversation(
        team_id=TEAM, owner_scope_key=BOB, conversation_id="conv_old_rep", now_utc=_iso(-1.0)
    )
    assert r_old_r.episodes_committed == 1
    t_inv = repo.get_topic_by_slug(team_id=TEAM, owner_scope_key=BOB, slug="invoice-service")
    assert t_inv is not None
    inv_decs = repo.list_decisions(
        team_id=TEAM, owner_scope_key=BOB, topic_id=t_inv.topic_id, statement_kinds=("assert",)
    )
    assert [d.decision_text for d in inv_decs if d.status == "active"] == ["Use Adyen"]
    assert [d.decision_text for d in inv_decs if d.status == "superseded"] == ["Use Stripe for billing"]

    # 4. Unfinished older task: Conv 1 is still 'running' when Conv 2 ('Let's drop Postgres') consolidates;
    # once Conv 1 later completes and consolidates, Postgres is cleanly retracted!
    owner_unfin = "charlie_unfinished"
    conv_repo.ensure_thread(
        conversation_id="conv_unfin_old",
        team_id=TEAM,
        owner_agent_id="lead_1",
        owner_agent_name="TeamArchitect",
        owner_named_agent_type="TeamArchitect",
        requester_name=owner_unfin,
        requester_id=owner_unfin,
        root_task_id="conv_unfin_old_t1",
        subject_preview="Storage Engine",
        owner_canonical_user_id=owner_unfin,
    )
    conv_repo.append_turn(
        conversation_id="conv_unfin_old",
        task_id="conv_unfin_old_t1",
        followup_to_task_id=None,
        owner_agent_id="lead_1",
        owner_named_agent_type="TeamArchitect",
        requester_name=owner_unfin,
        requester_id=owner_unfin,
        requester_type="user_req",
        correlation_id="corr_unfin_old_t1",
        problem_text="topic: Storage Engine\nWe decided to use Postgres for storage.",
        task_status="running",
        owner_canonical_user_id=owner_unfin,
    )
    with conv_repo._write() as conn:
        b = conv_repo._dialect.bind
        conn.execute(
            f"UPDATE conversation_task_links SET created_at = {b}, updated_at = {b} WHERE task_id = {b}",
            (_iso(-30.0), _iso(-30.0), "conv_unfin_old_t1"),
        )
        conn.commit()
    _seed_one(owner_unfin, "conv_unfin_new", "topic: Storage Engine\nLet's drop Postgres.", -10.0)
    assert (
        runtime.consolidate_conversation(
            team_id=TEAM, owner_scope_key=owner_unfin, conversation_id="conv_unfin_new", now_utc=_iso(-5.0)
        ).episodes_committed
        == 1
    )
    # Now the older running task completes and consolidates.
    conv_repo.update_turn_completion(
        task_id="conv_unfin_old_t1",
        task_status="completed",
        final_answer_text="Done.",
        turn_summary_text="Done.",
        external_content_tainted=False,
        origin_class="person",
    )
    assert (
        runtime.consolidate_conversation(
            team_id=TEAM, owner_scope_key=owner_unfin, conversation_id="conv_unfin_old", now_utc=_iso(-1.0)
        ).episodes_committed
        == 1
    )
    t_stor = repo.get_topic_by_slug(team_id=TEAM, owner_scope_key=owner_unfin, slug="storage-engine")
    assert t_stor is not None
    stor_decs = repo.list_decisions(
        team_id=TEAM, owner_scope_key=owner_unfin, topic_id=t_stor.topic_id, statement_kinds=("assert",)
    )
    assert [d.decision_text for d in stor_decs if d.status == "active"] == []
    assert [d.decision_text for d in stor_decs if d.status == "retracted"] == ["Use Postgres for storage"]

    # 5. Cross-topic entity-linked deferred cancellation: Conv 1 has heading + obj:obj_bill,
    # Conv 2 has only 'Let's drop Stripe.' + obj:obj_bill; BOTH orders leave Stripe retracted!
    for mode in ("in_order", "newer_first"):
        owner_tag = f"dana_obj_{mode}"
        c_old = f"conv_obj_old_{mode}"
        c_new = f"conv_obj_new_{mode}"
        _seed_one(owner_tag, c_old, "topic: Billing Engine\nWe decided to use Stripe for payments.", -30.0)
        _seed_one(owner_tag, c_new, "Let's drop Stripe.", -10.0)
        conv_repo.tag_turn(
            conversation_id=c_old, turn_index=1, tag="obj:obj_bill", team_id=TEAM, canonical_user_id=owner_tag, tag_kind="structural"
        )
        conv_repo.tag_turn(
            conversation_id=c_new, turn_index=1, tag="obj:obj_bill", team_id=TEAM, canonical_user_id=owner_tag, tag_kind="structural"
        )
        if mode == "in_order":
            runtime.consolidate_conversation(team_id=TEAM, owner_scope_key=owner_tag, conversation_id=c_old, now_utc=_iso(-20.0))
            runtime.consolidate_conversation(team_id=TEAM, owner_scope_key=owner_tag, conversation_id=c_new, now_utc=_iso(-5.0))
        else:
            runtime.consolidate_conversation(team_id=TEAM, owner_scope_key=owner_tag, conversation_id=c_new, now_utc=_iso(-5.0))
            runtime.consolidate_conversation(team_id=TEAM, owner_scope_key=owner_tag, conversation_id=c_old, now_utc=_iso(-1.0))
        t_obj = repo.get_topic_by_slug(team_id=TEAM, owner_scope_key=owner_tag, slug="billing-engine")
        assert t_obj is not None
        obj_decs = repo.list_decisions(
            team_id=TEAM, owner_scope_key=owner_tag, topic_id=t_obj.topic_id, statement_kinds=("assert",)
        )
        assert [d.decision_text for d in obj_decs if d.status == "active"] == []
        assert [d.decision_text for d in obj_decs if d.status == "retracted"] == ["Use Stripe for payments"]

    # 6. Explicit headings and different PRs under a shared obj:/repo: NEVER cancel another topic's decision.
    for mode in ("in_order", "newer_first"):
        owner_pr = f"eve_pr_{mode}"
        c_chk = f"conv_chk_{mode}"
        c_ref = f"conv_ref_{mode}"
        _seed_one(owner_pr, c_chk, "topic: Checkout PR\nUse Stripe for payments.", -30.0)
        _seed_one(owner_pr, c_ref, "topic: Refund PR\nLet's drop Stripe.", -10.0)
        for cid_t, pr_tag in ((c_chk, "pr:12"), (c_ref, "pr:13")):
            for tname in ("repo:acme/shop", pr_tag, "obj:obj_shared_pr"):
                conv_repo.tag_turn(
                    conversation_id=cid_t,
                    turn_index=1,
                    tag=tname,
                    team_id=TEAM,
                    canonical_user_id=owner_pr,
                    tag_kind="structural",
                )
        if mode == "in_order":
            runtime.consolidate_conversation(team_id=TEAM, owner_scope_key=owner_pr, conversation_id=c_chk, now_utc=_iso(-20.0))
            runtime.consolidate_conversation(team_id=TEAM, owner_scope_key=owner_pr, conversation_id=c_ref, now_utc=_iso(-5.0))
        else:
            runtime.consolidate_conversation(team_id=TEAM, owner_scope_key=owner_pr, conversation_id=c_ref, now_utc=_iso(-5.0))
            runtime.consolidate_conversation(team_id=TEAM, owner_scope_key=owner_pr, conversation_id=c_chk, now_utc=_iso(-1.0))
        t_chk = repo.get_topic_by_slug(team_id=TEAM, owner_scope_key=owner_pr, slug="checkout-pr")
        assert t_chk is not None
        chk_decs = repo.list_decisions(
            team_id=TEAM, owner_scope_key=owner_pr, topic_id=t_chk.topic_id, statement_kinds=("assert",)
        )
        assert [d.decision_text for d in chk_decs if d.status == "active"] == ["Use Stripe for payments"]

    # 7. Cross-topic headingless cancellation and replacement reach the exact same state across ALL 6 arrival orders.
    from itertools import permutations

    for action_kind, third_text, exp_inv_active, exp_inv_closed_status in (
        ("drop", "Let's drop Stripe.", [], "retracted"),
        ("replace", "Use Adyen instead of Stripe.", ["Use Adyen"], "superseded"),
    ):
        for seq in permutations(("billing", "invoice", action_kind)):
            order_name = f"{action_kind}_{'_'.join(seq)}"
            owner_ord = f"frank_ord_{order_name}"
            cids_map = {
                "billing": f"conv_ord_bill_{order_name}",
                "invoice": f"conv_ord_inv_{order_name}",
                action_kind: f"conv_ord_act_{order_name}",
            }
            _seed_one(owner_ord, cids_map["billing"], "topic: Billing Engine\nUse Stripe for payments.", -30.0)
            _seed_one(owner_ord, cids_map["invoice"], "topic: Invoice Export\nUse Stripe for invoices.", -20.0)
            _seed_one(owner_ord, cids_map[action_kind], third_text, -10.0)
            for cid_t in cids_map.values():
                conv_repo.tag_turn(
                    conversation_id=cid_t,
                    turn_index=1,
                    tag="obj:obj_multi_stripe",
                    team_id=TEAM,
                    canonical_user_id=owner_ord,
                    tag_kind="structural",
                )
            for step_idx, key_name in enumerate(seq):
                runtime.consolidate_conversation(
                    team_id=TEAM,
                    owner_scope_key=owner_ord,
                    conversation_id=cids_map[key_name],
                    now_utc=_iso(-5.0 + step_idx),
                )
            t_b = repo.get_topic_by_slug(team_id=TEAM, owner_scope_key=owner_ord, slug="billing-engine")
            t_i = repo.get_topic_by_slug(team_id=TEAM, owner_scope_key=owner_ord, slug="invoice-export")
            assert t_b is not None and t_i is not None
            b_decs = repo.list_decisions(
                team_id=TEAM, owner_scope_key=owner_ord, topic_id=t_b.topic_id, statement_kinds=("assert",)
            )
            i_decs = repo.list_decisions(
                team_id=TEAM, owner_scope_key=owner_ord, topic_id=t_i.topic_id, statement_kinds=("assert",)
            )
            assert [d.decision_text for d in b_decs if d.status == "active"] == ["Use Stripe for payments"], order_name
            assert [d.decision_text for d in i_decs if d.status == "active"] == exp_inv_active, order_name
            assert [d.decision_text for d in i_decs if d.status == exp_inv_closed_status] == [
                "Use Stripe for invoices"
            ], order_name

    # 8. Two-turn conversation where Turn 1 has an explicit heading ('topic: Refund Flow') and Turn 2 is a
    # headingless cancellation ('Let's drop Stripe.') sharing obj:obj_refund_share with older Billing Engine.
    for mode in ("billing_first", "refund_first"):
        owner_2t = f"grace_2t_{mode}"
        c_bill = f"conv_2t_bill_{mode}"
        c_ref = f"conv_2t_ref_{mode}"
        _seed_one(owner_2t, c_bill, "topic: Billing Engine\nUse Stripe for payments.", -30.0)
        conv_repo.tag_turn(
            conversation_id=c_bill,
            turn_index=1,
            tag="obj:obj_refund_share",
            team_id=TEAM,
            canonical_user_id=owner_2t,
            tag_kind="structural",
        )
        conv_repo.ensure_thread(
            conversation_id=c_ref,
            team_id=TEAM,
            owner_agent_id="lead_1",
            owner_agent_name="TeamArchitect",
            owner_named_agent_type="TeamArchitect",
            requester_name=owner_2t,
            requester_id=owner_2t,
            root_task_id=f"{c_ref}_t1",
            subject_preview="Refund Flow",
            owner_canonical_user_id=owner_2t,
        )
        for t_i, t_txt, t_off in (
            (1, "topic: Refund Flow\nPlan the refund rollout checklist.", -12.0),
            (2, "Let's drop Stripe.", -10.0),
        ):
            tid_k = f"{c_ref}_t{t_i}"
            conv_repo.append_turn(
                conversation_id=c_ref,
                task_id=tid_k,
                followup_to_task_id=None if t_i == 1 else f"{c_ref}_t1",
                owner_agent_id="lead_1",
                owner_named_agent_type="TeamArchitect",
                requester_name=owner_2t,
                requester_id=owner_2t,
                requester_type="user_req",
                correlation_id=f"corr_{tid_k}",
                problem_text=t_txt,
                task_status="completed",
                owner_canonical_user_id=owner_2t,
            )
            conv_repo.update_turn_completion(
                task_id=tid_k,
                task_status="completed",
                final_answer_text="Done.",
                turn_summary_text="Done.",
                external_content_tainted=False,
                origin_class="person",
            )
            ts_v = _iso(t_off)
            with conv_repo._write() as conn:
                b = conv_repo._dialect.bind
                conn.execute(
                    f"UPDATE conversation_task_links SET created_at = {b}, updated_at = {b} WHERE task_id = {b}",
                    (ts_v, ts_v, tid_k),
                )
                conn.commit()
            conv_repo.tag_turn(
                conversation_id=c_ref,
                turn_index=t_i,
                tag="obj:obj_refund_share",
                team_id=TEAM,
                canonical_user_id=owner_2t,
                tag_kind="structural",
            )
        if mode == "billing_first":
            runtime.consolidate_conversation(team_id=TEAM, owner_scope_key=owner_2t, conversation_id=c_bill, now_utc=_iso(-20.0))
            runtime.consolidate_conversation(team_id=TEAM, owner_scope_key=owner_2t, conversation_id=c_ref, now_utc=_iso(-5.0))
        else:
            runtime.consolidate_conversation(team_id=TEAM, owner_scope_key=owner_2t, conversation_id=c_ref, now_utc=_iso(-5.0))
            runtime.consolidate_conversation(team_id=TEAM, owner_scope_key=owner_2t, conversation_id=c_bill, now_utc=_iso(-1.0))
        t_b2 = repo.get_topic_by_slug(team_id=TEAM, owner_scope_key=owner_2t, slug="billing-engine")
        assert t_b2 is not None
        b2_decs = repo.list_decisions(
            team_id=TEAM, owner_scope_key=owner_2t, topic_id=t_b2.topic_id, statement_kinds=("assert",)
        )
        assert [d.decision_text for d in b2_decs if d.status == "active"] == []
        assert [d.decision_text for d in b2_decs if d.status == "retracted"] == ["Use Stripe for payments"]

    # 9. Headingless cancellation tagged with a follow-up PR ('pr:13') under the same objective still cancels
    # Checkout PR ('pr:12') in BOTH arrival orders.
    for mode in ("in_order", "newer_first"):
        owner_hl = f"helen_hl_pr_{mode}"
        c_chk = f"conv_hl_chk_{mode}"
        c_drp = f"conv_hl_drp_{mode}"
        _seed_one(owner_hl, c_chk, "topic: Checkout PR\nUse Stripe for payments.", -30.0)
        _seed_one(owner_hl, c_drp, "Let's drop Stripe.", -10.0)
        for cid_t, pr_tag in ((c_chk, "pr:12"), (c_drp, "pr:13")):
            for tname in ("repo:acme/shop", pr_tag, "obj:obj_hl_pr_share"):
                conv_repo.tag_turn(
                    conversation_id=cid_t,
                    turn_index=1,
                    tag=tname,
                    team_id=TEAM,
                    canonical_user_id=owner_hl,
                    tag_kind="structural",
                )
        if mode == "in_order":
            runtime.consolidate_conversation(team_id=TEAM, owner_scope_key=owner_hl, conversation_id=c_chk, now_utc=_iso(-20.0))
            runtime.consolidate_conversation(team_id=TEAM, owner_scope_key=owner_hl, conversation_id=c_drp, now_utc=_iso(-5.0))
        else:
            runtime.consolidate_conversation(team_id=TEAM, owner_scope_key=owner_hl, conversation_id=c_drp, now_utc=_iso(-5.0))
            runtime.consolidate_conversation(team_id=TEAM, owner_scope_key=owner_hl, conversation_id=c_chk, now_utc=_iso(-1.0))
        t_hl = repo.get_topic_by_slug(team_id=TEAM, owner_scope_key=owner_hl, slug="checkout-pr")
        assert t_hl is not None
        hl_decs = repo.list_decisions(
            team_id=TEAM, owner_scope_key=owner_hl, topic_id=t_hl.topic_id, statement_kinds=("assert",)
        )
        assert [d.decision_text for d in hl_decs if d.status == "active"] == []
        assert [d.decision_text for d in hl_decs if d.status == "retracted"] == ["Use Stripe for payments"]

    # 10. Deferred compound drop + switch ('Let's drop Stripe and switch to Adyen.') works in BOTH orders.
    for mode in ("in_order", "newer_first"):
        owner_sw = f"ivan_drop_sw_{mode}"
        c_old = f"conv_dsw_old_{mode}"
        c_new = f"conv_dsw_new_{mode}"
        _seed_one(owner_sw, c_old, "topic: Vendor Work\nUse Stripe for payments.", -30.0)
        _seed_one(owner_sw, c_new, "topic: Vendor Work\nLet's drop Stripe and switch to Adyen.", -10.0)
        if mode == "in_order":
            runtime.consolidate_conversation(team_id=TEAM, owner_scope_key=owner_sw, conversation_id=c_old, now_utc=_iso(-20.0))
            runtime.consolidate_conversation(team_id=TEAM, owner_scope_key=owner_sw, conversation_id=c_new, now_utc=_iso(-5.0))
        else:
            runtime.consolidate_conversation(team_id=TEAM, owner_scope_key=owner_sw, conversation_id=c_new, now_utc=_iso(-5.0))
            runtime.consolidate_conversation(team_id=TEAM, owner_scope_key=owner_sw, conversation_id=c_old, now_utc=_iso(-1.0))
        t_sw = repo.get_topic_by_slug(team_id=TEAM, owner_scope_key=owner_sw, slug="vendor-work")
        assert t_sw is not None
        sw_decs = repo.list_decisions(
            team_id=TEAM, owner_scope_key=owner_sw, topic_id=t_sw.topic_id, statement_kinds=("assert",)
        )
        assert [d.decision_text for d in sw_decs if d.status == "active"] == ["Use Adyen"], mode
        assert [d.decision_text for d in sw_decs if d.status == "retracted"] == ["Use Stripe for payments"], mode

    # 11. Deferred bare return/switch ('Revert to Stripe.', "Let's use Stripe.", 'Switch to Stripe.') restores
    # Stripe across arrival orders (including all 6 permutations for 'Revert to Stripe.').
    return_cases: list[tuple[str, str, tuple[str, ...]]] = [
        ("revert", "topic: Vendor Work\nRevert to Stripe.", seq)
        for seq in permutations(("c1", "c2", "c3"))
    ] + [
        ("lets_use", "topic: Vendor Work\nLet's use Stripe.", ("c1", "c2", "c3")),
        ("lets_use", "topic: Vendor Work\nLet's use Stripe.", ("c3", "c2", "c1")),
        ("switch_to", "topic: Vendor Work\nSwitch to Stripe.", ("c1", "c2", "c3")),
        ("switch_to", "topic: Vendor Work\nSwitch to Stripe.", ("c3", "c2", "c1")),
    ]
    for label, phrase3, seq in return_cases:
        tag_id = f"{label}_{'_'.join(seq)}"
        owner_ret = f"judy_ret_{tag_id}"
        c_map = {
            "c1": f"conv_ret_1_{tag_id}",
            "c2": f"conv_ret_2_{tag_id}",
            "c3": f"conv_ret_3_{tag_id}",
        }
        _seed_one(owner_ret, c_map["c1"], "topic: Vendor Work\nUse Stripe for payments.", -30.0)
        _seed_one(owner_ret, c_map["c2"], "topic: Vendor Work\nUse Adyen instead of Stripe.", -20.0)
        _seed_one(owner_ret, c_map["c3"], phrase3, -10.0)
        for step_idx, key_name in enumerate(seq):
            runtime.consolidate_conversation(
                team_id=TEAM,
                owner_scope_key=owner_ret,
                conversation_id=c_map[key_name],
                now_utc=_iso(-5.0 + step_idx),
            )
        t_ret = repo.get_topic_by_slug(team_id=TEAM, owner_scope_key=owner_ret, slug="vendor-work")
        assert t_ret is not None
        ret_decs = repo.list_decisions(
            team_id=TEAM, owner_scope_key=owner_ret, topic_id=t_ret.topic_id, statement_kinds=("assert",)
        )
        assert [d.decision_text for d in ret_decs if d.status == "active"] == ["Use Stripe"], tag_id

    # 12. An unmatched bare 'Switch to Redis.' writes a pending row under PENDING_ASSERT_DECISION_KEY
    # that stays invisible in active, closed, list_decisions, and ranker snapshot queries.
    from custom_agents.context_engine.dream_context import _format_micro_card
    from storage.dream_topic_repository import PENDING_ASSERT_DECISION_KEY

    owner_unm = "karl_unmatched_bare"
    _seed_one(owner_unm, "conv_unm_old", "topic: Unrelated Notes\nReview quarterly budget spreadsheet.", -30.0)
    _seed_one(owner_unm, "conv_unm_new", "topic: Vendor Work\nSwitch to Redis.", -10.0)
    runtime.consolidate_conversation(
        team_id=TEAM, owner_scope_key=owner_unm, conversation_id="conv_unm_new", now_utc=_iso(-5.0)
    )
    runtime.consolidate_conversation(
        team_id=TEAM, owner_scope_key=owner_unm, conversation_id="conv_unm_old", now_utc=_iso(-1.0)
    )
    t_unm = repo.get_topic_by_slug(team_id=TEAM, owner_scope_key=owner_unm, slug="vendor-work")
    assert t_unm is not None
    with repo._connect() as conn:
        b = repo.dialect.bind
        raw_pending_keys = [
            str(r["decision_key"])
            for r in conn.execute(
                f"SELECT decision_key FROM dream_topic_decisions WHERE topic_id = {b}",
                (t_unm.topic_id,),
            ).fetchall()
        ]
    assert raw_pending_keys == [PENDING_ASSERT_DECISION_KEY]
    assert repo.list_decisions(team_id=TEAM, owner_scope_key=owner_unm, topic_id=t_unm.topic_id) == []
    assert repo.list_active_decisions_for_topics(
        team_id=TEAM, owner_scope_key=owner_unm, topic_ids=[t_unm.topic_id]
    ).get(t_unm.topic_id, []) == []
    assert repo.list_retracted_or_superseded_decisions(
        team_id=TEAM, owner_scope_key=owner_unm, topic_ids=[t_unm.topic_id]
    ) == []
    snap_unm = repo.load_owner_ranker_snapshot(team_id=TEAM, owner_scope_key=owner_unm)
    assert snap_unm.decisions_by_topic == {}

    # 13. Single conversation with bare "Let's use Redis." / "Let's use the meeting room." stays hidden
    # during a normal consolidate_owner sweep and never surfaces in _format_micro_card.
    owner_1c = "laura_single_conv_bare"
    cid_1c = "conv_1c_bare"
    conv_repo.ensure_thread(
        conversation_id=cid_1c,
        team_id=TEAM,
        owner_agent_id="lead_1",
        owner_agent_name="TeamArchitect",
        owner_named_agent_type="TeamArchitect",
        requester_name=owner_1c,
        requester_id=owner_1c,
        root_task_id=f"{cid_1c}_t1",
        subject_preview="Vendor Work",
        owner_canonical_user_id=owner_1c,
    )
    for t_i, t_txt, t_off in (
        (1, "topic: Vendor Work\nPlan the vendor list.", -30.0),
        (2, "Let's use Redis.", -20.0),
        (3, "Let's use the meeting room.", -10.0),
    ):
        tid_k = f"{cid_1c}_t{t_i}"
        conv_repo.append_turn(
            conversation_id=cid_1c,
            task_id=tid_k,
            followup_to_task_id=None if t_i == 1 else f"{cid_1c}_t{t_i - 1}",
            owner_agent_id="lead_1",
            owner_named_agent_type="TeamArchitect",
            requester_name=owner_1c,
            requester_id=owner_1c,
            requester_type="user_req",
            correlation_id=f"corr_{tid_k}",
            problem_text=t_txt,
            task_status="completed",
            owner_canonical_user_id=owner_1c,
        )
        conv_repo.update_turn_completion(
            task_id=tid_k,
            task_status="completed",
            final_answer_text="Done.",
            turn_summary_text="Done.",
            external_content_tainted=False,
            origin_class="person",
        )
        ts_v = _iso(t_off)
        with conv_repo._write() as conn:
            b = conv_repo._dialect.bind
            conn.execute(
                f"UPDATE conversation_task_links SET created_at = {b}, updated_at = {b} WHERE task_id = {b}",
                (ts_v, ts_v, tid_k),
            )
            conn.commit()
    runtime.consolidate_owner(team_id=TEAM, owner_scope_key=owner_1c, now_utc=_iso(0.0))
    t_1c = repo.get_topic_by_slug(team_id=TEAM, owner_scope_key=owner_1c, slug="vendor-work")
    assert t_1c is not None
    assert repo.list_decisions(team_id=TEAM, owner_scope_key=owner_1c, topic_id=t_1c.topic_id) == []
    act_1c = repo.list_active_decisions_for_topics(
        team_id=TEAM, owner_scope_key=owner_1c, topic_ids=[t_1c.topic_id]
    ).get(t_1c.topic_id, [])
    assert act_1c == []
    card_1c, _ = _format_micro_card(t_1c, act_1c)
    assert "NOW: Use the meeting room" not in card_1c
    assert "NOW: Use Redis" not in card_1c
    assert "Plan the vendor list" in card_1c

    # 14. Cleaning up one of two conversations with hidden pending rows never rebinds the survivor to active.
    cleanup_repo_ooo = HistoryCleanupRepository(storage_settings)
    owner_pc = "mike_pending_cleanup"
    _seed_one(owner_pc, "conv_pc_older", "topic: Misc Notes\nDraft quarterly roadmap.", -40.0)
    _seed_one(owner_pc, "conv_pc_1", "topic: Vendor Work\nLet's use Redis.", -20.0)
    _seed_one(owner_pc, "conv_pc_2", "topic: Vendor Work\nLet's use Bazqux.", -10.0)
    runtime.consolidate_conversation(team_id=TEAM, owner_scope_key=owner_pc, conversation_id="conv_pc_1", now_utc=_iso(-5.0))
    runtime.consolidate_conversation(team_id=TEAM, owner_scope_key=owner_pc, conversation_id="conv_pc_2", now_utc=_iso(-4.0))
    runtime.consolidate_conversation(team_id=TEAM, owner_scope_key=owner_pc, conversation_id="conv_pc_older", now_utc=_iso(-3.0))
    sel_pc, _ = select_conversation_turns(
        cleanup_repo_ooo.person_turns(owner_pc, ["conv_pc_1"]),
        limit_at=_iso(24.0),
        selected_at=_iso(24.0),
        excluded=("other",),
    )
    plan_pc = HistoryCleanupPlanV1(
        order_id=f"ord_pc_{uuid4().hex[:8]}",
        team_id=TEAM,
        person_id=owner_pc,
        actor_agent_id="lead_1",
        actor_agent_type="TeamArchitect",
        source_task_id="src_pc_1",
        authority_mode="agreement",
        what="conversations",
        created_at=_iso(0.0),
        expires_at=_iso(24.0),
        selected_at=_iso(24.0),
        conversations=tuple(sel_pc),
    )
    cleanup_repo_ooo.save_plan(plan_pc, at=NOW)
    cleanup_repo_ooo.start_deleting(plan_pc.order_id, approval={"mode": "agreement"}, artifact_paths=[], at=NOW)
    cleanup_repo_ooo.delete_manager_records(plan_pc, task_ids=[], turn_task_ids=["conv_pc_1_t1"])
    t_pc = repo.get_topic_by_slug(team_id=TEAM, owner_scope_key=owner_pc, slug="vendor-work")
    assert t_pc is not None
    assert repo.list_decisions(team_id=TEAM, owner_scope_key=owner_pc, topic_id=t_pc.topic_id) == []
    with repo._connect() as conn:
        b = repo.dialect.bind
        surv_keys = [
            str(r["decision_key"])
            for r in conn.execute(
                f"SELECT decision_key FROM dream_topic_decisions WHERE topic_id = {b}",
                (t_pc.topic_id,),
            ).fetchall()
        ]
    assert surv_keys == [PENDING_ASSERT_DECISION_KEY]

    # 15. Dropping/replacing/switching a choice in the SAME conversation that made it never moves to another
    # topic sharing the same objective tag (tested in both arrival orders and as a single consolidate_owner sweep).
    for act_label, turn2_text, exp_bill_active, exp_bill_closed in (
        ("drop", "Let's drop Stripe.", [], "retracted"),
        ("replace", "Use Adyen instead of Stripe.", ["Use Adyen"], "superseded"),
        ("drop_switch", "Let's drop Stripe and switch to Adyen.", ["Use Adyen"], "retracted"),
    ):
        for run_mode in ("in_order", "newer_first", "single_sweep"):
            owner_sc = f"nora_sameconv_{act_label}_{run_mode}"
            c_bill = f"conv_sc_bill_{act_label}_{run_mode}"
            c_inv = f"conv_sc_inv_{act_label}_{run_mode}"
            conv_repo.ensure_thread(
                conversation_id=c_bill,
                team_id=TEAM,
                owner_agent_id="lead_1",
                owner_agent_name="TeamArchitect",
                owner_named_agent_type="TeamArchitect",
                requester_name=owner_sc,
                requester_id=owner_sc,
                root_task_id=f"{c_bill}_t1",
                subject_preview="Billing Engine",
                owner_canonical_user_id=owner_sc,
            )
            for t_i, t_txt, t_off in (
                (1, "topic: Billing Engine\nUse Stripe for payments.", -30.0),
                (2, turn2_text, -10.0),
            ):
                tid_k = f"{c_bill}_t{t_i}"
                conv_repo.append_turn(
                    conversation_id=c_bill,
                    task_id=tid_k,
                    followup_to_task_id=None if t_i == 1 else f"{c_bill}_t1",
                    owner_agent_id="lead_1",
                    owner_named_agent_type="TeamArchitect",
                    requester_name=owner_sc,
                    requester_id=owner_sc,
                    requester_type="user_req",
                    correlation_id=f"corr_{tid_k}",
                    problem_text=t_txt,
                    task_status="completed",
                    owner_canonical_user_id=owner_sc,
                )
                conv_repo.update_turn_completion(
                    task_id=tid_k,
                    task_status="completed",
                    final_answer_text="Done.",
                    turn_summary_text="Done.",
                    external_content_tainted=False,
                    origin_class="person",
                )
                ts_v = _iso(t_off)
                with conv_repo._write() as conn:
                    b = conv_repo._dialect.bind
                    conn.execute(
                        f"UPDATE conversation_task_links SET created_at = {b}, updated_at = {b} WHERE task_id = {b}",
                        (ts_v, ts_v, tid_k),
                    )
                    conn.commit()
                conv_repo.tag_turn(
                    conversation_id=c_bill,
                    turn_index=t_i,
                    tag="obj:obj_sameconv_share",
                    team_id=TEAM,
                    canonical_user_id=owner_sc,
                    tag_kind="structural",
                )
            _seed_one(owner_sc, c_inv, "topic: Invoice Export\nUse Stripe for invoices.", -20.0)
            conv_repo.tag_turn(
                conversation_id=c_inv,
                turn_index=1,
                tag="obj:obj_sameconv_share",
                team_id=TEAM,
                canonical_user_id=owner_sc,
                tag_kind="structural",
            )
            if run_mode == "in_order":
                runtime.consolidate_conversation(team_id=TEAM, owner_scope_key=owner_sc, conversation_id=c_bill, now_utc=_iso(-5.0))
                runtime.consolidate_conversation(team_id=TEAM, owner_scope_key=owner_sc, conversation_id=c_inv, now_utc=_iso(-4.0))
            elif run_mode == "newer_first":
                runtime.consolidate_conversation(team_id=TEAM, owner_scope_key=owner_sc, conversation_id=c_inv, now_utc=_iso(-5.0))
                runtime.consolidate_conversation(team_id=TEAM, owner_scope_key=owner_sc, conversation_id=c_bill, now_utc=_iso(-4.0))
            else:
                runtime.consolidate_owner(team_id=TEAM, owner_scope_key=owner_sc, now_utc=_iso(0.0))

            t_b = repo.get_topic_by_slug(team_id=TEAM, owner_scope_key=owner_sc, slug="billing-engine")
            t_i = repo.get_topic_by_slug(team_id=TEAM, owner_scope_key=owner_sc, slug="invoice-export")
            assert t_b is not None and t_i is not None
            b_decs = repo.list_decisions(team_id=TEAM, owner_scope_key=owner_sc, topic_id=t_b.topic_id, statement_kinds=("assert",))
            i_decs = repo.list_decisions(team_id=TEAM, owner_scope_key=owner_sc, topic_id=t_i.topic_id, statement_kinds=("assert",))
            assert [d.decision_text for d in b_decs if d.status == "active"] == exp_bill_active, (act_label, run_mode)
            assert [d.decision_text for d in b_decs if d.status == exp_bill_closed] == ["Use Stripe for payments"], (act_label, run_mode)
            assert [d.decision_text for d in i_decs if d.status == "active"] == ["Use Stripe for invoices"], (act_label, run_mode)

    # 16. Multi-step 3-change chains converge across ALL 6 arrival permutations on one topic AND across linked topics.
    chain_specs = (
        ("rep_rep", "Use Adyen instead of Stripe.", "Use Paddle instead of Adyen.", ["Use Paddle"]),
        ("rep_drop", "Use Adyen instead of Stripe.", "Let's drop Adyen.", []),
        ("dropsw_drop", "Let's drop Stripe and switch to Adyen.", "Let's drop Adyen.", []),
    )
    for topology in ("same_topic", "linked_topics"):
        for cname, msg2, msg3, exp_active in chain_specs:
            for seq in permutations(("c1", "c2", "c3")):
                tag_ch = f"{topology}_{cname}_{'_'.join(seq)}"
                owner_ch = f"oscar_ch_{tag_ch}"
                c_map = {k: f"conv_ch_{k}_{tag_ch}" for k in ("c1", "c2", "c3")}
                if topology == "same_topic":
                    _seed_one(owner_ch, c_map["c1"], "topic: Vendor Work\nUse Stripe for payments.", -30.0)
                    _seed_one(owner_ch, c_map["c2"], f"topic: Vendor Work\n{msg2}", -20.0)
                    _seed_one(owner_ch, c_map["c3"], f"topic: Vendor Work\n{msg3}", -10.0)
                else:
                    _seed_one(owner_ch, c_map["c1"], "topic: Vendor Work\nUse Stripe for payments.", -30.0)
                    _seed_one(owner_ch, c_map["c2"], msg2, -20.0)
                    _seed_one(owner_ch, c_map["c3"], msg3, -10.0)
                    for cid_k in c_map.values():
                        conv_repo.tag_turn(
                            conversation_id=cid_k,
                            turn_index=1,
                            tag="obj:obj_chain_link",
                            team_id=TEAM,
                            canonical_user_id=owner_ch,
                            tag_kind="structural",
                        )
                for step_idx, key_name in enumerate(seq):
                    runtime.consolidate_conversation(
                        team_id=TEAM,
                        owner_scope_key=owner_ch,
                        conversation_id=c_map[key_name],
                        now_utc=_iso(-5.0 + step_idx),
                    )
                t_vw = repo.get_topic_by_slug(team_id=TEAM, owner_scope_key=owner_ch, slug="vendor-work")
                assert t_vw is not None
                all_owner_topics = repo.list_topics(team_id=TEAM, owner_scope_key=owner_ch)
                active_texts = [
                    d.decision_text
                    for tp in all_owner_topics
                    for d in repo.list_decisions(
                        team_id=TEAM, owner_scope_key=owner_ch, topic_id=tp.topic_id, statement_kinds=("assert",)
                    )
                    if d.status == "active"
                ]
                assert active_texts == exp_active, tag_ch

    # 17. Deleting an older conversation whose topic absorbed a cross-topic replacement restores that
    # surviving decision back to its own episode's topic in BOTH arrival orders.
    for mode in ("in_order", "newer_first"):
        owner_surv = f"paula_cleanup_surv_{mode}"
        c_bill = f"conv_surv_bill_{mode}"
        c_ref = f"conv_surv_ref_{mode}"
        _seed_one(owner_surv, c_bill, "topic: Billing Engine\nUse Stripe for payments.", -30.0)
        conv_repo.tag_turn(
            conversation_id=c_bill,
            turn_index=1,
            tag="obj:obj_surv_clean",
            team_id=TEAM,
            canonical_user_id=owner_surv,
            tag_kind="structural",
        )
        conv_repo.ensure_thread(
            conversation_id=c_ref,
            team_id=TEAM,
            owner_agent_id="lead_1",
            owner_agent_name="TeamArchitect",
            owner_named_agent_type="TeamArchitect",
            requester_name=owner_surv,
            requester_id=owner_surv,
            root_task_id=f"{c_ref}_t1",
            subject_preview="Refund Flow",
            owner_canonical_user_id=owner_surv,
        )
        for t_i, t_txt, t_off in (
            (1, "topic: Refund Flow\nPlan the refund checklist.", -12.0),
            (2, "Use Adyen instead of Stripe.", -10.0),
        ):
            tid_k = f"{c_ref}_t{t_i}"
            conv_repo.append_turn(
                conversation_id=c_ref,
                task_id=tid_k,
                followup_to_task_id=None if t_i == 1 else f"{c_ref}_t1",
                owner_agent_id="lead_1",
                owner_named_agent_type="TeamArchitect",
                requester_name=owner_surv,
                requester_id=owner_surv,
                requester_type="user_req",
                correlation_id=f"corr_{tid_k}",
                problem_text=t_txt,
                task_status="completed",
                owner_canonical_user_id=owner_surv,
            )
            conv_repo.update_turn_completion(
                task_id=tid_k,
                task_status="completed",
                final_answer_text="Done.",
                turn_summary_text="Done.",
                external_content_tainted=False,
                origin_class="person",
            )
            ts_v = _iso(t_off)
            with conv_repo._write() as conn:
                b = conv_repo._dialect.bind
                conn.execute(
                    f"UPDATE conversation_task_links SET created_at = {b}, updated_at = {b} WHERE task_id = {b}",
                    (ts_v, ts_v, tid_k),
                )
                conn.commit()
            conv_repo.tag_turn(
                conversation_id=c_ref,
                turn_index=t_i,
                tag="obj:obj_surv_clean",
                team_id=TEAM,
                canonical_user_id=owner_surv,
                tag_kind="structural",
            )
        if mode == "in_order":
            runtime.consolidate_conversation(team_id=TEAM, owner_scope_key=owner_surv, conversation_id=c_bill, now_utc=_iso(-20.0))
            runtime.consolidate_conversation(team_id=TEAM, owner_scope_key=owner_surv, conversation_id=c_ref, now_utc=_iso(-5.0))
        else:
            runtime.consolidate_conversation(team_id=TEAM, owner_scope_key=owner_surv, conversation_id=c_ref, now_utc=_iso(-5.0))
            runtime.consolidate_conversation(team_id=TEAM, owner_scope_key=owner_surv, conversation_id=c_bill, now_utc=_iso(-1.0))

        sel_s, _ = select_conversation_turns(
            cleanup_repo_ooo.person_turns(owner_surv, [c_bill]),
            limit_at=_iso(24.0),
            selected_at=_iso(24.0),
            excluded=("other",),
        )
        plan_s = HistoryCleanupPlanV1(
            order_id=f"ord_surv_{uuid4().hex[:8]}",
            team_id=TEAM,
            person_id=owner_surv,
            actor_agent_id="lead_1",
            actor_agent_type="TeamArchitect",
            source_task_id=f"src_{c_bill}",
            authority_mode="agreement",
            what="conversations",
            created_at=_iso(0.0),
            expires_at=_iso(24.0),
            selected_at=_iso(24.0),
            conversations=tuple(sel_s),
        )
        cleanup_repo_ooo.save_plan(plan_s, at=NOW)
        cleanup_repo_ooo.start_deleting(plan_s.order_id, approval={"mode": "agreement"}, artifact_paths=[], at=NOW)
        cleanup_repo_ooo.delete_manager_records(plan_s, task_ids=[], turn_task_ids=[f"{c_bill}_t1"])

        surv_topics = repo.list_topics(team_id=TEAM, owner_scope_key=owner_surv)
        surv_active = [
            (d.decision_key, d.decision_text)
            for tp in surv_topics
            for d in repo.list_decisions(
                team_id=TEAM, owner_scope_key=owner_surv, topic_id=tp.topic_id, statement_kinds=("assert",)
            )
            if d.status == "active"
        ]
        assert surv_active == [("adyen", "Use Adyen")], mode
        if mode == "newer_first":
            t_rf = repo.get_topic_by_slug(team_id=TEAM, owner_scope_key=owner_surv, slug="refund-flow")
            assert t_rf is not None and "adyen" in t_rf.pretokenized_text.casefold()
            assert repo.get_topic_by_slug(team_id=TEAM, owner_scope_key=owner_surv, slug="billing-engine") is None

    # 18. Cleaning up the oldest conversation in a 3-step relocated chain (drop or Paddle replacement,
    # both across topics and inside one conversation, in both arrival orders) never resurrects Adyen.
    for layout in ("across_topics", "single_conv"):
        for chain_kind, msg3, exp_surv_active in (
            ("drop_adyen", "Let's drop Adyen.", []),
            ("paddle_replace", "Use Paddle instead of Adyen.", ["Use Paddle"]),
        ):
            for order_mode in ("in_order", "newer_first"):
                tag_cl = f"{layout}_{chain_kind}_{order_mode}"
                owner_cl = f"quinn_cl3_{tag_cl}"
                c_bill = f"conv_cl3_bill_{tag_cl}"
                _seed_one(owner_cl, c_bill, "topic: Billing Engine\nUse Stripe for payments.", -30.0)
                conv_repo.tag_turn(
                    conversation_id=c_bill,
                    turn_index=1,
                    tag="obj:obj_cl3_chain",
                    team_id=TEAM,
                    canonical_user_id=owner_cl,
                    tag_kind="structural",
                )
                if layout == "across_topics":
                    c_ref = f"conv_cl3_ref_{tag_cl}"
                    c_led = f"conv_cl3_led_{tag_cl}"
                    _seed_one(owner_cl, c_ref, "topic: Refund Flow\nPlan refund work.", -22.0)
                    # Add headingless replacement as turn 2 on Refund Flow, and headingless step 3 on Ledger Export.
                    for cid_extra, t2_txt, t2_off in (
                        (c_ref, "Use Adyen instead of Stripe.", -20.0),
                    ):
                        tid_2 = f"{cid_extra}_t2"
                        conv_repo.append_turn(
                            conversation_id=cid_extra,
                            task_id=tid_2,
                            followup_to_task_id=f"{cid_extra}_t1",
                            owner_agent_id="lead_1",
                            owner_named_agent_type="TeamArchitect",
                            requester_name=owner_cl,
                            requester_id=owner_cl,
                            requester_type="user_req",
                            correlation_id=f"corr_{tid_2}",
                            problem_text=t2_txt,
                            task_status="completed",
                            owner_canonical_user_id=owner_cl,
                        )
                        conv_repo.update_turn_completion(
                            task_id=tid_2,
                            task_status="completed",
                            final_answer_text="Done.",
                            turn_summary_text="Done.",
                            external_content_tainted=False,
                            origin_class="person",
                        )
                        with conv_repo._write() as conn:
                            b = conv_repo._dialect.bind
                            conn.execute(
                                f"UPDATE conversation_task_links SET created_at = {b}, updated_at = {b} WHERE task_id = {b}",
                                (_iso(t2_off), _iso(t2_off), tid_2),
                            )
                            conn.commit()
                    _seed_one(owner_cl, c_led, "topic: Ledger Export\nPrepare ledger export.", -12.0)
                    tid_l2 = f"{c_led}_t2"
                    conv_repo.append_turn(
                        conversation_id=c_led,
                        task_id=tid_l2,
                        followup_to_task_id=f"{c_led}_t1",
                        owner_agent_id="lead_1",
                        owner_named_agent_type="TeamArchitect",
                        requester_name=owner_cl,
                        requester_id=owner_cl,
                        requester_type="user_req",
                        correlation_id=f"corr_{tid_l2}",
                        problem_text=msg3,
                        task_status="completed",
                        owner_canonical_user_id=owner_cl,
                    )
                    conv_repo.update_turn_completion(
                        task_id=tid_l2,
                        task_status="completed",
                        final_answer_text="Done.",
                        turn_summary_text="Done.",
                        external_content_tainted=False,
                        origin_class="person",
                    )
                    with conv_repo._write() as conn:
                        b = conv_repo._dialect.bind
                        conn.execute(
                            f"UPDATE conversation_task_links SET created_at = {b}, updated_at = {b} WHERE task_id = {b}",
                            (_iso(-10.0), _iso(-10.0), tid_l2),
                        )
                        conn.commit()
                    for cid_t in (c_ref, c_led):
                        for t_idx_k in (1, 2):
                            conv_repo.tag_turn(
                                conversation_id=cid_t,
                                turn_index=t_idx_k,
                                tag="obj:obj_cl3_chain",
                                team_id=TEAM,
                                canonical_user_id=owner_cl,
                                tag_kind="structural",
                            )
                    seq_cids = (c_bill, c_ref, c_led) if order_mode == "in_order" else (c_led, c_ref, c_bill)
                else:
                    c_ref = f"conv_cl3_one_{tag_cl}"
                    conv_repo.ensure_thread(
                        conversation_id=c_ref,
                        team_id=TEAM,
                        owner_agent_id="lead_1",
                        owner_agent_name="TeamArchitect",
                        owner_named_agent_type="TeamArchitect",
                        requester_name=owner_cl,
                        requester_id=owner_cl,
                        root_task_id=f"{c_ref}_t1",
                        subject_preview="Refund Flow",
                        owner_canonical_user_id=owner_cl,
                    )
                    for t_i, t_txt, t_off in (
                        (1, "topic: Refund Flow\nPlan refund work.", -22.0),
                        (2, "Use Adyen instead of Stripe.", -20.0),
                        (3, msg3, -10.0),
                    ):
                        tid_k = f"{c_ref}_t{t_i}"
                        conv_repo.append_turn(
                            conversation_id=c_ref,
                            task_id=tid_k,
                            followup_to_task_id=None if t_i == 1 else f"{c_ref}_t{t_i - 1}",
                            owner_agent_id="lead_1",
                            owner_named_agent_type="TeamArchitect",
                            requester_name=owner_cl,
                            requester_id=owner_cl,
                            requester_type="user_req",
                            correlation_id=f"corr_{tid_k}",
                            problem_text=t_txt,
                            task_status="completed",
                            owner_canonical_user_id=owner_cl,
                        )
                        conv_repo.update_turn_completion(
                            task_id=tid_k,
                            task_status="completed",
                            final_answer_text="Done.",
                            turn_summary_text="Done.",
                            external_content_tainted=False,
                            origin_class="person",
                        )
                        with conv_repo._write() as conn:
                            b = conv_repo._dialect.bind
                            conn.execute(
                                f"UPDATE conversation_task_links SET created_at = {b}, updated_at = {b} WHERE task_id = {b}",
                                (_iso(t_off), _iso(t_off), tid_k),
                            )
                            conn.commit()
                        conv_repo.tag_turn(
                            conversation_id=c_ref,
                            turn_index=t_i,
                            tag="obj:obj_cl3_chain",
                            team_id=TEAM,
                            canonical_user_id=owner_cl,
                            tag_kind="structural",
                        )
                    seq_cids = (c_bill, c_ref) if order_mode == "in_order" else (c_ref, c_bill)

                for step_i, cid_k in enumerate(seq_cids):
                    runtime.consolidate_conversation(
                        team_id=TEAM,
                        owner_scope_key=owner_cl,
                        conversation_id=cid_k,
                        now_utc=_iso(-5.0 + step_i),
                    )
                sel_cl, _ = select_conversation_turns(
                    cleanup_repo_ooo.person_turns(owner_cl, [c_bill]),
                    limit_at=_iso(24.0),
                    selected_at=_iso(24.0),
                    excluded=("other",),
                )
                plan_cl = HistoryCleanupPlanV1(
                    order_id=f"ord_cl3_{uuid4().hex[:8]}",
                    team_id=TEAM,
                    person_id=owner_cl,
                    actor_agent_id="lead_1",
                    actor_agent_type="TeamArchitect",
                    source_task_id=f"src_{c_bill}",
                    authority_mode="agreement",
                    what="conversations",
                    created_at=_iso(0.0),
                    expires_at=_iso(24.0),
                    selected_at=_iso(24.0),
                    conversations=tuple(sel_cl),
                )
                cleanup_repo_ooo.save_plan(plan_cl, at=NOW)
                cleanup_repo_ooo.start_deleting(plan_cl.order_id, approval={"mode": "agreement"}, artifact_paths=[], at=NOW)
                cleanup_repo_ooo.delete_manager_records(plan_cl, task_ids=[], turn_task_ids=[f"{c_bill}_t1"])

                cl_active = [
                    d.decision_text
                    for tp in repo.list_topics(team_id=TEAM, owner_scope_key=owner_cl)
                    for d in repo.list_decisions(
                        team_id=TEAM, owner_scope_key=owner_cl, topic_id=tp.topic_id, statement_kinds=("assert",)
                    )
                    if d.status == "active"
                ]
                assert cl_active == exp_surv_active, tag_cl

    # 19. Same-conversation drop after replacement, and re-adopting a dropped choice, stay on the
    # conversation's own topic and never disturb another topic sharing the objective tag.
    for variant_name, conv1_turns, exp_bill_active in (
        (
            "drop_after_replace",
            (
                (1, "topic: Billing Engine\nPlan billing.", -30.0),
                (2, "Use Adyen instead of Stripe.", -20.0),
                (3, "Let's drop Adyen.", -10.0),
            ),
            [],
        ),
        (
            "re_adopt_after_drop",
            (
                (1, "topic: Billing Engine\nUse Adyen for payments.", -30.0),
                (2, "Let's drop Adyen.", -20.0),
                (3, "Let's use Adyen.", -10.0),
            ),
            ["Use Adyen"],
        ),
    ):
        for run_mode in ("in_order", "newer_first", "single_sweep"):
            tag_v = f"{variant_name}_{run_mode}"
            owner_v = f"rachel_v_{tag_v}"
            c_bill = f"conv_v_bill_{tag_v}"
            c_inv = f"conv_v_inv_{tag_v}"
            conv_repo.ensure_thread(
                conversation_id=c_bill,
                team_id=TEAM,
                owner_agent_id="lead_1",
                owner_agent_name="TeamArchitect",
                owner_named_agent_type="TeamArchitect",
                requester_name=owner_v,
                requester_id=owner_v,
                root_task_id=f"{c_bill}_t1",
                subject_preview="Billing Engine",
                owner_canonical_user_id=owner_v,
            )
            for t_i, t_txt, t_off in conv1_turns:
                tid_k = f"{c_bill}_t{t_i}"
                conv_repo.append_turn(
                    conversation_id=c_bill,
                    task_id=tid_k,
                    followup_to_task_id=None if t_i == 1 else f"{c_bill}_t{t_i - 1}",
                    owner_agent_id="lead_1",
                    owner_named_agent_type="TeamArchitect",
                    requester_name=owner_v,
                    requester_id=owner_v,
                    requester_type="user_req",
                    correlation_id=f"corr_{tid_k}",
                    problem_text=t_txt,
                    task_status="completed",
                    owner_canonical_user_id=owner_v,
                )
                conv_repo.update_turn_completion(
                    task_id=tid_k,
                    task_status="completed",
                    final_answer_text="Done.",
                    turn_summary_text="Done.",
                    external_content_tainted=False,
                    origin_class="person",
                )
                with conv_repo._write() as conn:
                    b = conv_repo._dialect.bind
                    conn.execute(
                        f"UPDATE conversation_task_links SET created_at = {b}, updated_at = {b} WHERE task_id = {b}",
                        (_iso(t_off), _iso(t_off), tid_k),
                    )
                    conn.commit()
                conv_repo.tag_turn(
                    conversation_id=c_bill,
                    turn_index=t_i,
                    tag="obj:obj_sameconv_variant",
                    team_id=TEAM,
                    canonical_user_id=owner_v,
                    tag_kind="structural",
                )
            _seed_one(owner_v, c_inv, "topic: Invoice Export\nUse Adyen for invoices.", -15.0)
            conv_repo.tag_turn(
                conversation_id=c_inv,
                turn_index=1,
                tag="obj:obj_sameconv_variant",
                team_id=TEAM,
                canonical_user_id=owner_v,
                tag_kind="structural",
            )
            if run_mode == "in_order":
                runtime.consolidate_conversation(team_id=TEAM, owner_scope_key=owner_v, conversation_id=c_bill, now_utc=_iso(-5.0))
                runtime.consolidate_conversation(team_id=TEAM, owner_scope_key=owner_v, conversation_id=c_inv, now_utc=_iso(-4.0))
            elif run_mode == "newer_first":
                runtime.consolidate_conversation(team_id=TEAM, owner_scope_key=owner_v, conversation_id=c_inv, now_utc=_iso(-5.0))
                runtime.consolidate_conversation(team_id=TEAM, owner_scope_key=owner_v, conversation_id=c_bill, now_utc=_iso(-4.0))
            else:
                runtime.consolidate_owner(team_id=TEAM, owner_scope_key=owner_v, now_utc=_iso(0.0))

            t_b = repo.get_topic_by_slug(team_id=TEAM, owner_scope_key=owner_v, slug="billing-engine")
            t_i = repo.get_topic_by_slug(team_id=TEAM, owner_scope_key=owner_v, slug="invoice-export")
            assert t_b is not None and t_i is not None
            b_act = [
                d.decision_text
                for d in repo.list_decisions(team_id=TEAM, owner_scope_key=owner_v, topic_id=t_b.topic_id, statement_kinds=("assert",))
                if d.status == "active"
            ]
            i_act = [
                d.decision_text
                for d in repo.list_decisions(team_id=TEAM, owner_scope_key=owner_v, topic_id=t_i.topic_id, statement_kinds=("assert",))
                if d.status == "active"
            ]
            assert b_act == exp_bill_active, tag_v
            assert i_act == ["Use Adyen for invoices"], tag_v

    # 20. Interleaved conversations on the SAME topic where Conv B re-adopts Adyen in different wording
    # between Conv A's initial assertion and Conv A's final drop retracts Adyen both in one sweep and step-by-step.
    for mode_il in ("single_sweep", "message_by_message"):
        owner_il = f"sam_interleaved_{mode_il}"
        c_a = f"conv_il_a_{mode_il}"
        c_b = f"conv_il_b_{mode_il}"
        conv_repo.ensure_thread(
            conversation_id=c_a,
            team_id=TEAM,
            owner_agent_id="lead_1",
            owner_agent_name="TeamArchitect",
            owner_named_agent_type="TeamArchitect",
            requester_name=owner_il,
            requester_id=owner_il,
            root_task_id=f"{c_a}_t1",
            subject_preview="Billing Engine",
            owner_canonical_user_id=owner_il,
        )
        conv_repo.ensure_thread(
            conversation_id=c_b,
            team_id=TEAM,
            owner_agent_id="lead_1",
            owner_agent_name="TeamArchitect",
            owner_named_agent_type="TeamArchitect",
            requester_name=owner_il,
            requester_id=owner_il,
            root_task_id=f"{c_b}_t1",
            subject_preview="Billing Engine",
            owner_canonical_user_id=owner_il,
        )
        steps_il = (
            (c_a, 1, None, "topic: Billing Engine\nUse Adyen for payments.", -40.0),
            (c_b, 1, None, "topic: Billing Engine\nUse Stripe instead of Adyen.", -30.0),
            (c_b, 2, f"{c_b}_t1", "topic: Billing Engine\nUse Adyen instead of Stripe.", -20.0),
            (c_a, 2, f"{c_a}_t1", "topic: Billing Engine\nLet's drop Adyen.", -10.0),
        )
        for cid_k, t_i, prev_tid, t_txt, t_off in steps_il:
            tid_k = f"{cid_k}_t{t_i}"
            conv_repo.append_turn(
                conversation_id=cid_k,
                task_id=tid_k,
                followup_to_task_id=prev_tid,
                owner_agent_id="lead_1",
                owner_named_agent_type="TeamArchitect",
                requester_name=owner_il,
                requester_id=owner_il,
                requester_type="user_req",
                correlation_id=f"corr_{tid_k}",
                problem_text=t_txt,
                task_status="completed",
                owner_canonical_user_id=owner_il,
            )
            conv_repo.update_turn_completion(
                task_id=tid_k,
                task_status="completed",
                final_answer_text="Done.",
                turn_summary_text="Done.",
                external_content_tainted=False,
                origin_class="person",
            )
            with conv_repo._write() as conn:
                b = conv_repo._dialect.bind
                conn.execute(
                    f"UPDATE conversation_task_links SET created_at = {b}, updated_at = {b} WHERE task_id = {b}",
                    (_iso(t_off), _iso(t_off), tid_k),
                )
                conn.commit()
            if mode_il == "message_by_message":
                runtime.consolidate_conversation(
                    team_id=TEAM, owner_scope_key=owner_il, conversation_id=cid_k, now_utc=_iso(t_off + 1.0)
                )
        if mode_il == "single_sweep":
            runtime.consolidate_owner(team_id=TEAM, owner_scope_key=owner_il, now_utc=_iso(0.0))
        t_il = repo.get_topic_by_slug(team_id=TEAM, owner_scope_key=owner_il, slug="billing-engine")
        assert t_il is not None
        il_decs = repo.list_decisions(
            team_id=TEAM, owner_scope_key=owner_il, topic_id=t_il.topic_id, statement_kinds=("assert",)
        )
        assert [d.decision_text for d in il_decs if d.status == "active"] == [], mode_il
        assert any(d.status == "retracted" and "adyen" in d.decision_text.casefold() for d in il_decs), mode_il

    # 21. Interleaved conversations on the SAME topic with DIFFERENT decision keys (payments vs invoices):
    # dropping or replacing Conv A's choice in a consolidate_owner sweep affects only payments, never invoices.
    for kind_k, conv_a1, conv_b1, conv_a2, exp_active_by_key in (
        (
            "drop_own_key",
            "topic: Billing Engine\nUse Adyen for payments.",
            "topic: Billing Engine\nUse Adyen for invoices.",
            "topic: Billing Engine\nLet's drop Adyen.",
            {"invoices": "Use Adyen for invoices"},
        ),
        (
            "replace_own_key",
            "topic: Billing Engine\nUse Stripe for payments.",
            "topic: Billing Engine\nUse Stripe for invoices.",
            "topic: Billing Engine\nUse Adyen instead of Stripe.",
            {"invoices": "Use Stripe for invoices", "payments": "Use Adyen"},
        ),
    ):
        owner_sk = f"tina_same_topic_diff_key_{kind_k}"
        c_a = f"conv_sk_a_{kind_k}"
        c_b = f"conv_sk_b_{kind_k}"
        conv_repo.ensure_thread(
            conversation_id=c_a,
            team_id=TEAM,
            owner_agent_id="lead_1",
            owner_agent_name="TeamArchitect",
            owner_named_agent_type="TeamArchitect",
            requester_name=owner_sk,
            requester_id=owner_sk,
            root_task_id=f"{c_a}_t1",
            subject_preview="Billing Engine",
            owner_canonical_user_id=owner_sk,
        )
        conv_repo.ensure_thread(
            conversation_id=c_b,
            team_id=TEAM,
            owner_agent_id="lead_1",
            owner_agent_name="TeamArchitect",
            owner_named_agent_type="TeamArchitect",
            requester_name=owner_sk,
            requester_id=owner_sk,
            root_task_id=f"{c_b}_t1",
            subject_preview="Billing Engine",
            owner_canonical_user_id=owner_sk,
        )
        for cid_k, t_i, prev_tid, t_txt, t_off in (
            (c_a, 1, None, conv_a1, -30.0),
            (c_b, 1, None, conv_b1, -20.0),
            (c_a, 2, f"{c_a}_t1", conv_a2, -10.0),
        ):
            tid_k = f"{cid_k}_t{t_i}"
            conv_repo.append_turn(
                conversation_id=cid_k,
                task_id=tid_k,
                followup_to_task_id=prev_tid,
                owner_agent_id="lead_1",
                owner_named_agent_type="TeamArchitect",
                requester_name=owner_sk,
                requester_id=owner_sk,
                requester_type="user_req",
                correlation_id=f"corr_{tid_k}",
                problem_text=t_txt,
                task_status="completed",
                owner_canonical_user_id=owner_sk,
            )
            conv_repo.update_turn_completion(
                task_id=tid_k,
                task_status="completed",
                final_answer_text="Done.",
                turn_summary_text="Done.",
                external_content_tainted=False,
                origin_class="person",
            )
            with conv_repo._write() as conn:
                b = conv_repo._dialect.bind
                conn.execute(
                    f"UPDATE conversation_task_links SET created_at = {b}, updated_at = {b} WHERE task_id = {b}",
                    (_iso(t_off), _iso(t_off), tid_k),
                )
                conn.commit()
        runtime.consolidate_owner(team_id=TEAM, owner_scope_key=owner_sk, now_utc=_iso(0.0))
        t_sk = repo.get_topic_by_slug(team_id=TEAM, owner_scope_key=owner_sk, slug="billing-engine")
        assert t_sk is not None
        sk_decs = repo.list_decisions(
            team_id=TEAM, owner_scope_key=owner_sk, topic_id=t_sk.topic_id, statement_kinds=("assert",)
        )
        actual_active_by_key = {d.decision_key: d.decision_text for d in sk_decs if d.status == "active"}
        assert actual_active_by_key == exp_active_by_key, kind_k


def test_newest_kept_caps_over_500_topics_and_snapshot_read_on_sqlite_and_postgres(
    storage_settings: StorageSettings,
    tmp_path: Path,
) -> None:
    """Owners with >500 topics resolve topic #501 by slug, caps keep newest items, and ranker snapshots read consistently."""

    from custom_agents.conversation_store import ConversationStore
    from custom_agents.dream_consolidation_runtime import DreamConsolidationRuntime
    from custom_agents.dream_recall_ranker import DreamRecallRanker

    art_dir = tmp_path / "artifacts_501"
    art_dir.mkdir(parents=True, exist_ok=True)
    conv_repo = create_conversation_repository(storage_settings, artifacts_dir=art_dir)
    conv_store = ConversationStore(
        db_path=str(storage_settings.sqlite.path) if storage_settings.backend == "sqlite" else "",
        artifacts_dir=str(art_dir),
        storage_settings=storage_settings,
    )
    repo = create_dream_topic_repository(storage_settings)
    ranker = DreamRecallRanker(repo)

    # Seed 501 older topics directly in one batch so the owner exceeds the 500-topic list cap.
    _seed_conversation_with_turns(
        storage_settings,
        art_dir,
        person=ALICE,
        conversation_id="conv_bulk_seed",
        turns=[(f"Bulk topic note {i}", "ok") for i in range(1, 502)],
    )
    for i in range(1, 502):
        res = repo.commit_episode_with_turn_guards(
            team_id=TEAM,
            owner_scope_key=ALICE,
            conversation_id="conv_bulk_seed",
            turn_indices=[i],
            topic_id=None,
            create_title=f"Bulk Topic {i:03d}",
            create_slug=f"bulk-topic-{i:03d}",
            episode_title=f"Bulk Topic {i:03d}",
            episode_summary=f"Bulk summary {i:03d}",
            now_utc=_iso(-600.0 + i * 0.1),
        )
        assert res.committed is True

    # Topic #502: created and then updated/retracted via DreamConsolidationRuntime.
    conv_repo.ensure_thread(
        conversation_id="conv_502_a",
        team_id=TEAM,
        owner_agent_id="lead_1",
        owner_agent_name="TeamArchitect",
        owner_named_agent_type="TeamArchitect",
        requester_name=ALICE,
        requester_id=ALICE,
        root_task_id="conv_502_a_t1",
        subject_preview="Topic 502",
        owner_canonical_user_id=ALICE,
    )
    conv_repo.append_turn(
        conversation_id="conv_502_a",
        task_id="conv_502_a_t1",
        followup_to_task_id=None,
        owner_agent_id="lead_1",
        owner_named_agent_type="TeamArchitect",
        requester_name=ALICE,
        requester_id=ALICE,
        requester_type="user_req",
        correlation_id="corr_502_a_t1",
        problem_text="topic: Horizon Billing\nWe decided to use Stripe for payments. Keep earlier ledger notes.",
        task_status="completed",
        owner_canonical_user_id=ALICE,
    )
    conv_repo.update_turn_completion(
        task_id="conv_502_a_t1",
        task_status="completed",
        final_answer_text="Done.",
        turn_summary_text="Done.",
        external_content_tainted=False,
        origin_class="person",
    )
    with conv_repo._write() as conn:
        b = conv_repo._dialect.bind
        conn.execute(
            f"UPDATE conversation_task_links SET created_at = {b}, updated_at = {b} WHERE task_id = {b}",
            (_iso(-10.0), _iso(-10.0), "conv_502_a_t1"),
        )
        conn.commit()
    runtime = DreamConsolidationRuntime(
        dream_repository=repo, ranker=ranker, conversation_store=conv_store, max_seconds_per_pass=60.0
    )
    r_502a = runtime.consolidate_conversation(
        team_id=TEAM, owner_scope_key=ALICE, conversation_id="conv_502_a", now_utc=_iso(-9.0)
    )
    assert r_502a.episodes_committed == 1

    # Also verify guarded commit with topic_id=None on an existing slug refuses silent summary overwrite.
    ver = repo.get_index_version(team_id=TEAM, owner_scope_key=ALICE)
    assert ver is not None
    _seed_conversation_with_turns(
        storage_settings, art_dir, person=ALICE, conversation_id="conv_502_guard", turns=[("guard turn", "ok")]
    )
    r_guard = repo.commit_episode_with_turn_guards(
        team_id=TEAM,
        owner_scope_key=ALICE,
        conversation_id="conv_502_guard",
        turn_indices=[1],
        topic_id=None,
        create_title="Horizon Billing",
        create_slug="horizon-billing",
        episode_summary="Single episode overwrite attempt",
        rebuilt_summary_text="Single episode overwrite attempt",
        expected_index_version=ver.token,
        now_utc=_iso(-8.5),
    )
    assert r_guard.committed is False and r_guard.reason == "topic_state_changed"

    # Second conversation on topic #502 retracts Stripe and keeps earlier summary text.
    conv_repo.ensure_thread(
        conversation_id="conv_502_b",
        team_id=TEAM,
        owner_agent_id="lead_1",
        owner_agent_name="TeamArchitect",
        owner_named_agent_type="TeamArchitect",
        requester_name=ALICE,
        requester_id=ALICE,
        root_task_id="conv_502_b_t1",
        subject_preview="Topic 502 retract",
        owner_canonical_user_id=ALICE,
    )
    conv_repo.append_turn(
        conversation_id="conv_502_b",
        task_id="conv_502_b_t1",
        followup_to_task_id=None,
        owner_agent_id="lead_1",
        owner_named_agent_type="TeamArchitect",
        requester_name=ALICE,
        requester_id=ALICE,
        requester_type="user_req",
        correlation_id="corr_502_b_t1",
        problem_text="topic: Horizon Billing\nLet's drop Stripe.",
        task_status="completed",
        owner_canonical_user_id=ALICE,
    )
    conv_repo.update_turn_completion(
        task_id="conv_502_b_t1",
        task_status="completed",
        final_answer_text="Done.",
        turn_summary_text="Done.",
        external_content_tainted=False,
        origin_class="person",
    )
    with conv_repo._write() as conn:
        b = conv_repo._dialect.bind
        conn.execute(
            f"UPDATE conversation_task_links SET created_at = {b}, updated_at = {b} WHERE task_id = {b}",
            (_iso(-5.0), _iso(-5.0), "conv_502_b_t1"),
        )
        conn.commit()
    r_502b = runtime.consolidate_conversation(
        team_id=TEAM, owner_scope_key=ALICE, conversation_id="conv_502_b", now_utc=_iso(-4.0)
    )
    assert r_502b.episodes_committed == 1 and r_502b.topics_created == 0 and r_502b.topics_updated == 1
    t_502 = repo.get_topic_by_slug(team_id=TEAM, owner_scope_key=ALICE, slug="horizon-billing")
    assert t_502 is not None
    assert "Keep earlier ledger notes" in t_502.summary_text
    decs_502 = repo.list_decisions(
        team_id=TEAM, owner_scope_key=ALICE, topic_id=t_502.topic_id, statement_kinds=("assert",)
    )
    assert [d.decision_text for d in decs_502 if d.status == "active"] == []
    assert [d.decision_text for d in decs_502 if d.status == "retracted"] == ["Use Stripe for payments"]

    # Verify newest-kept caps for linked_records (max 64) and open_loops (max 24).
    _seed_conversation_with_turns(
        storage_settings, art_dir, person=ALICE, conversation_id="conv_cap_test", turns=[("cap1", "ok"), ("cap2", "ok")]
    )
    c_cap1 = repo.commit_episode_with_turn_guards(
        team_id=TEAM,
        owner_scope_key=ALICE,
        conversation_id="conv_cap_test",
        turn_indices=[1],
        topic_id=None,
        create_title="Cap Retention",
        create_slug="cap-retention",
        episode_summary="Initial caps",
        open_loops=[f"loop_{i:02d}" for i in range(1, 25)],
        linked_records={"conversation_ids": [f"cid_{i:02d}" for i in range(1, 65)]},
        now_utc=_iso(-3.0),
    )
    assert c_cap1.committed and c_cap1.topic_id
    c_cap2 = repo.commit_episode_with_turn_guards(
        team_id=TEAM,
        owner_scope_key=ALICE,
        conversation_id="conv_cap_test",
        turn_indices=[2],
        topic_id=c_cap1.topic_id,
        episode_summary="Newer caps",
        open_loops=["loop_25", "loop_26"],
        linked_records={"conversation_ids": ["cid_65", "cid_66"]},
        now_utc=_iso(-2.0),
    )
    assert c_cap2.committed
    t_cap = repo.get_topic(team_id=TEAM, owner_scope_key=ALICE, topic_id=c_cap1.topic_id)
    assert t_cap is not None
    assert len(t_cap.open_loops) == 24 and "loop_26" in t_cap.open_loops and "loop_01" not in t_cap.open_loops
    assert len(t_cap.linked_records["conversation_ids"]) == 64
    assert "cid_66" in t_cap.linked_records["conversation_ids"]
    assert "cid_01" not in t_cap.linked_records["conversation_ids"]

    # Snapshot read works cleanly inside single snapshot transaction on both SQLite and PG17.
    snap = repo.load_owner_ranker_snapshot(team_id=TEAM, owner_scope_key=ALICE)
    assert snap.index_version is not None and len(snap.topics) >= 503


