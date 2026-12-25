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
    """Scan every column of every dream_* table for a substring marker (true-deletion proof)."""

    needle = marker.casefold()
    hits: list[tuple[str, str]] = []
    with repo._connect() as conn:
        for table in ALL_DREAM_TABLES:
            rows = conn.execute(f"SELECT * FROM {table}").fetchall()
            for row in rows:
                for key in row.keys():
                    val = row[key]
                    if val is None:
                        continue
                    if isinstance(val, (bytes, bytearray, memoryview)):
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
                f"UPDATE conversation_task_links SET created_at = {b}, updated_at = {b} WHERE conversation_id = {b} AND task_id = {b}",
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


def test_dream_schema_scope_crud_redirects_decisions_cues_and_version(
    storage_settings: StorageSettings,
    tmp_path: Path,
) -> None:
    repo = create_dream_topic_repository(storage_settings)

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

    # Default lexical-only topic works with NULL embedding columns.
    t2 = repo.create_topic(
        team_id=TEAM,
        owner_scope_key=ALICE,
        title="Pool Sizing Notes",
        tags=("pg-pool",),
    )
    assert t2.card_embedding is None
    assert t2.epoch_inserted_seq == 2

    # Bi-temporal decision transitions: active -> superseded -> retracted.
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
    assert len(ids_a) == 1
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
    assert len(ids_b) == 1 and ids_b[0] != ids_a[0]
    decs = repo.list_decisions(team_id=TEAM, owner_scope_key=ALICE, topic_id=t1.topic_id)
    by_id = {d.decision_id: d for d in decs}
    assert by_id[ids_a[0]].status == "superseded"
    assert by_id[ids_a[0]].superseded_by_decision_id == ids_b[0]
    assert by_id[ids_a[0]].valid_until_utc == _iso(-5)
    assert by_id[ids_b[0]].status == "active"

    # Seed Layer-2 epoch snapshot to verify retraction immediately forces rebake.
    _seed_conversation_with_turns(
        storage_settings, tmp_path / "art", person=ALICE, conversation_id="conv_l2", turns=[("hello", "hi")]
    )
    _seed_active_epoch_snapshot(
        storage_settings, tmp_path / "art", conversation_id="conv_l2", person=ALICE
    )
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
    conv_repo = create_conversation_repository(storage_settings, artifacts_dir=tmp_path / "art")
    latest_epoch = conv_repo.get_latest_context_epoch("conv_l2")
    assert latest_epoch is not None
    assert latest_epoch["rebake_required"] is True
    assert latest_epoch["rebake_reason"] == "dream_decision_retracted"

    retracted = repo.list_retracted_or_superseded_decisions(
        team_id=TEAM, owner_scope_key=ALICE, topic_ids=[t1.topic_id]
    )
    assert {d.status for d in retracted} == {"superseded", "retracted"}

    # Attach episodes, cues, edge, alias, then merge t2 -> t1 and check redirect resolution.
    ep2 = repo.attach_episode(
        team_id=TEAM,
        owner_scope_key=ALICE,
        topic_id=t2.topic_id,
        conversation_id="conv_merge",
        turn_indices=[1, 4],
        episode_title="Pool Sizing Notes",
        episode_summary="Checked connection pool behavior.",
        cues=[DreamCueInput(cue_word="pgbouncer", origin="confirmed", source_conversation_id="conv_merge", source_turn_index=4)],
        external_content_tainted=True,
        taint_sources=("web_fetch",),
    )
    assert ep2.turn_indices == (1, 4)
    # Tainted episode must NOT store cues!
    assert repo.list_cues(team_id=TEAM, owner_scope_key=ALICE, episode_id=ep2.episode_id) == []

    ep1 = repo.attach_episode(
        team_id=TEAM,
        owner_scope_key=ALICE,
        topic_id=t1.topic_id,
        conversation_id="conv_clean",
        turn_indices=[2, 5],
        episode_title="Postgres Connection Pooling",
        episode_summary="Clean discussion.",
        cues=[DreamCueInput(cue_word="idlepool", origin="dream", source_conversation_id="conv_clean", source_turn_index=2)],
    )
    assert len(repo.list_cues(team_id=TEAM, owner_scope_key=ALICE, episode_id=ep1.episode_id)) == 1

    edge = repo.add_edge(team_id=TEAM, owner_scope_key=ALICE, src_topic_id=t1.topic_id, dst_topic_id=t2.topic_id, relation="related")
    assert edge.relation == "related"
    alias = repo.upsert_tag_alias(
        team_id=TEAM,
        owner_scope_key=ALICE,
        alias_tag="pg-pool",
        canonical_tag="postgres",
        topic_id=t2.topic_id,
        episode_id=ep2.episode_id,
    )
    assert alias.canonical_tag == "postgres"

    merged = repo.merge_topics(
        team_id=TEAM,
        owner_scope_key=ALICE,
        source_topic_id=t2.topic_id,
        target_topic_id=t1.topic_id,
    )
    assert merged.topic_id == t1.topic_id
    # Monotonic taint propagated from merged source t2 into target t1.
    assert merged.external_content_tainted is True
    assert "web_fetch" in merged.taint_sources
    resolved_id, hops = repo.resolve_topic_id(team_id=TEAM, owner_scope_key=ALICE, topic_id=t2.topic_id)
    assert resolved_id == t1.topic_id
    assert hops == (t2.topic_id,)
    assert repo.get_topic(team_id=TEAM, owner_scope_key=ALICE, topic_id=t2.topic_id).topic_id == t1.topic_id

    with pytest.raises(DreamRedirectCycleError):
        repo.merge_topics(team_id=TEAM, owner_scope_key=ALICE, source_topic_id=t1.topic_id, target_topic_id=t2.topic_id)

    # Owner isolation: Bob cannot see Alice's topic or version.
    assert repo.get_topic(team_id=TEAM, owner_scope_key=BOB, topic_id=t1.topic_id) is None
    assert repo.get_index_version(team_id=TEAM, owner_scope_key=BOB) is None
    alice_ver = repo.get_index_version(team_id=TEAM, owner_scope_key=ALICE)
    assert alice_ver is not None and alice_ver.version >= 5 and alice_ver.generation_id.startswith("dream_gen")


def test_atomic_episode_commit_blocks_cleanup_departure_and_overlapping_races(
    storage_settings: StorageSettings,
    tmp_path: Path,
) -> None:
    art_dir = tmp_path / "artifacts"
    repo = create_dream_topic_repository(storage_settings)
    conv_repo = create_conversation_repository(storage_settings, artifacts_dir=art_dir)
    cleanup_repo = HistoryCleanupRepository(storage_settings)
    dep_repo = PersonDepartureRepository(storage_settings)

    # 1. Overlapping race: [1..5] commits atomically; subsequent commit over [1..6] is rejected.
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
    assert res1.committed is True
    assert res1.topic_id is not None

    # Turns 1..5 now marked consolidated; turn 6 remains unconsolidated.
    candidates = conv_repo.list_dream_consolidation_candidates(owner_canonical_user_id=ALICE, team_id=TEAM, conversation_id="conv_race")
    assert [int(t["turn_index"]) for t in candidates] == [6]

    # Racing sweep attempting [1..6] fails atomically with zero duplicate episodes/decisions/cues.
    res_overlap = repo.commit_episode_with_turn_guards(
        team_id=TEAM,
        owner_scope_key=ALICE,
        conversation_id="conv_race",
        turn_indices=[1, 2, 3, 4, 5, 6],
        topic_id=res1.topic_id,
        episode_title="Auth Migration",
        episode_summary="Duplicate overlap.",
    )
    assert res_overlap.committed is False
    assert res_overlap.reason == "turn_already_consolidated"
    assert len(repo.list_episodes(team_id=TEAM, owner_scope_key=ALICE, topic_id=res1.topic_id)) == 1

    # 2. Cleanup committed between read/Gate-1 and commit -> commit rejected, deleted turns never resurrected.
    _seed_conversation_with_turns(
        storage_settings,
        art_dir,
        person=ALICE,
        conversation_id="conv_deleted_mid",
        turns=[("Secret turn 1", "Ans 1"), ("Secret turn 2", "Ans 2")],
        base_offset_hours=-100.0,
    )
    sel, _excl = select_conversation_turns(
        cleanup_repo.person_turns(ALICE, ["conv_deleted_mid"]),
        limit_at=_iso(1),
        selected_at=_iso(1),
        excluded=("other_active",),
    )
    plan = HistoryCleanupPlanV1(
        order_id=f"ord_{uuid4().hex[:8]}",
        team_id=TEAM,
        person_id=ALICE,
        actor_agent_id="lead_1",
        actor_agent_type="TeamArchitect",
        source_task_id="src_1",
        authority_mode="agreement",
        what="conversations",
        created_at=_iso(0),
        expires_at=_iso(24),
        selected_at=_iso(1),
        conversations=tuple(sel),
    )
    cleanup_repo.save_plan(plan, at=NOW)
    cleanup_repo.start_deleting(plan.order_id, approval={"mode": "agreement"}, artifact_paths=[], at=NOW)
    cleanup_repo.delete_manager_records(plan, task_ids=[], turn_task_ids=["conv_deleted_mid_t1", "conv_deleted_mid_t2"])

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
    assert res_after_cleanup.reason in {"conversation_missing", "turns_missing"}
    assert _scan_all_dream_tables_for_marker(repo, "Deleted Secret") == []

    # 3. Departure hold committed between read/Gate-1 and commit -> commit rejected cleanly.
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
    assert res_after_hold.reason in {"conversation_missing", "turns_missing"}
    assert _count_rows_for_owner(repo, BOB)["dream_topic_threads"] == 0


def test_history_cleanup_true_deletion_partial_and_dragged_thread_cues(
    storage_settings: StorageSettings,
    tmp_path: Path,
) -> None:
    art_dir = tmp_path / "artifacts"
    repo = create_dream_topic_repository(storage_settings)
    conv_repo = create_conversation_repository(storage_settings, artifacts_dir=art_dir)
    cleanup_repo = HistoryCleanupRepository(storage_settings)

    # Conversation A: 3 turns where turns 1-2 are old (deleted) and turn 3 is recent (kept).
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
    # Move turn 3 to recent timestamp (after cutoff date).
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

    # Conversation B: intact episode on the same topic, plus a separate intact conversation C for Layer-2 snapshot check.
    _seed_conversation_with_turns(
        storage_settings,
        art_dir,
        person=ALICE,
        conversation_id="conv_intact",
        turns=[("Intact billing discussion", "Billing summary intact")],
        base_offset_hours=-4.0,
    )
    _seed_conversation_with_turns(
        storage_settings,
        art_dir,
        person=ALICE,
        conversation_id="conv_active_l2",
        turns=[("Active chat", "Active reply")],
        base_offset_hours=-1.0,
    )
    _seed_active_epoch_snapshot(storage_settings, art_dir, conversation_id="conv_active_l2", person=ALICE)

    # Conversation D: user dragged conv_intact into conv_dragged turn 1 -> confirmed cue anchored to conv_intact's episode
    # with source_conversation_id="conv_dragged", source_turn_index=1!
    _seed_conversation_with_turns(
        storage_settings,
        art_dir,
        person=ALICE,
        conversation_id="conv_dragged",
        turns=[("Dragging thread with quartz_dragged_marker", "Handled")],
        base_offset_hours=-96.0,
    )

    # Commit intact episode on topic first (with clean intact title/summary).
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
    assert res_intact.committed and res_intact.topic_id and res_intact.episode_id

    # Commit partial episode spanning turns [1, 2, 3] with marker word in title, summary, decision, cue, alias, and embedding.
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
    )
    assert res_partial.committed
    # Overwrite topic title to include the deleted marker to verify rebuild scrubs topic title/slug/summary/embedding!
    repo.update_topic(
        team_id=TEAM,
        owner_scope_key=ALICE,
        topic_id=res_intact.topic_id,
        title="Billing xylophone_secret_marker",
        summary_text="Summary mentioning xylophone_secret_marker",
    )

    # Add dragged-thread confirmed cue authored in conv_dragged turn 1, anchored to conv_intact's episode!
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

    # Run HistoryCleanupRepository for older_than = NOW - 1 day (partially deletes conv_partial turns 1-2, whole-deletes conv_dragged).
    cutoff_date = (NOW - timedelta(days=1)).date()
    cutoff_iso = datetime(cutoff_date.year, cutoff_date.month, cutoff_date.day, tzinfo=timezone.utc).isoformat()
    sel, _excl = select_conversation_turns(
        cleanup_repo.person_turns(ALICE, ["conv_partial", "conv_dragged", "conv_intact", "conv_active_l2"]),
        limit_at=cutoff_iso,
        selected_at=_iso(0),
        excluded=("conv_active_l2",),
    )
    by_conv = {item.conversation_id: item for item in sel}
    assert by_conv["conv_partial"].whole is False
    assert by_conv["conv_partial"].through_turn_index == 2
    assert by_conv["conv_dragged"].whole is True

    plan = HistoryCleanupPlanV1(
        order_id=f"ord_clean_{uuid4().hex[:8]}",
        team_id=TEAM,
        person_id=ALICE,
        actor_agent_id="lead_1",
        actor_agent_type="TeamArchitect",
        source_task_id="src_clean",
        authority_mode="agreement",
        what="conversations",
        older_than=cutoff_date,
        created_at=_iso(0),
        expires_at=_iso(24),
        selected_at=_iso(0),
        conversations=tuple(sel),
    )
    cleanup_repo.save_plan(plan, at=NOW)
    cleanup_repo.start_deleting(plan.order_id, approval={"mode": "agreement"}, artifact_paths=[], at=NOW)
    cleanup_repo.delete_manager_records(
        plan,
        task_ids=[],
        turn_task_ids=["conv_partial_t1", "conv_partial_t2", "conv_dragged_t1"],
    )

    # 1. Zero occurrences of BOTH deleted markers across EVERY column of EVERY dream_* table!
    assert _scan_all_dream_tables_for_marker(repo, "xylophone_secret_marker") == []
    assert _scan_all_dream_tables_for_marker(repo, "quartz_dragged_marker") == []

    # 2. Surviving turn 3 of conv_partial had its consolidation mark cleared so it will re-consolidate cleanly.
    surviving_turns = conv_repo.get_conversation_turns(conversation_id="conv_partial")
    assert len(surviving_turns) == 1
    assert surviving_turns[0]["turn_index"] == 3
    assert surviving_turns[0]["dream_consolidated_at_utc"] is None
    assert surviving_turns[0]["dream_episode_id"] is None

    # 3. Topic rebuilt strictly from intact conv_intact episode, with stale embedding cleared and intact cue preserved.
    rebuilt = repo.get_topic(team_id=TEAM, owner_scope_key=ALICE, topic_id=res_intact.topic_id)
    assert rebuilt is not None
    assert rebuilt.title == "Billing Architecture"
    assert rebuilt.card_embedding is None
    assert rebuilt.needs_resynthesis is True
    surviving_cues = [c.cue_word for c in repo.list_cues(team_id=TEAM, owner_scope_key=ALICE, topic_id=res_intact.topic_id)]
    assert surviving_cues == ["invoicing"]

    # 4. dream_index_version bumped and Layer-2 snapshot on conv_active_l2 invalidated.
    ver_after = repo.get_index_version(team_id=TEAM, owner_scope_key=ALICE)
    assert ver_after is not None and ver_after.version > ver_before.version
    l2_epoch = conv_repo.get_latest_context_epoch("conv_active_l2")
    assert l2_epoch is not None and l2_epoch["rebake_required"] is True


def test_person_departure_hold_restore_purge_zero_residual_rows(
    storage_settings: StorageSettings,
    tmp_path: Path,
) -> None:
    repo = create_dream_topic_repository(storage_settings)
    dep_repo = PersonDepartureRepository(storage_settings)

    # Seed Alice and Bob across all 7 live dream_* tables.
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
    alice_ep = repo.attach_episode(
        team_id=TEAM,
        owner_scope_key=ALICE,
        topic_id=alice_t1.topic_id,
        conversation_id="conv_a1",
        turn_indices=[1, 3],
        episode_title="Alice Roadmap",
        episode_summary="Planned Q4 launch.",
        decisions=[DreamDecisionMutation(decision_key="launch", decision_text="Ship in Oct", source_conversation_id="conv_a1", source_turn_index=1)],
        cues=[DreamCueInput(cue_word="roadmap_cue", origin="confirmed", source_conversation_id="conv_a1", source_turn_index=3)],
    )
    repo.add_edge(team_id=TEAM, owner_scope_key=ALICE, src_topic_id=alice_t1.topic_id, dst_topic_id=alice_t2.topic_id, relation="depends_on")
    repo.upsert_tag_alias(
        team_id=TEAM,
        owner_scope_key=ALICE,
        alias_tag="q4-plan",
        canonical_tag="roadmap",
        topic_id=alice_t1.topic_id,
        episode_id=alice_ep.episode_id,
    )
    bob_t1 = repo.create_topic(team_id=TEAM, owner_scope_key=BOB, title="Bob Private Topic", tags=("bob",))
    old_alice_ver = repo.get_index_version(team_id=TEAM, owner_scope_key=ALICE)
    assert old_alice_ver is not None

    # Hold Alice: zero live rows for Alice, held rows > 0, Bob untouched.
    dep_repo.hold_person_records(TEAM, ALICE, at=NOW)
    alice_held_counts = _count_rows_for_owner(repo, ALICE)
    for live_tbl in ALL_DREAM_TABLES[:-1]:
        assert alice_held_counts[live_tbl] == 0, f"{live_tbl} still had live rows during hold"
    assert alice_held_counts["dream_topic_held_rows"] > 0
    assert repo.get_topic(team_id=TEAM, owner_scope_key=BOB, topic_id=bob_t1.topic_id) is not None

    # Restore Alice: every table restored including exact card_embedding bytes, fresh generation_id.
    dep_repo.restore_person_records(TEAM, ALICE)
    restored_t1 = repo.get_topic(team_id=TEAM, owner_scope_key=ALICE, topic_id=alice_t1.topic_id)
    assert restored_t1 is not None
    assert restored_t1.card_embedding == b"\x0a\x14\x1e\x28"
    assert restored_t1.card_embedding_scale == pytest.approx(0.25)
    assert len(repo.list_cues(team_id=TEAM, owner_scope_key=ALICE, topic_id=alice_t1.topic_id)) == 1
    assert len(repo.list_decisions(team_id=TEAM, owner_scope_key=ALICE, topic_id=alice_t1.topic_id)) == 1
    assert _count_rows_for_owner(repo, ALICE)["dream_topic_held_rows"] == 0
    restored_ver = repo.get_index_version(team_id=TEAM, owner_scope_key=ALICE)
    assert restored_ver is not None
    assert restored_ver.generation_id != old_alice_ver.generation_id
    assert restored_ver.version > old_alice_ver.version

    # Hold again and permanently purge: ZERO residual rows in ALL 8 dream_* tables for Alice!
    dep_repo.hold_person_records(TEAM, ALICE, at=NOW + timedelta(days=1))
    dep_repo.delete_held_rows(TEAM, ALICE)
    post_purge = _count_rows_for_owner(repo, ALICE)
    assert all(count == 0 for count in post_purge.values()), f"Residual rows after purge: {post_purge}"
    assert repo.get_topic(team_id=TEAM, owner_scope_key=BOB, topic_id=bob_t1.topic_id) is not None

    # Recreating after purge assigns a brand-new generation_id (prevents cross-process ABA staleness).
    repo.create_topic(team_id=TEAM, owner_scope_key=ALICE, title="Alice Fresh Start")
    new_ver = repo.get_index_version(team_id=TEAM, owner_scope_key=ALICE)
    assert new_ver is not None
    assert new_ver.generation_id != restored_ver.generation_id
    assert new_ver.version == 1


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
            epoch_id = _seed_active_epoch_snapshot(
                pg_settings, art_dir, conversation_id=alice_conv, person=alice_id
            )
            # Attach an artifact reference to Alice's context epoch so prune_conversation_turns_for_cleanup_in_tx
            # acquires ARTIFACT_REPOSITORY_WRITE_LOCK_KEY inside delete_manager_records!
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
