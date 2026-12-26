"""Tests for custom_agents/dream_cue_learning.py and custom_agents/dream_recall_ranker.py."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import math
import os
from pathlib import Path
from typing import Iterator, Sequence
from uuid import uuid4

import pytest

from custom_agents.dream_cue_learning import (
    cosine_similarity_int8,
    dequantize_embedding_int8,
    harvest_word_cues,
    is_high_entropy_or_secret_like,
    l2_normalize,
    quantize_embedding_int8,
)
from custom_agents.dream_recall_ranker import (
    BAYESIAN_PRIOR_MEAN,
    BAYESIAN_PRIOR_STD,
    BAYESIAN_PRIOR_STRENGTH,
    BM25_FUSION_WEIGHT,
    DEFAULT_MAX_CACHED_OWNERS,
    DreamRecallRanker,
)
from storage.config import StorageSettings, resolve_storage_settings
from storage.conversation_repository import create_conversation_repository
from storage.dream_topic_repository import (
    DreamCueInput,
    DreamDecisionMutation,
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

TEAM = "team_dream_ranker"
ALICE = "alice_ranker"
BOB = "bob_ranker"
NOW = datetime(2026, 12, 20, 12, 0, 0, tzinfo=timezone.utc)


def _iso(offset_hours: float = 0.0) -> str:
    return (NOW + timedelta(hours=offset_hours)).isoformat()


@contextmanager
def _postgres_storage() -> Iterator[StorageSettings]:
    from psycopg.conninfo import make_conninfo
    from storage.postgres_connection import connect_postgres

    dsn = os.environ.get("LIVE_TEST_POSTGRES_DSN", "").strip()
    if not dsn:
        pytest.skip("LIVE_TEST_POSTGRES_DSN is required for SQLite-vs-PostgreSQL ranker parity test")
    schema = "dream_ranker_test_" + uuid4().hex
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


def _sqlite_settings(tmp_path: Path, name: str = "ranker.db") -> StorageSettings:
    return resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / name)}})


def _seed_turn(
    settings: StorageSettings,
    artifacts_dir: Path,
    *,
    person: str,
    conversation_id: str,
    text: str,
    offset_hours: float = -24.0,
) -> None:
    conv_repo = create_conversation_repository(settings, artifacts_dir=artifacts_dir)
    conv_repo.ensure_thread(
        conversation_id=conversation_id,
        team_id=TEAM,
        owner_agent_id="lead_1",
        owner_agent_name="TeamArchitect",
        requester_name=person,
        requester_id=person,
        root_task_id=f"{conversation_id}_t1",
        subject_preview=text[:80],
        owner_canonical_user_id=person,
    )
    tid = f"{conversation_id}_t1"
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
        problem_text=text,
        task_status="completed",
        owner_canonical_user_id=person,
    )
    conv_repo.update_turn_completion(
        task_id=tid,
        task_status="completed",
        final_answer_text="done",
        turn_summary_text="done",
    )
    ts = _iso(offset_hours)
    with conv_repo._connect() as conn:
        conn.begin_write()
        b = conv_repo._dialect.bind
        conn.execute(
            f"UPDATE conversation_task_links SET created_at = {b}, updated_at = {b} "
            f"WHERE conversation_id = {b} AND task_id = {b}",
            (ts, ts, conversation_id, tid),
        )
        conn.commit()


def _commit_topic(
    settings: StorageSettings,
    art_dir: Path,
    repo: DreamTopicRepository,
    *,
    owner: str,
    conv_id: str,
    title: str,
    summary: str,
    tags: Sequence[str] = (),
    decisions: Sequence[tuple[str, str]] = (),
    cues: Sequence[tuple[str, str, float]] = (),
    embedding_vec: Sequence[float] | None = None,
    external_content_tainted: bool = False,
) -> tuple[str, str]:
    _seed_turn(settings, art_dir, person=owner, conversation_id=conv_id, text=f"{title}: {summary}")
    kwargs: dict = {}
    if embedding_vec is not None:
        raw, scale, dim = quantize_embedding_int8(embedding_vec)
        ver = repo.get_index_version(team_id=TEAM, owner_scope_key=owner)
        kwargs["card_embedding"] = raw
        kwargs["card_embedding_scale"] = scale
        kwargs["card_embedding_dim"] = dim
        kwargs["expected_index_version"] = ver.token if ver is not None else ("", 0)
    res = repo.commit_episode_with_turn_guards(
        team_id=TEAM,
        owner_scope_key=owner,
        conversation_id=conv_id,
        turn_indices=[1],
        topic_id=None,
        create_title=title,
        episode_title=title,
        episode_summary=summary,
        tags=tags,
        external_content_tainted=external_content_tainted,
        taint_sources=("web_fetch",) if external_content_tainted else (),
        decisions=[
            DreamDecisionMutation(
                decision_key=dk,
                decision_text=dt,
                source_conversation_id=conv_id,
                source_turn_index=1,
            )
            for dk, dt in decisions
        ],
        cues=[
            DreamCueInput(
                cue_word=word,
                origin=origin,
                weight=weight,
                source_conversation_id=conv_id,
                source_turn_index=1,
            )
            for word, origin, weight in cues
        ],
        **kwargs,
    )
    assert res.committed and res.topic_id and res.episode_id
    return res.topic_id, res.episode_id


def _seed_corpus_12(settings: StorageSettings, art_dir: Path, repo: DreamTopicRepository) -> dict[str, str]:
    """Seed 12 realistic personal topics with embeddings, decisions, and cues."""

    specs = [
        ("Postgres Connection Pooling", "Tune pgbouncer idle connection limits for checkout latency.", ("postgres", "infra"), [("pool", "Max 8 idle connections")], [("pgbouncer", "confirmed", 1.5)], [0.95, 0.15, 0.05, 0.02]),
        ("Postgres Backup Retention", "Keep 30 daily wal-g snapshots in object storage.", ("postgres", "ops"), [("retention", "30 daily snapshots")], [("walg", "dream", 1.0)], [0.85, 0.25, 0.10, 0.05]),
        ("Billing Invoice Reconciliation", "Nightly ledger reconciliation with Stripe webhook replay.", ("billing", "finance"), [("currency", "Bill in USD")], [("stripe", "confirmed", 1.5)], [0.10, 0.92, 0.12, 0.04]),
        ("Billing Tax Compliance", "Calculate VAT for EU invoice lines automatically.", ("billing", "tax"), [], [("vatcalc", "dream", 1.0)], [0.12, 0.84, 0.20, 0.08]),
        ("Kubernetes Ingress Migration", "Move ingress controllers from nginx to envoy gateway.", ("k8s", "networking"), [("ingress", "Use Envoy Gateway")], [("envoy", "confirmed", 1.5)], [0.05, 0.12, 0.96, 0.10]),
        ("Kubernetes Pod Autoscaling", "Scale worker deployments based on queue depth metrics.", ("k8s", "scaling"), [], [("hpa", "dream", 1.0)], [0.08, 0.15, 0.88, 0.18]),
        ("OAuth Session Rotation", "Rotate Ed25519 JWT signing keys every 24 hours.", ("auth", "security"), [("jwt", "Ed25519 24h rotation")], [("ed25519", "confirmed", 1.5)], [0.04, 0.06, 0.14, 0.95]),
        ("OAuth Device Flow", "Support headless CLI login via device authorization grant.", ("auth", "cli"), [], [("deviceflow", "dream", 1.0)], [0.09, 0.08, 0.18, 0.87]),
        ("Observability Tracing Budget", "Sample 10 percent of spans in production OpenTelemetry collector.", ("otel", "observability"), [], [("opentelemetry", "dream", 1.0)], [0.35, 0.30, 0.65, 0.25]),
        ("Cache Eviction Policy", "Migrate session cache from Redis to Valkey with LFU eviction.", ("cache", "infra"), [("engine", "Use Valkey")], [("valkey", "confirmed", 1.5)], [0.72, 0.14, 0.40, 0.18]),
        ("Search Indexing Pipeline", "Backfill lexical inverted index without downtime.", ("search", "data"), [], [("backfill", "dream", 1.0)], [0.55, 0.45, 0.35, 0.20]),
        ("Release Rollback Playbook", "Verify database schema downgrade safety before canary.", ("release", "ops"), [], [("canary", "dream", 1.0)], [0.40, 0.25, 0.50, 0.45]),
    ]
    topic_ids: dict[str, str] = {}
    for idx, (title, summary, tags, decs, cues, vec) in enumerate(specs, start=1):
        tid, _ = _commit_topic(
            settings,
            art_dir,
            repo,
            owner=ALICE,
            conv_id=f"conv_corp_{idx:02d}",
            title=title,
            summary=summary,
            tags=tags,
            decisions=decs,
            cues=cues,
            embedding_vec=vec,
        )
        topic_ids[title] = tid
    return topic_ids


def test_word_only_cue_harvesting_redacts_secrets_blocks_entropy_and_taint() -> None:
    """Verify word-only cues reject tainted text, secrets, URLs, emails, paths, and high-entropy IDs."""

    # Tainted text produces zero cues.
    assert (
        harvest_word_cues(
            "Revisit pgbouncer reconciliation architecture",
            source_conversation_id="conv_1",
            source_turn_index=1,
            external_content_tainted=True,
        )
        == ()
    )
    # Missing source turn attribution produces zero cues.
    assert harvest_word_cues("pgbouncer reconciliation", source_conversation_id="", source_turn_index=1) == ()
    assert harvest_word_cues("pgbouncer reconciliation", source_conversation_id="conv_1", source_turn_index=0) == ()

    noisy_text = (
        "Let's revisit pgbouncer reconciliation on postgresql-17 and valkey backfill! "
        "token=sk-proj-abc123XYZ9876543210 key ghp_A9zK4mP8qR2xT7wV3nB6 "
        "hash a8f9c2e1b4d7093a6e2f uuid 550e8400-e29b-41d4-a716-446655440000 "
        "email alice@example.com url https://secret.internal/vault/key "
        "path /etc/ssl/private.pem random_id q9x7m4k2p8v1z6n3 ZxQwErTyUiOpAsDfGhJk"
    )
    cues = harvest_word_cues(
        noisy_text,
        source_conversation_id="conv_1",
        source_turn_index=2,
        origin="confirmed",
        existing_topic_tokens={"valkey"},
    )
    words = {c.cue_word for c in cues}
    assert "pgbouncer" in words
    assert "reconciliation" in words
    assert "postgresql-17" in words
    assert "backfill" in words
    # Already-known topic vocabulary excluded so confirmed cues capture new user words.
    assert "valkey" not in words
    # Zero secrets, URLs, emails, paths, hashes, or high-entropy tokens survive.
    for w in words:
        assert " " not in w
        assert not is_high_entropy_or_secret_like(w)
        assert not w.startswith(("sk-", "ghp_"))
        assert "example" not in w and "secret" not in w and "private" not in w
        assert w not in {"q9x7m4k2p8v1z6n3", "zxqwertyuiopasdfghjk", "a8f9c2e1b4d7093a6e2f"}
    for cue in cues:
        assert cue.origin == "confirmed"
        assert cue.source_conversation_id == "conv_1"
        assert cue.source_turn_index == 2


def test_int8_quantization_round_trip_and_cosine_accuracy() -> None:
    vec = [0.8, -0.4, 0.3, 0.2, -0.1, 0.5, -0.25, 0.6]
    raw, scale, dim = quantize_embedding_int8(vec)
    assert len(raw) == 8 and dim == 8 and scale > 0.0
    deq = dequantize_embedding_int8(raw, scale, dim)
    assert len(deq) == 8
    unit = l2_normalize(vec)
    assert cosine_similarity_int8(unit, raw, scale, dim) > 0.999
    assert cosine_similarity_int8([-x for x in unit], raw, scale, dim) < -0.999


@pytest.mark.live
@pytest.mark.postgres
def test_ranker_identical_top10_across_sqlite_and_postgres(tmp_path: Path) -> None:
    """SQLite 3 and real PostgreSQL 17 must produce 100% identical Top-10 rankings and scores."""

    sqlite_cfg = _sqlite_settings(tmp_path, "parity_sqlite.db")
    sqlite_art = tmp_path / "art_sq"
    pg_art = tmp_path / "art_pg"

    with _postgres_storage() as pg_cfg:
        sq_repo = create_dream_topic_repository(sqlite_cfg)
        pg_repo = create_dream_topic_repository(pg_cfg)
        _seed_corpus_12(sqlite_cfg, sqlite_art, sq_repo)
        _seed_corpus_12(pg_cfg, pg_art, pg_repo)

        sq_ranker = DreamRecallRanker(sq_repo)
        pg_ranker = DreamRecallRanker(pg_repo)

        queries = [
            ("pgbouncer postgres idle connection pool", [0.92, 0.12, 0.08, 0.04]),
            ("stripe invoice billing reconciliation", [0.10, 0.90, 0.15, 0.05]),
            ("envoy kubernetes ingress scaling", [0.06, 0.10, 0.94, 0.12]),
            ("valkey cache backfill canary", None),
        ]
        for query, q_vec in queries:
            r_sq = sq_ranker.rank(team_id=TEAM, owner_scope_key=ALICE, query=query, limit=10, query_embedding=q_vec)
            r_pg = pg_ranker.rank(team_id=TEAM, owner_scope_key=ALICE, query=query, limit=10, query_embedding=q_vec)
            assert r_sq.mode == r_pg.mode
            assert len(r_sq.candidates) == len(r_pg.candidates) > 0
            if q_vec is not None:
                assert len(r_sq.candidates) == 10
            sq_proj = [
                (
                    c.topic.slug,
                    round(c.score, 12),
                    round(c.bm25_score, 12),
                    round(c.cosine_score, 12) if c.cosine_score is not None else None,
                    c.matched_cues,
                )
                for c in r_sq.candidates
            ]
            pg_proj = [
                (
                    c.topic.slug,
                    round(c.score, 12),
                    round(c.bm25_score, 12),
                    round(c.cosine_score, 12) if c.cosine_score is not None else None,
                    c.matched_cues,
                )
                for c in r_pg.candidates
            ]
            assert sq_proj == pg_proj, f"SQLite vs PostgreSQL ranking diverged for {query!r}"


def test_ranker_version_invalidation_aba_generation_guard_and_32_owner_lru(tmp_path: Path) -> None:
    """Verify (generation_id, version) invalidation, cross-process ABA safety, immediate eviction, and 32-owner LRU."""

    settings = _sqlite_settings(tmp_path, "lru_aba.db")
    art_dir = tmp_path / "art"
    repo = create_dream_topic_repository(settings)
    dep_repo = PersonDepartureRepository(settings)
    ranker_a = DreamRecallRanker(repo, max_cached_owners=DEFAULT_MAX_CACHED_OWNERS)
    ranker_b = DreamRecallRanker(repo, max_cached_owners=DEFAULT_MAX_CACHED_OWNERS)

    # Personal scope enforced fail-closed.
    with pytest.raises(DreamScopeError):
        ranker_a.rank(team_id=TEAM, owner_scope_key=ALICE, query="postgres", scope_kind="team")
    with pytest.raises(DreamScopeError):
        ranker_a.rank(team_id=TEAM, owner_scope_key="", query="postgres")

    _commit_topic(
        settings,
        art_dir,
        repo,
        owner=ALICE,
        conv_id="conv_a_orig",
        title="Original Alpha Topic",
        summary="Alpha original content about aurora.",
        tags=("aurora",),
    )
    _commit_topic(
        settings,
        art_dir,
        repo,
        owner=BOB,
        conv_id="conv_bob",
        title="Bob Private Topic",
        summary="Bob exclusive aurora secret.",
        tags=("aurora",),
    )

    first = ranker_a.rank(team_id=TEAM, owner_scope_key=ALICE, query="aurora")
    assert first.cache_hit is False
    assert [c.topic.title for c in first.candidates] == ["Original Alpha Topic"]
    second = ranker_a.rank(team_id=TEAM, owner_scope_key=ALICE, query="aurora")
    assert second.cache_hit is True
    # Owner isolation: Bob only sees Bob's topic.
    bob_res = ranker_a.rank(team_id=TEAM, owner_scope_key=BOB, query="aurora")
    assert [c.topic.title for c in bob_res.candidates] == ["Bob Private Topic"]

    # Departure hold deletes dream_index_version -> ranker_a immediately evicts Alice and returns empty.
    ver_before = repo.get_index_version(team_id=TEAM, owner_scope_key=ALICE)
    assert ver_before is not None and ver_before.version == 1
    dep_repo.hold_person_records(TEAM, ALICE, at=NOW)
    held_res = ranker_a.rank(team_id=TEAM, owner_scope_key=ALICE, query="aurora")
    assert held_res.candidates == ()
    assert (TEAM, "personal", ALICE) not in ranker_a.cached_owners

    # Cross-process ABA test: warm ranker_b BEFORE purge, then purge and recreate Alice at numeric version=1
    # with a brand-new generation_id!
    dep_repo.restore_person_records(TEAM, ALICE)
    warm_b = ranker_b.rank(team_id=TEAM, owner_scope_key=ALICE, query="aurora")
    assert [c.topic.title for c in warm_b.candidates] == ["Original Alpha Topic"]
    gen_old = warm_b.index_version[0]

    dep_repo.hold_person_records(TEAM, ALICE, at=NOW + timedelta(days=1))
    dep_repo.delete_held_rows(TEAM, ALICE)
    _commit_topic(
        settings,
        art_dir,
        repo,
        owner=ALICE,
        conv_id="conv_a_fresh",
        title="Fresh Post-Return Topic",
        summary="Brand new aurora topic after return.",
        tags=("aurora",),
    )
    ver_fresh = repo.get_index_version(team_id=TEAM, owner_scope_key=ALICE)
    assert ver_fresh is not None and ver_fresh.version == 1 and ver_fresh.generation_id != gen_old

    # ranker_b detects generation_id change despite identical numeric version=1 and reloads cleanly!
    post_return = ranker_b.rank(team_id=TEAM, owner_scope_key=ALICE, query="aurora")
    assert post_return.cache_hit is False
    assert [c.topic.title for c in post_return.candidates] == ["Fresh Post-Return Topic"]

    # Explicit immediate eviction.
    assert ranker_b.evict_owner(team_id=TEAM, owner_scope_key=ALICE) is True
    assert ranker_b.evict_owner(team_id=TEAM, owner_scope_key=ALICE) is False

    # Bounded 32-owner LRU eviction check.
    lru_ranker = DreamRecallRanker(repo, max_cached_owners=32)
    for idx in range(35):
        owner = f"owner_{idx:02d}"
        _commit_topic(
            settings,
            art_dir,
            repo,
            owner=owner,
            conv_id=f"conv_lru_{idx:02d}",
            title=f"Topic {idx}",
            summary=f"Content for nebula {idx}.",
        )
        lru_ranker.rank(team_id=TEAM, owner_scope_key=owner, query="nebula")
        assert lru_ranker.cached_owner_count <= 32
    assert lru_ranker.cached_owner_count == 32
    cached_ids = [k[2] for k in lru_ranker.cached_owners]
    assert "owner_00" not in cached_ids
    assert "owner_01" not in cached_ids
    assert "owner_02" not in cached_ids
    assert "owner_03" in cached_ids and "owner_34" in cached_ids

    # Touching owner_03 promotes it to MRU so adding owner_35 evicts owner_04 instead.
    lru_ranker.rank(team_id=TEAM, owner_scope_key="owner_03", query="nebula")
    _commit_topic(
        settings,
        art_dir,
        repo,
        owner="owner_35",
        conv_id="conv_lru_35",
        title="Topic 35",
        summary="Content for nebula 35.",
    )
    lru_ranker.rank(team_id=TEAM, owner_scope_key="owner_35", query="nebula")
    cached_after = [k[2] for k in lru_ranker.cached_owners]
    assert "owner_03" in cached_after
    assert "owner_04" not in cached_after


def test_bayesian_small_n_shrinkage_score_fusion_and_lexical_fallback(tmp_path: Path) -> None:
    """Verify exact z_shrunk(cosine) + 0.055 * BM25 formula, small-N stability, and lexical-only fallback."""

    settings = _sqlite_settings(tmp_path, "fusion.db")
    art_dir = tmp_path / "art"
    repo = create_dream_topic_repository(settings)

    # N=1 must never divide by zero.
    t1, _ = _commit_topic(
        settings,
        art_dir,
        repo,
        owner=ALICE,
        conv_id="conv_f1",
        title="Topic One",
        summary="Alpha notes about billing invoice reconciliation.",
        embedding_vec=[0.01, 0.99995, 0.0, 0.0],
    )
    ranker = DreamRecallRanker(repo)
    q_vec = [1.0, 0.0, 0.0, 0.0]
    res_n1 = ranker.rank(team_id=TEAM, owner_scope_key=ALICE, query="billing invoice", query_embedding=q_vec)
    assert res_n1.mode == "hybrid" and len(res_n1.candidates) == 1
    assert math.isfinite(res_n1.candidates[0].score)

    # N=2 small-N corpus with near-identical weak cosines [0.01, 0.02]: Bayesian shrinkage prevents [-1, +1] blowup.
    t2, _ = _commit_topic(
        settings,
        art_dir,
        repo,
        owner=ALICE,
        conv_id="conv_f2",
        title="Topic Two",
        summary="Unrelated beta notes about deploy.",
        embedding_vec=[0.02, 0.9998, 0.0, 0.0],
    )
    res_small = ranker.rank(
        team_id=TEAM, owner_scope_key=ALICE, query="billing invoice reconciliation", query_embedding=q_vec
    )
    assert res_small.mode == "hybrid"
    assert len(res_small.candidates) == 2
    by_id = {c.topic.topic_id: c for c in res_small.candidates}
    # Verify shrunk z-scores stay small (magnitude < 0.2, NOT naive +-1.0) and exact fusion formula holds!
    for c in res_small.candidates:
        assert c.cosine_score is not None and c.z_shrunk_cosine is not None
        assert abs(c.z_shrunk_cosine) < 0.2
        assert c.score == pytest.approx(c.z_shrunk_cosine + BM25_FUSION_WEIGHT * c.bm25_score, abs=1e-12)
    # Exact manual check of Bayesian shrinkage on the two cosines:
    cos_vals = [by_id[t1].cosine_score, by_id[t2].cosine_score]
    mu_hat = sum(cos_vals) / 2.0
    var_hat = sum((v - mu_hat) ** 2 for v in cos_vals) / 2.0
    mu_s = (2.0 * mu_hat + BAYESIAN_PRIOR_STRENGTH * BAYESIAN_PRIOR_MEAN) / (2.0 + BAYESIAN_PRIOR_STRENGTH)
    std_s = math.sqrt(
        (2.0 * var_hat + BAYESIAN_PRIOR_STRENGTH * (BAYESIAN_PRIOR_STD ** 2)) / (2.0 + BAYESIAN_PRIOR_STRENGTH)
    )
    assert by_id[t1].z_shrunk_cosine == pytest.approx((by_id[t1].cosine_score - mu_s) / std_s, abs=1e-12)
    # Because small-N cosine noise was shrunk, the real BM25 lexical match ("billing") wins Topic One cleanly!
    assert res_small.candidates[0].topic.topic_id == t1

    # Lexical-only fallback when query_embedding is None.
    res_lex = ranker.rank(team_id=TEAM, owner_scope_key=ALICE, query="billing")
    assert res_lex.mode == "lexical_only"
    assert [c.topic.topic_id for c in res_lex.candidates] == [t1]
    assert res_lex.candidates[0].cosine_score is None
    assert res_lex.candidates[0].score == pytest.approx(res_lex.candidates[0].bm25_score, abs=1e-12)

    # Broken embedding provider degrades gracefully to lexical-only BM25 without raising.
    class _FailingProvider:
        def embed_query(self, text: str) -> Sequence[float]:
            raise RuntimeError("embedding service offline")

    fallback_ranker = DreamRecallRanker(repo, embedding_provider=_FailingProvider())
    res_fallback = fallback_ranker.rank(team_id=TEAM, owner_scope_key=ALICE, query="deploy")
    assert res_fallback.mode == "lexical_only"
    assert [c.topic.topic_id for c in res_fallback.candidates] == [t2]


def test_active_topic_suppression_guard_zero_static_cutoff_and_exact_score_restoration(tmp_path: Path) -> None:
    """Verify Active-Topic Suppression (including merged IDs), no static score cutoff, and exact score restoration after cleanup."""

    settings = _sqlite_settings(tmp_path, "guard_restore.db")
    art_dir = tmp_path / "art"
    repo = create_dream_topic_repository(settings)

    t_active_old, _ = _commit_topic(
        settings,
        art_dir,
        repo,
        owner=ALICE,
        conv_id="conv_m1",
        title="Postgres Cluster Old",
        summary="Legacy postgres cluster tuning.",
        embedding_vec=[0.95, 0.05, 0.0, 0.0],
    )
    t_active_canon, _ = _commit_topic(
        settings,
        art_dir,
        repo,
        owner=ALICE,
        conv_id="conv_m2",
        title="Postgres Cluster",
        summary="Current postgres cluster tuning.",
        embedding_vec=[0.96, 0.04, 0.0, 0.0],
    )
    repo.merge_topics(
        team_id=TEAM,
        owner_scope_key=ALICE,
        source_topic_id=t_active_old,
        target_topic_id=t_active_canon,
    )
    t_secondary, ep_sec = _commit_topic(
        settings,
        art_dir,
        repo,
        owner=ALICE,
        conv_id="conv_sec",
        title="Monitoring Alerts",
        summary=" ".join(["telemetry"] * 60) + " postgres",  # Long doc -> intentionally tiny BM25 score
        embedding_vec=[-0.20, 0.98, 0.0, 0.0],
    )

    ranker = DreamRecallRanker(repo)

    # Active-Topic Suppression Guard suppresses canonical topic even when caller passes the OLD merged topic ID!
    suppressed_res = ranker.rank(
        team_id=TEAM,
        owner_scope_key=ALICE,
        query="postgres",
        active_topic_ids=[t_active_old],
        query_embedding=[1.0, 0.0, 0.0, 0.0],
    )
    assert t_active_canon in suppressed_res.suppressed_topic_ids
    assert [c.topic.topic_id for c in suppressed_res.candidates] == [t_secondary]
    # Zero static emit cutoff: even with negative cosine (-0.20) and tiny BM25, t_secondary is STILL emitted!
    assert suppressed_res.candidates[0].cosine_score is not None and suppressed_res.candidates[0].cosine_score < 0.0

    # Exact score restoration after episode deletion:
    # 1. Baseline query on "postgres" AND "kestrel" BEFORE adding the second episode.
    base_pg = ranker.rank(team_id=TEAM, owner_scope_key=ALICE, query="postgres", active_topic_ids=[t_active_canon])
    base_kestrel = ranker.rank(team_id=TEAM, owner_scope_key=ALICE, query="kestrel")
    assert len(base_pg.candidates) == 1
    baseline_pg_score = base_pg.candidates[0].score
    assert base_kestrel.candidates == ()

    # 2. Commit a revival episode adding confirmed cue "kestrel" to t_secondary.
    _seed_turn(
        settings,
        art_dir,
        person=ALICE,
        conversation_id="conv_kestrel_revival",
        text="Check kestrel alert thresholds.",
        offset_hours=-12.0,
    )
    rev_cues = harvest_word_cues(
        "Check kestrel alert thresholds.",
        source_conversation_id="conv_kestrel_revival",
        source_turn_index=1,
        origin="confirmed",
    )
    assert any(c.cue_word == "kestrel" for c in rev_cues)
    r_rev = repo.commit_episode_with_turn_guards(
        team_id=TEAM,
        owner_scope_key=ALICE,
        conversation_id="conv_kestrel_revival",
        turn_indices=[1],
        topic_id=t_secondary,
        episode_title="Monitoring Alerts",
        episode_summary="Checked kestrel thresholds.",
        cues=rev_cues,
    )
    assert r_rev.committed

    boosted = ranker.rank(team_id=TEAM, owner_scope_key=ALICE, query="kestrel")
    assert [c.topic.topic_id for c in boosted.candidates] == [t_secondary]
    assert "kestrel" in boosted.candidates[0].matched_cues
    assert boosted.candidates[0].score > 0.0

    # 3. Clean up the revival conversation -> cue erased, version bumped, scores restored EXACTLY to baseline!
    cleanup_repo = HistoryCleanupRepository(settings)
    sel, _ = select_conversation_turns(
        cleanup_repo.person_turns(ALICE, ["conv_kestrel_revival"]),
        limit_at=_iso(1),
        selected_at=_iso(1),
        excluded=("other",),
    )
    plan = HistoryCleanupPlanV1(
        order_id=f"ord_{uuid4().hex[:8]}",
        team_id=TEAM,
        person_id=ALICE,
        actor_agent_id="lead_1",
        actor_agent_type="TeamArchitect",
        source_task_id="src_clean",
        authority_mode="agreement",
        what="conversations",
        created_at=_iso(0),
        expires_at=_iso(24),
        selected_at=_iso(1),
        conversations=tuple(sel),
    )
    cleanup_repo.save_plan(plan, at=NOW)
    cleanup_repo.start_deleting(plan.order_id, approval={"mode": "agreement"}, artifact_paths=[], at=NOW)
    cleanup_repo.delete_manager_records(plan, task_ids=[], turn_task_ids=["conv_kestrel_revival_t1"])

    restored_kestrel = ranker.rank(team_id=TEAM, owner_scope_key=ALICE, query="kestrel")
    assert restored_kestrel.candidates == ()
    restored_pg = ranker.rank(team_id=TEAM, owner_scope_key=ALICE, query="postgres", active_topic_ids=[t_active_canon])
    assert len(restored_pg.candidates) == 1
    assert restored_pg.candidates[0].score == pytest.approx(baseline_pg_score, abs=1e-12)


def test_cue_harvesting_blocks_secret_fragments_phrases_and_ranks_by_rarity(tmp_path: Path) -> None:
    """Verify whole-chunk secret filtering, secret-phrase stripping, slash-word preservation, and rarity ranking."""

    # AWS-style secret with '/' and '+' must be dropped whole (zero leaked pieces).
    aws_cues = {
        c.cue_word
        for c in harvest_word_cues(
            "use wJalrXUtnFEMI/K7MDENG+bPxRfiCYzzQm for the bucket",
            source_conversation_id="conv_s1",
            source_turn_index=1,
        )
    }
    assert aws_cues == {"bucket"}

    # Dotted JWT-style token must be dropped whole (zero leaked segments).
    jwt_cues = {
        c.cue_word
        for c in harvest_word_cues(
            "check eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c on ingress",
            source_conversation_id="conv_s2",
            source_turn_index=1,
        )
    }
    assert jwt_cues == {"ingress"}

    # Secret phrasings across all common forms AND across line breaks drop both swordfish and hunter2xy completely.
    for idx, phrase in enumerate(
        (
            "the pass phrase is hunter2xy for bastion",
            "my password is: hunter2xy on bastion",
            "password is now hunter2xy for bastion",
            "password was changed to hunter2xy on bastion",
            "the password for bastion is hunter2xy",
            "the password for the bastion is swordfish",
            "the password should be swordfish",
            "password hunter2xy bastion",
            "password:\nswordfish",
            "password:\nhunter2xy",
            "token=\nabcdwxyz",
            "my password is\nswordfish",
            "api_key:\n  swordfish99",
        ),
        start=1,
    ):
        words = {
            c.cue_word
            for c in harvest_word_cues(
                phrase,
                source_conversation_id=f"conv_pw_{idx}",
                source_turn_index=1,
            )
        }
        assert words.isdisjoint({"hunter2xy", "swordfish", "swordfish99", "abcdwxyz"}), (
            f"Leaked credential value in phrasing: {phrase!r} -> {words}"
        )

    # Ordinary slash-separated words ('nginx/envoy', 'Kubernetes/Terraform', 'PostgreSQL/MySQL') keep all words cleanly.
    slash_cues = {
        c.cue_word
        for c in harvest_word_cues(
            "migrate nginx/envoy gateway and Kubernetes/Terraform stack with PostgreSQL/MySQL",
            source_conversation_id="conv_s4",
            source_turn_index=1,
        )
    }
    assert {"nginx", "envoy", "gateway", "kubernetes", "terraform", "postgresql", "mysql"}.issubset(slash_cues)

    # Non-Latin Cyrillic words are preserved cleanly.
    ru_cues = {
        c.cue_word
        for c in harvest_word_cues(
            "нужно проверить репликацию pgbouncer",
            source_conversation_id="conv_s5",
            source_turn_index=1,
        )
    }
    assert {"репликацию", "pgbouncer"}.issubset(ru_cues)

    # Rarity filtering: ordinary prose sentences keep distinctive rare words ('kestrel', 'pgbouncer', 'valkey')
    # instead of filling slots with long common words.
    sent1_cues = {
        c.cue_word
        for c in harvest_word_cues(
            "We should definitely understand everything customers reported about complicated reconciliation "
            "and investigate kestrel and pgbouncer",
            source_conversation_id="conv_r1",
            source_turn_index=1,
        )
    }
    assert "kestrel" in sent1_cues
    assert "pgbouncer" in sent1_cues
    assert sent1_cues.isdisjoint({"definitely", "everything", "understand", "customers", "investigate", "complicated"})

    sent2_cues = [
        c.cue_word
        for c in harvest_word_cues(
            "Everybody immediately needs better understanding of valkey",
            source_conversation_id="conv_r2",
            source_turn_index=1,
        )
    ]
    assert "valkey" in sent2_cues
    assert len(sent2_cues) < 8
    assert set(sent2_cues).isdisjoint({"everybody", "immediately", "understanding"})

    # Owner document-frequency ranking: a rare 6-char word (df=0) beats a longer frequent word (df=4).
    settings = _sqlite_settings(tmp_path, "rarity_df.db")
    art_dir = tmp_path / "art_r"
    repo = create_dream_topic_repository(settings)
    for i in range(4):
        _commit_topic(
            settings,
            art_dir,
            repo,
            owner=ALICE,
            conv_id=f"conv_df_{i}",
            title=f"Microservice {i}",
            summary="Observability telemetry pipeline.",
        )
    ranker = DreamRecallRanker(repo)
    df = ranker.get_owner_term_doc_freq(team_id=TEAM, owner_scope_key=ALICE)
    assert df.get("observability", 0) == 4
    ranked_cues = [
        c.cue_word
        for c in harvest_word_cues(
            "observability telemetry kestrel",
            source_conversation_id="conv_r3",
            source_turn_index=1,
            owner_term_doc_freq=df,
            max_cues=1,
        )
    ]
    assert ranked_cues == ["kestrel"]


def test_purged_person_evicted_from_ranker_cache_when_another_person_ranks(tmp_path: Path) -> None:
    """When Alice is purged, ranking for Bob immediately sweeps Alice's stale entry from RAM."""

    settings = _sqlite_settings(tmp_path, "sweep_evict.db")
    art_dir = tmp_path / "art_sw"
    repo = create_dream_topic_repository(settings)
    dep_repo = PersonDepartureRepository(settings)

    _commit_topic(
        settings,
        art_dir,
        repo,
        owner=ALICE,
        conv_id="conv_sw_alice",
        title="Alice Secret Project",
        summary="Confidential project_cobalt notes.",
    )
    _commit_topic(
        settings,
        art_dir,
        repo,
        owner=BOB,
        conv_id="conv_sw_bob",
        title="Bob Public Notes",
        summary="Regular team standup notes.",
    )
    ranker = DreamRecallRanker(repo)
    ranker.rank(team_id=TEAM, owner_scope_key=ALICE, query="cobalt")
    ranker.rank(team_id=TEAM, owner_scope_key=BOB, query="standup")
    assert (TEAM, "personal", ALICE) in ranker.cached_owners
    assert (TEAM, "personal", BOB) in ranker.cached_owners

    # Hold and purge Alice; Alice never queries again.
    dep_repo.hold_person_records(TEAM, ALICE, at=NOW)
    dep_repo.delete_held_rows(TEAM, ALICE)

    # Bob ranks (even with Bob's own entry already warm) -> single batched version check evicts Alice!
    bob_res = ranker.rank(team_id=TEAM, owner_scope_key=BOB, query="standup")
    assert len(bob_res.candidates) == 1
    assert (TEAM, "personal", ALICE) not in ranker.cached_owners


@pytest.mark.parametrize(
    "backend",
    [
        "sqlite",
        pytest.param("postgres", marks=[pytest.mark.live, pytest.mark.postgres]),
    ],
)
def test_non_latin_ranking_mixed_embedding_fallback_and_decision_score_restoration(
    backend: str,
    tmp_path: Path,
) -> None:
    """Verify non-Latin ranking, unembedded-topic lexical fallback, and exact score restoration with active decisions on both DBs."""

    ctx = (
        contextmanager(lambda: (yield _sqlite_settings(tmp_path, "combo_sq.db")))()
        if backend == "sqlite"
        else _postgres_storage()
    )
    art_dir = tmp_path / f"art_{backend}"

    with ctx as settings:
        repo = create_dream_topic_repository(settings)
        ranker = DreamRecallRanker(repo)

        # 1. Non-Latin ranking (Cyrillic + Chinese).
        ru_db_id, _ = _commit_topic(
            settings,
            art_dir,
            repo,
            owner="nonlatin_user",
            conv_id="conv_nl_ru1",
            title="Миграция базы данных",
            summary="Настройка репликации Postgres в кластере.",
        )
        _commit_topic(
            settings,
            art_dir,
            repo,
            owner="nonlatin_user",
            conv_id="conv_nl_ru2",
            title="Планы на отпуск",
            summary="Поездка на море в августе.",
        )
        zh_db_id, _ = _commit_topic(
            settings,
            art_dir,
            repo,
            owner="nonlatin_user",
            conv_id="conv_nl_zh1",
            title="数据库迁移方案",
            summary="主从复制与备份恢复演练",
        )
        _commit_topic(
            settings,
            art_dir,
            repo,
            owner="nonlatin_user",
            conv_id="conv_nl_zh2",
            title="夏季假期计划",
            summary="预订机票与酒店安排",
        )
        res_ru = ranker.rank(team_id=TEAM, owner_scope_key="nonlatin_user", query="миграция базы данных")
        assert res_ru.candidates and res_ru.candidates[0].topic.topic_id == ru_db_id
        res_zh = ranker.rank(team_id=TEAM, owner_scope_key="nonlatin_user", query="数据库迁移")
        assert res_zh.candidates and res_zh.candidates[0].topic.topic_id == zh_db_id

        # 1b. Hindi combining-mark exact-title search ('डेटाबेस') and Thai pair ('ปี' vs 'ปู').
        hi_db_id, _ = _commit_topic(
            settings,
            art_dir,
            repo,
            owner="nonlatin_user",
            conv_id="conv_nl_hi_db",
            title="डेटाबेस",
            summary="प्रोडक्शन क्लस्टर सेटअप",
        )
        th_year_id, _ = _commit_topic(
            settings,
            art_dir,
            repo,
            owner="nonlatin_user",
            conv_id="conv_nl_th_year",
            title="ปี",
            summary="วางแผนงบประมาณ",
        )
        th_crab_id, _ = _commit_topic(
            settings,
            art_dir,
            repo,
            owner="nonlatin_user",
            conv_id="conv_nl_th_crab",
            title="ปู",
            summary="สูตรอาหารทะเล",
        )
        res_hi = ranker.rank(team_id=TEAM, owner_scope_key="nonlatin_user", query="डेटाबेस")
        assert res_hi.candidates and res_hi.candidates[0].topic.topic_id == hi_db_id
        res_th_year = ranker.rank(team_id=TEAM, owner_scope_key="nonlatin_user", query="ปี")
        assert [c.topic.topic_id for c in res_th_year.candidates] == [th_year_id]
        res_th_crab = ranker.rank(team_id=TEAM, owner_scope_key="nonlatin_user", query="ปู")
        assert [c.topic.topic_id for c in res_th_crab.candidates] == [th_crab_id]

        # 1c. Harvest, commit, and rank learned Chinese and Korean cues end-to-end!
        zh_cue_topic_id, _ = _commit_topic(
            settings,
            art_dir,
            repo,
            owner="cjk_cue_user",
            conv_id="conv_cjk_base",
            title="Storage Operations",
            summary="General cluster maintenance.",
        )
        _seed_turn(
            settings,
            art_dir,
            person="cjk_cue_user",
            conversation_id="conv_cjk_zh_cue",
            text="数据库迁移",
            offset_hours=-10.0,
        )
        zh_cues = harvest_word_cues("数据库迁移", source_conversation_id="conv_cjk_zh_cue", source_turn_index=1)
        assert zh_cues
        r_zh_c = repo.commit_episode_with_turn_guards(
            team_id=TEAM,
            owner_scope_key="cjk_cue_user",
            conversation_id="conv_cjk_zh_cue",
            turn_indices=[1],
            topic_id=zh_cue_topic_id,
            episode_summary="zh cue revival",
            cues=zh_cues,
        )
        assert r_zh_c.committed
        zh_hit = ranker.rank(team_id=TEAM, owner_scope_key="cjk_cue_user", query="数据库迁移")
        assert zh_hit.candidates and zh_hit.candidates[0].topic.topic_id == zh_cue_topic_id
        assert "数据库迁移" in zh_hit.candidates[0].matched_cues

        _seed_turn(
            settings,
            art_dir,
            person="cjk_cue_user",
            conversation_id="conv_cjk_ko_cue",
            text="데이터베이스",
            offset_hours=-8.0,
        )
        ko_cues = harvest_word_cues("데이터베이스", source_conversation_id="conv_cjk_ko_cue", source_turn_index=1)
        assert ko_cues
        r_ko_c = repo.commit_episode_with_turn_guards(
            team_id=TEAM,
            owner_scope_key="cjk_cue_user",
            conversation_id="conv_cjk_ko_cue",
            turn_indices=[1],
            topic_id=zh_cue_topic_id,
            episode_summary="ko cue revival",
            cues=ko_cues,
        )
        assert r_ko_c.committed
        ko_hit = ranker.rank(team_id=TEAM, owner_scope_key="cjk_cue_user", query="데이터베이스")
        assert ko_hit.candidates and ko_hit.candidates[0].topic.topic_id == zh_cue_topic_id
        assert "데이터베이스" in ko_hit.candidates[0].matched_cues

        # 2. Mixed embedded + unembedded topics fall back cleanly to lexical_only so exact lexical match ranks #1.
        mixed_owner = "mixed_emb_user"
        for i in range(6):
            _commit_topic(
                settings,
                art_dir,
                repo,
                owner=mixed_owner,
                conv_id=f"conv_unrel_{i}",
                title=f"Unrelated Topic {i}",
                summary=f"Generic finance spreadsheet notes {i}.",
                embedding_vec=[0.8 + 0.02 * i, 0.2, 0.1, 0.05],
            )
        kestrel_id, _ = _commit_topic(
            settings,
            art_dir,
            repo,
            owner=mixed_owner,
            conv_id="conv_kestrel_unemb",
            title="Kestrel Migration",
            summary="Kestrel migration checklist and rollout plan.",
            embedding_vec=None,  # No embedding!
        )
        res_mixed = ranker.rank(
            team_id=TEAM,
            owner_scope_key=mixed_owner,
            query="kestrel migration",
            query_embedding=[1.0, 0.0, 0.0, 0.0],
        )
        assert res_mixed.mode == "lexical_only"
        assert res_mixed.candidates[0].topic.topic_id == kestrel_id

        # 3. Exact score restoration for a topic WITH an active decision, a DIFFERENT episode_title ('Kickoff chat'),
        # and a custom create_slug ('db-main') — cleanup of ep2 must preserve title, slug, pretokenized_text, and exact score!
        dec_owner = "dec_restore_user"
        _seed_turn(
            settings,
            art_dir,
            person=dec_owner,
            conversation_id="conv_dec_base",
            text="Primary Database kickoff setup.",
            offset_hours=-24.0,
        )
        raw_e1, scale_e1, dim_e1 = quantize_embedding_int8([0.95, 0.10, 0.0, 0.0])
        r_dec_base = repo.commit_episode_with_turn_guards(
            team_id=TEAM,
            owner_scope_key=dec_owner,
            conversation_id="conv_dec_base",
            turn_indices=[1],
            topic_id=None,
            create_title="Primary Database",
            create_slug="db-main",
            episode_title="Kickoff chat",
            episode_summary="Production setup notes.",
            decisions=[
                DreamDecisionMutation(
                    decision_key="db",
                    decision_text="Use Postgres",
                    source_conversation_id="conv_dec_base",
                    source_turn_index=1,
                )
            ],
            card_embedding=raw_e1,
            card_embedding_scale=scale_e1,
            card_embedding_dim=dim_e1,
            expected_index_version=("", 0),
        )
        assert r_dec_base.committed and r_dec_base.topic_id
        db_tid = r_dec_base.topic_id
        _commit_topic(
            settings,
            art_dir,
            repo,
            owner=dec_owner,
            conv_id="conv_dec_other",
            title="Frontend Styling",
            summary="CSS typography tokens.",
            embedding_vec=[0.50, 0.85, 0.0, 0.0],
        )
        baseline_lex = ranker.rank(team_id=TEAM, owner_scope_key=dec_owner, query="primary database")
        assert baseline_lex.mode == "lexical_only" and baseline_lex.candidates[0].topic.topic_id == db_tid
        baseline_score = baseline_lex.candidates[0].score
        baseline_pg_lex = ranker.rank(team_id=TEAM, owner_scope_key=dec_owner, query="postgres database")
        baseline_pg_score = baseline_pg_lex.candidates[0].score
        baseline_pretok = repo.get_topic(team_id=TEAM, owner_scope_key=dec_owner, topic_id=db_tid).pretokenized_text

        baseline_hyb = ranker.rank(
            team_id=TEAM,
            owner_scope_key=dec_owner,
            query="postgres database",
            query_embedding=[1.0, 0.0, 0.0, 0.0],
        )
        assert baseline_hyb.mode == "hybrid" and baseline_hyb.candidates[0].topic.topic_id == db_tid

        # Attach a second episode with a confirmed cue, then clean up that episode's conversation.
        _seed_turn(
            settings,
            art_dir,
            person=dec_owner,
            conversation_id="conv_dec_ep2",
            text="Check pgbouncer failover for postgres database.",
            offset_hours=-6.0,
        )
        r_ep2 = repo.commit_episode_with_turn_guards(
            team_id=TEAM,
            owner_scope_key=dec_owner,
            conversation_id="conv_dec_ep2",
            turn_indices=[1],
            topic_id=db_tid,
            episode_title="Failover chat",
            episode_summary="Checked pgbouncer failover.",
            cues=[
                DreamCueInput(
                    cue_word="failover",
                    origin="confirmed",
                    weight=1.5,
                    source_conversation_id="conv_dec_ep2",
                    source_turn_index=1,
                )
            ],
        )
        assert r_ep2.committed

        cleanup_repo = HistoryCleanupRepository(settings)
        sel, _ = select_conversation_turns(
            cleanup_repo.person_turns(dec_owner, ["conv_dec_ep2"]),
            limit_at=_iso(1),
            selected_at=_iso(1),
            excluded=("other",),
        )
        plan = HistoryCleanupPlanV1(
            order_id=f"ord_dec_{uuid4().hex[:8]}",
            team_id=TEAM,
            person_id=dec_owner,
            actor_agent_id="lead_1",
            actor_agent_type="TeamArchitect",
            source_task_id="src_dec",
            authority_mode="agreement",
            what="conversations",
            created_at=_iso(0),
            expires_at=_iso(24),
            selected_at=_iso(1),
            conversations=tuple(sel),
        )
        cleanup_repo.save_plan(plan, at=NOW)
        cleanup_repo.start_deleting(plan.order_id, approval={"mode": "agreement"}, artifact_paths=[], at=NOW)
        cleanup_repo.delete_manager_records(plan, task_ids=[], turn_task_ids=["conv_dec_ep2_t1"])

        # Original creating title ('Primary Database'), custom slug ('db-main'), pretokenized_text, and exact BM25 scores are restored!
        after_topic = repo.get_topic(team_id=TEAM, owner_scope_key=dec_owner, topic_id=db_tid)
        assert after_topic is not None
        assert after_topic.title == "Primary Database"
        assert after_topic.slug == "db-main"
        assert after_topic.pretokenized_text == baseline_pretok
        assert after_topic.card_embedding is None
        after_lex = ranker.rank(team_id=TEAM, owner_scope_key=dec_owner, query="primary database")
        assert after_lex.candidates[0].topic.topic_id == db_tid
        assert after_lex.candidates[0].score == pytest.approx(baseline_score, abs=1e-12)
        after_pg_lex = ranker.rank(team_id=TEAM, owner_scope_key=dec_owner, query="postgres database")
        assert after_pg_lex.candidates[0].topic.topic_id == db_tid
        assert after_pg_lex.candidates[0].score == pytest.approx(baseline_pg_score, abs=1e-12)
        # Hybrid query after cleanup clears embedding falls back cleanly to lexical_only and keeps db_tid #1!
        after_hyb = ranker.rank(
            team_id=TEAM,
            owner_scope_key=dec_owner,
            query="postgres database",
            query_embedding=[1.0, 0.0, 0.0, 0.0],
        )
        assert after_hyb.mode == "lexical_only"
        assert after_hyb.candidates[0].topic.topic_id == db_tid
        assert after_hyb.candidates[0].score == pytest.approx(baseline_pg_score, abs=1e-12)
        # Subsequent commit using the original custom slug 'db-main' still finds and attaches to db_tid!
        _seed_turn(
            settings,
            art_dir,
            person=dec_owner,
            conversation_id="conv_dec_ep3",
            text="Follow-up on db-main.",
            offset_hours=-1.0,
        )
        r_ep3 = repo.commit_episode_with_turn_guards(
            team_id=TEAM,
            owner_scope_key=dec_owner,
            conversation_id="conv_dec_ep3",
            turn_indices=[1],
            topic_id=None,
            create_slug="db-main",
            episode_summary="Follow-up notes.",
        )
        assert r_ep3.committed and r_ep3.topic_id == db_tid

        # 4. Merged-topic cleanup preservation: merge an OLDER topic ('Old Scratchpad') into a NEWER topic
        # ('Primary Database', slug 'db-main'), then add and clean a 3rd conversation -> target keeps title,
        # slug, exact BM25 score, and slug lookup!
        merge_owner = "merged_restore_user"
        _seed_turn(
            settings,
            art_dir,
            person=merge_owner,
            conversation_id="conv_old_scratch",
            text="Old Scratchpad notes.",
            offset_hours=-96.0,
        )
        r_old_s = repo.commit_episode_with_turn_guards(
            team_id=TEAM,
            owner_scope_key=merge_owner,
            conversation_id="conv_old_scratch",
            turn_indices=[1],
            topic_id=None,
            create_title="Old Scratchpad",
            create_slug="old-scratch",
            episode_title="Old Scratchpad",
            episode_summary="Early notes.",
        )
        _seed_turn(
            settings,
            art_dir,
            person=merge_owner,
            conversation_id="conv_new_primary",
            text="Primary Database setup.",
            offset_hours=-24.0,
        )
        r_new_p = repo.commit_episode_with_turn_guards(
            team_id=TEAM,
            owner_scope_key=merge_owner,
            conversation_id="conv_new_primary",
            turn_indices=[1],
            topic_id=None,
            create_title="Primary Database",
            create_slug="db-main",
            episode_title="Kickoff",
            episode_summary="Primary setup.",
        )
        assert r_old_s.committed and r_new_p.committed and r_old_s.topic_id and r_new_p.topic_id
        repo.merge_topics(
            team_id=TEAM,
            owner_scope_key=merge_owner,
            source_topic_id=r_old_s.topic_id,
            target_topic_id=r_new_p.topic_id,
        )
        # Ensure merged baseline has canonical summary (or clean a 3rd episode added after merge).
        _seed_turn(
            settings,
            art_dir,
            person=merge_owner,
            conversation_id="conv_merge_ep3",
            text="Temporary followup.",
            offset_hours=-4.0,
        )
        r_m3 = repo.commit_episode_with_turn_guards(
            team_id=TEAM,
            owner_scope_key=merge_owner,
            conversation_id="conv_merge_ep3",
            turn_indices=[1],
            topic_id=r_new_p.topic_id,
            episode_title="Temporary",
            episode_summary="Temporary note.",
        )
        assert r_m3.committed
        pre_clean_m = ranker.rank(team_id=TEAM, owner_scope_key=merge_owner, query="primary database")
        assert pre_clean_m.candidates and pre_clean_m.candidates[0].topic.topic_id == r_new_p.topic_id

        sel_m, _ = select_conversation_turns(
            cleanup_repo.person_turns(merge_owner, ["conv_merge_ep3"]),
            limit_at=_iso(1),
            selected_at=_iso(1),
            excluded=("other",),
        )
        plan_m = HistoryCleanupPlanV1(
            order_id=f"ord_m_{uuid4().hex[:8]}",
            team_id=TEAM,
            person_id=merge_owner,
            actor_agent_id="lead_1",
            actor_agent_type="TeamArchitect",
            source_task_id="src_m",
            authority_mode="agreement",
            what="conversations",
            created_at=_iso(0),
            expires_at=_iso(24),
            selected_at=_iso(1),
            conversations=tuple(sel_m),
        )
        cleanup_repo.save_plan(plan_m, at=NOW)
        cleanup_repo.start_deleting(plan_m.order_id, approval={"mode": "agreement"}, artifact_paths=[], at=NOW)
        cleanup_repo.delete_manager_records(plan_m, task_ids=[], turn_task_ids=["conv_merge_ep3_t1"])

        after_m = repo.get_topic(team_id=TEAM, owner_scope_key=merge_owner, topic_id=r_new_p.topic_id)
        assert after_m is not None
        assert after_m.title == "Primary Database"
        assert after_m.slug == "db-main"
        post_clean_m = ranker.rank(team_id=TEAM, owner_scope_key=merge_owner, query="primary database")
        assert post_clean_m.candidates and post_clean_m.candidates[0].topic.topic_id == r_new_p.topic_id
        _seed_turn(
            settings,
            art_dir,
            person=merge_owner,
            conversation_id="conv_merge_ep4",
            text="More db-main work.",
            offset_hours=-1.0,
        )
        r_m4 = repo.commit_episode_with_turn_guards(
            team_id=TEAM,
            owner_scope_key=merge_owner,
            conversation_id="conv_merge_ep4",
            turn_indices=[1],
            topic_id=None,
            create_slug="db-main",
            episode_summary="More notes.",
        )
        assert r_m4.committed and r_m4.topic_id == r_new_p.topic_id


def test_redaction_covers_markdown_arrows_slash_creds_localized_labels_and_sensitive_ids() -> None:
    """Common credential formats, localized separator/sentence/service/multiline labels, SSNs, and cards redact cleanly."""

    from custom_agents.dream_cue_learning import redact_dream_text

    cases = [
        ("password: `mysecret99`", "mysecret99"),
        ("**password**: hunter2!", "hunter2"),
        ("password -> topsecret42", "topsecret42"),
        ("Use admin/secretpass to connect", "secretpass"),
        ("Use admin/hunter-two to connect", "hunter-two"),
        ("login admin/hunter-two", "hunter-two"),
        ("ssh root/blue.sky on staging", "blue.sky"),
        ("Connect to staging with admin/tiger-lily", "tiger-lily"),
        ("Log in to staging with admin/tiger-lily", "tiger-lily"),
        ("ssh to staging with root/tiger-lily", "tiger-lily"),
        ("The staging login is root/tiger-lily", "tiger-lily"),
        ("Use admin/tiger-lily for the staging login", "tiger-lily"),
        ("login `admin/tiger-lily`", "tiger-lily"),
        ("login: admin/tiger-lily", "tiger-lily"),
        ("creds for staging: admin/tiger-lily", "tiger-lily"),
        ("Basic auth = admin/tiger-lily", "tiger-lily"),
        ("Login details: admin/tiger-lily", "tiger-lily"),
        ("SSH access: root/tiger-lily", "tiger-lily"),
        ("Staging auth: admin/tiger-lily", "tiger-lily"),
        ("Log in to the new staging server with admin/tiger-lily", "tiger-lily"),
        ("The login is now admin/tiger-lily", "tiger-lily"),
        ("Log in at https://staging.example.com with admin/tiger-lily", "tiger-lily"),
        ("Use admin/tiger-lily when you log in", "tiger-lily"),
        ("Connect to test with admin/tiger-lily", "tiger-lily"),
        ("ssh into test with root/tiger-lily", "tiger-lily"),
        ("Log in to docs with admin/tiger-lily", "tiger-lily"),
        ("Sign in to settings with admin/tiger-lily", "tiger-lily"),
        ("Connect to service as root/tiger-lily", "tiger-lily"),
        ("Connect to service as root/tigerlily", "tigerlily"),
        ("Creds for test: admin/tiger-lily", "tiger-lily"),
        ("Login for tests: admin/tiger-lily", "tiger-lily"),
        ("Logged in with admin/tiger-lily", "tiger-lily"),
        ("Logging in with admin/tiger-lily", "tiger-lily"),
        ("signed in as root/tiger-lily", "tiger-lily"),
        ("Logins: admin/tiger-lily", "tiger-lily"),
        ("root/toor9988 on staging", "toor9988"),
        # English (direct, with service name, multiline)
        ("The password is hunter2abc", "hunter2abc"),
        ("The password for Postgres is hunter2abc", "hunter2abc"),
        ("The password for Postgres is\nhunter2abc", "hunter2abc"),
        # German (direct, with service name, multiline)
        ("Passwort: geheim12", "geheim12"),
        ("Mein Passwort ist geheim123", "geheim123"),
        ("Das Passwort für Postgres ist geheim123", "geheim123"),
        ("Das Passwort für Postgres ist\ngeheim123", "geheim123"),
        # Spanish (direct, with service name, multiline, plus possessive/cred clave)
        ("contraseña: secreto123", "secreto123"),
        ("La contraseña es perro99", "perro99"),
        ("La contraseña de Postgres es perro99", "perro99"),
        ("La contraseña para Postgres es perro99", "perro99"),
        ("La contraseña de Postgres es\nperro99", "perro99"),
        ("Mi clave es secreto", "secreto"),
        ("La clave es perro99", "perro99"),
        # Portuguese (direct, with service name, multiline)
        ("A senha é gato77", "gato77"),
        ("A senha do banco é gato77", "gato77"),
        ("A senha para Postgres é gato77", "gato77"),
        ("A senha do banco é\ngato77", "gato77"),
        # French (direct, with service name, multiline)
        ("mot de passe: secret42", "secret42"),
        ("Le mot de passe est secret42", "secret42"),
        ("Le mot de passe pour Postgres est secret42", "secret42"),
        ("Le mot de passe pour Postgres est\nsecret42", "secret42"),
        # Russian (direct, with service name, multiline)
        ("пароль: тайна99", "тайна99"),
        ("Мой пароль это тайна99", "тайна99"),
        ("Мой пароль для Postgres это тайна99", "тайна99"),
        ("Мой пароль для Postgres это\nтайна99", "тайна99"),
        # Simplified Chinese (direct, separator, verb+colon, multiline)
        ("密码：mima8899", "mima8899"),
        ("我的密码是 hunter2abc", "hunter2abc"),
        ("密码是hunter2abc", "hunter2abc"),
        ("密码是: hunter2abc", "hunter2abc"),
        ("我的密码是\nhunter2abc", "hunter2abc"),
        ("密码是:\nhunter2abc", "hunter2abc"),
        # Traditional Chinese (direct, separator, multiline)
        ("密碼：mima8899", "mima8899"),
        ("我的密碼是 hunter2abc", "hunter2abc"),
        ("我的密碼是\nhunter2abc", "hunter2abc"),
        # Japanese (direct, verb+colon, multiline)
        ("パスワードは secret99", "secret99"),
        ("パスワードは: secret99", "secret99"),
        ("パスワードは\nsecret99", "secret99"),
        # Korean (direct, separator, multiline)
        ("비밀번호: secret77", "secret77"),
        ("비밀번호는 secret77", "secret77"),
        ("비밀번호는\nsecret77", "secret77"),
        # Sensitive IDs
        ("Customer SSN is 123-45-6789 on file", "123-45-6789"),
        ("Test card 4111-1111-1111-1111 declined", "4111-1111-1111-1111"),
    ]
    for raw, secret in cases:
        redacted = redact_dream_text(raw)
        assert secret not in redacted, f"Expected {secret!r} redacted from {raw!r}, got {redacted!r}"
        assert "[REDACTED]" in redacted
        cues = {c.cue_word for c in harvest_word_cues(raw, source_conversation_id="conv_red", source_turn_index=1)}
        assert secret.casefold() not in cues, f"Cue harvester leaked {secret!r} from {raw!r}: {cues!r}"

    # Benign prose, filenames, paths, versions, database/tech slash pairs, and Spanish 'Palabra clave' / 'La clave es' remain intact.
    benign_cases = [
        "Coordinate admin/ops and admin/user permissions for nginx/envoy rollout.",
        "Use postgres/pgvector for embeddings and compare postgres/redis, postgres/mysql, mysql/mariadb, redis/valkey.",
        "Check root/child hierarchy and admin/manager role on the admin/billing page.",
        "Use admin/billing-page for refunds and admin/users.py for exports.",
        "Inspect root/child-process, user/profile-page, login/signup-flow, admin/api/v1, and admin/v2.",
        "topic: admin/billing-page",
        "topic: admin/user-settings",
        "topic: admin/audit-log",
        "Page: admin/audit-log",
        "Branch: root/feature-flags",
        "Decision: admin/audit-log stays",
        "We decided to use admin/audit-log for auth events.",
        "We decided to use admin/audit-log for failed login events.",
        "Use root/feature-flags for the new login flow.",
        "Use admin/user-settings for the SSH keys.",
        "Track login failures with admin/audit-log",
        "Fix the auth bug on admin/user-settings",
        "Rename root/feature-flags after login",
        "ssh into staging and open admin/release-notes",
        "Palabra clave: presupuesto anual",
        "La clave es usar Postgres",
    ]
    for benign in benign_cases:
        assert redact_dream_text(benign) == benign


def test_redaction_long_hyphenated_inputs_stay_linear_and_redact_embedded_secrets() -> None:
    """Long hyphenated strings, URLs, and UUID runs redact in linear time while still catching embedded secrets."""

    import time

    from custom_agents.dream_cue_learning import redact_dream_text

    payloads = [
        "a-" * 16384,
        "https://example.com/" + ("a-" * 16300),
        "-".join("1234abcd" for _ in range(3600)),
        "admin/a-b " * 3276,
        (" " * 16000) + "admin/a-b",
    ]
    for payload in payloads:
        t0 = time.perf_counter()
        out = redact_dream_text(payload)
        elapsed = time.perf_counter() - t0
        assert elapsed < 0.5, f"Redaction took {elapsed:.3f}s on {len(payload)}-char hyphenated payload"
        assert len(out) > 0

    embedded = ("a-" * 8000) + " SSN 123-45-6789 token sk-proj-abcdefghijklmnopqrstuvwxyz123456 " + ("b-" * 8000)
    t0 = time.perf_counter()
    redacted_embedded = redact_dream_text(embedded)
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.5, f"Redaction took {elapsed:.3f}s on long line with embedded secrets"
    assert "123-45-6789" not in redacted_embedded
    assert "sk-proj-abcdefghijklmnopqrstuvwxyz123456" not in redacted_embedded
    assert "[REDACTED]" in redacted_embedded

    # Spaced card, IBAN, and SSN values on the SAME line as a long (>512-char) URL must still redact cleanly.
    long_url = "https://example.com/" + ("a-" * 400)
    for raw_spaced, needle in (
        (f"card 4111 1111 1111 1111 {long_url}", "4111 1111 1111 1111"),
        (f"iban DE89 3704 0044 0532 0130 00 {long_url}", "DE89 3704 0044 0532 0130 00"),
        (f"ssn 123 45 6789 {long_url}", "123 45 6789"),
    ):
        t0 = time.perf_counter()
        red_spaced = redact_dream_text(raw_spaced)
        elapsed = time.perf_counter() - t0
        assert elapsed < 0.5, f"Spaced secret + long URL took {elapsed:.3f}s"
        assert needle not in red_spaced, f"Leaked spaced secret {needle!r} next to long URL: {red_spaced[:120]!r}"
        assert "[REDACTED]" in red_spaced


def test_ranker_cache_guards_against_stale_cold_load_overwrite(tmp_path: Path) -> None:
    """A slow cold load returning an older index version never overwrites a newer version already cached."""

    from custom_agents.dream_recall_ranker import _build_owner_index

    settings = _sqlite_settings(tmp_path, "stale_cache_guard.db")
    art_dir = tmp_path / "art_stale_guard"
    repo = create_dream_topic_repository(settings)
    _commit_topic(settings, art_dir, repo, owner=ALICE, conv_id="conv_sc_1", title="Alpha Engine", summary="V1 notes.")
    snap_v1 = repo.load_owner_ranker_snapshot(team_id=TEAM, owner_scope_key=ALICE)
    assert snap_v1.index_version is not None

    _commit_topic(settings, art_dir, repo, owner=ALICE, conv_id="conv_sc_2", title="Beta Engine", summary="V2 notes.")
    snap_v2 = repo.load_owner_ranker_snapshot(team_id=TEAM, owner_scope_key=ALICE)
    assert snap_v2.index_version is not None
    assert snap_v2.index_version.version > snap_v1.index_version.version

    ranker = DreamRecallRanker(repo)
    key = (TEAM, "personal", ALICE)
    orig_loader = repo.load_owner_ranker_snapshot

    def _racy_loader(**kwargs: object) -> object:
        # Simulate another thread inserting v2 while this thread's cold load resolves stale v1.
        with ranker._lock:
            ranker._cache[key] = _build_owner_index(snap_v2)
        return snap_v1

    repo.load_owner_ranker_snapshot = _racy_loader  # type: ignore[method-assign]
    try:
        res = ranker.rank(team_id=TEAM, owner_scope_key=ALICE, query="Beta Engine")
        assert any(c.topic.title == "Beta Engine" for c in res.candidates)
        with ranker._lock:
            assert ranker._cache[key].version_token == snap_v2.index_version.token
    finally:
        repo.load_owner_ranker_snapshot = orig_loader  # type: ignore[method-assign]

