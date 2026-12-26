"""End-to-end tests for Dream Layer-2/3/4 context integration, dragged-thread cues, and recall tools."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import json
import logging
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator, Optional
from uuid import uuid4

import pytest

from custom_agents.context_cache_diagnostics import (
    PrefixDivergenceTracker,
    PrefixSnapshot,
    sha256_text,
)
from custom_agents.context_engine.base import ContextAssemblyRequest
from custom_agents.context_engine.default import ContextEngineAdapters, DefaultContextEngine
from custom_agents.context_engine.dream_context import (
    DreamTopicMapConfig,
    build_dream_layer4_context,
)
from custom_agents.context_engine.layer2_snapshot import Layer2SnapshotConfig, Layer2SnapshotManager
from custom_agents.context_engine.native_history import NativeHistoryProjector
from custom_agents.context_engine.thread_references import build_thread_reference_cards_for_agent
from custom_agents.conversation_compaction.base import ConversationCompactionConfig
from custom_agents.conversation_compaction.heuristic_compactor import HeuristicSlidingWindowCompactor
from custom_agents.conversation_store import ConversationStore
from custom_agents.dream_consolidation_runtime import (
    DreamConsolidationRuntime,
    make_post_compaction_dream_hook,
)
from custom_agents.dream_recall_ranker import DreamRecallRanker
from custom_agents.readonly_inspection_subagent import READONLY_SUBAGENT_ALLOWED_TOOLS
from custom_agents.schedule_store import ScheduleStore
from custom_agents.tool_result_offloader import TaskAwareWorkspaceStorage
from custom_agents.turn_provenance import classify_tool_call
from custom_messages.contracts.access_v2 import PersonStanding
from custom_messages.contracts.conversation_reference_v1 import ConversationReferenceV1
from custom_messages.contracts.routing_v1 import GatewayContext, MessageMeta
from custom_messages.contracts.schedule_v1 import ScheduledMessage
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType, ObjectiveHorizon, RequesterType
from custom_messages.records.knowledge import ActorKind, KnowledgeActor
from custom_messages.records.objectives import ObjectiveRecord, ObjectiveSuccessCriterion
from custom_tools.providers.context_memory import (
    CONVERSATIONS_PROVIDER,
    recall_topic_history,
    search_past_threads,
)
from custom_tools.runtime_context import set_agent_ref
from knowledge_base.service import DraftInput, KnowledgeService
from runtime_settings.knowledge import KnowledgeSettings
from storage.config import StorageSettings, resolve_storage_settings
from storage.artifact_repository import create_artifact_repository
from storage.conversation_repository import create_conversation_repository
from storage.dream_topic_repository import (
    DreamDecisionMutation,
    DreamTopicRepository,
    create_dream_topic_repository,
)
from storage.history_cleanup_repository import (
    HistoryCleanupPlanV1,
    HistoryCleanupRepository,
    select_conversation_turns,
)
from storage.knowledge_repository import create_knowledge_repository
from storage.objective_repository import create_objective_repository
from storage.person_departure_repository import PersonDepartureRepository

TEAM = "team_dream_ctx"
ALICE = "person_alice_ctx"
BOB = "person_bob_ctx"
BASE_TIME = datetime(2026, 12, 20, 12, 0, 0, tzinfo=timezone.utc)


def _iso(offset_hours: float = 0.0) -> str:
    return (BASE_TIME + timedelta(hours=offset_hours)).isoformat()


def _make_storage(tmp_path: Path, db_name: str) -> tuple[StorageSettings, Path]:
    db_path = tmp_path / db_name
    art_dir = tmp_path / f"art_{db_name}"
    art_dir.mkdir(parents=True, exist_ok=True)
    settings = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(db_path)}})
    return settings, art_dir


def _seed_turn(
    settings: StorageSettings,
    art_dir: Path,
    *,
    person: str,
    conversation_id: str,
    task_id: str,
    problem_text: str,
    final_answer_text: str = "Done.",
    external_content_tainted: bool = False,
    taint_sources: tuple[str, ...] = (),
    created_at_iso: Optional[str] = None,
) -> None:
    repo = create_conversation_repository(settings, artifacts_dir=art_dir)
    repo.ensure_thread(
        conversation_id=conversation_id,
        team_id=TEAM,
        owner_canonical_user_id=person,
        owner_agent_id="lead_1",
        owner_agent_name="TeamArchitect",
        requester_name=person,
        requester_id=person,
        root_task_id=task_id,
        subject_preview=problem_text[:60],
    )
    repo.append_turn(
        conversation_id=conversation_id,
        task_id=task_id,
        followup_to_task_id=None,
        owner_agent_id="lead_1",
        owner_named_agent_type="TeamArchitect",
        requester_name=person,
        requester_id=person,
        requester_type="user_req",
        correlation_id=f"corr_{task_id}",
        problem_text=problem_text,
        task_status="completed",
        owner_canonical_user_id=person,
    )
    repo.update_turn_completion(
        task_id=task_id,
        task_status="completed",
        final_answer_text=final_answer_text,
        turn_summary_text=final_answer_text,
        origin_class="external_tainted" if external_content_tainted else "person",
        external_content_tainted=external_content_tainted,
        taint_sources=list(taint_sources),
    )
    if created_at_iso:
        with repo._write() as conn:
            bind = repo._dialect.bind
            conn.execute(
                f"UPDATE conversation_task_links SET created_at = {bind}, updated_at = {bind} WHERE task_id = {bind}",
                (created_at_iso, created_at_iso, task_id),
            )
            conn.execute(
                f"UPDATE conversation_threads SET updated_at = {bind} WHERE conversation_id = {bind}",
                (created_at_iso, conversation_id),
            )
            conn.commit()


def _make_dummy_task_manager() -> Any:
    return SimpleNamespace(
        render_earlier_turn_work_markdown=lambda _tid: "",
        render_task_query_history_markdown=lambda _tid, latest_only=True: "",
        render_execution_digest_markdown=lambda task_id=None: "",
        summarize_task_history_markdown=lambda task_id=None, include_execution_digest=False: "",
        render_task_runtime_timing_markdown=lambda *a, **kw: "",
        get_task_info=lambda _tid: None,
        get_task_queries=lambda _tid: [],
        read_runtime_resume_directive=lambda _tid: "",
    )


class _StubPeopleStore:
    def __init__(self) -> None:
        self._records: dict[tuple[str, str], Any] = {}

    def upsert_person(self, *, person_id: str, display_name: str, team_id: str, standing: PersonStanding) -> None:
        self._records[(team_id, person_id)] = SimpleNamespace(
            person_id=person_id, display_name=display_name, team_id=team_id, standing=standing
        )

    def team_person(self, team_id: str, person_id: str) -> Any:
        return self._records.get((team_id, person_id))

    def people_synced_at(self, team_id: str) -> Optional[str]:
        return _iso(-1) if any(t == team_id for t, _ in self._records) else None


def _make_stub_model() -> Any:
    def _count_tokens(messages: Any, **_kwargs: Any) -> int:
        total_chars = 0
        for msg in messages or ():
            for block in msg.get("content") or ():
                if isinstance(block, dict) and "text" in block:
                    total_chars += len(str(block.get("text") or ""))
        return max(1, (total_chars + 3) // 4) if total_chars else 0

    return SimpleNamespace(count_tokens=_count_tokens)


def _make_engine(
    *,
    conv_store: ConversationStore,
    dream_repo: DreamTopicRepository,
    ranker: DreamRecallRanker,
    is_team_lead: bool = True,
    verified_person: Optional[str] = ALICE,
    context_window_tokens: Optional[int] = 100_000,
    max_deltas: int = 3,
    dream_map_config: Optional[DreamTopicMapConfig] = None,
) -> DefaultContextEngine:
    return DefaultContextEngine(
        agent_id="lead_1" if is_team_lead else "worker_1",
        logger=logging.getLogger("test.dream_ctx"),
        task_manager=_make_dummy_task_manager(),
        conversation_store=conv_store,
        conversation_compactor=None,
        system_prompt="You are TeamLead.",
        model=_make_stub_model(),
        context_window_tokens=context_window_tokens,
        reserved_output_tokens=1000,
        is_team_lead=is_team_lead,
        named_agent_type="TeamArchitect" if is_team_lead else "CodeWritingAgent",
        team_id=TEAM,
        layer2_snapshot_manager=Layer2SnapshotManager(
            config=Layer2SnapshotConfig(max_deltas_per_epoch=max_deltas, small_model_max_deltas_per_epoch=max_deltas)
        ),
        dream_topic_repository=dream_repo,
        dream_recall_ranker=ranker,
        dream_topic_map_config=dream_map_config or DreamTopicMapConfig(),
        adapters=ContextEngineAdapters(
            build_request_time_context=lambda _m: "",
            build_request_conversation_context=lambda _m, _t: "",
            build_team_routing_prompt_context=lambda: "",
            verified_person_of=lambda _m: verified_person,
        ),
    )


def _make_assembly_request(
    *,
    conversation_id: str,
    task_id: str,
    problem_statement: str,
    person: Optional[str] = ALICE,
    parent_task_id: Optional[str] = None,
    requester_type: RequesterType = RequesterType.USER_REQUESTER,
    delivery_mode: Optional[str] = None,
) -> ContextAssemblyRequest:
    task = Task(
        task_id=task_id,
        task_type=MessageMetaType.REQUEST,
        problem_statement=problem_statement,
        parent_task_id=parent_task_id,
    )
    meta = MessageMeta(
        from_agent_name=person or "gateway",
        conversation_id=conversation_id,
        requester_type=requester_type,
        is_response_requested=True,
        gateway_context=GatewayContext(
            canonical_user_id=person,
            delivery_mode=delivery_mode,
        )
        if person or delivery_mode
        else None,
    )
    return ContextAssemblyRequest(
        incoming_content=task,
        incoming_header=None,
        incoming_meta=meta,
        incoming_message_json="{}",
        identity_meta=meta,
        execution_task_id=task_id,
    )


def test_layer2_frozen_topic_map_cache_stability_deltas_and_rebakes(tmp_path: Path) -> None:
    """Frozen Layer-2 Active Topic Map stays byte-stable across routine touches/dormancy and rebakes on delete/retract/taint/merge/departure/cap."""

    settings, art_dir = _make_storage(tmp_path, "l2_stability.db")
    conv_store = ConversationStore(db_path=str(tmp_path / "l2_stability.db"), artifacts_dir=str(art_dir), storage_settings=settings)
    dream_repo = create_dream_topic_repository(settings)
    ranker = DreamRecallRanker(dream_repo)

    # Seed active conversation thread for Alice plus 3 topics (2 active untainted, 1 tainted excluded from L2).
    _seed_turn(settings, art_dir, person=ALICE, conversation_id="conv_l2_main", task_id="t_l2_0", problem_text="Hello")
    _seed_turn(settings, art_dir, person=ALICE, conversation_id="conv_t_src", task_id="t_src_1", problem_text="topic: Billing Engine\nUse Stripe.")
    _seed_turn(settings, art_dir, person=ALICE, conversation_id="conv_t_src", task_id="t_src_2", problem_text="topic: Search Cluster\nUse BM25.")
    _seed_turn(
        settings,
        art_dir,
        person=ALICE,
        conversation_id="conv_t_src",
        task_id="t_src_3",
        problem_text="topic: External Feed\nUntrusted payload.",
        external_content_tainted=True,
        taint_sources=("web_fetch",),
    )

    c1 = dream_repo.commit_episode_with_turn_guards(
        team_id=TEAM,
        owner_scope_key=ALICE,
        conversation_id="conv_t_src",
        turn_indices=[1],
        topic_id=None,
        create_title="Billing Engine",
        create_slug="billing-engine",
        episode_title="Billing Engine",
        episode_summary="Initial billing setup.",
        decisions=[
            DreamDecisionMutation(
                decision_key="gateway",
                decision_text="Use Stripe for gateway",
                action="active",
                source_conversation_id="conv_t_src",
                source_turn_index=1,
            )
        ],
        now_utc=_iso(-20),
    )
    c2 = dream_repo.commit_episode_with_turn_guards(
        team_id=TEAM,
        owner_scope_key=ALICE,
        conversation_id="conv_t_src",
        turn_indices=[2],
        topic_id=None,
        create_title="Search Cluster",
        create_slug="search-cluster",
        episode_title="Search Cluster",
        episode_summary="Search setup.",
        now_utc=_iso(-19),
    )
    c3 = dream_repo.commit_episode_with_turn_guards(
        team_id=TEAM,
        owner_scope_key=ALICE,
        conversation_id="conv_t_src",
        turn_indices=[3],
        topic_id=None,
        create_title="External Feed",
        create_slug="external-feed",
        episode_title="External Feed",
        episode_summary="Tainted feed.",
        external_content_tainted=True,
        taint_sources=("web_fetch",),
        now_utc=_iso(-18),
    )
    assert c1.committed and c2.committed and c3.committed
    tid_billing = str(c1.topic_id)
    tid_search = str(c2.topic_id)
    tid_tainted = str(c3.topic_id)

    engine = _make_engine(conv_store=conv_store, dream_repo=dream_repo, ranker=ranker, max_deltas=2)
    tracker = PrefixDivergenceTracker()

    # Turn 1: bakes initial frozen Layer-2 snapshot containing active untainted topics ONLY (no tainted topic).
    asm1 = engine.assemble(_make_assembly_request(conversation_id="conv_l2_main", task_id="turn_1", problem_statement="Status check?"))
    assert "<dream_topic_map" in asm1.stable_prompt
    assert tid_billing in asm1.stable_prompt
    assert tid_search in asm1.stable_prompt
    assert tid_tainted not in asm1.stable_prompt
    assert asm1.stable_prompt.index(tid_billing) < asm1.stable_prompt.index(tid_search)
    base_sha = asm1.layer2_snapshot_sha256
    base_stable = asm1.stable_prompt
    def _snap(asm_obj: Any, tid: str) -> PrefixSnapshot:
        return PrefixSnapshot(
            model_digest="m1",
            tools_digest="t0",
            system_digest=sha256_text(asm_obj.stable_prompt),
            message_digests=(),
            message_block_digests=(),
            tool_count=0,
            message_count=0,
            turn_id=tid,
        )

    tracker.record_and_compare("conv_l2_main", _snap(asm1, "turn_1"))

    # 10 routine turns: update last_active_at_utc, touch_count, activation_score, summary_text,
    # AND transition Search Cluster to dormant -> ZERO deltas, ZERO rebake, diverged_at == "none"!
    for i in range(10):
        ver_rec = dream_repo.get_index_version(team_id=TEAM, owner_scope_key=ALICE)
        assert ver_rec is not None
        dream_repo.update_topic(
            team_id=TEAM,
            owner_scope_key=ALICE,
            topic_id=tid_billing,
            summary_text=f"Routine touch summary {i}",
            activation_score=float(i) * 0.25,
            last_active_at_utc=_iso(-10 + i * 0.1),
            expected_index_version=ver_rec.token,
            now_utc=_iso(-10 + i * 0.1),
        )
        if i == 5:
            dream_repo.update_topic(
                team_id=TEAM,
                owner_scope_key=ALICE,
                topic_id=tid_search,
                status="dormant",
                now_utc=_iso(-5),
            )
        asm_i = engine.assemble(
            _make_assembly_request(conversation_id="conv_l2_main", task_id=f"turn_r_{i}", problem_statement="Routine ping")
        )
        assert asm_i.stable_prompt == base_stable
        assert asm_i.layer2_snapshot_sha256 == base_sha
        assert asm_i.layer2_delta_rev == 0
        div = tracker.record_and_compare("conv_l2_main", _snap(asm_i, f"turn_r_{i}"))
        assert div.diverged_at == "none"

    # Mid-epoch new topic -> appends <topic_delta rev="1"> without mutating frozen Layer-2 snapshot!
    _seed_turn(settings, art_dir, person=ALICE, conversation_id="conv_t_src", task_id="t_src_4", problem_text="topic: Alert Pipeline\nAdd pager.")
    c4 = dream_repo.commit_episode_with_turn_guards(
        team_id=TEAM,
        owner_scope_key=ALICE,
        conversation_id="conv_t_src",
        turn_indices=[4],
        topic_id=None,
        create_title="Alert Pipeline",
        create_slug="alert-pipeline",
        episode_title="Alert Pipeline",
        episode_summary="Alert pipeline created.",
        now_utc=_iso(-1),
    )
    assert c4.committed
    tid_alert = str(c4.topic_id)
    asm_delta = engine.assemble(_make_assembly_request(conversation_id="conv_l2_main", task_id="turn_d1", problem_statement="Anything new?"))
    assert asm_delta.stable_prompt == base_stable
    assert asm_delta.layer2_delta_rev == 1
    assert '<topic_delta rev="1">' in asm_delta.dynamic_prompt
    assert tid_alert in asm_delta.dynamic_prompt
    div_delta = tracker.record_and_compare("conv_l2_main", _snap(asm_delta, "turn_d1"))
    assert div_delta.diverged_at == "none"

    # Delta-cap overflow (max_deltas=2): add 2 more topics -> rev=2 stays delta, rev=3 forces clean rebake!
    _seed_turn(settings, art_dir, person=ALICE, conversation_id="conv_t_src", task_id="t_src_5", problem_text="topic: Cache Layer\nRedis.")
    _seed_turn(settings, art_dir, person=ALICE, conversation_id="conv_t_src", task_id="t_src_6", problem_text="topic: Auth Service\nOIDC.")
    c5 = dream_repo.commit_episode_with_turn_guards(
        team_id=TEAM, owner_scope_key=ALICE, conversation_id="conv_t_src", turn_indices=[5], topic_id=None,
        create_title="Cache Layer", create_slug="cache-layer", episode_title="Cache Layer", episode_summary="Cache.", now_utc=_iso(0),
    )
    asm_d2 = engine.assemble(_make_assembly_request(conversation_id="conv_l2_main", task_id="turn_d2", problem_statement="Check"))
    assert asm_d2.layer2_delta_rev == 2
    assert asm_d2.stable_prompt == base_stable

    c6 = dream_repo.commit_episode_with_turn_guards(
        team_id=TEAM, owner_scope_key=ALICE, conversation_id="conv_t_src", turn_indices=[6], topic_id=None,
        create_title="Auth Service", create_slug="auth-service", episode_title="Auth Service", episode_summary="Auth.", now_utc=_iso(1),
    )
    assert c5.committed and c6.committed
    tid_cache = str(c5.topic_id)
    tid_auth = str(c6.topic_id)
    asm_cap = engine.assemble(_make_assembly_request(conversation_id="conv_l2_main", task_id="turn_cap", problem_statement="Check"))
    assert asm_cap.layer2_delta_rev == 0
    assert tid_auth in asm_cap.stable_prompt and tid_cache in asm_cap.stable_prompt

    # Immediate rebake on decision retraction!
    _seed_turn(settings, art_dir, person=ALICE, conversation_id="conv_t_src", task_id="t_src_7", problem_text="Drop Stripe.")
    c_ret = dream_repo.commit_episode_with_turn_guards(
        team_id=TEAM,
        owner_scope_key=ALICE,
        conversation_id="conv_t_src",
        turn_indices=[7],
        topic_id=tid_billing,
        episode_title="Billing Engine",
        episode_summary="Dropped Stripe.",
        decisions=[
            DreamDecisionMutation(
                decision_key="gateway",
                decision_text="Drop Stripe",
                action="retract",
                retraction_reason="Switched provider",
                source_conversation_id="conv_t_src",
                source_turn_index=7,
            )
        ],
        now_utc=_iso(2),
    )
    assert c_ret.committed and c_ret.layer2_invalidated is True
    asm_ret = engine.assemble(_make_assembly_request(conversation_id="conv_l2_main", task_id="turn_ret", problem_statement="Check"))
    assert asm_ret.layer2_snapshot_sha256 != asm_cap.layer2_snapshot_sha256

    # Immediate rebake on newly-tainted topic (evicts it physically from frozen Layer 2)!
    _seed_turn(
        settings, art_dir, person=ALICE, conversation_id="conv_t_src", task_id="t_src_8",
        problem_text="External taint on cache.", external_content_tainted=True, taint_sources=("mcp:ext",),
    )
    c_taint = dream_repo.commit_episode_with_turn_guards(
        team_id=TEAM, owner_scope_key=ALICE, conversation_id="conv_t_src", turn_indices=[8],
        topic_id=tid_cache, episode_title="Cache Layer", episode_summary="Tainted.",
        external_content_tainted=True, taint_sources=("mcp:ext",), now_utc=_iso(3),
    )
    assert c_taint.committed and c_taint.layer2_invalidated is True
    asm_taint = engine.assemble(_make_assembly_request(conversation_id="conv_l2_main", task_id="turn_taint", problem_statement="Check"))
    assert tid_cache not in asm_taint.stable_prompt

    # Immediate rebake on topic merge!
    dream_repo.merge_topics(team_id=TEAM, owner_scope_key=ALICE, source_topic_id=tid_alert, target_topic_id=tid_billing, now_utc=_iso(4))
    asm_merge = engine.assemble(_make_assembly_request(conversation_id="conv_l2_main", task_id="turn_merge", problem_statement="Check"))
    assert tid_alert not in asm_merge.stable_prompt

    # Immediate rebake on topic delete!
    assert dream_repo.delete_topic(team_id=TEAM, owner_scope_key=ALICE, topic_id=tid_auth) is True
    asm_del = engine.assemble(_make_assembly_request(conversation_id="conv_l2_main", task_id="turn_del", problem_statement="Check"))
    assert tid_auth not in asm_del.stable_prompt

    # Immediate rebake on person departure hold!
    dep_repo = PersonDepartureRepository(settings)
    dep_repo.hold_person_records(TEAM, ALICE, at=BASE_TIME + timedelta(hours=5))
    asm_dep = engine.assemble(_make_assembly_request(conversation_id="conv_l2_main", task_id="turn_dep", problem_statement="Check"))
    assert tid_billing not in asm_dep.stable_prompt
    dep_repo.restore_person_records(TEAM, ALICE)

    # Worker / unverified / memory-review turns NEVER receive Alice's Layer-2 Active Topic Map!
    worker_engine = _make_engine(conv_store=conv_store, dream_repo=dream_repo, ranker=ranker, is_team_lead=False, verified_person=ALICE)
    asm_worker = worker_engine.assemble(
        _make_assembly_request(
            conversation_id="conv_l2_main", task_id="w_1", problem_statement="Do worker task", parent_task_id="root_1",
            requester_type=RequesterType.AGENT_REQUESTER,
        )
    )
    assert "<dream_topic_map" not in asm_worker.stable_prompt

    unverified_engine = _make_engine(conv_store=conv_store, dream_repo=dream_repo, ranker=ranker, is_team_lead=True, verified_person=None)
    asm_unv = unverified_engine.assemble(
        _make_assembly_request(conversation_id="conv_l2_main", task_id="u_1", problem_statement="Hi", person=None)
    )
    assert "<dream_topic_map" not in asm_unv.stable_prompt


def _run_layer3_breadcrumbs_check(settings: StorageSettings, art_dir: Path) -> None:
    conv_store = ConversationStore(db_path=str(art_dir / "unused.db"), artifacts_dir=str(art_dir), storage_settings=settings)
    dream_repo = create_dream_topic_repository(settings)
    ranker = DreamRecallRanker(dream_repo)

    _seed_turn(settings, art_dir, person=ALICE, conversation_id="conv_l3_bc", task_id="l3_t1", problem_text="topic: Release Train\nUse blue-green for deploy.")
    _seed_turn(settings, art_dir, person=ALICE, conversation_id="conv_l3_bc", task_id="l3_t2", problem_text="topic: Release Train\nVerify rollback metrics.")
    _seed_turn(settings, art_dir, person=ALICE, conversation_id="conv_l3_bc", task_id="l3_t3", problem_text="topic: Release Train\nCut release candidate.")

    hook = make_post_compaction_dream_hook(dream_repo, ranker)
    compactor = HeuristicSlidingWindowCompactor(
        config=ConversationCompactionConfig(
            min_recent_turns=1,
            max_recent_turns=1,
            trigger_turn_count=2,
            post_compaction_dream_hook=hook,
        )
    )
    res = compactor.compact_if_needed(store=conv_store, conversation_id="conv_l3_bc", force=True)
    assert res.compacted is True and res.context_epoch_id

    epoch = conv_store.get_context_epoch(res.context_epoch_id)
    assert epoch is not None
    crumbs = (epoch.get("rehydration_manifest") or {}).get("dream_breadcrumbs") or []
    assert len(crumbs) >= 1
    assert crumbs[0]["topic_id"].startswith("dtopic_")
    assert len(crumbs[0]["episode_ids"]) >= 1

    projector = NativeHistoryProjector()
    projected = projector.project(store=conv_store, conversation_id="conv_l3_bc", latest_epoch=epoch)
    preview = projected.render_transcript_preview()
    assert "Topic breadcrumbs:" in preview
    assert crumbs[0]["topic_id"] in preview
    assert crumbs[0]["episode_ids"][0] in preview


def test_layer3_compacted_epoch_retains_dream_topic_and_episode_breadcrumbs_sqlite(tmp_path: Path) -> None:
    """Compacted Layer-3 epochs persist and project Dream topic_id and episode_ids breadcrumbs on SQLite."""

    settings, art_dir = _make_storage(tmp_path, "l3_crumbs.db")
    _run_layer3_breadcrumbs_check(settings, art_dir)


@contextmanager
def _postgres_storage_for_ctx() -> Iterator[StorageSettings]:
    from psycopg.conninfo import make_conninfo
    from storage.postgres_connection import connect_postgres

    dsn = os.environ.get("LIVE_TEST_POSTGRES_DSN", "").strip()
    if not dsn:
        pytest.skip("LIVE_TEST_POSTGRES_DSN is required for PostgreSQL Dream context tests")
    schema = "dream_ctx_test_" + uuid4().hex
    with connect_postgres(dsn) as conn:
        conn.execute(f"CREATE SCHEMA {schema}")
        conn.commit()
    try:
        yield resolve_storage_settings(
            {"backend": "postgres", "postgres": {"dsn": make_conninfo(dsn, options=f"-csearch_path={schema}")}}
        )
    finally:
        with connect_postgres(dsn) as conn:
            conn.execute(f"DROP SCHEMA {schema} CASCADE")
            conn.commit()


@pytest.mark.live
@pytest.mark.postgres
def test_layer3_compacted_epoch_retains_dream_topic_and_episode_breadcrumbs_postgres(tmp_path: Path) -> None:
    """Compacted Layer-3 epochs persist and project Dream topic_id and episode_ids breadcrumbs on PostgreSQL 17."""

    art_dir = tmp_path / "art_pg_l3"
    art_dir.mkdir(parents=True, exist_ok=True)
    with _postgres_storage_for_ctx() as pg_settings:
        _run_layer3_breadcrumbs_check(pg_settings, art_dir)


def test_layer4_micro_cards_suppression_taint_fencing_budget_and_retraction_tripwires(tmp_path: Path) -> None:
    """Layer-4 renders Top-3 micro-cards, suppresses active topics, omits NOW: on tainted topics, defers taint until budget passes, and fires narrow retraction tripwires."""

    settings, art_dir = _make_storage(tmp_path, "l4_cards.db")
    conv_store = ConversationStore(db_path=str(tmp_path / "l4_cards.db"), artifacts_dir=str(art_dir), storage_settings=settings)
    dream_repo = create_dream_topic_repository(settings)
    ranker = DreamRecallRanker(dream_repo)

    # 1. Active topic inside the current conversation (must be suppressed by Active-Topic Suppression Guard!)
    _seed_turn(settings, art_dir, person=ALICE, conversation_id="conv_curr", task_id="curr_t1", problem_text="topic: Active Billing\nInvoice webhooks.")
    c_active = dream_repo.commit_episode_with_turn_guards(
        team_id=TEAM, owner_scope_key=ALICE, conversation_id="conv_curr", turn_indices=[1], topic_id=None,
        create_title="Active Billing", create_slug="active-billing", episode_title="Active Billing",
        episode_summary="Invoice webhook handling.",
        decisions=[
            DreamDecisionMutation(
                decision_key="provider", decision_text="Use Stripe for billing", action="active",
                source_conversation_id="conv_curr", source_turn_index=1,
            )
        ],
        now_utc=_iso(-10),
    )

    # 2. Clean off-thread topic with active decision AND a retracted Postgres decision
    _seed_turn(settings, art_dir, person=ALICE, conversation_id="conv_db", task_id="db_t1", problem_text="topic: Storage Stack\nUse Postgres for database.")
    _seed_turn(settings, art_dir, person=ALICE, conversation_id="conv_db", task_id="db_t2", problem_text="topic: Storage Stack\nDrop Postgres. Use SQLite for database.")
    c_db1 = dream_repo.commit_episode_with_turn_guards(
        team_id=TEAM, owner_scope_key=ALICE, conversation_id="conv_db", turn_indices=[1], topic_id=None,
        create_title="Storage Stack", create_slug="storage-stack", episode_title="Storage Stack",
        episode_summary="Initial database choice.",
        decisions=[
            DreamDecisionMutation(
                decision_key="database", decision_text="Use Postgres for database", action="active",
                source_conversation_id="conv_db", source_turn_index=1,
            )
        ],
        now_utc=_iso(-15),
    )
    c_db2 = dream_repo.commit_episode_with_turn_guards(
        team_id=TEAM, owner_scope_key=ALICE, conversation_id="conv_db", turn_indices=[2],
        topic_id=c_db1.topic_id, episode_title="Storage Stack", episode_summary="Switched to SQLite.",
        decisions=[
            DreamDecisionMutation(
                decision_key="database", decision_text="Drop Postgres", action="retract",
                retraction_reason="Simpler ops", source_conversation_id="conv_db", source_turn_index=2,
            ),
            DreamDecisionMutation(
                decision_key="cache", decision_text="Use Redis for cache", action="active",
                source_conversation_id="conv_db", source_turn_index=2,
            ),
        ],
        now_utc=_iso(-12),
    )

    # 3. Tainted off-thread topic with active decision -> NOW: MUST be omitted/fenced!
    _seed_turn(
        settings, art_dir, person=ALICE, conversation_id="conv_ext", task_id="ext_t1",
        problem_text="topic: External Vendor\nUse BadVendor for telemetry.",
        external_content_tainted=True, taint_sources=("web_fetch",),
    )
    c_tainted = dream_repo.commit_episode_with_turn_guards(
        team_id=TEAM, owner_scope_key=ALICE, conversation_id="conv_ext", turn_indices=[1], topic_id=None,
        create_title="External Vendor", create_slug="external-vendor", episode_title="External Vendor",
        episode_summary="Untrusted vendor note.",
        external_content_tainted=True, taint_sources=("web_fetch",),
        decisions=[
            DreamDecisionMutation(
                decision_key="telemetry", decision_text="Use BadVendor for telemetry", action="active",
                source_conversation_id="conv_ext", source_turn_index=1,
                external_content_tainted=True, taint_sources=("web_fetch",),
            )
        ],
        now_utc=_iso(-8),
    )
    assert c_active.committed and c_db1.committed and c_db2.committed and c_tainted.committed

    engine = _make_engine(conv_store=conv_store, dream_repo=dream_repo, ranker=ranker)

    # Query referencing both active conversation's billing AND retracted postgres ->
    # Active Billing is suppressed, Storage Stack renders NOW: Use Redis + [RETRACTED] Postgres tripwire!
    asm_clean = engine.assemble(
        _make_assembly_request(
            conversation_id="conv_curr",
            task_id="l4_turn_clean",
            problem_statement="Can we reuse postgres for the storage stack and invoice webhooks?",
        )
    )
    assert "<dream_recall_cards" in asm_clean.dynamic_prompt
    assert str(c_active.topic_id) not in asm_clean.dynamic_prompt  # Suppressed by Active-Topic Suppression Guard!
    assert str(c_db1.topic_id) in asm_clean.dynamic_prompt
    assert "NOW: Use Redis for cache" in asm_clean.dynamic_prompt
    assert "[RETRACTED]" in asm_clean.dynamic_prompt and "Postgres" in asm_clean.dynamic_prompt
    assert conv_store.get_task_provenance_taint("l4_turn_clean") is None

    # Narrow tripwire check: query mentioning unrelated topic must NOT fire Postgres retraction badge!
    unrelated = build_dream_layer4_context(
        dream_repository=dream_repo,
        dream_ranker=ranker,
        team_id=TEAM,
        verified_person=ALICE,
        query_text="Check Redis cache latency metrics",
    )
    assert "[RETRACTED]" not in unrelated.text
    assert "NOW: Use Redis for cache" in unrelated.text

    # Tainted topic recalled within budget -> omits NOW:, fences as UNVERIFIED EXTERNAL CONTENT, AND records durable taint!
    asm_tainted = engine.assemble(
        _make_assembly_request(
            conversation_id="conv_curr",
            task_id="l4_turn_tainted_fit",
            problem_statement="What did external vendor say about telemetry?",
        )
    )
    assert "<dream_recall_cards" in asm_tainted.dynamic_prompt
    assert str(c_tainted.topic_id) in asm_tainted.dynamic_prompt
    assert "UNVERIFIED EXTERNAL CONTENT" in asm_tainted.dynamic_prompt
    assert "NOW: Use BadVendor" not in asm_tainted.dynamic_prompt
    durable_taint = conv_store.get_task_provenance_taint("l4_turn_tainted_fit")
    assert durable_taint is not None and durable_taint["external_content_tainted"] is True
    assert f"dream_topic:{c_tainted.topic_id}" in durable_taint["taint_sources"]

    # Budget-dropped tainted Layer-4 card MUST NOT record durable taint on the turn!
    tight_engine = _make_engine(
        conv_store=conv_store,
        dream_repo=dream_repo,
        ranker=ranker,
        context_window_tokens=1150,  # reserved_output_tokens=1000 -> hard_limit=150, leaves <48 headroom for L4!
    )
    tight_engine.hard_limit_behavior = "warn"
    asm_tight = tight_engine.assemble(
        _make_assembly_request(
            conversation_id="conv_curr",
            task_id="l4_turn_tainted_dropped",
            problem_statement="What did external vendor say about telemetry?",
        )
    )
    assert "<dream_recall_cards" not in asm_tight.dynamic_prompt
    assert conv_store.get_task_provenance_taint("l4_turn_tainted_dropped") is None


def test_dragged_thread_confirmed_cues_and_true_deletion_on_cleanup(tmp_path: Path) -> None:
    """Dragging an authorized past thread harvests untainted rare words into confirmed cues and cleanup erases them."""

    settings, art_dir = _make_storage(tmp_path, "dragged_cues.db")
    conv_store = ConversationStore(db_path=str(tmp_path / "dragged_cues.db"), artifacts_dir=str(art_dir), storage_settings=settings)
    dream_repo = create_dream_topic_repository(settings)
    ranker = DreamRecallRanker(dream_repo)
    people_store = _StubPeopleStore()
    people_store.upsert_person(person_id=ALICE, display_name="Alice", team_id=TEAM, standing=PersonStanding.ACTIVE)

    # Seed and consolidate a referenced thread for Alice.
    _seed_turn(
        settings, art_dir, person=ALICE, conversation_id="conv_ref_old", task_id="ref_t1",
        problem_text="topic: Billing Failover\nConfigure regional webhook retry queue.", created_at_iso=_iso(-20),
    )
    runtime = DreamConsolidationRuntime(dream_repository=dream_repo, ranker=ranker, conversation_store=conv_store)
    res = runtime.consolidate_owner(team_id=TEAM, owner_scope_key=ALICE, now_utc=_iso(-15))
    assert res.episodes_committed == 1
    topic = dream_repo.list_topics(team_id=TEAM, owner_scope_key=ALICE)[0]
    assert ranker.rank(team_id=TEAM, owner_scope_key=ALICE, query="quantumflux").candidates == ()

    # Seed the current turn that drags conv_ref_old and uses a rare user cue word 'quantumflux'
    # alongside a secret on line 2 (which MUST be redacted and never stored as a cue!).
    _seed_turn(
        settings, art_dir, person=ALICE, conversation_id="conv_drag_now", task_id="drag_t1",
        problem_text="Check our quantumflux failover checklist from the referenced thread.\nDB_PASS_PROD=dragsecret99",
        created_at_iso=_iso(-1),
    )

    fake_agent = SimpleNamespace(
        id="lead_1",
        team_id=TEAM,
        is_team_lead=True,
        logger=logging.getLogger("test.drag_cues"),
        stores=SimpleNamespace(
            conversation_store=conv_store,
            dream_topic_repository=dream_repo,
            dream_recall_ranker=ranker,
        ),
        task_manager=_make_dummy_task_manager(),
        strands_runtime=SimpleNamespace(context_engine=None),
        _people_directory=SimpleNamespace(store=people_store),
    )
    req = ContextAssemblyRequest(
        incoming_content=Task(
            task_id="drag_t1",
            task_type=MessageMetaType.REQUEST,
            problem_statement="Check our quantumflux failover checklist from the referenced thread.\nDB_PASS_PROD=dragsecret99",
            referenced_conversations=[ConversationReferenceV1(conversation_id="conv_ref_old")],
        ),
        incoming_header=None,
        incoming_meta=MessageMeta(
            from_agent_name=ALICE,
            conversation_id="conv_drag_now",
            requester_type=RequesterType.USER_REQUESTER,
            gateway_context=GatewayContext(canonical_user_id=ALICE),
        ),
        incoming_message_json="{}",
        identity_meta=MessageMeta(
            from_agent_name=ALICE,
            conversation_id="conv_drag_now",
            requester_type=RequesterType.USER_REQUESTER,
            gateway_context=GatewayContext(canonical_user_id=ALICE),
        ),
        execution_task_id="drag_t1",
    )

    import custom_agents.context_engine.thread_references as tr_mod
    orig_resolve_people = tr_mod._resolve_people_store_for_agent
    orig_verified = None
    try:
        tr_mod._resolve_people_store_for_agent = lambda _a: people_store
        import custom_agents.access_runtime as ar_mod
        orig_verified = ar_mod.verified_meta_person_id
        ar_mod.verified_meta_person_id = lambda _a, _m: ALICE
        cards_text = build_thread_reference_cards_for_agent(fake_agent, req)
    finally:
        tr_mod._resolve_people_store_for_agent = orig_resolve_people
        if orig_verified is not None:
            import custom_agents.access_runtime as ar_mod
            ar_mod.verified_meta_person_id = orig_verified

    assert "<referenced_thread" in cards_text
    all_cues = dream_repo.list_cues(team_id=TEAM, owner_scope_key=ALICE, topic_id=topic.topic_id)
    assert all("dragsecret99" not in c.cue_word for c in all_cues)
    confirmed = [
        c
        for c in all_cues
        if c.origin == "confirmed" and c.cue_word == "quantumflux"
    ]
    assert len(confirmed) == 1
    assert confirmed[0].source_conversation_id == "conv_drag_now"
    assert confirmed[0].source_turn_index == 1

    # Ranker immediately matches the topic on 'quantumflux'!
    ranked_after = ranker.rank(team_id=TEAM, owner_scope_key=ALICE, query="quantumflux")
    assert [c.topic.topic_id for c in ranked_after.candidates] == [topic.topic_id]

    # Deleting conv_drag_now via HistoryCleanupRepository erases the confirmed cue cleanly!
    cleanup_repo = HistoryCleanupRepository(settings)
    sel, _ = select_conversation_turns(
        cleanup_repo.person_turns(ALICE, ["conv_drag_now"]),
        limit_at=_iso(24),
        selected_at=_iso(24),
        excluded=("other",),
    )
    plan = HistoryCleanupPlanV1(
        order_id=f"ord_drag_{uuid4().hex[:8]}",
        team_id=TEAM,
        person_id=ALICE,
        actor_agent_id="lead_1",
        actor_agent_type="TeamArchitect",
        source_task_id="src_drag_clean",
        authority_mode="agreement",
        what="conversations",
        created_at=_iso(0),
        expires_at=_iso(24),
        selected_at=_iso(24),
        conversations=tuple(sel),
    )
    cleanup_repo.save_plan(plan, at=BASE_TIME)
    cleanup_repo.start_deleting(plan.order_id, approval={"mode": "agreement"}, artifact_paths=[], at=BASE_TIME)
    cleanup_repo.delete_manager_records(plan, task_ids=[], turn_task_ids=["drag_t1"])

    assert ranker.rank(team_id=TEAM, owner_scope_key=ALICE, query="quantumflux").candidates == ()


def test_recall_topic_history_access_redirects_taint_changed_since_and_readonly_subagent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """recall_topic_history enforces TeamLead-only private access, redirects, taint propagation, and per-resource Changed-since authorization."""

    # 1. Catalog and read-only subagent allowlist verification!
    assert "recall_topic_history" in READONLY_SUBAGENT_ALLOWED_TOOLS
    assert any(getattr(t, "tool_name", getattr(t, "__name__", "")) == "recall_topic_history" for t in CONVERSATIONS_PROVIDER.tools)

    settings, art_dir = _make_storage(tmp_path, "recall_tool.db")
    conv_store = ConversationStore(db_path=str(tmp_path / "recall_tool.db"), artifacts_dir=str(art_dir), storage_settings=settings)
    dream_repo = create_dream_topic_repository(settings)
    ranker = DreamRecallRanker(dream_repo)
    obj_repo = create_objective_repository(settings)
    kb_repo = create_knowledge_repository(settings)
    sched_store = ScheduleStore(storage_settings=settings, default_cron_timezone="UTC")
    artifact_repo = create_artifact_repository(settings)
    people_store = _StubPeopleStore()
    people_store.upsert_person(person_id=ALICE, display_name="Alice", team_id=TEAM, standing=PersonStanding.ACTIVE)
    people_store.upsert_person(person_id=BOB, display_name="Bob", team_id=TEAM, standing=PersonStanding.ACTIVE)

    # Seed linked records for Alice (updated AFTER topic last_active_at_utc = _iso(-10)) AND Bob (foreign/forbidden)!
    _seed_turn(settings, art_dir, person=ALICE, conversation_id="conv_alice_linked", task_id="al_1", problem_text="Updated alice conv", created_at_iso=_iso(-2))
    _seed_turn(settings, art_dir, person=BOB, conversation_id="conv_bob_foreign", task_id="bo_1", problem_text="Bob secret conv", created_at_iso=_iso(-1))

    obj_repo.insert_objective(
        ObjectiveRecord(
            objective_id="obj_alice_upd",
            title="Alice Goal",
            desired_outcome="Done",
            why="Why",
            horizon=ObjectiveHorizon.FINITE,
            owner_agent_id="lead_1",
            owner_canonical_user_id=ALICE,
            team_id=TEAM,
            updated_at=_iso(-2),
            success_criteria=[ObjectiveSuccessCriterion(criterion_id="c1", description="Pass")],
        )
    )
    obj_repo.insert_objective(
        ObjectiveRecord(
            objective_id="obj_bob_priv",
            title="Bob Goal",
            desired_outcome="Secret",
            why="Why",
            horizon=ObjectiveHorizon.FINITE,
            owner_agent_id="lead_1",
            owner_canonical_user_id=BOB,
            team_id=TEAM,
            updated_at=_iso(-1),
            success_criteria=[ObjectiveSuccessCriterion(criterion_id="c2", description="Pass")],
        )
    )

    kb_svc = KnowledgeService(kb_repo, settings=KnowledgeSettings(enabled=True))
    alice_actor = KnowledgeActor(kind=ActorKind.PERSON, actor_id=ALICE, team_id=TEAM, work_person_id=ALICE)
    bob_actor = KnowledgeActor(kind=ActorKind.PERSON, actor_id=BOB, team_id=TEAM, work_person_id=BOB)
    alice_page = kb_svc.write(
        alice_actor, "personal/alice-notes",
        DraftInput(title="Alice Notes", summary="S", body="B", page_type="how-to"),
    ).page
    bob_page = kb_svc.write(
        bob_actor, "personal/bob-notes",
        DraftInput(title="Bob Notes", summary="S", body="B", page_type="how-to"),
    ).page
    assert alice_page is not None and bob_page is not None

    sched_store.add(
        ScheduledMessage(
            schedule_id="sched_alice_upd",
            schedule_name="Alice Schedule",
            payload=Task(task_type="request", problem_statement="Run check"),
            payload_meta=MessageMeta(
                from_agent_name="gateway",
                requester_type=RequesterType.USER_REQUESTER,
                gateway_context=GatewayContext(canonical_user_id=ALICE),
            ),
            interval_ms=3600_000,
        ),
        claim_team_id=TEAM,
        owner_vouched=True,
    )
    sched_store.add(
        ScheduledMessage(
            schedule_id="sched_bob_priv",
            schedule_name="Bob Schedule",
            payload=Task(task_type="request", problem_statement="Bob check"),
            payload_meta=MessageMeta(
                from_agent_name="gateway",
                requester_type=RequesterType.USER_REQUESTER,
                gateway_context=GatewayContext(canonical_user_id=BOB),
            ),
            interval_ms=3600_000,
        ),
        claim_team_id=TEAM,
        owner_vouched=True,
    )

    # Seed two Alice topics and merge source -> target to test redirect resolution!
    _seed_turn(settings, art_dir, person=ALICE, conversation_id="conv_topic_src", task_id="ts_1", problem_text="topic: Legacy Store\nOld notes.", created_at_iso=_iso(-20))
    _seed_turn(settings, art_dir, person=ALICE, conversation_id="conv_topic_dst", task_id="td_1", problem_text="topic: Primary Store\nUse Postgres.", created_at_iso=_iso(-18))
    _seed_turn(settings, art_dir, person=ALICE, conversation_id="conv_topic_dst", task_id="td_2", problem_text="topic: Primary Store\nSwitch to SQLite.", created_at_iso=_iso(-12))

    c_src = dream_repo.commit_episode_with_turn_guards(
        team_id=TEAM, owner_scope_key=ALICE, conversation_id="conv_topic_src", turn_indices=[1], topic_id=None,
        create_title="Legacy Store", create_slug="legacy-store", episode_title="Legacy Store", episode_summary="Legacy.",
        now_utc=_iso(-20),
    )
    c_dst1 = dream_repo.commit_episode_with_turn_guards(
        team_id=TEAM, owner_scope_key=ALICE, conversation_id="conv_topic_dst", turn_indices=[1], topic_id=None,
        create_title="Primary Store", create_slug="primary-store", episode_title="Primary Store", episode_summary="Picked Postgres.",
        decisions=[
            DreamDecisionMutation(
                decision_key="db", decision_text="Use Postgres for db", action="active",
                source_conversation_id="conv_topic_dst", source_turn_index=1,
            )
        ],
        now_utc=_iso(-18),
    )
    c_dst2 = dream_repo.commit_episode_with_turn_guards(
        team_id=TEAM, owner_scope_key=ALICE, conversation_id="conv_topic_dst", turn_indices=[2],
        topic_id=c_dst1.topic_id, episode_title="Primary Store", episode_summary="Switched to SQLite.",
        decisions=[
            DreamDecisionMutation(
                decision_key="db", decision_text="Use SQLite for db", action="supersede",
                source_conversation_id="conv_topic_dst", source_turn_index=2,
            )
        ],
        linked_records={
            "conversation_ids": ["conv_alice_linked", "conv_bob_foreign", "conv_deleted_missing"],
            "objective_ids": ["obj_alice_upd", "obj_bob_priv", "obj_missing"],
            "kb_page_ids": [alice_page.page_id, bob_page.page_id, "kb_missing"],
            "schedule_ids": ["sched_alice_upd", "sched_bob_priv", "sched_missing"],
        },
        now_utc=_iso(-10),
    )
    assert c_src.committed and c_dst1.committed and c_dst2.committed
    dream_repo.merge_topics(team_id=TEAM, owner_scope_key=ALICE, source_topic_id=str(c_src.topic_id), target_topic_id=str(c_dst1.topic_id), now_utc=_iso(-10))
    # Reset last_active_at_utc to _iso(-10) so our newer _iso(-2) updates appear in default changed_since!
    dream_repo.update_topic(team_id=TEAM, owner_scope_key=ALICE, topic_id=str(c_dst1.topic_id), last_active_at_utc=_iso(-10), now_utc=_iso(-10))

    # Also seed a tainted topic for Alice to verify taint classification + offloader provenance!
    _seed_turn(
        settings, art_dir, person=ALICE, conversation_id="conv_tainted_hist", task_id="th_1",
        problem_text="topic: Untrusted Feed\nFetched payload.", external_content_tainted=True, taint_sources=("web_fetch",),
    )
    c_taint = dream_repo.commit_episode_with_turn_guards(
        team_id=TEAM, owner_scope_key=ALICE, conversation_id="conv_tainted_hist", turn_indices=[1], topic_id=None,
        create_title="Untrusted Feed", create_slug="untrusted-feed", episode_title="Untrusted Feed", episode_summary="Fetched.",
        external_content_tainted=True, taint_sources=("web_fetch",), now_utc=_iso(-5),
    )
    assert c_taint.committed

    import custom_agents.dream_recall_tools as drt_mod
    import custom_tools.providers.context_memory as cm_mod

    monkeypatch.setattr(drt_mod, "_resolve_people_store_for_agent", lambda _a: people_store)

    def _make_agent(is_lead: bool) -> Any:
        return SimpleNamespace(
            id="lead_1" if is_lead else "worker_1",
            team_id=TEAM,
            is_team_lead=is_lead,
            logger=logging.getLogger("test.recall_tool"),
            task_manager=SimpleNamespace(objective_repository=obj_repo),
            stores=SimpleNamespace(
                conversation_store=conv_store,
                dream_topic_repository=dream_repo,
                dream_recall_ranker=ranker,
                knowledge_repository=kb_repo,
                schedule_store=sched_store,
                artifact_repository=artifact_repo,
            ),
        )

    # A. Worker agent refused!
    set_agent_ref(_make_agent(is_lead=False))
    monkeypatch.setattr(cm_mod, "_current_private_history_owner", lambda _a: ALICE)
    worker_out = json.loads(recall_topic_history(topic_id=str(c_dst1.topic_id)))
    assert worker_out["error"] == "recall_topic_history_team_lead_only"
    assert classify_tool_call("recall_topic_history", tool_result=worker_out) == (False, [])

    # B. Unverified caller refused!
    set_agent_ref(_make_agent(is_lead=True))
    monkeypatch.setattr(cm_mod, "_current_private_history_owner", lambda _a: None)
    unv_out = json.loads(recall_topic_history(topic_id=str(c_dst1.topic_id)))
    assert unv_out["error"] == "conversation_history_requires_registered_user"

    # C. Cross-owner isolation: Bob gets clean topic_not_found on Alice's topic!
    monkeypatch.setattr(cm_mod, "_current_private_history_owner", lambda _a: BOB)
    bob_out = json.loads(recall_topic_history(topic_id=str(c_dst1.topic_id)))
    assert bob_out["error"] == "topic_not_found"

    # D. Alice querying merged source topic_id resolves redirect -> Primary Store, returns bi-temporal decisions
    #    AND strictly authorized 'changed_since' deltas (Alice's records ONLY; Bob's & missing records silently omitted!).
    monkeypatch.setattr(cm_mod, "_current_private_history_owner", lambda _a: ALICE)
    alice_out = json.loads(recall_topic_history(topic_id=str(c_src.topic_id)))
    assert alice_out["returned"] == 1
    assert alice_out["external_content_tainted"] is False
    t_entry = alice_out["topics"][0]
    assert t_entry["topic_id"] == str(c_dst1.topic_id)
    assert t_entry["redirected_from_topic_id"] == str(c_src.topic_id)
    dec_statuses = {d["decision_text"]: d["status"] for d in t_entry["decisions"]}
    assert dec_statuses["Use SQLite for db"] == "active"
    assert dec_statuses["Use Postgres for db"] == "superseded"

    changed_ids = {(item["kind"], item["record_id"]) for item in t_entry["changed_since"]}
    assert ("conversation", "conv_alice_linked") in changed_ids
    assert ("objective", "obj_alice_upd") in changed_ids
    assert ("kb_page", alice_page.page_id) in changed_ids
    assert ("schedule", "sched_alice_upd") in changed_ids
    # Bob's private resources and missing resources MUST NEVER appear!
    assert all(rec_id not in {
        "conv_bob_foreign", "conv_deleted_missing", "obj_bob_priv", "obj_missing",
        bob_page.page_id, "kb_missing", "sched_bob_priv", "sched_missing",
    } for _k, rec_id in changed_ids)
    # Clean call classifies untainted!
    assert classify_tool_call("recall_topic_history", tool_result=alice_out) == (False, [])

    # E. Tainted topic classifies tainted AND ToolResultOffloader stamps manifest provenance!
    tainted_out = json.loads(recall_topic_history(topic_id=str(c_taint.topic_id)))
    assert tainted_out["external_content_tainted"] is True
    is_ext, t_srcs = classify_tool_call("recall_topic_history", tool_result=tainted_out)
    assert is_ext is True and t_srcs

    offloader = TaskAwareWorkspaceStorage(artifact_root=art_dir / "offloaded", team_id=TEAM)
    saved_meta = offloader.write_artifact(
        result=tainted_out,
        identity={"task_id": "t_off_1", "team_id": TEAM, "agent_id": "lead_1"},
        tool_name="recall_topic_history",
        tool_use_id="tu_1",
        reason="size_limit",
        details={},
    )
    manifest = json.loads(Path(saved_meta["artifact_manifest_path"]).read_text(encoding="utf-8"))
    assert manifest["external_content_tainted"] is True
    assert manifest["provenance_recorded_clean"] is False

    # F. Departed/inactive standing refuses access fail-closed!
    people_store.upsert_person(person_id=ALICE, display_name="Alice", team_id=TEAM, standing=PersonStanding.DISABLED)
    departed_out = json.loads(recall_topic_history(topic_id=str(c_dst1.topic_id)))
    assert departed_out["error"] == "topic_history_access_refused"


def test_upgraded_search_past_threads_enriches_with_dream_topics_and_taint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """search_past_threads incorporates ranked Dream topic matches cleanly and propagates Dream topic taint."""

    settings, art_dir = _make_storage(tmp_path, "search_threads_dream.db")
    conv_store = ConversationStore(db_path=str(tmp_path / "search_threads_dream.db"), artifacts_dir=str(art_dir), storage_settings=settings)
    dream_repo = create_dream_topic_repository(settings)
    ranker = DreamRecallRanker(dream_repo)

    _seed_turn(
        settings, art_dir, person=ALICE, conversation_id="conv_search_clean", task_id="sc_1",
        problem_text="topic: Payment Gateway\nUse Stripe for checkout retries.", created_at_iso=_iso(-5),
    )
    _seed_turn(
        settings, art_dir, person=ALICE, conversation_id="conv_search_taint", task_id="st_1",
        problem_text="topic: External Webhook\nInspect hyperion webhook payload.",
        external_content_tainted=True, taint_sources=("web_fetch",), created_at_iso=_iso(-4),
    )
    runtime = DreamConsolidationRuntime(dream_repository=dream_repo, ranker=ranker, conversation_store=conv_store)
    runtime.consolidate_owner(team_id=TEAM, owner_scope_key=ALICE, now_utc=_iso(0))

    import custom_tools.providers.context_memory as cm_mod

    monkeypatch.setattr(cm_mod, "_current_private_history_owner", lambda _a: ALICE)

    agent = SimpleNamespace(
        id="lead_1",
        team_id=TEAM,
        is_team_lead=True,
        logger=logging.getLogger("test.search_dream"),
        stores=SimpleNamespace(
            conversation_store=conv_store,
            dream_topic_repository=dream_repo,
            dream_recall_ranker=ranker,
        ),
    )
    set_agent_ref(agent)

    clean_res = json.loads(search_past_threads(query="Stripe checkout"))
    assert clean_res["external_content_tainted"] is False
    assert "dream_topics" in clean_res and len(clean_res["dream_topics"]) >= 1
    assert clean_res["dream_topics"][0]["slug"] == "payment-gateway"
    assert clean_res["threads"] and "dream_topic_ids" in clean_res["threads"][0]
    assert classify_tool_call("search_past_threads", tool_result=clean_res) == (False, [])

    taint_res = json.loads(search_past_threads(query="hyperion webhook"))
    assert taint_res["external_content_tainted"] is True
    assert taint_res.get("tainted_topic_ids")
    assert taint_res["dream_topics"][0]["active_decisions"] == []
    is_ext, srcs = classify_tool_call("search_past_threads", tool_result=taint_res)
    assert is_ext is True and srcs

    # Backward compatibility: when dream stores are None, search_past_threads still works with zero dream_topics key!
    agent_no_dream = SimpleNamespace(
        id="lead_1",
        team_id=TEAM,
        is_team_lead=True,
        logger=logging.getLogger("test.search_no_dream"),
        stores=SimpleNamespace(conversation_store=conv_store),
    )
    set_agent_ref(agent_no_dream)
    plain_res = json.loads(search_past_threads(query="Stripe"))
    assert "dream_topics" not in plain_res
    assert plain_res["returned"] >= 1
