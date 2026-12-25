"""Tests for bounded pre-compaction memory-review enqueueing and memory(action='clear_summary')."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest

from custom_agents.agent_runtime_state import AgentStoreRegistry
from custom_agents.conversation_compaction.base import ConversationCompactionConfig
from custom_agents.conversation_compaction.heuristic_compactor import (
    HeuristicSlidingWindowCompactor,
)
from custom_agents.conversation_store import ConversationStore
from custom_agents.memory_review_runtime import (
    CONVERSATION_WINDOW_REVIEW_KIND,
    FACT_SUMMARY_REVIEW_KIND,
    MAX_PENDING_PRE_COMPACTION_JOBS_PER_CONVERSATION,
    enqueue_conversation_window_review_job,
    enqueue_fact_summary_review_job,
    enqueue_pinned_memory_audit_job,
    enqueue_pre_compaction_review_job,
)
from custom_agents.memory_review_store import MemoryReviewStore
from custom_agents.turn_provenance import ORIGIN_PERSON
from custom_messages.contracts.routing_v1 import GatewayContext, MessageMeta
from custom_messages.contracts.runtime_v1 import MEM_REVIEW_AGENT_TYPE
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType, RequesterType
from custom_tools.providers.memory import memory
from custom_tools.tool_results import result_text
from storage.config import resolve_storage_settings
from storage.conversation_repository import (
    TURN_MEMORY_REVIEW_QUEUED,
    TURN_MEMORY_REVIEW_UNREVIEWED,
)
from storage.pinned_memory_repository import (
    SqlitePinnedMemoryRepository,
    create_pinned_memory_repository,
    fact_text_sha256,
    pinned_memory_record_digest,
)
from tests.change_approval_support import SignedTaskManager, use_signed_contexts
from tests.knowledge_support import BACKENDS, knowledge_storage
from tests.memory_support import SYSTEM_MEMORY_WRITER
from tests.task_work_support import set_agent_ref

PERSON = "usr_clear_summary"
TEAM = "team_cp3c"
MEMORY_CONFIG = {
    "coremem": {"max_facts_per_team": 20, "automatic_creation": True},
    "usermem": {"max_facts_per_user": 20, "automatic_creation": True},
    "review": {
        "enabled": True,
        "periodic_turn_interval": 15,
        "sliding_window_overlap_turns": 2,
        "fact_summary_min_chars": 120,
        "fact_summary_max_chars": 80,
    },
}


def _call_memory(**kwargs) -> tuple[bool, dict]:
    raw = memory(**kwargs)
    if isinstance(raw, dict):
        return raw.get("status") == "success", json.loads(result_text(raw))
    return True, json.loads(raw)


def _seed_conversation(conv_store: ConversationStore, *, conv_id: str, count: int) -> None:
    conv_store.ensure_thread(
        conversation_id=conv_id,
        team_id=TEAM,
        owner_canonical_user_id=PERSON,
        owner_agent_id="lead_1",
        owner_agent_name="TeamLead",
        requester_name=PERSON,
        requester_id=PERSON,
        root_task_id=f"{conv_id}_t1",
    )
    for idx in range(1, count + 1):
        tid = f"{conv_id}_t{idx}"
        conv_store.append_turn(
            conversation_id=conv_id,
            task_id=tid,
            followup_to_task_id=f"{conv_id}_t{idx - 1}" if idx > 1 else None,
            owner_agent_id="lead_1",
            requester_name=PERSON,
            requester_id=PERSON,
            requester_type=RequesterType.USER_REQUESTER.value,
            correlation_id=f"corr_{tid}",
            problem_text=f"Turn {idx}: discuss project plan details and milestones.",
            gateway_context=GatewayContext(canonical_user_id=PERSON, delivery_mode="interactive").model_dump(
                mode="json"
            ),
            task_status="accepted",
            owner_canonical_user_id=PERSON,
        )
        conv_store.update_turn_completion(
            task_id=tid,
            task_status="completed",
            final_answer_text=f"Answer {idx}: noted project milestone {idx}.",
            turn_summary_text=f"Summary {idx}",
            origin_class=ORIGIN_PERSON,
            external_content_tainted=False,
        )


def test_pre_compaction_hook_enqueues_bounded_deduplicated_review_and_fails_open(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Batch compaction enqueues one bounded pre_compaction review job before advancing epochs, deduplicates, caps, and fails open."""
    db_path = str(tmp_path / "pre_compact.db")
    log = logging.getLogger("test_pre_compact")
    conv_store = ConversationStore(db_path=db_path, logger=log, artifacts_dir=tmp_path / "artifacts")
    review_store = MemoryReviewStore(db_path=db_path, logger=log)

    _seed_conversation(conv_store, conv_id="conv_compact", count=8)

    enqueued_refs = []

    def _hook(store, thread, turns_to_compact):
        ref = enqueue_pre_compaction_review_job(
            memory_review_store=review_store,
            conversation_store=store,
            team_id=TEAM,
            named_agent_type="TeamLead",
            agent_id="lead_1",
            thread=thread,
            turns_to_compact=turns_to_compact,
            memory_config=MEMORY_CONFIG,
            is_team_lead=True,
            logger=log,
        )
        if ref is not None:
            enqueued_refs.append(ref)

    compactor = HeuristicSlidingWindowCompactor(
        config=ConversationCompactionConfig(
            min_recent_turns=4,
            target_recent_turns=4,
            min_batch_turns=2,
            pre_compaction_review_hook=_hook,
        ),
        logger=log,
    )
    result = compactor.compact_if_needed(
        store=conv_store,
        conversation_id="conv_compact",
        force=True,
    )
    assert result.compacted is True
    assert result.through_turn_index == 4
    assert len(enqueued_refs) == 1

    job = review_store.get_review_job(enqueued_refs[0].job_id)
    assert job is not None
    assert job.source_payload["trigger"] == "pre_compaction"
    assert job.source_payload["reviewed_turn_range"]["unreviewed_turn_indexes"] == [1, 2, 3, 4]

    # Compacted turns 1..4 are marked queued; suffix turns 5..8 remain unreviewed.
    all_turns = conv_store.get_conversation_turns(conversation_id="conv_compact", start_turn=1, limit=10)
    assert [t["memory_review_status"] for t in all_turns[:4]] == [TURN_MEMORY_REVIEW_QUEUED] * 4
    assert [t["memory_review_status"] for t in all_turns[4:]] == [TURN_MEMORY_REVIEW_UNREVIEWED] * 4

    # Crash-recovery deduplication: if turn markers were reset to unreviewed while the pending job still exists,
    # re-running enqueue_pre_compaction_review_job repairs markers without creating a duplicate job.
    with conv_store._repository._connect() as conn:
        conn.execute(
            "UPDATE conversation_task_links SET memory_review_status = ? WHERE conversation_id = ? AND turn_index <= 4",
            (TURN_MEMORY_REVIEW_UNREVIEWED, "conv_compact"),
        )
        conn.commit()
    thread = conv_store.get_thread("conv_compact")
    assert thread is not None
    reloaded_turns = conv_store.get_conversation_turns(conversation_id="conv_compact", start_turn=1, limit=10)
    dup = enqueue_pre_compaction_review_job(
        memory_review_store=review_store,
        conversation_store=conv_store,
        team_id=TEAM,
        named_agent_type="TeamLead",
        agent_id="lead_1",
        thread=thread,
        turns_to_compact=reloaded_turns[:4],
        memory_config=MEMORY_CONFIG,
        is_team_lead=True,
        logger=log,
    )
    assert dup is None
    repaired = conv_store.get_conversation_turns(conversation_id="conv_compact", start_turn=1, limit=4)
    assert all(t["memory_review_status"] == TURN_MEMORY_REVIEW_QUEUED for t in repaired)

    # Queue cap: once MAX_PENDING_PRE_COMPACTION_JOBS_PER_CONVERSATION pending jobs exist, no more are queued.
    for extra in range(MAX_PENDING_PRE_COMPACTION_JOBS_PER_CONVERSATION):
        review_store.enqueue_review_job(
            owner_team_id=TEAM,
            owner_named_agent_type=MEM_REVIEW_AGENT_TYPE,
            task_id=f"extra_task_{extra}",
            conversation_id="conv_compact",
            turn_index=99 + extra,
            source_payload={
                "review_kind": CONVERSATION_WINDOW_REVIEW_KIND,
                "canonical_user_id": PERSON,
                "reviewed_turn_range": {"start": 90 + extra, "end": 90 + extra},
            },
        )
    capped = enqueue_pre_compaction_review_job(
        memory_review_store=review_store,
        conversation_store=conv_store,
        team_id=TEAM,
        named_agent_type="TeamLead",
        agent_id="lead_1",
        thread=thread,
        turns_to_compact=all_turns[4:],
        memory_config=MEMORY_CONFIG,
        is_team_lead=True,
        logger=log,
    )
    assert capped is None

    # Fail-open: a raising pre-compaction hook logs a warning and never blocks compaction.
    _seed_conversation(conv_store, conv_id="conv_failopen", count=8)

    def _boom(_store, _thread, _turns):
        raise RuntimeError("review store temporarily locked")

    failopen_compactor = HeuristicSlidingWindowCompactor(
        config=ConversationCompactionConfig(
            min_recent_turns=4,
            target_recent_turns=4,
            min_batch_turns=2,
            pre_compaction_review_hook=_boom,
        ),
        logger=log,
    )
    with caplog.at_level(logging.WARNING, logger="test_pre_compact"):
        res2 = failopen_compactor.compact_if_needed(
            store=conv_store,
            conversation_id="conv_failopen",
            force=True,
        )
    assert res2.compacted is True
    assert any("event=pre_compaction_memory_review_failed" in r.message for r in caplog.records)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("bank", ["usermem", "coremem"])
def test_clear_summary_preserves_fact_invalidates_layer2_and_declines_resummary(
    backend: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bank: str
) -> None:
    """clear_summary drops summary_text without touching fact_text/updated_at_utc/record_digest/events, invalidates Layer 2, and declines re-summary until text changes."""
    use_signed_contexts(monkeypatch)
    log = logging.getLogger("test_clear_summary")
    with knowledge_storage(backend, tmp_path) as storage:
        conv_store = ConversationStore(
            db_path=str(tmp_path / f"clear_summary_{bank}.db"),
            logger=log,
            artifacts_dir=tmp_path / "artifacts",
            storage_settings=storage,
        )
        review_store = MemoryReviewStore(
            db_path=str(tmp_path / f"clear_summary_{bank}.db"),
            logger=log,
            storage_settings=storage,
        )
        pinned_repo = create_pinned_memory_repository(storage, logger=log)

        long_fact = (
            "Production deployments require two peer approvals, a green staging smoke run, "
            "and a 15-minute canary window before promoting to 100 percent traffic."
        )
        if bank == "coremem":
            created = pinned_repo.create_coremem(
                writer=SYSTEM_MEMORY_WRITER,
                team_id=TEAM,
                fact_text=long_fact,
                capacity=20,
            )
        else:
            created = pinned_repo.create_usermem(
                writer=SYSTEM_MEMORY_WRITER,
                canonical_user_id=PERSON,
                fact_text=long_fact,
                capacity=20,
            )
        fact_before = created.fact
        digest_before = pinned_memory_record_digest(fact_before)
        updated_before = fact_before.updated_at_utc

        if bank == "coremem":
            summarized = pinned_repo.summarize_coremem(
                team_id=TEAM,
                memory_id=fact_before.memory_id,
                summary_text="Bad summary that omitted canary window.",
                expected_record_digest=digest_before,
                max_summary_chars=120,
                allowed_fact_text_hashes=(fact_text_sha256(long_fact),),
            )
        else:
            summarized = pinned_repo.summarize_usermem(
                canonical_user_id=PERSON,
                memory_id=fact_before.memory_id,
                summary_text="Bad summary that omitted canary window.",
                expected_record_digest=digest_before,
                max_summary_chars=120,
                allowed_fact_text_hashes=(fact_text_sha256(long_fact),),
            )
        assert summarized is not None
        assert summarized.has_current_summary() is True

        _seed_conversation(conv_store, conv_id="conv_l2", count=1)
        conv_store.commit_context_epoch(
            conversation_id="conv_l2",
            expected_epoch_id=None,
            through_turn_index=1,
            preserved_suffix_start_turn=2,
            summary_markdown="Epoch 1",
            summary_json={"summary_markdown": "Epoch 1"},
            base_snapshot_json={"version": 1, "rendered_text": "cached"},
            compactor_type="heuristic_sliding_window",
            trigger="manual",
            owner_canonical_user_id=PERSON,
        )
        epoch_before = conv_store.get_latest_context_epoch("conv_l2")
        assert epoch_before is not None and epoch_before["base_snapshot_json"] is not None

        with pinned_repo._connect() as conn:  # type: ignore[attr-defined]
            events_before = conn.execute("SELECT COUNT(*) FROM pinned_memory_fact_events").fetchone()[0]

        audit_job = enqueue_pinned_memory_audit_job(
            memory_review_store=review_store,
            pinned_memory_repository=pinned_repo,
            team_id=TEAM,
            named_agent_type=MEM_REVIEW_AGENT_TYPE,
            agent_id="memreview_1",
            memory_config=MEMORY_CONFIG,
            bank=bank,
            canonical_user_id=PERSON,
        )
        assert audit_job is not None

        reviewer = SimpleNamespace(
            id="memreview_1",
            name="MemReviewAgent",
            team_id=TEAM,
            named_agent_type=MEM_REVIEW_AGENT_TYPE,
            logger=log,
            memory_config=MEMORY_CONFIG,
            authorization_config={"enabled": False},
            task_manager=SignedTaskManager(team_id=TEAM, person_id=PERSON, storage_settings=storage),
            stores=AgentStoreRegistry(
                conversation_store=conv_store,
                memory_review_store=review_store,
                pinned_memory_repository=pinned_repo,
            ),
        )
        review_store.bind_review_job_dispatch_task(
            audit_job.job_id,
            dispatch_task_id=str(reviewer.task_manager.current_task_id),
        )
        set_agent_ref(reviewer)
        try:
            ok, payload = _call_memory(
                action="clear_summary",
                bank=bank,
                memory_id=fact_before.memory_id,
                record_digest=digest_before,
                review_job_id=audit_job.job_id,
            )
        finally:
            set_agent_ref(None)

        assert ok is True, payload
        assert payload["ok"] is True
        assert payload["summary_text"] is None
        assert payload["record_digest"] == digest_before

        rows = (
            pinned_repo.list_coremem(team_id=TEAM)
            if bank == "coremem"
            else pinned_repo.list_usermem(canonical_user_id=PERSON)
        )
        assert len(rows) == 1
        after = rows[0]
        assert after.fact_text == long_fact
        assert after.updated_at_utc == updated_before
        assert pinned_memory_record_digest(after) == digest_before
        assert after.summary_text is None
        assert after.has_current_summary() is False
        assert after.summary_declined_sha256 == fact_text_sha256(long_fact)

        with pinned_repo._connect() as conn:  # type: ignore[attr-defined]
            events_after = conn.execute("SELECT COUNT(*) FROM pinned_memory_fact_events").fetchone()[0]
        assert events_after == events_before

        epoch_after = conv_store.get_latest_context_epoch("conv_l2")
        assert epoch_after is not None
        assert epoch_after["base_snapshot_json"] is None
        assert epoch_after["rebake_required"] is True
        assert epoch_after["rebake_reason"] == "memory_summary_cleared"

        enqueued_again = enqueue_fact_summary_review_job(
            memory_review_store=review_store,
            pinned_memory_repository=pinned_repo,
            team_id=TEAM,
            named_agent_type="TeamLead",
            agent_id="lead_1",
            is_team_lead=True,
            task=Task(task_id="t_after", task_type=MessageMetaType.REQUEST, problem_statement="hi"),
            msg_meta=MessageMeta(
                conversation_id="conv_l2",
                requester_type=RequesterType.USER_REQUESTER,
                gateway_context=GatewayContext(canonical_user_id=PERSON),
            ),
            canonical_user_id=PERSON,
            task_status="completed",
            memory_config=MEMORY_CONFIG,
            bank=bank,
        )
        assert enqueued_again is None

        updated_text = long_fact + " Notify on-call before promoting."
        if bank == "coremem":
            pinned_repo.replace_coremem(
                writer=SYSTEM_MEMORY_WRITER,
                team_id=TEAM,
                memory_id=after.memory_id,
                fact_text=updated_text,
                expected_record_digest=digest_before,
            )
        else:
            pinned_repo.replace_usermem(
                writer=SYSTEM_MEMORY_WRITER,
                canonical_user_id=PERSON,
                memory_id=after.memory_id,
                fact_text=updated_text,
                expected_record_digest=digest_before,
            )
        enqueued_after_edit = enqueue_fact_summary_review_job(
            memory_review_store=review_store,
            pinned_memory_repository=pinned_repo,
            team_id=TEAM,
            named_agent_type="TeamLead",
            agent_id="lead_1",
            is_team_lead=True,
            task=Task(task_id="t_after2", task_type=MessageMetaType.REQUEST, problem_statement="hi"),
            msg_meta=MessageMeta(
                conversation_id="conv_l2",
                requester_type=RequesterType.USER_REQUESTER,
                gateway_context=GatewayContext(canonical_user_id=PERSON),
            ),
            canonical_user_id=PERSON,
            task_status="completed",
            memory_config=MEMORY_CONFIG,
            bank=bank,
        )
        assert enqueued_after_edit is not None


def test_clear_summary_enforces_stale_digest_and_memreview_job_scoping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """clear_summary rejects stale record_digest and enforces MemReviewAgent job scoping while allowing TeamLead."""
    use_signed_contexts(monkeypatch)
    db_path = str(tmp_path / "clear_summary_scope.db")
    log = logging.getLogger("test_clear_summary_scope")
    conv_store = ConversationStore(db_path=db_path, logger=log, artifacts_dir=tmp_path / "artifacts")
    review_store = MemoryReviewStore(db_path=db_path, logger=log)
    pinned_repo = SqlitePinnedMemoryRepository(db_path, logger=log)
    storage = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": db_path}})

    long_fact = "Always keep staging and production credentials in separate vaults with independent rotation schedules."
    fact = pinned_repo.create_usermem(
        writer=SYSTEM_MEMORY_WRITER,
        canonical_user_id=PERSON,
        fact_text=long_fact,
        capacity=20,
    ).fact
    digest = pinned_memory_record_digest(fact)
    pinned_repo.summarize_usermem(
        canonical_user_id=PERSON,
        memory_id=fact.memory_id,
        summary_text="Keep creds separate.",
        expected_record_digest=digest,
        max_summary_chars=120,
        allowed_fact_text_hashes=(fact_text_sha256(long_fact),),
    )

    _seed_conversation(conv_store, conv_id="conv_scope", count=1)
    conv_job = enqueue_conversation_window_review_job(
        memory_review_store=review_store,
        conversation_store=conv_store,
        team_id=TEAM,
        named_agent_type="TeamLead",
        agent_id="lead_1",
        task=Task(task_id="conv_scope_t1", task_type=MessageMetaType.REQUEST, problem_statement="hi"),
        msg_meta=MessageMeta(
            conversation_id="conv_scope",
            requester_type=RequesterType.USER_REQUESTER,
            gateway_context=GatewayContext(canonical_user_id=PERSON),
        ),
        canonical_user_id=PERSON,
        task_status="completed",
        memory_config=MEMORY_CONFIG,
        trigger="turn_cadence",
        is_team_lead=True,
        allow_partial=True,
    )
    assert conv_job is not None

    fs_job = review_store.enqueue_review_job(
        owner_team_id=TEAM,
        owner_named_agent_type=MEM_REVIEW_AGENT_TYPE,
        task_id="t_fs",
        conversation_id=f"fact_summary:{TEAM}:usermem:{PERSON}",
        turn_index=0,
        source_payload={
            "review_kind": FACT_SUMMARY_REVIEW_KIND,
            "bank": "usermem",
            "canonical_user_id": PERSON,
            "facts": [{"memory_id": fact.memory_id, "record_digest": digest, "fact_text": long_fact}],
        },
    )

    reviewer = SimpleNamespace(
        id="memreview_1",
        name="MemReviewAgent",
        team_id=TEAM,
        named_agent_type=MEM_REVIEW_AGENT_TYPE,
        logger=log,
        memory_config=MEMORY_CONFIG,
        authorization_config={"enabled": False},
        task_manager=SignedTaskManager(team_id=TEAM, person_id=PERSON, storage_settings=storage),
        stores=AgentStoreRegistry(
            conversation_store=conv_store,
            memory_review_store=review_store,
            pinned_memory_repository=pinned_repo,
        ),
    )
    review_store.bind_review_job_dispatch_task(
        conv_job.job_id,
        dispatch_task_id=str(reviewer.task_manager.current_task_id),
    )
    review_store.bind_review_job_dispatch_task(
        fs_job.review_job_id,
        dispatch_task_id=str(reviewer.task_manager.current_task_id),
    )
    set_agent_ref(reviewer)
    try:
        # Missing review_job_id refused.
        ok, missing = _call_memory(
            action="clear_summary",
            bank="usermem",
            memory_id=fact.memory_id,
            record_digest=digest,
        )
        assert ok is False and missing["error_code"] == "review_job_required"

        # conversation_window job refused for clear_summary.
        ok, wrong_kind = _call_memory(
            action="clear_summary",
            bank="usermem",
            memory_id=fact.memory_id,
            record_digest=digest,
            review_job_id=conv_job.job_id,
        )
        assert ok is False and wrong_kind["error_code"] == "review_kind_not_allowed"

        # Stale digest refused with changed_since_read even with valid fact_summary job.
        ok, stale = _call_memory(
            action="clear_summary",
            bank="usermem",
            memory_id=fact.memory_id,
            record_digest="stale_digest_0000",
            review_job_id=fs_job.review_job_id,
        )
        assert ok is False and stale["error_code"] == "changed_since_read"

        # Valid fact_summary job with current digest succeeds.
        ok, cleared = _call_memory(
            action="clear_summary",
            bank="usermem",
            memory_id=fact.memory_id,
            record_digest=digest,
            review_job_id=fs_job.review_job_id,
        )
        assert ok is True, cleared
    finally:
        set_agent_ref(None)

    # TeamLead (TeamArchitect) can call clear_summary directly without a review_job_id.
    lead_fact = pinned_repo.create_usermem(
        writer=SYSTEM_MEMORY_WRITER,
        canonical_user_id=PERSON,
        fact_text="Lead-owned preference: always include cost breakdown tables in quarterly reviews.",
        capacity=20,
    ).fact
    lead_digest = pinned_memory_record_digest(lead_fact)
    pinned_repo.summarize_usermem(
        canonical_user_id=PERSON,
        memory_id=lead_fact.memory_id,
        summary_text="Include cost breakdown.",
        expected_record_digest=lead_digest,
        max_summary_chars=120,
        allowed_fact_text_hashes=(fact_text_sha256(lead_fact.fact_text),),
    )
    team_lead = SimpleNamespace(
        id="lead_1",
        name="TeamLead",
        team_id=TEAM,
        named_agent_type="TeamArchitect",
        logger=log,
        memory_config=MEMORY_CONFIG,
        authorization_config={"enabled": False},
        task_manager=SignedTaskManager(team_id=TEAM, person_id=PERSON, storage_settings=storage),
        stores=AgentStoreRegistry(
            conversation_store=conv_store,
            memory_review_store=review_store,
            pinned_memory_repository=pinned_repo,
        ),
    )
    set_agent_ref(team_lead)
    try:
        ok, lead_cleared = _call_memory(
            action="clear_summary",
            bank="usermem",
            memory_id=lead_fact.memory_id,
            record_digest=lead_digest,
        )
        assert ok is True, lead_cleared
        assert lead_cleared["summary_text"] is None
    finally:
        set_agent_ref(None)
