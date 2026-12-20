from __future__ import annotations

import json
from pathlib import Path

from custom_agents.context_engine.thread_renderer import (
    BudgetedThreadContextRenderer,
)
from custom_agents.conversation_compaction import RecursiveLargeTextArtifactOffloader
from custom_agents.conversation_compaction.base import ConversationCompactionConfig
from custom_agents.conversation_compaction.heuristic_compactor import HeuristicSlidingWindowCompactor
from custom_agents.conversation_store import ConversationStore


def _store(tmp_path: Path) -> ConversationStore:
    return ConversationStore(db_path=str(tmp_path / "conversation.db"), artifacts_dir=tmp_path / "conversation_artifacts")


def _seed_thread(store: ConversationStore, *, conversation_id: str = "conversation_epoch") -> None:
    store.ensure_thread(
        conversation_id=conversation_id,
        team_id="team_1",
        owner_agent_id="agent_1",
        owner_agent_name="manager",
        requester_name="user",
        requester_id="user_1",
        root_task_id="task_1",
        subject_preview="subject",
    )
    for index in range(1, 5):
        task_id = f"task_{index}"
        store.append_turn(
            conversation_id=conversation_id,
            task_id=task_id,
            followup_to_task_id=f"task_{index - 1}" if index > 1 else None,
            owner_agent_id="agent_1",
            requester_name="user",
            requester_id="user_1",
            correlation_id=f"corr_{index}",
            problem_text=f"Request {index}",
            requester_type="user_req",
            delivery_state="not_applicable",
            task_status="completed",
        )
        store.update_turn_completion(
            task_id=task_id,
            task_status="completed",
            final_answer_text=f"Answer {index}",
            turn_summary_text=f"Summary {index}",
            user_request_summary=f"Request summary {index}",
            assistant_response_summary=f"Assistant summary {index}",
            context_summary_text=f"Context summary {index}",
            artifact_summary=[],
            tool_artifact_manifest=[],
            summary_generator="test",
        )


def test_renderer_uses_epoch_boundary_without_replaying_pre_epoch_raw_turns(tmp_path: Path) -> None:
    store = _store(tmp_path)
    _seed_thread(store)
    epoch = store.create_context_epoch(
        conversation_id="conversation_epoch",
        trigger="manual",
        through_turn_index=2,
        preserved_suffix_start_turn=3,
        summary_json={"summary_markdown": "Epoch captured earlier requests."},
        summary_markdown="Epoch captured earlier requests.",
        rehydration_manifest={"source_turn_range": [1, 2]},
    )

    rendered = BudgetedThreadContextRenderer().render(
        store=store,
        conversation_id="conversation_epoch",
        exclude_task_id="task_4",
        available_tokens=10_000,
    )

    assert epoch["context_epoch_id"] in rendered.text
    assert "Epoch captured earlier requests." in rendered.text
    assert "Request 1" not in rendered.text
    assert "Answer 1" not in rendered.text
    assert "Request 3" in rendered.text
    assert rendered.metadata["context_epoch_id"] == epoch["context_epoch_id"]
    assert rendered.metadata["epoch_through_turn_index"] == 2


def test_heuristic_compactor_writes_epoch_without_overwriting_turn_summaries(tmp_path: Path) -> None:
    store = _store(tmp_path)
    _seed_thread(store)
    compactor = HeuristicSlidingWindowCompactor(
        ConversationCompactionConfig(
            context_window_tokens=200,
            trigger_ratio=0.01,
            target_ratio=0.01,
            min_recent_turns=1,
            max_recent_turns=1,
        )
    )

    result = compactor.compact_if_needed(
        store=store,
        conversation_id="conversation_epoch",
        latest_request_text="next",
    )

    assert result.compacted is True
    assert result.context_epoch_id
    epochs = store.list_context_epochs("conversation_epoch", limit=10)
    assert len(epochs) >= 2
    assert any(epoch["rehydration_manifest"].get("source_epoch_ids") for epoch in epochs[:-1])
    epoch = store.get_context_epoch(result.context_epoch_id)
    assert epoch["rehydration_manifest"]["summary_layering"].startswith("epoch_rollup")
    assert "context_summary_text" in epoch["rehydration_manifest"]["source_summary_fields"]
    assert store.get_turn_by_task_id("task_1")["context_summary_text"] == "Context summary 1"


class _ArtifactStore:
    def __init__(self) -> None:
        self.offloaded = []

    def offload_large_text(self, **kwargs):
        self.offloaded.append(kwargs)
        return {
            "artifact_id": "artifact_raw",
            "conversation_id": kwargs["conversation_id"],
            "task_id": kwargs["task_id"],
            "artifact_type": kwargs["artifact_type"],
            "storage_path": "/tmp/raw.txt",
            "summary_text": kwargs["summary_text"],
        }


def test_offloaded_tool_result_marker_is_preserved_as_manifest_reference() -> None:
    marker = {
        "offloaded_tool_result": True,
        "tool_name": "big_tool",
        "tool_use_id": "tooluse_1",
        "artifact_manifest_path": "/workspace/artifacts/tool_results/task/manifest.json",
        "original_tokens": 12345,
        "original_chars": 90000,
    }
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "toolResult": {
                        "toolUseId": "tooluse_1",
                        "content": [{"text": json.dumps(marker)}],
                    }
                }
            ],
        }
    ]
    store = _ArtifactStore()

    artifacts = RecursiveLargeTextArtifactOffloader(min_chars=10).extract_large_text_artifacts(
        store=store,
        conversation_id="conversation_epoch",
        task_id="task_1",
        messages=messages,
    )

    assert store.offloaded == []
    assert artifacts[0]["artifact_type"] == "tool_result_manifest"
    assert artifacts[0]["storage_path"] == marker["artifact_manifest_path"]
    assert artifacts[0]["source"] == "offloaded_tool_result"


def test_layer2_snapshot_freeze_deltas_rebakes_scoping_and_timezone_pinning(tmp_path: Path) -> None:
    from storage.config import resolve_storage_settings
    from storage.pinned_memory_changes import MemoryWriter
    from storage.pinned_memory_repository import create_pinned_memory_repository
    from custom_agents.context_engine.layer2_snapshot import (
        Layer2SnapshotConfig,
        Layer2SnapshotManager,
        consolidate_active_deltas,
        render_context_deltas,
    )

    db_path = tmp_path / "layer2.db"
    settings = resolve_storage_settings(
        {"backend": "sqlite", "sqlite": {"path": str(db_path)}},
        base_dir=str(tmp_path),
    )
    store = ConversationStore(
        db_path=str(db_path),
        artifacts_dir=tmp_path / "conversation_artifacts",
        storage_settings=settings,
    )
    mem_repo = create_pinned_memory_repository(settings)
    writer = MemoryWriter.system("team_1")
    store.ensure_thread(
        conversation_id="conv_l2",
        team_id="team_1",
        owner_canonical_user_id="person_1",
        owner_agent_id="lead_1",
        owner_agent_name="Lead",
        requester_name="User",
        requester_id="person_1",
        root_task_id="task_1",
    )
    mem_repo.create_coremem(
        team_id="team_1",
        fact_text="Spend cap is $500 per run.",
        capacity=50,
        metadata={"domain": "budget"},
        writer=writer,
    )
    mem_repo.create_usermem(
        canonical_user_id="person_1",
        fact_text="Prefer concise bullet answers.",
        capacity=50,
        metadata={"domain": "style"},
        writer=writer,
    )

    manager = Layer2SnapshotManager(config=Layer2SnapshotConfig(max_deltas_per_epoch=2))
    lead_sections = {
        "workspace_user_context": "SOUL: Be precise.",
        "team_routing_context": "Team Routing Context:\n- ResearchWorker",
        "person_role_context": "Role: Admin",
    }

    # 1. Initial freeze pins snapshot SHA, agent_type, owner, and display_timezone.
    res1 = manager.reconcile(
        store=store,
        conversation_id="conv_l2",
        latest_epoch=store.get_latest_context_epoch("conv_l2"),
        agent_type="TeamArchitect",
        owner_canonical_user_id="person_1",
        request_timezone="America/Chicago",
        sections=lead_sections,
        coremem_rows=mem_repo.list_coremem(team_id="team_1"),
        usermem_rows=mem_repo.list_usermem(canonical_user_id="person_1"),
        bank_status={"coremem": "loaded", "usermem": "loaded"},
    )
    assert res1.persisted is True
    assert res1.rebaked is True
    assert res1.delta_rev == 0
    assert "Spend cap is $500 per run." in res1.snapshot_text
    assert "Prefer concise bullet answers." in res1.snapshot_text

    # 2. Request from another timezone produces zero spurious deltas and keeps byte-identical SHA.
    res_tz = manager.reconcile(
        store=store,
        conversation_id="conv_l2",
        latest_epoch=store.get_latest_context_epoch("conv_l2"),
        agent_type="TeamArchitect",
        owner_canonical_user_id="person_1",
        request_timezone="Asia/Tokyo",
        sections=lead_sections,
        coremem_rows=mem_repo.list_coremem(team_id="team_1"),
        usermem_rows=mem_repo.list_usermem(canonical_user_id="person_1"),
        bank_status={"coremem": "loaded", "usermem": "loaded"},
    )
    assert res_tz.snapshot_sha256 == res1.snapshot_sha256
    assert res_tz.snapshot_text == res1.snapshot_text
    assert res_tz.delta_rev == 0
    assert res_tz.rebaked is False

    # 3. Lead -> delegated worker -> focused turn -> degraded turn -> failed coremem read -> lead:
    #    NONE of those partial/different views mutate or rebake the lead's stored snapshot.
    worker_res = manager.reconcile(
        store=store,
        conversation_id="conv_l2",
        latest_epoch=store.get_latest_context_epoch("conv_l2"),
        agent_type="ResearchWorker",
        owner_canonical_user_id="person_1",
        request_timezone="UTC",
        sections={"workspace_user_context": "Worker folder"},
        coremem_rows=mem_repo.list_coremem(team_id="team_1"),
        usermem_rows=[],
        bank_status={"coremem": "loaded", "usermem": "skipped"},
        is_top_level=False,
    )
    assert worker_res.persisted is False
    assert worker_res.ephemeral_reason == "delegated_subtask"

    focused_res = manager.reconcile(
        store=store,
        conversation_id="conv_l2",
        latest_epoch=store.get_latest_context_epoch("conv_l2"),
        agent_type="TeamArchitect",
        owner_canonical_user_id="person_1",
        request_timezone="UTC",
        sections=lead_sections,
        coremem_rows=[],
        usermem_rows=[],
        bank_status={"coremem": "skipped", "usermem": "skipped"},
        is_focused=True,
    )
    assert focused_res.persisted is False
    assert focused_res.ephemeral_reason == "focused_turn"

    degraded_res = manager.reconcile(
        store=store,
        conversation_id="conv_l2",
        latest_epoch=store.get_latest_context_epoch("conv_l2"),
        agent_type="TeamArchitect",
        owner_canonical_user_id="person_1",
        request_timezone="UTC",
        sections={"team_routing_context": lead_sections["team_routing_context"]},
        coremem_rows=mem_repo.list_coremem(team_id="team_1"),
        usermem_rows=mem_repo.list_usermem(canonical_user_id="person_1"),
        bank_status={"coremem": "loaded", "usermem": "loaded"},
        degraded_sections=("workspace_user_context",),
    )
    assert degraded_res.persisted is False
    assert "SOUL: Be precise." not in degraded_res.snapshot_text
    assert "Spend cap is $500 per run." in degraded_res.snapshot_text

    failed_read_res = manager.reconcile(
        store=store,
        conversation_id="conv_l2",
        latest_epoch=store.get_latest_context_epoch("conv_l2"),
        agent_type="TeamArchitect",
        owner_canonical_user_id="person_1",
        request_timezone="UTC",
        sections=lead_sections,
        coremem_rows=[],
        usermem_rows=mem_repo.list_usermem(canonical_user_id="person_1"),
        bank_status={"coremem": "error", "usermem": "loaded"},
    )
    assert failed_read_res.persisted is False
    assert failed_read_res.ephemeral_reason == "memory_read_error"

    lead_again = manager.reconcile(
        store=store,
        conversation_id="conv_l2",
        latest_epoch=store.get_latest_context_epoch("conv_l2"),
        agent_type="TeamArchitect",
        owner_canonical_user_id="person_1",
        request_timezone="America/Chicago",
        sections=lead_sections,
        coremem_rows=mem_repo.list_coremem(team_id="team_1"),
        usermem_rows=mem_repo.list_usermem(canonical_user_id="person_1"),
        bank_status={"coremem": "loaded", "usermem": "loaded"},
    )
    assert lead_again.snapshot_sha256 == res1.snapshot_sha256
    assert lead_again.delta_rev == 0
    assert lead_again.rebaked is False

    # 4. Routine mid-epoch addition and edit append bounded LWW <context_delta rev="k"> without rebaking.
    mem_repo.create_coremem(
        team_id="team_1",
        fact_text="Load tests require 24h notice.",
        capacity=50,
        metadata={"domain": "budget"},
        writer=writer,
    )
    d1 = manager.reconcile(
        store=store,
        conversation_id="conv_l2",
        latest_epoch=store.get_latest_context_epoch("conv_l2"),
        agent_type="TeamArchitect",
        owner_canonical_user_id="person_1",
        request_timezone="America/Chicago",
        sections=lead_sections,
        coremem_rows=mem_repo.list_coremem(team_id="team_1"),
        usermem_rows=mem_repo.list_usermem(canonical_user_id="person_1"),
        bank_status={"coremem": "loaded", "usermem": "loaded"},
    )
    assert d1.rebaked is False
    assert d1.snapshot_sha256 == res1.snapshot_sha256
    assert d1.delta_rev == 1
    assert '<context_delta rev="1">' in render_context_deltas(d1.deltas)

    mem_repo.replace_coremem(
        team_id="team_1",
        memory_id=1,
        fact_text="Spend cap is $180 per run.",
        writer=writer,
    )
    d2 = manager.reconcile(
        store=store,
        conversation_id="conv_l2",
        latest_epoch=store.get_latest_context_epoch("conv_l2"),
        agent_type="TeamArchitect",
        owner_canonical_user_id="person_1",
        request_timezone="America/Chicago",
        sections=lead_sections,
        coremem_rows=mem_repo.list_coremem(team_id="team_1"),
        usermem_rows=mem_repo.list_usermem(canonical_user_id="person_1"),
        bank_status={"coremem": "loaded", "usermem": "loaded"},
    )
    assert d2.rebaked is False
    assert d2.snapshot_sha256 == res1.snapshot_sha256
    assert d2.delta_rev == 2
    consolidated = consolidate_active_deltas(d2.deltas)
    assert any("$180" in item.get("line", "") for item in consolidated)

    # 5. Third delta exceeds max_deltas_per_epoch=2 -> immediate clean rebake at delta_rev=0.
    mem_repo.replace_coremem(
        team_id="team_1",
        memory_id=1,
        fact_text="Spend cap is $120 per run.",
        writer=writer,
    )
    cap_rebake = manager.reconcile(
        store=store,
        conversation_id="conv_l2",
        latest_epoch=store.get_latest_context_epoch("conv_l2"),
        agent_type="TeamArchitect",
        owner_canonical_user_id="person_1",
        request_timezone="America/Chicago",
        sections=lead_sections,
        coremem_rows=mem_repo.list_coremem(team_id="team_1"),
        usermem_rows=mem_repo.list_usermem(canonical_user_id="person_1"),
        bank_status={"coremem": "loaded", "usermem": "loaded"},
    )
    assert cap_rebake.rebaked is True
    assert cap_rebake.rebake_reason == "delta_cap_overflow"
    assert cap_rebake.delta_rev == 0
    assert "$120" in cap_rebake.snapshot_text
    assert "$500" not in cap_rebake.snapshot_text

    # 6. Explicit memory deletion atomically wipes stored snapshot text before next turn,
    #    and next turn rebakes cleanly so retracted rule physically disappears.
    mem_repo.delete_coremem(team_id="team_1", memory_id=2, writer=writer)
    immediately_after_delete = store.get_latest_context_epoch("conv_l2")
    assert immediately_after_delete is not None
    assert immediately_after_delete["base_snapshot_json"] is None
    assert immediately_after_delete["rebake_required"] is True

    after_delete_turn = manager.reconcile(
        store=store,
        conversation_id="conv_l2",
        latest_epoch=immediately_after_delete,
        agent_type="TeamArchitect",
        owner_canonical_user_id="person_1",
        request_timezone="America/Chicago",
        sections=lead_sections,
        coremem_rows=mem_repo.list_coremem(team_id="team_1"),
        usermem_rows=mem_repo.list_usermem(canonical_user_id="person_1"),
        bank_status={"coremem": "loaded", "usermem": "loaded"},
    )
    assert after_delete_turn.rebaked is True
    assert "Load tests require 24h notice." not in after_delete_turn.snapshot_text
    for row in store.list_context_epochs("conv_l2", limit=50):
        assert "Load tests require 24h notice." not in json.dumps(row.get("base_snapshot_json"))
        assert "Load tests require 24h notice." not in json.dumps(row.get("deltas"))


def test_epoch_tools_never_expose_stored_snapshot_or_delta_payloads(tmp_path: Path) -> None:
    from types import SimpleNamespace
    from custom_tools.providers.context_memory import (
        compact_conversation_context,
        get_context_epoch,
        get_context_status,
        list_context_epochs,
    )
    from custom_tools.runtime_context import set_agent_ref, task_work

    store = _store(tmp_path)
    _seed_thread(store, conversation_id="conv_tools")
    epoch = store.commit_context_epoch(
        conversation_id="conv_tools",
        trigger="snapshot_init",
        expected_epoch_id=None,
        through_turn_index=0,
        preserved_suffix_start_turn=1,
        base_snapshot_sha256="sha_secret",
        base_snapshot_json={"sections": {"workspace_user_context": "PRIVATE_SNAPSHOT_TEXT"}},
    )
    store.append_context_epoch_delta(
        conversation_id="conv_tools",
        context_epoch_id=epoch["context_epoch_id"],
        expected_snapshot_revision=epoch["snapshot_revision"],
        expected_delta_rev=0,
        delta_entry={"changes": [{"kind": "section", "section": "team_routing_context", "text": "PRIVATE_DELTA_TEXT"}]},
    )

    class _OpsRuntime:
        @staticmethod
        def run_sync(fn, *args, **kwargs):
            return fn(*args, **kwargs)

    class _NoopCompactor:
        compactor_type = "noop"

        @staticmethod
        def compact_if_needed(**_kwargs):
            return SimpleNamespace(compacted=False, token_estimate=50)

    task_info = SimpleNamespace(
        task=SimpleNamespace(task_id="task_1", parent_task_id=None),
        meta=SimpleNamespace(conversation_id="conv_tools"),
        owner_person_id=None,
    )
    agent = SimpleNamespace(
        id="lead_1",
        is_team_lead=True,
        stores=SimpleNamespace(conversation_store=store, conversation_compactor=_NoopCompactor()),
        task_manager=SimpleNamespace(
            operations_runtime=_OpsRuntime(),
            get_task_info=lambda _tid: task_info,
        ),
    )
    set_agent_ref(agent)
    try:
        with task_work("task_1"):
            for raw in (
                get_context_status(),
                list_context_epochs("conv_tools"),
                get_context_epoch(epoch["context_epoch_id"], mode="summary"),
                get_context_epoch(epoch["context_epoch_id"], mode="full"),
                compact_conversation_context("conv_tools", reason="manual"),
            ):
                assert "PRIVATE_SNAPSHOT_TEXT" not in raw
                assert "PRIVATE_DELTA_TEXT" not in raw
                assert "base_snapshot_json" not in raw
                assert '"deltas"' not in raw
    finally:
        set_agent_ref(None)


def test_topic_state_preserves_interleaved_topics_clears_assumptions_and_cancellations() -> None:
    from custom_agents.context_engine.topic_state import (
        extract_evidence_claims,
        merge_topic_states_heuristic,
    )

    turns = [
        {
            "turn_index": 1,
            "task_id": "t1",
            "problem_text": "Configure billing-worker with max_batch_size = 40 and cluster = prod-west.",
            "final_answer_text": "Configured billing-worker: max_batch_size = 40, cluster = prod-west.",
            "context_summary_text": (
                "Active assumptions:\n- Assume max_batch_size = 40 holds under peak load.\n"
                "Next-step intent:\n- Enable billing_nightly_cleanup cron job next."
            ),
            "tool_artifact_manifest": [
                {"artifact_type": "config", "storage_path": "/artifacts/billing.yaml", "summary_text": "Billing config"}
            ],
        },
        {
            "turn_index": 2,
            "task_id": "t2",
            "problem_text": "Update billing-worker: changed max_batch_size from 40 to 15 and cancel billing_nightly_cleanup cron job.",
            "final_answer_text": "Updated billing-worker max_batch_size = 15 and cancelled billing_nightly_cleanup.",
            "context_summary_text": "Changed max_batch_size from 40 to 15; billing_nightly_cleanup is cancelled.",
            "tool_artifact_manifest": [],
        },
    ]
    # Interleave 14 turns on sibling service payments-reconciler.
    for idx in range(3, 17):
        turns.append(
            {
                "turn_index": idx,
                "task_id": f"t{idx}",
                "problem_text": f"For payments-reconciler turn {idx}: set retry_limit = {idx}.",
                "final_answer_text": f"payments-reconciler retry_limit = {idx} saved.",
                "context_summary_text": f"Decided payments-reconciler retry_limit = {idx}.",
                "tool_artifact_manifest": [],
            }
        )

    checkpoint, _trimmed = merge_topic_states_heuristic(None, turns)
    assert "billing-worker" in checkpoint.topics
    assert "payments-reconciler" in checkpoint.topics

    billing = checkpoint.topics["billing-worker"]
    decision_map = {d.key: d.value for d in billing.decisions if d.key}
    assert decision_map["cluster"] == "cluster = prod-west"
    assert decision_map["max_batch_size"] == "max_batch_size = 15"
    assert not any("40" in item for item in billing.active_assumptions)
    assert any("40" in item for item in billing.resolved_assumptions)
    assert billing.next_step_intent == ""
    assert any("billing_nightly_cleanup" in item for item in billing.cancelled_items)

    verified, unverified = extract_evidence_claims(checkpoint, topic_key="billing-worker")
    assert any("max_batch_size = 15" in item for item in verified)
    assert any("/artifacts/billing.yaml" in item for item in verified)
    assert not any("40" in item for item in unverified)
