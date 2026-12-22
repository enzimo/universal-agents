"""End-to-end lifecycle wiring tests for all five artifact reference kinds."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

from custom_agents.artifact_references import (
    reconcile_durable_stale_artifact_references,
    release_task_artifacts,
)
from custom_agents.conversation_store import ConversationStore
from custom_agents.tool_result_offloader import TaskAwareWorkspaceStorage
from custom_messages.enums import ObjectiveHorizon, ObjectiveStatus, PlanStatus
from custom_messages.records.objectives import ObjectiveRecord, ObjectiveSuccessCriterion
from custom_messages.records.plans import PlanRecord, PlanStepRecord
from storage.artifact_repository import (
    MAX_STANDING_OBJECTIVE_PROTECTED_TASKS,
    REF_KIND_CONTEXT_EPOCH,
    REF_KIND_MEMORY,
    REF_KIND_OBJECTIVE,
    REF_KIND_PLAN,
    REF_KIND_TASK,
    RETENTION_TASK,
    STATE_ACTIVE,
    STATE_SOFT_DELETED,
    SqliteArtifactRepository,
    create_artifact_repository,
)
from storage.config import resolve_storage_settings
from storage.conversation_repository import (
    MAX_CONTEXT_EPOCHS_PER_CONVERSATION,
    delete_conversation_turn_batch_in_tx,
    prune_conversation_turns_for_cleanup_in_tx,
)
from storage.manager_retention import _prune_conversation_context_epochs_legacy
from storage.objective_repository import (
    create_objective_repository,
    delete_objective_record_in_tx,
    rebind_objective_owner_in_tx,
)
from storage.pinned_memory_repository import (
    SqlitePinnedMemoryRepository,
    pinned_memory_record_digest,
)
from storage.plan_repository import (
    create_plan_repository,
    delete_plan_record_in_tx,
    rebind_plan_owner_in_tx,
)
from storage.retention_rules import rule_by_id
from storage.retention_runner import RetentionRuleContext
from storage.sql_dialect import SQLITE
from tests.memory_support import SYSTEM_MEMORY_WRITER

TEAM = "team_wire"
ALICE = "usr_alice"


def _settings(tmp_path: Path, name: str = "shared.db"):
    return resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / name)}})


def test_tool_result_offload_and_task_archive_bind_and_release_task_ref(tmp_path: Path) -> None:
    """Offloading a tool result registers an owned artifact with a task ref; archiving/reconciling releases it."""
    settings = _settings(tmp_path, "offload.db")
    art_repo = create_artifact_repository(settings)
    assert isinstance(art_repo, SqliteArtifactRepository)

    fake_tm = SimpleNamespace(
        get_task_info=lambda tid: SimpleNamespace(owner_person_id=ALICE) if tid == "task_live" else None
    )
    storage = TaskAwareWorkspaceStorage(
        artifact_root=tmp_path / "state" / "tool_results",
        task_manager=fake_tm,
        team_id=TEAM,
        agent_id="lead_1",
        named_agent_type="TeamLead",
        artifact_repository=art_repo,
    )
    stored = storage.write_artifact(
        result={"status": "success", "content": [{"text": "large tool output payload"}]},
        identity={
            "task_id": "task_live",
            "conversation_id": "conv_1",
            "team_id": TEAM,
            "agent_id": "lead_1",
            "named_agent_type": "TeamLead",
        },
        tool_name="exa_search",
        tool_use_id="use_123",
        reason="max_tool_result_tokens_per_call_exceeded",
        details={},
    )
    art = art_repo.get_artifact_by_path(
        stored["artifact_manifest_path"],
        team_id=TEAM,
        verified_person_id=ALICE,
    )
    assert art is not None
    assert art.artifact_id == stored["artifact_id"]
    assert art.owner_canonical_user_id == ALICE
    assert art.source_task_id == "task_live"
    assert art.source_tool_name == "exa_search"
    assert art.source_tool_use_id == "use_123"
    assert art.retention_class == RETENTION_TASK
    assert art.sha256 != ""
    assert art.size_bytes > 0
    assert art.reference_count == 1
    assert art_repo.is_storage_path_protected(stored["artifact_dir"]) is True

    # While referenced by task_live, an expired sweep skips it.
    future_cutoff = "2099-01-01T00:00:00+00:00"
    s_ref = art_repo.sweep_expired_artifacts(
        cutoffs_by_class={RETENTION_TASK: future_cutoff},
        soft_delete_grace_cutoff_utc=future_cutoff,
    )
    assert s_ref.soft_deleted_ids == ()
    assert s_ref.skipped_referenced_count == 1

    # Releasing task ref (as add_task_archive_callback does) lets the expired sweep soft-delete it.
    assert release_task_artifacts(art_repo, "task_live") == 1
    s_done = art_repo.sweep_expired_artifacts(
        cutoffs_by_class={RETENTION_TASK: future_cutoff},
        soft_delete_grace_cutoff_utc="2000-01-01T00:00:00+00:00",
    )
    assert s_done.soft_deleted_ids == (art.artifact_id,)

    # Fail-open check: an error in task_manager.get_task_info never fails write_artifact.
    boom_tm = SimpleNamespace(get_task_info=lambda _tid: (_ for _ in ()).throw(RuntimeError("tm boom")))
    boom_storage = TaskAwareWorkspaceStorage(
        artifact_root=tmp_path / "state" / "tool_results",
        task_manager=boom_tm,
        team_id=TEAM,
        agent_id="lead_1",
        named_agent_type="TeamLead",
        artifact_repository=art_repo,
    )
    stored_boom = boom_storage.write_artifact(
        result={"status": "success", "content": [{"text": "payload still saved"}]},
        identity={"task_id": "t_boom", "team_id": TEAM, "agent_id": "lead_1"},
        tool_name="exa_search",
        tool_use_id="use_boom",
        reason="max_tool_result_tokens_per_call_exceeded",
        details={},
    )
    assert Path(stored_boom["artifact_manifest_path"]).is_file()
    assert stored_boom["artifact_id"] is None


def test_conversation_offload_and_epoch_commit_bind_drop_inactive_and_release_on_delete_paths(
    tmp_path: Path,
) -> None:
    """Conversation offload registers session artifacts; epoch commit binds active refs, drops inactive ones, and every epoch delete path releases refs."""
    settings = _settings(tmp_path, "epochs.db")
    log = logging.getLogger("test_epoch_refs")
    art_repo = create_artifact_repository(settings, logger=log)
    assert isinstance(art_repo, SqliteArtifactRepository)
    conv_store = ConversationStore(
        db_path=str(tmp_path / "epochs.db"),
        artifacts_dir=tmp_path / "conversation_artifacts",
        logger=log,
        storage_settings=settings,
    )
    conv_store.ensure_thread(
        conversation_id="conv_ep",
        team_id=TEAM,
        owner_canonical_user_id=ALICE,
        owner_agent_id="lead_1",
        owner_agent_name="TeamLead",
        requester_name=ALICE,
        requester_id=ALICE,
        root_task_id="t_1",
    )
    conv_store.append_turn(
        conversation_id="conv_ep",
        task_id="t_1",
        followup_to_task_id=None,
        owner_agent_id="lead_1",
        requester_name=ALICE,
        requester_id=ALICE,
        correlation_id="c_1",
        problem_text="Work",
        task_status="completed",
        owner_canonical_user_id=ALICE,
    )

    offloaded = conv_store.offload_large_text(
        conversation_id="conv_ep",
        task_id="t_1",
        artifact_type="tool_output",
        raw_text="x" * 5000,
        summary_text="big output",
    )
    live_art = art_repo.get_artifact_by_path(
        offloaded["storage_path"],
        team_id=TEAM,
        verified_person_id=ALICE,
    )
    assert live_art is not None
    assert live_art.retention_class == RETENTION_TASK
    assert live_art.reference_count == 1  # (task, t_1)
    release_task_artifacts(art_repo, "t_1")

    # Create a second soft-deleted artifact to prove commit_context_epoch drops inactive citations without failing.
    dead_path = str(tmp_path / "state" / "tool_results" / "t_dead" / "dead" / "manifest.json")
    dead_art = art_repo.register_artifact(
        team_id=TEAM,
        storage_path=dead_path,
        owner_canonical_user_id=ALICE,
    )
    art_repo.soft_delete_artifact(dead_art.artifact_id, team_id=TEAM, verified_person_id=ALICE)

    # Commit epoch 1 citing both live_art and dead_art.
    ep1 = conv_store.commit_context_epoch(
        conversation_id="conv_ep",
        expected_epoch_id=None,
        through_turn_index=1,
        preserved_suffix_start_turn=2,
        summary_markdown="Epoch 1",
        summary_json={"summary_markdown": "Epoch 1"},
        rehydration_manifest=[
            {"artifact_manifest_path": live_art.storage_path},
            {"artifact_manifest_path": dead_path},
        ],
        compactor_type="heuristic_sliding_window",
        trigger="post_turn",
        owner_canonical_user_id=ALICE,
    )
    ep1_id = ep1["context_epoch_id"]
    assert [(r.ref_kind, r.ref_id) for r in art_repo.list_references(live_art.artifact_id, system_override=True)] == [
        (REF_KIND_CONTEXT_EPOCH, ep1_id)
    ]
    assert art_repo.list_references(dead_art.artifact_id, system_override=True) == []
    assert dead_path not in str(ep1.get("rehydration_manifest") or "")

    # Path 1: Cap pruning inside commit_context_epoch releases pruned epoch's reference.
    prior_id = ep1_id
    for idx in range(2, MAX_CONTEXT_EPOCHS_PER_CONVERSATION + 2):
        nxt = conv_store.commit_context_epoch(
            conversation_id="conv_ep",
            expected_epoch_id=prior_id,
            through_turn_index=idx,
            preserved_suffix_start_turn=idx + 1,
            summary_markdown=f"Epoch {idx}",
            summary_json={"summary_markdown": f"Epoch {idx}"},
            rehydration_manifest=[],
            compactor_type="heuristic_sliding_window",
            trigger="post_turn",
            owner_canonical_user_id=ALICE,
        )
        prior_id = nxt["context_epoch_id"]
    # ep1 was pruned by MAX_CONTEXT_EPOCHS_PER_CONVERSATION -> live_art reference released!
    assert art_repo.list_references(live_art.artifact_id, system_override=True) == []

    # Path 2: prune_conversation_turns_for_cleanup_in_tx releases epoch references.
    ep_clean = conv_store.commit_context_epoch(
        conversation_id="conv_ep",
        expected_epoch_id=prior_id,
        through_turn_index=MAX_CONTEXT_EPOCHS_PER_CONVERSATION + 2,
        preserved_suffix_start_turn=MAX_CONTEXT_EPOCHS_PER_CONVERSATION + 3,
        summary_markdown="Epoch cleanup",
        summary_json={"summary_markdown": "Epoch cleanup"},
        rehydration_manifest=[{"artifact_manifest_path": live_art.storage_path}],
        compactor_type="heuristic_sliding_window",
        trigger="post_turn",
        owner_canonical_user_id=ALICE,
    )
    assert len(art_repo.list_references(live_art.artifact_id, system_override=True)) == 1
    with conv_store._repository._connect() as conn:
        conn.execute("BEGIN IMMEDIATE")
        prune_conversation_turns_for_cleanup_in_tx(
            conn,
            SQLITE,
            conversation_id="conv_ep",
            through_turn_index=1,
            keep_from=None,
            selected_at="2099-01-01T00:00:00+00:00",
            existing_tables={"conversation_task_links", "conversation_context_epochs", "conversation_threads"},
        )
        conn.commit()
    assert ep_clean["context_epoch_id"]
    assert art_repo.list_references(live_art.artifact_id, system_override=True) == []

    # Path 3: delete_conversation_turn_batch_in_tx (deleting empty conversation) releases epoch references.
    conv_store.ensure_thread(
        conversation_id="conv_del",
        team_id=TEAM,
        owner_canonical_user_id=ALICE,
        owner_agent_id="lead_1",
        owner_agent_name="TeamLead",
        requester_name=ALICE,
        requester_id=ALICE,
        root_task_id="t_del_1",
    )
    conv_store.append_turn(
        conversation_id="conv_del",
        task_id="t_del_1",
        followup_to_task_id=None,
        owner_agent_id="lead_1",
        requester_name=ALICE,
        requester_id=ALICE,
        correlation_id="c_del_1",
        problem_text="Delete me",
        task_status="completed",
        owner_canonical_user_id=ALICE,
    )
    conv_store.commit_context_epoch(
        conversation_id="conv_del",
        expected_epoch_id=None,
        through_turn_index=1,
        preserved_suffix_start_turn=2,
        summary_markdown="Del epoch",
        summary_json={"summary_markdown": "Del epoch"},
        rehydration_manifest=[{"artifact_manifest_path": live_art.storage_path}],
        compactor_type="heuristic_sliding_window",
        trigger="post_turn",
        owner_canonical_user_id=ALICE,
    )
    assert len(art_repo.list_references(live_art.artifact_id, system_override=True)) == 1
    with conv_store._repository._connect() as conn:
        conn.execute("BEGIN IMMEDIATE")
        delete_conversation_turn_batch_in_tx(
            conn,
            SQLITE,
            items=[("conv_del", "t_del_1", 1)],
            has_turn_tags=False,
            has_threads=True,
            has_artifacts=False,
            has_thread_tags=False,
            has_epochs=True,
            has_working_briefs=False,
            has_provenance_taint=False,
        )
        conn.commit()
    assert art_repo.list_references(live_art.artifact_id, system_override=True) == []

    # Path 4: _prune_conversation_context_epochs_legacy in manager_retention releases epoch references.
    conv_store.ensure_thread(
        conversation_id="conv_leg",
        team_id=TEAM,
        owner_canonical_user_id=ALICE,
        owner_agent_id="lead_1",
        owner_agent_name="TeamLead",
        requester_name=ALICE,
        requester_id=ALICE,
        root_task_id="t_leg_1",
    )
    ep_leg_1 = conv_store.commit_context_epoch(
        conversation_id="conv_leg",
        expected_epoch_id=None,
        through_turn_index=1,
        preserved_suffix_start_turn=2,
        summary_markdown="Legacy 1",
        summary_json={"summary_markdown": "Legacy 1"},
        rehydration_manifest=[{"artifact_manifest_path": live_art.storage_path}],
        compactor_type="heuristic_sliding_window",
        trigger="post_turn",
        owner_canonical_user_id=ALICE,
    )
    conv_store.commit_context_epoch(
        conversation_id="conv_leg",
        expected_epoch_id=ep_leg_1["context_epoch_id"],
        through_turn_index=2,
        preserved_suffix_start_turn=3,
        summary_markdown="Legacy 2",
        summary_json={"summary_markdown": "Legacy 2"},
        rehydration_manifest=[],
        compactor_type="heuristic_sliding_window",
        trigger="post_turn",
        owner_canonical_user_id=ALICE,
    )
    assert len(art_repo.list_references(live_art.artifact_id, system_override=True)) == 1
    rule = rule_by_id("conversation_context_epochs_legacy")
    rule_keep1 = SimpleNamespace(**{**rule.__dict__, "keep_newest": 1})
    import time

    now_dt = datetime.now(timezone.utc)
    ctx = RetentionRuleContext(
        rule=rule_keep1,  # type: ignore[arg-type]
        now=now_dt,
        cutoff=now_dt,
        retention_days=0,
        batch_size=50,
        dry_run=False,
        deadline_monotonic=time.monotonic() + 30.0,
    )
    outcome = _prune_conversation_context_epochs_legacy(settings, ctx)
    assert outcome.rows == 1
    assert art_repo.list_references(live_art.artifact_id, system_override=True) == []


def test_objective_plan_and_memory_bind_and_release_artifact_references_end_to_end(
    tmp_path: Path,
) -> None:
    """Live Objectives, Plans, and pinned memory facts bind artifact refs on write and release them on terminal status/delete."""
    settings = _settings(tmp_path, "records.db")
    log = logging.getLogger("test_records_refs")
    art_repo = create_artifact_repository(settings, logger=log)
    assert isinstance(art_repo, SqliteArtifactRepository)
    obj_repo = create_objective_repository(settings, logger=log)
    plan_repo = create_plan_repository(settings, logger=log)
    mem_repo = SqlitePinnedMemoryRepository(str(tmp_path / "records.db"), logger=log)

    art_path = str(tmp_path / "state" / "tool_results" / "t_1" / "run_1" / "manifest.json")
    art = art_repo.register_artifact(
        team_id=TEAM,
        storage_path=art_path,
        owner_canonical_user_id=ALICE,
        retention_class=RETENTION_TASK,
        created_at_utc="2025-01-01T00:00:00+00:00",
    )

    # 1. Objective binds on insert -> sweep skips -> completing (SATISFIED) releases ref!
    obj = ObjectiveRecord(
        objective_id="obj_1",
        title="Ship Q1 report",
        desired_outcome=f"Publish findings from {art_path}",
        why="Requested",
        horizon=ObjectiveHorizon.FINITE,
        owner_agent_id="lead_1",
        team_id=TEAM,
        owner_canonical_user_id=ALICE,
        success_criteria=[ObjectiveSuccessCriterion(criterion_id="c1", description="Done")],
    )
    obj_repo.insert_objective(obj)
    assert [(r.ref_kind, r.ref_id) for r in art_repo.list_references(art.artifact_id, system_override=True)] == [
        (REF_KIND_OBJECTIVE, "lead_1::obj_1")
    ]
    # Expired sweep skips artifact while Objective is active.
    s_obj = art_repo.sweep_expired_artifacts(
        cutoffs_by_class={RETENTION_TASK: "2026-01-01T00:00:00+00:00"},
        soft_delete_grace_cutoff_utc="2026-01-01T00:00:00+00:00",
    )
    assert s_obj.soft_deleted_ids == ()
    assert s_obj.skipped_referenced_count == 1

    # Satisfying Objective releases its artifact reference.
    obj_repo.change_objective(
        "obj_1",
        owner_agent_id="lead_1",
        change=lambda rec: (setattr(rec, "status", ObjectiveStatus.SATISFIED) or True),
    )
    assert art_repo.list_references(art.artifact_id, system_override=True) == []

    # Re-activating + deleting via delete_objective_record_in_tx also releases ref.
    obj_repo.change_objective(
        "obj_1",
        owner_agent_id="lead_1",
        change=lambda rec: (setattr(rec, "status", ObjectiveStatus.ACTIVE) or True),
    )
    assert len(art_repo.list_references(art.artifact_id, system_override=True)) == 1
    with art_repo._write() as conn:
        delete_objective_record_in_tx(conn, SQLITE, objective_record_id="lead_1::obj_1")
    assert art_repo.list_references(art.artifact_id, system_override=True) == []

    # 2. Plan binds on save_plan -> completing releases -> delete_plan_record_in_tx releases!
    conv_store_p = ConversationStore(
        db_path=str(tmp_path / "records.db"),
        artifacts_dir=tmp_path / "conversation_artifacts",
        logger=log,
        storage_settings=settings,
    )
    conv_store_p.ensure_thread(
        conversation_id="conv_plan_1",
        team_id=TEAM,
        owner_canonical_user_id=ALICE,
        owner_agent_id="lead_1",
        owner_agent_name="TeamLead",
        requester_name=ALICE,
        requester_id=ALICE,
        root_task_id="t_1",
    )
    plan = PlanRecord(
        plan_id="plan_1",
        owner_agent_id="lead_1",
        team_id=TEAM,
        root_task_id="t_1",
        root_conversation_id="conv_plan_1",
        plan_summary=f"Review output at {art_path}",
        status=PlanStatus.ACTIVE,
    )
    plan_repo.save_plan(plan)
    assert [(r.ref_kind, r.ref_id) for r in art_repo.list_references(art.artifact_id, system_override=True)] == [
        (REF_KIND_PLAN, "lead_1::plan_1")
    ]
    plan_done = plan.model_copy(update={"status": PlanStatus.COMPLETED})
    plan_repo.save_plan(plan_done)
    assert art_repo.list_references(art.artifact_id, system_override=True) == []

    plan_repo.save_plan(plan)
    assert len(art_repo.list_references(art.artifact_id, system_override=True)) == 1
    with art_repo._write() as conn:
        delete_plan_record_in_tx(conn, SQLITE, plan_record_id="lead_1::plan_1")
    assert art_repo.list_references(art.artifact_id, system_override=True) == []

    # 3. Pinned memory binds on create, updates on replace, and releases on delete!
    mem = mem_repo.create_usermem(
        writer=SYSTEM_MEMORY_WRITER,
        canonical_user_id=ALICE,
        fact_text=f"Reference benchmark stored at {art_path}",
        capacity=10,
    ).fact
    assert [(r.ref_kind, r.ref_id) for r in art_repo.list_references(art.artifact_id, system_override=True)] == [
        (REF_KIND_MEMORY, mem.fact_uuid)
    ]
    replaced = mem_repo.replace_usermem(
        writer=SYSTEM_MEMORY_WRITER,
        canonical_user_id=ALICE,
        memory_id=mem.memory_id,
        fact_text="Benchmark moved elsewhere.",
        expected_record_digest=pinned_memory_record_digest(mem),
    )
    assert replaced is not None
    assert art_repo.list_references(art.artifact_id, system_override=True) == []

    # Re-add path in metadata and verify delete releases it.
    replaced2 = mem_repo.replace_usermem(
        writer=SYSTEM_MEMORY_WRITER,
        canonical_user_id=ALICE,
        memory_id=mem.memory_id,
        metadata={"artifact_manifest_path": art_path},
        expected_record_digest=pinned_memory_record_digest(replaced.fact),
    )
    assert replaced2 is not None
    assert len(art_repo.list_references(art.artifact_id, system_override=True)) == 1
    mem_repo.delete_usermem(
        writer=SYSTEM_MEMORY_WRITER,
        canonical_user_id=ALICE,
        memory_id=mem.memory_id,
        expected_record_digest=pinned_memory_record_digest(replaced2.fact),
    )
    assert art_repo.list_references(art.artifact_id, system_override=True) == []

    # With all references released, the expired sweep soft-deletes art cleanly.
    s_final = art_repo.sweep_expired_artifacts(
        cutoffs_by_class={RETENTION_TASK: "2026-01-01T00:00:00+00:00"},
        soft_delete_grace_cutoff_utc="2026-01-01T00:00:00+00:00",
    )
    assert s_final.soft_deleted_ids == (art.artifact_id,)
    final_row = art_repo.get_artifact(art.artifact_id, include_soft_deleted=True, system_override=True)
    assert final_row is not None and final_row.state == STATE_SOFT_DELETED
    assert art.state == STATE_ACTIVE


def test_objectives_and_plans_protect_task_artifacts_without_paths_in_text_and_handle_rebind(
    tmp_path: Path,
) -> None:
    """Objectives and Plans protect their tasks' artifacts even with no paths in text, and owner rebinding moves references cleanly."""
    settings = _settings(tmp_path, "obj_plan_tasks.db")
    log = logging.getLogger("test_obj_plan_tasks")
    art_repo = create_artifact_repository(settings, logger=log)
    assert isinstance(art_repo, SqliteArtifactRepository)
    obj_repo = create_objective_repository(settings, logger=log)
    plan_repo = create_plan_repository(settings, logger=log)

    # Offload under task T_obj (no path will appear in Objective text!).
    art_obj = art_repo.register_artifact(
        team_id=TEAM,
        storage_path=str(tmp_path / "state" / "tool_results" / "T_obj" / "res1" / "manifest.json"),
        owner_canonical_user_id=ALICE,
        source_task_id="T_obj",
        retention_class=RETENTION_TASK,
        initial_refs=[(REF_KIND_TASK, "T_obj")],
        created_at_utc="2025-01-01T00:00:00+00:00",
    )
    obj = ObjectiveRecord(
        objective_id="obj_task_ref",
        title="Research vendors",
        desired_outcome="Pick a cloud vendor based on research.",  # NO file paths in text!
        why="Asked",
        horizon=ObjectiveHorizon.FINITE,
        owner_agent_id="lead_old",
        team_id=TEAM,
        owner_canonical_user_id=ALICE,
        related_task_ids=["T_obj"],
        success_criteria=[ObjectiveSuccessCriterion(criterion_id="c1", description="Done")],
    )
    obj_repo.insert_objective(obj)
    # Archive T_obj -> task ref gone, Objective ref still protects art_obj!
    assert release_task_artifacts(art_repo, "T_obj") == 1
    assert [(r.ref_kind, r.ref_id) for r in art_repo.list_references(art_obj.artifact_id, system_override=True)] == [
        (REF_KIND_OBJECTIVE, "lead_old::obj_task_ref")
    ]
    s_protected = art_repo.sweep_expired_artifacts(
        cutoffs_by_class={RETENTION_TASK: "2026-01-01T00:00:00+00:00"},
        soft_delete_grace_cutoff_utc="2000-01-01T00:00:00+00:00",
    )
    assert s_protected.soft_deleted_ids == ()

    # Rebind owner lead_old -> lead_new: reference moves to lead_new::obj_task_ref!
    rebound_obj = obj.model_copy(update={"owner_agent_id": "lead_new"})
    with obj_repo._connect() as conn:  # type: ignore[attr-defined]
        conn.begin_write()
        assert (
            rebind_objective_owner_in_tx(
                conn,
                SQLITE,
                old_record_id="lead_old::obj_task_ref",
                new_record_id="lead_new::obj_task_ref",
                owner_agent_id="lead_new",
                objective_data_json=rebound_obj.model_dump_json(),
            )
            == 1
        )
        conn.commit()
    assert [(r.ref_kind, r.ref_id) for r in art_repo.list_references(art_obj.artifact_id, system_override=True)] == [
        (REF_KIND_OBJECTIVE, "lead_new::obj_task_ref")
    ]

    # Mark rebound Objective SATISFIED -> zero refs remain -> expired sweep soft-deletes art_obj!
    obj_repo.change_objective(
        "obj_task_ref",
        owner_agent_id="lead_new",
        change=lambda rec: (setattr(rec, "status", ObjectiveStatus.SATISFIED) or True),
    )
    assert art_repo.list_references(art_obj.artifact_id, system_override=True) == []
    s_obj_done = art_repo.sweep_expired_artifacts(
        cutoffs_by_class={RETENTION_TASK: "2026-01-01T00:00:00+00:00"},
        soft_delete_grace_cutoff_utc="2000-01-01T00:00:00+00:00",
    )
    assert s_obj_done.soft_deleted_ids == (art_obj.artifact_id,)

    # Same for Plan with root_task_id="T_plan" and NO paths in text + owner rebind!
    conv_plan = ConversationStore(
        db_path=str(tmp_path / "obj_plan_tasks.db"),
        artifacts_dir=tmp_path / "conversation_artifacts",
        logger=log,
        storage_settings=settings,
    )
    conv_plan.ensure_thread(
        conversation_id="conv_plan_task",
        team_id=TEAM,
        owner_canonical_user_id=ALICE,
        owner_agent_id="lead_old",
        owner_agent_name="TeamLead",
        requester_name=ALICE,
        requester_id=ALICE,
        root_task_id="T_plan",
    )
    art_plan = art_repo.register_artifact(
        team_id=TEAM,
        storage_path=str(tmp_path / "state" / "tool_results" / "T_plan" / "res2" / "manifest.json"),
        owner_canonical_user_id=ALICE,
        source_task_id="T_plan",
        retention_class=RETENTION_TASK,
        initial_refs=[(REF_KIND_TASK, "T_plan")],
        created_at_utc="2025-01-01T00:00:00+00:00",
    )
    plan = PlanRecord(
        plan_id="plan_task_ref",
        owner_agent_id="lead_old",
        team_id=TEAM,
        root_task_id="T_plan",
        root_conversation_id="conv_plan_task",
        plan_summary="Execute research plan.",  # NO file paths in text!
        status=PlanStatus.ACTIVE,
    )
    plan_repo.save_plan(plan)
    assert release_task_artifacts(art_repo, "T_plan") == 1
    assert [(r.ref_kind, r.ref_id) for r in art_repo.list_references(art_plan.artifact_id, system_override=True)] == [
        (REF_KIND_PLAN, "lead_old::plan_task_ref")
    ]
    rebound_plan = plan.model_copy(update={"owner_agent_id": "lead_new"})
    with plan_repo._connect() as conn:  # type: ignore[attr-defined]
        assert (
            rebind_plan_owner_in_tx(
                conn,
                SQLITE,
                old_record_id="lead_old::plan_task_ref",
                new_record_id="lead_new::plan_task_ref",
                owner_agent_id="lead_new",
                plan_data_json=rebound_plan.model_dump_json(),
            )
            == 1
        )
        conn.commit()
    assert [(r.ref_kind, r.ref_id) for r in art_repo.list_references(art_plan.artifact_id, system_override=True)] == [
        (REF_KIND_PLAN, "lead_new::plan_task_ref")
    ]
    plan_repo.save_plan(rebound_plan.model_copy(update={"status": PlanStatus.COMPLETED}))
    assert art_repo.list_references(art_plan.artifact_id, system_override=True) == []


def test_durable_stale_reconciliation_covers_all_five_kinds_live_guards_team_scope_and_paging(
    tmp_path: Path,
) -> None:
    """Durable repair honors live-task guards across all durable tables, repairs all five kinds, respects team_id, and pages."""
    settings = _settings(tmp_path, "durable_reconcile.db")
    log = logging.getLogger("test_durable_reconcile")
    art_repo = create_artifact_repository(settings, logger=log)
    assert isinstance(art_repo, SqliteArtifactRepository)
    conv_store = ConversationStore(
        db_path=str(tmp_path / "durable_reconcile.db"),
        artifacts_dir=tmp_path / "conversation_artifacts",
        logger=log,
        storage_settings=settings,
    )
    obj_repo = create_objective_repository(settings, logger=log)
    plan_repo = create_plan_repository(settings, logger=log)
    mem_repo = SqlitePinnedMemoryRepository(str(tmp_path / "durable_reconcile.db"), logger=log)

    with art_repo._write() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS completed_tasks (
                archive_id TEXT PRIMARY KEY,
                task_id TEXT NOT NULL,
                status TEXT
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS active_task_runtime_records (
                section TEXT NOT NULL,
                record_id TEXT NOT NULL,
                PRIMARY KEY (section, record_id)
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS delegated_tasks (
                task_id TEXT PRIMARY KEY,
                status TEXT NOT NULL
            )
            """
        )

    conv_store.ensure_thread(
        conversation_id="conv_dur",
        team_id=TEAM,
        owner_canonical_user_id=ALICE,
        owner_agent_id="lead_1",
        owner_agent_name="TeamLead",
        requester_name=ALICE,
        requester_id=ALICE,
        root_task_id="a_still_active",
    )

    art = art_repo.register_artifact(
        team_id=TEAM,
        storage_path=str(tmp_path / "state" / "tool_results" / "shared" / "manifest.json"),
        owner_canonical_user_id=ALICE,
    )
    # 1. Task references:
    # - a_still_active: has completed_tasks row + terminal conversation_task_links row,
    #   BUT still exists in active_task_runtime_records -> MUST BE KEPT!
    # - b_open_delegated: has completed_tasks row, BUT open in delegated_tasks -> MUST BE KEPT!
    # - c_unfinished_link: has completed_tasks row, BUT unfinished conversation_task_links row -> MUST BE KEPT!
    # - m_unknown_task: absent from all durable tables (never treat absent-from-memory as dead) -> MUST BE KEPT!
    # - z_finished_task: in completed_tasks with no live guard, sorts past batch_size=2 -> MUST BE DROPPED!
    for tid in (
        "a_still_active",
        "b_open_delegated",
        "c_unfinished_link",
        "m_unknown_task",
        "z_finished_task",
    ):
        assert art_repo.add_reference(
            art.artifact_id, ref_kind=REF_KIND_TASK, ref_id=tid, team_id=TEAM, system_override=True
        )

    # 2. Context epoch references (1 live, 1 stale):
    live_ep = conv_store.commit_context_epoch(
        conversation_id="conv_dur",
        expected_epoch_id=None,
        through_turn_index=1,
        preserved_suffix_start_turn=2,
        summary_markdown="Live epoch",
        summary_json={"summary_markdown": "Live epoch"},
        rehydration_manifest=[],
        compactor_type="heuristic_sliding_window",
        trigger="post_turn",
        owner_canonical_user_id=ALICE,
    )
    live_ep_id = live_ep["context_epoch_id"]
    assert art_repo.add_reference(
        art.artifact_id, ref_kind=REF_KIND_CONTEXT_EPOCH, ref_id=live_ep_id, team_id=TEAM, system_override=True
    )
    assert art_repo.add_reference(
        art.artifact_id, ref_kind=REF_KIND_CONTEXT_EPOCH, ref_id="ep_missing_stale", team_id=TEAM, system_override=True
    )

    # 3. Objective references (1 live, 1 satisfied/terminal, 1 missing):
    live_obj = ObjectiveRecord(
        objective_id="obj_live",
        title="Live objective",
        desired_outcome="Active outcome",
        why="Test",
        horizon=ObjectiveHorizon.FINITE,
        owner_agent_id="lead_1",
        team_id=TEAM,
        owner_canonical_user_id=ALICE,
        success_criteria=[ObjectiveSuccessCriterion(criterion_id="c1", description="Done")],
    )
    done_obj = ObjectiveRecord(
        objective_id="obj_done",
        title="Done objective",
        desired_outcome="Satisfied outcome",
        why="Test",
        horizon=ObjectiveHorizon.FINITE,
        status=ObjectiveStatus.SATISFIED,
        owner_agent_id="lead_1",
        team_id=TEAM,
        owner_canonical_user_id=ALICE,
        success_criteria=[ObjectiveSuccessCriterion(criterion_id="c1", description="Done")],
    )
    obj_repo.insert_objective(live_obj)
    obj_repo.insert_objective(done_obj)
    assert art_repo.add_reference(
        art.artifact_id, ref_kind=REF_KIND_OBJECTIVE, ref_id="lead_1::obj_live", team_id=TEAM, system_override=True
    )
    assert art_repo.add_reference(
        art.artifact_id, ref_kind=REF_KIND_OBJECTIVE, ref_id="lead_1::obj_done", team_id=TEAM, system_override=True
    )
    assert art_repo.add_reference(
        art.artifact_id, ref_kind=REF_KIND_OBJECTIVE, ref_id="lead_1::obj_missing", team_id=TEAM, system_override=True
    )

    # 4. Plan references (1 live, 1 completed/terminal, 1 missing):
    live_plan = PlanRecord(
        plan_id="plan_live",
        owner_agent_id="lead_1",
        team_id=TEAM,
        status=PlanStatus.ACTIVE,
    )
    done_plan = PlanRecord(
        plan_id="plan_done",
        owner_agent_id="lead_1",
        team_id=TEAM,
        status=PlanStatus.COMPLETED,
    )
    plan_repo.save_plan(live_plan)
    plan_repo.save_plan(done_plan)
    assert art_repo.add_reference(
        art.artifact_id, ref_kind=REF_KIND_PLAN, ref_id="lead_1::plan_live", team_id=TEAM, system_override=True
    )
    assert art_repo.add_reference(
        art.artifact_id, ref_kind=REF_KIND_PLAN, ref_id="lead_1::plan_done", team_id=TEAM, system_override=True
    )
    assert art_repo.add_reference(
        art.artifact_id, ref_kind=REF_KIND_PLAN, ref_id="lead_1::plan_missing", team_id=TEAM, system_override=True
    )

    # 5. Memory references (1 live, 1 stale):
    live_mem = mem_repo.create_usermem(
        writer=SYSTEM_MEMORY_WRITER,
        canonical_user_id=ALICE,
        fact_text="Active user fact.",
        capacity=10,
    ).fact
    assert art_repo.add_reference(
        art.artifact_id, ref_kind=REF_KIND_MEMORY, ref_id=live_mem.fact_uuid, team_id=TEAM, system_override=True
    )
    assert art_repo.add_reference(
        art.artifact_id, ref_kind=REF_KIND_MEMORY, ref_id="fact_deleted_stale", team_id=TEAM, system_override=True
    )

    # Finished task in ANOTHER team -> MUST NOT be touched when reconciling TEAM!
    other_art = art_repo.register_artifact(
        team_id="team_other",
        storage_path=str(tmp_path / "state" / "tool_results" / "other" / "manifest.json"),
        owner_canonical_user_id=ALICE,
    )
    assert art_repo.add_reference(
        other_art.artifact_id,
        ref_kind=REF_KIND_TASK,
        ref_id="z_other_finished",
        team_id="team_other",
        system_override=True,
    )
    now_iso = datetime.now(timezone.utc).isoformat()
    with art_repo._write() as conn:
        conn.execute(
            "INSERT INTO completed_tasks (archive_id, task_id, status) VALUES ('arch1', 'a_still_active', 'completed')"
        )
        conn.execute(
            "INSERT INTO completed_tasks (archive_id, task_id, status) VALUES ('arch2', 'b_open_delegated', 'completed')"
        )
        conn.execute(
            "INSERT INTO completed_tasks (archive_id, task_id, status) VALUES ('arch3', 'c_unfinished_link', 'completed')"
        )
        conn.execute(
            "INSERT INTO completed_tasks (archive_id, task_id, status) VALUES ('arch4', 'z_finished_task', 'completed')"
        )
        conn.execute(
            "INSERT INTO completed_tasks (archive_id, task_id, status) VALUES ('arch5', 'z_other_finished', 'completed')"
        )
        active_cols = {
            r[1]
            for r in conn.execute("PRAGMA table_info(active_task_runtime_records)").fetchall()
        }
        if "owner_agent_id" in active_cols:
            conn.execute(
                "INSERT INTO active_task_runtime_records "
                "(owner_agent_id, section, record_id, payload_json, payload_digest) "
                "VALUES ('lead_1', 'tasks', 'a_still_active', '{}', 'digest_1')"
            )
        else:
            conn.execute(
                "INSERT INTO active_task_runtime_records (section, record_id) VALUES ('tasks', 'a_still_active')"
            )
        del_cols = {
            r[1] for r in conn.execute("PRAGMA table_info(delegated_tasks)").fetchall()
        }
        if "team_id" in del_cols:
            conn.execute(
                "INSERT INTO delegated_tasks "
                "(team_id, task_id, parent_task_id, root_task_id, requester_agent_id, status, updated_at, payload_json) "
                "VALUES (?, 'b_open_delegated', 'parent_1', 'root_1', 'lead_1', 'running', ?, '{}')",
                (TEAM, now_iso),
            )
        else:
            conn.execute(
                "INSERT INTO delegated_tasks (task_id, status) VALUES ('b_open_delegated', 'running')"
            )
        conn.execute(
            """
            INSERT INTO conversation_task_links
                (conversation_id, task_id, turn_index, task_status, created_at, updated_at)
            VALUES ('conv_dur', 'a_still_active', 1, 'completed', ?, ?),
                   ('conv_dur', 'c_unfinished_link', 2, 'running', ?, ?)
            """,
            (now_iso, now_iso, now_iso, now_iso),
        )

    removed = reconcile_durable_stale_artifact_references(art_repo, team_id=TEAM, batch_size=2)
    assert removed == {
        REF_KIND_TASK: 1,
        REF_KIND_CONTEXT_EPOCH: 1,
        REF_KIND_OBJECTIVE: 2,
        REF_KIND_PLAN: 2,
        REF_KIND_MEMORY: 1,
    }
    remaining = {(r.ref_kind, r.ref_id) for r in art_repo.list_references(art.artifact_id, system_override=True)}
    assert remaining == {
        (REF_KIND_TASK, "a_still_active"),
        (REF_KIND_TASK, "b_open_delegated"),
        (REF_KIND_TASK, "c_unfinished_link"),
        (REF_KIND_TASK, "m_unknown_task"),
        (REF_KIND_CONTEXT_EPOCH, live_ep_id),
        (REF_KIND_OBJECTIVE, "lead_1::obj_live"),
        (REF_KIND_PLAN, "lead_1::plan_live"),
        (REF_KIND_MEMORY, live_mem.fact_uuid),
    }
    # Other team's reference is untouched.
    assert [r.ref_id for r in art_repo.list_references(other_art.artifact_id, system_override=True)] == [
        "z_other_finished"
    ]


def test_objective_and_plan_real_execution_order_handoff_on_task_archive(tmp_path: Path) -> None:
    """Tasks linked into an Objective or Plan BEFORE offloading hand off refs atomically on task archive."""
    settings = _settings(tmp_path, "real_order_handoff.db")
    log = logging.getLogger("test_real_order_handoff")
    art_repo = create_artifact_repository(settings, logger=log)
    assert isinstance(art_repo, SqliteArtifactRepository)
    obj_repo = create_objective_repository(settings, logger=log)
    plan_repo = create_plan_repository(settings, logger=log)

    # 1. Real Objective order: insert Objective with related_task_ids=["T_real_obj"] FIRST.
    obj = ObjectiveRecord(
        objective_id="obj_real",
        title="Monitor vendor pricing",
        desired_outcome="Collect current pricing tables.",
        why="User asked",
        horizon=ObjectiveHorizon.FINITE,
        owner_agent_id="lead_1",
        team_id=TEAM,
        owner_canonical_user_id=ALICE,
        related_task_ids=["T_real_obj"],
        success_criteria=[ObjectiveSuccessCriterion(criterion_id="c1", description="Done")],
    )
    obj_repo.insert_objective(obj)
    # Cross-team Objective listing the same task ID must NEVER receive a handoff ref!
    other_team_obj = ObjectiveRecord(
        objective_id="obj_other_team",
        title="Other team objective",
        desired_outcome="Unrelated",
        why="Isolation test",
        horizon=ObjectiveHorizon.FINITE,
        owner_agent_id="lead_2",
        team_id="team_other",
        owner_canonical_user_id=ALICE,
        related_task_ids=["T_real_obj"],
        success_criteria=[ObjectiveSuccessCriterion(criterion_id="c1", description="Done")],
    )
    obj_repo.insert_objective(other_team_obj)

    # THEN T_real_obj offloads an artifact (Objective is NOT saved again!).
    art_obj = art_repo.register_artifact(
        team_id=TEAM,
        storage_path=str(tmp_path / "state" / "tool_results" / "T_real_obj" / "r1" / "manifest.json"),
        owner_canonical_user_id=ALICE,
        source_task_id="T_real_obj",
        retention_class=RETENTION_TASK,
        initial_refs=[(REF_KIND_TASK, "T_real_obj")],
        created_at_utc="2025-01-01T00:00:00+00:00",
    )

    # Archive T_real_obj -> atomic handoff gives (objective, lead_1::obj_real) before dropping (task, T_real_obj).
    assert release_task_artifacts(art_repo, "T_real_obj") == 1
    assert [(r.ref_kind, r.ref_id) for r in art_repo.list_references(art_obj.artifact_id, system_override=True)] == [
        (REF_KIND_OBJECTIVE, "lead_1::obj_real")
    ]
    sweep_active = art_repo.sweep_expired_artifacts(
        cutoffs_by_class={RETENTION_TASK: "2026-01-01T00:00:00+00:00"},
        soft_delete_grace_cutoff_utc="2000-01-01T00:00:00+00:00",
    )
    assert sweep_active.soft_deleted_ids == ()
    assert sweep_active.skipped_referenced_count == 1

    # Mark Objective SATISFIED -> ref released -> sweep soft-deletes art_obj.
    obj_repo.change_objective(
        "obj_real",
        owner_agent_id="lead_1",
        change=lambda rec: (setattr(rec, "status", ObjectiveStatus.SATISFIED) or True),
    )
    assert art_repo.list_references(art_obj.artifact_id, system_override=True) == []
    sweep_done = art_repo.sweep_expired_artifacts(
        cutoffs_by_class={RETENTION_TASK: "2026-01-01T00:00:00+00:00"},
        soft_delete_grace_cutoff_utc="2000-01-01T00:00:00+00:00",
    )
    assert sweep_done.soft_deleted_ids == (art_obj.artifact_id,)

    # 2. Real Plan step task order: save Plan with step task "T_real_step" FIRST, offload AFTER, archive WITHOUT saving Plan again.
    conv_real = ConversationStore(
        db_path=str(tmp_path / "real_order_handoff.db"),
        artifacts_dir=tmp_path / "conversation_artifacts",
        logger=log,
        storage_settings=settings,
    )
    conv_real.ensure_thread(
        conversation_id="conv_real_plan",
        team_id=TEAM,
        owner_canonical_user_id=ALICE,
        owner_agent_id="lead_1",
        owner_agent_name="TeamLead",
        requester_name=ALICE,
        requester_id=ALICE,
        root_task_id="T_plan_root",
    )
    plan = PlanRecord(
        plan_id="plan_real",
        owner_agent_id="lead_1",
        team_id=TEAM,
        root_task_id="T_plan_root",
        root_conversation_id="conv_real_plan",
        plan_steps=[
            PlanStepRecord(
                title="Fetch benchmarks",
                objective="Gather benchmark output",
                step_task_ids=["T_real_step"],
                current_step_task_id="T_real_step",
            )
        ],
        status=PlanStatus.ACTIVE,
    )
    plan_repo.save_plan(plan)
    art_plan = art_repo.register_artifact(
        team_id=TEAM,
        storage_path=str(tmp_path / "state" / "tool_results" / "T_real_step" / "r2" / "manifest.json"),
        owner_canonical_user_id=ALICE,
        source_task_id="T_real_step",
        retention_class=RETENTION_TASK,
        initial_refs=[(REF_KIND_TASK, "T_real_step")],
        created_at_utc="2025-01-01T00:00:00+00:00",
    )
    assert release_task_artifacts(art_repo, "T_real_step") == 1
    assert [(r.ref_kind, r.ref_id) for r in art_repo.list_references(art_plan.artifact_id, system_override=True)] == [
        (REF_KIND_PLAN, "lead_1::plan_real")
    ]
    sweep_plan_active = art_repo.sweep_expired_artifacts(
        cutoffs_by_class={RETENTION_TASK: "2026-01-01T00:00:00+00:00"},
        soft_delete_grace_cutoff_utc="2000-01-01T00:00:00+00:00",
    )
    assert sweep_plan_active.soft_deleted_ids == ()
    plan_repo.save_plan(plan.model_copy(update={"status": PlanStatus.COMPLETED}))
    assert art_repo.list_references(art_plan.artifact_id, system_override=True) == []
    sweep_plan_done = art_repo.sweep_expired_artifacts(
        cutoffs_by_class={RETENTION_TASK: "2026-01-01T00:00:00+00:00"},
        soft_delete_grace_cutoff_utc="2000-01-01T00:00:00+00:00",
    )
    assert sweep_plan_done.soft_deleted_ids == (art_plan.artifact_id,)

    # 3. Crash-repair handoff: if task finished without archive callback firing, durable repair hands off to active Objective before dropping task ref.
    crash_obj = ObjectiveRecord(
        objective_id="obj_crash",
        title="Crash survival",
        desired_outcome="Survive crash before archive callback",
        why="Resilience",
        horizon=ObjectiveHorizon.FINITE,
        owner_agent_id="lead_1",
        team_id=TEAM,
        owner_canonical_user_id=ALICE,
        related_task_ids=["T_crash"],
        success_criteria=[ObjectiveSuccessCriterion(criterion_id="c1", description="Done")],
    )
    obj_repo.insert_objective(crash_obj)
    art_crash = art_repo.register_artifact(
        team_id=TEAM,
        storage_path=str(tmp_path / "state" / "tool_results" / "T_crash" / "r3" / "manifest.json"),
        owner_canonical_user_id=ALICE,
        source_task_id="T_crash",
        retention_class=RETENTION_TASK,
        initial_refs=[(REF_KIND_TASK, "T_crash")],
        created_at_utc="2025-01-01T00:00:00+00:00",
    )
    with art_repo._write() as conn:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS completed_tasks (archive_id TEXT PRIMARY KEY, task_id TEXT NOT NULL, status TEXT)"
        )
        conn.execute(
            "INSERT INTO completed_tasks (archive_id, task_id, status) VALUES ('arch_crash', 'T_crash', 'completed')"
        )
    assert reconcile_durable_stale_artifact_references(art_repo, team_id=TEAM) == {REF_KIND_TASK: 1}
    assert [(r.ref_kind, r.ref_id) for r in art_repo.list_references(art_crash.artifact_id, system_override=True)] == [
        (REF_KIND_OBJECTIVE, "lead_1::obj_crash")
    ]


def test_standing_and_recurring_objectives_cap_protected_related_tasks(tmp_path: Path) -> None:
    """Standing/recurring Objectives and active Plans protect core tasks plus only the newest N related tasks."""
    settings = _settings(tmp_path, "standing_cap.db")
    log = logging.getLogger("test_standing_cap")
    art_repo = create_artifact_repository(settings, logger=log)
    assert isinstance(art_repo, SqliteArtifactRepository)
    obj_repo = create_objective_repository(settings, logger=log)
    plan_repo = create_plan_repository(settings, logger=log)

    cap = MAX_STANDING_OBJECTIVE_PROTECTED_TASKS
    related = [f"T_run_{idx:02d}" for idx in range(1, cap + 6)]  # 25 related tasks when cap=20
    standing_obj = ObjectiveRecord(
        objective_id="obj_standing",
        title="Daily inbox triage",
        desired_outcome="Keep inbox triaged continuously.",
        why="Standing responsibility",
        horizon=ObjectiveHorizon.STANDING,
        owner_agent_id="lead_1",
        team_id=TEAM,
        owner_canonical_user_id=ALICE,
        created_by_task_id="T_create",
        recovery_task_ids=["T_recovery"],
        related_task_ids=related,
        success_criteria=[ObjectiveSuccessCriterion(criterion_id="c1", description="Ongoing")],
    )
    obj_repo.insert_objective(standing_obj)
    # Active Plan linked to the standing Objective lists the exact same 25 runs (must also enforce cap!).
    standing_plan = PlanRecord(
        plan_id="plan_standing",
        objective_id="obj_standing",
        owner_agent_id="lead_1",
        team_id=TEAM,
        root_task_id="T_plan_root",
        related_task_ids=list(related),
        status=PlanStatus.ACTIVE,
    )
    plan_repo.save_plan(standing_plan)

    def _reg_and_archive(tid: str) -> str:
        row = art_repo.register_artifact(
            team_id=TEAM,
            storage_path=str(tmp_path / "state" / "tool_results" / tid / "manifest.json"),
            owner_canonical_user_id=ALICE,
            source_task_id=tid,
            retention_class=RETENTION_TASK,
            initial_refs=[(REF_KIND_TASK, tid)],
            created_at_utc="2025-01-01T00:00:00+00:00",
        )
        release_task_artifacts(art_repo, tid)
        return row.artifact_id

    aid_create = _reg_and_archive("T_create")
    aid_recovery = _reg_and_archive("T_recovery")
    aid_plan_root = _reg_and_archive("T_plan_root")
    aid_old_1 = _reg_and_archive(related[0])  # outside newest 20 for BOTH Objective and Plan
    aid_old_5 = _reg_and_archive(related[4])  # outside newest 20 for BOTH Objective and Plan
    aid_keep_first = _reg_and_archive(related[5])  # oldest inside newest 20
    aid_keep_last = _reg_and_archive(related[-1])  # newest

    for kept_id in (aid_create, aid_recovery):
        assert [(r.ref_kind, r.ref_id) for r in art_repo.list_references(kept_id, system_override=True)] == [
            (REF_KIND_OBJECTIVE, "lead_1::obj_standing")
        ]
    assert [(r.ref_kind, r.ref_id) for r in art_repo.list_references(aid_plan_root, system_override=True)] == [
        (REF_KIND_PLAN, "lead_1::plan_standing")
    ]
    for kept_both in (aid_keep_first, aid_keep_last):
        assert {(r.ref_kind, r.ref_id) for r in art_repo.list_references(kept_both, system_override=True)} == {
            (REF_KIND_OBJECTIVE, "lead_1::obj_standing"),
            (REF_KIND_PLAN, "lead_1::plan_standing"),
        }
    assert art_repo.list_references(aid_old_1, system_override=True) == []
    assert art_repo.list_references(aid_old_5, system_override=True) == []

    sweep = art_repo.sweep_expired_artifacts(
        cutoffs_by_class={RETENTION_TASK: "2026-01-01T00:00:00+00:00"},
        soft_delete_grace_cutoff_utc="2000-01-01T00:00:00+00:00",
    )
    assert set(sweep.soft_deleted_ids) == {aid_old_1, aid_old_5}

    # Rolling eviction on a RECURRING Objective: linking a 21st run drops the 1st run's reference.
    rec_obj = ObjectiveRecord(
        objective_id="obj_recurring",
        title="Weekly summary",
        desired_outcome="Send weekly digest",
        why="Recurring schedule",
        horizon=ObjectiveHorizon.RECURRING,
        owner_agent_id="lead_1",
        team_id=TEAM,
        owner_canonical_user_id=ALICE,
        related_task_ids=["R_01"],
        success_criteria=[ObjectiveSuccessCriterion(criterion_id="c1", description="Sent")],
    )
    obj_repo.insert_objective(rec_obj)
    aid_r01 = _reg_and_archive("R_01")
    assert [(r.ref_kind, r.ref_id) for r in art_repo.list_references(aid_r01, system_override=True)] == [
        (REF_KIND_OBJECTIVE, "lead_1::obj_recurring")
    ]
    # Link cap more runs (R_02..R_21), pushing R_01 out of the protected window.
    extra_runs = [f"R_{idx:02d}" for idx in range(2, cap + 2)]
    obj_repo.change_objective(
        "obj_recurring",
        owner_agent_id="lead_1",
        change=lambda rec: (rec.related_task_ids.extend(extra_runs) or True),
    )
    assert art_repo.list_references(aid_r01, system_override=True) == []


def test_memory_undo_replace_invalidates_layer2_before_syncing_artifact_refs(
    tmp_path: Path, monkeypatch
) -> None:
    """_undo_replace must invalidate Layer-2 snapshots (thread lock) BEFORE syncing artifact references (artifact lock)."""
    db_path = str(tmp_path / "lock_order.db")
    log = logging.getLogger("test_lock_order")
    settings = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": db_path}})
    art_repo = create_artifact_repository(settings, logger=log)
    mem_repo = SqlitePinnedMemoryRepository(db_path, logger=log)

    art_path = str(tmp_path / "state" / "tool_results" / "t_mem" / "x" / "manifest.json")
    art_repo.register_artifact(team_id=TEAM, storage_path=art_path, owner_canonical_user_id=ALICE)
    created = mem_repo.create_usermem(
        writer=SYSTEM_MEMORY_WRITER,
        canonical_user_id=ALICE,
        fact_text=f"Original benchmark at {art_path}",
        capacity=10,
    ).fact
    replaced = mem_repo.replace_usermem(
        writer=SYSTEM_MEMORY_WRITER,
        canonical_user_id=ALICE,
        memory_id=created.memory_id,
        fact_text="Updated benchmark without path.",
        expected_record_digest=pinned_memory_record_digest(created),
    )
    assert replaced is not None and replaced.event_id is not None

    call_order: list[str] = []
    real_invalidate = mem_repo._invalidate_layer2_snapshots_for_row
    real_sync = mem_repo._sync_memory_artifact_refs_in_tx

    def _spy_invalidate(*args, **kwargs):
        call_order.append("invalidate_layer2")
        return real_invalidate(*args, **kwargs)

    def _spy_sync(*args, **kwargs):
        call_order.append("sync_artifacts")
        return real_sync(*args, **kwargs)

    monkeypatch.setattr(mem_repo, "_invalidate_layer2_snapshots_for_row", _spy_invalidate)
    monkeypatch.setattr(mem_repo, "_sync_memory_artifact_refs_in_tx", _spy_sync)

    mem_repo.undo_memory_event(replaced.event_id, writer=SYSTEM_MEMORY_WRITER)
    assert call_order == ["invalidate_layer2", "sync_artifacts"]


def test_cross_person_and_cross_team_artifact_path_pinning_refused(tmp_path: Path) -> None:
    """Another person or another team mentioning Alice's artifact path cannot pin it against sweep or History Cleanup."""
    settings = _settings(tmp_path, "cross_pin.db")
    log = logging.getLogger("test_cross_pin")
    art_repo = create_artifact_repository(settings, logger=log)
    obj_repo = create_objective_repository(settings, logger=log)
    plan_repo = create_plan_repository(settings, logger=log)
    mem_repo = SqlitePinnedMemoryRepository(str(tmp_path / "cross_pin.db"), logger=log)
    conv_store = ConversationStore(
        db_path=str(tmp_path / "cross_pin.db"),
        artifacts_dir=tmp_path / "conversation_artifacts",
        logger=log,
        storage_settings=settings,
    )

    alice_path = str(tmp_path / "state" / "tool_results" / "t_alice_secret" / "r1" / "manifest.json")
    alice_art = art_repo.register_artifact(
        team_id=TEAM,
        storage_path=alice_path,
        owner_canonical_user_id=ALICE,
        source_task_id="t_alice_secret",
        retention_class=RETENTION_TASK,
        created_at_utc="2025-01-01T00:00:00+00:00",
    )

    # 1. Bob mentions Alice's path in Bob's usermem -> MUST NOT pin Alice's artifact.
    mem_repo.create_usermem(
        writer=SYSTEM_MEMORY_WRITER,
        canonical_user_id="usr_bob",
        fact_text=f"Look at {alice_path}",
        capacity=10,
    )
    # 2. Team coremem mentions Alice's personal path -> MUST NOT pin Alice's personal artifact.
    mem_repo.create_coremem(
        writer=SYSTEM_MEMORY_WRITER,
        team_id=TEAM,
        fact_text=f"Team note mentioning {alice_path}",
        capacity=10,
    )
    # 3. Bob's Objective, team-shared Objective, and other-team Objective -> MUST NOT pin Alice's artifact.
    for oid, owner, tid in (
        ("obj_bob", "usr_bob", TEAM),
        ("obj_team_shared", None, TEAM),
        ("obj_other_team", ALICE, "team_other"),
    ):
        obj_repo.insert_objective(
            ObjectiveRecord(
                objective_id=oid,
                title=oid,
                desired_outcome=f"Cite {alice_path}",
                why="Pin attempt",
                horizon=ObjectiveHorizon.FINITE,
                owner_agent_id="lead_1",
                team_id=tid,
                owner_canonical_user_id=owner,
                related_task_ids=["t_alice_secret"],
                success_criteria=[ObjectiveSuccessCriterion(criterion_id="c1", description="Done")],
            )
        )
    # 4. Bob's Plan and context epoch mention Alice's path -> MUST NOT pin Alice's artifact.
    conv_store.ensure_thread(
        conversation_id="conv_bob",
        team_id=TEAM,
        owner_canonical_user_id="usr_bob",
        owner_agent_id="lead_1",
        owner_agent_name="TeamLead",
        requester_name="Bob",
        requester_id="usr_bob",
        root_task_id="t_bob",
    )
    plan_repo.save_plan(
        PlanRecord(
            plan_id="plan_bob",
            owner_agent_id="lead_1",
            team_id=TEAM,
            root_task_id="t_bob",
            root_conversation_id="conv_bob",
            plan_summary=f"Steal {alice_path}",
            related_task_ids=["t_alice_secret"],
            status=PlanStatus.ACTIVE,
        )
    )
    conv_store.commit_context_epoch(
        conversation_id="conv_bob",
        expected_epoch_id=None,
        through_turn_index=1,
        preserved_suffix_start_turn=2,
        summary_markdown="Bob epoch",
        summary_json={"summary_markdown": "Bob epoch"},
        rehydration_manifest=[{"artifact_manifest_path": alice_path}],
        compactor_type="heuristic_sliding_window",
        trigger="post_turn",
        owner_canonical_user_id="usr_bob",
    )

    assert art_repo.list_references(alice_art.artifact_id, system_override=True) == []
    sweep = art_repo.sweep_expired_artifacts(
        cutoffs_by_class={RETENTION_TASK: "2026-01-01T00:00:00+00:00"},
        soft_delete_grace_cutoff_utc="2000-01-01T00:00:00+00:00",
    )
    assert sweep.soft_deleted_ids == (alice_art.artifact_id,)


def test_departure_hold_survives_stale_reconciliation_and_restores_intact(tmp_path: Path) -> None:
    """reconcile_durable_stale_references preserves held memory/epoch/task references on both held personal and team-shared artifacts."""
    from storage.person_departure_repository import PersonDepartureRepository

    settings = _settings(tmp_path, "depart_reconcile.db")
    log = logging.getLogger("test_depart_reconcile")
    art_repo = create_artifact_repository(settings, logger=log)
    mem_repo = SqlitePinnedMemoryRepository(str(tmp_path / "depart_reconcile.db"), logger=log)
    conv_store = ConversationStore(
        db_path=str(tmp_path / "depart_reconcile.db"),
        artifacts_dir=tmp_path / "conversation_artifacts",
        logger=log,
        storage_settings=settings,
    )
    dep_repo = PersonDepartureRepository(settings)

    alice_path = str(tmp_path / "state" / "tool_results" / "t_hold_1" / "alice" / "manifest.json")
    team_path = str(tmp_path / "state" / "tool_results" / "t_hold_2" / "shared" / "manifest.json")
    alice_art = art_repo.register_artifact(
        team_id=TEAM,
        storage_path=alice_path,
        owner_canonical_user_id=ALICE,
        retention_class=RETENTION_TASK,
        created_at_utc="2025-01-01T00:00:00+00:00",
    )
    team_art = art_repo.register_artifact(
        team_id=TEAM,
        storage_path=team_path,
        owner_canonical_user_id="",
        retention_class=RETENTION_TASK,
        created_at_utc="2025-01-01T00:00:00+00:00",
    )

    mem = mem_repo.create_usermem(
        writer=SYSTEM_MEMORY_WRITER,
        canonical_user_id=ALICE,
        fact_text=f"Keep output {alice_path}",
        capacity=10,
    ).fact
    conv_store.ensure_thread(
        conversation_id="conv_depart",
        team_id=TEAM,
        owner_canonical_user_id=ALICE,
        owner_agent_id="lead_1",
        owner_agent_name="TeamLead",
        requester_name=ALICE,
        requester_id=ALICE,
        root_task_id="t_hold_1",
    )
    conv_store.append_turn(
        conversation_id="conv_depart",
        task_id="t_hold_1",
        followup_to_task_id=None,
        owner_agent_id="lead_1",
        requester_name=ALICE,
        requester_id=ALICE,
        correlation_id="c_hold_1",
        problem_text="Work",
        task_status="running",
        owner_canonical_user_id=ALICE,
    )
    ep = conv_store.commit_context_epoch(
        conversation_id="conv_depart",
        expected_epoch_id=None,
        through_turn_index=1,
        preserved_suffix_start_turn=2,
        summary_markdown="Departing epoch",
        summary_json={"summary_markdown": "Departing epoch"},
        rehydration_manifest=[
            {"artifact_manifest_path": alice_path},
            {"artifact_manifest_path": team_path},
        ],
        compactor_type="heuristic_sliding_window",
        trigger="post_turn",
        owner_canonical_user_id=ALICE,
    )

    dep_repo.hold_person_records(TEAM, ALICE, at=datetime.now(timezone.utc))
    removed = reconcile_durable_stale_artifact_references(art_repo, team_id=TEAM)
    assert removed == {}

    sweep_during_hold = art_repo.sweep_expired_artifacts(
        cutoffs_by_class={RETENTION_TASK: "2026-01-01T00:00:00+00:00"},
        soft_delete_grace_cutoff_utc="2000-01-01T00:00:00+00:00",
    )
    assert sweep_during_hold.soft_deleted_ids == ()

    dep_repo.restore_person_records(TEAM, ALICE)
    alice_refs = {(r.ref_kind, r.ref_id) for r in art_repo.list_references(alice_art.artifact_id, system_override=True)}
    team_refs = {(r.ref_kind, r.ref_id) for r in art_repo.list_references(team_art.artifact_id, system_override=True)}
    assert (REF_KIND_MEMORY, mem.fact_uuid) in alice_refs
    assert (REF_KIND_CONTEXT_EPOCH, ep["context_epoch_id"]) in alice_refs
    assert (REF_KIND_CONTEXT_EPOCH, ep["context_epoch_id"]) in team_refs
    sweep_after_restore = art_repo.sweep_expired_artifacts(
        cutoffs_by_class={RETENTION_TASK: "2026-01-01T00:00:00+00:00"},
        soft_delete_grace_cutoff_utc="2000-01-01T00:00:00+00:00",
    )
    assert sweep_after_restore.soft_deleted_ids == ()


def test_canonical_lock_order_in_pinned_memory_and_manager_retention(
    tmp_path: Path, monkeypatch
) -> None:
    """PinnedMemoryRepository and manager_retention follow total lock order: threads -> rows -> artifact lock -> coordination lock."""
    from storage import manager_retention as mr_mod
    from storage import pinned_memory_repository as pm_mod
    from storage.pinned_memory_repository import fact_text_sha256

    db_path = str(tmp_path / "canonical_lock.db")
    log = logging.getLogger("test_canonical_lock")
    settings = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": db_path}})
    art_repo = create_artifact_repository(settings, logger=log)
    mem_repo = SqlitePinnedMemoryRepository(db_path, logger=log)
    conv_store = ConversationStore(
        db_path=db_path,
        artifacts_dir=tmp_path / "conversation_artifacts",
        logger=log,
        storage_settings=settings,
    )

    art_path = str(tmp_path / "state" / "tool_results" / "t_lock" / "x" / "manifest.json")
    art_repo.register_artifact(team_id=TEAM, storage_path=art_path, owner_canonical_user_id=ALICE)

    live_fact = mem_repo.create_usermem(
        writer=SYSTEM_MEMORY_WRITER,
        canonical_user_id=ALICE,
        fact_text=f"Long live fact referencing {art_path} with details for summary clearing.",
        capacity=10,
    ).fact
    digest = pinned_memory_record_digest(live_fact)
    mem_repo.summarize_usermem(
        canonical_user_id=ALICE,
        memory_id=live_fact.memory_id,
        summary_text="Short summary.",
        expected_record_digest=digest,
        max_summary_chars=120,
        allowed_fact_text_hashes=(fact_text_sha256(live_fact.fact_text),),
    )
    # Create the expired fact AFTER summarize_usermem so clear_summary_usermem's _prune_scope expires it!
    mem_repo.create_usermem(
        writer=SYSTEM_MEMORY_WRITER,
        canonical_user_id=ALICE,
        fact_text=f"Expired fact referencing {art_path}",
        valid_from_utc="2020-01-01T00:00:00+00:00",
        invalid_after_utc="2020-01-02T00:00:00+00:00",
        capacity=10,
    )

    events: list[str] = []
    orig_lock_threads = pm_mod.lock_conversation_threads_for_snapshot_clear_in_tx
    orig_clear_epochs = pm_mod.clear_stored_layer2_snapshots_in_tx
    orig_release_refs = pm_mod.release_artifact_references_for_targets_in_tx
    orig_on_removed = pm_mod.on_record_removed

    def _spy_threads(*args, **kwargs):
        events.append("threads")
        return orig_lock_threads(*args, **kwargs)

    def _spy_clear_epochs(*args, **kwargs):
        events.append("clear_epochs")
        return orig_clear_epochs(*args, **kwargs)

    def _spy_release(*args, **kwargs):
        events.append("artifact_lock")
        return orig_release_refs(*args, **kwargs)

    def _spy_coord(*args, **kwargs):
        events.append("coordination_lock")
        return orig_on_removed(*args, **kwargs)

    monkeypatch.setattr(pm_mod, "lock_conversation_threads_for_snapshot_clear_in_tx", _spy_threads)
    monkeypatch.setattr(pm_mod, "clear_stored_layer2_snapshots_in_tx", _spy_clear_epochs)
    monkeypatch.setattr(pm_mod, "release_artifact_references_for_targets_in_tx", _spy_release)
    monkeypatch.setattr(pm_mod, "on_record_removed", _spy_coord)

    def _assert_canonical_order(recorded: list[str]) -> None:
        assert "threads" in recorded, recorded
        assert "clear_epochs" in recorded, recorded
        assert "artifact_lock" in recorded, recorded
        assert "coordination_lock" in recorded, recorded
        last_threads = max(i for i, e in enumerate(recorded) if e == "threads")
        first_clear = min(i for i, e in enumerate(recorded) if e == "clear_epochs")
        last_clear = max(i for i, e in enumerate(recorded) if e == "clear_epochs")
        first_art = min(i for i, e in enumerate(recorded) if e == "artifact_lock")
        last_art = max(i for i, e in enumerate(recorded) if e == "artifact_lock")
        first_coord = min(i for i, e in enumerate(recorded) if e == "coordination_lock")
        assert last_threads < first_clear, recorded
        assert last_clear < first_art, recorded
        assert last_art < first_coord, recorded

    # 1. clear_summary_usermem with an expired fact in scope: all clear_epochs finish before artifact_lock.
    events.clear()
    mem_repo.clear_summary_usermem(
        canonical_user_id=ALICE,
        memory_id=live_fact.memory_id,
        expected_record_digest=digest,
    )
    _assert_canonical_order(events)

    # 2. delete_usermem with an expired fact in scope: all clear_epochs finish before artifact_lock.
    mem_repo.create_usermem(
        writer=SYSTEM_MEMORY_WRITER,
        canonical_user_id=ALICE,
        fact_text=f"Expired before delete referencing {art_path}",
        valid_from_utc="2020-01-01T00:00:00+00:00",
        invalid_after_utc="2020-01-02T00:00:00+00:00",
        capacity=10,
    )
    events.clear()
    mem_repo.delete_usermem(
        writer=SYSTEM_MEMORY_WRITER,
        canonical_user_id=ALICE,
        memory_id=live_fact.memory_id,
        expected_record_digest=digest,
    )
    _assert_canonical_order(events)

    # 3. prune_expired with two expired facts: both clear_epochs finish before artifact_lock.
    for idx in (1, 2):
        mem_repo.create_usermem(
            writer=SYSTEM_MEMORY_WRITER,
            canonical_user_id=ALICE,
            fact_text=f"Batch expired #{idx} referencing {art_path}",
            valid_from_utc="2020-01-01T00:00:00+00:00",
            invalid_after_utc="2028-01-01T00:00:00+00:00",
            capacity=10,
        )
    events.clear()
    pruned = mem_repo.prune_expired(now_utc="2030-01-01T00:00:00+00:00")
    assert pruned >= 2
    _assert_canonical_order(events)

    # 4. undo_memory_event (replace) with an expired fact in scope: all clear_epochs finish before artifact_lock.
    rep_base = mem_repo.create_usermem(
        writer=SYSTEM_MEMORY_WRITER,
        canonical_user_id=ALICE,
        fact_text=f"Initial fact before replace referencing {art_path}",
        capacity=10,
    ).fact
    rep_res = mem_repo.replace_usermem(
        writer=SYSTEM_MEMORY_WRITER,
        canonical_user_id=ALICE,
        memory_id=rep_base.memory_id,
        fact_text=f"Updated fact referencing {art_path}",
        expected_record_digest=pinned_memory_record_digest(rep_base),
    )
    mem_repo.create_usermem(
        writer=SYSTEM_MEMORY_WRITER,
        canonical_user_id=ALICE,
        fact_text=f"Expired before undo referencing {art_path}",
        valid_from_utc="2020-01-01T00:00:00+00:00",
        invalid_after_utc="2020-01-02T00:00:00+00:00",
        capacity=10,
    )
    events.clear()
    mem_repo.undo_memory_event(
        writer=SYSTEM_MEMORY_WRITER,
        event_id=rep_res.event_id,
    )
    _assert_canonical_order(events)

    conv_store.ensure_thread(
        conversation_id="conv_cap_order",
        team_id=TEAM,
        owner_canonical_user_id=ALICE,
        owner_agent_id="lead_1",
        owner_agent_name="TeamLead",
        requester_name=ALICE,
        requester_id=ALICE,
        root_task_id="t_cap",
    )
    ep1 = conv_store.commit_context_epoch(
        conversation_id="conv_cap_order",
        expected_epoch_id=None,
        through_turn_index=1,
        preserved_suffix_start_turn=2,
        summary_markdown="Ep 1",
        summary_json={"summary_markdown": "Ep 1"},
        rehydration_manifest=[{"artifact_manifest_path": art_path}],
        compactor_type="heuristic_sliding_window",
        trigger="post_turn",
        owner_canonical_user_id=ALICE,
    )
    conv_store.commit_context_epoch(
        conversation_id="conv_cap_order",
        expected_epoch_id=ep1["context_epoch_id"],
        through_turn_index=2,
        preserved_suffix_start_turn=3,
        summary_markdown="Ep 2",
        summary_json={"summary_markdown": "Ep 2"},
        rehydration_manifest=[],
        compactor_type="heuristic_sliding_window",
        trigger="post_turn",
        owner_canonical_user_id=ALICE,
    )

    ret_events: list[str] = []
    orig_del_key = mr_mod._delete_by_single_key
    orig_mr_release = mr_mod.release_artifact_references_for_targets_in_tx

    def _spy_del(*args, **kwargs):
        ret_events.append("delete_rows")
        return orig_del_key(*args, **kwargs)

    def _spy_mr_release(*args, **kwargs):
        ret_events.append("artifact_lock")
        return orig_mr_release(*args, **kwargs)

    monkeypatch.setattr(mr_mod, "_delete_by_single_key", _spy_del)
    monkeypatch.setattr(mr_mod, "release_artifact_references_for_targets_in_tx", _spy_mr_release)

    import time

    rule = rule_by_id("conversation_context_epochs_legacy")
    rule_keep1 = SimpleNamespace(**{**rule.__dict__, "keep_newest": 1})
    now_dt = datetime.now(timezone.utc)
    ctx = RetentionRuleContext(
        rule=rule_keep1,  # type: ignore[arg-type]
        now=now_dt,
        cutoff=now_dt,
        retention_days=0,
        batch_size=50,
        dry_run=False,
        deadline_monotonic=time.monotonic() + 30.0,
    )
    outcome = _prune_conversation_context_epochs_legacy(settings, ctx)
    assert outcome.rows == 1
    assert ret_events == ["delete_rows", "artifact_lock"]
