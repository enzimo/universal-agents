"""Tests for automatic offloading of oversized delegated worker responses."""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest

from custom_agents.artifact_references import release_task_artifacts
from custom_agents.conversation_store import ConversationStore
from custom_agents.runtime_state_store import RuntimeStateStore
from custom_agents.task_manager import TaskManager
from custom_agents.task_message_runtime import _handle_task_response
from custom_agents.turn_provenance import classify_tool_call
from custom_agents.work_ledger import (
    LABEL_KIND_SUBTASK,
    WorkLedger,
    WorkLedgerChanges,
    WorkLedgerLabelAllocation,
    WorkLedgerTaskUpsert,
)
from custom_agents.worker_mediation import resolve_forwarded_subtask_answer
from custom_agents.worker_response_offloader import (
    DEFAULT_WORKER_RESPONSE_MAX_INLINE_TOKENS,
    WORKER_RESPONSE_ARTIFACT_KIND,
    bounded_worker_response_fallback,
    deterministic_worker_response_dir,
    is_offloaded_worker_response_text,
    offload_worker_response,
    resolve_subtask_provenance,
    resolve_worker_response_max_inline_tokens,
    should_offload_worker_response,
)
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import Task, TaskAnswer
from custom_messages.enums import MessageMetaType, ObjectiveHorizon, ObjectiveStatus, ProgressState
from custom_messages.records.objectives import ObjectiveRecord
from custom_tools.providers.work_ledger import inspect_work_ledger
from custom_tools.runtime_context import set_agent_ref, task_work
from custom_tools.tool_result_artifact_tools import inspect_tool_result_artifact
from storage.artifact_repository import (
    REF_KIND_OBJECTIVE,
    REF_KIND_TASK,
    RETENTION_TASK,
    create_artifact_repository,
    hold_person_artifacts_in_tx,
)
from storage.config import resolve_storage_settings
from storage.objective_repository import create_objective_repository
from storage.sql_dialect import SQLITE

TEAM = "team_worker_offload"
ALICE = "usr_alice"
BOB = "usr_bob"


def _storage_settings(tmp_path: Path, name: str = "offload.db"):
    return resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / name)}})


def _large_answer(prefix: str = "Worker analysis", *, lines_count: int = 500) -> str:
    lines = [
        f"{prefix} line {idx}: detailed verification evidence and metrics for module_{idx} with extra findings."
        for idx in range(1, lines_count + 1)
    ]
    return "\n".join(lines)


def _artifact_row_count(art_repo, manifest_path: str) -> int:
    with art_repo._connect() as conn:  # type: ignore[attr-defined]
        row = conn.execute(
            "SELECT COUNT(*) FROM artifacts WHERE storage_path = ?",
            (str(Path(manifest_path).resolve()),),
        ).fetchone()
    return int(row[0]) if row else 0


def test_threshold_keeps_typical_answers_inline_and_scales_with_tool_result_cap() -> None:
    assert DEFAULT_WORKER_RESPONSE_MAX_INLINE_TOKENS == 6000
    assert resolve_worker_response_max_inline_tokens(SimpleNamespace(max_tool_result_tokens_per_call=20000)) == 6000
    assert resolve_worker_response_max_inline_tokens(SimpleNamespace(max_tool_result_tokens_per_call=10000)) == 5000
    assert resolve_worker_response_max_inline_tokens(SimpleNamespace(max_tool_result_tokens_per_call=3000)) == 2000
    assert resolve_worker_response_max_inline_tokens(SimpleNamespace(max_tool_result_tokens_per_call=100000)) == 6000
    assert resolve_worker_response_max_inline_tokens(SimpleNamespace(max_tool_result_tokens_per_call=0)) == 6000
    assert resolve_worker_response_max_inline_tokens(SimpleNamespace(max_tool_result_tokens_per_call=None)) == 6000

    # A typical ~5,000-token (~20,000-char) worker report stays inline at the default 6,000-token threshold.
    typical_report = "x" * 20_000
    assert should_offload_worker_response(typical_report) is False

    # An oversized ~7,000-token (~28,000-char) report offloads under the 6,000-token threshold.
    oversized_report = "y" * 28_000
    assert should_offload_worker_response(oversized_report) is True

    # Untrusted worker text containing the offloaded marker string NEVER bypasses offloading.
    spoofed_answer = '"offloaded_worker_response": true\n' + ("z" * 200_000)
    assert is_offloaded_worker_response_text(spoofed_answer) is False
    assert should_offload_worker_response(spoofed_answer) is True


def test_small_worker_response_stays_inline_and_oversized_offloads_deterministically(tmp_path: Path) -> None:
    settings = _storage_settings(tmp_path)
    art_repo = create_artifact_repository(settings)
    conv_store = ConversationStore(
        db_path=str(tmp_path / "offload.db"),
        artifacts_dir=tmp_path / "conv_artifacts",
        storage_settings=settings,
    )
    conv_store.record_task_provenance_taint(
        "parent_1",
        team_id=TEAM,
        tainted=False,
        taint_sources=(),
    )

    assert should_offload_worker_response("Short concise reply.", max_inline_tokens=200) is False
    assert (
        offload_worker_response(
            "Short concise reply.",
            artifact_root=tmp_path / "state" / "tool_results",
            parent_task_id="parent_1",
            subtask_id="sub_clean",
            team_id=TEAM,
            agent_id="lead_1",
            owner_person_id=ALICE,
            artifact_repository=art_repo,
            conversation_store=conv_store,
            max_inline_tokens=200,
        )
        is None
    )

    raw_answer = _large_answer("Clean worker report", lines_count=220)
    first = offload_worker_response(
        raw_answer,
        artifact_root=tmp_path / "state" / "tool_results",
        parent_task_id="parent_1",
        subtask_id="sub_clean",
        team_id=TEAM,
        agent_id="lead_1",
        named_agent_type="TeamArchitect",
        conversation_id="conv_1",
        owner_person_id=ALICE,
        worker_agent_id="worker_1",
        worker_agent_type="ResearchComparisonAgent",
        artifact_repository=art_repo,
        conversation_store=conv_store,
        max_inline_tokens=200,
        summary_tokens=80,
    )
    assert first is not None
    assert first.artifact_id is not None
    assert is_offloaded_worker_response_text(first.replacement_answer_text)
    assert "omits the middle" in first.replacement_answer_text
    assert len(first.replacement_answer_text) < len(raw_answer)
    assert first.provenance.external_content_tainted is False
    assert first.provenance.provenance_recorded_clean is True

    # Deterministic directory keyed by (parent_task_id, subtask_id, sha256) with no timestamp.
    expected_dir, expected_manifest = deterministic_worker_response_dir(
        tmp_path / "state" / "tool_results",
        parent_task_id="parent_1",
        subtask_id="sub_clean",
        content_sha256=first.content_sha256,
    )
    assert first.artifact_dir == str(expected_dir)
    assert first.artifact_manifest_path == str(expected_manifest)
    assert (expected_dir / "block_0.txt").read_text(encoding="utf-8") == raw_answer

    manifest = json.loads(expected_manifest.read_text(encoding="utf-8"))
    original_created_at = manifest["created_at"]
    assert manifest["artifact_kind"] == WORKER_RESPONSE_ARTIFACT_KIND
    assert manifest["task_id"] == "parent_1"
    assert manifest["subtask_id"] == "sub_clean"
    assert manifest["external_content_tainted"] is False
    assert manifest["provenance_recorded_clean"] is True
    assert manifest["taint_sources"] == []

    # Redelivery before terminal state reuses the exact same folder, created_at, and single artifact row.
    replay = offload_worker_response(
        raw_answer,
        artifact_root=tmp_path / "state" / "tool_results",
        parent_task_id="parent_1",
        subtask_id="sub_clean",
        team_id=TEAM,
        agent_id="lead_1",
        named_agent_type="TeamArchitect",
        conversation_id="conv_1",
        owner_person_id=ALICE,
        worker_agent_id="worker_1",
        worker_agent_type="ResearchComparisonAgent",
        artifact_repository=art_repo,
        conversation_store=conv_store,
        max_inline_tokens=200,
        summary_tokens=80,
    )
    assert replay is not None
    assert replay.artifact_id == first.artifact_id
    assert replay.artifact_manifest_path == first.artifact_manifest_path
    assert _artifact_row_count(art_repo, first.artifact_manifest_path) == 1
    replayed_manifest = json.loads(expected_manifest.read_text(encoding="utf-8"))
    assert replayed_manifest["created_at"] == original_created_at

    # Already-offloaded replacement text is detected structurally when skip_if_already_offloaded=True.
    assert is_offloaded_worker_response_text(
        first.replacement_answer_text,
        artifact_root=tmp_path / "state" / "tool_results",
    )
    assert (
        should_offload_worker_response(
            first.replacement_answer_text,
            max_inline_tokens=10,
            skip_if_already_offloaded=True,
            artifact_root=tmp_path / "state" / "tool_results",
        )
        is False
    )

    # ArtifactRepository ownership isolation and parent task reference binding.
    alice_row = art_repo.get_artifact_by_path(first.artifact_manifest_path, team_id=TEAM, verified_person_id=ALICE)
    assert alice_row is not None
    assert alice_row.artifact_kind == WORKER_RESPONSE_ARTIFACT_KIND
    assert alice_row.source_task_id == "parent_1"
    assert alice_row.retention_class == RETENTION_TASK
    assert alice_row.metadata["external_content_tainted"] is False
    assert alice_row.metadata["provenance_recorded_clean"] is True
    assert [(r.ref_kind, r.ref_id) for r in art_repo.list_references(alice_row.artifact_id, system_override=True)] == [
        (REF_KIND_TASK, "parent_1")
    ]
    assert art_repo.get_artifact_by_path(first.artifact_manifest_path, team_id=TEAM, verified_person_id=BOB) is None
    assert art_repo.get_artifact_by_path(first.artifact_manifest_path, team_id="other_team", verified_person_id=ALICE) is None


def test_worker_response_provenance_shapes_parent_root_and_fail_closed(tmp_path: Path) -> None:
    settings = _storage_settings(tmp_path, "prov.db")
    conv_store = ConversationStore(
        db_path=str(tmp_path / "prov.db"),
        artifacts_dir=tmp_path / "conv_artifacts",
        storage_settings=settings,
    )

    # Case 1: Taint recorded ONLY on parent_task_id (no subtask row, matching TurnProvenanceHook).
    conv_store.record_task_provenance_taint("parent_tainted", team_id=TEAM, tainted=True, taint_sources=("exa_search",))
    prov_parent = resolve_subtask_provenance(conv_store, subtask_id="sub_no_row_1", parent_task_id="parent_tainted")
    assert prov_parent.external_content_tainted is True
    assert prov_parent.provenance_recorded_clean is False
    assert prov_parent.taint_sources == ("exa_search",)

    # Case 2: Taint recorded ONLY on root_task_id in a nested delegation chain.
    conv_store.record_task_provenance_taint("root_nested", team_id=TEAM, tainted=True, taint_sources=("mcp:docs",))
    prov_nested = resolve_subtask_provenance(
        conv_store,
        subtask_id="sub_leaf",
        parent_task_id="mid_parent",
        root_task_id="root_nested",
    )
    assert prov_nested.external_content_tainted is True
    assert prov_nested.taint_sources == ("mcp:docs",)

    # Case 3: Clean recorded ONLY on root_task_id with no subtask row -> clean.
    conv_store.record_task_provenance_taint("root_clean", team_id=TEAM, tainted=False, taint_sources=())
    prov_clean_root = resolve_subtask_provenance(
        conv_store,
        subtask_id="sub_clean_leaf",
        parent_task_id="mid_clean",
        root_task_id="root_clean",
    )
    assert prov_clean_root.external_content_tainted is False
    assert prov_clean_root.provenance_recorded_clean is True

    # Case 4: Unrecorded provenance or broken store fails closed to tainted.
    unknown_prov = resolve_subtask_provenance(conv_store, subtask_id="sub_unrecorded", parent_task_id="parent_u")
    assert unknown_prov.external_content_tainted is True
    assert unknown_prov.provenance_recorded_clean is False

    broken_store = SimpleNamespace(
        get_tasks_provenance_taint=lambda _ids: (_ for _ in ()).throw(RuntimeError("db offline"))
    )
    failed_prov = resolve_subtask_provenance(broken_store, subtask_id="sub_err", parent_task_id="parent_err")
    assert failed_prov.external_content_tainted is True
    assert failed_prov.provenance_recorded_clean is False
    assert "worker_response:provenance_read_failed" in failed_prov.taint_sources


def test_disk_error_held_conflict_and_register_failure_handling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    settings = _storage_settings(tmp_path, "failures.db")
    art_repo = create_artifact_repository(settings)
    conv_store = ConversationStore(
        db_path=str(tmp_path / "failures.db"),
        artifacts_dir=tmp_path / "conv_artifacts",
        storage_settings=settings,
    )
    conv_store.record_task_provenance_taint("parent_f", team_id=TEAM, tainted=False, taint_sources=())
    raw_answer = _large_answer("Failure path test", lines_count=220)

    # 1. Disk write OSError returns None and logs worker_response_offload_failed.
    def _boom_write(_path: Path, _data: bytes) -> None:
        raise OSError("disk full")

    monkeypatch.setattr("custom_agents.worker_response_offloader._atomic_write_bytes", _boom_write)
    with caplog.at_level(logging.WARNING):
        failed = offload_worker_response(
            raw_answer,
            artifact_root=tmp_path / "state" / "tool_results",
            parent_task_id="parent_f",
            subtask_id="sub_disk_err",
            team_id=TEAM,
            agent_id="lead_1",
            owner_person_id=ALICE,
            artifact_repository=art_repo,
            conversation_store=conv_store,
            max_inline_tokens=200,
        )
    assert failed is None
    assert "event=worker_response_offload_failed" in caplog.text
    fallback = bounded_worker_response_fallback(raw_answer, subtask_id="sub_disk_err", summary_tokens=80)
    assert "truncated_fallback" in fallback
    assert len(fallback) < len(raw_answer)
    monkeypatch.undo()

    # 2. Redelivery against a HELD artifact skips writing and leaves held files untouched.
    first = offload_worker_response(
        raw_answer,
        artifact_root=tmp_path / "state" / "tool_results",
        parent_task_id="parent_f",
        subtask_id="sub_held",
        team_id=TEAM,
        agent_id="lead_1",
        owner_person_id=ALICE,
        artifact_repository=art_repo,
        conversation_store=conv_store,
        max_inline_tokens=200,
    )
    assert first is not None and first.artifact_id is not None
    manifest_path = Path(first.artifact_manifest_path)
    before_bytes = manifest_path.read_bytes()
    with art_repo._connect() as conn:  # type: ignore[attr-defined]
        assert hold_person_artifacts_in_tx(conn, SQLITE, team_id=TEAM, person_id=ALICE) == 1

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        blocked = offload_worker_response(
            raw_answer,
            artifact_root=tmp_path / "state" / "tool_results",
            parent_task_id="parent_f",
            subtask_id="sub_held",
            team_id=TEAM,
            agent_id="lead_1",
            owner_person_id=ALICE,
            artifact_repository=art_repo,
            conversation_store=conv_store,
            max_inline_tokens=200,
        )
    assert blocked is None
    assert "event=worker_response_offload_conflict" in caplog.text
    assert manifest_path.read_bytes() == before_bytes

    # 3. Repository register failure logs warning and reports offloaded_unregistered honestly.
    class _BrokenRepo:
        def get_artifact_by_path(self, *_args, **_kwargs):
            return None

        def register_artifact(self, **_kwargs):
            raise RuntimeError("sqlite busy")

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        unregistered = offload_worker_response(
            raw_answer,
            artifact_root=tmp_path / "state" / "tool_results",
            parent_task_id="parent_f",
            subtask_id="sub_reg_err",
            team_id=TEAM,
            agent_id="lead_1",
            owner_person_id=ALICE,
            artifact_repository=_BrokenRepo(),  # type: ignore[arg-type]
            conversation_store=conv_store,
            max_inline_tokens=200,
        )
    assert unregistered is not None
    assert unregistered.artifact_id is None
    assert "event=worker_response_artifact_register_failed" in caplog.text
    payload = json.loads(unregistered.replacement_answer_text)
    assert payload["status"] == "offloaded_unregistered"
    assert "registration failed" in payload["message"]


def test_inspect_tool_result_artifact_after_objective_handoff_and_provenance_classification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _storage_settings(tmp_path, "inspect_obj.db")
    art_repo = create_artifact_repository(settings)
    obj_repo = create_objective_repository(settings)
    conv_store = ConversationStore(
        db_path=str(tmp_path / "inspect_obj.db"),
        artifacts_dir=tmp_path / "conv_artifacts",
        storage_settings=settings,
    )
    tool_results_root = tmp_path / "state" / "tool_results"

    # Clean worker response bound to parent_clean_task, then handed off to Objective obj_clean.
    conv_store.record_task_provenance_taint("parent_clean_task", team_id=TEAM, tainted=False, taint_sources=())
    clean_offloaded = offload_worker_response(
        _large_answer("Clean objective deliverable", lines_count=220),
        artifact_root=tool_results_root,
        parent_task_id="parent_clean_task",
        subtask_id="sub_clean_obj",
        team_id=TEAM,
        agent_id="lead_1",
        owner_person_id=ALICE,
        artifact_repository=art_repo,
        conversation_store=conv_store,
        max_inline_tokens=200,
    )
    assert clean_offloaded is not None and clean_offloaded.artifact_id is not None

    # Tainted worker response bound to parent_tainted_task.
    conv_store.record_task_provenance_taint("parent_tainted_task", team_id=TEAM, tainted=True, taint_sources=("exa_search",))
    tainted_offloaded = offload_worker_response(
        _large_answer("Tainted web deliverable", lines_count=220),
        artifact_root=tool_results_root,
        parent_task_id="parent_tainted_task",
        subtask_id="sub_tainted_obj",
        team_id=TEAM,
        agent_id="lead_1",
        owner_person_id=ALICE,
        artifact_repository=art_repo,
        conversation_store=conv_store,
        max_inline_tokens=200,
    )
    assert tainted_offloaded is not None and tainted_offloaded.artifact_id is not None

    obj_repo.insert_objective(
        ObjectiveRecord(
            objective_id="obj_clean",
            owner_agent_id="lead_1",
            team_id=TEAM,
            owner_canonical_user_id=ALICE,
            title="Deliver report",
            desired_outcome="Ship verified worker deliverable",
            why="Track worker response artifact handoff",
            horizon=ObjectiveHorizon.FINITE,
            status=ObjectiveStatus.ACTIVE,
            linked_task_ids=["parent_clean_task"],
            progress_summary=f"Saved at {clean_offloaded.artifact_manifest_path}",
            created_at="2026-01-01T00:00:00+00:00",
            updated_at="2026-01-01T00:00:00+00:00",
        )
    )
    release_task_artifacts(art_repo, "parent_clean_task", team_id=TEAM)
    refs = [(r.ref_kind, r.ref_id) for r in art_repo.list_references(clean_offloaded.artifact_id, system_override=True)]
    assert (REF_KIND_TASK, "parent_clean_task") not in refs
    assert (REF_KIND_OBJECTIVE, "lead_1::obj_clean") in refs

    # Later task for ALICE can inspect the Objective-held artifact; BOB is denied.
    fake_tm = SimpleNamespace(
        get_task_info=lambda _tid: None,
        task_archive_repository=SimpleNamespace(get_archived_task=lambda *_a, **_kw: None),
    )
    fake_agent = SimpleNamespace(
        id="lead_1",
        team_id=TEAM,
        task_manager=fake_tm,
        stores=SimpleNamespace(artifact_repository=art_repo),
    )
    monkeypatch.setattr("custom_tools.tool_result_artifact_tools._artifact_root", lambda: tool_results_root.resolve())
    monkeypatch.setattr("custom_tools.runtime_context.active_task_context", lambda _a: ("later_task_2", None))
    active_person = {"id": ALICE}
    monkeypatch.setattr("custom_agents.access_runtime.verified_person_id", lambda _a: active_person["id"])
    set_agent_ref(fake_agent)
    try:
        clean_read = inspect_tool_result_artifact(clean_offloaded.artifact_manifest_path, action="head", max_lines=5)
        assert clean_read["status"] == "success"
        clean_ext, clean_sources = classify_tool_call("inspect_tool_result_artifact", tool_result=clean_read)
        assert clean_ext is False
        assert clean_sources == []

        tainted_read = inspect_tool_result_artifact(tainted_offloaded.artifact_manifest_path, action="head", max_lines=5)
        assert tainted_read["status"] == "success"
        tainted_ext, tainted_sources = classify_tool_call("inspect_tool_result_artifact", tool_result=tainted_read)
        assert tainted_ext is True
        assert "artifact:exa_search" in tainted_sources

        # Missing provenance flags on a worker_response artifact fail closed to tainted.
        missing_flags_ext, missing_sources = classify_tool_call(
            "inspect_tool_result_artifact",
            tool_result={"content": [{"text": json.dumps({"tool_name": "worker_response", "artifact_kind": "worker_response"})}]},
        )
        assert missing_flags_ext is True
        assert missing_sources == ["artifact:worker_response"]

        # Cross-person read is denied.
        active_person["id"] = BOB
        denied = inspect_tool_result_artifact(clean_offloaded.artifact_manifest_path, action="head", max_lines=5)
        assert denied["status"] == "error"
        assert "artifact_owner_required" in denied["content"][0]["text"]
    finally:
        set_agent_ref(None)


def test_handle_subtask_response_offloads_preserves_forward_subtask_after_purge_and_bounds_inspect_ledger(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End-to-end wiring: handle_subtask_response offloads, forward_subtask survives purge, inspect_work_ledger stays bounded."""
    settings = _storage_settings(tmp_path, "e2e_a1.db")
    art_repo = create_artifact_repository(settings)
    conv_store = ConversationStore(
        db_path=str(tmp_path / "e2e_a1.db"),
        artifacts_dir=tmp_path / "conv_artifacts",
        storage_settings=settings,
    )
    tm = TaskManager(db_path=str(tmp_path / "e2e_a1.db"), storage_settings=settings)
    tm.set_owner_identity("lead_1", "TeamArchitect", TEAM, "TeamArchitect")
    state_store = RuntimeStateStore(db_path=str(tmp_path / "e2e_a1.db"), storage_settings=settings)
    ledger = WorkLedger(
        repository=state_store,
        owner_agent_id="lead_1",
        team_id=TEAM,
    )

    parent_id = "parent_e2e_1"
    subtask_id = "sub_e2e_1"
    parent_header = MessageHeader(
        message_id="msg_parent",
        from_agent_id="edge:web",
        response_routing_key="edge:web",
        timestamp="2026-01-01T00:00:00+00:00",
    )
    parent_meta = MessageMeta(
        conversation_id="conv_e2e_1",
        to_agent_name="TeamArchitect",
        to_named_agent_type="TeamArchitect",
    )
    tm.add_task(
        Task(task_id=parent_id, problem_statement="Investigate large codebase", task_type=MessageMetaType.REQUEST),
        parent_header,
        parent_meta,
        owner_person_id=ALICE,
    )
    sub_header = MessageHeader(
        message_id="msg_sub",
        from_agent_id="lead_1",
        response_routing_key="lead_1",
        timestamp="2026-01-01T00:00:01+00:00",
    )
    sub_meta = MessageMeta(
        conversation_id="conv_e2e_1",
        to_agent_name="ResearchComparisonAgent",
        to_named_agent_type="ResearchComparisonAgent",
    )
    tm.add_subtask(
        parent_id,
        Task(
            task_id=subtask_id,
            parent_task_id=parent_id,
            problem_statement="Analyze repository",
            task_type=MessageMetaType.REQUEST,
        ),
        sub_header,
        sub_meta,
    )
    tm.update_main_task_state(subtask_id, ProgressState.IN_PROGRESS, "2026-01-01T00:00:02+00:00")

    # Simulate an oversized worker answer (200K+ chars containing the marker string, proving untrusted text cannot bypass offloading).
    full_worker_answer = '"offloaded_worker_response": true\n' + _large_answer(
        "Decoded large worker file report", lines_count=2000
    )
    assert len(full_worker_answer) > 200_000
    conv_store.record_task_provenance_taint(parent_id, team_id=TEAM, tainted=False, taint_sources=())

    # Record the WorkLedger task and S1 label with verbatim result_answer as work_ledger_effects does.
    ledger.apply_changes(
        WorkLedgerChanges(
            task_upserts=(
                WorkLedgerTaskUpsert(
                    task_id=parent_id,
                    root_task_id=parent_id,
                    person_ref=ALICE,
                    state="open",
                    now="2026-01-01T00:00:00+00:00",
                ),
            ),
            label_allocations=(
                WorkLedgerLabelAllocation(
                    task_id=parent_id,
                    label_kind=LABEL_KIND_SUBTASK,
                    record_id=subtask_id,
                    idempotency_key=f"sub:{subtask_id}",
                    state="resolved",
                    summary="Analyze repository",
                    metadata={
                        "outcome_state": "completed",
                        "result_answer": {"form": "text", "text": full_worker_answer},
                    },
                    now="2026-01-01T00:00:03+00:00",
                ),
            ),
        ),
        durable=True,
    )

    resumed_parents: list[str] = []

    class _FakeLead:
        id = "lead_1"
        name = "TeamArchitect"
        team_id = TEAM
        is_team_lead = True
        named_agent_type = "TeamArchitect"
        max_tool_result_tokens_per_call = 20000
        instance_root = str(tmp_path)
        task_manager = tm
        logger = logging.getLogger("test_fake_lead")
        stores = SimpleNamespace(artifact_repository=art_repo, conversation_store=conv_store)
        strands_runtime = SimpleNamespace(strands_model=None)
        protocol1 = SimpleNamespace(work_bridge=SimpleNamespace(_work_ledger=lambda: ledger))

        def get_runtime_coordinator(self):
            return SimpleNamespace(replay_event_id=None, defer_envelope_if_blocked=lambda **_kw: False)

        async def resume_parent_task_if_ready(self, pid: str) -> None:
            resumed_parents.append(pid)

    lead = _FakeLead()
    monkeypatch.setattr(
        "custom_agents.delegated_work_runtime.task_response_matches_holder",
        lambda *_a, **_kw: True,
    )

    class _NoopSentFiles:
        async def keep_escalation_result_files(self, *_a, **_kw) -> None:
            return None

    monkeypatch.setattr("custom_agents.task_message_runtime.SENT_FILES_PORT", SimpleNamespace(require=lambda: _NoopSentFiles()))
    monkeypatch.setattr("runtime_settings.runtime_paths.agent_layout", lambda _a: SimpleNamespace(tool_results_dir=tmp_path / "state" / "tool_results"))

    response_task = Task(
        task_id=subtask_id,
        parent_task_id=parent_id,
        problem_statement="Analyze repository",
        task_type=MessageMetaType.RESPONSE,
        task_state=[(ProgressState.COMPLETED, "2026-01-01T00:00:05+00:00")],
        answer=TaskAnswer(answer=full_worker_answer),
    )
    resp_header = MessageHeader(
        message_id="msg_resp_1",
        from_agent_id="worker_1",
        response_routing_key="worker_1",
        timestamp="2026-01-01T00:00:05+00:00",
    )
    resp_meta = MessageMeta(
        conversation_id="conv_e2e_1",
        from_agent_name="ResearchComparisonAgent",
        from_named_agent_type="ResearchComparisonAgent",
    )

    asyncio.run(_handle_task_response(lead, response_task, resp_header, resp_meta, from_runtime_mailbox=True))
    assert resumed_parents == [parent_id]

    # 1. TaskManager subtask answer & summarize_task_history_markdown stay compact with artifact handle.
    sub_info = tm.get_task_info(subtask_id)
    assert sub_info is not None
    assert isinstance(sub_info.task.answer, str)
    assert is_offloaded_worker_response_text(sub_info.task.answer)
    offload_payload = json.loads(sub_info.task.answer)
    manifest_path = Path(offload_payload["artifact_manifest_path"])
    assert manifest_path.is_file()
    hist_md = tm.summarize_task_history_markdown(parent_id)
    assert str(manifest_path) in hist_md
    assert len(hist_md) < 8_000

    # 2. inspect_work_ledger(label='S1') stays bounded and includes the artifact handle.
    monkeypatch.setattr("custom_agents.access_runtime.verified_meta_person_id", lambda *_a, **_kw: ALICE)
    monkeypatch.setattr("custom_agents.access_runtime.verified_person_id", lambda *_a, **_kw: ALICE)
    set_agent_ref(lead)
    try:
        with task_work(parent_id):
            ledger_view = json.loads(inspect_work_ledger(label="S1", include_closed=True))
    finally:
        set_agent_ref(None)
    result_view = ledger_view["item"]["metadata"]["result_answer"]
    assert result_view["text_truncated"] is True
    assert len(result_view["text"]) < 1_500
    assert result_view["artifact_manifest_path"] == str(manifest_path)

    # 3. Purge the offloaded artifact from disk and confirm forward_subtask STILL forwards verbatim!
    for child in manifest_path.parent.iterdir():
        child.unlink()
    manifest_path.parent.rmdir()
    assert not manifest_path.exists()

    forwarded_answer, resolved_state = resolve_forwarded_subtask_answer(
        lead,
        subtask_label="S1",
        current_task_id=parent_id,
    )
    assert resolved_state == "completed"
    assert forwarded_answer.answer == full_worker_answer
    assert forwarded_answer.forwarded_from_task_id == subtask_id
