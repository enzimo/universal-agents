"""Tests for automatic offloading of oversized delegated worker responses."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from custom_agents.artifact_references import release_task_artifacts
from custom_agents.conversation_store import ConversationStore
from custom_agents.worker_response_offloader import (
    WORKER_RESPONSE_ARTIFACT_KIND,
    deterministic_worker_response_dir,
    format_bounded_work_ledger_answer,
    is_offloaded_worker_response_text,
    offload_worker_response,
    resolve_subtask_provenance,
    should_offload_worker_response,
)
from custom_messages.enums import ObjectiveHorizon, ObjectiveStatus
from custom_messages.records.objectives import ObjectiveRecord
from storage.artifact_repository import (
    REF_KIND_OBJECTIVE,
    REF_KIND_TASK,
    RETENTION_TASK,
    STATE_HELD,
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


def _large_answer(prefix: str = "Worker analysis") -> str:
    lines = [f"{prefix} line {idx}: detailed verification evidence and metrics for module_{idx}." for idx in range(1, 220)]
    return "\n".join(lines)


def test_small_worker_response_stays_inline_and_oversized_offloads_deterministically(tmp_path: Path) -> None:
    settings = _storage_settings(tmp_path)
    art_repo = create_artifact_repository(settings)
    conv_store = ConversationStore(
        db_path=str(tmp_path / "offload.db"),
        artifacts_dir=tmp_path / "conv_artifacts",
        storage_settings=settings,
    )
    conv_store.record_task_provenance_taint(
        "sub_clean",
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

    raw_answer = _large_answer("Clean worker report")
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
    assert manifest["artifact_kind"] == WORKER_RESPONSE_ARTIFACT_KIND
    assert manifest["task_id"] == "parent_1"
    assert manifest["subtask_id"] == "sub_clean"
    assert manifest["external_content_tainted"] is False
    assert manifest["provenance_recorded_clean"] is True
    assert manifest["taint_sources"] == []

    # Redelivery before terminal state reuses the exact same folder and artifact_id idempotently.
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

    # Already-offloaded replacement text is never double-offloaded.
    assert should_offload_worker_response(first.replacement_answer_text, max_inline_tokens=10) is False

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


def test_worker_response_provenance_records_taint_and_fails_closed_when_unavailable(tmp_path: Path) -> None:
    settings = _storage_settings(tmp_path, "prov.db")
    art_repo = create_artifact_repository(settings)
    conv_store = ConversationStore(
        db_path=str(tmp_path / "prov.db"),
        artifacts_dir=tmp_path / "conv_artifacts",
        storage_settings=settings,
    )
    conv_store.record_task_provenance_taint(
        "sub_tainted",
        team_id=TEAM,
        tainted=True,
        taint_sources=("exa_search",),
    )

    tainted = offload_worker_response(
        _large_answer("Web-sourced report"),
        artifact_root=tmp_path / "state" / "tool_results",
        parent_task_id="parent_t",
        subtask_id="sub_tainted",
        team_id=TEAM,
        agent_id="lead_1",
        owner_person_id=ALICE,
        artifact_repository=art_repo,
        conversation_store=conv_store,
        max_inline_tokens=200,
    )
    assert tainted is not None
    assert tainted.provenance.external_content_tainted is True
    assert tainted.provenance.provenance_recorded_clean is False
    assert tainted.provenance.taint_sources == ("exa_search",)
    manifest = json.loads(Path(tainted.artifact_manifest_path).read_text(encoding="utf-8"))
    assert manifest["external_content_tainted"] is True
    assert manifest["taint_sources"] == ["exa_search"]

    # Missing provenance record or broken store fails closed to tainted.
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


def test_worker_response_artifact_handoff_to_objective_release_and_departure_hold(tmp_path: Path) -> None:
    settings = _storage_settings(tmp_path, "lifecycle.db")
    art_repo = create_artifact_repository(settings)
    obj_repo = create_objective_repository(settings)
    conv_store = ConversationStore(
        db_path=str(tmp_path / "lifecycle.db"),
        artifacts_dir=tmp_path / "conv_artifacts",
        storage_settings=settings,
    )
    conv_store.record_task_provenance_taint("sub_obj", team_id=TEAM, tainted=False, taint_sources=())

    offloaded = offload_worker_response(
        _large_answer("Objective deliverable"),
        artifact_root=tmp_path / "state" / "tool_results",
        parent_task_id="parent_obj_task",
        subtask_id="sub_obj",
        team_id=TEAM,
        agent_id="lead_1",
        owner_person_id=ALICE,
        artifact_repository=art_repo,
        conversation_store=conv_store,
        max_inline_tokens=200,
    )
    assert offloaded is not None and offloaded.artifact_id is not None

    # Create a live Objective referencing the parent task and citing the artifact path.
    obj_repo.insert_objective(
        ObjectiveRecord(
            objective_id="obj_1",
            owner_agent_id="lead_1",
            team_id=TEAM,
            owner_canonical_user_id=ALICE,
            title="Deliver report",
            desired_outcome="Ship verified worker deliverable",
            why="Track worker response artifact handoff",
            horizon=ObjectiveHorizon.FINITE,
            status=ObjectiveStatus.ACTIVE,
            linked_task_ids=["parent_obj_task"],
            progress_summary=f"Saved at {offloaded.artifact_manifest_path}",
            created_at="2026-01-01T00:00:00+00:00",
            updated_at="2026-01-01T00:00:00+00:00",
        )
    )

    # Task archival hands off the artifact reference to the live Objective and releases the task ref.
    release_task_artifacts(art_repo, "parent_obj_task", team_id=TEAM)
    refs = [(r.ref_kind, r.ref_id) for r in art_repo.list_references(offloaded.artifact_id, system_override=True)]
    assert (REF_KIND_TASK, "parent_obj_task") not in refs
    assert (REF_KIND_OBJECTIVE, "lead_1::obj_1") in refs

    # Departed person hold transitions the artifact to HELD cleanly.
    with art_repo._connect() as conn:  # type: ignore[attr-defined]
        held_count = hold_person_artifacts_in_tx(conn, SQLITE, team_id=TEAM, person_id=ALICE)
    assert held_count == 1
    held_row = art_repo.get_artifact(offloaded.artifact_id, system_override=True, include_held=True)
    assert held_row is not None and held_row.state == STATE_HELD


def test_format_bounded_work_ledger_answer_preserves_original_and_adds_handle() -> None:
    original = {"form": "text", "text": "A" * 5000}
    bounded = format_bounded_work_ledger_answer(
        original,
        offload_handle={"artifact_id": "art_1", "artifact_manifest_path": "/tmp/state/tool_results/m/manifest.json"},
        max_chars=400,
    )
    assert len(original["text"]) == 5000
    assert bounded["text_truncated"] is True
    assert bounded["original_chars"] == 5000
    assert len(bounded["text"]) < 500
    assert bounded["artifact_id"] == "art_1"
    assert bounded["artifact_manifest_path"] == "/tmp/state/tool_results/m/manifest.json"
