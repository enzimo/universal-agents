"""Unit, lifecycle, owner-isolation, crash-retry, and concurrency tests for ArtifactRepository."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import pytest

from storage import artifact_repository as art_mod
from storage import conversation_repository as conv_mod
from storage.artifact_repository import (
    REF_KIND_CONTEXT_EPOCH,
    REF_KIND_MEMORY,
    REF_KIND_OBJECTIVE,
    REF_KIND_PLAN,
    REF_KIND_TASK,
    RETENTION_DURABLE,
    RETENTION_OBJECTIVE,
    RETENTION_SESSION,
    RETENTION_TASK,
    RETENTION_TRANSIENT,
    STATE_ACTIVE,
    STATE_HELD,
    STATE_SOFT_DELETED,
    ArtifactAccessDeniedError,
    ArtifactConflictError,
    ArtifactReferencedError,
    ArtifactStateError,
    bind_artifact_references_by_paths_in_tx,
    compute_file_sha256_and_size,
    create_artifact_repository,
    hold_person_artifacts_in_tx,
    purge_held_person_artifacts_in_tx,
    purge_person_artifacts_for_history_cleanup_in_tx,
    rebind_artifact_references_target_in_tx,
    register_artifact_in_tx,
    restore_held_person_artifacts_in_tx,
    sync_artifact_references_for_target_in_tx,
)
from storage.config import resolve_storage_settings
from storage.read_only import read_only_repositories
from storage.sql_dialect import SQLITE
from tests.knowledge_support import BACKENDS, knowledge_storage

TEAM = "team_art"
ALICE = "usr_alice"
BOB = "usr_bob"


@pytest.mark.parametrize("backend", BACKENDS)
def test_register_reference_counts_and_all_five_ref_kinds(backend: str, tmp_path: Path) -> None:
    """Artifacts track digest/size/metadata and deduplicated references across all five reference kinds."""
    with knowledge_storage(backend, tmp_path) as settings:
        repo = create_artifact_repository(settings)
        art_file = tmp_path / "out.txt"
        art_file.write_text("hello artifact world", encoding="utf-8")
        digest, size = compute_file_sha256_and_size(art_file)

        art = repo.register_artifact(
            team_id=TEAM,
            storage_path=str(art_file),
            owner_canonical_user_id=ALICE,
            owner_agent_id="lead_1",
            source_task_id="task_1",
            source_conversation_id="conv_1",
            source_tool_name="shell",
            source_tool_use_id="use_1",
            artifact_kind="tool_result",
            sha256=digest,
            media_type="text/plain",
            size_bytes=size,
            retention_class=RETENTION_TASK,
            metadata={"note": "initial"},
            initial_refs=[(REF_KIND_TASK, "task_1")],
        )
        assert art.state == STATE_ACTIVE
        assert art.sha256 == digest
        assert art.size_bytes == size
        assert art.reference_count == 1
        assert art.metadata == {"note": "initial"}

        # Add all five reference kinds (including duplicate task_1 which must deduplicate).
        for kind, rid in (
            (REF_KIND_TASK, "task_1"),
            (REF_KIND_CONTEXT_EPOCH, "epoch_1"),
            (REF_KIND_OBJECTIVE, "obj_1"),
            (REF_KIND_PLAN, "plan_1"),
            (REF_KIND_MEMORY, "usermem:1"),
        ):
            assert (
                repo.add_reference(
                    art.artifact_id,
                    ref_kind=kind,
                    ref_id=rid,
                    team_id=TEAM,
                    verified_person_id=ALICE,
                )
                is True
            )

        loaded = repo.get_artifact(art.artifact_id, team_id=TEAM, verified_person_id=ALICE)
        assert loaded is not None
        assert loaded.reference_count == 5
        refs = repo.list_references(art.artifact_id, team_id=TEAM, verified_person_id=ALICE)
        assert all(r.team_id == TEAM for r in refs)
        assert {(r.ref_kind, r.ref_id) for r in refs} == {
            (REF_KIND_TASK, "task_1"),
            (REF_KIND_CONTEXT_EPOCH, "epoch_1"),
            (REF_KIND_OBJECTIVE, "obj_1"),
            (REF_KIND_PLAN, "plan_1"),
            (REF_KIND_MEMORY, "usermem:1"),
        }

        assert (
            repo.release_reference(
                art.artifact_id,
                ref_kind=REF_KIND_TASK,
                ref_id="task_1",
                team_id=TEAM,
                verified_person_id=ALICE,
            )
            == 1
        )
        assert repo.release_all_references_for_target(ref_kind=REF_KIND_CONTEXT_EPOCH, ref_id="epoch_1") == 1
        loaded2 = repo.get_artifact(art.artifact_id, team_id=TEAM, verified_person_id=ALICE)
        assert loaded2 is not None and loaded2.reference_count == 3


@pytest.mark.parametrize("backend", BACKENDS)
def test_strict_verified_person_owner_isolation_and_fail_closed_team_auth(
    backend: str, tmp_path: Path
) -> None:
    """Personal artifacts and reference methods fail closed when team_id is omitted or mismatched."""
    with knowledge_storage(backend, tmp_path) as settings:
        repo = create_artifact_repository(settings)
        alice_art = repo.register_artifact(
            team_id=TEAM,
            storage_path=str(tmp_path / "alice.txt"),
            owner_canonical_user_id=ALICE,
            initial_refs=[(REF_KIND_TASK, "t_alice")],
        )
        team_art = repo.register_artifact(
            team_id=TEAM,
            storage_path=str(tmp_path / "team.txt"),
            owner_canonical_user_id="",
            initial_refs=[(REF_KIND_TASK, "t_team")],
        )

        # Alice sees both; Bob sees only team_art; missing person sees only team_art (fail-closed on Alice's).
        assert repo.get_artifact(alice_art.artifact_id, team_id=TEAM, verified_person_id=ALICE) is not None
        assert repo.get_artifact(alice_art.artifact_id, team_id=TEAM, verified_person_id=BOB) is None
        assert repo.get_artifact(alice_art.artifact_id, team_id=TEAM, verified_person_id=None) is None
        assert repo.get_artifact_by_path(alice_art.storage_path, team_id=TEAM, verified_person_id=BOB) is None
        assert repo.get_artifact(team_art.artifact_id, team_id="other_team", verified_person_id=ALICE) is None

        # Omitting or emptying team_id without system_override MUST fail closed on every method.
        for bad_team in (None, "", "   ", "other_team"):
            assert repo.get_artifact(team_art.artifact_id, team_id=bad_team, verified_person_id=ALICE) is None
            assert repo.get_artifact_by_path(team_art.storage_path, team_id=bad_team, verified_person_id=ALICE) is None
            assert repo.list_references(team_art.artifact_id, team_id=bad_team, verified_person_id=ALICE) == []
            assert (
                repo.add_reference_by_path(
                    team_art.storage_path,
                    ref_kind=REF_KIND_PLAN,
                    ref_id="p_unauth",
                    team_id=bad_team,
                    verified_person_id=ALICE,
                )
                is False
            )
            with pytest.raises(ArtifactAccessDeniedError):
                repo.soft_delete_artifact(team_art.artifact_id, team_id=bad_team, verified_person_id=ALICE)
            with pytest.raises(ArtifactAccessDeniedError):
                repo.add_reference(
                    team_art.artifact_id,
                    ref_kind=REF_KIND_PLAN,
                    ref_id="p_unauth",
                    team_id=bad_team,
                    verified_person_id=ALICE,
                )
            with pytest.raises(ArtifactAccessDeniedError):
                repo.release_reference(
                    team_art.artifact_id,
                    ref_kind=REF_KIND_TASK,
                    ref_id="t_team",
                    team_id=bad_team,
                    verified_person_id=ALICE,
                )

        # Bob cannot list, add, or release references on Alice's personal artifact.
        assert repo.list_references(alice_art.artifact_id, team_id=TEAM, verified_person_id=BOB) == []
        assert (
            repo.add_reference_by_path(
                alice_art.storage_path,
                ref_kind=REF_KIND_PLAN,
                ref_id="p_bob",
                team_id=TEAM,
                verified_person_id=BOB,
            )
            is False
        )
        with pytest.raises(ArtifactAccessDeniedError):
            repo.add_reference(
                alice_art.artifact_id,
                ref_kind=REF_KIND_PLAN,
                ref_id="p_bob",
                team_id=TEAM,
                verified_person_id=BOB,
            )
        with pytest.raises(ArtifactAccessDeniedError):
            repo.release_reference(
                alice_art.artifact_id,
                ref_kind=REF_KIND_TASK,
                ref_id="t_alice",
                team_id=TEAM,
                verified_person_id=BOB,
            )

        bob_list = repo.list_artifacts(team_id=TEAM, verified_person_id=BOB)
        assert [a.artifact_id for a in bob_list] == [team_art.artifact_id]
        alice_personal_only = repo.list_artifacts(team_id=TEAM, verified_person_id=ALICE, include_team_shared=False)
        assert [a.artifact_id for a in alice_personal_only] == [alice_art.artifact_id]

        # Mutations by Bob or unverified caller raise ArtifactAccessDeniedError.
        for caller in (BOB, None, ""):
            with pytest.raises(ArtifactAccessDeniedError):
                repo.soft_delete_artifact(alice_art.artifact_id, team_id=TEAM, verified_person_id=caller)
            with pytest.raises(ArtifactAccessDeniedError):
                repo.set_retention_class(
                    alice_art.artifact_id, RETENTION_DURABLE, team_id=TEAM, verified_person_id=caller
                )


@pytest.mark.parametrize("backend", BACKENDS)
def test_recoverable_delete_restore_and_reregistration_semantics(backend: str, tmp_path: Path) -> None:
    """Referenced artifacts resist delete; unreferenced soft-delete is recoverable; re-registration handles every state explicitly."""
    with knowledge_storage(backend, tmp_path) as settings:
        repo = create_artifact_repository(settings)
        dialect = repo._dialect  # type: ignore[attr-defined]
        p = tmp_path / "doc.json"
        p.write_text("v1", encoding="utf-8")

        art = repo.register_artifact(
            team_id=TEAM,
            storage_path=str(p),
            owner_canonical_user_id=ALICE,
            sha256="hash_v1",
            size_bytes=2,
            initial_refs=[(REF_KIND_TASK, "t1")],
        )
        # Referenced artifact cannot be deleted without releasing references.
        with pytest.raises(ArtifactReferencedError):
            repo.soft_delete_artifact(art.artifact_id, team_id=TEAM, verified_person_id=ALICE)

        # Idempotent active re-registration keeps same artifact_id and updates digest.
        art_v2 = repo.register_artifact(
            team_id=TEAM,
            storage_path=str(p),
            owner_canonical_user_id=ALICE,
            sha256="hash_v2",
            size_bytes=4,
        )
        assert art_v2.artifact_id == art.artifact_id
        assert art_v2.sha256 == "hash_v2"

        # Release reference -> soft delete -> path stays protected -> restore works.
        repo.release_reference(
            art.artifact_id, ref_kind=REF_KIND_TASK, ref_id="t1", team_id=TEAM, verified_person_id=ALICE
        )
        deleted = repo.soft_delete_artifact(
            art.artifact_id, team_id=TEAM, verified_person_id=ALICE, now_utc="2026-01-01T00:00:00+00:00"
        )
        assert deleted.state == STATE_SOFT_DELETED
        assert repo.is_storage_path_protected(str(p)) is True
        assert (
            repo.add_reference(
                art.artifact_id, ref_kind=REF_KIND_PLAN, ref_id="p1", team_id=TEAM, verified_person_id=ALICE
            )
            is False
        )

        restored = repo.restore_artifact(art.artifact_id, team_id=TEAM, verified_person_id=ALICE)
        assert restored.state == STATE_ACTIVE

        # Re-registering over soft_deleted reactivates with the new digest.
        repo.soft_delete_artifact(
            art.artifact_id, team_id=TEAM, verified_person_id=ALICE, now_utc="2026-01-01T00:00:00+00:00"
        )
        reactivated = repo.register_artifact(
            team_id=TEAM,
            storage_path=str(p),
            owner_canonical_user_id=ALICE,
            sha256="hash_v3",
            size_bytes=6,
        )
        assert reactivated.artifact_id == art.artifact_id
        assert reactivated.state == STATE_ACTIVE
        assert reactivated.sha256 == "hash_v3"

        # Re-registering over held raises ArtifactConflictError.
        with repo._write() as conn:  # type: ignore[attr-defined]
            hold_person_artifacts_in_tx(conn, dialect, team_id=TEAM, person_id=ALICE)
        with pytest.raises(ArtifactConflictError):
            repo.register_artifact(team_id=TEAM, storage_path=str(p), owner_canonical_user_id=ALICE)
        with repo._write() as conn:  # type: ignore[attr-defined]
            restore_held_person_artifacts_in_tx(conn, dialect, team_id=TEAM, person_id=ALICE)

        # Soft-delete + purge -> restore fails with ArtifactStateError; re-register creates a fresh artifact_id.
        repo.soft_delete_artifact(
            art.artifact_id, team_id=TEAM, verified_person_id=ALICE, now_utc="2026-01-01T00:00:00+00:00"
        )
        sweep = repo.sweep_expired_artifacts(
            cutoffs_by_class={},
            soft_delete_grace_cutoff_utc="2026-01-10T00:00:00+00:00",
            now_utc="2026-01-20T00:00:00+00:00",
        )
        assert sweep.purged_ids == (art.artifact_id,)
        with pytest.raises(ArtifactStateError):
            repo.restore_artifact(art.artifact_id, team_id=TEAM, verified_person_id=ALICE)

        fresh = repo.register_artifact(
            team_id=TEAM,
            storage_path=str(p),
            owner_canonical_user_id=ALICE,
            sha256="hash_v4",
        )
        assert fresh.artifact_id != art.artifact_id
        assert fresh.state == STATE_ACTIVE
        assert fresh.sha256 == "hash_v4"


@pytest.mark.parametrize("backend", BACKENDS)
def test_register_artifact_in_tx_reactivates_soft_deleted_row_and_logs_audit(
    backend: str, tmp_path: Path
) -> None:
    """register_artifact_in_tx shares reactivation logic: clears soft_deleted_at_utc, updates metadata, and logs audit."""
    with knowledge_storage(backend, tmp_path) as settings:
        repo = create_artifact_repository(settings)
        dialect = repo._dialect  # type: ignore[attr-defined]
        p = tmp_path / "in_tx_reuse.txt"
        p.write_text("initial", encoding="utf-8")

        art = repo.register_artifact(
            team_id=TEAM,
            storage_path=str(p),
            owner_canonical_user_id=ALICE,
            sha256="sha_v1",
            size_bytes=7,
            metadata={"rev": 1},
        )
        repo.soft_delete_artifact(
            art.artifact_id,
            team_id=TEAM,
            verified_person_id=ALICE,
            now_utc="2026-01-01T00:00:00+00:00",
        )
        with repo._write() as conn:  # type: ignore[attr-defined]
            reactivated_id = register_artifact_in_tx(
                conn,
                dialect,
                team_id=TEAM,
                storage_path=str(p),
                owner_canonical_user_id=ALICE,
                artifact_kind="conversation_artifact",
                sha256="sha_v2",
                size_bytes=42,
                retention_class=RETENTION_OBJECTIVE,
                metadata={"rev": 2},
                initial_refs=[(REF_KIND_TASK, "t_reused")],
            )
        assert reactivated_id == art.artifact_id
        loaded = repo.get_artifact(art.artifact_id, team_id=TEAM, verified_person_id=ALICE)
        assert loaded is not None
        assert loaded.state == STATE_ACTIVE
        assert loaded.soft_deleted_at_utc is None
        assert loaded.sha256 == "sha_v2"
        assert loaded.size_bytes == 42
        assert loaded.retention_class == RETENTION_OBJECTIVE
        assert loaded.metadata == {"rev": 2}
        assert loaded.reference_count == 1
        events = [ev.event_type for ev in repo.list_audit_events(artifact_id=art.artifact_id, team_id=TEAM)]
        assert "reactivated" in events


@pytest.mark.parametrize("backend", BACKENDS)
def test_sweep_protects_referenced_durable_held_retries_unremoved_and_avoids_skip_audit_bloat(
    backend: str, tmp_path: Path
) -> None:
    """Sweep protects durable/referenced/held artifacts, avoids per-skip audit bloat, retries failed unlinks, and prunes old audit rows."""
    with knowledge_storage(backend, tmp_path) as settings:
        repo = create_artifact_repository(settings)
        dialect = repo._dialect  # type: ignore[attr-defined]
        old_ts = "2025-01-01T00:00:00+00:00"
        f_exp = tmp_path / "exp.txt"
        f_exp.write_text("expired", encoding="utf-8")

        art_exp = repo.register_artifact(
            team_id=TEAM,
            storage_path=str(f_exp),
            owner_canonical_user_id=ALICE,
            retention_class=RETENTION_TRANSIENT,
            created_at_utc=old_ts,
        )
        art_ref = repo.register_artifact(
            team_id=TEAM,
            storage_path=str(tmp_path / "ref.txt"),
            owner_canonical_user_id=ALICE,
            retention_class=RETENTION_TASK,
            initial_refs=[(REF_KIND_OBJECTIVE, "obj_live")],
            created_at_utc=old_ts,
        )
        art_dur = repo.register_artifact(
            team_id=TEAM,
            storage_path=str(tmp_path / "dur.txt"),
            owner_canonical_user_id=ALICE,
            retention_class=RETENTION_DURABLE,
            created_at_utc=old_ts,
        )
        art_held = repo.register_artifact(
            team_id=TEAM,
            storage_path=str(tmp_path / "held.txt"),
            owner_canonical_user_id=BOB,
            retention_class=RETENTION_SESSION,
            created_at_utc=old_ts,
        )
        with repo._write() as conn:  # type: ignore[attr-defined]
            hold_person_artifacts_in_tx(conn, dialect, team_id=TEAM, person_id=BOB, held_at=old_ts)

        cutoffs = {
            RETENTION_TRANSIENT: "2026-01-01T00:00:00+00:00",
            RETENTION_SESSION: "2026-01-01T00:00:00+00:00",
            RETENTION_TASK: "2026-01-01T00:00:00+00:00",
            RETENTION_OBJECTIVE: "2026-01-01T00:00:00+00:00",
        }

        # Dry run mutates nothing and writes zero audit rows.
        audit_before_dry = len(repo.list_audit_events(team_id=TEAM, limit=500))
        dry = repo.sweep_expired_artifacts(
            cutoffs_by_class=cutoffs,
            soft_delete_grace_cutoff_utc="2026-01-01T00:00:00+00:00",
            dry_run=True,
            now_utc="2026-02-01T00:00:00+00:00",
        )
        assert dry.soft_deleted_ids == (art_exp.artifact_id,)
        assert dry.skipped_durable_count == 1
        assert dry.skipped_referenced_count == 1
        assert dry.pending_file_removals == ()
        assert len(repo.list_audit_events(team_id=TEAM, limit=500)) == audit_before_dry
        assert repo.get_artifact(art_exp.artifact_id, system_override=True) is not None

        # Real sweep 1: soft-deletes art_exp only; durable, referenced, and held are untouched.
        s1 = repo.sweep_expired_artifacts(
            cutoffs_by_class=cutoffs,
            soft_delete_grace_cutoff_utc="2026-01-15T00:00:00+00:00",
            now_utc="2026-02-01T00:00:00+00:00",
        )
        assert s1.soft_deleted_ids == (art_exp.artifact_id,)
        assert s1.purged_ids == ()
        assert s1.skipped_durable_count == 1
        assert s1.skipped_referenced_count == 1
        assert s1.audit_rows_pruned == 5

        # Re-running sweep writes ZERO audit rows for skipped durable/referenced artifacts.
        audit_after_s1 = len(repo.list_audit_events(team_id=TEAM, limit=500))
        s_repeat = repo.sweep_expired_artifacts(
            cutoffs_by_class=cutoffs,
            soft_delete_grace_cutoff_utc="2026-01-15T00:00:00+00:00",
            now_utc="2026-02-02T00:00:00+00:00",
        )
        assert s_repeat.soft_deleted_ids == ()
        assert len(repo.list_audit_events(team_id=TEAM, limit=500)) == audit_after_s1

        # Sweep 2 past grace cutoff purges art_exp and returns it in pending_file_removals.
        s2 = repo.sweep_expired_artifacts(
            cutoffs_by_class=cutoffs,
            soft_delete_grace_cutoff_utc="2026-02-05T00:00:00+00:00",
            now_utc="2026-02-10T00:00:00+00:00",
        )
        assert s2.purged_ids == (art_exp.artifact_id,)
        assert s2.pending_file_removals == ((art_exp.artifact_id, str(f_exp)),)
        team_events = repo.list_audit_events(artifact_id=art_exp.artifact_id, team_id=TEAM, limit=50)
        assert all(ev.team_id == TEAM for ev in team_events)
        assert {"soft_deleted", "purged"} <= {ev.event_type for ev in team_events}

        # Simulate unlink failure / crash: next sweep still surfaces art_exp in pending_file_removals.
        s3_retry = repo.sweep_expired_artifacts(
            cutoffs_by_class=cutoffs,
            soft_delete_grace_cutoff_utc="2026-02-05T00:00:00+00:00",
            now_utc="2026-02-11T00:00:00+00:00",
        )
        assert s3_retry.pending_file_removals == ((art_exp.artifact_id, str(f_exp)),)

        # Confirm unlink -> mark_artifact_files_removed -> no longer returned on next sweep.
        f_exp.unlink()
        assert repo.mark_artifact_files_removed([art_exp.artifact_id], removed_at_utc="2026-02-11T00:05:00+00:00") == 1
        purged_row = repo.get_artifact(art_exp.artifact_id, include_purged=True, system_override=True)
        assert purged_row is not None and purged_row.file_removed_at_utc == "2026-02-11T00:05:00+00:00"
        s4 = repo.sweep_expired_artifacts(
            cutoffs_by_class=cutoffs,
            soft_delete_grace_cutoff_utc="2026-02-05T00:00:00+00:00",
            now_utc="2026-02-12T00:00:00+00:00",
            audit_cutoff_utc="2025-06-01T00:00:00+00:00",
        )
        assert s4.pending_file_removals == ()
        assert s4.audit_rows_pruned == 0
        assert repo.get_artifact(art_ref.artifact_id, system_override=True) is not None
        assert repo.get_artifact(art_dur.artifact_id, system_override=True) is not None
        held_check = repo.get_artifact(art_held.artifact_id, include_held=True, system_override=True)
        assert held_check is not None and held_check.state == STATE_HELD


@pytest.mark.parametrize("backend", BACKENDS)
def test_departure_hold_restore_and_expiry_purge_in_tx(backend: str, tmp_path: Path) -> None:
    """Hold preserves files/refs/pre_hold_state; restore brings them back; expiry purge tombstones, deletes refs, and clears PII audit rows."""
    with knowledge_storage(backend, tmp_path) as settings:
        repo = create_artifact_repository(settings)
        dialect = repo._dialect  # type: ignore[attr-defined]
        f_active = tmp_path / "alice_active.txt"
        f_soft = tmp_path / "alice_soft.txt"
        f_active.write_text("active data", encoding="utf-8")
        f_soft.write_text("soft data", encoding="utf-8")

        a_active = repo.register_artifact(
            team_id=TEAM,
            storage_path=str(f_active),
            owner_canonical_user_id=ALICE,
            initial_refs=[(REF_KIND_CONTEXT_EPOCH, "ep_1")],
        )
        a_soft = repo.register_artifact(
            team_id=TEAM,
            storage_path=str(f_soft),
            owner_canonical_user_id=ALICE,
        )
        repo.soft_delete_artifact(a_soft.artifact_id, team_id=TEAM, verified_person_id=ALICE)

        with repo._write() as conn:  # type: ignore[attr-defined]
            held_count = hold_person_artifacts_in_tx(conn, dialect, team_id=TEAM, person_id=ALICE)
        assert held_count == 2
        assert f_active.exists() and f_soft.exists()
        assert repo.get_artifact(a_active.artifact_id, team_id=TEAM, verified_person_id=ALICE) is None
        assert repo.is_storage_path_protected(str(f_active)) is True
        assert repo.is_storage_path_protected(str(f_soft)) is True
        assert len(repo.list_references(a_active.artifact_id, system_override=True)) == 1

        with repo._write() as conn:  # type: ignore[attr-defined]
            restored_count = restore_held_person_artifacts_in_tx(conn, dialect, team_id=TEAM, person_id=ALICE)
        assert restored_count == 2
        r_active = repo.get_artifact(a_active.artifact_id, team_id=TEAM, verified_person_id=ALICE)
        r_soft = repo.get_artifact(
            a_soft.artifact_id, team_id=TEAM, verified_person_id=ALICE, include_soft_deleted=True
        )
        assert r_active is not None and r_active.state == STATE_ACTIVE and r_active.reference_count == 1
        assert r_soft is not None and r_soft.state == STATE_SOFT_DELETED

        with repo._write() as conn:  # type: ignore[attr-defined]
            hold_person_artifacts_in_tx(conn, dialect, team_id=TEAM, person_id=ALICE)
        with repo._write() as conn:  # type: ignore[attr-defined]
            pending = purge_held_person_artifacts_in_tx(conn, dialect, team_id=TEAM, person_id=ALICE)
        assert {p for _, p in pending} == {str(f_active), str(f_soft)}
        assert repo.list_references(a_active.artifact_id, system_override=True) == []
        assert [e for e in repo.list_audit_events(team_id=TEAM) if e.actor_person_id == ALICE] == []


@pytest.mark.parametrize("backend", BACKENDS)
def test_bind_by_paths_drops_inactive_artifacts(backend: str, tmp_path: Path) -> None:
    """In-tx path binding binds only active in-scope artifacts and reports missing/inactive paths."""
    with knowledge_storage(backend, tmp_path) as settings:
        repo = create_artifact_repository(settings)
        dialect = repo._dialect  # type: ignore[attr-defined]
        p_active = str(tmp_path / "active.txt")
        p_dead = str(tmp_path / "dead.txt")
        p_missing = str(tmp_path / "missing.txt")

        a_active = repo.register_artifact(team_id=TEAM, storage_path=p_active, owner_canonical_user_id=ALICE)
        a_dead = repo.register_artifact(team_id=TEAM, storage_path=p_dead, owner_canonical_user_id=ALICE)
        repo.soft_delete_artifact(a_dead.artifact_id, team_id=TEAM, verified_person_id=ALICE)

        with repo._write() as conn:  # type: ignore[attr-defined]
            bound, missing = bind_artifact_references_by_paths_in_tx(
                conn,
                dialect,
                storage_paths=[p_active, p_dead, p_missing],
                ref_kind=REF_KIND_CONTEXT_EPOCH,
                ref_id="epoch_99",
                team_id=TEAM,
                owner_canonical_user_id=ALICE,
            )
        assert bound == [p_active]
        assert set(missing) == {p_dead, p_missing}
        assert [
            (r.ref_kind, r.ref_id)
            for r in repo.list_references(a_active.artifact_id, team_id=TEAM, verified_person_id=ALICE)
        ] == [(REF_KIND_CONTEXT_EPOCH, "epoch_99")]


@pytest.mark.parametrize("backend", BACKENDS)
def test_concurrent_add_reference_vs_sweep_never_creates_dangling_reference(
    backend: str, tmp_path: Path
) -> None:
    """Racing add_reference against sweep_expired_artifacts is strictly linearizable with zero dangling references."""
    with knowledge_storage(backend, tmp_path) as settings:
        repo = create_artifact_repository(settings)
        old_ts = "2025-01-01T00:00:00+00:00"
        cutoffs = {RETENTION_TRANSIENT: "2026-01-01T00:00:00+00:00"}

        for iteration in range(25):
            art = repo.register_artifact(
                team_id=TEAM,
                storage_path=str(tmp_path / f"race_{iteration}.txt"),
                owner_canonical_user_id=ALICE,
                retention_class=RETENTION_TRANSIENT,
                created_at_utc=old_ts,
            )
            barrier = Barrier(2)

            def _bind() -> bool:
                barrier.wait()
                return repo.add_reference(
                    art.artifact_id,
                    ref_kind=REF_KIND_OBJECTIVE,
                    ref_id=f"obj_{iteration}",
                    team_id=TEAM,
                    verified_person_id=ALICE,
                )

            def _sweep():
                barrier.wait()
                return repo.sweep_expired_artifacts(
                    cutoffs_by_class=cutoffs,
                    soft_delete_grace_cutoff_utc="2026-01-01T00:00:00+00:00",
                    now_utc="2026-02-01T00:00:00+00:00",
                )

            with ThreadPoolExecutor(max_workers=2) as pool:
                f_bind = pool.submit(_bind)
                f_sweep = pool.submit(_sweep)
                bound_ok = f_bind.result()
                f_sweep.result()

            final = repo.get_artifact(
                art.artifact_id,
                include_soft_deleted=True,
                include_purged=True,
                system_override=True,
            )
            assert final is not None
            if bound_ok:
                assert final.state == STATE_ACTIVE
                assert final.reference_count == 1
            else:
                assert final.state == STATE_SOFT_DELETED
                assert final.reference_count == 0


@pytest.mark.parametrize("backend", BACKENDS)
def test_reregistering_unremoved_purged_path_supersedes_pending_unlink(backend: str, tmp_path: Path) -> None:
    """Re-registering a path whose prior purged row had file_removed_at_utc=NULL prevents sweeps from unlinking the new live file."""
    with knowledge_storage(backend, tmp_path) as settings:
        repo = create_artifact_repository(settings)
        p = tmp_path / "reused.txt"
        p.write_text("v1", encoding="utf-8")

        old_art = repo.register_artifact(
            team_id=TEAM,
            storage_path=str(p),
            owner_canonical_user_id=ALICE,
            retention_class=RETENTION_TRANSIENT,
            created_at_utc="2025-01-01T00:00:00+00:00",
        )
        repo.soft_delete_artifact(
            old_art.artifact_id,
            team_id=TEAM,
            verified_person_id=ALICE,
            now_utc="2025-01-02T00:00:00+00:00",
        )
        s1 = repo.sweep_expired_artifacts(
            cutoffs_by_class={},
            soft_delete_grace_cutoff_utc="2025-01-10T00:00:00+00:00",
            now_utc="2025-01-20T00:00:00+00:00",
        )
        assert s1.pending_file_removals == ((old_art.artifact_id, str(p)),)

        p.write_text("v2 live", encoding="utf-8")
        new_art = repo.register_artifact(
            team_id=TEAM,
            storage_path=str(p),
            owner_canonical_user_id=ALICE,
            retention_class=RETENTION_TASK,
            created_at_utc="2026-02-01T00:00:00+00:00",
        )
        assert new_art.artifact_id != old_art.artifact_id

        s2 = repo.sweep_expired_artifacts(
            cutoffs_by_class={RETENTION_TRANSIENT: "2026-01-01T00:00:00+00:00"},
            soft_delete_grace_cutoff_utc="2026-01-01T00:00:00+00:00",
            now_utc="2026-02-02T00:00:00+00:00",
        )
        assert s2.pending_file_removals == ()
        assert repo.list_unremoved_purged_artifacts() == []
        old_row = repo.get_artifact(old_art.artifact_id, include_purged=True, system_override=True)
        assert old_row is not None and old_row.file_removed_at_utc is not None


@pytest.mark.parametrize("backend", BACKENDS)
def test_register_artifact_blocks_cross_owner_and_cross_team_path_takeover(backend: str, tmp_path: Path) -> None:
    """Re-registering an existing active or soft_deleted path under another owner or team raises ArtifactConflictError."""
    with knowledge_storage(backend, tmp_path) as settings:
        repo = create_artifact_repository(settings)
        p = tmp_path / "shared_collision.txt"
        p.write_text("alice secret", encoding="utf-8")

        alice_art = repo.register_artifact(
            team_id=TEAM,
            storage_path=str(p),
            owner_canonical_user_id=ALICE,
            sha256="alice_hash",
        )

        with pytest.raises(ArtifactConflictError):
            repo.register_artifact(team_id=TEAM, storage_path=str(p), owner_canonical_user_id=BOB)
        with pytest.raises(ArtifactConflictError):
            repo.register_artifact(team_id="other_team", storage_path=str(p), owner_canonical_user_id=ALICE)

        repo.soft_delete_artifact(alice_art.artifact_id, team_id=TEAM, verified_person_id=ALICE)
        with pytest.raises(ArtifactConflictError):
            repo.register_artifact(team_id=TEAM, storage_path=str(p), owner_canonical_user_id=BOB)
        with pytest.raises(ArtifactConflictError):
            repo.register_artifact(team_id="other_team", storage_path=str(p), owner_canonical_user_id=ALICE)

        reactivated = repo.register_artifact(
            team_id=TEAM,
            storage_path=str(p),
            owner_canonical_user_id=ALICE,
            sha256="alice_hash_v2",
        )
        assert reactivated.artifact_id == alice_art.artifact_id
        assert reactivated.sha256 == "alice_hash_v2"


@pytest.mark.parametrize("backend", BACKENDS)
def test_history_cleanup_respects_cutoff_on_partial_conversation_and_purges_all_on_full_delete(
    backend: str, tmp_path: Path
) -> None:
    """Partial-conversation age cleanup preserves newer turns' artifacts while full-conversation delete purges all unreferenced ones."""
    with knowledge_storage(backend, tmp_path) as settings:
        repo = create_artifact_repository(settings)
        dialect = repo._dialect  # type: ignore[attr-defined]
        old_art = repo.register_artifact(
            team_id=TEAM,
            storage_path=str(tmp_path / "conv_old.txt"),
            owner_canonical_user_id=ALICE,
            source_conversation_id="conv_partial",
            source_task_id="t_old",
            created_at_utc="2025-01-01T00:00:00+00:00",
        )
        new_art = repo.register_artifact(
            team_id=TEAM,
            storage_path=str(tmp_path / "conv_new.txt"),
            owner_canonical_user_id=ALICE,
            source_conversation_id="conv_partial",
            source_task_id="t_new",
            created_at_utc="2026-02-01T00:00:00+00:00",
        )

        with repo._write() as conn:  # type: ignore[attr-defined]
            pending_partial = purge_person_artifacts_for_history_cleanup_in_tx(
                conn,
                dialect,
                team_id=TEAM,
                person_id=ALICE,
                conversation_ids=["conv_partial"],
                task_ids=["t_old"],
                cutoff_utc="2025-06-01T00:00:00+00:00",
            )
        assert [aid for aid, _ in pending_partial] == [old_art.artifact_id]
        assert repo.get_artifact(new_art.artifact_id, team_id=TEAM, verified_person_id=ALICE) is not None

        with repo._write() as conn:  # type: ignore[attr-defined]
            pending_full = purge_person_artifacts_for_history_cleanup_in_tx(
                conn,
                dialect,
                team_id=TEAM,
                person_id=ALICE,
                conversation_ids=["conv_partial"],
                cutoff_utc=None,
            )
        purged_ids = {aid for aid, _ in pending_full}
        assert new_art.artifact_id in purged_ids
        assert repo.get_artifact(new_art.artifact_id, team_id=TEAM, verified_person_id=ALICE) is None


def test_rebind_and_sync_acquire_write_lock_before_reading_references(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """rebind_artifact_references_target_in_tx and sync_artifact_references_for_target_in_tx lock before reading."""
    settings = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / "lock_read.db")}})
    repo = create_artifact_repository(settings)
    p = str(tmp_path / "locked.txt")
    art = repo.register_artifact(
        team_id=TEAM,
        storage_path=p,
        owner_canonical_user_id=ALICE,
        initial_refs=[(REF_KIND_OBJECTIVE, "old_obj")],
    )

    events: list[str] = []
    orig_lock = art_mod.acquire_artifact_write_lock_in_tx

    def _spy_lock(conn, dialect):
        events.append("lock")
        return orig_lock(conn, dialect)

    class _SpyConn:
        def __init__(self, inner):
            self._inner = inner

        def execute(self, sql: str, params=()):
            if "FROM artifact_references" in sql or "FROM artifacts" in sql:
                events.append("read")
            return self._inner.execute(sql, params)

    monkeypatch.setattr(art_mod, "acquire_artifact_write_lock_in_tx", _spy_lock)

    with repo._write() as conn:  # type: ignore[attr-defined]
        events.clear()
        moved = rebind_artifact_references_target_in_tx(
            _SpyConn(conn),
            SQLITE,
            ref_kind=REF_KIND_OBJECTIVE,
            old_ref_id="old_obj",
            new_ref_id="new_obj",
        )
        assert moved == 1
        assert events[0] == "lock" and "read" in events

        events.clear()
        bound, _ = sync_artifact_references_for_target_in_tx(
            _SpyConn(conn),
            SQLITE,
            storage_paths=[p],
            ref_kind=REF_KIND_OBJECTIVE,
            ref_id="new_obj",
            team_id=TEAM,
            owner_canonical_user_id=ALICE,
        )
        assert bound == [p]
        assert events[0] == "lock" and "read" in events

        events.clear()
        sync_artifact_references_for_target_in_tx(
            _SpyConn(conn),
            SQLITE,
            storage_paths=(),
            source_task_ids=(),
            ref_kind=REF_KIND_OBJECTIVE,
            ref_id="new_obj",
            team_id=TEAM,
            owner_canonical_user_id=ALICE,
        )
        assert events[0] == "lock"
    assert repo.list_references(art.artifact_id, team_id=TEAM, verified_person_id=ALICE) == []


def test_schema_read_only_guard_bigint_size_and_epoch_setup_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Read-only mode skips DDL in ArtifactRepository, size_bytes stores >32-bit values, and epoch column setup locks."""
    ro_db = tmp_path / "read_only_empty.db"
    ro_settings = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(ro_db)}})
    with read_only_repositories():
        create_artifact_repository(ro_settings)
    assert not ro_db.exists()

    rw_settings = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / "bigint.db")}})
    repo = create_artifact_repository(rw_settings)
    big_size = 5 * 1024 * 1024 * 1024  # > 32-bit signed INT max
    art = repo.register_artifact(
        team_id=TEAM,
        storage_path=str(tmp_path / "huge.bin"),
        owner_canonical_user_id=ALICE,
        size_bytes=big_size,
    )
    assert art.size_bytes == big_size

    setup_keys: list[str] = []
    orig_begin = conv_mod.begin_schema_setup

    def _spy_setup(conn, key: str):
        setup_keys.append(key)
        return orig_begin(conn, key)

    monkeypatch.setattr(conv_mod, "begin_schema_setup", _spy_setup)
    with repo._connect() as conn:  # type: ignore[attr-defined]
        conv_mod.ensure_conversation_epoch_columns(conn, SQLITE)
    assert setup_keys == ["storage.conversation_context_epochs"]
