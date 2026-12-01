"""Tests for execution retention (#10) and InternalImprovementAgent maintenance wiring.

Covers:
- D4: terminal ``execution_run_attempts`` pruned after 60 days while active/pending/leased
  attempts stay; mark-and-sweep of ``state/execution_artifacts`` across all 8 execution tables
  with 24h mtime safety window, dedup reuse mtime refresh (C01), fail-closed abort on missing
  table or unreadable JSON (C03), symlink refusal, and empty shard cleanup.
- Manager wiring in ``custom_agents/internal_improvement_runtime.py``:
  ``note_trusted_cleanups_at_start`` and ``prune_database_rows_for_maintenance`` sending one
  silent administrator Inbox notice (``AccessNoticeKind.DATABASE_ROW_RETENTION``) on first
  activation.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from custom_agents.internal_improvement_runtime import (
    note_trusted_cleanups_at_start,
    prune_database_rows_for_maintenance,
)
from custom_messages.contracts.access_v2 import AccessNoticeKind
from runtime_hosting.artifacts import FilesystemArtifactStore
from runtime_hosting.execution_contracts import ArtifactKind
from runtime_settings.instance_layout import InstanceLayout
from storage.access_repository import AccessRepository
from storage.config import SqliteStorageSettings, StorageSettings
from storage.execution_control_repository import SqliteExecutionControlRepository
from storage.execution_retention import (
    EXECUTION_ARTIFACT_REFERENCE_TABLES,
    build_execution_retention_handlers,
)
from storage.retention_rules import RetentionProcess, RetentionSettingGroup, rules_for_owner
from storage.retention_runner import read_row_retention_run_record, run_retention_pass
from storage.sqlite_connection import connect_sqlite

TEAM_ID = "team_exec_ret"
NOW = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)


def _settings(tmp_path: Path, name: str = "exec.db") -> StorageSettings:
    return StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / name)))


def _iso(days_ago: int) -> str:
    return (NOW - timedelta(days=days_ago)).isoformat()


def _set_mtime(path: Path, dt: datetime) -> None:
    ts = dt.timestamp()
    os.utime(path, (ts, ts))


def _run_exec_rules(
    settings: StorageSettings,
    *,
    artifacts_dir: Path,
    tmp_path: Path,
    dry_run: bool,
    rule_ids: set[str] | None = None,
    now: datetime = NOW,
):
    wanted = rule_ids or {"execution_run_attempts", "execution_artifacts_sweep"}
    rules = tuple(r for r in rules_for_owner(RetentionProcess.MANAGER) if r.rule_id in wanted)
    handlers = build_execution_retention_handlers(settings, artifacts_dir=artifacts_dir)
    return run_retention_pass(
        owner=RetentionProcess.MANAGER,
        rules=rules,
        handlers=handlers,
        group_days={RetentionSettingGroup.EXECUTION_RECORDS.value: 60},
        record_path=tmp_path / "state" / "retention_run_manager.json",
        dry_run_override=dry_run,
        now=now,
    )


def test_execution_run_attempts_prunes_old_terminal_and_preserves_active_and_leased(tmp_path: Path) -> None:
    settings = _settings(tmp_path, "attempts.db")
    db_path = str(settings.sqlite_path)
    SqliteExecutionControlRepository(db_path)

    with connect_sqlite(db_path) as conn:
        indexes = {
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='index' AND tbl_name='execution_run_attempts'"
            ).fetchall()
        }
        assert "idx_execution_attempts_status_scheduled" in indexes

        rows = [
            # Eligible terminal > 60d, unleased:
            ("run_old_ok", "occ_1", "succeeded", None, _iso(80), {"finished_at_utc": _iso(79)}),
            ("run_old_fail", "occ_2", "failed", None, _iso(70), {"finished_at_utc": _iso(70)}),
            # Must STAY: active/pending/leased/recent/recently-finished:
            ("run_old_pending", "occ_3", "pending", None, _iso(90), {}),
            ("run_old_running", "occ_4", "running", "runner_1", _iso(90), {}),
            ("run_old_claimed", "occ_5", "claimed", "runner_1", _iso(90), {}),
            ("run_old_leased_term", "occ_6", "succeeded", "runner_1", _iso(90), {"finished_at_utc": _iso(89)}),
            ("run_recent_ok", "occ_7", "succeeded", None, _iso(10), {"finished_at_utc": _iso(10)}),
            ("run_long_recent_fin", "occ_8", "succeeded", None, _iso(80), {"finished_at_utc": _iso(5)}),
        ]
        for run_id, occ_id, status, lease_owner, sched, payload in rows:
            conn.execute(
                "INSERT INTO execution_run_attempts("
                "run_id, occurrence_id, job_id, team_id, owner_scope_kind, owner_id, status, "
                "fence, lease_owner, scheduled_for_utc, record_json"
                ") VALUES (?, ?, 'job_1', ?, 'team', ?, ?, 1, ?, ?, ?)",
                (run_id, occ_id, TEAM_ID, TEAM_ID, status, lease_owner, sched, json.dumps(payload)),
            )
        conn.commit()

    dry = _run_exec_rules(
        settings,
        artifacts_dir=tmp_path / "artifacts",
        tmp_path=tmp_path,
        dry_run=True,
        rule_ids={"execution_run_attempts"},
    )
    assert dry.outcomes[0].rows == 2

    live = _run_exec_rules(
        settings,
        artifacts_dir=tmp_path / "artifacts",
        tmp_path=tmp_path,
        dry_run=False,
        rule_ids={"execution_run_attempts"},
    )
    assert live.outcomes[0].rows == 2

    with connect_sqlite(db_path) as conn:
        left = {r[0] for r in conn.execute("SELECT run_id FROM execution_run_attempts").fetchall()}
    assert left == {
        "run_old_pending",
        "run_old_running",
        "run_old_claimed",
        "run_old_leased_term",
        "run_recent_ok",
        "run_long_recent_fin",
    }


def test_execution_artifact_mark_and_sweep_covers_all_eight_tables_safety_window_symlinks_and_shards(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    settings = _settings(tmp_path, "sweep.db")
    db_path = str(settings.sqlite_path)
    SqliteExecutionControlRepository(db_path)
    artifacts_dir = tmp_path / "state" / "execution_artifacts"
    store = FilesystemArtifactStore(artifacts_dir)

    # Create one old (>48h) artifact referenced by EACH of the 8 execution tables.
    referenced_paths: dict[str, Path] = {}
    referenced_keys: dict[str, str] = {}
    old_mtime = NOW - timedelta(hours=72)
    for idx, (table, _cols) in enumerate(EXECUTION_ARTIFACT_REFERENCE_TABLES):
        ref = store.put_bytes(
            kind=ArtifactKind.LOG,
            payload=f"referenced-by-{table}-{idx}".encode("utf-8"),
            media_type="text/plain",
        )
        p = artifacts_dir / ref.storage_key
        _set_mtime(p, old_mtime)
        referenced_paths[table] = p
        referenced_keys[table] = ref.storage_key

    # Create 2 unreferenced artifacts:
    # - unref_old (>48h old -> must be swept, empty shard removed)
    # - unref_recent (6h old, inside 24h safety window -> must be KEPT)
    unref_old_ref = store.put_bytes(
        kind=ArtifactKind.RESULT,
        payload=b"orphan-old-artifact",
        media_type="text/plain",
    )
    unref_old_path = artifacts_dir / unref_old_ref.storage_key
    _set_mtime(unref_old_path, NOW - timedelta(hours=48))

    unref_recent_ref = store.put_bytes(
        kind=ArtifactKind.RESULT,
        payload=b"orphan-recent-artifact",
        media_type="text/plain",
    )
    unref_recent_path = artifacts_dir / unref_recent_ref.storage_key
    _set_mtime(unref_recent_path, NOW - timedelta(hours=6))

    # Plant an outside file + symlink inside artifacts_dir to verify symlink refusal.
    outside_secret = tmp_path / "outside_secret.txt"
    outside_secret.write_text("must not be touched", encoding="utf-8")
    symlink_shard = artifacts_dir / "result" / "ff"
    symlink_shard.mkdir(parents=True, exist_ok=True)
    symlink_file = symlink_shard / "deadbeef"
    symlink_file.symlink_to(outside_secret)

    # Seed each of the 8 tables with its artifact reference.
    with connect_sqlite(db_path) as conn:
        conn.execute(
            "INSERT INTO execution_code_artifacts(code_artifact_id, team_id, owner_scope_kind, owner_id, record_json) "
            "VALUES ('ca1', ?, 'team', ?, ?)",
            (TEAM_ID, TEAM_ID, json.dumps({"source": {"storage_key": referenced_keys["execution_code_artifacts"]}})),
        )
        conn.execute(
            "INSERT INTO execution_build_attestations(build_id, team_id, owner_scope_kind, owner_id, record_json) "
            "VALUES ('b1', ?, 'team', ?, ?)",
            (TEAM_ID, TEAM_ID, json.dumps({"output": {"storage_key": referenced_keys["execution_build_attestations"]}})),
        )
        conn.execute(
            "INSERT INTO execution_revisions(revision_id, team_id, owner_scope_kind, owner_id, record_json) "
            "VALUES ('rev1', ?, 'team', ?, ?)",
            (TEAM_ID, TEAM_ID, json.dumps({"artifact": {"storage_key": referenced_keys["execution_revisions"]}})),
        )
        conn.execute(
            "INSERT INTO execution_ssh_interactions(session_id, team_id, owner_scope_kind, owner_id, record_json, delegation_json) "
            "VALUES ('ssh1', ?, 'team', ?, '{}', ?)",
            (TEAM_ID, TEAM_ID, json.dumps({"transcript": {"storage_key": referenced_keys["execution_ssh_interactions"]}})),
        )
        conn.execute(
            "INSERT INTO execution_automation_jobs(job_id, team_id, owner_scope_kind, owner_id, generation, enabled, record_json) "
            "VALUES ('j1', ?, 'team', ?, 1, 1, ?)",
            (TEAM_ID, TEAM_ID, json.dumps({"spec": {"storage_key": referenced_keys["execution_automation_jobs"]}})),
        )
        conn.execute(
            "INSERT INTO execution_run_attempts(run_id, occurrence_id, job_id, team_id, owner_scope_kind, owner_id, status, fence, scheduled_for_utc, record_json) "
            "VALUES ('r1', 'o1', 'j1', ?, 'team', ?, 'pending', 1, ?, ?)",
            (TEAM_ID, TEAM_ID, _iso(1), json.dumps({"log_artifact": {"storage_key": referenced_keys["execution_run_attempts"]}})),
        )
        conn.execute(
            "INSERT INTO execution_managed_services(service_id, team_id, owner_scope_kind, owner_id, generation, observed_generation, desired_or_status, observed_state, active_fence, record_json) "
            "VALUES ('s1', ?, 'team', ?, 1, 1, 'running', 'running', 1, ?)",
            (TEAM_ID, TEAM_ID, json.dumps({"bundle": {"storage_key": referenced_keys["execution_managed_services"]}})),
        )
        conn.execute(
            "INSERT INTO execution_interactive_sessions(session_id, team_id, owner_scope_kind, owner_id, generation, observed_generation, desired_or_status, record_json) "
            "VALUES ('is1', ?, 'team', ?, 1, 1, 'open', ?)",
            (TEAM_ID, TEAM_ID, json.dumps({"transcript_artifact": {"storage_key": referenced_keys["execution_interactive_sessions"]}})),
        )
        conn.commit()

    # Dry run counts only the 1 unreferenced old file without deleting it.
    dry = _run_exec_rules(
        settings,
        artifacts_dir=artifacts_dir,
        tmp_path=tmp_path,
        dry_run=True,
        rule_ids={"execution_artifacts_sweep"},
    )
    assert dry.succeeded is True
    assert dry.outcomes[0].files_removed == 1
    assert dry.outcomes[0].bytes_removed == len(b"orphan-old-artifact")
    assert unref_old_path.exists()

    # Live sweep deletes only unref_old_path and removes its empty shard, keeping all 8 referenced
    # files, unref_recent_path, and never touching the symlink or outside_secret.
    with caplog.at_level(logging.WARNING, logger="storage.execution_retention"):
        live = _run_exec_rules(
            settings,
            artifacts_dir=artifacts_dir,
            tmp_path=tmp_path,
            dry_run=False,
            rule_ids={"execution_artifacts_sweep"},
        )
    assert live.succeeded is True
    assert live.outcomes[0].files_removed == 1
    assert not unref_old_path.exists()
    assert not unref_old_path.parent.exists(), "empty shard directory should be cleaned up"
    assert unref_recent_path.exists()
    for table, ref_path in referenced_paths.items():
        assert ref_path.exists(), f"artifact referenced by {table} must not be deleted"
    assert outside_secret.exists() and outside_secret.read_text(encoding="utf-8") == "must not be touched"
    assert symlink_file.is_symlink()
    assert "event=execution_artifact_symlink_skipped" in caplog.text


def test_c01_dedup_put_bytes_refreshes_mtime_and_protects_reused_artifact_from_sweep(tmp_path: Path) -> None:
    """C01: FilesystemArtifactStore.put_bytes() refreshes mtime on dedup reuse so sweep keeps it."""
    settings = _settings(tmp_path, "c01.db")
    SqliteExecutionControlRepository(str(settings.sqlite_path))
    artifacts_dir = tmp_path / "state" / "execution_artifacts"
    store = FilesystemArtifactStore(artifacts_dir)

    payload = b"dedup-reused-artifact-bytes"
    ref = store.put_bytes(kind=ArtifactKind.SOURCE, payload=payload, media_type="application/octet-stream")
    artifact_path = artifacts_dir / ref.storage_key
    # Age the unreferenced file to 72 hours ago (well outside the 24h window).
    now_real = datetime.now(timezone.utc)
    _set_mtime(artifact_path, now_real - timedelta(hours=72))
    old_mtime = artifact_path.stat().st_mtime

    # Re-putting identical bytes verifies content and refreshes mtime to current time.
    ref2 = store.put_bytes(kind=ArtifactKind.SOURCE, payload=payload, media_type="application/octet-stream")
    assert ref2.storage_key == ref.storage_key
    assert artifact_path.stat().st_mtime > old_mtime

    # Sweep running right after must NOT delete the reused artifact (mtime is inside 24h window).
    res = _run_exec_rules(
        settings,
        artifacts_dir=artifacts_dir,
        tmp_path=tmp_path,
        dry_run=False,
        rule_ids={"execution_artifacts_sweep"},
        now=datetime.now(timezone.utc),
    )
    assert res.succeeded is True
    assert res.outcomes[0].files_removed == 0
    assert artifact_path.exists()


def test_c03_artifact_sweep_fails_closed_on_missing_table_or_corrupt_json_and_noops_when_empty(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """C03: missing execution table or corrupt JSON aborts sweep with zero deletions when files exist."""
    # Empty artifacts_dir on a fresh DB without execution tables -> clean 0-file no-op.
    empty_settings = _settings(tmp_path, "empty.db")
    with connect_sqlite(str(empty_settings.sqlite_path)) as conn:
        conn.execute("CREATE TABLE dummy (id TEXT PRIMARY KEY)")
        conn.commit()
    empty_res = _run_exec_rules(
        empty_settings,
        artifacts_dir=tmp_path / "nonexistent_artifacts",
        tmp_path=tmp_path / "empty_run",
        dry_run=False,
        rule_ids={"execution_artifacts_sweep"},
    )
    assert empty_res.succeeded is True
    assert empty_res.outcomes[0].files_removed == 0

    # Now create an old unreferenced file on disk, and drop 1 of the 8 tables -> MUST fail closed!
    settings = _settings(tmp_path, "fail_closed.db")
    db_path = str(settings.sqlite_path)
    SqliteExecutionControlRepository(db_path)
    artifacts_dir = tmp_path / "state" / "execution_artifacts"
    store = FilesystemArtifactStore(artifacts_dir)
    ref = store.put_bytes(kind=ArtifactKind.LOG, payload=b"do-not-delete-on-error", media_type="text/plain")
    artifact_path = artifacts_dir / ref.storage_key
    _set_mtime(artifact_path, NOW - timedelta(hours=72))

    with connect_sqlite(db_path) as conn:
        conn.execute("DROP TABLE execution_ssh_interactions")
        conn.commit()

    with caplog.at_level(logging.WARNING, logger="storage.retention_runner"):
        missing_res = _run_exec_rules(
            settings,
            artifacts_dir=artifacts_dir,
            tmp_path=tmp_path / "missing_run",
            dry_run=False,
            rule_ids={"execution_artifacts_sweep"},
        )
    assert missing_res.succeeded is False
    assert missing_res.outcomes[0].failed is True
    assert "event=store_retention_failed" in caplog.text
    assert artifact_path.exists(), "fail-closed abort must delete zero files"

    # Re-create the table, insert corrupt JSON in one row -> MUST fail closed too!
    SqliteExecutionControlRepository(db_path)
    with connect_sqlite(db_path) as conn:
        conn.execute(
            "INSERT INTO execution_code_artifacts(code_artifact_id, team_id, owner_scope_kind, owner_id, record_json) "
            "VALUES ('bad', ?, 'team', ?, '{not valid json')",
            (TEAM_ID, TEAM_ID),
        )
        conn.commit()

    corrupt_res = _run_exec_rules(
        settings,
        artifacts_dir=artifacts_dir,
        tmp_path=tmp_path / "corrupt_run",
        dry_run=False,
        rule_ids={"execution_artifacts_sweep"},
    )
    assert corrupt_res.succeeded is False
    assert corrupt_res.outcomes[0].failed is True
    assert artifact_path.exists(), "corrupt JSON must fail closed and delete zero files"


@pytest.mark.asyncio
async def test_internal_improvement_runtime_wires_manager_row_retention_and_silent_admin_grace_notice(
    tmp_path: Path,
) -> None:
    layout = InstanceLayout.at(tmp_path / "instance")
    layout.ensure_directories()
    storage_settings = StorageSettings(
        backend="sqlite",
        sqlite=SqliteStorageSettings(path=str(layout.task_database_path)),
    )
    access_repo = AccessRepository(storage_settings)
    # Seed one old ALLOWED decision row so first maintenance pass counts it in 3-day dry run.
    access_repo.record_decision(TEAM_ID, {"allowed": True, "tool_id": "cli:google"}, at=NOW - timedelta(days=100))

    lead = SimpleNamespace(
        id="agent_lead",
        team_id=TEAM_ID,
        instance_root=str(layout.root),
        workspace_dir=str(layout.workspaces_dir),
        scratch_retention_days=21,
        output_retention_days=90,
        row_retention={
            "quiet_scheduled_runs_days": 14,
            "audit_history_days": 90,
            "activity_events_days": 45,
            "execution_records_days": 60,
        },
        schedule_maintenance={"internal_improvement_review_interval_seconds": 21600},
        task_manager=SimpleNamespace(storage_settings=storage_settings),
        _access_store=access_repo,
        _logger=logging.getLogger("test.internal_improvement_row_retention"),
    )

    note_trusted_cleanups_at_start(lead)
    record_path = layout.row_retention_record_path("manager")
    assert record_path.is_file()

    sentence = await prune_database_rows_for_maintenance(lead, "sched_maint")
    assert "3-day grace period" in sentence
    assert "nothing was deleted" in sentence
    assert "Administrators were told in the Inbox" in sentence

    record = read_row_retention_run_record(record_path)
    assert record["dry_run"] is True
    assert record["active_since"] is not None
    assert record["last_success_at"] is not None

    # Verify exactly one silent Inbox notice went to administrators.
    notices = access_repo.notices_for(TEAM_ID, person_id="usr_admin", roles=("admin",))
    matching = [n for n, _read in notices if n.kind is AccessNoticeKind.DATABASE_ROW_RETENTION]
    assert len(matching) == 1
    assert "database" in matching[0].title.lower() or "retention" in matching[0].title.lower()


def test_c16_put_bytes_recovers_from_concurrent_unlink_and_empty_shard_removal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C16: put_bytes refreshes mtime before hashing and recovers cleanly if sweep unlinks blob/shard."""
    artifacts_dir = tmp_path / "artifacts"
    store = FilesystemArtifactStore(artifacts_dir)
    payload = b"concurrent-sweep-recovery-bytes"
    first_ref = store.put_bytes(kind=ArtifactKind.RESULT, payload=payload, media_type="text/plain")
    target_path = artifacts_dir / first_ref.storage_key
    assert target_path.is_file()

    # Case 1: concurrent sweep unlinks target_path and its empty shard right as _touch_regular_file_nofollow opens it.
    real_open = os.open
    unlinked_once = False

    def _unlink_then_open(path, flags, *args, **kwargs):
        nonlocal unlinked_once
        if not unlinked_once and isinstance(path, (str, os.PathLike)) and Path(path) == target_path:
            unlinked_once = True
            target_path.unlink()
            target_path.parent.rmdir()
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", _unlink_then_open)
    recovered_ref = store.put_bytes(kind=ArtifactKind.RESULT, payload=payload, media_type="text/plain")
    assert unlinked_once is True
    assert recovered_ref.storage_key == first_ref.storage_key
    assert recovered_ref.sha256 == first_ref.sha256
    assert recovered_ref.size_bytes == first_ref.size_bytes
    assert store.read_verified(recovered_ref) == payload

    # Case 2: concurrent _cleanup_empty_shards removes shard dir between mkdir and mkstemp in _write_atomic.
    import tempfile

    payload2 = b"concurrent-empty-shard-rmdir-recovery"
    real_mkstemp = tempfile.mkstemp
    removed_shard_once = False

    def _rmdir_then_mkstemp(*args, **kwargs):
        nonlocal removed_shard_once
        parent_dir = Path(kwargs["dir"])
        if not removed_shard_once and parent_dir.exists() and not any(parent_dir.iterdir()):
            removed_shard_once = True
            parent_dir.rmdir()
        return real_mkstemp(*args, **kwargs)

    monkeypatch.setattr(tempfile, "mkstemp", _rmdir_then_mkstemp)
    ref2 = store.put_bytes(kind=ArtifactKind.BUILD, payload=payload2, media_type="application/octet-stream")
    assert removed_shard_once is True
    assert store.read_verified(ref2) == payload2


def test_f6_put_bytes_rejects_symlink_without_modifying_target_mtime(tmp_path: Path) -> None:
    """F6: put_bytes inspects lstat BEFORE touching timestamps so symlink targets are untouched."""
    from runtime_hosting.artifacts import ArtifactIntegrityError
    import hashlib

    artifacts_dir = tmp_path / "artifacts"
    store = FilesystemArtifactStore(artifacts_dir)
    payload = b"symlink-target-payload"
    digest = hashlib.sha256(payload).hexdigest()
    symlink_dest = artifacts_dir / ArtifactKind.RESULT.value / digest[:2] / digest
    symlink_dest.parent.mkdir(parents=True, exist_ok=True)
    old_mtime = (NOW - timedelta(days=30)).timestamp()

    # Case 1: in-root symlink (passes _path_for_key root containment check) is rejected by lstat
    # with ArtifactIntegrityError without modifying target mtime.
    in_root_target = artifacts_dir / "other_target.txt"
    in_root_target.write_bytes(payload)
    os.utime(in_root_target, (old_mtime, old_mtime))
    in_root_mtime_ns = in_root_target.stat().st_mtime_ns
    symlink_dest.symlink_to(in_root_target)

    with pytest.raises(ArtifactIntegrityError):
        store.put_bytes(kind=ArtifactKind.RESULT, payload=payload, media_type="text/plain")
    assert in_root_target.stat().st_mtime_ns == in_root_mtime_ns

    # Case 2: external symlink escaping root is rejected with ValueError without touching target mtime.
    symlink_dest.unlink()
    external_target = tmp_path / "outside.txt"
    external_target.write_bytes(payload)
    os.utime(external_target, (old_mtime, old_mtime))
    ext_mtime_ns = external_target.stat().st_mtime_ns
    symlink_dest.symlink_to(external_target)

    with pytest.raises(ValueError, match="escaped"):
        store.put_bytes(kind=ArtifactKind.RESULT, payload=payload, media_type="text/plain")
    assert external_target.stat().st_mtime_ns == ext_mtime_ns


def test_f7_put_bytes_and_artifact_sweep_coordinate_via_flock(tmp_path: Path) -> None:
    """F7: put_bytes (LOCK_SH) and execution_artifacts_sweep (LOCK_EX) serialize via .artifact_sweep.lock."""
    import threading
    from runtime_hosting.artifacts import ARTIFACT_SWEEP_LOCK_FILENAME, artifact_store_lock

    artifacts_dir = tmp_path / "artifacts"
    settings = _settings(tmp_path, "f7.db")
    SqliteExecutionControlRepository(str(settings.sqlite_path))
    store = FilesystemArtifactStore(artifacts_dir)

    orphan_ref = store.put_bytes(kind=ArtifactKind.RESULT, payload=b"f7-orphan", media_type="text/plain")
    orphan_path = artifacts_dir / orphan_ref.storage_key
    old_ts = (NOW - timedelta(hours=36)).timestamp()
    os.utime(orphan_path, (old_ts, old_ts))

    # 1. Holding LOCK_EX blocks put_bytes (LOCK_SH) until LOCK_EX is released.
    put_finished = threading.Event()
    with artifact_store_lock(artifacts_dir, exclusive=True):
        t = threading.Thread(
            target=lambda: (
                store.put_bytes(kind=ArtifactKind.RESULT, payload=b"f7-new", media_type="text/plain"),
                put_finished.set(),
            )
        )
        t.start()
        assert not put_finished.wait(timeout=0.15), "put_bytes must wait while sweep holds LOCK_EX"
    t.join(timeout=5.0)
    assert put_finished.is_set()
    assert (artifacts_dir / ARTIFACT_SWEEP_LOCK_FILENAME).is_file()

    # 2. Holding LOCK_SH blocks sweep's LOCK_EX unlink phase until LOCK_SH is released.
    sweep_finished = threading.Event()
    sweep_result: list[object] = []

    def _run_sweep() -> None:
        res = run_retention_pass(
            owner=RetentionProcess.MANAGER,
            rules=[r for r in rules_for_owner(RetentionProcess.MANAGER) if r.rule_id == "execution_artifacts_sweep"],
            handlers=build_execution_retention_handlers(settings, artifacts_dir=artifacts_dir),
            group_days={RetentionSettingGroup.EXECUTION_RECORDS.value: 60},
            dry_run_override=False,
            now=NOW,
        )
        sweep_result.append(res)
        sweep_finished.set()

    with artifact_store_lock(artifacts_dir, exclusive=False):
        t2 = threading.Thread(target=_run_sweep)
        t2.start()
        assert not sweep_finished.wait(timeout=0.15), "artifact sweep unlink must wait while put_bytes holds LOCK_SH"
    t2.join(timeout=5.0)
    assert sweep_finished.is_set()
    assert not orphan_path.exists()
    assert (artifacts_dir / ARTIFACT_SWEEP_LOCK_FILENAME).is_file()


def test_f14_execution_records_days_zero_keeps_attempts_and_artifacts_forever(tmp_path: Path) -> None:
    """F14: execution_records_days=0 skips both execution_run_attempts and execution_artifacts_sweep."""
    db_path = tmp_path / "f14_exec.db"
    artifacts_dir = tmp_path / "artifacts"
    settings = _settings(tmp_path, "f14_exec.db")
    SqliteExecutionControlRepository(str(settings.sqlite_path))
    store = FilesystemArtifactStore(artifacts_dir)

    orphan_ref = store.put_bytes(kind=ArtifactKind.RESULT, payload=b"keep-forever-blob", media_type="text/plain")
    orphan_path = artifacts_dir / orphan_ref.storage_key
    old_ts = (NOW - timedelta(days=120)).timestamp()
    os.utime(orphan_path, (old_ts, old_ts))

    with connect_sqlite(str(db_path)) as conn:
        conn.execute(
            "INSERT INTO execution_run_attempts(run_id, occurrence_id, job_id, team_id, owner_scope_kind, "
            "owner_id, status, fence, lease_owner, lease_token, lease_expires_at_utc, scheduled_for_utc, record_json) "
            "VALUES ('run_old_zero', 'occ_z', 'job_z', ?, 'team', ?, 'succeeded', 1, NULL, NULL, NULL, ?, ?)",
            (TEAM_ID, TEAM_ID, _iso(120), json.dumps({"finished_at_utc": _iso(120)})),
        )
        conn.commit()

    exec_rules = [
        r
        for r in rules_for_owner(RetentionProcess.MANAGER)
        if r.rule_id in {"execution_run_attempts", "execution_artifacts_sweep"}
    ]
    res = run_retention_pass(
        owner=RetentionProcess.MANAGER,
        rules=exec_rules,
        handlers=build_execution_retention_handlers(settings, artifacts_dir=artifacts_dir),
        group_days={RetentionSettingGroup.EXECUTION_RECORDS.value: 0},
        dry_run_override=False,
        now=NOW,
    )
    assert res.succeeded is True
    by_id = {o.rule_id: o for o in res.outcomes}
    assert by_id["execution_run_attempts"].skipped is True
    assert by_id["execution_artifacts_sweep"].skipped is True
    assert orphan_path.is_file()
    with connect_sqlite(str(db_path)) as conn:
        assert conn.execute("SELECT COUNT(*) FROM execution_run_attempts WHERE run_id = 'run_old_zero'").fetchone()[0] == 1

