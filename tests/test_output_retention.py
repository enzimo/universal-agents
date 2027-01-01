"""Trusted cleanup of saved tool outputs (custom_agents.saved_output_retention).

Real folders of a temporary instance and a real SQLite task database. Each
kind is deleted a moment after its retention period and kept a moment before
it; 0 keeps everything; links are removed as links or left alone, never
followed; conversations, task links and completed tasks are never touched.
Every reader of an offloaded conversation output says plainly when it was
deleted and keeps its summary (the tool readers are tested with their tools).
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from custom_agents.conversation_store import ConversationStore
from custom_agents.saved_output_retention import (
    GRACE_DAYS,
    OutputKind,
    remove_old_outputs,
)
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType
from old_file_cleanup import SECONDS_PER_DAY
from ua_kernel.instance_layout import BUILD_LOCK_FILENAME
from ua_kernel.instance_layout import InstanceLayout
from storage.config import resolve_storage_settings
from storage.task_archive_repository import create_task_archive_repository

NOW = datetime(2026, 10, 27, 12, 0, tzinfo=timezone.utc).timestamp()
DAYS = 90
MINUTE = 60.0
# A moment past the period, and a moment before it.
EXPIRED = NOW - DAYS * SECONDS_PER_DAY - MINUTE
KEPT = NOW - DAYS * SECONDS_PER_DAY + MINUTE
BLOCK_TEXT = "block text"


def _stamp(moment: float, *, micro: bool = False) -> str:
    fmt = "%Y%m%dT%H%M%S%fZ" if micro else "%Y%m%dT%H%M%SZ"
    return datetime.fromtimestamp(moment, timezone.utc).strftime(fmt)


def _iso(moment: float) -> str:
    return datetime.fromtimestamp(moment, timezone.utc).isoformat()


def _touch(path: Path, moment: float) -> None:
    os.utime(path, (moment, moment), follow_symlinks=False)


def _file(path: Path, data: str = "x", *, mtime: float | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(data, encoding="utf-8")
    if mtime is not None:
        _touch(path, mtime)
    return path


def _tool_result(layout: InstanceLayout, task: str, written: float, *, name: str | None = None) -> Path:
    """A saved tool result as tool_result_offloader writes it: manifest.json and block files."""

    folder = layout.tool_results_dir / task / (name or f"{_stamp(written)}_tooluse_1_shell_0123456789abcdef")
    folder.mkdir(parents=True)
    _file(folder / "block_0.txt", BLOCK_TEXT)
    _file(folder / "manifest.json", _manifest_text(written))
    return folder


def _manifest_text(written: float) -> str:
    return json.dumps({"manifest_version": 1, "created_at": _iso(written), "blocks": [{"index": 0}]})


def _kind(result, kind: OutputKind):
    return next(item for item in result.kinds if item.kind == kind)


@pytest.fixture
def layout(tmp_path: Path) -> InstanceLayout:
    layout = InstanceLayout.at(tmp_path / "instance")
    layout.ensure_directories()
    return layout


@pytest.fixture
def store(layout: InstanceLayout) -> ConversationStore:
    return ConversationStore(
        db_path=str(layout.task_database_path), artifacts_dir=layout.conversation_artifacts_dir
    )


def _run(layout: InstanceLayout, store=None, *, days: int = DAYS):
    return remove_old_outputs(layout, retention_days=days, conversation_records=store, now=NOW)


# -- tool results -------------------------------------------------------------------------


def test_tool_results_go_a_moment_after_the_period_and_stay_a_moment_before(layout: InstanceLayout) -> None:
    expired = _tool_result(layout, "task_old", EXPIRED)
    kept = _tool_result(layout, "task_mixed", KEPT)
    expired_beside_kept = _tool_result(layout, "task_mixed", EXPIRED, name=f"{_stamp(EXPIRED)}_tooluse_2_web_fedcba9876543210")

    result = _run(layout)

    assert not expired.exists() and not expired.parent.exists(), "the emptied task folder goes too"
    assert not expired_beside_kept.exists()
    assert (kept / "manifest.json").is_file() and (kept / "block_0.txt").is_file()
    assert layout.tool_results_dir.is_dir()
    counts = _kind(result, OutputKind.TOOL_RESULTS)
    assert counts.items_removed == 2
    assert counts.files_removed == 4
    assert counts.bytes_removed == 2 * (len(BLOCK_TEXT) + len(_manifest_text(EXPIRED)))
    assert counts.folders_removed == 3, "two result folders and the emptied task folder"


# -- zero keeps everything ----------------------------------------------------------------


def test_zero_days_keeps_every_kind(layout: InstanceLayout, store: ConversationStore) -> None:
    tool_result = _tool_result(layout, "task_old", EXPIRED)
    artifact = store.offload_large_text(
        conversation_id="conv_1", task_id="task_1", artifact_type="tool_output", raw_text="long", summary_text="s"
    )
    _touch(Path(artifact["storage_path"]), EXPIRED)
    research = layout.person_research_dir("alice") / "task-1" / f"{_stamp(EXPIRED)}_web_q_abc"
    _file(research / "manifest.json", "{}")
    run = layout.execution_runs_dir / "run_1.abcd"
    _file(run / "program.py", "print()", mtime=EXPIRED)
    _touch(run, EXPIRED)

    result = _run(layout, store, days=0)

    assert tool_result.exists() and Path(artifact["storage_path"]).exists()
    assert research.exists() and run.exists()
    assert result.kinds == []
    assert "turned off (tool_policy.output_retention_days is 0)" in result.instruction_sentence()


# -- conversation artifacts ---------------------------------------------------------------


def _age_artifact(layout: InstanceLayout, artifact: dict, moment: float) -> None:
    with sqlite3.connect(layout.task_database_path) as conn:
        conn.execute(
            "UPDATE conversation_artifacts SET created_at = ? WHERE artifact_id = ?", (_iso(moment), artifact["artifact_id"])
        )
    _touch(Path(artifact["storage_path"]), moment)


def _artifact_ids(layout: InstanceLayout) -> set[str]:
    with sqlite3.connect(layout.task_database_path) as conn:
        return {row[0] for row in conn.execute("SELECT artifact_id FROM conversation_artifacts")}


def test_conversation_artifacts_go_with_their_records_and_orphans_by_age(
    layout: InstanceLayout, store: ConversationStore, tmp_path: Path
) -> None:
    expired = store.offload_large_text(
        conversation_id="conv_old", task_id="task_1", artifact_type="tool_output", raw_text="old output", summary_text="s"
    )
    kept = store.offload_large_text(
        conversation_id="conv_new", task_id="task_2", artifact_type="tool_output", raw_text="new output", summary_text="s"
    )
    _age_artifact(layout, expired, EXPIRED)
    _age_artifact(layout, kept, KEPT)
    old_orphan = _file(layout.conversation_artifacts_dir / "conv_gone" / "task_x_artifact_y.txt", "orphan", mtime=EXPIRED)
    new_orphan = _file(layout.conversation_artifacts_dir / "conv_gone2" / "task_x_artifact_z.txt", "new", mtime=KEPT)
    outside = _file(tmp_path / "outside.txt", "not an artifact", mtime=EXPIRED)
    with sqlite3.connect(layout.task_database_path) as conn:  # a record naming a file outside the folder
        conn.execute(
            "INSERT INTO conversation_artifacts VALUES (?, ?, ?, ?, ?, ?, ?)",
            ("artifact_outside", "conv_x", "task_x", "tool_output", str(outside), "s", _iso(EXPIRED)),
        )

    result = _run(layout, store)

    assert not Path(expired["storage_path"]).exists() and not Path(expired["storage_path"]).parent.exists()
    assert Path(kept["storage_path"]).read_text(encoding="utf-8") == "new output"
    assert not old_orphan.exists() and new_orphan.exists()
    assert outside.read_text(encoding="utf-8") == "not an artifact"
    assert _artifact_ids(layout) == {kept["artifact_id"]}
    counts = _kind(result, OutputKind.CONVERSATION_ARTIFACTS)
    assert counts.items_removed == 2
    assert counts.files_removed == 2
    assert counts.bytes_removed == len("old output") + len("orphan")
    assert counts.skipped == 1


def test_transcripts_task_links_and_completed_tasks_are_never_deleted(
    layout: InstanceLayout, store: ConversationStore
) -> None:
    settings = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(layout.task_database_path)}})
    archive = create_task_archive_repository(settings, logger=logging.getLogger("test.output_retention"))
    task = Task(task_id="task_old", task_type=MessageMetaType.REQUEST, problem_statement="An old request")
    archive.save_completed_task(
        archive_id="agent_a::task_old", task_id=task.task_id, owner_agent_id="agent_a", owner_agent_name="Agent A",
        team_id="team_1", task_json=task.model_dump_json(), status="completed",
    )
    store.ensure_thread(
        conversation_id="conv_old", team_id="team_1", owner_agent_id="agent_a", owner_agent_name="Agent A",
        requester_name="Alice", requester_id="alice", root_task_id=task.task_id,
    )
    store.append_turn(
        conversation_id="conv_old", task_id=task.task_id, followup_to_task_id=None, owner_agent_id="agent_a",
        requester_name="Alice", requester_id="alice", correlation_id=None, problem_text="An old request",
    )
    artifact = store.offload_large_text(
        conversation_id="conv_old", task_id=task.task_id, artifact_type="tool_output", raw_text="long", summary_text="s"
    )
    _age_artifact(layout, artifact, EXPIRED)
    # Far older than the period, by every date these tables keep.
    dated = {"conversation_threads": "created_at", "conversation_task_links": "created_at", "completed_tasks": "timestamp"}
    tables = tuple(dated)
    with sqlite3.connect(layout.task_database_path) as conn:
        for table, column in dated.items():
            conn.execute(f"UPDATE {table} SET {column} = ?", (_iso(EXPIRED - 365 * SECONDS_PER_DAY),))
        before = {table: conn.execute(f"SELECT * FROM {table}").fetchall() for table in tables}

    _run(layout, store)

    with sqlite3.connect(layout.task_database_path) as conn:
        after = {table: conn.execute(f"SELECT * FROM {table}").fetchall() for table in tables}
    assert all(before[table] for table in tables)
    assert after == before
    assert store.get_thread("conv_old") is not None
    assert _artifact_ids(layout) == set()


# -- research results ---------------------------------------------------------------------


def test_research_folders_without_the_tools_stamp_are_never_deleted(layout: InstanceLayout) -> None:
    """People keep their own folders under research/; their last change says nothing about a tool."""

    alice = layout.person_research_dir("alice")
    # An undated folder, untouched for months, with a file edited today.
    undated = alice / "my-project" / "notes"
    edited_today = _file(undated / "draft.md", "edited today", mtime=NOW)
    _touch(undated, EXPIRED)
    _touch(undated.parent, EXPIRED)
    # A nested folder a person made, old throughout.
    papers = alice / "reading-list" / "papers"
    paper = _file(papers / "paper.pdf", "pdf", mtime=EXPIRED)
    _touch(papers, EXPIRED)
    _touch(papers.parent, EXPIRED)
    # An empty folder a person made, and an old empty task folder.
    empty_own = alice / "ideas" / "later"
    empty_own.mkdir(parents=True)
    _touch(empty_own, EXPIRED)
    _touch(empty_own.parent, EXPIRED)
    empty_task = alice / "empty-task"
    empty_task.mkdir()
    _touch(empty_task, EXPIRED)

    result = _run(layout)

    assert edited_today.read_text(encoding="utf-8") == "edited today"
    assert paper.exists() and papers.is_dir()
    assert empty_own.is_dir() and empty_task.is_dir()
    counts = _kind(result, OutputKind.RESEARCH_RESULTS)
    assert (counts.items_removed, counts.files_removed, counts.folders_removed) == (0, 0, 0)


def test_links_in_research_folders_are_never_followed(layout: InstanceLayout, tmp_path: Path) -> None:
    protected = _file(layout.control_dir / "keep" / "control.yaml", "keep me", mtime=EXPIRED)
    _touch(protected.parent, EXPIRED)
    alice = layout.person_research_dir("alice")
    old = alice / "task-1" / f"{_stamp(EXPIRED)}_web_q_0123456789ab"
    _file(old / "manifest.json", "{}")
    (old / "planted-file").symlink_to(protected)
    (old / "planted-folder").symlink_to(protected.parent, target_is_directory=True)
    # A result folder that is a link, and a research folder that is a link.
    (alice / "task-1" / f"{_stamp(EXPIRED)}_linked_result_x").symlink_to(protected.parent, target_is_directory=True)
    layout.person_dir("bob").mkdir(parents=True)
    layout.person_research_dir("bob").symlink_to(protected.parent, target_is_directory=True)
    # An entry of users/ that is a link is not a person folder.
    (layout.users_dir / "not-a-person").symlink_to(layout.control_dir, target_is_directory=True)

    result = _run(layout)

    assert protected.read_text(encoding="utf-8") == "keep me"
    assert not old.exists(), "planted links inside an expired result go as links"
    assert (alice / "task-1" / f"{_stamp(EXPIRED)}_linked_result_x").is_symlink()
    assert layout.person_research_dir("bob").is_symlink()
    counts = _kind(result, OutputKind.RESEARCH_RESULTS)
    assert counts.items_removed == 1
    assert counts.files_removed == 1, "links are not counted as files"
    assert counts.skipped == 2


# -- execution run and build folders --------------------------------------------------------


def test_old_run_and_build_folders_go_and_recent_ones_stay(layout: InstanceLayout) -> None:
    old_run = layout.execution_runs_dir / "run_1.abcd"
    _file(old_run / "entry.py", "print()", mtime=EXPIRED)
    _touch(old_run, EXPIRED)
    new_run = layout.execution_runs_dir / "run_2.efgh"
    _file(new_run / "entry.py", "print()", mtime=KEPT)
    _touch(new_run, KEPT)
    old_build = layout.execution_rust_builds_dir / ("a" * 64)
    _file(old_build / "main.rs", "fn main() {}", mtime=EXPIRED)
    _file(old_build / BUILD_LOCK_FILENAME, "", mtime=EXPIRED)
    _touch(old_build, EXPIRED)
    new_build = layout.execution_rust_builds_dir / ("b" * 64)
    _file(new_build / "main.rs", "fn main() {}", mtime=EXPIRED)
    _touch(new_build, KEPT)  # built again recently

    result = _run(layout)

    assert not old_run.exists() and not old_build.exists()
    assert new_run.exists() and new_build.exists()
    assert layout.execution_rust_builds_dir.is_dir()
    assert _kind(result, OutputKind.EXECUTION_RUNS).items_removed == 2


def _old_build(layout: InstanceLayout, digest: str) -> Path:
    build = layout.execution_rust_builds_dir / digest
    _file(build / BUILD_LOCK_FILENAME, "", mtime=EXPIRED)
    _file(build / "main.rs", "fn main() {}", mtime=EXPIRED)
    _file(build / "program", "old output", mtime=EXPIRED)
    _touch(build, EXPIRED)
    return build


# -- the maintenance run ------------------------------------------------------------------


# -- the record of each run and the Status page -------------------------------------------


def _lead(layout: InstanceLayout, **values):
    defaults = {
        "id": "manager_1", "named_agent_type": "TeamArchitect", "is_team_lead": True,
        "logger": logging.getLogger("test.output_retention.manager"),
        "instance_root": str(layout.root), "workspace_dir": str(layout.workspaces_dir),
        "output_retention_days": DAYS, "scratch_retention_days": 21,
        "schedule_maintenance": {"internal_improvement_review_interval_seconds": 21600},
    }
    return SimpleNamespace(**{**defaults, **values})


# -- the grace period before the first deletion ---------------------------------------------


def _grace_ended(layout: InstanceLayout) -> None:
    """A record saying retention became active more than the grace period ago."""

    started = datetime.now(timezone.utc) - timedelta(days=GRACE_DAYS + 1)
    path = layout.output_retention_record_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"active_since": started.isoformat(), "retention_days": DAYS}), encoding="utf-8")


def _every_kind(layout: InstanceLayout, store: ConversationStore) -> dict[str, Path]:
    """One expired output of each kind, plus a conversation artifact file no record names."""

    artifact = store.offload_large_text(
        conversation_id="conv_old", task_id="task_1", artifact_type="tool_output", raw_text="old output", summary_text="s"
    )
    _age_artifact(layout, artifact, EXPIRED)
    run = layout.execution_runs_dir / "run_1.abcd"
    _file(run / "entry.py", "print('run')", mtime=EXPIRED)
    _touch(run, EXPIRED)
    build = layout.execution_rust_builds_dir / ("a" * 64)
    _file(build / BUILD_LOCK_FILENAME, "", mtime=EXPIRED)
    _file(build / "main.rs", "fn main() {}", mtime=EXPIRED)
    _touch(build, EXPIRED)
    research = layout.person_research_dir("alice") / "task-1" / f"{_stamp(EXPIRED)}_web_q_0123456789ab"
    _file(research / "manifest.json", '{"research": true}')
    return {
        "tool result": _tool_result(layout, "task_old", EXPIRED),
        "artifact": Path(artifact["storage_path"]),
        "orphan": _file(layout.conversation_artifacts_dir / "conv_gone" / "orphan.txt", "orphan", mtime=EXPIRED),
        "research": research,
        "run": run,
        "build": build,
    }


def _graced(layout: InstanceLayout, store: ConversationStore, moment: float, *, days: int = DAYS):
    from custom_agents.saved_output_retention import remove_old_outputs_and_record

    return remove_old_outputs_and_record(layout, retention_days=days, conversation_records=store, now=moment, notify_grace=lambda result: None)


def _counts(result) -> dict[str, tuple[int, int, int]]:
    return {str(kind.kind): (kind.items_removed, kind.files_removed, kind.bytes_removed) for kind in result.kinds}


def test_nothing_is_deleted_during_the_grace_period_and_deletion_starts_after_it(
    layout: InstanceLayout, store: ConversationStore
) -> None:
    outputs = _every_kind(layout, store)

    first = _graced(layout, store, NOW)
    last_day = _graced(layout, store, NOW + GRACE_DAYS * SECONDS_PER_DAY - MINUTE)

    assert first.dry_run and last_day.dry_run
    assert first.deletes_from == pytest.approx(NOW + GRACE_DAYS * SECONDS_PER_DAY)
    assert all(path.exists() for path in outputs.values()), "nothing is deleted before day 7"
    assert len(_artifact_ids(layout)) == 1

    after = _graced(layout, store, NOW + GRACE_DAYS * SECONDS_PER_DAY + MINUTE)

    assert not after.dry_run and after.deletes_from is None
    assert not any(path.exists() for path in outputs.values())
    assert _artifact_ids(layout) == set()


# -- readers of a deleted conversation artifact ---------------------------------------------


def _retention(layout: InstanceLayout, days: int = DAYS):
    from custom_agents.saved_output_retention import SavedOutputRetention

    return SavedOutputRetention.for_layout(layout, days)


def _turn_with_artifacts(kept_path: Path, deleted_path: Path, *, unchanged: str = "conv_1/reworded.txt") -> dict:
    """A turn whose offloaded outputs were saved; the retention deleted one since.

    The third entry names its output the way an LLM summary may reword it,
    which no reader may call deleted.
    """

    old = datetime.fromtimestamp(time.time() - (DAYS + 30) * SECONDS_PER_DAY, timezone.utc).isoformat()
    manifest = [
        {"artifact_type": "tool_output", "storage_path": str(kept_path), "summary_text": "kept output summary",
         "created_at": old},
        {"artifact_type": "tool_output", "storage_path": str(deleted_path), "summary_text": "deleted output summary",
         "created_at": old},
        {"artifact_type": "tool_output", "storage_path": unchanged, "summary_text": "reworded output summary"},
    ]
    return {
        "turn_index": 1,
        "task_id": "task_1",
        "problem_text": "Look this up.",
        "final_answer_text": "Here it is.",
        "tool_artifact_manifest": manifest,
        "artifact_summary": manifest,
    }


@pytest.fixture
def artifact_paths(layout: InstanceLayout) -> tuple[Path, Path]:
    kept = _file(layout.conversation_artifacts_dir / "conv_1" / "task_1_artifact_kept.txt", "kept")
    deleted = layout.conversation_artifacts_dir / "conv_1" / "task_1_artifact_deleted.txt"
    return kept, deleted


# -- reference-counted artifact repository integration -------------------------------------


def test_over_500_old_protected_conversation_artifacts_do_not_stall_cleanup_and_stay_intact(
    layout: InstanceLayout, store: ConversationStore
) -> None:
    """Over 500 old protected conversation_artifacts rows are skipped in SQL without stalling the 500-row batch loop."""
    from storage.artifact_repository import REF_KIND_OBJECTIVE, create_artifact_repository

    settings = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(layout.task_database_path)}})
    art_repo = create_artifact_repository(settings)

    protected_paths: list[Path] = []
    # Seed 520 (> RECORD_BATCH=500) old protected rows + files in one fast transaction.
    now_iso = _iso(EXPIRED)
    with sqlite3.connect(layout.task_database_path) as conn:
        for i in range(520):
            p = _file(layout.conversation_artifacts_dir / "conv_prot" / f"prot_{i:04d}.txt", f"p{i}", mtime=EXPIRED)
            protected_paths.append(p)
            conn.execute(
                """
                INSERT INTO conversation_artifacts
                    (artifact_id, conversation_id, task_id, artifact_type, storage_path, summary_text, created_at)
                VALUES (?, 'conv_prot', 't_prot', 'tool_output', ?, 'protected', ?)
                """,
                (f"ca_prot_{i:04d}", str(p), now_iso),
            )
            conn.execute(
                """
                INSERT INTO artifacts (
                    artifact_id, team_id, owner_canonical_user_id, owner_agent_id,
                    source_task_id, source_conversation_id, source_tool_name, source_tool_use_id,
                    artifact_kind, storage_path, sha256, media_type, size_bytes,
                    retention_class, state, created_at_utc, updated_at_utc, metadata_json
                ) VALUES (
                    ?, 'team_ret', 'usr_alice', 'lead_1', 't_prot', 'conv_prot', '', '',
                    'conversation_artifact', ?, '', 'text/plain', 4,
                    'task', 'active', ?, ?, '{}'
                )
                """,
                (f"art_prot_{i:04d}", str(p), now_iso, now_iso),
            )
            conn.execute(
                """
                INSERT INTO artifact_references (artifact_id, ref_kind, ref_id, team_id, created_at_utc)
                VALUES (?, ?, 'lead_1::obj_live', 'team_ret', ?)
                """,
                (f"art_prot_{i:04d}", REF_KIND_OBJECTIVE, now_iso),
            )
        # Seed 3 old UNPROTECTED rows that MUST be deleted even though they sort AFTER the 520 protected rows.
        unprotected_paths: list[Path] = []
        later_expired_iso = _iso(EXPIRED + 10.0)
        for j in range(3):
            up = _file(layout.conversation_artifacts_dir / "conv_unprot" / f"old_{j}.txt", f"u{j}", mtime=EXPIRED)
            unprotected_paths.append(up)
            conn.execute(
                """
                INSERT INTO conversation_artifacts
                    (artifact_id, conversation_id, task_id, artifact_type, storage_path, summary_text, created_at)
                VALUES (?, 'conv_unprot', 't_unprot', 'tool_output', ?, 'unprotected', ?)
                """,
                (f"ca_unprot_{j}", str(up), later_expired_iso),
            )
        conn.commit()

    # Dry run counts ONLY the 3 unprotected records.
    dry = remove_old_outputs(
        layout,
        retention_days=DAYS,
        conversation_records=store,
        artifact_repository=art_repo,
        team_id="team_ret",
        now=NOW,
        dry_run=True,
    )
    assert _kind(dry, OutputKind.CONVERSATION_ARTIFACTS).items_removed == 3

    # Real run deletes ONLY the 3 unprotected rows & files, terminates cleanly, and keeps all 520 protected ones.
    res = remove_old_outputs(
        layout,
        retention_days=DAYS,
        conversation_records=store,
        artifact_repository=art_repo,
        team_id="team_ret",
        now=NOW,
    )
    conv_counts = _kind(res, OutputKind.CONVERSATION_ARTIFACTS)
    assert conv_counts.items_removed == 3
    assert not conv_counts.failed
    assert len(_artifact_ids(layout)) == 520
    assert all(p.is_file() for p in protected_paths)
    assert all(not up.exists() for up in unprotected_paths)


def test_pre_upgrade_context_epoch_cited_outputs_survive_retention_without_artifact_repo_row(
    layout: InstanceLayout, store: ConversationStore
) -> None:
    """Pre-upgrade context epochs citing untracked tool results or conversation artifacts protect them from deletion."""
    old_tool_folder = _tool_result(layout, "task_pre_upgrade", EXPIRED)
    old_manifest = old_tool_folder / "manifest.json"
    old_conv_art = store.offload_large_text(
        conversation_id="conv_pre",
        task_id="task_pre_upgrade",
        artifact_type="tool_output",
        raw_text="legacy output",
        summary_text="summary",
    )
    _age_artifact(layout, old_conv_art, EXPIRED)

    store.ensure_thread(
        conversation_id="conv_pre",
        team_id="team_ret",
        owner_canonical_user_id="usr_alice",
        owner_agent_id="lead_1",
        owner_agent_name="TeamLead",
        requester_name="Alice",
        requester_id="usr_alice",
        root_task_id="task_pre_upgrade",
    )
    store.commit_context_epoch(
        conversation_id="conv_pre",
        expected_epoch_id=None,
        through_turn_index=1,
        preserved_suffix_start_turn=2,
        summary_markdown="Pre-upgrade epoch citing old outputs",
        summary_json={"summary_markdown": "Pre-upgrade epoch"},
        rehydration_manifest=[
            {"storage_path": str(old_manifest)},
            {"storage_path": str(old_conv_art["storage_path"])},
        ],
        compactor_type="heuristic_sliding_window",
        trigger="post_turn",
        owner_canonical_user_id="usr_alice",
    )

    res = remove_old_outputs(layout, retention_days=DAYS, conversation_records=store, now=NOW)
    assert not _kind(res, OutputKind.TOOL_RESULTS).failed
    assert not _kind(res, OutputKind.CONVERSATION_ARTIFACTS).failed
    assert old_manifest.is_file()
    assert Path(old_conv_art["storage_path"]).is_file()
    assert old_conv_art["artifact_id"] in _artifact_ids(layout)


def test_artifact_repository_retention_grace_zero_days_live_objective_and_failed_unlink_retry(
    layout: InstanceLayout, store: ConversationStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ArtifactRepository sweep respects retention_days=0, 7-day grace, live Objectives, and retries failed unlinks."""
    from custom_agents import saved_output_retention as retention_mod
    from custom_agents.artifact_references import release_task_artifacts
    from custom_agents.saved_output_retention import remove_old_outputs_and_record
    from custom_messages.enums import ObjectiveHorizon
    from custom_messages.records.objectives import ObjectiveRecord, ObjectiveSuccessCriterion
    from storage.artifact_repository import (
        REF_KIND_TASK,
        RETENTION_TASK,
        STATE_ACTIVE,
        STATE_PURGED,
        STATE_SOFT_DELETED,
        create_artifact_repository,
    )
    from storage.objective_repository import create_objective_repository

    settings = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(layout.task_database_path)}})
    art_repo = create_artifact_repository(settings)
    obj_repo = create_objective_repository(settings)

    # 1. Active Objective linked to task_obj_kept; standalone task_expired has no Objective.
    obj_repo.insert_objective(
        ObjectiveRecord(
            objective_id="obj_keep",
            title="Keep report data",
            desired_outcome="Active analysis",
            why="Ongoing",
            horizon=ObjectiveHorizon.FINITE,
            owner_agent_id="lead_1",
            team_id="team_ret",
            owner_canonical_user_id="usr_alice",
            related_task_ids=["task_obj_kept"],
            success_criteria=[ObjectiveSuccessCriterion(criterion_id="c1", description="Done")],
        )
    )
    kept_folder = _tool_result(layout, "task_obj_kept", EXPIRED)
    exp_folder = _tool_result(layout, "task_expired", EXPIRED)

    a_kept = art_repo.register_artifact(
        team_id="team_ret",
        storage_path=str(kept_folder / "manifest.json"),
        owner_canonical_user_id="usr_alice",
        source_task_id="task_obj_kept",
        retention_class=RETENTION_TASK,
        initial_refs=[(REF_KIND_TASK, "task_obj_kept")],
        created_at_utc=_iso(EXPIRED),
    )
    a_exp = art_repo.register_artifact(
        team_id="team_ret",
        storage_path=str(exp_folder / "manifest.json"),
        owner_canonical_user_id="usr_alice",
        source_task_id="task_expired",
        retention_class=RETENTION_TASK,
        initial_refs=[(REF_KIND_TASK, "task_expired")],
        created_at_utc=_iso(EXPIRED),
    )
    # Archive both tasks: task_obj_kept hands off to obj_keep; task_expired becomes unreferenced.
    release_task_artifacts(art_repo, "task_obj_kept", team_id="team_ret")
    release_task_artifacts(art_repo, "task_expired", team_id="team_ret")

    # 2. retention_days=0 leaves everything active and on disk.
    remove_old_outputs(
        layout,
        retention_days=0,
        conversation_records=store,
        artifact_repository=art_repo,
        team_id="team_ret",
        now=NOW,
    )
    assert art_repo.get_artifact(a_exp.artifact_id, system_override=True).state == STATE_ACTIVE  # type: ignore[union-attr]
    assert exp_folder.is_dir() and kept_folder.is_dir()

    # 3. During the 7-day grace period, nothing is mutated or deleted.
    grace_day0 = remove_old_outputs_and_record(
        layout,
        retention_days=DAYS,
        conversation_records=store,
        artifact_repository=art_repo,
        team_id="team_ret",
        notify_grace=lambda _r: None,
        now=NOW,
    )
    assert grace_day0.dry_run is True
    assert art_repo.get_artifact(a_exp.artifact_id, system_override=True).state == STATE_ACTIVE  # type: ignore[union-attr]
    assert exp_folder.is_dir()

    # 4. After the 7-day installation grace: first active sweep soft-deletes a_exp (folder stays during soft-delete grace!),
    #    while a_kept (referenced by live Objective) remains ACTIVE!
    after_grace = NOW + GRACE_DAYS * SECONDS_PER_DAY + MINUTE
    remove_old_outputs_and_record(
        layout,
        retention_days=DAYS,
        conversation_records=store,
        artifact_repository=art_repo,
        team_id="team_ret",
        notify_grace=lambda _r: None,
        now=after_grace,
    )
    soft_row = art_repo.get_artifact(a_exp.artifact_id, include_soft_deleted=True, system_override=True)
    assert soft_row is not None and soft_row.state == STATE_SOFT_DELETED
    assert exp_folder.is_dir(), "soft-deleted artifact stays recoverable on disk during soft-delete grace"
    assert kept_folder.is_dir()

    # 5. After soft-delete grace expires, simulate a failed file unlink -> row is purged with file_removed_at_utc=None.
    after_soft_grace = after_grace + 8 * SECONDS_PER_DAY
    real_purge = retention_mod._purge_artifact_storage_path
    monkeypatch.setattr(retention_mod, "_purge_artifact_storage_path", lambda *args, **kwargs: (False, "tool_result"))
    remove_old_outputs_and_record(
        layout,
        retention_days=DAYS,
        conversation_records=store,
        artifact_repository=art_repo,
        team_id="team_ret",
        notify_grace=lambda _r: None,
        now=after_soft_grace,
    )
    purged_row = art_repo.get_artifact(a_exp.artifact_id, include_purged=True, system_override=True)
    assert purged_row is not None and purged_row.state == STATE_PURGED
    assert purged_row.file_removed_at_utc is None
    assert exp_folder.is_dir()
    assert art_repo.list_unremoved_purged_artifacts() == [(a_exp.artifact_id, str(exp_folder / "manifest.json"))]

    # 6. Restore real unlinking and run the next sweep -> crash retry removes exp_folder and confirms file_removed_at_utc!
    monkeypatch.setattr(retention_mod, "_purge_artifact_storage_path", real_purge)
    retry_res = remove_old_outputs_and_record(
        layout,
        retention_days=DAYS,
        conversation_records=store,
        artifact_repository=art_repo,
        team_id="team_ret",
        notify_grace=lambda _r: None,
        now=after_soft_grace + MINUTE,
    )
    assert not _kind(retry_res, OutputKind.TOOL_RESULTS).failed
    assert not exp_folder.exists()
    assert not exp_folder.parent.exists()
    confirmed = art_repo.get_artifact(a_exp.artifact_id, include_purged=True, system_override=True)
    assert confirmed is not None and confirmed.file_removed_at_utc is not None
    assert art_repo.list_unremoved_purged_artifacts() == []
    # Live Objective's folder is STILL intact!
    assert (kept_folder / "manifest.json").is_file()
    assert art_repo.get_artifact(a_kept.artifact_id, system_override=True).state == STATE_ACTIVE  # type: ignore[union-attr]


def test_epoch_protection_uses_single_paged_read_indexed_sql_and_matches_non_ascii_paths(
    layout: InstanceLayout, store: ConversationStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Epoch protection reads manifests once per run, uses the per-conversation index in SQL, and matches non-ASCII paths."""
    non_ascii_file = _file(
        layout.conversation_artifacts_dir / "conv_utf8" / "café_résumé.txt",
        "données",
        mtime=EXPIRED,
    )
    now_iso = _iso(EXPIRED)
    store.ensure_thread(
        conversation_id="conv_utf8",
        team_id="team_ret",
        owner_canonical_user_id="usr_alice",
        owner_agent_id="lead_1",
        owner_agent_name="TeamLead",
        requester_name="Alice",
        requester_id="usr_alice",
        root_task_id="t_utf8",
    )
    # Seed the conversation_artifacts row + a pre-upgrade ensure_ascii=True (\u00e9) epoch row + 40 other epochs.
    with sqlite3.connect(layout.task_database_path) as conn:
        conn.execute(
            """
            INSERT INTO conversation_artifacts
                (artifact_id, conversation_id, task_id, artifact_type, storage_path, summary_text, created_at)
            VALUES ('ca_utf8', 'conv_utf8', 't_utf8', 'tool_output', ?, 'non-ascii', ?)
            """,
            (str(non_ascii_file), now_iso),
        )
        # Pre-upgrade epoch serialized with ensure_ascii=True (contains \u00e9 escapes!).
        escaped_manifest = json.dumps([{"storage_path": str(non_ascii_file)}], ensure_ascii=True)
        assert "\\u00e9" in escaped_manifest
        conn.execute(
            """
            INSERT INTO conversation_context_epochs (
                context_epoch_id, conversation_id, epoch_index, owner_canonical_user_id,
                trigger, status, through_turn_index, preserved_suffix_start_turn,
                summary_json, summary_markdown, rehydration_manifest_json, created_at, updated_at
            ) VALUES (
                'ep_utf8', 'conv_utf8', 1, 'usr_alice',
                'post_turn', 'active', 1, 2,
                '{}', 'summary', ?, ?, ?
            )
            """,
            (escaped_manifest, now_iso, now_iso),
        )
        for idx in range(40):
            cid = f"conv_other_{idx}"
            conn.execute(
                """
                INSERT INTO conversation_context_epochs (
                    context_epoch_id, conversation_id, epoch_index, owner_canonical_user_id,
                    trigger, status, through_turn_index, preserved_suffix_start_turn,
                    summary_json, summary_markdown, rehydration_manifest_json, created_at, updated_at
                ) VALUES (
                    ?, ?, 1, 'usr_alice',
                    'post_turn', 'active', 1, 2,
                    '{}', 'summary', '[]', ?, ?
                )
                """,
                (f"ep_other_{idx}", cid, now_iso, now_iso),
            )
        conn.commit()

        # Verify SQLite EXPLAIN QUERY PLAN uses the per-conversation index rather than scanning all epochs.
        plan_rows = conn.execute(
            """
            EXPLAIN QUERY PLAN
            SELECT artifact_id FROM conversation_artifacts
            WHERE created_at < ?
              AND NOT EXISTS (
                  SELECT 1 FROM conversation_context_epochs e
                  WHERE e.conversation_id = conversation_artifacts.conversation_id
                    AND COALESCE(conversation_artifacts.storage_path, '') != ''
                    AND instr(COALESCE(e.rehydration_manifest_json, ''), '"' || conversation_artifacts.storage_path || '"') > 0
              )
            ORDER BY created_at LIMIT 500
            """,
            (_iso(NOW),),
        ).fetchall()
        plan_text = " ".join(str(r) for r in plan_rows)
        assert "SEARCH e USING INDEX" in plan_text
        assert "(conversation_id=?)" in plan_text
        assert "SCAN e" not in plan_text

    # Spy on list_context_epoch_cited_paths: must be called ONCE per run (never per path!).
    call_count = 0
    real_list = store.list_context_epoch_cited_paths

    def _spy_list(*, batch_size: int = 500) -> set[str]:
        nonlocal call_count
        call_count += 1
        return real_list(batch_size=batch_size)

    monkeypatch.setattr(store, "list_context_epoch_cited_paths", _spy_list)

    # Also seed 10 extra old files in conversation_artifacts_dir to ensure per-path walk never calls DB again.
    extra_old = [
        _file(layout.conversation_artifacts_dir / "conv_extra" / f"f_{i}.txt", "old", mtime=EXPIRED)
        for i in range(10)
    ]

    res = remove_old_outputs(layout, retention_days=DAYS, conversation_records=store, now=NOW)
    assert call_count == 1
    assert not _kind(res, OutputKind.CONVERSATION_ARTIFACTS).failed
    assert non_ascii_file.is_file(), "non-ASCII pre-upgrade epoch-cited file must survive"
    assert "ca_utf8" in _artifact_ids(layout), "non-ASCII pre-upgrade epoch-cited SQL row must survive"
    assert all(not f.exists() for f in extra_old)


def test_grace_dry_run_and_real_run_report_tracked_artifact_counts_and_keep_in_use_separately(
    layout: InstanceLayout, store: ConversationStore
) -> None:
    """Grace dry-run notices count tracked artifacts to be deleted, real runs report soft-deletes, and protected entries stay out of skipped."""
    from custom_agents.saved_output_retention import grace_notice, remove_old_outputs_and_record
    from storage.artifact_repository import (
        REF_KIND_OBJECTIVE,
        RETENTION_TASK,
        STATE_ACTIVE,
        STATE_SOFT_DELETED,
        create_artifact_repository,
    )

    settings = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(layout.task_database_path)}})
    art_repo = create_artifact_repository(settings)

    # 3 expired unreferenced tracked tool results + 1 expired live-referenced tool result.
    exp_ids: list[str] = []
    for i in range(3):
        folder = _tool_result(layout, f"task_exp_{i}", EXPIRED)
        row = art_repo.register_artifact(
            team_id="team_ret",
            storage_path=str(folder / "manifest.json"),
            owner_canonical_user_id="usr_alice",
            source_task_id=f"task_exp_{i}",
            artifact_kind="tool_result",
            size_bytes=512,
            retention_class=RETENTION_TASK,
            created_at_utc=_iso(EXPIRED),
        )
        exp_ids.append(row.artifact_id)

    live_folder = _tool_result(layout, "task_live_ref", EXPIRED)
    with art_repo._write() as conn:
        has_objectives = (
            conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='objectives'"
            ).fetchone()
            is not None
        )
        if has_objectives:
            obj_cols = {
                r[1] for r in conn.execute("PRAGMA table_info(objectives)").fetchall()
            }
            if "objective_record_id" in obj_cols:
                conn.execute(
                    "INSERT OR REPLACE INTO objectives "
                    "(objective_record_id, objective_id, team_id, owner_agent_id, title, status, horizon, priority, objective_data, created_at, updated_at) "
                    "VALUES ('lead_1::obj_live', 'obj_live', 'team_ret', 'lead_1', 'Live Obj', 'active', 'short', 'medium', '{}', ?, ?)",
                    (_iso(EXPIRED), _iso(EXPIRED)),
                )
    live_row = art_repo.register_artifact(
        team_id="team_ret",
        storage_path=str(live_folder / "manifest.json"),
        owner_canonical_user_id="usr_alice",
        source_task_id="task_live_ref",
        artifact_kind="tool_result",
        size_bytes=1024,
        retention_class=RETENTION_TASK,
        initial_refs=[(REF_KIND_OBJECTIVE, "lead_1::obj_live")],
        created_at_utc=_iso(EXPIRED),
    )

    notices: list[tuple[str, str]] = []
    dry = remove_old_outputs_and_record(
        layout,
        retention_days=DAYS,
        conversation_records=store,
        artifact_repository=art_repo,
        team_id="team_ret",
        notify_grace=lambda res: notices.append(grace_notice(res)),
        now=NOW,
    )
    assert dry.dry_run is True
    assert dry.items == 3
    assert dry.bytes == 3 * 512
    assert len(notices) == 1
    assert "3 items" in notices[0][1]
    assert _kind(dry, OutputKind.TOOL_RESULTS).skipped == 0
    assert _kind(dry, OutputKind.TOOL_RESULTS).protected_kept == 1
    # Nothing mutated during dry run.
    for aid in exp_ids:
        assert art_repo.get_artifact(aid, system_override=True).state == STATE_ACTIVE  # type: ignore[union-attr]

    # After 7-day grace: real run marks the 3 expired outputs for recoverable deletion and reports it clearly.
    after = remove_old_outputs_and_record(
        layout,
        retention_days=DAYS,
        conversation_records=store,
        artifact_repository=art_repo,
        team_id="team_ret",
        notify_grace=lambda _res: None,
        now=NOW + GRACE_DAYS * SECONDS_PER_DAY + MINUTE,
    )
    assert after.dry_run is False
    assert after.soft_deleted_items == 3
    assert after.soft_delete_recoverable_until is not None
    assert _kind(after, OutputKind.TOOL_RESULTS).protected_kept == 1
    sentence = after.instruction_sentence()
    assert "marked 3 expired outputs for deletion, recoverable until" in sentence
    assert "kept 1 older entry in place because they are still in use" in sentence
    assert "left 0 entries in place" in sentence
    for aid in exp_ids:
        row = art_repo.get_artifact(aid, include_soft_deleted=True, system_override=True)
        assert row is not None and row.state == STATE_SOFT_DELETED
    assert art_repo.get_artifact(live_row.artifact_id, system_override=True).state == STATE_ACTIVE  # type: ignore[union-attr]


def test_large_non_ascii_exclude_paths_and_uncapped_dry_run_and_conv_purge_item_count(
    tmp_path: Path,
) -> None:
    """Over 33,000 non-ASCII excluded paths never hit SQLite variable limits; dry run counts >500; purged conv artifacts count items."""
    from storage.artifact_repository import (
        RETENTION_SESSION,
        RETENTION_TASK,
        create_artifact_repository,
    )

    non_ascii_root = tmp_path / "josé_instance"
    layout = InstanceLayout.at(non_ascii_root)
    layout.ensure_directories()
    store = ConversationStore(
        db_path=str(layout.task_database_path),
        artifacts_dir=layout.conversation_artifacts_dir,
    )
    settings = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(layout.task_database_path)}})
    art_repo = create_artifact_repository(settings)

    # 1. Seed 1 kept non-ASCII row and 1 expired unprotected row, then pass 33,500 non-ASCII exclude_paths (> SQLite's 32,766 limit!).
    kept_file = _file(layout.conversation_artifacts_dir / "conv_1" / "café_kept.txt", "kept", mtime=EXPIRED)
    del_file = _file(layout.conversation_artifacts_dir / "conv_1" / "café_del.txt", "del", mtime=EXPIRED)
    with sqlite3.connect(layout.task_database_path) as conn:
        conn.execute(
            """
            INSERT INTO conversation_artifacts
                (artifact_id, conversation_id, task_id, artifact_type, storage_path, summary_text, created_at)
            VALUES ('ca_kept', 'conv_1', 't1', 'tool_output', ?, 'k', ?),
                   ('ca_del', 'conv_1', 't2', 'tool_output', ?, 'd', ?)
            """,
            (str(kept_file), _iso(EXPIRED), str(del_file), _iso(EXPIRED + 1.0)),
        )
        conn.commit()
    huge_excludes = {f"{non_ascii_root}/fake/path_{i}.txt" for i in range(33_500)}
    huge_excludes.add(str(kept_file))
    assert store.count_artifacts_created_before(_iso(NOW), exclude_paths=huge_excludes) == 1
    assert store.list_artifact_paths_created_before(_iso(NOW), after_path="", limit=10, exclude_paths=huge_excludes) == (
        str(del_file),
    )
    assert store.delete_artifacts_created_before(_iso(NOW), limit=10, exclude_paths=huge_excludes) == (str(del_file),)
    assert _artifact_ids(layout) == {"ca_kept"}

    # 2. Dry run counts ALL >500 expired tracked artifacts (not capped at 500!).
    now_iso = _iso(EXPIRED)
    with sqlite3.connect(layout.task_database_path) as conn:
        for i in range(525):
            conn.execute(
                """
                INSERT INTO artifacts (
                    artifact_id, team_id, owner_canonical_user_id, owner_agent_id,
                    source_task_id, source_conversation_id, source_tool_name, source_tool_use_id,
                    artifact_kind, storage_path, sha256, media_type, size_bytes,
                    retention_class, state, created_at_utc, updated_at_utc, metadata_json
                ) VALUES (
                    ?, 'team_ret', 'usr_alice', 'lead_1', 't_bulk', 'c_bulk', '', '',
                    'tool_result', ?, '', 'application/json', 100,
                    ?, 'active', ?, ?, '{}'
                )
                """,
                (f"art_bulk_{i:04d}", str(layout.tool_results_dir / f"bulk_{i}" / "manifest.json"), RETENTION_TASK, now_iso, now_iso),
            )
        conn.commit()
    dry = remove_old_outputs(
        layout,
        retention_days=DAYS,
        conversation_records=store,
        artifact_repository=art_repo,
        team_id="team_ret",
        now=NOW,
        dry_run=True,
    )
    assert _kind(dry, OutputKind.TOOL_RESULTS).items_removed == 525
    assert _kind(dry, OutputKind.TOOL_RESULTS).bytes_removed == 525 * 100

    # Clean up step-1 fixture rows/files so step 3 isolates the session-class tracked conversation artifact.
    with sqlite3.connect(layout.task_database_path) as conn:
        conn.execute("DELETE FROM conversation_artifacts")
        conn.commit()
    for p in (kept_file, del_file):
        if p.exists():
            p.unlink()

    # 3. Purged conversation_artifact (e.g. session class expired at day 15 < 90-day output_retention_days)
    #    increments items_removed == 1 alongside files_removed == 1.
    recent_session_ts = NOW - 15 * SECONDS_PER_DAY
    sess_file = _file(layout.conversation_artifacts_dir / "conv_sess" / "sess.txt", "session text", mtime=recent_session_ts)
    sess_art = art_repo.register_artifact(
        team_id="team_ret",
        storage_path=str(sess_file),
        owner_canonical_user_id="usr_alice",
        source_conversation_id="conv_sess",
        artifact_kind="conversation_artifact",
        size_bytes=len("session text"),
        retention_class=RETENTION_SESSION,
        created_at_utc=_iso(recent_session_ts),
    )
    # Soft-delete at day 15, then purge after 7-day soft-delete grace.
    art_repo.soft_delete_artifact(
        sess_art.artifact_id,
        team_id="team_ret",
        verified_person_id="usr_alice",
        now_utc=_iso(NOW - 8 * SECONDS_PER_DAY),
    )
    purge_res = remove_old_outputs(
        layout,
        retention_days=DAYS,
        conversation_records=store,
        artifact_repository=art_repo,
        team_id="team_ret",
        now=NOW,
    )
    conv_counts = _kind(purge_res, OutputKind.CONVERSATION_ARTIFACTS)
    assert conv_counts.items_removed == 1
    assert conv_counts.files_removed == 1
    assert not sess_file.exists()


def test_conversation_offload_registers_conversation_artifact_kind_and_reports_under_conversation_artifacts(
    layout: InstanceLayout, store: ConversationStore
) -> None:
    """offload_large_text uses artifact_kind='conversation_artifact' and legacy 'tool_output' rows also report under CONVERSATION_ARTIFACTS."""
    from storage.artifact_repository import RETENTION_TASK, create_artifact_repository

    settings = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(layout.task_database_path)}})
    art_repo = create_artifact_repository(settings)
    store.ensure_thread(
        conversation_id="conv_kind_check",
        team_id="team_ret",
        owner_canonical_user_id="usr_alice",
        owner_agent_id="lead_1",
        owner_agent_name="TeamLead",
        requester_name="Alice",
        requester_id="usr_alice",
        root_task_id="t_kind_1",
    )
    offloaded = store.offload_large_text(
        conversation_id="conv_kind_check",
        task_id="t_kind_1",
        artifact_type="tool_output",
        raw_text="conversation offload payload" * 10,
        summary_text="summary",
    )
    tracked = art_repo.get_artifact_by_path(
        offloaded["storage_path"], team_id="team_ret", verified_person_id="usr_alice"
    )
    assert tracked is not None
    assert tracked.artifact_kind == "conversation_artifact"
    assert tracked.metadata.get("artifact_type") == "tool_output"

    # Also seed a legacy tracked row with artifact_kind='tool_output' and backdate both past retention.
    legacy_file = _file(layout.conversation_artifacts_dir / "conv_legacy" / "legacy.txt", "legacy payload", mtime=EXPIRED)
    legacy_art = art_repo.register_artifact(
        team_id="team_ret",
        storage_path=str(legacy_file),
        owner_canonical_user_id="usr_alice",
        source_conversation_id="conv_legacy",
        artifact_kind="tool_output",
        size_bytes=len("legacy payload"),
        retention_class=RETENTION_TASK,
        created_at_utc=_iso(EXPIRED),
    )
    # Release task ref and backdate tracked row so both are eligible for sweep.
    art_repo.release_all_references_for_target(ref_kind="task", ref_id="t_kind_1")
    with sqlite3.connect(layout.task_database_path) as conn:
        conn.execute(
            "UPDATE artifacts SET created_at_utc = ? WHERE artifact_id = ?",
            (_iso(EXPIRED), tracked.artifact_id),
        )
        conn.commit()
    assert legacy_art.artifact_kind == "tool_output"

    dry = remove_old_outputs(
        layout,
        retention_days=DAYS,
        conversation_records=store,
        artifact_repository=art_repo,
        team_id="team_ret",
        now=NOW,
        dry_run=True,
    )
    assert _kind(dry, OutputKind.CONVERSATION_ARTIFACTS).items_removed == 2
    assert _kind(dry, OutputKind.TOOL_RESULTS).items_removed == 0

    real = remove_old_outputs(
        layout,
        retention_days=DAYS,
        conversation_records=store,
        artifact_repository=art_repo,
        team_id="team_ret",
        now=NOW,
        dry_run=False,
    )
    assert _kind(real, OutputKind.CONVERSATION_ARTIFACTS).soft_deleted_items == 2
    assert _kind(real, OutputKind.TOOL_RESULTS).soft_deleted_items == 0


def test_remove_converted_document_cache_removes_digest_without_following_links(tmp_path: Path) -> None:
    from old_file_cleanup import remove_converted_document_cache

    cache_root = tmp_path / "converted_documents"
    digest = "a" * 64
    other_digest = "b" * 64

    # Missing root or missing digest succeeds cleanly.
    assert remove_converted_document_cache(cache_root, digest) is True

    # Removes the target digest folder and leaves sibling digests untouched.
    target_file = _file(cache_root / digest / "v1.md", "converted text")
    sibling_file = _file(cache_root / other_digest / "v1.md", "keep me")
    assert remove_converted_document_cache(cache_root, digest.upper()) is True
    assert not target_file.parent.exists()
    assert sibling_file.read_text(encoding="utf-8") == "keep me"

    # Never follows a symlink planted in place of a digest folder.
    outside = tmp_path / "outside"
    outside_file = _file(outside / "secret.txt", "do not delete")
    os.symlink(outside, cache_root / digest)
    assert remove_converted_document_cache(cache_root, digest) is False
    assert outside_file.read_text(encoding="utf-8") == "do not delete"

    # Rejects invalid or traversal digests.
    for bad in ("", "../outside", "z" * 64, "a" * 63):
        with pytest.raises(ValueError, match="Invalid SHA-256 hex digest"):
            remove_converted_document_cache(cache_root, bad)


def test_converted_document_cache_retention_uses_fixed_max_age_including_zero_days(
    layout: InstanceLayout, store: ConversationStore
) -> None:
    """Converted document caches expire after 7 days even when output_retention_days is 90 or 0."""

    from old_file_cleanup import CONVERTED_DOCUMENTS_MAX_AGE_DAYS

    old_8d = NOW - (CONVERTED_DOCUMENTS_MAX_AGE_DAYS + 1) * SECONDS_PER_DAY
    recent_2d = NOW - 2 * SECONDS_PER_DAY
    mid_4d = NOW - 4 * SECONDS_PER_DAY

    expired_cache = _file(layout.converted_documents_dir / ("a" * 64) / "v1.md", "old markdown", mtime=old_8d)
    recent_cache = _file(layout.converted_documents_dir / ("b" * 64) / "v1.md", "fresh markdown", mtime=recent_2d)
    mid_cache = _file(layout.converted_documents_dir / ("c" * 64) / "v1.md", "mid markdown", mtime=mid_4d)
    outside = layout.root / "outside_secret.txt"
    outside.write_text("keep", encoding="utf-8")
    os.symlink(outside, layout.converted_documents_dir / "link_outside.md")

    # With 90-day retention, converted documents older than 7 days are still removed.
    res_90 = remove_old_outputs(layout, retention_days=90, conversation_records=store, now=NOW)
    assert not expired_cache.exists() and not expired_cache.parent.exists()
    assert recent_cache.is_file()
    assert mid_cache.is_file()
    assert outside.read_text(encoding="utf-8") == "keep"
    conv_counts = _kind(res_90, OutputKind.CONVERTED_DOCUMENTS)
    assert conv_counts.items_removed == 1
    assert conv_counts.files_removed == 1
    assert conv_counts.skipped >= 1

    # With retention_days=3 (< 7), 4-day-old cache expires while 2-day-old stays.
    res_3 = remove_old_outputs(layout, retention_days=3, conversation_records=store, now=NOW)
    assert not mid_cache.exists() and not mid_cache.parent.exists()
    assert recent_cache.is_file()
    assert _kind(res_3, OutputKind.CONVERTED_DOCUMENTS).items_removed == 1

    # With retention_days=0, other kinds are kept, but converted caches older than 7 days still expire.
    kept_tool_result = _tool_result(layout, "task_keep", EXPIRED)
    old_when_zero = _file(layout.converted_documents_dir / ("d" * 64) / "v1.md", "stale", mtime=old_8d)
    res_0 = remove_old_outputs(layout, retention_days=0, conversation_records=store, now=NOW)
    assert kept_tool_result.exists()
    assert res_0.kinds == []
    assert not old_when_zero.exists() and not old_when_zero.parent.exists()
    assert recent_cache.is_file()


def test_grace_week_deletes_expired_converted_documents_and_excludes_them_from_notice(
    layout: InstanceLayout, store: ConversationStore
) -> None:
    """During the 7-day grace week, expired converted caches are deleted right away while old tool results stay."""

    from custom_agents.saved_output_retention import grace_notice, remove_old_outputs_and_record
    from old_file_cleanup import CONVERTED_DOCUMENTS_MAX_AGE_DAYS

    old_8d = NOW - (CONVERTED_DOCUMENTS_MAX_AGE_DAYS + 1) * SECONDS_PER_DAY
    expired_cache = _file(layout.converted_documents_dir / ("e" * 64) / "v1.md", "stale cache", mtime=old_8d)
    fresh_cache = _file(
        layout.converted_documents_dir / ("f" * 64) / "v1.md",
        "fresh cache",
        mtime=NOW - 2 * SECONDS_PER_DAY,
    )
    old_tool_result = _tool_result(layout, "task_grace_keep", EXPIRED)

    notices: list[tuple[str, str]] = []
    res = remove_old_outputs_and_record(
        layout,
        retention_days=90,
        conversation_records=store,
        now=NOW,
        notify_grace=lambda r: notices.append(grace_notice(r)),
    )

    assert res.dry_run is True
    assert not expired_cache.exists() and not expired_cache.parent.exists()
    assert fresh_cache.is_file()
    assert old_tool_result.exists()
    assert all(kind.kind != OutputKind.CONVERTED_DOCUMENTS for kind in res.kinds)
    assert len(notices) == 1
    _title, summary = notices[0]
    assert "about 1 items" in summary
    assert "converted document caches" not in summary


def test_converted_document_cleanup_failure_prevents_advancing_last_success_at_in_grace_and_zero_mode(
    layout: InstanceLayout, store: ConversationStore
) -> None:
    """A converted_documents prune failure must never advance last_success_at in dry-run or retention_days=0."""

    from custom_agents.saved_output_retention import grace_notice, read_run_record, remove_old_outputs_and_record
    from old_file_cleanup import CONVERTED_DOCUMENTS_MAX_AGE_DAYS

    old_8d = NOW - (CONVERTED_DOCUMENTS_MAX_AGE_DAYS + 1) * SECONDS_PER_DAY
    blocked_dir = layout.converted_documents_dir / ("a" * 64)
    blocked_file = _file(blocked_dir / "v1.md", "cannot remove", mtime=old_8d)
    # Remove write+execute permission on the cache subfolder so unlink/open fails for non-root.
    os.chmod(blocked_dir, 0o000)
    try:
        # 1. With retention_days=0, last_success_at must remain None on cleanup failure.
        res_0 = remove_old_outputs_and_record(
            layout,
            retention_days=0,
            conversation_records=store,
            now=NOW,
            notify_grace=lambda _r: None,
        )
        assert res_0.converted_documents_failed is True
        record_0 = read_run_record(layout.output_retention_record_path)
        assert record_0["last_success_at"] is None

        # 2. During the 7-day grace week (dry_run=True), grace notice still omits converted_documents
        #    AND last_success_at must still not advance!
        _tool_result(layout, "task_grace_fail", EXPIRED)
        notices: list[tuple[str, str]] = []
        res_grace = remove_old_outputs_and_record(
            layout,
            retention_days=90,
            conversation_records=store,
            now=NOW + 60,
            notify_grace=lambda r: notices.append(grace_notice(r)),
        )
        assert res_grace.dry_run is True
        assert res_grace.converted_documents_failed is True
        assert all(kind.kind != OutputKind.CONVERTED_DOCUMENTS for kind in res_grace.kinds)
        assert len(notices) == 1
        assert "converted document caches" not in notices[0][1]
        record_grace = read_run_record(layout.output_retention_record_path)
        assert record_grace["last_success_at"] is None
    finally:
        os.chmod(blocked_dir, 0o700)

    # 3. Once permissions are restored, cleanup deletes the expired entry and advances last_success_at.
    res_ok = remove_old_outputs_and_record(
        layout,
        retention_days=90,
        conversation_records=store,
        now=NOW + 120,
        notify_grace=lambda _r: None,
    )
    assert res_ok.converted_documents_failed is False
    assert not blocked_file.exists()
    record_ok = read_run_record(layout.output_retention_record_path)
    assert record_ok["last_success_at"] is not None


def test_note_trusted_cleanups_at_start_sweeps_expired_converted_cache_when_maintenance_off(
    layout: InstanceLayout,
) -> None:
    """Manager startup sweeps expired converted-document caches and abandoned staging even with maintenance off."""

    import logging
    import shutil
    from types import SimpleNamespace

    from custom_agents.internal_improvement_runtime import note_trusted_cleanups_at_start
    from old_file_cleanup import (
        CONVERSION_STAGING_LOCK_FILENAME,
        CONVERSION_STAGING_PREFIX,
        CONVERTED_DOCUMENTS_MAX_AGE_DAYS,
        converted_documents_staging_dir,
        ensure_private_staging_dir,
    )

    now_ts = time.time()
    expired_cache = _file(
        layout.converted_documents_dir / ("c" * 64) / "v1.md",
        "expired startup cache",
        mtime=now_ts - (CONVERTED_DOCUMENTS_MAX_AGE_DAYS + 2) * SECONDS_PER_DAY,
    )
    fresh_cache = _file(
        layout.converted_documents_dir / ("d" * 64) / "v1.md",
        "fresh startup cache",
        mtime=now_ts - 1 * SECONDS_PER_DAY,
    )
    staging_root = ensure_private_staging_dir(
        converted_documents_staging_dir(layout.converted_documents_dir)
    )
    abandoned = staging_root / f"{CONVERSION_STAGING_PREFIX}abandoned_startup"
    (abandoned / "in").mkdir(parents=True, exist_ok=True)
    (abandoned / "in" / "document.pdf").write_bytes(b"stale-staging")
    (abandoned / CONVERSION_STAGING_LOCK_FILENAME).write_text("999999\n", encoding="utf-8")

    lead = SimpleNamespace(
        id="agent_lead",
        team_id="team-1",
        instance_root=str(layout.root),
        workspace_dir=str(layout.workspaces_dir),
        scratch_retention_days=0,
        output_retention_days=0,
        row_retention={},
        schedule_maintenance={"internal_improvement_review_interval_seconds": 0},
        logger=logging.getLogger("test.startup_converted_sweep"),
    )

    try:
        note_trusted_cleanups_at_start(lead)
        assert not expired_cache.exists() and not expired_cache.parent.exists()
        assert fresh_cache.is_file()
        assert not abandoned.exists()
    finally:
        shutil.rmtree(staging_root, ignore_errors=True)
