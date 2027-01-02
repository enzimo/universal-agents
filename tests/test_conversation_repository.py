import logging
import sqlite3
from pathlib import Path

import pytest

from custom_agents.conversation_store import ConversationStore
from storage.config import resolve_storage_settings
from storage.conversation_repository import create_conversation_repository


def test_conversation_repository_roundtrips_threads_turns_and_delivery(tmp_path: Path) -> None:
    settings = resolve_storage_settings(
        {"backend": "sqlite", "sqlite": {"path": "runtime/task_history.db"}},
        base_dir=str(tmp_path),
    )
    repo = create_conversation_repository(settings, logger=logging.getLogger("test"), artifacts_dir=tmp_path / "conversation_artifacts")

    thread = repo.ensure_thread(
        conversation_id="conversation_id_test",
        team_id="team_1",
        owner_agent_id="agent_1",
        owner_agent_name="Agent 1",
        requester_name="user_1",
        requester_id="user_1",
        root_task_id="task_1",
        subject_preview="First request",
    )
    turn = repo.append_turn(
        conversation_id="conversation_id_test",
        task_id="task_1",
        followup_to_task_id=None,
        owner_agent_id="agent_1",
        requester_name="user_1",
        requester_id="user_1",
        correlation_id="corr_1",
        problem_text="Do the first thing",
        requester_type="user_req",
        gateway_context={
            "gateway_instance_name": "test_gateway",
            "canonical_user_id": "canonical_user_1",
            "delivery_mode": "interactive",
        },
        task_status="accepted",
    )
    repo.append_clarification(task_id="task_1", message="Need one more detail.")
    completed = repo.update_turn_completion(
        task_id="task_1",
        task_status="completed",
        final_answer_text="Done.",
        turn_summary_text="Finished the first thing.",
        user_request_summary="Do the first thing.",
        assistant_response_summary="Done.",
        context_summary_text="The first thing was completed.",
        artifact_summary=[{"artifact_type": "note", "summary_text": "No artifacts needed."}],
        summary_generator="heuristic",
        execution_history_text="accepted -> completed",
    )
    delivered = repo.update_turn_delivery(
        conversation_id="conversation_id_test",
        correlation_id="corr_1",
        delivery_state="delivered",
        delivery_via="immediate",
        delivered_at="2026-04-05T01:00:00+00:00",
    )

    assert thread["conversation_id"] == "conversation_id_test"
    assert turn["turn_index"] == 1
    assert turn["gateway_context"]["canonical_user_id"] == "canonical_user_1"
    assert completed is not None
    assert completed["gateway_context"]["canonical_user_id"] == "canonical_user_1"
    assert completed["final_answer_text"] == "Done."
    assert completed["user_request_summary"] == "Do the first thing."
    assert completed["assistant_response_summary"] == "Done."
    assert completed["context_summary_text"] == "The first thing was completed."
    assert completed["artifact_summary"][0]["artifact_type"] == "note"
    assert completed["summary_generator"] == "heuristic"
    assert completed["summary_generated_at"]
    assert delivered is not None
    assert delivered["delivery_state"] == "delivered"
    assert repo.get_latest_task_link("conversation_id_test") is not None
    assert repo.get_thread("conversation_id_test")["status"] == "completed"
    assert len(repo.get_conversation_turns(conversation_id="conversation_id_test")) == 1


def test_conversation_repository_filters_turns_by_created_at(tmp_path: Path) -> None:
    settings = resolve_storage_settings(
        {"backend": "sqlite", "sqlite": {"path": "runtime/task_history.db"}},
        base_dir=str(tmp_path),
    )
    repo = create_conversation_repository(settings, logger=logging.getLogger("test"), artifacts_dir=tmp_path / "conversation_artifacts")

    repo.ensure_thread(
        conversation_id="conversation_id_range",
        team_id="team_1",
        owner_agent_id="agent_1",
        owner_agent_name="Agent 1",
        requester_name="user_1",
        requester_id="user_1",
        root_task_id="task_1",
        subject_preview="Ranged request",
    )
    repo.append_turn(
        conversation_id="conversation_id_range",
        task_id="task_1",
        followup_to_task_id=None,
        owner_agent_id="agent_1",
        requester_name="user_1",
        requester_id="user_1",
        correlation_id="corr_1",
        problem_text="First request",
        requester_type="user_req",
        task_status="accepted",
    )
    repo.append_turn(
        conversation_id="conversation_id_range",
        task_id="task_2",
        followup_to_task_id="task_1",
        owner_agent_id="agent_1",
        requester_name="user_1",
        requester_id="user_1",
        correlation_id="corr_2",
        problem_text="Second request",
        requester_type="user_req",
        task_status="accepted",
    )

    db_path = Path(settings.sqlite_path)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "UPDATE conversation_task_links SET created_at = ?, updated_at = ? WHERE task_id = ?",
            ("2026-04-01T08:00:00+00:00", "2026-04-01T08:00:00+00:00", "task_1"),
        )
        conn.execute(
            "UPDATE conversation_task_links SET created_at = ?, updated_at = ? WHERE task_id = ?",
            ("2026-04-02T08:00:00+00:00", "2026-04-02T08:00:00+00:00", "task_2"),
        )
        conn.commit()

    filtered = repo.get_conversation_turns(
        conversation_id="conversation_id_range",
        created_after="2026-04-02",
        created_before="2026-04-03",
    )

    assert [row["task_id"] for row in filtered] == ["task_2"]


def test_long_texts_go_to_the_instance_layouts_folder_not_beside_the_database(tmp_path: Path) -> None:
    """The folder comes from InstanceLayout for every backend; nothing guesses it from a path."""

    from ua_kernel.instance_layout import InstanceLayout

    layout = InstanceLayout.at(tmp_path / "instance")
    settings = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / "elsewhere" / "task.db")}})
    repo = create_conversation_repository(
        settings, logger=logging.getLogger("test"), artifacts_dir=layout.conversation_artifacts_dir
    )

    stored = repo.offload_large_text(
        conversation_id="conversation_long", task_id="task_1", artifact_type="tool_result",
        raw_text="x" * 10_000, summary_text="A long result.",
    )

    assert layout.conversation_artifacts_dir == tmp_path / "instance" / "dbs" / "conversation_artifacts"
    assert Path(stored["storage_path"]).parent == layout.conversation_artifacts_dir / "conversation_long"
    assert not (tmp_path / "elsewhere" / "conversation_artifacts").exists()


def _sqlite_repo(tmp_path: Path):
    settings = resolve_storage_settings(
        {"backend": "sqlite", "sqlite": {"path": "runtime/task_history.db"}},
        base_dir=str(tmp_path),
    )
    return (
        create_conversation_repository(
            settings,
            logger=logging.getLogger("test"),
            artifacts_dir=Path(settings.sqlite_path or ".").parent / "conversation_artifacts",
        ),
        Path(settings.sqlite_path or ""),
    )


def test_get_recent_turns_filters_after_turn_index_in_sql_with_index(tmp_path: Path) -> None:
    repo, db_path = _sqlite_repo(tmp_path)
    repo.ensure_thread(
        conversation_id="conv_after_index",
        team_id="team_1",
        owner_agent_id="agent_1",
        owner_agent_name="Agent 1",
        requester_name="exampleuser",
        requester_id="user_1",
        root_task_id="task_1",
    )
    for index in range(1, 11):
        is_pending_timer = index == 8
        repo.append_turn(
            conversation_id="conv_after_index",
            task_id=f"task_{index}",
            followup_to_task_id=f"task_{index - 1}" if index > 1 else None,
            owner_agent_id="agent_1",
            requester_name="exampleuser",
            requester_id="user_1",
            correlation_id=f"corr_{index}",
            problem_text=f"Turn {index}",
            requester_type="timer_req" if is_pending_timer else "user_req",
            delivery_state="pending_gateway" if is_pending_timer else "not_applicable",
            task_status="completed",
        )

    after_five = repo.get_recent_turns(
        "conv_after_index",
        include_pending_delivery=False,
        after_turn_index=5,
    )
    assert [turn["turn_index"] for turn in after_five] == [6, 7, 9, 10]

    limited = repo.get_recent_turns(
        "conv_after_index",
        limit=2,
        include_pending_delivery=False,
        after_turn_index=5,
    )
    assert [turn["turn_index"] for turn in limited] == [9, 10]

    after_all = repo.get_recent_turns(
        "conv_after_index",
        include_pending_delivery=False,
        after_turn_index=10,
    )
    assert after_all == []

    with sqlite3.connect(db_path) as conn:
        plan_rows = conn.execute(
            "EXPLAIN QUERY PLAN "
            "SELECT task_id FROM conversation_task_links "
            "WHERE conversation_id = ? AND turn_index > ? "
            "ORDER BY turn_index ASC",
            ("conv_after_index", 5),
        ).fetchall()
    plan_text = " ".join(str(row[-1]) for row in plan_rows)
    assert "idx_conversation_task_links_conversation_turn" in plan_text


def test_create_context_epoch_caps_rows_to_newest_20_per_conversation(tmp_path: Path) -> None:
    from storage.conversation_repository import MAX_CONTEXT_EPOCHS_PER_CONVERSATION

    assert MAX_CONTEXT_EPOCHS_PER_CONVERSATION == 20
    repo, db_path = _sqlite_repo(tmp_path)
    for conv_id in ("conv_cap_a", "conv_cap_b"):
        repo.ensure_thread(
            conversation_id=conv_id,
            team_id="team_1",
            owner_agent_id="agent_1",
            owner_agent_name="Agent 1",
            requester_name="exampleuser",
            requester_id="user_1",
            root_task_id=f"{conv_id}_task_1",
        )

    for index in range(1, 31):
        repo.commit_context_epoch(
            conversation_id="conv_cap_a",
            trigger="post_turn",
            through_turn_index=index,
            preserved_suffix_start_turn=index + 1,
            summary_json={"delta_version": 1, "added": {"goals": [f"Goal {index}"]}},
            summary_markdown=f"Summary {index}",
        )
    repo.commit_context_epoch(
        conversation_id="conv_cap_b",
        trigger="post_turn",
        through_turn_index=1,
        preserved_suffix_start_turn=2,
        summary_json={"delta_version": 1},
        summary_markdown="Other thread summary",
    )

    with sqlite3.connect(db_path) as conn:
        count_a = conn.execute(
            "SELECT COUNT(*) FROM conversation_context_epochs WHERE conversation_id = ?",
            ("conv_cap_a",),
        ).fetchone()[0]
        count_b = conn.execute(
            "SELECT COUNT(*) FROM conversation_context_epochs WHERE conversation_id = ?",
            ("conv_cap_b",),
        ).fetchone()[0]

    assert count_a == MAX_CONTEXT_EPOCHS_PER_CONVERSATION
    assert count_b == 1
    epochs = repo.list_context_epochs("conv_cap_a", limit=50)
    assert [epoch["epoch_index"] for epoch in epochs] == list(range(30, 10, -1))

    next_epoch = repo.commit_context_epoch(
        conversation_id="conv_cap_a",
        trigger="post_turn",
        through_turn_index=31,
        preserved_suffix_start_turn=32,
        summary_json={"delta_version": 1},
        summary_markdown="Summary 31",
    )
    assert next_epoch["epoch_index"] == 31
    assert len(repo.list_context_epochs("conv_cap_a", limit=50)) == MAX_CONTEXT_EPOCHS_PER_CONVERSATION


def test_summary_trim_warned_at_claims_once_persists_across_reopen_and_clears_by_cas(
    tmp_path: Path,
) -> None:
    from concurrent.futures import ThreadPoolExecutor

    repo, _ = _sqlite_repo(tmp_path)
    repo.ensure_thread(
        conversation_id="conv_warn",
        team_id="team_1",
        owner_agent_id="agent_1",
        owner_agent_name="Agent 1",
        requester_name="exampleuser",
        requester_id="user_1",
        root_task_id="task_1",
    )
    assert repo.get_thread("conv_warn")["summary_trim_warned_at"] is None

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(
            pool.map(
                lambda i: repo.mark_summary_trim_warned(
                    "conv_warn", warned_at=f"2026-12-01T00:00:0{i}+00:00"
                ),
                range(4),
            )
        )
    assert results.count(True) == 1
    assert results.count(False) == 3

    saved_ts = repo.get_thread("conv_warn")["summary_trim_warned_at"]
    assert saved_ts is not None

    # Reopen from disk to simulate restart.
    reopened, _ = _sqlite_repo(tmp_path)
    assert reopened.get_thread("conv_warn")["summary_trim_warned_at"] == saved_ts
    assert reopened.mark_summary_trim_warned("conv_warn", warned_at="2026-12-01T01:00:00+00:00") is False

    # Wrong expected timestamp does not clear; matching timestamp clears.
    assert reopened.clear_summary_trim_warned("conv_warn", expected_warned_at="wrong-ts") is False
    assert reopened.get_thread("conv_warn")["summary_trim_warned_at"] == saved_ts
    assert reopened.clear_summary_trim_warned("conv_warn", expected_warned_at=saved_ts) is True
    assert reopened.get_thread("conv_warn")["summary_trim_warned_at"] is None
    assert reopened.mark_summary_trim_warned("conv_warn", warned_at="2026-12-01T02:00:00+00:00") is True


def test_conversation_store_exposes_after_turn_index_and_summary_trim_warning_helpers(
    tmp_path: Path,
) -> None:
    from custom_agents.conversation_store import ConversationStore

    store = ConversationStore(
        db_path=str(tmp_path / "conversations.db"),
        artifacts_dir=tmp_path / "artifacts",
    )
    store.ensure_thread(
        conversation_id="conv_store_1",
        team_id="team_1",
        owner_agent_id="agent_1",
        owner_agent_name="Agent 1",
        requester_name="exampleuser",
        requester_id="user_1",
        root_task_id="task_1",
    )
    for index in range(1, 5):
        store.append_turn(
            conversation_id="conv_store_1",
            task_id=f"task_{index}",
            followup_to_task_id=None,
            owner_agent_id="agent_1",
            requester_name="exampleuser",
            requester_id="user_1",
            correlation_id=f"corr_{index}",
            problem_text=f"Turn {index}",
            requester_type="user_req",
            task_status="completed",
        )

    assert [t["turn_index"] for t in store.get_recent_turns("conv_store_1", after_turn_index=2)] == [3, 4]
    assert store.mark_summary_trim_warned("conv_store_1", warned_at="2026-12-01T00:00:00+00:00") is True
    assert store.mark_summary_trim_warned("conv_store_1", warned_at="2026-12-01T00:00:01+00:00") is False
    assert store.clear_summary_trim_warned("conv_store_1", expected_warned_at="2026-12-01T00:00:00+00:00") is True


def test_postgres_conversation_repository_emits_postgres_sql_for_new_operations(
    tmp_path: Path, monkeypatch
) -> None:
    executed: list[tuple[str, object]] = []

    class _RecordingCursor:
        def __init__(self) -> None:
            self.description = None
            self.rowcount = 1
            self._last_query = ""

        def execute(self, query, params=None) -> None:
            self._last_query = str(query)
            executed.append((self._last_query, params))
            if "SELECT 1" in query or "COALESCE(MAX(epoch_index)" in query:
                self.description = [("val",)]
            elif "SELECT context_epoch_id" in query and "NOT IN" in query:
                self.description = [("context_epoch_id",)]
            else:
                self.description = None

        def fetchone(self):
            if self.description:
                return (1,)
            return None

        def fetchall(self):
            if "SELECT context_epoch_id" in self._last_query and "NOT IN" in self._last_query:
                return [("epoch_old_1",)]
            return []

    class _RecordingConnection:
        def cursor(self):
            return _RecordingCursor()

        def commit(self) -> None:
            return None

        def rollback(self) -> None:
            return None

        def close(self) -> None:
            return None

    monkeypatch.setattr(
        "storage.postgres_connection._connect_psycopg",
        lambda dsn: _RecordingConnection(),
    )
    settings = resolve_storage_settings(
        {
            "backend": "postgres",
            "postgres": {"dsn": "postgresql://team:secret@db/team_agents"},
        },
        base_dir=str(tmp_path),
    )
    repo = create_conversation_repository(
        settings,
        logger=logging.getLogger("test"),
        artifacts_dir=tmp_path / "conversation_artifacts",
    )
    executed.clear()

    repo.get_recent_turns("conv_pg", include_pending_delivery=False, after_turn_index=7)
    repo.commit_context_epoch(
        conversation_id="conv_pg",
        trigger="post_turn",
        through_turn_index=8,
        preserved_suffix_start_turn=9,
        owner_canonical_user_id="user_1",
    )
    assert repo.mark_summary_trim_warned("conv_pg", warned_at="2026-12-01T00:00:00+00:00") is True
    assert repo.clear_summary_trim_warned("conv_pg", expected_warned_at="2026-12-01T00:00:00+00:00") is True

    sql_text = "\n".join(query for query, _ in executed)
    assert "AND turn_index > %s" in sql_text
    assert "DELETE FROM conversation_context_epochs" in sql_text
    assert "LIMIT %s" in sql_text
    assert "SET summary_trim_warned_at = %s" in sql_text
    assert "SET summary_trim_warned_at = NULL" in sql_text
    assert "?" not in sql_text


def test_sqlite_conversation_repository_upgrades_pre_010_conversation_threads_table(
    tmp_path: Path,
    caplog,
) -> None:
    """F3: opening a pre-0.10 conversation_threads table adds summary_trim_warned_at once and preserves older rows."""
    db_path = tmp_path / "runtime" / "task_history.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE conversation_threads (
                conversation_id TEXT PRIMARY KEY,
                team_id TEXT,
                owner_canonical_user_id TEXT,
                owner_agent_id TEXT,
                owner_agent_name TEXT,
                requester_name TEXT,
                requester_id TEXT,
                root_task_id TEXT,
                latest_task_id TEXT,
                status TEXT,
                subject_preview TEXT,
                created_at TEXT,
                updated_at TEXT,
                synopsis_json TEXT,
                synopsis_markdown TEXT,
                summarized_through_turn_index INTEGER DEFAULT 0,
                last_token_estimate INTEGER DEFAULT 0,
                last_compacted_at TEXT,
                compaction_version INTEGER DEFAULT 1,
                compactor_type TEXT,
                compaction_state_json TEXT
            )
            """
        )
        conn.execute(
            """
            INSERT INTO conversation_threads (
                conversation_id, team_id, owner_canonical_user_id, owner_agent_id,
                owner_agent_name, requester_name, requester_id, root_task_id,
                latest_task_id, status, subject_preview, created_at, updated_at,
                synopsis_json, synopsis_markdown, summarized_through_turn_index,
                last_token_estimate, last_compacted_at, compaction_version,
                compactor_type, compaction_state_json
            ) VALUES (
                'conv_pre_010', 'team_1', 'person_1', 'lead', 'Lead', 'exampleuser',
                'person_1', 'task_1', 'task_1', 'active', 'Legacy thread',
                '2026-11-01T00:00:00+00:00', '2026-11-01T00:00:00+00:00',
                '{"goals": ["Legacy goal"]}', '### Goals\n- Legacy goal',
                1, 100, '2026-11-01T00:00:00+00:00', 2, 'heuristic_sliding_window', '{}'
            )
            """
        )
        conn.commit()

    upgrade_logger = logging.getLogger("test.conversation_repo_upgrade")
    settings = resolve_storage_settings(
        {"backend": "sqlite", "sqlite": {"path": str(db_path)}},
        base_dir=str(tmp_path),
    )

    with caplog.at_level(logging.INFO, logger=upgrade_logger.name):
        repo = create_conversation_repository(
            settings,
            logger=upgrade_logger,
            artifacts_dir=tmp_path / "conversation_artifacts",
        )
    added_logs = [
        record.getMessage()
        for record in caplog.records
        if "event=storage_column_added" in record.getMessage()
        and "summary_trim_warned_at" in record.getMessage()
    ]
    assert len(added_logs) == 1

    # Reopening does not add or log the column again.
    caplog.clear()
    with caplog.at_level(logging.INFO, logger=upgrade_logger.name):
        reopened = create_conversation_repository(
            settings,
            logger=upgrade_logger,
            artifacts_dir=tmp_path / "conversation_artifacts",
        )
    reopened_added_logs = [
        record.getMessage()
        for record in caplog.records
        if "event=storage_column_added" in record.getMessage()
        and "summary_trim_warned_at" in record.getMessage()
    ]
    assert reopened_added_logs == []

    # Pre-existing row remains readable with summary_trim_warned_at=None and can be claimed once.
    migrated = reopened.get_thread("conv_pre_010")
    assert migrated is not None
    assert migrated["subject_preview"] == "Legacy thread"
    assert migrated["synopsis_json"] == {"goals": ["Legacy goal"]}
    assert migrated["summary_trim_warned_at"] is None
    assert repo.mark_summary_trim_warned("conv_pre_010", warned_at="2026-12-01T00:00:00+00:00") is True
    assert reopened.get_thread("conv_pre_010")["summary_trim_warned_at"] == "2026-12-01T00:00:00+00:00"


def test_commit_context_epoch_cas_rebake_predecessor_wipe_and_deltas(tmp_path: Path) -> None:
    from storage.conversation_repository import ContextEpochConflictError

    store = ConversationStore(
        db_path=str(tmp_path / "epochs.db"),
        artifacts_dir=tmp_path / "conversation_artifacts",
    )
    store.ensure_thread(
        conversation_id="conv_cas",
        team_id="team_alpha",
        owner_canonical_user_id="person_1",
        owner_agent_id="lead_1",
        owner_agent_name="Lead",
        requester_name="User",
        requester_id="person_1",
        root_task_id="task_1",
    )

    first = store.commit_context_epoch(
        conversation_id="conv_cas",
        trigger="snapshot_init",
        expected_epoch_id=None,
        through_turn_index=0,
        preserved_suffix_start_turn=1,
        base_snapshot_sha256="sha_v1",
        base_snapshot_json={"facts": ["SECRET_RULE_1"]},
        delta_rev=0,
        deltas=[],
    )
    assert first["base_snapshot_sha256"] == "sha_v1"
    assert first["base_snapshot_json"] == {"facts": ["SECRET_RULE_1"]}
    assert first["delta_rev"] == 0

    # A second concurrent snapshot_init expecting no active epoch fails CAS.
    with pytest.raises(ContextEpochConflictError):
        store.commit_context_epoch(
            conversation_id="conv_cas",
            trigger="snapshot_init",
            expected_epoch_id=None,
            through_turn_index=0,
            preserved_suffix_start_turn=1,
            base_snapshot_sha256="sha_dup",
            base_snapshot_json={"facts": ["DUP"]},
        )

    # Routine mid-epoch delta appends with CAS on snapshot_revision and delta_rev.
    after_d1 = store.append_context_epoch_delta(
        conversation_id="conv_cas",
        context_epoch_id=first["context_epoch_id"],
        expected_snapshot_revision=first["snapshot_revision"],
        expected_delta_rev=0,
        delta_entry={"op": "upsert_fact", "bank": "coremem", "memory_id": 2, "line": "[2] Cap is $180"},
    )
    assert after_d1["delta_rev"] == 1
    assert len(after_d1["deltas"]) == 1
    assert after_d1["deltas"][0]["rev"] == 1

    with pytest.raises(ContextEpochConflictError):
        store.append_context_epoch_delta(
            conversation_id="conv_cas",
            context_epoch_id=first["context_epoch_id"],
            expected_snapshot_revision=first["snapshot_revision"],
            expected_delta_rev=0,
            delta_entry={"op": "upsert_fact", "bank": "coremem", "memory_id": 3, "line": "stale"},
        )

    # A stale rebake read before delta 1 arrived must fail CAS rather than dropping delta 1.
    with pytest.raises(ContextEpochConflictError):
        store.commit_context_epoch(
            conversation_id="conv_cas",
            trigger="snapshot_rebake",
            expected_epoch_id=first["context_epoch_id"],
            expected_snapshot_revision=first["snapshot_revision"],
            expected_delta_rev=0,
            in_place_snapshot_only=True,
            base_snapshot_sha256="sha_stale_delta",
            base_snapshot_json={"facts": ["STALE_BEFORE_DELTA"]},
        )

    # Atomic compaction commits thread + successor epoch and wipes predecessor snapshot payload.
    compacted = store.commit_context_epoch(
        conversation_id="conv_cas",
        trigger="batch_compaction",
        expected_epoch_id=first["context_epoch_id"],
        expected_snapshot_revision=after_d1["snapshot_revision"],
        expected_delta_rev=after_d1["delta_rev"],
        through_turn_index=6,
        summary_markdown="### Topic: billing-worker\n- Active cap $180",
        topic_states={"active_topic": "billing-worker", "topics": {"billing-worker": {"status": "active"}}},
        quality_degraded=False,
        verification_report={"passed": True, "rejected_citations": []},
        base_snapshot_sha256="sha_v2",
        base_snapshot_json={"facts": ["UPDATED_RULE_2"]},
        delta_rev=0,
        deltas=[],
        thread_compaction_update={
            "summarized_through_turn_index": 6,
            "synopsis_markdown": "### Topic: billing-worker\n- Active cap $180",
            "compactor_type": "llm_summarizing",
        },
    )
    assert compacted["through_turn_index"] == 6
    assert compacted["preserved_suffix_start_turn"] == 7
    assert compacted["topic_states"]["active_topic"] == "billing-worker"
    assert store.get_thread("conv_cas")["summarized_through_turn_index"] == 6

    # Predecessor row keeps SHA for diagnostics but has snapshot and delta payloads wiped.
    old_first = store.get_context_epoch(first["context_epoch_id"])
    assert old_first is not None
    assert old_first["base_snapshot_sha256"] == "sha_v1"
    assert old_first["base_snapshot_json"] is None
    assert old_first["deltas"] == []

    # in_place_snapshot_only rejects non-snapshot fields and missing CAS revisions.
    with pytest.raises(ValueError, match="in_place_snapshot_only"):
        store.commit_context_epoch(
            conversation_id="conv_cas",
            trigger="snapshot_rebake",
            expected_epoch_id=compacted["context_epoch_id"],
            expected_snapshot_revision=compacted["snapshot_revision"],
            expected_delta_rev=0,
            through_turn_index=7,
            in_place_snapshot_only=True,
            base_snapshot_sha256="sha_bad",
            base_snapshot_json={"facts": []},
        )
    with pytest.raises(ValueError, match="expected_snapshot_revision"):
        store.commit_context_epoch(
            conversation_id="conv_cas",
            trigger="snapshot_rebake",
            expected_epoch_id=compacted["context_epoch_id"],
            in_place_snapshot_only=True,
            base_snapshot_sha256="sha_bad",
            base_snapshot_json={"facts": []},
        )

    # Stale rebake or through_turn_index regression is rejected.
    with pytest.raises(ContextEpochConflictError):
        store.commit_context_epoch(
            conversation_id="conv_cas",
            trigger="snapshot_rebake",
            expected_epoch_id=first["context_epoch_id"],
            expected_snapshot_revision=first["snapshot_revision"],
            expected_delta_rev=0,
            in_place_snapshot_only=True,
            base_snapshot_sha256="sha_stale",
            base_snapshot_json={"facts": ["STALE"]},
        )
    with pytest.raises(ContextEpochConflictError):
        store.commit_context_epoch(
            conversation_id="conv_cas",
            trigger="batch_compaction",
            expected_epoch_id=compacted["context_epoch_id"],
            through_turn_index=3,
        )

    # Recording a failed epoch row does not wipe the currently active epoch's snapshot.
    failed_row = store.commit_context_epoch(
        conversation_id="conv_cas",
        trigger="batch_compaction",
        expected_epoch_id=compacted["context_epoch_id"],
        status="failed",
        error_text="provider error",
    )
    assert failed_row["status"] == "failed"
    still_active = store.get_latest_context_epoch("conv_cas")
    assert still_active is not None
    assert still_active["context_epoch_id"] == compacted["context_epoch_id"]
    assert still_active["base_snapshot_json"] == {"facts": ["UPDATED_RULE_2"]}

    # In-place snapshot rebake updates active epoch without adding a new row or losing topic state.
    count_before = len(store.list_context_epochs("conv_cas", limit=50))
    old_snap_rev = compacted["snapshot_revision"]
    rebaked = store.commit_context_epoch(
        conversation_id="conv_cas",
        trigger="snapshot_rebake",
        expected_epoch_id=compacted["context_epoch_id"],
        expected_snapshot_revision=old_snap_rev,
        expected_delta_rev=0,
        in_place_snapshot_only=True,
        base_snapshot_sha256="sha_v3",
        base_snapshot_json={"facts": ["CLEAN_RULE_3"]},
    )
    assert rebaked["context_epoch_id"] == compacted["context_epoch_id"]
    assert rebaked["snapshot_revision"] == old_snap_rev + 1
    assert rebaked["through_turn_index"] == 6
    assert rebaked["topic_states"]["active_topic"] == "billing-worker"
    assert rebaked["base_snapshot_sha256"] == "sha_v3"
    assert len(store.list_context_epochs("conv_cas", limit=50)) == count_before

    # A delta computed against the pre-rebake snapshot_revision is rejected even though delta_rev is 0 again.
    with pytest.raises(ContextEpochConflictError):
        store.append_context_epoch_delta(
            conversation_id="conv_cas",
            context_epoch_id=rebaked["context_epoch_id"],
            expected_snapshot_revision=old_snap_rev,
            expected_delta_rev=0,
            delta_entry={"op": "upsert_fact", "bank": "coremem", "memory_id": 9, "line": "old snapshot delta"},
        )

    # Clearing stored snapshots wipes payload immediately, bumps snapshot_revision, and marks rebake_required.
    rev_before_delete = rebaked["snapshot_revision"]
    wiped = store.clear_stored_layer2_snapshots(team_id="team_alpha", reason="memory_deleted")
    assert wiped >= 1
    marked = store.get_latest_context_epoch("conv_cas")
    assert marked is not None
    assert marked["base_snapshot_json"] is None
    assert marked["rebake_required"] is True
    assert marked["rebake_reason"] == "memory_deleted"
    assert marked["snapshot_revision"] == rev_before_delete + 1

    # A stale rebake OR compaction snapshot read before clear_stored_layer2_snapshots cannot restore deleted text.
    with pytest.raises(ContextEpochConflictError):
        store.commit_context_epoch(
            conversation_id="conv_cas",
            trigger="snapshot_rebake",
            expected_epoch_id=rebaked["context_epoch_id"],
            expected_snapshot_revision=rev_before_delete,
            expected_delta_rev=0,
            in_place_snapshot_only=True,
            base_snapshot_sha256="sha_restored_deleted",
            base_snapshot_json={"facts": ["DELETED_SECRET"]},
        )
    with pytest.raises(ContextEpochConflictError):
        store.commit_context_epoch(
            conversation_id="conv_cas",
            trigger="batch_compaction",
            expected_epoch_id=rebaked["context_epoch_id"],
            expected_snapshot_revision=rev_before_delete,
            expected_delta_rev=0,
            through_turn_index=10,
            summary_markdown="Compacted through 10",
            base_snapshot_sha256="sha_restored_deleted",
            base_snapshot_json={"facts": ["DELETED_SECRET"]},
        )

    # Delta append is blocked while rebake_required is set.
    with pytest.raises(ContextEpochConflictError):
        store.append_context_epoch_delta(
            conversation_id="conv_cas",
            context_epoch_id=marked["context_epoch_id"],
            expected_snapshot_revision=marked["snapshot_revision"],
            expected_delta_rev=0,
            delta_entry={"op": "upsert_fact"},
        )

    # A compaction commit without a fresh snapshot succeeds and preserves rebake_required from its predecessor.
    next_epoch = store.commit_context_epoch(
        conversation_id="conv_cas",
        trigger="batch_compaction",
        expected_epoch_id=marked["context_epoch_id"],
        through_turn_index=10,
        summary_markdown="Compacted through 10",
    )
    assert next_epoch["preserved_suffix_start_turn"] == 11
    assert next_epoch["rebake_required"] is True
    assert next_epoch["rebake_reason"] == "memory_deleted"

    # Marking the newest epoch failed clears its snapshot, bumps snapshot_revision, and forces rebake.
    prev_marked_rev = marked["snapshot_revision"]
    store.mark_context_epoch_failed(next_epoch["context_epoch_id"], error_text="corrupt")
    fallback_active = store.get_latest_context_epoch("conv_cas")
    assert fallback_active is not None
    assert fallback_active["rebake_required"] is True
    assert fallback_active["base_snapshot_json"] is None
    assert fallback_active["snapshot_revision"] == prev_marked_rev + 1


def test_working_brief_isolation_cleanup_retention_departure_and_storage_bytes(tmp_path: Path) -> None:
    from storage.person_departure_repository import PersonDepartureRepository
    from storage.sqlite_connection import connect_sqlite

    db_path = tmp_path / "briefs.db"
    settings = resolve_storage_settings(
        {"backend": "sqlite", "sqlite": {"path": str(db_path)}},
        base_dir=str(tmp_path),
    )
    store = ConversationStore(
        db_path=str(db_path),
        artifacts_dir=tmp_path / "conversation_artifacts",
        storage_settings=settings,
    )
    store.ensure_thread(
        conversation_id="conv_brief",
        team_id="team_alpha",
        owner_canonical_user_id="person_a",
        owner_agent_id="lead_1",
        owner_agent_name="Lead",
        requester_name="Alice",
        requester_id="person_a",
        root_task_id="root_task_1",
    )
    store.append_turn(
        conversation_id="conv_brief",
        task_id="root_task_1",
        followup_to_task_id=None,
        owner_agent_id="lead_1",
        requester_name="Alice",
        requester_id="person_a",
        correlation_id="corr_1",
        problem_text="Start migration",
        owner_canonical_user_id="person_a",
        task_status="in_progress",
    )

    # Composite key (lineage_key, owner_agent_id) keeps lead and worker briefs isolated.
    lead_brief = store.upsert_working_brief(
        lineage_key="root_task_1",
        owner_agent_id="lead_1",
        task_id="root_task_1",
        root_task_id="root_task_1",
        conversation_id="conv_brief",
        team_id="team_alpha",
        owner_canonical_user_id="person_a",
        context_epoch_id="epoch_1",
        base_snapshot_sha256="sha_1",
        active_topic="billing-worker",
        brief_json={"active_topic": "billing-worker", "next_actions": ["wait for worker"]},
        brief_markdown="## Active Working Brief\n- Topic: billing-worker",
        delta_rev=1,
        estimated_tokens=42,
    )
    worker_brief = store.upsert_working_brief(
        lineage_key="root_task_1",
        owner_agent_id="worker_1",
        task_id="subtask_1",
        root_task_id="root_task_1",
        conversation_id="conv_brief",
        team_id="team_alpha",
        owner_canonical_user_id="person_a",
        context_epoch_id=None,
        base_snapshot_sha256=None,
        active_topic="billing-worker",
        brief_json={"active_topic": "billing-worker", "next_actions": ["run tests"]},
        brief_markdown="## Active Working Brief\n- Worker subtask",
        delta_rev=0,
        estimated_tokens=30,
    )
    assert lead_brief["brief_markdown"] != worker_brief["brief_markdown"]
    assert store.get_working_brief(lineage_key="root_task_1", owner_agent_id="lead_1")["task_id"] == "root_task_1"
    assert store.get_working_brief(lineage_key="root_task_1", owner_agent_id="worker_1")["task_id"] == "subtask_1"

    # Storage byte accounting includes task_working_briefs text for person_a.
    bytes_before = store.stored_text_bytes_by_owner().get("person_a", 0)
    assert bytes_before > 0

    # Orphaned/terminal sweep keeps waiting/in-progress tasks and live workers, deleting only missing/terminal tasks.
    store.upsert_working_brief(
        lineage_key="orphan_task",
        owner_agent_id="lead_1",
        task_id="orphan_task",
        root_task_id="orphan_task",
        conversation_id=None,
        team_id="team_alpha",
        owner_canonical_user_id="person_b",
        context_epoch_id=None,
        base_snapshot_sha256=None,
        active_topic="general",
        brief_json={"active_topic": "general"},
        brief_markdown="stale orphan",
        estimated_tokens=10,
    )
    # Without live_task_ids or active_task_runtime_records, age-based sweep deletes nothing.
    no_runtime_db = tmp_path / "briefs_no_runtime_table.db"
    no_runtime_settings = resolve_storage_settings(
        {"backend": "sqlite", "sqlite": {"path": str(no_runtime_db)}},
        base_dir=str(tmp_path),
    )
    no_runtime_store = ConversationStore(
        db_path=str(no_runtime_db),
        artifacts_dir=tmp_path / "conversation_artifacts_no_runtime",
        storage_settings=no_runtime_settings,
    )
    with connect_sqlite(no_runtime_db) as conn:
        conn.execute("DROP TABLE IF EXISTS active_task_runtime_records")
        conn.commit()
    no_runtime_store.upsert_working_brief(
        lineage_key="orphan_task_only",
        owner_agent_id="lead_1",
        task_id="orphan_task_only",
        root_task_id="orphan_task_only",
        conversation_id=None,
        team_id="team_alpha",
        owner_canonical_user_id="person_b",
        context_epoch_id=None,
        base_snapshot_sha256=None,
        active_topic="general",
        brief_json={"active_topic": "general"},
        brief_markdown="stale orphan",
        estimated_tokens=10,
    )
    assert no_runtime_store.purge_terminal_or_orphaned_working_briefs(
        older_than_iso="2099-01-01T00:00:00+00:00"
    ) == 0
    # With live_task_ids, waiting/in-progress root task and live worker brief survive while orphan_task is purged.
    removed_orphans = store.purge_terminal_or_orphaned_working_briefs(
        older_than_iso="2099-01-01T00:00:00+00:00",
        live_task_ids={"root_task_1", "subtask_1"},
    )
    assert removed_orphans == 1
    assert store.get_working_brief(lineage_key="root_task_1", owner_agent_id="lead_1") is not None
    assert store.get_working_brief(lineage_key="root_task_1", owner_agent_id="worker_1") is not None
    assert store.get_working_brief(lineage_key="orphan_task", owner_agent_id="lead_1") is None

    # End-to-end HistoryCleanupRepository.delete_manager_records removes task_working_briefs in the same tx.
    from datetime import datetime, timezone
    from storage.history_cleanup_repository import (
        ConversationSelectionV1,
        HistoryCleanupPlanV1,
        HistoryCleanupRepository,
    )

    cleanup_repo = HistoryCleanupRepository(settings)
    now_dt = datetime(2026, 12, 1, tzinfo=timezone.utc)
    plan = HistoryCleanupPlanV1(
        order_id="ord_brief_cleanup",
        team_id="team_alpha",
        person_id="person_a",
        actor_agent_id="lead_1",
        actor_agent_type="TeamArchitect",
        source_task_id="cleanup_src_1",
        authority_mode="agreement",
        what="both",
        created_at="2026-12-01T00:00:00+00:00",
        expires_at="2026-12-02T00:00:00+00:00",
        selected_at="2099-01-01T00:00:00+00:00",
        conversations=(
            ConversationSelectionV1(
                conversation_id="conv_brief",
                through_turn_index=1,
                whole=True,
                keep_from=None,
                turns=1,
                first_at="2026-12-01T00:00:00+00:00",
                last_at="2026-12-01T00:00:00+00:00",
            ),
        ),
    )
    cleanup_repo.save_plan(plan, at=now_dt)
    assert cleanup_repo.start_deleting("ord_brief_cleanup", approval={"mode": "agreement"}, artifact_paths=(), at=now_dt)
    cleanup_counts = cleanup_repo.delete_manager_records(plan, task_ids=[], turn_task_ids=["root_task_1"], task_chars=0)
    assert cleanup_counts.get("task_working_briefs") == 2
    assert store.get_working_brief(lineage_key="root_task_1", owner_agent_id="lead_1") is None
    assert store.get_working_brief(lineage_key="root_task_1", owner_agent_id="worker_1") is None

    # Verify manager retention quiet_scheduled_runs rule deletes task_working_briefs too.
    import time
    from storage.manager_retention import build_manager_retention_handlers
    from storage.retention_rules import RETENTION_RULES
    from storage.retention_runner import RetentionRuleContext

    quiet_rule = next(rule for rule in RETENTION_RULES if rule.rule_id == "quiet_scheduled_runs")
    assert "task_working_briefs" in quiet_rule.related_tables
    store.ensure_thread(
        conversation_id="conv_ret",
        team_id="team_alpha",
        owner_canonical_user_id="person_a",
        owner_agent_id="lead_1",
        owner_agent_name="Lead",
        requester_name="Alice",
        requester_id="person_a",
        root_task_id="ret_task_1",
    )
    store.append_turn(
        conversation_id="conv_ret",
        task_id="ret_task_1",
        followup_to_task_id=None,
        owner_agent_id="lead_1",
        requester_name="Alice",
        requester_id="person_a",
        correlation_id="corr_ret",
        problem_text="Quiet scheduled check",
        requester_type="timer_req",
        delivery_state="not_applicable",
        owner_canonical_user_id="person_a",
        task_status="completed",
    )
    store.upsert_working_brief(
        lineage_key="ret_task_1",
        owner_agent_id="lead_1",
        task_id="ret_task_1",
        root_task_id="ret_task_1",
        conversation_id="conv_ret",
        team_id="team_alpha",
        owner_canonical_user_id="person_a",
        context_epoch_id=None,
        base_snapshot_sha256=None,
        active_topic="general",
        brief_json={},
        brief_markdown="retention target",
    )
    handler = build_manager_retention_handlers(settings)["quiet_scheduled_runs"]
    outcome = handler(
        RetentionRuleContext(
            rule=quiet_rule,
            retention_days=1,
            cutoff=datetime(2099, 1, 1, tzinfo=timezone.utc),
            now=datetime(2099, 1, 2, tzinfo=timezone.utc),
            dry_run=False,
            batch_size=50,
            deadline_monotonic=time.monotonic() + 30.0,
        )
    )
    assert outcome.rows == 1
    assert outcome.related_rows.get("task_working_briefs") == 1
    assert store.get_working_brief(lineage_key="ret_task_1", owner_agent_id="lead_1") is None

    # Verify PersonDepartureRepository.hold_person_records clears snapshots before holding
    # and delete_person_records deletes briefs for that owner only.
    store.ensure_thread(
        conversation_id="conv_hold",
        team_id="team_alpha",
        owner_canonical_user_id="person_departing",
        owner_agent_id="lead_1",
        owner_agent_name="Lead",
        requester_name="Departing",
        requester_id="person_departing",
        root_task_id="dep_hold_task",
    )
    store.commit_context_epoch(
        conversation_id="conv_hold",
        trigger="snapshot_init",
        expected_epoch_id=None,
        through_turn_index=0,
        preserved_suffix_start_turn=1,
        owner_canonical_user_id="person_departing",
        base_snapshot_sha256="sha_team_secret",
        base_snapshot_json={"sections": {}, "banks": {"coremem": [{"line": "SECRET_TEAM_FACT"}]}},
    )
    store.upsert_working_brief(
        lineage_key="dep_task_a",
        owner_agent_id="lead_1",
        task_id="dep_task_a",
        root_task_id="dep_task_a",
        conversation_id=None,
        team_id="team_alpha",
        owner_canonical_user_id="person_departing",
        context_epoch_id=None,
        base_snapshot_sha256=None,
        active_topic="general",
        brief_json={},
        brief_markdown="departing brief",
    )
    store.upsert_working_brief(
        lineage_key="keep_task_b",
        owner_agent_id="lead_1",
        task_id="keep_task_b",
        root_task_id="keep_task_b",
        conversation_id=None,
        team_id="team_alpha",
        owner_canonical_user_id="person_staying",
        context_epoch_id=None,
        base_snapshot_sha256=None,
        active_topic="general",
        brief_json={},
        brief_markdown="staying brief",
    )
    departures = PersonDepartureRepository(settings)
    held_count = departures.hold_person_records(
        "team_alpha",
        "person_departing",
        at=datetime(2026, 12, 1, tzinfo=timezone.utc),
    )
    assert held_count >= 1
    with connect_sqlite(str(db_path)) as conn:
        held_rows = conn.execute(
            "SELECT source_table, row_json FROM person_held_rows WHERE person_id = 'person_departing'"
        ).fetchall()
    assert held_rows
    for _src, row_json in held_rows:
        assert "SECRET_TEAM_FACT" not in str(row_json)
    departures.restore_person_records("team_alpha", "person_departing")
    restored_epoch = store.get_latest_context_epoch("conv_hold")
    assert restored_epoch is not None
    assert restored_epoch["base_snapshot_json"] is None
    assert restored_epoch["rebake_required"] is True

    deleted_dep = departures.delete_person_records("person_departing")
    assert deleted_dep.get("task_working_briefs") == 1
    assert store.get_working_brief(lineage_key="dep_task_a", owner_agent_id="lead_1") is None
    assert store.get_working_brief(lineage_key="keep_task_b", owner_agent_id="lead_1") is not None


def test_working_brief_sweep_uses_real_delegated_tasks_and_runtime_state_tables(tmp_path: Path) -> None:
    from storage.delegated_task_repository import DelegatedTaskRepository
    from storage.runtime_state_repository import create_runtime_state_repository
    from storage.sqlite_connection import connect_sqlite

    db_path = tmp_path / "sweep_real_tables.db"
    settings = resolve_storage_settings(
        {"backend": "sqlite", "sqlite": {"path": str(db_path)}},
        base_dir=str(tmp_path),
    )
    store = ConversationStore(
        db_path=str(db_path),
        artifacts_dir=tmp_path / "conversation_artifacts",
        storage_settings=settings,
    )
    delegated_repo = DelegatedTaskRepository(settings)
    create_runtime_state_repository(settings, logger=logging.getLogger("test_rt"))

    # One open delegated task (queued/running) and one finished delegated task.
    delegated_repo.record_published(
        team_id="team_sweep",
        task_id="child_open",
        parent_task_id="root_open",
        root_task_id="root_open",
        requester_agent_id="lead_1",
        named_agent_type="ResearchWorker",
        target_agent_name="Research",
        publish_sequence=1,
    )
    delegated_repo.record_published(
        team_id="team_sweep",
        task_id="child_done",
        parent_task_id="root_done",
        root_task_id="root_done",
        requester_agent_id="lead_1",
        named_agent_type="ResearchWorker",
        target_agent_name="Research",
        publish_sequence=2,
    )
    delegated_repo.mark_closed(team_id="team_sweep", task_id="child_done", status="finished")

    for lineage_key, task_id, root_task_id in (
        ("root_open", "child_open", "root_open"),
        ("root_done", "child_done", "root_done"),
        ("live_rt_task", "live_rt_task", "live_rt_task"),
        ("orphan_old", "orphan_old", "orphan_old"),
    ):
        store.upsert_working_brief(
            lineage_key=lineage_key,
            owner_agent_id="worker_1",
            task_id=task_id,
            root_task_id=root_task_id,
            conversation_id=None,
            team_id="team_sweep",
            owner_canonical_user_id="person_1",
            context_epoch_id=None,
            base_snapshot_sha256=None,
            active_topic="general",
            brief_json={},
            brief_markdown=f"brief for {lineage_key}",
        )

    with connect_sqlite(str(db_path)) as conn:
        conn.execute(
            "INSERT INTO active_task_runtime_records (owner_agent_id, section, record_id, payload_json, payload_digest) "
            "VALUES ('worker_1', 'tasks', 'live_rt_task', '{}', 'digest')"
        )
        conn.execute("UPDATE task_working_briefs SET updated_at = '2026-01-01T00:00:00+00:00'")
        conn.commit()

    purged = store.purge_terminal_or_orphaned_working_briefs(older_than_iso="2026-06-01T00:00:00+00:00")
    assert purged == 2
    assert store.get_working_brief(lineage_key="root_open", owner_agent_id="worker_1") is not None
    assert store.get_working_brief(lineage_key="live_rt_task", owner_agent_id="worker_1") is not None
    assert store.get_working_brief(lineage_key="root_done", owner_agent_id="worker_1") is None
    assert store.get_working_brief(lineage_key="orphan_old", owner_agent_id="worker_1") is None


def test_departure_sweep_clears_team_snapshots_once_per_standing_change(tmp_path: Path) -> None:
    from datetime import datetime, timezone
    from storage.person_departure_repository import PersonDepartureRepository

    db_path = tmp_path / "departure_once.db"
    settings = resolve_storage_settings(
        {"backend": "sqlite", "sqlite": {"path": str(db_path)}},
        base_dir=str(tmp_path),
    )
    store = ConversationStore(
        db_path=str(db_path),
        artifacts_dir=tmp_path / "conversation_artifacts",
        storage_settings=settings,
    )
    departures = PersonDepartureRepository(settings)

    for conv_id, owner in (("conv_departed", "person_departed"), ("conv_active", "person_active")):
        store.ensure_thread(
            conversation_id=conv_id,
            team_id="team_once",
            owner_canonical_user_id=owner,
            owner_agent_id="lead_1",
            owner_agent_name="Lead",
            owner_named_agent_type="TeamArchitect",
            requester_name=owner,
            requester_id=owner,
            root_task_id=f"task_{owner}",
        )
        store.commit_context_epoch(
            conversation_id=conv_id,
            trigger="snapshot_init",
            expected_epoch_id=None,
            through_turn_index=0,
            preserved_suffix_start_turn=1,
            owner_canonical_user_id=owner,
            base_snapshot_sha256=f"sha_{owner}",
            base_snapshot_json={"owner": owner, "text": "initial"},
        )

    # First sweep for disabled person clears both snapshots.
    t1 = datetime(2026, 12, 1, 10, 0, tzinfo=timezone.utc)
    departures.clear_departed_person_snapshots_and_briefs("team_once", "person_departed", standing="disabled", at=t1)
    active_after_first = store.get_latest_context_epoch("conv_active")
    assert active_after_first is not None
    assert active_after_first["base_snapshot_json"] is None
    assert active_after_first["rebake_required"] is True

    # Active person rebakes a fresh snapshot.
    rebaked_active = store.commit_context_epoch(
        conversation_id="conv_active",
        trigger="snapshot_rebake",
        expected_epoch_id=active_after_first["context_epoch_id"],
        expected_snapshot_revision=active_after_first["snapshot_revision"],
        expected_delta_rev=active_after_first["delta_rev"],
        in_place_snapshot_only=True,
        base_snapshot_sha256="sha_active_fresh",
        base_snapshot_json={"owner": "person_active", "text": "fresh"},
    )
    fresh_rev = rebaked_active["snapshot_revision"]

    # Repeated sweeps for the same disabled standing must leave the active person's snapshot untouched.
    departures.clear_departed_person_snapshots_and_briefs("team_once", "person_departed", standing="disabled", at=t1)
    departures.clear_departed_person_snapshots_and_briefs("team_once", "person_departed", standing="disabled", at=t1)
    active_after_repeats = store.get_latest_context_epoch("conv_active")
    assert active_after_repeats is not None
    assert active_after_repeats["snapshot_revision"] == fresh_rev
    assert active_after_repeats["rebake_required"] is False
    assert active_after_repeats["base_snapshot_json"] == {"owner": "person_active", "text": "fresh"}

    # Standing change to removed clears team snapshots once; hold_person_records does not wipe a second time.
    departures.clear_departed_person_snapshots_and_briefs("team_once", "person_departed", standing="removed", at=t1)
    active_after_removed = store.get_latest_context_epoch("conv_active")
    assert active_after_removed is not None
    assert active_after_removed["rebake_required"] is True
    rebaked_after_removed = store.commit_context_epoch(
        conversation_id="conv_active",
        trigger="snapshot_rebake",
        expected_epoch_id=active_after_removed["context_epoch_id"],
        expected_snapshot_revision=active_after_removed["snapshot_revision"],
        expected_delta_rev=active_after_removed["delta_rev"],
        in_place_snapshot_only=True,
        base_snapshot_sha256="sha_active_fresh_2",
        base_snapshot_json={"owner": "person_active", "text": "fresh_2"},
    )
    departures.hold_person_records("team_once", "person_departed", at=t1)
    active_after_hold = store.get_latest_context_epoch("conv_active")
    assert active_after_hold is not None
    assert active_after_hold["snapshot_revision"] == rebaked_after_removed["snapshot_revision"]
    assert active_after_hold["rebake_required"] is False

    # Restoring the person clears the mark so a future departure clears team snapshots once again.
    departures.restore_person_records("team_once", "person_departed")
    departures.clear_departed_person_snapshots_and_briefs("team_once", "person_departed", standing="disabled", at=t1)
    active_after_second_departure = store.get_latest_context_epoch("conv_active")
    assert active_after_second_departure is not None
    assert active_after_second_departure["rebake_required"] is True


@pytest.mark.live
@pytest.mark.postgres
def test_live_postgres_two_connection_epoch_cas_and_delete_vs_rebake(tmp_path: Path) -> None:
    import os
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier
    from storage.conversation_repository import ContextEpochConflictError

    dsn = os.environ.get("LIVE_TEST_POSTGRES_DSN", "").strip()
    if not dsn:
        pytest.skip("LIVE_TEST_POSTGRES_DSN is not set")
    import uuid

    run_tag = uuid.uuid4().hex[:8]
    settings = resolve_storage_settings(
        {"backend": "postgres", "postgres": {"dsn": dsn}},
        base_dir=str(tmp_path),
    )
    repo_a = create_conversation_repository(settings, logger=logging.getLogger("pg_a"), artifacts_dir=tmp_path / "a")
    repo_b = create_conversation_repository(settings, logger=logging.getLogger("pg_b"), artifacts_dir=tmp_path / "b")
    conv_id = f"conv_pg_live_{run_tag}"
    team_pg_live = f"team_pg_live_{run_tag}"
    repo_a.ensure_thread(
        conversation_id=conv_id,
        team_id=team_pg_live,
        owner_canonical_user_id="person_pg",
        owner_agent_id="lead",
        owner_agent_name="Lead",
        requester_name="User",
        requester_id="person_pg",
        root_task_id="task_1",
    )

    # 1. Two concurrent first commits: exactly one succeeds.
    barrier = Barrier(2)

    def _init(repo, sha: str) -> str:
        barrier.wait()
        try:
            repo.commit_context_epoch(
                conversation_id=conv_id,
                trigger="snapshot_init",
                expected_epoch_id=None,
                through_turn_index=0,
                preserved_suffix_start_turn=1,
                base_snapshot_sha256=sha,
                base_snapshot_json={"sha": sha},
            )
            return "ok"
        except ContextEpochConflictError:
            return "conflict"

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = sorted(pool.map(lambda args: _init(*args), [(repo_a, "sha_a"), (repo_b, "sha_b")]))
    assert results == ["conflict", "ok"]

    epoch = repo_a.get_latest_context_epoch(conv_id)
    assert epoch is not None

    # 2. Two concurrent delta appends: exactly one succeeds.
    barrier2 = Barrier(2)

    def _delta(repo, idx: int) -> str:
        barrier2.wait()
        try:
            repo.append_context_epoch_delta(
                conversation_id=conv_id,
                context_epoch_id=epoch["context_epoch_id"],
                expected_snapshot_revision=epoch["snapshot_revision"],
                expected_delta_rev=0,
                delta_entry={"changes": [{"kind": "section", "section": "team_routing_context", "text": f"v{idx}"}]},
            )
            return "ok"
        except ContextEpochConflictError:
            return "conflict"

    with ThreadPoolExecutor(max_workers=2) as pool:
        delta_results = sorted(pool.map(lambda args: _delta(*args), [(repo_a, 1), (repo_b, 2)]))
    assert delta_results == ["conflict", "ok"]

    # 3. Delete between read and in-place rebake: stale rebake is rejected under Postgres READ COMMITTED.
    before_delete = repo_a.get_latest_context_epoch(conv_id)
    assert before_delete is not None
    repo_b.clear_stored_layer2_snapshots(conversation_id=conv_id, reason="memory_deleted")
    with pytest.raises(ContextEpochConflictError):
        repo_a.commit_context_epoch(
            conversation_id=conv_id,
            trigger="snapshot_rebake",
            expected_epoch_id=before_delete["context_epoch_id"],
            expected_snapshot_revision=before_delete["snapshot_revision"],
            expected_delta_rev=before_delete["delta_rev"],
            in_place_snapshot_only=True,
            base_snapshot_sha256="sha_stale",
            base_snapshot_json={"stale": True},
        )
    after = repo_a.get_latest_context_epoch(conv_id)
    assert after is not None
    assert after["base_snapshot_json"] is None
    assert after["rebake_required"] is True

    # 4. Concurrent delete while an open compaction commit is inserting a new active epoch on PostgreSQL:
    #    clear_stored_layer2_snapshots_in_tx must lock conversation_threads FOR UPDATE first, wait for
    #    the open commit, and then wipe the newly inserted active epoch row under READ COMMITTED.
    import json
    from threading import Event, Thread
    from storage.conversation_repository import clear_stored_layer2_snapshots_in_tx
    from storage.postgres_connection import connect_postgres
    from storage.sql_dialect import POSTGRES

    inserted_event = Event()
    release_commit_event = Event()
    delete_errors: list[BaseException] = []

    def _open_compaction_commit() -> None:
        with connect_postgres(dsn, pooled=False) as conn_a:
            conn_a.execute(
                "SELECT conversation_id FROM conversation_threads WHERE conversation_id = %s FOR UPDATE",
                (conv_id,),
            ).fetchone()
            max_idx_row = conn_a.execute(
                "SELECT COALESCE(MAX(epoch_index), 0) FROM conversation_context_epochs WHERE conversation_id = %s",
                (conv_id,),
            ).fetchone()
            next_idx = int((max_idx_row[0] if max_idx_row else 0) + 1)
            conn_a.execute(
                """
                INSERT INTO conversation_context_epochs (
                    context_epoch_id, conversation_id, epoch_index, owner_canonical_user_id,
                    trigger, status, through_turn_index, preserved_suffix_start_turn,
                    summary_json, summary_markdown, rehydration_manifest_json,
                    source_lengths_before_json, source_lengths_after_json,
                    created_at, updated_at, base_snapshot_sha256, base_snapshot_json,
                    delta_rev, deltas_json, snapshot_revision, rebake_required, rebake_reason
                ) VALUES (
                    %s, %s, %s, %s, 'batch_compaction', 'active', 2, 3,
                    '{}', '', '{}', '[]', '[]',
                    '2026-12-01T00:00:00+00:00', '2026-12-01T00:00:00+00:00',
                    'sha_open_commit', %s, 0, '[]', 5, 0, NULL
                )
                """,
                (
                    f"epoch_open_{run_tag}",
                    conv_id,
                    next_idx,
                    "person_pg",
                    json.dumps({"secret": "SECRET_DURING_OPEN_COMPACTION"}),
                ),
            )
            inserted_event.set()
            assert release_commit_event.wait(timeout=10.0)
            conn_a.commit()

    def _concurrent_delete() -> None:
        try:
            assert inserted_event.wait(timeout=10.0)
            with connect_postgres(dsn, pooled=False) as conn_b:
                conn_b.begin_write()
                clear_stored_layer2_snapshots_in_tx(
                    conn_b,
                    POSTGRES,
                    team_id=team_pg_live,
                    reason="memory_deleted_during_compaction",
                )
                conn_b.commit()
        except BaseException as exc:  # noqa: BLE001
            delete_errors.append(exc)

    t_commit = Thread(target=_open_compaction_commit, daemon=True)
    t_delete = Thread(target=_concurrent_delete, daemon=True)
    t_commit.start()
    t_delete.start()
    assert inserted_event.wait(timeout=10.0)
    # Wait briefly so the delete thread reaches the conversation_threads FOR UPDATE lock before commit.
    import time

    time.sleep(0.15)
    release_commit_event.set()
    t_commit.join(timeout=10.0)
    t_delete.join(timeout=10.0)
    assert not t_commit.is_alive()
    assert not t_delete.is_alive()
    assert delete_errors == []

    latest_after_race = repo_a.get_latest_context_epoch(conv_id)
    assert latest_after_race is not None
    assert latest_after_race["context_epoch_id"] == f"epoch_open_{run_tag}"
    assert latest_after_race["base_snapshot_json"] is None
    assert latest_after_race["rebake_required"] is True
    assert latest_after_race["rebake_reason"] == "memory_deleted_during_compaction"
    for row in repo_a.list_context_epochs(conv_id, limit=20):
        assert "SECRET_DURING_OPEN_COMPACTION" not in json.dumps(row.get("base_snapshot_json"))

    # 5. Deterministic forced-overlap deadlock tests on PostgreSQL 17:
    #    (a) Departure wipe vs team-wide wipe: lock conv_01 first on conn_1, start departure on
    #        thread 2, wait until pg_locks confirms thread 2 is blocked on a Lock, then lock
    #        conv_09 on conn_1. On code that locks person threads before team threads this
    #        deterministically raises DeadlockDetected; with single-pass sorted locking it succeeds.
    #    (b) Departure wipe vs prune_expired (expired personal fact + expired team fact).
    #    (c) hold_person_records vs personal memory deletion (delete_usermem).
    from datetime import datetime, timezone
    from storage.person_departure_repository import PersonDepartureRepository
    from storage.pinned_memory_changes import MemoryWriter
    from storage.pinned_memory_repository import create_pinned_memory_repository
    from storage.postgres_connection import PINNED_MEMORY_WRITE_LOCK_KEY

    def _wait_for_lock_waiter(
        conn_obs,
        *,
        locktype: str | None = None,
        advisory_key: int | None = None,
        min_waiters: int = 1,
        timeout_s: float = 5.0,
    ) -> bool:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if advisory_key is not None:
                key_hi = (advisory_key >> 32) & 0xFFFFFFFF
                key_lo = advisory_key & 0xFFFFFFFF
                row = conn_obs.execute(
                    """
                    SELECT COUNT(DISTINCT l.pid)
                    FROM pg_locks l
                    JOIN pg_stat_activity a ON a.pid = l.pid
                    WHERE NOT l.granted
                      AND l.locktype = 'advisory'
                      AND a.datname = current_database()
                      AND l.classid = %s
                      AND l.objid = %s
                      AND l.objsubid = 1
                    """,
                    (key_hi, key_lo),
                ).fetchone()
            elif locktype:
                row = conn_obs.execute(
                    """
                    SELECT COUNT(DISTINCT l.pid)
                    FROM pg_locks l
                    JOIN pg_stat_activity a ON a.pid = l.pid
                    WHERE NOT l.granted
                      AND l.locktype = %s
                      AND a.datname = current_database()
                    """,
                    (locktype,),
                ).fetchone()
            else:
                row = conn_obs.execute(
                    """
                    SELECT COUNT(DISTINCT l.pid)
                    FROM pg_locks l
                    JOIN pg_stat_activity a ON a.pid = l.pid
                    WHERE NOT l.granted
                      AND a.datname = current_database()
                    """
                ).fetchone()
            if row is not None and int(row[0] or 0) >= min_waiters:
                conn_obs.rollback()
                return True
            # End the read transaction so PostgreSQL refreshes pg_stat_activity for newly opened backends.
            conn_obs.rollback()
            time.sleep(0.02)
        return False

    team_dl = f"team_dl_{run_tag}"
    departing_person = f"person_dl_last_{run_tag}"
    departures = PersonDepartureRepository(settings)
    mem_repo = create_pinned_memory_repository(settings)
    dl_conv_ids: list[str] = []
    for idx in range(1, 10):
        cid = f"conv_dl_{run_tag}_{idx:02d}"
        owner = departing_person if idx == 9 else f"person_dl_{run_tag}_{idx:02d}"
        dl_conv_ids.append(cid)
        repo_a.ensure_thread(
            conversation_id=cid,
            team_id=team_dl,
            owner_canonical_user_id=owner,
            owner_agent_id="lead_dl",
            owner_agent_name="Lead",
            owner_named_agent_type="TeamArchitect",
            requester_name=owner,
            requester_id=owner,
            root_task_id=f"task_dl_{run_tag}_{idx:02d}",
        )
        repo_a.commit_context_epoch(
            conversation_id=cid,
            trigger="snapshot_init",
            expected_epoch_id=None,
            through_turn_index=0,
            preserved_suffix_start_turn=1,
            owner_canonical_user_id=owner,
            base_snapshot_sha256=f"sha_dl_{run_tag}_{idx:02d}",
            base_snapshot_json={"idx": idx},
        )

    # 5a. Forced overlap: conn_holder locks conv_01 -> departure starts and blocks on conv_01
    #     WITHOUT holding conv_09 -> conn_holder locks conv_09 cleanly -> no deadlock.
    dl_errors: list[BaseException] = []

    def _run_departure_disabled() -> None:
        try:
            departures.clear_departed_person_snapshots_and_briefs(
                team_dl,
                departing_person,
                standing="disabled",
                at=datetime(2026, 12, 1, tzinfo=timezone.utc),
            )
        except BaseException as exc:  # noqa: BLE001
            dl_errors.append(exc)

    with connect_postgres(dsn, pooled=False) as conn_holder, connect_postgres(dsn, pooled=False) as conn_obs:
        conn_holder.execute(
            "SELECT conversation_id FROM conversation_threads WHERE conversation_id = %s FOR UPDATE",
            (dl_conv_ids[0],),
        ).fetchone()
        t_dep = Thread(target=_run_departure_disabled, daemon=True)
        t_dep.start()
        assert _wait_for_lock_waiter(conn_obs)
        # On the old two-wipe code, t_dep already held conv_09 and blocked on conv_01, so locking
        # conv_09 here immediately deadlocked. With single-pass sorted locking, this acquires cleanly.
        conn_holder.execute(
            "SELECT conversation_id FROM conversation_threads WHERE conversation_id = %s FOR UPDATE",
            (dl_conv_ids[-1],),
        ).fetchone()
        clear_stored_layer2_snapshots_in_tx(
            conn_holder,
            POSTGRES,
            team_id=team_dl,
            reason="coremem_deleted_forced_overlap",
            threads_already_locked=True,
        )
        conn_holder.commit()
    t_dep.join(timeout=15.0)
    assert not t_dep.is_alive()
    assert dl_errors == []
    for cid in dl_conv_ids:
        ep = repo_a.get_latest_context_epoch(cid)
        assert ep is not None
        assert ep["base_snapshot_json"] is None
        assert ep["rebake_required"] is True

    # 5b. Departure vs prune_expired (expired personal fact followed by expired team fact):
    #     verify both serialize cleanly on PINNED_MEMORY_WRITE_LOCK_KEY and sorted thread locks.
    writer = MemoryWriter.system(team_dl)
    for idx, cid in enumerate(dl_conv_ids, start=1):
        ep_cur = repo_a.get_latest_context_epoch(cid)
        assert ep_cur is not None
        repo_a.commit_context_epoch(
            conversation_id=cid,
            trigger="snapshot_rebake",
            expected_epoch_id=ep_cur["context_epoch_id"],
            expected_snapshot_revision=ep_cur["snapshot_revision"],
            expected_delta_rev=ep_cur["delta_rev"],
            in_place_snapshot_only=True,
            base_snapshot_sha256=f"sha_dl_b_{run_tag}_{idx:02d}",
            base_snapshot_json={"idx": idx, "round": "b"},
        )
    mem_repo.create_usermem(
        canonical_user_id=departing_person,
        fact_text="Expired personal fact",
        capacity=50,
        invalid_after_utc="2020-01-01T00:00:00+00:00",
        writer=writer,
    )
    mem_repo.create_coremem(
        team_id=team_dl,
        fact_text="Expired team fact",
        capacity=50,
        invalid_after_utc="2020-01-01T00:00:00+00:00",
        writer=writer,
    )
    prune_errors: list[BaseException] = []

    def _run_prune_expired() -> None:
        try:
            mem_repo.prune_expired(now_utc="2026-12-01T00:00:00+00:00")
        except BaseException as exc:  # noqa: BLE001
            prune_errors.append(exc)

    def _run_departure_removed() -> None:
        try:
            departures.clear_departed_person_snapshots_and_briefs(
                team_dl,
                departing_person,
                standing="removed",
                at=datetime(2026, 12, 1, tzinfo=timezone.utc),
            )
        except BaseException as exc:  # noqa: BLE001
            prune_errors.append(exc)

    # Hold PINNED_MEMORY_WRITE_LOCK_KEY on conn_gate and wait until BOTH prune_expired and
    # clear_departed_person_snapshots_and_briefs are blocked on this exact advisory key in this database.
    with connect_postgres(dsn, pooled=False) as conn_gate, connect_postgres(dsn, pooled=False) as conn_obs:
        conn_gate.execute("SELECT pg_advisory_xact_lock(%s)", (PINNED_MEMORY_WRITE_LOCK_KEY,))
        t_prune = Thread(target=_run_prune_expired, daemon=True)
        t_dep_rm = Thread(target=_run_departure_removed, daemon=True)
        t_prune.start()
        t_dep_rm.start()
        assert _wait_for_lock_waiter(
            conn_obs,
            advisory_key=PINNED_MEMORY_WRITE_LOCK_KEY,
            min_waiters=2,
        )
        conn_gate.commit()
    t_prune.join(timeout=15.0)
    t_dep_rm.join(timeout=15.0)
    assert not t_prune.is_alive()
    assert not t_dep_rm.is_alive()
    assert prune_errors == []

    # 5c. hold_person_records vs personal memory deletion (delete_usermem):
    #     hold PINNED_MEMORY_WRITE_LOCK_KEY while deleting the personal fact and locking conv_09,
    #     confirm hold_person_records waits on the advisory lock before touching threads or memory rows.
    um_created = mem_repo.create_usermem(
        canonical_user_id=departing_person,
        fact_text="Personal fact deleted concurrently with hold",
        capacity=50,
        writer=writer,
    )
    hold_errors: list[BaseException] = []

    def _run_hold() -> None:
        try:
            departures.hold_person_records(
                team_dl,
                departing_person,
                at=datetime(2026, 12, 1, tzinfo=timezone.utc),
            )
        except BaseException as exc:  # noqa: BLE001
            hold_errors.append(exc)

    with connect_postgres(dsn, pooled=False) as conn_del, connect_postgres(dsn, pooled=False) as conn_obs:
        conn_del.execute("SELECT pg_advisory_xact_lock(%s)", (PINNED_MEMORY_WRITE_LOCK_KEY,))
        conn_del.execute(
            "DELETE FROM pinned_memory_facts_active WHERE bank = 'usermem' AND canonical_user_id = %s AND memory_id = %s",
            (departing_person, um_created.fact.memory_id),
        )
        t_hold = Thread(target=_run_hold, daemon=True)
        t_hold.start()
        assert _wait_for_lock_waiter(
            conn_obs,
            advisory_key=PINNED_MEMORY_WRITE_LOCK_KEY,
            min_waiters=1,
        )
        # Now lock the departing person's thread (matching delete_usermem's exact order); must not deadlock.
        clear_stored_layer2_snapshots_in_tx(
            conn_del,
            POSTGRES,
            owner_canonical_user_id=departing_person,
            reason="usermem_deleted_concurrent_with_hold",
        )
        conn_del.commit()
    t_hold.join(timeout=15.0)
    assert not t_hold.is_alive()
    assert hold_errors == []

    # Deadlock-freedom proof: delete_conversation_turn_batch_in_tx locking task_working_briefs
    # concurrently with clear_stored_layer2_snapshots_in_tx (during coremem delete) never deadlocks.
    import uuid as _uuid

    conv_prune = f"pg_prune_{_uuid.uuid4().hex[:8]}"
    repo_a.ensure_thread(
        conversation_id=conv_prune,
        team_id=team_dl,
        owner_canonical_user_id=departing_person,
        owner_agent_id="lead",
        owner_agent_name="TeamArchitect",
        requester_name="User",
        requester_id=departing_person,
        root_task_id=f"{conv_prune}_t1",
    )
    repo_a.append_turn(
        conversation_id=conv_prune,
        task_id=f"{conv_prune}_t1",
        followup_to_task_id=None,
        owner_agent_id="lead",
        requester_name="User",
        requester_id=departing_person,
        correlation_id="c_prune",
        problem_text="Prune turn",
        task_status="completed",
        owner_canonical_user_id=departing_person,
    )
    repo_a.upsert_working_brief(
        lineage_key=f"{conv_prune}_t1",
        owner_agent_id="lead",
        task_id=f"{conv_prune}_t1",
        root_task_id=f"{conv_prune}_t1",
        conversation_id=conv_prune,
        team_id=team_dl,
        owner_canonical_user_id=departing_person,
        context_epoch_id=None,
        base_snapshot_sha256=None,
        active_topic="general",
        brief_json={"schema_version": 1},
        brief_markdown="Prune brief",
    )
    cm_created = mem_repo.create_coremem(
        team_id=team_dl,
        fact_text="Core rule to delete concurrently with turn pruning.",
        capacity=50,
        writer=writer,
    )
    del_errors: list[BaseException] = []

    def _run_coremem_delete() -> None:
        try:
            mem_repo.delete_coremem(
                team_id=team_dl,
                memory_id=cm_created.fact.memory_id,
                writer=writer,
            )
        except BaseException as exc:  # noqa: BLE001
            del_errors.append(exc)

    with connect_postgres(dsn, pooled=False) as conn_prune:
        # Hold row lock on task_working_briefs first (matching delete_conversation_turn_batch_in_tx).
        conn_prune.execute(
            "DELETE FROM task_working_briefs WHERE conversation_id = %s",
            (conv_prune,),
        )
        t_del = Thread(target=_run_coremem_delete, daemon=True)
        t_del.start()
        # delete_coremem must complete cleanly WITHOUT blocking on task_working_briefs!
        t_del.join(timeout=10.0)
        assert not t_del.is_alive(), "delete_coremem blocked on task_working_briefs lock!"
        conn_prune.commit()
    assert del_errors == []


def test_postgres_conversation_repository_emits_postgres_sql_for_epoch_cas_and_working_briefs(
    tmp_path: Path, monkeypatch
) -> None:
    executed: list[tuple[str, object]] = []

    class _RecordingCursor:
        def __init__(self) -> None:
            self.description = None
            self.rowcount = 1

        def execute(self, query, params=None) -> None:
            executed.append((str(query), params))
            if (
                "COALESCE(MAX(epoch_index)" in query
                or "SELECT 1 FROM conversation_threads" in query
            ):
                self.description = [("val",)]
            else:
                self.description = None

        def fetchone(self):
            if self.description:
                return (1,)
            return None

        def fetchall(self):
            return []

    class _RecordingConnection:
        def cursor(self):
            return _RecordingCursor()

        def commit(self) -> None:
            return None

        def rollback(self) -> None:
            return None

        def close(self) -> None:
            return None

    monkeypatch.setattr(
        "storage.postgres_connection._connect_psycopg",
        lambda dsn: _RecordingConnection(),
    )
    settings = resolve_storage_settings(
        {
            "backend": "postgres",
            "postgres": {"dsn": "postgresql://team:secret@db/team_agents"},
        },
        base_dir=str(tmp_path),
    )
    repo = create_conversation_repository(
        settings,
        logger=logging.getLogger("test"),
        artifacts_dir=tmp_path / "conversation_artifacts",
    )
    executed.clear()

    repo.commit_context_epoch(
        conversation_id="conv_pg",
        trigger="batch_compaction",
        expected_epoch_id=None,
        through_turn_index=4,
        preserved_suffix_start_turn=5,
        base_snapshot_sha256="sha_pg",
        base_snapshot_json={"schema_version": 1},
        topic_states={"active_topic": "general", "topics": {}},
        thread_compaction_update={"summarized_through_turn_index": 4},
    )
    repo.clear_stored_layer2_snapshots(team_id="team_pg", reason="person_departure")
    repo.upsert_working_brief(
        lineage_key="root_pg",
        owner_agent_id="lead_pg",
        task_id="root_pg",
        root_task_id="root_pg",
        conversation_id="conv_pg",
        team_id="team_pg",
        owner_canonical_user_id="person_pg",
        context_epoch_id="epoch_pg",
        base_snapshot_sha256="sha_pg",
        active_topic="general",
        brief_json={"active_topic": "general"},
        brief_markdown="Brief",
    )
    repo.delete_working_brief(lineage_key="root_pg", owner_agent_id="lead_pg")

    sql_text = "\n".join(query for query, _ in executed)
    assert "FOR UPDATE" in sql_text
    assert "SET base_snapshot_json = NULL, deltas_json = NULL" in sql_text
    assert "UPDATE task_working_briefs" not in sql_text
    assert "INSERT INTO task_working_briefs" in sql_text
    assert "ON CONFLICT (lineage_key, owner_agent_id) DO UPDATE" in sql_text
    assert "?" not in sql_text


def test_commit_context_epoch_refuses_pruned_turns_and_deleted_thread(tmp_path: Path) -> None:
    """Off-lane compaction must fail CAS if history cleanup deleted the thread or compacted turns."""
    from storage.conversation_repository import (
        ContextEpochConflictError,
        prune_conversation_turns_for_cleanup_in_tx,
    )

    store = ConversationStore(
        db_path=str(tmp_path / "prune_race.db"),
        artifacts_dir=tmp_path / "conversation_artifacts",
    )
    store.ensure_thread(
        conversation_id="conv_prune_race",
        team_id="team_alpha",
        owner_canonical_user_id="alice",
        owner_agent_id="lead_1",
        owner_agent_name="Lead",
        requester_name="Alice",
        requester_id="alice",
        root_task_id="t1",
    )
    for idx in (1, 2, 3):
        store.append_turn(
            conversation_id="conv_prune_race",
            task_id=f"t{idx}",
            followup_to_task_id=f"t{idx - 1}" if idx > 1 else None,
            owner_agent_id="lead_1",
            requester_name="Alice",
            requester_id="alice",
            correlation_id=f"c{idx}",
            problem_text=f"Turn {idx}",
            task_status="completed",
        )
    # Cleanup deletes turns 1..2 while compaction was in flight expecting t1, t2.
    with store._repository._write() as conn:
        matched, _counts = prune_conversation_turns_for_cleanup_in_tx(
            conn,
            store._repository._dialect,
            conversation_id="conv_prune_race",
            through_turn_index=2,
            selected_at="2099-01-01T00:00:00+00:00",
            keep_from=None,
            existing_tables={"conversation_threads", "conversation_task_links", "conversation_context_epochs"},
        )
        assert matched is True

    with pytest.raises(ContextEpochConflictError):
        store.commit_context_epoch(
            conversation_id="conv_prune_race",
            trigger="batch_compaction",
            expected_epoch_id=None,
            through_turn_index=2,
            preserved_suffix_start_turn=3,
            summary_markdown="Stale compaction of deleted turns",
            expected_compacted_task_ids=["t1", "t2"],
        )
    assert store.get_latest_context_epoch("conv_prune_race") is None

    # Now prune the remaining turn (which deletes the thread row too) and verify thread guard.
    with store._repository._write() as conn:
        prune_conversation_turns_for_cleanup_in_tx(
            conn,
            store._repository._dialect,
            conversation_id="conv_prune_race",
            through_turn_index=3,
            selected_at="2099-01-01T00:00:00+00:00",
            keep_from=None,
            existing_tables={"conversation_threads", "conversation_task_links", "conversation_context_epochs"},
        )
    with pytest.raises(ContextEpochConflictError):
        store.commit_context_epoch(
            conversation_id="conv_prune_race",
            trigger="snapshot_init",
            expected_epoch_id=None,
            through_turn_index=0,
            preserved_suffix_start_turn=1,
            base_snapshot_sha256="sha_orphan",
            base_snapshot_json={"facts": []},
        )


def test_clear_stored_layer2_snapshots_clears_upgraded_epochs_with_null_owner(
    tmp_path: Path,
) -> None:
    """Deleting a person's user memory clears upgraded epoch rows even when epoch.owner_canonical_user_id is NULL."""
    import sqlite3

    db_path = str(tmp_path / "null_owner_epoch.db")
    store = ConversationStore(
        db_path=db_path,
        artifacts_dir=tmp_path / "conversation_artifacts",
    )
    store.ensure_thread(
        conversation_id="conv_legacy_owner",
        team_id="team_alpha",
        owner_canonical_user_id="alice",
        owner_agent_id="lead_1",
        owner_agent_name="Lead",
        requester_name="Alice",
        requester_id="alice",
        root_task_id="t1",
    )
    epoch = store.commit_context_epoch(
        conversation_id="conv_legacy_owner",
        trigger="snapshot_init",
        expected_epoch_id=None,
        through_turn_index=0,
        preserved_suffix_start_turn=1,
        base_snapshot_sha256="sha_alice_secret",
        base_snapshot_json={"usermem": ["Alice secret PIN 9999"]},
        delta_rev=0,
        deltas=[],
    )
    # Simulate an upgraded database row where owner_canonical_user_id was NULL on the epoch.
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "UPDATE conversation_context_epochs SET owner_canonical_user_id = NULL WHERE context_epoch_id = ?",
            (epoch["context_epoch_id"],),
        )
        conn.commit()

    cleared = store.clear_stored_layer2_snapshots(
        owner_canonical_user_id="alice",
        reason="usermem_deleted",
    )
    assert cleared == 1
    refreshed = store.get_latest_context_epoch("conv_legacy_owner")
    assert refreshed is not None
    assert refreshed["base_snapshot_json"] is None
    assert refreshed["deltas"] == []
    assert refreshed["rebake_required"] is True
    assert refreshed["snapshot_revision"] > epoch["snapshot_revision"]


@pytest.mark.live
@pytest.mark.postgres
def test_live_postgres_cleanup_pinned_delete_and_epoch_commit_lock_order_no_deadlock(
    tmp_path: Path,
) -> None:
    """Concurrent cleanup, pinned memory deletion, and epoch commits on PostgreSQL must never deadlock."""
    import os
    from concurrent.futures import ThreadPoolExecutor
    from storage.pinned_memory_changes import MemoryWriter
    from storage.pinned_memory_repository import create_pinned_memory_repository

    dsn = os.environ.get("LIVE_TEST_POSTGRES_DSN", "").strip()
    if not dsn:
        pytest.skip("LIVE_TEST_POSTGRES_DSN not set")

    settings = resolve_storage_settings(
        {"backend": "postgres", "postgres": {"dsn": dsn}},
        base_dir=str(tmp_path),
    )
    store = ConversationStore(
        db_path=str(tmp_path / "unused.db"),
        artifacts_dir=tmp_path / "artifacts",
        storage_settings=settings,
    )
    pinned = create_pinned_memory_repository(settings, logger=logging.getLogger("test.pg_lock"))

    team_id = f"team_pg_lock_{tmp_path.name}"
    person_id = f"alice_{tmp_path.name}"
    conv_ids = [f"conv_pg_lock_{tmp_path.name}_{i}" for i in range(4)]
    for cid in conv_ids:
        store.ensure_thread(
            conversation_id=cid,
            team_id=team_id,
            owner_canonical_user_id=person_id,
            owner_agent_id="lead_1",
            owner_agent_name="Lead",
            requester_name="Alice",
            requester_id=person_id,
            root_task_id=f"{cid}_t1",
        )
        for idx in (1, 2, 3):
            store.append_turn(
                conversation_id=cid,
                task_id=f"{cid}_t{idx}",
                followup_to_task_id=f"{cid}_t{idx - 1}" if idx > 1 else None,
                owner_agent_id="lead_1",
                requester_name="Alice",
                requester_id=person_id,
                correlation_id=f"{cid}_c{idx}",
                problem_text=f"PG turn {idx}",
                task_status="completed",
            )
        store.commit_context_epoch(
            conversation_id=cid,
            trigger="snapshot_init",
            expected_epoch_id=None,
            through_turn_index=0,
            preserved_suffix_start_turn=1,
            owner_canonical_user_id=person_id,
            base_snapshot_sha256="sha_init",
            base_snapshot_json={"facts": ["v1"]},
        )

    writer = MemoryWriter.system(team_id)
    mem_records = [
        pinned.create_coremem(
            team_id=team_id,
            fact_text=f"PG lock memory {i}",
            capacity=50,
            writer=writer,
        )
        for i in range(4)
    ]

    errors: list[Exception] = []

    def _delete_memories() -> None:
        try:
            for rec in mem_records:
                pinned.delete_coremem(
                    team_id=team_id,
                    memory_id=rec.fact.memory_id,
                    writer=writer,
                )
        except Exception as exc:
            errors.append(exc)

    def _rebake_epochs() -> None:
        from storage.conversation_repository import ContextEpochConflictError

        try:
            for cid in conv_ids:
                for _ in range(3):
                    ep = store.get_latest_context_epoch(cid)
                    if ep is None:
                        continue
                    try:
                        store.commit_context_epoch(
                            conversation_id=cid,
                            trigger="layer2_rebake",
                            expected_epoch_id=ep["context_epoch_id"],
                            expected_snapshot_revision=ep["snapshot_revision"],
                            expected_delta_rev=ep["delta_rev"],
                            base_snapshot_sha256="sha_rebaked",
                            base_snapshot_json={"facts": ["v2"]},
                            delta_rev=0,
                            deltas=[],
                            rebake_required=False,
                            in_place_snapshot_only=True,
                        )
                    except ContextEpochConflictError:
                        continue
        except Exception as exc:
            errors.append(exc)

    def _prune_first_turns() -> None:
        from storage.conversation_repository import prune_conversation_turns_for_cleanup_in_tx

        try:
            for cid in sorted(conv_ids):
                with store._repository._write() as conn:
                    prune_conversation_turns_for_cleanup_in_tx(
                        conn,
                        store._repository._dialect,
                        conversation_id=cid,
                        through_turn_index=1,
                        selected_at="2099-01-01T00:00:00+00:00",
                        keep_from=None,
                        existing_tables={
                            "conversation_threads",
                            "conversation_task_links",
                            "conversation_context_epochs",
                        },
                    )
        except Exception as exc:
            errors.append(exc)

    with ThreadPoolExecutor(max_workers=3) as pool:
        futs = [
            pool.submit(_delete_memories),
            pool.submit(_rebake_epochs),
            pool.submit(_prune_first_turns),
        ]
        for fut in futs:
            fut.result()

    assert errors == [], f"Unexpected PostgreSQL concurrency errors: {errors}"
