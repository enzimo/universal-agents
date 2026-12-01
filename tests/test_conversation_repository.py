import logging
import sqlite3
from pathlib import Path

from tests.postgres_test_helpers import patch_fake_postgres
from storage.config import resolve_storage_settings
from storage.conversation_repository import create_conversation_repository


def test_conversation_repository_roundtrips_threads_turns_and_delivery(tmp_path: Path) -> None:
    settings = resolve_storage_settings(
        {"backend": "sqlite", "sqlite": {"path": "runtime/task_history.db"}},
        base_dir=str(tmp_path),
    )
    repo = create_conversation_repository(settings, logger=logging.getLogger("test"), artifacts_dir=Path(settings.sqlite_path or '.').parent / "conversation_artifacts")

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
    repo = create_conversation_repository(settings, logger=logging.getLogger("test"), artifacts_dir=Path(settings.sqlite_path or '.').parent / "conversation_artifacts")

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


def test_conversation_repository_accepts_postgres_when_driver_is_available(tmp_path: Path, monkeypatch) -> None:
    settings = resolve_storage_settings(
        {
            "backend": "postgres",
            "postgres": {"dsn": "postgresql://team:secret@db/team_agents"},
        },
        base_dir=str(tmp_path),
    )
    patch_fake_postgres(monkeypatch)

    repo = create_conversation_repository(settings, logger=logging.getLogger("test"), artifacts_dir=Path(settings.sqlite_path or '.').parent / "conversation_artifacts")
    assert repo is not None


def test_long_texts_go_to_the_instance_layouts_folder_not_beside_the_database(tmp_path: Path) -> None:
    """The folder comes from InstanceLayout for every backend; nothing guesses it from a path."""

    from runtime_settings.instance_layout import InstanceLayout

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
        repo.create_context_epoch(
            conversation_id="conv_cap_a",
            trigger="post_turn",
            through_turn_index=index,
            preserved_suffix_start_turn=index + 1,
            summary_json={"delta_version": 1, "added": {"goals": [f"Goal {index}"]}},
            summary_markdown=f"Summary {index}",
        )
    repo.create_context_epoch(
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

    next_epoch = repo.create_context_epoch(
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

        def execute(self, query, params=None) -> None:
            executed.append((str(query), params))
            if "SELECT 1" in query or "COALESCE(MAX(epoch_index)" in query:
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

    repo.get_recent_turns("conv_pg", include_pending_delivery=False, after_turn_index=7)
    repo.create_context_epoch(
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
