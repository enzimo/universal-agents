"""TeamLead cleans up a person's own chat history (custom_agents.history_cleanup).

Real Cedar, the SQLite access store and the manager's real conversation and
task stores. Covers: choosing which turns and tasks a clean-up deletes; the
staged plan and its review card (conversation titles while waiting, only ids,
dates and counts once decided); without the person's standing permission
``apply_change`` waits for the person in the Inbox, with it the clean-up
applies at once and records the grant used; what the manager deletes for a
whole and a partly deleted conversation (turns, summaries, tags, saved tool
outputs and their files, memory-review jobs, finished tasks and the tasks
delegated from them) and what it keeps (the conversation asked in, newer
turns, other people's records); a plan whose history changed is refused;
running the manager's part again deletes nothing more; another person's
conversation, the conversation being answered in, workers and work for no
person are refused; with authorization off the person's agreement applies
it; and a follow-up to a deleted conversation starts it afresh.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

# Runtime composition installs the cycle-free catalog lookup the services use.
from custom_agents import agent_catalog as _agent_catalog  # noqa: F401
from access_control.entities import agent_type_id
from runtime_settings.instance_config import GatewayInstanceConfig
from custom_agents import access_runtime
from custom_agents.conversation_runtime import ensure_task_conversation_context
from custom_agents.history_cleanup import (
    HISTORY_CLEANUP_TOOL_ID,
    HistoryCleanupRefused,
    finish_unfinished_history_cleanups,
    followup_conversation_deleted,
    stage_history_cleanup,
)
from custom_messages.contracts.access_v2 import (
    AccessLevel,
    AccessRequestStatus,
    ChangeApprovalMode,
    GrantV1,
    SubjectKind,
    SubjectRefV1,
    TargetKind,
    TargetRefV1,
)
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType
from storage.access_repository import AccessRepository
from storage.conversation_repository import create_conversation_repository
from storage.history_cleanup_repository import (
    ConversationSelectionV1,
    HistoryCleanupRepository,
    OrderStatus,
    TaskRow,
    TurnRow,
    select_conversation_turns,
    task_ids_to_delete,
)
from storage.task_archive_repository import create_task_archive_repository
from tests.change_approval_support import (
    ToolCall,
    change_agent,
    decide,
    needs_cedar,
    owner,
    run_apply_change,
    stored_request,
    use_signed_contexts,
)

TEAM = "team_history_cleanup"
LEAD = "TeamArchitect"
OTHER = "person_other"
NOW = datetime.now(timezone.utc)
CURRENT = "conversation_change"  # the conversation the test task is answering in (SignedTaskManager)


@pytest.fixture(autouse=True)
def _signed_task_contexts(monkeypatch: pytest.MonkeyPatch):
    use_signed_contexts(monkeypatch)
    yield
    access_runtime._runtime_access.cache_clear()


class _NoPause(ToolCall):
    def interrupt(self, name: str, reason: Any = None) -> Any:
        raise AssertionError(f"unexpected pause for approval: {reason}")


def _days(days: float) -> str:
    return (NOW - timedelta(days=days)).isoformat()


def _agent(tmp_path: Path, *, authorization_enabled: bool = True, is_team_lead: bool = True) -> SimpleNamespace:
    root = tmp_path / "instance"
    config = GatewayInstanceConfig.create(
        instance_name="history-cleanup-test", instance_root=str(root), team_id=TEAM, timezone="UTC"
    )
    path = config.save(root / "instance_config.yaml")
    agent = change_agent(config, path, authorization_enabled=authorization_enabled, is_team_lead=is_team_lead)
    agent.task_manager.operations_runtime = SimpleNamespace(run_sync=lambda op, *args, **kwargs: op(*args, **kwargs))
    agent.stores.conversation_store = create_conversation_repository(
        config.manager_storage_settings, artifacts_dir=config.layout.conversation_artifacts_dir
    )
    agent.storage = config.manager_storage_settings
    return agent


def _person(agent: SimpleNamespace) -> str:
    return agent.task_manager.person_id


def _sql(agent: SimpleNamespace, query: str, params: tuple[Any, ...] = ()) -> list[sqlite3.Row]:
    with sqlite3.connect(agent.storage.sqlite_path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(query, params).fetchall()
        conn.commit()
    return rows


def _seed(agent: SimpleNamespace, person: str, conversation_id: str, title: str, ages: list[float]) -> list[str]:
    """One conversation of ``person`` with a turn per age (days ago), each with a saved output and a delegated task."""

    repo = agent.stores.conversation_store
    archive = create_task_archive_repository(agent.storage)
    repo.ensure_thread(
        conversation_id=conversation_id,
        team_id=agent.team_id,
        owner_agent_id=agent.id,
        owner_agent_name=LEAD,
        requester_name=None,
        requester_id=None,
        root_task_id=f"{conversation_id}_t1",
        subject_preview=title,
        owner_canonical_user_id=person,
    )
    task_ids = []
    for index, age in enumerate(ages, start=1):
        task_id = f"{conversation_id}_t{index}"
        task_ids.append(task_id)
        repo.append_turn(
            conversation_id=conversation_id,
            task_id=task_id,
            followup_to_task_id=None,
            owner_agent_id=agent.id,
            requester_name=None,
            requester_id=None,
            correlation_id=None,
            problem_text=f"{title} question {index}",
            owner_canonical_user_id=person,
        )
        repo.update_turn_completion(
            task_id=task_id, task_status="completed", final_answer_text=f"answer {index}", turn_summary_text="summary"
        )
        artifact = repo.offload_large_text(
            conversation_id=conversation_id, task_id=task_id, artifact_type="tool_output", raw_text="output " * 40,
            summary_text="tool output",
        )
        for archived, parent in ((task_id, None), (f"{task_id}_sub", task_id)):
            archive.save_completed_task(
                archive_id=f"archive_{archived}",
                task_id=archived,
                owner_agent_id=agent.id,
                owner_agent_name=LEAD,
                team_id=agent.team_id,
                task_json=json.dumps({"task_id": archived, "parent_task_id": parent}),
                status="completed",
                owner_canonical_user_id=person,
            )
        when = _days(age)
        _sql(agent, "UPDATE conversation_task_links SET created_at=?, updated_at=? WHERE task_id=?", (when, when, task_id))
        _sql(agent, "UPDATE completed_tasks SET timestamp=? WHERE task_id IN (?, ?)", (when, task_id, f"{task_id}_sub"))
        _sql(agent, "UPDATE conversation_artifacts SET created_at=? WHERE artifact_id=?", (when, artifact["artifact_id"]))
    repo.commit_context_epoch(
        conversation_id=conversation_id,
        trigger="test",
        through_turn_index=len(ages),
        preserved_suffix_start_turn=len(ages) + 1,
        summary_markdown=f"{title} summary",
    )
    repo.update_thread_compaction(conversation_id, synopsis_markdown=f"{title} synopsis", summarized_through_turn_index=len(ages))
    return task_ids


def _stage(agent: SimpleNamespace, **kwargs: Any) -> dict[str, Any]:
    from custom_tools.runtime_context import set_agent_ref

    set_agent_ref(agent)
    return stage_history_cleanup(agent, **kwargs)


def _give_standing_permission(agent: SimpleNamespace) -> GrantV1:
    service = access_runtime.runtime_requests(agent).service
    person = owner(agent)
    return service.grant_by_person(
        person,
        GrantV1(
            grant_id="new",
            team_id=agent.team_id,
            subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=agent_type_id(agent.team_id, LEAD)),
            target=TargetRefV1(kind=TargetKind.TOOL, id=HISTORY_CLEANUP_TOOL_ID),
            level=AccessLevel.FULL,
            granted_by=SubjectRefV1(kind=SubjectKind.USER, id=person.person_id),
            created_at_utc=NOW,
            for_person_id=person.person_id,
        ),
    )


def _turn_ids(agent: SimpleNamespace, conversation_id: str) -> list[str]:
    return [row["task_id"] for row in _sql(agent, "SELECT task_id FROM conversation_task_links WHERE conversation_id=? ORDER BY turn_index", (conversation_id,))]


def _task_ids(agent: SimpleNamespace) -> set[str]:
    return {row["task_id"] for row in _sql(agent, "SELECT task_id FROM completed_tasks")}


# -- choosing what to delete ---------------------------------------------------------------


def _turn(conversation_id: str, index: int, age: float, status: str = "completed") -> TurnRow:
    return TurnRow(conversation_id, "title", f"{conversation_id}_{index}", index, status, _days(age), _days(age), 10)


def test_selection_deletes_the_oldest_turns_and_keeps_newer_ones_running_and_excluded() -> None:
    turns = [
        _turn("old", 1, 400), _turn("old", 2, 380),
        _turn("mixed", 1, 300), _turn("mixed", 2, 10),
        _turn("new", 1, 5),
        _turn("busy", 1, 400), _turn("busy", 2, 0.1, status="in_progress"),
        _turn("asked_in", 1, 400),
    ]
    selections, left_out = select_conversation_turns(
        turns, limit_at=_days(100), selected_at=NOW.isoformat(), excluded=["asked_in"]
    )
    by_id = {item.conversation_id: item for item in selections}
    assert set(by_id) == {"old", "mixed"}
    assert by_id["old"].whole and by_id["old"].through_turn_index == 2 and by_id["old"].latest_task_id == "old_2"
    assert not by_id["mixed"].whole and by_id["mixed"].through_turn_index == 1
    assert by_id["mixed"].keep_from == _days(10)
    assert left_out == ["asked_in", "busy"]


@needs_cedar
@pytest.mark.parametrize("status", ["paused", "accepted", "in_progress"])
def test_old_unfinished_work_keeps_its_conversation_out_of_cleanup(tmp_path: Path, status: str) -> None:
    agent = _agent(tmp_path)
    _seed(agent, _person(agent), "waiting", "Waiting for a decision", [2])
    _sql(agent, "DELETE FROM completed_tasks")
    _sql(agent, "UPDATE conversation_task_links SET task_status=? WHERE conversation_id=?", (status, "waiting"))

    with pytest.raises(HistoryCleanupRefused, match="Work is still running"):
        _stage(agent, what="conversations", conversation_ids=["waiting"])
    assert _turn_ids(agent, "waiting") == ["waiting_t1"]


@needs_cedar
def test_a_turn_that_becomes_unfinished_after_staging_prevents_apply(tmp_path: Path) -> None:
    agent = _agent(tmp_path, authorization_enabled=False)
    _seed(agent, _person(agent), "resumed", "Resumed work", [2])
    staged = _stage(agent, what="conversations", conversation_ids=["resumed"])
    _sql(agent, "UPDATE conversation_task_links SET task_status='paused' WHERE conversation_id='resumed'")

    result = run_apply_change(agent, staged["change_id"], ToolCall(), confirmed=True)

    assert result["status"] == "refused" and "changed after it was staged" in result["reason"]
    assert _turn_ids(agent, "resumed") == ["resumed_t1"]


def test_tasks_to_delete_follow_delegation_and_skip_left_out_work() -> None:
    rows = [
        TaskRow("root", None, _days(200), 5), TaskRow("child", "root", _days(200), 5),
        TaskRow("grandchild", "child", _days(200), 5), TaskRow("kept_root", None, _days(200), 5),
        TaskRow("kept_child", "kept_root", _days(200), 5), TaskRow("recent", None, _days(1), 5),
    ]
    by_age = task_ids_to_delete(rows, limit_at=_days(100), roots=None, excluded_roots=["kept_root"])
    assert {row.task_id for row in by_age} == {"root", "child", "grandchild"}
    named = task_ids_to_delete(rows, limit_at=NOW.isoformat(), roots=["root"])
    assert {row.task_id for row in named} == {"root", "child", "grandchild"}


# -- staging, review and applying -----------------------------------------------------------


@needs_cedar
def test_without_permission_the_person_reviews_titles_which_the_decided_request_drops(tmp_path: Path) -> None:
    agent = _agent(tmp_path)
    person = _person(agent)
    _seed(agent, person, "conv_trip", "Planning the spring trip to the coast", [200, 190])
    staged = _stage(agent, what="both", conversation_ids=["conv_trip"])
    assert staged["status"] == "staged"
    assert any("Planning the spring trip to the coast" in line for line in staged["effect"])

    call = ToolCall()
    with pytest.raises(Exception):
        run_apply_change(agent, staged["change_id"], call)
    waiting = stored_request(agent, call)
    assert waiting.status is AccessRequestStatus.WAITING
    assert waiting.change is not None and waiting.change.owner_person_id == person
    assert any("Planning the spring trip" in line for line in waiting.change.effect)
    assert "Planning the spring trip" not in waiting.change.summary
    assert _turn_ids(agent, "conv_trip"), "nothing is deleted before the person decides"

    decide(agent, call)
    decided = stored_request(agent, call)
    assert decided.change is not None
    assert not any("Planning the spring trip" in line for line in decided.change.effect)
    assert any("Conversation conv_trip" in line for line in decided.change.effect)

    applied = run_apply_change(agent, staged["change_id"], call)
    assert applied["status"] == "applied"
    assert applied["approval"]["mode"] == ChangeApprovalMode.PERSON_APPROVAL.value
    assert _turn_ids(agent, "conv_trip") == []
    assert not {"conv_trip_t1", "conv_trip_t1_sub", "conv_trip_t2", "conv_trip_t2_sub"} & _task_ids(agent)
    order = HistoryCleanupRepository(agent.storage).get(staged["change_id"])
    assert order is not None and order.status is OrderStatus.WAITING_FOR_GATEWAY
    assert order.approval["grant_id"] is None


@needs_cedar
def test_with_the_standing_permission_it_applies_at_once_and_logs_the_grant(tmp_path: Path) -> None:
    agent = _agent(tmp_path)
    person = _person(agent)
    _seed(agent, person, "conv_old", "Old budget questions", [400])
    grant = _give_standing_permission(agent)
    staged = _stage(agent, what="conversations", older_than=_days(30)[:10])
    applied = run_apply_change(agent, staged["change_id"], _NoPause())
    assert applied["approval"]["mode"] == ChangeApprovalMode.HELD_ACCESS.value
    order = HistoryCleanupRepository(agent.storage).get(staged["change_id"])
    assert order is not None and order.approval["grant_id"] == grant.grant_id
    events = [event for event in AccessRepository(agent.storage).events(agent.team_id) if event.kind == "history_cleanup"]
    assert len(events) == 1 and events[0].detail["side"] == "manager" and events[0].detail["person_id"] == person
    assert "Old budget questions" not in json.dumps(events[0].detail)


@needs_cedar
def test_an_age_cleanup_keeps_newer_turns_the_conversation_asked_in_and_other_people(tmp_path: Path) -> None:
    agent = _agent(tmp_path)
    person = _person(agent)
    mixed = _seed(agent, person, "conv_mixed", "Garden plans", [300, 200, 5])
    _seed(agent, person, CURRENT, "This conversation", [400])
    _seed(agent, OTHER, "conv_other", "Someone else's chat", [400])
    files_before = sorted(row["storage_path"] for row in _sql(agent, "SELECT storage_path FROM conversation_artifacts WHERE conversation_id='conv_mixed'"))
    _give_standing_permission(agent)
    staged = _stage(agent, what="both", older_than=_days(100)[:10])
    assert staged["left_out_conversations"] == [CURRENT]
    run_apply_change(agent, staged["change_id"], _NoPause())

    assert _turn_ids(agent, "conv_mixed") == [mixed[2]]
    thread = _sql(agent, "SELECT * FROM conversation_threads WHERE conversation_id='conv_mixed'")[0]
    assert thread["synopsis_markdown"] is None and thread["summarized_through_turn_index"] == 0
    assert thread["subject_preview"] == "Garden plans question 3"
    assert _sql(agent, "SELECT * FROM conversation_context_epochs WHERE conversation_id='conv_mixed'") == []
    kept_files = [row["storage_path"] for row in _sql(agent, "SELECT storage_path FROM conversation_artifacts WHERE conversation_id='conv_mixed'")]
    assert len(kept_files) == 1
    assert [Path(path).exists() for path in files_before] == [path in kept_files for path in files_before]
    tasks = _task_ids(agent)
    assert not {f"{mixed[0]}", f"{mixed[0]}_sub", mixed[1], f"{mixed[1]}_sub"} & tasks
    assert {mixed[2], f"{mixed[2]}_sub", f"{CURRENT}_t1", "conv_other_t1", "conv_other_t1_sub"} <= tasks
    assert _turn_ids(agent, CURRENT) == [f"{CURRENT}_t1"]
    assert _turn_ids(agent, "conv_other") == ["conv_other_t1"]


@needs_cedar
def test_a_plan_whose_history_changed_is_refused(tmp_path: Path) -> None:
    agent = _agent(tmp_path)
    _seed(agent, _person(agent), "conv_named", "Holiday", [50])
    staged = _stage(agent, what="conversations", conversation_ids=["conv_named"])
    agent.stores.conversation_store.append_turn(
        conversation_id="conv_named", task_id="conv_named_new", followup_to_task_id=None, owner_agent_id=agent.id,
        requester_name=None, requester_id=None, correlation_id=None, problem_text="one more thing",
        task_status="completed", owner_canonical_user_id=_person(agent),
    )
    _sql(agent, "UPDATE conversation_task_links SET created_at=? WHERE task_id='conv_named_new'", (_days(40),))
    refused = run_apply_change(agent, staged["change_id"], _NoPause())
    assert refused["status"] == "refused" and "changed after it was staged" in refused["reason"]
    assert len(_turn_ids(agent, "conv_named")) == 2


@needs_cedar
def test_running_the_manager_part_again_deletes_nothing_more(tmp_path: Path) -> None:
    agent = _agent(tmp_path)
    _seed(agent, _person(agent), "conv_once", "Once", [400])
    _give_standing_permission(agent)
    staged = _stage(agent, what="both", older_than=_days(30)[:10])
    run_apply_change(agent, staged["change_id"], _NoPause())
    store = HistoryCleanupRepository(agent.storage)
    _sql(agent, f"UPDATE history_cleanup_orders SET status='{OrderStatus.DELETING.value}' WHERE order_id=?", (staged["change_id"],))
    _seed(agent, _person(agent), "conv_later", "Later", [1])
    assert finish_unfinished_history_cleanups(agent) == 1
    assert store.get(staged["change_id"]).status is OrderStatus.WAITING_FOR_GATEWAY
    assert _turn_ids(agent, "conv_later") == ["conv_later_t1"]
    assert {"conv_later_t1", "conv_later_t1_sub"} <= _task_ids(agent)


def _seed_legacy_case_memories_and_vector_tables(
    db_path: str,
    *,
    case_rows: list[tuple[str, str, str, str]] = (),
    vector_record_id: str | None = None,
) -> None:
    """Create 0.10.x legacy case_memories and SQLite vec0 shadow tables without loading sqlite-vec."""
    import sqlite3

    conn = sqlite3.connect(db_path)
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS case_memories (
                case_memory_id TEXT PRIMARY KEY,
                task_id TEXT,
                conversation_id TEXT,
                case_type TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS memory_graph_vector_index_state (
                singleton_key TEXT PRIMARY KEY,
                provider TEXT NOT NULL,
                dimensions INTEGER,
                sqlite_vec_version TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS memory_graph_vector_records (
                vec_rowid INTEGER PRIMARY KEY AUTOINCREMENT,
                record_kind TEXT NOT NULL,
                record_id TEXT NOT NULL,
                subject_id TEXT NOT NULL,
                embedding_profile_id TEXT,
                embedding_dimension INTEGER NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        for tbl in (
            "memory_graph_vectors_rowids",
            "memory_graph_vectors_chunks",
            "memory_graph_vectors_vector_chunks00",
            "memory_graph_vectors_metadatachunks00",
            "memory_graph_vectors_metadatachunks01",
            "memory_graph_vectors_metadatachunks02",
            "memory_graph_vectors_metadatachunks03",
            "memory_graph_vectors_metadatatext00",
            "memory_graph_vectors_metadatatext01",
            "memory_graph_vectors_metadatatext02",
            "memory_graph_vectors_metadatatext03",
            "memory_graph_vectors_info",
        ):
            conn.execute(f"CREATE TABLE IF NOT EXISTS {tbl} (id INTEGER PRIMARY KEY, payload BLOB)")
        for case_id, task_id, conv_id, created_at in case_rows:
            conn.execute(
                "INSERT INTO case_memories (case_memory_id, task_id, conversation_id, case_type, created_at) "
                "VALUES (?, ?, ?, 'task', ?)",
                (case_id, task_id, conv_id, created_at),
            )
        if vector_record_id is not None:
            conn.execute(
                "INSERT OR REPLACE INTO memory_graph_vector_index_state "
                "VALUES ('default', 'sqlite_vec', 2, '0.1.9', 'old', 'old')"
            )
            conn.execute(
                "INSERT INTO memory_graph_vector_records "
                "(record_kind, record_id, subject_id, embedding_profile_id, embedding_dimension, updated_at) "
                "VALUES ('case_memory', ?, 'subj_1', '', 2, 'old')",
                (vector_record_id,),
            )
            payload = vector_record_id.encode("utf-8")
            for tbl in (
                "memory_graph_vectors_rowids",
                "memory_graph_vectors_chunks",
                "memory_graph_vectors_vector_chunks00",
                "memory_graph_vectors_metadatachunks00",
                "memory_graph_vectors_metadatachunks01",
                "memory_graph_vectors_metadatachunks02",
                "memory_graph_vectors_metadatachunks03",
                "memory_graph_vectors_metadatatext00",
                "memory_graph_vectors_metadatatext01",
                "memory_graph_vectors_metadatatext02",
                "memory_graph_vectors_metadatatext03",
                "memory_graph_vectors_info",
            ):
                conn.execute(f"INSERT INTO {tbl} (payload) VALUES (?)", (payload,))
        conn.commit()
    finally:
        conn.close()


def test_retry_after_manager_commit_keeps_restarted_turn_and_finishes_original_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from custom_agents import history_cleanup
    from storage.memory_review_repository import create_memory_review_repository

    agent = _agent(tmp_path, authorization_enabled=False)
    person = _person(agent)
    old_tasks = _seed(agent, person, "conv_restart", "Old", [400])
    _seed_legacy_case_memories_and_vector_tables(
        str(agent.storage.sqlite_path),
        case_rows=[("case_old", old_tasks[0], "conv_restart", _days(400))],
        vector_record_id="case_old",
    )
    staged = _stage(agent, what="both", conversation_ids=["conv_restart"])
    store = HistoryCleanupRepository(agent.storage)
    assert store.start_deleting(staged["change_id"], approval={"mode": "agreement"}, artifact_paths=[], at=NOW)
    order = store.get(staged["change_id"])
    attempts = {"count": 0}
    real_remove = history_cleanup.remove_recorded_files

    def flaky_remove(root: Any, paths: Any) -> tuple[int, int, int]:
        attempts["count"] += 1
        if attempts["count"] == 1:
            return 0, 0, 1  # Simulate transient file-removal failure after DB commit.
        return real_remove(root, paths)

    monkeypatch.setattr(history_cleanup, "remove_recorded_files", flaky_remove)
    with pytest.raises(OSError, match="conversation artifact files could not be removed"):
        history_cleanup.carry_out_manager_part(agent, order)
    assert store.get(staged["change_id"]).status is OrderStatus.DELETING
    assert _sql(agent, "SELECT * FROM memory_graph_vector_records") == []
    assert _sql(agent, "SELECT * FROM memory_graph_vectors_vector_chunks00") == []
    repo = agent.stores.conversation_store
    repo.ensure_thread(
        conversation_id="conv_restart", team_id=agent.team_id, owner_agent_id=agent.id, owner_agent_name=LEAD,
        requester_name=None, requester_id=None, root_task_id="task_after_cleanup", subject_preview="New",
        owner_canonical_user_id=person,
    )
    repo.append_turn(
        conversation_id="conv_restart", task_id="task_after_cleanup", followup_to_task_id=None,
        owner_agent_id=agent.id, requester_name=None, requester_id=None, correlation_id=None,
        problem_text="Keep this new question", task_status="completed", owner_canonical_user_id=person,
    )
    repo.tag_turn(conversation_id="conv_restart", turn_index=1, tag="kept")
    repo.commit_context_epoch(conversation_id="conv_restart", trigger="test", through_turn_index=1,
                              preserved_suffix_start_turn=2, summary_markdown="New summary")
    reviews = create_memory_review_repository(agent.storage)
    reviews.enqueue_review_job(owner_team_id=agent.team_id, owner_named_agent_type=LEAD, task_id="task_after_cleanup",
                    conversation_id="conv_restart", turn_index=1, source_payload={"question": "New"})
    _sql(agent, "INSERT INTO case_memories (case_memory_id, task_id, conversation_id, case_type, created_at) "
         "VALUES ('case_new', 'task_after_cleanup', 'conv_restart', 'task', ?)", (_days(0),))

    assert finish_unfinished_history_cleanups(agent) == 1
    assert _turn_ids(agent, "conv_restart") == ["task_after_cleanup"]
    assert repo.list_turn_tags(conversation_id="conv_restart", turn_index=1)
    assert len(_sql(agent, "SELECT * FROM conversation_context_epochs WHERE conversation_id='conv_restart'")) == 1
    assert len(_sql(agent, "SELECT * FROM memory_review_jobs WHERE task_id='task_after_cleanup'")) == 1
    assert [row["case_memory_id"] for row in _sql(agent, "SELECT case_memory_id FROM case_memories")] == ["case_new"]
    assert attempts["count"] == 2
    finished = store.get(staged["change_id"])
    assert finished.status is OrderStatus.WAITING_FOR_GATEWAY
    assert finished.manager_result["turns"] == 1 and finished.manager_result["finished_tasks"] == 2


def test_age_plan_protects_gateway_questions_of_conversations_with_no_selected_turns(tmp_path: Path) -> None:
    agent = _agent(tmp_path, authorization_enabled=False)
    _seed(agent, _person(agent), "conv_newer", "Newer", [1])
    staged = _stage(agent, what="conversations", older_than=_days(30)[:10])
    plan = HistoryCleanupRepository(agent.storage).get(staged["change_id"]).plan
    from assistant_gateway.history_cleanup import gateway_scope

    assert plan.conversations == () and plan.gateway_kept_conversation_ids == ("conv_newer",)
    assert "conv_newer" in gateway_scope(plan).kept_conversation_ids


@needs_cedar
def test_someone_elses_or_the_current_conversation_or_nothing_named_is_refused(tmp_path: Path) -> None:
    agent = _agent(tmp_path)
    _seed(agent, OTHER, "conv_other", "Not yours", [100])
    _seed(agent, _person(agent), CURRENT, "Asked here", [1])
    with pytest.raises(HistoryCleanupRefused, match="no conversation conv_other"):
        _stage(agent, what="conversations", conversation_ids=["conv_other"])
    with pytest.raises(HistoryCleanupRefused, match="while TeamLead is answering"):
        _stage(agent, what="conversations", conversation_ids=[CURRENT])
    with pytest.raises(HistoryCleanupRefused, match="Say what to delete"):
        _stage(agent, what="both")
    with pytest.raises(HistoryCleanupRefused, match="cannot be in the future"):
        _stage(agent, what="both", older_than=(NOW + timedelta(days=2)).date().isoformat())
    assert _turn_ids(agent, "conv_other") == ["conv_other_t1"]


@needs_cedar
def test_workers_never_stage_a_cleanup(tmp_path: Path) -> None:
    agent = _agent(tmp_path, is_team_lead=False)
    with pytest.raises(HistoryCleanupRefused, match="workers never do"):
        _stage(agent, what="both", older_than=_days(30)[:10])


def test_with_authorization_off_the_persons_agreement_applies_it(tmp_path: Path) -> None:
    agent = _agent(tmp_path, authorization_enabled=False)
    _seed(agent, _person(agent), "conv_off", "Off", [400])
    staged = _stage(agent, what="conversations", older_than=_days(30)[:10])
    unconfirmed = run_apply_change(agent, staged["change_id"])
    assert unconfirmed["status"] == "agreement_required"
    applied = run_apply_change(agent, staged["change_id"], confirmed=True)
    assert applied["status"] == "applied"
    assert applied["approval"]["mode"] == ChangeApprovalMode.AGREEMENT.value
    assert _turn_ids(agent, "conv_off") == []


# -- after the deletion -------------------------------------------------------------------


@needs_cedar
def test_a_followup_to_a_deleted_conversation_starts_it_afresh(tmp_path: Path) -> None:
    agent = _agent(tmp_path)
    person = _person(agent)
    tasks = _seed(agent, person, "conv_gone", "Gone", [400])
    _give_standing_permission(agent)
    staged = _stage(agent, what="conversations", conversation_ids=["conv_gone"])
    run_apply_change(agent, staged["change_id"], _NoPause())
    assert followup_conversation_deleted(agent, person, "conv_gone")
    assert not followup_conversation_deleted(agent, OTHER, "conv_gone")

    def admit(deleted_by_cleanup: Any) -> MessageMeta:
        return ensure_task_conversation_context(
            conversation_store=agent.stores.conversation_store,
            team_id=agent.team_id,
            owner_agent_id=agent.id,
            owner_agent_name=LEAD,
            task_request=Task(task_id="task_next", task_type=MessageMetaType.REQUEST, problem_statement="Next question"),
            msg_header=MessageHeader(from_agent_id="gateway"),
            msg_meta=MessageMeta(conversation_id="conv_gone", followup_to_task_id=tasks[-1]),
            owner_person_id=person,
            deleted_by_cleanup=deleted_by_cleanup,
        )

    with pytest.raises(ValueError, match="does not exist in the conversation store"):
        admit(None)
    meta = admit(lambda who, conversation: followup_conversation_deleted(agent, who, conversation))
    assert meta.conversation_id == "conv_gone" and meta.followup_to_task_id is None
    assert _turn_ids(agent, "conv_gone")[-1] == "task_next"


def test_conversation_selections_compare_by_value() -> None:
    """The stale check compares freshly computed selections with the stored ones."""

    one = ConversationSelectionV1(conversation_id="c", through_turn_index=1, whole=True, turns=1, first_at="a", last_at="a")
    assert one == ConversationSelectionV1.model_validate_json(one.model_dump_json())


@needs_cedar
@pytest.mark.parametrize(
    ("management", "schedule_owner", "allowed"),
    [("user", "self", True), ("system", "self", False), ("user", OTHER, False)],
)
def test_a_scheduled_run_cleans_up_only_from_a_schedule_the_person_made(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, management: str, schedule_owner: str, allowed: bool
) -> None:
    from custom_messages.enums import ScheduleManagementClass

    agent = _agent(tmp_path)
    person = _person(agent)
    _seed(agent, person, "conv_sched", "Scheduled", [400])
    signed = access_runtime.verified_task_context(agent)
    assert signed is not None
    monkeypatch.setattr(
        access_runtime, "verified_task_context", lambda _agent, _access=None: signed.model_copy(update={"schedule_id": "sched_1"})
    )
    schedule = SimpleNamespace(
        management_class=ScheduleManagementClass(management),
        payload_meta=SimpleNamespace(
            gateway_context=SimpleNamespace(canonical_user_id=person if schedule_owner == "self" else schedule_owner)
        ),
    )
    agent.ensure_schedule_store = lambda: SimpleNamespace(get_scheduled_message=lambda _schedule_id: schedule)
    if allowed:
        assert _stage(agent, what="both", older_than=_days(30)[:10])["status"] == "staged"
    else:
        with pytest.raises(HistoryCleanupRefused, match="only from a schedule the person made themselves"):
            _stage(agent, what="both", older_than=_days(30)[:10])


# -- saved Ask conversation pages (C13) ---------------------------------------------------


def _seed_saved_ask_page(
    agent: SimpleNamespace,
    *,
    owner_id: str,
    slug: str,
    thread_id: str,
    conversation_id: str,
    title: str,
    ended_at: str,
    started_at: str | None = None,
    part: int | None = None,
    part_count: int | None = None,
    previous_part: str = "",
    next_part: str = "",
    archive: bool = False,
) -> Any:
    from custom_messages.records.knowledge import KnowledgeActor
    from knowledge_base.service import DraftInput, KnowledgeService
    from runtime_settings.knowledge import KnowledgeSettings
    from storage.knowledge_repository import create_knowledge_repository
    from ua_kernel.knowledge.vocabulary import ActorKind
    from visual_language.ask_conversation import (
        ASK_CONVERSATION_PART_TAG,
        ASK_CONVERSATION_TAG,
        AskConversationMeta,
        render_ask_conversation_front_matter,
    )

    repo = create_knowledge_repository(agent.storage)
    agent.stores.knowledge_repository = repo
    service = KnowledgeService(repo, settings=KnowledgeSettings(enabled=True))
    actor = KnowledgeActor(
        team_id=agent.team_id,
        kind=ActorKind.PERSON,
        actor_id=owner_id,
        display_name=owner_id,
        work_person_id=owner_id,
    )
    meta = AskConversationMeta(
        thread_id=thread_id,
        conversation_id=conversation_id,
        started_at=started_at or ended_at,
        ended_at=ended_at,
        message_count=2,
        thread_name="Ask · Knowledge",
        part=part,
        part_count=part_count,
        previous_part=previous_part,
        next_part=next_part,
    )
    body = render_ask_conversation_front_matter(meta) + f"## You · {ended_at}\n\n{title}\n"
    tag = ASK_CONVERSATION_PART_TAG if (part is not None and part > 1) else ASK_CONVERSATION_TAG
    saved = service.save_ask_conversation(
        actor,
        slug,
        DraftInput(title=title, tags=[tag], body=body),
    ).page
    assert saved is not None
    if archive:
        service.archive(actor, saved.reference(), base_revision=saved.revision, reason="test archive")
    return saved


def test_history_cleanup_lists_and_permanently_deletes_planned_saved_ask_pages(tmp_path: Path) -> None:
    """C13: plan preview lists saved Ask pages; apply deletes pages, revisions, notes; retry is idempotent."""

    from custom_messages.records.knowledge import KnowledgeActor
    from custom_agents.history_cleanup import HistoryCleanupService, carry_out_manager_part
    from knowledge_base.service import DraftInput, KnowledgeService
    from runtime_settings.knowledge import KnowledgeSettings
    from storage.knowledge_repository import create_knowledge_repository
    from ua_kernel.knowledge.vocabulary import ActorKind

    agent = _agent(tmp_path, authorization_enabled=False)
    person = _person(agent)
    _seed(agent, person, "conv_ask_old", "Old Ask chat", [120])
    _seed(agent, person, "conv_ask_new", "New Ask chat", [2])

    old_iso = (NOW - timedelta(days=120)).strftime("%Y-%m-%dT%H:%M:%SZ")
    new_iso = (NOW - timedelta(days=2)).strftime("%Y-%m-%dT%H:%M:%SZ")

    # Two parts of an old saved Ask conversation + one archived old saved Ask conversation.
    old_p1 = _seed_saved_ask_page(
        agent,
        owner_id=person,
        slug="ask-20260820-0100-old-chat-aa11bb",
        thread_id="aa11bb22cc33",
        conversation_id="conv_ask_old",
        title="Old Ask chat (Part 1 of 2)",
        ended_at=old_iso,
        part=1,
        part_count=2,
        next_part="[[personal/ask-20260820-0100-old-chat-aa11bb-part-2]]",
    )
    old_p2 = _seed_saved_ask_page(
        agent,
        owner_id=person,
        slug="ask-20260820-0100-old-chat-aa11bb-part-2",
        thread_id="aa11bb22cc33",
        conversation_id="conv_ask_old",
        title="Old Ask chat (Part 2 of 2)",
        ended_at=old_iso,
        part=2,
        part_count=2,
        previous_part="[[personal/ask-20260820-0100-old-chat-aa11bb]]",
    )
    old_archived = _seed_saved_ask_page(
        agent,
        owner_id=person,
        slug="ask-20260819-0100-archived-bb22cc",
        thread_id="bb22cc33dd44",
        conversation_id="conv_ask_old",
        title="Archived old Ask chat",
        ended_at=old_iso,
        archive=True,
    )
    # Out-of-plan newer saved Ask page, ordinary personal page, and another person's saved Ask page.
    new_saved = _seed_saved_ask_page(
        agent,
        owner_id=person,
        slug="ask-20261216-0100-recent-cc33dd",
        thread_id="cc33dd44ee55",
        conversation_id="conv_ask_new",
        title="Recent Ask chat",
        ended_at=new_iso,
    )
    other_saved = _seed_saved_ask_page(
        agent,
        owner_id=OTHER,
        slug="ask-20260820-0100-other-dd44ee",
        thread_id="dd44ee55ff66",
        conversation_id="conv_other_old",
        title="Other person old Ask chat",
        ended_at=old_iso,
    )
    repo = create_knowledge_repository(agent.storage)
    svc = KnowledgeService(repo, settings=KnowledgeSettings(enabled=True))
    ordinary = svc.write(
        KnowledgeActor(team_id=agent.team_id, kind=ActorKind.PERSON, actor_id=person, display_name=person, work_person_id=person),
        "personal/keep-me",
        DraftInput(title="Keep me", body="Ordinary personal page must stay."),
    ).page
    assert ordinary is not None

    # Seed a note row on old_p1 so note deletion is proven too.
    with sqlite3.connect(agent.storage.sqlite_path) as conn:
        conn.execute(
            """
            INSERT INTO knowledge_notes (
                note_id, page_id, team_id, space, owner_person_id, body, status,
                actor_kind, actor_id, actor_agent_type, actor_display_name,
                work_person_id, task_id, work_id, contribution_id, created_at_utc
            ) VALUES (?, ?, ?, 'personal', ?, 'saved note', 'open',
                      'person', ?, '', ?, ?, '', '', '', '2026-08-20T01:00:00Z')
            """,
            ("note_old_p1", old_p1.page_id, agent.team_id, person, person, person, person),
        )
        conn.commit()

    # what="tasks" never selects or deletes saved Ask pages.
    tasks_only = _stage(agent, what="tasks", older_than=_days(30)[:10])
    assert tasks_only["status"] == "staged"
    assert not any("saved Ask conversation page" in line for line in tasks_only["effect"])

    # Age-based conversation clean-up previews all 3 matching saved Ask pages by title.
    staged = _stage(agent, what="conversations", older_than=_days(30)[:10])
    assert staged["status"] == "staged"
    effect_text = "\n".join(staged["effect"])
    assert "Permanently deletes 3 saved Ask conversation pages" in effect_text
    assert "Old Ask chat (Part 1 of 2)" in effect_text
    assert "Old Ask chat (Part 2 of 2)" in effect_text
    assert "Archived old Ask chat" in effect_text
    assert "Recent Ask chat" not in effect_text

    # Describe checks both preview (with titles) and effect_after_decision (opaque IDs only, no private titles).
    proposal = HistoryCleanupService(agent).describe(staged["change_id"])
    assert any("Old Ask chat" in line for line in proposal.effect)
    assert not any("Old Ask chat" in line for line in proposal.effect_after_decision)
    assert any(old_p1.page_id in line for line in proposal.effect_after_decision)

    # Apply with the person's agreement.
    applied = run_apply_change(agent, staged["change_id"], _NoPause(), confirmed=True)
    assert applied["status"] == "applied"
    deleted = (applied.get("result") or applied).get("deleted") or {}
    assert deleted["saved_ask_pages"] == 3
    assert deleted["saved_ask_revisions"] >= 4
    assert deleted["saved_ask_notes"] == 1

    # Planned saved Ask pages, their revisions, and their notes are completely gone.
    for deleted_page in (old_p1, old_p2, old_archived):
        assert repo.get_page_by_id(deleted_page.page_id) is None
        assert _sql(agent, "SELECT 1 FROM knowledge_revisions WHERE page_id = ?", (deleted_page.page_id,)) == []
        assert _sql(agent, "SELECT 1 FROM knowledge_notes WHERE page_id = ?", (deleted_page.page_id,)) == []

    # Out-of-plan newer saved Ask page, ordinary personal page, and other person's saved Ask page are untouched.
    assert repo.get_page_by_id(new_saved.page_id) is not None
    assert repo.get_page_by_id(ordinary.page_id) is not None
    assert repo.get_page_by_id(other_saved.page_id) is not None

    # Idempotent retry of carry_out_manager_part preserves journaled counts and does not touch remaining pages.
    order = HistoryCleanupRepository(agent.storage).get(staged["change_id"])
    assert order is not None
    retry_result = carry_out_manager_part(agent, order)
    assert retry_result["saved_ask_pages"] == 3
    assert repo.get_page_by_id(new_saved.page_id) is not None
    assert repo.get_page_by_id(ordinary.page_id) is not None
    assert repo.get_page_by_id(other_saved.page_id) is not None


def test_history_cleanup_refuses_stale_plan_when_matching_saved_ask_page_changes(tmp_path: Path) -> None:
    """C13: if a matching saved Ask page is added after staging, apply_change refuses the stale plan."""

    agent = _agent(tmp_path, authorization_enabled=False)
    person = _person(agent)
    _seed(agent, person, "conv_stale_ask", "Stale Ask", [120])
    old_iso = (NOW - timedelta(days=120)).strftime("%Y-%m-%dT%H:%M:%SZ")
    _seed_saved_ask_page(
        agent,
        owner_id=person,
        slug="ask-20260820-0100-first-aa11bb",
        thread_id="aa11bb22cc33",
        conversation_id="conv_stale_ask",
        title="First old Ask",
        ended_at=old_iso,
    )
    staged = _stage(agent, what="conversations", older_than=_days(30)[:10])
    assert staged["status"] == "staged"

    # A second matching saved Ask page appears before apply_change runs.
    _seed_saved_ask_page(
        agent,
        owner_id=person,
        slug="ask-20260819-0100-second-bb22cc",
        thread_id="bb22cc33dd44",
        conversation_id="conv_stale_ask",
        title="Second old Ask",
        ended_at=old_iso,
    )
    refused = run_apply_change(agent, staged["change_id"], _NoPause(), confirmed=True)
    assert refused.get("status") == "refused"
    assert "changed after it was staged" in str(refused.get("reason") or refused.get("error") or "")


def test_history_cleanup_named_conversation_deletes_only_that_conversations_saved_ask_pages(tmp_path: Path) -> None:
    """C13: naming one conversation deletes only that conversation's saved Ask pages and leaves others untouched."""

    from storage.knowledge_repository import create_knowledge_repository

    agent = _agent(tmp_path, authorization_enabled=False)
    person = _person(agent)
    _seed(agent, person, "conv_named_delete", "Named delete", [5])
    _seed(agent, person, "conv_named_keep", "Named keep", [5])
    iso = (NOW - timedelta(days=5)).strftime("%Y-%m-%dT%H:%M:%SZ")

    to_delete = _seed_saved_ask_page(
        agent,
        owner_id=person,
        slug="ask-20261213-0100-named-del-aa11bb",
        thread_id="aa11bb22cc33",
        conversation_id="conv_named_delete",
        title="Named delete Ask",
        ended_at=iso,
    )
    to_keep = _seed_saved_ask_page(
        agent,
        owner_id=person,
        slug="ask-20261213-0105-named-keep-bb22cc",
        thread_id="bb22cc33dd44",
        conversation_id="conv_named_keep",
        title="Named keep Ask",
        ended_at=iso,
    )

    staged = _stage(agent, what="conversations", conversation_ids=["conv_named_delete"])
    assert staged["status"] == "staged"
    effect_text = "\n".join(staged["effect"])
    assert "Named delete Ask" in effect_text
    assert "Named keep Ask" not in effect_text

    applied = run_apply_change(agent, staged["change_id"], _NoPause(), confirmed=True)
    assert applied["status"] == "applied"
    repo = create_knowledge_repository(agent.storage)
    assert repo.get_page_by_id(to_delete.page_id) is None
    assert repo.get_page_by_id(to_keep.page_id) is not None


def test_history_cleanup_accepts_pre_upgrade_0100_plan_json_without_saved_ask_pages(tmp_path: Path) -> None:
    """C38: a clean-up staged on 0.10.0 (no saved_ask_pages key) keeps its digest and applies after upgrade."""

    from custom_agents.governance.authorized_operations import canonical_json_sha256
    from custom_agents.history_cleanup import HistoryCleanupService

    agent = _agent(tmp_path, authorization_enabled=False)
    person = _person(agent)
    _seed(agent, person, "conv_legacy_plan", "Legacy staged chat", [60])

    # Stage once so we have an exact current selection, then construct a 0.10.0 plan JSON
    # omitting saved_ask_pages and computing its digest the 0.10.0 way.
    staged = _stage(agent, what="conversations", older_than=_days(30)[:10])
    assert staged["status"] == "staged"
    store = HistoryCleanupRepository(agent.storage)
    order = store.get(staged["change_id"])
    assert order is not None

    legacy_order_id = "history_cleanup_0100abcd1234"
    legacy_payload = order.plan.model_dump(mode="json")
    legacy_payload.pop("saved_ask_pages", None)
    legacy_payload["order_id"] = legacy_order_id
    legacy_payload["plan_digest"] = ""
    legacy_digest = canonical_json_sha256(legacy_payload)
    legacy_payload["plan_digest"] = legacy_digest

    with sqlite3.connect(agent.storage.sqlite_path) as conn:
        conn.execute(
            "INSERT INTO history_cleanup_orders "
            "(order_id, team_id, person_id, status, plan_digest, plan_json, created_at, updated_at) "
            "VALUES (?, ?, ?, 'planned', ?, ?, ?, ?)",
            (
                legacy_order_id,
                agent.team_id,
                person,
                legacy_digest,
                json.dumps(legacy_payload, sort_keys=True),
                NOW.isoformat(),
                NOW.isoformat(),
            ),
        )
        conn.commit()

    # describe() and apply_change() both accept the 0.10.0 staged plan without digest mismatch.
    proposal = HistoryCleanupService(agent).describe(legacy_order_id)
    assert proposal.plan_digest == legacy_digest
    applied = run_apply_change(agent, legacy_order_id, _NoPause(), confirmed=True)
    assert applied["status"] == "applied"

    # Plans that DO include saved_ask_pages still digest them, so stripping the field fails closed.
    _seed(agent, person, "conv_tamper_ask", "Tamper Ask chat", [60])
    old_iso = (NOW - timedelta(days=60)).strftime("%Y-%m-%dT%H:%M:%SZ")
    _seed_saved_ask_page(
        agent,
        owner_id=person,
        slug="ask-20261019-0100-tamper-aa11bb",
        thread_id="aa11bb22cc33",
        conversation_id="conv_tamper_ask",
        title="Tamper Ask chat",
        ended_at=old_iso,
    )
    staged_with_pages = _stage(agent, what="conversations", older_than=_days(30)[:10])
    assert staged_with_pages["status"] == "staged"
    with sqlite3.connect(agent.storage.sqlite_path) as conn:
        raw = conn.execute(
            "SELECT plan_json FROM history_cleanup_orders WHERE order_id = ?",
            (staged_with_pages["change_id"],),
        ).fetchone()[0]
        tampered = json.loads(raw)
        assert tampered.get("saved_ask_pages")
        tampered.pop("saved_ask_pages")
        conn.execute(
            "UPDATE history_cleanup_orders SET plan_json = ? WHERE order_id = ?",
            (json.dumps(tampered, sort_keys=True), staged_with_pages["change_id"]),
        )
        conn.commit()
    with pytest.raises(PermissionError, match="does not match its digest"):
        HistoryCleanupService(agent).describe(staged_with_pages["change_id"])


def test_history_cleanup_crash_between_saved_ask_delete_and_journal_reports_plan_count(tmp_path: Path) -> None:
    """C39: after a crash between deleting saved Ask pages and journaling counts, retry reports the plan's count."""

    from assistant_gateway.history_cleanup import notice_text
    from custom_agents.history_cleanup import carry_out_manager_part
    from knowledge_base.service import KnowledgeService
    from runtime_settings.knowledge import KnowledgeSettings
    from storage.knowledge_repository import create_knowledge_repository
    from ua_kernel.gateway_domain.history import GatewayHistoryDeleted
    from ua_kernel.ports.knowledge import SAVED_ASK_DELETE_REASON_HISTORY_CLEANUP

    agent = _agent(tmp_path, authorization_enabled=False)
    person = _person(agent)
    _seed(agent, person, "conv_crash_ask", "Crash recovery Ask", [120])
    old_iso = (NOW - timedelta(days=120)).strftime("%Y-%m-%dT%H:%M:%SZ")
    p1 = _seed_saved_ask_page(
        agent,
        owner_id=person,
        slug="ask-20260820-0100-crash-aa11bb",
        thread_id="aa11bb22cc33",
        conversation_id="conv_crash_ask",
        title="Crash Ask (Part 1 of 2)",
        ended_at=old_iso,
        part=1,
        part_count=2,
        next_part="[[personal/ask-20260820-0100-crash-aa11bb-part-2]]",
    )
    p2 = _seed_saved_ask_page(
        agent,
        owner_id=person,
        slug="ask-20260820-0100-crash-aa11bb-part-2",
        thread_id="aa11bb22cc33",
        conversation_id="conv_crash_ask",
        title="Crash Ask (Part 2 of 2)",
        ended_at=old_iso,
        part=2,
        part_count=2,
        previous_part="[[personal/ask-20260820-0100-crash-aa11bb]]",
    )

    staged = _stage(agent, what="conversations", older_than=_days(30)[:10])
    assert staged["status"] == "staged"
    store = HistoryCleanupRepository(agent.storage)
    assert store.start_deleting(
        staged["change_id"],
        approval={"mode": "agreement"},
        artifact_paths=[],
        at=NOW,
    )
    order = store.get(staged["change_id"])
    assert order is not None

    # Simulate manager records deleted, then saved Ask pages deleted in knowledge store,
    # then a crash before store.record_saved_ask_deleted runs.
    store.delete_manager_records(order.plan, task_ids=[], turn_task_ids=[], task_chars=0)
    repo = create_knowledge_repository(agent.storage)
    svc = KnowledgeService(repo, settings=KnowledgeSettings(enabled=True))
    deleted = svc.permanently_delete_saved_ask_pages(
        team_id=agent.team_id,
        owner_person_id=person,
        reason=SAVED_ASK_DELETE_REASON_HISTORY_CLEANUP,
        page_ids=[p1.page_id, p2.page_id],
    )
    assert deleted.pages_deleted == 2

    # Retry carry_out_manager_part after the crash: counts and Inbox notice still report 2 pages.
    reloaded = store.get(staged["change_id"])
    assert reloaded is not None
    assert "saved_ask_deleted" not in reloaded.manager_result
    result = carry_out_manager_part(agent, reloaded)
    assert result["saved_ask_pages"] == 2

    finished = store.get(staged["change_id"])
    assert finished is not None
    _title, summary = notice_text(finished, GatewayHistoryDeleted())
    assert "2 saved Ask conversation pages" in summary
    assert "nothing (it had already been deleted)" not in summary


def test_f19_age_based_cleanup_deletes_saved_ask_pages_spanning_cutoff_and_keeps_newer(
    tmp_path: Path,
) -> None:
    """F19: age-based clean-up deletes any saved Ask page whose conversation started before the cut-off."""

    from custom_agents.history_cleanup import carry_out_manager_part
    from knowledge_base.service import KnowledgeService
    from runtime_settings.knowledge import KnowledgeSettings
    from storage.knowledge_repository import create_knowledge_repository

    agent = _agent(tmp_path, authorization_enabled=False)
    person = _person(agent)

    # Conversation 1: started 60 days ago, ended 10 days ago (SPANS the 30-day cut-off).
    _seed(agent, person, "conv_spanning", "Spanning Ask conversation", [60, 10])
    spanning_started = (NOW - timedelta(days=60)).strftime("%Y-%m-%dT%H:%M:%SZ")
    spanning_ended = (NOW - timedelta(days=10)).strftime("%Y-%m-%dT%H:%M:%SZ")
    p_spanning = _seed_saved_ask_page(
        agent,
        owner_id=person,
        slug="ask-20261019-1000-spanning-aa1111",
        thread_id="aa1111222233",
        conversation_id="conv_spanning",
        title="Spanning Ask conversation",
        started_at=spanning_started,
        ended_at=spanning_ended,
    )

    # Conversation 2: started 15 days ago, ended 5 days ago (AFTER the 30-day cut-off -> KEPT).
    _seed(agent, person, "conv_newer", "Newer Ask conversation", [15, 5])
    newer_started = (NOW - timedelta(days=15)).strftime("%Y-%m-%dT%H:%M:%SZ")
    newer_ended = (NOW - timedelta(days=5)).strftime("%Y-%m-%dT%H:%M:%SZ")
    p_newer = _seed_saved_ask_page(
        agent,
        owner_id=person,
        slug="ask-20261203-1000-newer-bb2222",
        thread_id="bb2222333344",
        conversation_id="conv_newer",
        title="Newer Ask conversation",
        started_at=newer_started,
        ended_at=newer_ended,
    )

    cutoff_day = _days(30)[:10]
    staged = _stage(agent, what="conversations", older_than=cutoff_day)
    assert staged["status"] == "staged"
    effect_text = "\n".join(staged["effect"])
    assert f"started before {cutoff_day}" in effect_text
    assert "Spanning Ask conversation" in effect_text
    assert "Newer Ask conversation" not in effect_text

    store = HistoryCleanupRepository(agent.storage)
    assert store.start_deleting(
        staged["change_id"],
        approval={"mode": "agreement"},
        artifact_paths=[],
        at=NOW,
    )
    order = store.get(staged["change_id"])
    assert order is not None
    assert [item.page_id for item in order.plan.saved_ask_pages] == [p_spanning.page_id]

    result = carry_out_manager_part(agent, order)
    assert result["saved_ask_pages"] == 1

    repo = create_knowledge_repository(agent.storage)
    svc = KnowledgeService(repo, settings=KnowledgeSettings(enabled=True))
    remaining = svc.list_person_saved_ask_pages(team_id=agent.team_id, owner_person_id=person)
    assert [page.page_id for page in remaining] == [p_newer.page_id]


def test_history_cleanup_purges_legacy_sqlite_vectors_without_sqlite_vec_for_new_and_journaled_orders(
    tmp_path: Path,
) -> None:
    """History cleanup purges legacy SQLite vec0 shadow/metadata rows without sqlite-vec for both fresh orders and unfinished pre-upgrade orders."""
    import sqlite3
    from custom_agents import history_cleanup

    # 1. Newly approved cleanup on an upgraded 0.10.x database containing an unloadable vec0 entry + shadow rows.
    agent = _agent(tmp_path / "fresh_order", authorization_enabled=False)
    person = _person(agent)
    old_tasks = _seed(agent, person, "conv_vec_clean", "Old vector turn", [200])
    db_path = str(agent.storage.sqlite_path)
    sentinel_id = "case_secret_vec_9f8a7b6c"
    _seed_legacy_case_memories_and_vector_tables(
        db_path,
        case_rows=[(sentinel_id, old_tasks[0], "conv_vec_clean", _days(200))],
        vector_record_id=sentinel_id,
    )
    # Also insert the unloadable vec0 virtual table entry into sqlite_master (as on real 0.10.x DBs).
    with sqlite3.connect(db_path) as conn:
        conn.execute("PRAGMA writable_schema = ON")
        conn.execute(
            "INSERT INTO sqlite_master (type, name, tbl_name, rootpage, sql) VALUES ("
            "'table', 'memory_graph_vectors', 'memory_graph_vectors', 0, "
            "'CREATE VIRTUAL TABLE memory_graph_vectors USING vec0("
            "record_kind TEXT, record_id TEXT, subject_id TEXT, embedding_profile_id TEXT, embedding float[2])')"
        )
        conn.execute("PRAGMA writable_schema = OFF")
        conn.commit()

    staged = _stage(agent, what="conversations", conversation_ids=["conv_vec_clean"])
    store = HistoryCleanupRepository(agent.storage)
    assert store.start_deleting(staged["change_id"], approval={"mode": "agreement"}, artifact_paths=[], at=NOW)
    order = store.get(staged["change_id"])
    assert order is not None
    history_cleanup.carry_out_manager_part(agent, order)

    assert _sql(agent, "SELECT * FROM case_memories") == []
    assert _sql(agent, "SELECT * FROM memory_graph_vector_records") == []
    assert _sql(agent, "SELECT * FROM memory_graph_vector_index_state") == []
    assert _sql(agent, "SELECT * FROM memory_graph_vectors_rowids") == []
    assert _sql(agent, "SELECT * FROM memory_graph_vectors_vector_chunks00") == []
    assert _sql(agent, "SELECT * FROM memory_graph_vectors_metadatatext01") == []
    assert _sql(agent, "SELECT * FROM memory_graph_vectors_metadatachunks02") == []
    assert _sql(agent, "SELECT * FROM memory_graph_vectors_metadatachunks03") == []
    assert _sql(agent, "SELECT * FROM memory_graph_vectors_metadatatext02") == []
    assert _sql(agent, "SELECT * FROM memory_graph_vectors_metadatatext03") == []
    assert _sql(agent, "SELECT * FROM memory_graph_vectors_info") == []
    with sqlite3.connect(db_path) as conn:
        conn.execute("VACUUM")
    assert sentinel_id.encode("utf-8") not in Path(db_path).read_bytes()

    # 2. Unfinished pre-upgrade order already committed with journaled case_memory_ids still purges legacy vectors.
    agent2 = _agent(tmp_path / "journaled_order", authorization_enabled=False)
    person2 = _person(agent2)
    _seed(agent2, person2, "conv_journaled", "Journaled turn", [200])
    db_path2 = str(agent2.storage.sqlite_path)
    journaled_id = "case_journaled_vec_1a2b3c"
    _seed_legacy_case_memories_and_vector_tables(db_path2, vector_record_id=journaled_id)
    staged2 = _stage(agent2, what="conversations", conversation_ids=["conv_journaled"])
    store2 = HistoryCleanupRepository(agent2.storage)
    assert store2.start_deleting(staged2["change_id"], approval={"mode": "agreement"}, artifact_paths=[], at=NOW)
    with sqlite3.connect(db_path2) as conn:
        conn.execute(
            "UPDATE history_cleanup_orders SET manager_result_json = ? WHERE order_id = ?",
            (
                json.dumps(
                    {
                        "rows": {"conversation_task_links": 1},
                        "finished_task_chars": 0,
                        "case_memory_ids": [journaled_id],
                        "task_grant_ids": [],
                        "purged_artifact_files": [],
                    }
                ),
                staged2["change_id"],
            ),
        )
        conn.commit()
    order2 = store2.get(staged2["change_id"])
    assert order2 is not None
    history_cleanup.carry_out_manager_part(agent2, order2)
    assert store2.get(staged2["change_id"]).status is OrderStatus.WAITING_FOR_GATEWAY
    assert _sql(agent2, "SELECT * FROM memory_graph_vector_records") == []
    assert _sql(agent2, "SELECT * FROM memory_graph_vectors_rowids") == []
    assert _sql(agent2, "SELECT * FROM memory_graph_vectors_vector_chunks00") == []
    assert _sql(agent2, "SELECT * FROM memory_graph_vectors_metadatatext01") == []


def test_history_cleanup_deletes_task_provenance_taint_rows(tmp_path: Path) -> None:
    """History cleanup deletes task_provenance_taint rows for cleaned-up turns and subtasks."""
    from custom_agents.history_cleanup import carry_out_manager_part

    agent = _agent(tmp_path, authorization_enabled=False)
    person = _person(agent)
    old_tasks = _seed(agent, person, "conv_taint_clean", "Old tainted turn", [120])
    agent.stores.conversation_store.record_task_provenance_taint(
        old_tasks[0], team_id=agent.team_id, tainted=True, taint_sources=["exa_search"]
    )
    agent.stores.conversation_store.record_task_provenance_taint(
        f"{old_tasks[0]}_sub", team_id=agent.team_id, tainted=True, taint_sources=["exa_search"]
    )
    assert agent.stores.conversation_store.get_task_provenance_taint(old_tasks[0]) is not None

    staged = _stage(agent, what="both", conversation_ids=["conv_taint_clean"])
    store = HistoryCleanupRepository(agent.storage)
    assert store.start_deleting(
        staged["change_id"], approval={"mode": "agreement"}, artifact_paths=[], at=NOW
    )
    order = store.get(staged["change_id"])
    assert order is not None
    carry_out_manager_part(agent, order)

    assert agent.stores.conversation_store.get_task_provenance_taint(old_tasks[0]) is None
    assert agent.stores.conversation_store.get_task_provenance_taint(f"{old_tasks[0]}_sub") is None


def test_history_cleanup_purges_unreferenced_tracked_artifacts_preserves_newer_and_referenced_and_retries_unlink(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """History cleanup preserves newer partial-cutoff artifacts and Objective-referenced ones, purges unreferenced ones, and retries failed unlinks."""
    from custom_agents import history_cleanup
    from custom_agents.history_cleanup import carry_out_manager_part
    from storage.artifact_repository import (
        REF_KIND_OBJECTIVE,
        STATE_ACTIVE,
        STATE_PURGED,
        create_artifact_repository,
    )
    from ua_kernel.instance_layout import InstanceLayout

    agent = _agent(tmp_path, authorization_enabled=False)
    layout = InstanceLayout.at(tmp_path / "inst_hc")
    layout.ensure_directories()
    agent.stores.artifact_repository = create_artifact_repository(agent.storage)
    art_repo = agent.stores.artifact_repository
    monkeypatch.setattr(history_cleanup, "_tool_results_dir", lambda _a: layout.tool_results_dir)

    person = _person(agent)
    # Partial conversation: turn 1 is 120 days old (deleted), turn 2 is 2 days old (kept!).
    partial_tasks = _seed(agent, person, "conv_partial_art", "Partial cleanup", [120, 2])
    old_ts = (NOW - timedelta(days=120)).isoformat()
    new_ts = (NOW - timedelta(days=2)).isoformat()
    conv_dir = Path(agent.stores.conversation_store._artifacts_dir)
    (conv_dir / "conv_partial_art").mkdir(parents=True, exist_ok=True)

    f_old_unreferenced = conv_dir / "conv_partial_art" / "old_unref.txt"
    f_old_unreferenced.write_text("old unref", encoding="utf-8")
    f_old_obj_ref = conv_dir / "conv_partial_art" / "old_obj_ref.txt"
    f_old_obj_ref.write_text("old obj ref", encoding="utf-8")
    f_new_kept = conv_dir / "conv_partial_art" / "new_kept.txt"
    f_new_kept.write_text("new kept", encoding="utf-8")

    a_old_unref = art_repo.register_artifact(
        team_id=agent.team_id,
        storage_path=str(f_old_unreferenced),
        owner_canonical_user_id=person,
        source_conversation_id="conv_partial_art",
        source_task_id=partial_tasks[0],
        artifact_kind="conversation_artifact",
        created_at_utc=old_ts,
    )
    a_old_obj = art_repo.register_artifact(
        team_id=agent.team_id,
        storage_path=str(f_old_obj_ref),
        owner_canonical_user_id=person,
        source_conversation_id="conv_partial_art",
        source_task_id=partial_tasks[0],
        artifact_kind="conversation_artifact",
        initial_refs=[(REF_KIND_OBJECTIVE, "lead_1::obj_active")],
        created_at_utc=old_ts,
    )
    a_new_kept = art_repo.register_artifact(
        team_id=agent.team_id,
        storage_path=str(f_new_kept),
        owner_canonical_user_id=person,
        source_conversation_id="conv_partial_art",
        source_task_id=partial_tasks[1],
        artifact_kind="conversation_artifact",
        created_at_utc=new_ts,
    )

    # Full conversation with a tool-result folder to verify failed-unlink retry.
    full_tasks = _seed(agent, person, "conv_full_retry", "Full retry cleanup", [120])
    retry_tool_dir = layout.tool_results_dir / full_tasks[0] / "20260701T000000Z_tu1_shell_111122223333"
    retry_tool_dir.mkdir(parents=True, exist_ok=True)
    retry_manifest = retry_tool_dir / "manifest.json"
    retry_manifest.write_text('{"manifest_version": 1}', encoding="utf-8")
    (retry_tool_dir / "block_0.txt").write_text("retry payload", encoding="utf-8")
    a_retry = art_repo.register_artifact(
        team_id=agent.team_id,
        storage_path=str(retry_manifest),
        owner_canonical_user_id=person,
        source_conversation_id="conv_full_retry",
        source_task_id=full_tasks[0],
        created_at_utc=old_ts,
    )

    # Stage an age-cutoff cleanup older than 30 days covering both conversations.
    staged = _stage(agent, what="both", older_than=(NOW - timedelta(days=30)).date().isoformat())
    store = HistoryCleanupRepository(agent.storage)
    assert store.start_deleting(
        staged["change_id"],
        approval={"mode": "agreement"},
        artifact_paths=[str(f_old_unreferenced), str(f_old_obj_ref)],
        at=NOW,
    )
    order = store.get(staged["change_id"])
    assert order is not None

    # Simulate a transient unlink failure for retry_manifest on the first carry_out_manager_part call.
    real_remove = history_cleanup.remove_artifact_output_path
    fail_retry_once = {"fail": True}

    def _flaky_remove(spath, **kwargs):
        if fail_retry_once["fail"] and str(spath) == str(retry_manifest):
            fail_retry_once["fail"] = False
            return False, "tool_result"
        return real_remove(spath, **kwargs)

    monkeypatch.setattr(history_cleanup, "remove_artifact_output_path", _flaky_remove)

    with pytest.raises(OSError):
        carry_out_manager_part(agent, order)

    # After first attempt: a_retry is purged in DB with file_removed_at_utc=None; retry_tool_dir still exists.
    retry_row_1 = art_repo.get_artifact(a_retry.artifact_id, include_purged=True, system_override=True)
    assert retry_row_1 is not None and retry_row_1.state == STATE_PURGED
    assert retry_row_1.file_removed_at_utc is None
    assert retry_tool_dir.is_dir()

    # Second attempt (retry): unlinks retry_tool_dir, confirms file_removed_at_utc, and completes!
    order_retry = store.get(staged["change_id"])
    assert order_retry is not None
    carry_out_manager_part(agent, order_retry)

    assert not f_old_unreferenced.exists()
    assert not retry_tool_dir.exists()
    purged_unref = art_repo.get_artifact(a_old_unref.artifact_id, include_purged=True, system_override=True)
    purged_retry = art_repo.get_artifact(a_retry.artifact_id, include_purged=True, system_override=True)
    assert purged_unref is not None and purged_unref.state == STATE_PURGED and purged_unref.file_removed_at_utc is not None
    assert purged_retry is not None and purged_retry.state == STATE_PURGED and purged_retry.file_removed_at_utc is not None

    # Newer partial-cutoff artifact and Objective-referenced artifact BOTH survive intact!
    assert f_new_kept.is_file()
    assert f_old_obj_ref.is_file()
    assert art_repo.get_artifact(a_new_kept.artifact_id, system_override=True).state == STATE_ACTIVE  # type: ignore[union-attr]
    assert art_repo.get_artifact(a_old_obj.artifact_id, system_override=True).state == STATE_ACTIVE  # type: ignore[union-attr]
