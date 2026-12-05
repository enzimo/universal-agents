import json

import pytest

import strands_main
from custom_messages.contracts.envelope_v1 import MessageEnvelope
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType
from storage.config import resolve_storage_settings
from storage.runtime_state_repository import create_runtime_state_repository


@pytest.mark.parametrize("archive_fails", [True, False])
def test_operator_deferred_failure_keeps_custody_until_archive_commits(
    tmp_path, monkeypatch, archive_fails
):
    settings = resolve_storage_settings(
        {"backend": "sqlite", "sqlite": {"path": str(tmp_path / "state.db")}}
    )
    repository = create_runtime_state_repository(settings)
    envelope = MessageEnvelope(
        msg_content=Task(
            task_id="pending",
            task_type=MessageMetaType.REQUEST,
            problem_statement="Pending",
        ),
        msg_header=MessageHeader(),
        msg_meta=MessageMeta(),
    )
    repository.add_deferred_message(
        owner_agent_id="worker",
        owner_agent_name="Worker",
        team_id="team",
        owner_named_agent_type="Worker",
        message_id=envelope.msg_header.message_id,
        envelope_json=json.dumps(envelope.model_dump(mode="json")),
        first=False,
        expect_existing=False,
    )
    original = repository.load_deferred_messages_by_owner("worker")

    def archive(**kwargs):
        assert repository.load_deferred_messages_by_owner("worker") == original
        if archive_fails:
            raise RuntimeError("injected archive failure")
        return kwargs["task_request"].task_id

    monkeypatch.setattr(strands_main, "_archive_failed_envelope_task", archive)
    context = strands_main.OperatorContext(
        storage_settings=settings,
        db_path=settings.sqlite_path,
        team_id="team",
        named_agent_type="Worker",
        is_team_lead=False,
        owner_agent_name="Worker",
    )
    if archive_fails:
        with pytest.raises(RuntimeError, match="injected archive failure"):
            strands_main._fail_latest_deferred_task(
                context=context, owner_agent_id="worker", reason="Operator stop"
            )
        assert repository.load_deferred_messages_by_owner("worker") == original
    else:
        outcome = strands_main._fail_latest_deferred_task(
            context=context, owner_agent_id="worker", reason="Operator stop"
        )
        assert outcome["task_id"] == "pending"
        assert (
            json.loads(
                repository.load_deferred_messages_by_owner("worker")[0].messages_json
            )
            == []
        )


def test_operator_missing_task_does_not_remove_snapshot(tmp_path):
    settings = resolve_storage_settings(
        {"backend": "sqlite", "sqlite": {"path": str(tmp_path / "state.db")}}
    )
    repository = create_runtime_state_repository(settings)
    repository.save_task_runtime(
        expect_existing=False,
        owner_agent_id="worker",
        owner_agent_name="Worker",
        team_id="team",
        owner_named_agent_type="Worker",
        runtime_state_json='{"schema_version":3,"tasks":[]}',
    )
    original = repository.load_task_runtime_by_owner("worker")
    with pytest.raises(RuntimeError, match="not present"):
        strands_main._fail_persisted_runtime_task(
            storage_settings=settings,
            db_path=settings.sqlite_path,
            owner_agent_id="worker",
            task_id="missing",
            reason="Operator stop",
        )
    assert repository.load_task_runtime_by_owner("worker") == original


def test_operator_deferred_archive_unarchived_keeps_envelope_intact(
    tmp_path, monkeypatch
):
    """C13/C15: _archive_failed_envelope_task raises if archival did not commit,
    preserves the deferred envelope, and marks requester_notified on the persisted FAILED record."""
    from storage.task_archive_repository import SqliteTaskArchiveRepository

    settings = resolve_storage_settings(
        {"backend": "sqlite", "sqlite": {"path": str(tmp_path / "state.db")}}
    )
    repository = create_runtime_state_repository(settings)
    envelope = MessageEnvelope(
        msg_content=Task(
            task_id="pending-unarchived",
            task_type=MessageMetaType.REQUEST,
            problem_statement="Pending",
        ),
        msg_header=MessageHeader(),
        msg_meta=MessageMeta(),
    )
    repository.add_deferred_message(
        owner_agent_id="worker",
        owner_agent_name="Worker",
        team_id="team",
        owner_named_agent_type="Worker",
        message_id=envelope.msg_header.message_id,
        envelope_json=json.dumps(envelope.model_dump(mode="json")),
        first=False,
        expect_existing=False,
    )
    original = repository.load_deferred_messages_by_owner("worker")

    def fail_archive(self, *args, **kwargs):
        raise RuntimeError("archive store offline")

    monkeypatch.setattr(
        SqliteTaskArchiveRepository, "save_completed_task", fail_archive
    )
    context = strands_main.OperatorContext(
        storage_settings=settings,
        db_path=settings.sqlite_path,
        team_id="team",
        named_agent_type="Worker",
        is_team_lead=False,
        owner_agent_name="Worker",
    )
    with pytest.raises(RuntimeError, match="Failed to archive operator-selected task"):
        strands_main._fail_latest_deferred_task(
            context=context, owner_agent_id="worker", reason="Operator stop"
        )
    assert repository.load_deferred_messages_by_owner("worker") == original

    # The persisted FAILED record must mark requester_notified=True so startup
    # recovery does not emit an unexpected error reply for an operator-failed task.
    runtime_rows = repository.load_task_runtime_by_owner("worker")
    assert runtime_rows
    snapshot = json.loads(runtime_rows[0].runtime_state_json)
    records = snapshot.get("terminalization_records") or {}
    assert "pending-unarchived" in records
    assert records["pending-unarchived"]["requester_notified"] is True


def test_operator_runtime_fail_reports_archive_outcome_and_marks_requester_notified(
    tmp_path, monkeypatch, caplog
):
    """C13: _fail_persisted_runtime_task reports archived status, warns when unarchived, and marks requester_notified."""
    import logging
    from custom_agents.task_manager import TaskManager
    from storage.task_archive_repository import SqliteTaskArchiveRepository

    settings = resolve_storage_settings(
        {"backend": "sqlite", "sqlite": {"path": str(tmp_path / "state.db")}}
    )
    seed_mgr = TaskManager(
        db_path=settings.sqlite_path,
        logger=logging.getLogger("SeedTest"),
        storage_settings=settings,
    )
    seed_mgr.set_owner_identity("worker", "Worker", "team", "Worker")
    seed_mgr.add_task(
        Task(
            task_id="t-stuck-archive",
            task_type=MessageMetaType.REQUEST,
            problem_statement="Work item",
        ),
        MessageHeader(),
        MessageMeta(),
        owner_person_id=None,
    )
    seed_mgr.add_task(
        Task(
            task_id="t-happy-archive",
            task_type=MessageMetaType.REQUEST,
            problem_statement="Second work item",
        ),
        MessageHeader(),
        MessageMeta(),
        owner_person_id=None,
    )

    orig_save = SqliteTaskArchiveRepository.save_completed_task

    def fail_only_stuck(self, *args, **kwargs):
        task_id = args[0] if args else kwargs.get("task_id")
        if task_id == "t-stuck-archive":
            raise RuntimeError("archive store offline")
        return orig_save(self, *args, **kwargs)

    monkeypatch.setattr(
        SqliteTaskArchiveRepository, "save_completed_task", fail_only_stuck
    )

    # Unarchived path: warns, returns archived=False, unarchived_task_ids=[...], marks requester_notified=True
    with caplog.at_level(logging.WARNING, logger="TaskRuntimeOperator"):
        unarchived_res = strands_main._fail_persisted_runtime_task(
            storage_settings=settings,
            db_path=settings.sqlite_path,
            owner_agent_id="worker",
            task_id="t-stuck-archive",
            reason="Operator stop",
        )
    assert unarchived_res["archived"] is False
    assert unarchived_res["unarchived_task_ids"] == ["t-stuck-archive"]
    assert any(
        "event=operator_fail_left_unarchived" in rec.getMessage()
        for rec in caplog.records
    )

    # Reload snapshot and confirm requester_notified=True on the persisted terminalization record.
    repo = create_runtime_state_repository(settings)
    rows = repo.load_task_runtime_by_owner("worker")
    snapshot = json.loads(rows[0].runtime_state_json)
    records = snapshot.get("terminalization_records") or {}
    assert "t-stuck-archive" in records
    assert records["t-stuck-archive"]["requester_notified"] is True

    # Happy path: archives immediately and reports archived=True, unarchived_task_ids=[]
    happy_res = strands_main._fail_persisted_runtime_task(
        storage_settings=settings,
        db_path=settings.sqlite_path,
        owner_agent_id="worker",
        task_id="t-happy-archive",
        reason="Operator stop",
    )
    assert happy_res["archived"] is True
    assert happy_res["unarchived_task_ids"] == []


@pytest.mark.parametrize("legacy_state", ["failed", "completed"])
def test_f10_operator_finishes_legacy_unarchived_terminal_task_without_automatic_sweep(
    tmp_path, legacy_state
):
    """F10: automatic sweep leaves legacy terminal tasks without a record untouched, while operator targeting finishes and archives them."""
    import logging
    from custom_agents.task_manager import TaskManager
    from custom_messages.enums import ProgressState

    settings = resolve_storage_settings(
        {"backend": "sqlite", "sqlite": {"path": str(tmp_path / f"f10_{legacy_state}.db")}}
    )
    seed_mgr = TaskManager(
        db_path=settings.sqlite_path,
        logger=logging.getLogger("SeedF10"),
        storage_settings=settings,
    )
    seed_mgr.set_owner_identity("worker", "Worker", "team", "Worker")
    task_id = f"legacy-{legacy_state}"
    assert seed_mgr.add_task(
        Task(
            task_id=task_id,
            task_type=MessageMetaType.REQUEST,
            problem_statement="Legacy terminal work",
        ),
        MessageHeader(),
        MessageMeta(),
        owner_person_id=None,
    )
    target_state = ProgressState(legacy_state)
    # Persist terminal state WITHOUT a TaskTerminalizationRecord (as an earlier binary left behind).
    assert seed_mgr.update_main_task_state(
        task_id, target_state, "2026-12-05T12:00:00+00:00"
    )
    assert seed_mgr.execution_state.terminalization_records == {}

    # Lead ruling: automatic sweep must NOT touch legacy terminal tasks without a record.
    check_mgr = TaskManager(
        db_path=settings.sqlite_path,
        logger=logging.getLogger("CheckF10"),
        storage_settings=settings,
    )
    check_mgr.set_owner_identity("worker", "Worker", "team", "Worker")
    assert check_mgr.restore_runtime_state() is not None
    assert check_mgr.finish_pending_terminalizations(spaced_pass=False) == []
    assert check_mgr.get_task_info(task_id) is not None
    assert check_mgr.get_task_from_db(task_id) is None

    # Operator explicitly targeting the task calls finish_task_terminalization and archives it.
    res = strands_main._fail_persisted_runtime_task(
        storage_settings=settings,
        db_path=settings.sqlite_path,
        owner_agent_id="worker",
        task_id=task_id,
        reason="Operator legacy cleanup",
    )
    assert res["archived"] is True
    assert res["unarchived_task_ids"] == []

    verify_mgr = TaskManager(
        db_path=settings.sqlite_path,
        logger=logging.getLogger("VerifyF10"),
        storage_settings=settings,
    )
    verify_mgr.set_owner_identity("worker", "Worker", "team", "Worker")
    assert verify_mgr.restore_runtime_state() is None
    archived = verify_mgr.get_task_from_db(task_id)
    assert archived is not None
    assert archived["status"] == target_state


def test_f10_c19_operator_fail_does_not_finish_or_archive_terminal_delegated_subtask_descendant(
    tmp_path, monkeypatch
):
    """C19: operator finish branch applies only to resolved_task_id; a terminal delegated subtask descendant stays a no-op and is not archived."""
    import logging
    from custom_agents.task_manager import TaskManager
    from custom_messages.enums import ProgressState

    settings = resolve_storage_settings(
        {"backend": "sqlite", "sqlite": {"path": str(tmp_path / "f10_c19_descendant.db")}}
    )
    seed_mgr = TaskManager(
        db_path=settings.sqlite_path,
        logger=logging.getLogger("SeedC19"),
        storage_settings=settings,
    )
    seed_mgr.set_owner_identity("lead", "Lead", "team", "TeamArchitect")
    assert seed_mgr.add_task(
        Task(
            task_id="root-live",
            task_type=MessageMetaType.REQUEST,
            problem_statement="Root work waiting on subtasks",
        ),
        MessageHeader(),
        MessageMeta(),
        owner_person_id=None,
    )
    assert seed_mgr.add_subtask(
        parent_task_id="root-live",
        subtask=Task(
            task_id="sub-completed",
            parent_task_id="root-live",
            task_type=MessageMetaType.REQUEST,
            problem_statement="Delegated tracking copy",
        ),
        header=MessageHeader(),
        meta=MessageMeta(),
    )
    # Mark the delegated subtask tracking copy COMPLETED in the parent's snapshot without a terminalization record.
    assert seed_mgr.update_main_task_state(
        "sub-completed", ProgressState.COMPLETED, "2026-12-05T12:00:00+00:00"
    )
    assert seed_mgr.execution_state.terminalization_records == {}

    emitted_for_sub: list[dict[str, object]] = []
    finished_task_ids: list[str] = []
    orig_emit = TaskManager._emit_activity
    orig_finish = TaskManager.finish_task_terminalization

    def spy_emit(self, *args, **kwargs):
        if kwargs.get("task_id") == "sub-completed":
            emitted_for_sub.append(dict(kwargs))
        return orig_emit(self, *args, **kwargs)

    def spy_finish(self, task_id, *args, **kwargs):
        finished_task_ids.append(task_id)
        return orig_finish(self, task_id, *args, **kwargs)

    monkeypatch.setattr(TaskManager, "_emit_activity", spy_emit)
    monkeypatch.setattr(TaskManager, "finish_task_terminalization", spy_finish)

    res = strands_main._fail_persisted_runtime_task(
        storage_settings=settings,
        db_path=settings.sqlite_path,
        owner_agent_id="lead",
        task_id="root-live",
        reason="Operator stopped root",
    )
    assert res["archived"] is True
    assert res["unarchived_task_ids"] == []
    assert "sub-completed" not in finished_task_ids
    assert emitted_for_sub == []

    verify_mgr = TaskManager(
        db_path=settings.sqlite_path,
        logger=logging.getLogger("VerifyC19"),
        storage_settings=settings,
    )
    verify_mgr.set_owner_identity("lead", "Lead", "team", "TeamArchitect")
    assert verify_mgr.restore_runtime_state() is None
    root_archived = verify_mgr.get_task_from_db("root-live")
    assert root_archived is not None
    assert root_archived["status"] == ProgressState.FAILED
    # The terminal delegated subtask tracking copy must NOT have been synthesized or archived into this agent's archive.
    assert verify_mgr.get_task_from_db("sub-completed") is None
