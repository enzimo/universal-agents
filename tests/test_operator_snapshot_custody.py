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
