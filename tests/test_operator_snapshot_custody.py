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


def _seed_runtime_task(
    settings,
    *,
    owner_id: str = "worker",
    task_id: str = "task-op-1",
    legacy_terminal: bool = False,
):
    from custom_agents.task_manager import TaskManager
    from custom_messages.enums import ProgressState

    mgr = TaskManager(db_path=settings.sqlite_path, storage_settings=settings)
    mgr.set_owner_identity(owner_id, "Worker", "team", "Worker")
    assert mgr.add_task(
        Task(
            task_id=task_id,
            task_type=MessageMetaType.REQUEST,
            problem_statement="Operator target",
        ),
        MessageHeader(),
        MessageMeta(is_response_requested=True),
        owner_person_id=None,
    )
    if legacy_terminal:
        info = mgr.get_task_info(task_id)
        assert info is not None
        info.state = ProgressState.FAILED
        info.task.errors = ["legacy failure"]
        info.task.task_state = [*(info.task.task_state or []), (ProgressState.FAILED, "2026-12-05T18:00:00+00:00")]
        mgr._persist_runtime_state(task_id=task_id)
    return mgr


def test_operator_fail_persisted_runtime_task_archives_after_transient_write_fault(
    tmp_path, monkeypatch
):
    from custom_agents.task_manager import TaskManager
    from custom_messages.enums import ProgressState

    settings = resolve_storage_settings(
        {"backend": "sqlite", "sqlite": {"path": str(tmp_path / "state.db")}}
    )
    _seed_runtime_task(settings, task_id="task-transient")

    orig_save = TaskManager._save_completed_task
    attempts = {"count": 0}

    def _flaky_save(self, *args, **kwargs):
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise RuntimeError("transient archive outage")
        return orig_save(self, *args, **kwargs)

    monkeypatch.setattr(TaskManager, "_save_completed_task", _flaky_save)

    result = strands_main._fail_persisted_runtime_task(
        storage_settings=settings,
        db_path=settings.sqlite_path,
        owner_agent_id="worker",
        task_id="task-transient",
        reason="Operator fail transient",
    )

    assert attempts["count"] == 2
    assert result["archived"] is True
    assert result["unarchived_task_ids"] == []
    check_mgr = TaskManager(db_path=settings.sqlite_path, storage_settings=settings)
    archived = check_mgr.get_task_from_db("task-transient")
    assert archived is not None and archived["status"] == ProgressState.FAILED


def test_operator_fail_persisted_runtime_task_reports_unarchived_and_marks_notified(
    tmp_path, monkeypatch
):
    from custom_agents.task_manager import TaskManager
    from custom_messages.contracts.runtime_snapshot_v3 import decode_runtime_snapshot

    settings = resolve_storage_settings(
        {"backend": "sqlite", "sqlite": {"path": str(tmp_path / "state.db")}}
    )
    _seed_runtime_task(settings, task_id="task-persist-fail")

    def _always_fail_save(self, *args, **kwargs):
        raise RuntimeError("persistent archive outage")

    monkeypatch.setattr(TaskManager, "_save_completed_task", _always_fail_save)

    result = strands_main._fail_persisted_runtime_task(
        storage_settings=settings,
        db_path=settings.sqlite_path,
        owner_agent_id="worker",
        task_id="task-persist-fail",
        reason="Operator fail persistent",
    )

    assert result["archived"] is False
    assert result["unarchived_task_ids"] == ["task-persist-fail"]
    repo = create_runtime_state_repository(settings)
    rows = repo.load_task_runtime_by_owner("worker")
    assert len(rows) == 1
    snap = decode_runtime_snapshot(rows[0].runtime_state_json)
    assert "task-persist-fail" in snap.terminalization_records
    assert snap.terminalization_records["task-persist-fail"].requester_notified is True


def test_operator_fail_persisted_runtime_task_finishes_legacy_unarchived_terminal_task(tmp_path):
    from custom_agents.task_manager import TaskManager
    from custom_messages.enums import ProgressState

    settings = resolve_storage_settings(
        {"backend": "sqlite", "sqlite": {"path": str(tmp_path / "state.db")}}
    )
    _seed_runtime_task(settings, task_id="task-legacy", legacy_terminal=True)

    result = strands_main._fail_persisted_runtime_task(
        storage_settings=settings,
        db_path=settings.sqlite_path,
        owner_agent_id="worker",
        task_id="task-legacy",
        reason="Operator finish legacy",
    )

    assert result["archived"] is True
    assert result["unarchived_task_ids"] == []
    check_mgr = TaskManager(db_path=settings.sqlite_path, storage_settings=settings)
    archived = check_mgr.get_task_from_db("task-legacy")
    assert archived is not None and archived["status"] == ProgressState.FAILED
    repo = create_runtime_state_repository(settings)
    rows = repo.load_task_runtime_by_owner("worker")
    assert rows == [] or json.loads(rows[0].runtime_state_json)["tasks"] == []


def test_operator_archive_failed_envelope_task_raises_and_marks_notified_on_archive_error(
    tmp_path, monkeypatch
):
    from custom_agents.task_manager import TaskManager
    from custom_messages.contracts.runtime_snapshot_v3 import decode_runtime_snapshot

    settings = resolve_storage_settings(
        {"backend": "sqlite", "sqlite": {"path": str(tmp_path / "state.db")}}
    )

    def _always_fail_save(self, *args, **kwargs):
        raise RuntimeError("persistent archive outage")

    monkeypatch.setattr(TaskManager, "_save_completed_task", _always_fail_save)

    context = strands_main.OperatorContext(
        storage_settings=settings,
        db_path=settings.sqlite_path,
        team_id="team",
        named_agent_type="Worker",
        is_team_lead=False,
        owner_agent_name="Worker",
    )
    with pytest.raises(RuntimeError, match="Failed to archive operator-selected task"):
        strands_main._archive_failed_envelope_task(
            context=context,
            owner_agent_id="worker",
            owner_agent_name="Worker",
            task_request=Task(
                task_id="task-deferred-err",
                task_type=MessageMetaType.REQUEST,
                problem_statement="Deferred",
            ),
            msg_header=MessageHeader(),
            msg_meta=MessageMeta(is_response_requested=True),
            reason="Operator deferred fail",
        )

    repo = create_runtime_state_repository(settings)
    rows = repo.load_task_runtime_by_owner("worker")
    assert len(rows) == 1
    snap = decode_runtime_snapshot(rows[0].runtime_state_json)
    assert "task-deferred-err" in snap.terminalization_records
    assert snap.terminalization_records["task-deferred-err"].requester_notified is True
