"""Unit tests for TaskTerminalizationRecord contract, codec, and atomic store persistence."""

from __future__ import annotations

import logging
from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from custom_agents.runtime_snapshot_codec import (
    SnapshotSource,
    capture_runtime_snapshot,
    capture_task,
    extract_remaining_snapshot,
    merge_adopted_workflow_state,
    restore_snapshot_state,
    shallow_clone_workflow_state,
)
from custom_agents.runtime_state_store import RuntimeStateStore
from custom_agents.task_records import TaskInfo
from custom_agents.task_runtime_state import (
    ExecutionRuntimeState,
    ObjectiveRuntimeState,
    PlanRuntimeState,
    TaskRuntimeState,
    WorkflowRuntimeState,
)
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.runtime_snapshot_v3 import (
    RuntimeSnapshotV3,
    TaskSnapshotRecord,
    TaskTerminalizationRecord,
    TerminalEffect,
    decode_runtime_snapshot,
)
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType, ProgressState


def _iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _task_info(task_id: str, state: ProgressState) -> TaskInfo:
    return TaskInfo.from_snapshot(
        task=Task(
            task_id=task_id,
            task_type=MessageMetaType.REQUEST,
            problem_statement=f"work for {task_id}",
            task_state=[(state, _iso())],
        ),
        header=MessageHeader(message_id=f"msg_{task_id}", timestamp=_iso()),
        meta=MessageMeta(),
        state=state,
        owner_person_id="person_1",
    )


def _snapshot_record(task_id: str, state: ProgressState) -> TaskSnapshotRecord:
    return capture_task(_task_info(task_id, state))


@pytest.mark.parametrize("state", [ProgressState.COMPLETED, ProgressState.FAILED, ProgressState.CANCELLED])
def test_terminalization_record_accepts_terminalized_states(state: ProgressState) -> None:
    record = TaskTerminalizationRecord(
        task_id="t-1",
        terminal_state=state,
        reason="done",
        completed_effects=[TerminalEffect.ERRORS, TerminalEffect.HISTORY],
    )
    assert record.terminal_state is state
    assert record.completed_effects == [TerminalEffect.ERRORS, TerminalEffect.HISTORY]


@pytest.mark.parametrize(
    "state",
    [ProgressState.ACCEPTED, ProgressState.IN_PROGRESS, ProgressState.WAITING, ProgressState.ABANDONED],
)
def test_terminalization_record_rejects_non_terminalized_states(state: ProgressState) -> None:
    with pytest.raises(ValidationError, match="terminalized state"):
        TaskTerminalizationRecord(task_id="t-1", terminal_state=state)


def test_snapshot_rejects_mismatched_terminalization_record_key() -> None:
    with pytest.raises(ValidationError, match="task_id"):
        RuntimeSnapshotV3(
            schema_version=3,
            terminalization_records={
                "wrong-key": TaskTerminalizationRecord(
                    task_id="t-1",
                    terminal_state=ProgressState.FAILED,
                )
            },
        )


def test_capture_and_restore_filter_mismatched_terminalization_records(caplog: pytest.LogCaptureFixture) -> None:
    matching = _task_info("t-match", ProgressState.FAILED)
    mismatched = _task_info("t-live", ProgressState.IN_PROGRESS)
    workflow = WorkflowRuntimeState(
        task_state=TaskRuntimeState(tasks={"t-match": matching, "t-live": mismatched}),
        plan_state=PlanRuntimeState(),
        objective_state=ObjectiveRuntimeState(),
        execution_state=ExecutionRuntimeState(
            terminalization_records={
                "t-match": TaskTerminalizationRecord(
                    task_id="t-match",
                    terminal_state=ProgressState.FAILED,
                    completed_effects=[TerminalEffect.ERRORS],
                ),
                "t-live": TaskTerminalizationRecord(
                    task_id="t-live",
                    terminal_state=ProgressState.FAILED,
                ),
            }
        ),
    )

    with caplog.at_level(logging.WARNING):
        captured = capture_runtime_snapshot(
            workflow,
            plans_enabled=False,
            objectives_enabled=False,
            logger=logging.getLogger("test_capture"),
        )
    assert list(captured.terminalization_records) == ["t-match"]
    assert any(
        getattr(rec, "event", None) == "terminalization_record_state_mismatch"
        and getattr(rec, "phase", None) == "capture"
        and getattr(rec, "task_id", None) == "t-live"
        for rec in caplog.records
    )
    caplog.clear()

    corrupted = RuntimeSnapshotV3(
        schema_version=3,
        tasks=[
            _snapshot_record("t-match", ProgressState.FAILED),
            _snapshot_record("t-live", ProgressState.IN_PROGRESS),
        ],
        terminalization_records={
            "t-match": TaskTerminalizationRecord(
                task_id="t-match",
                terminal_state=ProgressState.FAILED,
                completed_effects=[TerminalEffect.ERRORS],
            ),
            "t-live": TaskTerminalizationRecord(
                task_id="t-live",
                terminal_state=ProgressState.FAILED,
            ),
        },
    )
    with caplog.at_level(logging.WARNING):
        restored = restore_snapshot_state(
            [SnapshotSource("agent-a", _iso(), corrupted)],
            cancelled=set(),
            plans_enabled=False,
            objectives_enabled=False,
            logger=logging.getLogger("test_restore"),
        )
    assert list(restored.execution_state.terminalization_records) == ["t-match"]
    assert any(
        getattr(rec, "event", None) == "terminalization_record_state_mismatch"
        and getattr(rec, "task_id", None) == "t-live"
        for rec in caplog.records
    )


def test_save_task_runtime_task_persists_terminalization_record_atomically(tmp_path) -> None:
    store = RuntimeStateStore(db_path=str(tmp_path / "runtime.db"))
    initial = RuntimeSnapshotV3(
        schema_version=3,
        tasks=[_snapshot_record("t-1", ProgressState.IN_PROGRESS)],
    )
    store.save_task_runtime(
        owner_agent_id="agent-1",
        owner_agent_name="Lead",
        team_id="team-1",
        owner_named_agent_type="TeamLead",
        runtime_state_json=initial.model_dump_json(),
        expect_existing=False,
    )

    failed_task = _snapshot_record("t-1", ProgressState.FAILED)
    record = TaskTerminalizationRecord(
        task_id="t-1",
        terminal_state=ProgressState.FAILED,
        reason="boom",
        completed_effects=[TerminalEffect.ERRORS],
    )
    with pytest.raises(ValueError, match="does not match task"):
        store.save_task_runtime_task(
            owner_agent_id="agent-1",
            task=failed_task,
            task_plan_links={},
            task_objective_links={},
            plan_objective_links={},
            terminalization_record=TaskTerminalizationRecord(
                task_id="other",
                terminal_state=ProgressState.FAILED,
            ),
        )

    store.save_task_runtime_task(
        owner_agent_id="agent-1",
        task=failed_task,
        task_plan_links={},
        task_objective_links={},
        plan_objective_links={},
        terminalization_record=record,
    )
    rows = store.load_task_runtime_by_owner("agent-1")
    assert len(rows) == 1
    loaded = decode_runtime_snapshot(rows[0].runtime_state_json)
    assert loaded.tasks[0].state is ProgressState.FAILED
    assert loaded.terminalization_records["t-1"] == record


def test_incremental_adoption_helpers_carry_terminalization_records() -> None:
    rec_a = TaskTerminalizationRecord(
        task_id="t-a",
        terminal_state=ProgressState.FAILED,
        reason="err-a",
        completed_effects=[TerminalEffect.ERRORS],
    )
    rec_b = TaskTerminalizationRecord(
        task_id="t-b",
        terminal_state=ProgressState.CANCELLED,
        reason="stop-b",
    )
    snapshot = RuntimeSnapshotV3(
        schema_version=3,
        tasks=[
            _snapshot_record("t-a", ProgressState.FAILED),
            _snapshot_record("t-b", ProgressState.CANCELLED),
        ],
        terminalization_records={"t-a": rec_a, "t-b": rec_b},
    )

    remaining = extract_remaining_snapshot(
        snapshot,
        removed_task_ids={"t-a"},
        plans_enabled=False,
        objectives_enabled=False,
    )
    assert remaining is not None
    assert [t.task_id for t in remaining.tasks] == ["t-b"]
    assert list(remaining.terminalization_records) == ["t-b"]
    assert remaining.terminalization_records["t-b"] == rec_b

    adopted = restore_snapshot_state(
        [SnapshotSource("gone-agent", _iso(), snapshot)],
        cancelled=set(),
        plans_enabled=False,
        objectives_enabled=False,
        logger=logging.getLogger("test_adopt"),
        taken_elsewhere={"t-b": "not_in_adoption_batch"},
    )
    assert list(adopted.execution_state.terminalization_records) == ["t-a"]

    target = WorkflowRuntimeState(
        TaskRuntimeState(),
        PlanRuntimeState(),
        ObjectiveRuntimeState(),
        ExecutionRuntimeState(),
    )
    cloned = shallow_clone_workflow_state(adopted)
    assert cloned.execution_state.terminalization_records == {"t-a": rec_a}
    cloned.execution_state.terminalization_records.clear()
    assert adopted.execution_state.terminalization_records == {"t-a": rec_a}

    added = merge_adopted_workflow_state(
        target,
        adopted,
        plans_enabled=False,
        objectives_enabled=False,
    )
    assert added == ["t-a"]
    assert target.execution_state.terminalization_records == {"t-a": rec_a}


def test_persist_task_history_logs_mismatched_terminalization_record(
    tmp_path, caplog: pytest.LogCaptureFixture
) -> None:
    from custom_agents.task_manager import TaskManager

    manager = TaskManager(
        db_path=str(tmp_path / "tasks.db"),
        logger=logging.getLogger("test_persist_mismatch"),
    )
    manager.set_owner_identity(
        agent_id="agent-1",
        agent_name="Lead",
        team_id="team-1",
        named_agent_type="TeamLead",
    )
    task = Task(
        task_id="t-live",
        task_type=MessageMetaType.REQUEST,
        problem_statement="work",
    )
    manager.add_task(
        task,
        MessageHeader(message_id="msg-1", timestamp=_iso()),
        MessageMeta(),
        owner_person_id="person-1",
    )
    manager.execution_state.terminalization_records["t-live"] = TaskTerminalizationRecord(
        task_id="t-live",
        terminal_state=ProgressState.FAILED,
        reason="stale",
    )
    with caplog.at_level(logging.WARNING, logger="test_persist_mismatch"):
        assert manager.runtime_snapshot_coordinator.persist_task_history("t-live") is True

    assert any(
        getattr(rec, "event", None) == "terminalization_record_state_mismatch"
        and getattr(rec, "phase", None) == "persist_task_history"
        and getattr(rec, "task_id", None) == "t-live"
        for rec in caplog.records
    )
    rows = manager.runtime_state_store.load_task_runtime_by_owner("agent-1")
    loaded = decode_runtime_snapshot(rows[0].runtime_state_json)
    assert "t-live" not in loaded.terminalization_records


def test_get_archived_task_by_archive_id_is_exact_and_per_agent(tmp_path) -> None:
    from storage.task_archive_repository import SqliteTaskArchiveRepository

    repo = SqliteTaskArchiveRepository(str(tmp_path / "archive.db"))
    repo.save_completed_task(
        archive_id="lead-1::task-1",
        task_id="task-1",
        owner_agent_id="lead-1",
        owner_agent_name="Lead",
        team_id="team-1",
        task_json="{}",
        status=ProgressState.CANCELLED.value,
        owner_canonical_user_id="person-1",
    )
    lead_row = repo.get_archived_task_by_archive_id("lead-1::task-1")
    assert lead_row is not None
    assert lead_row.owner_agent_id == "lead-1"
    assert lead_row.status == ProgressState.CANCELLED.value
    # Same task_id under a different agent does not collide.
    assert repo.get_archived_task_by_archive_id("worker-1::task-1") is None
    assert repo.get_archived_task_by_archive_id("") is None

    repo.save_completed_task(
        archive_id="worker-1::task-1",
        task_id="task-1",
        owner_agent_id="worker-1",
        owner_agent_name="Worker",
        team_id="team-1",
        task_json="{}",
        status=ProgressState.CANCELLED.value,
        owner_canonical_user_id="person-1",
    )
    worker_row = repo.get_archived_task_by_archive_id("worker-1::task-1")
    assert worker_row is not None
    assert worker_row.owner_agent_id == "worker-1"
