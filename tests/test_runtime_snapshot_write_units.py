"""Task-sized writes and snapshot custody on the real persisted layout."""

from dataclasses import replace
import asyncio
import json
import logging
import os
from types import SimpleNamespace
from uuid import uuid4

import pytest

from custom_agents.subtask_watchdog_runtime import (
    prepare_local_task_finalization_before_dispatch,
)
from custom_agents.task_manager import TaskManager
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import Task, TaskAnswer, TaskHistoryEntry
from custom_messages.enums import MessageMetaType, ProgressState
from custom_messages.records.task_results import TaskResultUpdate
from storage.config import resolve_storage_settings
from storage.runtime_custody import RuntimeRecoveryConflict


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=[pytest.mark.live, pytest.mark.postgres])])
def manager(request, tmp_path):
    if request.param == "postgres":
        dsn = os.environ.get("LIVE_TEST_POSTGRES_DSN")
        if not dsn:
            pytest.skip("LIVE_TEST_POSTGRES_DSN required")
        settings = resolve_storage_settings(
            {"backend": "postgres", "postgres": {"dsn": dsn}}
        )
    else:
        settings = resolve_storage_settings(
            {"backend": "sqlite", "sqlite": {"path": str(tmp_path / "state.db")}}
        )
    manager = TaskManager(
        storage_settings=settings, db_path=settings.sqlite_path or "unused.db"
    )
    owner = f"write_unit_{uuid4().hex}"
    manager.set_owner_identity(owner, "Writer", owner, "Worker")
    for task_id, size in (("small", 20), ("large", 500_000)):
        task = Task(
            task_id=task_id,
            task_type=MessageMetaType.REQUEST,
            execution_history=[TaskHistoryEntry(summary="x" * size)],
        )
        manager.add_task(task, MessageHeader(), MessageMeta(), owner_person_id=None)
    yield manager
    manager.runtime_state_store.clear_task_runtime(owner)
    manager.runtime_state_store.clear_task_runtime(owner + "_replacement")


def test_history_write_does_not_write_other_task_payloads(manager, monkeypatch):
    repo = manager.runtime_state_store._repository
    write = repo._write_task_records
    written = []

    def observe(conn, owner, records, *, replace_all, team_id):
        written.append((records, replace_all))
        return write(conn, owner, records, replace_all=replace_all, team_id=team_id)

    monkeypatch.setattr(repo, "_write_task_records", observe)
    manager.append_history_entry("small", "one new event")
    assert len(written) == 1
    records, replace_all = written[0]
    assert replace_all is False
    assert {key for section, key in records if section == "tasks"} == {"small"}
    assert sum(len(payload) for payload in records.values()) < 10_000
    restored = json.loads(
        repo.load_task_runtime_by_owner(manager.identity.owner_agent_id)[
            0
        ].runtime_state_json
    )
    tasks = {task["task_id"]: task["task"] for task in restored["tasks"]}
    assert tasks["small"]["execution_history"][-1]["summary"] == "one new event"
    assert len(tasks["large"]["execution_history"][0]["summary"]) == 500_000


def test_failed_partial_write_rolls_back_database_and_history(manager, monkeypatch):
    repo = manager.runtime_state_store._repository
    owner = manager.identity.owner_agent_id
    before = repo.load_task_runtime_by_owner(owner)
    history = list(manager.get_task_info("small").task.execution_history)
    write = repo._write_task_records

    def fail_after_write(*args, **kwargs):
        write(*args, **kwargs)
        raise RuntimeError("failure before commit")

    monkeypatch.setattr(repo, "_write_task_records", fail_after_write)
    with pytest.raises(RuntimeError, match="failure before commit"):
        manager.append_history_entry("small", "must roll back")
    assert repo.load_task_runtime_by_owner(owner) == before
    assert manager.get_task_info("small").task.execution_history == history


def test_failed_result_write_restores_owned_record_and_database(manager, monkeypatch):
    repo = manager.runtime_state_store._repository
    before = repo.load_task_runtime_by_owner(manager.identity.owner_agent_id)
    task = manager.get_task_info("small").task.model_copy(deep=True)
    write = repo._write_task_records

    def fail_after_write(*args, **kwargs):
        write(*args, **kwargs)
        raise RuntimeError("result commit failed")

    monkeypatch.setattr(repo, "_write_task_records", fail_after_write)
    with pytest.raises(RuntimeError, match="result commit failed"):
        manager.update_task_result(
            "small", TaskResultUpdate(answer="must roll back", errors=["failed"])
        )
    assert manager.get_task_info("small").task == task
    assert repo.load_task_runtime_by_owner(manager.identity.owner_agent_id) == before


def test_durable_cancellation_wins_over_late_result(manager):
    from datetime import datetime, timezone

    before = manager.get_task_info("small").task.model_copy(deep=True)
    manager.record_execution_graph_cancelled(
        root_task_id="small",
        task_ids=["small"],
        canonical_user_id=None,
        command_id="stop-result-test",
        reason="stopped",
        cancelled_at=datetime.now(timezone.utc).isoformat(),
    )
    assert (
        manager.update_task_result("small", TaskResultUpdate(answer="too late")) is None
    )
    assert manager.get_task_info("small").task == before


def test_result_write_accepts_and_persists_structured_task_answer(manager):
    structured_answer = TaskAnswer(
        answer="Completed structured report.",
        tools_used=["search_knowledge"],
        forwarded_from_task_id="sub_123",
        forward_note="Forwarded verbatim.",
        forwarded_text_file={"blob_id": "blob_1", "sha256": "a" * 64, "bytes": 42},
        forwarded_artifacts=[{"name": "report.md", "blob_id": "blob_2"}],
    )
    updated = manager.update_task_result(
        "small", TaskResultUpdate(answer=structured_answer)
    )
    assert updated is not None
    assert updated.task.answer == structured_answer

    # Verify deep-copy isolation from caller mutations.
    structured_answer.tools_used.append("mutated_after_commit")
    owned = manager.get_task_info("small")
    assert owned is not None
    assert isinstance(owned.task.answer, TaskAnswer)
    assert owned.task.answer.tools_used == ["search_knowledge"]

    # Verify persisted snapshot round-trips TaskAnswer cleanly.
    repo = manager.runtime_state_store._repository
    restored = json.loads(
        repo.load_task_runtime_by_owner(manager.identity.owner_agent_id)[
            0
        ].runtime_state_json
    )
    tasks = {entry["task_id"]: Task.model_validate(entry["task"]) for entry in restored["tasks"]}
    restored_answer = tasks["small"].answer
    assert isinstance(restored_answer, TaskAnswer)
    assert restored_answer.answer == "Completed structured report."
    assert restored_answer.tools_used == ["search_knowledge"]
    assert restored_answer.forwarded_from_task_id == "sub_123"
    assert restored_answer.forward_note == "Forwarded verbatim."
    assert restored_answer.forwarded_text_file == {"blob_id": "blob_1", "sha256": "a" * 64, "bytes": 42}
    assert restored_answer.forwarded_artifacts == [{"name": "report.md", "blob_id": "blob_2"}]


def test_prepare_local_task_finalization_before_dispatch_accepts_task_answer(manager):
    notified: list[str] = []

    async def _notify_context_after_turn(*, task_info, task_status):
        notified.append(f"{task_info.task.task_id}:{task_status}")

    agent = SimpleNamespace(
        task_manager=manager,
        stores=SimpleNamespace(
            conversation_store=None,
            conversation_compactor=None,
            conversation_artifact_offloader=None,
            conversation_summary_generator=None,
        ),
        notify_context_after_turn=_notify_context_after_turn,
        logger=logging.getLogger("test_prepare_local_task_finalization"),
        id=manager.identity.owner_agent_id,
        name="Writer",
        team_id=manager.identity.team_id,
        named_agent_type="Worker",
    )
    incoming = manager.get_task_info("small").task
    structured_answer = TaskAnswer(
        answer="Worker report finished.",
        tools_used=["list_files"],
    )
    outgoing = Task(
        task_id=incoming.task_id,
        task_type=MessageMetaType.RESPONSE,
        answer=structured_answer,
    )

    prepared = asyncio.run(
        prepare_local_task_finalization_before_dispatch(
            agent,
            incoming_task=incoming,
            outgoing_task=outgoing,
        )
    )
    assert prepared is True
    assert notified == [f"small:{ProgressState.COMPLETED.value}"]
    updated = manager.get_task_info("small")
    assert updated is not None
    assert updated.state == ProgressState.FINALIZING_PLAN
    assert updated.task.answer == structured_answer


def test_partial_write_invalidates_a_previously_read_recovery_version(manager):
    repo = manager.runtime_state_store._repository
    owner = manager.identity.owner_agent_id
    before = repo.load_task_runtime_by_owner(owner)
    manager.append_history_entry("small", "new durable information")
    with pytest.raises(RuntimeRecoveryConflict):
        repo.commit_task_runtime_recovery(
            sources=before,
            replacement=replace(before[0], owner_agent_id=owner + "_replacement"),
        )
    assert repo.load_task_runtime_by_owner(owner)
    assert repo.load_task_runtime_by_owner(owner + "_replacement") == []


def test_former_owner_cannot_recreate_custody_with_a_history_write(manager):
    repo = manager.runtime_state_store._repository
    owner = manager.identity.owner_agent_id
    before = repo.load_task_runtime_by_owner(owner)
    repo.commit_task_runtime_recovery(
        sources=before,
        replacement=replace(before[0], owner_agent_id=owner + "_replacement"),
    )
    with pytest.raises(RuntimeRecoveryConflict):
        manager.append_history_entry("small", "stale owner")
    assert repo.load_task_runtime_by_owner(owner) == []
    assert (
        repo.load_task_runtime_by_owner(owner + "_replacement")[0].runtime_state_json
        == before[0].runtime_state_json
    )


@pytest.mark.parametrize("taker_finished", [False, True])
def test_partial_write_releases_only_a_task_that_moved_elsewhere(manager, taker_finished):
    """F3/EV-2/DI-2: Moving one task to another holder (active OR already finished) releases ONLY
    that task from the former holder on subsequent saves while keeping its other task intact."""
    from datetime import datetime, timedelta, timezone

    from storage.runtime_custody import RuntimeCustodyLost
    from storage.team_custody_repository import (
        CommandOutcome,
        NewTaskCustodyRequest,
        TeamCustodyRepository,
    )

    owner = manager.identity.owner_agent_id
    other_holder = owner + "_taker"
    now = datetime.now(timezone.utc)
    custody_repo = TeamCustodyRepository(manager.storage_settings)
    for idx, tid in enumerate(("small", "large"), start=1):
        custody_repo.record_task_request_copy(
            NewTaskCustodyRequest(
                team_id=owner,
                task_id=tid,
                root_task_id=tid,
                parent_task_id=None,
                request_id=f"req_{tid}",
                task_number=idx,
                origin="delegation",
                requester_id="lead_1",
                requester_target="agent",
                target_kind="pool",
                target_id="Worker",
                dispatch_message_id=f"msg_{tid}",
                authority_token=None,
                person_ref=None,
                schedule_id=None,
                objective_id=None,
                copy_expires_at=now + timedelta(hours=1),
                now=now,
                sender_roles=frozenset({"lead_host"}),
                sender_agent_id="lead_1",
                sender_session_role="lead",
            )
        )
        claim = custody_repo.process_claim(
            team_id=owner,
            task_id=tid,
            claimant_agent_id=owner,
            claimant_runtime_id="rt_owner",
            claimant_agent_type="Worker",
            claimant_roles=frozenset({"worker_host"}),
            claimant_agent_types=frozenset({"Worker"}),
            claimant_session_role="worker",
            custody_window={"renewed_by": "host_record", "seconds": 300},
            now=now + timedelta(seconds=1),
        )
        assert claim.decision == "confirmed"

    # Move ONLY "small" to other_holder via custody reassignment (and optionally finish it there).
    decided = custody_repo.decide_custody_reassign(
        team_id=owner,
        task_id="small",
        seen_custody_token=1,
        target_kind="agent",
        target_id=other_holder,
        new_holder_runtime_id="rt_other",
        new_holder_agent_type="Worker",
        new_holder_session_id="sess_other",
        new_custody_window={"renewed_by": "host_record", "seconds": 300},
        now=now + timedelta(seconds=2),
        command_outcome=CommandOutcome(
            team_id=owner,
            retry_key=f"rk_{uuid4().hex}",
            person_id="p_admin",
            kind="custody.decide",
            body_digest="bd_1",
            now=now + timedelta(seconds=2),
            reply_for=lambda r: r,
        ),
    )
    assert decided.record is not None and decided.record.holder_agent_id == other_holder
    if taker_finished:
        res = custody_repo.record_task_result_copy(
            team_id=owner,
            task_id="small",
            sender_agent_id=other_holder,
            sender_is_team_services=False,
            outcome_state="completed",
            outcome_custody_token=int(decided.record.custody_token),
            now=now + timedelta(seconds=3),
        )
        assert res.record is not None and res.record.state == "completed"

    # Simulate stale owner whose saved task_order lost "small" (or full rewrite) trying to write "large" vs "small":
    manager.runtime_state_store._repository.commit_incremental_task_adoption(
        source=manager.runtime_state_store._repository.load_task_runtime_by_owner(owner)[0],
        remaining_source=replace(
            manager.runtime_state_store._repository.load_task_runtime_by_owner(owner)[0],
            runtime_state_json=json.dumps(
                {
                    **json.loads(
                        manager.runtime_state_store._repository.load_task_runtime_by_owner(owner)[
                            0
                        ].runtime_state_json
                    ),
                    "tasks": [
                        t
                        for t in json.loads(
                            manager.runtime_state_store._repository.load_task_runtime_by_owner(owner)[
                                0
                            ].runtime_state_json
                        )["tasks"]
                        if t["task_id"] != "small"
                    ],
                }
            ),
        ),
        replacement=None,
        adopted_task_ids=("small",),
        expect_replacement_existing=False,
    )

    # Writing to the moved task raises RuntimeCustodyLost and drops ONLY "small"; "large" survives!
    with pytest.raises(RuntimeCustodyLost) as exc_info:
        manager.append_history_entry("small", "late write after move")
    assert exc_info.value.lost_task_ids == ("small",)
    assert manager.get_task_info("small") is None
    assert manager.get_task_info("large") is not None

    # Healthy task "large" continues saving cleanly!
    manager.append_history_entry("large", "still owned by original holder")
    assert manager.get_task_info("large").task.execution_history[-1].summary == "still owned by original holder"


@pytest.mark.parametrize("non_claimed_transition", ["handed_back", "cancelled"])
def test_former_holder_cannot_resurrect_handed_back_or_cancelled_task(manager, non_claimed_transition):
    """F3/DI-2: A former holder saving another task drops a handed_back or cancelled task instead of
    resurrecting it in active_task_runtime or crashing with unhandled TaskCustodyFinished."""
    from datetime import datetime, timedelta, timezone

    from storage.team_custody_repository import NewTaskCustodyRequest, TeamCustodyRepository

    owner = manager.identity.owner_agent_id
    now = datetime.now(timezone.utc)
    custody_repo = TeamCustodyRepository(manager.storage_settings)
    for idx, tid in enumerate(("small", "large"), start=1):
        custody_repo.record_task_request_copy(
            NewTaskCustodyRequest(
                team_id=owner,
                task_id=tid,
                root_task_id=tid,
                parent_task_id=None,
                request_id=f"req_{tid}",
                task_number=idx,
                origin="delegation",
                requester_id="lead_1",
                requester_target="agent",
                target_kind="pool",
                target_id="Worker",
                dispatch_message_id=f"msg_{tid}",
                authority_token=None,
                person_ref=None,
                schedule_id=None,
                objective_id=None,
                copy_expires_at=now + timedelta(hours=1),
                now=now,
                sender_roles=frozenset({"lead_host"}),
                sender_agent_id="lead_1",
                sender_session_role="lead",
            )
        )
        custody_repo.process_claim(
            team_id=owner,
            task_id=tid,
            claimant_agent_id=owner,
            claimant_runtime_id="rt_owner",
            claimant_agent_type="Worker",
            claimant_roles=frozenset({"worker_host"}),
            claimant_agent_types=frozenset({"Worker"}),
            claimant_session_role="worker",
            custody_window={"renewed_by": "host_record", "seconds": 300},
            now=now + timedelta(seconds=1),
        )

    if non_claimed_transition == "handed_back":
        hb = custody_repo.record_task_handback_copy(
            team_id=owner,
            task_id="small",
            sender_agent_id=owner,
            handback_id="hb_small_1",
            disposition="not_started",
            handback_custody_token=1,
            now=now + timedelta(seconds=2),
        )
        assert hb.record is not None and hb.record.state == "handed_back"
    else:
        stop_res = custody_repo.record_task_stop_copy(
            team_id=owner,
            task_id="small",
            stop_id="stop_small",
            sender_agent_id="lead_1",
            sender_is_lead=True,
            sender_is_team_services=False,
            now=now + timedelta(seconds=2),
        )
        assert stop_res.action == "forwarded_to_holder"
        closed = custody_repo.close_dead_holder_stop_requested(
            team_id=owner,
            task_id="small",
            expected_custody_token=int(stop_res.record.custody_token),
            expected_custody_sequence=int(stop_res.record.custody_sequence),
            now=now + timedelta(seconds=3),
        )
        assert closed is not None and closed[0].state == "cancelled"

    # Remove "small" from DB snapshot so next full rewrite sees "small" entering while still in memory.
    snap = manager.runtime_state_store._repository.load_task_runtime_by_owner(owner)[0]
    snap_doc = json.loads(snap.runtime_state_json)
    snap_doc["tasks"] = [t for t in snap_doc["tasks"] if t["task_id"] != "small"]
    manager.runtime_state_store._repository.commit_incremental_task_adoption(
        source=snap,
        remaining_source=replace(snap, runtime_state_json=json.dumps(snap_doc)),
        replacement=None,
        adopted_task_ids=("small",),
        expect_replacement_existing=False,
    )

    # Full-snapshot write targeting "large" must drop ONLY "small" and persist "large" cleanly!
    manager.runtime_snapshot_coordinator._persist_runtime_state(task_id="large")
    assert manager.get_task_info("small") is None
    assert manager.get_task_info("large") is not None
    persisted_tasks = [
        t["task_id"]
        for t in json.loads(
            manager.runtime_state_store._repository.load_task_runtime_by_owner(owner)[0].runtime_state_json
        )["tasks"]
    ]
    assert persisted_tasks == ["large"]
