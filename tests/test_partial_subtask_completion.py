"""Regression tests for delegated subtask partial-result completion (root-cause fix)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import logging
import os
from pathlib import Path
import sqlite3
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import pytest

from custom_agents.access_request_runtime import _unfinished_confirmed_task_ids
from custom_agents.agent_runtime_state import (
    AgentProtocol1Collaborators,
    AgentRuntimeHousekeepingState,
    AgentStrandsRuntimeState,
    AgentTurnExecutionState,
    AgentWorkerPoolState,
)
from custom_agents.change_review_runtime import _change_review_waits
from custom_agents.context_engine.default import ContextEngineAdapters, DefaultContextEngine
from custom_agents.control_runtime import _pending_graph_subtasks
from custom_agents.conversation_store import ConversationStore
from custom_agents.delegated_work_runtime import (
    delegated_tasks,
    record_publication,
    register_delegated_task_endings,
)
from custom_agents.manager_control_runtime import _runtime_work_roots
import custom_agents.runtime_recovery as runtime_recovery_module
from custom_agents.runtime_recovery import _transition_recovered_tasks
from custom_agents.scheduled_runtime import _active_task_for_scheduled_job
from custom_agents.stuck_tasks import OwnerWork, StuckTasks
import custom_agents.subtask_watchdog_runtime as subtask_watchdog_runtime_module
from custom_agents.subtask_watchdog_runtime import (
    _recover_stalled_subtasks,
    fail_subtask_and_reconcile_parent,
    resume_parent_task_if_ready,
)
from custom_agents.task_human_interaction_blockers import record_human_interaction_blocker
from custom_agents.task_manager import TaskManager
from custom_agents.task_message_runtime import (
    _fail_delegated_subtask_after_pause_resolution,
    _handle_task_response,
)
from custom_agents.task_wait_reasons import SavedWork
from custom_agents.worker_handback_runtime import (
    HANDBACK_STATUS_CLOSED_FINISHED,
    _settled_status,
)
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.runtime_snapshot_v3 import RuntimeSnapshotV3
from custom_messages.contracts.task_v1 import (
    CHANGE_REVIEW_CASE_ID_KEY,
    CHANGE_REVIEW_INTERRUPT_KIND,
    CHANGE_REVIEW_REQUEST_ID_KEY,
    Task,
    TaskAnswer,
    TaskQuery,
)
from custom_messages.contracts.worker_handoff_v1 import WorkerHandoffPacketV1
from custom_messages.enums import (
    MessageMetaType,
    ObjectiveCompletionPolicy,
    ObjectiveStatus,
    PlanStatus,
    ProgressState,
    RecoverablePauseTrigger,
    RequesterType,
    TaskHistoryImportance,
    TaskHistoryType,
)
from runtime_settings.stuck_tasks import StuckTaskSettings
from storage.config import resolve_storage_settings
from storage.delegated_task_repository import DELEGATED_FINISHED, DELEGATED_RUNNING
from storage.task_runtime_state import is_task_finished_for_manager
from ua_kernel.storage_backends import STORAGE_BACKEND_POSTGRES


def _storage_settings(tmp_path: Path, name: str):
    return resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / name)}})


def _build_lead_harness(
    tmp_path: Path,
    *,
    db_name: str,
    parent_id: str = "task_parent_partial",
    subtask_id: str = "task_sub_partial",
    conv_id: str = "conv_partial_1",
    owner: str = "person_alice",
) -> tuple[SimpleNamespace, TaskManager, ConversationStore, list[str], int]:
    settings = _storage_settings(tmp_path, db_name)
    conv_store = ConversationStore(
        db_path=str(tmp_path / db_name),
        artifacts_dir=tmp_path / "conv_artifacts",
        storage_settings=settings,
    )
    conv_store.ensure_thread(
        conversation_id=conv_id,
        team_id="team_alpha",
        owner_agent_id="lead_1",
        owner_agent_name="TeamArchitect",
        requester_name=owner,
        requester_id=owner,
        root_task_id=parent_id,
        subject_preview="Produce the report",
        owner_canonical_user_id=owner,
    )
    turn = conv_store.append_turn(
        conversation_id=conv_id,
        task_id=parent_id,
        followup_to_task_id=None,
        owner_agent_id="lead_1",
        requester_name=owner,
        requester_id=owner,
        correlation_id=f"corr_{parent_id}",
        problem_text="Please produce the report",
        task_status="waiting",
        owner_canonical_user_id=owner,
    )
    turn_idx = int(turn["turn_index"])

    tm = TaskManager(db_path=str(tmp_path / db_name), storage_settings=settings)
    tm.set_owner_identity(
        agent_id="lead_1",
        agent_name="TeamArchitect",
        team_id="team_alpha",
        named_agent_type="TeamArchitect",
    )
    now_iso = datetime.now(timezone.utc).isoformat()
    parent_task = Task(
        task_id=parent_id,
        task_type=MessageMetaType.REQUEST,
        problem_statement="Produce the full report",
    )
    tm.add_task(
        task=parent_task,
        header=MessageHeader(
            from_routing_path="/team/team_alpha/user/person_alice",
            to_routing_path="/team/team_alpha/agent/lead_1",
        ),
        meta=MessageMeta(
            msg_correlation_id="corr_parent",
            conversation_id=conv_id,
            requester_type=RequesterType.USER_REQUESTER,
        ),
        owner_person_id=owner,
    )
    tm.update_main_task_state(parent_id, ProgressState.WAITING, now_iso)

    sub_task = Task(
        task_id=subtask_id,
        parent_task_id=parent_id,
        task_type=MessageMetaType.REQUEST,
        problem_statement="Write sections 1 and 2",
    )
    tm.add_subtask(
        parent_id,
        sub_task,
        MessageHeader(
            from_routing_path="/team/team_alpha/agent/lead_1",
            to_routing_path="/team/team_alpha/agent/worker_1",
            to_agent_id="worker_1",
        ),
        MessageMeta(
            msg_correlation_id="corr_sub",
            conversation_id=conv_id,
            requester_type=RequesterType.AGENT_REQUESTER,
            to_agent_name="ResearchAgent",
            to_named_agent_type="ResearchAgent",
        ),
    )
    tm.update_main_task_state(subtask_id, ProgressState.IN_PROGRESS, now_iso)

    resumed_parents: list[str] = []

    async def _noop_async(*_args: Any, **_kwargs: Any) -> Any:
        return None

    async def _fake_process_llm_interaction(
        *, msg_content: Task, **_kwargs: Any
    ) -> Task:
        resumed_parents.append(msg_content.task_id)
        return msg_content

    fake_coord = SimpleNamespace(
        defer_envelope_if_blocked=lambda **_kw: False,
        defer_subtask_failure_if_blocked=lambda **_kw: False,
        replay_event_id=None,
    )
    lead = SimpleNamespace(
        id="lead_1",
        name="TeamArchitect",
        team_id="team_alpha",
        is_team_lead=True,
        named_agent_type="TeamArchitect",
        logger=logging.getLogger("test_partial_subtask_completion"),
        task_manager=tm,
        stores=SimpleNamespace(conversation_store=conv_store, artifact_repository=None),
        strands_runtime=AgentStrandsRuntimeState(),
        turn_execution=AgentTurnExecutionState(),
        runtime_housekeeping=SimpleNamespace(agent_id_by_name={"ResearchAgent": "worker_1"}),
        get_runtime_coordinator=lambda: fake_coord,
        refresh_self_agent_state=_noop_async,
        process_llm_interaction=_fake_process_llm_interaction,
    )
    lead.resume_parent_task_if_ready = lambda pid: resume_parent_task_if_ready(lead, pid)
    return lead, tm, conv_store, resumed_parents, turn_idx


@pytest.mark.asyncio
async def test_partial_subtask_response_closes_subtask_and_resumes_parent(
    tmp_path: Path,
) -> None:
    """A delegated partial result must close the subtask and wake the parent."""

    parent_id = "task_parent_partial"
    subtask_id = "task_sub_partial"
    lead, tm, _store, resumed_parents, _turn_idx = _build_lead_harness(
        tmp_path,
        db_name="partial_resume.db",
        parent_id=parent_id,
        subtask_id=subtask_id,
    )
    now_iso = datetime.now(timezone.utc).isoformat()
    response_task = Task(
        task_id=subtask_id,
        parent_task_id=parent_id,
        task_type=MessageMetaType.RESPONSE,
        problem_statement="Write sections 1 and 2",
        task_state=[(ProgressState.PARTIAL, now_iso)],
        answer=TaskAnswer(answer="Drafted section 1."),
        errors=["Section 2 could not be completed."],
    )
    resp_header = MessageHeader(
        from_routing_path="/team/team_alpha/agent/worker_1",
        to_routing_path="/team/team_alpha/agent/lead_1",
        from_agent_id="worker_1",
    )
    resp_meta = MessageMeta(
        msg_correlation_id="corr_sub",
        from_agent_name="ResearchAgent",
        from_named_agent_type="ResearchAgent",
    )

    await _handle_task_response(lead, response_task, resp_header, resp_meta)

    subtask_info = tm.get_task_info(subtask_id)
    assert subtask_info is not None
    assert subtask_info.state == ProgressState.PARTIAL
    assert tm.has_pending_subtasks(parent_id) is False
    assert tm.get_pending_subtasks(parent_id) == []
    assert resumed_parents == [parent_id]

    # Root-task PARTIAL remains runnable and non-terminal.
    assert tm.is_terminal_state(ProgressState.PARTIAL) is False
    assert tm.is_runnable_state(ProgressState.PARTIAL) is True

    # Parent history must say finished partially with the missing detail, never completed successfully.
    parent_history = [entry.summary for entry in tm.get_task_history_entries(parent_id)]
    assert any("finished partially" in summary and "Section 2 could not be completed." in summary for summary in parent_history)
    assert not any("completed successfully" in summary.lower() for summary in parent_history)

    summary_md = tm.summarize_task_history_markdown(parent_id)
    assert f"**{subtask_id}** (partial)" in summary_md
    assert "Drafted section 1." in summary_md
    assert "Section 2 could not be completed." in summary_md
    assert "completed successfully" not in summary_md.lower()

    # Wait-reason snapshot must not treat a finished partial subtask as an open delegation.
    snapshot = RuntimeSnapshotV3.model_validate(
        tm.runtime_snapshot_coordinator._export_runtime_state()
    )
    saved = SavedWork.from_snapshot(snapshot, owner_agent_id=lead.id)
    assert parent_id not in saved.parents_with_open_delegations

    # Duplicate partial response is ignored (no second resume or duplicate bubble entry).
    await _handle_task_response(lead, response_task, resp_header, resp_meta)
    assert resumed_parents == [parent_id]
    partial_bubbles = [
        entry.summary
        for entry in tm.get_task_history_entries(parent_id)
        if "finished partially" in entry.summary
    ]
    assert len(partial_bubbles) == 1


@pytest.mark.asyncio
async def test_partial_subtask_closes_delegated_record_tags_and_blocks_watchdog_overwrite(
    tmp_path: Path,
) -> None:
    """Partial subtask closing runs terminal callbacks, records structural tags, and resists watchdog/handback."""

    parent_id = "task_parent_callbacks"
    subtask_id = "task_sub_callbacks"
    conv_id = "conv_partial_callbacks"
    lead, tm, conv_store, _resumed_parents, turn_idx = _build_lead_harness(
        tmp_path,
        db_name="partial_callbacks.db",
        parent_id=parent_id,
        subtask_id=subtask_id,
        conv_id=conv_id,
    )
    register_delegated_task_endings(lead)
    record_publication(
        lead,
        subtask_id=subtask_id,
        parent_task_id=parent_id,
        named_agent_type="ResearchAgent",
        target_agent_name="ResearchAgent",
        publish_sequence=1,
    )
    delegated_tasks(lead).record_claim(
        team_id="team_alpha",
        task_id=subtask_id,
        worker_agent_id="worker_1",
        worker_agent_name="ResearchAgent",
        claimed_at=datetime.now(timezone.utc),
    )

    now_iso = datetime.now(timezone.utc).isoformat()
    response_task = Task(
        task_id=subtask_id,
        parent_task_id=parent_id,
        task_type=MessageMetaType.RESPONSE,
        problem_statement="Write sections 1 and 2",
        task_state=[(ProgressState.PARTIAL, now_iso)],
        answer=TaskAnswer(
            answer="Drafted section 1.",
            tools_used=["web_search"],
        ),
        errors=["Section 2 timed out."],
    )
    await _handle_task_response(
        lead,
        response_task,
        MessageHeader(
            from_routing_path="/team/team_alpha/agent/worker_1",
            to_routing_path="/team/team_alpha/agent/lead_1",
            from_agent_id="worker_1",
        ),
        MessageMeta(
            msg_correlation_id="corr_sub",
            from_agent_name="ResearchAgent",
            from_named_agent_type="ResearchAgent",
        ),
    )

    # Delegated task repository row is marked closed (finished), not left open.
    record = delegated_tasks(lead).get("team_alpha", subtask_id)
    assert record is not None
    assert record.status == DELEGATED_FINISHED

    # Lead-worker structural tags still record worker/tool provenance.
    tags = {row["tag"]: row for row in conv_store.list_turn_tags(conversation_id=conv_id, turn_index=turn_idx)}
    assert "worker:researchagent" in tags
    assert "tool:web" in tags

    # Handback settlement treats a finished partial subtask as already finished.
    assert _settled_status(tm, subtask_id) == HANDBACK_STATUS_CLOSED_FINISHED

    # Subtask watchdog reconciliation must not overwrite a finished partial subtask to FAILED.
    subtask_info = tm.get_task_info(subtask_id)
    assert subtask_info is not None
    await fail_subtask_and_reconcile_parent(
        lead,
        parent_task_id=parent_id,
        subtask_info=subtask_info,
        error_message="Watchdog timeout",
        resume_parent=False,
    )
    after_watchdog = tm.get_task_info(subtask_id)
    assert after_watchdog is not None
    assert after_watchdog.state == ProgressState.PARTIAL


@pytest.mark.parametrize("state", [ProgressState.COMPLETED, ProgressState.PARTIAL])
def test_objective_review_closes_when_delegated_subtask_ends(
    tmp_path: Path, state: ProgressState
) -> None:
    """Completing a lead task satisfies its Objective whether its delegated subtask ended COMPLETED or PARTIAL."""

    db_path = tmp_path / f"obj_{state.value}.db"
    tm = TaskManager(db_path=str(db_path), storage_settings=_storage_settings(tmp_path, db_path.name))
    tm.set_owner_identity(
        agent_id="lead_1",
        agent_name="TeamArchitect",
        team_id="team_alpha",
        named_agent_type="TeamArchitect",
    )
    now_iso = datetime.now(timezone.utc).isoformat()
    root = Task(
        task_id="root_obj_1",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Deliver the summary",
    )
    tm.add_task(
        task=root,
        header=MessageHeader(
            from_routing_path="/team/team_alpha/user/person_alice",
            to_routing_path="/team/team_alpha/agent/lead_1",
        ),
        meta=MessageMeta(
            conversation_id="conv_obj_1",
            requester_type=RequesterType.USER_REQUESTER,
        ),
        owner_person_id="person_alice",
    )
    obj = tm.objective_coordinator.create_objective(
        task_id=root.task_id,
        title="Summary Objective",
        desired_outcome="Summary delivered",
        why="Requested by user",
        completion_policy=ObjectiveCompletionPolicy.MANAGER_DECIDES,
    )
    sub = Task(
        task_id="sub_obj_1",
        parent_task_id=root.task_id,
        task_type=MessageMetaType.REQUEST,
        problem_statement="Draft section 1",
    )
    assert tm.add_subtask(
        root.task_id,
        sub,
        MessageHeader(from_agent_id="lead_1", to_agent_id="worker_1"),
        MessageMeta(conversation_id="conv_obj_1"),
    )
    tm.update_main_task_state(sub.task_id, ProgressState.IN_PROGRESS, now_iso)
    tm.update_main_task_state(sub.task_id, state, now_iso)
    assert tm.has_pending_subtasks(root.task_id) is False
    if obj.current_plan_id:
        tm.plan_coordinator.update_plan_status(
            obj.current_plan_id,
            PlanStatus.COMPLETED,
            summary="done",
            task_id=root.task_id,
        )

    tm.complete_task(root.task_id, now_iso)

    updated = tm.objective_coordinator.get_objective(obj.objective_id)
    assert updated is not None
    assert tm.get_task_info(sub.task_id) is None
    assert updated.status == ObjectiveStatus.SATISFIED
    review_conclusions = [
        (event.details or {}).get("conclusion")
        for event in updated.event_log
        if event.details and "conclusion" in event.details
    ]
    assert review_conclusions[-1] == "manager_decides_task_satisfied_objective"


def test_objective_review_keeps_local_root_task_in_partial_active(tmp_path: Path) -> None:
    """A non-delegated local task in PARTIAL still counts as active work for its Objective."""

    db_path = tmp_path / "obj_local_partial.db"
    tm = TaskManager(db_path=str(db_path), storage_settings=_storage_settings(tmp_path, db_path.name))
    tm.set_owner_identity(
        agent_id="lead_1",
        agent_name="TeamArchitect",
        team_id="team_alpha",
        named_agent_type="TeamArchitect",
    )
    now_iso = datetime.now(timezone.utc).isoformat()
    root_a = Task(task_id="root_a", task_type=MessageMetaType.REQUEST, problem_statement="First root")
    root_b = Task(task_id="root_b", task_type=MessageMetaType.REQUEST, problem_statement="Second root")
    for task in (root_a, root_b):
        tm.add_task(
            task=task,
            header=MessageHeader(
                from_routing_path="/team/team_alpha/user/person_alice",
                to_routing_path="/team/team_alpha/agent/lead_1",
            ),
            meta=MessageMeta(conversation_id="conv_local_obj", requester_type=RequesterType.USER_REQUESTER),
            owner_person_id="person_alice",
        )
    obj = tm.objective_coordinator.create_objective(
        task_id=root_a.task_id,
        title="Two-root Objective",
        desired_outcome="Both roots done",
        why="Verify local PARTIAL stays active",
        completion_policy=ObjectiveCompletionPolicy.MANAGER_DECIDES,
    )
    tm.objective_coordinator.link_incoming_task_to_objective(root_b.task_id, obj.objective_id)
    tm.update_main_task_state(root_b.task_id, ProgressState.PARTIAL, now_iso)
    if obj.current_plan_id:
        tm.plan_coordinator.update_plan_status(
            obj.current_plan_id,
            PlanStatus.COMPLETED,
            summary="done",
            task_id=root_a.task_id,
        )

    tm.complete_task(root_a.task_id, now_iso)

    updated = tm.objective_coordinator.get_objective(obj.objective_id)
    assert updated is not None
    assert updated.status == ObjectiveStatus.ACTIVE


@pytest.mark.asyncio
@pytest.mark.parametrize("state", [ProgressState.COMPLETED, ProgressState.PARTIAL])
async def test_pause_resolution_preserves_finished_completed_or_partial_subtask(
    tmp_path: Path, state: ProgressState
) -> None:
    """Resolving a timeout pause after a subtask already ended COMPLETED or PARTIAL must not overwrite it to FAILED."""

    parent_id = "task_parent_pause"
    subtask_id = "task_sub_pause"
    lead, tm, *_ = _build_lead_harness(
        tmp_path,
        db_name=f"pause_{state.value}.db",
        parent_id=parent_id,
        subtask_id=subtask_id,
    )
    now_iso = datetime.now(timezone.utc).isoformat()
    response_task = Task(
        task_id=subtask_id,
        parent_task_id=parent_id,
        task_type=MessageMetaType.RESPONSE,
        problem_statement="Write sections 1 and 2",
        task_state=[(state, now_iso)],
        answer=TaskAnswer(answer="Drafted section 1."),
        errors=["Section 2 missing"] if state == ProgressState.PARTIAL else None,
    )
    await _handle_task_response(
        lead,
        response_task,
        MessageHeader(
            from_routing_path="/team/team_alpha/agent/worker_1",
            to_routing_path="/team/team_alpha/agent/lead_1",
            from_agent_id="worker_1",
        ),
        MessageMeta(
            msg_correlation_id="corr_sub",
            from_agent_name="ResearchAgent",
            from_named_agent_type="ResearchAgent",
        ),
    )
    pause = SimpleNamespace(
        trigger=RecoverablePauseTrigger.DELEGATED_SUBTASK_TIMEOUT.value,
        affected_subtask_id=subtask_id,
    )
    await _fail_delegated_subtask_after_pause_resolution(
        lead,
        parent_task_id=parent_id,
        pending_pause=pause,
        decision="resume",
        timestamp=now_iso,
    )

    info = tm.get_task_info(subtask_id)
    assert info is not None
    assert info.state == state
    parent_summaries = [entry.summary for entry in tm.get_task_history_entries(parent_id)]
    assert not any("Delegated subtask timed out" in summary for summary in parent_summaries)


@pytest.mark.asyncio
@pytest.mark.parametrize("state", [ProgressState.COMPLETED, ProgressState.PARTIAL])
async def test_stop_graph_skips_finished_subtask_and_preserves_its_state(
    tmp_path: Path, state: ProgressState
) -> None:
    """Stopping a request skips finished COMPLETED/PARTIAL subtasks and does not overwrite them to CANCELLED."""

    parent_id = "task_parent_stop"
    subtask_id = "task_sub_stop"
    lead, tm, *_ = _build_lead_harness(
        tmp_path,
        db_name=f"stop_{state.value}.db",
        parent_id=parent_id,
        subtask_id=subtask_id,
    )
    now_iso = datetime.now(timezone.utc).isoformat()
    tm.update_main_task_state(subtask_id, state, now_iso)

    graph = tm.get_execution_graph_task_infos(parent_id)
    pending = await _pending_graph_subtasks(lead, graph, root_task_id=parent_id)
    assert [item.task.task_id for item in pending] == []

    # Cancelling a finished subtask via TaskManager.cancel_task is a no-op that preserves its state.
    assert tm.cancel_task(subtask_id, "user stopped request", now_iso) is False
    sub_info = tm.get_task_info(subtask_id)
    assert sub_info is not None
    assert sub_info.state == state

    # Root-task helpers still see active parent and exclude finished PARTIAL/COMPLETED subtasks.
    active_for_root = tm.list_tasks_for_root(parent_id, active_only=True)
    assert [item.task.task_id for item in active_for_root] == [parent_id]
    assert subtask_id not in _unfinished_confirmed_task_ids(lead)
    assert is_task_finished_for_manager(tm, subtask_id, state) is True
    assert is_task_finished_for_manager(tm, parent_id, ProgressState.PARTIAL) is False

    # A local root task in PARTIAL can still be cancelled normally.
    tm.update_main_task_state(parent_id, ProgressState.PARTIAL, now_iso)
    assert tm.list_tasks_for_root(parent_id, active_only=True)[0].task.task_id == parent_id
    assert tm.cancel_task(parent_id, "user stopped request", now_iso) is True


@pytest.mark.parametrize("state", [ProgressState.COMPLETED, ProgressState.PARTIAL])
def test_thread_delegation_row_closes_for_completed_or_partial_subtask_only(
    tmp_path: Path, state: ProgressState
) -> None:
    """Thread delegation rows close on COMPLETED and PARTIAL subtasks without closing root rows on PARTIAL."""

    parent_id = "task_parent_thread"
    subtask_id = "task_sub_thread"
    _lead, tm, *_ = _build_lead_harness(
        tmp_path,
        db_name=f"thread_{state.value}.db",
        parent_id=parent_id,
        subtask_id=subtask_id,
    )
    now_iso = datetime.now(timezone.utc).isoformat()
    tm.update_main_task_state(subtask_id, state, now_iso)

    rows = tm.runtime_state_store.list_task_thread_delegations(
        team_id="team_alpha",
        owner_agent_id="lead_1",
        parent_task_id=parent_id,
    )
    assert [row.status for row in rows if row.child_task_id == subtask_id] == ["closed"]

    # Root task entering PARTIAL must NOT close its own thread record (if any) or become terminal.
    tm.update_main_task_state(parent_id, ProgressState.PARTIAL, now_iso)
    assert tm.is_terminal_state(tm.get_task_info(parent_id).state) is False


@pytest.mark.asyncio
async def test_upgrade_recovery_releases_waiting_parent_and_closes_pre_upgrade_partial_subtask(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """In-place upgrade recovery closes pre-upgrade open rows for a saved PARTIAL subtask and queues the parent."""

    parent_id = "task_parent_upgrade"
    subtask_id = "task_sub_upgrade"
    db_name = "upgrade_partial.db"
    db_path = tmp_path / db_name
    lead, tm, *_ = _build_lead_harness(
        tmp_path,
        db_name=db_name,
        parent_id=parent_id,
        subtask_id=subtask_id,
    )
    record_publication(
        lead,
        subtask_id=subtask_id,
        parent_task_id=parent_id,
        named_agent_type="ResearchAgent",
        target_agent_name="ResearchAgent",
        publish_sequence=1,
    )
    delegated_tasks(lead).record_claim(
        team_id="team_alpha",
        task_id=subtask_id,
        worker_agent_id="worker_1",
        worker_agent_name="ResearchAgent",
        claimed_at=datetime.now(timezone.utc),
    )
    now_iso = datetime.now(timezone.utc).isoformat()
    sub_info = tm.get_task_info(subtask_id)
    assert sub_info is not None
    sub_info.task.errors = ["Section 2 missing"]
    # Simulate the exact DB state saved by an earlier release before this fix:
    # parent WAITING, subtask PARTIAL, delegated_tasks row still 'running',
    # agent_task_thread_delegations row still 'open', and no 'finished partially' parent history.
    tm.update_main_task_state(subtask_id, ProgressState.PARTIAL, now_iso)
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute(
            "UPDATE agent_task_thread_delegations SET status = 'open' "
            "WHERE team_id = 'team_alpha' AND owner_agent_id = 'lead_1' AND child_task_id = ?",
            (subtask_id,),
        )
        conn.commit()
    assert delegated_tasks(lead).get("team_alpha", subtask_id).status == DELEGATED_RUNNING
    assert [
        row.status
        for row in tm.runtime_state_store.list_task_thread_delegations(
            team_id="team_alpha", owner_agent_id="lead_1", parent_task_id=parent_id
        )
        if row.child_task_id == subtask_id
    ] == ["open"]

    # Restart into a fresh TaskManager and run startup recovery.
    tm2 = TaskManager(db_path=str(db_path), storage_settings=_storage_settings(tmp_path, db_name))
    tm2.set_owner_identity(
        agent_id="lead_1",
        agent_name="TeamArchitect",
        team_id="team_alpha",
        named_agent_type="TeamArchitect",
    )
    tm2.runtime_snapshot_coordinator.restore_runtime_state()
    assert tm2.get_task_info(parent_id).state == ProgressState.WAITING
    assert tm2.get_task_info(subtask_id).state == ProgressState.PARTIAL

    lead.task_manager = tm2
    lead._delegated_task_repository = None
    lead.protocol1 = AgentProtocol1Collaborators()
    lead.worker_pool_state = AgentWorkerPoolState()
    lead.runtime_housekeeping = AgentRuntimeHousekeepingState()
    lead.is_team_lead = False
    lead.recovery_retry_deadline_seconds = lambda: None
    lead.paused = False
    register_delegated_task_endings(lead)

    with caplog.at_level(logging.INFO, logger=lead.logger.name):
        await _transition_recovered_tasks(lead)

    assert tm2.get_task_info(parent_id).state == ProgressState.ACCEPTED
    assert parent_id in tm2.task_state.task_queue
    assert delegated_tasks(lead).get("team_alpha", subtask_id).status == DELEGATED_FINISHED
    assert [
        row.status
        for row in tm2.runtime_state_store.list_task_thread_delegations(
            team_id="team_alpha", owner_agent_id="lead_1", parent_task_id=parent_id
        )
        if row.child_task_id == subtask_id
    ] == ["closed"]
    partial_entries = [
        entry.summary
        for entry in tm2.get_task_history_entries(parent_id)
        if "finished partially" in entry.summary and "Section 2 missing" in entry.summary
    ]
    assert len(partial_entries) == 1
    assert any("event=upgrade_closed_partial_delegated_subtask" in rec.message for rec in caplog.records)

    # A second recovery pass is idempotent: no duplicate parent history entry or extra upgrade log.
    caplog.clear()
    with caplog.at_level(logging.INFO, logger=lead.logger.name):
        await _transition_recovered_tasks(lead)
    partial_entries_after = [
        entry.summary
        for entry in tm2.get_task_history_entries(parent_id)
        if "finished partially" in entry.summary
    ]
    assert len(partial_entries_after) == 1
    assert not any("event=upgrade_closed_partial_delegated_subtask" in rec.message for rec in caplog.records)


@pytest.mark.asyncio
@pytest.mark.parametrize("state", [ProgressState.COMPLETED, ProgressState.PARTIAL])
async def test_runtime_helpers_exclude_finished_completed_or_partial_subtasks(
    tmp_path: Path, state: ProgressState
) -> None:
    """Scheduled, control, change-review, and context-engine helpers treat COMPLETED/PARTIAL subtasks as finished."""

    parent_id = "task_parent_helpers"
    subtask_id = "task_sub_helpers"
    sibling_id = "task_sub_helpers_active"
    local_root_id = "task_root_partial_active"
    lead, tm, conv_store, *_ = _build_lead_harness(
        tmp_path,
        db_name=f"helpers_{state.value}.db",
        parent_id=parent_id,
        subtask_id=subtask_id,
    )
    now_iso = datetime.now(timezone.utc).isoformat()

    # Give the subtask a scheduled-job match, an owner match, a change-review blocker, and a handoff packet.
    tm.append_history_entry(
        subtask_id,
        "Started for scheduled job",
        entry_type=TaskHistoryType.TASK_EVENT,
        importance=TaskHistoryImportance.NORMAL,
        timestamp=now_iso,
        details={"schedule_id": "sched_sub_1"},
    )
    sub_info = tm.get_task_info(subtask_id)
    assert sub_info is not None
    sub_info.owner_person_id = "person_alice"
    sub_info.task.worker_handoff_packet = WorkerHandoffPacketV1(
        root_task_id=parent_id,
        parent_task_id=parent_id,
        contract_summary="Stale finished subtask contract",
    )
    record_human_interaction_blocker(
        tm,
        subtask_id,
        {
            "kind": CHANGE_REVIEW_INTERRUPT_KIND,
            CHANGE_REVIEW_REQUEST_ID_KEY: "req_cr_sub",
            CHANGE_REVIEW_CASE_ID_KEY: "case_cr_sub",
        },
    )

    # Positive controls while the subtask is still IN_PROGRESS (and parent is already terminal for _runtime_work_roots).
    tm.update_main_task_state(parent_id, ProgressState.COMPLETED, now_iso)
    assert (await _active_task_for_scheduled_job(lead, "sched_sub_1")).task.task_id == subtask_id
    assert [r.task.task_id for r in await _runtime_work_roots(lead, "person_alice")] == [parent_id]
    assert _change_review_waits(lead) == [(subtask_id, "req_cr_sub", "case_cr_sub")]

    # Finish the subtask in COMPLETED or PARTIAL: all three callers must now exclude it.
    tm.update_main_task_state(subtask_id, state, now_iso)
    assert await _active_task_for_scheduled_job(lead, "sched_sub_1") is None
    assert await _runtime_work_roots(lead, "person_alice") == []
    assert _change_review_waits(lead) == []

    # Context engine peer-contract rendering prefers an active sibling over the finished COMPLETED/PARTIAL subtask.
    sibling_task = Task(
        task_id=sibling_id,
        parent_task_id=parent_id,
        task_type=MessageMetaType.REQUEST,
        problem_statement="Active sibling work",
        worker_handoff_packet=WorkerHandoffPacketV1(
            root_task_id=parent_id,
            parent_task_id=parent_id,
            contract_summary="Active sibling peer contract",
        ),
    )
    tm.add_subtask(
        parent_id,
        sibling_task,
        MessageHeader(from_agent_id="lead_1", to_agent_id="worker_2"),
        MessageMeta(conversation_id="conv_partial_1"),
    )
    tm.update_main_task_state(sibling_id, ProgressState.IN_PROGRESS, now_iso)
    engine = DefaultContextEngine(
        agent_id=lead.id,
        logger=lead.logger,
        task_manager=tm,
        conversation_store=conv_store,
        conversation_compactor=None,
        adapters=ContextEngineAdapters(
            build_request_time_context=lambda _m: "",
            build_request_conversation_context=lambda _m, _p=None: "",
            build_team_routing_prompt_context=lambda: "",
            verified_person_of=lambda _m: None,
        ),
    )
    rendered = engine._render_worker_peer_contract_context(parent_id)
    assert "Active sibling peer contract" in rendered
    assert "Stale finished subtask contract" not in rendered

    # Local root task in PARTIAL remains active for scheduled-job overlap and change-review waits.
    local_root = Task(
        task_id=local_root_id,
        task_type=MessageMetaType.REQUEST,
        problem_statement="Local root work",
    )
    tm.add_task(
        task=local_root,
        header=MessageHeader(
            from_routing_path="/team/team_alpha/user/person_alice",
            to_routing_path="/team/team_alpha/agent/lead_1",
        ),
        meta=MessageMeta(conversation_id="conv_local_root", requester_type=RequesterType.USER_REQUESTER),
        owner_person_id="person_alice",
    )
    tm.append_history_entry(
        local_root_id,
        "Started scheduled root",
        entry_type=TaskHistoryType.TASK_EVENT,
        importance=TaskHistoryImportance.NORMAL,
        timestamp=now_iso,
        details={"schedule_id": "sched_root_1"},
    )
    record_human_interaction_blocker(
        tm,
        local_root_id,
        {
            "kind": CHANGE_REVIEW_INTERRUPT_KIND,
            CHANGE_REVIEW_REQUEST_ID_KEY: "req_cr_root",
            CHANGE_REVIEW_CASE_ID_KEY: "case_cr_root",
        },
    )
    tm.update_main_task_state(local_root_id, ProgressState.PARTIAL, now_iso)
    assert (await _active_task_for_scheduled_job(lead, "sched_root_1")).task.task_id == local_root_id
    assert _change_review_waits(lead) == [(local_root_id, "req_cr_root", "case_cr_root")]


@pytest.mark.asyncio
@pytest.mark.parametrize("state", [ProgressState.COMPLETED, ProgressState.PARTIAL])
async def test_watchdog_overdue_query_loop_skips_finished_completed_or_partial_subtask(
    tmp_path: Path,
    state: ProgressState,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The watchdog's overdue TaskQuery loop skips finished COMPLETED/PARTIAL subtasks instead of failing them."""

    parent_id = "task_parent_wd_query"
    subtask_id = "task_sub_wd_query"
    lead, tm, conv_store, *_ = _build_lead_harness(
        tmp_path,
        db_name=f"wd_query_{state.value}.db",
        parent_id=parent_id,
        subtask_id=subtask_id,
    )
    old_ts = (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat()
    now_iso = datetime.now(timezone.utc).isoformat()

    # Attach an overdue pending TaskQuery to the subtask before finishing it.
    query = TaskQuery(
        task_query_id="tq_overdue_1",
        task_id=subtask_id,
        query_type=MessageMetaType.REQUEST,
        message="Need clarification",
    )
    tm.add_task_query(subtask_id, query)
    tm.append_history_entry(
        subtask_id,
        "Asked question",
        entry_type=TaskHistoryType.QUERY_EVENT,
        importance=TaskHistoryImportance.NORMAL,
        related_task_id=query.task_query_id,
        timestamp=old_ts,
        details={"query_type": MessageMetaType.REQUEST.value},
    )
    tm.update_main_task_state(subtask_id, state, now_iso)
    assert tm.get_latest_pending_task_query(subtask_id) is not None

    async def _noop_async(*_args: Any, **_kwargs: Any) -> Any:
        return None

    lead.paused = False
    lead.subtask_timeout_seconds = 60
    lead.protocol1 = AgentProtocol1Collaborators()
    lead.worker_pool_state = AgentWorkerPoolState()
    lead.runtime_housekeeping = AgentRuntimeHousekeepingState()
    lead.stores = SimpleNamespace(
        conversation_store=conv_store,
        conversation_compactor=None,
        conversation_artifact_offloader=None,
        conversation_summary_generator=None,
        artifact_repository=None,
    )
    lead.notify_context_after_turn = _noop_async
    lead.send_task_error_response = _noop_async
    lead.is_team_lead = False

    real_run_fail_task = subtask_watchdog_runtime_module.run_fail_task
    fail_task_calls: list[tuple[str, str]] = []

    async def _record_run_fail_task(
        agent: Any, task_id: str, error_message: str, *args: Any, **kwargs: Any
    ) -> Any:
        fail_task_calls.append((task_id, error_message))
        return await real_run_fail_task(agent, task_id, error_message, *args, **kwargs)

    monkeypatch.setattr(subtask_watchdog_runtime_module, "run_fail_task", _record_run_fail_task)

    with caplog.at_level(logging.WARNING, logger=lead.logger.name):
        await _recover_stalled_subtasks(lead)

    after = tm.get_task_info(subtask_id)
    assert after is not None
    assert after.state == state
    assert fail_task_calls == []
    assert not any(
        "tq_overdue_1" in rec.message and "timed out" in rec.message
        for rec in caplog.records
    )


@pytest.mark.parametrize("state", [ProgressState.COMPLETED, ProgressState.PARTIAL])
def test_stuck_tasks_omits_finished_completed_or_partial_subtask_and_keeps_partial_root(
    tmp_path: Path, state: ProgressState
) -> None:
    """StuckTasks.held_tasks and _owners_gone exclude finished COMPLETED/PARTIAL subtasks and keep PARTIAL roots."""

    parent_id = "task_parent_stuck"
    subtask_id = "task_sub_stuck"
    local_root_id = "task_root_partial_stuck"
    lead, tm, *_ = _build_lead_harness(
        tmp_path,
        db_name=f"stuck_{state.value}.db",
        parent_id=parent_id,
        subtask_id=subtask_id,
    )
    now = datetime.now(timezone.utc)
    now_iso = now.isoformat()
    tm.add_task(
        task=Task(task_id=local_root_id, task_type=MessageMetaType.REQUEST, problem_statement="Local partial root"),
        header=MessageHeader(
            from_routing_path="/team/team_alpha/user/person_alice",
            to_routing_path="/team/team_alpha/agent/lead_1",
        ),
        meta=MessageMeta(conversation_id="conv_stuck_root", requester_type=RequesterType.USER_REQUESTER),
        owner_person_id="person_alice",
    )
    tm.update_main_task_state(subtask_id, state, now_iso)
    tm.update_main_task_state(local_root_id, ProgressState.PARTIAL, now_iso)

    snapshot = RuntimeSnapshotV3.model_validate(tm.runtime_snapshot_coordinator._export_runtime_state())
    owner = OwnerWork(
        owner_agent_id=lead.id,
        owner_named_agent_type="TeamArchitect",
        updated_at=now - timedelta(hours=1),
        snapshot=snapshot,
    )

    held = StuckTasks.held_tasks([owner])
    assert subtask_id not in held
    assert parent_id in held
    assert local_root_id in held

    checker = StuckTasks(lead, StuckTaskSettings())
    checker.owner_gone_since = lambda _owner, _now: now - timedelta(hours=1)
    lead.runtime_housekeeping = AgentRuntimeHousekeepingState()
    reported: list[tuple[str, str]] = []
    checker._owners_gone(
        [owner],
        held,
        now,
        lambda task, reason, _since: reported.append((task.record.task_id, reason)),
    )
    reported_ids = {task_id for task_id, _reason in reported}
    assert subtask_id not in reported_ids
    assert parent_id in reported_ids
    assert local_root_id in reported_ids


@pytest.mark.asyncio
async def test_upgrade_recovery_partial_subtask_failure_continues_to_remaining_subtasks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A per-subtask write failure in the upgrade step logs parent/subtask ids and still closes later subtasks."""

    parent_id = "task_parent_upgrade_err"
    sub1_id = "task_sub_upgrade_1"
    sub2_id = "task_sub_upgrade_2"
    db_name = "upgrade_partial_err.db"
    db_path = tmp_path / db_name
    lead, tm, *_ = _build_lead_harness(
        tmp_path,
        db_name=db_name,
        parent_id=parent_id,
        subtask_id=sub1_id,
    )
    now_iso = datetime.now(timezone.utc).isoformat()
    tm.add_subtask(
        parent_id,
        Task(
            task_id=sub2_id,
            parent_task_id=parent_id,
            task_type=MessageMetaType.REQUEST,
            problem_statement="Write section 3",
        ),
        MessageHeader(
            from_routing_path="/team/team_alpha/agent/lead_1",
            to_routing_path="/team/team_alpha/agent/worker_2",
            to_agent_id="worker_2",
        ),
        MessageMeta(
            msg_correlation_id="corr_sub_2",
            conversation_id="conv_partial_1",
            requester_type=RequesterType.AGENT_REQUESTER,
            to_agent_name="ResearchAgent",
            to_named_agent_type="ResearchAgent",
        ),
    )
    tm.update_main_task_state(sub2_id, ProgressState.IN_PROGRESS, now_iso)

    for seq, sid in enumerate((sub1_id, sub2_id), start=1):
        record_publication(
            lead,
            subtask_id=sid,
            parent_task_id=parent_id,
            named_agent_type="ResearchAgent",
            target_agent_name="ResearchAgent",
            publish_sequence=seq,
        )
        info = tm.get_task_info(sid)
        assert info is not None
        info.task.errors = [f"Missing part for {sid}"]
        tm.update_main_task_state(sid, ProgressState.PARTIAL, now_iso)

    with sqlite3.connect(str(db_path)) as conn:
        conn.execute(
            "UPDATE agent_task_thread_delegations SET status = 'open' "
            "WHERE team_id = 'team_alpha' AND owner_agent_id = 'lead_1' AND child_task_id IN (?, ?)",
            (sub1_id, sub2_id),
        )
        conn.commit()

    tm2 = TaskManager(db_path=str(db_path), storage_settings=_storage_settings(tmp_path, db_name))
    tm2.set_owner_identity(
        agent_id="lead_1",
        agent_name="TeamArchitect",
        team_id="team_alpha",
        named_agent_type="TeamArchitect",
    )
    tm2.runtime_snapshot_coordinator.restore_runtime_state()
    lead.task_manager = tm2
    lead._delegated_task_repository = None
    lead.protocol1 = AgentProtocol1Collaborators()
    lead.worker_pool_state = AgentWorkerPoolState()
    lead.runtime_housekeeping = AgentRuntimeHousekeepingState()
    lead.is_team_lead = False
    lead.recovery_retry_deadline_seconds = lambda: None
    lead.paused = False
    register_delegated_task_endings(lead)

    real_close_thread = runtime_recovery_module._close_open_thread_delegation_for_upgrade

    def _fail_first_subtask(*args: Any, **kwargs: Any) -> bool:
        if kwargs.get("subtask_id") == sub1_id:
            raise sqlite3.OperationalError("database is locked")
        return real_close_thread(*args, **kwargs)

    monkeypatch.setattr(
        runtime_recovery_module,
        "_close_open_thread_delegation_for_upgrade",
        _fail_first_subtask,
    )

    with caplog.at_level(logging.ERROR, logger=lead.logger.name):
        await _transition_recovered_tasks(lead)

    # S2 was still closed completely despite S1 raising on its thread-delegation write.
    assert delegated_tasks(lead).get("team_alpha", sub2_id).status == DELEGATED_FINISHED
    thread_rows = {
        row.child_task_id: row.status
        for row in tm2.runtime_state_store.list_task_thread_delegations(
            team_id="team_alpha", owner_agent_id="lead_1", parent_task_id=parent_id
        )
    }
    assert thread_rows[sub2_id] == "closed"
    parent_summaries = [entry.summary for entry in tm2.get_task_history_entries(parent_id)]
    assert any(sub2_id in summary and "finished partially" in summary for summary in parent_summaries)
    assert any(
        "event=upgrade_close_partial_delegated_subtask_failed" in rec.message
        and f"parent_task_id={parent_id}" in rec.message
        and f"subtask_id={sub1_id}" in rec.message
        for rec in caplog.records
    )


def test_is_task_finished_for_manager_requires_real_manager_attributes() -> None:
    """Missing task_state or is_terminal_state fails loudly instead of silently reporting not finished."""

    with pytest.raises(AttributeError):
        is_task_finished_for_manager(SimpleNamespace(), "t1", ProgressState.COMPLETED)


@pytest.mark.live
@pytest.mark.postgres
@pytest.mark.parametrize("state", [ProgressState.COMPLETED, ProgressState.PARTIAL])
def test_postgres_thread_delegation_row_closes_for_completed_or_partial_subtask(
    state: ProgressState,
) -> None:
    """PostgreSQL runtime-state write path closes agent_task_thread_delegations on COMPLETED and PARTIAL subtasks."""

    from psycopg.conninfo import make_conninfo
    from storage.postgres_connection import connect_postgres

    base_dsn = (
        os.environ.get("LIVE_TEST_POSTGRES_DSN")
        or os.environ.get("TEST_POSTGRES_DSN")
        or ""
    ).strip()
    if not base_dsn:
        pytest.skip("LIVE_TEST_POSTGRES_DSN or TEST_POSTGRES_DSN required")

    schema = f"ua_partial_sub_{uuid4().hex[:12]}"
    with connect_postgres(base_dsn) as conn:
        conn.execute(f"CREATE SCHEMA {schema}")
    scoped_dsn = make_conninfo(base_dsn, options=f"-csearch_path={schema}")
    settings = resolve_storage_settings(
        {"backend": STORAGE_BACKEND_POSTGRES, STORAGE_BACKEND_POSTGRES: {"dsn": scoped_dsn}}
    )
    parent_id = f"pg_parent_{state.value}"
    subtask_id = f"pg_sub_{state.value}"
    try:
        tm = TaskManager(db_path="unused.db", storage_settings=settings)
        tm.set_owner_identity(
            agent_id="lead_pg_1",
            agent_name="TeamArchitect",
            team_id="team_pg_alpha",
            named_agent_type="TeamArchitect",
        )
        now_iso = datetime.now(timezone.utc).isoformat()
        tm.add_task(
            task=Task(task_id=parent_id, task_type=MessageMetaType.REQUEST, problem_statement="Parent work"),
            header=MessageHeader(
                from_routing_path="/team/team_pg_alpha/user/person_alice",
                to_routing_path="/team/team_pg_alpha/agent/lead_pg_1",
            ),
            meta=MessageMeta(conversation_id="conv_pg_1", requester_type=RequesterType.USER_REQUESTER),
            owner_person_id="person_alice",
        )
        tm.update_main_task_state(parent_id, ProgressState.WAITING, now_iso)
        tm.add_subtask(
            parent_id,
            Task(
                task_id=subtask_id,
                parent_task_id=parent_id,
                task_type=MessageMetaType.REQUEST,
                problem_statement="Subtask work",
            ),
            MessageHeader(from_agent_id="lead_pg_1", to_agent_id="worker_pg_1"),
            MessageMeta(conversation_id="conv_pg_1"),
        )
        tm.update_main_task_state(subtask_id, ProgressState.IN_PROGRESS, now_iso)
        tm.update_main_task_state(subtask_id, state, now_iso)

        rows = tm.runtime_state_store.list_task_thread_delegations(
            team_id="team_pg_alpha",
            owner_agent_id="lead_pg_1",
            parent_task_id=parent_id,
        )
        assert [row.status for row in rows if row.child_task_id == subtask_id] == ["closed"]

        # Local root task entering PARTIAL remains non-terminal on PostgreSQL as well.
        tm.update_main_task_state(parent_id, ProgressState.PARTIAL, now_iso)
        assert tm.is_terminal_state(tm.get_task_info(parent_id).state) is False
    finally:
        with connect_postgres(base_dsn) as conn:
            conn.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")
