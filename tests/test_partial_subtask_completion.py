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
from storage.delegated_task_repository import (
    DELEGATED_FINISHED_PARTIALLY,
    DELEGATED_RUNNING,
)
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

    # Delegated task repository row is marked closed as finished_partially, not left open.
    record = delegated_tasks(lead).get("team_alpha", subtask_id)
    assert record is not None
    assert record.status == DELEGATED_FINISHED_PARTIALLY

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
    """Thread delegation and question rows close on COMPLETED and PARTIAL subtasks while root thread rows stay open on PARTIAL."""

    from storage.thread_record_sql import (
        TaskThreadQuestionRow,
        TaskThreadRecordRow,
        ThreadRecordChanges,
    )

    parent_id = "task_parent_thread"
    subtask_id = "task_sub_thread"
    _lead, tm, *_ = _build_lead_harness(
        tmp_path,
        db_name=f"thread_{state.value}.db",
        parent_id=parent_id,
        subtask_id=subtask_id,
    )
    now_iso = datetime.now(timezone.utc).isoformat()
    tm.runtime_snapshot_coordinator._persist_runtime_state(
        task_id=parent_id,
        thread_changes=ThreadRecordChanges(
            upsert_records=(
                TaskThreadRecordRow(
                    team_id="team_alpha",
                    owner_agent_id="lead_1",
                    task_id=parent_id,
                    requester_target="user",
                    requester_id="person_alice",
                    requester_role="user",
                    person_ref="person_alice",
                    delivery_ref="dr_thread_parent",
                    delivery_edge="edge_1",
                    root_task_id=parent_id,
                    parent_task_id=None,
                    origin="person",
                    authority_token_id=None,
                    authority_bound_type=None,
                    authority_bound_id=None,
                    authority_schedule_id=None,
                    topology="hub_and_spoke",
                    intent_version=1,
                    conversation_id="conv_partial_1",
                    status="open",
                    created_at=now_iso,
                    updated_at=now_iso,
                ),
            ),
            upsert_questions=(
                TaskThreadQuestionRow(
                    team_id="team_alpha",
                    owner_agent_id="lead_1",
                    question_id=subtask_id,
                    task_id=parent_id,
                    direction="inbound",
                    peer_target="agent",
                    peer_id="worker_1",
                    status="open",
                    opened_at=now_iso,
                    updated_at=now_iso,
                ),
            ),
        ),
    )
    assert (
        tm.runtime_state_store.get_task_thread_record(
            team_id="team_alpha", owner_agent_id="lead_1", task_id=parent_id
        ).status
        == "open"
    )
    tm.update_main_task_state(subtask_id, state, now_iso)

    rows = tm.runtime_state_store.list_task_thread_delegations(
        team_id="team_alpha",
        owner_agent_id="lead_1",
        parent_task_id=parent_id,
    )
    assert [row.status for row in rows if row.child_task_id == subtask_id] == ["closed"]
    q_rows = tm.runtime_state_store.list_task_thread_questions(
        team_id="team_alpha",
        owner_agent_id="lead_1",
        task_id=parent_id,
    )
    assert [row.status for row in q_rows if row.question_id == subtask_id] == ["closed"]

    # Root task entering PARTIAL must keep its own thread record open and stay non-terminal.
    tm.update_main_task_state(parent_id, ProgressState.PARTIAL, now_iso)
    assert tm.is_terminal_state(tm.get_task_info(parent_id).state) is False
    parent_thread = tm.runtime_state_store.get_task_thread_record(
        team_id="team_alpha", owner_agent_id="lead_1", task_id=parent_id
    )
    assert parent_thread is not None
    assert parent_thread.status == "open"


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
    assert delegated_tasks(lead).get("team_alpha", subtask_id).status == DELEGATED_FINISHED_PARTIALLY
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

    lead.stores.schedule_store = None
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
        delegated_tasks(lead).record_claim(
            team_id="team_alpha",
            task_id=sid,
            worker_agent_id=f"worker_{seq}",
            worker_agent_name="ResearchAgent",
            claimed_at=datetime.now(timezone.utc),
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

    real_close_delegated = runtime_recovery_module._close_open_delegated_row_for_upgrade

    def _fail_first_subtask(*args: Any, **kwargs: Any) -> bool:
        if kwargs.get("subtask_id") == sub1_id:
            raise sqlite3.OperationalError("database is locked")
        return real_close_delegated(*args, **kwargs)

    monkeypatch.setattr(
        runtime_recovery_module,
        "_close_open_delegated_row_for_upgrade",
        _fail_first_subtask,
    )

    with caplog.at_level(logging.ERROR, logger=lead.logger.name):
        await _transition_recovered_tasks(lead)

    # S1's parent history was STILL written despite S1's delegated_tasks failure,
    # S2 closed completely, and the parent is queued immediately (never held back).
    assert delegated_tasks(lead).get("team_alpha", sub1_id).status == DELEGATED_RUNNING
    assert delegated_tasks(lead).get("team_alpha", sub2_id).status == DELEGATED_FINISHED_PARTIALLY
    assert tm2.get_task_info(parent_id).state == ProgressState.ACCEPTED
    assert parent_id in tm2.task_state.task_queue
    thread_rows = {
        row.child_task_id: row.status
        for row in tm2.runtime_state_store.list_task_thread_delegations(
            team_id="team_alpha", owner_agent_id="lead_1", parent_task_id=parent_id
        )
    }
    assert thread_rows[sub1_id] == "closed"
    assert thread_rows[sub2_id] == "closed"
    parent_summaries = [entry.summary for entry in tm2.get_task_history_entries(parent_id)]
    assert any(sub1_id in summary and "finished partially" in summary for summary in parent_summaries)
    assert any(sub2_id in summary and "finished partially" in summary for summary in parent_summaries)
    assert any(
        "event=upgrade_close_partial_delegated_subtask_failed" in rec.message
        and f"parent_task_id={parent_id}" in rec.message
        and f"subtask_id={sub1_id}" in rec.message
        for rec in caplog.records
    )

    # Archiving the parent closes the remaining open delegated_tasks row for S1.
    monkeypatch.setattr(
        runtime_recovery_module,
        "_close_open_delegated_row_for_upgrade",
        real_close_delegated,
    )
    tm2.complete_task(parent_id, now_iso)
    assert delegated_tasks(lead).get("team_alpha", sub1_id).status == DELEGATED_FINISHED_PARTIALLY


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
        from storage.thread_record_sql import (
            TaskThreadQuestionRow,
            TaskThreadRecordRow,
            ThreadRecordChanges,
        )

        tm.runtime_snapshot_coordinator._persist_runtime_state(
            task_id=parent_id,
            thread_changes=ThreadRecordChanges(
                upsert_records=(
                    TaskThreadRecordRow(
                        team_id="team_pg_alpha",
                        owner_agent_id="lead_pg_1",
                        task_id=parent_id,
                        requester_target="user",
                        requester_id="person_alice",
                        requester_role="user",
                        person_ref="person_alice",
                        delivery_ref="dr_pg_parent",
                        delivery_edge="edge_pg",
                        root_task_id=parent_id,
                        parent_task_id=None,
                        origin="person",
                        authority_token_id=None,
                        authority_bound_type=None,
                        authority_bound_id=None,
                        authority_schedule_id=None,
                        topology="hub_and_spoke",
                        intent_version=1,
                        conversation_id="conv_pg_1",
                        status="open",
                        created_at=now_iso,
                        updated_at=now_iso,
                    ),
                ),
                upsert_questions=(
                    TaskThreadQuestionRow(
                        team_id="team_pg_alpha",
                        owner_agent_id="lead_pg_1",
                        question_id=subtask_id,
                        task_id=parent_id,
                        direction="inbound",
                        peer_target="agent",
                        peer_id="worker_pg_1",
                        status="open",
                        opened_at=now_iso,
                        updated_at=now_iso,
                    ),
                ),
            ),
        )
        tm.update_main_task_state(subtask_id, ProgressState.IN_PROGRESS, now_iso)
        tm.update_main_task_state(subtask_id, state, now_iso)

        rows = tm.runtime_state_store.list_task_thread_delegations(
            team_id="team_pg_alpha",
            owner_agent_id="lead_pg_1",
            parent_task_id=parent_id,
        )
        assert [row.status for row in rows if row.child_task_id == subtask_id] == ["closed"]
        q_rows = tm.runtime_state_store.list_task_thread_questions(
            team_id="team_pg_alpha",
            owner_agent_id="lead_pg_1",
            task_id=parent_id,
        )
        assert [row.status for row in q_rows if row.question_id == subtask_id] == ["closed"]

        # Local root task entering PARTIAL keeps its own thread record open and stays non-terminal on PostgreSQL.
        tm.update_main_task_state(parent_id, ProgressState.PARTIAL, now_iso)
        assert tm.is_terminal_state(tm.get_task_info(parent_id).state) is False
        parent_thread = tm.runtime_state_store.get_task_thread_record(
            team_id="team_pg_alpha", owner_agent_id="lead_pg_1", task_id=parent_id
        )
        assert parent_thread is not None
        assert parent_thread.status == "open"
    finally:
        with connect_postgres(base_dsn) as conn:
            conn.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")


@pytest.mark.asyncio
@pytest.mark.parametrize("target_kind", ["person", "agent"])
async def test_forward_partial_subtask_through_real_outbox_preserves_missing_and_records_partial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, target_kind: str
) -> None:
    """Forwarding a partial subtask via the real turn-action outbox preserves missing detail on the wire and records the lead's task, conversation turn, and archive as partial."""

    from custom_agents.protocol1_work import build_task_result_body
    from custom_agents.structured_llm_messages import ModelTaskResponseAction
    from custom_agents.task_terminalization_runtime import run_complete_task
    from custom_agents.turn_action_outbox_runtime import _execute_turn_action_record
    from custom_agents.work_ledger import LABEL_KIND_SUBTASK, WorkLedger
    from custom_agents.work_ledger_effects import build_ledger_effect_changes
    from custom_messages.contracts.routing_v1 import GatewayContext
    from custom_messages.contracts.runtime_snapshot_v3 import TurnActionOutboxRecord
    from storage.work_ledger_sql import (
        WorkLedgerChanges,
        WorkLedgerLabelAllocation,
        WorkLedgerTaskUpsert,
    )

    parent_id = f"task_parent_fwd_{target_kind}"
    subtask_id = f"task_sub_fwd_{target_kind}"
    conv_id = f"conv_fwd_{target_kind}"
    missing_text = "Section 2: billing ledger unavailable."
    db_path = tmp_path / f"fwd_{target_kind}.db"
    settings = _storage_settings(tmp_path, f"fwd_{target_kind}.db")
    conv_store = ConversationStore(
        db_path=str(db_path),
        artifacts_dir=tmp_path / f"conv_art_{target_kind}",
        storage_settings=settings,
    )
    tm = TaskManager(db_path=str(db_path), storage_settings=settings)
    tm.set_owner_identity(
        agent_id="lead_1",
        agent_name="TeamArchitect",
        team_id="team_alpha",
        named_agent_type="TeamArchitect",
    )
    now_iso = datetime.now(timezone.utc).isoformat()
    if target_kind == "person":
        req_header = MessageHeader(
            from_routing_path="/team/team_alpha/user/person_alice",
            to_routing_path="/team/team_alpha/agent/lead_1",
            response_routing_key="edge_person_1",
        )
        req_meta = MessageMeta(
            msg_correlation_id="corr_fwd",
            conversation_id=conv_id,
            requester_type=RequesterType.USER_REQUESTER,
            gateway_context=GatewayContext(
                canonical_user_id="person_alice",
                session_key="sess_fwd",
                delivery_ref="dr_fwd_person_1",
            ),
        )
    else:
        req_header = MessageHeader(
            from_routing_path="/team/team_alpha/agent/other_lead",
            to_routing_path="/team/team_alpha/agent/lead_1",
            from_agent_id="other_lead",
            response_routing_key="other_lead",
        )
        req_meta = MessageMeta(
            msg_correlation_id="corr_fwd",
            conversation_id=conv_id,
            requester_type=RequesterType.AGENT_REQUESTER,
            from_agent_name="OtherLead",
            is_response_requested=True,
        )
    parent_task = Task(
        task_id=parent_id,
        task_type=MessageMetaType.REQUEST,
        problem_statement="Prepare quarterly summary",
    )
    tm.add_task(
        task=parent_task,
        header=req_header,
        meta=req_meta,
        owner_person_id="person_alice",
    )
    if target_kind == "person":
        conv_store.ensure_thread(
            conversation_id=conv_id,
            team_id="team_alpha",
            owner_agent_id="lead_1",
            owner_agent_name="TeamArchitect",
            requester_name="person_alice",
            requester_id="person_alice",
            root_task_id=parent_id,
            subject_preview="Prepare quarterly summary",
            owner_canonical_user_id="person_alice",
        )
        conv_store.append_turn(
            conversation_id=conv_id,
            task_id=parent_id,
            followup_to_task_id=None,
            owner_agent_id="lead_1",
            requester_name="person_alice",
            requester_id="person_alice",
            correlation_id="corr_fwd",
            problem_text="Prepare quarterly summary",
            task_status="waiting",
            owner_canonical_user_id="person_alice",
        )
    tm.update_main_task_state(parent_id, ProgressState.IN_PROGRESS, now_iso)
    tm.add_subtask(
        parent_id,
        Task(
            task_id=subtask_id,
            parent_task_id=parent_id,
            task_type=MessageMetaType.REQUEST,
            problem_statement="Draft sections 1 and 2",
        ),
        MessageHeader(
            from_routing_path="/team/team_alpha/agent/lead_1",
            to_routing_path="/team/team_alpha/agent/worker_1",
            to_agent_id="worker_1",
        ),
        MessageMeta(
            msg_correlation_id="corr_sub_fwd",
            conversation_id=conv_id,
            requester_type=RequesterType.AGENT_REQUESTER,
            to_agent_name="ResearchAgent",
            to_named_agent_type="ResearchAgent",
        ),
    )
    tm.update_main_task_state(subtask_id, ProgressState.PARTIAL, now_iso)

    ledger = WorkLedger(
        repository=tm.runtime_state_store,
        team_id="team_alpha",
        owner_agent_id="lead_1",
    )
    ledger.apply_changes(
        WorkLedgerChanges(
            task_upserts=(
                WorkLedgerTaskUpsert(
                    task_id=parent_id,
                    root_task_id=parent_id,
                    person_ref="person_alice",
                    state="open",
                    intent_text="Prepare quarterly summary",
                    now=now_iso,
                ),
            ),
            label_allocations=(
                WorkLedgerLabelAllocation(
                    task_id=parent_id,
                    label_kind=LABEL_KIND_SUBTASK,
                    record_id=subtask_id,
                    state="open",
                    summary="Draft sections 1 and 2",
                    now=now_iso,
                ),
            ),
        ),
        durable=True,
    )
    ledger.apply_changes(
        build_ledger_effect_changes(
            "task.result",
            {
                "task_id": subtask_id,
                "sequence": 1,
                "outcome": {
                    "state": "partial",
                    "custody_token": 1,
                    "answer": {"form": "text", "text": "Drafted section 1."},
                    "missing": missing_text,
                },
            },
            event_id=f"ev_fwd_{target_kind}",
            task_id=parent_id,
            root_task_id=parent_id,
            person_ref="person_alice",
            now=now_iso,
            message_id=f"msg_fwd_{target_kind}",
        ),
        durable=True,
    )

    sent_bodies: list[dict[str, Any]] = []
    context_statuses: list[str] = []

    class _FakeBridge:
        team_id = "team_alpha"
        custody_coordinator = None

        async def send_task_result(self, *, task: Task, delivery_ref: str, **kwargs: Any) -> Any:
            sent_bodies.append(
                build_task_result_body(
                    task=task,
                    delivery_ref=delivery_ref,
                    conversation_id=kwargs.get("conversation_id"),
                    custody_version=kwargs.get("custody_version", 1),
                    sequence=1,
                )
            )
            return SimpleNamespace(stream_seq=1)

        async def send_delegated_task_result(self, *, task: Task, requester_agent_id: str, **kwargs: Any) -> Any:
            sent_bodies.append(
                build_task_result_body(
                    task=task,
                    delivery_ref=None,
                    require_delivery_ref=False,
                    conversation_id=kwargs.get("conversation_id"),
                    custody_version=kwargs.get("custody_version", 1),
                    sequence=1,
                )
            )
            return SimpleNamespace(stream_seq=1)

    action_id = f"act_fwd_{target_kind}"
    tm.execution_state.turn_action_outbox[action_id] = TurnActionOutboxRecord(
        action_id=action_id,
        batch_id=f"batch_{target_kind}",
        source_task_id=parent_id,
        action_index=0,
        action_type="task_response",
        payload_json={},
        status="pending",
        phase="validate",
        idempotency_key=f"idem_{target_kind}",
        created_at=now_iso,
        updated_at=now_iso,
    )

    async def _identity_defaults(content: Any, _incoming: Any) -> Any:
        return content

    async def _none_async(**_kw: Any) -> Any:
        return None

    async def _notify_ctx(*, task_info: Any, task_status: str) -> None:
        del task_info
        context_statuses.append(task_status)

    lead = SimpleNamespace(
        id="lead_1",
        name="TeamArchitect",
        team_id="team_alpha",
        is_team_lead=True,
        named_agent_type="TeamArchitect",
        instance_config_path=None,
        named_agent_type_queue_map={},
        logger=logging.getLogger(f"test_fwd_{target_kind}"),
        task_manager=tm,
        stores=SimpleNamespace(
            conversation_store=conv_store,
            conversation_compactor=None,
            conversation_artifact_offloader=None,
            conversation_summary_generator=None,
        ),
        protocol1=AgentProtocol1Collaborators(
            work_bridge=_FakeBridge(),
            default_edge="edge_person_1",
        ),
        runtime_housekeeping=AgentRuntimeHousekeepingState(),
        strands_runtime=AgentStrandsRuntimeState(),
        turn_execution=AgentTurnExecutionState(),
        emit_activity_event=lambda **_kw: None,
        _history_task_id_for_content=lambda incoming: getattr(incoming, "task_id", None),
        _apply_runtime_content_defaults=_identity_defaults,
        _validate_task_turn_llm_output=lambda **_kw: None,
        _validate_outbound_request_routing=lambda **_kw: None,
        _suppress_post_activation_plan_bypass=_none_async,
        _raise_if_stop_requested=lambda _tid: None,
        notify_context_after_turn=_notify_ctx,
    )

    complete_attempts = {"count": 0}

    async def _complete_and_schedule(tid: str, ts: str) -> None:
        complete_attempts["count"] += 1
        if complete_attempts["count"] == 1:
            raise RuntimeError("transient completion failure")
        await run_complete_task(lead, tid, ts)

    lead._complete_task_and_schedule_aar_review = _complete_and_schedule

    monkeypatch.setattr("custom_agents.access_runtime.verified_person_id", lambda _a: "person_alice")
    monkeypatch.setattr("custom_agents.protocol1_work.root_already_forwarded_by_decision_ahead", _none_async)

    action = ModelTaskResponseAction(
        forward_subtask="S1", note="Sharing what completed."
    ).to_runtime_action()
    with pytest.raises(RuntimeError, match="transient completion failure"):
        await _execute_turn_action_record(
            lead,
            record_id=action_id,
            action=action,
            incoming_content=parent_task,
            incoming_header=req_header,
            incoming_meta=req_meta,
        )
    # Retry through the outbox post_publish_finalize branch after the first completion failed.
    await _execute_turn_action_record(
        lead,
        record_id=action_id,
        action=action,
        incoming_content=parent_task,
        incoming_header=req_header,
        incoming_meta=req_meta,
    )
    assert complete_attempts["count"] == 2

    # Wire outcome preserves partial state and the actual missing text for both person and agent.
    assert len(sent_bodies) == 1
    outcome = sent_bodies[0]["outcome"]
    assert outcome["state"] == "partial"
    assert outcome["missing"] == missing_text
    assert outcome["answer"]["text"] == "Drafted section 1."
    assert outcome["answer"]["forwarded_from_task_id"] == subtask_id
    assert outcome["answer"]["note"] == "Sharing what completed."

    # Context notification, conversation turn, and archive stay 'completed'; wording states partial.
    assert context_statuses == [ProgressState.COMPLETED.value]
    if target_kind == "person":
        turn = conv_store.get_turn_by_task_id(parent_id)
        assert turn is not None
        assert turn["task_status"] == ProgressState.COMPLETED.value
        assert "Finished partially. Missing:" in str(turn.get("final_answer_text") or "")
        assert missing_text in str(turn.get("final_answer_text") or "")

    archived = tm.get_task_from_db(parent_id)
    assert archived is not None
    assert archived["status"] == ProgressState.COMPLETED.value
    archived_task = archived["main_task"]
    assert archived_task.task_state[-1][0] == ProgressState.COMPLETED
    assert archived_task.errors and archived_task.errors[0] == missing_text
    summaries = [e.summary for e in (archived_task.execution_history or [])]
    assert any(f"Finished partially. Missing: {missing_text}" in s for s in summaries)
    assert not any("Task completed successfully." in s for s in summaries)


@pytest.mark.asyncio
async def test_finalized_partial_turn_stays_in_history_compacts_and_leaves_zero_open_tasks(
    tmp_path: Path,
) -> None:
    """A finalized forwarded-partial turn keeps status 'completed', appears in history, compacts, and leaves open_task_count == 0."""

    from custom_agents.context_engine.native_history import NativeHistoryProjector
    from custom_agents.conversation_compaction.base import ConversationCompactionConfig
    from custom_agents.conversation_compaction.heuristic_compactor import (
        HeuristicSlidingWindowCompactor,
    )
    from custom_agents.conversation_runtime import finalize_conversation_turn
    from custom_messages.contracts.task_v1 import TaskAnswer
    from custom_messages.records.task_results import TaskResultUpdate

    conv_id = "conv_partial_history_compaction"
    db_path = tmp_path / "partial_history_compaction.db"
    settings = _storage_settings(tmp_path, "partial_history_compaction.db")
    conv_store = ConversationStore(
        db_path=str(db_path),
        artifacts_dir=tmp_path / "conv_art_compaction",
        storage_settings=settings,
    )
    tm = TaskManager(db_path=str(db_path), storage_settings=settings)
    tm.set_owner_identity(
        agent_id="lead_1",
        agent_name="TeamArchitect",
        team_id="team_alpha",
        named_agent_type="TeamArchitect",
    )
    now_iso = datetime.now(timezone.utc).isoformat()
    conv_store.ensure_thread(
        conversation_id=conv_id,
        team_id="team_alpha",
        owner_agent_id="lead_1",
        owner_agent_name="TeamArchitect",
        requester_name="person_alice",
        requester_id="person_alice",
        root_task_id="k1",
        subject_preview="Quarterly rollout",
        owner_canonical_user_id="person_alice",
    )
    req_header = MessageHeader(
        from_routing_path="/team/team_alpha/user/person_alice",
        to_routing_path="/team/team_alpha/agent/lead_1",
    )
    req_meta = MessageMeta(
        msg_correlation_id="corr_hist",
        conversation_id=conv_id,
        requester_type=RequesterType.USER_REQUESTER,
    )
    missing_detail = "Section 2: billing ledger unavailable."

    for idx in range(1, 7):
        tid = f"k{idx}"
        task = Task(
            task_id=tid,
            task_type=MessageMetaType.REQUEST,
            problem_statement=f"Request turn {idx} with enough detail to exercise history and compaction.",
        )
        tm.add_task(task=task, header=req_header, meta=req_meta, owner_person_id="person_alice")
        conv_store.append_turn(
            conversation_id=conv_id,
            task_id=tid,
            followup_to_task_id=None,
            owner_agent_id="lead_1",
            requester_name="person_alice",
            requester_id="person_alice",
            correlation_id=f"corr_{idx}",
            problem_text=task.problem_statement,
            task_status="in_progress",
            owner_canonical_user_id="person_alice",
        )
        if idx == 2:
            sub_id = "sub_k2"
            tm.add_subtask(
                tid,
                Task(
                    task_id=sub_id,
                    parent_task_id=tid,
                    task_type=MessageMetaType.REQUEST,
                    problem_statement="Gather sections 1 and 2",
                ),
                MessageHeader(
                    from_routing_path="/team/team_alpha/agent/lead_1",
                    to_routing_path="/team/team_alpha/agent/worker_1",
                    to_agent_id="worker_1",
                ),
                MessageMeta(
                    msg_correlation_id="corr_sub_k2",
                    conversation_id=conv_id,
                    requester_type=RequesterType.AGENT_REQUESTER,
                    to_agent_name="ResearchAgent",
                    to_named_agent_type="ResearchAgent",
                ),
            )
            tm.update_main_task_state(sub_id, ProgressState.PARTIAL, now_iso)
            tm.update_task_result(
                tid,
                TaskResultUpdate(
                    answer=TaskAnswer(answer="ANSWER-2 section 1.", forwarded_from_task_id=sub_id),
                    errors=[missing_detail],
                ),
            )
        else:
            tm.update_task_result(
                tid,
                TaskResultUpdate(answer=TaskAnswer(answer=f"ANSWER-{idx} complete details.")),
            )
        info = tm.get_task_info(tid)
        assert info is not None
        await finalize_conversation_turn(
            conversation_store=conv_store,
            conversation_compactor=None,
            conversation_artifact_offloader=None,
            strands_messages=[],
            task_manager=tm,
            task_info=info,
            task_status=ProgressState.COMPLETED.value,
            logger=logging.getLogger("test_partial_history_compaction"),
            agent_id="lead_1",
            team_id="team_alpha",
            named_agent_type="TeamArchitect",
            agent=SimpleNamespace(is_team_lead=True, team_id="team_alpha", id="lead_1", name="TeamArchitect"),
        )
        tm.complete_task(tid, now_iso)

    # Next turn's history contains ANSWER-2 with its partial wording and no unfinished turns.
    projected = NativeHistoryProjector().project(store=conv_store, conversation_id=conv_id)
    rendered = " ".join(
        block.get("text", "")
        for msg in projected.messages
        for block in (msg.get("content") or [])
        if isinstance(block, dict)
    )
    assert "ANSWER-2 section 1." in rendered
    assert f"Finished partially. Missing: {missing_detail}" in rendered
    assert "In-Progress Earlier Turns" not in rendered

    # Repository snapshot reports zero open tasks and Dream sees all 6 turns including k2.
    snapshot = conv_store._repository.get_thread_reference_snapshot(conv_id)
    assert snapshot is not None
    assert snapshot["open_task_count"] == 0
    dream_candidates = conv_store.list_dream_consolidation_candidates(
        team_id="team_alpha",
        owner_canonical_user_id="person_alice",
        limit=20,
    )
    dream_task_ids = {str(row.get("task_id") or "") for row in dream_candidates}
    assert {"k1", "k2", "k3", "k4", "k5", "k6"}.issubset(dream_task_ids)

    # Compaction runs past turn 2 without blocking on it.
    compactor = HeuristicSlidingWindowCompactor(
        config=ConversationCompactionConfig(
            min_recent_turns=1,
            target_recent_turns=1,
            trigger_turn_count=3,
            min_batch_turns=1,
        )
    )
    result = compactor.compact_if_needed(store=conv_store, conversation_id=conv_id, force=True)
    assert result.compacted is True
    epoch = conv_store.get_latest_context_epoch(conv_id)
    assert epoch is not None
    assert int(epoch.get("through_turn_index") or 0) >= 5


@pytest.mark.asyncio
async def test_partial_subtask_wording_in_overview_wake_progress_note_and_markdown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Overview, wake directive, person progress note, and markdown summary show 'finished partially' and 'Missing:'."""

    import json
    from custom_agents.delegation_wake import _decision_directive, _progress_note_for
    import custom_tools.providers.worker_pools as worker_pools_tools

    parent_id = "task_parent_words"
    s_partial, s_done, s_run = "sub_partial", "sub_done", "sub_run"
    lead, tm, *_ = _build_lead_harness(
        tmp_path, db_name="words.db", parent_id=parent_id, subtask_id=s_partial
    )
    now_iso = datetime.now(timezone.utc).isoformat()
    for sid in (s_done, s_run):
        tm.add_subtask(
            parent_id,
            Task(task_id=sid, parent_task_id=parent_id, task_type=MessageMetaType.REQUEST, problem_statement=f"Do {sid}"),
            MessageHeader(from_agent_id="lead_1", to_agent_id="worker_1"),
            MessageMeta(to_agent_name="ResearchAgent", to_named_agent_type="ResearchAgent"),
        )
        tm.update_main_task_state(sid, ProgressState.IN_PROGRESS, now_iso)
    register_delegated_task_endings(lead)
    for seq, sid in enumerate((s_partial, s_done, s_run), start=1):
        record_publication(
            lead,
            subtask_id=sid,
            parent_task_id=parent_id,
            named_agent_type="ResearchAgent",
            target_agent_name="ResearchAgent",
            publish_sequence=seq,
        )
        delegated_tasks(lead).record_claim(
            team_id="team_alpha",
            task_id=sid,
            worker_agent_id=f"worker_{seq}",
            worker_agent_name="ResearchAgent",
            claimed_at=datetime.now(timezone.utc),
        )

    await _handle_task_response(
        lead,
        Task(
            task_id=s_partial,
            parent_task_id=parent_id,
            task_type=MessageMetaType.RESPONSE,
            problem_statement="Write sections 1 and 2",
            task_state=[(ProgressState.PARTIAL, now_iso)],
            answer=TaskAnswer(answer="Drafted section 1."),
            errors=["Section 2 unavailable."],
        ),
        MessageHeader(from_agent_id="worker_1"),
        MessageMeta(from_agent_name="ResearchAgent"),
    )
    await _handle_task_response(
        lead,
        Task(
            task_id=s_done,
            parent_task_id=parent_id,
            task_type=MessageMetaType.RESPONSE,
            problem_statement="Do sub_done",
            task_state=[(ProgressState.COMPLETED, now_iso)],
            answer=TaskAnswer(answer="All done."),
        ),
        MessageHeader(from_agent_id="worker_2"),
        MessageMeta(from_agent_name="ResearchAgent"),
    )

    lead.worker_pool_state = AgentWorkerPoolState()
    monkeypatch.setattr(worker_pools_tools, "_agent", lambda: lead)
    monkeypatch.setattr(worker_pools_tools, "bound_task_id", lambda: parent_id)
    inspect_fn = getattr(worker_pools_tools.inspect_delegated_work, "_tool_func", worker_pools_tools.inspect_delegated_work)
    inspect_payload = json.loads(await inspect_fn(""))
    assert inspect_payload["counts"] == {
        "queued": 0,
        "running": 1,
        "finished": 1,
        "finished_partially": 1,
        "failed": 0,
        "cancelled": 0,
    }
    by_id = {row["task_id"]: row for row in inspect_payload["tasks"]}
    assert by_id[s_partial]["status"] == "finished partially"
    assert by_id[s_done]["status"] == "finished"
    assert by_id[s_run]["status"] == "running"

    directive = _decision_directive(lead, parent_id, headline="check-back")
    assert "2 of 3 done (1 finished partially), 1 running" in directive

    open_recs = [r for r in delegated_tasks(lead).list_for_parent("team_alpha", parent_id) if r.status == DELEGATED_RUNNING]
    note_pair = await _progress_note_for(
        lead,
        parent_id,
        open_recs,
        settings=SimpleNamespace(min_tasks=1, interval_minutes=1),
        moment=datetime.now(timezone.utc),
    )
    assert note_pair is not None
    assert "2 of 3 done (1 finished partially), 1 running" in note_pair[0]

    md = tm.summarize_task_history_markdown(parent_id)
    assert "  Missing:\n" in md
    assert "<<<BEGIN SUBTASK MISSING>>>" in md
    assert "Section 2 unavailable." in md
    assert "SUBTASK ERROR" not in md


def test_archiving_parent_closes_still_open_delegated_row_for_finished_subtask(
    tmp_path: Path,
) -> None:
    """Archiving a parent closes any still-open delegated_tasks row for its finished partial subtask."""

    parent_id = "task_parent_archive_cleanup"
    subtask_id = "task_sub_archive_cleanup"
    lead, tm, *_ = _build_lead_harness(
        tmp_path, db_name="archive_cleanup.db", parent_id=parent_id, subtask_id=subtask_id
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
    tm.update_main_task_state(subtask_id, ProgressState.PARTIAL, now_iso)
    assert delegated_tasks(lead).get("team_alpha", subtask_id).status == DELEGATED_RUNNING

    register_delegated_task_endings(lead)
    tm.complete_task(parent_id, now_iso)
    assert delegated_tasks(lead).get("team_alpha", subtask_id).status == DELEGATED_FINISHED_PARTIALLY


def test_restore_runtime_state_for_role_takeover_closes_pre_upgrade_partial_thread_delegation(
    tmp_path: Path,
) -> None:
    """Role takeover restore closes pre-upgrade open thread-delegation and question rows under the new owner."""

    from storage.thread_record_sql import TaskThreadQuestionRow, ThreadRecordChanges

    parent_id = "task_parent_takeover"
    subtask_id = "task_sub_takeover"
    db_name = "takeover_partial.db"
    db_path = tmp_path / db_name
    _lead, tm, *_ = _build_lead_harness(
        tmp_path, db_name=db_name, parent_id=parent_id, subtask_id=subtask_id
    )
    now_iso = datetime.now(timezone.utc).isoformat()
    tm.runtime_snapshot_coordinator._persist_runtime_state(
        task_id=parent_id,
        thread_changes=ThreadRecordChanges(
            upsert_questions=(
                TaskThreadQuestionRow(
                    team_id="team_alpha",
                    owner_agent_id="lead_1",
                    question_id=subtask_id,
                    task_id=parent_id,
                    direction="inbound",
                    peer_target="agent",
                    peer_id="worker_1",
                    status="open",
                    opened_at=now_iso,
                    updated_at=now_iso,
                ),
            ),
        ),
    )
    tm.update_main_task_state(subtask_id, ProgressState.PARTIAL, now_iso)
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute(
            "UPDATE agent_task_thread_delegations SET status = 'open' WHERE child_task_id = ?",
            (subtask_id,),
        )
        conn.execute(
            "UPDATE agent_task_thread_questions SET status = 'open' WHERE question_id = ?",
            (subtask_id,),
        )
        conn.commit()

    tm2 = TaskManager(db_path=str(db_path), storage_settings=_storage_settings(tmp_path, db_name))
    tm2.set_owner_identity(
        agent_id="lead_2",
        agent_name="TeamArchitect",
        team_id="team_alpha",
        named_agent_type="TeamArchitect",
    )
    tm2.runtime_snapshot_coordinator.restore_runtime_state_for_role_takeover()

    del_rows = tm2.runtime_state_store.list_task_thread_delegations(
        team_id="team_alpha", owner_agent_id="lead_2", parent_task_id=parent_id
    )
    assert [row.status for row in del_rows if row.child_task_id == subtask_id] == ["closed"]
    q_rows = tm2.runtime_state_store.list_task_thread_questions(
        team_id="team_alpha", owner_agent_id="lead_2", task_id=parent_id
    )
    assert [row.status for row in q_rows if row.question_id == subtask_id] == ["closed"]


@pytest.mark.parametrize("state", [ProgressState.COMPLETED, ProgressState.PARTIAL])
def test_stuck_handbacks_skip_finished_completed_or_partial_subtask(
    tmp_path: Path, state: ProgressState
) -> None:
    """A redispatched handback whose subtask finished (in saved work or closed delegated_tasks) is not flagged unclaimed."""

    from custom_messages.contracts.worker_handback_v1 import (
        HandedBackTaskV1,
        WorkerHandbackRecord,
        WorkerLeaseLossEvidenceV1,
    )
    from storage.worker_handback_repository import (
        HANDBACK_STATUS_REDISPATCHED,
        WorkerHandbackRepository,
    )

    parent_id = f"task_parent_hb_{state.value}"
    subtask_id = f"task_sub_hb_{state.value}"
    unclaimed_id = f"task_sub_unclaimed_{state.value}"
    lead, tm, *_ = _build_lead_harness(
        tmp_path, db_name=f"hb_{state.value}.db", parent_id=parent_id, subtask_id=subtask_id
    )
    now = datetime.now(timezone.utc)
    now_iso = now.isoformat()
    register_delegated_task_endings(lead)
    record_publication(
        lead,
        subtask_id=subtask_id,
        parent_task_id=parent_id,
        named_agent_type="ResearchAgent",
        target_agent_name="ResearchAgent",
        publish_sequence=1,
    )
    tm.update_main_task_state(subtask_id, state, now_iso)
    sub_info = tm.get_task_info(subtask_id)
    assert sub_info is not None

    hb_repo = WorkerHandbackRepository(tm.storage_settings)
    for hb_id, tid in ((f"hb_done_{state.value}", subtask_id), (f"hb_open_{state.value}", unclaimed_id)):
        hb_repo.record(
            WorkerHandbackRecord(
                handback_id=hb_id,
                team_id="team_alpha",
                worker_agent_id="worker_1",
                worker_named_agent_type="ResearchAgent",
                evidence=WorkerLeaseLossEvidenceV1(
                    lease_lost_at_utc=now - timedelta(hours=2), reason="lease lost"
                ),
                handed_back=HandedBackTaskV1(
                    task_id=tid,
                    disposition="interrupted",
                    prior_state="in_progress",
                    task=sub_info.task.model_copy(update={"task_id": tid}),
                    header=sub_info.header,
                    meta=sub_info.meta,
                ),
            )
        )
        hb_repo.set_status(hb_id, "team_alpha", HANDBACK_STATUS_REDISPATCHED)

    snapshot = RuntimeSnapshotV3.model_validate(tm.runtime_snapshot_coordinator._export_runtime_state())
    owners = [
        OwnerWork(
            owner_agent_id="lead_1",
            owner_named_agent_type="TeamArchitect",
            updated_at=now,
            snapshot=snapshot,
        )
    ]
    lead.stores.schedule_store = None
    checker = StuckTasks(lead, StuckTaskSettings())
    held = checker.held_tasks(owners)
    found: dict[tuple[str, str], Any] = {}
    checker._handbacks(now + timedelta(hours=2), owners, held, {"lead_1"}, found)
    assert not any(subject == subtask_id for subject, _ in found)
    assert any(subject == unclaimed_id for subject, _ in found)

    # Even after parent archival removes subtask_id from saved snapshots, closed delegated_tasks still suppresses it.
    found_archived: dict[tuple[str, str], Any] = {}
    checker._handbacks(now + timedelta(hours=2), [], {}, {"lead_1"}, found_archived)
    assert not any(subject == subtask_id for subject, _ in found_archived)
    assert any(subject == unclaimed_id for subject, _ in found_archived)


@pytest.mark.asyncio
@pytest.mark.parametrize("state", [ProgressState.COMPLETED, ProgressState.PARTIAL])
async def test_handback_cas_guards_skip_concurrently_finished_subtask(
    tmp_path: Path, state: ProgressState, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both confirmation-timeout and redispatch handback handlers respect CAS failure when a subtask finishes concurrently."""

    from custom_agents.worker_handback_runtime import (
        _process_handback,
        handle_protocol1_confirmation_timeout_handback,
    )
    from custom_messages.contracts.worker_handback_v1 import (
        HandedBackTaskV1,
        WorkerHandbackRecord,
        WorkerLeaseLossEvidenceV1,
    )
    from storage.worker_handback_repository import WorkerHandbackRepository

    # 1. Confirmation-timeout handback with already_requeued=True racing with concurrent finish.
    parent_id = f"task_p_hb_cas_{state.value}"
    sub_id = f"task_s_hb_cas_{state.value}"
    lead, tm, *_ = _build_lead_harness(
        tmp_path, db_name=f"hb_cas1_{state.value}.db", parent_id=parent_id, subtask_id=sub_id
    )
    now_iso = datetime.now(timezone.utc).isoformat()
    register_delegated_task_endings(lead)
    record_publication(
        lead,
        subtask_id=sub_id,
        parent_task_id=parent_id,
        named_agent_type="ResearchAgent",
        target_agent_name="ResearchAgent",
        publish_sequence=1,
    )
    for i in range(3):
        tm.append_history_entry(
            sub_id,
            f"Prior redispatch {i + 1}",
            details={"event": "protocol1_confirmation_timeout_redispatch"},
        )
    orig_run = tm.operations_runtime.run
    injected = False

    async def _racing_run(fn: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal injected
        res = await orig_run(fn, *args, **kwargs)
        if not injected and fn == tm.get_task_info and args == (sub_id,):
            injected = True
            tm.update_main_task_state(sub_id, state, now_iso)
        return res

    tm.operations_runtime.run = _racing_run  # type: ignore[assignment]
    lead.protocol1 = AgentProtocol1Collaborators()
    lead.worker_pool_state = AgentWorkerPoolState()
    lead.config = {}
    lead.agent_config = None
    lead.schedule_workers = {}
    outcome = await handle_protocol1_confirmation_timeout_handback(
        lead,
        task_id=sub_id,
        prior_holder_agent_id="worker_1",
        reason="confirmation_timeout",
        handback_id="hb_cas_1",
        already_requeued=True,
    )
    assert outcome == "ignored"
    assert tm.get_task_info(sub_id).state == state

    # 2. _redispatch_handback with delegated_already_requeued=True racing with concurrent finish.
    parent2 = f"task_p_hb_redisp_{state.value}"
    sub2 = f"task_s_hb_redisp_{state.value}"
    lead2, tm2, *_ = _build_lead_harness(
        tmp_path, db_name=f"hb_cas2_{state.value}.db", parent_id=parent2, subtask_id=sub2
    )
    lead2.stores = SimpleNamespace(schedule_store=SimpleNamespace(worker_records=None))
    lead2.protocol1 = AgentProtocol1Collaborators()
    lead2.worker_pool_state = AgentWorkerPoolState()
    hb_repo = WorkerHandbackRepository(tm2.storage_settings)
    sub2_info = tm2.get_task_info(sub2)
    assert sub2_info is not None
    handback = WorkerHandbackRecord(
        handback_id=f"hb_redisp_{state.value}",
        team_id="team_alpha",
        worker_agent_id="worker_1",
        worker_named_agent_type="ResearchAgent",
        evidence=WorkerLeaseLossEvidenceV1(
            lease_lost_at_utc=datetime.now(timezone.utc), reason="lease lost"
        ),
        handed_back=HandedBackTaskV1(
            task_id=sub2,
            disposition="interrupted",
            prior_state="in_progress",
            task=sub2_info.task,
            header=sub2_info.header,
            meta=sub2_info.meta,
        ),
    )
    hb_repo.record(handback)
    orig_run2 = tm2.operations_runtime.run
    injected2 = False

    async def _racing_run2(fn: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal injected2
        res = await orig_run2(fn, *args, **kwargs)
        if not injected2 and fn == hb_repo.interruption_count:
            injected2 = True
            tm2.update_main_task_state(sub2, state, now_iso)
        return res

    tm2.operations_runtime.run = _racing_run2  # type: ignore[assignment]
    published: list[str] = []

    async def _fake_publish(*_a: Any, **_k: Any) -> int:
        published.append(sub2)
        return 1

    monkeypatch.setattr("custom_agents.worker_handback_runtime._publish_redispatch", _fake_publish)
    await _process_handback(lead2, hb_repo, handback, delegated_already_requeued=True)
    assert published == []
    assert tm2.get_task_info(sub2).state == state
    assert hb_repo.status(handback.handback_id, "team_alpha") == HANDBACK_STATUS_CLOSED_FINISHED


@pytest.mark.asyncio
@pytest.mark.parametrize("state", [ProgressState.COMPLETED, ProgressState.PARTIAL])
async def test_cancel_delegated_task_respects_cas_failure_on_concurrently_finished_subtask(
    tmp_path: Path, state: ProgressState, monkeypatch: pytest.MonkeyPatch
) -> None:
    """cancel_delegated_task aborts without tombstone, bubbling, or worker stop if CAS sees the subtask already finished."""

    import json
    import custom_tools.providers.worker_pools as wp

    parent_id = f"task_p_cancel_cas_{state.value}"
    sub_id = f"task_s_cancel_cas_{state.value}"
    lead, tm, *_ = _build_lead_harness(
        tmp_path, db_name=f"cancel_cas_{state.value}.db", parent_id=parent_id, subtask_id=sub_id
    )
    now_iso = datetime.now(timezone.utc).isoformat()
    lead.protocol1 = AgentProtocol1Collaborators()
    lead.worker_pool_state = AgentWorkerPoolState()

    orig_run = tm.operations_runtime.run
    injected = False
    bubbles: list[str] = []
    orig_bubble = tm.bubble_subtask_result

    def _track_bubble(pid: str, sid: str) -> Any:
        bubbles.append(sid)
        return orig_bubble(pid, sid)

    tm.bubble_subtask_result = _track_bubble  # type: ignore[method-assign]

    async def _racing_run(fn: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal injected
        res = await orig_run(fn, *args, **kwargs)
        if not injected and fn == tm.get_task_info and args == (sub_id,):
            injected = True
            tm.update_main_task_state(sub_id, state, now_iso)
        return res

    tm.operations_runtime.run = _racing_run  # type: ignore[assignment]
    stops: list[str] = []

    async def _fake_stop(*_a: Any, **_k: Any) -> bool:
        stops.append(sub_id)
        return True

    monkeypatch.setattr(wp, "_agent", lambda: lead)
    monkeypatch.setattr(wp, "bound_task_id", lambda: parent_id)
    monkeypatch.setattr("custom_agents.label_intent.resolve_target_reference", lambda _a, t, **_k: t)
    monkeypatch.setattr("custom_agents.delegated_work_runtime.stop_delegated_task", _fake_stop)

    cancel_fn = getattr(wp.cancel_delegated_task, "_tool_func", wp.cancel_delegated_task)
    payload = json.loads(await cancel_fn(sub_id, "no longer needed"))
    assert payload == {"task_id": sub_id, "status": state.value, "note": "Already ended."}
    assert tm.get_task_info(sub_id).state == state
    assert tm.is_execution_cancelled(sub_id) is False
    assert bubbles == []
    assert stops == []


@pytest.mark.asyncio
async def test_cancel_delegated_task_preserves_state_on_barrier_failure_and_cancels_not_started(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If the cancellation barrier write fails, the subtask stays open so retry stops it; NOT_STARTED cancels cleanly."""

    import json
    import custom_tools.providers.worker_pools as wp

    parent_id = "task_p_cancel_retry"
    sub_id = "task_s_cancel_retry"
    sub_ns_id = "task_s_cancel_not_started"
    lead, tm, *_ = _build_lead_harness(
        tmp_path, db_name="cancel_retry.db", parent_id=parent_id, subtask_id=sub_id
    )
    tm.add_subtask(
        parent_id,
        Task(
            task_id=sub_ns_id,
            parent_task_id=parent_id,
            task_type=MessageMetaType.REQUEST,
            problem_statement="Not started yet",
        ),
        MessageHeader(
            from_routing_path="/team/team_alpha/agent/lead_1",
            to_routing_path="/team/team_alpha/agent/worker_2",
            to_agent_id="worker_2",
        ),
        MessageMeta(
            msg_correlation_id="corr_ns",
            conversation_id="conv_partial_1",
            requester_type=RequesterType.AGENT_REQUESTER,
            to_agent_name="ResearchAgent",
            to_named_agent_type="ResearchAgent",
        ),
    )
    tm.update_main_task_state(sub_ns_id, ProgressState.NOT_STARTED, datetime.now(timezone.utc).isoformat())
    assert tm.get_task_info(sub_ns_id).state == ProgressState.NOT_STARTED
    lead.protocol1 = AgentProtocol1Collaborators()
    lead.worker_pool_state = AgentWorkerPoolState()

    orig_record_cancel = tm.record_execution_graph_cancelled
    fail_once = {"remaining": 1}

    def _flaky_barrier(*args: Any, **kwargs: Any) -> Any:
        if fail_once["remaining"] > 0:
            fail_once["remaining"] -= 1
            raise sqlite3.OperationalError("database is locked")
        return orig_record_cancel(*args, **kwargs)

    tm.record_execution_graph_cancelled = _flaky_barrier  # type: ignore[method-assign]
    stops: list[str] = []

    async def _fake_stop(_agent: Any, *, subtask_info: Any, **_k: Any) -> bool:
        stops.append(subtask_info.task.task_id)
        return True

    monkeypatch.setattr(wp, "_agent", lambda: lead)
    monkeypatch.setattr(wp, "bound_task_id", lambda: parent_id)
    monkeypatch.setattr("custom_agents.label_intent.resolve_target_reference", lambda _a, t, **_k: t)
    monkeypatch.setattr("custom_agents.delegated_work_runtime.stop_delegated_task", _fake_stop)

    cancel_fn = getattr(wp.cancel_delegated_task, "_tool_func", wp.cancel_delegated_task)

    # First attempt fails writing the barrier: subtask stays IN_PROGRESS and no worker stop fires.
    with pytest.raises(sqlite3.OperationalError, match="database is locked"):
        await cancel_fn(sub_id, "stop now")
    assert tm.get_task_info(sub_id).state == ProgressState.IN_PROGRESS
    assert tm.is_execution_cancelled(sub_id) is False
    assert stops == []

    # Second attempt succeeds: barrier written, state CANCELLED, worker stop sent.
    res_retry = json.loads(await cancel_fn(sub_id, "stop now"))
    assert res_retry["status"] == "cancelled"
    assert res_retry.get("note") != "Already ended."
    assert tm.get_task_info(sub_id).state == ProgressState.CANCELLED
    assert tm.is_execution_cancelled(sub_id) is True
    assert stops == [sub_id]

    # NOT_STARTED subtask cancels cleanly rather than falsely returning 'Already ended.'.
    res_ns = json.loads(await cancel_fn(sub_ns_id, "no longer needed"))
    assert res_ns["status"] == "cancelled"
    assert res_ns.get("note") != "Already ended."
    assert tm.get_task_info(sub_ns_id).state == ProgressState.CANCELLED
    assert tm.is_execution_cancelled(sub_ns_id) is True
    assert stops == [sub_id, sub_ns_id]


@pytest.mark.asyncio
@pytest.mark.parametrize("state", [ProgressState.COMPLETED, ProgressState.PARTIAL])
async def test_guard_late_claim_and_worker_losses_skip_finished_subtask(
    tmp_path: Path, state: ProgressState, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Late claims stop the worker, and fail_after_worker_losses skips both already-finished and racing subtasks."""

    import custom_agents.delegated_work_runtime as dwr
    from custom_messages.contracts.delegated_work_v1 import DelegatedTaskClaimedV1

    parent_id = f"task_p_dwr_{state.value}"
    sub_id = f"task_s_dwr_{state.value}"
    sub_race_id = f"task_s_dwr_race_{state.value}"
    lead, tm, *_ = _build_lead_harness(
        tmp_path, db_name=f"dwr_{state.value}.db", parent_id=parent_id, subtask_id=sub_id
    )
    lead.protocol1 = AgentProtocol1Collaborators()
    lead.worker_pool_state = AgentWorkerPoolState()
    now_iso = datetime.now(timezone.utc).isoformat()
    tm.add_subtask(
        parent_id,
        Task(task_id=sub_race_id, parent_task_id=parent_id, task_type=MessageMetaType.REQUEST, problem_statement="Race"),
        MessageHeader(from_agent_id="lead_1", to_agent_id="worker_1"),
        MessageMeta(to_agent_name="ResearchAgent", to_named_agent_type="ResearchAgent"),
    )
    tm.update_main_task_state(sub_race_id, ProgressState.IN_PROGRESS, now_iso)
    register_delegated_task_endings(lead)
    for seq, sid in enumerate((sub_id, sub_race_id), start=1):
        record_publication(
            lead,
            subtask_id=sid,
            parent_task_id=parent_id,
            named_agent_type="ResearchAgent",
            target_agent_name="ResearchAgent",
            publish_sequence=seq,
        )
        delegated_tasks(lead).record_claim(
            team_id="team_alpha",
            task_id=sid,
            worker_agent_id="worker_1",
            worker_agent_name="ResearchAgent",
            claimed_at=datetime.now(timezone.utc),
        )
    tm.update_main_task_state(sub_id, state, now_iso)

    stops: list[str] = []

    async def _fake_stop(_agent: Any, *, task_id: str, **_k: Any) -> bool:
        stops.append(task_id)
        if task_id == sub_race_id:
            # Simulate concurrent finish across the send_worker_stop await boundary.
            tm.update_main_task_state(sub_race_id, state, now_iso)
        return True

    monkeypatch.setattr(dwr, "send_worker_stop", _fake_stop)

    # 1. Late claim on already-finished subtask stops the worker immediately.
    claim = DelegatedTaskClaimedV1(
        claim_id="cl_1",
        team_id="team_alpha",
        task_id=sub_id,
        parent_task_id=parent_id,
        worker_agent_id="worker_2",
        worker_agent_name="ResearchAgent",
        worker_named_agent_type="ResearchAgent",
        claimed_at_utc=datetime.now(timezone.utc),
        recovered=False,
    )
    await dwr.handle_delegated_task_claimed(
        lead, claim=claim, msg_header=MessageHeader(from_agent_id="worker_2"), msg_meta=None
    )
    assert stops == [sub_id]
    assert tm.get_task_info(sub_id).state == state

    # 2. fail_after_worker_losses pre-check skips already-finished subtask without calling send_worker_stop.
    stops.clear()
    rec_done = delegated_tasks(lead).get("team_alpha", sub_id)
    assert rec_done is not None
    await dwr.fail_after_worker_losses(lead, subtask_id=sub_id, record=rec_done)
    assert stops == []
    assert tm.get_task_info(sub_id).state == state

    # 3. fail_after_worker_losses preserves concurrently finished subtask.
    rec_race = delegated_tasks(lead).get("team_alpha", sub_race_id)
    assert rec_race is not None
    await dwr.fail_after_worker_losses(lead, subtask_id=sub_race_id, record=rec_race)
    assert stops == [sub_race_id]
    assert tm.get_task_info(sub_race_id).state == state

    # 4. end_unpublished_delegation uses _OPEN_SUBTASK_STATES CAS and skips finished subtasks.
    sub_unpub = f"task_s_dwr_unpub_{state.value}"
    tm.add_subtask(
        parent_id,
        Task(task_id=sub_unpub, parent_task_id=parent_id, task_type=MessageMetaType.REQUEST, problem_statement="Unpub"),
        MessageHeader(from_agent_id="lead_1", to_routing_path="team_alpha_ResearchAgent"),
        MessageMeta(to_named_agent_type="ResearchAgent"),
    )
    record_publication(
        lead,
        subtask_id=sub_unpub,
        parent_task_id=parent_id,
        named_agent_type="ResearchAgent",
        target_agent_name=None,
        publish_sequence=9,
    )
    tm.update_main_task_state(sub_unpub, state, now_iso)
    unpub_outcome = dwr.end_unpublished_delegation(
        lead, subtask_id=sub_unpub, parent_task_id=parent_id, error="publish gave up"
    )
    assert unpub_outcome.claimed_by is None
    assert unpub_outcome.ended is False
    assert tm.get_task_info(sub_unpub).state == state


@pytest.mark.asyncio
@pytest.mark.parametrize("state", [ProgressState.COMPLETED, ProgressState.PARTIAL])
async def test_guard_handback_requeue_timeout_and_fail_skip_finished_subtask(
    tmp_path: Path, state: ProgressState
) -> None:
    """_requeue_lead_subtask, confirmation-timeout pre-check, and _fail_subtask skip finished subtasks."""

    from custom_agents.worker_handback_runtime import (
        _requeue_lead_subtask,
        handle_protocol1_confirmation_timeout_handback,
    )

    parent_id = f"task_p_hbg_{state.value}"
    sub_done = f"task_s_hbg_done_{state.value}"
    sub_fail_race = f"task_s_hbg_race_{state.value}"
    lead, tm, *_ = _build_lead_harness(
        tmp_path, db_name=f"hbg_{state.value}.db", parent_id=parent_id, subtask_id=sub_done
    )
    now_iso = datetime.now(timezone.utc).isoformat()
    tm.add_subtask(
        parent_id,
        Task(task_id=sub_fail_race, parent_task_id=parent_id, task_type=MessageMetaType.REQUEST, problem_statement="Race"),
        MessageHeader(from_agent_id="lead_1", to_agent_id="worker_1"),
        MessageMeta(to_agent_name="ResearchAgent", to_named_agent_type="ResearchAgent"),
    )
    tm.update_main_task_state(sub_fail_race, ProgressState.IN_PROGRESS, now_iso)
    register_delegated_task_endings(lead)
    for seq, sid in enumerate((sub_done, sub_fail_race), start=1):
        record_publication(
            lead,
            subtask_id=sid,
            parent_task_id=parent_id,
            named_agent_type="ResearchAgent",
            target_agent_name="ResearchAgent",
            publish_sequence=seq,
        )
        delegated_tasks(lead).record_claim(
            team_id="team_alpha",
            task_id=sid,
            worker_agent_id="worker_1",
            worker_agent_name="ResearchAgent",
            claimed_at=datetime.now(timezone.utc),
        )
    tm.update_main_task_state(sub_done, state, now_iso)

    # 1. _requeue_lead_subtask returns False for a finished subtask even if its delegated_tasks row is still open.
    sub_requeue = f"task_s_hbg_req_{state.value}"
    tm.add_subtask(
        parent_id,
        Task(task_id=sub_requeue, parent_task_id=parent_id, task_type=MessageMetaType.REQUEST, problem_statement="Req"),
        MessageHeader(from_agent_id="lead_1", to_agent_id="worker_1"),
        MessageMeta(to_agent_name="ResearchAgent", to_named_agent_type="ResearchAgent"),
    )
    tm.update_main_task_state(sub_requeue, state, now_iso)
    record_publication(
        lead,
        subtask_id=sub_requeue,
        parent_task_id=parent_id,
        named_agent_type="ResearchAgent",
        target_agent_name="ResearchAgent",
        publish_sequence=5,
    )
    delegated_tasks(lead).record_claim(
        team_id="team_alpha",
        task_id=sub_requeue,
        worker_agent_id="worker_1",
        worker_agent_name="ResearchAgent",
        claimed_at=datetime.now(timezone.utc),
    )
    assert _requeue_lead_subtask(lead, "worker_1", sub_requeue) is False
    assert tm.get_task_info(sub_requeue).state == state

    # 2. Confirmation-timeout pre-check returns 'ignored' before attempting try_transition_task_state.
    lead.protocol1 = AgentProtocol1Collaborators()
    lead.worker_pool_state = AgentWorkerPoolState()
    lead.config = {}
    lead.agent_config = None
    lead.schedule_workers = {}
    cas_calls: list[str] = []
    orig_cas = tm.runtime_operations_coordinator.try_transition_task_state

    def _spy_cas(tid: str, *a: Any, **k: Any) -> bool:
        cas_calls.append(tid)
        return orig_cas(tid, *a, **k)

    tm.runtime_operations_coordinator.try_transition_task_state = _spy_cas  # type: ignore[method-assign]
    assert (
        await handle_protocol1_confirmation_timeout_handback(
            lead,
            task_id=sub_done,
            prior_holder_agent_id="worker_1",
            reason="confirmation_timeout",
            handback_id="hb_pre",
            already_requeued=True,
        )
        == "ignored"
    )
    assert cas_calls == []

    # 3. _fail_subtask inside confirmation-timeout skips if subtask finishes after requeue CAS and before _fail_subtask.
    for i in range(3):
        tm.append_history_entry(
            sub_fail_race,
            f"Prior redispatch {i + 1}",
            details={"event": "protocol1_confirmation_timeout_redispatch"},
        )
    orig_run = tm.operations_runtime.run
    flipped = False

    async def _flip_before_fail(fn: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal flipped
        if not flipped and getattr(fn, "__name__", "") == "_fail_subtask":
            flipped = True
            tm.update_main_task_state(sub_fail_race, state, now_iso)
        return await orig_run(fn, *args, **kwargs)

    tm.operations_runtime.run = _flip_before_fail  # type: ignore[assignment]
    await handle_protocol1_confirmation_timeout_handback(
        lead,
        task_id=sub_fail_race,
        prior_holder_agent_id="worker_1",
        reason="confirmation_timeout",
        handback_id="hb_fail_race",
        already_requeued=True,
    )
    assert tm.get_task_info(sub_fail_race).state == state


@pytest.mark.asyncio
@pytest.mark.parametrize("state", [ProgressState.COMPLETED, ProgressState.PARTIAL])
async def test_guard_cancel_delegated_task_early_return_for_finished_subtask(
    tmp_path: Path, state: ProgressState, monkeypatch: pytest.MonkeyPatch
) -> None:
    """cancel_delegated_task early guard returns Already ended before invoking CAS."""

    import json
    import custom_tools.providers.worker_pools as wp

    parent_id = f"task_p_cearly_{state.value}"
    sub_id = f"task_s_cearly_{state.value}"
    lead, tm, *_ = _build_lead_harness(
        tmp_path, db_name=f"cearly_{state.value}.db", parent_id=parent_id, subtask_id=sub_id
    )
    tm.update_main_task_state(sub_id, state, datetime.now(timezone.utc).isoformat())
    cas_calls: list[str] = []
    tm.runtime_operations_coordinator.try_transition_task_state = (  # type: ignore[method-assign]
        lambda tid, *_a, **_k: (cas_calls.append(tid), False)[1]
    )
    monkeypatch.setattr(wp, "_agent", lambda: lead)
    monkeypatch.setattr(wp, "bound_task_id", lambda: parent_id)
    monkeypatch.setattr("custom_agents.label_intent.resolve_target_reference", lambda _a, t, **_k: t)
    cancel_fn = getattr(wp.cancel_delegated_task, "_tool_func", wp.cancel_delegated_task)
    payload = json.loads(await cancel_fn(sub_id, "no longer needed"))
    assert payload == {"task_id": sub_id, "status": state.value, "note": "Already ended."}
    assert cas_calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("state", [ProgressState.COMPLETED, ProgressState.PARTIAL])
async def test_guard_inbound_cancelled_result_is_standalone_noop_for_finished_subtask(
    tmp_path: Path, state: ProgressState, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A late cancelled task.result for an already-finished subtask records standalone replay without re-admission."""

    import custom_agents.protocol1_work_bridge.inbound as inbound_mod

    parent_id = f"task_p_inb_{state.value}"
    sub_id = f"task_s_inb_{state.value}"
    lead, tm, *_ = _build_lead_harness(
        tmp_path, db_name=f"inb_{state.value}.db", parent_id=parent_id, subtask_id=sub_id
    )
    tm.update_main_task_state(sub_id, state, datetime.now(timezone.utc).isoformat())

    standalone_calls: list[Any] = []
    ctx = SimpleNamespace(
        agent=lead,
        team_id="team_alpha",
        agent_id="lead_1",
        is_lead=True,
        logger=lead.logger,
        team_custody_repo=None,
        delegated_repo=None,
        replay_ledger=SimpleNamespace(
            record_standalone=lambda adm: (standalone_calls.append(adm), "admitted")[1]
        ),
        clock=lambda: datetime.now(timezone.utc),
        bridge=None,
    )
    admitter = inbound_mod.AgentBridgeInboundWorkHandler.__new__(inbound_mod.AgentBridgeInboundWorkHandler)
    admitter._ctx = ctx
    monkeypatch.setattr(
        inbound_mod, "verify_requester_task_result_holder", lambda *_a, **_k: "worker_1"
    )
    decoded = SimpleNamespace(
        task_id=sub_id,
        outcome_state="cancelled",
        sender_agent_id="worker_1",
        custody_token=1,
        envelope=None,  # Accessing envelope would raise if the guard did not return early.
    )
    verified = SimpleNamespace(certificate=None, frame=SimpleNamespace(issuer=SimpleNamespace(agent="worker_1")))
    status = await admitter.admit_delegated_result(decoded, verified, "adm_1")
    assert status == "admitted"
    assert standalone_calls == ["adm_1"]


@pytest.mark.parametrize("state", [ProgressState.COMPLETED, ProgressState.PARTIAL])
def test_guard_open_blocking_escalation_subtask_skips_finished_subtask(
    tmp_path: Path, state: ProgressState
) -> None:
    """open_blocking_escalation_subtask returns None for finished escalation subtasks and returns open ones."""

    from custom_agents.protocol1_work_bridge.setup_escalation import (
        AgentBridgeSetupAndEscalationHandler,
    )
    from custom_messages.contracts.routing_v1 import ManagerEscalationContext

    parent_id = f"task_p_esc_{state.value}"
    q_sub_id = f"task_q_esc_{state.value}"
    lead, tm, *_ = _build_lead_harness(
        tmp_path, db_name=f"esc_{state.value}.db", parent_id=parent_id, subtask_id=q_sub_id
    )
    sub_info = tm.get_task_info(q_sub_id)
    assert sub_info is not None
    sub_info.meta = sub_info.meta.model_copy(
        update={
            "manager_escalation": ManagerEscalationContext(
                escalation_id=q_sub_id,
                escalation_type="needs_user_input",
                source_task_id=q_sub_id,
                root_task_id=parent_id,
                reply_question_id=q_sub_id,
                reply_worker_agent_id="worker_1",
                reply_worker_task_id=q_sub_id,
            )
        }
    )
    handler = AgentBridgeSetupAndEscalationHandler(
        SimpleNamespace(agent=lead), custody_coordinator=None, on_admitted=lambda: None
    )
    assert handler.open_blocking_escalation_subtask(parent_id, q_sub_id) is sub_info
    tm.update_main_task_state(q_sub_id, state, datetime.now(timezone.utc).isoformat())
    assert handler.open_blocking_escalation_subtask(parent_id, q_sub_id) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("state", [ProgressState.COMPLETED, ProgressState.PARTIAL])
async def test_guard_team_directory_failure_step_resumes_waiting_parent_for_finished_subtask(
    tmp_path: Path, state: ProgressState
) -> None:
    """_failure_step_failed recognizes an already-finished subtask and retries waking its WAITING parent."""

    from custom_agents.team_directory import _failure_step_failed

    parent_id = f"task_p_td_{state.value}"
    sub_id = f"task_s_td_{state.value}"
    lead, tm, *_ = _build_lead_harness(
        tmp_path, db_name=f"td_{state.value}.db", parent_id=parent_id, subtask_id=sub_id
    )
    tm.update_main_task_state(sub_id, state, datetime.now(timezone.utc).isoformat())
    woken: list[str] = []

    async def _resume(pid: str) -> None:
        woken.append(pid)

    lead.resume_parent_task_if_ready = _resume
    await _failure_step_failed(lead, sub_id, parent_id, "worker_1", RuntimeError("transient fail"))
    assert woken == [parent_id]


@pytest.mark.parametrize("state", [ProgressState.COMPLETED, ProgressState.PARTIAL])
def test_guard_access_waits_skips_finished_subtask_and_keeps_partial_root(
    tmp_path: Path, state: ProgressState
) -> None:
    """_access_waits excludes finished delegated subtasks while keeping a local PARTIAL root task."""

    from custom_agents.access_request_runtime import _access_waits
    from custom_messages.contracts.task_v1 import ACCESS_REQUEST_IDS_KEY
    from runtime_settings.task_blocker_rules import ACCESS_REQUEST_BLOCKER

    parent_id = f"task_p_acc_{state.value}"
    sub_id = f"task_s_acc_{state.value}"
    lead, tm, *_ = _build_lead_harness(
        tmp_path, db_name=f"acc_{state.value}.db", parent_id=parent_id, subtask_id=sub_id
    )
    now_iso = datetime.now(timezone.utc).isoformat()
    record_human_interaction_blocker(
        tm, parent_id, {"kind": ACCESS_REQUEST_BLOCKER, ACCESS_REQUEST_IDS_KEY: ["req_parent"]}
    )
    record_human_interaction_blocker(
        tm, sub_id, {"kind": ACCESS_REQUEST_BLOCKER, ACCESS_REQUEST_IDS_KEY: ["req_sub"]}
    )
    tm.update_main_task_state(parent_id, ProgressState.PARTIAL, now_iso)
    tm.update_main_task_state(sub_id, state, now_iso)

    waits = dict(_access_waits(lead))
    assert sub_id not in waits
    assert waits[parent_id] == ["req_parent"]


@pytest.mark.asyncio
@pytest.mark.parametrize("state", [ProgressState.COMPLETED, ProgressState.PARTIAL])
async def test_guard_ended_parent_response_skips_stop_for_finished_subtask(
    tmp_path: Path, state: ProgressState, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A late finished response whose parent already ended does not call stop_report_for_ended_parent."""

    parent_id = f"task_p_ended_{state.value}"
    sub_id = f"task_s_ended_{state.value}"
    lead, tm, *_ = _build_lead_harness(
        tmp_path, db_name=f"ended_{state.value}.db", parent_id=parent_id, subtask_id=sub_id
    )
    now_iso = datetime.now(timezone.utc).isoformat()
    tm.complete_task(parent_id, now_iso)

    stops: list[str] = []

    async def _fake_stop(*_a: Any, child_task_id: str, **_k: Any) -> bool:
        stops.append(child_task_id)
        return True

    monkeypatch.setattr("custom_agents.orphaned_subtasks.stop_report_for_ended_parent", _fake_stop)
    await _handle_task_response(
        lead,
        Task(
            task_id=sub_id,
            parent_task_id=parent_id,
            task_type=MessageMetaType.RESPONSE,
            problem_statement="x",
            task_state=[(state, now_iso)],
            answer=TaskAnswer(answer="done"),
        ),
        MessageHeader(from_agent_id="worker_1"),
        MessageMeta(from_agent_name="ResearchAgent"),
    )
    assert stops == []


@pytest.mark.asyncio
@pytest.mark.parametrize("state", [ProgressState.COMPLETED, ProgressState.PARTIAL])
async def test_guard_watchdog_fail_cas_blocks_stale_subtask_info_overwrite(
    tmp_path: Path, state: ProgressState
) -> None:
    """Stale IN_PROGRESS subtask_info passed to fail_subtask_and_reconcile_parent cannot overwrite a finished subtask."""

    parent_id = f"task_p_wdcas_{state.value}"
    sub_id = f"task_s_wdcas_{state.value}"
    lead, tm, *_ = _build_lead_harness(
        tmp_path, db_name=f"wdcas_{state.value}.db", parent_id=parent_id, subtask_id=sub_id
    )
    stale_snapshot = tm.get_task_info(sub_id)
    assert stale_snapshot is not None
    stale_copy = SimpleNamespace(task=stale_snapshot.task, state=ProgressState.IN_PROGRESS)
    tm.update_main_task_state(sub_id, state, datetime.now(timezone.utc).isoformat())

    await fail_subtask_and_reconcile_parent(
        lead,
        parent_task_id=parent_id,
        subtask_info=stale_copy,
        error_message="Stale watchdog timeout",
        resume_parent=False,
    )
    assert tm.get_task_info(sub_id).state == state


@pytest.mark.asyncio
async def test_multi_subtask_and_linked_plan_step_wake_on_partial_subtasks(
    tmp_path: Path,
) -> None:
    """A linked plan step delegating two subtasks wakes once when both end (partial + completed) and ignores late updates."""

    from custom_messages.contracts.runtime_snapshot_v3 import PlanStepTaskLink
    from custom_messages.enums import ExecutionPlanItemStatus
    from custom_messages.records.plans import PlanRecord, PlanStepRecord

    root_id = "task_plan_root_multi"
    step_id = "task_plan_step_multi"
    sub1_id, sub2_id = "task_plan_sub1", "task_plan_sub2"
    lead, tm, _cs, resumed, _ = _build_lead_harness(
        tmp_path, db_name="plan_multi.db", parent_id=root_id, subtask_id="unused_sub"
    )
    now_iso = datetime.now(timezone.utc).isoformat()
    plan = PlanRecord(
        plan_id="plan_multi_1",
        root_task_id=root_id,
        goal_summary="Produce report",
        plan_steps=[
            PlanStepRecord(
                step_id="step_1",
                order_index=1,
                title="Gather sections",
                objective="Gather both sections",
                status=ExecutionPlanItemStatus.IN_PROGRESS,
                current_step_task_id=step_id,
                step_task_ids=[step_id],
                created_at=now_iso,
                updated_at=now_iso,
            )
        ],
        active_execution_task_id=root_id,
        created_at=now_iso,
        updated_at=now_iso,
    )
    tm.plan_coordinator._save_plan(plan)
    tm.plan_state.task_to_plan_id[root_id] = "plan_multi_1"
    tm.add_task(
        Task(task_id=step_id, task_type=MessageMetaType.REQUEST, problem_statement="Step 1"),
        MessageHeader(from_agent_id="lead_1", to_agent_id="lead_1"),
        MessageMeta(conversation_id="conv_partial_1", requester_type=RequesterType.AGENT_REQUESTER),
        owner_person_id="person_alice",
    )
    tm.plan_state.plan_step_task_links[step_id] = PlanStepTaskLink(
        step_task_id=step_id, plan_id="plan_multi_1", step_id="step_1", root_task_id=root_id, created_at=now_iso
    )
    tm.update_main_task_state(step_id, ProgressState.WAITING, now_iso)
    for idx, sid in enumerate((sub1_id, sub2_id), start=1):
        tm.add_subtask(
            step_id,
            Task(task_id=sid, parent_task_id=step_id, task_type=MessageMetaType.REQUEST, problem_statement=f"Part {idx}"),
            MessageHeader(from_agent_id="lead_1", to_agent_id="worker_1"),
            MessageMeta(to_agent_name="ResearchAgent", to_named_agent_type="ResearchAgent"),
        )
        tm.update_main_task_state(sid, ProgressState.IN_PROGRESS, now_iso)

    await _handle_task_response(
        lead,
        Task(
            task_id=sub1_id,
            parent_task_id=step_id,
            task_type=MessageMetaType.RESPONSE,
            problem_statement="Part 1",
            task_state=[(ProgressState.PARTIAL, now_iso)],
            answer=TaskAnswer(answer="Part 1 partial"),
            errors=["Table B unavailable"],
        ),
        MessageHeader(from_agent_id="worker_1"),
        MessageMeta(from_agent_name="ResearchAgent"),
    )
    assert [s.task.task_id for s in tm.get_pending_subtasks(step_id)] == [sub2_id]
    assert resumed == []

    # Late COMPLETED response for already-partial sub1 is ignored.
    await _handle_task_response(
        lead,
        Task(
            task_id=sub1_id,
            parent_task_id=step_id,
            task_type=MessageMetaType.RESPONSE,
            problem_statement="Part 1",
            task_state=[(ProgressState.COMPLETED, now_iso)],
            answer=TaskAnswer(answer="Late override"),
        ),
        MessageHeader(from_agent_id="worker_1"),
        MessageMeta(from_agent_name="ResearchAgent"),
    )
    assert tm.get_task_info(sub1_id).state == ProgressState.PARTIAL

    await _handle_task_response(
        lead,
        Task(
            task_id=sub2_id,
            parent_task_id=step_id,
            task_type=MessageMetaType.RESPONSE,
            problem_statement="Part 2",
            task_state=[(ProgressState.COMPLETED, now_iso)],
            answer=TaskAnswer(answer="Part 2 done"),
        ),
        MessageHeader(from_agent_id="worker_1"),
        MessageMeta(from_agent_name="ResearchAgent"),
    )
    assert tm.get_pending_subtasks(step_id) == []
    assert resumed == [step_id]


@pytest.mark.live
@pytest.mark.postgres
@pytest.mark.asyncio
async def test_postgres_upgrade_recovery_and_role_takeover_close_partial_subtask_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PostgreSQL upgrade recovery closes open delegated_tasks with fault isolation and role-takeover restore closes thread rows."""

    from psycopg.conninfo import make_conninfo
    from storage.postgres_connection import connect_postgres
    from storage.thread_record_sql import TaskThreadQuestionRow, ThreadRecordChanges

    base_dsn = (
        os.environ.get("LIVE_TEST_POSTGRES_DSN")
        or os.environ.get("TEST_POSTGRES_DSN")
        or ""
    ).strip()
    if not base_dsn:
        pytest.skip("LIVE_TEST_POSTGRES_DSN or TEST_POSTGRES_DSN required")

    schema = f"ua_partial_upg_{uuid4().hex[:12]}"
    with connect_postgres(base_dsn) as conn:
        conn.execute(f"CREATE SCHEMA {schema}")
    scoped_dsn = make_conninfo(base_dsn, options=f"-csearch_path={schema}")
    settings = resolve_storage_settings(
        {"backend": STORAGE_BACKEND_POSTGRES, STORAGE_BACKEND_POSTGRES: {"dsn": scoped_dsn}}
    )
    parent_id = "pg_parent_upg"
    sub1_id = "pg_sub_upg_1"
    sub2_id = "pg_sub_upg_2"
    try:
        tm = TaskManager(db_path="unused.db", storage_settings=settings)
        tm.set_owner_identity(
            agent_id="lead_pg_1",
            agent_name="TeamArchitect",
            team_id="team_pg_upg",
            named_agent_type="TeamArchitect",
        )
        now_iso = datetime.now(timezone.utc).isoformat()
        tm.add_task(
            task=Task(task_id=parent_id, task_type=MessageMetaType.REQUEST, problem_statement="PG parent"),
            header=MessageHeader(from_routing_path="/team/team_pg_upg/user/alice", to_routing_path="/team/team_pg_upg/agent/lead_pg_1"),
            meta=MessageMeta(conversation_id="conv_pg_upg", requester_type=RequesterType.USER_REQUESTER),
            owner_person_id="alice",
        )
        tm.update_main_task_state(parent_id, ProgressState.WAITING, now_iso)
        for idx, sid in enumerate((sub1_id, sub2_id), start=1):
            tm.add_subtask(
                parent_id,
                Task(task_id=sid, parent_task_id=parent_id, task_type=MessageMetaType.REQUEST, problem_statement=f"Part {idx}"),
                MessageHeader(from_agent_id="lead_pg_1", to_agent_id=f"worker_pg_{idx}"),
                MessageMeta(conversation_id="conv_pg_upg", to_agent_name="ResearchAgent", to_named_agent_type="ResearchAgent"),
            )
            tm.update_main_task_state(sid, ProgressState.IN_PROGRESS, now_iso)
        tm.runtime_snapshot_coordinator._persist_runtime_state(
            task_id=parent_id,
            thread_changes=ThreadRecordChanges(
                upsert_questions=(
                    TaskThreadQuestionRow(
                        team_id="team_pg_upg",
                        owner_agent_id="lead_pg_1",
                        question_id=sub1_id,
                        task_id=parent_id,
                        direction="inbound",
                        peer_target="agent",
                        peer_id="worker_pg_1",
                        status="open",
                        opened_at=now_iso,
                        updated_at=now_iso,
                    ),
                )
            ),
        )
        lead = SimpleNamespace(
            id="lead_pg_1",
            name="TeamArchitect",
            team_id="team_pg_upg",
            is_team_lead=False,
            named_agent_type="TeamArchitect",
            logger=logging.getLogger("test_pg_upg"),
            task_manager=tm,
            stores=SimpleNamespace(conversation_store=None, artifact_repository=None),
            strands_runtime=AgentStrandsRuntimeState(),
            turn_execution=AgentTurnExecutionState(),
            protocol1=AgentProtocol1Collaborators(),
            worker_pool_state=AgentWorkerPoolState(),
            runtime_housekeeping=AgentRuntimeHousekeepingState(),
            recovery_retry_deadline_seconds=lambda: None,
            paused=False,
        )
        for seq, sid in enumerate((sub1_id, sub2_id), start=1):
            record_publication(
                lead,
                subtask_id=sid,
                parent_task_id=parent_id,
                named_agent_type="ResearchAgent",
                target_agent_name="ResearchAgent",
                publish_sequence=seq,
            )
            delegated_tasks(lead).record_claim(
                team_id="team_pg_upg",
                task_id=sid,
                worker_agent_id=f"worker_pg_{seq}",
                worker_agent_name="ResearchAgent",
                claimed_at=datetime.now(timezone.utc),
            )
            tm.get_task_info(sid).task.errors = [f"Missing from {sid}"]
            tm.update_main_task_state(sid, ProgressState.PARTIAL, now_iso)

        # Re-open thread rows to simulate a pre-upgrade 0.10.x PostgreSQL snapshot.
        with connect_postgres(scoped_dsn) as conn:
            conn.execute(
                "UPDATE agent_task_thread_delegations SET status = 'open' WHERE child_task_id IN (%s, %s)",
                (sub1_id, sub2_id),
            )
            conn.execute(
                "UPDATE agent_task_thread_questions SET status = 'open' WHERE question_id = %s",
                (sub1_id,),
            )

        # Role takeover under a replacement lead id closes thread rows atomically during restore.
        tm2 = TaskManager(db_path="unused.db", storage_settings=settings)
        tm2.set_owner_identity(
            agent_id="lead_pg_2",
            agent_name="TeamArchitect",
            team_id="team_pg_upg",
            named_agent_type="TeamArchitect",
        )
        tm2.runtime_snapshot_coordinator.restore_runtime_state_for_role_takeover()
        td_rows = {
            r.child_task_id: r.status
            for r in tm2.runtime_state_store.list_task_thread_delegations(
                team_id="team_pg_upg", owner_agent_id="lead_pg_2", parent_task_id=parent_id
            )
        }
        assert td_rows[sub1_id] == "closed"
        assert td_rows[sub2_id] == "closed"
        q_rows = tm2.runtime_state_store.list_task_thread_questions(
            team_id="team_pg_upg", owner_agent_id="lead_pg_2", task_id=parent_id
        )
        assert [r.status for r in q_rows if r.question_id == sub1_id] == ["closed"]

        # Fault-isolated upgrade cleanup queues parent immediately when sub1's row close fails;
        # archiving the parent closes the remaining open delegated_tasks row on PostgreSQL too.
        lead.id = "lead_pg_2"
        lead.task_manager = tm2
        lead._delegated_task_repository = None
        register_delegated_task_endings(lead)
        real_close_del = runtime_recovery_module._close_open_delegated_row_for_upgrade

        def _fail_sub1(*args: Any, **kwargs: Any) -> bool:
            if kwargs.get("subtask_id") == sub1_id:
                raise RuntimeError("transient pg lock")
            return real_close_del(*args, **kwargs)

        monkeypatch.setattr(runtime_recovery_module, "_close_open_delegated_row_for_upgrade", _fail_sub1)
        await _transition_recovered_tasks(lead)
        assert tm2.get_task_info(parent_id).state == ProgressState.ACCEPTED
        assert parent_id in tm2.task_state.task_queue
        assert delegated_tasks(lead).get("team_pg_upg", sub1_id).status == DELEGATED_RUNNING
        assert delegated_tasks(lead).get("team_pg_upg", sub2_id).status == DELEGATED_FINISHED_PARTIALLY
        summaries = [e.summary for e in tm2.get_task_history_entries(parent_id)]
        assert any(sub1_id in s and "finished partially" in s for s in summaries)
        assert any(sub2_id in s and "finished partially" in s for s in summaries)

        monkeypatch.setattr(runtime_recovery_module, "_close_open_delegated_row_for_upgrade", real_close_del)
        tm2.complete_task(parent_id, now_iso)
        assert delegated_tasks(lead).get("team_pg_upg", sub1_id).status == DELEGATED_FINISHED_PARTIALLY
    finally:
        with connect_postgres(base_dsn) as conn:
            conn.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")
