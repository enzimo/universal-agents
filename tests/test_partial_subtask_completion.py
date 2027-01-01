"""Regression tests for delegated subtask partial-result completion (root-cause fix)."""

from __future__ import annotations

from datetime import datetime, timezone
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from custom_agents.agent_runtime_state import AgentStrandsRuntimeState, AgentTurnExecutionState
from custom_agents.conversation_store import ConversationStore
from custom_agents.delegated_work_runtime import (
    delegated_tasks,
    record_publication,
    register_delegated_task_endings,
)
from custom_agents.subtask_watchdog_runtime import (
    fail_subtask_and_reconcile_parent,
    resume_parent_task_if_ready,
)
from custom_agents.task_manager import TaskManager
from custom_agents.task_message_runtime import _handle_task_response
from custom_agents.task_wait_reasons import SavedWork
from custom_agents.worker_handback_runtime import (
    HANDBACK_STATUS_CLOSED_FINISHED,
    _settled_status,
)
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.runtime_snapshot_v3 import RuntimeSnapshotV3
from custom_messages.contracts.task_v1 import Task, TaskAnswer
from custom_messages.enums import MessageMetaType, ProgressState, RequesterType
from storage.config import resolve_storage_settings
from storage.delegated_task_repository import DELEGATED_FINISHED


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
    """A delegated partial result (without completion checks) must close the subtask and wake the parent."""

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
