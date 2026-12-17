from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timedelta, timezone

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from custom_agents.schedule_store import ScheduleStore
from custom_agents.task_manager import TaskManager
from custom_agents.task_records import ReportedWorkIdentity
from custom_messages.contracts.routing_v1 import (
    GatewayContext,
    MessageHeader,
    MessageMeta,
)
from custom_messages.contracts.task_v1 import AfterActionReport, Task
from custom_messages.enums import (
    AfterActionReportReviewStatus,
    MessageMetaType,
    TaskHistoryImportance,
    TaskHistoryType,
)
from custom_tools.providers.context_memory import (
    list_pending_after_action_reports,
    resolve_after_action_report_review,
)
from custom_tools.providers.diagnostics import (
    get_execution_digest,
    get_recovery_context,
)
from custom_tools.providers.objectives import (
    set_execution_plan,
    start_isolated_recovery,
    update_execution_plan_step,
    update_execution_unknown,
)
from storage.config import resolve_storage_settings
from tests.broker_access_support import signed_scheduler_token, signed_task_token
from tests.change_approval_support import use_signed_contexts
from tests.task_work_support import bind_task, set_agent_ref
from tests.tool_result_support import tool_json

# These tasks carry no signed context, so the reports describe work for nobody
# and the fake agent's tools (no verified person) see exactly those.
NOBODY = ReportedWorkIdentity(person_id=None)


class _FakeAgent:
    def __init__(
        self,
        task_manager: TaskManager,
        *,
        agent_id: str = "agent_test",
        name: str = "TestAgent",
        named_agent_type: str = "CodeWritingAgent",
        context_window_tokens: int | None = None,
        max_tool_calls_per_task: int | None = None,
        strands_messages: list | None = None,
        schedule_store: ScheduleStore | None = None,
    ):
        self.id = agent_id
        self.name = name
        self.named_agent_type = named_agent_type
        self.task_manager = task_manager
        self.context_window_tokens = context_window_tokens
        self.max_tool_calls_per_task = max_tool_calls_per_task
        self.inner_loop_context = {"max_total_tokens": 400}
        self.model_id = "fake-test-model"
        import logging

        from custom_agents.agent_runtime_state import (
            AgentPendingWorkState,
            AgentStoreRegistry,
            AgentStrandsRuntimeState,
            AgentTurnExecutionState,
        )

        self.logger = logging.getLogger("test.execution_digest_tools")
        strands_model = _FakeTokenCountingModel()
        self.strands_runtime = AgentStrandsRuntimeState(
            strands_model=strands_model,
            strands_agent=type(
                "FakeStrandsRuntime",
                (),
                {"messages": strands_messages or [], "model": strands_model},
            )(),
        )
        self.stores = AgentStoreRegistry(schedule_store=schedule_store)
        self.pending_work = AgentPendingWorkState(
            scheduler_wake=type("FakeWake", (), {"set": lambda self: None})(),
        )
        self.turn_execution = AgentTurnExecutionState()

    def build_team_routing_prompt_context(self):
        return ""


class _FakeTokenCountingModel:
    async def count_tokens(self, messages, tool_specs=None, system_prompt=None, system_prompt_content=None):
        return max(1, len(json.dumps(messages, ensure_ascii=False, default=str)) // 4)


def test_execution_digest_tools_update_current_task(tmp_path):
    task_manager = TaskManager(db_path=str(tmp_path / "task_history.db"))
    task = Task(
        task_type=MessageMetaType.REQUEST,
        problem_statement="Track a durable execution digest",
    )
    task_manager.add_task(
        task,
        MessageHeader(from_agent_id="user", agent_signature=""),
        MessageMeta(from_agent_name="user"),
        owner_person_id=None,
    )
    task_manager.task_state.current_in_progress_task_id = task.task_id
    bind_task(task_manager.task_state.current_in_progress_task_id)
    set_agent_ref(_FakeAgent(task_manager))

    plan_result = tool_json(
        set_execution_plan(
            "1. Add structured digest state. 2. Render it into prompts.",
            goal_summary="Keep the manager's living plan durable.",
            current_focus="Tool-driven updates",
            rationale="Long-running work needs a pinned summary that survives compaction.",
        )
    )
    assert plan_result["digest"]["plan_summary"].startswith("1. Add structured digest state.")

    step_result = tool_json(
        update_execution_plan_step(
            title="Add durable plan-item state",
            rationale="Each TODO item must carry rationale so later summaries stay intelligible.",
            step_id="plan_step_state",
            status="in_progress",
        )
    )
    assert step_result["step"]["step_id"] == "plan_step_state"
    assert step_result["step"]["status"] == "in_progress"

    unknown_result = tool_json(
        update_execution_unknown(
            summary="How much of the digest should be rendered in prompts?",
            unknown_id="unknown_prompt_budget",
            why_it_matters="Prompt duplication can waste context budget.",
            resolution_plan="Keep the digest pinned and concise.",
        )
    )
    assert unknown_result["unknown"]["unknown_id"] == "unknown_prompt_budget"

    digest_result = tool_json(get_execution_digest())
    assert digest_result["task_id"] == task.task_id
    assert digest_result["plan_id"] is None
    assert digest_result["active"] is True
    assert digest_result["digest"]["plan_items"][0]["rationale"].startswith("Each TODO item must carry rationale")
    assert "## Execution Digest" in digest_result["markdown"]


def test_after_action_report_review_tools_list_and_resolve(tmp_path):
    task_manager = TaskManager(db_path=str(tmp_path / "task_history.db"))
    task_manager.set_owner_identity(
        agent_id="manager_agent",
        agent_name="Manager",
        team_id="team_1",
        named_agent_type="TeamArchitect",
    )
    parent = Task(
        task_id="task_parent_aar",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Coordinate delegated research.",
    )
    task_manager.add_task(
        parent,
        MessageHeader(from_agent_id="user", agent_signature=""),
        MessageMeta(from_agent_name="user", conversation_id="conversation_1"),
        owner_person_id=None,
    )
    task_manager.task_state.current_in_progress_task_id = parent.task_id
    bind_task(task_manager.task_state.current_in_progress_task_id)
    report = AfterActionReport(
        report_id="aar_tool_review",
        source_task_id="task_child_aar",
        parent_task_id=parent.task_id,
        source_agent_id="specialist_agent",
        source_agent_name="Researcher",
        source_named_agent_type="WebResearchAgent",
        summary="Aggregator data was stale for this research class.",
        durable_context_candidates=["Prefer primary-source release notes for benchmark freshness."],
        risks_or_followups=["Check source publication dates before citing benchmark tables."],
        evidence_refs=["task_child_aar#benchmark_source"],
        recommended_importance=TaskHistoryImportance.HIGH,
    )
    recorded = task_manager.after_action_report_coordinator.record_after_action_report(
        report, identity=NOBODY, agent_name="Researcher", agent_id="specialist_agent"
    )
    assert recorded is not None
    assert recorded.history_entry is not None
    assert recorded.history_entry.details["review_state"] == "pending_manager_review"

    set_agent_ref(
        _FakeAgent(
            task_manager,
            agent_id="manager_agent",
            name="Manager",
            named_agent_type="TeamArchitect",
        )
    )

    pending = tool_json(list_pending_after_action_reports(limit=5))

    assert pending["returned"] == 1
    review_id = pending["reviews"][0]["review_id"]
    assert pending["reviews"][0]["summary"] == "Aggregator data was stale for this research class."

    resolved = tool_json(
        resolve_after_action_report_review(
            review_id,
            AfterActionReportReviewStatus.SUMMARIZED_TO_TASK_HISTORY.value,
            "Keep this as a task-history lesson for future source triage.",
            review_rationale="The lesson is useful but not broad enough for pinned memory.",
        )
    )

    assert resolved["review"]["status"] == "summarized_to_task_history"
    assert resolved["history_entry_id"]
    assert any(
        history_entry.details.get("review_status") == "summarized_to_task_history"
        for history_entry in task_manager.get_task_info(parent.task_id).task.execution_history
    )
    assert tool_json(list_pending_after_action_reports(limit=5))["returned"] == 0


def test_start_isolated_recovery_tool_queues_fresh_manager_task(tmp_path, monkeypatch):
    from tests.broker_access_support import signed_task_token
    from tests.change_approval_support import use_signed_contexts

    use_signed_contexts(monkeypatch)
    task_manager = TaskManager(db_path=str(tmp_path / "task_history.db"))
    task_manager.set_owner_identity(
        agent_id="manager_agent",
        agent_name="Manager",
        team_id="team_1",
        named_agent_type="TeamArchitect",
    )
    task = Task(
        task_type=MessageMetaType.REQUEST,
        problem_statement="Original task context that should not be replayed into recovery.",
    )
    task_manager.add_task(
        task,
        MessageHeader(
            from_agent_id="live-test-user",
            response_routing_key="user_queue",
            agent_signature="",
        ),
        MessageMeta(
            from_agent_name="live-test-user",
            requester_type=None,
            is_response_requested=True,
            msg_correlation_id="corr_original",
            conversation_id="conversation_original",
            gateway_context=GatewayContext(
                canonical_user_id="live-test-user",
                task_context=signed_task_token("live-test-user", team_id="team_1", roles=("owner",)),
            ),
        ),
        owner_person_id=None,
    )
    task_manager.set_task_plan(
        task.task_id,
        "Diagnose the verifier timeout and choose a smaller retry.",
        goal_summary="Recover from delegated verification failure.",
        current_focus="Isolated recovery.",
    )
    task_manager.append_history_entry(
        task.task_id,
        "Verifier subtask task_verify failed with delegated_specialist_timeout.",
        entry_type=TaskHistoryType.ERROR_EVENT,
        importance=TaskHistoryImportance.CRITICAL,
        related_task_id="task_verify",
        details={
            "task_id": task.task_id,
            "affected_subtask_id": "task_verify",
            "conversation_id": "conversation_original",
            "error": "Verifier did not return before timeout.",
        },
    )
    task_manager.task_state.current_in_progress_task_id = task.task_id
    bind_task(task_manager.task_state.current_in_progress_task_id)
    schedule_store = ScheduleStore(db_path=str(tmp_path / "schedules.db"))
    set_agent_ref(
        _FakeAgent(
            task_manager,
            agent_id="manager_agent",
            name="Manager",
            named_agent_type="TeamArchitect",
            schedule_store=schedule_store,
        )
    )

    result = tool_json(
        start_isolated_recovery(
            failure_type="delegated_specialist_timeout",
            failure_summary="Verifier did not return before the manager timeout.",
            recovery_brief="Inspect the verifier timeout and propose a smaller retry.",
            affected_step_id="plan_step_verify",
            affected_subtask_id="task_verify",
            notify_user=True,
            details_json='{"retry_budget": 1}',
            checkpoint_delay_seconds=300,
        )
    )

    assert result["queued"] is True
    assert result["recovery_started"] is True
    assert result["metadata_hidden"] is True
    assert "original_task_id" not in result
    assert "recovery_task_id" not in result
    assert "plan_id" not in result
    assert result["recovery_task_payload_has_plan_id"] is False
    assert result["user_notice_recorded"] is True
    assert result["checkpoint_schedule"] == {"scheduled": True}

    recovery_links = [
        link
        for link in task_manager.plan_state.recovery_links.values()
        if link.original_task_id == task.task_id
    ]
    assert len(recovery_links) == 1
    recovery_task_id = recovery_links[0].recovery_task_id
    assert recovery_links[0].original_plan_id == task_manager.plan_coordinator.get_task_plan_id(task.task_id)
    assert recovery_links[0].checkpoint_schedule_id is not None
    checkpoint = schedule_store.get_scheduled_message(recovery_links[0].checkpoint_schedule_id)
    assert checkpoint is not None
    assert checkpoint.claim_agent_id == "manager_agent"
    claim_time = datetime.now(timezone.utc) + timedelta(minutes=10)
    assert schedule_store._repository.claim_next_due(
        now_iso=claim_time.isoformat(), claim_expires_at=(claim_time + timedelta(minutes=2)).isoformat(),
        claim_token="sibling_claim",
        claimer_agent_id="sibling_manager", claimer_named_agent_type="TeamArchitect", claimer_team_id="team_1",
    ) is None

    recovery_info = task_manager.get_task_info(recovery_task_id)
    assert recovery_info is not None
    assert recovery_info.task.parent_task_id is None
    assert recovery_info.meta.followup_to_task_id is None
    assert recovery_info.meta.conversation_id != "conversation_original"
    assert recovery_info.meta.msg_correlation_id.startswith("recovery_corr_")
    assert recovery_info.header.to_routing_path == "manager_agent"
    assert recovery_info.task.problem_statement is not None
    assert "Initial sanitized recovery context" in recovery_info.task.problem_statement
    assert "Inspect the verifier timeout" in recovery_info.task.problem_statement
    assert "Recover from delegated verification failure" in recovery_info.task.problem_statement
    assert "Verifier did not return before timeout" in recovery_info.task.problem_statement
    assert "Original task context that should not be replayed" not in recovery_info.task.problem_statement
    assert task.task_id not in recovery_info.task.problem_statement
    assert recovery_task_id not in recovery_info.task.problem_statement
    assert "task_verify" not in recovery_info.task.problem_statement
    assert "conversation_original" not in recovery_info.task.problem_statement
    assert "plan_id" not in recovery_info.task.model_dump()

    plan = task_manager.plan_coordinator.get_plan(task_manager.plan_coordinator.get_task_plan_id(task.task_id))
    assert plan is not None
    assert recovery_task_id in plan.related_task_ids
    assert recovery_task_id in plan.recovery_task_ids
    recovery_actions = [
        action for action in plan.plan_actions if action.action_type.value == "start_isolated_recovery"
    ]
    assert recovery_actions[-1].details["retry_budget"] == 1
    assert any(action.action_type.value == "user_notice" for action in plan.plan_actions)


def test_start_isolated_recovery_in_permit_backed_objective_work_session_installs_checkpoint(
    tmp_path, monkeypatch
):
    """C32: a permit-backed objective work session can call start_isolated_recovery and create its checkpoint."""
    from custom_messages.contracts.access_v2 import (
        PersonStanding,
        ScheduleRunIdentityV1,
        TeamPersonV1,
    )
    from custom_messages.contracts.schedule_v1 import ScheduledMessage
    from custom_messages.enums import (
        RequesterType,
        ScheduleManagementClass,
        SystemScheduleKind,
    )
    from custom_transport.protocol1.authority_tokens import schedule_permit_token
    from storage.access_repository import AccessRepository
    from tests.broker_access_support import broker_person_ref, broker_scheduler_identity
    from tests.change_approval_support import use_signed_contexts
    from tests.scheduled_run_support import bind_test_scheduler

    use_signed_contexts(monkeypatch)
    db_path = str(tmp_path / "obj_session_recovery.db")
    task_manager = TaskManager(db_path=db_path)
    task_manager.set_owner_identity(
        agent_id="manager_agent",
        agent_name="Manager",
        team_id="team_1",
        named_agent_type="TeamArchitect",
    )
    now = datetime.now(timezone.utc)
    AccessRepository(task_manager.storage_settings).replace_people(
        "team_1",
        [
            TeamPersonV1(
                person_ref=broker_person_ref("live-test-user"),
                team_id="team_1",
                person_id="live-test-user",
                standing=PersonStanding.ACTIVE,
                roles=("owner",),
                changed_at_utc=now,
            )
        ],
        at=now,
    )
    schedule_store = ScheduleStore(db_path=db_path, storage_settings=task_manager.storage_settings)
    bind_test_scheduler(
        monkeypatch,
        store=schedule_store,
        team_id="team_1",
        storage_settings=task_manager.storage_settings,
    )
    obj_schedule = ScheduledMessage(
        schedule_id="objwork_sched_live",
        schedule_name="objective_work_session:obj_live",
        management_class=ScheduleManagementClass.SYSTEM,
        system_schedule_kind=SystemScheduleKind.OBJECTIVE_WORK_SESSION,
        objective_id="obj_live",
        payload=Task(task_type=MessageMetaType.REQUEST, problem_statement="Resume objective."),
        payload_meta=MessageMeta(gateway_context=GatewayContext(canonical_user_id="live-test-user")),
        interval_ms=3_600_000,
        repeat_count=None,
    )
    schedule_store.add(obj_schedule, claim_team_id="team_1")
    permit = schedule_permit_token(
        broker_scheduler_identity("team_1"),
        team="team_1",
        schedule_id="objwork_sched_live",
        person_ref=broker_person_ref("live-test-user"),
        issued=now,
    )
    task = Task(
        task_type=MessageMetaType.REQUEST,
        problem_statement="Objective work session task.",
    )
    task_manager.add_task(
        task,
        MessageHeader(
            from_agent_id="live-test-user",
            response_routing_key="user_queue",
            agent_signature="",
        ),
        MessageMeta(
            from_agent_name="team_services",
            requester_type=RequesterType.TIMER_REQUESTER,
            is_response_requested=False,
            msg_correlation_id="corr_obj_session",
            conversation_id="conversation_obj_session",
            gateway_context=GatewayContext(
                canonical_user_id="live-test-user",
                scheduled_job_id="objwork_sched_live",
                schedule_run=ScheduleRunIdentityV1(
                    permit=permit,
                    context_id="schedule_run_obj_session",
                    conversation_id="conversation_obj_session",
                    started_at_utc=now,
                ),
            ),
        ),
        owner_person_id="live-test-user",
    )
    task_manager.set_task_plan(
        task.task_id,
        "Run objective work session and recover if a specialist times out.",
        goal_summary="Advance objective.",
        current_focus="Work session.",
    )
    task_manager.task_state.current_in_progress_task_id = task.task_id
    bind_task(task_manager.task_state.current_in_progress_task_id)
    set_agent_ref(
        _FakeAgent(
            task_manager,
            agent_id="manager_agent",
            name="Manager",
            named_agent_type="TeamArchitect",
            schedule_store=schedule_store,
        )
    )

    result = tool_json(
        start_isolated_recovery(
            failure_type="delegated_specialist_timeout",
            failure_summary="Specialist timed out during objective work session.",
            recovery_brief="Diagnose the timeout and choose a smaller retry.",
            notify_user=True,
            checkpoint_delay_seconds=300,
        )
    )

    assert result["queued"] is True
    assert result["recovery_started"] is True
    assert result["checkpoint_schedule"] == {"scheduled": True}, result
    links = [
        link for link in task_manager.plan_state.recovery_links.values() if link.original_task_id == task.task_id
    ]
    assert len(links) == 1 and links[0].checkpoint_schedule_id is not None
    ckpt = schedule_store.get_scheduled_message(links[0].checkpoint_schedule_id)
    assert ckpt is not None
    assert ckpt.system_schedule_kind == SystemScheduleKind.ISOLATED_RECOVERY_CHECKPOINT
    assert schedule_store.run_permit(ckpt.schedule_id) is not None


def test_start_isolated_recovery_logs_and_reports_refused_checkpoint_install(
    tmp_path, monkeypatch, caplog
):
    """C32: when checkpoint schedule installation is refused, it is logged and clearly reported to the caller."""
    import logging

    from custom_messages.contracts.access_v2 import (
        PersonStanding,
        ScheduleRunIdentityV1,
        TeamPersonV1,
    )
    from custom_messages.contracts.schedule_v1 import ScheduledMessage
    from custom_messages.enums import (
        RequesterType,
        ScheduleManagementClass,
        SystemScheduleKind,
    )
    from custom_transport.protocol1.authority_tokens import schedule_permit_token
    from storage.access_repository import AccessRepository
    from tests.broker_access_support import broker_person_ref, broker_scheduler_identity
    from tests.change_approval_support import use_signed_contexts
    from tests.scheduled_run_support import bind_test_scheduler

    use_signed_contexts(monkeypatch)
    db_path = str(tmp_path / "refused_ckpt.db")
    task_manager = TaskManager(db_path=db_path)
    task_manager.set_owner_identity(
        agent_id="manager_agent",
        agent_name="Manager",
        team_id="team_1",
        named_agent_type="TeamArchitect",
    )
    now = datetime.now(timezone.utc)
    AccessRepository(task_manager.storage_settings).replace_people(
        "team_1",
        [
            TeamPersonV1(
                person_ref=broker_person_ref("live-test-user"),
                team_id="team_1",
                person_id="live-test-user",
                standing=PersonStanding.ACTIVE,
                roles=("owner",),
                changed_at_utc=now,
            )
        ],
        at=now,
    )
    schedule_store = ScheduleStore(db_path=db_path, storage_settings=task_manager.storage_settings)
    bind_test_scheduler(
        monkeypatch,
        store=schedule_store,
        team_id="team_1",
        storage_settings=task_manager.storage_settings,
    )
    maint = ScheduledMessage(
        schedule_id="sched_internal_imp_refused",
        schedule_name="internal_improvement:team_1",
        management_class=ScheduleManagementClass.SYSTEM,
        system_schedule_kind=SystemScheduleKind.INTERNAL_IMPROVEMENT,
        payload=Task(task_type=MessageMetaType.REQUEST, problem_statement="Maintain team."),
        payload_meta=MessageMeta(gateway_context=GatewayContext(canonical_user_id="live-test-user")),
        interval_ms=3_600_000,
        repeat_count=None,
        enabled=False,
    )
    schedule_store.add(maint, claim_team_id="team_1")
    owner_permit = schedule_permit_token(
        broker_scheduler_identity("team_1"),
        team="team_1",
        schedule_id="sched_internal_imp_refused",
        person_ref=broker_person_ref("live-test-user"),
        owner_permit=True,
        issued=now,
    )
    task = Task(task_type=MessageMetaType.REQUEST, problem_statement="Escalation task.")
    task_manager.add_task(
        task,
        MessageHeader(from_agent_id="live-test-user", response_routing_key="user_queue", agent_signature=""),
        MessageMeta(
            from_agent_name="team_services",
            requester_type=RequesterType.TIMER_REQUESTER,
            is_response_requested=False,
            msg_correlation_id="corr_escalation",
            conversation_id="conversation_escalation",
            gateway_context=GatewayContext(
                canonical_user_id="live-test-user",
                schedule_run=ScheduleRunIdentityV1(
                    permit=owner_permit,
                    context_id="schedule_run_owner_permit",
                    conversation_id="conversation_escalation",
                    started_at_utc=now,
                ),
            ),
        ),
        owner_person_id="live-test-user",
    )
    task_manager.set_task_plan(
        task.task_id,
        "Run objective work session and recover if a specialist times out.",
        goal_summary="Advance objective.",
        current_focus="Work session.",
    )
    task_manager.task_state.current_in_progress_task_id = task.task_id
    bind_task(task_manager.task_state.current_in_progress_task_id)
    agent = _FakeAgent(
        task_manager,
        agent_id="manager_agent",
        name="Manager",
        named_agent_type="TeamArchitect",
        schedule_store=schedule_store,
    )
    agent.logger = logging.getLogger("test.isolated_recovery_refusal")
    set_agent_ref(agent)

    with caplog.at_level(logging.WARNING, logger="test.isolated_recovery_refusal"):
        result = tool_json(
            start_isolated_recovery(
                failure_type="delegated_specialist_timeout",
                failure_summary="Subtask timed out.",
                recovery_brief="Inspect timeout.",
                notify_user=True,
                checkpoint_delay_seconds=300,
            )
        )

    assert result["queued"] is True
    ckpt_info = result["checkpoint_schedule"]
    assert ckpt_info["scheduled"] is False
    assert "paused" in ckpt_info["error"].lower() or "turned off" in ckpt_info["error"].lower()
    assert "no isolated-recovery checkpoint" in ckpt_info["notice"].lower()
    assert "event=isolated_recovery_checkpoint_install_failed" in caplog.text


def test_get_recovery_context_returns_sanitized_original_context(tmp_path):
    task_manager = TaskManager(db_path=str(tmp_path / "task_history.db"))
    task_manager.set_owner_identity(
        agent_id="manager_agent",
        agent_name="Manager",
        team_id="team_1",
        named_agent_type="TeamArchitect",
    )
    original_task = Task(
        task_id="task_original_secret",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Original task details: retry the failing verifier without replaying every prior step.",
        errors=["2026-04-28T12:00:00+00:00: verifier task_verify_secret timed out"],
    )
    task_manager.add_task(
        original_task,
        MessageHeader(
            from_agent_id="user_agent",
            response_routing_key="user_queue_secret",
            agent_signature="",
        ),
        MessageMeta(
            from_agent_name="user",
            conversation_id="conversation_secret",
            msg_correlation_id="corr_secret",
        ),
        owner_person_id=None,
    )
    task_manager.set_task_plan(
        original_task.task_id,
        "Investigate the timeout and retry with a smaller verification task.",
        goal_summary="Complete the original user request after a specialist timeout.",
        current_focus="Recovery",
    )
    task_manager.append_history_entry(
        original_task.task_id,
        "Subtask task_verify_secret failed after waiting for response on conversation_secret.",
        entry_type=TaskHistoryType.ERROR_EVENT,
        importance=TaskHistoryImportance.CRITICAL,
        related_task_id="task_verify_secret",
        details={
            "task_id": "task_original_secret",
            "subtask_id": "task_verify_secret",
            "conversation_id": "conversation_secret",
            "error": "Verifier timed out.",
        },
    )
    recovery_info = task_manager.plan_coordinator.start_isolated_recovery_task(
        original_task.task_id,
        failure_type="delegated_specialist_timeout",
        failure_summary="Verifier timed out while checking the implementation.",
        recovery_brief="Determine whether to retry, split, or bypass verification.",
        affected_subtask_id="task_verify_secret",
        recovery_task_id="recovery_task_secret",
        branch_id="recovery_branch_secret",
        header=MessageHeader(from_agent_id="user_agent", response_routing_key="user_queue_secret", agent_signature=""),
        meta=MessageMeta(from_agent_name="user", conversation_id="recovery_conversation_secret"),
    )
    assert recovery_info is not None
    task_manager.task_state.current_in_progress_task_id = "recovery_task_secret"
    bind_task(task_manager.task_state.current_in_progress_task_id)
    set_agent_ref(
        _FakeAgent(
            task_manager,
            agent_id="manager_agent",
            name="Manager",
            named_agent_type="TeamArchitect",
        )
    )

    result = tool_json(get_recovery_context(detail_level="all", max_entries=10))
    raw_result = json.dumps(result)

    assert result["recovery_context"] is True
    assert result["metadata_hidden"] is True
    assert result["summary"]["failure"]["type"] == "delegated_specialist_timeout"
    assert "Original task details" in result["summary"]["original_task"]["problem_statement"]
    assert result["plan_state"]["goal_summary"].startswith("Complete the original user request")
    assert result["failure_window"]["returned"] >= 1
    assert "Verifier timed out" in raw_result
    assert "task_original_secret" not in raw_result
    assert "recovery_task_secret" not in raw_result
    assert "task_verify_secret" not in raw_result
    assert "conversation_secret" not in raw_result
    assert "corr_secret" not in raw_result
    assert "user_queue_secret" not in raw_result


def _signed_task(manager: TaskManager, task_id: str, person_id: str | None, *, signed: bool = True) -> Task:
    """A task working for ``person_id`` (None: for no person), with a gateway-signed context."""

    task = Task(task_id=task_id, task_type=MessageMetaType.REQUEST, problem_statement=f"Work of {task_id}.")
    gateway_context = (
        GatewayContext(
            session_key=f"session_{task_id}",
            canonical_user_id=person_id,
            task_context=(
                signed_task_token(person_id, team_id="team_1", roles=("member",), root_task_id=task_id)
                if person_id
                else signed_scheduler_token(None, team_id="team_1", root_task_id=task_id, schedule_id=f"sched_{task_id}")
            ),
        )
        if signed
        else None
    )
    assert manager.add_task(
        task,
        MessageHeader(from_agent_id="user", agent_signature=""),
        MessageMeta(from_agent_name="user", conversation_id=f"conv_{task_id}", gateway_context=gateway_context),
        owner_person_id=person_id,
    )
    return task


@pytest.fixture
def _people_tasks(tmp_path, monkeypatch: pytest.MonkeyPatch):
    """Tasks of two people and of system work, each with a digest of its own; one of B's is archived."""

    use_signed_contexts(monkeypatch)
    settings = resolve_storage_settings(
        {"backend": "sqlite", "sqlite": {"path": "runtime/task_history.db"}}, base_dir=str(tmp_path)
    )
    manager = TaskManager(db_path=settings.sqlite_path, storage_settings=settings)
    manager.set_owner_identity(agent_id="manager_agent", agent_name="Manager", team_id="team_1")
    agent = _FakeAgent(manager, agent_id="manager_agent", name="Manager", named_agent_type="TeamArchitect")
    agent.team_id = "team_1"
    agent.authorization_config = {"enabled": False}
    set_agent_ref(agent)
    tasks = {
        "a": _signed_task(manager, "task_a", "usr_a"),
        "a_other": _signed_task(manager, "task_a_other", "usr_a"),
        "b": _signed_task(manager, "task_b", "usr_b"),
        "b_done": _signed_task(manager, "task_b_done", "usr_b"),
        "system": _signed_task(manager, "task_system", None),
        "system_other": _signed_task(manager, "task_system_other", None),
        "unsigned": _signed_task(manager, "task_unsigned", None, signed=False),
    }
    for name, task in tasks.items():
        assert manager.set_task_plan(task.task_id, f"The private plan of {name}.") is not None
    manager._save_completed_task(tasks["b_done"].task_id, "completed")
    assert manager.get_task_info(tasks["b_done"].task_id) is None
    return manager, tasks


def _digest_as(manager: TaskManager, acting: Task, task: Task) -> dict:
    manager.task_state.current_in_progress_task_id = acting.task_id
    bind_task(manager.task_state.current_in_progress_task_id)
    return tool_json(get_execution_digest(task_id=task.task_id))


def test_a_persons_task_reads_only_that_persons_task_digests(_people_tasks, caplog) -> None:
    manager, tasks = _people_tasks

    own = _digest_as(manager, tasks["a"], tasks["a_other"])
    assert own["digest"]["plan_summary"] == "The private plan of a_other."
    for other in ("b", "b_done", "system"):
        with caplog.at_level("INFO", logger="access_control.ownership"):
            refused = _digest_as(manager, tasks["a"], tasks[other])
        # Live or archived, another person's task reads as one that does not exist.
        assert refused == {"error": f"Task {tasks[other].task_id} was not found among this person's tasks."}
        assert f"resource_id={tasks[other].task_id} action=private.read" in caplog.text
    assert _digest_as(manager, tasks["b"], tasks["b_done"])["digest"]["plan_summary"] == "The private plan of b_done."
