from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest
import yaml

from access_control.identity import ContextSigner, ISSUER_SCHEDULER
from custom_agents.objective_work_config import load_objective_work_execution_config
from custom_agents.manager_control_runtime import CommandPerson, _apply_objective_control
from custom_agents.scheduled_runtime import enqueue_fired_scheduled_task
from custom_agents.schedule_store import ScheduleStore
from custom_agents.task_manager import TaskManager
from custom_messages.contracts.routing_v1 import (
    MessageHeader,
    MessageMeta,
    GatewayContext,
)
from custom_messages.contracts.control_v1 import ManagerRuntimeWorkCommand
from custom_messages.contracts.schedule_v1 import ScheduledMessage
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import (
    MessageMetaType,
    ObjectiveEventType,
    ObjectiveHealthDisposition,
    ScheduleManagementClass,
    SystemScheduleKind,
    ObjectiveWorkSessionStatus,
    RequesterType,
)
from custom_messages.records.objectives import ObjectiveWorkBudget, ObjectiveWorkProfile
from custom_messages.enums import (
    ObjectiveWorkProfileProposalStatus,
    ObjectiveWorkProfileSource,
)
from storage.config import resolve_storage_settings
from custom_tools.providers.objective_work import (
    objective_work_profiles,
    objective_work_sessions,
    propose_objective_work_profile,
)
from tests.task_work_support import bind_task, set_agent_ref
from runtime_settings.instance_layout import InstanceLayout
from tests.broker_access_support import context_signer
from tests.change_approval_support import use_signed_contexts
from tests.tool_result_support import tool_json, tool_yaml


@pytest.fixture(autouse=True)
def _signed_task_contexts(monkeypatch: pytest.MonkeyPatch) -> None:
    """Objective tools act for the person in the task's gateway-signed context."""

    use_signed_contexts(monkeypatch)


def _signed(person_id: str, *, team_id: str = "team"):
    return context_signer().issue(team_id=team_id, person_id=person_id, person_roles=("owner",))


def _write_policy(path: Path, **overrides: object) -> Path:
    data = {
        "schema_version": 2,
        "required_skills": ["long-horizon-plan-execution"],
        "default_profile": "daily",
        "profiles": {
            "daily": {
                "cadence_cron": "0 9 * * *",
                "cadence_timezone": "UTC",
                "budget": {
                    "active_seconds": 3600,
                    "checkpoint_reserve_seconds": 300,
                    "checkpoint_reserve_turns": 2,
                    "checkpoint_reserve_tokens": 10_000,
                    "checkpoint_reserve_tool_calls": 1,
                    "turns": 10,
                    "total_tokens": 50_000,
                    "tool_calls": 20,
                },
            }
        },
    }
    data.update(overrides)
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def _manager(
    tmp_path: Path,
    *,
    policy: bool,
    owner_id: str = "manager",
    focused_profile: bool = False,
) -> TaskManager:
    settings = resolve_storage_settings(
        {"backend": "sqlite", "sqlite": {"path": "runtime.db"}},
        base_dir=str(tmp_path),
    )
    policy_path = (
        _write_policy(tmp_path / "OBJECTIVE_EXECUTION.yaml") if policy else None
    )
    if policy_path is not None and focused_profile:
        # A second profile with another cadence, to replace the schedule.
        written = yaml.safe_load(policy_path.read_text(encoding="utf-8"))
        written["profiles"]["focused"] = {**written["profiles"]["daily"], "cadence_cron": "0 */6 * * *"}
        policy_path.write_text(yaml.safe_dump(written), encoding="utf-8")
    manager = TaskManager(
        storage_settings=settings,
        db_path=settings.sqlite_path,
        objective_execution_paths=[str(policy_path)] if policy_path else [],
        logger=logging.getLogger("test.objective.work"),
    )
    manager.set_owner_identity(owner_id, "Manager", "team", "TeamArchitect")
    return manager


def _objective(manager: TaskManager, *, schedule_id: str | None = None):
    task = Task(
        task_id="root-task",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Deliver a long-running outcome.",
    )
    if schedule_id is None:
        task_context = _signed("objective-user", team_id=manager.identity.team_id)
    else:
        signer = ContextSigner.from_env(ISSUER_SCHEDULER)
        assert signer is not None
        task_context = signer.issue(
            team_id=manager.identity.team_id,
            person_id="objective-user",
            person_roles=("owner",),
            schedule_id=schedule_id,
        )
    assert manager.add_task(
        task,
        MessageHeader(from_agent_id="user", response_routing_key="user"),
        MessageMeta(
            from_agent_name="user",
            conversation_id="conversation",
            requester_type=(
                RequesterType.USER_REQUESTER if schedule_id is None else RequesterType.TIMER_REQUESTER
            ),
            gateway_context=GatewayContext(
                canonical_user_id="objective-user",
                session_key="objective-session",
                task_context=task_context,
            ),
        ),
        owner_person_id="objective-user",  # what admission records from the signed context
    )
    objective = manager.create_objective(
        title="Long outcome",
        desired_outcome="Ship a verified multi-session result.",
        why="The result needs sustained work.",
        task_id=task.task_id,
        horizon="long_horizon",
    )
    assert objective is not None
    return task, objective


def _tool_agent(
    manager: TaskManager,
    task_id: str,
    monkeypatch: pytest.MonkeyPatch,
):
    manager.task_state.current_in_progress_task_id = task_id
    bind_task(manager.task_state.current_in_progress_task_id)
    schedule_store = ScheduleStore(
        db_path=manager._db_path,
        storage_settings=manager.storage_settings,
        default_cron_timezone="UTC",
    )
    # The test database sits directly in the instance root.
    layout = InstanceLayout.at(Path(manager._db_path).parent)
    agent = SimpleNamespace(
        id="manager",
        name="Manager",
        team_id="team",
        named_agent_type="TeamArchitect",
        instance_root=str(layout.root),
        workspace_dir=str(layout.workspaces_dir),
        layout=layout,
        task_manager=manager,
        plugins=[object()],
        _strands_agent=object(),
        _schedule_store=schedule_store,
        _scheduler_wake=SimpleNamespace(set=lambda: None),
        _logger=logging.getLogger("test.objective.work.tool"),
        instance_timezone="UTC",
    )
    set_agent_ref(agent)
    monkeypatch.setattr(
        "custom_tools.providers._objective_work_skills.list_agent_skill_names",
        lambda _plugin, _sdk_agent: ["Long-Horizon-Plan-Execution"],
    )
    return agent, schedule_store


def test_accepted_policy_gates_plan_and_resume_opens_one_window(tmp_path: Path) -> None:
    manager = _manager(tmp_path, policy=True)
    task, objective = _objective(manager)
    suggestion = manager.objective_work_coordinator.suggest(
        objective.objective_id, estimated_sessions=4
    )
    assert suggestion["suggested"] is True
    assert suggestion["requires_explicit_acceptance"] is True
    policy = manager.objective_work_coordinator.enable_policy(
        objective.objective_id,
        profile_name="daily",
        accepted_by_task_id=task.task_id,
        acceptance_summary="User explicitly chose daily bounded work sessions.",
    )
    plan = manager.activate_plan_execution(
        task.task_id,
        steps=[{"title": "Research", "objective": "Collect evidence."}],
        final_review=False,
    )
    assert plan is not None
    assert plan.plan_steps[0].current_step_task_id is None

    session = manager.objective_work_coordinator.start_session(
        objective.objective_id, task_id=task.task_id
    )
    assert session.required_skills == ["long-horizon-plan-execution"]
    assert manager.objective_work_coordinator.resume_existing_plan(session) is True

    resumed = manager.get_plan(plan.plan_id)
    assert resumed is not None
    step_task_id = resumed.plan_steps[0].current_step_task_id
    assert step_task_id is not None
    assert (
        manager.get_task_info(step_task_id).meta.objective_work_session_id
        == session.session_id
    )
    manager.objective_work_coordinator.record_skill_activation(
        step_task_id, "long-horizon-plan-execution"
    )
    activated = manager.objective_work_coordinator.session_for_meta(session.session_id)
    assert activated is not None
    assert activated.activated_skills == ["long-horizon-plan-execution"]
    assert policy.objective_id == objective.objective_id


def test_protected_schedule_fire_opens_session_and_resumes_plan(tmp_path: Path) -> None:
    manager = _manager(tmp_path, policy=True)
    task, objective = _objective(manager)
    policy = manager.objective_work_coordinator.enable_policy(
        objective.objective_id,
        profile_name="daily",
        accepted_by_task_id=task.task_id,
        acceptance_summary="Use a daily bounded work window.",
    )
    plan = manager.activate_plan_execution(
        task.task_id,
        steps=[{"title": "Research", "objective": "Collect evidence."}],
        final_review=False,
    )
    assert plan is not None
    assert plan.plan_steps[0].current_step_task_id is None

    schedule = ScheduledMessage(
        schedule_id="objwork_sched_test",
        schedule_name=f"objective_work_session:{objective.objective_id}",
        management_class=ScheduleManagementClass.SYSTEM,
        system_schedule_kind=SystemScheduleKind.OBJECTIVE_WORK_SESSION,
        objective_id=objective.objective_id,
        payload=Task(
            task_id="task_work_window",
            parent_task_id=task.task_id,
            task_type=MessageMetaType.REQUEST,
            problem_statement="Resume this Objective for one bounded window.",
        ),
        payload_header=MessageHeader(from_agent_id="manager", agent_signature=""),
        payload_meta=MessageMeta(
            from_agent_name="Manager",
            conversation_id="conversation",
            objective_id=objective.objective_id,
        ),
        cron_expression=policy.cadence_cron,
        cron_timezone="UTC",
        repeat_count=None,
        next_fire_at="2026-08-22T00:00:00+00:00",
    )
    agent = SimpleNamespace(
        id="manager",
        name="Manager",
        team_id="team",
        task_manager=manager,
        paused=False,
        is_executing=True,
        main_lane_busy=True,
        # The run's wake-up is recorded; with is_executing=True the drain finds the slot busy, so the run stays queued.
        _should_exit=asyncio.Event(),
        _pending_work_task=None,
        _continue_pending_work=AsyncMock(),
        _conversation_store=None,
        _ensure_request_timezone=lambda meta, top_level_request: meta,
        _logger=logging.getLogger("test.objective.work.schedule"),
    )

    assert asyncio.run(
        enqueue_fired_scheduled_task(
            agent,
            schedule.schedule_id,
            schedule,
            from_runtime_mailbox=True,
        )
    )
    window_task = manager.get_task_info("task_work_window")
    assert window_task is not None
    assert window_task.meta.objective_work_session_id
    resumed = manager.get_plan(plan.plan_id)
    assert resumed is not None
    step_task_id = resumed.plan_steps[0].current_step_task_id
    assert step_task_id
    assert (
        manager.get_task_info(step_task_id).meta.objective_work_session_id
        == window_task.meta.objective_work_session_id
    )
    refreshed_policy = manager.objective_work_repository.get_policy(
        objective.objective_id,
        owner_agent_id=manager.durable_manager_scope_id(),
    )
    assert refreshed_policy is not None
    assert refreshed_policy.next_run_at


def test_policy_rejects_hidden_auto_activation_and_missing_required_skill(
    tmp_path: Path,
) -> None:
    auto_path = _write_policy(tmp_path / "auto.yaml", auto_activate=True)
    with pytest.raises(ValueError, match="auto_activate"):
        load_objective_work_execution_config([str(auto_path)])

    missing_path = _write_policy(tmp_path / "missing.yaml", required_skills=[])
    with pytest.raises(ValueError, match="long-horizon-plan-execution"):
        load_objective_work_execution_config([str(missing_path)])


def test_agent_authored_profile_envelope_rejects_excessive_frequency_and_budget(
    tmp_path: Path,
) -> None:
    manager = _manager(tmp_path, policy=True)
    settings = manager.objective_work_config.custom_profiles

    with pytest.raises(ValueError, match="more frequently"):
        manager.objective_work_coordinator.propose_profile(
            owner_canonical_user_id="objective-user",
            source_task_id="task",
            scope="reusable",
            objective_id=None,
            profile_name="too-frequent",
            profile=ObjectiveWorkProfile(
                cadence_cron="*/30 * * * *",
                budget=ObjectiveWorkBudget(
                    active_seconds=600,
                    checkpoint_reserve_seconds=60,
                    checkpoint_reserve_turns=1,
                    checkpoint_reserve_tokens=10_000,
                    checkpoint_reserve_tool_calls=1,
                    turns=2,
                    total_tokens=25_000,
                    tool_calls=2,
                ),
            ),
            rationale="This should fail the operator cadence envelope.",
            replace_existing=False,
        )

    assert settings.budget_bounds.maximum.active_seconds == 28_800
    with pytest.raises(ValueError, match="active_seconds"):
        manager.objective_work_coordinator.propose_profile(
            owner_canonical_user_id="objective-user",
            source_task_id="task",
            scope="reusable",
            objective_id=None,
            profile_name="too-long",
            profile=ObjectiveWorkProfile(
                cadence_cron="0 */6 * * *",
                budget=ObjectiveWorkBudget(
                    active_seconds=28_801,
                    checkpoint_reserve_seconds=300,
                    checkpoint_reserve_turns=2,
                    checkpoint_reserve_tokens=25_000,
                    checkpoint_reserve_tool_calls=1,
                    turns=20,
                    total_tokens=250_000,
                    tool_calls=30,
                ),
            ),
            rationale="This should fail the operator budget envelope.",
            replace_existing=False,
        )


def test_one_time_profile_applies_only_to_bound_objective_and_is_idempotent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager = _manager(tmp_path, policy=True)
    task, objective = _objective(manager)
    _agent, schedule_store = _tool_agent(manager, task.task_id, monkeypatch)

    proposal = tool_yaml(
        propose_objective_work_profile(
            profile_name="launch-window",
            cadence_cron="0 */4 * * *",
            active_seconds=3_600,
            checkpoint_reserve_seconds=300,
            checkpoint_reserve_turns=2,
            checkpoint_reserve_tokens=50_000,
            checkpoint_reserve_tool_calls=1,
            turns=24,
            total_tokens=320_000,
            tool_calls=45,
            rationale="Use a temporary four-hour cadence through the launch Objective.",
            scope="objective",
            objective_id=objective.objective_id,
        )
    )
    assert "error" not in proposal, proposal
    denied = tool_yaml(
        objective_work_profiles(action="apply", proposal_id=proposal["proposal_id"], proposal_digest=proposal["proposal_digest"], confirmation_summary="Apply these exact bounds only to the launch Objective.", confirmed=False)
    )
    assert "confirmation" in denied["error"]

    applied = tool_yaml(
        objective_work_profiles(action="apply", proposal_id=proposal["proposal_id"], proposal_digest=proposal["proposal_digest"], confirmation_summary="Apply these exact bounds only to the launch Objective.", confirmed=True)
    )
    policy = applied["policy"]
    assert policy["profile_source"] == ObjectiveWorkProfileSource.ONE_TIME.value
    assert policy["profile_proposal_id"] == proposal["proposal_id"]
    assert policy["cadence_cron"] == "0 */4 * * *"
    assert len(schedule_store.get_all()) == 1

    repeated = tool_yaml(
        objective_work_profiles(action="apply", proposal_id=proposal["proposal_id"], proposal_digest=proposal["proposal_digest"], confirmation_summary="Apply these exact bounds only to the launch Objective.", confirmed=True)
    )
    assert repeated["already_applied"] is True
    assert (
        repeated["proposal"]["status"]
        == ObjectiveWorkProfileProposalStatus.APPLIED.value
    )
    assert repeated["proposal"]["applied_policy_id"] == policy["policy_id"]
    assert len(schedule_store.get_all()) == 1

    def fail_objective_schedule_link(*_args, **_kwargs):
        raise RuntimeError("simulated policy schedule-link failure")

    monkeypatch.setattr(
        manager,
        "link_schedule_to_objective",
        fail_objective_schedule_link,
    )
    failed_reconfiguration = tool_yaml(
        objective_work_sessions(action="enable", objective_id=objective.objective_id, confirmation_summary="Try to replace the one-time profile with daily.", profile_name="daily", confirmed=True)
    )
    assert "error" in failed_reconfiguration, failed_reconfiguration
    assert "simulated policy schedule-link failure" in failed_reconfiguration["error"]
    restored_policy = manager.objective_work_repository.get_policy(
        objective.objective_id,
        owner_agent_id=manager.durable_manager_scope_id(),
    )
    assert restored_policy.profile_source == ObjectiveWorkProfileSource.ONE_TIME
    assert restored_policy.cadence_cron == "0 */4 * * *"
    assert len(schedule_store.get_all()) == 1
    assert (
        schedule_store.get_scheduled_message(policy["schedule_id"]).cron_expression
        == "0 */4 * * *"
    )


@pytest.mark.parametrize("already_applied", [False, True])
def test_team_profile_application_rechecks_current_administrator_authority(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, already_applied: bool,
) -> None:
    manager = _manager(tmp_path, policy=True)
    source, _private = _objective(manager)
    system = Task(task_id="team_root", task_type=MessageMetaType.REQUEST, problem_statement="Team work.")
    assert manager.add_task(
        system, MessageHeader(from_agent_id="system"),
        MessageMeta(from_agent_name="system", conversation_id="team_work", gateway_context=GatewayContext(
            task_context=context_signer().issue(team_id="team", person_id=None),
        )), owner_person_id=None,
    )
    team = manager.create_objective(task_id=system.task_id, title="Team outcome", desired_outcome="x", why="y")
    _agent, store = _tool_agent(manager, source.task_id, monkeypatch)
    proposal = tool_json(propose_objective_work_profile(
        profile_name="team-window", cadence_cron="0 */4 * * *", active_seconds=3600,
        checkpoint_reserve_seconds=300, checkpoint_reserve_turns=2,
        checkpoint_reserve_tokens=50_000, checkpoint_reserve_tool_calls=1,
        turns=24, total_tokens=320_000, tool_calls=45, rationale="Bounded team work.",
        scope="objective", objective_id=team.objective_id,
    ))
    assert "error" not in proposal
    acceptance = dict(
        action="apply", proposal_id=proposal["proposal_id"], proposal_digest=proposal["proposal_digest"],
        confirmation_summary="Apply these exact team bounds.", confirmed=True,
    )
    if already_applied:
        assert "policy" in tool_json(objective_work_profiles(**acceptance))
    before = manager.get_objective(team.objective_id).model_dump(mode="json")
    schedule_count = len(store.get_all())
    meta = manager.get_task_info(source.task_id).meta.model_copy(deep=True)
    meta.gateway_context.task_context = context_signer().issue(
        team_id="team", person_id="objective-user", person_roles=("member",),
    )
    member = Task(task_id="member_acceptance", task_type=MessageMetaType.REQUEST, problem_statement="Apply profile.")
    assert manager.add_task(member, manager.get_task_info(source.task_id).header, meta, owner_person_id="objective-user")
    manager.task_state.current_in_progress_task_id = member.task_id
    bind_task(manager.task_state.current_in_progress_task_id)
    refused = tool_json(objective_work_profiles(**acceptance))
    assert refused == {"error": "No objective could be resolved from the supplied context."}
    assert manager.get_objective(team.objective_id).model_dump(mode="json") == before
    assert len(store.get_all()) == schedule_count


def test_objective_work_policy_reconfiguration_is_canonical_user_scoped(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager = _manager(tmp_path, policy=True)
    task, objective = _objective(manager)
    _agent, schedule_store = _tool_agent(manager, task.task_id, monkeypatch)
    enabled = tool_yaml(
        objective_work_sessions(action="enable", objective_id=objective.objective_id, confirmation_summary="Use the daily profile for this user's Objective.", profile_name="daily", confirmed=True)
    )
    assert enabled["owner_canonical_user_id"] == "objective-user"

    task_info = manager.get_task_info(task.task_id)
    task_info.meta.gateway_context.canonical_user_id = "another-user"
    task_info.meta.gateway_context.task_context = _signed("another-user")
    denied = tool_yaml(
        objective_work_sessions(action="enable", objective_id=objective.objective_id, confirmation_summary="Attempt a cross-user reconfiguration.", profile_name="focused", confirmed=True)
    )
    # Another person's Objective is out of view: refused as if it did not exist.
    no_objective = "No objective could be resolved from the supplied context."
    assert denied["error"] == no_objective
    status_denied = tool_yaml(objective_work_sessions(action="status", objective_id=objective.objective_id))
    disable_denied = tool_yaml(
        objective_work_sessions(action="disable", objective_id=objective.objective_id, confirmed=True)
    )
    start_denied = tool_yaml(objective_work_sessions(action="start", objective_id=objective.objective_id))
    suggest_denied = tool_yaml(objective_work_sessions(action="suggest", objective_id=objective.objective_id))
    assert status_denied["error"] == no_objective
    assert disable_denied["error"] == no_objective
    assert start_denied["error"] == no_objective
    assert suggest_denied["error"] == no_objective
    persisted = manager.objective_work_repository.get_policy(
        objective.objective_id,
        owner_agent_id=manager.durable_manager_scope_id(),
    )
    assert persisted.profile_name == "daily"
    assert len(schedule_store.get_all()) == 1


# -- Objective lifecycle changes and the work policy ----------------------------------


def _policy_objective(tmp_path: Path):
    manager = _manager(tmp_path, policy=True)
    task, objective = _objective(manager)
    manager.objective_work_coordinator.enable_policy(
        objective.objective_id,
        profile_name="daily",
        accepted_by_task_id=task.task_id,
        acceptance_summary="User explicitly chose daily bounded work sessions.",
        owner_canonical_user_id="objective-user",
    )
    return manager, task, objective


def _event_types(manager: TaskManager, objective_id: str) -> list[ObjectiveEventType]:
    return [event.event_type for event in manager.get_objective(objective_id).event_log]


def _policy(manager: TaskManager, objective_id: str):
    return manager.objective_work_repository.get_policy(
        objective_id, owner_agent_id=manager.durable_manager_scope_id()
    )


def _control(manager: TaskManager, objective_id: str, action: str) -> ManagerRuntimeWorkCommand:
    agent = SimpleNamespace(
        task_manager=manager,
        _logger=logging.getLogger("test.objective.work.control"),
        _ensure_schedule_store=lambda: ScheduleStore(
            db_path=manager._db_path, storage_settings=manager.storage_settings
        ),
        _scheduler_wake=SimpleNamespace(set=lambda: None),
    )
    command = ManagerRuntimeWorkCommand(
        command_id=f"cmd_{action}", action=action, scope="objective", target_objective_id=objective_id
    )
    response = command.model_copy(deep=True)
    asyncio.run(
        _apply_objective_control(
            agent,
            command=command,
            person=CommandPerson(canonical_user_id="objective-user", team_id="team", roles=("owner",)),
            response=response,
        )
    )
    return response


# -- Objective work-session enforcement across durable waits ------------------------------------


def _work_session_executor(
    manager: TaskManager,
    *,
    invoke: Any,
    model: Any = None,
    guidance: list[str] | None = None,
    pause_calls: list[Any] | None = None,
    committed: list[Any] | None = None,
):
    from collections import deque
    from custom_agents.durable_wait_runtime import DurableWaitPaused
    from tests.test_runtime_owner_boundaries import build_turn_owner

    guidance_queue = deque(guidance or [""])
    pauses = pause_calls if pause_calls is not None else []
    commits = committed if committed is not None else []

    async def fake_pause(**kwargs):
        pauses.append(kwargs)
        req = kwargs["wait_request"]
        return DurableWaitPaused(task_id=kwargs["task"].task_id, kind=req.kind, wait_id=req.wait_id)

    executor, _ = build_turn_owner(
        invoke=invoke,
        model=model,
        guidance=guidance_queue,
        committed=commits,
        cleared=[],
        task_operations={
            "runtime": manager.operations_runtime,
            "objective_work_coordinator": manager.objective_work_coordinator,
            "read_runtime_resume_directive": manager.read_runtime_resume_directive,
            "read_partial_tool_call_limit": manager.read_partial_tool_call_limit,
            "release_turn_start_notes": manager.release_turn_start_notes,
            "append_history_entry": manager.append_history_entry,
            "record_turn_work": manager.record_turn_work,
            "count_started_waits": manager.count_started_waits,
            "get_task_info": manager.get_task_info,
            "get_human_interaction_blocker": lambda task_id: manager.task_state.human_interaction_blockers.get(task_id),
        },
        effect_overrides={
            "pause_for_durable_wait": fake_pause,
        },
    )
    return executor


def test_objective_work_session_keeps_durable_pause_at_boundary_and_yields_before_model_on_resume(
    tmp_path: Path,
) -> None:
    """Turn 1 pauses at its budget boundary (keeping the pause and recording usage);
    Turn 2 yields at the pre-model boundary without running material work and passes
    the full task prompt, resume directive, and mid-turn guidance to the checkpoint-only pass."""

    from custom_agents.durable_wait_runtime import DurableWaitPaused
    from custom_tools.runtime_context import request_durable_wait, task_work

    manager = _manager(tmp_path, policy=True)
    task, objective = _objective(manager)
    manager.objective_work_coordinator.enable_policy(
        objective.objective_id,
        profile_name="daily",
        accepted_by_task_id=task.task_id,
        acceptance_summary="Use bounded work windows.",
    )
    session = manager.objective_work_coordinator.start_session(
        objective.objective_id, task_id=task.task_id
    )
    manager.objective_work_coordinator.record_skill_activation(
        task.task_id, "long-horizon-plan-execution"
    )
    meta = MessageMeta(conversation_id="conversation", objective_work_session_id=session.session_id)

    # Turn 1: hits material-work token limit AND requests a durable wait -> keeps the pause.
    async def turn1_invoke(prompt: Any, **_kwargs: Any):
        request_durable_wait(
            kind="access_request",
            wait_id="req-obj-1",
            reason={"kind": "access_request", "access_request_id": "req-obj-1"},
            tool_name="request_access",
        )
        return SimpleNamespace(
            stop_reason="limit_total_tokens",
            metrics=SimpleNamespace(
                latest_agent_invocation=SimpleNamespace(
                    usage={"inputTokens": 35_000, "outputTokens": 5_000, "totalTokens": 40_000},
                    cycles=[object()] * 8,
                )
            ),
            structured_output=None,
        )

    pauses: list[Any] = []
    exec1 = _work_session_executor(manager, invoke=turn1_invoke, guidance=[""], pause_calls=pauses)
    with task_work(task.task_id):
        out1 = asyncio.run(exec1.process_llm_interaction(task, MessageHeader(), meta))

    assert isinstance(out1, DurableWaitPaused)
    assert len(pauses) == 1
    persisted = manager.objective_work_repository.get_session(
        session.session_id, owner_agent_id=session.owner_agent_id
    )
    assert persisted is not None
    assert persisted.status == ObjectiveWorkSessionStatus.YIELD_REQUESTED
    assert persisted.total_tokens_used == 40_000

    # Turn 2 resumes with a wait-decision note and mid-turn user guidance.
    manager.append_runtime_resume_directive(task.task_id, "Access request req-obj-1 was granted.")
    prompts_seen: list[str] = []

    async def turn2_invoke(prompt: Any, **kwargs: Any):
        text = prompt if isinstance(prompt, str) else str(prompt)
        prompts_seen.append(text)
        assert task.problem_statement in text, (
            "checkpoint-only pass must receive the assembled task context, not run blind"
        )
        assert "CHECKPOINT-ONLY BOUNDED OBJECTIVE PASS" in text, (
            "must run checkpoint-only pass without starting material work"
        )
        assert kwargs["limits"] == {"turns": 2, "total_tokens": 10_000}
        manager.objective_work_coordinator.checkpoint(
            session.session_id,
            observe="Approval arrived and user guidance was captured at boundary.",
            orient="Material-work budget was already exhausted before resume.",
            decide="Yield cleanly with OODA checkpoint.",
            act="Record checkpoint.",
            health=ObjectiveHealthDisposition.ON_TRACK,
            evidence_delta=["req-obj-1 approved"],
            next_subgoal="Act on approval in next session.",
        )
        return SimpleNamespace(
            stop_reason="end_turn",
            metrics=SimpleNamespace(
                latest_agent_invocation=SimpleNamespace(
                    usage={"inputTokens": 1_000, "outputTokens": 500, "totalTokens": 1_500},
                    cycles=[object()],
                )
            ),
        )

    exec2 = _work_session_executor(
        manager,
        invoke=turn2_invoke,
        guidance=["- Focus on the Europe region next."],
    )
    with task_work(task.task_id):
        out2 = asyncio.run(exec2.process_llm_interaction(task, MessageHeader(), meta))

    assert isinstance(out2, Task) and out2.task_type == MessageMetaType.RESPONSE
    assert "objective_work_session_yield" in (out2.errors or [])
    assert len(prompts_seen) == 1
    assert "Access request req-obj-1 was granted." in prompts_seen[0]
    assert "Focus on the Europe region next." in prompts_seen[0]
    assert manager.read_runtime_resume_directive(task.task_id) is None
    final_session = manager.objective_work_repository.get_session(
        session.session_id, owner_agent_id=session.owner_agent_id
    )
    assert final_session is not None
    assert final_session.status == ObjectiveWorkSessionStatus.CHECKPOINTED
    assert final_session.total_tokens_used == 41_500
