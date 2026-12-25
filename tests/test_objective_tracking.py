"""Tests for Objective tracking coordinator methods, tools, plan step dates/timing, and C01/C02/C04/C07/C22/C26."""

from __future__ import annotations

import json
import logging
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pytest

from custom_agents.task_manager import TaskManager
from custom_messages.contracts.routing_v1 import GatewayContext, MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import (
    ExecutionPlanItemStatus,
    MessageMetaType,
    ObjectiveHorizon,
    ObjectiveNeedState,
    ObjectiveStatus,
    ProgressState,
    RequesterType,
)
from custom_messages.records.objectives import (
    MAX_OBJECTIVE_MEASUREMENT_POINTS,
    MAX_OBJECTIVE_MEASUREMENTS,
    MAX_OBJECTIVE_NEEDS,
    MAX_OBJECTIVE_PROPOSALS,
    ObjectiveMeasurementRecord,
    ObjectiveRecord,
    objective_version,
)
from custom_tools.providers.objectives import (
    activate_plan_execution,
    create_objective,
    objective_tracking,
    objectives,
    update_execution_plan_step,
)
from storage.change_ledger import split_measurement_point_field_key
from storage.config import resolve_storage_settings
from tests.broker_access_support import signed_task_token
from tests.change_approval_support import use_signed_contexts
from tests.task_work_support import bind_task, set_agent_ref
from tests.tool_result_support import tool_json


@pytest.fixture(autouse=True)
def _signed_task_contexts(monkeypatch: pytest.MonkeyPatch) -> None:
    use_signed_contexts(monkeypatch)


class _FakeAgent:
    def __init__(
        self,
        task_manager: TaskManager,
        *,
        agent_id: str = "manager_agent",
        name: str = "Manager",
        named_agent_type: str = "TeamArchitect",
    ) -> None:
        from custom_agents.agent_runtime_state import (
            AgentPendingWorkState,
            AgentStoreRegistry,
            AgentTurnExecutionState,
        )

        self.id = agent_id
        self.name = name
        self.named_agent_type = named_agent_type
        self.team_id = "team_1"
        self.authorization_config = {"enabled": False}
        self.task_manager = task_manager
        self.logger = logging.getLogger("test.objective_tracking")
        self.stores = AgentStoreRegistry()
        self.pending_work = AgentPendingWorkState(
            scheduler_wake=type("FakeWake", (), {"set": lambda self: None})(),
        )
        self.turn_execution = AgentTurnExecutionState()


def _task_manager(
    tmp_path: Path, *, named_agent_type: str = "TeamArchitect"
) -> TaskManager:
    settings = resolve_storage_settings(
        {"backend": "sqlite", "sqlite": {"path": "runtime/task_history.db"}},
        base_dir=str(tmp_path),
    )
    manager = TaskManager(
        db_path=settings.sqlite_path,
        logger=logging.getLogger("test_objective_tracking"),
        storage_settings=settings,
    )
    manager.set_owner_identity(
        agent_id="manager_agent",
        agent_name="Manager",
        team_id="team_1",
        named_agent_type=named_agent_type,
    )
    return manager


def _add_person_task(
    manager: TaskManager,
    task_id: str,
    person_id: str,
    *,
    conversation_id: str = "conv_1",
    bind: bool = True,
) -> Task:
    task = Task(
        task_id=task_id,
        task_type=MessageMetaType.REQUEST,
        problem_statement="Track long-running objective work.",
    )
    assert manager.add_task(
        task,
        MessageHeader(from_agent_id="user", response_routing_key="user_queue", agent_signature=""),
        MessageMeta(
            from_agent_name="user",
            conversation_id=conversation_id,
            requester_type=RequesterType.USER_REQUESTER,
            gateway_context=GatewayContext(
                session_key=f"session_{person_id}",
                canonical_user_id=person_id,
                task_context=signed_task_token(
                    person_id, team_id="team_1", roles=("owner",), root_task_id=task_id
                ),
            ),
        ),
        owner_person_id=person_id,
    )
    if bind:
        manager.task_state.current_in_progress_task_id = task_id
        bind_task(task_id)
    return task


def _ver(manager: TaskManager, objective_id: str) -> str:
    obj = manager.objective_coordinator.get_objective(objective_id)
    assert obj is not None
    return objective_version(obj)


def _track(
    action: str,
    *,
    objective_id: str,
    expected_version: str,
    **data: Any,
) -> dict[str, Any]:
    return tool_json(
        objective_tracking(
            action=action,  # type: ignore[arg-type]
            expected_version=expected_version,
            objective_id=objective_id,
            data_json=json.dumps(data),
        )
    )


def _create_obj(
    title: str,
    *,
    target_date: str = "",
    creation_mode: str = "spawn_task",
) -> dict[str, Any]:
    res = tool_json(
        create_objective(
            title=title,
            desired_outcome=f"Complete {title}",
            why="Test objective tracking.",
            target_date=target_date,
            creation_mode=creation_mode,
        )
    )
    assert "error" not in res, res
    return res


def test_c26_measurement_point_key_helper_and_reserved_date_suffix() -> None:
    assert split_measurement_point_field_key("measurements:lat:2027-01-01") == (
        "measurements:lat",
        "2027-01-01",
    )
    assert split_measurement_point_field_key("measurements:lat:p95:2027-01-01") == (
        "measurements:lat:p95",
        "2027-01-01",
    )
    assert split_measurement_point_field_key("measurements:lat:p95") is None
    assert split_measurement_point_field_key("measurements:lat:2026-02-30") is None
    assert split_measurement_point_field_key("measurements:2027-01-01") is None
    assert split_measurement_point_field_key("proposals:prop_1:2027-01-01") is None

    # Model refuses measurement_id ending in :<YYYY-MM-DD>, while keeping non-date colons valid.
    assert ObjectiveMeasurementRecord(measurement_id="lat:p95", name="Latency p95").measurement_id == "lat:p95"
    with pytest.raises(ValueError, match="reserved for measurement point keys"):
        ObjectiveMeasurementRecord(measurement_id="lat:2027-01-01", name="Latency")


def test_target_date_create_update_clear_and_validation(tmp_path: Path) -> None:
    manager = _task_manager(tmp_path)
    _add_person_task(manager, "task_root", "alice")
    set_agent_ref(_FakeAgent(manager))

    bad_create = tool_json(
        create_objective(
            title="Bad date",
            desired_outcome="Fail on impossible date.",
            why="Test",
            target_date="2026-02-30",
        )
    )
    assert "error" in bad_create

    created = _create_obj("Launch v2", target_date="2027-03-31", creation_mode="promote_task")
    obj_id = created["objective_id"]
    assert created["objective"]["target_date"] == "2027-03-31"
    assert "**Target Date:** 2027-03-31" in created["markdown"]

    # Unknown action field is rejected via input_refusal.
    bad_input = _track(
        "set_target_date",
        objective_id=obj_id,
        expected_version=created["version"],
        target_date="2027-04-30",
        bogus_key="nope",
    )
    assert bad_input["error_code"] == "invalid_input"

    # Stale expected_version is refused.
    stale = _track(
        "set_target_date",
        objective_id=obj_id,
        expected_version="0" * 64,
        target_date="2027-04-30",
    )
    assert stale["error_code"] == "changed_since_read"

    # Update bumps version and returns compact payload (C04).
    v1 = created["version"]
    updated = _track(
        "set_target_date",
        objective_id=obj_id,
        expected_version=v1,
        target_date="2027-05-15",
    )
    assert updated["target_date"] == "2027-05-15"
    assert updated["version"] != v1
    assert "objective" not in updated
    assert "markdown" not in updated

    # Clear with empty string -> None (never guessed).
    cleared = _track(
        "set_target_date",
        objective_id=obj_id,
        expected_version=updated["version"],
        target_date="",
    )
    assert cleared["target_date"] is None
    assert manager.objective_coordinator.get_objective(obj_id).target_date is None


def test_needs_refuse_self_missing_other_owner_cycles_closed_and_over_100(tmp_path: Path) -> None:
    manager = _task_manager(tmp_path)
    _add_person_task(manager, "task_alice", "alice")
    set_agent_ref(_FakeAgent(manager))

    obj_a = _create_obj("Objective A")["objective_id"]
    obj_b = _create_obj("Objective B")["objective_id"]
    obj_c = _create_obj("Objective C")["objective_id"]

    # Create an Objective belonging to another person (bob).
    _add_person_task(manager, "task_bob", "bob", conversation_id="conv_bob")
    obj_bob = _create_obj("Bob Objective")["objective_id"]

    # Switch back to alice.
    manager.task_state.current_in_progress_task_id = "task_alice"
    bind_task("task_alice")

    # Self-reference refused.
    self_ref = _track(
        "upsert_need",
        objective_id=obj_a,
        expected_version=_ver(manager, obj_a),
        from_objective_id=obj_a,
        what="Self dependency",
    )
    assert "cannot depend on itself" in self_ref["error"].lower()

    # Missing target and other-owner target produce the exact same non-leaking message.
    missing_ref = _track(
        "upsert_need",
        objective_id=obj_a,
        expected_version=_ver(manager, obj_a),
        from_objective_id="objective_does_not_exist",
        what="Missing target",
    )
    other_owner_ref = _track(
        "upsert_need",
        objective_id=obj_a,
        expected_version=_ver(manager, obj_a),
        from_objective_id=obj_bob,
        what="Other person target",
    )
    assert "was not found or belongs to another owner" in missing_ref["error"]
    assert "was not found or belongs to another owner" in other_owner_ref["error"]

    # Valid chain: A needs B, B needs C.
    need_ab = _track(
        "upsert_need",
        objective_id=obj_a,
        expected_version=_ver(manager, obj_a),
        from_objective_id=obj_b,
        what="Schema finalized",
        needed_by="2027-02-01",
    )
    assert need_ab["need"]["state"] == "open"
    need_ab_id = need_ab["need"]["need_id"]

    need_bc = _track(
        "upsert_need",
        objective_id=obj_b,
        expected_version=_ver(manager, obj_b),
        from_objective_id=obj_c,
        what="Benchmark baseline",
    )
    assert "error" not in need_bc

    # C07: Satisfy B (closed status), then try C needs A -> cycle through closed B MUST be refused!
    closed_b = tool_json(
        objectives(
            action="update_status",
            objective_id=obj_b,
            status="satisfied",
            summary="Done",
            expected_version=_ver(manager, obj_b),
        )
    )
    assert closed_b["objective"]["status"] == "satisfied"

    cycle_closed = _track(
        "upsert_need",
        objective_id=obj_c,
        expected_version=_ver(manager, obj_c),
        from_objective_id=obj_a,
        what="Circular back-edge through satisfied B",
    )
    assert "circular dependency" in cycle_closed["error"].lower()

    # C07: >100 Objectives for the same owner still detects cycles via direct get_objective lookup.
    scope_id = manager.objective_coordinator.operations.durable_manager_scope_id()
    for idx in range(105):
        manager.objective_repository.insert_objective(
            ObjectiveRecord(
                objective_id=f"obj_extra_{idx:03d}",
                title=f"Extra Objective {idx}",
                desired_outcome=f"Complete extra {idx}",
                why="Seed past 100-item default list cap.",
                horizon=ObjectiveHorizon.FINITE,
                owner_agent_id=scope_id,
                owner_canonical_user_id="alice",
                team_id="team_1",
                owner_named_agent_type="TeamArchitect",
            )
        )
    cycle_over_100 = _track(
        "upsert_need",
        objective_id=obj_c,
        expected_version=_ver(manager, obj_c),
        from_objective_id=obj_a,
        what="Circular back-edge past 100 objectives",
    )
    assert "circular dependency" in cycle_over_100["error"].lower()

    # Update need state to met, then remove need.
    updated_need = _track(
        "upsert_need",
        objective_id=obj_a,
        expected_version=_ver(manager, obj_a),
        need_id=need_ab_id,
        from_objective_id=obj_b,
        what="Schema finalized",
        state="met",
    )
    assert updated_need["need"]["state"] == ObjectiveNeedState.MET.value

    removed = _track(
        "remove_need",
        objective_id=obj_a,
        expected_version=_ver(manager, obj_a),
        need_id=need_ab_id,
    )
    assert removed["removed_need_id"] == need_ab_id
    assert manager.objective_coordinator.get_objective(obj_a).needs == []

    # Enforce MAX_OBJECTIVE_NEEDS = 25 (26th refused, stored record still readable).
    for idx in range(MAX_OBJECTIVE_NEEDS):
        res = _track(
            "upsert_need",
            objective_id=obj_a,
            expected_version=_ver(manager, obj_a),
            from_objective_id=obj_c,
            what=f"Deliverable {idx}",
        )
        assert "error" not in res
    overflow = _track(
        "upsert_need",
        objective_id=obj_a,
        expected_version=_ver(manager, obj_a),
        from_objective_id=obj_c,
        what="26th deliverable",
    )
    assert f"at most {MAX_OBJECTIVE_NEEDS}" in overflow["error"]
    assert len(manager.objective_coordinator.get_objective(obj_a).needs) == MAX_OBJECTIVE_NEEDS


def test_measurements_name_merge_c22_unit_guard_thinning_c04_and_limits(tmp_path: Path) -> None:
    manager = _task_manager(tmp_path)
    _add_person_task(manager, "task_root", "alice")
    set_agent_ref(_FakeAgent(manager))

    obj_id = _create_obj("Latency Objective", creation_mode="promote_task")["objective_id"]
    initial_events = len(manager.objective_coordinator.get_objective(obj_id).event_log)

    # C26: measurement_id ending in :<YYYY-MM-DD> is refused by the tool.
    bad_id = _track(
        "record_measurement",
        objective_id=obj_id,
        expected_version=_ver(manager, obj_id),
        measurement_id="lat:2027-01-01",
        name="Latency",
        unit="ms",
    )
    assert "reserved for measurement point keys" in bad_id["error"]

    # Create series by name and merge a second call with the same name (case-insensitive) inside the write.
    r1 = _track(
        "record_measurement",
        objective_id=obj_id,
        expected_version=_ver(manager, obj_id),
        name="Checkout p95",
        unit="ms",
        target=100.0,
        better_direction="lower",
        point_date="2027-01-01",
        point_value=120.5,
        point_note="Baseline",
    )
    meas_id = r1["measurement"]["measurement_id"]
    assert r1["points_thinned"] == 0

    r2 = _track(
        "record_measurement",
        objective_id=obj_id,
        expected_version=_ver(manager, obj_id),
        name="checkout p95",
        unit="ms",
        point_date="2027-01-02",
        point_value=112.0,
    )
    assert r2["measurement"]["measurement_id"] == meas_id
    assert len(manager.objective_coordinator.get_objective(obj_id).measurements) == 1

    # C22: Request A changes unit from 'ms' to 's' explicitly; Request B trying to append in 'ms'
    # or omitting unit is refused naming 's', so 118 ms is never stored as 118 s.
    unit_changed = _track(
        "record_measurement",
        objective_id=obj_id,
        expected_version=_ver(manager, obj_id),
        measurement_id=meas_id,
        unit="s",
        change_unit=True,
        target=0.1,
        point_date="2027-01-01",
        point_value=0.1205,
    )
    assert unit_changed["measurement"]["unit"] == "s"

    wrong_unit = _track(
        "record_measurement",
        objective_id=obj_id,
        expected_version=_ver(manager, obj_id),
        measurement_id=meas_id,
        unit="ms",
        point_date="2027-01-03",
        point_value=118.0,
    )
    assert "'s'" in wrong_unit["error"]

    missing_unit = _track(
        "record_measurement",
        objective_id=obj_id,
        expected_version=_ver(manager, obj_id),
        measurement_id=meas_id,
        point_date="2027-01-03",
        point_value=0.118,
    )
    assert "'s'" in missing_unit["error"]

    # Stored series has only the two prior points (118 was never stored).
    stored_pts = manager.objective_coordinator.get_objective(obj_id).measurements[0].points
    assert [p.date for p in stored_pts] == ["2027-01-01", "2027-01-02"]

    # Passing the current unit 's' succeeds.
    matching_unit = _track(
        "record_measurement",
        objective_id=obj_id,
        expected_version=_ver(manager, obj_id),
        measurement_id=meas_id,
        unit="s",
        point_date="2027-01-03",
        point_value=0.118,
    )
    assert matching_unit["measurement"]["point_count"] == 3

    # Fill to 60 points, then verify 61st newer point thins oldest and an older-than-window date is refused.
    base_day = date(2027, 1, 4)
    for offset in range(MAX_OBJECTIVE_MEASUREMENT_POINTS - 3):
        day_str = (base_day + timedelta(days=offset)).isoformat()
        res = _track(
            "record_measurement",
            objective_id=obj_id,
            expected_version=_ver(manager, obj_id),
            measurement_id=meas_id,
            unit="s",
            point_date=day_str,
            point_value=round(0.11 + offset * 0.001, 4),
        )
        assert res["points_thinned"] == 0

    assert len(manager.objective_coordinator.get_objective(obj_id).measurements[0].points) == 60

    thinned = _track(
        "record_measurement",
        objective_id=obj_id,
        expected_version=_ver(manager, obj_id),
        measurement_id=meas_id,
        unit="s",
        point_date="2027-06-01",
        point_value=0.095,
    )
    assert thinned["points_thinned"] == 1
    assert thinned["measurement"]["point_count"] == 60
    assert "points" not in thinned["measurement"]  # C04 compact reply

    too_old = _track(
        "record_measurement",
        objective_id=obj_id,
        expected_version=_ver(manager, obj_id),
        measurement_id=meas_id,
        unit="s",
        point_date="2026-12-01",
        point_value=0.2,
    )
    assert "older than the 60-point retention window" in too_old["error"]

    # C04: recording measurement points added ZERO entries to Objective.event_log.
    assert len(manager.objective_coordinator.get_objective(obj_id).event_log) == initial_events

    # Fill up to MAX_OBJECTIVE_MEASUREMENTS = 12 and verify 13th is refused.
    for idx in range(MAX_OBJECTIVE_MEASUREMENTS - 1):
        res = _track(
            "record_measurement",
            objective_id=obj_id,
            expected_version=_ver(manager, obj_id),
            name=f"Metric {idx}",
        )
        assert "error" not in res

    over_series = _track(
        "record_measurement",
        objective_id=obj_id,
        expected_version=_ver(manager, obj_id),
        name="Metric 13th",
    )
    assert f"at most {MAX_OBJECTIVE_MEASUREMENTS}" in over_series["error"]

    # Remove measurement by name.
    removed = _track(
        "remove_measurement",
        objective_id=obj_id,
        expected_version=_ver(manager, obj_id),
        name="Metric 0",
    )
    assert removed["removed_name"] == "Metric 0"
    assert len(manager.objective_coordinator.get_objective(obj_id).measurements) == MAX_OBJECTIVE_MEASUREMENTS - 1


def test_proposals_lifecycle_reopen_c15_pruning_c04_and_inert_a7(tmp_path: Path) -> None:
    manager = _task_manager(tmp_path)
    _add_person_task(manager, "task_root", "alice")
    set_agent_ref(_FakeAgent(manager))

    obj_id = _create_obj("Choice Objective", creation_mode="promote_task")["objective_id"]
    options = [
        {"option_id": "opt_fast", "label": "Fast rollout", "cost": "Higher risk", "consequence": "Ships this week"},
        {"option_id": "opt_safe", "label": "Phased rollout", "cost": "+1 week", "consequence": "Lower blast radius"},
    ]

    # Open proposal with chosen_option_id is refused (C15).
    bad_open = _track(
        "upsert_proposal",
        objective_id=obj_id,
        expected_version=_ver(manager, obj_id),
        question="Which rollout?",
        options=options,
        state="open",
        chosen_option_id="opt_fast",
    )
    assert "error" in bad_open

    created = _track(
        "upsert_proposal",
        objective_id=obj_id,
        expected_version=_ver(manager, obj_id),
        question="Which rollout?",
        options=options,
        recommended_option_id="opt_safe",
    )
    prop_id = created["proposal"]["proposal_id"]
    assert created["proposal"]["state"] == "open"

    # Answered without choice or summary is refused (C15).
    bad_answered = _track(
        "upsert_proposal",
        objective_id=obj_id,
        expected_version=_ver(manager, obj_id),
        proposal_id=prop_id,
        state="answered",
    )
    assert "error" in bad_answered

    # Answer via chat choice -> accepted; Objective status stays ACTIVE (A7).
    answered = _track(
        "upsert_proposal",
        objective_id=obj_id,
        expected_version=_ver(manager, obj_id),
        proposal_id=prop_id,
        state="answered",
        chosen_option_id="opt_safe",
        answer_summary="Person chose phased rollout in chat.",
    )
    assert answered["proposal"]["chosen_option_id"] == "opt_safe"
    assert manager.objective_coordinator.get_objective(obj_id).status == ObjectiveStatus.ACTIVE

    # C15: Reopening clears prior chosen_option_id and answer_summary.
    reopened = _track(
        "upsert_proposal",
        objective_id=obj_id,
        expected_version=_ver(manager, obj_id),
        proposal_id=prop_id,
        state="open",
    )
    assert reopened["proposal"]["state"] == "open"
    assert reopened["proposal"]["chosen_option_id"] is None
    assert reopened["proposal"]["answer_summary"] is None

    # Fill to MAX_OBJECTIVE_PROPOSALS = 12 all open -> 13th refused.
    for idx in range(MAX_OBJECTIVE_PROPOSALS - 1):
        res = _track(
            "upsert_proposal",
            objective_id=obj_id,
            expected_version=_ver(manager, obj_id),
            question=f"Question {idx}?",
            options=options,
        )
        assert "error" not in res

    all_open_refused = _track(
        "upsert_proposal",
        objective_id=obj_id,
        expected_version=_ver(manager, obj_id),
        question="13th open question?",
        options=options,
    )
    assert f"all {MAX_OBJECTIVE_PROPOSALS} are open" in all_open_refused["error"]

    # Withdraw the first proposal -> 13th prunes that closed proposal and reports pruned_proposal_id.
    withdrawn = _track(
        "upsert_proposal",
        objective_id=obj_id,
        expected_version=_ver(manager, obj_id),
        proposal_id=prop_id,
        state="withdrawn",
        answer_summary="Superseded",
    )
    assert withdrawn["proposal"]["state"] == "withdrawn"

    thirteenth = _track(
        "upsert_proposal",
        objective_id=obj_id,
        expected_version=_ver(manager, obj_id),
        question="Fresh 13th question?",
        options=options,
    )
    assert thirteenth["pruned_proposal_id"] == prop_id
    stored_props = manager.objective_coordinator.get_objective(obj_id).proposals
    assert len(stored_props) == MAX_OBJECTIVE_PROPOSALS
    assert all(p.proposal_id != prop_id for p in stored_props)


def test_c01_c02_plan_step_dates_running_update_actual_start_retry_and_restart(tmp_path: Path) -> None:
    manager = _task_manager(tmp_path)
    _add_person_task(manager, "task_root", "alice")
    set_agent_ref(_FakeAgent(manager))

    created = _create_obj("Staged Plan Objective", creation_mode="promote_task")
    obj_id = created["objective_id"]
    plan_id = created["plan_id"]

    # Pre-activation plan_item dates and actual start/end via update_execution_plan_step.
    step_item = tool_json(
        update_execution_plan_step(
            title="Draft design",
            rationale="Set scope first",
            step_id="draft_step",
            status="planned",
            expected_start="2027-01-10",
            expected_end="2027-01-20",
        )
    )
    assert step_item["step"]["expected_start"] == "2027-01-10"
    assert step_item["step"]["started_at"] is None
    assert step_item["step"]["ended_at"] is None

    # C01 pre-activation set_step_dates works and survives _sync_plan_from_task.
    pre_dates = _track(
        "set_step_dates",
        objective_id=obj_id,
        expected_version=_ver(manager, obj_id),
        step_order=0,
        expected_end="2027-01-25",
    )
    assert pre_dates["step"]["expected_end"] == "2027-01-25"
    manager.plan_coordinator._sync_plan_from_task("task_root", create=False)
    assert manager.plan_coordinator.get_plan(plan_id).plan_items[0].expected_end == "2027-01-25"

    # Transitioning directly planned -> completed via update_execution_plan_step never guesses started_at.
    completed_item = tool_json(
        update_execution_plan_step(
            title="Draft design",
            rationale="Completed directly",
            step_id="draft_step",
            status="completed",
        )
    )
    assert completed_item["step"]["started_at"] is None
    assert completed_item["step"]["ended_at"] is not None
    assert completed_item["step"]["expected_end"] == "2027-01-25"

    # Reopening a completed step clears ended_at and sets started_at on first in_progress.
    reopened_item = tool_json(
        update_execution_plan_step(
            title="Draft design",
            rationale="Need one revision",
            step_id="draft_step",
            status="in_progress",
            expected_start="",
        )
    )
    assert reopened_item["step"]["expected_start"] is None
    assert reopened_item["step"]["started_at"] is not None
    assert reopened_item["step"]["ended_at"] is None

    # Reversed dates on activate_plan_execution are refused.
    bad_activate = tool_json(
        activate_plan_execution(
            steps_json=json.dumps(
                [
                    {
                        "title": "Bad range",
                        "objective": "Fail validation",
                        "expected_start": "2027-03-10",
                        "expected_end": "2027-03-01",
                    }
                ]
            ),
            final_review=False,
        )
    )
    assert "error" in bad_activate

    # Activate runtime plan steps with expected dates (step 1 omits dates -> stays None).
    activated = tool_json(
        activate_plan_execution(
            steps_json=json.dumps(
                [
                    {
                        "title": "Collect evidence",
                        "objective": "Gather baseline metrics.",
                        "expected_start": "2027-02-01",
                        "expected_end": "2027-02-10",
                    },
                    {
                        "title": "Ship fix",
                        "objective": "Apply fix and verify.",
                    },
                ]
            ),
            final_review=False,
        )
    )
    assert activated["plan_execution_started"] is True

    # C02: Step 0 is queued, NOT started yet -> started_at MUST remain None!
    plan = manager.plan_coordinator.get_plan(plan_id)
    assert plan is not None
    step0 = plan.plan_steps[0]
    step1 = plan.plan_steps[1]
    assert step0.expected_start == "2027-02-01"
    assert step0.expected_end == "2027-02-10"
    assert step0.started_at is None
    assert step0.ended_at is None
    assert step1.expected_start is None
    assert step1.expected_end is None

    # C01: Change expected_end while step 0 is active/running without touching status or execution.
    step0_task_id = step0.current_step_task_id
    assert step0_task_id is not None
    updated_dates = _track(
        "set_step_dates",
        objective_id=obj_id,
        expected_version=_ver(manager, obj_id),
        step_order=0,
        expected_end="2027-02-20",
    )
    assert updated_dates["step"]["step_id"] == step0.step_id
    assert updated_dates["step"]["expected_end"] == "2027-02-20"
    assert len(updated_dates["steps"]) == 2

    # Update step 1 by step_id returned in steps, and verify step 0 status/task unchanged.
    step1_updated = _track(
        "set_step_dates",
        objective_id=obj_id,
        expected_version=_ver(manager, obj_id),
        step_id=updated_dates["steps"][1]["step_id"],
        expected_start="2027-02-21",
        expected_end="2027-03-01",
    )
    assert step1_updated["step"]["expected_start"] == "2027-02-21"
    plan_after_dates = manager.plan_coordinator.get_plan(plan_id)
    assert plan_after_dates.plan_steps[0].status == ExecutionPlanItemStatus.IN_PROGRESS
    assert plan_after_dates.plan_steps[0].current_step_task_id == step0_task_id
    assert plan_after_dates.plan_steps[0].expected_end == "2027-02-20"

    # C02: Simulate restart between queueing and actually starting step 0!
    restored = _task_manager(tmp_path)
    assert restored.runtime_snapshot_coordinator.restore_runtime_state() is not None
    assert restored.plan_coordinator.get_plan(plan_id).plan_steps[0].started_at is None

    # Now step 0's task actually starts processing at T1.
    t1 = "2027-02-01T10:00:00+00:00"
    assert restored.update_main_task_state(step0_task_id, ProgressState.IN_PROGRESS, t1)
    assert restored.plan_coordinator.get_plan(plan_id).plan_steps[0].started_at == t1

    # C02 retry: step 0 fails once and retries at T2 -> started_at stays T1, ended_at stays None!
    restored.fail_task(step0_task_id, "transient error", "2027-02-01T10:05:00+00:00")
    retry_plan = restored.plan_coordinator.get_plan(plan_id)
    retry_step0 = retry_plan.plan_steps[0]
    assert retry_step0.started_at == t1
    assert retry_step0.ended_at is None
    retry_task_id = retry_step0.current_step_task_id
    assert retry_task_id is not None and retry_task_id != step0_task_id

    t2 = "2027-02-01T10:10:00+00:00"
    assert restored.update_main_task_state(retry_task_id, ProgressState.IN_PROGRESS, t2)
    assert restored.plan_coordinator.get_plan(plan_id).plan_steps[0].started_at == t1

    # Complete retry attempt at T3 -> ended_at is recorded as T3, started_at remains T1!
    t3 = "2027-02-01T10:30:00+00:00"
    restored.get_task_info(retry_task_id).task.answer = "Baseline metrics collected."
    restored.complete_task(retry_task_id, t3)
    done_plan = restored.plan_coordinator.get_plan(plan_id)
    assert done_plan.plan_steps[0].started_at == t1
    assert done_plan.plan_steps[0].ended_at == t3
    # Step 1 is now queued but has NOT entered IN_PROGRESS yet -> started_at is None!
    assert done_plan.plan_steps[1].started_at is None


def test_c04_full_limits_keep_tool_reply_and_markdown_compact(tmp_path: Path) -> None:
    manager = _task_manager(tmp_path)
    _add_person_task(manager, "task_root", "alice")
    set_agent_ref(_FakeAgent(manager))

    dep_id = _create_obj("Dependency Objective")["objective_id"]
    obj_id = _create_obj("Maxed Objective", target_date="2027-12-31")["objective_id"]

    for idx in range(MAX_OBJECTIVE_NEEDS):
        _track(
            "upsert_need",
            objective_id=obj_id,
            expected_version=_ver(manager, obj_id),
            from_objective_id=dep_id,
            what=f"Need {idx}: " + ("x" * 100),
            needed_by="2027-06-01",
        )
    base_day = date(2027, 1, 1)
    last_reply: dict[str, Any] = {}
    for m_idx in range(MAX_OBJECTIVE_MEASUREMENTS):
        r = _track(
            "record_measurement",
            objective_id=obj_id,
            expected_version=_ver(manager, obj_id),
            name=f"Series {m_idx}",
            unit="ms",
            target=50.0,
            better_direction="lower",
            point_date=base_day.isoformat(),
            point_value=42.0,
            point_note="n" * 80,
        )
        mid = r["measurement"]["measurement_id"]
        for d_idx in range(1, MAX_OBJECTIVE_MEASUREMENT_POINTS):
            last_reply = _track(
                "record_measurement",
                objective_id=obj_id,
                expected_version=_ver(manager, obj_id),
                measurement_id=mid,
                unit="ms",
                point_date=(base_day + timedelta(days=d_idx)).isoformat(),
                point_value=42.0 + d_idx,
                point_note="n" * 80,
            )
    options = [
        {"option_id": f"opt_{i}", "label": f"Option {i}", "cost": "c" * 100, "consequence": "q" * 100}
        for i in range(4)
    ]
    for p_idx in range(MAX_OBJECTIVE_PROPOSALS):
        _track(
            "upsert_proposal",
            objective_id=obj_id,
            expected_version=_ver(manager, obj_id),
            question=f"Proposal {p_idx}?",
            options=options,
            recommended_option_id="opt_0",
        )

    assert len(json.dumps(last_reply)) < 1024
    md = manager.objective_coordinator.render_objective_markdown(obj_id)
    assert "### Needs" in md
    assert "### Measurements" in md
    assert "### Proposals" in md
    assert "(60 pts)" in md
    # Markdown summarizes each series by latest point rather than dumping all 720 points.
    assert len(md) < 12_000


def test_objective_tracking_specialist_and_cross_owner_isolation(tmp_path: Path) -> None:
    manager = _task_manager(tmp_path)
    _add_person_task(manager, "task_alice", "alice")
    set_agent_ref(_FakeAgent(manager))
    alice_obj = _create_obj("Alice Private")["objective_id"]

    # Specialist cannot call objective_tracking.
    set_agent_ref(_FakeAgent(manager, named_agent_type="CodeWritingAgent"))
    spec_res = _track(
        "set_target_date",
        objective_id=alice_obj,
        expected_version=_ver(manager, alice_obj),
        target_date="2027-06-01",
    )
    assert spec_res["manager_only"] is True

    # Another person (bob) cannot mutate alice's Objective through objective_tracking.
    set_agent_ref(_FakeAgent(manager))
    _add_person_task(manager, "task_bob", "bob", conversation_id="conv_bob")
    bob_res = _track(
        "set_target_date",
        objective_id=alice_obj,
        expected_version=_ver(manager, alice_obj),
        target_date="2027-06-01",
    )
    assert "error" in bob_res
    assert manager.objective_coordinator.get_objective(alice_obj).target_date is None


def test_c22_two_open_requests_unit_change_refuses_stale_unit_append(tmp_path: Path) -> None:
    """C22: Request A changes unit ms->s; Request B (open from before) appending 118 ms is refused."""
    manager = _task_manager(tmp_path)
    _add_person_task(manager, "task_a", "alice", conversation_id="conv_a", bind=True)
    _add_person_task(manager, "task_b", "alice", conversation_id="conv_b", bind=False)
    set_agent_ref(_FakeAgent(manager))

    obj_id = _create_obj("Latency C22", creation_mode="promote_task")["objective_id"]
    init = _track(
        "record_measurement",
        objective_id=obj_id,
        expected_version=_ver(manager, obj_id),
        name="Latency",
        unit="ms",
        point_date="2027-01-01",
        point_value=100.0,
    )
    meas_id = init["measurement"]["measurement_id"]
    ver_seen_by_both = init["version"]

    # Request A changes unit to 's' and converts 2027-01-01 to 0.1 s.
    changed = _track(
        "record_measurement",
        objective_id=obj_id,
        expected_version=ver_seen_by_both,
        measurement_id=meas_id,
        unit="s",
        change_unit=True,
        point_date="2027-01-01",
        point_value=0.1,
    )
    assert changed["measurement"]["unit"] == "s"
    # Note: measurements are bookkeeping fields, so objective_version did NOT change.
    assert changed["version"] == ver_seen_by_both

    # Request B (still open from before with the same expected_version) tries to append 118 in 'ms'.
    manager.task_state.current_in_progress_task_id = "task_b"
    bind_task("task_b")
    refused = _track(
        "record_measurement",
        objective_id=obj_id,
        expected_version=ver_seen_by_both,
        measurement_id=meas_id,
        unit="ms",
        point_date="2027-01-02",
        point_value=118.0,
    )
    assert "error" in refused
    assert "'s'" in refused["error"]
    # Stored series keeps only 0.1 s; 118 was never written.
    series = manager.objective_coordinator.get_objective(obj_id).measurements[0]
    assert series.unit == "s"
    assert [(p.date, p.value) for p in series.points] == [("2027-01-01", 0.1)]
