"""Tests for Objective tracking coordinator methods, tools, plan step dates/timing, and C01/C02/C04/C07/C22/C26."""

from __future__ import annotations

import contextlib
import json
import logging
import os
import sqlite3
import threading
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest

from custom_agents.task_manager import TaskManager
from custom_agents.task_manager_objectives import ObjectiveSaveFailed, ObjectiveTrackingRefused
from custom_messages.contracts.routing_v1 import GatewayContext, MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import (
    ExecutionPlanItemStatus,
    MessageMetaType,
    ObjectiveHorizon,
    ObjectiveNeedState,
    ObjectiveStatus,
    PlanStatus,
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
from storage.change_cases import ChangeCaseStore
from storage.change_ledger import close_request, split_measurement_point_field_key
from storage.change_ledger_schema import RequestState
from storage.config import StorageSettings, resolve_storage_settings
from storage.coordination_repository import ensure_coordination_tables, insert_claim_tx
from storage.objective_repository import ObjectiveLifecycleLockTimeout
from storage.sql_dialect import SQLITE
from storage.sqlite_connection import connect_sqlite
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

    # C27: set_target_date without the target_date key (default data_json='{}') is refused
    # and does NOT silently clear the existing target_date.
    missing_key = tool_json(
        objective_tracking(
            action="set_target_date",
            expected_version=updated["version"],
            objective_id=obj_id,
        )
    )
    assert missing_key["error_code"] == "invalid_input"
    assert manager.objective_coordinator.get_objective(obj_id).target_date == "2027-05-15"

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

    # C33: Updating a mistyped or deleted need_id without full creation fields reports
    # that the need was not found (instead of treating it as a brand-new need).
    unknown_need_update = _track(
        "upsert_need",
        objective_id=obj_a,
        expected_version=_ver(manager, obj_a),
        need_id="obj_need_nope",
        state="met",
    )
    assert "obj_need_nope" in unknown_need_update["error"]
    assert "was not found on Objective" in unknown_need_update["error"]
    assert "from_objective_id and what" in unknown_need_update["error"]
    assert len(manager.objective_coordinator.get_objective(obj_a).needs) == 1

    # C27: Creating a new need without from_objective_id or what is refused.
    missing_fields_new = _track(
        "upsert_need",
        objective_id=obj_a,
        expected_version=_ver(manager, obj_a),
        what="Missing target id",
    )
    assert "from_objective_id is required" in missing_fields_new["error"]

    # C27: State-only update by need_id keeps from_objective_id, what, and needed_by.
    state_only_met = _track(
        "upsert_need",
        objective_id=obj_a,
        expected_version=_ver(manager, obj_a),
        need_id=need_ab_id,
        state="met",
    )
    assert state_only_met["need"]["state"] == ObjectiveNeedState.MET.value
    assert state_only_met["need"]["from_objective_id"] == obj_b
    assert state_only_met["need"]["what"] == "Schema finalized"
    assert state_only_met["need"]["needed_by"] == "2027-02-01"

    # C27: Rewording a met need with a date preserves state='met' and needed_by='2027-02-01'.
    reworded = _track(
        "upsert_need",
        objective_id=obj_a,
        expected_version=_ver(manager, obj_a),
        need_id=need_ab_id,
        what="Schema v2 finalized",
    )
    assert reworded["need"]["what"] == "Schema v2 finalized"
    assert reworded["need"]["state"] == ObjectiveNeedState.MET.value
    assert reworded["need"]["needed_by"] == "2027-02-01"
    assert reworded["need"]["from_objective_id"] == obj_b

    # C27: Clearing needed_by explicitly with empty string clears only needed_by.
    cleared_date = _track(
        "upsert_need",
        objective_id=obj_a,
        expected_version=_ver(manager, obj_a),
        need_id=need_ab_id,
        needed_by="",
    )
    assert cleared_date["need"]["needed_by"] is None
    assert cleared_date["need"]["state"] == ObjectiveNeedState.MET.value
    assert cleared_date["need"]["what"] == "Schema v2 finalized"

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

    # C28 & C32: change_unit is refused while stored points exist at other dates so older points
    # and the target are never silently relabeled without conversion.
    refused_multi_pt_unit_change = _track(
        "record_measurement",
        objective_id=obj_id,
        expected_version=_ver(manager, obj_id),
        measurement_id=meas_id,
        unit="s",
        change_unit=True,
        point_date="2027-01-03",
        point_value=0.11,
    )
    assert "other dates" in refused_multi_pt_unit_change["error"]
    assert "under a different name" in refused_multi_pt_unit_change["error"]
    unchanged_series = manager.objective_coordinator.get_objective(obj_id).measurements[0]
    assert unchanged_series.unit == "ms"
    assert unchanged_series.target == 100.0
    assert [(p.date, p.value) for p in unchanged_series.points] == [
        ("2027-01-01", 120.5),
        ("2027-01-02", 112.0),
    ]

    # C32: Following the advice with the SAME name still matches the existing series and is
    # refused telling the lead to use a different name; a DIFFERENT name succeeds.
    same_name_new_unit = _track(
        "record_measurement",
        objective_id=obj_id,
        expected_version=_ver(manager, obj_id),
        name="Checkout p95",
        unit="s",
        point_date="2027-01-03",
        point_value=0.11,
    )
    assert "under a different name" in same_name_new_unit["error"]
    different_name_new_unit = _track(
        "record_measurement",
        objective_id=obj_id,
        expected_version=_ver(manager, obj_id),
        name="Checkout p95 (s)",
        unit="s",
        point_date="2027-01-03",
        point_value=0.11,
    )
    assert "error" not in different_name_new_unit
    assert different_name_new_unit["measurement"]["unit"] == "s"
    assert "error" not in _track(
        "remove_measurement",
        objective_id=obj_id,
        expected_version=_ver(manager, obj_id),
        measurement_id=different_name_new_unit["measurement"]["measurement_id"],
    )

    # C32: A previously unitless series with two points and a target can be given a missing unit
    # label via change_unit=True without deleting points, while clearing a named unit is still refused.
    unitless_1 = _track(
        "record_measurement",
        objective_id=obj_id,
        expected_version=_ver(manager, obj_id),
        name="Users",
        target=200.0,
        point_date="2027-01-01",
        point_value=100.0,
    )
    users_id = unitless_1["measurement"]["measurement_id"]
    assert "error" not in _track(
        "record_measurement",
        objective_id=obj_id,
        expected_version=_ver(manager, obj_id),
        measurement_id=users_id,
        point_date="2027-01-02",
        point_value=120.0,
    )
    refused_without_flag = _track(
        "record_measurement",
        objective_id=obj_id,
        expected_version=_ver(manager, obj_id),
        measurement_id=users_id,
        unit="users",
    )
    assert "change_unit=True" in refused_without_flag["error"]
    labeled_series = _track(
        "record_measurement",
        objective_id=obj_id,
        expected_version=_ver(manager, obj_id),
        measurement_id=users_id,
        unit="users",
        change_unit=True,
    )
    assert labeled_series["measurement"]["unit"] == "users"
    assert labeled_series["measurement"]["target"] == 200.0
    stored_users = next(
        m for m in manager.objective_coordinator.get_objective(obj_id).measurements
        if m.measurement_id == users_id
    )
    assert stored_users.unit == "users"
    assert stored_users.target == 200.0
    assert [(p.date, p.value) for p in stored_users.points] == [
        ("2027-01-01", 100.0),
        ("2027-01-02", 120.0),
    ]
    refused_clear_unit = _track(
        "record_measurement",
        objective_id=obj_id,
        expected_version=_ver(manager, obj_id),
        measurement_id=users_id,
        unit="",
        change_unit=True,
    )
    assert "other dates" in refused_clear_unit["error"]
    assert "under a different name" in refused_clear_unit["error"]
    assert "error" not in _track(
        "remove_measurement",
        objective_id=obj_id,
        expected_version=_ver(manager, obj_id),
        measurement_id=users_id,
    )

    # On a single-point series with a target, change_unit replacing that same date still
    # refuses unless the converted target (or clear) is also passed (C28).
    single_series = _track(
        "record_measurement",
        objective_id=obj_id,
        expected_version=_ver(manager, obj_id),
        name="Single point latency",
        unit="ms",
        target=100.0,
        better_direction="lower",
        point_date="2027-01-01",
        point_value=120.5,
    )
    single_id = single_series["measurement"]["measurement_id"]

    refused_unconverted_target = _track(
        "record_measurement",
        objective_id=obj_id,
        expected_version=_ver(manager, obj_id),
        measurement_id=single_id,
        unit="s",
        change_unit=True,
        point_date="2027-01-01",
        point_value=0.1205,
    )
    assert "target" in refused_unconverted_target["error"].lower()
    single_after_refusal = next(
        m for m in manager.objective_coordinator.get_objective(obj_id).measurements
        if m.measurement_id == single_id
    )
    assert single_after_refusal.unit == "ms"
    assert single_after_refusal.target == 100.0
    assert [(p.date, p.value) for p in single_after_refusal.points] == [("2027-01-01", 120.5)]

    # Passing the converted target and replacing the sole point succeeds and updates unit, target, and value.
    unit_changed = _track(
        "record_measurement",
        objective_id=obj_id,
        expected_version=_ver(manager, obj_id),
        measurement_id=single_id,
        unit="s",
        change_unit=True,
        target=0.1,
        point_date="2027-01-01",
        point_value=0.1205,
    )
    assert unit_changed["measurement"]["unit"] == "s"
    assert unit_changed["measurement"]["target"] == 0.1
    converted_series = next(
        m for m in manager.objective_coordinator.get_objective(obj_id).measurements
        if m.measurement_id == single_id
    )
    assert [(p.date, p.value) for p in converted_series.points] == [("2027-01-01", 0.1205)]

    # C22: Trying to append in 'ms' or omitting unit is refused naming 's', so 118 ms is never stored as 118 s.
    wrong_unit = _track(
        "record_measurement",
        objective_id=obj_id,
        expected_version=_ver(manager, obj_id),
        measurement_id=single_id,
        unit="ms",
        point_date="2027-01-02",
        point_value=118.0,
    )
    assert "'s'" in wrong_unit["error"]

    missing_unit = _track(
        "record_measurement",
        objective_id=obj_id,
        expected_version=_ver(manager, obj_id),
        measurement_id=single_id,
        point_date="2027-01-02",
        point_value=0.118,
    )
    assert "'s'" in missing_unit["error"]

    # Stored series has only the single converted point (118 was never stored).
    stored_pts = next(
        m for m in manager.objective_coordinator.get_objective(obj_id).measurements
        if m.measurement_id == single_id
    ).points
    assert [(p.date, p.value) for p in stored_pts] == [("2027-01-01", 0.1205)]

    # Passing the current unit 's' succeeds; then remove the helper series before filling to 12.
    matching_unit = _track(
        "record_measurement",
        objective_id=obj_id,
        expected_version=_ver(manager, obj_id),
        measurement_id=single_id,
        unit="s",
        point_date="2027-01-02",
        point_value=0.118,
    )
    assert matching_unit["measurement"]["point_count"] == 2
    assert "error" not in _track(
        "remove_measurement",
        objective_id=obj_id,
        expected_version=_ver(manager, obj_id),
        measurement_id=single_id,
    )

    # Fill primary series ('ms') to 60 points, then verify 61st newer point thins oldest and an older-than-window date is refused.
    base_day = date(2027, 1, 3)
    for offset in range(MAX_OBJECTIVE_MEASUREMENT_POINTS - 2):
        day_str = (base_day + timedelta(days=offset)).isoformat()
        res = _track(
            "record_measurement",
            objective_id=obj_id,
            expected_version=_ver(manager, obj_id),
            measurement_id=meas_id,
            unit="ms",
            point_date=day_str,
            point_value=round(110.0 + offset * 0.5, 4),
        )
        assert res["points_thinned"] == 0

    assert len(manager.objective_coordinator.get_objective(obj_id).measurements[0].points) == 60

    thinned = _track(
        "record_measurement",
        objective_id=obj_id,
        expected_version=_ver(manager, obj_id),
        measurement_id=meas_id,
        unit="ms",
        point_date="2027-06-01",
        point_value=95.0,
    )
    assert thinned["points_thinned"] == 1
    assert thinned["measurement"]["point_count"] == 60
    assert "points" not in thinned["measurement"]  # C04 compact reply

    too_old = _track(
        "record_measurement",
        objective_id=obj_id,
        expected_version=_ver(manager, obj_id),
        measurement_id=meas_id,
        unit="ms",
        point_date="2026-12-01",
        point_value=200.0,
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

    # C33 consistency: updating an unknown proposal_id without question/options reports not found.
    missing_prop = _track(
        "upsert_proposal",
        objective_id=obj_id,
        expected_version=_ver(manager, obj_id),
        proposal_id="obj_prop_nope",
        state="answered",
    )
    assert "obj_prop_nope" in missing_prop["error"]
    assert "was not found on Objective" in missing_prop["error"]
    assert "question and options" in missing_prop["error"]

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
    # F10: objectives(action='get') and update_progress return compact measurement
    # summaries instead of dumping all 12*60 points (~95 KB+ of measurement points),
    # and get(measurement=...) returns the full points of one named series on request.
    raw_full_measurements_size = len(
        json.dumps(
            [
                m.model_dump(mode="json")
                for m in manager.objective_coordinator.get_objective(obj_id).measurements
            ],
            default=str,
        )
    )
    assert raw_full_measurements_size > 80_000

    get_reply = tool_json(objectives(action="get", objective_id=obj_id))
    assert len(json.dumps(get_reply["objective"]["measurements"])) < 5_000
    assert len(json.dumps(get_reply)) < raw_full_measurements_size
    assert len(get_reply["objective"]["measurements"]) == MAX_OBJECTIVE_MEASUREMENTS
    assert all(
        "points" not in m and m["point_count"] == MAX_OBJECTIVE_MEASUREMENT_POINTS
        for m in get_reply["objective"]["measurements"]
    )

    prog_reply = tool_json(
        objectives(
            action="update_progress",
            objective_id=obj_id,
            expected_version=_ver(manager, obj_id),
            progress_summary="All 12 series active.",
        )
    )
    assert len(json.dumps(prog_reply["objective"]["measurements"])) < 5_000
    assert len(json.dumps(prog_reply)) < raw_full_measurements_size
    assert all("points" not in m for m in prog_reply["objective"]["measurements"])

    one_series = tool_json(objectives(action="get", objective_id=obj_id, measurement="Series 0"))
    assert one_series["measurement_points"]["name"] == "Series 0"
    assert len(one_series["measurement_points"]["points"]) == MAX_OBJECTIVE_MEASUREMENT_POINTS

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


def test_c29_pre_upgrade_plan_item_edit_never_invents_start_or_end_time(tmp_path: Path) -> None:
    """C29: Editing a pre-upgrade plan item without changing its status keeps missing times as None."""
    manager = _task_manager(tmp_path)
    _add_person_task(manager, "task_root", "alice")
    set_agent_ref(_FakeAgent(manager))

    _create_obj("Pre-upgrade Plan Objective", creation_mode="promote_task")

    # Seed a completed item and an in_progress item, then clear their timestamps as pre-upgrade records have.
    tool_json(
        update_execution_plan_step(
            title="Legacy done step",
            rationale="Finished before upgrade",
            step_id="legacy_done",
            status="completed",
        )
    )
    tool_json(
        update_execution_plan_step(
            title="Legacy active step",
            rationale="Started before upgrade",
            step_id="legacy_active",
            status="in_progress",
        )
    )
    task_info = manager.get_task_info("task_root")
    assert task_info is not None and task_info.task.execution_digest is not None
    for item in task_info.task.execution_digest.plan_items:
        item.started_at = None
        item.ended_at = None
    # Simulate a real pre-upgrade plan where the plan store also predates started_at/ended_at.
    plan_id = manager.plan_coordinator.get_task_plan_id("task_root")
    assert plan_id is not None
    stored_plan = manager.plan_coordinator.get_plan(plan_id)
    assert stored_plan is not None
    for p_item in stored_plan.plan_items:
        p_item.started_at = None
        p_item.ended_at = None
    manager.plan_coordinator.plan_repository.save_plan(stored_plan)

    # Correcting the title of a pre-upgrade completed item without changing status keeps ended_at=None.
    done_edited = tool_json(
        update_execution_plan_step(
            title="Legacy done step (corrected title)",
            rationale="Clarified wording",
            step_id="legacy_done",
            status="completed",
        )
    )
    assert done_edited["step"]["started_at"] is None
    assert done_edited["step"]["ended_at"] is None

    # Correcting the title of a pre-upgrade in_progress item without changing status keeps started_at=None.
    active_edited = tool_json(
        update_execution_plan_step(
            title="Legacy active step (corrected title)",
            rationale="Clarified wording",
            step_id="legacy_active",
            status="in_progress",
        )
    )
    assert active_edited["step"]["started_at"] is None
    assert active_edited["step"]["ended_at"] is None

    # Finishing that pre-upgrade in_progress item records ended_at now while keeping started_at=None.
    active_finished = tool_json(
        update_execution_plan_step(
            title="Legacy active step (corrected title)",
            rationale="Now finished",
            step_id="legacy_active",
            status="completed",
        )
    )
    assert active_finished["step"]["started_at"] is None
    assert active_finished["step"]["ended_at"] is not None


def test_c30_unreadable_record_wraps_in_save_failed_and_lock_timeout_returns_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C30: ValidationError from a corrupt stored Objective still becomes ObjectiveSaveFailed; lock timeouts return a clean tool failure."""
    manager = _task_manager(tmp_path)
    _add_person_task(manager, "task_root", "alice")
    set_agent_ref(_FakeAgent(manager))

    obj_a = _create_obj("Objective A")["objective_id"]
    obj_b = _create_obj("Objective B")["objective_id"]

    # Simulate a lock timeout on needs_graph -> objective_tracking catches it and returns a retryable failure.
    @contextlib.contextmanager
    def _timed_out_lock(*_args: Any, **_kwargs: Any):
        raise ObjectiveLifecycleLockTimeout("needs_graph lock timed out")
        yield  # pragma: no cover

    monkeypatch.setattr(
        manager.objective_repository, "objective_lifecycle_lock", _timed_out_lock
    )
    timeout_res = _track(
        "upsert_need",
        objective_id=obj_a,
        expected_version=_ver(manager, obj_a),
        from_objective_id=obj_b,
        what="Wait for lock",
    )
    assert timeout_res["error_code"] == "lock_timeout"
    assert timeout_res["retryable"] is True
    assert "in progress" in timeout_res["error"].lower()
    assert "try again" in timeout_res["error"].lower()

    # Corrupt the stored Objective record with an unknown priority value (Pydantic ValidationError on read).
    with sqlite3.connect(manager.db_path) as conn:
        row = conn.execute(
            "SELECT objective_data FROM objectives WHERE objective_id = ?", (obj_a,)
        ).fetchone()
        assert row is not None
        raw_obj = json.loads(row[0])
        raw_obj["priority"] = "unknown_future_priority"
        conn.execute(
            "UPDATE objectives SET objective_data = ? WHERE objective_id = ?",
            (json.dumps(raw_obj), obj_a),
        )
        conn.commit()

    # change_objective(step=...) must catch ObjectiveSaveFailed, log, and return None (never raise ValidationError).
    bookkeeping_result = manager.objective_coordinator.change_objective(
        obj_a,
        lambda stored: True,
        step="test_bookkeeping_step",
    )
    assert bookkeeping_result is None

    # Without step=..., change_objective raises ObjectiveSaveFailed (not raw ValidationError).
    with pytest.raises(ObjectiveSaveFailed):
        manager.objective_coordinator.change_objective(obj_a, lambda stored: True)


def test_c31_set_step_dates_refuses_closed_objective(tmp_path: Path) -> None:
    """C31: set_step_dates refuses closed (satisfied) Objectives like the other tracking actions."""
    manager = _task_manager(tmp_path)
    _add_person_task(manager, "task_root", "alice")
    set_agent_ref(_FakeAgent(manager))

    created = _create_obj("Closed Plan Objective", creation_mode="promote_task")
    obj_id = created["objective_id"]
    plan_id = created["plan_id"]
    tool_json(
        update_execution_plan_step(
            title="Deliver report",
            rationale="Only step",
            step_id="step_deliver",
            status="completed",
            expected_end="2027-02-01",
        )
    )
    closed = tool_json(
        objectives(
            action="update_status",
            objective_id=obj_id,
            status="satisfied",
            summary="Done",
            expected_version=_ver(manager, obj_id),
        )
    )
    assert closed["objective"]["status"] == "satisfied"

    refused = _track(
        "set_step_dates",
        objective_id=obj_id,
        expected_version=_ver(manager, obj_id),
        step_id="step_deliver",
        expected_end="2027-03-01",
    )
    assert "is satisfied and cannot update tracking fields" in refused["error"]
    plan = manager.plan_coordinator.get_plan(plan_id)
    assert plan is not None
    assert plan.plan_items[0].expected_end == "2027-02-01"


def _approve_use_change(
    manager: TaskManager,
    *,
    case_id: str,
    task_id: str,
    person_id: str = "alice",
) -> None:
    """Open and approve a change-conflict case with ``use_change`` through the real ChangeCaseStore."""
    cases = ChangeCaseStore(manager._storage_settings)
    now = datetime.now(timezone.utc)
    review_req_id = f"rev_{uuid4().hex[:10]}"
    opened = cases.open_review(
        team_id="team_1",
        case_id=case_id,
        review_request_id=review_req_id,
        question="Use the planned change?",
        expires_at=now + timedelta(days=2),
        task_id=task_id,
        requester_agent_id="manager_agent",
        requester_agent_type="TeamArchitect",
        now=now,
    )
    assert opened is not None
    decided = cases.record_decision(
        team_id="team_1",
        review_request_id=review_req_id,
        choice="use_change",
        decided_by=person_id,
        note="Approved in test",
        now=now,
    )
    assert decided is not None


def _request_id_for_task(manager: TaskManager, task_id: str, person_id: str = "alice") -> str:
    req_id = ChangeCaseStore(manager._storage_settings).find_request_id_for_root_task(
        "team_1", task_id, person_id
    )
    assert req_id
    return req_id


def test_f1_set_step_dates_plan_items_survives_restart_and_failed_save_leaves_digest_untouched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F1: pre-activation plan_items step dates survive restart and failed saves never mutate live digests."""
    manager = _task_manager(tmp_path)
    _add_person_task(manager, "task_root", "alice")
    set_agent_ref(_FakeAgent(manager))

    created = _create_obj("Pre-Activation Plan Objective", creation_mode="promote_task")
    obj_id = created["objective_id"]
    plan_id = created["plan_id"]

    tool_json(
        update_execution_plan_step(
            title="Draft rollout",
            rationale="Set schedule before activation",
            step_id="step_pre_1",
            status="planned",
            expected_start="2027-01-10",
            expected_end="2027-01-20",
        )
    )

    updated = _track(
        "set_step_dates",
        objective_id=obj_id,
        expected_version=_ver(manager, obj_id),
        step_id="step_pre_1",
        expected_end="2027-03-31",
    )
    assert "error" not in updated
    assert updated["step"]["expected_end"] == "2027-03-31"
    assert updated["step"]["updated_at"]

    # Restart before any other task snapshot save: restored digest and synced plan must keep 2027-03-31.
    restarted = _task_manager(tmp_path)
    assert restarted.runtime_snapshot_coordinator.restore_runtime_state() is not None
    restored_info = restarted.get_task_info("task_root")
    assert restored_info is not None and restored_info.task.execution_digest is not None
    assert restored_info.task.execution_digest.plan_items[0].expected_end == "2027-03-31"

    assert restarted.update_main_task_state(
        "task_root", ProgressState.IN_PROGRESS, "2027-01-11T09:00:00+00:00"
    )
    restarted.plan_coordinator._sync_plan_from_task("task_root", create=False)
    restored_plan = restarted.plan_coordinator.get_plan(plan_id)
    assert restored_plan is not None
    assert restored_plan.plan_items[0].expected_end == "2027-03-31"

    # Failed task state save (persist_task_history) in objective_tracking(set_step_dates)
    # must NOT mutate the live task digest, plan store, or Objective event/ledger (F1, C47).
    set_agent_ref(_FakeAgent(restarted))
    bind_task("task_root")
    restarted.task_state.current_in_progress_task_id = "task_root"

    def _persisted_snapshot_end() -> str | None:
        from custom_messages.contracts.runtime_snapshot_v3 import decode_runtime_snapshot

        rows = restarted.runtime_snapshot_coordinator.runtime_state_store.load_task_runtime_by_owner(
            restarted.identity.owner_agent_id
        )
        for row in rows:
            snap = decode_runtime_snapshot(row.runtime_state_json)
            for item in snap.tasks:
                if item.task_id == "task_root" and item.task.execution_digest is not None:
                    for p_item in item.task.execution_digest.plan_items:
                        if p_item.step_id == "step_pre_1":
                            return p_item.expected_end
        return None

    real_persist_history = restarted.runtime_snapshot_coordinator.persist_task_history
    persist_calls = {"count": 0, "fail_remaining": 1}

    def _flaky_persist_history(*args: Any, **kwargs: Any) -> bool:
        persist_calls["count"] += 1
        if persist_calls["fail_remaining"] > 0:
            persist_calls["fail_remaining"] -= 1
            raise sqlite3.OperationalError("database is locked during task snapshot save")
        return real_persist_history(*args, **kwargs)

    monkeypatch.setattr(
        restarted.runtime_snapshot_coordinator, "persist_task_history", _flaky_persist_history
    )
    first_try = _track(
        "set_step_dates",
        objective_id=obj_id,
        expected_version=_ver(restarted, obj_id),
        step_id="step_pre_1",
        expected_end="2027-04-10",
    )
    assert first_try["error_code"] == "save_failed"
    assert first_try["retryable"] is True
    assert persist_calls["count"] == 1
    assert restored_info.task.execution_digest.plan_items[0].expected_end == "2027-03-31"
    assert restarted.plan_coordinator.get_plan(plan_id).plan_items[0].expected_end == "2027-03-31"
    assert _persisted_snapshot_end() == "2027-03-31"

    # C47: Identical retry after transient sqlite3.OperationalError succeeds and persists
    # both the task snapshot and the synced plan.
    retry_ok = _track(
        "set_step_dates",
        objective_id=obj_id,
        expected_version=_ver(restarted, obj_id),
        step_id="step_pre_1",
        expected_end="2027-04-10",
    )
    assert "error" not in retry_ok
    assert retry_ok["step"]["expected_end"] == "2027-04-10"
    assert persist_calls["count"] == 2
    assert _persisted_snapshot_end() == "2027-04-10"
    assert restarted.plan_coordinator.get_plan(plan_id).plan_items[0].expected_end == "2027-04-10"

    # Identical retry with expected_step_updated_at also succeeds cleanly because the
    # failed first attempt did not advance the step timestamp.
    persist_calls["fail_remaining"] = 1
    pre_ts = restarted.get_task_info("task_root").task.execution_digest.plan_items[0].updated_at
    first_ts_try = _track(
        "set_step_dates",
        objective_id=obj_id,
        expected_version=_ver(restarted, obj_id),
        step_id="step_pre_1",
        expected_end="2027-04-15",
        expected_step_updated_at=pre_ts,
    )
    assert first_ts_try["error_code"] == "save_failed"
    assert first_ts_try["retryable"] is True
    assert _persisted_snapshot_end() == "2027-04-10"

    identical_ts_retry = _track(
        "set_step_dates",
        objective_id=obj_id,
        expected_version=_ver(restarted, obj_id),
        step_id="step_pre_1",
        expected_end="2027-04-15",
        expected_step_updated_at=pre_ts,
    )
    assert "error" not in identical_ts_retry
    assert identical_ts_retry["step"]["expected_end"] == "2027-04-15"
    assert _persisted_snapshot_end() == "2027-04-15"
    monkeypatch.undo()

    restarted_after_retry = _task_manager(tmp_path)
    assert restarted_after_retry.runtime_snapshot_coordinator.restore_runtime_state() is not None
    assert (
        restarted_after_retry.get_task_info("task_root").task.execution_digest.plan_items[0].expected_end
        == "2027-04-15"
    )
    restarted_after_retry.plan_coordinator._sync_plan_from_task("task_root", create=False)
    assert (
        restarted_after_retry.plan_coordinator.get_plan(plan_id).plan_items[0].expected_end
        == "2027-04-15"
    )

    # Crash between the two writes (task snapshot saved 2027-04-25 via upsert_execution_plan_item,
    # plan store sync failed and still holds 2027-04-15): restart without retry restores the task
    # and _reconcile_restored_plans copies 2027-04-25 into the plan store.
    set_agent_ref(_FakeAgent(restarted_after_retry))
    bind_task("task_root")
    restarted_after_retry.task_state.current_in_progress_task_id = "task_root"

    def _boom_save_plan(*_args: Any, **_kwargs: Any) -> Any:
        raise sqlite3.OperationalError("simulated crash during plan sync")

    monkeypatch.setattr(
        restarted_after_retry.plan_coordinator.plan_repository,
        "save_plan",
        _boom_save_plan,
    )
    synced_fail_call = _track(
        "set_step_dates",
        objective_id=obj_id,
        expected_version=_ver(restarted_after_retry, obj_id),
        step_id="step_pre_1",
        expected_end="2027-04-25",
    )
    assert "error" not in synced_fail_call
    assert synced_fail_call["step"]["expected_end"] == "2027-04-25"
    # Confirm durable disagreement on disk before restart: task snapshot has 2027-04-25, plan has 2027-04-15.
    assert (
        restarted_after_retry.plan_coordinator.get_plan(plan_id).plan_items[0].expected_end
        == "2027-04-15"
    )
    monkeypatch.undo()

    # Restart immediately without retrying set_step_dates: task state heals the plan store on startup.
    restarted_after_crash = _task_manager(tmp_path)
    assert restarted_after_crash.runtime_snapshot_coordinator.restore_runtime_state() is not None
    assert (
        restarted_after_crash.get_task_info("task_root").task.execution_digest.plan_items[0].expected_end
        == "2027-04-25"
    )
    assert (
        restarted_after_crash.plan_coordinator.get_plan(plan_id).plan_items[0].expected_end
        == "2027-04-25"
    )
    restarted_after_crash.plan_coordinator._sync_plan_from_task("task_root", create=False)
    assert (
        restarted_after_crash.plan_coordinator.get_plan(plan_id).plan_items[0].expected_end
        == "2027-04-25"
    )

    # A subsequent update_execution_plan_step advances updated_at and takes effect cleanly.
    set_agent_ref(_FakeAgent(restarted_after_crash))
    bind_task("task_root")
    restarted_after_crash.task_state.current_in_progress_task_id = "task_root"
    tool_json(
        update_execution_plan_step(
            title="Draft rollout",
            rationale="Move target out after review",
            step_id="step_pre_1",
            status="planned",
            expected_end="2027-05-05",
        )
    )
    assert (
        restarted_after_crash.plan_coordinator.get_plan(plan_id).plan_items[0].expected_end
        == "2027-05-05"
    )
    restarted_final = _task_manager(tmp_path)
    assert restarted_final.runtime_snapshot_coordinator.restore_runtime_state() is not None
    assert (
        restarted_final.get_task_info("task_root").task.execution_digest.plan_items[0].expected_end
        == "2027-05-05"
    )
    assert (
        restarted_final.plan_coordinator.get_plan(plan_id).plan_items[0].expected_end
        == "2027-05-05"
    )

    # Activated plan: failed save_plan_in_tx rolls back cleanly without touching any task.
    act_dir = tmp_path / "activated_failed_save"
    act_mgr = _task_manager(act_dir)
    _add_person_task(act_mgr, "task_act", "alice")
    set_agent_ref(_FakeAgent(act_mgr))
    act_created = _create_obj("Activated Failed Save", creation_mode="promote_task")
    act_obj_id = act_created["objective_id"]
    act_plan_id = act_created["plan_id"]
    act_plan = act_mgr.plan_coordinator.activate_plan_execution(
        "task_act",
        steps=[{"title": "Step 0", "objective": "Do step 0", "expected_end": "2027-06-01"}],
        final_review=False,
    )
    assert act_plan is not None
    act_step_id = act_plan.plan_steps[0].step_id
    import storage.objective_repository as _obj_repo_mod

    def _boom_save_plan_in_tx(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("disk full during activated plan save")

    monkeypatch.setattr(_obj_repo_mod, "save_plan_in_tx", _boom_save_plan_in_tx)
    act_failed = _track(
        "set_step_dates",
        objective_id=act_obj_id,
        expected_version=_ver(act_mgr, act_obj_id),
        step_id=act_step_id,
        expected_end="2027-08-01",
    )
    assert act_failed["error_code"] == "save_failed"
    assert act_failed["retryable"] is True
    assert act_mgr.plan_coordinator.get_plan(act_plan_id).plan_steps[0].expected_end == "2027-06-01"
    monkeypatch.undo()


def test_f2_set_step_dates_enforces_stopped_request_claims_conflicts_step_timestamp_and_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F2: set_step_dates uses writer, ledger per step, request-open, claims, step timestamp, and lifecycle lock."""
    manager = _task_manager(tmp_path)
    _add_person_task(manager, "task_a", "alice", conversation_id="conv_a", bind=True)
    set_agent_ref(_FakeAgent(manager))

    created = _create_obj("Guarded Plan Objective", creation_mode="promote_task")
    obj_id = created["objective_id"]
    plan_id = created["plan_id"]
    tool_json(
        update_execution_plan_step(
            title="Step zero",
            rationale="First milestone",
            step_id="step_0",
            status="planned",
            expected_start="2027-02-01",
            expected_end="2027-02-15",
        )
    )
    tool_json(
        update_execution_plan_step(
            title="Step one",
            rationale="Second milestone",
            step_id="step_1",
            status="planned",
            expected_start="2027-02-16",
            expected_end="2027-02-28",
        )
    )

    # Open a second concurrent request B while holding the same Objective version.
    _add_person_task(manager, "task_b", "alice", conversation_id="conv_b", bind=False)
    shared_version = _ver(manager, obj_id)

    # 1. Request A updates step_0 -> succeeds, records per-step change_ledger entry and Objective event.
    manager.task_state.current_in_progress_task_id = "task_a"
    bind_task("task_a")
    res_a = _track(
        "set_step_dates",
        objective_id=obj_id,
        expected_version=shared_version,
        step_id="step_0",
        expected_end="2027-03-10",
    )
    assert "error" not in res_a
    assert res_a["step"]["expected_end"] == "2027-03-10"
    step0_ts_after_a = res_a["step"]["updated_at"]

    with sqlite3.connect(manager.db_path) as conn:
        ledger_rows = conn.execute(
            "SELECT change_type, changed_fields FROM change_ledger "
            "WHERE record_kind = 'objective' AND record_key = ? ORDER BY position",
            (obj_id,),
        ).fetchall()
    assert any(
        row[0] == "change" and json.loads(row[1]) == [f"plan_steps:{plan_id}:step_0"]
        for row in ledger_rows
    )
    obj_after_a = manager.objective_coordinator.get_objective(obj_id)
    assert obj_after_a is not None
    assert any(
        ev.details.get("tracking_action") == "set_step_dates"
        and ev.details.get("step_id") == "step_0"
        and ev.details.get("old_expected_end") == "2027-02-15"
        and ev.details.get("expected_end") == "2027-03-10"
        for ev in obj_after_a.event_log
    )

    # 2. Request B (same version) moving step_0 is refused with change_conflict, then needs_person_decision.
    manager.task_state.current_in_progress_task_id = "task_b"
    bind_task("task_b")
    conflict_b = _track(
        "set_step_dates",
        objective_id=obj_id,
        expected_version=shared_version,
        step_id="step_0",
        expected_end="2027-02-20",
    )
    assert conflict_b["error_code"] == "change_conflict"
    assert manager.plan_coordinator.get_plan(plan_id).plan_items[0].expected_end == "2027-03-10"

    needs_dec_b = _track(
        "set_step_dates",
        objective_id=obj_id,
        expected_version=shared_version,
        step_id="step_0",
        expected_end="2027-02-20",
    )
    assert needs_dec_b["error_code"] == "needs_person_decision"
    case_id = needs_dec_b["case_id"]
    assert case_id

    # 3. After seeing A's change, Request B CAN update a DIFFERENT step (step_1) without conflict.
    diff_step_b = _track(
        "set_step_dates",
        objective_id=obj_id,
        expected_version=shared_version,
        step_id="step_1",
        expected_end="2027-03-20",
    )
    assert "error" not in diff_step_b
    assert diff_step_b["step"]["expected_end"] == "2027-03-20"

    # 4. Person approves use_change for Request B's step_0 edit -> identical retry succeeds.
    _approve_use_change(manager, case_id=case_id, task_id="task_b")
    approved_b = _track(
        "set_step_dates",
        objective_id=obj_id,
        expected_version=shared_version,
        step_id="step_0",
        expected_end="2027-02-20",
    )
    assert "error" not in approved_b
    assert approved_b["step"]["expected_end"] == "2027-02-20"
    assert manager.plan_coordinator.get_plan(plan_id).plan_items[0].expected_end == "2027-02-20"

    # 5. Stale expected_step_updated_at (from before B moved step_0) is refused with changed_since_read.
    stale_step_res = _track(
        "set_step_dates",
        objective_id=obj_id,
        expected_version=_ver(manager, obj_id),
        step_id="step_0",
        expected_end="2027-02-25",
        expected_step_updated_at=step0_ts_after_a,
    )
    assert stale_step_res["error_code"] == "changed_since_read"
    assert manager.plan_coordinator.get_plan(plan_id).plan_items[0].expected_end == "2027-02-20"

    # 6. Stopped request is refused with request_closed.
    req_b_id = _request_id_for_task(manager, "task_b")
    with connect_sqlite(manager.db_path) as conn:
        conn.begin_write()
        close_request(
            conn,
            SQLITE,
            team_id="team_1",
            request_id=req_b_id,
            person_id="alice",
            state=RequestState.STOPPED,
            now=datetime.now(timezone.utc),
        )
        conn.commit()
    stopped_res = _track(
        "set_step_dates",
        objective_id=obj_id,
        expected_version=_ver(manager, obj_id),
        step_id="step_0",
        expected_end="2027-04-01",
    )
    assert stopped_res["error_code"] == "request_closed"
    assert manager.plan_coordinator.get_plan(plan_id).plan_items[0].expected_end == "2027-02-20"

    # 7. Live coordination claim held by another request refuses set_step_dates with record_busy.
    _add_person_task(manager, "task_c", "alice", conversation_id="conv_c", bind=True)
    now_dt = datetime.now(timezone.utc)
    with connect_sqlite(manager.db_path) as conn:
        conn.begin_write()
        ensure_coordination_tables(conn, SQLITE)
        insert_claim_tx(
            conn,
            SQLITE,
            team_id="team_1",
            claim_id="claim_other_1",
            request_id="req_other_holder",
            root_task_id="task_other_holder",
            person_id="alice",
            agent_id="manager_agent",
            task_id="task_other_holder",
            reason="Editing objective plan",
            resources=(f"record:objective:{obj_id}",),
            created_at=now_dt,
            ends_at=now_dt + timedelta(minutes=10),
        )
        conn.commit()
    busy_res = _track(
        "set_step_dates",
        objective_id=obj_id,
        expected_version=_ver(manager, obj_id),
        step_id="step_0",
        expected_end="2027-04-05",
    )
    assert busy_res["error_code"] == "record_busy"

    # Release the claim, then verify lifecycle lock acquisition and abandoned plan refusal.
    with connect_sqlite(manager.db_path) as conn:
        conn.begin_write()
        conn.execute("UPDATE work_claims SET state = 'ended' WHERE claim_id = 'claim_other_1'")
        conn.commit()

    seen_locks: list[tuple[str, str]] = []
    real_lock = manager.objective_repository.objective_lifecycle_lock

    @contextlib.contextmanager
    def _recording_lock(team_id: str, lock_obj_id: str, **kwargs: Any):
        seen_locks.append((team_id, lock_obj_id))
        with real_lock(team_id, lock_obj_id, **kwargs):
            yield

    monkeypatch.setattr(manager.objective_repository, "objective_lifecycle_lock", _recording_lock)
    locked_ok = _track(
        "set_step_dates",
        objective_id=obj_id,
        expected_version=_ver(manager, obj_id),
        step_id="step_1",
        expected_end="2027-03-22",
        expected_step_updated_at=diff_step_b["step"]["updated_at"],
    )
    assert "error" not in locked_ok
    assert ("team_1", obj_id) in seen_locks

    abandoned_plan = manager.plan_coordinator.get_plan(plan_id)
    assert abandoned_plan is not None
    abandoned_plan.status = PlanStatus.ABANDONED
    manager.plan_repository.save_plan(abandoned_plan)
    abandoned_refused = _track(
        "set_step_dates",
        objective_id=obj_id,
        expected_version=_ver(manager, obj_id),
        step_id="step_0",
        expected_end="2027-05-01",
    )
    assert "abandoned" in abandoned_refused["error"].lower()
    assert manager.plan_coordinator.get_plan(plan_id).status == PlanStatus.ABANDONED


def test_f3_use_change_approval_applies_with_generated_need_proposal_and_option_ids(
    tmp_path: Path,
) -> None:
    """F3: identical retries after person use_change approval succeed when need/proposal/option IDs are omitted."""
    manager = _task_manager(tmp_path)
    _add_person_task(manager, "task_a", "alice", conversation_id="conv_a", bind=True)
    set_agent_ref(_FakeAgent(manager))

    main_id = _create_obj("Main Approval Objective")["objective_id"]
    dep_a_id = _create_obj("Dep A")["objective_id"]
    dep_b_id = _create_obj("Dep B")["objective_id"]

    # Create a baseline proposal so we can also test replacing its options without option_id.
    seed_prop = _track(
        "upsert_proposal",
        objective_id=main_id,
        expected_version=_ver(manager, main_id),
        question="Rollout strategy?",
        options=[{"label": "Canary"}, {"label": "Blue-green"}],
    )
    assert "error" not in seed_prop
    prop_id = seed_prop["proposal"]["proposal_id"]

    # Open concurrent Request B.
    _add_person_task(manager, "task_b", "alice", conversation_id="conv_b", bind=False)

    # --- Case 1: New need WITHOUT need_id ---
    manager.task_state.current_in_progress_task_id = "task_a"
    bind_task("task_a")
    assert "error" not in _track(
        "upsert_need",
        objective_id=main_id,
        expected_version=_ver(manager, main_id),
        from_objective_id=dep_a_id,
        what="Initial schema",
    )

    manager.task_state.current_in_progress_task_id = "task_b"
    bind_task("task_b")
    c1 = _track(
        "upsert_need",
        objective_id=main_id,
        expected_version=_ver(manager, main_id),
        from_objective_id=dep_b_id,
        what="API contract",
        needed_by="2027-04-01",
    )
    assert c1["error_code"] == "change_conflict"
    d1 = _track(
        "upsert_need",
        objective_id=main_id,
        expected_version=_ver(manager, main_id),
        from_objective_id=dep_b_id,
        what="API contract",
        needed_by="2027-04-01",
    )
    assert d1["error_code"] == "needs_person_decision"
    _approve_use_change(manager, case_id=d1["case_id"], task_id="task_b")

    applied_need = _track(
        "upsert_need",
        objective_id=main_id,
        expected_version=_ver(manager, main_id),
        from_objective_id=dep_b_id,
        what="API contract",
        needed_by="2027-04-01",
    )
    assert "error" not in applied_need
    assert applied_need["need"]["what"] == "API contract"
    stored_needs = manager.objective_coordinator.get_objective(main_id).needs
    assert len([n for n in stored_needs if n.what == "API contract"]) == 1

    # --- Case 2: Replacing options on an existing proposal WITHOUT option_id ---
    _add_person_task(manager, "task_p1", "alice", conversation_id="conv_p1", bind=False)
    _add_person_task(manager, "task_p2", "alice", conversation_id="conv_p2", bind=False)
    manager.task_state.current_in_progress_task_id = "task_p1"
    bind_task("task_p1")
    assert "error" not in _track(
        "upsert_proposal",
        objective_id=main_id,
        expected_version=_ver(manager, main_id),
        proposal_id=prop_id,
        options=[{"label": "Canary 5%"}, {"label": "Blue-green"}],
    )

    manager.task_state.current_in_progress_task_id = "task_p2"
    bind_task("task_p2")
    opts_b = [
        {"label": "Phased 10%", "cost": "2 days", "consequence": "Slower rollout"},
        {"label": "Immediate", "cost": "1 hour", "consequence": "Higher risk"},
    ]
    c2 = _track(
        "upsert_proposal",
        objective_id=main_id,
        expected_version=_ver(manager, main_id),
        proposal_id=prop_id,
        options=opts_b,
    )
    assert c2["error_code"] == "change_conflict"
    d2 = _track(
        "upsert_proposal",
        objective_id=main_id,
        expected_version=_ver(manager, main_id),
        proposal_id=prop_id,
        options=opts_b,
    )
    assert d2["error_code"] == "needs_person_decision"
    _approve_use_change(manager, case_id=d2["case_id"], task_id="task_p2")

    applied_opts = _track(
        "upsert_proposal",
        objective_id=main_id,
        expected_version=_ver(manager, main_id),
        proposal_id=prop_id,
        options=opts_b,
    )
    assert "error" not in applied_opts
    assert [o["label"] for o in applied_opts["proposal"]["options"]] == ["Phased 10%", "Immediate"]

    # --- Case 3: New proposal WITHOUT proposal_id or option_id while Objective is escalated ---
    # Open 3 un-decided conflict cases within 1 hour to trigger ESCALATION_CASES on main_id.
    for extra_idx in range(3):
        writer_tid = f"task_esc_w_{extra_idx}"
        victim_tid = f"task_esc_v_{extra_idx}"
        _add_person_task(manager, writer_tid, "alice", conversation_id=f"conv_ew_{extra_idx}", bind=False)
        _add_person_task(manager, victim_tid, "alice", conversation_id=f"conv_ev_{extra_idx}", bind=False)
        manager.task_state.current_in_progress_task_id = writer_tid
        bind_task(writer_tid)
        assert "error" not in _track(
            "set_target_date",
            objective_id=main_id,
            expected_version=_ver(manager, main_id),
            target_date=f"2027-05-0{extra_idx + 1}",
        )
        manager.task_state.current_in_progress_task_id = victim_tid
        bind_task(victim_tid)
        esc_c = _track(
            "set_target_date",
            objective_id=main_id,
            expected_version=_ver(manager, main_id),
            target_date=f"2027-07-0{extra_idx + 1}",
        )
        assert esc_c["error_code"] in {"change_conflict", "needs_person_decision"}

    # Now a brand-new proposal without proposal_id or option_id hits escalation -> needs_person_decision.
    _add_person_task(manager, "task_esc_prop", "alice", conversation_id="conv_esc_prop", bind=True)
    new_prop_opts = [{"label": "Option X"}, {"label": "Option Y"}]
    d3 = _track(
        "upsert_proposal",
        objective_id=main_id,
        expected_version=_ver(manager, main_id),
        question="Escalated vendor choice?",
        options=new_prop_opts,
    )
    assert d3["error_code"] == "needs_person_decision"
    _approve_use_change(manager, case_id=d3["case_id"], task_id="task_esc_prop")

    applied_new_prop = _track(
        "upsert_proposal",
        objective_id=main_id,
        expected_version=_ver(manager, main_id),
        question="Escalated vendor choice?",
        options=new_prop_opts,
    )
    assert "error" not in applied_new_prop
    assert applied_new_prop["proposal"]["question"] == "Escalated vendor choice?"


def test_f4_concurrent_measurement_append_refuses_after_series_removal_or_metadata_change(
    tmp_path: Path,
) -> None:
    """F4: appending a point does not skip conflict checks after series removal or unit/target change."""
    manager = _task_manager(tmp_path)
    _add_person_task(manager, "task_seed", "alice", conversation_id="conv_seed", bind=True)
    set_agent_ref(_FakeAgent(manager))

    obj_id = _create_obj("Measurement Conflict Objective")["objective_id"]
    assert "error" not in _track(
        "record_measurement",
        objective_id=obj_id,
        expected_version=_ver(manager, obj_id),
        measurement_id="m_lat",
        name="Latency",
        unit="ms",
        target=100.0,
        better_direction="lower",
        point_date="2026-04-01",
        point_value=120.0,
    )
    assert "error" not in _track(
        "record_measurement",
        objective_id=obj_id,
        expected_version=_ver(manager, obj_id),
        measurement_id="m_err",
        name="Error rate",
        unit="%",
        target=1.0,
        better_direction="lower",
        point_date="2026-04-01",
        point_value=0.8,
    )

    # Case 1: Request R1 deletes m_lat while concurrent Request R2 appends a point -> refused, never resurrected.
    _add_person_task(manager, "task_r1", "alice", conversation_id="conv_r1", bind=False)
    _add_person_task(manager, "task_r2", "alice", conversation_id="conv_r2", bind=False)
    ver = _ver(manager, obj_id)

    manager.task_state.current_in_progress_task_id = "task_r1"
    bind_task("task_r1")
    assert "error" not in _track(
        "remove_measurement",
        objective_id=obj_id,
        expected_version=ver,
        measurement_id="m_lat",
    )
    assert all(
        m.measurement_id != "m_lat"
        for m in manager.objective_coordinator.get_objective(obj_id).measurements
    )

    manager.task_state.current_in_progress_task_id = "task_r2"
    bind_task("task_r2")
    conflict_removed = _track(
        "record_measurement",
        objective_id=obj_id,
        expected_version=ver,
        measurement_id="m_lat",
        name="Latency",
        unit="ms",
        point_date="2026-04-02",
        point_value=95.0,
    )
    assert conflict_removed["error_code"] == "change_conflict"
    assert all(
        m.measurement_id != "m_lat"
        for m in manager.objective_coordinator.get_objective(obj_id).measurements
    )
    decision_removed = _track(
        "record_measurement",
        objective_id=obj_id,
        expected_version=ver,
        measurement_id="m_lat",
        name="Latency",
        unit="ms",
        point_date="2026-04-02",
        point_value=95.0,
    )
    assert decision_removed["error_code"] == "needs_person_decision"

    # Case 2: Request R3 changes m_err target while concurrent Request R4 appends a point -> refused.
    _add_person_task(manager, "task_r3", "alice", conversation_id="conv_r3", bind=False)
    _add_person_task(manager, "task_r4", "alice", conversation_id="conv_r4", bind=False)
    ver2 = _ver(manager, obj_id)

    manager.task_state.current_in_progress_task_id = "task_r3"
    bind_task("task_r3")
    assert "error" not in _track(
        "record_measurement",
        objective_id=obj_id,
        expected_version=ver2,
        measurement_id="m_err",
        target=0.5,
    )

    manager.task_state.current_in_progress_task_id = "task_r4"
    bind_task("task_r4")
    conflict_meta = _track(
        "record_measurement",
        objective_id=obj_id,
        expected_version=ver2,
        measurement_id="m_err",
        unit="%",
        point_date="2026-04-02",
        point_value=0.7,
    )
    assert conflict_meta["error_code"] == "change_conflict"
    decision_meta = _track(
        "record_measurement",
        objective_id=obj_id,
        expected_version=ver2,
        measurement_id="m_err",
        unit="%",
        point_date="2026-04-02",
        point_value=0.7,
    )
    assert decision_meta["error_code"] == "needs_person_decision"

    # Control: two concurrent requests appending points at DIFFERENT dates still both succeed.
    _add_person_task(manager, "task_r5", "alice", conversation_id="conv_r5", bind=False)
    _add_person_task(manager, "task_r6", "alice", conversation_id="conv_r6", bind=False)
    ver3 = _ver(manager, obj_id)

    manager.task_state.current_in_progress_task_id = "task_r5"
    bind_task("task_r5")
    assert "error" not in _track(
        "record_measurement",
        objective_id=obj_id,
        expected_version=ver3,
        measurement_id="m_err",
        unit="%",
        point_date="2026-04-03",
        point_value=0.6,
    )
    manager.task_state.current_in_progress_task_id = "task_r6"
    bind_task("task_r6")
    assert "error" not in _track(
        "record_measurement",
        objective_id=obj_id,
        expected_version=ver3,
        measurement_id="m_err",
        unit="%",
        point_date="2026-04-04",
        point_value=0.4,
    )


def test_f4_c48_measurement_point_by_name_refuses_after_removal_or_rename(
    tmp_path: Path,
) -> None:
    """F4 + C48: recording a point by name alone refuses after removal (generated or explicit id) or rename."""
    manager = _task_manager(tmp_path)
    _add_person_task(manager, "task_seed", "alice", conversation_id="conv_seed", bind=True)
    set_agent_ref(_FakeAgent(manager))
    obj_id = _create_obj("Measurement Conflict Objective")["objective_id"]

    # Case 1 (C48 exact reproduction): Series created WITHOUT measurement_id; R1 removes it while
    # concurrent R2 records a point passing ONLY name -> must refuse (not recreate with target=None, direction='higher').
    created_no_id = _track(
        "record_measurement",
        objective_id=obj_id,
        expected_version=_ver(manager, obj_id),
        name="Latency",
        unit="ms",
        target=100.0,
        better_direction="lower",
        point_date="2026-04-01",
        point_value=110.0,
    )
    assert "error" not in created_no_id
    gen_lat_id = created_no_id["measurement"]["measurement_id"]
    assert gen_lat_id.startswith("obj_meas_")

    _add_person_task(manager, "task_r1", "alice", conversation_id="conv_r1", bind=False)
    _add_person_task(manager, "task_r2", "alice", conversation_id="conv_r2", bind=False)
    ver1 = _ver(manager, obj_id)

    manager.task_state.current_in_progress_task_id = "task_r1"
    bind_task("task_r1")
    assert "error" not in _track(
        "remove_measurement",
        objective_id=obj_id,
        expected_version=ver1,
        measurement_id=gen_lat_id,
    )
    assert all(
        m.name.lower() != "latency"
        for m in manager.objective_coordinator.get_objective(obj_id).measurements
    )

    manager.task_state.current_in_progress_task_id = "task_r2"
    bind_task("task_r2")
    conflict_by_name = _track(
        "record_measurement",
        objective_id=obj_id,
        expected_version=ver1,
        name="Latency",
        unit="ms",
        point_date="2026-04-02",
        point_value=92.0,
    )
    assert conflict_by_name["error_code"] == "change_conflict"
    assert all(
        m.name.lower() != "latency"
        for m in manager.objective_coordinator.get_objective(obj_id).measurements
    )
    decision_by_name = _track(
        "record_measurement",
        objective_id=obj_id,
        expected_version=ver1,
        name="Latency",
        unit="ms",
        point_date="2026-04-02",
        point_value=92.0,
    )
    assert decision_by_name["error_code"] == "needs_person_decision"
    assert all(
        m.name.lower() != "latency"
        for m in manager.objective_coordinator.get_objective(obj_id).measurements
    )

    # Verify the real decision card for the by-name measurement conflict hides internal keys and IDs.
    import threading as _threading
    from types import SimpleNamespace as _SimpleNamespace
    from assistant_gateway.access_inbox import GatewayAccessInbox as _GatewayAccessInbox
    from storage.change_cases import ChangeCaseStore as _ChangeCaseStore

    case_store = _ChangeCaseStore(manager.storage_settings)
    by_name_case = case_store.get_case("team_1", decision_by_name["case_id"])
    assert by_name_case is not None
    inbox = _GatewayAccessInbox.__new__(_GatewayAccessInbox)
    inbox._change_resolution_lock = _threading.Lock()
    inbox._claimed_change_resolutions = {}
    inbox._queued_change_resolutions = set()
    inbox._memberships = _SimpleNamespace(display_name=lambda _pid: "Alice")
    inbox._settings = _SimpleNamespace(lead_agent_type="TeamArchitect")
    by_name_card = inbox.change_review_view(by_name_case, viewer_id="alice")
    by_name_visible = "\n".join(
        [
            by_name_card["title"],
            by_name_card["summary"],
            by_name_card["reason"],
            by_name_card["target_name"],
            *by_name_card["effect"],
        ]
    )
    assert "Latency" in by_name_visible or "latency" in by_name_visible
    assert "Measurement Conflict Objective" in by_name_visible
    assert "measurement_names:" not in by_name_visible
    assert "measurements:" not in by_name_visible
    assert gen_lat_id not in by_name_visible
    assert obj_id not in by_name_visible

    # Approving use_change still allows R2's identical by-name retry to succeed (F3 + F4).
    _approve_use_change(manager, case_id=decision_by_name["case_id"], task_id="task_r2")
    approved_by_name = _track(
        "record_measurement",
        objective_id=obj_id,
        expected_version=ver1,
        name="Latency",
        unit="ms",
        point_date="2026-04-02",
        point_value=92.0,
    )
    assert "error" not in approved_by_name
    assert approved_by_name["measurement"]["name"] == "Latency"

    # Case 2 (C48): Series created WITH caller-chosen id 'm_qdepth'; R3 removes it while
    # concurrent R4 records a point passing ONLY name -> still refused on normalized name key.
    _add_person_task(manager, "task_seed_c2", "alice", conversation_id="conv_seed_c2", bind=False)
    manager.task_state.current_in_progress_task_id = "task_seed_c2"
    bind_task("task_seed_c2")
    assert "error" not in _track(
        "record_measurement",
        objective_id=obj_id,
        expected_version=_ver(manager, obj_id),
        measurement_id="m_qdepth",
        name="Queue depth",
        unit="items",
        target=10.0,
        better_direction="lower",
        point_date="2026-04-01",
        point_value=8.0,
    )
    _add_person_task(manager, "task_r3", "alice", conversation_id="conv_r3", bind=False)
    _add_person_task(manager, "task_r4", "alice", conversation_id="conv_r4", bind=False)
    ver2 = _ver(manager, obj_id)

    manager.task_state.current_in_progress_task_id = "task_r3"
    bind_task("task_r3")
    assert "error" not in _track(
        "remove_measurement",
        objective_id=obj_id,
        expected_version=ver2,
        measurement_id="m_qdepth",
    )
    manager.task_state.current_in_progress_task_id = "task_r4"
    bind_task("task_r4")
    conflict_chosen_id_by_name = _track(
        "record_measurement",
        objective_id=obj_id,
        expected_version=ver2,
        name="Queue depth",
        unit="items",
        point_date="2026-04-02",
        point_value=4.0,
    )
    assert conflict_chosen_id_by_name["error_code"] == "change_conflict"
    assert all(
        m.name.lower() != "queue depth"
        for m in manager.objective_coordinator.get_objective(obj_id).measurements
    )

    # Case 3 (C48): R5 renames 'Cache hit' -> 'L1 cache hit'; concurrent R6 records a point
    # passing ONLY old name 'Cache hit' -> refused instead of silently creating a duplicate series.
    _add_person_task(manager, "task_seed_c3", "alice", conversation_id="conv_seed_c3", bind=False)
    manager.task_state.current_in_progress_task_id = "task_seed_c3"
    bind_task("task_seed_c3")
    cache_created = _track(
        "record_measurement",
        objective_id=obj_id,
        expected_version=_ver(manager, obj_id),
        name="Cache hit",
        unit="%",
        target=95.0,
        better_direction="higher",
        point_date="2026-04-01",
        point_value=91.0,
    )
    assert "error" not in cache_created
    cache_id = cache_created["measurement"]["measurement_id"]
    _add_person_task(manager, "task_r5", "alice", conversation_id="conv_r5", bind=False)
    _add_person_task(manager, "task_r6", "alice", conversation_id="conv_r6", bind=False)
    ver3 = _ver(manager, obj_id)

    manager.task_state.current_in_progress_task_id = "task_r5"
    bind_task("task_r5")
    assert "error" not in _track(
        "record_measurement",
        objective_id=obj_id,
        expected_version=ver3,
        measurement_id=cache_id,
        name="L1 cache hit",
    )
    manager.task_state.current_in_progress_task_id = "task_r6"
    bind_task("task_r6")
    conflict_renamed_by_name = _track(
        "record_measurement",
        objective_id=obj_id,
        expected_version=ver3,
        name="Cache hit",
        unit="%",
        point_date="2026-04-02",
        point_value=93.0,
    )
    assert conflict_renamed_by_name["error_code"] == "change_conflict"
    assert all(
        m.name.lower() != "cache hit"
        for m in manager.objective_coordinator.get_objective(obj_id).measurements
    )


@pytest.fixture(
    params=[
        "sqlite",
        pytest.param("postgres", marks=[pytest.mark.live, pytest.mark.postgres]),
    ]
)
def tracking_storage_settings(tmp_path: Path, request: pytest.FixtureRequest) -> Any:
    if request.param == "sqlite":
        yield resolve_storage_settings(
            {"backend": "sqlite", "sqlite": {"path": str(tmp_path / "needs_barrier.db")}}
        )
        return
    from psycopg.conninfo import make_conninfo

    from storage.postgres_connection import connect_postgres

    dsn = os.environ.get("LIVE_TEST_POSTGRES_DSN")
    if not dsn:
        pytest.skip("Set LIVE_TEST_POSTGRES_DSN to run PostgreSQL Objective tracking lock tests.")
    schema = "objective_tracking_" + uuid4().hex
    with connect_postgres(dsn) as conn:
        conn.execute(f"CREATE SCHEMA {schema}")
    try:
        yield resolve_storage_settings(
            {
                "backend": "postgres",
                "postgres": {"dsn": make_conninfo(dsn, options=f"-csearch_path={schema}")},
            }
        )
    finally:
        with connect_postgres(dsn) as conn:
            conn.execute(f"DROP SCHEMA {schema} CASCADE")


def _manager_for_settings(settings: StorageSettings, *, agent_id: str) -> TaskManager:
    manager = TaskManager(
        db_path=settings.sqlite_path or "",
        logger=logging.getLogger(f"test.objective_tracking.{agent_id}"),
        storage_settings=settings,
    )
    manager.set_owner_identity(
        agent_id=agent_id,
        agent_name="Manager",
        team_id="team_1",
        named_agent_type="TeamArchitect",
    )
    return manager


def test_f5_concurrent_needs_barrier_prevents_cycle(
    tracking_storage_settings: StorageSettings,
) -> None:
    """F5: two concurrent writers meeting at a pre-commit barrier cannot store a cycle (SQLite & PostgreSQL)."""
    manager_a = _manager_for_settings(tracking_storage_settings, agent_id="manager_a")
    manager_b = _manager_for_settings(tracking_storage_settings, agent_id="manager_b")

    scope = manager_a.objective_coordinator.operations.durable_manager_scope_id()
    obj_a = ObjectiveRecord(
        objective_id="obj_cycle_a",
        title="Cycle A",
        desired_outcome="Outcome A",
        why="Why A",
        horizon=ObjectiveHorizon.FINITE,
        owner_agent_id=scope,
        owner_canonical_user_id="alice",
        team_id="team_1",
    )
    obj_b = ObjectiveRecord(
        objective_id="obj_cycle_b",
        title="Cycle B",
        desired_outcome="Outcome B",
        why="Why B",
        horizon=ObjectiveHorizon.FINITE,
        owner_agent_id=scope,
        owner_canonical_user_id="alice",
        team_id="team_1",
    )
    manager_a.objective_repository.insert_objective(obj_a)
    manager_a.objective_repository.insert_objective(obj_b)
    ver_a = objective_version(obj_a)
    ver_b = objective_version(obj_b)

    both_started = [threading.Event(), threading.Event()]
    barrier = threading.Barrier(2)
    barrier_met_together = threading.Event()

    def _wrap_commit(repo: Any) -> None:
        real_change = repo.change_objective

        def _guarded_change(*args: Any, **kwargs: Any) -> Any:
            both_started[0].wait(timeout=3.0)
            both_started[1].wait(timeout=3.0)
            try:
                barrier.wait(timeout=0.4)
                barrier_met_together.set()
            except threading.BrokenBarrierError:
                pass
            return real_change(*args, **kwargs)

        repo.change_objective = _guarded_change

    _wrap_commit(manager_a.objective_repository)
    _wrap_commit(manager_b.objective_repository)

    outcomes: list[tuple[str, str]] = []
    outcomes_lock = threading.Lock()

    def _run(slot: int, mgr: TaskManager, src: str, dst: str, ver: str) -> None:
        both_started[slot].set()
        try:
            res = mgr.objective_coordinator.upsert_objective_need(
                src,
                from_objective_id=dst,
                what=f"Needs {dst}",
                expected_version=ver,
            )
            with outcomes_lock:
                outcomes.append(("ok", src if res is not None else "none"))
        except ObjectiveTrackingRefused as exc:
            with outcomes_lock:
                outcomes.append(("refused", str(exc)))

    t1 = threading.Thread(
        target=_run, args=(0, manager_a, obj_a.objective_id, obj_b.objective_id, ver_a)
    )
    t2 = threading.Thread(
        target=_run, args=(1, manager_b, obj_b.objective_id, obj_a.objective_id, ver_b)
    )
    t1.start()
    t2.start()
    t1.join(timeout=15.0)
    t2.join(timeout=15.0)
    assert not t1.is_alive() and not t2.is_alive()

    # If the needs_graph lock were weakened (e.g. per-objective key), both threads would pass the
    # cycle walk concurrently, meet at the barrier, and both commit a cycle.
    assert not barrier_met_together.is_set()
    ok_outcomes = [o for o in outcomes if o[0] == "ok"]
    refused_outcomes = [o for o in outcomes if o[0] == "refused"]
    assert len(ok_outcomes) == 1
    assert len(refused_outcomes) == 1
    assert "circular" in refused_outcomes[0][1].lower()

    stored_a = manager_a.objective_coordinator.get_objective(obj_a.objective_id)
    stored_b = manager_a.objective_coordinator.get_objective(obj_b.objective_id)
    assert stored_a is not None and stored_b is not None
    assert sorted([len(stored_a.needs), len(stored_b.needs)]) == [0, 1]


def test_f6_cycle_check_fails_closed_on_read_error_and_skips_confirmed_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F6: transient read errors during cycle traversal refuse with a retryable error; missing nodes are skipped."""
    manager = _task_manager(tmp_path)
    _add_person_task(manager, "task_root", "alice")
    set_agent_ref(_FakeAgent(manager))

    obj_a = _create_obj("Chain A")["objective_id"]
    obj_b = _create_obj("Chain B")["objective_id"]
    obj_c = _create_obj("Chain C")["objective_id"]

    # Build A -> B -> C.
    assert "error" not in _track(
        "upsert_need",
        objective_id=obj_a,
        expected_version=_ver(manager, obj_a),
        from_objective_id=obj_b,
        what="Needs B",
    )
    assert "error" not in _track(
        "upsert_need",
        objective_id=obj_b,
        expected_version=_ver(manager, obj_b),
        from_objective_id=obj_c,
        what="Needs C",
    )

    # Inject a storage read failure when reading B during C -> A cycle traversal.
    real_get = manager.objective_repository.get_objective

    def _flaky_get(objective_id: str, *, owner_agent_id: str) -> Any:
        if objective_id == obj_b:
            raise sqlite3.OperationalError("database is locked")
        return real_get(objective_id, owner_agent_id=owner_agent_id)

    monkeypatch.setattr(manager.objective_repository, "get_objective", _flaky_get)
    read_err_res = _track(
        "upsert_need",
        objective_id=obj_c,
        expected_version=_ver(manager, obj_c),
        from_objective_id=obj_a,
        what="Would close cycle",
    )
    assert read_err_res["error_code"] == "read_failed"
    assert read_err_res["retryable"] is True
    assert manager.objective_coordinator.get_objective(obj_c).needs == []

    # Without the fault, C -> A is refused as circular.
    monkeypatch.setattr(manager.objective_repository, "get_objective", real_get)
    cycle_res = _track(
        "upsert_need",
        objective_id=obj_c,
        expected_version=_ver(manager, obj_c),
        from_objective_id=obj_a,
        what="Would close cycle",
    )
    assert "circular" in cycle_res["error"].lower()

    # Confirmed missing intermediate node (deleted objective -> None) is skipped cleanly when adding a non-cycle need.
    obj_d = _create_obj("Chain D")["objective_id"]
    obj_e = _create_obj("Chain E")["objective_id"]
    obj_f = _create_obj("Chain F")["objective_id"]
    assert "error" not in _track(
        "upsert_need",
        objective_id=obj_d,
        expected_version=_ver(manager, obj_d),
        from_objective_id=obj_e,
        what="Needs E",
    )
    # Remove obj_e from the database so D's need points to a confirmed-missing Objective.
    with sqlite3.connect(manager.db_path) as conn:
        conn.execute("DELETE FROM objectives WHERE objective_id = ?", (obj_e,))
        conn.commit()
    ok_missing_skip = _track(
        "upsert_need",
        objective_id=obj_f,
        expected_version=_ver(manager, obj_f),
        from_objective_id=obj_d,
        what="Needs D",
    )
    assert "error" not in ok_missing_skip
    assert ok_missing_skip["need"]["from_objective_id"] == obj_d


def test_step_date_single_owner_all_operation_pairs_in_both_orders(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Lead intervention + C51: every ordered pair of step operations preserves plan-store dates across restart."""
    from custom_messages.enums import ExecutionPlanItemStatus, ProgressState

    plan_item_ops = (
        "set_step_dates",
        "edit_without_dates",
        "edit_with_dates",
        "start_step",
        "end_step",
        "restart",
    )
    for op1 in plan_item_ops:
        for op2 in plan_item_ops:
            if op1 == op2:
                continue
            case_dir = tmp_path / f"item_{op1}__then__{op2}"
            case_dir.mkdir(parents=True, exist_ok=True)
            mgr = _task_manager(case_dir)
            _add_person_task(mgr, "task_root", "alice")
            set_agent_ref(_FakeAgent(mgr))
            created = _create_obj(f"Pair {op1} {op2}", creation_mode="promote_task")
            obj_id = created["objective_id"]
            plan_id = created["plan_id"]
            tool_json(
                update_execution_plan_step(
                    title="Milestone",
                    rationale="Initial step",
                    step_id="step_pair",
                    status="planned",
                    expected_start="2027-01-10",
                    expected_end="2027-01-20",
                )
            )
            state: dict[str, Any] = {
                "mgr": mgr,
                "start": "2027-01-10",
                "end": "2027-01-20",
                "status": ExecutionPlanItemStatus.PLANNED,
                "started": False,
                "ended": False,
            }

            def _apply_item_op(op: str, slot: int) -> None:
                cur_mgr: TaskManager = state["mgr"]
                set_agent_ref(_FakeAgent(cur_mgr))
                bind_task("task_root")
                cur_mgr.task_state.current_in_progress_task_id = "task_root"
                if op == "set_step_dates":
                    new_start, new_end = (
                        ("2027-03-01", "2027-03-31") if slot == 1 else ("2027-04-01", "2027-04-30")
                    )
                    res = _track(
                        "set_step_dates",
                        objective_id=obj_id,
                        expected_version=_ver(cur_mgr, obj_id),
                        step_id="step_pair",
                        expected_start=new_start,
                        expected_end=new_end,
                    )
                    assert "error" not in res, f"{op1}->{op2} failed at {op}: {res}"
                    state["start"] = new_start
                    state["end"] = new_end
                elif op == "edit_without_dates":
                    res = tool_json(
                        update_execution_plan_step(
                            title=f"Milestone edited {slot}",
                            rationale="Status note update without dates",
                            step_id="step_pair",
                            status=state["status"].value,
                            status_detail=f"detail-{slot}",
                        )
                    )
                    assert "error" not in res
                elif op == "edit_with_dates":
                    new_start, new_end = (
                        ("2027-02-01", "2027-02-28") if slot == 1 else ("2027-05-01", "2027-05-20")
                    )
                    res = tool_json(
                        update_execution_plan_step(
                            title=f"Milestone redated {slot}",
                            rationale="Explicit date update",
                            step_id="step_pair",
                            status=state["status"].value,
                            expected_start=new_start,
                            expected_end=new_end,
                        )
                    )
                    assert "error" not in res
                    state["start"] = new_start
                    state["end"] = new_end
                elif op == "start_step":
                    res = tool_json(
                        update_execution_plan_step(
                            title="Milestone",
                            rationale="Started step",
                            step_id="step_pair",
                            status="in_progress",
                        )
                    )
                    assert "error" not in res
                    state["status"] = ExecutionPlanItemStatus.IN_PROGRESS
                    state["started"] = True
                    state["ended"] = False
                elif op == "end_step":
                    res = tool_json(
                        update_execution_plan_step(
                            title="Milestone",
                            rationale="Completed step",
                            step_id="step_pair",
                            status="completed",
                        )
                    )
                    assert "error" not in res
                    state["status"] = ExecutionPlanItemStatus.COMPLETED
                    state["ended"] = True
                elif op == "restart":
                    fresh = _task_manager(case_dir)
                    assert fresh.runtime_snapshot_coordinator.restore_runtime_state() is not None
                    state["mgr"] = fresh

            _apply_item_op(op1, 1)
            _apply_item_op(op2, 2)
            # Final restart and sync check after every ordered pair.
            final_mgr = _task_manager(case_dir)
            assert final_mgr.runtime_snapshot_coordinator.restore_runtime_state() is not None
            final_mgr.plan_coordinator._sync_plan_from_task("task_root", create=False)
            final_plan = final_mgr.plan_coordinator.get_plan(plan_id)
            final_task = final_mgr.get_task_info("task_root")
            assert final_plan is not None and final_task is not None
            plan_step = final_plan.plan_items[0]
            digest_step = final_task.task.execution_digest.plan_items[0]
            ctx = f"pair ({op1} -> {op2})"
            assert (plan_step.expected_start, plan_step.expected_end) == (state["start"], state["end"]), ctx
            assert (digest_step.expected_start, digest_step.expected_end) == (state["start"], state["end"]), ctx
            assert plan_step.status == state["status"] and digest_step.status == state["status"], ctx
            assert (plan_step.started_at is not None) == state["started"], ctx
            assert (plan_step.ended_at is not None) == state["ended"], ctx

    # Also verify all ordered pairs on activated plan_steps: {set_step_dates, start_step, end_step, restart}.
    plan_step_ops = ("set_step_dates", "start_step", "end_step", "restart")
    for op1 in plan_step_ops:
        for op2 in plan_step_ops:
            if op1 == op2:
                continue
            case_dir = tmp_path / f"activated_{op1}__then__{op2}"
            case_dir.mkdir(parents=True, exist_ok=True)
            mgr = _task_manager(case_dir)
            _add_person_task(mgr, "task_root", "alice")
            set_agent_ref(_FakeAgent(mgr))
            created = _create_obj(f"Activated {op1} {op2}", creation_mode="promote_task")
            obj_id = created["objective_id"]
            plan_id = created["plan_id"]
            mgr.plan_coordinator.activate_plan_execution(
                "task_root",
                steps=[
                    {
                        "title": "Step 0",
                        "objective": "Run step 0",
                        "expected_start": "2027-01-10",
                        "expected_end": "2027-01-20",
                    }
                ],
                final_review=False,
            )
            plan0 = mgr.plan_coordinator.get_plan(plan_id)
            assert plan0 is not None
            step0_id = plan0.plan_steps[0].step_id
            step_task_id = plan0.plan_steps[0].current_step_task_id
            assert step_task_id is not None
            act_state: dict[str, Any] = {
                "mgr": mgr,
                "start": "2027-01-10",
                "end": "2027-01-20",
                "started": False,
                "ended": False,
            }

            def _apply_step_op(op: str) -> None:
                cur_mgr: TaskManager = act_state["mgr"]
                set_agent_ref(_FakeAgent(cur_mgr))
                bind_task("task_root")
                cur_mgr.task_state.current_in_progress_task_id = "task_root"
                if op == "set_step_dates":
                    res = _track(
                        "set_step_dates",
                        objective_id=obj_id,
                        expected_version=_ver(cur_mgr, obj_id),
                        step_id=step0_id,
                        expected_start="2027-03-01",
                        expected_end="2027-03-31",
                    )
                    assert "error" not in res, f"activated {op1}->{op2} failed: {res}"
                    act_state["start"] = "2027-03-01"
                    act_state["end"] = "2027-03-31"
                elif op == "start_step":
                    ts = "2027-01-11T09:00:00+00:00"
                    if cur_mgr.get_task_info(step_task_id) is not None:
                        cur_mgr.update_main_task_state(step_task_id, ProgressState.IN_PROGRESS, ts)
                    cur_mgr.plan_coordinator.record_plan_step_started(step_task_id, ts)
                    if not act_state["ended"]:
                        act_state["started"] = True
                elif op == "end_step":
                    ts = "2027-01-12T10:00:00+00:00"
                    if cur_mgr.get_task_info(step_task_id) is not None:
                        cur_mgr.plan_coordinator.merge_plan_step_result_and_continue(
                            step_task_id, ProgressState.COMPLETED, ts
                        )
                    act_state["ended"] = True
                elif op == "restart":
                    fresh = _task_manager(case_dir)
                    assert fresh.runtime_snapshot_coordinator.restore_runtime_state() is not None
                    act_state["mgr"] = fresh

            _apply_step_op(op1)
            _apply_step_op(op2)
            final_mgr = _task_manager(case_dir)
            assert final_mgr.runtime_snapshot_coordinator.restore_runtime_state() is not None
            final_step = final_mgr.plan_coordinator.get_plan(plan_id).plan_steps[0]
            ctx = f"activated pair ({op1} -> {op2})"
            assert (final_step.expected_start, final_step.expected_end) == (
                act_state["start"],
                act_state["end"],
            ), ctx
            if act_state["started"]:
                assert final_step.started_at is not None, ctx
            if act_state["ended"]:
                assert final_step.ended_at is not None, ctx
                assert final_step.status == ExecutionPlanItemStatus.COMPLETED, ctx

    # C51: Overlapping set_step_dates and update_execution_plan_step without dates on the owner lane.
    # Changed expectations vs the removed plan_step_lock design (matching base branch behavior for all
    # other step fields):
    #   1. A second TaskManager mutating the plan store behind a live owner's back is not read back by
    #      upsert_execution_plan_item (on base, non-activated steps live in the owning task's digest).
    #   2. Concurrent tool calls from worker threads serialize through operations_runtime.run_sync (the
    #      manager's owner lane, as in real UA execution), not a per-step lock inside task_manager_plans.
    overlap_dir = tmp_path / "c51_overlap"
    overlap_dir.mkdir(parents=True, exist_ok=True)
    ov_mgr = _task_manager(overlap_dir)
    _add_person_task(ov_mgr, "task_root", "alice")
    set_agent_ref(_FakeAgent(ov_mgr))
    ov_created = _create_obj("Overlap Objective", creation_mode="promote_task")
    ov_obj_id = ov_created["objective_id"]
    ov_plan_id = ov_created["plan_id"]
    tool_json(
        update_execution_plan_step(
            title="Overlap step",
            rationale="Initial",
            step_id="step_ov",
            status="planned",
            expected_end="2027-01-20",
        )
    )
    # 1. set_step_dates followed by update_execution_plan_step without dates keeps 2027-03-31 across restart.
    res_set = _track(
        "set_step_dates",
        objective_id=ov_obj_id,
        expected_version=_ver(ov_mgr, ov_obj_id),
        step_id="step_ov",
        expected_end="2027-03-31",
    )
    assert "error" not in res_set
    tool_json(
        update_execution_plan_step(
            title="Overlap step",
            rationale="Start work",
            step_id="step_ov",
            status="in_progress",
        )
    )
    ov_restarted = _task_manager(overlap_dir)
    assert ov_restarted.runtime_snapshot_coordinator.restore_runtime_state() is not None
    assert ov_restarted.plan_coordinator.get_plan(ov_plan_id).plan_items[0].expected_end == "2027-03-31"
    assert ov_restarted.plan_coordinator.get_plan(ov_plan_id).plan_items[0].status == ExecutionPlanItemStatus.IN_PROGRESS
    assert ov_restarted.get_task_info("task_root").task.execution_digest.plan_items[0].expected_end == "2027-03-31"

    # 2. Two real worker threads calling set_step_dates and upsert_execution_plan_item concurrently
    # through the manager's owner lane (operations_runtime.run_sync, matching real tool execution).
    import asyncio

    lane_loop = asyncio.new_event_loop()
    lane_thread = threading.Thread(target=lane_loop.run_forever, daemon=True)
    lane_thread.start()
    ov_restarted.operations_runtime.loop = lane_loop
    try:
        set_agent_ref(_FakeAgent(ov_restarted))
        ver_ov = _ver(ov_restarted, ov_obj_id)
        start_gate = threading.Barrier(2)
        thread_errors: list[Exception] = []

        def _run_a() -> None:
            try:
                start_gate.wait(timeout=5.0)
                ov_restarted.operations_runtime.run_sync(
                    ov_restarted.objective_coordinator.set_objective_plan_step_dates,
                    ov_obj_id,
                    expected_version=ver_ov,
                    step_id="step_ov",
                    expected_end="2027-06-30",
                )
            except Exception as exc:
                thread_errors.append(exc)

        def _run_b() -> None:
            try:
                start_gate.wait(timeout=5.0)
                ov_restarted.operations_runtime.run_sync(
                    ov_restarted.upsert_execution_plan_item,
                    "task_root",
                    title="Overlap step",
                    rationale="Finish work concurrently",
                    step_id="step_ov",
                    status=ExecutionPlanItemStatus.COMPLETED,
                )
            except Exception as exc:
                thread_errors.append(exc)

        ta = threading.Thread(target=_run_a)
        tb = threading.Thread(target=_run_b)
        ta.start()
        tb.start()
        ta.join(timeout=10.0)
        tb.join(timeout=10.0)
        assert not thread_errors
    finally:
        ov_restarted.operations_runtime.loop = None
        lane_loop.call_soon_threadsafe(lane_loop.stop)
        lane_thread.join(timeout=5.0)
        lane_loop.close()

    ov_final = _task_manager(overlap_dir)
    assert ov_final.runtime_snapshot_coordinator.restore_runtime_state() is not None
    assert ov_final.plan_coordinator.get_plan(ov_plan_id).plan_items[0].expected_end == "2027-06-30"
    assert ov_final.plan_coordinator.get_plan(ov_plan_id).plan_items[0].status == ExecutionPlanItemStatus.COMPLETED
    assert ov_final.get_task_info("task_root").task.execution_digest.plan_items[0].expected_end == "2027-06-30"


def test_f7_f8_f9_f10_f11_closed_proposals_dedup_single_point_remove_and_compact_activity(
    tmp_path: Path,
) -> None:
    """F7-F11: closed-objective choices, open-question dedup, single-point removal, compact get/updates, compact activity."""
    from assistant_gateway.application.operational_control import _decode_objective_proposals
    from team_services.objectives import ObjectiveOperations

    manager = _task_manager(tmp_path)
    _add_person_task(manager, "task_root", "alice")
    set_agent_ref(_FakeAgent(manager))

    from dataclasses import replace as _dc_replace

    emitted_activities: list[dict[str, Any]] = []
    real_emit = manager.objective_coordinator.operations.emit_activity

    def _capture_emit(*args: Any, **kwargs: Any) -> Any:
        emitted_activities.append(dict(kwargs))
        return real_emit(*args, **kwargs)

    manager.objective_coordinator.operations = _dc_replace(
        manager.objective_coordinator.operations, emit_activity=_capture_emit
    )

    obj_id = _create_obj("Review Fixes Objective")["objective_id"]
    options = [
        {"option_id": "opt_a", "label": "Region A", "cost": "Low", "consequence": "Slower"},
        {"option_id": "opt_b", "label": "Region B", "cost": "Medium", "consequence": "Faster"},
    ]

    # F8: Repeating a new-choice call with the same open question returns the existing open choice without duplicating.
    p1 = _track(
        "upsert_proposal",
        objective_id=obj_id,
        expected_version=_ver(manager, obj_id),
        question="Which region should we deploy to?",
        options=options,
        recommended_option_id="opt_b",
    )
    assert "error" not in p1
    p1_id = p1["proposal"]["proposal_id"]

    p1_dup = _track(
        "upsert_proposal",
        objective_id=obj_id,
        expected_version=_ver(manager, obj_id),
        question="  which region   should we deploy to? ",
        options=options,
        recommended_option_id="opt_b",
    )
    assert "error" not in p1_dup
    assert p1_dup["proposal"]["proposal_id"] == p1_id
    assert len(manager.objective_coordinator.get_objective(obj_id).proposals) == 1

    # C55: Repeating the same open question with different options or recommendation
    # is refused and names the open proposal_id so the lead passes it to update.
    other_options = [
        {"option_id": "opt_c", "label": "Region C", "cost": "High", "consequence": "Fastest"},
        {"option_id": "opt_d", "label": "Region D", "cost": "Lowest", "consequence": "Batch"},
    ]
    p1_diff_opts = _track(
        "upsert_proposal",
        objective_id=obj_id,
        expected_version=_ver(manager, obj_id),
        question="Which region should we deploy to?",
        options=other_options,
        recommended_option_id="opt_c",
    )
    assert "error" in p1_diff_opts
    assert p1_id in p1_diff_opts["error"]
    assert "proposal_id" in p1_diff_opts["error"]
    stored_after_refusal = manager.objective_coordinator.get_objective(obj_id)
    assert stored_after_refusal is not None
    assert [o.option_id for o in stored_after_refusal.proposals[0].options] == ["opt_a", "opt_b"]

    p1_diff_rec = _track(
        "upsert_proposal",
        objective_id=obj_id,
        expected_version=_ver(manager, obj_id),
        question="Which region should we deploy to?",
        options=options,
        recommended_option_id="opt_a",
    )
    assert "error" in p1_diff_rec
    assert p1_id in p1_diff_rec["error"]
    assert stored_after_refusal.proposals[0].recommended_option_id == "opt_b"

    # F9: Record a bad point (2072) and a good point (2027), then remove only 2072 by point_date.
    m1 = _track(
        "record_measurement",
        objective_id=obj_id,
        expected_version=_ver(manager, obj_id),
        name="Latency",
        unit="ms",
        target=100.0,
        better_direction="lower",
        point_date="2027-01-02",
        point_value=95.0,
        point_note="good point",
    )
    mid = m1["measurement"]["measurement_id"]
    _track(
        "record_measurement",
        objective_id=obj_id,
        expected_version=_ver(manager, obj_id),
        measurement_id=mid,
        unit="ms",
        point_date="2072-01-02",
        point_value=999.0,
        point_note="typo year",
    )
    # Missing date on remove_measurement is refused.
    bad_rm = _track(
        "remove_measurement",
        objective_id=obj_id,
        expected_version=_ver(manager, obj_id),
        measurement_id=mid,
        point_date="2030-01-01",
    )
    assert "no point recorded for date 2030-01-01" in bad_rm["error"]

    rm_pt = _track(
        "remove_measurement",
        objective_id=obj_id,
        expected_version=_ver(manager, obj_id),
        measurement_id=mid,
        point_date="2072-01-02",
    )
    assert "error" not in rm_pt
    assert rm_pt["removed_point_date"] == "2072-01-02"
    assert rm_pt["measurement"]["point_count"] == 1
    assert rm_pt["measurement"]["latest_point"]["date"] == "2027-01-02"

    # F10: objectives(get) returns compact measurement summaries; measurement=... returns one series's points.
    get_compact = tool_json(objectives(action="get", objective_id=obj_id))
    assert "points" not in get_compact["objective"]["measurements"][0]
    assert get_compact["objective"]["measurements"][0]["point_count"] == 1
    get_one = tool_json(objectives(action="get", objective_id=obj_id, measurement="Latency"))
    assert len(get_one["measurement_points"]["points"]) == 1
    assert get_one["measurement_points"]["points"][0]["date"] == "2027-01-02"
    get_missing = tool_json(objectives(action="get", objective_id=obj_id, measurement="Missing"))
    assert "was not found" in get_missing["error"]

    # F11: Tracking activity events send only compact deltas, never the whole Objective dump.
    tracking_events = [
        ev
        for ev in emitted_activities
        if isinstance(ev.get("details"), dict) and ev["details"].get("tracking_action")
    ]
    assert len(tracking_events) >= 3
    for ev in tracking_events:
        details = ev["details"]
        assert "measurements" not in details
        assert "proposals" not in details
        assert "event_log" not in details
        assert len(json.dumps(details, default=str)) < 1024

    # F7: Close Objective while p1 is still open. Wire encoding and gateway decoding report it as withdrawn;
    # lead can withdraw or answer the open choice on the closed Objective, while new choices stay refused.
    _track(
        "upsert_proposal",
        objective_id=obj_id,
        expected_version=_ver(manager, obj_id),
        question="Second open question before close?",
        options=options,
    )
    p2_id = manager.objective_coordinator.get_objective(obj_id).proposals[1].proposal_id
    closed = tool_json(
        objectives(
            action="update_status",
            objective_id=obj_id,
            status="satisfied",
            summary="Goal achieved",
            expected_version=_ver(manager, obj_id),
        )
    )
    assert closed["objective"]["status"] == "satisfied"

    stored_closed = manager.objective_coordinator.get_objective(obj_id)
    assert stored_closed is not None
    wire_props = ObjectiveOperations._encode_proposals(
        stored_closed,
        fallback_ts="2027-01-03T00:00:00Z",
        now=datetime(2027, 1, 3, tzinfo=timezone.utc),
    )
    assert [p["state"] for p in wire_props] == ["withdrawn", "withdrawn"]
    decoded_props = _decode_objective_proposals(
        [p.model_dump(mode="json") for p in stored_closed.proposals],
        fallback_updated_at="2027-01-03T00:00:00Z",
        objective_closed=True,
    )
    assert [p.state for p in decoded_props] == ["withdrawn", "withdrawn"]

    # Withdrawing p1 and answering p2 on the closed Objective both succeed.
    withdrawn_res = _track(
        "upsert_proposal",
        objective_id=obj_id,
        expected_version=_ver(manager, obj_id),
        proposal_id=p1_id,
        state="withdrawn",
        answer_summary="No longer needed after completion.",
    )
    assert "error" not in withdrawn_res
    assert withdrawn_res["proposal"]["state"] == "withdrawn"

    answered_res = _track(
        "upsert_proposal",
        objective_id=obj_id,
        expected_version=_ver(manager, obj_id),
        proposal_id=p2_id,
        state="answered",
        chosen_option_id="opt_a",
        answer_summary="Person confirmed Region A.",
    )
    assert "error" not in answered_res
    assert answered_res["proposal"]["state"] == "answered"

    # Creating a brand-new proposal or reopening a closed one on a closed Objective is still refused.
    refused_new = _track(
        "upsert_proposal",
        objective_id=obj_id,
        expected_version=_ver(manager, obj_id),
        question="New choice after close?",
        options=options,
    )
    assert "is satisfied and cannot update tracking fields" in refused_new["error"]
    refused_reopen = _track(
        "upsert_proposal",
        objective_id=obj_id,
        expected_version=_ver(manager, obj_id),
        proposal_id=p1_id,
        state="open",
    )
    assert "is satisfied and cannot update tracking fields" in refused_reopen["error"]


def test_c53_lock_timeout_never_breaks_task_completion_restore_or_tools(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C53: Held Objective lifecycle lock never breaks task completion callbacks, restore, or lead tools."""
    import storage.objective_repository as obj_repo_mod
    from custom_messages.enums import PlanActionType
    from custom_tools.providers.objectives import (
        record_plan_action,
        update_execution_plan_status,
    )

    real_lock = obj_repo_mod.SqliteObjectiveRepository.objective_lifecycle_lock

    def _fast_lock(
        self: Any,
        team_id: str,
        objective_id: str,
        *,
        timeout_seconds: float = 0.05,
        lease_seconds: float = 30.0,
    ) -> Any:
        return real_lock(
            self,
            team_id,
            objective_id,
            timeout_seconds=min(timeout_seconds, 0.05),
            lease_seconds=lease_seconds,
        )

    monkeypatch.setattr(obj_repo_mod.SqliteObjectiveRepository, "objective_lifecycle_lock", _fast_lock)
    monkeypatch.setattr(obj_repo_mod, "_LIFECYCLE_LOCK_POLL_SECONDS", 0.01)

    manager = _task_manager(tmp_path)
    _add_person_task(manager, "task_root", "alice")
    set_agent_ref(_FakeAgent(manager))

    obj_id = _create_obj("Lock Timeout Resilience", creation_mode="promote_task")["objective_id"]
    plan_id = manager.plan_coordinator.get_task_plan_id("task_root")
    assert plan_id is not None
    manager.upsert_execution_plan_item(
        "task_root",
        step_id="step_1",
        title="Initial step",
        rationale="Track work",
        expected_start="2027-02-01",
        expected_end="2027-02-10",
    )
    manager.runtime_snapshot_coordinator._persist_runtime_state()

    # Hold the SQLite Objective lifecycle lock as another process via objective_lifecycle_locks.
    lock_key = obj_repo_mod._lifecycle_lock_token(manager.identity.team_id, obj_id)
    now_utc = datetime.now(timezone.utc)
    expires_at = (now_utc + timedelta(seconds=60)).isoformat()
    db_path = tmp_path / "runtime" / "task_history.db"

    def _insert_foreign_lock() -> None:
        with sqlite3.connect(db_path) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO objective_lifecycle_locks "
                "(lock_key, owner_token, acquired_at, expires_at) VALUES (?, ?, ?, ?)",
                (lock_key, "foreign_holder", now_utc.isoformat(), expires_at),
            )
            conn.commit()

    def _clear_foreign_lock() -> None:
        with sqlite3.connect(db_path) as conn:
            conn.execute("DELETE FROM objective_lifecycle_locks WHERE lock_key = ?", (lock_key,))
            conn.commit()

    _insert_foreign_lock()

    # 1. Restart restore succeeds even while the lock row is held (SQLite lease > wait timeout).
    restored = _task_manager(tmp_path)
    assert restored.runtime_snapshot_coordinator.restore_runtime_state() is not None
    assert restored.get_task_info("task_root") is not None

    # 2. Task state transitions and completion callbacks run once even while the lock is held.
    callback_calls: list[tuple[str, ProgressState]] = []
    restored.lifecycle_callbacks.add_terminal_callback(
        lambda tid, state, _ts: callback_calls.append((tid, state)),
    )
    ts_in_prog = "2027-02-02T10:00:00+00:00"
    assert restored.update_main_task_state("task_root", ProgressState.IN_PROGRESS, ts_in_prog) is True
    ts_done = "2027-02-02T11:00:00+00:00"
    assert restored.update_main_task_state("task_root", ProgressState.COMPLETED, ts_done) is True
    assert callback_calls == [("task_root", ProgressState.COMPLETED)]
    # Repeating the terminal transition does not double-fire callbacks.
    assert restored.update_main_task_state("task_root", ProgressState.COMPLETED, ts_done) is True
    assert callback_calls == [("task_root", ProgressState.COMPLETED)]

    # 3. Existing plan paths take no Objective lifecycle lock, so record_plan_action,
    # update_plan_status, update_execution_plan_step, and activate_plan_execution all
    # succeed cleanly while the lock row is held (matching base branch behavior).
    assert (
        restored.plan_coordinator.record_plan_action(
            "task_root",
            PlanActionType.RECORD_FAILURE,
            "Bookkeeping action during lock contention",
        )
        is not None
    )
    assert (
        restored.plan_coordinator.update_plan_status(
            plan_id,
            PlanStatus.ACTIVE,
            summary="Bookkeeping status transition during lock contention",
            task_id="task_root",
        )
        is not None
    )

    set_agent_ref(_FakeAgent(restored))
    bind_task("task_root")
    step_ok = tool_json(
        update_execution_plan_step(
            title="Initial step",
            rationale="Edit during contention",
            step_id="step_1",
            status="in_progress",
        )
    )
    assert "error" not in step_ok
    assert step_ok["step"]["expected_end"] == "2027-02-10"

    status_ok = tool_json(
        update_execution_plan_status(
            status="active",
            summary="Status update during lock contention",
            plan_id=plan_id,
        )
    )
    assert "error" not in status_ok

    action_ok = tool_json(
        record_plan_action(
            action_type="record_failure",
            summary="Record action during lock contention",
        )
    )
    assert "error" not in action_ok

    # 4. objective_tracking(set_step_dates) DOES take the Objective lifecycle lock and
    # returns a clean retryable lock_timeout reply while the lock is held.
    tracking_timeout = _track(
        "set_step_dates",
        objective_id=obj_id,
        expected_version=_ver(restored, obj_id),
        step_id="step_1",
        expected_end="2027-03-01",
    )
    assert tracking_timeout["error_code"] == "lock_timeout"
    assert tracking_timeout["retryable"] is True

    activate_ok = tool_json(
        activate_plan_execution(
            steps_json=json.dumps(
                [{"title": "Step A", "objective": "Run step A"}]
            ),
        )
    )
    assert "error" not in activate_ok

    # 5. Release the lock -> objective_tracking(set_step_dates) from an open request succeeds cleanly.
    _clear_foreign_lock()
    _add_person_task(restored, "task_open", "alice", conversation_id="conv_open", bind=True)
    activated_plan = restored.plan_coordinator.get_plan(plan_id)
    assert activated_plan is not None and activated_plan.plan_steps
    after_release = _track(
        "set_step_dates",
        objective_id=obj_id,
        expected_version=_ver(restored, obj_id),
        step_id=activated_plan.plan_steps[0].step_id,
        expected_end="2027-03-15",
    )
    assert "error" not in after_release
    assert after_release["step"]["expected_end"] == "2027-03-15"


def test_c53_record_plan_step_started_does_not_raise_on_lock_timeout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C53: record_plan_step_started skips writing on lock timeout without blocking task IN_PROGRESS."""
    import storage.objective_repository as obj_repo_mod

    real_lock = obj_repo_mod.SqliteObjectiveRepository.objective_lifecycle_lock

    def _fast_lock(
        self: Any,
        team_id: str,
        objective_id: str,
        *,
        timeout_seconds: float = 0.05,
        lease_seconds: float = 30.0,
    ) -> Any:
        return real_lock(
            self,
            team_id,
            objective_id,
            timeout_seconds=min(timeout_seconds, 0.05),
            lease_seconds=lease_seconds,
        )

    monkeypatch.setattr(obj_repo_mod.SqliteObjectiveRepository, "objective_lifecycle_lock", _fast_lock)
    monkeypatch.setattr(obj_repo_mod, "_LIFECYCLE_LOCK_POLL_SECONDS", 0.01)

    manager = _task_manager(tmp_path)
    _add_person_task(manager, "task_root", "alice")
    set_agent_ref(_FakeAgent(manager))

    obj_id = _create_obj("Step Start Contention", creation_mode="promote_task")["objective_id"]
    plan = manager.plan_coordinator.activate_plan_execution(
        "task_root",
        steps=[{"title": "Build", "objective": "Build artifact"}],
        final_review=False,
    )
    assert plan is not None
    step_task_id = plan.plan_steps[0].current_step_task_id
    assert step_task_id is not None

    lock_key = obj_repo_mod._lifecycle_lock_token(manager.identity.team_id, obj_id)
    now_utc = datetime.now(timezone.utc)
    expires_at = (now_utc + timedelta(seconds=60)).isoformat()
    with sqlite3.connect(tmp_path / "runtime" / "task_history.db") as conn:
        conn.execute(
            "INSERT OR REPLACE INTO objective_lifecycle_locks "
            "(lock_key, owner_token, acquired_at, expires_at) VALUES (?, ?, ?, ?)",
            (lock_key, "foreign_holder", now_utc.isoformat(), expires_at),
        )
        conn.commit()

    # Transitioning the step task to IN_PROGRESS must succeed and record started_at without waiting on the lock.
    assert (
        manager.update_main_task_state(
            step_task_id, ProgressState.IN_PROGRESS, "2027-02-03T09:00:00+00:00"
        )
        is True
    )
    assert manager.get_task_info(step_task_id).state == ProgressState.IN_PROGRESS
    assert (
        manager.plan_coordinator.get_plan(plan.plan_id).plan_steps[0].started_at
        == "2027-02-03T09:00:00+00:00"
    )


def test_c54_plan_step_task_and_subtask_keep_local_steps_without_polluting_shared_plan(
    tmp_path: Path,
) -> None:
    """C54: Plan-step tasks and subtasks use the task-local path; main-task syncs never drop their steps."""
    manager = _task_manager(tmp_path)
    _add_person_task(manager, "task_root", "alice")
    set_agent_ref(_FakeAgent(manager))

    _create_obj("C54 Plan Isolation", creation_mode="promote_task")
    manager.upsert_execution_plan_item(
        "task_root",
        step_id="root1",
        title="Root milestone",
        rationale="Main task step",
    )
    plan = manager.plan_coordinator.activate_plan_execution(
        "task_root",
        steps=[{"title": "Execute phase 1", "objective": "Do phase 1"}],
        final_review=False,
    )
    assert plan is not None
    plan_id = plan.plan_id
    step_task_id = plan.plan_steps[0].current_step_task_id
    assert step_task_id is not None

    # 1. Plan-step task records n1, main task syncs, plan-step task records n2.
    manager.upsert_execution_plan_item(
        step_task_id,
        step_id="n1",
        title="Step task note 1",
        rationale="Local progress 1",
    )
    assert [it.step_id for it in manager.plan_coordinator.get_plan(plan_id).plan_items] == ["root1"]

    manager.plan_coordinator._sync_plan_from_task("task_root", create=False)

    manager.upsert_execution_plan_item(
        step_task_id,
        step_id="n2",
        title="Step task note 2",
        rationale="Local progress 2",
    )
    step_task_items = [
        it.step_id for it in manager.get_task_info(step_task_id).task.execution_digest.plan_items
    ]
    assert step_task_items == ["root1", "n1", "n2"]
    assert [it.step_id for it in manager.plan_coordinator.get_plan(plan_id).plan_items] == ["root1"]

    # 2. Ordinary subtask records s1, main task syncs, subtask records s2.
    subtask = Task(
        task_id="subtask_1",
        parent_task_id="task_root",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Child work",
    )
    root_info = manager.get_task_info("task_root")
    assert root_info is not None
    assert manager.add_subtask(
        "task_root",
        subtask,
        root_info.header.model_copy(deep=True),
        root_info.meta.model_copy(deep=True),
    )
    manager.upsert_execution_plan_item(
        "subtask_1",
        step_id="s1",
        title="Subtask local 1",
        rationale="Subtask step 1",
    )
    assert [it.step_id for it in manager.plan_coordinator.get_plan(plan_id).plan_items] == ["root1"]

    manager.plan_coordinator._sync_plan_from_task("task_root", create=False)

    manager.upsert_execution_plan_item(
        "subtask_1",
        step_id="s2",
        title="Subtask local 2",
        rationale="Subtask step 2",
    )
    subtask_items = [
        it.step_id for it in manager.get_task_info("subtask_1").task.execution_digest.plan_items
    ]
    assert subtask_items == ["s1", "s2"]
    assert [it.step_id for it in manager.plan_coordinator.get_plan(plan_id).plan_items] == ["root1"]


def test_c56_start_isolated_recovery_succeeds_with_objective_lock_held(
    tmp_path: Path,
) -> None:
    """C56: start_isolated_recovery_task takes no Objective lifecycle lock; a held lock never leaks an unrecorded recovery task."""
    import storage.objective_repository as obj_repo_mod
    from custom_messages.enums import PlanActionType
    from custom_tools.providers.objectives import start_isolated_recovery

    manager = _task_manager(tmp_path)
    _add_person_task(manager, "task_root", "alice")
    set_agent_ref(_FakeAgent(manager))

    created = _create_obj("Isolated Recovery Under Lock", creation_mode="promote_task")
    obj_id = created["objective_id"]
    plan_id = created["plan_id"]
    manager.upsert_execution_plan_item(
        "task_root",
        step_id="step_rec_1",
        title="Run external check",
        rationale="Initial step",
    )

    # Hold the Objective lifecycle lock via a foreign row in objective_lifecycle_locks.
    lock_key = obj_repo_mod._lifecycle_lock_token(manager.identity.team_id, obj_id)
    now_utc = datetime.now(timezone.utc)
    expires_at = (now_utc + timedelta(seconds=60)).isoformat()
    with sqlite3.connect(tmp_path / "runtime" / "task_history.db") as conn:
        conn.execute(
            "INSERT OR REPLACE INTO objective_lifecycle_locks "
            "(lock_key, owner_token, acquired_at, expires_at) VALUES (?, ?, ?, ?)",
            (lock_key, "foreign_holder", now_utc.isoformat(), expires_at),
        )
        conn.commit()

    res = tool_json(
        start_isolated_recovery(
            failure_type="tool_failure",
            failure_summary="Downstream API returned 503",
            recovery_brief="Retry the downstream call in a fresh context.",
            affected_step_id="step_rec_1",
            notify_user=False,
            checkpoint_delay_seconds=0,
        )
    )
    assert "error" not in res
    assert res.get("queued") is True
    assert res.get("recovery_started") is True

    # Exactly one recovery task is queued and its plan action is recorded on the plan.
    recovery_links = list(manager.plan_state.recovery_links.values())
    assert len(recovery_links) == 1
    plan = manager.plan_coordinator.get_plan(plan_id)
    assert plan is not None
    assert any(
        action.action_type == PlanActionType.START_ISOLATED_RECOVERY
        and action.recovery_task_id == recovery_links[0].recovery_task_id
        for action in plan.plan_actions
    )


def test_c57_two_main_tasks_on_one_objective_keep_recorded_steps(
    tmp_path: Path,
) -> None:
    """C57: With two main tasks on one Objective, syncing t1 never causes t2's subsequent edit to drop t2's prior steps."""
    manager = _task_manager(tmp_path)
    _add_person_task(manager, "task_t1", "alice", conversation_id="conv_t1", bind=True)
    set_agent_ref(_FakeAgent(manager))

    created = _create_obj("Shared Objective Two Main Tasks", creation_mode="promote_task")
    obj_id = created["objective_id"]
    plan_id = created["plan_id"]

    # t1 records step a.
    manager.upsert_execution_plan_item(
        "task_t1",
        step_id="a",
        title="Step A",
        rationale="Main task 1 initial step",
    )

    # t2 is a second main task linked to the same Objective and plan.
    _add_person_task(manager, "task_t2", "alice", conversation_id="conv_t2", bind=False)
    manager.objective_state.task_to_objective_id["task_t2"] = obj_id
    manager.plan_state.task_to_plan_id["task_t2"] = plan_id

    # t2 records step a and step x (matching the C57 sequence).
    manager.upsert_execution_plan_item(
        "task_t2",
        step_id="a",
        title="Step A",
        rationale="Carried step A",
    )
    manager.upsert_execution_plan_item(
        "task_t2",
        step_id="x",
        title="Step X",
        rationale="Main task 2 step X",
    )
    assert [it.step_id for it in manager.plan_coordinator.get_plan(plan_id).plan_items] == ["a", "x"]

    # Next sync of t1 writes t1's own list ([a]) to the plan.
    manager.plan_coordinator._sync_plan_from_task("task_t1", create=False)
    assert [it.step_id for it in manager.plan_coordinator.get_plan(plan_id).plan_items] == ["a"]

    # t2 records step y: t2 keeps [a, x, y] and the plan gets all three back.
    manager.upsert_execution_plan_item(
        "task_t2",
        step_id="y",
        title="Step Y",
        rationale="Main task 2 step Y",
    )
    t2_ids = [it.step_id for it in manager.get_task_info("task_t2").task.execution_digest.plan_items]
    plan_ids = [it.step_id for it in manager.plan_coordinator.get_plan(plan_id).plan_items]
    assert t2_ids == ["a", "x", "y"]
    assert plan_ids == ["a", "x", "y"]


def test_c59_set_step_dates_from_second_linked_main_task_survives_state_change_and_completion(
    tmp_path: Path,
) -> None:
    """C59: set_step_dates from a second linked main task updates the calling task so dates survive state changes and completion."""
    manager = _task_manager(tmp_path)
    _add_person_task(manager, "task_t1", "alice", conversation_id="conv_t1", bind=True)
    set_agent_ref(_FakeAgent(manager))

    created = _create_obj("Two Live Tasks Step Dates", creation_mode="promote_task")
    obj_id = created["objective_id"]
    plan_id = created["plan_id"]

    # t1 records step a with expected_end 2027-01-01.
    manager.upsert_execution_plan_item(
        "task_t1",
        step_id="a",
        title="Step A",
        rationale="Initial step A",
        expected_end="2027-01-01",
    )
    assert manager.plan_coordinator.get_plan(plan_id).plan_items[0].expected_end == "2027-01-01"

    # t2 is a second live main task linked via link_incoming_task_to_objective (hydrating t2's own list).
    _add_person_task(manager, "task_t2", "alice", conversation_id="conv_t2", bind=False)
    linked = manager.objective_coordinator.link_incoming_task_to_objective("task_t2", obj_id)
    assert linked is not None
    assert (
        manager.get_task_info("task_t2").task.execution_digest.plan_items[0].expected_end
        == "2027-01-01"
    )

    # From t2, call set_step_dates(a, 2027-06-30): t2's own list and the plan must get 2027-06-30.
    manager.task_state.current_in_progress_task_id = "task_t2"
    bind_task("task_t2")
    res = _track(
        "set_step_dates",
        objective_id=obj_id,
        expected_version=_ver(manager, obj_id),
        step_id="a",
        expected_end="2027-06-30",
    )
    assert "error" not in res
    assert res["step"]["expected_end"] == "2027-06-30"
    assert (
        manager.get_task_info("task_t2").task.execution_digest.plan_items[0].expected_end
        == "2027-06-30"
    )
    assert manager.plan_coordinator.get_plan(plan_id).plan_items[0].expected_end == "2027-06-30"

    # t2 moves to IN_PROGRESS and then COMPLETED: each state change syncs t2's list to the plan;
    # 2027-06-30 must stay on the plan throughout.
    assert manager.update_main_task_state(
        "task_t2", ProgressState.IN_PROGRESS, "2027-01-05T10:00:00+00:00"
    )
    assert manager.plan_coordinator.get_plan(plan_id).plan_items[0].expected_end == "2027-06-30"

    assert manager.update_main_task_state(
        "task_t2", ProgressState.COMPLETED, "2027-01-05T10:05:00+00:00"
    )
    assert manager.plan_coordinator.get_plan(plan_id).plan_items[0].expected_end == "2027-06-30"


def test_c60_set_step_dates_rolls_back_step_when_recording_transaction_fails_or_is_refused(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """C60: If recording the Objective event/ledger entry fails or is refused after upsert, old dates are restored."""
    manager = _task_manager(tmp_path)
    _add_person_task(manager, "task_root", "alice", conversation_id="conv_c60", bind=True)
    set_agent_ref(_FakeAgent(manager))

    created = _create_obj("C60 Step Date Rollback", creation_mode="promote_task")
    obj_id = created["objective_id"]
    plan_id = created["plan_id"]

    # Step starts with expected_start=None and expected_end='2027-01-01' so rollback tests both
    # clearing a newly added start date (empty string) and restoring an existing end date.
    manager.upsert_execution_plan_item(
        "task_root",
        step_id="step_a",
        title="Step A",
        rationale="Initial step",
        expected_end="2027-01-01",
    )
    assert manager.plan_coordinator.get_plan(plan_id).plan_items[0].expected_start is None
    assert manager.plan_coordinator.get_plan(plan_id).plan_items[0].expected_end == "2027-01-01"

    emitted_tracking: list[dict[str, Any]] = []
    real_emit = manager.objective_coordinator._emit_tracking_updated

    def _recording_emit(objective: Any, *, summary: str, task_id: Any = None, user_visible: bool = True, details: Any = None) -> None:
        emitted_tracking.append({"summary": summary, "details": dict(details or {})})
        real_emit(objective, summary=summary, task_id=task_id, user_visible=user_visible, details=details)

    monkeypatch.setattr(manager.objective_coordinator, "_emit_tracking_updated", _recording_emit)

    # Case (a): recording transaction fails once ('database is locked').
    real_change_obj_plan = manager.objective_repository.change_objective_plan
    fail_once = {"remaining": 1}

    def _locked_once(*args: Any, **kwargs: Any) -> Any:
        if fail_once["remaining"] > 0:
            fail_once["remaining"] -= 1
            raise sqlite3.OperationalError("database is locked")
        return real_change_obj_plan(*args, **kwargs)

    monkeypatch.setattr(manager.objective_repository, "change_objective_plan", _locked_once)

    ver_before_a = _ver(manager, obj_id)
    failed_a = _track(
        "set_step_dates",
        objective_id=obj_id,
        expected_version=ver_before_a,
        step_id="step_a",
        expected_start="2027-02-01",
        expected_end="2027-06-30",
    )
    assert failed_a["error_code"] == "save_failed"
    assert failed_a["retryable"] is True

    # Both the live task and the plan store must be back at the old dates with no event/ledger entry.
    task_item_after_fail = manager.get_task_info("task_root").task.execution_digest.plan_items[0]
    plan_item_after_fail = manager.plan_coordinator.get_plan(plan_id).plan_items[0]
    assert task_item_after_fail.expected_start is None
    assert task_item_after_fail.expected_end == "2027-01-01"
    assert plan_item_after_fail.expected_start is None
    assert plan_item_after_fail.expected_end == "2027-01-01"
    assert not any(
        ev.details.get("tracking_action") == "set_step_dates"
        for ev in manager.objective_coordinator.get_objective(obj_id).event_log
    )
    assert emitted_tracking == []

    # Identical retry succeeds and writes the new dates with one event, one ledger entry, and one activity event.
    retry_a = _track(
        "set_step_dates",
        objective_id=obj_id,
        expected_version=ver_before_a,
        step_id="step_a",
        expected_start="2027-02-01",
        expected_end="2027-06-30",
    )
    assert "error" not in retry_a
    assert retry_a["step"]["expected_start"] == "2027-02-01"
    assert retry_a["step"]["expected_end"] == "2027-06-30"
    assert manager.get_task_info("task_root").task.execution_digest.plan_items[0].expected_start == "2027-02-01"
    assert manager.get_task_info("task_root").task.execution_digest.plan_items[0].expected_end == "2027-06-30"
    assert manager.plan_coordinator.get_plan(plan_id).plan_items[0].expected_start == "2027-02-01"
    assert manager.plan_coordinator.get_plan(plan_id).plan_items[0].expected_end == "2027-06-30"

    step_date_events = [
        ev
        for ev in manager.objective_coordinator.get_objective(obj_id).event_log
        if ev.details.get("tracking_action") == "set_step_dates"
    ]
    assert len(step_date_events) == 1
    assert step_date_events[0].details["expected_start"] == "2027-02-01"
    assert step_date_events[0].details["expected_end"] == "2027-06-30"
    with sqlite3.connect(manager.db_path) as conn:
        ledger_rows = conn.execute(
            "SELECT change_type, changed_fields FROM change_ledger "
            "WHERE record_kind = 'objective' AND record_key = ? ORDER BY position",
            (obj_id,),
        ).fetchall()
    step_ledger_rows = [
        row
        for row in ledger_rows
        if row[0] == "change" and json.loads(row[1]) == [f"plan_steps:{plan_id}:step_a"]
    ]
    assert len(step_ledger_rows) == 1
    assert len(emitted_tracking) == 1
    assert emitted_tracking[0]["details"]["tracking_action"] == "set_step_dates"

    # Case (b): Objective title changes between check_objective_change and change_objective_plan.
    # Reply says 'changed since you read it, so nothing was changed', and old dates are restored.
    ver_before_b = _ver(manager, obj_id)
    title_mutated = {"done": False}

    def _mutate_title_before_record(*args: Any, **kwargs: Any) -> Any:
        if not title_mutated["done"]:
            title_mutated["done"] = True

            def _rename(stored: Any) -> bool:
                stored.title = "Renamed Concurrently"
                return True

            manager.objective_coordinator.change_objective(obj_id, _rename)
        return real_change_obj_plan(*args, **kwargs)

    monkeypatch.setattr(manager.objective_repository, "change_objective_plan", _mutate_title_before_record)

    refused_b = _track(
        "set_step_dates",
        objective_id=obj_id,
        expected_version=ver_before_b,
        step_id="step_a",
        expected_start="2027-03-01",
        expected_end="2027-07-15",
    )
    assert refused_b["error_code"] == "changed_since_read"
    assert "nothing was changed" in refused_b["error"].lower()
    assert manager.get_task_info("task_root").task.execution_digest.plan_items[0].expected_start == "2027-02-01"
    assert manager.get_task_info("task_root").task.execution_digest.plan_items[0].expected_end == "2027-06-30"
    assert manager.plan_coordinator.get_plan(plan_id).plan_items[0].expected_start == "2027-02-01"
    assert manager.plan_coordinator.get_plan(plan_id).plan_items[0].expected_end == "2027-06-30"

    # Rollback failure itself logs an error with ids without masking the save_failed reply.
    real_upsert = manager.objective_coordinator.operations.upsert_execution_plan_item
    upsert_calls = {"count": 0}

    def _fail_second_upsert(*args: Any, **kwargs: Any) -> Any:
        upsert_calls["count"] += 1
        if upsert_calls["count"] == 2:
            raise RuntimeError("rollback disk error")
        return real_upsert(*args, **kwargs)

    def _always_locked(*_args: Any, **_kwargs: Any) -> Any:
        raise sqlite3.OperationalError("database is locked")

    from dataclasses import replace as _dc_replace

    monkeypatch.setattr(
        manager.objective_coordinator,
        "operations",
        _dc_replace(
            manager.objective_coordinator.operations,
            upsert_execution_plan_item=_fail_second_upsert,
        ),
    )
    monkeypatch.setattr(manager.objective_repository, "change_objective_plan", _always_locked)
    caplog.clear()
    with caplog.at_level(logging.ERROR):
        failed_rollback = _track(
            "set_step_dates",
            objective_id=obj_id,
            expected_version=_ver(manager, obj_id),
            step_id="step_a",
            expected_end="2027-08-01",
        )
    assert failed_rollback["error_code"] == "save_failed"
    assert any(
        "objective_step_date_rollback_failed" in rec.message
        and obj_id in rec.message
        and plan_id in rec.message
        and "step_a" in rec.message
        for rec in caplog.records
    )
