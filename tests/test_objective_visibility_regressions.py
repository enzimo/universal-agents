"""Objective ownership holds across linked work and delayed decisions.

These tests use real task, Objective, heartbeat and schedule repositories and
signed contexts. The source task of a timer can legitimately retain its team
Plan after its person's role changes; tools still need current authority.
"""

from __future__ import annotations


import pytest

from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType
from custom_tools.providers.heartbeat import (
    add_heartbeat_item,
    disable_heartbeat_item,
    list_heartbeat_items,
)
from custom_tools.providers.objectives import create_objective, objectives, update_execution_plan_status
from custom_tools.providers.schedules import create_scheduled_job
from custom_tools.runtime_context import get_agent_ref
from tests.broker_access_support import signed_task_token
from tests.test_objective_tools import (
    _act_as,
    _add_no_person_task,
    _people_and_objectives as _people_fixture,
    _signed_task_contexts,  # noqa: F401 -- autouse fixture
)
from tests.tool_result_support import tool_json

_people_and_objectives = _people_fixture


@pytest.mark.parametrize(
    "inputs",
    [{"action": "get"}, {"action": "update_progress", "progress_summary": "x"},
     {"action": "update_status", "status": "paused"}],
)
def test_hidden_and_missing_objectives_have_identical_replies(_people_and_objectives, inputs) -> None:
    manager, tasks, made = _people_and_objectives
    _act_as(manager, tasks["a"])
    hidden = tool_json(objectives(objective_id=made["b"].objective_id, **inputs))
    missing = tool_json(objectives(objective_id="objective_missing", **inputs))
    assert hidden == missing


def test_unsigned_current_task_cannot_create_an_objective(_people_and_objectives) -> None:
    manager, _tasks, _made = _people_and_objectives
    task = _add_no_person_task(manager, "unsigned_current", signed=False)
    _act_as(manager, task)
    before = manager.objective_repository.list_objectives(limit=100, owner_agent_id=manager.durable_manager_scope_id())
    result = tool_json(create_objective(title="Unsigned", desired_outcome="x", why="y"))
    assert "no verified identity" in result["error"]
    assert manager.plan_coordinator.get_task_plan_id(task.task_id) is None
    assert manager.objective_repository.list_objectives(limit=100, owner_agent_id=manager.durable_manager_scope_id()) == before


def _team_timer(manager, tasks, team, *, roles: tuple[str, ...] = ("member",)) -> Task:
    """An administrator's authorized timer runs with its person's current roles."""

    _act_as(manager, tasks["admin"])
    created = tool_json(create_scheduled_job(
        instruction="Check team work.", delay_seconds=60, objective_id=team.objective_id,
    ))
    assert "error" not in created
    schedule = get_agent_ref().stores.schedule_store.get_scheduled_message(created["schedule_id"])
    meta = schedule.payload_meta.model_copy(deep=True)
    meta.gateway_context.task_context = signed_task_token(
        "usr_admin", team_id="team_1", roles=roles, root_task_id="demoted_timer_run",
    )
    run = Task(task_id="demoted_timer_run", task_type=MessageMetaType.REQUEST, problem_statement="Check team work.")
    assert manager.add_task(run, schedule.payload_header, meta, owner_person_id="usr_admin")
    _act_as(manager, run)
    assert manager.plan_coordinator.get_task_plan_id(run.task_id) == team.current_plan_id
    return run


@pytest.mark.parametrize("roles", [("member",), ("admin",)])
def test_creation_cannot_move_a_team_plan_into_personal_ownership(_people_and_objectives, roles) -> None:
    manager, tasks, made = _people_and_objectives
    team = made["team"]
    run = _team_timer(manager, tasks, team, roles=roles)
    before = manager.plan_coordinator.get_plan(team.current_plan_id).model_dump(mode="json")
    result = tool_json(create_objective(title="Personal", desired_outcome="x", why="y"))
    assert "error" in result
    assert manager.plan_coordinator.get_plan(team.current_plan_id).model_dump(mode="json") == before
    # Future member work still cannot control the team's original Plan.
    manager.get_task_info(run.task_id).meta.gateway_context.task_context = signed_task_token(
        "usr_admin", team_id="team_1", roles=("member",), root_task_id=run.task_id,
    )
    cancelled = tool_json(update_execution_plan_status("cancelled", "x", plan_id=team.current_plan_id))
    assert "error" in cancelled
    assert manager.plan_coordinator.get_plan(team.current_plan_id).status.value == "active"


def test_team_heartbeat_is_readable_but_only_administrators_change_it(_people_and_objectives) -> None:
    manager, tasks, made = _people_and_objectives
    _act_as(manager, tasks["admin"])
    item = tool_json(add_heartbeat_item(instruction="Team check.", objective_id=made["team"].objective_id))
    _act_as(manager, tasks["a"])
    assert tool_json(list_heartbeat_items())["returned"] == 1
    assert "error" in tool_json(disable_heartbeat_item(item["heartbeat_item_id"], item["version"]))
    _act_as(manager, tasks["admin"])
    assert tool_json(disable_heartbeat_item(item["heartbeat_item_id"], item["version"]))["enabled"] is False
