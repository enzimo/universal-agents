from __future__ import annotations

import json
import logging
import sqlite3
from pathlib import Path

import pytest

from custom_agents.task_manager import TaskManager
from custom_agents.heartbeat_store import HeartbeatStore
from custom_agents.schedule_store import ScheduleStore
from custom_messages.contracts.routing_v1 import GatewayContext, MessageHeader, MessageMeta
from custom_messages.contracts.schedule_v1 import ScheduledMessage
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType, RequesterType, ScheduleManagementClass, SystemScheduleKind
from custom_tools.providers.heartbeat import add_heartbeat_item
from custom_tools.providers.objectives import (
    create_objective,
    objectives,
    start_objective_task,
)
from custom_tools.providers.schedules import (
    create_scheduled_job,
    list_scheduled_jobs,
)
from tests.task_work_support import bind_task, set_agent_ref
from custom_messages.records.objectives import objective_version
from storage.config import resolve_storage_settings
from tests.broker_access_support import signed_task_token
from tests.change_approval_support import use_signed_contexts
from tests.tool_result_support import tool_json


@pytest.fixture(autouse=True)
def _signed_task_contexts(monkeypatch: pytest.MonkeyPatch) -> None:
    """The tools act for the person in the task's gateway-signed context."""

    use_signed_contexts(monkeypatch)


class _FakeAgent:
    def __init__(
        self,
        task_manager: TaskManager,
        *,
        agent_id: str = "manager_agent",
        name: str = "Manager",
        named_agent_type: str = "TeamArchitect",
    ):
        self.id = agent_id
        self.name = name
        self.named_agent_type = named_agent_type
        self.team_id = "team_1"
        # The per-call access hook is not part of these tests.
        self.authorization_config = {"enabled": False}
        self.task_manager = task_manager
        from custom_agents.agent_runtime_state import (
            AgentPendingWorkState,
            AgentStoreRegistry,
            AgentTurnExecutionState,
        )
        import logging

        self.logger = logging.getLogger("test.objective_tools")
        self.stores = AgentStoreRegistry(
            schedule_store=ScheduleStore(
                db_path=task_manager._db_path,
                storage_settings=task_manager.storage_settings,
            ),
        )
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
        logger=logging.getLogger("test_objective_tools"),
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
    conversation_id: str,
    roles: tuple[str, ...] = ("owner",),
) -> Task:
    """A task one person's gateway request started, with its signed context."""

    task = Task(
        task_id=task_id,
        task_type=MessageMetaType.REQUEST,
        problem_statement="Create a durable objective via tool.",
    )
    assert manager.add_task(
        task,
        MessageHeader(from_agent_id="user", agent_signature=""),
        MessageMeta(
            from_agent_name="user",
            conversation_id=conversation_id,
            requester_type=RequesterType.USER_REQUESTER,
            gateway_context=GatewayContext(
                session_key=f"session_{person_id}",
                canonical_user_id=person_id,
                heartbeat_source_id="hb_source_objective",
                task_context=signed_task_token(
                    person_id, team_id="team_1", roles=roles, root_task_id=task_id
                ),
            ),
        ),
        owner_person_id=person_id,
    )
    return task


def _v(manager: TaskManager, objective_id: str) -> str:
    """The version an agent reads with the Objective (``objectives(action="get")`` returns it)."""

    return objective_version(manager.objective_coordinator.get_objective(objective_id))


def _add_current_task(manager: TaskManager) -> Task:
    task = _add_person_task(manager, "task_root", "objective-user", conversation_id="conversation_1")
    manager.task_state.current_in_progress_task_id = task.task_id
    bind_task(manager.task_state.current_in_progress_task_id)
    return task


def test_objective_tools_create_list_get_update_and_complete(tmp_path: Path) -> None:
    manager = _task_manager(tmp_path)
    task = _add_current_task(manager)
    set_agent_ref(_FakeAgent(manager))

    created = tool_json(
        create_objective(
            title="Maintain objective coverage",
            desired_outcome="Objective tools can create and update durable Objective records.",
            why="The manager needs an explicit promotion mechanism.",
            horizon="long_horizon",
            priority="high",
            completion_policy="user_confirms",
            success_criteria_json=json.dumps(
                [
                    {
                        "criterion_id": "criterion_tools",
                        "description": "Tool path is covered.",
                    }
                ]
            ),
            constraints_json=json.dumps(
                ["Create only the plan needed for the Objective root."]
            ),
            requires_user_confirmation=True,
        )
    )

    objective_id = created["objective_id"]
    assert created["task_id"] == task.task_id
    assert created["created_by_task_id"] == task.task_id
    assert created["promoted_from_task_id"] == task.task_id
    assert created["creation_mode"] == "promote_task"
    assert created["plan_id"] is not None
    assert created["objective"]["horizon"] == "long_horizon"
    assert manager.plan_coordinator.get_task_plan_id(task.task_id) == created["plan_id"]

    listed = tool_json(objectives(action="list"))
    assert [row["objective_id"] for row in listed["objectives"]] == [objective_id]

    fetched = tool_json(objectives(action="get"))
    assert fetched["objective_id"] == objective_id
    assert "## Objective" in fetched["markdown"]
    assert fetched["version"] == created["version"] == listed["objectives"][0]["version"]

    updated = tool_json(
        objectives(action="update_progress", expected_version=fetched["version"], progress_summary="Tool objective progress updated.", current_focus="Complete tool-level tests.", criterion_updates_json=json.dumps(
                [
                    {
                        "criterion_id": "criterion_tools",
                        "status": "met",
                        "evidence_summary": "The test exercised the tool.",
                    }
                ]
            ))
    )
    assert (
        updated["objective"]["progress_summary"] == "Tool objective progress updated."
    )
    assert updated["objective"]["success_criteria"][0]["status"] == "met"

    # Marking the criterion met changed what the version covers.
    assert updated["version"] != fetched["version"]
    blocked_completion = tool_json(
        objectives(action="update_status", status="satisfied", expected_version=updated["version"])
    )
    assert "requires user confirmation" in blocked_completion["error"]

    completed = tool_json(
        objectives(action="update_status", expected_version=updated["version"], status="satisfied", user_confirmation_summary="User confirmed tool objective completion.", satisfied_by_current_task=True)
    )
    assert completed["objective"]["status"] == "satisfied"
    assert completed["objective"]["satisfied_by_task_id"] == task.task_id


def test_objective_tools_are_manager_only(tmp_path: Path) -> None:
    manager = _task_manager(tmp_path, named_agent_type="CodeWritingAgent")
    _add_current_task(manager)
    set_agent_ref(_FakeAgent(manager, named_agent_type="CodeWritingAgent"))

    result = tool_json(
        create_objective(
            title="Specialist objective",
            desired_outcome="Should not be created.",
            why="Specialists do not own Objective primitives.",
        )
    )

    assert result["manager_only"] is True
    assert "manager-only" in result["error"]


def test_objective_links_schedule_and_heartbeat_lifecycle(tmp_path: Path) -> None:
    manager = _task_manager(tmp_path)
    task = _add_current_task(manager)
    agent = _FakeAgent(manager)
    set_agent_ref(agent)

    created = tool_json(
        create_objective(
            title="Run recurring objective checks",
            desired_outcome="Recurring schedule and heartbeat work remain tied to one Objective.",
            why="Recurring work is the core long-standing objective use case.",
            horizon="recurring",
        )
    )
    objective_id = created["objective_id"]

    scheduled = tool_json(
        create_scheduled_job(
            instruction="Check objective status.",
            schedule_name="objective schedule",
            interval_seconds=60,
        )
    )
    schedule_id = scheduled["schedule_id"]
    assert scheduled["objective_id"] == objective_id
    stored_schedule = agent.stores.schedule_store.get_scheduled_message(schedule_id)
    assert stored_schedule is not None
    assert stored_schedule.objective_id == objective_id
    assert stored_schedule.payload_meta.objective_id == objective_id

    listing = tool_json(list_scheduled_jobs())
    assert listing["schedules"][0]["objective_id"] == objective_id

    heartbeat = tool_json(
        add_heartbeat_item(
            instruction="Run heartbeat objective check.",
            title="Objective heartbeat",
        )
    )
    heartbeat_item_id = heartbeat["heartbeat_item_id"]
    assert heartbeat["objective_id"] == objective_id

    objective = manager.objective_coordinator.get_objective(objective_id)
    assert objective is not None
    assert [link.schedule_id for link in objective.schedule_links] == [schedule_id]
    assert [link.heartbeat_item_id for link in objective.heartbeat_links] == [
        heartbeat_item_id
    ]

    paused = tool_json(objectives(action="update_status", expected_version=_v(manager, objective_id), status="paused", objective_id=objective_id))
    assert paused["objective"]["status"] == "paused"
    assert agent.stores.schedule_store.get_scheduled_message(schedule_id).enabled is False
    heartbeat_store = HeartbeatStore(
        db_path=manager._db_path,
        storage_settings=manager.storage_settings,
    )
    assert heartbeat_store.get_item(heartbeat_item_id).enabled is False

    resumed = tool_json(objectives(action="update_status", expected_version=_v(manager, objective_id), status="active", objective_id=objective_id))
    assert resumed["objective"]["status"] == "active"
    assert agent.stores.schedule_store.get_scheduled_message(schedule_id).enabled is True
    assert heartbeat_store.get_item(heartbeat_item_id).enabled is True
    assert manager.objective_coordinator.get_task_objective_id(task.task_id) == objective_id


def test_objective_lifecycle_cannot_disable_linked_system_schedule(
    tmp_path: Path,
) -> None:
    manager = _task_manager(tmp_path)
    _add_current_task(manager)
    agent = _FakeAgent(manager)
    set_agent_ref(agent)
    created = tool_json(
        create_objective(
            title="Protect runtime schedule",
            desired_outcome="Objective changes cannot bypass system schedule authority.",
            why="Runtime infrastructure has a separate authorization boundary.",
        )
    )
    objective_id = created["objective_id"]
    schedule_id = "hb_sched_objective_guard"
    agent.stores.schedule_store.add(
        ScheduledMessage(
            schedule_id=schedule_id,
            schedule_name="heartbeat:objective-guard",
            management_class=ScheduleManagementClass.SYSTEM,
            system_schedule_kind=SystemScheduleKind.HEARTBEAT_LAUNCHER,
            objective_id=objective_id,
            claim_team_id="team_1",
            payload=Task(
                task_type=MessageMetaType.REQUEST,
                problem_statement="Launch heartbeat work.",
            ),
            payload_meta=MessageMeta(
                objective_id=objective_id,
                gateway_context=GatewayContext(
                    canonical_user_id="objective-user",
                ),
            ),
            interval_ms=60_000,
        )
    )
    manager.objective_coordinator.link_schedule_to_objective(
        objective_id,
        schedule_id,
        managed_by_objective=True,
    )

    paused = tool_json(objectives(action="update_status", expected_version=_v(manager, objective_id), status="paused", objective_id=objective_id))

    restored = agent.stores.schedule_store.get_scheduled_message(schedule_id)
    assert paused["objective"]["status"] == "paused"
    assert paused["lifecycle_warnings"] == [
        f"Schedule {schedule_id} is managed by the system, so this status change of Objective "
        f"{objective_id} left it as it was. It changes only through a system schedule change "
        "(apply_change) or the person's Runtime controls; tell the person if it should follow."
    ]
    assert restored is not None
    assert restored.enabled is True
    objective = manager.objective_coordinator.get_objective(objective_id)
    assert objective is not None
    assert objective.schedule_links[0].disabled_by_objective_pause is False


def _add_no_person_task(manager: TaskManager, task_id: str, *, signed: bool = True) -> Task:
    """A task that works for no person; unsigned, it has no verified identity at all."""

    from tests.broker_access_support import signed_scheduler_token

    task = Task(task_id=task_id, task_type=MessageMetaType.REQUEST, problem_statement="System work.")
    gateway_context = (
        GatewayContext(
            session_key="session_system",
            task_context=signed_scheduler_token(
                None, team_id="team_1", root_task_id=task_id, schedule_id=f"sched_{task_id}"
            ),
        )
        if signed
        else None
    )
    assert manager.add_task(
        task,
        MessageHeader(from_agent_id="system", agent_signature=""),
        MessageMeta(from_agent_name="system", conversation_id=f"conversation_{task_id}", gateway_context=gateway_context),
        owner_person_id=None,
    )
    return task


def _objective_from(manager: TaskManager, task: Task, title: str):
    """Trusted code makes the Objective; its owner is the task's person."""

    objective = manager.objective_coordinator.create_objective(
        task_id=task.task_id, title=title, desired_outcome=f"{title} is done.", why="Visibility test."
    )
    assert objective is not None
    return objective


def _act_as(manager: TaskManager, task: Task) -> None:
    manager.task_state.current_in_progress_task_id = task.task_id
    bind_task(manager.task_state.current_in_progress_task_id)


def _listed(**filters) -> set[str]:
    return {row["objective_id"] for row in tool_json(objectives(action="list", **filters))["objectives"]}


_NO_OBJECTIVE = "No objective could be resolved from the supplied context."


@pytest.fixture
def _people_and_objectives(tmp_path: Path):
    """Two members, an administrator and system work, each with an Objective of their own."""

    manager = _task_manager(tmp_path)
    set_agent_ref(_FakeAgent(manager))
    tasks = {
        "a": _add_person_task(manager, "task_a", "usr_a", conversation_id="conv_a", roles=("member",)),
        "b": _add_person_task(manager, "task_b", "usr_b", conversation_id="conv_b", roles=("member",)),
        "admin": _add_person_task(manager, "task_admin", "usr_admin", conversation_id="conv_admin", roles=("admin",)),
        "system": _add_no_person_task(manager, "task_system"),
    }
    made = {
        "a": _objective_from(manager, tasks["a"], "Person A's Objective"),
        "b": _objective_from(manager, tasks["b"], "Person B's Objective"),
        "team": _objective_from(manager, tasks["system"], "The team's Objective"),
    }
    assert made["a"].owner_canonical_user_id == "usr_a"
    assert made["team"].owner_canonical_user_id is None
    return manager, tasks, made


def test_a_member_sees_their_own_and_the_teams_objectives_only(_people_and_objectives, caplog) -> None:
    manager, tasks, made = _people_and_objectives
    a, b, team = made["a"], made["b"], made["team"]
    _act_as(manager, tasks["a"])

    assert _listed(include_closed=True) == {a.objective_id, team.objective_id}
    assert tool_json(objectives(action="get", objective_id=team.objective_id))["objective_id"] == team.objective_id
    # Another person's Objective is refused as if it did not exist, however it is named.
    with caplog.at_level("INFO", logger="access_control.ownership"):
        by_id = tool_json(objectives(action="get", objective_id=b.objective_id))
    assert (by_id["objective"], by_id["error"]) == (None, _NO_OBJECTIVE)
    assert f"resource_id={b.objective_id}" in caplog.text and "event=private_access_refused" in caplog.text
    assert tool_json(objectives(action="get", plan_id=b.current_plan_id))["error"] == _NO_OBJECTIVE
    assert tool_json(objectives(action="get", task_id=tasks["b"].task_id))["error"] == _NO_OBJECTIVE

    refused = tool_json(
        objectives(action="update_progress", expected_version=_v(manager, b.objective_id), objective_id=b.objective_id, progress_summary="Changed by A.")
    )
    assert refused["error"] == _NO_OBJECTIVE
    assert manager.objective_coordinator.get_objective(b.objective_id).progress_summary != "Changed by A."
    assert tool_json(objectives(action="update_progress", expected_version=_v(manager, a.objective_id), objective_id=a.objective_id, progress_summary="Mine."))[
        "objective"
    ]["progress_summary"] == "Mine."
    assert tool_json(start_objective_task(work_brief="Continue B.", objective_id=b.objective_id))["error"] == _NO_OBJECTIVE
    heartbeat = tool_json(add_heartbeat_item(instruction="Check B.", objective_id=b.objective_id))
    assert "Unknown Objective" in heartbeat["error"]
    assert manager.objective_coordinator.get_objective(b.objective_id).heartbeat_links == []


def test_a_member_reads_but_does_not_change_the_teams_objectives(_people_and_objectives) -> None:
    manager, tasks, made = _people_and_objectives
    team = made["team"]
    _act_as(manager, tasks["a"])

    paused = tool_json(objectives(action="update_status", expected_version=_v(manager, team.objective_id), objective_id=team.objective_id, status="paused", summary="A pauses it."))
    assert paused["error"] == _NO_OBJECTIVE
    assert manager.objective_coordinator.get_objective(team.objective_id).status.value == "active"
    continued = tool_json(start_objective_task(work_brief="Continue the team's.", objective_id=team.objective_id))
    assert continued["error"] == _NO_OBJECTIVE


def test_a_task_without_a_verified_identity_reaches_no_objective(_people_and_objectives, caplog) -> None:
    manager, _tasks, made = _people_and_objectives
    _act_as(manager, _add_no_person_task(manager, "task_unsigned", signed=False))

    with caplog.at_level("WARNING", logger="custom_tools.providers._runtime"):
        assert _listed(include_closed=True) == set()
        refused = tool_json(objectives(action="update_progress", expected_version=_v(manager, made["team"].objective_id), objective_id=made["team"].objective_id, progress_summary="?"))
    assert refused["error"] == _NO_OBJECTIVE
    assert "event=task_identity_unverified" in caplog.text


def _break_objective_saves(monkeypatch: pytest.MonkeyPatch, manager: TaskManager) -> None:
    """Every Objective write fails, as when the database is locked or the disk is full."""

    def fail(*_args, **_kwargs) -> None:
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(manager.objective_repository, "insert_objective", fail)
    monkeypatch.setattr(manager.objective_repository, "change_objective", fail)


def _not_saved(objective_id: str) -> str:
    return (
        f"The change to Objective {objective_id} was not saved. "
        "Try again later; if it keeps failing, tell the person."
    )


def _recurring_objective_with_schedule(manager: TaskManager, agent: _FakeAgent) -> tuple[str, str]:
    created = tool_json(
        create_objective(
            title="Check the feed",
            desired_outcome="The feed is checked every minute.",
            why="Recurring work belongs to one Objective.",
            horizon="recurring",
        )
    )
    scheduled = tool_json(
        create_scheduled_job(instruction="Check the feed.", schedule_name="feed", interval_seconds=60)
    )
    return created["objective_id"], scheduled["schedule_id"]
