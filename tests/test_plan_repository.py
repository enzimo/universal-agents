import logging
from pathlib import Path

from custom_messages.records.plans import PlanRecord
from storage.config import resolve_storage_settings
from storage.plan_repository import create_plan_repository


def test_plan_repository_scopes_same_plan_id_by_owner(tmp_path: Path) -> None:
    settings = resolve_storage_settings(
        {"backend": "sqlite", "sqlite": {"path": "runtime/task_history.db"}},
        base_dir=str(tmp_path),
    )
    repo = create_plan_repository(settings, logger=logging.getLogger("test"))

    repo.save_plan(
        PlanRecord(
            plan_id="plan_id_shared",
            owner_agent_id="manager_agent",
            root_task_id="task_parent",
            plan_summary="Manager plan",
        )
    )
    repo.save_plan(
        PlanRecord(
            plan_id="plan_id_shared",
            owner_agent_id="manager_agent_b",
            root_task_id="task_child",
            plan_summary="Second manager plan",
        )
    )

    manager_plan = repo.get_plan(
        "plan_id_shared",
        owner_agent_id="manager_agent",
    )
    second_manager_plan = repo.get_plan(
        "plan_id_shared",
        owner_agent_id="manager_agent_b",
    )

    assert manager_plan is not None
    assert second_manager_plan is not None
    assert manager_plan.root_task_id == "task_parent"
    assert second_manager_plan.root_task_id == "task_child"
