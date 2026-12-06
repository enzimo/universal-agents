import logging
from pathlib import Path


from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType
from storage.config import resolve_storage_settings
from storage.task_archive_repository import create_task_archive_repository


def test_task_archive_repository_scopes_same_task_id_per_owner(tmp_path: Path) -> None:
    settings = resolve_storage_settings(
        {"backend": "sqlite", "sqlite": {"path": "runtime/task_history.db"}},
        base_dir=str(tmp_path),
    )
    repo = create_task_archive_repository(settings, logger=logging.getLogger("test"))

    task_a = Task(task_id="shared_task", task_type=MessageMetaType.REQUEST, problem_statement="Agent A view")
    task_b = Task(task_id="shared_task", task_type=MessageMetaType.REQUEST, problem_statement="Agent B view")

    repo.save_completed_task(
        archive_id="agent_a::shared_task",
        task_id="shared_task",
        owner_agent_id="agent_a",
        owner_agent_name="Agent A",
        team_id="team_1",
        task_json=task_a.model_dump_json(),
        status="completed",
    )
    repo.save_completed_task(
        archive_id="agent_b::shared_task",
        task_id="shared_task",
        owner_agent_id="agent_b",
        owner_agent_name="Agent B",
        team_id="team_1",
        task_json=task_b.model_dump_json(),
        status="completed",
    )

    row_a = repo.get_archived_task("shared_task", owner_agent_id="agent_a", include_all_agents=False)
    row_b = repo.get_archived_task("shared_task", owner_agent_id="agent_b", include_all_agents=False)

    assert Task.model_validate_json(row_a.task_json).problem_statement == "Agent A view"
    assert Task.model_validate_json(row_b.task_json).problem_statement == "Agent B view"


def test_task_archive_repository_filters_by_owner_canonical_user_id(tmp_path: Path) -> None:
    settings = resolve_storage_settings(
        {"backend": "sqlite", "sqlite": {"path": "runtime/task_history.db"}},
        base_dir=str(tmp_path),
    )
    repo = create_task_archive_repository(settings, logger=logging.getLogger("test"))

    task_a = Task(task_id="task_a", task_type=MessageMetaType.REQUEST, problem_statement="User A task")
    task_b = Task(task_id="task_b", task_type=MessageMetaType.REQUEST, problem_statement="User B task")
    repo.save_completed_task(
        archive_id="agent_a::task_a",
        task_id="task_a",
        owner_agent_id="agent_a",
        owner_agent_name="Agent A",
        team_id="team_1",
        owner_canonical_user_id="usr_a",
        task_json=task_a.model_dump_json(),
        status="completed",
    )
    repo.save_completed_task(
        archive_id="agent_a::task_b",
        task_id="task_b",
        owner_agent_id="agent_a",
        owner_agent_name="Agent A",
        team_id="team_1",
        owner_canonical_user_id="usr_b",
        task_json=task_b.model_dump_json(),
        status="completed",
    )

    listed = repo.list_archived_tasks(
        limit=10,
        status=None,
        owner_agent_id="agent_a",
        include_all_agents=False,
        owner_canonical_user_id="usr_a",
    )
    hidden = repo.get_archived_task(
        "task_b",
        owner_agent_id="agent_a",
        include_all_agents=False,
        owner_canonical_user_id="usr_a",
    )

    assert [row.task_id for row in listed] == ["task_a"]
    assert listed[0].owner_canonical_user_id == "usr_a"
    assert hidden is None
