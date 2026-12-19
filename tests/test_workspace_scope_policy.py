"""Per-person folders and read-only skill folders for agent file tools.

Each tool call resolves its folders from the person its task works for
(custom_tools.workspace_scope), taken from the task's signed context. These
tests drive the real path policy with a minimal agent whose active task
carries a gateway-signed context for that person.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from custom_tools.path_policy import PERSON_WORKSPACE_DENIED, PROTECTED_RUNTIME_CONTROL_DENIED, TEAM_SKILL_READ_ONLY, ensure_allowed_path
from ua_kernel.ports.folder_sandbox import PathPolicyError
from tests.task_work_support import set_agent_ref
from custom_tools.workspace_scope import current_workspace_scope
from ua_kernel.instance_layout import InstanceLayout
from storage.config import resolve_storage_settings
from tests.broker_access_support import (
    forget_task_context_keys,
    signed_task_token,
    use_broker_authority_verifier,
)

TEAM = "team-files"


def task_agent(layout: InstanceLayout, person: str | None, *, signed: bool = True) -> SimpleNamespace:
    """An agent whose current task works for ``person`` (or for no person).

    ``signed=False`` names the person only in the unsigned message field, as a
    forged or damaged message would.
    """

    from datetime import datetime, timezone
    from storage.change_ledger import ChangeRequestStore

    context = signed_task_token(person, team_id=TEAM, roles=("member",)) if person else None
    storage_settings = resolve_storage_settings(
        {"backend": "sqlite", "sqlite": {"path": str(layout.root / "manager.db")}}
    )
    if signed and context is not None and person:
        ChangeRequestStore(storage_settings).open(
            team_id=TEAM,
            request_id=context.bound_to.request_id,
            person_id=person,
            now=datetime.now(timezone.utc),
        )
    meta = SimpleNamespace(
        gateway_context=(
            SimpleNamespace(canonical_user_id=person, task_context=context if signed else None) if person else None
        )
    )
    task_manager = SimpleNamespace(
        current_task_id="task-1",
        get_task_info=lambda _task_id: SimpleNamespace(meta=meta),
        storage_settings=storage_settings,
    )
    return SimpleNamespace(
        id="agent-files",
        team_id=TEAM,
        instance_root=str(layout.root),
        workspace_dir=str(layout.workspaces_dir),
        authorization_config={"enabled": False},
        task_manager=task_manager,
        test_task_id="task-1",  # the tool calls are this task's turn
    )


@pytest.fixture
def layout(tmp_path: Path, monkeypatch) -> InstanceLayout:
    layout = InstanceLayout.at(tmp_path / "instance")
    layout.ensure_directories()
    for person in ("alice", "bob"):
        layout.person_dir(person).mkdir(parents=True)
        (layout.person_dir(person) / "notes.txt").write_text(person, encoding="utf-8")
    layout.soul_path.write_text("soul", encoding="utf-8")
    (layout.skills_dir / "markitdown" / "scripts").mkdir(parents=True)
    (layout.skills_dir / "markitdown" / "SKILL.md").write_text("skill", encoding="utf-8")
    (layout.installed_skills_dir / "reviewed").mkdir(parents=True)
    (layout.skill_installation_dir / "plans").mkdir(parents=True)
    for name in ("TEAM_INSTANCE_ROOT", "TEAM_INSTANCE_CONFIG", "TOOL_DENY_PATHS"):
        monkeypatch.delenv(name, raising=False)
    forget_task_context_keys()
    use_broker_authority_verifier()
    yield layout
    set_agent_ref(None)
    forget_task_context_keys()


def as_person(layout: InstanceLayout, person: str | None) -> None:
    set_agent_ref(task_agent(layout, person))


def denied(path: str | Path, *, for_write: bool = False) -> str:
    with pytest.raises(PathPolicyError) as raised:
        ensure_allowed_path(str(path), for_write=for_write)
    return raised.value.reason_code


def test_another_persons_folder_is_private(layout):
    as_person(layout, "alice")

    assert denied(layout.person_dir("bob") / "notes.txt") == PERSON_WORKSPACE_DENIED
    assert denied(layout.users_dir) == PERSON_WORKSPACE_DENIED
    assert denied("../bob/notes.txt") == PERSON_WORKSPACE_DENIED


def test_work_for_no_person_cannot_open_any_persons_folder(layout):
    as_person(layout, None)

    assert current_workspace_scope().home == layout.agents_dir
    assert denied(layout.person_dir("alice") / "notes.txt") == PERSON_WORKSPACE_DENIED
    assert ensure_allowed_path("x.txt") == layout.agents_dir / "x.txt"


@pytest.mark.parametrize(
    "relative",
    ["control/SOUL.md", "dbs/task_history.db", "state/uploads/a.png", "team.env", "runtime/skill-installation/plans"],
)
def test_instance_private_areas_are_closed(layout, relative):
    as_person(layout, "alice")

    assert denied(layout.root / relative) == PROTECTED_RUNTIME_CONTROL_DENIED


def test_skill_folders_are_readable_not_writable(layout):
    as_person(layout, "alice")
    skill = layout.skills_dir / "markitdown" / "SKILL.md"
    reviewed = layout.installed_skills_dir / "reviewed"

    assert ensure_allowed_path(str(skill)) == skill
    assert ensure_allowed_path(str(reviewed)) == reviewed
    assert denied(skill, for_write=True) == TEAM_SKILL_READ_ONLY
    assert denied(reviewed / "SKILL.md", for_write=True) == TEAM_SKILL_READ_ONLY


def test_traversal_out_of_a_skill_folder_is_refused(layout):
    as_person(layout, "alice")

    assert denied(layout.skills_dir / ".." / "SOUL.md") == PROTECTED_RUNTIME_CONTROL_DENIED


def test_a_person_named_without_a_signed_context_gets_only_the_shared_folders(layout: InstanceLayout) -> None:
    set_agent_ref(task_agent(layout, "alice", signed=False))

    scope = current_workspace_scope()

    assert scope.person_id is None
    assert denied(layout.person_dir("alice") / "notes.txt") == PERSON_WORKSPACE_DENIED
