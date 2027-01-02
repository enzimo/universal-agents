"""Instance layout, person folders, and old-layout detection on real folders."""


import pytest

from ua_kernel.instance_layout import (
    InstanceLayout,
    person_folder_name,
    workspace_scope,
)


@pytest.mark.parametrize("person", ["User", "Ada Lovelace", "../../etc", "a/b", "é", "x" * 90])
def test_other_ids_become_slug_plus_hash(person):
    name = person_folder_name(person)
    assert "-" in name and "/" not in name and ".." not in name
    assert name == person_folder_name(person)
    assert len(name) <= 37


def test_person_folders_never_collide():
    names = {person_folder_name(person) for person in ("User", "user", "USER", "user-1")}
    assert len(names) == 4


def test_scope_for_person_and_for_no_person(tmp_path):
    layout = InstanceLayout.at(tmp_path)
    scope = layout.scope_for("usr_aaaaaaaaaaaa")
    assert scope.home == layout.users_dir / "usr_aaaaaaaaaaaa"
    assert scope.roots == (scope.home, layout.team_dir, layout.agents_dir)
    assert not scope.contains(layout.users_dir / "usr_bbbbbbbbbbbb" / "notes.md")
    assert scope.contains(layout.team_dir / "shared" / "x.md")
    system = workspace_scope(layout.workspaces_dir, None)
    assert system.home == layout.agents_dir
    assert not system.contains(layout.users_dir / "usr_aaaaaaaaaaaa")


def test_instance_private_paths(tmp_path):
    layout = InstanceLayout.at(tmp_path)
    for private in (
        layout.soul_path,
        layout.task_database_path,
        layout.tool_results_dir,
        tmp_path / "team.env",
        tmp_path / "broker_credentials" / "x",
        tmp_path,
    ):
        assert layout.is_instance_private(private), private
    for reachable in (layout.workspaces_dir, layout.team_dir / "a", tmp_path.parent / "elsewhere"):
        assert not layout.is_instance_private(reachable), reachable


def test_fixed_locations_outside_the_agent_areas(tmp_path):
    """MCP, installed-permission, team tool, sign-in and export locations come from the root, never a setting."""

    layout = InstanceLayout.at(tmp_path)
    root = tmp_path.resolve()
    expected = {
        layout.mcp_connections_dir: root / "runtime" / "mcp-connections",
        layout.mcp_hosting_definitions_dir: root / "runtime" / "mcp-hosting" / "definitions",
        layout.mcp_hosting_state_dir: root / "runtime" / "mcp-hosting" / "state",
        layout.installed_permissions_dir: root / "runtime" / "installed-permissions",
        layout.instance_tools_dir: root / "control" / "access" / "tools",
        layout.auth_dir: root / "auth",
        layout.openai_codex_auth_path: root / "auth" / "openai_codex_auth.json",
        layout.xai_oauth_auth_path: root / "auth" / "xai_oauth_auth.json",
        # /upgrade: the exports and the supervisor's requests.
        layout.exports_dir: root / "exports",
        layout.team_export_requests_dir: root / "runtime" / "team-export" / "requests",
        layout.ssh_ephemeral_dir: root / "runtime" / "ssh-ephemeral",
        layout.converted_documents_dir: root / "state" / "converted_documents",
    }
    for actual, wanted in expected.items():
        assert actual == wanted
        # No agent tool or sandboxed code may reach any of them.
        assert layout.is_instance_private(actual), actual
        assert layout.agent_readable_skill_dir_of(actual) is None, actual


def _old_instance(root):
    workspace = root / "workspace"
    (workspace / "dbs" / "conversation_artifacts" / "c1").mkdir(parents=True)
    (workspace / "dbs" / "task_history.db").write_text("db")
    (workspace / "SOUL.md").write_text("soul")
    (workspace / "TEAM_AGENTS.yaml").write_text("roster")
    (workspace / "agent_bundles" / "team_lead_generated" / "X").mkdir(parents=True)
    (workspace / "artifacts" / "tool_results" / "t1").mkdir(parents=True)
    (workspace / "artifacts" / "web_research" / "t1").mkdir(parents=True)
    (workspace / "notes.md").write_text("team notes")
    return workspace
