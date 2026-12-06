from __future__ import annotations

import os
from pathlib import Path

import pytest

from assistant_gateway.application.workspace_browser import (
    GatewayWorkspaceAccess,
    WebsiteWorkspaceBrowser,
    WorkspacePathNotFoundError,
    WorkspacePathRejectedError,
    WorkspacePathTypeError,
)
from assistant_gateway.runtime_ports import OwnershipPrivateResourceAuthorizer


ADMIN_ACCESS = GatewayWorkspaceAccess(
    canonical_user_id="usr_admin",
    roles=("admin",),
)


def _browser(workspace_root: Path) -> WebsiteWorkspaceBrowser:
    return WebsiteWorkspaceBrowser(
        workspace_root=workspace_root,
        authorizer=OwnershipPrivateResourceAuthorizer(),
        team_id="team_1",
    )


def test_workspace_browser_rejects_traversal_secrets_symlinks_and_shared_files_for_members(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "notes.txt").write_text("shared notes", encoding="utf-8")
    outside = tmp_path / "outside.txt"
    outside.write_text("outside", encoding="utf-8")
    os.symlink(outside, workspace / "escape.txt")
    browser = _browser(workspace)
    member = GatewayWorkspaceAccess("usr_member", ("member",))

    # Members may open the top level, which lists only users/ and team/ (both absent here).
    assert browser.list_directory(access=member, path="").entries == ()
    with pytest.raises(PermissionError, match="own folder and team/"):
        browser.inspect_file(access=member, path="notes.txt")
    with pytest.raises(WorkspacePathRejectedError, match="traversal"):
        browser.inspect_file(access=ADMIN_ACCESS, path="../outside.txt")
    with pytest.raises(WorkspacePathRejectedError, match="not available"):
        browser.inspect_file(access=ADMIN_ACCESS, path="debug.env")
    with pytest.raises(WorkspacePathRejectedError, match="opened safely"):
        browser.inspect_file(access=ADMIN_ACCESS, path="escape.txt")
    assert "escape.txt" not in {
        entry.name
        for entry in browser.list_directory(access=ADMIN_ACCESS, path="").entries
    }


def test_workspace_browser_rejects_hard_links_to_files_outside_the_workspace(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("outside", encoding="utf-8")
    os.link(outside, workspace / "hard-link.txt")
    browser = _browser(workspace)

    assert "hard-link.txt" not in {
        entry.name
        for entry in browser.list_directory(access=ADMIN_ACCESS, path="").entries
    }
    with pytest.raises(WorkspacePathRejectedError, match="Multi-linked"):
        browser.inspect_file(access=ADMIN_ACCESS, path="hard-link.txt")


def test_workspace_browser_shows_each_person_their_own_folder_and_team(
    tmp_path: Path,
) -> None:
    """Members browse users/<me>/ and team/; administrators also see agents/."""

    from runtime_settings.instance_layout import InstanceLayout

    layout = InstanceLayout.at(tmp_path / "instance")
    layout.ensure_directories()
    for person in ("usr_admin", "usr_other"):
        layout.person_dir(person).mkdir(parents=True)
        (layout.person_dir(person) / "notes.md").write_text(person, encoding="utf-8")
    (layout.team_dir / "shared.md").write_text("shared", encoding="utf-8")
    (layout.team_dir / "page.html").write_text("<h1>Team page</h1>", encoding="utf-8")
    (layout.agents_dir / "maintenance.log").write_text("agent log", encoding="utf-8")
    browser = _browser(layout.workspaces_dir)

    top = browser.list_directory(access=ADMIN_ACCESS, path="")
    users = browser.list_directory(access=ADMIN_ACCESS, path="users")

    assert {entry.name for entry in top.entries} == {"users", "team", "agents"}
    assert [entry.name for entry in users.entries] == ["usr_admin"]
    assert browser.inspect_file(access=ADMIN_ACCESS, path="users/usr_admin/notes.md")
    assert browser.inspect_file(access=ADMIN_ACCESS, path="team/shared.md")
    assert browser.inspect_file(access=ADMIN_ACCESS, path="agents/maintenance.log")
    with pytest.raises(WorkspacePathRejectedError, match="private"):
        browser.list_directory(access=ADMIN_ACCESS, path="users/usr_other")
    with pytest.raises(WorkspacePathRejectedError, match="private"):
        browser.read_file_content(access=ADMIN_ACCESS, path="users/usr_other/notes.md")
    with pytest.raises(WorkspacePathRejectedError, match="private"):
        browser.open_file_download(access=ADMIN_ACCESS, path="users/usr_other/notes.md")

    member = GatewayWorkspaceAccess("usr_other", ("member",))
    member_top = browser.list_directory(access=member, path="")
    member_users = browser.list_directory(access=member, path="users")
    member_team = browser.list_directory(access=member, path="team")

    assert {entry.name for entry in member_top.entries} == {"users", "team"}
    assert [entry.name for entry in member_users.entries] == ["usr_other"]
    assert "shared.md" in {entry.name for entry in member_team.entries}
    own_notes = browser.inspect_file(access=member, path="users/usr_other/notes.md")
    assert own_notes.content == "usr_other"
    team_notes = browser.inspect_file(access=member, path="team/shared.md")
    assert team_notes.content == "shared"
    team_html_preview = browser.read_file_content(access=member, path="team/page.html")
    assert team_html_preview.preview_kind == "html"
    assert team_html_preview.content == b"<h1>Team page</h1>"
    with browser.open_file_download(access=member, path="team/shared.md") as download:
        assert download.read_at(0, 64) == b"shared"
        assert download.content_type == "text/markdown"
    with pytest.raises(PermissionError, match="agents/ is for administrators"):
        browser.list_directory(access=member, path="agents")
    with pytest.raises(PermissionError, match="agents/ is for administrators"):
        browser.inspect_file(access=member, path="agents/maintenance.log")
    with pytest.raises(PermissionError, match="agents/ is for administrators"):
        browser.read_file_content(access=member, path="agents/maintenance.log")
    with pytest.raises(PermissionError, match="agents/ is for administrators"):
        browser.open_file_download(access=member, path="agents/maintenance.log")
    with pytest.raises(WorkspacePathRejectedError, match="private"):
        browser.inspect_file(access=member, path="users/usr_admin/notes.md")
    with pytest.raises(WorkspacePathRejectedError, match="private"):
        browser.open_file_download(access=member, path="users/usr_admin/notes.md")


def test_workspace_browser_open_file_download_refuses_unsafe_targets(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "folder").mkdir()
    (workspace / ".git").mkdir()
    (workspace / ".git" / "config").write_text("git", encoding="utf-8")
    (workspace / ".env").write_text("SECRET=1", encoding="utf-8")
    outside = tmp_path / "outside.txt"
    outside.write_text("outside", encoding="utf-8")
    os.symlink(outside, workspace / "link.txt")
    os.link(outside, workspace / "hardlink.txt")
    browser = _browser(workspace)

    with pytest.raises(WorkspacePathTypeError, match="regular file"):
        browser.open_file_download(access=ADMIN_ACCESS, path="folder")
    with pytest.raises(WorkspacePathNotFoundError):
        browser.open_file_download(access=ADMIN_ACCESS, path="missing.bin")
    with pytest.raises(WorkspacePathRejectedError, match="traversal"):
        browser.open_file_download(access=ADMIN_ACCESS, path="../outside.txt")
    with pytest.raises(WorkspacePathRejectedError, match="not available"):
        browser.open_file_download(access=ADMIN_ACCESS, path=".env")
    with pytest.raises(WorkspacePathRejectedError, match="not available"):
        browser.open_file_download(access=ADMIN_ACCESS, path=".git/config")
    with pytest.raises(WorkspacePathRejectedError, match="opened safely"):
        browser.open_file_download(access=ADMIN_ACCESS, path="link.txt")
    with pytest.raises(WorkspacePathRejectedError, match="Multi-linked"):
        browser.open_file_download(access=ADMIN_ACCESS, path="hardlink.txt")
