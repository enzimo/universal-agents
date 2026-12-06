"""Requests keep default code apart; explicit names allow deliberate reuse."""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
from datetime import datetime, timedelta, timezone


import python_env_lifecycle as lifecycle
from custom_tools import python_env_tool
from tests.task_work_support import set_agent_ref, use_agent
from tests.test_workspace_scope_policy import layout as _scope_layout, task_agent
from tests.tool_stop_support import tool_context

layout = _scope_layout


def _fake_create(env_name, env_dir, **kwargs):
    # File isolation does not depend on pip or the host's venv implementation.
    if kwargs.get("recreate"):
        python_env_tool.file_access.remove_tree(env_dir)
    python_env_tool._ensure_env_dirs(env_dir)
    python_env_tool.file_access.make_directories(env_dir / ".venv")
    return {"manifest": {}, "command_result": None}


def test_two_requests_with_default_settings_keep_their_code_apart(layout, monkeypatch):
    monkeypatch.setattr(python_env_tool, "_create_env", _fake_create)
    first, second = task_agent(layout, "alice"), task_agent(layout, "alice")
    task_infos = {
        "request-a": first.task_manager.get_task_info("task-1"),
        "request-b": second.task_manager.get_task_info("task-1"),
    }
    first.task_manager.get_task_info = task_infos.get
    first.task_manager.current_task_id = "request-a"  # the main lane stays on A
    paths = []
    for task_id, text in (("request-a", "print('request A')\n"), ("request-b", "print('request B')\n")):
        # Parallel lanes share the agent object and bind their own task work.
        use_agent(first, task_id)
        result = python_env_tool.python_env._tool_func(
            tool_context=tool_context(), action="write_file", content=text,
        )
        assert result["status"] == "success", result
        paths.append(python_env_tool._env_dir(None))
    assert (paths[0] / "src/main.py").read_text() == "print('request A')\n"
    assert paths[0] != paths[1]


def _write(agent, *, env_name=None):
    set_agent_ref(agent)
    result = python_env_tool.python_env._tool_func(
        tool_context=tool_context(), action="write_file", content="value = 1\n", env_name=env_name,
    )
    assert result["status"] == "success", result
    return python_env_tool._env_dir(env_name)


def _age(path, *, days=8):
    manifest = json.loads((path / lifecycle.MANIFEST_FILENAME).read_text())
    manifest[lifecycle.LAST_USED_FIELD] = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
    (path / lifecycle.MANIFEST_FILENAME).write_text(json.dumps(manifest))


def test_cleanup_removes_whole_defaults_and_preserves_named_and_recent_envs(layout, monkeypatch):
    monkeypatch.setattr(python_env_tool, "_create_env", _fake_create)
    old = _write(task_agent(layout, "alice"))
    named = _write(task_agent(layout, "alice"), env_name="report-tools")
    recent = _write(task_agent(layout, "alice"))
    for path in (old, named):
        _age(path)
    # Recent artifacts inside an unused environment go with the whole env.
    (old / "artifacts/result.txt").write_text("temporary result")
    legacy = layout.person_dir("alice") / "python_envs/default"
    legacy.mkdir()
    (legacy / "keep.txt").write_text("existing named environment")

    assert lifecycle.prune_request_environments(layout) == 1
    assert not old.exists()
    assert (named / "src/main.py").exists()
    assert (recent / "src/main.py").exists()
    assert (legacy / "keep.txt").exists()


_PRUNE_PROBE = """
import sys
from python_env_lifecycle import prune_request_environments
from runtime_settings.instance_layout import InstanceLayout
print(prune_request_environments(InstanceLayout.at(sys.argv[1])))
"""


def test_cleanup_refuses_a_pipe_manifest_and_continues(layout, monkeypatch):
    monkeypatch.setattr(python_env_tool, "_create_env", _fake_create)
    malformed = _write(task_agent(layout, "alice"))
    manifest = malformed / lifecycle.MANIFEST_FILENAME
    manifest.unlink()
    os.mkfifo(manifest)
    expired = _write(task_agent(layout, "alice"))
    _age(expired)

    # A subprocess deadline makes a regression fail without stranding a thread.
    removed = subprocess.run(
        [sys.executable, "-c", _PRUNE_PROBE, str(layout.root)],
        capture_output=True, text=True, timeout=5, check=True,
    )

    assert removed.stdout.strip() == "1"
    assert "python_env_prune_skipped" in removed.stderr
    assert "Not a regular file" in removed.stderr
    assert malformed.exists()
    assert not expired.exists()


def test_cleanup_never_follows_links_and_reports_bad_activity(layout, monkeypatch, caplog):
    monkeypatch.setattr(python_env_tool, "_create_env", _fake_create)
    path = _write(task_agent(layout, "alice"))
    _age(path)
    protected = layout.control_dir / "keep.txt"
    protected.write_text("keep")
    outside_link = path.parent / "request-linked-folder"
    outside_link.symlink_to(layout.control_dir, target_is_directory=True)
    (path / "linked-control").symlink_to(layout.control_dir, target_is_directory=True)
    assert lifecycle.prune_request_environments(layout) == 1
    assert protected.read_text() == "keep"
    assert outside_link.is_symlink()
    path = _write(task_agent(layout, "alice"))
    (path / lifecycle.MANIFEST_FILENAME).write_text(json.dumps({"request_default": True}))
    with caplog.at_level(logging.WARNING):
        assert lifecycle.prune_request_environments(layout) == 0
    assert path.exists()
    assert "python_env_prune_skipped" in caplog.text


def test_missing_verified_identity_requires_an_explicit_name(layout, monkeypatch):
    monkeypatch.setattr(python_env_tool, "_create_env", _fake_create)
    set_agent_ref(task_agent(layout, "alice", signed=False))
    result = python_env_tool.python_env._tool_func(tool_context=tool_context(), action="create")
    assert result["status"] == "error"
    assert "verified request" in result["content"][0]["text"]
