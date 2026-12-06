from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest


from custom_tools.python_env_tool import inspect_python_source, python_env
from tests.tool_stop_support import tool_context
from tests.task_work_support import set_agent_ref
from runtime_settings.instance_layout import InstanceLayout


def _payload(result: dict) -> dict:
    return json.loads(result["content"][1]["text"])


def _python_wrapper(workspace: Path) -> Path:
    wrapper = workspace / "bin" / "python"
    wrapper.parent.mkdir(parents=True, exist_ok=True)
    wrapper.write_text(f"#!/bin/sh\nexec {sys.executable!r} \"$@\"\n", encoding="utf-8")
    wrapper.chmod(0o755)
    return wrapper


@pytest.fixture(autouse=True)
def _no_agent_reference(commands_without_agent):
    set_agent_ref(None)
    yield
    set_agent_ref(None)


def _instance_layout(tmp_path: Path, monkeypatch) -> InstanceLayout:
    """An instance whose ``workspaces/`` area is the agent's working area.

    With no agent reference the task works for no person, so its default
    folder, and the home of its Python environments, is ``workspaces/agents``.
    """

    layout = InstanceLayout.at(tmp_path / "instance")
    layout.ensure_directories()
    monkeypatch.setenv("AGENT_WORKSPACE_DIR", str(layout.workspaces_dir))
    monkeypatch.setenv("TEAM_INSTANCE_ROOT", str(layout.root))
    return layout


def _configure_workspace(tmp_path: Path, monkeypatch) -> Path:
    workspace = _instance_layout(tmp_path, monkeypatch).agents_dir
    python_wrapper = _python_wrapper(workspace)
    monkeypatch.setenv("PYTHON_ENV_PYTHON", str(python_wrapper))
    monkeypatch.setenv("SECURITY_LAYER_MODE", "broker")
    return workspace


def test_python_env_inspection_reports_syntax_errors_and_risky_calls() -> None:
    syntax = inspect_python_source("def broken(:\n")
    assert syntax["status"] == "error"
    assert "SyntaxError" in syntax["errors"][0]

    risky = inspect_python_source("import subprocess\nsubprocess.run(['echo', 'ok'])\n")
    assert risky["status"] == "ok"
    assert any("subprocess" in warning for warning in risky["warnings"])


def test_python_env_rejects_protected_runtime_control_references(
    tmp_path: Path, monkeypatch
) -> None:
    _configure_workspace(tmp_path, monkeypatch)
    layout = InstanceLayout.at(tmp_path / "instance")
    assert python_env._tool_func(tool_context=tool_context(), action="create", env_name="demo")["status"] == "success"
    # Inspection refuses literal references to the instance's private areas
    # (here the startup roster in control/); the code sandbox is the boundary
    # for paths built at run time.
    source = (
        "from pathlib import Path\n"
        f"Path({str(layout.team_composition_path)!r}).write_text('changed', encoding='utf-8')\n"
    )
    write_result = python_env._tool_func(
        tool_context=tool_context(),
        action="write_file",
        env_name="demo",
        path="src/main.py",
        code=source,
    )
    run_result = python_env._tool_func(
        tool_context=tool_context(),
        action="run",
        env_name="demo",
        path="src/main.py",
    )

    assert write_result["status"] == "error"
    assert _payload(write_result)["inspection"]["status"] == "error"
    assert run_result["status"] == "error"
    assert "inspection failed" in _payload(run_result)["command_result"]["error"]
    assert not layout.team_composition_path.exists()
