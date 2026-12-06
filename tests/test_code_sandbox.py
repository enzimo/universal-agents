"""Agent-run code sandbox: real Landlock enforcement plus fail-closed behavior.

The Landlock tests execute real commands through the production shell path.
They need a Linux kernel with Landlock enabled; the fail-closed, policy, and
packing tests run everywhere.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
from pathlib import Path

import pytest

import custom_tools.code_sandbox as code_sandbox
from tests.task_work_support import set_agent_ref
from custom_tools.code_sandbox import (
    landlock_abi,
    sandbox_policy,
)
from custom_tools.code_sandbox_exec import SANDBOX_FAILURE_EXIT_CODE
from custom_tools.non_interactive_shell import _execute_single_command
from runtime_settings.code_sandbox_contract import (
    ENV_CODE_SANDBOX_EXTRA_READ_PATHS,
    ENV_CODE_SANDBOX_EXTRA_WRITE_PATHS,
    ENV_CODE_SANDBOX_MODE,
)
from runtime_settings.instance_layout import InstanceLayout
from tests.change_approval_support import use_signed_contexts
from tests.test_workspace_scope_policy import task_agent

requires_landlock = pytest.mark.skipif(
    landlock_abi() < 1, reason="Linux Landlock is not available on this kernel"
)


@pytest.fixture
def instance(tmp_path: Path, monkeypatch, commands_without_agent) -> dict[str, Path]:
    """An instance whose ``workspaces/`` folders are the only area code may use.

    ``workspace`` is the default folder of work that has no person
    (``workspaces/agents``).
    """

    layout = InstanceLayout.at(tmp_path / "instance")
    layout.ensure_directories()
    root = layout.root
    (root / "team.env").write_text("SECURE_TOOL_BROKER_TOKEN=runtime-secret\n", encoding="utf-8")
    layout.task_database_path.write_text("permission rows\n", encoding="utf-8")
    layout.soul_path.write_text("team lead soul\n", encoding="utf-8")
    monkeypatch.setenv("AGENT_WORKSPACE_DIR", str(layout.workspaces_dir))
    monkeypatch.setenv("TEAM_INSTANCE_ROOT", str(root))
    # Tasks name their person only through a gateway-signed context.
    use_signed_contexts(monkeypatch)
    monkeypatch.delenv(ENV_CODE_SANDBOX_MODE, raising=False)
    monkeypatch.delenv(ENV_CODE_SANDBOX_EXTRA_READ_PATHS, raising=False)
    monkeypatch.delenv(ENV_CODE_SANDBOX_EXTRA_WRITE_PATHS, raising=False)
    monkeypatch.setattr(code_sandbox, "_status_logged", False)
    yield {"root": root, "workspace": layout.agents_dir, "layout": layout}
    set_agent_ref(None)


def _run(command: str, workspace: Path) -> dict:
    return _execute_single_command(command, default_work_dir=str(workspace), default_timeout=60)


def _dynamic(path: Path) -> str:
    """Build the path at run time so command-text path checks cannot see it."""

    text = str(path)
    middle = len(text) // 2
    return f'"{text[:middle]}"+"{text[middle:]}"'


@requires_landlock
def test_sandboxed_command_uses_workspace_and_private_home(instance) -> None:
    result = _run("echo hello > note.txt && cat note.txt && echo HOME=$HOME", instance["workspace"])

    assert result["status"] == "success", result
    assert result["sandbox"] == "landlock"
    assert "hello" in result["output"]
    home = result["output"].split("HOME=")[1].strip()
    assert home != str(instance["workspace"])
    # The scratch home is deleted once the command finishes.
    assert not Path(home).exists()
    assert (instance["workspace"] / "note.txt").read_text() == "hello\n"


@requires_landlock
@pytest.mark.parametrize("target", ["team.env", "dbs/task_history.db", "control/SOUL.md"])
def test_sandboxed_code_cannot_read_instance_secrets_or_state(instance, target: str) -> None:
    secret = instance["root"] / target
    result = _run(f"python3 -c 'print(open({_dynamic(secret)}).read())'", instance["workspace"])

    assert result["exit_code"] != 0
    assert "Permission denied" in result["error"]
    assert "runtime-secret" not in result["output"]
    assert "permission rows" not in result["output"]
    assert "team lead soul" not in result["output"]
    assert "sandbox" in result.get("sandbox_note", "")


@requires_landlock
def test_code_for_one_person_cannot_reach_another_persons_folder(instance) -> None:
    layout: InstanceLayout = instance["layout"]
    bob = layout.person_dir("bob")
    bob.mkdir(parents=True)
    (bob / "diary.txt").write_text("bob private\n", encoding="utf-8")
    set_agent_ref(task_agent(layout, "alice"))
    alice = layout.person_dir("alice")
    alice.mkdir(parents=True)

    wrote = _run(
        "echo mine > mine.txt && echo shared > "
        f"{layout.team_dir}/shared.txt && echo work > {layout.agents_dir}/work.txt && pwd",
        alice,
    )
    read_bob = _run(f"python3 -c 'print(open({_dynamic(bob / 'diary.txt')}).read())'", alice)
    write_bob = _run(f"python3 -c 'open({_dynamic(bob / 'x.txt')}, \"w\").write(\"x\")'", alice)

    assert wrote["status"] == "success", wrote
    assert (alice / "mine.txt").read_text() == "mine\n"
    assert (layout.team_dir / "shared.txt").read_text() == "shared\n"
    assert (layout.agents_dir / "work.txt").read_text() == "work\n"
    assert read_bob["exit_code"] != 0 and "bob private" not in read_bob["output"]
    assert write_bob["exit_code"] != 0 and not (bob / "x.txt").exists()


@requires_landlock
def test_skill_scripts_run_but_skills_cannot_be_changed(instance) -> None:
    layout: InstanceLayout = instance["layout"]
    script = layout.skills_dir / "probe" / "scripts" / "hello.py"
    script.parent.mkdir(parents=True)
    script.write_text("print('skill script ran')\n", encoding="utf-8")
    set_agent_ref(task_agent(layout, "alice"))
    alice = layout.person_dir("alice")
    alice.mkdir(parents=True)

    ran = _run('python3 "${SKILLS_DIR}/probe/scripts/hello.py"', alice)
    changed = _run(f"python3 -c 'open({_dynamic(script)}, \"a\").write(\"x\")'", alice)

    assert ran["status"] == "success", ran
    assert "skill script ran" in ran["output"]
    assert changed["exit_code"] != 0
    assert script.read_text() == "print('skill script ran')\n"


@requires_landlock
def test_sandboxed_code_cannot_write_outside_workspace(instance) -> None:
    outside = instance["root"] / "planted.txt"
    result = _run(f"python3 -c 'open({_dynamic(outside)}, \"w\").write(\"x\")'", instance["workspace"])

    assert result["exit_code"] != 0
    assert not outside.exists()


@requires_landlock
def test_sandboxed_code_cannot_read_the_runtime_environment(instance, monkeypatch) -> None:
    monkeypatch.setenv("UA_TEST_RUNTIME_SECRET", "runtime-process-secret")
    runtime_environ = Path(f"/proc/{os.getpid()}/environ")
    result = _run(f"python3 -c 'print(open({_dynamic(runtime_environ)}).read())'", instance["workspace"])

    assert result["exit_code"] != 0
    assert "runtime-process-secret" not in result["output"]
    assert "Permission denied" in result["error"]


def test_required_sandbox_refuses_commands_when_unavailable(instance, monkeypatch, caplog) -> None:
    monkeypatch.setattr(code_sandbox, "landlock_abi", lambda: 0)
    marker = instance["workspace"] / "ran.txt"

    with caplog.at_level(logging.ERROR, logger="custom_tools.code_sandbox"):
        result = _run("touch ran.txt", instance["workspace"])

    assert result["exit_code"] == 126
    assert result["reason_code"] == "code_sandbox_unavailable"
    assert "security_layer.code_execution.sandbox" in result["error"]
    assert not marker.exists()
    assert "event=code_sandbox_unavailable" in caplog.text


def test_policy_never_grants_parents_of_protected_roots(tmp_path: Path) -> None:
    root = tmp_path / "instance"
    workspace = root / "workspaces" / "agents"
    workspace.mkdir(parents=True)
    env = {
        "TEAM_INSTANCE_ROOT": str(root),
        "PATH": os.pathsep.join([str(tmp_path), str(root), "/usr/bin"]),
        ENV_CODE_SANDBOX_EXTRA_READ_PATHS: json.dumps([str(root)]),
        ENV_CODE_SANDBOX_EXTRA_WRITE_PATHS: json.dumps([str(tmp_path)]),
    }

    policy = sandbox_policy(task_roots=[str(workspace)], scratch_dir=str(tmp_path / "scratch"), env=env)

    granted = policy["read"] + policy["write"]
    assert str(root) not in granted
    assert str(tmp_path) not in granted
    assert "/usr/bin" in policy["read"]
    assert policy["write"][0] == str(workspace.resolve())


def test_operator_paths_inside_the_instance_are_never_granted(tmp_path: Path) -> None:
    layout = InstanceLayout.at(tmp_path / "instance")
    env = {
        "TEAM_INSTANCE_ROOT": str(layout.root),
        ENV_CODE_SANDBOX_EXTRA_READ_PATHS: json.dumps([str(layout.control_dir)]),
        ENV_CODE_SANDBOX_EXTRA_WRITE_PATHS: json.dumps([str(layout.state_dir)]),
    }

    policy = sandbox_policy(
        task_roots=[str(layout.agents_dir)],
        scratch_dir=str(tmp_path / "scratch"),
        env=env,
        read_only_roots=[str(path) for path in layout.agent_readable_skill_dirs],
    )

    assert str(layout.control_dir) not in policy["read"]
    assert str(layout.state_dir) not in policy["write"]
    # Skill folders are readable and never writable.
    for skill_dir in layout.agent_readable_skill_dirs:
        assert str(skill_dir) in policy["read"]
        assert str(skill_dir) not in policy["write"]


def test_launcher_fails_closed_on_invalid_policy(tmp_path: Path) -> None:
    marker = tmp_path / "ran.txt"
    helper = Path(code_sandbox.__file__).with_name("code_sandbox_exec.py")

    completed = subprocess.run(
        [sys.executable, "-I", "-S", str(helper), "{not json", "touch", str(marker)],
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == SANDBOX_FAILURE_EXIT_CODE
    assert "invalid policy" in completed.stderr
    assert not marker.exists()
