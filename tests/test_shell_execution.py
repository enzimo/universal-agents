from __future__ import annotations


import logging
from pathlib import Path

import pytest

from custom_tools.non_interactive_shell import (
    _execute_single_command,
    _validate_command_path_tokens,
)
from custom_agents.code_access import REASON_NO_AGENT, embedded_commands
from custom_tools.path_policy import PROTECTED_RUNTIME_CONTROL_DENIED, WORKSPACE_PATH_DENIED
from ua_kernel.ports.folder_sandbox import PathPolicyError
from ua_kernel.execution_constants import PROCESS_RUN_ID_ENV
from tests.task_work_support import set_agent_ref
from ua_kernel.instance_layout import InstanceLayout
from custom_tools.shell_execution import (
    ProcessRequest,
    run_process,
    validate_environment_keys,
)


@pytest.fixture
def agents_workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, commands_without_agent) -> Path:
    """The default folder of a task that works for no person.

    Agent shell commands may only run inside the task's folders under
    ``<instance_root>/workspaces``; with no agent reference the policy reads
    ``TEAM_INSTANCE_ROOT`` and ``AGENT_WORKSPACE_DIR``.
    """

    layout = InstanceLayout.at(tmp_path / "instance")
    layout.ensure_directories()
    monkeypatch.setenv("AGENT_WORKSPACE_DIR", str(layout.workspaces_dir))
    monkeypatch.setenv("TEAM_INSTANCE_ROOT", str(layout.root))
    set_agent_ref(None)
    yield layout.agents_dir
    set_agent_ref(None)


def test_process_supervisor_rejects_invalid_environment_names() -> None:
    with pytest.raises(ValueError, match="Invalid environment variable name"):
        validate_environment_keys({"INVALID-NAME": "value"})


def test_shell_path_validation_still_rejects_other_outside_paths(
    agents_workspace: Path,
) -> None:
    with pytest.raises(PathPolicyError, match="Path is outside this task's folders") as raised:
        _validate_command_path_tokens(
            "sed -n 1,20p /app/internal/SKILL.md",
            cwd=str(agents_workspace),
        )
    assert raised.value.reason_code == WORKSPACE_PATH_DENIED


def test_shell_path_validation_does_not_fail_open_on_comments_or_unmatched_quotes(
    agents_workspace: Path,
) -> None:
    instance_root = agents_workspace.parent.parent
    control_file = instance_root / "control" / "SOUL.md"

    with pytest.raises(PathPolicyError) as outside_exc:
        _validate_command_path_tokens("cat /etc/passwd # '", cwd=str(agents_workspace))
    assert outside_exc.value.reason_code == WORKSPACE_PATH_DENIED

    with pytest.raises(PathPolicyError) as control_comment_exc:
        _validate_command_path_tokens(f'cat {control_file} # "', cwd=str(agents_workspace))
    assert control_comment_exc.value.reason_code == PROTECTED_RUNTIME_CONTROL_DENIED

    with pytest.raises(PathPolicyError) as unclosed_exc:
        _validate_command_path_tokens(f'cat {control_file} "', cwd=str(agents_workspace))
    assert unclosed_exc.value.reason_code == PROTECTED_RUNTIME_CONTROL_DENIED

    with pytest.raises(PathPolicyError) as subshell_exc:
        _validate_command_path_tokens('sh -lc "cat /etc/passwd"', cwd=str(agents_workspace))
    assert subshell_exc.value.reason_code == WORKSPACE_PATH_DENIED

    # Benign comments with apostrophes and inline hashes stay allowed.
    _validate_command_path_tokens("echo 'ok' # don't fail", cwd=str(agents_workspace))
    _validate_command_path_tokens("echo foo#bar", cwd=str(agents_workspace))


# --- commands with no agent behind them ---------------------------------------


def _no_agent_instance(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    layout = InstanceLayout.at(tmp_path / "instance")
    layout.ensure_directories()
    monkeypatch.setenv("AGENT_WORKSPACE_DIR", str(layout.workspaces_dir))
    monkeypatch.setenv("TEAM_INSTANCE_ROOT", str(layout.root))
    monkeypatch.delenv(PROCESS_RUN_ID_ENV, raising=False)
    set_agent_ref(None)
    return layout.agents_dir


def test_a_command_with_no_agent_behind_it_is_refused(tmp_path: Path, monkeypatch, caplog) -> None:
    """Without an agent nothing decides what a command may reach, so it must not run."""

    folder = _no_agent_instance(tmp_path, monkeypatch)
    caplog.set_level(logging.ERROR, logger="custom_tools.non_interactive_shell")

    result = _execute_single_command("touch ran.txt", default_work_dir=str(folder), default_timeout=5)

    assert result["exit_code"] == 126 and result["reason_code"] == REASON_NO_AGENT
    assert not (folder / "ran.txt").exists()
    assert "event=code_refused_without_agent tool_id=code:shell reason=not_embedded" in caplog.text


def test_a_supervised_runtime_process_refuses_commands_without_an_agent_even_when_embedded(
    tmp_path: Path, monkeypatch, caplog
) -> None:
    folder = _no_agent_instance(tmp_path, monkeypatch)
    monkeypatch.setenv(PROCESS_RUN_ID_ENV, "run-under-the-supervisor")
    caplog.set_level(logging.ERROR, logger="custom_tools.non_interactive_shell")

    with embedded_commands():
        result = _execute_single_command("touch ran.txt", default_work_dir=str(folder), default_timeout=5)

    assert result["reason_code"] == REASON_NO_AGENT
    assert not (folder / "ran.txt").exists()
    assert "event=code_refused_without_agent tool_id=code:shell reason=runtime_process" in caplog.text


def test_commands_never_get_the_agent_process_run_variables(monkeypatch) -> None:
    """Only the agent process reads them; a command with them would look like a supervised agent process."""

    from custom_tools.non_interactive_shell import _build_env

    monkeypatch.setenv(PROCESS_RUN_ID_ENV, "run-1")
    monkeypatch.setenv("UA_PROCESS_RUN_PROVEN", "1")
    monkeypatch.setenv("UA_PROCESS_RUN_LOCK_FD", "9")
    monkeypatch.setenv("SHELL_PASSTHROUGH_ENV_ALLOWLIST", f"{PROCESS_RUN_ID_ENV},UA_PROCESS_RUN_PROVEN")
    monkeypatch.setenv("UA_KEPT_FOR_COMMANDS", "yes")

    env = _build_env()

    assert not [key for key in env if key.startswith("UA_PROCESS_RUN_")]
    assert env["UA_KEPT_FOR_COMMANDS"] == "yes"


def test_run_process_max_output_bytes_caps_streams_and_drains_cleanly(tmp_path: Path) -> None:
    import sys

    script = (
        "import sys\n"
        "sys.stdout.write('A' * 200_000)\n"
        "sys.stderr.write('B' * 200_000)\n"
    )
    capped = run_process(
        ProcessRequest(
            argv=(sys.executable, "-c", script),
            cwd=str(tmp_path),
            env={"PATH": "/usr/bin:/bin"},
            timeout_seconds=10.0,
            max_output_bytes=1024,
        )
    )
    assert capped.exit_code == 0
    assert capped.termination_reason == "exited"
    assert capped.output_truncated is True
    assert capped.stdout == "A" * 1024
    assert capped.stderr == "B" * 1024

    exact = run_process(
        ProcessRequest(
            argv=(sys.executable, "-c", "import sys; sys.stdout.write('X' * 128); sys.stderr.write('Y' * 64)"),
            cwd=str(tmp_path),
            env={"PATH": "/usr/bin:/bin"},
            timeout_seconds=10.0,
            max_output_bytes=128,
        )
    )
    assert exact.exit_code == 0
    assert exact.output_truncated is False
    assert exact.stdout == "X" * 128
    assert exact.stderr == "Y" * 64

    for bad in (0, -10, True, False):
        with pytest.raises(ValueError, match="max_output_bytes"):
            run_process(
                ProcessRequest(
                    argv=(sys.executable, "-c", "pass"),
                    cwd=str(tmp_path),
                    env={"PATH": "/usr/bin:/bin"},
                    timeout_seconds=10.0,
                    max_output_bytes=bad,  # type: ignore[arg-type]
                )
            )
