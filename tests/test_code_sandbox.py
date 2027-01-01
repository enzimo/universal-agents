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
    prepare_sandboxed_command,
    sandbox_policy,
)
from custom_tools.code_sandbox_exec import SANDBOX_FAILURE_EXIT_CODE
from custom_tools.non_interactive_shell import _execute_single_command
from runtime_settings.code_sandbox_contract import (
    CodeSandboxUnavailable,
    ENV_CODE_SANDBOX_EXTRA_READ_PATHS,
    ENV_CODE_SANDBOX_EXTRA_WRITE_PATHS,
    ENV_CODE_SANDBOX_MODE,
)
from ua_kernel.instance_layout import InstanceLayout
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


def test_sandbox_policy_drops_instance_private_and_symlinked_task_and_granted_read_roots(
    tmp_path: Path, caplog
) -> None:
    """Feature 2 + C01: sandbox_policy drops instance-private and symlinked roots independently."""

    layout = InstanceLayout.at(tmp_path / "instance")
    layout.ensure_directories()
    creds_dir = tmp_path / "broker-creds"
    creds_dir.mkdir()
    bob_dir = layout.person_dir("bob")
    bob_dir.mkdir(parents=True)
    alice_dir = layout.person_dir("alice")
    alice_dir.mkdir(parents=True)
    link_to_bob = alice_dir / "escape_bob"
    os.symlink(bob_dir, link_to_bob)
    link_to_control = layout.team_dir / "escape_control"
    os.symlink(layout.control_dir, link_to_control)
    outside = tmp_path / "outside"
    outside.mkdir()
    link_to_outside = layout.team_dir / "escape_outside"
    os.symlink(outside, link_to_outside)
    env = {
        "TEAM_INSTANCE_ROOT": str(layout.root),
        "SECURE_TOOL_BROKER_CREDENTIALS_DIR": str(creds_dir),
    }

    with caplog.at_level(logging.WARNING, logger="custom_tools.code_sandbox"):
        policy = sandbox_policy(
            task_roots=[
                str(layout.agents_dir),
                str(layout.control_dir),
                str(layout.root),
                str(creds_dir),
                str(link_to_bob),
                str(link_to_outside),
            ],
            granted_read_roots=[
                str(layout.team_dir),
                str(layout.control_dir),
                str(layout.dbs_dir),
                str(link_to_control),
            ],
            scratch_dir=str(tmp_path / "scratch"),
            env=env,
        )

    granted = policy["read"] + policy["write"]
    # Ordinary task folders stay mounted.
    assert str(layout.agents_dir) in policy["write"]
    assert str(layout.team_dir) in policy["read"]
    # Instance-private paths, instance root, credentials, and all link targets stay out.
    for forbidden in (
        layout.control_dir,
        layout.dbs_dir,
        layout.root,
        creds_dir,
        bob_dir,
        outside,
        link_to_bob,
        link_to_control,
        link_to_outside,
    ):
        assert str(forbidden) not in granted, f"{forbidden} must not be granted"
    messages = [record.getMessage() for record in caplog.records]
    assert any(
        "event=code_sandbox_path_skipped" in msg and f"kind=task_link path={link_to_bob}" in msg
        for msg in messages
    )
    assert any(
        "event=code_sandbox_path_skipped" in msg and f"kind=granted_read_link path={link_to_control}" in msg
        for msg in messages
    )
    assert any(
        "event=code_sandbox_path_skipped" in msg and f"kind=task path={layout.control_dir}" in msg
        for msg in messages
    )
    assert any(
        "event=code_sandbox_path_skipped" in msg and f"kind=granted_read path={layout.control_dir}" in msg
        for msg in messages
    )


@requires_landlock
@pytest.mark.parametrize("link_position", ["final", "intermediate"])
def test_landlock_helper_refuses_rule_path_with_symlink_component(
    tmp_path: Path, link_position: str
) -> None:
    """A3 (Feature 3): code_sandbox_exec refuses any rule path whose final or intermediate component is a link."""

    helper = Path(code_sandbox.__file__).with_name("code_sandbox_exec.py")
    outside = tmp_path / "outside"
    (outside / "sub").mkdir(parents=True)
    (outside / "sub" / "secret.txt").write_text("outside-secret\n", encoding="utf-8")
    # The marker lives in a writable folder without links, so a command that
    # ran despite the linked rule path could write it and fail the test.
    writable = Path(os.path.realpath(tmp_path)) / "writable"
    writable.mkdir()
    marker = writable / "ran.txt"
    base = tmp_path / "base"
    base.mkdir()
    if link_position == "final":
        rule_path = base / "project"
        os.symlink(outside, rule_path)
    else:
        os.symlink(outside, base / "mid")
        rule_path = base / "mid" / "sub"

    def run_helper(write_paths: list[str]) -> subprocess.CompletedProcess[str]:
        policy = {
            "read": list(dict.fromkeys(os.path.realpath(p) for p in code_sandbox.SYSTEM_READ_PATHS)),
            "write": write_paths,
            "device": [os.path.realpath(p) for p in code_sandbox.DEVICE_PATHS],
            "network": False,
        }
        return subprocess.run(
            [sys.executable, "-I", "-S", str(helper), json.dumps(policy), "/bin/sh", "-c", f"echo ran > {marker}"],
            capture_output=True,
            text=True,
            check=False,
        )

    # Control: without the linked rule path the command runs and writes the marker.
    control = run_helper([str(writable)])
    assert control.returncode == 0, control.stderr
    assert marker.read_text(encoding="utf-8") == "ran\n"
    marker.unlink()

    completed = run_helper([str(writable), str(rule_path)])

    assert completed.returncode == SANDBOX_FAILURE_EXIT_CODE
    assert code_sandbox.SANDBOX_LINK_REFUSAL_PREFIX in completed.stderr
    assert str(rule_path) in completed.stderr
    assert not marker.exists()


def test_code_sandbox_mirrors_helper_link_refusal_constants() -> None:
    """C03: code_sandbox mirrors code_sandbox_exec's exit code and symlink refusal prefix exactly."""

    from custom_tools import code_sandbox_exec

    assert code_sandbox.SANDBOX_FAILURE_EXIT_CODE == code_sandbox_exec.SANDBOX_FAILURE_EXIT_CODE
    assert code_sandbox.SANDBOX_LINK_REFUSAL_PREFIX == code_sandbox_exec.SANDBOX_LINK_REFUSAL_PREFIX


@requires_landlock
def test_full_chain_post_planning_symlink_swap_exits_126_and_logs_warning(
    instance, tmp_path: Path, monkeypatch, caplog
) -> None:
    """C01 + C03 + A3: folder real at planning, swapped for link to outside dir before exec -> exit 126 + warning."""

    import shutil
    import custom_tools.non_interactive_shell as non_interactive_shell

    layout: InstanceLayout = instance["layout"]
    project = layout.team_dir / "project"
    project.mkdir(parents=True)
    outside = tmp_path / "outside_plain"
    outside.mkdir()
    secret = outside / "data.txt"
    secret.write_text("outside-data\n", encoding="utf-8")
    escape_write = outside / "written.txt"

    # Race window 1: swap after code_access would have accepted project, before prepare_sandboxed_command.
    project.rmdir()
    os.symlink(outside, project)
    with caplog.at_level(logging.WARNING, logger="custom_tools.code_sandbox"):
        dropped_policy = sandbox_policy(
            task_roots=[str(project)],
            scratch_dir=str(tmp_path / "scratch-w1"),
            env={"TEAM_INSTANCE_ROOT": str(layout.root), "PATH": os.environ.get("PATH", "/usr/bin:/bin")},
        )
    assert str(project) not in dropped_policy["write"]
    assert str(outside) not in dropped_policy["write"]
    assert "kind=task_link" in caplog.text

    # Race window 2: restore real project, prepare command, THEN swap to outside before exec.
    project.unlink()
    project.mkdir()
    prepared = prepare_sandboxed_command(
        (
            sys.executable,
            "-c",
            f"print(open({str(secret)!r}).read()); open({str(escape_write)!r}, 'w').write('x')",
        ),
        task_roots=[str(project)],
        env={"TEAM_INSTANCE_ROOT": str(layout.root), "PATH": os.environ.get("PATH", "/usr/bin:/bin")},
        network=False,
    )
    try:
        project.rmdir()
        os.symlink(outside, project)
        ran = subprocess.run(prepared.argv, env=prepared.env, capture_output=True, text=True, check=False)
    finally:
        code_sandbox.release_sandboxed_command(prepared)

    assert ran.returncode == SANDBOX_FAILURE_EXIT_CODE
    assert code_sandbox.SANDBOX_LINK_REFUSAL_PREFIX in ran.stderr
    assert "outside-data" not in ran.stdout
    assert not escape_write.exists()

    # Now restore project as a real folder and simulate the race inside _run_in_sandbox (C03).
    project.unlink()
    project.mkdir()
    real_prepare = non_interactive_shell.prepare_sandboxed_command

    def prepare_then_swap(*args, **kwargs):
        cmd = real_prepare(*args, **kwargs)
        # Swap layout.team_dir -> outside right after sandbox_policy succeeded.
        if layout.team_dir.is_dir() and not layout.team_dir.is_symlink():
            shutil.rmtree(layout.team_dir)
            os.symlink(outside, layout.team_dir)
        return cmd

    monkeypatch.setattr(non_interactive_shell, "prepare_sandboxed_command", prepare_then_swap)
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="custom_tools.non_interactive_shell"):
        result = _run("echo should-not-run", instance["workspace"])

    assert result["exit_code"] == SANDBOX_FAILURE_EXIT_CODE
    assert result["status"] == "error"
    assert "should-not-run" not in result["output"]
    assert "event=code_sandbox_link_refused" in caplog.text
    assert str(layout.team_dir) in caplog.text
    assert "symbolic link" in result.get("sandbox_note", "")


@pytest.mark.parametrize(
    ("sandbox", "exit_code", "stderr", "policy_paths", "expected"),
    [
        (
            code_sandbox.CODE_SANDBOX_KIND_LANDLOCK,
            SANDBOX_FAILURE_EXIT_CODE,
            f"{code_sandbox.SANDBOX_LINK_REFUSAL_PREFIX}/allowed/team\n",
            frozenset({"/allowed/team"}),
            "/allowed/team",
        ),
        (
            code_sandbox.CODE_SANDBOX_KIND_LANDLOCK,
            SANDBOX_FAILURE_EXIT_CODE,
            f"{code_sandbox.SANDBOX_LINK_REFUSAL_PREFIX}/made/up event=fake agent_id=other\n",
            frozenset({"/allowed/team"}),
            None,
        ),
        (
            code_sandbox.CODE_SANDBOX_KIND_LANDLOCK,
            1,
            f"{code_sandbox.SANDBOX_LINK_REFUSAL_PREFIX}/allowed/team\n",
            frozenset({"/allowed/team"}),
            None,
        ),
        (
            code_sandbox.CODE_SANDBOX_OFF,
            SANDBOX_FAILURE_EXIT_CODE,
            f"{code_sandbox.SANDBOX_LINK_REFUSAL_PREFIX}/allowed/team\n",
            frozenset({"/allowed/team"}),
            None,
        ),
        (
            code_sandbox.CODE_SANDBOX_UNCONFINED,
            SANDBOX_FAILURE_EXIT_CODE,
            f"{code_sandbox.SANDBOX_LINK_REFUSAL_PREFIX}/allowed/team\n",
            frozenset({"/allowed/team"}),
            None,
        ),
        (
            code_sandbox.CODE_SANDBOX_KIND_LANDLOCK,
            SANDBOX_FAILURE_EXIT_CODE,
            "ordinary error output\n",
            frozenset({"/allowed/team"}),
            None,
        ),
        (
            code_sandbox.CODE_SANDBOX_KIND_LANDLOCK,
            SANDBOX_FAILURE_EXIT_CODE,
            f"{code_sandbox.SANDBOX_LINK_REFUSAL_PREFIX}/allowed/team/a\x0cb\n",
            frozenset({"/allowed/team/a\x0cb"}),
            "/allowed/team/a\x0cb",
        ),
        (
            code_sandbox.CODE_SANDBOX_KIND_LANDLOCK,
            SANDBOX_FAILURE_EXIT_CODE,
            f"{code_sandbox.SANDBOX_LINK_REFUSAL_PREFIX}/allowed/team/a\u2028b\n",
            frozenset({"/allowed/team/a\u2028b"}),
            "/allowed/team/a\u2028b",
        ),
        (
            code_sandbox.CODE_SANDBOX_KIND_LANDLOCK,
            SANDBOX_FAILURE_EXIT_CODE,
            f"{code_sandbox.SANDBOX_LINK_REFUSAL_PREFIX}/allowed/team/trailing \n",
            frozenset({"/allowed/team/trailing "}),
            "/allowed/team/trailing ",
        ),
    ],
    ids=[
        "mounted_path_refusal",
        "spoofed_unmounted_path",
        "non_126_exit_code",
        "sandbox_off",
        "sandbox_unconfined",
        "no_prefix_line",
        "form_feed_in_path",
        "unicode_line_separator_in_path",
        "trailing_whitespace_in_path",
    ],
)
def test_sandbox_link_refusal_path_validates_exit_mode_prefix_and_policy_paths(
    sandbox: str,
    exit_code: int,
    stderr: str,
    policy_paths: frozenset[str],
    expected: str | None,
) -> None:
    """C07 + C08 + C09: sandbox_link_refusal_path only accepts an exact mounted policy path on Landlock exit 126."""

    cmd = code_sandbox.SandboxedCommand(
        argv=("true",),
        env={},
        sandbox=sandbox,
        policy_paths=policy_paths,
    )
    assert code_sandbox.sandbox_link_refusal_path(cmd, exit_code, stderr) == expected


@requires_landlock
def test_command_printing_fake_link_refusal_does_not_log_warning_or_override_note(
    instance, caplog
) -> None:
    """C07: command-printed refusal prefix with a made-up path logs no warning and keeps the normal note."""

    marker = instance["workspace"] / "ran.txt"
    secret_expr = _dynamic(instance["root"] / "team.env")
    prefix = json.dumps(code_sandbox.SANDBOX_LINK_REFUSAL_PREFIX)
    # Build the fake path at runtime so command-text path checks do not refuse before spawn.
    script = (
        "import sys; "
        'open("ran.txt", "w").write("did-run\\n"); '
        f'sys.stderr.write({prefix} + "/" + "made/up/by/the/command event=fake agent_id=someone-else\\n"); '
        f"open({secret_expr}).read()"
    )
    cmd = f"python3 -c '{script}'; exit 126"
    with caplog.at_level(logging.WARNING, logger="custom_tools.non_interactive_shell"):
        result = _run(cmd, instance["workspace"])

    assert result["exit_code"] == SANDBOX_FAILURE_EXIT_CODE
    assert marker.read_text(encoding="utf-8").strip() == "did-run"
    assert "event=code_sandbox_link_refused" not in caplog.text
    note = result.get("sandbox_note", "")
    assert "symbolic link" not in note
    assert "Commands run in a sandbox" in note


def test_sandbox_policy_includes_and_validates_resource_limits(tmp_path: Path) -> None:
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    base = sandbox_policy(task_roots=(), scratch_dir=str(scratch), env={"PATH": "/usr/bin:/bin"})
    assert "max_file_bytes" not in base
    assert "max_memory_bytes" not in base

    limited = sandbox_policy(
        task_roots=(),
        scratch_dir=str(scratch),
        env={"PATH": "/usr/bin:/bin"},
        max_file_bytes=4096,
        max_memory_bytes=256 * 1024 * 1024,
    )
    assert limited["max_file_bytes"] == 4096
    assert limited["max_memory_bytes"] == 256 * 1024 * 1024

    for bad in (0, -1, True, False, "1024"):
        with pytest.raises(ValueError, match="max_file_bytes"):
            sandbox_policy(
                task_roots=(),
                scratch_dir=str(scratch),
                env={"PATH": "/usr/bin:/bin"},
                max_file_bytes=bad,  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError, match="max_memory_bytes"):
            prepare_sandboxed_command(
                ("true",),
                task_roots=(),
                env={"PATH": "/usr/bin:/bin"},
                settings_env={ENV_CODE_SANDBOX_MODE: "off"},
                network=False,
                max_memory_bytes=bad,  # type: ignore[arg-type]
            )


def test_document_conversion_sandbox_refusal_checks_mode_abi_and_seccomp(monkeypatch) -> None:
    monkeypatch.setattr(code_sandbox, "landlock_abi", lambda: code_sandbox.NETWORK_LANDLOCK_ABI)
    monkeypatch.setattr(code_sandbox, "_probe_socket_block", lambda: "available")

    assert code_sandbox.document_conversion_sandbox_refusal({ENV_CODE_SANDBOX_MODE: "required"}) is None
    off_reason = code_sandbox.document_conversion_sandbox_refusal({ENV_CODE_SANDBOX_MODE: "off"})
    assert (
        off_reason is not None
        and off_reason.transient is False
        and "turned it off" in off_reason.message
        and "copy_to_workspace=true" in off_reason.message
    )

    monkeypatch.setattr(code_sandbox, "landlock_abi", lambda: 3)
    abi_reason = code_sandbox.document_conversion_sandbox_refusal({ENV_CODE_SANDBOX_MODE: "required"})
    assert abi_reason is not None and abi_reason.transient is False and "ABI 4" in abi_reason.message

    monkeypatch.setattr(code_sandbox, "landlock_abi", lambda: code_sandbox.NETWORK_LANDLOCK_ABI)
    monkeypatch.setattr(code_sandbox, "_probe_socket_block", lambda: "unavailable")
    seccomp_reason = code_sandbox.document_conversion_sandbox_refusal({ENV_CODE_SANDBOX_MODE: "required"})
    assert seccomp_reason is not None and seccomp_reason.transient is False and "seccomp" in seccomp_reason.message

    monkeypatch.setattr(code_sandbox, "_probe_socket_block", lambda: "transient")
    transient_reason = code_sandbox.document_conversion_sandbox_refusal({ENV_CODE_SANDBOX_MODE: "required"})
    assert transient_reason is not None and transient_reason.transient is True and "seccomp" in transient_reason.message


@requires_landlock
def test_sandbox_enforces_max_file_bytes_and_disables_core_dumps(tmp_path: Path) -> None:
    import signal

    scratch = tmp_path / "scratch"
    scratch.mkdir()
    prepared = prepare_sandboxed_command(
        (
            "/bin/sh",
            "-c",
            'ulimit -Hc; dd if=/dev/zero of="$HOME/big.bin" bs=512 count=16 2>/dev/null',
        ),
        task_roots=(),
        env={"PATH": "/usr/bin:/bin"},
        settings_env={ENV_CODE_SANDBOX_MODE: "required"},
        network=False,
        scratch_dir=str(scratch),
        max_file_bytes=1024,
    )
    ran = subprocess.run(prepared.argv, env=prepared.env, capture_output=True, text=True, check=False)
    assert ran.stdout.strip() == "0"
    assert ran.returncode in (-signal.SIGXFSZ, 128 + signal.SIGXFSZ)
    assert (scratch / "big.bin").stat().st_size <= 1024


@requires_landlock
def test_sandbox_enforces_max_memory_bytes_and_rlimit_core_zero(tmp_path: Path) -> None:
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    limit = 256 * 1024 * 1024
    script = (
        "import resource, sys\n"
        "assert resource.getrlimit(resource.RLIMIT_CORE) == (0, 0)\n"
        f"assert resource.getrlimit(resource.RLIMIT_AS)[0] <= {limit}\n"
        "try:\n"
        f"    _ = bytearray({limit + 64 * 1024 * 1024})\n"
        "except MemoryError:\n"
        "    print('oom_caught')\n"
        "    sys.exit(0)\n"
        "sys.exit(2)\n"
    )
    prepared = prepare_sandboxed_command(
        (sys.executable, "-c", script),
        task_roots=(),
        env={"PATH": os.environ.get("PATH", "/usr/bin:/bin")},
        settings_env={ENV_CODE_SANDBOX_MODE: "required"},
        network=False,
        scratch_dir=str(scratch),
        max_memory_bytes=limit,
    )
    ran = subprocess.run(prepared.argv, env=prepared.env, capture_output=True, text=True, check=False)
    assert ran.returncode == 0, ran.stderr
    assert "oom_caught" in ran.stdout


@requires_landlock
def test_sandbox_exec_rejects_invalid_resource_limit_in_policy_json(tmp_path: Path) -> None:
    helper = Path(code_sandbox.__file__).with_name("code_sandbox_exec.py")
    bad_policy = json.dumps(
        {
            "read": ["/usr"],
            "write": [os.path.realpath(str(tmp_path))],
            "device": ["/dev"],
            "network": False,
            "max_memory_bytes": -5,
        }
    )
    ran = subprocess.run(
        [sys.executable, "-I", "-S", str(helper), bad_policy, "/bin/true"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ran.returncode == SANDBOX_FAILURE_EXIT_CODE
    assert "invalid max_memory_bytes limit" in ran.stderr


def test_socket_block_transient_error_not_cached_and_definitive_no_is_cached(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Start errors and timeouts are logged, not cached, and ask to try again; exit 126 is cached."""

    monkeypatch.setattr(code_sandbox, "landlock_abi", lambda: code_sandbox.NETWORK_LANDLOCK_ABI)
    monkeypatch.setattr(code_sandbox, "_socket_block_cache", None)

    calls = 0

    def _timeout_then_succeed(*_args: object, **_kwargs: object) -> subprocess.CompletedProcess[str]:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise subprocess.TimeoutExpired(cmd="check", timeout=10)
        if calls == 2:
            raise OSError("Resource temporarily unavailable")
        return subprocess.CompletedProcess(args=[], returncode=0, stdout="", stderr="")

    monkeypatch.setattr(code_sandbox.subprocess, "run", _timeout_then_succeed)

    with caplog.at_level("WARNING", logger="custom_tools.code_sandbox"):
        refusal_timeout = code_sandbox.document_conversion_sandbox_refusal({ENV_CODE_SANDBOX_MODE: "required"})
        assert refusal_timeout is not None
        assert refusal_timeout.transient is True
        assert "try again" in refusal_timeout.message.lower()
        assert code_sandbox._socket_block_cache is None

        refusal_oserror = code_sandbox.document_conversion_sandbox_refusal({ENV_CODE_SANDBOX_MODE: "required"})
        assert refusal_oserror is not None
        assert refusal_oserror.transient is True
        assert "try again" in refusal_oserror.message.lower()
        assert code_sandbox._socket_block_cache is None

        # Third call succeeds and caches True.
        assert code_sandbox.document_conversion_sandbox_refusal({ENV_CODE_SANDBOX_MODE: "required"}) is None
        assert code_sandbox._socket_block_cache is True
        assert calls == 3
        # Fourth call uses cached True without re-running subprocess.
        assert code_sandbox.document_conversion_sandbox_refusal({ENV_CODE_SANDBOX_MODE: "required"}) is None
        assert calls == 3

    assert caplog.text.count("event=code_sandbox_socket_block_check_failed") == 2

    # Transient failure in prepare_sandboxed_command carries transient=True on CodeSandboxUnavailable.
    monkeypatch.setattr(code_sandbox, "_socket_block_cache", None)
    monkeypatch.setattr(
        code_sandbox.subprocess,
        "run",
        lambda *_a, **_kw: (_ for _ in ()).throw(subprocess.TimeoutExpired(cmd="check", timeout=10)),
    )
    with pytest.raises(CodeSandboxUnavailable) as exc_info:
        prepare_sandboxed_command(
            ("/bin/true",),
            task_roots=(),
            env={"PATH": "/usr/bin:/bin"},
            settings_env={ENV_CODE_SANDBOX_MODE: "required"},
            network=False,
            block_sockets=True,
        )
    assert exc_info.value.transient is True
    assert code_sandbox._socket_block_cache is None

    # When the helper runs and exits 126 (definitive refusal), cache False and do not re-run.
    monkeypatch.setattr(code_sandbox, "_socket_block_cache", None)
    fail_calls = 0

    def _definitive_no(*_args: object, **_kwargs: object) -> subprocess.CompletedProcess[str]:
        nonlocal fail_calls
        fail_calls += 1
        return subprocess.CompletedProcess(
            args=[],
            returncode=SANDBOX_FAILURE_EXIT_CODE,
            stdout="",
            stderr="code sandbox: could not apply seccomp socket filter\n",
        )

    monkeypatch.setattr(code_sandbox.subprocess, "run", _definitive_no)
    refusal_no = code_sandbox.document_conversion_sandbox_refusal({ENV_CODE_SANDBOX_MODE: "required"})
    assert refusal_no is not None
    assert refusal_no.transient is False
    assert "cannot apply it" in refusal_no.message
    assert "try again" not in refusal_no.message.lower()
    assert code_sandbox._socket_block_cache is False
    assert fail_calls == 1
    assert code_sandbox.document_conversion_sandbox_refusal({ENV_CODE_SANDBOX_MODE: "required"}) is not None
    assert fail_calls == 1
    with pytest.raises(CodeSandboxUnavailable) as perm_exc:
        prepare_sandboxed_command(
            ("/bin/true",),
            task_roots=(),
            env={"PATH": "/usr/bin:/bin"},
            settings_env={ENV_CODE_SANDBOX_MODE: "required"},
            network=False,
            block_sockets=True,
        )
    assert perm_exc.value.transient is False
    assert fail_calls == 1


@requires_landlock
def test_sandbox_enforces_max_cpu_seconds_and_parent_death_signal(tmp_path: Path) -> None:
    """RLIMIT_CPU stops CPU-bound children and PR_SET_PDEATHSIG kills children when their parent dies."""

    import signal
    import time

    scratch = tmp_path / "scratch"
    scratch.mkdir()

    # Invalid max_cpu_seconds / parent_pid values are rejected.
    for bad in (0, -1, True):
        with pytest.raises(ValueError, match="max_cpu_seconds"):
            sandbox_policy(
                task_roots=(),
                scratch_dir=str(scratch),
                env={"PATH": "/usr/bin:/bin"},
                max_cpu_seconds=bad,  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError, match="parent_pid"):
            sandbox_policy(
                task_roots=(),
                scratch_dir=str(scratch),
                env={"PATH": "/usr/bin:/bin"},
                parent_pid=bad,  # type: ignore[arg-type]
            )

    # 1. RLIMIT_CPU kills a busy-looping sandboxed child quickly.
    prepared = prepare_sandboxed_command(
        (sys.executable, "-c", "x = 0\nwhile True:\n    x += 1\n"),
        task_roots=(),
        env={"PATH": os.environ.get("PATH", "/usr/bin:/bin")},
        settings_env={ENV_CODE_SANDBOX_MODE: "required"},
        network=False,
        scratch_dir=str(scratch),
        max_cpu_seconds=1,
    )
    ran = subprocess.run(
        prepared.argv,
        env=prepared.env,
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert ran.returncode in (-signal.SIGXCPU, 128 + signal.SIGXCPU)

    # 2. PR_SET_PDEATHSIG kills the sandboxed child when its spawning parent is SIGKILLed.
    child_scratch = tmp_path / "pdeath_scratch"
    child_scratch.mkdir()
    launcher = (
        "import os, subprocess, sys, time\n"
        "from custom_tools.code_sandbox import ENV_CODE_SANDBOX_MODE, prepare_sandboxed_command\n"
        "cmd = prepare_sandboxed_command(\n"
        "    (sys.executable, '-c', 'import time; time.sleep(60)'),\n"
        "    task_roots=(),\n"
        "    env={'PATH': os.environ.get('PATH', '/usr/bin:/bin')},\n"
        "    settings_env={ENV_CODE_SANDBOX_MODE: 'required'},\n"
        "    network=False,\n"
        f"    scratch_dir={str(child_scratch)!r},\n"
        "    parent_pid=os.getpid(),\n"
        ")\n"
        "proc = subprocess.Popen(cmd.argv, env=cmd.env, start_new_session=True)\n"
        "print(proc.pid, flush=True)\n"
        "time.sleep(60)\n"
    )
    parent_proc = subprocess.Popen(
        [sys.executable, "-c", launcher],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert parent_proc.stdout is not None
        pid_line = parent_proc.stdout.readline().strip()
        assert pid_line.isdigit(), f"unexpected output: {pid_line!r}"
        child_pid = int(pid_line)
        # Give code_sandbox_exec.py a moment to install PR_SET_PDEATHSIG and exec sleep.
        time.sleep(0.3)
        os.kill(parent_proc.pid, signal.SIGKILL)
        parent_proc.wait(timeout=5)
        deadline = time.monotonic() + 5.0
        alive = True
        while time.monotonic() < deadline:
            try:
                os.kill(child_pid, 0)
            except ProcessLookupError:
                alive = False
                break
            time.sleep(0.05)
        assert not alive, f"sandboxed child {child_pid} survived parent SIGKILL"
    finally:
        if parent_proc.poll() is None:
            parent_proc.kill()
            parent_proc.wait(timeout=5)
