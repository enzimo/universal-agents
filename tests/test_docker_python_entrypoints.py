"""Packaging tests for Docker Python entrypoints, bytecode precompilation, and SSH askpass wrapper."""

from __future__ import annotations

import importlib.util
import json
import logging
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from custom_tools import code_sandbox  # noqa: E402
from custom_messages.contracts.execution_v1 import OwnerScopeKind, OwnerScopeV1  # noqa: E402
from docker import message_hosts  # noqa: E402
from runtime_hosting import ssh_credentials  # noqa: E402

CONTAINER_ENTRYPOINT = REPO_ROOT / "docker" / "entrypoint.sh"
DOCKERFILES = (REPO_ROOT / "Dockerfile", REPO_ROOT / "Dockerfile.bundle")


def _container_entrypoint_programs() -> set[str]:
    """Programs docker/entrypoint.sh starts by path."""

    script = CONTAINER_ENTRYPOINT.read_text(encoding="utf-8")
    programs = set(re.findall(r'exec_python_entrypoint "\$APP_ROOT/([^"]+\.py)"', script))
    programs.update(re.findall(r'ENV_FILE_CHECK_SCRIPT="\$\(dirname "\$0"\)/\.\./([^"]+\.py)"', script))
    return programs


def _run_askpass_over_fd(
    wrapper: Path,
    secret: str,
    *,
    env: dict[str, str],
    cwd: Path | None = None,
    argv: list[str] | None = None,
) -> subprocess.CompletedProcess[str]:
    r_fd, w_fd = os.pipe()
    try:
        try:
            os.write(w_fd, f"{secret}\n".encode("utf-8"))
        finally:
            os.close(w_fd)
        run_env = {**env, "UA_SSH_ASKPASS_FD": str(r_fd)}
        return subprocess.run(
            argv if argv is not None else [str(wrapper)],
            cwd=str(cwd) if cwd is not None else None,
            env=run_env,
            pass_fds=(r_fd,),
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    finally:
        os.close(r_fd)


def test_dockerfiles_keep_python_sources_and_precompile_bytecode() -> None:
    for dockerfile in DOCKERFILES:
        content = dockerfile.read_text(encoding="utf-8")
        assert "STRIP_SOURCE_CODE" not in content, f"{dockerfile.name} must not define STRIP_SOURCE_CODE"
        assert "strip_python_sources.sh" not in content, f"{dockerfile.name} must not strip Python sources"
        assert re.search(
            r"^RUN\s+chmod\s+\+x\b[^\n]*/app/docker/entrypoint\.sh\b[^\n]*/app/runtime_hosting/_ssh_askpass_helper\.sh\b",
            content,
            re.MULTILINE,
        ), f"{dockerfile.name} must chmod +x entrypoint.sh and _ssh_askpass_helper.sh"
        assert re.search(
            r"\bpython\s+-m\s+compileall\s+-q\s+/app\b",
            content,
        ), f"{dockerfile.name} must precompile bytecode into __pycache__ with python -m compileall -q /app"
        assert "compileall -q -b" not in content, f"{dockerfile.name} must not emit legacy .pyc files (-b)"


def test_compileall_precompiles_pycache_while_keeping_sources_under_pythondontwritebytecode(tmp_path: Path) -> None:
    app_root = tmp_path / "app"
    sample_files = (
        "custom_tools/code_sandbox_exec.py",
        "custom_tools/tool_script_runner.py",
        "runtime_hosting/_ssh_askpass_helper.py",
    )
    for relative in sample_files:
        src = REPO_ROOT / relative
        dst = app_root / relative
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)

    result = subprocess.run(
        [sys.executable, "-m", "compileall", "-q", str(app_root)],
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    for relative in sample_files:
        source_path = app_root / relative
        assert source_path.is_file()
        cached_pyc = Path(importlib.util.cache_from_source(str(source_path)))
        assert cached_pyc.is_file(), f"Expected precompiled bytecode at {cached_pyc}"

    # Verify tool_script_runner.py still runs cleanly under -I -S from the precompiled tree.
    scratch = tmp_path / "tool_script_scratch"
    scratch.mkdir()
    copied_runner = scratch / "tool_script_runner.py"
    shutil.copyfile(app_root / "custom_tools" / "tool_script_runner.py", copied_runner)
    script_file = scratch / "script.py"
    script_file.write_text("return 40 + 2\n", encoding="utf-8")

    req_r, req_w = os.pipe()
    rep_r, rep_w = os.pipe()
    try:
        proc = subprocess.Popen(
            [
                sys.executable,
                "-I",
                "-S",
                str(copied_runner),
                str(req_w),
                str(rep_r),
                str(script_file),
                str(1 << 30),
                "10",
            ],
            cwd=str(scratch),
            pass_fds=(req_w, rep_r),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        os.close(req_w)
        os.close(rep_r)
        req_w = -1
        rep_r = -1
        with os.fdopen(req_r, "r", encoding="utf-8") as req_handle:
            req_r = -1
            line = req_handle.readline()
        _, stderr = proc.communicate(timeout=10)
        assert proc.returncode == 0, stderr
        assert json.loads(line) == {"kind": "done", "result": 42}
    finally:
        for fd in (req_r, req_w, rep_r, rep_w):
            if fd >= 0:
                os.close(fd)


def test_message_hosts_commands_target_assistant_cli_source(tmp_path: Path) -> None:
    config_path = tmp_path / "instance_config.yaml"
    repo_root = tmp_path / "app"

    for builder, subcommand in (
        (message_hosts.build_installation_authority_command, "run-installation-authority"),
        (message_hosts.build_team_services_command, "run-team-services"),
    ):
        cmd = builder(config_path, repo_root=repo_root, python_executable="/usr/local/bin/python")
        assert cmd == [
            "/usr/local/bin/python",
            "-u",
            str(repo_root / "assistant_cli.py"),
            subcommand,
            "--config",
            str(config_path),
        ]


def test_path_launched_python_entrypoints_and_askpass_permissions_exist() -> None:
    expected = {
        *_container_entrypoint_programs(),
        "assistant_cli.py",
        "env_secrets.py",
        "strands_main.py",
        "docker/run_bundle.py",
        "docker/launch_headless.py",
        f"custom_tools/{code_sandbox._HELPER_NAME}.py",
        ssh_credentials._ASKPASS_HELPER_PATH.with_suffix(".py").relative_to(REPO_ROOT).as_posix(),
    }
    for relative in sorted(expected):
        assert (REPO_ROOT / relative).is_file(), f"Missing path-launched Python entrypoint: {relative}"

    wrapper = ssh_credentials._ASKPASS_HELPER_PATH
    assert wrapper == REPO_ROOT / "runtime_hosting" / "_ssh_askpass_helper.sh"
    assert wrapper.is_file()
    assert os.access(wrapper, os.X_OK), f"{wrapper} must be executable on disk"

    if (REPO_ROOT / ".git").exists() and shutil.which("git"):
        ls_files = subprocess.run(
            ["git", "ls-files", "-s", "--", "runtime_hosting/_ssh_askpass_helper.sh"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        assert ls_files.stdout.startswith("100755 "), (
            f"Expected git index mode 100755 for runtime_hosting/_ssh_askpass_helper.sh, got: {ls_files.stdout!r}"
        )


def test_ssh_askpass_wrapper_fifo_fd_and_hardening(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wrapper = ssh_credentials._ASKPASS_HELPER_PATH
    assert wrapper.is_file() and os.access(wrapper, os.X_OK)
    assert wrapper.with_suffix(".py").is_file()

    resolved_py = str(Path(sys.executable).resolve())

    # Unit-test _resolve_askpass_python_executable for absolute paths, PATH-resolved bare names, and blanks.
    py_symlink_dir = tmp_path / "bare_py_bin"
    py_symlink_dir.mkdir()
    bare_py_name = "ua-test-askpass-python"
    bare_py_symlink = py_symlink_dir / bare_py_name
    bare_py_symlink.symlink_to(sys.executable)
    assert ssh_credentials._resolve_askpass_python_executable(sys.executable) == resolved_py
    assert ssh_credentials._resolve_askpass_python_executable(str(bare_py_symlink)) == resolved_py
    assert ssh_credentials._resolve_askpass_python_executable(None) is None
    assert ssh_credentials._resolve_askpass_python_executable("") is None
    with monkeypatch.context() as mp:
        mp.setenv("PATH", str(py_symlink_dir))
        assert ssh_credentials._resolve_askpass_python_executable(bare_py_name) == resolved_py
        assert ssh_credentials._resolve_askpass_python_executable("nonexistent-ua-python-binary-test") is None

    # Verify both broker askpass call sites populate UA_SSH_ASKPASS_PYTHON (FIFO and FD).
    provider = ssh_credentials.CatalogSSHCredentialMaterialProvider(
        ephemeral_base_dir=tmp_path / "ephemeral_ssh",
        secret_resolver=lambda _key, _field, _owner: "ProviderAskpassSecret!42",
        python_executable=sys.executable,
    )
    test_owner = OwnerScopeV1(scope_kind=OwnerScopeKind.TEAM, owner_id="team_test", team_id="team_test")
    with provider.prepare_password_askpass(owner=test_owner, credential_key="test_boot") as provider_askpass:
        assert provider_askpass.env["SSH_ASKPASS"] == str(ssh_credentials._ASKPASS_HELPER_PATH)
        assert provider_askpass.env["UA_SSH_ASKPASS_FIFO"] == "./pw.fifo"
        assert provider_askpass.env["UA_SSH_ASKPASS_PYTHON"] == resolved_py

    captured_ssh_add: dict[str, object] = {}

    def _fake_ssh_add_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        captured_ssh_add["env"] = kwargs["env"]
        captured_ssh_add["pass_fds"] = kwargs["pass_fds"]
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    with monkeypatch.context() as mp:
        mp.setattr("runtime_hosting.ssh_credentials.subprocess.run", _fake_ssh_add_run)
        provider._load_key_into_agent(
            session_dir=tmp_path,
            private_key="fake-private-key\n",
            passphrase="fake-passphrase",
            lifetime_seconds=60,
            scrubber=ssh_credentials.SessionSecretScrubber(),
        )
    ssh_add_env = captured_ssh_add["env"]
    assert isinstance(ssh_add_env, dict)
    ssh_add_pass_fds = captured_ssh_add["pass_fds"]
    assert isinstance(ssh_add_pass_fds, tuple) and len(ssh_add_pass_fds) == 1
    assert ssh_add_env["SSH_ASKPASS"] == str(ssh_credentials._ASKPASS_HELPER_PATH)
    assert ssh_add_env["UA_SSH_ASKPASS_PYTHON"] == resolved_py
    assert ssh_add_env["UA_SSH_ASKPASS_FD"] == str(ssh_add_pass_fds[0])
    assert int(ssh_add_env["UA_SSH_ASKPASS_FD"]) >= 3

    # 1. FIFO mode with session cwd, built via _build_askpass_env.
    session_dir = tmp_path / "session"
    session_dir.mkdir(mode=0o700)
    fifo_path = session_dir / "pw.fifo"
    os.mkfifo(fifo_path, 0o600)
    stop_event = threading.Event()
    fifo_secret = "AskpassFifoSecret!42"
    writer = threading.Thread(
        target=ssh_credentials._serve_oneshot_fifo,
        args=(fifo_path, f"{fifo_secret}\n".encode("utf-8"), stop_event),
        daemon=True,
    )
    writer.start()
    try:
        broker_fifo_env = ssh_credentials._build_askpass_env(
            "UA_SSH_ASKPASS_FIFO",
            "./pw.fifo",
            python_executable=sys.executable,
        )
        assert broker_fifo_env["UA_SSH_ASKPASS_PYTHON"] == resolved_py
        fifo_env = ssh_credentials.build_ssh_subprocess_env(
            extra=broker_fifo_env,
            python_executable=sys.executable,
        )
        fifo_result = subprocess.run(
            [str(wrapper), "user@example.test's password:"],
            cwd=str(session_dir),
            env=fifo_env,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    finally:
        stop_event.set()
        writer.join(timeout=2.0)
    assert fifo_result.returncode == 0, fifo_result.stderr
    assert fifo_result.stdout == f"{fifo_secret}\n"
    assert not fifo_path.exists()

    # 2. Inherited pipe FD mode, built via _build_askpass_env.
    fd_secret = "AskpassPipePassphrase!99"
    broker_fd_env = ssh_credentials._build_askpass_env(
        "UA_SSH_ASKPASS_FD",
        "3",
        python_executable=sys.executable,
    )
    assert broker_fd_env["UA_SSH_ASKPASS_PYTHON"] == resolved_py
    fd_env = ssh_credentials.build_ssh_subprocess_env(
        extra=broker_fd_env,
        python_executable=sys.executable,
    )
    fd_result = _run_askpass_over_fd(wrapper, fd_secret, env=fd_env)
    assert fd_result.returncode == 0, fd_result.stderr
    assert fd_result.stdout == f"{fd_secret}\n"

    # 3. UA_SSH_ASKPASS_PYTHON pins the configured interpreter even when a conflicting
    #    python3 appears first on PATH.
    decoy_bin = tmp_path / "decoy_bin"
    decoy_bin.mkdir()
    decoy_py3 = decoy_bin / "python3"
    decoy_py3.write_text("#!/bin/sh\nexit 97\n", encoding="utf-8")
    decoy_py3.chmod(0o755)
    pinned_env = {
        **broker_fd_env,
        "PATH": f"{decoy_bin}{os.pathsep}{os.defpath}",
    }
    pinned_result = _run_askpass_over_fd(wrapper, "PinnedInterpreterSecret!7", env=pinned_env)
    assert pinned_result.returncode == 0, pinned_result.stderr
    assert pinned_result.stdout == "PinnedInterpreterSecret!7\n"

    # 4. Fallback to `python` when UA_SSH_ASKPASS_PYTHON is unset and PATH has only `python`.
    python_only_bin = tmp_path / "python_only_bin"
    python_only_bin.mkdir()
    (python_only_bin / "python").symlink_to(sys.executable)
    fallback_result = _run_askpass_over_fd(
        wrapper,
        "PythonFallbackSecret!8",
        env={"PATH": str(python_only_bin)},
    )
    assert fallback_result.returncode == 0, fallback_result.stderr
    assert fallback_result.stdout == "PythonFallbackSecret!8\n"

    # 5. Wrapper refuses relative argv[0] even when a decoy _ssh_askpass_helper.py sits in cwd.
    rel_dir = tmp_path / "relative_check"
    rel_dir.mkdir()
    rel_wrapper = rel_dir / "_ssh_askpass_helper.sh"
    shutil.copy2(wrapper, rel_wrapper)
    (rel_dir / "_ssh_askpass_helper.py").write_text("print('DECOY_EXECUTED')\n", encoding="utf-8")
    rel_result = _run_askpass_over_fd(
        rel_wrapper,
        "ShouldNotRead",
        env={"PATH": str(python_only_bin), "UA_SSH_ASKPASS_PYTHON": resolved_py},
        cwd=rel_dir,
        argv=["./_ssh_askpass_helper.sh"],
    )
    assert rel_result.returncode == 1
    assert rel_result.stdout == ""
    assert "absolute path" in rel_result.stderr

    # 6. Fail closed when UA_SSH_ASKPASS_PYTHON is not an executable absolute path.
    bad_py_result = _run_askpass_over_fd(
        wrapper,
        "ShouldNotRead",
        env={"PATH": str(python_only_bin), "UA_SSH_ASKPASS_PYTHON": "./python3"},
    )
    assert bad_py_result.returncode == 1
    assert bad_py_result.stdout == ""

    # 7. Fail closed when _ssh_askpass_helper.py does not exist next to the wrapper.
    orphan_dir = tmp_path / "orphan_wrapper"
    orphan_dir.mkdir()
    orphan_wrapper = orphan_dir / "_ssh_askpass_helper.sh"
    shutil.copy2(wrapper, orphan_wrapper)
    orphan_result = _run_askpass_over_fd(
        orphan_wrapper,
        "ShouldNotRead",
        env={"PATH": str(python_only_bin), "UA_SSH_ASKPASS_PYTHON": resolved_py},
    )
    assert orphan_result.returncode == 1
    assert orphan_result.stdout == ""
    assert "SSH askpass helper not found" in orphan_result.stderr

    # 8. Unresolvable bare python_executable logs a warning instead of silently falling back.
    test_logger = logging.getLogger("test_ssh_askpass_unresolved")
    with caplog.at_level(logging.WARNING, logger=test_logger.name):
        unresolved_env = ssh_credentials._build_askpass_env(
            "UA_SSH_ASKPASS_FIFO",
            "./pw.fifo",
            python_executable="nonexistent-ua-python-binary-test",
            logger=test_logger,
        )
    assert "UA_SSH_ASKPASS_PYTHON" not in unresolved_env
    assert "event=ssh_askpass_python_unresolved" in caplog.text
