"""Packaging tests for compiled .pyc entrypoints in STRIP_SOURCE_CODE=true Docker images."""

from __future__ import annotations

import ast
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
from docker import message_hosts  # noqa: E402
from docker.python_entrypoints import resolve_python_entrypoint  # noqa: E402
from runtime_hosting import ssh_credentials  # noqa: E402
from custom_messages.contracts.execution_v1 import OwnerScopeKind, OwnerScopeV1  # noqa: E402

STRIP_SCRIPT = REPO_ROOT / "docker" / "strip_python_sources.sh"
CONTAINER_ENTRYPOINT = REPO_ROOT / "docker" / "entrypoint.sh"
DOCKERFILES = (REPO_ROOT / "Dockerfile", REPO_ROOT / "Dockerfile.bundle")
RESOLVER_NAME = resolve_python_entrypoint.__name__
REQUIRED_AUDITED_DOCKER_MODULES = frozenset(
    {
        "docker/launch_headless.py",
        "docker/message_hosts.py",
        "docker/run_bundle.py",
    }
)


def _docker_modules_to_audit() -> list[str]:
    """All Python modules under docker/ except the resolver implementation itself."""

    return sorted(
        path.relative_to(REPO_ROOT).as_posix()
        for path in (REPO_ROOT / "docker").rglob("*.py")
        if path.relative_to(REPO_ROOT).as_posix() != "docker/python_entrypoints.py"
    )


def _required_entrypoints() -> list[str]:
    """Programs docker/strip_python_sources.sh refuses to build an image without."""

    script = STRIP_SCRIPT.read_text(encoding="utf-8")
    block = re.search(r"required_entrypoints=\((.*?)\n\)", script, re.DOTALL)
    assert block, "docker/strip_python_sources.sh no longer lists required_entrypoints"
    return re.findall(r'"\$\{app_root\}/([^"]+)"', block.group(1))


def _path_parts(node: ast.expr) -> list[str]:
    """``REPO_ROOT / "docker" / "run_bundle.py"`` -> ``["docker", "run_bundle.py"]``."""

    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        return _path_parts(node.left) + _path_parts(node.right)
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return [node.value]
    return []


def _docstring_node_ids(tree: ast.AST) -> set[int]:
    ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                ids.add(id(node.body[0].value))
    return ids


def _resolver_call_arg(call: ast.Call) -> ast.expr | None:
    is_resolver = (
        (isinstance(call.func, ast.Name) and call.func.id == RESOLVER_NAME)
        or (isinstance(call.func, ast.Attribute) and call.func.attr == RESOLVER_NAME)
    )
    if not is_resolver:
        return None
    if call.args:
        return call.args[0]
    for kw in call.keywords:
        if kw.arg == "source_path":
            return kw.value
    return None


def _scan_python_source(source: str, label: str) -> tuple[set[str], list[str]]:
    """Return resolved programs and any raw .py string constants outside resolve_python_entrypoint."""

    tree = ast.parse(source)
    docstring_ids = _docstring_node_ids(tree)
    programs: set[str] = set()
    resolved_nodes: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            arg = _resolver_call_arg(node)
            if arg is not None:
                parts = _path_parts(arg)
                if parts and parts[-1].endswith(".py"):
                    programs.add("/".join(parts))
                    resolved_nodes.update(id(child) for child in ast.walk(arg))
    unresolved = [
        f"{label}:{node.lineno} {node.value}"
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and node.value.endswith(".py")
        and id(node) not in resolved_nodes
        and id(node) not in docstring_ids
    ]
    return programs, unresolved


def _launcher_programs(relative_module: str) -> tuple[set[str], list[str]]:
    source = (REPO_ROOT / relative_module).read_text(encoding="utf-8")
    return _scan_python_source(source, relative_module)


def _container_entrypoint_programs() -> set[str]:
    """Programs docker/entrypoint.sh starts through python_program_path."""

    script = CONTAINER_ENTRYPOINT.read_text(encoding="utf-8")
    programs = set(re.findall(r'exec_python_entrypoint "\$APP_ROOT/([^"]+\.py)"', script))
    programs.update(re.findall(r'ENV_FILE_CHECK_SCRIPT="\$\(dirname "\$0"\)/\.\./([^"]+\.py)"', script))
    return programs


def _programs_started_by_path() -> set[str]:
    programs = _container_entrypoint_programs()
    for module in _docker_modules_to_audit():
        programs.update(_launcher_programs(module)[0])
    programs.add(f"custom_tools/{code_sandbox._HELPER_NAME}.py")
    askpass_py = ssh_credentials._ASKPASS_HELPER_PATH.with_suffix(".py").relative_to(REPO_ROOT).as_posix()
    programs.add(askpass_py)
    return programs


def _strip(app_root: Path, shim_dir: Path) -> subprocess.CompletedProcess[str]:
    """Run the image's own strip script, with this interpreter as its ``python``."""

    shim_dir.mkdir(parents=True, exist_ok=True)
    python_shim = shim_dir / "python"
    if not python_shim.exists():
        python_shim.symlink_to(sys.executable)
    env = {**os.environ, "PATH": f"{shim_dir}{os.pathsep}{os.environ.get('PATH', '')}"}
    return subprocess.run(
        ["bash", str(STRIP_SCRIPT), str(app_root)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def _copy_files(app_root: Path, relative_paths: list[str]) -> None:
    for relative in relative_paths:
        src = REPO_ROOT / relative
        dst = app_root / relative
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def _build_stripped_tree(tmp_path: Path, *, extra_files: tuple[str, ...] = ()) -> Path:
    app_root = tmp_path / "app"
    _copy_files(app_root, [*_required_entrypoints(), *extra_files])
    result = _strip(app_root, tmp_path / "bin")
    assert result.returncode == 0, result.stderr
    assert not list(app_root.rglob("*.py"))
    assert not list(app_root.rglob("*.pyi"))
    assert not list(app_root.rglob("__pycache__"))
    return app_root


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


def test_resolve_python_entrypoint_prefers_source_and_falls_back_to_legacy_pyc(tmp_path: Path) -> None:
    source = tmp_path / "assistant_cli.py"
    compiled = tmp_path / "assistant_cli.pyc"

    with pytest.raises(FileNotFoundError):
        resolve_python_entrypoint(source)

    compiled.write_bytes(b"compiled")
    assert resolve_python_entrypoint(source) == compiled

    source.write_text("print('source')\n", encoding="utf-8")
    assert resolve_python_entrypoint(source) == source


def test_message_hosts_commands_resolve_source_stripped_and_missing_entrypoints(tmp_path: Path) -> None:
    config_path = tmp_path / "instance_config.yaml"
    repo_root = tmp_path / "app"
    repo_root.mkdir()
    source = repo_root / "assistant_cli.py"
    compiled = repo_root / "assistant_cli.pyc"

    for builder, subcommand in (
        (message_hosts.build_installation_authority_command, "run-installation-authority"),
        (message_hosts.build_team_services_command, "run-team-services"),
    ):
        with pytest.raises(FileNotFoundError):
            builder(config_path, repo_root=repo_root)

        compiled.write_bytes(b"compiled")
        cmd_pyc = builder(config_path, repo_root=repo_root, python_executable="/usr/local/bin/python")
        assert cmd_pyc == [
            "/usr/local/bin/python",
            "-u",
            str(compiled),
            subcommand,
            "--config",
            str(config_path),
        ]

        source.write_text("print('ok')\n", encoding="utf-8")
        cmd_py = builder(config_path, repo_root=repo_root, python_executable="/usr/local/bin/python")
        assert cmd_py == [
            "/usr/local/bin/python",
            "-u",
            str(source),
            subcommand,
            "--config",
            str(config_path),
        ]

        source.unlink()
        compiled.unlink()


def test_all_docker_modules_name_python_programs_only_through_the_resolver() -> None:
    modules = _docker_modules_to_audit()
    assert REQUIRED_AUDITED_DOCKER_MODULES.issubset(set(modules))

    unresolved = [entry for module in modules for entry in _launcher_programs(module)[1]]
    assert unresolved == [], (
        "Images keep only compiled .pyc files; start these programs with "
        f"{RESOLVER_NAME}(REPO_ROOT / ...) and list them in docker/strip_python_sources.sh"
    )

    # Confirm the static auditor itself catches raw .py references and unrecognized resolver expressions.
    bad_source = (
        'def build(root):\n'
        '    return [\n'
        '        str(root / "assistant_cli.py"),\n'
        '        str(resolve_python_entrypoint(Path(root, "foo.py"))),\n'
        '        str(resolve_python_entrypoint(root.joinpath("bar.py"))),\n'
        '    ]\n'
    )
    bad_programs, bad_unresolved = _scan_python_source(bad_source, "docker/example.py")
    assert bad_programs == set()
    assert bad_unresolved == [
        "docker/example.py:3 assistant_cli.py",
        "docker/example.py:4 foo.py",
        "docker/example.py:5 bar.py",
    ]


def test_required_entrypoints_and_dockerfile_permissions_cover_all_path_launched_programs() -> None:
    required = set(_required_entrypoints())
    expected = _programs_started_by_path()
    missing = sorted(expected - required)
    assert missing == [], (
        "Programs started by path are missing from required_entrypoints in docker/strip_python_sources.sh: "
        f"{missing}"
    )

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

    for dockerfile in DOCKERFILES:
        content = dockerfile.read_text(encoding="utf-8")
        assert re.search(
            r"^RUN\s+chmod\s+\+x\b[^\n]*/app/runtime_hosting/_ssh_askpass_helper\.sh\b",
            content,
            re.MULTILINE,
        ), f"{dockerfile.name} must chmod +x /app/runtime_hosting/_ssh_askpass_helper.sh"


def test_stripped_tree_runs_required_entrypoints_message_hosts_and_tool_script_runner(tmp_path: Path) -> None:
    app_root = _build_stripped_tree(
        tmp_path,
        extra_files=(
            "runtime_hosting/_ssh_askpass_helper.sh",
            "custom_tools/tool_script_runner.py",
        ),
    )

    programs = _programs_started_by_path()
    assert "assistant_cli.py" in programs
    assert "runtime_hosting/_ssh_askpass_helper.py" in programs
    for relative in sorted(programs):
        source = app_root / relative
        assert source.with_suffix(".pyc").is_file(), (
            f"{relative} is started by path but is not compiled in the stripped tree"
        )
        assert resolve_python_entrypoint(source) == source.with_suffix(".pyc")

    config_path = tmp_path / "instance_config.yaml"
    auth_cmd = message_hosts.build_installation_authority_command(config_path, repo_root=app_root)
    team_cmd = message_hosts.build_team_services_command(config_path, repo_root=app_root)
    assert auth_cmd[2] == str(app_root / "assistant_cli.pyc")
    assert team_cmd[2] == str(app_root / "assistant_cli.pyc")

    # Verify custom_agents/tool_script_runtime.py's pattern: copying stripped tool_script_runner.pyc
    # under a .py filename and running it with -I -S executes the legacy bytecode cleanly.
    stripped_runner_pyc = app_root / "custom_tools" / "tool_script_runner.pyc"
    assert stripped_runner_pyc.is_file()
    scratch = tmp_path / "tool_script_scratch"
    scratch.mkdir()
    copied_runner = scratch / "tool_script_runner.py"
    shutil.copyfile(stripped_runner_pyc, copied_runner)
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


@pytest.mark.parametrize(
    "missing_entrypoint",
    ["assistant_cli.py", "runtime_hosting/_ssh_askpass_helper.py"],
)
def test_strip_python_sources_fails_closed_when_required_entrypoint_is_missing(
    tmp_path: Path,
    missing_entrypoint: str,
) -> None:
    app_root = tmp_path / "app"
    present = [relative for relative in _required_entrypoints() if relative != missing_entrypoint]
    _copy_files(app_root, present)

    result = _strip(app_root, tmp_path / "bin")

    assert result.returncode == 2
    assert "Missing compiled Python entrypoint" in result.stderr
    assert str((app_root / missing_entrypoint).with_suffix(".pyc")) in result.stderr
    # The build stops before deleting anything, so sources remain for diagnosis.
    assert (app_root / present[0]).is_file()


def test_ssh_askpass_wrapper_in_zero_py_stripped_tree_fifo_fd_and_hardening(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app_root = _build_stripped_tree(
        tmp_path,
        extra_files=("runtime_hosting/_ssh_askpass_helper.sh",),
    )
    wrapper = app_root / "runtime_hosting" / "_ssh_askpass_helper.sh"
    assert wrapper.is_file() and os.access(wrapper, os.X_OK)
    assert (app_root / "runtime_hosting" / "_ssh_askpass_helper.pyc").is_file()
    assert not (app_root / "runtime_hosting" / "_ssh_askpass_helper.py").exists()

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
        mp.setattr(ssh_credentials.subprocess, "run", _fake_ssh_add_run)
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

    # 1. FIFO mode in zero-.py stripped tree with session cwd, built via _build_askpass_env.
    session_dir = tmp_path / "session"
    session_dir.mkdir(mode=0o700)
    fifo_path = session_dir / "pw.fifo"
    os.mkfifo(fifo_path, 0o600)
    stop_event = threading.Event()
    fifo_secret = "StrippedFifoSecret!42"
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

    # 2. Inherited pipe FD mode in zero-.py stripped tree, built via _build_askpass_env.
    fd_secret = "StrippedPipePassphrase!99"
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

    # 7. Fail closed when neither _ssh_askpass_helper.py nor .pyc exists next to the wrapper.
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

    # 8. Source-tree wrapper also works over inherited pipe FD.
    source_wrapper = ssh_credentials._ASKPASS_HELPER_PATH
    source_result = _run_askpass_over_fd(source_wrapper, "SourceTreeSecret!5", env=fd_env)
    assert source_result.returncode == 0, source_result.stderr
    assert source_result.stdout == "SourceTreeSecret!5\n"

    # 9. Unresolvable bare python_executable logs a warning instead of silently falling back.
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
