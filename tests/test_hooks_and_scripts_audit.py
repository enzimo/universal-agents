"""Regression tests for the git hooks and the developer scripts they rely on.

Each test pins a defect that was reproduced before it was fixed:

- the hooks and ``scripts/run_tests.sh`` chose a Python by testing that a file
  was executable, so an environment whose base Python was gone failed every
  push with "bad interpreter" (``scripts/find_dev_python.sh`` now runs each
  candidate first);
- ``scripts/check_personal_details.py --pushed`` waited forever, or passed
  without checking anything, when it was not started by ``git push``;
- the personal-details check missed or mishandled several inputs (comment-like
  commit messages, a hidden first commit, submodules, links, wide text);
- four other scripts reported the wrong outcome on a failure path.

Everything runs in temporary folders with made-up interpreters and local git
repositories, so the tests need no network and no real environment.
"""

from __future__ import annotations

import os
import shutil
import stat
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from scripts import check_personal_details as details
from scripts import check_port_types, template_version, validate_agent_catalog, verify_runtime_install

REPO_ROOT = Path(__file__).resolve().parents[1]
HOOKS_DIR = REPO_ROOT / ".githooks"
SCRIPTS_DIR = REPO_ROOT / "scripts"
FIND_DEV_PYTHON = "find_dev_python.sh"
DETAILS_SCRIPT = "check_personal_details.py"
BOUNDARY_SUITE = "tests/test_runtime_architecture_boundaries.py"

# Addresses and paths are assembled at run time so this file itself passes the check.
AT = "@"
COMMITTER_EMAIL = f"1000+example-owner{AT}users.noreply.github.com"
REAL_LOOKING_EMAIL = f"jordan.rivera{AT}corp-mail.io"
SECOND_REAL_LOOKING_EMAIL = f"sam.okafor{AT}corp-mail.io"
REAL_LOOKING_HOME = "/" + "home" + "/jrivera/notes.txt"
NO_COMMIT = "0" * 40
SHELL = shutil.which("sh") or "/bin/sh"
BASH = shutil.which("bash")
MISSING_INTERPRETER = "/nonexistent-for-tests/bin/python3"

needs_posix_shell = pytest.mark.skipif(os.name != "posix", reason="the hooks and shell scripts are POSIX shell")


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------


def _executable(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


def _stale_interpreter(path: Path) -> Path:
    """An executable file whose interpreter is gone, like a console script in a moved environment."""

    return _executable(path, f"#!{MISSING_INTERPRETER}\n")


def _stale_environment(folder: Path) -> Path:
    for name in ("python", "pytest"):
        _stale_interpreter(folder / "bin" / name)
    return folder


def _recording_python(path: Path, log: Path, *, can_import: bool = True, real: bool = False) -> Path:
    """A stand-in interpreter that records how it was called.

    It answers the finder's probes (``-c``) and tool runs (``-m``) itself. With
    ``real`` it hands every other call, such as running a script, to the Python
    that runs these tests.
    """

    import_answer = "exit 0" if can_import else 'case "$2" in import*) exit 1 ;; esac; exit 0'
    fallback = f'exec "{sys.executable}" "$@"' if real else "exit 0"
    return _executable(
        path,
        "#!/bin/sh\n"
        'case "$1" in\n'
        f"    -c) {import_answer} ;;\n"
        f'    -m) echo "$0 $*" >> "{log}"; exit 0 ;;\n'
        "esac\n"
        f"{fallback}\n",
    )


def _tools_path(folder: Path, *extra: Path) -> str:
    """A PATH with git and the few commands the shell files call, and no Python of its own."""

    for name in ("git", "dirname", "sh", "cat"):
        found = shutil.which(name)
        assert found, f"{name} is needed on PATH to run these tests"
        _executable(folder / name, f'#!/bin/sh\nexec "{found}" "$@"\n')
    return os.pathsep.join(str(item) for item in (*extra, folder))


def _git_env(home: Path, **extra: str) -> dict[str, str]:
    # Git variables inherited from a hook that runs the tests would point these commands at the real repository.
    # An activated environment or a mailbox variable would likewise leak into what is under test.
    env = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith("GIT_") and name not in ("VIRTUAL_ENV", "EMAIL")
    }
    home.mkdir(parents=True, exist_ok=True)
    env.update(
        HOME=str(home),
        GIT_CONFIG_GLOBAL=os.devnull,
        GIT_CONFIG_SYSTEM=os.devnull,
        GIT_TERMINAL_PROMPT="0",
        GIT_AUTHOR_NAME="example-owner",
        GIT_AUTHOR_EMAIL=COMMITTER_EMAIL,
        GIT_COMMITTER_NAME="example-owner",
        GIT_COMMITTER_EMAIL=COMMITTER_EMAIL,
    )
    env.update(extra)
    return env


class Repo:
    """A temporary git repository with the scripts under test copied in."""

    def __init__(self, root: Path, home: Path) -> None:
        self.root = root
        self.env = _git_env(home)
        root.mkdir(parents=True, exist_ok=True)
        self.git("init", "--quiet", "--initial-branch=main", ".")

    def git(self, *args: str, cwd: Path | None = None) -> str:
        done = subprocess.run(
            ["git", *args], cwd=cwd or self.root, env=self.env, capture_output=True, text=True, check=False
        )
        assert done.returncode == 0, f"git {' '.join(args)}: {done.stderr}"
        return done.stdout.strip()

    def write(self, relative_path: str, text: str) -> Path:
        path = self.root / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path

    def commit(self, message: str, **files: str) -> str:
        for relative_path, text in files.items():
            self.write(relative_path, text)
        self.git("add", "--all")
        self.git("commit", "--quiet", "--allow-empty", "--cleanup=verbatim", "-m", message)
        return self.git("rev-parse", "HEAD")

    def install(self, *script_names: str) -> None:
        for name in script_names:
            target = self.root / "scripts" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(SCRIPTS_DIR / name, target)

    def check(self, *args: str, stdin: object = subprocess.DEVNULL, env: dict[str, str] | None = None):
        return subprocess.run(
            [sys.executable, str(SCRIPTS_DIR / DETAILS_SCRIPT), *args],
            cwd=self.root,
            env=env or self.env,
            stdin=stdin if not isinstance(stdin, str) else None,
            input=stdin if isinstance(stdin, str) else None,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )


@pytest.fixture
def repo(tmp_path: Path) -> Repo:
    return Repo(tmp_path / "checkout", tmp_path / "home")


def _find_dev_python(checkout: Path, *modules: str, env: dict[str, str]):
    return subprocess.run(
        [SHELL, str(checkout / "scripts" / FIND_DEV_PYTHON), *modules],
        cwd=checkout,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


# --------------------------------------------------------------------------
# scripts/find_dev_python.sh: which Python runs the developer tools
# --------------------------------------------------------------------------


@needs_posix_shell
def test_finder_prefers_a_working_checkout_environment(repo: Repo, tmp_path: Path) -> None:
    repo.install(FIND_DEV_PYTHON)
    log = tmp_path / "calls.log"
    own = _recording_python(repo.root / ".venv" / "bin" / "python", log)
    _recording_python(tmp_path / "pathbin" / "python3", log)
    env = dict(repo.env, PATH=_tools_path(tmp_path / "tools", tmp_path / "pathbin"))

    found = _find_dev_python(repo.root, "pytest", env=env)

    assert found.returncode == 0, found.stderr
    assert found.stdout.strip() == str(own)
    assert found.stderr == ""


@needs_posix_shell
def test_finder_skips_an_environment_whose_python_is_gone_and_says_so(repo: Repo, tmp_path: Path) -> None:
    repo.install(FIND_DEV_PYTHON)
    _stale_environment(repo.root / ".venv")
    on_path = _recording_python(tmp_path / "pathbin" / "python3", tmp_path / "calls.log")
    env = dict(repo.env, PATH=_tools_path(tmp_path / "tools", tmp_path / "pathbin"))

    found = _find_dev_python(repo.root, "pytest", env=env)

    assert found.returncode == 0, found.stderr
    assert found.stdout.strip() == str(on_path)
    assert "this checkout's .venv" in found.stderr
    assert "does not start" in found.stderr


@needs_posix_shell
def test_finder_reports_a_dangling_environment_link(repo: Repo, tmp_path: Path) -> None:
    repo.install(FIND_DEV_PYTHON)
    (repo.root / ".venv").symlink_to(tmp_path / "removed-worktree" / ".venv")
    on_path = _recording_python(tmp_path / "pathbin" / "python3", tmp_path / "calls.log")
    env = dict(repo.env, PATH=_tools_path(tmp_path / "tools", tmp_path / "pathbin"))

    found = _find_dev_python(repo.root, env=env)

    assert found.returncode == 0, found.stderr
    assert found.stdout.strip() == str(on_path)
    assert "does not start" in found.stderr


@needs_posix_shell
def test_finder_skips_a_python_without_the_needed_packages(repo: Repo, tmp_path: Path) -> None:
    repo.install(FIND_DEV_PYTHON)
    log = tmp_path / "calls.log"
    _recording_python(repo.root / ".venv" / "bin" / "python", log, can_import=False)
    activated = _recording_python(tmp_path / "activated" / "bin" / "python", log)
    env = dict(repo.env, PATH=_tools_path(tmp_path / "tools"), VIRTUAL_ENV=str(tmp_path / "activated"))

    found = _find_dev_python(repo.root, "pytest", "yaml", env=env)

    assert found.returncode == 0, found.stderr
    assert found.stdout.strip() == str(activated)
    assert "cannot import all of: pytest, yaml" in found.stderr


@needs_posix_shell
def test_finder_uses_the_main_checkout_environment_from_a_worktree(repo: Repo, tmp_path: Path) -> None:
    repo.install(FIND_DEV_PYTHON)
    repo.commit("add the finder")
    main_python = _recording_python(repo.root / ".venv" / "bin" / "python", tmp_path / "calls.log")
    worktree = tmp_path / "worktree"
    repo.git("worktree", "add", "--quiet", "-b", "side", str(worktree))
    env = dict(repo.env, PATH=_tools_path(tmp_path / "tools"))

    found = _find_dev_python(worktree, "pytest", env=env)

    assert found.returncode == 0, found.stderr
    assert found.stdout.strip() == str(main_python)


@needs_posix_shell
def test_finder_fails_with_what_it_tried_when_nothing_runs(repo: Repo, tmp_path: Path) -> None:
    repo.install(FIND_DEV_PYTHON)
    _stale_environment(repo.root / ".venv")
    env = dict(repo.env, PATH=_tools_path(tmp_path / "tools"))

    found = _find_dev_python(repo.root, "pytest", env=env)

    assert found.returncode == 1
    assert found.stdout == ""
    assert "no usable Python that can import pytest" in found.stderr
    assert "python3 on PATH: not found" in found.stderr
    assert "bad interpreter" not in found.stderr


@needs_posix_shell
def test_finder_refuses_text_that_is_not_a_module_name(repo: Repo, tmp_path: Path) -> None:
    repo.install(FIND_DEV_PYTHON)
    env = dict(repo.env, PATH=_tools_path(tmp_path / "tools"))

    found = _find_dev_python(repo.root, "pytest; import os", env=env)

    assert found.returncode == 2
    assert "not a module name" in found.stderr


# --------------------------------------------------------------------------
# .githooks
# --------------------------------------------------------------------------


@needs_posix_shell
@pytest.mark.parametrize("hook", ["pre-commit", "commit-msg", "pre-push"])
def test_hooks_are_executable_posix_shell(hook: str) -> None:
    path = HOOKS_DIR / hook
    assert os.access(path, os.X_OK), f"{hook} must be executable or git skips it"
    assert path.read_text(encoding="utf-8").startswith("#!/bin/sh\n")
    parsed = subprocess.run([SHELL, "-n", str(path)], capture_output=True, text=True, check=False)
    assert parsed.returncode == 0, parsed.stderr


def _hook_checkout(repo: Repo) -> str:
    """A checkout the pre-push hook can run in; returns the pre-push input for its first commit."""

    repo.install(FIND_DEV_PYTHON, DETAILS_SCRIPT)
    shutil.copytree(HOOKS_DIR, repo.root / ".githooks")
    repo.write(BOUNDARY_SUITE, "def test_nothing() -> None:\n    pass\n")
    tip = repo.commit("first commit")
    return f"refs/heads/main {tip} refs/heads/main {NO_COMMIT}\n"


def _run_pre_push(repo: Repo, push_input: str, env: dict[str, str]):
    return subprocess.run(
        [SHELL, ".githooks/pre-push", "origin", "https://git.example/project.git"],
        cwd=repo.root,
        env=env,
        input=push_input,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


@needs_posix_shell
def test_pre_push_survives_an_environment_whose_python_is_gone(repo: Repo, tmp_path: Path) -> None:
    """Critic Observer #33: an executable .venv/bin/pytest with a dead interpreter failed every push."""

    push_input = _hook_checkout(repo)
    _stale_environment(repo.root / ".venv")
    log = tmp_path / "calls.log"
    on_path = _recording_python(tmp_path / "pathbin" / "python3", log, real=True)
    env = dict(repo.env, PATH=_tools_path(tmp_path / "tools", tmp_path / "pathbin"))

    pushed = _run_pre_push(repo, push_input, env)

    assert pushed.returncode == 0, pushed.stderr
    assert "bad interpreter" not in pushed.stderr
    assert "cannot use this checkout's .venv" in pushed.stderr
    assert log.read_text(encoding="utf-8").splitlines() == [f"{on_path} -m pytest {BOUNDARY_SUITE} -q"]


@needs_posix_shell
def test_pre_push_runs_the_boundary_suite_with_the_checkout_environment(repo: Repo, tmp_path: Path) -> None:
    push_input = _hook_checkout(repo)
    log = tmp_path / "calls.log"
    own = _recording_python(repo.root / ".venv" / "bin" / "python", log)
    _recording_python(tmp_path / "pathbin" / "python3", tmp_path / "path-calls.log", real=True)
    env = dict(repo.env, PATH=_tools_path(tmp_path / "tools", tmp_path / "pathbin"))

    pushed = _run_pre_push(repo, push_input, env)

    assert pushed.returncode == 0, pushed.stderr
    assert log.read_text(encoding="utf-8").splitlines() == [f"{own} -m pytest {BOUNDARY_SUITE} -q"]
    assert not (tmp_path / "path-calls.log").exists()


@needs_posix_shell
def test_pre_push_skips_the_boundary_suite_with_a_notice_when_no_python_can_run_it(
    repo: Repo, tmp_path: Path
) -> None:
    push_input = _hook_checkout(repo)
    _stale_environment(repo.root / ".venv")
    log = tmp_path / "calls.log"
    _recording_python(tmp_path / "pathbin" / "python3", log, can_import=False, real=True)
    env = dict(repo.env, PATH=_tools_path(tmp_path / "tools", tmp_path / "pathbin"))

    pushed = _run_pre_push(repo, push_input, env)

    assert pushed.returncode == 0, pushed.stderr
    assert "skipping architecture boundary check" in pushed.stderr
    assert "no usable Python that can import pytest, yaml, pydantic, strands" in pushed.stderr
    assert not log.exists()


@needs_posix_shell
def test_pre_push_still_refuses_personal_details_before_running_any_suite(repo: Repo, tmp_path: Path) -> None:
    _hook_checkout(repo)
    tip = repo.commit("add contact", **{"contact.txt": f"write to {REAL_LOOKING_EMAIL}\n"})
    log = tmp_path / "calls.log"
    _recording_python(tmp_path / "pathbin" / "python3", log, real=True)
    env = dict(repo.env, PATH=_tools_path(tmp_path / "tools", tmp_path / "pathbin"))

    pushed = _run_pre_push(repo, f"refs/heads/main {tip} refs/heads/main {NO_COMMIT}\n", env)

    assert pushed.returncode == 1
    assert REAL_LOOKING_EMAIL in pushed.stderr
    assert not log.exists()


# --------------------------------------------------------------------------
# scripts/run_tests.sh
# --------------------------------------------------------------------------


def _run_tests_checkout(repo: Repo) -> None:
    repo.install(FIND_DEV_PYTHON, "run_tests.sh")


def _run_tests(repo: Repo, *args: str, env: dict[str, str]):
    assert BASH, "bash is needed to run scripts/run_tests.sh"
    return subprocess.run(
        [BASH, str(repo.root / "scripts" / "run_tests.sh"), *args],
        cwd=repo.root,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


@needs_posix_shell
def test_run_tests_survives_an_environment_whose_python_is_gone(repo: Repo, tmp_path: Path) -> None:
    _run_tests_checkout(repo)
    _stale_environment(repo.root / ".venv")
    log = tmp_path / "calls.log"
    on_path = _recording_python(tmp_path / "pathbin" / "python3", log)
    env = dict(repo.env, PATH=_tools_path(tmp_path / "tools", tmp_path / "pathbin"))

    ran = _run_tests(repo, "collect", "-q", env=env)

    assert ran.returncode == 0, ran.stderr
    assert "bad interpreter" not in ran.stderr
    assert log.read_text(encoding="utf-8").splitlines() == [f"{on_path} -m pytest --collect-only -q"]


@needs_posix_shell
def test_run_tests_runs_pytest_as_a_module_of_the_checkout_environment(repo: Repo, tmp_path: Path) -> None:
    """A moved environment keeps a working bin/python while bin/pytest still names the old path."""

    _run_tests_checkout(repo)
    log = tmp_path / "calls.log"
    own = _recording_python(repo.root / ".venv" / "bin" / "python", log)
    _stale_interpreter(repo.root / ".venv" / "bin" / "pytest")
    env = dict(repo.env, PATH=_tools_path(tmp_path / "tools"))

    ran = _run_tests(repo, "full", "tests/test_one.py", env=env)

    assert ran.returncode == 0, ran.stderr
    assert log.read_text(encoding="utf-8").splitlines() == [
        f"{own} -m pytest --tb=short --show-capture=no tests/test_one.py"
    ]


@needs_posix_shell
def test_run_tests_says_what_to_do_when_no_python_can_run_the_profile(repo: Repo, tmp_path: Path) -> None:
    _run_tests_checkout(repo)
    _stale_environment(repo.root / ".venv")
    env = dict(repo.env, PATH=_tools_path(tmp_path / "tools"))

    ran = _run_tests(repo, "full", env=env)

    assert ran.returncode == 1
    assert "no Python here can run the 'full' profile" in ran.stderr
    assert "set PYTHON" in ran.stderr
    assert "bad interpreter" not in ran.stderr


@needs_posix_shell
def test_run_tests_help_and_overrides_need_no_environment(repo: Repo, tmp_path: Path) -> None:
    _run_tests_checkout(repo)
    _stale_environment(repo.root / ".venv")
    log = tmp_path / "calls.log"
    named = _recording_python(tmp_path / "named" / "pytest", log)
    env = dict(repo.env, PATH=_tools_path(tmp_path / "tools"))

    helped = _run_tests(repo, "--help", env=env)
    ran = _run_tests(repo, "live", env=dict(env, PYTEST=str(named)))

    assert helped.returncode == 0, helped.stderr
    assert "Usage: scripts/run_tests.sh" in helped.stdout
    assert ran.returncode == 0, ran.stderr
    assert log.read_text(encoding="utf-8").splitlines() == [f"{named} -m live and not external"]


# --------------------------------------------------------------------------
# scripts/check_personal_details.py --pushed and --commits
# --------------------------------------------------------------------------


def _published_repo(repo: Repo, tmp_path: Path) -> None:
    """Give the repository a remote that already has its first commit."""

    repo.commit("first commit", **{"readme.txt": "hello\n"})
    remote = tmp_path / "remote.git"
    repo.git("init", "--quiet", "--bare", str(remote))
    repo.git("remote", "add", "origin", str(remote))
    repo.git("push", "--quiet", "origin", "main")


def test_pushed_checks_exactly_the_commits_git_names(repo: Repo, tmp_path: Path) -> None:
    """The hook's behavior is unchanged: named tips are checked, and nothing else."""

    _published_repo(repo, tmp_path)
    repo.git("checkout", "--quiet", "-b", "clean")
    clean_tip = repo.commit("clean work", **{"clean.txt": "fine\n"})
    repo.git("checkout", "--quiet", "main")
    bad_tip = repo.commit("add contact", **{"contact.txt": f"write to {REAL_LOOKING_EMAIL}\n"})

    bad = repo.check("--pushed", stdin=f"refs/heads/main {bad_tip} refs/heads/main {NO_COMMIT}\n")
    clean = repo.check("--pushed", stdin=f"refs/heads/clean {clean_tip} refs/heads/clean {NO_COMMIT}\n")
    deletion = repo.check("--pushed", stdin=f"(delete) {NO_COMMIT} refs/heads/old {bad_tip}\n")

    assert bad.returncode == 1
    assert f"commit {bad_tip[:12]} contact.txt:1: email address: {REAL_LOOKING_EMAIL}" in bad.stderr
    assert "no pre-push input" not in bad.stderr
    # HEAD has an unpushed commit with a finding, but git named other commits.
    assert (clean.returncode, clean.stderr) == (0, "")
    assert (deletion.returncode, deletion.stderr) == (0, "")


def test_pushed_without_input_checks_the_unpushed_commits_instead_of_passing(repo: Repo, tmp_path: Path) -> None:
    """Critic Observer #34: with an empty standard input the check passed without reading anything."""

    _published_repo(repo, tmp_path)
    bad_tip = repo.commit("add contact", **{"contact.txt": f"write to {REAL_LOOKING_EMAIL}\n"})

    checked = repo.check("--pushed", stdin=subprocess.DEVNULL)

    assert checked.returncode == 1
    assert f"commit {bad_tip[:12]} contact.txt:1: email address: {REAL_LOOKING_EMAIL}" in checked.stderr
    assert "no pre-push input on standard input" in checked.stderr
    assert "1 commit(s) on HEAD that no remote branch has" in checked.stderr
    assert "--commits origin/main..HEAD" in checked.stderr


def test_pushed_without_input_and_nothing_unpushed_passes_quietly(repo: Repo, tmp_path: Path) -> None:
    """What the hook sees when a push uploads nothing: no commits to read, no extra output."""

    _published_repo(repo, tmp_path)

    checked = repo.check("--pushed", stdin=subprocess.DEVNULL)

    assert (checked.returncode, checked.stdout, checked.stderr) == (0, "", "")


@needs_posix_shell
def test_pushed_on_a_terminal_does_not_wait_for_input(repo: Repo, tmp_path: Path) -> None:
    """Critic Observer #34: started by hand in a terminal, the check waited for typed input."""

    import pty

    _published_repo(repo, tmp_path)
    controller, terminal = pty.openpty()
    try:
        checked = repo.check("--pushed", stdin=terminal)
    finally:
        os.close(controller)
        os.close(terminal)

    assert checked.returncode == 0, checked.stderr
    assert "no pre-push input on standard input" in checked.stderr
    assert "0 commit(s) on HEAD that no remote branch has" in checked.stderr


def test_pushed_stops_waiting_for_a_pipe_nobody_writes_to(
    repo: Repo, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Critic Observer #34: an agent shell leaves standard input open, and the check never returned."""

    _published_repo(repo, tmp_path)
    repo.commit("add contact", **{"contact.txt": f"write to {REAL_LOOKING_EMAIL}\n"})
    read_end, write_end = os.pipe()
    for name in [name for name in os.environ if name.startswith("GIT_")]:
        monkeypatch.delenv(name)
    for name, value in repo.env.items():
        monkeypatch.setenv(name, value)
    monkeypatch.chdir(repo.root)
    monkeypatch.setattr(details, "PUSH_INPUT_WAIT_SECONDS", 0.2)
    with os.fdopen(read_end, "r", encoding="utf-8") as silent_input:
        monkeypatch.setattr(sys, "stdin", silent_input)
        finished: list[int] = []
        worker = threading.Thread(target=lambda: finished.append(details.main(["--pushed"])), daemon=True)
        worker.start()
        worker.join(timeout=30)
        still_waiting = worker.is_alive()
        os.close(write_end)  # Lets the reading thread end before the stream is closed.
        worker.join(timeout=30)

    assert not still_waiting, "--pushed kept waiting for standard input"
    assert finished == [1]
    assert "no pre-push input on standard input" in capsys.readouterr().err


def test_read_push_input_returns_what_a_pipe_delivers_and_nothing_for_a_missing_stream() -> None:
    read_end, write_end = os.pipe()
    with os.fdopen(read_end, "r", encoding="utf-8") as fed_input:
        os.write(write_end, b"refs/heads/main abc refs/heads/main def\n")
        os.close(write_end)
        assert details.read_push_input(fed_input, wait_seconds=5) == "refs/heads/main abc refs/heads/main def\n"

    assert details.read_push_input(None) is None


def test_commits_checks_the_named_revisions(repo: Repo, tmp_path: Path) -> None:
    _published_repo(repo, tmp_path)
    bad_tip = repo.commit("add contact", **{"contact.txt": f"write to {REAL_LOOKING_EMAIL}\n"})
    repo.commit("more work", **{"more.txt": "fine\n"})

    branch = repo.check("--commits", "origin/main..HEAD")
    last_only = repo.check("--commits", "HEAD^!")

    assert branch.returncode == 1
    assert f"commit {bad_tip[:12]} contact.txt:1: email address: {REAL_LOOKING_EMAIL}" in branch.stderr
    assert (last_only.returncode, last_only.stderr) == (0, "")


def test_commits_refuses_options_and_reports_unknown_revisions_without_a_traceback(repo: Repo) -> None:
    repo.commit("first commit", **{"readme.txt": "hello\n"})
    output_file = repo.root / "written-by-git.txt"

    option = repo.check("--commits", f"--output={output_file}")
    attached_option = repo.check(f"--commits=--output={output_file}")
    unknown = repo.check("--commits", "no-such-branch..HEAD")

    assert option.returncode == 2
    assert attached_option.returncode == 2
    assert "--commits takes revisions, not options" in attached_option.stderr
    assert not output_file.exists()
    assert unknown.returncode == 2
    assert "Could not check: git" in unknown.stderr
    assert "no-such-branch" in unknown.stderr
    assert "Traceback" not in unknown.stderr


def test_help_explains_pushed_and_commits(repo: Repo) -> None:
    helped = " ".join(repo.check("--help").stdout.split())

    assert "Git's pre-push hook names them on standard input" in helped
    assert "it does not wait" in helped
    assert "--commits REVISION" in helped
    assert "origin/main..HEAD" in helped


# --------------------------------------------------------------------------
# scripts/check_personal_details.py: inputs the check missed or mishandled
# --------------------------------------------------------------------------


def test_commit_message_lines_that_start_with_a_hash_are_checked(repo: Repo) -> None:
    """`git commit -m "#12 ..."` keeps the line, so skipping it as a comment hid its content."""

    repo.commit("first commit", **{"readme.txt": "hello\n"})
    tip = repo.commit(f"#12 thanks to {REAL_LOOKING_EMAIL}\n\n# and {SECOND_REAL_LOOKING_EMAIL}")

    checked = repo.check()

    assert checked.returncode == 1
    assert f"commit {tip[:12]} message:1: email address: {REAL_LOOKING_EMAIL}" in checked.stderr
    assert f"commit {tip[:12]} message:3: email address: {SECOND_REAL_LOOKING_EMAIL}" in checked.stderr


def test_message_being_written_still_ignores_what_git_will_remove(repo: Repo) -> None:
    repo.commit("first commit", **{"readme.txt": "hello\n"})
    message = repo.write(
        "MESSAGE",
        f"Fix the parser\n# Author: someone <{REAL_LOOKING_EMAIL}>\n{details.SCISSORS}\n+{SECOND_REAL_LOOKING_EMAIL}\n",
    )

    checked = repo.check("--message", str(message))

    assert (checked.returncode, checked.stderr) == (0, "")


def test_first_commit_is_checked_when_git_is_set_to_hide_it(repo: Repo) -> None:
    """log.showRoot=false hides the first commit's content from `git log --patch`."""

    first = repo.commit("first commit", **{"contact.txt": f"write to {REAL_LOOKING_EMAIL}\n"})
    repo.git("rm", "--quiet", "contact.txt")
    repo.commit("remove contact")
    repo.git("config", "log.showRoot", "false")

    checked = repo.check()

    assert checked.returncode == 1
    assert f"commit {first[:12]} contact.txt:1: email address: {REAL_LOOKING_EMAIL}" in checked.stderr


def test_history_line_numbers_ignore_the_hunk_context_setting(repo: Repo) -> None:
    numbered = "".join(f"line {number}\n" for number in range(1, 21))
    repo.commit("first commit", **{"notes.txt": numbered})
    edited = numbered.replace("line 3\n", "third\n").replace("line 6\n", f"write to {REAL_LOOKING_EMAIL}\n")
    tip = repo.commit("edit notes", **{"notes.txt": edited})
    repo.git("config", "diff.interHunkContext", "5")

    checked = repo.check("--commits", "HEAD^!")

    assert f"commit {tip[:12]} notes.txt:6: email address: {REAL_LOOKING_EMAIL}" in checked.stderr


def test_lock_files_are_skipped_in_history_under_any_folder_name(repo: Repo) -> None:
    """Git quotes paths with letters outside ASCII, which hid the lock file's name."""

    repo.commit("add lock file", **{"caf\u00e9/package-lock.json": f"author {REAL_LOOKING_EMAIL}\n"})

    checked = repo.check()

    assert (checked.returncode, checked.stderr) == (0, "")


def test_staged_submodule_is_skipped_and_other_staged_files_are_still_checked(repo: Repo, tmp_path: Path) -> None:
    """A staged submodule has no file content, and asking git for it stopped the commit with a traceback."""

    repo.commit("first commit", **{"readme.txt": "hello\n"})
    library = Repo(tmp_path / "library", tmp_path / "home")
    library.commit("library", **{"lib.txt": "code\n"})
    repo.git("-c", "protocol.file.allow=always", "submodule", "--quiet", "add", str(library.root), "vendor/library")
    repo.write("contact.txt", f"write to {REAL_LOOKING_EMAIL}\n")
    repo.git("add", "contact.txt")

    checked = repo.check("--staged")

    assert checked.returncode == 1
    assert "Traceback" not in checked.stderr
    assert f"contact.txt (staged):1: email address: {REAL_LOOKING_EMAIL}" in checked.stderr


@needs_posix_shell
def test_staged_file_that_replaces_a_link_is_checked(repo: Repo) -> None:
    (repo.root / "target.txt").write_text("fine\n", encoding="utf-8")
    (repo.root / "contact.txt").symlink_to("target.txt")
    repo.commit("add link")
    (repo.root / "contact.txt").unlink()
    repo.write("contact.txt", f"write to {REAL_LOOKING_EMAIL}\n")
    repo.git("add", "contact.txt")

    checked = repo.check("--staged")

    assert checked.returncode == 1
    assert f"contact.txt (staged):1: email address: {REAL_LOOKING_EMAIL}" in checked.stderr


def test_missing_commit_identity_is_explained_without_a_traceback(repo: Repo, tmp_path: Path) -> None:
    repo.commit("first commit", **{"readme.txt": "hello\n"})
    repo.git("config", "user.useConfigOnly", "true")
    anonymous = {name: value for name, value in repo.env.items() if not name.startswith(("GIT_AUTHOR", "GIT_COMMITTER"))}

    checked = repo.check("--staged", env=anonymous)

    assert checked.returncode == 2
    assert "Traceback" not in checked.stderr
    assert "Could not check: git var GIT_AUTHOR_IDENT failed" in checked.stderr
    assert "user.email" in checked.stderr or "user.name" in checked.stderr


def test_outside_a_repository_is_explained_without_a_traceback(tmp_path: Path) -> None:
    folder = tmp_path / "plain-folder"
    folder.mkdir()
    env = _git_env(tmp_path / "home", GIT_CEILING_DIRECTORIES=str(tmp_path))

    checked = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / DETAILS_SCRIPT)],
        cwd=folder,
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )

    assert checked.returncode == 2
    assert "Traceback" not in checked.stderr
    assert "not a git repository" in checked.stderr


@needs_posix_shell
def test_tracked_link_is_checked_by_its_target_path_not_the_file_behind_it(repo: Repo, tmp_path: Path) -> None:
    """A link is stored as the path it points to; the file behind it may be private and outside the repository."""

    outside = tmp_path / "outside.txt"
    outside.write_text(f"private {REAL_LOOKING_EMAIL}\n", encoding="utf-8")
    (repo.root / "outside-link").symlink_to(os.path.relpath(outside, repo.root))
    (repo.root / "home-link").symlink_to(REAL_LOOKING_HOME)
    repo.git("add", "--all")

    findings = details.scan_tracked_files(repo.root, details.Allowlist())

    assert findings == [details.Finding("home-link:1", "home folder", "/" + "home" + "/jrivera")]


def test_utf16_text_is_checked_instead_of_being_skipped_as_binary(repo: Repo) -> None:
    repo.commit("first commit", **{"readme.txt": "hello\n"})
    for name, encoding in (("wide.txt", "utf-16"), ("wider.txt", "utf-32")):
        (repo.root / name).write_bytes(f"write to {REAL_LOOKING_EMAIL}\n".encode(encoding))
    (repo.root / "image.bin").write_bytes(b"\x89PNG\x00\x00" + REAL_LOOKING_EMAIL.encode())
    repo.git("add", "--all")

    staged = repo.check("--staged")
    tracked = details.scan_tracked_files(repo.root, details.Allowlist())

    assert staged.returncode == 1
    for name in ("wide.txt", "wider.txt"):
        assert f"{name} (staged):1: email address: {REAL_LOOKING_EMAIL}" in staged.stderr
        assert details.Finding(f"{name}:1", "email address", REAL_LOOKING_EMAIL) in tracked
    assert "image.bin" not in staged.stderr


# --------------------------------------------------------------------------
# Other scripts: failure paths that reported the wrong outcome
# --------------------------------------------------------------------------


def test_port_type_check_reports_a_mypy_run_that_did_not_finish(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A crashed mypy prints no errors, which read as every baseline having shrunk."""

    monkeypatch.setattr(check_port_types, "_discover_port_consumers", lambda: ["custom_agents/agent_host.py"])
    crashing_mypy = [sys.executable, "-c", "import sys; sys.stderr.write('INTERNAL ERROR: boom\\n'); sys.exit(2)"]

    outcome = check_port_types._check_consumers(crashing_mypy)

    reported = capsys.readouterr().err
    assert outcome == 2
    assert "did not finish (exit status 2)" in reported
    assert "INTERNAL ERROR: boom" in reported
    assert "lower baseline" not in reported
    assert "shrank" not in reported


def test_port_type_check_still_compares_counts_when_mypy_finishes(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    consumer = "custom_agents/agent_host.py"
    monkeypatch.setattr(check_port_types, "_discover_port_consumers", lambda: [consumer])
    monkeypatch.setattr(check_port_types, "CONSUMER_MYPY_ERROR_BASELINE", {consumer: 1})
    two_errors = f"print('{consumer}:1: error: a\\n{consumer}:2: error: b'); raise SystemExit(1)"

    outcome = check_port_types._check_consumers([sys.executable, "-c", two_errors])

    assert outcome == 1
    assert f"{consumer}: 2 errors (baseline 1)" in capsys.readouterr().err


def test_runtime_install_check_recognizes_tools_however_their_name_is_written() -> None:
    """pip-audit installs under the name "pip_audit", which an exact comparison missed."""

    installed = ["pip_audit", "PyTest", "pytest.asyncio", "mkdocs_material", "pydantic", "pytest-timeout-like", None]

    assert verify_runtime_install.development_tools_among(installed) == [
        "mkdocs-material",
        "pip-audit",
        "pytest",
        "pytest-asyncio",
    ]
    assert verify_runtime_install.development_tools_among(["pydantic", "PyYAML", None]) == []


def test_catalog_validator_refuses_an_env_file_that_does_not_exist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A mistyped --env was skipped silently, so the catalog passed against other settings."""

    variable = "UA_AUDIT_TEST_ENV_FILE_VALUE"
    monkeypatch.delenv(variable, raising=False)
    env_file = tmp_path / "team.env"
    env_file.write_text(f"{variable}=loaded\n", encoding="utf-8")

    with pytest.raises(FileNotFoundError, match="env file not found"):
        validate_agent_catalog._load_env_file(str(tmp_path / "typo.env"))
    validate_agent_catalog._load_env_file(None)
    assert variable not in os.environ

    validate_agent_catalog._load_env_file(str(env_file))
    try:
        assert os.environ[variable] == "loaded"
    finally:
        os.environ.pop(variable, None)


def test_template_merge_error_is_not_read_as_a_conflict(monkeypatch: pytest.MonkeyPatch) -> None:
    """`git merge-file` exits 255 on an error with no output; writing that out emptied the local file."""

    real_run = subprocess.run

    def failing_merge(command, **kwargs):
        if command[:2] == ["git", "merge-file"]:
            return subprocess.CompletedProcess(command, 255, stdout=b"", stderr=b"error: Could not stat ours\n")
        return real_run(command, **kwargs)

    monkeypatch.setattr(template_version.subprocess, "run", failing_merge)

    with pytest.raises(template_version.TemplateVersionError, match="exit status 255.*Could not stat ours"):
        template_version.merge_three_way(b"local\n", b"base\n", b"new\n")


def test_template_merge_still_reports_real_conflicts_and_clean_merges() -> None:
    conflicted, has_conflicts = template_version.merge_three_way(b"local\n", b"base\n", b"new\n")
    merged, merged_has_conflicts = template_version.merge_three_way(b"a\nb\nc\n", b"a\nb\nc\n", b"a\nb\nC\n")

    assert has_conflicts
    assert b"<<<<<<< local" in conflicted
    assert (merged, merged_has_conflicts) == (b"a\nb\nC\n", False)
