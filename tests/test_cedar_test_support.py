"""Unit and subprocess tests for ``tests.cedar_test_support`` and ``_CedarTestPlugin``."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from access_control.cedar import ACCESS_PROTOCOL_VERSION, AUTHORIZER_BINARY
from tests.cedar_test_support import (
    CEDAR_SKIP_REASON,
    REPO_ROOT,
    REQUIRE_CEDAR_ENV_VAR,
    clear_cedar_binary_cache,
    find_cedar_binary,
    require_cedar_binary,
)


def _write_fake_binary(path: Path, *, protocol_version: int = ACCESS_PROTOCOL_VERSION, exit_code: int = 0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(
        {
            "protocol_version": protocol_version,
            "message_type": "access_ready",
            "policy_digest": "test-digest",
        }
    )
    path.write_text(
        f"#!/bin/sh\necho '{payload}'\nexit {exit_code}\n",
        encoding="utf-8",
    )
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


def _seed_crate_and_cedar_files(root: Path, *, access_rs: str = "fn main() {}\n") -> None:
    (root / "rust" / AUTHORIZER_BINARY / "src").mkdir(parents=True, exist_ok=True)
    (root / "rust" / AUTHORIZER_BINARY / "Cargo.toml").write_text("[package]\nname = 'ua-cedar-authorizer'\n", encoding="utf-8")
    (root / "rust" / AUTHORIZER_BINARY / "src" / "main.rs").write_text(access_rs, encoding="utf-8")
    (root / "ua_definitions" / "access" / "cedar").mkdir(parents=True, exist_ok=True)
    (root / "ua_definitions" / "access" / "cedar" / "policies.cedar").write_text("permit(principal, action, resource);\n", encoding="utf-8")
    (root / "ua_definitions" / "access" / "cedar" / "schema.cedarschema").write_text("namespace UA {}\n", encoding="utf-8")


def _make_worktree(tmp_path: Path, *, main_rs: str = "fn main() {}\n", worktree_rs: str = "fn main() {}\n") -> tuple[Path, Path]:
    main_root = tmp_path / "main-repo"
    worktree_root = tmp_path / "worktree-1"
    git_common = main_root / ".git"
    wt_gitdir = git_common / "worktrees" / "worktree-1"
    wt_gitdir.mkdir(parents=True)
    (wt_gitdir / "commondir").write_text("../..\n", encoding="utf-8")
    worktree_root.mkdir(parents=True)
    (worktree_root / ".git").write_text(f"gitdir: {wt_gitdir}\n", encoding="utf-8")
    _seed_crate_and_cedar_files(main_root, access_rs=main_rs)
    _seed_crate_and_cedar_files(worktree_root, access_rs=worktree_rs)
    return main_root, worktree_root


@pytest.fixture(autouse=True)
def _reset_cache() -> Any:
    clear_cedar_binary_cache()
    yield
    clear_cedar_binary_cache()


def test_explicit_env_overrides_take_precedence_and_fail_closed_when_invalid(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    local_bin = _write_fake_binary(repo_root / "target" / "debug" / AUTHORIZER_BINARY)
    override_bin = _write_fake_binary(tmp_path / "custom" / AUTHORIZER_BINARY)

    assert find_cedar_binary(repo_root=repo_root, env={"UA_CEDAR_AUTHORIZER_BIN": str(override_bin)}) == override_bin.resolve()
    assert find_cedar_binary(repo_root=repo_root, env={"UA_CEDAR_AUTHORIZER_BINARY": str(override_bin)}) == override_bin.resolve()
    # Explicit override pointing to a missing file never silently falls back to target/debug.
    assert find_cedar_binary(repo_root=repo_root, env={"UA_CEDAR_AUTHORIZER_BIN": str(tmp_path / "missing")}) is None
    # Without override, local target/debug is used.
    assert find_cedar_binary(repo_root=repo_root, env={}) == local_bin.resolve()


def test_cargo_target_dir_is_honored_before_worktree_fallback(tmp_path: Path) -> None:
    main_root, worktree_root = _make_worktree(tmp_path)
    _write_fake_binary(main_root / "target" / "debug" / AUTHORIZER_BINARY)
    cargo_target = tmp_path / "shared-target"
    cargo_bin = _write_fake_binary(cargo_target / "release" / AUTHORIZER_BINARY)

    found = find_cedar_binary(repo_root=worktree_root, env={"CARGO_TARGET_DIR": str(cargo_target)})
    assert found == cargo_bin.resolve()


def test_worktree_reuses_compatible_main_checkout_binary(tmp_path: Path) -> None:
    main_root, worktree_root = _make_worktree(tmp_path)
    main_bin = _write_fake_binary(main_root / "target" / "debug" / AUTHORIZER_BINARY)

    found = find_cedar_binary(repo_root=worktree_root, env={})
    assert found == main_bin.resolve()


def test_worktree_refuses_main_binary_when_rust_crate_sources_differ(tmp_path: Path) -> None:
    main_root, worktree_root = _make_worktree(
        tmp_path,
        main_rs="fn main() { /* v1 */ }\n",
        worktree_rs="fn main() { /* v2 edited in worktree */ }\n",
    )
    _write_fake_binary(main_root / "target" / "debug" / AUTHORIZER_BINARY)

    assert find_cedar_binary(repo_root=worktree_root, env={}) is None


def test_worktree_refuses_main_binary_when_protocol_probe_fails_or_mismatches(tmp_path: Path) -> None:
    main_root, worktree_root = _make_worktree(tmp_path)
    _write_fake_binary(
        main_root / "target" / "debug" / AUTHORIZER_BINARY,
        protocol_version=ACCESS_PROTOCOL_VERSION + 1,
    )
    assert find_cedar_binary(repo_root=worktree_root, env={}) is None

    clear_cedar_binary_cache()
    _write_fake_binary(main_root / "target" / "debug" / AUTHORIZER_BINARY, exit_code=2)
    assert find_cedar_binary(repo_root=worktree_root, env={}) is None


def test_require_cedar_binary_skips_by_default_and_fails_when_strict(tmp_path: Path) -> None:
    empty_repo = tmp_path / "empty-repo"
    empty_repo.mkdir()

    with pytest.raises(pytest.skip.Exception, match="ua-cedar-authorizer"):
        require_cedar_binary(repo_root=empty_repo, env={})

    with pytest.raises(pytest.fail.Exception, match=f"{REQUIRE_CEDAR_ENV_VAR}=1"):
        require_cedar_binary(repo_root=empty_repo, env={REQUIRE_CEDAR_ENV_VAR: "1"})


def test_conftest_emits_warning_on_cedar_skip_and_fails_under_require_cedar(tmp_path: Path) -> None:
    sample_test = tmp_path / "test_sample_cedar_skip.py"
    sample_test.write_text(
        "from tests.cedar_test_support import needs_cedar\n"
        "@needs_cedar\n"
        "def test_dummy_cedar() -> None:\n"
        "    assert True\n",
        encoding="utf-8",
    )
    base_env = dict(os.environ)
    base_env["PYTHONPATH"] = f"{REPO_ROOT}{os.pathsep}{REPO_ROOT / 'tests'}"
    base_env["UA_CEDAR_AUTHORIZER_BIN"] = str(tmp_path / "missing-cedar")
    base_env.pop("UA_CEDAR_AUTHORIZER_BINARY", None)
    base_env.pop(REQUIRE_CEDAR_ENV_VAR, None)

    skipped_run = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-c", str(REPO_ROOT / "pytest.ini"), "-p", "tests.conftest", str(sample_test)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        env=base_env,
        timeout=30,
        check=False,
    )
    assert skipped_run.returncode == 0, skipped_run.stdout + skipped_run.stderr
    assert "1 skipped" in skipped_run.stdout
    assert "WARNING: 1 Cedar-backed test(s) were skipped" in skipped_run.stdout

    strict_env = dict(base_env)
    strict_env[REQUIRE_CEDAR_ENV_VAR] = "1"
    failed_run = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-c", str(REPO_ROOT / "pytest.ini"), "-p", "tests.conftest", str(sample_test)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        env=strict_env,
        timeout=30,
        check=False,
    )
    assert failed_run.returncode != 0, failed_run.stdout + failed_run.stderr
    assert "1 error" in failed_run.stdout
    assert f"{REQUIRE_CEDAR_ENV_VAR}=1 is set" in failed_run.stdout
    assert CEDAR_SKIP_REASON in failed_run.stdout
