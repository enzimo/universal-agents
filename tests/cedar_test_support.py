"""Shared test-side discovery for the real ``ua-cedar-authorizer`` binary.

Why this module exists:
- In a fresh git worktree, ``<worktree>/target/debug/ua-cedar-authorizer`` does not exist
  until Cargo builds it, causing Cedar-backed access tests to skip silently unless the
  caller notices the skip count.
- Centralizing binary lookup lets tests reuse an existing compatible build via:
  1. Explicit ``UA_CEDAR_AUTHORIZER_BIN`` or ``UA_CEDAR_AUTHORIZER_BINARY`` override
     (never falls back silently when explicitly set to an invalid path).
  2. ``CARGO_TARGET_DIR`` (``debug`` then ``release``).
  3. This checkout's ``target/debug`` then ``target/release``.
  4. When running inside a git worktree, the main checkout's ``target/debug`` or
     ``target/release`` — ONLY when ``rust/ua-cedar-authorizer/`` sources match byte-for-byte
     and ``validate-access`` succeeds with ``ACCESS_PROTOCOL_VERSION``.
- Setting ``UA_REQUIRE_CEDAR=1`` turns missing-binary skips into explicit test failures so
  security and access-control runs never silently drop real Cedar coverage.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Mapping

import pytest

from access_control.cedar import (
    ACCESS_PROTOCOL_VERSION,
    AUTHORIZER_BINARY,
    DEFAULT_POLICY_PATH,
    DEFAULT_SCHEMA_PATH,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CEDAR_BINARY_ENV_VARS = ("UA_CEDAR_AUTHORIZER_BIN", "UA_CEDAR_AUTHORIZER_BINARY")
REQUIRE_CEDAR_ENV_VAR = "UA_REQUIRE_CEDAR"
CEDAR_SKIP_REASON = (
    "ua-cedar-authorizer binary not found; build it with `cargo build -p ua-cedar-authorizer`, "
    "set UA_CEDAR_AUTHORIZER_BIN, or set UA_REQUIRE_CEDAR=1 to fail instead of skipping"
)

_TRUTHY_VALUES = frozenset({"1", "true", "yes", "on"})
_BINARY_CACHE: dict[tuple[str, str, str, str], Path | None] = {}


def clear_cedar_binary_cache() -> None:
    """Clear the cached binary resolution result (used by unit tests)."""

    _BINARY_CACHE.clear()


def cedar_required_mode(env: Mapping[str, str] | None = None) -> bool:
    """Return True when ``UA_REQUIRE_CEDAR`` demands failing instead of skipping."""

    source = os.environ if env is None else env
    raw = str(source.get(REQUIRE_CEDAR_ENV_VAR) or "").strip().lower()
    return raw in _TRUTHY_VALUES


def _is_executable_file(path: Path) -> bool:
    return path.is_file() and os.access(path, os.X_OK)


def _git_worktree_main_root(repo_root: Path) -> Path | None:
    """Return the main checkout root when ``repo_root`` is a git worktree, else ``None``."""

    dot_git = repo_root / ".git"
    if not dot_git.is_file():
        return None
    try:
        first_line = dot_git.read_text(encoding="utf-8").splitlines()[0].strip()
    except (OSError, IndexError):
        return None
    if not first_line.startswith("gitdir:"):
        return None
    raw_gitdir = first_line[len("gitdir:") :].strip()
    if not raw_gitdir:
        return None
    gitdir = Path(raw_gitdir)
    if not gitdir.is_absolute():
        gitdir = (repo_root / gitdir).resolve()
    else:
        gitdir = gitdir.resolve()
    commondir_file = gitdir / "commondir"
    if commondir_file.is_file():
        try:
            raw_common = commondir_file.read_text(encoding="utf-8").strip()
        except OSError:
            return None
        if not raw_common:
            return None
        common = Path(raw_common)
        common_git = common.resolve() if common.is_absolute() else (gitdir / common).resolve()
    else:
        common_git = gitdir
    main_root = common_git.parent
    if main_root.resolve() == repo_root.resolve():
        return None
    return main_root


def _crate_source_snapshot(crate_dir: Path) -> dict[str, bytes] | None:
    """Read all files under ``rust/ua-cedar-authorizer`` for exact source-equality checks."""

    if not crate_dir.is_dir():
        return None
    snapshot: dict[str, bytes] = {}
    for entry in sorted(crate_dir.rglob("*")):
        if not entry.is_file():
            continue
        rel = entry.relative_to(crate_dir)
        if "target" in rel.parts:
            continue
        try:
            snapshot[rel.as_posix()] = entry.read_bytes()
        except OSError:
            return None
    return snapshot if snapshot else None


def _worktree_crate_matches_main(repo_root: Path, main_root: Path) -> bool:
    """Return True only when ``rust/ua-cedar-authorizer`` matches the main checkout byte-for-byte."""

    rel_crate = Path("rust") / AUTHORIZER_BINARY
    local_snapshot = _crate_source_snapshot(repo_root / rel_crate)
    main_snapshot = _crate_source_snapshot(main_root / rel_crate)
    return local_snapshot is not None and local_snapshot == main_snapshot


def _binary_passes_protocol_probe(
    candidate: Path,
    *,
    policy_path: Path = DEFAULT_POLICY_PATH,
    schema_path: Path = DEFAULT_SCHEMA_PATH,
) -> bool:
    """Verify a reused candidate binary validates the checkout's policy/schema at the current protocol."""

    try:
        proc = subprocess.run(
            [
                str(candidate),
                "validate-access",
                "--policy",
                str(policy_path),
                "--schema",
                str(schema_path),
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    if proc.returncode != 0:
        return False
    try:
        payload = json.loads(proc.stdout.strip())
    except json.JSONDecodeError:
        return False
    return (
        isinstance(payload, dict)
        and payload.get("message_type") == "access_ready"
        and payload.get("protocol_version") == ACCESS_PROTOCOL_VERSION
    )


def _resolve_uncached(repo_root: Path, env: Mapping[str, str]) -> Path | None:
    for var_name in CEDAR_BINARY_ENV_VARS:
        raw_override = str(env.get(var_name) or "").strip()
        if raw_override:
            candidate = Path(raw_override).expanduser()
            return candidate.resolve() if _is_executable_file(candidate) else None

    raw_cargo_target = str(env.get("CARGO_TARGET_DIR") or "").strip()
    if raw_cargo_target:
        target_dir = Path(raw_cargo_target).expanduser()
        if not target_dir.is_absolute():
            target_dir = repo_root / target_dir
        for profile in ("debug", "release"):
            candidate = target_dir / profile / AUTHORIZER_BINARY
            if _is_executable_file(candidate):
                return candidate.resolve()

    for profile in ("debug", "release"):
        candidate = repo_root / "target" / profile / AUTHORIZER_BINARY
        if _is_executable_file(candidate):
            return candidate.resolve()

    main_root = _git_worktree_main_root(repo_root)
    if main_root is not None and _worktree_crate_matches_main(repo_root, main_root):
        policy_path = repo_root / "ua_definitions" / "access" / "cedar" / "policies.cedar"
        schema_path = repo_root / "ua_definitions" / "access" / "cedar" / "schema.cedarschema"
        if not policy_path.is_file():
            policy_path = DEFAULT_POLICY_PATH
        if not schema_path.is_file():
            schema_path = DEFAULT_SCHEMA_PATH
        for profile in ("debug", "release"):
            candidate = main_root / "target" / profile / AUTHORIZER_BINARY
            if _is_executable_file(candidate) and _binary_passes_protocol_probe(
                candidate, policy_path=policy_path, schema_path=schema_path
            ):
                return candidate.resolve()

    return None


def find_cedar_binary(
    *,
    repo_root: Path | None = None,
    env: Mapping[str, str] | None = None,
) -> Path | None:
    """Resolve an executable ``ua-cedar-authorizer`` binary for tests, or ``None`` if unavailable."""

    root = (repo_root or REPO_ROOT).resolve()
    source_env = os.environ if env is None else env
    cache_key = (
        str(root),
        str(source_env.get("UA_CEDAR_AUTHORIZER_BIN") or ""),
        str(source_env.get("UA_CEDAR_AUTHORIZER_BINARY") or ""),
        str(source_env.get("CARGO_TARGET_DIR") or ""),
    )
    if cache_key in _BINARY_CACHE:
        cached = _BINARY_CACHE[cache_key]
        if cached is None or _is_executable_file(cached):
            return cached
    resolved = _resolve_uncached(root, source_env)
    _BINARY_CACHE[cache_key] = resolved
    return resolved


def cedar_binary_path(
    *,
    repo_root: Path | None = None,
    env: Mapping[str, str] | None = None,
) -> Path:
    """Return the resolved binary path or the default checkout path when missing."""

    root = (repo_root or REPO_ROOT).resolve()
    found = find_cedar_binary(repo_root=root, env=env)
    if found is not None:
        return found
    return root / "target" / "debug" / AUTHORIZER_BINARY


def require_cedar_binary(
    *,
    reason: str | None = None,
    repo_root: Path | None = None,
    env: Mapping[str, str] | None = None,
) -> Path:
    """Return the Cedar binary or fail (when ``UA_REQUIRE_CEDAR=1``) / skip cleanly."""

    found = find_cedar_binary(repo_root=repo_root, env=env)
    if found is not None:
        return found
    message = reason or CEDAR_SKIP_REASON
    if cedar_required_mode(env):
        pytest.fail(
            f"{REQUIRE_CEDAR_ENV_VAR}=1 is set, refusing to skip Cedar test: {message}",
            pytrace=False,
        )
    pytest.skip(message)


CEDAR_BINARY = cedar_binary_path()
needs_cedar = pytest.mark.needs_cedar

__all__ = [
    "CEDAR_BINARY",
    "CEDAR_BINARY_ENV_VARS",
    "CEDAR_SKIP_REASON",
    "REPO_ROOT",
    "REQUIRE_CEDAR_ENV_VAR",
    "cedar_binary_path",
    "cedar_required_mode",
    "clear_cedar_binary_cache",
    "find_cedar_binary",
    "needs_cedar",
    "require_cedar_binary",
]
