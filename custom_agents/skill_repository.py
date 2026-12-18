"""Safe acquisition and static inspection of skills from public GitHub repositories.

This module deliberately has no Strands or authorization dependencies.  It is
the untrusted-input OS-process boundary shared by the agent installation
workflow and its live tests: repository coordinates are normalized, Git runs
without ambient credentials, and a complete SkillSpector report is required
before an artifact can be considered safe. Pure manifest, quarantine, and
validation helpers live in ``access_catalog.skill_manifest``.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
from typing import Any, Mapping, Sequence

from access_catalog.skill_manifest import (
    DEFAULT_SAFE_MAX_SCORE,
    GIT_CLONE_TIMEOUT_SECONDS,
    MAX_REPOSITORY_BYTES,
    MAX_SCANNER_OUTPUT_BYTES,
    SCANNER_TIMEOUT_SECONDS,
    SkillRepositoryError,
    SkillScanRejected,
    SkillScanResult,
    canonical_skill_json,
)
from ua_kernel.skill_urls import validate_github_repository_url


_COMMIT_PATTERN = re.compile(r"[0-9a-f]{40}\Z")
_STATIC_MODE_DISABLED_ANALYZERS = frozenset(
    {
        "meta_analyzer",
        "semantic_developer_intent",
        "semantic_quality_policy",
        "semantic_security_discovery",
    }
)


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _safe_process_environment(*, home: Path) -> dict[str, str]:
    env = {
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_LFS_SKIP_SMUDGE": "1",
        "HOME": str(home),
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "NO_COLOR": "1",
        "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
        "PYTHONNOUSERSITE": "1",
    }
    return env


def _last_output_line(*values: str) -> str:
    lines = [line.strip() for value in values for line in value.splitlines() if line.strip()]
    return lines[-1] if lines else "command failed without diagnostic output"


def _run_command(
    argv: Sequence[str],
    *,
    cwd: Path,
    env: Mapping[str, str],
    timeout_seconds: int,
) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            list(argv),
            cwd=str(cwd),
            env=dict(env),
            check=False,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout_seconds,
        )
    except FileNotFoundError as exc:
        raise SkillRepositoryError(f"Required executable is unavailable: {argv[0]}") from exc
    except subprocess.TimeoutExpired as exc:
        raise SkillRepositoryError(
            f"Command timed out after {timeout_seconds} seconds: {argv[0]}"
        ) from exc


def _directory_size(root: Path) -> int:
    total = 0
    for current_root, directories, files in os.walk(root, followlinks=False):
        current = Path(current_root)
        for name in directories:
            path = current / name
            if path.is_symlink():
                total += path.lstat().st_size
        for name in files:
            path = current / name
            total += path.lstat().st_size
    return total


def clone_public_github_repository(
    repository_url: str,
    destination: Path,
    *,
    timeout_seconds: int = GIT_CLONE_TIMEOUT_SECONDS,
    max_repository_bytes: int = MAX_REPOSITORY_BYTES,
) -> str:
    """Clone the default branch without credentials and return its exact commit."""

    canonical_url = validate_github_repository_url(repository_url)
    if destination.exists():
        raise SkillRepositoryError(f"Quarantine destination already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    home = destination.parent / "git-home"
    home.mkdir(mode=0o700, exist_ok=True)
    env = _safe_process_environment(home=home)
    completed = _run_command(
        (
            "git",
            "-c",
            "credential.helper=",
            "-c",
            "protocol.file.allow=never",
            "clone",
            "--depth",
            "1",
            "--single-branch",
            "--no-tags",
            "--filter=blob:none",
            "--",
            canonical_url,
            str(destination),
        ),
        cwd=destination.parent,
        env=env,
        timeout_seconds=timeout_seconds,
    )
    if completed.returncode != 0:
        raise SkillRepositoryError(
            f"Could not clone {canonical_url}: "
            f"{_last_output_line(completed.stderr, completed.stdout)}"
        )
    if _directory_size(destination) > max_repository_bytes:
        raise SkillRepositoryError(
            f"Repository exceeds the {max_repository_bytes}-byte quarantine limit."
        )
    if (destination / ".gitmodules").exists():
        raise SkillRepositoryError("Repositories containing Git submodules are not accepted.")
    resolved = _run_command(
        ("git", "rev-parse", "HEAD"),
        cwd=destination,
        env=env,
        timeout_seconds=min(timeout_seconds, 30),
    )
    commit_sha = resolved.stdout.strip().lower()
    if resolved.returncode != 0 or not _COMMIT_PATTERN.fullmatch(commit_sha):
        raise SkillRepositoryError("Could not resolve an immutable 40-character Git commit.")
    return commit_sha


def _scanner_version(executable: str, *, cwd: Path, env: Mapping[str, str]) -> str:
    completed = _run_command(
        (executable, "--version"),
        cwd=cwd,
        env=env,
        timeout_seconds=30,
    )
    if completed.returncode != 0:
        raise SkillScanRejected(
            f"SkillSpector version check failed: {_last_output_line(completed.stderr, completed.stdout)}"
        )
    match = re.search(r"(?:SkillSpector\s+)?v?([0-9]+(?:\.[0-9]+){1,3})", completed.stdout)
    if not match:
        raise SkillScanRejected("SkillSpector returned an unrecognized version string.")
    return match.group(1)


def _validate_scan_completeness(report: Mapping[str, Any]) -> None:
    if report.get("execution_successful") is not True:
        raise SkillScanRejected("SkillSpector did not complete successfully.")
    completeness = report.get("analysis_completeness")
    if not isinstance(completeness, Mapping):
        raise SkillScanRejected("SkillSpector report lacks analysis_completeness.")
    if completeness.get("execution_successful") is not True:
        raise SkillScanRejected("SkillSpector completeness ledger reports execution failure.")
    if float(completeness.get("coverage_percent", 0)) != 100.0:
        raise SkillScanRejected("SkillSpector did not inspect 100% of discovered components.")
    for field in (
        "partially_inspected_files",
        "entirely_uninspected_files",
    ):
        if int(completeness.get(field, 0) or 0) != 0:
            raise SkillScanRejected(f"SkillSpector reported {field.replace('_', ' ')}.")
    if completeness.get("ledger_exceptions") or completeness.get("scope_exclusions"):
        raise SkillScanRejected("SkillSpector reported ledger exceptions or scope exclusions.")
    statuses = completeness.get("analyzer_statuses")
    if not isinstance(statuses, list) or not statuses:
        raise SkillScanRejected("SkillSpector report lacks analyzer status evidence.")
    for raw in statuses:
        if not isinstance(raw, Mapping):
            raise SkillScanRejected("SkillSpector analyzer status is malformed.")
        status_value = str(raw.get("status") or "")
        analyzer_id = str(raw.get("analyzer_id") or "")
        failed = int(raw.get("failed", 0) or 0)
        unaccounted = int(raw.get("unaccounted", 0) or 0)
        if failed or unaccounted:
            raise SkillScanRejected(f"SkillSpector analyzer {analyzer_id!r} was incomplete.")
        if status_value == "disabled" and not (
            analyzer_id in _STATIC_MODE_DISABLED_ANALYZERS
            and raw.get("reason_code") == "disabled_by_configuration"
        ):
            raise SkillScanRejected(
                f"Unexpected disabled SkillSpector analyzer: {analyzer_id or 'unknown'}"
            )
        if status_value not in {"completed", "not_applicable", "disabled"}:
            raise SkillScanRejected(
                f"SkillSpector analyzer {analyzer_id!r} has unsafe status {status_value!r}."
            )


def scan_skill_with_skillspector(
    skill_root: Path,
    *,
    scanner_executable: str,
    safe_max_score: int = DEFAULT_SAFE_MAX_SCORE,
    timeout_seconds: int = SCANNER_TIMEOUT_SECONDS,
    max_output_bytes: int = MAX_SCANNER_OUTPUT_BYTES,
) -> SkillScanResult:
    """Run static-only SkillSpector and require its strict SAFE band."""

    executable = str(scanner_executable or "").strip()
    if not executable:
        raise SkillScanRejected("SkillSpector executable is not configured.")
    scanner_home = skill_root.parent / "scanner-home"
    scanner_tmp = skill_root.parent / "scanner-tmp"
    scanner_home.mkdir(mode=0o700, exist_ok=True)
    scanner_tmp.mkdir(mode=0o700, exist_ok=True)
    env = _safe_process_environment(home=scanner_home)
    env["TMPDIR"] = str(scanner_tmp)
    version = _scanner_version(executable, cwd=skill_root.parent, env=env)
    completed = _run_command(
        (executable, "scan", str(skill_root), "--no-llm", "--format", "json"),
        cwd=skill_root.parent,
        env=env,
        timeout_seconds=timeout_seconds,
    )
    output_size = len(completed.stdout.encode("utf-8")) + len(completed.stderr.encode("utf-8"))
    if output_size > max_output_bytes:
        raise SkillScanRejected("SkillSpector output exceeded the configured size limit.")
    if completed.returncode != 0:
        raise SkillScanRejected(
            "SkillSpector scan failed: "
            + _last_output_line(completed.stderr, completed.stdout)
        )
    try:
        report = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise SkillScanRejected("SkillSpector did not return a valid JSON report.") from exc
    if not isinstance(report, Mapping):
        raise SkillScanRejected("SkillSpector JSON report must be an object.")
    _validate_scan_completeness(report)
    assessment = report.get("risk_assessment")
    if not isinstance(assessment, Mapping):
        raise SkillScanRejected("SkillSpector report lacks risk_assessment.")
    raw_score = assessment.get("score")
    if raw_score is None or isinstance(raw_score, bool):
        raise SkillScanRejected("SkillSpector risk score is invalid.")
    try:
        score = int(raw_score)
    except (TypeError, ValueError) as exc:
        raise SkillScanRejected("SkillSpector risk score is invalid.") from exc
    severity = str(assessment.get("severity") or "").upper()
    recommendation = str(assessment.get("recommendation") or "").upper()
    if score < 0 or score > safe_max_score or severity != "LOW" or recommendation != "SAFE":
        raise SkillScanRejected(
            f"SkillSpector rejected the skill: score={score}, severity={severity}, "
            f"recommendation={recommendation}; required score <= {safe_max_score}, LOW, SAFE."
        )
    issues = report.get("issues")
    if not isinstance(issues, list):
        raise SkillScanRejected("SkillSpector issues field is malformed.")
    canonical_report = canonical_skill_json(report).encode("utf-8")
    return SkillScanResult(
        scanner_name="SkillSpector",
        scanner_version=version,
        mode="static_no_llm",
        score=score,
        severity=severity,
        recommendation=recommendation,
        issue_count=len(issues),
        report_sha256=_sha256_bytes(canonical_report),
        report=report,
    )


__all__ = [
    "clone_public_github_repository",
    "scan_skill_with_skillspector",
]
