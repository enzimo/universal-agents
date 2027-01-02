#!/usr/bin/env python3
"""Check and apply template updates for repositories created from this template.

Needs only Python 3.9+ and Git, so it works in projects in any language.

Commands:
  check      Check whether a newer template version is available (cached 48h).
  diff       Show which managed, hybrid, and starter files changed upstream.
  apply      Pull approved template updates using 3-way merge where possible.
  skip       Skip prompts for a specific template version until a newer one lands.
  adopt      Add .template-version.json to an existing pre-versioning project.
  validate   Verify .template-version.json and TEMPLATE_CHANGELOG.md consistency.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import re
import stat
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger("template_version")

MANIFEST_FILE = ".template-version.json"
CHANGELOG_FILE = "TEMPLATE_CHANGELOG.md"
CACHE_FILENAME = "template-version-cache.json"
SCHEMA_VERSION = 1

DEFAULT_TEMPLATE_REPO = "https://github.com/enzimo/agentic_project_template"
DEFAULT_TEMPLATE_BRANCH = "main"
DEFAULT_CHECK_INTERVAL_HOURS = 48
GIT_NETWORK_TIMEOUT_SECONDS = 15

TIER_MANAGED = "managed"
TIER_HYBRID = "hybrid"
TIER_STARTER = "starter"
ALL_TIERS = (TIER_MANAGED, TIER_HYBRID, TIER_STARTER)

STATUS_UP_TO_DATE = "UP_TO_DATE"
STATUS_UPDATE_AVAILABLE = "UPDATE_AVAILABLE"
STATUS_SKIPPED = "SKIPPED"
STATUS_SELF_REPO = "SELF_REPO"
STATUS_OFFLINE = "OFFLINE"
STATUS_UNCONFIGURED = "UNCONFIGURED"

SEMVER_RE = re.compile(
    r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)"
    r"(?:-(?P<prerelease>[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?"
    r"(?:\+(?P<build>[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?$"
)
CHANGELOG_HEADING_RE = re.compile(
    r"^##\s+\[?(?P<version>v?(?:0|[1-9]\d*)\.(?:0|[1-9]\d*)\.(?:0|[1-9]\d*)"
    r"(?:-[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?)\]?(?:\s*-\s*.*)?$"
)
SCP_URL_RE = re.compile(r"^(?:[^@]+@)?(?P<host>[^:/]+):(?P<path>.+)$")
SCHEME_URL_RE = re.compile(r"^(?P<scheme>[a-zA-Z][a-zA-Z0-9+.-]*)://(?:[^@/]+@)?(?P<rest>.+)$")

DEFAULT_FILES_MANIFEST: dict[str, list[str]] = {
    TIER_MANAGED: [
        ".github/workflows/personal-details.yml",
        ".githooks/commit-msg",
        ".githooks/pre-commit",
        ".githooks/pre-push",
        "TEMPLATE_CHANGELOG.md",
        "docs/legal-compliance.md",
        "docs/personal-details-cleanup.md",
        "docs/template-versioning.md",
        "scripts/check_personal_details.py",
        "scripts/template_version.py",
        "tests/test_check_personal_details.py",
        "tests/test_template_version.py",
    ],
    TIER_HYBRID: [
        ".gitignore",
        ".personal-details-allowlist",
        "AGENTS.md",
        "CONTRIBUTING.md",
        "ui/DESIGN.md",
    ],
    TIER_STARTER: [
        "GOTCHAS.md",
        "LICENSE",
        "QUICKSTART.md",
        "README.md",
        "TODO.md",
    ],
}


class TemplateVersionError(Exception):
    """Raised when configuration or repository state is invalid."""


class UpstreamUnavailableError(TemplateVersionError):
    """Raised when the upstream template repository cannot be reached."""


@dataclass(frozen=True)
class SemVer:
    major: int
    minor: int
    patch: int
    prerelease: tuple[str, ...] = ()

    @classmethod
    def parse(cls, raw: str) -> "SemVer":
        match = SEMVER_RE.match(raw.strip())
        if not match:
            raise ValueError(f"Invalid semantic version: {raw!r}")
        prerelease = tuple(match.group("prerelease").split(".")) if match.group("prerelease") else ()
        return cls(
            major=int(match.group("major")),
            minor=int(match.group("minor")),
            patch=int(match.group("patch")),
            prerelease=prerelease,
        )

    def _key(self) -> tuple[Any, ...]:
        # Per SemVer 2.0.0: a release version has higher precedence than a pre-release.
        if not self.prerelease:
            return (self.major, self.minor, self.patch, 1, ())
        parts = tuple((0, int(part)) if part.isdigit() else (1, part) for part in self.prerelease)
        return (self.major, self.minor, self.patch, 0, parts)

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, SemVer):
            return NotImplemented
        return self._key() < other._key()

    def __le__(self, other: object) -> bool:
        if not isinstance(other, SemVer):
            return NotImplemented
        return self._key() <= other._key()

    def __gt__(self, other: object) -> bool:
        if not isinstance(other, SemVer):
            return NotImplemented
        return self._key() > other._key()

    def __ge__(self, other: object) -> bool:
        if not isinstance(other, SemVer):
            return NotImplemented
        return self._key() >= other._key()

    def __str__(self) -> str:
        base = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            return f"{base}-{'.'.join(self.prerelease)}"
        return base


@dataclass
class Manifest:
    schema_version: int
    template_version: str
    template_repo: str
    template_branch: str
    check_interval_hours: float
    files: dict[str, list[str]]
    template_commit: str | None = None
    skipped_version: str | None = None
    excluded_files: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Manifest":
        if not isinstance(data, dict):
            raise TemplateVersionError("Manifest root must be a JSON object.")
        schema_version = data.get("schema_version", SCHEMA_VERSION)
        if isinstance(schema_version, bool) or not isinstance(schema_version, int) or schema_version < 1:
            raise TemplateVersionError("Manifest field 'schema_version' must be a positive integer.")

        template_version = data.get("template_version")
        if not isinstance(template_version, str):
            raise TemplateVersionError("Manifest field 'template_version' must be a string.")
        SemVer.parse(template_version)

        template_repo = data.get("template_repo")
        if not isinstance(template_repo, str) or not template_repo.strip():
            raise TemplateVersionError("Manifest field 'template_repo' must be a non-empty string.")

        template_branch = data.get("template_branch", DEFAULT_TEMPLATE_BRANCH)
        if not isinstance(template_branch, str) or not template_branch.strip():
            raise TemplateVersionError("Manifest field 'template_branch' must be a non-empty string.")

        check_interval_hours = data.get("check_interval_hours", DEFAULT_CHECK_INTERVAL_HOURS)
        if (
            isinstance(check_interval_hours, bool)
            or not isinstance(check_interval_hours, (int, float))
            or not math.isfinite(check_interval_hours)
            or check_interval_hours < 0
        ):
            raise TemplateVersionError("Manifest field 'check_interval_hours' must be a non-negative number.")

        raw_files = data.get("files")
        if not isinstance(raw_files, dict):
            raise TemplateVersionError("Manifest field 'files' must be an object.")
        files: dict[str, list[str]] = {}
        for tier in ALL_TIERS:
            entries = raw_files.get(tier, [])
            if not isinstance(entries, list) or not all(isinstance(p, str) for p in entries):
                raise TemplateVersionError(f"Manifest field 'files.{tier}' must be a list of file paths.")
            files[tier] = list(entries)

        template_commit = data.get("template_commit")
        if template_commit is not None and (not isinstance(template_commit, str) or not template_commit.strip()):
            raise TemplateVersionError("Manifest field 'template_commit' must be a non-empty string or null.")

        skipped_version = data.get("skipped_version")
        if skipped_version is not None:
            if not isinstance(skipped_version, str):
                raise TemplateVersionError("Manifest field 'skipped_version' must be a string or null.")
            SemVer.parse(skipped_version)

        excluded_files = data.get("excluded_files", [])
        if not isinstance(excluded_files, list) or not all(isinstance(p, str) for p in excluded_files):
            raise TemplateVersionError("Manifest field 'excluded_files' must be a list of file paths.")

        return cls(
            schema_version=schema_version,
            template_version=str(SemVer.parse(template_version)),
            template_repo=template_repo.strip(),
            template_branch=template_branch.strip(),
            check_interval_hours=check_interval_hours,
            files=files,
            template_commit=template_commit.strip() if isinstance(template_commit, str) else None,
            skipped_version=str(SemVer.parse(skipped_version)) if isinstance(skipped_version, str) else None,
            excluded_files=sorted(set(excluded_files)),
        )

    @classmethod
    def load(cls, path: Path) -> "Manifest":
        if not path.exists():
            raise FileNotFoundError(f"Manifest not found: {path}")
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise TemplateVersionError(f"Invalid JSON in {path}: {exc}") from exc
        return cls.from_dict(data)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "schema_version": self.schema_version,
            "template_version": self.template_version,
            "template_repo": self.template_repo,
            "template_branch": self.template_branch,
            "check_interval_hours": self.check_interval_hours,
        }
        if self.template_commit:
            payload["template_commit"] = self.template_commit
        if self.skipped_version:
            payload["skipped_version"] = self.skipped_version
        if self.excluded_files:
            payload["excluded_files"] = sorted(set(self.excluded_files))
        payload["files"] = {tier: list(self.files.get(tier, [])) for tier in ALL_TIERS}
        return payload

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")

    def all_files_by_tier(self) -> dict[str, str]:
        mapping: dict[str, str] = {}
        for tier in ALL_TIERS:
            for rel_path in self.files.get(tier, []):
                mapping[rel_path] = tier
        return mapping


def git_env() -> dict[str, str]:
    env = dict(os.environ)
    env["GIT_TERMINAL_PROMPT"] = "0"
    env.setdefault("GIT_ASKPASS", "true")
    return env


def run_git(
    cwd: Path,
    *args: str,
    timeout: int | None = None,
    check: bool = True,
) -> subprocess.CompletedProcess[bytes]:
    try:
        proc = subprocess.run(
            ["git", *args],
            cwd=str(cwd),
            env=git_env(),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise UpstreamUnavailableError(f"Git command timed out after {timeout}s: git {' '.join(args)}") from exc
    except OSError as exc:
        raise TemplateVersionError(f"Failed to execute git: {exc}") from exc

    if check and proc.returncode != 0:
        stderr = proc.stderr.decode("utf-8", errors="replace").strip()
        raise subprocess.CalledProcessError(proc.returncode, ["git", *args], output=proc.stdout, stderr=proc.stderr)
    return proc


def resolve_repo_root(explicit_root: Path | None = None) -> Path:
    start = explicit_root.resolve() if explicit_root is not None else Path.cwd()
    try:
        proc = run_git(start, "rev-parse", "--show-toplevel")
    except subprocess.CalledProcessError as exc:
        raise TemplateVersionError(f"Not inside a Git repository: {start}") from exc
    return Path(proc.stdout.decode("utf-8").strip()).resolve()


def resolve_cache_path(repo_root: Path) -> Path:
    proc = run_git(repo_root, "rev-parse", "--git-dir")
    git_dir_raw = proc.stdout.decode("utf-8").strip()
    git_dir = Path(git_dir_raw)
    if not git_dir.is_absolute():
        git_dir = (repo_root / git_dir).resolve()
    return git_dir / CACHE_FILENAME


def normalize_repo_url(url: str) -> str:
    cleaned = url.strip()
    if not cleaned:
        return ""
    if cleaned.startswith("file://"):
        local_path = cleaned[len("file://") :]
        return _normalize_local_path(local_path)
    scheme_match = SCHEME_URL_RE.match(cleaned)
    if scheme_match:
        rest = scheme_match.group("rest").rstrip("/")
        if rest.endswith(".git"):
            rest = rest[:-4]
        return rest.lower()
    scp_match = SCP_URL_RE.match(cleaned)
    if scp_match and not cleaned.startswith("/") and not (len(cleaned) > 1 and cleaned[1] == ":"):
        host = scp_match.group("host").lower()
        path = scp_match.group("path").lstrip("/").rstrip("/")
        if path.endswith(".git"):
            path = path[:-4]
        return f"{host}/{path}".lower()
    return _normalize_local_path(cleaned)


def _normalize_local_path(raw_path: str) -> str:
    path = Path(raw_path).expanduser()
    try:
        resolved = path.resolve()
    except OSError:
        resolved = path
    text = resolved.as_posix().rstrip("/")
    if text.endswith(".git"):
        text = text[:-4]
    return text


def get_origin_url(repo_root: Path) -> str | None:
    proc = run_git(repo_root, "remote", "get-url", "origin", check=False)
    if proc.returncode != 0:
        return None
    return proc.stdout.decode("utf-8", errors="replace").strip() or None


def is_self_repo(repo_root: Path, template_repo: str) -> bool:
    origin = get_origin_url(repo_root)
    if not origin:
        return False
    return normalize_repo_url(origin) == normalize_repo_url(template_repo)


def extract_changelog_sections(changelog_text: str) -> list[tuple[SemVer, str, str]]:
    """Return list of (SemVer, version_str, section_markdown) from changelog."""
    sections: list[tuple[SemVer, str, list[str]]] = []
    current_ver: SemVer | None = None
    current_str = ""
    current_lines: list[str] = []

    for line in changelog_text.splitlines():
        match = CHANGELOG_HEADING_RE.match(line.strip())
        if match:
            if current_ver is not None:
                sections.append((current_ver, current_str, current_lines))
            raw_ver = match.group("version")
            current_ver = SemVer.parse(raw_ver)
            current_str = str(current_ver)
            current_lines = [line]
        elif current_ver is not None:
            current_lines.append(line)

    if current_ver is not None:
        sections.append((current_ver, current_str, current_lines))

    return [(ver, ver_str, "\n".join(lines).strip()) for ver, ver_str, lines in sections]


def extract_changelog_between(changelog_text: str, current_version: str, latest_version: str) -> str:
    cur = SemVer.parse(current_version)
    lat = SemVer.parse(latest_version)
    matching = [
        body
        for ver, _ver_str, body in extract_changelog_sections(changelog_text)
        if cur < ver <= lat
    ]
    return "\n\n".join(matching).strip()


def changelog_has_version(changelog_text: str, version: str) -> bool:
    target = SemVer.parse(version)
    return any(ver == target for ver, _ver_str, _body in extract_changelog_sections(changelog_text))


def ls_remote_refs(template_repo: str, branch: str, timeout: int = GIT_NETWORK_TIMEOUT_SECONDS) -> tuple[str, dict[str, str]]:
    """Query remote branch HEAD and v* tags without downloading repository objects."""
    try:
        proc = run_git(
            Path.cwd(),
            "ls-remote",
            "--refs",
            template_repo,
            f"refs/heads/{branch}",
            "refs/tags/v*",
            timeout=timeout,
        )
    except subprocess.CalledProcessError as exc:
        stderr = exc.stderr.decode("utf-8", errors="replace").strip() if exc.stderr else str(exc)
        raise UpstreamUnavailableError(f"Could not query template repository {template_repo}: {stderr}") from exc

    branch_sha = ""
    tags: dict[str, str] = {}
    branch_ref = f"refs/heads/{branch}"
    for line in proc.stdout.decode("utf-8", errors="replace").splitlines():
        parts = line.split("\t")
        if len(parts) != 2:
            continue
        sha, ref = parts[0].strip(), parts[1].strip()
        if ref == branch_ref:
            branch_sha = sha
        elif ref.startswith("refs/tags/"):
            tag_name = ref[len("refs/tags/") :]
            if SEMVER_RE.match(tag_name):
                tags[str(SemVer.parse(tag_name))] = sha

    if not branch_sha:
        raise UpstreamUnavailableError(f"Branch '{branch}' not found in template repository {template_repo}.")
    return branch_sha, tags


def _git_show_file(git_dir: Path, rev: str, rel_path: str) -> bytes | None:
    proc = run_git(git_dir, "show", f"{rev}:{rel_path}", check=False)
    if proc.returncode != 0:
        return None
    return proc.stdout


def _git_file_mode(git_dir: Path, rev: str, rel_path: str) -> str | None:
    proc = run_git(git_dir, "ls-tree", rev, "--", rel_path, check=False)
    if proc.returncode != 0:
        return None
    line = proc.stdout.decode("utf-8", errors="replace").strip()
    if not line:
        return None
    return line.split()[0]


class UpstreamWorkspace:
    """Temporary Git repository holding fetched target (and optional base) commits."""

    def __init__(
        self,
        template_repo: str,
        target_ref: str,
        base_version: str | None = None,
        base_commit: str | None = None,
        timeout: int = GIT_NETWORK_TIMEOUT_SECONDS,
    ) -> None:
        self.template_repo = template_repo
        self.target_ref = target_ref
        self.base_version = base_version
        self.base_commit = base_commit
        self.timeout = timeout
        self._tmpdir: tempfile.TemporaryDirectory[str] | None = None
        self.git_dir: Path | None = None
        self.target_sha: str = ""
        self.base_sha: str | None = None

    def __enter__(self) -> "UpstreamWorkspace":
        self._tmpdir = tempfile.TemporaryDirectory(prefix="template-version-")
        self.git_dir = Path(self._tmpdir.name)
        run_git(self.git_dir, "init", "--quiet")
        run_git(self.git_dir, "remote", "add", "upstream", self.template_repo)
        try:
            run_git(
                self.git_dir,
                "fetch",
                "--quiet",
                "--depth=1",
                "upstream",
                self.target_ref,
                timeout=self.timeout,
            )
        except subprocess.CalledProcessError as exc:
            stderr = exc.stderr.decode("utf-8", errors="replace").strip() if exc.stderr else str(exc)
            raise UpstreamUnavailableError(
                f"Failed to fetch target '{self.target_ref}' from {self.template_repo}: {stderr}"
            ) from exc

        self.target_sha = run_git(self.git_dir, "rev-parse", "FETCH_HEAD").stdout.decode("utf-8").strip()
        self.base_sha = self._try_fetch_base()
        return self

    def _try_fetch_base(self) -> str | None:
        assert self.git_dir is not None
        candidates: list[str] = []
        if self.base_version and self.base_version != "0.0.0":
            candidates.append(f"refs/tags/v{self.base_version}")
        if self.base_commit:
            candidates.append(self.base_commit)

        for candidate in candidates:
            proc = run_git(
                self.git_dir,
                "fetch",
                "--quiet",
                "--depth=1",
                "upstream",
                candidate,
                timeout=self.timeout,
                check=False,
            )
            if proc.returncode == 0:
                return run_git(self.git_dir, "rev-parse", "FETCH_HEAD").stdout.decode("utf-8").strip()

        # Fallback: if base_commit was specified and direct commit fetch was rejected by the server,
        # attempt a small unshallow fetch of the target branch history.
        if self.base_commit:
            proc = run_git(
                self.git_dir,
                "fetch",
                "--quiet",
                "--depth=50",
                "upstream",
                self.target_ref,
                timeout=self.timeout,
                check=False,
            )
            if proc.returncode == 0:
                check_obj = run_git(self.git_dir, "cat-file", "-e", f"{self.base_commit}^{{commit}}", check=False)
                if check_obj.returncode == 0:
                    return self.base_commit
        return None

    def read_target(self, rel_path: str) -> bytes | None:
        assert self.git_dir is not None
        return _git_show_file(self.git_dir, self.target_sha, rel_path)

    def read_base(self, rel_path: str) -> bytes | None:
        if not self.base_sha:
            return None
        assert self.git_dir is not None
        return _git_show_file(self.git_dir, self.base_sha, rel_path)

    def target_mode(self, rel_path: str) -> str | None:
        assert self.git_dir is not None
        return _git_file_mode(self.git_dir, self.target_sha, rel_path)

    def read_target_manifest(self) -> Manifest:
        raw = self.read_target(MANIFEST_FILE)
        if raw is None:
            raise UpstreamUnavailableError(
                f"Upstream template at {self.template_repo} ({self.target_ref}) has no {MANIFEST_FILE}."
            )
        try:
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise UpstreamUnavailableError(f"Invalid upstream {MANIFEST_FILE}: {exc}") from exc
        return Manifest.from_dict(data)

    def read_target_changelog(self) -> str:
        raw = self.read_target(CHANGELOG_FILE)
        if raw is None:
            return ""
        return raw.decode("utf-8", errors="replace")

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._tmpdir is not None:
            self._tmpdir.cleanup()
            self._tmpdir = None


def load_cache(cache_path: Path) -> dict[str, Any] | None:
    if not cache_path.exists():
        return None
    try:
        data = json.loads(cache_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def save_cache(cache_path: Path, payload: dict[str, Any]) -> None:
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    except OSError as exc:
        LOGGER.warning("Could not write check cache %s: %s", cache_path, exc)


def compute_changed_files_summary(
    repo_root: Path,
    local_manifest: Manifest,
    upstream_manifest: Manifest,
    ws: UpstreamWorkspace,
    include_excluded: bool = False,
) -> dict[str, list[str]]:
    """Group changed files between local/base and upstream by tier."""
    excluded = set(local_manifest.excluded_files)
    grouped: dict[str, list[str]] = {TIER_MANAGED: [], TIER_HYBRID: [], TIER_STARTER: []}

    for tier in ALL_TIERS:
        for rel_path in upstream_manifest.files.get(tier, []):
            if rel_path in excluded and not include_excluded:
                continue
            theirs = ws.read_target(rel_path)
            base = ws.read_base(rel_path)
            local_path = repo_root / rel_path
            ours = local_path.read_bytes() if local_path.exists() else None

            if ws.base_sha is not None:
                if base == theirs:
                    continue
                if base is not None and ours is None:
                    # Deleted locally relative to base; do not advertise as an update to restore.
                    continue
                if ours == theirs:
                    continue
                grouped[tier].append(rel_path)
            else:
                if theirs is None or ours == theirs:
                    continue
                grouped[tier].append(rel_path)
    return grouped


def _is_valid_semver(raw: Any) -> bool:
    if not isinstance(raw, str):
        return False
    try:
        SemVer.parse(raw)
    except ValueError:
        return False
    return True


def evaluate_version_status(local_manifest: Manifest, latest_version: str) -> str:
    cur = SemVer.parse(local_manifest.template_version)
    lat = SemVer.parse(latest_version)
    if lat <= cur:
        return STATUS_UP_TO_DATE
    if local_manifest.skipped_version and SemVer.parse(local_manifest.skipped_version) == lat:
        return STATUS_SKIPPED
    return STATUS_UPDATE_AVAILABLE


def check_for_updates(
    repo_root: Path,
    force: bool = False,
    now: float | None = None,
) -> dict[str, Any]:
    now_ts = time.time() if now is None else now
    manifest_path = repo_root / MANIFEST_FILE
    if not manifest_path.exists():
        return {
            "status": STATUS_UNCONFIGURED,
            "message": (
                f"No {MANIFEST_FILE} found in this repository. "
                "Run `python3 scripts/template_version.py adopt` if this project uses the template."
            ),
        }

    manifest = Manifest.load(manifest_path)

    if is_self_repo(repo_root, manifest.template_repo):
        return {
            "status": STATUS_SELF_REPO,
            "current_version": manifest.template_version,
            "template_repo": manifest.template_repo,
            "message": "This repository is the template source; skipping template update check.",
        }

    cache_path = resolve_cache_path(repo_root)
    cache = load_cache(cache_path)
    interval_seconds = manifest.check_interval_hours * 3600.0

    checked_at = cache.get("checked_at") if cache is not None else None
    cache_matches_repo = (
        cache is not None
        and cache.get("template_repo") == manifest.template_repo
        and cache.get("template_branch") == manifest.template_branch
        and _is_valid_semver(cache.get("latest_version"))
        and not isinstance(checked_at, bool)
        and isinstance(checked_at, (int, float))
        and math.isfinite(checked_at)
    )
    cache_matches_local = (
        cache_matches_repo
        and cache.get("local_version_at_check") == manifest.template_version
    )

    if not force and cache_matches_local:
        age = now_ts - float(cache["checked_at"])
        if 0 <= age < interval_seconds:
            latest_version = cache["latest_version"]
            status = evaluate_version_status(manifest, latest_version)
            return {
                "status": status,
                "cached": True,
                "current_version": manifest.template_version,
                "latest_version": latest_version,
                "latest_commit": cache.get("latest_commit"),
                "template_repo": manifest.template_repo,
                "changelog": cache.get("changelog", "") if status == STATUS_UPDATE_AVAILABLE else "",
                "changed_files": cache.get("changed_files", {}) if status == STATUS_UPDATE_AVAILABLE else {},
                "checked_at": cache["checked_at"],
                "next_check_in_hours": round((interval_seconds - age) / 3600.0, 1),
            }

    try:
        branch_sha, _tags = ls_remote_refs(manifest.template_repo, manifest.template_branch)
    except UpstreamUnavailableError as exc:
        return {
            "status": STATUS_OFFLINE,
            "cached": False,
            "current_version": manifest.template_version,
            "template_repo": manifest.template_repo,
            "message": str(exc),
        }

    # Fast path: remote branch tip has not moved since our last full read.
    if (
        not force
        and cache_matches_local
        and cache.get("latest_commit") == branch_sha
    ):
        updated_cache = dict(cache)
        updated_cache["checked_at"] = now_ts
        save_cache(cache_path, updated_cache)
        latest_version = updated_cache["latest_version"]
        status = evaluate_version_status(manifest, latest_version)
        return {
            "status": status,
            "cached": False,
            "current_version": manifest.template_version,
            "latest_version": latest_version,
            "latest_commit": branch_sha,
            "template_repo": manifest.template_repo,
            "changelog": updated_cache.get("changelog", "") if status == STATUS_UPDATE_AVAILABLE else "",
            "changed_files": updated_cache.get("changed_files", {}) if status == STATUS_UPDATE_AVAILABLE else {},
            "checked_at": now_ts,
        }

    try:
        with UpstreamWorkspace(
            template_repo=manifest.template_repo,
            target_ref=f"refs/heads/{manifest.template_branch}",
            base_version=manifest.template_version,
            base_commit=manifest.template_commit,
        ) as ws:
            upstream_manifest = ws.read_target_manifest()
            changelog_text = ws.read_target_changelog()
            latest_version = upstream_manifest.template_version
            changelog_excerpt = extract_changelog_between(
                changelog_text, manifest.template_version, latest_version
            )
            changed_files = compute_changed_files_summary(repo_root, manifest, upstream_manifest, ws)
            latest_commit = ws.target_sha
    except UpstreamUnavailableError as exc:
        return {
            "status": STATUS_OFFLINE,
            "cached": False,
            "current_version": manifest.template_version,
            "template_repo": manifest.template_repo,
            "message": str(exc),
        }

    cache_payload = {
        "checked_at": now_ts,
        "template_repo": manifest.template_repo,
        "template_branch": manifest.template_branch,
        "local_version_at_check": manifest.template_version,
        "latest_version": latest_version,
        "latest_commit": latest_commit,
        "changelog": changelog_excerpt,
        "changed_files": changed_files,
    }
    save_cache(cache_path, cache_payload)

    status = evaluate_version_status(manifest, latest_version)
    return {
        "status": status,
        "cached": False,
        "current_version": manifest.template_version,
        "latest_version": latest_version,
        "latest_commit": latest_commit,
        "template_repo": manifest.template_repo,
        "changelog": changelog_excerpt if status == STATUS_UPDATE_AVAILABLE else "",
        "changed_files": changed_files if status == STATUS_UPDATE_AVAILABLE else {},
        "checked_at": now_ts,
    }


def is_working_tree_dirty(repo_root: Path) -> bool:
    proc = run_git(repo_root, "status", "--porcelain")
    return bool(proc.stdout.strip())


def is_probably_binary(data: bytes) -> bool:
    return b"\x00" in data[:8192]


def merge_three_way(ours: bytes, base: bytes, theirs: bytes) -> tuple[bytes, bool]:
    """Run `git merge-file` on in-memory text buffers. Returns (merged_bytes, has_conflicts)."""
    with tempfile.TemporaryDirectory(prefix="template-merge-") as tmp:
        tmp_path = Path(tmp)
        ours_file = tmp_path / "ours"
        base_file = tmp_path / "base"
        theirs_file = tmp_path / "theirs"
        ours_file.write_bytes(ours)
        base_file.write_bytes(base)
        theirs_file.write_bytes(theirs)

        proc = subprocess.run(
            [
                "git",
                "merge-file",
                "-p",
                "-L",
                "local",
                "-L",
                "template-base",
                "-L",
                "template-new",
                str(ours_file),
                str(base_file),
                str(theirs_file),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        # git merge-file exits 0 on clean merge, 1..127 with conflict count,
        # and < 0 (signal) or > 127 (e.g., 128/255) on fatal or I/O errors.
        if proc.returncode < 0 or proc.returncode > 127:
            stderr = proc.stderr.decode("utf-8", errors="replace").strip()
            raise TemplateVersionError(f"git merge-file failed (exit {proc.returncode}): {stderr}")
        return proc.stdout, proc.returncode > 0


def write_file_with_mode(dest: Path, content: bytes, git_mode: str | None) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(content)
    if git_mode == "100755":
        current = dest.stat().st_mode
        dest.chmod(current | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def apply_template_updates(
    repo_root: Path,
    target_ref: str | None = None,
    dry_run: bool = False,
    include_starter: bool = False,
    include_excluded: bool = False,
    overwrite_managed: bool = False,
    allow_dirty: bool = False,
) -> dict[str, Any]:
    manifest_path = repo_root / MANIFEST_FILE
    manifest = Manifest.load(manifest_path)

    if is_self_repo(repo_root, manifest.template_repo):
        raise TemplateVersionError("Refusing to run 'apply' inside the template source repository itself.")

    if not dry_run and not allow_dirty and is_working_tree_dirty(repo_root):
        raise TemplateVersionError(
            "Working tree has uncommitted changes. Commit or stash them first, or re-run with --allow-dirty."
        )

    effective_target = target_ref or f"refs/heads/{manifest.template_branch}"
    excluded = set(manifest.excluded_files)

    result: dict[str, Any] = {
        "from_version": manifest.template_version,
        "to_version": "",
        "base_resolved": False,
        "dry_run": dry_run,
        "added": [],
        "updated": [],
        "merged": [],
        "conflicts": [],
        "manual_review": [],
        "skipped_excluded": [],
        "skipped_starter": [],
        "skipped_deleted_locally": [],
        "removed_upstream": [],
        "unchanged": [],
    }

    with UpstreamWorkspace(
        template_repo=manifest.template_repo,
        target_ref=effective_target,
        base_version=manifest.template_version,
        base_commit=manifest.template_commit,
    ) as ws:
        upstream_manifest = ws.read_target_manifest()
        result["to_version"] = upstream_manifest.template_version
        result["to_commit"] = ws.target_sha
        result["base_resolved"] = ws.base_sha is not None

        upstream_by_tier = upstream_manifest.all_files_by_tier()
        local_by_tier = manifest.all_files_by_tier()
        all_paths = sorted(set(upstream_by_tier) | set(local_by_tier))

        for rel_path in all_paths:
            tier = upstream_by_tier.get(rel_path) or local_by_tier.get(rel_path, TIER_MANAGED)
            if rel_path in excluded and not include_excluded:
                result["skipped_excluded"].append(rel_path)
                continue

            theirs = ws.read_target(rel_path)
            base = ws.read_base(rel_path)
            local_path = repo_root / rel_path
            ours = local_path.read_bytes() if local_path.exists() else None
            mode = ws.target_mode(rel_path)

            if tier == TIER_STARTER and not include_starter:
                if (ws.base_sha is not None and base != theirs) or (ws.base_sha is None and ours != theirs):
                    result["skipped_starter"].append(rel_path)
                else:
                    result["unchanged"].append(rel_path)
                continue

            # File removed from upstream template.
            if theirs is None:
                if base is not None and ours is not None:
                    result["removed_upstream"].append(rel_path)
                continue

            # File existed in base template, but was deleted locally -> preserve user's removal.
            if ws.base_sha is not None and base is not None and ours is None:
                result["skipped_deleted_locally"].append(rel_path)
                continue

            # Upstream did not change this file between base and target.
            if ws.base_sha is not None and base == theirs:
                result["unchanged"].append(rel_path)
                continue

            # Local file already matches upstream target.
            if ours == theirs:
                result["unchanged"].append(rel_path)
                continue

            # Brand-new template file (did not exist in base, or no base and not excluded).
            if ours is None:
                if not dry_run:
                    write_file_with_mode(local_path, theirs, mode)
                result["added"].append(rel_path)
                continue

            # Both ours and theirs exist and differ.
            if ws.base_sha is not None and base is not None:
                if ours == base:
                    if not dry_run:
                        write_file_with_mode(local_path, theirs, mode)
                    result["updated"].append(rel_path)
                    continue

                if is_probably_binary(ours) or is_probably_binary(base) or is_probably_binary(theirs):
                    result["conflicts"].append(rel_path)
                    continue

                merged_bytes, has_conflicts = merge_three_way(ours, base, theirs)
                if not dry_run:
                    write_file_with_mode(local_path, merged_bytes, mode)
                if has_conflicts:
                    result["conflicts"].append(rel_path)
                else:
                    result["merged"].append(rel_path)
                continue

            # No base available (2-way mode): never overwrite hybrid files, and only overwrite managed if opted in.
            if tier == TIER_MANAGED and overwrite_managed:
                if not dry_run:
                    write_file_with_mode(local_path, theirs, mode)
                result["updated"].append(rel_path)
            else:
                result["manual_review"].append(rel_path)

        if not dry_run:
            updated_manifest = Manifest(
                schema_version=upstream_manifest.schema_version,
                template_version=upstream_manifest.template_version,
                template_repo=manifest.template_repo,
                template_branch=manifest.template_branch,
                check_interval_hours=manifest.check_interval_hours,
                files=upstream_manifest.files,
                template_commit=ws.target_sha,
                skipped_version=None,
                excluded_files=sorted(
                    set(manifest.excluded_files) | set(result["skipped_deleted_locally"])
                ),
            )
            updated_manifest.save(manifest_path)

            # Refresh local cache so subsequent check immediately sees UP_TO_DATE.
            save_cache(
                resolve_cache_path(repo_root),
                {
                    "checked_at": time.time(),
                    "template_repo": updated_manifest.template_repo,
                    "template_branch": updated_manifest.template_branch,
                    "local_version_at_check": updated_manifest.template_version,
                    "latest_version": updated_manifest.template_version,
                    "latest_commit": ws.target_sha,
                    "changelog": "",
                    "changed_files": {},
                },
            )

    return result


def diff_template_updates(
    repo_root: Path,
    target_ref: str | None = None,
    include_excluded: bool = False,
) -> dict[str, Any]:
    manifest = Manifest.load(repo_root / MANIFEST_FILE)
    effective_target = target_ref or f"refs/heads/{manifest.template_branch}"

    with UpstreamWorkspace(
        template_repo=manifest.template_repo,
        target_ref=effective_target,
        base_version=manifest.template_version,
        base_commit=manifest.template_commit,
    ) as ws:
        upstream_manifest = ws.read_target_manifest()
        changelog_text = ws.read_target_changelog()
        changed = compute_changed_files_summary(
            repo_root, manifest, upstream_manifest, ws, include_excluded=include_excluded
        )
        return {
            "from_version": manifest.template_version,
            "to_version": upstream_manifest.template_version,
            "to_commit": ws.target_sha,
            "base_resolved": ws.base_sha is not None,
            "changelog": extract_changelog_between(
                changelog_text, manifest.template_version, upstream_manifest.template_version
            ),
            "changed_files": changed,
        }


def adopt_template_versioning(
    repo_root: Path,
    version: str = "1.0.0",
    template_repo: str = DEFAULT_TEMPLATE_REPO,
    template_branch: str = DEFAULT_TEMPLATE_BRANCH,
    template_commit: str | None = None,
    check_interval_hours: float = DEFAULT_CHECK_INTERVAL_HOURS,
    exclude_missing: bool = True,
    overwrite: bool = False,
) -> Manifest:
    manifest_path = repo_root / MANIFEST_FILE
    if manifest_path.exists() and not overwrite:
        raise TemplateVersionError(f"{MANIFEST_FILE} already exists. Pass --overwrite to replace it.")

    SemVer.parse(version)
    files_map = {tier: list(paths) for tier, paths in DEFAULT_FILES_MANIFEST.items()}

    excluded: list[str] = []
    if exclude_missing:
        for tier in ALL_TIERS:
            for rel_path in files_map[tier]:
                if not (repo_root / rel_path).exists():
                    excluded.append(rel_path)

    manifest = Manifest(
        schema_version=SCHEMA_VERSION,
        template_version=str(SemVer.parse(version)),
        template_repo=template_repo,
        template_branch=template_branch,
        check_interval_hours=check_interval_hours,
        files=files_map,
        template_commit=template_commit,
        skipped_version=None,
        excluded_files=sorted(set(excluded)),
    )
    manifest.save(manifest_path)
    return manifest


def validate_template_repo(repo_root: Path) -> list[str]:
    """Validate manifest and changelog integrity inside the template repository."""
    errors: list[str] = []
    manifest_path = repo_root / MANIFEST_FILE
    try:
        manifest = Manifest.load(manifest_path)
    except (FileNotFoundError, TemplateVersionError, ValueError) as exc:
        return [str(exc)]

    seen: dict[str, str] = {}
    for tier in ALL_TIERS:
        for rel_path in manifest.files.get(tier, []):
            if rel_path in seen:
                errors.append(f"Duplicate file path '{rel_path}' in '{seen[rel_path]}' and '{tier}'.")
            else:
                seen[rel_path] = tier
            if not (repo_root / rel_path).exists():
                errors.append(f"Listed file does not exist: {rel_path} (tier: {tier})")

    proc = run_git(repo_root, "ls-files", "-z")
    tracked = [rel_path for rel_path in proc.stdout.decode("utf-8").split("\0") if rel_path]
    for rel_path in tracked:
        if rel_path == MANIFEST_FILE:
            continue
        if rel_path not in seen:
            errors.append(f"Tracked file is not classified in {MANIFEST_FILE}: {rel_path}")

    changelog_path = repo_root / CHANGELOG_FILE
    if not changelog_path.exists():
        errors.append(f"Missing changelog file: {CHANGELOG_FILE}")
    else:
        changelog_text = changelog_path.read_text(encoding="utf-8")
        if not changelog_has_version(changelog_text, manifest.template_version):
            errors.append(
                f"{CHANGELOG_FILE} does not contain a heading for current version {manifest.template_version}."
            )

    return errors


def _format_check_text(result: dict[str, Any]) -> str:
    status = result["status"]
    lines = [f"STATUS: {status}"]
    if status == STATUS_UPDATE_AVAILABLE:
        cached_note = " (cached)" if result.get("cached") else ""
        lines.append(
            f"Template update available{cached_note}: {result['current_version']} -> {result['latest_version']}"
        )
        lines.append(f"Source: {result['template_repo']}")
        changed = result.get("changed_files") or {}
        for tier in ALL_TIERS:
            tier_files = changed.get(tier) or []
            if tier_files:
                lines.append(f"Changed ({tier}): {', '.join(tier_files)}")
        changelog = result.get("changelog")
        if changelog:
            lines.append("")
            lines.append("Changes:")
            lines.append(changelog)
        lines.append("")
        lines.append(
            "Next steps: Ask the user whether to apply (`python3 scripts/template_version.py apply`), "
            f"skip (`python3 scripts/template_version.py skip {result['latest_version']}`), or defer."
        )
    elif status == STATUS_UP_TO_DATE:
        cached_note = (
            f" (cached; next check in {result['next_check_in_hours']}h)"
            if result.get("cached") and "next_check_in_hours" in result
            else ""
        )
        lines.append(f"Template is up to date at {result['current_version']}{cached_note}.")
    elif status == STATUS_SKIPPED:
        lines.append(
            f"Template version {result['latest_version']} was skipped (current: {result['current_version']})."
        )
    else:
        if result.get("message"):
            lines.append(result["message"])
    return "\n".join(lines) + "\n"


def _format_apply_text(result: dict[str, Any]) -> str:
    prefix = "[DRY RUN] " if result.get("dry_run") else ""
    lines = [f"{prefix}Template sync: {result['from_version']} -> {result['to_version']}"]
    lines.append(f"3-way merge base: {'resolved' if result.get('base_resolved') else 'unavailable (2-way mode)'}")
    labels = [
        ("added", "Added"),
        ("updated", "Updated"),
        ("merged", "Merged cleanly"),
        ("conflicts", "Merge conflicts (resolve before committing)"),
        ("manual_review", "Needs manual review (not overwritten)"),
        ("skipped_deleted_locally", "Skipped (removed locally)"),
        ("skipped_excluded", "Skipped (excluded in manifest)"),
        ("skipped_starter", "Skipped (starter files changed upstream)"),
        ("removed_upstream", "Removed upstream (confirm before deleting)"),
    ]
    for key, label in labels:
        items = result.get(key) or []
        if items:
            lines.append(f"{label}:")
            for item in items:
                lines.append(f"  - {item}")
    return "\n".join(lines) + "\n"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Check and apply template updates for repositories using agentic_project_template."
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=None,
        help="Path inside the target Git repository (defaults to current working directory).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_check = sub.add_parser("check", help="Check whether a newer template version is available.")
    p_check.add_argument("--force", action="store_true", help="Bypass the 48-hour cache and check upstream now.")
    p_check.add_argument("--json", action="store_true", help="Print machine-readable JSON output.")
    p_check.add_argument(
        "--fail-on-update",
        action="store_true",
        help="Exit with code 10 when an update is available (default exits 0).",
    )

    p_diff = sub.add_parser("diff", help="Show which template files changed upstream.")
    p_diff.add_argument("--target", default=None, help="Upstream Git ref or tag (defaults to template_branch).")
    p_diff.add_argument("--include-excluded", action="store_true", help="Include files listed in excluded_files.")
    p_diff.add_argument("--json", action="store_true", help="Print machine-readable JSON output.")

    p_apply = sub.add_parser("apply", help="Apply approved template updates safely.")
    p_apply.add_argument("--target", default=None, help="Upstream Git ref or tag (defaults to template_branch).")
    p_apply.add_argument("--dry-run", action="store_true", help="Report planned actions without writing files.")
    p_apply.add_argument("--include-starter", action="store_true", help="Also consider starter files.")
    p_apply.add_argument("--include-excluded", action="store_true", help="Also consider files in excluded_files.")
    p_apply.add_argument(
        "--overwrite-managed",
        action="store_true",
        help="Allow overwriting managed files when no 3-way merge base is available.",
    )
    p_apply.add_argument(
        "--allow-dirty",
        action="store_true",
        help="Allow applying updates when the working tree has uncommitted changes.",
    )
    p_apply.add_argument("--json", action="store_true", help="Print machine-readable JSON output.")

    p_skip = sub.add_parser("skip", help="Skip update prompts for a specific template version.")
    p_skip.add_argument("version", help="Semantic version to skip (for example, 1.1.0).")

    p_adopt = sub.add_parser("adopt", help="Create .template-version.json for an existing project.")
    p_adopt.add_argument("--version", default="1.0.0", help="Starting template version to record (default: 1.0.0).")
    p_adopt.add_argument("--repo", default=DEFAULT_TEMPLATE_REPO, help="Upstream template repository URL.")
    p_adopt.add_argument("--branch", default=DEFAULT_TEMPLATE_BRANCH, help="Upstream template branch.")
    p_adopt.add_argument("--commit", default=None, help="Optional upstream template commit SHA.")
    p_adopt.add_argument(
        "--interval-hours",
        type=float,
        default=DEFAULT_CHECK_INTERVAL_HOURS,
        help="Check cooldown interval in hours (default: 48).",
    )
    p_adopt.add_argument(
        "--no-exclude-missing",
        action="store_true",
        help="Do not automatically add absent template files to excluded_files.",
    )
    p_adopt.add_argument("--overwrite", action="store_true", help="Overwrite an existing .template-version.json.")

    sub.add_parser("validate", help="Validate .template-version.json and TEMPLATE_CHANGELOG.md in the template repo.")
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        repo_root = resolve_repo_root(args.repo_root)

        if args.command == "check":
            result = check_for_updates(repo_root, force=args.force)
            if args.json:
                sys.stdout.write(json.dumps(result, indent=2) + "\n")
            else:
                sys.stdout.write(_format_check_text(result))
            if args.fail_on_update and result["status"] == STATUS_UPDATE_AVAILABLE:
                return 10
            return 0

        if args.command == "diff":
            result = diff_template_updates(
                repo_root, target_ref=args.target, include_excluded=args.include_excluded
            )
            if args.json:
                sys.stdout.write(json.dumps(result, indent=2) + "\n")
            else:
                lines = [
                    f"Template diff: {result['from_version']} -> {result['to_version']}",
                    f"3-way merge base: {'resolved' if result['base_resolved'] else 'unavailable'}",
                ]
                for tier in ALL_TIERS:
                    files = result["changed_files"].get(tier) or []
                    if files:
                        lines.append(f"Changed ({tier}): {', '.join(files)}")
                if result.get("changelog"):
                    lines.append("")
                    lines.append(result["changelog"])
                sys.stdout.write("\n".join(lines) + "\n")
            return 0

        if args.command == "apply":
            result = apply_template_updates(
                repo_root,
                target_ref=args.target,
                dry_run=args.dry_run,
                include_starter=args.include_starter,
                include_excluded=args.include_excluded,
                overwrite_managed=args.overwrite_managed,
                allow_dirty=args.allow_dirty,
            )
            if args.json:
                sys.stdout.write(json.dumps(result, indent=2) + "\n")
            else:
                sys.stdout.write(_format_apply_text(result))
            return 2 if result["conflicts"] else 0

        if args.command == "skip":
            manifest_path = repo_root / MANIFEST_FILE
            manifest = Manifest.load(manifest_path)
            manifest.skipped_version = str(SemVer.parse(args.version))
            manifest.save(manifest_path)
            sys.stdout.write(
                f"Skipped template version {manifest.skipped_version}. "
                "Prompts will resume when a newer version is published.\n"
            )
            return 0

        if args.command == "adopt":
            manifest = adopt_template_versioning(
                repo_root,
                version=args.version,
                template_repo=args.repo,
                template_branch=args.branch,
                template_commit=args.commit,
                check_interval_hours=args.interval_hours,
                exclude_missing=not args.no_exclude_missing,
                overwrite=args.overwrite,
            )
            sys.stdout.write(
                f"Created {MANIFEST_FILE} at version {manifest.template_version} "
                f"({len(manifest.excluded_files)} missing template files excluded).\n"
            )
            return 0

        if args.command == "validate":
            errors = validate_template_repo(repo_root)
            if errors:
                for err in errors:
                    LOGGER.error("%s", err)
                return 1
            sys.stdout.write(f"{MANIFEST_FILE} and {CHANGELOG_FILE} are valid.\n")
            return 0

    except (TemplateVersionError, FileNotFoundError, ValueError) as exc:
        LOGGER.error("%s", exc)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
