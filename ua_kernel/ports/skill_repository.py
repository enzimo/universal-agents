"""Cohesive cross-layer port Protocol and value types for skill repository operations (DP7a, CP6c)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

DEFAULT_SAFE_MAX_SCORE = 20
MAX_REPOSITORY_BYTES = 100 * 1024 * 1024
SCANNER_TIMEOUT_SECONDS = 180


class SkillRepositoryError(RuntimeError):
    """Raised when an untrusted repository or skill cannot be accepted safely."""


class SkillSelectionRequired(SkillRepositoryError):
    """Raised when an exact candidate path is needed to disambiguate a request."""

    def __init__(self, message: str, candidates: Sequence["SkillCandidate"]) -> None:
        super().__init__(message)
        self.candidates = tuple(candidates)


class SkillScanRejected(SkillRepositoryError):
    """Raised when SkillSpector did not produce a complete SAFE result."""


@dataclass(frozen=True)
class SkillCandidate:
    name: str
    relative_path: str

    def as_dict(self) -> dict[str, str]:
        return {"name": self.name, "relative_path": self.relative_path}


@dataclass(frozen=True)
class SkillTreeEntry:
    path: str
    size_bytes: int
    sha256: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "size_bytes": self.size_bytes,
            "sha256": self.sha256,
        }


@dataclass(frozen=True)
class SkillTreeManifest:
    entries: tuple[SkillTreeEntry, ...]
    total_bytes: int
    tree_sha256: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "entries": [entry.as_dict() for entry in self.entries],
            "file_count": len(self.entries),
            "total_bytes": self.total_bytes,
            "tree_sha256": self.tree_sha256,
        }


@dataclass(frozen=True)
class SkillScanResult:
    scanner_name: str
    scanner_version: str
    mode: str
    score: int
    severity: str
    recommendation: str
    issue_count: int
    report_sha256: str
    report: Mapping[str, Any]

    def summary(self) -> dict[str, Any]:
        return {
            "scanner_name": self.scanner_name,
            "scanner_version": self.scanner_version,
            "mode": self.mode,
            "score": self.score,
            "severity": self.severity,
            "recommendation": self.recommendation,
            "issue_count": self.issue_count,
            "report_sha256": self.report_sha256,
        }


class SkillRepositoryPort(Protocol):
    """Port implemented by ``custom_agents.skill_repository`` (DP7a) for skill cloning, manifests, and scanning."""

    def verify_sha256(self, value: str, *, field_name: str) -> str: ...

    def build_skill_tree_manifest(
        self,
        skill_root: Path,
        *,
        max_files: int | None = None,
        max_total_bytes: int | None = None,
        max_single_file_bytes: int | None = None,
    ) -> SkillTreeManifest: ...

    def clone_public_github_repository(
        self,
        repository_url: str,
        destination: Path,
        *,
        timeout_seconds: int | None = None,
        max_repository_bytes: int | None = None,
    ) -> str: ...

    def discover_skill_candidates(self, checkout: Path) -> tuple[SkillCandidate, ...]: ...

    def select_skill_candidate(
        self,
        candidates: Sequence[SkillCandidate],
        *,
        skill_name: str = "",
        skill_path: str = "",
    ) -> SkillCandidate: ...

    def copy_skill_to_quarantine(self, source: Path, destination: Path) -> SkillTreeManifest: ...

    def scan_skill_with_skillspector(
        self,
        skill_root: Path,
        *,
        scanner_executable: str,
        safe_max_score: int | None = None,
        timeout_seconds: int | None = None,
        max_output_bytes: int | None = None,
    ) -> SkillScanResult: ...

    def read_skill_name(self, skill_root: Path) -> str: ...


__all__ = [
    "DEFAULT_SAFE_MAX_SCORE",
    "MAX_REPOSITORY_BYTES",
    "SCANNER_TIMEOUT_SECONDS",
    "SkillCandidate",
    "SkillRepositoryError",
    "SkillRepositoryPort",
    "SkillScanRejected",
    "SkillScanResult",
    "SkillSelectionRequired",
    "SkillTreeEntry",
    "SkillTreeManifest",
]
