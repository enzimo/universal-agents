"""External skill-repository sync error, result DTOs, and port Protocol (CP5, DP7a)."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol


class ExternalSkillsSyncError(RuntimeError):
    """Raised when an external skills refresh cannot be completed safely."""


@dataclass(frozen=True)
class ExternalSkillRepositoryResult:
    url: str
    skills: tuple[str, ...]

    def as_dict(self, *, destination: Path) -> dict[str, Any]:
        return {
            "url": self.url,
            "ok": True,
            "copied": len(self.skills),
            "skills": list(self.skills),
            "message": (
                f"Refreshed {len(self.skills)} skill"
                f"{'s' if len(self.skills) != 1 else ''}."
            ),
            "skills_dir": str(destination),
        }


@dataclass(frozen=True)
class ExternalSkillsSyncResult:
    destination: Path
    repositories: tuple[ExternalSkillRepositoryResult, ...]
    managed_skills: tuple[str, ...]
    removed_skills: tuple[str, ...]
    collisions: tuple[str, ...]

    @property
    def refreshed_count(self) -> int:
        return len(self.managed_skills)


class ExternalSkillsSyncPort(Protocol):
    """Port implemented by ``custom_agents.external_skills`` (DP7a) for onboarding web sync."""

    def sync_external_skill_repositories(
        self,
        repositories: Iterable[str],
        destination: str | Path,
    ) -> ExternalSkillsSyncResult:
        """Clone and atomically refresh external skill repositories into ``destination``."""


__all__ = [
    "ExternalSkillRepositoryResult",
    "ExternalSkillsSyncError",
    "ExternalSkillsSyncPort",
    "ExternalSkillsSyncResult",
]
