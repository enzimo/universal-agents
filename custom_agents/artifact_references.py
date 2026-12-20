"""Runtime helpers for artifact path extraction, task release, and durable stale-ref repair."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Optional

from storage.artifact_repository import (
    ArtifactRepository,
    extract_artifact_paths_from_payload,
)


def extract_artifact_paths(payload: Any) -> list[str]:
    """Extract normalized local artifact paths from a structured record or string payload."""
    return extract_artifact_paths_from_payload(payload)


def release_task_artifacts(
    artifact_repository: Optional[ArtifactRepository],
    task_id: str,
    *,
    team_id: str = "",
    handoff_targets: Sequence[tuple[str, str]] = (),
) -> int:
    """Hand off active task artifacts to live owning Objectives/Plans, then release task refs."""
    clean_id = str(task_id or "").strip()
    if artifact_repository is None or not clean_id:
        return 0
    return artifact_repository.release_task_references_with_handoff(
        clean_id,
        team_id=team_id,
        handoff_targets=handoff_targets,
    )


def reconcile_durable_stale_artifact_references(
    artifact_repository: Optional[ArtifactRepository],
    *,
    team_id: Optional[str] = None,
    batch_size: int = 500,
) -> dict[str, int]:
    """Repair stale artifact references across all five reference kinds using durable DB tables only."""
    if artifact_repository is None:
        return {}
    return artifact_repository.reconcile_durable_stale_references(
        team_id=team_id,
        batch_size=batch_size,
    )


__all__ = [
    "extract_artifact_paths",
    "reconcile_durable_stale_artifact_references",
    "release_task_artifacts",
]
