"""Runtime helpers for binding, releasing, and reconciling artifact references."""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from typing import Any, Optional

from storage.artifact_repository import (
    ArtifactRepository,
    REF_KIND_CONTEXT_EPOCH,
    REF_KIND_MEMORY,
    REF_KIND_OBJECTIVE,
    REF_KIND_PLAN,
    REF_KIND_TASK,
    extract_artifact_paths_from_payload,
)

logger = logging.getLogger(__name__)


def extract_artifact_paths(payload: Any) -> list[str]:
    """Extract normalized local artifact paths from a structured record or string payload."""
    return extract_artifact_paths_from_payload(payload)


def bind_artifact_paths(
    artifact_repository: Optional[ArtifactRepository],
    *,
    storage_paths: Sequence[str],
    ref_kind: str,
    ref_id: str,
    team_id: str = "",
) -> list[str]:
    """Bind live references for all active artifacts matching ``storage_paths``."""
    if artifact_repository is None or not ref_id or not storage_paths:
        return []
    bound: list[str] = []
    for path in storage_paths:
        if artifact_repository.add_reference_by_path(
            path,
            ref_kind=ref_kind,
            ref_id=ref_id,
            team_id=team_id,
        ):
            bound.append(path)
    return bound


def release_task_artifacts(
    artifact_repository: Optional[ArtifactRepository],
    task_id: str,
) -> int:
    """Release all task-scoped artifact references once a task completes, fails, cancels, or archives."""
    clean_id = str(task_id or "").strip()
    if artifact_repository is None or not clean_id:
        return 0
    return artifact_repository.release_all_references_for_target(
        ref_kind=REF_KIND_TASK,
        ref_id=clean_id,
    )


def release_objective_artifacts(
    artifact_repository: Optional[ArtifactRepository],
    objective_record_id: str,
) -> int:
    """Release all artifact references held by a completed or deleted objective."""
    clean_id = str(objective_record_id or "").strip()
    if artifact_repository is None or not clean_id:
        return 0
    return artifact_repository.release_all_references_for_target(
        ref_kind=REF_KIND_OBJECTIVE,
        ref_id=clean_id,
    )


def release_plan_artifacts(
    artifact_repository: Optional[ArtifactRepository],
    plan_record_id: str,
) -> int:
    """Release all artifact references held by a completed or deleted plan."""
    clean_id = str(plan_record_id or "").strip()
    if artifact_repository is None or not clean_id:
        return 0
    return artifact_repository.release_all_references_for_target(
        ref_kind=REF_KIND_PLAN,
        ref_id=clean_id,
    )


def release_memory_artifacts(
    artifact_repository: Optional[ArtifactRepository],
    fact_uuid: str,
) -> int:
    """Release all artifact references held by a deleted or expired pinned memory fact."""
    clean_id = str(fact_uuid or "").strip()
    if artifact_repository is None or not clean_id:
        return 0
    return artifact_repository.release_all_references_for_target(
        ref_kind=REF_KIND_MEMORY,
        ref_id=clean_id,
    )


def release_context_epoch_artifacts(
    artifact_repository: Optional[ArtifactRepository],
    context_epoch_id: str,
) -> int:
    """Release all artifact references held by a pruned or deleted context epoch."""
    clean_id = str(context_epoch_id or "").strip()
    if artifact_repository is None or not clean_id:
        return 0
    return artifact_repository.release_all_references_for_target(
        ref_kind=REF_KIND_CONTEXT_EPOCH,
        ref_id=clean_id,
    )


def reconcile_stale_artifact_references(
    artifact_repository: Optional[ArtifactRepository],
    *,
    is_task_live: Optional[Callable[[str], bool]] = None,
    is_epoch_live: Optional[Callable[[str], bool]] = None,
    is_objective_live: Optional[Callable[[str], bool]] = None,
    is_plan_live: Optional[Callable[[str], bool]] = None,
    is_memory_live: Optional[Callable[[str], bool]] = None,
    limit: int = 500,
) -> dict[str, int]:
    """Repair stale artifact references left behind by crashes across all five reference kinds."""
    if artifact_repository is None:
        return {}
    checks: tuple[tuple[str, Optional[Callable[[str], bool]]], ...] = (
        (REF_KIND_TASK, is_task_live),
        (REF_KIND_CONTEXT_EPOCH, is_epoch_live),
        (REF_KIND_OBJECTIVE, is_objective_live),
        (REF_KIND_PLAN, is_plan_live),
        (REF_KIND_MEMORY, is_memory_live),
    )
    removed: dict[str, int] = {}
    for kind, predicate in checks:
        if predicate is None:
            continue
        count = artifact_repository.reconcile_stale_references(
            ref_kind=kind,
            is_live=predicate,
            limit=limit,
        )
        if count:
            removed[kind] = count
    return removed


__all__ = [
    "bind_artifact_paths",
    "extract_artifact_paths",
    "reconcile_stale_artifact_references",
    "release_context_epoch_artifacts",
    "release_memory_artifacts",
    "release_objective_artifacts",
    "release_plan_artifacts",
    "release_task_artifacts",
]
