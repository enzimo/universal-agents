from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys
from typing import Any

import pytest

from access_catalog.catalog import CatalogSource
from access_control.cedar import CedarAccessClient
from access_control.decisions import AccessService
from custom_messages.contracts.access_v2 import ChangeApprovalMode
from runtime_hosting.artifacts import FilesystemArtifactStore
from access_control.execution_authorization import ExecutionAccessGuard
from runtime_hosting.builds import DeterministicBuilder
from runtime_hosting.execution_adapters import (
    ExecutionAdapterError,
    LocalBatchExecutionAdapter,
)
from custom_messages.contracts.execution_v1 import (
    ArtifactKind,
    AutomationJobV2,
    AutomationScheduleKind,
    AutomationScheduleV1,
    CodeArtifactV1,
    ExecutionActivationKind,
    ExecutionBackendKind,
    ExecutionLanguage,
    ExecutionProfileV1,
    ExecutionRevisionV1,
    OwnerScopeKind,
    OwnerScopeV1,
    ResourceLimitsV1,
    RunAttemptStatus,
    RunAttemptV1,
)
from runtime_hosting.profiles import ExecutionProfileRegistry
from runtime_hosting.runner import BatchRunController
from runtime_hosting.scheduling import ScheduleMaterializer
from storage.access_repository import AccessRepository
from storage.config import resolve_storage_settings
from storage.execution_control_repository import (
    SqliteExecutionControlRepository,
)
from tests.change_approval_support import CEDAR_BINARY, needs_cedar
from tests.execution_access_support import (
    TEAM,
    activation as build_activation,
)

_AGREEMENT_GUARD = ExecutionAccessGuard(authorization_enabled=False)


def _access_guard(tmp_path: Path) -> ExecutionAccessGuard:
    """Authorization on: the real Cedar evaluator and an empty SQLite access store."""

    catalogs = CatalogSource(None)
    access = AccessService(
        store=AccessRepository(
            resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / "access.db")}})
        ),
        catalog=catalogs.current(),
        cedar=CedarAccessClient(binary=str(CEDAR_BINARY)),
        team_id=TEAM,
    )
    return ExecutionAccessGuard(authorization_enabled=True, access=access, catalogs=catalogs)


def _owner() -> OwnerScopeV1:
    return OwnerScopeV1(
        scope_kind=OwnerScopeKind.TEAM,
        owner_id="team_alpha",
        team_id="team_alpha",
    )


def _profile(
    *, allow_host: bool = True, wall_time_seconds: int = 10
) -> ExecutionProfileV1:
    return ExecutionProfileV1.build(
        profile_id="python.local.test",
        language=ExecutionLanguage.PYTHON,
        backend=ExecutionBackendKind.LOCAL,
        runtime_executable=sys.executable,
        toolchain_identity=f"cpython-{sys.version_info.major}.{sys.version_info.minor}",
        allow_controller_host_execution=allow_host,
        network_enabled=True,
        limits=ResourceLimitsV1(
            wall_time_seconds=wall_time_seconds,
            cpu_time_seconds=10,
            memory_bytes=536_870_912,
            process_count=16,
            writable_bytes=16_777_216,
            artifact_bytes=1_048_576,
        ),
    )


def _revision(
    store: FilesystemArtifactStore,
    profile: ExecutionProfileV1,
    *,
    source: bytes,
) -> tuple[CodeArtifactV1, Any, ExecutionRevisionV1]:
    code = CodeArtifactV1(
        owner=_owner(),
        language=ExecutionLanguage.PYTHON,
        source=store.put_bytes(
            kind=ArtifactKind.SOURCE,
            payload=source,
            media_type="text/x-python",
        ),
        source_name="main.py",
    )
    build = DeterministicBuilder(store, "builder:test").build(
        code=code, profile=profile
    )
    revision = ExecutionRevisionV1.build_revision(
        owner=code.owner,
        language=code.language,
        build=build,
        profile_id=profile.profile_id,
        profile_digest=profile.profile_digest,
        entrypoint=build.entrypoint,
    )
    return code, build, revision


def _job(
    revision: ExecutionRevisionV1,
    *,
    mode: ChangeApprovalMode,
) -> AutomationJobV2:
    scheduled = datetime.now(timezone.utc) - timedelta(seconds=1)
    staged = AutomationJobV2(
        job_id="exec_job_runner",
        name="Runner integration",
        owner=revision.owner,
        revision_id=revision.revision_id,
        revision_digest=revision.revision_digest,
        schedule=AutomationScheduleV1(
            schedule_kind=AutomationScheduleKind.ONE_SHOT,
            one_shot_at_utc=scheduled,
        ),
        next_run_at_utc=scheduled,
        created_by_task_id="task_execution",
    )
    activation = build_activation(
        ExecutionActivationKind.RUN,
        resource_id=staged.job_id,
        resource_digest=staged.activation_resource_digest(),
        generation=staged.generation,
        owner_scope=staged.owner,
        mode=mode,
        expires_at=datetime.now(timezone.utc) + timedelta(hours=1),
    )
    return AutomationJobV2.model_validate(
        {**staged.model_dump(mode="python"), "activation": activation, "enabled": True}
    )


@pytest.mark.asyncio
async def test_local_adapter_requires_explicit_operator_opt_in(tmp_path: Path) -> None:
    store = FilesystemArtifactStore(tmp_path / "artifacts")
    profile = _profile(allow_host=False)
    _, _, revision = _revision(store, profile, source=b"print('no')\n")
    attempt = RunAttemptV1(
        occurrence_id="direct:denied",
        job_id="direct",
        owner=_owner(),
        revision_id=revision.revision_id,
        revision_digest=revision.revision_digest,
        job_generation=1,
        scheduled_for_utc=datetime.now(timezone.utc),
    )

    with pytest.raises(ExecutionAdapterError, match="not enabled"):
        await LocalBatchExecutionAdapter(store, tmp_path / "runs").execute(
            profile=profile,
            revision=revision,
            attempt=attempt,
        )


@needs_cedar
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mode", "reason"),
    [
        (ChangeApprovalMode.HELD_ACCESS, "no longer holds write access"),
        (ChangeApprovalMode.AGREEMENT, "Authorization is on now"),
    ],
)
async def test_batch_runner_refuses_without_current_access_and_never_starts_the_process(
    tmp_path: Path, mode: ChangeApprovalMode, reason: str
) -> None:
    store = FilesystemArtifactStore(tmp_path / "artifacts")
    repository = SqliteExecutionControlRepository(str(tmp_path / "execution.db"))
    profile = _profile()
    code, build, revision = _revision(store, profile, source=b"print('must-not-run')\n")
    repository.put_code_artifact(code)
    repository.put_build_attestation(build)
    repository.put_revision(revision)
    repository.create_job(_job(revision, mode=mode))
    ScheduleMaterializer(repository).materialize_due_jobs(
        team_id="team_alpha",
        now=datetime.now(timezone.utc),
    )
    guard = _access_guard(tmp_path)
    runner = BatchRunController(
        repository=repository,
        profiles=ExecutionProfileRegistry((profile,)),
        authorization_guard=guard,
        adapters={
            ExecutionBackendKind.LOCAL: LocalBatchExecutionAdapter(
                store, tmp_path / "runs"
            )
        },
        team_id="team_alpha",
        runner_id="runner_test",
    )

    try:
        finished = await runner.run_once()
    finally:
        assert guard.access is not None
        guard.access.cedar.close()

    assert finished is not None
    assert finished.status == RunAttemptStatus.AUTHORIZATION_EXPIRED
    assert finished.error_code == "execution_authorization_denied"
    assert reason in (finished.error_message or "")
    assert finished.backend_workload_id is None
