"""Regression tests for defects found in a security and correctness audit of ``runtime_hosting``.

Each test fails on the code before its fix. They cover three groups:

- **Links in folders agents can write to.** Run folders and Rust build folders
  sit in ``agents/execution`` (``InstanceLayout.execution_runs_dir``), and agent
  code runs while trusted code works there, so a test stands in for the agent
  by swapping a folder or a file for a link at the moment the trusted code is
  between two steps.
- **Processes a run leaves behind.** A local run must end when its entrypoint
  does, at its time limit and when it is cancelled, whatever the entrypoint
  started; a cancelled ``kubectl`` call must not leave ``kubectl`` running.
- **What is recorded when an outcome is not known.** A Kubernetes Job that
  cannot be read while it runs is not a failed Job, and a managed service whose
  stop failed still has a workload.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
import hashlib
import os
from pathlib import Path
import signal
import stat
import sys
import threading
import time
from typing import Any

import pytest

from access_control.execution_authorization import ExecutionAccessGuard
from custom_messages.contracts.execution_v1 import (
    ArtifactKind,
    ArtifactReferenceV1,
    ArtifactStorageBackend,
    BuildAttestationV1,
    CodeArtifactV1,
    ExecutionBackendKind,
    ExecutionLanguage,
    ExecutionProfileV1,
    ExecutionRevisionV1,
    ManagedServiceV1,
    OwnerScopeKind,
    OwnerScopeV1,
    ResourceLimitsV1,
    RunAttemptV1,
    ServiceDesiredState,
    ServiceKind,
    ServiceObservedState,
    ServiceRestartPolicy,
)
from runtime_hosting import execution_adapters
from runtime_hosting.artifacts import FilesystemArtifactStore
from runtime_hosting.builds import BuildPolicyError, DeterministicBuilder, OpenShellRustBuilder
from runtime_hosting.execution_adapters import (
    BatchExecutionResult,
    ExecutionAdapterError,
    LocalBatchExecutionAdapter,
)
from runtime_hosting.kubernetes import (
    KubectlJobClient,
    KubernetesBatchExecutionAdapter,
    KubernetesJobRenderer,
    KubernetesJobState,
    KubernetesOutcomeUnknown,
)
from runtime_hosting.profiles import ExecutionProfileRegistry
from runtime_hosting.services import ManagedServiceReconciler, ServiceBackendObservation
from storage.execution_control_repository import SqliteExecutionControlRepository
from ua_kernel.artifact_locks import ArtifactIntegrityError

_SHA_A = "a" * 64
_SHA_B = "b" * 64
_TEAM = "team_alpha"
# Longer than any test waits; a process still alive after its test is killed there.
_LONG_SLEEP_SECONDS = 60


def _owner() -> OwnerScopeV1:
    return OwnerScopeV1(scope_kind=OwnerScopeKind.TEAM, owner_id=_TEAM, team_id=_TEAM)


def _is_running(pid: int) -> bool:
    """Whether ``pid`` is a live process (a zombie waiting to be reaped has ended)."""

    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    try:
        state = Path(f"/proc/{pid}/stat").read_text(encoding="ascii").rsplit(")", 1)[1].split()[0]
    except (OSError, IndexError):
        return False
    return state != "Z"


async def _ended_within(pid: int, seconds: float) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if not _is_running(pid):
            return True
        await asyncio.sleep(0.05)
    return not _is_running(pid)


def _kill_quietly(pid: int | None, *, group: bool = False) -> None:
    if pid is None:
        return
    try:
        if group:
            os.killpg(pid, signal.SIGKILL)
        else:
            os.kill(pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


async def _kill_pid_written_to(path: Path) -> None:
    """Kill the process whose id a test script wrote to ``path``, if it wrote one.

    Then give the event loop a moment to see the pipes that process held close,
    so asyncio closes the run's transport before the test's loop is closed.
    """

    try:
        text = path.read_text(encoding="ascii").strip()
    except OSError:
        return
    if text:
        _kill_quietly(int(text))
        await asyncio.sleep(0.1)


async def _read_pid(path: Path, *, seconds: float = 10.0) -> int:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        try:
            text = path.read_text(encoding="ascii").strip()
        except OSError:
            text = ""
        if text:
            return int(text)
        await asyncio.sleep(0.05)
    raise AssertionError(f"No process id was written to {path}.")


# -- artifacts: a run folder swapped for a link ----------------------------------------


def test_artifact_is_written_into_the_run_folder_that_was_opened_not_through_a_link_swapped_in(
    tmp_path: Path,
) -> None:
    run_folder = tmp_path / "workspaces" / "agents" / "execution" / "exec_run_1.abc"
    run_folder.mkdir(parents=True)
    outside = tmp_path / "outside-the-workspace"
    outside.mkdir()
    moved_away = tmp_path / "workspaces" / "agents" / "moved-away"

    class SwappingStore(FilesystemArtifactStore):
        """The agent's part: it swaps the run folder for a link while the artifact is read."""

        def read_verified(self, reference: ArtifactReferenceV1) -> bytes:
            payload = super().read_verified(reference)
            run_folder.rename(moved_away)
            run_folder.symlink_to(outside, target_is_directory=True)
            return payload

    store = SwappingStore(tmp_path / "artifacts")
    reference = store.put_bytes(
        kind=ArtifactKind.BUILD,
        payload=b"print('approved code')\n",
        media_type="application/vnd.ua.python-source",
    )

    store.materialize_verified(
        reference, destination_dir=run_folder, filename="sitecustomize.py", executable=True
    )

    assert list(outside.iterdir()) == []
    written = moved_away / "sitecustomize.py"
    assert written.read_bytes() == b"print('approved code')\n"
    assert stat.S_IMODE(written.stat().st_mode) == 0o500
    assert [entry.name for entry in moved_away.iterdir()] == ["sitecustomize.py"]


def test_artifact_is_not_written_through_a_run_folder_that_is_a_link(tmp_path: Path) -> None:
    store = FilesystemArtifactStore(tmp_path / "artifacts")
    reference = store.put_bytes(
        kind=ArtifactKind.BUILD,
        payload=b"print('approved code')\n",
        media_type="application/vnd.ua.python-source",
    )
    outside = tmp_path / "outside-the-workspace"
    outside.mkdir()
    runs = tmp_path / "workspaces" / "agents" / "execution"
    runs.mkdir(parents=True)
    run_folder = runs / "exec_run_1.abc"
    run_folder.symlink_to(outside, target_is_directory=True)

    with pytest.raises(ArtifactIntegrityError, match="link"):
        store.materialize_verified(reference, destination_dir=run_folder, filename="main.py")

    assert list(outside.iterdir()) == []


# -- builds: the Rust build folder ---------------------------------------------------------


def _rust_profile() -> ExecutionProfileV1:
    return ExecutionProfileV1.build(
        profile_id="rust.openshell.audit",
        language=ExecutionLanguage.RUST,
        backend=ExecutionBackendKind.OPENSHELL,
        runtime_executable="program",
        builder_executable="/usr/bin/rustc",
        toolchain_identity="rustc-test",
        openshell_sandbox_name="rust-builder",
        limits=ResourceLimitsV1(wall_time_seconds=10),
    )


def _fake_openshell(tmp_path: Path, workspace: Path, *, after_build: str) -> Path:
    """A stand-in for ``openshell sandbox exec``: it "compiles", then runs ``after_build``.

    ``$out`` is the host path of the program the real builder would have written
    (the sandbox sees the workspace at ``/workspace``).
    """

    script = tmp_path / "openshell"
    script.write_text(
        "#!/bin/sh\n"
        'sandbox_out=""\n'
        'while [ $# -gt 0 ]; do if [ "$1" = "-o" ]; then sandbox_out="$2"; fi; shift; done\n'
        f'out="{workspace}${{sandbox_out#/workspace}}"\n'
        f"{after_build}\n",
        encoding="utf-8",
    )
    script.chmod(0o755)
    return script


def _rust_builder(tmp_path: Path, *, after_build: str, **settings: Any) -> OpenShellRustBuilder:
    workspace = tmp_path / "workspaces"
    build_root = workspace / "agents" / "execution" / "rust-builds"
    build_root.mkdir(parents=True)
    return OpenShellRustBuilder(
        host_workspace_root=workspace,
        build_root=build_root,
        openshell_executable=str(_fake_openshell(tmp_path, workspace, after_build=after_build)),
        **settings,
    )


def test_rust_builder_does_not_return_a_host_file_reached_through_a_link(tmp_path: Path) -> None:
    host_file = tmp_path / "host-only.txt"
    host_file.write_text("NOT FOR AGENTS\n", encoding="utf-8")
    builder = _rust_builder(tmp_path, after_build=f'ln -sf "{host_file}" "$out"')

    with pytest.raises(BuildPolicyError, match="not a regular file"):
        builder.build(source=b"fn main() {}\n", source_name="main.rs", profile=_rust_profile())


def test_rust_builder_refuses_output_larger_than_its_limit(tmp_path: Path) -> None:
    builder = _rust_builder(
        tmp_path,
        after_build='head -c 4096 /dev/zero > "$out"',
        maximum_output_bytes=1024,
    )

    with pytest.raises(BuildPolicyError, match="larger than 1024 bytes"):
        builder.build(source=b"fn main() {}\n", source_name="main.rs", profile=_rust_profile())


def test_rust_builder_refuses_a_pipe_planted_as_its_source_instead_of_waiting_on_it(
    tmp_path: Path,
) -> None:
    source = b"fn main() {}\n"
    builder = _rust_builder(tmp_path, after_build='printf compiled > "$out"')
    build_folder = builder.build_root / hashlib.sha256(source).hexdigest()
    build_folder.mkdir()
    planted = build_folder / "main.rs"
    os.mkfifo(planted)
    outcome: dict[str, BaseException] = {}

    def build() -> None:
        try:
            builder.build(source=source, source_name="main.rs", profile=_rust_profile())
        except BaseException as exc:  # the assertions below look at what was raised
            outcome["error"] = exc

    thread = threading.Thread(target=build, daemon=True)
    thread.start()
    thread.join(timeout=5)
    waited_on_the_pipe = thread.is_alive()
    if waited_on_the_pipe:
        # Let the blocked reader go, so the thread ends before the test does.
        os.close(os.open(planted, os.O_WRONLY | os.O_NONBLOCK))
        thread.join(timeout=5)

    assert not waited_on_the_pipe, "The build waited to read a pipe an agent can plant."
    assert isinstance(outcome.get("error"), BuildPolicyError)
    assert "inconsistent" in str(outcome["error"])


# -- execution adapters: what a local run leaves behind --------------------------------------


def _local_profile(*, wall_time_seconds: int = 20) -> ExecutionProfileV1:
    return ExecutionProfileV1.build(
        profile_id="python.local.audit",
        language=ExecutionLanguage.PYTHON,
        backend=ExecutionBackendKind.LOCAL,
        runtime_executable=sys.executable,
        toolchain_identity=f"cpython-{sys.version_info.major}.{sys.version_info.minor}",
        allow_controller_host_execution=True,
        network_enabled=True,
        limits=ResourceLimitsV1(
            wall_time_seconds=wall_time_seconds,
            cpu_time_seconds=10,
            memory_bytes=536_870_912,
            process_count=64,
            writable_bytes=16_777_216,
            artifact_bytes=1_048_576,
        ),
    )


def _local_run(
    tmp_path: Path, *, source: str, wall_time_seconds: int = 20
) -> tuple[LocalBatchExecutionAdapter, dict[str, Any]]:
    store = FilesystemArtifactStore(tmp_path / "artifacts")
    profile = _local_profile(wall_time_seconds=wall_time_seconds)
    code = CodeArtifactV1(
        owner=_owner(),
        language=ExecutionLanguage.PYTHON,
        source=store.put_bytes(
            kind=ArtifactKind.SOURCE, payload=source.encode("utf-8"), media_type="text/x-python"
        ),
        source_name="main.py",
    )
    build = DeterministicBuilder(store, "builder:test").build(code=code, profile=profile)
    revision = ExecutionRevisionV1.build_revision(
        owner=code.owner,
        language=code.language,
        build=build,
        profile_id=profile.profile_id,
        profile_digest=profile.profile_digest,
        entrypoint=build.entrypoint,
    )
    attempt = RunAttemptV1(
        occurrence_id="audit:1",
        job_id="audit",
        owner=_owner(),
        revision_id=revision.revision_id,
        revision_digest=revision.revision_digest,
        job_generation=1,
        scheduled_for_utc=datetime.now(timezone.utc),
    )
    adapter = LocalBatchExecutionAdapter(store, tmp_path / "runs")
    return adapter, {"profile": profile, "revision": revision, "attempt": attempt}


async def _run_script(
    tmp_path: Path, script: str, *, wall_time_seconds: int = 20
) -> BatchExecutionResult:
    """Run ``script`` through the adapter's process handling, as a run's entrypoint.

    Without the per-user process limit of a local run (``RLIMIT_NPROC`` counts
    every process of the user on the machine, so whether a run may start a child
    at all depends on where the test runs). The process handling is the same
    either way; the OpenShell adapter runs it without the limits too.
    """

    adapter = LocalBatchExecutionAdapter(
        FilesystemArtifactStore(tmp_path / "artifacts"), tmp_path / "runs"
    )
    return await adapter._execute_process(
        argv=(sys.executable, "-c", script),
        cwd=tmp_path,
        env={"PATH": os.environ.get("PATH", os.defpath)},
        profile=_local_profile(wall_time_seconds=wall_time_seconds),
        output_callback=None,
        started_callback=None,
        enforce_resource_limits=False,
    )


@pytest.mark.asyncio
async def test_local_run_ends_with_its_entrypoint_and_stops_the_child_it_left_running(
    tmp_path: Path,
) -> None:
    child_pid_file = tmp_path / "child.pid"
    script = (
        "import subprocess\n"
        # The child inherits the run's output pipes and stays in its process group.
        f"child = subprocess.Popen(['sleep', '{_LONG_SLEEP_SECONDS}'])\n"
        f"open({str(child_pid_file)!r}, 'w').write(str(child.pid))\n"
        "print('entrypoint done', flush=True)\n"
    )
    try:
        result = await asyncio.wait_for(_run_script(tmp_path, script), timeout=15)
        child_pid = int(child_pid_file.read_text(encoding="ascii"))

        assert result.exit_code == 0
        assert not result.timed_out
        assert "entrypoint done" in result.stdout_preview
        assert await _ended_within(child_pid, 5), "A process the run started outlived the run."
    finally:
        await _kill_pid_written_to(child_pid_file)


def _script_with_a_child_outside_the_process_group(child_pid_file: Path, *, then: str) -> str:
    """An entrypoint whose child keeps the run's output pipes open from a session of its own.

    ``_kill_leftover_group`` cannot reach such a child, so nothing closes the pipes.
    """

    return (
        "import subprocess, time\n"
        f"child = subprocess.Popen(['sleep', '{_LONG_SLEEP_SECONDS}'], start_new_session=True)\n"
        f"open({str(child_pid_file)!r}, 'w').write(str(child.pid))\n"
        f"{then}\n"
    )


@pytest.mark.asyncio
async def test_local_run_ends_with_its_entrypoint_when_a_process_outside_its_group_holds_its_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(execution_adapters, "OUTPUT_DRAIN_GRACE_SECONDS", 0.5, raising=False)
    child_pid_file = tmp_path / "child.pid"
    script = _script_with_a_child_outside_the_process_group(
        child_pid_file, then="print('entrypoint done', flush=True)"
    )
    try:
        result = await asyncio.wait_for(_run_script(tmp_path, script), timeout=15)

        assert result.exit_code == 0
        assert not result.timed_out
        assert "entrypoint done" in result.stdout_preview
    finally:
        await _kill_pid_written_to(child_pid_file)


@pytest.mark.asyncio
async def test_local_run_ends_at_its_time_limit_when_a_process_outside_its_group_holds_its_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(execution_adapters, "OUTPUT_DRAIN_GRACE_SECONDS", 0.5, raising=False)
    child_pid_file = tmp_path / "child.pid"
    script = _script_with_a_child_outside_the_process_group(
        child_pid_file, then=f"time.sleep({_LONG_SLEEP_SECONDS})"
    )
    try:
        result = await asyncio.wait_for(
            _run_script(tmp_path, script, wall_time_seconds=2), timeout=20
        )

        assert result.timed_out
    finally:
        await _kill_pid_written_to(child_pid_file)


@pytest.mark.asyncio
async def test_cancelling_a_local_run_ends_it_when_a_process_outside_its_group_holds_its_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(execution_adapters, "OUTPUT_DRAIN_GRACE_SECONDS", 0.5, raising=False)
    child_pid_file = tmp_path / "child.pid"
    script = _script_with_a_child_outside_the_process_group(
        child_pid_file, then=f"time.sleep({_LONG_SLEEP_SECONDS})"
    )
    # The runner cancels the adapter when a run's lease is lost, then waits for it.
    task = asyncio.create_task(_run_script(tmp_path, script))
    try:
        await _read_pid(child_pid_file)
        task.cancel()
        _done, still_running = await asyncio.wait({task}, timeout=15)

        assert not still_running, "The cancelled run never ended."
        assert task.cancelled()
    finally:
        task.cancel()
        await _kill_pid_written_to(child_pid_file)


@pytest.mark.asyncio
async def test_local_run_is_stopped_when_cancelled_while_its_start_is_being_recorded(
    tmp_path: Path,
) -> None:
    adapter, run = _local_run(
        tmp_path, source=f"import time\ntime.sleep({_LONG_SLEEP_SECONDS})\n"
    )
    started: dict[str, int] = {}

    async def slow_start_record(workload_id: str, _uid: str | None, _digest: str | None) -> None:
        started["pid"] = int(workload_id)
        await asyncio.sleep(_LONG_SLEEP_SECONDS)  # storage that is slow to answer

    task = asyncio.create_task(adapter.execute(**run, started_callback=slow_start_record))
    try:
        deadline = time.monotonic() + 15
        while "pid" not in started and time.monotonic() < deadline:
            await asyncio.sleep(0.05)
        assert "pid" in started, "The run did not start."

        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

        assert task.cancelled()
        assert await _ended_within(started["pid"], 5), "The cancelled run's process kept running."
    finally:
        task.cancel()
        _kill_quietly(started.get("pid"), group=True)


# -- kubernetes ------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_cancelled_kubectl_call_does_not_leave_kubectl_running(tmp_path: Path) -> None:
    pid_file = tmp_path / "kubectl.pid"
    kubectl = tmp_path / "kubectl"
    kubectl.write_text(
        f"#!/bin/sh\necho $$ > {pid_file}\nexec sleep {_LONG_SLEEP_SECONDS}\n", encoding="utf-8"
    )
    kubectl.chmod(0o755)
    client = KubectlJobClient(executable=str(kubectl))
    pid: int | None = None

    task = asyncio.create_task(client.get_job(namespace="ua-execution", name="ua-job"))
    try:
        pid = await _read_pid(pid_file)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

        assert task.cancelled()
        assert await _ended_within(pid, 5), "kubectl kept running after its caller was cancelled."
    finally:
        task.cancel()
        _kill_quietly(pid)


@pytest.mark.asyncio
async def test_kubectl_call_returns_at_its_time_limit_while_kubectl_is_still_writing(
    tmp_path: Path,
) -> None:
    pid_file = tmp_path / "kubectl.pid"
    kubectl = tmp_path / "kubectl"
    # A log that does not end: kubectl keeps writing when the time limit is reached.
    kubectl.write_text(f"#!/bin/sh\necho $$ > {pid_file}\nexec cat /dev/zero\n", encoding="utf-8")
    kubectl.chmod(0o755)
    client = KubectlJobClient(executable=str(kubectl), request_timeout_seconds=1)

    try:
        with pytest.raises(ExecutionAdapterError, match="timed out"):
            await asyncio.wait_for(
                client.read_logs(namespace="ua-execution", name="ua-job", maximum_bytes=1024),
                timeout=15,
            )

        assert await _ended_within(await _read_pid(pid_file), 5)
    finally:
        await _kill_pid_written_to(pid_file)


def _kubernetes_profile() -> ExecutionProfileV1:
    return ExecutionProfileV1.build(
        profile_id="python.kubernetes.audit",
        language=ExecutionLanguage.PYTHON,
        backend=ExecutionBackendKind.KUBERNETES,
        runtime_executable="/usr/local/bin/python",
        toolchain_identity="python-test",
        runtime_image=f"registry.example.test/worker@sha256:{_SHA_A}",
        artifact_fetcher_executable="/usr/local/bin/ua-artifact-fetch",
        kubernetes_artifact_pvc_name="ua-execution-artifacts",
        kubernetes_namespace="ua-execution",
        kubernetes_service_account_name="ua-worker",
        network_enabled=True,
    )


def _kubernetes_revision(profile: ExecutionProfileV1) -> ExecutionRevisionV1:
    build = BuildAttestationV1.build(
        owner=_owner(),
        source_artifact_id="exec_code_audit",
        source_sha256=_SHA_A,
        profile_id=profile.profile_id,
        profile_digest=profile.profile_digest,
        toolchain_identity=profile.toolchain_identity,
        builder_identity="builder:test",
        output=ArtifactReferenceV1(
            kind=ArtifactKind.BUILD,
            sha256=_SHA_B,
            size_bytes=10,
            media_type="application/vnd.ua.python-source",
            storage_backend=ArtifactStorageBackend.FILESYSTEM,
            storage_key=f"build/bb/{_SHA_B}",
        ),
        entrypoint="main.py",
    )
    return ExecutionRevisionV1.build_revision(
        owner=_owner(),
        language=ExecutionLanguage.PYTHON,
        build=build,
        profile_id=profile.profile_id,
        profile_digest=profile.profile_digest,
        entrypoint=build.entrypoint,
    )


class _UnreadableWhileRunningClient:
    """The Job starts, and then the API cannot be reached to see how it is doing."""

    async def create_job(self, manifest: dict[str, Any]) -> KubernetesJobState:
        metadata = manifest["metadata"]
        return KubernetesJobState(
            name=metadata["name"],
            uid="uid-1",
            spec_digest=metadata["annotations"]["universal-agents.io/spec-digest"],
            active=True,
            succeeded=False,
            failed=False,
        )

    async def get_job(self, *, namespace: str, name: str) -> KubernetesJobState | None:
        del namespace, name
        raise ExecutionAdapterError("kubectl request timed out.")

    async def read_logs(self, *, namespace: str, name: str, maximum_bytes: int) -> bytes:
        raise AssertionError("The log of a Job that is not known to have ended is not read.")


@pytest.mark.asyncio
async def test_kubernetes_job_that_cannot_be_read_while_it_runs_is_unknown_not_failed(
    tmp_path: Path,
) -> None:
    profile = _kubernetes_profile()
    revision = _kubernetes_revision(profile)
    attempt = RunAttemptV1(
        run_id="exec_run_audit",
        occurrence_id="exec_job_audit:1",
        job_id="exec_job_audit",
        owner=revision.owner,
        revision_id=revision.revision_id,
        revision_digest=revision.revision_digest,
        job_generation=1,
        scheduled_for_utc=datetime.now(timezone.utc),
        fence=1,
    )
    adapter = KubernetesBatchExecutionAdapter(
        artifact_store=FilesystemArtifactStore(tmp_path / "artifacts"),
        client=_UnreadableWhileRunningClient(),
        renderer=KubernetesJobRenderer(network_policy_enforced=True),
        poll_interval_seconds=0,
    )

    # The runner records KubernetesOutcomeUnknown as "outcome unknown" and any
    # other adapter error as "failed" (runtime_hosting.runner._run_claimed).
    with pytest.raises(KubernetesOutcomeUnknown, match="could not be read"):
        await adapter.execute(profile=profile, revision=revision, attempt=attempt)


# -- managed services ------------------------------------------------------------------------


class _StopFailsOnceBackend:
    def __init__(self) -> None:
        self.calls = 0

    async def reconcile(self, *, service: ManagedServiceV1, **_kwargs: Any) -> ServiceBackendObservation:
        del service
        self.calls += 1
        if self.calls == 1:
            raise RuntimeError("kubectl request timed out.")
        return ServiceBackendObservation(
            observed_state=ServiceObservedState.STOPPED,
            workload_id="deployment-1",
            workload_uid="uid-1",
        )


@pytest.mark.asyncio
async def test_service_whose_stop_failed_keeps_its_workload_so_the_next_pass_stops_it(
    tmp_path: Path,
) -> None:
    repository = SqliteExecutionControlRepository(str(tmp_path / "execution.db"))
    profile = _kubernetes_profile()
    revision = _kubernetes_revision(profile)
    repository.put_build_attestation(revision.build)
    repository.put_revision(revision)
    # A service an operator retired (execution-retire-old-records): it is to be
    # stopped, holds no approval, and its workload is still running.
    repository.create_managed_service(
        ManagedServiceV1(
            service_id="exec_svc_audit",
            name="Retired server",
            service_kind=ServiceKind.PROCESS,
            owner=_owner(),
            revision_id=revision.revision_id,
            revision_digest=revision.revision_digest,
            desired_state=ServiceDesiredState.STOPPED,
            restart_policy=ServiceRestartPolicy.ALWAYS,
            generation=2,
            observed_generation=1,
            observed_state=ServiceObservedState.RUNNING,
            backend_workload_id="deployment-1",
            backend_workload_uid="uid-1",
            updated_at_utc=datetime.now(timezone.utc) - timedelta(minutes=1),
        )
    )
    backend = _StopFailsOnceBackend()
    reconciler = ManagedServiceReconciler(
        repository=repository,
        profiles=ExecutionProfileRegistry((profile,)),
        authorization_guard=ExecutionAccessGuard(authorization_enabled=False),
        backends={ExecutionBackendKind.KUBERNETES.value: backend},
        team_id=_TEAM,
        reconciler_id="reconciler-audit",
    )

    failed = await reconciler.reconcile_once()

    assert failed is not None
    assert failed.observed_state is ServiceObservedState.FAILED
    assert failed.backend_workload_id == "deployment-1"
    assert failed.backend_workload_uid == "uid-1"

    stopped = await reconciler.reconcile_once()

    assert stopped is not None
    assert backend.calls == 2, "The service was reported stopped without its workload being stopped."
    assert stopped.observed_state is ServiceObservedState.STOPPED
