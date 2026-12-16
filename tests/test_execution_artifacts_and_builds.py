from __future__ import annotations

from pathlib import Path

import pytest

from ua_kernel.artifact_locks import ArtifactIntegrityError
from runtime_hosting.artifacts import FilesystemArtifactStore
from runtime_hosting.builds import (
    BuildPolicyError,
    DeterministicBuilder,
)
from custom_messages.contracts.execution_v1 import (
    ArtifactKind,
    CodeArtifactV1,
    ExecutionBackendKind,
    ExecutionLanguage,
    ExecutionProfileV1,
    OwnerScopeKind,
    OwnerScopeV1,
)


def _owner() -> OwnerScopeV1:
    return OwnerScopeV1(scope_kind=OwnerScopeKind.TEAM, owner_id="team_alpha", team_id="team_alpha")


def _profile(
    *,
    language: ExecutionLanguage = ExecutionLanguage.PYTHON,
    backend: ExecutionBackendKind = ExecutionBackendKind.LOCAL,
) -> ExecutionProfileV1:
    return ExecutionProfileV1.build(
        profile_id=f"{language.value}.{backend.value}.restricted",
        language=language,
        backend=backend,
        runtime_executable="python3" if language == ExecutionLanguage.PYTHON else "program",
        builder_executable="/usr/bin/rustc" if language == ExecutionLanguage.RUST else None,
        toolchain_identity="test-toolchain",
        openshell_sandbox_name="rust-builder" if backend == ExecutionBackendKind.OPENSHELL else None,
    )


def _code(
    store: FilesystemArtifactStore,
    *,
    language: ExecutionLanguage,
    source: bytes,
    source_name: str,
) -> CodeArtifactV1:
    reference = store.put_bytes(
        kind=ArtifactKind.SOURCE,
        payload=source,
        media_type="text/plain",
    )
    return CodeArtifactV1(
        owner=_owner(),
        language=language,
        source=reference,
        source_name=source_name,
    )


def test_filesystem_store_rejects_tampering_and_noncanonical_keys(tmp_path: Path) -> None:
    store = FilesystemArtifactStore(tmp_path / "artifacts")
    reference = store.put_bytes(
        kind=ArtifactKind.RESULT,
        payload=b"original",
        media_type="application/octet-stream",
    )
    object_path = store.root / reference.storage_key
    object_path.chmod(0o640)
    object_path.write_bytes(b"tampered")

    with pytest.raises(ArtifactIntegrityError, match="digest"):
        store.read_verified(reference.model_copy(update={"size_bytes": len(b"tampered")}))
    with pytest.raises(ArtifactIntegrityError, match="not canonical"):
        store.read_verified(reference.model_copy(update={"storage_key": "../outside"}))


def test_filesystem_store_rejects_symlink_input(tmp_path: Path) -> None:
    store = FilesystemArtifactStore(tmp_path / "artifacts")
    source = tmp_path / "source.py"
    source.write_text("print('ok')\n", encoding="utf-8")
    link = tmp_path / "link.py"
    link.symlink_to(source)

    with pytest.raises(ValueError, match="regular file"):
        store.put_file(kind=ArtifactKind.SOURCE, source=link, media_type="text/x-python")


def test_rust_builder_fails_closed_on_controller_host(tmp_path: Path) -> None:
    store = FilesystemArtifactStore(tmp_path / "artifacts")
    code = _code(
        store,
        language=ExecutionLanguage.RUST,
        source=b"fn main() {}\n",
        source_name="main.rs",
    )

    with pytest.raises(BuildPolicyError, match="cannot run on the controller host"):
        DeterministicBuilder(store, "builder:test").build(
            code=code,
            profile=_profile(language=ExecutionLanguage.RUST),
        )
