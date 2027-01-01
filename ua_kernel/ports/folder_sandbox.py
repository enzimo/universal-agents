"""Cross-layer folder-policy and sandbox/file-access ports owned by ``custom_tools`` (P18, P19, DP7s).

All Landlock/OpenShell sandbox execution, locks, and symlink-safe file opens stay
in ``custom_tools/{path_rules,path_policy,file_access,code_sandbox,openshell_sandboxes}.py``
(A4). Only the pure ``PathPolicyError`` exception and narrow DP7s Protocols live here.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol

from ua_kernel.instance_layout import InstanceLayout, WorkspaceScope
from ua_kernel.ports.sandbox import SandboxedCommandProtocol


class PathPolicyError(PermissionError):
    """A local filesystem-policy denial that is independent of Cedar authority."""

    def __init__(self, message: str, *, reason_code: str) -> None:
        super().__init__(message)
        self.reason_code = reason_code


class PlannedFolderChecksView(Protocol):
    """Structural view of ``access_control.decisions.PlannedFolderChecks`` returned across ``FolderPolicyPort`` (C40)."""

    @property
    def checks(self) -> tuple[Any, ...]: ...

    @property
    def invalid_reason(self) -> str | None: ...

    @property
    def invalid_reason_code(self) -> str | None: ...


class FolderPolicyPort(Protocol):
    """Workspace folder-resolution and folder-check planning port owned by ``custom_tools.path_rules`` (P18, DP7s)."""

    def workspaces_root(self, agent: Any = None) -> Path: ...

    def configured_data_folders(self, agent: Any = None) -> tuple[Any, ...]: ...

    def lazy_data_folders(self, agent: Any = None) -> Callable[[], tuple[Any, ...]]: ...

    def is_same_or_child(self, path: Path, parent: Path) -> bool: ...

    def resolve_in_scope(self, path: str | Path, scope: WorkspaceScope) -> Path: ...

    def resolve_shell_work_dir_in_scope(
        self,
        base_dir: str | Path,
        override: str | None,
        *,
        scope: WorkspaceScope,
        layout: InstanceLayout | None,
        data_folders: Any,
        shares_decided: bool = False,
    ) -> str: ...

    def validate_shell_command_path_tokens_in_scope(
        self,
        command: str,
        *,
        cwd: str,
        scope: WorkspaceScope,
        layout: InstanceLayout | None,
        data_folders: Any,
        shares_decided: bool = False,
    ) -> None: ...

    def resolve_python_env_path_in_scope(
        self,
        env_dir: Path,
        raw_path: str | None,
        *,
        default: str,
        scope: WorkspaceScope,
        layout: InstanceLayout | None,
        data_folders: Any,
        for_write: bool = False,
        shares_decided: bool = False,
    ) -> Path: ...

    def inspect_python_source_in_scope(
        self,
        source: str,
        *,
        path: str | None = None,
        base_dir: Path | None = None,
        scope: WorkspaceScope | None = None,
        layout: InstanceLayout | None = None,
    ) -> dict[str, Any]: ...

    def plan_folder_checks_detailed(
        self,
        raw_items: Sequence[tuple[str | Path, bool, bool | None]],
        *,
        scope: WorkspaceScope,
        layout: InstanceLayout | None,
        data_folders: tuple[Any, ...],
        shares_decided: bool = True,
    ) -> PlannedFolderChecksView: ...


class FileWriteResultProtocol(Protocol):
    """Location view returned by ``SandboxWorkspaceIOPort.file_write_bytes``."""

    @property
    def path(self) -> Path: ...


class SandboxWorkspaceIOPort(Protocol):
    """Path-policy, symlink-safe file I/O, and code/OpenShell sandbox port owned by ``custom_tools`` (P19, DP7s)."""

    def ensure_allowed_path(
        self,
        path: str,
        *,
        for_write: bool = False,
        agent: Any = None,
        data_folders: Any = None,
    ) -> Path: ...

    def readable_skill_dir(self, resolved: Path, agent: Any = None) -> Path | None: ...

    def file_status(self, raw: str | Path, *, agent: Any = None) -> tuple[Any, os.stat_result | None]: ...

    def file_inspect_regular(self, raw: str | Path, *, agent: Any = None, include_one_time: bool = True) -> tuple[Any, os.stat_result]: ...

    def file_read_bytes(self, raw: str | Path, *, max_bytes: int | None = None, agent: Any = None, include_one_time: bool = True) -> tuple[Any, bytes]: ...

    def file_write_bytes(
        self,
        raw: str | Path,
        data: bytes,
        *,
        create_directories: bool = True,
        agent: Any = None,
    ) -> FileWriteResultProtocol: ...

    def prepare_sandboxed_command(
        self,
        argv: tuple[str, ...],
        *,
        task_roots: Sequence[str],
        env: Mapping[str, str],
        settings_env: Mapping[str, str] | None = None,
        network: bool,
        read_only_roots: Sequence[str] = (),
        granted_read_roots: Sequence[str] = (),
        unconfined: bool = False,
        scratch_dir: str | None = None,
        block_sockets: bool = False,
    ) -> SandboxedCommandProtocol: ...

    def tool_script_sandbox_refusal(self, env: Mapping[str, str] | None = None) -> str | None: ...

    def delete_person_sandbox(
        self,
        openshell: str,
        person_id: str,
        env: Mapping[str, str],
    ) -> bool: ...


__all__ = [
    "FileWriteResultProtocol",
    "FolderPolicyPort",
    "PathPolicyError",
    "PlannedFolderChecksView",
    "SandboxWorkspaceIOPort",
]
