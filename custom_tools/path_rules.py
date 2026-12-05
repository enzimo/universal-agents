"""Pure, cycle-free path policy and folder-check rules shared by tools and the access hook.

Both the file-access enforcement layer (``custom_tools.path_policy`` and
``custom_tools.file_access``) and the pre-tool access planner
(``custom_agents.call_access_checks``) resolve paths and build ``FolderCheck``
values through this single module so the hook and the tools can never disagree
about relative-path bases, readable skill folders, protected control areas,
sensitive names, read-only data folders, or normalized ``FolderCheck`` targets.

This module intentionally has zero imports from ``custom_agents`` so the
production runtime import graph remains acyclic.
"""

from __future__ import annotations

import os
import threading
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

from access_control.data_folders import DataFolderRegistry, protected_locations
from access_control.decisions import FolderCheck
from access_control.folders import DataFolder, FolderIdError, FolderRoots, folder_chain
from access_control.sensitive_paths import sensitive_reason
from custom_messages.contracts.access_v2 import AccessLevel
from custom_tools.runtime_context import get_agent_ref
from runtime_settings.instance_layout import USERS_DIRNAME, InstanceLayout, WorkspaceScope
from storage.access_repository import AccessRepository
from storage.config import StorageSettings

WORKSPACE_PATH_DENIED = "workspace_path_denied"
PERSON_WORKSPACE_DENIED = "person_workspace_denied"
PROTECTED_RUNTIME_CONTROL_DENIED = "protected_runtime_control_denied"
SENSITIVE_PATH_DENIED = "sensitive_path_denied"
TEAM_SKILL_READ_ONLY = "team_skill_read_only"
DATA_FOLDER_READ_ONLY = "data_folder_read_only"


class PathPolicyError(PermissionError):
    """A local filesystem-policy denial that is independent of Cedar authority."""

    def __init__(self, message: str, *, reason_code: str) -> None:
        super().__init__(message)
        self.reason_code = reason_code


def _env_path(*names: str) -> str:
    for name in names:
        value = str(os.getenv(name) or "").strip()
        if value:
            return value
    return ""


def workspaces_root(agent: Any = None) -> Path:
    """``<instance_root>/workspaces`` for this runtime."""

    agent = agent if agent is not None else get_agent_ref()
    raw = str(getattr(agent, "workspace_dir", "") or "").strip() or _env_path(
        "AGENT_WORKSPACE_DIR", "WORKSPACE_DIR"
    )
    return Path(raw or os.getcwd()).expanduser().resolve()


def current_instance_layout(agent: Any = None) -> InstanceLayout | None:
    """The instance layout the current agent works inside, if any.

    Returned only when the agent's working area really is that layout's
    ``workspaces/``. An embedded or test agent whose working folder is
    something else runs outside an instance layout: only the task-folder check
    applies to it, because its root would otherwise contain its own work area.
    """

    agent = agent if agent is not None else get_agent_ref()
    raw = str(getattr(agent, "instance_root", "") or "").strip() or _env_path(
        "TEAM_INSTANCE_ROOT"
    )
    if not raw:
        return None
    layout = InstanceLayout.at(raw)
    return layout if layout.workspaces_dir == workspaces_root(agent) else None


@lru_cache(maxsize=8)
def _access_store(storage: StorageSettings) -> AccessRepository:
    return AccessRepository(storage)


# (storage, team, protected locations) -> (access store version, folders)
_data_folder_cache: dict[tuple[Any, ...], tuple[int, tuple[DataFolder, ...]]] = {}
_data_folder_lock = threading.Lock()


def protected_agent_locations(agent: Any) -> tuple[Path, ...]:
    """Host locations that registered data folders may never hold or sit inside."""

    layout = current_instance_layout(agent)
    root = (
        layout.root
        if layout is not None
        else (
            str(getattr(agent, "instance_root", "") or "").strip()
            or _env_path("TEAM_INSTANCE_ROOT")
            or None
        )
    )
    return protected_locations(
        root,
        instance_config=_env_path("TEAM_INSTANCE_CONFIG") or None,
        broker_credentials=_env_path("SECURE_TOOL_BROKER_CREDENTIALS_DIR") or None,
    )


def configured_data_folders(agent: Any = None) -> tuple[DataFolder, ...]:
    """The team's registered data folders, read from the access store (decision D16).

    Registration refuses a folder that holds or sits inside the instance, its
    configuration or the broker's credentials; the same rule is applied again
    here, where the process knows those locations, and a folder that breaks
    it is left out and logged, never used. The list is kept until the access
    store's version changes, so a newly registered folder is seen on the next
    use without a restart.
    """

    agent = agent if agent is not None else get_agent_ref()
    storage = getattr(getattr(agent, "task_manager", None), "storage_settings", None)
    team_id = str(getattr(agent, "team_id", "") or "")
    if storage is None or not team_id:
        return ()
    store = _access_store(storage)
    protected = protected_agent_locations(agent)
    key = (storage, team_id, protected)
    version = store.version(team_id)
    with _data_folder_lock:
        cached = _data_folder_cache.get(key)
        if cached is not None and cached[0] == version:
            return cached[1]
    folders = DataFolderRegistry(store, team_id).usable(protected)
    with _data_folder_lock:
        _data_folder_cache[key] = (version, folders)
    return folders


def resolve_in_scope(path: str | Path, scope: WorkspaceScope) -> Path:
    """Resolve ``path`` against ``scope.home`` (following links once)."""

    candidate = Path(str(path)).expanduser()
    if not candidate.is_absolute():
        candidate = scope.home / candidate
    return candidate.resolve()


def configured_control_paths() -> set[Path]:
    """The operator's instance configuration file, which may sit outside the root."""

    instance_config = str(os.getenv("TEAM_INSTANCE_CONFIG") or "").strip()
    if not instance_config:
        return set()
    return {Path(instance_config).expanduser().resolve()}


def is_same_or_child(path: Path, parent: Path) -> bool:
    return path == parent or parent in path.parents


def _instance_private_kind(layout: InstanceLayout, resolved: Path) -> str:
    if is_same_or_child(resolved, layout.control_dir):
        return "control_file"
    if is_same_or_child(resolved, layout.dbs_dir):
        return "managed_runtime_database"
    if is_same_or_child(resolved, layout.state_dir):
        return "runtime_record"
    return "instance_private"


def protected_runtime_control_kind_in_scope(
    path: str | Path,
    *,
    scope: WorkspaceScope,
    layout: InstanceLayout | None,
) -> str | None:
    """Why a path is closed to agent tools regardless of workspace settings."""

    resolved = resolve_in_scope(path, scope)
    if layout is not None and layout.agent_readable_skill_dir_of(resolved) is not None:
        return None
    if layout is not None and layout.is_instance_private(resolved):
        return _instance_private_kind(layout, resolved)
    for configured in configured_control_paths():
        if is_same_or_child(resolved, configured) or configured in resolved.parents:
            return "runtime_control_file"
    return None


def _protected_message(kind: str, resolved: Path) -> str:
    if kind == "managed_runtime_database":
        return (
            f"The runtime databases cannot be opened through agent tools: {resolved}. "
            "Use the task, conversation, memory, and access tools, which apply "
            "per-person access checks."
        )
    if kind == "control_file":
        return (
            f"Team control files cannot be opened through generic tools: {resolved}. "
            "Read them through get_runtime_configuration_context, get_team_composition "
            "and get_available_agent_types; change them through plan_runtime_setting_change, "
            "the team composition tools, and reviewed agent or skill installation."
        )
    return (
        f"This runtime area is closed to agent tools: {resolved}. Agents work in "
        "their person's folder and the shared team/ and agents/ folders."
    )


def in_other_persons_folder(resolved: Path, scope: WorkspaceScope) -> bool:
    """Whether a real path is inside a person's folder other than the task person's own."""

    users_dir = scope.workspaces_dir / USERS_DIRNAME
    if not is_same_or_child(resolved, users_dir) or resolved == users_dir:
        return False
    return not (scope.person_id is not None and is_same_or_child(resolved, scope.home))


def _check_other_person(resolved: Path, scope: WorkspaceScope, *, shares_decided: bool) -> bool:
    users_dir = scope.workspaces_dir / USERS_DIRNAME
    if resolved == users_dir:
        raise PathPolicyError(
            f"The folder that holds everyone's personal folders is not open to agents: {resolved}.",
            reason_code=PERSON_WORKSPACE_DENIED,
        )
    if not in_other_persons_folder(resolved, scope):
        return False
    if shares_decided:
        return True
    raise PathPolicyError(
        f"Another person's folder is private: {resolved}. Use this person's folder "
        f"({scope.home}) or the shared team/ and agents/ folders.",
        reason_code=PERSON_WORKSPACE_DENIED,
    )


def _check_sensitive(resolved: Path) -> None:
    reason = sensitive_reason(resolved)
    if reason:
        raise PathPolicyError(f"Sensitive {reason} is blocked: {resolved}", reason_code=SENSITIVE_PATH_DENIED)


def _check_readable_skill_path(resolved: Path, *, for_write: bool) -> Path:
    if for_write:
        raise PathPolicyError(
            f"Team skills are read-only: {resolved}. Write a draft skill folder in "
            "this task's folders and ask TeamArchitect to propose it with "
            "plan_team_skill_change; the person reviews every skill change.",
            reason_code=TEAM_SKILL_READ_ONLY,
        )
    _check_sensitive(resolved)
    return resolved


def data_folder_of_in_folders(resolved: Path, data_folders: Sequence[DataFolder]) -> DataFolder | None:
    """The registered data folder holding the real path ``resolved``, if any."""

    for folder in data_folders:
        root = Path(os.path.realpath(folder.path))
        if is_same_or_child(resolved, root):
            return folder
    return None


def ensure_allowed_path_in_scope(
    path: str | Path,
    *,
    scope: WorkspaceScope,
    layout: InstanceLayout | None,
    data_folders: Sequence[DataFolder],
    for_write: bool = False,
    shares_decided: bool = False,
) -> Path:
    """Resolve ``path`` against ``scope`` and ``layout``, or raise ``PathPolicyError``."""

    resolved = resolve_in_scope(path, scope)
    if layout is not None and layout.agent_readable_skill_dir_of(resolved) is not None:
        return _check_readable_skill_path(resolved, for_write=for_write)
    kind = protected_runtime_control_kind_in_scope(resolved, scope=scope, layout=layout)
    if kind:
        raise PathPolicyError(
            _protected_message(kind, resolved),
            reason_code=PROTECTED_RUNTIME_CONTROL_DENIED,
        )
    shared_candidate = _check_other_person(resolved, scope, shares_decided=shares_decided)
    if not shared_candidate and not scope.contains(resolved):
        data = data_folder_of_in_folders(resolved, data_folders)
        if data is None:
            raise PathPolicyError(
                f"Path is outside this task's folders: {resolved}. Use {scope.home}, the shared "
                "team/ and agents/ folders, or a data folder the operator registered.",
                reason_code=WORKSPACE_PATH_DENIED,
            )
        if for_write and not data.writable:
            raise PathPolicyError(
                f"The data folder {data.name} is read-only: {resolved}.",
                reason_code=DATA_FOLDER_READ_ONLY,
            )
    _check_sensitive(resolved)
    return resolved


def collect_folder_checks(
    items: Sequence[tuple[Path, bool, bool | None]],
    *,
    scope: WorkspaceScope,
    data_folders: tuple[DataFolder, ...],
) -> tuple[list[FolderCheck], list[Path]]:
    """Convert already-allowed real paths into ``FolderCheck`` values.

    Sets ``hand_on_for_task=True`` so hook-planned checks and ``file_access`` /
    ``folder_access`` checks produce identical ``FolderCheck`` instances.
    Folder-id syntax validation stays in ``folder_access`` (when authorization
    is on) and ``plan_folder_checks``, so authorization-off callers keep their
    own filename validation errors (such as backslashes in workspace links).
    """

    roots = FolderRoots(Path(os.path.realpath(scope.workspaces_dir)), data_folders)
    checks: list[FolderCheck] = []
    checked_paths: list[Path] = []
    for real, for_write, is_file in items:
        target_id = roots.folder_id_of(real)
        if target_id is None:
            continue
        resolved_is_file = (not os.path.isdir(real)) if is_file is None else is_file
        checks.append(
            FolderCheck(
                target_id=target_id,
                is_file=resolved_is_file,
                level=AccessLevel.WRITE if for_write else AccessLevel.READ,
                hand_on_for_task=True,
            )
        )
        checked_paths.append(real)
    return checks, checked_paths


def plan_folder_checks(
    raw_items: Sequence[tuple[str | Path, bool, bool | None]],
    *,
    scope: WorkspaceScope,
    layout: InstanceLayout | None,
    data_folders: tuple[DataFolder, ...],
    shares_decided: bool = True,
) -> tuple[FolderCheck, ...]:
    """Resolve all ``raw_items`` with path policy first, then build normalized ``FolderCheck`` values.

    Returns ``()`` if any item fails local path policy, OS/path validation
    (such as a NUL byte), or folder-id syntax validation (such as a backslash),
    matching ``file_access.move_file`` and ``file_access.check_readable_paths``
    so an invalid sibling path never triggers an early access decision or
    wastes another path's one-time grant.
    """

    if not raw_items:
        return ()
    resolved_items: list[tuple[Path, bool, bool | None]] = []
    for raw, for_write, is_file in raw_items:
        try:
            real = ensure_allowed_path_in_scope(
                raw,
                scope=scope,
                layout=layout,
                data_folders=data_folders,
                for_write=for_write,
                shares_decided=shares_decided,
            )
        except (PathPolicyError, OSError, ValueError):
            return ()
        resolved_items.append((real, for_write, is_file))
    checks, _paths = collect_folder_checks(resolved_items, scope=scope, data_folders=data_folders)
    normalized: list[FolderCheck] = []
    for check in checks:
        try:
            target_id = folder_chain(check.target_id)[0]
        except FolderIdError:
            return ()
        normalized.append(
            FolderCheck(
                target_id=target_id,
                is_file=check.is_file,
                level=check.level,
                hand_on_for_task=check.hand_on_for_task,
            )
        )
    return tuple(normalized)


__all__ = [
    "DATA_FOLDER_READ_ONLY",
    "PERSON_WORKSPACE_DENIED",
    "PROTECTED_RUNTIME_CONTROL_DENIED",
    "PathPolicyError",
    "SENSITIVE_PATH_DENIED",
    "TEAM_SKILL_READ_ONLY",
    "WORKSPACE_PATH_DENIED",
    "collect_folder_checks",
    "configured_control_paths",
    "configured_data_folders",
    "current_instance_layout",
    "data_folder_of_in_folders",
    "ensure_allowed_path_in_scope",
    "in_other_persons_folder",
    "is_same_or_child",
    "plan_folder_checks",
    "protected_agent_locations",
    "protected_runtime_control_kind_in_scope",
    "resolve_in_scope",
    "workspaces_root",
]
