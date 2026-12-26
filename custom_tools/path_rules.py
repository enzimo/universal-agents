"""Cycle-free shared path policy and folder-check rules for tools and the access hook.

Both the file-access enforcement layer (``custom_tools.path_policy`` and
``custom_tools.file_access``) and the pre-tool access planner
(``custom_agents.call_access_checks``) resolve paths and build ``FolderCheck``
values through this single module so the hook and the tools can never disagree
about relative-path bases, readable skill folders, protected control areas,
sensitive names, read-only data folders, or normalized ``FolderCheck`` targets.
Note that ``configured_data_folders``, ``workspaces_root``, and
``current_instance_layout`` read the runtime environment or the access store;
path checks accept a lazy data-folder provider so in-workspace paths avoid
hitting the access store unless a path falls outside the task's scope.

This module intentionally has zero imports from ``custom_agents`` so the
production runtime import graph remains acyclic.
"""

from __future__ import annotations

import ast
import os
import re
import shlex
import threading
from collections.abc import Callable, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

from access_control.data_folders import DataFolderRegistry, protected_locations
from access_control.decisions import FolderCheck, PlannedFolderChecks
from access_control.folders import DataFolder, FolderIdError, FolderRoots, folder_chain
from access_control.sensitive_paths import SENSITIVE_PATH_DENIED, sensitive_reason
from custom_messages.contracts.access_v2 import AccessLevel
from access_control.call_arg_rules.python_env import (
    RISKY_ATTR_CALLS,
    RISKY_CALL_NAMES,
    RISKY_IMPORTS,
    SECRET_LITERAL_PATTERNS,
)
from access_control.call_arg_rules.shell import (
    SAFE_SHELL_DEVICE_PATHS,
    looks_like_shell_path_token,
    strip_redirection_prefix,
)
from custom_tools._ports import TOOLS_TURN_CONTEXT_PORT
from ua_kernel.instance_layout import USERS_DIRNAME, InstanceLayout, WorkspaceScope
from ua_kernel.ports.folder_sandbox import PathPolicyError
from storage.access_repository import AccessRepository
from storage.config import StorageSettings

WORKSPACE_PATH_DENIED = "workspace_path_denied"
PERSON_WORKSPACE_DENIED = "person_workspace_denied"
PROTECTED_RUNTIME_CONTROL_DENIED = "protected_runtime_control_denied"
TEAM_SKILL_READ_ONLY = "team_skill_read_only"
DATA_FOLDER_READ_ONLY = "data_folder_read_only"


def _env_path(*names: str) -> str:
    for name in names:
        value = str(os.getenv(name) or "").strip()
        if value:
            return value
    return ""


def workspaces_root(agent: Any = None) -> Path:
    """``<instance_root>/workspaces`` for this runtime."""

    agent = agent if agent is not None else TOOLS_TURN_CONTEXT_PORT.require().get_agent_ref()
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

    agent = agent if agent is not None else TOOLS_TURN_CONTEXT_PORT.require().get_agent_ref()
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

    agent = agent if agent is not None else TOOLS_TURN_CONTEXT_PORT.require().get_agent_ref()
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


DataFoldersProvider = Sequence[DataFolder] | Callable[[], Sequence[DataFolder]]


def _resolve_data_folders(data_folders: DataFoldersProvider) -> Sequence[DataFolder]:
    return data_folders() if callable(data_folders) else data_folders


def lazy_data_folders(agent: Any = None) -> Callable[[], tuple[DataFolder, ...]]:
    """Memoized lazy loader for ``configured_data_folders(agent)`` within one check sequence."""

    loaded: list[tuple[DataFolder, ...]] = []

    def _load() -> tuple[DataFolder, ...]:
        if not loaded:
            loaded.append(configured_data_folders(agent))
        return loaded[0]

    return _load


def ensure_allowed_path_in_scope(
    path: str | Path,
    *,
    scope: WorkspaceScope,
    layout: InstanceLayout | None,
    data_folders: DataFoldersProvider,
    for_write: bool = False,
    shares_decided: bool = False,
) -> Path:
    """Resolve ``path`` against ``scope`` and ``layout``, or raise ``PathPolicyError``.

    ``data_folders`` may be a sequence or a zero-argument callable; when given
    as a callable it is evaluated only if ``path`` falls outside the task's
    workspace scope and is not another person's folder.
    """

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
        data = data_folder_of_in_folders(resolved, _resolve_data_folders(data_folders))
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


def plan_folder_checks_detailed(
    raw_items: Sequence[tuple[str | Path, bool, bool | None]],
    *,
    scope: WorkspaceScope,
    layout: InstanceLayout | None,
    data_folders: tuple[DataFolder, ...],
    shares_decided: bool = True,
) -> PlannedFolderChecks:
    """Resolve ``raw_items`` with path policy and collect all valid normalized ``FolderCheck`` values.

    Unlike dropping the whole list on an invalid sibling, this preserves every
    valid path's ``FolderCheck`` (so Cedar refusals on another sibling still
    trigger before spending) and records the first local path-policy, OS/path,
    or folder-id validation failure so the hook refuses before spending any
    one-time grant on a call whose path will fail.
    """

    if not raw_items:
        return PlannedFolderChecks()
    resolved_items: list[tuple[Path, bool, bool | None]] = []
    invalid_reason: str | None = None
    invalid_reason_code: str | None = None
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
        except PathPolicyError as exc:
            if invalid_reason is None:
                invalid_reason = str(exc)
                invalid_reason_code = exc.reason_code
            continue
        except (OSError, ValueError) as exc:
            if invalid_reason is None:
                invalid_reason = str(exc)
            continue
        resolved_items.append((real, for_write, is_file))
    checks, _paths = collect_folder_checks(resolved_items, scope=scope, data_folders=data_folders)
    normalized: list[FolderCheck] = []
    for check in checks:
        try:
            target_id = folder_chain(check.target_id)[0]
        except FolderIdError as exc:
            if invalid_reason is None:
                invalid_reason = str(exc)
            continue
        normalized.append(
            FolderCheck(
                target_id=target_id,
                is_file=check.is_file,
                level=check.level,
                hand_on_for_task=check.hand_on_for_task,
            )
        )
    return PlannedFolderChecks(
        checks=tuple(normalized),
        invalid_reason=invalid_reason,
        invalid_reason_code=invalid_reason_code,
    )


def plan_folder_checks(
    raw_items: Sequence[tuple[str | Path, bool, bool | None]],
    *,
    scope: WorkspaceScope,
    layout: InstanceLayout | None,
    data_folders: tuple[DataFolder, ...],
    shares_decided: bool = True,
) -> tuple[FolderCheck, ...]:
    """Resolve ``raw_items`` with path policy and return all valid normalized ``FolderCheck`` values."""

    return plan_folder_checks_detailed(
        raw_items,
        scope=scope,
        layout=layout,
        data_folders=data_folders,
        shares_decided=shares_decided,
    ).checks


def _private_area_literals_in_scope(layout: InstanceLayout | None) -> list[str]:
    literals = [str(path).lower() for path in configured_control_paths()]
    if layout is not None:
        literals += [
            str(path).lower()
            for path in (
                layout.control_dir,
                layout.dbs_dir,
                layout.state_dir,
                layout.root / "runtime",
                layout.root / "auth",
                layout.root / "instance_config.yaml",
            )
        ]
    return literals


def _without_skill_dir_references_in_scope(normalized: str, layout: InstanceLayout | None) -> str:
    if layout is None:
        return normalized
    for skill_dir in layout.agent_readable_skill_dirs:
        pattern = re.escape(str(skill_dir).lower()) + r"(?!/\.\.)"
        normalized = re.sub(pattern, " ", normalized)
    return normalized


def contains_protected_runtime_control_reference_in_scope(
    value: str, *, layout: InstanceLayout | None
) -> bool:
    """Conservatively detect literal references to areas closed to agents."""

    normalized = _without_skill_dir_references_in_scope(
        str(value or "").replace("\\", "/").lower(), layout
    )
    return any(literal and literal in normalized for literal in _private_area_literals_in_scope(layout))


def _protected_runtime_control_shell_error() -> str:
    return (
        "Team control files, databases, and runtime records cannot be accessed through "
        "shell. Read them through get_runtime_configuration_context, get_team_composition "
        "and get_available_agent_types; change them through the typed runtime-settings, "
        "team composition, agent provisioning, and skill installation tools."
    )


def resolve_shell_work_dir_in_scope(
    base_dir: str | Path,
    override: str | None,
    *,
    scope: WorkspaceScope,
    layout: InstanceLayout | None,
    data_folders: DataFoldersProvider,
    shares_decided: bool = False,
) -> str:
    """Resolve and policy-check a shell working directory against ``scope``."""

    raw = str(override or "").strip()
    if not raw:
        candidate = Path(str(base_dir)).expanduser().resolve()
    else:
        candidate = Path(raw).expanduser()
        if not candidate.is_absolute():
            candidate = Path(str(base_dir)).expanduser().resolve() / candidate
    return str(
        ensure_allowed_path_in_scope(
            str(candidate),
            scope=scope,
            layout=layout,
            data_folders=data_folders,
            for_write=False,
            shares_decided=shares_decided,
        )
    )


def _tokenize_shell_command(command: str) -> list[str]:
    """Tokenize a shell command without failing open on POSIX comments or unmatched quotes."""

    try:
        return shlex.split(command, posix=True)
    except ValueError:
        pass
    try:
        return shlex.split(command, comments=True, posix=True)
    except ValueError:
        return [cleaned for raw in command.split() if (cleaned := raw.strip("'\""))]


def validate_shell_command_path_tokens_in_scope(
    command: str,
    *,
    cwd: str,
    scope: WorkspaceScope,
    layout: InstanceLayout | None,
    data_folders: DataFoldersProvider,
    shares_decided: bool = False,
) -> None:
    """Apply the shell path-token and protected-control checks shared by hook and tool."""

    tokens = _tokenize_shell_command(command)
    for token in tokens:
        if Path(token).name in {"sh", "bash", "zsh"}:
            continue
        candidate = strip_redirection_prefix(token)
        if candidate:
            candidate_path = Path(candidate).expanduser()
            if not candidate_path.is_absolute():
                candidate_path = Path(cwd).expanduser().resolve() / candidate_path
        else:
            candidate_path = None
        if (
            candidate_path is not None
            and protected_runtime_control_kind_in_scope(candidate_path, scope=scope, layout=layout) is not None
        ):
            raise PathPolicyError(
                _protected_runtime_control_shell_error(),
                reason_code=PROTECTED_RUNTIME_CONTROL_DENIED,
            )
        if not looks_like_shell_path_token(candidate):
            continue
        path = Path(candidate).expanduser()
        if path in SAFE_SHELL_DEVICE_PATHS:
            continue
        if not path.is_absolute():
            path = Path(cwd).expanduser().resolve() / path
        ensure_allowed_path_in_scope(
            str(path),
            scope=scope,
            layout=layout,
            data_folders=data_folders,
            for_write=False,
            shares_decided=shares_decided,
        )
    for index, token in enumerate(tokens[:-2]):
        if Path(token).name in {"sh", "bash", "zsh"}:
            flag = tokens[index + 1]
            if flag.startswith("-") and not flag.startswith("--") and "c" in flag[1:]:
                validate_shell_command_path_tokens_in_scope(
                    tokens[index + 2],
                    cwd=cwd,
                    scope=scope,
                    layout=layout,
                    data_folders=data_folders,
                    shares_decided=shares_decided,
                )
    if contains_protected_runtime_control_reference_in_scope(command, layout=layout):
        raise PathPolicyError(
            _protected_runtime_control_shell_error(),
            reason_code=PROTECTED_RUNTIME_CONTROL_DENIED,
        )


def resolve_python_env_path_in_scope(
    env_dir: Path,
    raw_path: str | None,
    *,
    default: str,
    scope: WorkspaceScope,
    layout: InstanceLayout | None,
    data_folders: DataFoldersProvider,
    for_write: bool = False,
    shares_decided: bool = False,
) -> Path:
    """Resolve a path inside ``env_dir`` and enforce path policy + env-root containment."""

    rendered = str(raw_path or default).strip() or default
    candidate = Path(rendered).expanduser()
    if not candidate.is_absolute():
        candidate = env_dir / candidate
    resolved = ensure_allowed_path_in_scope(
        str(candidate),
        scope=scope,
        layout=layout,
        data_folders=data_folders,
        for_write=for_write,
        shares_decided=shares_decided,
    )
    resolved_env_dir = env_dir.resolve()
    if not is_same_or_child(resolved, resolved_env_dir):
        raise PermissionError(f"Python environment path is outside env root: {resolved}")
    return resolved


def _ast_attribute_name(node: ast.AST) -> str:
    parts: list[str] = []
    current: ast.AST | None = node
    while isinstance(current, ast.Attribute):
        parts.append(current.attr)
        current = current.value
    if isinstance(current, ast.Name):
        parts.append(current.id)
    return ".".join(reversed(parts))


def _literal_names_closed_area(
    literal: str,
    *,
    base_dir: Path | None,
    scope: WorkspaceScope | None,
    layout: InstanceLayout | None,
) -> bool:
    text = literal.strip()
    if base_dir is None or scope is None or "/" not in text or "\n" in text or len(text) > 4096:
        return False
    candidate = Path(text).expanduser()
    if not candidate.is_absolute():
        candidate = base_dir / candidate
    try:
        return protected_runtime_control_kind_in_scope(candidate, scope=scope, layout=layout) is not None
    except (OSError, ValueError):
        return False


def inspect_python_source_in_scope(
    source: str,
    *,
    path: str | None = None,
    base_dir: Path | None = None,
    scope: WorkspaceScope | None = None,
    layout: InstanceLayout | None = None,
) -> dict[str, Any]:
    """Deterministic Python source inspection shared by ``python_env`` and the pre-tool access hook."""

    warnings: list[str] = []
    errors: list[str] = []
    try:
        tree = ast.parse(source, filename=path or "<python_env>")
    except SyntaxError as exc:
        return {
            "path": path,
            "status": "error",
            "errors": [f"SyntaxError line {exc.lineno}: {exc.msg}"],
            "warnings": [],
        }

    imports: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update(alias.name.split(".", 1)[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module.split(".", 1)[0])
        elif isinstance(node, ast.Call):
            call_name = _ast_attribute_name(node.func)
            if isinstance(node.func, ast.Name) and node.func.id in RISKY_CALL_NAMES:
                warnings.append(f"Uses dynamic or filesystem call `{node.func.id}`.")
            elif call_name in RISKY_ATTR_CALLS:
                warnings.append(f"Uses process/filesystem/network call `{call_name}`.")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            literal = node.value
            if contains_protected_runtime_control_reference_in_scope(
                literal, layout=layout
            ) or _literal_names_closed_area(literal, base_dir=base_dir, scope=scope, layout=layout):
                errors.append(
                    "Python source references a protected runtime control path; "
                    "use the typed staged runtime-settings workflow instead."
                )
            for pattern in SECRET_LITERAL_PATTERNS:
                if pattern.search(literal):
                    warnings.append("Contains a string literal that resembles a secret or credential.")
                    break

    risky_imports = sorted(imports.intersection(RISKY_IMPORTS))
    if risky_imports:
        warnings.append(
            f"Imports modules with filesystem, process, or network capability: {', '.join(risky_imports)}."
        )

    deduped_warnings = list(dict.fromkeys(warnings))
    return {
        "path": path,
        "status": "ok" if not errors else "error",
        "errors": errors,
        "warnings": deduped_warnings,
    }


__all__ = [
    "DATA_FOLDER_READ_ONLY",
    "DataFoldersProvider",
    "PERSON_WORKSPACE_DENIED",
    "PROTECTED_RUNTIME_CONTROL_DENIED",
    "SENSITIVE_PATH_DENIED",
    "TEAM_SKILL_READ_ONLY",
    "WORKSPACE_PATH_DENIED",
    "collect_folder_checks",
    "configured_control_paths",
    "configured_data_folders",
    "contains_protected_runtime_control_reference_in_scope",
    "current_instance_layout",
    "data_folder_of_in_folders",
    "ensure_allowed_path_in_scope",
    "in_other_persons_folder",
    "inspect_python_source_in_scope",
    "is_same_or_child",
    "lazy_data_folders",
    "plan_folder_checks",
    "plan_folder_checks_detailed",
    "protected_agent_locations",
    "protected_runtime_control_kind_in_scope",
    "resolve_in_scope",
    "resolve_python_env_path_in_scope",
    "resolve_shell_work_dir_in_scope",
    "validate_shell_command_path_tokens_in_scope",
    "workspaces_root",
]
