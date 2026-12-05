"""Which filesystem paths agent tools may open.

Agent tools work inside ``workspaces/`` (runtime_settings.instance_layout):
the current task's person folder plus the shared ``team/`` and ``agents/``
folders (custom_tools.workspace_scope), and in the data folders an
administrator registers (``access_control.data_folders``). Everything else is
refused: under the instance root that means control files, databases, runtime
records, credentials and operator files; outside it, every path that is not in
a data folder. Another person's folder passes here only with authorization on,
where the access service decides it from what its owner shared (decision
D15). With authorization on, the access service then decides each folder
(``custom_tools.file_access``), so a data folder is reached only with a grant.

The team's skill folders are read-only: agents may read them (a skill's
reference files and scripts) but never write them
(``InstanceLayout.agent_readable_skill_dirs``), and a data folder registered
as not writable is read-only the same way.

Relative paths resolve against the task's default folder (the person's folder,
or ``agents/`` for work that has no person).

These rules judge where a path really points (links resolved). They never
open anything: tools open files through ``custom_tools.file_access``, which
applies these rules and then opens the checked location without following
links, so nothing can be swapped in between the check and the open.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

from access_control.folders import DataFolder
from custom_tools.path_rules import (
    DATA_FOLDER_READ_ONLY,
    PERSON_WORKSPACE_DENIED,
    PROTECTED_RUNTIME_CONTROL_DENIED,
    SENSITIVE_PATH_DENIED,
    TEAM_SKILL_READ_ONLY,
    WORKSPACE_PATH_DENIED,
    PathPolicyError,
    configured_control_paths as _configured_control_paths,
    data_folder_of_in_folders,
    ensure_allowed_path_in_scope,
    in_other_persons_folder,
    protected_runtime_control_kind_in_scope,
    resolve_in_scope as _resolve_in_scope,
)
from custom_tools.workspace_scope import (
    configured_data_folders,
    current_instance_layout,
    current_workspace_scope,
)

logger = logging.getLogger(__name__)


def readable_skill_dir(resolved: Path, agent: Any = None) -> Path | None:
    """The read-only team skill folder containing ``resolved``, if any."""

    layout = current_instance_layout(agent)
    return layout.agent_readable_skill_dir_of(resolved) if layout is not None else None


def protected_runtime_control_kind(path: str | Path, agent: Any = None) -> str | None:
    """Why a path is closed to agent tools regardless of workspace settings.

    Team skill folders are not reported: reading them is allowed, and
    ``ensure_allowed_path`` refuses writes to them separately.
    """

    scope = current_workspace_scope(agent)
    layout = current_instance_layout(agent)
    return protected_runtime_control_kind_in_scope(path, scope=scope, layout=layout)


def is_protected_runtime_control_path(path: str | Path) -> bool:
    return protected_runtime_control_kind(path) is not None


def _private_area_literals() -> list[str]:
    layout = current_instance_layout()
    literals = [str(path).lower() for path in _configured_control_paths()]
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


def _without_skill_dir_references(normalized: str) -> str:
    """Remove references into the readable skill folders (``..`` excluded)."""

    layout = current_instance_layout()
    if layout is None:
        return normalized
    for skill_dir in layout.agent_readable_skill_dirs:
        pattern = re.escape(str(skill_dir).lower()) + r"(?!/\.\.)"
        normalized = re.sub(pattern, " ", normalized)
    return normalized


def contains_protected_runtime_control_reference(value: str) -> bool:
    """Conservatively detect literal references to areas closed to agents.

    This is defense in depth for command text; the sandbox and the path checks
    above are the boundary. Paths into the readable skill folders are allowed
    so commands can run a skill's bundled scripts.
    """

    normalized = _without_skill_dir_references(
        str(value or "").replace("\\", "/").lower()
    )
    return any(literal and literal in normalized for literal in _private_area_literals())


def _shares_decided(agent: Any) -> bool:
    """With authorization on, the access service decides other people's folders (their shares)."""

    from custom_agents.access_runtime import authorization_enabled

    try:
        return agent is not None and authorization_enabled(getattr(agent, "authorization_config", None))
    except ValueError:
        return False


def data_folder_of(resolved: Path, agent: Any = None) -> DataFolder | None:
    """The registered data folder holding the real path ``resolved``, if any."""

    return data_folder_of_in_folders(resolved, configured_data_folders(agent))


def ensure_allowed_path(path: str, *, for_write: bool = False, agent: Any = None) -> Path:
    """Resolve ``path`` for the agent's current task, or raise ``PathPolicyError``.

    Reads and writes use the task's folders. The team skill folders are
    readable (``for_write=False``) and never writable. This judges where the
    path really points; tools then open it through ``custom_tools.file_access``,
    never by name.
    """

    scope = current_workspace_scope(agent)
    layout = current_instance_layout(agent)
    return ensure_allowed_path_in_scope(
        path,
        scope=scope,
        layout=layout,
        data_folders=configured_data_folders(agent),
        for_write=for_write,
        shares_decided=_shares_decided(agent),
    )


__all__ = [
    "DATA_FOLDER_READ_ONLY",
    "PERSON_WORKSPACE_DENIED",
    "PROTECTED_RUNTIME_CONTROL_DENIED",
    "PathPolicyError",
    "SENSITIVE_PATH_DENIED",
    "TEAM_SKILL_READ_ONLY",
    "WORKSPACE_PATH_DENIED",
    "_resolve_in_scope",
    "contains_protected_runtime_control_reference",
    "data_folder_of",
    "ensure_allowed_path",
    "in_other_persons_folder",
    "is_protected_runtime_control_path",
    "protected_runtime_control_kind",
    "readable_skill_dir",
]
