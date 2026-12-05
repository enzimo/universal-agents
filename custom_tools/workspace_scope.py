"""The folders an agent tool may use for the task it is running right now.

One process runs TeamLead and in-process workers for different people, so the
folders cannot come from a process-wide setting. Each tool call finds its agent
through the tool context, the task that agent is executing, and the person that
task works for, taken from the task's signed context
(``custom_agents.access_runtime.verified_person_id``), never from message
fields. The result is a
``WorkspaceScope``: the person's private folder plus the shared ``team/`` and
``agents/`` folders, or only the shared folders for work that has no person.

File tools, ``notify_user`` attachments, research artifacts, Python
environments and the code sandbox all use this one resolver. The registered
data folders (decision D16, ``access_control.data_folders``) come from here
too, read from the access store on use; agents reach them only with folder
grants (``access_control.folders``).
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

from custom_tools.path_rules import (
    _data_folder_cache,
    _data_folder_lock,
    _env_path,
    configured_data_folders,
    current_instance_layout,
    workspaces_root,
)
from custom_tools.runtime_context import get_agent_ref
from runtime_settings.instance_layout import (
    InstanceLayout,
    WorkspaceScope,
    workspace_scope,
)

logger = logging.getLogger(__name__)


def task_person_id(agent: Any) -> str | None:
    """The person the agent's current task works for, from its signed context only.

    Without a valid signed context (or for system work) there is no person
    and only the shared folders are in reach.
    """

    from custom_agents.access_runtime import verified_person_id

    return verified_person_id(agent)


def current_workspace_scope(agent: Any = None) -> WorkspaceScope:
    """Folders for the current tool call's task."""

    agent = agent if agent is not None else get_agent_ref()
    person = task_person_id(agent) if agent is not None else None
    return workspace_scope(workspaces_root(agent), person)


def ensure_scope_home(scope: WorkspaceScope) -> Path:
    """Create the task's default folder (a person's folder is made on first use)."""

    scope.home.mkdir(parents=True, exist_ok=True)
    for root in scope.roots:
        root.mkdir(parents=True, exist_ok=True)
    return scope.home


def runtime_layout(agent: Any = None) -> InstanceLayout:
    """The layout that holds this agent's runtime records (never ``None``).

    Unlike ``current_instance_layout`` this always answers, using the shared
    inference rule (custom_agents.runtime_paths.infer_instance_root), because a
    tool that writes offloaded results or published sites needs a location
    even for an embedded agent.
    """

    from custom_agents.runtime_paths import infer_instance_root

    agent = agent if agent is not None else get_agent_ref()
    if agent is None:
        return InstanceLayout.at(_env_path("TEAM_INSTANCE_ROOT") or os.getcwd())
    return InstanceLayout.at(infer_instance_root(agent))


__all__ = [
    "_data_folder_cache",
    "_data_folder_lock",
    "configured_data_folders",
    "current_instance_layout",
    "current_workspace_scope",
    "ensure_scope_home",
    "runtime_layout",
    "task_person_id",
    "workspaces_root",
]
