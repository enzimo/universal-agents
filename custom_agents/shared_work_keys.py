"""Trusted builder turning agent-named files, folders, records, and accounts into canonical ``resource_key`` strings.

Every ``shared_work`` key sent to ``svc.team`` comes through this module, never free text
(concurrent_thread_coordination_plan §7.3, Revision 5):
- Files and folders resolve through ``custom_tools.path_policy.ensure_allowed_path`` and
  ``access_control.folders.FolderRoots`` so symlinks, traversal, control files, and
  unregistered folders are rejected before a key is built. Folder keys ALWAYS end with ``/``
  (including top folders like ``file:team/``), and file keys NEVER end with ``/``.
- Records map to ``record:knowledge_page:<space>:<slug>``, ``record:memory_fact:<bank>:<id>``,
  ``record:schedule:<id>``, ``record:objective:<id>``, and ``record:heartbeat_item:<id>``.
- Accounts map to ``account:<tool_id>:<team|person>``.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Optional

from access_control.folders import (
    FolderIdError,
    FolderRoots,
    normalize_folder_id,
)
from custom_tools.path_policy import PathPolicyError, ensure_allowed_path
from custom_tools.path_rules import is_same_or_child, lazy_data_folders
from custom_tools.runtime_context import get_agent_ref
from custom_tools.workspace_scope import current_workspace_scope
from storage.coordination_repository import (
    is_folder_key,
    safe_validate_resource_key,
    validate_resource_key,
)

_VALID_KNOWLEDGE_SPACES = frozenset({"team", "personal"})
_VALID_MEMORY_BANKS = frozenset({"coremem", "usermem"})
_VALID_ACCOUNT_OWNERS = frozenset({"team", "person"})


def folder_id_to_resource_key(target_id: str, *, is_folder: bool) -> str:
    """Turn a normalized ``access_control.folders`` target id into a canonical ``file:...`` key."""

    normalized = normalize_folder_id(target_id)
    key = f"file:{normalized}/" if is_folder else f"file:{normalized}"
    return validate_resource_key(key)


def _existing_on_disk_is_dir(real_path: Path) -> Optional[bool]:
    if not real_path.exists():
        return None
    if real_path.is_dir():
        return True
    return False


def file_path_to_resource_key(
    raw_path: str | Path,
    *,
    agent: Any = None,
    is_folder: Optional[bool] = None,
) -> str:
    """Resolve an agent-supplied workspace or data-folder path into a canonical ``file:...`` key.

    When ``is_folder`` is ``None``, detects directory vs file from disk (or trailing ``/`` when
    the target does not exist yet). Rejects mismatches where an existing directory is named as a
    file or an existing file is named as a folder (contract README "Resource keys").
    """

    raw_text = str(raw_path or "").strip()
    if not raw_text:
        raise ValueError("File or folder path must not be empty.")
    trailing_slash = raw_text.endswith("/") or raw_text.endswith(os.sep)

    resolved_agent = agent if agent is not None else get_agent_ref()
    scope = current_workspace_scope(resolved_agent)
    load_data = lazy_data_folders(resolved_agent)
    try:
        real = ensure_allowed_path(raw_text, for_write=False, agent=resolved_agent, data_folders=load_data)
    except PathPolicyError as exc:
        raise ValueError(str(exc)) from exc

    real_workspaces = Path(os.path.realpath(scope.workspaces_dir))
    data_folders = () if is_same_or_child(real, real_workspaces) else load_data()
    roots = FolderRoots(real_workspaces, data_folders)
    target_id = roots.folder_id_of(real)
    if target_id is None:
        raise ValueError(f"Path {raw_text!r} is outside all registered workspace and data folders.")

    on_disk_dir = _existing_on_disk_is_dir(real)
    if is_folder is True:
        if on_disk_dir is False:
            raise ValueError(f"Path {raw_text!r} is an existing file, not a folder.")
        resolved_is_folder = True
    elif is_folder is False:
        if on_disk_dir is True:
            raise ValueError(f"Path {raw_text!r} is an existing folder; name it as a folder with a trailing '/'.")
        resolved_is_folder = False
    else:
        resolved_is_folder = on_disk_dir if on_disk_dir is not None else trailing_slash

    # Top-level folder roots (team, agents, users/<folder>, data/<name>) are always folders.
    if not resolved_is_folder and _is_top_level_root_target(target_id):
        raise ValueError(f"Top-level folder {target_id!r} must be named as a folder with a trailing '/'.")

    return folder_id_to_resource_key(target_id, is_folder=resolved_is_folder)


def _is_top_level_root_target(target_id: str) -> bool:
    parts = target_id.split("/")
    if len(parts) == 1 and parts[0] in ("team", "agents"):
        return True
    if len(parts) == 2 and parts[0] in ("users", "data"):
        return True
    return False


def knowledge_page_resource_key(space: str, slug: str) -> str:
    clean_space = str(space or "").strip().lower()
    clean_slug = str(slug or "").strip()
    if clean_space not in _VALID_KNOWLEDGE_SPACES:
        raise ValueError(f"Knowledge page space must be 'team' or 'personal', not {space!r}.")
    if not clean_slug:
        raise ValueError("Knowledge page slug must not be empty.")
    return validate_resource_key(f"record:knowledge_page:{clean_space}:{clean_slug}")


def memory_fact_resource_key(bank: str, memory_id: int | str) -> str:
    clean_bank = str(bank or "").strip().lower()
    if clean_bank not in _VALID_MEMORY_BANKS:
        raise ValueError(f"Memory bank must be 'coremem' or 'usermem', not {bank!r}.")
    try:
        num = int(memory_id)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"memory_id must be a positive integer, not {memory_id!r}.") from exc
    if num <= 0:
        raise ValueError(f"memory_id must be a positive integer, not {memory_id!r}.")
    return validate_resource_key(f"record:memory_fact:{clean_bank}:{num}")


def schedule_resource_key(schedule_id: str) -> str:
    clean = str(schedule_id or "").strip()
    if not clean:
        raise ValueError("schedule_id must not be empty.")
    return validate_resource_key(f"record:schedule:{clean}")


def objective_resource_key(objective_id: str) -> str:
    clean = str(objective_id or "").strip()
    if not clean:
        raise ValueError("objective_id must not be empty.")
    return validate_resource_key(f"record:objective:{clean}")


def heartbeat_item_resource_key(heartbeat_item_id: str) -> str:
    clean = str(heartbeat_item_id or "").strip()
    if not clean:
        raise ValueError("heartbeat_item_id must not be empty.")
    return validate_resource_key(f"record:heartbeat_item:{clean}")


def account_resource_key(tool_id: str, owner: str) -> str:
    clean_tool = str(tool_id or "").strip()
    clean_owner = str(owner or "").strip().lower()
    if clean_owner not in _VALID_ACCOUNT_OWNERS:
        raise ValueError(f"Account owner must be 'team' or 'person', not {owner!r}.")
    if not clean_tool or ":" not in clean_tool:
        raise ValueError(f"Account tool must be a catalog tool id like 'http:gmail', not {tool_id!r}.")
    return validate_resource_key(f"account:{clean_tool}:{clean_owner}")


def _validate_existing_file_key_semantics(key: str, *, agent: Any = None) -> str:
    raw_target = key.removeprefix("file:").rstrip("/")
    try:
        normalized = normalize_folder_id(raw_target)
    except FolderIdError as exc:
        raise ValueError(str(exc)) from exc
    wants_folder = is_folder_key(key)
    if not wants_folder and _is_top_level_root_target(normalized):
        raise ValueError(f"Top-level folder key {key!r} must end with '/'.")

    # When an agent workspace is available, check on-disk type consistency (file vs directory).
    resolved_agent = agent if agent is not None else get_agent_ref()
    if resolved_agent is not None:
        try:
            scope = current_workspace_scope(resolved_agent)
            real_workspaces = Path(os.path.realpath(scope.workspaces_dir))
            data_folders = lazy_data_folders(resolved_agent)() if normalized.startswith("data/") else ()
            roots = FolderRoots(real_workspaces, data_folders)
            root_path, parts = roots.root_and_parts(normalized)
            candidate = root_path.joinpath(*parts)
            on_disk_dir = _existing_on_disk_is_dir(candidate)
            if wants_folder and on_disk_dir is False:
                raise ValueError(f"Resource key {key!r} names an existing file with a trailing '/'.")
            if not wants_folder and on_disk_dir is True:
                raise ValueError(f"Resource key {key!r} names an existing folder without a trailing '/'.")
        except ValueError:
            raise
        except Exception:
            # Unconfigured workspace or unregistered data folder: let team_services access checks decide.
            pass
    return key


def resolve_resource_key(spec: str | Mapping[str, Any], *, agent: Any = None) -> str:
    """Resolve a structured resource descriptor OR an existing canonical ``resource_key`` string.

    Accepts:
    - Canonical validated ``resource_key`` string (e.g. ``"file:team/reports/"``,
      ``"record:schedule:sched_1"``, ``"account:http:gmail:team"``).
    - Structured dict with ``type`` in ``file``, ``folder``, ``knowledge_page``, ``memory_fact``,
      ``schedule``, ``objective``, ``heartbeat_item``, ``account``.
    Rejects free-text strings that do not match the frozen v1 grammar.
    """

    if isinstance(spec, str):
        validated = safe_validate_resource_key(spec.strip())
        if validated is None:
            raise ValueError(
                f"Invalid resource key {spec!r}. Pass a canonical key (file:..., record:..., account:...) "
                "or a structured resource object."
            )
        if validated.startswith("file:"):
            return _validate_existing_file_key_semantics(validated, agent=agent)
        return validated

    if not isinstance(spec, Mapping):
        raise ValueError("Each resource must be a canonical resource key string or a resource object.")

    kind = str(spec.get("type") or "").strip().lower()
    if (not kind or kind == "key") and "key" in spec:
        return resolve_resource_key(str(spec.get("key") or ""), agent=agent)
    if kind == "file":
        return file_path_to_resource_key(str(spec.get("path") or ""), agent=agent, is_folder=False)
    if kind == "folder":
        return file_path_to_resource_key(str(spec.get("path") or ""), agent=agent, is_folder=True)
    if kind == "knowledge_page":
        ref = str(spec.get("ref") or "").strip()
        if ref and "/" in ref:
            space, slug = ref.split("/", 1)
            return knowledge_page_resource_key(space, slug)
        return knowledge_page_resource_key(str(spec.get("space") or ""), str(spec.get("page") or spec.get("slug") or ""))
    if kind == "memory_fact":
        return memory_fact_resource_key(str(spec.get("bank") or ""), spec.get("memory_id") or "")
    if kind == "schedule":
        return schedule_resource_key(str(spec.get("schedule_id") or spec.get("id") or ""))
    if kind == "objective":
        return objective_resource_key(str(spec.get("objective_id") or spec.get("id") or ""))
    if kind == "heartbeat_item":
        return heartbeat_item_resource_key(str(spec.get("heartbeat_item_id") or spec.get("id") or ""))
    if kind == "account":
        return account_resource_key(str(spec.get("tool") or spec.get("tool_id") or ""), str(spec.get("owner") or ""))
    raise ValueError(
        f"Unsupported resource type {kind!r}. Expected file, folder, knowledge_page, memory_fact, "
        "schedule, objective, heartbeat_item, or account."
    )


__all__ = [
    "account_resource_key",
    "file_path_to_resource_key",
    "folder_id_to_resource_key",
    "heartbeat_item_resource_key",
    "knowledge_page_resource_key",
    "memory_fact_resource_key",
    "objective_resource_key",
    "resolve_resource_key",
    "schedule_resource_key",
]
