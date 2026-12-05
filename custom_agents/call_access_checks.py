"""Pre-tool access check planner for agent calls that run more than one decision.

Some agent tool calls perform a second access decision inside the tool after
the pre-tool hook runs:

- Operation-level second decisions:
  - ``shell`` (``unconfined=true``) -> ``code:unconfined`` (``FULL``)
  - ``python_env`` (``action`` in ``{"install", "run"}`` and ``unconfined=true``)
    -> ``code:unconfined`` (``FULL``)
  - ``resolve_after_action_report_review`` (``status="saved_to_knowledge"``)
    -> ``knowledge_write`` (``fn:knowledge``, ``WRITE``)
- Folder-level second decisions: every file-using tool that calls
  ``custom_tools.file_access``. When the tool's primary operation (or an extra
  operation check) would spend a one-time grant, ``AccessService.decide_all``
  evaluates these folder checks lazily via ``extra_checks_if_consuming`` so all
  one-time grants across operations and folders commit atomically or stay
  unspent on refusal. When primary checks are covered by lasting/standard
  grants, folder checks remain in ``custom_tools.file_access`` so its lasting
  allow cache is unaffected.

All path resolution and ``FolderCheck`` construction delegate to
``custom_tools.path_rules``, and all argument normalization/input-validation
guards delegate to ``custom_tools.call_arg_rules``, keeping one source of truth
with the tools while leaving the runtime import graph strictly acyclic.

When a tool accesses a dynamic subtree beneath a predicted folder (for example
files and subdirectories inside ``python_envs/<slug>/``, ``research/``, or
``skill_scans/``), the planner predicts the enclosing folder at the required
level so blocks on the parent or predicted folder are refused before any
one-time grant is spent. Any block scoped strictly below that predicted folder
is still enforced by the in-tool decision, which logs
``event=unplanned_in_tool_decision``.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from access_catalog.catalog import ToolCatalog
from access_control.decisions import (
    UNCONFINED_EXECUTION_OPERATION,
    UNCONFINED_EXECUTION_TOOL_ID,
    FolderCheck,
    OperationCheck,
)
from custom_messages.contracts.access_v2 import (
    AccessLevel,
    ClassificationSource,
    OperationResolutionV1,
)
from custom_messages.enums import AfterActionReportReviewStatus
from custom_tools.call_arg_rules import (
    PYTHON_ENV_ACTIONS,
    PYTHON_ENV_UNCONFINED_ACTIONS,
    KnowledgeLesson,
    is_report_site_kind,
    lesson_problem,
    normalize_python_env_action,
    parse_after_action_report_review_status,
    parse_bool_arg,
    resolve_python_env_slug,
    safe_python_env_slug,
)
from custom_tools.path_rules import (
    configured_data_folders,
    current_instance_layout,
    plan_folder_checks,
    resolve_in_scope,
    workspaces_root,
)
from runtime_settings.instance_layout import (
    PERSON_PYTHON_ENVS_DIRNAME,
    PERSON_RESEARCH_DIRNAME,
    PERSON_UPLOADS_DIRNAME,
    WorkspaceScope,
    workspace_scope,
)

UNCONFINED_RESOLUTION = OperationResolutionV1(
    tool_id=UNCONFINED_EXECUTION_TOOL_ID,
    operation=UNCONFINED_EXECUTION_OPERATION,
    level=AccessLevel.FULL,
    source=ClassificationSource.TRUSTED,
)

SKILL_SCANS_DIRNAME = "skill_scans"

_RawPathItem = tuple[str | Path, bool, bool | None]
_PathPlanner = Callable[[Any, WorkspaceScope, Mapping[str, Any]], tuple[_RawPathItem, ...]]


def _safe_int(value: Any) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def _shell_extra_ops(args: Mapping[str, Any]) -> tuple[OperationCheck, ...]:
    if args.get("command") is None:
        return ()
    if not parse_bool_arg(args.get("unconfined"), default=False):
        return ()
    return (OperationCheck(resolution=UNCONFINED_RESOLUTION, hand_on_for_task=True),)


def _python_env_extra_ops(args: Mapping[str, Any]) -> tuple[OperationCheck, ...]:
    action = normalize_python_env_action(args.get("action"))
    if action not in PYTHON_ENV_UNCONFINED_ACTIONS:
        return ()
    if not parse_bool_arg(args.get("unconfined"), default=False):
        return ()
    # Skip if an explicit env_name is syntactically invalid (tool rejects before code_access).
    raw_env_name = str(args.get("env_name") or "").strip()
    if raw_env_name and not safe_python_env_slug(raw_env_name):
        return ()
    return (OperationCheck(resolution=UNCONFINED_RESOLUTION, hand_on_for_task=True),)


def _aar_review_extra_ops(catalog: ToolCatalog, args: Mapping[str, Any]) -> tuple[OperationCheck, ...]:
    parsed_status = parse_after_action_report_review_status(args.get("status"))
    if parsed_status is not AfterActionReportReviewStatus.SAVED_TO_KNOWLEDGE:
        return ()
    if not (str(args.get("review_id") or "") or str(args.get("report_id") or "")):
        return ()
    summary = args.get("knowledge_summary")
    lesson = KnowledgeLesson(
        page=str(args.get("knowledge_page") or ""),
        title=str(args.get("knowledge_title") or ""),
        summary=None if summary is None else str(summary),
        body=str(args.get("knowledge_body") or ""),
        base_revision=_safe_int(args.get("knowledge_base_revision")),
    )
    if lesson_problem(True, lesson):
        return ()
    if not str(args.get("decision_summary") or "").strip():
        return ()
    resolution = catalog.resolve_function("knowledge_write", {"page": lesson.page})
    return (OperationCheck(resolution=resolution, hand_on_for_task=True),)


def extra_operation_checks(
    catalog: ToolCatalog,
    function: str,
    arguments: Mapping[str, Any] | None,
) -> tuple[OperationCheck, ...]:
    """Secondary operation checks that ``function`` will decide inside the tool."""

    args = arguments if isinstance(arguments, Mapping) else {}
    if function == "shell":
        return _shell_extra_ops(args)
    if function == "python_env":
        return _python_env_extra_ops(args)
    if function == "resolve_after_action_report_review":
        return _aar_review_extra_ops(catalog, args)
    return ()


def _non_empty_str(value: Any) -> str:
    return value if isinstance(value, str) and bool(value) else ""


def _trimmed_str(value: Any) -> str:
    return str(value or "").strip()


def _plan_file_read(_agent: Any, _scope: WorkspaceScope, args: Mapping[str, Any]) -> tuple[_RawPathItem, ...]:
    path = _non_empty_str(args.get("path"))
    return ((path, False, True),) if path else ()


def _plan_file_write(_agent: Any, _scope: WorkspaceScope, args: Mapping[str, Any]) -> tuple[_RawPathItem, ...]:
    path = _non_empty_str(args.get("path"))
    return ((path, True, True),) if path else ()


def _plan_file_move(_agent: Any, _scope: WorkspaceScope, args: Mapping[str, Any]) -> tuple[_RawPathItem, ...]:
    source = _non_empty_str(args.get("source"))
    destination = _non_empty_str(args.get("destination"))
    if not source or not destination:
        return ()
    keep_original = parse_bool_arg(args.get("keep_original"), default=False)
    return ((source, not keep_original, True), (destination, True, True))


def _plan_workspace_file_link(
    _agent: Any, _scope: WorkspaceScope, args: Mapping[str, Any]
) -> tuple[_RawPathItem, ...]:
    cleaned = _trimmed_str(args.get("path"))
    if not cleaned or "\x00" in cleaned:
        return ()
    return ((cleaned, False, True),)


def _plan_publish_site(_agent: Any, _scope: WorkspaceScope, args: Mapping[str, Any]) -> tuple[_RawPathItem, ...]:
    has_json = bool(_trimmed_str(args.get("site_spec_json")))
    spec_path = _trimmed_str(args.get("site_spec_path"))
    if has_json or not spec_path or not is_report_site_kind(args.get("site_kind")):
        return ()
    return ((spec_path, False, True),)


def _plan_validate_llm_overrides(
    _agent: Any, _scope: WorkspaceScope, args: Mapping[str, Any]
) -> tuple[_RawPathItem, ...]:
    path = _non_empty_str(args.get("path"))
    return ((path, False, True),) if path else ()


def _plan_load_local_media(
    _agent: Any, _scope: WorkspaceScope, args: Mapping[str, Any]
) -> tuple[_RawPathItem, ...]:
    path = _trimmed_str(args.get("path"))
    attachment_id = _trimmed_str(args.get("attachment_id"))
    if not path or attachment_id:
        return ()
    return ((path, False, None),)


def _plan_inspect_attachment(
    _agent: Any, scope: WorkspaceScope, args: Mapping[str, Any]
) -> tuple[_RawPathItem, ...]:
    attachment_id = _non_empty_str(args.get("attachment_id"))
    path = _non_empty_str(args.get("path"))
    copy_to_workspace = parse_bool_arg(args.get("copy_to_workspace"), default=False)
    if attachment_id:
        if copy_to_workspace:
            return ((scope.home / PERSON_UPLOADS_DIRNAME, True, False),)
        return ()
    if path and not copy_to_workspace:
        return ((path, False, None),)
    return ()


def _plan_notify_user(_agent: Any, _scope: WorkspaceScope, args: Mapping[str, Any]) -> tuple[_RawPathItem, ...]:
    if not _trimmed_str(args.get("message")):
        return ()
    urgency = str(args.get("urgency") or "normal").strip().lower()
    if urgency not in {"normal", "urgent"}:
        return ()
    raw_attachments = args.get("attachments")
    if not isinstance(raw_attachments, (list, tuple)) or not raw_attachments:
        return ()
    items: list[_RawPathItem] = []
    for raw in raw_attachments:
        if isinstance(raw, str):
            raw_path = raw.strip()
        elif isinstance(raw, Mapping):
            raw_path = _trimmed_str(raw.get("path"))
        else:
            return ()
        if not raw_path:
            return ()
        items.append((raw_path, False, None))
    return tuple(items)


def _plan_web_artifact_inspect(
    _agent: Any, scope: WorkspaceScope, args: Mapping[str, Any]
) -> tuple[_RawPathItem, ...]:
    path = _non_empty_str(args.get("path"))
    if not path:
        return ()
    items: list[_RawPathItem] = [(path, False, True)]
    try:
        resolved = resolve_in_scope(path, scope)
    except (OSError, ValueError):
        return ()
    if os.path.isdir(resolved):
        items.append((path, False, False))
    return tuple(items)


def _plan_research_artifact_write(
    _agent: Any, scope: WorkspaceScope, _args: Mapping[str, Any]
) -> tuple[_RawPathItem, ...]:
    return ((scope.home / PERSON_RESEARCH_DIRNAME, True, False),)


def _plan_team_skill_change(
    agent: Any, scope: WorkspaceScope, args: Mapping[str, Any]
) -> tuple[_RawPathItem, ...]:
    items: list[_RawPathItem] = []
    draft_path = _non_empty_str(args.get("draft_path"))
    if draft_path:
        items.append((draft_path, False, None))
    if str(getattr(agent, "workspace_dir", "") or "").strip():
        items.append((scope.home / SKILL_SCANS_DIRNAME, True, False))
    return tuple(items)


def _plan_skill_installation(
    agent: Any, scope: WorkspaceScope, args: Mapping[str, Any]
) -> tuple[_RawPathItem, ...]:
    if not _trimmed_str(args.get("repository_url")):
        return ()
    if not str(getattr(agent, "workspace_dir", "") or "").strip():
        return ()
    return ((scope.home / SKILL_SCANS_DIRNAME, True, False),)


def _plan_python_env(
    _agent: Any,
    scope: WorkspaceScope,
    args: Mapping[str, Any],
    context_id: str | None = None,
) -> tuple[_RawPathItem, ...]:
    action = normalize_python_env_action(args.get("action"))
    if action not in PYTHON_ENV_ACTIONS:
        return ()
    envs_dir = scope.home / PERSON_PYTHON_ENVS_DIRNAME
    if action == "list":
        # _list_envs calls locate(envs_dir, for_write=True) then list_directory(envs_dir)
        # and reads manifest.json / .venv status inside each child environment folder.
        return ((envs_dir, True, True), (envs_dir, False, False))
    try:
        slug = resolve_python_env_slug(args.get("env_name"), context_id=context_id)
    except ValueError:
        # _python_env_action resolves _safe_env_name before calling file_access.
        return ()
    env_dir = envs_dir / slug
    # Non-list actions call locate(envs_dir, for_write=True), locate(env_dir, for_write=True),
    # and read/write files and directories inside env_dir (manifest.json, .venv, src/, artifacts/).
    # Checking WRITE on env_dir as a folder covers blocks on home, python_envs/, and env_dir itself;
    # blocks strictly below env_dir are caught only by the in-tool decision, which logs
    # event=unplanned_in_tool_decision.
    return (
        (envs_dir, True, True),
        (envs_dir, True, False),
        (env_dir, True, True),
        (env_dir, True, False),
    )


_FOLDER_CHECK_PLANNERS: dict[str, _PathPlanner] = {
    "brave_llm_context_artifact": _plan_research_artifact_write,
    "brave_web_search_artifact": _plan_research_artifact_write,
    "capture_web_screenshot": _plan_research_artifact_write,
    "file_move": _plan_file_move,
    "file_read": _plan_file_read,
    "file_write": _plan_file_write,
    "inspect_user_attachment": _plan_inspect_attachment,
    "load_local_media_for_model_context": _plan_load_local_media,
    "notify_user": _plan_notify_user,
    "plan_skill_installation": _plan_skill_installation,
    "plan_team_skill_change": _plan_team_skill_change,
    "publish_single_page_site": _plan_publish_site,
    "python_env": _plan_python_env,
    "searxng": _plan_research_artifact_write,
    "validate_llm_overrides_yaml": _plan_validate_llm_overrides,
    "web_artifact_inspect": _plan_web_artifact_inspect,
    "workspace_file_link": _plan_workspace_file_link,
}


def has_folder_checks(function: str) -> bool:
    """Whether ``function`` may run in-tool ``file_access`` folder checks."""

    return function in _FOLDER_CHECK_PLANNERS


def folder_checks_for_call(
    agent: Any,
    person_id: str | None,
    function: str,
    arguments: Mapping[str, Any] | None,
    *,
    context_id: str | None = None,
) -> tuple[FolderCheck, ...]:
    """Predict the normalized ``FolderCheck`` values ``function`` will issue in-tool.

    Called lazily from ``AccessService.decide_all(..., extra_checks_if_consuming=...)``
    only when authorization is on and primary checks would spend a one-time grant.
    When a tool operates inside a subtree beneath a predicted folder (such as
    ``python_envs/<slug>/``), blocks on the predicted folder or its parents are
    caught here before spending any one-time grant; blocks strictly below the
    predicted folder are caught only by the in-tool decision, which logs
    ``event=unplanned_in_tool_decision``.
    """

    planner = _FOLDER_CHECK_PLANNERS.get(function)
    if planner is None:
        return ()
    args = arguments if isinstance(arguments, Mapping) else {}
    scope = workspace_scope(workspaces_root(agent), person_id)
    raw_items = (
        _plan_python_env(agent, scope, args, context_id=context_id)
        if function == "python_env"
        else planner(agent, scope, args)
    )
    if not raw_items:
        return ()
    return plan_folder_checks(
        raw_items,
        scope=scope,
        layout=current_instance_layout(agent),
        data_folders=configured_data_folders(agent),
        shares_decided=True,
    )


__all__ = [
    "SKILL_SCANS_DIRNAME",
    "UNCONFINED_RESOLUTION",
    "extra_operation_checks",
    "folder_checks_for_call",
    "has_folder_checks",
]
