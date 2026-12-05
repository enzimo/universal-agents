"""Pre-tool access check planner for agent calls that run more than one decision.

Some agent tool calls perform a second access decision inside the tool after
the pre-tool hook runs:

- Operation-level second decisions:
  - ``shell`` (``unconfined=true``) -> ``code:unconfined`` (``FULL``), only
    after the same cheap command/policy/work_dir checks ``shell`` runs first;
  - ``python_env`` (``action`` in ``{"install", "run"}`` and ``unconfined=true``)
    -> ``code:unconfined`` (``FULL``), only after the same cheap env/package/
    script/syntax checks ``python_env`` runs first;
  - ``resolve_after_action_report_review`` (``status="saved_to_knowledge"``)
    -> ``knowledge_write`` (``fn:knowledge``, ``WRITE``), only after the same
    manager-only, input, and pending-review/person checks the tool runs first;
  - ``create_execution_job`` (``activate=true``) and
    ``set_execution_job_enabled`` (``enabled=true``) -> lasting-only
    ``fn:execution_control`` (``WRITE``) and, on ``LOCAL`` profiles, lasting-only
    ``code:unconfined`` (``FULL``) checked non-consumingly before spending any
    one-time grant;
  - SSH session tools (``open_execution_ssh_session``,
    ``read_execution_ssh_session``, ``write_execution_ssh_session``,
    ``resize_execution_ssh_session``, ``run_execution_ssh_command``,
    ``get_execution_ssh_command``, ``enroll_execution_ssh_key``,
    ``run_execution_ssh_sudo``, and ``upload_execution_ssh_bundle``) ->
    non-one-time held-access checks matching ``require_ssh_connect`` before
    spending any one-time grant (skipped when both connect and target
    activations were approved by ``PERSON_APPROVAL``).
- Folder-level second decisions: every file-using tool that calls
  ``custom_tools.file_access`` (including ``upload_execution_ssh_bundle``'s
  ``paths_json`` workspace bundle reads). When the tool's primary operation (or
  an extra operation check) would spend a one-time grant, or when the agent
  holds an unspent one-time folder/file grant for the task,
  ``AccessService.decide_all`` evaluates these folder checks lazily via
  ``extra_checks_if_consuming`` so all one-time grants across operations and
  folders commit atomically under the call's ``operation_id`` or stay unspent
  on refusal. When primary checks are covered by lasting/standard grants and no
  one-time folder grant is active for the task, folder checks remain in
  ``custom_tools.file_access`` so its lasting allow cache is unaffected.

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

import json
import logging
import os
import sqlite3
import stat
import threading
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import yaml

try:
    from psycopg import Error as _PsycopgError
except ImportError:  # pragma: no cover - psycopg is installed in runtime environments
    _PsycopgError = None  # type: ignore[assignment]

from access_catalog.catalog import ToolCatalog
from access_control import safe_open
from access_control.decisions import (
    UNCONFINED_EXECUTION_OPERATION,
    UNCONFINED_EXECUTION_TOOL_ID,
    FolderCheck,
    OperationCheck,
)
from access_control.safe_open import UnsafePath
from custom_messages.contracts.access_v2 import (
    AccessLevel,
    ChangeApprovalMode,
    ClassificationSource,
    OperationResolutionV1,
)
from custom_messages.contracts.runtime_v1 import TEAM_ARCHITECT_AGENT_TYPE
from custom_messages.enums import AfterActionReportReviewStatus
from custom_tools.call_arg_rules import (
    DEFAULT_PYTHON_CODE_PATH,
    PYTHON_ENV_ACTIONS,
    PYTHON_ENV_UNCONFINED_ACTIONS,
    KnowledgeLesson,
    aar_review_matches_person,
    blocked_credential_command,
    is_report_site_kind,
    lesson_problem,
    lookup_pending_aar_review_for_lesson,
    loopback_target,
    normalize_python_env_action,
    normalize_python_env_args,
    normalize_python_env_packages,
    normalize_shell_commands,
    parse_after_action_report_review_status,
    parse_bool_arg,
    parse_python_env_command,
    resolve_python_env_slug,
    safe_python_env_slug,
    validate_shell_command,
)
from custom_tools.path_rules import (
    configured_data_folders,
    current_instance_layout,
    inspect_python_source_in_scope,
    lazy_data_folders,
    plan_folder_checks,
    resolve_in_scope,
    resolve_python_env_path_in_scope,
    resolve_shell_work_dir_in_scope,
    validate_shell_command_path_tokens_in_scope,
    workspaces_root,
)
from runtime_hosting.execution_contracts import (
    ExecutionBackendKind,
    OwnerScopeKind,
    OwnerScopeV1,
)
from runtime_hosting.profiles import ExecutionProfileNotFound, ExecutionProfileRegistry
from runtime_settings.instance_layout import (
    PERSON_PYTHON_ENVS_DIRNAME,
    PERSON_RESEARCH_DIRNAME,
    PERSON_UPLOADS_DIRNAME,
    WorkspaceScope,
    workspace_scope,
)
from storage.backends import STORAGE_BACKEND_SQLITE
from storage.execution_control_repository import create_execution_control_repository

logger = logging.getLogger(__name__)

_CONFIG_LOAD_ERRORS: tuple[type[BaseException], ...] = (
    OSError,
    ValueError,
    RuntimeError,
    yaml.YAMLError,
)
_EXECUTION_STORE_ERRORS: tuple[type[BaseException], ...] = (
    OSError,
    ValueError,
    RuntimeError,
    NotImplementedError,
    sqlite3.Error,
    *((_PsycopgError,) if isinstance(_PsycopgError, type) else ()),
)
_PROFILE_LOOKUP_ERRORS: tuple[type[BaseException], ...] = (
    ExecutionProfileNotFound,
    ValueError,
)
_EXECUTION_REPO_CACHE_LOCK = threading.Lock()
_EXECUTION_REPO_CACHE: dict[tuple[str, str, str], tuple[tuple[int, int] | None, Any]] = {}
_EXECUTION_REPO_CACHE_MAX = 32

UNCONFINED_RESOLUTION = OperationResolutionV1(
    tool_id=UNCONFINED_EXECUTION_TOOL_ID,
    operation=UNCONFINED_EXECUTION_OPERATION,
    level=AccessLevel.FULL,
    source=ClassificationSource.TRUSTED,
)

SKILL_SCANS_DIRNAME = "skill_scans"
_MAX_PREFLIGHT_SCRIPT_BYTES = 2 * 1024 * 1024
_SSH_CONNECT_FUNCTIONS = frozenset(
    {
        "open_execution_ssh_session",
        "read_execution_ssh_session",
        "write_execution_ssh_session",
        "resize_execution_ssh_session",
        "run_execution_ssh_command",
        "get_execution_ssh_command",
        "enroll_execution_ssh_key",
        "run_execution_ssh_sudo",
        "upload_execution_ssh_bundle",
    }
)

_RawPathItem = tuple[str | Path, bool, bool | None]
_PathPlanner = Callable[[Any, WorkspaceScope, Mapping[str, Any]], tuple[_RawPathItem, ...]]


def _safe_int(value: Any) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def _shell_item_passes_early_checks(
    item: Any,
    *,
    default_work_dir: str | None,
    scope: WorkspaceScope | None,
    layout: Any,
    data_folders: Any,
) -> tuple[bool, bool]:
    """Return ``(syntax_ok, reaches_code_access)`` for one shell command entry."""

    try:
        cmd_str, cmd_opts = validate_shell_command(item)
    except ValueError:
        return False, False
    if blocked_credential_command(cmd_str) or loopback_target(cmd_str):
        return True, False
    if scope is not None and default_work_dir is not None:
        try:
            cmd_work_dir = resolve_shell_work_dir_in_scope(
                default_work_dir,
                cmd_opts.get("work_dir"),
                scope=scope,
                layout=layout,
                data_folders=data_folders,
                shares_decided=False,
            )
            validate_shell_command_path_tokens_in_scope(
                cmd_str,
                cwd=cmd_work_dir,
                scope=scope,
                layout=layout,
                data_folders=data_folders,
                shares_decided=False,
            )
        except (PermissionError, ValueError, OSError):
            return True, False
    return True, True


def _shell_extra_ops(
    args: Mapping[str, Any],
    *,
    agent: Any = None,
    person_id: str | None = None,
) -> tuple[OperationCheck, ...]:
    if args.get("command") is None:
        return ()
    if not parse_bool_arg(args.get("unconfined"), default=False):
        return ()
    if args.get("timeout") is not None:
        try:
            int(args["timeout"])
        except (TypeError, ValueError):
            return ()
    commands = normalize_shell_commands(args.get("command"))
    if not commands:
        return ()

    scope: WorkspaceScope | None = None
    layout: Any = None
    data_folders: Any = ()
    resolved_work_dir: str | None = None
    if agent is not None:
        scope = workspace_scope(workspaces_root(agent), person_id)
        layout = current_instance_layout(agent)
        data_folders = lazy_data_folders(agent)
        try:
            resolved_work_dir = resolve_shell_work_dir_in_scope(
                args.get("work_dir") or str(scope.home),
                None,
                scope=scope,
                layout=layout,
                data_folders=data_folders,
                shares_decided=False,
            )
        except (PermissionError, ValueError, OSError):
            return ()

    parallel = parse_bool_arg(args.get("parallel"), default=False)
    ignore_errors = parse_bool_arg(args.get("ignore_errors"), default=False)
    if parallel:
        reaches = any(
            _shell_item_passes_early_checks(
                item,
                default_work_dir=resolved_work_dir,
                scope=scope,
                layout=layout,
                data_folders=data_folders,
            )[1]
            for item in commands
        )
        if not reaches:
            return ()
        return (OperationCheck(resolution=UNCONFINED_RESOLUTION, hand_on_for_task=True),)

    for item in commands:
        syntax_ok, reaches = _shell_item_passes_early_checks(
            item,
            default_work_dir=resolved_work_dir,
            scope=scope,
            layout=layout,
            data_folders=data_folders,
        )
        if not syntax_ok:
            return ()
        if reaches:
            return (OperationCheck(resolution=UNCONFINED_RESOLUTION, hand_on_for_task=True),)
        if not ignore_errors:
            return ()
    return ()


def _safe_inspect_env_script(
    script_path: Path,
    *,
    env_dir: Path,
    scope: WorkspaceScope,
    layout: Any,
) -> bool:
    """Verify ``script_path`` exists safely without following links and passes syntax/policy inspection."""

    real_home = Path(os.path.realpath(scope.home))
    try:
        rel_parts = script_path.resolve().relative_to(real_home).parts
    except ValueError:
        return False
    try:
        entry = safe_open.entry_status(real_home, rel_parts)
    except (UnsafePath, OSError):
        return False
    if entry is None or not stat.S_ISREG(entry.st_mode):
        return False
    if script_path.suffix != ".py":
        return True
    try:
        raw = safe_open.read_bytes(real_home, rel_parts, max_bytes=_MAX_PREFLIGHT_SCRIPT_BYTES)
        source = raw.decode("utf-8")
    except (UnsafePath, OSError, UnicodeDecodeError):
        return False
    rel_to_env = script_path.resolve().relative_to(env_dir.resolve()).as_posix()
    inspection = inspect_python_source_in_scope(
        source, path=rel_to_env, base_dir=env_dir, scope=scope, layout=layout
    )
    return not inspection.get("errors")


def _python_env_run_passes_early_checks(
    args: Mapping[str, Any],
    *,
    env_dir: Path,
    scope: WorkspaceScope,
    layout: Any,
    data_folders: Any,
) -> bool:
    try:
        run_work_dir = resolve_python_env_path_in_scope(
            env_dir,
            args.get("work_dir"),
            default=".",
            scope=scope,
            layout=layout,
            data_folders=data_folders,
            for_write=False,
            shares_decided=False,
        )
    except (PermissionError, ValueError, OSError):
        return False

    command_text = str(args.get("command") or "").strip()
    if command_text:
        try:
            tokens, script_index = parse_python_env_command(command_text)
        except ValueError:
            return False
        executable = tokens[0]
        if "/" in executable or "\\" in executable:
            try:
                resolve_python_env_path_in_scope(
                    env_dir,
                    str(run_work_dir / executable)
                    if not Path(executable).expanduser().is_absolute()
                    else executable,
                    default=".",
                    scope=scope,
                    layout=layout,
                    data_folders=data_folders,
                    for_write=False,
                    shares_decided=False,
                )
            except (PermissionError, ValueError, OSError):
                return False
        script_arg = tokens[script_index]
        script_raw = (
            script_arg
            if Path(script_arg).expanduser().is_absolute()
            else str(run_work_dir / script_arg)
        )
        try:
            target = resolve_python_env_path_in_scope(
                env_dir,
                script_raw,
                default=DEFAULT_PYTHON_CODE_PATH,
                scope=scope,
                layout=layout,
                data_folders=data_folders,
                for_write=False,
                shares_decided=False,
            )
        except (PermissionError, ValueError, OSError):
            return False
        return _safe_inspect_env_script(target, env_dir=env_dir, scope=scope, layout=layout)

    try:
        normalize_python_env_args(args.get("args"))
        target = resolve_python_env_path_in_scope(
            env_dir,
            args.get("path"),
            default=DEFAULT_PYTHON_CODE_PATH,
            scope=scope,
            layout=layout,
            data_folders=data_folders,
            for_write=False,
            shares_decided=False,
        )
    except (PermissionError, ValueError, OSError):
        return False
    return _safe_inspect_env_script(target, env_dir=env_dir, scope=scope, layout=layout)


def _python_env_extra_ops(
    args: Mapping[str, Any],
    *,
    agent: Any = None,
    person_id: str | None = None,
    context_id: str | None = None,
) -> tuple[OperationCheck, ...]:
    action = normalize_python_env_action(args.get("action"))
    if action not in PYTHON_ENV_UNCONFINED_ACTIONS:
        return ()
    if not parse_bool_arg(args.get("unconfined"), default=False):
        return ()

    if action == "install":
        try:
            packages = normalize_python_env_packages(args.get("packages"))
        except ValueError:
            return ()
        if not packages:
            return ()
    elif action == "run":
        command_text = str(args.get("command") or "").strip()
        if command_text:
            try:
                parse_python_env_command(command_text)
            except ValueError:
                return ()
        else:
            try:
                normalize_python_env_args(args.get("args"))
            except ValueError:
                return ()

    if agent is None:
        raw_env_name = str(args.get("env_name") or "").strip()
        if raw_env_name and not safe_python_env_slug(raw_env_name):
            return ()
        return (OperationCheck(resolution=UNCONFINED_RESOLUTION, hand_on_for_task=True),)

    try:
        slug = resolve_python_env_slug(args.get("env_name"), context_id=context_id)
    except ValueError:
        return ()
    scope = workspace_scope(workspaces_root(agent), person_id)
    if not scope.home.is_dir():
        return ()
    if action == "run":
        env_dir = scope.home / PERSON_PYTHON_ENVS_DIRNAME / slug
        if not _python_env_run_passes_early_checks(
            args,
            env_dir=env_dir,
            scope=scope,
            layout=current_instance_layout(agent),
            data_folders=lazy_data_folders(agent),
        ):
            return ()
    return (OperationCheck(resolution=UNCONFINED_RESOLUTION, hand_on_for_task=True),)


def _aar_review_extra_ops(
    catalog: ToolCatalog,
    args: Mapping[str, Any],
    *,
    agent: Any = None,
    person_id: str | None = None,
) -> tuple[OperationCheck, ...]:
    if agent is not None and getattr(agent, "named_agent_type", None) != TEAM_ARCHITECT_AGENT_TYPE:
        return ()
    parsed_status = parse_after_action_report_review_status(args.get("status"))
    if parsed_status is not AfterActionReportReviewStatus.SAVED_TO_KNOWLEDGE:
        return ()
    review_id = str(args.get("review_id") or "")
    report_id = str(args.get("report_id") or "")
    if not (review_id or report_id):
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
    if agent is not None:
        tasks = getattr(agent, "task_manager", None)
        if (
            tasks is not None
            and getattr(tasks, "operations_runtime", None) is not None
            and hasattr(tasks, "get_after_action_report_review")
        ):
            review, error = lookup_pending_aar_review_for_lesson(
                agent,
                person_id=person_id,
                review_id=review_id,
                report_id=report_id,
            )
            if error is not None or review is None or not aar_review_matches_person(review, person_id):
                return ()
    resolution = catalog.resolve_function("knowledge_write", {"page": lesson.page})
    return (OperationCheck(resolution=resolution, hand_on_for_task=True),)


def _execution_owner_scope(agent: Any, person_id: str | None) -> OwnerScopeV1 | None:
    team_id = str(getattr(agent, "team_id", "") or "").strip()
    if not team_id:
        return None
    return OwnerScopeV1(
        scope_kind=OwnerScopeKind.USER if person_id else OwnerScopeKind.TEAM,
        owner_id=person_id or team_id,
        team_id=team_id,
    )


def _log_plan_failure(
    *,
    function: str,
    step: str,
    exc: BaseException,
    session_id: str = "",
    job_id: str = "",
    revision_id: str = "",
) -> None:
    logger.warning(
        "Execution access pre-tool planner could not inspect %s; falling back to default checks. "
        "event=call_access_plan_failed function=%s step=%s session_id=%s job_id=%s revision_id=%s error=%s",
        step,
        function,
        step,
        session_id or "-",
        job_id or "-",
        revision_id or "-",
        type(exc).__name__,
    )


def _sqlite_file_identity(path: str) -> tuple[int, int] | None:
    if not path:
        return None
    try:
        st = os.stat(path)
    except OSError:
        return None
    return (st.st_dev, st.st_ino)


def _cached_execution_repository(storage_settings: Any) -> tuple[tuple[str, str, str], Any]:
    backend = str(getattr(storage_settings, "backend", "") or "")
    sqlite_path = str(getattr(storage_settings, "sqlite_path", "") or "")
    postgres_dsn = str(getattr(storage_settings, "postgres_dsn", "") or "")
    key = (backend, sqlite_path, postgres_dsn)
    with _EXECUTION_REPO_CACHE_LOCK:
        cached = _EXECUTION_REPO_CACHE.get(key)
        if cached is not None:
            cached_identity, cached_repo = cached
            if backend != STORAGE_BACKEND_SQLITE or (
                cached_identity is not None and _sqlite_file_identity(sqlite_path) == cached_identity
            ):
                return key, cached_repo
    repo = create_execution_control_repository(storage_settings)
    identity = _sqlite_file_identity(sqlite_path) if backend == STORAGE_BACKEND_SQLITE else None
    with _EXECUTION_REPO_CACHE_LOCK:
        if len(_EXECUTION_REPO_CACHE) >= _EXECUTION_REPO_CACHE_MAX and key not in _EXECUTION_REPO_CACHE:
            _EXECUTION_REPO_CACHE.pop(next(iter(_EXECUTION_REPO_CACHE)))
        _EXECUTION_REPO_CACHE[key] = (identity, repo)
    return key, repo


def _evict_execution_repository(key: tuple[str, str, str]) -> None:
    with _EXECUTION_REPO_CACHE_LOCK:
        _EXECUTION_REPO_CACHE.pop(key, None)


def _load_execution_store(
    agent: Any,
    *,
    function: str,
    session_id: str = "",
    job_id: str = "",
    revision_id: str = "",
) -> tuple[Any, tuple[str, str, str], Any] | None:
    from assistant_gateway.config import GatewayInstanceConfig

    configured_path = str(getattr(agent, "instance_config_path", "") or "").strip()
    if not configured_path:
        return None
    try:
        config = GatewayInstanceConfig.load_for_process(configured_path)
    except _CONFIG_LOAD_ERRORS as exc:
        _log_plan_failure(
            function=function,
            step="load_config",
            exc=exc,
            session_id=session_id,
            job_id=job_id,
            revision_id=revision_id,
        )
        return None
    if not config.execution_control.enabled:
        return None
    try:
        cache_key, repo = _cached_execution_repository(config.resolve_manager_storage_settings())
    except _EXECUTION_STORE_ERRORS as exc:
        _log_plan_failure(
            function=function,
            step="open_repository",
            exc=exc,
            session_id=session_id,
            job_id=job_id,
            revision_id=revision_id,
        )
        return None
    return config, cache_key, repo


def _execution_revision_is_local(
    agent: Any,
    *,
    function: str,
    person_id: str | None,
    revision_id: str = "",
    job_id: str = "",
) -> bool:
    if agent is None:
        return False
    owner = _execution_owner_scope(agent, person_id)
    if owner is None:
        return False
    clean_revision_id = revision_id.strip()
    clean_job_id = job_id.strip()
    loaded = _load_execution_store(
        agent,
        function=function,
        job_id=clean_job_id,
        revision_id=clean_revision_id,
    )
    if loaded is None:
        return False
    config, cache_key, repo = loaded
    target_revision_id = clean_revision_id
    try:
        if not target_revision_id and clean_job_id:
            job = repo.get_job(team_id=owner.team_id, job_id=clean_job_id)
            if job is None or job.owner != owner:
                return False
            target_revision_id = job.revision_id
        if not target_revision_id:
            return False
        revision = repo.get_revision(team_id=owner.team_id, revision_id=target_revision_id)
    except _EXECUTION_STORE_ERRORS as exc:
        _evict_execution_repository(cache_key)
        _log_plan_failure(
            function=function,
            step="read_revision",
            exc=exc,
            job_id=clean_job_id,
            revision_id=target_revision_id or clean_revision_id,
        )
        return False
    if revision is None or revision.owner != owner:
        return False
    try:
        profiles = ExecutionProfileRegistry(config.execution_control.profiles)
        profile = profiles.require(profile_id=revision.profile_id, profile_digest=revision.profile_digest)
    except _PROFILE_LOOKUP_ERRORS as exc:
        _log_plan_failure(
            function=function,
            step="resolve_profile",
            exc=exc,
            job_id=clean_job_id,
            revision_id=target_revision_id,
        )
        return False
    return profile.backend is ExecutionBackendKind.LOCAL


def _execution_job_extra_ops(
    catalog: ToolCatalog,
    function: str,
    args: Mapping[str, Any],
    *,
    agent: Any = None,
    person_id: str | None = None,
) -> tuple[OperationCheck, ...]:
    if function == "create_execution_job":
        if not parse_bool_arg(args.get("activate"), default=False):
            return ()
        checks: list[OperationCheck] = [
            OperationCheck(
                resolution=catalog.resolve_function(function, args),
                hand_on_for_task=False,
                lasting_only=True,
            )
        ]
        if _execution_revision_is_local(
            agent,
            function=function,
            person_id=person_id,
            revision_id=str(args.get("revision_id") or ""),
        ):
            checks.append(
                OperationCheck(
                    resolution=UNCONFINED_RESOLUTION,
                    hand_on_for_task=False,
                    lasting_only=True,
                )
            )
        return tuple(checks)
    if function == "set_execution_job_enabled":
        if not parse_bool_arg(args.get("enabled"), default=False):
            return ()
        checks = [
            OperationCheck(
                resolution=catalog.resolve_function(function, args),
                hand_on_for_task=False,
                lasting_only=True,
            )
        ]
        if _execution_revision_is_local(
            agent,
            function=function,
            person_id=person_id,
            job_id=str(args.get("job_id") or ""),
        ):
            checks.append(
                OperationCheck(
                    resolution=UNCONFINED_RESOLUTION,
                    hand_on_for_task=False,
                    lasting_only=True,
                )
            )
        return tuple(checks)
    return ()


def _ssh_session_held_checks(
    catalog: ToolCatalog,
    agent: Any,
    *,
    function: str,
    person_id: str | None,
    session_id: str,
) -> tuple[OperationCheck, ...] | None:
    """Return held-access checks required by ``session_id``, or None when falling back to conservative defaults."""

    if agent is None or not session_id:
        return None
    owner = _execution_owner_scope(agent, person_id)
    if owner is None:
        return None
    loaded = _load_execution_store(agent, function=function, session_id=session_id)
    if loaded is None:
        return None
    _config, cache_key, repo = loaded
    try:
        session = repo.get_interactive_session(team_id=owner.team_id, session_id=session_id)
        enrolled_target = (
            repo.get_ssh_target(team_id=owner.team_id, target_id=session.target.target_id)
            if session is not None and session.target.target_id is not None
            else None
        )
    except _EXECUTION_STORE_ERRORS as exc:
        _evict_execution_repository(cache_key)
        _log_plan_failure(
            function=function,
            step="read_interactive_session",
            exc=exc,
            session_id=session_id,
        )
        return None
    if session is None or session.owner != owner or session.connect_activation is None:
        return None
    connect_mode = session.connect_activation.approval.mode
    if connect_mode is ChangeApprovalMode.AGREEMENT:
        return None
    checks: list[OperationCheck] = []
    if connect_mode is ChangeApprovalMode.HELD_ACCESS:
        holder_task_id = session.connect_activation.holder.task_id
        checks.append(
            OperationCheck(
                resolution=catalog.resolve_function("create_execution_ssh_session"),
                hand_on_for_task=False,
                lasting_only=(holder_task_id is None),
                allow_one_time=False,
                task_id_override=holder_task_id,
            )
        )
    if (
        enrolled_target is not None
        and enrolled_target.activation is not None
        and enrolled_target.activation.approval.mode is ChangeApprovalMode.HELD_ACCESS
    ):
        target_task_id = enrolled_target.activation.holder.task_id
        checks.append(
            OperationCheck(
                resolution=catalog.resolve_function("plan_execution_ssh_target"),
                hand_on_for_task=False,
                lasting_only=(target_task_id is None),
                allow_one_time=False,
                task_id_override=target_task_id,
            )
        )
    return tuple(checks)


def _ssh_session_extra_ops(
    catalog: ToolCatalog,
    function: str,
    args: Mapping[str, Any],
    *,
    agent: Any = None,
    person_id: str | None = None,
) -> tuple[OperationCheck, ...]:
    session_id = str(args.get("session_id") or "").strip()
    planned = _ssh_session_held_checks(
        catalog,
        agent,
        function=function,
        person_id=person_id,
        session_id=session_id,
    )
    if planned is not None:
        return planned
    return (
        OperationCheck(
            resolution=catalog.resolve_function("create_execution_ssh_session"),
            hand_on_for_task=False,
            lasting_only=False,
            allow_one_time=False,
            task_id_override=None,
        ),
    )


def extra_operation_checks(
    catalog: ToolCatalog,
    function: str,
    arguments: Mapping[str, Any] | None,
    *,
    agent: Any = None,
    person_id: str | None = None,
    context_id: str | None = None,
) -> tuple[OperationCheck, ...]:
    """Secondary operation checks that ``function`` will decide inside the tool."""

    args = arguments if isinstance(arguments, Mapping) else {}
    if function == "shell":
        return _shell_extra_ops(args, agent=agent, person_id=person_id)
    if function == "python_env":
        return _python_env_extra_ops(args, agent=agent, person_id=person_id, context_id=context_id)
    if function == "resolve_after_action_report_review":
        return _aar_review_extra_ops(catalog, args, agent=agent, person_id=person_id)
    if function in {"create_execution_job", "set_execution_job_enabled"}:
        return _execution_job_extra_ops(catalog, function, args, agent=agent, person_id=person_id)
    if function in _SSH_CONNECT_FUNCTIONS:
        return _ssh_session_extra_ops(catalog, function, args, agent=agent, person_id=person_id)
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
        action = str(args.get("action") or "stat").strip().lower()
        if action == "manifest":
            items.append((resolved / "manifest.json", False, True))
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


def _plan_upload_execution_ssh_bundle(
    _agent: Any, _scope: WorkspaceScope, args: Mapping[str, Any]
) -> tuple[_RawPathItem, ...]:
    raw_value = args.get("paths_json")
    if isinstance(raw_value, str):
        text = raw_value.strip()
        if not text:
            return ()
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            return ()
    else:
        return ()
    if not isinstance(parsed, list) or not parsed or not all(isinstance(item, str) for item in parsed):
        return ()
    items: list[_RawPathItem] = []
    for raw_item in parsed:
        cleaned = raw_item.strip()
        if not cleaned:
            return ()
        items.append((cleaned, False, None))
    return tuple(items)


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
    "upload_execution_ssh_bundle": _plan_upload_execution_ssh_bundle,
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
    only when authorization is on and either primary checks would spend a
    one-time grant or the agent holds an unspent one-time folder/file grant for
    the task. When a tool operates inside a subtree beneath a predicted folder
    (such as ``python_envs/<slug>/``), blocks on the predicted folder or its
    parents are caught here before spending any one-time grant; blocks strictly
    below the predicted folder are caught only by the in-tool decision, which
    logs ``event=unplanned_in_tool_decision``.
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
