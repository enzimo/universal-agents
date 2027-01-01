"""Pre-tool access check planner for agent calls that run more than one decision.

Some agent tool calls perform a second access decision inside the tool after
the pre-tool hook runs:

- Operation-level second decisions (bundled into ``AccessService.decide_all``):
  - ``shell`` (``unconfined=true``) -> ``code:unconfined`` (``FULL``), only
    after the same cheap command/policy/work_dir checks ``shell`` runs first;
  - ``python_env`` (``action`` in ``{"install", "run"}`` and ``unconfined=true``)
    -> ``code:unconfined`` (``FULL``), only after the same cheap env/package/
    script/syntax checks ``python_env`` runs first;
  - ``resolve_after_action_report_review`` (``status="saved_to_knowledge"``)
    -> ``knowledge_write`` (``fn:knowledge``, ``WRITE``), only after the same
    manager-only, input, and pending-review/person checks the tool runs first;
  - ``exa_search``, ``exa_get_contents``, ``brave_web_search_artifact``,
    ``brave_llm_context_artifact``, and ``capture_web_screenshot`` -> their
    backing broker HTTP tool check (``http:exa``, ``http:brave-search``,
    ``http:crawl4ai`` classified from the actual URL path including any
    configured ``CRAWL4AI_BASE_URL`` path prefix) marked
    ``broker_claimable=True``, only after the same input checks that decide
    whether the broker is called;
  - ``set_up_tools`` -> ``procedure:tool_setup#status`` (``READ``) marked
    ``broker_claimable=True``, only when the call will reach the broker (after
    the same team-lead, person/task, level, stored-run, and ``1..12``
    setup-order checks that decide whether the broker is called; a resumed call
    that finds its stored setup run makes no broker call and is decided on
    ``fn:tool_setup`` alone).
- Execution/SSH pre-consume guard checks (``execution_guard_check_for_call``,
  invoked via ``AccessService.decide_all(..., before_consume=...)`` whenever
  the call would spend one or more one-time grants):
  - ``create_execution_job`` (``activate=true``) and
    ``set_execution_job_enabled`` (``enabled=true``) -> calls the real
    ``ExecutionAccessGuard.require_authority`` on the activation the tool would
    build (any one-time-only caller is already rejected there before
    ``require_host_execution`` can be reached);
  - SSH session tools (``open_execution_ssh_session``,
    ``read_execution_ssh_session``, ``write_execution_ssh_session``,
    ``resize_execution_ssh_session``, ``run_execution_ssh_command``,
    ``enroll_execution_ssh_key``, ``run_execution_ssh_sudo``, and
    ``upload_execution_ssh_bundle``) -> calls the real
    ``ExecutionAccessGuard.require_ssh_capability`` with an
    ``SSHCallerContext`` built from the verified identity and the session,
    delegation, revocation, and enrolled-target records read directly from the
    execution repository. ``get_execution_ssh_command`` is intentionally
    excluded because ``runtime_hosting.ssh.SSHBroker.get_command`` decides
    whether to call ``require_ssh_capability`` from in-memory tracked command
    state (finished commands check only command ownership metadata regardless
    of session status), which the planner cannot observe. When exact inputs
    cannot be built (for example a missing session, revision, or job, or
    invalid arguments), no check is added and the tool/broker reports its own
    error.
- Folder-level second decisions: every file-using tool that calls
  ``custom_tools.file_access`` (including ``upload_execution_ssh_bundle``'s
  ``paths_json`` workspace bundle reads). When the tool's primary operation (or
  an extra operation check) would spend a one-time grant, or when either side
  (agent or person) holds an unspent one-time folder/file grant for the task,
  ``AccessService.decide_all`` evaluates these folder checks lazily via
  ``extra_checks_if_consuming`` so all one-time grants across operations and
  folders commit atomically under the call's ``operation_id`` or stay unspent
  on refusal. When primary checks are covered by lasting/standard grants and no
  one-time folder grant is active for the task, folder checks remain in
  ``custom_tools.file_access`` so its lasting allow cache is unaffected.

All path resolution and ``FolderCheck`` construction delegate to
``custom_tools.path_rules``, and all argument normalization/input-validation
guards delegate to ``access_control.call_arg_rules``, keeping one source of truth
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
from collections.abc import Callable, Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

import yaml

try:
    from psycopg import Error as _PsycopgError
except ImportError:  # pragma: no cover - psycopg is installed in runtime environments
    _PsycopgError = None  # type: ignore[assignment]

from access_catalog.catalog import FUNCTION_BACKING_BROKER_TOOLS, ToolCatalog
from access_catalog.http_routes import classify_http_request
from ua_kernel import safe_open
from access_control.decisions import (
    UNCONFINED_EXECUTION_OPERATION,
    UNCONFINED_EXECUTION_TOOL_ID,
    FolderCheck,
    PlannedFolderChecks,
    OperationCheck,
)
from access_control.entities import AgentPrincipal, PersonPrincipal, operation_id
from ua_kernel.safe_open import UnsafePath
from custom_messages.contracts.attachment_paths import extract_attachment_paths
from config_loader import get_config
from custom_messages.records.tool_setup_runs import run_id_for
from custom_messages.contracts.access_v2 import (
    AccessDecisionV1,
    AccessLevel,
    ChangeApprovalMode,
    ChangeApprovalRecordV1,
    ClassificationSource,
    GrantV1,
    OperationResolutionV1,
)
from custom_messages.contracts.runtime_v1 import TEAM_ARCHITECT_AGENT_TYPE
from custom_messages.enums import AfterActionReportReviewStatus
from access_control.call_arg_rules.common import (
    parse_bool_arg,
    parse_json_string_list,
    validate_start_char,
)
from access_control.call_arg_rules.knowledge_aar import (
    KnowledgeLesson,
    aar_review_matches_person,
    is_report_site_kind,
    lesson_problem,
    lookup_pending_aar_review_for_lesson,
    parse_after_action_report_review_status,
)
from access_control.call_arg_rules.python_env import (
    DEFAULT_PYTHON_CODE_PATH,
    PYTHON_ENV_ACTIONS,
    PYTHON_ENV_UNCONFINED_ACTIONS,
    normalize_python_env_action,
    normalize_python_env_args,
    normalize_python_env_packages,
    parse_python_env_command,
    resolve_python_env_slug,
    safe_python_env_slug,
)
from access_control.call_arg_rules.shell import (
    blocked_credential_command,
    loopback_target,
    normalize_shell_commands,
    validate_shell_command,
)
from access_control.call_arg_rules.tool_setup import (
    TOOL_SETUP_BROKER_ACTION,
    TOOL_SETUP_BROKER_PROVIDER,
    TOOL_SETUP_MAX_TOOLS,
    normalize_tool_setup_ids,
    parse_tool_setup_level,
)
from access_control.call_arg_rules.web_research import (
    BRAVE_LLM_CONTEXT_URL,
    BRAVE_WEB_SEARCH_URL,
    CRAWL4AI_CRAWL_PATH,
    EXA_CONTENTS_URL,
    EXA_SEARCH_URL,
    brave_llm_context_reaches_broker,
    brave_web_search_reaches_broker,
    exa_search_input_error,
    normalize_exa_urls,
    screenshot_reaches_broker,
)
from custom_agents._ports import FOLDER_POLICY_PORT, WORKSPACE_SCOPE_PORT
from ua_kernel.ports.folder_sandbox import PlannedFolderChecksView
from access_control.execution_authorization import (
    ExecutionAccessGuard,
    ExecutionAuthorizationDenied,
    SSHCallerContext,
    SSHCapability,
)
from custom_messages.contracts.execution_v1 import (
    AccessHolderV1,
    ActivationRecordV2,
    ExecutionActivationKind,
    OwnerScopeKind,
    OwnerScopeV1,
    SSHSecretRecipe,
    utc_now,
)
from ua_kernel.ssh_network import MAX_PTY_WRITE_BYTES
from access_control.call_arg_rules.ssh_sudo import validate_sudo_call_args
from ua_kernel.instance_layout import (
    PERSON_PYTHON_ENVS_DIRNAME,
    PERSON_RESEARCH_DIRNAME,
    PERSON_UPLOADS_DIRNAME,
    WorkspaceScope,
    workspace_scope,
)
from runtime_settings.services import configured_crawl4ai_base_url
from storage.execution_control_repository import create_execution_control_repository
from storage.tool_setup_run_repository import run_repository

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

UNCONFINED_RESOLUTION = OperationResolutionV1(
    tool_id=UNCONFINED_EXECUTION_TOOL_ID,
    operation=UNCONFINED_EXECUTION_OPERATION,
    level=AccessLevel.FULL,
    source=ClassificationSource.TRUSTED,
)

SKILL_SCANS_DIRNAME = "skill_scans"
_MAX_PREFLIGHT_SCRIPT_BYTES = 2 * 1024 * 1024
_EXECUTION_TOOL_ID = "fn:execution_control"
_EXECUTION_JOB_FUNCTIONS = frozenset({"create_execution_job", "set_execution_job_enabled"})
# ``get_execution_ssh_command`` is intentionally absent: the broker decides
# whether to call ``require_ssh_capability(CONNECT)`` from in-memory tracked
# command state (finished commands skip the guard regardless of session status).
_SSH_FUNCTION_CAPABILITIES: dict[str, SSHCapability] = {
    "open_execution_ssh_session": SSHCapability.CONNECT,
    "read_execution_ssh_session": SSHCapability.CONNECT,
    "resize_execution_ssh_session": SSHCapability.CONNECT,
    "write_execution_ssh_session": SSHCapability.TYPING,
    "run_execution_ssh_command": SSHCapability.COMMAND,
    "enroll_execution_ssh_key": SSHCapability.PASSWORD_BOOTSTRAP,
    "run_execution_ssh_sudo": SSHCapability.BROKER_SUDO,
    "upload_execution_ssh_bundle": SSHCapability.WORKSPACE_TRANSFER,
}
_SSH_CONNECT_FUNCTIONS = frozenset(_SSH_FUNCTION_CAPABILITIES)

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
            cmd_work_dir = FOLDER_POLICY_PORT.require().resolve_shell_work_dir_in_scope(
                default_work_dir,
                cmd_opts.get("work_dir"),
                scope=scope,
                layout=layout,
                data_folders=data_folders,
                shares_decided=False,
            )
            FOLDER_POLICY_PORT.require().validate_shell_command_path_tokens_in_scope(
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
        scope = workspace_scope(FOLDER_POLICY_PORT.require().workspaces_root(agent), person_id)
        layout = WORKSPACE_SCOPE_PORT.require().current_instance_layout(agent)
        data_folders = FOLDER_POLICY_PORT.require().lazy_data_folders(agent)
        try:
            resolved_work_dir = FOLDER_POLICY_PORT.require().resolve_shell_work_dir_in_scope(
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
    inspection = FOLDER_POLICY_PORT.require().inspect_python_source_in_scope(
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
        run_work_dir = FOLDER_POLICY_PORT.require().resolve_python_env_path_in_scope(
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
                FOLDER_POLICY_PORT.require().resolve_python_env_path_in_scope(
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
            target = FOLDER_POLICY_PORT.require().resolve_python_env_path_in_scope(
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
        target = FOLDER_POLICY_PORT.require().resolve_python_env_path_in_scope(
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
    scope = workspace_scope(FOLDER_POLICY_PORT.require().workspaces_root(agent), person_id)
    if not scope.home.is_dir():
        return ()
    if action == "run":
        env_dir = scope.home / PERSON_PYTHON_ENVS_DIRNAME / slug
        if not _python_env_run_passes_early_checks(
            args,
            env_dir=env_dir,
            scope=scope,
            layout=WORKSPACE_SCOPE_PORT.require().current_instance_layout(agent),
            data_folders=FOLDER_POLICY_PORT.require().lazy_data_folders(agent),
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
        if tasks is not None and getattr(tasks, "operations_runtime", None) is not None:
            if getattr(tasks, "after_action_report_coordinator", None) is None:
                logger.warning(
                    "TaskManager is missing after_action_report_coordinator while checking AAR review access. "
                    "event=call_access_checks_missing_aar_coordinator review_id=%s report_id=%s",
                    review_id,
                    report_id,
                )
            else:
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


def _create_scheduled_job_extra_ops(
    catalog: ToolCatalog,
    args: Mapping[str, Any],
) -> tuple[OperationCheck, ...]:
    """Bundle ``fn:schedule_kind_defaults`` (write) when ``create_scheduled_job(remember=True)`` (C63)."""

    if not parse_bool_arg(args.get("remember"), default=False):
        return ()
    resolution = catalog.resolve_function("manage_schedule_kind_defaults", {"action": "set"})
    return (OperationCheck(resolution=resolution, hand_on_for_task=False),)


class _PostConsumeStoreView:
    """Read-only view of ``AccessRepository`` reflecting grants about to be decremented by one use."""

    def __init__(self, store: Any, pending_grant_ids: frozenset[str]) -> None:
        self._store = store
        self._pending = pending_grant_ids

    def _project(self, grant: GrantV1) -> GrantV1:
        if grant.grant_id in self._pending and grant.uses_remaining is not None:
            return grant.model_copy(update={"uses_remaining": max(0, grant.uses_remaining - 1)})
        return grant

    def for_subjects(self, team_id: str, subjects: Any) -> list[GrantV1]:
        return [self._project(grant) for grant in self._store.for_subjects(team_id, subjects)]

    def get(self, grant_id: str) -> GrantV1 | None:
        grant = self._store.get(grant_id)
        return self._project(grant) if grant is not None else None

    def get_many(self, grant_ids: Any) -> dict[str, GrantV1]:
        return {
            grant_id: self._project(grant)
            for grant_id, grant in self._store.get_many(grant_ids).items()
        }

    def __getattr__(self, name: str) -> Any:
        return getattr(self._store, name)


def _execution_guard(access: Any, pending_grant_ids: frozenset[str]) -> ExecutionAccessGuard:
    """Build ``ExecutionAccessGuard`` using ``access`` projected past ``pending_grant_ids``."""

    service = access.service
    assert service is not None
    if pending_grant_ids:
        service = replace(
            service,
            store=_PostConsumeStoreView(service.store, pending_grant_ids),  # type: ignore[arg-type]
        )
    return ExecutionAccessGuard(
        authorization_enabled=access.enabled,
        access=service,
        catalogs=access.catalogs,
    )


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
        "Execution access pre-tool planner could not inspect %s; skipping pre-check so the in-tool guard decides. "
        "event=call_access_plan_failed function=%s step=%s session_id=%s job_id=%s revision_id=%s error=%s",
        step,
        function,
        step,
        session_id or "-",
        job_id or "-",
        revision_id or "-",
        type(exc).__name__,
    )


def _load_execution_store(
    agent: Any,
    *,
    function: str,
    session_id: str = "",
    job_id: str = "",
    revision_id: str = "",
) -> tuple[Any, Any] | None:
    from runtime_settings.instance_config import GatewayInstanceConfig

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
        repo = create_execution_control_repository(config.resolve_manager_storage_settings())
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
    return config, repo


def _parse_sudo_recipe_if_valid(args: Mapping[str, Any]) -> tuple[bool, SSHSecretRecipe | None]:
    """Validate ``run_execution_ssh_sudo`` arguments through ``validate_sudo_call_args``."""

    raw_params = str(args.get("recipe_params_json") or "").strip()
    recipe_params: dict[str, Any] | None = None
    if raw_params:
        try:
            loaded = json.loads(raw_params)
        except json.JSONDecodeError:
            return False, None
        if not isinstance(loaded, dict):
            return False, None
        recipe_params = dict(loaded)
    try:
        validated = validate_sudo_call_args(
            command=args.get("command"),
            secret_recipe=args.get("secret_recipe"),
            recipe_params=recipe_params,
            extra_secret_field=args.get("extra_secret_field"),
        )
    except (ValueError, PermissionError):
        return False, None
    return True, validated.secret_recipe


def _check_execution_job_guard(
    *,
    agent: Any,
    guard: ExecutionAccessGuard,
    principal: AgentPrincipal,
    person: PersonPrincipal | None,
    task_id: str | None,
    function: str,
    resolution: OperationResolutionV1,
    args: Mapping[str, Any],
) -> AccessDecisionV1 | None:
    if principal.agent_type != TEAM_ARCHITECT_AGENT_TYPE:
        return None
    if function == "create_execution_job":
        if not parse_bool_arg(args.get("activate"), default=False):
            return None
        clean_revision_id = str(args.get("revision_id") or "").strip()
        if not clean_revision_id:
            return None
        clean_job_id = ""
    elif function == "set_execution_job_enabled":
        if not parse_bool_arg(args.get("enabled"), default=False):
            return None
        clean_job_id = str(args.get("job_id") or "").strip()
        if not clean_job_id:
            return None
        clean_revision_id = ""
    else:
        return None

    person_id = person.person_id if person is not None else None
    owner = _execution_owner_scope(agent, person_id)
    if owner is None:
        return None
    loaded = _load_execution_store(
        agent, function=function, job_id=clean_job_id, revision_id=clean_revision_id
    )
    if loaded is None:
        return None
    config, repo = loaded
    job = None
    target_revision_id = clean_revision_id
    try:
        if clean_job_id:
            job = repo.get_job(team_id=owner.team_id, job_id=clean_job_id)
            if job is None or job.owner != owner:
                return None
            target_revision_id = job.revision_id
        revision = repo.get_revision(team_id=owner.team_id, revision_id=target_revision_id)
    except _EXECUTION_STORE_ERRORS as exc:
        _log_plan_failure(
            function=function,
            step="read_revision",
            exc=exc,
            job_id=clean_job_id,
            revision_id=target_revision_id,
        )
        return None
    if revision is None or revision.owner != owner:
        return None

    now = utc_now()
    holder = AccessHolderV1(
        agent_id=principal.agent_id,
        agent_type=principal.agent_type,
        person_id=person_id,
        person_roles=tuple(person.roles) if person is not None else (),
        task_id=principal.work_id or task_id,
    )
    activation = ActivationRecordV2.build(
        kind=ExecutionActivationKind.RUN,
        resource_id=job.job_id if job is not None else "preflight",
        resource_digest=revision.revision_digest,
        generation=(job.generation + 1) if job is not None else 1,
        owner=owner,
        operation=operation_id(_EXECUTION_TOOL_ID, function),
        holder=holder,
        approval=ChangeApprovalRecordV1(
            mode=ChangeApprovalMode.HELD_ACCESS,
            approved_by=principal.agent_type,
            approved_at_utc=now,
        ),
        activated_at_utc=now,
        expires_at_utc=job.expires_at_utc if job is not None else None,
    )
    # before_consume runs only when a one-time fn:execution_control grant would
    # be spent (so no lasting grant covers it). require_authority evaluates
    # held_access with task_id=None and therefore refuses before
    # require_host_execution can ever be reached; when lasting fn:execution_control
    # is held, the hook spends nothing and the tool's own guard enforces
    # require_host_execution.
    try:
        guard.require_authority(activation)
    except ExecutionAuthorizationDenied as exc:
        return AccessDecisionV1(
            allowed=False,
            tool_id=resolution.tool_id,
            operation=resolution.operation,
            level=resolution.level,
            reason=str(exc),
            next_step=(
                f"Call request_access with tool_id={_EXECUTION_TOOL_ID!r}, "
                f"level={resolution.level.value!r}, and lifetime='until_revoked' (or 'until'), "
                f"saying why you need it; a person who can give {resolution.level.value} access "
                f"to {_EXECUTION_TOOL_ID} decides."
            ),
        )
    return None


def _check_ssh_session_guard(
    *,
    agent: Any,
    guard: ExecutionAccessGuard,
    principal: AgentPrincipal,
    person: PersonPrincipal | None,
    function: str,
    resolution: OperationResolutionV1,
    args: Mapping[str, Any],
) -> AccessDecisionV1 | None:
    capability = _SSH_FUNCTION_CAPABILITIES.get(function)
    if capability is None:
        return None
    session_id = str(args.get("session_id") or "").strip()
    if not session_id:
        return None
    if function == "write_execution_ssh_session":
        if len(str(args.get("text") or "").encode("utf-8")) > MAX_PTY_WRITE_BYTES:
            return None
    elif function == "run_execution_ssh_command":
        if not str(args.get("command") or "").strip():
            return None
    secret_recipe: SSHSecretRecipe | None = None
    if function == "run_execution_ssh_sudo":
        valid_sudo, secret_recipe = _parse_sudo_recipe_if_valid(args)
        if not valid_sudo:
            return None

    person_id = person.person_id if person is not None else None
    owner = _execution_owner_scope(agent, person_id)
    if owner is None:
        return None
    loaded = _load_execution_store(agent, function=function, session_id=session_id)
    if loaded is None:
        return None
    config, repo = loaded
    if not config.execution_control.ssh.enabled:
        return None
    try:
        session = repo.get_interactive_session(team_id=owner.team_id, session_id=session_id)
        # Match secure_tool_broker.execution_ssh._require_owned_session:
        # USER-scoped sessions require the matching person_id; TEAM-scoped
        # sessions are reachable by any person in the same team.
        if session is None or session.owner.team_id != owner.team_id:
            return None
        if session.owner.scope_kind is OwnerScopeKind.USER and session.owner.owner_id != person_id:
            return None
        interaction = repo.get_ssh_interaction(team_id=owner.team_id, session_id=session.session_id)
        revocation = repo.get_interactive_session_revocation(
            team_id=owner.team_id, session_id=session.session_id
        )
        enrolled_target = (
            repo.get_ssh_target(team_id=owner.team_id, target_id=session.target.target_id)
            if session.target.target_id is not None
            else None
        )
    except _EXECUTION_STORE_ERRORS as exc:
        _log_plan_failure(
            function=function,
            step="read_interactive_session",
            exc=exc,
            session_id=session_id,
        )
        return None

    caller = SSHCallerContext(
        agent_type=principal.agent_type,
        task_id=principal.work_id,
        person_id=person_id,
    )
    try:
        guard.require_ssh_capability(
            session,
            interaction,
            capability=capability,
            caller=caller,
            enrolled_target=enrolled_target,
            session_revocation=revocation,
            allow_password_bootstrap_setting=config.execution_control.ssh.allow_password_bootstrap,
            secret_recipe=secret_recipe,
        )
    except ExecutionAuthorizationDenied as exc:
        return AccessDecisionV1(
            allowed=False,
            tool_id=resolution.tool_id,
            operation=resolution.operation,
            level=resolution.level,
            reason=str(exc),
            next_step=(
                f"Check the SSH session's held access, delegation, and revocation state before calling {function}."
            ),
        )
    return None


def has_execution_guard_check(function: str) -> bool:
    """Whether ``function`` runs an in-tool/broker ``ExecutionAccessGuard`` check."""

    return function in _EXECUTION_JOB_FUNCTIONS or function in _SSH_CONNECT_FUNCTIONS


def execution_guard_check_for_call(
    *,
    agent: Any,
    access: Any,
    principal: AgentPrincipal,
    person: PersonPrincipal | None,
    task_id: str | None,
    function: str,
    resolution: OperationResolutionV1,
    arguments: Mapping[str, Any] | None,
    pending_grant_ids: frozenset[str],
) -> AccessDecisionV1 | None:
    """Run the real ``ExecutionAccessGuard`` check before spending any one-time grant.

    Returns a refused ``AccessDecisionV1`` when ``ExecutionAccessGuard`` raises
    ``ExecutionAuthorizationDenied``, or ``None`` when the guard allows or exact
    inputs cannot be built (leaving the in-tool or broker guard to report its
    own error).
    """

    if agent is None or access is None or access.service is None:
        return None
    args = arguments if isinstance(arguments, Mapping) else {}
    guard = _execution_guard(access, pending_grant_ids)
    if function in _EXECUTION_JOB_FUNCTIONS:
        return _check_execution_job_guard(
            agent=agent,
            guard=guard,
            principal=principal,
            person=person,
            task_id=task_id,
            function=function,
            resolution=resolution,
            args=args,
        )
    if function in _SSH_CONNECT_FUNCTIONS:
        return _check_ssh_session_guard(
            agent=agent,
            guard=guard,
            principal=principal,
            person=person,
            function=function,
            resolution=resolution,
            args=args,
        )
    return None


def _validate_selected_tool_args(
    selected_tool: Any,
    args: Mapping[str, Any],
    *,
    function: str,
    agent: Any = None,
) -> tuple[bool, Mapping[str, Any]]:
    """Run ``args`` through Strands' ``selected_tool._metadata.validate_input`` when available.

    Returns ``(False, args)`` when Strands input validation rejects the call
    (so the tool function will not run and no backing broker check is needed),
    or ``(True, validated_args)`` with the exact converted values the tool
    receives. When ``selected_tool`` is ``None`` (direct ``decide_call`` or
    unit calls), quietly falls back to ``(True, args)``. When a non-``None``
    ``selected_tool`` lacks a callable ``_metadata.validate_input`` or returns
    a non-mapping, logs ``event=backing_check_input_unvalidated`` before
    falling back to ``(True, args)``.
    """

    if selected_tool is None:
        return True, args
    metadata = getattr(selected_tool, "_metadata", None)
    validate = getattr(metadata, "validate_input", None)
    if not callable(validate):
        logger.warning(
            "Selected tool has no Strands _metadata.validate_input; backing-check planner "
            "falling back to raw arguments. event=backing_check_input_unvalidated "
            "function=%s agent_id=%s tool_type=%s reason=missing_validator",
            function,
            getattr(agent, "id", None) or "-",
            type(selected_tool).__name__,
        )
        return True, args
    try:
        validated = validate(dict(args))
    except ValueError:
        return False, args
    if isinstance(validated, Mapping):
        return True, validated
    logger.warning(
        "Selected tool validator returned non-mapping (%s); backing-check planner "
        "falling back to raw arguments. event=backing_check_input_unvalidated "
        "function=%s agent_id=%s tool_type=%s reason=non_mapping_result",
        type(validated).__name__,
        function,
        getattr(agent, "id", None) or "-",
        type(selected_tool).__name__,
    )
    return True, args


def _broker_http_extra_op(
    catalog: ToolCatalog,
    tool_id: str,
    method: str,
    url_or_path: str,
) -> tuple[OperationCheck, ...]:
    tool = catalog.tools.get(tool_id)
    if tool is None:
        return ()
    resolution = classify_http_request(tool, method, url_or_path)
    return (OperationCheck(resolution=resolution, hand_on_for_task=True, broker_claimable=True),)


def _exa_search_extra_ops(catalog: ToolCatalog, args: Mapping[str, Any]) -> tuple[OperationCheck, ...]:
    if exa_search_input_error(args.get("query"), args.get("num_results")) is not None:
        return ()
    return _broker_http_extra_op(catalog, FUNCTION_BACKING_BROKER_TOOLS["exa_search"], "POST", EXA_SEARCH_URL)


def _exa_get_contents_extra_ops(catalog: ToolCatalog, args: Mapping[str, Any]) -> tuple[OperationCheck, ...]:
    if not normalize_exa_urls(args.get("urls")):
        return ()
    return _broker_http_extra_op(catalog, FUNCTION_BACKING_BROKER_TOOLS["exa_get_contents"], "POST", EXA_CONTENTS_URL)


def _brave_web_search_extra_ops(catalog: ToolCatalog, args: Mapping[str, Any]) -> tuple[OperationCheck, ...]:
    if not brave_web_search_reaches_broker(args.get("query"), args.get("safesearch", "moderate")):
        return ()
    return _broker_http_extra_op(
        catalog, FUNCTION_BACKING_BROKER_TOOLS["brave_web_search_artifact"], "GET", BRAVE_WEB_SEARCH_URL
    )


def _brave_llm_context_extra_ops(catalog: ToolCatalog, args: Mapping[str, Any]) -> tuple[OperationCheck, ...]:
    if not brave_llm_context_reaches_broker(args.get("query"), args.get("context_threshold_mode", "balanced")):
        return ()
    return _broker_http_extra_op(
        catalog, FUNCTION_BACKING_BROKER_TOOLS["brave_llm_context_artifact"], "GET", BRAVE_LLM_CONTEXT_URL
    )


def _capture_web_screenshot_extra_ops(catalog: ToolCatalog, args: Mapping[str, Any]) -> tuple[OperationCheck, ...]:
    if not screenshot_reaches_broker(
        url=args.get("url"),
        width_px=args.get("width_px", 1280),
        height_px=args.get("height_px", 720),
        wait_seconds=args.get("wait_seconds", 2.0),
        wait_for_images=args.get("wait_for_images", False),
    ):
        return ()
    try:
        full_url = f"{configured_crawl4ai_base_url(get_config())}{CRAWL4AI_CRAWL_PATH}"
    except ValueError:
        return ()
    return _broker_http_extra_op(
        catalog, FUNCTION_BACKING_BROKER_TOOLS["capture_web_screenshot"], "POST", full_url
    )


def _has_stored_tool_setup_run(
    agent: Any,
    *,
    team_id: str | None,
    task_id: str | None,
    tool_use_id: str | None,
) -> bool:
    """Whether ``set_up_tools`` already stored a run for ``(team, task, tool_use_id)`` (resume skips the broker)."""

    if agent is None or not team_id or not task_id or not tool_use_id:
        return False
    try:
        return run_repository(agent).get(run_id_for(team_id, task_id, tool_use_id)) is not None
    except Exception as exc:  # noqa: BLE001 - fail closed: plan broker check if run lookup fails
        logger.warning(
            "Could not check for an existing tool setup run; keeping broker backing check. "
            "event=tool_setup_run_lookup_failed agent_id=%s task_id=%s tool_use_id=%s error_type=%s",
            getattr(agent, "id", None) or "-",
            task_id,
            tool_use_id,
            type(exc).__name__,
        )
        return False


def _set_up_tools_extra_ops(
    catalog: ToolCatalog,
    args: Mapping[str, Any],
    *,
    agent: Any = None,
    person_id: str | None = None,
    team_id: str | None = None,
    task_id: str | None = None,
    tool_use_id: str | None = None,
) -> tuple[OperationCheck, ...]:
    if agent is not None:
        if not bool(getattr(agent, "is_team_lead", False)):
            return ()
        if not person_id or not task_id:
            return ()
    try:
        parse_tool_setup_level(args.get("level", "read"))
    except ValueError:
        return ()
    wanted = normalize_tool_setup_ids(args.get("tool_ids"))
    if not wanted:
        return ()
    if _has_stored_tool_setup_run(agent, team_id=team_id, task_id=task_id, tool_use_id=tool_use_id):
        return ()
    ordered = catalog.setup_order(wanted)
    if not ordered or len(ordered) > TOOL_SETUP_MAX_TOOLS:
        return ()
    resolution = catalog.resolve_broker_action(TOOL_SETUP_BROKER_PROVIDER, TOOL_SETUP_BROKER_ACTION, {})
    return (OperationCheck(resolution=resolution, hand_on_for_task=True, broker_claimable=True),)


_BROKER_HTTP_EXTRA_OPS: dict[str, Callable[[ToolCatalog, Mapping[str, Any]], tuple[OperationCheck, ...]]] = {
    "exa_search": _exa_search_extra_ops,
    "exa_get_contents": _exa_get_contents_extra_ops,
    "brave_web_search_artifact": _brave_web_search_extra_ops,
    "brave_llm_context_artifact": _brave_llm_context_extra_ops,
    "capture_web_screenshot": _capture_web_screenshot_extra_ops,
}


def extra_operation_checks(
    catalog: ToolCatalog,
    function: str,
    arguments: Mapping[str, Any] | None,
    *,
    agent: Any = None,
    person_id: str | None = None,
    team_id: str | None = None,
    context_id: str | None = None,
    task_id: str | None = None,
    selected_tool: Any = None,
    tool_use_id: str | None = None,
) -> tuple[OperationCheck, ...]:
    """Secondary Cedar operation checks that ``function`` will decide inside the tool or broker."""

    args = arguments if isinstance(arguments, Mapping) else {}
    if function == "shell":
        return _shell_extra_ops(args, agent=agent, person_id=person_id)
    if function == "python_env":
        return _python_env_extra_ops(args, agent=agent, person_id=person_id, context_id=context_id)
    if function == "resolve_after_action_report_review":
        return _aar_review_extra_ops(catalog, args, agent=agent, person_id=person_id)
    if function == "create_scheduled_job":
        return _create_scheduled_job_extra_ops(catalog, args)
    if function == "set_up_tools":
        valid, checked_args = _validate_selected_tool_args(
            selected_tool, args, function=function, agent=agent
        )
        if not valid:
            return ()
        return _set_up_tools_extra_ops(
            catalog,
            checked_args,
            agent=agent,
            person_id=person_id,
            team_id=team_id,
            task_id=task_id,
            tool_use_id=tool_use_id,
        )
    broker_http_planner = _BROKER_HTTP_EXTRA_OPS.get(function)
    if broker_http_planner is not None:
        valid, checked_args = _validate_selected_tool_args(
            selected_tool, args, function=function, agent=agent
        )
        if not valid:
            return ()
        return broker_http_planner(catalog, checked_args)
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
    try:
        validate_start_char(args.get("start_char", 0))
    except ValueError:
        return ()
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
    paths, coerce_error = extract_attachment_paths(args.get("attachments"))
    if coerce_error or not paths:
        return ()
    return tuple((raw_path, False, None) for _index, raw_path in paths)


def _plan_web_artifact_inspect(
    _agent: Any, scope: WorkspaceScope, args: Mapping[str, Any]
) -> tuple[_RawPathItem, ...]:
    path = _non_empty_str(args.get("path"))
    if not path:
        return ()
    items: list[_RawPathItem] = [(path, False, True)]
    try:
        resolved = FOLDER_POLICY_PORT.require().resolve_in_scope(path, scope)
    except (OSError, ValueError):
        return tuple(items)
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
    if not isinstance(raw_value, str):
        return ()
    try:
        parsed = parse_json_string_list(raw_value, field_name="paths_json")
    except (json.JSONDecodeError, ValueError):
        return ()
    if not parsed:
        return ()
    return tuple((cleaned, False, None) for raw_item in parsed if (cleaned := raw_item.strip()))


def _ssh_bundle_blank_entry_error(args: Mapping[str, Any]) -> str | None:
    raw_value = args.get("paths_json")
    if not isinstance(raw_value, str):
        return None
    try:
        parsed = parse_json_string_list(raw_value, field_name="paths_json")
    except (json.JSONDecodeError, ValueError):
        return None
    if any(not item.strip() for item in parsed):
        return "paths_json entries must be non-empty workspace paths."
    return None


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
    # Checking WRITE on env_dir as a folder (is_file=False) covers blocks on home, python_envs/,
    # and env_dir itself via Cedar's parent hierarchy; blocks strictly below env_dir are caught
    # by the in-tool decision, which logs event=unplanned_in_tool_decision.
    return (
        (envs_dir, True, True),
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


def folder_check_plan_for_call(
    agent: Any,
    person_id: str | None,
    function: str,
    arguments: Mapping[str, Any] | None,
    *,
    context_id: str | None = None,
) -> PlannedFolderChecksView:
    """Predict normalized ``FolderCheck`` values and any local invalid-path failure for ``function``."""

    planner = _FOLDER_CHECK_PLANNERS.get(function)
    if planner is None:
        return PlannedFolderChecks()
    args = arguments if isinstance(arguments, Mapping) else {}
    scope = workspace_scope(FOLDER_POLICY_PORT.require().workspaces_root(agent), person_id)
    raw_items = (
        _plan_python_env(agent, scope, args, context_id=context_id)
        if function == "python_env"
        else planner(agent, scope, args)
    )
    plan = (
        FOLDER_POLICY_PORT.require().plan_folder_checks_detailed(
            raw_items,
            scope=scope,
            layout=WORKSPACE_SCOPE_PORT.require().current_instance_layout(agent),
            data_folders=FOLDER_POLICY_PORT.require().configured_data_folders(agent),
            shares_decided=True,
        )
        if raw_items
        else PlannedFolderChecks()
    )
    if function == "upload_execution_ssh_bundle" and plan.invalid_reason is None:
        blank_err = _ssh_bundle_blank_entry_error(args)
        if blank_err is not None:
            return PlannedFolderChecks(checks=plan.checks, invalid_reason=blank_err)
    return plan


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
    one-time grant or either side (agent or person) holds an unspent one-time
    folder/file grant for the task. When a tool operates inside a subtree beneath a predicted folder
    (such as ``python_envs/<slug>/``), blocks on the predicted folder or its
    parents are caught here before spending any one-time grant; blocks strictly
    below the predicted folder are caught only by the in-tool decision, which
    logs ``event=unplanned_in_tool_decision``.
    """

    return folder_check_plan_for_call(
        agent,
        person_id,
        function,
        arguments,
        context_id=context_id,
    ).checks


__all__ = [
    "SKILL_SCANS_DIRNAME",
    "UNCONFINED_RESOLUTION",
    "execution_guard_check_for_call",
    "extra_operation_checks",
    "folder_check_plan_for_call",
    "folder_checks_for_call",
    "has_execution_guard_check",
    "has_folder_checks",
]
