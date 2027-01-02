"""Managed Python environment tool for agent-generated code."""

from __future__ import annotations

import json
import logging
import os
import stat
import shlex
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional

from strands import tool
from strands.types.tools import ToolContext

import custom_tools.file_access as file_access
from custom_tools.file_change_ledger import (
    checked_remove_env_tree,
    checked_write_text,
    file_refusal_result,
)
from storage.change_ledger import ChangeRefused
from access_control.call_arg_rules.common import parse_bool_arg
from access_control.call_arg_rules.python_env import (
    DEFAULT_PYTHON_CODE_PATH as DEFAULT_CODE_PATH,
    PYTHON_ENV_ACTIONS,
    normalize_python_env_action,
    normalize_python_env_args as _normalize_args,
    normalize_python_env_packages as _normalize_packages,
    parse_python_env_command,
    resolve_python_env_slug,
)
from custom_tools.non_interactive_shell import execute_non_interactive_command
from custom_tools.path_policy import ensure_allowed_path
from custom_tools.path_rules import (
    inspect_python_source_in_scope,
    is_same_or_child as _same_or_child,
    lazy_data_folders,
    resolve_python_env_path_in_scope,
)
from custom_tools._ports import (
    RECORD_BUSY_ENRICHMENT_PORT,
    TOOLS_TOOL_STOP_PORT,
    TOOLS_TURN_CONTEXT_PORT,
)
from ua_kernel.ports.tool_stop import ToolStopHandle
from custom_tools.workspace_scope import (
    current_instance_layout,
    current_workspace_scope,
)
from python_env_lifecycle import LAST_USED_FIELD, REQUEST_DEFAULT_FIELD, environment_lock
from ua_kernel.instance_layout import PERSON_PYTHON_ENVS_DIRNAME


logger = logging.getLogger(__name__)

PYTHON_ENV_TOOL_NAME = "python_env"

# Commands run as this code tool (named in access logs). The network comes
# from internet access (custom_agents.code_access), which installing needs.
CODE_PYTHON_TOOL_ID = "code:python"

MANIFEST_SCHEMA_VERSION = 1
DEFAULT_CREATE_TIMEOUT_SECONDS = 120
DEFAULT_INSTALL_TIMEOUT_SECONDS = 900
DEFAULT_RUN_TIMEOUT_SECONDS = 300
MAX_TEXT_RESULT_CHARS = 20000
_TRUNCATION_HEAD_SHARE = 0.4


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _truncate_head_tail(text: str, *, max_chars: int = MAX_TEXT_RESULT_CHARS) -> tuple[str, bool, int, int]:
    """Bound ``text`` to ``max_chars`` while keeping both start and end with an explicit notice.

    Python tracebacks and test failure summaries sit at the end of stderr/stdout, so
    a tail-weighted head+tail window preserves diagnostics instead of dropping them.
    Returns ``(bounded_text, truncated, original_chars, original_bytes)``.
    """

    orig_chars = len(text)
    orig_bytes = len(text.encode("utf-8"))
    if orig_chars <= max_chars:
        return text, False, orig_chars, orig_bytes
    if max_chars <= 0:
        return "", True, orig_chars, orig_bytes

    # Estimate marker width with the upper-bound omitted count so the final string never exceeds max_chars.
    probe = f"\n... [truncated {orig_chars} chars; total {orig_chars} chars ({orig_bytes} bytes)] ...\n"
    available = max_chars - len(probe)
    if available <= 0:
        compact = f"[truncated; total {orig_chars} chars ({orig_bytes} bytes)]"
        return compact[:max_chars], True, orig_chars, orig_bytes

    head_chars = int(available * _TRUNCATION_HEAD_SHARE)
    tail_chars = available - head_chars
    omitted = orig_chars - head_chars - tail_chars
    marker = f"\n... [truncated {omitted} chars; total {orig_chars} chars ({orig_bytes} bytes)] ...\n"
    head = text[:head_chars] if head_chars > 0 else ""
    tail = text[orig_chars - tail_chars :] if tail_chars > 0 else ""
    return f"{head}{marker}{tail}", True, orig_chars, orig_bytes


def _tool_result(status: str, text: str, *, payload: Mapping[str, Any] | None = None) -> dict[str, Any]:
    bounded_text, _truncated, _orig_chars, _orig_bytes = _truncate_head_tail(
        text, max_chars=MAX_TEXT_RESULT_CHARS
    )
    content = [{"text": bounded_text}]
    if payload is not None:
        # Never slice serialized JSON: truncating raw JSON drops trailing keys
        # (exit_code, output, status) and produces invalid JSON before
        # TaskAwareToolResultOffloader can parse or offload it.
        content.append({"text": json.dumps(payload, sort_keys=True, default=str)})
    return {"status": status, "content": content}


def _configured_python_envs_dir() -> Path:
    """Environments live in the task's own folder: one person's are not another's.

    Work that runs for no person keeps its environments in the shared agents/
    folder.
    """

    home = current_workspace_scope().home
    return file_access.locate(home / PERSON_PYTHON_ENVS_DIRNAME, for_write=True).path


def _exists(path: Path) -> bool:
    """Whether a path in the task's folders exists (checked without following links)."""

    return file_access.status(path)[1] is not None


def _safe_env_name(env_name: str | None) -> str:
    context_id: str | None = None
    if not str(env_name or "").strip():
        from custom_agents.access_runtime import verified_context_id

        agent = TOOLS_TURN_CONTEXT_PORT.require().get_agent_ref()
        context_id = verified_context_id(agent) if agent is not None else None
    return resolve_python_env_slug(env_name, context_id=context_id)


def _env_dir(env_name: str | None) -> Path:
    root = _configured_python_envs_dir()
    return file_access.locate(root / _safe_env_name(env_name), for_write=True).path


def _resolve_env_path(env_dir: Path, raw_path: str | None, *, default: str, for_write: bool = False) -> Path:
    agent = TOOLS_TURN_CONTEXT_PORT.require().get_agent_ref()
    return resolve_python_env_path_in_scope(
        env_dir,
        raw_path,
        default=default,
        scope=current_workspace_scope(agent),
        layout=current_instance_layout(agent),
        data_folders=lazy_data_folders(agent),
        for_write=for_write,
        shares_decided=False,
    )


def _relative_to_env(env_dir: Path, path: Path) -> str:
    return path.resolve().relative_to(env_dir.resolve()).as_posix()


def _relative_between(from_dir: Path, target: Path) -> str:
    return os.path.relpath(target.resolve(), from_dir.resolve())


def _venv_python_rel() -> str:
    return ".venv/bin/python"


def _resolve_command_executable(env_dir: Path, run_work_dir: Path, executable: str) -> str:
    if "/" not in executable and "\\" not in executable:
        return executable
    candidate = Path(executable).expanduser()
    if not candidate.is_absolute():
        candidate = run_work_dir / candidate
    resolved = ensure_allowed_path(str(candidate), for_write=False)
    if not _same_or_child(resolved, env_dir):
        raise PermissionError(f"Python command executable is outside env root: {resolved}")
    return _relative_between(run_work_dir, resolved)


def _resolve_command_script(env_dir: Path, run_work_dir: Path, script: str) -> Path:
    if not script.endswith(".py"):
        raise ValueError("python_env command mode only supports Python script files.")
    candidate = Path(script).expanduser()
    if not candidate.is_absolute():
        candidate = run_work_dir / candidate
    resolved = ensure_allowed_path(str(candidate), for_write=False)
    if not _same_or_child(resolved, env_dir):
        raise PermissionError(f"Python command script is outside env root: {resolved}")
    if not _exists(resolved):
        raise FileNotFoundError(f"Python file not found: {resolved}")
    return resolved


def _prepare_python_command(env_dir: Path, *, command: str, run_work_dir: Path) -> tuple[str, dict[str, Any] | None]:
    tokens, script_index = parse_python_env_command(command)
    executable = tokens[0]
    script_path = _resolve_command_script(env_dir, run_work_dir, tokens[script_index])
    inspection = _inspect_file_if_python(script_path, env_dir)
    tokens[0] = _resolve_command_executable(env_dir, run_work_dir, executable)
    tokens[script_index] = _relative_between(run_work_dir, script_path)
    return " ".join(shlex.quote(item) for item in tokens), inspection


def _default_python_executable(explicit: str | None = None) -> str:
    if explicit and str(explicit).strip():
        return str(explicit).strip()
    configured = os.getenv("PYTHON_ENV_PYTHON")
    if configured and configured.strip():
        return configured.strip()
    return "python3"


def _load_manifest(env_dir: Path) -> dict[str, Any]:
    manifest_path = env_dir / "manifest.json"
    try:
        loaded = json.loads(file_access.read_text(manifest_path)[1])
    except FileNotFoundError:
        return {}
    except Exception as exc:
        logger.warning("Failed to load python env manifest. env_dir=%s error=%s", env_dir, exc)
        return {}
    return loaded if isinstance(loaded, dict) else {}


def _write_manifest(env_dir: Path, manifest: Mapping[str, Any]) -> None:
    payload = dict(manifest)
    payload["schema_version"] = MANIFEST_SCHEMA_VERSION
    payload["updated_at"] = _utc_now()
    file_access.write_text(env_dir / "manifest.json", json.dumps(payload, indent=2, sort_keys=True) + "\n")


def _base_manifest(
    env_name: str, env_dir: Path, *, request_default: bool, python_executable: str | None = None,
) -> dict[str, Any]:
    existing = _load_manifest(env_dir)
    now = _utc_now()
    return {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "env_name": env_name,
        "env_dir": str(env_dir),
        "venv_dir": str(env_dir / ".venv"),
        "python_executable": python_executable or existing.get("python_executable") or _default_python_executable(),
        "created_at": existing.get("created_at") or now,
        "updated_at": now,
        "last_action": existing.get("last_action"),
        REQUEST_DEFAULT_FIELD: request_default,
        LAST_USED_FIELD: now,
    }


def _command_result_payload(result: Mapping[str, Any]) -> dict[str, Any]:
    output_text, output_truncated, output_chars, output_bytes = _truncate_head_tail(
        str(result.get("output") or ""), max_chars=MAX_TEXT_RESULT_CHARS
    )
    error_text, error_truncated, error_chars, error_bytes = _truncate_head_tail(
        str(result.get("error") or ""), max_chars=MAX_TEXT_RESULT_CHARS
    )
    payload: dict[str, Any] = {
        "command": result.get("command"),
        "executed_command": result.get("executed_command"),
        "exit_code": result.get("exit_code"),
        "status": result.get("status"),
        "warning": result.get("warning"),
        "output": output_text,
        "error": error_text,
        "sandbox": result.get("sandbox"),
        "sandbox_note": result.get("sandbox_note"),
    }
    if output_truncated:
        payload["output_truncated"] = True
        payload["output_original_chars"] = output_chars
        payload["output_original_bytes"] = output_bytes
    if error_truncated:
        payload["error_truncated"] = True
        payload["error_original_chars"] = error_chars
        payload["error_original_bytes"] = error_bytes
    return payload


def inspect_python_source(
    source: str, *, path: str | None = None, base_dir: Path | None = None
) -> dict[str, Any]:
    """Inspect generated Python source with deterministic lightweight checks.

    ``base_dir`` is the folder the code runs in; relative path literals are
    resolved from it.
    """

    agent = TOOLS_TURN_CONTEXT_PORT.require().get_agent_ref()
    return inspect_python_source_in_scope(
        source,
        path=path,
        base_dir=base_dir,
        scope=current_workspace_scope(agent),
        layout=current_instance_layout(agent),
    )


def _inspect_file_if_python(path: Path, env_dir: Path) -> dict[str, Any] | None:
    if path.suffix != ".py":
        return None
    _location, source = file_access.read_text(path)
    return inspect_python_source(
        source, path=_relative_to_env(env_dir, path), base_dir=env_dir
    )


def _ensure_env_dirs(env_dir: Path) -> None:
    for folder in (env_dir / "src", env_dir / "artifacts"):
        file_access.make_directories(folder)


def _create_env(
    env_name: str,
    env_dir: Path,
    *,
    request_default: bool,
    python_executable: str | None,
    recreate: bool,
    tool_stop: ToolStopHandle | None,
) -> dict[str, Any]:
    if recreate:
        file_access.remove_tree(env_dir)
    _ensure_env_dirs(env_dir)
    manifest = _base_manifest(
        env_name, env_dir, request_default=request_default,
        python_executable=_default_python_executable(python_executable),
    )
    manifest["last_action"] = "create"
    if not _exists(env_dir / ".venv"):
        # Save the captured retention before a long venv command, including
        # after recreation removed the previous manifest. Every subsequent
        # manifest write carries it even if final activity bookkeeping fails.
        _write_manifest(env_dir, manifest)
        create_command = f"{shlex.quote(manifest['python_executable'])} -m venv --copies .venv"
        result = execute_non_interactive_command(
            {"command": create_command, "timeout": DEFAULT_CREATE_TIMEOUT_SECONDS},
            default_work_dir=str(env_dir),
            default_timeout=DEFAULT_CREATE_TIMEOUT_SECONDS,
            code_tool=CODE_PYTHON_TOOL_ID,
            tool_stop=tool_stop,
            tool_name=PYTHON_ENV_TOOL_NAME,
        )
        manifest["last_create_result"] = _command_result_payload(result)
        if result.get("status") != "success":
            _write_manifest(env_dir, {**manifest, "last_action": "create_failed"})
            return {"manifest": manifest, "command_result": _command_result_payload(result)}
    _write_manifest(env_dir, manifest)
    return {"manifest": manifest, "command_result": manifest.get("last_create_result")}


def _install_packages(
    env_dir: Path, packages: Any, *, timeout: int | None, unconfined: bool, tool_stop: ToolStopHandle | None
) -> dict[str, Any]:
    package_args = _normalize_packages(packages)
    if not package_args:
        raise ValueError("install action requires at least one package")
    quoted = " ".join(shlex.quote(item) for item in package_args)
    command = f"{_venv_python_rel()} -m pip install {quoted}"
    result = execute_non_interactive_command(
        {"command": command, "timeout": timeout or DEFAULT_INSTALL_TIMEOUT_SECONDS},
        default_work_dir=str(env_dir),
        default_timeout=timeout or DEFAULT_INSTALL_TIMEOUT_SECONDS,
        code_tool=CODE_PYTHON_TOOL_ID,
        unconfined=unconfined,
        tool_stop=tool_stop,
        tool_name=PYTHON_ENV_TOOL_NAME,
    )
    return {"packages": package_args, "command_result": _command_result_payload(result)}


def _write_file(env_dir: Path, *, raw_path: str | None, content: str) -> dict[str, Any]:
    target = _resolve_env_path(env_dir, raw_path, default=DEFAULT_CODE_PATH, for_write=True)
    checked_write_text(target, content)
    inspection = _inspect_file_if_python(target, env_dir)
    return {
        "path": _relative_to_env(env_dir, target),
        "bytes_written": len(content.encode("utf-8")),
        "inspection": inspection,
    }


def _run(
    env_dir: Path,
    *,
    raw_path: str | None,
    command: str | None,
    args: Any,
    work_dir: str | None,
    timeout: int | None,
    unconfined: bool,
    tool_stop: ToolStopHandle | None,
) -> dict[str, Any]:
    run_work_dir = _resolve_env_path(env_dir, work_dir, default=".", for_write=False)
    inspection = None
    if command and str(command).strip():
        try:
            run_command, inspection = _prepare_python_command(env_dir, command=str(command).strip(), run_work_dir=run_work_dir)
        except (FileNotFoundError, PermissionError, ValueError) as exc:
            return {
                "inspection": None,
                "command_result": {
                    "status": "error",
                    "exit_code": 126,
                    "output": "",
                    "error": str(exc),
                },
            }
        if inspection and inspection.get("errors"):
            return {
                "inspection": inspection,
                "command_result": {
                    "status": "error",
                    "exit_code": 126,
                    "output": "",
                    "error": "Python source inspection failed; fix syntax errors before execution.",
                },
            }
    else:
        target = _resolve_env_path(env_dir, raw_path, default=DEFAULT_CODE_PATH, for_write=False)
        if not _exists(target):
            raise FileNotFoundError(f"Python file not found: {target}")
        inspection = _inspect_file_if_python(target, env_dir)
        if inspection and inspection.get("errors"):
            return {
                "inspection": inspection,
                "command_result": {
                    "status": "error",
                    "exit_code": 126,
                    "output": "",
                    "error": "Python source inspection failed; fix syntax errors before execution.",
                },
            }
        rendered_args = " ".join(shlex.quote(item) for item in _normalize_args(args))
        venv_python = shlex.quote(_relative_between(run_work_dir, env_dir / _venv_python_rel()))
        script = shlex.quote(_relative_between(run_work_dir, target))
        run_command = f"{venv_python} {script}{(' ' + rendered_args) if rendered_args else ''}"

    result = execute_non_interactive_command(
        {"command": run_command, "timeout": timeout or DEFAULT_RUN_TIMEOUT_SECONDS, "work_dir": str(run_work_dir)},
        default_work_dir=str(env_dir),
        default_timeout=timeout or DEFAULT_RUN_TIMEOUT_SECONDS,
        code_tool=CODE_PYTHON_TOOL_ID,
        unconfined=unconfined,
        tool_stop=tool_stop,
        tool_name=PYTHON_ENV_TOOL_NAME,
    )
    return {"inspection": inspection, "command_result": _command_result_payload(result)}


def _list_envs() -> dict[str, Any]:
    root = _configured_python_envs_dir()
    try:
        _location, entries = file_access.list_directory(root)
    except FileNotFoundError:
        return {"root": str(root), "envs": []}
    envs: list[dict[str, Any]] = []
    for name, entry in sorted(entries):
        if not stat.S_ISDIR(entry.st_mode):
            continue  # links are listed as links and skipped
        child = root / name
        manifest = _load_manifest(child)
        envs.append(
            {
                "env_name": manifest.get("env_name") or child.name,
                "env_dir": str(child),
                "created_at": manifest.get("created_at"),
                "updated_at": manifest.get("updated_at"),
                REQUEST_DEFAULT_FIELD: manifest.get(REQUEST_DEFAULT_FIELD, False),
                LAST_USED_FIELD: manifest.get(LAST_USED_FIELD),
                "last_action": manifest.get("last_action"),
                "venv_exists": _exists(child / ".venv"),
            }
        )
    return {"root": str(root), "envs": envs}


@tool(context=True)
def python_env(
    action: str,
    tool_context: ToolContext,
    env_name: Optional[str] = None,
    path: Optional[str] = None,
    content: Optional[str] = None,
    code: Optional[str] = None,
    command: Optional[str] = None,
    packages: Optional[list[str] | str] = None,
    args: Optional[list[str] | str] = None,
    work_dir: Optional[str] = None,
    timeout: Optional[int] = None,
    python_executable: Optional[str] = None,
    recreate: bool = False,
    reason: Optional[str] = None,
    unconfined: bool = False,
    claims_seen: bool = False,
) -> dict[str, Any]:
    """
    Create and use managed Python virtual environments for generated code.

    Omit env_name to use this request's default environment, shared with its
    helpers. Each request and each scheduled run gets its own default. Trusted
    maintenance deletes a default environment as a whole after 7 days without
    use. Give env_name explicitly to reuse an environment across requests and
    keep it until you delete it. Save lasting results outside default envs.

    Actions:
    - `create`: create `python_envs/<env_name>/.venv` plus `src/` and `artifacts/` in
      this task's folder (the person's own folder, or agents/ for work with no person).
    - `write_file`: write UTF-8 text under the env directory; `.py` files are inspected.
    - `inspect`: inspect supplied `code` or a Python file without executing it.
    - `install`: install packages into the env venv with pip. It changes the env, so it
      needs write access to Python environments, and it reaches the package index
      through internet access.
    - `run`: run a Python file with the env interpreter, or a Python script command in the env.
    - `list`: list managed envs.
    - `delete`: delete one managed env.

    Generated files and script commands stay in this task's folders. Commands run
    in the same sandbox as the shell tool: the folders you and the person you work
    for may use, read-only operating-system files and team skills, with no access
    to control files, credentials, databases, other people's folders, or other
    processes. The network is open unless a person blocked internet access for this
    work; a request cannot lift a block, so tell the person.
    OpenShell mode uses its own sandbox. If a task needs more, ask with
    request_access and say exactly why; with tool_id='code:unconfined' approved,
    `install` and `run` accept unconfined=true to run outside the sandbox. If
    another request holds a live claim inside a writable folder, `install` and
    `run` return those claims once before running; pass claims_seen=true to
    proceed after reviewing them.
    """
    # The call counts as running until its commands end, keeps its task (and
    # person) throughout, and its commands stop when the task stops
    # (custom_tools.tool_stop). Nothing runs once the task was stopped.
    with TOOLS_TOOL_STOP_PORT.require().tracked_tool_call(tool_context, PYTHON_ENV_TOOL_NAME) as tool_stop:
        if tool_stop is not None and tool_stop.is_requested():
            return _tool_result("error", "python_env did not run because the task was stopped.")
        return _python_env_action(
            action,
            env_name=env_name,
            path=path,
            content=content,
            code=code,
            command=command,
            packages=packages,
            args=args,
            work_dir=work_dir,
            timeout=timeout,
            python_executable=python_executable,
            recreate=recreate,
            reason=reason,
            unconfined=unconfined,
            claims_seen=claims_seen,
            tool_stop=tool_stop,
        )


def _python_env_action(
    action: str,
    *,
    env_name: Optional[str],
    path: Optional[str],
    content: Optional[str],
    code: Optional[str],
    command: Optional[str],
    packages: Optional[list[str] | str],
    args: Optional[list[str] | str],
    work_dir: Optional[str],
    timeout: Optional[int],
    python_executable: Optional[str],
    recreate: bool,
    reason: Optional[str],
    unconfined: bool,
    claims_seen: bool = False,
    tool_stop: ToolStopHandle | None,
) -> dict[str, Any]:
    """Carry out one python_env action; its commands stop with ``tool_stop``."""

    normalized_action = normalize_python_env_action(action)
    if normalized_action not in PYTHON_ENV_ACTIONS:
        return _tool_result("error", f"Unsupported python_env action: {action}")

    try:
        if normalized_action == "list":
            payload = _list_envs()
            return _tool_result("success", f"Found {len(payload['envs'])} managed Python env(s).", payload=payload)

        if normalized_action in {"run", "install"} and not parse_bool_arg(claims_seen, default=False):
            from custom_agents.code_access import CODE_PYTHON_TOOL_ID
            from custom_tools.path_rules import configured_data_folders

            agent = TOOLS_TURN_CONTEXT_PORT.require().get_agent_ref()
            scope = current_workspace_scope(agent) if agent is not None else current_workspace_scope()
            claim_hold = RECORD_BUSY_ENRICHMENT_PORT.require().check_writable_folder_claims(
                agent,
                scope,
                tool_id=CODE_PYTHON_TOOL_ID,
                unconfined=parse_bool_arg(unconfined, default=False),
                data_folders=configured_data_folders(agent) if agent is not None else (),
            )
            if claim_hold is not None:
                return claim_hold

        safe_name = _safe_env_name(env_name)
        env_dir = _env_dir(safe_name)
        layout = current_instance_layout()
        # Embedded callers with an explicit name have no instance maintenance.
        # Runtime environments share one lock with whole-environment cleanup.
        lock = environment_lock(
            layout, env_dir, cancelled=tool_stop.is_requested if tool_stop is not None else None,
        ) if layout is not None else nullcontext()
        with lock:
            if tool_stop is not None and tool_stop.is_requested():
                return _tool_result("error", "python_env did not run because the task was stopped.")
            # Explicit reuse keeps this directory until deletion. Capture that
            # decision before an action replaces the manifest or recreates it.
            request_default = (
                not bool(str(env_name or "").strip())
                and _load_manifest(env_dir).get(REQUEST_DEFAULT_FIELD) is not False
            )
            try:
                return _python_env_in_directory(
                    normalized_action, safe_name, env_dir, request_default=request_default,
                    path=path, content=content, code=code,
                    command=command, packages=packages, args=args, work_dir=work_dir, timeout=timeout,
                    python_executable=python_executable, recreate=recreate, reason=reason,
                    unconfined=unconfined, tool_stop=tool_stop,
                )
            finally:
                if normalized_action != "delete" and _exists(env_dir):
                    manifest = _load_manifest(env_dir)
                    manifest[REQUEST_DEFAULT_FIELD] = request_default
                    manifest[LAST_USED_FIELD] = _utc_now()
                    _write_manifest(env_dir, manifest)
    except ChangeRefused as refusal:
        return file_refusal_result(refusal)
    except Exception as exc:
        logger.warning(
            "Managed Python env action failed. event=python_env_action_failed action=%s env_name=%s error=%s",
            normalized_action, env_name, exc,
        )
        return _tool_result("error", f"python_env {normalized_action or '<empty>'} failed: {exc}")


def _python_env_in_directory(
    normalized_action: str, safe_name: str, env_dir: Path, *, request_default: bool, path: Optional[str],
    content: Optional[str], code: Optional[str], command: Optional[str],
    packages: Optional[list[str] | str], args: Optional[list[str] | str], work_dir: Optional[str],
    timeout: Optional[int], python_executable: Optional[str], recreate: bool, reason: Optional[str],
    unconfined: bool, tool_stop: ToolStopHandle | None,
) -> dict[str, Any]:
    """One action while the environment's use/cleanup lock is held."""

    if normalized_action == "delete":
        checked_remove_env_tree(env_dir)
        logger.info("Managed Python env deleted. event=python_env_deleted env_name=%s reason=%s", safe_name, reason)
        return _tool_result("success", f"Deleted Python env `{safe_name}`.", payload={"env_name": safe_name})

    if normalized_action == "create":
        payload = _create_env(
            safe_name, env_dir, request_default=request_default,
            python_executable=python_executable, recreate=recreate, tool_stop=tool_stop,
        )
        command_result = payload.get("command_result") or {}
        status = "success" if not command_result or command_result.get("status") == "success" else "error"
        logger.info("Managed Python env create completed. event=python_env_create env_name=%s status=%s", safe_name, status)
        return _tool_result(status, f"Python env `{safe_name}` create status: {status}.", payload=payload)

    if not _exists(env_dir / ".venv"):
        create_payload = _create_env(
            safe_name, env_dir, request_default=request_default,
            python_executable=python_executable, recreate=False, tool_stop=tool_stop,
        )
        command_result = create_payload.get("command_result") or {}
        if command_result and command_result.get("status") != "success":
            return _tool_result("error", f"Failed to create Python env `{safe_name}`.", payload=create_payload)

    manifest = _base_manifest(
        safe_name, env_dir, request_default=request_default, python_executable=python_executable,
    )
    if normalized_action == "install":
        payload = _install_packages(
            env_dir,
            packages,
            timeout=timeout,
            unconfined=parse_bool_arg(unconfined, default=False),
            tool_stop=tool_stop,
        )
    elif normalized_action == "write_file":
        file_content = content if content is not None else code
        if file_content is None:
            raise ValueError("write_file action requires content or code")
        payload = _write_file(env_dir, raw_path=path, content=str(file_content))
    elif normalized_action == "inspect":
        if code is not None:
            payload = {
                "inspection": inspect_python_source(
                    str(code), path=path, base_dir=env_dir
                )
            }
        else:
            target = _resolve_env_path(env_dir, path, default=DEFAULT_CODE_PATH, for_write=False)
            payload = {"inspection": _inspect_file_if_python(target, env_dir)}
            if payload["inspection"] is None:
                raise ValueError("inspect action requires Python code or a .py path")
    else:
        payload = _run(
            env_dir,
            raw_path=path,
            command=command,
            args=args,
            work_dir=work_dir,
            timeout=timeout,
            unconfined=parse_bool_arg(unconfined, default=False),
            tool_stop=tool_stop,
        )

    manifest["last_action"] = normalized_action
    _write_manifest(env_dir, manifest)
    status = "success"
    command_result = payload.get("command_result") if isinstance(payload, dict) else None
    inspection = payload.get("inspection") if isinstance(payload, dict) else None
    if command_result and command_result.get("status") != "success":
        status = "error"
    if inspection and inspection.get("errors"):
        status = "error"
    logger.info(
        "Managed Python env action completed. event=python_env_action env_name=%s action=%s status=%s reason=%s",
        safe_name,
        normalized_action,
        status,
        reason,
    )
    return _tool_result(status, f"Python env `{safe_name}` action `{normalized_action}` completed with status {status}.", payload=payload)
