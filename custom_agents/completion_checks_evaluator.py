"""Worker-side trusted evaluator for delegated task completion checks (Protocol 1.9)."""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError
import contextvars
import json
import logging
from typing import Any

from custom_agents._ports import SANDBOX_WORKSPACE_IO_PORT, TURN_CONTEXT_PORT
from custom_messages.contracts import completion_checks_v1 as cc
from ua_kernel.ports.folder_sandbox import PathPolicyError
from ua_kernel.ports.identity import IdentityRejected

logger = logging.getLogger(__name__)
MAX_JSON_CHECK_BYTES = 1 * 1024 * 1024
CHECK_TIME_LIMIT_SECONDS = 2.0
ONE_TIME_ACCESS_ONLY_REASON = "Access was for one use only."
_LINK_REASON = "Path is a link or has several hard links; give the real file."
_OUTSIDE_REASON = "Path is outside the folders this worker may use."
_POLICY_ERRORS: dict[str, tuple[cc.CompletionCheckOutcomeKind, str]] = {
    "not_a_regular_file": (cc.OUTCOME_FAILED, "Path is not a regular file."),
    "not_a_folder": (cc.OUTCOME_FAILED, "File does not exist."),
    "link_not_followed": (cc.OUTCOME_NOT_CHECKED, _LINK_REASON),
    "several_hard_links": (cc.OUTCOME_NOT_CHECKED, _LINK_REASON),
    "workspace_path_denied": (cc.OUTCOME_NOT_CHECKED, _OUTSIDE_REASON),
    "person_workspace_denied": (cc.OUTCOME_NOT_CHECKED, _OUTSIDE_REASON),
    "protected_runtime_control_denied": (cc.OUTCOME_NOT_CHECKED, _OUTSIDE_REASON),
}


def _out(
    c: cc.CompletionCheckV1, outcome: cc.CompletionCheckOutcomeKind, reason: str | None = None
) -> cc.CompletionCheckOutcomeV1:
    return cc.make_completion_check_outcome(c.id, c.kind, outcome, reason=reason)


def _reject_json_constant(token: str) -> None:
    raise ValueError(f"Non-standard JSON constant {token!r}")


def _warn_check_error(task_id: str, c: cc.CompletionCheckV1, exc: BaseException) -> None:
    err_no = f" errno={exc.errno}" if isinstance(exc, OSError) and exc.errno is not None else ""
    logger.warning("event=completion_check_error task_id=%s check_id=%s kind=%s error_type=%s%s", task_id, c.id, c.kind, type(exc).__name__, err_no)


def _unverified_task_person_reason(agent: Any, c: cc.CompletionCheckV1, *, task_id: str) -> str | None:
    """Fail closed when the task carries or claims a person/schedule identity that cannot be verified."""
    from custom_agents.access_runtime import _active_identity, _claimed_person_id, runtime_access

    if not TURN_CONTEXT_PORT.is_bound() or agent is None:
        return None
    port = TURN_CONTEXT_PORT.require()
    _, meta = port.active_task_context(agent)
    if port.active_signed_task_context(agent) is None and port.active_schedule_run(agent) is None and _claimed_person_id(meta) is None:
        return None
    try:
        _active_identity(agent, runtime_access(agent))
        return None
    except (IdentityRejected, RuntimeError) as exc:
        _warn_check_error(task_id, c, exc)
        return "Task person could not be verified."


def _eval_file(
    c: cc.FileNonemptyCheckV1 | cc.JsonFileCheckV1, *, agent: Any, task_id: str, max_json_bytes: int
) -> cc.CompletionCheckOutcomeV1:
    if unverified := _unverified_task_person_reason(agent, c, task_id=task_id):
        return _out(c, cc.OUTCOME_NOT_CHECKED, unverified)
    io = SANDBOX_WORKSPACE_IO_PORT.require()
    try:
        if isinstance(c, cc.FileNonemptyCheckV1):
            _, st = io.file_inspect_regular(c.path, agent=agent, include_one_time=False)
            return _out(c, cc.OUTCOME_PASSED) if st.st_size > 0 else _out(c, cc.OUTCOME_FAILED, "File is empty.")
        _, raw = io.file_read_bytes(c.path, max_bytes=max_json_bytes, agent=agent, include_one_time=False)
    except FileNotFoundError:
        return _out(c, cc.OUTCOME_FAILED, "File does not exist.")
    except PathPolicyError as exc:
        code = exc.reason_code or ""
        if code == "file_too_large":
            return _out(c, cc.OUTCOME_NOT_CHECKED, f"File exceeds the {max_json_bytes}-byte JSON check limit.")
        if code == "access_denied":
            msg = ONE_TIME_ACCESS_ONLY_REASON if ONE_TIME_ACCESS_ONLY_REASON in str(exc) else "Worker does not have access to check this file."
            return _out(c, cc.OUTCOME_NOT_CHECKED, msg)
        return _out(c, *_POLICY_ERRORS.get(code, (cc.OUTCOME_NOT_CHECKED, "File path could not be checked safely.")))
    except OSError as exc:
        _warn_check_error(task_id, c, exc)
        return _out(c, cc.OUTCOME_NOT_CHECKED, "File could not be read.")
    try:
        parsed = json.loads(raw.decode("utf-8"), parse_constant=_reject_json_constant, parse_int=str)
    except UnicodeDecodeError:
        return _out(c, cc.OUTCOME_FAILED, "File is not valid UTF-8 JSON.")
    except RecursionError:
        return _out(c, cc.OUTCOME_NOT_CHECKED, "JSON nesting is too deep to check.")
    except (json.JSONDecodeError, ValueError):
        return _out(c, cc.OUTCOME_FAILED, "File is not valid JSON.")
    if c.required_keys:
        if not isinstance(parsed, dict):
            return _out(c, cc.OUTCOME_FAILED, "JSON root must be an object to check required keys.")
        if missing := [k for k in c.required_keys if k not in parsed]:
            return _out(c, cc.OUTCOME_FAILED, f"Missing required JSON keys: {', '.join(missing)}.")
    return _out(c, cc.OUTCOME_PASSED)


def evaluate_completion_checks(
    checks: Sequence[cc.CompletionCheckV1],
    *,
    agent: Any,
    task_id: str,
    max_json_bytes: int = MAX_JSON_CHECK_BYTES,
    time_limit_seconds: float = CHECK_TIME_LIMIT_SECONDS,
) -> tuple[cc.CompletionCheckOutcomeV1, ...]:
    """Evaluate delegated completion checks in trusted code and log safe structured outcomes."""
    outcomes: list[cc.CompletionCheckOutcomeV1] = []
    timeout = max(0.01, time_limit_seconds)
    for c in checks:
        if isinstance(c, cc.UnsupportedCompletionCheckV1):
            res = _out(c, cc.OUTCOME_NOT_CHECKED, c.reason)
        else:
            pool = ThreadPoolExecutor(max_workers=1)
            try:
                fut = pool.submit(contextvars.copy_context().run, lambda ch=c: _eval_file(ch, agent=agent, task_id=task_id, max_json_bytes=max_json_bytes))
                res = fut.result(timeout=timeout)
            except FutureTimeoutError as exc:
                _warn_check_error(task_id, c, exc)
                res = _out(c, cc.OUTCOME_NOT_CHECKED, "Timed out while checking the file.")
            except Exception as exc:  # noqa: BLE001 - trusted evaluator fails closed
                _warn_check_error(task_id, c, exc)
                res = _out(c, cc.OUTCOME_NOT_CHECKED, "File could not be checked.")
            finally:
                pool.shutdown(wait=False, cancel_futures=True)
        logger.info("event=completion_check_evaluated task_id=%s check_id=%s kind=%s outcome=%s", task_id, c.id, c.kind, res.outcome)
        outcomes.append(res)
    return tuple(outcomes)
