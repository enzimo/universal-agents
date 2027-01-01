"""Worker-side trusted evaluator for delegated task completion checks (Protocol 1.9)."""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError
import contextvars
import json
import logging
from typing import Any

from custom_agents._ports import SANDBOX_WORKSPACE_IO_PORT
from custom_messages.contracts import completion_checks_v1 as cc
from ua_kernel.ports.folder_sandbox import PathPolicyError

logger = logging.getLogger(__name__)
MAX_JSON_CHECK_BYTES = 1 * 1024 * 1024
CHECK_TIME_LIMIT_SECONDS = 2.0
ONE_TIME_ACCESS_ONLY_REASON = "Access was for one use only."
_LINK_REASON = "Path is a link or has several hard links; give the real file."
_OUTSIDE_REASON = "Path is outside the folders this worker may use."
_POLICY_ERRORS: dict[str, tuple[cc.CompletionCheckOutcomeKind, str]] = {
    "not_a_regular_file": (cc.OUTCOME_FAILED, "Path is not a regular file."),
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


def _eval_file(
    c: cc.FileNonemptyCheckV1 | cc.JsonFileCheckV1, *, agent: Any, max_json_bytes: int
) -> cc.CompletionCheckOutcomeV1:
    io = SANDBOX_WORKSPACE_IO_PORT.require()
    try:
        if isinstance(c, cc.FileNonemptyCheckV1):
            _, st = io.file_inspect_regular(c.path, agent=agent, include_one_time=False)
            if st.st_size > 0:
                return _out(c, cc.OUTCOME_PASSED)
            return _out(c, cc.OUTCOME_FAILED, "File is empty.")
        _, raw = io.file_read_bytes(
            c.path, max_bytes=max_json_bytes, agent=agent, include_one_time=False
        )
    except FileNotFoundError:
        return _out(c, cc.OUTCOME_FAILED, "File does not exist.")
    except PathPolicyError as exc:
        code = exc.reason_code or ""
        if code == "file_too_large":
            return _out(
                c,
                cc.OUTCOME_NOT_CHECKED,
                f"File exceeds the {max_json_bytes}-byte JSON check limit.",
            )
        if code == "access_denied":
            msg = (
                ONE_TIME_ACCESS_ONLY_REASON
                if ONE_TIME_ACCESS_ONLY_REASON in str(exc)
                else "Worker does not have access to check this file."
            )
            return _out(c, cc.OUTCOME_NOT_CHECKED, msg)
        kind, msg = _POLICY_ERRORS.get(
            code, (cc.OUTCOME_NOT_CHECKED, "File path could not be checked safely.")
        )
        return _out(c, kind, msg)
    except OSError:
        return _out(c, cc.OUTCOME_NOT_CHECKED, "File could not be read.")
    try:
        parsed = json.loads(raw.decode("utf-8"), parse_constant=_reject_json_constant)
    except UnicodeDecodeError:
        return _out(c, cc.OUTCOME_FAILED, "File is not valid UTF-8 JSON.")
    except (json.JSONDecodeError, ValueError, RecursionError):
        return _out(c, cc.OUTCOME_FAILED, "File is not valid JSON.")
    if c.required_keys:
        if not isinstance(parsed, dict):
            return _out(c, cc.OUTCOME_FAILED, "JSON root must be an object to check required keys.")
        missing = [k for k in c.required_keys if k not in parsed]
        if missing:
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
                fut = pool.submit(
                    contextvars.copy_context().run,
                    lambda ch=c: _eval_file(ch, agent=agent, max_json_bytes=max_json_bytes),
                )
                res = fut.result(timeout=timeout)
            except FutureTimeoutError:
                res = _out(c, cc.OUTCOME_NOT_CHECKED, "Timed out while checking the file.")
            except Exception:  # noqa: BLE001 - trusted evaluator fails closed
                res = _out(c, cc.OUTCOME_NOT_CHECKED, "File could not be checked.")
            finally:
                pool.shutdown(wait=False, cancel_futures=True)
        logger.info(
            "event=completion_check_evaluated task_id=%s check_id=%s kind=%s outcome=%s",
            task_id,
            c.id,
            c.kind,
            res.outcome,
        )
        outcomes.append(res)
    return tuple(outcomes)
