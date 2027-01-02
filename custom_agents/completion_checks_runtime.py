"""Worker once-per-answer evaluation, lead comparison, and trusted rendering (Protocol 1.9)."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
import logging
from typing import Any

from custom_messages.contracts import completion_checks_v1 as cc
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import ProgressState, is_subtask_terminal_state

logger = logging.getLogger(__name__)
FAILED_CHECKS_MISSING_PREFIX = "Completion checks failed: "
_PASSED_MEANING = {
    cc.CHECK_KIND_FILE_NONEMPTY: "the file exists and is not empty",
    cc.CHECK_KIND_JSON_FILE: "the file is valid JSON",
}
_MISSING_REASON = "No outcome came with the result."
_OUTBOX_KEY = "completion_check_outcomes"
_OUTCOME_ORDER = {cc.OUTCOME_FAILED: 0, cc.OUTCOME_NOT_CHECKED: 1, cc.OUTCOME_PASSED: 2}


def format_outcome_text(o: cc.CompletionCheckOutcomeV1) -> str:
    if o.outcome == cc.OUTCOME_PASSED:
        return f"passed ({_PASSED_MEANING.get(o.kind, 'the check condition was met')})"
    return f"{'failed' if o.outcome == cc.OUTCOME_FAILED else 'not checked'}: {o.reason}"


def format_failed_checks_missing(outcomes: Sequence[cc.CompletionCheckOutcomeV1]) -> str:
    failed = [o for o in outcomes if o.outcome == cc.OUTCOME_FAILED]
    if not failed:
        return ""
    return FAILED_CHECKS_MISSING_PREFIX + "; ".join(
        f"{o.id} ({o.kind}): {o.reason}" for o in failed
    )


def render_worker_completion_checks_section(checks: Sequence[cc.CompletionCheckV1]) -> str:
    """Trusted completion-check criteria shown to a worker when starting a delegated task."""
    lines = ["## Completion checks (verified by trusted code when you finish)"]
    for c in checks:
        if isinstance(c, cc.FileNonemptyCheckV1):
            lines.append(f"- `{c.id}` (`file_nonempty`): `{c.path}` must exist and be non-empty.")
        elif isinstance(c, cc.JsonFileCheckV1):
            keys = f" with top-level keys: {', '.join(c.required_keys)}" if c.required_keys else ""
            lines.append(f"- `{c.id}` (`json_file`): `{c.path}` must be valid JSON{keys}.")
        elif isinstance(c, cc.UnsupportedCompletionCheckV1):
            lines.append(
                f"- `{c.id}` (`{c.kind}`): unsupported by this worker "
                "(will be reported as not checked)."
            )
    lines.append("Relative paths resolve from this task's default working folder.")
    return "\n".join(lines)


def _load_saved_outcomes(
    raw: Any, checks: Sequence[cc.CompletionCheckV1], *, task_id: str
) -> list[cc.CompletionCheckOutcomeV1] | None:
    """Validate saved outbox outcomes; damaged, empty or mismatched data triggers re-evaluation."""
    if raw is None:
        return None
    expected = [(c.id, c.kind) for c in checks]
    try:
        if not isinstance(raw, list) or len(raw) != len(expected):
            raise ValueError("saved_outcome_length_mismatch")
        outcomes = [cc.CompletionCheckOutcomeV1.model_validate(item) for item in raw]
        if [(o.id, o.kind) for o in outcomes] != expected:
            raise ValueError("saved_outcome_key_mismatch")
        return outcomes
    except Exception as exc:  # noqa: BLE001 - damaged saved outcomes must re-evaluate
        logger.warning("event=completion_checks_saved_outcomes_invalid task_id=%s check_id=%s kind=%s error_type=%s", task_id, checks[0].id, checks[0].kind, type(exc).__name__)
        return None


async def apply_worker_completion_checks(
    agent: Any, *, incoming_content: Task, content: Task, record: Any, is_completed: bool, evaluate_fn: Callable[..., tuple[cc.CompletionCheckOutcomeV1, ...]]
) -> tuple[Task, bool]:
    """Evaluate checks once per finished answer (retries reuse saved outcomes); True drops the reply."""
    tm, task_id, checks = agent.task_manager, incoming_content.task_id, incoming_content.completion_checks
    if not checks or not is_completed:
        return content, False
    outcomes = _load_saved_outcomes((record.side_effects or {}).get(_OUTBOX_KEY), checks, task_id=task_id)
    if outcomes is None:
        outcomes = list(await asyncio.to_thread(evaluate_fn, checks, agent=agent, task_id=task_id))
    saved = [o.model_dump(mode="json", exclude_none=True) for o in outcomes]

    def _save_unless_ended() -> bool:
        info = tm.get_task_info(task_id)
        ended = info is None or tm.is_terminal_state(info.state)
        update = {"status": "completed", "phase": "complete"} if ended else {"status": "dispatching", "side_effects": {_OUTBOX_KEY: saved}}
        tm.runtime_operations_coordinator.mark_turn_action_record(record.action_id, **update)
        return ended

    if await tm.operations_runtime.run(_save_unless_ended):
        logger.warning("event=completion_checks_response_dropped_task_ended task_id=%s", task_id)
        return content, True
    updates: dict[str, Any] = {"completion_check_outcomes": outcomes}
    if missing := format_failed_checks_missing(outcomes):
        updates.update(task_state=[(ProgressState.PARTIAL, datetime.now(timezone.utc).isoformat())], errors=[missing])
    return content.model_copy(update=updates), False


def compare_completion_check_outcomes(
    expected: Sequence[tuple[str, str]], reported: Sequence[cc.CompletionCheckOutcomeV1]
) -> list[cc.CompletionCheckOutcomeV1]:
    """One outcome per check the lead asked for, in requested order; unexpected items are dropped."""
    by_key = {(o.id, o.kind): o for o in reported}
    return [
        by_key.get(key) or cc.make_completion_check_outcome(*key, cc.OUTCOME_NOT_CHECKED, reason=_MISSING_REASON)
        for key in expected
    ]


def completion_checks_text(task: Any, *, prefix: str = "", suffix: str = "", failed_first: bool = False) -> str:
    """Check outcomes with reasons for history and summaries; derives not_checked for terminal tasks."""
    outcomes = list(task.completion_check_outcomes or ())
    if not outcomes and getattr(task, "completion_checks", None):
        state = task.task_state[-1][0] if getattr(task, "task_state", None) else None
        if state is not None and is_subtask_terminal_state(state):
            outcomes = compare_completion_check_outcomes([(c.id, c.kind) for c in task.completion_checks], ())
    if failed_first:
        outcomes.sort(key=lambda o: _OUTCOME_ORDER.get(o.outcome, 3))
    text = "; ".join(f"`{o.id}` ({o.kind}) {format_outcome_text(o)}" for o in outcomes)
    return f"{prefix}{text}{suffix}" if text else ""
