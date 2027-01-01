"""Worker once-per-answer evaluation, lead comparison, and trusted rendering (Protocol 1.9)."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
import logging
from typing import Any

from custom_messages.contracts import completion_checks_v1 as cc
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import ProgressState

logger = logging.getLogger(__name__)
FAILED_CHECKS_MISSING_PREFIX = "Completion checks failed: "
_PASSED_MEANING = {
    cc.CHECK_KIND_FILE_NONEMPTY: "the file exists and is not empty",
    cc.CHECK_KIND_JSON_FILE: "the file is valid JSON",
}
_MISSING_REASON = "No outcome came with the result."
_OUTBOX_KEY = "completion_check_outcomes"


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


async def apply_worker_completion_checks(
    agent: Any,
    *,
    incoming_content: Task,
    content: Task,
    record: Any,
    is_completed: bool,
    evaluate_fn: Callable[..., tuple[cc.CompletionCheckOutcomeV1, ...]],
) -> tuple[Task, bool]:
    """Evaluate checks once per finished answer (retries reuse saved outcomes); True drops the reply."""
    tm, task_id, checks = (
        agent.task_manager,
        incoming_content.task_id,
        incoming_content.completion_checks,
    )
    if not checks or not is_completed:
        return content, False
    saved = (record.side_effects or {}).get(_OUTBOX_KEY)
    if saved is None:
        found = await asyncio.to_thread(evaluate_fn, checks, agent=agent, task_id=task_id)
        saved = [o.model_dump(mode="json", exclude_none=True) for o in found]

    def _save_unless_ended() -> bool:
        info = tm.get_task_info(task_id)
        ended = info is None or tm.is_terminal_state(info.state)
        update: dict[str, Any] = (
            {"status": "completed", "phase": "complete"}
            if ended
            else {"side_effects": {_OUTBOX_KEY: saved}}
        )
        tm.runtime_operations_coordinator.mark_turn_action_record(record.action_id, **update)
        return ended

    if await tm.operations_runtime.run(_save_unless_ended):
        logger.warning("event=completion_checks_response_dropped_task_ended task_id=%s", task_id)
        return content, True
    outcomes = [cc.CompletionCheckOutcomeV1.model_validate(o) for o in saved]
    updates: dict[str, Any] = {"completion_check_outcomes": outcomes}
    if missing := format_failed_checks_missing(outcomes):
        now = datetime.now(timezone.utc).isoformat()
        updates.update(task_state=[(ProgressState.PARTIAL, now)], errors=[missing])
    return content.model_copy(update=updates), False


def compare_completion_check_outcomes(
    expected: Sequence[tuple[str, str]], reported: Sequence[cc.CompletionCheckOutcomeV1]
) -> list[cc.CompletionCheckOutcomeV1]:
    """One outcome per check the lead asked for, in requested order; unexpected items are dropped."""
    by_key = {(o.id, o.kind): o for o in reported}
    return [
        by_key.get(key)
        or cc.make_completion_check_outcome(*key, cc.OUTCOME_NOT_CHECKED, reason=_MISSING_REASON)
        for key in expected
    ]


def format_ledger_label_completion_checks(label_row: Any) -> str:
    """Compact digest line: failed and unchecked check ids plus passed count (reasons live in the summary)."""
    meta = label_row.metadata
    outcomes = compare_completion_check_outcomes(
        [(c["id"], c["kind"]) for c in meta.get("completion_checks") or ()],
        [cc.outcome_from_mapping(o) for o in meta.get("completion_check_outcomes") or ()],
    )
    parts = [
        f"{words}: {', '.join(ids)}"
        for kind, words in ((cc.OUTCOME_FAILED, "failed"), (cc.OUTCOME_NOT_CHECKED, "not checked"))
        if (ids := [o.id for o in outcomes if o.outcome == kind])
    ]
    passed = sum(o.outcome == cc.OUTCOME_PASSED for o in outcomes)
    return "; ".join([*parts, *([f"{passed} passed"] if passed else [])])


def completion_checks_text(task: Any, *, prefix: str = "", suffix: str = "") -> str:
    """Stored check outcomes with their reasons, shared by the history entry and the task summary."""
    text = "; ".join(
        f"`{o.id}` ({o.kind}) {format_outcome_text(o)}"
        for o in task.completion_check_outcomes or ()
    )
    return f"{prefix}{text}{suffix}" if text else ""
