"""Shared caller-side runtime helpers for guaranteed task terminalization.

Every terminal path (``fail_task``, ``cancel_task``, ``complete_task``) runs
through ``TaskManagerTerminalizationMixin``. When a post-transition write raises
on Pass 1 after the terminal state is already durable, these helpers:

- confirm whether the terminal state persisted on this agent
  (``saved_as_terminal``),
- distinguish custody transfer (``custody_moved``) from post-write errors,
- run the immediate Pass-2 retry via ``finish_task_terminalization`` so
  transient single-fault errors archive on the spot,
- record ``turn_finalized`` and ``requester_notified`` once a failure turn is
  closed and its requester reply has been sent so restarts never notify twice,
- forward valid Protocol 1 ``custody_token`` values on failure replies, and
- drive startup, wind-down, and periodic scheduler sweeps over persisted
  ``TaskTerminalizationRecord`` entries.
"""

from __future__ import annotations

import asyncio
from contextlib import contextmanager
from datetime import datetime, timezone
from functools import partial
import logging
from typing import Any, Collection, Iterator

from custom_agents.custody_loss import custody_moved
from custom_agents.pending_work_runtime import schedule_pending_work
from custom_agents.task_manager_terminalization import (
    MIN_SPACED_RETRY_INTERVAL_SECONDS,
    _elapsed_seconds,
    saved_as_terminal,
    spaced_retry_anchor,
)
from storage.task_records import TerminalizationOutcome
from storage.team_custody_rules import valid_custody_token
from custom_messages.contracts.runtime_snapshot_v3 import TERMINALIZED_TASK_STATES
from custom_messages.enums import ProgressState
from storage.runtime_custody import RuntimeCustodyLost
from storage.team_custody_fsm import STATE_CLAIMED, STATE_HANDED_BACK

logger = logging.getLogger(__name__)


def custody_coordinator_for_agent(agent: Any) -> Any:
    """Return the active Protocol 1 custody coordinator attached to ``agent``, if any (C18)."""
    bridge = agent.protocol1.work_bridge
    return getattr(bridge, "custody_coordinator", None) or agent.protocol1.custody_coordinator


async def _drain_awaiting_custody_archives(agent: Any, manager: Any) -> None:
    """Register drop watermarks + reply metadata for awaiting-custody tasks force-archived by ``manager`` (F5, C17, C18)."""
    custody_coord = custody_coordinator_for_agent(agent)
    record_archived_fn = getattr(
        custody_coord, "record_terminal_awaiting_custody_archived", None
    )
    if not callable(record_archived_fn):
        return
    drain_fn = getattr(manager, "drain_timed_out_awaiting_custody_archives", None)
    if not callable(drain_fn):
        return
    archived_metas = list(await manager.operations_runtime.run(drain_fn))
    for archived_meta in archived_metas:
        record_archived_fn(
            archived_meta.task_id,
            task=archived_meta.task,
            header=archived_meta.header,
            meta=archived_meta.meta,
            reason=archived_meta.reason,
            terminal_state=archived_meta.terminal_state,
            sequence=archived_meta.sequence,
            custody_token=archived_meta.custody_token,
        )


async def lookup_durable_cancellation(
    agent: Any,
    manager: Any,
    task_id: str,
) -> bool | None:
    """Look up a durable cancellation tombstone without failing closed (C16, C20).

    Returns ``True`` when a tombstone is confirmed, ``False`` when confirmed
    absent, and ``None`` when the lookup raised so callers leave the task
    pending for retry instead of suppressing an owed reply.
    """
    is_cancelled_fn = getattr(manager, "is_execution_cancelled", None)
    if not callable(is_cancelled_fn):
        return False
    try:
        return bool(
            await manager.operations_runtime.run(
                partial(is_cancelled_fn, task_id, fail_closed=False)
            )
        )
    except asyncio.CancelledError:
        raise
    except Exception as exc:  # noqa: BLE001 - never fail closed on reply suppression
        logger.warning(
            "Durable cancellation lookup failed while deciding whether to suppress a terminal reply; "
            "leaving task pending for next pass. "
            "event=terminal_reply_cancellation_lookup_failed task_id=%s agent_id=%s error_type=%s",
            task_id,
            getattr(agent, "id", "-"),
            type(exc).__name__,
        )
        return None


def in_flight_failure_replies(agent: Any) -> frozenset[str]:
    """Return task ids currently inside a ``failure_reply_in_flight`` guard on ``agent``."""

    in_flight = getattr(agent, "_in_flight_failure_reply_task_ids", None)
    if isinstance(in_flight, dict):
        return frozenset(tid for tid, count in in_flight.items() if count > 0)
    if isinstance(in_flight, set):
        return frozenset(in_flight)
    return frozenset()


_in_flight_failure_replies = in_flight_failure_replies


@contextmanager
def failure_reply_in_flight(agent: Any, task_id: str) -> Iterator[None]:
    """Mark ``task_id`` as currently sending a failure reply so periodic sweeps do not race it.

    Reference-counted per ``task_id`` so an overlapping caller exiting the guard
    never clears another in-flight caller's protection (F7).
    """
    in_flight = getattr(agent, "_in_flight_failure_reply_task_ids", None)
    if not isinstance(in_flight, dict):
        in_flight = {tid: 1 for tid in in_flight} if isinstance(in_flight, set) else {}
        try:
            setattr(agent, "_in_flight_failure_reply_task_ids", in_flight)
        except Exception:
            yield
            return
    in_flight[task_id] = in_flight.get(task_id, 0) + 1
    try:
        yield
    finally:
        remaining = in_flight.get(task_id, 0) - 1
        if remaining > 0:
            in_flight[task_id] = remaining
        else:
            in_flight.pop(task_id, None)


def _task_left_without_transition(manager: Any, task_id: str) -> bool:
    """True when a task disappeared from memory and is not in this agent's archive (per-task takeover)."""
    if manager.get_task_info(task_id) is not None:
        return False
    if manager.get_task_from_db(task_id) is not None:
        return False
    return not any(saved_as_terminal(manager, task_id, state) for state in TERMINALIZED_TASK_STATES)


def _log_custody_moved(
    agent: Any,
    task_id: str,
    *,
    event: str,
    message: str,
    error: Exception | None = None,
) -> None:
    if error is not None:
        logger.warning(
            "%s event=%s task_id=%s agent_id=%s error_type=%s",
            message,
            event,
            task_id,
            getattr(agent, "id", "-"),
            type(error).__name__,
        )
        return
    logger.warning(
        "%s event=%s task_id=%s agent_id=%s",
        message,
        event,
        task_id,
        getattr(agent, "id", "-"),
    )


def has_terminalization_record(manager: Any, task_id: str) -> bool:
    """Whether ``task_id`` has a persisted ``TaskTerminalizationRecord`` waiting to finish."""
    execution_state = getattr(manager, "execution_state", None)
    records = getattr(execution_state, "terminalization_records", None)
    return isinstance(records, dict) and task_id in records


def is_terminal_requester_notified(manager: Any, task_id: str) -> bool:
    """Whether an unarchived terminal task already recorded its requester notification."""
    execution_state = getattr(manager, "execution_state", None)
    records = getattr(execution_state, "terminalization_records", None)
    if not isinstance(records, dict):
        return False
    record = records.get(task_id)
    return bool(record is not None and record.requester_notified)


def is_terminal_turn_finalized(manager: Any, task_id: str) -> bool:
    """Whether an unarchived terminal task already finalized its conversation and context turn."""
    execution_state = getattr(manager, "execution_state", None)
    records = getattr(execution_state, "terminalization_records", None)
    if not isinstance(records, dict):
        return False
    record = records.get(task_id)
    return bool(record is not None and record.turn_finalized)


async def mark_turn_finalized_best_effort(
    agent: Any,
    manager: Any,
    task_id: str,
    *,
    custody_moved_event: str | None = None,
) -> None:
    """Persist ``turn_finalized=True`` when the failed task is still unarchived."""
    mark = getattr(manager, "mark_terminal_turn_finalized", None)
    if not callable(mark):
        return
    run_ops = manager.operations_runtime.run
    try:
        await run_ops(mark, task_id)
    except asyncio.CancelledError:
        raise
    except RuntimeCustodyLost as exc:
        if custody_moved(agent, task_id, exc):
            if custody_moved_event:
                _log_custody_moved(
                    agent,
                    task_id,
                    event=custody_moved_event,
                    message="Another agent took over a task while marking turn_finalized.",
                    error=exc,
                )
            return
        raise
    except Exception as exc:  # noqa: BLE001 - turn already finalized
        logger.warning(
            "Conversation turn was finalized for a failed task, but marking turn_finalized raised. "
            "event=terminal_turn_finalized_mark_failed task_id=%s agent_id=%s error_type=%s",
            task_id,
            getattr(agent, "id", "-"),
            type(exc).__name__,
        )


async def _finish_archive_after_notify(
    agent: Any,
    manager: Any,
    task_id: str,
    *,
    post_write_event: str | None,
    custody_moved_event: str | None,
) -> None:
    finish_fn = getattr(manager, "finish_task_terminalization", None)
    if not callable(finish_fn):
        return
    run_ops = manager.operations_runtime.run
    try:
        if await run_ops(manager.get_task_info, task_id) is None:
            return
        result = await run_ops(
            partial(
                finish_fn,
                task_id,
                spaced_pass=False,
                defer_archive_until_notified=False,
            )
        )
        if result is not None and not result.archived:
            if post_write_event:
                logger.warning(
                    "Task moved to failed and requester was notified, but archiving failed; retrying once immediately. "
                    "event=%s task_id=%s agent_id=%s",
                    post_write_event,
                    task_id,
                    getattr(agent, "id", "-"),
                )
            await run_ops(
                partial(
                    finish_fn,
                    task_id,
                    spaced_pass=False,
                    defer_archive_until_notified=False,
                )
            )
        await _drain_awaiting_custody_archives(agent, manager)
    except asyncio.CancelledError:
        raise
    except RuntimeCustodyLost as exc:
        if custody_moved(agent, task_id, exc):
            if custody_moved_event:
                _log_custody_moved(
                    agent,
                    task_id,
                    event=custody_moved_event,
                    message="Another agent took over a task while archiving after requester reply.",
                    error=exc,
                )
            return
        raise
    except Exception as exc:  # noqa: BLE001 - notification already sent; sweep will retry archive
        logger.warning(
            "Requester was notified for a failed task, but finishing archive raised; leaving task for sweep. "
            "event=%s task_id=%s agent_id=%s error_type=%s",
            post_write_event or "terminal_archive_after_notify_failed",
            task_id,
            getattr(agent, "id", "-"),
            type(exc).__name__,
        )


async def _mark_requester_notified_row(
    agent: Any,
    manager: Any,
    task_id: str,
    *,
    clear_awaiting_custody: bool,
    custody_moved_event: str | None,
) -> bool:
    """Persist ``requester_notified=True`` on the operations lane; returns False on custody loss."""
    mark = getattr(manager, "mark_terminal_requester_notified", None)
    if not callable(mark):
        return True
    mark_op = (
        partial(mark, task_id, clear_awaiting_custody=True)
        if clear_awaiting_custody
        else partial(mark, task_id)
    )
    try:
        await manager.operations_runtime.run(mark_op)
    except asyncio.CancelledError:
        raise
    except RuntimeCustodyLost as exc:
        if custody_moved(agent, task_id, exc):
            if custody_moved_event:
                _log_custody_moved(
                    agent,
                    task_id,
                    event=custody_moved_event,
                    message="Another agent took over a task while marking requester_notified.",
                    error=exc,
                )
            return False
        raise
    except Exception as exc:  # noqa: BLE001 - notification already sent
        logger.warning(
            "Requester was notified for a failed task, but marking requester_notified raised. "
            "event=terminal_requester_notified_mark_failed task_id=%s agent_id=%s error_type=%s",
            task_id,
            getattr(agent, "id", "-"),
            type(exc).__name__,
        )
    return True


async def mark_requester_notified_best_effort(
    agent: Any,
    manager: Any,
    task_id: str,
    *,
    finish_archive: bool = True,
    clear_awaiting_custody: bool = False,
    post_write_event: str | None = None,
    custody_moved_event: str | None = None,
) -> None:
    """Persist ``requester_notified=True`` and finish archiving when the failed task is still unarchived."""
    still_owned = await _mark_requester_notified_row(
        agent,
        manager,
        task_id,
        clear_awaiting_custody=clear_awaiting_custody,
        custody_moved_event=custody_moved_event,
    )
    if still_owned and finish_archive:
        await _finish_archive_after_notify(
            agent,
            manager,
            task_id,
            post_write_event=post_write_event,
            custody_moved_event=custody_moved_event,
        )


async def _retry_pending_terminalization_once(
    agent: Any,
    manager: Any,
    task_id: str,
    *,
    state: ProgressState,
    custody_moved_event: str,
    reason: str | None,
    timestamp: str | None,
    review_objective: bool,
    defer_archive_until_notified: bool,
) -> TerminalizationOutcome:
    run_ops = manager.operations_runtime.run
    try:
        result = await run_ops(
            partial(
                manager.finish_task_terminalization,
                task_id,
                reason=reason,
                timestamp=timestamp,
                review_objective=review_objective,
                spaced_pass=False,
                defer_archive_until_notified=defer_archive_until_notified,
            )
        )
    except asyncio.CancelledError:
        raise
    except RuntimeCustodyLost as retry_exc:
        if custody_moved(agent, task_id, retry_exc):
            _log_custody_moved(
                agent,
                task_id,
                event=custody_moved_event,
                message=(
                    "Another agent took over a task during immediate terminalization retry; "
                    "leaving it to that agent without answering."
                ),
                error=retry_exc,
            )
            return TerminalizationOutcome(terminalized=False, archived=False, custody_lost=True)
        raise
    except Exception as retry_exc:  # noqa: BLE001 - task is already terminal; sweep will retry
        logger.warning(
            "Immediate retry of pending terminal effects failed; leaving task for sweep. "
            "event=terminal_finish_retry_failed task_id=%s terminal_state=%s agent_id=%s error_type=%s",
            task_id,
            state.value,
            getattr(agent, "id", "-"),
            type(retry_exc).__name__,
        )
        return TerminalizationOutcome(terminalized=True, archived=False)
    await _drain_awaiting_custody_archives(agent, manager)
    if result is not None:
        return TerminalizationOutcome(
            terminalized=True,
            archived=bool(result.archived),
            aar_batches=tuple(result.aar_batches),
        )
    return TerminalizationOutcome(terminalized=True, archived=False)


async def terminalized_despite_error(
    agent: Any,
    manager: Any,
    task_id: str,
    error: Exception,
    *,
    state: ProgressState,
    post_write_event: str,
    custody_moved_event: str,
    reason: str | None = None,
    timestamp: str | None = None,
    review_objective: bool = True,
    finish_if_unarchived: bool = True,
    defer_archive_until_notified: bool = False,
) -> TerminalizationOutcome:
    """Decide whether a terminalization call that raised still persisted ``state``.

    When ``state`` is durable on this agent, logs ``post_write_event``, runs an
    immediate Pass-2 ``finish_task_terminalization`` if still in memory and
    ``finish_if_unarchived`` is True, and returns ``terminalized=True``. When
    custody moved to another agent, logs ``custody_moved_event`` and returns
    ``custody_lost=True``. Otherwise re-raises ``error``.
    """
    if isinstance(error, RuntimeCustodyLost):
        if custody_moved(agent, task_id, error):
            _log_custody_moved(
                agent,
                task_id,
                event=custody_moved_event,
                message=(
                    f"Another agent took over a task this agent tried to move to {state.value}; "
                    "leaving it to that agent without answering."
                ),
                error=error,
            )
            return TerminalizationOutcome(terminalized=False, archived=False, custody_lost=True)
        raise error

    run_ops = manager.operations_runtime.run
    if await run_ops(partial(saved_as_terminal, manager), task_id, state):
        logger.warning(
            "Task moved to %s, but a post-transition write failed; continuing cleanup. "
            "event=%s task_id=%s agent_id=%s error_type=%s",
            state.value,
            post_write_event,
            task_id,
            getattr(agent, "id", "-"),
            type(error).__name__,
            exc_info=True,
        )
        still_active = await run_ops(manager.get_task_info, task_id) is not None
        if not still_active:
            return TerminalizationOutcome(terminalized=True, archived=True)
        if finish_if_unarchived and callable(getattr(manager, "finish_task_terminalization", None)):
            return await _retry_pending_terminalization_once(
                agent,
                manager,
                task_id,
                state=state,
                custody_moved_event=custody_moved_event,
                reason=reason,
                timestamp=timestamp,
                review_objective=review_objective,
                defer_archive_until_notified=defer_archive_until_notified,
            )
        return TerminalizationOutcome(terminalized=True, archived=False)

    if custody_moved(agent, task_id, error):
        _log_custody_moved(
            agent,
            task_id,
            event=custody_moved_event,
            message=(
                f"Another agent took over a task this agent tried to move to {state.value}; "
                "leaving it to that agent without answering."
            ),
            error=error,
        )
        return TerminalizationOutcome(terminalized=False, archived=False, custody_lost=True)
    raise error


async def run_fail_task(
    agent: Any,
    task_id: str,
    reason: str,
    timestamp: str,
    *,
    post_write_event: str,
    custody_moved_event: str,
    defer_archive_until_notified: bool = True,
    requester_notified: bool = False,
    turn_finalized: bool = False,
) -> TerminalizationOutcome:
    """Call ``agent.task_manager.fail_task`` with post-save recovery and custody handling."""
    manager = agent.task_manager
    run_ops = manager.operations_runtime.run
    try:
        failed = bool(
            await run_ops(
                partial(
                    manager.fail_task,
                    task_id,
                    reason,
                    timestamp,
                    defer_archive_until_notified=defer_archive_until_notified,
                    requester_notified=requester_notified,
                    turn_finalized=turn_finalized,
                )
            )
        )
        if not failed:
            if await run_ops(partial(_task_left_without_transition, manager), task_id):
                _log_custody_moved(
                    agent,
                    task_id,
                    event=custody_moved_event,
                    message=(
                        f"Another agent took over a task while moving it to {ProgressState.FAILED.value}; "
                        "leaving it to that agent without answering."
                    ),
                )
                return TerminalizationOutcome(
                    terminalized=False, archived=False, custody_lost=True
                )
            return TerminalizationOutcome(terminalized=False, archived=False)
        archived = await run_ops(manager.get_task_info, task_id) is None
        return TerminalizationOutcome(terminalized=True, archived=archived)
    except Exception as exc:
        return await terminalized_despite_error(
            agent,
            manager,
            task_id,
            exc,
            state=ProgressState.FAILED,
            post_write_event=post_write_event,
            custody_moved_event=custody_moved_event,
            reason=reason,
            timestamp=timestamp,
            defer_archive_until_notified=defer_archive_until_notified,
        )


async def run_cancel_task(
    agent: Any,
    task_id: str,
    reason: str,
    timestamp: str,
    *,
    review_objective: bool = True,
    requester_notified: bool | None = None,
    post_write_event: str = "task_cancel_post_write_error",
    custody_moved_event: str = "task_cancel_custody_moved",
) -> TerminalizationOutcome:
    """Call ``agent.task_manager.cancel_task`` with post-save recovery and custody handling."""
    manager = agent.task_manager
    run_ops = manager.operations_runtime.run
    try:
        cancelled = bool(
            await run_ops(
                partial(
                    manager.cancel_task,
                    task_id,
                    reason,
                    timestamp,
                    review_objective=review_objective,
                    requester_notified=requester_notified,
                )
            )
        )
        if not cancelled:
            if await run_ops(partial(_task_left_without_transition, manager), task_id):
                _log_custody_moved(
                    agent,
                    task_id,
                    event=custody_moved_event,
                    message=(
                        f"Another agent took over a task while moving it to {ProgressState.CANCELLED.value}; "
                        "leaving it to that agent without answering."
                    ),
                )
                return TerminalizationOutcome(
                    terminalized=False, archived=False, custody_lost=True
                )
            return TerminalizationOutcome(terminalized=False, archived=False)
        archived = await run_ops(manager.get_task_info, task_id) is None
        return TerminalizationOutcome(terminalized=True, archived=archived)
    except Exception as exc:
        return await terminalized_despite_error(
            agent,
            manager,
            task_id,
            exc,
            state=ProgressState.CANCELLED,
            post_write_event=post_write_event,
            custody_moved_event=custody_moved_event,
            reason=reason,
            timestamp=timestamp,
            review_objective=review_objective,
        )


async def run_complete_task(
    agent: Any,
    task_id: str,
    timestamp: str,
    *,
    post_write_event: str = "task_complete_post_write_error",
    custody_moved_event: str = "task_complete_custody_moved",
    partial: bool = False,
) -> TerminalizationOutcome:
    """Call ``agent.task_manager.complete_task`` with post-save recovery and AAR batch return."""
    import functools

    manager = agent.task_manager
    run_ops = manager.operations_runtime.run
    try:
        batches = (
            await run_ops(functools.partial(manager.complete_task, task_id, timestamp, partial=True))
            if partial
            else await run_ops(manager.complete_task, task_id, timestamp)
        )
        if not batches and not await run_ops(
            functools.partial(saved_as_terminal, manager), task_id, ProgressState.COMPLETED
        ):
            if await run_ops(functools.partial(_task_left_without_transition, manager), task_id):
                _log_custody_moved(
                    agent,
                    task_id,
                    event=custody_moved_event,
                    message=(
                        f"Another agent took over a task while moving it to {ProgressState.COMPLETED.value}; "
                        "leaving it to that agent without answering."
                    ),
                )
                return TerminalizationOutcome(
                    terminalized=False, archived=False, custody_lost=True
                )
            return TerminalizationOutcome(terminalized=False, archived=False)
        archived = await run_ops(manager.get_task_info, task_id) is None
        return TerminalizationOutcome(
            terminalized=True,
            archived=archived,
            aar_batches=tuple(batches or ()),
        )
    except Exception as exc:
        return await terminalized_despite_error(
            agent,
            manager,
            task_id,
            exc,
            state=ProgressState.COMPLETED,
            post_write_event=post_write_event,
            custody_moved_event=custody_moved_event,
            timestamp=timestamp,
            review_objective=True,
        )


async def silent_complete_root_for_decision_ahead(
    agent: Any,
    *,
    root_task_id: str,
    now_iso: str,
    logger: Any = None,
) -> bool:
    """Idempotently terminalize a lead's local root task in 0 model turns after ``team_services`` forwarded its result (A3)."""

    manager = getattr(agent, "task_manager", None)
    if manager is None or not root_task_id:
        return False
    ops = getattr(manager, "operations_runtime", None)
    run_ops = getattr(ops, "run", None) if ops is not None else None
    active_logger = logger or agent.logger
    if not callable(run_ops):
        if active_logger is not None:
            active_logger.warning(
                "Refused silent root completion for decision_ahead_used because TaskManager lacks "
                "operations_runtime (C24). event=decision_ahead_root_complete_missing_operations_runtime "
                "agent_id=%s root_task_id=%s",
                getattr(agent, "id", "-"),
                root_task_id,
            )
        return False
    get_info = getattr(manager, "get_task_info", None)
    if not callable(get_info):
        return False
    info = await run_ops(get_info, root_task_id)
    if info is None:
        return False
    is_terminal = getattr(manager, "is_terminal_state", None)
    if callable(is_terminal) and is_terminal(getattr(info, "state", None)):
        return False
    outcome = await run_complete_task(
        agent,
        root_task_id,
        now_iso,
        post_write_event="decision_ahead_root_complete_post_write_error",
        custody_moved_event="decision_ahead_root_complete_custody_moved",
    )
    schedule_aar = getattr(agent, "schedule_after_action_report_batch_review", None)
    if callable(schedule_aar):
        for batch in outcome.aar_batches:
            await schedule_aar(batch)
    bridge = agent.protocol1.work_bridge
    custody_coord = getattr(bridge, "_custody_coordinator", None) if bridge is not None else None
    mark_closed = getattr(custody_coord, "mark_task_closed", None) if custody_coord is not None else None
    if callable(mark_closed):
        mark_closed(root_task_id)
    if active_logger is not None:
        active_logger.info(
            "Silently completed local root task in 0 model turns after team_services applied forward_result_to_person. "
            "event=agent_decision_ahead_root_completed_silently agent_id=%s root_task_id=%s",
            getattr(agent, "id", "-"),
            root_task_id,
        )
    return True


def _notification_candidate_for_record(
    manager: Any,
    task_id: str,
    record: Any,
    *,
    spaced_pass: bool,
    now_ts: str | None,
) -> tuple[Any, str, bool] | None:
    if record.terminal_state != ProgressState.FAILED or record.requester_notified:
        return None
    if spaced_pass and now_ts is not None:
        anchor = record.last_spaced_attempt_at or record.first_failed_at
        if anchor is not None and _elapsed_seconds(anchor, now_ts) < MIN_SPACED_RETRY_INTERVAL_SECONDS:
            return None
    task_info = manager.get_task_info(task_id)
    if task_info is None or task_info.state != ProgressState.FAILED:
        return None
    if bool(getattr(task_info, "awaiting_custody", False)):
        return None
    if not bool(getattr(task_info.meta, "is_response_requested", False)):
        return None
    reason = record.reason or (
        "; ".join(str(err) for err in (task_info.task.errors or []) if str(err).strip())
        or "Task failed before completing."
    )
    return task_info, reason, bool(record.turn_finalized)


def _should_notify_pending_failed_candidate(
    manager: Any,
    task_id: str,
) -> tuple[Any, str, bool] | None:
    """Re-verify on the operations lane that ``task_id`` still needs a failure reply."""
    execution_state = getattr(manager, "execution_state", None)
    records = getattr(execution_state, "terminalization_records", None)
    if not isinstance(records, dict):
        return None
    record = records.get(task_id)
    if record is None:
        return None
    return _notification_candidate_for_record(
        manager,
        task_id,
        record,
        spaced_pass=False,
        now_ts=None,
    )


def _pending_failed_notification_candidates(
    manager: Any,
    *,
    spaced_pass: bool = False,
    now_ts: str | None = None,
    exclude_task_ids: Collection[str] = (),
) -> list[tuple[Any, str, bool]]:
    """Collect unarchived FAILED tasks whose requester has not yet been notified."""
    execution_state = getattr(manager, "execution_state", None)
    records = getattr(execution_state, "terminalization_records", None)
    if not isinstance(records, dict):
        return []
    excluded = set(exclude_task_ids)
    candidates: list[tuple[Any, str, bool]] = []
    for task_id, record in list(records.items()):
        if task_id in excluded:
            continue
        candidate = _notification_candidate_for_record(
            manager,
            task_id,
            record,
            spaced_pass=spaced_pass,
            now_ts=now_ts,
        )
        if candidate is not None:
            candidates.append(candidate)
    return candidates


def _cancelled_notification_candidate_for_record(
    manager: Any,
    task_id: str,
    record: Any,
    *,
    spaced_pass: bool,
    now_ts: str | None,
) -> tuple[Any, str] | None:
    if record.terminal_state != ProgressState.CANCELLED or record.requester_notified:
        return None
    if spaced_pass and now_ts is not None:
        anchor = record.last_spaced_attempt_at or record.first_failed_at
        if anchor is not None and _elapsed_seconds(anchor, now_ts) < MIN_SPACED_RETRY_INTERVAL_SECONDS:
            return None
    task_info = manager.get_task_info(task_id)
    if (
        task_info is None
        or task_info.state != ProgressState.CANCELLED
        or bool(getattr(task_info, "awaiting_custody", False))
        or not bool(getattr(task_info, "protocol1_custody", False))
        or not bool(getattr(task_info.meta, "is_response_requested", False))
    ):
        return None
    reason = record.reason or (
        "; ".join(str(err) for err in (task_info.task.errors or []) if str(err).strip())
        or "Task stopped by requester."
    )
    return task_info, reason


def _pending_cancelled_notification_candidates(
    manager: Any,
    *,
    spaced_pass: bool = False,
    now_ts: str | None = None,
    exclude_task_ids: Collection[str] = (),
) -> list[tuple[Any, str]]:
    """Collect confirmed Protocol 1 CANCELLED tasks whose requester has not yet been notified (F1)."""
    execution_state = getattr(manager, "execution_state", None)
    records = getattr(execution_state, "terminalization_records", None)
    if not isinstance(records, dict):
        return []
    excluded = set(exclude_task_ids)
    candidates: list[tuple[Any, str]] = []
    for task_id, record in list(records.items()):
        if task_id in excluded:
            continue
        candidate = _cancelled_notification_candidate_for_record(
            manager,
            task_id,
            record,
            spaced_pass=spaced_pass,
            now_ts=now_ts,
        )
        if candidate is not None:
            candidates.append(candidate)
    return candidates


def _next_terminalization_retry_delay(manager: Any, now_dt: datetime) -> float | None:
    """Compute seconds until the earliest pending terminalization record is eligible for retry."""
    execution_state = getattr(manager, "execution_state", None)
    records = getattr(execution_state, "terminalization_records", None)
    if not isinstance(records, dict) or not records:
        return None
    earliest_remaining: float | None = None
    now_ts = now_dt.isoformat()
    for task_id, record in records.items():
        task_info = manager.get_task_info(task_id)
        anchor = spaced_retry_anchor(task_info, record, now_ts)
        if not anchor:
            return 1.0
        try:
            anchor_dt = datetime.fromisoformat(anchor)
            if anchor_dt.tzinfo is None:
                anchor_dt = anchor_dt.replace(tzinfo=timezone.utc)
        except ValueError:
            return 1.0
        elapsed = max(0.0, (now_dt - anchor_dt).total_seconds())
        remaining = max(1.0, MIN_SPACED_RETRY_INTERVAL_SECONDS - elapsed)
        if earliest_remaining is None or remaining < earliest_remaining:
            earliest_remaining = remaining
    return earliest_remaining


async def seconds_until_next_terminalization_retry(agent: Any) -> float | None:
    """Return the scheduler idle-sleep cap when unarchived terminalization records exist."""
    manager = getattr(agent, "task_manager", None)
    if manager is None or not hasattr(manager, "operations_runtime"):
        return None
    return await manager.operations_runtime.run(
        partial(_next_terminalization_retry_delay, manager),
        datetime.now(timezone.utc),
    )


def _recovered_closed_turn_status(closed_state: str | None) -> str:
    state = str(closed_state or "").strip().lower()
    if state in {"cancelled", "canceled", "abandoned"}:
        return ProgressState.CANCELLED.value
    if state == "completed":
        return ProgressState.COMPLETED.value
    return ProgressState.FAILED.value


async def _finalize_recovered_failed_turn(
    agent: Any,
    manager: Any,
    task_info: Any,
    *,
    task_status: str = ProgressState.FAILED.value,
) -> None:
    task_id = task_info.task.task_id
    finalize_turn = getattr(agent, "finalize_conversation_turn", None)
    notify_context = getattr(agent, "notify_context_after_turn", None)
    finalized_ok = False
    if callable(finalize_turn):
        try:
            await finalize_turn(task_info, task_status=task_status)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - best-effort sweep cleanup
            logger.warning(
                "Failed to finalize conversation turn for recovered terminal task. "
                "event=recovered_failed_finalize_conversation_error task_id=%s agent_id=%s error_type=%s",
                task_id,
                getattr(agent, "id", "-"),
                type(exc).__name__,
            )
        else:
            finalized_ok = True
    elif callable(notify_context):
        # UniversalAgent.finalize_conversation_turn already calls
        # notify_context_after_turn; only call it directly when absent.
        try:
            await notify_context(task_info=task_info, task_status=task_status)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - best-effort sweep cleanup
            logger.warning(
                "Failed to notify context for recovered FAILED task. "
                "event=recovered_failed_notify_context_error task_id=%s agent_id=%s error_type=%s",
                task_id,
                getattr(agent, "id", "-"),
                type(exc).__name__,
            )
        else:
            finalized_ok = True
    if finalized_ok:
        await mark_turn_finalized_best_effort(agent, manager, task_id)


async def _send_recovered_error_response(
    send_error: Any,
    task_info: Any,
    reason: str,
) -> None:
    token = valid_custody_token(task_info)
    if token is not None:
        await send_error(
            task_info.task,
            task_info.header,
            task_info.meta,
            reason,
            custody_token=token,
        )
        return
    await send_error(task_info.task, task_info.header, task_info.meta, reason)


async def _custody_reply_status(
    agent: Any, task_id: str
) -> tuple[str, str | None, bool, str | None]:
    """Classify ``team_services_task_custody`` state for a recovered failure reply.

    Returns ``(status, label, is_terminal, holder_agent_id)`` where ``status`` is:
    ``"closed"`` when custody is already terminal, handed back, or held by another
    agent; ``"held_by_self"`` when ``STATE_CLAIMED`` is still held by this agent (even
    with ``stop_requested``, which still waits for this holder's closing ``task.result``);
    ``"lookup_error"`` on a transient store error; and ``"absent"`` when no repo or row
    claims this task.
    """
    team_id = str(getattr(agent, "team_id", "") or "")
    if not team_id:
        return "absent", None, False, None
    from custom_agents.protocol1_control_work import get_team_custody_repository

    custody_repo = get_team_custody_repository(agent)
    if custody_repo is None:
        return "absent", None, False, None
    try:
        custody_row = await asyncio.to_thread(custody_repo.get, team_id, task_id)
    except asyncio.CancelledError:
        raise
    except Exception as exc:  # noqa: BLE001 - best-effort guard
        logger.warning(
            "Custody lookup failed while evaluating recovered failure reply. "
            "event=recovered_failed_custody_lookup_failed task_id=%s agent_id=%s error_type=%s",
            task_id,
            getattr(agent, "id", "-"),
            type(exc).__name__,
        )
        return "lookup_error", None, False, None
    if custody_row is None:
        return "absent", None, False, None
    holder = getattr(custody_row, "holder_agent_id", None)
    holder_str = str(holder) if holder else None
    if getattr(custody_row, "is_terminal", False):
        return "closed", str(getattr(custody_row, "state", "terminal")), True, holder_str
    state = str(getattr(custody_row, "state", "") or "")
    if state == STATE_HANDED_BACK:
        return "closed", STATE_HANDED_BACK, False, holder_str
    own_id = str(getattr(agent, "id", "") or "")
    if holder_str and own_id and holder_str != own_id:
        return "closed", f"held_by:{holder_str}", False, holder_str
    if state == STATE_CLAIMED and holder_str and own_id and holder_str == own_id:
        return "held_by_self", None, False, holder_str
    return "absent", None, False, holder_str


async def _reconcile_closed_custody_turn(
    agent: Any,
    manager: Any,
    task_info: Any,
    *,
    closed_state: str | None,
    custody_is_terminal: bool,
    custody_holder_id: str | None,
    turn_finalized: bool,
) -> None:
    """Finalize or conditionally reconcile a turn only when custody is truly terminal.

    When custody is still live on another holder (``held_by:*``) or ``handed_back``,
    leave the conversation turn and working briefs untouched. When another agent closed
    the task (or custody says ``completed``), never overwrite the stored answer text or
    delete briefs — only conditionally set the status if the turn is still unfinished.
    """
    if turn_finalized or not custody_is_terminal:
        return
    task_id = task_info.task.task_id
    terminal_status = _recovered_closed_turn_status(closed_state)
    own_id = str(getattr(agent, "id", "") or "")
    is_last_holder = bool(own_id and custody_holder_id and custody_holder_id == own_id)
    if is_last_holder and terminal_status != ProgressState.COMPLETED.value:
        await _finalize_recovered_failed_turn(
            agent,
            manager,
            task_info,
            task_status=terminal_status,
        )
        return
    conv_store = getattr(getattr(agent, "stores", None), "conversation_store", None)
    reconcile_fn = getattr(conv_store, "reconcile_terminal_turns_for_tasks", None)
    if callable(reconcile_fn):
        try:
            await manager.operations_runtime.run(
                reconcile_fn,
                {task_id: terminal_status},
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - best-effort sweep cleanup
            logger.warning(
                "Failed to reconcile terminal conversation turn status for closed custody task. "
                "event=recovered_closed_turn_reconcile_error task_id=%s agent_id=%s error_type=%s",
                task_id,
                getattr(agent, "id", "-"),
                type(exc).__name__,
            )
        else:
            await mark_turn_finalized_best_effort(agent, manager, task_id)


async def _notify_single_failed_candidate(
    agent: Any,
    manager: Any,
    task_info: Any,
    *,
    reason: str,
    turn_finalized: bool,
    send_error: Any,
) -> None:
    task_id = task_info.task.task_id
    (
        custody_status,
        closed_state,
        custody_is_terminal,
        custody_holder_id,
    ) = await _custody_reply_status(agent, task_id)
    if custody_status == "closed":
        logger.info(
            "Skipping recovered failure reply because team_services custody already closed the task. "
            "event=recovered_failed_already_closed_in_custody task_id=%s agent_id=%s custody_state=%s",
            task_id,
            getattr(agent, "id", "-"),
            closed_state,
        )
        await _reconcile_closed_custody_turn(
            agent,
            manager,
            task_info,
            closed_state=closed_state,
            custody_is_terminal=custody_is_terminal,
            custody_holder_id=custody_holder_id,
            turn_finalized=turn_finalized,
        )
        await mark_requester_notified_best_effort(
            agent,
            manager,
            task_id,
            finish_archive=False,
        )
        return
    # Per C13/C16, a cancellation tombstone suppresses the failure reply only when
    # this agent does not hold a STATE_CLAIMED custody row awaiting its closing result.
    if custody_status != "held_by_self":
        cancelled = await lookup_durable_cancellation(agent, manager, task_id)
        if cancelled is None:
            return
        if cancelled:
            if custody_status == "lookup_error" and bool(
                getattr(task_info, "protocol1_custody", False)
            ):
                return
            logger.info(
                "Skipping recovered failure reply because task has a durable cancellation tombstone. "
                "event=recovered_failed_already_cancelled task_id=%s agent_id=%s",
                task_id,
                getattr(agent, "id", "-"),
            )
            if not turn_finalized:
                await _finalize_recovered_failed_turn(
                    agent,
                    manager,
                    task_info,
                    task_status=ProgressState.CANCELLED.value,
                )
            await mark_requester_notified_best_effort(
                agent,
                manager,
                task_id,
                finish_archive=False,
            )
            return
    if not turn_finalized:
        await _finalize_recovered_failed_turn(agent, manager, task_info)
    if not callable(send_error):
        return
    try:
        await _send_recovered_error_response(send_error, task_info, reason)
    except asyncio.CancelledError:
        raise
    except Exception as exc:  # noqa: BLE001 - leave unarchived for retry
        logger.warning(
            "Failed to notify requester for recovered FAILED task; keeping record for retry. "
            "event=recovered_failed_error_response_failed task_id=%s agent_id=%s error_type=%s",
            task_id,
            getattr(agent, "id", "-"),
            type(exc).__name__,
        )
    else:
        await mark_requester_notified_best_effort(
            agent,
            manager,
            task_id,
            finish_archive=False,
        )


async def _notify_pending_failed_requesters(
    agent: Any,
    manager: Any,
    *,
    now_ts: str,
    spaced_pass: bool,
    send_error: Any,
) -> None:
    run_ops = manager.operations_runtime.run
    notify_candidates = await run_ops(
        partial(
            _pending_failed_notification_candidates,
            manager,
            spaced_pass=spaced_pass,
            now_ts=now_ts,
            exclude_task_ids=_in_flight_failure_replies(agent),
        )
    )
    for task_info, _reason, _turn_finalized in notify_candidates:
        task_id = task_info.task.task_id
        # Check and add to the in-flight set with no await in between so two concurrent
        # sweeps (for example scheduler pass + contract-drain exit sweep) cannot reply twice (C11).
        if task_id in _in_flight_failure_replies(agent):
            continue
        with failure_reply_in_flight(agent, task_id):
            still_pending = await run_ops(
                partial(_should_notify_pending_failed_candidate, manager),
                task_id,
            )
            if still_pending is None:
                continue
            current_info, current_reason, current_turn_finalized = still_pending
            await _notify_single_failed_candidate(
                agent,
                manager,
                current_info,
                reason=current_reason,
                turn_finalized=current_turn_finalized,
                send_error=send_error,
            )


async def _notify_single_cancelled_candidate(
    agent: Any,
    manager: Any,
    task_info: Any,
    *,
    reason: str,
) -> bool:
    """Send a confirmed Protocol 1 CANCELLED task's reply once custody is confirmed (C05/F1, C32).

    Returns ``False`` when custody lookup failed transiently (``lookup_error``)
    or when ``send_task_cancel_response`` raised transiently, leaving the task
    unarchived for retry instead of archiving before notifying.
    """
    task_id = task_info.task.task_id
    (
        custody_status,
        closed_state,
        custody_is_terminal,
        custody_holder_id,
    ) = await _custody_reply_status(agent, task_id)
    if custody_status == "closed":
        logger.info(
            "Skipping recovered cancellation reply because team_services custody already closed the task. "
            "event=recovered_cancelled_already_closed_in_custody task_id=%s agent_id=%s custody_state=%s",
            task_id,
            getattr(agent, "id", "-"),
            closed_state,
        )
        rec = manager.execution_state.terminalization_records.get(task_id)
        await _reconcile_closed_custody_turn(
            agent,
            manager,
            task_info,
            closed_state=closed_state,
            custody_is_terminal=custody_is_terminal,
            custody_holder_id=custody_holder_id,
            turn_finalized=bool(getattr(rec, "turn_finalized", False)),
        )
        await mark_requester_notified_best_effort(
            agent,
            manager,
            task_id,
            finish_archive=False,
        )
        return True
    if custody_status == "lookup_error":
        logger.warning(
            "Deferring confirmed CANCELLED reply because custody lookup failed; keeping record for retry. "
            "event=confirmed_cancelled_custody_lookup_deferred task_id=%s agent_id=%s",
            task_id,
            getattr(agent, "id", "-"),
        )
        return False
    from custom_agents.control_runtime import send_task_cancel_response

    try:
        await send_task_cancel_response(
            agent,
            task_info.task,
            task_info.header,
            task_info.meta,
            reason,
            custody_token=valid_custody_token(task_info),
        )
    except asyncio.CancelledError:
        raise
    except Exception as exc:  # noqa: BLE001 - leave unarchived for retry
        logger.warning(
            "Failed to notify requester for confirmed CANCELLED task; keeping record for retry. "
            "event=confirmed_cancelled_response_failed task_id=%s agent_id=%s error_type=%s",
            task_id,
            getattr(agent, "id", "-"),
            type(exc).__name__,
        )
        return False
    protocol1 = getattr(agent, "protocol1", None)
    control_coord = getattr(protocol1, "control_coordinator", None) if protocol1 is not None else None
    if control_coord is not None and callable(getattr(control_coord, "record_task_stopped", None)):
        control_coord.record_task_stopped(task_id, response_sent=True)
    await mark_requester_notified_best_effort(
        agent,
        manager,
        task_id,
        finish_archive=False,
    )
    return True


async def _notify_pending_cancelled_requesters(
    agent: Any,
    manager: Any,
    *,
    now_ts: str,
    spaced_pass: bool,
) -> None:
    run_ops = manager.operations_runtime.run
    notify_candidates = await run_ops(
        partial(
            _pending_cancelled_notification_candidates,
            manager,
            spaced_pass=spaced_pass,
            now_ts=now_ts,
            exclude_task_ids=_in_flight_failure_replies(agent),
        )
    )
    for task_info, _reason in notify_candidates:
        task_id = task_info.task.task_id
        if task_id in _in_flight_failure_replies(agent):
            continue
        with failure_reply_in_flight(agent, task_id):
            still_pending = await run_ops(
                partial(_should_notify_pending_cancelled_candidate, manager),
                task_id,
            )
            if still_pending is None:
                continue
            current_info, current_reason = still_pending
            await _notify_single_cancelled_candidate(
                agent,
                manager,
                current_info,
                reason=current_reason,
            )


async def _schedule_terminal_aar_batches(agent: Any, results: list[Any]) -> None:
    schedule_aar = getattr(agent, "schedule_after_action_report_batch_review", None)
    if not callable(schedule_aar):
        return
    for result in results:
        for batch in getattr(result, "aar_batches", ()) or ():
            try:
                await schedule_aar(batch)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - best-effort per batch
                logger.warning(
                    "Archived completed task, but scheduling its AAR review batch raised. "
                    "event=terminal_aar_batch_schedule_failed task_id=%s batch_id=%s agent_id=%s error_type=%s",
                    getattr(result, "task_id", "-"),
                    getattr(batch, "batch_id", "-"),
                    getattr(agent, "id", "-"),
                    type(exc).__name__,
                )


async def finish_unarchived_terminal_tasks(
    agent: Any,
    now_ts: str,
    *,
    spaced_pass: bool = False,
    notify_failed_requesters: bool = False,
    wake: bool = False,
) -> list[Any]:
    """Finish pending terminalizations recorded in ``execution_state.terminalization_records``.

    - When ``notify_failed_requesters=True``, finalizes the conversation turn
      and notifies each eligible unnotified ``FAILED`` task's requester—and any
      unnotified confirmed Protocol 1 ``CANCELLED`` task's requester—BEFORE
      archiving (forwarding any valid Protocol 1 ``custody_token``), persisting
      ``requester_notified=True`` on success so a send error or crash before
      reply never loses the notification and a crash after persisting the flag
      never notifies twice.
    - Keeps unnotified ``FAILED`` and confirmed Protocol 1 ``CANCELLED`` tasks
      unarchived (bounded by spaced retry limits) until their requester reply
      succeeds.
    - Schedules AAR review batches returned by newly archived ``COMPLETED`` tasks.
    - Wakes the pending-work drain when ``wake=True`` and any pass ran (e.g. a
      plan-step retry or resumed root task may have been enqueued).
    """
    manager = getattr(agent, "task_manager", None)
    if manager is None or not callable(getattr(manager, "finish_pending_terminalizations", None)):
        return []
    run_ops = manager.operations_runtime.run
    send_error = getattr(agent, "send_task_error_response", None)

    if notify_failed_requesters:
        await _notify_pending_failed_requesters(
            agent,
            manager,
            now_ts=now_ts,
            spaced_pass=spaced_pass,
            send_error=send_error,
        )
        await _notify_pending_cancelled_requesters(
            agent,
            manager,
            now_ts=now_ts,
            spaced_pass=spaced_pass,
        )

    results = list(
        await run_ops(
            partial(
                manager.finish_pending_terminalizations,
                now_ts=now_ts,
                spaced_pass=spaced_pass,
                defer_archive_until_notified=callable(send_error),
                exclude_task_ids=tuple(_in_flight_failure_replies(agent)),
            )
        )
    )
    await _drain_awaiting_custody_archives(agent, manager)
    await _schedule_terminal_aar_batches(agent, results)

    if wake and results:
        schedule_pending_work(agent)
    return results


def _should_notify_pending_cancelled_candidate(
    manager: Any,
    task_id: str,
) -> tuple[Any, str] | None:
    """Re-verify on the operations lane that ``task_id`` is an unnotified confirmed CANCELLED task (C05/F1)."""
    execution_state = getattr(manager, "execution_state", None)
    records = getattr(execution_state, "terminalization_records", None)
    if not isinstance(records, dict):
        return None
    record = records.get(task_id)
    if record is None:
        return None
    return _cancelled_notification_candidate_for_record(
        manager,
        task_id,
        record,
        spaced_pass=False,
        now_ts=None,
    )


async def _notify_confirmed_terminal_task_if_pending(
    agent: Any,
    manager: Any,
    task_id: str,
    *,
    send_error: Any,
) -> bool:
    """Send any pending FAILED or CANCELLED requester reply once custody is confirmed.

    Returns ``False`` only when sending a pending ``CANCELLED`` reply raised transiently so the
    caller leaves the task unarchived for retry instead of archiving before notifying.
    """
    if task_id in _in_flight_failure_replies(agent):
        return False
    with failure_reply_in_flight(agent, task_id):
        still_pending_cancel = await manager.operations_runtime.run(
            partial(_should_notify_pending_cancelled_candidate, manager),
            task_id,
        )
        if still_pending_cancel is not None:
            cancel_info, cancel_reason = still_pending_cancel
            return await _notify_single_cancelled_candidate(
                agent,
                manager,
                cancel_info,
                reason=cancel_reason,
            )
        still_pending = await manager.operations_runtime.run(
            partial(_should_notify_pending_failed_candidate, manager),
            task_id,
        )
        if still_pending is None:
            return True
        current_info, current_reason, current_turn_finalized = still_pending
        await _notify_single_failed_candidate(
            agent,
            manager,
            current_info,
            reason=current_reason,
            turn_finalized=current_turn_finalized,
            send_error=send_error,
        )
        return True


async def _archive_confirmed_terminal_task(
    agent: Any,
    manager: Any,
    task_id: str,
    *,
    defer_archive_until_notified: bool,
) -> None:
    finish_fn = getattr(manager, "finish_task_terminalization", None)
    if not callable(finish_fn):
        return
    try:
        result = await manager.operations_runtime.run(
            partial(
                finish_fn,
                task_id,
                spaced_pass=False,
                defer_archive_until_notified=defer_archive_until_notified,
            )
        )
    except asyncio.CancelledError:
        raise
    except RuntimeCustodyLost as exc:
        if custody_moved(agent, task_id, exc):
            return
        raise
    except Exception as exc:  # noqa: BLE001 - sweep will finish archiving
        logger.warning(
            "Finishing adopted terminal task after custody.confirmed raised; leaving for sweep. "
            "event=protocol1_terminal_custody_confirmed_finish_failed agent_id=%s task_id=%s error_type=%s",
            getattr(agent, "id", "-"),
            task_id,
            type(exc).__name__,
        )
        return
    await _drain_awaiting_custody_archives(agent, manager)
    if result is not None:
        await _schedule_terminal_aar_batches(agent, [result])


async def finish_terminal_task_after_custody_confirmed(agent: Any, task_id: str) -> bool:
    """Notify and archive an adopted terminal task once ``custody.confirmed`` grants a fresh token (C02/C05/C17).

    Durable across restarts while the task's persisted ``TaskTerminalizationRecord`` remains live
    (throughout the ``MIN_FORCE_ARCHIVE_AGE_SECONDS`` awaiting-custody window). After a forced-archive
    timeout, in-process late confirmations are handled via ``AwaitingCustodyArchiveMeta``; a process
    restart after forced-archive timeout falls under Step 6 cut-off handling.
    """
    manager = getattr(agent, "task_manager", None)
    if manager is None or not hasattr(manager, "operations_runtime"):
        return False
    run_ops = manager.operations_runtime.run
    if not await run_ops(partial(has_terminalization_record, manager), task_id):
        return False
    task_info = await run_ops(manager.get_task_info, task_id)
    if (
        task_info is None
        or task_info.state not in TERMINALIZED_TASK_STATES
        or bool(getattr(task_info, "awaiting_custody", False))
    ):
        return False

    send_error = getattr(agent, "send_task_error_response", None)
    notified_ok = await _notify_confirmed_terminal_task_if_pending(
        agent, manager, task_id, send_error=send_error
    )
    if notified_ok:
        await _archive_confirmed_terminal_task(
            agent,
            manager,
            task_id,
            defer_archive_until_notified=callable(send_error),
        )
    logger.info(
        "Handled adopted terminal task after custody.confirmed. "
        "event=protocol1_terminal_custody_outcome agent_id=%s task_id=%s outcome=confirmed",
        getattr(agent, "id", "-"),
        task_id,
    )
    return True


async def finish_terminal_task_without_reply(
    agent: Any,
    task_id: str,
    *,
    outcome: str,
) -> bool:
    """Finish local effects and archive an adopted terminal task without sending a reply (C02)."""
    manager = getattr(agent, "task_manager", None)
    if manager is None or not hasattr(manager, "operations_runtime"):
        return False
    run_ops = manager.operations_runtime.run
    if not await run_ops(partial(has_terminalization_record, manager), task_id):
        return False
    task_info = await run_ops(manager.get_task_info, task_id)
    if task_info is None:
        return False
    logger.info(
        "Finishing remaining local effects and archiving terminal task without sending a reply. "
        "event=protocol1_terminal_custody_outcome agent_id=%s task_id=%s outcome=%s",
        getattr(agent, "id", "-"),
        task_id,
        outcome,
    )
    await mark_requester_notified_best_effort(
        agent,
        manager,
        task_id,
        finish_archive=True,
        clear_awaiting_custody=True,
        post_write_event="protocol1_terminal_custody_outcome_archive_failed",
    )
    return True


async def handle_terminal_reply_task_closed(
    agent: Any,
    task_id: str,
    *,
    refused_message_id: str | None = None,
) -> bool:
    """Treat a ``task_closed`` refusal of this task's ``task.result`` as confirmation that the requester was told (C03)."""
    manager = getattr(agent, "task_manager", None)
    if manager is None or not hasattr(manager, "operations_runtime"):
        return False
    run_ops = manager.operations_runtime.run
    if not await run_ops(partial(has_terminalization_record, manager), task_id):
        return False
    task_info = await run_ops(manager.get_task_info, task_id)
    if task_info is None:
        return False
    logger.info(
        "Received task_closed refusal for terminal task.result; marking requester notified and finishing archive. "
        "event=terminal_reply_confirmed_by_task_closed agent_id=%s task_id=%s refused_message_id=%s",
        getattr(agent, "id", "-"),
        task_id,
        refused_message_id or "-",
    )
    await mark_requester_notified_best_effort(
        agent,
        manager,
        task_id,
        finish_archive=True,
        clear_awaiting_custody=True,
        post_write_event="terminal_reply_task_closed_archive_failed",
    )
    return True


__all__ = [
    "custody_coordinator_for_agent",
    "failure_reply_in_flight",
    "finish_terminal_task_after_custody_confirmed",
    "finish_terminal_task_without_reply",
    "finish_unarchived_terminal_tasks",
    "handle_terminal_reply_task_closed",
    "has_terminalization_record",
    "is_terminal_requester_notified",
    "is_terminal_turn_finalized",
    "lookup_durable_cancellation",
    "mark_requester_notified_best_effort",
    "mark_turn_finalized_best_effort",
    "run_cancel_task",
    "run_complete_task",
    "run_fail_task",
    "saved_as_terminal",
    "seconds_until_next_terminalization_retry",
    "terminalized_despite_error",
]
