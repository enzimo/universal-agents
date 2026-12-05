"""Shared caller-side runtime helpers for guaranteed task terminalization.

Every terminal path (``fail_task``, ``cancel_task``, ``complete_task``) runs
through ``TaskManagerTerminalizationMixin``. When a post-transition write raises
on Pass 1 after the terminal state is already durable, these helpers:

- confirm whether the terminal state persisted on this agent
  (``saved_as_terminal``),
- distinguish custody transfer (``custody_moved``) from post-write errors,
- run the immediate Pass-2 retry via ``finish_task_terminalization`` so
  transient single-fault errors archive on the spot,
- record ``requester_notified`` once a failure response has been sent so
  restarts never tell the requester twice (C04), and
- drive startup and periodic scheduler sweeps over persisted
  ``TaskTerminalizationRecord`` entries (C01, C02, C03).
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
    TerminalizationOutcome,
    _elapsed_seconds,
    saved_as_terminal,
)
from custom_messages.enums import ProgressState
from storage.runtime_custody import RuntimeCustodyLost

logger = logging.getLogger(__name__)


def _in_flight_failure_replies(agent: Any) -> set[str]:
    in_flight = getattr(agent, "_in_flight_failure_reply_task_ids", None)
    if isinstance(in_flight, set):
        return in_flight
    return set()


@contextmanager
def failure_reply_in_flight(agent: Any, task_id: str) -> Iterator[None]:
    """Mark ``task_id`` as currently sending a failure reply so periodic sweeps do not race it."""
    in_flight = getattr(agent, "_in_flight_failure_reply_task_ids", None)
    if not isinstance(in_flight, set):
        in_flight = set()
        try:
            setattr(agent, "_in_flight_failure_reply_task_ids", in_flight)
        except Exception:
            yield
            return
    in_flight.add(task_id)
    try:
        yield
    finally:
        in_flight.discard(task_id)


def _task_left_without_transition(manager: Any, task_id: str) -> bool:
    """True when a task disappeared from memory and is not in this agent's archive (per-task takeover)."""
    return (
        manager.get_task_info(task_id) is None
        and manager.get_task_from_db(task_id) is None
    )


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
    """Persist ``turn_finalized=True`` when the failed task is still unarchived (C17)."""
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
                logger.warning(
                    "Another agent took over a task while marking turn_finalized. "
                    "event=%s task_id=%s agent_id=%s error_type=%s",
                    custody_moved_event,
                    task_id,
                    getattr(agent, "id", "-"),
                    type(exc).__name__,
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


async def mark_requester_notified_best_effort(
    agent: Any,
    manager: Any,
    task_id: str,
    *,
    finish_archive: bool = True,
    post_write_event: str | None = None,
    custody_moved_event: str | None = None,
) -> None:
    """Persist ``requester_notified=True`` and finish archiving when the failed task is still unarchived."""
    mark = getattr(manager, "mark_terminal_requester_notified", None)
    run_ops = manager.operations_runtime.run
    if callable(mark):
        try:
            await run_ops(mark, task_id)
        except asyncio.CancelledError:
            raise
        except RuntimeCustodyLost as exc:
            if custody_moved(agent, task_id, exc):
                if custody_moved_event:
                    logger.warning(
                        "Another agent took over a task while marking requester_notified. "
                        "event=%s task_id=%s agent_id=%s error_type=%s",
                        custody_moved_event,
                        task_id,
                        getattr(agent, "id", "-"),
                        type(exc).__name__,
                    )
                return
            raise
        except Exception as exc:  # noqa: BLE001 - notification already sent
            logger.warning(
                "Requester was notified for a failed task, but marking requester_notified raised. "
                "event=terminal_requester_notified_mark_failed task_id=%s agent_id=%s error_type=%s",
                task_id,
                getattr(agent, "id", "-"),
                type(exc).__name__,
            )
    if not finish_archive:
        return
    finish_fn = getattr(manager, "finish_task_terminalization", None)
    if not callable(finish_fn):
        return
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
    except asyncio.CancelledError:
        raise
    except RuntimeCustodyLost as exc:
        if custody_moved(agent, task_id, exc):
            if custody_moved_event:
                logger.warning(
                    "Another agent took over a task while archiving after requester reply. "
                    "event=%s task_id=%s agent_id=%s error_type=%s",
                    custody_moved_event,
                    task_id,
                    getattr(agent, "id", "-"),
                    type(exc).__name__,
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
            logger.warning(
                "Another agent took over a task this agent tried to move to %s; "
                "leaving it to that agent without answering. "
                "event=%s task_id=%s agent_id=%s error_type=%s",
                state.value,
                custody_moved_event,
                task_id,
                getattr(agent, "id", "-"),
                type(error).__name__,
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
                    logger.warning(
                        "Another agent took over a task during immediate terminalization retry; "
                        "leaving it to that agent without answering. "
                        "event=%s task_id=%s agent_id=%s error_type=%s",
                        custody_moved_event,
                        task_id,
                        getattr(agent, "id", "-"),
                        type(retry_exc).__name__,
                    )
                    return TerminalizationOutcome(
                        terminalized=False, archived=False, custody_lost=True
                    )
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
            if result is not None:
                return TerminalizationOutcome(
                    terminalized=True,
                    archived=bool(result.archived),
                    aar_batches=tuple(result.aar_batches),
                )
        return TerminalizationOutcome(terminalized=True, archived=False)

    if custody_moved(agent, task_id, error):
        logger.warning(
            "Another agent took over a task this agent tried to move to %s; "
            "leaving it to that agent without answering. "
            "event=%s task_id=%s agent_id=%s error_type=%s",
            state.value,
            custody_moved_event,
            task_id,
            getattr(agent, "id", "-"),
            type(error).__name__,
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
                logger.warning(
                    "Another agent took over a task while moving it to %s; "
                    "leaving it to that agent without answering. "
                    "event=%s task_id=%s agent_id=%s",
                    ProgressState.FAILED.value,
                    custody_moved_event,
                    task_id,
                    getattr(agent, "id", "-"),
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
                )
            )
        )
        if not cancelled:
            if await run_ops(partial(_task_left_without_transition, manager), task_id):
                logger.warning(
                    "Another agent took over a task while moving it to %s; "
                    "leaving it to that agent without answering. "
                    "event=%s task_id=%s agent_id=%s",
                    ProgressState.CANCELLED.value,
                    custody_moved_event,
                    task_id,
                    getattr(agent, "id", "-"),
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
) -> TerminalizationOutcome:
    """Call ``agent.task_manager.complete_task`` with post-save recovery and AAR batch return."""
    manager = agent.task_manager
    run_ops = manager.operations_runtime.run
    try:
        batches = await run_ops(manager.complete_task, task_id, timestamp)
        if not batches and not await run_ops(
            partial(saved_as_terminal, manager), task_id, ProgressState.COMPLETED
        ):
            if await run_ops(partial(_task_left_without_transition, manager), task_id):
                logger.warning(
                    "Another agent took over a task while moving it to %s; "
                    "leaving it to that agent without answering. "
                    "event=%s task_id=%s agent_id=%s",
                    ProgressState.COMPLETED.value,
                    custody_moved_event,
                    task_id,
                    getattr(agent, "id", "-"),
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


def _pending_failed_notification_candidates(
    manager: Any,
    *,
    spaced_pass: bool = False,
    now_ts: str | None = None,
    exclude_task_ids: Collection[str] = (),
) -> list[tuple[Any, str, bool]]:
    """Collect unarchived FAILED tasks whose requester has not yet been notified (C01, C04, F2, C17)."""
    execution_state = getattr(manager, "execution_state", None)
    records = getattr(execution_state, "terminalization_records", None)
    if not isinstance(records, dict):
        return []
    excluded = set(exclude_task_ids)
    candidates: list[tuple[Any, str, bool]] = []
    for task_id, record in list(records.items()):
        if task_id in excluded:
            continue
        if record.terminal_state != ProgressState.FAILED or record.requester_notified:
            continue
        if spaced_pass and now_ts is not None:
            anchor = record.last_spaced_attempt_at or record.first_failed_at
            if (
                anchor is not None
                and _elapsed_seconds(anchor, now_ts) < MIN_SPACED_RETRY_INTERVAL_SECONDS
            ):
                continue
        task_info = manager.get_task_info(task_id)
        if task_info is None or task_info.state != ProgressState.FAILED:
            continue
        if not bool(getattr(task_info.meta, "is_response_requested", False)):
            continue
        reason = record.reason or (
            "; ".join(str(err) for err in (task_info.task.errors or []) if str(err).strip())
            or "Task failed before completing."
        )
        candidates.append((task_info, reason, bool(record.turn_finalized)))
    return candidates


def _next_terminalization_retry_delay(manager: Any, now_dt: datetime) -> float | None:
    """Compute seconds until the earliest pending terminalization record is eligible for retry."""
    execution_state = getattr(manager, "execution_state", None)
    records = getattr(execution_state, "terminalization_records", None)
    if not isinstance(records, dict) or not records:
        return None
    earliest_remaining: float | None = None
    for record in records.values():
        anchor = record.last_spaced_attempt_at or record.first_failed_at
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
      and notifies each eligible unnotified ``FAILED`` task's requester BEFORE
      archiving, persisting ``requester_notified=True`` on success so a send
      error or crash before reply never loses the notification and a crash
      after persisting the flag never notifies twice (F2, C04).
    - Keeps unnotified ``FAILED`` tasks unarchived (bounded by spaced retry
      limits) until their requester reply succeeds.
    - Schedules AAR review batches returned by newly archived ``COMPLETED`` tasks (C03).
    - Wakes the pending-work drain when ``wake=True`` and any pass ran (e.g. a
      plan-step retry or resumed root task may have been enqueued).
    """
    manager = getattr(agent, "task_manager", None)
    if manager is None or not callable(getattr(manager, "finish_pending_terminalizations", None)):
        return []
    run_ops = manager.operations_runtime.run
    send_error = getattr(agent, "_send_task_error_response", None)

    if notify_failed_requesters:
        notify_candidates = await run_ops(
            partial(
                _pending_failed_notification_candidates,
                manager,
                spaced_pass=spaced_pass,
                now_ts=now_ts,
                exclude_task_ids=_in_flight_failure_replies(agent),
            )
        )
        finalize_turn = getattr(agent, "_finalize_conversation_turn", None)
        notify_context = getattr(agent, "_notify_context_after_turn", None)
        for task_info, reason, turn_finalized in notify_candidates:
            task_id = task_info.task.task_id
            if not turn_finalized:
                finalized_ok = False
                if callable(finalize_turn):
                    try:
                        await finalize_turn(task_info, task_status=ProgressState.FAILED.value)
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:  # noqa: BLE001 - best-effort startup cleanup
                        logger.warning(
                            "Failed to finalize conversation turn for recovered FAILED task. "
                            "event=recovered_failed_finalize_conversation_error task_id=%s agent_id=%s error_type=%s",
                            task_id,
                            getattr(agent, "id", "-"),
                            type(exc).__name__,
                        )
                    else:
                        finalized_ok = True
                elif callable(notify_context):
                    # UniversalAgent._finalize_conversation_turn already calls
                    # _notify_context_after_turn; only call it directly when absent (F11).
                    try:
                        await notify_context(task_info=task_info, task_status=ProgressState.FAILED.value)
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:  # noqa: BLE001 - best-effort startup cleanup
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
            if callable(send_error):
                try:
                    await send_error(task_info.task, task_info.header, task_info.meta, reason)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:  # noqa: BLE001 - leave unarchived for retry (F2)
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

    results = list(
        await run_ops(
            partial(
                manager.finish_pending_terminalizations,
                now_ts=now_ts,
                spaced_pass=spaced_pass,
                defer_archive_until_notified=callable(send_error),
            )
        )
    )

    schedule_aar = getattr(agent, "_schedule_after_action_report_batch_review", None)
    if callable(schedule_aar):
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

    if wake and results:
        schedule_pending_work(agent)
    return results


__all__ = [
    "TerminalizationOutcome",
    "failure_reply_in_flight",
    "finish_unarchived_terminal_tasks",
    "is_terminal_requester_notified",
    "is_terminal_turn_finalized",
    "mark_requester_notified_best_effort",
    "mark_turn_finalized_best_effort",
    "run_cancel_task",
    "run_complete_task",
    "run_fail_task",
    "saved_as_terminal",
    "seconds_until_next_terminalization_retry",
    "terminalized_despite_error",
]
