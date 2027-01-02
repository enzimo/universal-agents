"""A worker whose model provider refuses calls waits and retries; it does not ask anyone.

Before worker pools, a delegated task whose provider stayed overloaded after
Strands retries and model failover was paused and its requester asked the
person what to do, once per task; with dozens of workers that floods the
person with questions, and every waiting worker went on taking new tasks that
hit the same limit. Now, for delegated work (owner's decision 2026-10-04):

1. The worker records a provider-limit event (``storage.worker_pool_repository``),
   which the worker pool controller counts per worker type: it starts no more
   workers of the type and, past ``provider_limit.review_events`` events in
   ``provider_limit.review_window_minutes``, gives TeamArchitect a review (it may
   choose fewer workers or to let tasks wait).
2. The worker records any tool calls executed during the interrupted turn as a
   turn work note (``custom_agents.turn_work_notes``), pauses the task,
   schedules a retry after ``provider_limit.cooldown_seconds`` (doubling each
   time, at most ``max_cooldown_seconds``), and takes no new work until then
   (``pool_intake.may_take_pool_task``). Recording executed tool calls ensures
   the resumed worker continues from prior progress instead of repeating
   completed side effects.
3. After ``provider_limit.max_retries`` waits the task fails with a typed
   failure (``TaskFailureV1``, category ``provider_limited``), so the requester's
   trusted code knows why without reading error text.

TeamArchitect's own tasks keep the person-guided pause.
"""

from __future__ import annotations

from collections.abc import Mapping
import time
from datetime import datetime, timedelta, timezone
from functools import partial
from typing import Any, Optional

from custom_agents.model_failover_runtime import ProviderFailoverRequeued
from custom_agents.turn_work_notes import (
    ENDED_BY_FAILOVER_REQUEUE,
    ENDED_BY_PROVIDER_COOLDOWN,
    TURN_WORK_EVENT,
    note_details,
    note_summary,
    tool_calls_from_messages,
)
from ua_kernel.provider_errors import classify_provider_error
from custom_messages.contracts.delegated_work_v1 import TaskFailureCategory, TaskFailureV1
from custom_messages.contracts.task_v1 import entry_written_by_this_task
from custom_messages.enums import (
    ProgressState,
    TaskHistoryImportance,
    TaskHistorySource,
    TaskHistoryType,
)
from storage.worker_pool_repository import ProviderLimitEventV1

PROVIDER_LIMIT_COOLDOWN_EVENT = "provider_limit_cooldown"
_DECISION_TOOL_NAMES = frozenset(
    {
        "ModelAgentTurnDecision",
        "ModelWorkerTurnDecision",
        "CompatibleModelAgentTurnDecision",
        "CompatibleWorkerTurnDecision",
    }
)


class ProviderCooldownScheduled(ProviderFailoverRequeued):
    """The task was paused to retry after the provider's limit; it is not failed."""


class ProviderLimitExhausted(RuntimeError):
    """Retries after a provider limit ran out; the task fails with ``failure``."""

    def __init__(self, message: str, failure: TaskFailureV1) -> None:
        super().__init__(message)
        self.failure = failure


def _cooldowns_so_far(task_info: Any) -> int:
    return sum(
        1
        for entry in (task_info.task.execution_history or [])
        if entry_written_by_this_task(entry, events=PROVIDER_LIMIT_COOLDOWN_EVENT)
    )


def _active_strands_messages(agent: Any, task_id: str) -> list[Any]:
    from custom_agents._ports import TURN_CONTEXT_PORT

    if TURN_CONTEXT_PORT.is_bound():
        work = TURN_CONTEXT_PORT.require().current_task_work()
        if work is not None:
            if getattr(work, "handling_finished", False) or getattr(work, "task_id", None) != task_id:
                return []
            parts = getattr(work, "strands", None)
            if parts is not None:
                strands_agent = getattr(parts, "agent", None)
                return list(getattr(strands_agent, "messages", None) or [])
    strands_runtime = getattr(agent, "strands_runtime", None)
    strands_agent = getattr(strands_runtime, "strands_agent", None)
    return list(getattr(strands_agent, "messages", None) or [])


def _already_recorded_failover_work_note(task_info: Any) -> bool:
    """Whether the latest own-task history entry already saved this turn's tools during failover."""

    history = getattr(getattr(task_info, "task", None), "execution_history", None) or ()
    for entry in reversed(history):
        if not entry_written_by_this_task(entry):
            continue
        if not entry_written_by_this_task(entry, events=TURN_WORK_EVENT):
            return False
        details = (
            entry.get("details")
            if isinstance(entry, Mapping)
            else getattr(entry, "details", None)
        )
        return isinstance(details, Mapping) and details.get("ended_by") == ENDED_BY_FAILOVER_REQUEUE
    return False


async def _record_cooldown_turn_work(
    agent: Any,
    *,
    task_info: Any,
    task_id: str,
    now_ts: str,
) -> None:
    if _already_recorded_failover_work_note(task_info):
        return
    messages = _active_strands_messages(agent, task_id)
    if not messages:
        return
    resolve_name = getattr(getattr(agent, "turn_executor", None), "resolve_tool_name", None)
    tool_calls = tool_calls_from_messages(
        messages,
        exclude_tool_names=_DECISION_TOOL_NAMES,
        resolve_name=resolve_name if callable(resolve_name) else None,
    )
    if not tool_calls:
        return
    details = note_details(
        tool_calls=tool_calls,
        sent=[],
        started_wait=False,
        ended_by=ENDED_BY_PROVIDER_COOLDOWN,
    )
    run = agent.task_manager.operations_runtime.run
    record_fn = getattr(agent.task_manager, "record_turn_work", None)
    try:
        if callable(record_fn):
            await run(
                partial(
                    record_fn,
                    task_id,
                    details,
                    agent_name=getattr(agent, "name", None),
                    agent_id=getattr(agent, "id", None),
                )
            )
        else:
            await run(
                agent.task_manager.append_history_entry,
                task_id,
                note_summary(details),
                source=TaskHistorySource.SYSTEM,
                entry_type=TaskHistoryType.TASK_EVENT,
                importance=TaskHistoryImportance.HIGH,
                timestamp=now_ts,
                agent_name=getattr(agent, "name", None),
                agent_id=getattr(agent, "id", None),
                details=details,
            )
    except Exception:
        agent.logger.exception(
            "Could not save turn tool work before provider-limit cooldown; the resumed turn may "
            "repeat work. event=provider_limit_turn_work_note_failed agent_id=%s task_id=%s",
            getattr(agent, "id", "unknown"),
            task_id,
        )


def _record_event(agent: Any, *, task_id: str, status_code: Optional[int]) -> None:
    from custom_agents._ports import WORKER_POOL_LIMITS_PORT

    WORKER_POOL_LIMITS_PORT.require().worker_pool_repository(agent).record_provider_limit(
        ProviderLimitEventV1(
            team_id=str(agent.team_id),
            agent_type=str(agent.named_agent_type or ""),
            agent_id=str(agent.id),
            task_id=task_id,
            provider=getattr(agent, "model_provider", None),
            model_id=getattr(agent, "model_id", None),
            status_code=status_code,
            at_utc=datetime.now(timezone.utc),
        )
    )


async def handle_delegated_provider_limit(agent: Any, *, task_info: Any, error: BaseException) -> None:
    """Wait out a provider limit on a delegated task; always raises.

    Raises ``ProviderCooldownScheduled`` after pausing the task with a retry
    timer, or ``ProviderLimitExhausted`` once retries are used up.
    """

    from custom_agents.worker_pool_settings import current_worker_pool_settings

    settings = current_worker_pool_settings(agent).provider_limit
    task_id = task_info.task.task_id
    run = agent.task_manager.operations_runtime.run
    status_code = classify_provider_error(error).status_code
    try:
        await run(partial(_record_event, agent, task_id=task_id, status_code=status_code))
    except Exception:
        agent.logger.exception(
            "Could not record a provider-limit event. event=provider_limit_event_failed "
            "agent_id=%s task_id=%s",
            agent.id,
            task_id,
        )
    waited = _cooldowns_so_far(task_info)
    if waited >= settings.max_retries:
        failure = TaskFailureV1(
            category=TaskFailureCategory.PROVIDER_LIMITED,
            provider=getattr(agent, "model_provider", None),
            model_id=getattr(agent, "model_id", None),
            status_code=status_code,
            attempts=waited,
        )
        agent.logger.error(
            "The model provider kept refusing calls; the delegated task fails as provider-limited. "
            "event=provider_limit_retries_exhausted agent_id=%s task_id=%s retries=%s provider=%s "
            "model=%s status_code=%s",
            agent.id,
            task_id,
            waited,
            failure.provider,
            failure.model_id,
            status_code,
        )
        raise ProviderLimitExhausted(
            "The model provider kept refusing calls (rate limit, quota or overload) after "
            f"{waited} retries, so this task could not be finished now.",
            failure,
        ) from error
    delay = min(settings.cooldown_seconds * (2**waited), settings.max_cooldown_seconds)
    retry_at = datetime.now(timezone.utc) + timedelta(seconds=delay)
    agent.pending_work.provider_cooldown_until = time.monotonic() + delay
    agent.pending_work.provider_cooldown = {
        "provider": getattr(agent, "model_provider", None),
        "model_id": getattr(agent, "model_id", None),
        "until_utc": retry_at.isoformat(),
        "task_id": task_id,
    }
    now_ts = datetime.now(timezone.utc).isoformat()
    await _record_cooldown_turn_work(agent, task_info=task_info, task_id=task_id, now_ts=now_ts)
    await run(
        agent.task_manager.append_history_entry,
        task_id,
        f"The model provider refused calls; retrying in {int(delay)} seconds "
        f"(retry {waited + 1} of {settings.max_retries}). This worker takes no new work meanwhile.",
        source=TaskHistorySource.SYSTEM,
        entry_type=TaskHistoryType.ERROR_EVENT,
        importance=TaskHistoryImportance.HIGH,
        timestamp=now_ts,
        details={
            "event": PROVIDER_LIMIT_COOLDOWN_EVENT,
            "retry": waited + 1,
            "max_retries": settings.max_retries,
            "delay_seconds": delay,
            "retry_at": retry_at.isoformat(),
            "status_code": status_code,
        },
    )
    await run(agent.task_manager.update_main_task_state, task_id, ProgressState.PAUSED, now_ts)
    await agent.schedule_provider_cooldown_retry(task_info=task_info, retry_at=retry_at)
    agent.logger.warning(
        "The model provider refused calls; the worker waits before retrying its task and "
        "takes no new work. event=provider_limit_cooldown agent_id=%s agent_type=%s task_id=%s "
        "retry=%s delay_seconds=%s status_code=%s",
        agent.id,
        agent.named_agent_type,
        task_id,
        waited + 1,
        delay,
        status_code,
    )
    raise ProviderCooldownScheduled(f"Provider limit: retry scheduled at {retry_at.isoformat()}.") from error


__all__ = [
    "PROVIDER_LIMIT_COOLDOWN_EVENT",
    "ProviderCooldownScheduled",
    "ProviderLimitExhausted",
    "handle_delegated_provider_limit",
]
