"""An agent draining for another message contract or partition handover stops taking new work.

While the protocol label is a pre-release, hosts of one installation refuse a peer whose
contract digest differs (contract README "Versions"). The process's host
(``custom_agents.agent_host``) learns that its process runs another contract, from the team
services' host record or from ``protocol_mismatch`` (or that a partition is being handed over
to another host), and drains each affected agent on the agent's own loop:

1. **No new work.** The agent leaves shared work queues and stops its protocol 1 pool
   receiver (``UA1_POOL_WORK_<team>``) and new inbox task pulls while keeping
   ``control~<agent>`` open for stops, steers, and custody updates. The team lead's process
   starts no pool or scheduled worker while it drains (``custom_agents.worker_pool_controller``,
   ``custom_agents.schedule_worker_controller``), and no draining agent claims a due
   schedule (``scheduled_runtime._schedule_claim_scope``). Unstarted pre-adoption gone-holder
   takeovers are cancelled while in-flight ``custody.decide`` attempts finish and hand back
   cleanly so zero custody rows are stranded.
2. **The turns in progress finish.** A running turn is not stopped.
3. **What it has not finished goes back over protocol 1 ``task.handback``.** Both pool
   workers (launch-record workers) and non-lead startup workers with a protocol 1 work bridge
   start no unstarted task and, once startup recovery, running turns, and in-flight takeovers
   finish, wind down through ``custom_agents.lease_loss_wind_down`` using the drain's cause
   (``other_message_contract`` or ``partition_handover``, neither counted toward the lost-lease
   interruption streak). Unstarted and queued tasks are handed back via signed protocol 1
   ``task.handback`` so the requester redispatches them with ``body.reassignment``. Started
   tasks waiting on a person, a subtask, or a timed wait that finishes before
   ``agent.schedule_workers.lease_loss_wait_timeout_seconds`` (30 minutes by default) finish
   here until that deadline, while timed waits outlasting the deadline fail immediately; pool
   workers exit when done, whereas startup workers stay attached (retrying handback delivery
   if NATS is temporarily unavailable) until the host flushes outboxes, closes their session,
   and completes ``finish_drain`` / handover. TeamLead finishes already-admitted edge-bound
   person requests instead of handing them back (the gateway does not receive ``task.handback``).

``holds_work`` tells the host whether an agent still holds an unfinished task, an in-flight
custody takeover, an active wind-down, or a request waiting to be admitted, so the host gives
an agent up only once it holds nothing.

**No agent starts in a draining process.** Every start goes through
``AgentInstantiationService.launch``, which refuses while the agent that asks drains (reason
``LAUNCH_REFUSED_OTHER_CONTRACT``, one log line): a new agent would take new work here, and a
replacement for a dead agent would adopt that agent's saved work. Only the team lead's process
starts agents, and the lead drains with its process. The periodic callers that would otherwise
be refused at every pass, the worker pool and scheduled-worker controllers and the lead's
takeover of dead agents' work, ask first and do nothing while it drains.
"""

from __future__ import annotations

import asyncio
import logging
import time
from datetime import datetime, timezone
from functools import partial
from typing import Any

from custom_agents.contract_drain_state import ContractDrain, is_pool_worker
from custom_messages.contracts.worker_handback_v1 import (
    WIND_DOWN_OTHER_CONTRACT,
    WIND_DOWN_PARTITION_HANDOVER,
    WindDownCause,
)

# How often a pool worker checks whether its running turns ended before it winds down.
TURN_POLL_SECONDS = 1.0
# Slow bounded backoff before re-arming a completed startup-worker wind-down pass when
# deferred Task REQUEST handbacks previously failed (C60). Prevents hot-looping on
# 0.5s/5s drain polls while recovering automatically once NATS becomes reachable again.
DEFERRED_HANDBACK_RETRY_BASE_SECONDS = 30.0
DEFERRED_HANDBACK_RETRY_MAX_SECONDS = 300.0
_LOGGER = logging.getLogger(__name__)


def _deferred_handback_retry_delay_seconds(retry_attempt: int) -> float:
    """Return bounded exponential backoff delay (seconds) before retrying failed deferred handbacks."""

    exponent = max(0, min(int(retry_attempt), 10))
    return float(
        min(
            DEFERRED_HANDBACK_RETRY_MAX_SECONDS,
            DEFERRED_HANDBACK_RETRY_BASE_SECONDS * (2**exponent),
        )
    )


def _can_hand_back_on_drain(agent: Any) -> bool:
    """Whether a draining agent hands back unstarted/unfinished tasks via protocol 1 ``task.handback`` (A5, C08).

    - Pool workers (launch-record workers) always hand back unstarted/unfinished tasks and exit.
    - Non-lead startup workers with an attached protocol 1 work bridge also hand back unstarted,
      queued, and awaiting-custody tasks via protocol 1 ``task.handback`` so zero ``claimed``
      custody rows are stranded on the leaving host.
    - TeamLead finishes already-admitted edge-bound person requests instead of handing them back
      (the gateway does not receive ``task.handback``, C08).
    """

    if is_pool_worker(agent):
        return True
    if getattr(agent, "is_team_lead", False):
        return False
    bridge = getattr(agent, "_protocol1_work_bridge", None)
    return bridge is not None and callable(getattr(bridge, "send_task_handback", None))


async def drain_agent(
    agent: Any,
    reason: str,
    *,
    cause: WindDownCause = WIND_DOWN_OTHER_CONTRACT,
) -> None:
    """Drain one agent (module docstring); on its own loop, once. Returns when it took no more new work."""

    state = getattr(agent, "_contract_drain", None)
    worker = is_pool_worker(agent)
    can_hand_back = _can_hand_back_on_drain(agent)
    if state is None:
        state = ContractDrain(
            reason=reason,
            started_at=datetime.now(timezone.utc),
            holds_back_unstarted=can_hand_back,
            cause=cause,
        )
        agent._contract_drain = state
        report = getattr(agent, "_report_record_state", None)
        if callable(report):
            report()
    # Startup may have been subscribing when the drain began; a repeat leaves those queues too.
    state.left_queues += await _leave_shared_queues(agent)
    # A5: Immediately stop protocol 1 pool pulling (inbox_ready also halts protocol 1 inbox pulls
    # while keeping control~<agent> open for stops, steers, and custody updates).
    bridge = getattr(agent, "_protocol1_work_bridge", None)
    stop_pool = getattr(bridge, "stop_pool_receiver", None)
    if callable(stop_pool):
        if await stop_pool():
            state.left_queues += 1
    # C37 / C44 / C46: Cancel unstarted pre-adoption takeovers while letting in-flight custody.decide
    # attempts and already-adopted in-memory task takeovers settle cleanly.
    custody_coord = getattr(bridge, "custody_coordinator", None) or getattr(
        agent, "_protocol1_custody_coordinator", None
    )
    cancel_takeovers = getattr(custody_coord, "cancel_pending_takeovers", None)
    if callable(cancel_takeovers):
        cancel_takeovers(reason=reason)
    if not state.announced:
        headline = (
            "This agent's partition is being handed over to another host: it takes no new work and "
            "finishes or hands back what it holds."
            if state.cause == WIND_DOWN_PARTITION_HANDOVER
            else "This agent's process runs another message contract than its installation: it takes no new work and "
            "finishes or hands back what it holds."
        )
        logger_obj = getattr(agent, "_logger", None)
        if logger_obj is not None:
            logger_obj.warning(
                "%s event=agent_contract_drain_started agent_id=%s cause=%s pool_worker=%s "
                "handback_enabled=%s queues_left=%s reason=%s",
                headline,
                agent.id,
                state.cause,
                worker,
                can_hand_back,
                state.left_queues,
                reason,
            )
        state.announced = True
    if can_hand_back and state.task is None:
        from custom_agents.pending_work_runtime import start_owned_task

        state.task = start_owned_task(
            agent,
            partial(_wind_down_after_running_turns, agent, state, exit_on_complete=worker),
            name=f"{agent.id}:contract_drain",
        )


async def _leave_shared_queues(agent: Any) -> int:
    from custom_transport.nats_adapter import NAMED_WORKER_CONSUMER_ROLE

    ensure_adapter = getattr(agent, "_ensure_nats_transport_adapter", None)
    if not callable(ensure_adapter):
        return 0
    adapter = ensure_adapter()
    if adapter is None:
        return 0
    return int(await adapter.unsubscribe_consumer_role(NAMED_WORKER_CONSUMER_ROLE))


async def _wind_down_after_running_turns(
    agent: Any,
    state: ContractDrain,
    *,
    exit_on_complete: bool = True,
) -> None:
    """After recovery and running turns finish, return unstarted/unfinished work via protocol 1 task.handback."""

    from custom_agents.lease_loss_wind_down import start_lease_loss_wind_down
    from custom_agents.turn_registry import executing_task_ids

    def _has_in_flight_takeovers() -> bool:
        bridge = getattr(agent, "_protocol1_work_bridge", None)
        coord = getattr(bridge, "custody_coordinator", None) or getattr(
            agent, "_protocol1_custody_coordinator", None
        )
        checker = getattr(coord, "has_in_flight_takeovers", None)
        return bool(callable(checker) and checker())

    while (
        not getattr(agent, "_worker_ready", False)
        or executing_task_ids(agent)
        or _has_in_flight_takeovers()
    ) and not agent._should_exit.is_set():
        await asyncio.sleep(TURN_POLL_SECONDS)
    if not agent._should_exit.is_set():
        wind_down_cause: WindDownCause = (
            WIND_DOWN_PARTITION_HANDOVER
            if state.cause == WIND_DOWN_PARTITION_HANDOVER
            else WIND_DOWN_OTHER_CONTRACT
        )
        if exit_on_complete:
            start_lease_loss_wind_down(agent, reason=state.reason, cause=wind_down_cause)
        else:
            start_lease_loss_wind_down(
                agent,
                reason=state.reason,
                cause=wind_down_cause,
                exit_on_complete=False,
            )


async def holds_work(agent: Any) -> bool:
    """Keep startup attached until recovery, running/unfinished work, takeovers, and wind-down finish."""

    if not getattr(agent, "_worker_ready", False):
        return True

    bridge = getattr(agent, "_protocol1_work_bridge", None)
    custody_coord = getattr(bridge, "custody_coordinator", None) or getattr(
        agent, "_protocol1_custody_coordinator", None
    )
    has_takeovers = getattr(custody_coord, "has_pending_takeovers", None)
    if callable(has_takeovers) and has_takeovers():
        return True

    wind_down = getattr(agent, "_lease_loss_wind_down", None)
    wind_down_task = getattr(wind_down, "task", None)
    if wind_down_task is not None and not wind_down_task.done():
        return True

    from custom_agents.lease_loss_wind_down import (
        deferred_item_id,
        is_deferred_task_request,
        start_lease_loss_wind_down,
    )

    task_manager = agent.task_manager
    unfinished = await task_manager.operations_runtime.run(partial(_unfinished_task_ids, task_manager))
    inbox = getattr(agent, "deferred_inbox", None)
    deferred_items = list(inbox.messages) if inbox is not None else []
    deferred_requests = [item for item in deferred_items if is_deferred_task_request(item)]
    # Before wind-down runs, any deferred message counts as held work. Once wind-down has
    # finished, only remaining deferred Task REQUESTs count (non-request entries such as stale
    # results or steering cannot be handed back and must not wedge drain or trigger re-arm loops, C55).
    has_deferred = bool(deferred_requests) if wind_down is not None else bool(deferred_items)
    # CON-3 / FA-5 / C60: If a startup worker's wind-down finished while a late task or request
    # was admitted, re-arm immediately for genuinely new IDs; if previously failed deferred Task
    # REQUESTs remain, retry on a slow bounded backoff so drain recovers once NATS comes back
    # without hot-looping on every 0.5s/5s poll.
    if (unfinished or has_deferred) and wind_down is not None and wind_down_task is not None and wind_down_task.done():
        drain_state = getattr(agent, "_contract_drain", None)
        prior_remaining: frozenset[str] = getattr(wind_down, "last_remaining_ids", frozenset())
        prior_remaining_deferred: frozenset[str] = getattr(
            wind_down, "last_remaining_deferred_ids", frozenset()
        )
        has_new_unfinished = bool(frozenset(unfinished) - prior_remaining)
        deferred_request_ids = frozenset(deferred_item_id(item) for item in deferred_requests)
        has_new_deferred = bool(deferred_request_ids - prior_remaining_deferred)
        finished_at = getattr(wind_down, "finished_at_monotonic", None)
        prior_retry = int(getattr(wind_down, "retry_attempt", 0))
        retry_delay = _deferred_handback_retry_delay_seconds(prior_retry)
        retry_due = (
            bool(deferred_requests)
            and finished_at is not None
            and (time.monotonic() - finished_at) >= retry_delay
        )
        should_exit = getattr(agent, "_should_exit", None)
        exiting = bool(should_exit is not None and should_exit.is_set())
        if (
            (has_new_unfinished or has_new_deferred or retry_due)
            and not exiting
            and drain_state is not None
            and drain_state.holds_back_unstarted
            and not wind_down.exit_on_complete
            and _can_hand_back_on_drain(agent)
        ):
            next_retry_attempt = 0 if (has_new_unfinished or has_new_deferred) else prior_retry + 1
            start_lease_loss_wind_down(
                agent,
                reason=drain_state.reason,
                cause=drain_state.cause,
                exit_on_complete=False,
                retry_attempt=next_retry_attempt,
            )
    return bool(unfinished) or has_deferred


def _unfinished_task_ids(task_manager: Any) -> list[str]:
    """Tasks this agent runs and has not finished; the records of subtasks it delegated are not its own work."""

    delegated_out = set(task_manager.task_state.subtask_to_parent_map)
    return [info.task.task_id for info in task_manager.list_task_infos()
            if info.task.task_id not in delegated_out and not task_manager.is_terminal_state(info.state)]
