"""An agent whose process runs another message contract than its installation stops taking new work.

While the protocol label is a pre-release, hosts of one installation refuse a peer whose
contract digest differs (contract README "Versions"). The process's host
(``custom_agents.agent_host``) learns that its process runs another contract, from the team
services' host record or from ``protocol_mismatch``, and drains each agent it runs here, on
the agent's own loop. Queued task work still runs on today's queues in this phase, so
draining an agent means:

1. **No new work.** The agent leaves the queues every agent of a type shares: its type's
   queue and, for the team lead, the team's. Their messages stay there, unread by this
   agent, for another agent of the type (the team lead's worker pools start one when tasks
   wait) or for the next team lead; the team lead's process starts no pool or scheduled
   worker while it drains (``custom_agents.worker_pool_controller``,
   ``custom_agents.schedule_worker_controller``), and no draining agent claims a due
   schedule, whose run it would admit as a task of its own
   (``scheduled_runtime._schedule_claim_scope``): the schedule stays due for the next team
   lead on the installation's contract, which fires it once. Its own route, which carries
   the replies to what it holds, and its controls are still read.
2. **The turns in progress finish.** A running turn is not stopped.
3. **What it has not finished goes back where this release has a way.** A pool worker (one
   started with a launch record) starts no task it has not started yet and, once startup
   recovery and its running turns ended, winds down as after a lost launch lease
   (``custom_agents.lease_loss_wind_down``), naming its own cause in its logs and texts and
   counted as no interruption, nor as a lost worker by a delegated task's requester
   (``custom_agents.delegated_work_runtime``): the tasks it has not started go back to the
   team lead, which sends them out again on the type's queue; tasks that wait on a person,
   a subtask or a timed wait that can end before that wind-down's deadline finish here until
   the deadline, because their replies or paused turns live on this agent, while any
   ``WAITING`` timed wait whose ``resume_at`` outlasts the wind-down deadline (with no held
   answer) fails at once once that wind-down starts; then the worker exits. Pool workers run
   in the team lead's process, so the lead drains with them: what they return waits in the
   lead's queue for a team lead on the installation's contract. The team lead and startup
   agents have no way to hand a task back in this phase (``task.handback`` comes with the
   queued work of protocol 1) and have no wind-down deadline: they finish here what they
   already admitted (including timed waits) and take nothing new.

``holds_work`` tells the host whether an agent still holds an unfinished task or a request
waiting to be admitted, so the host gives an agent up only once it holds nothing.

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
from datetime import datetime, timezone
from functools import partial
from typing import Any

from custom_agents.contract_drain_state import ContractDrain, is_pool_worker

# How often a pool worker checks whether its running turns ended before it winds down.
TURN_POLL_SECONDS = 1.0
_LOGGER = logging.getLogger(__name__)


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


async def drain_agent(agent: Any, reason: str) -> None:
    """Drain one agent (module docstring); on its own loop, once. Returns when it took no more new work."""

    state = getattr(agent, "_contract_drain", None)
    worker = is_pool_worker(agent)
    can_hand_back = _can_hand_back_on_drain(agent)
    if state is None:
        state = ContractDrain(
            reason=reason,
            started_at=datetime.now(timezone.utc),
            holds_back_unstarted=can_hand_back,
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
    # C37 / C44: Cancel unstarted pre-adoption takeovers while letting in-flight custody.decide RPCs
    # and already-adopted in-memory task takeovers finish cleanly.
    custody_coord = getattr(bridge, "custody_coordinator", None) or getattr(
        agent, "_protocol1_custody_coordinator", None
    )
    cancel_takeovers = getattr(custody_coord, "cancel_pending_takeovers", None)
    if callable(cancel_takeovers):
        cancel_takeovers(reason=reason)
    if not state.announced:
        agent._logger.warning(
            "This agent's process runs another message contract than its installation: it takes no new work and "
            "finishes or hands back what it holds. event=agent_contract_drain_started agent_id=%s pool_worker=%s "
            "handback_enabled=%s queues_left=%s reason=%s",
            agent.id,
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

    adapter = agent._ensure_nats_transport_adapter()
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
    from custom_messages.contracts.worker_handback_v1 import WIND_DOWN_OTHER_CONTRACT

    while (not getattr(agent, "_worker_ready", False) or executing_task_ids(agent)) and not agent._should_exit.is_set():
        await asyncio.sleep(TURN_POLL_SECONDS)
    if not agent._should_exit.is_set():
        if exit_on_complete:
            start_lease_loss_wind_down(agent, reason=state.reason, cause=WIND_DOWN_OTHER_CONTRACT)
        else:
            start_lease_loss_wind_down(
                agent,
                reason=state.reason,
                cause=WIND_DOWN_OTHER_CONTRACT,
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

    task_manager = agent.task_manager
    unfinished = await task_manager.operations_runtime.run(partial(_unfinished_task_ids, task_manager))
    inbox = getattr(agent, "deferred_inbox", None)
    return bool(unfinished) or bool(inbox is not None and list(inbox.messages))


def _unfinished_task_ids(task_manager: Any) -> list[str]:
    """Tasks this agent runs and has not finished; the records of subtasks it delegated are not its own work."""

    delegated_out = set(task_manager.task_state.subtask_to_parent_map)
    return [info.task.task_id for info in task_manager.list_task_infos()
            if info.task.task_id not in delegated_out and not task_manager.is_terminal_state(info.state)]
