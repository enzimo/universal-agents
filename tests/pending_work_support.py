"""An agent stand-in that runs the real queue drain, execution slot and deferred inbox.

The drain pass (``UniversalAgent.continue_pending_work``), the queue check,
delivery handling and the deferred inbox are the production code. Only the
task manager is a small in-memory fake that runs on the real operation lane,
so tests can hold a storage call open and deliver a message at an exact point.
The fake never starts a model turn: marking a task in progress is recorded as
"the drain would start it" and refused.
"""

from __future__ import annotations

import asyncio
import logging
import threading
from functools import partial
from types import SimpleNamespace
from typing import Any

from custom_agents import task_message_runtime
from custom_agents.agent_runtime_state import (
    AgentPendingWorkState,
    AgentProtocol1Collaborators,
    AgentRuntimeHousekeepingState,
    AgentStoreRegistry,
    AgentStrandsRuntimeState,
    AgentTurnExecutionState,
    AgentWorkerPoolState,
)
from custom_agents.deferred_message_runtime import (
    DeferredInboxOwner,
    DeferredMessageInbox,
)
from custom_agents.execution_lanes_runtime import ParallelLanes, release_lane
from custom_agents.strands_agent import UniversalAgent
from custom_agents.task_operation_runtime import TaskOperationRuntime
from custom_messages.contracts.envelope_v1 import MessageEnvelope
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.schedule_v1 import ScheduledMessage
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType, ProgressState
from runtime_hosting.agent_execution import MAIN_LANE, AgentExecutionLanes


async def _false(*_args: Any, **_kwargs: Any) -> bool:
    return False


async def _true(*_args: Any, **_kwargs: Any) -> bool:
    return True


def use_simple_queue_checks(monkeypatch) -> None:
    """No orphaned-slot repair or wind-down rules in the queue check."""
    monkeypatch.setattr(task_message_runtime, "release_orphaned_execution_slot", _false)
    monkeypatch.setattr(task_message_runtime, "may_start_next_task", _true)



def idle_runtime_coordinator() -> SimpleNamespace:
    """A runtime coordinator with no runtime mailbox events waiting."""

    async def none_drained(_root: str) -> bool:
        return False

    return SimpleNamespace(
        enabled=lambda: True,
        available=lambda: True,
        runtime=SimpleNamespace(list_deferred_runtime_event_root_ids=lambda: [], get_active_runtime_lease=lambda _root: None),
        drain_deferred_events=none_drained,
    )

class _Repository:
    """The deferred row's named writes succeed and keep nothing; the inbox keeps its own list."""

    def add_deferred_message(self, **_kwargs: Any) -> None:
        pass

    def remove_deferred_messages(self, **_kwargs: Any) -> None:
        pass


class QueueHold:
    """Hold one call to ``get_next_task_to_process`` open until released."""

    def __init__(self) -> None:
        self.armed = False
        self.entered = threading.Event()
        self.released = threading.Event()

    def wait_if_armed(self) -> None:
        if self.armed:
            self.armed = False
            self.entered.set()
            self.released.wait(5)

    async def until_entered(self) -> None:
        await asyncio.to_thread(self.entered.wait, 5)
        assert self.entered.is_set(), "the queue check never started"


class FakeTaskManager:
    """The task-manager calls a drain pass and the scheduler enqueue make."""

    current_task_id: str | None = None  # no task holds the slot
    parallel_lanes_enabled = False  # a worker: everything runs in the main lane

    def __init__(self) -> None:
        self.operations_runtime = TaskOperationRuntime()
        self.queue: list[str] = []
        self.known: set[str] = set()
        self.would_start: list[str] = []
        self.queue_checks = 0
        self.hold = QueueHold()

    def can_start_new_task(self) -> bool:
        return True

    def get_next_task_to_process(self, _lane: str = MAIN_LANE) -> str | None:
        self.hold.wait_if_armed()
        self.queue_checks += 1
        return self.queue[0] if self.queue else None

    def get_task_info(self, task_id: str) -> Any:
        return SimpleNamespace(state=ProgressState.ACCEPTED) if task_id in self.known else None

    def update_main_task_state(self, task_id: str, state: ProgressState, _timestamp: str) -> bool:
        if state == ProgressState.IN_PROGRESS:
            self.would_start.append(task_id)
            self.queue.remove(task_id)
            return False  # no model turn in these tests
        return True

    def is_terminal_state(self, _state: Any) -> bool:
        return False

    def append_runtime_resume_directive(self, *_args: Any, **_kwargs: Any) -> bool:
        return True

    def append_history_entry(self, *_args: Any, **_kwargs: Any) -> bool:
        return True

    def enqueue_task(self, task_id: str, front: bool = False) -> bool:
        self.known.add(task_id)
        self.queue.insert(0, task_id) if front else self.queue.append(task_id)
        return True

    def is_buffer_full(self) -> bool:
        return False


class DrainAgent:
    """Real drain, deferred inbox and slot code around fake storage."""

    continue_pending_work = UniversalAgent.continue_pending_work
    can_continue_pending_work = UniversalAgent.can_continue_pending_work
    check_and_process_next_task = UniversalAgent.check_and_process_next_task
    dispatch_deferred_envelope = UniversalAgent.dispatch_deferred_envelope
    execution_scope = UniversalAgent.execution_scope

    async def admit_envelope(self, envelope: MessageEnvelope) -> None:
        from custom_agents.pending_work_runtime import schedule_pending_work

        await self.deferred_inbox.admit(envelope)
        schedule_pending_work(self)

    def __init__(self, agent_id: str = "agent_worker") -> None:
        self.id = agent_id
        self.name = "Worker"
        self.team_id = "team_drain"
        self.is_team_lead = False
        self.named_agent_type = "WebResearchAgent"
        self.named_agent_type_queue_map: dict[str, str] = {}
        self.nats_max_deliver = 5
        self.paused = False
        self.should_exit = asyncio.Event()
        self.stores = AgentStoreRegistry()
        self.pending_work = AgentPendingWorkState()
        self.turn_execution = AgentTurnExecutionState(
            execution_lanes=AgentExecutionLanes(on_release=partial(release_lane, self)),
            parallel_lanes=ParallelLanes(),
        )
        self.strands_runtime = AgentStrandsRuntimeState()
        self.protocol1 = AgentProtocol1Collaborators()
        self.worker_pool_state = AgentWorkerPoolState()
        self.runtime_housekeeping = AgentRuntimeHousekeepingState()
        self.logger = logging.getLogger("tests.pending_work_support")
        self.task_manager = FakeTaskManager()
        self.dispatched: list[str] = []
        self.deferred_inbox = DeferredMessageInbox(
            owner=DeferredInboxOwner(self.id, self.name, self.team_id, self.named_agent_type),
            repository=_Repository(),
            is_execution_cancelled=_false,
            logger=self.logger,
        )
        self.get_runtime_coordinator = idle_runtime_coordinator

    @property
    def is_executing(self) -> bool:
        return self.turn_execution.execution_lanes.busy

    @property
    def main_lane_busy(self) -> bool:
        return self.turn_execution.execution_lanes.main_busy

    async def refresh_self_agent_state(self, **_kwargs: Any) -> None:
        return None

    async def drain_due_turn_action_outbox(self, _lane: str = "main") -> bool:
        return False

    async def _dispatch_message(self, *, msg_content: Any, **_kwargs: Any) -> None:
        self.dispatched.append(
            getattr(msg_content, "task_id", None)
            or getattr(getattr(msg_content, "payload", None), "task_id", None)
            or getattr(msg_content, "schedule_id", "?")
        )

    def runtime_resume_directive(self, *_args: Any) -> str:
        return "retry"


class Delivery:
    """One broker delivery as ``on_nats_delivery`` receives it."""

    def __init__(self, envelope: MessageEnvelope, route: str) -> None:
        self.envelope = envelope
        self.logical_route = route
        self.source_queue_name = route
        self.transport_subject = route
        self.redelivery_count = 0
        self.max_deliver = 5
        self.stored_at = None
        self.acked = False

    async def ack(self) -> None:
        self.acked = True

    async def nak(self, *_args: Any) -> None:
        raise AssertionError("the message was refused instead of being kept")


def subtask_result(agent: DrainAgent, task_id: str) -> Delivery:
    """A delegated task's result for ``agent``: it needs the execution slot."""
    envelope = MessageEnvelope(
        msg_content=Task(
            task_type=MessageMetaType.RESPONSE, task_id=task_id, parent_task_id="task_parent", answers="done"
        ),
        msg_header=MessageHeader(from_agent_id="agent_other", to_routing_path=agent.id),
        msg_meta=MessageMeta(),
    )
    return Delivery(envelope, agent.id)


def scheduled_delivery(agent: DrainAgent, task_id: str) -> Delivery:
    """A slot-requiring legacy delivery for ``on_nats_delivery`` (Step 8 ``ScheduledMessage``)."""
    envelope = MessageEnvelope(
        msg_content=ScheduledMessage(
            schedule_id=f"sched_{task_id}",
            payload=Task(
                task_type=MessageMetaType.REQUEST,
                task_id=task_id,
                parent_task_id="task_parent",
                problem_statement="done",
            ),
        ),
        msg_header=MessageHeader(from_agent_id="agent_other", to_routing_path=agent.id),
        msg_meta=MessageMeta(),
    )
    return Delivery(envelope, agent.id)


async def settled(agent: DrainAgent) -> None:
    """Wait until no drain runs and loop callbacks have run."""
    for _ in range(3):
        task = agent.pending_work.task
        if task is not None:
            await asyncio.wait_for(asyncio.shield(task), 5)
        await asyncio.sleep(0.05)


def call_tool_on_agent_loop(agent: Any, tool: Any, *args: Any, **kwargs: Any) -> Any:
    """Call a sync tool as Strands does: in a worker thread while the agent loop runs.

    A tool's send runs on the agent loop as owned work, so the stand-in gets
    the loop and the owned-work fields of a running agent for the call.
    """

    async def scenario() -> Any:
        if not hasattr(agent, "turn_execution"):
            agent.turn_execution = AgentTurnExecutionState()
        if not hasattr(agent, "pending_work"):
            agent.pending_work = AgentPendingWorkState()
        agent.turn_execution.runtime_loop = asyncio.get_running_loop()
        agent.should_exit = asyncio.Event()
        agent.pending_work.owned_tasks = set()
        if not hasattr(agent, "logger"):
            agent.logger = logging.getLogger("tests.pending_work_support")
        try:
            return await asyncio.to_thread(tool, *args, **kwargs)
        finally:
            agent.turn_execution.runtime_loop = None

    return asyncio.run(scenario())
