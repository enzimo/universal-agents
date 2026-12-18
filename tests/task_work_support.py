"""Bind the task a test's direct tool calls work for (``custom_tools.runtime_context.task_work``).

Production code binds a task's work record around the task's handling (its
model turn and the saving of its result); tools and hooks read their task
from it, never from agent-wide state. Tests that call tools or hooks directly
bind it here instead:

- ``bind_task(task_id)`` binds a task explicitly;
- ``set_agent_ref(agent)`` makes ``agent`` the agent of the following calls
  and binds the task the test gave it (its ``test_task_id``). A test agent
  without one leaves the binding as it is. It never falls back to the task
  manager's main slot (``current_task_id``): production does not read it, and
  the fallback hid code paths that run with no task bound (PR #57 review).

``conftest.isolate_task_work_between_tests`` clears the binding after every
test, so it never leaks into the next one.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any, TypeVar

from custom_agents.agent_runtime_state import (
    AgentPendingWorkState,
    AgentProtocol1Collaborators,
    AgentRuntimeHousekeepingState,
    AgentStoreRegistry,
    AgentStrandsRuntimeState,
    AgentTurnExecutionState,
    AgentWorkerPoolState,
)
from custom_agents.execution_lanes_runtime import ParallelLanes
from custom_tools.runtime_context import _task_work, task_work
from ua_kernel.ports.turn_context import TaskWork
from custom_tools.runtime_context import set_agent_ref as _set_agent_ref
from runtime_hosting.agent_execution import AgentExecutionLanes


class FakeProtocol1AccessBridge:
    """In-process Protocol 1 access wire bridge for unit tests (C03, C28).

    Routes ``send_access_request`` and ``send_access_withdraw`` through the
    test agent's ``AccessRequests`` service and returns the exact wire status
    payloads ``team_services.access_requests`` produces, while keeping
    production ``custom_tools/providers/access.py`` strictly wire-only.
    """

    def __init__(self, agent: Any) -> None:
        self._agent = agent

    async def send_access_request(
        self,
        *,
        request_id: str,
        task_id: str,
        target_kind: str,
        target_id: str,
        level: str,
        lifetime: str,
        reason: str,
        hand_on: bool = False,
        hours: int | None = None,
        action_digest: str | None = None,
        authority: Any = None,
        wait_timeout_seconds: float = 5.0,
    ) -> dict[str, Any]:
        del authority, wait_timeout_seconds
        from access_control.decisions import FolderTargetRefused, HandDownRefused
        from access_control.folders import FolderIdError
        from custom_agents.access_runtime import (
            live_custody_token_for_task,
            runtime_access,
            runtime_requests,
            task_access,
        )
        from custom_messages.contracts.access_v2 import (
            AccessLevel,
            AccessRequestStatus,
            GrantLifetime,
            TargetKind,
            TargetRefV1,
        )
        from custom_tools.runtime_context import active_task_context

        access = runtime_access(self._agent)
        requests = runtime_requests(self._agent)
        principal, person, active_tid = task_access(self._agent, access)
        _tid, meta = active_task_context(self._agent)
        try:
            outcome = requests.submit(
                requester=principal,
                person=person,
                target=TargetRefV1(kind=TargetKind(target_kind), id=target_id),
                level=AccessLevel(level),
                reason=reason,
                lifetime=GrantLifetime(lifetime),
                hours=hours,
                task_id=active_tid or task_id,
                conversation_id=getattr(meta, "conversation_id", None),
                hand_on=hand_on,
                request_id=request_id,
                action_digest=action_digest,
                custody_token=live_custody_token_for_task(self._agent, active_tid or task_id),
            )
        except (HandDownRefused, FolderTargetRefused, FolderIdError, ValueError) as exc:
            msg = str(exc)
            code = "blocked" if "blocked" in msg.lower() else "not_allowed"
            return {"state": "refused", "code": code, "message": msg}
        if outcome.already_held or outcome.request is None:
            return {"state": "already_held"}
        if outcome.request.status is AccessRequestStatus.GRANTED:
            return {
                "state": "handed_down",
                "level": outcome.grant.level.value if outcome.grant else outcome.request.level.value,
                "lifetime": outcome.grant.lifetime.value if outcome.grant else GrantLifetime.TASK.value,
            }
        decider = "administrator" if outcome.request.person_lacks_access else "person"
        return {"state": "waiting", "decider": decider}

    async def send_access_withdraw(
        self,
        *,
        access_request_id: str,
        reason: str | None = None,
        authority: Any = None,
        timeout: float = 10.0,
    ) -> dict[str, Any]:
        del authority, timeout
        from custom_agents.access_runtime import agent_principal, runtime_requests
        from custom_messages.contracts.access_v2 import AccessRequestStatus

        requests = runtime_requests(self._agent)
        principal = agent_principal(self._agent)
        stored = requests.service.store.get_request(access_request_id)
        if stored is None or stored.team_id != requests.service.team_id:
            return {"outcome": "not_found", "message": f"Access request {access_request_id} was not found."}
        owner_work_id = stored.work_id or stored.task_id
        if principal.work_id and owner_work_id != principal.work_id:
            return {"outcome": "not_own_request", "message": "A lead may withdraw access requests only for its own request."}
        if stored.status is not AccessRequestStatus.WAITING:
            return {"outcome": "ok", "state": "already_decided", "decided_state": stored.status.value}
        requests.withdraw(access_request_id, why=reason or "Withdrawn by team lead.")
        return {"outcome": "ok", "state": "withdrawn"}


_FAKE_AGENT_LOOP: Any = None
_FAKE_AGENT_LOOP_LOCK: Any = None


def _ensure_fake_agent_loop() -> Any:
    """Return a shared running background event loop for sync unit tests calling ``run_agent_coroutine`` (C36)."""
    import asyncio
    import threading

    global _FAKE_AGENT_LOOP, _FAKE_AGENT_LOOP_LOCK
    if _FAKE_AGENT_LOOP_LOCK is None:
        _FAKE_AGENT_LOOP_LOCK = threading.Lock()
    with _FAKE_AGENT_LOOP_LOCK:
        if _FAKE_AGENT_LOOP is not None and _FAKE_AGENT_LOOP.is_running():
            return _FAKE_AGENT_LOOP
        loop = asyncio.new_event_loop()
        ready = threading.Event()

        def _runner() -> None:
            asyncio.set_event_loop(loop)
            ready.set()
            loop.run_forever()

        thread = threading.Thread(target=_runner, name="test-fake-agent-loop", daemon=True)
        thread.start()
        ready.wait(timeout=5.0)
        _FAKE_AGENT_LOOP = loop
        return loop


def attach_fake_access_bridge(agent: Any) -> Any:
    """Attach ``FakeProtocol1AccessBridge`` and running loop/owned-task attrs if missing on a test agent (C36)."""
    import threading

    if agent is not None:
        if not hasattr(agent, "protocol1") or getattr(agent, "protocol1", None) is None:
            try:
                setattr(agent, "protocol1", AgentProtocol1Collaborators())
            except (AttributeError, TypeError):
                pass
        protocol1 = getattr(agent, "protocol1", None)
        if protocol1 is not None and protocol1.work_bridge is None:
            try:
                protocol1.work_bridge = FakeProtocol1AccessBridge(agent)
            except (AttributeError, TypeError):
                pass
        if not hasattr(agent, "turn_execution") or getattr(agent, "turn_execution", None) is None:
            try:
                setattr(
                    agent,
                    "turn_execution",
                    AgentTurnExecutionState(
                        execution_lanes=AgentExecutionLanes(),
                        parallel_lanes=ParallelLanes(),
                    ),
                )
            except (AttributeError, TypeError):
                pass
        turn_exec = getattr(agent, "turn_execution", None)
        if turn_exec is not None:
            existing_loop = turn_exec.runtime_loop
            if existing_loop is None or not existing_loop.is_running():
                turn_exec.runtime_loop = _ensure_fake_agent_loop()
        if not hasattr(agent, "should_exit"):
            try:
                setattr(agent, "should_exit", threading.Event())
            except (AttributeError, TypeError):
                pass
        if not hasattr(agent, "pending_work") or getattr(agent, "pending_work", None) is None:
            try:
                setattr(agent, "pending_work", AgentPendingWorkState())
            except (AttributeError, TypeError):
                pass
        if not hasattr(agent, "strands_runtime") or getattr(agent, "strands_runtime", None) is None:
            try:
                setattr(agent, "strands_runtime", AgentStrandsRuntimeState())
            except (AttributeError, TypeError):
                pass
        if not hasattr(agent, "stores") or getattr(agent, "stores", None) is None:
            try:
                setattr(agent, "stores", AgentStoreRegistry())
            except (AttributeError, TypeError):
                pass
        if not hasattr(agent, "worker_pool_state") or getattr(agent, "worker_pool_state", None) is None:
            try:
                setattr(agent, "worker_pool_state", AgentWorkerPoolState())
            except (AttributeError, TypeError):
                pass
        if not hasattr(agent, "runtime_housekeeping") or getattr(agent, "runtime_housekeeping", None) is None:
            try:
                setattr(agent, "runtime_housekeeping", AgentRuntimeHousekeepingState())
            except (AttributeError, TypeError):
                pass
        if not hasattr(agent, "logger") or getattr(agent, "logger", None) is None:
            try:
                setattr(agent, "logger", logging.getLogger("test.agent"))
            except (AttributeError, TypeError):
                pass
    return agent


def bind_task(task_id: str | None) -> TaskWork:
    """Make ``task_id`` the task of this context's tool calls until the test ends or binds another."""

    work = TaskWork(task_id=task_id)
    _task_work.set(work)
    return work


def declared_task_id(agent: Any) -> str | None:
    """The task a test agent works on: its ``test_task_id`` (module docstring)."""

    task_id = getattr(agent, "test_task_id", None)
    return str(task_id) if task_id else None


def _agent_uses_access_bridge(agent: Any) -> bool:
    """Only auto-attach the fake access bridge + background loop on lightweight access test doubles."""
    if agent is None:
        return False
    # Never stub protocol1.work_bridge or turn_execution.runtime_loop on a real UniversalAgent instance.
    if type(agent).__name__ == "UniversalAgent":
        return False
    auth_cfg = getattr(agent, "authorization_config", None)
    if isinstance(auth_cfg, dict) and auth_cfg.get("enabled") is False:
        return False
    return any(
        getattr(agent, attr, None) is not None
        for attr in (
            "access_service",
            "access_store",
            "access_requests",
            "_runtime_access",
            "authorization_config",
        )
    )


def set_agent_ref(agent: Any) -> None:
    """``runtime_context.set_agent_ref``, also binding the task the test agent works on (module docstring)."""

    if _agent_uses_access_bridge(agent):
        attach_fake_access_bridge(agent)
    _set_agent_ref(agent)
    if agent is None:
        return
    task_id = declared_task_id(agent)
    if task_id is not None:
        bind_task(task_id)


def use_agent(agent: Any, task_id: str | None) -> TaskWork:
    """Run the following tool calls as ``agent`` working on ``task_id``."""

    if _agent_uses_access_bridge(agent):
        attach_fake_access_bridge(agent)
    _set_agent_ref(agent)
    return bind_task(task_id)


def strands_parts(strands_agent: Any = None) -> Any:
    """Strands parts for a test's Strands agent (custom_agents.strands_parts)."""

    from custom_agents.strands_parts import StrandsParts
    from custom_agents.tool_loading import LoadedTools

    return StrandsParts(agent=strands_agent if strands_agent is not None else object(), loaded=LoadedTools(), sync=None)


def bind_turn(task_id: str | None, strands_agent: Any = None) -> TaskWork:
    """Bind ``task_id`` as a running turn's work, calling ``strands_agent`` (a placeholder by default)."""

    work = bind_task(task_id)
    work.strands = strands_parts(strands_agent)
    return work


class TurnHost(SimpleNamespace):
    """A test agent with the real turn bookkeeping of ``UniversalAgent`` and no model or transport.

    It keeps its running turns in ``turn_execution.running_turns`` (by the asyncio task that
    runs each one), as the agent does.
    """

    def __init__(self, **attributes: Any) -> None:
        attributes.setdefault("logger", logging.getLogger("tests.turn_host"))
        attributes.setdefault("should_exit", asyncio.Event())
        attributes.setdefault("started_at", datetime.now(timezone.utc))
        attributes.setdefault("stores", AgentStoreRegistry())
        attributes.setdefault("pending_work", AgentPendingWorkState())
        attributes.setdefault(
            "turn_execution",
            AgentTurnExecutionState(
                execution_lanes=AgentExecutionLanes(),
                parallel_lanes=ParallelLanes(),
            ),
        )
        attributes.setdefault("strands_runtime", AgentStrandsRuntimeState())
        attributes.setdefault("protocol1", AgentProtocol1Collaborators())
        attributes.setdefault("worker_pool_state", AgentWorkerPoolState())
        attributes.setdefault("runtime_housekeeping", AgentRuntimeHousekeepingState())
        super().__init__(**attributes)

    from custom_agents.strands_agent import UniversalAgent as _Agent

    _history_task_id_for_content = _Agent._history_task_id_for_content
    del _Agent

    def running_turn_works(self) -> list[TaskWork]:
        from custom_agents.turn_registry import running_turn_works

        return running_turn_works(self)

    def running_turn_task_ids(self) -> list[str]:
        from custom_agents.turn_registry import running_turn_task_ids

        return running_turn_task_ids(self)


T = TypeVar("T")


def turn_agent(**attributes: Any) -> TurnHost:
    """A ``TurnHost`` that can also run owned work (``pending_work_runtime.run_as_owned_task``)."""

    return with_turn_bookkeeping(TurnHost(**attributes))


A = TypeVar("A")


def with_turn_bookkeeping(agent: A) -> A:
    """Give a test agent, such as a ``SimpleNamespace``, what ``run_in_turn`` and owned work need.

    Keeps attributes the agent already has.
    """

    defaults = {
        "id": "agent-1",
        "logger": logging.getLogger("tests.turn_agent"),
        "should_exit": asyncio.Event(),
        "started_at": datetime.now(timezone.utc),
        "stores": AgentStoreRegistry(),
        "pending_work": AgentPendingWorkState(),
        "turn_execution": AgentTurnExecutionState(
            execution_lanes=AgentExecutionLanes(),
            parallel_lanes=ParallelLanes(),
        ),
        "strands_runtime": AgentStrandsRuntimeState(),
    }
    for name, value in defaults.items():
        if not hasattr(agent, name):
            setattr(agent, name, value)
    return agent


async def run_turn(agent: Any, task_id: str, body: Callable[[], Awaitable[T]]) -> T:
    """Await ``body`` as a real model turn of ``task_id`` on ``agent``, such as a Strands agent's ``invoke_async``.

    Binds the task's work record, starts the turn in its own asyncio task with
    the real ``turn_registry.start_turn``, awaits ``body`` there, and ends the
    turn with ``end_turn``.
    """

    from custom_agents.turn_registry import end_turn, start_turn

    async def turn() -> T:
        start_turn(agent, task_id)
        try:
            return await body()
        finally:
            end_turn(agent)

    with task_work(task_id):
        return await asyncio.create_task(turn())


async def run_in_turn(agent: Any, task_id: str, tool: Callable[[], T]) -> T:
    """Run ``tool`` as a sync tool call of a real model turn of ``task_id`` on ``agent`` (``run_turn``).

    The tool runs in a worker thread, as Strands runs a sync tool.
    """

    return await run_turn(agent, task_id, lambda: asyncio.to_thread(tool))


def run_tool_in_turn(agent: Any, task_id: str, tool: Callable[[], T]) -> T:
    """``run_in_turn`` for a synchronous test: a fresh event loop runs the turn.

    Each call uses a new loop. An agent's turns all share its one runtime
    loop, so a test of several turns with one model object whose client keeps
    loop-bound connections runs them inside one loop (``run_in_turn``).
    """

    return asyncio.run(run_in_turn(agent, task_id, tool))


def register_turn(host: Any, task_id: str, owner: Any, tool_stop: Any = None) -> TaskWork:
    """Record ``owner`` (an asyncio task) as the running turn of ``task_id`` on a test host."""

    work = TaskWork(task_id=task_id, turn_owner=owner, tool_stop=tool_stop)
    host.turn_execution.running_turns[owner] = work
    return work


@contextmanager
def acting_as(agent: Any) -> Iterator[TaskWork]:
    """Bind the task ``agent`` works on (``declared_task_id``) for the block only."""

    with task_work(declared_task_id(agent)) as work:
        yield work


def install_test_tool_sync(agent: Any, tools: list[Any]) -> Any:
    """Install the tool-list sync of a test agent's main Strands agent and keep its parts on the agent.

    Production builds the parts with the Strands agent
    (``custom_agents.strands_agent_builder.build_strands_parts``); a test without a Strands agent
    keeps them as its main parts, so ``tool_loading.loaded_tools(agent)`` and
    the hooks share them.
    """

    from custom_agents.tool_sync import install_tool_sync

    if not hasattr(agent, "strands_runtime"):
        agent.strands_runtime = AgentStrandsRuntimeState()
    parts = agent.strands_runtime.strands_parts
    if parts is None:
        parts = strands_parts(None)
        parts.agent = None
        agent.strands_runtime.strands_parts = parts
    parts.sync = install_tool_sync(agent, tools, parts)
    return parts.sync


def main_parts(agent: Any) -> Any:
    """A test agent's main Strands parts, made on first use (``install_test_tool_sync``)."""

    if not hasattr(agent, "strands_runtime"):
        agent.strands_runtime = AgentStrandsRuntimeState()
    parts = agent.strands_runtime.strands_parts
    if parts is None:
        parts = strands_parts(None)
        parts.agent = None
        agent.strands_runtime.strands_parts = parts
    return parts
