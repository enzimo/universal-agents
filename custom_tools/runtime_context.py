"""Process-local execution context shared by trusted tool providers.

The context identifies the agent executing the current Strands tool call and
the task that call works for. It is deliberately process-local and carries no
authorization authority: providers still call their domain service and final
policy-enforcement point. A future remote runtime installs its own local
context and ACP-backed service adapters.

Why the task comes from a context variable (``TaskWork``): an agent can run
several model turns at once (threads set to Run concurrently,
``custom_agents.execution_lanes``). Each runner of a turn binds the task's work
record for the whole handling of that task, the model turn and the saving of
its result (``task_work``). Strands runs hooks in the turn's asyncio task and
starts tool calls with a copy of its context (``asyncio.create_task``,
``asyncio.to_thread``), so every hook, tool call and thread a call starts reads
its own task. An agent-wide "current task" would give a turn the task, person,
grants and model keys of whichever turn started last.
"""

from __future__ import annotations

import asyncio
import logging
import secrets
import threading
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from custom_messages.contracts.task_v1 import ACCESS_REQUEST_INTERRUPT_KIND
from runtime_hosting.turn_context import turn_scoped

# Durable wait kind identifiers shared across tool providers and agent runtime.
TOOL_SETUP_RUN_KIND = "tool_setup_run"
TIMED_WAIT_KIND = "timed_wait"

if TYPE_CHECKING:
    from custom_agents.strands_agent import UniversalAgent
    from custom_agents.strands_parts import StrandsParts
    from custom_messages.contracts.routing_v1 import MessageMeta
    from custom_tools.tool_stop import ToolStop


_agent_ctx: ContextVar[UniversalAgent | None] = ContextVar("agent_ctx", default=None)


class DurableWaitRefused(RuntimeError):
    """Raised when a tool asks to pause a turn that cannot pause or already has a pending wait."""


@dataclass(frozen=True)
class DurableWaitRequest:
    """A tool's request to pause this turn durably without an in-process Strands interrupt."""

    kind: str
    wait_id: str
    reason: dict[str, Any]
    tool_name: str = ""
    tool_use_id: str = ""


@dataclass(frozen=True)
class DurableWaitPaused:
    """Turn result returned when ``durable_wait_runtime.pause_for_durable_wait`` persisted a wait."""

    task_id: str
    kind: str
    wait_id: str


@dataclass
class TaskWork:
    """One task's handling by this agent: its model turn and the saving of its result.

    The runner creates it (``task_work``); the model turn fills in the rest
    when it starts (``custom_agents.turn_registry.start_turn``), and the
    runner reads them back afterwards, such as the turn's Strands messages.

    - ``turn_owner``: the asyncio task running the model call; a stop cancels it.
    - ``tool_stop``: the turn's stop for its tool commands (``custom_tools.tool_stop``).
    - ``strands``: the Strands agent the turn calls, with its own tool state
      (``custom_agents.strands_parts.StrandsParts``).
    - ``person_model``: the person's own model while the turn uses it
      (``custom_agents.person_model_runtime``).
    - ``context_assembly``: the turn's latest prompt assembly, for
      ``get_context_status``.
    - ``can_pause``: whether this turn is a ``Task`` request turn that can
      enter ``ProgressState.WAITING`` on a durable wait (False for ``TaskQuery``
      turns).
    - ``existing_wait_kind``: the kind of durable wait record the task already
      holds at turn start (``"timed_wait"``, ``"access_request"``,
      ``"tool_setup_run"``), or ``None``. Used to refuse incompatible second
      waits before a tool creates external requests, runs, or workflows.
    - ``pending_wait``: the single durable wait requested by a tool in this
      turn, committed by ``durable_wait_runtime.pause_for_durable_wait``.
    - ``handling_finished``: the runner left its scope. Inherited timer
      callbacks may keep the record, but its SDK agent can have been reused
      by another task, so its transcript is no longer safe to archive.
    """

    task_id: str | None
    turn_owner: asyncio.Task[Any] | None = None
    tool_stop: ToolStop | None = None
    strands: StrandsParts | None = None
    person_model: Any = None
    context_assembly: Any = None
    can_pause: bool = True
    existing_wait_kind: str | None = None
    pending_wait: DurableWaitRequest | None = None
    guidance_cancelled_tool_step: bool = False
    handling_finished: bool = False
    scope_token: str = field(default_factory=lambda: secrets.token_hex(16), repr=False)
    _wait_reserved: bool = field(default=False, repr=False)
    _wait_lock: threading.Lock = field(default_factory=threading.Lock, repr=False)


def mark_guidance_cancelled_tool_call() -> None:
    """Record that mid-turn guidance cancelled a tool call in the current model step."""

    work = _task_work.get()
    if work is not None:
        work.guidance_cancelled_tool_step = True


def clear_guidance_cancelled_tool_call() -> None:
    """Clear the per-step guidance-cancellation mark at the start of a new tool step."""

    work = _task_work.get()
    if work is not None:
        work.guidance_cancelled_tool_step = False


def guidance_cancelled_tool_call() -> bool:
    """Whether mid-turn guidance cancelled an earlier tool call in the current model step."""

    work = _task_work.get()
    return bool(work is not None and work.guidance_cancelled_tool_step)


@dataclass(frozen=True)
class ToolCallScope:
    """One active tool invocation's per-call one-time folder grant scope.

    Keyed solely by an opaque random ``call_token`` minted when the call
    starts, never by a model-supplied ``toolUseId``. ``work_token`` ties the
    scope to the ``TaskWork`` handling that started it (``None`` when started
    outside ``task_work``), so another ``task_work`` handling the same
    ``task_id`` concurrently cannot wipe an in-flight call's memory.
    """

    call_token: str
    task_id: str | None
    work_token: str | None


_task_work: ContextVar[TaskWork | None] = turn_scoped(ContextVar("task_work", default=None), None)
# Active tool invocation scope for the current tool call, plus in-memory
# one-time grant ids spent by that single call (keyed solely by call_token and
# dropped on call exit, next begin, owning task_work exit, or task end).
_active_tool_call: ContextVar[ToolCallScope | None] = turn_scoped(
    ContextVar("active_tool_call", default=None), None
)
_MAX_TOOL_CALL_GRANTS = 4096
_tool_call_state_lock = threading.Lock()
_active_tool_calls: dict[str, ToolCallScope] = {}
_tool_call_grants: dict[str, dict[tuple[Any, ...], set[str]]] = {}
_logger = logging.getLogger(__name__)


def active_tool_call() -> ToolCallScope | None:
    """Return the active ``ToolCallScope`` for the running tool call, or None."""

    return _active_tool_call.get()


def tool_call_grants(
    call_token: str, identity_key: tuple[Any, ...]
) -> frozenset[str]:
    """Return one-time grant ids already spent by ``call_token`` for ``identity_key``."""

    with _tool_call_state_lock:
        grants = _tool_call_grants.get(call_token, {}).get(identity_key)
        return frozenset(grants) if grants else frozenset()


def remember_tool_call_grants(
    call_token: str,
    identity_key: tuple[Any, ...],
    grant_ids: Iterable[str],
) -> None:
    """Record one-time grant ids spent by ``call_token`` for ``identity_key`` until the call ends."""

    ids = tuple(grant_id for grant_id in grant_ids if grant_id)
    if not ids:
        return
    with _tool_call_state_lock:
        if call_token not in _active_tool_calls:
            return
        if len(_tool_call_grants) >= _MAX_TOOL_CALL_GRANTS and call_token not in _tool_call_grants:
            oldest = next(iter(_tool_call_grants))
            _tool_call_grants.pop(oldest, None)
        _tool_call_grants.setdefault(call_token, {}).setdefault(identity_key, set()).update(ids)


def drop_active_tool_call() -> None:
    """Drop any active tool-call scope bound in this context."""

    current = _active_tool_call.get()
    if current is None:
        return
    with _tool_call_state_lock:
        _tool_call_grants.pop(current.call_token, None)
        _active_tool_calls.pop(current.call_token, None)
    _active_tool_call.set(None)


def begin_tool_call(task_id: str | None, tool_call_id: str | None = None) -> ToolCallScope:
    """Activate fresh tool-call-scoped memory with a newly minted per-call token.

    Scopes do not nest (fail-closed): any previous scope bound in this context
    is dropped unconditionally before the new scope begins, regardless of
    ``tool_call_id`` (repeated or empty ids can never inherit a prior call's
    spent grants). ``tool_call_id`` is accepted only for diagnostic context and
    is never used as a lookup key.
    """

    del tool_call_id  # Never key per-call memory on model-supplied ids.
    drop_active_tool_call()
    work = _task_work.get()
    scope = ToolCallScope(
        call_token=secrets.token_hex(16),
        task_id=task_id,
        work_token=work.scope_token if work is not None else None,
    )
    with _tool_call_state_lock:
        while len(_active_tool_calls) >= _MAX_TOOL_CALL_GRANTS:
            oldest = next(iter(_active_tool_calls))
            _active_tool_calls.pop(oldest, None)
            _tool_call_grants.pop(oldest, None)
        _active_tool_calls[scope.call_token] = scope
    _active_tool_call.set(scope)
    return scope


def end_tool_call(scope: ToolCallScope | None = None) -> None:
    """Drop tool-call-scoped memory when a tool call ends (success or error).

    When ``scope`` is omitted, drops whatever scope is active in this context.
    When ``scope`` is given, drops that specific scope and clears the context
    variable only if it still points to ``scope``. Never restores an earlier
    scope (non-nested, fail-closed).
    """

    target = scope if scope is not None else _active_tool_call.get()
    if target is None:
        return
    with _tool_call_state_lock:
        _tool_call_grants.pop(target.call_token, None)
        _active_tool_calls.pop(target.call_token, None)
    if _active_tool_call.get() == target:
        _active_tool_call.set(None)


@contextmanager
def tool_call_scope(task_id: str | None, tool_call_id: str | None = None) -> Iterator[ToolCallScope]:
    """Bind fresh tool-call-scoped memory for one tool call and drop it on exit.

    Scopes are explicitly non-nested (fail-closed): entering a second scope in
    the same context drops the outer scope immediately and leaves no active
    scope on exit, so spent one-time grants can never survive across calls or
    leave a detached scope handle behind.
    """

    scope = begin_tool_call(task_id, tool_call_id)
    try:
        yield scope
    finally:
        end_tool_call(scope)


def _forget_work_tool_calls(work_token: str) -> None:
    """Drop every tool-call scope started under the exiting ``TaskWork`` handling."""

    with _tool_call_state_lock:
        stale_tokens = [
            token for token, scope in _active_tool_calls.items() if scope.work_token == work_token
        ]
        for token in stale_tokens:
            _active_tool_calls.pop(token, None)
            _tool_call_grants.pop(token, None)
    active = _active_tool_call.get()
    if active is not None and active.work_token == work_token:
        _active_tool_call.set(None)


def forget_task_tool_calls(task_id: str | None) -> None:
    """Drop every tool-call-scoped memory entry belonging to ``task_id`` (task termination/release)."""

    if not task_id:
        return
    with _tool_call_state_lock:
        stale_tokens = [
            token for token, scope in _active_tool_calls.items() if scope.task_id == task_id
        ]
        for token in stale_tokens:
            _active_tool_calls.pop(token, None)
            _tool_call_grants.pop(token, None)
    active = _active_tool_call.get()
    if active is not None and active.task_id == task_id:
        _active_tool_call.set(None)


def clear_all_tool_call_grants() -> None:
    """Drop every tool-call-scoped grant entry (tests / store reset)."""

    with _tool_call_state_lock:
        _tool_call_grants.clear()
        _active_tool_calls.clear()
    _active_tool_call.set(None)


def set_agent_ref(agent: UniversalAgent | None) -> None:
    """Set or clear the agent for the current asynchronous or thread context."""
    _agent_ctx.set(agent)


def get_agent_ref() -> UniversalAgent | None:
    """Return the agent executing the current tool invocation, if configured."""
    return _agent_ctx.get()


@contextmanager
def task_work(
    task_id: str | None,
    *,
    can_pause: bool = True,
    existing_wait_kind: str | None = None,
) -> Iterator[TaskWork]:
    """Make ``task_id`` this context's task until the block ends; yields its work record.

    Asynchronous tasks and threads started inside the block, such as a model
    turn's child task and its tool calls, keep the same record.
    """

    work = TaskWork(
        task_id=task_id,
        can_pause=can_pause,
        existing_wait_kind=existing_wait_kind,
    )
    token = _task_work.set(work)
    try:
        yield work
    finally:
        work.handling_finished = True
        _forget_work_tool_calls(work.scope_token)
        _task_work.reset(token)


def current_task_work() -> TaskWork | None:
    """The work record bound in this context, or None outside a task's handling."""

    return _task_work.get()


def bound_task_id() -> str | None:
    """The task this context works for, or None outside a task's handling."""

    work = _task_work.get()
    return work.task_id if work is not None else None


def pending_durable_wait() -> DurableWaitRequest | None:
    """The durable wait requested in the active turn, or None."""

    work = _task_work.get()
    return work.pending_wait if work is not None else None


DEFAULT_CANNOT_PAUSE_REASON = (
    "This turn answers a question and cannot wait for a person. "
    "Continue without this access, or say what is missing in your answer."
)

# Incompatible (existing_wait_kind, new_wait_kind) pairs refused before a tool
# creates external Inbox requests, runs, or workflows.
_INCOMPATIBLE_WAIT_REASONS: dict[tuple[str, str], str] = {
    (
        TOOL_SETUP_RUN_KIND,
        ACCESS_REQUEST_INTERRUPT_KIND,
    ): (
        "This task is already waiting for tool setup to finish. End this turn; "
        "the task continues when setup ends, and you can ask then."
    ),
    (
        TOOL_SETUP_RUN_KIND,
        TOOL_SETUP_RUN_KIND,
    ): (
        "This task is already waiting for tool setup to finish. End this turn; "
        "the task continues when setup ends, and you can start another setup then."
    ),
    (
        ACCESS_REQUEST_INTERRUPT_KIND,
        TOOL_SETUP_RUN_KIND,
    ): (
        "This task is already waiting for an access decision. End this turn; "
        "the task continues when that decision arrives, and you can set up tools then."
    ),
}


def _check_can_start_durable_wait_locked(
    work: TaskWork,
    kind: str,
    *,
    cannot_pause_reason: str | None = None,
) -> None:
    if not work.can_pause:
        raise DurableWaitRefused(cannot_pause_reason or DEFAULT_CANNOT_PAUSE_REASON)
    if work.existing_wait_kind:
        conflict = _INCOMPATIBLE_WAIT_REASONS.get((work.existing_wait_kind, kind))
        if conflict is not None:
            raise DurableWaitRefused(conflict)


def check_can_start_durable_wait(
    kind: str,
    *,
    cannot_pause_reason: str | None = None,
) -> None:
    """Raise ``DurableWaitRefused`` if the active turn cannot start a wait of ``kind``.

    Called by tools such as ``set_up_tools`` right after read-only planning so
    an unpausable turn or an incompatible existing wait refuses before creating
    any run, workflow, or Inbox request.
    """

    work = _task_work.get()
    if work is None or not work.task_id:
        raise DurableWaitRefused("This operation can only pause an active task turn.")
    with work._wait_lock:
        if work.pending_wait is not None:
            raise DurableWaitRefused("Another wait is already pending in this turn.")
        _check_can_start_durable_wait_locked(work, kind, cannot_pause_reason=cannot_pause_reason)


@contextmanager
def durable_wait_reservation() -> Iterator[TaskWork]:
    """Reserve the turn's single durable-wait slot before creating any external wait record.

    Prevents a second waiting call (for example, an unmarked concurrent call)
    from creating an orphaned Inbox request or setup run when another wait is
    already in progress. Does not refuse turns that cannot pause upfront: a
    tool that succeeds without waiting (such as already-held access, an
    automatic hand-down, or held-access ``apply_change``) completes normally in
    a question turn; only calling ``request_durable_wait`` refuses when
    ``can_pause`` is False. Releases the reservation automatically if the tool
    finishes without requesting a wait.
    """

    work = _task_work.get()
    if work is None or not work.task_id:
        raise DurableWaitRefused("This operation can only run inside an active task turn.")
    with work._wait_lock:
        if work.pending_wait is not None or work._wait_reserved:
            raise DurableWaitRefused("Another wait is already pending in this turn.")
        work._wait_reserved = True
    try:
        yield work
    finally:
        with work._wait_lock:
            work._wait_reserved = False


def request_durable_wait(
    *,
    kind: str,
    wait_id: str,
    reason: dict[str, Any],
    tool_name: str = "",
    tool_use_id: str = "",
    cannot_pause_reason: str | None = None,
) -> DurableWaitRequest:
    """Record a durable wait on the active turn's ``TaskWork`` (first wait wins)."""

    work = _task_work.get()
    if work is None or not work.task_id:
        raise DurableWaitRefused("This operation can only pause an active task turn.")
    wait = DurableWaitRequest(
        kind=kind,
        wait_id=wait_id,
        reason=dict(reason),
        tool_name=tool_name,
        tool_use_id=tool_use_id,
    )
    with work._wait_lock:
        _check_can_start_durable_wait_locked(work, kind, cannot_pause_reason=cannot_pause_reason)
        if work.pending_wait is not None:
            raise DurableWaitRefused("Another wait is already pending in this turn.")
        work.pending_wait = wait
    return wait


def active_task_context(
    agent: UniversalAgent,
) -> tuple[str | None, MessageMeta | None]:
    """Resolve the bound task id and its structured request metadata (module docstring).

    Outside a task's handling there is no active task: such work is the
    agent's own (system work), never another turn's.
    """
    task_id = bound_task_id()
    if not task_id:
        return None, None
    task_manager: Any = getattr(agent, "task_manager", None)
    task_info = (
        task_manager.get_task_info(task_id)
        if task_manager is not None and hasattr(task_manager, "get_task_info")
        else None
    )
    return str(task_id), getattr(task_info, "meta", None)


def active_signed_task_context(agent: UniversalAgent) -> dict[str, Any] | None:
    """The active task's signed context, as JSON for another process.

    Enforcement points outside this process (the broker) trust who a task works
    for only from this signed value (``access_control.identity``).
    """

    _task_id, meta = active_task_context(agent)
    signed = getattr(getattr(meta, "gateway_context", None), "task_context", None)
    return signed.model_dump(mode="json") if signed is not None else None


def active_schedule_run(agent: UniversalAgent) -> dict[str, Any] | None:
    """The active task's schedule run identity (a schedule permit and the run's fields), as JSON.

    Set instead of a signed task context on a scheduled run started by an
    agent without the scheduler key; enforcement points check it with
    ``access_control.task_identity.resolve_task_identity``.
    """

    _task_id, meta = active_task_context(agent)
    run = getattr(getattr(meta, "gateway_context", None), "schedule_run", None)
    return run.model_dump(mode="json") if run is not None else None


def active_task_identity(agent: UniversalAgent) -> dict[str, Any]:
    """What proves whom the active task works for, for a broker request: ``task_context`` or ``schedule_run``."""

    identity = {"task_context": active_signed_task_context(agent), "schedule_run": active_schedule_run(agent)}
    return {key: value for key, value in identity.items() if value is not None}
