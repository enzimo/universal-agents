"""Run a Strands invocation under its turn's ToolStop, and wait for its commands.

Why this exists (details in ``custom_tools.tool_stop``): a stopped turn's
asyncio task ends at once, but a command a tool started keeps running in its
worker thread. The code that waits for the turn then archives the task, tells
the requester, frees the execution slot or hands the task to another worker
while that command still writes to the same folders.

``invoke_with_tool_stop`` is the one place a turn calls Strands. It gives the
invocation the turn's ToolStop (as ``cancel_signal`` and in
``invocation_state``). When the invocation ends by cancellation (a person's
stop, a delegated stop, a lease-loss handback, shutdown) or by an error while
tool calls still run, it asks the turn's commands to stop and waits up to
``TOOL_STOP_GRACE_SECONDS`` for those calls to end. On a stop it then ends the
processes the turn's commands left running in their process groups
(``server &``): SIGTERM, then SIGKILL after ``BACKGROUND_TERM_GRACE_SECONDS``.
Only then does it pass the outcome on. So everything that waits for the turn
also waits for its commands, without each stop path waiting on its own. A turn
that ends normally leaves background processes alone, as before.

A reply the provider stopped early is not an answer (``ModelReplyUnfinished``).
For the output limit Strands raises, and ``invoke_with_tool_stop`` reports it.
For a safety filter or a full context window Strands returns the partial text
like a finished answer, so every caller that uses the reply calls
``refuse_unfinished_reply`` first: after it read waiting guidance, which asks
for a new reply anyway. The checkpoint pass does not, because it uses only the
checkpoint its tool saved, never the reply.

The call gets only keywords ``Agent.invoke_async`` declares. Strands treats any
other keyword as its deprecated ``**kwargs``: it warns, and hands tools and
hooks ``{**kwargs, "invocation_state": <the turn's dict>}``, with the turn's
values one level down. So:

- The turn's callback handler is the Strands agent's own handler
  (``Agent.callback_handler``, the one Strands documents) for the length of the
  call; the agent's earlier handler is put back afterwards, also when the call
  fails or is cancelled. Strands reads it when the call starts and calls it at
  the same points as it called a per-call handler, so a handler that raises
  (the checkpoint pass's handlers do on purpose) still fails the call inside
  Strands' own error handling. Reading ``stream_async`` here and calling the
  handler from this module would move such failures outside it.
- Each call gets its own copy of the turn's ``invocation_state``, with the
  turn's ToolStop added. Strands keeps its per-call bookkeeping in the dict it
  is given (``request_state``, ``agent``, the cycle ids and trace), and a turn
  passes the same keywords to each of its calls: provider retries, late
  guidance, the checkpoint pass, a resumed interrupt. Without the copy, one
  call's stop flag, guardrail counters and context-reduction budget would
  carry into the next call, and Strands' bookkeeping into the turn's dict.
"""

from __future__ import annotations

import asyncio
import logging
import signal
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from typing import Any

from strands.types.exceptions import MaxTokensReachedException

from custom_agents._ports import TOOL_STOP_PORT
from custom_agents.runtime_guardrails import CUT_OFF_TOOLS_STATE_KEY, tool_names_in_reply
from ua_kernel.ports.tool_stop import (
    BACKGROUND_KILL_GRACE_SECONDS,
    BACKGROUND_TERM_GRACE_SECONDS,
    TOOL_STOP_GRACE_SECONDS,
    TOOL_STOP_STATE_KEY,
    EndedGroup,
    RunningToolCall,
    ToolStopHandle,
)
from ua_kernel.turn_errors import OUTPUT_LIMIT_STOP_REASON, UNFINISHED_REPLY_MESSAGES, ModelReplyUnfinished

_POLL_SECONDS = 0.05

# Why a turn's commands were stopped: short codes for the ToolStop and its logs.
# A person's or a delegating agent's stop (control_runtime.stop_task_execution).
TASK_STOPPED_REASON = "task_stopped"
# A worker that lost its launch lease hands the task back (lease_loss_wind_down).
HANDBACK_REASON = "lease_loss_handback"
# Such a worker finishes a task whose final answer was already sent (lease_loss_wind_down).
ANSWERED_TASK_FINISHED_REASON = "lease_loss_answered_task_finished"
# Another agent took the work over: its whole saved row, or one task by an
# admission takeover; this agent releases it (custody_loss).
CUSTODY_LOST_REASON = "custody_lost"
# The turn was cancelled without a stop naming a reason, such as at shutdown.
TURN_CANCELLED_REASON = "turn_cancelled"


def _invocation_keywords(invoke_kwargs: Mapping[str, Any], tool_stop: ToolStopHandle) -> dict[str, Any]:
    """The keywords for one Strands call of a turn: its own, the stop, a fresh state.

    ``invoke_kwargs`` is left as it is; the call's ``invocation_state`` is a new
    dict holding the turn's values (minus any stale ``request_state``) and its
    ToolStop (module docstring).
    """

    state = dict(invoke_kwargs.get("invocation_state") or {})
    state.pop("request_state", None)
    state[TOOL_STOP_STATE_KEY] = tool_stop
    return {**invoke_kwargs, "invocation_state": state, "cancel_signal": tool_stop.event}


@contextmanager
def _turn_callback_handler(model: Any, callback_handler: Callable[..., Any]) -> Iterator[None]:
    """Make ``callback_handler`` the Strands agent's own handler for one call.

    A turn owns its Strands agent for the whole call (each turn calls its own,
    custom_agents.strands_parts), and Strands refuses a second concurrent call
    on one agent, so no other call sees the turn's handler.
    """

    previous = getattr(model, "callback_handler", None)
    model.callback_handler = callback_handler
    try:
        yield
    finally:
        model.callback_handler = previous


async def invoke_with_tool_stop(
    model: Any,
    prompt: Any,
    *,
    tool_stop: ToolStopHandle,
    invoke_kwargs: Mapping[str, Any],
    callback_handler: Callable[..., Any],
    logger: logging.Logger,
    on_call_invocation_state: Callable[[dict[str, Any]], None] | None = None,
) -> Any:
    """``model.invoke_async(prompt, **invoke_kwargs)`` under the turn's stop and callback handler.

    ``invoke_kwargs`` holds only keywords ``Agent.invoke_async`` declares. The
    call's commands end before it does. When ``on_call_invocation_state`` is
    provided, it receives the fresh per-call ``invocation_state`` dict before
    Strands runs so callers can inspect that call's ``request_state`` afterwards
    without storing Strands bookkeeping back on the turn's own dict.
    """

    call_kwargs = _invocation_keywords(invoke_kwargs, tool_stop)
    if on_call_invocation_state is not None:
        on_call_invocation_state(call_kwargs["invocation_state"])
    try:
        with _turn_callback_handler(model, callback_handler):
            result = await model.invoke_async(prompt, **call_kwargs)
    except asyncio.CancelledError:
        await stop_tool_calls(tool_stop, logger, reason=TURN_CANCELLED_REASON)
        raise
    except Exception as exc:
        # Strands awaits every tool call before it returns, so a call can still
        # run here only when the invocation broke off; it belongs to nothing now.
        if tool_stop.running():
            await stop_tool_calls(tool_stop, logger, reason=f"invocation_failed:{type(exc).__name__}")
        if isinstance(exc, MaxTokensReachedException):
            request_state = call_kwargs["invocation_state"].get("request_state") or {}
            cut_off_tools = request_state.get(CUT_OFF_TOOLS_STATE_KEY) or ()
            raise _unfinished_reply(OUTPUT_LIMIT_STOP_REASON, tool_stop, logger, cut_off_tools) from exc
        raise
    _report_tool_calls_after_return(tool_stop, logger)
    return result


def refuse_unfinished_reply(result: Any, tool_stop: ToolStopHandle, logger: logging.Logger) -> None:
    """Raise ``ModelReplyUnfinished`` when the provider stopped the reply early."""

    stop_reason = str(getattr(result, "stop_reason", None) or "")
    if stop_reason in UNFINISHED_REPLY_MESSAGES:
        raise _unfinished_reply(stop_reason, tool_stop, logger, tool_names_in_reply(getattr(result, "message", None)))


def _unfinished_reply(
    stop_reason: str, tool_stop: ToolStopHandle, logger: logging.Logger, cut_off_tools: Sequence[str] = ()
) -> ModelReplyUnfinished:
    logger.warning(
        "The provider stopped the model's reply early, so the reply is not used. "
        "event=model_reply_unfinished agent_id=%s task_id=%s stop_reason=%s tool_calls_not_run=%s",
        tool_stop.agent_id,
        tool_stop.task_id,
        stop_reason,
        list(cut_off_tools),
    )
    return ModelReplyUnfinished(stop_reason, cut_off_tools)


async def stop_tool_calls(tool_stop: ToolStopHandle, logger: logging.Logger, *, reason: str) -> None:
    """Finish one bounded cleanup even if its caller is cancelled again.

    A control stop can overlap shutdown or a lease-loss handback. Shielding
    alone would let the caller finish before cleanup; retain and join the
    same cleanup through every cancellation, then propagate cancellation.
    """

    tool_stop.request(reason)
    cleanup = TOOL_STOP_PORT.require().start_cleanup(tool_stop, lambda: _finish_tool_stop(tool_stop, logger))
    cancellation = None
    while not cleanup.done():
        try:
            await asyncio.shield(cleanup)
        except asyncio.CancelledError as exc:
            cancellation = exc
    cleanup.result()
    if cancellation is not None:
        raise cancellation


async def _finish_tool_stop(tool_stop: ToolStopHandle, logger: logging.Logger) -> None:
    """The turn's single cleanup, joined by every stop path."""

    if tool_stop.running():
        await _wait_for_tool_calls(tool_stop, logger)
    await _end_leftover_processes(tool_stop, logger)


async def _wait_for_tool_calls(tool_stop: ToolStopHandle, logger: logging.Logger) -> None:
    still_running = await tool_stop.wait_until_idle(TOOL_STOP_GRACE_SECONDS)
    if still_running:
        # A process the supervisor started is ended within seconds, so what is
        # left is work it cannot end: an HTTP request, OpenShell provisioning,
        # or a process that left its process group. Its next command will not
        # start, because the stop stays set.
        logger.warning(
            "Tool calls were still running when the stopped turn ended. "
            "event=tool_work_outlived_turn agent_id=%s task_id=%s reason=%s grace_seconds=%s tool_calls=%s",
            tool_stop.agent_id,
            tool_stop.task_id,
            tool_stop.reason,
            TOOL_STOP_GRACE_SECONDS,
            _describe(still_running),
        )
        return
    logger.info(
        "Stopped the running tool calls of a stopped turn. "
        "event=tool_work_stopped agent_id=%s task_id=%s reason=%s",
        tool_stop.agent_id,
        tool_stop.task_id,
        tool_stop.reason,
    )


async def _end_leftover_processes(tool_stop: ToolStopHandle, logger: logging.Logger) -> None:
    """End processes the turn's commands left running in their process groups.

    Each pass reads /proc once, in a worker thread, so the agent's event loop
    keeps serving other work however many commands the turn ran.
    """

    tool_stop_port = TOOL_STOP_PORT.require()
    terminated = await asyncio.to_thread(tool_stop_port.signal_process_groups, tool_stop, signal.SIGTERM)
    if not terminated:
        return
    await _wait_for_process_groups(tool_stop, BACKGROUND_TERM_GRACE_SECONDS)
    killed = await asyncio.to_thread(tool_stop_port.signal_process_groups, tool_stop, signal.SIGKILL)
    remaining = await _wait_for_process_groups(tool_stop, BACKGROUND_KILL_GRACE_SECONDS) if killed else ()
    if remaining:
        logger.warning(
            "Processes remained after SIGKILL; they may be blocked in the kernel. "
            "event=tool_process_groups_outlived_kill agent_id=%s task_id=%s reason=%s groups=%s",
            tool_stop.agent_id,
            tool_stop.task_id,
            tool_stop.reason,
            _describe_groups(remaining),
        )
        return
    logger.info(
        "Stopped a turn's leftover process groups. "
        "event=tool_background_processes_ended agent_id=%s task_id=%s reason=%s groups=%s killed_after_grace=%s",
        tool_stop.agent_id,
        tool_stop.task_id,
        tool_stop.reason,
        _describe_groups(terminated),
        _describe_groups(killed) or "-",
    )


async def _wait_for_process_groups(tool_stop: ToolStopHandle, grace_seconds: float) -> tuple[EndedGroup, ...]:
    """Observe group exit without blocking the loop or waiting without a bound."""

    tool_stop_port = TOOL_STOP_PORT.require()
    deadline = time.monotonic() + grace_seconds
    while time.monotonic() < deadline:
        still_live = await asyncio.to_thread(tool_stop_port.live_process_groups, tool_stop)
        if not still_live:
            return ()
        await asyncio.sleep(_POLL_SECONDS)
    return await asyncio.to_thread(tool_stop_port.live_process_groups, tool_stop)


def _describe_groups(groups: tuple[EndedGroup, ...]) -> str:
    return ",".join(
        f"{group.tool_name}:pgid={group.pgid}:pids={'/'.join(str(pid) for pid in group.pids)}" for group in groups
    )


def _report_tool_calls_after_return(tool_stop: ToolStopHandle, logger: logging.Logger) -> None:
    running = tool_stop.running()
    if running:
        logger.warning(
            "Tool calls were still running after the invocation returned. "
            "event=tool_work_after_invocation agent_id=%s task_id=%s tool_calls=%s",
            tool_stop.agent_id,
            tool_stop.task_id,
            _describe(running),
        )


def _describe(calls: tuple[RunningToolCall, ...]) -> str:
    return ",".join(
        f"{call.tool_name}:{call.tool_use_id or '-'}:{call.running_seconds()}s" for call in calls
    )


__all__ = [
    "ANSWERED_TASK_FINISHED_REASON",
    "CUSTODY_LOST_REASON",
    "HANDBACK_REASON",
    "TASK_STOPPED_REASON",
    "TURN_CANCELLED_REASON",
    "invoke_with_tool_stop",
    "stop_tool_calls",
]
