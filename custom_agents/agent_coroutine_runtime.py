"""Thread-safe helper for running owned coroutines on an agent's event loop."""

from __future__ import annotations

import asyncio
import concurrent.futures
import logging
from typing import Any, NoReturn

from custom_agents.pending_work_runtime import AgentStopping, run_as_owned_task
from ua_kernel.agent_roles import AgentPendingWorkHost

logger = logging.getLogger(__name__)

_SEND_REFUSALS = {
    "event_loop_thread": "the tool ran on the agent's event loop instead of a worker thread",
    "agent_not_running": "the agent is not running",
}
_SHUTTING_DOWN = "the agent is shutting down, so the message was not sent"


def _on_event_loop_thread() -> bool:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


def _refuse_tool_send(agent: AgentPendingWorkHost, coroutine: Any, reason: str) -> NoReturn:
    coroutine.close()
    logger.error(
        "An agent tool could not send: it must run in a worker thread of a running agent. "
        "event=agent_tool_send_refused agent_id=%s reason=%s",
        getattr(agent, "id", None),
        reason,
    )
    raise RuntimeError(f"The message was not sent: {_SEND_REFUSALS[reason]}.")


def run_agent_coroutine(
    agent: AgentPendingWorkHost, coroutine: Any, *, timeout: float = 15.0
) -> Any:
    """Run an agent coroutine from a sync tool's worker thread and wait for it.

    Strands runs sync tools in a worker thread, so a send has finished, or
    failed, before the tool reports it. The send runs on the agent's loop as
    owned work (``pending_work_runtime.run_as_owned_task``): it is refused once
    the agent is stopping, and shutdown cancels and joins it, so a tool whose
    turn was cancelled cannot publish after shutdown started. A send that does
    not finish within ``timeout`` is cancelled, never left running while the
    tool reports a failure. A call from the event loop thread, or with no
    running agent loop, is refused: the send could only run unowned, or on a
    private loop without the agent's connection.
    """
    if _on_event_loop_thread():
        _refuse_tool_send(agent, coroutine, "event_loop_thread")
    runtime_loop = agent.turn_execution.runtime_loop
    if runtime_loop is None or not runtime_loop.is_running():
        _refuse_tool_send(agent, coroutine, "agent_not_running")
    future = asyncio.run_coroutine_threadsafe(
        run_as_owned_task(agent, coroutine, name=f"tool-send:{getattr(agent, 'id', None)}"),
        runtime_loop,
    )
    # The tool shows these errors' text to the model, so each says why plainly
    # (a bare TimeoutError or CancelledError prints as an empty string).
    try:
        return future.result(timeout=timeout)
    except TimeoutError:
        future.cancel()
        logger.warning(
            "An agent tool's send did not finish in time and was cancelled. "
            "event=agent_tool_send_timed_out agent_id=%s timeout_seconds=%s",
            getattr(agent, "id", None),
            timeout,
        )
        raise TimeoutError(f"the send did not finish within {timeout:g} s and was cancelled") from None
    except (AgentStopping, concurrent.futures.CancelledError):
        raise AgentStopping(_SHUTTING_DOWN) from None


__all__ = ["run_agent_coroutine"]
