"""Run a model step's record changes first; stop later calls when a change fails or a tool pauses.

Why: a model often sends several tool calls in one step, and Strands runs them
side by side (``ConcurrentToolExecutor``). Two cases require ordering:

1. **Record changes** (catalog operations with a ``record_kind``,
   ``custom_messages.enums.ChangeRecordKind``,
   ``ua_definitions/access/tools/functions.yaml``): running other calls next to
   a failed or paused mutation acts on a premise that is no longer true. Record
   changes therefore run first, one at a time, in model order. If one fails or
   pauses, every remaining call in the step is skipped.
2. **Waiting tools** (catalog operations with ``pauses_turn`` that are not
   record changes, such as ``wait``, ``long_wait``, ``request_access``,
   ``set_up_tools``, ``request_access_workflow_approvals``,
   ``propose_access_change``, and ``mcp_connections(action="propose")``): calls
   listed *before* the waiting tool in the step (for example, starting a
   command or reading state before calling ``wait``) run first, then the
   waiting tool runs alone. If it records a durable wait
   (``pending_durable_wait()``), only calls listed *after* it in the step are
   skipped (with ``NOT_RUN_WAIT_TEXT``) and ``DurableWaitStopHook`` ends the
   Strands loop cleanly via ``AfterToolsEvent.end_turn``.

Skipped calls never start, so no ``BeforeToolCallEvent`` or
``AfterToolCallEvent`` hook sees them, and ``custom_agents.turn_work_notes``
records them as ``not_run`` rather than ``error`` so the resumed turn knows
they never executed.

Results are kept in the model's call order, as the default executor keeps them.

This subclasses Strands' ``ConcurrentToolExecutor`` and uses the SDK's private
``ToolExecutor._execute`` and ``ToolExecutor._stream_with_trace``, as Strands'
own executors do. ``tests/test_changes_first_executor.py`` runs real Strands
agents on the locked SDK version and fails if those names or behavior change.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncGenerator, Callable, Mapping
from typing import TYPE_CHECKING, Any

from strands.hooks import AfterToolsEvent, HookRegistry
from strands.tools.executors import ConcurrentToolExecutor
from strands.tools.executors._executor import ToolExecutor
from strands.types._events import ToolInterruptEvent, ToolResultEvent, TypedEvent
from strands.types.tools import ToolResult, ToolUse
from typing_extensions import override

from custom_messages.enums import ChangeRecordKind
from custom_tools.runtime_context import pending_durable_wait

if TYPE_CHECKING:  # pragma: no cover
    from strands import Agent
    from strands.telemetry.metrics import Trace
    from strands.tools.structured_output._structured_output_context import StructuredOutputContext

logger = logging.getLogger(__name__)

NOT_RUN_TEXT = (
    "Not run: an earlier change in this step did not go through, so this call was skipped. "
    "Send it again if it still makes sense."
)
NOT_RUN_WAIT_TEXT = (
    "Not run: the turn paused to wait on an earlier tool call in this step, so this call was skipped. "
    "Send it again when the task resumes if it still makes sense."
)
DURABLE_WAIT_END_TURN_TEXT = "Paused for durable wait."

RecordKindOf = Callable[[str, Mapping[str, Any]], ChangeRecordKind | None]
PausesTurnOf = Callable[[str, Mapping[str, Any]], bool]


class DurableWaitStopHook:
    """Halt the Strands event loop cleanly when a tool requested a durable wait.

    Sets ``AfterToolsEvent.end_turn`` so Strands finishes the cycle without
    another model call or a forced structured-output retry, leaving the Strands
    agent clean for reuse on later turns.
    """

    name = "durable_wait_stop"

    def register_hooks(self, registry: HookRegistry, **_: Any) -> None:
        registry.add_callback(AfterToolsEvent, self.after_tools)

    def after_tools(self, event: AfterToolsEvent) -> None:
        if pending_durable_wait() is not None:
            event.end_turn = DURABLE_WAIT_END_TURN_TEXT


class ChangesFirstToolExecutor(ConcurrentToolExecutor):
    """Run record changes first, then preserve call order around pure waiting tools."""

    def __init__(
        self,
        record_kind_of: RecordKindOf,
        pauses_turn_of: PausesTurnOf | None = None,
    ) -> None:
        super().__init__()
        self._record_kind_of = record_kind_of
        self._pauses_turn_of = pauses_turn_of

    def _is_record_change(self, tool_use: ToolUse) -> bool:
        arguments = tool_use.get("input")
        args: Mapping[str, Any] = arguments if isinstance(arguments, Mapping) else {}
        return self._record_kind_of(tool_use["name"], args) is not None

    def _is_pausing(self, tool_use: ToolUse) -> bool:
        if self._pauses_turn_of is None:
            return False
        arguments = tool_use.get("input")
        args: Mapping[str, Any] = arguments if isinstance(arguments, Mapping) else {}
        return bool(self._pauses_turn_of(tool_use["name"], args))

    def _split_record_changes(self, tool_uses: list[ToolUse]) -> tuple[list[ToolUse], list[ToolUse]]:
        """Record changes (run sequentially first) and non-change calls, each in model order."""

        changes: list[ToolUse] = []
        others: list[ToolUse] = []
        for tool_use in tool_uses:
            (changes if self._is_record_change(tool_use) else others).append(tool_use)
        return changes, others

    @override
    async def _execute(
        self,
        agent: "Agent",
        tool_uses: list[ToolUse],
        tool_results: list[ToolResult],
        cycle_trace: "Trace",
        cycle_span: Any,
        invocation_state: dict[str, Any],
        structured_output_context: "StructuredOutputContext | None" = None,
    ) -> AsyncGenerator[TypedEvent, None]:
        first_result = len(tool_results)
        changes, others = self._split_record_changes(tool_uses)
        trace = (cycle_trace, cycle_span, invocation_state, structured_output_context)
        for index, tool_use in enumerate(changes):
            paused = False
            async for event in ToolExecutor._stream_with_trace(agent, tool_use, tool_results, *trace):
                paused = paused or isinstance(event, ToolInterruptEvent)
                yield event
            waited = pending_durable_wait() is not None
            if waited or paused or not _succeeded(tool_results, tool_use):
                outcome = "waiting" if waited else ("paused" if paused else "failed")
                text = NOT_RUN_WAIT_TEXT if waited else NOT_RUN_TEXT
                for skipped in _skip(agent, tool_use, outcome, changes[index + 1 :] + others, tool_results, text=text):
                    yield skipped
                others = []  # skipped above
                break
        if others:
            async for event in self._execute_non_changes(agent, others, tool_results, trace):
                yield event
        _keep_call_order(tool_results, first_result, tool_uses)

    async def _execute_non_changes(
        self,
        agent: "Agent",
        calls: list[ToolUse],
        tool_results: list[ToolResult],
        trace: tuple[Any, ...],
    ) -> AsyncGenerator[TypedEvent, None]:
        """Run non-change calls preserving model order around each pure waiting tool."""

        remaining = list(calls)
        while remaining:
            pause_index = next((i for i, call in enumerate(remaining) if self._is_pausing(call)), None)
            if pause_index is None:
                async for event in super()._execute(agent, remaining, tool_results, *trace):
                    yield event
                return
            before = remaining[:pause_index]
            waiting_call = remaining[pause_index]
            after = remaining[pause_index + 1 :]
            if before:
                async for event in super()._execute(agent, before, tool_results, *trace):
                    yield event
            paused = False
            async for event in ToolExecutor._stream_with_trace(agent, waiting_call, tool_results, *trace):
                paused = paused or isinstance(event, ToolInterruptEvent)
                yield event
            waited = pending_durable_wait() is not None
            if waited or paused:
                outcome = "waiting" if waited else "paused"
                text = NOT_RUN_WAIT_TEXT if waited else NOT_RUN_TEXT
                for skipped in _skip(agent, waiting_call, outcome, after, tool_results, text=text):
                    yield skipped
                return
            remaining = after


def _skip(
    agent: "Agent",
    failed: ToolUse,
    outcome: str,
    skipped: list[ToolUse],
    tool_results: list[ToolResult],
    *,
    text: str = NOT_RUN_TEXT,
) -> list[ToolResultEvent]:
    """Give each skipped call its "not run" result, and log why the step stopped."""

    events: list[ToolResultEvent] = []
    for tool_use in skipped:
        result: ToolResult = {"toolUseId": tool_use["toolUseId"], "status": "error", "content": [{"text": text}]}
        tool_results.append(result)
        events.append(ToolResultEvent(result))
    if skipped:
        logger.info(
            "A change or wait in a model step stopped further calls; skipped the step's later calls. "
            "event=changes_first_step_stopped agent=%s tool=%s tool_use_id=%s outcome=%s skipped=%s",
            getattr(agent, "name", ""),
            failed["name"],
            failed["toolUseId"],
            outcome,
            ",".join(tool_use["name"] for tool_use in skipped),
        )
    return events


def _succeeded(tool_results: list[ToolResult], tool_use: ToolUse) -> bool:
    tool_use_id = tool_use["toolUseId"]
    for result in tool_results[::-1]:
        if result["toolUseId"] == tool_use_id:
            return result["status"] == "success"
    return False


def _keep_call_order(tool_results: list[ToolResult], first_result: int, tool_uses: list[ToolUse]) -> None:
    """Put this step's results back in the model's call order (results before ``first_result`` stay)."""

    position = {tool_use["toolUseId"]: index for index, tool_use in enumerate(tool_uses)}
    tool_results[first_result:] = sorted(
        tool_results[first_result:], key=lambda result: position.get(result["toolUseId"], len(position))
    )


__all__ = [
    "DURABLE_WAIT_END_TURN_TEXT",
    "NOT_RUN_TEXT",
    "NOT_RUN_WAIT_TEXT",
    "ChangesFirstToolExecutor",
    "DurableWaitStopHook",
    "PausesTurnOf",
    "RecordKindOf",
]
