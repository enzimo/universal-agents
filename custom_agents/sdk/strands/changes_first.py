"""Run a model step's record changes first; skip the rest of the step when one fails.

Why: a model often sends several tool calls in one step, and Strands runs them
side by side (``ConcurrentToolExecutor``). The model chose those calls
assuming each change goes through. When a change to a stored record fails (a
memory fact, a knowledge page, a schedule, an Objective, a heartbeat item,
a file or an exact staged plan), running the step's other calls anyway acts
on a premise that is no longer true: a reply sent, a schedule switched on,
or a file written next to a change that was refused. As a person's separate requests start to
overlap, a refused change becomes an ordinary outcome, so a step has to stop
at it.

Which calls change records comes from the tool catalog: operations with a
``record_kind`` (``custom_messages.enums.ChangeRecordKind``,
``ua_definitions/access/tools/functions.yaml``). This executor:

- runs the step's record changes first, one at a time, in the model's order;
- stops at the first one that does not succeed: an error result (a refusal,
  a failed check, an access denial) or a pause for a decision (a Strands
  interrupt, such as an approval). Every later call of the step, changes and
  other calls alike, then gets a "not run" error result instead of running;
- otherwise runs the other calls side by side, as Strands does by default.

A "not run" result is final for its call. When the step paused, Strands keeps
the results made so far with the pause and, on resume, runs only the calls
that have none: the paused call starts again and the "not run" calls never
run. The model sees why and sends them again if they still make sense.
Skipped calls never start, so no ``BeforeToolCallEvent`` or
``AfterToolCallEvent`` hook sees them.

Results are kept in the model's call order, as the default executor keeps them.

This subclasses Strands' ``ConcurrentToolExecutor`` and uses the SDK's private
``ToolExecutor._execute`` and ``ToolExecutor._stream_with_trace``, as Strands'
own executors do. ``tests/test_changes_first_executor.py`` runs real Strands
agents on the locked SDK version and fails if those names or the resume
behavior change.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncGenerator, Callable, Mapping
from typing import TYPE_CHECKING, Any

from strands.tools.executors import ConcurrentToolExecutor
from strands.tools.executors._executor import ToolExecutor
from strands.types._events import ToolInterruptEvent, ToolResultEvent, TypedEvent
from strands.types.tools import ToolResult, ToolUse
from typing_extensions import override

from access_catalog.tool_use_unwrap import NameResolver, resolve_tool_use
from custom_messages.enums import ChangeRecordKind

if TYPE_CHECKING:  # pragma: no cover
    from strands import Agent
    from strands.telemetry.metrics import Trace
    from strands.tools.structured_output._structured_output_context import StructuredOutputContext

logger = logging.getLogger(__name__)

NOT_RUN_TEXT = (
    "Not run: an earlier change in this step did not go through, so this call was skipped. "
    "Send it again if it still makes sense."
)

RecordKindOf = Callable[[str, Mapping[str, Any]], ChangeRecordKind | None]
PausesTaskOf = Callable[[str, Mapping[str, Any]], bool]
BarrierOf = Callable[[str, Mapping[str, Any]], bool]


class ChangesFirstToolExecutor(ConcurrentToolExecutor):
    """Order each model step around barriers, running changes first, others in parallel, and pausing calls serially (C22, C28).

    When a step contains no barriers (or ``is_barrier_of`` is ``None``), the
    whole step forms one segment: record changes run serially -> other calls
    run in parallel -> task-pausing calls run serially.

    When a step contains one or more barriers (for example ``shell`` or
    ``python_env`` ``create``/``install``/``run``), the step is split into
    ordered segments separated by each barrier so relative call order across
    barriers is never reordered or raced:
    - Each segment runs its own ``changes`` serially, then its ``others`` in
      parallel, then its ``pausing`` calls serially (so a pausing call placed
      before a barrier still pauses before the barrier runs).
    - Each barrier then runs alone.
    - If any change, pausing call, or barrier fails or pauses (or if a parallel
      ``other`` call pauses), every remaining call in the step (later segments,
      barriers, and pausing calls) receives ``NOT_RUN_TEXT`` without starting.
    """

    def __init__(
        self,
        record_kind_of: RecordKindOf,
        *,
        resolve_name: NameResolver | None = None,
        pauses_task_of: PausesTaskOf | None = None,
        is_barrier_of: BarrierOf | None = None,
    ) -> None:
        super().__init__()
        self._record_kind_of = record_kind_of
        self._resolve_name = resolve_name
        self._pauses_task_of = pauses_task_of
        self._is_barrier_of = is_barrier_of

    def _is_barrier(self, tool_use: ToolUse) -> bool:
        if self._is_barrier_of is None:
            return False
        resolved = resolve_tool_use(tool_use, resolve_name=self._resolve_name)
        return bool(resolved.name and self._is_barrier_of(resolved.name, resolved.inputs or {}))

    def _split_segments(self, tool_uses: list[ToolUse]) -> list[tuple[list[ToolUse], ToolUse | None]]:
        """Split ``tool_uses`` into ordered ``(segment, trailing_barrier)`` stages."""

        if self._is_barrier_of is None:
            return [(list(tool_uses), None)]
        stages: list[tuple[list[ToolUse], ToolUse | None]] = []
        current: list[ToolUse] = []
        for tool_use in tool_uses:
            if self._is_barrier(tool_use):
                stages.append((current, tool_use))
                current = []
            else:
                current.append(tool_use)
        if current or not stages:
            stages.append((current, None))
        return stages

    def _split_groups(self, tool_uses: list[ToolUse]) -> tuple[list[ToolUse], list[ToolUse], list[ToolUse]]:
        """Partition a step into ``(record_changes, other_calls, pausing_calls)`` (C28)."""

        changes: list[ToolUse] = []
        others: list[ToolUse] = []
        pausing: list[ToolUse] = []
        for tool_use in tool_uses:
            resolved = resolve_tool_use(tool_use, resolve_name=self._resolve_name)
            # A valid name decides, even when call_tool's inputs are unusable: such a record change is refused
            # (CallToolHook cancels it) and must stop the step like a direct call with unreadable arguments.
            kind = self._record_kind_of(resolved.name, resolved.inputs or {}) if resolved.name else None
            if kind is not None:
                changes.append(tool_use)
            elif (
                self._pauses_task_of is not None
                and resolved.name
                and self._pauses_task_of(resolved.name, resolved.inputs or {})
            ):
                pausing.append(tool_use)
            else:
                others.append(tool_use)
        return changes, others, pausing

    def _split(self, tool_uses: list[ToolUse]) -> tuple[list[ToolUse], list[ToolUse]]:
        """Record changes and non-change calls (kept for callers expecting the two-way split)."""

        changes, others, pausing = self._split_groups(tool_uses)
        return changes, others + pausing

    async def _run_serial_group(
        self,
        agent: "Agent",
        calls: list[ToolUse],
        after_group: list[ToolUse],
        tool_results: list[ToolResult],
        trace: tuple[Any, ...],
        stopped_flag: list[bool],
    ) -> AsyncGenerator[TypedEvent, None]:
        """Run ``calls`` one at a time; on failure or pause, skip remaining calls and ``after_group``."""

        for index, tool_use in enumerate(calls):
            paused = False
            async for event in ToolExecutor._stream_with_trace(agent, tool_use, tool_results, *trace):
                paused = paused or isinstance(event, ToolInterruptEvent)
                yield event
            if paused or not _succeeded(tool_results, tool_use):
                for skipped in _skip(
                    agent,
                    tool_use,
                    paused,
                    calls[index + 1 :] + after_group,
                    tool_results,
                    resolve_name=self._resolve_name,
                ):
                    yield skipped
                stopped_flag[0] = True
                return

    async def _run_parallel_others(
        self,
        agent: "Agent",
        others: list[ToolUse],
        after_others: list[ToolUse],
        tool_results: list[ToolResult],
        trace: tuple[Any, ...],
        stopped_flag: list[bool],
    ) -> AsyncGenerator[TypedEvent, None]:
        """Run non-change, non-pausing calls in parallel; skip ``after_others`` if any pauses."""

        if not others:
            return
        others_paused = False
        async for event in super()._execute(agent, others, tool_results, *trace):
            others_paused = others_paused or isinstance(event, ToolInterruptEvent)
            yield event
        if not others_paused or not after_others:
            return
        for skipped in _skip(
            agent,
            others[-1],
            True,
            after_others,
            tool_results,
            resolve_name=self._resolve_name,
        ):
            yield skipped
        stopped_flag[0] = True

    async def _execute_stage(
        self,
        agent: "Agent",
        segment: list[ToolUse],
        barrier: ToolUse | None,
        after_barrier: list[ToolUse],
        tool_results: list[ToolResult],
        trace: tuple[Any, ...],
        stopped_flag: list[bool],
    ) -> AsyncGenerator[TypedEvent, None]:
        """Execute one segment (changes -> parallel others -> pausing) and its trailing barrier."""

        after_segment = ([barrier] if barrier is not None else []) + after_barrier
        changes, others, pausing = self._split_groups(segment)
        phases = (
            self._run_serial_group(agent, changes, others + pausing + after_segment, tool_results, trace, stopped_flag),
            self._run_parallel_others(agent, others, pausing + after_segment, tool_results, trace, stopped_flag),
            self._run_serial_group(agent, pausing, after_segment, tool_results, trace, stopped_flag),
        )
        for phase in phases:
            async for event in phase:
                yield event
            if stopped_flag[0]:
                return
        if barrier is None:
            return
        async for event in self._run_serial_group(
            agent, [barrier], after_barrier, tool_results, trace, stopped_flag
        ):
            yield event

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
        trace = (cycle_trace, cycle_span, invocation_state, structured_output_context)
        stages = self._split_segments(tool_uses)
        stopped = [False]

        for stage_index, (segment, barrier) in enumerate(stages):
            after_barrier = _flatten_stages(stages[stage_index + 1 :])
            async for event in self._execute_stage(
                agent, segment, barrier, after_barrier, tool_results, trace, stopped
            ):
                yield event
            if stopped[0]:
                break

        _keep_call_order(tool_results, first_result, tool_uses)


def _flatten_stages(stages: list[tuple[list[ToolUse], ToolUse | None]]) -> list[ToolUse]:
    flattened: list[ToolUse] = []
    for segment, barrier in stages:
        flattened.extend(segment)
        if barrier is not None:
            flattened.append(barrier)
    return flattened


def _display_name(tool_use: ToolUse, *, resolve_name: NameResolver | None = None) -> str:
    resolved = resolve_tool_use(tool_use, resolve_name=resolve_name)
    return resolved.name or str(tool_use.get("name") or "")


def _skip(
    agent: "Agent",
    failed: ToolUse,
    paused: bool,
    skipped: list[ToolUse],
    tool_results: list[ToolResult],
    *,
    resolve_name: NameResolver | None = None,
) -> list[ToolResultEvent]:
    """Give each skipped call its "not run" result, and log why the step stopped."""

    events: list[ToolResultEvent] = []
    for tool_use in skipped:
        result: ToolResult = {"toolUseId": tool_use["toolUseId"], "status": "error", "content": [{"text": NOT_RUN_TEXT}]}
        tool_results.append(result)
        events.append(ToolResultEvent(result))
    if skipped:
        logger.info(
            "A change in a model step did not go through; skipped the step's later calls. "
            "event=changes_first_step_stopped agent=%s tool=%s tool_use_id=%s outcome=%s skipped=%s",
            getattr(agent, "name", ""),
            _display_name(failed, resolve_name=resolve_name),
            failed["toolUseId"],
            "paused" if paused else "failed",
            ",".join(_display_name(tool_use, resolve_name=resolve_name) for tool_use in skipped),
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


__all__ = ["NOT_RUN_TEXT", "BarrierOf", "ChangesFirstToolExecutor", "PausesTaskOf", "RecordKindOf"]
