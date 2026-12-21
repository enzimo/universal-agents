"""``inspect_with_subagent``: bounded disposable-context read-only sub-agent inspection tool.

Runs a short, strictly read-only Strands sub-agent inside the caller's turn so
multi-file, artifact, knowledge, or history exploration happens in a disposable
context window and returns only a compact cited summary.
"""

from __future__ import annotations

import json
from typing import Any, Optional

from strands import tool
from strands.types.tools import ToolContext

from custom_tools.runtime_context import get_agent_ref
from custom_tools.tool_stop import tracked_tool_call
from ua_kernel.provider_contract import ToolProvider


@tool(context=True)
async def inspect_with_subagent(
    question: str,
    tool_context: ToolContext,
    target_hints: Optional[list[str]] = None,
    allowed_tools: Optional[list[str]] = None,
    max_steps: int = 6,
    max_tool_calls: int = 12,
    max_total_tokens: int = 32000,
    timeout_seconds: float = 45.0,
    max_summary_chars: int = 4000,
) -> dict[str, Any]:
    """Run a bounded read-only sub-agent over files, artifacts, knowledge, or history and return a compact cited summary.

    Use this tool when answering a question requires reading many files, large
    offloaded artifacts, knowledge pages, or history slices whose raw text would
    clutter your main conversation context. The sub-agent runs in a disposable
    context with only the read-only tools you already hold, obeys all person,
    team, workspace, and artifact ownership checks, and never modifies files,
    memory, or external state.

    Args:
        question: Focused question for the read-only sub-agent to answer with citations.
        target_hints: Optional starting file paths, artifact manifest paths, or topic hints.
        allowed_tools: Optional subset of read-only tool names to restrict the sub-agent further.
        max_steps: Maximum sub-agent model steps (capped at 10).
        max_tool_calls: Maximum inner read-only tool calls (capped at 20).
        max_total_tokens: Maximum total sub-agent tokens (capped at 64000).
        timeout_seconds: Wall-clock timeout in seconds (capped at 90).
        max_summary_chars: Maximum summary characters returned (capped at 8000).
    """
    from access_catalog.tool_use_unwrap import original_tool_use_for
    from custom_agents.readonly_inspection_subagent import (
        INSPECT_WITH_SUBAGENT_TOOL_NAME,
        ReadonlyInspectionLimits,
        run_readonly_inspection,
    )

    with tracked_tool_call(tool_context, INSPECT_WITH_SUBAGENT_TOOL_NAME) as tool_stop:
        if tool_stop is not None and tool_stop.is_requested():
            return _result("error", {"status": "error", "error": "The inspection did not run because the task was stopped.", "no_tools_executed": True})
        agent = get_agent_ref()
        if agent is None:
            return _result("error", {"status": "error", "error": "No agent is running this tool.", "no_tools_executed": True})
        parent_tool_use = original_tool_use_for(
            getattr(tool_context, "tool_use", None),
            getattr(tool_context, "invocation_state", None),
        )
        parent_tool_use_id = str((parent_tool_use or {}).get("toolUseId") or "")
        run = await run_readonly_inspection(
            agent,
            tool_context.agent,
            tool_context.invocation_state,
            question=question,
            target_hints=list(target_hints or ()),
            allowed_tools=list(allowed_tools) if allowed_tools is not None else None,
            limits=ReadonlyInspectionLimits(
                max_steps=max_steps,
                max_tool_calls=max_tool_calls,
                max_total_tokens=max_total_tokens,
                timeout_seconds=timeout_seconds,
                max_summary_chars=max_summary_chars,
            ),
            caller_tool_stop=tool_stop,
            parent_tool_use_id=parent_tool_use_id,
            parent_tool_use=parent_tool_use,
        )
        payload = run.payload()
        return _result("error" if payload["status"] == "error" else "success", payload)


def _result(status: str, payload: dict[str, Any]) -> dict[str, Any]:
    return {"status": status, "content": [{"text": json.dumps(payload, default=str, sort_keys=True)}]}


READONLY_INSPECTION_TOOLS = (inspect_with_subagent,)
PROVIDER = ToolProvider("readonly_inspection", READONLY_INSPECTION_TOOLS)

__all__ = ["PROVIDER", "READONLY_INSPECTION_TOOLS", "inspect_with_subagent"]
