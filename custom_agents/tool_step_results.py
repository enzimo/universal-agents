"""Shared markers for tool calls skipped inside a single model step.

Kept free of Strands SDK imports so non-SDK modules (such as
``custom_agents.turn_work_notes`` and ``custom_agents.task_manager``) can
distinguish calls that never started from calls that ran and failed.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

# Marker prefix shared by every tool-step skip message.
NOT_RUN_PREFIX = "Not run: "

# Returned for calls skipped because an earlier record change in the same step
# failed or paused.
NOT_RUN_TEXT = (
    f"{NOT_RUN_PREFIX}an earlier change in this step did not go through, so this call was skipped. "
    "Send it again if it still makes sense."
)

# Returned for calls listed after a waiting tool that paused this turn.
NOT_RUN_WAIT_TEXT = (
    f"{NOT_RUN_PREFIX}the turn paused to wait on an earlier tool call in this step, so this call was skipped. "
    "Send it again when the task resumes if it still makes sense."
)

# Returned for waiting/later calls skipped because mid-turn requester guidance
# cancelled an earlier tool call in the same step.
NOT_RUN_GUIDANCE_TEXT = (
    f"{NOT_RUN_PREFIX}new requester guidance cancelled an earlier tool call in this step; "
    "read the guidance before deciding whether to call this tool."
)


def is_not_run_tool_result(tool_result: Mapping[str, Any]) -> bool:
    """Return True when ``tool_result`` was synthesized because the call never ran."""

    content = tool_result.get("content")
    if not isinstance(content, list):
        return False
    for part in content:
        if isinstance(part, Mapping):
            text = part.get("text")
            if isinstance(text, str) and text.startswith(NOT_RUN_PREFIX):
                return True
    return False


__all__ = [
    "NOT_RUN_GUIDANCE_TEXT",
    "NOT_RUN_PREFIX",
    "NOT_RUN_TEXT",
    "NOT_RUN_WAIT_TEXT",
    "is_not_run_tool_result",
]
