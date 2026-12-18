"""Shared process-run execution constants used across runtime hosting and agent code access."""

from __future__ import annotations

# Passed by the supervisor to every agent process it starts.
PROCESS_RUN_ID_ENV = "UA_PROCESS_RUN_ID"
EXECUTION_TOOL_ID = "fn:execution_control"

__all__ = [
    "EXECUTION_TOOL_ID",
    "PROCESS_RUN_ID_ENV",
]
