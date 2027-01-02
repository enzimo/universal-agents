"""Shared mode names for ``agent.repeated_call_guard``.

Why: when an agent calls the same tool with the exact same arguments and keeps
getting the same result, it can burn through its tool-call budget without
making progress. This setting chooses how the runtime reacts:

- ``off``: the guard does nothing.
- ``observe`` (default): count consecutive identical repeats and log them with
  tool name, repeat count, and task id without changing what the model sees, so
  operators can measure loop frequency and spot legitimate polling tools before
  turning on enforcement.
- ``enforce``: warn on the third identical call in a row and refuse the fourth
  and later repeats before the tool or access checks run.

Configuration validates the value (``runtime_settings.agents``) and the agent
runtime reads it without ``runtime_settings`` importing ``custom_agents``.
"""

REPEATED_CALL_GUARD_OFF = "off"
REPEATED_CALL_GUARD_OBSERVE = "observe"
REPEATED_CALL_GUARD_ENFORCE = "enforce"
REPEATED_CALL_GUARD_MODES = (
    REPEATED_CALL_GUARD_OFF,
    REPEATED_CALL_GUARD_OBSERVE,
    REPEATED_CALL_GUARD_ENFORCE,
)
DEFAULT_REPEATED_CALL_GUARD = REPEATED_CALL_GUARD_OBSERVE

__all__ = [
    "DEFAULT_REPEATED_CALL_GUARD",
    "REPEATED_CALL_GUARD_ENFORCE",
    "REPEATED_CALL_GUARD_MODES",
    "REPEATED_CALL_GUARD_OBSERVE",
    "REPEATED_CALL_GUARD_OFF",
]
