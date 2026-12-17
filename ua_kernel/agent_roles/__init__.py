"""Narrow role Protocols for UniversalAgent, TaskManager, and AgentProcessHost.

Every Protocol in this package obeys three invariants enforced by
``tests/test_runtime_architecture_boundaries.py``:
- at most 10 total members (including inherited Protocol members);
- zero leading-underscore private attribute or method names;
- zero imports from any higher project package (``ua_kernel`` kernel rule).
"""

from ua_kernel.agent_roles.agent import (
    AgentContext,
    AgentIdentity,
    AgentPendingWorkHost,
    AgentSettingsView,
    AgentStores,
    AgentStoresHost,
    DeferredInboxView,
    PendingWorkState,
    Protocol1Collaborators,
    ScheduleSettingsView,
    StrandsRuntimeParts,
    TurnExecutionState,
)
from ua_kernel.agent_roles.host import HostRuntime
from ua_kernel.agent_roles.task_manager import (
    TaskCommands,
    TaskLifecycleCallbackHost,
    TaskLifecycleCallbacks,
    TaskLookup,
    TaskPlanLinks,
    TaskQueueStats,
    TaskStatePredicates,
)

__all__ = [
    "AgentContext",
    "AgentIdentity",
    "AgentPendingWorkHost",
    "AgentSettingsView",
    "AgentStores",
    "AgentStoresHost",
    "DeferredInboxView",
    "HostRuntime",
    "PendingWorkState",
    "Protocol1Collaborators",
    "ScheduleSettingsView",
    "StrandsRuntimeParts",
    "TaskCommands",
    "TaskLifecycleCallbackHost",
    "TaskLifecycleCallbacks",
    "TaskLookup",
    "TaskPlanLinks",
    "TaskQueueStats",
    "TaskStatePredicates",
    "TurnExecutionState",
]
