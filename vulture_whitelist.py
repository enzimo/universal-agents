"""Intentional public/type-only symbols for the targeted vulture gate."""

from __future__ import annotations

from custom_messages.enums import RuntimeBudgetPolicyMode
from custom_agents.strands_agent import UniversalAgent
from runtime_settings.execution import ExecutionSSHSettings


RuntimeBudgetPolicyMode
UniversalAgent
# Stringified TYPE_CHECKING annotation in runtime_hosting/ssh_network.py:from_settings.
ExecutionSSHSettings
# Keyword parameter name on MilestoneStore.high_revision_pages Protocol stub (knowledge_base/milestones.py).
min_revision = 0
min_revision
