"""Cohesive collaborator classes backing ``build_agent_protocol1_work_bridge`` (DP3, Phase 3C A2).

Acyclic construction order (C04):
1. ``context.AgentBridgeHostContext`` (owns bridge slot, repositories, locks, replay ledger, read-only blob store)
2. ``outbound.AgentBridgeOutboundCoordinator`` (depends on ``context``; owns outbox slot and outbound senders)
3. ``setup_escalation.AgentBridgeSetupAndEscalationHandler`` (added in CP2b)
4. ``inbound.AgentBridgeInboundWorkHandler`` (added in CP2b)
5. ``control.AgentBridgeControlHandler`` (added in CP2c)

No module in this subpackage imports ``custom_agents.protocol1_work`` (zero module SCCs).
"""

from custom_agents.protocol1_work_bridge.context import AgentBridgeHostContext
from custom_agents.protocol1_work_bridge.outbound import AgentBridgeOutboundCoordinator

__all__ = [
    "AgentBridgeHostContext",
    "AgentBridgeOutboundCoordinator",
]
