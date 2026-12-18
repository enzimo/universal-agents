"""Decomposed collaborator classes for ``build_agent_protocol1_work_bridge`` (Phase 3C A2)."""

from __future__ import annotations

from custom_agents.protocol1_work_bridge.context import AgentBridgeHostContext
from custom_agents.protocol1_work_bridge.control import AgentBridgeControlHandler
from custom_agents.protocol1_work_bridge.helpers import (
    derive_escalation_provenance_meta,
    root_already_forwarded_by_decision_ahead,
    run_task_manager_op,
    verified_sender_gateway_info,
)
from custom_agents.protocol1_work_bridge.inbound import AgentBridgeInboundWorkHandler
from custom_agents.protocol1_work_bridge.outbound import AgentBridgeOutboundCoordinator
from custom_agents.protocol1_work_bridge.setup_escalation import AgentBridgeSetupAndEscalationHandler

__all__ = [
    "AgentBridgeControlHandler",
    "AgentBridgeHostContext",
    "AgentBridgeInboundWorkHandler",
    "AgentBridgeOutboundCoordinator",
    "AgentBridgeSetupAndEscalationHandler",
    "derive_escalation_provenance_meta",
    "root_already_forwarded_by_decision_ahead",
    "run_task_manager_op",
    "verified_sender_gateway_info",
]
