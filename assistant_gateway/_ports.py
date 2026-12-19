"""Consumer-layer fail-closed PortSlots owned by ``assistant_gateway`` (DP1)."""

from __future__ import annotations

from ua_kernel.port_slot import PortSlot
from ua_kernel.ports.errors import ProcessKind
from ua_kernel.ports.skills import ExternalSkillsSyncPort

EXTERNAL_SKILLS_SYNC_PORT: PortSlot[ExternalSkillsSyncPort] = PortSlot(
    "assistant_gateway.external_skills_sync",
    required_for=frozenset(
        {
            ProcessKind.ADAPTER_HOST,
            ProcessKind.AGENT,
            ProcessKind.CLI,
            ProcessKind.GATEWAY,
            ProcessKind.LAUNCHER,
            ProcessKind.MCP_SERVER,
            ProcessKind.OPERATOR_SCRIPT,
        }
    ),
)

__all__ = [
    "EXTERNAL_SKILLS_SYNC_PORT",
]
