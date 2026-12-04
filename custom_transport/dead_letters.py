"""Stopped-receiver status reporting for durable pull receive loops.

Protocol 1 durable receivers (``custom_transport.protocol1.durable_receiver``)
use ``PullRunner`` (``custom_transport.nats_pull``) and report any receive loop
that exits unexpectedly through ``on_stopped``. Those stopped receivers are
surfaced as Status page problems on both the gateway and agents
(``assistant_gateway.status_page``, ``custom_agents.status_findings``).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Optional

from custom_messages.contracts.status_v1 import StatusFindingV1, StatusSeverity


@dataclass(frozen=True)
class StoppedReceiver:
    """A receive loop that ended without being asked to (reported, not restarted)."""

    subscription: str
    stopped_at: datetime
    error_type: Optional[str]


def stopped_receiver_finding(
    receiver: StoppedReceiver, *, source: str
) -> StatusFindingV1:
    """The Status page problem for a receive loop that stopped (agents and the gateway)."""

    return StatusFindingV1(
        finding_id=f"receiver_stopped:{source}:{receiver.subscription}"[:200],
        severity=StatusSeverity.PROBLEM,
        title=f"{source} stopped receiving messages"[:200],
        summary=(
            f"Its receiver for {receiver.subscription} stopped asking for messages, so work or replies "
            "sent there wait until it starts again."
        )[:2000],
        action="Restart it (or the team). If this comes back, send the logs with event=nats_pull_loop_stopped.",
        source=source[:120],
        since=receiver.stopped_at,
        details=f"error type: {receiver.error_type or 'cancelled'}",
    )
