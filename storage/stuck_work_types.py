"""Pure stuck-work and stale-schedule finding value types (DS)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import StrEnum

from custom_messages.contracts.routing_v1 import GatewayContext
from storage.stuck_work_repository import StuckSubjectKind


@dataclass(frozen=True)
class ChatRoute:
    """Where a person's chat messages go: the gateway route and their chat."""

    routing_key: str
    gateway_context: GatewayContext


@dataclass(frozen=True)
class StuckMessage:
    """One notice: a short title and the full text (what is wrong, what to do)."""

    title: str
    text: str


@dataclass(frozen=True)
class Recovery:
    """What people hear when an incident closes, and where."""

    message: StuckMessage
    chat_route: ChatRoute | None
    administrator_message: StuckMessage | None = None


@dataclass(frozen=True)
class StuckFinding:
    """Something stuck right now, as a source sees it."""

    subject_kind: StuckSubjectKind
    subject_id: str
    incident_key: str
    reason: str
    # When it began; a new incident keeps this as its first sight. A condition
    # whose start is not saved anywhere gives the time it was first seen.
    since: datetime
    person_id: str | None
    tell_administrators: bool
    message: StuckMessage
    chat_route: ChatRoute | None
    # What administrators read instead, when ``message`` quotes the person's
    # private work (a task's request text); None sends them ``message``.
    administrator_message: StuckMessage | None = None
    # How long the incident must stay open, from its first sight, before people
    # are told; None uses the source's ``notice_after``. A condition seen anew
    # on each pass uses this so that it must last without a break: a pass that
    # no longer sees it closes the untold incident, and the wait starts over.
    notice_after: timedelta | None = None
    # key=value diagnostics added to the ``event=stuck_work_notified`` warning;
    # never shown to people.
    log_detail: str = ""
    # The source cannot decide this pass whether it is stuck (for example, a
    # record it needs could not be read, or the work is held by a live claim
    # whose outcome is not known yet): an open incident for it stays exactly as
    # it is, neither told nor closed, and no new one opens.
    undetermined: bool = False


class StaleAction(StrEnum):
    TELL_OWNER = "tell_owner"
    TELL_ADMINISTRATORS = "tell_administrators"


@dataclass(frozen=True)
class ScheduleFacts:
    """What the rules look at, taken from one stored schedule."""

    schedule_id: str
    name: str
    owner_id: str | None
    system_managed: bool
    enabled: bool
    next_fire_at: datetime | None
    paused_until: datetime | None
    target_agent_type: str | None
    objective_id: str | None


@dataclass(frozen=True)
class StaleFinding:
    """One stale-schedule finding returned by stale-schedule inspection."""

    schedule: ScheduleFacts
    action: StaleAction
    reason: str

    def line(self) -> str:
        return f"- {self.schedule.name} ({self.schedule.schedule_id}): {self.reason}"


__all__ = [
    "ChatRoute",
    "Recovery",
    "ScheduleFacts",
    "StaleAction",
    "StaleFinding",
    "StuckFinding",
    "StuckMessage",
]
