"""Pure agent-request error and status value types (DK, CP6d)."""

from __future__ import annotations

from dataclasses import dataclass


class AgentUnreachable(Exception):
    """This process cannot reach other agents now: it has no host, has not joined, or the agent has no session.

    ``clears`` says whether the reason passes by itself (``AskBlocked``).
    """

    def __init__(self, reason: str, *, clears: bool = True) -> None:
        super().__init__(reason)
        self.clears = clears


@dataclass(frozen=True)
class AskBlocked:
    """Why this process cannot ask for an agent now, and whether that passes by itself."""

    reason: str
    clears: bool


@dataclass(frozen=True)
class SessionlessAgent:
    """An agent a live host runs without a session, as that host's record lists it."""

    host: str
    component: str
    code: str
    why: str


__all__ = [
    "AgentUnreachable",
    "AskBlocked",
    "SessionlessAgent",
]
