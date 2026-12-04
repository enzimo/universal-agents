"""Transport-neutral contracts for NATS connection and pull-delivery policies."""

from __future__ import annotations

from enum import StrEnum


class FetchPolicy(StrEnum):
    """When a durable (pull) subscription asks NATS for its next message.

    Durable work is pulled, never pushed (ADR-019): the receiver asks when it
    can act, so NATS never hands a message to a receiver that is busy.
    """

    # One owner's mailbox: always keep a request open and handle each message.
    CONTINUOUS = "continuous"
    # A shared worker queue: ask for one message only while the receiver can
    # start it at once, so unstarted work stays where any free worker takes it.
    WHEN_READY = "when_ready"
