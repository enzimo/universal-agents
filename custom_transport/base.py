"""Transport-neutral contracts for NATS connection and pull-delivery policies."""

from __future__ import annotations

from enum import StrEnum


class TransportMessageNotSentError(RuntimeError):
    """Raised when a publish is refused before any bytes are handed to the transport.

    Because the message never entered the transport's outbound buffer, it will
    never be delivered later, so callers may safely release in-flight state and
    tell the user the message was not sent.
    """


class TransportReconnectingError(TransportMessageNotSentError):
    """Raised when a publish waits out the reconnect window while the message server is down.

    The message is not passed to the transport's outbound buffer, so it is never
    delivered later after the caller has been told the send failed.
    """

    def __init__(
        self,
        message: str = "The message server is reconnecting; please try again shortly.",
    ) -> None:
        super().__init__(message)


class TransportClosedBeforeSendError(TransportMessageNotSentError):
    """Raised when the transport closes before a publish hands any bytes to the client."""

    def __init__(
        self,
        message: str = "The message server connection closed before the message could be sent.",
    ) -> None:
        super().__init__(message)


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
