"""In-process runtime message containers (``CommsMessage`` / ``MessageEnvelope``).

Usage boundary:
- **Zero Protocol 1 NATS wire usage:** All inter-process NATS/JetStream frames use the typed
  ``contracts/messages/v1/`` bodies in ``custom_messages.wire.*``; ``MessageEnvelope`` is never
  transmitted as a wire contract. Dead-letter streams may still hold legacy ``MessageEnvelope``
  copies from earlier releases, and ``custom_transport.protocol1.dead_letters`` reads them as raw
  dicts for person-departure clean-up.
- **Active in-process & local-persistence container:** ``MessageEnvelope`` remains the active
  in-process runtime message wrapper across ``assistant_gateway/`` and ``custom_agents/`` and
  the JSON format stored in ``agent_deferred_messages.messages_json`` and
  ``gateway_deliveries.payload_json``, so the current release still reads envelopes stored by
  0.9.x and earlier 0.10.x releases.
"""

from typing import Annotated, Literal, Optional, Union

from pydantic import BaseModel, Field

from custom_messages.contracts.control_v1 import (
    AgentCreationRequest,
    AgentStatus,
    ControlInstruction,
    Instruction,
    NoOpMessage,
    SystemStatusMessage,
)
from custom_messages.contracts.credentials_v1 import (
    SecureCredentialCollectionRequest,
    SecureCredentialCollectionResult,
    SignupAutomationRequest,
    SignupAutomationResult,
    ToolSetupRequestV1,
    ToolSetupResultV1,
)
from custom_messages.contracts.delegated_work_v1 import DelegatedTaskClaimedV1
from custom_messages.contracts.delivery_v1 import UserNotification
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.schedule_v1 import ScheduledMessage
from custom_messages.contracts.task_v1 import (
    AfterActionReport,
    Task,
    TaskQuery,
    TaskStatus,
    TaskSteering,
)

ContentType = Annotated[
    Union[
        AgentCreationRequest,
        AgentStatus,
        AfterActionReport,
        ControlInstruction,
        DelegatedTaskClaimedV1,
        Instruction,
        NoOpMessage,
        ScheduledMessage,
        ToolSetupRequestV1,
        ToolSetupResultV1,
        SecureCredentialCollectionRequest,
        SecureCredentialCollectionResult,
        SignupAutomationRequest,
        SignupAutomationResult,
        SystemStatusMessage,
        Task,
        TaskQuery,
        TaskSteering,
        TaskStatus,
        UserNotification,
    ],
    Field(discriminator="message_class"),
]


class CommsMessage(BaseModel):
    """In-process message container pairing typed content with optional ``MessageMeta``."""

    message_class: Literal["CommsMessage"] = Field(
        default="CommsMessage", description="Comms Message"
    )
    msg_content: ContentType = Field(
        description="The specific payload/content of the message."
    )
    msg_meta: Optional[MessageMeta] = Field(
        default=None, description="Optional additional metadata."
    )


class MessageEnvelope(CommsMessage):
    """In-process runtime message envelope pairing ``CommsMessage`` with ``MessageHeader``.

    Used for in-process routing/dispatch and persisted deferred/gateway delivery payloads
    (never sent as a Protocol 1 NATS wire frame).
    """

    message_class: Literal["MessageEnvelope"] = Field(
        default="MessageEnvelope", description="Message Envelope"
    )
    msg_header: MessageHeader = Field(
        default_factory=MessageHeader,
        description="The standard routing and identification header for the message.",
    )
