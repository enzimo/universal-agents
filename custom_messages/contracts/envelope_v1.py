"""envelope v1 contracts, independent of runtime hosts and SDKs."""

from custom_messages.contracts.control_v1 import AgentCreationRequest
from custom_messages.contracts.control_v1 import AgentStatus
from custom_messages.contracts.control_v1 import ControlInstruction
from custom_messages.contracts.control_v1 import Instruction
from custom_messages.contracts.control_v1 import NoOpMessage
from custom_messages.contracts.control_v1 import SystemStatusMessage
from custom_messages.contracts.delegated_work_v1 import DelegatedTaskClaimedV1
from custom_messages.contracts.credentials_v1 import ToolSetupRequestV1
from custom_messages.contracts.credentials_v1 import ToolSetupResultV1
from custom_messages.contracts.credentials_v1 import SecureCredentialCollectionRequest
from custom_messages.contracts.credentials_v1 import SecureCredentialCollectionResult
from custom_messages.contracts.credentials_v1 import SignupAutomationRequest
from custom_messages.contracts.credentials_v1 import SignupAutomationResult
from custom_messages.contracts.delivery_v1 import UserNotification
from custom_messages.contracts.routing_v1 import MessageHeader
from custom_messages.contracts.routing_v1 import MessageMeta
from custom_messages.contracts.schedule_v1 import ScheduledMessage
from custom_messages.contracts.task_v1 import AfterActionReport
from custom_messages.contracts.task_v1 import Task
from custom_messages.contracts.task_v1 import TaskQuery
from custom_messages.contracts.task_v1 import TaskStatus
from custom_messages.contracts.task_v1 import TaskSteering
from pydantic import BaseModel
from pydantic import Field
from typing import Annotated
from typing import Literal
from typing import Optional
from typing import Union


ContentType = Annotated[
    Union[
        AgentCreationRequest,
        AgentStatus,
        AfterActionReport,
        ControlInstruction,
        DelegatedTaskClaimedV1,
        Instruction,  # Used directly? Or always via ControlPayload? Let's assume via ControlPayload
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
        # TeamCreationRequest,
        # UserProvidedResponse,
        # UserInputRequest,
        # Add any other distinct content payload classes here
        # If a message has *no* specific payload beyond header/meta, use a placeholder:
        # type(None) # or a specific EmptyContent(BaseModel) class
    ],
    Field(discriminator="message_class"),
]


class CommsMessage(BaseModel):
    """
    The message container using composition to hold content, and optional metadata.
    Serves as the wrapper that will be submitted to an LLM. The LLM is typically expected to produce
    a CommsMessage as its final generated response.
    """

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
    """
    The message envelope adding header content (for routing and routing metadata)
    """

    message_class: Literal["MessageEnvelope"] = Field(
        default="MessageEnvelope", description="Message Envelope"
    )
    msg_header: MessageHeader = Field(
        default_factory=MessageHeader,
        description="The standard routing and identification header for the message.",
    )
