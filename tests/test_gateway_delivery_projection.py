from assistant_gateway.application.gateway_application import GatewayDeliveryEvent


def _event(*, attachments=()) -> GatewayDeliveryEvent:
    return GatewayDeliveryEvent(
        text="Hello",
        session_key="website:user:chat",
        channel_name="website",
        user_id="user",
        chat_id="chat",
        thread_id="thread",
        conversation_id="conversation",
        scheduled_job_id=None,
        correlation_id="correlation",
        original_message_id="original",
        message_type="response",
        attachments=attachments,
    )


def test_a_message_for_one_person_is_never_delivered_to_another_persons_default_session() -> None:
    """With no route to its person, a message is refused instead of falling back to the owner's session."""

    import logging
    from types import SimpleNamespace

    import pytest

    from assistant_gateway.application.delivery_projection import (
        DeliveryPersonMismatch,
        GatewayDeliveryProjection,
        GatewayDeliveryProjectionSettings,
    )
    from custom_messages.contracts.envelope_v1 import MessageEnvelope
    from custom_messages.contracts.routing_v1 import GatewayContext, MessageHeader, MessageMeta
    from custom_messages.contracts.task_v1 import Task
    from custom_messages.enums import MessageMetaType

    owners_session = SimpleNamespace(session_key="session_first", owner_canonical_user_id="usr_first")
    projection = GatewayDeliveryProjection(
        settings=GatewayDeliveryProjectionSettings(default_session_key="session_first"),
        sessions=SimpleNamespace(
            get_session=lambda key: owners_session if key == "session_first" else None,
            get_session_by_conversation_id=lambda _conversation: None,
        ),
        delivery=SimpleNamespace(get_scheduled_target=lambda _id: None),
        presentation=SimpleNamespace(),
        attachments=SimpleNamespace(),
        logger=logging.getLogger("test.projection"),
    )
    envelope = MessageEnvelope(
        msg_content=Task(task_type=MessageMetaType.RESPONSE, problem_statement="Ben's notice."),
        msg_header=MessageHeader(from_agent_id="agent"),
        msg_meta=MessageMeta(gateway_context=GatewayContext(canonical_user_id="usr_ben")),
    )

    with pytest.raises(DeliveryPersonMismatch):
        projection.project(envelope=envelope, rendered_text="Ben's notice.", request_record=None)
