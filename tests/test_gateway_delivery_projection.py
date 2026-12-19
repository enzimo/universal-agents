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
        delivery=SimpleNamespace(
            get_scheduled_target=lambda _id: None,
            get_scheduled_target_by_conversation_id=lambda _conv_id: None,
            list_scheduled_targets=lambda *, limit=50: [],
        ),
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


def test_delivery_ref_scan_logs_when_limit_reached_and_queries_only_unowned_sessions(
    monkeypatch, caplog
) -> None:
    """C31/C42: scheduled-target lookup runs first (by HMAC + owner), then bounded scan checks only ownerless sessions."""

    import logging
    from types import SimpleNamespace

    import pytest

    from assistant_gateway.application import delivery_projection as mod
    from assistant_gateway.application.delivery_projection import (
        GatewayDeliveryProjection,
        GatewayDeliveryProjectionSettings,
        UnknownDeliveryRefError,
    )
    from custom_messages.contracts.envelope_v1 import MessageEnvelope
    from custom_messages.contracts.routing_v1 import GatewayContext, MessageHeader, MessageMeta
    from custom_messages.contracts.task_v1 import Task
    from custom_messages.enums import MessageMetaType

    monkeypatch.setattr(mod, "_DELIVERY_REF_SCAN_LIMIT", 2)
    owners_session = SimpleNamespace(session_key="session_first", owner_canonical_user_id="usr_first")
    list_calls: list[tuple[int, str | None]] = []
    unowned_calls: list[int] = []
    scheduled_target_scan_calls: list[int] = []
    scheduled_targets: list[object] = []

    def _list_sessions(*, limit: int = 50, status=None, owner_canonical_user_id=None):
        list_calls.append((limit, owner_canonical_user_id))
        return [
            SimpleNamespace(session_key="session_ben_1", owner_canonical_user_id="usr_ben"),
            SimpleNamespace(session_key="session_ben_2", owner_canonical_user_id="usr_ben"),
        ]

    def _list_unowned(*, limit: int = 50):
        unowned_calls.append(limit)
        return [
            SimpleNamespace(session_key="legacy_1", owner_canonical_user_id=None),
            SimpleNamespace(session_key="legacy_2", owner_canonical_user_id=None),
        ]

    def _list_scheduled_targets(*, limit: int = 50):
        scheduled_target_scan_calls.append(limit)
        return list(scheduled_targets)

    reassigned_session = SimpleNamespace(
        session_key="session_ben_fresh",
        channel_name="website",
        user_id="usr_ben",
        chat_id="web-chat",
        thread_id=None,
        conversation_id="conv_ben_fresh",
        owner_canonical_user_id="usr_ben",
        saved_knowledge_page=None,
    )

    projection = GatewayDeliveryProjection(
        settings=GatewayDeliveryProjectionSettings(
            default_session_key="session_first",
            default_owner_canonical_user_id="usr_ben",
        ),
        sessions=SimpleNamespace(
            get_session=lambda key: (
                owners_session
                if key == "session_first"
                else (reassigned_session if key == "session_ben_fresh" else None)
            ),
            get_session_by_conversation_id=lambda _conversation: None,
            list_sessions=_list_sessions,
            list_unowned_sessions=_list_unowned,
        ),
        delivery=SimpleNamespace(
            get_scheduled_target=lambda _id: None,
            get_scheduled_target_by_conversation_id=lambda _conv_id: None,
            list_scheduled_targets=_list_scheduled_targets,
        ),
        presentation=SimpleNamespace(message_type=lambda _c: "response", message_level=lambda _c: "info"),
        attachments=SimpleNamespace(resolve=lambda _content, *, person_id=None: ()),
        delivery_refs=SimpleNamespace(ref=lambda key: f"dr_{key}"),
        logger=logging.getLogger("test.projection.c31"),
    )
    envelope = MessageEnvelope(
        msg_content=Task(task_type=MessageMetaType.RESPONSE, problem_statement="Ben's reminder."),
        msg_header=MessageHeader(from_agent_id="agent"),
        msg_meta=MessageMeta(
            gateway_context=GatewayContext(
                canonical_user_id="usr_ben",
                delivery_ref="dr_unmatched_session",
                scheduled_job_id="sched_unmatched",
            )
        ),
    )

    with caplog.at_level(logging.WARNING, logger="test.projection.c31"):
        with pytest.raises(UnknownDeliveryRefError):
            projection.project(envelope=envelope, rendered_text="Ben's reminder.", request_record=None)

    assert scheduled_target_scan_calls == [2]
    assert list_calls == [(2, "usr_ben")]
    assert unowned_calls == [2]
    assert "event=gateway_delivery_ref_scan_limit_reached scope=person" in caplog.text
    assert "event=gateway_delivery_ref_scan_limit_reached scope=unowned" in caplog.text
    assert "event=gateway_unknown_delivery_ref" in caplog.text

    # F13/C72: a non-owner user must not query list_unowned_sessions at all.
    scheduled_target_scan_calls.clear()
    list_calls.clear()
    unowned_calls.clear()
    caplog.clear()
    other_envelope = MessageEnvelope(
        msg_content=Task(task_type=MessageMetaType.RESPONSE, problem_statement="Ada's reminder."),
        msg_header=MessageHeader(from_agent_id="agent"),
        msg_meta=MessageMeta(
            gateway_context=GatewayContext(
                canonical_user_id="usr_ada",
                delivery_ref="dr_legacy_1",
                scheduled_job_id="sched_unmatched",
            )
        ),
    )
    with caplog.at_level(logging.WARNING, logger="test.projection.c31"):
        with pytest.raises(UnknownDeliveryRefError):
            projection.project(envelope=other_envelope, rendered_text="Ada's reminder.", request_record=None)

    assert scheduled_target_scan_calls == [2]
    assert list_calls == [(2, "usr_ada")]
    assert unowned_calls == []
    assert "event=gateway_delivery_ref_scan_limit_reached scope=person" in caplog.text
    assert "event=gateway_delivery_ref_scan_limit_reached scope=unowned" not in caplog.text
    assert "event=gateway_unknown_delivery_ref" in caplog.text

    # C42/F1: an origin_session_key match on a scheduled target resolves BEFORE the session scan.
    scheduled_target_scan_calls.clear()
    list_calls.clear()
    unowned_calls.clear()
    scheduled_targets.append(
        SimpleNamespace(
            scheduled_job_id="sched_ben_reassigned",
            session_key="session_ben_fresh",
            origin_session_key="session_ben_old_locked",
            conversation_id="conv_ben_fresh",
            owner_canonical_user_id="usr_ben",
        )
    )
    origin_envelope = MessageEnvelope(
        msg_content=Task(task_type=MessageMetaType.RESPONSE, problem_statement="Ben's origin-ref reminder."),
        msg_header=MessageHeader(from_agent_id="agent"),
        msg_meta=MessageMeta(
            gateway_context=GatewayContext(
                canonical_user_id="usr_ben",
                delivery_ref="dr_session_ben_old_locked",
            )
        ),
    )
    event = projection.project(
        envelope=origin_envelope,
        rendered_text="Ben's origin-ref reminder.",
        request_record=None,
    )
    assert event.session_key == "session_ben_fresh"
    assert scheduled_target_scan_calls == [2]
    assert list_calls == []
    assert unowned_calls == []


def test_delivery_ref_does_not_overwrite_another_persons_scheduled_target(caplog) -> None:
    """C35: mismatched reply metadata must never overwrite another person's scheduled target."""

    import logging
    from types import SimpleNamespace

    from assistant_gateway.application.delivery_projection import (
        GatewayDeliveryProjection,
        GatewayDeliveryProjectionSettings,
    )
    from custom_messages.contracts.envelope_v1 import MessageEnvelope
    from custom_messages.contracts.routing_v1 import GatewayContext, MessageHeader, MessageMeta
    from custom_messages.contracts.task_v1 import Task
    from custom_messages.enums import MessageMetaType

    ada_target = SimpleNamespace(
        scheduled_job_id="sched_ada",
        session_key="website:ada:chat",
        conversation_id="conv_ada",
        owner_canonical_user_id="usr_ada",
    )
    bo_session = SimpleNamespace(
        session_key="website:bo:chat",
        channel_name="website",
        user_id="bo",
        chat_id="chat_bo",
        thread_id=None,
        conversation_id="conv_bo",
        owner_canonical_user_id="usr_bo",
    )
    upserts: list[dict[str, object]] = []

    projection = GatewayDeliveryProjection(
        settings=GatewayDeliveryProjectionSettings(default_session_key="website:ada:chat"),
        sessions=SimpleNamespace(
            get_session=lambda key: bo_session if key == "website:bo:chat" else None,
            get_session_by_conversation_id=lambda _conversation: None,
            list_sessions=lambda *, limit=50, status=None, owner_canonical_user_id=None: (
                [bo_session] if owner_canonical_user_id == "usr_bo" else []
            ),
            list_unowned_sessions=lambda *, limit=50: [],
        ),
        delivery=SimpleNamespace(
            get_scheduled_target=lambda job_id: ada_target if job_id == "sched_ada" else None,
            get_scheduled_target_by_conversation_id=lambda _conv_id: None,
            list_scheduled_targets=lambda *, limit=50: [],
            upsert_scheduled_target=lambda **kwargs: upserts.append(kwargs),
        ),
        presentation=SimpleNamespace(message_type=lambda _c: "response", message_level=lambda _c: "info"),
        attachments=SimpleNamespace(resolve=lambda _content, *, person_id=None: ()),
        delivery_refs=SimpleNamespace(ref=lambda key: f"dr_{key}"),
        logger=logging.getLogger("test.projection.c35"),
    )
    envelope = MessageEnvelope(
        msg_content=Task(task_type=MessageMetaType.RESPONSE, problem_statement="Mismatched reply."),
        msg_header=MessageHeader(from_agent_id="agent"),
        msg_meta=MessageMeta(
            msg_correlation_id="corr_mismatch_1",
            gateway_context=GatewayContext(
                canonical_user_id="usr_bo",
                delivery_ref="dr_website:bo:chat",
                scheduled_job_id="sched_ada",
            ),
        ),
    )

    with caplog.at_level(logging.WARNING, logger="test.projection.c35"):
        event = projection.project(envelope=envelope, rendered_text="Mismatched reply.", request_record=None)

    assert event.session_key == "website:bo:chat"
    assert upserts == [], "existing target owned by usr_ada must not be overwritten"
    assert "event=gateway_scheduled_target_owner_mismatch" in caplog.text
    assert "sched_ada" in caplog.text
    assert "usr_ada" in caplog.text
    assert "usr_bo" in caplog.text
    assert "corr_mismatch_1" in caplog.text


def test_failed_scheduled_target_write_is_logged_and_delivery_continues(caplog) -> None:
    """C35: a storage error while caching a scheduled target must not prevent reply delivery."""

    import logging
    from types import SimpleNamespace

    from assistant_gateway.application.delivery_projection import (
        GatewayDeliveryProjection,
        GatewayDeliveryProjectionSettings,
    )
    from custom_messages.contracts.envelope_v1 import MessageEnvelope
    from custom_messages.contracts.routing_v1 import GatewayContext, MessageHeader, MessageMeta
    from custom_messages.contracts.task_v1 import Task
    from custom_messages.enums import MessageMetaType

    ada_session = SimpleNamespace(
        session_key="website:ada:chat",
        channel_name="website",
        user_id="ada",
        chat_id="chat_ada",
        thread_id=None,
        conversation_id="conv_ada",
        owner_canonical_user_id="usr_ada",
    )

    def _boom(**_kwargs):
        raise RuntimeError("database locked")

    projection = GatewayDeliveryProjection(
        settings=GatewayDeliveryProjectionSettings(default_session_key="website:ada:chat"),
        sessions=SimpleNamespace(
            get_session=lambda key: ada_session if key == "website:ada:chat" else None,
            get_session_by_conversation_id=lambda _conversation: None,
            list_sessions=lambda *, limit=50, status=None, owner_canonical_user_id=None: [ada_session],
            list_unowned_sessions=lambda *, limit=50: [],
        ),
        delivery=SimpleNamespace(
            get_scheduled_target=lambda _job_id: None,
            get_scheduled_target_by_conversation_id=lambda _conv_id: None,
            list_scheduled_targets=lambda *, limit=50: [],
            upsert_scheduled_target=_boom,
        ),
        presentation=SimpleNamespace(message_type=lambda _c: "response", message_level=lambda _c: "info"),
        attachments=SimpleNamespace(resolve=lambda _content, *, person_id=None: ()),
        delivery_refs=SimpleNamespace(ref=lambda key: f"dr_{key}"),
        logger=logging.getLogger("test.projection.c35_write_err"),
    )
    envelope = MessageEnvelope(
        msg_content=Task(task_type=MessageMetaType.RESPONSE, problem_statement="Reminder."),
        msg_header=MessageHeader(from_agent_id="agent"),
        msg_meta=MessageMeta(
            msg_correlation_id="corr_write_err_1",
            gateway_context=GatewayContext(
                canonical_user_id="usr_ada",
                delivery_ref="dr_website:ada:chat",
                scheduled_job_id="sched_ada_new",
            ),
        ),
    )

    with caplog.at_level(logging.WARNING, logger="test.projection.c35_write_err"):
        event = projection.project(envelope=envelope, rendered_text="Reminder.", request_record=None)

    assert event.session_key == "website:ada:chat"
    assert "event=gateway_scheduled_target_record_failed" in caplog.text
    assert "database locked" in caplog.text
