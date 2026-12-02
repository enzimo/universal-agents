from __future__ import annotations

from custom_agents.task_operation_runtime import TaskOperationRuntime

import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from custom_agents import task_message_runtime
from custom_agents.task_manager import TaskInfo
from custom_agents.task_steering_runtime import (
    handle_task_steering_message,
    _send_steering_status_response,
)
from custom_messages.contracts.envelope_v1 import MessageEnvelope
from custom_messages.contracts.routing_v1 import (
    MessageHeader,
    MessageMeta,
)
from custom_messages.contracts.replied_message_v1 import RepliedMessage
from custom_messages.contracts.task_v1 import (
    Task,
    TaskSteering,
)
from custom_messages.enums import (
    MessageMetaType,
    ProgressState,
    RequesterType,
    RoutingType,
    TaskSteeringStatus,
    TaskSteeringStatusCode,
    TaskSteeringType,
)
from custom_transport.nats_adapter import NatsTransportAdapter, NatsTransportConfig
from custom_transport.subjects import NatsSubjectMapper


@pytest.mark.asyncio
async def test_steering_status_retries_keep_effect_identity_and_publish_changed_outcomes() -> None:
    agent = SimpleNamespace(
        id="manager_1",
        name="Manager",
        team_id="team_1",
        _agent_id_by_name={},
        named_agent_type_queue_map={},
        _logger=MagicMock(),
        team_comms=SimpleNamespace(send_message=AsyncMock()),
    )
    guidance = TaskSteering(
        steering_type=TaskSteeringType.PROACTIVE_GUIDANCE,
        target_task_id="task_report",
        target_correlation_id="corr_report",
        guidance_text="Use the June report",
        idempotency_key="guidance_1",
    )
    for status, code in [
        (TaskSteeringStatus.STALE, TaskSteeringStatusCode.TARGET_TASK_NOT_FOUND),
        (TaskSteeringStatus.STALE, TaskSteeringStatusCode.TARGET_TASK_NOT_FOUND),
        (TaskSteeringStatus.ACCEPTED, None),
        (TaskSteeringStatus.ACCEPTED, None),
        (TaskSteeringStatus.STALE, TaskSteeringStatusCode.TARGET_TASK_TERMINAL),
    ]:
        await _send_steering_status_response(
            agent,
            guidance,
            MessageHeader(from_agent_id="gateway", response_routing_key="gateway"),
            MessageMeta(msg_correlation_id="guidance_1", is_response_requested=True),
            status=status,
            status_code=code,
            reason="Synthetic status",
        )
    messages = [call.kwargs["message"] for call in agent.team_comms.send_message.await_args_list]
    keys = [message.msg_header.idempotency_key for message in messages]
    assert keys[0] == keys[1]
    assert keys[2] == keys[3]
    assert len({keys[0], keys[2], keys[4]}) == 3
    assert {message.msg_content.idempotency_key for message in messages} == {"guidance_1"}
    assert {message.msg_meta.msg_correlation_id for message in messages} == {"guidance_1"}


@pytest.mark.asyncio
async def test_nats_transport_close_suppresses_expected_shutdown_connection_loss(
    caplog,
) -> None:
    class FakeNatsConnection:
        is_closed = False
        is_reconnecting = False
        is_connecting = False

        def __init__(self) -> None:
            self.options = {"allow_reconnect": True}
            self.close_called = False

        async def drain(self) -> None:
            raise ConnectionResetError("Connection lost")

        async def close(self) -> None:
            self.close_called = True

    logger = logging.getLogger("tests.nats.shutdown")
    adapter = NatsTransportAdapter(
        config=NatsTransportConfig(),
        mapper=NatsSubjectMapper(team_id="team_303"),
        logger=logger,
    )
    connection = FakeNatsConnection()
    adapter._nc = connection

    with caplog.at_level(logging.WARNING, logger=logger.name):
        await adapter.close()

    assert connection.close_called is True
    assert connection.options["allow_reconnect"] is False
    assert adapter.connected is False
    assert not [
        record for record in caplog.records if record.levelno >= logging.WARNING
    ]


@pytest.mark.asyncio
async def test_nats_transport_error_callback_logs_connection_loss_outside_shutdown(
    caplog,
) -> None:
    logger = logging.getLogger("tests.nats.runtime")
    adapter = NatsTransportAdapter(
        config=NatsTransportConfig(),
        mapper=NatsSubjectMapper(team_id="team_303"),
        logger=logger,
    )

    with caplog.at_level(logging.ERROR, logger=logger.name):
        await adapter._on_nats_error(ConnectionRefusedError("NATS unavailable"))

    assert "NATS client error" in caplog.text


@pytest.mark.asyncio
async def test_nats_transport_error_callback_suppresses_connection_loss_during_shutdown(
    caplog,
) -> None:
    logger = logging.getLogger("tests.nats.callback_shutdown")
    adapter = NatsTransportAdapter(
        config=NatsTransportConfig(),
        mapper=NatsSubjectMapper(team_id="team_303"),
        logger=logger,
    )
    adapter._closing = True

    with caplog.at_level(logging.WARNING, logger=logger.name):
        await adapter._on_nats_error(
            ConnectionRefusedError("NATS unavailable during shutdown")
        )

    assert not [
        record for record in caplog.records if record.levelno >= logging.WARNING
    ]


@pytest.mark.asyncio
async def test_missing_task_steering_returns_structured_stale_status() -> None:
    send_message = AsyncMock()

    agent = SimpleNamespace(
        id="manager",
        name="manager-name",
        team_id="team_303",
        mid_turn_steering={"enabled": True},
        task_manager=SimpleNamespace(
            operations_runtime=TaskOperationRuntime(),
            get_task_info=lambda _task_id: None,
            find_task_info_by_correlation_id=lambda _correlation_id: None,
        ),
        _agent_id_by_name={},
        named_agent_type_queue_map={},
        team_comms=SimpleNamespace(send_message=send_message),
        _logger=logging.getLogger("tests.task_steering.missing"),
    )

    await handle_task_steering_message(
        agent,
        TaskSteering(
            steering_type=TaskSteeringType.PROACTIVE_GUIDANCE,
            target_task_id="task_already_archived",
            target_correlation_id="corr_already_closed",
            guidance_text="restart yourself",
        ),
        MessageHeader(
            from_agent_id="gateway",
            response_routing_key="gateway_response",
        ),
        MessageMeta(
            msg_correlation_id="corr_stale_steering",
            requester_type=RequesterType.USER_REQUESTER,
            is_response_requested=True,
        ),
    )

    send_message.assert_awaited_once()
    status = send_message.await_args.kwargs["message"].msg_content
    assert isinstance(status, TaskSteering)
    assert status.status == TaskSteeringStatus.STALE
    assert status.status_code == TaskSteeringStatusCode.TARGET_TASK_NOT_FOUND
    assert status.status_reason == "Target task was not found."


@pytest.mark.asyncio
async def test_proactive_steering_for_waiting_parent_forwards_to_pending_subtask() -> (
    None
):
    parent_task_id = "task_parent"
    child_task_id = "task_child"
    parent_info = TaskInfo(
        Task(
            task_id=parent_task_id,
            task_type=MessageMetaType.REQUEST,
            problem_statement="Find soup recipes.",
        ),
        MessageHeader(from_agent_id="user", to_routing_path="manager"),
        MessageMeta(msg_correlation_id="corr_parent", conversation_id="conversation_1"),
        owner_person_id=None,
    )
    parent_info.update_state(ProgressState.WAITING, "2026-06-01T00:00:00+00:00")
    child_info = TaskInfo(
        Task(
            task_id=child_task_id,
            parent_task_id=parent_task_id,
            task_type=MessageMetaType.REQUEST,
            problem_statement="Research soup recipes.",
        ),
        MessageHeader(
            from_agent_id="manager", to_routing_path="team_303_WebResearchAgent"
        ),
        MessageMeta(
            msg_correlation_id="corr_parent",
            conversation_id="conversation_1",
            to_named_agent_type="WebResearchAgent",
        ),
        owner_person_id=None,
    )
    child_info.update_state(ProgressState.IN_PROGRESS, "2026-06-01T00:00:01+00:00")
    sent: list[MessageEnvelope] = []
    task_manager = SimpleNamespace(
        operations_runtime=TaskOperationRuntime(),
        get_task_info=lambda task_id: (
            parent_info if task_id == parent_task_id else None
        ),
        find_task_info_by_correlation_id=lambda correlation_id: (
            parent_info if correlation_id == "corr_parent" else None
        ),
        is_terminal_state=lambda state: False,
        get_pending_subtasks=lambda task_id: (
            [child_info] if task_id == parent_task_id else []
        ),
        append_history_entry=MagicMock(),
    )

    async def send_operational_message(envelope: MessageEnvelope) -> None:
        sent.append(envelope)

    agent = SimpleNamespace(
        id="manager",
        name="manager-name",
        named_agent_type="TeamArchitect",
        team_id="team_303",
        mid_turn_steering={"enabled": True},
        task_manager=task_manager,
        _pending_proactive_task_steering={},
        _processed_task_steering_ids=set(),
        _agent_id_by_name={},
        named_agent_type_queue_map={"WebResearchAgent": "team_303_WebResearchAgent"},
        _send_operational_message=send_operational_message,
        _logger=SimpleNamespace(warning=lambda *args, **kwargs: None),
    )
    steering = TaskSteering(
        steering_type=TaskSteeringType.PROACTIVE_GUIDANCE,
        target_task_id=parent_task_id,
        target_correlation_id="corr_parent",
        conversation_id="conversation_1",
        guidance_text="Actually, find meatloaf recipes.",
        idempotency_key="corr_steering",
        # Sent as a reply to an earlier chat message: workers get it too.
        replied_message=RepliedMessage(author="assistant", text="Soup recipes found: 3."),
    )

    await handle_task_steering_message(
        agent,
        steering,
        MessageHeader(
            from_agent_id="gateway", to_routing_path=RoutingType.ALL_AGENTS_ROUTE
        ),
        MessageMeta(
            msg_correlation_id="corr_steering",
            conversation_id="conversation_1",
            requester_type=RequesterType.USER_REQUESTER,
            is_response_requested=False,
        ),
    )

    assert agent._pending_proactive_task_steering[parent_task_id] == [steering]
    assert len(sent) == 1
    forwarded = sent[0]
    assert isinstance(forwarded.msg_content, TaskSteering)
    assert forwarded.msg_content.target_task_id == child_task_id
    assert forwarded.msg_content.target_named_agent_type == "WebResearchAgent"
    assert forwarded.msg_content.guidance_text == "Actually, find meatloaf recipes."
    assert forwarded.msg_content.replied_message == steering.replied_message
    assert forwarded.msg_meta.to_named_agent_type == "WebResearchAgent"
    assert forwarded.msg_meta.is_response_requested is False
    assert forwarded.msg_header.to_routing_path == RoutingType.ALL_AGENTS_ROUTE


@pytest.mark.asyncio
async def test_terminal_task_response_is_deferred_when_pending_guidance_exists() -> (
    None
):
    task_id = "task_steer_late"
    task_manager = MagicMock()
    task_manager.operations_runtime = TaskOperationRuntime()
    task_manager.append_history_entry.return_value = True
    task_manager.append_runtime_resume_directive.return_value = None
    task_manager.update_main_task_state.return_value = None
    task_manager.enqueue_task.return_value = None
    task_manager.get_task_info.return_value = SimpleNamespace(task=Task(task_id=task_id, task_type=MessageMetaType.REQUEST))
    agent = SimpleNamespace(
        _pending_proactive_task_steering={
            task_id: [
                TaskSteering(
                    steering_type=TaskSteeringType.PROACTIVE_GUIDANCE,
                    target_task_id=task_id,
                    guidance_text="Use shrimp instead of crawfish.",
                    status=TaskSteeringStatus.ACCEPTED,
                )
            ]
        },
        task_manager=task_manager,
    )
    task_result = Task(
        task_type=MessageMetaType.RESPONSE, problem_statement="draft answer"
    )

    await task_message_runtime._apply_task_processing_result(
        agent,
        task_id,
        SimpleNamespace(
            task=Task(task_type=MessageMetaType.REQUEST, problem_statement="recipes")
        ),
        task_result,
    )

    task_manager.append_runtime_resume_directive.assert_called_once()
    directive = task_manager.append_runtime_resume_directive.call_args.args[1]
    assert "Use shrimp instead of crawfish." in directive
    task_manager.update_main_task_state.assert_called_once()
    assert (
        task_manager.update_main_task_state.call_args.args[1] == ProgressState.ACCEPTED
    )
    task_manager.enqueue_task.assert_called_once_with(task_id, front=True)
    assert agent._pending_proactive_task_steering == {}


def test_task_steering_contract_and_defaults_exclude_removed_interrupt_paths() -> None:
    """Dead INTERRUPT_REQUEST / INTERRUPT_RESPONSE transport, gateway, and config paths stay removed."""
    import assistant_gateway.domain.request_state as request_state
    import custom_messages.contracts.task_v1 as task_v1
    from default_values import AGENT_DEFAULTS

    assert {item.value for item in TaskSteeringType} == {"proactive_guidance", "status"}
    assert not hasattr(task_v1, "TaskSteeringInterruptRecord")
    assert not {"interrupts", "interrupt_responses", "requesting_task_id"} & set(TaskSteering.model_fields)
    assert not hasattr(request_state, "REQUEST_STATUS_WAITING_FOR_STEERING")
    mid_turn_defaults = AGENT_DEFAULTS.mid_turn_steering.value
    assert "interrupt_response_timeout_seconds" not in mid_turn_defaults
    assert "allow_restart_fallback" not in mid_turn_defaults
