"""Commands and other sends a person or the gateway makes while the message server reconnects.

When NATS stays down for longer than a publish waits
(``custom_transport.nats_adapter.PUBLISH_RECONNECT_WAIT_SECONDS``), the adapter
raises ``TransportReconnectingError`` (the gateway's runtime passes it on as
``GatewayMessageServerReconnecting``) and nothing is sent. A person who sent a
command or a chat message gets the same not-sent reply as a new request
(``tests/test_gateway_message_server_reconnecting.py``); work no person waits on
is kept for a later pass, and delivery receipts are handed to the protocol 1
work bridge so durable outboxes persist them for retry on reconnect (a bridge
without a durable outbox that refuses the send logs and drops the receipt so the
delivered message is not delivered again).
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from assistant_gateway.bootstrap import bootstrap_instance
from assistant_gateway.application.response_coordinator import (
    MESSAGE_NOT_SENT_RECONNECTING_TEXT,
)
from assistant_gateway.application.deferred_delivery import (
    GatewayDeferredDeliveryApplication,
    GatewayDeferredDeliverySettings,
)
from assistant_gateway.application.delivery_service import GatewayDeliveryService
from assistant_gateway.domain.request_state import REQUEST_STATUS_NOT_SENT
from custom_messages.contracts.delivery_v1 import UserNotification
from custom_messages.contracts.envelope_v1 import MessageEnvelope
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from assistant_gateway.application.ports import GatewayMessageServerReconnecting
from storage.gateway_state_repository import SqliteGatewayStateRepository
from tests.test_gateway_message_server_reconnecting import _reconnecting
from tests.test_gateway_question_queue import TELEGRAM_ID, _Chat


def _telegram_chat(tmp_path: Path) -> _Chat:
    chat = _Chat(tmp_path)
    # Commands and schedules need an admitted person: the instance's owner,
    # whom the chat names. Linking a Telegram account to a person is covered
    # elsewhere (test_gateway_phase1).
    bootstrap_instance(chat.config)
    chat.config.gateway.users.enabled = False
    chat.restart()
    return chat


@pytest.mark.asyncio
async def test_a_hosted_chat_stop_command_not_sent_while_reconnecting_says_so(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    chat = _telegram_chat(tmp_path)
    _reconnecting(chat)

    with caplog.at_level(logging.WARNING):
        result = await chat.gateway.application.execute_interactive_command(
            raw_text="/stop",
            channel_name="telegram",
            user_id=TELEGRAM_ID,
            chat_id=TELEGRAM_ID,
            current_session_key=chat.session.session_key,
            canonical_user_id=chat.config.user.canonical_user_id,
        )

    assert result.handled
    assert result.text == MESSAGE_NOT_SENT_RECONNECTING_TEXT
    # Not "the team lead is offline": the control was simply not sent.
    assert "event=gateway_runtime_work_control_reconnecting" in caplog.text
    assert "event=gateway_runtime_work_control_manager_unavailable" not in caplog.text
    request = chat.store.list_requests_for_session(chat.session.session_key, limit=1)[0]
    assert (request.request_kind, request.status) == ("interactive_control", REQUEST_STATUS_NOT_SENT)
    assert chat.lead.durable == []


class _RefusingTeamServices:
    """Team services command path when the message server refuses the send while reconnecting."""

    def __init__(self) -> None:
        self.attempted_schedule_ids: list[str] = []

    async def command(self, kind: str, body: dict, *, person_ref: str, request_id: str) -> dict:
        del person_ref, request_id
        if kind == "schedules.install" and body.get("schedule_id"):
            self.attempted_schedule_ids.append(str(body["schedule_id"]))
        raise GatewayMessageServerReconnecting()


@pytest.mark.asyncio
async def test_a_hosted_chat_reminder_not_sent_while_reconnecting_says_so(tmp_path: Path) -> None:
    chat = _telegram_chat(tmp_path)
    _reconnecting(chat)
    refusing_team = _RefusingTeamServices()
    chat.gateway._schedule_application._team_commands._team_services = refusing_team  # type: ignore[assignment]

    replies = await chat.person_says("remind me every 5 minutes to stretch")

    assert [reply.text for reply in replies] == [MESSAGE_NOT_SENT_RECONNECTING_TEXT]
    assert chat.lead.durable == []
    assert len(refusing_team.attempted_schedule_ids) == 1
    # F9: nothing is written to gateway_requests or gateway_scheduled_targets when install fails.
    assert chat.store.list_requests_for_session(chat.session.session_key) == []
    assert chat.store.get_scheduled_target(refusing_team.attempted_schedule_ids[0]) is None


class _RefusingCommands:
    """A command whose message to an agent the message server refused."""

    async def execute(self, request: object) -> object:
        del request
        raise GatewayMessageServerReconnecting()


@pytest.mark.asyncio
async def test_any_command_whose_send_is_refused_while_reconnecting_gets_the_not_sent_reply(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The one catch where every chat's and Web Chat's commands are run (``execute_interactive_command``)."""

    chat = _telegram_chat(tmp_path)
    chat.gateway.application._commands = _RefusingCommands()  # type: ignore[assignment]

    with caplog.at_level(logging.WARNING):
        result = await chat.gateway.application.execute_interactive_command(
            raw_text="/tour",
            channel_name="telegram",
            user_id=TELEGRAM_ID,
            chat_id=TELEGRAM_ID,
            current_session_key=chat.session.session_key,
        )

    assert (result.handled, result.session_key, result.text) == (
        True,
        chat.session.session_key,
        MESSAGE_NOT_SENT_RECONNECTING_TEXT,
    )
    assert "event=gateway_command_not_sent_reconnecting command=/tour channel_name=telegram" in caplog.text


class _RefusingLead:
    """The team route's protocol 1 receipt send, refused while the message server is reconnecting."""

    settings = SimpleNamespace(team_id="team_test")
    manager_id = None

    def __init__(self) -> None:
        self.attempts = 0

    async def send_delivery_receipt(self, dispatch: object) -> None:
        del dispatch
        self.attempts += 1
        raise GatewayMessageServerReconnecting()


class _Output:
    def __init__(self) -> None:
        self.events: list = []

    async def emit(self, event) -> None:
        self.events.append(event)


class _Clock:
    def now_utc(self) -> datetime:
        return datetime.now(timezone.utc)


def _receiptable_notification(text: str) -> str:
    return MessageEnvelope(
        msg_content=UserNotification(text=text, source_task_id=f"task_{text}"),
        msg_meta=MessageMeta(msg_correlation_id=f"corr_{text}", conversation_id="conv_alpha"),
        msg_header=MessageHeader(from_agent_id="manager_1"),
    ).model_dump_json()


@pytest.mark.asyncio
async def test_deferred_messages_released_while_reconnecting_are_delivered_once_and_their_receipts_dropped(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    repository = SqliteGatewayStateRepository(str(tmp_path / "state.db"), logger=logging.getLogger("test"))
    repository.create_session(session_key="session_alpha", conversation_id="conv_alpha", manager_agent_id="manager_1")
    for text in ("first", "second"):
        repository.add_deferred_delivery(
            session_key="session_alpha",
            origin_kind="notification",
            payload=json.loads(_receiptable_notification(text)),
            rendered_text=f"Deferred {text}",
            available_after="2000-01-01T00:00:00+00:00",
        )
    output = _Output()
    lead = _RefusingLead()
    application = GatewayDeferredDeliveryApplication(
        settings=GatewayDeferredDeliverySettings(instance_name="test", response_route="route"),
        delivery=GatewayDeliveryService(repository=repository, unit_of_work_factory=repository),
        sessions=repository,
        manager=lead,  # type: ignore[arg-type]
        event_output=output,
        clock=_Clock(),
        protocol1_work=lead,  # type: ignore[arg-type]
    )

    with caplog.at_level(logging.WARNING):
        first_pass = await application.release_due()
        second_pass = await application.release_due()

    # Both receipts were tried and dropped; neither message is shown again.
    assert lead.attempts == 2
    assert caplog.text.count("event=gateway_delivery_receipt_not_sent") == 2
    assert len(first_pass) == 1 and "Deferred first" in first_pass[0] and "Deferred second" in first_pass[0]
    assert second_pass == []
    assert len(output.events) == 1
    assert repository.get_due_deliveries() == []


@pytest.mark.asyncio
async def test_deferred_delivery_marks_all_items_before_receipts_and_hands_to_bridge_when_disconnected(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """F10 + B2: multi-item digest marks every item delivered before receipts, and still hands receipts to the bridge while disconnected."""

    import asyncio

    repository = SqliteGatewayStateRepository(str(tmp_path / "state.db"), logger=logging.getLogger("test"))
    repository.create_session(session_key="session_alpha", conversation_id="conv_alpha", manager_agent_id="manager_1")
    for text in ("one", "two", "three"):
        repository.add_deferred_delivery(
            session_key="session_alpha",
            origin_kind="notification",
            payload=json.loads(_receiptable_notification(text)),
            rendered_text=f"Deferred {text}",
            available_after="2000-01-01T00:00:00+00:00",
        )

    due_at_first_receipt: list[int] = []

    class _CancellingReceiptLead:
        settings = SimpleNamespace(team_id="team_test")
        manager_id = None
        connected = True

        async def send_delivery_receipt(self, dispatch: object) -> None:
            del dispatch
            due_at_first_receipt.append(len(repository.get_due_deliveries()))
            raise asyncio.CancelledError

    cancelling_lead = _CancellingReceiptLead()
    application = GatewayDeferredDeliveryApplication(
        settings=GatewayDeferredDeliverySettings(instance_name="test", response_route="route"),
        delivery=GatewayDeliveryService(repository=repository, unit_of_work_factory=repository),
        sessions=repository,
        manager=cancelling_lead,  # type: ignore[arg-type]
        event_output=_Output(),
        clock=_Clock(),
        protocol1_work=cancelling_lead,  # type: ignore[arg-type]
    )

    with pytest.raises(asyncio.CancelledError):
        await application.release_due()

    # Every item in the emitted digest was already marked delivered before the first receipt ran.
    assert due_at_first_receipt == [0]
    assert repository.get_due_deliveries() == []

    # B2: Even when the transport reports disconnected, receipts are still handed to the
    # protocol 1 work bridge so durable outboxes persist them for retry; a bridge without a
    # durable outbox that raises GatewayMessageServerReconnecting still logs and does not stall.
    for text in ("four", "five"):
        repository.add_deferred_delivery(
            session_key="session_alpha",
            origin_kind="notification",
            payload=json.loads(_receiptable_notification(text)),
            rendered_text=f"Deferred {text}",
            available_after="2000-01-01T00:00:00+00:00",
        )
    disconnected_lead = _RefusingLead()
    disconnected_lead.connected = False  # type: ignore[attr-defined]
    disconnected_app = GatewayDeferredDeliveryApplication(
        settings=GatewayDeferredDeliverySettings(instance_name="test", response_route="route"),
        delivery=GatewayDeliveryService(repository=repository, unit_of_work_factory=repository),
        sessions=repository,
        manager=disconnected_lead,  # type: ignore[arg-type]
        event_output=_Output(),
        clock=_Clock(),
        protocol1_work=disconnected_lead,  # type: ignore[arg-type]
    )
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        await disconnected_app.release_due()

    assert repository.get_due_deliveries() == []
    assert disconnected_lead.attempts == 2
    assert caplog.text.count("event=gateway_delivery_receipt_not_sent") == 2
