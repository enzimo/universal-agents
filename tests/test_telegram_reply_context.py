"""A Telegram reply carries the message it answers to the agent.

Reported 2026-10-12: a daily scheduled report reached the person's Telegram
group, they replied "@bot expected", and the agent answered "Your message came
through as just 'expected'". The report lives in its job's own conversation (or
in none, for a background check the manager runs itself), so the reply's
conversation never saw it, and the connector dropped Telegram's
``reply_to_message``. The connector now passes the replied message beside the
text (custom_messages.contracts.replied_message_v1).
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
from telegram import Update

import assistant_gateway.interactive_apps.telegram as telegram_module
from assistant_gateway.gateway import UserGateway
from assistant_gateway.store import GatewayStateStore
from custom_messages.contracts.envelope_v1 import MessageEnvelope
from custom_messages.contracts.replied_message_v1 import (
    RepliedMessage,
)
from custom_messages.contracts.routing_v1 import GatewayContext, MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType, RequesterType
from tests.protocol1_work_support import CapturedProtocol1Frame
from tests.application_test_doubles import application_from as GatewayApplicationFacade
from tests.shared_test_doubles import RecordingBridge as _FakeBridge
from tests.test_gateway_telegram_app import (
    TelegramInteractiveApp,
    _FakeApp,
    _FakeGateway,
    _config,
    _make_update,
)

BOT_ID = 999
PERSON_ID = 777
REPORT = (
    "Daily Gmail check (last 24 hours): 7 new emails, nothing urgent.\n"
    "- 1 Google security alert to review.\n"
    'Reply "expected" if you made this change, and I\'ll note it.'
)
SENT_AT = datetime(2026, 10, 12, 13, 3, tzinfo=timezone.utc)


def _rich_update(*, blocks=None) -> Update:
    """Decode the actual Bot API form, including PTB's untyped rich-message field."""
    chat = {"id": -100123, "type": "supergroup", "title": "Team"}
    return Update.de_json(
        {
            "update_id": 1,
            "message": {
                "message_id": 50,
                "date": int(SENT_AT.timestamp()),
                "chat": chat,
                "from": {"id": PERSON_ID, "is_bot": False, "first_name": "Ana"},
                "text": "expected",
                "reply_to_message": {
                    "message_id": 41,
                    "date": int(SENT_AT.timestamp()),
                    "chat": chat,
                    "from": {"id": BOT_ID, "is_bot": True, "first_name": "Team"},
                    "rich_message": {"blocks": blocks or [{"type": "paragraph", "text": REPORT}]},
                },
            },
        },
        bot=None,
    )


def _replied(*, sender_id: int | None = BOT_ID, text: str | None = REPORT, **fields):
    values = {
        "message_id": 41,
        "text": text,
        "caption": None,
        "from_user": SimpleNamespace(id=sender_id) if sender_id is not None else None,
        "sender_chat": None,
        "date": SENT_AT,
        "forum_topic_created": None,
    }
    values.update(fields)
    return SimpleNamespace(**values)


def _app(tmp_path: Path, bridge, *, application=None) -> TelegramInteractiveApp:
    config = _config(tmp_path)
    if application is None:
        application = GatewayApplicationFacade(
            _FakeGateway(GatewayStateStore(str(tmp_path / "gateway.db")))
        )
    app = TelegramInteractiveApp(config, application=application, bridge=bridge)
    app._app = _FakeApp()
    app._bot_user_id = BOT_ID
    app._bot_username = "team_test_bot"
    return app


async def _reply(
    app: TelegramInteractiveApp, replied, *, text: str = "@team_test_bot  expected", quote=None, message_id: int = 50
):
    update = _make_update(text=text, message_id=message_id, user_id=PERSON_ID)
    update.effective_message.reply_to_message = replied
    update.effective_message.quote = quote
    await app._handle_update_text(update, text=text)


@pytest.mark.asyncio
async def test_a_reply_to_the_bots_report_reaches_the_gateway_with_the_report(tmp_path, caplog) -> None:
    bridge = _FakeBridge()
    app = _app(tmp_path, bridge)

    with caplog.at_level(logging.INFO, logger=telegram_module.__name__):
        await _reply(app, _replied())

    [inbound] = bridge.inbound_messages
    assert inbound.text == "expected"
    assert inbound.reply_to_message_id == "41"
    assert inbound.replied_message == RepliedMessage(
        author="assistant", text=REPORT, sent_at="2026-10-12T13:03:00+00:00"
    )
    # The log names the reply without copying the report's text.
    assert "author=assistant" in caplog.text and "Google security alert" not in caplog.text


@pytest.mark.asyncio
async def test_rich_reply_keeps_nested_text_lists_tables_and_media_captions(tmp_path) -> None:
    bridge = _FakeBridge()
    app = _app(tmp_path, bridge)
    update = _rich_update(blocks=[
        {"type": "heading", "size": 2, "text": ["Daily ", {"type": "bold", "text": "Gmail check"}]},
        {"type": "list", "items": [
            {"label": "1.", "has_checkbox": True, "is_checked": True, "blocks": [
                {"type": "paragraph", "text": ["Review ", {"type": "url", "text": "Google access", "url": "https://hidden.example"}]},
            ]},
        ]},
        {"type": "blockquote", "blocks": [{"type": "paragraph", "text": "Current Request:"}], "credit": "Email"},
        {"type": "table", "cells": [[{"text": "Status"}, {"text": {"type": "italic", "text": "Expected"}}]], "caption": "Account changes"},
        {"type": "photo", "photo": [], "caption": {"text": "Alert screenshot", "credit": "Dana"}},
        {"type": "details", "summary": "More detail", "blocks": [{"type": "paragraph", "text": "One alert"}]},
        {"type": "paragraph", "text": [{"type": "custom_emoji", "custom_emoji_id": "private_id", "alternative_text": "OK"}, " ", {"type": "mathematical_expression", "expression": "x=1"}]},
        {"type": "divider"},
    ])
    await app._handle_update_text(update, text=update.effective_message.text)

    [inbound] = bridge.inbound_messages
    assert inbound.replied_message.text == (
        "Daily Gmail check\n1. [x] Review Google access\nCurrent Request:\nEmail\n"
        "Status | Expected\nAccount changes\nAlert screenshot\nDana\nMore detail\nOne alert\nOK x=1"
    )
    assert inbound.replied_message.author == "assistant"


@pytest.mark.parametrize(
    ("replied", "author", "author_name"),
    [
        pytest.param(_replied(sender_id=PERSON_ID), "requester", None, id="own-message"),
        pytest.param(
            _replied(sender_id=555, from_user=SimpleNamespace(id=555, first_name="Dana", last_name="Reyes")),
            "other",
            "Dana Reyes",
            id="another-member",
        ),
        pytest.param(
            _replied(sender_id=136817688, sender_chat=SimpleNamespace(title="Launch News")),
            "other",
            "Launch News",
            id="posted-as-a-channel",
        ),
    ],
)
@pytest.mark.asyncio
async def test_the_replied_message_names_who_wrote_it(tmp_path, replied, author, author_name) -> None:
    bridge = _FakeBridge()
    await _reply(_app(tmp_path, bridge), replied)

    replied_message = bridge.inbound_messages[0].replied_message
    assert (replied_message.author, replied_message.author_name) == (author, author_name)


@pytest.mark.asyncio
async def test_an_unknown_bot_id_passes_nothing_rather_than_mislabeling_the_report(tmp_path, caplog) -> None:
    bridge = _FakeBridge()
    app = _app(tmp_path, bridge)
    app._bot_user_id = None
    app.config.group_policy = "open"

    with caplog.at_level(logging.WARNING, logger=telegram_module.__name__):
        await _reply(app, _replied())

    assert bridge.inbound_messages[0].replied_message is None
    assert "event=telegram_reply_context_bot_id_missing" in caplog.text


class _ManagerTransport:
    """Answers each published request like the manager, keeping what it received."""

    def __init__(self) -> None:
        self.gateway: UserGateway | None = None
        self.durable: list[MessageEnvelope] = []
        self.protocol1_frames: list[CapturedProtocol1Frame] = []

    async def on_protocol1_publish(self, captured: CapturedProtocol1Frame) -> None:
        if captured.kind not in ("task.request", "task.answer"):
            return
        self.protocol1_frames.append(captured)
        assert self.gateway is not None
        body = captured.body
        task_id = str(body["task_id"])
        if captured.kind == "task.request":
            req = self.gateway.state_store.get_request_by_task_id(task_id)
            corr_id = req.correlation_id if req is not None else None
            work = body.get("work") or {}
            conv_id = work.get("conversation_id")
            dref = work.get("delivery_ref")
        else:
            pending = self.gateway.state_store.get_pending_query(str(body["question_id"]))
            corr_id = pending.correlation_id if pending is not None else None
            conv_id = pending.conversation_id if pending is not None else None
            dref = None
        await self.gateway._manager_client.handle_response(
            MessageEnvelope(
                msg_content=Task(task_id=task_id, task_type=MessageMetaType.RESPONSE, answer="Noted."),
                msg_header=MessageHeader(from_agent_id="manager_agent_1", to_routing_path="reply_gateway", agent_signature=""),
                msg_meta=MessageMeta(
                    msg_correlation_id=corr_id,
                    conversation_id=conv_id,
                    requester_type=RequesterType.USER_REQUESTER,
                    gateway_context=GatewayContext(delivery_ref=dref, delivery_mode="interactive") if dref else None,
                ),
            )
        )
