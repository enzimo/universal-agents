"""Real HTTP streaming, durable replay, and browser delivery of review notices."""

import asyncio
import json
from types import SimpleNamespace

from aiohttp.test_utils import TestClient, TestServer
import pytest

from assistant_gateway.application.gateway_application import GatewayDeliveryEvent
from assistant_gateway.store import GatewayStateStore
from tests.test_gateway_transcript import _create_web_session, _service
from tests.test_gateway_website_app import (
    InternalWebsiteInteractiveApp,
    _config,
    _StatefulFakeGateway,
)


@pytest.fixture
def live_app(tmp_path, monkeypatch):
    config = _config(tmp_path)
    config.interactive_apps.internal_website.web_chat_enabled = True
    monkeypatch.setenv("WEB_CHAT_AUTH_TOKEN", "uaweb_test_token")
    store = GatewayStateStore(str(tmp_path / "gateway.db"))
    _create_web_session(store, owner=config.user.canonical_user_id)
    _create_web_session(store, session_key="other-session", owner="other-owner")
    app = InternalWebsiteInteractiveApp(
        config, gateway=_StatefulFakeGateway(store), bridge=SimpleNamespace()
    )
    transcript = _service(store)

    def notice(event_id, session="website:web-chat:alpha"):
        return transcript.append_delivery_event(
            GatewayDeliveryEvent(
                text=f"Permission review {event_id}",
                session_key=session,
                channel_name="website",
                user_id=config.user.canonical_user_id,
                chat_id="web-chat",
                thread_id=None,
                conversation_id="conversation_alpha",
                scheduled_job_id=None,
                correlation_id=event_id,
                original_message_id=None,
                event_id=event_id,
                message_type="human_interaction_request",
            )
        )

    return app, notice


async def read_frame(response):
    async def read():
        lines = []
        while True:
            line = await response.content.readline()
            if not line:
                raise AssertionError("Stream closed before the next frame")
            if line == b"\n":
                return b"".join(lines).decode()
            lines.append(line)

    return await asyncio.wait_for(read(), 6)


def payload(frame):
    return json.loads(frame.removeprefix("data: "))


@pytest.mark.asyncio
async def test_live_review_delivery_replay_and_owner_isolation(live_app):
    app, notice = live_app
    async with TestClient(TestServer(app.build_app())) as client:
        denied = await client.get("/api/web-chat/events/stream")
        assert denied.status == 401
        await client.post("/api/web-chat/auth", json={"token": "uaweb_test_token"})
        stream = await client.get("/api/web-chat/events/stream")
        assert stream.headers["Content-Type"] == "text/event-stream"
        assert stream.headers["Cache-Control"] == "no-store"
        initial = payload(await read_frame(stream))
        assert initial["messages"] == []
        notice("visible")
        notice("private", "other-session")
        delivered = payload(await read_frame(stream))
        assert [row["content"] for row in delivered["messages"]] == [
            "Permission review visible"
        ]
        assert delivered["messages"][0]["message_type"] == "human_interaction_request"
        stream.close()
        notice("while-offline")
        replay = await client.get(
            "/api/web-chat/events/stream", params={"after": delivered["next_cursor"]}
        )
        recovered = payload(await read_frame(replay))
        assert [row["content"] for row in recovered["messages"]] == [
            "Permission review while-offline"
        ]
        heartbeat = payload(await read_frame(replay))
        assert heartbeat["messages"] == []
        assert heartbeat["next_cursor"] == recovered["next_cursor"]
        replay.close()


@pytest.mark.asyncio
async def test_live_stream_reset_and_revoked_login(live_app):
    app, _ = live_app
    async with TestClient(TestServer(app.build_app())) as client:
        await client.post("/api/web-chat/auth", json={"token": "uaweb_test_token"})
        invalid = await client.get("/api/web-chat/events/stream?after=invalid")
        assert payload(await read_frame(invalid))["status"] == "cursor_reset_required"
        invalid.close()
        stream = await client.get("/api/web-chat/events/stream")
        await read_frame(stream)
        await client.post("/api/web-chat/logout")
        assert "event: unauthorized" in await read_frame(stream)
        stream.close()
