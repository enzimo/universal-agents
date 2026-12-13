"""Pin, snooze and dismiss through Web Chat's thread route, on the real gateway.

The person places a thread with ``PATCH /api/web-chat/sessions/{key}`` and
``thread_action`` (the same route and checks as a rename). The state is saved
on the thread, so a second browser session of the same person and a reload
show it; a snoozed thread wakes at its time or when the team posts, and a
dismissed one comes back with the next message (A4-A7).
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
from aiohttp.test_utils import TestClient, TestServer

from assistant_gateway.domain.request_state import REQUEST_KIND_INTERACTIVE, RUN_STATE_RUNNING, CredentialCollectionRecord
from assistant_gateway.domain.transcript import TRANSCRIPT_SOURCE_GUIDANCE_ANSWER
from assistant_gateway.gateway import UserGateway
from assistant_gateway.store import GatewayStateStore
from custom_messages.contracts.envelope_v1 import MessageEnvelope
from custom_messages.contracts.routing_v1 import GatewayContext, MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import TaskQuery
from custom_messages.enums import MessageMetaType, RequesterType
from tests.protocol1_work_support import attach_gateway_protocol1_work
from tests.test_gateway_parallel_threads import WEB_CHAT_TOKEN, _AnsweringTransport, _send
from tests.test_gateway_question_queue import REPORT_QUESTION, _Chat, _finished, _question
from tests.test_gateway_task_steering import _config as steering_config
from tests.test_gateway_website_app import InternalWebsiteInteractiveApp

OTHER_PERSON = "user_other"
OTHER_THREAD = "website:web-chat:other"


class _Clock:
    """The gateway's clock, moved by the test to reach a snooze's wake time."""

    def __init__(self) -> None:
        self.now = datetime.now(timezone.utc)

    def now_utc(self) -> datetime:
        return self.now


def _gateway(tmp_path: Path, monkeypatch, clock: _Clock) -> UserGateway:
    config = steering_config(tmp_path)
    config.network.public_origin = "http://127.0.0.1"
    config.interactive_apps.internal_website.enabled = True
    config.interactive_apps.internal_website.web_chat_enabled = True
    config.interactive_apps.internal_website.web_chat_token_env_var = "WEB_CHAT_AUTH_TOKEN"
    monkeypatch.setenv("WEB_CHAT_AUTH_TOKEN", WEB_CHAT_TOKEN)
    transport = _AnsweringTransport()
    gateway = UserGateway(
        config,
        output_sink=None,
        state_store=GatewayStateStore(str(tmp_path / "gateway.db")),
        clock=clock,
    )
    transport.gateway = gateway
    gateway.test_transport = transport  # type: ignore[attr-defined]
    attach_gateway_protocol1_work(gateway, on_publish=transport.on_protocol1_publish)
    return gateway


class _Browser:
    """One signed-in browser session of the person (its own session cookie)."""

    def __init__(self, client: TestClient, cookie: str) -> None:
        self.client = client
        self.headers = {"Cookie": f"ua_web_chat_session={cookie}"}

    @classmethod
    async def sign_in(cls, client: TestClient) -> _Browser:
        response = await client.post("/api/web-chat/auth", json={"token": WEB_CHAT_TOKEN})
        assert response.status == 200, await response.text()
        return cls(client, response.cookies["ua_web_chat_session"].value)

    async def new_thread(self) -> dict:
        response = await self.client.post("/api/web-chat/sessions", headers=self.headers)
        assert response.status == 201
        return (await response.json())["session"]

    async def listed(self, session_key: str) -> dict:
        sessions = await self.sessions()
        return next(item for item in sessions if item["session_key"] == session_key)

    async def sessions(self) -> list[dict]:
        response = await self.client.get("/api/web-chat/sessions", headers=self.headers)
        assert response.status == 200
        return (await response.json())["sessions"]

    async def revision(self) -> str:
        page = await (await self.client.get("/api/web-chat/events", headers=self.headers)).json()
        return page["threads_revision"]

    async def place(self, session_key: str, action: str, **fields):
        return await self.client.patch(
            f"/api/web-chat/sessions/{session_key}",
            headers=self.headers,
            json={"thread_action": action, **fields},
        )


async def _thread_with_reply(client: TestClient, browser: _Browser) -> dict:
    """A thread with the person's message and the team's answer (sequences 1 and 2).

    ``_send`` uses the client's cookie jar, which holds the latest sign-in of
    the same person.
    """

    thread = await browser.new_thread()
    response = await _send(client, thread, "Check the backups", request_id="first")
    assert response.status == 200, await response.text()
    return thread


@pytest.mark.asyncio
async def test_placement_is_saved_on_the_thread_and_every_browser_session_shows_it(tmp_path: Path, monkeypatch) -> None:
    """A4: pin, snooze and dismiss survive a reload and show in a second browser session."""

    clock = _Clock()
    gateway = _gateway(tmp_path, monkeypatch, clock)
    app = InternalWebsiteInteractiveApp(gateway.config, gateway=gateway, bridge=SimpleNamespace())
    async with TestClient(TestServer(app.build_app())) as client:
        laptop = await _Browser.sign_in(client)
        phone = await _Browser.sign_in(client)
        thread = await _thread_with_reply(client, laptop)
        key = thread["session_key"]
        row = await laptop.listed(key)
        assert row["last_message"] == {"role": "assistant", "text": "Done.", "created_at": row["last_message"]["created_at"]}
        assert (row["last_sequence"], row["pinned"], row["list_state"], row["needs_you"]) == (2, False, None, None)
        assert row["last_activity_at"]

        before = await phone.revision()
        assert (await laptop.place(key, "pin")).status == 200
        assert (await phone.listed(key))["pinned"] is True
        assert await phone.revision() != before, "the phone's open page reloads the list"

        wake = (clock.now + timedelta(hours=1)).isoformat()
        response = await laptop.place(key, "snooze", snooze_until=wake, seen_sequence=row["last_sequence"])
        assert response.status == 200, await response.text()
        snoozed = await phone.listed(key)
        assert (snoozed["list_state"], snoozed["pinned"]) == ("snoozed", True)
        assert datetime.fromisoformat(snoozed["snoozed_until"]) == datetime.fromisoformat(wake)

        assert (await laptop.place(key, "dismiss", seen_sequence=row["last_sequence"])).status == 200
        assert (await phone.listed(key))["list_state"] == "dismissed"
        assert (await laptop.place(key, "restore")).status == 200
        assert (await laptop.place(key, "unpin")).status == 200
        restored = await phone.listed(key)
        assert (restored["pinned"], restored["list_state"]) == (False, None)


@pytest.mark.asyncio
async def test_a_snooze_wakes_at_its_time_and_opening_the_thread_clears_the_mark(tmp_path: Path, monkeypatch) -> None:
    """A5: the next live page after the wake time carries a new revision and the thread reads woke."""

    clock = _Clock()
    gateway = _gateway(tmp_path, monkeypatch, clock)
    app = InternalWebsiteInteractiveApp(gateway.config, gateway=gateway, bridge=SimpleNamespace())
    async with TestClient(TestServer(app.build_app())) as client:
        browser = await _Browser.sign_in(client)
        thread = await _thread_with_reply(client, browser)
        key = thread["session_key"]
        wake = (clock.now + timedelta(hours=1)).isoformat()
        await browser.place(key, "snooze", snooze_until=wake, seen_sequence=2)
        snoozed_revision = await browser.revision()

        clock.now += timedelta(minutes=59)
        assert await browser.revision() == snoozed_revision
        clock.now += timedelta(minutes=2)
        assert await browser.revision() != snoozed_revision, "open pages see the wake without a reload"
        woke = await browser.listed(key)
        assert (woke["list_state"], woke["snoozed_until"]) == ("woke", None)

        assert (await browser.place(key, "clear_woke")).status == 200
        assert (await browser.listed(key))["list_state"] is None


@pytest.mark.asyncio
async def test_opening_a_woke_thread_on_an_old_page_keeps_a_newer_snooze(tmp_path: Path, monkeypatch, caplog) -> None:
    """F1: the page's clear_woke clears only what is still woke by the gateway's own rule."""

    clock = _Clock()
    gateway = _gateway(tmp_path, monkeypatch, clock)
    app = InternalWebsiteInteractiveApp(gateway.config, gateway=gateway, bridge=SimpleNamespace())
    async with TestClient(TestServer(app.build_app())) as client:
        laptop = await _Browser.sign_in(client)
        phone = await _Browser.sign_in(client)
        key = (await _thread_with_reply(client, laptop))["session_key"]
        await laptop.place(key, "snooze", snooze_until=(clock.now + timedelta(hours=1)).isoformat(), seen_sequence=2)
        clock.now += timedelta(hours=2)
        assert (await laptop.listed(key))["list_state"] == "woke", "the laptop's page last saw it woke"

        # On the phone the person snoozes it again for a week; the laptop's page is behind.
        week = (clock.now + timedelta(days=7)).isoformat()
        assert (await phone.place(key, "snooze", snooze_until=week, seen_sequence=2)).status == 200
        caplog.set_level("INFO")
        response = await laptop.place(key, "clear_woke")
        assert response.status == 200
        row = await phone.listed(key)
        assert row["list_state"] == "snoozed"
        assert datetime.fromisoformat(row["snoozed_until"]) == datetime.fromisoformat(week)
        assert "outcome=unchanged" in caplog.text and "action=clear_woke" in caplog.text

        # A newer dismiss from the phone is kept the same way.
        assert (await phone.place(key, "dismiss", seen_sequence=2)).status == 200
        assert (await laptop.place(key, "clear_woke")).status == 200
        assert (await phone.listed(key))["list_state"] == "dismissed"

        # The menu's Restore is still unconditional.
        assert (await laptop.place(key, "restore")).status == 200
        assert (await phone.listed(key))["list_state"] is None


@pytest.mark.asyncio
async def test_the_persons_own_slash_command_does_not_wake_a_snooze(tmp_path: Path, monkeypatch) -> None:
    """F11: only the team's posts end a snooze early (owner's rule)."""

    clock = _Clock()
    gateway = _gateway(tmp_path, monkeypatch, clock)
    app = InternalWebsiteInteractiveApp(gateway.config, gateway=gateway, bridge=SimpleNamespace())
    async with TestClient(TestServer(app.build_app())) as client:
        browser = await _Browser.sign_in(client)
        thread = await _thread_with_reply(client, browser)
        key = thread["session_key"]
        await browser.place(key, "snooze", snooze_until=(clock.now + timedelta(days=1)).isoformat(), seen_sequence=2)
        response = await _send(client, thread, "/help", request_id="command")
        assert response.status == 200, await response.text()
        row = await browser.listed(key)
        assert row["last_sequence"] == 4, "the command and its reply were recorded"
        assert row["list_state"] == "snoozed"


def _last_rows(gateway: UserGateway, session_key: str) -> list:
    return gateway.transcript_repository.list_transcript_messages(
        owner_canonical_user_id=gateway.config.user.canonical_user_id,
        session_key=session_key,
        before_session_sequence=None,
        limit=10,
    )


async def _snoozed_with_running_request(client: TestClient, browser: _Browser, gateway: UserGateway, clock: _Clock) -> dict:
    """A snoozed thread whose second request still runs (its HTTP wait has ended)."""

    thread = await _thread_with_reply(client, browser)
    gateway.request_repository.record_request(
        correlation_id="corr_running",
        session_key=thread["session_key"],
        request_kind=REQUEST_KIND_INTERACTIVE,
        request_text="Clean up the backups",
        conversation_id=thread["conversation_id"],
        followup_to_task_id=None,
        active_task_id="task_root",
        run_state=RUN_STATE_RUNNING,
    )
    response = await browser.place(
        thread["session_key"], "snooze", snooze_until=(clock.now + timedelta(days=1)).isoformat(), seen_sequence=2
    )
    assert response.status == 200
    return thread


def _team_pause(gateway: UserGateway, task_id: str) -> MessageEnvelope:
    first = gateway.test_transport.protocol1_requests[0]  # type: ignore[attr-defined]
    work = first.body.get("work") or {}
    return MessageEnvelope(
        msg_content=TaskQuery(
            query_type=MessageMetaType.REQUEST,
            task_query_id="ask_1",
            parent_task_id=task_id,
            query="Delete the old backups too? Reply to continue.",
        ),
        msg_header=MessageHeader(from_agent_id="manager_agent_1", to_routing_path="team_steering_gateway", agent_signature=""),
        msg_meta=MessageMeta(
            msg_correlation_id="corr_running",
            conversation_id=work.get("conversation_id"),
            requester_type=RequesterType.USER_REQUESTER,
            is_response_requested=False,
            gateway_context=GatewayContext(
                delivery_ref=work.get("delivery_ref"),
                delivery_mode=work.get("delivery_mode") or "interactive",
            ),
        ),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("task_id", ["task_root", "task_other"])
async def test_a_team_pause_after_the_requests_wait_wakes_a_snooze(tmp_path: Path, monkeypatch, task_id: str) -> None:
    """C08: a pause the team posts outside the request's wait, for its task or another, never stays hidden."""

    clock = _Clock()
    gateway = _gateway(tmp_path, monkeypatch, clock)
    app = InternalWebsiteInteractiveApp(gateway.config, gateway=gateway, bridge=SimpleNamespace())
    async with TestClient(TestServer(app.build_app())) as client:
        browser = await _Browser.sign_in(client)
        key = (await _snoozed_with_running_request(client, browser, gateway, clock))["session_key"]
        await gateway.inbound_messages.handle(_team_pause(gateway, task_id))
        assert _last_rows(gateway, key)[-1].message_type == "task_query"
        row = await browser.listed(key)
        assert row["list_state"] == "woke" or row["needs_you"], row


@pytest.mark.asyncio
async def test_a_message_sent_while_a_request_runs_keeps_the_snooze(tmp_path: Path, monkeypatch) -> None:
    """F11: the acknowledgement of the person's own message is not the team posting."""

    clock = _Clock()
    gateway = _gateway(tmp_path, monkeypatch, clock)
    app = InternalWebsiteInteractiveApp(gateway.config, gateway=gateway, bridge=SimpleNamespace())
    async with TestClient(TestServer(app.build_app())) as client:
        browser = await _Browser.sign_in(client)
        thread = await _snoozed_with_running_request(client, browser, gateway, clock)
        response = await _send(client, thread, "Keep last week's backups", request_id="guidance")
        assert response.status == 200, await response.text()
        answer = _last_rows(gateway, thread["session_key"])[-1]
        assert (answer.message_type, answer.source_kind) == ("task_steering", TRANSCRIPT_SOURCE_GUIDANCE_ANSWER)
        assert (await browser.listed(thread["session_key"]))["list_state"] == "snoozed"


@pytest.mark.asyncio
async def test_the_teams_reply_after_an_answered_question_wakes_a_snooze(tmp_path: Path, monkeypatch) -> None:
    """C07: the team's next post after the person answers is written as a local response and still wakes."""

    chat = _Chat(tmp_path, channel="web")
    config = chat.config
    config.network.public_origin = "http://127.0.0.1"
    config.interactive_apps.internal_website.enabled = True
    config.interactive_apps.internal_website.web_chat_enabled = True
    config.interactive_apps.internal_website.web_chat_token_env_var = "WEB_CHAT_AUTH_TOKEN"
    monkeypatch.setenv("WEB_CHAT_AUTH_TOKEN", WEB_CHAT_TOKEN)
    app = InternalWebsiteInteractiveApp(config, gateway=chat.gateway, bridge=SimpleNamespace())
    async with TestClient(TestServer(app.build_app())) as client:
        browser = await _Browser.sign_in(client)
        key = (await browser.new_thread())["session_key"]
        chat.session = chat.store.get_session(key)
        chat.record_request("corr_report", "Summarize the sales report")
        await chat.lead_sends("corr_report", _question("task_report", REPORT_QUESTION))

        async def snooze_then_finish(envelope) -> None:
            # The person answered; on another device they snooze the thread until the team is done.
            row = await browser.listed(key)
            response = await browser.place(
                key,
                "snooze",
                snooze_until=(datetime.now(timezone.utc) + timedelta(days=1)).isoformat(),
                seen_sequence=row["last_sequence"],
            )
            assert response.status == 200, await response.text()
            assert (await browser.listed(key))["list_state"] == "snoozed"
            await chat.lead_sends(envelope.msg_meta.msg_correlation_id, _finished("task_report", "Here is the summary."))

        chat.lead.on_answer = snooze_then_finish
        response = await client.post(
            "/api/web-chat/chat",
            headers=browser.headers,
            json={"message": "The shared reports folder", "session_key": key, "client_request_id": "answer_1"},
        )
        assert response.status == 200, await response.text()
        last = _last_rows(chat.gateway, key)[-1]
        assert (last.role, last.content) == ("assistant", "Here is the summary.")
        assert (await browser.listed(key))["list_state"] == "woke"


@pytest.mark.asyncio
async def test_a_failed_thread_lookup_is_logged_with_the_thread_and_the_change(tmp_path: Path, monkeypatch, caplog) -> None:
    """C09: the first read of a placement request is inside the logged failure path too."""

    clock = _Clock()
    gateway = _gateway(tmp_path, monkeypatch, clock)
    app = InternalWebsiteInteractiveApp(gateway.config, gateway=gateway, bridge=SimpleNamespace())
    async with TestClient(TestServer(app.build_app())) as client:
        browser = await _Browser.sign_in(client)
        key = (await browser.new_thread())["session_key"]

        def broken(*args, **kwargs):
            raise RuntimeError("database is locked")

        monkeypatch.setattr(gateway.session_repository, "resolve_session_reference", broken)
        caplog.set_level("ERROR")
        assert (await browser.place(key, "dismiss", seen_sequence=0)).status == 500
    (record,) = [item for item in caplog.records if "event=web_chat_thread_placement outcome=error" in item.getMessage()]
    assert f"session_key={key}" in record.getMessage() and "action=dismiss" in record.getMessage()


@pytest.mark.asyncio
async def test_a_credential_form_leaves_needs_you_when_it_expires(tmp_path: Path, monkeypatch) -> None:
    """F10, C12: the sessions route and the live read follow the form's expiry with the gateway's clock."""

    clock = _Clock()
    gateway = _gateway(tmp_path, monkeypatch, clock)
    app = InternalWebsiteInteractiveApp(gateway.config, gateway=gateway, bridge=SimpleNamespace())
    async with TestClient(TestServer(app.build_app())) as client:
        browser = await _Browser.sign_in(client)
        thread = await _thread_with_reply(client, browser)
        key = thread["session_key"]
        owner = gateway.session_repository.get_session(key).owner_canonical_user_id
        gateway.state_store.credential_collection_repository.record_credential_collection(
            CredentialCollectionRecord(
                credential_request_id="form_1",
                broker_session_id="broker_1",
                person_id=owner,
                session_key=key,
                correlation_id="request_form",
                conversation_id=thread["conversation_id"],
                parent_task_id="task_1",
                service_name="portainer",
                credential_key="api_token",
                display_name="Portainer",
                flow="api_key",
                source=None,
                source_item_id=None,
                source_item_name=None,
                continue_task=True,
                expires_at_utc=(clock.now + timedelta(minutes=5)).isoformat(),
            )
        )
        assert (await browser.listed(key))["needs_you"] == "credential"
        waiting_revision = await browser.revision()

        clock.now += timedelta(minutes=10)
        assert await browser.revision() != waiting_revision, "open pages reload the list without a write"
        assert (await browser.listed(key))["needs_you"] is None


@pytest.mark.asyncio
async def test_a_storage_failure_is_logged_with_the_thread_and_the_change(tmp_path: Path, monkeypatch, caplog) -> None:
    """F14: a 500 from the placement route leaves a line naming the thread and the action."""

    clock = _Clock()
    gateway = _gateway(tmp_path, monkeypatch, clock)

    def broken(*args, **kwargs):
        raise RuntimeError("database is locked")

    monkeypatch.setattr(gateway.session_repository, "set_session_pinned", broken)
    app = InternalWebsiteInteractiveApp(gateway.config, gateway=gateway, bridge=SimpleNamespace())
    async with TestClient(TestServer(app.build_app())) as client:
        browser = await _Browser.sign_in(client)
        key = (await browser.new_thread())["session_key"]
        caplog.set_level("ERROR")
        response = await browser.place(key, "pin")
        assert response.status == 500
    (record,) = [item for item in caplog.records if "event=web_chat_thread_placement outcome=error" in item.getMessage()]
    assert f"session_key={key}" in record.getMessage() and "action=pin" in record.getMessage()
    assert record.exc_info and "database is locked" in str(record.exc_info[1])


@pytest.mark.asyncio
async def test_a_team_post_wakes_a_snooze_and_brings_back_a_dismissed_thread(tmp_path: Path, monkeypatch) -> None:
    """A5 and A6: a reply posted after the person set the thread aside brings it back."""

    clock = _Clock()
    gateway = _gateway(tmp_path, monkeypatch, clock)
    app = InternalWebsiteInteractiveApp(gateway.config, gateway=gateway, bridge=SimpleNamespace())
    async with TestClient(TestServer(app.build_app())) as client:
        browser = await _Browser.sign_in(client)
        snoozed = await _thread_with_reply(client, browser)
        dismissed = await browser.new_thread()
        assert (await _send(client, dismissed, "Draft the email", request_id="second")).status == 200

        await browser.place(snoozed["session_key"], "snooze", snooze_until=(clock.now + timedelta(days=7)).isoformat(), seen_sequence=2)
        await browser.place(dismissed["session_key"], "dismiss", seen_sequence=2)
        assert (await browser.listed(snoozed["session_key"]))["list_state"] == "snoozed"
        assert (await browser.listed(dismissed["session_key"]))["list_state"] == "dismissed"
        before = await browser.revision()

        # The person writes from another device; the team (the fake team lead) answers.
        assert (await _send(client, snoozed, "Any news?", request_id="third")).status == 200
        assert (await _send(client, dismissed, "One more thing", request_id="fourth")).status == 200
        assert (await browser.listed(snoozed["session_key"]))["list_state"] == "woke"
        returned = await browser.listed(dismissed["session_key"])
        assert returned["list_state"] is None and returned["last_message"]["text"] == "Done."
        assert await browser.revision() != before


@pytest.mark.asyncio
async def test_one_person_cannot_place_another_persons_thread(tmp_path: Path, monkeypatch) -> None:
    """A7: someone else's thread reads as not found, whatever the payload holds."""

    clock = _Clock()
    gateway = _gateway(tmp_path, monkeypatch, clock)
    gateway.session_repository.create_session(
        session_key=OTHER_THREAD,
        conversation_id="conv_other",
        manager_agent_id="manager_agent_1",
        channel_name="website",
        user_id=OTHER_PERSON,
        chat_id="web-chat",
        owner_canonical_user_id=OTHER_PERSON,
    )
    app = InternalWebsiteInteractiveApp(gateway.config, gateway=gateway, bridge=SimpleNamespace())
    async with TestClient(TestServer(app.build_app())) as client:
        browser = await _Browser.sign_in(client)
        wake = (clock.now + timedelta(hours=1)).isoformat()
        for action, fields in (
            ("pin", {}),
            ("snooze", {"snooze_until": wake, "seen_sequence": 0}),
            ("snooze", {"snooze_until": "not a time"}),
            ("dismiss", {"seen_sequence": 0}),
            ("restore", {}),
            ("clear_woke", {}),
        ):
            response = await browser.place(OTHER_THREAD, action, **fields)
            assert response.status == 404, (action, await response.text())
        client.session.cookie_jar.clear()
        unsigned = await client.patch(f"/api/web-chat/sessions/{OTHER_THREAD}", json={"thread_action": "pin"})
        assert unsigned.status == 401
    (record,) = [
        thread
        for thread in gateway.session_repository.list_web_chat_threads(
            owner_canonical_user_id=OTHER_PERSON, channel_name="website", chat_id="web-chat", limit=10
        )
    ]
    assert (record.pinned, record.hidden_as, record.hidden_until) == (False, None, None)


@pytest.mark.asyncio
async def test_bad_placement_requests_are_refused_with_a_reason(tmp_path: Path, monkeypatch) -> None:
    clock = _Clock()
    gateway = _gateway(tmp_path, monkeypatch, clock)
    app = InternalWebsiteInteractiveApp(gateway.config, gateway=gateway, bridge=SimpleNamespace())
    async with TestClient(TestServer(app.build_app())) as client:
        browser = await _Browser.sign_in(client)
        key = (await browser.new_thread())["session_key"]
        past = (clock.now - timedelta(minutes=1)).isoformat()
        cases = (
            ({"thread_action": "archive"}, "thread_action must be"),
            ({"thread_action": "snooze", "snooze_until": past, "seen_sequence": 0}, "in the future"),
            ({"thread_action": "snooze", "seen_sequence": 0}, "Choose a date and time"),
            ({"thread_action": "dismiss"}, "Reload the chat"),
            ({"thread_action": "dismiss", "seen_sequence": 2**64}, "Reload the chat"),
            ({"thread_action": "pin", "session_alias": "Both"}, "one thing about a thread at a time"),
            ({"thread_action": "pin", "parallel_thread": True}, "one thing about a thread at a time"),
        )
        for body, reason in cases:
            response = await client.patch(f"/api/web-chat/sessions/{key}", headers=browser.headers, json=body)
            assert response.status == 400, body
            assert reason in await response.text(), body
        row = await browser.listed(key)
        assert (row["pinned"], row["list_state"], row["session_alias"]) == (False, None, None)


@pytest.mark.asyncio
async def test_the_history_route_counts_turns_only_when_asked(tmp_path: Path, monkeypatch) -> None:
    clock = _Clock()
    gateway = _gateway(tmp_path, monkeypatch, clock)
    app = InternalWebsiteInteractiveApp(gateway.config, gateway=gateway, bridge=SimpleNamespace())
    async with TestClient(TestServer(app.build_app())) as client:
        browser = await _Browser.sign_in(client)
        thread = await _thread_with_reply(client, browser)
        url = f"/api/web-chat/sessions/{thread['session_key']}/messages"
        counted = await (await client.get(url + "?limit=12&turn_count=1", headers=browser.headers)).json()
        assert counted["turn_count"] == 2 and len(counted["messages"]) == 2
        plain = await (await client.get(url + "?limit=12", headers=browser.headers)).json()
        assert "turn_count" not in plain
        missing = await client.get(f"/api/web-chat/sessions/{OTHER_THREAD}/messages?turn_count=1", headers=browser.headers)
        assert missing.status == 404


@pytest.mark.asyncio
async def test_waiting_approval_shows_in_sessions_and_updates_events_revision(
    tmp_path: Path, monkeypatch
) -> None:
    """A1: gateway wires waiting approvals into /api/web-chat/sessions and /api/web-chat/events revision."""

    from custom_messages.contracts.access_v2 import (
        AccessLevel,
        AccessRequestStatus,
        AccessRequestV1,
        SubjectKind,
        SubjectRefV1,
        TargetKind,
        TargetRefV1,
    )

    clock = _Clock()
    gateway = _gateway(tmp_path, monkeypatch, clock)
    gateway.access_inbox._settings = gateway.access_inbox._settings.__class__(
        **{**gateway.access_inbox._settings.__dict__, "authorization_enabled": True}
    )
    owner_id = gateway.config.user.canonical_user_id
    monkeypatch.setattr(
        gateway.access_inbox,
        "person",
        lambda pid: SimpleNamespace(person_id=pid, team_id=gateway.config.manager.team_id, roles=("owner",))
        if pid == owner_id
        else None,
    )
    monkeypatch.setattr(gateway.access_inbox, "_can_decide", lambda _reqs, person, _req: person.person_id == owner_id)

    app = InternalWebsiteInteractiveApp(gateway.config, gateway=gateway, bridge=SimpleNamespace())
    async with TestClient(TestServer(app.build_app())) as client:
        browser = await _Browser.sign_in(client)
        thread = await browser.new_thread()
        key = thread["session_key"]
        conv_id = thread["conversation_id"]
        rev_before = await browser.revision()
        assert (await browser.listed(key))["needs_you"] is None

        req = AccessRequestV1(
            request_id="req_http_approval",
            team_id=gateway.config.manager.team_id,
            requester_agent_id="agent_lead_1",
            requester_agent_type=gateway.config.manager.named_agent_type,
            person_id=owner_id,
            subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=gateway.config.manager.named_agent_type),
            target=TargetRefV1(kind=TargetKind.TOOL, id="fn:schedules"),
            level=AccessLevel.WRITE,
            reason="Need schedule access",
            conversation_id=conv_id,
            status=AccessRequestStatus.WAITING,
            created_at_utc=clock.now,
        )
        store = gateway.access_inbox._source.store()
        store.create_request(req)

        rev_waiting = await browser.revision()
        assert rev_waiting != rev_before
        row = await browser.listed(key)
        assert row["needs_you"] == "approval"
        assert row["needs_you_agent_type"] == gateway.config.manager.named_agent_type
        assert row["needs_you_agent_lead"] is True

        decided = req.model_copy(update={"status": AccessRequestStatus.GRANTED, "decided_at_utc": clock.now})
        assert store.finish_request(decided).status is AccessRequestStatus.GRANTED
        assert (await browser.listed(key))["needs_you"] is None
        assert await browser.revision() == rev_before
