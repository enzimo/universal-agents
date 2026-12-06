"""Tool setup pages a task asks for (``ToolSetupRequestV1``), through the real gateway.

The fake broker mirrors the secure broker's account link and sign-in routes
(``tests/test_gateway_account_links.py``); the gateway talks to it through the
real ``HttpGatewaySecureBroker`` and stores its waits in real SQLite. Covered:

- each kind opens the right page for the person the task works for, in the
  person's chat, and the task gets one ``ToolSetupResultV1``: a completed
  sign-in (with the account name), a completed account link, a declined form,
  an expired page;
- re-offers: an expired page may be offered again, and the fourth page of a
  kind for a tool in one task is refused; after the person closed a page,
  nothing more is offered for that tool in the task;
- the team's sign-in app is an administrator's step: refused with a plain
  explanation for a member, opened for an administrator;
- the person finishing the same setup with ``/link`` or ``/auth ...
  team_client`` ends the task's wait (exactly one result);
- after a gateway restart, a wait nobody watches is reported;
- an approved proposal's account link forms are watched until they end.
"""

from __future__ import annotations

import asyncio
from datetime import timedelta
from types import SimpleNamespace

import pytest
import pytest_asyncio

from assistant_gateway import gateway as gateway_module
from assistant_gateway.application.broker_session_watch import (
    WATCH_FINISHED,
    BrokerSessionOutcome,
)
from assistant_gateway.application.interactive_commands import GatewayCommandRequest
from assistant_gateway.domain.message_types import (
    TOOL_SETUP_MESSAGE_TYPE,
    TOOL_SETUP_UNAVAILABLE_MESSAGE_TYPE,
)
from assistant_gateway.domain.request_state import ToolSetupRecord
from assistant_gateway.gateway import UserGateway
from custom_messages.contracts.credentials_v1 import ToolSetupRequestV1, ToolSetupResultV1
from custom_messages.contracts.envelope_v1 import MessageEnvelope
from custom_messages.contracts.routing_v1 import GatewayContext, MessageHeader, MessageMeta
from custom_messages.wire.frame import idempotency_key as wire_idempotency_key
from tests.protocol1_work_support import (
    attach_gateway_protocol1_work,
    decode_captured_tool_setup_result,
)
from tests.test_gateway_account_links import (  # noqa: F401 - pytest fixtures
    BROKER_TOKEN,
    PUBLIC_BROKER_BASE,
    _member,
    _waiting_task,
    fake_broker,
    linked_gateway,
)

TASK = "task_link"


@pytest.fixture
def setup_gateway(linked_gateway):  # noqa: F811 - the imported pytest fixture
    """A gateway, the fake broker and the manager transport (``linked_gateway``)."""

    return linked_gateway


CHAT_REQUEST = "correlation_link"
SESSION = "session_link"


def _setup_envelope(
    gateway: UserGateway,
    *,
    tool_id: str = "http:portainer",
    kind: str = "account_link",
    owner: str = "person",
    setup_request_id: str = "tool_setup_req_test",
    reason: str = "To list your containers, I need to know which account Portainer should use.",
) -> MessageEnvelope:
    return MessageEnvelope(
        msg_content=ToolSetupRequestV1(
            setup_request_id=setup_request_id,
            parent_task_id=TASK,
            tool_id=tool_id,
            kind=kind,
            owner=owner,
            reason=reason,
        ),
        msg_meta=MessageMeta(
            msg_correlation_id=CHAT_REQUEST,
            conversation_id="conversation_link",
            gateway_context=GatewayContext(session_key=SESSION),
        ),
        msg_header=MessageHeader(
            from_agent_id=gateway.config.manager.manager_agent_id,
            to_routing_path=gateway.config.manager.response_queue_name,
            agent_signature="",
        ),
    )


async def _request_setup(gateway: UserGateway, **fields):
    """Deliver the task's request to the chat waiting for the task's reply."""

    envelope = _setup_envelope(gateway, **fields)
    async with gateway._manager_client.response_channel(CHAT_REQUEST):
        await gateway._manager_client.handle_response(envelope)
        return await gateway._response_coordinator.await_terminal_response(
            correlation_id=CHAT_REQUEST, session_key=SESSION, query_handler=None
        )


async def _results(transport, count: int = 1, *, timeout: float = 5.0) -> list[ToolSetupResultV1]:
    harness = transport._p1_test_harness

    async def wait() -> list[ToolSetupResultV1]:
        while len(harness.js.tool_setup_results()) < count:
            await asyncio.sleep(0.01)
        assert transport.durable == []
        return [decode_captured_tool_setup_result(frame) for frame in harness.js.tool_setup_results()]

    return await asyncio.wait_for(wait(), timeout=timeout)


def _setups(gateway: UserGateway):
    return gateway.state_store.tool_setup_repository


def _known(gateway: UserGateway, person_id: str, tool_id: str):
    return gateway.access_inbox.setup_states().get(gateway.config.manager.team_id, person_id, tool_id)


async def _settle(gateway: UserGateway) -> None:
    """Wait until every page watch the setups started has ended."""

    for _ in range(500):
        if gateway._credential_workflow.tool_setups.pending_count == 0:
            return
        await asyncio.sleep(0.01)
    raise AssertionError("a tool setup page watch did not end")


# Opening pages and reporting how they ended --------------------------------------------


@pytest.mark.asyncio
async def test_account_link_page_opens_for_the_task_person_and_reports_the_link(setup_gateway) -> None:
    gateway, broker, transport = setup_gateway
    owner = gateway.config.user.canonical_user_id
    _waiting_task(gateway, owner=owner)

    response = await _request_setup(gateway)

    [request] = broker.requests
    assert (request["tool_id"], request["owner_kind"], request["person_id"]) == ("http:portainer", "person", owner)
    form_url = f"{PUBLIC_BROKER_BASE}/account-link/link_session_1"
    assert response.message_type == TOOL_SETUP_MESSAGE_TYPE
    assert response.text.startswith(
        "To list your containers, I need to know which account Portainer should use. "
        "Open *Choose your account for Portainer*:"
    )
    assert form_url in response.text
    # Channels without cards (Telegram, Signal and the rest) get the full page's link, never the card view (A9).
    assert "view=card" not in response.text
    assert form_url not in (response.transcript_text or "")
    action = response.transient_action
    assert action is not None and action.kind == "tool_setup"
    assert action.label == "Choose your account for Portainer" and action.url == form_url
    assert action.broker_page
    assert "Linking an account gives nobody access by itself." in action.description
    assert gateway.state_store.get_request(CHAT_REQUEST).status == "waiting_for_credential"
    [waiting] = _setups(gateway).list_tool_setups(status="waiting")
    assert (waiting.parent_task_id, waiting.person_id, waiting.kind) == (TASK, owner, "account_link")
    assert transport.durable == []  # The task keeps waiting for the person.

    broker.complete("link_session_1", link_id="account_link_portainer")
    [result] = await _results(transport)

    assert (result.status, result.source, result.attempt) == ("completed", "task_request", 1)
    assert (result.tool_id, result.kind, result.owner) == ("http:portainer", "account_link", "person")
    assert result.link_id == "account_link_portainer"
    assert result.message == "The account link for Portainer is done."
    assert transport.durable == []
    captured = transport._p1_test_harness.js.tool_setup_results()[-1]
    assert captured.frame["audience"]["id"] == gateway.config.manager.manager_agent_id
    assert captured.idempotency_key == wire_idempotency_key(
        "tool.setup.result", "tool_setup_req_test", gateway.config.manager.manager_agent_id
    )
    record = gateway.state_store.get_request(CHAT_REQUEST)
    assert (record.request_kind, record.followup_to_task_id) == ("tool_setup_result", TASK)
    assert _setups(gateway).get_tool_setup("tool_setup_req_test").status == "completed"
    # The person's last known state for the tool (access_control.tool_setup_states).
    state = _known(gateway, owner, "http:portainer")
    assert (state.state.value, state.how, state.source) == ("ready", "own_link", "setup_page")


@pytest.mark.asyncio
async def test_sign_in_page_opens_and_reports_the_account_signed_in_with(setup_gateway) -> None:
    gateway, broker, transport = setup_gateway
    owner = gateway.config.user.canonical_user_id
    _waiting_task(gateway, owner=owner)

    response = await _request_setup(
        gateway, tool_id="cli:x", kind="sign_in", reason="To post for you on X, I need you to sign in once."
    )

    assert broker.requests == []
    [(provider, body)] = broker.sign_ins
    assert (provider, body["method"]) == ("x", "web")
    assert body["context"] == {
        "canonical_user_id": owner,
        "team_id": gateway.config.manager.team_id,
        "principal_type": "user",
    }
    assert response.transient_action.label == "Sign in to X"
    assert response.transient_action.url == f"{PUBLIC_BROKER_BASE}/auth/x/v1.signed_session"
    assert response.transient_action.broker_page, "Web Chat shows the sign-in inside the card"
    assert "never to the agent" in response.transient_action.description

    broker.sign_in_status["x"] = {"status": "success", "username": "exampleuser"}
    [result] = await _results(transport)

    assert (result.status, result.kind, result.account_label) == ("completed", "sign_in", "exampleuser")
    assert result.message == "The X sign-in is done (account exampleuser)."


@pytest.mark.asyncio
async def test_a_declined_form_stops_further_pages_for_that_tool(setup_gateway) -> None:
    gateway, broker, transport = setup_gateway
    _waiting_task(gateway, owner=gateway.config.user.canonical_user_id)
    await _request_setup(gateway)

    broker.decline("link_session_1")
    [declined] = await _results(transport)
    assert declined.status == "declined"
    assert declined.message == "The form for the account link for Portainer was closed without linking anything."

    refused = await _request_setup(gateway, setup_request_id="tool_setup_req_again")

    assert len(broker.requests) == 1, "no second form opens"
    assert refused.message_type == TOOL_SETUP_UNAVAILABLE_MESSAGE_TYPE
    assert "/link http:portainer" in refused.text
    _, again = await _results(transport, 2)
    assert (again.status, again.reason_code) == ("unavailable", "tool_setup_declined_before")


@pytest.mark.asyncio
async def test_expired_pages_may_be_offered_three_times_and_the_fourth_is_refused(setup_gateway) -> None:
    gateway, broker, transport = setup_gateway
    _waiting_task(gateway, owner=gateway.config.user.canonical_user_id)
    broker.sign_in_expires_in = -timedelta(minutes=2)  # every page is already past its time

    for attempt in (1, 2, 3):
        response = await _request_setup(
            gateway, tool_id="cli:github", kind="sign_in", setup_request_id=f"tool_setup_req_{attempt}"
        )
        assert response.transient_action is not None
        results = await _results(transport, attempt)
        assert (results[-1].status, results[-1].attempt) == ("expired", attempt)
        assert results[-1].message == "The page for the GitHub sign-in expired before it was finished."

    refused = await _request_setup(gateway, tool_id="cli:github", kind="sign_in", setup_request_id="tool_setup_req_4")

    assert len(broker.sign_ins) == 3, "no fourth page opens"
    assert refused.transient_action is None
    assert "already offered 3 times" in refused.text
    fourth = (await _results(transport, 4))[-1]
    assert (fourth.status, fourth.reason_code, fourth.attempt) == ("unavailable", "tool_setup_offer_limit", 3)


@pytest.mark.asyncio
async def test_the_team_sign_in_app_is_explained_to_a_member(setup_gateway) -> None:
    gateway, broker, transport = setup_gateway
    member = _member(gateway)
    _waiting_task(gateway, owner=member)

    refused = await _request_setup(
        gateway, tool_id="cli:google", kind="team_sign_in_app", owner="team", setup_request_id="tool_setup_req_member"
    )

    assert broker.sign_ins == [], "nothing opens for a member"
    assert refused.text == (
        "Setting up the team's Google sign-in app is an administrator's step. "
        "A team administrator or owner can do it with /auth google team_client."
    )
    [result] = await _results(transport)
    assert (result.status, result.needs_administrator, result.reason_code) == (
        "unavailable",
        True,
        "tool_setup_admin_required",
    )


@pytest.mark.asyncio
async def test_the_team_sign_in_app_page_opens_for_an_administrator(setup_gateway) -> None:
    gateway, broker, transport = setup_gateway
    # The owner is an administrator: the page opens with their roles for the broker to check.
    _waiting_task(gateway, owner=gateway.config.user.canonical_user_id)

    opened = await _request_setup(
        gateway, tool_id="cli:google", kind="team_sign_in_app", owner="team", setup_request_id="tool_setup_req_admin"
    )
    [(provider, body)] = broker.sign_ins
    assert (provider, body["method"]) == ("google", "team_client")
    assert "admin" in body["context"]["person_roles"]
    assert opened.transient_action.label == "Set up the team's Google sign-in app"
    broker.sign_in_status["google"] = {"status": "success"}
    [done] = await _results(transport)
    assert (done.status, done.kind, done.owner) == ("completed", "team_sign_in_app", "team")
    assert done.message == "The team's Google sign-in app is done."


@pytest.mark.asyncio
async def test_a_created_link_for_another_tool_is_never_reported_as_linked(setup_gateway) -> None:
    gateway, broker, transport = setup_gateway
    _waiting_task(gateway, owner=gateway.config.user.canonical_user_id)
    await _request_setup(gateway)

    broker.sessions["link_session_1"]["request"]["tool_id"] = "http:grafana"
    broker.complete("link_session_1")
    [result] = await _results(transport)

    assert (result.status, result.reason_code, result.link_id) == ("unavailable", "tool_setup_link_mismatch", None)


# The person finishing the setup on their own ------------------------------------------


@pytest.mark.asyncio
async def test_the_persons_own_link_ends_the_tasks_wait_once(setup_gateway) -> None:
    gateway, broker, transport = setup_gateway
    owner = gateway.config.user.canonical_user_id
    _waiting_task(gateway, owner=owner)
    gateway._credential_workflow.link_results._poll_interval_seconds = 0.01
    gateway._credential_workflow.tool_setups.guide = _Guide()
    await _request_setup(gateway)

    # The person runs /link themselves in the same chat and finishes that form.
    reply = await gateway.command_application.execute(
        GatewayCommandRequest(
            raw_text="/link http:portainer",
            current_session_key=SESSION,
            channel_name="cli",
            user_id=owner,
            chat_id=f"cli:{gateway.config.instance_name}",
            canonical_user_id=owner,
            correlation_id="corr_person_link",
        )
    )
    assert reply.transient_action is not None
    broker.complete("link_session_2", link_id="account_link_from_command")
    [result] = await _results(transport)

    assert (result.status, result.source, result.setup_request_id) == ("completed", "person_action", "tool_setup_req_test")
    state = _known(gateway, owner, "http:portainer")
    assert (state.state.value, state.how, state.source) == ("ready", "own_link", "person_action")
    assert result.message == "The person finished the account link for Portainer on their own."
    # The task's own form expires later; the task already has its one result.
    broker.refuse("link_session_1", error="expired", reason_code="account_link_session_expired")
    await _settle(gateway)
    assert len(await _results(transport)) == 1


# Recovery after a gateway restart -------------------------------------------------------


# An approved proposal's account link forms ----------------------------------------------


# Steps done outside Universal Agents (set_up_tools external steps) ----------------------


class _Guide:
    """The catalog's words for one external step, and the task's workflow page."""

    def external_step(self, tool_id: str, step_id: str):
        from custom_messages.contracts.tool_setup_spec_v1 import ExternalSetupStepV1

        if (tool_id, step_id) != ("http:gitea", "create_token"):
            return None
        return "Gitea", ExternalSetupStepV1(
            step_id="create_token",
            title="Create a Gitea token",
            instructions="In Gitea, open Settings, then Applications, and generate a token that can read repositories.",
            url="https://gitea.example.com/user/settings/applications",
        )

    def display_name(self, tool_id: str):
        return {"http:gitea": "Gitea", "http:portainer": "Portainer"}.get(tool_id)

    def workflow_url(self, task_id: str):
        return "/workflows/access_flow_gitea" if task_id == TASK else None


STEP = "Create a Gitea token"


async def _request_external_step(gateway: UserGateway, step_id: str = "create_token"):
    envelope = _setup_envelope(gateway, tool_id="http:gitea", kind="account_link", reason="To list your Gitea repos.")
    envelope.msg_content = ToolSetupRequestV1(
        setup_request_id="tool_setup_req_step", parent_task_id=TASK, tool_id="http:gitea", kind="external_step",
        owner="person", step_id=step_id, reason="Create a Gitea token so I can list your Gitea repos.",
    )
    async with gateway._manager_client.response_channel(CHAT_REQUEST):
        await gateway._manager_client.handle_response(envelope)
        return await gateway._response_coordinator.await_terminal_response(
            correlation_id=CHAT_REQUEST, session_key=SESSION, query_handler=None
        )


# What chat history keeps for each page (incident 2026-11-14) ----------------------------

WEB_SESSION = "session_web_setup"
WEB_REQUEST = "correlation_web_setup"
WEB_CONVERSATION = "conversation_web_setup"
REASON = "Needed so I can compare the two accounts you named."


def _web_chat_waiting_task(gateway: UserGateway, *, owner: str) -> None:
    """A Web Chat request whose task already waits, so a later page opens through the handoff."""

    gateway.state_store.create_session(
        session_key=WEB_SESSION, conversation_id=WEB_CONVERSATION,
        manager_agent_id=gateway.config.manager.manager_agent_id, channel_name="website", user_id=owner,
        chat_id="web-chat", owner_canonical_user_id=owner,
    )
    gateway.state_store.record_request(
        correlation_id=WEB_REQUEST, session_key=WEB_SESSION, request_kind="interactive",
        request_text="compare my accounts", conversation_id=WEB_CONVERSATION, followup_to_task_id=None,
        status="waiting_for_permission", owner_canonical_user_id=owner,
    )
    gateway.state_store.update_request_coordination(WEB_REQUEST, status="waiting_for_permission", active_task_id=TASK)


def _page_request(setup_request_id: str, *, tool_id: str, kind: str, owner: str) -> ToolSetupRequestV1:
    return ToolSetupRequestV1(
        setup_request_id=setup_request_id, parent_task_id=TASK, tool_id=tool_id, kind=kind, owner=owner,
        step_id="create_token" if kind == "external_step" else None, reason=REASON,
    )


# Closing the card when a page ends (live run, 2026-09-28) ---------------------------------


@pytest_asyncio.fixture
async def chat_setup_gateway(tmp_path, fake_broker):  # noqa: F811 - the imported pytest fixture
    """A gateway whose chat messages are captured (the posts that close setup cards)."""

    from dataclasses import replace

    from assistant_gateway.store import GatewayStateStore
    from tests.test_gateway_phase1 import _build_test_config, _CaptureGatewayManagerTransport

    broker, client = fake_broker
    events: list = []
    transport = _CaptureGatewayManagerTransport()
    gateway = UserGateway(
        _build_test_config(tmp_path),
        output_sink=None,
        event_sink=events.append,
        state_store=GatewayStateStore(str(tmp_path / "gateway.db")),
        secure_broker=client,
    )
    transport._p1_test_harness = attach_gateway_protocol1_work(gateway)
    gateway._credential_workflow._settings = replace(gateway._credential_workflow._settings, poll_interval_seconds=0.01)
    gateway._credential_workflow.link_results._poll_interval_seconds = 0.01
    _waiting_task(gateway, owner=gateway.config.user.canonical_user_id)
    yield gateway, broker, transport, events
    await gateway._credential_workflow.close()


def _closings(events: list) -> list:
    from assistant_gateway.domain.message_types import TOOL_SETUP_RESULT_MESSAGE_TYPE

    return [event for event in events if event.message_type == TOOL_SETUP_RESULT_MESSAGE_TYPE]


def _waiting_record(
    gateway: UserGateway,
    tool_id: str,
    kind: str,
    owner: str,
    setup_request_id: str = "tool_setup_req_old",
    created_at: str = "2026-09-28T08:00:00+00:00",
) -> None:
    _setups(gateway).record_tool_setup(
        ToolSetupRecord(
            setup_request_id=setup_request_id, parent_task_id=TASK, person_id=gateway.config.user.canonical_user_id,
            tool_id=tool_id, kind=kind, owner_kind=owner, session_key=SESSION,
            correlation_id=CHAT_REQUEST, conversation_id="conversation_link", status="waiting",
            created_at=created_at,
        )
    )


# Each broker page kind: the tool, its kind and owner, and the page in words (sign-in names, catalog names).
PAGE_KINDS = [
    ("cli:github", "sign_in", "person", "the GitHub sign-in"),
    ("cli:google", "team_sign_in_app", "team", "the team's Google sign-in app"),
    ("http:portainer", "account_link", "person", "the account link for Portainer"),
]


# The words for each page and each way it ends (the 2026-11-14 Mark Done line) ------------


def _link_result(**result) -> BrokerSessionOutcome:
    return BrokerSessionOutcome(WATCH_FINISHED, {"result": result})


_CREATED = {"status": "account_link_created", "link_id": "account_link_1", "owner_kind": "person"}


# Results kept while no team lead can be reached (review of the 2026-11-14 incident fixes) ---


class _FlakyTransport:
    """The gateway's manager transport whose next ``failures`` durable publishes raise, as when NATS is down."""

    def __init__(self, failures: int = 0) -> None:
        self.failures = failures
        self.durable: list[tuple[MessageEnvelope, str]] = []
        # Every durable publish tried, sent or not: (queue, NATS message id).
        self.attempts: list[tuple[str, str | None]] = []
        self.operational: list[tuple[MessageEnvelope, str]] = []
        self.release: asyncio.Event | None = None
        self.entered = asyncio.Event()

    async def publish_durable(self, envelope: MessageEnvelope, *, routing_key: str) -> None:
        self.entered.set()
        self.attempts.append((routing_key, envelope.msg_header.idempotency_key))
        if self.release is not None:
            await self.release.wait()
        if self.failures:
            self.failures -= 1
            raise ConnectionError("nats: connection closed")
        self.durable.append((envelope, routing_key))


@pytest_asyncio.fixture
async def flaky_gateway(tmp_path, fake_broker):  # noqa: F811 - the imported pytest fixture
    """A gateway whose manager transport can fail, and whose kept results are retried quickly."""

    from dataclasses import replace

    from assistant_gateway.application import tool_setup as tool_setup_module
    from assistant_gateway.store import GatewayStateStore
    from tests.test_gateway_phase1 import _build_test_config

    _broker, client = fake_broker
    events: list = []
    transport = _FlakyTransport()
    gateway = UserGateway(
        _build_test_config(tmp_path),
        output_sink=None,
        event_sink=events.append,
        state_store=GatewayStateStore(str(tmp_path / "gateway.db")),
        secure_broker=client,
    )
    harness = attach_gateway_protocol1_work(gateway)
    real_publish = harness.js.publish

    async def flaky_p1_publish(subject: str, payload: bytes, *, headers=None, timeout=None):
        import json

        parsed = json.loads(bytes(payload).decode("utf-8"))
        hdrs = {str(k): str(v) for k, v in (headers or {}).items()}
        if parsed.get("kind") == "tool.setup.result":
            transport.entered.set()
            transport.attempts.append((str(parsed["audience"]["id"]), hdrs.get("Nats-Msg-Id")))
            if transport.release is not None:
                await transport.release.wait()
            if transport.failures:
                transport.failures -= 1
                raise ConnectionError("nats: connection closed")
        return await real_publish(subject, payload, headers=headers, timeout=timeout)

    harness.js.publish = flaky_p1_publish  # type: ignore[method-assign]
    transport._p1_test_harness = harness
    gateway._credential_workflow._settings = replace(gateway._credential_workflow._settings, poll_interval_seconds=0.01)
    original_retry = tool_setup_module.SECURE_RESULT_RETRY_MIN_SECONDS
    tool_setup_module.SECURE_RESULT_RETRY_MIN_SECONDS = 0.01
    _waiting_task(gateway, owner=gateway.config.user.canonical_user_id)
    yield gateway, transport, events
    tool_setup_module.SECURE_RESULT_RETRY_MIN_SECONDS = original_retry
    await gateway._credential_workflow.close()


def _setup_results(transport) -> list[tuple[ToolSetupResultV1, str, str]]:
    """Each protocol 1 tool.setup.result sent: the result, target lead, and Nats-Msg-Id."""

    assert getattr(transport, "durable", []) == []
    return [
        (
            decode_captured_tool_setup_result(frame),
            str(frame.frame["audience"]["id"]),
            str(frame.idempotency_key or ""),
        )
        for frame in transport._p1_test_harness.js.tool_setup_results()
    ]


def _kept_lines(caplog) -> list[str]:
    return [record.getMessage() for record in caplog.records if "event=gateway_tool_setup_result_kept" in record.getMessage()]


async def _until(condition, *, timeout: float = 5.0) -> None:
    async def wait() -> None:
        while not condition():
            await asyncio.sleep(0.01)

    await asyncio.wait_for(wait(), timeout=timeout)


@pytest.mark.asyncio
async def test_a_page_ending_without_a_team_lead_keeps_its_result_for_the_next_start(
    chat_setup_gateway, tmp_path, caplog
) -> None:
    from assistant_gateway.store import GatewayStateStore
    from tests.test_gateway_phase1 import _CaptureGatewayManagerTransport

    gateway, _broker, transport, events = chat_setup_gateway
    _waiting_record(gateway, "cli:github", "sign_in", "person")
    await gateway._manager_client.mark_manager_unavailable(reason="the team lead restarted")

    with caplog.at_level("INFO"):
        assert await gateway._credential_workflow.tool_setups.recover_unwatched() == 1

    assert _setup_results(transport) == []
    assert _setups(gateway).get_tool_setup("tool_setup_req_old").result_state == "unsent"
    [kept] = _kept_lines(caplog)
    assert (
        "setup_request_id=tool_setup_req_old task_id=task_link tool_id=cli:github kind=sign_in "
        "status=unavailable reason=no_route"
    ) in kept
    assert "event=gateway_secure_result_not_sent reason=no_route" in caplog.text
    assert gateway.state_store.get_request(CHAT_REQUEST).status == "pending", "the chat request is left as it was"
    assert [closing.correlation_id for closing in _closings(events)] == ["tool_setup_req_old"], "the card still closes"

    # The gateway restarts on the same store and finds the team lead.
    after_restart = _CaptureGatewayManagerTransport()
    restarted = UserGateway(
        gateway.config,
        output_sink=None,
        state_store=GatewayStateStore(str(tmp_path / "gateway.db")),
    )
    after_restart._p1_test_harness = attach_gateway_protocol1_work(restarted)
    # This gateway has no team view, so it uses its saved route as it is and sends the kept results at start
    # (resend_kept_results_at_start); with a team view the lead follower sends them once the records name the
    # lead (tests/test_gateway_team_view.py).
    lead = "manager_after_restart"
    restarted._manager_client._manager_id = lead
    start_config = SimpleNamespace(
        instance_root=gateway.config.instance_root,
        manager=gateway.config.manager,
        authorization=SimpleNamespace(enabled=False),
    )
    tasks = gateway_module._access_maintenance_tasks(
        start_config,
        access_inbox=restarted.access_inbox,
        broker=restarted._secure_broker,
        tool_setups=restarted._credential_workflow.tool_setups,
        credential_workflow=restarted._credential_workflow,
        status_page=restarted.application.status,
        stop_event=asyncio.Event(),
        # No team view: the saved route is used as it is (UserGateway.connect).
        resend_kept_results_at_start=True,
    )
    resend = next(task for task in tasks if task.get_name() == "gateway_tool_setup_resend")
    try:
        assert (await resend).sent == 1
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    [(result, queue, message_id)] = _setup_results(after_restart)
    assert (result.setup_request_id, result.reason_code) == ("tool_setup_req_old", "tool_setup_page_not_watched")
    assert (queue, message_id) == (lead, wire_idempotency_key("tool.setup.result", "tool_setup_req_old", lead))
    assert result.broker_session_id is None
    sent = restarted.state_store.tool_setup_repository.get_tool_setup("tool_setup_req_old")
    assert (sent.result_state, sent.result_json) == ("sent", None), "the kept copy goes once it is sent"
    assert (await restarted._credential_workflow.tool_setups.resend_kept_results()).sent == 0
    assert len(_setup_results(after_restart)) == 1, "sent once"
    await restarted._credential_workflow.close()


@pytest.mark.asyncio
async def test_a_gateway_without_a_team_view_sends_kept_results_at_its_full_start(tmp_path) -> None:
    """Review EVD-02: a gateway without a team view (no message host) uses its saved route as it is, so its own
    start, with its start services, still sends a kept result once to that route; the records rule for a gateway
    with a team view (GatewayManagerClient.lead_from_records) does not apply to it."""

    from unittest.mock import AsyncMock

    from assistant_gateway.store import GatewayStateStore
    from tests.test_gateway_phase1 import _build_test_config, _FakeGatewayManagerRuntime

    config = _build_test_config(tmp_path)
    config.manager.manager_agent_id = "lead_saved"
    runtime = _FakeGatewayManagerRuntime()
    gateway = UserGateway(
        config, output_sink=None, state_store=GatewayStateStore(str(tmp_path / "gateway.db")), manager_runtime=runtime
    )
    runtime._p1_test_harness = attach_gateway_protocol1_work(gateway)
    assert gateway._team_view is None
    _waiting_task(gateway, owner=gateway.config.user.canonical_user_id)
    _kept_result_row(gateway, "tool_setup_req_kept")
    gateway._maintenance_schedules.ensure_all = AsyncMock()  # type: ignore[method-assign]
    await gateway.connect(start_services=True)
    try:
        assert "gateway_tool_setup_resend" in {task.get_name() for task in gateway._background_tasks}
        await _until(lambda: _setup_results(runtime) != [])
        await asyncio.sleep(0.1)
        [(result, queue, message_id)] = _setup_results(runtime)
        assert (result.setup_request_id, queue, message_id) == (
            "tool_setup_req_kept",
            "lead_saved",
            wire_idempotency_key("tool.setup.result", "tool_setup_req_kept", "lead_saved"),
        )
        assert _setups(gateway).get_tool_setup("tool_setup_req_kept").result_state == "sent"
    finally:
        await gateway.close()


def _result_json(setup_request_id: str) -> str:
    return ToolSetupResultV1(
        setup_request_id=setup_request_id, status="expired", parent_task_id=TASK, tool_id="cli:github",
        kind="sign_in", owner="person", message="The page expired.",
    ).model_dump_json()


def _kept_result_row(gateway: UserGateway, setup_request_id: str) -> None:
    """A page that ended earlier and whose result is kept, unsent."""

    _setups(gateway).record_tool_setup(
        ToolSetupRecord(
            setup_request_id=setup_request_id, parent_task_id=TASK, person_id=gateway.config.user.canonical_user_id,
            tool_id="cli:github", kind="sign_in", owner_kind="person", session_key=SESSION,
            correlation_id=CHAT_REQUEST, conversation_id="conversation_link", status="waiting",
            created_at="2026-09-28T07:00:00+00:00",
        )
    )
    assert _setups(gateway).finish_tool_setup(
        setup_request_id, status="expired", result_json=_result_json(setup_request_id)
    )


@pytest.mark.asyncio
async def test_pre_upgrade_waiting_external_step_keeps_step_id_from_workflow_link(chat_setup_gateway) -> None:
    """C07: pre-upgrade waiting external_step rows (step_id=NULL) preserve step_id when marked done."""

    gateway, _broker, transport, _events = chat_setup_gateway
    owner = gateway.config.user.canonical_user_id
    setups = gateway._credential_workflow.tool_setups
    setups.guide = _Guide()
    _waiting_record(gateway, "http:gitea", "external_step", "person", setup_request_id="tool_setup_req_pre_upgrade")
    assert _setups(gateway).get_tool_setup("tool_setup_req_pre_upgrade").step_id is None

    # First verify step_id is persisted into result_json when kept while no lead is known.
    gateway._manager_client._manager_id = None
    marked = await setups.external_step_done(
        "tool_setup_req_pre_upgrade",
        person_id=owner,
        step_title="Create a Gitea token",
        step_id="create_token",
    )

    assert marked is True
    kept = _setups(gateway).get_tool_setup("tool_setup_req_pre_upgrade")
    assert kept is not None and kept.result_state == "unsent"
    stored_result = ToolSetupResultV1.model_validate_json(kept.result_json or "")
    assert stored_result.step_id == "create_token"

    # Once a lead is available, resend delivers the result with step_id intact.
    gateway._manager_client._manager_id = "lead_1"
    sending = await setups.resend_kept_results()
    assert sending.sent == 1
    stored = _setups(gateway).get_tool_setup("tool_setup_req_pre_upgrade")
    assert stored is not None and stored.result_state == "sent"
    [(sent_result, _route, _msg_id)] = _setup_results(transport)
    assert sent_result.kind == "external_step"
    assert sent_result.step_id == "create_token"


@pytest.mark.asyncio
async def test_pre_upgrade_finished_external_step_without_step_id_is_marked_unsendable(
    chat_setup_gateway, caplog
) -> None:
    """C07: already-finished pre-upgrade external_step rows lacking step_id are marked unsendable."""

    gateway, _broker, transport, _events = chat_setup_gateway
    setups = gateway._credential_workflow.tool_setups
    _waiting_record(gateway, "http:gitea", "external_step", "person", setup_request_id="tool_setup_req_no_step_id")
    legacy_result = ToolSetupResultV1(
        setup_request_id="tool_setup_req_no_step_id",
        status="completed",
        parent_task_id=TASK,
        tool_id="http:gitea",
        kind="external_step",
        owner="person",
        source="person_action",
        attempt=1,
        message="Marked done before step 6b.",
        step_id=None,
    )
    assert _setups(gateway).finish_tool_setup(
        "tool_setup_req_no_step_id",
        status="completed",
        result_json=legacy_result.model_dump_json(),
    )

    with caplog.at_level("ERROR"):
        sending = await setups.resend_kept_results()

    assert (sending.sent, sending.stopped, sending.failed) == (0, None, False)
    assert _setup_results(transport) == []
    stored = _setups(gateway).get_tool_setup("tool_setup_req_no_step_id")
    assert stored is not None and stored.result_state == "unsendable"
    assert "event=gateway_tool_setup_result_unsendable" in caplog.text


@pytest.mark.asyncio
async def test_unencodable_kept_setup_result_does_not_head_of_line_block_newer_results(
    chat_setup_gateway, monkeypatch, caplog
) -> None:
    """C10: permanent payload/schema encoding errors skip the broken record instead of blocking newer kept results."""

    from assistant_gateway.application import tool_setup as tool_setup_module

    gateway, _broker, transport, _events = chat_setup_gateway
    setups = gateway._credential_workflow.tool_setups
    monkeypatch.setattr(tool_setup_module, "SECURE_RESULT_RETRY_MIN_SECONDS", 0.001)
    monkeypatch.setattr(tool_setup_module, "SECURE_RESULT_RETRY_MAX_SECONDS", 0.002)

    # Record 1 (older): valid ToolSetupResultV1 JSON on disk, but attempt=99 fails v1 schema (maximum: 3).
    _waiting_record(
        gateway,
        "cli:github",
        "sign_in",
        "person",
        setup_request_id="tool_setup_req_bad_schema",
        created_at="2026-09-28T07:00:00+00:00",
    )
    bad_result = ToolSetupResultV1(
        setup_request_id="tool_setup_req_bad_schema",
        status="completed",
        parent_task_id=TASK,
        tool_id="cli:github",
        kind="sign_in",
        owner="person",
        source="task_request",
        attempt=99,
        message="Invalid attempt count for protocol 1 schema.",
    )
    assert _setups(gateway).finish_tool_setup(
        "tool_setup_req_bad_schema",
        status="completed",
        result_json=bad_result.model_dump_json(),
    )

    # Record 2 (newer): valid kept setup result behind it.
    _waiting_record(
        gateway,
        "http:portainer",
        "account_link",
        "person",
        setup_request_id="tool_setup_req_good_after_bad",
        created_at="2026-09-28T08:00:00+00:00",
    )
    good_result = ToolSetupResultV1(
        setup_request_id="tool_setup_req_good_after_bad",
        status="completed",
        parent_task_id=TASK,
        tool_id="http:portainer",
        kind="account_link",
        owner="person",
        source="task_request",
        attempt=1,
        message="Portainer account linked.",
    )
    assert _setups(gateway).finish_tool_setup(
        "tool_setup_req_good_after_bad",
        status="completed",
        result_json=good_result.model_dump_json(),
    )

    with caplog.at_level("INFO"):
        sending = await setups.resend_kept_results()
        await _until(lambda: setups._retries.count == 0)

    assert sending.sent == 1
    assert sending.stopped is None
    assert sending.failed is False
    assert sending.result_failed is False
    assert [result.setup_request_id for result, _queue, _msg_id in _setup_results(transport)] == [
        "tool_setup_req_good_after_bad"
    ]
    assert _setups(gateway).get_tool_setup("tool_setup_req_good_after_bad").result_state == "sent"
    assert _setups(gateway).get_tool_setup("tool_setup_req_bad_schema").result_state == "unsendable"
    assert "event=gateway_tool_setup_result_unsendable" in caplog.text


@pytest.mark.asyncio
async def test_f8_fifth_and_sixth_external_step_refusal_counts_attempt_per_step_id(
    chat_setup_gateway,
) -> None:
    """F8 / DI-2: refusing the 5th and 6th external_step on a tool counts attempt per step_id (<= 3) and publishes."""

    from assistant_gateway.application.tool_setup import REASON_ADMIN_REQUIRED, SetupRefused
    from assistant_gateway.domain.request_state import TOOL_SETUP_STATUS_WAITING, ToolSetupRecord

    gateway, _broker, transport, _events = chat_setup_gateway
    setups = gateway._credential_workflow.tool_setups
    session = gateway.state_store.get_session(SESSION)
    assert session is not None

    # Record 4 earlier external_step rows for distinct step_ids on the same (parent_task_id, tool_id).
    for idx in range(1, 5):
        _setups(gateway).record_tool_setup(
            ToolSetupRecord(
                setup_request_id=f"tool_setup_ext_{idx}",
                parent_task_id=TASK,
                person_id=session.owner_canonical_user_id or "user_link",
                tool_id="http:custom_service",
                kind="external_step",
                owner_kind="person",
                session_key=SESSION,
                correlation_id=CHAT_REQUEST,
                conversation_id=session.conversation_id,
                status=TOOL_SETUP_STATUS_WAITING,
                created_at=f"2026-09-28T07:0{idx}:00+00:00",
                step_id=f"step_{idx}",
            )
        )
    for idx in (5, 6):
        req = ToolSetupRequestV1(
            setup_request_id=f"tool_setup_ext_{idx}",
            parent_task_id=TASK,
            tool_id="http:custom_service",
            kind="external_step",
            owner="team",
            reason=f"Complete external step {idx}.",
            step_id=f"step_{idx}",
        )
        await setups._refuse(
            req,
            SetupRefused("Administrator required.", REASON_ADMIN_REQUIRED, needs_administrator=True),
            session=session,
            correlation_id=CHAT_REQUEST,
            conversation_id=session.conversation_id,
            envelope=MessageEnvelope(msg_content=req),
        )

    published = _setup_results(transport)
    assert len(published) == 2
    assert [(res.setup_request_id, res.step_id, res.attempt, res.reason_code) for res, _q, _mid in published] == [
        ("tool_setup_ext_5", "step_5", 0, REASON_ADMIN_REQUIRED),
        ("tool_setup_ext_6", "step_6", 0, REASON_ADMIN_REQUIRED),
    ]


@pytest.mark.asyncio
async def test_gateway_host_unavailable_returns_publish_failed_and_keeps_result(
    chat_setup_gateway, monkeypatch, caplog
) -> None:
    """C10: transient GatewayHostUnavailable during direct publish returns PUBLISH_FAILED cleanly."""

    from assistant_gateway.application.secure_results import SendOutcome
    from assistant_gateway.message_host import GatewayHostUnavailable

    gateway, _broker, transport, _events = chat_setup_gateway
    setups = gateway._credential_workflow.tool_setups
    bridge = gateway.protocol1_work_bridge

    def _host_unavailable():
        raise GatewayHostUnavailable("gateway host has not joined yet")

    monkeypatch.setattr(bridge, "_identity_provider", _host_unavailable)
    _waiting_record(gateway, "cli:github", "sign_in", "person", setup_request_id="tool_setup_req_host_down")
    valid_result = ToolSetupResultV1(
        setup_request_id="tool_setup_req_host_down",
        status="completed",
        parent_task_id=TASK,
        tool_id="cli:github",
        kind="sign_in",
        owner="person",
        source="task_request",
        attempt=1,
        message="GitHub signed in.",
    )
    assert _setups(gateway).finish_tool_setup(
        "tool_setup_req_host_down",
        status="completed",
        result_json=valid_result.model_dump_json(),
    )

    with caplog.at_level("WARNING"):
        sending = await setups._send_pass()

    assert sending.sent == 0
    assert sending.stopped is SendOutcome.PUBLISH_FAILED
    assert sending.failed is False
    assert _setup_results(transport) == []
    assert _setups(gateway).get_tool_setup("tool_setup_req_host_down").result_state == "unsent"
    assert "reason=host_unavailable" in caplog.text
