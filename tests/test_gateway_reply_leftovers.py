"""Messages left on a reply wait when it closes are passed on, not lost.

Review of 2026-11-16 (summarised): ``set_up_tools`` sends all of a task's setup
pages at once. The chat's live reply ends at the first page, and while the
gateway opened that page through the broker, the second page was queued on the
same reply wait. Closing the wait discarded it: no page record, no card, no
result to the task and no log line, so the setup run waited forever. The
existing setup tests all delivered later pages after the wait had closed, which
is why none caught it.

Now a message still queued when its wait closes gets the handling it would have
had arriving after the close (``assistant_gateway.application.reply_leftovers``).
The gateway-level tests here wait for that background work by polling for its
last effect, and the file imports nothing the fix added at module level, so on
code without the fix they fail on the missing page or card, not on an import.

The gateway-level tests here exercise the real protocol 1 edge receiver
(``GatewayProtocol1WorkBridge.handle_edge_delivery``) for inbound signed
``tool.setup.request`` and ``person.notify`` frames and verify signed
``tool.setup.result`` frames on the protocol 1 publisher.
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
from collections.abc import Awaitable, Callable
from datetime import datetime, timezone

import pytest

from custom_agents.protocol1_work import (
    build_person_notify_body,
    build_task_result_body,
    build_tool_setup_request_body,
)
from custom_messages.contracts.control_v1 import AgentStatus, SystemStatusMessage
from custom_messages.contracts.credentials_v1 import ToolSetupRequestV1
from custom_messages.contracts.delivery_v1 import UserNotification
from custom_messages.contracts.envelope_v1 import MessageEnvelope
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import ControlType, MessageMetaType
from custom_transport.protocol1.authority_tokens import root_task_token
from tests.broker_access_support import broker_people_store
from tests.protocol1_work_support import (
    decode_captured_tool_setup_result,
    deliver_gateway_protocol1_edge_frame,
    gateway_protocol1_harness,
    test_agent_identity as _test_agent_identity,
)
from tests.test_gateway_credential_handoff import (  # noqa: F401 - pytest fixture
    CHAT_REQUEST,
    _listed,
    handoff,
)
from tests.test_gateway_manager_client import _FakeManagerRuntime, _client, _settings

TASK = "task_binding"
SESSION = "session_binding"


@pytest.fixture
def chat(handoff):  # noqa: F811 - the imported pytest fixture
    """A gateway whose Web Chat request waits on its task (``tests/test_gateway_credential_handoff.handoff``)."""

    return handoff


def _protocol1_lead_and_authority(
    gateway,
    *,
    task_id: str,
    request_id: str,
    authority: dict | None = None,
):
    team_id = str(gateway.config.manager.team_id)
    lead_id = str(gateway.config.manager.manager_agent_id)
    owner = str(gateway.config.user.canonical_user_id)
    p1 = gateway_protocol1_harness(gateway)
    lead_identity = _test_agent_identity(team_id, lead_id, is_lead=True)
    if authority is None:
        person_ref = broker_people_store().register(team_id, owner, roles=("owner", "admin")).person_ref
        authority = root_task_token(
            p1.identity,
            team=team_id,
            person_ref=person_ref,
            root_task_id=task_id,
            request_id=request_id,
            issued=datetime.now(timezone.utc),
        )
    return p1, lead_id, lead_identity, authority


async def _deliver_setup_page_p1(
    gateway,
    setup_request_id: str,
    *,
    tool_id: str,
    task_id: str = TASK,
    session_key: str = SESSION,
    request_id: str = CHAT_REQUEST,
    authority: dict | None = None,
) -> str:
    """Sign and deliver one protocol 1 ``tool.setup.request`` through the real gateway edge receiver."""

    p1, lead_id, lead_identity, resolved_authority = _protocol1_lead_and_authority(
        gateway, task_id=task_id, request_id=request_id, authority=authority
    )
    req = ToolSetupRequestV1(
        setup_request_id=setup_request_id,
        parent_task_id=task_id,
        tool_id=tool_id,
        kind="account_link",
        owner="person",
        reason=f"Set up {tool_id} so I can compare the two accounts.",
    )
    body = build_tool_setup_request_body(
        request=req,
        root_task_id=task_id,
        delivery_ref=p1.delivery_refs.ref(session_key),
    )
    msg_id, _status = await deliver_gateway_protocol1_edge_frame(
        p1,
        kind="tool.setup.request",
        body=body,
        sender_identity=lead_identity,
        agent_id=lead_id,
        authority=resolved_authority,
    )
    return msg_id


async def _deliver_person_notify_p1(
    gateway,
    notification: UserNotification,
    *,
    task_id: str = TASK,
    session_key: str = SESSION,
    request_id: str = CHAT_REQUEST,
    conversation_id: str = "conversation_binding",
) -> str:
    p1, lead_id, lead_identity, resolved_authority = _protocol1_lead_and_authority(
        gateway, task_id=task_id, request_id=request_id
    )
    body = build_person_notify_body(
        notification=notification,
        delivery_ref=p1.delivery_refs.ref(session_key),
        conversation_id=conversation_id,
    )
    msg_id, _status = await deliver_gateway_protocol1_edge_frame(
        p1,
        kind="person.notify",
        body=body,
        sender_identity=lead_identity,
        agent_id=lead_id,
        authority=resolved_authority,
    )
    return msg_id


async def _deliver_task_result_p1(
    gateway,
    task: Task,
    *,
    session_key: str = SESSION,
    request_id: str = CHAT_REQUEST,
    conversation_id: str = "conversation_binding",
) -> str:
    p1, lead_id, lead_identity, resolved_authority = _protocol1_lead_and_authority(
        gateway, task_id=task.task_id, request_id=request_id
    )
    body = build_task_result_body(
        task=task,
        delivery_ref=p1.delivery_refs.ref(session_key),
        conversation_id=conversation_id,
    )
    msg_id, _status = await deliver_gateway_protocol1_edge_frame(
        p1,
        kind="task.result",
        body=body,
        sender_identity=lead_identity,
        agent_id=lead_id,
    )
    return msg_id


async def _until(check: Callable[[], bool], *, what: str, seconds: float = 5.0) -> None:
    """Wait for the background work that passes leftovers on."""

    loop = asyncio.get_running_loop()
    deadline = loop.time() + seconds
    while not check():
        if loop.time() >= deadline:
            raise AssertionError(f"Timed out waiting until {what}.")
        await asyncio.sleep(0.01)


# A1: two setup pages of one wave, the first a broker page --------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("arrival", ["before_the_wait", "during_the_first_pages_broker_call"])
async def test_a_second_setup_page_queued_on_the_live_reply_opens_with_its_card(chat, caplog, arrival):
    gateway, _envelope, create, transport = chat
    caplog.set_level(logging.INFO)
    client = gateway._manager_client
    opened = create.return_value
    second_message_id: list[str] = []

    async def broker_call(request):
        # The second page reaches the live reply's wait while the gateway waits
        # on the broker to open the first.
        if arrival == "during_the_first_pages_broker_call" and request.request_id == "tool_setup_req_first":
            second_message_id.append(
                await _deliver_setup_page_p1(gateway, "tool_setup_req_second", tool_id="http:registrar_two")
            )
        return opened

    create.side_effect = broker_call

    # What a Web Chat send waits on (interactive_submission._submit_new_task).
    async with client.response_channel(CHAT_REQUEST, task_id=TASK):
        await _deliver_setup_page_p1(gateway, "tool_setup_req_first", tool_id="cli:huggingface")
        if arrival == "before_the_wait":
            second_message_id.append(
                await _deliver_setup_page_p1(gateway, "tool_setup_req_second", tool_id="http:registrar_two")
            )
        response = await gateway._response_coordinator.await_terminal_response(
            correlation_id=CHAT_REQUEST, session_key=SESSION, query_handler=None, response_task_id=TASK
        )
    assert response.transient_action is not None
    assert response.transient_action.request_id == "tool_setup_req_first"

    await _until(lambda: _listed(gateway) == ["tool_setup_req_second"], what="the second page's card is listed")

    setups = gateway.state_store.tool_setup_repository
    assert [setups.get_tool_setup(page).status for page in ("tool_setup_req_first", "tool_setup_req_second")] == [
        "waiting",
        "waiting",
    ]
    assert [call.args[0].request_id for call in create.await_args_list] == [
        "tool_setup_req_first",
        "tool_setup_req_second",
    ]
    # Opened, not refused: the task was sent no result for either page.
    assert transport.durable == []
    assert gateway_protocol1_harness(gateway).js.tool_setup_results() == []
    assert (
        f"event=gateway_reply_leftover_passed_on correlation_id={CHAT_REQUEST} task_id={TASK} "
        f"message_id={second_message_id[0]} content_type=ToolSetupRequestV1 "
        "content_id=tool_setup_req_second route=response"
    ) in caplog.text


async def _live_reply_with_two_pages(gateway) -> tuple[str, str]:
    """The first page ends the live reply's wait; the second is still queued on it when it closes."""

    client = gateway._manager_client
    async with client.response_channel(CHAT_REQUEST, task_id=TASK):
        first_msg_id = await _deliver_setup_page_p1(gateway, "tool_setup_req_first", tool_id="cli:huggingface")
        second_msg_id = await _deliver_setup_page_p1(gateway, "tool_setup_req_second", tool_id="http:registrar_two")
        await gateway._response_coordinator.await_terminal_response(
            correlation_id=CHAT_REQUEST, session_key=SESSION, query_handler=None, response_task_id=TASK
        )
    return first_msg_id, second_msg_id


def _results(gateway) -> list[tuple[str, str, str | None]]:
    """The protocol 1 setup results sent to the task: (page, status, reason)."""

    out: list[tuple[str, str, str | None]] = []
    for frame in gateway_protocol1_harness(gateway).js.tool_setup_results():
        decoded = decode_captured_tool_setup_result(frame)
        out.append((decoded.setup_request_id, decoded.status, decoded.reason_code))
    return out


# Shutdown --------------------------------------------------------------------------------


# The chat history keeps the team lead's order (a real Web Chat send) --------------------


# A2: a kind other than a setup page ------------------------------------------------------


@pytest.mark.asyncio
async def test_a_correlated_task_result_left_on_the_live_reply_reaches_the_chat(chat, caplog):
    """C11: a protocol 1 task.result correlated to the live reply behind a setup page passes through reply_leftovers."""

    gateway, _envelope, _create, _transport = chat
    caplog.set_level(logging.INFO)
    client = gateway._manager_client
    owner = gateway.config.user.canonical_user_id
    final_task = Task(
        task_id=TASK,
        task_type=MessageMetaType.RESPONSE,
        answer="Setup finished and the comparison is ready.",
    )

    async with client.response_channel(CHAT_REQUEST, task_id=TASK):
        await _deliver_setup_page_p1(gateway, "tool_setup_req_first", tool_id="cli:huggingface")
        result_msg_id = await _deliver_task_result_p1(gateway, final_task)
        response = await gateway._response_coordinator.await_terminal_response(
            correlation_id=CHAT_REQUEST, session_key=SESSION, query_handler=None, response_task_id=TASK
        )
    assert response.transient_action is not None
    assert response.transient_action.request_id == "tool_setup_req_first"

    def answers() -> list[str]:
        history = gateway.application.transcripts.list_messages(
            owner_canonical_user_id=owner, session_key=SESSION, before_cursor=None, limit=20
        )
        return [message.content for message in history.messages if message.message_type == "task"]

    await _until(lambda: bool(answers()), what="the correlated task.result leftover reaches chat history")
    assert answers() == [final_task.answer]
    assert (
        f"event=gateway_reply_leftover_passed_on correlation_id={CHAT_REQUEST} task_id={TASK} "
        f"message_id={result_msg_id} content_type=Task content_id={TASK} route=response"
    ) in caplog.text


# A3: a timed-out wait ---------------------------------------------------------------------


def _chat_that_cannot_show_late_pages(gateway) -> tuple[str, str, str, str]:
    """A Telegram request waiting on its task: late setup pages are shown only in Web Chat."""

    owner = gateway.config.user.canonical_user_id
    store = gateway.state_store
    store.create_session(
        session_key="session_telegram",
        conversation_id="conversation_telegram",
        manager_agent_id=gateway.config.manager.manager_agent_id,
        channel_name="telegram",
        user_id=owner,
        chat_id="telegram-chat",
        owner_canonical_user_id=owner,
    )
    store.record_request(
        correlation_id="correlation_telegram",
        session_key="session_telegram",
        request_kind="interactive",
        request_text="compare the two registrar accounts",
        conversation_id="conversation_telegram",
        followup_to_task_id=None,
        status="running",
        owner_canonical_user_id=owner,
    )
    store.update_request_coordination("correlation_telegram", status="running", active_task_id="task_telegram")
    return "correlation_telegram", "task_telegram", "session_telegram", "tool_setup_req_telegram"


# How each leftover is handled: by the way it came in (manager client) -------------------

CORRELATION = "corr_left"
WAITING_TASK = "task_left"


def _envelope(content, *, from_agent_id: str = "manager_1") -> MessageEnvelope:
    return MessageEnvelope(
        msg_content=content,
        msg_header=MessageHeader(from_agent_id=from_agent_id),
        msg_meta=MessageMeta(msg_correlation_id=CORRELATION),
    )


def _reply(answer: str) -> MessageEnvelope:
    return _envelope(Task(task_id=WAITING_TASK, task_type=MessageMetaType.RESPONSE, answer=answer))


def _notice(text: str) -> MessageEnvelope:
    return _envelope(UserNotification(text=text, source_task_id=WAITING_TASK))


async def _passed_on(client, correlation_id: str = CORRELATION) -> None:
    """Wait until the request's passes have ended.

    Not ``passed_on``: that is the order wait a later message uses, which is
    bounded and returns at once for a pass that is retrying or was overtaken.
    """

    while (latest := client._leftovers._latest.get(correlation_id)) is not None:
        await asyncio.wait({latest})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("way_in", "content", "delivered"),
    [
        ("response", Task(task_id=WAITING_TASK, task_type=MessageMetaType.RESPONSE, answer="Done"), True),
        ("response", UserNotification(text="Still working.", source_task_id=WAITING_TASK), True),
        ("gateway", SystemStatusMessage(system_status="The team lead is unavailable."), False),
    ],
    ids=["final_reply", "notification", "gateway_notice"],
)
async def test_leftovers_get_the_handling_of_the_way_they_came_in(caplog, way_in, content, delivered):
    # Imported here so the file still runs on code without the fix (module docstring).
    from assistant_gateway.application.reply_leftovers import ArrivalRoute

    caplog.set_level(logging.DEBUG, logger="test.gateway.manager_client")
    unsolicited: list[MessageEnvelope] = []
    client = _client(_FakeManagerRuntime(), unsolicited=unsolicited)
    leftover = _envelope(content, from_agent_id="manager_1")
    arrive: dict[str, Callable[[], Awaitable[object]]] = {
        "response": lambda: client.handle_response(leftover),
        "gateway": lambda: client.queue_response(CORRELATION, leftover, route=ArrivalRoute.GATEWAY),
    }

    async with client.response_channel(CORRELATION, task_id=WAITING_TASK):
        await arrive[way_in]()
    await _passed_on(client)

    assert unsolicited == ([leftover] if delivered else [])
    if way_in == "gateway":
        assert "event=gateway_reply_leftover_not_passed_on reason=gateway_notice" in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("way_in", ["response"])
async def test_a_leftover_agent_status_is_ignored_as_on_arrival(caplog, way_in) -> None:
    """An agent status left on a closed wait is dropped the way one is dropped on arrival.

    On release/0.10 the gateway learns who leads and who is live only from the team's records
    (``assistant_gateway.team_view``), so a status message changes nothing and is shown to nobody
    (``GatewayManagerClient._drop_agent_status``). This replaces main's test that a leftover status is
    applied without noting presence again: release/0.10 has no presence observer and no discovery.
    """

    caplog.set_level(logging.DEBUG, logger="test.gateway.manager_client")
    unsolicited: list[MessageEnvelope] = []
    available: list = []
    client = _client(_FakeManagerRuntime(), unsolicited=unsolicited, available=available)
    status = _envelope(
        AgentStatus(
            self_id="lead_2",
            team_id="team_test",
            named_agent_type="TeamArchitect",
            status_type=MessageMetaType.RESPONSE,
            info_type=ControlType.STATUS_REQUEST_BASIC,
            is_paused=False,
            is_executing=False,
            has_execution_capacity=True,
            is_busy=False,
            name="manager",
            agent_role="manager",
        ),
        from_agent_id="lead_2",
    )
    receive = getattr(client, f"handle_{way_in}")
    ignored = f"event=gateway_agent_status_message_ignored source={way_in} agent_id=lead_2"

    # A status carries no task id, so it is queued on the request's general wait.
    async with client.response_channel(CORRELATION):
        await receive(status)
    await _passed_on(client)
    assert caplog.text.count(ignored) == 1

    await receive(status)  # The same status arriving with no wait open.

    assert caplog.text.count(ignored) == 2
    assert unsolicited == [] and available == []
    assert client.manager_id == "manager_1"


# A3: every way a wait ends ---------------------------------------------------------------


async def _answered(queue: asyncio.Queue[MessageEnvelope]) -> None:
    await queue.get()


async def _timed_out(_queue: asyncio.Queue[MessageEnvelope]) -> None:
    await asyncio.wait_for(asyncio.Event().wait(), timeout=0.01)


async def _failed(_queue: asyncio.Queue[MessageEnvelope]) -> None:
    raise RuntimeError("The caller failed.")


async def _cancelled(_queue: asyncio.Queue[MessageEnvelope]) -> None:
    asyncio.current_task().cancel()
    await asyncio.sleep(0)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("ending", "raised"),
    [(_answered, None), (_timed_out, TimeoutError), (_cancelled, asyncio.CancelledError), (_failed, RuntimeError)],
    ids=["answered", "timed_out", "cancelled", "failed"],
)
async def test_leftovers_are_passed_on_however_the_wait_ends(ending, raised) -> None:
    unsolicited: list[MessageEnvelope] = []
    client = _client(_FakeManagerRuntime(), unsolicited=unsolicited)
    answer, first, second = _reply("Here it is."), _notice("One more thing."), _notice("And another.")

    async def wait() -> None:
        async with client.response_channel(CORRELATION, task_id=WAITING_TASK) as queue:
            for envelope in (answer, first, second):
                await client.handle_response(envelope)
            await ending(queue)

    waiter = asyncio.create_task(wait())
    if raised is None:
        await waiter
    else:
        with pytest.raises(raised):
            await waiter
    await _passed_on(client)

    # Oldest first; an answered wait read only its answer.
    assert unsolicited == ([first, second] if raised is None else [answer, first, second])
    assert client.pending_response_ids == ()


def _retrying_client(*, attempts: int, retry_seconds: float = 0.01):
    """A client that retries a leftover as the response receiver would, quickly."""

    settings = dataclasses.replace(_settings(), leftover_attempts=attempts, leftover_retry_seconds=retry_seconds)
    client = _client(_FakeManagerRuntime(), settings=settings)
    lost: list[MessageEnvelope] = []

    async def on_leftover_lost(envelope: MessageEnvelope) -> None:
        lost.append(envelope)

    client._on_leftover_lost = on_leftover_lost
    return client, lost


@pytest.mark.asyncio
@pytest.mark.parametrize("failures", [2, 3], ids=["fails_twice_then_works", "fails_every_try"])
async def test_a_failing_leftover_is_tried_again_like_on_arrival_and_its_task_told_when_given_up(
    caplog, failures
) -> None:
    caplog.set_level(logging.INFO, logger="test.gateway.manager_client")
    client, lost = _retrying_client(attempts=3)
    delivered: list[MessageEnvelope] = []
    tries: list[MessageEnvelope] = []
    flaky, after = _notice("The chat send fails at first."), _notice("Next in line.")

    async def chat(envelope: MessageEnvelope) -> None:
        tries.append(envelope)
        if envelope is flaky and tries.count(flaky) <= failures:
            raise RuntimeError("The chat could not be reached.")
        delivered.append(envelope)

    client._on_unsolicited = chat
    async with client.response_channel(CORRELATION, task_id=WAITING_TASK):
        await client.handle_response(flaky)
        await client.handle_response(after)
    await _passed_on(client)

    ids = (
        f"correlation_id={CORRELATION} task_id={WAITING_TASK} "
        f"message_id={flaky.msg_header.message_id} content_type=UserNotification"
    )
    assert "event=gateway_reply_leftover_failed attempt=1 attempts=3 retry_in_seconds=0.01 " + ids in caplog.text
    assert "event=gateway_reply_leftover_failed attempt=2 attempts=3 retry_in_seconds=0.01 " + ids in caplog.text
    if failures == 2:
        # Tried again, in order: the next leftover waits for it.
        assert delivered == [flaky, after]
        assert lost == []
        assert "gateway_reply_leftover_gave_up" not in caplog.text
    else:
        assert delivered == [after]
        assert lost == [flaky]
        [gave_up] = [record for record in caplog.records if "event=gateway_reply_leftover_gave_up" in record.message]
        assert gave_up.levelno == logging.ERROR
        assert "event=gateway_reply_leftover_gave_up attempts=3 " + ids in gave_up.message


# A4: order and races ---------------------------------------------------------------------


class _Chat:
    """The "nothing is waiting" delivery; it holds one message until released."""

    def __init__(self, hold: MessageEnvelope | None = None) -> None:
        self.started: list[MessageEnvelope] = []
        self.handled: list[MessageEnvelope] = []
        self.release = asyncio.Event()
        self._hold = hold

    async def __call__(self, envelope: MessageEnvelope) -> None:
        self.started.append(envelope)
        if envelope is self._hold:
            await self.release.wait()
        self.handled.append(envelope)


def _client_for(chat: _Chat):
    client = _client(_FakeManagerRuntime())
    client._on_unsolicited = chat
    return client


async def _leave(client, *leftovers: MessageEnvelope) -> None:
    """Close the request's wait with these messages still on it."""

    async with client.response_channel(CORRELATION, task_id=WAITING_TASK):
        for envelope in leftovers:
            await client.handle_response(envelope)


async def _let_others_run() -> None:
    for _ in range(20):
        await asyncio.sleep(0)


def _for_another_request(text: str) -> MessageEnvelope:
    envelope = _notice(text)
    envelope.msg_meta.msg_correlation_id = "corr_other"
    return envelope


@pytest.mark.asyncio
async def test_leftovers_pass_on_oldest_first_and_a_later_arrival_waits_for_them() -> None:
    first, second, third = _notice("First."), _notice("Second."), _notice("Third.")
    later, other = _notice("Sent after the close."), _for_another_request("Another chat's reply.")
    chat = _Chat(hold=first)
    client = _client_for(chat)
    await _leave(client, first, second, third)

    async def receiver() -> None:
        # The response route hands over one message at a time (custom_transport.nats_pull).
        for envelope in (later, other):
            await client.handle_response(envelope)

    receiving = asyncio.create_task(receiver())
    await _let_others_run()
    # The later message waits for the leftovers, and the next chat's message waits behind it.
    assert chat.started == [first]
    assert not receiving.done()

    chat.release.set()
    await receiving
    assert chat.handled == [first, second, third, later, other]


@pytest.mark.asyncio
async def test_stopping_the_client_ends_passes_and_refuses_later_ones(caplog) -> None:
    caplog.set_level(logging.WARNING, logger="test.gateway.manager_client")
    first, second, later = _notice("Being passed on."), _notice("Not yet passed on."), _notice("Sent after the close.")
    chat = _Chat(hold=first)
    client, lost = _retrying_client(attempts=1)
    client._on_unsolicited = chat
    await _leave(client, first, second)
    held = asyncio.create_task(client.handle_response(later))
    await _let_others_run()

    await client.close()
    # Nothing is raised into the held message, which goes on.
    await held
    assert chat.handled == [later]
    # The one in hand and the one behind it: each is reported to its task.
    assert lost == [first, second]

    after_stop = _notice("Left on a wait that closed after the stop.")
    await _leave(client, after_stop)
    assert client._leftovers._passes == {}
    assert chat.handled == [later]
    # Told at the next stop, which GatewayManagerClient.close makes before the connection closes.
    await client.stop_leftover_passes()
    assert lost == [first, second, after_stop]
    for envelope in (first, second, after_stop):
        assert (
            f"event=gateway_reply_leftover_not_passed_on reason=gateway_stopping correlation_id={CORRELATION} "
            f"task_id={WAITING_TASK} message_id={envelope.msg_header.message_id}"
        ) in caplog.text
