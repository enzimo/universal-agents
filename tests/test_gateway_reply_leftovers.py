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

The messaging project will move these tests to the gateway's new receiver when
it replaces this reply path on release/0.10.
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
from collections.abc import Awaitable, Callable

import pytest

from custom_messages.contracts.control_v1 import SystemStatusMessage
from custom_messages.contracts.credentials_v1 import ToolSetupResultV1
from custom_messages.contracts.delivery_v1 import UserNotification
from custom_messages.contracts.envelope_v1 import MessageEnvelope
from custom_messages.contracts.routing_v1 import GatewayContext, MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import Task, TaskSteering
from custom_messages.enums import MessageMetaType, TaskSteeringType
from tests.test_gateway_credential_handoff import (  # noqa: F401 - pytest fixture
    CHAT_REQUEST,
    _listed,
    _page,
    handoff,
)
from tests.test_gateway_manager_client import _FakeManagerRuntime, _client, _settings

TASK = "task_binding"
SESSION = "session_binding"


@pytest.fixture
def chat(handoff):  # noqa: F811 - the imported pytest fixture
    """A gateway whose Web Chat request waits on its task (``tests/test_gateway_credential_handoff.handoff``)."""

    return handoff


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
    gateway, envelope, create, transport = chat
    caplog.set_level(logging.INFO)
    client = gateway._manager_client
    first = _page(envelope, "tool_setup_req_first", tool_id="cli:huggingface")
    second = _page(envelope, "tool_setup_req_second", tool_id="http:registrar_two")
    opened = create.return_value

    async def broker_call(request):
        # The second page reaches the live reply's wait while the gateway waits
        # on the broker to open the first.
        if arrival == "during_the_first_pages_broker_call" and request.request_id == "tool_setup_req_first":
            await client.handle_response(second)
        return opened

    create.side_effect = broker_call

    # What a Web Chat send waits on (interactive_submission._submit_new_task).
    async with client.response_channel(CHAT_REQUEST, task_id=TASK):
        await client.handle_response(first)
        if arrival == "before_the_wait":
            await client.handle_response(second)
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
    assert not [e for e, _ in transport.durable if isinstance(e.msg_content, ToolSetupResultV1)]
    assert (
        f"event=gateway_reply_leftover_passed_on correlation_id={CHAT_REQUEST} task_id={TASK} "
        f"message_id={second.msg_header.message_id} content_type=ToolSetupRequestV1 "
        "content_id=tool_setup_req_second route=response"
    ) in caplog.text


async def _live_reply_with_two_pages(gateway, envelope) -> tuple[MessageEnvelope, MessageEnvelope]:
    """The first page ends the live reply's wait; the second is still queued on it when it closes."""

    client = gateway._manager_client
    first = _page(envelope, "tool_setup_req_first", tool_id="cli:huggingface")
    second = _page(envelope, "tool_setup_req_second", tool_id="http:registrar_two")
    async with client.response_channel(CHAT_REQUEST, task_id=TASK):
        await client.handle_response(first)
        await client.handle_response(second)
        await gateway._response_coordinator.await_terminal_response(
            correlation_id=CHAT_REQUEST, session_key=SESSION, query_handler=None, response_task_id=TASK
        )
    return first, second


def _results(transport) -> list[tuple[str, str, str | None]]:
    """The setup results sent to the task: (page, status, reason)."""

    return [
        (e.msg_content.setup_request_id, e.msg_content.status, e.msg_content.reason_code)
        for e, _ in transport.durable
        if isinstance(e.msg_content, ToolSetupResultV1)
    ]


# Shutdown --------------------------------------------------------------------------------


# The chat history keeps the team lead's order (a real Web Chat send) --------------------


# A2: a kind other than a setup page ------------------------------------------------------


# A3: a timed-out wait ---------------------------------------------------------------------


def _chat_that_cannot_show_late_pages(gateway, envelope) -> MessageEnvelope:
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
    page = _page(envelope, "tool_setup_req_telegram", tool_id="http:registrar_two")
    page.msg_content.parent_task_id = "task_telegram"
    page.msg_meta = MessageMeta(
        msg_correlation_id="correlation_telegram",
        conversation_id="conversation_telegram",
        gateway_context=GatewayContext(
            session_key="session_telegram", canonical_user_id=owner, channel_name="telegram", chat_id="telegram-chat"
        ),
    )
    return page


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
        # Agents' operational messages to each other carry the request's correlation too.
        (
            "operational",
            TaskSteering(steering_type=TaskSteeringType.STATUS, target_task_id=WAITING_TASK, status_reason="Applied."),
            False,
        ),
        ("gateway", SystemStatusMessage(system_status="The team lead is unavailable."), False),
    ],
    ids=["final_reply", "notification", "operational_steering", "gateway_notice"],
)
async def test_leftovers_get_the_handling_of_the_way_they_came_in(caplog, way_in, content, delivered):
    # Imported here so the file still runs on code without the fix (module docstring).
    from assistant_gateway.application.reply_leftovers import ArrivalRoute

    caplog.set_level(logging.DEBUG, logger="test.gateway.manager_client")
    unsolicited: list[MessageEnvelope] = []
    client = _client(_FakeManagerRuntime(), unsolicited=unsolicited)
    leftover = _envelope(content, from_agent_id="worker_1" if way_in == "operational" else "manager_1")
    arrive: dict[str, Callable[[], Awaitable[object]]] = {
        "response": lambda: client.handle_response(leftover),
        "operational": lambda: client.handle_operational(leftover),
        "gateway": lambda: client.queue_response(CORRELATION, leftover, route=ArrivalRoute.GATEWAY),
    }

    async with client.response_channel(CORRELATION, task_id=WAITING_TASK):
        await arrive[way_in]()
    await _passed_on(client)

    assert unsolicited == ([leftover] if delivered else [])
    if way_in == "operational":
        assert "dropped unmatched operational response type=TaskSteering" in caplog.text
    if way_in == "gateway":
        assert "event=gateway_reply_leftover_not_passed_on reason=gateway_notice" in caplog.text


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
