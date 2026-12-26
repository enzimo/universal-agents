"""Bucket listings and watches decide where the first values end from the stream's own key list.

No server: a fake JetStream context hands the test the subscription's callback, and the
test sends messages through it in the order a server could. The live checks against
nats-server 2.15.1 under concurrent writers are in test_live_bucket_reads.py.
"""

from __future__ import annotations

import asyncio
import json
import logging
from contextlib import aclosing
from types import SimpleNamespace
from typing import Any, Iterable, Optional, Union

import nats
import pytest
from nats.errors import ConnectionClosedError, TimeoutError as NatsTimeoutError
from nats.js.api import DeliverPolicy
from nats.js.errors import NotFoundError

from custom_transport.protocol1 import bucket_reads
from custom_transport.protocol1.bucket_reads import (
    BucketKeyListShifted, BucketReadTimedOut, KeyChange, list_keys, watch_keys,
)
from custom_transport.protocol1.state_records import StateRecords

BUCKET = "UA1_EXAMPLE"
PREFIX = f"$KV.{BUCKET}."
# What one stream information request answers: the keys the stream holds, or an error.
Reply = Union[Iterable[str], BaseException]


class FakeSubscription:
    def __init__(self, error: Optional[BaseException] = None) -> None:
        self.unsubscribed = 0
        self.error = error

    async def unsubscribe(self) -> None:
        self.unsubscribed += 1
        if self.error is not None:
            raise self.error


class FakeJetStream:
    """The two requests a bucket read makes; the test sends the subscription's messages itself.

    Each stream information request takes the next reply, the keys the stream holds at that
    moment; the last one repeats. It answers as nats-server does: at most ``page_size``
    subjects, sorted, from the request's offset, with how many there are in all.
    """

    _prefix = "$JS.API"  # the parts of nats-py's JetStream context the read uses for that request
    _timeout = 5.0

    def __init__(self, *replies: Reply, unsubscribe_error: Optional[BaseException] = None,
                 bucket: str = BUCKET, page_size: int = 100_000) -> None:
        self.prefix = f"$KV.{bucket}."
        self.replies = list(replies)
        self.page_size = page_size
        self.subscription = FakeSubscription(unsubscribe_error)
        self.subscribed: list[tuple[str, dict[str, Any]]] = []
        self.asked: list[tuple[str, Optional[str]]] = []
        self.offsets: list[int] = []
        self.callback: Any = None
        self.answered = asyncio.Event()

    async def subscribe(self, subject: str, **options: Any) -> FakeSubscription:
        self.subscribed.append((subject, options))
        self.callback = options["cb"]
        return self.subscription

    async def _api_request(self, subject: str, request: bytes, timeout: float) -> dict[str, Any]:
        asked = json.loads(request)
        self.asked.append((subject.removeprefix(f"{self._prefix}.STREAM.INFO."), asked["subjects_filter"]))
        self.offsets.append(asked["offset"])
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        self.answered.set()
        if isinstance(reply, BaseException):
            raise reply
        subjects = sorted(f"{self.prefix}{key}" for key in reply)
        page = subjects[asked["offset"]:asked["offset"] + self.page_size]
        return {"total": len(subjects), "offset": asked["offset"], "limit": self.page_size,
                "state": {"subjects": dict.fromkeys(page, 1) or None}}

    async def send(self, key: str, value: bytes = b"v", *, headers: Optional[dict[str, str]] = None) -> None:
        await self.callback(SimpleNamespace(subject=f"{self.prefix}{key}", data=value, headers=headers))

    async def delete(self, key: str, operation: str = "DEL") -> None:
        await self.send(key, b"", headers={"KV-Operation": operation})


async def settle() -> None:
    """Let every ready task run until it waits on something the test has not sent yet."""

    for _ in range(20):
        await asyncio.sleep(0)


async def listing(js: FakeJetStream, prefix: str = "") -> asyncio.Task[list[str]]:
    """A listing running in a task that has asked the stream and now waits for messages."""

    task = asyncio.create_task(list_keys(js, BUCKET, prefix))
    await js.answered.wait()
    await settle()
    return task


async def first_values(js: FakeJetStream) -> asyncio.Task[list[Optional[KeyChange]]]:
    """A watch running in a task that collects its changes up to the end of its first values."""

    async def read() -> list[Optional[KeyChange]]:
        seen: list[Optional[KeyChange]] = []
        async with aclosing(watch_keys(js, BUCKET)) as changes:
            async for change in changes:
                seen.append(change)
                if change is None:
                    break
        return seen

    task = asyncio.create_task(read())
    await js.answered.wait()
    await settle()
    return task


@pytest.fixture
def short_waits(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    """A quiet period of a hundredth of a second and a half-second deadline, so the tests that reach them are quick."""

    monkeypatch.setattr(bucket_reads, "QUIET_SECONDS", 0.01)
    monkeypatch.setattr(bucket_reads, "FIRST_VALUES_SECONDS", 0.5)
    return monkeypatch


@pytest.mark.asyncio
async def test_a_listing_waits_for_every_key_the_stream_held_even_after_a_message_the_server_marked_last() -> None:
    # The server can stamp "0 pending" on b after a rewrite of c (cause 2); the stream
    # still holds c, so the listing must not end before c.
    js = FakeJetStream(["a", "b", "c"])
    task = await listing(js)
    await js.send("a")
    await js.send("b")
    await settle()
    assert not task.done()
    await js.send("c")
    assert await task == ["a", "b", "c"]
    assert js.subscription.unsubscribed == 1


@pytest.mark.asyncio
async def test_messages_that_arrive_after_the_stream_answered_are_all_first_values() -> None:
    # nats-py's race (cause 1): the answer about the consumer came before every message.
    js = FakeJetStream(["a", "b", "c"])
    task = await first_values(js)
    assert not task.done()
    for key in ("a", "b", "c"):
        await js.send(key, key.encode())
    assert await task == [KeyChange("a", b"a"), KeyChange("b", b"b"), KeyChange("c", b"c"), None]


@pytest.mark.asyncio
async def test_messages_sent_before_the_stream_answered_count_toward_the_first_values() -> None:
    js = FakeJetStream(["a", "b"])
    original = js._api_request

    async def answer_after_a_message(subject: str, request: bytes, timeout: float) -> dict[str, Any]:
        await js.send("a")
        return await original(subject, request, timeout)

    js._api_request = answer_after_a_message  # type: ignore[method-assign]
    task = await listing(js)
    await js.send("b")
    assert await task == ["a", "b"]


@pytest.mark.asyncio
async def test_an_empty_bucket_ends_the_first_values_at_once_and_later_writes_follow() -> None:
    js = FakeJetStream([])
    async with aclosing(watch_keys(js, BUCKET)) as changes:
        assert await anext(changes) is None
        await js.send("late", b"x")
        assert await anext(changes) == KeyChange("late", b"x")
    assert js.subscription.unsubscribed == 1
    assert await list_keys(FakeJetStream([]), BUCKET) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("headers", [
    {"KV-Operation": "DEL"},
    {"KV-Operation": "PURGE"},
    {"Nats-Marker-Reason": "MaxAge"},
    {"Nats-Marker-Reason": "Purge"},
    {"Nats-Marker-Reason": "Remove"},
])
async def test_a_deleted_key_ends_the_wait_for_it_and_is_left_out_of_a_listing(headers: dict[str, str]) -> None:
    js = FakeJetStream(["a", "gone"])
    task = await listing(js)
    await js.send("a")
    await js.send("gone", b"", headers=headers)
    assert await task == ["a"]

    js = FakeJetStream(["gone"])
    task = await first_values(js)
    await js.send("gone", b"", headers=headers)
    assert await task == [KeyChange("gone", None), None]


@pytest.mark.asyncio
async def test_a_key_deleted_during_a_listing_is_left_out_and_one_written_again_is_listed_once() -> None:
    js = FakeJetStream(["a", "b", "c"])
    task = await listing(js)
    await js.send("a")
    await js.send("b")
    await js.delete("a")  # a later change of a, after the listing passed it
    await js.send("b")  # b rewritten: listed once
    await js.send("c")
    assert await task == ["b", "c"]


@pytest.mark.asyncio
async def test_an_unknown_server_marker_is_skipped_with_a_warning_but_ends_the_wait_for_its_key(
        caplog: pytest.LogCaptureFixture) -> None:
    js = FakeJetStream(["a", "odd"])
    caplog.set_level(logging.WARNING, logger=bucket_reads.__name__)
    task = await listing(js)
    await js.send("a")
    await js.send("odd", b"", headers={"Nats-Marker-Reason": "SomethingNew"})
    assert await task == ["a"]
    assert "event=bucket_read_marker_unknown" in caplog.text and "key=odd reason=SomethingNew" in caplog.text


@pytest.mark.asyncio
async def test_a_key_the_stream_dropped_by_age_is_no_longer_awaited(
        short_waits: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    # The first answer holds "aged"; when it never arrives, the stream is asked again and no longer holds it.
    js = FakeJetStream(["a", "aged"], ["a"])
    caplog.set_level(logging.INFO, logger=bucket_reads.__name__)
    task = await listing(js)
    await js.send("a")
    assert await task == ["a"]
    assert len(js.asked) == 2
    assert "event=bucket_read_keys_expired" in caplog.text and "dropped=1" in caplog.text


@pytest.mark.asyncio
async def test_a_key_dropped_by_age_stops_being_awaited_while_another_key_keeps_changing(
        monkeypatch: pytest.MonkeyPatch) -> None:
    # Changes more often than the quiet period must not put off asking the stream again
    # until the deadline: the waiting between them adds up.
    monkeypatch.setattr(bucket_reads, "QUIET_SECONDS", 0.05)
    monkeypatch.setattr(bucket_reads, "FIRST_VALUES_SECONDS", 5.0)
    js = FakeJetStream(["a", "aged"], ["a"])
    task = await listing(js)

    async def rewrite_a() -> None:
        while True:
            await js.send("a")
            await asyncio.sleep(0.005)

    writer = asyncio.create_task(rewrite_a())
    try:
        assert await asyncio.wait_for(task, 2.0) == ["a"]  # about one quiet period, far from the 5 s deadline
    finally:
        writer.cancel()
    assert len(js.asked) == 2


@pytest.mark.asyncio
async def test_a_key_the_stream_still_holds_is_awaited_after_a_quiet_period(short_waits: pytest.MonkeyPatch) -> None:
    js = FakeJetStream(["a", "slow"])
    task = await listing(js)
    await js.send("a")
    await asyncio.sleep(0.03)  # longer than the quiet period: the stream is asked again
    assert not task.done() and len(js.asked) >= 2
    await js.send("slow")
    assert await task == ["a", "slow"]


@pytest.mark.asyncio
async def test_a_listing_whose_keys_never_arrive_raises_and_unsubscribes(short_waits: pytest.MonkeyPatch) -> None:
    short_waits.setattr(bucket_reads, "FIRST_VALUES_SECONDS", 0.05)
    js = FakeJetStream(["a", "never"])
    task = await listing(js)
    await js.send("a")
    with pytest.raises(BucketReadTimedOut) as raised:
        await task
    assert (raised.value.bucket, raised.value.awaited, raised.value.received) == (BUCKET, 1, 1)
    assert raised.value.subject == f"{PREFIX}>"
    assert "waiting for 1 keys (never)" in str(raised.value)
    assert js.subscription.unsubscribed == 1


def test_a_timed_out_read_names_the_first_awaited_keys_in_order() -> None:
    error = BucketReadTimedOut(BUCKET, f"{PREFIX}>", {"g", "f", "e", "d", "c", "b", "a"}, 3)
    assert "waiting for 7 keys (a, b, c, d, e and 2 more); 3 messages arrived." in str(error)
    assert error.awaited == 7


@pytest.mark.asyncio
async def test_a_watch_whose_first_values_never_end_raises(short_waits: pytest.MonkeyPatch) -> None:
    short_waits.setattr(bucket_reads, "FIRST_VALUES_SECONDS", 0.05)
    js = FakeJetStream(["never"])

    async def read() -> None:
        async with aclosing(watch_keys(js, BUCKET)) as changes:
            async for _change in changes:
                pass

    with pytest.raises(BucketReadTimedOut):
        await asyncio.wait_for(read(), 2)  # a watch that stopped raising would wait for changes forever
    assert js.subscription.unsubscribed == 1


@pytest.mark.asyncio
async def test_the_readers_own_time_between_changes_does_not_count_toward_the_deadline(
        short_waits: pytest.MonkeyPatch) -> None:
    short_waits.setattr(bucket_reads, "FIRST_VALUES_SECONDS", 0.05)
    js = FakeJetStream(["a", "b"])
    seen: list[Optional[KeyChange]] = []

    async def read() -> None:
        async with aclosing(watch_keys(js, BUCKET)) as changes:
            async for change in changes:
                seen.append(change)
                if change is None:
                    return
                await asyncio.sleep(0.1)  # longer than the deadline: verifying a record, fetching a certificate

    task = asyncio.create_task(read())
    await js.answered.wait()
    await js.send("a")
    await js.send("b")
    await task
    assert seen == [KeyChange("a", b"v"), KeyChange("b", b"v"), None]


# -- the stream's key list, page by page (nats-server lists at most 100,000 subjects per reply) -------------

@pytest.mark.asyncio
async def test_a_key_list_longer_than_one_reply_is_read_in_pages_that_share_one_subject() -> None:
    keys = ["a", "b", "c", "d", "e", "f", "g"]
    js = FakeJetStream(keys, page_size=3)
    task = await listing(js)
    assert js.offsets == [0, 2, 4]  # a-c, c-e, e-g
    for key in keys[:-1]:
        await js.send(key)
    await settle()
    assert not task.done()  # g, on the last page, is awaited too
    await js.send("g")
    assert await task == keys


@pytest.mark.asyncio
async def test_a_reply_that_holds_every_subject_is_the_whole_list_even_at_the_servers_limit() -> None:
    js = FakeJetStream(["a", "b", "c"], page_size=3)
    task = await listing(js)
    for key in ("a", "b", "c"):
        await js.send(key)
    assert await task == ["a", "b", "c"]
    assert js.offsets == [0]


@pytest.mark.asyncio
async def test_a_key_written_before_a_page_boundary_between_two_pages_repeats_a_subject_and_skips_none() -> None:
    # "0" is written between the first and second page and sorts first, so every later
    # subject moves one place down the list: the second page starts one subject earlier.
    js = FakeJetStream(["a", "b", "c", "d", "e"], ["0", "a", "b", "c", "d", "e"], page_size=3)
    task = await listing(js)
    assert js.offsets == [0, 2, 4]  # a-c, b-d, d-e: each page holds the one before's last subject
    for key in ("a", "b", "c", "d"):
        await js.send(key)
    await settle()
    assert not task.done()
    await js.send("e")
    assert await task == ["a", "b", "c", "d", "e"]


@pytest.mark.asyncio
async def test_a_page_that_misses_the_one_before_s_last_subject_starts_the_list_over(
        caplog: pytest.LogCaptureFixture) -> None:
    # "a" is dropped by age between the first and second page. Pages that did not share a
    # subject would go on at offset 3, past "d" (now at 2), and the listing would not await it.
    js = FakeJetStream(["a", "b", "c", "d", "e"], ["b", "c", "d", "e"], page_size=3)
    caplog.set_level(logging.INFO, logger=bucket_reads.__name__)
    task = await listing(js)
    assert js.offsets == [0, 2, 0, 2]  # a-c, then d-e lacks c: b-d, d-e
    assert "event=bucket_read_pages_shifted" in caplog.text and "attempt=1 attempts=3" in caplog.text
    for key in ("b", "c", "e"):
        await js.send(key)
    await settle()
    assert not task.done()  # d is awaited
    await js.send("d")
    assert await task == ["b", "c", "e", "d"]


@pytest.mark.asyncio
async def test_a_key_list_that_loses_keys_between_pages_on_every_try_raises_and_unsubscribes(
        caplog: pytest.LogCaptureFixture) -> None:
    whole, shifted = ["a", "b", "c", "d", "e"], ["b", "c", "d", "e"]
    js = FakeJetStream(whole, shifted, whole, shifted, whole, shifted, page_size=3)
    caplog.set_level(logging.INFO, logger=bucket_reads.__name__)
    with pytest.raises(BucketKeyListShifted) as raised:
        await list_keys(js, BUCKET)
    assert (raised.value.bucket, raised.value.subject) == (BUCKET, f"{PREFIX}>")
    assert len(js.offsets) == 2 * bucket_reads.PAGE_ATTEMPTS
    assert caplog.text.count("event=bucket_read_pages_shifted") == bucket_reads.PAGE_ATTEMPTS
    assert js.subscription.unsubscribed == 1


@pytest.mark.asyncio
async def test_pages_too_short_to_share_a_subject_fail_the_read_instead_of_asking_forever() -> None:
    js = FakeJetStream(["a", "b", "c"], page_size=1)
    with pytest.raises(BucketKeyListShifted):
        await asyncio.wait_for(list_keys(js, BUCKET), 2)


class FakeConnection:
    """A NATS connection that answers each request with the next reply, for nats-py's own JetStream context."""

    def __init__(self, *replies: dict[str, Any]) -> None:
        self.replies = list(replies)
        self.requests: list[tuple[str, dict[str, Any], float]] = []

    async def request(self, subject: str, payload: bytes, timeout: float) -> Any:
        self.requests.append((subject, json.loads(payload), timeout))
        return SimpleNamespace(data=json.dumps(self.replies.pop(0)).encode())


@pytest.mark.asyncio
async def test_the_key_list_is_asked_through_nats_py_s_own_jetstream_request() -> None:
    """The read uses nats-py's private request helper (``stream_info`` sends no offset); this pins its use."""

    first = {"total": 3, "offset": 0, "limit": 2,
             "state": {"subjects": {f"{PREFIX}team_one.a": 1, f"{PREFIX}team_one.b": 1}}}
    second = {"total": 3, "offset": 1, "limit": 2,
              "state": {"subjects": {f"{PREFIX}team_one.b": 1, f"{PREFIX}team_one.c": 1}}}
    connection = FakeConnection(first, second)
    js = nats.js.JetStreamContext(connection, domain="hub")  # type: ignore[arg-type]
    assert await bucket_reads._held_keys(js, BUCKET, f"{PREFIX}team_one.>") == {"team_one.a", "team_one.b", "team_one.c"}
    assert connection.requests == [
        (f"$JS.hub.API.STREAM.INFO.KV_{BUCKET}", {"subjects_filter": f"{PREFIX}team_one.>", "offset": 0}, 5),
        (f"$JS.hub.API.STREAM.INFO.KV_{BUCKET}", {"subjects_filter": f"{PREFIX}team_one.>", "offset": 1}, 5),
    ]
    # A filter that matches nothing: the server leaves the subjects out and says none match.
    connection = FakeConnection({"total": 0, "offset": 0, "limit": 0, "state": {"messages": 0}})
    assert await bucket_reads._held_keys(nats.js.JetStreamContext(connection), BUCKET,  # type: ignore[arg-type]
                                         f"{PREFIX}>") == set()
    assert connection.requests[0][0] == f"$JS.API.STREAM.INFO.KV_{BUCKET}"
    # A missing stream raises nats-py's own error, as stream_info does.
    connection = FakeConnection({"error": {"code": 404, "err_code": 10059, "description": "stream not found"}})
    with pytest.raises(NotFoundError):
        await bucket_reads._held_keys(nats.js.JetStreamContext(connection), BUCKET, f"{PREFIX}>")  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_a_failed_stream_information_request_raises_and_unsubscribes() -> None:
    js = FakeJetStream(NatsTimeoutError())
    with pytest.raises(NatsTimeoutError):
        await list_keys(js, BUCKET)
    assert js.subscription.unsubscribed == 1


@pytest.mark.asyncio
async def test_closing_or_cancelling_a_watch_unsubscribes() -> None:
    js = FakeJetStream([])
    changes = watch_keys(js, BUCKET)
    assert await anext(changes) is None
    await changes.aclose()
    assert js.subscription.unsubscribed == 1

    js = FakeJetStream(["a"])

    async def read() -> None:
        async with aclosing(watch_keys(js, BUCKET)) as changes:
            async for _change in changes:
                pass

    task = asyncio.create_task(read())
    await js.answered.wait()
    await settle()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert js.subscription.unsubscribed == 1


@pytest.mark.asyncio
async def test_a_closed_connection_does_not_hide_the_reads_own_result() -> None:
    js = FakeJetStream(["a"], unsubscribe_error=ConnectionClosedError())
    task = await listing(js)
    await js.send("a")
    assert await task == ["a"]


@pytest.mark.asyncio
async def test_listings_and_watches_subscribe_as_nats_py_s_watch_does() -> None:
    js = FakeJetStream([])
    await list_keys(js, BUCKET)
    async with aclosing(watch_keys(js, BUCKET, "team_one.>")) as changes:
        await anext(changes)
    (listing_subject, listing_options), (watch_subject, watch_options) = js.subscribed
    common = {"stream": f"KV_{BUCKET}", "ordered_consumer": True, "deliver_policy": DeliverPolicy.LAST_PER_SUBJECT}
    assert listing_subject == f"{PREFIX}>" and watch_subject == f"{PREFIX}team_one.>"
    assert {name: listing_options[name] for name in common} == common
    assert {name: watch_options[name] for name in common} == common
    # A listing reads headers only and its consumer leaves the server soon after; a watch's stays.
    assert (listing_options["headers_only"], listing_options["inactive_threshold"]) == (True, None)
    assert (watch_options["headers_only"], watch_options["inactive_threshold"]) == (False, 300.0)
    # The stream is asked under the subscription's own filter.
    assert js.asked == [(f"KV_{BUCKET}", f"{PREFIX}>"), (f"KV_{BUCKET}", f"{PREFIX}team_one.>")]


@pytest.mark.asyncio
@pytest.mark.parametrize(("prefix", "subject"), [
    ("", f"{PREFIX}>"),
    ("team_one.", f"{PREFIX}team_one.>"),
    ("session.install-1.team_one.", f"{PREFIX}session.install-1.team_one.>"),
    ("team_one.agent-", f"{PREFIX}>"),  # not whole tokens: the whole bucket, then filtered
    ("team.*.", f"{PREFIX}>"),  # a wildcard never widens or narrows the server's filter
    ("team.>.", f"{PREFIX}>"),
    (".team.", f"{PREFIX}>"),
    ("team..", f"{PREFIX}>"),
])
async def test_a_prefix_of_whole_tokens_narrows_the_servers_filter(prefix: str, subject: str) -> None:
    js = FakeJetStream([])
    await list_keys(js, BUCKET, prefix)
    assert js.subscribed[0][0] == subject
    assert js.asked[0][1] == subject


@pytest.mark.asyncio
async def test_a_listing_keeps_only_keys_that_start_with_the_prefix() -> None:
    js = FakeJetStream(["team_one.agent-1", "team_one.lead", "team_one.agent-2"])
    task = await listing(js, "team_one.agent-")
    for key in ("team_one.agent-1", "team_one.lead", "team_one.agent-2"):
        await js.send(key)
    assert await task == ["team_one.agent-1", "team_one.agent-2"]


# -- StateRecords reads through this module ---------------------------------------------------------------

def agent_records(js: FakeJetStream) -> StateRecords:
    """StateRecords over the fake; a watch or listing uses neither the identity nor the trust store."""

    return StateRecords(js, lambda: None, None)  # type: ignore[arg-type, return-value]


@pytest.mark.asyncio
async def test_a_state_records_watch_says_caught_up_after_every_held_key_and_gives_deletions_as_none() -> None:
    js = FakeJetStream(["team_example.lead", "team_example.worker"], bucket="UA1_AGENTS")
    caught_up = asyncio.Event()
    seen: list[tuple[str, Optional[bytes]]] = []

    async def read() -> None:
        async for change in agent_records(js).watch("agent", team="team_example", caught_up=caught_up):
            seen.append(change)

    task = asyncio.create_task(read())
    await js.answered.wait()
    assert js.subscribed[0][0] == "$KV.UA1_AGENTS.>"
    await js.send("team_example.lead", b"{}")
    await settle()
    assert not caught_up.is_set()
    await js.send("team_example.worker", b"")  # an empty value reads as a deletion, as before
    await settle()
    assert caught_up.is_set()
    await js.delete("team_example.lead")
    await settle()
    assert seen == [("team_example.lead", b"{}"), ("team_example.worker", None), ("team_example.lead", None)]
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert js.subscription.unsubscribed == 1


@pytest.mark.asyncio
async def test_closing_a_state_records_watch_between_changes_unsubscribes_at_once() -> None:
    # The watch is suspended at a change it gave, so closing it does not pass through the
    # inner read; StateRecords.watch closes that one itself (aclosing), so the subscription
    # goes now instead of whenever the inner generator is collected.
    js = FakeJetStream(["team_example.lead"], bucket="UA1_AGENTS")
    changes = agent_records(js).watch("agent", team="team_example")
    reading = asyncio.ensure_future(anext(changes))
    await js.answered.wait()
    await js.send("team_example.lead", b"{}")
    assert await reading == ("team_example.lead", b"{}")
    await changes.aclose()
    assert js.subscription.unsubscribed == 1


@pytest.mark.asyncio
async def test_cancelling_a_task_that_reads_a_state_records_watch_unsubscribes_at_once() -> None:
    js = FakeJetStream(["team_example.lead"], bucket="UA1_AGENTS")

    async def read() -> None:
        async for _change in agent_records(js).watch("agent", team="team_example"):
            pass

    task = asyncio.create_task(read())
    await js.answered.wait()
    await settle()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert js.subscription.unsubscribed == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [NatsTimeoutError(), NotFoundError(code=404, description="stream not found")])
async def test_a_state_records_listing_raises_instead_of_reading_a_failed_read_as_empty(error: Exception) -> None:
    # A missing bucket too: the test cleanup (protocol1_team_support) relies on NotFoundError reaching it.
    js = FakeJetStream(error, bucket="UA1_PLACEMENT")
    with pytest.raises(type(error)):
        await agent_records(js).keys("placement", "team_example.", team="team_example")
    js = FakeJetStream([], bucket="UA1_PLACEMENT")
    assert await agent_records(js).keys("placement", "team_example.", team="team_example") == []
    assert js.subscribed[0][0] == "$KV.UA1_PLACEMENT.team_example.>"


@pytest.mark.asyncio
@pytest.mark.parametrize("timeout_exc", [NatsTimeoutError(), asyncio.TimeoutError()])
async def test_watch_keys_and_subjects_page_recover_from_single_transient_timeout(
    timeout_exc: Exception,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A3: idempotent watch_keys subscribe and _subjects_page stream_info recover from a single transient timeout with WARNING logs."""

    monkeypatch.setattr(bucket_reads, "KV_TIMEOUT_RETRY_DELAY_SECONDS", 0.001)
    js = FakeJetStream(timeout_exc, ["a"])
    sub_attempts = 0
    orig_subscribe = js.subscribe

    async def flaky_subscribe(subject: str, **options: Any) -> FakeSubscription:
        nonlocal sub_attempts
        sub_attempts += 1
        if sub_attempts == 1:
            raise timeout_exc
        return await orig_subscribe(subject, **options)

    js.subscribe = flaky_subscribe  # type: ignore[method-assign]
    with caplog.at_level(logging.WARNING, logger=bucket_reads.__name__):
        task = await listing(js)
        await js.send("a")
        assert await task == ["a"]
    assert sub_attempts == 2
    assert len(js.asked) == 2
    retry_logs = [r.getMessage() for r in caplog.records if "event=protocol1_kv_timeout_retry" in r.getMessage()]
    assert len(retry_logs) == 2
    assert any("action=subscribe" in m for m in retry_logs)
    assert any("action=stream_info" in m for m in retry_logs)


@pytest.mark.asyncio
async def test_kv_read_timeout_retry_exhausts_after_one_retry_and_skips_closed_or_draining(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A3: transient timeout retry caps at 1 retry with exhausted WARNING log, and never retries when NATS connection is closed or draining."""

    monkeypatch.setattr(bucket_reads, "KV_TIMEOUT_RETRY_DELAY_SECONDS", 0.001)

    # 1. Persistent timeout exhausts after 1 retry (2 total attempts) and unsubscribes.
    js_exhaust = FakeJetStream(NatsTimeoutError())
    with caplog.at_level(logging.WARNING, logger=bucket_reads.__name__), pytest.raises(NatsTimeoutError):
        await list_keys(js_exhaust, BUCKET)
    assert len(js_exhaust.asked) == 2
    assert js_exhaust.subscription.unsubscribed == 1
    assert any("event=protocol1_kv_timeout_retry" in r.getMessage() for r in caplog.records)
    assert any("event=protocol1_kv_timeout_exhausted" in r.getMessage() for r in caplog.records)

    # 2. Closed or draining connection never retries TimeoutError at all (1 attempt only).
    for flag in ("is_closed", "is_draining"):
        caplog.clear()
        js_closing = FakeJetStream(NatsTimeoutError(), ["a"])
        js_closing._nc = SimpleNamespace(is_closed=(flag == "is_closed"), is_draining=(flag == "is_draining"))  # type: ignore[attr-defined]
        with caplog.at_level(logging.WARNING, logger=bucket_reads.__name__), pytest.raises(NatsTimeoutError):
            await list_keys(js_closing, BUCKET)
        assert len(js_closing.asked) == 1
        assert "event=protocol1_kv_timeout_retry" not in caplog.text


@pytest.mark.asyncio
async def test_empty_subject_page_with_nonzero_total_raises_shifted_instead_of_value_error() -> None:
    empty_with_total = {"total": 5, "offset": 0, "limit": 0, "state": {"subjects": {}}}
    connection = FakeConnection(*(empty_with_total for _ in range(bucket_reads.PAGE_ATTEMPTS)))
    js = nats.js.JetStreamContext(connection)  # type: ignore[arg-type]
    with pytest.raises(BucketKeyListShifted):
        await bucket_reads._held_keys(js, BUCKET, f"{PREFIX}>")
    assert len(connection.requests) == bucket_reads.PAGE_ATTEMPTS


# -- #117: Cancellation boundary and follow-loop cancellation guards --------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["watch_keys", "state_watch", "state_watch_revisions"])
@pytest.mark.parametrize("unsub_error", [ConnectionClosedError(), OSError("socket reset"), RuntimeError("broken pipe")])
async def test_cancelling_watch_preserves_cancelled_error_when_unsubscribe_raises(
    mode: str,
    unsub_error: Exception,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Cancelling watch_keys / StateRecords.watch / watch_revisions must never replace CancelledError with unsubscribe errors.

    ``ConnectionClosedError`` guards the existing closed-connection suppression path, while
    non-closed transport errors (``OSError`` / ``RuntimeError``) exercise the #117
    cancellation-preservation fix in ``_unsubscribe``.
    """

    js = FakeJetStream(["team_example.lead"], bucket="UA1_AGENTS", unsubscribe_error=unsub_error)
    records = agent_records(js)

    async def _read_in_flight() -> None:
        if mode == "watch_keys":
            async with aclosing(watch_keys(js, "UA1_AGENTS")) as changes:
                async for _ in changes:
                    pass
        elif mode == "state_watch":
            async with aclosing(records.watch("agent", team="team_example")) as changes:
                async for _ in changes:
                    pass
        else:
            async with aclosing(records.watch_revisions("agent", team="team_example")) as changes:
                async for _ in changes:
                    pass

    with caplog.at_level(logging.WARNING, logger=bucket_reads.__name__):
        task = asyncio.create_task(_read_in_flight())
        await js.answered.wait()
        await settle()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=2.0)

    assert js.subscription.unsubscribed == 1
    if not isinstance(unsub_error, ConnectionClosedError):
        assert "event=bucket_read_unsubscribe_failed_on_cancel" in caplog.text


@pytest.mark.asyncio
async def test_non_cancelling_unexpected_unsubscribe_error_still_raises() -> None:
    """Normal (non-cancelling) aclose suppresses closed/draining/bad-sub errors but still surfaces unexpected errors."""

    js_unexpected = FakeJetStream([], unsubscribe_error=RuntimeError("unexpected teardown bug"))
    changes = watch_keys(js_unexpected, BUCKET)
    assert await anext(changes) is None
    with pytest.raises(RuntimeError, match="unexpected teardown bug"):
        await changes.aclose()
    assert js_unexpected.subscription.unsubscribed == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("unsub_error", "cancel_watch", "expect_exc"),
    [
        (ConnectionClosedError(), True, asyncio.CancelledError),
        (OSError("socket reset"), True, asyncio.CancelledError),
        (asyncio.CancelledError(), True, asyncio.CancelledError),
        (ConnectionClosedError(), False, None),
        (RuntimeError("unexpected teardown bug"), False, RuntimeError),
    ],
)
async def test_unsubscribe_cancels_jsi_background_tasks_on_error_and_cancel(
    unsub_error: BaseException,
    cancel_watch: bool,
    expect_exc: Optional[type[BaseException]],
) -> None:
    """FA-1: _unsubscribe always cancels nats-py _hbtask/_fctask even when unsubscribe raises or is cancelled."""

    js = FakeJetStream([], unsubscribe_error=unsub_error)

    async def activity_check() -> None:
        await asyncio.Event().wait()

    async def check_flow_control_response() -> None:
        await asyncio.Event().wait()

    hb_task = asyncio.create_task(activity_check())
    fc_task = asyncio.create_task(check_flow_control_response())
    js.subscription._sub = SimpleNamespace(  # type: ignore[attr-defined]
        _jsi=SimpleNamespace(_hbtask=hb_task, _fctask=fc_task),
    )
    try:
        if cancel_watch:
            async def _read() -> None:
                async with aclosing(watch_keys(js, BUCKET)) as changes:
                    async for _ in changes:
                        pass

            task = asyncio.create_task(_read())
            await js.answered.wait()
            await settle()
            assert not hb_task.done() and not fc_task.done()
            task.cancel()
            assert expect_exc is not None
            with pytest.raises(expect_exc):
                await asyncio.wait_for(task, timeout=2.0)
        else:
            changes = watch_keys(js, BUCKET)
            assert await anext(changes) is None
            assert not hb_task.done() and not fc_task.done()
            if expect_exc is None:
                await changes.aclose()
            else:
                with pytest.raises(expect_exc):
                    await changes.aclose()

        await settle()
        assert hb_task.done() and hb_task.cancelled()
        assert fc_task.done() and fc_task.cancelled()
        assert js.subscription.unsubscribed == 1
    finally:
        for bg in (hb_task, fc_task):
            if not bg.done():
                bg.cancel()
        await asyncio.gather(hb_task, fc_task, return_exceptions=True)


@pytest.mark.asyncio
async def test_cancelling_follow_loops_while_handling_record_unsubscribes_immediately_without_loop_errors() -> None:
    """C03: cancelling follow_contract, TeamAgents._follow, or PlacedConsumers._follow while handling a record closes the watch immediately."""

    from custom_transport.protocol1.host_runtime import MessageHost
    from custom_transport.protocol1.team_agents import TeamAgents
    from installation_authority.placements import PlacedConsumers

    loop = asyncio.get_running_loop()
    loop_errors: list[dict[str, Any]] = []
    previous_handler = loop.get_exception_handler()
    loop.set_exception_handler(lambda _loop, ctx: loop_errors.append(ctx))
    try:
        # 1. MessageHost.follow_contract cancelled while _contract_record is awaiting.
        js1 = FakeJetStream(["team-services"], bucket="UA1_HOSTS", unsubscribe_error=OSError("closed socket"))
        handling1 = asyncio.Event()

        async def _slow_contract_record(_key: str, _raw: bytes, _runtime: str) -> None:
            handling1.set()
            await asyncio.Event().wait()

        host = MessageHost.__new__(MessageHost)
        host.records = StateRecords(js1, lambda: None, None)  # type: ignore[arg-type, return-value]
        host.live = SimpleNamespace()  # type: ignore[assignment]
        host.profile = SimpleNamespace(runtime="agent-worker")  # type: ignore[assignment]
        host.logger = logging.getLogger("test.follow_contract.c03")
        host._contract_record = _slow_contract_record  # type: ignore[method-assign]

        task1 = asyncio.create_task(host.follow_contract())
        await js1.answered.wait()
        await js1.send("team-services", b"{}")
        await asyncio.wait_for(handling1.wait(), timeout=2.0)
        task1.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task1, timeout=2.0)
        assert js1.subscription.unsubscribed == 1

        # 2. TeamAgents._follow cancelled while _accept is awaiting.
        js2 = FakeJetStream(["host-1"], bucket="UA1_HOSTS", unsubscribe_error=OSError("closed socket"))
        handling2 = asyncio.Event()

        async def _slow_accept(_record: str, _key: str, _raw: bytes, _held: Any) -> None:
            handling2.set()
            await asyncio.Event().wait()

        team_host = SimpleNamespace(
            records=StateRecords(js2, lambda: None, None),  # type: ignore[arg-type, return-value]
            clock=lambda: None,
        )
        reader = TeamAgents(team_host, "team_example", recheck_seconds=5.0)
        reader._accept = _slow_accept  # type: ignore[method-assign]
        stop2 = asyncio.Event()
        task2 = asyncio.create_task(reader._follow("host", ">", {}, asyncio.Event(), stop2))
        await js2.answered.wait()
        await js2.send("host-1", b"{}")
        await asyncio.wait_for(handling2.wait(), timeout=2.0)
        task2.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task2, timeout=2.0)
        assert js2.subscription.unsubscribed == 1

        # 3. PlacedConsumers._follow (through _watch_events -> watch_revisions) cancelled while _ensure is awaiting.
        js3 = FakeJetStream(["team_example.agent-1"], bucket="UA1_PLACEMENT", unsubscribe_error=OSError("closed socket"))
        handling3 = asyncio.Event()

        async def _slow_ensure(_team: str, _agent: str) -> None:
            handling3.set()
            await asyncio.Event().wait()

        placed = PlacedConsumers(
            StateRecords(js3, lambda: None, None),  # type: ignore[arg-type, return-value]
            SimpleNamespace(),  # type: ignore[arg-type]
            verify=lambda _raw: None,  # type: ignore[arg-type, return-value]
            teams=["team_example"],
            retry_seconds=5.0,
        )
        placed._verifies = lambda *_args: True  # type: ignore[method-assign]
        placed._ensure = _slow_ensure  # type: ignore[method-assign]
        stop3 = asyncio.Event()
        task3 = asyncio.create_task(placed._follow("team_example", stop3))
        await js3.answered.wait()
        await js3.send("team_example.agent-1", b"{}")
        await asyncio.wait_for(handling3.wait(), timeout=2.0)
        task3.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task3, timeout=2.0)
        assert js3.subscription.unsubscribed == 1

        await settle()
        assert loop_errors == []
    finally:
        loop.set_exception_handler(previous_handler)


class _CancelReplacingWatchRecords:
    """Fake StateRecords whose watch catches CancelledError and raises a non-CancelledError Exception."""

    def __init__(self, replacement: Exception) -> None:
        self._replacement = replacement
        self.entered = asyncio.Event()
        self.calls = 0

    async def watch(self, *args: Any, **kwargs: Any):
        del args, kwargs
        self.calls += 1
        self.entered.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            raise self._replacement
        yield ("", None)  # pragma: no cover

    async def watch_revisions(self, *args: Any, **kwargs: Any):
        del args, kwargs
        self.calls += 1
        self.entered.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            raise self._replacement
        yield ("", 0, None)  # pragma: no cover


@pytest.mark.asyncio
async def test_follow_and_sibling_watch_loops_reraise_cancellation_before_state_changes(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A3/C04: every guarded follow/watch retry loop logs and re-raises CancelledError when current_task().cancelling() > 0."""

    from access_control.remote_access import RemoteBlockListWatcher
    from custom_agents.agent_host import AgentProcessHost
    from custom_transport.protocol1.host_partitions import HostPartitionTracker
    from custom_transport.protocol1.host_runtime import MessageHost
    from custom_transport.protocol1.team_agents import TeamAgents
    from custom_transport.protocol1.trust_reader import TrustReader
    from installation_authority.placements import PlacedConsumers, ReleasedPartitionWatcher
    from team_services.partitions import PartitionService

    async def _assert_reraises_cancel(coro: Any, entered: asyncio.Event) -> None:
        task = asyncio.create_task(coro)
        await asyncio.wait_for(entered.wait(), timeout=2.0)
        await settle()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=2.0)

    with caplog.at_level(logging.WARNING):
        # 1. MessageHost.follow_contract
        rec = _CancelReplacingWatchRecords(OSError("socket broken"))
        host = MessageHost.__new__(MessageHost)
        host.records = rec  # type: ignore[assignment]
        host.live = SimpleNamespace()  # type: ignore[assignment]
        host.profile = SimpleNamespace(runtime="worker-1")  # type: ignore[assignment]
        host.logger = logging.getLogger("test.guard.follow_contract")
        await _assert_reraises_cancel(host.follow_contract(), rec.entered)
        assert rec.calls == 1
        assert "event=protocol1_contract_watch_cancelled_with_error" in caplog.text

        # 2. TeamAgents._follow (must NOT clear _pending when cancelling!)
        rec = _CancelReplacingWatchRecords(RuntimeError("watch broke"))
        ta = TeamAgents(SimpleNamespace(records=rec, clock=lambda: None), "team_example", recheck_seconds=5.0)
        ta._pending[("host", "h1")] = b"keep-me"
        await _assert_reraises_cancel(ta._follow("host", ">", {}, asyncio.Event(), asyncio.Event()), rec.entered)
        assert rec.calls == 1
        assert ("host", "h1") in ta._pending
        assert "event=team_agents_watch_cancelled_with_error" in caplog.text

        # 3. HostPartitionTracker.run
        rec = _CancelReplacingWatchRecords(RuntimeError("watch broke"))
        tracker = HostPartitionTracker(
            SimpleNamespace(
                records=rec,
                live=SimpleNamespace(trust=SimpleNamespace(store=SimpleNamespace(partition_count=4))),
                profile=SimpleNamespace(runtime="worker-1"),
            ),
            "team_example",
            watch_retry_seconds=5.0,
        )
        await _assert_reraises_cancel(tracker.run(asyncio.Event()), rec.entered)
        assert rec.calls == 1
        assert "event=host_partition_watch_cancelled_with_error" in caplog.text

        # 4. TrustReader._watch_pattern with a closed-connection error (C04: must NOT detach or set connection_lost!)
        rec = _CancelReplacingWatchRecords(ConnectionClosedError())
        detached = False
        tr = TrustReader.__new__(TrustReader)
        tr.reader_id = "reader-1"
        tr.records = rec  # type: ignore[assignment]
        tr.logger = logging.getLogger("test.guard.trust_reader")
        tr._is_connection_closed = lambda: False  # type: ignore[method-assign]
        tr._looks_closed_error = lambda _err: True  # type: ignore[method-assign]

        def _mark_detached() -> None:
            nonlocal detached
            detached = True

        tr.detach_connection = _mark_detached  # type: ignore[method-assign]
        connection_lost = asyncio.Event()
        await _assert_reraises_cancel(
            tr._watch_pattern("certificate", "host.>", asyncio.Event(), connection_lost),
            rec.entered,
        )
        assert rec.calls == 1
        assert detached is False
        assert not connection_lost.is_set()
        assert "event=trust_reader_watch_cancelled_with_error" in caplog.text

        # 5. PlacedConsumers._follow
        rec = _CancelReplacingWatchRecords(RuntimeError("watch broke"))
        placed = PlacedConsumers(
            rec,  # type: ignore[arg-type]
            SimpleNamespace(),  # type: ignore[arg-type]
            verify=lambda _raw: None,  # type: ignore[arg-type, return-value]
            teams=["team_example"],
            retry_seconds=5.0,
        )
        await _assert_reraises_cancel(placed._follow("team_example", asyncio.Event()), rec.entered)
        assert rec.calls == 1
        assert "event=placement_watch_cancelled_with_error" in caplog.text

        # 6. ReleasedPartitionWatcher._follow
        rec = _CancelReplacingWatchRecords(RuntimeError("watch broke"))
        released = ReleasedPartitionWatcher(
            rec,  # type: ignore[arg-type]
            verify=lambda _raw: None,  # type: ignore[arg-type, return-value]
            on_host_lost=lambda _r: asyncio.sleep(0),  # type: ignore[arg-type]
            teams=["team_example"],
            retry_seconds=5.0,
        )
        await _assert_reraises_cancel(released._follow("team_example", asyncio.Event()), rec.entered)
        assert rec.calls == 1
        assert "event=authority_release_watch_cancelled_with_error" in caplog.text

        # 7. PartitionService._watch_hosts / _watch_revocations / _watch_certificates
        for method_name, expected_event in (
            ("_watch_hosts", "partition_host_watch_cancelled_with_error"),
            ("_watch_revocations", "partition_revocations_watch_cancelled_with_error"),
            ("_watch_certificates", "partition_cert_watch_cancelled_with_error"),
        ):
            rec = _CancelReplacingWatchRecords(RuntimeError("watch broke"))
            ps = PartitionService.__new__(PartitionService)
            ps.records = rec  # type: ignore[assignment]
            ps.team = "team_example"
            ps.installation = "install_example"
            ps.logger = logging.getLogger(f"test.guard.{method_name}")
            ps._woke = asyncio.Event()
            await _assert_reraises_cancel(getattr(ps, method_name)(asyncio.Event()), rec.entered)
            assert rec.calls == 1
            assert f"event={expected_event}" in caplog.text

        # 8. RemoteBlockListWatcher.run
        rec = _CancelReplacingWatchRecords(RuntimeError("watch broke"))
        bl = RemoteBlockListWatcher(
            team_id="team_example",
            records_fn=lambda: rec,  # type: ignore[arg-type, return-value]
            state=SimpleNamespace(),  # type: ignore[arg-type]
            retry_delay_seconds=5.0,
        )
        await _assert_reraises_cancel(bl.run(asyncio.Event()), rec.entered)
        assert rec.calls == 1
        assert "event=remote_block_list_watch_cancelled_with_error" in caplog.text

        # 9. AgentProcessHost._supervise (swallow only the first cancellation and wait with
        #    asyncio.wait + stop_event cleanup so removing reraise_if_cancelling fails fast instead of hanging)
        entered = asyncio.Event()
        supervise_calls = 0

        async def _cancel_replacing_step() -> None:
            nonlocal supervise_calls
            supervise_calls += 1
            entered.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                if supervise_calls == 1:
                    raise RuntimeError("step swallowed cancel")
                raise

        aph = AgentProcessHost.__new__(AgentProcessHost)
        aph.stop_event = asyncio.Event()
        aph.profile = SimpleNamespace(runtime="agent-worker")  # type: ignore[assignment]
        aph.logger = logging.getLogger("test.guard.supervise")
        supervise_task = asyncio.create_task(aph._supervise("follow_contract", _cancel_replacing_step))
        try:
            await asyncio.wait_for(entered.wait(), timeout=2.0)
            await settle()
            supervise_task.cancel()
            done, _ = await asyncio.wait({supervise_task}, timeout=0.4)
            assert supervise_task in done, "_supervise did not re-raise cancellation promptly"
            with pytest.raises(asyncio.CancelledError):
                supervise_task.result()
        finally:
            aph.stop_event.set()
            if not supervise_task.done():
                supervise_task.cancel()
                await asyncio.gather(supervise_task, return_exceptions=True)
        assert supervise_calls == 1
        assert "event=agent_host_step_cancelled_with_error" in caplog.text
