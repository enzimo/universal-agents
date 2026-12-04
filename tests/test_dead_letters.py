"""Set-aside (dead-letter) messages, the team lead's report on them, and stopped receivers.

Since 0.8.1 a receiver ends a message it cannot read or handle on its last
allowed delivery. Before ending it, the receiver now copies it to the
dead-letter stream (kept three days), the team lead tells administrators in
their Inbox and the owner's chat, and a receive loop that ends anyway is shown
on the Status page. Fake NATS objects here; ``test_live_undecodable_messages``
checks the copies against a real server.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from custom_agents.status_findings import agent_status_findings
from custom_messages.contracts.status_v1 import StatusSeverity
from custom_transport.base import FetchPolicy
from custom_transport.dead_letters import (
    HEADER_COPY_ID,
    HEADER_MESSAGE_CLASS,
    HEADER_REASON,
    HEADER_RECEIVER,
    HEADER_RAW_SUBJECT,
    REASON_HANDLER_FAILED,
    REASON_UNDECODABLE,
    StoppedReceiver,
)
from custom_transport.nats_adapter import NatsTransportConfig
from custom_transport.nats_pull import ENDED, RETURNED, PullRunner, return_or_end
from custom_transport.nats_topology import (
    DEAD_LETTER_MAX_AGE_SECONDS,
    DEAD_LETTER_MAX_BYTES,
    NatsStreamTopology,
)
from custom_transport.subjects import NatsSubjectMapper
from release_version import release_version
from tests.test_nats_pull_delivery import (
    _adapter,
    _failing_runner,
    _JsMessage,
    _run_briefly,
    _Subscription,
    _valid_envelope_json,
)

# -- Ending a message copies it first -------------------------------------------------


@pytest.mark.asyncio
async def test_a_message_is_set_aside_only_on_its_last_delivery() -> None:
    set_aside = AsyncMock(return_value=True)
    early, last = _JsMessage("early", delivered=2), _JsMessage("last", delivered=5)

    assert await return_or_end(early, max_deliver=5, set_aside=set_aside) == RETURNED
    set_aside.assert_not_awaited()
    assert await return_or_end(last, max_deliver=5, set_aside=set_aside) == ENDED
    set_aside.assert_awaited_once()
    assert last.terminated


@pytest.mark.asyncio
async def test_a_message_still_ends_when_setting_it_aside_fails() -> None:
    last = _JsMessage("last", delivered=3)

    outcome = await return_or_end(last, max_deliver=3, set_aside=AsyncMock(side_effect=RuntimeError("down")))

    assert outcome == ENDED and last.terminated


@pytest.mark.asyncio
async def test_a_handler_that_fails_on_the_last_delivery_sets_the_message_aside() -> None:
    last = _JsMessage("bad", delivered=5)
    runner = _failing_runner(_Subscription([[last]]), fail_on={"bad"}, handled=[], max_deliver=5)
    calls: list[tuple] = []

    async def set_aside(message, reason, error) -> bool:
        calls.append((message.name, reason, error))
        return True

    runner._set_aside = set_aside
    await _run_briefly(runner)

    assert calls == [("bad", REASON_HANDLER_FAILED, "RuntimeError")]
    assert last.terminated


# -- The copy -------------------------------------------------------------------------


class _PublishingJetStream:
    def __init__(self, error: Exception | None = None) -> None:
        self.published: list[tuple[str, bytes, dict]] = []
        self.error = error

    async def publish(self, subject, payload, headers=None):
        if self.error is not None:
            raise self.error
        self.published.append((subject, payload, dict(headers or {})))


@pytest.mark.asyncio
async def test_an_unreadable_message_is_copied_with_why_and_from_where(caplog) -> None:
    import json

    document = _valid_envelope_json()
    document["msg_content"] = {"message_class": "FutureMessageV9", "secret_detail": "do-not-log-me"}
    payload = json.dumps(document).encode()
    adapter = _adapter()
    adapter._js = _PublishingJetStream()
    adapter._nc = SimpleNamespace(max_payload=1024 * 1024, is_connected=True)
    message = _JsMessage("unknown", data=payload, delivered=5, subject="team_t.agent.agent_a.work")
    message.headers = {"Nats-Msg-Id": "original-id", "trace": "t-1"}
    message.metadata.stream = "TEAM_T_WORK"

    with caplog.at_level(logging.WARNING, logger="test.adapter"):
        await adapter._decode_or_settle(
            message,
            subscription_name="mailbox",
            logical_route="agent_a",
            max_deliver=5,
            ack_wait_seconds=30.0,
            jetstream=True,
        )

    [(raw_subject, copied, original_headers), (subject, diagnostic_body, headers)] = adapter._js.published
    assert raw_subject == adapter.mapper.dead_letter_raw_subject(headers[HEADER_COPY_ID])
    assert subject == adapter.mapper.dead_letter_notice_subject(headers[HEADER_COPY_ID])
    assert copied == payload
    assert original_headers == {"trace": "t-1"}
    assert diagnostic_body == b""
    assert headers[HEADER_RAW_SUBJECT] == raw_subject
    assert headers["Nats-Msg-Id"] == f"dead-letter:{headers[HEADER_COPY_ID]}"
    assert headers[HEADER_REASON] == REASON_UNDECODABLE
    assert headers[HEADER_MESSAGE_CLASS] == "FutureMessageV9"
    assert headers[HEADER_RECEIVER] == "mailbox"
    assert headers["UA-Release"] == release_version()
    assert headers["message_id"] == document["msg_header"]["message_id"]
    assert message.terminated
    text = next(r.getMessage() for r in caplog.records if "event=nats_message_dead_lettered" in r.getMessage())
    assert "do-not-log-me" not in text


@pytest.mark.asyncio
async def test_a_copy_that_cannot_be_stored_is_logged_and_the_message_still_ends(caplog) -> None:
    adapter = _adapter()
    adapter._js = _PublishingJetStream(error=RuntimeError("stream full"))
    adapter._nc = SimpleNamespace(max_payload=1024 * 1024, is_connected=True)
    message = _JsMessage("garbage", data=b"{not json", delivered=5)

    with caplog.at_level(logging.ERROR, logger="test.adapter"):
        await adapter._decode_or_settle(
            message, subscription_name="mailbox", logical_route="agent_a", max_deliver=5,
            ack_wait_seconds=30.0, jetstream=True,
        )

    assert message.terminated
    assert any("event=nats_dead_letter_failed" in r.getMessage() for r in caplog.records)


def test_diagnostics_and_raw_messages_have_distinct_subjects() -> None:
    mapper = NatsSubjectMapper(team_id="team_t")

    assert mapper.dead_letter_raw_subject("copy-1") == "team_t.deadletter.raw.copy-1"
    assert mapper.dead_letter_notice_subject("copy-1") == "team_t.deadletter.notice.copy-1"
    assert mapper.dead_letter_notice_subjects() == "team_t.deadletter.notice.*"


def test_the_dead_letter_stream_keeps_copies_three_days_within_a_size_limit() -> None:
    from nats.js.api import RetentionPolicy

    topology = NatsStreamTopology(NatsTransportConfig(), NatsSubjectMapper(team_id="team_t"))
    streams = {stream.name: stream for stream in topology.specifications()}
    dead_letters = streams[topology.mapper.dead_letter_stream_name()]

    assert dead_letters.subjects == ["team_t.deadletter.>"]
    assert dead_letters.retention is RetentionPolicy.LIMITS
    assert dead_letters.max_age == DEAD_LETTER_MAX_AGE_SECONDS == 3 * 24 * 60 * 60
    assert dead_letters.max_bytes == DEAD_LETTER_MAX_BYTES
    assert dead_letters.max_msgs_per_subject == 1
    # No other stream may claim the copies' subjects.
    others = [s for name, s in streams.items() if name != dead_letters.name]
    assert not any(subject.startswith("team_t.deadletter") for stream in others for subject in stream.subjects)


# -- A receive loop that stops --------------------------------------------------------


def _runner_that_reports(stopped: list) -> PullRunner:
    return PullRunner(
        name="mailbox",
        jetstream=None,
        stream_name="S",
        consumer_config=SimpleNamespace(durable_name="d", max_deliver=5),
        policy=FetchPolicy.CONTINUOUS,
        ready=lambda: True,
        callback=AsyncMock(),
        is_closing=lambda: False,
        logger=logging.getLogger("test.pull"),
        on_stopped=lambda name, error: stopped.append((name, type(error).__name__ if error else None)),
    )


@pytest.mark.asyncio
async def test_a_loop_that_ends_on_its_own_is_reported_and_not_restarted(caplog) -> None:
    stopped: list = []
    runner = _runner_that_reports(stopped)

    async def broken() -> None:
        raise RuntimeError("a defect in the loop")

    task = asyncio.create_task(broken())
    await asyncio.gather(task, return_exceptions=True)
    with caplog.at_level(logging.ERROR, logger="test.pull"):
        runner._loop_done(task)

    assert stopped == [("mailbox", "RuntimeError")]
    assert any("event=nats_pull_loop_stopped" in r.getMessage() for r in caplog.records)


@pytest.mark.asyncio
async def test_a_loop_asked_to_stop_is_not_reported() -> None:
    stopped: list = []
    runner = _runner_that_reports(stopped)
    runner._subscription = _Subscription([])
    runner._task = asyncio.create_task(runner._run())
    runner._task.add_done_callback(runner._loop_done)

    await asyncio.sleep(0.05)
    await runner.unsubscribe()
    await asyncio.sleep(0)

    assert stopped == []


def test_agents_and_the_gateway_show_a_stopped_receiver_as_a_problem() -> None:
    receiver = StoppedReceiver(subscription="mailbox", stopped_at=datetime.now(timezone.utc), error_type="KeyError")
    agent = SimpleNamespace(
        named_agent_type="TeamArchitect", name="Nova", team_id="team_t", is_team_lead=True,
        _memory_graph_degraded_reason="", _skill_catalog_runtime_state=SimpleNamespace(last_error=""),
        _strands_parts=SimpleNamespace(sync=SimpleNamespace(servers=SimpleNamespace(failures=lambda: {}))),
        team_comms=SimpleNamespace(nats_adapter=SimpleNamespace(stopped_receivers=lambda: (receiver,))),
    )

    [finding] = [item for item in agent_status_findings(agent) if item.finding_id.startswith("receiver_stopped")]

    assert finding.severity is StatusSeverity.PROBLEM
    assert finding.finding_id == "receiver_stopped:TeamArchitect (Nova):mailbox"
    assert "KeyError" in (finding.details or "")


@pytest.mark.asyncio
async def test_the_gateway_status_page_lists_its_own_stopped_receivers(tmp_path) -> None:
    from tests.test_status_page import _config, _page

    page = _page(_config(tmp_path))
    receiver = StoppedReceiver(subscription="gateway_responses", stopped_at=datetime.now(timezone.utc), error_type=None)
    page._stopped_receivers = lambda: (receiver,)

    report = await page.report()

    assert "receiver_stopped:Gateway:gateway_responses" in [finding.finding_id for finding in report.findings]

