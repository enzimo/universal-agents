"""The dead-letter watches must not keep a stopping process from closing its NATS connection.

Runs against a real nats-server: the defect was in how the client library counts the messages a
pull took off its queue, which a stand-in would not show.
"""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import nats
import pytest
from nats.js.api import ConsumerConfig

from custom_transport.protocol1.dead_letters import (
    DeliveryAdvisoryWatch,
    dlq_advisory_stream_name,
    dlq_advisory_team_consumer_name,
    dlq_notice_consumer_name,
    dlq_stream_name,
)
from team_services.dead_letters import DeadLetterService
from tests.live_nats_support import find_nats_server_binary
from tests.own_nats_server import own_nats_server

TEAM = "alpha"
pytestmark = pytest.mark.skipif(find_nats_server_binary() is None, reason="nats-server binary is not installed")


def _notice_watch(nc: Any) -> tuple[str, str, Any]:
    service = DeadLetterService(
        team_id=TEAM,
        live_fn=lambda: SimpleNamespace(nc=nc),  # type: ignore[arg-type, return-value]
        access_repository=SimpleNamespace(),  # type: ignore[arg-type]
        people=SimpleNamespace(),  # type: ignore[arg-type]
        fetch_timeout_seconds=0.3,
    )
    service.process_delivered_notices = AsyncMock(return_value=0)  # type: ignore[method-assign]
    return dlq_stream_name(TEAM), dlq_notice_consumer_name(TEAM), service._run_notice_watch


def _advisory_watch(nc: Any) -> tuple[str, str, Any]:
    consumer = dlq_advisory_team_consumer_name(TEAM)
    watch = DeliveryAdvisoryWatch(
        team=TEAM,
        consumer=consumer,
        live_fn=lambda: SimpleNamespace(nc=nc),  # type: ignore[arg-type, return-value]
        allowed_streams_fn=lambda _live: (),
        fetch_timeout_seconds=0.3,
    )
    return dlq_advisory_stream_name(TEAM), consumer, watch.run


@pytest.mark.asyncio
@pytest.mark.parametrize("make_watch", [_notice_watch, _advisory_watch])
@pytest.mark.parametrize("cancelled", [False, True])
async def test_a_stopped_watch_lets_its_connection_close(tmp_path: Path, make_watch: Any, cancelled: bool) -> None:
    executable = find_nats_server_binary()
    assert executable is not None
    with own_nats_server(executable, tmp_path) as url:
        nc = await nats.connect(url)
        stream, consumer, run = make_watch(nc)
        js = nc.jetstream()
        await js.add_stream(name=stream, subjects=["watched.>"])
        await js.add_consumer(stream, ConsumerConfig(durable_name=consumer))
        for number in range(3):
            await js.publish(f"watched.{number}", b"{}")

        stop = asyncio.Event()
        watch = asyncio.create_task(run(stop))
        # Long enough for the messages and for pulls that ran out, whose status replies count too.
        await asyncio.sleep(1.0)
        if cancelled:
            watch.cancel()
        else:
            stop.set()
        await asyncio.wait([watch], timeout=3)
        assert watch.done()

        started = time.monotonic()
        await nc.drain()
        assert nc.is_closed
        assert time.monotonic() - started < 3, "the launcher allows a process 10 seconds to stop"


@pytest.mark.asyncio
async def test_a_failed_pull_gives_up_its_subscription_before_the_next_one(monkeypatch: pytest.MonkeyPatch) -> None:
    bound: list[Any] = []

    class _FailingSubscription:
        ended = False

        async def fetch(self, _batch: int, *, timeout: float) -> list[Any]:
            del timeout
            raise RuntimeError("the server went away")

        async def unsubscribe(self) -> None:
            self.ended = True

    async def bind(_nc: Any, *, stream: str, consumer: str) -> Any:
        del stream, consumer
        bound.append(_FailingSubscription())
        return bound[-1]

    monkeypatch.setattr("custom_transport.protocol1.dead_letters.bind_pull_consumer", bind)
    watch = DeliveryAdvisoryWatch(
        team=TEAM,
        consumer="adv",
        live_fn=lambda: SimpleNamespace(nc=None),  # type: ignore[arg-type, return-value]
        allowed_streams_fn=lambda _live: (),
        initial_retry_seconds=0.01,
        max_retry_seconds=0.01,
    )
    stop = asyncio.Event()
    running = asyncio.create_task(watch.run(stop))
    while len(bound) < 3:
        await asyncio.sleep(0.01)
    stop.set()
    await running
    assert all(subscription.ended for subscription in bound)
