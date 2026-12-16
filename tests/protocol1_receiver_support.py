"""Shared Protocol 1 durable-receiver and trust/host test doubles.

Used by ``tests/gateway_test_support.py``, ``tests/protocol1_custody_support.py``,
and Protocol 1 test suites without coupling support modules to ``test_*.py`` files.
"""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

from nats.js.errors import APIError

from custom_messages.wire.encoding import format_timestamp
from custom_messages.wire.frame import sign_authority_token
from custom_messages.wire.trust import TrustStore
from custom_transport.protocol1.dead_letters import dlq_stream_name
from custom_transport.protocol1.durable_outbox import JS_ERR_STREAM_FULL
from custom_transport.protocol1.host_keys import HostKeys
from custom_transport.protocol1.identity import HostIdentity
from custom_transport.protocol1.live import LiveHost
from custom_transport.protocol1.trust_state import PersistentTrustStore
from tests import message_contract_support as fixtures

INSTALLATION = "install_example"
TEAM = "team_example"
BASE_NOW = datetime(2026, 10, 22, 4, 30, 0, tzinfo=timezone.utc)
VALID_EXAMPLES = Path(__file__).resolve().parents[1] / "contracts" / "messages" / "v1" / "examples" / "valid"


def example_identity(
    runtime: str, key_id: str, epoch: int, sessions: dict[str, str] | None = None
) -> HostIdentity:
    store = fixtures.trust_store()
    certificate = store.host_certificate("install_example", runtime, epoch)
    assert certificate is not None
    keys = HostKeys(
        runtime=runtime,
        key_id=key_id,
        application_key=fixtures.private_key(key_id),
        nats_seed=bytes(32),
    )
    return HostIdentity(keys, certificate, sessions or {})


def _load_example_body(kind: str, filename: str) -> dict[str, Any]:
    doc = json.loads((VALID_EXAMPLES / kind / filename).read_text(encoding="utf-8"))
    return dict(doc["body"])


class _FakeClock:
    def __init__(self, start: datetime = BASE_NOW) -> None:
        self.now = start

    def __call__(self) -> datetime:
        return self.now

    def advance(self, seconds: float) -> datetime:
        self.now = self.now + timedelta(seconds=seconds)
        return self.now


class _FakeJetStreamMsg:
    def __init__(
        self,
        *,
        subject: str,
        data: bytes,
        headers: Optional[dict[str, str]] = None,
        stream: str = f"UA1_EDGE_WORK_{TEAM}",
        seq: int = 1,
        num_delivered: int = 1,
        timestamp: datetime = BASE_NOW,
    ) -> None:
        self.subject = subject
        self.data = data
        self.headers = headers or {}
        self.metadata = SimpleNamespace(
            stream=stream,
            sequence=SimpleNamespace(stream=seq, consumer=seq),
            num_delivered=num_delivered,
            timestamp=timestamp,
        )
        self.is_acked = False
        self.ack_calls = 0
        self.nak_calls: list[Optional[float]] = []
        self.term_calls = 0
        self.in_progress_calls = 0

    async def ack(self) -> None:
        self.is_acked = True
        self.ack_calls += 1

    async def nak(self, *, delay: Optional[float] = None) -> None:
        self.nak_calls.append(delay)

    async def term(self) -> None:
        self.is_acked = True
        self.term_calls += 1

    async def in_progress(self) -> None:
        self.in_progress_calls += 1


class _FakePullSubscription:
    def __init__(self, queue: asyncio.Queue[Any]) -> None:
        self._queue = queue
        self.unsubscribed = False
        self.fetch_calls = 0

    @property
    def pending_msgs(self) -> int:
        return self._queue.qsize()

    async def fetch(self, batch: int = 1, *, timeout: float = 5.0) -> list[Any]:
        self.fetch_calls += 1
        item = await asyncio.wait_for(self._queue.get(), timeout=min(timeout, 0.05))
        if isinstance(item, BaseException):
            raise item
        return [item]

    async def unsubscribe(self) -> None:
        self.unsubscribed = True


class _BindOnlyFakeJetStream:
    """Fake JetStream that fails loudly if a bind-only receiver ever tries to create/alter consumers."""

    def __init__(self, *, per_consumer: bool = False) -> None:
        self.queue: asyncio.Queue[Any] = asyncio.Queue()
        self._per_consumer = per_consumer
        self.queues: dict[str, asyncio.Queue[Any]] = {}
        self.bind_calls: list[tuple[str, str]] = []
        self.forbidden_calls: list[str] = []
        self.published: list[tuple[str, bytes, dict[str, str]]] = []
        self.subscriptions: list[_FakePullSubscription] = []

    def queue_for(self, durable: str) -> asyncio.Queue[Any]:
        if not self._per_consumer:
            return self.queue
        return self.queues.setdefault(durable, asyncio.Queue())

    async def add_consumer(self, *args: Any, **kwargs: Any) -> Any:
        self.forbidden_calls.append("add_consumer")
        raise AssertionError("bind_only PullRunner must never call add_consumer")

    async def consumer_info(self, *args: Any, **kwargs: Any) -> Any:
        self.forbidden_calls.append("consumer_info")
        raise AssertionError("bind_only PullRunner must never call consumer_info")

    async def delete_consumer(self, *args: Any, **kwargs: Any) -> Any:
        self.forbidden_calls.append("delete_consumer")
        raise AssertionError("bind_only PullRunner must never call delete_consumer")

    async def pull_subscribe_bind(self, *, durable: str, stream: str) -> _FakePullSubscription:
        self.bind_calls.append((stream, durable))
        sub = _FakePullSubscription(self.queue_for(durable))
        self.subscriptions.append(sub)
        return sub

    async def publish(
        self,
        subject: str,
        payload: bytes,
        *,
        headers: Optional[dict[str, str]] = None,
        timeout: Optional[float] = None,
    ) -> Any:
        self.published.append((subject, bytes(payload), dict(headers or {})))
        return SimpleNamespace(stream="UA1_TEST", seq=len(self.published))


class _FakeDlqNatsConnection:
    """Minimal fake NATS connection supporting DeadLetterSetter's JetStream publish calls."""

    def __init__(self) -> None:
        self.dlq_publishes: list[tuple[str, bytes, dict[str, str]]] = []
        self.fail_full_times = 0

    def jetstream(self) -> Any:
        conn = self

        class _DlqJS:
            async def publish(
                self,
                subject: str,
                payload: bytes = b"",
                *,
                headers: Optional[dict[str, str]] = None,
                timeout: float = 5.0,
            ) -> Any:
                if conn.fail_full_times > 0:
                    conn.fail_full_times -= 1
                    raise APIError(code=500, err_code=JS_ERR_STREAM_FULL, description="stream full")
                conn.dlq_publishes.append((subject, bytes(payload), dict(headers or {})))
                return SimpleNamespace(stream=dlq_stream_name(TEAM), seq=len(conn.dlq_publishes))

        return _DlqJS()


def _build_trust_and_hosts(
    tmp_path: Path,
    clock: _FakeClock,
    *,
    partition_count: int = 8,
    revocations_fresh: bool = True,
) -> tuple[TrustStore, HostIdentity, HostIdentity, _FakeDlqNatsConnection, LiveHost, LiveHost]:
    store = fixtures.trust_store()
    store.partition_count = partition_count
    if not revocations_fresh:
        store._revocations.clear()  # noqa: SLF001 - simulate missing/stale revocation list

    gw_id = example_identity("gateway-1", "test-gateway-key-1", 1)
    lead_id = example_identity("lead-host-1", "test-lead-key-1", 3, sessions={"lead": "s-lead-1"})

    nc = _FakeDlqNatsConnection()
    gw_trust = PersistentTrustStore(store, tmp_path / "gw-trust.json")
    lead_trust = PersistentTrustStore(store, tmp_path / "lead-trust.json")
    gw_live = LiveHost(nc=nc, identity=gw_id, trust=gw_trust, clock=clock)
    lead_live = LiveHost(nc=nc, identity=lead_id, trust=lead_trust, clock=clock)
    return store, gw_id, lead_id, nc, gw_live, lead_live


def _signed_root_authority(
    identity: HostIdentity, *, root_task_id: str, issued_at: datetime
) -> dict[str, Any]:
    return sign_authority_token(
        {
            "token_id": "01928f3a-7b2c-7213-8000-000000000213",
            "issuer": {
                "installation": INSTALLATION,
                "runtime": identity.runtime,
                "membership_epoch": identity.certificate.membership_epoch,
                "key_id": identity.keys.key_id,
            },
            "audience": {
                "installation": INSTALLATION,
                "team": TEAM,
            },
            "person": "person_7c1",
            "bound_to": {
                "type": "root_task",
                "id": root_task_id,
                "request_id": "message_context_aed7c50ed538b4b85d1fc0867c3757ce1f9fd787ac3f9154e0aa3440a4909dff",
            },
            "issued_at": format_timestamp(issued_at),
            "expires_at": format_timestamp(issued_at + timedelta(hours=1)),
        },
        identity.keys.application_key,
    )


async def _wait_until(predicate: Any, *, timeout: float = 3.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while not predicate():
        if asyncio.get_running_loop().time() >= deadline:
            raise AssertionError("Timed out waiting for condition")
        await asyncio.sleep(0.01)


__all__ = [
    "BASE_NOW",
    "INSTALLATION",
    "TEAM",
    "VALID_EXAMPLES",
    "_BindOnlyFakeJetStream",
    "_FakeClock",
    "_FakeDlqNatsConnection",
    "_FakeJetStreamMsg",
    "_FakePullSubscription",
    "_build_trust_and_hosts",
    "_load_example_body",
    "_signed_root_authority",
    "_wait_until",
    "example_identity",
]
