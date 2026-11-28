"""Tests for the protocol 1 durable receiver kernel (C04) and transactional replay ledger (C03).

Covers:
- C03 atomic SQLite and PostgreSQL admission: rollback discards both domain row and replay
  ledger row so JetStream redelivery succeeds cleanly; exact duplicate returns DUPLICATE;
  different digest under same ReplayKey returns CONFLICT; pruning removes expired rows only.
- C04 PullRunner(bind_only=True): binds authority-owned consumers via pull_subscribe_bind
  without ever calling add_consumer/consumer_info/delete_consumer (including on rebind).
- FetchPolicy.CONTINUOUS + ready(): stops pulling and returns buffered messages via nak()
  when admission is full, then resumes when ready() turns True.
- Partition arrival suffix stripping via signed_subject_of (accepts right partition,
  sets aside wrong partition as subject_mismatch).
- revocations_not_current: own installation pauses pull + nak without DLQ; peer installation
  nak-delays without pausing pull or DLQ.
- Permanent verification refusals: set aside via DeadLetterHoldTracker (including +WPI hold
  when UA1_DLQ_<team> returns 10077 stream full).
- Long-running handler +WPI heartbeat extends JetStream ack_wait while running.
- Semantic DeliveryRefused emits a signed delivery.refused frame via Protocol1DurableOutbox
  (to work.control.<agent> for agent senders, work.team for host senders) and acks.
- Handler exception containment: delayed nak before max_deliver, DLQ hold as handler_failed
  on the final delivery, and the pull loop keeps serving subsequent messages.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional
from uuid import uuid4

import pytest
from nats.js.errors import APIError, NotFoundError

from custom_messages.wire.encoding import format_timestamp
from custom_messages.wire.frame import HEADER_KIND, Receiver, sign_authority_token
from custom_messages.wire.partitions import agent_partition, arrival_subject
from custom_messages.wire.refusals import FrameRefused
from custom_messages.wire.trust import TrustStore
from custom_transport.base import FetchPolicy
from custom_transport.nats_pull import UNHANDLED_RETURN_DELAY_SECONDS
from custom_transport.protocol1.dead_letters import (
    PEER_REVOCATIONS_NAK_DELAY_SECONDS,
    DeadLetterSetter,
    dlq_stream_name,
)
from custom_transport.protocol1.durable_outbox import (
    JS_ERR_STREAM_FULL,
    Protocol1DurableOutbox,
    sign_durable_frame,
)
from custom_transport.protocol1.durable_receiver import (
    DeliveryRefused,
    DurableConsumerSpec,
    DurableDelivery,
    Protocol1DurableReceiver,
)
from custom_transport.protocol1.identity import HostIdentity
from custom_transport.protocol1.live import LiveHost
from custom_transport.protocol1.trust_state import PersistentTrustStore
from storage.config import SqliteStorageSettings, StorageSettings
from storage.protocol1_durable_repository import Protocol1DurableOutboxRepository
from storage.protocol1_replay_ledger import (
    Protocol1ReplayLedger,
    ReplayAdmission,
    ReplayStatus,
    ensure_replay_ledger_table,
    lookup_replay,
    prune_replay_ledger,
    record_replay,
)
from storage.sql_dialect import POSTGRES, SQLITE
from storage.sqlite_connection import connect_sqlite
from tests import message_contract_support as fixtures
from tests.test_protocol1_trust_kernel import example_identity

INSTALLATION = "install_example"
TEAM = "team_example"
BASE_NOW = datetime(2026, 10, 22, 4, 30, 0, tzinfo=timezone.utc)
VALID_EXAMPLES = Path(__file__).resolve().parents[1] / "contracts" / "messages" / "v1" / "examples" / "valid"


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

    def __init__(self) -> None:
        self.queue: asyncio.Queue[Any] = asyncio.Queue()
        self.bind_calls: list[tuple[str, str]] = []
        self.forbidden_calls: list[str] = []
        self.published: list[tuple[str, bytes, dict[str, str]]] = []
        self.subscriptions: list[_FakePullSubscription] = []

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
        sub = _FakePullSubscription(self.queue)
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


def _signed_root_authority(identity: HostIdentity, *, root_task_id: str, issued_at: datetime) -> dict[str, Any]:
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


def test_c03_transactional_replay_ledger_rollback_duplicate_conflict_and_prune_sqlite(tmp_path: Path) -> None:
    """C03: replay admission shares the domain write transaction; rollback leaves neither row behind."""

    db_path = tmp_path / "replay_tx.db"
    clock = _FakeClock()
    _trust, gw_id, _lead_id, _nc, _gw_live, lead_live = _build_trust_and_hosts(tmp_path, clock)

    body = _load_example_body("task.request", "for-person.json")
    authority = _signed_root_authority(gw_id, root_task_id=body["work"]["root_task_id"], issued_at=clock.now)
    audience = {"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "lead"}
    signed = sign_durable_frame(
        identity=gw_id, kind="task.request", team=TEAM, body=body, audience=audience, issued_at=clock.now, authority=authority
    )
    verified = asyncio.run(
        lead_live.verify(
            signed.frame_bytes,
            receiver=Receiver(INSTALLATION, TEAM, "agent", "lead", "lead-host-1", agent_role="lead"),
            arrived_on=signed.subject,
            now=clock.now,
            stored_at=clock.now,
            replay=lambda _key: None,
            headers=signed.headers,
        )
    )
    admission = ReplayAdmission.from_verified(f"lead:{TEAM}", verified, now=clock.now)

    with connect_sqlite(str(db_path), row_factory=sqlite3.Row) as conn:
        conn.begin_write()
        ensure_replay_ledger_table(conn, SQLITE)
        conn.execute("CREATE TABLE domain_tasks (task_id TEXT PRIMARY KEY)")
        conn.commit()

    # 1. Crash/rollback mid-transaction must roll back BOTH the replay row and the domain row.
    with connect_sqlite(str(db_path), row_factory=sqlite3.Row) as conn:
        conn.begin_write()
        assert record_replay(conn, SQLITE, admission) is ReplayStatus.NEW
        conn.execute("INSERT INTO domain_tasks (task_id) VALUES (?)", (body["task_id"],))
        conn.rollback()

    with connect_sqlite(str(db_path), row_factory=sqlite3.Row) as conn:
        assert lookup_replay(conn, SQLITE, receiver_scope=f"lead:{TEAM}", key=admission.replay_key) is None
        assert conn.execute("SELECT COUNT(*) FROM domain_tasks").fetchone()[0] == 0

    # 2. Redelivery after rollback commits both rows atomically.
    with connect_sqlite(str(db_path), row_factory=sqlite3.Row) as conn:
        conn.begin_write()
        assert record_replay(conn, SQLITE, admission) is ReplayStatus.NEW
        conn.execute("INSERT INTO domain_tasks (task_id) VALUES (?)", (body["task_id"],))
        conn.commit()

    # 3. Same frame digest -> DUPLICATE; different digest under same ReplayKey -> CONFLICT.
    with connect_sqlite(str(db_path), row_factory=sqlite3.Row) as conn:
        conn.begin_write()
        assert record_replay(conn, SQLITE, admission) is ReplayStatus.DUPLICATE
        tampered = ReplayAdmission(
            receiver_scope=admission.receiver_scope,
            installation=admission.installation,
            runtime=admission.runtime,
            membership_epoch=admission.membership_epoch,
            message_id=admission.message_id,
            kind=admission.kind,
            frame_digest="DIFFERENT_DIGEST_" + "X" * 26,
            idempotency_key=admission.idempotency_key,
            admitted_at_utc=admission.admitted_at_utc,
            keep_until_utc=admission.keep_until_utc,
        )
        assert record_replay(conn, SQLITE, tampered) is ReplayStatus.CONFLICT
        # Different receiver_scope in the same DB is isolated.
        other_scope = ReplayAdmission(**{**admission.__dict__, "receiver_scope": f"other:{TEAM}"})
        assert record_replay(conn, SQLITE, other_scope) is ReplayStatus.NEW
        conn.commit()

    # 4. Pruning removes expired rows only for the named receiver_scope.
    with connect_sqlite(str(db_path), row_factory=sqlite3.Row) as conn:
        conn.begin_write()
        assert (
            prune_replay_ledger(
                conn, SQLITE, receiver_scope=f"lead:{TEAM}", now_utc=admission.keep_until_utc - timedelta(seconds=1)
            )
            == 0
        )
        assert (
            prune_replay_ledger(
                conn, SQLITE, receiver_scope=f"lead:{TEAM}", now_utc=admission.keep_until_utc + timedelta(seconds=1)
            )
            == 1
        )
        assert lookup_replay(conn, SQLITE, receiver_scope=f"lead:{TEAM}", key=admission.replay_key) is None
        assert lookup_replay(conn, SQLITE, receiver_scope=f"other:{TEAM}", key=admission.replay_key) == admission.frame_digest
        conn.commit()


def test_c04_bind_only_pull_ready_gating_partition_suffix_and_rebind_never_creates_consumer(tmp_path: Path) -> None:
    """C04: bind_only PullRunner never calls add_consumer (including on rebind), respects ready(), returns buffered msgs, and strips partition suffix."""

    clock = _FakeClock()
    _trust, gw_id, _lead_id, _nc, _gw_live, lead_live = _build_trust_and_hosts(tmp_path, clock, partition_count=8)
    settings = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "recv.db")))
    ledger = Protocol1ReplayLedger(settings, receiver_scope=f"lead:{TEAM}")
    js = _BindOnlyFakeJetStream()
    setter = DeadLetterSetter(lead_live)

    is_ready = {"flag": False}
    admitted: list[str] = []

    async def handler(delivery: DurableDelivery) -> ReplayStatus:
        admitted.append(delivery.verified.frame.message_id)
        return ledger.record_standalone(delivery.admission)

    part = agent_partition(TEAM, "lead", 8)
    receiver = Protocol1DurableReceiver(
        spec=DurableConsumerSpec(
            name=f"p1:agent:{TEAM}:lead",
            stream=f"UA1_PART_{TEAM}~{part}",
            consumer="agent~lead",
            policy=FetchPolicy.CONTINUOUS,
            ready=lambda: is_ready["flag"],
        ),
        js=js,
        live=lead_live,
        receiver=Receiver(INSTALLATION, TEAM, "agent", "lead", "lead-host-1", agent_role="lead"),
        receiver_scope=f"lead:{TEAM}",
        handler=handler,
        replay_lookup=ledger.lookup,
        dead_letter_setter=setter,
    )

    body = _load_example_body("task.request", "for-person.json")
    authority = _signed_root_authority(gw_id, root_task_id=body["work"]["root_task_id"], issued_at=clock.now)
    audience = {"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "lead"}
    signed = sign_durable_frame(
        identity=gw_id, kind="task.request", team=TEAM, body=body, audience=audience, issued_at=clock.now, authority=authority
    )
    arrived_subject = arrival_subject(signed.subject, count=8)
    assert arrived_subject == f"{signed.subject}.{part}"

    buffered_msg = _FakeJetStreamMsg(
        subject=arrived_subject,
        data=signed.frame_bytes,
        headers=signed.headers,
        stream=f"UA1_PART_{TEAM}~{part}",
        seq=1,
        timestamp=clock.now,
    )

    async def scenario() -> None:
        await receiver.start()
        assert js.bind_calls == [(f"UA1_PART_{TEAM}~{part}", "agent~lead")]
        assert js.forbidden_calls == []

        # While ready() is False, a buffered message must be returned via nak(), never admitted.
        await js.queue.put(buffered_msg)
        await _wait_until(lambda: len(buffered_msg.nak_calls) == 1)
        assert admitted == []
        assert buffered_msg.ack_calls == 0

        # Flip ready() True -> redelivered message is verified (partition suffix stripped), admitted, and acked.
        is_ready["flag"] = True
        good_msg = _FakeJetStreamMsg(
            subject=arrived_subject,
            data=signed.frame_bytes,
            headers=signed.headers,
            stream=f"UA1_PART_{TEAM}~{part}",
            seq=1,
            timestamp=clock.now,
        )
        await js.queue.put(good_msg)
        await _wait_until(lambda: good_msg.ack_calls == 1)
        assert admitted == [signed.message_id]

        # Exact duplicate redelivery hits fast-path ack without calling handler a second time.
        dup_msg = _FakeJetStreamMsg(
            subject=arrived_subject,
            data=signed.frame_bytes,
            headers=signed.headers,
            stream=f"UA1_PART_{TEAM}~{part}",
            seq=1,
            timestamp=clock.now,
        )
        await js.queue.put(dup_msg)
        await _wait_until(lambda: dup_msg.ack_calls == 1)
        assert admitted == [signed.message_id]

        # Wrong partition token is refused as subject_mismatch and set aside in DLQ.
        wrong_part = (part + 1) % 8
        bad_part_msg = _FakeJetStreamMsg(
            subject=f"{signed.subject}.{wrong_part}",
            data=signed.frame_bytes,
            headers=signed.headers,
            stream=f"UA1_PART_{TEAM}~{part}",
            seq=2,
            timestamp=clock.now,
        )
        await js.queue.put(bad_part_msg)
        await _wait_until(lambda: bad_part_msg.ack_calls == 1)
        assert admitted == [signed.message_id]
        assert any("dlq.notice." in subj for subj, _, _ in lead_live.nc.dlq_publishes)

        # Transient NotFoundError triggers bind-only rebind (still never calls add_consumer).
        await js.queue.put(NotFoundError())
        await _wait_until(lambda: len(js.bind_calls) >= 2)
        assert js.forbidden_calls == []

        await receiver.stop()

    asyncio.run(scenario())


def test_revocations_not_current_pauses_or_naks_without_set_aside(tmp_path: Path) -> None:
    """revocations_not_current pauses pull (own installation) or nak-delays (peer) and NEVER sets aside in DLQ."""

    clock = _FakeClock()
    _trust, gw_id, _lead_id, nc, _gw_live, lead_live = _build_trust_and_hosts(tmp_path, clock, revocations_fresh=False)
    settings = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "rev.db")))
    ledger = Protocol1ReplayLedger(settings, receiver_scope=f"lead:{TEAM}")
    js = _BindOnlyFakeJetStream()
    setter = DeadLetterSetter(lead_live)

    receiver = Protocol1DurableReceiver(
        spec=DurableConsumerSpec(
            name=f"p1:control:{TEAM}:lead",
            stream=f"UA1_PART_{TEAM}~0",
            consumer="control~lead",
        ),
        js=js,
        live=lead_live,
        receiver=Receiver(INSTALLATION, TEAM, "agent", "lead", "lead-host-1", agent_role="lead"),
        receiver_scope=f"lead:{TEAM}",
        handler=lambda _d: asyncio.sleep(0),  # type: ignore[arg-type,return-value]
        replay_lookup=ledger.lookup,
        dead_letter_setter=setter,
        pause_on_revocations_seconds=3.5,
    )

    body = _load_example_body("task.request", "for-person.json")
    authority = _signed_root_authority(gw_id, root_task_id=body["work"]["root_task_id"], issued_at=clock.now)
    audience = {"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "lead"}
    signed = sign_durable_frame(
        identity=gw_id, kind="task.request", team=TEAM, body=body, audience=audience, issued_at=clock.now, authority=authority
    )
    part = agent_partition(TEAM, "lead", 8)
    own_msg = _FakeJetStreamMsg(
        subject=f"{signed.subject}.{part}",
        data=signed.frame_bytes,
        headers=signed.headers,
        stream=f"UA1_PART_{TEAM}~{part}",
        seq=10,
        timestamp=clock.now,
    )

    asyncio.run(receiver._handle_message(own_msg))
    assert own_msg.nak_calls == [3.5]
    assert own_msg.ack_calls == 0
    assert receiver._is_ready() is False, "own installation revocations_not_current must pause pulls"
    assert nc.dlq_publishes == []

    # Peer installation revocations_not_current -> nak with PEER_REVOCATIONS_NAK_DELAY_SECONDS, no pause, no DLQ.
    receiver._pause_until = 0.0
    peer_bytes = json.dumps({"issuer": {"installation": "inst-other"}}).encode()
    peer_msg = _FakeJetStreamMsg(
        subject=f"ua.v1.{TEAM}.peer-1.work.edge.web",
        data=peer_bytes,
        stream=f"UA1_EDGE_WORK_{TEAM}",
        seq=11,
        timestamp=clock.now,
    )
    asyncio.run(
        receiver._handle_frame_refused(
            peer_msg,
            raw_bytes=peer_bytes,
            refused=FrameRefused("revocations_not_current", "stale peer revocations", at="/issuer"),
        )
    )
    assert peer_msg.nak_calls == [PEER_REVOCATIONS_NAK_DELAY_SECONDS]
    assert receiver._is_ready() is True
    assert nc.dlq_publishes == []


def test_dlq_full_holds_with_wpi_and_long_handler_extends_wpi_heartbeat(tmp_path: Path) -> None:
    """Full UA1_DLQ holds refused frames with +WPI until room returns; long handlers emit +WPI heartbeats."""

    clock = _FakeClock()
    _trust, _gw_id, lead_id, nc, gw_live, _lead_live = _build_trust_and_hosts(tmp_path, clock)
    settings = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "wpi.db")))
    ledger = Protocol1ReplayLedger(settings, receiver_scope=f"gateway:{TEAM}")
    js = _BindOnlyFakeJetStream()
    setter = DeadLetterSetter(gw_live, initial_retry_seconds=0.02, max_retry_seconds=0.05)

    async def slow_handler(delivery: DurableDelivery) -> ReplayStatus:
        await asyncio.sleep(0.12)
        return ledger.record_standalone(delivery.admission)

    receiver = Protocol1DurableReceiver(
        spec=DurableConsumerSpec(
            name=f"p1:edge:{TEAM}:web",
            stream=f"UA1_EDGE_WORK_{TEAM}",
            consumer=f"edge~{TEAM}~web",
            ack_wait_seconds=1.0,
        ),
        js=js,
        live=gw_live,
        receiver=Receiver(INSTALLATION, TEAM, "edge", "web", "gateway-1"),
        receiver_scope=f"gateway:{TEAM}",
        handler=slow_handler,
        replay_lookup=ledger.lookup,
        dead_letter_setter=setter,
        wpi_interval_seconds=0.03,
    )

    # 1. Permanent refusal when UA1_DLQ_<team> returns 10077 twice -> +WPI held, then stored and acked.
    nc.fail_full_times = 2
    bad_msg = _FakeJetStreamMsg(
        subject=f"ua.v1.{TEAM}.lead-host-1.work.edge.web",
        data=b"{not-valid-json",
        stream=f"UA1_EDGE_WORK_{TEAM}",
        seq=5,
        timestamp=clock.now,
    )

    async def run_both() -> None:
        await receiver._handle_message(bad_msg)
        await receiver.hold_tracker.drain()
        assert bad_msg.in_progress_calls >= 1
        assert bad_msg.ack_calls == 1
        assert len(nc.dlq_publishes) == 2  # raw + notice

        # 2. Valid slow frame -> +WPI heartbeat runs while handler awaits, then acks.
        notify_body = _load_example_body("person.notify", "agent.json")
        signed = sign_durable_frame(
            identity=lead_id,
            kind="person.notify",
            team=TEAM,
            body=notify_body,
            audience={"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "web"},
            issued_at=clock.now,
            agent="lead",
        )
        valid_msg = _FakeJetStreamMsg(
            subject=signed.subject,
            data=signed.frame_bytes,
            headers=signed.headers,
            stream=f"UA1_EDGE_WORK_{TEAM}",
            seq=6,
            timestamp=clock.now,
        )
        await receiver._handle_message(valid_msg)
        assert valid_msg.in_progress_calls >= 2
        assert valid_msg.ack_calls == 1

    asyncio.run(run_both())


def test_delivery_refused_enqueues_signed_refusal_and_handler_errors_are_contained(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """DeliveryRefused sends delivery.refused via outbox + acks; unexpected errors nak or set aside on final delivery."""

    clock = _FakeClock()
    _trust, gw_id, lead_id, nc, gw_live, _lead_live = _build_trust_and_hosts(tmp_path, clock)
    settings = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "refuse.db")))
    ledger = Protocol1ReplayLedger(settings, receiver_scope=f"gateway:{TEAM}")
    outbox_repo = Protocol1DurableOutboxRepository(settings)
    js = _BindOnlyFakeJetStream()
    outbox = Protocol1DurableOutbox(
        outbox_repo,
        js,
        owner_scope=f"gateway:{TEAM}:gateway-1",
        identity_provider=lambda: gw_id,
        clock=clock,
    )
    setter = DeadLetterSetter(gw_live)

    mode = {"action": "refuse"}
    delivered_ids: list[str] = []

    async def handler(delivery: DurableDelivery) -> ReplayStatus:
        if mode["action"] == "refuse":
            raise DeliveryRefused("task_unknown", task_id="task_missing_9")
        if mode["action"] == "conflict":
            return ReplayStatus.CONFLICT
        if mode["action"] == "boom":
            raise RuntimeError("transient handler failure")
        delivered_ids.append(delivery.verified.frame.message_id)
        return ledger.record_standalone(delivery.admission)

    receiver = Protocol1DurableReceiver(
        spec=DurableConsumerSpec(
            name=f"p1:edge:{TEAM}:web",
            stream=f"UA1_EDGE_WORK_{TEAM}",
            consumer=f"edge~{TEAM}~web",
            max_deliver=3,
        ),
        js=js,
        live=gw_live,
        receiver=Receiver(INSTALLATION, TEAM, "edge", "web", "gateway-1"),
        receiver_scope=f"gateway:{TEAM}",
        handler=handler,
        replay_lookup=ledger.lookup,
        dead_letter_setter=setter,
        outbox=outbox,
    )

    notify_body = _load_example_body("person.notify", "agent.json")
    audience = {"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "web"}

    def make_msg(seq: int, num_delivered: int = 1) -> tuple[Any, _FakeJetStreamMsg]:
        signed = sign_durable_frame(
            identity=lead_id, kind="person.notify", team=TEAM, body=notify_body, audience=audience, issued_at=clock.now, agent="lead"
        )
        return signed, _FakeJetStreamMsg(
            subject=signed.subject,
            data=signed.frame_bytes,
            headers=signed.headers,
            stream=f"UA1_EDGE_WORK_{TEAM}",
            seq=seq,
            num_delivered=num_delivered,
            timestamp=clock.now,
        )

    async def scenario() -> None:
        await receiver.start()

        # 1. Semantic DeliveryRefused -> publishes delivery.refused to work.control.lead and acks.
        signed1, msg1 = make_msg(1)
        await js.queue.put(msg1)
        await _wait_until(lambda: msg1.ack_calls == 1)
        assert len(js.published) == 1
        ref_subj, ref_bytes, ref_headers = js.published[0]
        assert ref_subj == f"ua.v1.{TEAM}.gateway-1.work.control.lead"
        assert ref_headers[HEADER_KIND] == "delivery.refused"
        ref_doc = json.loads(ref_bytes.decode("utf-8"))
        assert ref_doc["body"] == {
            "refused_message_id": signed1.message_id,
            "refused_kind": "person.notify",
            "task_id": "task_missing_9",
            "reason": "task_unknown",
        }

        # 2. Handler error on delivery 1 (< max_deliver=3) -> delayed nak, loop stays alive.
        mode["action"] = "boom"
        _, msg2 = make_msg(2, num_delivered=1)
        await js.queue.put(msg2)
        await _wait_until(lambda: msg2.nak_calls == [UNHANDLED_RETURN_DELAY_SECONDS])
        assert msg2.ack_calls == 0

        # 3. Handler error on final delivery (num_delivered == max_deliver) -> DLQ hold as handler_failed + ack.
        _, msg3 = make_msg(3, num_delivered=3)
        await js.queue.put(msg3)
        await _wait_until(lambda: msg3.ack_calls == 1)
        assert any("dlq.notice." in subj for subj, _, _ in nc.dlq_publishes)

        # 4. Transactional ReplayStatus.CONFLICT -> set aside as replayed + ack.
        mode["action"] = "conflict"
        dlq_before = len(nc.dlq_publishes)
        _, msg4 = make_msg(4)
        await js.queue.put(msg4)
        await _wait_until(lambda: msg4.ack_calls == 1)
        assert len(nc.dlq_publishes) == dlq_before + 2

        # 5. Subsequent valid message still succeeds (loop was never stopped by errors).
        mode["action"] = "ok"
        signed5, msg5 = make_msg(5)
        await js.queue.put(msg5)
        await _wait_until(lambda: msg5.ack_calls == 1)
        assert delivered_ids == [signed5.message_id]

        await receiver.stop()

    with caplog.at_level(logging.WARNING):
        asyncio.run(scenario())


@pytest.mark.postgres
def test_c03_protocol1_replay_ledger_postgres_atomic_rollback() -> None:
    """Verify transactional protocol1_replay_ledger rollback, duplicate, conflict, and prune on real PostgreSQL."""

    base_dsn = os.environ.get("LIVE_TEST_POSTGRES_DSN", "").strip()
    if not base_dsn:
        pytest.skip("LIVE_TEST_POSTGRES_DSN is not set")

    import psycopg
    from storage.postgres_connection import PROTOCOL1_OUTBOX_WRITE_LOCK_KEY, connect_postgres

    schema = f"p1_replay_{uuid4().hex[:12]}"
    with psycopg.connect(base_dsn, autocommit=True) as admin:
        admin.execute(f'CREATE SCHEMA "{schema}"')
    sep = "&" if "?" in base_dsn else "?"
    dsn = f"{base_dsn}{sep}options=-csearch_path%3D{schema}"

    try:
        clock = _FakeClock()
        admission = ReplayAdmission(
            receiver_scope=f"gateway:{TEAM}",
            installation=INSTALLATION,
            runtime="lead-host-1",
            membership_epoch=1,
            message_id="019a0000-0000-7000-8000-000000000099",
            kind="task.result",
            frame_digest="A" * 43,
            idempotency_key="task.result:task_1:1",
            admitted_at_utc=clock.now,
            keep_until_utc=clock.now + timedelta(days=7),
        )
        with connect_postgres(dsn, write_lock_key=PROTOCOL1_OUTBOX_WRITE_LOCK_KEY) as conn:
            conn.begin_write()
            ensure_replay_ledger_table(conn, POSTGRES)
            conn.execute("CREATE TABLE domain_pg_test (id TEXT PRIMARY KEY)")
            conn.commit()

        # Rollback must undo both domain write and replay row.
        with connect_postgres(dsn, write_lock_key=PROTOCOL1_OUTBOX_WRITE_LOCK_KEY) as conn:
            conn.begin_write()
            assert record_replay(conn, POSTGRES, admission) is ReplayStatus.NEW
            conn.execute("INSERT INTO domain_pg_test (id) VALUES (%s)", ("r1",))
            conn.rollback()

        with connect_postgres(dsn, write_lock_key=PROTOCOL1_OUTBOX_WRITE_LOCK_KEY) as conn:
            assert lookup_replay(conn, POSTGRES, receiver_scope=f"gateway:{TEAM}", key=admission.replay_key) is None
            assert conn.execute("SELECT COUNT(*) FROM domain_pg_test").fetchone()[0] == 0

        # Commit both atomically, then verify DUPLICATE, CONFLICT, and prune.
        with connect_postgres(dsn, write_lock_key=PROTOCOL1_OUTBOX_WRITE_LOCK_KEY) as conn:
            conn.begin_write()
            assert record_replay(conn, POSTGRES, admission) is ReplayStatus.NEW
            conn.execute("INSERT INTO domain_pg_test (id) VALUES (%s)", ("r1",))
            conn.commit()

        with connect_postgres(dsn, write_lock_key=PROTOCOL1_OUTBOX_WRITE_LOCK_KEY) as conn:
            conn.begin_write()
            assert record_replay(conn, POSTGRES, admission) is ReplayStatus.DUPLICATE
            conflict = ReplayAdmission(**{**admission.__dict__, "frame_digest": "B" * 43})
            assert record_replay(conn, POSTGRES, conflict) is ReplayStatus.CONFLICT
            assert (
                prune_replay_ledger(
                    conn, POSTGRES, receiver_scope=f"gateway:{TEAM}", now_utc=admission.keep_until_utc + timedelta(seconds=1)
                )
                == 1
            )
            conn.commit()
    finally:
        with psycopg.connect(base_dsn, autocommit=True) as admin:
            admin.execute(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE')
