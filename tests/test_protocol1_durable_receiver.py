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
from custom_messages.wire.frame import HEADER_KIND, Receiver, ReplayKey, sign_authority_token
from custom_messages.wire.partitions import agent_partition, arrival_subject
from custom_messages.wire.queues import QueueConsumer, agent_consumers, edge_consumer, team_consumers
from custom_messages.wire.refusals import FrameRefused
from custom_messages.wire.trust import TrustStore
from custom_transport.base import FetchPolicy
from custom_transport.nats_pull import UNHANDLED_RETURN_DELAY_SECONDS
from custom_transport.protocol1.contract_files import transport as contract_transport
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
    admit_once,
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
    inbox_qc = next(qc for qc in agent_consumers(contract_transport(), TEAM, "lead", 8) if qc.name == "agent~lead")
    receiver = Protocol1DurableReceiver(
        spec=DurableConsumerSpec.from_queue_consumer(
            inbox_qc,
            name=f"p1:agent:{TEAM}:lead",
            policy=FetchPolicy.CONTINUOUS,
            ready=lambda: is_ready["flag"],
        ),
        js=js,
        live=lead_live,
        receiver=Receiver(INSTALLATION, TEAM, "agent", "lead", "lead-host-1", agent_role="lead"),
        handler=handler,
        replay_ledger=ledger,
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
        assert receiver._verified_in_flight == {}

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
        assert receiver._verified_in_flight == {}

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
    """F9 / FA-3: own-installation revocations_not_current gates _is_ready() until revocations are current, leaves pulled message unacknowledged (no nak loop), triggers refresh, and never sets aside; peer revocations nak with delay."""

    clock = _FakeClock()
    trust_store, gw_id, _lead_id, nc, _gw_live, lead_live = _build_trust_and_hosts(tmp_path, clock, revocations_fresh=False)
    settings = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "rev.db")))
    ledger = Protocol1ReplayLedger(settings, receiver_scope=f"lead:{TEAM}")
    js = _BindOnlyFakeJetStream()
    setter = DeadLetterSetter(lead_live)

    refresh_calls: list[int] = []

    async def _refresh_trust() -> None:
        refresh_calls.append(1)

    control_qc = next(qc for qc in agent_consumers(contract_transport(), TEAM, "lead", 8) if qc.name == "control~lead")
    receiver = Protocol1DurableReceiver(
        spec=DurableConsumerSpec.from_queue_consumer(control_qc, name=f"p1:control:{TEAM}:lead"),
        js=js,
        live=lead_live,
        receiver=Receiver(INSTALLATION, TEAM, "agent", "lead", "lead-host-1", agent_role="lead"),
        handler=lambda _d: asyncio.sleep(0),  # type: ignore[arg-type,return-value]
        replay_ledger=ledger,
        dead_letter_setter=setter,
        refresh_trust_fn=_refresh_trust,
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

    async def _check_own_pause() -> None:
        await receiver._handle_message(own_msg)
        await asyncio.sleep(0.02)
        assert own_msg.nak_calls == [], "F9: PAUSE_PULL must leave already-pulled message unacknowledged (no nak loop)"
        assert own_msg.ack_calls == 0
        assert await receiver._is_ready() is False, "own installation revocations_not_current must pause pulls"
        # Even after _pause_until expires, _is_ready() stays False until own revocations are current again!
        receiver._pause_until = 0.0
        assert await receiver._is_ready() is False
        assert len(refresh_calls) >= 1
        assert nc.dlq_publishes == []

        # Restore fresh own revocations: _is_ready() immediately becomes True again.
        fresh_store = fixtures.trust_store()
        trust_store._revocations.update(fresh_store._revocations)  # noqa: SLF001
        assert await receiver._is_ready() is True

    asyncio.run(_check_own_pause())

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
    assert asyncio.run(receiver._is_ready()) is True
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
            max_deliver=20,
            ack_wait_seconds=1.0,
        ),
        js=js,
        live=gw_live,
        receiver=Receiver(INSTALLATION, TEAM, "edge", "web", "gateway-1"),
        handler=slow_handler,
        replay_ledger=ledger,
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
            ack_wait_seconds=60.0,
        ),
        js=js,
        live=gw_live,
        receiver=Receiver(INSTALLATION, TEAM, "edge", "web", "gateway-1"),
        handler=handler,
        replay_ledger=ledger,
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


@pytest.mark.parametrize(
    ("sender_case", "reply_edge", "expected_target", "expected_id", "expected_subject_tail"),
    [
        ("agent", "web", "agent", "lead", "work.control.lead"),
        ("gateway", "web", "team_services", TEAM, "work.team"),
        ("scheduler", "web", "team_services", TEAM, "work.team"),
        ("team_services", "web", "team_services", TEAM, "work.team"),
        ("edge_adapter", "outside1", "edge", "outside1", "work.edge.outside1"),
        ("edge_adapter", None, "team_services", TEAM, "work.team"),
    ],
)
def test_c19_delivery_refused_audience_follows_sender_not_receiver(
    tmp_path: Path,
    sender_case: str,
    reply_edge: Optional[str],
    expected_target: str,
    expected_id: str,
    expected_subject_tail: str,
) -> None:
    """C19: delivery.refused routes from the refused frame's sender (agent -> agent; edge_adapter + edge -> edge; else team_services)."""

    clock = _FakeClock()
    _trust, gw_id, lead_id, _nc, gw_live, lead_live = _build_trust_and_hosts(tmp_path, clock, partition_count=8)
    settings = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "c19.db")))
    outbox_repo = Protocol1DurableOutboxRepository(settings)
    js = _BindOnlyFakeJetStream()

    if sender_case in {"gateway", "scheduler", "team_services", "edge_adapter"}:
        # Lead host refuses a frame sent by a host without an agent (gateway, scheduler, team_services, or edge_adapter).
        # Per README "Sender": edge_adapter speaks for outside agents and reaches only the lead or team_services.
        refusing_live = lead_live
        refusing_id = lead_id
        refusing_receiver = Receiver(INSTALLATION, TEAM, "agent", "lead", "lead-host-1", agent_role="lead")
        part = agent_partition(TEAM, "lead", 8)
        inbox_qc = next(qc for qc in agent_consumers(contract_transport(), TEAM, "lead", 8) if qc.name == "agent~lead")
        spec = DurableConsumerSpec.from_queue_consumer(inbox_qc, name=f"p1:agent:{TEAM}:lead")
        ledger = Protocol1ReplayLedger(settings, receiver_scope=f"lead:{TEAM}")
        if sender_case == "gateway":
            body = _load_example_body("task.request", "for-person.json")
            authority = _signed_root_authority(gw_id, root_task_id=body["work"]["root_task_id"], issued_at=clock.now)
            signed = sign_durable_frame(
                identity=gw_id,
                kind="task.request",
                team=TEAM,
                body=body,
                audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "lead"},
                issued_at=clock.now,
                authority=authority,
            )
        elif sender_case == "scheduler":
            sched_id = example_identity("scheduler-1", "test-scheduler-key-1", 1)
            body = _load_example_body("task.request", "scheduled-run.json")
            signed = sign_durable_frame(
                identity=sched_id,
                kind="task.request",
                team=TEAM,
                body=body,
                audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "lead"},
                issued_at=clock.now,
            )
        elif sender_case == "team_services":
            ts_id = example_identity("team-services-1", "test-services-key-1", 2)
            body = _load_example_body("task.request", "reassigned-by-team-services.json")
            signed = sign_durable_frame(
                identity=ts_id,
                kind="task.request",
                team=TEAM,
                body=body,
                audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "lead"},
                issued_at=clock.now,
            )
        else:
            edge_id = example_identity("edge-adapter-1", "test-edge-key-1", 1)
            body = _load_example_body("task.result", "completed.json")
            signed = sign_durable_frame(
                identity=edge_id,
                kind="task.result",
                team=TEAM,
                body=body,
                audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "lead"},
                issued_at=clock.now,
            )
        arrived_subject = arrival_subject(signed.subject, count=8)
        stream_name = f"UA1_PART_{TEAM}~{part}"
    else:
        # Gateway refuses a frame sent by an agent.
        refusing_live = gw_live
        refusing_id = gw_id
        refusing_receiver = Receiver(INSTALLATION, TEAM, "edge", "web", "gateway-1")
        spec = DurableConsumerSpec.from_queue_consumer(
            edge_consumer(contract_transport(), TEAM, "web"), name=f"p1:edge:{TEAM}:web"
        )
        ledger = Protocol1ReplayLedger(settings, receiver_scope=f"gateway:{TEAM}")
        body = _load_example_body("person.notify", "agent.json")
        signed = sign_durable_frame(
            identity=lead_id,
            kind="person.notify",
            team=TEAM,
            body=body,
            audience={"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "web"},
            issued_at=clock.now,
            agent="lead",
        )
        arrived_subject = signed.subject
        stream_name = spec.stream

    outbox = Protocol1DurableOutbox(
        outbox_repo,
        js,
        owner_scope=f"refuser:{TEAM}:{refusing_id.runtime}",
        identity_provider=lambda: refusing_id,
        clock=clock,
    )

    async def refusing_handler(_delivery: DurableDelivery) -> ReplayStatus:
        raise DeliveryRefused("task_unknown", task_id="task_refused_1", reply_edge=reply_edge)

    receiver = Protocol1DurableReceiver(
        spec=spec,
        js=js,
        live=refusing_live,
        receiver=refusing_receiver,
        handler=refusing_handler,
        replay_ledger=ledger,
        dead_letter_setter=DeadLetterSetter(refusing_live),
        outbox=outbox,
    )
    msg = _FakeJetStreamMsg(
        subject=arrived_subject,
        data=signed.frame_bytes,
        headers=signed.headers,
        stream=stream_name,
        seq=1,
        timestamp=clock.now,
    )
    asyncio.run(receiver._handle_message(msg))
    assert msg.ack_calls == 1
    assert len(js.published) == 1
    ref_subject, ref_bytes, ref_headers = js.published[0]
    assert ref_headers[HEADER_KIND] == "delivery.refused"
    assert ref_subject == f"ua.v1.{TEAM}.{refusing_id.runtime}.{expected_subject_tail}"
    ref_doc = json.loads(ref_bytes.decode("utf-8"))
    assert ref_doc["audience"] == {
        "installation": INSTALLATION,
        "team": TEAM,
        "target": expected_target,
        "id": expected_id,
    }


def test_c20_admit_once_invalid_handler_return_and_delivery_refused_replay(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """C20: admit_once guards apply; non-ReplayStatus naks (never acks); DeliveryRefused records replay to prevent duplicate refusals."""

    clock = _FakeClock()
    _trust, gw_id, lead_id, _nc, gw_live, _lead_live = _build_trust_and_hosts(tmp_path, clock)
    db_path = tmp_path / "c20.db"
    settings = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(db_path)))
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

    # 1. Direct admit_once unit check: runs apply on NEW, skips apply on DUPLICATE and CONFLICT.
    apply_calls: list[str] = []
    with connect_sqlite(str(db_path), row_factory=sqlite3.Row) as conn:
        conn.begin_write()
        ensure_replay_ledger_table(conn, SQLITE)
        conn.execute("CREATE TABLE c20_items (id TEXT PRIMARY KEY)")
        conn.commit()

    ad = ReplayAdmission(
        receiver_scope=f"gateway:{TEAM}",
        installation=INSTALLATION,
        runtime="lead-host-1",
        membership_epoch=3,
        message_id="019a0000-0000-7000-8000-000000000c20",
        kind="person.notify",
        frame_digest="D" * 43,
        idempotency_key="person.notify:c20",
        admitted_at_utc=clock.now,
        keep_until_utc=clock.now + timedelta(days=1),
    )
    with connect_sqlite(str(db_path), row_factory=sqlite3.Row) as conn:
        conn.begin_write()
        assert (
            admit_once(
                conn,
                SQLITE,
                ad,
                lambda c: (apply_calls.append("new"), c.execute("INSERT INTO c20_items (id) VALUES (?)", ("i1",))),
            )
            is ReplayStatus.NEW
        )
        assert (
            admit_once(conn, SQLITE, ad, lambda _c: apply_calls.append("dup-should-not-run"))
            is ReplayStatus.DUPLICATE
        )
        conflict_ad = ReplayAdmission(**{**ad.__dict__, "frame_digest": "E" * 43})
        assert (
            admit_once(conn, SQLITE, conflict_ad, lambda _c: apply_calls.append("conflict-should-not-run"))
            is ReplayStatus.CONFLICT
        )
        conn.commit()
    assert apply_calls == ["new"]

    # 2. Handler returning None must log ERROR with message_id and nak via PullRunner, never ack.
    mode = {"action": "none"}
    handler_calls: list[str] = []

    async def handler(delivery: DurableDelivery) -> ReplayStatus:
        handler_calls.append(delivery.verified.frame.message_id)
        if mode["action"] == "none":
            return None  # type: ignore[return-value]
        if mode["action"] == "refuse":
            raise DeliveryRefused("task_unknown", task_id="task_dup_refuse")
        return ledger.record_standalone(delivery.admission)

    receiver = Protocol1DurableReceiver(
        spec=DurableConsumerSpec.from_queue_consumer(
            edge_consumer(contract_transport(), TEAM, "web"), name=f"p1:edge:{TEAM}:web"
        ),
        js=js,
        live=gw_live,
        receiver=Receiver(INSTALLATION, TEAM, "edge", "web", "gateway-1"),
        handler=handler,
        replay_ledger=ledger,
        dead_letter_setter=DeadLetterSetter(gw_live),
        outbox=outbox,
    )

    notify_body = _load_example_body("person.notify", "agent.json")
    audience = {"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "web"}
    signed_none = sign_durable_frame(
        identity=lead_id, kind="person.notify", team=TEAM, body=notify_body, audience=audience, issued_at=clock.now, agent="lead"
    )
    signed_refuse = sign_durable_frame(
        identity=lead_id, kind="person.notify", team=TEAM, body=notify_body, audience=audience, issued_at=clock.now, agent="lead"
    )

    async def scenario() -> None:
        await receiver.start()

        msg_none = _FakeJetStreamMsg(
            subject=signed_none.subject,
            data=signed_none.frame_bytes,
            headers=signed_none.headers,
            stream=f"UA1_EDGE_WORK_{TEAM}",
            seq=1,
            timestamp=clock.now,
        )
        await js.queue.put(msg_none)
        await _wait_until(lambda: msg_none.nak_calls == [UNHANDLED_RETURN_DELAY_SECONDS])
        assert msg_none.ack_calls == 0

        # 3. DeliveryRefused records the frame in replay ledger; redelivery hits duplicate fast path with no second refusal.
        mode["action"] = "refuse"
        msg_ref1 = _FakeJetStreamMsg(
            subject=signed_refuse.subject,
            data=signed_refuse.frame_bytes,
            headers=signed_refuse.headers,
            stream=f"UA1_EDGE_WORK_{TEAM}",
            seq=2,
            timestamp=clock.now,
        )
        await js.queue.put(msg_ref1)
        await _wait_until(lambda: msg_ref1.ack_calls == 1)
        assert len(js.published) == 1

        # Simulate lost ack -> JetStream redelivers the same frame.
        msg_ref2 = _FakeJetStreamMsg(
            subject=signed_refuse.subject,
            data=signed_refuse.frame_bytes,
            headers=signed_refuse.headers,
            stream=f"UA1_EDGE_WORK_{TEAM}",
            seq=2,
            num_delivered=2,
            timestamp=clock.now,
        )
        await js.queue.put(msg_ref2)
        await _wait_until(lambda: msg_ref2.ack_calls == 1)
        assert len(js.published) == 1, "redelivery after DeliveryRefused must not emit a second delivery.refused"
        assert handler_calls.count(signed_refuse.message_id) == 1

        await receiver.stop()

    with caplog.at_level(logging.ERROR):
        asyncio.run(scenario())
    assert any(
        "protocol1_durable_handler_invalid_status" in rec.message and signed_none.message_id in rec.message
        for rec in caplog.records
    )


def test_c20_receiver_commit_failure_after_ledger_write_admits_once_on_redelivery(tmp_path: Path) -> None:
    """C20: receiver-level commit failure after ledger + domain write rolls back; redelivery admits once."""

    clock = _FakeClock()
    _trust, gw_id, _lead_id, _nc, _gw_live, lead_live = _build_trust_and_hosts(tmp_path, clock, partition_count=8)
    db_path = tmp_path / "c20_commit_fail.db"
    settings = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(db_path)))
    ledger = Protocol1ReplayLedger(settings, receiver_scope=f"lead:{TEAM}")
    with connect_sqlite(str(db_path), row_factory=sqlite3.Row) as conn:
        conn.begin_write()
        conn.execute("CREATE TABLE domain_tasks (task_id TEXT PRIMARY KEY)")
        conn.commit()

    js = _BindOnlyFakeJetStream()
    state = {"fail_commit_once": True, "handler_runs": 0}

    async def transactional_handler(delivery: DurableDelivery) -> ReplayStatus:
        state["handler_runs"] += 1
        task_id = str(delivery.verified.raw["body"]["task_id"])
        with connect_sqlite(str(db_path), row_factory=sqlite3.Row) as conn:
            conn.begin_write()
            try:
                status = admit_once(
                    conn,
                    SQLITE,
                    delivery.admission,
                    lambda c: c.execute("INSERT INTO domain_tasks (task_id) VALUES (?)", (task_id,)),
                )
                if state["fail_commit_once"]:
                    state["fail_commit_once"] = False
                    raise RuntimeError("simulated commit failure after ledger write")
                conn.commit()
                return status
            except Exception:
                conn.rollback()
                raise

    part = agent_partition(TEAM, "lead", 8)
    inbox_qc = next(qc for qc in agent_consumers(contract_transport(), TEAM, "lead", 8) if qc.name == "agent~lead")
    receiver = Protocol1DurableReceiver(
        spec=DurableConsumerSpec.from_queue_consumer(inbox_qc, name=f"p1:agent:{TEAM}:lead"),
        js=js,
        live=lead_live,
        receiver=Receiver(INSTALLATION, TEAM, "agent", "lead", "lead-host-1", agent_role="lead"),
        handler=transactional_handler,
        replay_ledger=ledger,
        dead_letter_setter=DeadLetterSetter(lead_live),
    )

    body = _load_example_body("task.request", "for-person.json")
    authority = _signed_root_authority(gw_id, root_task_id=body["work"]["root_task_id"], issued_at=clock.now)
    signed = sign_durable_frame(
        identity=gw_id,
        kind="task.request",
        team=TEAM,
        body=body,
        audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "lead"},
        issued_at=clock.now,
        authority=authority,
    )
    arrived = arrival_subject(signed.subject, count=8)

    async def scenario() -> None:
        await receiver.start()

        # Delivery 1: ledger + domain written, then commit fails and rolls back -> delayed nak, 0 rows persisted.
        msg1 = _FakeJetStreamMsg(
            subject=arrived,
            data=signed.frame_bytes,
            headers=signed.headers,
            stream=f"UA1_PART_{TEAM}~{part}",
            seq=1,
            num_delivered=1,
            timestamp=clock.now,
        )
        await js.queue.put(msg1)
        await _wait_until(lambda: msg1.nak_calls == [UNHANDLED_RETURN_DELAY_SECONDS])
        assert msg1.ack_calls == 0

        with connect_sqlite(str(db_path), row_factory=sqlite3.Row) as conn:
            assert conn.execute("SELECT COUNT(*) FROM domain_tasks").fetchone()[0] == 0
            assert conn.execute("SELECT COUNT(*) FROM protocol1_replay_ledger").fetchone()[0] == 0

        # Delivery 2: redelivered through receiver -> commits cleanly and acks -> 1 domain row, 1 replay row.
        msg2 = _FakeJetStreamMsg(
            subject=arrived,
            data=signed.frame_bytes,
            headers=signed.headers,
            stream=f"UA1_PART_{TEAM}~{part}",
            seq=1,
            num_delivered=2,
            timestamp=clock.now,
        )
        await js.queue.put(msg2)
        await _wait_until(lambda: msg2.ack_calls == 1)

        with connect_sqlite(str(db_path), row_factory=sqlite3.Row) as conn:
            assert conn.execute("SELECT COUNT(*) FROM domain_tasks").fetchone()[0] == 1
            assert conn.execute("SELECT COUNT(*) FROM protocol1_replay_ledger").fetchone()[0] == 1

        # Delivery 3: redelivered again (e.g. lost ack) -> duplicate fast path acks without re-running handler.
        msg3 = _FakeJetStreamMsg(
            subject=arrived,
            data=signed.frame_bytes,
            headers=signed.headers,
            stream=f"UA1_PART_{TEAM}~{part}",
            seq=1,
            num_delivered=3,
            timestamp=clock.now,
        )
        await js.queue.put(msg3)
        await _wait_until(lambda: msg3.ack_calls == 1)
        assert state["handler_runs"] == 2

        await receiver.stop()

    asyncio.run(scenario())


def test_c21_durable_consumer_spec_from_queue_consumer_reads_contract_limits() -> None:
    """C21: DurableConsumerSpec.from_queue_consumer pulls stream, name, max_deliver, and ack_wait from transport.json."""

    transport = contract_transport()
    edge_qc = edge_consumer(transport, TEAM, "web")
    edge_spec = DurableConsumerSpec.from_queue_consumer(edge_qc)
    assert edge_spec.stream == f"UA1_EDGE_WORK_{TEAM}"
    assert edge_spec.consumer == f"edge~{TEAM}~web"
    assert edge_spec.max_deliver == int(transport["consumers"]["edge"]["max_deliveries"])
    assert edge_spec.ack_wait_seconds == float(transport["consumers"]["edge"]["ack_wait_seconds"])

    for qc in agent_consumers(transport, TEAM, "lead", 8):
        spec = DurableConsumerSpec.from_queue_consumer(qc)
        assert spec.stream == qc.stream
        assert spec.consumer == qc.name
        assert spec.max_deliver == int(qc.config["max_deliver"])
        assert spec.ack_wait_seconds == float(qc.config["ack_wait"])

    team_qc = next(qc for qc in team_consumers(transport, TEAM) if qc.name == f"team~{TEAM}")
    team_spec = DurableConsumerSpec.from_queue_consumer(team_qc)
    assert team_spec.stream == f"UA1_TEAM_WORK_{TEAM}"
    assert team_spec.max_deliver == int(transport["consumers"]["team_services"]["max_deliveries"])
    assert team_spec.ack_wait_seconds == float(transport["consumers"]["team_services"]["ack_wait_seconds"])

    with pytest.raises(ValueError, match="missing contract max_deliver or ack_wait"):
        DurableConsumerSpec.from_queue_consumer(QueueConsumer("S", {"name": "c"}))


def test_c22_full_agent_keeps_reading_control_queue_and_isolates_revocations_pause(tmp_path: Path) -> None:
    """C22: while inbox ready() is False (or paused on revocations), control~<agent> keeps admitting."""

    clock = _FakeClock()
    _trust, gw_id, _lead_id, _nc, _gw_live, lead_live = _build_trust_and_hosts(tmp_path, clock, partition_count=8)
    ts_id = example_identity("team-services-1", "test-services-key-1", 2)
    settings = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "c22.db")))
    ledger = Protocol1ReplayLedger(settings, receiver_scope=f"lead:{TEAM}")
    js = _BindOnlyFakeJetStream(per_consumer=True)
    setter = DeadLetterSetter(lead_live)

    inbox_ready = {"flag": False}
    inbox_admitted: list[str] = []
    control_admitted: list[str] = []

    async def inbox_handler(delivery: DurableDelivery) -> ReplayStatus:
        inbox_admitted.append(delivery.verified.frame.message_id)
        return ledger.record_standalone(delivery.admission)

    async def control_handler(delivery: DurableDelivery) -> ReplayStatus:
        control_admitted.append(delivery.verified.frame.message_id)
        return ledger.record_standalone(delivery.admission)

    consumers_by_name = {qc.name: qc for qc in agent_consumers(contract_transport(), TEAM, "lead", 8)}
    part = agent_partition(TEAM, "lead", 8)
    agent_receiver = Receiver(INSTALLATION, TEAM, "agent", "lead", "lead-host-1", agent_role="lead")

    inbox_receiver = Protocol1DurableReceiver(
        spec=DurableConsumerSpec.from_queue_consumer(
            consumers_by_name["agent~lead"],
            name=f"p1:agent:{TEAM}:lead",
            policy=FetchPolicy.CONTINUOUS,
            ready=lambda: inbox_ready["flag"],
        ),
        js=js,
        live=lead_live,
        receiver=agent_receiver,
        handler=inbox_handler,
        replay_ledger=ledger,
        dead_letter_setter=setter,
        pause_on_revocations_seconds=30.0,
    )
    control_receiver = Protocol1DurableReceiver(
        spec=DurableConsumerSpec.from_queue_consumer(
            consumers_by_name["control~lead"],
            name=f"p1:control:{TEAM}:lead",
            policy=FetchPolicy.CONTINUOUS,
            ready=None,
        ),
        js=js,
        live=lead_live,
        receiver=agent_receiver,
        handler=control_handler,
        replay_ledger=ledger,
        dead_letter_setter=setter,
        pause_on_revocations_seconds=30.0,
    )

    req_body = _load_example_body("task.request", "for-person.json")
    authority = _signed_root_authority(gw_id, root_task_id=req_body["work"]["root_task_id"], issued_at=clock.now)
    signed_req = sign_durable_frame(
        identity=gw_id,
        kind="task.request",
        team=TEAM,
        body=req_body,
        audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "lead"},
        issued_at=clock.now,
        authority=authority,
    )
    stop_body = _load_example_body("task.stop", "from-team-services.json")
    signed_stop1 = sign_durable_frame(
        identity=ts_id,
        kind="task.stop",
        team=TEAM,
        body=stop_body,
        audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "lead"},
        issued_at=clock.now,
    )
    signed_stop2 = sign_durable_frame(
        identity=ts_id,
        kind="task.stop",
        team=TEAM,
        body={**stop_body, "stop_id": "stop_4"},
        audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "lead"},
        issued_at=clock.now,
    )

    async def scenario() -> None:
        await inbox_receiver.start()
        await control_receiver.start()

        # 1. Agent inbox is full (ready=False): inbox returns message via nak while control queue admits & acks.
        inbox_msg = _FakeJetStreamMsg(
            subject=arrival_subject(signed_req.subject, count=8),
            data=signed_req.frame_bytes,
            headers=signed_req.headers,
            stream=f"UA1_PART_{TEAM}~{part}",
            seq=1,
            timestamp=clock.now,
        )
        ctrl_msg1 = _FakeJetStreamMsg(
            subject=arrival_subject(signed_stop1.subject, count=8),
            data=signed_stop1.frame_bytes,
            headers=signed_stop1.headers,
            stream=f"UA1_PART_{TEAM}~{part}",
            seq=2,
            timestamp=clock.now,
        )
        await js.queue_for("agent~lead").put(inbox_msg)
        await js.queue_for("control~lead").put(ctrl_msg1)
        await _wait_until(lambda: len(inbox_msg.nak_calls) == 1 and ctrl_msg1.ack_calls == 1)
        assert inbox_admitted == []
        assert control_admitted == [signed_stop1.message_id]

        # 2. Trigger revocations_not_current pause on inbox_receiver: ONLY inbox_receiver pauses; control keeps pulling.
        inbox_ready["flag"] = True
        assert await inbox_receiver._is_ready() is True
        paused_msg = _FakeJetStreamMsg(
            subject=arrival_subject(signed_req.subject, count=8),
            data=signed_req.frame_bytes,
            headers=signed_req.headers,
            stream=f"UA1_PART_{TEAM}~{part}",
            seq=3,
            timestamp=clock.now,
        )
        await inbox_receiver._handle_frame_refused(
            paused_msg,
            raw_bytes=signed_req.frame_bytes,
            refused=FrameRefused("revocations_not_current", "stale own revocations", at="/issuer"),
        )
        assert await inbox_receiver._is_ready() is False
        assert await control_receiver._is_ready() is True

        ctrl_msg2 = _FakeJetStreamMsg(
            subject=arrival_subject(signed_stop2.subject, count=8),
            data=signed_stop2.frame_bytes,
            headers=signed_stop2.headers,
            stream=f"UA1_PART_{TEAM}~{part}",
            seq=4,
            timestamp=clock.now,
        )
        await js.queue_for("control~lead").put(ctrl_msg2)
        await _wait_until(lambda: ctrl_msg2.ack_calls == 1)
        assert control_admitted == [signed_stop1.message_id, signed_stop2.message_id]
        assert inbox_admitted == []

        await inbox_receiver.stop()
        await control_receiver.stop()

    asyncio.run(scenario())


def test_c23_edge_adapter_cannot_redirect_delivery_refused_to_gateway_route(tmp_path: Path) -> None:
    """C23: An edge_adapter-signed task.request naming a gateway route in body.work.reply_to
    must not direct delivery.refused to that gateway edge when the handler supplies no trusted reply_edge."""

    clock = _FakeClock()
    _trust, _gw_id, lead_id, _nc, _gw_live, lead_live = _build_trust_and_hosts(tmp_path, clock, partition_count=8)
    edge_id = example_identity("edge-adapter-1", "test-edge-key-1", 1)
    settings = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "c23.db")))
    outbox_repo = Protocol1DurableOutboxRepository(settings)
    js = _BindOnlyFakeJetStream()

    # Build an edge_adapter task.request whose untrusted body names gateway route "web".
    body = _load_example_body("task.request", "for-person.json")
    body["work"]["origin"] = "outside_agent"
    body["work"]["reply_to"] = {"target": "edge", "id": "web"}
    body["work"].pop("delivery_ref", None)
    body["work"].pop("delivery_mode", None)
    signed = sign_durable_frame(
        identity=edge_id,
        kind="task.request",
        team=TEAM,
        body=body,
        audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "lead"},
        issued_at=clock.now,
    )
    part = agent_partition(TEAM, "lead", 8)
    inbox_qc = next(qc for qc in agent_consumers(contract_transport(), TEAM, "lead", 8) if qc.name == "agent~lead")
    spec = DurableConsumerSpec.from_queue_consumer(inbox_qc, name=f"p1:agent:{TEAM}:lead")
    ledger = Protocol1ReplayLedger(settings, receiver_scope=f"lead:{TEAM}")
    outbox = Protocol1DurableOutbox(
        outbox_repo,
        js,
        owner_scope=f"lead:{TEAM}:lead-host-1",
        identity_provider=lambda: lead_id,
        clock=clock,
    )

    async def refusing_handler(_delivery: DurableDelivery) -> ReplayStatus:
        raise DeliveryRefused("edge_not_allowed", task_id=body["task_id"])

    receiver = Protocol1DurableReceiver(
        spec=spec,
        js=js,
        live=lead_live,
        receiver=Receiver(INSTALLATION, TEAM, "agent", "lead", "lead-host-1", agent_role="lead"),
        handler=refusing_handler,
        replay_ledger=ledger,
        dead_letter_setter=DeadLetterSetter(lead_live),
        outbox=outbox,
    )
    msg = _FakeJetStreamMsg(
        subject=arrival_subject(signed.subject, count=8),
        data=signed.frame_bytes,
        headers=signed.headers,
        stream=f"UA1_PART_{TEAM}~{part}",
        seq=1,
        timestamp=clock.now,
    )
    asyncio.run(receiver._handle_message(msg))
    assert msg.ack_calls == 1
    assert len(js.published) == 1
    ref_subject, ref_bytes, ref_headers = js.published[0]
    assert ref_headers[HEADER_KIND] == "delivery.refused"
    assert ref_subject == f"ua.v1.{TEAM}.{lead_id.runtime}.work.team"
    ref_doc = json.loads(ref_bytes.decode("utf-8"))
    assert ref_doc["audience"] == {
        "installation": INSTALLATION,
        "team": TEAM,
        "target": "team_services",
        "id": TEAM,
    }


def test_c24_delivery_refused_atomic_with_replay_and_no_duplicate_on_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C24: On a shared store, delivery.refused outbox + replay row commit in one transaction;
    on separate stores, replay is recorded first so a failing replay write never emits repeated refusals."""

    clock = _FakeClock()
    _trust, gw_id, lead_id, _nc, _gw_live, lead_live = _build_trust_and_hosts(tmp_path, clock, partition_count=8)

    # --- Case 1: shared store (atomic transaction rolls back both on write error) ---
    shared_settings = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "c24_shared.db")))
    outbox_repo = Protocol1DurableOutboxRepository(shared_settings)
    ledger = Protocol1ReplayLedger(shared_settings, receiver_scope=f"lead:{TEAM}")
    js = _BindOnlyFakeJetStream()
    outbox = Protocol1DurableOutbox(
        outbox_repo,
        js,
        owner_scope=f"lead:{TEAM}:lead-host-1",
        identity_provider=lambda: lead_id,
        clock=clock,
    )
    assert outbox.shares_storage(ledger.settings) is True

    body = _load_example_body("task.request", "for-person.json")
    authority = _signed_root_authority(gw_id, root_task_id=body["work"]["root_task_id"], issued_at=clock.now)
    signed = sign_durable_frame(
        identity=gw_id,
        kind="task.request",
        team=TEAM,
        body=body,
        audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "lead"},
        issued_at=clock.now,
        authority=authority,
    )
    part = agent_partition(TEAM, "lead", 8)
    inbox_qc = next(qc for qc in agent_consumers(contract_transport(), TEAM, "lead", 8) if qc.name == "agent~lead")
    spec = DurableConsumerSpec.from_queue_consumer(inbox_qc, name=f"p1:agent:{TEAM}:lead")

    async def refusing_handler(_delivery: DurableDelivery) -> ReplayStatus:
        raise DeliveryRefused("task_unknown", task_id=body["task_id"])

    receiver = Protocol1DurableReceiver(
        spec=spec,
        js=js,
        live=lead_live,
        receiver=Receiver(INSTALLATION, TEAM, "agent", "lead", "lead-host-1", agent_role="lead"),
        handler=refusing_handler,
        replay_ledger=ledger,
        dead_letter_setter=DeadLetterSetter(lead_live),
        outbox=outbox,
    )

    real_insert = outbox_repo._insert_entry_on_conn
    fail_once = {"fail": True}

    def flaky_insert(conn: Any, entry: Any) -> Any:
        if fail_once["fail"]:
            fail_once["fail"] = False
            raise RuntimeError("simulated sqlite busy after record_replay")
        return real_insert(conn, entry)

    monkeypatch.setattr(outbox_repo, "_insert_entry_on_conn", flaky_insert)

    msg1 = _FakeJetStreamMsg(
        subject=arrival_subject(signed.subject, count=8),
        data=signed.frame_bytes,
        headers=signed.headers,
        stream=f"UA1_PART_{TEAM}~{part}",
        seq=1,
        timestamp=clock.now,
    )
    with pytest.raises(RuntimeError, match="simulated sqlite busy"):
        asyncio.run(receiver._handle_message(msg1))
    # Both replay row and outbox row rolled back atomically; zero refusals emitted.
    assert js.published == []
    assert outbox_repo.pending_backlog(outbox.owner_scope).pending_count == 0
    assert ledger.lookup(ReplayKey(INSTALLATION, gw_id.runtime, 1, signed.message_id)) is None

    # Redelivery succeeds once and commits both replay and outbox rows together.
    msg2 = _FakeJetStreamMsg(
        subject=arrival_subject(signed.subject, count=8),
        data=signed.frame_bytes,
        headers=signed.headers,
        stream=f"UA1_PART_{TEAM}~{part}",
        seq=1,
        timestamp=clock.now,
        num_delivered=2,
    )
    asyncio.run(receiver._handle_message(msg2))
    assert msg2.ack_calls == 1
    assert len(js.published) == 1
    assert ledger.lookup(ReplayKey(INSTALLATION, gw_id.runtime, 1, signed.message_id)) is not None

    # A third delivery (lost ack) hits the duplicate fast path and emits no second refusal.
    msg3 = _FakeJetStreamMsg(
        subject=arrival_subject(signed.subject, count=8),
        data=signed.frame_bytes,
        headers=signed.headers,
        stream=f"UA1_PART_{TEAM}~{part}",
        seq=1,
        timestamp=clock.now,
        num_delivered=3,
    )
    asyncio.run(receiver._handle_message(msg3))
    assert msg3.ack_calls == 1
    assert len(js.published) == 1

    # --- Case 2: separate stores (F26: enqueue idempotently before standalone replay, publish after replay commits) ---
    sep_outbox_settings = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "c24_outbox.db")))
    sep_ledger_settings = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "c24_ledger.db")))
    sep_repo = Protocol1DurableOutboxRepository(sep_outbox_settings)
    sep_ledger = Protocol1ReplayLedger(sep_ledger_settings, receiver_scope=f"lead:{TEAM}")
    sep_js = _BindOnlyFakeJetStream()
    sep_outbox = Protocol1DurableOutbox(
        sep_repo,
        sep_js,
        owner_scope=f"lead:{TEAM}:lead-host-1",
        identity_provider=lambda: lead_id,
        clock=clock,
    )
    assert sep_outbox.shares_storage(sep_ledger.settings) is False

    # 2a. Outbox enqueue fails first -> replay is NOT recorded so redelivery still emits delivery.refused.
    real_enqueue = sep_repo.enqueue
    fail_enqueue = {"fail": True}

    def flaky_enqueue(entry: Any, **kwargs: Any) -> Any:
        if fail_enqueue["fail"]:
            fail_enqueue["fail"] = False
            raise RuntimeError("simulated outbox store outage")
        return real_enqueue(entry, **kwargs)

    monkeypatch.setattr(sep_repo, "enqueue", flaky_enqueue)

    # 2b. Standalone replay write fails next -> nothing published on wire yet; retry reuses the single deduplicated outbox row.
    real_standalone = sep_ledger.record_standalone
    fail_ledger = {"fail": True}

    def flaky_standalone(admission: ReplayAdmission) -> ReplayStatus:
        if fail_ledger["fail"]:
            fail_ledger["fail"] = False
            raise RuntimeError("simulated replay store outage")
        return real_standalone(admission)

    monkeypatch.setattr(sep_ledger, "record_standalone", flaky_standalone)

    sep_receiver = Protocol1DurableReceiver(
        spec=spec,
        js=sep_js,
        live=lead_live,
        receiver=Receiver(INSTALLATION, TEAM, "agent", "lead", "lead-host-1", agent_role="lead"),
        handler=refusing_handler,
        replay_ledger=sep_ledger,
        dead_letter_setter=DeadLetterSetter(lead_live),
        outbox=sep_outbox,
    )
    sep_msg0 = _FakeJetStreamMsg(
        subject=arrival_subject(signed.subject, count=8),
        data=signed.frame_bytes,
        headers=signed.headers,
        stream=f"UA1_PART_{TEAM}~{part}",
        seq=2,
        timestamp=clock.now,
    )
    with pytest.raises(RuntimeError, match="simulated outbox store outage"):
        asyncio.run(sep_receiver._handle_message(sep_msg0))
    assert sep_js.published == []
    assert sep_repo.pending_backlog(sep_outbox.owner_scope).pending_count == 0

    sep_msg1 = _FakeJetStreamMsg(
        subject=arrival_subject(signed.subject, count=8),
        data=signed.frame_bytes,
        headers=signed.headers,
        stream=f"UA1_PART_{TEAM}~{part}",
        seq=2,
        timestamp=clock.now,
        num_delivered=2,
    )
    with pytest.raises(RuntimeError, match="simulated replay store outage"):
        asyncio.run(sep_receiver._handle_message(sep_msg1))
    assert sep_js.published == []
    assert sep_repo.pending_backlog(sep_outbox.owner_scope).pending_count == 1

    sep_msg2 = _FakeJetStreamMsg(
        subject=arrival_subject(signed.subject, count=8),
        data=signed.frame_bytes,
        headers=signed.headers,
        stream=f"UA1_PART_{TEAM}~{part}",
        seq=2,
        timestamp=clock.now,
        num_delivered=3,
    )
    asyncio.run(sep_receiver._handle_message(sep_msg2))
    assert sep_msg2.ack_calls == 1
    assert len(sep_js.published) == 1
    assert sep_repo.pending_backlog(sep_outbox.owner_scope).pending_count == 0


def test_f26_post_commit_ack_failure_on_final_delivery_never_dead_letters(tmp_path: Path) -> None:
    """F26 / FA-7: ack() / before_send() failure after handler commit on max_deliver never sets aside as handler_failed."""

    clock = _FakeClock()
    _trust, gw_id, _lead_id, nc, _gw_live, lead_live = _build_trust_and_hosts(tmp_path, clock)
    settings = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "f26.db")))
    ledger = Protocol1ReplayLedger(settings, receiver_scope=f"lead:{TEAM}")
    js = _BindOnlyFakeJetStream()

    inbox_qc = next(qc for qc in agent_consumers(contract_transport(), TEAM, "lead", 8) if qc.name == "agent~lead")
    spec = DurableConsumerSpec.from_queue_consumer(inbox_qc, name=f"p1:inbox:{TEAM}:lead")

    async def committing_handler(delivery: DurableDelivery) -> ReplayStatus:
        return ledger.record_standalone(delivery.admission)

    receiver = Protocol1DurableReceiver(
        spec=spec,
        js=js,
        live=lead_live,
        receiver=Receiver(INSTALLATION, TEAM, "agent", "lead", "lead-host-1", agent_role="lead"),
        handler=committing_handler,
        replay_ledger=ledger,
        dead_letter_setter=DeadLetterSetter(lead_live),
    )

    body = _load_example_body("task.request", "for-person.json")
    authority = _signed_root_authority(gw_id, root_task_id=body["work"]["root_task_id"], issued_at=clock.now)
    audience = {"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "lead"}
    signed = sign_durable_frame(
        identity=gw_id, kind="task.request", team=TEAM, body=body, audience=audience, issued_at=clock.now, authority=authority
    )
    part = agent_partition(TEAM, "lead", 8)

    class _AckFailingMsg(_FakeJetStreamMsg):
        async def ack(self) -> None:
            raise ConnectionError("nats transient disconnect on ack")

    final_msg = _AckFailingMsg(
        subject=arrival_subject(signed.subject, count=8),
        data=signed.frame_bytes,
        headers=signed.headers,
        stream=f"UA1_PART_{TEAM}~{part}",
        seq=50,
        timestamp=clock.now,
        num_delivered=spec.max_deliver,
    )
    # _handle_message swallows the post-commit ack error cleanly instead of propagating to _on_handler_error / DLQ.
    asyncio.run(receiver._handle_message(final_msg))
    assert receiver.hold_tracker.active_count == 0
    assert nc.dlq_publishes == []

    # C75: exercise a real post-commit handler exception through PullRunner._deliver on max_deliver
    # (without manually seeding _verified_in_flight) and verify zero DLQ holds/publishes and clean map pop.
    body2 = _load_example_body("task.request", "for-person.json")
    body2["work"]["root_task_id"] = "task_f26_post_commit_exc"
    authority2 = _signed_root_authority(gw_id, root_task_id=body2["work"]["root_task_id"], issued_at=clock.now)
    signed2 = sign_durable_frame(
        identity=gw_id, kind="task.request", team=TEAM, body=body2, audience=audience, issued_at=clock.now, authority=authority2
    )

    async def commit_then_raise_handler(delivery: DurableDelivery) -> ReplayStatus:
        ledger.record_standalone(delivery.admission)
        raise RuntimeError("post-commit boom")

    receiver_post_exc = Protocol1DurableReceiver(
        spec=spec,
        js=js,
        live=lead_live,
        receiver=Receiver(INSTALLATION, TEAM, "agent", "lead", "lead-host-1", agent_role="lead"),
        handler=commit_then_raise_handler,
        replay_ledger=ledger,
        dead_letter_setter=DeadLetterSetter(lead_live),
    )
    post_exc_msg = _AckFailingMsg(
        subject=arrival_subject(signed2.subject, count=8),
        data=signed2.frame_bytes,
        headers=signed2.headers,
        stream=f"UA1_PART_{TEAM}~{part}",
        seq=51,
        timestamp=clock.now,
        num_delivered=spec.max_deliver,
    )
    asyncio.run(receiver_post_exc.runner._deliver(post_exc_msg))
    assert receiver_post_exc.hold_tracker.active_count == 0
    assert nc.dlq_publishes == []
    assert receiver_post_exc._verified_in_flight == {}

    # Contrast: a pre-commit handler exception on max_deliver DOES dead-letter and still clears _verified_in_flight.
    body3 = _load_example_body("task.request", "for-person.json")
    body3["work"]["root_task_id"] = "task_f26_pre_commit_exc"
    authority3 = _signed_root_authority(gw_id, root_task_id=body3["work"]["root_task_id"], issued_at=clock.now)
    signed3 = sign_durable_frame(
        identity=gw_id, kind="task.request", team=TEAM, body=body3, audience=audience, issued_at=clock.now, authority=authority3
    )

    async def pre_commit_raise_handler(_delivery: DurableDelivery) -> ReplayStatus:
        raise RuntimeError("pre-commit boom")

    receiver_pre_exc = Protocol1DurableReceiver(
        spec=spec,
        js=js,
        live=lead_live,
        receiver=Receiver(INSTALLATION, TEAM, "agent", "lead", "lead-host-1", agent_role="lead"),
        handler=pre_commit_raise_handler,
        replay_ledger=ledger,
        dead_letter_setter=DeadLetterSetter(lead_live),
    )
    pre_exc_msg = _FakeJetStreamMsg(
        subject=arrival_subject(signed3.subject, count=8),
        data=signed3.frame_bytes,
        headers=signed3.headers,
        stream=f"UA1_PART_{TEAM}~{part}",
        seq=52,
        timestamp=clock.now,
        num_delivered=spec.max_deliver,
    )

    async def _deliver_and_drain() -> None:
        await receiver_pre_exc.runner._deliver(pre_exc_msg)
        await receiver_pre_exc.hold_tracker.drain()

    asyncio.run(_deliver_and_drain())
    assert receiver_pre_exc._verified_in_flight == {}
    assert len(nc.dlq_publishes) == 2


def test_protocol1_durable_receiver_pauses_while_disconnected_exits_on_close_and_skips_nak(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Protocol1DurableReceiver wires nc.is_connected/is_closed into PullRunner and skips nak when disconnected."""

    from nats.errors import ConnectionClosedError
    import custom_transport.nats_pull as nats_pull
    from custom_transport.nats_pull import RETURNED

    monkeypatch.setattr(nats_pull, "NOT_READY_POLL_SECONDS", 0.02)

    clock = _FakeClock()
    _trust, gw_id, _lead_id, nc, _gw_live, lead_live = _build_trust_and_hosts(tmp_path, clock)
    nc.is_connected = False  # type: ignore[attr-defined]
    nc.is_closed = False  # type: ignore[attr-defined]

    settings = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "conn.db")))
    ledger = Protocol1ReplayLedger(settings, receiver_scope=f"agent:{TEAM}:lead")
    js = _BindOnlyFakeJetStream()
    inbox_spec = DurableConsumerSpec.from_queue_consumer(
        next(qc for qc in agent_consumers(contract_transport(), TEAM, "lead", 8) if qc.name == "agent~lead"),
        policy=FetchPolicy.CONTINUOUS,
    )
    receiver_id = Receiver(INSTALLATION, TEAM, "agent", "lead", "lead-host-1", agent_role="lead")

    delivered_ids: list[str] = []
    stopped: list[tuple[str, Optional[BaseException]]] = []

    async def _handler(delivery: DurableDelivery) -> ReplayStatus:
        delivered_ids.append(delivery.verified.frame.message_id)
        return ledger.record_standalone(delivery.admission)

    receiver = Protocol1DurableReceiver(
        spec=inbox_spec,
        js=js,
        live=lead_live,
        receiver=receiver_id,
        handler=_handler,
        replay_ledger=ledger,
        dead_letter_setter=DeadLetterSetter(lead_live),
        on_stopped=lambda name, err: stopped.append((name, err)),
    )

    body = _load_example_body("task.request", "for-person.json")
    authority = _signed_root_authority(gw_id, root_task_id=body["work"]["root_task_id"], issued_at=clock.now)
    audience = {"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "lead"}
    signed = sign_durable_frame(
        identity=gw_id,
        kind="task.request",
        team=TEAM,
        body=body,
        audience=audience,
        issued_at=clock.now,
        authority=authority,
    )
    arrived = arrival_subject(signed.subject, count=8)
    msg = _FakeJetStreamMsg(
        subject=arrived,
        data=signed.frame_bytes,
        headers=signed.headers,
        stream=inbox_spec.stream,
        seq=1,
    )

    async def _run() -> None:
        await js.queue.put(msg)
        await receiver.start()
        try:
            # 1. While nc.is_connected is False, PullRunner pauses without issuing fetch().
            await asyncio.sleep(0.1)
            assert js.subscriptions[0].fetch_calls == 0
            assert delivered_ids == []

            # 2. Once nc.is_connected flips True, PullRunner resumes and delivers the queued frame.
            nc.is_connected = True  # type: ignore[attr-defined]
            await _wait_until(lambda: len(delivered_ids) == 1)
            assert delivered_ids == [signed.message_id]
            assert msg.ack_calls == 1

            # 3. _on_handler_error sends delayed nak while connected, and skips nak when disconnected.
            connected_err_msg = _FakeJetStreamMsg(
                subject=arrived,
                data=signed.frame_bytes,
                headers=signed.headers,
                stream=inbox_spec.stream,
                seq=2,
                num_delivered=1,
            )
            outcome_connected = await receiver._on_handler_error(connected_err_msg, RuntimeError("boom"))
            assert outcome_connected == RETURNED
            assert connected_err_msg.nak_calls == [UNHANDLED_RETURN_DELAY_SECONDS]

            nc.is_connected = False  # type: ignore[attr-defined]
            disconnected_err_msg = _FakeJetStreamMsg(
                subject=arrived,
                data=signed.frame_bytes,
                headers=signed.headers,
                stream=inbox_spec.stream,
                seq=3,
                num_delivered=1,
            )
            outcome_disconnected = await receiver._on_handler_error(disconnected_err_msg, RuntimeError("offline"))
            assert outcome_disconnected == RETURNED
            assert disconnected_err_msg.nak_calls == []

            # 4. When nc.is_closed becomes True, the pull loop exits cleanly and reports ConnectionClosedError.
            nc.is_closed = True  # type: ignore[attr-defined]
            assert receiver.runner.task is not None
            await asyncio.wait_for(receiver.runner.task, timeout=2.0)
            assert len(stopped) == 1
            assert isinstance(stopped[0][1], ConnectionClosedError)
        finally:
            await receiver.stop()

    asyncio.run(_run())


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

        # Commit both atomically via admit_once, then verify DUPLICATE skips apply, CONFLICT, and prune.
        pg_apply_calls: list[str] = []
        with connect_postgres(dsn, write_lock_key=PROTOCOL1_OUTBOX_WRITE_LOCK_KEY) as conn:
            conn.begin_write()
            assert (
                admit_once(
                    conn,
                    POSTGRES,
                    admission,
                    lambda c: (pg_apply_calls.append("new"), c.execute("INSERT INTO domain_pg_test (id) VALUES (%s)", ("r1",))),
                )
                is ReplayStatus.NEW
            )
            conn.commit()

        with connect_postgres(dsn, write_lock_key=PROTOCOL1_OUTBOX_WRITE_LOCK_KEY) as conn:
            conn.begin_write()
            assert (
                admit_once(conn, POSTGRES, admission, lambda _c: pg_apply_calls.append("dup"))
                is ReplayStatus.DUPLICATE
            )
            assert pg_apply_calls == ["new"]
            conflict = ReplayAdmission(**{**admission.__dict__, "frame_digest": "B" * 43})
            assert (
                admit_once(conn, POSTGRES, conflict, lambda _c: pg_apply_calls.append("conflict"))
                is ReplayStatus.CONFLICT
            )
            assert pg_apply_calls == ["new"]
            assert (
                prune_replay_ledger(
                    conn, POSTGRES, receiver_scope=f"gateway:{TEAM}", now_utc=admission.keep_until_utc + timedelta(seconds=1)
                )
                == 1
            )
            conn.commit()

        # Verify C24 enqueue_with_replay atomic commit and duplicate suppression on PostgreSQL.
        from storage.config import PostgresStorageSettings
        from storage.protocol1_durable_repository import NewDurableOutboxEntry

        pg_settings = StorageSettings(backend="postgres", postgres=PostgresStorageSettings(dsn=dsn))
        pg_outbox_repo = Protocol1DurableOutboxRepository(pg_settings)
        pg_admission = ReplayAdmission(
            receiver_scope=f"lead:{TEAM}",
            installation=INSTALLATION,
            runtime="gateway-1",
            membership_epoch=1,
            message_id="019a0000-0000-7000-8000-000000000101",
            kind="task.request",
            frame_digest="C" * 43,
            idempotency_key="task.request:pg_1",
            admitted_at_utc=clock.now,
            keep_until_utc=clock.now + timedelta(days=7),
        )
        pg_entry = NewDurableOutboxEntry(
            message_id="019a0000-0000-7000-8000-000000000102",
            owner_scope=f"lead:{TEAM}:lead-host-1",
            team_id=TEAM,
            kind="delivery.refused",
            primary_subject=f"ua.v1.{TEAM}.lead-host-1.work.team",
            primary_headers={"UA-Kind": "delivery.refused"},
            primary_frame_text="{}",
            primary_idempotency_key="delivery.refused:pg_1",
            created_at_utc=clock.now,
            expires_at_utc=clock.now + timedelta(days=7),
            effective_expires_at_utc=clock.now + timedelta(days=7),
        )
        status1, stored1 = pg_outbox_repo.enqueue_with_replay(pg_entry, pg_admission)
        assert status1 is ReplayStatus.NEW and stored1 is not None
        pg_entry_dup = NewDurableOutboxEntry(**{**pg_entry.__dict__, "message_id": "019a0000-0000-7000-8000-000000000103"})
        status2, stored2 = pg_outbox_repo.enqueue_with_replay(pg_entry_dup, pg_admission)
        assert status2 is ReplayStatus.DUPLICATE and stored2 is None
        assert pg_outbox_repo.get(pg_entry_dup.message_id) is None

        # Verify C77 prefix-based replay pruning on PostgreSQL (departed ephemeral workers).
        worker_ledger = Protocol1ReplayLedger(pg_settings, receiver_scope=f"agent:{TEAM}:worker-ephemeral-1")
        other_team_ledger = Protocol1ReplayLedger(pg_settings, receiver_scope="agent:other-team:worker-1")
        expired_worker_adm = ReplayAdmission(
            receiver_scope=f"agent:{TEAM}:worker-ephemeral-1",
            installation=INSTALLATION,
            runtime="worker-host-1",
            membership_epoch=1,
            message_id="019a0000-0000-7000-8000-000000000104",
            kind="task.answer",
            frame_digest="D" * 43,
            idempotency_key="task.answer:pg_exp",
            admitted_at_utc=clock.now - timedelta(days=8),
            keep_until_utc=clock.now - timedelta(hours=1),
        )
        other_team_adm = ReplayAdmission(
            receiver_scope="agent:other-team:worker-1",
            installation=INSTALLATION,
            runtime="worker-host-2",
            membership_epoch=1,
            message_id="019a0000-0000-7000-8000-000000000105",
            kind="task.answer",
            frame_digest="E" * 43,
            idempotency_key="task.answer:pg_other",
            admitted_at_utc=clock.now - timedelta(days=8),
            keep_until_utc=clock.now - timedelta(hours=1),
        )
        assert worker_ledger.record_standalone(expired_worker_adm) is ReplayStatus.NEW
        assert other_team_ledger.record_standalone(other_team_adm) is ReplayStatus.NEW
        assert worker_ledger.prune_scope_prefix(f"agent:{TEAM}:", now_utc=clock.now) == 1
        assert worker_ledger.lookup(expired_worker_adm.replay_key) is None
        assert other_team_ledger.lookup(other_team_adm.replay_key) == "E" * 43
    finally:
        with psycopg.connect(base_dsn, autocommit=True) as admin:
            admin.execute(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE')
