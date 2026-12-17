"""Tests for agent-side protocol 1 durable work (decision 54, decision 92, C03 atomic admission, task.result)."""

from __future__ import annotations

import asyncio
import json
import os
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

import pytest
from nats.js.errors import NotFoundError

from assistant_gateway.protocol1_work import (
    PROTOCOL1_DELIVERY_MODES,
    GatewayTaskAnswerDispatch,
    TargetWorkerEndedError,
    build_task_request_body,
)
from custom_agents.agent_host import AgentProcessHost, _HostedAgent
from custom_agents.protocol1_work import (
    AgentProtocol1WorkBridge,
    DecodedProtocol1TaskAnswer,
    DecodedProtocol1TaskRequest,
    build_task_result_body,
    decode_task_request_envelope,
)
from custom_agents.turn_action_outbox_runtime import (
    _explicit_suppressed_task_response_invalid_reason,
    _should_suppress_timer_response_after_notify_user,
)
from custom_messages.contracts.delivery_v1 import UserNotification
from custom_messages.contracts.replied_message_v1 import RepliedMessage
from custom_messages.contracts.task_v1 import (
    Task,
    TaskAnswer,
    TaskQuery,
    TaskQueryChoiceOption,
)
from custom_messages.enums import (
    MessageMetaType,
    ProgressState,
    RecoverablePauseTrigger,
    RequesterType,
    TaskQueryDecision,
    TaskQueryReason,
)
from custom_messages.wire.frame import HEADER_KIND, Receiver, verify_frame
from custom_messages.wire.partitions import arrival_subject
from custom_transport.protocol1.authority_tokens import root_task_token
from custom_transport.protocol1.dead_letters import DeadLetterSetter
from custom_transport.protocol1.delivery_refs import DeliveryRefs
from protocol1_durable.durable_outbox import Protocol1DurableOutbox, sign_durable_frame
from custom_transport.protocol1.joining import HostProfile
from ua_kernel.instance_layout import InstanceLayout
from storage.config import PostgresStorageSettings, SqliteStorageSettings, StorageSettings
from storage.protocol1_durable_repository import Protocol1DurableOutboxRepository
from storage.protocol1_replay_ledger import (
    Protocol1ReplayLedger,
    ReplayAdmission,
    ReplayStatus,
)
from storage.runtime_custody import RuntimeCustodyLost
from storage.runtime_state_repository import create_runtime_state_repository
from tests.runtime_snapshot_fixtures import snapshot_json
from tests.test_gateway_protocol1_work import _setup_gateway_stack
from tests.test_protocol1_durable_receiver import (
    INSTALLATION,
    TEAM,
    _BindOnlyFakeJetStream,
    _FakeClock,
    _FakeJetStreamMsg,
    _build_trust_and_hosts,
)

PERSON_REF_ALICE = "p-AbCdEfGhIjKlMnOpQrStUv"
PERSON_REF_UNKNOWN = "p-ZzYyXxWwVvUuTtSsRrQqPp"


def _sign_gateway_task_request(
    *,
    gw_id: Any,
    target_agent_id: str,
    clock: _FakeClock,
    task_id: str,
    delivery_ref: str,
    reply_edge: str = "web",
    delivery_mode: str = "interactive",
    origin: Optional[str] = None,
    conversation_id: str = "conv_1",
    person_ref: str = PERSON_REF_ALICE,
    instructions: str = "Summarize today's notes",
    parallel_thread: bool = False,
    follows_task_id: Optional[str] = None,
    time_zone: Optional[str] = "UTC",
    replied_message: Optional[RepliedMessage] = None,
) -> Any:
    body = build_task_request_body(
        task_id=task_id,
        instructions=instructions,
        delivery_ref=delivery_ref,
        reply_edge=reply_edge,
        delivery_mode=delivery_mode,
        origin=origin,
        conversation_id=conversation_id,
        follows_task_id=follows_task_id,
        time_zone=time_zone,
        parallel_thread=parallel_thread,
        replied_message=replied_message,
    )
    authority = root_task_token(
        gw_id,
        team=TEAM,
        person_ref=person_ref,
        root_task_id=task_id,
        request_id=f"req_{task_id}",
        issued=clock.now,
    )
    audience = {
        "installation": INSTALLATION,
        "team": TEAM,
        "target": "agent",
        "id": target_agent_id,
    }
    return sign_durable_frame(
        identity=gw_id,
        kind="task.request",
        team=TEAM,
        body=body,
        audience=audience,
        authority=authority,
        issued_at=clock.now,
    )


class _LiveConsumerQueue:
    """In-memory JetStream consumer state tracking pending, in-flight, and delayed-nak messages."""

    def __init__(self, initial: list[Any], *, nak_redeliver_delay: float = 0.03) -> None:
        self.pending: list[Any] = list(initial)
        self.in_flight: list[Any] = []
        self.delayed: list[Any] = []
        self.nak_redeliver_delay = nak_redeliver_delay
        self._wakeup = asyncio.Event()
        if self.pending:
            self._wakeup.set()

    def enqueue(self, msg: Any) -> None:
        self.pending.append(msg)
        self._wakeup.set()

    def _wrap_settlement(self, msg: Any) -> None:
        if getattr(msg, "_queue_wrapped", False):
            return
        orig_ack = msg.ack
        orig_term = msg.term
        orig_nak = msg.nak

        async def _ack() -> None:
            await orig_ack()
            if msg in self.in_flight:
                self.in_flight.remove(msg)

        async def _term() -> None:
            await orig_term()
            if msg in self.in_flight:
                self.in_flight.remove(msg)

        async def _nak(*, delay: Optional[float] = None) -> None:
            await orig_nak(delay=delay)
            if msg in self.in_flight:
                self.in_flight.remove(msg)
            self.delayed.append(msg)

            async def _requeue() -> None:
                await asyncio.sleep(self.nak_redeliver_delay)
                if msg in self.delayed:
                    self.delayed.remove(msg)
                    msg.metadata.num_delivered += 1
                    msg.is_acked = False
                    self.pending.append(msg)
                    self._wakeup.set()

            asyncio.create_task(_requeue())

        msg.ack = _ack
        msg.term = _term
        msg.nak = _nak
        msg._queue_wrapped = True

    def info(self) -> Any:
        return SimpleNamespace(
            num_pending=len(self.pending),
            num_ack_pending=len(self.in_flight) + len(self.delayed),
        )


class _DrainFakeSub:
    def __init__(self, queue: _LiveConsumerQueue) -> None:
        self._queue = queue
        self.unsubscribed = False

    async def fetch(self, batch: int = 1, timeout: float = 0.25) -> list[Any]:
        if not self._queue.pending:
            self._queue._wakeup.clear()
            try:
                await asyncio.wait_for(self._queue._wakeup.wait(), timeout=min(timeout, 0.05))
            except asyncio.TimeoutError as exc:
                raise TimeoutError() from exc
        if not self._queue.pending:
            raise TimeoutError()
        taken = self._queue.pending[: max(1, int(batch))]
        del self._queue.pending[: len(taken)]
        for msg in taken:
            self._queue._wrap_settlement(msg)
            self._queue.in_flight.append(msg)
        return taken

    async def unsubscribe(self) -> None:
        self.unsubscribed = True


class _OrderedBindJetStream(_BindOnlyFakeJetStream):
    def __init__(
        self,
        batches_by_consumer: Optional[dict[str, list[list[Any]]]] = None,
        *,
        nak_redeliver_delay: float = 0.03,
    ) -> None:
        super().__init__()
        self.queues: dict[str, _LiveConsumerQueue] = {}
        for name, batches in (batches_by_consumer or {}).items():
            flat = [msg for batch in batches for msg in batch]
            self.queues[name] = _LiveConsumerQueue(flat, nak_redeliver_delay=nak_redeliver_delay)
        self.bind_order: list[str] = []
        self.missing_consumers: set[str] = set()
        self.unsubscribed_consumers: list[str] = []

    def enqueue(self, consumer_name: str, msg: Any) -> None:
        queue = self.queues.get(consumer_name)
        if queue is None:
            queue = _LiveConsumerQueue([])
            self.queues[consumer_name] = queue
        queue.enqueue(msg)

    async def consumer_info(self, stream: str, consumer: str) -> Any:
        _ = stream
        if consumer in self.missing_consumers:
            raise NotFoundError(code=404, err_code=10014, description="consumer not found")
        queue = self.queues.get(consumer)
        if queue is None:
            return SimpleNamespace(num_pending=0, num_ack_pending=0)
        return queue.info()

    async def pull_subscribe_bind(
        self,
        consumer: Optional[str] = None,
        stream: Optional[str] = None,
        *,
        durable: Optional[str] = None,
        **kwargs: Any,
    ) -> Any:
        name = durable or consumer or ""
        self.bind_order.append(name)
        if name in self.missing_consumers:
            raise NotFoundError(code=404, err_code=10014, description="consumer not found")
        if name in self.queues:
            sub = _DrainFakeSub(self.queues[name])
            orig_unsub = sub.unsubscribe

            async def _tracked_unsub() -> None:
                await orig_unsub()
                self.unsubscribed_consumers.append(name)

            sub.unsubscribe = _tracked_unsub  # type: ignore[method-assign]
            return sub
        return await super().pull_subscribe_bind(durable=name, stream=stream, **kwargs)


def _snapshot_json(owner_agent_id: str, task_id: str) -> str:
    _ = owner_agent_id
    return snapshot_json(task_id)


def test_decode_task_request_carries_parallel_thread_authority_and_zero_chat_fields(
    tmp_path: Path,
) -> None:
    """Decoded protocol 1 task.request carries verified authority, parallel_thread, delivery_ref, and zero chat fields."""

    clock = _FakeClock()
    trust, gw_id, lead_id, _nc, _gw_live, lead_live = _build_trust_and_hosts(tmp_path, clock, partition_count=8)
    _ = trust
    delivery_refs = DeliveryRefs(TEAM, b"test-delivery-ref-key-0123456789")
    dref = delivery_refs.ref("web:alice:thread-9")

    replied = RepliedMessage(author="requester", author_name="Alice", text="Earlier message", shortened=False)
    signed = _sign_gateway_task_request(
        gw_id=gw_id,
        target_agent_id="lead",
        clock=clock,
        task_id="task_p1_in_1",
        delivery_ref=dref,
        reply_edge="web",
        conversation_id="conv_p1_1",
        parallel_thread=True,
        follows_task_id="task_prev_1",
        time_zone="America/New_York",
        replied_message=replied,
    )

    db_path = str(tmp_path / "agent.db")
    settings = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=db_path))
    runtime_repo = create_runtime_state_repository(settings)
    outbox_repo = Protocol1DurableOutboxRepository(settings)
    replay_ledger = Protocol1ReplayLedger(settings, receiver_scope=f"agent:{TEAM}:lead")
    js = _OrderedBindJetStream()
    outbox = Protocol1DurableOutbox(
        outbox_repo,
        js,
        owner_scope=f"agent:{TEAM}:lead",
        identity_provider=lambda: lead_id,
        clock=clock,
        partitions=8,
    )

    admitted: list[DecodedProtocol1TaskRequest] = []

    async def on_task_request(decoded: DecodedProtocol1TaskRequest, admission: ReplayAdmission) -> ReplayStatus:
        status = runtime_repo.admit_protocol1_deferred_message(
            owner_agent_id="lead",
            owner_agent_name="TeamLead",
            team_id=TEAM,
            owner_named_agent_type="TeamLead",
            message_id=decoded.envelope.msg_header.message_id,
            envelope_json=decoded.envelope.model_dump_json(),
            first=False,
            expect_existing=False,
            replay_admission=admission,
        )
        if status is ReplayStatus.NEW:
            admitted.append(decoded)
        return status

    people = {PERSON_REF_ALICE: "alice"}
    bridge = AgentProtocol1WorkBridge(
        team_id=TEAM,
        agent_id="lead",
        outbox=outbox,
        replay_ledger=replay_ledger,
        identity_provider=lambda: lead_id,
        on_task_request=on_task_request,
        person_resolver=people.get,
        clock=clock,
    )
    _control_rx, inbox_rx = bridge.build_receivers(
        js=js,
        live=lead_live,
        dead_letter_setter=DeadLetterSetter(lead_live),
        installation=INSTALLATION,
        runtime_id=lead_id.runtime,
        partition_count=8,
    )

    msg = _FakeJetStreamMsg(
        subject=arrival_subject(signed.subject, 8),
        data=signed.frame_bytes,
        headers=signed.headers,
        stream=inbox_rx.spec.stream,
        seq=1,
        timestamp=clock.now,
    )
    asyncio.run(inbox_rx._handle_message(msg))
    assert msg.is_acked
    assert len(admitted) == 1
    decoded = admitted[0]
    assert decoded.task_id == "task_p1_in_1"
    assert decoded.root_task_id == "task_p1_in_1"
    assert decoded.reply_edge == "web"
    assert decoded.delivery_ref == dref
    assert decoded.parallel_thread is True
    assert decoded.person_ref == PERSON_REF_ALICE
    assert decoded.canonical_user_id == "alice"

    env = decoded.envelope
    assert env.msg_meta is not None and env.msg_meta.gateway_context is not None
    gw_ctx = env.msg_meta.gateway_context
    assert gw_ctx.delivery_ref == dref
    assert gw_ctx.delivery_mode == "interactive"
    assert gw_ctx.parallel_thread is True
    assert gw_ctx.canonical_user_id == "alice"
    assert gw_ctx.task_context is not None
    # Zero chat fields on GatewayContext or agent side (A2).
    for forbidden_field in ("session_key", "channel_name", "user_id", "chat_id", "thread_id"):
        assert not hasattr(gw_ctx, forbidden_field)
        assert forbidden_field not in gw_ctx.model_dump()
    assert gw_ctx.original_message_id is None
    assert env.msg_meta.conversation_id == "conv_p1_1"
    assert env.msg_meta.followup_to_task_id == "task_prev_1"
    assert env.msg_meta.request_timezone == "America/New_York"
    assert env.msg_meta.requester_type == RequesterType.USER_REQUESTER
    assert env.msg_content.replied_message is not None
    assert env.msg_content.replied_message.text == "Earlier message"

    # Unknown person_ref is refused with delivery.refused (task_unknown).
    unknown_signed = _sign_gateway_task_request(
        gw_id=gw_id,
        target_agent_id="lead",
        clock=clock,
        task_id="task_unknown_person",
        delivery_ref=dref,
        person_ref=PERSON_REF_UNKNOWN,
    )
    msg_bad = _FakeJetStreamMsg(
        subject=arrival_subject(unknown_signed.subject, 8),
        data=unknown_signed.frame_bytes,
        headers=unknown_signed.headers,
        stream=inbox_rx.spec.stream,
        seq=2,
        timestamp=clock.now,
    )
    asyncio.run(inbox_rx._handle_message(msg_bad))
    assert msg_bad.is_acked
    assert len(admitted) == 1
    refusals = [p for p in js.published if p[2].get(HEADER_KIND) == "delivery.refused"]
    assert len(refusals) == 1
    refused_frame = json.loads(refusals[0][1].decode())
    assert refused_frame["body"]["reason"] == "task_unknown"
    assert refused_frame["issuer"]["agent"] == "lead"


def _exercise_atomic_runtime_admission(settings: StorageSettings) -> None:
    repo = create_runtime_state_repository(settings)
    ledger = Protocol1ReplayLedger(settings, receiver_scope=f"agent:{TEAM}:lead_atomic")
    now = datetime(2026, 10, 22, 4, 30, tzinfo=timezone.utc)
    keep_until = now + timedelta(hours=1)

    # 1. Deferred message atomic admission + rollback on RuntimeCustodyLost.
    adm_rollback = ReplayAdmission(
        receiver_scope=ledger.receiver_scope,
        installation=INSTALLATION,
        runtime="gateway-1",
        membership_epoch=1,
        message_id="msg-rollback-1",
        kind="task.request",
        frame_digest="sha256:aaa",
        idempotency_key="ik-1",
        admitted_at_utc=now,
        keep_until_utc=keep_until,
    )
    with pytest.raises(RuntimeCustodyLost):
        repo.admit_protocol1_deferred_message(
            owner_agent_id="lead_atomic",
            owner_agent_name="TeamLead",
            team_id=TEAM,
            owner_named_agent_type="TeamLead",
            message_id="msg-rollback-1",
            envelope_json=json.dumps({"msg_header": {"message_id": "msg-rollback-1"}}),
            first=False,
            expect_existing=True,  # fails because no row exists yet!
            replay_admission=adm_rollback,
        )
    # Replay row MUST have rolled back with the failed domain write!
    assert ledger.lookup(adm_rollback.replay_key) is None

    # Succeeding write commits both domain row and replay row together.
    assert (
        repo.admit_protocol1_deferred_message(
            owner_agent_id="lead_atomic",
            owner_agent_name="TeamLead",
            team_id=TEAM,
            owner_named_agent_type="TeamLead",
            message_id="msg-rollback-1",
            envelope_json=json.dumps({"msg_header": {"message_id": "msg-rollback-1"}}),
            first=False,
            expect_existing=False,
            replay_admission=adm_rollback,
        )
        is ReplayStatus.NEW
    )
    assert ledger.lookup(adm_rollback.replay_key) == "sha256:aaa"
    assert len(repo.load_deferred_messages_by_owner("lead_atomic")) == 1

    # Exact duplicate returns DUPLICATE without adding a second deferred message.
    assert (
        repo.admit_protocol1_deferred_message(
            owner_agent_id="lead_atomic",
            owner_agent_name="TeamLead",
            team_id=TEAM,
            owner_named_agent_type="TeamLead",
            message_id="msg-rollback-1",
            envelope_json=json.dumps({"msg_header": {"message_id": "msg-rollback-1"}}),
            first=False,
            expect_existing=False,
            replay_admission=adm_rollback,
        )
        is ReplayStatus.DUPLICATE
    )

    # Conflicting digest on same replay key returns CONFLICT.
    adm_conflict = ReplayAdmission(
        receiver_scope=ledger.receiver_scope,
        installation=INSTALLATION,
        runtime="gateway-1",
        membership_epoch=1,
        message_id="msg-rollback-1",
        kind="task.request",
        frame_digest="sha256:different",
        idempotency_key="ik-1",
        admitted_at_utc=now,
        keep_until_utc=keep_until,
    )
    assert (
        repo.admit_protocol1_deferred_message(
            owner_agent_id="lead_atomic",
            owner_agent_name="TeamLead",
            team_id=TEAM,
            owner_named_agent_type="TeamLead",
            message_id="msg-rollback-1",
            envelope_json=json.dumps({"msg_header": {"message_id": "msg-conflict"}}),
            first=False,
            expect_existing=False,
            replay_admission=adm_conflict,
        )
        is ReplayStatus.CONFLICT
    )

    # 2. Task runtime snapshot atomic admission + rollback on RuntimeCustodyLost.
    adm_snap = ReplayAdmission(
        receiver_scope=ledger.receiver_scope,
        installation=INSTALLATION,
        runtime="gateway-1",
        membership_epoch=1,
        message_id="msg-snap-1",
        kind="task.request",
        frame_digest="sha256:snap1",
        idempotency_key="ik-snap-1",
        admitted_at_utc=now,
        keep_until_utc=keep_until,
    )
    with pytest.raises(RuntimeCustodyLost):
        repo.admit_protocol1_task_runtime(
            owner_agent_id="lead_atomic",
            owner_agent_name="TeamLead",
            team_id=TEAM,
            owner_named_agent_type="TeamLead",
            runtime_state_json=_snapshot_json("lead_atomic", "task_snap_1"),
            expect_existing=True,
            replay_admission=adm_snap,
        )
    assert ledger.lookup(adm_snap.replay_key) is None

    assert (
        repo.admit_protocol1_task_runtime(
            owner_agent_id="lead_atomic",
            owner_agent_name="TeamLead",
            team_id=TEAM,
            owner_named_agent_type="TeamLead",
            runtime_state_json=_snapshot_json("lead_atomic", "task_snap_1"),
            expect_existing=False,
            replay_admission=adm_snap,
        )
        is ReplayStatus.NEW
    )
    assert ledger.lookup(adm_snap.replay_key) == "sha256:snap1"
    assert len(repo.load_task_runtime_by_owner("lead_atomic")) == 1
    assert (
        repo.admit_protocol1_task_runtime(
            owner_agent_id="lead_atomic",
            owner_agent_name="TeamLead",
            team_id=TEAM,
            owner_named_agent_type="TeamLead",
            runtime_state_json=_snapshot_json("lead_atomic", "task_snap_1"),
            expect_existing=False,
            replay_admission=adm_snap,
        )
        is ReplayStatus.DUPLICATE
    )


def test_runtime_state_repository_sqlite_atomic_protocol1_admission_and_rollback(
    tmp_path: Path,
) -> None:
    """C03: SQLite RuntimeStateRepository commits replay ledger + task/deferred state atomically."""

    settings = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "rt.db")))
    _exercise_atomic_runtime_admission(settings)


@pytest.mark.postgres
def test_runtime_state_repository_postgres_atomic_protocol1_admission_and_rollback() -> None:
    """C03: PostgreSQL RuntimeStateRepository commits replay ledger + task/deferred state atomically."""

    dsn = os.environ.get("LIVE_TEST_POSTGRES_DSN", "").strip()
    if not dsn:
        pytest.skip("LIVE_TEST_POSTGRES_DSN is not set")
    settings = StorageSettings(backend="postgres", postgres=PostgresStorageSettings(dsn=dsn))
    _exercise_atomic_runtime_admission(settings)


def test_control_before_inbox_and_inbox_ready_gating_decision_54(tmp_path: Path) -> None:
    """Decision 54: control~<agent> starts before agent~<agent> and stays ready when inbox_ready() is False."""

    clock = _FakeClock()
    _trust, _gw_id, lead_id, _nc, _gw_live, lead_live = _build_trust_and_hosts(tmp_path, clock, partition_count=8)
    settings = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "d54.db")))
    outbox_repo = Protocol1DurableOutboxRepository(settings)
    replay_ledger = Protocol1ReplayLedger(settings, receiver_scope=f"agent:{TEAM}:lead")
    js = _OrderedBindJetStream()
    outbox = Protocol1DurableOutbox(
        outbox_repo,
        js,
        owner_scope=f"agent:{TEAM}:lead",
        identity_provider=lambda: lead_id,
        clock=clock,
        partitions=8,
    )

    ready_flag = {"ready": False}

    async def noop_admit(decoded: DecodedProtocol1TaskRequest, admission: ReplayAdmission) -> ReplayStatus:
        _ = (decoded, admission)
        return ReplayStatus.NEW

    bridge = AgentProtocol1WorkBridge(
        team_id=TEAM,
        agent_id="lead",
        outbox=outbox,
        replay_ledger=replay_ledger,
        identity_provider=lambda: lead_id,
        on_task_request=noop_admit,
        inbox_ready=lambda: ready_flag["ready"],
        partition_count_provider=lambda: 8,
        clock=clock,
    )
    control_rx, inbox_rx = bridge.build_receivers(
        js=js,
        live=lead_live,
        dead_letter_setter=DeadLetterSetter(lead_live),
        installation=INSTALLATION,
        runtime_id=lead_id.runtime,
        partition_count=8,
    )
    assert control_rx.spec.consumer == "control~lead"
    assert inbox_rx.spec.consumer == "agent~lead"
    assert asyncio.run(control_rx._is_ready()) is True
    assert asyncio.run(inbox_rx._is_ready()) is False
    ready_flag["ready"] = True
    assert asyncio.run(inbox_rx._is_ready()) is True

    fake_host = SimpleNamespace(
        live=lead_live,
        identity=lead_id,
        nc=SimpleNamespace(jetstream=lambda: js),
    )

    async def run_briefly() -> None:
        stop = asyncio.Event()
        task = asyncio.create_task(bridge.run(fake_host, stop))
        for _ in range(50):
            if len(js.bind_order) >= 2:
                break
            await asyncio.sleep(0.01)
        stop.set()
        await task

    asyncio.run(run_briefly())
    assert js.bind_order[:2] == ["control~lead", "agent~lead"]


def test_gone_lead_consumer_drain_order_and_live_signer_decision_92(tmp_path: Path) -> None:
    """Decision 92: replacement lead drains control~<old> then agent~<old>, admits recovered requests,
    and signs delivery.refused with its own live session."""

    clock = _FakeClock()
    trust, gw_id, lead_id, _nc, _gw_live, lead_live = _build_trust_and_hosts(tmp_path, clock, partition_count=8)
    delivery_refs = DeliveryRefs(TEAM, b"test-delivery-ref-key-0123456789")
    dref = delivery_refs.ref("telegram:alice:main")

    # "lead_old" is the gone lead (its session is already closed); "lead" (s-lead-1) is the live replacement lead.
    old_lead_id = "lead_old"

    # Frame 1 (on old lead's control queue): delivery.refused addressed to gone "lead_old".
    old_control_frame = sign_durable_frame(
        identity=gw_id,
        kind="delivery.refused",
        team=TEAM,
        body={
            "refused_message_id": "019a0000-0000-7000-8000-000000000001",
            "refused_kind": "task.result",
            "reason": "task_unknown",
            "task_id": "task_old_1",
        },
        audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": old_lead_id},
        issued_at=clock.now,
    )
    # Frame 2 (on old lead's inbox): valid task.request addressed to gone "lead_old".
    old_inbox_valid = _sign_gateway_task_request(
        gw_id=gw_id,
        target_agent_id=old_lead_id,
        clock=clock,
        task_id="task_recovered_1",
        delivery_ref=dref,
        person_ref=PERSON_REF_ALICE,
    )
    # Frame 3 (on old lead's inbox): task.request with unknown person_ref -> triggers delivery.refused signed by live "lead"!
    old_inbox_unknown = _sign_gateway_task_request(
        gw_id=gw_id,
        target_agent_id=old_lead_id,
        clock=clock,
        task_id="task_recovered_unknown",
        delivery_ref=dref,
        person_ref=PERSON_REF_UNKNOWN,
    )

    events: list[str] = []
    admitted: list[DecodedProtocol1TaskRequest] = []
    settings = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "d92.db")))
    outbox_repo = Protocol1DurableOutboxRepository(settings)
    replay_ledger = Protocol1ReplayLedger(settings, receiver_scope=f"agent:{TEAM}:lead")

    control_msg = _FakeJetStreamMsg(
        subject=arrival_subject(old_control_frame.subject, 8),
        data=old_control_frame.frame_bytes,
        headers=old_control_frame.headers,
        stream=f"UA1_PART_{TEAM}~0",
        seq=1,
        timestamp=clock.now,
    )
    inbox_msg_1 = _FakeJetStreamMsg(
        subject=arrival_subject(old_inbox_valid.subject, 8),
        data=old_inbox_valid.frame_bytes,
        headers=old_inbox_valid.headers,
        stream=f"UA1_PART_{TEAM}~0",
        seq=2,
        timestamp=clock.now,
    )
    inbox_msg_2 = _FakeJetStreamMsg(
        subject=arrival_subject(old_inbox_unknown.subject, 8),
        data=old_inbox_unknown.frame_bytes,
        headers=old_inbox_unknown.headers,
        stream=f"UA1_PART_{TEAM}~0",
        seq=3,
        timestamp=clock.now,
    )

    js = _OrderedBindJetStream(
        batches_by_consumer={
            f"control~{old_lead_id}": [[control_msg]],
            f"agent~{old_lead_id}": [[inbox_msg_1, inbox_msg_2]],
        }
    )
    outbox = Protocol1DurableOutbox(
        outbox_repo,
        js,
        owner_scope=f"agent:{TEAM}:lead",
        identity_provider=lambda: lead_id,
        clock=clock,
        partitions=8,
    )

    async def on_control(delivery: Any) -> ReplayStatus:
        events.append(f"control:{delivery.verified.frame.kind}")
        return replay_ledger.record_standalone(delivery.admission)

    async def on_task(decoded: DecodedProtocol1TaskRequest, admission: ReplayAdmission) -> ReplayStatus:
        events.append(f"inbox:{decoded.task_id}")
        admitted.append(decoded)
        return replay_ledger.record_standalone(admission)

    bridge = AgentProtocol1WorkBridge(
        team_id=TEAM,
        agent_id="lead",
        outbox=outbox,
        replay_ledger=replay_ledger,
        identity_provider=lambda: lead_id,
        on_task_request=on_task,
        on_control_delivery=on_control,
        person_resolver={PERSON_REF_ALICE: "alice"}.get,
        drain_quiescence_seconds=0.0,
        clock=clock,
    )

    asyncio.run(
        bridge.drain_gone_agent_consumers(
            old_lead_id,
            js=js,
            live=lead_live,
            dead_letter_setter=DeadLetterSetter(lead_live),
            installation=INSTALLATION,
            runtime_id=lead_id.runtime,
            partition_count=8,
            poll_interval=0.02,
        )
    )
    assert js.bind_order == [f"control~{old_lead_id}", f"agent~{old_lead_id}"]
    assert set(events) == {"control:delivery.refused", "inbox:task_recovered_1"}
    assert len(admitted) == 1
    assert admitted[0].taken_over_from_agent_id == old_lead_id
    assert control_msg.is_acked and inbox_msg_1.is_acked and inbox_msg_2.is_acked

    # Refusal for the bad frame on old lead's queue is signed with live replacement "lead"'s active session!
    refusals = [p for p in js.published if p[2].get(HEADER_KIND) == "delivery.refused"]
    assert len(refusals) == 1
    refused_payload = json.loads(refusals[0][1].decode())
    assert refused_payload["issuer"]["agent"] == "lead"
    assert refused_payload["issuer"]["session"] == "s-lead-1"
    verified_refusal = verify_frame(
        refusals[0][1],
        trust=trust,
        receiver=Receiver(INSTALLATION, TEAM, "team_services", TEAM, "team-services-1"),
        arrived_on=refusals[0][0],
        now=clock.now,
        replay=lambda _key: None,
    )
    assert verified_refusal.frame.kind == "delivery.refused"

    # Draining an already-deleted gone consumer returns cleanly.
    js.missing_consumers.update({"control~lead_deleted", "agent~lead_deleted"})
    asyncio.run(
        bridge.drain_gone_agent_consumers(
            "lead_deleted",
            js=js,
            live=lead_live,
            dead_letter_setter=DeadLetterSetter(lead_live),
            installation=INSTALLATION,
            runtime_id=lead_id.runtime,
            partition_count=8,
            poll_interval=0.02,
        )
    )


def test_send_task_result_copy_before_primary_and_gateway_roundtrip(tmp_path: Path) -> None:
    """Agent task.result publishes work.team copy before work.edge.<edge> and round-trips into GatewayProtocol1WorkBridge."""

    clock = _FakeClock()
    env = _setup_gateway_stack(tmp_path, clock, edge_ids=("web",))
    state_repo = env["state_repo"]
    delivery_refs: DeliveryRefs = env["delivery_refs"]
    gw_js: _BindOnlyFakeJetStream = env["js"]

    state_repo.upsert_session(
        session_key="web:alice:rt",
        channel_name="web",
        user_id="alice",
        chat_id="web-rt",
        conversation_id="conv_rt",
        last_task_id=None,
        manager_agent_id="lead",
        owner_canonical_user_id="alice",
    )
    env["request_service"].record(
        correlation_id="corr_rt_1",
        session_key="web:alice:rt",
        request_kind="interactive",
        request_text="Run report",
        conversation_id="conv_rt",
        followup_to_task_id=None,
        active_task_id="task_rt_1",
        run_state="running",
        original_message_id="orig_rt_1",
    )
    dref = delivery_refs.ref("web:alice:rt")

    agent_db = str(tmp_path / "agent_rt.db")
    agent_settings = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=agent_db))
    agent_outbox_repo = Protocol1DurableOutboxRepository(agent_settings)
    agent_replay = Protocol1ReplayLedger(agent_settings, receiver_scope=f"agent:{TEAM}:lead")
    agent_js = _BindOnlyFakeJetStream()
    agent_outbox = Protocol1DurableOutbox(
        agent_outbox_repo,
        agent_js,
        owner_scope=f"agent:{TEAM}:lead",
        identity_provider=lambda: env["lead_id"],
        clock=clock,
        partitions=8,
    )

    async def noop(decoded: DecodedProtocol1TaskRequest, admission: ReplayAdmission) -> ReplayStatus:
        _ = (decoded, admission)
        return ReplayStatus.NEW

    agent_bridge = AgentProtocol1WorkBridge(
        team_id=TEAM,
        agent_id="lead",
        agent_role="lead",
        outbox=agent_outbox,
        replay_ledger=agent_replay,
        identity_provider=lambda: env["lead_id"],
        on_task_request=noop,
        clock=clock,
    )

    completed_task = Task(
        task_id="task_rt_1",
        task_type=MessageMetaType.RESPONSE,
        problem_statement="",
        task_state=[(ProgressState.COMPLETED, "2026-10-22T04:30:00+00:00")],
        answer=TaskAnswer(answer="Report complete."),
    )
    res = asyncio.run(
        agent_bridge.send_task_result(
            task=completed_task,
            reply_edge="web",
            delivery_ref=dref,
            conversation_id="conv_rt",
            custody_version=3,
            summary="Done",
        )
    )
    assert res.published is True
    # Copy-first invariant: work.team copy published BEFORE work.edge.web primary!
    assert len(agent_js.published) == 2
    assert agent_js.published[0][0].endswith(".work.team")
    assert agent_js.published[1][0].endswith(".work.edge.web")
    primary_subject, primary_bytes, primary_headers = agent_js.published[1]
    primary_doc = json.loads(primary_bytes.decode())
    assert primary_doc["body"]["outcome"]["custody_token"] == 3
    assert primary_doc["body"]["delivery_ref"] == dref

    # Feed the exact published protocol 1 task.result frame into GatewayProtocol1WorkBridge!
    edge_receiver = env["bridge"].build_edge_receivers(
        js=gw_js,
        live=env["gw_live"],
        dead_letter_setter=DeadLetterSetter(env["gw_live"]),
        installation=INSTALLATION,
        runtime_id="gateway-1",
    )[0]
    edge_msg = _FakeJetStreamMsg(
        subject=primary_subject,
        data=primary_bytes,
        headers=primary_headers,
        stream=edge_receiver.spec.stream,
        seq=1,
        timestamp=clock.now,
    )
    asyncio.run(edge_receiver._handle_message(edge_msg))
    assert edge_msg.is_acked
    assert len(env["unsolicited"]) == 1
    delivered = env["unsolicited"][0]
    assert delivered.msg_meta.gateway_context.delivery_ref == dref
    assert delivered.msg_meta.gateway_context.original_message_id == "orig_rt_1"
    assert delivered.msg_meta.requester_type == RequesterType.USER_REQUESTER
    projected = env["projection"].project(
        envelope=delivered,
        rendered_text="Result body",
        request_record=env["bridge"]._requests.get(delivered.msg_meta.msg_correlation_id),
    )
    assert projected.session_key == "web:alice:rt"

    # Also verify all other terminal states produce contract-valid bodies.
    for state, extra in (
        (ProgressState.PARTIAL, {"missing": "Step 2 timed out"}),
        (ProgressState.FAILED, {"failure_category": "budget_exhausted"}),
        (ProgressState.CANCELLED, {"cancel_reason": "stopped"}),
        (ProgressState.PAUSED, {"pause_trigger": "provider_overloaded", "pause_detail": "Rate limited"}),
    ):
        t = Task(
            task_id=f"task_{state.value}",
            task_type=MessageMetaType.RESPONSE,
            problem_statement="",
            task_state=[(state, "2026-10-22T04:30:00+00:00")],
            answer=TaskAnswer(answer="Some text"),
            errors=["Something failed"] if state is ProgressState.FAILED else None,
        )
        body = build_task_result_body(task=t, delivery_ref=dref, custody_version=2, **extra)
        signed = sign_durable_frame(
            identity=env["lead_id"],
            kind="task.result",
            team=TEAM,
            body=body,
            audience={"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "web"},
            agent="lead",
            issued_at=clock.now,
        )
        assert signed.kind == "task.result"

    # Missing delivery_ref to a gateway edge is refused at build time.
    with pytest.raises(ValueError, match="delivery_ref"):
        build_task_result_body(task=completed_task, delivery_ref=None, require_delivery_ref=True)


def test_agent_process_host_starts_and_stops_work_bridge_with_session(tmp_path: Path) -> None:
    """AgentProcessHost starts an attached agent's protocol 1 work_bridge on session open and stops it on close."""

    started = asyncio.Event()
    stopped = asyncio.Event()

    class _StubBridge:
        async def run(
            self,
            host: Any,
            stop: asyncio.Event,
            *,
            run_on_agent_loop: Any = None,
            host_accepting_work: Any = None,
            partition_tracker_provider: Any = None,
        ) -> None:
            _ = (host, run_on_agent_loop, host_accepting_work, partition_tracker_provider)
            started.set()
            await stop.wait()
            stopped.set()

    async def scenario() -> None:
        host = AgentProcessHost(
            layout=InstanceLayout(tmp_path),
            profile=HostProfile("lead", (TEAM,), ("lead_host",)),
            team=TEAM,
        )
        host.loop = asyncio.get_running_loop()
        host._stop = asyncio.Event()
        host.host = SimpleNamespace(live=SimpleNamespace())
        agent = SimpleNamespace(id="lead_1", name="TeamLead")
        hosted = _HostedAgent(agent=agent, agent_type="TeamLead", definition="d" * 64)
        hosted.session = "sess-1"
        hosted.left = asyncio.Event()
        host.agents["lead_1"] = hosted

        host._bind_work_bridge("lead_1", _StubBridge())
        await asyncio.wait_for(started.wait(), timeout=2.0)
        assert hosted.work_task is not None and not hosted.work_task.done()

        hosted.left.set()
        await host._finish_session(hosted, None, "exited")
        assert stopped.is_set()
        assert hosted.work_task is None

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("delivery_mode", "explicit_origin", "expected_origin", "expected_requester"),
    [
        ("interactive", None, "person_request", RequesterType.USER_REQUESTER),
        ("cron", None, "schedule_run", RequesterType.TIMER_REQUESTER),
        ("deferred", None, "system_work", RequesterType.TIMER_REQUESTER),
        ("heartbeat", None, "system_work", RequesterType.TIMER_REQUESTER),
        ("memory_review", None, "system_work", RequesterType.TIMER_REQUESTER),
        ("internal_improvement", None, "system_work", RequesterType.TIMER_REQUESTER),
        ("knowledge_curation", None, "system_work", RequesterType.TIMER_REQUESTER),
        # Explicit system_work with interactive delivery_mode (deliver_quiet_hours=False) stays TIMER_REQUESTER.
        ("interactive", "system_work", "system_work", RequesterType.TIMER_REQUESTER),
        # Even if person_request carries a non-interactive delivery_mode, agent decodes TIMER_REQUESTER.
        ("heartbeat", "person_request", "person_request", RequesterType.TIMER_REQUESTER),
    ],
)
def test_c29_requester_type_per_delivery_mode_and_origin(
    tmp_path: Path,
    delivery_mode: str,
    explicit_origin: Optional[str],
    expected_origin: str,
    expected_requester: RequesterType,
) -> None:
    """C29: every contract delivery_mode and origin decodes to the right RequesterType."""

    clock = _FakeClock()
    trust, gw_id, _lead_id, _nc, _gw_live, _lead_live = _build_trust_and_hosts(tmp_path, clock, partition_count=8)
    delivery_refs = DeliveryRefs(TEAM, b"test-delivery-ref-key-0123456789")
    dref = delivery_refs.ref("web:alice:c29")

    signed = _sign_gateway_task_request(
        gw_id=gw_id,
        target_agent_id="lead",
        clock=clock,
        task_id=f"task_c29_{delivery_mode}_{explicit_origin or 'auto'}",
        delivery_ref=dref,
        delivery_mode=delivery_mode,
        origin=explicit_origin,
    )
    verified = verify_frame(
        signed.frame_bytes,
        trust=trust,
        receiver=Receiver(INSTALLATION, TEAM, "agent", "lead", "lead-host-1"),
        arrived_on=signed.subject,
        now=clock.now,
        replay=lambda _key: None,
    )
    assert verified.raw["body"]["work"]["origin"] == expected_origin
    assert verified.raw["body"]["work"]["delivery_mode"] == delivery_mode

    decoded = decode_task_request_envelope(
        verified,
        receiver_agent_id="lead",
        person_resolver={PERSON_REF_ALICE: "alice"}.get,
    )
    assert decoded.origin == expected_origin
    assert decoded.delivery_mode == delivery_mode
    assert decoded.envelope.msg_meta is not None
    assert decoded.envelope.msg_meta.requester_type == expected_requester
    assert PROTOCOL1_DELIVERY_MODES >= {delivery_mode}


def test_c29_decoded_heartbeat_request_uses_timer_suppression_paths(tmp_path: Path) -> None:
    """C29: a decoded protocol 1 heartbeat task.request keeps timer suppression on turn_action_outbox_runtime."""

    clock = _FakeClock()
    trust, gw_id, _lead_id, _nc, _gw_live, _lead_live = _build_trust_and_hosts(tmp_path, clock, partition_count=8)
    delivery_refs = DeliveryRefs(TEAM, b"test-delivery-ref-key-0123456789")
    dref = delivery_refs.ref("web:alice:hb")

    signed = _sign_gateway_task_request(
        gw_id=gw_id,
        target_agent_id="lead",
        clock=clock,
        task_id="task_hb_suppress_1",
        delivery_ref=dref,
        delivery_mode="heartbeat",
        instructions="Run morning heartbeat check.",
    )
    verified = verify_frame(
        signed.frame_bytes,
        trust=trust,
        receiver=Receiver(INSTALLATION, TEAM, "agent", "lead", "lead-host-1"),
        arrived_on=signed.subject,
        now=clock.now,
        replay=lambda _key: None,
    )
    decoded = decode_task_request_envelope(
        verified,
        receiver_agent_id="lead",
        person_resolver={PERSON_REF_ALICE: "alice"}.get,
    )
    incoming_task = decoded.envelope.msg_content
    incoming_meta = decoded.envelope.msg_meta
    assert isinstance(incoming_task, Task)
    assert incoming_meta is not None
    assert incoming_meta.requester_type == RequesterType.TIMER_REQUESTER

    outgoing_response = Task(
        task_id=incoming_task.task_id,
        task_type=MessageMetaType.RESPONSE,
        problem_statement="",
        answer=TaskAnswer(answer="Nothing urgent."),
    )
    invalid_reason, _details = _explicit_suppressed_task_response_invalid_reason(
        incoming_content=incoming_task,
        incoming_meta=incoming_meta,
        outgoing_content=outgoing_response,
    )
    assert invalid_reason is None

    # Also prove duplicate-after-notify_user suppression triggers for the decoded heartbeat request.
    fake_agent = SimpleNamespace(
        task_manager=SimpleNamespace(
            operations_runtime=SimpleNamespace(run=lambda fn, *a, **kw: asyncio.sleep(0, result=fn(*a, **kw))),
            get_task_info=lambda _tid: SimpleNamespace(
                task=SimpleNamespace(
                    execution_history=[SimpleNamespace(details={"event": "notify_user_sent"})]
                )
            ),
        )
    )
    suppressed = asyncio.run(
        _should_suppress_timer_response_after_notify_user(
            fake_agent,
            incoming_content=incoming_task,
            incoming_meta=incoming_meta,
            outgoing_content=outgoing_response,
        )
    )
    assert suppressed is True


def test_c30_gone_lead_drain_retries_failed_message_gates_inbox_and_admits_late_arrival(
    tmp_path: Path,
) -> None:
    """C30: own control starts first; gone-lead inbox respects inbox_ready, retries failed deliveries,
    and admits messages published after drain started before stopping once consumer_info is empty."""

    clock = _FakeClock()
    _trust, gw_id, lead_id, _nc, _gw_live, lead_live = _build_trust_and_hosts(tmp_path, clock, partition_count=8)
    delivery_refs = DeliveryRefs(TEAM, b"test-delivery-ref-key-0123456789")
    dref = delivery_refs.ref("web:alice:c30")
    old_lead_id = "lead_old_c30"

    msg_1_frame = _sign_gateway_task_request(
        gw_id=gw_id,
        target_agent_id=old_lead_id,
        clock=clock,
        task_id="task_retry_1",
        delivery_ref=dref,
    )
    msg_late_frame = _sign_gateway_task_request(
        gw_id=gw_id,
        target_agent_id=old_lead_id,
        clock=clock,
        task_id="task_late_2",
        delivery_ref=dref,
    )
    msg_1 = _FakeJetStreamMsg(
        subject=arrival_subject(msg_1_frame.subject, 8),
        data=msg_1_frame.frame_bytes,
        headers=msg_1_frame.headers,
        stream=f"UA1_PART_{TEAM}~0",
        seq=1,
        timestamp=clock.now,
    )
    msg_late = _FakeJetStreamMsg(
        subject=arrival_subject(msg_late_frame.subject, 8),
        data=msg_late_frame.frame_bytes,
        headers=msg_late_frame.headers,
        stream=f"UA1_PART_{TEAM}~0",
        seq=2,
        timestamp=clock.now,
    )

    js = _OrderedBindJetStream(
        batches_by_consumer={
            f"control~{old_lead_id}": [],
            f"agent~{old_lead_id}": [[msg_1]],
        },
        nak_redeliver_delay=0.04,
    )
    settings = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "c30.db")))
    outbox_repo = Protocol1DurableOutboxRepository(settings)
    replay_ledger = Protocol1ReplayLedger(settings, receiver_scope=f"agent:{TEAM}:lead")
    outbox = Protocol1DurableOutbox(
        outbox_repo,
        js,
        owner_scope=f"agent:{TEAM}:lead",
        identity_provider=lambda: lead_id,
        clock=clock,
        partitions=8,
    )

    inbox_gate = {"ready": False}
    attempts: dict[str, int] = {}
    admitted_ids: list[str] = []
    late_published = {"done": False}

    async def on_task(decoded: DecodedProtocol1TaskRequest, admission: ReplayAdmission) -> ReplayStatus:
        attempts[decoded.task_id] = attempts.get(decoded.task_id, 0) + 1
        if decoded.task_id == "task_retry_1" and attempts[decoded.task_id] == 1:
            # Publish a late message while message 1 is about to be returned for retry!
            if not late_published["done"]:
                late_published["done"] = True
                js.enqueue(f"agent~{old_lead_id}", msg_late)
            raise RuntimeError("transient database busy")
        admitted_ids.append(decoded.task_id)
        return replay_ledger.record_standalone(admission)

    bridge = AgentProtocol1WorkBridge(
        team_id=TEAM,
        agent_id="lead",
        outbox=outbox,
        replay_ledger=replay_ledger,
        identity_provider=lambda: lead_id,
        on_task_request=on_task,
        inbox_ready=lambda: inbox_gate["ready"],
        person_resolver={PERSON_REF_ALICE: "alice"}.get,
        gone_agent_ids=(old_lead_id,),
        partition_count_provider=lambda: 8,
        drain_poll_interval=0.02,
        drain_quiescence_seconds=0.0,
        clock=clock,
    )
    fake_host = SimpleNamespace(
        live=lead_live,
        identity=lead_id,
        nc=SimpleNamespace(jetstream=lambda: js),
    )

    async def scenario() -> None:
        stop = asyncio.Event()
        run_task = asyncio.create_task(bridge.run(fake_host, stop))
        # Wait for own control + own inbox + gone-lead consumers to bind.
        for _ in range(100):
            if len(js.bind_order) >= 4:
                break
            await asyncio.sleep(0.01)
        # Own control~lead MUST start first (Decision 54 + C30).
        assert js.bind_order[0] == "control~lead"
        assert js.bind_order[1] == "agent~lead"
        # While inbox_ready is False, taken-over inbox admits NOTHING and stays open (not unsubscribed).
        await asyncio.sleep(0.08)
        assert admitted_ids == []
        assert f"agent~{old_lead_id}" not in js.unsubscribed_consumers

        # Open the capacity gate: message 1 fails once -> nak -> late message 2 arrives -> both admitted!
        inbox_gate["ready"] = True
        for _ in range(200):
            if f"agent~{old_lead_id}" in js.unsubscribed_consumers:
                break
            await asyncio.sleep(0.02)

        assert f"agent~{old_lead_id}" in js.unsubscribed_consumers
        assert attempts["task_retry_1"] == 2
        assert set(admitted_ids) == {"task_retry_1", "task_late_2"}
        assert msg_1.is_acked and msg_late.is_acked

        stop.set()
        await run_task

    asyncio.run(scenario())


def test_c31_work_bridge_runs_handlers_and_ready_on_agent_loop_and_stops_on_drain(
    tmp_path: Path,
) -> None:
    """C31: AgentProcessHost executes bridge handlers and inbox_ready on the agent's own event loop thread
    and forces the inbox gate False once the agent is draining or not accepting work."""

    clock = _FakeClock()
    _trust, gw_id, lead_id, _nc, _gw_live, lead_live = _build_trust_and_hosts(tmp_path, clock, partition_count=8)
    delivery_refs = DeliveryRefs(TEAM, b"test-delivery-ref-key-0123456789")
    dref = delivery_refs.ref("web:alice:c31")

    # Start a dedicated event loop on a separate OS thread to simulate UniversalAgent._runtime_loop.
    agent_loop = asyncio.new_event_loop()
    agent_loop_ready = threading.Event()
    agent_thread_id: dict[str, int] = {}

    def _run_agent_loop() -> None:
        asyncio.set_event_loop(agent_loop)
        agent_thread_id["tid"] = threading.get_ident()
        agent_loop_ready.set()
        agent_loop.run_forever()

    agent_thread = threading.Thread(target=_run_agent_loop, daemon=True)
    agent_thread.start()
    assert agent_loop_ready.wait(timeout=2.0)

    req_frame = _sign_gateway_task_request(
        gw_id=gw_id,
        target_agent_id="lead",
        clock=clock,
        task_id="task_c31_loop",
        delivery_ref=dref,
    )
    req_msg = _FakeJetStreamMsg(
        subject=arrival_subject(req_frame.subject, 8),
        data=req_frame.frame_bytes,
        headers=req_frame.headers,
        stream=f"UA1_PART_{TEAM}~0",
        seq=1,
        timestamp=clock.now,
    )
    ctrl_frame = sign_durable_frame(
        identity=gw_id,
        kind="delivery.refused",
        team=TEAM,
        body={
            "refused_message_id": "019a0000-0000-7000-8000-000000000031",
            "refused_kind": "task.result",
            "reason": "task_unknown",
            "task_id": "task_c31_loop",
        },
        audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "lead"},
        issued_at=clock.now,
    )
    ctrl_msg = _FakeJetStreamMsg(
        subject=arrival_subject(ctrl_frame.subject, 8),
        data=ctrl_frame.frame_bytes,
        headers=ctrl_frame.headers,
        stream=f"UA1_PART_{TEAM}~0",
        seq=2,
        timestamp=clock.now,
    )

    js = _OrderedBindJetStream(
        batches_by_consumer={
            "control~lead": [[ctrl_msg]],
            "agent~lead": [[req_msg]],
        }
    )
    settings = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "c31.db")))
    outbox_repo = Protocol1DurableOutboxRepository(settings)
    replay_ledger = Protocol1ReplayLedger(settings, receiver_scope=f"agent:{TEAM}:lead")
    outbox = Protocol1DurableOutbox(
        outbox_repo,
        js,
        owner_scope=f"agent:{TEAM}:lead",
        identity_provider=lambda: lead_id,
        clock=clock,
        partitions=8,
    )

    observed: dict[str, Any] = {
        "ready_loops": [],
        "request_loop": None,
        "request_tid": None,
        "control_loop": None,
        "control_tid": None,
        "admitted": asyncio.Event(),
        "control_done": asyncio.Event(),
    }

    async def scenario() -> None:
        host_loop = asyncio.get_running_loop()
        host_tid = threading.get_ident()
        assert host_tid != agent_thread_id["tid"]

        def inbox_ready() -> bool:
            observed["ready_loops"].append((asyncio.get_running_loop(), threading.get_ident()))
            return True

        async def on_task_request(decoded: DecodedProtocol1TaskRequest, admission: ReplayAdmission) -> ReplayStatus:
            _ = decoded
            observed["request_loop"] = asyncio.get_running_loop()
            observed["request_tid"] = threading.get_ident()
            status = replay_ledger.record_standalone(admission)
            host_loop.call_soon_threadsafe(observed["admitted"].set)
            return status

        async def on_control(delivery: Any) -> ReplayStatus:
            observed["control_loop"] = asyncio.get_running_loop()
            observed["control_tid"] = threading.get_ident()
            status = replay_ledger.record_standalone(delivery.admission)
            host_loop.call_soon_threadsafe(observed["control_done"].set)
            return status

        bridge = AgentProtocol1WorkBridge(
            team_id=TEAM,
            agent_id="lead",
            outbox=outbox,
            replay_ledger=replay_ledger,
            identity_provider=lambda: lead_id,
            on_task_request=on_task_request,
            on_control_delivery=on_control,
            inbox_ready=inbox_ready,
            person_resolver={PERSON_REF_ALICE: "alice"}.get,
            partition_count_provider=lambda: 8,
            clock=clock,
        )

        drain_calls: list[tuple[str, int]] = []

        async def drain_agent(_agent: Any, reason: str, *, cause: str = "other_message_contract") -> None:
            drain_calls.append((reason, threading.get_ident()))

        host = AgentProcessHost(
            layout=InstanceLayout(tmp_path),
            profile=HostProfile("lead-host-1", (TEAM,), ("lead_host",)),
            team=TEAM,
            drain_agent=drain_agent,
        )
        host.loop = host_loop
        host._stop = asyncio.Event()
        host.host = SimpleNamespace(
            live=lead_live,
            identity=lead_id,
            nc=SimpleNamespace(jetstream=lambda: js),
            contract_sha256="a" * 64,
            installation_contract="b" * 64,
        )
        agent = SimpleNamespace(id="lead", name="TeamLead", _runtime_loop=agent_loop)
        hosted = _HostedAgent(agent=agent, agent_type="TeamLead", definition="d" * 64, state="idle")
        hosted.session = "s-lead-1"
        hosted.left = asyncio.Event()
        host.agents["lead"] = hosted

        host._bind_work_bridge("lead", bridge)
        await asyncio.wait_for(observed["admitted"].wait(), timeout=3.0)
        await asyncio.wait_for(observed["control_done"].wait(), timeout=3.0)

        # Every handler AND inbox_ready executed strictly on the agent's own loop & thread!
        assert observed["request_loop"] is agent_loop
        assert observed["request_tid"] == agent_thread_id["tid"]
        assert observed["control_loop"] is agent_loop
        assert observed["control_tid"] == agent_thread_id["tid"]
        assert observed["ready_loops"]
        assert all(lp is agent_loop and tid == agent_thread_id["tid"] for lp, tid in observed["ready_loops"])

        # Once accepting_work is False or _drain_one marks draining, the inbox gate immediately returns False.
        assert await bridge._check_inbox_ready() is True
        hosted.accepting_work = False
        assert await bridge._check_inbox_ready() is False
        hosted.accepting_work = True
        assert await bridge._check_inbox_ready() is True

        await host._drain_one(hosted, "contract_upgrade")
        assert hosted.draining is True
        assert await bridge._check_inbox_ready() is False
        assert drain_calls == [("contract_upgrade", agent_thread_id["tid"])]

        # A message arriving while draining is NOT pulled from agent~lead.
        req_frame_2 = _sign_gateway_task_request(
            gw_id=gw_id,
            target_agent_id="lead",
            clock=clock,
            task_id="task_c31_while_draining",
            delivery_ref=dref,
        )
        req_msg_2 = _FakeJetStreamMsg(
            subject=arrival_subject(req_frame_2.subject, 8),
            data=req_frame_2.frame_bytes,
            headers=req_frame_2.headers,
            stream=f"UA1_PART_{TEAM}~0",
            seq=3,
            timestamp=clock.now,
        )
        js.enqueue("agent~lead", req_msg_2)
        await asyncio.sleep(0.08)
        assert not req_msg_2.is_acked
        info_after_drain = js.queues["agent~lead"].info()
        assert info_after_drain.num_pending + info_after_drain.num_ack_pending == 1

        hosted.left.set()
        await host._finish_session(hosted, None, "exited")

    try:
        asyncio.run(scenario())
    finally:
        agent_loop.call_soon_threadsafe(agent_loop.stop)
        agent_thread.join(timeout=2.0)
        agent_loop.close()


def test_task_question_and_task_answer_roundtrip_and_ended_worker_refusal(tmp_path: Path) -> None:
    """Protocol 1 task.question (free-text, choices, runtime_pause) and task.answer round-trip cleanly;
    answering an ended non-lead worker raises TargetWorkerEndedError instead of redirecting to the lead (C06)."""

    clock = _FakeClock()
    env = _setup_gateway_stack(tmp_path, clock, edge_ids=("web",))
    state_repo = env["state_repo"]
    delivery_refs: DeliveryRefs = env["delivery_refs"]
    gw_js: _BindOnlyFakeJetStream = env["js"]

    state_repo.upsert_session(
        session_key="web:alice:q1",
        channel_name="web",
        user_id="alice",
        chat_id="web-q1",
        conversation_id="conv_q1",
        last_task_id=None,
        manager_agent_id="lead",
        owner_canonical_user_id="alice",
    )
    env["request_service"].record(
        correlation_id="corr_q1",
        session_key="web:alice:q1",
        request_kind="interactive",
        request_text="Prepare draft",
        conversation_id="conv_q1",
        followup_to_task_id=None,
        active_task_id="task_q1",
        run_state="running",
    )
    dref = delivery_refs.ref("web:alice:q1")

    agent_settings = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "agent_q.db")))
    agent_outbox_repo = Protocol1DurableOutboxRepository(agent_settings)
    agent_replay = Protocol1ReplayLedger(agent_settings, receiver_scope=f"agent:{TEAM}:lead")
    agent_js = _BindOnlyFakeJetStream()
    agent_outbox = Protocol1DurableOutbox(
        agent_outbox_repo,
        agent_js,
        owner_scope=f"agent:{TEAM}:lead",
        identity_provider=lambda: env["lead_id"],
        clock=clock,
        partitions=8,
    )
    received_answers: list[DecodedProtocol1TaskAnswer] = []

    async def noop_req(_decoded: DecodedProtocol1TaskRequest, admission: ReplayAdmission) -> ReplayStatus:
        return agent_replay.record_standalone(admission)

    async def on_answer(decoded: DecodedProtocol1TaskAnswer, admission: ReplayAdmission) -> ReplayStatus:
        received_answers.append(decoded)
        return agent_replay.record_standalone(admission)

    agent_bridge = AgentProtocol1WorkBridge(
        team_id=TEAM,
        agent_id="lead",
        agent_role="lead",
        outbox=agent_outbox,
        replay_ledger=agent_replay,
        identity_provider=lambda: env["lead_id"],
        on_task_request=noop_req,
        on_task_answer=on_answer,
        person_resolver={PERSON_REF_ALICE: "alice"}.get,
        clock=clock,
    )
    edge_receiver = env["bridge"].build_edge_receivers(
        js=gw_js,
        live=env["gw_live"],
        dead_letter_setter=DeadLetterSetter(env["gw_live"]),
        installation=INSTALLATION,
        runtime_id="gateway-1",
    )[0]

    # 1. Free-text clarification question (no choices, allow_free_text=True).
    free_q = TaskQuery(
        task_query_id="q_free_1",
        query_type=MessageMetaType.REQUEST,
        message="What title should I put on the draft?",
        parent_task_id="task_q1",
        allow_free_text=True,
    )
    res_free = asyncio.run(
        agent_bridge.send_task_question(
            query=free_q,
            reply_edge="web",
            delivery_ref=dref,
            conversation_id="conv_q1",
            sequence=1,
        )
    )
    assert res_free.published is True
    q_subj, q_bytes, q_hdrs = agent_js.published[-1]
    q_msg = _FakeJetStreamMsg(
        subject=q_subj,
        data=q_bytes,
        headers=q_hdrs,
        stream=edge_receiver.spec.stream,
        seq=1,
        timestamp=clock.now,
    )
    asyncio.run(edge_receiver._handle_message(q_msg))
    assert q_msg.is_acked
    assert len(env["unsolicited"]) == 1
    delivered_q = env["unsolicited"][-1]
    assert isinstance(delivered_q.msg_content, TaskQuery)
    assert delivered_q.msg_content.task_query_id == "q_free_1"
    assert delivered_q.msg_content.allow_free_text is True
    assert delivered_q.msg_content.choices == []
    assert delivered_q.msg_meta.gateway_context.delivery_ref == dref
    projected_q = env["projection"].project(
        envelope=delivered_q,
        rendered_text=delivered_q.msg_content.message,
        request_record=env["bridge"]._requests.get(delivered_q.msg_meta.msg_correlation_id),
    )
    assert projected_q.session_key == "web:alice:q1"

    # 2. Structured choices + runtime_pause questions also validate and decode cleanly.
    choice_q = TaskQuery(
        task_query_id="q_choice_1",
        query_type=MessageMetaType.REQUEST,
        message="Pick a format:",
        parent_task_id="task_q1",
        choice_mode="single",
        choices=[TaskQueryChoiceOption(option_id="pdf", label="PDF", recommended=True)],
        allow_free_text=False,
    )
    assert asyncio.run(
        agent_bridge.send_task_question(query=choice_q, reply_edge="web", delivery_ref=dref, sequence=2)
    ).published
    c_subj, c_bytes, c_hdrs = agent_js.published[-1]
    asyncio.run(
        edge_receiver._handle_message(
            _FakeJetStreamMsg(subject=c_subj, data=c_bytes, headers=c_hdrs, stream=edge_receiver.spec.stream, seq=2, timestamp=clock.now)
        )
    )
    assert env["unsolicited"][-1].msg_content.choices[0].option_id == "pdf"
    assert env["unsolicited"][-1].msg_content.allow_free_text is False

    pause_q = TaskQuery(
        task_query_id="q_pause_1",
        query_type=MessageMetaType.REQUEST,
        message="Tool budget reached; continue?",
        parent_task_id="task_q1",
        query_reason=TaskQueryReason.RECOVERABLE_RUNTIME_PAUSE,
        recoverable_pause_trigger=RecoverablePauseTrigger.TOOL_CALL_BUDGET_EXCEEDED,
        allowed_decisions=[TaskQueryDecision.RESUME, TaskQueryDecision.CANCEL],
    )
    assert asyncio.run(
        agent_bridge.send_task_question(query=pause_q, reply_edge="web", delivery_ref=dref, sequence=3)
    ).published
    p_subj, p_bytes, p_hdrs = agent_js.published[-1]
    asyncio.run(
        edge_receiver._handle_message(
            _FakeJetStreamMsg(subject=p_subj, data=p_bytes, headers=p_hdrs, stream=edge_receiver.spec.stream, seq=3, timestamp=clock.now)
        )
    )
    assert env["unsolicited"][-1].msg_content.query_reason == TaskQueryReason.RECOVERABLE_RUNTIME_PAUSE
    assert env["unsolicited"][-1].msg_content.allowed_decisions == [
        TaskQueryDecision.RESUME,
        TaskQueryDecision.CANCEL,
    ]

    # 3. Gateway sends task.answer back to the current lead; agent receives it with zero chat fields!
    ans_res = asyncio.run(
        env["bridge"].send_task_answer(
            GatewayTaskAnswerDispatch(
                question_id="q_choice_1",
                task_id="task_q1",
                root_task_id="task_q1",
                person_ref=PERSON_REF_ALICE,
                request_id="answer_ctx_1",
                correlation_id="corr_ans_1",
                asking_agent_id="lead_old_before_restart",
                asking_agent_role="lead",
                text="Use PDF please",
                selected_choice_ids=("pdf",),
            ),
            current_lead_id="lead",
            is_agent_live=lambda _aid: True,
        )
    )
    assert ans_res.published is True
    a_subj, a_bytes, a_hdrs = gw_js.published[-1]
    assert ".work.agent.lead" in a_subj
    _control_rx, agent_inbox_rx = agent_bridge.build_receivers(
        js=agent_js,
        live=env["lead_live"],
        dead_letter_setter=DeadLetterSetter(env["lead_live"]),
        installation=INSTALLATION,
        runtime_id=env["lead_id"].runtime,
        partition_count=8,
    )
    ans_msg = _FakeJetStreamMsg(
        subject=arrival_subject(a_subj, 8),
        data=a_bytes,
        headers=a_hdrs,
        stream=agent_inbox_rx.spec.stream,
        seq=1,
        timestamp=clock.now,
    )
    asyncio.run(agent_inbox_rx._handle_message(ans_msg))
    assert ans_msg.is_acked
    assert len(received_answers) == 1
    ans = received_answers[0]
    assert ans.question_id == "q_choice_1"
    assert ans.task_id == "task_q1"
    assert ans.text == "Use PDF please"
    assert ans.selected_choice_ids == ("pdf",)
    assert ans.canonical_user_id == "alice"
    gw_ctx = ans.envelope.msg_meta.gateway_context
    for forbidden_field in ("session_key", "chat_id", "channel_name", "user_id", "thread_id"):
        assert not hasattr(gw_ctx, forbidden_field)

    # 4. C06: answering an ended non-lead worker raises TargetWorkerEndedError instead of redirecting to lead.
    with pytest.raises(TargetWorkerEndedError, match="worker_gone_9"):
        asyncio.run(
            env["bridge"].send_task_answer(
                GatewayTaskAnswerDispatch(
                    question_id="q_worker_1",
                    task_id="task_sched_9",
                    root_task_id="task_sched_9",
                    person_ref=PERSON_REF_ALICE,
                    request_id="answer_ctx_w9",
                    correlation_id="corr_w9",
                    asking_agent_id="worker_gone_9",
                    asking_agent_role="worker",
                    text="Go ahead",
                ),
                current_lead_id="lead",
                is_agent_live=lambda aid: aid == "lead",
            )
        )


def test_person_notify_roundtrip_person_and_administrators(tmp_path: Path) -> None:
    """Protocol 1 person.notify delivers person and administrator notices through the gateway edge queue
    and refuses unknown delivery_ref."""

    clock = _FakeClock()
    env = _setup_gateway_stack(tmp_path, clock, edge_ids=("web",))
    state_repo = env["state_repo"]
    delivery_refs: DeliveryRefs = env["delivery_refs"]
    gw_js: _BindOnlyFakeJetStream = env["js"]

    state_repo.upsert_session(
        session_key="web:admin:main",
        channel_name="web",
        user_id="admin",
        chat_id="web-admin",
        conversation_id="conv_admin",
        last_task_id=None,
        manager_agent_id="lead",
        owner_canonical_user_id="admin",
    )
    state_repo.upsert_session(
        session_key="web:alice:notify",
        channel_name="web",
        user_id="alice",
        chat_id="web-alice-notify",
        conversation_id="conv_alice_notify",
        last_task_id=None,
        manager_agent_id="lead",
        owner_canonical_user_id="alice",
    )
    dref_alice = delivery_refs.ref("web:alice:notify")
    dref_admin = delivery_refs.ref("web:admin:main")
    env["bridge"]._admin_targets_resolver = lambda: (
        env["projection"].resolve_protocol1_delivery(
            delivery_ref=dref_admin,
            task_id=None,
            conversation_id=None,
            message_id="admin-seed",
        ),
    )

    agent_settings = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "agent_n.db")))
    agent_outbox_repo = Protocol1DurableOutboxRepository(agent_settings)
    agent_replay = Protocol1ReplayLedger(agent_settings, receiver_scope=f"agent:{TEAM}:lead")
    agent_js = _BindOnlyFakeJetStream()
    agent_outbox = Protocol1DurableOutbox(
        agent_outbox_repo,
        agent_js,
        owner_scope=f"agent:{TEAM}:lead",
        identity_provider=lambda: env["lead_id"],
        clock=clock,
        partitions=8,
    )

    async def noop_req(_decoded: DecodedProtocol1TaskRequest, admission: ReplayAdmission) -> ReplayStatus:
        return agent_replay.record_standalone(admission)

    agent_bridge = AgentProtocol1WorkBridge(
        team_id=TEAM,
        agent_id="lead",
        agent_role="lead",
        outbox=agent_outbox,
        replay_ledger=agent_replay,
        identity_provider=lambda: env["lead_id"],
        on_task_request=noop_req,
        clock=clock,
    )
    edge_receiver = env["bridge"].build_edge_receivers(
        js=gw_js,
        live=env["gw_live"],
        dead_letter_setter=DeadLetterSetter(env["gw_live"]),
        installation=INSTALLATION,
        runtime_id="gateway-1",
    )[0]

    # 1. Person notice with agent note reason.
    n1 = UserNotification(
        notification_id="notice_alice_1",
        text="Your build finished.",
        urgency="urgent",
        reason="Build completion update",
        source_task_id="task_build_1",
    )
    assert asyncio.run(
        agent_bridge.send_person_notify(notification=n1, reply_edge="web", delivery_ref=dref_alice)
    ).published
    s1, b1, h1 = agent_js.published[-1]
    asyncio.run(
        edge_receiver._handle_message(
            _FakeJetStreamMsg(subject=s1, data=b1, headers=h1, stream=edge_receiver.spec.stream, seq=1, timestamp=clock.now)
        )
    )
    assert len(env["unsolicited"]) == 1
    env1 = env["unsolicited"][-1]
    assert isinstance(env1.msg_content, UserNotification)
    assert env1.msg_content.text == "Your build finished."
    assert env1.msg_content.urgency == "urgent"
    assert env1.msg_meta.gateway_context.delivery_ref == dref_alice
    assert env["projection"].project(envelope=env1, rendered_text=env1.msg_content.text, request_record=None).session_key == "web:alice:notify"

    # 2. Administrator notice with contract code reason.
    n2 = UserNotification(
        notification_id="notice_admin_1",
        text="3 messages were set aside in the dead-letter stream.",
        urgency="normal",
        reason="messages_set_aside",
    )
    assert asyncio.run(
        agent_bridge.send_person_notify(notification=n2, reply_edge="web", for_administrators=True)
    ).published
    s2, b2, h2 = agent_js.published[-1]
    asyncio.run(
        edge_receiver._handle_message(
            _FakeJetStreamMsg(subject=s2, data=b2, headers=h2, stream=edge_receiver.spec.stream, seq=2, timestamp=clock.now)
        )
    )
    assert len(env["unsolicited"]) == 2
    env2 = env["unsolicited"][-1]
    assert isinstance(env2.msg_content, UserNotification)
    assert env2.msg_content.reason == "messages_set_aside"
    assert env2.msg_meta.gateway_context.delivery_ref == env["delivery_refs"].ref("web:admin:main")
    assert env["projection"].project(envelope=env2, rendered_text=env2.msg_content.text, request_record=None).session_key == "web:admin:main"

    # 3. Unknown delivery_ref on person.notify is refused (never delivered elsewhere).
    n3 = UserNotification(
        notification_id="notice_unknown_1",
        text="Should never be delivered",
        urgency="normal",
        reason="Unknown ref test",
    )
    assert asyncio.run(
        agent_bridge.send_person_notify(
            notification=n3,
            reply_edge="web",
            delivery_ref=delivery_refs.ref("web:ghost:session"),
        )
    ).published
    s3, b3, h3 = agent_js.published[-1]
    m3 = _FakeJetStreamMsg(subject=s3, data=b3, headers=h3, stream=edge_receiver.spec.stream, seq=3, timestamp=clock.now)
    asyncio.run(edge_receiver._handle_message(m3))
    assert m3.is_acked
    assert len(env["unsolicited"]) == 2
    refusals = [p for p in gw_js.published if p[2].get(HEADER_KIND) == "delivery.refused"]
    assert len(refusals) == 1
    assert json.loads(refusals[0][1].decode())["body"]["reason"] == "task_unknown"


def test_c35_notify_reason_codes_derived_from_generated_contract_model() -> None:
    """C35: PROTOCOL1_NOTIFY_REASON_CODES is derived directly from generated PersonNotifyBodyReasonCode."""

    from typing import get_args

    from custom_agents.protocol1_work import PROTOCOL1_NOTIFY_REASON_CODES
    from custom_messages.wire.models import PersonNotifyBodyReasonCode

    expected = frozenset(get_args(PersonNotifyBodyReasonCode.model_fields["code"].annotation))
    assert expected
    assert PROTOCOL1_NOTIFY_REASON_CODES == expected


def test_cp12_agent_bridge_atomic_deferred_replay_outbound_dispatch_and_legacy_refusal(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """cp12: DeferredMessageInbox.admit_with_replay is atomic with protocol1_replay_ledger,
    dispatch_gateway_protocol1_outbound routes only moved gateway kinds, legacy NATS refuses
    moved kinds and deleted lead_<team>, and manager_control_runtime matches by delivery_ref."""

    import logging
    from unittest.mock import AsyncMock

    from custom_agents.deferred_message_runtime import DeferredInboxOwner, DeferredMessageInbox
    from custom_agents.protocol1_work import dispatch_gateway_protocol1_outbound
    from custom_messages.contracts.credentials_v1 import SecureCredentialCollectionRequest
    from custom_messages.contracts.delivery_v1 import UserNotification
    from custom_messages.contracts.envelope_v1 import MessageEnvelope
    from custom_messages.contracts.routing_v1 import GatewayContext, MessageHeader, MessageMeta
    from custom_messages.contracts.task_v1 import Task, TaskAnswer, TaskQuery
    from custom_messages.enums import MessageMetaType, RequesterType
    from storage.protocol1_replay_ledger import Protocol1ReplayLedger, ReplayAdmission, ReplayStatus
    from storage.runtime_state_repository import SqliteRuntimeStateRepository

    # 1. DeferredMessageInbox.admit_with_replay commits deferred row + replay row atomically and deduplicates.
    db_path = str(tmp_path / "agent_cp12.db")
    runtime_repo = SqliteRuntimeStateRepository(db_path=db_path, logger=logging.getLogger("test"))
    inbox = DeferredMessageInbox(
        owner=DeferredInboxOwner(
            agent_id="lead_1",
            agent_name="TeamLead",
            team_id=TEAM,
            named_agent_type="TeamArchitect",
        ),
        repository=runtime_repo,
        is_execution_cancelled=AsyncMock(return_value=False),
        logger=logging.getLogger("test"),
    )
    req_env = MessageEnvelope(
        msg_content=Task(task_id="task_cp12_1", task_type=MessageMetaType.REQUEST, problem_statement="hi"),
        msg_meta=MessageMeta(requester_type=RequesterType.USER_REQUESTER),
        msg_header=MessageHeader(message_id="msg_cp12_1", from_agent_id="gateway", to_routing_path="lead_1"),
    )
    admission = ReplayAdmission(
        receiver_scope=f"agent:{TEAM}:lead_1",
        installation=INSTALLATION,
        runtime="gateway-1",
        membership_epoch=1,
        message_id="msg_cp12_1",
        kind="task.request",
        frame_digest="a" * 64,
        idempotency_key="task_cp12_1:msg_cp12_1",
        admitted_at_utc=datetime(2026, 11, 29, 4, 0, tzinfo=timezone.utc),
        keep_until_utc=datetime(2026, 11, 30, 4, 0, tzinfo=timezone.utc),
    )
    status1 = asyncio.run(inbox.admit_with_replay(req_env, replay_admission=admission))
    status2 = asyncio.run(inbox.admit_with_replay(req_env, replay_admission=admission))
    assert status1 is ReplayStatus.NEW
    assert status2 is ReplayStatus.DUPLICATE
    assert len(inbox.messages) == 1
    ledger = Protocol1ReplayLedger(
        StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=db_path)),
        receiver_scope=f"agent:{TEAM}:lead_1",
    )
    assert ledger.lookup(admission.replay_key) is not None

    # 2. dispatch_gateway_protocol1_outbound routes gateway Task response, TaskQuery, UserNotification,
    #    and step 6b forms/setup over protocol 1; leaves delegated subtasks and delegate form refusals on legacy path.
    from tests.broker_access_support import signed_task_token

    mock_bridge = SimpleNamespace(
        send_task_result=AsyncMock(),
        send_task_question=AsyncMock(),
        send_person_notify=AsyncMock(),
        send_credential_form_request=AsyncMock(),
        send_tool_setup_request=AsyncMock(),
    )
    fake_agent = SimpleNamespace(
        id="lead_1",
        team_id=TEAM,
        user_queue_postfix="user_queue",
        _protocol1_work_bridge=mock_bridge,
        _protocol1_default_edge="web",
        task_manager=SimpleNamespace(get_task_info=lambda _tid: SimpleNamespace(custody_token=3)),
    )
    dref = DeliveryRefs(TEAM, b"test-delivery-ref-key-0123456789").ref("web:alice:main")
    gw_ctx = GatewayContext(
        delivery_ref=dref,
        delivery_mode="interactive",
        task_context=signed_task_token("alice", team_id=TEAM),
    )

    res_env = MessageEnvelope(
        msg_content=Task(task_id="task_root_1", task_type=MessageMetaType.RESPONSE, answer=TaskAnswer(answer="done")),
        msg_meta=MessageMeta(conversation_id="conv_1", gateway_context=gw_ctx),
        msg_header=MessageHeader(from_agent_id="lead_1", to_routing_path="edge:web"),
    )
    assert asyncio.run(dispatch_gateway_protocol1_outbound(fake_agent, envelope=res_env, routing_key="edge:web")) is True
    assert mock_bridge.send_task_result.await_count == 1
    assert mock_bridge.send_task_result.await_args.kwargs["custody_version"] == 3
    assert mock_bridge.send_task_result.await_args.kwargs["reply_edge"] == "web"

    q_env = MessageEnvelope(
        msg_content=TaskQuery(
            task_query_id="q_1",
            query_type=MessageMetaType.REQUEST,
            message="Which file?",
            parent_task_id="task_root_1",
        ),
        msg_meta=MessageMeta(conversation_id="conv_1", gateway_context=gw_ctx),
        msg_header=MessageHeader(from_agent_id="lead_1", to_routing_path="edge:web"),
    )
    assert asyncio.run(dispatch_gateway_protocol1_outbound(fake_agent, envelope=q_env, routing_key="edge:web")) is True
    assert mock_bridge.send_task_question.await_count == 1

    n_env = MessageEnvelope(
        msg_content=UserNotification(notification_id="n_1", text="Progress update", urgency="normal"),
        msg_meta=MessageMeta(conversation_id="conv_1", gateway_context=gw_ctx),
        msg_header=MessageHeader(from_agent_id="lead_1", to_routing_path=f"{TEAM}_user_queue"),
    )
    assert (
        asyncio.run(dispatch_gateway_protocol1_outbound(fake_agent, envelope=n_env, routing_key=f"{TEAM}_user_queue"))
        is True
    )
    assert mock_bridge.send_person_notify.await_count == 1

    # Delegated subtask response (parent_task_id set) and 6b form stay on legacy path.
    sub_env = MessageEnvelope(
        msg_content=Task(
            task_id="sub_1",
            parent_task_id="task_root_1",
            task_type=MessageMetaType.RESPONSE,
            answer=TaskAnswer(answer="sub done"),
        ),
        msg_meta=MessageMeta(conversation_id="conv_1", gateway_context=gw_ctx),
        msg_header=MessageHeader(from_agent_id="worker_1", to_routing_path="lead_1"),
    )
    assert asyncio.run(dispatch_gateway_protocol1_outbound(fake_agent, envelope=sub_env, routing_key="lead_1")) is False

    form_env = MessageEnvelope(
        msg_content=SecureCredentialCollectionRequest(
            credential_request_id="c_1",
            service_name="github",
            credential_key="token",
            purpose="GitHub access",
            parent_task_id="task_root_1",
        ),
        msg_meta=MessageMeta(conversation_id="conv_1", gateway_context=gw_ctx),
        msg_header=MessageHeader(from_agent_id="lead_1", to_routing_path=f"{TEAM}_user_queue"),
    )
    assert (
        asyncio.run(dispatch_gateway_protocol1_outbound(fake_agent, envelope=form_env, routing_key=f"{TEAM}_user_queue"))
        is True
    )
    assert mock_bridge.send_credential_form_request.await_count == 1
    # Stray delegate credential request addressed to an agent stays on the legacy agent-to-agent refusal path.
    assert (
        asyncio.run(dispatch_gateway_protocol1_outbound(fake_agent, envelope=form_env, routing_key="lead_1"))
        is False
    )


def test_c40_outbound_routes_real_gateway_queue_preserves_reply_edge_and_routes_all_callers(
    tmp_path: Path,
) -> None:
    """C40: real gateway queue routes, two-edge TaskQuery preservation, step 6b form routing, and all 7 callers."""

    from unittest.mock import AsyncMock

    from custom_agents.delegation_wake import _progress_envelope
    from custom_agents.message_routing import requester_bound_primary_route
    from custom_agents.protocol1_work import (
        _is_gateway_outbound_route,
        dispatch_gateway_protocol1_outbound,
        send_agent_outbound,
    )
    from custom_agents.scheduled_runtime import _notify_user_of_coalesced_scheduled_fire
    from custom_agents.stuck_work import ChatRoute, StuckMessage, send_chat_notice
    from custom_agents.task_queue_notifications import _send_warning
    from custom_messages.contracts.credentials_v1 import (
        SecureCredentialCollectionRequest,
        ToolSetupRequestV1,
    )
    from custom_messages.contracts.envelope_v1 import MessageEnvelope
    from custom_messages.contracts.routing_v1 import GatewayContext, MessageHeader, MessageMeta
    from custom_messages.enums import RequesterType
    from custom_tools.comms_tools import TeamComms

    from tests.test_gateway_phase1 import _build_test_config

    cfg = _build_test_config(tmp_path / "inst")
    cfg_path = tmp_path / "inst" / "instance_config.yaml"
    cfg.save(cfg_path)
    cfg_team = cfg.manager.team_id
    real_gateway_queue = cfg.manager.response_queue_name
    assert real_gateway_queue == f"{cfg_team}_{cfg.instance_name}_user_gateway"

    from tests.broker_access_support import signed_task_token

    mock_bridge = SimpleNamespace(
        send_task_result=AsyncMock(),
        send_task_question=AsyncMock(),
        send_person_notify=AsyncMock(),
        send_credential_form_request=AsyncMock(),
        send_tool_setup_request=AsyncMock(),
    )
    legacy_send = AsyncMock()
    dref = "dr_c40_0123456789abcdef"
    gw_ctx = GatewayContext(
        delivery_ref=dref,
        delivery_mode="interactive",
        canonical_user_id="alice",
        task_context=signed_task_token("alice", team_id=cfg_team),
    )
    fake_agent = SimpleNamespace(
        id="lead_c40",
        name="Lead",
        team_id=cfg_team,
        user_queue_postfix="user_interact_queue",
        instance_config_path=str(cfg_path),
        _protocol1_work_bridge=mock_bridge,
        _protocol1_default_edge="web",
        _logger=SimpleNamespace(warning=lambda *a, **kw: None, info=lambda *a, **kw: None),
        task_manager=SimpleNamespace(get_task_info=lambda _tid: SimpleNamespace(custody_token=2)),
        team_comms=SimpleNamespace(send_message=legacy_send),
    )

    # 1. Real '{team}_{instance}_user_gateway' and '{team}_user_interact_queue' routes are recognized.
    assert _is_gateway_outbound_route(fake_agent, real_gateway_queue) is True
    assert _is_gateway_outbound_route(fake_agent, f"{cfg_team}_user_interact_queue") is True
    assert _is_gateway_outbound_route(fake_agent, "edge:slack") is True
    assert _is_gateway_outbound_route(fake_agent, "worker_1") is False

    res_env = MessageEnvelope(
        msg_content=Task(
            task_id="task_c40_root",
            task_type=MessageMetaType.RESPONSE,
            answer=TaskAnswer(answer="Done"),
        ),
        msg_meta=MessageMeta(conversation_id="conv_c40", gateway_context=gw_ctx),
        msg_header=MessageHeader(from_agent_id="lead_c40", to_routing_path=real_gateway_queue),
    )
    asyncio.run(send_agent_outbound(fake_agent, message=res_env, routing_key=real_gateway_queue))
    assert mock_bridge.send_task_result.await_count == 1
    assert mock_bridge.send_task_result.await_args.kwargs["reply_edge"] == "web"
    legacy_send.assert_not_awaited()

    # TeamComms outbound hook also intercepts direct send_message calls for moved gateway kinds.
    comms = TeamComms(team_id=cfg_team)
    comms.set_protocol1_outbound_dispatcher(
        lambda env, route: dispatch_gateway_protocol1_outbound(fake_agent, envelope=env, routing_key=route)
    )
    asyncio.run(comms.send_message(message=res_env, routing_key=real_gateway_queue))
    assert mock_bridge.send_task_result.await_count == 2

    # 2. Two-edge TaskQuery round-trip: incoming 'edge:<edge>' survives even with instance_config_path set.
    for edge in ("slack", "web"):
        q = TaskQuery(
            task_query_id=f"q_{edge}",
            query_type=MessageMetaType.REQUEST,
            message=f"Question for {edge}?",
            parent_task_id="task_c40_root",
        )
        route = requester_bound_primary_route(
            q,
            MessageHeader(from_agent_id="gw", response_routing_key=f"edge:{edge}"),
            instance_config_path=str(cfg_path),
            team_id=cfg_team,
            requester_type=RequesterType.USER_REQUESTER,
            sender_is_team_lead=True,
        )
        assert route == f"edge:{edge}"
        q_env = MessageEnvelope(
            msg_content=q,
            msg_meta=MessageMeta(conversation_id="conv_c40", gateway_context=gw_ctx),
            msg_header=MessageHeader(from_agent_id="lead_c40", to_routing_path=route),
        )
        asyncio.run(send_agent_outbound(fake_agent, message=q_env, routing_key=route))
    sent_edges = [call.kwargs["reply_edge"] for call in mock_bridge.send_task_question.await_args_list]
    assert sent_edges == ["slack", "web"]
    legacy_send.assert_not_awaited()

    # 3. Step 6b forms and setup pages preserve incoming 'edge:<edge>' and dispatch on protocol 1.
    cred_req = SecureCredentialCollectionRequest(
        credential_request_id="cred_c40",
        service_name="github",
        credential_key="token",
        purpose="Access repo",
        parent_task_id="task_c40_root",
    )
    setup_req = ToolSetupRequestV1(
        setup_request_id="setup_c40",
        tool_id="cli:github",
        kind="account_link",
        owner="person",
        reason="Connect GitHub",
        parent_task_id="task_c40_root",
    )
    p1_header = MessageHeader(from_agent_id="gw", response_routing_key="edge:slack")
    for form in (cred_req, setup_req):
        route_with_cfg = requester_bound_primary_route(
            form,
            p1_header,
            instance_config_path=str(cfg_path),
            team_id=cfg_team,
            requester_type=RequesterType.USER_REQUESTER,
            sender_is_team_lead=True,
        )
        assert route_with_cfg == "edge:slack"
        route_no_cfg = requester_bound_primary_route(
            form,
            p1_header,
            instance_config_path=None,
            team_id=cfg_team,
            requester_type=RequesterType.USER_REQUESTER,
            sender_is_team_lead=True,
        )
        assert route_no_cfg == "edge:slack"
        form_env = MessageEnvelope(
            msg_content=form,
            msg_meta=MessageMeta(conversation_id="conv_c40", gateway_context=gw_ctx),
            msg_header=MessageHeader(from_agent_id="lead_c40", to_routing_path=route_with_cfg),
        )
        asyncio.run(send_agent_outbound(fake_agent, message=form_env, routing_key=route_with_cfg))
    assert mock_bridge.send_credential_form_request.await_count == 1
    assert mock_bridge.send_credential_form_request.await_args.kwargs["reply_edge"] == "slack"
    assert mock_bridge.send_tool_setup_request.await_count == 1
    assert mock_bridge.send_tool_setup_request.await_args.kwargs["reply_edge"] == "slack"
    legacy_send.assert_not_awaited()

    # 4. Callers that send UserNotification route via protocol 1 instead of legacy team_comms.send_message.
    asyncio.run(
        _send_warning(
            fake_agent,
            real_gateway_queue,
            gw_ctx,
            count=8,
            limit=10,
            waiting=2,
        )
    )
    asyncio.run(
        send_chat_notice(
            fake_agent,
            ChatRoute(routing_key="edge:slack", gateway_context=gw_ctx),
            StuckMessage(title="Work stalled", text="Needs review."),
            reason="stuck_work",
            correlation_id="corr_stuck_1",
            source_task_id="task_c40_root",
        )
    )
    asyncio.run(
        _notify_user_of_coalesced_scheduled_fire(
            fake_agent,
            active_task_info=SimpleNamespace(
                task=SimpleNamespace(task_id="task_c40_root"),
                history=[],
            ),
            schedule_id="sched_1",
            scheduled_job_id="job_1",
            schedule_name="Hourly Check",
            notification_header=MessageHeader(from_agent_id="gw", response_routing_key="edge:slack"),
            notification_meta=MessageMeta(conversation_id="conv_c40", gateway_context=gw_ctx),
        )
    )
    progress_env = _progress_envelope(
        fake_agent,
        SimpleNamespace(
            task=SimpleNamespace(task_id="task_c40_root"),
            meta=MessageMeta(conversation_id="conv_c40", gateway_context=gw_ctx),
        ),
        "edge:slack",
        gw_ctx,
        "2 subtasks running.",
        datetime.now(timezone.utc),
    )
    asyncio.run(send_agent_outbound(fake_agent, message=progress_env, routing_key="edge:slack"))
    assert mock_bridge.send_person_notify.await_count == 4
    notify_edges = [call.kwargs["reply_edge"] for call in mock_bridge.send_person_notify.await_args_list]
    assert notify_edges == ["web", "slack", "slack", "slack"]
    legacy_send.assert_not_awaited()


@pytest.mark.asyncio
async def test_c41_parallel_thread_starts_while_main_lane_busy_full_queue_and_answer_stored_at(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C41: direct protocol 1 admission preserves parallel lanes, full-queue rejection, and deferred answer stored_at."""

    from unittest.mock import AsyncMock

    from custom_agents.execution_lanes import MAIN_LANE, lane_for_task
    from custom_agents.pending_work_runtime import close_pending_work, schedule_pending_work
    from custom_agents.protocol1_work import build_agent_protocol1_work_bridge
    from custom_agents.task_manager import TaskManager
    from custom_messages.wire.frame import ReplayKey, VerifiedAuthority, VerifiedFrame, frame_digest
    from custom_messages.wire.models import AuthorityToken, Frame
    from protocol1_durable.durable_outbox import sign_durable_frame
    from protocol1_durable.durable_receiver import DurableDelivery
    from tests.broker_access_support import broker_gateway_identity, signed_task_token
    from tests.change_approval_support import use_signed_contexts
    from tests.test_task_admission_feedback import _protocol1_task_request_delivery
    from tests.test_turn_action_outbox import _make_agent

    use_signed_contexts(monkeypatch)
    tm = TaskManager(db_path=str(tmp_path / "c41_tasks.db"), max_queued_top_level_tasks=1)
    tm.set_owner_identity("lead_c41", "Lead", "test_team", "TeamArchitect")
    agent = _make_agent(tmp_path, task_manager=tm)
    agent.id = "lead_c41"
    monkeypatch.setattr(agent, "_refresh_self_agent_state", AsyncMock())
    mock_outbound_bridge = SimpleNamespace(
        send_task_result=AsyncMock(),
        send_task_question=AsyncMock(),
        send_person_notify=AsyncMock(),
    )
    fake_host = SimpleNamespace(team=agent.team_id, profile=SimpleNamespace(runtime="host-c41"), host=None)
    bridge = build_agent_protocol1_work_bridge(
        agent,
        fake_host,
        inbox_ready=lambda: True,
        on_admitted=lambda: schedule_pending_work(agent),
        emit_claim_on_admit=False,
    )

    from access_control.ownership import request_context_id

    token = signed_task_token(
        "alice",
        team_id=agent.team_id,
        roles=("member",),
        root_task_id="task_par_1",
        request_id=request_context_id(
            Task(task_id="task_par_1", task_type=MessageMetaType.REQUEST, problem_statement="Run this.")
        ),
    )
    token_dict = token.model_dump(mode="json", exclude_none=True)
    bridge._person_resolver = lambda ref: "alice" if ref == token.person else None

    started_parallel = asyncio.Event()

    async def _fake_start_parallel() -> None:
        started_parallel.set()

    monkeypatch.setattr(agent, "_start_parallel_lanes", _fake_start_parallel)

    # 1. While main lane is held, a parallel_thread=True task.request is admitted directly into
    #    TaskManager (not deferred_inbox), gets a non-main lane, and triggers parallel lane start.
    par_delivery = _protocol1_task_request_delivery(
        agent,
        task_id="task_par_1",
        token_dict=token_dict,
        parallel_thread=True,
    )
    try:
        async with agent._execution_lanes.hold():
            status = await bridge._handle_task_request(par_delivery)
            assert status is ReplayStatus.NEW
            assert not agent.deferred_inbox.messages
            assert agent.task_manager.get_task_info("task_par_1") is not None
            assert lane_for_task(agent.task_manager, "task_par_1") != MAIN_LANE
            await asyncio.wait_for(started_parallel.wait(), timeout=2.0)

            # 2. Full queue (limit=1, task_par_1 occupies the slot): second request is rejected
            #    with an error task.result via protocol 1 BEFORE acknowledgement.
            agent._protocol1_work_bridge = mock_outbound_bridge
            token2 = signed_task_token(
                "alice",
                team_id=agent.team_id,
                roles=("member",),
                root_task_id="task_overflow",
                request_id=request_context_id(
                    Task(task_id="task_overflow", task_type=MessageMetaType.REQUEST, problem_statement="Run this.")
                ),
            )
            bridge._person_resolver = lambda ref: "alice" if ref in {token.person, token2.person} else None
            overflow_delivery = _protocol1_task_request_delivery(
                agent,
                task_id="task_overflow",
                token_dict=token2.model_dump(mode="json", exclude_none=True),
            )
            overflow_status = await bridge._handle_task_request(overflow_delivery)
            assert overflow_status is ReplayStatus.NEW
            assert agent.task_manager.get_task_info("task_overflow") is None
            assert not agent.deferred_inbox.messages
            assert mock_outbound_bridge.send_task_result.await_count == 1
            assert mock_outbound_bridge.send_task_result.await_args.kwargs["task"].task_id == "task_overflow"

        # 3. task.answer queued in deferred_inbox persists stored_at and forwards it to _dispatch_message.
        gw_identity = broker_gateway_identity(agent.team_id)
        answer_stored_at = datetime.now(timezone.utc) - timedelta(minutes=3)
        answer_signed = sign_durable_frame(
            identity=gw_identity,
            kind="task.answer",
            team=agent.team_id,
            body={
                "question_id": "q_c41_1",
                "task_id": "task_par_1",
                "text": "Proceed.",
            },
            audience={
                "installation": gw_identity.installation,
                "team": agent.team_id,
                "target": "agent",
                "id": agent.id,
            },
            authority=token_dict,
            issued_at=answer_stored_at,
        )
        from custom_messages.wire.frame import body_model as _ans_body_model

        ans_raw = json.loads(answer_signed.frame_bytes.decode("utf-8"))
        ans_frame = Frame.model_validate(ans_raw)
        ans_verified = VerifiedFrame(
            frame=ans_frame,
            body=_ans_body_model(ans_frame.kind)[0].validate_python(ans_raw["body"]),
            certificate=gw_identity.certificate,
            session=None,
            authority=VerifiedAuthority(token=AuthorityToken.model_validate(token_dict), certificate=gw_identity.certificate),
            replay_key=ReplayKey(
                installation=ans_frame.issuer.installation,
                runtime=ans_frame.issuer.runtime,
                membership_epoch=int(ans_frame.issuer.membership_epoch),
                message_id=ans_frame.message_id,
            ),
            frame_digest=frame_digest(ans_raw),
            raw=ans_raw,
        )
        ans_delivery = DurableDelivery(
            verified=ans_verified,
            admission=ReplayAdmission.from_verified(
                f"agent:{agent.team_id}:{agent.id}",
                ans_verified,
                now=answer_stored_at,
            ),
            message=None,
            stored_at=answer_stored_at,
            arrived_on=answer_signed.subject,
        )
        agent.paused = True
        ans_status = await bridge._handle_task_answer(ans_delivery)
        assert ans_status is ReplayStatus.NEW
        assert len(agent.deferred_inbox.messages) == 1
        assert agent.deferred_inbox.messages[0].msg_header.stored_at == answer_stored_at

        seen_stored_at: list[Any] = []

        async def _capture_dispatch(**kwargs: Any) -> None:
            seen_stored_at.append(kwargs.get("message_stored_at"))

        monkeypatch.setattr(agent, "_dispatch_message", _capture_dispatch)
        await agent._dispatch_deferred_envelope(agent.deferred_inbox.messages[0])
        assert seen_stored_at == [answer_stored_at]
    finally:
        await close_pending_work(agent)


@pytest.mark.asyncio
async def test_c42_replacement_lead_drains_gone_lead_protocol1_inbox_after_startup_recovery(
    tmp_path: Path,
) -> None:
    """C42: recover_runtime_after_restart discovers a gone lead and triggers protocol 1 drain on the attached bridge."""

    from custom_agents.agent_state_store import AgentStateStore
    from custom_agents.runtime_recovery import recover_runtime_after_restart
    from custom_messages.contracts.control_v1 import AgentStatus
    from tests.test_turn_action_outbox import _make_agent

    clock = _FakeClock()
    _trust, gw_id, lead_id, _nc, _gw_live, lead_live = _build_trust_and_hosts(
        tmp_path, clock, partition_count=8
    )
    delivery_refs = DeliveryRefs(TEAM, b"test-delivery-ref-key-0123456789")
    dref = delivery_refs.ref("web:alice:c42")
    old_lead_id = "lead_old_c42"

    signed = _sign_gateway_task_request(
        gw_id=gw_id,
        target_agent_id=old_lead_id,
        clock=clock,
        task_id="task_for_gone_lead",
        delivery_ref=dref,
    )
    msg_1 = _FakeJetStreamMsg(
        subject=arrival_subject(signed.subject, 8),
        data=signed.frame_bytes,
        headers=signed.headers,
        stream=f"UA1_PART_{TEAM}~0",
        seq=1,
        timestamp=clock.now,
    )
    js = _OrderedBindJetStream(
        batches_by_consumer={
            f"control~{old_lead_id}": [],
            f"agent~{old_lead_id}": [[msg_1]],
        },
        nak_redeliver_delay=0.04,
    )
    settings = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "c42.db")))
    outbox_repo = Protocol1DurableOutboxRepository(settings)
    replay_ledger = Protocol1ReplayLedger(settings, receiver_scope=f"agent:{TEAM}:lead")
    outbox = Protocol1DurableOutbox(
        outbox_repo,
        js,
        owner_scope=f"agent:{TEAM}:lead",
        identity_provider=lambda: lead_id,
        clock=clock,
        partitions=8,
    )

    admitted_requests: list[DecodedProtocol1TaskRequest] = []

    async def on_task(decoded: DecodedProtocol1TaskRequest, admission: ReplayAdmission) -> ReplayStatus:
        admitted_requests.append(decoded)
        return replay_ledger.record_standalone(admission)

    # Start the replacement lead's bridge BEFORE recovery with empty gone_agent_ids (matching _connect_nats ordering).
    bridge = AgentProtocol1WorkBridge(
        team_id=TEAM,
        agent_id="lead",
        outbox=outbox,
        replay_ledger=replay_ledger,
        identity_provider=lambda: lead_id,
        on_task_request=on_task,
        inbox_ready=lambda: True,
        person_resolver={PERSON_REF_ALICE: "alice"}.get,
        gone_agent_ids=(),
        partition_count_provider=lambda: 8,
        drain_poll_interval=0.02,
        drain_quiescence_seconds=0.0,
        clock=clock,
    )
    fake_host = SimpleNamespace(
        live=lead_live,
        identity=lead_id,
        nc=SimpleNamespace(jetstream=lambda: js),
    )
    stop = asyncio.Event()
    run_task = asyncio.create_task(bridge.run(fake_host, stop))
    await asyncio.sleep(0.05)

    # Seed an old dead lead record in AgentStateStore so recovery identifies old_lead_id as gone.
    replacement_lead = _make_agent(tmp_path / "lead_rt")
    replacement_lead.id = "lead"
    replacement_lead.team_id = TEAM
    replacement_lead.is_team_lead = True
    replacement_lead.named_agent_type = "TeamArchitect"
    replacement_lead._protocol1_work_bridge = bridge
    state_store = AgentStateStore(
        db_path=replacement_lead.task_manager._db_path,
        storage_settings=replacement_lead.task_manager.storage_settings,
    )
    stale_seen = (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat()
    state_store.upsert(
        AgentStatus(
            self_id=old_lead_id,
            team_id=TEAM,
            name="Old Lead",
            agent_role="Manager",
            named_agent_type="TeamArchitect",
            status_type=MessageMetaType.RESPONSE,
            is_paused=False,
            last_seen_at=stale_seen,
        )
    )
    replacement_lead._agent_state_store = state_store

    try:
        await recover_runtime_after_restart(replacement_lead)
        assert old_lead_id in getattr(replacement_lead, "_recovered_previous_agent_ids", ())
        # Wait briefly for the dynamically spawned gone-lead drain to deliver the queued frame.
        deadline = asyncio.get_running_loop().time() + 3.0
        while not admitted_requests and asyncio.get_running_loop().time() < deadline:
            await asyncio.sleep(0.05)
        assert [req.task_id for req in admitted_requests] == ["task_for_gone_lead"]
        assert admitted_requests[0].taken_over_from_agent_id == old_lead_id
    finally:
        stop.set()
        await asyncio.wait_for(run_task, timeout=3.0)


@pytest.mark.asyncio
async def test_c45_paused_agent_keeps_pulling_protocol1_inbox_while_record_accepting_work_is_false(
    tmp_path: Path,
) -> None:
    """C45: pausing stops execution, not admission. AgentProcessHost._work_bridge_accepting
    permits inbox pulls while hosted.state == 'paused' even though agent_record_state reports
    ('paused', False), and still stops pulling on starting/exiting/stopped/draining/wind-down."""

    from unittest.mock import AsyncMock

    from custom_agents.agent_host import AgentProcessHost, _HostedAgent, agent_record_state
    from ua_kernel.instance_layout import InstanceLayout

    async def _noop_drain(_agent: Any, _reason: str, *, cause: str = "other_message_contract") -> None:
        return None

    host = AgentProcessHost(
        layout=InstanceLayout(tmp_path),
        profile=HostProfile("lead-host-c45", (TEAM,), ("lead_host",)),
        team=TEAM,
        drain_agent=_noop_drain,
    )
    agent = SimpleNamespace(id="lead", name="TeamLead", paused=True, is_executing=False, _worker_ready=True)
    state, accepting = agent_record_state(agent)
    assert (state, accepting) == ("paused", False)

    hosted = _HostedAgent(
        agent=agent,
        agent_type="TeamLead",
        definition="d" * 64,
        state=state,
        accepting_work=accepting,
    )
    host.agents["lead"] = hosted

    # Paused agent still pulls its protocol 1 inbox; _is_host_draining is False and _check_inbox_ready is True.
    assert host._work_bridge_accepting(hosted) is True

    bridge = AgentProtocol1WorkBridge(
        team_id=TEAM,
        agent_id="lead",
        outbox=SimpleNamespace(),
        replay_ledger=SimpleNamespace(),
        identity_provider=lambda: None,
        on_task_request=AsyncMock(),
        inbox_ready=lambda: True,
        host_accepting_work=lambda: host._work_bridge_accepting(hosted),
    )
    assert bridge._is_host_draining() is False
    assert await bridge._check_inbox_ready() is True

    # Starting, exiting, stopped, draining, host-draining, winding down, or deregistered all stop inbox pulls.
    for bad_state in ("starting", "exiting", "stopped"):
        hosted.state = bad_state
        assert host._work_bridge_accepting(hosted) is False
        assert bridge._is_host_draining() is True
    hosted.state = "paused"
    hosted.draining = True
    assert host._work_bridge_accepting(hosted) is False
    hosted.draining = False
    hosted.close_reason = "handed_over"
    assert host._work_bridge_accepting(hosted) is False
    hosted.close_reason = None
    agent._lease_loss_wind_down = object()
    assert host._work_bridge_accepting(hosted) is False
    agent._lease_loss_wind_down = None
    agent._contract_drain = object()
    assert host._work_bridge_accepting(hosted) is False
    agent._contract_drain = None
    assert host._work_bridge_accepting(hosted) is True
    host.agents.pop("lead")
    assert host._work_bridge_accepting(hosted) is False


@pytest.mark.asyncio
async def test_c46_admit_request_refuses_non_replay_status_instead_of_coercing_to_new(
    tmp_path: Path,
) -> None:
    """C46: build_agent_protocol1_work_bridge._admit_request raises TypeError if _handle_task_request
    returns None or a non-ReplayStatus instead of silently coercing it to ReplayStatus.NEW."""

    from unittest.mock import AsyncMock

    from custom_agents.protocol1_work import build_agent_protocol1_work_bridge
    from custom_messages.contracts.envelope_v1 import MessageEnvelope
    from custom_messages.contracts.routing_v1 import GatewayContext, MessageHeader, MessageMeta
    from tests.test_turn_action_outbox import _make_agent

    agent = _make_agent(tmp_path)
    agent.id = "lead"
    agent.team_id = TEAM
    agent._handle_task_request = AsyncMock(return_value=None)

    fake_host = SimpleNamespace(
        team=TEAM,
        profile=SimpleNamespace(runtime="lead-host-c46"),
        host=None,
    )
    bridge = build_agent_protocol1_work_bridge(
        agent,
        fake_host,
        inbox_ready=lambda: True,
        on_admitted=lambda: None,
    )
    decoded = DecodedProtocol1TaskRequest(
        envelope=MessageEnvelope(
            msg_content=Task(
                task_id="task_c46",
                task_type=MessageMetaType.REQUEST,
                problem_statement="Hello",
            ),
            msg_header=MessageHeader(from_agent_id="gateway", to_routing_path="lead"),
            msg_meta=MessageMeta(gateway_context=GatewayContext(delivery_ref="dr_c46")),
        ),
        task_id="task_c46",
        root_task_id="task_c46",
        origin="person",
        reply_target="edge",
        reply_id="web",
        delivery_ref="dr_c46",
        delivery_mode="interactive",
        conversation_id="conv_c46",
        parallel_thread=False,
        person_ref=PERSON_REF_ALICE,
        canonical_user_id="alice",
        stored_at=datetime.now(timezone.utc),
    )
    now = datetime.now(timezone.utc)
    admission = ReplayAdmission(
        receiver_scope="agent:team_example:lead",
        installation=INSTALLATION,
        runtime="gw-1",
        membership_epoch=1,
        message_id="msg-c46",
        kind="task.request",
        frame_digest="a" * 64,
        idempotency_key="task_c46:lead",
        admitted_at_utc=now,
        keep_until_utc=now + timedelta(hours=1),
    )
    assert bridge._on_task_request is not None
    with pytest.raises(TypeError, match="task_c46.*msg-c46"):
        await bridge._on_task_request(decoded, admission)


@pytest.mark.asyncio
async def test_c47_spawned_gone_lead_drain_logs_failure_and_allows_retry(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """C47: unexpected errors in dynamically spawned gone-lead drain tasks are logged immediately
    with event=agent_gone_lead_drain_failed and discard old_agent_id so a later trigger can retry."""

    import logging
    from unittest.mock import AsyncMock

    bridge = AgentProtocol1WorkBridge(
        team_id=TEAM,
        agent_id="lead_new",
        outbox=SimpleNamespace(),
        replay_ledger=SimpleNamespace(),
        identity_provider=lambda: None,
        on_task_request=AsyncMock(),
        drain_retry_backoff_seconds=(0.01, 0.01),
        logger=logging.getLogger("test.c47"),
    )
    attempts = {"count": 0}

    async def flaky_drain(old_agent_id: str, **_kwargs: Any) -> None:
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise RuntimeError("transient JetStream timeout")

    bridge.drain_gone_agent_consumers = flaky_drain  # type: ignore[method-assign]
    stop = asyncio.Event()
    with caplog.at_level(logging.WARNING, logger="test.c47"):
        tasks = bridge._spawn_gone_agent_drains(
            js=SimpleNamespace(),
            live=SimpleNamespace(),
            dead_letter_setter=SimpleNamespace(),  # type: ignore[arg-type]
            installation=INSTALLATION,
            runtime_id="lead-host-1",
            partition_count=8,
            stop=stop,
            agent_ids=("lead_old",),
        )
        await asyncio.gather(*tasks)

    assert "event=agent_gone_lead_drain_failed" in caplog.text
    assert "old_agent_id=lead_old" in caplog.text
    assert "new_agent_id=lead_new" in caplog.text
    # F16: _run_gone_agent_drain retried automatically with backoff until it succeeded on attempt 2.
    assert attempts["count"] == 2
    assert "lead_old" in bridge._completed_gone_drains
    assert "lead_old" not in bridge.active_gone_agent_drains()
    assert "lead_old" in bridge._started_gone_drains


@pytest.mark.asyncio
async def test_f3_worker_host_cannot_forge_task_answer_and_agent_answers_require_open_question(
    tmp_path: Path,
) -> None:
    """F3 (SEC-03): worker_host cannot forge task.answer to lead_host on person tasks or pauses;
    gateway answers require valid root_task authority matching owner_person_id and root_task_id;
    agent-to-agent answers succeed only for an open non-pause question asked of that exact issuer.agent."""

    import logging
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from custom_agents.deferred_message_runtime import DeferredInboxOwner, DeferredMessageInbox
    from custom_agents.protocol1_work import build_agent_protocol1_work_bridge
    from custom_agents.task_manager import TaskManager
    from custom_agents.task_message_runtime import _handle_task_query_for_parent
    from custom_messages.contracts.access_v2 import PersonStanding, TeamPersonV1
    from custom_messages.contracts.routing_v1 import GatewayContext, MessageHeader, MessageMeta
    from custom_messages.contracts.task_v1 import Task, TaskQuery
    from custom_messages.enums import MessageMetaType, RecoverablePauseTrigger, RequesterType, TaskQueryReason
    from custom_messages.wire.authority_bindings import AuthorityTokenRecord
    from custom_messages.wire.frame import Receiver, verify_frame
    from custom_transport.protocol1.authority_tokens import root_task_token
    from protocol1_durable.durable_receiver import DeliveryRefused, DurableDelivery
    from storage.access_repository import AccessRepository
    from storage.config import SqliteStorageSettings, StorageSettings
    from storage.protocol1_replay_ledger import ReplayAdmission, ReplayStatus
    from tests.test_protocol1_trust_kernel import example_identity

    clock = _FakeClock()
    trust, gw_id, lead_id, _nc, _gw_live, _lead_live = _build_trust_and_hosts(tmp_path, clock, partition_count=8)
    worker_id = example_identity("worker-host-1", "test-worker-key-1", 3, {"researcher-2": "s-researcher-2-1"})

    storage = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "f3_agent.db")))
    access_repo = AccessRepository(storage)
    access_repo.record_person(
        TeamPersonV1(
            person_ref="p-owner11111111111111111",
            team_id=TEAM,
            person_id="usr_owner",
            roles=("owner",),
            standing=PersonStanding.ACTIVE,
            changed_at_utc=clock.now,
        )
    )
    access_repo.record_person(
        TeamPersonV1(
            person_ref="p-alice11111111111111111",
            team_id=TEAM,
            person_id="usr_alice",
            roles=("member",),
            standing=PersonStanding.ACTIVE,
            changed_at_utc=clock.now,
        )
    )

    task_manager = TaskManager(storage_settings=storage)
    owner_token = root_task_token(
        gw_id,
        team=TEAM,
        person_ref="p-owner11111111111111111",
        root_task_id="task_owner_root_1",
        request_id="req_owner_1",
        issued=clock.now,
    )
    task_manager.add_task(
        task=Task(task_id="task_owner_root_1", task_type=MessageMetaType.REQUEST, description="Owner task"),
        header=MessageHeader(from_agent_id="gateway-1", to_routing_path="lead"),
        meta=MessageMeta(
            requester_type=RequesterType.USER_REQUESTER,
            gateway_context=GatewayContext(
                canonical_user_id="usr_owner",
                task_context=AuthorityTokenRecord.model_validate(owner_token),
            ),
        ),
        owner_person_id="usr_owner",
    )
    task_manager.add_task_query(
        "task_owner_root_1",
        TaskQuery(
            task_query_id="q_owner_pause_1",
            query_type=MessageMetaType.REQUEST,
            parent_task_id="task_owner_root_1",
            message="Continue?",
            query_reason=TaskQueryReason.RECOVERABLE_RUNTIME_PAUSE,
            recoverable_pause_trigger=RecoverablePauseTrigger.TOOL_CALL_BUDGET_EXCEEDED,
        ),
    )

    # Also register an agent-delegated subtask on a worker asked by lead with an open question.
    task_manager.add_task(
        task=Task(
            task_id="task_sub_1",
            parent_task_id="task_owner_root_1",
            task_type=MessageMetaType.REQUEST,
            description="Subtask",
        ),
        header=MessageHeader(from_agent_id="lead", to_routing_path="researcher-2"),
        meta=MessageMeta(requester_type=RequesterType.AGENT_REQUESTER),
        owner_person_id="usr_owner",
    )
    task_manager.add_task_query(
        "task_sub_1",
        TaskQuery(
            task_query_id="q_sub_open_1",
            query_type=MessageMetaType.REQUEST,
            parent_task_id="task_sub_1",
            message="Which dataset?",
            query_reason=TaskQueryReason.CLARIFICATION,
        ),
    )

    deferred_inbox = DeferredMessageInbox(
        owner=DeferredInboxOwner(
            agent_id="lead",
            agent_name="TeamLead",
            team_id=TEAM,
            named_agent_type="TeamLead",
        ),
        repository=task_manager.runtime_state_store._repository,
        is_execution_cancelled=AsyncMock(return_value=False),
        logger=logging.getLogger("test.f3.inbox"),
    )
    fake_agent = SimpleNamespace(
        id="lead",
        team_id=TEAM,
        is_team_lead=True,
        task_manager=task_manager,
        deferred_inbox=deferred_inbox,
        _logger=logging.getLogger("test.f3"),
    )
    fake_host = SimpleNamespace(
        team=TEAM,
        profile=SimpleNamespace(runtime=lead_id.runtime),
        host=SimpleNamespace(identity=lead_id, nc=None),
        loop=None,
    )
    admitted_count = {"n": 0}
    bridge = build_agent_protocol1_work_bridge(
        fake_agent,
        fake_host,
        inbox_ready=lambda: True,
        on_admitted=lambda: admitted_count.__setitem__("n", admitted_count["n"] + 1),
    )

    async def _lead_delivery(signed: Any) -> DurableDelivery:
        verified = verify_frame(
            signed.frame_bytes,
            trust=trust,
            receiver=Receiver(INSTALLATION, TEAM, "agent", "lead", lead_id.runtime, agent_role="lead"),
            arrived_on=signed.subject,
            now=clock.now,
            replay=lambda _k: None,
        )
        return DurableDelivery(
            verified=verified,
            admission=ReplayAdmission.from_verified(f"agent:{TEAM}:lead", verified, now=clock.now),
            message=None,
            stored_at=clock.now,
            arrived_on=signed.subject,
        )

    # 1. Forged worker_host task.answer (authority=None) to lead's person task is refused with edge_not_allowed (Step 2 Layer 3).
    forged_worker_ans = sign_durable_frame(
        identity=worker_id,
        kind="task.answer",
        team=TEAM,
        body={
            "question_id": "q_owner_pause_1",
            "task_id": "task_owner_root_1",
            "text": "Yes, run destructive command",
            "decision": "resume",
        },
        audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "lead"},
        issued_at=clock.now,
        agent="researcher-2",
    )
    with pytest.raises(DeliveryRefused) as exc_w:
        await bridge.handle_inbox_delivery(await _lead_delivery(forged_worker_ans))
    assert exc_w.value.reason == "edge_not_allowed"
    assert len(deferred_inbox.messages) == 0

    # 2. Gateway task.answer with authority=None is refused with not_holder.
    gw_no_auth = sign_durable_frame(
        identity=gw_id,
        kind="task.answer",
        team=TEAM,
        body={
            "question_id": "q_owner_pause_1",
            "task_id": "task_owner_root_1",
            "text": "Resume",
        },
        audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "lead"},
        issued_at=clock.now,
    )
    with pytest.raises(DeliveryRefused) as exc_g1:
        await bridge.handle_inbox_delivery(await _lead_delivery(gw_no_auth))
    assert exc_g1.value.reason == "not_holder"

    # 3. Gateway task.answer carrying Alice's authority token for Owner's task is refused with not_holder.
    alice_token = root_task_token(
        gw_id,
        team=TEAM,
        person_ref="p-alice11111111111111111",
        root_task_id="task_owner_root_1",
        request_id="req_alice_wrong_owner",
        issued=clock.now,
    )
    gw_wrong_owner = sign_durable_frame(
        identity=gw_id,
        kind="task.answer",
        team=TEAM,
        body={
            "question_id": "q_owner_pause_1",
            "task_id": "task_owner_root_1",
            "text": "Resume",
        },
        audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "lead"},
        authority=alice_token,
        issued_at=clock.now,
    )
    with pytest.raises(DeliveryRefused) as exc_g2:
        await bridge.handle_inbox_delivery(await _lead_delivery(gw_wrong_owner))
    assert exc_g2.value.reason == "not_holder"

    # 4. Gateway task.answer carrying Owner's authority token for a DIFFERENT root_task_id is refused.
    other_root_token = root_task_token(
        gw_id,
        team=TEAM,
        person_ref="p-owner11111111111111111",
        root_task_id="task_other_root_2",
        request_id="req_owner_other_2",
        issued=clock.now,
    )
    gw_wrong_root = sign_durable_frame(
        identity=gw_id,
        kind="task.answer",
        team=TEAM,
        body={
            "question_id": "q_owner_pause_1",
            "task_id": "task_owner_root_1",
            "text": "Resume",
        },
        audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "lead"},
        authority=other_root_token,
        issued_at=clock.now,
    )
    with pytest.raises(DeliveryRefused) as exc_g3:
        await bridge.handle_inbox_delivery(await _lead_delivery(gw_wrong_root))
    assert exc_g3.value.reason == "not_holder"

    # 5. Valid gateway task.answer matching Owner + root_task_id succeeds.
    gw_valid = sign_durable_frame(
        identity=gw_id,
        kind="task.answer",
        team=TEAM,
        body={
            "question_id": "q_owner_pause_1",
            "task_id": "task_owner_root_1",
            "text": "Resume",
            "decision": "resume",
        },
        audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "lead"},
        authority=owner_token,
        issued_at=clock.now,
    )
    assert await bridge.handle_inbox_delivery(await _lead_delivery(gw_valid)) is ReplayStatus.NEW
    assert admitted_count["n"] == 1
    gw_admitted = next(m for m in deferred_inbox.messages if m.msg_header.message_id == gw_valid.message_id)
    assert gw_admitted.msg_meta.requester_type == RequesterType.USER_REQUESTER

    # 6. Agent-to-agent task.answer (lead -> worker under hub_and_spoke): wrong question_id is refused with
    #    not_holder, exact open question_id from asked lead issuer succeeds.
    worker_agent_stub = SimpleNamespace(
        id="researcher-2",
        team_id=TEAM,
        is_team_lead=False,
        task_manager=task_manager,
        deferred_inbox=deferred_inbox,
        _logger=logging.getLogger("test.f3.worker"),
    )
    worker_host_stub = SimpleNamespace(
        team=TEAM,
        profile=SimpleNamespace(runtime=worker_id.runtime),
        host=SimpleNamespace(identity=worker_id, nc=None),
        loop=None,
    )
    worker_bridge = build_agent_protocol1_work_bridge(
        worker_agent_stub,
        worker_host_stub,
        inbox_ready=lambda: True,
        on_admitted=lambda: admitted_count.__setitem__("n", admitted_count["n"] + 1),
    )

    async def _worker_delivery(signed: Any) -> DurableDelivery:
        verified = verify_frame(
            signed.frame_bytes,
            trust=trust,
            receiver=Receiver(INSTALLATION, TEAM, "agent", "researcher-2", worker_id.runtime, agent_role="worker"),
            arrived_on=signed.subject,
            now=clock.now,
            replay=lambda _k: None,
        )
        return DurableDelivery(
            verified=verified,
            admission=ReplayAdmission.from_verified(f"agent:{TEAM}:researcher-2", verified, now=clock.now),
            message=None,
            stored_at=clock.now,
            arrived_on=signed.subject,
        )

    wrong_q_ans = sign_durable_frame(
        identity=lead_id,
        kind="task.answer",
        team=TEAM,
        body={
            "question_id": "q_unknown_999",
            "task_id": "task_sub_1",
            "text": "Wrong q",
        },
        audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "researcher-2"},
        issued_at=clock.now,
        agent="lead",
    )
    with pytest.raises(DeliveryRefused) as exc_a1:
        await worker_bridge.handle_inbox_delivery(await _worker_delivery(wrong_q_ans))
    assert exc_a1.value.reason == "not_holder"

    valid_agent_ans = sign_durable_frame(
        identity=lead_id,
        kind="task.answer",
        team=TEAM,
        body={
            "question_id": "q_sub_open_1",
            "task_id": "task_sub_1",
            "text": "Use dataset B",
        },
        audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "researcher-2"},
        issued_at=clock.now,
        agent="lead",
    )
    assert await worker_bridge.handle_inbox_delivery(await _worker_delivery(valid_agent_ans)) is ReplayStatus.NEW
    assert admitted_count["n"] == 2
    agent_admitted = next(
        m for m in deferred_inbox.messages if m.msg_header.message_id == valid_agent_ans.message_id
    )
    assert agent_admitted.msg_meta.requester_type == RequesterType.AGENT_REQUESTER

    # 6b (C73): agent-sent task.answer (lead -> worker) carrying a delegated root_task authority token is still
    #           decoded as AGENT_REQUESTER (never USER_REQUESTER), even with verified.authority present.
    valid_agent_ans_with_delegated_auth = sign_durable_frame(
        identity=lead_id,
        kind="task.answer",
        team=TEAM,
        body={
            "question_id": "q_sub_open_1",
            "task_id": "task_sub_1",
            "text": "Use dataset C",
        },
        audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "researcher-2"},
        authority=owner_token,
        issued_at=clock.now,
        agent="lead",
    )
    assert (
        await worker_bridge.handle_inbox_delivery(await _worker_delivery(valid_agent_ans_with_delegated_auth))
        is ReplayStatus.NEW
    )
    assert admitted_count["n"] == 3
    delegated_admitted = next(
        m
        for m in deferred_inbox.messages
        if m.msg_header.message_id == valid_agent_ans_with_delegated_auth.message_id
    )
    assert delegated_admitted.msg_header.from_agent_id == "lead"
    assert delegated_admitted.msg_meta.requester_type == RequesterType.AGENT_REQUESTER

    # 7. Standalone bridge without validator also refuses forged worker task.answer (Layer 3 edge_not_allowed).
    standalone = AgentProtocol1WorkBridge(
        team_id=TEAM,
        agent_id="lead",
        outbox=SimpleNamespace(),
        replay_ledger=SimpleNamespace(),
        identity_provider=lambda: lead_id,
        on_task_request=AsyncMock(),
        on_task_answer=AsyncMock(),
    )
    with pytest.raises(DeliveryRefused) as exc_st:
        await standalone.handle_inbox_delivery(await _lead_delivery(forged_worker_ans))
    assert exc_st.value.reason == "edge_not_allowed"

    # 8. Defense-in-depth: _handle_task_query_for_parent discards AGENT_REQUESTER response on a USER_REQUESTER task.
    before_queries = len(task_manager.get_task_queries("task_owner_root_1"))
    fake_runtime_agent = SimpleNamespace(
        id="lead",
        task_manager=task_manager,
        _conversation_store=None,
        _logger=logging.getLogger("test.f3.runtime"),
        _runtime_coordinator=lambda: SimpleNamespace(defer_envelope_if_blocked=lambda **_kw: False),
    )
    await _handle_task_query_for_parent(
        fake_runtime_agent,
        task_query_msg=TaskQuery(
            task_query_id="q_owner_pause_1",
            query_type=MessageMetaType.RESPONSE,
            parent_task_id="task_owner_root_1",
            message="resume",
        ),
        incoming_msg_header=MessageHeader(from_agent_id="researcher-2", to_routing_path="lead"),
        incoming_msg_meta=MessageMeta(requester_type=RequesterType.AGENT_REQUESTER),
    )
    assert len(task_manager.get_task_queries("task_owner_root_1")) == before_queries


@pytest.mark.asyncio
async def test_f7_f8_host_outbox_scope_survives_restart_and_lead_replay_scope_dedupes_gone_lead(
    tmp_path: Path,
) -> None:
    """F7 & F8: build_agent_protocol1_work_bridge uses stable host:<team>:<runtime> outbox scope and durable lead:<team> replay scope across lead restarts and gone-lead drains."""
    from custom_agents.agent_host import AgentProcessHost, lead_host_profile
    from custom_agents.protocol1_work import build_agent_protocol1_work_bridge
    from custom_messages.wire.partitions import agent_partition
    from protocol1_durable.durable_outbox import JS_ERR_STREAM_FULL
    from custom_transport.protocol1.live import LiveHost
    from nats.js.errors import APIError
    from ua_kernel.instance_layout import InstanceLayout
    from tests.test_protocol1_trust_kernel import example_identity
    from tests.test_turn_action_outbox import _make_agent

    clock = _FakeClock()
    trust, gw_id, lead_id, _nc, _gw_live, lead_live = _build_trust_and_hosts(tmp_path, clock, partition_count=8)
    lead2_id = example_identity("lead-host-1", "test-lead-key-1", 3, sessions={"lead-2": "s-lead-2"})
    lead2_live = LiveHost(nc=_nc, identity=lead2_id, trust=lead_live.trust, clock=clock)

    db_dir = tmp_path / "f7_f8_rt"
    agent1 = _make_agent(db_dir)
    agent1.id = "lead"
    agent1.team_id = TEAM
    agent1.is_team_lead = True
    from custom_messages.contracts.access_v2 import PersonStanding, TeamPersonV1
    from storage.access_repository import AccessRepository

    AccessRepository(agent1.task_manager.storage_settings).record_person(
        TeamPersonV1(
            team_id=TEAM,
            person_id="usr_alice",
            person_ref=PERSON_REF_ALICE,
            roles=("member",),
            standing=PersonStanding.ACTIVE,
            changed_at_utc=clock.now,
        )
    )

    js = _OrderedBindJetStream(batches_by_consumer={"control~lead": [], "agent~lead": []})
    layout = InstanceLayout(tmp_path / "inst_f7_f8")
    host1 = AgentProcessHost(
        layout=layout,
        profile=lead_host_profile(TEAM, ("TeamArchitect",), 4),
        team=TEAM,
    )
    host1.host = SimpleNamespace(identity=lead_id, live=lead_live, nc=SimpleNamespace(jetstream=lambda: js))  # type: ignore[assignment]

    bridge1 = build_agent_protocol1_work_bridge(
        agent1,
        host1,
        inbox_ready=lambda: True,
        on_admitted=lambda: None,
    )
    bridge1._outbox._clock = clock
    # F7: stable host outbox scope; F8: durable lead:<team> replay scope.
    assert bridge1._outbox.owner_scope == f"host:{TEAM}:lead"
    assert bridge1._owns_outbox_drainer is False
    assert bridge1._replay_ledger.receiver_scope == f"lead:{TEAM}"

    # Simulate lead-1 sending a task.result while JetStream rejects with stream_full (10077).
    orig_pub = js.publish
    fail_pub = {"fail": True}

    async def _flaky_publish(subject: str, payload: bytes, headers: Optional[dict[str, str]] = None, timeout: float = 5.0) -> None:
        if fail_pub["fail"]:
            raise APIError(code=500, err_code=JS_ERR_STREAM_FULL, description="stream full")
        await orig_pub(subject, payload, headers=headers, timeout=timeout)

    js.publish = _flaky_publish  # type: ignore[method-assign]
    result_task = Task(
        task_id="task_f7_1",
        task_type=MessageMetaType.RESPONSE,
        problem_statement="",
        task_state=[(ProgressState.COMPLETED, clock.now.isoformat())],
        answer=TaskAnswer(answer="Saved before restart"),
    )
    send_res = await bridge1.send_task_result(
        task=result_task,
        reply_edge="web",
        delivery_ref="dr_f7_alice_0123456789abcdef",
        conversation_id="conv_f7",
    )
    assert send_res.published is False

    # Lead-1 also admits a task.answer under lead:<team> replay ledger, then "crashes" before JetStream ACK.
    ans_body = {"question_id": "q_f8_1", "task_id": "task_f8_1", "text": "Yes, proceed"}
    ans_authority = root_task_token(
        gw_id,
        team=TEAM,
        person_ref=PERSON_REF_ALICE,
        root_task_id="task_f8_1",
        request_id="req_f8_1",
        issued=clock.now,
    )
    ans_signed = sign_durable_frame(
        identity=gw_id,
        kind="task.answer",
        team=TEAM,
        body=ans_body,
        audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "lead"},
        authority=ans_authority,
        issued_at=clock.now,
    )
    part = agent_partition(TEAM, "lead", 8)
    ans_msg1 = _FakeJetStreamMsg(
        subject=arrival_subject(ans_signed.subject, count=8),
        data=ans_signed.frame_bytes,
        headers=ans_signed.headers,
        stream=f"UA1_PART_{TEAM}~{part}",
        seq=1,
        timestamp=clock.now,
    )
    _, inbox_rx1 = bridge1.build_receivers(
        js=js,
        live=lead_live,
        dead_letter_setter=DeadLetterSetter(lead_live),
        installation=INSTALLATION,
        runtime_id=lead_id.runtime,
        partition_count=8,
    )
    await inbox_rx1._handle_message(ans_msg1)
    assert len(agent1.deferred_inbox.messages) == 1

    # Lead-2 restarts with a NEW agent_id ("lead-2") on the SAME stable host runtime ("lead") and database!
    agent2 = _make_agent(db_dir)
    agent2.id = "lead-2"
    agent2.team_id = TEAM
    agent2.is_team_lead = True
    host2 = AgentProcessHost(
        layout=layout,
        profile=lead_host_profile(TEAM, ("TeamArchitect",), 4),
        team=TEAM,
    )
    host2.host = SimpleNamespace(identity=lead2_id, live=lead2_live, nc=SimpleNamespace(jetstream=lambda: js))  # type: ignore[assignment]
    bridge2 = build_agent_protocol1_work_bridge(
        agent2,
        host2,
        inbox_ready=lambda: True,
        on_admitted=lambda: None,
        gone_agent_ids=("lead",),
    )
    assert bridge2._outbox.owner_scope == f"host:{TEAM}:lead"
    assert bridge2._replay_ledger.receiver_scope == f"lead:{TEAM}"

    # F7: NATS recovers -> lead-2's outbox drains lead-1's unsent frame!
    fail_pub["fail"] = False
    bridge2._outbox._clock = lambda: clock.now + timedelta(seconds=5)
    assert await bridge2._outbox.drain_once() == 1
    assert any(p[2].get(HEADER_KIND) == "task.result" for p in js.published)

    # F8: Lead-2 drains agent~lead with the unacked duplicate task.answer -> fast-path DUPLICATE, NOT re-admitted!
    before_deferred = len(agent2.deferred_inbox.messages)
    ans_msg2 = _FakeJetStreamMsg(
        subject=arrival_subject(ans_signed.subject, count=8),
        data=ans_signed.frame_bytes,
        headers=ans_signed.headers,
        stream=f"UA1_PART_{TEAM}~{part}",
        seq=1,
        timestamp=clock.now,
    )
    js.enqueue("agent~lead", ans_msg2)
    await bridge2.drain_gone_agent_consumers(
        "lead",
        js=js,
        live=lead2_live,
        dead_letter_setter=DeadLetterSetter(lead2_live),
        installation=INSTALLATION,
        runtime_id=lead2_id.runtime,
        partition_count=8,
        poll_interval=0.01,
        quiescence_seconds=0.0,
    )
    assert ans_msg2.is_acked
    assert len(agent2.deferred_inbox.messages) == before_deferred


@pytest.mark.asyncio
async def test_f14_agent_outbox_on_expired_closes_waiting_question_and_enqueues_person_notify(
    tmp_path: Path,
) -> None:
    """F14 / GEN-2: expiring an unsent task.question closes the waiting TaskQuery, logs a task note, and enqueues a fresh person.notify without recursing on person.notify expiry."""
    from unittest.mock import AsyncMock
    from custom_agents.protocol1_work import handle_agent_outbox_expired
    from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
    from protocol1_durable.durable_outbox import JS_ERR_STREAM_FULL
    from nats.js.errors import APIError
    from tests.test_turn_action_outbox import _make_agent

    clock = _FakeClock()
    _trust, _gw_id, lead_id, _nc, _gw_live, _lead_live = _build_trust_and_hosts(tmp_path, clock, partition_count=8)
    agent = _make_agent(tmp_path / "f14_agent")
    agent.id = "lead"
    agent.team_id = TEAM
    agent.task_manager.add_task(
        Task(task_id="task_f14_q", task_type=MessageMetaType.REQUEST, problem_statement="Need clarification"),
        MessageHeader(from_agent_id="gateway", to_routing_path="lead"),
        MessageMeta(conversation_id="conv_f14_q", requester_type=RequesterType.USER_REQUESTER),
        owner_person_id="usr_alice",
    )
    pending_q = TaskQuery(
        task_query_id="q_f14_1",
        parent_task_id="task_f14_q",
        query_type=MessageMetaType.REQUEST,
        message="Which region?",
    )
    agent.task_manager.add_task_query("task_f14_q", pending_q)
    assert agent.task_manager.is_waiting_on_task_query("task_f14_q") is True

    settings = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "f14_outbox.db")))
    outbox_repo = Protocol1DurableOutboxRepository(settings)
    replay_ledger = Protocol1ReplayLedger(settings, receiver_scope=f"lead:{TEAM}")
    js = _BindOnlyFakeJetStream()

    async def _always_full(*_a: Any, **_kw: Any) -> None:
        raise APIError(code=500, err_code=JS_ERR_STREAM_FULL, description="stream full")

    js.publish = _always_full  # type: ignore[method-assign]

    holder: list[Protocol1DurableOutbox] = []

    async def _on_expired(entry: Any) -> None:
        await handle_agent_outbox_expired(
            entry,
            team_id=TEAM,
            outbox_provider=lambda: holder[0],
            agent_lookup=lambda _aid: agent,
        )

    outbox = Protocol1DurableOutbox(
        outbox_repo,
        js,
        owner_scope=f"host:{TEAM}:lead",
        identity_provider=lambda: lead_id,
        on_expired=_on_expired,
        clock=clock,
    )
    holder.append(outbox)
    bridge = AgentProtocol1WorkBridge(
        team_id=TEAM,
        agent_id="lead",
        agent_role="lead",
        outbox=outbox,
        replay_ledger=replay_ledger,
        identity_provider=lambda: lead_id,
        on_task_request=AsyncMock(),
        clock=clock,
    )
    res = await bridge.send_task_question(
        query=pending_q,
        reply_edge="web",
        delivery_ref="dr_f14_alice_0123456789abcdef",
        task_id="task_f14_q",
        conversation_id="conv_f14_q",
    )
    assert res.published is False

    # Advance past expiry and drain -> waiting question is closed and a fresh person.notify is enqueued.
    clock.now = clock.now + timedelta(days=10)
    assert await outbox.drain_once() == 1
    assert agent.task_manager.is_waiting_on_task_query("task_f14_q") is False
    pending_after = outbox_repo.list_due(f"host:{TEAM}:lead", now_utc=clock.now + timedelta(seconds=1))
    assert len(pending_after) == 1
    assert pending_after[0].kind == "person.notify"

    # If that person.notify itself later expires, it does NOT enqueue another person.notify (no recursion).
    clock.now = clock.now + timedelta(days=10)
    assert await outbox.drain_once() == 1
    assert outbox_repo.count_pending(f"host:{TEAM}:lead") == 0


@pytest.mark.asyncio
async def test_f16_gone_lead_drain_quiescence_catches_late_retry_and_protects_status_row(
    tmp_path: Path,
) -> None:
    """F16 / FA-4 / CON-6: quiescence grace window catches late arrivals before exiting, and prune_departed_agent_rows skips status rows of active gone-lead drains."""
    from custom_agents.agent_liveness import prune_departed_agent_rows
    from custom_agents.agent_state_store import AgentStateStore
    from custom_messages.contracts.control_v1 import AgentStatus
    from custom_messages.wire.partitions import agent_partition
    from tests.test_turn_action_outbox import _make_agent

    clock = _FakeClock()
    _trust, gw_id, lead_id, _nc, _gw_live, lead_live = _build_trust_and_hosts(tmp_path, clock, partition_count=8)
    settings = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "f16.db")))
    outbox_repo = Protocol1DurableOutboxRepository(settings)
    replay_ledger = Protocol1ReplayLedger(settings, receiver_scope=f"lead:{TEAM}")
    js = _OrderedBindJetStream(batches_by_consumer={"control~lead_old": [], "agent~lead_old": []})
    outbox = Protocol1DurableOutbox(
        outbox_repo, js, owner_scope=f"host:{TEAM}:lead", identity_provider=lambda: lead_id, clock=clock
    )
    admitted: list[str] = []

    async def on_task(decoded: DecodedProtocol1TaskRequest, admission: ReplayAdmission) -> ReplayStatus:
        admitted.append(decoded.task_id)
        return replay_ledger.record_standalone(admission)

    bridge = AgentProtocol1WorkBridge(
        team_id=TEAM,
        agent_id="lead",
        outbox=outbox,
        replay_ledger=replay_ledger,
        identity_provider=lambda: lead_id,
        on_task_request=on_task,
        person_resolver={PERSON_REF_ALICE: "alice"}.get,
        gone_agent_ids=("lead_old",),
        drain_poll_interval=0.02,
        drain_quiescence_seconds=0.15,
        clock=clock,
    )

    # Status-row prune protection while lead_old drain is pending/active.
    lead_agent = _make_agent(tmp_path / "f16_lead")
    lead_agent.id = "lead"
    lead_agent.team_id = TEAM
    lead_agent.is_team_lead = True
    lead_agent._protocol1_work_bridge = bridge
    state_store = AgentStateStore(
        db_path=lead_agent.task_manager._db_path,
        storage_settings=lead_agent.task_manager.storage_settings,
    )
    stale_ts = (clock.now - timedelta(hours=2)).isoformat()
    state_store.upsert(
        AgentStatus(
            self_id="lead_old",
            team_id=TEAM,
            name="Old Lead",
            agent_role="Manager",
            named_agent_type="TeamArchitect",
            status_type=MessageMetaType.RESPONSE,
            is_paused=False,
            last_seen_at=stale_ts,
        )
    )
    lead_agent._agent_state_store = state_store
    assert "lead_old" in bridge.active_gone_agent_drains()
    assert prune_departed_agent_rows(lead_agent, now=clock.now) == 0
    assert any(s.self_id == "lead_old" for s in state_store.query({"team_id": TEAM}))

    # Start draining lead_old (currently EMPTY). A late gateway outbox retry arrives at 60ms (inside 150ms quiescence).
    signed = _sign_gateway_task_request(
        gw_id=gw_id,
        target_agent_id="lead_old",
        clock=clock,
        task_id="task_f16_late",
        delivery_ref="dr_f16_alice_0123456789abcdef",
        person_ref=PERSON_REF_ALICE,
    )
    part = agent_partition(TEAM, "lead_old", 8)
    late_msg = _FakeJetStreamMsg(
        subject=arrival_subject(signed.subject, count=8),
        data=signed.frame_bytes,
        headers=signed.headers,
        stream=f"UA1_PART_{TEAM}~{part}",
        seq=99,
        timestamp=clock.now,
    )

    drain_task = asyncio.create_task(
        bridge.drain_gone_agent_consumers(
            "lead_old",
            js=js,
            live=lead_live,
            dead_letter_setter=DeadLetterSetter(lead_live),
            installation=INSTALLATION,
            runtime_id=lead_id.runtime,
            partition_count=8,
            poll_interval=0.02,
            quiescence_seconds=0.15,
        )
    )
    await asyncio.sleep(0.06)
    assert not drain_task.done(), "F16: drain must NOT exit on first empty poll inside quiescence window"
    js.enqueue("agent~lead_old", late_msg)
    await asyncio.wait_for(drain_task, timeout=3.0)
    assert admitted == ["task_f16_late"]
    assert late_msg.is_acked


@pytest.mark.asyncio
async def test_f14_c76_agent_outbox_expired_uses_live_session_omits_expired_authority_and_retries_without_session(
    tmp_path: Path,
) -> None:
    """F14 / C76: after lead restart (lead -> lead-2), expired task.result signs follow-up person.notify with live session, omits expired authority, and retries if no session is open yet."""
    from unittest.mock import AsyncMock
    from custom_agents.protocol1_work import handle_agent_outbox_expired
    from protocol1_durable.durable_outbox import JS_ERR_STREAM_FULL
    from nats.js.errors import APIError
    from tests.test_protocol1_trust_kernel import example_identity
    from tests.test_turn_action_outbox import _make_agent

    clock = _FakeClock()
    _trust, gw_id, lead1_id, _nc, _gw_live, _lead_live = _build_trust_and_hosts(tmp_path, clock, partition_count=8)
    lead2_id = example_identity("lead-host-1", "test-lead-key-1", 3, sessions={"lead-2": "s-lead-2"})
    no_session_id = example_identity("lead-host-1", "test-lead-key-1", 3, sessions={})

    lead2_agent = _make_agent(tmp_path / "c76_lead2")
    lead2_agent.id = "lead-2"
    lead2_agent.team_id = TEAM
    lead2_agent.is_team_lead = True

    settings = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "c76_outbox.db")))
    outbox_repo = Protocol1DurableOutboxRepository(settings)
    replay_ledger = Protocol1ReplayLedger(settings, receiver_scope=f"lead:{TEAM}")
    js = _BindOnlyFakeJetStream()

    async def _always_full(*_a: Any, **_kw: Any) -> None:
        raise APIError(code=500, err_code=JS_ERR_STREAM_FULL, description="stream full")

    js.publish = _always_full  # type: ignore[method-assign]

    active_identity = {"id": lead1_id}
    holder: list[Protocol1DurableOutbox] = []

    async def _on_expired(entry: Any) -> None:
        await handle_agent_outbox_expired(
            entry,
            team_id=TEAM,
            outbox_provider=lambda: holder[0],
            agent_lookup=lambda _aid: lead2_agent if active_identity["id"].sessions else None,
        )

    outbox = Protocol1DurableOutbox(
        outbox_repo,
        js,
        owner_scope=f"host:{TEAM}:lead",
        identity_provider=lambda: active_identity["id"],
        on_expired=_on_expired,
        clock=clock,
    )
    holder.append(outbox)
    bridge = AgentProtocol1WorkBridge(
        team_id=TEAM,
        agent_id="lead",
        agent_role="lead",
        outbox=outbox,
        replay_ledger=replay_ledger,
        identity_provider=lambda: active_identity["id"],
        on_task_request=AsyncMock(),
        clock=clock,
    )
    auth_token = root_task_token(
        gw_id,
        team=TEAM,
        person_ref=PERSON_REF_ALICE,
        root_task_id="task_c76_restart",
        request_id="req_c76_restart",
        issued=clock.now,
    )
    res = await bridge.send_task_result(
        task=Task(
            task_id="task_c76_restart",
            task_type=MessageMetaType.RESPONSE,
            problem_statement="Result from lead-1",
            task_state=[(ProgressState.COMPLETED, "2026-11-28T00:00:00Z")],
            task_output="done",
        ),
        reply_edge="web",
        delivery_ref="dr_c76_alice_0123456789abcdef",
        authority=auth_token,
        conversation_id="conv_c76",
    )
    assert res.published is False

    # Case 1: Host restarts with NO open agent session yet -> _report_expired retries with backoff instead of dropping.
    active_identity["id"] = no_session_id
    clock.now = clock.now + timedelta(days=10)
    assert await outbox.drain_once() == 1
    expired_entry = outbox_repo.get(res.entry.message_id)
    assert expired_entry is not None
    assert expired_entry.failure_reported_at_utc is None
    assert expired_entry.report_attempt_count == 1
    assert outbox_repo.count_pending(f"host:{TEAM}:lead") == 0

    # Case 2: Replacement lead-2 opens its session -> retry signs person.notify as lead-2 and omits expired authority!
    active_identity["id"] = lead2_id
    clock.now = clock.now + timedelta(seconds=10)
    assert await outbox.drain_once() == 1
    expired_after = outbox_repo.get(res.entry.message_id)
    assert expired_after is not None and expired_after.failure_reported_at_utc is not None

    pending_notices = outbox_repo.list_due(f"host:{TEAM}:lead", now_utc=clock.now + timedelta(seconds=1))
    assert len(pending_notices) == 1
    notice_entry = pending_notices[0]
    assert notice_entry.kind == "person.notify"
    assert notice_entry.authority_expires_at_utc is None
    assert notice_entry.effective_expires_at_utc > clock.now
    notice_frame = json.loads(notice_entry.primary_frame_text)
    assert notice_frame["issuer"]["agent"] == "lead-2"
    assert notice_frame["issuer"]["session"] == "s-lead-2"
    assert "authority" not in notice_frame


@pytest.mark.asyncio
async def test_f14_c77_agent_host_work_upkeep_prunes_departed_worker_replay_rows(
    tmp_path: Path,
) -> None:
    """F14 / C77: AgentProcessHost._run_work_upkeep reclaims expired replay-ledger rows of departed ephemeral workers and pre-F8 leads without touching unexpired or other-team rows."""
    from custom_agents.agent_host import AgentProcessHost, lead_host_profile
    from custom_transport.protocol1.live import utc_now
    from ua_kernel.instance_layout import InstanceLayout
    from storage.protocol1_replay_ledger import ReplayAdmission

    now = utc_now()
    settings = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "c77_upkeep.db")))
    outbox_repo = Protocol1DurableOutboxRepository(settings)

    worker_expired_ledger = Protocol1ReplayLedger(settings, receiver_scope=f"agent:{TEAM}:worker-ephemeral-1")
    old_lead_expired_ledger = Protocol1ReplayLedger(settings, receiver_scope=f"agent:{TEAM}:lead-old-1")
    worker_active_ledger = Protocol1ReplayLedger(settings, receiver_scope=f"agent:{TEAM}:worker-ephemeral-2")
    other_team_ledger = Protocol1ReplayLedger(settings, receiver_scope="agent:other-team:worker-1")
    lead_ledger = Protocol1ReplayLedger(settings, receiver_scope=f"lead:{TEAM}")

    adm_worker_exp = ReplayAdmission(
        receiver_scope=f"agent:{TEAM}:worker-ephemeral-1",
        installation=INSTALLATION,
        runtime="worker-host-1",
        membership_epoch=1,
        message_id="019a0000-0000-7000-8000-00000000c771",
        kind="task.answer",
        frame_digest="A" * 43,
        idempotency_key="task.answer:c77_w1",
        admitted_at_utc=now - timedelta(days=8),
        keep_until_utc=now - timedelta(hours=2),
    )
    adm_old_lead_exp = ReplayAdmission(
        receiver_scope=f"agent:{TEAM}:lead-old-1",
        installation=INSTALLATION,
        runtime="lead-host-1",
        membership_epoch=1,
        message_id="019a0000-0000-7000-8000-00000000c772",
        kind="task.request",
        frame_digest="B" * 43,
        idempotency_key="task.request:c77_old_lead",
        admitted_at_utc=now - timedelta(days=8),
        keep_until_utc=now - timedelta(hours=2),
    )
    adm_worker_live = ReplayAdmission(
        receiver_scope=f"agent:{TEAM}:worker-ephemeral-2",
        installation=INSTALLATION,
        runtime="worker-host-1",
        membership_epoch=1,
        message_id="019a0000-0000-7000-8000-00000000c773",
        kind="task.answer",
        frame_digest="C" * 43,
        idempotency_key="task.answer:c77_w2",
        admitted_at_utc=now - timedelta(hours=1),
        keep_until_utc=now + timedelta(days=6),
    )
    adm_other_team = ReplayAdmission(
        receiver_scope="agent:other-team:worker-1",
        installation=INSTALLATION,
        runtime="worker-host-2",
        membership_epoch=1,
        message_id="019a0000-0000-7000-8000-00000000c774",
        kind="task.answer",
        frame_digest="D" * 43,
        idempotency_key="task.answer:c77_other",
        admitted_at_utc=now - timedelta(days=8),
        keep_until_utc=now - timedelta(hours=2),
    )
    adm_lead_exp = ReplayAdmission(
        receiver_scope=f"lead:{TEAM}",
        installation=INSTALLATION,
        runtime="lead-host-1",
        membership_epoch=1,
        message_id="019a0000-0000-7000-8000-00000000c775",
        kind="task.request",
        frame_digest="E" * 43,
        idempotency_key="task.request:c77_lead",
        admitted_at_utc=now - timedelta(days=8),
        keep_until_utc=now - timedelta(hours=2),
    )
    assert worker_expired_ledger.record_standalone(adm_worker_exp) is ReplayStatus.NEW
    assert old_lead_expired_ledger.record_standalone(adm_old_lead_exp) is ReplayStatus.NEW
    assert worker_active_ledger.record_standalone(adm_worker_live) is ReplayStatus.NEW
    assert other_team_ledger.record_standalone(adm_other_team) is ReplayStatus.NEW
    assert lead_ledger.record_standalone(adm_lead_exp) is ReplayStatus.NEW

    # Host has NO live agents in self.agents (all ephemeral workers have already exited).
    host = AgentProcessHost(
        layout=InstanceLayout(tmp_path / "inst_c77"),
        profile=lead_host_profile(TEAM, ("TeamArchitect",), 4),
        team=TEAM,
    )
    host._work_outbox = Protocol1DurableOutbox(
        outbox_repo,
        _BindOnlyFakeJetStream(),
        owner_scope=host.work_outbox_scope(),
    )
    host._work_outbox_storage = settings
    host.work_upkeep_interval_seconds = 0.05

    stop = asyncio.Event()
    upkeep_task = asyncio.create_task(host._run_work_upkeep(stop))
    for _ in range(100):
        if worker_expired_ledger.lookup(adm_worker_exp.replay_key) is None and lead_ledger.lookup(adm_lead_exp.replay_key) is None:
            break
        await asyncio.sleep(0.01)
    stop.set()
    await asyncio.wait_for(upkeep_task, timeout=5.0)

    assert worker_expired_ledger.lookup(adm_worker_exp.replay_key) is None
    assert old_lead_expired_ledger.lookup(adm_old_lead_exp.replay_key) is None
    assert lead_ledger.lookup(adm_lead_exp.replay_key) is None
    assert worker_active_ledger.lookup(adm_worker_live.replay_key) == "C" * 43
    assert other_team_ledger.lookup(adm_other_team.replay_key) == "D" * 43


@pytest.mark.asyncio
async def test_f23_dispatch_gateway_protocol1_outbound_fails_fast_without_bridge_and_keeps_agent_to_agent() -> None:
    """F23: moved gateway outbound kinds raise RuntimeError when no bridge is attached, while
    non-moved agent-to-agent kinds return False and preserve notice_id idempotency."""

    from custom_agents.protocol1_work import (
        build_person_notify_body,
        dispatch_gateway_protocol1_outbound,
    )
    from custom_messages.contracts.delivery_v1 import UserNotification
    from custom_messages.contracts.envelope_v1 import MessageEnvelope
    from custom_messages.contracts.routing_v1 import GatewayContext, MessageHeader, MessageMeta
    from custom_messages.contracts.task_v1 import Task, TaskQuery
    from custom_messages.enums import MessageMetaType

    agent = SimpleNamespace(id="lead", team_id=TEAM, is_team_lead=True)
    gw_ctx = GatewayContext(delivery_ref="dr_" + "A" * 43)

    gw_route = f"{TEAM}_gateway_response"

    # Moved gateway kinds MUST fail fast without a bridge.
    for env, route in (
        (
            MessageEnvelope(
                msg_content=Task(task_id="t1", task_type=MessageMetaType.RESPONSE, answer="done"),
                msg_header=MessageHeader(from_agent_id="lead"),
                msg_meta=MessageMeta(gateway_context=gw_ctx),
            ),
            gw_route,
        ),
        (
            MessageEnvelope(
                msg_content=TaskQuery(
                    task_query_id="q1",
                    parent_task_id="t1",
                    query_type=MessageMetaType.REQUEST,
                    message="which?",
                ),
                msg_header=MessageHeader(from_agent_id="lead"),
                msg_meta=MessageMeta(gateway_context=gw_ctx),
            ),
            gw_route,
        ),
        (
            MessageEnvelope(
                msg_content=UserNotification(text="Heads up"),
                msg_header=MessageHeader(from_agent_id="lead"),
                msg_meta=MessageMeta(gateway_context=gw_ctx),
            ),
            gw_route,
        ),
    ):
        with pytest.raises(RuntimeError, match="without an attached protocol 1 work bridge"):
            await dispatch_gateway_protocol1_outbound(agent, envelope=env, routing_key=route)

    # Non-moved agent-to-agent kinds MUST return False (not moved in step 6a).
    agent_to_agent = MessageEnvelope(
        msg_content=Task(task_id="sub1", parent_task_id="t1", task_type=MessageMetaType.REQUEST, problem_statement="work"),
        msg_header=MessageHeader(from_agent_id="lead"),
        msg_meta=MessageMeta(),
    )
    assert await dispatch_gateway_protocol1_outbound(agent, envelope=agent_to_agent, routing_key="worker_1") is False

    # build_person_notify_body honors deterministic notice_id from idempotency_key.
    body_a = build_person_notify_body(
        notification=UserNotification(text="Retryable notice"),
        delivery_ref="dr_" + "A" * 43,
        notice_id="stuck_work:sched_1:failed",
    )
    body_b = build_person_notify_body(
        notification=UserNotification(text="Retryable notice"),
        delivery_ref="dr_" + "A" * 43,
        notice_id="stuck_work:sched_1:failed",
    )
    assert body_a["notice_id"] == body_b["notice_id"] == "stuck_work:sched_1:failed"


@pytest.mark.asyncio
async def test_send_task_cancel_response_routes_through_protocol1_work_bridge() -> None:
    """Cancelling a gateway task must emit a protocol 1 task.result (cancelled) through
    AgentProtocol1WorkBridge rather than bypassing send_agent_outbound via team_comms."""

    import logging

    from custom_agents.control_runtime import send_task_cancel_response
    from custom_messages.contracts.envelope_v1 import MessageEnvelope
    from custom_messages.contracts.routing_v1 import GatewayContext, MessageHeader, MessageMeta
    from custom_messages.contracts.task_v1 import Task
    from custom_messages.enums import MessageMetaType

    enqueued: list[dict[str, Any]] = []
    legacy_calls: list[Any] = []

    class _FakeBridge:
        async def send_task_result(self, **kwargs: Any) -> None:
            enqueued.append(kwargs)

    class _FakeComms:
        async def send_message(self, *args: Any, **kwargs: Any) -> None:
            legacy_calls.append((args, kwargs))

    dref = "dr_" + "B" * 43
    gw_ctx = GatewayContext(delivery_ref=dref)
    task = Task(
        task_id="task_cancel_p1_1",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Long task",
    )
    task_env = MessageEnvelope(
        msg_content=task,
        msg_header=MessageHeader(
            from_agent_id="gateway",
            to_routing_path="lead",
            response_routing_key="edge:web",
        ),
        msg_meta=MessageMeta(
            conversation_id="conv_cancel_1",
            gateway_context=gw_ctx,
        ),
    )
    agent = SimpleNamespace(
        id="lead",
        name="TeamLead",
        team_id=TEAM,
        is_team_lead=True,
        _protocol1_work_bridge=_FakeBridge(),
        team_comms=_FakeComms(),
        named_agent_type_queue_map={},
        _agent_id_by_name={},
        _logger=logging.getLogger("test.cancel"),
        instance_config_path=None,
    )

    await send_task_cancel_response(
        agent,
        task,
        task_env.msg_header,
        task_env.msg_meta,
        "Stopped by user.",
    )

    assert legacy_calls == []
    assert len(enqueued) == 1
    assert enqueued[0]["reply_edge"] == "web"
    assert enqueued[0]["delivery_ref"] == dref
    assert enqueued[0]["task"].task_id == "task_cancel_p1_1"
    assert enqueued[0]["task"].task_state[-1][0] == ProgressState.CANCELLED


@pytest.mark.asyncio
async def test_agent_protocol1_bridge_dispatches_access_decision_and_threads_taken_over_from(
    tmp_path: Path,
) -> None:
    """AgentProtocol1WorkBridge.handle_control_delivery decodes access.decision, runs on_access_decision
    on the agent loop, threads taken_over_from_agent_id (C01), and records replay."""

    from custom_agents.protocol1_control_work import DecodedAccessDecision
    from protocol1_durable.durable_receiver import DurableDelivery
    from tests import message_contract_support as contract_fixtures
    from tests.test_protocol1_trust_kernel import example_identity

    clock = _FakeClock()
    trust = contract_fixtures.trust_store()
    _lead_id = example_identity("lead-host-1", "test-lead-key-1", 3, sessions={"lead": "s-lead-1"})
    ts_id = example_identity("team-services-1", "test-services-key-1", 2)
    storage = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "agent_bridge_ad.db")))
    outbox_repo = Protocol1DurableOutboxRepository(storage)
    replay_ledger = Protocol1ReplayLedger(storage, receiver_scope=f"{TEAM}:agent:lead_new")

    seen: list[tuple[DecodedAccessDecision, Optional[str], str]] = []
    loop_invocations = 0

    async def _run_on_agent_loop(work: Any) -> Any:
        nonlocal loop_invocations
        loop_invocations += 1
        return await work()

    async def _on_access_decision(
        decoded: DecodedAccessDecision,
        verified: Any,
        admission: ReplayAdmission,
        taken_over_from_agent_id: Optional[str] = None,
    ) -> ReplayStatus:
        seen.append((decoded, taken_over_from_agent_id, verified.frame.audience.id))
        return replay_ledger.record_standalone(admission)

    async def _noop_task_request(_decoded: Any, admission: ReplayAdmission) -> ReplayStatus:
        return replay_ledger.record_standalone(admission)

    outbox = Protocol1DurableOutbox(
        outbox_repo,
        _BindOnlyFakeJetStream(),
        owner_scope=f"{TEAM}:agent:lead_new",
        identity_provider=lambda: _lead_id,
        clock=lambda: clock.now,
    )
    bridge = AgentProtocol1WorkBridge(
        team_id=TEAM,
        agent_id="lead_new",
        outbox=outbox,
        replay_ledger=replay_ledger,
        identity_provider=lambda: _lead_id,
        on_task_request=_noop_task_request,
        on_access_decision=_on_access_decision,
        run_on_agent_loop=_run_on_agent_loop,
        clock=lambda: clock.now,
    )

    def _make_delivery(target_agent_id: str, req_id: str) -> DurableDelivery:
        body = {
            "request_id": req_id,
            "task_id": "task_bridge_1",
            "status": {"state": "granted", "level": "write", "lifetime": "until_revoked"},
        }
        audience = {
            "installation": INSTALLATION,
            "team": TEAM,
            "target": "agent",
            "id": target_agent_id,
        }
        signed = sign_durable_frame(
            identity=ts_id,
            kind="access.decision",
            team=TEAM,
            body=body,
            audience=audience,
            issued_at=clock.now,
        )
        subject = signed.subject
        receiver = Receiver(INSTALLATION, TEAM, "agent", target_agent_id, "lead-host-1", agent_role="lead")
        verified = verify_frame(
            signed.frame_bytes,
            arrived_on=subject,
            trust=trust,
            receiver=receiver,
            replay=lambda _key: None,
            now=clock.now,
            stored_at=clock.now,
            headers=signed.headers,
        )
        admission = ReplayAdmission.from_verified(
            f"{TEAM}:agent:{target_agent_id}",
            verified,
            now=clock.now,
        )
        return DurableDelivery(
            verified=verified,
            admission=admission,
            message=None,
            stored_at=clock.now,
            arrived_on=subject,
        )

    own_status = await bridge.handle_control_delivery(_make_delivery("lead_new", "req_own"))
    taken_over_status = await bridge.handle_control_delivery(
        _make_delivery("lead_gone", "req_gone"),
        taken_over_from_agent_id="lead_gone",
    )

    assert own_status is ReplayStatus.NEW
    assert taken_over_status is ReplayStatus.NEW
    assert loop_invocations == 2
    assert len(seen) == 2
    assert seen[0][0].request_id == "req_own"
    assert seen[0][1] is None
    assert seen[0][2] == "lead_new"
    assert seen[1][0].request_id == "req_gone"
    assert seen[1][1] == "lead_gone"
    assert seen[1][2] == "lead_gone"


@pytest.mark.asyncio
async def test_gone_lead_drain_partition_gating_unowned_skip_prune_restart_and_resume(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Under credentials_issued=True, unowned gone-lead partitions never touch JetStream, log once at WARNING,
    allow prune_departed_agent_rows, survive bridge.run() restart, and auto-drain if later acquired."""

    import logging
    from custom_agents.agent_liveness import prune_departed_agent_rows
    from custom_agents.agent_state_store import AgentStateStore
    from custom_messages.contracts.control_v1 import AgentStatus
    from custom_messages.wire.partitions import agent_partition
    from custom_transport.protocol1.host_partitions import draw_agent_id
    from tests.test_turn_action_outbox import _make_agent

    clock = _FakeClock()
    _trust, gw_id, lead_id, _nc, _gw_live, lead_live = _build_trust_and_hosts(tmp_path, clock, partition_count=8)
    settings = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "gate.db")))
    outbox_repo = Protocol1DurableOutboxRepository(settings)
    replay_ledger = Protocol1ReplayLedger(settings, receiver_scope=f"lead:{TEAM}")

    lead_cur = draw_agent_id(TEAM, [1], 8, prefix="lead")
    old_owned = draw_agent_id(TEAM, [1], 8, prefix="oldown", exclude_ids={lead_cur})
    old_unowned = draw_agent_id(TEAM, [5], 8, prefix="oldun", exclude_ids={lead_cur, old_owned})
    assert agent_partition(TEAM, old_owned, 8) == 1
    assert agent_partition(TEAM, old_unowned, 8) == 5

    signed_unowned = _sign_gateway_task_request(
        gw_id=gw_id,
        target_agent_id=old_unowned,
        clock=clock,
        task_id="task_later_acquired",
        delivery_ref="dr_later_alice_0123456789abcdef",
        person_ref=PERSON_REF_ALICE,
    )
    unowned_msg = _FakeJetStreamMsg(
        subject=arrival_subject(signed_unowned.subject, count=8),
        data=signed_unowned.frame_bytes,
        headers=signed_unowned.headers,
        stream=f"UA1_PART_{TEAM}~5",
        seq=7,
        timestamp=clock.now,
    )

    class _TrackingJetStream(_OrderedBindJetStream):
        def __init__(self) -> None:
            super().__init__(
                batches_by_consumer={
                    f"control~{lead_cur}": [],
                    f"agent~{lead_cur}": [],
                    f"control~{old_owned}": [],
                    f"agent~{old_owned}": [],
                    f"control~{old_unowned}": [],
                    f"agent~{old_unowned}": [[unowned_msg]],
                }
            )
            self.info_calls: list[tuple[str, str]] = []

        async def consumer_info(self, stream: str, consumer: str) -> Any:
            self.info_calls.append((stream, consumer))
            return await super().consumer_info(stream, consumer)

    js = _TrackingJetStream()
    outbox = Protocol1DurableOutbox(
        outbox_repo, js, owner_scope=f"host:{TEAM}:lead", identity_provider=lambda: lead_id, clock=clock
    )
    admitted: list[str] = []

    async def on_task(decoded: DecodedProtocol1TaskRequest, admission: ReplayAdmission) -> ReplayStatus:
        admitted.append(decoded.task_id)
        return replay_ledger.record_standalone(admission)

    logger_name = "test.gone_drain.unowned"
    bridge = AgentProtocol1WorkBridge(
        team_id=TEAM,
        agent_id=lead_cur,
        outbox=outbox,
        replay_ledger=replay_ledger,
        identity_provider=lambda: lead_id,
        on_task_request=on_task,
        person_resolver={PERSON_REF_ALICE: "alice"}.get,
        gone_agent_ids=(old_owned, old_unowned),
        drain_poll_interval=0.01,
        drain_quiescence_seconds=0.0,
        owns_outbox_drainer=False,
        clock=clock,
        logger=logging.getLogger(logger_name),
    )

    ready_ev = asyncio.Event()
    ready_ev.set()
    tracker = SimpleNamespace(
        ready=ready_ev,
        owned_by_host=frozenset({1}),
        released_by_host={},
        rejected_partitions=frozenset(),
    )
    fake_host = SimpleNamespace(
        live=lead_live,
        identity=lead_id,
        nc=SimpleNamespace(jetstream=lambda: js),
        credentials_issued=True,
        credential_partitions=frozenset({1}),
    )

    stop1 = asyncio.Event()
    with caplog.at_level(logging.WARNING, logger=logger_name):
        run_task1 = asyncio.create_task(
            bridge.run(fake_host, stop1, partition_tracker_provider=lambda: tracker)
        )
        for _ in range(100):
            if old_owned in bridge._completed_gone_drains and old_unowned in bridge._deferred_unowned_gone_drains:
                break
            await asyncio.sleep(0.01)

        assert old_owned in bridge._completed_gone_drains
        assert old_unowned in bridge._deferred_unowned_gone_drains
        # Zero JetStream bind or consumer_info calls for unowned partition 5!
        assert not any(old_unowned in name for name in js.bind_order)
        assert not any(old_unowned in name or "~5" in stream for stream, name in js.info_calls)

        # Duplicate request_gone_agent_drains must not touch JetStream or re-log the WARNING.
        bridge.request_gone_agent_drains((old_unowned,))
        await asyncio.sleep(0.03)
        skip_records = [
            r for r in caplog.records if "event=agent_gone_lead_drain_skipped_unowned_partition" in r.getMessage()
        ]
        assert len(skip_records) == 1
        assert skip_records[0].levelno == logging.WARNING
        msg = skip_records[0].getMessage()
        assert f"team_id={TEAM}" in msg
        assert f"old_agent_id={old_unowned}" in msg
        assert "partition=5" in msg
        assert f"new_agent_id={lead_cur}" in msg

        # Unowned gone-lead is excluded from active_gone_agent_drains(), unblocking prune_departed_agent_rows.
        assert old_unowned not in bridge.active_gone_agent_drains()
        lead_agent = _make_agent(tmp_path / "gate_lead")
        lead_agent.id = lead_cur
        lead_agent.team_id = TEAM
        lead_agent.is_team_lead = True
        lead_agent._protocol1_work_bridge = bridge
        state_store = AgentStateStore(
            db_path=lead_agent.task_manager._db_path,
            storage_settings=lead_agent.task_manager.storage_settings,
        )
        stale_ts = (clock.now - timedelta(hours=2)).isoformat()
        state_store.upsert(
            AgentStatus(
                self_id=old_unowned,
                team_id=TEAM,
                name="Old Unowned Lead",
                agent_role="Manager",
                named_agent_type="TeamArchitect",
                status_type=MessageMetaType.RESPONSE,
                is_paused=False,
                last_seen_at=stale_ts,
            )
        )
        lead_agent._agent_state_store = state_store
        assert prune_departed_agent_rows(lead_agent, now=clock.now) == 1
        assert not any(s.self_id == old_unowned for s in state_store.query({"team_id": TEAM}))

        # C06(i): Restarting bridge.run() keeps deferred map, log-once set, and completed set intact.
        stop1.set()
        await asyncio.wait_for(run_task1, timeout=2.0)

        owned_binds_before = sum(1 for name in js.bind_order if old_owned in name)
        stop2 = asyncio.Event()
        run_task2 = asyncio.create_task(
            bridge.run(fake_host, stop2, partition_tracker_provider=lambda: tracker)
        )
        await asyncio.sleep(0.05)
        assert sum(1 for name in js.bind_order if old_owned in name) == owned_binds_before
        assert old_unowned in bridge._deferred_unowned_gone_drains
        assert (
            len([r for r in caplog.records if "event=agent_gone_lead_drain_skipped_unowned_partition" in r.getMessage()])
            == 1
        )
        assert not any(old_unowned in name for name in js.bind_order)

        # Later acquiring partition 5 automatically wakes and drains old_unowned!
        tracker.owned_by_host = frozenset({1, 5})
        fake_host.credential_partitions = frozenset({1, 5})
        bridge.notify_credential_partitions_changed(fake_host.credential_partitions)
        for _ in range(100):
            if old_unowned in bridge._completed_gone_drains:
                break
            await asyncio.sleep(0.01)

        assert old_unowned in bridge._completed_gone_drains
        assert old_unowned not in bridge._deferred_unowned_gone_drains
        assert admitted == ["task_later_acquired"]
        assert unowned_msg.is_acked

        stop2.set()
        await asyncio.wait_for(run_task2, timeout=2.0)


@pytest.mark.asyncio
async def test_gone_lead_drain_pending_rejoin_completion_race_shared_host_and_cross_thread(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify pending-to-granted wait without NATS calls, rejoin pause/resume, completion-vs-stop race (C06iv),
    credentials_issued=False unchanged behavior, and cross-thread request_gone_agent_drains safety."""

    import logging
    from unittest.mock import AsyncMock
    from custom_messages.wire.partitions import agent_partition
    from custom_transport.protocol1.host_partitions import draw_agent_id

    clock = _FakeClock()
    _trust, _gw_id, lead_id, _nc, _gw_live, lead_live = _build_trust_and_hosts(tmp_path, clock, partition_count=8)
    settings = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "pending.db")))
    outbox_repo = Protocol1DurableOutboxRepository(settings)
    replay_ledger = Protocol1ReplayLedger(settings, receiver_scope=f"lead:{TEAM}")

    lead_cur = draw_agent_id(TEAM, [2], 8, prefix="lead")
    old_pending = draw_agent_id(TEAM, [2], 8, prefix="oldp", exclude_ids={lead_cur})
    old_rejoin = draw_agent_id(TEAM, [3], 8, prefix="oldr", exclude_ids={lead_cur, old_pending})
    old_race = draw_agent_id(TEAM, [4], 8, prefix="oldc", exclude_ids={lead_cur, old_pending, old_rejoin})
    assert agent_partition(TEAM, old_pending, 8) == 2
    assert agent_partition(TEAM, old_rejoin, 8) == 3
    assert agent_partition(TEAM, old_race, 8) == 4

    js = _OrderedBindJetStream(
        batches_by_consumer={
            f"control~{lead_cur}": [],
            f"agent~{lead_cur}": [],
            f"control~{old_pending}": [],
            f"agent~{old_pending}": [],
            f"control~{old_rejoin}": [],
            f"agent~{old_rejoin}": [],
            f"control~{old_race}": [],
            f"agent~{old_race}": [],
        }
    )
    outbox = Protocol1DurableOutbox(
        outbox_repo, js, owner_scope=f"host:{TEAM}:lead", identity_provider=lambda: lead_id, clock=clock
    )
    logger_name = "test.gone_drain.pending"
    bridge = AgentProtocol1WorkBridge(
        team_id=TEAM,
        agent_id=lead_cur,
        outbox=outbox,
        replay_ledger=replay_ledger,
        identity_provider=lambda: lead_id,
        on_task_request=AsyncMock(),
        gone_agent_ids=(old_pending,),
        drain_poll_interval=0.01,
        drain_quiescence_seconds=0.0,
        owns_outbox_drainer=False,
        clock=clock,
        logger=logging.getLogger(logger_name),
    )

    # 1. Tracker not ready yet -> old_pending waits cleanly without touching JetStream.
    tracker = SimpleNamespace(
        ready=asyncio.Event(),
        owned_by_host=frozenset(),
        released_by_host={},
        rejected_partitions=frozenset(),
    )
    fake_host = SimpleNamespace(
        live=lead_live,
        identity=lead_id,
        nc=SimpleNamespace(jetstream=lambda: js),
        credentials_issued=True,
        credential_partitions=frozenset(),
    )
    stop = asyncio.Event()
    with caplog.at_level(logging.WARNING, logger=logger_name):
        run_task = asyncio.create_task(bridge.run(fake_host, stop, partition_tracker_provider=lambda: tracker))
        await asyncio.sleep(0.05)
        assert not any(old_pending in name for name in js.bind_order)
        assert old_pending in bridge.active_gone_agent_drains()

        # Tracker becomes ready and owns partition 2, but credential renewal has not granted partition 2 yet -> still pending!
        tracker.owned_by_host = frozenset({2, 3, 4})
        tracker.ready.set()
        bridge.notify_credential_partitions_changed()
        await asyncio.sleep(0.05)
        assert not any(old_pending in name for name in js.bind_order)
        assert old_pending in bridge.active_gone_agent_drains()

        # Credential grants partition 2 -> drains immediately!
        fake_host.credential_partitions = frozenset({2})
        bridge.notify_credential_partitions_changed(fake_host.credential_partitions)
        for _ in range(100):
            if old_pending in bridge._completed_gone_drains:
                break
            await asyncio.sleep(0.01)
        assert old_pending in bridge._completed_gone_drains
        assert any(old_pending in name for name in js.bind_order)

        # 2. Temporary credential wipe during rejoin: stops active JetStream drain, waits in pending, resumes on re-grant.
        rejoin_calls = 0
        rejoin_entered = asyncio.Event()
        rejoin_release_first = asyncio.Event()
        orig_drain = bridge.drain_gone_agent_consumers

        async def _controlled_drain(aid: str, **kwargs: Any) -> bool:
            nonlocal rejoin_calls
            if aid == old_rejoin:
                rejoin_calls += 1
                if rejoin_calls == 1:
                    rejoin_entered.set()
                    drain_stop: asyncio.Event = kwargs["stop"]
                    await drain_stop.wait()
                    rejoin_release_first.set()
                    return False
                return True
            if aid == old_race:
                # C06(iv): Trigger stop_gone_agent_drains_for_partitions right as drain completes cleanly!
                handle = bridge._gone_drain_handles[old_race]
                handle.stop_reason = "deferred"
                handle.drain_stop.set()
                return True
            return await orig_drain(aid, **kwargs)

        bridge.drain_gone_agent_consumers = _controlled_drain  # type: ignore[method-assign]
        fake_host.credential_partitions = frozenset({2, 3})
        # Cross-thread call from worker thread for old_rejoin!
        await asyncio.to_thread(bridge.request_gone_agent_drains, (old_rejoin,))
        await asyncio.wait_for(rejoin_entered.wait(), timeout=2.0)

        # Simulate rejoin clearing credential_partitions while owned_by_host still owns partition 3.
        fake_host.credential_partitions = frozenset()
        bridge.notify_credential_partitions_changed(frozenset())
        await asyncio.wait_for(rejoin_release_first.wait(), timeout=2.0)
        await asyncio.sleep(0.03)
        assert old_rejoin not in bridge._deferred_unowned_gone_drains
        assert old_rejoin in bridge.active_gone_agent_drains()
        assert "event=agent_gone_lead_drain_skipped_unowned_partition" not in caplog.text

        # Re-grant partition 3 -> resumes and finishes cleanly!
        fake_host.credential_partitions = frozenset({2, 3})
        bridge.notify_credential_partitions_changed(fake_host.credential_partitions)
        for _ in range(100):
            if old_rejoin in bridge._completed_gone_drains:
                break
            await asyncio.sleep(0.01)
        assert old_rejoin in bridge._completed_gone_drains
        assert rejoin_calls == 2

        # 3. C06(iv): Drain completing cleanly at the same moment as a stop ends up completed, NOT deferred!
        fake_host.credential_partitions = frozenset({2, 3, 4})
        bridge.request_gone_agent_drains((old_race,))
        for _ in range(100):
            if old_race in bridge._completed_gone_drains:
                break
            await asyncio.sleep(0.01)
        assert old_race in bridge._completed_gone_drains
        assert old_race not in bridge._deferred_unowned_gone_drains
        assert await bridge.stop_gone_agent_drains_for_partitions({4}) == ()
        assert old_race not in bridge._deferred_unowned_gone_drains

        stop.set()
        await asyncio.wait_for(run_task, timeout=2.0)

    # 4. Shared / non-enforced host (credentials_issued=False) drains immediately even with empty credential_partitions.
    shared_old = draw_agent_id(TEAM, [6], 8, prefix="oldsh")
    shared_js = _OrderedBindJetStream(
        batches_by_consumer={
            f"control~{lead_cur}": [],
            f"agent~{lead_cur}": [],
            f"control~{shared_old}": [],
            f"agent~{shared_old}": [],
        }
    )
    shared_bridge = AgentProtocol1WorkBridge(
        team_id=TEAM,
        agent_id=lead_cur,
        outbox=outbox,
        replay_ledger=replay_ledger,
        identity_provider=lambda: lead_id,
        on_task_request=AsyncMock(),
        gone_agent_ids=(shared_old,),
        drain_poll_interval=0.01,
        drain_quiescence_seconds=0.0,
        owns_outbox_drainer=False,
        clock=clock,
    )
    shared_host = SimpleNamespace(
        live=lead_live,
        identity=lead_id,
        nc=SimpleNamespace(jetstream=lambda: shared_js),
        credentials_issued=False,
        credential_partitions=frozenset(),
    )
    shared_stop = asyncio.Event()
    shared_task = asyncio.create_task(
        shared_bridge.run(shared_host, shared_stop, partition_tracker_provider=lambda: tracker)
    )
    for _ in range(100):
        if shared_old in shared_bridge._completed_gone_drains:
            break
        await asyncio.sleep(0.01)
    assert shared_old in shared_bridge._completed_gone_drains
    assert any(shared_old in name for name in shared_js.bind_order)
    shared_stop.set()
    await asyncio.wait_for(shared_task, timeout=2.0)


@pytest.mark.asyncio
async def test_gone_lead_drain_stop_timeout_still_defers_and_backoff_ignores_unrelated_partition_churn(
    tmp_path: Path,
) -> None:
    """C08 & C09: a timed-out stop shields unsubscribe, defers the gone lead for pruning/resumption,
    and retry backoff is not bypassed by unrelated partition-change notifications."""

    from unittest.mock import AsyncMock
    from custom_messages.wire.partitions import agent_partition
    from custom_transport.protocol1.host_partitions import draw_agent_id

    clock = _FakeClock()
    _trust, _gw_id, lead_id, _nc, _gw_live, lead_live = _build_trust_and_hosts(tmp_path, clock, partition_count=8)
    settings = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "c08_c09.db")))
    outbox_repo = Protocol1DurableOutboxRepository(settings)
    replay_ledger = Protocol1ReplayLedger(settings, receiver_scope=f"lead:{TEAM}")

    lead_cur = draw_agent_id(TEAM, [1], 8, prefix="lead")
    old_slow_stop = draw_agent_id(TEAM, [2], 8, prefix="oldslow", exclude_ids={lead_cur})
    old_backoff = draw_agent_id(TEAM, [3], 8, prefix="oldbo", exclude_ids={lead_cur, old_slow_stop})
    old_backoff_lost = draw_agent_id(
        TEAM, [4], 8, prefix="oldbl", exclude_ids={lead_cur, old_slow_stop, old_backoff}
    )
    assert agent_partition(TEAM, old_slow_stop, 8) == 2
    assert agent_partition(TEAM, old_backoff, 8) == 3
    assert agent_partition(TEAM, old_backoff_lost, 8) == 4

    js = _OrderedBindJetStream(
        batches_by_consumer={
            f"control~{lead_cur}": [],
            f"agent~{lead_cur}": [],
            f"control~{old_slow_stop}": [],
            f"agent~{old_slow_stop}": [],
            f"control~{old_backoff}": [],
            f"agent~{old_backoff}": [],
            f"control~{old_backoff_lost}": [],
            f"agent~{old_backoff_lost}": [],
        }
    )
    outbox = Protocol1DurableOutbox(
        outbox_repo, js, owner_scope=f"host:{TEAM}:lead", identity_provider=lambda: lead_id, clock=clock
    )
    bridge = AgentProtocol1WorkBridge(
        team_id=TEAM,
        agent_id=lead_cur,
        outbox=outbox,
        replay_ledger=replay_ledger,
        identity_provider=lambda: lead_id,
        on_task_request=AsyncMock(),
        gone_agent_ids=(),
        drain_poll_interval=0.01,
        drain_quiescence_seconds=0.0,
        drain_retry_backoff_seconds=(0.25, 0.25),
        owns_outbox_drainer=False,
        clock=clock,
    )

    ready_ev = asyncio.Event()
    ready_ev.set()
    tracker = SimpleNamespace(
        ready=ready_ev,
        owned_by_host=frozenset({1, 2, 3, 4}),
        released_by_host={},
        rejected_partitions=frozenset(),
    )
    fake_host = SimpleNamespace(
        live=lead_live,
        identity=lead_id,
        nc=SimpleNamespace(jetstream=lambda: js),
        credentials_issued=True,
        credential_partitions=frozenset({1, 2, 3, 4}),
    )

    # C08 & C11: slow unsubscribe outlives wait_for timeout -> shielded drain finishes winding down cleanly,
    # defers old_slow_stop, and if re-granted DURING unsubscribe (C11), resumes immediately on unwind!
    slow_entered = asyncio.Event()
    slow_unsub_done = asyncio.Event()
    slow_cancelled = False
    slow_calls = 0
    backoff_calls = 0
    backoff_first_failed = asyncio.Event()
    backoff_lost_calls = 0
    backoff_lost_first_failed = asyncio.Event()

    async def _custom_drain(aid: str, **kwargs: Any) -> bool:
        nonlocal slow_cancelled, slow_calls, backoff_calls, backoff_lost_calls
        if aid == old_slow_stop:
            slow_calls += 1
            if slow_calls in (1, 2):
                slow_entered.set()
                drain_stop: asyncio.Event = kwargs["stop"]
                try:
                    await drain_stop.wait()
                    await asyncio.sleep(0.08)
                except asyncio.CancelledError:
                    slow_cancelled = True
                    raise
                finally:
                    slow_unsub_done.set()
                return False
            return True
        if aid == old_backoff:
            backoff_calls += 1
            if backoff_calls == 1:
                backoff_first_failed.set()
                raise RuntimeError("transient JetStream outage")
            return True
        if aid == old_backoff_lost:
            backoff_lost_calls += 1
            if backoff_lost_calls == 1:
                backoff_lost_first_failed.set()
                raise RuntimeError("transient JetStream outage before partition loss")
            return True
        return True

    bridge.drain_gone_agent_consumers = _custom_drain  # type: ignore[method-assign]

    stop = asyncio.Event()
    run_task = asyncio.create_task(bridge.run(fake_host, stop, partition_tracker_provider=lambda: tracker))
    for _ in range(50):
        if bridge._active_drain_ctx is not None:
            break
        await asyncio.sleep(0.01)

    bridge.request_gone_agent_drains((old_slow_stop,))
    await asyncio.wait_for(slow_entered.wait(), timeout=2.0)

    # Handover releases partition 2 with a stop timeout shorter than the 80ms unsubscribe!
    tracker.owned_by_host = frozenset({1, 3, 4})
    tracker.released_by_host = {2: SimpleNamespace(partition=2)}
    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(bridge.stop_gone_agent_drains_for_partitions({2}), timeout=0.02)

    await asyncio.wait_for(slow_unsub_done.wait(), timeout=2.0)
    await asyncio.sleep(0.02)
    assert slow_cancelled is False
    assert old_slow_stop in bridge._deferred_unowned_gone_drains
    assert old_slow_stop not in bridge.active_gone_agent_drains()

    # Re-acquiring partition 2 resumes old_slow_stop; on attempt 2, test C11: a re-grant arriving
    # WHILE a timed-out shielded drain is still unsubscribing resumes immediately on unwind!
    slow_entered.clear()
    slow_unsub_done.clear()
    tracker.released_by_host = {}
    tracker.owned_by_host = frozenset({1, 2, 3, 4})
    fake_host.credential_partitions = frozenset({1, 2, 3, 4})
    bridge.notify_credential_partitions_changed(fake_host.credential_partitions)
    await asyncio.wait_for(slow_entered.wait(), timeout=2.0)

    tracker.owned_by_host = frozenset({1, 3, 4})
    tracker.released_by_host = {2: SimpleNamespace(partition=2)}
    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(bridge.stop_gone_agent_drains_for_partitions({2}), timeout=0.02)

    # Re-grant partition 2 BEFORE slow_unsub_done fires (while handle is still in _started_gone_drains).
    tracker.released_by_host = {}
    tracker.owned_by_host = frozenset({1, 2, 3, 4})
    fake_host.credential_partitions = frozenset({1, 2, 3, 4})
    bridge.notify_credential_partitions_changed(fake_host.credential_partitions)

    await asyncio.wait_for(slow_unsub_done.wait(), timeout=2.0)
    for _ in range(100):
        if old_slow_stop in bridge._completed_gone_drains:
            break
        await asyncio.sleep(0.01)
    assert old_slow_stop in bridge._completed_gone_drains
    assert old_slow_stop not in bridge._deferred_unowned_gone_drains
    assert slow_calls == 3

    # C09: unrelated partition-change notifications during backoff sleep do NOT bypass retry backoff!
    bridge.request_gone_agent_drains((old_backoff,))
    await asyncio.wait_for(backoff_first_failed.wait(), timeout=2.0)
    for _ in range(5):
        bridge.notify_credential_partitions_changed(fake_host.credential_partitions)
        await asyncio.sleep(0.015)
    assert backoff_calls == 1, "Unrelated partition notifications must not bypass retry backoff"

    for _ in range(100):
        if old_backoff in bridge._completed_gone_drains:
            break
        await asyncio.sleep(0.01)
    assert old_backoff in bridge._completed_gone_drains
    assert backoff_calls == 2

    # C12: losing partition ownership during retry backoff wakes in_backoff promptly, defers without
    # retrying JetStream, and resumes once partition 4 is re-granted!
    bridge.request_gone_agent_drains((old_backoff_lost,))
    await asyncio.wait_for(backoff_lost_first_failed.wait(), timeout=2.0)
    await asyncio.sleep(0.01)
    tracker.owned_by_host = frozenset({1, 2, 3})
    fake_host.credential_partitions = frozenset({1, 2, 3})
    bridge.notify_credential_partitions_changed(fake_host.credential_partitions)
    for _ in range(15):
        if old_backoff_lost in bridge._deferred_unowned_gone_drains:
            break
        await asyncio.sleep(0.01)
    assert old_backoff_lost in bridge._deferred_unowned_gone_drains
    assert old_backoff_lost not in bridge.active_gone_agent_drains()
    assert backoff_lost_calls == 1

    tracker.owned_by_host = frozenset({1, 2, 3, 4})
    fake_host.credential_partitions = frozenset({1, 2, 3, 4})
    bridge.notify_credential_partitions_changed(fake_host.credential_partitions)
    for _ in range(100):
        if old_backoff_lost in bridge._completed_gone_drains:
            break
        await asyncio.sleep(0.01)
    assert old_backoff_lost in bridge._completed_gone_drains
    assert backoff_lost_calls == 2

    stop.set()
    await asyncio.wait_for(run_task, timeout=2.0)


@pytest.mark.asyncio
async def test_f1_drain_gone_agent_consumers_partial_bind_failure_unsubscribes_sibling(
    tmp_path: Path,
) -> None:
    """F1: If one consumer in drain_gone_agent_consumers fails to bind, the already-bound sibling
    receiver is stopped and unsubscribed cleanly before drain_gone_agent_consumers raises."""

    from unittest.mock import AsyncMock
    from custom_transport.protocol1.host_partitions import draw_agent_id

    clock = _FakeClock()
    _trust, _gw_id, lead_id, _nc, _gw_live, lead_live = _build_trust_and_hosts(tmp_path, clock, partition_count=8)
    settings = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "f1.db")))
    outbox_repo = Protocol1DurableOutboxRepository(settings)
    replay_ledger = Protocol1ReplayLedger(settings, receiver_scope=f"lead:{TEAM}")

    lead_cur = draw_agent_id(TEAM, [1], 8, prefix="lead")
    old_partial = draw_agent_id(TEAM, [1], 8, prefix="oldf1", exclude_ids={lead_cur})
    control_bound = asyncio.Event()

    class _PartialBindFailJetStream(_OrderedBindJetStream):
        async def pull_subscribe_bind(
            self,
            consumer: Optional[str] = None,
            stream: Optional[str] = None,
            *,
            durable: Optional[str] = None,
            **kwargs: Any,
        ) -> Any:
            name = durable or consumer or ""
            if name == f"agent~{old_partial}":
                await asyncio.wait_for(control_bound.wait(), timeout=2.0)
                raise RuntimeError("transient inbox bind failure")
            sub = await super().pull_subscribe_bind(consumer=consumer, stream=stream, durable=durable, **kwargs)
            if name == f"control~{old_partial}":
                control_bound.set()
            return sub

    js = _PartialBindFailJetStream(
        batches_by_consumer={
            f"control~{old_partial}": [],
            f"agent~{old_partial}": [],
        }
    )
    outbox = Protocol1DurableOutbox(
        outbox_repo, js, owner_scope=f"host:{TEAM}:lead", identity_provider=lambda: lead_id, clock=clock
    )
    bridge = AgentProtocol1WorkBridge(
        team_id=TEAM,
        agent_id=lead_cur,
        outbox=outbox,
        replay_ledger=replay_ledger,
        identity_provider=lambda: lead_id,
        on_task_request=AsyncMock(),
        drain_poll_interval=0.01,
        drain_quiescence_seconds=30.0,
        owns_outbox_drainer=False,
        clock=clock,
    )

    with pytest.raises(RuntimeError, match="transient inbox bind failure"):
        await asyncio.wait_for(
            bridge.drain_gone_agent_consumers(
                old_partial,
                js=js,
                live=lead_live,
                dead_letter_setter=DeadLetterSetter(lead_live),
                installation=INSTALLATION,
                runtime_id=lead_id.runtime,
                partition_count=8,
                poll_interval=0.01,
                quiescence_seconds=30.0,
            ),
            timeout=2.0,
        )

    assert f"control~{old_partial}" in js.unsubscribed_consumers


@pytest.mark.asyncio
async def test_f2_run_gone_agent_drain_unexpected_false_retries_with_backoff_and_respects_handover(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """F2: Unexpected drained=False with stop unset, not closing, and stop_reason=None logs a warning
    and retries through bounded backoff (and still defers promptly on partition loss) instead of exiting silently."""

    import logging
    from unittest.mock import AsyncMock
    from custom_transport.protocol1.host_partitions import draw_agent_id

    clock = _FakeClock()
    _trust, _gw_id, lead_id, _nc, _gw_live, lead_live = _build_trust_and_hosts(tmp_path, clock, partition_count=8)
    settings = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "f2.db")))
    outbox_repo = Protocol1DurableOutboxRepository(settings)
    replay_ledger = Protocol1ReplayLedger(settings, receiver_scope=f"lead:{TEAM}")

    lead_cur = draw_agent_id(TEAM, [1], 8, prefix="lead")
    old_retry = draw_agent_id(TEAM, [1], 8, prefix="oldf2a", exclude_ids={lead_cur})
    old_defer = draw_agent_id(TEAM, [2], 8, prefix="oldf2b", exclude_ids={lead_cur, old_retry})

    js = _OrderedBindJetStream(
        batches_by_consumer={
            f"control~{lead_cur}": [],
            f"agent~{lead_cur}": [],
        }
    )
    outbox = Protocol1DurableOutbox(
        outbox_repo, js, owner_scope=f"host:{TEAM}:lead", identity_provider=lambda: lead_id, clock=clock
    )
    logger_name = "test.gone_drain.f2"
    bridge = AgentProtocol1WorkBridge(
        team_id=TEAM,
        agent_id=lead_cur,
        outbox=outbox,
        replay_ledger=replay_ledger,
        identity_provider=lambda: lead_id,
        on_task_request=AsyncMock(),
        drain_poll_interval=0.01,
        drain_quiescence_seconds=0.0,
        drain_retry_backoff_seconds=(0.03, 0.25),
        owns_outbox_drainer=False,
        clock=clock,
        logger=logging.getLogger(logger_name),
    )

    ready_ev = asyncio.Event()
    ready_ev.set()
    tracker = SimpleNamespace(
        ready=ready_ev,
        owned_by_host=frozenset({1, 2}),
        released_by_host={},
        rejected_partitions=frozenset(),
    )
    fake_host = SimpleNamespace(
        live=lead_live,
        identity=lead_id,
        nc=SimpleNamespace(jetstream=lambda: js),
        credentials_issued=True,
        credential_partitions=frozenset({1, 2}),
    )

    calls: dict[str, int] = {old_retry: 0, old_defer: 0}
    defer_first_returned = asyncio.Event()

    async def _early_false_drain(aid: str, **_kwargs: Any) -> bool:
        calls[aid] += 1
        if aid == old_retry:
            return calls[aid] >= 2
        if aid == old_defer:
            if calls[aid] == 1:
                defer_first_returned.set()
                return False
            return True
        return True

    bridge.drain_gone_agent_consumers = _early_false_drain  # type: ignore[method-assign]

    stop = asyncio.Event()
    with caplog.at_level(logging.WARNING, logger=logger_name):
        run_task = asyncio.create_task(bridge.run(fake_host, stop, partition_tracker_provider=lambda: tracker))
        for _ in range(50):
            if bridge._active_drain_ctx is not None:
                break
            await asyncio.sleep(0.01)

        # 1. Unexpected False on attempt 1 logs WARNING and retries with backoff until attempt 2 completes.
        bridge.request_gone_agent_drains((old_retry,))
        for _ in range(100):
            if old_retry in bridge._completed_gone_drains:
                break
            await asyncio.sleep(0.01)
        assert old_retry in bridge._completed_gone_drains
        assert old_retry not in bridge.active_gone_agent_drains()
        assert calls[old_retry] == 2
        assert any(
            r.levelno == logging.WARNING
            and "event=agent_gone_lead_drain_failed" in r.getMessage()
            and f"old_agent_id={old_retry}" in r.getMessage()
            for r in caplog.records
        ), caplog.text

        # 2. Unexpected False followed by partition loss during backoff defers promptly without a 2nd attempt.
        bridge._drain_retry_backoff = (0.5, 0.5)
        bridge.request_gone_agent_drains((old_defer,))
        await asyncio.wait_for(defer_first_returned.wait(), timeout=2.0)
        await asyncio.sleep(0.01)
        tracker.owned_by_host = frozenset({1})
        fake_host.credential_partitions = frozenset({1})
        bridge.notify_credential_partitions_changed(fake_host.credential_partitions)
        for _ in range(50):
            if old_defer in bridge._deferred_unowned_gone_drains:
                break
            await asyncio.sleep(0.01)
        assert old_defer in bridge._deferred_unowned_gone_drains
        assert old_defer not in bridge.active_gone_agent_drains()
        assert calls[old_defer] == 1

        stop.set()
        await asyncio.wait_for(run_task, timeout=2.0)





