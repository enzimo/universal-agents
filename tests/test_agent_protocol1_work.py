"""Tests for agent-side protocol 1 durable work (decision 54, decision 92, C03 atomic admission, task.result)."""

from __future__ import annotations

import asyncio
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

import pytest
from nats.js.errors import NotFoundError

from assistant_gateway.protocol1_work import build_task_request_body
from custom_agents.agent_host import AgentProcessHost, _HostedAgent
from custom_agents.protocol1_work import (
    AgentProtocol1WorkBridge,
    DecodedProtocol1TaskRequest,
    build_task_result_body,
)
from custom_messages.contracts.replied_message_v1 import RepliedMessage
from custom_messages.contracts.task_v1 import Task, TaskAnswer
from custom_messages.enums import MessageMetaType, ProgressState, RequesterType
from custom_messages.wire.frame import HEADER_KIND, Receiver, verify_frame
from custom_messages.wire.partitions import arrival_subject
from custom_transport.protocol1.authority_tokens import root_task_token
from custom_transport.protocol1.dead_letters import DeadLetterSetter
from custom_transport.protocol1.delivery_refs import DeliveryRefs
from custom_transport.protocol1.durable_outbox import Protocol1DurableOutbox, sign_durable_frame
from custom_transport.protocol1.joining import HostProfile
from runtime_settings.instance_layout import InstanceLayout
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


class _DrainFakeSub:
    def __init__(self, batches: list[list[Any]]) -> None:
        self._batches = list(batches)
        self.unsubscribed = False

    async def fetch(self, batch: int = 10, timeout: float = 0.25) -> list[Any]:
        _ = (batch, timeout)
        if not self._batches:
            raise asyncio.TimeoutError()
        return self._batches.pop(0)

    async def unsubscribe(self) -> None:
        self.unsubscribed = True


class _OrderedBindJetStream(_BindOnlyFakeJetStream):
    def __init__(self, batches_by_consumer: Optional[dict[str, list[list[Any]]]] = None) -> None:
        super().__init__()
        self.batches_by_consumer = batches_by_consumer or {}
        self.bind_order: list[str] = []
        self.missing_consumers: set[str] = set()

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
        if name in self.batches_by_consumer:
            return _DrainFakeSub(self.batches_by_consumer[name])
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
    # Zero chat fields on agent side (A2).
    assert gw_ctx.session_key is None
    assert gw_ctx.channel_name is None
    assert gw_ctx.user_id is None
    assert gw_ctx.chat_id is None
    assert gw_ctx.thread_id is None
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
    assert control_rx._is_ready() is True
    assert inbox_rx._is_ready() is False
    ready_flag["ready"] = True
    assert inbox_rx._is_ready() is True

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
        clock=clock,
    )

    c_count, i_count = asyncio.run(
        bridge.drain_gone_agent_consumers(
            old_lead_id,
            js=js,
            live=lead_live,
            dead_letter_setter=DeadLetterSetter(lead_live),
            installation=INSTALLATION,
            runtime_id=lead_id.runtime,
            partition_count=8,
        )
    )
    assert (c_count, i_count) == (1, 2)
    assert js.bind_order == [f"control~{old_lead_id}", f"agent~{old_lead_id}"]
    assert events == ["control:delivery.refused", "inbox:task_recovered_1"]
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

    # Draining an already-deleted gone consumer returns (0, 0) cleanly.
    js.missing_consumers.update({"control~lead_deleted", "agent~lead_deleted"})
    assert asyncio.run(
        bridge.drain_gone_agent_consumers(
            "lead_deleted",
            js=js,
            live=lead_live,
            dead_letter_setter=DeadLetterSetter(lead_live),
            installation=INSTALLATION,
            runtime_id=lead_id.runtime,
            partition_count=8,
        )
    ) == (0, 0)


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
    assert delivered.msg_meta.gateway_context.session_key == "web:alice:rt"
    assert delivered.msg_meta.gateway_context.original_message_id == "orig_rt_1"
    assert delivered.msg_meta.requester_type == RequesterType.USER_REQUESTER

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
        async def run(self, host: Any, stop: asyncio.Event) -> None:
            _ = host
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
