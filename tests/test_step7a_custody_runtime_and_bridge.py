"""Checkpoint 4b tests: Protocol1CustodyCoordinator, requester holder checks, and AgentProtocol1WorkBridge delegation."""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

import pytest

from custom_agents.delegated_work_runtime import (
    delegated_tasks,
    record_publication,
    register_expired_delegation_hook,
)
from custom_agents.pool_intake import register_pool_ready_hook
from custom_agents.task_message_runtime import register_pool_root_finalizer_hook
from custom_agents.worker_handback_runtime import register_confirmation_timeout_handback_hook
from custom_agents.protocol1_custody_runtime import (
    CONFIRMATION_TIMEOUT_REASON,
    Protocol1CustodyCoordinator,
    verify_report_or_question_holder,
    verify_requester_task_claimed,
    verify_requester_task_handback,
    verify_requester_task_result_holder,
)
from custom_agents.protocol1_delegation import (
    DecodedAgentTaskQuestion,
    DecodedDelegatedTaskResult,
    DecodedTaskClaimed,
    DecodedTaskHandback,
    DecodedTaskProgress,
    DecodedTaskReport,
    build_delegated_task_request_body,
    decode_custody_confirmed,
    decode_custody_moved,
)
from custom_agents.protocol1_work import (
    AgentProtocol1WorkBridge,
    DecodedProtocol1TaskRequest,
    create_agent_protocol1_work_bridge,
    handle_agent_outbox_expired,
)
from custom_agents.task_manager import TaskManager, admit_task_with_replay
from custom_messages.contracts.credentials_v1 import SecureCredentialCollectionRequest
from custom_messages.contracts.redispatch_v1 import DispatchedActionNoteV1, TaskRedispatchNoticeV1
from custom_messages.contracts.routing_v1 import ManagerEscalationContext, MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import (
    AfterActionReport,
    Task,
    TaskAnswer,
)
from custom_messages.enums import MessageMetaType, ProgressState
from custom_messages.wire.encoding import format_timestamp
from custom_messages.wire.frame import Receiver, verify_frame
from custom_messages.wire.refusals import FrameRefused
from custom_messages.wire.trust import TrustStore, sign_state
from custom_transport.protocol1.authority_tokens import root_task_token
from custom_transport.protocol1.blobs import sha256_unpadded
from protocol1_durable.durable_outbox import Protocol1DurableOutbox, sign_durable_frame
from protocol1_durable.durable_receiver import (
    DeferDelivery,
    DeliveryRefused,
    DurableDelivery,
)
from custom_transport.protocol1.identity import HostIdentity
from custom_transport.protocol1.live import LiveHost
from unittest.mock import AsyncMock

from storage.config import SqliteStorageSettings, StorageSettings
from storage.delegated_task_repository import (
    DELEGATED_FAILED,
    DELEGATED_QUEUED,
    DELEGATED_RUNNING,
    DelegatedTaskRepository,
)
from storage.protocol1_durable_repository import (
    DurableOutboxEntry,
    Protocol1DurableOutboxRepository,
)
from storage.protocol1_replay_ledger import Protocol1ReplayLedger, ReplayAdmission, ReplayStatus
from storage.team_custody_repository import STATE_HANDED_BACK, NewTaskCustodyRequest, TeamCustodyRepository
from tests.message_contract_support import NOW as FIXTURE_NOW
from tests.test_protocol1_durable_receiver import (
    INSTALLATION,
    TEAM,
    _build_trust_and_hosts,
    _FakeClock,
    example_identity,
)
from custom_messages.wire.kinds import PROTOCOL

register_expired_delegation_hook()
register_pool_ready_hook()
register_pool_root_finalizer_hook()
register_confirmation_timeout_handback_hook()

NOW = FIXTURE_NOW


class _FakeJetStream:
    def __init__(self) -> None:
        self.published: list[tuple[str, bytes, dict[str, str]]] = []

    async def publish(
        self,
        subject: str,
        payload: bytes,
        *,
        headers: Optional[dict[str, str]] = None,
        timeout: Optional[float] = None,
    ) -> Any:
        _ = timeout
        self.published.append((subject, bytes(payload), dict(headers or {})))
        return SimpleNamespace(stream="UA1_TEST", seq=len(self.published))


def _build_identities(tmp_path: Path, clock: _FakeClock) -> dict[str, Any]:
    trust, gw_id, lead_id, _, _, _ = _build_trust_and_hosts(tmp_path, clock)
    ts_id = example_identity("team-services-1", "test-services-key-1", 2)
    worker_id = example_identity("worker-host-1", "test-worker-key-1", 3)
    worker_agent_type = next(iter(sorted(worker_id.certificate.agent_types)))
    worker_session = sign_state(
        {
            "record": "agent_session",
            "protocol": PROTOCOL,
            "key": f"session.{INSTALLATION}.{TEAM}.s-worker-1",
            "writer": {
                "type": "host",
                "installation": INSTALLATION,
                "runtime": ts_id.certificate.runtime,
                "membership_epoch": ts_id.certificate.membership_epoch,
                "key_id": ts_id.keys.key_id,
            },
            "sequence": 1,
            "issued_at": format_timestamp(clock.now),
            "expires_at": format_timestamp(clock.now + timedelta(days=7)),
            "body": {
                "session": "s-worker-1",
                "installation": INSTALLATION,
                "team": TEAM,
                "agent": "worker_1",
                "agent_type": worker_agent_type,
                "agent_role": "worker",
                "runtime": worker_id.certificate.runtime,
                "placement_revision": 1,
                "started_at": format_timestamp(clock.now),
                "ends_at": format_timestamp(clock.now + timedelta(days=7)),
            },
        },
        ts_id.keys.application_key,
    )
    trust.add(json.dumps(worker_session, separators=(",", ":")).encode("utf-8"), now=clock.now)
    worker_id = worker_id.with_session("worker_1", "s-worker-1")
    lead_agent = next(iter(sorted(lead_id.sessions)))
    return {
        "trust": trust,
        "gw": gw_id,
        "ts": ts_id,
        "lead": lead_id,
        "lead_agent": lead_agent,
        "worker": worker_id,
        "worker_agent_type": worker_agent_type,
    }


def _make_delivery(
    trust: TrustStore,
    signed: Any,
    *,
    receiver: Receiver,
    receiver_scope: str,
    now: datetime,
) -> DurableDelivery:
    raw_bytes = (
        signed.frame_bytes
        if hasattr(signed, "frame_bytes")
        else signed.frame_text.encode("utf-8")
    )
    verified = verify_frame(
        raw_bytes,
        arrived_on=signed.subject,
        receiver=receiver,
        trust=trust,
        now=now,
        replay=lambda _k: None,
        stored_at=now,
        headers=signed.headers,
    )
    admission = ReplayAdmission.from_verified(receiver_scope, verified, now=now)
    return DurableDelivery(
        verified=verified,
        admission=admission,
        message=SimpleNamespace(data=raw_bytes, subject=signed.subject, headers=signed.headers),
        stored_at=now,
        arrived_on=signed.subject,
    )


@pytest.mark.asyncio
async def test_pool_delegation_decision43_and_custody_confirmed_handshake(tmp_path: Path) -> None:
    """Decision 43 pool primary has no authority; copy has authority; custody.confirmed unlocks first turn."""

    clock = _FakeClock(NOW)
    env = _build_identities(tmp_path / "trust", clock)
    trust: TrustStore = env["trust"]
    gw_id: HostIdentity = env["gw"]
    ts_id: HostIdentity = env["ts"]
    lead_id: HostIdentity = env["lead"]
    lead_agent: str = env["lead_agent"]
    worker_id: HostIdentity = env["worker"]
    worker_type: str = env["worker_agent_type"]

    db_path = tmp_path / "pool_handshake.db"
    storage = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(db_path)))
    outbox_repo = Protocol1DurableOutboxRepository(storage)
    lead_js = _FakeJetStream()
    worker_js = _FakeJetStream()

    lead_bridge = create_agent_protocol1_work_bridge(
        team_id=TEAM,
        agent_id=lead_agent,
        agent_role="lead",
        outbox_repository=outbox_repo,
        replay_ledger=Protocol1ReplayLedger(storage, receiver_scope=f"lead:{TEAM}"),
        js=lead_js,
        owner_scope=f"host:{TEAM}:lead-host-1",
        identity_provider=lambda: lead_id,
        on_task_request=lambda _d, _a: asyncio.sleep(0, result=ReplayStatus.NEW),
        clock=clock,
    )

    root_auth = root_task_token(
        gw_id,
        team=TEAM,
        person_ref="p-alice11111111111111111",
        root_task_id="task_root_4b",
        request_id="req_root_4b",
        issued=clock.now,
    )
    subtask = Task(
        task_id="sub_pool_4b",
        parent_task_id="task_root_4b",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Summarize recent benchmarks.",
    )
    pub = await lead_bridge.send_delegated_task_request(
        task=subtask,
        target_kind="pool",
        target_id=worker_type,
        root_task_id="task_root_4b",
        authority=root_auth,
        conversation_id="conv_4b",
    )
    assert pub.published is True
    assert len(lead_js.published) == 2  # copy-first to work.team, then primary to work.pool.<type>
    copy_subj, copy_bytes, copy_headers = lead_js.published[0]
    prim_subj, prim_bytes, prim_headers = lead_js.published[1]
    assert ".work.team" in copy_subj
    assert f".work.pool.{worker_type}" in prim_subj
    copy_json = json.loads(copy_bytes.decode("utf-8"))
    prim_json = json.loads(prim_bytes.decode("utf-8"))
    # Decision 43 invariant: pool primary has NO authority; copy HAS authority!
    assert "authority" not in prim_json
    assert copy_json["authority"]["bound_to"]["id"] == "task_root_4b"
    assert prim_json["body"]["target"] == {"kind": "pool", "id": worker_type}

    # Worker admits pool task with protocol1_custody=True, awaiting_custody=True.
    worker_tm = TaskManager(storage_settings=storage)
    worker_tm.set_owner_identity("worker_1", "Worker 1", TEAM, worker_type)
    worker_scope = f"agent:{TEAM}:worker_1"
    worker_replay = Protocol1ReplayLedger(storage, receiver_scope=worker_scope)
    confirmed_events: list[str] = []
    handback_events: list[tuple[str, str, str]] = []
    worker_bridge_holder: list[Any] = []

    async def _on_timeout_handback(task_id: str, reply_target: str, reply_id: str) -> None:
        handback_events.append((task_id, reply_target, reply_id))
        await worker_bridge_holder[0].send_task_handback(
            task_id=task_id,
            disposition="not_started",
            reason=CONFIRMATION_TIMEOUT_REASON,
            reply_target=reply_target,
            reply_id=reply_id,
            custody_token=None,
        )

    coordinator = Protocol1CustodyCoordinator(
        agent_id="worker_1",
        task_manager=worker_tm,
        on_timeout_handback=_on_timeout_handback,
        on_confirmed=confirmed_events.append,
        ack_wait_seconds=30.0,
        clock=clock,
    )

    async def _admit_worker_task(
        decoded: DecodedProtocol1TaskRequest,
        admission: ReplayAdmission,
    ) -> ReplayStatus:
        assert decoded.from_pool is True
        task_req = decoded.envelope.msg_content
        assert isinstance(task_req, Task)
        _, status = admit_task_with_replay(
            worker_tm,
            task_req,
            decoded.envelope.msg_header,
            decoded.envelope.msg_meta,
            owner_person_id=decoded.canonical_user_id,
            replay_admission=admission,
            protocol1_custody=True,
            protocol1_root_task_id=decoded.root_task_id,
            protocol1_origin=decoded.origin,
            awaiting_custody=True,
            awaiting_custody_since=format_timestamp(clock.now),
        )
        return status

    worker_bridge = create_agent_protocol1_work_bridge(
        team_id=TEAM,
        agent_id="worker_1",
        agent_role="worker",
        pool_agent_type=worker_type,
        pool_ready=lambda: True,
        custody_coordinator=coordinator,
        outbox_repository=outbox_repo,
        replay_ledger=worker_replay,
        js=worker_js,
        owner_scope=f"host:{TEAM}:worker-host-1",
        identity_provider=lambda: worker_id,
        on_task_request=_admit_worker_task,
        person_resolver=lambda pref: "usr_alice" if pref == "p-alice11111111111111111" else None,
        team_lead_id_provider=lambda: lead_agent,
        clock=clock,
    )
    worker_bridge_holder.append(worker_bridge)

    # Verify build_pool_receiver creates the right consumer spec and receiver.
    live_worker = LiveHost(
        nc=None,
        identity=worker_id,
        trust=trust,
        clock=clock,
    )
    pool_rx = worker_bridge.build_pool_receiver(
        js=worker_js,
        live=live_worker,
        dead_letter_setter=SimpleNamespace(),
        installation=INSTALLATION,
        runtime_id=worker_id.runtime,
    )
    assert pool_rx is not None
    assert pool_rx.spec.stream == f"UA1_POOL_WORK_{TEAM}"
    assert pool_rx.spec.consumer == f"pool~{TEAM}~{worker_type}"

    # Deliver pool primary frame to worker_bridge.handle_pool_delivery.
    pool_delivery = _make_delivery(
        trust,
        SimpleNamespace(frame_text=prim_bytes.decode("utf-8"), subject=prim_subj, headers=prim_headers),
        receiver=Receiver(INSTALLATION, TEAM, "pool", worker_type, worker_id.runtime, agent_role="worker"),
        receiver_scope=worker_scope,
        now=clock.now,
    )
    assert await worker_bridge.handle_pool_delivery(pool_delivery) is ReplayStatus.NEW
    # First model turn is gated while awaiting custody, and task.claimed was published copy-first + primary.
    assert worker_tm.get_next_task_to_process() is None
    assert coordinator.active_timer_count == 1
    assert len(worker_js.published) == 2
    assert ".work.team" in worker_js.published[0][0]
    assert f".work.control.{lead_agent}" in worker_js.published[1][0]
    claimed_body = json.loads(worker_js.published[1][1].decode("utf-8"))["body"]
    assert claimed_body["task_id"] == "sub_pool_4b"
    assert claimed_body["parent_task_id"] == "task_root_4b"

    # Reject wrong custody_window kind for connected host (intermittent window).
    bad_win_signed = sign_durable_frame(
        identity=ts_id,
        kind="custody.confirmed",
        team=TEAM,
        body={
            "task_id": "sub_pool_4b",
            "custody_token": 1,
            "sequence": 1,
            "reason": "claimed",
            "custody_window": {
                "renewed_by": "reconnection",
                "ends_at": format_timestamp(clock.now + timedelta(minutes=5)),
            },
        },
        audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "worker_1"},
        authority=root_auth,
        issued_at=clock.now,
    )
    bad_win_delivery = _make_delivery(
        trust,
        bad_win_signed,
        receiver=Receiver(INSTALLATION, TEAM, "agent", "worker_1", worker_id.runtime, agent_role="worker"),
        receiver_scope=worker_scope,
        now=clock.now,
    )
    with pytest.raises(FrameRefused) as win_exc:
        await worker_bridge.handle_control_delivery(bad_win_delivery)
    assert win_exc.value.code == "invalid_body"
    assert win_exc.value.known_at == "/body/custody_window"

    # Reject custody.confirmed missing authority for a non-system_work pool task.
    no_auth_signed = sign_durable_frame(
        identity=ts_id,
        kind="custody.confirmed",
        team=TEAM,
        body={
            "task_id": "sub_pool_4b",
            "custody_token": 1,
            "sequence": 1,
            "reason": "claimed",
            "custody_window": {"renewed_by": "host_record", "seconds": 300},
        },
        audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "worker_1"},
        issued_at=clock.now,
    )
    no_auth_delivery = _make_delivery(
        trust,
        no_auth_signed,
        receiver=Receiver(INSTALLATION, TEAM, "agent", "worker_1", worker_id.runtime, agent_role="worker"),
        receiver_scope=worker_scope,
        now=clock.now,
    )
    with pytest.raises(DeliveryRefused) as no_auth_exc:
        await worker_bridge.handle_control_delivery(no_auth_delivery)
    assert no_auth_exc.value.reason == "not_holder"

    # Valid custody.confirmed attaches Decision 43 authority & owner_person_id and unlocks model turn.
    ok_conf_signed = sign_durable_frame(
        identity=ts_id,
        kind="custody.confirmed",
        team=TEAM,
        body={
            "task_id": "sub_pool_4b",
            "custody_token": 1,
            "sequence": 1,
            "reason": "claimed",
            "custody_window": {"renewed_by": "host_record", "seconds": 300},
        },
        audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "worker_1"},
        authority=root_auth,
        issued_at=clock.now,
    )
    ok_conf_delivery = _make_delivery(
        trust,
        ok_conf_signed,
        receiver=Receiver(INSTALLATION, TEAM, "agent", "worker_1", worker_id.runtime, agent_role="worker"),
        receiver_scope=worker_scope,
        now=clock.now,
    )
    assert await worker_bridge.handle_control_delivery(ok_conf_delivery) is ReplayStatus.NEW
    assert confirmed_events == ["sub_pool_4b"]
    assert coordinator.active_timer_count == 0
    info = worker_tm.get_task_info("sub_pool_4b")
    assert info is not None
    assert info.awaiting_custody is False
    assert info.custody_token == 1
    assert info.owner_person_id == "usr_alice"
    assert info.meta.gateway_context is not None and info.meta.gateway_context.task_context is not None
    assert worker_tm.get_next_task_to_process() == "sub_pool_4b"
    assert handback_events == []
    await coordinator.close()


@pytest.mark.asyncio
async def test_early_custody_buffer_moved_drop_timeout_handback_and_startup_rearm(tmp_path: Path) -> None:
    """Early custody.confirmed/moved buffering, timeout not_started handback, and restart timer re-arm."""

    clock = _FakeClock(NOW)
    env = _build_identities(tmp_path / "trust", clock)
    trust: TrustStore = env["trust"]
    gw_id: HostIdentity = env["gw"]
    ts_id: HostIdentity = env["ts"]
    worker_id: HostIdentity = env["worker"]

    db_path = tmp_path / "early_and_timeout.db"
    storage = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(db_path)))
    outbox_repo = Protocol1DurableOutboxRepository(storage)
    worker_js = _FakeJetStream()
    worker_tm = TaskManager(storage_settings=storage)
    worker_tm.set_owner_identity("worker_1", "Worker 1", TEAM, "Researcher")
    worker_scope = f"agent:{TEAM}:worker_1"

    confirmed: list[str] = []
    dropped: list[tuple[str, str]] = []
    worker_bridge_holder: list[Any] = []

    async def _send_timeout_handback(task_id: str, reply_target: str, reply_id: str) -> None:
        await worker_bridge_holder[0].send_task_handback(
            task_id=task_id,
            disposition="not_started",
            reason=CONFIRMATION_TIMEOUT_REASON,
            reply_target=reply_target,
            reply_id=reply_id,
            custody_token=None,
        )

    coordinator = Protocol1CustodyCoordinator(
        agent_id="worker_1",
        task_manager=worker_tm,
        on_timeout_handback=_send_timeout_handback,
        on_confirmed=confirmed.append,
        on_dropped=lambda tid, reason: dropped.append((tid, reason)),
        ack_wait_seconds=0.04,
        clock=clock,
    )

    async def _admit(decoded: DecodedProtocol1TaskRequest, admission: ReplayAdmission) -> ReplayStatus:
        task_req = decoded.envelope.msg_content
        assert isinstance(task_req, Task)
        _, status = admit_task_with_replay(
            worker_tm,
            task_req,
            decoded.envelope.msg_header,
            decoded.envelope.msg_meta,
            owner_person_id=decoded.canonical_user_id,
            replay_admission=admission,
            protocol1_custody=True,
            protocol1_root_task_id=decoded.root_task_id,
            protocol1_origin=decoded.origin,
            awaiting_custody=True,
            awaiting_custody_since=format_timestamp(clock.now),
        )
        return status

    worker_bridge = create_agent_protocol1_work_bridge(
        team_id=TEAM,
        agent_id="worker_1",
        agent_role="worker",
        pool_agent_type="Researcher",
        custody_coordinator=coordinator,
        outbox_repository=outbox_repo,
        replay_ledger=Protocol1ReplayLedger(storage, receiver_scope=worker_scope),
        js=worker_js,
        owner_scope=f"host:{TEAM}:worker-host-1",
        identity_provider=lambda: worker_id,
        on_task_request=_admit,
        person_resolver=lambda _p: "usr_alice",
        team_lead_id_provider=lambda: "lead_1",
        clock=clock,
    )
    worker_bridge_holder.append(worker_bridge)

    root_auth = root_task_token(
        gw_id,
        team=TEAM,
        person_ref="p-alice11111111111111111",
        root_task_id="root_early",
        request_id="req_early",
        issued=clock.now,
    )

    # 1. Early custody.confirmed arrives BEFORE task.request admission.
    early_conf = sign_durable_frame(
        identity=ts_id,
        kind="custody.confirmed",
        team=TEAM,
        body={
            "task_id": "task_early_ok",
            "custody_token": 1,
            "sequence": 1,
            "reason": "claimed",
            "custody_window": {"renewed_by": "host_record", "seconds": 300},
        },
        audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "worker_1"},
        authority=root_auth,
        issued_at=clock.now,
    )
    early_conf_delivery = _make_delivery(
        trust,
        early_conf,
        receiver=Receiver(INSTALLATION, TEAM, "agent", "worker_1", worker_id.runtime, agent_role="worker"),
        receiver_scope=worker_scope,
        now=clock.now,
    )
    assert await worker_bridge.handle_control_delivery(early_conf_delivery) is ReplayStatus.NEW
    assert coordinator.buffered_event_count == 1

    # Admit the task -> buffered custody.confirmed is applied immediately!
    assert worker_tm.add_task(
        Task(task_id="task_early_ok", parent_task_id="root_early", task_type=MessageMetaType.REQUEST, problem_statement="early"),
        MessageHeader(from_agent_id="lead_1", to_routing_path="worker_1", response_routing_key="lead_1", agent_signature=""),
        MessageMeta(from_agent_name="lead_1", is_response_requested=True),
        owner_person_id=None,
        protocol1_custody=True,
        awaiting_custody=True,
        awaiting_custody_since=format_timestamp(clock.now),
    )
    outcome = await coordinator.register_awaiting_task(
        "task_early_ok",
        reply_target="agent",
        reply_id="lead_1",
        root_task_id="root_early",
        parent_task_id="root_early",
        origin="delegation",
    )
    assert outcome == "confirmed"
    assert confirmed == ["task_early_ok"]
    assert worker_tm.get_task_info("task_early_ok").awaiting_custody is False

    # 2. Early custody.moved arrives BEFORE admission -> dropped immediately on registration.
    early_moved = sign_durable_frame(
        identity=ts_id,
        kind="custody.moved",
        team=TEAM,
        body={"task_id": "task_early_lost", "custody_token": 1, "sequence": 2, "reason": "claimed_elsewhere"},
        audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "worker_1"},
        issued_at=clock.now,
    )
    early_moved_delivery = _make_delivery(
        trust,
        early_moved,
        receiver=Receiver(INSTALLATION, TEAM, "agent", "worker_1", worker_id.runtime, agent_role="worker"),
        receiver_scope=worker_scope,
        now=clock.now,
    )
    assert await worker_bridge.handle_control_delivery(early_moved_delivery) is ReplayStatus.NEW
    assert worker_tm.add_task(
        Task(task_id="task_early_lost", parent_task_id="root_early", task_type=MessageMetaType.REQUEST, problem_statement="lost"),
        MessageHeader(from_agent_id="lead_1", to_routing_path="worker_1", response_routing_key="lead_1", agent_signature=""),
        MessageMeta(from_agent_name="lead_1", is_response_requested=True),
        owner_person_id=None,
        protocol1_custody=True,
        awaiting_custody=True,
        awaiting_custody_since=format_timestamp(clock.now),
    )
    assert await coordinator.register_awaiting_task(
        "task_early_lost",
        reply_target="agent",
        reply_id="lead_1",
        root_task_id="root_early",
        origin="delegation",
    ) == "dropped"
    assert worker_tm.get_task_info("task_early_lost") is None
    assert ("task_early_lost", "claimed_elsewhere") in dropped

    # 3. Confirmation-wait timeout fires -> drops task and publishes not_started handback with omitted custody_token.
    assert worker_tm.add_task(
        Task(task_id="task_timeout", parent_task_id="root_early", task_type=MessageMetaType.REQUEST, problem_statement="timeout"),
        MessageHeader(from_agent_id="lead_1", to_routing_path="worker_1", response_routing_key="lead_1", agent_signature=""),
        MessageMeta(from_agent_name="lead_1", is_response_requested=True),
        owner_person_id=None,
        protocol1_custody=True,
        awaiting_custody=True,
        awaiting_custody_since=format_timestamp(clock.now),
    )
    assert await coordinator.register_awaiting_task(
        "task_timeout",
        reply_target="agent",
        reply_id="lead_1",
        root_task_id="root_early",
        origin="delegation",
    ) == "awaiting"
    await asyncio.sleep(0.08)
    assert worker_tm.get_task_info("task_timeout") is None
    assert ("task_timeout", CONFIRMATION_TIMEOUT_REASON) in dropped
    # Copy-first to work.team + primary to work.control.lead_1
    assert len(worker_js.published) == 2
    hb_frame = json.loads(worker_js.published[1][1].decode("utf-8"))
    assert hb_frame["kind"] == "task.handback"
    assert hb_frame["body"]["disposition"] == "not_started"
    assert hb_frame["body"]["reason"] == CONFIRMATION_TIMEOUT_REASON
    assert "custody_token" not in hb_frame["body"]

    # 4. Restart rearm finds persisted awaiting_custody task and calls send_recovered_claim.
    assert worker_tm.add_task(
        Task(task_id="task_rearm", parent_task_id="root_early", task_type=MessageMetaType.REQUEST, problem_statement="rearm"),
        MessageHeader(from_agent_id="lead_1", to_routing_path="worker_1", response_routing_key="lead_1", agent_signature=""),
        MessageMeta(from_agent_name="lead_1", is_response_requested=True),
        owner_person_id=None,
        protocol1_custody=True,
        awaiting_custody=True,
        awaiting_custody_since=format_timestamp(clock.now),
    )
    recovered_claims: list[tuple[str, str, str, Optional[str]]] = []

    async def _record_recovered(tid: str, rt: str, rid: str, pid: Optional[str]) -> None:
        recovered_claims.append((tid, rt, rid, pid))

    rearmed_count = await coordinator.rearm_awaiting_tasks_on_startup(send_recovered_claim=_record_recovered)
    assert rearmed_count == 1
    assert recovered_claims == [("task_rearm", "agent", "lead_1", "root_early")]
    await coordinator.close()


@pytest.mark.asyncio
async def test_requester_holder_verification_helpers_and_bridge_routing(tmp_path: Path) -> None:
    """Verify requester holder helpers (claimed/result/report/question/handback) and bridge handlers."""

    clock = _FakeClock(NOW)
    env = _build_identities(tmp_path / "trust", clock)
    trust: TrustStore = env["trust"]
    gw_id: HostIdentity = env["gw"]
    lead_id: HostIdentity = env["lead"]
    lead_agent: str = env["lead_agent"]
    worker_id: HostIdentity = env["worker"]
    worker_type: str = env["worker_agent_type"]

    db_path = tmp_path / "requester_helpers.db"
    storage = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(db_path)))
    custody_repo = TeamCustodyRepository(storage)
    outbox_repo = Protocol1DurableOutboxRepository(storage)
    lead_tm = TaskManager(storage_settings=storage)
    lead_tm.set_owner_identity(lead_agent, "TeamArchitect", TEAM, "TeamArchitect")
    fake_lead = SimpleNamespace(id=lead_agent, team_id=TEAM, task_manager=lead_tm)
    del_repo = delegated_tasks(fake_lead)
    record_publication(
        fake_lead,
        subtask_id="sub_h1",
        parent_task_id="root_h1",
        named_agent_type=worker_type,
        target_agent_name=None,
        publish_sequence=None,
    )

    # Insert queued copy in team_services_task_custody.
    custody_repo.record_task_request_copy(
        NewTaskCustodyRequest(
            team_id=TEAM,
            task_id="sub_h1",
            root_task_id="root_h1",
            parent_task_id="root_h1",
            request_id="req_h1",
            task_number=1,
            origin="delegation",
            requester_id=lead_agent,
            requester_target="agent",
            target_kind="pool",
            target_id=worker_type,
            dispatch_message_id="msg_req_h1",
            authority_token=None,
            person_ref="p-alice11111111111111111",
            schedule_id=None,
            objective_id=None,
            copy_expires_at=clock.now + timedelta(minutes=10),
            now=clock.now,
        ),
    )

    # 1. verify_requester_task_claimed defers while queued.
    w1_claim = DecodedTaskClaimed(
        claim_id="clm_1",
        task_id="sub_h1",
        parent_task_id="root_h1",
        recovered=False,
        claimant_agent_id="worker_1",
        claimant_runtime_id="worker-host-1",
        claimant_agent_type=worker_type,
    )
    with pytest.raises(DeferDelivery):
        verify_requester_task_claimed(custody_repo, del_repo, team_id=TEAM, decoded=w1_claim, now=clock.now)

    # team_services commits worker_1 as winner.
    claim_res = custody_repo.process_claim(
        team_id=TEAM,
        task_id="sub_h1",
        claimant_agent_id="worker_1",
        claimant_runtime_id="worker-host-1",
        claimant_agent_type=worker_type,
        claimant_roles=frozenset({"worker_host"}),
        claimant_agent_types=frozenset({worker_type}),
        claimant_session_role="worker",
        custody_window={"renewed_by": "host_record", "seconds": 300},
        now=clock.now,
    )
    assert claim_res.decision == "confirmed"

    # Loser claim from worker_2 is ignored; winner worker_1 updates DelegatedTaskRepository.
    w2_claim = DecodedTaskClaimed(
        claim_id="clm_2",
        task_id="sub_h1",
        parent_task_id="root_h1",
        recovered=False,
        claimant_agent_id="worker_2",
        claimant_runtime_id="worker-host-2",
        claimant_agent_type=worker_type,
    )
    assert verify_requester_task_claimed(custody_repo, del_repo, team_id=TEAM, decoded=w2_claim, now=clock.now) is None
    assert del_repo.get(TEAM, "sub_h1").status == DELEGATED_QUEUED

    ok_claim = verify_requester_task_claimed(custody_repo, del_repo, team_id=TEAM, decoded=w1_claim, now=clock.now)
    assert ok_claim is not None and ok_claim.record is not None
    assert ok_claim.record.status == DELEGATED_RUNNING
    assert ok_claim.record.holder_agent_id == "worker_1"

    # 2. verify_requester_task_result_holder checks holder + custody_token.
    assert verify_requester_task_result_holder(
        custody_repo, del_repo, team_id=TEAM, task_id="sub_h1", sender_agent_id="worker_1", custody_token=1
    ) == "worker_1"
    with pytest.raises(DeliveryRefused) as nh_exc:
        verify_requester_task_result_holder(
            custody_repo, del_repo, team_id=TEAM, task_id="sub_h1", sender_agent_id="worker_2", custody_token=1
        )
    assert nh_exc.value.reason == "not_holder"
    with pytest.raises(DeliveryRefused) as st_exc:
        verify_requester_task_result_holder(
            custody_repo, del_repo, team_id=TEAM, task_id="sub_h1", sender_agent_id="worker_1", custody_token=99
        )
    assert st_exc.value.reason == "stale_custody"

    # 3. verify_requester_task_handback defers until team_services commits handed_back, then requeues.
    hb_w1 = DecodedTaskHandback(
        handback_id="hb_1",
        task_id="sub_h1",
        disposition="not_started",
        launch_id="worker-host-1",
        reason=CONFIRMATION_TIMEOUT_REASON,
        custody_token=None,
        interrupted_at=None,
        scheduler_errors=(),
        actions=(),
        sender_agent_id="worker_1",
        sender_runtime_id="worker-host-1",
    )
    with pytest.raises(DeferDelivery):
        verify_requester_task_handback(custody_repo, del_repo, team_id=TEAM, decoded=hb_w1)

    custody_repo.record_task_handback_copy(
        team_id=TEAM,
        task_id="sub_h1",
        sender_agent_id="worker_1",
        disposition="not_started",
        handback_custody_token=None,
        now=clock.now,
    )
    assert verify_requester_task_handback(custody_repo, del_repo, team_id=TEAM, decoded=hb_w1) is True
    assert del_repo.get(TEAM, "sub_h1").status == DELEGATED_QUEUED

    # Redispatch (transitions handed_back -> queued), re-claim, and complete so we verify post-task.result report provenance check (C03).
    custody_repo.record_task_request_copy(
        NewTaskCustodyRequest(
            team_id=TEAM,
            task_id="sub_h1",
            root_task_id="root_h1",
            parent_task_id="root_h1",
            request_id="req_h1",
            task_number=1,
            origin="delegation",
            requester_id=lead_agent,
            requester_target="agent",
            target_kind="pool",
            target_id=worker_type,
            dispatch_message_id="msg_req_h2",
            authority_token=None,
            person_ref="p-alice11111111111111111",
            schedule_id=None,
            objective_id=None,
            copy_expires_at=clock.now + timedelta(minutes=10),
            now=clock.now,
            has_reassignment=True,
            reassignment_prior_holder="worker_1",
        ),
    )
    custody_repo.process_claim(
        team_id=TEAM,
        task_id="sub_h1",
        claimant_agent_id="worker_1",
        claimant_runtime_id="worker-host-1",
        claimant_agent_type=worker_type,
        claimant_roles=frozenset({"worker_host"}),
        claimant_agent_types=frozenset({worker_type}),
        claimant_session_role="worker",
        custody_window={"renewed_by": "host_record", "seconds": 300},
        now=clock.now,
    )
    custody_repo.record_task_result_copy(
        team_id=TEAM,
        task_id="sub_h1",
        sender_agent_id="worker_1",
        sender_is_team_services=False,
        outcome_state="completed",
        outcome_custody_token=2,
        now=clock.now,
    )
    prov = verify_report_or_question_holder(
        custody_repo, None, team_id=TEAM, task_id="sub_h1", sender_agent_id="worker_1"
    )
    assert prov.holder_agent_id == "worker_1" and prov.person_ref == "p-alice11111111111111111"
    with pytest.raises(DeliveryRefused):
        verify_report_or_question_holder(
            custody_repo, None, team_id=TEAM, task_id="sub_h1", sender_agent_id="worker_2"
        )

    # Local permit-backed scheduled worker run fallback via ScheduleStore.worker_records.
    fake_schedule_store = SimpleNamespace(
        worker_records=SimpleNamespace(
            for_task=lambda tid, team: (
                SimpleNamespace(agent_id="worker_1", schedule_id="sched_daily")
                if tid == "local_sched_task" and team == TEAM
                else None
            )
        )
    )
    sched_prov = verify_report_or_question_holder(
        custody_repo, fake_schedule_store, team_id=TEAM, task_id="local_sched_task", sender_agent_id="worker_1"
    )
    assert sched_prov.from_schedule_occurrence is True and sched_prov.schedule_id == "sched_daily"

    # 4. Bridge end-to-end outbound + inbound dispatch for result, report, question, answer, progress, reassignment.
    seen: dict[str, Any] = {}
    lead_js = _FakeJetStream()
    worker_js = _FakeJetStream()
    lead_scope = f"lead:{TEAM}"
    lead_replay = Protocol1ReplayLedger(storage, receiver_scope=lead_scope)

    async def _on_res(d: DecodedDelegatedTaskResult, _v: Any, a: ReplayAdmission) -> ReplayStatus:
        seen["result"] = d
        return lead_replay.record_standalone(a)

    async def _on_q(d: DecodedAgentTaskQuestion, _v: Any, a: ReplayAdmission) -> ReplayStatus:
        seen.setdefault("questions", []).append(d)
        return lead_replay.record_standalone(a)

    async def _on_rep(d: DecodedTaskReport, _v: Any, a: ReplayAdmission) -> ReplayStatus:
        seen.setdefault("reports", []).append(d)
        return lead_replay.record_standalone(a)

    async def _on_prog(d: DecodedTaskProgress, _v: Any, a: ReplayAdmission) -> ReplayStatus:
        seen["progress"] = d
        return lead_replay.record_standalone(a)

    lead_bridge = create_agent_protocol1_work_bridge(
        team_id=TEAM,
        agent_id=lead_agent,
        agent_role="lead",
        outbox_repository=outbox_repo,
        replay_ledger=lead_replay,
        js=lead_js,
        owner_scope=f"host:{TEAM}:lead-host-1",
        identity_provider=lambda: lead_id,
        on_task_request=lambda _d, a: asyncio.sleep(0, result=lead_replay.record_standalone(a)),
        on_task_result=_on_res,
        on_task_question=_on_q,
        on_task_report=_on_rep,
        on_task_progress=_on_prog,
        clock=clock,
    )
    worker_bridge = create_agent_protocol1_work_bridge(
        team_id=TEAM,
        agent_id="worker_1",
        agent_role="worker",
        outbox_repository=outbox_repo,
        replay_ledger=Protocol1ReplayLedger(storage, receiver_scope=f"agent:{TEAM}:worker_1"),
        js=worker_js,
        owner_scope=f"host:{TEAM}:worker-host-1",
        identity_provider=lambda: worker_id,
        on_task_request=lambda _d, _a: asyncio.sleep(0, result=ReplayStatus.NEW),
        team_lead_id_provider=lambda: lead_agent,
        clock=clock,
    )

    # Worker sends delegated task.result, lessons report, worker_result report, escalation question, setup question, progress.
    res_task = Task(
        task_id="sub_h1",
        parent_task_id="root_h1",
        task_type=MessageMetaType.RESPONSE,
        problem_statement="",
        task_state=[(ProgressState.COMPLETED, format_timestamp(clock.now))],
        answer=TaskAnswer(answer="Final benchmark summary.", summary="Benchmarks done"),
    )
    await worker_bridge.send_delegated_task_result(task=res_task, requester_agent_id=lead_agent, custody_version=2)
    res_subj, res_bytes, res_headers = worker_js.published[-1]
    assert await lead_bridge.handle_inbox_delivery(
        _make_delivery(
            trust,
            SimpleNamespace(frame_text=res_bytes.decode("utf-8"), subject=res_subj, headers=res_headers),
            receiver=Receiver(INSTALLATION, TEAM, "agent", lead_agent, lead_id.runtime, agent_role="lead"),
            receiver_scope=lead_scope,
            now=clock.now,
        )
    ) is ReplayStatus.NEW
    assert seen["result"].task_id == "sub_h1" and seen["result"].custody_token == 2

    await worker_bridge.send_task_report(
        recipient_agent_id=lead_agent,
        lessons_report=AfterActionReport(
            report_id="aar_4b",
            source_task_id="sub_h1",
            parent_task_id="root_h1",
            summary="Cache query results.",
            durable_context_candidates=["Cache TTL 15m"],
        ),
    )
    rep_subj, rep_bytes, rep_headers = worker_js.published[-1]
    assert await lead_bridge.handle_control_delivery(
        _make_delivery(
            trust,
            SimpleNamespace(frame_text=rep_bytes.decode("utf-8"), subject=rep_subj, headers=rep_headers),
            receiver=Receiver(INSTALLATION, TEAM, "agent", lead_agent, lead_id.runtime, agent_role="lead"),
            receiver_scope=lead_scope,
            now=clock.now,
        )
    ) is ReplayStatus.NEW

    await worker_bridge.send_agent_task_question(
        recipient_agent_id=lead_agent,
        escalation_task=Task(
            task_id="esc_4b",
            parent_task_id="sub_h1",
            task_type=MessageMetaType.REQUEST,
            problem_statement="Need specialist review",
        ),
        escalation_context=ManagerEscalationContext(
            escalation_id="esc_4b",
            escalation_type="needs_specialist_support",
            source_task_id="sub_h1",
            target_specialist_type="Coder",
        ),
    )
    q_subj, q_bytes, q_headers = worker_js.published[-1]
    assert await lead_bridge.handle_inbox_delivery(
        _make_delivery(
            trust,
            SimpleNamespace(frame_text=q_bytes.decode("utf-8"), subject=q_subj, headers=q_headers),
            receiver=Receiver(INSTALLATION, TEAM, "agent", lead_agent, lead_id.runtime, agent_role="lead"),
            receiver_scope=lead_scope,
            now=clock.now,
        )
    ) is ReplayStatus.NEW

    await worker_bridge.send_agent_task_question(
        recipient_agent_id=lead_agent,
        setup_request=SecureCredentialCollectionRequest(
            credential_request_id="cred_4b",
            parent_task_id="sub_h1",
            service_name="GitHub",
            credential_key="gh_pat",
            purpose="Read repo",
        ),
    )
    sq_subj, sq_bytes, sq_headers = worker_js.published[-1]
    assert await lead_bridge.handle_inbox_delivery(
        _make_delivery(
            trust,
            SimpleNamespace(frame_text=sq_bytes.decode("utf-8"), subject=sq_subj, headers=sq_headers),
            receiver=Receiver(INSTALLATION, TEAM, "agent", lead_agent, lead_id.runtime, agent_role="lead"),
            receiver_scope=lead_scope,
            now=clock.now,
        )
    ) is ReplayStatus.NEW

    await worker_bridge.send_task_progress(
        task_id="sub_h1",
        custody_token=2,
        sequence=1,
        state="working",
        reply_target="agent",
        reply_id=lead_agent,
        summary="Halfway done",
    )
    p_subj, p_bytes, p_headers = worker_js.published[-1]
    assert await lead_bridge.handle_control_delivery(
        _make_delivery(
            trust,
            SimpleNamespace(frame_text=p_bytes.decode("utf-8"), subject=p_subj, headers=p_headers),
            receiver=Receiver(INSTALLATION, TEAM, "agent", lead_agent, lead_id.runtime, agent_role="lead"),
            receiver_scope=lead_scope,
            now=clock.now,
        )
    ) is ReplayStatus.NEW

    assert len(seen["reports"]) == 1 and seen["reports"][0].kind_type == "lessons"
    assert [q.purpose_type for q in seen["questions"]] == ["help", "setup"]
    assert seen["progress"].state == "working"

    # Lead sends task.answer back to worker + named task.request with Step 7b reassignment_notice.
    root_auth = root_task_token(
        gw_id,
        team=TEAM,
        person_ref="p-alice11111111111111111",
        root_task_id="root_h1",
        request_id="req_h1",
        issued=clock.now,
    )
    ans_pub = await lead_bridge.send_task_answer(
        recipient_agent_id="worker_1",
        question_id="esc_4b",
        task_id="sub_h1",
        text="Use the cached snapshot.",
        authority=root_auth,
    )
    assert ans_pub.published is True

    notice = TaskRedispatchNoticeV1(
        handback_id="hb_7b",
        prior_worker_agent_id="worker_old",
        prior_disposition="interrupted",
        interruption_count=1,
        interrupted_at_utc=clock.now,
        dispatched_actions=(
            DispatchedActionNoteV1(
                action_id="act_1",
                action_type="send_email",
                status="held",
                summary="Drafted email",
            ),
        ),
    )
    named_pub = await lead_bridge.send_delegated_task_request(
        task=Task(task_id="sub_named_7b", parent_task_id="root_h1", task_type=MessageMetaType.REQUEST, problem_statement="Continue"),
        target_kind="agent",
        target_id="worker_1",
        root_task_id="root_h1",
        authority=root_auth,
        reassignment_notice=notice,
    )
    assert named_pub.published is True
    n_subj, n_bytes, n_headers = lead_js.published[-1]
    n_delivery = _make_delivery(
        trust,
        SimpleNamespace(frame_text=n_bytes.decode("utf-8"), subject=n_subj, headers=n_headers),
        receiver=Receiver(INSTALLATION, TEAM, "agent", "worker_1", worker_id.runtime, agent_role="worker"),
        receiver_scope=f"agent:{TEAM}:worker_1",
        now=clock.now,
    )
    # Wrong-target cross-check refuses with FrameRefused("wrong_audience")!
    wrong_worker_bridge = create_agent_protocol1_work_bridge(
        team_id=TEAM,
        agent_id="worker_other",
        agent_role="worker",
        outbox_repository=outbox_repo,
        replay_ledger=Protocol1ReplayLedger(storage, receiver_scope=f"agent:{TEAM}:worker_other"),
        js=_FakeJetStream(),
        owner_scope=f"host:{TEAM}:worker-host-1",
        identity_provider=lambda: worker_id,
        on_task_request=lambda _d, _a: asyncio.sleep(0, result=ReplayStatus.NEW),
        clock=clock,
    )
    with pytest.raises(FrameRefused) as target_exc:
        await wrong_worker_bridge.handle_inbox_delivery(n_delivery)
    assert target_exc.value.code == "wrong_audience"


@pytest.mark.asyncio
async def test_handle_agent_outbox_expired_delegated_task_request_ends_unpublished_delegation(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Step 1 open point: expired unsent delegated task.request fails subtask cleanly and logs copy_published."""

    db_path = tmp_path / "expired_delegation.db"
    storage = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(db_path)))
    manager = TaskManager(storage_settings=storage)
    manager.set_owner_identity("lead_1", "TeamArchitect", TEAM, "TeamArchitect")
    parent = Task(task_id="parent_exp", task_type=MessageMetaType.REQUEST, problem_statement="Parent")
    assert manager.add_task(
        parent,
        MessageHeader(from_agent_id="gateway", to_routing_path="lead_1", agent_signature=""),
        MessageMeta(from_agent_name="gateway", is_response_requested=True),
        owner_person_id="usr_alice",
    )
    sub = Task(task_id="sub_exp", parent_task_id="parent_exp", task_type=MessageMetaType.REQUEST, problem_statement="Sub")
    assert manager.add_subtask(
        "parent_exp",
        sub,
        MessageHeader(from_agent_id="lead_1", to_routing_path="Researcher", agent_signature=""),
        MessageMeta(from_agent_name="lead_1", to_named_agent_type="Researcher", is_response_requested=True),
    ) is not None
    resumed_parents: list[str] = []

    async def _resume_parent(parent_id: str) -> None:
        resumed_parents.append(parent_id)

    fake_lead = SimpleNamespace(
        id="lead_1",
        team_id=TEAM,
        task_manager=manager,
        _resume_parent_task_if_ready=_resume_parent,
    )
    del_repo = delegated_tasks(fake_lead)
    record_publication(
        fake_lead,
        subtask_id="sub_exp",
        parent_task_id="parent_exp",
        named_agent_type="Researcher",
        target_agent_name=None,
        publish_sequence=None,
    )

    body = build_delegated_task_request_body(
        task_id=sub.task_id,
        target_kind="pool",
        target_id="Researcher",
        instructions=sub.problem_statement,
        root_task_id="parent_exp",
        reply_target="agent",
        reply_id="lead_1",
        parent_task_id="parent_exp",
    )
    entry = DurableOutboxEntry(
        message_id="msg_exp_1",
        owner_scope=f"host:{TEAM}:lead-host-1",
        team_id=TEAM,
        kind="task.request",
        task_id="sub_exp",
        root_task_id="parent_exp",
        correlation={"task_id": "sub_exp", "parent_task_id": "parent_exp", "agent_id": "lead_1"},
        primary_subject=f"ua.v1.{TEAM}.work.pool.Researcher",
        primary_headers={},
        primary_frame_text=json.dumps({"kind": "task.request", "body": body}),
        primary_idempotency_key="idem_exp_1",
        primary_published_at_utc=None,
        copy_message_id="msg_exp_1_copy",
        copy_subject=f"ua.v1.{TEAM}.work.team",
        copy_headers={},
        copy_frame_text="{}",
        copy_idempotency_key="idem_exp_1_copy",
        copy_published_at_utc=NOW,
        status="expired",
        attempt_count=3,
        next_attempt_at_utc=NOW,
        created_at_utc=NOW - timedelta(minutes=5),
        expires_at_utc=NOW,
        authority_expires_at_utc=NOW,
        effective_expires_at_utc=NOW,
        last_error_code="timeout",
        last_error="primary publish timed out",
        last_logged_reason=None,
        last_logged_at_utc=None,
        expired_at_utc=NOW,
        failure_reported_at_utc=None,
        report_attempt_count=0,
        next_report_at_utc=None,
        updated_at_utc=NOW,
    )
    caplog.set_level(logging.INFO)
    await handle_agent_outbox_expired(
        entry,
        team_id=TEAM,
        outbox_provider=lambda: None,
        agent_lookup=lambda _aid: fake_lead,
    )
    sub_info = manager.get_task_info("sub_exp")
    assert sub_info is not None and sub_info.state == ProgressState.FAILED
    assert del_repo.get(TEAM, "sub_exp").status == DELEGATED_FAILED
    assert resumed_parents == ["parent_exp"]
    assert any("copy_published=True" in rec.getMessage() for rec in caplog.records)


@pytest.mark.asyncio
async def test_durable_receiver_handles_handler_frame_refused_and_custody_token_lookup(
    tmp_path: Path,
) -> None:
    """Handler-raised FrameRefused dead-letters immediately with exact reason; _task_custody_version_for prefers custody_token."""

    from custom_agents.protocol1_work import _task_custody_version_for
    from protocol1_durable.durable_receiver import DurableConsumerSpec, Protocol1DurableReceiver

    clock = _FakeClock(NOW)
    env = _build_identities(tmp_path / "trust", clock)
    trust: TrustStore = env["trust"]
    ts_id: HostIdentity = env["ts"]
    worker_id: HostIdentity = env["worker"]

    db_path = tmp_path / "dlq_refused.db"
    storage = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(db_path)))
    worker_scope = f"agent:{TEAM}:worker_1"
    replay = Protocol1ReplayLedger(storage, receiver_scope=worker_scope)
    live_worker = LiveHost(nc=None, identity=worker_id, trust=trust, clock=clock)

    held: list[tuple[str, str, str]] = []

    class _FakeHoldTracker:
        def hold(self, message: Any, *, reason: str, team: str, refusal: Any, stop: Any, ack_wait_seconds: float) -> None:
            _ = (message, stop, ack_wait_seconds)
            held.append((reason, team, refusal.known_at or "/"))

    async def _raising_handler(_delivery: DurableDelivery) -> ReplayStatus:
        raise FrameRefused("invalid_body", "custody window mismatch", at="/body/custody_window")

    rx = Protocol1DurableReceiver(
        spec=DurableConsumerSpec(
            name="test_ctrl",
            stream=f"UA1_PART_{TEAM}~0",
            consumer="control~worker_1",
            max_deliver=5,
            ack_wait_seconds=60.0,
        ),
        js=_FakeJetStream(),
        live=live_worker,
        receiver=Receiver(INSTALLATION, TEAM, "agent", "worker_1", worker_id.runtime, agent_role="worker"),
        handler=_raising_handler,
        replay_ledger=replay,
        dead_letter_setter=SimpleNamespace(),
    )
    rx._hold_tracker = _FakeHoldTracker()  # type: ignore[assignment]

    signed = sign_durable_frame(
        identity=ts_id,
        kind="custody.moved",
        team=TEAM,
        body={"task_id": "t_dlq", "custody_token": 1, "sequence": 1, "reason": "claimed_elsewhere"},
        audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "worker_1"},
        issued_at=clock.now,
    )
    delivery = _make_delivery(
        trust,
        signed,
        receiver=Receiver(INSTALLATION, TEAM, "agent", "worker_1", worker_id.runtime, agent_role="worker"),
        receiver_scope=worker_scope,
        now=clock.now,
    )
    await rx._dispatch_with_wpi(delivery)
    assert held == [("invalid_body", TEAM, "/body/custody_window")]

    # _task_custody_version_for reads confirmed protocol 1 custody_token and defaults to 1 (no legacy custody_version fallback).
    fake_agent = SimpleNamespace(
        task_manager=SimpleNamespace(
            get_task_info=lambda _tid: SimpleNamespace(custody_token=3)
        )
    )
    assert _task_custody_version_for(fake_agent, "t_dlq") == 3
    unconfirmed_agent = SimpleNamespace(
        task_manager=SimpleNamespace(
            get_task_info=lambda _tid: SimpleNamespace(custody_token=None)
        )
    )
    assert _task_custody_version_for(unconfirmed_agent, "t_unconfirmed") == 1


@pytest.mark.asyncio
async def test_c24_restart_rearm_and_admission_window_custody_confirmed_for_pool_and_system_work(
    tmp_path: Path,
) -> None:
    """C24: persisted protocol1_root_task_id/origin survive restart rearm and admission window; remaining==0 times out directly."""

    from custom_agents.runtime_snapshot_codec import SnapshotSource, restore_snapshot_state
    from custom_messages.contracts.runtime_snapshot_v3 import decode_runtime_snapshot
    from storage.runtime_state_repository import create_runtime_state_repository

    clock = _FakeClock(NOW)
    env = _build_identities(tmp_path / "trust", clock)
    trust: TrustStore = env["trust"]
    gw_id: HostIdentity = env["gw"]
    ts_id: HostIdentity = env["ts"]
    worker_id: HostIdentity = env["worker"]

    db_path = tmp_path / "c24_rearm.db"
    storage = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(db_path)))
    outbox_repo = Protocol1DurableOutboxRepository(storage)
    worker_scope = f"agent:{TEAM}:worker_1"

    # Worker 1 admits three awaiting_custody tasks and persists runtime snapshots:
    # (1) delegated pool subtask whose root_task_id lives on the lead (not in worker_tm.task_state.tasks),
    # (2) tokenless system_work task,
    # (3) expired-while-down task whose awaiting_custody_since already exceeded ack_wait_seconds.
    tm_before = TaskManager(storage_settings=storage)
    tm_before.set_owner_identity("worker_1", "Worker 1", TEAM, "Researcher")
    assert tm_before.add_task(
        Task(
            task_id="sub_rearm_pool",
            parent_task_id="root_on_lead",
            task_type=MessageMetaType.REQUEST,
            problem_statement="Delegated pool subtask",
        ),
        MessageHeader(from_agent_id="lead_1", to_routing_path="worker_1", response_routing_key="lead_1", agent_signature=""),
        MessageMeta(from_agent_name="lead_1", is_response_requested=True),
        owner_person_id=None,
        protocol1_custody=True,
        protocol1_root_task_id="root_on_lead",
        protocol1_origin="delegation",
        awaiting_custody=True,
        awaiting_custody_since=format_timestamp(clock.now),
    )
    assert tm_before.add_task(
        Task(
            task_id="sys_rearm_1",
            task_type=MessageMetaType.REQUEST,
            problem_statement="System maintenance work",
        ),
        MessageHeader(from_agent_id="lead_1", to_routing_path="worker_1", response_routing_key="lead_1", agent_signature=""),
        MessageMeta(from_agent_name="lead_1", is_response_requested=True),
        owner_person_id=None,
        protocol1_custody=True,
        protocol1_root_task_id="sys_rearm_1",
        protocol1_origin="system_work",
        awaiting_custody=True,
        awaiting_custody_since=format_timestamp(clock.now),
    )
    assert tm_before.add_task(
        Task(
            task_id="sub_expired_down",
            parent_task_id="root_on_lead",
            task_type=MessageMetaType.REQUEST,
            problem_statement="Expired while worker was down",
        ),
        MessageHeader(from_agent_id="lead_1", to_routing_path="worker_1", response_routing_key="lead_1", agent_signature=""),
        MessageMeta(from_agent_name="lead_1", is_response_requested=True),
        owner_person_id=None,
        protocol1_custody=True,
        protocol1_root_task_id="root_on_lead",
        protocol1_origin="delegation",
        awaiting_custody=True,
        awaiting_custody_since=format_timestamp(clock.now - timedelta(seconds=120)),
    )

    # Restore into a fresh TaskManager simulating restart.
    repo = create_runtime_state_repository(storage)
    rows = repo.load_task_runtime_by_owner("worker_1")
    sources = [
        SnapshotSource(
            owner_agent_id="worker_1",
            updated_at=row.updated_at,
            snapshot=decode_runtime_snapshot(row.runtime_state_json),
        )
        for row in rows
    ]
    tm_after = TaskManager(storage_settings=storage)
    tm_after.set_owner_identity("worker_1", "Worker 1", TEAM, "Researcher")
    restored = restore_snapshot_state(
        sources,
        cancelled=set(),
        plans_enabled=False,
        objectives_enabled=False,
        logger=tm_after._logger,
    )
    tm_after.task_state.tasks.update(restored.task_state.tasks)
    tm_after.task_state.task_queue.extend(restored.task_state.task_queue)

    confirmed: list[str] = []
    dropped: list[tuple[str, str]] = []
    timeout_handbacks: list[tuple[str, str, str]] = []
    recovered_claims: list[tuple[str, str, str, Optional[str], bool]] = []

    async def _on_timeout_handback(tid: str, rt: str, rid: str) -> None:
        timeout_handbacks.append((tid, rt, rid))

    coordinator = Protocol1CustodyCoordinator(
        agent_id="worker_1",
        task_manager=tm_after,
        on_timeout_handback=_on_timeout_handback,
        on_confirmed=confirmed.append,
        on_dropped=lambda tid, reason: dropped.append((tid, reason)),
        ack_wait_seconds=60.0,
        clock=clock,
    )

    async def _send_recovered(tid: str, rt: str, rid: str, pid: Optional[str]) -> None:
        # Verify _awaiting_meta was already populated BEFORE send_recovered_claim runs.
        recovered_claims.append((tid, rt, rid, pid, tid in coordinator._awaiting_meta))

    rearmed = await coordinator.rearm_awaiting_tasks_on_startup(send_recovered_claim=_send_recovered)
    # Only the 2 live awaiting tasks are re-armed; the already-expired task times out directly with no recovered claim.
    assert rearmed == 2
    assert {row[0] for row in recovered_claims} == {"sub_rearm_pool", "sys_rearm_1"}
    assert all(meta_present for *_, meta_present in recovered_claims)
    assert tm_after.get_task_info("sub_expired_down") is None
    assert timeout_handbacks == [("sub_expired_down", "agent", "lead_1")]
    assert ("sub_expired_down", CONFIRMATION_TIMEOUT_REASON) in dropped

    worker_bridge = create_agent_protocol1_work_bridge(
        team_id=TEAM,
        agent_id="worker_1",
        agent_role="worker",
        custody_coordinator=coordinator,
        outbox_repository=outbox_repo,
        replay_ledger=Protocol1ReplayLedger(storage, receiver_scope=worker_scope),
        js=_FakeJetStream(),
        owner_scope=f"host:{TEAM}:worker-host-1",
        identity_provider=lambda: worker_id,
        on_task_request=lambda _d, _a: asyncio.sleep(0, result=ReplayStatus.NEW),
        person_resolver=lambda pref: "usr_alice" if pref == "p-alice11111111111111111" else None,
        clock=clock,
    )

    # 1. Deliver valid custody.confirmed (bound_to.id == 'root_on_lead') for the restarted pool subtask.
    root_auth = root_task_token(
        gw_id,
        team=TEAM,
        person_ref="p-alice11111111111111111",
        root_task_id="root_on_lead",
        request_id="req_rearm",
        issued=clock.now,
    )
    pool_conf = sign_durable_frame(
        identity=ts_id,
        kind="custody.confirmed",
        team=TEAM,
        body={
            "task_id": "sub_rearm_pool",
            "custody_token": 1,
            "sequence": 1,
            "reason": "claimed",
            "custody_window": {"renewed_by": "host_record", "seconds": 300},
        },
        audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "worker_1"},
        authority=root_auth,
        issued_at=clock.now,
    )
    assert await worker_bridge.handle_control_delivery(
        _make_delivery(
            trust,
            pool_conf,
            receiver=Receiver(INSTALLATION, TEAM, "agent", "worker_1", worker_id.runtime, agent_role="worker"),
            receiver_scope=worker_scope,
            now=clock.now,
        )
    ) is ReplayStatus.NEW
    pool_info = tm_after.get_task_info("sub_rearm_pool")
    assert pool_info is not None and pool_info.awaiting_custody is False
    assert pool_info.owner_person_id == "usr_alice"
    assert "sub_rearm_pool" in confirmed

    # 2. Deliver valid tokenless custody.confirmed for the restarted system_work task.
    sys_conf = sign_durable_frame(
        identity=ts_id,
        kind="custody.confirmed",
        team=TEAM,
        body={
            "task_id": "sys_rearm_1",
            "custody_token": 1,
            "sequence": 1,
            "reason": "claimed",
            "custody_window": {"renewed_by": "host_record", "seconds": 300},
        },
        audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "worker_1"},
        issued_at=clock.now,
    )
    assert await worker_bridge.handle_control_delivery(
        _make_delivery(
            trust,
            sys_conf,
            receiver=Receiver(INSTALLATION, TEAM, "agent", "worker_1", worker_id.runtime, agent_role="worker"),
            receiver_scope=worker_scope,
            now=clock.now,
        )
    ) is ReplayStatus.NEW
    sys_info = tm_after.get_task_info("sys_rearm_1")
    assert sys_info is not None and sys_info.awaiting_custody is False
    assert "sys_rearm_1" in confirmed

    # 3. Admission-window race: custody.confirmed arrives after TaskInfo commit, BEFORE register_awaiting_task.
    assert tm_after.add_task(
        Task(
            task_id="sub_admit_win",
            parent_task_id="root_on_lead",
            task_type=MessageMetaType.REQUEST,
            problem_statement="Admission window race",
        ),
        MessageHeader(from_agent_id="lead_1", to_routing_path="worker_1", response_routing_key="lead_1", agent_signature=""),
        MessageMeta(from_agent_name="lead_1", is_response_requested=True),
        owner_person_id=None,
        protocol1_custody=True,
        protocol1_root_task_id="root_on_lead",
        protocol1_origin="delegation",
        awaiting_custody=True,
        awaiting_custody_since=format_timestamp(clock.now),
    )
    win_conf = sign_durable_frame(
        identity=ts_id,
        kind="custody.confirmed",
        team=TEAM,
        body={
            "task_id": "sub_admit_win",
            "custody_token": 1,
            "sequence": 1,
            "reason": "claimed",
            "custody_window": {"renewed_by": "host_record", "seconds": 300},
        },
        audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "worker_1"},
        authority=root_auth,
        issued_at=clock.now,
    )
    assert await worker_bridge.handle_control_delivery(
        _make_delivery(
            trust,
            win_conf,
            receiver=Receiver(INSTALLATION, TEAM, "agent", "worker_1", worker_id.runtime, agent_role="worker"),
            receiver_scope=worker_scope,
            now=clock.now,
        )
    ) is ReplayStatus.NEW
    # Subsequent register_awaiting_task sees the task is already confirmed and arms no timer.
    assert await coordinator.register_awaiting_task(
        "sub_admit_win",
        reply_target="agent",
        reply_id="lead_1",
        root_task_id="root_on_lead",
        parent_task_id="root_on_lead",
        origin="delegation",
        fresh_admission=True,
    ) == "confirmed"
    assert coordinator.active_timer_count == 0

    # 4. Unpersisted subtask whose parent lives on another agent never misreports task_id as root_task_id.
    from custom_agents.protocol1_custody_runtime import _resolve_root_task_id

    assert tm_after.add_task(
        Task(
            task_id="sub_unpersisted_root",
            parent_task_id="root_on_lead",
            task_type=MessageMetaType.REQUEST,
            problem_statement="Legacy subtask snapshot without protocol1_root_task_id",
        ),
        MessageHeader(from_agent_id="lead_1", to_routing_path="worker_1", response_routing_key="lead_1", agent_signature=""),
        MessageMeta(from_agent_name="lead_1", is_response_requested=True),
        owner_person_id=None,
        protocol1_custody=True,
        awaiting_custody=True,
        awaiting_custody_since=format_timestamp(clock.now),
    )
    unpersisted_info = tm_after.get_task_info("sub_unpersisted_root")
    assert unpersisted_info is not None
    assert _resolve_root_task_id(tm_after, unpersisted_info, None) is None
    await coordinator.close()


@pytest.mark.asyncio
async def test_c25_late_custody_after_drop_does_not_corrupt_or_strand_redispatched_task(
    tmp_path: Path,
) -> None:
    """C25: late attempt-1 custody.confirmed or custody.moved never corrupts or strands attempt-2 redispatch."""

    clock = _FakeClock(NOW)
    env = _build_identities(tmp_path / "trust", clock)
    trust: TrustStore = env["trust"]
    gw_id: HostIdentity = env["gw"]
    ts_id: HostIdentity = env["ts"]
    lead_id: HostIdentity = env["lead"]
    lead_agent: str = env["lead_agent"]
    worker_id: HostIdentity = env["worker"]
    worker_type: str = env["worker_agent_type"]

    db_path = tmp_path / "c25_redispatch.db"
    storage = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(db_path)))
    outbox_repo = Protocol1DurableOutboxRepository(storage)
    lead_js = _FakeJetStream()
    worker_js = _FakeJetStream()
    worker_scope = f"agent:{TEAM}:worker_1"
    worker_replay = Protocol1ReplayLedger(storage, receiver_scope=worker_scope)

    worker_tm = TaskManager(storage_settings=storage)
    worker_tm.set_owner_identity("worker_1", "Worker 1", TEAM, worker_type)
    confirmed: list[str] = []
    dropped: list[tuple[str, str]] = []

    coordinator = Protocol1CustodyCoordinator(
        agent_id="worker_1",
        task_manager=worker_tm,
        on_timeout_handback=lambda _tid, _rt, _rid: asyncio.sleep(0),
        on_confirmed=confirmed.append,
        on_dropped=lambda tid, reason: dropped.append((tid, reason)),
        ack_wait_seconds=0.03,
        clock=clock,
    )

    async def _admit(decoded: DecodedProtocol1TaskRequest, admission: ReplayAdmission) -> ReplayStatus:
        task_req = decoded.envelope.msg_content
        assert isinstance(task_req, Task)
        _, status = admit_task_with_replay(
            worker_tm,
            task_req,
            decoded.envelope.msg_header,
            decoded.envelope.msg_meta,
            owner_person_id=decoded.canonical_user_id,
            replay_admission=admission,
            protocol1_custody=True,
            protocol1_root_task_id=decoded.root_task_id,
            protocol1_origin=decoded.origin,
            awaiting_custody=True,
            awaiting_custody_since=format_timestamp(clock.now),
        )
        return status

    lead_bridge = create_agent_protocol1_work_bridge(
        team_id=TEAM,
        agent_id=lead_agent,
        agent_role="lead",
        outbox_repository=outbox_repo,
        replay_ledger=Protocol1ReplayLedger(storage, receiver_scope=f"lead:{TEAM}"),
        js=lead_js,
        owner_scope=f"host:{TEAM}:lead-host-1",
        identity_provider=lambda: lead_id,
        on_task_request=lambda _d, _a: asyncio.sleep(0, result=ReplayStatus.NEW),
        clock=clock,
    )
    worker_bridge = create_agent_protocol1_work_bridge(
        team_id=TEAM,
        agent_id="worker_1",
        agent_role="worker",
        pool_agent_type=worker_type,
        pool_ready=lambda: True,
        custody_coordinator=coordinator,
        outbox_repository=outbox_repo,
        replay_ledger=worker_replay,
        js=worker_js,
        owner_scope=f"host:{TEAM}:worker-host-1",
        identity_provider=lambda: worker_id,
        on_task_request=_admit,
        person_resolver=lambda pref: "usr_alice" if pref == "p-alice11111111111111111" else None,
        team_lead_id_provider=lambda: lead_agent,
        clock=clock,
    )

    root_auth = root_task_token(
        gw_id,
        team=TEAM,
        person_ref="p-alice11111111111111111",
        root_task_id="root_c25",
        request_id="req_c25",
        issued=clock.now,
    )

    async def _dispatch_pool_to_worker(tid: str) -> None:
        before = len(lead_js.published)
        await lead_bridge.send_delegated_task_request(
            task=Task(task_id=tid, parent_task_id="root_c25", task_type=MessageMetaType.REQUEST, problem_statement=tid),
            target_kind="pool",
            target_id=worker_type,
            root_task_id="root_c25",
            authority=root_auth,
        )
        prim_subj, prim_bytes, prim_headers = lead_js.published[before + 1]
        delivery = _make_delivery(
            trust,
            SimpleNamespace(frame_text=prim_bytes.decode("utf-8"), subject=prim_subj, headers=prim_headers),
            receiver=Receiver(INSTALLATION, TEAM, "pool", worker_type, worker_id.runtime, agent_role="worker"),
            receiver_scope=worker_scope,
            now=clock.now,
        )
        assert await worker_bridge.handle_pool_delivery(delivery) is ReplayStatus.NEW

    # --- Case 1: Late custody.confirmed after timeout, then redispatch (attempt 2) ---
    await _dispatch_pool_to_worker("sub_c25_conf")
    await asyncio.sleep(0.06)
    assert worker_tm.get_task_info("sub_c25_conf") is None
    assert ("sub_c25_conf", CONFIRMATION_TIMEOUT_REASON) in dropped

    # Delayed attempt-1 custody.confirmed (token=1, seq=1) arrives AFTER drop -> discarded, NOT buffered!
    late_conf = sign_durable_frame(
        identity=ts_id,
        kind="custody.confirmed",
        team=TEAM,
        body={
            "task_id": "sub_c25_conf",
            "custody_token": 1,
            "sequence": 1,
            "reason": "claimed",
            "custody_window": {"renewed_by": "host_record", "seconds": 300},
        },
        audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "worker_1"},
        authority=root_auth,
        issued_at=clock.now,
    )
    assert await worker_bridge.handle_control_delivery(
        _make_delivery(
            trust,
            late_conf,
            receiver=Receiver(INSTALLATION, TEAM, "agent", "worker_1", worker_id.runtime, agent_role="worker"),
            receiver_scope=worker_scope,
            now=clock.now,
        )
    ) is ReplayStatus.NEW
    assert coordinator.buffered_event_count == 0

    # Requester redispatches attempt 2 -> worker admits awaiting_custody=True and sends attempt-2 task.claimed.
    clock.advance(5)
    pub_before_a2 = len(worker_js.published)
    await _dispatch_pool_to_worker("sub_c25_conf")
    a2_info = worker_tm.get_task_info("sub_c25_conf")
    assert a2_info is not None and a2_info.awaiting_custody is True and a2_info.custody_token is None
    assert len(worker_js.published) == pub_before_a2 + 2  # copy + primary task.claimed sent for attempt 2
    assert "sub_c25_conf" not in confirmed

    # Attempt-2 custody.confirmed (token=2, seq=4) succeeds cleanly.
    a2_conf = sign_durable_frame(
        identity=ts_id,
        kind="custody.confirmed",
        team=TEAM,
        body={
            "task_id": "sub_c25_conf",
            "custody_token": 2,
            "sequence": 4,
            "reason": "claimed",
            "custody_window": {"renewed_by": "host_record", "seconds": 300},
        },
        audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "worker_1"},
        authority=root_auth,
        issued_at=clock.now,
    )
    assert await worker_bridge.handle_control_delivery(
        _make_delivery(
            trust,
            a2_conf,
            receiver=Receiver(INSTALLATION, TEAM, "agent", "worker_1", worker_id.runtime, agent_role="worker"),
            receiver_scope=worker_scope,
            now=clock.now,
        )
    ) is ReplayStatus.NEW
    a2_info = worker_tm.get_task_info("sub_c25_conf")
    assert a2_info is not None and a2_info.awaiting_custody is False and a2_info.custody_token == 2
    assert confirmed == ["sub_c25_conf"]

    # --- Case 2: Late custody.moved after timeout/drop (and even pre-buffered before fresh admission) ---
    await _dispatch_pool_to_worker("sub_c25_moved")
    await asyncio.sleep(0.06)
    assert worker_tm.get_task_info("sub_c25_moved") is None

    late_moved = sign_durable_frame(
        identity=ts_id,
        kind="custody.moved",
        team=TEAM,
        body={"task_id": "sub_c25_moved", "custody_token": 1, "sequence": 2, "reason": "claimed_elsewhere"},
        audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "worker_1"},
        issued_at=clock.now,
    )
    assert await worker_bridge.handle_control_delivery(
        _make_delivery(
            trust,
            late_moved,
            receiver=Receiver(INSTALLATION, TEAM, "agent", "worker_1", worker_id.runtime, agent_role="worker"),
            receiver_scope=worker_scope,
            now=clock.now,
        )
    ) is ReplayStatus.NEW
    assert coordinator.buffered_event_count == 0

    # Also test a stale custody.moved that WAS buffered (e.g. after restart when _dropped_at is empty)
    # before a fresh pool admission arrives -> fresh_admission=True discards it and still sends task.claimed!
    pre_moved = sign_durable_frame(
        identity=ts_id,
        kind="custody.moved",
        team=TEAM,
        body={"task_id": "sub_c25_moved_restart", "custody_token": 1, "sequence": 2, "reason": "claimed_elsewhere"},
        audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "worker_1"},
        issued_at=clock.now,
    )
    assert await worker_bridge.handle_control_delivery(
        _make_delivery(
            trust,
            pre_moved,
            receiver=Receiver(INSTALLATION, TEAM, "agent", "worker_1", worker_id.runtime, agent_role="worker"),
            receiver_scope=worker_scope,
            now=clock.now,
        )
    ) is ReplayStatus.NEW
    assert coordinator.buffered_event_count == 1

    clock.advance(5)
    pub_before_m2 = len(worker_js.published)
    await _dispatch_pool_to_worker("sub_c25_moved_restart")
    m2_info = worker_tm.get_task_info("sub_c25_moved_restart")
    assert m2_info is not None and m2_info.awaiting_custody is True
    # Must NOT have dropped attempt 2 or skipped task.claimed!
    assert len(worker_js.published) == pub_before_m2 + 2
    assert coordinator.buffered_event_count == 0
    await coordinator.close()


@pytest.mark.asyncio
async def test_c26_verify_requester_task_handback_queued_redispatch_spoof_and_stale_token(
    tmp_path: Path,
) -> None:
    """C26: verify_requester_task_handback handles STATE_QUEUED lag, post-redispatch redeliveries, spoofs, and stale tokens."""

    clock = _FakeClock(NOW)
    db_path = tmp_path / "c26_handback.db"
    storage = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(db_path)))
    custody_repo = TeamCustodyRepository(storage)
    lead_tm = TaskManager(storage_settings=storage)
    lead_tm.set_owner_identity("lead_1", "TeamArchitect", TEAM, "TeamArchitect")
    fake_lead = SimpleNamespace(id="lead_1", team_id=TEAM, task_manager=lead_tm)
    del_repo = delegated_tasks(fake_lead)
    record_publication(
        fake_lead,
        subtask_id="sub_c26",
        parent_task_id="root_c26",
        named_agent_type="Researcher",
        target_agent_name=None,
        publish_sequence=None,
    )

    custody_repo.record_task_request_copy(
        NewTaskCustodyRequest(
            team_id=TEAM,
            task_id="sub_c26",
            root_task_id="root_c26",
            parent_task_id="root_c26",
            request_id="req_c26",
            task_number=1,
            origin="delegation",
            requester_id="lead_1",
            requester_target="agent",
            target_kind="pool",
            target_id="Researcher",
            dispatch_message_id="msg_c26_1",
            authority_token=None,
            person_ref="p-alice11111111111111111",
            schedule_id=None,
            objective_id=None,
            copy_expires_at=clock.now + timedelta(minutes=10),
            now=clock.now,
        )
    )

    def _hb(
        sender: str,
        *,
        disposition: str = "not_started",
        token: Optional[int] = None,
    ) -> DecodedTaskHandback:
        return DecodedTaskHandback(
            handback_id=f"hb_{sender}_{token}",
            task_id="sub_c26",
            disposition=disposition,
            launch_id=f"host-{sender}",
            reason=CONFIRMATION_TIMEOUT_REASON,
            custody_token=token,
            interrupted_at=None,
            scheduler_errors=(),
            actions=(),
            sender_agent_id=sender,
            sender_runtime_id=f"host-{sender}",
        )

    # Case 1: team_services lagged so row is still STATE_QUEUED -> not_started with token=None defers,
    # while interrupted/token-bearing handback is refused as not_holder.
    with pytest.raises(DeferDelivery):
        verify_requester_task_handback(custody_repo, del_repo, team_id=TEAM, decoded=_hb("worker_1", token=None))
    with pytest.raises(DeliveryRefused) as q_bad:
        verify_requester_task_handback(
            custody_repo, del_repo, team_id=TEAM, decoded=_hb("worker_1", disposition="interrupted", token=1)
        )
    assert q_bad.value.reason == "not_holder"

    # Worker 1 claims (token=1), hands back (STATE_HANDED_BACK, prior_holder='worker_1'), requester redispatches -> STATE_QUEUED.
    custody_repo.process_claim(
        team_id=TEAM,
        task_id="sub_c26",
        claimant_agent_id="worker_1",
        claimant_runtime_id="host-worker_1",
        claimant_agent_type="Researcher",
        claimant_roles=frozenset({"worker_host"}),
        claimant_agent_types=frozenset({"Researcher"}),
        claimant_session_role="worker",
        custody_window={"renewed_by": "host_record", "seconds": 300},
        now=clock.now,
    )
    custody_repo.record_task_handback_copy(
        team_id=TEAM,
        task_id="sub_c26",
        sender_agent_id="worker_1",
        disposition="not_started",
        handback_custody_token=None,
        handback_id="hb_worker_1_None",
        now=clock.now,
    )
    custody_repo.record_task_request_copy(
        NewTaskCustodyRequest(
            team_id=TEAM,
            task_id="sub_c26",
            root_task_id="root_c26",
            parent_task_id="root_c26",
            request_id="req_c26",
            task_number=1,
            origin="delegation",
            requester_id="lead_1",
            requester_target="agent",
            target_kind="pool",
            target_id="Researcher",
            dispatch_message_id="msg_c26_2",
            authority_token=None,
            person_ref="p-alice11111111111111111",
            schedule_id=None,
            objective_id=None,
            copy_expires_at=clock.now + timedelta(minutes=10),
            now=clock.now,
            has_reassignment=True,
            reassignment_prior_holder="worker_1",
            reassignment_handback_id="hb_worker_1_None",
        )
    )

    # Case 2: After redispatch back to STATE_QUEUED (prior_holder='worker_1'), redelivered handback returns False.
    assert verify_requester_task_handback(custody_repo, del_repo, team_id=TEAM, decoded=_hb("worker_1", token=None)) is False

    # Case 3: Worker 2 claims attempt 2 (STATE_CLAIMED, holder='worker_2', prior_holder='worker_1', token=2).
    # Prior holder redelivery returns False; unrelated worker_3 is refused as not_holder!
    custody_repo.process_claim(
        team_id=TEAM,
        task_id="sub_c26",
        claimant_agent_id="worker_2",
        claimant_runtime_id="host-worker_2",
        claimant_agent_type="Researcher",
        claimant_roles=frozenset({"worker_host"}),
        claimant_agent_types=frozenset({"Researcher"}),
        claimant_session_role="worker",
        custody_window={"renewed_by": "host_record", "seconds": 300},
        now=clock.now,
    )
    assert verify_requester_task_handback(custody_repo, del_repo, team_id=TEAM, decoded=_hb("worker_1", token=1)) is False
    with pytest.raises(DeliveryRefused) as spoof_exc:
        verify_requester_task_handback(custody_repo, del_repo, team_id=TEAM, decoded=_hb("worker_3", token=2))
    assert spoof_exc.value.reason == "not_holder"

    # Case 4: Stale custody_token rejected with DeliveryRefused('stale_custody') on BOTH STATE_CLAIMED and STATE_HANDED_BACK.
    with pytest.raises(DeliveryRefused) as stale_claimed:
        verify_requester_task_handback(
            custody_repo, del_repo, team_id=TEAM, decoded=_hb("worker_2", disposition="interrupted", token=1)
        )
    assert stale_claimed.value.reason == "stale_custody"
    assert stale_claimed.value.current_custody_token == 2
    # Omitted custody_token for disposition='interrupted' is always refused.
    with pytest.raises(DeliveryRefused) as none_interrupted:
        verify_requester_task_handback(
            custody_repo, del_repo, team_id=TEAM, decoded=_hb("worker_2", disposition="interrupted", token=None)
        )
    assert none_interrupted.value.reason == "stale_custody"

    # C35: Attempt-2 omitted-token not_started handback defers on STATE_CLAIMED while progress_state=='accepted',
    # returns True on STATE_HANDED_BACK to trigger attempt-3 redispatch, and is refused once progress_state=='in_progress'.
    with pytest.raises(DeferDelivery):
        verify_requester_task_handback(
            custody_repo, del_repo, team_id=TEAM, decoded=_hb("worker_2", disposition="not_started", token=None)
        )
    hb2 = custody_repo.record_task_handback_copy(
        team_id=TEAM,
        task_id="sub_c26",
        sender_agent_id="worker_2",
        disposition="not_started",
        handback_custody_token=None,
        now=clock.now,
    )
    assert hb2.applied is True and hb2.record is not None
    assert hb2.record.state == "handed_back" and hb2.record.custody_token == 2
    del_repo.record_claim(
        team_id=TEAM,
        task_id="sub_c26",
        worker_agent_id="worker_2",
        worker_agent_name="Worker 2",
        claimed_at=clock.now,
    )
    assert (
        verify_requester_task_handback(
            custody_repo, del_repo, team_id=TEAM, decoded=_hb("worker_2", disposition="not_started", token=None)
        )
        is True
    )

    # Attempt 3: redispatch and claim by worker_3 (custody_token=3), then advance progress_state to 'in_progress'.
    custody_repo.record_task_request_copy(
        NewTaskCustodyRequest(
            team_id=TEAM,
            task_id="sub_c26",
            root_task_id="root_c26",
            parent_task_id="root_c26",
            request_id="req_c26",
            task_number=1,
            origin="delegation",
            requester_id="lead_1",
            requester_target="agent",
            target_kind="pool",
            target_id="Researcher",
            dispatch_message_id="msg_c26_3",
            authority_token=None,
            person_ref="p-alice11111111111111111",
            schedule_id=None,
            objective_id=None,
            copy_expires_at=clock.now + timedelta(minutes=10),
            now=clock.now,
            has_reassignment=True,
            reassignment_prior_holder="worker_2",
        )
    )
    custody_repo.process_claim(
        team_id=TEAM,
        task_id="sub_c26",
        claimant_agent_id="worker_3",
        claimant_runtime_id="host-worker_3",
        claimant_agent_type="Researcher",
        claimant_roles=frozenset({"worker_host"}),
        claimant_agent_types=frozenset({"Researcher"}),
        claimant_session_role="worker",
        custody_window={"renewed_by": "host_record", "seconds": 300},
        now=clock.now,
    )
    custody_repo.record_task_progress_or_account_copy(
        team_id=TEAM,
        task_id="sub_c26",
        sender_agent_id="worker_3",
        custody_token=3,
        progress_state="in_progress",
        now=clock.now,
    )
    with pytest.raises(DeliveryRefused) as none_in_progress:
        verify_requester_task_handback(
            custody_repo, del_repo, team_id=TEAM, decoded=_hb("worker_3", disposition="not_started", token=None)
        )
    assert none_in_progress.value.reason == "stale_custody"
    assert none_in_progress.value.current_custody_token == 3

    # Valid attempt-3 interrupted handback (token=3) defers while claimed, then succeeds once team_services commits handed_back.
    with pytest.raises(DeferDelivery):
        verify_requester_task_handback(
            custody_repo, del_repo, team_id=TEAM, decoded=_hb("worker_3", disposition="interrupted", token=3)
        )
    custody_repo.record_task_handback_copy(
        team_id=TEAM,
        task_id="sub_c26",
        sender_agent_id="worker_3",
        disposition="interrupted",
        handback_custody_token=3,
        now=clock.now,
    )
    with pytest.raises(DeliveryRefused) as stale_hb:
        verify_requester_task_handback(
            custody_repo, del_repo, team_id=TEAM, decoded=_hb("worker_3", disposition="interrupted", token=2)
        )
    assert stale_hb.value.reason == "stale_custody"
    del_repo.record_claim(
        team_id=TEAM,
        task_id="sub_c26",
        worker_agent_id="worker_3",
        worker_agent_name="Worker 3",
        claimed_at=clock.now,
    )
    assert (
        verify_requester_task_handback(
            custody_repo, del_repo, team_id=TEAM, decoded=_hb("worker_3", disposition="interrupted", token=3)
        )
        is True
    )


@pytest.mark.asyncio
async def test_c27_expired_delegated_task_request_retries_unavailable_loop_and_wakes_parent(
    tmp_path: Path,
) -> None:
    """C27: expired delegated task.request raises retryable RuntimeError when agent/loop unavailable and wakes parent when ready."""

    db_path = tmp_path / "c27_expired.db"
    storage = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(db_path)))
    manager = TaskManager(storage_settings=storage)
    manager.set_owner_identity("lead_1", "TeamArchitect", TEAM, "TeamArchitect")
    parent = Task(task_id="parent_c27", task_type=MessageMetaType.REQUEST, problem_statement="Parent")
    assert manager.add_task(
        parent,
        MessageHeader(from_agent_id="gateway", to_routing_path="lead_1", agent_signature=""),
        MessageMeta(from_agent_name="gateway", is_response_requested=True),
        owner_person_id="usr_alice",
    )
    sub = Task(task_id="sub_c27", parent_task_id="parent_c27", task_type=MessageMetaType.REQUEST, problem_statement="Sub")
    assert manager.add_subtask(
        "parent_c27",
        sub,
        MessageHeader(from_agent_id="lead_1", to_routing_path="Researcher", agent_signature=""),
        MessageMeta(from_agent_name="lead_1", to_named_agent_type="Researcher", is_response_requested=True),
    ) is not None
    base_lead = SimpleNamespace(id="lead_1", team_id=TEAM, task_manager=manager)
    del_repo = delegated_tasks(base_lead)
    record_publication(
        base_lead,
        subtask_id="sub_c27",
        parent_task_id="parent_c27",
        named_agent_type="Researcher",
        target_agent_name=None,
        publish_sequence=None,
    )

    body = build_delegated_task_request_body(
        task_id="sub_c27",
        target_kind="pool",
        target_id="Researcher",
        instructions="Sub",
        root_task_id="parent_c27",
        reply_target="agent",
        reply_id="lead_1",
        parent_task_id="parent_c27",
    )
    entry = DurableOutboxEntry(
        message_id="msg_c27",
        owner_scope=f"host:{TEAM}:lead-host-1",
        team_id=TEAM,
        kind="task.request",
        task_id="sub_c27",
        root_task_id="parent_c27",
        correlation={"task_id": "sub_c27", "parent_task_id": "parent_c27", "agent_id": "lead_1"},
        primary_subject=f"ua.v1.{TEAM}.work.pool.Researcher",
        primary_headers={},
        primary_frame_text=json.dumps({"kind": "task.request", "body": body}),
        primary_idempotency_key="idem_c27",
        primary_published_at_utc=None,
        copy_message_id="msg_c27_copy",
        copy_subject=f"ua.v1.{TEAM}.work.team",
        copy_headers={},
        copy_frame_text="{}",
        copy_idempotency_key="idem_c27_copy",
        copy_published_at_utc=NOW,
        status="expired",
        attempt_count=3,
        next_attempt_at_utc=NOW,
        created_at_utc=NOW - timedelta(minutes=5),
        expires_at_utc=NOW,
        authority_expires_at_utc=NOW,
        effective_expires_at_utc=NOW,
        last_error_code="timeout",
        last_error="primary publish timed out",
        last_logged_reason=None,
        last_logged_at_utc=None,
        expired_at_utc=NOW,
        failure_reported_at_utc=None,
        report_attempt_count=0,
        next_report_at_utc=None,
        updated_at_utc=NOW,
    )

    # 1. Missing owner_agent raises retryable RuntimeError and leaves subtask untouched.
    with pytest.raises(RuntimeError):
        await handle_agent_outbox_expired(
            entry,
            team_id=TEAM,
            outbox_provider=lambda: None,
            agent_lookup=lambda _aid: None,
        )
    assert del_repo.get(TEAM, "sub_c27").status == DELEGATED_QUEUED

    # 2. Stopped or None _runtime_loop raises retryable RuntimeError and leaves subtask untouched.
    stopped_loop = asyncio.new_event_loop()
    stopped_loop.close()
    for bad_loop in (None, stopped_loop):
        lead_stopped = SimpleNamespace(id="lead_1", team_id=TEAM, task_manager=manager, _runtime_loop=bad_loop)
        with pytest.raises(RuntimeError):
            await handle_agent_outbox_expired(
                entry,
                team_id=TEAM,
                outbox_provider=lambda: None,
                agent_lookup=lambda _aid, _a=lead_stopped: _a,
            )
    assert del_repo.get(TEAM, "sub_c27").status == DELEGATED_QUEUED

    # 3. Once the owner agent's loop is running, recovery closes the delegation and wakes the waiting parent.
    resumed: list[str] = []

    async def _resume_parent(parent_id: str) -> None:
        resumed.append(parent_id)

    live_lead = SimpleNamespace(
        id="lead_1",
        team_id=TEAM,
        task_manager=manager,
        _runtime_loop=asyncio.get_running_loop(),
        _resume_parent_task_if_ready=_resume_parent,
    )
    await handle_agent_outbox_expired(
        entry,
        team_id=TEAM,
        outbox_provider=lambda: None,
        agent_lookup=lambda _aid: live_lead,
    )
    assert manager.get_task_info("sub_c27").state == ProgressState.FAILED
    assert del_repo.get(TEAM, "sub_c27").status == DELEGATED_FAILED
    assert resumed == ["parent_c27"]


@pytest.mark.asyncio
async def test_c28_expired_delegated_task_request_schedules_parent_resume_as_owned_task(
    tmp_path: Path,
) -> None:
    """C28: _fail_expired_delegated_task_request schedules _resume_parent_task_if_ready via start_owned_task
    so the shared outbox drainer returns immediately and transient LLM errors cannot block mark_failure_reported."""

    from custom_agents.delegated_work_runtime import delegated_tasks, record_publication
    from custom_messages.enums import RequesterType
    from storage.delegated_task_repository import DELEGATED_FAILED

    storage = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "c28_owned_resume.db")))
    manager = TaskManager(storage_settings=storage)
    manager.set_owner_identity("lead_1", "Lead", TEAM, "TeamArchitect")
    base_lead = SimpleNamespace(id="lead_1", team_id=TEAM, task_manager=manager)
    del_repo = delegated_tasks(base_lead)

    for task_suffix, should_fail_resume in (("ok", False), ("err", True)):
        parent_id = f"parent_c28_{task_suffix}"
        sub_id = f"sub_c28_{task_suffix}"
        manager.add_task(
            Task(task_id=parent_id, task_type=MessageMetaType.REQUEST, problem_statement="Parent"),
            MessageHeader(from_agent_id="gateway", to_routing_path="lead_1"),
            MessageMeta(requester_type=RequesterType.USER_REQUESTER),
            owner_person_id="usr_alice",
        )
        manager.add_subtask(
            parent_id,
            Task(
                task_id=sub_id,
                parent_task_id=parent_id,
                task_type=MessageMetaType.REQUEST,
                problem_statement="Sub",
            ),
            MessageHeader(from_agent_id="lead_1", to_routing_path=f"{TEAM}_Researcher"),
            MessageMeta(requester_type=RequesterType.AGENT_REQUESTER, to_named_agent_type="Researcher"),
        )
        record_publication(
            base_lead,
            subtask_id=sub_id,
            parent_task_id=parent_id,
            named_agent_type="Researcher",
            target_agent_name=None,
            publish_sequence=None,
        )

        resume_started = asyncio.Event()
        release_resume = asyncio.Event()
        resumed_ids: list[str] = []

        async def _slow_resume(pid: str, *, _fail: bool = should_fail_resume) -> None:
            resumed_ids.append(pid)
            resume_started.set()
            await release_resume.wait()
            if _fail:
                raise RuntimeError("transient LLM timeout during parent resume")

        owned_tasks: set[asyncio.Task[None]] = set()
        live_lead = SimpleNamespace(
            id="lead_1",
            team_id=TEAM,
            task_manager=manager,
            _runtime_loop=asyncio.get_running_loop(),
            _resume_parent_task_if_ready=_slow_resume,
            _owned_tasks=owned_tasks,
            _should_exit=asyncio.Event(),
            _logger=logging.getLogger("test.c28"),
        )
        body = {
            "task_id": sub_id,
            "work": {"parent_task_id": parent_id, "root_task_id": parent_id, "origin": "delegation"},
        }
        entry = DurableOutboxEntry(
            message_id=f"msg_c28_{task_suffix}",
            owner_scope=f"host:{TEAM}:lead-host-1",
            team_id=TEAM,
            kind="task.request",
            task_id=sub_id,
            root_task_id=parent_id,
            correlation={"task_id": sub_id, "parent_task_id": parent_id, "agent_id": "lead_1"},
            primary_subject=f"ua.v1.{TEAM}.work.pool.Researcher",
            primary_headers={},
            primary_frame_text=json.dumps({"kind": "task.request", "body": body}),
            primary_idempotency_key=f"idem_c28_{task_suffix}",
            primary_published_at_utc=None,
            copy_message_id=f"msg_c28_copy_{task_suffix}",
            copy_subject=f"ua.v1.{TEAM}.work.team",
            copy_headers={},
            copy_frame_text="{}",
            copy_idempotency_key=f"idem_c28_copy_{task_suffix}",
            copy_published_at_utc=NOW,
            status="expired",
            attempt_count=3,
            next_attempt_at_utc=NOW,
            created_at_utc=NOW - timedelta(minutes=5),
            expires_at_utc=NOW,
            authority_expires_at_utc=NOW,
            effective_expires_at_utc=NOW,
            last_error_code="timeout",
            last_error="primary publish timed out",
            last_logged_reason=None,
            last_logged_at_utc=None,
            expired_at_utc=NOW,
            failure_reported_at_utc=None,
            report_attempt_count=0,
            next_report_at_utc=None,
            updated_at_utc=NOW,
        )

        # Must return immediately WITHOUT blocking on _slow_resume (which is held on release_resume).
        await asyncio.wait_for(
            handle_agent_outbox_expired(
                entry,
                team_id=TEAM,
                outbox_provider=lambda: None,
                agent_lookup=lambda _aid, _lead=live_lead: _lead,
            ),
            timeout=1.0,
        )
        assert manager.get_task_info(sub_id).state == ProgressState.FAILED
        assert del_repo.get(TEAM, sub_id).status == DELEGATED_FAILED
        assert len(owned_tasks) == 1
        task_ref = next(iter(owned_tasks))
        assert task_ref.get_name() == f"expired-delegation-resume:{parent_id}"
        await asyncio.wait_for(resume_started.wait(), timeout=1.0)
        assert not task_ref.done()

        # Releasing the owned resume task completes cleanly (catching transient LLM error inside _run_owned).
        release_resume.set()
        await asyncio.wait_for(task_ref, timeout=1.0)
        assert resumed_ids == [parent_id]
        assert len(owned_tasks) == 0


@pytest.mark.asyncio
async def test_c29_late_attempt1_custody_after_seq0_timeout_ignored_once_attempt2_admitted(
    tmp_path: Path,
) -> None:
    """C29: When attempt 1 times out at sequence=0 and attempt 2 is admitted before attempt 1's delayed
    custody.confirmed(token=1, seq=1) or custody.moved(token=1, seq=2) arrives, _min_custody_token
    discards attempt 1's stale frames and allows attempt 2's custody.confirmed(token=2, seq=3) to succeed."""

    from custom_agents.protocol1_delegation import decode_custody_confirmed, decode_custody_moved

    clock = _FakeClock()
    ids = _build_identities(tmp_path, clock)
    trust = ids["trust"]
    gw_id = ids["gw"]
    ts_id = ids["ts"]
    worker_id = ids["worker"]
    storage = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "c29_min_token.db")))
    manager = TaskManager(storage_settings=storage)
    manager.set_owner_identity("worker_1", "Researcher-1", TEAM, "Researcher")

    handbacks: list[tuple[str, str, str]] = []
    confirmed: list[str] = []
    dropped: list[tuple[str, str]] = []

    async def _on_handback(tid: str, rt: str, rid: str) -> None:
        handbacks.append((tid, rt, rid))

    coordinator = Protocol1CustodyCoordinator(
        agent_id="worker_1",
        task_manager=manager,
        on_timeout_handback=_on_handback,
        on_confirmed=lambda tid: confirmed.append(tid),
        on_dropped=lambda tid, reason: dropped.append((tid, reason)),
        ack_wait_seconds=0.05,
        clock=clock,
    )

    root_tok = root_task_token(
        gw_id,
        team=TEAM,
        person_ref="p-alice11111111111111111",
        root_task_id="root_c29",
        request_id="req_c29",
        issued=clock.now,
    )

    def _admit_attempt(tid: str) -> None:
        from custom_messages.enums import RequesterType

        manager.add_task(
            Task(task_id=tid, parent_task_id="root_c29", task_type=MessageMetaType.REQUEST, problem_statement="Work"),
            MessageHeader(from_agent_id="lead_1", to_routing_path=f"{TEAM}_Researcher", response_routing_key="lead_1"),
            MessageMeta(requester_type=RequesterType.AGENT_REQUESTER, to_named_agent_type="Researcher"),
            owner_person_id=None,
            protocol1_custody=True,
            awaiting_custody=True,
            awaiting_custody_since=clock.now.isoformat(),
            protocol1_root_task_id="root_c29",
            protocol1_origin="delegation",
        )

    # Attempt 1 admitted and times out at sequence=0 before any custody frame arrives.
    _admit_attempt("sub_c29")
    assert await coordinator.register_awaiting_task(
        "sub_c29",
        reply_target="agent",
        reply_id="lead_1",
        root_task_id="root_c29",
        parent_task_id="root_c29",
        admitted_at=clock.now,
        fresh_admission=True,
    ) == "awaiting"
    await asyncio.sleep(0.12)
    assert handbacks == [("sub_c29", "agent", "lead_1")]
    assert manager.get_task_info("sub_c29") is None

    # Requester redispatches attempt 2 to the SAME worker before attempt 1's delayed frames arrive.
    clock.advance(seconds=1)
    _admit_attempt("sub_c29")
    assert await coordinator.register_awaiting_task(
        "sub_c29",
        reply_target="agent",
        reply_id="lead_1",
        root_task_id="root_c29",
        parent_task_id="root_c29",
        admitted_at=clock.now,
        fresh_admission=True,
        arm_timer=False,
    ) == "awaiting"

    # Attempt 1's delayed custody.confirmed (token=1, seq=1) must be discarded as stale.
    late_conf_signed = sign_durable_frame(
        identity=ts_id,
        kind="custody.confirmed",
        team=TEAM,
        body={
            "task_id": "sub_c29",
            "custody_token": 1,
            "sequence": 1,
            "reason": "claimed",
            "custody_window": {"renewed_by": "host_record", "seconds": 300},
        },
        audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "worker_1"},
        authority=root_tok,
        issued_at=clock.now,
    )
    late_conf_v = _make_delivery(
        trust,
        late_conf_signed,
        receiver=Receiver(INSTALLATION, TEAM, "agent", "worker_1", worker_id.runtime, agent_role="worker"),
        receiver_scope=f"agent:{TEAM}:worker_1",
        now=clock.now,
    ).verified
    assert await coordinator.handle_custody_confirmed(
        decode_custody_confirmed(late_conf_v, connection_class="connected"),
        late_conf_v,
        host_connection_class="connected",
        person_resolver=lambda _ref: "usr_alice",
    ) == "stale"
    assert manager.get_task_info("sub_c29").awaiting_custody is True
    assert confirmed == []

    # Attempt 1's delayed custody.moved (token=1, seq=2) must also be discarded and must NOT drop attempt 2.
    late_moved_signed = sign_durable_frame(
        identity=ts_id,
        kind="custody.moved",
        team=TEAM,
        body={"task_id": "sub_c29", "custody_token": 1, "sequence": 2, "reason": "claimed_elsewhere"},
        audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "worker_1"},
        issued_at=clock.now,
    )
    late_moved_v = _make_delivery(
        trust,
        late_moved_signed,
        receiver=Receiver(INSTALLATION, TEAM, "agent", "worker_1", worker_id.runtime, agent_role="worker"),
        receiver_scope=f"agent:{TEAM}:worker_1",
        now=clock.now,
    ).verified
    assert await coordinator.handle_custody_moved(decode_custody_moved(late_moved_v)) == "stale"
    assert manager.get_task_info("sub_c29") is not None
    assert manager.get_task_info("sub_c29").awaiting_custody is True

    # Attempt 2's genuine custody.confirmed (token=2, seq=3) confirms cleanly with token=2.
    conf2_signed = sign_durable_frame(
        identity=ts_id,
        kind="custody.confirmed",
        team=TEAM,
        body={
            "task_id": "sub_c29",
            "custody_token": 2,
            "sequence": 3,
            "reason": "claimed",
            "custody_window": {"renewed_by": "host_record", "seconds": 300},
        },
        audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "worker_1"},
        authority=root_tok,
        issued_at=clock.now,
    )
    conf2_v = _make_delivery(
        trust,
        conf2_signed,
        receiver=Receiver(INSTALLATION, TEAM, "agent", "worker_1", worker_id.runtime, agent_role="worker"),
        receiver_scope=f"agent:{TEAM}:worker_1",
        now=clock.now,
    ).verified
    assert await coordinator.handle_custody_confirmed(
        decode_custody_confirmed(conf2_v, connection_class="connected"),
        conf2_v,
        host_connection_class="connected",
        person_resolver=lambda _ref: "usr_alice",
    ) == "confirmed"
    info2 = manager.get_task_info("sub_c29")
    assert info2 is not None and info2.awaiting_custody is False and info2.custody_token == 2
    assert confirmed == ["sub_c29"]
    await coordinator.close()


@pytest.mark.asyncio
async def test_f7_custody_coordinator_routes_task_manager_mutations_through_operations_runtime(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """F7 (CON-1/GEN-6/FA-11): Protocol1CustodyCoordinator runs all TaskManager reads and mutations
    inside task_manager.operations_runtime (BlockingIOLane), never directly on the event loop."""

    clock = _FakeClock(NOW)
    env = _build_identities(tmp_path / "trust", clock)
    trust, ts_id, gw_id, worker_id = env["trust"], env["ts"], env["gw"], env["worker"]
    storage = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "f7.db")))
    manager = TaskManager(storage_settings=storage)
    manager.set_owner_identity("worker_1", "Worker 1", TEAM, "Researcher")
    manager.add_task(
        Task(task_id="task_f7_1", parent_task_id="root_f7", task_type=MessageMetaType.REQUEST, problem_statement="Work 1"),
        MessageHeader(from_agent_id="lead_1", to_routing_path="worker_1", response_routing_key="lead_1"),
        MessageMeta(from_agent_name="lead_1"),
        owner_person_id="usr_alice",
        protocol1_custody=True,
        awaiting_custody=True,
        awaiting_custody_since=format_timestamp(clock.now),
        protocol1_root_task_id="root_f7",
        protocol1_origin="delegation",
    )

    inside_flags: list[bool] = []
    orig_persist = manager.runtime_snapshot_coordinator._persist_runtime_state

    def _spy_persist(*args: Any, **kwargs: Any) -> None:
        inside_flags.append(manager.operations_runtime.inside_operation())
        orig_persist(*args, **kwargs)

    monkeypatch.setattr(manager.runtime_snapshot_coordinator, "_persist_runtime_state", _spy_persist)

    coordinator = Protocol1CustodyCoordinator(
        agent_id="worker_1",
        task_manager=manager,
        on_timeout_handback=AsyncMock(),
        ack_wait_seconds=60.0,
        clock=lambda: clock.now,
    )
    root_tok = root_task_token(
        gw_id, team=TEAM, person_ref="p-alice11111111111111111", root_task_id="root_f7", request_id="req_f7", issued=clock.now
    )
    conf_signed = sign_durable_frame(
        identity=ts_id,
        kind="custody.confirmed",
        team=TEAM,
        body={
            "task_id": "task_f7_1",
            "custody_token": 1,
            "sequence": 1,
            "reason": "claimed",
            "custody_window": {"renewed_by": "host_record", "seconds": 300},
        },
        audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "worker_1"},
        authority=root_tok,
        issued_at=clock.now,
    )
    conf_v = _make_delivery(
        trust,
        conf_signed,
        receiver=Receiver(INSTALLATION, TEAM, "agent", "worker_1", worker_id.runtime, agent_role="worker"),
        receiver_scope=f"agent:{TEAM}:worker_1",
        now=clock.now,
    ).verified
    res = await coordinator.handle_custody_confirmed(
        decode_custody_confirmed(conf_v, connection_class="connected"),
        conf_v,
        host_connection_class="connected",
        person_resolver=lambda _ref: "usr_alice",
    )
    assert res == "confirmed"
    assert inside_flags and all(inside_flags)

    # Moved drop also executes inside operations_runtime.
    inside_flags.clear()
    moved_signed = sign_durable_frame(
        identity=ts_id,
        kind="custody.moved",
        team=TEAM,
        body={"task_id": "task_f7_1", "custody_token": 1, "sequence": 2, "reason": "claimed_elsewhere"},
        audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "worker_1"},
        issued_at=clock.now,
    )
    moved_v = _make_delivery(
        trust,
        moved_signed,
        receiver=Receiver(INSTALLATION, TEAM, "agent", "worker_1", worker_id.runtime, agent_role="worker"),
        receiver_scope=f"agent:{TEAM}:worker_1",
        now=clock.now,
    ).verified
    assert await coordinator.handle_custody_moved(decode_custody_moved(moved_v)) == "dropped"
    assert inside_flags and all(inside_flags)
    await coordinator.close()


@pytest.mark.asyncio
async def test_f8_pool_receiver_uses_when_ready_and_wind_down_stops_pool_rx(tmp_path: Path) -> None:
    """F8 (CON-3): build_pool_receiver configures FetchPolicy.WHEN_READY and
    lease_loss_wind_down._leave_shared_queue stops pool_rx immediately."""

    from custom_agents.lease_loss_wind_down import _leave_shared_queue
    from custom_transport.base import FetchPolicy

    clock = _FakeClock(NOW)
    env = _build_identities(tmp_path / "trust", clock)
    worker_id = env["worker"]
    storage = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "f8.db")))
    outbox = Protocol1DurableOutbox(
        repository=Protocol1DurableOutboxRepository(storage),
        js=SimpleNamespace(),
        identity_provider=lambda: worker_id,
        owner_scope=f"host:{TEAM}:worker-host-1",
        clock=clock,
    )
    bridge = AgentProtocol1WorkBridge(
        team_id=TEAM,
        agent_id="worker_1",
        agent_role="worker",
        pool_agent_type="Researcher",
        outbox=outbox,
        replay_ledger=Protocol1ReplayLedger(storage, receiver_scope=f"agent:{TEAM}:worker_1"),
        identity_provider=lambda: worker_id,
        on_task_request=AsyncMock(return_value=ReplayStatus.NEW),
        owns_outbox_drainer=False,
        clock=clock,
    )
    pool_rx = bridge.build_pool_receiver(
        js=SimpleNamespace(),
        live=SimpleNamespace(),
        dead_letter_setter=SimpleNamespace(),  # type: ignore[arg-type]
        installation=INSTALLATION,
        runtime_id=worker_id.runtime,
    )
    assert pool_rx is not None
    assert pool_rx.spec.policy is FetchPolicy.WHEN_READY

    stopped_pool = []

    class _FakePoolRx:
        async def stop(self) -> None:
            stopped_pool.append(True)

    bridge._active_pool_rx = _FakePoolRx()  # type: ignore[assignment]
    bridge._active_pool_loop = asyncio.get_running_loop()

    fake_adapter = SimpleNamespace(unsubscribe_consumer_role=AsyncMock(return_value=0))
    worker_stub = SimpleNamespace(
        id="worker_1",
        _ensure_nats_transport_adapter=lambda: fake_adapter,
        _protocol1_work_bridge=bridge,
        _logger=logging.getLogger("test.f8"),
    )
    await _leave_shared_queue(worker_stub)
    assert stopped_pool == [True]
    assert bridge._active_pool_rx is None
    assert bridge._pool_stopped is True


@pytest.mark.asyncio
async def test_f10_f21_startup_rearm_timestamps_timeout_order_and_transient_bind_retry(
    tmp_path: Path,
) -> None:
    """F10 (FA-1/FA-6/CON-6) & F21 (FA-7):
    - awaiting_custody_since parses both Z and +00:00 ISO-8601 timestamps without resetting deadlines;
    - _on_confirmation_timeout enqueues task.handback BEFORE dropping local task so failures keep disk state;
    - rearm_awaiting_tasks_if_ready is safe before host join and runs cleanly once bridge binds;
    - transient bind errors in AgentProtocol1WorkBridge.run() while stop is unset preserve armed timers."""

    clock = _FakeClock(NOW)
    env = _build_identities(tmp_path / "trust", clock)
    worker_id = env["worker"]
    storage = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "f10_f21.db")))
    manager = TaskManager(storage_settings=storage)
    manager.set_owner_identity("worker_1", "Worker 1", TEAM, "Researcher")

    # 1. Expired +00:00 timestamp (120s old vs 60s ack_wait) times out instead of resetting to 60s.
    expired_plus00 = (clock.now - timedelta(seconds=120)).isoformat()
    assert "+00:00" in expired_plus00
    manager.add_task(
        Task(task_id="task_f10_exp", parent_task_id="root_f10", task_type=MessageMetaType.REQUEST, problem_statement="Expired"),
        MessageHeader(from_agent_id="lead_1", to_routing_path="worker_1", response_routing_key="lead_1"),
        MessageMeta(from_agent_name="lead_1"),
        owner_person_id="usr_alice",
        protocol1_custody=True,
        awaiting_custody=True,
        awaiting_custody_since=expired_plus00,
        protocol1_root_task_id="root_f10",
        protocol1_origin="delegation",
    )

    # First: if send_task_handback fails, the task MUST remain in TaskManager and active_task_runtime!
    fail_once = [True]
    handback_calls: list[tuple[str, str, str]] = []

    async def _flaky_handback(tid: str, r_target: str, r_id: str) -> None:
        if fail_once[0]:
            fail_once[0] = False
            raise RuntimeError("host not joined yet")
        handback_calls.append((tid, r_target, r_id))

    coord = Protocol1CustodyCoordinator(
        agent_id="worker_1",
        task_manager=manager,
        on_timeout_handback=_flaky_handback,
        ack_wait_seconds=60.0,
        clock=lambda: clock.now,
    )
    with pytest.raises(RuntimeError, match="host not joined yet"):
        await coord.rearm_awaiting_tasks_on_startup()
    assert manager.get_task_info("task_f10_exp") is not None
    assert len(manager.runtime_state_store.load_task_runtime_by_owner("worker_1")) == 1

    # Second attempt succeeds: handback sent and task dropped.
    rearmed = await coord.rearm_awaiting_tasks_on_startup()
    assert rearmed == 0
    assert handback_calls == [("task_f10_exp", "agent", "lead_1")]
    assert manager.get_task_info("task_f10_exp") is None

    # 2. F21 (FA-7): Transient bind failure while stop is unset keeps armed confirmation timer alive.
    manager.add_task(
        Task(task_id="task_f21", parent_task_id="root_f21", task_type=MessageMetaType.REQUEST, problem_statement="Active wait"),
        MessageHeader(from_agent_id="lead_1", to_routing_path="worker_1", response_routing_key="lead_1"),
        MessageMeta(from_agent_name="lead_1"),
        owner_person_id="usr_alice",
        protocol1_custody=True,
        awaiting_custody=True,
        awaiting_custody_since=format_timestamp(clock.now),
        protocol1_root_task_id="root_f21",
        protocol1_origin="delegation",
    )
    await coord.register_awaiting_task("task_f21", reply_target="agent", reply_id="lead_1", arm_timer=True)
    assert coord.active_timer_count == 1

    outbox = Protocol1DurableOutbox(
        repository=Protocol1DurableOutboxRepository(storage),
        js=SimpleNamespace(),
        identity_provider=lambda: worker_id,
        owner_scope=f"host:{TEAM}:worker-host-1",
        clock=clock,
    )
    bridge = AgentProtocol1WorkBridge(
        team_id=TEAM,
        agent_id="worker_1",
        agent_role="worker",
        outbox=outbox,
        replay_ledger=Protocol1ReplayLedger(storage, receiver_scope=f"agent:{TEAM}:worker_1"),
        identity_provider=lambda: worker_id,
        on_task_request=AsyncMock(return_value=ReplayStatus.NEW),
        custody_coordinator=coord,
        owns_outbox_drainer=False,
        clock=clock,
    )
    # Before bridge.run() sets _session_ready, rearm_awaiting_tasks_if_ready is a safe no-op.
    assert await bridge.rearm_awaiting_tasks_if_ready() == 0

    class _FailingRx:
        async def start(self) -> None:
            raise RuntimeError("transient JetStream consumer NotFoundError")

        async def stop(self) -> None:
            return None

    bridge.build_receivers = lambda **_kw: (_FailingRx(), _FailingRx())  # type: ignore[method-assign]
    bridge.build_pool_receiver = lambda **_kw: None  # type: ignore[method-assign]
    fake_host = SimpleNamespace(
        nc=SimpleNamespace(jetstream=lambda: SimpleNamespace()),
        live=SimpleNamespace(identity=worker_id),
        identity=worker_id,
        trust=SimpleNamespace(partition_count=8),
        dead_letter_setter=lambda: SimpleNamespace(),
        refresh_trust=lambda: None,
    )
    stop = asyncio.Event()
    with pytest.raises(RuntimeError, match="transient JetStream"):
        await bridge.run(fake_host, stop)
    assert stop.is_set() is False
    assert coord.active_timer_count == 1
    await coord.close()


@pytest.mark.asyncio
async def test_f12_f24_timeout_handback_cancels_claim_handles_early_queued_compensates_and_fixes_con7(
    tmp_path: Path,
) -> None:
    """F12 (GEN-3/FA-4/CON-5) & F24 (CON-7):
    - send_task_handback(not_started, custody_token=None) cancels unsent task.claimed outbox rows;
    - team_services accepts early not_started handback on STATE_QUEUED from an eligible claimant so
      a delayed task.claimed is rejected with claimed_elsewhere;
    - late custody.confirmed after local timeout emits a compensating task.handback with custody_token;
    - DeferDelivery scales exponentially across retries so 20 deliveries span >5 minutes;
    - attempt-2 fresh handback from same worker raises DeferDelivery instead of being silently dropped."""

    clock = _FakeClock(NOW)
    env = _build_identities(tmp_path / "trust", clock)
    trust, ts_id, gw_id, worker_id = env["trust"], env["ts"], env["gw"], env["worker"]
    storage = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "f12_f24.db")))
    outbox_repo = Protocol1DurableOutboxRepository(storage)
    custody_repo = TeamCustodyRepository(storage)
    del_repo = DelegatedTaskRepository(storage)

    # 1. Backed-off task.claimed in outbox is cancelled when timeout send_task_handback runs.
    fail_publish = [True]
    published_kinds: list[str] = []

    class _ToggleJS:
        async def publish(self, subject: str, payload: bytes, *, headers: Any = None, timeout: Any = None) -> SimpleNamespace:
            _ = (subject, headers, timeout)
            if fail_publish[0]:
                raise RuntimeError("brief NATS outage")
            doc = json.loads(payload.decode("utf-8"))
            published_kinds.append(doc["kind"])
            return SimpleNamespace(stream="UA1_TEST", seq=len(published_kinds))

    worker_outbox = Protocol1DurableOutbox(
        repository=outbox_repo,
        js=_ToggleJS(),
        identity_provider=lambda: worker_id,
        owner_scope=f"host:{TEAM}:worker-host-1",
        clock=clock,
    )
    bridge = AgentProtocol1WorkBridge(
        team_id=TEAM,
        agent_id="worker_1",
        agent_role="worker",
        outbox=worker_outbox,
        replay_ledger=Protocol1ReplayLedger(storage, receiver_scope=f"agent:{TEAM}:worker_1"),
        identity_provider=lambda: worker_id,
        on_task_request=AsyncMock(return_value=ReplayStatus.NEW),
        team_lead_id_provider=lambda: "lead_1",
        owns_outbox_drainer=False,
        clock=clock,
    )
    claim_res = await bridge.send_task_claimed(task_id="task_f12_1", reply_target="agent", reply_id="lead_1")
    assert claim_res.published is False
    assert outbox_repo.count_pending(worker_outbox.owner_scope) == 1

    fail_publish[0] = False
    hb_res = await bridge.send_task_handback(
        task_id="task_f12_1",
        disposition="not_started",
        reason=CONFIRMATION_TIMEOUT_REASON,
        reply_target="agent",
        reply_id="lead_1",
    )
    assert hb_res.published is True
    assert published_kinds == ["task.handback", "task.handback"]
    # The backed-off task.claimed was cancelled and never published!
    assert outbox_repo.count_pending(worker_outbox.owner_scope) == 0

    # 2. Early not_started handback on STATE_QUEUED transitions row -> STATE_HANDED_BACK and blocks late claim.
    custody_repo.record_task_request_copy(
        NewTaskCustodyRequest(
            team_id=TEAM,
            task_id="task_f12_2",
            root_task_id="root_f12",
            parent_task_id="root_f12",
            request_id="req_f12",
            task_number=1,
            origin="delegation",
            requester_id="lead_1",
            requester_target="agent",
            target_kind="pool",
            target_id="Researcher",
            dispatch_message_id="msg_f12_1",
            authority_token=None,
            person_ref="p-alice11111111111111111",
            schedule_id=None,
            objective_id=None,
            copy_expires_at=clock.now + timedelta(minutes=10),
            now=clock.now,
        )
    )
    early_hb = custody_repo.record_task_handback_copy(
        team_id=TEAM,
        task_id="task_f12_2",
        sender_agent_id="worker_1",
        disposition="not_started",
        handback_custody_token=None,
        reason=CONFIRMATION_TIMEOUT_REASON,
        handback_id="hb_f12_1",
        sender_roles=frozenset({"worker_host"}),
        sender_agent_types=frozenset({"Researcher"}),
        sender_agent_type="Researcher",
        sender_session_role="worker",
        now=clock.now + timedelta(seconds=60),
    )
    assert early_hb.applied is True and early_hb.record is not None
    assert early_hb.record.state == STATE_HANDED_BACK
    assert early_hb.record.prior_holder_agent_id == "worker_1"
    assert early_hb.record.last_handback_id == "hb_f12_1"

    delayed_claim = custody_repo.process_claim(
        team_id=TEAM,
        task_id="task_f12_2",
        claimant_agent_id="worker_1",
        claimant_runtime_id=worker_id.runtime,
        claimant_agent_type="Researcher",
        claimant_roles=frozenset({"worker_host"}),
        claimant_agent_types=frozenset({"Researcher"}),
        claimant_session_role="worker",
        custody_window={"renewed_by": "host_record", "seconds": 300},
        now=clock.now + timedelta(seconds=61),
    )
    assert delayed_claim.decision == "claimed_elsewhere"

    # 3. F24 (CON-7): Redispatch attempt 2 -> same worker_1 sends fresh attempt-2 handback H2 while STATE_QUEUED ->
    # verify_requester_task_handback raises DeferDelivery (NOT False), while redelivered H1 returns False!
    custody_repo.record_task_request_copy(
        NewTaskCustodyRequest(
            team_id=TEAM,
            task_id="task_f12_2",
            root_task_id="root_f12",
            parent_task_id="root_f12",
            request_id="req_f12",
            task_number=1,
            origin="delegation",
            requester_id="lead_1",
            requester_target="agent",
            target_kind="pool",
            target_id="Researcher",
            dispatch_message_id="msg_f12_2",
            authority_token=None,
            person_ref="p-alice11111111111111111",
            schedule_id=None,
            objective_id=None,
            copy_expires_at=clock.now + timedelta(minutes=20),
            now=clock.now + timedelta(seconds=62),
            has_reassignment=True,
            reassignment_prior_holder="worker_1",
            reassignment_handback_id="hb_f12_1",
        )
    )
    dup_h1 = DecodedTaskHandback(
        handback_id="hb_f12_1",
        task_id="task_f12_2",
        disposition="not_started",
        launch_id="host-worker_1",
        reason=CONFIRMATION_TIMEOUT_REASON,
        custody_token=None,
        interrupted_at=None,
        scheduler_errors=(),
        actions=(),
        sender_agent_id="worker_1",
        sender_runtime_id=worker_id.runtime,
    )
    assert verify_requester_task_handback(custody_repo, del_repo, team_id=TEAM, decoded=dup_h1) is False

    fresh_h2 = DecodedTaskHandback(
        handback_id="hb_f12_2_fresh",
        task_id="task_f12_2",
        disposition="not_started",
        launch_id="host-worker_1",
        reason=CONFIRMATION_TIMEOUT_REASON,
        custody_token=None,
        interrupted_at=None,
        scheduler_errors=(),
        actions=(),
        sender_agent_id="worker_1",
        sender_runtime_id=worker_id.runtime,
    )
    with pytest.raises(DeferDelivery):
        verify_requester_task_handback(custody_repo, del_repo, team_id=TEAM, decoded=fresh_h2)

    # 4. Late custody.confirmed arriving after local timeout emits compensating task.handback(custody_token=1).
    manager = TaskManager(storage_settings=storage)
    manager.set_owner_identity("worker_1", "Worker 1", TEAM, "Researcher")
    manager.add_task(
        Task(task_id="task_f12_comp", parent_task_id="root_f12", task_type=MessageMetaType.REQUEST, problem_statement="Comp"),
        MessageHeader(from_agent_id="lead_1", to_routing_path="worker_1", response_routing_key="lead_1"),
        MessageMeta(from_agent_name="lead_1"),
        owner_person_id="usr_alice",
        protocol1_custody=True,
        awaiting_custody=True,
        awaiting_custody_since=format_timestamp(clock.now),
        protocol1_root_task_id="root_f12",
        protocol1_origin="delegation",
    )
    comp_calls: list[tuple[str, str, str, int]] = []

    async def _on_comp(tid: str, r_target: str, r_id: str, token: int) -> None:
        comp_calls.append((tid, r_target, r_id, token))

    coord = Protocol1CustodyCoordinator(
        agent_id="worker_1",
        task_manager=manager,
        on_timeout_handback=AsyncMock(),
        on_compensating_handback=_on_comp,
        ack_wait_seconds=60.0,
        clock=lambda: clock.now,
    )
    await coord.register_awaiting_task("task_f12_comp", reply_target="agent", reply_id="lead_1", arm_timer=False)
    assert await coord._on_confirmation_timeout("task_f12_comp") is True

    root_tok = root_task_token(
        gw_id, team=TEAM, person_ref="p-alice11111111111111111", root_task_id="root_f12", request_id="req_f12", issued=clock.now
    )
    late_conf = sign_durable_frame(
        identity=ts_id,
        kind="custody.confirmed",
        team=TEAM,
        body={
            "task_id": "task_f12_comp",
            "custody_token": 1,
            "sequence": 1,
            "reason": "claimed",
            "custody_window": {"renewed_by": "host_record", "seconds": 300},
        },
        audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "worker_1"},
        authority=root_tok,
        issued_at=clock.now,
    )
    late_v = _make_delivery(
        trust,
        late_conf,
        receiver=Receiver(INSTALLATION, TEAM, "agent", "worker_1", worker_id.runtime, agent_role="worker"),
        receiver_scope=f"agent:{TEAM}:worker_1",
        now=clock.now,
    ).verified
    assert (
        await coord.handle_custody_confirmed(
            decode_custody_confirmed(late_v, connection_class="connected"),
            late_v,
            host_connection_class="connected",
            person_resolver=lambda _ref: "usr_alice",
        )
        == "stale"
    )
    assert comp_calls == [("task_f12_comp", "agent", "lead_1", 1)]

    # 5. Progressive DeferDelivery delay spans > 5 minutes across 19 deferrals (max_deliveries=20).
    defer_err = DeferDelivery(0.25, reason="waiting")
    delays = [defer_err.delay_for_delivery(attempt) for attempt in range(1, 20)]
    assert delays[0] == pytest.approx(0.25)
    assert delays[1] == pytest.approx(0.50)
    assert delays[2] == pytest.approx(1.00)
    assert delays[-1] == pytest.approx(30.0)
    assert sum(delays) > 300.0
    await coord.close()


@pytest.mark.asyncio
async def test_f19_delegated_blob_offloading_respects_utf8_byte_budget_on_request_result_and_answer(
    tmp_path: Path,
) -> None:
    """F19 (EVA-4): Delegated task.request, task.result, and task.answer offload to UA1_BLOBS
    when either >32,768 chars OR multi-byte UTF-8 JSON bytes exceed the inline byte budget."""

    from custom_transport.protocol1.work_blobs import (
        decode_long_text_blob,
        decode_root_request_blob,
    )

    clock = _FakeClock(NOW)
    env = _build_identities(tmp_path / "trust", clock)
    gw_id, lead_id, lead_agent = env["gw"], env["lead"], env["lead_agent"]
    storage = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "f19.db")))
    outbox_repo = Protocol1DurableOutboxRepository(storage)
    published: list[tuple[str, dict[str, Any]]] = []
    blobs: dict[str, bytes] = {}

    class _FakeBlobStore:
        async def put(self, data: bytes, *, media_type: str, owner: Any, name: str) -> dict[str, Any]:
            _ = owner
            digest = sha256_unpadded(data)
            blobs[digest] = data
            return {
                "sha256": digest,
                "size": len(data),
                "media_type": media_type,
                "name": name,
            }

        async def get(self, ref: Any, *, max_bytes: int = 0) -> bytes:
            _ = max_bytes
            return blobs[ref["sha256"]]

    class _CaptureJS:
        async def publish(self, subject: str, payload: bytes, *, headers: Any = None, timeout: Any = None) -> SimpleNamespace:
            _ = (headers, timeout)
            published.append((subject, json.loads(payload.decode("utf-8"))))
            return SimpleNamespace(stream="UA1_TEST", seq=len(published))

    blob_store = _FakeBlobStore()
    outbox = Protocol1DurableOutbox(
        repository=outbox_repo,
        js=_CaptureJS(),
        identity_provider=lambda: lead_id,
        owner_scope=f"host:{TEAM}:lead-host-1",
        clock=clock,
    )
    bridge = AgentProtocol1WorkBridge(
        team_id=TEAM,
        agent_id=lead_agent,
        agent_role="lead",
        outbox=outbox,
        replay_ledger=Protocol1ReplayLedger(storage, receiver_scope=f"lead:{TEAM}"),
        identity_provider=lambda: lead_id,
        on_task_request=AsyncMock(return_value=ReplayStatus.NEW),
        blob_store=blob_store,  # type: ignore[arg-type]
        owns_outbox_drainer=False,
        clock=clock,
    )
    auth = root_task_token(
        gw_id, team=TEAM, person_ref="p-alice11111111111111111", root_task_id="root_f19", request_id="req_f19", issued=clock.now
    )

    # Construct multi-byte UTF-8 text whose char length is <= 32,768 (32,000 chars)
    # but whose UTF-8 JSON bytes exceed 180,000 (32,000 * 6 bytes for escaped/4-byte chars or \uXXXX -> >190KB)!
    # Note: 32,000 control-char-escaped or emoji (4 UTF-8 bytes = 128KB, + 20K escaped '\n' or '\x00' -> 6 bytes each).
    # Use 31,000 control characters '\x01' (each encodes in JSON as '\u0001' = 6 bytes -> 186,000 bytes > 180,000!)
    # while len(text) == 31,000 <= 32,768!
    heavy_utf8_text = ("\x01" * 31_000) + "END"
    assert len(heavy_utf8_text) <= 32_768

    # 1. Schedule-origin task.request offloads to work.root_request blob and round-trips,
    # while lead delegation (origin="delegation") refuses oversized instructions instead of
    # clobbering work.root_request (Phase 4 Step 4 C05 / CG-4).
    req_task = Task(
        task_id="task_f19_req",
        parent_task_id="root_f19",
        task_type=MessageMetaType.REQUEST,
        problem_statement=heavy_utf8_text,
    )
    with pytest.raises(ValueError, match="inline frame budget"):
        await bridge.send_delegated_task_request(
            task=req_task,
            target_kind="agent",
            target_id="worker_1",
            root_task_id="root_f19",
            origin="delegation",
            reply_target="agent",
            reply_id=lead_agent,
            authority=auth,
        )
    await bridge.send_delegated_task_request(
        task=req_task,
        target_kind="agent",
        target_id="worker_1",
        root_task_id="root_f19",
        origin="schedule_run",
        reply_target="agent",
        reply_id=lead_agent,
        authority=auth,
    )
    req_frame = [doc for subj, doc in published if ".work.agent." in subj][-1]
    req_blob_ref = req_frame["body"]["work"].get("root_request")
    assert req_blob_ref is not None
    restored_instr, _ = await decode_root_request_blob(blob_store, req_blob_ref)  # type: ignore[arg-type]
    assert restored_instr == heavy_utf8_text

    # 2. Delegated task.result (from worker back up to lead) offloads to outcome.answer.text_file blob and round-trips!
    worker_id = env["worker"]
    worker_outbox = Protocol1DurableOutbox(
        repository=outbox_repo,
        js=_CaptureJS(),
        identity_provider=lambda: worker_id,
        owner_scope=f"host:{TEAM}:worker-host-1",
        clock=clock,
    )
    worker_bridge = AgentProtocol1WorkBridge(
        team_id=TEAM,
        agent_id="worker_1",
        agent_role="worker",
        outbox=worker_outbox,
        replay_ledger=Protocol1ReplayLedger(storage, receiver_scope=f"worker:{TEAM}:worker_1"),
        identity_provider=lambda: worker_id,
        on_task_request=AsyncMock(return_value=ReplayStatus.NEW),
        blob_store=blob_store,  # type: ignore[arg-type]
        team_lead_id_provider=lambda: lead_agent,
        owns_outbox_drainer=False,
        clock=clock,
    )
    published.clear()
    res_task = Task(
        task_id="task_f19_res",
        parent_task_id="root_f19",
        task_type=MessageMetaType.RESPONSE,
        problem_statement="Work",
        task_state=[(ProgressState.COMPLETED, format_timestamp(clock.now))],
        answer=TaskAnswer(answer=heavy_utf8_text),
    )
    await worker_bridge.send_delegated_task_result(
        task=res_task,
        requester_agent_id=lead_agent,
        custody_version=1,
        authority=auth,
    )
    res_frame = [doc for _subj, doc in published if doc.get("kind") == "task.result"][-1]
    res_ans = res_frame["body"]["outcome"]["answer"]
    assert res_ans["form"] == "file" and "text_file" in res_ans
    restored_res = await decode_long_text_blob(blob_store, res_ans["text_file"])  # type: ignore[arg-type]
    assert restored_res == heavy_utf8_text

    # 3. Agent-to-agent task.answer offloads to body.text_file blob and round-trips!
    published.clear()
    await bridge.send_task_answer(
        recipient_agent_id="worker_1",
        question_id="q_f19_1",
        task_id="task_f19_res",
        text=heavy_utf8_text,
        authority=auth,
    )
    ans_frame = published[-1][1]
    assert "text_file" in ans_frame["body"] and "text" not in ans_frame["body"]
    restored_ans = await decode_long_text_blob(blob_store, ans_frame["body"]["text_file"])  # type: ignore[arg-type]
    assert restored_ans == heavy_utf8_text


@pytest.mark.asyncio
async def test_f22_confirmation_keeps_pool_root_gated_during_finalization_and_retries_on_error(
    tmp_path: Path,
) -> None:
    """F22 (FA-8/CON-8): on_before_confirm runs while awaiting_custody is still True (so
    next_ready_task cannot pick up an unfinalized pool root task), and transient failures in
    on_before_confirm or on_confirmed do not advance custody_sequence/_high_water_sequence."""

    from access_control.authority_verifier import AuthorityTokenVerifier
    from ua_kernel.person_roles import PERSON_ROLE_MEMBER
    from custom_messages.contracts.access_v2 import PersonStanding, TeamPersonV1
    from custom_agents.task_queue_safety import next_ready_task
    from storage.access_repository import AccessRepository

    clock = _FakeClock(NOW)
    env = _build_identities(tmp_path / "trust", clock)
    trust, ts_id, gw_id, worker_id = env["trust"], env["ts"], env["gw"], env["worker"]
    storage = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "f22.db")))
    access_repo = AccessRepository(storage)
    access_repo.record_person(
        TeamPersonV1(
            team_id=TEAM,
            person_id="usr_alice",
            person_ref="p-alice11111111111111111",
            standing=PersonStanding.ACTIVE,
            roles=(PERSON_ROLE_MEMBER,),
            changed_at_utc=clock.now,
        )
    )
    manager = TaskManager(storage_settings=storage)
    manager.runtime_state_store._repository._authority_verifier = AuthorityTokenVerifier(
        trust,
        people=access_repo,
        installation=INSTALLATION,
        clock=lambda: clock.now,
    )
    manager.set_owner_identity("worker_1", "Worker 1", TEAM, "Researcher")
    manager.add_task(
        Task(task_id="pool_root_f22", parent_task_id=None, task_type=MessageMetaType.REQUEST, problem_statement="Review"),
        MessageHeader(from_agent_id="lead_1", to_routing_path="worker_1", response_routing_key="lead_1"),
        MessageMeta(from_agent_name="lead_1"),
        owner_person_id=None,
        protocol1_custody=True,
        awaiting_custody=True,
        awaiting_custody_since=format_timestamp(clock.now),
        protocol1_root_task_id="pool_root_f22",
        protocol1_origin="schedule_run",
    )

    entered_before = asyncio.Event()
    release_before = asyncio.Event()
    before_calls = 0
    confirmed_calls = 0

    async def _before_confirm(tid: str) -> bool:
        nonlocal before_calls
        _ = tid
        before_calls += 1
        if before_calls == 1:
            entered_before.set()
            await release_before.wait()
            raise RuntimeError("transient finalizer failure")
        return True

    async def _on_confirmed(tid: str) -> None:
        nonlocal confirmed_calls
        _ = tid
        confirmed_calls += 1
        if confirmed_calls == 1:
            raise RuntimeError("transient post-confirm wakeup failure")

    coord = Protocol1CustodyCoordinator(
        agent_id="worker_1",
        task_manager=manager,
        on_timeout_handback=AsyncMock(),
        on_before_confirm=_before_confirm,
        on_confirmed=_on_confirmed,
        ack_wait_seconds=60.0,
        clock=lambda: clock.now,
    )
    root_tok = root_task_token(
        gw_id, team=TEAM, person_ref="p-alice11111111111111111", root_task_id="pool_root_f22", request_id="req_f22", issued=clock.now
    )
    conf_signed = sign_durable_frame(
        identity=ts_id,
        kind="custody.confirmed",
        team=TEAM,
        body={
            "task_id": "pool_root_f22",
            "custody_token": 1,
            "sequence": 1,
            "reason": "claimed",
            "custody_window": {"renewed_by": "host_record", "seconds": 300},
        },
        audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "worker_1"},
        authority=root_tok,
        issued_at=clock.now,
    )
    conf_v = _make_delivery(
        trust,
        conf_signed,
        receiver=Receiver(INSTALLATION, TEAM, "agent", "worker_1", worker_id.runtime, agent_role="worker"),
        receiver_scope=f"agent:{TEAM}:worker_1",
        now=clock.now,
    ).verified
    decoded = decode_custody_confirmed(conf_v, connection_class="connected")

    # Attempt 1: while on_before_confirm is suspended, next_ready_task MUST return None!
    t1 = asyncio.create_task(
        coord.handle_custody_confirmed(
            decoded, conf_v, host_connection_class="connected", person_resolver=lambda _r: "usr_alice"
        )
    )
    await asyncio.wait_for(entered_before.wait(), timeout=2.0)
    assert next_ready_task(manager) is None
    release_before.set()
    with pytest.raises(RuntimeError, match="transient finalizer failure"):
        await t1
    # Task is still awaiting_custody and sequence is still 0.
    assert manager.get_task_info("pool_root_f22").awaiting_custody is True
    assert manager.get_task_info("pool_root_f22").custody_sequence == 0

    # Attempt 2: on_before_confirm succeeds, awaiting_custody becomes False, then on_confirmed raises transiently.
    with pytest.raises(RuntimeError, match="transient post-confirm wakeup failure"):
        await coord.handle_custody_confirmed(
            decoded, conf_v, host_connection_class="connected", person_resolver=lambda _r: "usr_alice"
        )
    assert manager.get_task_info("pool_root_f22").custody_sequence == 0

    # Attempt 3 (redelivery): retries cleanly instead of returning 'stale', succeeds, and advances sequence=1!
    res3 = await coord.handle_custody_confirmed(
        decoded, conf_v, host_connection_class="connected", person_resolver=lambda _r: "usr_alice"
    )
    assert res3 == "confirmed"
    assert confirmed_calls == 2
    assert manager.get_task_info("pool_root_f22").awaiting_custody is False
    assert manager.get_task_info("pool_root_f22").custody_sequence == 1
    assert next_ready_task(manager) == "pool_root_f22"

    # Attempt 4 (duplicate after success): now returns 'stale'.
    assert (
        await coord.handle_custody_confirmed(
            decoded, conf_v, host_connection_class="connected", person_resolver=lambda _r: "usr_alice"
        )
        == "stale"
    )
    await coord.close()


def test_f26_sec4_sec5_recipient_role_and_cancelled_custody_refusal(tmp_path: Path) -> None:
    """F26 (SEC-4) & SEC-5 item 2: Non-lead unrelated specialist workers refuse task.report(worker_result),
    blocking escalation task.question, and delegated task.result; cancelled custody rows are refused."""

    clock = _FakeClock(NOW)
    storage = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "f26.db")))
    custody_repo = TeamCustodyRepository(storage)
    del_repo = DelegatedTaskRepository(storage)

    custody_repo.record_task_request_copy(
        NewTaskCustodyRequest(
            team_id=TEAM,
            task_id="sub_f26",
            root_task_id="root_f26",
            parent_task_id="root_f26",
            request_id="req_f26",
            task_number=1,
            origin="delegation",
            requester_id="lead_1",
            requester_target="agent",
            target_kind="agent",
            target_id="researcher_2",
            dispatch_message_id="msg_f26_1",
            authority_token=None,
            person_ref="p-victim111111111111111",
            schedule_id=None,
            objective_id=None,
            copy_expires_at=clock.now + timedelta(minutes=10),
            now=clock.now,
        )
    )
    custody_repo.process_claim(
        team_id=TEAM,
        task_id="sub_f26",
        claimant_agent_id="researcher_2",
        claimant_runtime_id="worker-host-1",
        claimant_agent_type="Researcher",
        claimant_roles=frozenset({"worker_host"}),
        claimant_agent_types=frozenset({"Researcher"}),
        claimant_session_role="worker",
        custody_window={"renewed_by": "host_record", "seconds": 300},
        now=clock.now,
    )

    # Unrelated non-lead specialist 'surveyor_1' refuses worker_result report, escalation question, and task.result!
    with pytest.raises(DeliveryRefused) as exc_rep:
        verify_report_or_question_holder(
            custody_repo,
            None,
            team_id=TEAM,
            task_id="sub_f26",
            sender_agent_id="researcher_2",
            receiver_agent_id="surveyor_1",
            receiver_is_lead=False,
            require_lead_receiver=True,
        )
    assert exc_rep.value.reason == "not_holder"

    with pytest.raises(DeliveryRefused) as exc_direct_q:
        verify_report_or_question_holder(
            custody_repo,
            None,
            team_id=TEAM,
            task_id="sub_f26",
            sender_agent_id="researcher_2",
            receiver_agent_id="surveyor_1",
            receiver_is_lead=False,
            require_lead_receiver=False,
        )
    assert exc_direct_q.value.reason == "not_holder"

    with pytest.raises(DeliveryRefused) as exc_res:
        verify_requester_task_result_holder(
            custody_repo,
            del_repo,
            team_id=TEAM,
            task_id="sub_f26",
            sender_agent_id="researcher_2",
            custody_token=1,
            receiver_agent_id="surveyor_1",
            receiver_is_lead=False,
        )
    assert exc_res.value.reason == "not_holder"

    # TeamLead ('lead_1', receiver_is_lead=True) is accepted cleanly.
    prov = verify_report_or_question_holder(
        custody_repo,
        None,
        team_id=TEAM,
        task_id="sub_f26",
        sender_agent_id="researcher_2",
        receiver_agent_id="lead_1",
        receiver_is_lead=True,
        require_lead_receiver=True,
    )
    assert prov.holder_agent_id == "researcher_2"
    assert (
        verify_requester_task_result_holder(
            custody_repo,
            del_repo,
            team_id=TEAM,
            task_id="sub_f26",
            sender_agent_id="researcher_2",
            custody_token=1,
            receiver_agent_id="lead_1",
            receiver_is_lead=True,
        )
        == "researcher_2"
    )

    # SEC-5 item 2: After departure stops and closes the row, even TeamLead refuses reports & results from former holder.
    depart_results = custody_repo.depart_person_tasks(
        team_id=TEAM, person_ref="p-victim111111111111111", now=clock.now + timedelta(seconds=5)
    )
    assert len(depart_results) == 1 and depart_results[0].action == "forwarded_to_holder"
    assert depart_results[0].record is not None and depart_results[0].record.stop_requested is True
    custody_repo.close_dead_holder_stop_requested(
        team_id=TEAM,
        task_id="sub_f26",
        expected_custody_token=depart_results[0].record.custody_token,
        expected_custody_sequence=depart_results[0].record.custody_sequence,
        now=clock.now + timedelta(seconds=6),
    )
    with pytest.raises(DeliveryRefused) as exc_dep_rep:
        verify_report_or_question_holder(
            custody_repo,
            None,
            team_id=TEAM,
            task_id="sub_f26",
            sender_agent_id="researcher_2",
            receiver_agent_id="lead_1",
            receiver_is_lead=True,
        )
    assert exc_dep_rep.value.reason == "not_holder"
    with pytest.raises(DeliveryRefused) as exc_dep_res:
        verify_requester_task_result_holder(
            custody_repo,
            del_repo,
            team_id=TEAM,
            task_id="sub_f26",
            sender_agent_id="researcher_2",
            custody_token=1,
            receiver_agent_id="lead_1",
            receiver_is_lead=True,
        )
    assert exc_dep_res.value.reason == "not_holder"


@pytest.mark.asyncio
async def test_c43_early_queued_timeout_handback_advances_custody_token_for_attempt2_same_worker(
    tmp_path: Path,
) -> None:
    """C43: Early queued not_started handback advances custody_token from 0 -> 1 so attempt 2
    claimed by the same worker issues custody_token=2 >= min_custody_token(2) and confirms cleanly."""

    from storage.team_custody_repository import STATE_FAILED

    clock = _FakeClock(NOW)
    env = _build_identities(tmp_path / "trust", clock)
    trust: TrustStore = env["trust"]
    gw_id: HostIdentity = env["gw"]
    ts_id: HostIdentity = env["ts"]
    worker_id: HostIdentity = env["worker"]
    storage = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "c43.db")))
    custody_repo = TeamCustodyRepository(storage)
    manager = TaskManager(storage_settings=storage)
    manager.set_owner_identity("worker_1", "Worker 1", TEAM, "Researcher")
    root_auth = root_task_token(
        gw_id,
        team=TEAM,
        person_ref="p-alice11111111111111111",
        root_task_id="root_c43",
        request_id="req_c43",
        issued=clock.now,
    )

    # 1. Attempt 1 dispatched to named worker_1 (STATE_QUEUED, custody_token=0).
    custody_repo.record_task_request_copy(
        NewTaskCustodyRequest(
            team_id=TEAM,
            task_id="task_c43",
            root_task_id="root_c43",
            parent_task_id="root_c43",
            request_id="req_c43",
            task_number=1,
            origin="delegation",
            requester_id="lead_1",
            requester_target="agent",
            target_kind="agent",
            target_id="worker_1",
            dispatch_message_id="msg_c43_1",
            authority_token=root_auth,
            person_ref="p-alice11111111111111111",
            schedule_id=None,
            objective_id=None,
            copy_expires_at=clock.now + timedelta(minutes=10),
            now=clock.now,
        )
    )

    # Worker admits attempt 1 locally (awaiting_custody=True), and times out BEFORE task.claimed reaches team_services.
    manager.add_task(
        Task(task_id="task_c43", parent_task_id="root_c43", task_type=MessageMetaType.REQUEST, problem_statement="Attempt 1"),
        MessageHeader(from_agent_id="lead_1", to_routing_path="worker_1", response_routing_key="lead_1"),
        MessageMeta(from_agent_name="lead_1"),
        owner_person_id="usr_alice",
        protocol1_custody=True,
        awaiting_custody=True,
        awaiting_custody_since=format_timestamp(clock.now),
        protocol1_root_task_id="root_c43",
        protocol1_origin="delegation",
    )

    early_handbacks: list[Any] = []

    async def _send_early_handback(tid: str, _rt: str, _rid: str) -> None:
        res = custody_repo.record_task_handback_copy(
            team_id=TEAM,
            task_id=tid,
            sender_agent_id="worker_1",
            disposition="not_started",
            handback_custody_token=None,
            reason=CONFIRMATION_TIMEOUT_REASON,
            handback_id="hb_c43_1",
            sender_roles=frozenset({"worker_host"}),
            sender_agent_types=frozenset({"Researcher"}),
            sender_agent_type="Researcher",
            sender_session_role="worker",
            now=clock.now + timedelta(seconds=60),
        )
        early_handbacks.append(res)

    confirmed: list[str] = []
    coord = Protocol1CustodyCoordinator(
        agent_id="worker_1",
        task_manager=manager,
        on_timeout_handback=_send_early_handback,
        on_confirmed=confirmed.append,
        ack_wait_seconds=0.02,
        clock=clock,
    )
    await coord.register_awaiting_task("task_c43", reply_target="agent", reply_id="lead_1", root_task_id="root_c43")
    await asyncio.sleep(0.08)

    assert len(early_handbacks) == 1
    hb = early_handbacks[0]
    assert hb.applied is True and hb.record is not None
    assert hb.record.state == STATE_HANDED_BACK
    assert hb.record.custody_token == 1
    assert manager.get_task_info("task_c43") is None

    # 2. Requester redispatches attempt 2 -> same worker_1 admits and claims it -> custody_token=2.
    custody_repo.record_task_request_copy(
        NewTaskCustodyRequest(
            team_id=TEAM,
            task_id="task_c43",
            root_task_id="root_c43",
            parent_task_id="root_c43",
            request_id="req_c43",
            task_number=1,
            origin="delegation",
            requester_id="lead_1",
            requester_target="agent",
            target_kind="agent",
            target_id="worker_1",
            dispatch_message_id="msg_c43_2",
            authority_token=root_auth,
            person_ref="p-alice11111111111111111",
            schedule_id=None,
            objective_id=None,
            copy_expires_at=clock.now + timedelta(minutes=20),
            now=clock.now + timedelta(seconds=65),
            has_reassignment=True,
            reassignment_prior_holder="worker_1",
            reassignment_handback_id="hb_c43_1",
        )
    )
    manager.add_task(
        Task(task_id="task_c43", parent_task_id="root_c43", task_type=MessageMetaType.REQUEST, problem_statement="Attempt 2"),
        MessageHeader(from_agent_id="lead_1", to_routing_path="worker_1", response_routing_key="lead_1"),
        MessageMeta(from_agent_name="lead_1"),
        owner_person_id="usr_alice",
        protocol1_custody=True,
        awaiting_custody=True,
        awaiting_custody_since=format_timestamp(clock.now + timedelta(seconds=65)),
        protocol1_root_task_id="root_c43",
        protocol1_origin="delegation",
    )
    await coord.register_awaiting_task(
        "task_c43",
        reply_target="agent",
        reply_id="lead_1",
        root_task_id="root_c43",
        fresh_admission=True,
        arm_timer=False,
    )
    claim2 = custody_repo.process_claim(
        team_id=TEAM,
        task_id="task_c43",
        claimant_agent_id="worker_1",
        claimant_runtime_id=worker_id.runtime,
        claimant_agent_type="Researcher",
        claimant_roles=frozenset({"worker_host"}),
        claimant_agent_types=frozenset({"Researcher"}),
        claimant_session_role="worker",
        custody_window={"renewed_by": "host_record", "seconds": 300},
        now=clock.now + timedelta(seconds=66),
    )
    assert claim2.decision == "confirmed" and claim2.record is not None
    assert claim2.record.custody_token == 2
    assert claim2.record.custody_sequence == 1

    conf_frame = sign_durable_frame(
        identity=ts_id,
        kind="custody.confirmed",
        team=TEAM,
        body={
            "task_id": "task_c43",
            "custody_token": claim2.record.custody_token,
            "sequence": claim2.record.custody_sequence,
            "reason": "claimed",
            "custody_window": {"renewed_by": "host_record", "seconds": 300},
        },
        audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "worker_1"},
        authority=root_auth,
        issued_at=clock.now + timedelta(seconds=66),
    )
    verified = _make_delivery(
        trust,
        conf_frame,
        receiver=Receiver(INSTALLATION, TEAM, "agent", "worker_1", worker_id.runtime, agent_role="worker"),
        receiver_scope=f"agent:{TEAM}:worker_1",
        now=clock.now + timedelta(seconds=66),
    ).verified
    outcome = await coord.handle_custody_confirmed(
        decode_custody_confirmed(verified, connection_class="connected"),
        verified,
        host_connection_class="connected",
        person_resolver=lambda pref: "usr_alice" if pref == "p-alice11111111111111111" else None,
    )
    assert outcome == "confirmed"
    info2 = manager.get_task_info("task_c43")
    assert info2 is not None and info2.awaiting_custody is False
    assert info2.custody_token == 2
    assert confirmed == ["task_c43"]

    # 3. Early queued edge-bound named-agent confirmation timeout (STATE_FAILED) also advances custody_token 0 -> 1.
    custody_repo.record_task_request_copy(
        NewTaskCustodyRequest(
            team_id=TEAM,
            task_id="task_c43_edge",
            root_task_id="task_c43_edge",
            parent_task_id=None,
            request_id="req_c43_edge",
            task_number=1,
            origin="person_request",
            requester_id="web",
            requester_target="edge",
            target_kind="agent",
            target_id="lead_1",
            dispatch_message_id="msg_c43_edge_1",
            authority_token=None,
            person_ref="p-alice11111111111111111",
            schedule_id=None,
            objective_id=None,
            copy_expires_at=clock.now + timedelta(minutes=10),
            now=clock.now,
        )
    )
    edge_early_hb = custody_repo.record_task_handback_copy(
        team_id=TEAM,
        task_id="task_c43_edge",
        sender_agent_id="lead_1",
        disposition="not_started",
        handback_custody_token=None,
        reason=CONFIRMATION_TIMEOUT_REASON,
        handback_id="hb_c43_edge_1",
        sender_roles=frozenset({"lead_host"}),
        sender_agent_types=frozenset(),
        sender_agent_type="TeamArchitect",
        sender_session_role="lead",
        now=clock.now + timedelta(seconds=60),
    )
    assert edge_early_hb.applied is True and edge_early_hb.record is not None
    assert edge_early_hb.record.state == STATE_FAILED
    assert edge_early_hb.record.custody_token == 1

    await coord.close()


@pytest.mark.asyncio
async def test_c45_confirmation_timeout_transient_handback_failure_rearms_and_recovers(
    tmp_path: Path,
) -> None:
    """C45: A transient failure in _on_timeout_handback re-arms a bounded retry timer instead of
    stranding the awaiting_custody task until restart, and stops cleanly on close()."""

    clock = _FakeClock(NOW)
    storage = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "c45.db")))
    manager = TaskManager(storage_settings=storage)
    manager.set_owner_identity("worker_1", "Worker 1", TEAM, "Researcher")
    manager.add_task(
        Task(task_id="task_c45", parent_task_id="root_c45", task_type=MessageMetaType.REQUEST, problem_statement="Retry"),
        MessageHeader(from_agent_id="lead_1", to_routing_path="worker_1", response_routing_key="lead_1"),
        MessageMeta(from_agent_name="lead_1"),
        owner_person_id="usr_alice",
        protocol1_custody=True,
        awaiting_custody=True,
        awaiting_custody_since=format_timestamp(clock.now),
        protocol1_root_task_id="root_c45",
        protocol1_origin="delegation",
    )

    attempts = [0]
    succeeded = asyncio.Event()
    dropped_events: list[tuple[str, str]] = []

    async def _flaky_handback(_tid: str, _rt: str, _rid: str) -> None:
        attempts[0] += 1
        if attempts[0] < 3:
            raise RuntimeError(f"transient db lock #{attempts[0]}")
        succeeded.set()

    coord = Protocol1CustodyCoordinator(
        agent_id="worker_1",
        task_manager=manager,
        on_timeout_handback=_flaky_handback,
        on_dropped=lambda tid, reason: dropped_events.append((tid, reason)),
        ack_wait_seconds=0.02,
        clock=clock,
    )
    await coord.register_awaiting_task("task_c45", reply_target="agent", reply_id="lead_1", root_task_id="root_c45")

    await asyncio.wait_for(succeeded.wait(), timeout=2.0)
    # Wait briefly for drop_unconfirmed_protocol1_task and timer cleanup after handback succeeds.
    for _ in range(50):
        if manager.get_task_info("task_c45") is None and coord.active_timer_count == 0:
            break
        await asyncio.sleep(0.01)

    assert attempts[0] == 3
    assert manager.get_task_info("task_c45") is None
    assert coord.active_timer_count == 0
    assert dropped_events == [("task_c45", CONFIRMATION_TIMEOUT_REASON)]

    # Verify close() prevents any further retry timers from being armed.
    manager.add_task(
        Task(task_id="task_c45_close", parent_task_id="root_c45", task_type=MessageMetaType.REQUEST, problem_statement="Close"),
        MessageHeader(from_agent_id="lead_1", to_routing_path="worker_1", response_routing_key="lead_1"),
        MessageMeta(from_agent_name="lead_1"),
        owner_person_id="usr_alice",
        protocol1_custody=True,
        awaiting_custody=True,
        awaiting_custody_since=format_timestamp(clock.now),
        protocol1_root_task_id="root_c45",
        protocol1_origin="delegation",
    )
    await coord.close()
    coord.arm_confirmation_timer("task_c45_close", delay_seconds=0.01)
    assert coord.active_timer_count == 0


@pytest.mark.asyncio
async def test_c46_stop_pool_receiver_during_pool_start_stops_pool_immediately(
    tmp_path: Path,
) -> None:
    """C46: If stop_pool_receiver() is called while await pool_rx.start() is suspended,
    AgentProtocol1WorkBridge.run() stops pool_rx immediately once start() returns."""

    clock = _FakeClock(NOW)
    env = _build_identities(tmp_path / "trust", clock)
    worker_id: HostIdentity = env["worker"]
    storage = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "c46.db")))
    outbox = Protocol1DurableOutbox(
        repository=Protocol1DurableOutboxRepository(storage),
        js=SimpleNamespace(),
        identity_provider=lambda: worker_id,
        owner_scope=f"host:{TEAM}:worker-host-1",
        clock=clock,
    )
    bridge = AgentProtocol1WorkBridge(
        team_id=TEAM,
        agent_id="worker_1",
        agent_role="worker",
        outbox=outbox,
        replay_ledger=Protocol1ReplayLedger(storage, receiver_scope=f"agent:{TEAM}:worker_1"),
        identity_provider=lambda: worker_id,
        on_task_request=AsyncMock(return_value=ReplayStatus.NEW),
        owns_outbox_drainer=False,
        clock=clock,
    )

    pool_start_entered = asyncio.Event()
    release_pool_start = asyncio.Event()
    pool_stop_called = asyncio.Event()
    pool_stop_count = [0]

    class _NoopRx:
        async def start(self) -> None:
            return None

        async def stop(self) -> None:
            return None

    class _SlowPoolRx:
        async def start(self) -> None:
            pool_start_entered.set()
            await release_pool_start.wait()

        async def stop(self) -> None:
            pool_stop_count[0] += 1
            pool_stop_called.set()

    bridge.build_receivers = lambda **_kw: (_NoopRx(), _NoopRx())  # type: ignore[method-assign]
    bridge.build_pool_receiver = lambda **_kw: _SlowPoolRx()  # type: ignore[method-assign]
    fake_host = SimpleNamespace(
        nc=SimpleNamespace(jetstream=lambda: SimpleNamespace()),
        live=SimpleNamespace(identity=worker_id),
        identity=worker_id,
        trust=SimpleNamespace(partition_count=8),
        dead_letter_setter=lambda: SimpleNamespace(),
        refresh_trust=lambda: None,
    )
    stop = asyncio.Event()
    run_task = asyncio.create_task(bridge.run(fake_host, stop))

    await asyncio.wait_for(pool_start_entered.wait(), timeout=2.0)
    # Call stop_pool_receiver() while pool_rx.start() is suspended (before _active_pool_rx is set).
    stopped_immediately = await bridge.stop_pool_receiver()
    assert stopped_immediately is False
    assert bridge._pool_stopped is True

    # Release pool_rx.start(); bridge.run() must immediately stop pool_rx and keep _active_pool_rx=None.
    release_pool_start.set()
    await asyncio.wait_for(pool_stop_called.wait(), timeout=2.0)
    assert bridge._active_pool_rx is None
    assert pool_stop_count[0] == 1

    stop.set()
    await asyncio.wait_for(run_task, timeout=2.0)
    # Stopping bridge.run() must NOT double-stop pool_rx.
    assert pool_stop_count[0] == 1
