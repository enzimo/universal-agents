"""Phase 4 Step 1 (A4): Foundation defect fixes B2, B5, and B6.

Covers:
- B2 + C11: Durable gateway ``delivery.receipt`` persistence across transient NATS disconnects
  and gateway restarts, offline signing without raising while disconnected, deterministic
  ``receipt_id`` idempotency before and after reconnect, and pre-join ``GatewayHostUnavailable``
  handling (never uncaught ``AssertionError``).
- B5: Pre-turn ``busy`` state announcement BEFORE model invocation starts and ``idle``
  announcement afterward for drained main-lane turns, parallel-lane queued task turns,
  parallel-lane nested deferred-message turns, and direct parallel-lane task drains, with
  zero spurious ``busy``/``idle`` flips on idle probes or idle parallel-lane starts.
- B6: ``query_agent_state(live="true")`` without ``target_agent`` querying all matching live
  agents (across both ``AgentStateStore`` and verified ``UA1_TEAM_VIEW_<team>`` roster entries)
  and reflecting live roster availability transitions.
"""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest

from assistant_gateway.application.deferred_delivery import (
    GatewayDeferredDeliveryApplication,
    GatewayDeferredDeliverySettings,
)
from assistant_gateway.application.delivery_presentation import (
    GatewayDeliveryPresentation,
)
from assistant_gateway.application.delivery_projection import (
    GatewayDeliveryProjection,
    GatewayDeliveryProjectionSettings,
)
from assistant_gateway.application.delivery_service import GatewayDeliveryService
from assistant_gateway.application.manager_client import (
    GatewayManagerClient,
    GatewayManagerClientSettings,
)
from assistant_gateway.application.request_service import GatewayRequestService
from assistant_gateway.delivery_receipts import (
    build_protocol1_delivery_receipt_dispatch,
)
from assistant_gateway.message_host import GatewayHostUnavailable
from assistant_gateway.protocol1_work import GatewayProtocol1WorkBridge
from custom_agents import task_message_runtime
from custom_agents.agent_host import agent_record_state
from custom_agents.agent_runtime_state import (
    AgentPendingWorkState,
    AgentProtocol1Collaborators,
    AgentRuntimeHousekeepingState,
    AgentStoreRegistry,
    AgentTurnExecutionState,
)
from custom_agents.agent_state_store import AgentStateStore
from runtime_hosting.execution_lanes import parallel_lane
from custom_agents.execution_lanes_runtime import ParallelLanes, run_parallel_lane
from custom_agents.strands_agent import UniversalAgent
from custom_agents.task_manager import TaskManager
from custom_agents.team_view_reader import TeamViewReader
from custom_messages.contracts.control_v1 import AgentStatus
from custom_messages.contracts.delivery_v1 import UserNotification
from custom_messages.contracts.envelope_v1 import MessageEnvelope
from custom_messages.contracts.routing_v1 import (
    GatewayContext,
    MessageHeader,
    MessageMeta,
)
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType, ProgressState
from custom_messages.wire.frame import Receiver, verify_frame
from custom_tools.runtime_context import task_work
from custom_transport.protocol1.delivery_refs import DeliveryRefs
from protocol1_durable.durable_outbox import Protocol1DurableOutbox
from runtime_hosting.agent_execution import MAIN_LANE, AgentExecutionLanes
from storage.config import SqliteStorageSettings, StorageSettings
from storage.gateway_state_repository import create_gateway_state_repository
from storage.protocol1_durable_repository import (
    STATUS_PENDING,
    STATUS_PUBLISHED,
    Protocol1DurableOutboxRepository,
)
from storage.protocol1_replay_ledger import Protocol1ReplayLedger
from tests.gateway_test_support import EmptyAttachments, SimpleIdGen
from tests.protocol1_receiver_support import (
    INSTALLATION,
    TEAM,
    _BindOnlyFakeJetStream,
    _build_trust_and_hosts,
    _FakeClock,
)
from tests.task_work_support import TurnHost
from tests.test_phase4_team_view import NOW, _make_agent, _setup_writer_env


class _MemoryEventOutput:
    def __init__(self) -> None:
        self.events: list[Any] = []

    async def emit(self, event: Any) -> None:
        self.events.append(event)


class _GatewayClockAdapter:
    def __init__(self, clock: _FakeClock) -> None:
        self._clock = clock

    def now_utc(self) -> datetime:
        return self._clock()


# -- B2 + C11: Durable delivery.receipt across disconnects & restarts ---------------


@pytest.mark.asyncio
async def test_b2_c11_delivery_receipt_persisted_offline_survives_restart_and_deduplicates_on_reconnect(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """B2 + C11: Transient NATS disconnect queues signed delivery.receipt durably with deterministic
    receipt_id, survives a gateway outbox restart while disconnected, and flushes once on reconnect."""

    clock = _FakeClock()
    trust, gw_id, _lead_id, _nc, _gw_live, _lead_live = _build_trust_and_hosts(
        tmp_path, clock, partition_count=8
    )
    db_path = str(tmp_path / "gateway_b2.db")
    settings = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=db_path))
    state_repo = create_gateway_state_repository(settings)
    outbox_repo = Protocol1DurableOutboxRepository(settings)
    owner_scope = f"gateway:{gw_id.runtime}:{TEAM}"

    # Simulate a joined GatewayMessageHost whose NATS connection is temporarily disconnected.
    js_connected = False
    js = _BindOnlyFakeJetStream()
    fake_nc = SimpleNamespace(is_connected=False)
    fake_host = SimpleNamespace(
        nc=fake_nc,
        live=SimpleNamespace(identity=gw_id),
    )
    fake_message_host = SimpleNamespace(host=fake_host, _joined=True)

    def _identity_provider() -> Any:
        # Matches assistant_gateway/gateway.py _identity_provider semantics during disconnect.
        host = getattr(fake_message_host, "host", None)
        live = getattr(host, "live", None)
        identity = getattr(live, "identity", None) if live is not None else None
        if identity is None or not getattr(fake_message_host, "_joined", False):
            raise GatewayHostUnavailable("The gateway has not joined the installation yet.")
        return identity

    def _js_provider() -> Any:
        return js if js_connected else None

    def _build_bridge() -> tuple[Protocol1DurableOutbox, GatewayProtocol1WorkBridge]:
        delivery_service = GatewayDeliveryService(repository=state_repo, unit_of_work_factory=state_repo)
        request_service = GatewayRequestService(repository=state_repo, unit_of_work_factory=state_repo)
        projection = GatewayDeliveryProjection(
            settings=GatewayDeliveryProjectionSettings(default_session_key="sess_b2"),
            sessions=state_repo,
            delivery=delivery_service,
            presentation=GatewayDeliveryPresentation(),
            attachments=EmptyAttachments(),
            delivery_refs=DeliveryRefs(TEAM, b"test-delivery-ref-key-0123456789"),
        )
        manager_client = GatewayManagerClient(
            settings=GatewayManagerClientSettings(
                instance_name="gw-b2",
                user_display_name="Tester",
                team_id=TEAM,
                manager_named_agent_type="TeamLead",
                response_route="gateway_response",
                initial_manager_id="lead",
            ),
            id_generator=SimpleIdGen("b2"),
            logger=logging.getLogger("test.b2.client"),
        )
        outbox = Protocol1DurableOutbox(
            outbox_repo,
            _js_provider,
            owner_scope=owner_scope,
            identity_provider=_identity_provider,
            clock=clock,
            partitions=8,
        )
        bridge = GatewayProtocol1WorkBridge(
            team_id=TEAM,
            edge_ids=("web",),
            outbox=outbox,
            replay_ledger=Protocol1ReplayLedger(settings, receiver_scope=owner_scope),
            projection=projection,
            requests=request_service,
            manager_client=manager_client,
            identity_provider=_identity_provider,
            admin_targets_resolver=lambda: (),
            clock=clock,
        )
        return outbox, bridge

    outbox1, bridge1 = _build_bridge()
    assert bridge1.connected is False

    # Seed a due receiptable deferred delivery.
    state_repo.create_session(session_key="sess_b2", conversation_id="conv_b2", manager_agent_id="lead")
    envelope = MessageEnvelope(
        msg_content=UserNotification(text="Scheduled reminder", source_task_id="task_b2_1"),
        msg_meta=MessageMeta(msg_correlation_id="corr_b2_1", conversation_id="conv_b2"),
        msg_header=MessageHeader(from_agent_id="lead", message_id="01950000-0000-7000-8000-00000000b201"),
    )
    expected_dispatch = build_protocol1_delivery_receipt_dispatch(
        envelope=envelope,
        delivery_state="delivered",
        delivery_via="digest",
    )
    assert expected_dispatch is not None

    state_repo.add_deferred_delivery(
        session_key="sess_b2",
        origin_kind="notification",
        payload=json.loads(envelope.model_dump_json()),
        rendered_text="Scheduled reminder",
        available_after="2000-01-01T00:00:00+00:00",
    )
    output = _MemoryEventOutput()
    app = GatewayDeferredDeliveryApplication(
        settings=GatewayDeferredDeliverySettings(instance_name="gw-b2", response_route="route"),
        delivery=GatewayDeliveryService(repository=state_repo, unit_of_work_factory=state_repo),
        sessions=state_repo,
        manager=SimpleNamespace(connected=False, manager_id="lead"),  # type: ignore[arg-type]
        event_output=output,
        clock=_GatewayClockAdapter(clock),
        protocol1_work=bridge1,
    )

    # 1. Release while NATS is disconnected: identity_provider() signs offline and queues durably.
    with caplog.at_level(logging.INFO):
        batches = await app.release_due()

    assert len(batches) == 1
    assert len(output.events) == 1
    assert state_repo.get_due_deliveries() == []
    assert "event=gateway_delivery_receipt_queued_for_retry" in caplog.text
    assert "event=gateway_delivery_receipt_not_sent" not in caplog.text
    assert js.published == []

    pending_before_restart = outbox_repo.list_due(owner_scope, now_utc=clock() + timedelta(days=1))
    assert len(pending_before_restart) == 1
    assert outbox_repo.count_pending(owner_scope) == 1
    queued_entry = pending_before_restart[0]
    assert queued_entry.kind == "delivery.receipt"
    assert queued_entry.status == STATUS_PENDING

    # 2. Repeating send_receipt with the same envelope while still disconnected deduplicates in-place.
    await app.send_receipt(
        envelope=envelope,
        delivery_state="delivered",
        delivery_via="digest",
        delivered_at=clock().isoformat(),
    )
    pending_after_dup = outbox_repo.list_due(owner_scope, now_utc=clock() + timedelta(days=1))
    assert len(pending_after_dup) == 1
    assert pending_after_dup[0].message_id == queued_entry.message_id

    # 3. C11: Simulate gateway restart while NATS is STILL disconnected (brand-new outbox & bridge).
    del outbox1, bridge1
    outbox2, bridge2 = _build_bridge()
    assert outbox_repo.count_pending(owner_scope) == 1

    # 4. NATS reconnects -> advance clock past retry backoff and drain the restarted outbox.
    js_connected = True
    fake_nc.is_connected = True
    clock.advance(5.0)
    drained = await outbox2.drain_once()
    assert drained == 1
    stored_after = outbox_repo.get(queued_entry.message_id)
    assert stored_after is not None
    assert stored_after.status == STATUS_PUBLISHED

    # Verify the published wire frame against TrustStore and exact deterministic receipt_id.
    assert len(js.published) == 1
    subject, payload, headers = js.published[0]
    assert subject == f"ua.v1.{TEAM}.{gw_id.runtime}.work.team"
    receiver = Receiver(INSTALLATION, TEAM, "team_services", TEAM, "team-services")
    verified = verify_frame(
        payload,
        trust=trust,
        receiver=receiver,
        arrived_on=subject,
        replay=lambda _key: None,
        headers=headers,
        now=clock(),
    )
    body = verified.body.model_dump() if hasattr(verified.body, "model_dump") else dict(verified.body)
    assert verified.frame.kind == "delivery.receipt"
    assert verified.frame.message_id == queued_entry.message_id
    assert body["receipt_id"] == expected_dispatch.receipt_id
    assert body["delivered_message_id"] == "01950000-0000-7000-8000-00000000b201"
    assert body["task_id"] == "task_b2_1"
    assert body["conversation_id"] == "conv_b2"
    assert body["via"] == "digest"
    assert headers["Nats-Msg-Id"] == queued_entry.primary_idempotency_key

    # 5. Re-calling send_delivery_receipt after reconnect deduplicates against the published row.
    repeat_result = await bridge2.send_delivery_receipt(expected_dispatch)
    assert repeat_result.published is True
    assert repeat_result.entry.message_id == queued_entry.message_id
    assert len(js.published) == 1


def test_b2_c11_gateway_identity_provider_handles_disconnect_and_pre_join(tmp_path: Path) -> None:
    """C11: Gateway's real _build_protocol1_work_bridge identity provider returns HostIdentity
    while disconnected after join, and raises GatewayHostUnavailable (not AssertionError) pre-join."""

    from assistant_gateway.gateway import _gateway_protocol1_work_bridge
    from runtime_settings.instance_config import GatewayInstanceConfig

    clock = _FakeClock()
    _trust, gw_id, _lead_id, _nc, _gw_live, _lead_live = _build_trust_and_hosts(
        tmp_path, clock, partition_count=8
    )

    class _PreJoinMessageHost:
        live = None
        nc = SimpleNamespace(is_connected=False)

        @property
        def identity(self) -> Any:
            assert self.live is not None, "start() first"
            return self.live.identity

    fake_message_host = SimpleNamespace(
        runtime_id=gw_id.runtime,
        host=_PreJoinMessageHost(),
        _joined=False,
        edge_ids_for_team=lambda _team: ("web",),
        observe_team_tasks=lambda _v: None,
        attach_work_bridge=lambda _b: None,
    )
    inst_root = tmp_path / "inst_b2_id"
    inst_root.mkdir(parents=True, exist_ok=True)
    cfg = GatewayInstanceConfig(instance_name="gw-b2-id", instance_root=str(inst_root))
    cfg.manager.team_id = TEAM
    settings = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "gw_id.db")))

    bridge = _gateway_protocol1_work_bridge(
        cfg,
        runtime=SimpleNamespace(message_host=fake_message_host, is_closing=False),
        state_storage_settings=settings,
        projection=SimpleNamespace(),
        requests=SimpleNamespace(),
        manager_client=SimpleNamespace(),
        session_repository=SimpleNamespace(),
        identity_repository=SimpleNamespace(),
        delivery_service=None,
        tool_setup_repository=None,
    )
    assert bridge is not None

    # Pre-join: must raise GatewayHostUnavailable, NEVER AssertionError("start() first").
    with pytest.raises(GatewayHostUnavailable):
        bridge._identity_provider()

    # Joined + temporarily disconnected NATS: must succeed and return HostIdentity without raising!
    fake_message_host._joined = True
    fake_message_host.host.live = SimpleNamespace(identity=gw_id)
    fake_message_host.host.nc.is_connected = False
    assert bridge._identity_provider() is gw_id


@pytest.mark.asyncio
async def test_c26_pre_join_release_defers_all_unsigned_receipts_and_flushes_after_join(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """C26: Releasing a multi-item digest before host join never raises out of release_due,
    persists every unsigned receipt durably, survives restart, and signs/publishes all after join."""

    clock = _FakeClock()
    trust, gw_id, _lead_id, _nc, _gw_live, _lead_live = _build_trust_and_hosts(
        tmp_path, clock, partition_count=8
    )
    db_path = str(tmp_path / "gateway_c26.db")
    settings = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=db_path))
    state_repo = create_gateway_state_repository(settings)
    outbox_repo = Protocol1DurableOutboxRepository(settings)
    owner_scope = f"gateway:{gw_id.runtime}:{TEAM}"
    js = _BindOnlyFakeJetStream()
    joined = False

    def _identity_provider() -> Any:
        if not joined:
            raise GatewayHostUnavailable("The gateway has not joined the installation yet.")
        return gw_id

    def _js_provider() -> Any:
        return js if joined else None

    def _make_bridge() -> tuple[Protocol1DurableOutbox, GatewayProtocol1WorkBridge]:
        delivery_service = GatewayDeliveryService(repository=state_repo, unit_of_work_factory=state_repo)
        request_service = GatewayRequestService(repository=state_repo, unit_of_work_factory=state_repo)
        projection = GatewayDeliveryProjection(
            settings=GatewayDeliveryProjectionSettings(default_session_key="sess_c26"),
            sessions=state_repo,
            delivery=delivery_service,
            presentation=GatewayDeliveryPresentation(),
            attachments=EmptyAttachments(),
            delivery_refs=DeliveryRefs(TEAM, b"test-delivery-ref-key-0123456789"),
        )
        manager_client = GatewayManagerClient(
            settings=GatewayManagerClientSettings(
                instance_name="gw-c26",
                user_display_name="Tester",
                team_id=TEAM,
                manager_named_agent_type="TeamLead",
                response_route="gateway_response",
                initial_manager_id="lead",
            ),
            id_generator=SimpleIdGen("b2"),
            logger=logging.getLogger("test.c26.client"),
        )
        outbox = Protocol1DurableOutbox(
            outbox_repo,
            _js_provider,
            owner_scope=owner_scope,
            identity_provider=_identity_provider,
            clock=clock,
            partitions=8,
        )
        bridge = GatewayProtocol1WorkBridge(
            team_id=TEAM,
            edge_ids=("web",),
            outbox=outbox,
            replay_ledger=Protocol1ReplayLedger(settings, receiver_scope=owner_scope),
            projection=projection,
            requests=request_service,
            manager_client=manager_client,
            identity_provider=_identity_provider,
            admin_targets_resolver=lambda: (),
            clock=clock,
        )
        return outbox, bridge

    _outbox1, bridge1 = _make_bridge()
    state_repo.create_session(session_key="sess_c26", conversation_id="conv_c26", manager_agent_id="lead")
    expected_receipt_ids: set[str] = set()
    for idx in (1, 2):
        env = MessageEnvelope(
            msg_content=UserNotification(text=f"Item {idx}", source_task_id=f"task_c26_{idx}"),
            msg_meta=MessageMeta(msg_correlation_id=f"corr_c26_{idx}", conversation_id="conv_c26"),
            msg_header=MessageHeader(
                from_agent_id="lead",
                message_id=f"01950000-0000-7000-8000-00000000c26{idx}",
            ),
        )
        disp = build_protocol1_delivery_receipt_dispatch(
            envelope=env,
            delivery_state="delivered",
            delivery_via="digest",
        )
        assert disp is not None
        expected_receipt_ids.add(disp.receipt_id)
        state_repo.add_deferred_delivery(
            session_key="sess_c26",
            origin_kind="notification",
            payload=json.loads(env.model_dump_json()),
            rendered_text=f"Item {idx}",
            available_after="2000-01-01T00:00:00+00:00",
        )

    output = _MemoryEventOutput()
    app = GatewayDeferredDeliveryApplication(
        settings=GatewayDeferredDeliverySettings(instance_name="gw-c26", response_route="route"),
        delivery=GatewayDeliveryService(repository=state_repo, unit_of_work_factory=state_repo),
        sessions=state_repo,
        manager=SimpleNamespace(connected=False, manager_id="lead"),  # type: ignore[arg-type]
        event_output=output,
        clock=_GatewayClockAdapter(clock),
        protocol1_work=bridge1,
    )

    with caplog.at_level(logging.WARNING):
        batches = await app.release_due()

    assert len(batches) == 1
    assert len(output.events) == 1
    assert state_repo.get_due_deliveries() == []
    for rid in expected_receipt_ids:
        assert rid in caplog.text
    assert caplog.text.count("event=gateway_delivery_receipt_deferred_pre_join") == 2

    # Simulate restart while still pre-join: both unsigned receipts survive in SQLite.
    del bridge1, _outbox1
    pending_unsigned = outbox_repo.list_pending_unsigned_receipts(owner_scope)
    assert {rid for rid, _payload in pending_unsigned} == expected_receipt_ids

    # Gateway joins -> flush_pending_unsigned_receipts signs, enqueues, and publishes both.
    joined = True
    _outbox2, bridge2 = _make_bridge()
    flushed = await bridge2.flush_pending_unsigned_receipts()
    assert flushed == 2
    assert outbox_repo.list_pending_unsigned_receipts(owner_scope) == []
    assert len(js.published) == 2

    receiver = Receiver(INSTALLATION, TEAM, "team_services", TEAM, "team-services")
    published_ids: set[str] = set()
    for subject, payload, headers in js.published:
        verified = verify_frame(
            payload,
            trust=trust,
            receiver=receiver,
            arrived_on=subject,
            replay=lambda _key: None,
            headers=headers,
            now=clock(),
        )
        body = verified.body.model_dump() if hasattr(verified.body, "model_dump") else dict(verified.body)
        published_ids.add(str(body["receipt_id"]))
    assert published_ids == expected_receipt_ids


@pytest.mark.asyncio
async def test_c29_pending_unsigned_receipts_paginate_past_100_and_flush_late_rows_on_drainer_tick(
    tmp_path: Path,
) -> None:
    """C29: flush_pending_unsigned_receipts drains >100 pending rows across pages in one call,
    and a late unsigned row saved after the startup flush wakes the running drainer and is
    flushed on the next tick without requiring a gateway restart."""

    clock = _FakeClock()
    _trust, gw_id, _lead_id, _nc, _gw_live, _lead_live = _build_trust_and_hosts(
        tmp_path, clock, partition_count=8
    )
    db_path = str(tmp_path / "gateway_c29.db")
    settings = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=db_path))
    state_repo = create_gateway_state_repository(settings)
    outbox_repo = Protocol1DurableOutboxRepository(settings)
    owner_scope = f"gateway:{gw_id.runtime}:{TEAM}"
    js = _BindOnlyFakeJetStream()
    joined = False

    def _identity_provider() -> Any:
        if not joined:
            raise GatewayHostUnavailable("The gateway has not joined the installation yet.")
        return gw_id

    def _js_provider() -> Any:
        return js if joined else None

    delivery_service = GatewayDeliveryService(repository=state_repo, unit_of_work_factory=state_repo)
    request_service = GatewayRequestService(repository=state_repo, unit_of_work_factory=state_repo)
    projection = GatewayDeliveryProjection(
        settings=GatewayDeliveryProjectionSettings(default_session_key="sess_c29"),
        sessions=state_repo,
        delivery=delivery_service,
        presentation=GatewayDeliveryPresentation(),
        attachments=EmptyAttachments(),
        delivery_refs=DeliveryRefs(TEAM, b"test-delivery-ref-key-0123456789"),
    )
    manager_client = GatewayManagerClient(
        settings=GatewayManagerClientSettings(
            instance_name="gw-c29",
            user_display_name="Tester",
            team_id=TEAM,
            manager_named_agent_type="TeamLead",
            response_route="gateway_response",
            initial_manager_id="lead",
        ),
        id_generator=SimpleIdGen("b2"),
        logger=logging.getLogger("test.c29.client"),
    )
    outbox = Protocol1DurableOutbox(
        outbox_repo,
        _js_provider,
        owner_scope=owner_scope,
        identity_provider=_identity_provider,
        clock=clock,
        partitions=8,
    )
    bridge = GatewayProtocol1WorkBridge(
        team_id=TEAM,
        edge_ids=("web",),
        outbox=outbox,
        replay_ledger=Protocol1ReplayLedger(settings, receiver_scope=owner_scope),
        projection=projection,
        requests=request_service,
        manager_client=manager_client,
        identity_provider=_identity_provider,
        admin_targets_resolver=lambda: (),
        clock=clock,
    )

    # Case (a): 101 pending unsigned receipts accumulate pre-join (exceeds the 100-row page size).
    for idx in range(101):
        receipt_id = f"rcpt_c29_{idx:03d}"
        outbox.save_pending_unsigned_receipt(
            receipt_id,
            {
                "receipt_id": receipt_id,
                "delivered_message_id": f"01950000-0000-7000-8000-0000000c2{idx:03d}",
                "task_id": f"task_c29_{idx:03d}",
                "conversation_id": "conv_c29",
                "via": "digest",
                "schedule_id": None,
            },
            now_utc=clock(),
        )

    assert len(outbox.list_pending_unsigned_receipts(limit=100)) == 100

    # Host joins -> one flush_pending_unsigned_receipts() call drains ALL 101 rows across pages.
    joined = True
    flushed = await bridge.flush_pending_unsigned_receipts()
    assert flushed == 101
    assert outbox.list_pending_unsigned_receipts() == []
    assert len(js.published) == 101

    # Case (b): Start the drainer with a long poll interval (10s) and simulate a late pre-join
    # save completing AFTER the initial startup flush; wakeup flushes it immediately without restart.
    initial_tick_done = asyncio.Event()
    late_saved = False
    late_tick_done = asyncio.Event()

    async def _on_drain_tick() -> None:
        await bridge._flush_pending_unsigned_receipts_on_drain()
        if not initial_tick_done.is_set():
            initial_tick_done.set()
        elif late_saved:
            late_tick_done.set()

    stop = asyncio.Event()
    drain_task = asyncio.create_task(
        outbox.run_drainer(
            stop,
            poll_interval_seconds=10.0,
            on_drain_tick=_on_drain_tick,
        )
    )
    try:
        await asyncio.wait_for(initial_tick_done.wait(), timeout=3.0)
        await asyncio.sleep(0.05)
        outbox.save_pending_unsigned_receipt(
            "rcpt_c29_late",
            {
                "receipt_id": "rcpt_c29_late",
                "delivered_message_id": "01950000-0000-7000-8000-0000000c2999",
                "task_id": "task_c29_late",
                "conversation_id": "conv_c29",
                "via": "digest",
                "schedule_id": None,
            },
            now_utc=clock(),
        )
        late_saved = True
        await asyncio.wait_for(late_tick_done.wait(), timeout=3.0)
        assert len(js.published) == 102
        assert outbox.list_pending_unsigned_receipts() == []
    finally:
        stop.set()
        await drain_task


@pytest.mark.asyncio
async def test_c27_disconnected_receipts_do_not_wait_for_slow_js_publish_timeout(
    tmp_path: Path,
) -> None:
    """C27: While NATS is reconnecting (js._nc.is_connected=False), release_due persists signed
    receipts immediately without waiting for js.publish timeout, and drainer flushes on reconnect."""

    import time

    clock = _FakeClock()
    _trust, gw_id, _lead_id, _nc, _gw_live, _lead_live = _build_trust_and_hosts(
        tmp_path, clock, partition_count=8
    )
    db_path = str(tmp_path / "gateway_c27.db")
    settings = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=db_path))
    state_repo = create_gateway_state_repository(settings)
    outbox_repo = Protocol1DurableOutboxRepository(settings)
    owner_scope = f"gateway:{gw_id.runtime}:{TEAM}"

    class _SlowWhenDisconnectedJS(_BindOnlyFakeJetStream):
        def __init__(self) -> None:
            super().__init__()
            self._nc = SimpleNamespace(is_connected=False, is_closed=False)
            self.blocked_calls = 0

        async def publish(self, subject: str, payload: bytes, *, headers: Any = None, timeout: Any = None) -> Any:
            if not self._nc.is_connected:
                self.blocked_calls += 1
                await asyncio.sleep(10.0)
            return await super().publish(subject, payload, headers=headers, timeout=timeout)

    js = _SlowWhenDisconnectedJS()
    delivery_service = GatewayDeliveryService(repository=state_repo, unit_of_work_factory=state_repo)
    request_service = GatewayRequestService(repository=state_repo, unit_of_work_factory=state_repo)
    projection = GatewayDeliveryProjection(
        settings=GatewayDeliveryProjectionSettings(default_session_key="sess_c27"),
        sessions=state_repo,
        delivery=delivery_service,
        presentation=GatewayDeliveryPresentation(),
        attachments=EmptyAttachments(),
        delivery_refs=DeliveryRefs(TEAM, b"test-delivery-ref-key-0123456789"),
    )
    manager_client = GatewayManagerClient(
        settings=GatewayManagerClientSettings(
            instance_name="gw-c27",
            user_display_name="Tester",
            team_id=TEAM,
            manager_named_agent_type="TeamLead",
            response_route="gateway_response",
            initial_manager_id="lead",
        ),
        id_generator=SimpleIdGen("b2"),
        logger=logging.getLogger("test.c27.client"),
    )
    outbox = Protocol1DurableOutbox(
        outbox_repo,
        lambda: js,
        owner_scope=owner_scope,
        identity_provider=lambda: gw_id,
        clock=clock,
        partitions=8,
    )
    bridge = GatewayProtocol1WorkBridge(
        team_id=TEAM,
        edge_ids=("web",),
        outbox=outbox,
        replay_ledger=Protocol1ReplayLedger(settings, receiver_scope=owner_scope),
        projection=projection,
        requests=request_service,
        manager_client=manager_client,
        identity_provider=lambda: gw_id,
        admin_targets_resolver=lambda: (),
        clock=clock,
    )
    assert bridge.connected is False

    state_repo.create_session(session_key="sess_c27", conversation_id="conv_c27", manager_agent_id="lead")
    for idx in range(5):
        env = MessageEnvelope(
            msg_content=UserNotification(text=f"Msg {idx}", source_task_id=f"task_c27_{idx}"),
            msg_meta=MessageMeta(msg_correlation_id=f"corr_c27_{idx}", conversation_id="conv_c27"),
            msg_header=MessageHeader(
                from_agent_id="lead",
                message_id=f"01950000-0000-7000-8000-00000000c27{idx}",
            ),
        )
        state_repo.add_deferred_delivery(
            session_key="sess_c27",
            origin_kind="notification",
            payload=json.loads(env.model_dump_json()),
            rendered_text=f"Msg {idx}",
            available_after="2000-01-01T00:00:00+00:00",
        )

    app = GatewayDeferredDeliveryApplication(
        settings=GatewayDeferredDeliverySettings(instance_name="gw-c27", response_route="route"),
        delivery=delivery_service,
        sessions=state_repo,
        manager=SimpleNamespace(connected=False, manager_id="lead"),  # type: ignore[arg-type]
        event_output=_MemoryEventOutput(),
        clock=_GatewayClockAdapter(clock),
        protocol1_work=bridge,
    )

    started_at = time.monotonic()
    await app.release_due()
    elapsed = time.monotonic() - started_at

    assert elapsed < 1.0, f"release_due stalled for {elapsed:.2f}s while disconnected"
    assert js.blocked_calls == 0
    assert outbox_repo.count_pending(owner_scope) == 5

    # Reconnect and drain: all 5 receipts publish cleanly.
    js._nc.is_connected = True
    assert bridge.connected is True
    drained = await outbox.drain_once()
    assert drained == 5
    assert len(js.published) == 5


# -- B5: Pre-turn busy announcement on drained main-lane and parallel-lane turns ----


class _B5AgentHost(TurnHost):
    """Test host using production UniversalAgent lane/scope/drain/announcement methods."""

    is_executing = UniversalAgent.is_executing
    main_lane_busy = UniversalAgent.main_lane_busy
    execution_scope = UniversalAgent.execution_scope
    process_llm_interaction = UniversalAgent.process_llm_interaction
    check_and_process_next_task = UniversalAgent.check_and_process_next_task
    resume_interrupted_task_turn = UniversalAgent.resume_interrupted_task_turn
    can_continue_pending_work = UniversalAgent.can_continue_pending_work


def _make_b5_host(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[_B5AgentHost, list[tuple[Any, ...]]]:
    manager = TaskManager(db_path=str(tmp_path / "tasks_b5.db"))
    manager.set_owner_identity("lead_b5", "Lead", TEAM, "TeamLead")
    manager.parallel_lanes_enabled = True
    timeline: list[tuple[Any, ...]] = []
    lanes = AgentExecutionLanes()

    async def _apply_result(agent: Any, task_id: str, task_info: Any, result: Any) -> None:
        del task_info, result
        await agent.task_manager.operations_runtime.run(
            agent.task_manager.complete_task,
            task_id,
            datetime.now(timezone.utc).isoformat(),
        )

    monkeypatch.setattr(task_message_runtime, "apply_task_processing_result", _apply_result)
    monkeypatch.setattr(task_message_runtime, "finalize_conversation_turn", AsyncMock())

    host_ref: dict[str, _B5AgentHost] = {}

    async def _refresh_self_agent_state(*, is_exiting: bool = False) -> None:
        del is_exiting
        agent = host_ref["agent"]
        state, _accepting = agent_record_state(agent)
        timeline.append(("announce", state, agent.is_executing))

    async def _invoke_model(content: Any, header: Any, meta: Any) -> Task:
        del header, meta
        agent = host_ref["agent"]
        timeline.append(("model_enter", content.task_id, agent.is_executing))
        await asyncio.sleep(0)
        timeline.append(("model_exit", content.task_id, agent.is_executing))
        return Task(task_id=content.task_id, task_type=MessageMetaType.RESPONSE, answer="done")

    async def _no_due_outbox(_lane: str) -> bool:
        return False

    empty_coordinator = SimpleNamespace(
        enabled=lambda: False,
        available=lambda: False,
    )

    agent = _B5AgentHost(
        id="lead_b5",
        name="Lead",
        team_id=TEAM,
        named_agent_type="TeamLead",
        task_manager=manager,
        paused=False,
        protocol1=AgentProtocol1Collaborators(worker_ready=True),
        should_exit=asyncio.Event(),
        turn_execution=AgentTurnExecutionState(
            execution_lanes=lanes,
            parallel_lanes=ParallelLanes(),
            pending_interrupt_responses={},
            consumed_task_steering_ids={},
        ),
        deferred_inbox=None,
        pending_work=AgentPendingWorkState(
            timers=set(),
            owned_tasks=set(),
        ),
        logger=logging.getLogger("test.b5"),
        refresh_self_agent_state=_refresh_self_agent_state,
        drain_due_turn_action_outbox=_no_due_outbox,
        get_runtime_coordinator=lambda: empty_coordinator,
        turn_executor=SimpleNamespace(process_llm_interaction=_invoke_model),
    )
    host_ref["agent"] = agent
    return agent, timeline


@pytest.mark.asyncio
async def test_b5_drained_main_lane_announces_busy_before_model_and_idle_afterward(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """B5: Empty main-lane probe emits nothing; drained main-lane task announces busy before model and idle after."""

    agent, timeline = _make_b5_host(tmp_path, monkeypatch)

    # 1. Empty drain probe produces ZERO announcements.
    assert await agent.check_and_process_next_task(MAIN_LANE) is False
    assert timeline == []

    # 2. Queued main-lane task announces busy BEFORE model_enter and idle AFTER model_exit.
    task = Task(task_id="task_b5_main", task_type=MessageMetaType.REQUEST, problem_statement="Run main")
    agent.task_manager.add_task(
        task,
        MessageHeader(from_agent_id="gateway"),
        MessageMeta(),
        owner_person_id=None,
    )
    assert await agent.check_and_process_next_task(MAIN_LANE) is True

    enter_idx = next(i for i, ev in enumerate(timeline) if ev[0] == "model_enter")
    exit_idx = next(i for i, ev in enumerate(timeline) if ev[0] == "model_exit")
    pre_announces = [ev for ev in timeline[:enter_idx] if ev[0] == "announce"]
    post_announces = [ev for ev in timeline[exit_idx + 1 :] if ev[0] == "announce"]

    assert pre_announces, f"Expected busy announcement before model_enter; timeline={timeline}"
    assert pre_announces[-1] == ("announce", "busy", True)
    assert timeline[enter_idx] == ("model_enter", "task_b5_main", True)
    assert timeline[exit_idx] == ("model_exit", "task_b5_main", True)
    assert post_announces[-1] == ("announce", "idle", False)
    assert agent.is_executing is False


@pytest.mark.asyncio
async def test_b5_parallel_lane_announces_busy_before_model_no_spurious_idle_start_and_idle_afterward(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """B5: Parallel lanes emit no spurious busy on idle start, announce busy before model on queued
    task, nested deferred-message, and direct drain turns, and announce idle afterward."""

    agent, timeline = _make_b5_host(tmp_path, monkeypatch)

    # 1. Idle parallel-lane start with zero waiting work: ZERO announcements!
    await run_parallel_lane(agent, parallel_lane("req_empty"))
    assert timeline == []
    assert agent.is_executing is False

    par_meta = MessageMeta(
        conversation_id="conv_par",
        gateway_context=GatewayContext(
            canonical_user_id="owner",
            delivery_mode="interactive",
            parallel_thread=True,
        ),
    )

    # 2. Parallel-lane queued task turn via run_parallel_lane.
    par_task = Task(task_id="task_b5_par1", task_type=MessageMetaType.REQUEST, problem_statement="Parallel 1")
    agent.task_manager.add_task(
        par_task,
        MessageHeader(from_agent_id="gateway"),
        par_meta,
        owner_person_id="owner",
    )
    await run_parallel_lane(agent, parallel_lane("task_b5_par1"))

    enter_idx = next(i for i, ev in enumerate(timeline) if ev[0] == "model_enter")
    exit_idx = next(i for i, ev in enumerate(timeline) if ev[0] == "model_exit")
    pre_announces = [ev for ev in timeline[:enter_idx] if ev[0] == "announce"]
    post_announces = [ev for ev in timeline[exit_idx + 1 :] if ev[0] == "announce"]
    assert pre_announces and pre_announces[-1] == ("announce", "busy", True)
    assert timeline[enter_idx] == ("model_enter", "task_b5_par1", True)
    assert post_announces[-1] == ("announce", "idle", False)
    assert agent.is_executing is False

    # 3. Parallel-lane nested deferred-message turn (drain_lane_messages -> process_llm_interaction
    # without going through check_and_process_next_task): STILL announces busy before model & idle after!
    timeline.clear()
    nested_task = Task(task_id="task_b5_par2", task_type=MessageMetaType.REQUEST, problem_statement="Parallel 2")
    agent.task_manager.add_task(
        nested_task,
        MessageHeader(from_agent_id="gateway"),
        par_meta,
        owner_person_id="owner",
    )
    # Mark already WAITING so check_and_process_next_task won't pick it up; deferred message triggers the turn.
    agent.task_manager.update_main_task_state(
        "task_b5_par2",
        ProgressState.WAITING,
        datetime.now(timezone.utc).isoformat(),
    )
    deferred_reply = MessageEnvelope(
        msg_content=Task(
            task_id="child_b5",
            parent_task_id="task_b5_par2",
            task_type=MessageMetaType.RESPONSE,
            answer="worker result",
        ),
        msg_header=MessageHeader(from_agent_id="worker_1", message_id="msg_def_b5"),
        msg_meta=MessageMeta(msg_correlation_id="corr_def_b5"),
    )

    class _OneShotDeferredInbox:
        def __init__(self, env: MessageEnvelope) -> None:
            self.messages: list[MessageEnvelope] = [env]

        async def drain(self, *, dispatch: Any, available: Any, select: Any) -> bool:
            del available
            picked = [m for m in list(self.messages) if select(m)]
            if not picked:
                return False
            for m in picked:
                self.messages.remove(m)
                await dispatch(m)
            return True

    async def _dispatch_deferred(env: MessageEnvelope) -> None:
        with task_work("task_b5_par2"):
            await agent.process_llm_interaction(nested_task, env.msg_header, env.msg_meta)

    agent.deferred_inbox = _OneShotDeferredInbox(deferred_reply)
    agent.dispatch_deferred_envelope = _dispatch_deferred
    await run_parallel_lane(agent, parallel_lane("task_b5_par2"))

    enter_idx = next(i for i, ev in enumerate(timeline) if ev[0] == "model_enter")
    exit_idx = next(i for i, ev in enumerate(timeline) if ev[0] == "model_exit")
    pre_announces = [ev for ev in timeline[:enter_idx] if ev[0] == "announce"]
    post_announces = [ev for ev in timeline[exit_idx + 1 :] if ev[0] == "announce"]
    assert pre_announces and pre_announces[-1] == ("announce", "busy", True)
    assert timeline[enter_idx] == ("model_enter", "task_b5_par2", True)
    assert post_announces[-1] == ("announce", "idle", False)
    assert agent.is_executing is False

    # 4. Direct check_and_process_next_task(parallel_lane) without pre-held lane also announces busy -> idle.
    timeline.clear()
    agent.deferred_inbox = None
    direct_par = Task(task_id="task_b5_par3", task_type=MessageMetaType.REQUEST, problem_statement="Direct parallel")
    agent.task_manager.add_task(
        direct_par,
        MessageHeader(from_agent_id="gateway"),
        par_meta,
        owner_person_id="owner",
    )
    assert await agent.check_and_process_next_task(parallel_lane("task_b5_par3")) is True
    enter_idx = next(i for i, ev in enumerate(timeline) if ev[0] == "model_enter")
    exit_idx = next(i for i, ev in enumerate(timeline) if ev[0] == "model_exit")
    pre_announces = [ev for ev in timeline[:enter_idx] if ev[0] == "announce"]
    post_announces = [ev for ev in timeline[exit_idx + 1 :] if ev[0] == "announce"]
    assert pre_announces and pre_announces[-1] == ("announce", "busy", True)
    assert timeline[enter_idx] == ("model_enter", "task_b5_par3", True)
    assert post_announces[-1] == ("announce", "idle", False)
    assert agent.is_executing is False


@pytest.mark.asyncio
async def test_c25_parallel_lane_resumed_interrupt_announces_busy_and_nested_scope_announces_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C25: A parallel-lane resumed interrupted turn (not calling process_llm_interaction) announces
    busy once before its resumed model call and idle once after the lane ends; a turn nested inside
    an already-announcing execution_scope produces exactly one busy announcement."""

    import custom_agents.strands_agent as strands_agent_mod

    agent, timeline = _make_b5_host(tmp_path, monkeypatch)
    par_meta = MessageMeta(
        conversation_id="conv_c25",
        gateway_context=GatewayContext(
            canonical_user_id="owner",
            delivery_mode="interactive",
            parallel_thread=True,
        ),
    )
    resumed_task = Task(task_id="task_c25_res", task_type=MessageMetaType.REQUEST, problem_statement="Resume me")
    agent.task_manager.add_task(
        resumed_task,
        MessageHeader(from_agent_id="gateway"),
        par_meta,
        owner_person_id="owner",
    )
    agent.task_manager.update_main_task_state(
        "task_c25_res",
        ProgressState.WAITING,
        datetime.now(timezone.utc).isoformat(),
    )
    agent.turn_execution.pending_interrupt_responses["task_c25_res"] = [{"interruptId": "int_1", "response": "ok"}]

    async def _fake_resume_interrupted(this_agent: Any, task_id: str) -> None:
        this_agent.turn_execution.pending_interrupt_responses.pop(task_id, None)
        timeline.append(("resumed_model_enter", task_id, this_agent.is_executing))
        await asyncio.sleep(0)
        timeline.append(("resumed_model_exit", task_id, this_agent.is_executing))

    monkeypatch.setattr(strands_agent_mod, "resume_interrupted_task_turn", _fake_resume_interrupted)

    # 1. Parallel lane runs resume_interrupted_task_turn (which enters nested execution_scope):
    # busy is announced EXACTLY ONCE before resumed_model_enter, idle EXACTLY ONCE after lane ends!
    await run_parallel_lane(agent, parallel_lane("task_c25_res"))

    enter_idx = next(i for i, ev in enumerate(timeline) if ev[0] == "resumed_model_enter")
    exit_idx = next(i for i, ev in enumerate(timeline) if ev[0] == "resumed_model_exit")
    pre_announces = [ev for ev in timeline[:enter_idx] if ev[0] == "announce"]
    post_announces = [ev for ev in timeline[exit_idx + 1 :] if ev[0] == "announce"]
    assert pre_announces == [("announce", "busy", True)]
    assert timeline[enter_idx] == ("resumed_model_enter", "task_c25_res", True)
    assert post_announces == [("announce", "idle", False)]
    assert agent.is_executing is False

    # 2. A turn nested inside an already-announcing execution_scope produces EXACTLY ONE busy notice.
    timeline.clear()
    nested_main = Task(task_id="task_c25_nested", task_type=MessageMetaType.REQUEST, problem_statement="Nested")
    agent.task_manager.add_task(
        nested_main,
        MessageHeader(from_agent_id="gateway"),
        MessageMeta(),
        owner_person_id=None,
    )
    async with agent.execution_scope(MAIN_LANE):
        with task_work("task_c25_nested"):
            await agent.process_llm_interaction(
                nested_main,
                MessageHeader(from_agent_id="gateway"),
                MessageMeta(),
            )
    busy_announces = [ev for ev in timeline if ev == ("announce", "busy", True)]
    idle_announces = [ev for ev in timeline if ev == ("announce", "idle", False)]
    assert len(busy_announces) == 1
    assert len(idle_announces) == 1


# -- B6: query_agent_state(live="true") without target_agent + roster availability --


@pytest.mark.asyncio
async def test_b6_query_agent_state_live_without_target_agent_and_roster_availability(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """B6: query_agent_state(live='true') without target_agent asks all matching live agents
    across AgentStateStore and TeamViewReader roster, reflects live roster availability, and
    succeeds even when AgentStateStore is absent if TeamViewReader is ready."""

    from custom_agents import agent_requests
    from custom_tools.providers import agent_management

    env = _setup_writer_env(tmp_path)
    writer = env["writer"]
    team_agents = env["team_agents"]
    clock = env["clock"]

    team_agents.set_live(_make_agent("lead_1", agent_type="TeamLead", display_name="Lead", is_lead=True, state="idle"), notify=False)
    team_agents.set_live(_make_agent("dev_1", agent_type="Developer", display_name="Dev", state="idle"), notify=False)
    team_agents.set_live(_make_agent("res_1", agent_type="Researcher", display_name="Researcher", state="busy"), notify=False)
    await writer.reconcile_all(now=NOW)

    reader = TeamViewReader(
        env["writer"].team_id,
        records_fn=lambda: env["records"],
        trust_fn=lambda: env["trust"],
        clock=clock,
    )
    stop = asyncio.Event()
    watch_task = asyncio.create_task(reader.run(None, stop))
    try:
        await asyncio.wait_for(reader.ready.wait(), timeout=2.0)

        # Seed AgentStateStore with ONLY dev_1 (res_1 and lead_1 come from verified TeamViewReader roster).
        store_settings = StorageSettings(
            backend="sqlite",
            sqlite=SqliteStorageSettings(path=str(tmp_path / "agent_state_b6.db")),
        )
        state_store = AgentStateStore(storage_settings=store_settings)
        state_store.upsert(
            AgentStatus(
                self_id="dev_1",
                team_id=env["writer"].team_id,
                name="Dev",
                named_agent_type="Developer",
                agent_role="worker",
                is_paused=False,
                is_executing=False,
                has_execution_capacity=True,
                status_type=MessageMetaType.RESPONSE,
            )
        )

        asked: list[tuple[str, str, dict[str, Any], str]] = []

        async def _fake_ask_agent(agent: Any, kind: str, body: dict[str, Any], target_id: str, **_kwargs: Any) -> dict[str, Any]:
            asked.append((agent.id, kind, dict(body), target_id))
            return {"agent_id": target_id, "state": "live_ok"}

        fake_process_host = SimpleNamespace(
            cannot_ask=lambda _agent_id: None,
            team_view_reader=reader,
        )
        monkeypatch.setattr(agent_requests, "ask_agent", _fake_ask_agent)
        monkeypatch.setattr(agent_requests, "_PROCESS_HOST", fake_process_host)

        loop = asyncio.get_running_loop()

        caller = SimpleNamespace(
            id="lead_1",
            team_id=env["writer"].team_id,
            stores=AgentStoreRegistry(agent_state_store=state_store),
            runtime_housekeeping=AgentRuntimeHousekeepingState(agent_id_by_name={}),
        )
        monkeypatch.setattr(agent_management, "get_agent_ref", lambda: caller)

        # Bridge run_agent_coroutine synchronously from a worker thread back to the running loop.
        def _run_on_loop(_agent: Any, coro: Any, *, timeout: float = 15.0) -> Any:
            return asyncio.run_coroutine_threadsafe(coro, loop).result(timeout=timeout)

        monkeypatch.setattr(agent_management, "run_agent_coroutine", _run_on_loop)

        # 1. query_agent_state(live="true") WITHOUT target_agent asks all matching live agents (store + roster).
        raw_all = await asyncio.to_thread(agent_management.query_agent_state, live="true")
        parsed_all = json.loads(raw_all)
        assert set(parsed_all["live_status"]) == {"dev_1", "lead_1", "res_1"}
        assert len(asked) == 3  # deduplicated: dev_1 asked ONCE despite being in both store and roster
        roster_by_id = {entry["agent"]: entry for entry in parsed_all["roster"]}
        assert roster_by_id["dev_1"]["availability"] == "available"
        assert roster_by_id["res_1"]["availability"] == "busy"
        assert roster_by_id["lead_1"]["availability"] == "available"

        # 2. Update dev_1 to busy in TeamViewWriter and confirm filtered live query reflects updated availability.
        clock.advance(5)
        team_agents.set_live(
            _make_agent("dev_1", agent_type="Developer", display_name="Dev", state="busy", since=clock.now),
            notify=False,
        )
        await writer.sync_roster_changes(["dev_1"], now=clock.now)
        for _ in range(30):
            dev_entry = reader.roster_agent("dev_1")
            if dev_entry is not None and dev_entry.availability == "busy":
                break
            await asyncio.sleep(0.02)
        state_store.upsert(
            AgentStatus(
                self_id="dev_1",
                team_id=env["writer"].team_id,
                name="Dev",
                named_agent_type="Developer",
                agent_role="worker",
                is_paused=False,
                is_executing=True,
                has_execution_capacity=False,
                status_type=MessageMetaType.RESPONSE,
            )
        )
        asked.clear()
        raw_busy_devs = await asyncio.to_thread(
            agent_management.query_agent_state,
            agent_type="Developer",
            is_executing="true",
            live="true",
        )
        parsed_busy_devs = json.loads(raw_busy_devs)
        assert list(parsed_busy_devs["live_status"]) == ["dev_1"]
        assert parsed_busy_devs["roster"] == [
            {
                "agent": "dev_1",
                "display_name": "Dev",
                "agent_type": "Developer",
                "role": "worker",
                "availability": "busy",
            }
        ]

        # 3. Even when stores.agent_state_store is None, query_agent_state(live="true") without target_agent
        # succeeds using the verified TeamViewReader roster, and skips offline roster entries (C28)!
        from custom_messages.wire.encoding import format_timestamp
        from custom_messages.team_view_keys import TEAM_VIEW_RECORD, team_view_roster_key

        offline_key = team_view_roster_key(env["writer"].team_id, "off_1")
        offline_doc = env["records"].signed(
            TEAM_VIEW_RECORD,
            offline_key,
            {
                "entry": "roster",
                "agent": "off_1",
                "display_name": "OfflineWorker",
                "agent_type": "Researcher",
                "role": "worker",
                "availability": "offline",
                "updated_at": format_timestamp(clock.now),
            },
            sequence=1,
            issued_at=clock.now,
        )
        await env["records"].put(TEAM_VIEW_RECORD, offline_key, offline_doc)
        for _ in range(30):
            if reader.roster_agent("off_1") is not None:
                break
            await asyncio.sleep(0.02)

        # F9: Even when off_1 ALSO has a stale row in AgentStateStore, the verified offline
        # roster entry excludes off_1 from live probes when target_agent is omitted.
        state_store.upsert(
            AgentStatus(
                self_id="off_1",
                team_id=env["writer"].team_id,
                name="OfflineWorker",
                named_agent_type="Researcher",
                agent_role="worker",
                is_paused=False,
                is_executing=False,
                has_execution_capacity=True,
                status_type=MessageMetaType.RESPONSE,
            )
        )
        asked.clear()
        raw_with_store_and_offline = await asyncio.to_thread(
            agent_management.query_agent_state,
            live="true",
        )
        parsed_with_store = json.loads(raw_with_store_and_offline)
        assert "off_1" not in parsed_with_store["live_status"]
        assert set(parsed_with_store["live_status"]) == {"lead_1", "dev_1", "res_1"}

        caller.stores.agent_state_store = None
        asked.clear()
        raw_roster_only = await asyncio.to_thread(
            agent_management.query_agent_state,
            live="true",
        )
        parsed_roster_only = json.loads(raw_roster_only)
        assert "error" not in parsed_roster_only
        # off_1 appears in roster with availability='offline', but is NOT live-probed when target_agent is omitted.
        roster_map = {r["agent"]: r["availability"] for r in parsed_roster_only["roster"]}
        assert roster_map["off_1"] == "offline"
        assert "off_1" not in parsed_roster_only["live_status"]
        assert set(parsed_roster_only["live_status"]) == {"lead_1", "dev_1", "res_1"}

        # Filtering by has_execution_capacity="true" returns only lead_1.
        asked.clear()
        raw_avail = await asyncio.to_thread(
            agent_management.query_agent_state,
            has_execution_capacity="true",
            live="true",
        )
        parsed_avail = json.loads(raw_avail)
        assert list(parsed_avail["live_status"]) == ["lead_1"]
        assert [r["agent"] for r in parsed_avail["roster"]] == ["lead_1"]
    finally:
        stop.set()
        await watch_task
