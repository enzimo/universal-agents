"""Regression tests for Release 0.10 Protocol 1 stabilization defects (A1.1-A1.4)."""

from __future__ import annotations

import asyncio
import logging
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional, Sequence
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from assistant_gateway.application.request_service import GatewayRequestService
from assistant_gateway.protocol1_work import GatewayProtocol1WorkBridge
from custom_agents.agent_requests import configure_process_host
from custom_agents.agent_runtime_state import (
    AgentPendingWorkState,
    AgentProtocol1Collaborators,
    AgentRuntimeHousekeepingState,
    AgentStoreRegistry,
    AgentTurnExecutionState,
    AgentWorkerPoolState,
)
from custom_agents.protocol1_control_work import (
    Protocol1ControlCoordinator,
    decode_task_stop,
)
from custom_agents.protocol1_custody_runtime import (
    PerTaskLockRegistry,
    Protocol1CustodyCoordinator,
)
from custom_agents.protocol1_delegation import (
    build_delegated_task_request_body,
    decode_custody_confirmed,
)
from custom_agents.protocol1_work import (
    build_agent_protocol1_work_bridge,
    dispatch_gateway_protocol1_outbound,
)
from custom_agents.task_manager import TaskManager
from custom_agents.team_view_reader import TeamViewReader
from custom_agents.thread_records import (
    DisallowedTopologyError,
    build_thread_record_from_protocol1_request,
)
from custom_messages.contracts.routing_v1 import (
    GatewayContext,
    MessageHeader,
    MessageMeta,
)
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType, ProgressState
from custom_messages.wire.frame import body_model
from custom_transport.protocol1.team_agents import TeamAgents
from protocol1_durable.durable_receiver import DeliveryRefused, DurableDelivery
from storage.config import StorageSettings, resolve_storage_settings
from storage.gateway_state_repository import create_gateway_state_repository
from storage.protocol1_replay_ledger import ReplayAdmission, ReplayStatus
from storage.team_custody_repository import (
    NewTaskCustodyRequest,
    TeamCustodyRepository,
)
from team_services.custody import TeamCustodyService
from custom_messages.decisions_ahead import DECISION_FORWARD_RESULT
from team_services.team_view import TeamViewWriter
from tests.test_phase4_team_view import _setup_writer_env

TEAM_ID = "team_r010_stab"
INSTALL_ID = "inst_r010_stab"
NOW = datetime(2026, 12, 7, 9, 0, tzinfo=timezone.utc)


def _sqlite_settings(tmp_path: Path, name: str = "stab.db") -> StorageSettings:
    return resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / name)}})


class _NoopTeamView:
    async def sync_record(self, _record: Any, *, now: datetime) -> None:
        return None


def _make_request_delivery(
    *,
    body: dict[str, Any],
    cert_roles: Sequence[str],
    issuer_agent: Optional[str],
    session_role: Optional[str],
    runtime: str = "lead-host-1",
    now: datetime = NOW,
) -> DurableDelivery:
    msg_id = str(uuid4())
    session = (
        SimpleNamespace(
            agent_role=session_role,
            agent=issuer_agent,
            runtime=runtime,
            session=f"sess_{issuer_agent or 'none'}",
        )
        if session_role is not None
        else None
    )
    from tests.team_services_support import make_test_verified_frame

    verified = make_test_verified_frame(
        "task.request",
        body,
        frame=SimpleNamespace(
            kind="task.request",
            message_id=msg_id,
            causation_id=str(uuid4()),
            issuer=SimpleNamespace(runtime=runtime, agent=issuer_agent),
            audience=SimpleNamespace(target="team_services", id=TEAM_ID),
        ),
        certificate=SimpleNamespace(roles=tuple(cert_roles)),
        session=session,
        authority=None,
    )
    admission = ReplayAdmission(
        receiver_scope=f"team~{TEAM_ID}",
        installation=INSTALL_ID,
        runtime=runtime,
        membership_epoch=1,
        message_id=msg_id,
        kind="task.request",
        frame_digest=f"dig_{msg_id}",
        idempotency_key=f"ik_{msg_id}",
        admitted_at_utc=now,
        keep_until_utc=now + timedelta(days=7),
    )
    return DurableDelivery(
        verified=verified,  # type: ignore[arg-type]
        admission=admission,
        message=SimpleNamespace(),
        stored_at=now,
        arrived_on=f"ua.v1.{INSTALL_ID}.{TEAM_ID}.work.team",
    )


# ---------------------------------------------------------------------------
# A1.1: Colocated worker session on lead_host cert cannot send sideways requests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "requested_topology",
    ["hub_and_spoke", "all_peers"],
    ids=["hub_and_spoke", "all_peers"],
)
async def test_a1_1_colocated_worker_on_lead_host_cert_cannot_send_sideways_task_request(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    requested_topology: str,
) -> None:
    """A1.1 / C03 Option (a): worker sessions sharing a lead_host cert are refused for agent-replying
    task.request copies across all topologies, while the actual lead session succeeds."""

    repo = TeamCustodyRepository(_sqlite_settings(tmp_path, "a1_1.db"))
    svc = TeamCustodyService(
        team_id=TEAM_ID,
        repository=repo,
        team_view=_NoopTeamView(),  # type: ignore[arg-type]
        outbox_fn=lambda: None,
        installation_fn=lambda: INSTALL_ID,
        clock=lambda: NOW,
    )

    adapter, _ = body_model("task.request")

    # 1. Colocated worker session sharing the lead_host certificate attempts sideways delegation.
    sideways_body = build_delegated_task_request_body(
        task_id="sub_sideways_1",
        target_kind="agent",
        target_id="worker_b",
        instructions="Handle this sideways task directly.",
        root_task_id="root_1",
        parent_task_id="sub_worker_a",
        reply_target="agent",
        reply_id="worker_a",
        topology=requested_topology,
    )
    adapter.validate_python(sideways_body)
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        with pytest.raises(DeliveryRefused) as exc_info:
            await svc.handle_task_request_copy(
                _make_request_delivery(
                    body=sideways_body,
                    cert_roles=("lead_host",),
                    issuer_agent="worker_a",
                    session_role="worker",
                )
            )
    assert exc_info.value.reason == "edge_not_allowed"
    assert repo.get(TEAM_ID, "sub_sideways_1") is None
    assert any(
        "event=team_custody_request_requester_refused" in rec.message
        and "session_role=worker" in rec.message
        and "issuer_agent=worker_a" in rec.message
        for rec in caplog.records
    )

    # 2. Same lead_host cert with missing session (session=None) is also refused.
    no_session_body = build_delegated_task_request_body(
        task_id="sub_no_session_1",
        target_kind="pool",
        target_id="Researcher",
        instructions="Missing session role.",
        root_task_id="root_1",
        parent_task_id="root_1",
        reply_target="agent",
        reply_id="lead_1",
    )
    with pytest.raises(DeliveryRefused) as no_sess_exc:
        await svc.handle_task_request_copy(
            _make_request_delivery(
                body=no_session_body,
                cert_roles=("lead_host",),
                issuer_agent="lead_1",
                session_role=None,
            )
        )
    assert no_sess_exc.value.reason == "edge_not_allowed"
    assert repo.get(TEAM_ID, "sub_no_session_1") is None

    # 3. Lead session attempting to spoof another agent as requester_id is refused.
    spoof_body = build_delegated_task_request_body(
        task_id="sub_spoof_1",
        target_kind="pool",
        target_id="Researcher",
        instructions="Spoofed requester.",
        root_task_id="root_1",
        parent_task_id="root_1",
        reply_target="agent",
        reply_id="worker_a",
    )
    with pytest.raises(DeliveryRefused) as spoof_exc:
        await svc.handle_task_request_copy(
            _make_request_delivery(
                body=spoof_body,
                cert_roles=("lead_host",),
                issuer_agent="lead_1",
                session_role="lead",
            )
        )
    assert spoof_exc.value.reason == "edge_not_allowed"
    assert repo.get(TEAM_ID, "sub_spoof_1") is None

    # 4. Authenticated lead session on lead_host cert succeeds and records queued custody.
    lead_body = build_delegated_task_request_body(
        task_id="sub_lead_ok_1",
        target_kind="pool",
        target_id="Researcher",
        instructions="Legitimate lead delegation.",
        root_task_id="root_1",
        parent_task_id="root_1",
        reply_target="agent",
        reply_id="lead_1",
    )
    adapter.validate_python(lead_body)
    status = await svc.handle_task_request_copy(
        _make_request_delivery(
            body=lead_body,
            cert_roles=("lead_host",),
            issuer_agent="lead_1",
            session_role="lead",
        )
    )
    assert status is ReplayStatus.NEW
    stored = repo.get(TEAM_ID, "sub_lead_ok_1")
    assert stored is not None
    assert stored.requester_target == "agent"
    assert stored.requester_id == "lead_1"


# ---------------------------------------------------------------------------
# A1.3: Worker allowed_topologies reads live TeamViewReader without TeamAgents.snapshot()
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a1_3_worker_allowed_topologies_reads_live_team_view_without_fallback_warning(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A1.3: _resolve_allowed_topologies reads TeamViewReader.snapshot().topologies instead of
    calling missing TeamAgents.snapshot(), so live team-view updates reach running workers with
    zero protocol1_allowed_topologies_fallback warnings."""

    env = _setup_writer_env(tmp_path)
    records = env["records"]
    clock = env["clock"]
    team = env["writer"]._team_id

    reader = TeamViewReader(
        team,
        records_fn=lambda: records,
        trust_fn=lambda: env["trust"],
        clock=clock,
        liveness_interval_seconds=10.0,
    )
    # Construct a real TeamAgents instance (which has no .snapshot() method) and attach it
    # to the process host so any regression back to agent_requests.team_view().snapshot() fails.
    team_agents = TeamAgents(SimpleNamespace(clock=clock), team)
    team_agents.ready.set()
    assert not hasattr(team_agents, "snapshot")

    tm = TaskManager(storage_settings=_sqlite_settings(tmp_path, "worker_topo.db"))
    tm.set_owner_identity("worker_topo_1", "Worker", team, "Researcher")

    host = SimpleNamespace(
        team=team,
        profile=SimpleNamespace(runtime="worker-host-1"),
        host=None,
        team_agents=team_agents,
        team_view_reader=reader,
    )
    agent = SimpleNamespace(
        id="worker_topo_1",
        team_id=team,
        is_team_lead=False,
        named_agent_type="Researcher",
        task_manager=tm,
        instance_config_path=None,
        logger=logging.getLogger("test.a1_3"),
        protocol1=AgentProtocol1Collaborators(),
        worker_pool_state=AgentWorkerPoolState(),
        runtime_housekeeping=AgentRuntimeHousekeepingState(),
    )

    configure_process_host(host)
    stop = asyncio.Event()
    watch_task = asyncio.create_task(reader.run(None, stop))
    try:
        await asyncio.wait_for(reader.ready.wait(), timeout=2.0)

        bridge = build_agent_protocol1_work_bridge(
            agent,
            host,
            inbox_ready=lambda: True,
            on_admitted=lambda: None,
            clock=clock,
        )

        caplog.clear()
        with caplog.at_level(logging.WARNING):
            # Before any topologies entry is published, falls back cleanly to configured default.
            assert bridge._current_allowed_topologies() == ("hub_and_spoke",)
            all_peers_req_body = build_delegated_task_request_body(
                task_id="sub_topo_check_1",
                target_kind="agent",
                target_id="worker_topo_1",
                instructions="Check topology admission.",
                root_task_id="root_topo_1",
                parent_task_id="root_topo_1",
                reply_target="agent",
                reply_id="lead_1",
                topology="all_peers",
            )
            from tests.team_services_support import make_test_verified_frame

            all_peers_verified = make_test_verified_frame(
                "task.request",
                all_peers_req_body,
                frame=SimpleNamespace(
                    kind="task.request",
                    message_id=str(uuid4()),
                    issuer=SimpleNamespace(runtime="lead-host-1", agent="lead_1"),
                    audience=SimpleNamespace(target="agent", id="worker_topo_1"),
                ),
                certificate=SimpleNamespace(roles=("lead_host",)),
                session=SimpleNamespace(agent_role="lead"),
                authority=None,
            )
            all_peers_decoded = SimpleNamespace(
                task_id="sub_topo_check_1",
                reply_target="agent",
                reply_id="lead_1",
                origin="delegation",
                root_task_id="root_topo_1",
                parent_task_id="root_topo_1",
                delivery_ref=None,
                conversation_id=None,
                person_ref=None,
                schedule_id=None,
                objective_id=None,
            )
            # C12: Admission decision refuses all_peers before live team-view expansion.
            with pytest.raises(DisallowedTopologyError):
                build_thread_record_from_protocol1_request(
                    all_peers_verified,  # type: ignore[arg-type]
                    all_peers_decoded,
                    team_id=team,
                    owner_agent_id="worker_topo_1",
                    allowed_topologies=bridge._current_allowed_topologies(),
                    now=clock().isoformat(),
                )

            # Publish a live topologies update expanding allowed topologies.
            writer_expanded = TeamViewWriter(
                team_id=team,
                records_fn=lambda: records,
                repository=env["custody_repo"],
                clock=clock,
                allowed_topologies=("hub_and_spoke", "all_peers"),
                default_topology="hub_and_spoke",
            )
            assert await writer_expanded.sync_topologies(now=clock(), force=True) is True
            for _ in range(40):
                if bridge._current_allowed_topologies() == ("hub_and_spoke", "all_peers"):
                    break
                await asyncio.sleep(0.02)
            assert bridge._current_allowed_topologies() == ("hub_and_spoke", "all_peers")
            # C12: Admission decision now accepts all_peers using the live provider value.
            admitted_rec = build_thread_record_from_protocol1_request(
                all_peers_verified,  # type: ignore[arg-type]
                all_peers_decoded,
                team_id=team,
                owner_agent_id="worker_topo_1",
                allowed_topologies=bridge._current_allowed_topologies(),
                now=clock().isoformat(),
            )
            assert admitted_rec.topology == "all_peers"

            # Narrow allowed topologies back live while the worker is still running.
            writer_narrowed = TeamViewWriter(
                team_id=team,
                records_fn=lambda: records,
                repository=env["custody_repo"],
                clock=clock,
                allowed_topologies=("hub_and_spoke", "same_type_peers"),
                default_topology="hub_and_spoke",
            )
            assert await writer_narrowed.sync_topologies(now=clock() + timedelta(seconds=1), force=True) is True
            for _ in range(40):
                if bridge._current_allowed_topologies() == ("hub_and_spoke", "same_type_peers"):
                    break
                await asyncio.sleep(0.02)
            assert bridge._current_allowed_topologies() == ("hub_and_spoke", "same_type_peers")
            with pytest.raises(DisallowedTopologyError):
                build_thread_record_from_protocol1_request(
                    all_peers_verified,  # type: ignore[arg-type]
                    all_peers_decoded,
                    team_id=team,
                    owner_agent_id="worker_topo_1",
                    allowed_topologies=bridge._current_allowed_topologies(),
                    now=clock().isoformat(),
                )

            # Also verify when team_view_reader is absent (only TeamAgents present): no crash or warning.
            host.team_view_reader = None
            assert bridge._current_allowed_topologies() == ("hub_and_spoke",)

        fallback_warnings = [
            rec for rec in caplog.records if "protocol1_allowed_topologies_fallback" in rec.message
        ]
        assert fallback_warnings == []
    finally:
        stop.set()
        await asyncio.wait_for(watch_task, timeout=2.0)
        configure_process_host(None)


# ---------------------------------------------------------------------------
# A1.2 / C01 / C02 / C09: decisions_ahead >6s outage single-answer & custody consistency
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a1_2_gateway_durable_answer_marker_upgrade_and_single_delivery_across_races_status_rewrites_and_restart(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A1.2 / C01 / C09: Gateway enforces durable at-most-one terminal task.result delivery using
    dedicated answered_message_id/answered_at columns (with schema upgrade from older DB), survives
    status rewrites and gateway restarts, still delivers deliberate late answers after a closed wait,
    and reaps per-task locks."""

    from custom_messages.wire.encoding import format_timestamp
    from custom_messages.wire.frame import Receiver, verify_frame
    from tests.message_contract_support import NOW as CONTRACT_NOW
    from tests.test_gateway_protocol1_work import (
        _setup_gateway_stack,
        _sign_task_result,
    )
    from tests.test_protocol1_durable_receiver import TEAM as GW_TEAM
    from tests.test_protocol1_durable_receiver import _FakeClock

    clock = _FakeClock(CONTRACT_NOW)
    env = _setup_gateway_stack(tmp_path, clock)
    gw_db = tmp_path / "gateway.db"

    # 1. Schema upgrade check: drop new columns from gateway_requests and confirm ensure_column restores them.
    with sqlite3.connect(gw_db) as conn:
        cols = {row[1] for row in conn.execute("PRAGMA table_info(gateway_requests)").fetchall()}
        assert {"answered_message_id", "answered_at"}.issubset(cols)
        conn.execute("ALTER TABLE gateway_requests DROP COLUMN answered_message_id")
        conn.execute("ALTER TABLE gateway_requests DROP COLUMN answered_at")
        conn.commit()
    upgraded_repo = create_gateway_state_repository(_sqlite_settings(tmp_path, "gateway.db"))
    with sqlite3.connect(gw_db) as conn:
        cols_after = {row[1] for row in conn.execute("PRAGMA table_info(gateway_requests)").fetchall()}
        assert {"answered_message_id", "answered_at"}.issubset(cols_after)

    request_service: GatewayRequestService = env["request_service"]
    state_repo = env["state_repo"]
    bridge: GatewayProtocol1WorkBridge = env["bridge"]
    delivery_refs = env["delivery_refs"]
    unsolicited = env["unsolicited"]

    def _register_thread_request(
        *,
        session_key: str,
        conv_id: str,
        corr_id: str,
        task_id: str,
        run_state: Optional[str] = "running",
        status: str = "running",
    ) -> str:
        state_repo.upsert_session(
            session_key=session_key,
            channel_name="web_chat",
            user_id="alice",
            chat_id=f"chat_{session_key}",
            thread_id=None,
            conversation_id=conv_id,
            last_task_id=task_id,
            manager_agent_id="lead_1",
            owner_canonical_user_id="usr_alice",
        )
        request_service.record(
            correlation_id=corr_id,
            session_key=session_key,
            request_kind="chat",
            request_text="Please summarize.",
            conversation_id=conv_id,
            followup_to_task_id=None,
            status=status,
            owner_canonical_user_id="usr_alice",
            active_task_id=task_id,
            run_state=run_state,
        )
        return str(delivery_refs.ref(session_key))

    def _make_edge_result_delivery(
        *,
        task_id: str,
        delivery_ref: str,
        conv_id: str,
        answer_text: str,
        seq: int = 1,
        signer_id: Any = None,
    ) -> DurableDelivery:
        signer = signer_id or env["lead_id"]
        signed = _sign_task_result(
            lead_id=signer,
            clock=clock,
            task_id=task_id,
            delivery_ref=delivery_ref,
            conversation_id=conv_id,
            edge_id="web",
            answer_text=answer_text,
            sequence=seq,
        )
        verified = verify_frame(
            signed.frame_bytes,
            arrived_on=signed.subject,
            trust=env["trust"],
            receiver=Receiver(
                env["gw_id"].installation,
                GW_TEAM,
                "edge",
                "web",
                env["gw_id"].runtime,
            ),
            now=clock(),
            replay=lambda _key: None,
            headers=signed.headers,
            stored_at=clock(),
        )
        admission = ReplayAdmission(
            receiver_scope=f"gateway:{GW_TEAM}",
            installation=env["gw_id"].installation,
            runtime=verified.frame.issuer.runtime,
            membership_epoch=1,
            message_id=verified.frame.message_id,
            kind="task.result",
            frame_digest=f"dig:{verified.frame.message_id}",
            idempotency_key=f"task.result:{task_id}:{verified.frame.message_id}",
            admitted_at_utc=clock(),
            keep_until_utc=clock() + timedelta(days=7),
        )
        return DurableDelivery(
            verified=verified,
            admission=admission,
            message=SimpleNamespace(),
            stored_at=clock(),
            arrived_on=f"ua.v1.{env['gw_id'].installation}.{GW_TEAM}.edge.web",
        )

    # 2. Arrival order A (lead first -> status rewritten while run_state='running' -> second result suppressed).
    ref_a = _register_thread_request(
        session_key="sess_order_a",
        conv_id="conv_a",
        corr_id="corr_a",
        task_id="root_race_a",
        run_state="running",
        status="running",
    )
    del_a1 = _make_edge_result_delivery(
        task_id="root_race_a", delivery_ref=ref_a, conv_id="conv_a", answer_text="Lead answer A", seq=1
    )
    assert await bridge.handle_edge_delivery(del_a1) is ReplayStatus.NEW
    assert len(unsolicited) == 1
    assert unsolicited[-1].msg_content.answer.answer == "Lead answer A"
    assert bridge._task_result_locks._entries == {}

    # Other flows overwrite status (credential setup / manager_unavailable) while run_state is still running.
    request_service.update_status("corr_a", "waiting_for_credential_result")
    request_service.update_status("corr_a", "manager_unavailable")
    req_a = request_service.get("corr_a")
    assert req_a is not None and req_a.run_state == "running" and req_a.status == "manager_unavailable"

    # Second root task.result (e.g. team_services decisions_ahead forward after >6s outage) is suppressed!
    del_a2 = _make_edge_result_delivery(
        task_id="root_race_a", delivery_ref=ref_a, conv_id="conv_a", answer_text="Forwarded duplicate A", seq=2
    )
    caplog.clear()
    with caplog.at_level(logging.INFO):
        assert await bridge.handle_edge_delivery(del_a2) is ReplayStatus.DUPLICATE
    assert len(unsolicited) == 1
    assert "event=gateway_edge_duplicate_terminal_result_suppressed" in caplog.text
    assert bridge._task_result_locks._entries == {}

    # 3. Arrival order B (first answer delivered -> gateway restarts -> second answer suppressed across restart).
    ref_b = _register_thread_request(
        session_key="sess_order_b",
        conv_id="conv_b",
        corr_id="corr_b",
        task_id="root_race_b",
        run_state="running",
        status="running",
    )
    del_b1 = _make_edge_result_delivery(
        task_id="root_race_b", delivery_ref=ref_b, conv_id="conv_b", answer_text="Forwarded answer B", seq=1
    )
    assert await bridge.handle_edge_delivery(del_b1) is ReplayStatus.NEW
    assert len(unsolicited) == 2

    # Simulate gateway restart: brand-new GatewayRequestService & GatewayProtocol1WorkBridge over same SQLite DB.
    restarted_requests = GatewayRequestService(
        repository=upgraded_repo,
        unit_of_work_factory=upgraded_repo,
    )
    restarted_bridge = GatewayProtocol1WorkBridge(
        team_id=GW_TEAM,
        edge_ids=("web",),
        outbox=env["outbox"],
        replay_ledger=env["replay_ledger"],
        projection=env["projection"],
        requests=restarted_requests,
        manager_client=env["manager_client"],
        identity_provider=lambda: env["gw_id"],
        admin_targets_resolver=lambda: (),
        clock=clock,
    )
    del_b2 = _make_edge_result_delivery(
        task_id="root_race_b", delivery_ref=ref_b, conv_id="conv_b", answer_text="Late lead answer B", seq=2
    )
    assert await restarted_bridge.handle_edge_delivery(del_b2) is ReplayStatus.DUPLICATE
    assert len(unsolicited) == 2
    assert restarted_bridge._task_result_locks._entries == {}

    # 4. Deliberate late answer after closed reply wait (run_state='finished', status='completed', unanswered)
    # MUST still be delivered once, and any subsequent duplicate suppressed.
    ref_c = _register_thread_request(
        session_key="sess_late_c",
        conv_id="conv_c",
        corr_id="corr_c",
        task_id="root_late_c",
        run_state="finished",
        status="completed",
    )
    del_c1 = _make_edge_result_delivery(
        task_id="root_late_c", delivery_ref=ref_c, conv_id="conv_c", answer_text="Late answer after closed wait", seq=1
    )
    assert await restarted_bridge.handle_edge_delivery(del_c1) is ReplayStatus.NEW
    assert len(unsolicited) == 3
    assert unsolicited[-1].msg_content.answer.answer == "Late answer after closed wait"

    del_c2 = _make_edge_result_delivery(
        task_id="root_late_c", delivery_ref=ref_c, conv_id="conv_c", answer_text="Second late answer C", seq=2
    )
    assert await restarted_bridge.handle_edge_delivery(del_c2) is ReplayStatus.DUPLICATE
    assert len(unsolicited) == 3

    # 5. C13: A failed handle_response (or crash before replay recording) must let JetStream
    # redeliver the SAME message_id and succeed once (never losing the answer), while a
    # different-message second result returns DUPLICATE and stages zero blobs!
    ref_d = _register_thread_request(
        session_key="sess_retry_d",
        conv_id="conv_d",
        corr_id="corr_d",
        task_id="root_retry_d",
        run_state="running",
        status="running",
    )
    del_d1 = _make_edge_result_delivery(
        task_id="root_retry_d", delivery_ref=ref_d, conv_id="conv_d", answer_text="Answer D after retry", seq=1
    )
    orig_handle_response = restarted_bridge._manager_client.handle_response
    fail_once = {"failed": False}

    async def _flaky_handle_response(envelope: Any) -> Any:
        if not fail_once["failed"]:
            fail_once["failed"] = True
            raise RuntimeError("transient chat delivery failure")
        return await orig_handle_response(envelope)

    restarted_bridge._manager_client.handle_response = _flaky_handle_response  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="transient chat delivery failure"):
        await restarted_bridge.handle_edge_delivery(del_d1)
    assert len(unsolicited) == 3

    # Redeliver the exact same DurableDelivery (same message_id) -> succeeds with NEW!
    assert await restarted_bridge.handle_edge_delivery(del_d1) is ReplayStatus.NEW
    assert len(unsolicited) == 4
    assert unsolicited[-1].msg_content.answer.answer == "Answer D after retry"
    restarted_bridge._manager_client.handle_response = orig_handle_response  # type: ignore[method-assign]

    # Different-message duplicate on root_retry_d must be suppressed BEFORE _resolve_result_blobs!
    blob_calls: list[str] = []
    orig_resolve_blobs = restarted_bridge._resolve_result_blobs

    async def _spy_resolve_blobs(*args: Any, **kwargs: Any) -> Any:
        blob_calls.append(str(kwargs.get("message_id") or ""))
        return await orig_resolve_blobs(*args, **kwargs)

    restarted_bridge._resolve_result_blobs = _spy_resolve_blobs  # type: ignore[method-assign]
    del_d2 = _make_edge_result_delivery(
        task_id="root_retry_d", delivery_ref=ref_d, conv_id="conv_d", answer_text="Duplicate D2", seq=2
    )
    assert await restarted_bridge.handle_edge_delivery(del_d2) is ReplayStatus.DUPLICATE
    assert len(unsolicited) == 4
    assert blob_calls == []
    restarted_bridge._resolve_result_blobs = orig_resolve_blobs  # type: ignore[method-assign]

    # 6. C16: A secondary gateway_requests row (e.g., guidance/control row with run_state=None
    # and answered_message_id=NULL) sharing the same active_task_id created AFTER the first answer
    # must NOT let a different-message terminal task.result slip through!
    request_service.record(
        correlation_id="corr_d_guidance_row",
        session_key="sess_retry_d",
        request_kind="interactive",
        request_text="Follow-up guidance row",
        conversation_id="conv_d",
        followup_to_task_id=None,
        active_task_id="root_retry_d",
        run_state=None,
        status="pending",
    )
    del_d3 = _make_edge_result_delivery(
        task_id="root_retry_d", delivery_ref=ref_d, conv_id="conv_d", answer_text="Duplicate D3 after guidance row", seq=3
    )
    assert await restarted_bridge.handle_edge_delivery(del_d3) is ReplayStatus.DUPLICATE
    assert len(unsolicited) == 4
    # 7. C18: Direct repository-level coverage of claim_request_terminal_result (bypassing
    # bridge pre-check): (a) two rows sharing active_task_id where row 1 holds m1 refuses m2
    # and leaves row 2 NULL; (b) repeated claim with m1 returns (True, m1); (c) unknown task_id
    # with no rows returns (True, m_none).
    request_service.record(
        correlation_id="corr_repo_direct_1",
        session_key="sess_retry_d",
        request_kind="interactive",
        request_text="Direct repo primary row",
        conversation_id="conv_repo_direct",
        followup_to_task_id=None,
        active_task_id="root_repo_direct",
        run_state="running",
        status="running",
    )
    assert upgraded_repo.claim_request_terminal_result(
        active_task_id="root_repo_direct",
        message_id="msg_direct_1",
        answered_at=format_timestamp(clock()),
    ) == (True, "msg_direct_1")
    # Insert a second row sharing active_task_id with answered_message_id=NULL (guidance/control row).
    request_service.record(
        correlation_id="corr_repo_direct_2",
        session_key="sess_retry_d",
        request_kind="interactive",
        request_text="Direct repo secondary guidance row",
        conversation_id="conv_repo_direct",
        followup_to_task_id=None,
        active_task_id="root_repo_direct",
        run_state=None,
        status="pending",
    )
    assert upgraded_repo.claim_request_terminal_result(
        active_task_id="root_repo_direct",
        message_id="msg_direct_2",
        answered_at=format_timestamp(clock()),
    ) == (False, "msg_direct_1")
    with sqlite3.connect(gw_db) as conn:
        row2_marker = conn.execute(
            "SELECT answered_message_id FROM gateway_requests WHERE correlation_id = ?",
            ("corr_repo_direct_2",),
        ).fetchone()
    assert row2_marker is not None and row2_marker[0] is None
    # Repeated claim with the winning message_id is idempotent.
    assert upgraded_repo.claim_request_terminal_result(
        active_task_id="root_repo_direct",
        message_id="msg_direct_1",
        answered_at=format_timestamp(clock()),
    ) == (True, "msg_direct_1")
    # Task with no gateway_requests rows returns (True, message_id).
    assert upgraded_repo.claim_request_terminal_result(
        active_task_id="root_repo_no_rows",
        message_id="msg_no_rows",
        answered_at=format_timestamp(clock()),
    ) == (True, "msg_no_rows")
    assert format_timestamp(clock())  # sanity: timestamp helper used cleanly


@pytest.mark.asyncio
async def test_a1_2_team_services_and_lead_decisions_ahead_over_6s_outage_no_double_answer_or_former_holder(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A1.2 / C02: When decisions_ahead closes root custody after a >6s team_services outage,
    holder_agent_id stays intact, late lead root task.result copy is accepted idempotently with
    zero former-holder/late-work/custody.moved side effects, and lead outbound suppresses duplicate sends."""

    from tests.test_phase4_decisions_ahead import (
        TEAM_EX,
        _fake_delivery,
        _make_outbox_harness,
        _seed_root_and_subtask,
    )

    now = NOW
    settings, custody_repo, svc, published = _make_outbox_harness(tmp_path, "a1_2_ts.db", now)
    _seed_root_and_subtask(
        custody_repo,
        now=now,
        root_task_id="root_outage_1",
        subtask_id="sub_outage_1",
        decisions=[{"decision_id": "da_outage_1", "kind": DECISION_FORWARD_RESULT}],
    )

    # 1. team_services returns and processes worker's earlier subtask result copy first.
    sub_result_delivery = _fake_delivery(
        kind="task.result",
        body={
            "task_id": "sub_outage_1",
            "sequence": 1,
            "outcome": {
                "state": "completed",
                "custody_token": 1,
                "answer": {"form": "text", "text": "Worker final answer"},
            },
        },
        cert_roles=("worker_host",),
        issuer_runtime="rt_worker",
        issuer_agent="worker_1",
        agent_role="worker",
        now=now + timedelta(seconds=8),
    )
    assert await svc.handle_task_result_copy(sub_result_delivery) is ReplayStatus.NEW

    root_after_da = custody_repo.get(TEAM_EX, "root_outage_1")
    assert root_after_da is not None
    assert root_after_da.state == "completed"
    assert root_after_da.decision_ahead_result_forwarded is True
    # C02: holder_agent_id stays naming the lead, matching all other terminal rows.
    assert root_after_da.holder_agent_id == "lead_1"
    forwarded_count = len(published)
    assert forwarded_count >= 1

    # 2. Lead's late root task.result copy (published after >6s deferral timeout) arrives next.
    late_lead_root_delivery = _fake_delivery(
        kind="task.result",
        body={
            "task_id": "root_outage_1",
            "sequence": 1,
            "delivery_ref": "dr_root_outage_0123456789",
            "conversation_id": "conv_root_outage_1",
            "outcome": {
                "state": "completed",
                "custody_token": 1,
                "answer": {"form": "text", "text": "Lead fallback answer"},
            },
        },
        cert_roles=("lead_host",),
        issuer_runtime="rt_lead",
        issuer_agent="lead_1",
        agent_role="lead",
        now=now + timedelta(seconds=9),
    )
    caplog.clear()
    with caplog.at_level(logging.INFO):
        late_status = await svc.handle_task_result_copy(late_lead_root_delivery)
    assert late_status is ReplayStatus.NEW
    assert "event=team_custody_decision_ahead_late_root_result_ignored" in caplog.text
    # C02: No former-holder rows, no late-work records, and no extra custody.moved outbox frames!
    assert len(published) == forwarded_count
    with sqlite3.connect(tmp_path / "a1_2_ts.db") as conn:
        former_cnt = conn.execute(
            "SELECT COUNT(*) FROM team_services_task_former_holders WHERE team_id = ? AND task_id = ?",
            (TEAM_EX, "root_outage_1"),
        ).fetchone()[0]
        late_cnt = conn.execute(
            "SELECT COUNT(*) FROM team_services_late_work WHERE team_id = ? AND task_id = ?",
            (TEAM_EX, "root_outage_1"),
        ).fetchone()[0]
    assert former_cnt == 0
    assert late_cnt == 0

    # 3. Lead outbound dispatch suppresses publishing a duplicate root task.result when already forwarded.
    send_mock = AsyncMock()
    closed_ids: list[str] = []
    fake_bridge = SimpleNamespace(
        team_id=TEAM_EX,
        team_custody_repo=custody_repo,
        send_task_result=send_mock,
        custody_coordinator=SimpleNamespace(record_task_closed=lambda tid: closed_ids.append(tid)),
        _work_ledger=lambda: None,
    )
    fake_agent = SimpleNamespace(
        id="lead_1",
        team_id=TEAM_EX,
        user_queue_postfix="user_queue",
        protocol1=AgentProtocol1Collaborators(
            work_bridge=fake_bridge,
            custody_coordinator=fake_bridge.custody_coordinator,
        ),
        _protocol1_default_edge="web",
        worker_pool_state=AgentWorkerPoolState(),
        runtime_housekeeping=AgentRuntimeHousekeepingState(),
    )
    from custom_messages.contracts.envelope_v1 import MessageEnvelope

    lead_response_env = MessageEnvelope(
        msg_header=MessageHeader(from_agent_id="lead_1", to_routing_path=f"{TEAM_EX}_user_queue"),
        msg_meta=MessageMeta(
            gateway_context=GatewayContext(delivery_ref="dr_root_outage_1"),
            conversation_id="conv_root_outage_1",
        ),
        msg_content=Task(
            task_id="root_outage_1",
            task_type=MessageMetaType.RESPONSE,
            task_state=[(ProgressState.COMPLETED, now.isoformat())],
            answer="Duplicate lead answer",
        ),
    )
    caplog.clear()
    with caplog.at_level(logging.INFO):
        handled = await dispatch_gateway_protocol1_outbound(
            fake_agent,
            envelope=lead_response_env,
            routing_key=f"{TEAM_EX}_user_queue",
        )
    assert handled is True
    send_mock.assert_not_awaited()

    # 4. C14: Remote lead without colocated team_custody_repo (team_custody_repo=None) falls back
    # to task-scoped newest-first WorkLedger query and still suppresses duplicate outbound even
    # when >200 unrelated ledger events exist on other tasks!
    from custom_agents.work_ledger import (
        LABEL_KIND_SUBTASK,
        WorkLedger,
        WorkLedgerChanges,
        WorkLedgerEventAppend,
        WorkLedgerLabelAllocation,
        WorkLedgerTaskUpsert,
    )
    from custom_agents.work_ledger_effects import build_ledger_effect_changes
    from storage.config import resolve_storage_settings
    from storage.runtime_state_repository import create_runtime_state_repository

    ledger_storage = resolve_storage_settings(
        {"backend": "sqlite", "sqlite": {"path": str(tmp_path / "a1_2_remote_ledger.db")}}
    )
    ledger_repo = create_runtime_state_repository(ledger_storage)
    remote_ledger = WorkLedger(
        repository=ledger_repo,
        team_id=TEAM_EX,
        owner_agent_id="lead_1",
    )
    remote_ledger.apply_changes(
        WorkLedgerChanges(
            task_upserts=(
                WorkLedgerTaskUpsert(
                    task_id="root_outage_1",
                    root_task_id="root_outage_1",
                    parent_task_id=None,
                    person_ref="usr_alice",
                    intent_text="Root task",
                    now=now.isoformat(),
                ),
                WorkLedgerTaskUpsert(
                    task_id="root_other",
                    root_task_id="root_other",
                    parent_task_id=None,
                    person_ref="usr_alice",
                    intent_text="Busy unrelated task",
                    now=now.isoformat(),
                ),
            ),
            label_allocations=(
                WorkLedgerLabelAllocation(
                    task_id="root_outage_1",
                    label_kind=LABEL_KIND_SUBTASK,
                    record_id="sub_outage_1",
                    summary="Delegated subtask",
                    metadata={
                        "decisions_ahead": [
                            {"decision_id": "da_outage_1", "kind": DECISION_FORWARD_RESULT}
                        ]
                    },
                    now=now.isoformat(),
                ),
            ),
        )
    )
    # Seed 225 unrelated events on another task AND 450 pre-fact events on root_outage_1 itself
    # so C14/C19/C21 exercises at least two real SQLite cursor continuation pages (after_seq > 0)
    # before locating decision_ahead_used!
    unrelated_events = tuple(
        WorkLedgerEventAppend(
            event_id=f"ev_noise_{i}",
            task_id="root_other",
            root_task_id="root_other",
            person_ref="usr_alice",
            kind="ledger.fact",
            effect="record",
            summary=f"Noise event {i}",
            details={"fact_type": "note", "idx": i},
            now=(now + timedelta(seconds=i)).isoformat(),
        )
        for i in range(225)
    )
    pre_fact_root_events = tuple(
        WorkLedgerEventAppend(
            event_id=f"ev_root_before_{i}",
            task_id="root_outage_1",
            root_task_id="root_outage_1",
            person_ref="usr_alice",
            kind="ledger.fact",
            effect="record",
            summary=f"Pre-fact root event {i}",
            details={"fact_type": "note", "idx": i},
            now=(now + timedelta(seconds=230 + i)).isoformat(),
        )
        for i in range(450)
    )
    remote_ledger.apply_changes(WorkLedgerChanges(events=unrelated_events + pre_fact_root_events))
    # Emit the real ledger.fact(decision_ahead_used) through build_ledger_effect_changes to verify exact schema match.
    da_fact_changes = build_ledger_effect_changes(
        "ledger.fact",
        {
            "task_id": "root_outage_1",
            "fact_id": "fact_da_1",
            "fact": {
                "type": "decision_ahead_used",
                "decision_id": "da_outage_1",
                "produced_message_id": "msg_da_1",
            },
        },
        event_id="ev_da_used_1",
        task_id="root_outage_1",
        root_task_id="root_outage_1",
        person_ref="usr_alice",
        now=(now + timedelta(seconds=700)).isoformat(),
    )
    remote_ledger.apply_changes(da_fact_changes)
    # Also append 65 post-fact events on root_outage_1 itself so a fixed newest-50 window
    # would miss decision_ahead_used.
    post_fact_root_events = tuple(
        WorkLedgerEventAppend(
            event_id=f"ev_root_after_{i}",
            task_id="root_outage_1",
            root_task_id="root_outage_1",
            person_ref="usr_alice",
            kind="ledger.fact",
            effect="record",
            summary=f"Post-fact root event {i}",
            details={"fact_type": "note", "idx": i},
            now=(now + timedelta(seconds=710 + i)).isoformat(),
        )
        for i in range(65)
    )
    remote_ledger.apply_changes(WorkLedgerChanges(events=post_fact_root_events))

    remote_send_mock = AsyncMock()
    remote_closed_ids: list[str] = []
    remote_bridge = SimpleNamespace(
        team_id=TEAM_EX,
        team_custody_repo=None,
        send_task_result=remote_send_mock,
        custody_coordinator=SimpleNamespace(record_task_closed=lambda tid: remote_closed_ids.append(tid)),
        _work_ledger=lambda: remote_ledger,
    )
    remote_agent = SimpleNamespace(
        id="lead_1",
        team_id=TEAM_EX,
        user_queue_postfix="user_queue",
        protocol1=AgentProtocol1Collaborators(
            work_bridge=remote_bridge,
            custody_coordinator=remote_bridge.custody_coordinator,
        ),
        _protocol1_default_edge="web",
        worker_pool_state=AgentWorkerPoolState(),
        runtime_housekeeping=AgentRuntimeHousekeepingState(),
    )
    handled_remote = await dispatch_gateway_protocol1_outbound(
        remote_agent,
        envelope=lead_response_env,
        routing_key=f"{TEAM_EX}_user_queue",
    )
    assert handled_remote is True
    remote_send_mock.assert_not_awaited()
    assert remote_closed_ids == ["root_outage_1"]
    assert closed_ids == ["root_outage_1"]
    assert "event=protocol1_root_result_suppressed_by_decision_ahead" in caplog.text

    # C21: If a ledger hits the 20-page scan cap without returning a short page or finding
    # decision_ahead_used, log event=decision_ahead_lookup_page_cap instead of failing silently.
    from custom_agents.protocol1_work import _root_already_forwarded_by_decision_ahead

    class _FullPageLedger:
        def list_labels(self, *, task_id: str) -> list[Any]:
            return [
                SimpleNamespace(
                    label_kind=LABEL_KIND_SUBTASK,
                    metadata={"decisions_ahead": [{"decision_id": "da_cap_1", "kind": DECISION_FORWARD_RESULT}]},
                )
            ]

        def query_events_since(
            self,
            *,
            after_seq: int = 0,
            limit: int = 200,
            task_id: Optional[str] = None,
            newest_first: bool = False,
        ) -> Any:
            events = tuple(
                SimpleNamespace(
                    event_seq=after_seq + i + 1,
                    task_id=task_id,
                    details={"fact_type": "note"},
                )
                for i in range(limit)
            )
            return SimpleNamespace(events=events)

    cap_bridge = SimpleNamespace(
        team_id=TEAM_EX,
        team_custody_repo=None,
        _work_ledger=lambda: _FullPageLedger(),
    )
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        assert await _root_already_forwarded_by_decision_ahead(cap_bridge, "root_cap_1") is False
    assert "event=decision_ahead_lookup_page_cap" in caplog.text


# ---------------------------------------------------------------------------
# A1.4 / C05: task.stop arriving before custody.confirmed sends cancelled task.result
# ---------------------------------------------------------------------------


def _make_stop_verified(task_id: str, *, stop_id: str, reason: str, requester: str = "lead_1") -> Any:
    from custom_messages.wire.encoding import format_timestamp
    from tests.team_services_support import make_test_verified_frame

    return make_test_verified_frame(
        "task.stop",
        {
            "task_id": task_id,
            "stop_id": stop_id,
            "reason": reason,
            "cascade_to_subtasks": True,
        },
        frame=SimpleNamespace(
            kind="task.stop",
            message_id=str(uuid4()),
            issuer=SimpleNamespace(runtime="lead-host-1", agent=requester),
            audience=SimpleNamespace(target="agent", id="worker_stop_1"),
            expires_at=format_timestamp(NOW + timedelta(hours=1)),
        ),
        certificate=SimpleNamespace(roles=("lead_host",)),
        session=SimpleNamespace(agent_role="lead"),
        authority=None,
    )


def _make_confirmed_verified(
    task_id: str,
    *,
    custody_token: int = 1,
    sequence: int = 1,
    root_task_id: Optional[str] = None,
) -> Any:
    from custom_messages.wire.encoding import format_timestamp

    raw_doc: dict[str, Any] = {
        "body": {
            "task_id": task_id,
            "custody_token": custody_token,
            "sequence": sequence,
            "reason": "claimed",
            "custody_window": {"renewed_by": "host_record", "seconds": 120},
        }
    }
    authority_obj: Any = None
    if root_task_id:
        raw_doc["authority"] = {
            "token_id": "01950000-0000-7000-8000-000000000001",
            "issuer": {
                "installation": INSTALL_ID,
                "runtime": "gateway-1",
                "membership_epoch": 1,
                "key_id": "k1",
            },
            "audience": {"installation": INSTALL_ID, "team": TEAM_ID},
            "bound_to": {"type": "root_task", "id": root_task_id, "request_id": root_task_id},
            "issued_at": format_timestamp(NOW),
            "expires_at": format_timestamp(NOW + timedelta(hours=1)),
            "algorithm": "ed25519",
            "signature": "A" * 86,
        }
        authority_obj = SimpleNamespace(
            token=SimpleNamespace(
                bound_to=SimpleNamespace(type="root_task", id=root_task_id, request_id=root_task_id),
                person=None,
            )
        )
    from tests.team_services_support import make_test_verified_frame

    return make_test_verified_frame(
        "custody.confirmed",
        raw_doc["body"],
        frame=SimpleNamespace(
            kind="custody.confirmed",
            message_id=str(uuid4()),
            issuer=SimpleNamespace(runtime="team-services", agent=None),
            audience=SimpleNamespace(target="agent", id="worker_stop_1"),
        ),
        raw=raw_doc,
        certificate=SimpleNamespace(roles=("team_services",)),
        session=None,
        authority=authority_obj,
    )


def _build_worker_stop_harness(
    tmp_path: Path,
    db_name: str,
    *,
    monkeypatch: pytest.MonkeyPatch,
) -> dict[str, Any]:
    settings = _sqlite_settings(tmp_path, db_name)
    tm = TaskManager(storage_settings=settings)
    tm.set_owner_identity("worker_stop_1", "WorkerStop", TEAM_ID, "Researcher")
    sent_results: list[dict[str, Any]] = []
    sent_handbacks: list[dict[str, Any]] = []

    async def _fake_send_outbound(
        _agent: Any,
        *,
        message: Any,
        routing_key: Optional[str],
        custody_token: Optional[int] = None,
    ) -> None:
        sent_results.append(
            {
                "task": message.msg_content,
                "routing_key": routing_key,
                "custody_token": custody_token,
            }
        )

    monkeypatch.setattr("custom_agents.protocol1_work.send_agent_outbound", _fake_send_outbound)

    shared_locks = PerTaskLockRegistry()
    control_coord = Protocol1ControlCoordinator(
        agent_id="worker_stop_1",
        task_lock_registry=shared_locks,
        clock=lambda: NOW,
        logger=logging.getLogger("test.a1_4.control"),
    )
    agent = SimpleNamespace(
        id="worker_stop_1",
        name="WorkerStop",
        team_id=TEAM_ID,
        is_team_lead=False,
        named_agent_type="Researcher",
        task_manager=tm,
        named_agent_type_queue_map={f"{TEAM_ID}_user": f"{TEAM_ID}_user_queue"},
        runtime_housekeeping=AgentRuntimeHousekeepingState(
            agent_id_by_name={},
            stop_reasons_by_task_id={},
            stop_reply_owner_counts={},
        ),
        turn_execution=AgentTurnExecutionState(running_turns={}),
        _active_turn_registry=None,
        finalize_conversation_turn=AsyncMock(),
        _protocol1_control_coordinator=control_coord,
        protocol1=AgentProtocol1Collaborators(
            custody_coordinator=None,
            work_bridge=None,
        ),
        logger=logging.getLogger("test.a1_4.agent"),
        worker_pool_state=AgentWorkerPoolState(),
    )

    async def _on_late_terminal(
        task: Any,
        header: Any,
        meta: Any,
        reason: str,
        terminal_state: Any,
        custody_token: int,
    ) -> None:
        if terminal_state == ProgressState.CANCELLED:
            from custom_agents.control_runtime import send_task_cancel_response
            from custom_agents.task_terminalization_runtime import (
                mark_requester_notified_best_effort,
            )

            await send_task_cancel_response(
                agent, task, header, meta, reason, custody_token=custody_token
            )
            control_coord.record_task_stopped(task.task_id, response_sent=True)
            await mark_requester_notified_best_effort(
                agent,
                agent.task_manager,
                task.task_id,
                finish_archive=True,
                clear_awaiting_custody=True,
            )

    async def _on_confirmed(tid: str) -> None:
        from custom_agents.task_terminalization_runtime import (
            finish_terminal_task_after_custody_confirmed,
        )

        await finish_terminal_task_after_custody_confirmed(agent, tid)

    async def _record_handback(tid: str, r_target: str, r_id: str, token: int = 0) -> None:
        sent_handbacks.append({"task_id": tid, "reply_target": r_target, "reply_id": r_id, "token": token})

    custody_coord = Protocol1CustodyCoordinator(
        agent_id="worker_stop_1",
        task_manager=tm,
        on_timeout_handback=_record_handback,
        on_compensating_handback=_record_handback,
        on_confirmed=_on_confirmed,
        on_late_terminal_custody_confirmed=_on_late_terminal,
        is_task_stopped=control_coord.is_task_stopped,
        task_lock_registry=shared_locks,
        clock=lambda: NOW,
        logger=logging.getLogger("test.a1_4.custody"),
    )
    agent.protocol1.custody_coordinator = custody_coord
    return {
        "settings": settings,
        "tm": tm,
        "agent": agent,
        "control_coord": control_coord,
        "custody_coord": custody_coord,
        "sent_results": sent_results,
        "sent_handbacks": sent_handbacks,
    }


@pytest.mark.asyncio
async def test_a1_4_stop_before_custody_confirmed_sends_cancelled_result_once_and_suppresses_duplicates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A1.4 / C05: When task.stop arrives before custody.confirmed, late custody.confirmed sends
    a cancelled task.result carrying the confirmed custody_token (never task.handback(not_started)),
    and duplicate stop / redelivered confirm send no second result."""

    from custom_agents.control_runtime import register_protocol1_stop_executor_hook

    register_protocol1_stop_executor_hook()
    h = _build_worker_stop_harness(tmp_path, "a1_4_inproc.db", monkeypatch=monkeypatch)
    tm: TaskManager = h["tm"]
    task_id = "task_stop_before_confirm_1"
    assert tm.add_task(
        Task(
            task_id=task_id,
            parent_task_id="root_1",
            task_type=MessageMetaType.REQUEST,
            problem_statement="Do work",
        ),
        MessageHeader(from_agent_id="lead_1", response_routing_key="lead_1"),
        MessageMeta(is_response_requested=True),
        owner_person_id="usr_alice",
        protocol1_custody=True,
        awaiting_custody=True,
        protocol1_root_task_id="root_1",
    )
    await h["custody_coord"].register_awaiting_task(
        task_id, reply_target="agent", reply_id="lead_1", fresh_admission=True
    )

    # 1. task.stop arrives before custody.confirmed (remote worker has no local custody row yet).
    stop_verified = _make_stop_verified(task_id, stop_id="stop_1", reason="User cancelled")
    stop_outcome = await h["control_coord"].handle_task_stop(
        decode_task_stop(stop_verified),
        stop_verified,
        agent=h["agent"],
        team_custody_repo=None,
        team_id=TEAM_ID,
    )
    assert stop_outcome == "stopped_unconfirmed"
    assert h["sent_results"] == []
    assert h["sent_handbacks"] == []

    # 2. custody.confirmed arrives -> must send cancelled task.result with custody_token=1, NOT handback!
    conf_verified = _make_confirmed_verified(task_id, custody_token=1, sequence=1)
    await h["custody_coord"].handle_custody_confirmed(
        decode_custody_confirmed(conf_verified, connection_class="connected"),
        conf_verified,
        host_connection_class="connected",
    )
    assert h["sent_handbacks"] == []
    assert len(h["sent_results"]) == 1
    assert h["sent_results"][0]["custody_token"] == 1
    assert h["sent_results"][0]["task"].task_state[-1][0] == ProgressState.CANCELLED
    assert tm.get_task_info(task_id) is None

    # 3. Redelivered custody.confirmed and duplicate task.stop must NOT send a second cancelled result!
    conf_dup = _make_confirmed_verified(task_id, custody_token=1, sequence=2)
    await h["custody_coord"].handle_custody_confirmed(
        decode_custody_confirmed(conf_dup, connection_class="connected"),
        conf_dup,
        host_connection_class="connected",
    )
    stop_dup = _make_stop_verified(task_id, stop_id="stop_2", reason="User cancelled")
    dup_outcome = await h["control_coord"].handle_task_stop(
        decode_task_stop(stop_dup),
        stop_dup,
        agent=h["agent"],
        team_custody_repo=None,
        team_id=TEAM_ID,
    )
    assert dup_outcome == "already_stopped"
    assert len(h["sent_results"]) == 1
    assert h["sent_handbacks"] == []
    await h["custody_coord"].close()


@pytest.mark.asyncio
async def test_a1_4_stop_before_confirm_survives_restart_with_live_terminalization_and_in_process_forced_archive(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C05/C17: Case 1 verifies a true process restart while the persisted TaskTerminalizationRecord
    (CANCELLED, requester_notified=False) is still live. Case 2 verifies the in-process (non-restart)
    post-forced-archive recovery path via AwaitingCustodyArchiveMeta."""

    from custom_agents.control_runtime import register_protocol1_stop_executor_hook

    register_protocol1_stop_executor_hook()

    # Case 1: Restart while TaskTerminalizationRecord(CANCELLED, requester_notified=False) is still live.
    h1 = _build_worker_stop_harness(tmp_path, "a1_4_restart_live.db", monkeypatch=monkeypatch)
    task_id = "task_restart_live_cancel"
    assert h1["tm"].add_task(
        Task(
            task_id=task_id,
            parent_task_id="root_live",
            task_type=MessageMetaType.REQUEST,
            problem_statement="Work interrupted before confirm",
        ),
        MessageHeader(from_agent_id="lead_1", response_routing_key="lead_1"),
        MessageMeta(is_response_requested=True),
        owner_person_id="usr_alice",
        protocol1_custody=True,
        awaiting_custody=True,
        protocol1_root_task_id="root_live",
    )
    stop_v = _make_stop_verified(task_id, stop_id="stop_live_1", reason="Stop before restart")
    assert (
        await h1["control_coord"].handle_task_stop(
            decode_task_stop(stop_v),
            stop_v,
            agent=h1["agent"],
            team_custody_repo=None,
            team_id=TEAM_ID,
        )
        == "stopped_unconfirmed"
    )
    # Task remains live with awaiting_custody=True and persisted CANCELLED terminalization record.
    live_before = h1["tm"].get_task_info(task_id)
    assert live_before is not None and live_before.state == ProgressState.CANCELLED
    assert live_before.awaiting_custody is True
    rec_before = h1["tm"].execution_state.terminalization_records.get(task_id)
    assert rec_before is not None and rec_before.requester_notified is False
    await h1["custody_coord"].close()

    # Simulate worker restart on the same SQLite DB (empty in-memory coordinators).
    h2 = _build_worker_stop_harness(tmp_path, "a1_4_restart_live.db", monkeypatch=monkeypatch)
    assert h2["tm"].runtime_snapshot_coordinator.restore_runtime_state() is not None
    restored_info = h2["tm"].get_task_info(task_id)
    assert restored_info is not None and restored_info.state == ProgressState.CANCELLED
    assert restored_info.awaiting_custody is True

    conf_v = _make_confirmed_verified(task_id, custody_token=3, sequence=1, root_task_id="root_live")
    assert (
        await h2["custody_coord"].handle_custody_confirmed(
            decode_custody_confirmed(conf_v, connection_class="connected"),
            conf_v,
            host_connection_class="connected",
        )
        == "confirmed"
    )
    assert h2["sent_handbacks"] == []
    assert len(h2["sent_results"]) == 1
    assert h2["sent_results"][0]["custody_token"] == 3
    assert h2["sent_results"][0]["task"].task_state[-1][0] == ProgressState.CANCELLED
    assert h2["tm"].get_task_info(task_id) is None

    # Redelivered confirm after reply was sent must NOT emit a second cancelled result.
    conf_v2 = _make_confirmed_verified(task_id, custody_token=3, sequence=2, root_task_id="root_live")
    await h2["custody_coord"].handle_custody_confirmed(
        decode_custody_confirmed(conf_v2, connection_class="connected"),
        conf_v2,
        host_connection_class="connected",
    )
    assert len(h2["sent_results"]) == 1
    await h2["custody_coord"].close()

    # Case 2: Forced awaiting-custody archive recorded TimedOutAwaitingCustodyArchive(CANCELLED).
    h3 = _build_worker_stop_harness(tmp_path, "a1_4_forced_arch.db", monkeypatch=monkeypatch)
    task_arch_id = "task_forced_archive_cancel"
    from custom_agents.task_manager_terminalization import AwaitingCustodyArchiveMeta

    archived_entry = AwaitingCustodyArchiveMeta(
        task_id=task_arch_id,
        task=Task(task_id=task_arch_id, parent_task_id="root_fa", task_type=MessageMetaType.REQUEST),
        header=MessageHeader(from_agent_id="lead_1", response_routing_key="lead_1"),
        meta=MessageMeta(is_response_requested=True),
        reason="Forced archive after stop",
        terminal_state=ProgressState.CANCELLED,
        sequence=0,
        custody_token=0,
    )
    from collections import OrderedDict

    h3["tm"]._timed_out_awaiting_custody_archives = OrderedDict([(task_arch_id, archived_entry)])
    conf_fa = _make_confirmed_verified(task_arch_id, custody_token=4, sequence=1)
    await h3["custody_coord"].handle_custody_confirmed(
        decode_custody_confirmed(conf_fa, connection_class="connected"),
        conf_fa,
        host_connection_class="connected",
    )
    assert h3["sent_handbacks"] == []
    assert len(h3["sent_results"]) == 1
    assert h3["sent_results"][0]["custody_token"] == 4
    assert h3["sent_results"][0]["task"].task_state[-1][0] == ProgressState.CANCELLED
    await h3["custody_coord"].close()


@pytest.mark.asyncio
async def test_a1_4_compensating_send_clears_unconfirmed_stop_reply_so_late_confirm_sends_nothing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C05: When handle_task_stop already answered via send_compensating_cancelled_result,
    clear_unconfirmed_stop_reply + requester_notified ensure late custody.confirmed sends no duplicate."""

    from custom_agents.control_runtime import register_protocol1_stop_executor_hook

    register_protocol1_stop_executor_hook()
    h = _build_worker_stop_harness(tmp_path, "a1_4_comp.db", monkeypatch=monkeypatch)
    custody_repo = TeamCustodyRepository(h["settings"])
    task_id = "task_comp_stop_1"
    custody_repo.record_task_request_copy(
        NewTaskCustodyRequest(
            team_id=TEAM_ID,
            task_id=task_id,
            root_task_id="root_comp_1",
            parent_task_id="root_comp_1",
            request_id="req_comp_1",
            task_number=1,
            origin="delegation",
            requester_id="lead_1",
            requester_target="agent",
            target_kind="agent",
            target_id="worker_stop_1",
            dispatch_message_id=str(uuid4()),
            authority_token=None,
            person_ref=None,
            schedule_id=None,
            objective_id=None,
            copy_expires_at=NOW + timedelta(hours=1),
            now=NOW,
            sender_session_role="lead",
        )
    )
    custody_repo.process_claim(
        team_id=TEAM_ID,
        task_id=task_id,
        claimant_agent_id="worker_stop_1",
        claimant_runtime_id="worker-host-1",
        claimant_agent_type="Researcher",
        claimant_roles=frozenset({"worker_host"}),
        claimant_agent_types=frozenset({"Researcher"}),
        claimant_session_role="worker",
        custody_window={"hold_seconds": 60, "renew_every_seconds": 20},
        claimant_session_id="sess_w1",
        now=NOW,
    )
    comp_sent: list[dict[str, Any]] = []

    async def _send_delegated(**kw: Any) -> Any:
        comp_sent.append(kw)
        return SimpleNamespace(published=True)

    h["agent"].protocol1.work_bridge = SimpleNamespace(send_delegated_task_result=_send_delegated)
    assert h["tm"].add_task(
        Task(
            task_id=task_id,
            parent_task_id="root_comp_1",
            task_type=MessageMetaType.REQUEST,
            problem_statement="Already claimed in repo",
        ),
        MessageHeader(from_agent_id="lead_1", response_routing_key="lead_1"),
        MessageMeta(is_response_requested=True),
        owner_person_id="usr_alice",
        protocol1_custody=True,
        awaiting_custody=True,
        protocol1_root_task_id="root_comp_1",
    )
    stop_v = _make_stop_verified(task_id, stop_id="stop_comp_1", reason="Cancel claimed task")
    assert (
        await h["control_coord"].handle_task_stop(
            decode_task_stop(stop_v),
            stop_v,
            agent=h["agent"],
            team_custody_repo=custody_repo,
            team_id=TEAM_ID,
        )
        == "stopped_unconfirmed"
    )
    assert len(comp_sent) == 1
    assert h["tm"].get_task_info(task_id) is None

    # Late custody.confirmed arrives after compensating send -> must send ZERO extra result and ZERO handback!
    conf_v = _make_confirmed_verified(task_id, custody_token=1, sequence=1)
    await h["custody_coord"].handle_custody_confirmed(
        decode_custody_confirmed(conf_v, connection_class="connected"),
        conf_v,
        host_connection_class="connected",
    )
    assert len(comp_sent) == 1
    assert h["sent_results"] == []
    assert h["sent_handbacks"] == []
    await h["custody_coord"].close()


@pytest.mark.asyncio
async def test_live_host_notify_connection_rotated_bounds_inflight_request_wait() -> None:
    """C27: Verify all three post-rotation request paths on LiveHost:
    (1) opt-in request with no reply after rotation fails fast after grace;
    (2) opt-in request whose reply arrives inside the grace window succeeds;
    (3) non-opt-in request is NOT cut short by notify_connection_rotated()."""

    from custom_transport.protocol1.live import LiveHost, ServiceUnavailable

    audience = {"installation": INSTALL_ID, "team": TEAM_ID, "target": "team_services", "id": TEAM_ID}
    verified_sentinel = SimpleNamespace(raw={"body": {"outcome": "ok"}})

    def _make_live(gate: asyncio.Event, *, reply_bytes: bytes = b"{}") -> LiveHost:
        class _ControlledNc:
            def new_inbox(self) -> str:
                return "_INBOX.host-1.abc"

            async def request(
                self, subject: str, data: bytes, *, timeout: float, headers: dict[str, str]
            ) -> Any:
                await gate.wait()
                return SimpleNamespace(data=reply_bytes, subject="_INBOX.host-1.reply", headers={})

        live = LiveHost(
            nc=_ControlledNc(),
            identity=SimpleNamespace(runtime="host-1"),  # type: ignore[arg-type]
            trust=SimpleNamespace(),  # type: ignore[arg-type]
        )
        live.sign = lambda *a, **kw: {"subject": "ua.v1.t.svc.team"}  # type: ignore[method-assign]
        live.encode = lambda frame: (b"{}", {})
        live.reply_receiver = lambda _req: SimpleNamespace()  # type: ignore[method-assign]
        live.verify = AsyncMock(return_value=verified_sentinel)  # type: ignore[method-assign]
        live.replay = SimpleNamespace(lookup=lambda *_a, **_kw: None, admit=lambda *_a, **_kw: None)  # type: ignore[assignment]
        return live

    # 1. Opt-in request whose reply was lost across rotation raises ServiceUnavailable after grace.
    gate1 = asyncio.Event()
    live1 = _make_live(gate1)
    req1 = asyncio.create_task(
        live1.request(
            "sessions.open",
            {"request_id": "open-1"},
            audience,
            team=TEAM_ID,
            post_rotation_grace_seconds=0.05,
        )
    )
    await asyncio.sleep(0.02)
    live1.notify_connection_rotated()
    with pytest.raises(ServiceUnavailable):
        await asyncio.wait_for(req1, timeout=2.0)

    # 2. Opt-in request whose reply arrives INSIDE the post-rotation grace window returns normally.
    gate2 = asyncio.Event()
    live2 = _make_live(gate2)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("custom_transport.protocol1.live.Frame.model_validate", lambda f: f)
        mp.setattr("custom_transport.protocol1.live.raise_if_refused", lambda *_a, **_kw: None)
        mp.setattr("custom_transport.protocol1.live.answer_headers", lambda _m: {})
        req2 = asyncio.create_task(
            live2.request(
                "sessions.open",
                {"request_id": "open-2"},
                audience,
                team=TEAM_ID,
                post_rotation_grace_seconds=0.5,
            )
        )
        await asyncio.sleep(0.02)
        live2.notify_connection_rotated()
        await asyncio.sleep(0.03)
        gate2.set()
        res2 = await asyncio.wait_for(req2, timeout=2.0)
        assert res2 is verified_sentinel

    # 3. Request WITHOUT post_rotation_grace_seconds keeps its normal wait after notify_connection_rotated().
    gate3 = asyncio.Event()
    live3 = _make_live(gate3)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("custom_transport.protocol1.live.Frame.model_validate", lambda f: f)
        mp.setattr("custom_transport.protocol1.live.raise_if_refused", lambda *_a, **_kw: None)
        mp.setattr("custom_transport.protocol1.live.answer_headers", lambda _m: {})
        req3 = asyncio.create_task(
            live3.request(
                "sessions.open",
                {"request_id": "open-3"},
                audience,
                team=TEAM_ID,
                post_rotation_grace_seconds=None,
            )
        )
        await asyncio.sleep(0.02)
        live3.notify_connection_rotated()
        await asyncio.sleep(0.12)
        assert not req3.done(), "Non-opt-in request must not be cut short by credential rotation"
        gate3.set()
        res3 = await asyncio.wait_for(req3, timeout=2.0)
        assert res3 is verified_sentinel


@pytest.mark.integration
@pytest.mark.live
@pytest.mark.nats
@pytest.mark.asyncio
async def test_live_a1_1_colocated_worker_on_lead_host_refused_while_lead_accepted(
    tmp_path: Path,
) -> None:
    """Live operator-mode NATS A1.1: a worker colocated on lead_host (session role='worker')
    publishing a sideways task.request is refused by real team_services with
    delivery.refused(reason='edge_not_allowed') and creates no custody record, while the lead
    session on the same lead_host (session role='lead') is accepted."""

    import json
    from contextlib import AsyncExitStack

    from custom_agents.agent_host import (
        LEAD_HOST_RUNTIME,
        AgentProcessHost,
        definition_sha256,
        lead_host_profile,
    )
    from custom_messages.wire.kinds import DEFAULT_PARTITION_COUNT
    from custom_messages.wire.queues import agent_consumers
    from custom_transport.protocol1.contract_files import (
        transport as contract_transport,
    )
    from custom_transport.protocol1.host_runtime import (
        TEAM_SERVICES_RUNTIME,
        MessageHost,
    )
    from custom_transport.protocol1.live import utc_now
    from id_generation import new_id
    from protocol1_durable.durable_outbox import (
        Protocol1DurableOutbox,
        jetstream_for_host,
    )
    from storage.protocol1_durable_repository import Protocol1DurableOutboxRepository
    from storage.protocol1_replay_ledger import Protocol1ReplayLedger
    from team_services.process import serve_team
    from team_services.profile import team_services_profile
    from team_services.stream_withdrawal import StreamWithdrawalService
    from team_services.team_view import TeamViewTaskWriter
    from team_services.work_inbox import TeamWorkInbox
    from tests.operator_nats_support import operator_nats_installation
    from tests.test_live_team_services import until_team_services_serve
    from ua_kernel.instance_layout import InstanceLayout

    team_id = new_id("team_a11")[:20]
    layout = InstanceLayout.at(tmp_path / "instance")
    lead_profile = lead_host_profile(team_id, ("TeamArchitect", "Researcher"), 4)
    definition = definition_sha256("ab" * 32)
    loop = asyncio.get_running_loop()

    async def _until(cond: Any, timeout: float = 20.0) -> None:
        deadline = loop.time() + timeout
        while not cond():
            if loop.time() > deadline:
                raise AssertionError("Timed out waiting for live A1.1 condition")
            await asyncio.sleep(0.05)

    async with operator_nats_installation(
        tmp_path / "op_nats",
        layout,
        team_id,
        (team_services_profile(team_id), lead_profile),
    ) as cluster, AsyncExitStack() as stack:
        ts_storage = _sqlite_settings(tmp_path, "live_a11_ts.db")
        ts_outbox_repo = Protocol1DurableOutboxRepository(ts_storage)
        ts_replay = Protocol1ReplayLedger(ts_storage, receiver_scope=f"team~{team_id}")
        custody_repo = TeamCustodyRepository(ts_storage)
        ts_adapter = cluster.build_adapter(TEAM_SERVICES_RUNTIME, jetstream=True)
        stack.push_async_callback(ts_adapter.close)
        ts_host = MessageHost(layout, team_services_profile(team_id), None, adapter=ts_adapter)
        ts_logger = logging.getLogger("test.live_a11.ts")
        ts_outbox = Protocol1DurableOutbox(
            ts_outbox_repo,
            lambda: None if ts_host.live is None else jetstream_for_host(ts_host.live),
            owner_scope=f"team_services:{team_id}",
            identity_provider=lambda: ts_host.live.identity,  # type: ignore[union-attr]
            clock=utc_now,
            logger=ts_logger,
        )
        team_view = TeamViewTaskWriter(
            team_id=team_id,
            records_fn=lambda: ts_host.records,
            repository=custody_repo,
            clock=utc_now,
            logger=ts_logger,
        )
        stream_withdrawal = StreamWithdrawalService(
            team_id=team_id,
            nc_fn=lambda: None if ts_host.live is None else ts_host.live.nc,
            logger=ts_logger,
        )
        custody_svc = TeamCustodyService(
            team_id=team_id,
            repository=custody_repo,
            team_view=team_view,
            outbox_fn=lambda: ts_outbox,
            installation_fn=lambda: ts_host.live.identity.installation if ts_host.live is not None else None,
            stream_withdrawal=stream_withdrawal,
            clock=utc_now,
            logger=ts_logger,
        )
        work_inbox = TeamWorkInbox(
            team_id=team_id,
            live_fn=lambda: ts_host.live,
            conversations=None,  # type: ignore[arg-type]
            outbox_repository=ts_outbox_repo,
            replay_ledger=ts_replay,
            custody=custody_svc,
            outbox=ts_outbox,
            refresh_trust_fn=ts_host.refresh_trust,
            owner_scope=f"team_services:{team_id}",
            clock=utc_now,
            logger=ts_logger,
        )
        stop = asyncio.Event()
        serving = asyncio.create_task(
            serve_team(
                ts_host,
                team_id,
                stop,
                families=(work_inbox.family(),),
                credential_lifetime_seconds=cluster.credential_lifetime_seconds,
            )
        )

        async def _stop_ts() -> None:
            stop.set()
            try:
                await asyncio.wait_for(serving, timeout=10.0)
            except BaseException:
                serving.cancel()
                await asyncio.gather(serving, return_exceptions=True)

        stack.push_async_callback(_stop_ts)
        await until_team_services_serve(ts_host, serving)

        lead_adapter = cluster.build_adapter(LEAD_HOST_RUNTIME, jetstream=True)
        stack.push_async_callback(lead_adapter.close)
        lead_host = AgentProcessHost(layout, lead_profile, team_id)
        stack.push_async_callback(lead_host.stop)
        lead_host.ensure_started(None, adapter=lead_adapter)
        await lead_host.wait_for_usable_partition(timeout=20)

        lead_id = lead_host.draw_agent_id(prefix="lead")
        worker_id = lead_host.draw_agent_id(prefix="worker")
        lead_host.attach(
            SimpleNamespace(id=lead_id, named_agent_type="TeamArchitect", turn_execution=AgentTurnExecutionState(runtime_loop=loop), protocol1=AgentProtocol1Collaborators(), worker_pool_state=AgentWorkerPoolState(), runtime_housekeeping=AgentRuntimeHousekeepingState()),
            agent_type="TeamArchitect",
            definition=definition,
            nc=None,
        )
        lead_host.attach(
            SimpleNamespace(id=worker_id, named_agent_type="Researcher", turn_execution=AgentTurnExecutionState(runtime_loop=loop), protocol1=AgentProtocol1Collaborators(), worker_pool_state=AgentWorkerPoolState(), runtime_housekeeping=AgentRuntimeHousekeepingState()),
            agent_type="Researcher",
            definition=definition,
            nc=None,
        )
        await _until(
            lambda: (
                lead_id in lead_host.agents
                and lead_host.agents[lead_id].session is not None
                and worker_id in lead_host.agents
                and lead_host.agents[worker_id].session is not None
            )
        )
        assert lead_host.host is not None and lead_host.host.live is not None
        assert lead_host.host.identity.session_records[lead_id].agent_role == "lead"
        assert lead_host.host.identity.session_records[worker_id].agent_role == "worker"

        # Wait until InstallationAuthority.follow_placements creates control~<worker_id> (C26: fail if absent).
        tr = contract_transport()
        worker_ctrl = next(
            c
            for c in agent_consumers(tr, team_id, worker_id, DEFAULT_PARTITION_COUNT)
            if c.config["durable_name"].startswith("control~")
        )
        lead_js = jetstream_for_host(lead_host.host.live)
        assert cluster.auth_adapter.nats_connection is not None
        auth_js = cluster.auth_adapter.nats_connection.jetstream()
        for _ in range(200):
            try:
                await auth_js.consumer_info(worker_ctrl.stream, worker_ctrl.config["durable_name"])
                break
            except Exception:
                await asyncio.sleep(0.05)
        else:
            pytest.fail(
                "InstallationAuthority.follow_placements did not create consumer "
                f"{worker_ctrl.config['durable_name']!r} on stream {worker_ctrl.stream!r}"
            )

        sender_outbox = Protocol1DurableOutbox(
            Protocol1DurableOutboxRepository(_sqlite_settings(tmp_path, "live_a11_sender.db")),
            lambda: lead_js,
            owner_scope=f"test_sender:{team_id}",
            identity_provider=lambda: lead_host.host.identity,  # type: ignore[union-attr]
            clock=utc_now,
            logger=logging.getLogger("test.live_a11.sender"),
        )
        pool_audience = {
            "installation": cluster.installation,
            "team": team_id,
            "target": "pool",
            "id": "Researcher",
        }

        # 1. Colocated worker on lead_host sends sideways task.request -> refused with edge_not_allowed!
        sideways_task_id = f"task_sideways_{uuid4().hex[:8]}"
        sideways_body = build_delegated_task_request_body(
            task_id=sideways_task_id,
            parent_task_id=f"root_{sideways_task_id}",
            root_task_id=f"root_{sideways_task_id}",
            reply_target="agent",
            reply_id=worker_id,
            target_kind="pool",
            target_id="Researcher",
            instructions="Unauthorized sideways delegation from colocated worker on lead_host.",
            topology="hub_and_spoke",
        )
        sideways_pub = await sender_outbox.enqueue_and_publish(
            kind="task.request",
            team=team_id,
            body=sideways_body,
            audience=pool_audience,
            agent=worker_id,
        )
        assert sideways_pub.published is True

        # Wait for delivery.refused on worker's real control~ consumer!
        ctrl_sub = await lead_js.pull_subscribe_bind(
            worker_ctrl.config["durable_name"],
            stream=worker_ctrl.stream,
        )
        refused_frame: Optional[dict[str, Any]] = None
        deadline = loop.time() + 15.0
        while loop.time() < deadline and refused_frame is None:
            try:
                msgs = await ctrl_sub.fetch(1, timeout=0.5)
            except Exception:
                continue
            for msg in msgs:
                await msg.ack()
                payload = json.loads(msg.data.decode("utf-8"))
                if (
                    payload.get("kind") == "delivery.refused"
                    and (payload.get("body") or {}).get("task_id") == sideways_task_id
                ):
                    refused_frame = payload
                    break
        assert refused_frame is not None, "Expected delivery.refused for colocated worker sideways task.request"
        assert refused_frame["body"]["reason"] == "edge_not_allowed"
        assert custody_repo.get(team_id, sideways_task_id) is None

        # 2. Lead session on the SAME lead_host sends task.request -> accepted and recorded in custody!
        lead_task_id = f"task_lead_{uuid4().hex[:8]}"
        lead_body = build_delegated_task_request_body(
            task_id=lead_task_id,
            parent_task_id=f"root_{lead_task_id}",
            root_task_id=f"root_{lead_task_id}",
            reply_target="agent",
            reply_id=lead_id,
            target_kind="pool",
            target_id="Researcher",
            instructions="Authorized delegation from actual lead session on lead_host.",
            topology="hub_and_spoke",
        )
        lead_pub = await sender_outbox.enqueue_and_publish(
            kind="task.request",
            team=team_id,
            body=lead_body,
            audience=pool_audience,
            agent=lead_id,
        )
        assert lead_pub.published is True

        await _until(lambda: custody_repo.get(team_id, lead_task_id) is not None, timeout=15.0)
        accepted = custody_repo.get(team_id, lead_task_id)
        assert accepted is not None
        assert accepted.requester_id == lead_id
        assert accepted.target_id == "Researcher"


@pytest.mark.integration
@pytest.mark.live
@pytest.mark.nats
@pytest.mark.asyncio
async def test_live_a1_4_task_stop_before_custody_confirmed_publishes_cancelled_result_over_nats(
    tmp_path: Path,
) -> None:
    """Live operator-mode NATS A1.4: delivering task.stop to a worker holding an awaiting_custody
    task before custody.confirmed arrives publishes a real signed cancelled task.result (with the
    confirmed custody_token) to the requester's JetStream consumer and zero task.handback frames."""

    import json
    from contextlib import AsyncExitStack

    from custom_agents.agent_host import (
        LEAD_HOST_RUNTIME,
        AgentProcessHost,
        definition_sha256,
        lead_host_profile,
        startup_agent_host_profile,
    )
    from custom_agents.control_runtime import register_protocol1_stop_executor_hook
    from custom_agents.worker_handback_runtime import (
        register_confirmation_timeout_handback_hook,
    )
    from custom_messages.wire.kinds import DEFAULT_PARTITION_COUNT
    from custom_messages.wire.queues import agent_consumers, team_consumers
    from custom_transport.protocol1.contract_files import (
        transport as contract_transport,
    )
    from custom_transport.protocol1.live import utc_now
    from id_generation import new_id
    from protocol1_durable.durable_outbox import (
        Protocol1DurableOutbox,
        jetstream_for_host,
    )
    from runtime_settings.agents import ScheduleWorkersConfig
    from storage.protocol1_durable_repository import Protocol1DurableOutboxRepository
    from team_services.profile import team_services_profile
    from tests.operator_nats_support import operator_nats_installation
    from ua_kernel.instance_layout import InstanceLayout

    register_protocol1_stop_executor_hook()
    register_confirmation_timeout_handback_hook()
    team_id = new_id("team_a14")[:20]
    layout = InstanceLayout.at(tmp_path / "instance")
    lead_profile = lead_host_profile(team_id, ("TeamArchitect",), 2)
    worker_runtime = "agent-Researcher"
    worker_profile = startup_agent_host_profile(team_id, worker_runtime, "Researcher")
    definition = definition_sha256("cd" * 32)
    loop = asyncio.get_running_loop()

    async def _until(cond: Any, timeout: float = 20.0) -> None:
        deadline = loop.time() + timeout
        while not cond():
            if loop.time() > deadline:
                raise AssertionError("Timed out waiting for live A1.4 condition")
            await asyncio.sleep(0.05)

    async with operator_nats_installation(
        tmp_path / "op_nats",
        layout,
        team_id,
        (team_services_profile(team_id), lead_profile, worker_profile),
    ) as cluster, AsyncExitStack() as stack:
        ts_host, _ts_adapter, _serving, _stop_ev = await cluster.start_team_services(stack)

        lead_adapter = cluster.build_adapter(LEAD_HOST_RUNTIME, jetstream=True)
        stack.push_async_callback(lead_adapter.close)
        lead_host = AgentProcessHost(layout, lead_profile, team_id)
        stack.push_async_callback(lead_host.stop)
        lead_host.ensure_started(None, adapter=lead_adapter)

        worker_adapter = cluster.build_adapter(worker_runtime, jetstream=True)
        stack.push_async_callback(worker_adapter.close)
        worker_host = AgentProcessHost(layout, worker_profile, team_id)
        stack.push_async_callback(worker_host.stop)
        worker_host.ensure_started(None, adapter=worker_adapter)

        await lead_host.wait_for_usable_partition(timeout=20)
        await worker_host.wait_for_usable_partition(timeout=20)

        lead_id = lead_host.draw_agent_id(prefix="lead")
        worker_id = worker_host.draw_agent_id(prefix="worker")
        lead_host.attach(
            SimpleNamespace(id=lead_id, named_agent_type="TeamArchitect", turn_execution=AgentTurnExecutionState(runtime_loop=loop), protocol1=AgentProtocol1Collaborators(), worker_pool_state=AgentWorkerPoolState(), runtime_housekeeping=AgentRuntimeHousekeepingState()),
            agent_type="TeamArchitect",
            definition=definition,
            nc=None,
        )
        worker_host.attach(
            SimpleNamespace(id=worker_id, named_agent_type="Researcher", turn_execution=AgentTurnExecutionState(runtime_loop=loop), protocol1=AgentProtocol1Collaborators(), worker_pool_state=AgentWorkerPoolState(), runtime_housekeeping=AgentRuntimeHousekeepingState()),
            agent_type="Researcher",
            definition=definition,
            nc=None,
        )
        await _until(
            lambda: (
                lead_id in lead_host.agents
                and lead_host.agents[lead_id].session is not None
                and worker_id in worker_host.agents
                and worker_host.agents[worker_id].session is not None
            )
        )
        assert lead_host.host is not None and lead_host.host.live is not None
        assert worker_host.host is not None and worker_host.host.live is not None
        assert ts_host.live is not None

        # Wait for InstallationAuthority.follow_placements to create every agent consumer (C26: fail if absent).
        tr = contract_transport()
        assert cluster.auth_adapter.nats_connection is not None
        auth_js = cluster.auth_adapter.nats_connection.jetstream()
        for aid in (lead_id, worker_id):
            for c in agent_consumers(tr, team_id, aid, DEFAULT_PARTITION_COUNT):
                for _ in range(200):
                    try:
                        await auth_js.consumer_info(c.stream, c.config["durable_name"])
                        break
                    except Exception:
                        await asyncio.sleep(0.05)
                else:
                    pytest.fail(
                        "InstallationAuthority.follow_placements did not create consumer "
                        f"{c.config['durable_name']!r} on stream {c.stream!r}"
                    )

        # Build worker TaskManager + production build_agent_protocol1_work_bridge (C25) so the real
        # production coordinator, stop/confirm handlers, and _on_late_terminal_custody_confirmed run!
        worker_storage = _sqlite_settings(tmp_path, "live_a14_worker.db")
        worker_tm = TaskManager(
            db_path=str(tmp_path / "live_a14_worker.db"),
            storage_settings=worker_storage,
        )
        worker_tm.set_owner_identity(worker_id, "Researcher", team_id, "Researcher")
        task_id = f"task_live_a14_{uuid4().hex[:8]}"
        root_id = f"root_{task_id}"
        assert worker_tm.add_task(
            Task(
                task_id=task_id,
                parent_task_id=root_id,
                task_type=MessageMetaType.REQUEST,
                problem_statement="Work stopped before custody confirmation on live NATS.",
            ),
            MessageHeader(from_agent_id=lead_id, response_routing_key=lead_id),
            MessageMeta(is_response_requested=True),
            owner_person_id="usr_alice",
            protocol1_custody=True,
            awaiting_custody=True,
            protocol1_root_task_id=root_id,
        )

        # Verified team view naming lead_id as role='lead' and worker_id as role='worker'.
        lead_entry = SimpleNamespace(
            agent=lead_id, agent_id=lead_id, agent_type="TeamArchitect", role="lead", availability="accepting"
        )
        worker_entry = SimpleNamespace(
            agent=worker_id, agent_id=worker_id, agent_type="Researcher", role="worker", availability="accepting"
        )
        snap = SimpleNamespace(
            topologies=("hub_and_spoke",),
            agents={lead_id: lead_entry, worker_id: worker_entry},
            roster={lead_id: lead_entry, worker_id: worker_entry},
        )

        class _StaticTeamView:
            def snapshot(self) -> Any:
                return snap

            def roster_agent(self, aid: str) -> Any:
                return snap.roster.get(aid)

            async def lookup_roster_agent(self, aid: str, *, refresh: bool = False) -> Any:
                return snap.roster.get(aid)

        worker_host.team_view_reader = _StaticTeamView()
        worker_agent_stub = SimpleNamespace(
            id=worker_id,
            name="Researcher",
            team_id=team_id,
            named_agent_type="Researcher",
            is_team_lead=False,
            task_manager=worker_tm,
            deferred_inbox=SimpleNamespace(__len__=lambda _self: 0, capacity=16),
            _protocol1_host=worker_host,
            team_comms=SimpleNamespace(nats_ack_wait_seconds=15.0),
            schedule_workers=ScheduleWorkersConfig(),
            turn_execution=AgentTurnExecutionState(
                runtime_loop=loop,
                pending_proactive_task_steering={},
                running_turns={},
            ),
            _team_custody_repository=None,
            _active_turn_registry=None,
            refresh_self_agent_state=AsyncMock(),
            notify_context_after_turn=AsyncMock(),
            finalize_conversation_turn=AsyncMock(),
            named_agent_type_queue_map={f"{team_id}_user": f"{team_id}_user_queue"},
            runtime_housekeeping=AgentRuntimeHousekeepingState(
                agent_id_by_name={},
                stop_reasons_by_task_id={},
                stop_reply_owner_counts={},
            ),
            _active_tasks=set(),
            pending_work=AgentPendingWorkState(owned_tasks=set()),
            logger=logging.getLogger("test.live_a14.worker"),
            stores=AgentStoreRegistry(
                conversation_store=None,
                conversation_compactor=None,
                conversation_summary_generator=None,
                conversation_artifact_offloader=None,
            ),
            protocol1=AgentProtocol1Collaborators(),
            worker_pool_state=AgentWorkerPoolState(),
        )
        worker_bridge = build_agent_protocol1_work_bridge(
            worker_agent_stub,
            worker_host,
            inbox_ready=lambda: True,
            on_admitted=lambda: None,
        )
        worker_agent_stub.protocol1.work_bridge = worker_bridge
        worker_coord = worker_agent_stub.protocol1.custody_coordinator
        worker_control = worker_agent_stub._protocol1_control_coordinator
        assert worker_coord is not None and worker_control is not None

        bridge_stop = asyncio.Event()
        bridge_task = asyncio.create_task(worker_bridge.run(worker_host.host, bridge_stop))

        async def _stop_bridge() -> None:
            bridge_stop.set()
            try:
                await asyncio.wait_for(bridge_task, timeout=10.0)
            except BaseException:
                bridge_task.cancel()
                await asyncio.gather(bridge_task, return_exceptions=True)
            await worker_coord.close()

        stack.push_async_callback(_stop_bridge)

        # 1. Lead publishes real signed task.stop over operator-mode JetStream BEFORE custody.confirmed!
        lead_outbox = Protocol1DurableOutbox(
            Protocol1DurableOutboxRepository(_sqlite_settings(tmp_path, "live_a14_lead.db")),
            lambda: jetstream_for_host(lead_host.host.live),
            owner_scope=f"lead_sender:{team_id}",
            identity_provider=lambda: lead_host.host.identity,  # type: ignore[union-attr]
            clock=utc_now,
            logger=logging.getLogger("test.live_a14.lead"),
        )
        stop_pub = await lead_outbox.enqueue_and_publish(
            kind="task.stop",
            team=team_id,
            body={
                "task_id": task_id,
                "stop_id": f"stop_{uuid4().hex[:8]}",
                "reason": "Cancelled before custody confirmation",
                "cascade_to_subtasks": False,
            },
            audience={
                "installation": cluster.installation,
                "team": team_id,
                "target": "agent",
                "id": worker_id,
            },
            agent=lead_id,
        )
        assert stop_pub.published is True
        await _until(lambda: worker_control.is_task_stopped(task_id), timeout=15.0)

        # 2. team_services publishes real signed custody.confirmed over operator-mode JetStream!
        ts_outbox = Protocol1DurableOutbox(
            Protocol1DurableOutboxRepository(_sqlite_settings(tmp_path, "live_a14_ts.db")),
            lambda: jetstream_for_host(ts_host.live),
            owner_scope=f"ts_sender:{team_id}",
            identity_provider=lambda: ts_host.live.identity,  # type: ignore[union-attr]
            clock=utc_now,
            logger=logging.getLogger("test.live_a14.ts"),
        )
        confirm_pub = await ts_outbox.enqueue_and_publish(
            kind="custody.confirmed",
            team=team_id,
            body={
                "task_id": task_id,
                "custody_token": 1,
                "sequence": 1,
                "reason": "claimed",
                "custody_window": {"renewed_by": "host_record", "seconds": 120},
            },
            audience={
                "installation": cluster.installation,
                "team": team_id,
                "target": "agent",
                "id": worker_id,
            },
        )
        assert confirm_pub.published is True

        # 3. Verify lead's real JetStream consumer agent~<lead_id> receives a signed cancelled task.result
        #    with custody_token=1, and UA1_TEAM_WORK_<team> received ZERO task.handback frames!
        lead_inbox = next(
            c
            for c in agent_consumers(tr, team_id, lead_id, DEFAULT_PARTITION_COUNT)
            if c.config["durable_name"].startswith("agent~")
        )
        lead_js = jetstream_for_host(lead_host.host.live)
        lead_sub = await lead_js.pull_subscribe_bind(
            lead_inbox.config["durable_name"],
            stream=lead_inbox.stream,
        )
        result_frame: Optional[dict[str, Any]] = None
        deadline = loop.time() + 15.0
        while loop.time() < deadline and result_frame is None:
            try:
                msgs = await lead_sub.fetch(1, timeout=0.5)
            except Exception:
                continue
            for msg in msgs:
                await msg.ack()
                payload = json.loads(msg.data.decode("utf-8"))
                if payload.get("kind") == "task.result" and (payload.get("body") or {}).get("task_id") == task_id:
                    result_frame = payload
                    break
        assert result_frame is not None, "Expected signed cancelled task.result on lead's agent~ consumer"
        assert result_frame["body"]["outcome"]["state"] == "cancelled"
        assert result_frame["body"]["outcome"]["custody_token"] == 1
        await _until(lambda: worker_tm.get_task_info(task_id) is None, timeout=5.0)

        # Verify ZERO task.handback frames were published to team_services stream.
        ts_cons = next(
            c for c in team_consumers(tr, team_id) if c.config["durable_name"].startswith("team~")
        )
        ts_js = jetstream_for_host(ts_host.live)
        ts_sub = await ts_js.pull_subscribe_bind(
            ts_cons.config["durable_name"],
            stream=ts_cons.stream,
        )
        handbacks: list[dict[str, Any]] = []
        try:
            ts_msgs = await ts_sub.fetch(20, timeout=0.5)
        except Exception:
            ts_msgs = []
        for msg in ts_msgs:
            await msg.ack()
            payload = json.loads(msg.data.decode("utf-8"))
            if payload.get("kind") == "task.handback" and (payload.get("body") or {}).get("task_id") == task_id:
                handbacks.append(payload)
        assert handbacks == []


@pytest.mark.asyncio
async def test_f1_confirmed_cancelled_transient_send_failure_and_crash_retry_via_sweep(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """F1: When a restarted Protocol 1 worker holds a confirmed CANCELLED task whose cancel reply
    fails transiently (or crashes between custody confirmation and send), finish_unarchived_terminal_tasks
    keeps the task unarchived until send_task_cancel_response succeeds and then archives it."""

    from custom_agents import task_terminalization_runtime
    from custom_agents.control_runtime import register_protocol1_stop_executor_hook
    from custom_agents.runtime_recovery import register_protocol1_recovery_hooks
    from custom_agents.worker_handback_runtime import (
        register_confirmation_timeout_handback_hook,
    )
    from custom_messages.wire.authority_bindings import (
        AuthorityTokenAudienceRecord,
        AuthorityTokenBoundToRootTaskRecord,
        AuthorityTokenIssuerRecord,
        AuthorityTokenRecord,
    )
    from runtime_settings.agents import ScheduleWorkersConfig

    register_protocol1_stop_executor_hook()
    register_protocol1_recovery_hooks()
    register_confirmation_timeout_handback_hook()
    db_path = tmp_path / "f1_cancel_retry.db"
    settings = _sqlite_settings(tmp_path, "f1_cancel_retry.db")

    # 1. Worker admits awaiting_custody=True task and receives task.stop before custody.confirmed.
    tm1 = TaskManager(db_path=str(db_path), storage_settings=settings)
    tm1.set_owner_identity("worker_f1", "WorkerF1", TEAM_ID, "Researcher")
    task_id = "task_f1_cancel_retry"
    task_context = AuthorityTokenRecord(
        token_id="0194f0a0-0000-7000-8000-0000000000f1",
        issuer=AuthorityTokenIssuerRecord(
            installation="inst-1",
            runtime="gateway-1",
            membership_epoch=1,
            key_id="key-1",
        ),
        audience=AuthorityTokenAudienceRecord(installation="inst-1", team=TEAM_ID),
        person="pref-alice",
        bound_to=AuthorityTokenBoundToRootTaskRecord(
            type="root_task", id="root_f1", request_id="root_f1"
        ),
        issued_at=NOW.strftime("%Y-%m-%dT%H:%M:%S.000Z"),
        expires_at=(NOW + timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%S.000Z"),
        algorithm="ed25519",
        signature="A" * 86,
    )
    assert tm1.add_task(
        Task(
            task_id=task_id,
            parent_task_id="root_f1",
            task_type=MessageMetaType.REQUEST,
            problem_statement="Stopped before confirm, transient send error after confirm",
        ),
        MessageHeader(from_agent_id="lead_1", response_routing_key="lead_1"),
        MessageMeta(
            is_response_requested=True,
            gateway_context=GatewayContext(task_context=task_context),
        ),
        owner_person_id="usr_alice",
        protocol1_custody=True,
        awaiting_custody=True,
        protocol1_root_task_id="root_f1",
    )

    def _make_stub_with_bridge(tm: TaskManager) -> tuple[Any, Any, Any]:
        host_stub = SimpleNamespace(
            team=TEAM_ID,
            profile=SimpleNamespace(runtime="worker-host-f1"),
            host=SimpleNamespace(nc=None, identity=None, live=None),
            loop=None,
            team_view_reader=None,
        )
        agent_stub = SimpleNamespace(
            id="worker_f1",
            name="WorkerF1",
            team_id=TEAM_ID,
            named_agent_type="Researcher",
            is_team_lead=False,
            task_manager=tm,
            deferred_inbox=SimpleNamespace(__len__=lambda _self: 0, capacity=16),
            _protocol1_host=host_stub,
            team_comms=SimpleNamespace(nats_ack_wait_seconds=15.0),
            schedule_workers=ScheduleWorkersConfig(),
            turn_execution=AgentTurnExecutionState(
                runtime_loop=None,
                pending_proactive_task_steering={},
                running_turns={},
            ),
            _team_custody_repository=None,
            _active_turn_registry=None,
            refresh_self_agent_state=AsyncMock(),
            notify_context_after_turn=AsyncMock(),
            finalize_conversation_turn=AsyncMock(),
            named_agent_type_queue_map={f"{TEAM_ID}_user": f"{TEAM_ID}_user_queue"},
            runtime_housekeeping=AgentRuntimeHousekeepingState(
                agent_id_by_name={},
                stop_reasons_by_task_id={},
                stop_reply_owner_counts={},
            ),
            _active_tasks=set(),
            pending_work=AgentPendingWorkState(owned_tasks=set()),
            should_exit=asyncio.Event(),
            logger=logging.getLogger("test.f1.worker"),
            stores=AgentStoreRegistry(
                conversation_store=None,
                conversation_compactor=None,
                conversation_summary_generator=None,
                conversation_artifact_offloader=None,
            ),
            protocol1=AgentProtocol1Collaborators(),
            worker_pool_state=AgentWorkerPoolState(),
        )
        bridge = build_agent_protocol1_work_bridge(
            agent_stub,
            host_stub,
            inbox_ready=lambda: True,
            on_admitted=lambda: None,
        )
        agent_stub.protocol1.work_bridge = bridge
        return agent_stub, agent_stub._protocol1_control_coordinator, agent_stub.protocol1.custody_coordinator

    agent1, ctrl1, coord1 = _make_stub_with_bridge(tm1)
    stop_v = _make_stop_verified(task_id, stop_id="stop_f1_1", reason="Cancelled pre-confirm")
    assert (
        await ctrl1.handle_task_stop(
            decode_task_stop(stop_v),
            stop_v,
            agent=agent1,
            team_custody_repo=None,
            team_id=TEAM_ID,
        )
        == "stopped_unconfirmed"
    )
    await coord1.close()

    # 2. Restart worker, restore_runtime_state(), and inject a transient send error on first attempt.
    tm2 = TaskManager(db_path=str(db_path), storage_settings=settings)
    tm2.set_owner_identity("worker_f1", "WorkerF1", TEAM_ID, "Researcher")
    assert tm2.runtime_snapshot_coordinator.restore_runtime_state() is not None
    agent2, ctrl2, coord2 = _make_stub_with_bridge(tm2)

    attempts = {"count": 0}
    sent_results: list[dict[str, Any]] = []

    async def _flaky_send_outbound(
        _agent: Any,
        *,
        message: Any,
        routing_key: Optional[str],
        custody_token: Optional[int] = None,
    ) -> None:
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise RuntimeError("transient NATS disconnect during cancel send")
        sent_results.append(
            {
                "task": message.msg_content,
                "routing_key": routing_key,
                "custody_token": custody_token,
            }
        )

    monkeypatch.setattr("custom_agents.protocol1_work.send_agent_outbound", _flaky_send_outbound)

    # 3. custody.confirmed arrives -> confirms token=7, first send raises transiently -> MUST stay unarchived!
    conf_v = _make_confirmed_verified(task_id, custody_token=7, sequence=1)
    outcome = await coord2.handle_custody_confirmed(
        decode_custody_confirmed(conf_v, connection_class="connected"),
        conf_v,
        host_connection_class="connected",
    )
    assert outcome == "confirmed"
    assert attempts["count"] == 1
    assert sent_results == []
    info_after_confirm = tm2.get_task_info(task_id)
    assert info_after_confirm is not None
    assert info_after_confirm.awaiting_custody is False
    assert info_after_confirm.custody_token == 7
    rec_after_confirm = tm2.execution_state.terminalization_records.get(task_id)
    assert rec_after_confirm is not None and rec_after_confirm.requester_notified is False

    # 4. A sweep with notify_failed_requesters=False must NOT silently archive the unnotified task!
    await task_terminalization_runtime.finish_unarchived_terminal_tasks(
        agent2,
        (NOW + timedelta(seconds=10)).isoformat(),
        spaced_pass=False,
        notify_failed_requesters=False,
    )
    assert attempts["count"] == 1
    assert tm2.get_task_info(task_id) is not None
    await coord2.close()

    # 5. Simulate a crash/restart between confirmation and reply delivery.
    tm3 = TaskManager(db_path=str(db_path), storage_settings=settings)
    tm3.set_owner_identity("worker_f1", "WorkerF1", TEAM_ID, "Researcher")
    assert tm3.runtime_snapshot_coordinator.restore_runtime_state() is not None
    agent3, ctrl3, coord3 = _make_stub_with_bridge(tm3)

    # 5a. C28: While team_services_task_custody lookup fails, sweep must defer sending and keep unarchived.
    from custom_agents.protocol1_control_work import get_team_custody_repository

    custody_repo3 = get_team_custody_repository(agent3)
    assert custody_repo3 is not None
    with monkeypatch.context() as custody_err_mp:
        custody_err_mp.setattr(
            custody_repo3,
            "get",
            lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("custody store unreachable")),
        )
        await task_terminalization_runtime.finish_unarchived_terminal_tasks(
            agent3,
            (NOW + timedelta(seconds=12)).isoformat(),
            spaced_pass=False,
            notify_failed_requesters=True,
        )
    assert attempts["count"] == 1
    assert sent_results == []
    assert tm3.get_task_info(task_id) is not None

    # 5b. Once custody lookup recovers, startup/periodic sweep retries send and archives cleanly.
    await task_terminalization_runtime.finish_unarchived_terminal_tasks(
        agent3,
        (NOW + timedelta(seconds=15)).isoformat(),
        spaced_pass=False,
        notify_failed_requesters=True,
    )
    assert attempts["count"] == 2
    assert len(sent_results) == 1
    assert sent_results[0]["custody_token"] == 7
    assert sent_results[0]["task"].task_state[-1][0] == ProgressState.CANCELLED
    assert tm3.get_task_info(task_id) is None
    assert task_id not in tm3.execution_state.terminalization_records
    archived = tm3.get_task_from_db(task_id)
    assert archived is not None and archived["status"] == ProgressState.CANCELLED.value
    assert ctrl3.is_task_stopped(task_id)
    await coord3.close()


@pytest.mark.asyncio
async def test_c30_awaiting_custody_cancel_with_send_response_marks_notified_so_late_confirm_does_not_double_reply(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C30: When an awaiting_custody=True task is cancelled via cancel_task_tree_locally(send_response=True),
    requester_notified is marked True so a later custody.confirmed archives without sending a second reply."""

    from custom_agents.control_runtime import (
        cancel_task_tree_locally,
        register_protocol1_stop_executor_hook,
    )
    from custom_agents.runtime_recovery import register_protocol1_recovery_hooks
    from custom_agents.worker_handback_runtime import (
        register_confirmation_timeout_handback_hook,
    )
    from custom_messages.wire.authority_bindings import (
        AuthorityTokenAudienceRecord,
        AuthorityTokenBoundToRootTaskRecord,
        AuthorityTokenIssuerRecord,
        AuthorityTokenRecord,
    )
    from runtime_settings.agents import ScheduleWorkersConfig

    register_protocol1_stop_executor_hook()
    register_protocol1_recovery_hooks()
    register_confirmation_timeout_handback_hook()
    db_path = tmp_path / "c30_cancel_once.db"
    settings = _sqlite_settings(tmp_path, "c30_cancel_once.db")

    tm = TaskManager(db_path=str(db_path), storage_settings=settings)
    tm.set_owner_identity("worker_c30", "WorkerC30", TEAM_ID, "Researcher")
    task_id = "task_c30_cancel_once"
    task_context = AuthorityTokenRecord(
        token_id="0194f0a0-0000-7000-8000-0000000000c3",
        issuer=AuthorityTokenIssuerRecord(
            installation="inst-1",
            runtime="gateway-1",
            membership_epoch=1,
            key_id="key-1",
        ),
        audience=AuthorityTokenAudienceRecord(installation="inst-1", team=TEAM_ID),
        person="pref-alice",
        bound_to=AuthorityTokenBoundToRootTaskRecord(
            type="root_task", id="root_c30", request_id="root_c30"
        ),
        issued_at=NOW.strftime("%Y-%m-%dT%H:%M:%S.000Z"),
        expires_at=(NOW + timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%S.000Z"),
        algorithm="ed25519",
        signature="A" * 86,
    )
    assert tm.add_task(
        Task(
            task_id=task_id,
            parent_task_id="root_c30",
            task_type=MessageMetaType.REQUEST,
            problem_statement="Cancelled with send_response=True while awaiting custody",
        ),
        MessageHeader(from_agent_id="lead_1", response_routing_key="lead_1"),
        MessageMeta(
            is_response_requested=True,
            gateway_context=GatewayContext(task_context=task_context),
        ),
        owner_person_id="usr_alice",
        protocol1_custody=True,
        awaiting_custody=True,
        protocol1_root_task_id="root_c30",
    )

    host_stub = SimpleNamespace(
        team=TEAM_ID,
        profile=SimpleNamespace(runtime="worker-host-c30"),
        host=SimpleNamespace(nc=None, identity=None, live=None),
        loop=None,
        team_view_reader=None,
    )
    agent = SimpleNamespace(
        id="worker_c30",
        name="WorkerC30",
        team_id=TEAM_ID,
        named_agent_type="Researcher",
        is_team_lead=False,
        task_manager=tm,
        deferred_inbox=SimpleNamespace(__len__=lambda _self: 0, capacity=16),
        _protocol1_host=host_stub,
        team_comms=SimpleNamespace(nats_ack_wait_seconds=15.0),
        schedule_workers=ScheduleWorkersConfig(),
        turn_execution=AgentTurnExecutionState(
            runtime_loop=None,
            pending_proactive_task_steering={},
            running_turns={},
        ),
        _team_custody_repository=None,
        _active_turn_registry=None,
        refresh_self_agent_state=AsyncMock(),
        notify_context_after_turn=AsyncMock(),
        finalize_conversation_turn=AsyncMock(),
        named_agent_type_queue_map={f"{TEAM_ID}_user": f"{TEAM_ID}_user_queue"},
        runtime_housekeeping=AgentRuntimeHousekeepingState(
            agent_id_by_name={},
            stop_reasons_by_task_id={},
            stop_reply_owner_counts={},
        ),
        _active_tasks=set(),
        pending_work=AgentPendingWorkState(owned_tasks=set()),
        should_exit=asyncio.Event(),
        logger=logging.getLogger("test.c30.worker"),
        stores=AgentStoreRegistry(
            conversation_store=None,
            conversation_compactor=None,
            conversation_summary_generator=None,
            conversation_artifact_offloader=None,
        ),
        protocol1=AgentProtocol1Collaborators(),
        worker_pool_state=AgentWorkerPoolState(),
    )
    bridge = build_agent_protocol1_work_bridge(
        agent,
        host_stub,
        inbox_ready=lambda: True,
        on_admitted=lambda: None,
    )
    agent.protocol1.work_bridge = bridge
    coord = agent.protocol1.custody_coordinator

    sent_results: list[dict[str, Any]] = []

    async def _capture_outbound(
        _agent: Any,
        *,
        message: Any,
        routing_key: Optional[str],
        custody_token: Optional[int] = None,
    ) -> None:
        sent_results.append(
            {
                "task": message.msg_content,
                "routing_key": routing_key,
                "custody_token": custody_token,
            }
        )

    monkeypatch.setattr("custom_agents.protocol1_work.send_agent_outbound", _capture_outbound)

    task_info = tm.get_task_info(task_id)
    assert task_info is not None
    await cancel_task_tree_locally(
        agent,
        task_info=task_info,
        reason="Cancelled via control path while awaiting custody",
        signal_pending_subtasks=False,
        send_response=True,
    )
    assert len(sent_results) == 1
    assert sent_results[0]["task"].task_state[-1][0] == ProgressState.CANCELLED
    rec = tm.execution_state.terminalization_records.get(task_id)
    assert rec is not None and rec.requester_notified is True

    conf_v = _make_confirmed_verified(task_id, custody_token=9, sequence=1)
    outcome = await coord.handle_custody_confirmed(
        decode_custody_confirmed(conf_v, connection_class="connected"),
        conf_v,
        host_connection_class="connected",
    )
    assert outcome == "confirmed"
    assert len(sent_results) == 1
    assert tm.get_task_info(task_id) is None
    archived = tm.get_task_from_db(task_id)
    assert archived is not None and archived["status"] == ProgressState.CANCELLED.value
    await coord.close()


def test_f2_postgres_claim_request_terminal_result_acquires_advisory_xact_lock() -> None:
    """F2: On PostgreSQL, claim_request_terminal_result acquires a per-task pg_advisory_xact_lock
    so multi-row concurrent claims sharing active_task_id cannot race or deadlock."""

    from contextlib import contextmanager

    from storage.gateway_state_repository import (
        POSTGRES,
        _RelationalGatewayStateRepository,
    )

    executed: list[tuple[str, Any]] = []

    class _FakeCursor:
        def __init__(self, *, row: Any = None, rowcount: int = 0) -> None:
            self._row = row
            self.rowcount = rowcount

        def fetchone(self) -> Any:
            return self._row

    class _FakeConn:
        def begin_write(self) -> None:
            executed.append(("BEGIN_WRITE", None))

        def execute(self, sql: str, params: Any = None) -> _FakeCursor:
            executed.append((sql.strip(), params))
            if sql.strip().startswith("UPDATE gateway_requests"):
                return _FakeCursor(rowcount=1)
            return _FakeCursor(row=None)

        def commit(self) -> None:
            executed.append(("COMMIT", None))

    class _FakePostgresRepo(_RelationalGatewayStateRepository):
        _dialect = POSTGRES

        def __init__(self) -> None:
            pass

        @contextmanager
        def _connect(self) -> Any:
            yield _FakeConn()

    repo = _FakePostgresRepo()
    claimed, winner = repo.claim_request_terminal_result(
        active_task_id="root_pg_1",
        message_id="msg_pg_1",
        answered_at=NOW.isoformat(),
    )
    assert (claimed, winner) == (True, "msg_pg_1")
    lock_calls = [
        (sql, params)
        for sql, params in executed
        if "pg_advisory_xact_lock(hashtextextended(%s, 0))" in sql
    ]
    assert lock_calls == [
        (
            "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))",
            ("gateway_request_terminal_result:root_pg_1",),
        )
    ]
    lock_idx = next(
        idx for idx, (sql, _) in enumerate(executed) if "pg_advisory_xact_lock" in sql
    )
    select_idx = next(
        idx for idx, (sql, _) in enumerate(executed) if "FROM gateway_requests" in sql
    )
    assert lock_idx < select_idx


@pytest.mark.asyncio
async def test_f7_agent_process_host_cleanup_wake_runs_immediately_after_session_open(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """F7: When _open_session succeeds while _cleanup_needed is True, _hold_session sets
    _cleanup_wake so _session_cleanup re-runs immediately instead of sleeping SESSION_CLEANUP_SECONDS."""

    from custom_agents import agent_host as agent_host_mod
    from custom_agents.agent_host import AgentProcessHost, lead_host_profile
    from ua_kernel.instance_layout import InstanceLayout

    monkeypatch.setattr(agent_host_mod, "SESSION_CLEANUP_SECONDS", 60.0)
    layout = InstanceLayout.at(tmp_path / "inst_f7")
    profile = lead_host_profile(TEAM_ID, ("TeamArchitect",), 2)
    host = AgentProcessHost(layout, profile, TEAM_ID)
    host.stop_event = asyncio.Event()
    host._cleanup_wake = asyncio.Event()
    host._cleanup_needed = True

    calls: list[float] = []
    first_pass_done = asyncio.Event()
    second_pass_done = asyncio.Event()

    async def _fake_close_earlier_sessions() -> None:
        calls.append(asyncio.get_running_loop().time())
        if len(calls) == 1:
            # First run sees opening session -> keeps _cleanup_needed = True so retry is needed.
            host._cleanup_needed = True
            first_pass_done.set()
        else:
            host._cleanup_needed = False
            second_pass_done.set()

    host._close_earlier_sessions = _fake_close_earlier_sessions  # type: ignore[method-assign]
    host.host = SimpleNamespace(
        identity=SimpleNamespace(installation=INSTALL_ID),
        live=SimpleNamespace(serve=AsyncMock(return_value=SimpleNamespace())),
    )  # type: ignore[assignment]
    hosted = SimpleNamespace(
        agent=SimpleNamespace(id="lead_f7"),
        agent_type="TeamArchitect",
        definition="0" * 64,
        opening=False,
        session=None,
        subscription=SimpleNamespace(),
        written=None,
        close_reason=None,
    )
    host.agents["lead_f7"] = hosted  # type: ignore[assignment]

    async def _fake_open_session(_hosted: Any) -> bool:
        _hosted.session = "sess_f7_1"
        return True

    host._open_session = _fake_open_session  # type: ignore[method-assign]
    host._write_record = AsyncMock()  # type: ignore[method-assign]
    host._start_work_bridge = lambda _h: None  # type: ignore[method-assign]

    cleanup_task = asyncio.create_task(host._session_cleanup())
    try:
        await asyncio.wait_for(first_pass_done.wait(), timeout=2.0)
        # _session_cleanup is now sleeping up to 60s on _first_of(_stop, _cleanup_wake).
        t0 = asyncio.get_running_loop().time()
        await host._hold_session(hosted)  # type: ignore[arg-type]
        await asyncio.wait_for(second_pass_done.wait(), timeout=1.0)
        elapsed = asyncio.get_running_loop().time() - t0
        assert len(calls) == 2
        assert elapsed < 1.0
    finally:
        host.stop_event.set()
        await asyncio.wait_for(cleanup_task, timeout=2.0)
