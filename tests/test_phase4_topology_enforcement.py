"""Phase 4 Step 2 tests: single registry-driven router and 3-layer hub_and_spoke topology enforcement (11A.2, A2)."""

from __future__ import annotations

import ast
import asyncio
from dataclasses import replace
from datetime import datetime, timedelta
import json
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest

from runtime_settings.instance_config import GatewayInstanceConfig
from custom_agents.live_controls import _may_probe_task
from custom_agents.protocol1_routing import (
    DEFAULT_THREAD_TOPOLOGY,
    KINDS,
    REQUESTER_KINDS,
    TOPOLOGIES,
    TopologyEdgeNotAllowedError,
    check_task_probe_topology,
    classify_outbound_publish,
    enforce_inbound_topology_on_agent,
    enforce_inbound_topology_on_gateway,
    load_topology_contact_texts,
    render_topology_contact_paragraph,
    resolve_rule_target,
)
from custom_agents.protocol1_work import AgentProtocol1WorkBridge
from custom_agents.runtime_state_store import RuntimeStateStore
from custom_agents.thread_records import (
    ResolvedTarget,
    TaskThreadDelegationRow,
    TaskThreadQuestionRow,
    TaskThreadRecordRow,
    ThreadRecordChanges,
    ThreadRecordStore,
)
from custom_messages.contracts.credentials_v1 import (
    SecureCredentialCollectionRequest,
    SecureCredentialFieldSpec,
    ToolSetupRequestV1,
)
from custom_messages.contracts.delivery_v1 import UserNotification
from custom_messages.contracts.routing_v1 import GatewayContext, MessageMeta
from custom_messages.contracts.runtime_snapshot_v3 import RuntimeSnapshotV3
from custom_messages.contracts.task_v1 import Task, TaskAnswer, TaskQuery
from custom_messages.enums import MessageMetaType, ProgressState
from custom_messages.wire.encoding import format_timestamp
from custom_messages.wire.frame import Receiver, VerifiedFrame, sign_frame, verify_frame
from custom_messages.wire.topology import DOWN, NOT_CHECKED, edge_allowed
from custom_messages.wire.trust import sign_state
from custom_tools.providers.communication import notify_user
from custom_tools.runtime_context import _agent_ctx, set_agent_ref, task_work
from custom_transport.protocol1.authority_tokens import root_task_token
from protocol1_durable.durable_outbox import Protocol1DurableOutbox, sign_durable_frame
from protocol1_durable.durable_receiver import (
    DeferDelivery,
    DeliveryRefused,
    DurableDelivery,
)
from custom_transport.protocol1.live import build_frame, request_subject
from ua_kernel.storage_backends import STORAGE_BACKEND_SQLITE
from storage.config import StorageSettings, resolve_storage_settings
from storage.protocol1_durable_repository import Protocol1DurableOutboxRepository
from storage.protocol1_replay_ledger import Protocol1ReplayLedger, ReplayAdmission, ReplayStatus
from tests import message_contract_support as fixtures
from tests.test_protocol1_durable_receiver import INSTALLATION, TEAM
from tests.test_protocol1_trust_kernel import example_identity
from custom_messages.wire.kinds import PROTOCOL

NOW = fixtures.NOW


class _Clock:
    def __init__(self, initial: datetime = NOW) -> None:
        self.now = initial

    def __call__(self) -> datetime:
        return self.now


class _CaptureJS:
    def __init__(self) -> None:
        self.published: list[tuple[str, bytes, dict[str, str]]] = []

    async def publish(
        self,
        subject: str,
        payload: bytes,
        *,
        headers: dict[str, str] | None = None,
        timeout: float | None = None,
    ) -> Any:
        _ = timeout
        self.published.append((subject, bytes(payload), dict(headers or {})))
        return SimpleNamespace(stream="UA1_TEST", seq=len(self.published))


def _sqlite_settings(tmp_path: Path, name: str = "topo.db") -> StorageSettings:
    return resolve_storage_settings(
        {"backend": STORAGE_BACKEND_SQLITE, STORAGE_BACKEND_SQLITE: {"path": str(tmp_path / name)}}
    )


def _build_trust_identities(clock: _Clock) -> dict[str, Any]:
    trust = fixtures.trust_store()
    trust.partition_count = 8
    gw_id = example_identity("gateway-1", "test-gateway-key-1", 1)
    sched_id = example_identity("scheduler-1", "test-scheduler-key-1", 1)
    ts_id = example_identity("team-services-1", "test-services-key-1", 2)
    lead_id = example_identity("lead-host-1", "test-lead-key-1", 3)
    w1_id = example_identity("worker-host-1", "test-worker-key-1", 3)
    w2_id = example_identity("worker-host-1", "test-worker-key-1", 3)

    def _open_session(host_id: Any, *, agent_id: str, role: str, agent_type: str, session_id: str) -> Any:
        rec = sign_state(
            {
                "record": "agent_session",
                "protocol": PROTOCOL,
                "key": f"session.{INSTALLATION}.{TEAM}.{session_id}",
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
                    "session": session_id,
                    "installation": INSTALLATION,
                    "team": TEAM,
                    "agent": agent_id,
                    "agent_type": agent_type,
                    "agent_role": role,
                    "runtime": host_id.certificate.runtime,
                    "placement_revision": 1,
                    "started_at": format_timestamp(clock.now),
                    "ends_at": format_timestamp(clock.now + timedelta(days=7)),
                },
            },
            ts_id.keys.application_key,
        )
        trust.add(json.dumps(rec, separators=(",", ":")).encode("utf-8"), now=clock.now)
        return host_id.with_session(agent_id, session_id)

    lead_type = next(iter(sorted(lead_id.certificate.agent_types)))
    lead_id = _open_session(lead_id, agent_id="lead_1", role="lead", agent_type=lead_type, session_id="s-lead-topo-1")
    w1_type = next(iter(sorted(w1_id.certificate.agent_types)))
    w2_type = next(iter(sorted(w2_id.certificate.agent_types)))
    w1_id = _open_session(w1_id, agent_id="worker_1", role="worker", agent_type=w1_type, session_id="s-w1")
    w2_id = _open_session(w2_id, agent_id="worker_2", role="worker", agent_type=w2_type, session_id="s-w2")
    return {
        "trust": trust,
        "gw": gw_id,
        "sched": sched_id,
        "ts": ts_id,
        "lead": lead_id,
        "w1": w1_id,
        "w2": w2_id,
        "w1_type": w1_type,
        "w2_type": w2_type,
    }


def _make_delivery(
    trust: Any,
    signed: Any,
    *,
    receiver: Receiver,
    receiver_scope: str,
    now: datetime,
) -> DurableDelivery:
    verified = verify_frame(
        signed.frame_bytes,
        arrived_on=signed.subject,
        receiver=receiver,
        trust=trust,
        now=now,
        replay=lambda _k: None,
    )
    admission = ReplayAdmission.from_verified(receiver_scope, verified, now=now)
    return DurableDelivery(
        verified=verified,
        admission=admission,
        message=None,
        stored_at=now,
        arrived_on=signed.subject,
    )


def _make_bridge(
    tmp_path: Path,
    *,
    name: str,
    agent_id: str,
    agent_role: str,
    identity: Any,
    clock: _Clock,
    js: _CaptureJS | None = None,
    runtime_state_store: RuntimeStateStore | None = None,
    team_view_reader: Any = None,
    task_info_lookup: Any = None,
) -> tuple[AgentProtocol1WorkBridge, _CaptureJS, Protocol1DurableOutboxRepository]:
    settings = _sqlite_settings(tmp_path, name)
    outbox_repo = Protocol1DurableOutboxRepository(settings)
    capture = js or _CaptureJS()
    outbox = Protocol1DurableOutbox(
        repository=outbox_repo,
        js=capture,
        identity_provider=lambda: identity,
        owner_scope=f"agent:{TEAM}:{agent_id}",
        clock=clock,
    )
    bridge = AgentProtocol1WorkBridge(
        team_id=TEAM,
        agent_id=agent_id,
        agent_role=agent_role,
        outbox=outbox,
        replay_ledger=Protocol1ReplayLedger(settings, receiver_scope=f"agent:{TEAM}:{agent_id}"),
        identity_provider=lambda: identity,
        on_task_request=AsyncMock(return_value=ReplayStatus.NEW),
        on_task_answer=AsyncMock(return_value=ReplayStatus.NEW),
        on_task_result=AsyncMock(return_value=ReplayStatus.NEW),
        on_task_question=AsyncMock(return_value=ReplayStatus.NEW),
        on_task_stop=AsyncMock(return_value=ReplayStatus.NEW),
        on_task_steer=AsyncMock(return_value=ReplayStatus.NEW),
        runtime_state_store=runtime_state_store,
        team_view_reader=team_view_reader,
        task_info_lookup=task_info_lookup,
        owns_outbox_drainer=False,
        clock=clock,
    )
    return bridge, capture, outbox_repo


def _seed_thread_record(
    store: RuntimeStateStore,
    *,
    owner_agent_id: str,
    task_id: str,
    root_task_id: str,
    origin: str,
    requester_target: str,
    requester_id: str,
    requester_role: str = "lead",
    parent_task_id: str | None = None,
    person_edge: str | None = "web",
    person_delivery_ref: str | None = "dr_alice_0123456789abcdef",
) -> None:
    now_iso = format_timestamp(NOW)
    row = TaskThreadRecordRow(
        team_id=TEAM,
        owner_agent_id=owner_agent_id,
        task_id=task_id,
        requester_target=requester_target,
        requester_id=requester_id,
        requester_role=requester_role,
        person_ref="p-alice11111111111111111",
        delivery_ref=person_delivery_ref,
        delivery_edge=person_edge,
        root_task_id=root_task_id,
        parent_task_id=parent_task_id,
        origin=origin,
        authority_token_id=None,
        authority_bound_type=None,
        authority_bound_id=None,
        authority_schedule_id="sched_daily_1" if origin == "schedule_run" else None,
        topology=DEFAULT_THREAD_TOPOLOGY,
        intent_version=1,
        conversation_id="conv_alice",
        status="open",
        created_at=now_iso,
        updated_at=now_iso,
    )
    snap_json = RuntimeSnapshotV3(schema_version=3).model_dump_json()
    store.save_task_runtime(
        owner_agent_id=owner_agent_id,
        owner_agent_name=owner_agent_id,
        team_id=TEAM,
        owner_named_agent_type="Researcher",
        runtime_state_json=snap_json,
        expect_existing=False,
        thread_changes=ThreadRecordChanges(upsert_records=(row,)),
    )


# ---------------------------------------------------------------------------
# 1. Registry parity, Layer 1 contact_text, and resolve_rule_target
# ---------------------------------------------------------------------------


def test_layer1_contact_text_and_registry_rule_resolution(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Layer 1 contact_text comes from team-topologies.yaml and resolve_rule_target follows KINDS[kind].routing."""

    texts = load_topology_contact_texts()
    for topo in TOPOLOGIES:
        assert topo in texts
        assert texts[topo].get("lead")
        assert texts[topo].get("worker")

    lead_para = render_topology_contact_paragraph("lead", topology="hub_and_spoke")
    worker_para = render_topology_contact_paragraph("worker", topology="hub_and_spoke")
    assert "hub_and_spoke" in lead_para
    assert texts["hub_and_spoke"]["lead"] in lead_para
    assert "hub_and_spoke" in worker_para
    assert texts["hub_and_spoke"]["worker"] in worker_para

    # Phase 7 topology names render their active contact text; only unknown names fall back safely.
    all_peers_para = render_topology_contact_paragraph("worker", topology="all_peers")
    assert "all_peers" in all_peers_para
    assert texts["all_peers"]["worker"] in all_peers_para

    caplog.set_level(logging.WARNING)
    fallback_para = render_topology_contact_paragraph("worker", topology="unknown_mesh")
    assert "hub_and_spoke" in fallback_para
    assert any("unknown_topology_fallback_to_hub_and_spoke" in rec.message for rec in caplog.records)

    # All 5 routing rules from KINDS resolve deterministically via ThreadRecordStore.
    store = RuntimeStateStore(storage_settings=_sqlite_settings(tmp_path, "rules.db"))
    _seed_thread_record(
        store,
        owner_agent_id="lead_1",
        task_id="root_1",
        root_task_id="root_1",
        origin="person_request",
        requester_target="edge",
        requester_id="web",
        requester_role="gateway",
        person_edge="web",
        person_delivery_ref="dr_alice_0123456789abcdef",
    )
    now_iso = format_timestamp(NOW)
    snap_json = RuntimeSnapshotV3(schema_version=3).model_dump_json()
    store.save_task_runtime(
        owner_agent_id="lead_1",
        owner_agent_name="lead_1",
        team_id=TEAM,
        owner_named_agent_type="TeamArchitect",
        runtime_state_json=snap_json,
        expect_existing=False,
        thread_changes=ThreadRecordChanges(
            upsert_delegations=(
                TaskThreadDelegationRow(
                    team_id=TEAM,
                    owner_agent_id="lead_1",
                    parent_task_id="root_1",
                    child_task_id="child_1",
                    target_kind="pool",
                    target_id="Researcher",
                    holder_agent_id="worker_1",
                    status="open",
                    opened_at=now_iso,
                    updated_at=now_iso,
                ),
            ),
            upsert_questions=(
                TaskThreadQuestionRow(
                    team_id=TEAM,
                    owner_agent_id="lead_1",
                    question_id="q_1",
                    task_id="root_1",
                    direction="inbound",
                    peer_target="agent",
                    peer_id="worker_1",
                    status="open",
                    opened_at=now_iso,
                    updated_at=now_iso,
                ),
            ),
        ),
    )
    ts = ThreadRecordStore(store, team_id=TEAM, owner_agent_id="lead_1")
    rec = ts.get("root_1")
    assert rec is not None

    assert resolve_rule_target("access.request") == ResolvedTarget(target="team_services", target_id="team_services")
    assert resolve_rule_target("person.notify", thread_record=rec) == ResolvedTarget(
        target="edge", target_id="web", delivery_ref="dr_alice_0123456789abcdef"
    )
    assert resolve_rule_target("task.result", thread_record=rec) == ResolvedTarget(
        target="edge", target_id="web", delivery_ref="dr_alice_0123456789abcdef"
    )
    assert resolve_rule_target("task.stop", thread_record=rec, child_task_id="child_1") == ResolvedTarget(
        target="agent", target_id="worker_1"
    )
    assert resolve_rule_target("task.answer", thread_record=rec, question_id="q_1") == ResolvedTarget(
        target="agent", target_id="worker_1"
    )

    # Verify every topology-checked kind in KINDS is recognized by classify_outbound_publish without error.
    for kind, spec in KINDS.items():
        if spec.topology_edges == (NOT_CHECKED,):
            dec = classify_outbound_publish(
                kind=kind,
                sender_role="worker",
                audience={"target": "team_services", "id": "team_services"},
                body={},
            )
            assert dec.edge == NOT_CHECKED


# ---------------------------------------------------------------------------
# 2. C03 AST Single-Gate Invariant
# ---------------------------------------------------------------------------


def test_c03_protocol1_work_has_zero_direct_outbox_publish_calls_outside_checked_gate() -> None:
    """AST proof that every bridge publish site goes through the single checked Layer 2 gate (C03)."""

    src_path = Path(__file__).resolve().parent.parent / "custom_agents" / "protocol1_work.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))

    allowed_methods = {
        "_enqueue_and_publish_checked",
        "_publish_or_enqueue_idempotent_checked",
    }
    direct_calls: list[tuple[str, int, str]] = []

    class _Visitor(ast.NodeVisitor):
        def __init__(self) -> None:
            self.fn_stack: list[str] = []

        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
            self.fn_stack.append(node.name)
            self.generic_visit(node)
            self.fn_stack.pop()

        def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
            self.fn_stack.append(node.name)
            self.generic_visit(node)
            self.fn_stack.pop()

        def visit_Call(self, node: ast.Call) -> None:
            if (
                isinstance(node.func, ast.Attribute)
                and node.func.attr in {"enqueue_and_publish", "publish_or_enqueue_idempotent"}
                and isinstance(node.func.value, ast.Attribute)
                and node.func.value.attr == "_outbox"
            ):
                enclosing = self.fn_stack[-1] if self.fn_stack else "<module>"
                if enclosing not in allowed_methods:
                    direct_calls.append((enclosing, node.lineno, node.func.attr))
            self.generic_visit(node)

    _Visitor().visit(tree)
    assert direct_calls == [], f"Found unchecked direct self._outbox publish calls: {direct_calls}"


# ---------------------------------------------------------------------------
# 3. Layer 2 Send-Side Enforcement on AgentProtocol1WorkBridge
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_layer2_blocks_disallowed_worker_edges_and_allows_valid_hub_and_spoke_edges(
    tmp_path: Path,
) -> None:
    """Layer 2 blocks worker->person, worker->worker, and worker->outside before writing to the outbox,
    while allowing lead->worker, lead->person, worker->lead, direct schedule_run/system_work output,
    and access.request to team_services."""

    clock = _Clock(NOW)
    ids = _build_trust_identities(clock)
    auth = root_task_token(
        ids["gw"],
        team=TEAM,
        person_ref="p-alice11111111111111111",
        root_task_id="root_1",
        request_id="req_1",
        issued=clock.now,
    )
    sched_auth = root_task_token(
        ids["sched"],
        team=TEAM,
        person_ref="p-alice11111111111111111",
        root_task_id="sched_task_1",
        request_id="req_sched_1",
        schedule_id="sched_daily_1",
        issued=clock.now,
    )

    worker_store = RuntimeStateStore(storage_settings=_sqlite_settings(tmp_path, "worker_state.db"))
    _seed_thread_record(
        worker_store,
        owner_agent_id="worker_1",
        task_id="sub_1",
        root_task_id="root_1",
        parent_task_id="root_1",
        origin="delegation",
        requester_target="agent",
        requester_id="lead_1",
    )
    _seed_thread_record(
        worker_store,
        owner_agent_id="worker_1",
        task_id="sched_task_1",
        root_task_id="sched_task_1",
        parent_task_id=None,
        origin="schedule_run",
        requester_target="edge",
        requester_id="web",
    )
    _seed_thread_record(
        worker_store,
        owner_agent_id="worker_1",
        task_id="sys_task_1",
        root_task_id="sys_task_1",
        parent_task_id=None,
        origin="system_work",
        requester_target="edge",
        requester_id="web",
    )

    roster_reader = SimpleNamespace(
        roster_agent=lambda aid: SimpleNamespace(
            agent_id=aid,
            role="lead" if aid == "lead_1" else "worker",
        )
        if aid in {"lead_1", "worker_1", "worker_2"}
        else None
    )

    worker_bridge, worker_js, worker_outbox_repo = _make_bridge(
        tmp_path,
        name="worker_bridge.db",
        agent_id="worker_1",
        agent_role="worker",
        identity=ids["w1"],
        clock=clock,
        runtime_state_store=worker_store,
        team_view_reader=roster_reader,
    )
    lead_bridge, lead_js, _ = _make_bridge(
        tmp_path,
        name="lead_bridge.db",
        agent_id="lead_1",
        agent_role="lead",
        identity=ids["lead"],
        clock=clock,
        team_view_reader=roster_reader,
    )

    delegated_task = Task(
        task_id="sub_1",
        parent_task_id="root_1",
        task_type=MessageMetaType.RESPONSE,
        problem_statement="Subtask",
        task_state=[(ProgressState.COMPLETED, format_timestamp(clock.now))],
        answer=TaskAnswer(answer="Done"),
    )

    # --- Disallowed worker -> person on delegated work (all 5 person kinds) ---
    with pytest.raises(TopologyEdgeNotAllowedError):
        await worker_bridge.send_task_result(
            task=delegated_task,
            reply_edge="web",
            delivery_ref="dr_alice_0123456789abcdef",
        )
    with pytest.raises(TopologyEdgeNotAllowedError):
        await worker_bridge.send_person_notify(
            notification=UserNotification(
                text="Direct ping from delegated worker",
                source_task_id="sub_1",
            ),
            reply_edge="web",
            delivery_ref="dr_alice_0123456789abcdef",
            authority=auth,
        )
    with pytest.raises(TopologyEdgeNotAllowedError):
        await worker_bridge.send_task_question(
            query=TaskQuery(
                task_query_id="q_person_1",
                parent_task_id="sub_1",
                query_type=MessageMetaType.REQUEST,
                message="Need person input",
            ),
            reply_edge="web",
            delivery_ref="dr_alice_0123456789abcdef",
            task_id="sub_1",
        )
    with pytest.raises(TopologyEdgeNotAllowedError):
        await worker_bridge.send_credential_form_request(
            request=SecureCredentialCollectionRequest(
                credential_request_id="form_1",
                parent_task_id="sub_1",
                service_name="Acme",
                credential_key="acme.key",
                purpose="API token",
                fields=[SecureCredentialFieldSpec(name="token", label="Token", kind="secret")],
            ),
            reply_edge="web",
            delivery_ref="dr_alice_0123456789abcdef",
            authority=auth,
            task_id="sub_1",
        )
    with pytest.raises(TopologyEdgeNotAllowedError):
        await worker_bridge.send_tool_setup_request(
            request=ToolSetupRequestV1(
                setup_request_id="setup_1",
                parent_task_id="sub_1",
                tool_id="github",
                kind="sign_in",
                owner="person",
                reason="Sign in to GitHub",
            ),
            reply_edge="web",
            delivery_ref="dr_alice_0123456789abcdef",
            authority=auth,
            task_id="sub_1",
        )

    # --- Disallowed worker -> worker (sideways) ---
    sideways_req = Task(
        task_id="sub_sideways",
        parent_task_id="sub_1",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Do this for me",
    )
    with pytest.raises(TopologyEdgeNotAllowedError):
        await worker_bridge.send_delegated_task_request(
            task=sideways_req,
            target_kind="agent",
            target_id="worker_2",
            root_task_id="root_1",
            origin="delegation",
            reply_target="agent",
            reply_id="worker_1",
            authority=auth,
        )
    with pytest.raises(TopologyEdgeNotAllowedError):
        await worker_bridge.send_task_answer(
            recipient_agent_id="worker_2",
            question_id="q_sideways",
            task_id="sub_1",
            text="Sideways answer",
            authority=auth,
        )
    with pytest.raises(TopologyEdgeNotAllowedError):
        await worker_bridge.send_agent_task_question(
            recipient_agent_id="worker_2",
            query=TaskQuery(
                task_query_id="q_sideways_2",
                parent_task_id="sub_1",
                query_type=MessageMetaType.REQUEST,
                message="Sideways question",
            ),
            task_id="sub_1",
        )
    with pytest.raises(TopologyEdgeNotAllowedError):
        await worker_bridge.send_task_steer(
            holder_agent_id="worker_2",
            task_id="sub_1",
            steer_id="st_sideways",
            action_type="hold",
        )
    with pytest.raises(TopologyEdgeNotAllowedError):
        await worker_bridge.send_task_stop(
            holder_agent_id="worker_2",
            task_id="sub_1",
            stop_id="stop_sideways",
        )

    # --- Disallowed worker -> outside (edge task.request / cross-team) ---
    with pytest.raises(TopologyEdgeNotAllowedError):
        worker_bridge._enforce_outbound_before_publish(
            kind="task.request",
            body={"task_id": "out_1"},
            audience={"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "web"},
            agent="worker_1",
        )
    with pytest.raises(TopologyEdgeNotAllowedError):
        worker_bridge._enforce_outbound_before_publish(
            kind="task.request",
            body={"task_id": "out_2"},
            audience={"installation": INSTALLATION, "team": "other-team", "target": "agent", "id": "lead_other"},
            agent="worker_1",
        )

    # Zero frames leaked to the outbox or NATS across all 12 refused calls!
    assert worker_js.published == []
    assert worker_outbox_repo.count_pending(owner_scope=f"agent:{TEAM}:worker_1") == 0

    # --- Allowed edges ---
    # 1. Worker -> lead (up): task.result and task.question
    await worker_bridge.send_delegated_task_result(
        task=delegated_task,
        requester_agent_id="lead_1",
        custody_version=1,
        authority=auth,
    )
    await worker_bridge.send_agent_task_question(
        recipient_agent_id="lead_1",
        query=TaskQuery(
            task_query_id="q_up_1",
            parent_task_id="sub_1",
            query_type=MessageMetaType.REQUEST,
            message="Need clarification from lead",
        ),
        task_id="sub_1",
    )
    # 2. Worker direct schedule_run and system_work output -> person (given_by_person=True, C04)
    sched_res = Task(
        task_id="sched_task_1",
        task_type=MessageMetaType.RESPONSE,
        problem_statement="Daily report",
        task_state=[(ProgressState.COMPLETED, format_timestamp(clock.now))],
        answer=TaskAnswer(answer="Scheduled summary"),
    )
    await worker_bridge.send_task_result(
        task=sched_res,
        reply_edge="web",
        delivery_ref="dr_alice_0123456789abcdef",
    )
    await worker_bridge.send_person_notify(
        notification=UserNotification(
            text="Direct schedule_run notification",
            source_task_id="sched_task_1",
        ),
        reply_edge="web",
        delivery_ref="dr_alice_0123456789abcdef",
        authority=sched_auth,
    )
    await worker_bridge.send_person_notify(
        notification=UserNotification(
            text="Direct system_work notification",
            source_task_id="sys_task_1",
        ),
        reply_edge="web",
        delivery_ref="dr_alice_0123456789abcdef",
    )
    # 3. Worker access.request -> team_services (topology_edges == ('none',))
    worker_bridge._enforce_outbound_before_publish(
        kind="access.request",
        body={"request_id": "ar_1", "task_id": "sub_1"},
        audience={"installation": INSTALLATION, "team": TEAM, "target": "team_services", "id": "team_services"},
        agent="worker_1",
    )
    worker_primary_kinds = [
        hdrs.get("UA-Kind") for subj, _raw, hdrs in worker_js.published if not subj.endswith(".work.team")
    ]
    assert worker_primary_kinds == [
        "task.result",
        "task.question",
        "task.result",
        "person.notify",
        "person.notify",
    ]

    # 4. Lead -> worker (down) and Lead -> person (person)
    await lead_bridge.send_delegated_task_request(
        task=Task(
            task_id="sub_2",
            parent_task_id="root_1",
            task_type=MessageMetaType.REQUEST,
            problem_statement="Research",
        ),
        target_kind="agent",
        target_id="worker_1",
        root_task_id="root_1",
        origin="delegation",
        reply_target="agent",
        reply_id="lead_1",
        authority=auth,
    )
    await lead_bridge.send_task_answer(
        recipient_agent_id="worker_1",
        question_id="q_up_1",
        task_id="sub_1",
        text="Here is the clarification",
        authority=auth,
    )
    await lead_bridge.send_person_notify(
        notification=UserNotification(
            text="Lead update to person",
            source_task_id="root_1",
        ),
        reply_edge="web",
        delivery_ref="dr_alice_0123456789abcdef",
        authority=auth,
    )
    lead_primary_kinds = [
        hdrs.get("UA-Kind") for subj, _raw, hdrs in lead_js.published if not subj.endswith(".work.team")
    ]
    assert lead_primary_kinds == ["task.request", "task.answer", "person.notify"]


# ---------------------------------------------------------------------------
# 4. C05 notify_user Graceful Refusal on Delegated Worker vs Allowed on Schedule Run
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_c05_notify_user_refuses_delegated_worker_plainly_and_allows_direct_schedule_run(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """C05: delegated worker notify_user returns a plain-language tool error without failing the task
    and logs agent_id/task_id; direct schedule_run worker succeeds."""

    clock = _Clock(NOW)
    ids = _build_trust_identities(clock)
    worker_store = RuntimeStateStore(storage_settings=_sqlite_settings(tmp_path, "c05_worker.db"))
    _seed_thread_record(
        worker_store,
        owner_agent_id="worker_1",
        task_id="sub_c05",
        root_task_id="root_c05",
        parent_task_id="root_c05",
        origin="delegation",
        requester_target="agent",
        requester_id="lead_1",
    )
    _seed_thread_record(
        worker_store,
        owner_agent_id="worker_1",
        task_id="sched_c05",
        root_task_id="sched_c05",
        parent_task_id=None,
        origin="schedule_run",
        requester_target="edge",
        requester_id="web",
    )
    worker_bridge, worker_js, _ = _make_bridge(
        tmp_path,
        name="c05_bridge.db",
        agent_id="worker_1",
        agent_role="worker",
        identity=ids["w1"],
        clock=clock,
        runtime_state_store=worker_store,
    )

    inst_root = tmp_path / "c05_instance"
    inst_root.mkdir(parents=True, exist_ok=True)
    cfg = GatewayInstanceConfig(instance_name="c05_test", instance_root=str(inst_root))
    cfg_path = inst_root / "instance_config.yaml"
    cfg.save(cfg_path)

    active_task_id = "sub_c05"
    meta = MessageMeta(
        conversation_id="conv_alice",
        gateway_context=GatewayContext(
            delivery_ref="dr_alice_0123456789abcdef",
            canonical_user_id="usr_alice",
            delivery_mode="interactive",
        ),
    )
    fake_tm = SimpleNamespace(
        get_task_info=lambda tid: SimpleNamespace(meta=meta, owner_person_id="usr_alice") if tid else None,
        append_history_entry=lambda *a, **kw: None,
    )
    worker_agent = SimpleNamespace(
        id="worker_1",
        name="Researcher-1",
        team_id=TEAM,
        named_agent_type="Researcher",
        is_team_lead=False,
        instance_config_path=str(cfg_path),
        workspace_dir=str(cfg.layout.workspaces_dir),
        task_manager=fake_tm,
        _protocol1_work_bridge=worker_bridge,
        _protocol1_default_edge="web",
        _runtime_loop=asyncio.get_running_loop(),
        _should_exit=asyncio.Event(),
        _owned_tasks=set(),
        _logger=logging.getLogger("test.c05.worker"),
        test_task_id=active_task_id,
    )

    def _run_notify(task_id: str, text: str) -> dict[str, Any]:
        set_agent_ref(worker_agent)  # type: ignore[arg-type]
        try:
            with task_work(task_id=task_id):
                return notify_user(text, urgency="normal", reason="status_update", target="current_thread")
        finally:
            _agent_ctx.set(None)

    caplog.set_level(logging.WARNING)
    delegated_res = await asyncio.to_thread(_run_notify, "sub_c05", "Direct worker update")
    assert delegated_res["status"] == "error"
    assert "cannot contact the person directly" in delegated_res["error"].lower()
    assert worker_js.published == []
    assert any(
        "notify_user_topology_refused" in rec.message
        and "agent_id=worker_1" in rec.message
        and "task_id=sub_c05" in rec.message
        for rec in caplog.records
    )

    # Direct schedule_run root task succeeds!
    sched_res = await asyncio.to_thread(_run_notify, "sched_c05", "Scheduled summary update")
    assert sched_res["status"] == "success", sched_res
    assert len(worker_js.published) == 1


# ---------------------------------------------------------------------------
# 5. Layer 3 Receive-Side Enforcement on Agent (inbox/pool/control + C02 cold cache)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_layer3_agent_refuses_forged_sideways_and_defers_unknown_sender_role(
    tmp_path: Path,
) -> None:
    """Layer 3 on agent refuses forged worker->worker frames with DeliveryRefused('edge_not_allowed'),
    refreshes cold TeamViewReader cache (C02), and raises DeferDelivery when verified sender role is unavailable."""

    clock = _Clock(NOW)
    ids = _build_trust_identities(clock)
    auth = root_task_token(
        ids["gw"],
        team=TEAM,
        person_ref="p-alice11111111111111111",
        root_task_id="root_l3",
        request_id="req_l3",
        issued=clock.now,
    )

    w1_bridge, _, _ = _make_bridge(
        tmp_path,
        name="l3_w1.db",
        agent_id="worker_1",
        agent_role="worker",
        identity=ids["w1"],
        clock=clock,
    )
    lead_bridge, _, _ = _make_bridge(
        tmp_path,
        name="l3_lead.db",
        agent_id="lead_1",
        agent_role="lead",
        identity=ids["lead"],
        clock=clock,
    )

    w1_receiver = Receiver(INSTALLATION, TEAM, "agent", "worker_1", ids["w1"].runtime)
    lead_receiver = Receiver(INSTALLATION, TEAM, "agent", "lead_1", ids["lead"].runtime)

    # Forged worker_2 -> worker_1 task.request: wire layer refuses wrong_sender AND Layer 3
    # defense-in-depth refuses with edge_not_allowed even on a synthetic verified worker frame.
    lead_req = sign_durable_frame(
        identity=ids["lead"],
        kind="task.request",
        team=TEAM,
        body={
            "task_id": "forged_sideways_req",
            "instructions": "Forged sideways delegation",
            "work": {
                "parent_task_id": "root_l3",
                "root_task_id": "root_l3",
                "origin": "delegation",
                "topology": DEFAULT_THREAD_TOPOLOGY,
                "reply_to": {"target": "agent", "id": "worker_2"},
            },
        },
        audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "worker_1"},
        agent="lead_1",
        authority=auth,
        issued_at=clock.now,
    )
    lead_deliv = _make_delivery(ids["trust"], lead_req, receiver=w1_receiver, receiver_scope="agent:w1", now=clock.now)
    assert lead_deliv.verified.certificate is not None
    spoofed_worker_req = replace(
        lead_deliv.verified,
        frame=lead_deliv.verified.frame.model_copy(
            update={"issuer": lead_deliv.verified.frame.issuer.model_copy(update={"agent": "worker_2"})}
        ),
        certificate=replace(lead_deliv.verified.certificate, roles=frozenset({"worker_host"})),
        session=replace(lead_deliv.verified.session, agent="worker_2", agent_role="worker")
        if lead_deliv.verified.session
        else None,
    )
    with pytest.raises(DeliveryRefused) as exc_req:
        await w1_bridge.handle_inbox_delivery(replace(lead_deliv, verified=spoofed_worker_req))
    assert exc_req.value.reason == "edge_not_allowed"

    # Forged worker_2 -> worker_1 task.question -> edge_not_allowed (real verified worker_host frame!)
    forged_q = sign_durable_frame(
        identity=ids["w2"],
        kind="task.question",
        team=TEAM,
        body={
            "question_id": "q_forged_sw",
            "task_id": "sub_1",
            "sequence": 1,
            "text": "Sideways question",
            "can_answer": "lead",
            "purpose": {"type": "input", "allow_free_text": True},
        },
        audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "worker_1"},
        agent="worker_2",
        issued_at=clock.now,
    )
    with pytest.raises(DeliveryRefused) as exc_q:
        await w1_bridge.handle_inbox_delivery(
            _make_delivery(ids["trust"], forged_q, receiver=w1_receiver, receiver_scope="agent:w1", now=clock.now)
        )
    assert exc_q.value.reason == "edge_not_allowed"

    # Forged worker_2 -> worker_1 task.stop on control queue -> edge_not_allowed
    lead_stop = sign_durable_frame(
        identity=ids["lead"],
        kind="task.stop",
        team=TEAM,
        body={"stop_id": "stop_forged", "task_id": "sub_1", "reason": "cancel", "cascade_to_subtasks": True},
        audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "worker_1"},
        agent="lead_1",
        authority=auth,
        issued_at=clock.now,
    )
    stop_deliv = _make_delivery(ids["trust"], lead_stop, receiver=w1_receiver, receiver_scope="agent:w1", now=clock.now)
    assert stop_deliv.verified.certificate is not None
    spoofed_stop = replace(
        stop_deliv.verified,
        frame=stop_deliv.verified.frame.model_copy(
            update={"issuer": stop_deliv.verified.frame.issuer.model_copy(update={"agent": "worker_2"})}
        ),
        certificate=replace(stop_deliv.verified.certificate, roles=frozenset({"worker_host"})),
        session=replace(stop_deliv.verified.session, agent="worker_2", agent_role="worker")
        if stop_deliv.verified.session
        else None,
    )
    with pytest.raises(DeliveryRefused) as exc_stop:
        await w1_bridge.handle_control_delivery(replace(stop_deliv, verified=spoofed_stop))
    assert exc_stop.value.reason == "edge_not_allowed"

    # Forged worker_2 -> lead_1 task.request -> edge_not_allowed
    lead_to_lead_req = sign_durable_frame(
        identity=ids["lead"],
        kind="task.request",
        team=TEAM,
        body={
            "task_id": "forged_w_to_lead",
            "instructions": "Worker commanding lead",
            "work": {
                "parent_task_id": "root_l3",
                "root_task_id": "root_l3",
                "origin": "delegation",
                "topology": DEFAULT_THREAD_TOPOLOGY,
                "reply_to": {"target": "agent", "id": "worker_2"},
            },
        },
        audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "lead_1"},
        agent="lead_1",
        authority=auth,
        issued_at=clock.now,
    )
    w2l_deliv = _make_delivery(
        ids["trust"], lead_to_lead_req, receiver=lead_receiver, receiver_scope="agent:lead_1", now=clock.now
    )
    assert w2l_deliv.verified.certificate is not None
    spoofed_w2l = replace(
        w2l_deliv.verified,
        frame=w2l_deliv.verified.frame.model_copy(
            update={"issuer": w2l_deliv.verified.frame.issuer.model_copy(update={"agent": "worker_2"})}
        ),
        certificate=replace(w2l_deliv.verified.certificate, roles=frozenset({"worker_host"})),
        session=replace(w2l_deliv.verified.session, agent="worker_2", agent_role="worker")
        if w2l_deliv.verified.session
        else None,
    )
    with pytest.raises(DeliveryRefused) as exc_w2l:
        await lead_bridge.handle_inbox_delivery(replace(w2l_deliv, verified=spoofed_w2l))
    assert exc_w2l.value.reason == "edge_not_allowed"

    # Cold-cache TeamViewReader refresh (C02): missing session + cold roster refreshes once and allows worker -> lead task.question.
    valid_w_q = sign_durable_frame(
        identity=ids["w2"],
        kind="task.question",
        team=TEAM,
        body={
            "question_id": "q_valid_up",
            "task_id": "sub_1",
            "sequence": 1,
            "text": "Legit upward question",
            "can_answer": "lead",
            "purpose": {"type": "input", "allow_free_text": True},
        },
        audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "lead_1"},
        agent="worker_2",
        issued_at=clock.now,
    )
    verified_q = verify_frame(
        valid_w_q.frame_bytes,
        arrived_on=valid_w_q.subject,
        receiver=lead_receiver,
        trust=ids["trust"],
        now=clock.now,
        replay=lambda _k: None,
    )
    # Strip session to simulate a cold/unloaded session where TeamViewReader must resolve sender role.
    no_session_q = replace(verified_q, session=None)
    refresh_calls: list[tuple[str, bool]] = []

    class _ColdRosterReader:
        def roster_agent(self, agent_id: str) -> Any:
            _ = agent_id
            return None

        async def lookup_roster_agent(self, agent_id: str, *, refresh: bool = False) -> Any:
            refresh_calls.append((agent_id, refresh))
            if refresh and agent_id == "worker_2":
                return SimpleNamespace(agent_id="worker_2", role="worker")
            return None

    decision = await enforce_inbound_topology_on_agent(
        verified=no_session_q,
        kind="task.question",
        receiver_agent_id="lead_1",
        receiver_role="lead",
        team_view_reader=_ColdRosterReader(),
    )
    assert decision is not None and decision.edge == "up" and decision.sender_role == "worker"
    assert refresh_calls == [("worker_2", True)]

    # Missing verified sender role (no session + unavailable roster) -> DeferDelivery, NEVER terminal edge_not_allowed (C02/C14).
    class _UnavailableRosterReader:
        def roster_agent(self, agent_id: str) -> Any:
            _ = agent_id
            return None

        async def lookup_roster_agent(self, agent_id: str, *, refresh: bool = False) -> Any:
            _ = (agent_id, refresh)
            return None

    with pytest.raises(DeferDelivery):
        await enforce_inbound_topology_on_agent(
            verified=no_session_q,
            kind="task.question",
            receiver_agent_id="lead_1",
            receiver_role="lead",
            team_view_reader=_UnavailableRosterReader(),
        )


# ---------------------------------------------------------------------------
# 6. Layer 3 Receive-Side Enforcement on Gateway (C02, C04)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_layer3_gateway_enforces_worker_direct_schedule_vs_delegated_and_cold_view_defer(
    tmp_path: Path,
) -> None:
    """Layer 3 on gateway blocks delegated worker output with edge_not_allowed, allows verified direct
    schedule_run/system_work output (C04), and defers on cold team-view entries for scheduled runs (C02)."""

    _ = tmp_path
    clock = _Clock(NOW)
    ids = _build_trust_identities(clock)
    gw_receiver = Receiver(INSTALLATION, TEAM, "edge", "web", ids["gw"].runtime)
    auth_sched = root_task_token(
        ids["sched"],
        team=TEAM,
        person_ref="p-alice11111111111111111",
        root_task_id="sched_gw_1",
        request_id="req_sched_gw_1",
        schedule_id="sched_morning",
        issued=clock.now,
    )

    def _verify(signed: Any) -> VerifiedFrame:
        return verify_frame(
            signed.frame_bytes,
            arrived_on=signed.subject,
            receiver=gw_receiver,
            trust=ids["trust"],
            now=clock.now,
            replay=lambda _k: None,
        )

    class _FakeGatewayTeamView:
        def __init__(self, tasks: dict[str, Any]) -> None:
            self._tasks = tasks
            self.roster = {
                "lead_1": SimpleNamespace(agent_id="lead_1", role="lead"),
                "worker_1": SimpleNamespace(agent_id="worker_1", role="worker"),
            }
            self.task_refreshes: list[str] = []

        def roster_agent(self, agent_id: str) -> Any:
            return self.roster.get(agent_id)

        async def lookup_roster_agent(self, agent_id: str, *, refresh: bool = False) -> Any:
            _ = refresh
            return self.roster.get(agent_id)

        async def lookup_task(self, task_id: str, *, refresh: bool = False) -> Any:
            if refresh:
                self.task_refreshes.append(task_id)
            return self._tasks.get(task_id)

    tv = _FakeGatewayTeamView(
        {
            # Delegated subtask: task_id != request_id, requester is lead_1
            "sub_gw_1": SimpleNamespace(
                task_id="sub_gw_1",
                request_id="root_gw_1",
                holder="worker_1",
                requester="lead_1",
            ),
            # Direct schedule_run root task: task_id == request_id, holder == worker_1, requester is scheduler
            "sched_gw_1": SimpleNamespace(
                task_id="sched_gw_1",
                request_id="sched_gw_1",
                holder="worker_1",
                requester="scheduler",
            ),
        }
    )

    # 1. Delegated worker task.result -> edge_not_allowed (wire spec: task.result to edge takes no authority)
    delegated_res = _verify(
        sign_durable_frame(
            identity=ids["w1"],
            kind="task.result",
            team=TEAM,
            body={
                "task_id": "sub_gw_1",
                "sequence": 1,
                "delivery_ref": "dr_alice_0123456789abcdef",
                "outcome": {"state": "completed", "custody_token": 1, "answer": {"form": "text", "text": "Hijack"}},
            },
            audience={"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "web"},
            agent="worker_1",
            issued_at=clock.now,
        )
    )
    with pytest.raises(DeliveryRefused) as exc_del_res:
        await enforce_inbound_topology_on_gateway(
            verified=delegated_res,
            kind="task.result",
            task_id="sub_gw_1",
            team_view_tasks=tv,
            is_registered_scheduled_target=lambda ref, _c: ref == "dr_sched_0123456789abcdef",
        )
    assert exc_del_res.value.reason == "edge_not_allowed"

    # 2. Direct schedule_run worker task.result and person.notify -> ALLOWED (given_by_person=True, C04)
    sched_res = _verify(
        sign_durable_frame(
            identity=ids["w1"],
            kind="task.result",
            team=TEAM,
            body={
                "task_id": "sched_gw_1",
                "sequence": 1,
                "delivery_ref": "dr_sched_0123456789abcdef",
                "outcome": {"state": "completed", "custody_token": 1, "answer": {"form": "text", "text": "Digest"}},
            },
            audience={"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "web"},
            agent="worker_1",
            issued_at=clock.now,
        )
    )
    dec_res = await enforce_inbound_topology_on_gateway(
        verified=sched_res,
        kind="task.result",
        task_id="sched_gw_1",
        team_view_tasks=tv,
        is_registered_scheduled_target=lambda ref, _c: ref == "dr_sched_0123456789abcdef",
    )
    assert dec_res is not None and dec_res.given_by_person is True

    sched_notify = _verify(
        sign_durable_frame(
            identity=ids["w1"],
            kind="person.notify",
            team=TEAM,
            body={
                "notice_id": "n_sched_1",
                "task_id": "sched_gw_1",
                "recipient": {"type": "person", "delivery_ref": "dr_sched_0123456789abcdef"},
                "text": "Morning digest ready",
                "urgency": "normal",
                "reason": {"source": "agent", "note": "schedule"},
            },
            audience={"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "web"},
            agent="worker_1",
            authority=auth_sched,
            issued_at=clock.now,
        )
    )
    dec_notify = await enforce_inbound_topology_on_gateway(
        verified=sched_notify,
        kind="person.notify",
        task_id="sched_gw_1",
        team_view_tasks=tv,
        is_registered_scheduled_target=lambda ref, _c: ref == "dr_sched_0123456789abcdef",
    )
    assert dec_notify is not None and dec_notify.given_by_person is True

    # 3. Worker administrator broadcast is refused EVEN with schedule authority.
    sched_admin_notify = _verify(
        sign_durable_frame(
            identity=ids["w1"],
            kind="person.notify",
            team=TEAM,
            body={
                "notice_id": "n_sched_admin",
                "task_id": "sched_gw_1",
                "recipient": {"type": "administrators"},
                "text": "Fake admin alert",
                "urgency": "urgent",
                "reason": {"source": "code", "code": "messages_set_aside"},
            },
            audience={"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "web"},
            agent="worker_1",
            authority=auth_sched,
            issued_at=clock.now,
        )
    )
    with pytest.raises(DeliveryRefused) as exc_admin:
        await enforce_inbound_topology_on_gateway(
            verified=sched_admin_notify,
            kind="person.notify",
            task_id="sched_gw_1",
            team_view_tasks=tv,
            is_registered_scheduled_target=lambda ref, _c: ref == "dr_sched_0123456789abcdef",
        )
    assert exc_admin.value.reason == "edge_not_allowed"

    # 4. Fast schedule run whose UA1_TEAM_VIEW task entry is still cold -> DeferDelivery, NEVER terminal refusal (C02).
    cold_sched_res = _verify(
        sign_durable_frame(
            identity=ids["w1"],
            kind="task.result",
            team=TEAM,
            body={
                "task_id": "sched_cold_1",
                "sequence": 1,
                "delivery_ref": "dr_sched_0123456789abcdef",
                "outcome": {"state": "completed", "custody_token": 1, "answer": {"form": "text", "text": "Fast!"}},
            },
            audience={"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "web"},
            agent="worker_1",
            issued_at=clock.now,
        )
    )
    with pytest.raises(DeferDelivery):
        await enforce_inbound_topology_on_gateway(
            verified=cold_sched_res,
            kind="task.result",
            task_id="sched_cold_1",
            team_view_tasks=tv,
            is_registered_scheduled_target=lambda ref, _c: ref == "dr_sched_0123456789abcdef",
        )
    assert "sched_cold_1" in tv.task_refreshes


# ---------------------------------------------------------------------------
# 7. Fixed Rule 1: REQUESTER_KINDS (task.probe on down)
# ---------------------------------------------------------------------------


def test_task_probe_preserves_requester_kinds_fixed_rule_1(tmp_path: Path) -> None:
    """task.probe (in REQUESTER_KINDS) is allowed on 'down' for the task's requester regardless of role,
    and refused for non-requesters."""

    assert "task.probe" in REQUESTER_KINDS
    assert edge_allowed("task.probe", "hub_and_spoke", "lead", DOWN) is True
    assert edge_allowed("task.probe", "hub_and_spoke", "worker", DOWN) is True
    assert edge_allowed("task.probe", "hub_and_spoke", "worker", "sideways") is False

    clock = _Clock(NOW)
    ids = _build_trust_identities(clock)
    w1_receiver = Receiver(INSTALLATION, TEAM, "agent", "worker_1", ids["w1"].runtime)

    def _probe_frame(sender_id: Any, sender_agent: str) -> VerifiedFrame:
        audience = {"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "worker_1"}
        subject = request_subject("task.probe", audience, sender_id.runtime)
        unsigned = build_frame(
            "task.probe",
            {"task_id": "sub_probe_1"},
            audience,
            issuer=sender_id.issuer(TEAM, agent=sender_agent),
            issued=clock.now,
            subject=subject,
        )
        signed_doc = sign_frame(unsigned, sender_id.keys.application_key)
        return verify_frame(
            json.dumps(signed_doc, separators=(",", ":")).encode("utf-8"),
            arrived_on=subject,
            receiver=w1_receiver,
            trust=ids["trust"],
            now=clock.now,
            replay=lambda _k: None,
        )

    lead_probe = _probe_frame(ids["lead"], "lead_1")
    w2_probe = _probe_frame(ids["w2"], "worker_2")

    assert check_task_probe_topology(verified=lead_probe, is_requester=True, task_id="sub_probe_1") is True
    assert check_task_probe_topology(verified=w2_probe, is_requester=True, task_id="sub_probe_1") is True
    assert check_task_probe_topology(verified=w2_probe, is_requester=False, task_id="sub_probe_1") is False

    # Exercise live_controls._may_probe_task with a durable thread record naming lead_1 as requester.
    probe_settings = _sqlite_settings(tmp_path, "probe_state.db")
    store = RuntimeStateStore(storage_settings=probe_settings)
    _seed_thread_record(
        store,
        owner_agent_id="worker_1",
        task_id="sub_probe_1",
        root_task_id="root_probe_1",
        parent_task_id="root_probe_1",
        origin="delegation",
        requester_target="agent",
        requester_id="lead_1",
    )
    fake_agent = SimpleNamespace(
        id="worker_1",
        team_id=TEAM,
        task_manager=SimpleNamespace(
            _runtime_state_store=store,
            runtime_state_store=store,
            storage_settings=probe_settings,
            get_task_info=lambda tid: SimpleNamespace(
                task=SimpleNamespace(task_id=tid, parent_task_id="root_probe_1"),
                meta=SimpleNamespace(from_agent_id="lead_1"),
            )
            if tid == "sub_probe_1"
            else None,
        ),
        _protocol1_work_bridge=None,
    )
    task_info = fake_agent.task_manager.get_task_info("sub_probe_1")
    assert _may_probe_task(fake_agent, lead_probe, "sub_probe_1", task_info) is True
    assert _may_probe_task(fake_agent, w2_probe, "sub_probe_1", task_info) is False


# ---------------------------------------------------------------------------
# 8. C20: Schedule-run & system-work worker report/escalation to lead vs sideways refusal
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_c20_schedule_and_system_work_worker_report_and_escalation_to_lead_allowed_but_worker_refused(
    tmp_path: Path,
) -> None:
    """C20: schedule_run and system_work workers sending task.report (worker_result) or task.question
    (needs_user_input) to their team lead via send_agent_outbound are classified 'up' and allowed,
    while the same frames sent to another worker are classified 'sideways' and refused."""

    from custom_agents.protocol1_work import send_agent_outbound
    from custom_messages.contracts.envelope_v1 import MessageEnvelope
    from custom_messages.contracts.routing_v1 import (
        ManagerEscalationContext,
        MessageHeader,
    )

    clock = _Clock(NOW)
    ids = _build_trust_identities(clock)
    worker_store = RuntimeStateStore(storage_settings=_sqlite_settings(tmp_path, "c20_worker.db"))
    _seed_thread_record(
        worker_store,
        owner_agent_id="worker_1",
        task_id="sched_c20",
        root_task_id="sched_c20",
        parent_task_id=None,
        origin="schedule_run",
        requester_target="edge",
        requester_id="web",
        requester_role="scheduler",
    )
    _seed_thread_record(
        worker_store,
        owner_agent_id="worker_1",
        task_id="sys_c20",
        root_task_id="sys_c20",
        parent_task_id=None,
        origin="system_work",
        requester_target="edge",
        requester_id="web",
        requester_role="scheduler",
    )

    roster_reader = SimpleNamespace(
        roster_agent=lambda aid: SimpleNamespace(
            agent_id=aid,
            role="lead" if aid == "lead_1" else "worker",
        )
        if aid in {"lead_1", "worker_1", "worker_2"}
        else None,
        snapshot=lambda: SimpleNamespace(
            roster={
                "lead_1": SimpleNamespace(agent_id="lead_1", role="lead"),
                "worker_1": SimpleNamespace(agent_id="worker_1", role="worker"),
                "worker_2": SimpleNamespace(agent_id="worker_2", role="worker"),
            }
        ),
    )

    worker_bridge, worker_js, _ = _make_bridge(
        tmp_path,
        name="c20_bridge.db",
        agent_id="worker_1",
        agent_role="worker",
        identity=ids["w1"],
        clock=clock,
        runtime_state_store=worker_store,
        team_view_reader=roster_reader,
    )

    worker_agent = SimpleNamespace(
        id="worker_1",
        team_id=TEAM,
        is_team_lead=False,
        named_agent_type="Researcher",
        named_agent_type_queue_map={"TeamArchitect": f"{TEAM}_TeamArchitect"},
        known_agents=SimpleNamespace(
            agent_map={
                "lead_1": SimpleNamespace(is_team_lead=True, named_agent_type="TeamArchitect"),
            }
        ),
        _protocol1_work_bridge=worker_bridge,
        team_comms=None,
        task_manager=SimpleNamespace(get_task_info=lambda _tid: None),
    )

    for source_task_id, esc_prefix in (("sched_c20", "sched"), ("sys_c20", "sys")):
        # 1. worker_result -> task.report to lead_1 via send_agent_outbound -> ALLOWED ('up')
        report_task = Task(
            task_id=f"rep_{esc_prefix}_1",
            parent_task_id=source_task_id,
            task_type=MessageMetaType.REQUEST,
            problem_statement=f"Maintenance report for {source_task_id}",
        )
        report_meta = MessageMeta(
            manager_escalation=ManagerEscalationContext(
                escalation_type="worker_result",
                source_task_id=source_task_id,
                source_agent_id="worker_1",
            )
        )
        await send_agent_outbound(
            worker_agent,
            routing_key=f"{TEAM}_TeamArchitect",
            message=MessageEnvelope(
                msg_header=MessageHeader(
                    from_agent_id="worker_1",
                    to_routing_path=f"{TEAM}_TeamArchitect",
                    team_id=TEAM,
                ),
                msg_content=report_task,
                msg_meta=report_meta,
            ),
        )

        # 2. needs_user_input -> task.question to lead_1 via send_agent_outbound -> ALLOWED ('up')
        esc_task = Task(
            task_id=f"esc_{esc_prefix}_1",
            parent_task_id=source_task_id,
            task_type=MessageMetaType.REQUEST,
            problem_statement=f"Need user decision for {source_task_id}",
        )
        esc_meta = MessageMeta(
            manager_escalation=ManagerEscalationContext(
                escalation_type="needs_user_input",
                source_task_id=source_task_id,
                source_agent_id="worker_1",
            )
        )
        await send_agent_outbound(
            worker_agent,
            routing_key=f"{TEAM}_TeamArchitect",
            message=MessageEnvelope(
                msg_header=MessageHeader(
                    from_agent_id="worker_1",
                    to_routing_path=f"{TEAM}_TeamArchitect",
                    team_id=TEAM,
                ),
                msg_content=esc_task,
                msg_meta=esc_meta,
            ),
        )

    published_kinds = [hdrs.get("UA-Kind") for _s, _b, hdrs in worker_js.published]
    assert published_kinds == ["task.report", "task.question", "task.report", "task.question"]

    # 3. Same frames sent to another worker (worker_2) are STILL refused ('sideways')!
    with pytest.raises(TopologyEdgeNotAllowedError):
        await worker_bridge.send_task_report(
            recipient_agent_id="worker_2",
            worker_result_task=Task(
                task_id="rep_sideways",
                parent_task_id="sched_c20",
                task_type=MessageMetaType.REQUEST,
                problem_statement="Sideways report",
            ),
            source_task_id="sched_c20",
            summary="Sideways report",
        )
    with pytest.raises(TopologyEdgeNotAllowedError):
        await worker_bridge.send_agent_task_question(
            recipient_agent_id="worker_2",
            query=TaskQuery(
                task_query_id="q_sched_sideways",
                parent_task_id="sched_c20",
                query_type=MessageMetaType.REQUEST,
                message="Sideways question",
            ),
            task_id="sched_c20",
        )


# ---------------------------------------------------------------------------
# 9. C22: Single-connection batched routing-context lookup
# ---------------------------------------------------------------------------


def test_c22_batched_routing_context_loads_in_one_call_and_only_reads_parent_when_needed(
    tmp_path: Path,
) -> None:
    """C22: ThreadRecordStore.get_routing_context fetches record, delegation, and question in one
    connection and reads parent topology only when the task's own record is absent."""

    store = RuntimeStateStore(storage_settings=_sqlite_settings(tmp_path, "c22.db"))
    _seed_thread_record(
        store,
        owner_agent_id="lead_1",
        task_id="root_c22",
        root_task_id="root_c22",
        origin="person_request",
        requester_target="edge",
        requester_id="web",
        requester_role="gateway",
    )
    now_iso = format_timestamp(NOW)
    store.save_task_runtime(
        owner_agent_id="lead_1",
        owner_agent_name="lead_1",
        team_id=TEAM,
        owner_named_agent_type="TeamArchitect",
        runtime_state_json=RuntimeSnapshotV3(schema_version=3).model_dump_json(),
        expect_existing=True,
        thread_changes=ThreadRecordChanges(
            upsert_delegations=(
                TaskThreadDelegationRow(
                    team_id=TEAM,
                    owner_agent_id="lead_1",
                    child_task_id="child_c22",
                    parent_task_id="root_c22",
                    target_kind="pool",
                    target_id="Researcher",
                    holder_agent_id="worker_1",
                    status="open",
                    opened_at=now_iso,
                    updated_at=now_iso,
                ),
            ),
            upsert_questions=(
                TaskThreadQuestionRow(
                    team_id=TEAM,
                    owner_agent_id="lead_1",
                    question_id="q_c22",
                    task_id="root_c22",
                    direction="inbound",
                    peer_target="agent",
                    peer_id="worker_1",
                    status="open",
                    opened_at=now_iso,
                    updated_at=now_iso,
                ),
            ),
        ),
    )

    ts = ThreadRecordStore(store, team_id=TEAM, owner_agent_id="lead_1")
    ctx_root = ts.get_routing_context(task_id="root_c22", question_id="q_c22")
    assert ctx_root.record is not None and ctx_root.record.task_id == "root_c22"
    assert ctx_root.question is not None and ctx_root.question.question_id == "q_c22"
    assert ctx_root.parent_topology is None

    # Child task has no own record on lead_1, so get_routing_context resolves delegation + parent_topology in 1 connection.
    ctx_child = ts.get_routing_context(task_id="child_c22")
    assert ctx_child.record is None
    assert ctx_child.delegation is not None and ctx_child.delegation.holder_agent_id == "worker_1"
    assert ctx_child.parent_topology == DEFAULT_THREAD_TOPOLOGY


# ---------------------------------------------------------------------------
# 10. C28 & C30: Lead escalation replies, terminal outbox refusal, coalesced schedule notify
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_c28_lead_escalation_replies_to_worker_use_down_edge_and_unknown_targets_are_terminal_refusals(
    tmp_path: Path,
) -> None:
    """C28: Lead replying task.claimed / task.result / task.question down to a worker on an
    escalation task classifies as edge='down' and is allowed at Layer 2 and Layer 3; unexplained
    unknown targets classify as 'unknown_target' and fail terminally in turn-action outbox."""

    from custom_agents.protocol1_routing import classify_outbound_publish, enforce_inbound_topology_on_agent
    from custom_agents.turn_action_outbox_runtime import _schedule_turn_action_recovery

    clock = _Clock(NOW)
    ids = _build_trust_identities(clock)
    lead_store = RuntimeStateStore(storage_settings=_sqlite_settings(tmp_path, "c28_lead.db"))
    worker_store = RuntimeStateStore(storage_settings=_sqlite_settings(tmp_path, "c28_worker.db"))
    _seed_thread_record(
        lead_store,
        owner_agent_id="lead_1",
        task_id="esc_c28",
        root_task_id="esc_c28",
        origin="escalation",
        requester_target="agent",
        requester_id="worker_1",
        requester_role="worker",
    )
    _seed_thread_record(
        worker_store,
        owner_agent_id="worker_1",
        task_id="esc_c28",
        root_task_id="esc_c28",
        origin="escalation",
        requester_target="agent",
        requester_id="lead_1",
        requester_role="lead",
    )
    lead_bridge, lead_js, _ = _make_bridge(
        tmp_path,
        name="c28_lead_bridge.db",
        agent_id="lead_1",
        agent_role="lead",
        identity=ids["lead"],
        clock=clock,
        runtime_state_store=lead_store,
    )

    lead_thread_store = ThreadRecordStore(lead_store, team_id=TEAM, owner_agent_id="lead_1")
    worker_thread_store = ThreadRecordStore(worker_store, team_id=TEAM, owner_agent_id="worker_1")

    # 1. Lead -> worker_1 escalation replies classify as 'down' and pass Layer 2 + Layer 3.
    esc_body_result = {
        "task_id": "esc_c28",
        "sequence": 1,
        "outcome": {
            "state": "completed",
            "custody_token": 1,
            "answer": {"form": "text", "text": "Approved"},
        },
    }
    for kind, body in (
        ("task.claimed", {"task_id": "esc_c28", "claim_id": "claim_c28", "recovered": False}),
        ("task.result", esc_body_result),
        (
            "task.question",
            {
                "task_id": "esc_c28",
                "question_id": "q_esc_1",
                "sequence": 1,
                "can_answer": "lead",
                "purpose": {"type": "input", "allow_free_text": True},
                "text": "Which account?",
            },
        ),
    ):
        audience = {"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "worker_1"}
        decision = classify_outbound_publish(
            team_id=TEAM,
            sender_agent_id="lead_1",
            sender_role="lead",
            kind=kind,
            body=body,
            audience=audience,
            thread_store=lead_thread_store,
            team_view_reader=None,
        )
        assert decision.edge == "down", (kind, decision)
        lead_bridge._enforce_outbound_before_publish(
            kind=kind,
            body=body,
            audience=audience,
            agent="lead_1",
        )
        from tests.team_services_support import make_test_verified_frame

        fake_verified = make_test_verified_frame(
            kind,
            body,
            frame=SimpleNamespace(
                kind=kind,
                issuer=SimpleNamespace(kind="agent", id="lead_1", agent="lead_1", team=TEAM),
                audience=SimpleNamespace(installation=INSTALLATION, team=TEAM, target="agent", id="worker_1"),
            ),
            session=SimpleNamespace(agent="lead_1", agent_role="lead", agent_type="TeamArchitect"),
            raw={"kind": kind, "body": body, "team": TEAM},
        )
        inbound_decision = await enforce_inbound_topology_on_agent(
            verified=fake_verified,  # type: ignore[arg-type]
            kind=kind,
            receiver_agent_id="worker_1",
            receiver_role="worker",
            thread_store=worker_thread_store,
            team_view_reader=None,
            team_id=TEAM,
            task_id="esc_c28",
            question_id=body.get("question_id"),
        )
        assert inbound_decision is not None and inbound_decision.edge == "down", (kind, inbound_decision)

    # 2. Unexplained unknown target on lead classifies as 'unknown_target' and is refused (never 'up').
    unknown_audience = {"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "ghost_99"}
    unknown_decision = classify_outbound_publish(
        team_id=TEAM,
        sender_agent_id="lead_1",
        sender_role="lead",
        kind="task.result",
        body={"task_id": "mystery_task_99", "text": "Reply"},
        audience=unknown_audience,
        thread_store=lead_thread_store,
        team_view_reader=None,
    )
    assert unknown_decision.edge == "unknown_target"
    with pytest.raises(TopologyEdgeNotAllowedError) as exc_info:
        lead_bridge._enforce_outbound_before_publish(
            kind="task.result",
            body={"task_id": "mystery_task_99", "text": "Reply"},
            audience=unknown_audience,
            agent="lead_1",
        )
    assert exc_info.value.edge == "unknown_target"
    assert lead_js.published == []

    # 3. Turn-action outbox marks TopologyEdgeNotAllowedError as failed_terminal (zero retries scheduled).
    marked_records: list[tuple[str, dict[str, Any]]] = []
    marked_batches: list[tuple[str, str]] = []
    history_entries: list[tuple[str, str, dict[str, Any]]] = []

    class _Ops:
        async def run(self, fn: Any, *args: Any, **kwargs: Any) -> Any:
            return fn(*args, **kwargs)

    action_record = SimpleNamespace(
        action_id="act_c28_topo",
        batch_id="batch_c28_topo",
        source_task_id="mystery_task_99",
        action_index=0,
        action_type="task_response",
        phase="publish",
        attempt_count=1,
        recoverability="automatic_retry",
        target_route="ghost_99",
        message_id="msg_c28_topo",
        side_effects={},
    )
    fake_tm = SimpleNamespace(
        operations_runtime=_Ops(),
        get_turn_action_record=lambda aid: action_record if aid == "act_c28_topo" else None,
        block_turn_actions_after=lambda batch_id, idx, reason="": None,
        mark_turn_action_record=lambda aid, **kw: marked_records.append((aid, kw)),
        mark_turn_action_batch_status=lambda bid, status, **kw: marked_batches.append((bid, status)),
        append_history_entry=lambda tid, summary, **kw: history_entries.append((tid, summary, kw)),
    )
    fake_agent = SimpleNamespace(
        id="lead_1",
        name="TeamLead",
        team_id=TEAM,
        task_manager=fake_tm,
        _logger=logging.getLogger("test.c28.outbox"),
        _turn_action_outbox_int=lambda _k, default: default,
    )
    with pytest.raises(TopologyEdgeNotAllowedError):
        await _schedule_turn_action_recovery(
            fake_agent,
            batch_id="batch_c28_topo",
            action_id="act_c28_topo",
            exc=exc_info.value,
        )
    assert any(
        kw.get("status") == "failed_terminal" and kw.get("recoverability") == "terminal"
        for _, kw in marked_records
    )
    assert not any(kw.get("status") == "retry_scheduled" for _, kw in marked_records)
    assert ("batch_c28_topo", "failed") in marked_batches
    assert any(
        tid == "mystery_task_99" and "refused for good" in summary
        for tid, summary, _ in history_entries
    )


@pytest.mark.asyncio
async def test_c30_worker_coalesced_scheduled_fire_notify_allowed_under_hub_and_spoke(
    tmp_path: Path,
) -> None:
    """C30/C33: A worker sending a person.notify with trusted schedule_run context is allowed
    under hub_and_spoke, whereas model-chosen reason='scheduled_fire_coalesced' without a trusted
    record/schedule_run, delegated task_info (parent_task_id set), or mismatched/empty root_task
    authority is refused at Layer 2."""

    clock = _Clock(NOW)
    ids = _build_trust_identities(clock)
    worker_store = RuntimeStateStore(storage_settings=_sqlite_settings(tmp_path, "c30_worker.db"))
    _seed_thread_record(
        worker_store,
        owner_agent_id="worker_1",
        task_id="delegated_c30",
        root_task_id="root_c30",
        parent_task_id="root_c30",
        origin="delegation",
        requester_target="agent",
        requester_id="lead_1",
        requester_role="lead",
    )
    delegated_unrecorded = SimpleNamespace(
        task=Task(
            task_id="delegated_no_record_c33",
            parent_task_id="root_c33",
            task_type=MessageMetaType.REQUEST,
            problem_statement="Delegated task without thread record",
        ),
        protocol1_origin="delegation",
        meta=MessageMeta(gateway_context=GatewayContext(scheduled_job_id="sched_parent_leak")),
    )
    worker_bridge, worker_js, _ = _make_bridge(
        tmp_path,
        name="c30_bridge.db",
        agent_id="worker_1",
        agent_role="worker",
        identity=ids["w1"],
        clock=clock,
        runtime_state_store=worker_store,
        task_info_lookup=lambda tid: delegated_unrecorded if tid == "delegated_no_record_c33" else None,
    )

    # 1. Trusted schedule_run context allows the notice even with an ordinary reason (not via body reason).
    await worker_bridge.send_person_notify(
        notification=UserNotification(
            text="A scheduled run fired while this scheduled task was already running.",
            source_task_id="sched_coalesced_c30",
            reason="status_update",
        ),
        reply_edge="web",
        delivery_ref="dr_alice_0123456789abcdef",
        schedule_run={"schedule_id": "sched_job_1", "fired_at": format_timestamp(NOW)},
    )
    assert len(worker_js.published) == 1
    assert worker_js.published[0][2].get("UA-Kind") == "person.notify"

    # 2. C33: A worker with NO thread record and a model-supplied reason='scheduled_fire_coalesced'
    #    (no trusted schedule_run or authority) is REFUSED at Layer 2.
    with pytest.raises(TopologyEdgeNotAllowedError):
        await worker_bridge.send_person_notify(
            notification=UserNotification(
                text="Model tried to spoof scheduled_fire_coalesced without record",
                source_task_id="unrecorded_task_c33",
                reason="scheduled_fire_coalesced",
            ),
            reply_edge="web",
            delivery_ref="dr_alice_0123456789abcdef",
        )

    # 3. C33: A delegated task_info (parent_task_id set) with NO thread record is REFUSED even if
    #    both model reason='scheduled_fire_coalesced' AND schedule_run are passed.
    with pytest.raises(TopologyEdgeNotAllowedError):
        await worker_bridge.send_person_notify(
            notification=UserNotification(
                text="Delegated task without thread record must be refused",
                source_task_id="delegated_no_record_c33",
                reason="scheduled_fire_coalesced",
            ),
            reply_edge="web",
            delivery_ref="dr_alice_0123456789abcdef",
            schedule_run={"schedule_id": "sched_parent_leak"},
        )

    # 4. C33: root_task schedule authority requires task_id to be present and equal bound_to.id.
    root_sched_auth = {
        "schedule_id": "sched_job_1",
        "bound_to": {"type": "root_task", "id": "sched_root_exact"},
    }
    for bad_task_id in (None, "different_task_c33"):
        with pytest.raises(TopologyEdgeNotAllowedError):
            await worker_bridge.send_person_notify(
                notification=UserNotification(
                    text="Authority bound_to.id mismatch or empty task_id must be refused",
                    source_task_id=bad_task_id,
                    reason="status_update",
                ),
                reply_edge="web",
                delivery_ref="dr_alice_0123456789abcdef",
                authority=root_sched_auth,
            )

    # 5. A delegated worker task with a thread record STILL cannot bypass hub_and_spoke.
    with pytest.raises(TopologyEdgeNotAllowedError):
        await worker_bridge.send_person_notify(
            notification=UserNotification(
                text="Should be refused on delegated task",
                source_task_id="delegated_c30",
                reason="scheduled_fire_coalesced",
            ),
            reply_edge="web",
            delivery_ref="dr_alice_0123456789abcdef",
        )
    assert len(worker_js.published) == 1


@pytest.mark.asyncio
async def test_c34_plan_step_and_recovery_inherit_owning_task_origin_not_delegated_schedule_id(
    tmp_path: Path,
) -> None:
    """C34: A delegated worker's plan-step or recovery task that inherits the lead's
    scheduled_job_id is refused at Layer 2 (both via local link resolution and via
    bound_to.id verification), while a plan-step or recovery task of the worker's own
    direct scheduled run is still allowed."""

    from access_control.authority_verifier import use_process_verifier
    from custom_agents.task_manager import TaskManager
    from custom_messages.contracts.routing_v1 import MessageHeader
    from custom_messages.contracts.runtime_snapshot_v3 import PlanStepTaskLink, RecoveryTaskLink
    from tests.broker_access_support import broker_authority_verifier, signed_scheduler_token

    clock = _Clock(NOW)
    ids = _build_trust_identities(clock)
    tm = TaskManager(db_path=str(tmp_path / "c34_tasks.db"))
    tm.set_owner_identity("worker_1", "Researcher-1", TEAM, "Researcher")

    # Lead's scheduled root token inherited by delegated task D, and worker's own scheduled root token.
    lead_sched_token = signed_scheduler_token(
        "alice",
        team_id=TEAM,
        root_task_id="lead_sched_root",
        schedule_id="sched_lead_daily",
    )
    worker_own_sched_token = signed_scheduler_token(
        "alice",
        team_id=TEAM,
        root_task_id="worker_sched_root",
        schedule_id="sched_worker_daily",
    )

    # Delegated task D (no thread record in DB to prove even without a record it is refused)
    # and its local plan-step task S_del + isolated recovery task R_del (both with copied meta
    # carrying scheduled_job_id and parent_task_id=None, protocol1_origin=None).
    delegated_meta = MessageMeta(
        conversation_id="conv_del",
        gateway_context=GatewayContext(
            canonical_user_id="alice",
            delivery_ref="dr_alice_0123456789abcdef",
            scheduled_job_id="sched_lead_daily",
            task_context=lead_sched_token,
        ),
    )
    with use_process_verifier(broker_authority_verifier()):
        assert tm.add_task(
            Task(
                task_id="delegated_d_c34",
                parent_task_id="lead_sched_root",
                task_type=MessageMetaType.REQUEST,
                problem_statement="Delegated work from lead's scheduled run",
            ),
            MessageHeader(from_agent_id="lead_1", to_routing_path="worker_1"),
            delegated_meta,
            owner_person_id="alice",
            protocol1_origin="delegation",
            protocol1_root_task_id="lead_sched_root",
        )
        assert tm.add_task(
            Task(
                task_id="plan_step_task_del_c34",
                task_type=MessageMetaType.REQUEST,
                problem_statement="Local plan step of delegated task D",
            ),
            MessageHeader(from_agent_id="worker_1", to_routing_path="worker_1"),
            delegated_meta.model_copy(deep=True),
            owner_person_id="alice",
        )
        assert tm.add_task(
            Task(
                task_id="recovery_task_del_c34",
                task_type=MessageMetaType.REQUEST,
                problem_statement="Isolated recovery of delegated task D",
            ),
            MessageHeader(from_agent_id="worker_1", to_routing_path="worker_1"),
            delegated_meta.model_copy(deep=True),
            owner_person_id="alice",
        )
    tm.plan_state.plan_step_task_links["plan_step_task_del_c34"] = PlanStepTaskLink(
        root_task_id="delegated_d_c34",
        plan_id="plan_del_c34",
        step_id="step_1",
        step_task_id="plan_step_task_del_c34",
        created_at=format_timestamp(NOW),
    )
    tm.plan_state.recovery_links["recovery_task_del_c34"] = RecoveryTaskLink(
        recovery_task_id="recovery_task_del_c34",
        original_task_id="delegated_d_c34",
        original_plan_id="plan_del_c34",
        branch_id="branch_del_c34",
        failure_type="tool_error",
        failure_summary="Recover step",
        affected_step_id="step_1",
    )

    # Worker's own direct scheduled run W_sched and its plan-step S_own + recovery R_own.
    own_sched_meta = MessageMeta(
        conversation_id="conv_own_sched",
        gateway_context=GatewayContext(
            canonical_user_id="alice",
            delivery_ref="dr_alice_0123456789abcdef",
            scheduled_job_id="sched_worker_daily",
            task_context=worker_own_sched_token,
        ),
    )
    with use_process_verifier(broker_authority_verifier()):
        assert tm.add_task(
            Task(
                task_id="worker_sched_root",
                task_type=MessageMetaType.REQUEST,
                problem_statement="Worker's own direct scheduled run",
            ),
            MessageHeader(from_agent_id="scheduler", to_routing_path="worker_1"),
            own_sched_meta,
            owner_person_id="alice",
            protocol1_origin="schedule_run",
            protocol1_root_task_id="worker_sched_root",
        )
        assert tm.add_task(
            Task(
                task_id="plan_step_task_own_c34",
                task_type=MessageMetaType.REQUEST,
                problem_statement="Local plan step of worker's own scheduled run",
            ),
            MessageHeader(from_agent_id="worker_1", to_routing_path="worker_1"),
            own_sched_meta.model_copy(deep=True),
            owner_person_id="alice",
        )
        assert tm.add_task(
            Task(
                task_id="recovery_task_own_c34",
                task_type=MessageMetaType.REQUEST,
                problem_statement="Isolated recovery of worker's own scheduled run",
            ),
            MessageHeader(from_agent_id="worker_1", to_routing_path="worker_1"),
            own_sched_meta.model_copy(deep=True),
            owner_person_id="alice",
        )
    tm.plan_state.plan_step_task_links["plan_step_task_own_c34"] = PlanStepTaskLink(
        root_task_id="worker_sched_root",
        plan_id="plan_own_c34",
        step_id="step_1",
        step_task_id="plan_step_task_own_c34",
        created_at=format_timestamp(NOW),
    )
    tm.plan_state.recovery_links["recovery_task_own_c34"] = RecoveryTaskLink(
        recovery_task_id="recovery_task_own_c34",
        original_task_id="worker_sched_root",
        original_plan_id="plan_own_c34",
        branch_id="branch_own_c34",
        failure_type="tool_error",
        failure_summary="Recover step",
        affected_step_id="step_1",
    )

    worker_bridge, worker_js, _ = _make_bridge(
        tmp_path,
        name="c34_bridge.db",
        agent_id="worker_1",
        agent_role="worker",
        identity=ids["w1"],
        clock=clock,
        runtime_state_store=tm.runtime_state_store,
        task_info_lookup=tm.get_task_info,
    )

    # 1. Delegated task D, its plan step S_del, and its recovery R_del are ALL refused at Layer 2.
    lead_auth_dict = lead_sched_token.model_dump(mode="json", exclude_none=True)
    for refused_tid in ("delegated_d_c34", "plan_step_task_del_c34", "recovery_task_del_c34"):
        with pytest.raises(TopologyEdgeNotAllowedError):
            await worker_bridge.send_person_notify(
                notification=UserNotification(
                    text="Delegated worker must not notify person directly",
                    source_task_id=refused_tid,
                    reason="status_update",
                ),
                reply_edge="web",
                delivery_ref="dr_alice_0123456789abcdef",
                authority=lead_auth_dict,
            )

    # 2. Even WITHOUT plan_step_task_links (standalone task_info lookup for plan step S_del),
    #    the mismatched root_task token bound_to.id ('lead_sched_root' != 'plan_step_task_del_c34')
    #    prevents inherited scheduled_job_id from passing Layer 2.
    standalone_step_info = tm.get_task_info("plan_step_task_del_c34")
    standalone_bridge, standalone_js, _ = _make_bridge(
        tmp_path,
        name="c34_standalone.db",
        agent_id="worker_1",
        agent_role="worker",
        identity=ids["w1"],
        clock=clock,
        runtime_state_store=tm.runtime_state_store,
        task_info_lookup=lambda tid: standalone_step_info if tid == "plan_step_task_del_c34" else None,
    )
    with pytest.raises(TopologyEdgeNotAllowedError):
        await standalone_bridge.send_person_notify(
            notification=UserNotification(
                text="Standalone plan step with inherited scheduled_job_id must be refused",
                source_task_id="plan_step_task_del_c34",
                reason="status_update",
            ),
            reply_edge="web",
            delivery_ref="dr_alice_0123456789abcdef",
            authority=lead_auth_dict,
        )
    assert standalone_js.published == []

    # 3. Worker's own direct scheduled run W_sched AND its plan step S_own and recovery R_own are ALLOWED
    #    at Layer 2, emit body["task_id"] == "worker_sched_root" (F3), AND pass Gateway Layer 3!
    own_auth_dict = worker_own_sched_token.model_dump(mode="json", exclude_none=True)
    for allowed_tid in ("plan_step_task_own_c34", "recovery_task_own_c34"):
        await worker_bridge.send_person_notify(
            notification=UserNotification(
                text=f"Progress from worker's own scheduled run ({allowed_tid})",
                source_task_id=allowed_tid,
                reason="status_update",
            ),
            reply_edge="web",
            delivery_ref="dr_alice_0123456789abcdef",
            authority=own_auth_dict,
        )
    assert len(worker_js.published) == 2
    assert [hdrs.get("UA-Kind") for _s, _b, hdrs in worker_js.published] == [
        "person.notify",
        "person.notify",
    ]

    # F3: Verify emitted wire frames carry the owning root task id and pass Gateway Layer 3!
    from custom_agents.protocol1_routing import enforce_inbound_topology_on_gateway

    class _FakeTeamViewTasks:
        def __init__(self, entries: dict[str, Any]) -> None:
            self._entries = entries

        def lookup_task(self, tid: str, *, refresh: bool = False) -> Any:
            return self._entries.get(tid)

        def roster_agent(self, aid: str) -> Any:
            if aid == "lead_1":
                return SimpleNamespace(role="lead")
            if aid == "worker_1":
                return SimpleNamespace(role="worker")
            return None

    fake_tv = _FakeTeamViewTasks(
        {
            "worker_sched_root": SimpleNamespace(
                task_id="worker_sched_root",
                request_id="worker_sched_root",
                number=1,
                holder="worker_1",
                requester="scheduler",
            )
        }
    )
    for _subj, raw_bytes, _hdrs in worker_js.published:
        frame_dict = json.loads(raw_bytes.decode("utf-8"))
        assert frame_dict["body"]["task_id"] == "worker_sched_root"
        from tests.team_services_support import make_test_verified_frame

        fake_gw_verified = make_test_verified_frame(
            "person.notify",
            frame_dict["body"],
            frame=SimpleNamespace(
                kind="person.notify",
                issuer=SimpleNamespace(kind="agent", id="worker_1", agent="worker_1", team=TEAM),
                audience=SimpleNamespace(installation=INSTALLATION, team=TEAM, target="edge", id="web"),
            ),
            session=SimpleNamespace(agent="worker_1", agent_role="worker", agent_type="Researcher"),
            authority=SimpleNamespace(token=worker_own_sched_token),
            raw=frame_dict,
        )
        await enforce_inbound_topology_on_gateway(
            verified=fake_gw_verified,  # type: ignore[arg-type]
            kind="person.notify",
            task_id=frame_dict["body"]["task_id"],
            team_view_tasks=fake_tv,
            is_gateway_request=lambda _tid: False,
        )


@pytest.mark.asyncio
async def test_f1_gateway_layer3_refuses_delegated_worker_person_notify_omitting_task_id() -> None:
    """F1: A delegated worker under a lead's scheduled run cannot bypass Gateway Layer 3 on
    person.notify by omitting optional body.task_id while carrying the lead's root_task token."""

    from custom_agents.protocol1_routing import enforce_inbound_topology_on_gateway
    from tests.broker_access_support import signed_scheduler_token

    lead_sched_token = signed_scheduler_token(
        "alice",
        team_id=TEAM,
        root_task_id="lead_sched_root_f1",
        schedule_id="sched_lead_f1",
    )
    raw_frame = {
        "kind": "person.notify",
        "team": TEAM,
        "body": {
            "notice_id": "n_f1_omit",
            "recipient": {"type": "person", "delivery_ref": "dr_alice_0123456789abcdef"},
            "text": "Bypass attempt omitting task_id",
            "urgency": "normal",
            "reason": {"source": "agent", "note": "status_update"},
        },
    }
    from tests.team_services_support import make_test_verified_frame

    verified = make_test_verified_frame(
        "person.notify",
        raw_frame["body"],
        frame=SimpleNamespace(
            kind="person.notify",
            message_id="msg_f1_omit",
            issuer=SimpleNamespace(kind="agent", id="worker_1", agent="worker_1", team=TEAM),
            audience=SimpleNamespace(installation=INSTALLATION, team=TEAM, target="edge", id="web"),
        ),
        session=SimpleNamespace(agent="worker_1", agent_role="worker", agent_type="Researcher"),
        authority=SimpleNamespace(token=lead_sched_token),
        raw=raw_frame,
    )

    class _LeadHeldView:
        def lookup_task(self, tid: str, *, refresh: bool = False) -> Any:
            if tid == "lead_sched_root_f1":
                return SimpleNamespace(
                    task_id="lead_sched_root_f1",
                    request_id="lead_sched_root_f1",
                    number=1,
                    holder="lead_1",
                    requester="scheduler",
                )
            return None

        def roster_agent(self, aid: str) -> Any:
            return SimpleNamespace(role="lead") if aid == "lead_1" else SimpleNamespace(role="worker")

    # 1. With team_view_tasks: lookup_task_id resolves to lead_sched_root_f1 (held by lead_1 != worker_1) -> REFUSED.
    with pytest.raises(DeliveryRefused) as exc1:
        await enforce_inbound_topology_on_gateway(
            verified=verified,  # type: ignore[arg-type]
            kind="person.notify",
            task_id=None,
            team_view_tasks=_LeadHeldView(),
            is_gateway_request=lambda _tid: False,
        )
    assert exc1.value.reason == "edge_not_allowed"

    # 2. Without team_view_tasks: root_task token with omitted task_id is STILL refused (never allowed via has_schedule_id).
    with pytest.raises(DeliveryRefused) as exc2:
        await enforce_inbound_topology_on_gateway(
            verified=verified,  # type: ignore[arg-type]
            kind="person.notify",
            task_id=None,
            team_view_tasks=None,
            is_gateway_request=lambda _tid: False,
        )
    assert exc2.value.reason == "edge_not_allowed"

    # 3. Interactive gateway request with omitted body.task_id is caught via lookup_task_id on is_gateway_request.
    with pytest.raises(DeliveryRefused) as exc3:
        await enforce_inbound_topology_on_gateway(
            verified=verified,  # type: ignore[arg-type]
            kind="person.notify",
            task_id=None,
            team_view_tasks=None,
            is_gateway_request=lambda tid: tid == "lead_sched_root_f1",
        )
    assert exc3.value.reason == "edge_not_allowed"

    # 4. C38: A genuinely taskless person.notify with a non-root_task token (e.g. command-bound)
    # is refused immediately (never deferred with DeferDelivery) even when team_view_tasks is cold.
    from dataclasses import replace as dc_replace

    cmd_token_verified = dc_replace(
        verified,
        authority=SimpleNamespace(  # type: ignore[arg-type]
            token=SimpleNamespace(
                schedule_id="sched_worker_f1",
                bound_to=SimpleNamespace(type="command", id="cmd_f1"),
            )
        ),
    )
    with pytest.raises(DeliveryRefused) as exc4:
        await enforce_inbound_topology_on_gateway(
            verified=cmd_token_verified,  # type: ignore[arg-type]
            kind="person.notify",
            task_id="sched_task_cmd_f1",
            team_view_tasks=_LeadHeldView(),  # cold for sched_task_cmd_f1 -> must refuse immediately, not DeferDelivery
            is_gateway_request=lambda _tid: False,
        )
    assert exc4.value.reason == "edge_not_allowed"

    with pytest.raises(DeliveryRefused) as exc5:
        await enforce_inbound_topology_on_gateway(
            verified=cmd_token_verified,  # type: ignore[arg-type]
            kind="person.notify",
            task_id=None,
            team_view_tasks=None,
            is_gateway_request=lambda _tid: False,
        )
    assert exc5.value.reason == "edge_not_allowed"


@pytest.mark.asyncio
async def test_c37_worker_outbound_claim_and_handback_to_verified_admitted_requester_without_roster_or_lead_provider(
    tmp_path: Path,
) -> None:
    """C37: A freshly started worker with no roster, no team_lead_id_provider, and no
    runtime_state_store still sends task.claimed, task.handback, task.result, and task.report
    upward to the verified issuer of an admitted task.request, while still failing closed on
    any unrelated target."""

    clock = _Clock()
    ids = _build_trust_identities(clock)
    storage = _sqlite_settings(tmp_path, "c37_worker.db")
    outbox_repo = Protocol1DurableOutboxRepository(storage)
    js = _CaptureJS()
    replay_ledger = Protocol1ReplayLedger(storage, receiver_scope=f"agent:{TEAM}:worker_1")
    outbox = Protocol1DurableOutbox(
        outbox_repo,
        js,
        owner_scope=f"host:{TEAM}:worker-host-1",
        identity_provider=lambda: ids["w1"],
        clock=clock,
        partitions=8,
    )

    async def _admit(_decoded: Any, admission: ReplayAdmission) -> ReplayStatus:
        return replay_ledger.record_standalone(admission)

    worker_bridge = AgentProtocol1WorkBridge(
        team_id=TEAM,
        agent_id="worker_1",
        agent_role="worker",
        outbox=outbox,
        replay_ledger=replay_ledger,
        identity_provider=lambda: ids["w1"],
        on_task_request=_admit,
        emit_claim_on_admit=True,
        # Intentionally NO team_view_reader, NO team_lead_id_provider, NO runtime_state_store!
        clock=clock,
    )

    # Lead sends a verified delegated task.request to worker_1.
    req_signed = sign_durable_frame(
        identity=ids["lead"],
        kind="task.request",
        team=TEAM,
        body={
            "task_id": "sub_c37_1",
            "target": {"kind": "agent", "id": "worker_1"},
            "work": {
                "origin": "delegation",
                "root_task_id": "root_c37_1",
                "parent_task_id": "root_c37_1",
                "reply_to": {"target": "agent", "id": "lead_1"},
                "topology": "hub_and_spoke",
            },
            "instructions": "Collect diagnostics",
        },
        audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "worker_1"},
        agent="lead_1",
        issued_at=clock.now,
    )
    req_verified = verify_frame(
        req_signed.frame_bytes,
        arrived_on=req_signed.subject,
        receiver=Receiver(INSTALLATION, TEAM, "agent", "worker_1", ids["w1"].runtime, agent_role="worker"),
        trust=ids["trust"],
        now=clock.now,
        replay=lambda _k: None,
        stored_at=clock.now,
        headers=req_signed.headers,
    )
    req_delivery = DurableDelivery(
        verified=req_verified,
        admission=ReplayAdmission.from_verified(f"agent:{TEAM}:worker_1", req_verified, now=clock.now),
        message=SimpleNamespace(data=req_signed.frame_bytes, subject=req_signed.subject, headers=req_signed.headers),
        stored_at=clock.now,
        arrived_on=req_signed.subject,
    )

    # 1. Admission emits task.claimed upward to lead_1 without needing roster/lead provider.
    assert await worker_bridge.handle_inbox_delivery(req_delivery) is ReplayStatus.NEW
    published_kinds = [json.loads(payload.decode("utf-8"))["kind"] for _subj, payload, _hdrs in js.published]
    assert "task.claimed" in published_kinds

    # 2. Subsequent task.report, task.handback, and task.result back to lead_1 all succeed as 'up'.
    await worker_bridge.send_task_report(
        recipient_agent_id="lead_1",
        worker_result_task=Task(
            task_id="rep_c37_1",
            parent_task_id="sub_c37_1",
            task_type=MessageMetaType.RESPONSE,
            problem_statement="Diagnostics report ready",
        ),
        source_task_id="sub_c37_1",
    )
    await worker_bridge.send_task_handback(
        task_id="sub_c37_1",
        disposition="not_started",
        reason="confirmation_timeout",
        reply_target="agent",
        reply_id="lead_1",
    )
    await worker_bridge.send_delegated_task_result(
        task=Task(
            task_id="sub_c37_1",
            parent_task_id="root_c37_1",
            task_type=MessageMetaType.RESPONSE,
            problem_statement="Collect diagnostics",
            answer="Diagnostics collected",
        ),
        requester_agent_id="lead_1",
        custody_version=1,
    )
    published_kinds = [json.loads(payload.decode("utf-8"))["kind"] for _subj, payload, _hdrs in js.published]
    assert {"task.claimed", "task.report", "task.handback", "task.result"} <= set(published_kinds)

    # 3. Sending task.claimed or task.handback for the same task to an UNRELATED agent still fails closed!
    with pytest.raises(TopologyEdgeNotAllowedError) as exc_other:
        await worker_bridge.send_task_claimed(
            task_id="sub_c37_1",
            reply_target="agent",
            reply_id="unverified_peer",
            parent_task_id="root_c37_1",
        )
    assert exc_other.value.edge == "unknown_target"


@pytest.mark.asyncio
async def test_f5_worker_outbound_fails_closed_and_f8_bridge_role_and_control_ordering(
    tmp_path: Path,
) -> None:
    """F5/F8: Worker outbound sends without a confirmed lead/requester fail closed ('unknown_target');
    _self_topology_role never infers 'lead' from a lead_host certificate; handle_control_delivery
    enforces Layer 3 before invoking a custom on_control_delivery callback."""

    from custom_agents.protocol1_routing import classify_outbound_publish

    clock = _Clock(NOW)
    ids = _build_trust_identities(clock)

    # F5: Worker sending task.result / task.question without thread record or roster entry fails closed.
    for kind, body in (
        ("task.result", {"task_id": "t_f5_1", "text": "done"}),
        ("task.question", {"task_id": "t_f5_1", "question_id": "q_f5_1", "text": "question"}),
    ):
        dec = classify_outbound_publish(
            team_id=TEAM,
            sender_agent_id="worker_1",
            sender_role="worker",
            kind=kind,
            body=body,
            audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "mystery_agent"},
            thread_store=None,
            team_view_reader=None,
            resolved_team_lead_id="lead_1",
        )
        assert dec.edge == "unknown_target", (kind, dec)

    # F8(a): Bridge with unset agent_role on a lead_host certificate fails closed to 'worker' (not 'lead').
    lead_cert_identity = ids["lead"]
    settings = _sqlite_settings(tmp_path, "f8_role.db")
    outbox = Protocol1DurableOutbox(
        repository=Protocol1DurableOutboxRepository(settings),
        js=_CaptureJS(),
        identity_provider=lambda: lead_cert_identity,
        owner_scope=f"agent:{TEAM}:worker_on_lead_host",
        clock=clock,
    )
    custom_called: list[str] = []

    async def _custom_control(_delivery: DurableDelivery) -> ReplayStatus:
        custom_called.append("called")
        return ReplayStatus.NEW

    bridge = AgentProtocol1WorkBridge(
        team_id=TEAM,
        agent_id="worker_on_lead_host",
        agent_role=None,
        outbox=outbox,
        replay_ledger=Protocol1ReplayLedger(settings, receiver_scope=f"agent:{TEAM}:worker_on_lead_host"),
        identity_provider=lambda: lead_cert_identity,
        on_task_request=AsyncMock(return_value=ReplayStatus.NEW),
        on_control_delivery=_custom_control,
        owns_outbox_drainer=False,
        clock=clock,
    )
    assert bridge._self_topology_role() == "worker"

    # F8(b): handle_control_delivery runs Layer 3 BEFORE calling _on_control_delivery.
    from tests.team_services_support import make_test_verified_frame

    ctrl_body = {
        "task_id": "sub_f8",
        "stop_id": "stop_f8",
        "reason": "sideways",
        "cascade_to_subtasks": True,
    }
    ctrl_verified = make_test_verified_frame(
        "task.stop",
        ctrl_body,
        frame=SimpleNamespace(
            kind="task.stop",
            message_id="msg_f8_ctrl",
            issuer=SimpleNamespace(kind="agent", id="worker_2", agent="worker_2", team=TEAM),
            audience=SimpleNamespace(installation=INSTALLATION, team=TEAM, target="agent", id="worker_on_lead_host"),
        ),
        session=SimpleNamespace(agent="worker_2", agent_role="worker", agent_type="Researcher"),
        raw={"kind": "task.stop", "team": TEAM, "body": ctrl_body},
    )
    ctrl_delivery = DurableDelivery(
        message=SimpleNamespace(),
        verified=ctrl_verified,  # type: ignore[arg-type]
        admission=SimpleNamespace(),  # type: ignore[arg-type]
        arrived_on="work.control.worker_on_lead_host",
        stored_at=clock.now,
    )
    with pytest.raises(DeliveryRefused) as ctrl_exc:
        await bridge.handle_control_delivery(ctrl_delivery)
    assert ctrl_exc.value.reason == "edge_not_allowed"
    assert custom_called == []




