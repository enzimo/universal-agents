"""Phase 4 Step 2 tests: single registry-driven router and 3-layer hub_and_spoke topology enforcement (11A.2, A2)."""

from __future__ import annotations

import ast
import asyncio
import json
import logging
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest

from access_control.authority_verifier import use_process_verifier
from custom_agents.agent_runtime_state import (
    AgentPendingWorkState,
    AgentProtocol1Collaborators,
    AgentTurnExecutionState,
)
from custom_agents.live_controls import _may_probe_task
from custom_agents.protocol1_routing import (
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
from custom_agents.protocol1_work import AgentProtocol1WorkBridge, send_agent_outbound
from custom_agents.runtime_state_store import RuntimeStateStore
from custom_agents.task_manager import TaskManager
from storage.thread_record_sql import (
    TaskThreadDelegationRow,
    TaskThreadQuestionRow,
    TaskThreadRecordRow,
)
from storage.thread_records import DEFAULT_THREAD_TOPOLOGY, ResolvedTarget, ThreadRecordStore
from storage.thread_record_sql import ThreadRecordChanges
from custom_agents.turn_action_outbox_runtime import _schedule_turn_action_recovery
from custom_messages.contracts.credentials_v1 import (
    SecureCredentialCollectionRequest,
    SecureCredentialFieldSpec,
    ToolSetupRequestV1,
)
from custom_messages.contracts.delivery_v1 import UserNotification
from custom_messages.contracts.envelope_v1 import MessageEnvelope
from custom_messages.contracts.routing_v1 import (
    GatewayContext,
    ManagerEscalationContext,
    MessageHeader,
    MessageMeta,
)
from custom_messages.contracts.runtime_snapshot_v3 import (
    PlanStepTaskLink,
    RecoveryTaskLink,
    RuntimeSnapshotV3,
)
from custom_messages.contracts.task_v1 import Task, TaskAnswer, TaskQuery
from custom_messages.enums import MessageMetaType, ProgressState
from custom_messages.wire.encoding import format_timestamp
from custom_messages.wire.frame import Receiver, VerifiedFrame, sign_frame, verify_frame
from custom_messages.wire.kinds import PROTOCOL
from custom_messages.wire.topology import DOWN, NOT_CHECKED, edge_allowed
from custom_messages.wire.trust import sign_state
from custom_tools.providers.communication import notify_user
from custom_tools.runtime_context import _agent_ctx, set_agent_ref, task_work
from custom_transport.protocol1.authority_tokens import root_task_token
from custom_transport.protocol1.live import build_frame, request_subject
from protocol1_durable.durable_outbox import Protocol1DurableOutbox, sign_durable_frame
from storage.protocol1_durable_types import DeferDelivery, DeliveryRefused, DurableDelivery
from runtime_settings.instance_config import GatewayInstanceConfig
from storage.config import StorageSettings, resolve_storage_settings
from storage.protocol1_durable_repository import Protocol1DurableOutboxRepository
from storage.protocol1_replay_ledger import (
    Protocol1ReplayLedger,
    ReplayAdmission,
    ReplayStatus,
)
from tests import message_contract_support as fixtures
from tests.broker_access_support import (
    broker_authority_verifier,
    signed_scheduler_token,
)
from tests.protocol1_receiver_support import INSTALLATION, TEAM, example_identity
from ua_kernel.storage_backends import STORAGE_BACKEND_SQLITE

NOW = fixtures.NOW
ALICE_PERSON = "p-alice11111111111111111"
ALICE_REF = "dr_alice_0123456789abcdef"
SCHED_REF = "dr_sched_0123456789abcdef"
EDGE_WEB_AUD = {"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "web"}


def _agent_aud(agent_id: str, *, team: str = TEAM) -> dict[str, str]:
    return {"installation": INSTALLATION, "team": team, "target": "agent", "id": agent_id}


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


class _FakeTeamView:
    """Shared lightweight TeamViewReader stand-in for roster and task lookups."""

    def __init__(
        self,
        *,
        roster: dict[str, str] | None = None,
        tasks: dict[str, Any] | None = None,
        cold_roster: bool = False,
        refresh_roster: dict[str, str] | None = None,
    ) -> None:
        self._roster = {
            aid: SimpleNamespace(agent_id=aid, role=role)
            for aid, role in (roster or {"lead_1": "lead", "worker_1": "worker", "worker_2": "worker"}).items()
        }
        self._tasks = dict(tasks or {})
        self._cold_roster = cold_roster
        self._refresh_roster = {
            aid: SimpleNamespace(agent_id=aid, role=role) for aid, role in (refresh_roster or {}).items()
        }
        self.roster_refreshes: list[tuple[str, bool]] = []
        self.task_refreshes: list[str] = []

    def roster_agent(self, agent_id: str) -> Any:
        return None if self._cold_roster else self._roster.get(agent_id)

    async def lookup_roster_agent(self, agent_id: str, *, refresh: bool = False) -> Any:
        self.roster_refreshes.append((agent_id, refresh))
        if self._cold_roster:
            return self._refresh_roster.get(agent_id) if refresh else None
        return self._roster.get(agent_id)

    async def lookup_task(self, task_id: str, *, refresh: bool = False) -> Any:
        if refresh:
            self.task_refreshes.append(task_id)
        return self._tasks.get(task_id)


class _SnapshotTeamView(_FakeTeamView):
    def snapshot(self) -> Any:
        return SimpleNamespace(roster=dict(self._roster))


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


def _verify_signed(trust: Any, signed: Any, *, receiver: Receiver, now: datetime) -> VerifiedFrame:
    return verify_frame(
        signed.frame_bytes,
        arrived_on=signed.subject,
        receiver=receiver,
        trust=trust,
        now=now,
        replay=lambda _k: None,
    )


def _make_delivery(
    trust: Any,
    signed: Any,
    *,
    receiver: Receiver,
    receiver_scope: str,
    now: datetime,
) -> DurableDelivery:
    verified = _verify_signed(trust, signed, receiver=receiver, now=now)
    return DurableDelivery(
        verified=verified,
        admission=ReplayAdmission.from_verified(receiver_scope, verified, now=now),
        message=None,
        stored_at=now,
        arrived_on=signed.subject,
    )


def _spoof_worker_sender(delivery: DurableDelivery, *, agent_id: str = "worker_2") -> DurableDelivery:
    assert delivery.verified.certificate is not None
    spoofed = replace(
        delivery.verified,
        frame=delivery.verified.frame.model_copy(
            update={"issuer": delivery.verified.frame.issuer.model_copy(update={"agent": agent_id})}
        ),
        certificate=replace(delivery.verified.certificate, roles=frozenset({"worker_host"})),
        session=replace(delivery.verified.session, agent=agent_id, agent_role="worker")
        if delivery.verified.session
        else None,
    )
    return replace(delivery, verified=spoofed)


def _fake_verified(
    kind: str,
    *,
    sender: str,
    sender_role: str,
    target: str,
    audience_id: str,
    raw: dict[str, Any],
    agent_type: str = "Researcher",
    authority: Any = None,
    message_id: str | None = None,
) -> Any:
    from tests.team_services_support import make_test_verified_frame

    frame_kwargs: dict[str, Any] = {
        "kind": kind,
        "issuer": SimpleNamespace(kind="agent", id=sender, agent=sender, team=TEAM),
        "audience": SimpleNamespace(installation=INSTALLATION, team=TEAM, target=target, id=audience_id),
    }
    if message_id is not None:
        frame_kwargs["message_id"] = message_id
    body_dict = raw.get("body") if isinstance(raw.get("body"), dict) else {}
    return make_test_verified_frame(
        kind,
        body_dict,
        frame=SimpleNamespace(**frame_kwargs),
        session=SimpleNamespace(agent=sender, agent_role=sender_role, agent_type=agent_type),
        authority=authority,
        raw=raw,
        strict=False,
    )


def _make_bridge(
    tmp_path: Path,
    *,
    name: str,
    agent_id: str,
    agent_role: str | None,
    identity: Any,
    clock: _Clock,
    js: _CaptureJS | None = None,
    runtime_state_store: RuntimeStateStore | None = None,
    team_view_reader: Any = None,
    task_info_lookup: Any = None,
    on_task_request: Any = None,
    on_control_delivery: Any = None,
    emit_claim_on_admit: bool = False,
    owner_scope: str | None = None,
    partitions: int | None = None,
) -> tuple[AgentProtocol1WorkBridge, _CaptureJS, Protocol1DurableOutboxRepository]:
    settings = _sqlite_settings(tmp_path, name)
    outbox_repo = Protocol1DurableOutboxRepository(settings)
    capture = js or _CaptureJS()
    outbox_kw: dict[str, Any] = {
        "repository": outbox_repo,
        "js": capture,
        "identity_provider": lambda: identity,
        "owner_scope": owner_scope or f"agent:{TEAM}:{agent_id}",
        "clock": clock,
    }
    if partitions is not None:
        outbox_kw["partitions"] = partitions
    outbox = Protocol1DurableOutbox(**outbox_kw)
    replay_ledger = Protocol1ReplayLedger(settings, receiver_scope=f"agent:{TEAM}:{agent_id}")
    bridge_kw: dict[str, Any] = {
        "team_id": TEAM,
        "agent_id": agent_id,
        "agent_role": agent_role,
        "outbox": outbox,
        "replay_ledger": replay_ledger,
        "identity_provider": lambda: identity,
        "on_task_request": on_task_request or AsyncMock(return_value=ReplayStatus.NEW),
        "on_task_answer": AsyncMock(return_value=ReplayStatus.NEW),
        "on_task_result": AsyncMock(return_value=ReplayStatus.NEW),
        "on_task_question": AsyncMock(return_value=ReplayStatus.NEW),
        "on_task_stop": AsyncMock(return_value=ReplayStatus.NEW),
        "on_task_steer": AsyncMock(return_value=ReplayStatus.NEW),
        "runtime_state_store": runtime_state_store,
        "team_view_reader": team_view_reader,
        "task_info_lookup": task_info_lookup,
        "owns_outbox_drainer": False,
        "emit_claim_on_admit": emit_claim_on_admit,
        "clock": clock,
    }
    if on_control_delivery is not None:
        bridge_kw["on_control_delivery"] = on_control_delivery
    return AgentProtocol1WorkBridge(**bridge_kw), capture, outbox_repo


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
    person_delivery_ref: str | None = ALICE_REF,
) -> None:
    now_iso = format_timestamp(NOW)
    row = TaskThreadRecordRow(
        team_id=TEAM,
        owner_agent_id=owner_agent_id,
        task_id=task_id,
        requester_target=requester_target,
        requester_id=requester_id,
        requester_role=requester_role,
        person_ref=ALICE_PERSON,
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


def _seed_lead_delegation_and_question(
    store: RuntimeStateStore,
    *,
    root_task_id: str,
    child_task_id: str,
    question_id: str,
    expect_existing: bool,
) -> None:
    now_iso = format_timestamp(NOW)
    store.save_task_runtime(
        owner_agent_id="lead_1",
        owner_agent_name="lead_1",
        team_id=TEAM,
        owner_named_agent_type="TeamArchitect",
        runtime_state_json=RuntimeSnapshotV3(schema_version=3).model_dump_json(),
        expect_existing=expect_existing,
        thread_changes=ThreadRecordChanges(
            upsert_delegations=(
                TaskThreadDelegationRow(
                    team_id=TEAM,
                    owner_agent_id="lead_1",
                    parent_task_id=root_task_id,
                    child_task_id=child_task_id,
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
                    question_id=question_id,
                    task_id=root_task_id,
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


async def _assert_refused(coro: Any, *, reason: str = "edge_not_allowed") -> DeliveryRefused:
    with pytest.raises(DeliveryRefused) as exc_info:
        await coro
    assert exc_info.value.reason == reason
    return exc_info.value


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

    for role, topo in (("lead", "hub_and_spoke"), ("worker", "hub_and_spoke"), ("worker", "all_peers")):
        para = render_topology_contact_paragraph(role, topology=topo)
        assert topo in para and texts[topo][role] in para

    caplog.set_level(logging.WARNING)
    fallback_para = render_topology_contact_paragraph("worker", topology="unknown_mesh")
    assert "hub_and_spoke" in fallback_para
    assert any("unknown_topology_fallback_to_hub_and_spoke" in rec.message for rec in caplog.records)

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
    )
    _seed_lead_delegation_and_question(
        store, root_task_id="root_1", child_task_id="child_1", question_id="q_1", expect_existing=False
    )
    rec = ThreadRecordStore(store, team_id=TEAM, owner_agent_id="lead_1").get("root_1")
    assert rec is not None

    assert resolve_rule_target("access.request") == ResolvedTarget(target="team_services", target_id="team_services")
    for kind in ("person.notify", "task.result"):
        assert resolve_rule_target(kind, thread_record=rec) == ResolvedTarget(
            target="edge", target_id="web", delivery_ref=ALICE_REF
        )
    assert resolve_rule_target("task.stop", thread_record=rec, child_task_id="child_1") == ResolvedTarget(
        target="agent", target_id="worker_1"
    )
    assert resolve_rule_target("task.answer", thread_record=rec, question_id="q_1") == ResolvedTarget(
        target="agent", target_id="worker_1"
    )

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
    allowed_methods = {"_enqueue_and_publish_checked", "_publish_or_enqueue_idempotent_checked"}
    direct_calls: list[tuple[str, int, str]] = []

    class _Visitor(ast.NodeVisitor):
        def __init__(self) -> None:
            self.fn_stack: list[str] = []

        def _visit_fn(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
            self.fn_stack.append(node.name)
            self.generic_visit(node)
            self.fn_stack.pop()

        visit_FunctionDef = _visit_fn
        visit_AsyncFunctionDef = _visit_fn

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
        ids["gw"], team=TEAM, person_ref=ALICE_PERSON, root_task_id="root_1", request_id="req_1", issued=clock.now
    )
    sched_auth = root_task_token(
        ids["sched"],
        team=TEAM,
        person_ref=ALICE_PERSON,
        root_task_id="sched_task_1",
        request_id="req_sched_1",
        schedule_id="sched_daily_1",
        issued=clock.now,
    )

    worker_store = RuntimeStateStore(storage_settings=_sqlite_settings(tmp_path, "worker_state.db"))
    for tid, root_id, parent_id, origin, req_tgt, req_id in (
        ("sub_1", "root_1", "root_1", "delegation", "agent", "lead_1"),
        ("sched_task_1", "sched_task_1", None, "schedule_run", "edge", "web"),
        ("sys_task_1", "sys_task_1", None, "system_work", "edge", "web"),
    ):
        _seed_thread_record(
            worker_store,
            owner_agent_id="worker_1",
            task_id=tid,
            root_task_id=root_id,
            parent_task_id=parent_id,
            origin=origin,
            requester_target=req_tgt,
            requester_id=req_id,
        )

    roster_reader = _FakeTeamView()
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
    sideways_req = Task(
        task_id="sub_sideways",
        parent_task_id="sub_1",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Do this for me",
    )

    # Disallowed worker edges: worker -> person on delegated work (5 kinds) and worker -> worker sideways (5 kinds).
    # Use callables (not pre-built coroutines) so a failure names the exact leaking case without unawaited coroutines.
    disallowed_calls: tuple[tuple[str, Any], ...] = (
        (
            "worker->person task.result",
            lambda: worker_bridge.send_task_result(task=delegated_task, reply_edge="web", delivery_ref=ALICE_REF),
        ),
        (
            "worker->person person.notify",
            lambda: worker_bridge.send_person_notify(
                notification=UserNotification(text="Direct ping from delegated worker", source_task_id="sub_1"),
                reply_edge="web",
                delivery_ref=ALICE_REF,
                authority=auth,
            ),
        ),
        (
            "worker->person task.question",
            lambda: worker_bridge.send_task_question(
                query=TaskQuery(
                    task_query_id="q_person_1",
                    parent_task_id="sub_1",
                    query_type=MessageMetaType.REQUEST,
                    message="Need person input",
                ),
                reply_edge="web",
                delivery_ref=ALICE_REF,
                task_id="sub_1",
            ),
        ),
        (
            "worker->person credential.form.request",
            lambda: worker_bridge.send_credential_form_request(
                request=SecureCredentialCollectionRequest(
                    credential_request_id="form_1",
                    parent_task_id="sub_1",
                    service_name="Acme",
                    credential_key="acme.key",
                    purpose="API token",
                    fields=[SecureCredentialFieldSpec(name="token", label="Token", kind="secret")],
                ),
                reply_edge="web",
                delivery_ref=ALICE_REF,
                authority=auth,
                task_id="sub_1",
            ),
        ),
        (
            "worker->person tool.setup.request",
            lambda: worker_bridge.send_tool_setup_request(
                request=ToolSetupRequestV1(
                    setup_request_id="setup_1",
                    parent_task_id="sub_1",
                    tool_id="github",
                    kind="sign_in",
                    owner="person",
                    reason="Sign in to GitHub",
                ),
                reply_edge="web",
                delivery_ref=ALICE_REF,
                authority=auth,
                task_id="sub_1",
            ),
        ),
        (
            "worker->worker task.request (sideways)",
            lambda: worker_bridge.send_delegated_task_request(
                task=sideways_req,
                target_kind="agent",
                target_id="worker_2",
                root_task_id="root_1",
                origin="delegation",
                reply_target="agent",
                reply_id="worker_1",
                authority=auth,
            ),
        ),
        (
            "worker->worker task.answer (sideways)",
            lambda: worker_bridge.send_task_answer(
                recipient_agent_id="worker_2",
                question_id="q_sideways",
                task_id="sub_1",
                text="Sideways answer",
                authority=auth,
            ),
        ),
        (
            "worker->worker task.question (sideways)",
            lambda: worker_bridge.send_agent_task_question(
                recipient_agent_id="worker_2",
                query=TaskQuery(
                    task_query_id="q_sideways_2",
                    parent_task_id="sub_1",
                    query_type=MessageMetaType.REQUEST,
                    message="Sideways question",
                ),
                task_id="sub_1",
            ),
        ),
        (
            "worker->worker task.steer (sideways)",
            lambda: worker_bridge.send_task_steer(
                holder_agent_id="worker_2", task_id="sub_1", steer_id="st_sideways", action_type="hold"
            ),
        ),
        (
            "worker->worker task.stop (sideways)",
            lambda: worker_bridge.send_task_stop(
                holder_agent_id="worker_2", task_id="sub_1", stop_id="stop_sideways"
            ),
        ),
    )
    for case_name, call in disallowed_calls:
        try:
            await call()
        except TopologyEdgeNotAllowedError:
            pass
        else:
            pytest.fail(f"Expected TopologyEdgeNotAllowedError for disallowed edge: {case_name}")

    # Disallowed worker -> outside (edge task.request and cross-team task.request).
    for case_name, body, aud in (
        ("worker->edge task.request", {"task_id": "out_1"}, EDGE_WEB_AUD),
        ("worker->other-team task.request", {"task_id": "out_2"}, _agent_aud("lead_other", team="other-team")),
    ):
        try:
            worker_bridge._enforce_outbound_before_publish(
                kind="task.request", body=body, audience=aud, agent="worker_1"
            )
        except TopologyEdgeNotAllowedError:
            pass
        else:
            pytest.fail(f"Expected TopologyEdgeNotAllowedError for disallowed edge: {case_name}")

    # Zero frames leaked to the outbox or NATS across all 12 refused calls.
    assert worker_js.published == []
    assert worker_outbox_repo.count_pending(owner_scope=f"agent:{TEAM}:worker_1") == 0

    # Allowed worker edges: up to lead, direct schedule_run/system_work -> person, access.request -> team_services.
    await worker_bridge.send_delegated_task_result(
        task=delegated_task, requester_agent_id="lead_1", custody_version=1, authority=auth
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
    sched_res = Task(
        task_id="sched_task_1",
        task_type=MessageMetaType.RESPONSE,
        problem_statement="Daily report",
        task_state=[(ProgressState.COMPLETED, format_timestamp(clock.now))],
        answer=TaskAnswer(answer="Scheduled summary"),
    )
    await worker_bridge.send_task_result(task=sched_res, reply_edge="web", delivery_ref=ALICE_REF)
    await worker_bridge.send_person_notify(
        notification=UserNotification(text="Direct schedule_run notification", source_task_id="sched_task_1"),
        reply_edge="web",
        delivery_ref=ALICE_REF,
        authority=sched_auth,
    )
    await worker_bridge.send_person_notify(
        notification=UserNotification(text="Direct system_work notification", source_task_id="sys_task_1"),
        reply_edge="web",
        delivery_ref=ALICE_REF,
    )
    worker_bridge._enforce_outbound_before_publish(
        kind="access.request",
        body={"request_id": "ar_1", "task_id": "sub_1"},
        audience={"installation": INSTALLATION, "team": TEAM, "target": "team_services", "id": "team_services"},
        agent="worker_1",
    )
    worker_primary_kinds = [
        hdrs.get("UA-Kind") for subj, _raw, hdrs in worker_js.published if not subj.endswith(".work.team")
    ]
    assert worker_primary_kinds == ["task.result", "task.question", "task.result", "person.notify", "person.notify"]

    # Allowed lead edges: down to worker and person.notify to person.
    await lead_bridge.send_delegated_task_request(
        task=Task(
            task_id="sub_2", parent_task_id="root_1", task_type=MessageMetaType.REQUEST, problem_statement="Research"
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
        notification=UserNotification(text="Lead update to person", source_task_id="root_1"),
        reply_edge="web",
        delivery_ref=ALICE_REF,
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

    meta = MessageMeta(
        conversation_id="conv_alice",
        gateway_context=GatewayContext(
            delivery_ref=ALICE_REF, canonical_user_id="usr_alice", delivery_mode="interactive"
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
        protocol1=AgentProtocol1Collaborators(work_bridge=worker_bridge),
        _protocol1_default_edge="web",
        turn_execution=AgentTurnExecutionState(runtime_loop=asyncio.get_running_loop()),
        should_exit=asyncio.Event(),
        pending_work=AgentPendingWorkState(owned_tasks=set()),
        logger=logging.getLogger("test.c05.worker"),
        test_task_id="sub_c05",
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
        ids["gw"], team=TEAM, person_ref=ALICE_PERSON, root_task_id="root_l3", request_id="req_l3", issued=clock.now
    )
    w1_bridge, _, _ = _make_bridge(
        tmp_path, name="l3_w1.db", agent_id="worker_1", agent_role="worker", identity=ids["w1"], clock=clock
    )
    lead_bridge, _, _ = _make_bridge(
        tmp_path, name="l3_lead.db", agent_id="lead_1", agent_role="lead", identity=ids["lead"], clock=clock
    )
    w1_receiver = Receiver(INSTALLATION, TEAM, "agent", "worker_1", ids["w1"].runtime)
    lead_receiver = Receiver(INSTALLATION, TEAM, "agent", "lead_1", ids["lead"].runtime)

    def _work_body(task_id: str, instructions: str) -> dict[str, Any]:
        return {
            "task_id": task_id,
            "instructions": instructions,
            "work": {
                "parent_task_id": "root_l3",
                "root_task_id": "root_l3",
                "origin": "delegation",
                "topology": DEFAULT_THREAD_TOPOLOGY,
                "reply_to": {"target": "agent", "id": "worker_2"},
            },
        }

    # Layer 3 defense-in-depth refuses spoofed worker_2 -> worker_1 task.request/task.stop
    # and worker_2 -> lead_1 task.request with edge_not_allowed even on synthetic verified frames.
    for signed, receiver, scope, handler in (
        (
            sign_durable_frame(
                identity=ids["lead"],
                kind="task.request",
                team=TEAM,
                body=_work_body("forged_sideways_req", "Forged sideways delegation"),
                audience=_agent_aud("worker_1"),
                agent="lead_1",
                authority=auth,
                issued_at=clock.now,
            ),
            w1_receiver,
            "agent:w1",
            w1_bridge.handle_inbox_delivery,
        ),
        (
            sign_durable_frame(
                identity=ids["lead"],
                kind="task.stop",
                team=TEAM,
                body={"stop_id": "stop_forged", "task_id": "sub_1", "reason": "cancel", "cascade_to_subtasks": True},
                audience=_agent_aud("worker_1"),
                agent="lead_1",
                authority=auth,
                issued_at=clock.now,
            ),
            w1_receiver,
            "agent:w1",
            w1_bridge.handle_control_delivery,
        ),
        (
            sign_durable_frame(
                identity=ids["lead"],
                kind="task.request",
                team=TEAM,
                body=_work_body("forged_w_to_lead", "Worker commanding lead"),
                audience=_agent_aud("lead_1"),
                agent="lead_1",
                authority=auth,
                issued_at=clock.now,
            ),
            lead_receiver,
            "agent:lead_1",
            lead_bridge.handle_inbox_delivery,
        ),
    ):
        deliv = _make_delivery(ids["trust"], signed, receiver=receiver, receiver_scope=scope, now=clock.now)
        await _assert_refused(handler(_spoof_worker_sender(deliv)))

    # Forged worker_2 -> worker_1 task.question (real verified worker_host frame).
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
        audience=_agent_aud("worker_1"),
        agent="worker_2",
        issued_at=clock.now,
    )
    await _assert_refused(
        w1_bridge.handle_inbox_delivery(
            _make_delivery(ids["trust"], forged_q, receiver=w1_receiver, receiver_scope="agent:w1", now=clock.now)
        )
    )

    # Cold-cache TeamViewReader refresh (C02): missing session + cold roster refreshes once and allows worker -> lead.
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
        audience=_agent_aud("lead_1"),
        agent="worker_2",
        issued_at=clock.now,
    )
    no_session_q = replace(_verify_signed(ids["trust"], valid_w_q, receiver=lead_receiver, now=clock.now), session=None)
    cold_reader = _FakeTeamView(cold_roster=True, refresh_roster={"worker_2": "worker"})
    decision = await enforce_inbound_topology_on_agent(
        verified=no_session_q,
        kind="task.question",
        receiver_agent_id="lead_1",
        receiver_role="lead",
        team_view_reader=cold_reader,
    )
    assert decision is not None and decision.edge == "up" and decision.sender_role == "worker"
    assert cold_reader.roster_refreshes == [("worker_2", True)]

    # Missing verified sender role (no session + unavailable roster) -> DeferDelivery, NEVER terminal edge_not_allowed.
    with pytest.raises(DeferDelivery):
        await enforce_inbound_topology_on_agent(
            verified=no_session_q,
            kind="task.question",
            receiver_agent_id="lead_1",
            receiver_role="lead",
            team_view_reader=_FakeTeamView(cold_roster=True),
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
        person_ref=ALICE_PERSON,
        root_task_id="sched_gw_1",
        request_id="req_sched_gw_1",
        schedule_id="sched_morning",
        issued=clock.now,
    )
    tv = _SnapshotTeamView(
        roster={"lead_1": "lead", "worker_1": "worker"},
        tasks={
            "sub_gw_1": SimpleNamespace(
                task_id="sub_gw_1", request_id="root_gw_1", holder="worker_1", requester="lead_1"
            ),
            "sched_gw_1": SimpleNamespace(
                task_id="sched_gw_1", request_id="sched_gw_1", holder="worker_1", requester="scheduler"
            ),
        },
    )

    def _w1_edge_frame(kind: str, body: dict[str, Any], *, authority: Any = None) -> VerifiedFrame:
        signed = sign_durable_frame(
            identity=ids["w1"],
            kind=kind,
            team=TEAM,
            body=body,
            audience=EDGE_WEB_AUD,
            agent="worker_1",
            authority=authority,
            issued_at=clock.now,
        )
        return _verify_signed(ids["trust"], signed, receiver=gw_receiver, now=clock.now)

    def _result_body(task_id: str, delivery_ref: str, text: str) -> dict[str, Any]:
        return {
            "task_id": task_id,
            "sequence": 1,
            "delivery_ref": delivery_ref,
            "outcome": {"state": "completed", "custody_token": 1, "answer": {"form": "text", "text": text}},
        }

    def _check_gw(verified: VerifiedFrame, kind: str, task_id: str) -> Any:
        return enforce_inbound_topology_on_gateway(
            verified=verified,
            kind=kind,
            task_id=task_id,
            team_view_tasks=tv,
            is_registered_scheduled_target=lambda ref, _c: ref == SCHED_REF,
        )

    # 1. Delegated worker task.result -> edge_not_allowed.
    await _assert_refused(
        _check_gw(
            _w1_edge_frame("task.result", _result_body("sub_gw_1", ALICE_REF, "Hijack")), "task.result", "sub_gw_1"
        )
    )

    # 2. Direct schedule_run worker task.result and person.notify -> ALLOWED (given_by_person=True, C04).
    dec_res = await _check_gw(
        _w1_edge_frame("task.result", _result_body("sched_gw_1", SCHED_REF, "Digest")), "task.result", "sched_gw_1"
    )
    assert dec_res is not None and dec_res.given_by_person is True

    sched_notify = _w1_edge_frame(
        "person.notify",
        {
            "notice_id": "n_sched_1",
            "task_id": "sched_gw_1",
            "recipient": {"type": "person", "delivery_ref": SCHED_REF},
            "text": "Morning digest ready",
            "urgency": "normal",
            "reason": {"source": "agent", "note": "schedule"},
        },
        authority=auth_sched,
    )
    dec_notify = await _check_gw(sched_notify, "person.notify", "sched_gw_1")
    assert dec_notify is not None and dec_notify.given_by_person is True

    # 3. Worker administrator broadcast is refused EVEN with schedule authority.
    sched_admin = _w1_edge_frame(
        "person.notify",
        {
            "notice_id": "n_sched_admin",
            "task_id": "sched_gw_1",
            "recipient": {"type": "administrators"},
            "text": "Fake admin alert",
            "urgency": "urgent",
            "reason": {"source": "code", "code": "messages_set_aside"},
        },
        authority=auth_sched,
    )
    await _assert_refused(_check_gw(sched_admin, "person.notify", "sched_gw_1"))

    # 4. Fast schedule run whose UA1_TEAM_VIEW task entry is still cold -> DeferDelivery, NEVER terminal refusal (C02).
    with pytest.raises(DeferDelivery):
        await _check_gw(
            _w1_edge_frame("task.result", _result_body("sched_cold_1", SCHED_REF, "Fast!")),
            "task.result",
            "sched_cold_1",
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
        audience = _agent_aud("worker_1")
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
        logger=logging.getLogger("test.topology.probe"),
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
        protocol1=AgentProtocol1Collaborators(work_bridge=None),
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

    clock = _Clock(NOW)
    ids = _build_trust_identities(clock)
    worker_store = RuntimeStateStore(storage_settings=_sqlite_settings(tmp_path, "c20_worker.db"))
    for tid, origin in (("sched_c20", "schedule_run"), ("sys_c20", "system_work")):
        _seed_thread_record(
            worker_store,
            owner_agent_id="worker_1",
            task_id=tid,
            root_task_id=tid,
            parent_task_id=None,
            origin=origin,
            requester_target="edge",
            requester_id="web",
            requester_role="scheduler",
        )

    worker_bridge, worker_js, _ = _make_bridge(
        tmp_path,
        name="c20_bridge.db",
        agent_id="worker_1",
        agent_role="worker",
        identity=ids["w1"],
        clock=clock,
        runtime_state_store=worker_store,
        team_view_reader=_SnapshotTeamView(),
    )
    worker_agent = SimpleNamespace(
        id="worker_1",
        team_id=TEAM,
        is_team_lead=False,
        named_agent_type="Researcher",
        named_agent_type_queue_map={"TeamArchitect": f"{TEAM}_TeamArchitect"},
        known_agents=SimpleNamespace(
            agent_map={"lead_1": SimpleNamespace(is_team_lead=True, named_agent_type="TeamArchitect")}
        ),
        protocol1=AgentProtocol1Collaborators(work_bridge=worker_bridge),
        team_comms=None,
        task_manager=SimpleNamespace(get_task_info=lambda _tid: None),
    )

    lead_route = f"{TEAM}_TeamArchitect"
    for source_task_id, esc_prefix in (("sched_c20", "sched"), ("sys_c20", "sys")):
        for task_prefix, esc_type, stmt in (
            ("rep", "worker_result", f"Maintenance report for {source_task_id}"),
            ("esc", "needs_user_input", f"Need user decision for {source_task_id}"),
        ):
            await send_agent_outbound(
                worker_agent,
                routing_key=lead_route,
                message=MessageEnvelope(
                    msg_header=MessageHeader(from_agent_id="worker_1", to_routing_path=lead_route, team_id=TEAM),
                    msg_content=Task(
                        task_id=f"{task_prefix}_{esc_prefix}_1",
                        parent_task_id=source_task_id,
                        task_type=MessageMetaType.REQUEST,
                        problem_statement=stmt,
                    ),
                    msg_meta=MessageMeta(
                        manager_escalation=ManagerEscalationContext(
                            escalation_type=esc_type,
                            source_task_id=source_task_id,
                            source_agent_id="worker_1",
                        )
                    ),
                ),
            )

    assert [hdrs.get("UA-Kind") for _s, _b, hdrs in worker_js.published] == [
        "task.report",
        "task.question",
        "task.report",
        "task.question",
    ]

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
    _seed_lead_delegation_and_question(
        store, root_task_id="root_c22", child_task_id="child_c22", question_id="q_c22", expect_existing=True
    )

    ts = ThreadRecordStore(store, team_id=TEAM, owner_agent_id="lead_1")
    ctx_root = ts.get_routing_context(task_id="root_c22", question_id="q_c22")
    assert ctx_root.record is not None and ctx_root.record.task_id == "root_c22"
    assert ctx_root.question is not None and ctx_root.question.question_id == "q_c22"
    assert ctx_root.parent_topology is None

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

    clock = _Clock(NOW)
    ids = _build_trust_identities(clock)
    lead_store = RuntimeStateStore(storage_settings=_sqlite_settings(tmp_path, "c28_lead.db"))
    worker_store = RuntimeStateStore(storage_settings=_sqlite_settings(tmp_path, "c28_worker.db"))
    for store, owner, req_id, req_role in (
        (lead_store, "lead_1", "worker_1", "worker"),
        (worker_store, "worker_1", "lead_1", "lead"),
    ):
        _seed_thread_record(
            store,
            owner_agent_id=owner,
            task_id="esc_c28",
            root_task_id="esc_c28",
            origin="escalation",
            requester_target="agent",
            requester_id=req_id,
            requester_role=req_role,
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

    worker_aud = _agent_aud("worker_1")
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
        decision = classify_outbound_publish(
            team_id=TEAM,
            sender_agent_id="lead_1",
            sender_role="lead",
            kind=kind,
            body=body,
            audience=worker_aud,
            thread_store=lead_thread_store,
            team_view_reader=None,
        )
        assert decision.edge == "down", (kind, decision)
        lead_bridge._enforce_outbound_before_publish(kind=kind, body=body, audience=worker_aud, agent="lead_1")
        fake_verified = _fake_verified(
            kind,
            sender="lead_1",
            sender_role="lead",
            agent_type="TeamArchitect",
            target="agent",
            audience_id="worker_1",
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

    unknown_audience = _agent_aud("ghost_99")
    unknown_body = {"task_id": "mystery_task_99", "text": "Reply"}
    unknown_decision = classify_outbound_publish(
        team_id=TEAM,
        sender_agent_id="lead_1",
        sender_role="lead",
        kind="task.result",
        body=unknown_body,
        audience=unknown_audience,
        thread_store=lead_thread_store,
        team_view_reader=None,
    )
    assert unknown_decision.edge == "unknown_target"
    with pytest.raises(TopologyEdgeNotAllowedError) as exc_info:
        lead_bridge._enforce_outbound_before_publish(
            kind="task.result", body=unknown_body, audience=unknown_audience, agent="lead_1"
        )
    assert exc_info.value.edge == "unknown_target"
    assert lead_js.published == []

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
    fake_tm = SimpleNamespace(operations_runtime=_Ops(), append_history_entry=lambda tid, summary, **kw: history_entries.append((tid, summary, kw)), runtime_operations_coordinator=SimpleNamespace(get_turn_action_record=lambda aid: action_record if aid == "act_c28_topo" else None, block_turn_actions_after=lambda batch_id, idx, reason="": None, mark_turn_action_record=lambda aid, **kw: marked_records.append((aid, kw)), mark_turn_action_batch_status=lambda bid, status, **kw: marked_batches.append((bid, status))))
    fake_agent = SimpleNamespace(
        id="lead_1",
        name="TeamLead",
        team_id=TEAM,
        task_manager=fake_tm,
        logger=logging.getLogger("test.c28.outbox"),
        _turn_action_outbox_int=lambda _k, default: default,
    )
    with pytest.raises(TopologyEdgeNotAllowedError):
        await _schedule_turn_action_recovery(
            fake_agent, batch_id="batch_c28_topo", action_id="act_c28_topo", exc=exc_info.value
        )
    assert any(
        kw.get("status") == "failed_terminal" and kw.get("recoverability") == "terminal" for _, kw in marked_records
    )
    assert not any(kw.get("status") == "retry_scheduled" for _, kw in marked_records)
    assert ("batch_c28_topo", "failed") in marked_batches
    assert any(tid == "mystery_task_99" and "refused for good" in summary for tid, summary, _ in history_entries)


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

    await worker_bridge.send_person_notify(
        notification=UserNotification(
            text="A scheduled run fired while this scheduled task was already running.",
            source_task_id="sched_coalesced_c30",
            reason="status_update",
        ),
        reply_edge="web",
        delivery_ref=ALICE_REF,
        schedule_run={"schedule_id": "sched_job_1", "fired_at": format_timestamp(NOW)},
    )
    assert len(worker_js.published) == 1
    assert worker_js.published[0][2].get("UA-Kind") == "person.notify"

    root_sched_auth = {"schedule_id": "sched_job_1", "bound_to": {"type": "root_task", "id": "sched_root_exact"}}
    refused_cases: tuple[tuple[str | None, str, dict[str, Any]], ...] = (
        ("unrecorded_task_c33", "scheduled_fire_coalesced", {}),
        ("delegated_no_record_c33", "scheduled_fire_coalesced", {"schedule_run": {"schedule_id": "sched_parent_leak"}}),
        (None, "status_update", {"authority": root_sched_auth}),
        ("different_task_c33", "status_update", {"authority": root_sched_auth}),
        ("delegated_c30", "scheduled_fire_coalesced", {}),
    )
    for source_task_id, reason, extra_kw in refused_cases:
        with pytest.raises(TopologyEdgeNotAllowedError):
            await worker_bridge.send_person_notify(
                notification=UserNotification(
                    text=f"Must be refused ({source_task_id})", source_task_id=source_task_id, reason=reason
                ),
                reply_edge="web",
                delivery_ref=ALICE_REF,
                **extra_kw,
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

    clock = _Clock(NOW)
    ids = _build_trust_identities(clock)
    tm = TaskManager(db_path=str(tmp_path / "c34_tasks.db"))
    tm.set_owner_identity("worker_1", "Researcher-1", TEAM, "Researcher")

    lead_sched_token = signed_scheduler_token(
        "alice", team_id=TEAM, root_task_id="lead_sched_root", schedule_id="sched_lead_daily"
    )
    worker_own_sched_token = signed_scheduler_token(
        "alice", team_id=TEAM, root_task_id="worker_sched_root", schedule_id="sched_worker_daily"
    )

    def _seed_family(
        *,
        suffix: str,
        root_tid: str,
        owner_tid: str,
        parent_tid: str | None,
        from_agent: str,
        origin: str,
        schedule_id: str,
        token: Any,
    ) -> None:
        meta = MessageMeta(
            conversation_id=f"conv_{suffix}",
            gateway_context=GatewayContext(
                canonical_user_id="alice",
                delivery_ref=ALICE_REF,
                scheduled_job_id=schedule_id,
                task_context=token,
            ),
        )
        step_tid = f"plan_step_task_{suffix}_c34"
        rec_tid = f"recovery_task_{suffix}_c34"
        with use_process_verifier(broker_authority_verifier()):
            assert tm.add_task(
                Task(
                    task_id=owner_tid,
                    parent_task_id=parent_tid,
                    task_type=MessageMetaType.REQUEST,
                    problem_statement=f"Owner task ({suffix})",
                ),
                MessageHeader(from_agent_id=from_agent, to_routing_path="worker_1"),
                meta,
                owner_person_id="alice",
                protocol1_origin=origin,
                protocol1_root_task_id=root_tid,
            )
            for child_tid, stmt in (
                (step_tid, f"Local plan step ({suffix})"),
                (rec_tid, f"Isolated recovery ({suffix})"),
            ):
                assert tm.add_task(
                    Task(task_id=child_tid, task_type=MessageMetaType.REQUEST, problem_statement=stmt),
                    MessageHeader(from_agent_id="worker_1", to_routing_path="worker_1"),
                    meta.model_copy(deep=True),
                    owner_person_id="alice",
                )
        tm.plan_state.plan_step_task_links[step_tid] = PlanStepTaskLink(
            root_task_id=owner_tid,
            plan_id=f"plan_{suffix}_c34",
            step_id="step_1",
            step_task_id=step_tid,
            created_at=format_timestamp(NOW),
        )
        tm.plan_state.recovery_links[rec_tid] = RecoveryTaskLink(
            recovery_task_id=rec_tid,
            original_task_id=owner_tid,
            original_plan_id=f"plan_{suffix}_c34",
            branch_id=f"branch_{suffix}_c34",
            failure_type="tool_error",
            failure_summary="Recover step",
            affected_step_id="step_1",
        )

    _seed_family(
        suffix="del",
        root_tid="lead_sched_root",
        owner_tid="delegated_d_c34",
        parent_tid="lead_sched_root",
        from_agent="lead_1",
        origin="delegation",
        schedule_id="sched_lead_daily",
        token=lead_sched_token,
    )
    _seed_family(
        suffix="own",
        root_tid="worker_sched_root",
        owner_tid="worker_sched_root",
        parent_tid=None,
        from_agent="scheduler",
        origin="schedule_run",
        schedule_id="sched_worker_daily",
        token=worker_own_sched_token,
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
                delivery_ref=ALICE_REF,
                authority=lead_auth_dict,
            )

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
            delivery_ref=ALICE_REF,
            authority=lead_auth_dict,
        )
    assert standalone_js.published == []

    own_auth_dict = worker_own_sched_token.model_dump(mode="json", exclude_none=True)
    for allowed_tid in ("plan_step_task_own_c34", "recovery_task_own_c34"):
        await worker_bridge.send_person_notify(
            notification=UserNotification(
                text=f"Progress from worker's own scheduled run ({allowed_tid})",
                source_task_id=allowed_tid,
                reason="status_update",
            ),
            reply_edge="web",
            delivery_ref=ALICE_REF,
            authority=own_auth_dict,
        )
    assert [hdrs.get("UA-Kind") for _s, _b, hdrs in worker_js.published] == ["person.notify", "person.notify"]

    fake_tv = _SnapshotTeamView(
        roster={"lead_1": "lead", "worker_1": "worker"},
        tasks={
            "worker_sched_root": SimpleNamespace(
                task_id="worker_sched_root",
                request_id="worker_sched_root",
                number=1,
                holder="worker_1",
                requester="scheduler",
            )
        },
    )
    for _subj, raw_bytes, _hdrs in worker_js.published:
        frame_dict = json.loads(raw_bytes.decode("utf-8"))
        assert frame_dict["body"]["task_id"] == "worker_sched_root"
        fake_gw_verified = _fake_verified(
            "person.notify",
            sender="worker_1",
            sender_role="worker",
            target="edge",
            audience_id="web",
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

    lead_sched_token = signed_scheduler_token(
        "alice", team_id=TEAM, root_task_id="lead_sched_root_f1", schedule_id="sched_lead_f1"
    )
    raw_frame = {
        "kind": "person.notify",
        "team": TEAM,
        "body": {
            "notice_id": "n_f1_omit",
            "recipient": {"type": "person", "delivery_ref": ALICE_REF},
            "text": "Bypass attempt omitting task_id",
            "urgency": "normal",
            "reason": {"source": "agent", "note": "status_update"},
        },
    }
    from dataclasses import replace as dc_replace

    verified = _fake_verified(
        "person.notify",
        sender="worker_1",
        sender_role="worker",
        target="edge",
        audience_id="web",
        message_id="msg_f1_omit",
        authority=SimpleNamespace(token=lead_sched_token),
        raw=raw_frame,
    )
    lead_held_view = _SnapshotTeamView(
        roster={"lead_1": "lead", "worker_1": "worker"},
        tasks={
            "lead_sched_root_f1": SimpleNamespace(
                task_id="lead_sched_root_f1",
                request_id="lead_sched_root_f1",
                number=1,
                holder="lead_1",
                requester="scheduler",
            )
        },
    )
    cmd_token_verified = dc_replace(
        verified,
        authority=SimpleNamespace(  # type: ignore[arg-type]
            token=SimpleNamespace(schedule_id="sched_worker_f1", bound_to=SimpleNamespace(type="command", id="cmd_f1"))
        ),
    )

    for v, tid, tv, is_gw in (
        (verified, None, lead_held_view, lambda _tid: False),
        (verified, None, None, lambda _tid: False),
        (verified, None, None, lambda tid: tid == "lead_sched_root_f1"),
        (cmd_token_verified, "sched_task_cmd_f1", lead_held_view, lambda _tid: False),
        (cmd_token_verified, None, None, lambda _tid: False),
    ):
        await _assert_refused(
            enforce_inbound_topology_on_gateway(
                verified=v,  # type: ignore[arg-type]
                kind="person.notify",
                task_id=tid,
                team_view_tasks=tv,
                is_gateway_request=is_gw,
            )
        )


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
    worker_bridge, js, _ = _make_bridge(
        tmp_path,
        name="c37_worker.db",
        agent_id="worker_1",
        agent_role="worker",
        identity=ids["w1"],
        clock=clock,
        owner_scope=f"host:{TEAM}:worker-host-1",
        partitions=8,
        emit_claim_on_admit=True,
    )

    async def _admit(_decoded: Any, admission: ReplayAdmission) -> ReplayStatus:
        return worker_bridge._replay_ledger.record_standalone(admission)

    worker_bridge._on_task_request = _admit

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
        audience=_agent_aud("worker_1"),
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

    assert await worker_bridge.handle_inbox_delivery(req_delivery) is ReplayStatus.NEW
    published_kinds = [json.loads(payload.decode("utf-8"))["kind"] for _subj, payload, _hdrs in js.published]
    assert "task.claimed" in published_kinds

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

    with pytest.raises(TopologyEdgeNotAllowedError) as exc_other:
        await worker_bridge.send_task_claimed(
            task_id="sub_c37_1", reply_target="agent", reply_id="unverified_peer", parent_task_id="root_c37_1"
        )
    assert exc_other.value.edge == "unknown_target"


@pytest.mark.asyncio
async def test_f5_worker_outbound_fails_closed_and_f8_bridge_role_and_control_ordering(
    tmp_path: Path,
) -> None:
    """F5/F8: Worker outbound sends without a confirmed lead/requester fail closed ('unknown_target');
    _self_topology_role never infers 'lead' from a lead_host certificate; handle_control_delivery
    enforces Layer 3 before invoking a custom on_control_delivery callback."""

    clock = _Clock(NOW)
    ids = _build_trust_identities(clock)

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
            audience=_agent_aud("mystery_agent"),
            thread_store=None,
            team_view_reader=None,
            resolved_team_lead_id="lead_1",
        )
        assert dec.edge == "unknown_target", (kind, dec)

    custom_called: list[str] = []

    async def _custom_control(_delivery: DurableDelivery) -> ReplayStatus:
        custom_called.append("called")
        return ReplayStatus.NEW

    bridge, _, _ = _make_bridge(
        tmp_path,
        name="f8_role.db",
        agent_id="worker_on_lead_host",
        agent_role=None,
        identity=ids["lead"],
        clock=clock,
        on_control_delivery=_custom_control,
    )
    assert bridge._self_topology_role() == "worker"

    ctrl_verified = _fake_verified(
        "task.stop",
        sender="worker_2",
        sender_role="worker",
        target="agent",
        audience_id="worker_on_lead_host",
        message_id="msg_f8_ctrl",
        raw={
            "kind": "task.stop",
            "team": TEAM,
            "body": {"task_id": "sub_f8", "stop_id": "stop_f8", "reason": "sideways", "cascade_to_subtasks": True},
        },
    )
    ctrl_delivery = DurableDelivery(
        message=SimpleNamespace(),
        verified=ctrl_verified,  # type: ignore[arg-type]
        admission=SimpleNamespace(),  # type: ignore[arg-type]
        arrived_on="work.control.worker_on_lead_host",
        stored_at=clock.now,
    )
    await _assert_refused(bridge.handle_control_delivery(ctrl_delivery))
    assert custom_called == []
