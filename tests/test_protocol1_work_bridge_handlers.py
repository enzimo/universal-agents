"""Unit tests for the decomposed Protocol 1 work bridge collaborator classes (Phase 3C A2, CP2a)."""

from __future__ import annotations

import ast
import logging
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

import pytest

from custom_agents.agent_runtime_state import AgentProtocol1Collaborators
from custom_agents.protocol1_custody_runtime import CONFIRMATION_TIMEOUT_REASON
from custom_agents.protocol1_work_bridge import (
    AgentBridgeControlHandler,
    AgentBridgeHostContext,
    AgentBridgeInboundWorkHandler,
    AgentBridgeOutboundCoordinator,
    AgentBridgeSetupAndEscalationHandler,
    derive_escalation_provenance_meta,
)
from custom_messages.contracts.credentials_v1 import (
    DELEGATE_CREDENTIAL_REQUEST_REFUSAL,
    SecureCredentialCollectionResult,
)
from custom_messages.contracts.envelope_v1 import MessageEnvelope
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import Task, TaskQuery
from custom_messages.enums import MessageMetaType, ProgressState, RequesterType
from custom_transport.protocol1.identity import HostIdentity
from storage.config import SqliteStorageSettings, StorageSettings
from storage.protocol1_durable_types import DeferDelivery, DeliveryRefused
from storage.protocol1_replay_ledger import ReplayAdmission, ReplayStatus

NOW = datetime(2026, 12, 18, 12, 0, 0, tzinfo=timezone.utc)


def _make_storage(tmp_path: Path) -> StorageSettings:
    return StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=tmp_path / "bridge.sqlite"))


def _make_agent_and_host(
    tmp_path: Path,
    *,
    is_lead: bool = False,
    named_agent_type: str = "coder",
    team_id: str = "team_p2a",
    agent_id: str = "worker_1",
    host_blob_store: Optional[Any] = None,
    shared_outbox: Optional[Any] = None,
) -> tuple[Any, Any]:
    storage = _make_storage(tmp_path)
    agent = SimpleNamespace(
        id=agent_id,
        team_id=team_id,
        is_team_lead=is_lead,
        named_agent_type=named_agent_type,
        task_manager=SimpleNamespace(storage_settings=storage),
        protocol1=AgentProtocol1Collaborators(worker_launch=SimpleNamespace(launch_id="launch_42")),
        team_comms=SimpleNamespace(nats_ack_wait_seconds=45.0),
        instance_config_path=None,
        known_agents=SimpleNamespace(
            agent_map={
                "lead_99": SimpleNamespace(is_team_lead=True, named_agent_type="team_architect"),
            }
        ),
        logger=None,
    )
    host = SimpleNamespace(
        team=team_id,
        profile=SimpleNamespace(runtime="rt_worker_1"),
        host=None,
        team_view_reader=None,
        agents=None,
        team_agents=None,
    )
    if host_blob_store is not None:
        host.blob_store_handle = lambda: host_blob_store
    if shared_outbox is not None:
        host.ensure_work_outbox = lambda _settings, *, on_expired: shared_outbox
    return agent, host


def test_host_context_resolves_scopes_blob_store_lead_id_and_topologies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_blob_store = object()
    monkeypatch.setattr(
        "custom_agents.agent_requests.blob_store_for_host",
        lambda host, team: fake_blob_store,
    )
    agent, host = _make_agent_and_host(tmp_path, is_lead=False, named_agent_type="coder")
    ctx = AgentBridgeHostContext(agent=agent, host=host, clock=lambda: NOW)

    assert ctx.team_id == "team_p2a"
    assert ctx.agent_id == "worker_1"
    assert ctx.replay_scope == "agent:team_p2a:worker_1"
    assert ctx.outbox_scope == "host:team_p2a:rt_worker_1"
    assert ctx.worker_pool_type == "coder"
    assert ctx.pool_ready_fn is not None
    assert ctx.ack_wait_seconds == 45.0
    assert ctx.blob_store is fake_blob_store
    with pytest.raises(AttributeError):
        ctx.blob_store = object()  # type: ignore[misc]

    # Lead replay scope uses shared role scope lead:<team>
    lead_agent, lead_host = _make_agent_and_host(tmp_path, is_lead=True, agent_id="lead_1")
    lead_ctx = AgentBridgeHostContext(agent=lead_agent, host=lead_host, clock=lambda: NOW)
    assert lead_ctx.replay_scope == "lead:team_p2a"
    assert lead_ctx.worker_pool_type is None
    assert lead_ctx.pool_ready_fn is None

    # resolve_team_lead_id reads known_agents
    assert ctx.resolve_team_lead_id() == "lead_99"

    # resolve_allowed_topologies follows host.team_view_reader -> process_host().team_view_reader
    # -> configured_allowed_topologies, and never calls snapshot() on TeamAgents (C13).
    team_agents_shaped = SimpleNamespace(live=lambda: {}, agent=lambda _aid: None)
    ctx.attach_bridge(SimpleNamespace(current_team_view_reader=lambda: team_agents_shaped))
    monkeypatch.setattr("custom_agents.agent_requests.process_host", lambda: None)
    assert tuple(ctx.resolve_allowed_topologies()) == ("hub_and_spoke",)

    fake_proc_reader = SimpleNamespace(
        snapshot=lambda: SimpleNamespace(topologies=SimpleNamespace(allowed=["hub_and_spoke", "all_peers"]))
    )
    monkeypatch.setattr(
        "custom_agents.agent_requests.process_host",
        lambda: SimpleNamespace(team_view_reader=fake_proc_reader),
    )
    assert tuple(ctx.resolve_allowed_topologies()) == ("hub_and_spoke", "all_peers")

    fake_host_reader = SimpleNamespace(
        snapshot=lambda: SimpleNamespace(topologies=SimpleNamespace(allowed=["hub_and_spoke", "nested"]))
    )
    host.team_view_reader = fake_host_reader
    assert tuple(ctx.resolve_allowed_topologies()) == ("hub_and_spoke", "nested")
    # Guard against a reader lacking snapshot() even when attached to host.
    host.team_view_reader = team_agents_shaped
    assert tuple(ctx.resolve_allowed_topologies()) == ("hub_and_spoke",)
    host.team_view_reader = None

    # identity_provider raises cleanly before join and returns HostIdentity once joined
    with pytest.raises(RuntimeError, match="has not joined yet"):
        ctx.identity_provider()
    ident = HostIdentity(
        keys=SimpleNamespace(runtime="rt_worker_1", key_id="k1"),  # type: ignore[arg-type]
        certificate=SimpleNamespace(runtime="rt_worker_1", key_id="k1"),  # type: ignore[arg-type]
    )
    host.host = SimpleNamespace(live=object(), identity=ident, nc=None)
    assert ctx.identity_provider() is ident
    assert ctx.js_provider() is None


@pytest.mark.asyncio
async def test_outbound_coordinator_handbacks_team_requests_and_expiry(tmp_path: Path) -> None:
    agent, host = _make_agent_and_host(tmp_path)
    sent_handbacks: list[dict[str, Any]] = []
    sent_team_calls: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
    expired_calls: list[dict[str, Any]] = []

    async def _fake_ask_team(kind: str, body: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        sent_team_calls.append((kind, body, kwargs))
        return {"outcome": "ok", "kind": kind}

    host.ask_team = _fake_ask_team

    async def _fake_send_handback(**kwargs: Any) -> None:
        sent_handbacks.append(kwargs)

    async def _fake_expired(entry: Any, **kwargs: Any) -> None:
        expired_calls.append({"entry": entry, "outbox": kwargs["outbox_provider"](), "agent": kwargs["agent_lookup"](None)})

    ctx = AgentBridgeHostContext(agent=agent, host=host, clock=lambda: NOW)
    ctx.attach_bridge(SimpleNamespace(send_task_handback=_fake_send_handback))
    outbound = AgentBridgeOutboundCoordinator(ctx, expired_handler=_fake_expired)
    assert outbound.owns_drainer is True
    assert outbound.outbox is None

    fake_outbox: Any = SimpleNamespace(name="bridge_outbox")
    outbound.attach_outbox(fake_outbox)
    assert outbound.outbox is fake_outbox

    await outbound.send_timeout_handback("task_1", "agent", "lead_1")
    await outbound.send_compensating_handback("task_2", "edge", "web", 3)
    assert sent_handbacks == [
        {
            "task_id": "task_1",
            "disposition": "not_started",
            "reason": CONFIRMATION_TIMEOUT_REASON,
            "reply_target": "agent",
            "reply_id": "lead_1",
            "launch_id": "launch_42",
        },
        {
            "task_id": "task_2",
            "disposition": "not_started",
            "reason": CONFIRMATION_TIMEOUT_REASON,
            "reply_target": "edge",
            "reply_id": "web",
            "custody_token": 3,
            "launch_id": "launch_42",
        },
    ]

    decide_resp = await outbound.send_custody_decide_body({"task_id": "task_1"}, timeout=5.0)
    withdraw_resp = await outbound.send_access_withdraw_body({"access_request_id": "ar_1"}, {"tok": 1}, timeout=4.0)
    assert decide_resp == {"outcome": "ok", "kind": "custody.decide"}
    assert withdraw_resp == {"outcome": "ok", "kind": "access.withdraw"}
    assert sent_team_calls[0][0] == "custody.decide"
    assert sent_team_calls[1][0] == "access.withdraw"
    assert sent_team_calls[1][2]["authority"] == {"tok": 1}

    fake_entry: Any = SimpleNamespace(message_id="m_exp")
    await outbound.on_expired(fake_entry)
    assert expired_calls == [{"entry": fake_entry, "outbox": fake_outbox, "agent": agent}]


def test_agent_work_bridge_public_blob_store_reader_and_reconnect_barrier(tmp_path: Path) -> None:
    from custom_agents.protocol1_work import create_agent_protocol1_work_bridge
    from storage.protocol1_durable_repository import Protocol1DurableOutboxRepository
    from storage.protocol1_replay_ledger import Protocol1ReplayLedger
    from ua_kernel.ports.agent_state import AgentProtocol1WorkBridgeHandle

    storage = _make_storage(tmp_path)
    fake_blobs: Any = object()
    fake_reader: Any = object()
    fake_barrier: Any = object()

    async def _noop_task_request(_decoded: Any, _replay: Any) -> Any:
        return None

    bridge = create_agent_protocol1_work_bridge(
        team_id="team_p2a",
        agent_id="worker_1",
        outbox_repository=Protocol1DurableOutboxRepository(storage),
        replay_ledger=Protocol1ReplayLedger(storage, receiver_scope="agent:team_p2a:worker_1"),
        js=lambda: None,
        owner_scope="host:team_p2a:rt_1",
        identity_provider=lambda: (_ for _ in ()).throw(RuntimeError("not joined")),
        on_task_request=_noop_task_request,
        blob_store=fake_blobs,
        team_view_reader_provider=lambda: fake_reader,
    )
    handle: AgentProtocol1WorkBridgeHandle = bridge
    assert handle.blob_store is fake_blobs
    with pytest.raises(AttributeError):
        bridge.blob_store = object()  # type: ignore[misc]
    assert handle.outbox is not None
    with pytest.raises(AttributeError):
        bridge.outbox = object()  # type: ignore[misc]
    assert handle.current_team_view_reader() is fake_reader
    assert not hasattr(bridge, "_current_team_view_reader")
    assert handle.reconnect_barrier is None
    handle.attach_reconnect_barrier(fake_barrier)
    assert handle.reconnect_barrier is fake_barrier
    with pytest.raises(AttributeError):
        bridge.reconnect_barrier = object()  # type: ignore[misc]


def test_build_agent_protocol1_work_bridge_wires_context_and_outbound_live(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from custom_agents.protocol1_work import build_agent_protocol1_work_bridge

    fake_blobs: Any = object()
    monkeypatch.setattr(
        "custom_agents.agent_requests.blob_store_for_host",
        lambda host, team: fake_blobs,
    )
    agent, host = _make_agent_and_host(tmp_path, is_lead=False, named_agent_type="coder")
    bridge = build_agent_protocol1_work_bridge(
        agent,
        host,
        inbox_ready=lambda: None,
        on_admitted=lambda: None,
        clock=lambda: NOW,
    )
    assert bridge.blob_store is fake_blobs
    assert bridge.outbox is not None
    assert bridge.reconnect_barrier is not None
    assert bridge.custody_coordinator is not None


def _make_verified(
    *,
    cert_roles: tuple[str, ...] = ("gateway",),
    issuer_agent: Optional[str] = None,
    session_role: Optional[str] = None,
    authority: Any = None,
    message_id: str = "msg_1",
) -> Any:
    return SimpleNamespace(
        certificate=SimpleNamespace(roles=cert_roles),
        frame=SimpleNamespace(
            issuer=SimpleNamespace(agent=issuer_agent),
            message_id=message_id,
            idempotency_key=f"idem_{message_id}",
        ),
        session=SimpleNamespace(agent_role=session_role) if session_role is not None else None,
        authority=authority,
    )


def _make_replay_admission(scope: str, key: str = "rk_1", digest: str = "dig_1") -> ReplayAdmission:
    return ReplayAdmission(
        receiver_scope=scope,
        installation="inst_1",
        runtime="rt_1",
        membership_epoch=1,
        message_id=key,
        kind="task.request",
        frame_digest=digest,
        idempotency_key=f"idem_{key}",
        admitted_at_utc=NOW,
        keep_until_utc=NOW,
    )


@pytest.mark.asyncio
async def test_setup_escalation_handler_validates_and_admits_setup_escalation_and_question_closed(
    tmp_path: Path,
) -> None:
    agent, host = _make_agent_and_host(tmp_path, is_lead=False, agent_id="worker_1")
    admitted_envelopes: list[MessageEnvelope] = []
    wakes: list[str] = []
    task_infos: dict[str, Any] = {}
    task_queries: dict[str, list[TaskQuery]] = {}
    pending_pauses: dict[str, Any] = {}

    async def _admit_with_replay(env: MessageEnvelope, *, replay_admission: ReplayAdmission) -> ReplayStatus:
        admitted_envelopes.append(env)
        return ReplayStatus.NEW

    agent.task_manager = SimpleNamespace(
        storage_settings=agent.task_manager.storage_settings,
        get_task_info=lambda tid: task_infos.get(tid),
        is_terminal_state=lambda state: state in {ProgressState.COMPLETED, ProgressState.FAILED, ProgressState.CANCELLED},
        get_pending_recoverable_pause=lambda tid: pending_pauses.get(tid),
        get_task_queries=lambda tid: task_queries.get(tid, []),
        runtime_state_store=None,
    )
    agent.deferred_inbox = SimpleNamespace(admit_with_replay=_admit_with_replay)

    pending_takeovers: set[str] = set()
    custody_coord = SimpleNamespace(has_pending_pre_adoption_takeover=lambda tid: tid in pending_takeovers)
    ctx = AgentBridgeHostContext(agent=agent, host=host, clock=lambda: NOW)
    handler = AgentBridgeSetupAndEscalationHandler(
        ctx,
        custody_coordinator=custody_coord,
        on_admitted=lambda: wakes.append("woke"),
    )

    # 1. Gateway answer without root_task authority is refused; with pending takeover is deferred.
    gw_decoded = SimpleNamespace(task_id="t_root", question_id="q_1", canonical_user_id="p_1", envelope=None)
    with pytest.raises(DeliveryRefused):
        handler.validate_task_answer(_make_verified(cert_roles=("gateway",), authority=None), gw_decoded)

    good_auth = SimpleNamespace(token=SimpleNamespace(bound_to=SimpleNamespace(type="root_task", id="t_root")))
    pending_takeovers.add("t_root")
    with pytest.raises(DeferDelivery, match="pending_custody_takeover"):
        handler.validate_task_answer(_make_verified(cert_roles=("gateway",), authority=good_auth), gw_decoded)
    pending_takeovers.clear()

    # 2. Waiting worker setup answer: authorized for requester/lead, refused for stranger, translated on admit.
    task_infos["t_work"] = SimpleNamespace(
        task=Task(
            task_id="t_work",
            parent_task_id="t_parent",
            task_type=MessageMetaType.REQUEST,
            problem_statement="work",
        ),
        header=MessageHeader(
            message_id="m_h",
            from_agent_id="lead_99",
            to_routing_path="worker_1",
            response_routing_key="lead_99",
            agent_signature="",
        ),
        meta=MessageMeta(requester_type=RequesterType.AGENT_REQUESTER),
        state=ProgressState.WAITING,
    )
    handler.pending_setup_requests[("t_work", "setup_custom_1")] = ("github", "gh_token")
    setup_query = TaskQuery(
        task_id="t_work",
        task_query_id="setup_custom_1",
        query_type=MessageMetaType.RESPONSE,
        message="",
    )
    setup_decoded = SimpleNamespace(
        task_id="t_work",
        question_id="setup_custom_1",
        canonical_user_id=None,
        envelope=MessageEnvelope(
            msg_content=setup_query,
            msg_header=task_infos["t_work"].header,
            msg_meta=MessageMeta(),
        ),
    )
    with pytest.raises(DeliveryRefused):
        handler.validate_task_answer(
            _make_verified(cert_roles=("worker_host",), issuer_agent="other_worker", session_role="worker"),
            setup_decoded,
        )
    handler.validate_task_answer(
        _make_verified(cert_roles=("lead_host",), issuer_agent="lead_99", session_role="lead"),
        setup_decoded,
    )
    status = await handler.admit_answer(setup_decoded, _make_replay_admission(ctx.replay_scope))
    assert status is ReplayStatus.NEW
    assert ("t_work", "setup_custom_1") not in handler.pending_setup_requests
    assert isinstance(admitted_envelopes[-1].msg_content, SecureCredentialCollectionResult)
    assert admitted_envelopes[-1].msg_content.service_name == "github"
    assert admitted_envelopes[-1].msg_content.credential_key == "gh_token"
    assert admitted_envelopes[-1].msg_content.error == DELEGATE_CREDENTIAL_REQUEST_REFUSAL
    assert wakes == ["woke"]

    # 3. validate_question_closed blocks forged close of RECOVERABLE_RUNTIME_PAUSE and ignores absent tasks.
    absent_close: Any = SimpleNamespace(
        task_id="t_missing",
        question_id="q_1",
        reason="request_ended",
        sender_kind="lead_host",
        sender_agent_id="lead_99",
    )
    assert handler.validate_question_closed(_make_verified(cert_roles=("lead_host",), issuer_agent="lead_99"), absent_close) is False

    pending_pauses["t_work"] = SimpleNamespace(query_id="pause_q_1")
    pause_close: Any = SimpleNamespace(
        task_id="t_work",
        question_id="pause_q_1",
        reason="request_ended",
        sender_kind="lead_host",
        sender_agent_id="lead_99",
    )
    with pytest.raises(DeliveryRefused):
        handler.validate_question_closed(_make_verified(cert_roles=("lead_host",), issuer_agent="lead_99"), pause_close)

    # 4. emit_question_closed_for_rows sends via bridge on lead and logs warning on failure.
    lead_agent, lead_host = _make_agent_and_host(tmp_path, is_lead=True, agent_id="lead_1")
    lead_ctx = AgentBridgeHostContext(agent=lead_agent, host=lead_host, clock=lambda: NOW)
    closed_calls: list[dict[str, Any]] = []

    async def _send_q_closed(**kwargs: Any) -> None:
        if kwargs["question_id"] == "q_fail":
            raise RuntimeError("boom")
        closed_calls.append(kwargs)

    lead_ctx.attach_bridge(SimpleNamespace(send_question_closed=_send_q_closed))
    lead_handler = AgentBridgeSetupAndEscalationHandler(
        lead_ctx,
        custody_coordinator=custody_coord,
        on_admitted=lambda: None,
    )
    sent = await lead_handler.emit_question_closed_for_rows(
        [
            SimpleNamespace(question_id="q_ok", task_id="t1", peer_target="agent", peer_id="w1"),
            SimpleNamespace(question_id="q_fail", task_id="t1", peer_target="agent", peer_id="w2"),
        ],
        reason="request_ended",
    )
    assert sent == 1
    assert closed_calls[0]["question_id"] == "q_ok"


@pytest.mark.asyncio
async def test_inbound_work_handler_tracks_pool_roots_defers_wind_down_and_early_stop(
    tmp_path: Path,
) -> None:
    from custom_agents.protocol1_control_work import Protocol1ControlCoordinator

    agent, host = _make_agent_and_host(tmp_path, is_lead=False, named_agent_type="coder", agent_id="worker_1")
    received_req_kwargs: list[dict[str, Any]] = []

    async def _handle_task_request(**kwargs: Any) -> ReplayStatus:
        received_req_kwargs.append(kwargs)
        return ReplayStatus.NEW

    agent.handle_task_request = _handle_task_request
    agent.should_exit = None
    agent.stores = SimpleNamespace(schedule_store=None)

    ctx = AgentBridgeHostContext(agent=agent, host=host, clock=lambda: NOW)
    control_coord = Protocol1ControlCoordinator(
        agent_id=ctx.agent_id,
        task_lock_registry=ctx.shared_task_locks,
        clock=lambda: NOW,
        logger=ctx.logger,
    )
    pending_takeovers: set[str] = set()
    custody_coord = SimpleNamespace(has_pending_pre_adoption_takeover=lambda tid: tid in pending_takeovers)
    wakes: list[str] = []
    inbound = AgentBridgeInboundWorkHandler(
        ctx,
        control_coordinator=control_coord,
        custody_coordinator=custody_coord,
        on_admitted=lambda: wakes.append("woke"),
        emit_claim_on_admit=True,
    )

    def _make_req_decoded(task_id: str, *, from_pool: bool = True) -> Any:
        task = Task(task_id=task_id, task_type=MessageMetaType.REQUEST, problem_statement="do work")
        env = MessageEnvelope(
            msg_content=task,
            msg_header=MessageHeader(
                message_id=f"m_{task_id}",
                from_agent_id="lead_99",
                to_routing_path="worker_1",
                response_routing_key="lead_99",
                agent_signature="",
            ),
            msg_meta=MessageMeta(),
        )
        return SimpleNamespace(
            envelope=env,
            from_pool=from_pool,
            reply_edge=None,
            stored_at=NOW.isoformat(),
            root_task_id=task_id,
            origin="person_request",
            thread_record=None,
            intent_text="fix bug",
            deadline_at=None,
            deadline_rule=None,
        )

    # 1. Winding-down worker defers admission back to JetStream.
    agent.protocol1.lease_loss_wind_down = SimpleNamespace()
    with pytest.raises(DeferDelivery, match="agent_draining_or_winding_down"):
        await inbound.admit_request(_make_req_decoded("t_wind"), _make_replay_admission(ctx.replay_scope, "k_wind"))
    agent.protocol1.lease_loss_wind_down = None

    # 2. Normal pool root admission tracks deferred pool root task and passes intent_text.
    status = await inbound.admit_request(_make_req_decoded("t_pool_1", from_pool=True), _make_replay_admission(ctx.replay_scope, "k_p1"))
    assert status is ReplayStatus.NEW
    assert inbound.has_deferred_pool_root_task("t_pool_1") is True
    assert received_req_kwargs[-1]["request_intent_text"] == "fix bug"
    assert wakes == []  # emit_claim_on_admit=True defers wake until custody confirmation
    inbound.discard_deferred_pool_root_task("t_pool_1")
    assert inbound.has_deferred_pool_root_task("t_pool_1") is False

    # 3. Early-stopped request is dropped and recorded standalone without calling handle_task_request.
    control_coord.record_task_stopped("t_stopped", response_sent=True)
    before_calls = len(received_req_kwargs)
    stopped_status = await inbound.admit_request(
        _make_req_decoded("t_stopped", from_pool=False),
        _make_replay_admission(ctx.replay_scope, "k_stop"),
    )
    assert stopped_status is ReplayStatus.NEW
    assert len(received_req_kwargs) == before_calls

    # 4. Handback defers before mutating when takeover is pending on task_id.
    pending_takeovers.add("t_hb_1")
    hb_decoded: Any = SimpleNamespace(task_id="t_hb_1", handback_id="hb_1", sender_agent_id="worker_2")
    with pytest.raises(DeferDelivery, match="pending_custody_takeover"):
        await inbound.handle_task_handback(
            hb_decoded,
            _make_verified(cert_roles=("worker_host",), issuer_agent="worker_2"),
            _make_replay_admission(ctx.replay_scope, "k_hb1"),
        )


def test_derive_escalation_provenance_meta_logs_warning_on_bad_authority_json(
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret_marker = "SECRET_AUTHORITY_TOKEN_PAYLOAD_DO_NOT_LOG"
    agent = SimpleNamespace(
        task_manager=None,
        stores=SimpleNamespace(schedule_store=None),
    )
    custody_repo = SimpleNamespace(
        get=lambda _team, _tid: SimpleNamespace(
            conversation_id="conv_1",
            objective_id=None,
            delivery_ref="ref_1",
            schedule_id=None,
            person_ref="pref_1",
            authority_token_json=f'{{"token": "{secret_marker}", "kind": 5}}',
        )
    )
    with caplog.at_level(logging.WARNING):
        meta = derive_escalation_provenance_meta(
            agent,
            team_id="team_p2b",
            worker_task_id="t_worker_1",
            provenance=SimpleNamespace(parent_task_id=None, root_task_id=None, schedule_id=None, origin="person_request"),
            team_custody_repo=custody_repo,
            person_resolver=lambda _pref: "person_1",
            base_meta=MessageMeta(),
        )
    assert meta.conversation_id == "conv_1"
    assert meta.gateway_context is not None
    assert meta.gateway_context.delivery_ref == "ref_1"
    assert meta.gateway_context.canonical_user_id == "person_1"
    assert meta.gateway_context.task_context is None
    assert "event=protocol1_escalation_authority_parse_failed" in caplog.text
    assert "error_type=ValidationError" in caplog.text
    assert secret_marker not in caplog.text


@pytest.mark.asyncio
async def test_control_handler_stop_steer_custody_lifecycle_and_late_handback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent, host = _make_agent_and_host(tmp_path, is_lead=True, agent_id="lead_1")
    fake_blobs: Any = object()
    monkeypatch.setattr("custom_agents.agent_requests.blob_store_for_host", lambda _h, team: fake_blobs)

    events: list[str] = []
    sent_handbacks: list[dict[str, Any]] = []
    sent_q_closed: list[dict[str, Any]] = []

    async def _send_handback(**kwargs: Any) -> None:
        sent_handbacks.append(kwargs)

    async def _send_q_closed(**kwargs: Any) -> None:
        sent_q_closed.append(kwargs)

    agent.should_exit = None
    ctx = AgentBridgeHostContext(agent=agent, host=host, clock=lambda: NOW)
    ctx.attach_bridge(
        SimpleNamespace(
            send_task_handback=_send_handback,
            send_question_closed=_send_q_closed,
        )
    )

    async def _noop_expired(_entry: Any, **_kwargs: Any) -> None:
        return None

    outbound = AgentBridgeOutboundCoordinator(ctx, expired_handler=_noop_expired)
    control = AgentBridgeControlHandler(ctx, outbound=outbound, on_admitted=lambda: events.append("admitted"))
    setup = AgentBridgeSetupAndEscalationHandler(
        ctx,
        custody_coordinator=control.custody_coordinator,
        on_admitted=lambda: events.append("admitted"),
    )
    inbound = AgentBridgeInboundWorkHandler(
        ctx,
        control_coordinator=control.control_coordinator,
        custody_coordinator=control.custody_coordinator,
        on_admitted=lambda: events.append("admitted"),
        emit_claim_on_admit=True,
    )
    control.attach_collaborators(inbound=inbound, setup_escalation=setup)

    # 1. handle_task_stop reads open inbound questions BEFORE handle_task_stop and emits question.closed after.
    sample_row = SimpleNamespace(question_id="q_open_1", task_id="t_stop_1", peer_target="agent", peer_id="worker_1")

    async def _read_open(task_id: str) -> list[Any]:
        events.append(f"read_open:{task_id}")
        return [sample_row]

    async def _fake_handle_stop(decoded: Any, verified: Any, **kwargs: Any) -> None:
        events.append(f"stop:{decoded.task_id}")

    monkeypatch.setattr(setup, "read_open_inbound_questions_for_task", _read_open)
    monkeypatch.setattr(control.control_coordinator, "handle_task_stop", _fake_handle_stop)

    stop_decoded: Any = SimpleNamespace(task_id="t_stop_1")
    stop_status = await control.handle_task_stop(
        stop_decoded,
        _make_verified(cert_roles=("gateway",)),
        _make_replay_admission(ctx.replay_scope, "k_stop_1"),
    )
    assert stop_status is ReplayStatus.NEW
    assert events == ["read_open:t_stop_1", "stop:t_stop_1"]
    assert len(sent_q_closed) == 1
    assert sent_q_closed[0]["question_id"] == "q_open_1"
    assert sent_q_closed[0]["reason"] == "request_ended"

    # 2. handle_task_steer forwards ctx.blob_store to control_coordinator.
    steer_blobs: list[Any] = []

    async def _fake_handle_steer(decoded: Any, verified: Any, **kwargs: Any) -> None:
        steer_blobs.append(kwargs["blob_store"])

    monkeypatch.setattr(control.control_coordinator, "handle_task_steer", _fake_handle_steer)
    steer_status = await control.handle_task_steer(
        SimpleNamespace(task_id="t_steer_1"),  # type: ignore[arg-type]
        _make_verified(cert_roles=("gateway",)),
        _make_replay_admission(ctx.replay_scope, "k_steer_1"),
    )
    assert steer_status is ReplayStatus.NEW
    assert steer_blobs == [fake_blobs]

    # 3. on_late_terminal_custody_confirmed falls back to compensating handback for non-cancel/non-failed state.
    late_task = Task(task_id="t_late_1", task_type=MessageMetaType.REQUEST, problem_statement="late")
    late_header = MessageHeader(
        message_id="m_late",
        from_agent_id="lead_99",
        to_routing_path="lead_1",
        response_routing_key="lead_99",
        agent_signature="",
    )
    await control.on_late_terminal_custody_confirmed(
        late_task,
        late_header,
        MessageMeta(requester_type=RequesterType.AGENT_REQUESTER),
        "done",
        ProgressState.COMPLETED,
        7,
    )
    assert len(sent_handbacks) == 1
    assert sent_handbacks[0]["task_id"] == "t_late_1"
    assert sent_handbacks[0]["custody_token"] == 7

    # 4. C19: custody lifecycle (on_before_custody_confirmed, on_custody_confirmed, on_custody_dropped)
    #    finalizes deferred pool root tasks and discards them from inbound's deferred set.
    from custom_agents._ports import (
        PENDING_REPORT_RUNTIME_PORT,
        PROTOCOL1_RECOVERY_HOOKS_PORT,
        PROTOCOL1_WORK_HOOKS_PORT,
        TASK_TERMINALIZATION_PORT,
    )

    lifecycle_calls: list[tuple[str, str]] = []

    async def _fake_finalize_pool_root(_agent: Any, tid: str) -> bool:
        lifecycle_calls.append(("finalize_pool_root_task", tid))
        return True

    async def _fake_apply_redispatch(_agent: Any, tid: str) -> bool:
        lifecycle_calls.append(("apply_confirmed_redispatch_takeover", tid))
        return True

    async def _fake_finish_terminal(_agent: Any, tid: str) -> bool:
        lifecycle_calls.append(("finish_terminal_task_after_custody_confirmed", tid))
        return False

    async def _fake_fail_stale(_agent: Any, tid: str) -> bool:
        lifecycle_calls.append(("fail_stale_after_confirm", tid))
        return False

    def _fake_drop_held(_agent: Any, tid: str, *, reason: str) -> None:
        lifecycle_calls.append((f"drop_held:{reason}", tid))

    with (
        PROTOCOL1_WORK_HOOKS_PORT.override(
            SimpleNamespace(
                finalize_pool_root_task=_fake_finalize_pool_root,
                apply_confirmed_redispatch_takeover=_fake_apply_redispatch,
            )  # type: ignore[arg-type]
        ),
        TASK_TERMINALIZATION_PORT.override(
            SimpleNamespace(
                finish_terminal_task_after_custody_confirmed=_fake_finish_terminal
            )  # type: ignore[arg-type]
        ),
        PROTOCOL1_RECOVERY_HOOKS_PORT.override(
            SimpleNamespace(fail_stale_after_confirm=_fake_fail_stale)  # type: ignore[arg-type]
        ),
        PENDING_REPORT_RUNTIME_PORT.override(
            SimpleNamespace(drop_held_actions_for_custody_loss=_fake_drop_held)  # type: ignore[arg-type]
        ),
    ):
        inbound._deferred_pool_root_tasks.add("t_pool_root")
        assert inbound.has_deferred_pool_root_task("t_pool_root") is True
        assert await control.on_before_custody_confirmed("t_pool_root") is True
        assert inbound.has_deferred_pool_root_task("t_pool_root") is False
        assert lifecycle_calls == [
            ("finalize_pool_root_task", "t_pool_root"),
            ("apply_confirmed_redispatch_takeover", "t_pool_root"),
        ]

        inbound._deferred_pool_root_tasks.add("t_confirmed_1")
        await control.on_custody_confirmed("t_confirmed_1")
        assert inbound.has_deferred_pool_root_task("t_confirmed_1") is False
        assert "admitted" in events

        inbound._deferred_pool_root_tasks.add("t_dropped_1")
        await control.on_custody_dropped("t_dropped_1", "custody_moved")
        assert inbound.has_deferred_pool_root_task("t_dropped_1") is False
        assert ("drop_held:custody_moved", "t_dropped_1") in lifecycle_calls


@pytest.mark.asyncio
async def test_control_handler_unattached_collaborators_fail_fast(tmp_path: Path) -> None:
    """C19: AgentBridgeControlHandler raises instead of silently skipping when attach_collaborators was not called."""

    agent, host = _make_agent_and_host(tmp_path, is_lead=True, agent_id="lead_1")
    ctx = AgentBridgeHostContext(agent=agent, host=host, clock=lambda: NOW)

    async def _noop_expired(_entry: Any, **_kwargs: Any) -> None:
        return None

    outbound = AgentBridgeOutboundCoordinator(ctx, expired_handler=_noop_expired)
    control = AgentBridgeControlHandler(ctx, outbound=outbound, on_admitted=lambda: None)

    with pytest.raises(RuntimeError, match="attach_collaborators was not called"):
        await control.on_before_custody_confirmed("t_1")
    with pytest.raises(RuntimeError, match="attach_collaborators was not called"):
        await control.on_custody_confirmed("t_1")
    with pytest.raises(RuntimeError, match="attach_collaborators was not called"):
        await control.on_custody_dropped("t_1", "moved")
    with pytest.raises(RuntimeError, match="attach_collaborators was not called"):
        await control.handle_task_stop(
            SimpleNamespace(task_id="t_1"),  # type: ignore[arg-type]
            _make_verified(cert_roles=("gateway",)),
            _make_replay_admission(ctx.replay_scope, "k_unattached"),
        )


def test_build_agent_protocol1_work_bridge_is_thin_composition_factory() -> None:
    """Phase 3C A2 invariant: build_agent_protocol1_work_bridge stays <= 200 AST lines (C20)."""

    src = (Path(__file__).resolve().parents[1] / "custom_agents" / "protocol1_work.py").read_text(
        encoding="utf-8"
    )
    tree = ast.parse(src)
    fn = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "build_agent_protocol1_work_bridge"
    )
    assert fn.end_lineno is not None
    span = fn.end_lineno - fn.lineno + 1
    assert span <= 200, f"build_agent_protocol1_work_bridge grew to {span} lines (limit 200)"


def test_reconnect_barrier_stores_on_protocol1_and_isolates_unhashable_agents() -> None:
    """C22/C24: Reconnect barriers live solely on protocol1.reconnect_barrier with no module-level dict."""

    from custom_agents import protocol1_reconnect_barrier as rcb

    assert not hasattr(rcb, "_FALLBACK_BARRIERS")
    assert not hasattr(rcb, "_BARRIERS")

    class _UnhashableAgent:
        __hash__ = None  # type: ignore[assignment]

        def __init__(self, agent_id: str) -> None:
            self.id = agent_id
            self.protocol1 = AgentProtocol1Collaborators()

    first = _UnhashableAgent("agent_a")
    second = _UnhashableAgent("agent_b")

    assert rcb.get_reconnect_barrier(first, create=False) is None
    b1 = rcb.get_reconnect_barrier(first, create=True)
    assert b1 is not None
    assert first.protocol1.reconnect_barrier is b1
    assert rcb.get_reconnect_barrier(first, create=False) is b1

    # Second unhashable agent gets its own fresh barrier (no cross-instance leakage).
    assert rcb.get_reconnect_barrier(second, create=False) is None
    b2 = rcb.get_reconnect_barrier(second, create=True)
    assert b2 is not None and b2 is not b1
    assert second.protocol1.reconnect_barrier is b2

    replacement = rcb.ReconnectControlBarrier(agent_id="agent_a")
    rcb.attach_reconnect_barrier(first, replacement)
    assert first.protocol1.reconnect_barrier is replacement
    assert rcb.get_reconnect_barrier(first, create=False) is replacement

    # Objects without a protocol1 state holder return None on read and fail clearly on create/attach (C24).
    bare = SimpleNamespace(id="bare_agent")
    assert rcb.get_reconnect_barrier(bare, create=False) is None
    with pytest.raises(TypeError, match="protocol1"):
        rcb.get_reconnect_barrier(bare, create=True)
    with pytest.raises(TypeError, match="protocol1"):
        rcb.attach_reconnect_barrier(bare, replacement)


@pytest.mark.asyncio
async def test_access_decision_task_lock_uses_public_control_coordinator_and_warns_when_missing(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """C23: access_request_runtime.task_lock_for calls public control_coordinator.task_lock_for and warns when missing."""

    from custom_agents import access_request_runtime
    from custom_agents.protocol1_control_work import Protocol1ControlCoordinator
    from custom_agents.protocol1_custody_runtime import PerTaskLockRegistry

    locks = PerTaskLockRegistry()
    coord = Protocol1ControlCoordinator(
        agent_id="worker_1",
        task_lock_registry=locks,
        clock=lambda: NOW,
        logger=logging.getLogger("test.c23"),
    )
    agent_with_coord = SimpleNamespace(
        id="worker_1",
        protocol1=AgentProtocol1Collaborators(control_coordinator=coord),
    )
    import asyncio

    order: list[str] = []
    acquired = asyncio.Event()

    async def _contender() -> None:
        await acquired.wait()
        async with locks.lock("t_c23"):
            order.append("contender")

    contender_task = asyncio.create_task(_contender())
    async with access_request_runtime.task_lock_for(agent_with_coord, "t_c23"):
        acquired.set()
        await asyncio.sleep(0.01)
        order.append("owner_release")
    await contender_task
    assert order == ["owner_release", "contender"]

    # Agent with work_bridge but missing control_coordinator logs structured warning before fallback.
    fallback_acquired: list[str] = []

    class _FakeCustody:
        import contextlib

        @contextlib.asynccontextmanager
        async def _task_lock(self, tid: str) -> Any:
            fallback_acquired.append(tid)
            yield

    agent_missing_coord = SimpleNamespace(
        id="worker_2",
        protocol1=AgentProtocol1Collaborators(
            work_bridge=SimpleNamespace(custody_coordinator=_FakeCustody()),  # type: ignore[arg-type]
            control_coordinator=None,
        ),
    )
    with caplog.at_level(logging.WARNING):
        async with access_request_runtime.task_lock_for(agent_missing_coord, "t_c23_missing"):
            pass
    assert fallback_acquired == ["t_c23_missing"]
    assert "event=access_decision_control_coordinator_missing" in caplog.text


def test_message_envelope_audit_zero_wire_imports_and_v09_v010_roundtrip() -> None:
    """Phase 3C A3 (Option 1): MessageEnvelope has zero wire-layer imports and opens v0.9/v0.10 persisted JSON."""

    repo_root = Path(__file__).resolve().parents[1]
    wire_dirs = (
        "custom_transport",
        "protocol1_durable",
        "team_services",
        "installation_authority",
    )
    offenders: list[str] = []
    for rel_dir in wire_dirs:
        for py_file in sorted((repo_root / rel_dir).rglob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module and "envelope_v1" in node.module:
                    offenders.append(f"{py_file.relative_to(repo_root)}:{node.lineno}")
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        if "envelope_v1" in alias.name:
                            offenders.append(f"{py_file.relative_to(repo_root)}:{node.lineno}")
    assert offenders == [], f"Wire/service packages must never import MessageEnvelope: {offenders}"

    # Verify v0.9 and v0.10.0 persisted JSON rows (deferred inbox & gateway delivery payloads) deserialize cleanly.
    v09_deferred_json = (
        '{"message_class":"MessageEnvelope",'
        '"msg_header":{"message_id":"m_09","from_agent_id":"lead_1","to_routing_path":"worker_1",'
        '"response_routing_key":"lead_1","agent_signature":""},'
        '"msg_meta":{"requester_type":"agent_req","is_response_requested":true},'
        '"msg_content":{"message_class":"Task","task_id":"t_09","task_type":"request",'
        '"problem_statement":"v0.9 persisted deferred task"}}'
    )
    v010_delivery_json = (
        '{"message_class": "MessageEnvelope", '
        '"msg_header": {"message_id": "m_10", "from_agent_id": "lead_1", "to_routing_path": "edge:web", '
        '"response_routing_key": "lead_1", "agent_signature": ""}, '
        '"msg_meta": {"conversation_id": "conv_10"}, '
        '"msg_content": {"message_class": "UserNotification", "notification_id": "n_10", '
        '"text": "v0.10.0 persisted gateway delivery"}}'
    )
    env_09 = MessageEnvelope.model_validate_json(v09_deferred_json)
    env_10 = MessageEnvelope.model_validate_json(v010_delivery_json)
    assert isinstance(env_09.msg_content, Task)
    assert env_09.msg_content.task_id == "t_09"
    assert env_10.msg_content.message_class == "UserNotification"
    assert env_10.msg_meta is not None and env_10.msg_meta.conversation_id == "conv_10"
