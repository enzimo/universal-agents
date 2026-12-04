"""Checkpoint 4c tests: agent-side Step 7a protocol 1 wiring, per-run tokens, and legacy cleanup.

Covers:
1. ``dispatch_agent_protocol1_outbound`` / ``dispatch_protocol1_outbound`` / ``send_agent_outbound``
   for all moved Step 7a kinds (named agent delegation, pool delegation with Decision 43
   ``copy_authority`` + proactive catalog ``rejoin``, ``worker_result`` -> ``task.report``,
   ``AfterActionReport`` -> ``task.report`` lessons, blocking ``manager_escalation`` ->
   ``task.question``, worker credential/signup -> ``task.question`` setup, lead escalation reply ->
   ``task.answer``, worker ``Task(RESPONSE)`` -> ``task.result`` + coordinator close,
   ``TaskQuery(REQUEST/RESPONSE)`` -> ``task.question``/``task.answer``, ``DelegatedTaskClaimedV1`` ->
   ``task.claimed``, and standing-permit refusal on ``task.request``).
2. ``build_agent_protocol1_work_bridge`` live Step 7a wiring:
   - ``task.request`` admission sets ``protocol1_custody=True`` + ``awaiting_custody=True`` with
     ZERO ``runtime_task_custody`` writes, emits ``task.claimed``, and waits for ``custody.confirmed``;
   - Decision 43 top-level pool task defers conversation join until ``custody.confirmed`` delivers
     the verified authority token, then finalizes the conversation turn;
   - worker blocking ``manager_escalation`` -> ``task.question`` -> lead turn carrying
     ``reply_question_id`` -> lead ``Task(RESPONSE)`` emits ``task.answer`` -> worker validates lead
     sender (even on a top-level worker task) and completes the waiting escalation subtask while
     refusing non-lead spoofs;
   - worker ``task.report`` (lessons and ``worker_result`` on scrubbed terminal custody rows and
     ``ScheduleStore.worker_records`` fallback) + non-holder refusal;
   - requester ``task.handback(not_started)`` redispatch up to bounded cap and parent failure wake
     via ``start_owned_task`` once cap is reached.
3. Per-run ``root_task`` token alignment (C04): ``_verify_signed_reply`` root_task_id check,
   ``sign_system_run_async(..., require_wire_token=True, root_task_id=...)`` bypassing standing
   permits, and ``sign_memory_review_for_protocol1`` requesting ``claim_purpose='lead_memory_review'``.
4. Legacy NATS refusal on both ``NatsTransportAdapter.publish`` and
   ``UniversalAgent._is_legacy_moved_gateway_delivery`` for all 11 moved Step 6a/6b/7a classes,
   while preserving Step 7b/8/9 classes.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest

from custom_agents.deferred_message_runtime import DeferredInboxOwner, DeferredMessageInbox
from custom_agents.delegated_work_runtime import register_expired_delegation_hook
from custom_agents.pool_intake import register_pool_ready_hook
from custom_agents.task_message_runtime import register_pool_root_finalizer_hook
from custom_agents.worker_handback_runtime import register_confirmation_timeout_handback_hook
from custom_agents.protocol1_work import (
    build_agent_protocol1_work_bridge,
    dispatch_agent_protocol1_outbound,
    dispatch_protocol1_outbound,
    send_agent_outbound,
)
from custom_agents.scheduled_run_contexts import (
    NOT_STARTED_REPLY_MISMATCH,
    _verify_signed_reply,
    sign_memory_review_for_protocol1,
    sign_system_run_async,
)
from custom_agents.strands_agent import _is_legacy_moved_gateway_delivery
from custom_agents.task_manager import TaskManager
from custom_agents.worker_handback_runtime import handle_protocol1_confirmation_timeout_handback
from custom_messages.contracts.access_v2 import (
    AccessRequestResolvedV1,
    PersonStanding,
    ScheduleRunIdentityV1,
    TeamPersonV1,
)
from custom_messages.contracts.control_v1 import ControlInstruction
from custom_messages.contracts.credentials_v1 import (
    SecureCredentialCollectionRequest,
    SecureCredentialCollectionResult,
    SignupAutomationRequest,
    SignupAutomationResult,
    ToolSetupRequestV1,
    ToolSetupResultV1,
)
from custom_messages.contracts.delegated_work_v1 import DelegatedTaskClaimedV1
from custom_messages.contracts.delivery_v1 import UserNotification
from custom_messages.contracts.envelope_v1 import MessageEnvelope
from custom_messages.contracts.routing_v1 import (
    GatewayContext,
    ManagerEscalationContext,
    MessageHeader,
    MessageMeta,
)
from custom_messages.contracts.schedule_v1 import ScheduledMessage
from custom_messages.contracts.task_v1 import AfterActionReport, Task, TaskQuery, TaskSteering
from custom_messages.enums import (
    ControlType,
    MessageMetaType,
    ProgressState,
    RequesterType,
    ScheduleManagementClass,
    SystemScheduleKind,
    TaskSteeringType,
)
from custom_messages.wire.authority_bindings import AuthorityTokenRecord
from custom_messages.wire.frame import Receiver, verify_frame
from custom_transport.nats_adapter import NatsSubjectMapper, NatsTransportAdapter, NatsTransportConfig
from custom_transport.protocol1.authority_tokens import root_task_token, schedule_permit_token
from custom_agents.runtime_recovery import register_protocol1_recovery_hooks
from custom_transport.protocol1.durable_outbox import sign_durable_frame
from custom_transport.protocol1.durable_receiver import DeliveryRefused, DurableDelivery
from storage.access_repository import AccessRepository
from storage.config import SqliteStorageSettings, StorageSettings
from storage.delegated_task_repository import (
    DELEGATED_FAILED,
    DelegatedTaskRepository,
)
from storage.protocol1_replay_ledger import ReplayAdmission, ReplayStatus
from storage.team_custody_repository import NewTaskCustodyRequest, TeamCustodyRepository
from tests.test_step7a_custody_runtime_and_bridge import (
    INSTALLATION,
    TEAM,
    _FakeClock,
    _FakeJetStream,
    _build_identities,
)

register_expired_delegation_hook()
register_pool_ready_hook()
register_pool_root_finalizer_hook()
register_confirmation_timeout_handback_hook()
register_protocol1_recovery_hooks()

NOW = datetime(2026, 12, 2, 10, 0, 0, tzinfo=timezone.utc)


def _sqlite(tmp_path: Path, name: str) -> StorageSettings:
    return StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / name)))


def _make_delivery(
    trust: object,
    signed: object,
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
        trust=trust,
        receiver=receiver,
        arrived_on=signed.subject,
        now=now,
        replay=lambda _k: None,
    )
    return DurableDelivery(
        verified=verified,
        admission=ReplayAdmission.from_verified(receiver_scope, verified, now=now),
        message=None,
        stored_at=now,
        arrived_on=signed.subject,
    )


@pytest.mark.asyncio
async def test_dispatch_agent_protocol1_outbound_covers_all_step7a_kinds_and_decision43_pool_rejoin(
    tmp_path: Path,
) -> None:
    """Outbound Step 7a dispatch routes every moved agent/pool kind through AgentProtocol1WorkBridge."""

    clock = _FakeClock()
    ids = _build_identities(tmp_path, clock)
    gw_id = ids["gw"]
    root_tok = AuthorityTokenRecord.model_validate(
        root_task_token(
            gw_id,
            team=TEAM,
            person_ref="p-alice11111111111111111",
            root_task_id="root_4c",
            request_id="req_4c",
            issued=clock.now,
        )
    )
    rejoined_types: list[str] = []

    async def _ensure_pool(agent_type: str) -> bool:
        rejoined_types.append(agent_type)
        return True

    closed_tasks: list[str] = []
    bridge = SimpleNamespace(
        send_delegated_task_request=AsyncMock(),
        send_delegated_task_result=AsyncMock(),
        send_task_report=AsyncMock(),
        send_agent_task_question=AsyncMock(),
        send_task_answer=AsyncMock(),
        send_task_claimed=AsyncMock(),
        custody_coordinator=SimpleNamespace(record_task_closed=lambda tid: closed_tasks.append(tid)),
    )
    storage = _sqlite(tmp_path, "outbound_4c.db")
    manager = TaskManager(storage_settings=storage)
    manager.set_owner_identity("lead_1", "TeamArchitect", TEAM, "TeamArchitect")
    # Record a lead escalation turn carrying reply_question_id so its Task(RESPONSE) sends task.answer.
    manager.add_task(
        Task(task_id="esc_q_1", parent_task_id="worker_task_1", task_type=MessageMetaType.REQUEST, problem_statement="Help"),
        MessageHeader(from_agent_id="worker_1", to_routing_path="lead_1", response_routing_key="worker_1"),
        MessageMeta(
            requester_type=RequesterType.AGENT_REQUESTER,
            manager_escalation=ManagerEscalationContext(
                escalation_id="esc_q_1",
                escalation_type="needs_specialist_support",
                source_task_id="worker_task_1",
                source_agent_id="worker_1",
                reply_question_id="esc_q_1",
                reply_worker_agent_id="worker_1",
                reply_worker_task_id="worker_task_1",
            ),
        ),
        owner_person_id="usr_alice",
    )

    agent = SimpleNamespace(
        id="lead_1",
        team_id=TEAM,
        is_team_lead=True,
        named_agent_type="TeamArchitect",
        named_agent_type_queue_map={
            "Researcher": f"{TEAM}_Researcher",
            "TeamArchitect": f"{TEAM}_TeamArchitect",
        },
        known_agents=SimpleNamespace(
            agent_map={"lead_1": SimpleNamespace(is_team_lead=True, named_agent_type="TeamArchitect")}
        ),
        task_manager=manager,
        _protocol1_work_bridge=bridge,
        _protocol1_host=SimpleNamespace(ensure_pool_type_granted=_ensure_pool),
    )

    # 1. Pool Task(REQUEST) -> triggers proactive catalog rejoin + pool dispatch with Decision 43 token.
    pool_env = MessageEnvelope(
        msg_content=Task(task_id="sub_pool_1", parent_task_id="root_4c", task_type=MessageMetaType.REQUEST, problem_statement="Research"),
        msg_header=MessageHeader(from_agent_id="lead_1", to_routing_path=f"{TEAM}_Researcher", response_routing_key="lead_1"),
        msg_meta=MessageMeta(
            to_named_agent_type="Researcher",
            requester_type=RequesterType.AGENT_REQUESTER,
            gateway_context=GatewayContext(canonical_user_id="usr_alice", task_context=root_tok),
        ),
    )
    assert await dispatch_protocol1_outbound(agent, envelope=pool_env, routing_key=f"{TEAM}_Researcher") is True
    assert rejoined_types == ["Researcher"]
    kw = bridge.send_delegated_task_request.await_args.kwargs
    assert kw["target_kind"] == "pool" and kw["target_id"] == "Researcher"
    assert kw["root_task_id"] == "root_4c" and kw["authority"]["bound_to"]["id"] == "root_4c"

    # 2. Named agent Task(REQUEST) -> target_kind="agent".
    named_env = MessageEnvelope(
        msg_content=Task(task_id="sub_named_1", parent_task_id="root_4c", task_type=MessageMetaType.REQUEST, problem_statement="Code"),
        msg_header=MessageHeader(from_agent_id="lead_1", to_routing_path="worker_9", response_routing_key="lead_1"),
        msg_meta=MessageMeta(
            to_agent_name="Coder-9",
            requester_type=RequesterType.AGENT_REQUESTER,
            gateway_context=GatewayContext(canonical_user_id="usr_alice", task_context=root_tok),
        ),
    )
    assert await dispatch_agent_protocol1_outbound(agent, envelope=named_env, routing_key="worker_9") is True
    assert bridge.send_delegated_task_request.await_args.kwargs["target_kind"] == "agent"
    assert bridge.send_delegated_task_request.await_args.kwargs["target_id"] == "worker_9"

    # 3. Standing schedule permit on task.request is refused rather than leaking onto NATS.
    from tests.broker_access_support import broker_scheduler_identity

    sched_id_obj = broker_scheduler_identity(TEAM)
    permit = AuthorityTokenRecord.model_validate(
        schedule_permit_token(
            sched_id_obj,
            team=TEAM,
            schedule_id="sched_local_1",
            person_ref="p-alice11111111111111111",
            issued=clock.now,
        )
    )
    permit_env = MessageEnvelope(
        msg_content=Task(task_id="sub_bad_permit", parent_task_id="root_4c", task_type=MessageMetaType.REQUEST, problem_statement="Bad"),
        msg_header=MessageHeader(from_agent_id="lead_1", to_routing_path="worker_9", response_routing_key="lead_1"),
        msg_meta=MessageMeta(
            requester_type=RequesterType.AGENT_REQUESTER,
            gateway_context=GatewayContext(
                canonical_user_id="usr_alice",
                schedule_run=ScheduleRunIdentityV1(
                    context_id="schedule_run_abc",
                    started_at_utc=clock.now,
                    permit=permit,
                ),
            ),
        ),
    )
    with pytest.raises(RuntimeError, match="standing schedule permit"):
        await dispatch_agent_protocol1_outbound(agent, envelope=permit_env, routing_key="worker_9")

    # 4. Lead Task(RESPONSE) for an escalation turn with reply_question_id sends task.answer (C03).
    esc_reply_env = MessageEnvelope(
        msg_content=Task(
            task_id="esc_q_1",
            parent_task_id="worker_task_1",
            task_type=MessageMetaType.RESPONSE,
            problem_statement="Help",
            answer="Use the staging endpoint.",
        ),
        msg_header=MessageHeader(from_agent_id="lead_1", to_routing_path="worker_1", response_routing_key="lead_1"),
        msg_meta=MessageMeta(requester_type=RequesterType.AGENT_REQUESTER),
    )
    assert await dispatch_agent_protocol1_outbound(agent, envelope=esc_reply_env, routing_key="worker_1") is True
    bridge.send_task_answer.assert_awaited_once()
    ans_kw = bridge.send_task_answer.await_args.kwargs
    assert (ans_kw["recipient_agent_id"], ans_kw["question_id"], ans_kw["task_id"], ans_kw["text"]) == (
        "worker_1",
        "esc_q_1",
        "worker_task_1",
        "Use the staging endpoint.",
    )
    assert bridge.send_delegated_task_result.await_count == 0

    # 5. Ordinary delegated Task(RESPONSE) sends task.result and closes coordinator state.
    res_env = MessageEnvelope(
        msg_content=Task(
            task_id="sub_done_1",
            parent_task_id="root_4c",
            task_type=MessageMetaType.RESPONSE,
            problem_statement="Done",
            answer="Result payload",
        ),
        msg_header=MessageHeader(from_agent_id="worker_1", to_routing_path="lead_1", response_routing_key="worker_1"),
        msg_meta=MessageMeta(requester_type=RequesterType.AGENT_REQUESTER),
    )
    assert await send_agent_outbound(agent, message=res_env, routing_key="lead_1") is None
    bridge.send_delegated_task_result.assert_awaited_once()
    assert closed_tasks == ["sub_done_1"]

    # 6. worker_result -> task.report, blocking manager_escalation -> task.question, AAR -> task.report(lessons),
    #    TaskQuery(REQUEST/RESPONSE) -> task.question/task.answer, DelegatedTaskClaimedV1 -> task.claimed.
    wr_env = MessageEnvelope(
        msg_content=Task(task_id="worker_report_1", parent_task_id="sub_w1", task_type=MessageMetaType.REQUEST, problem_statement="Audit summary"),
        msg_header=MessageHeader(from_agent_id="worker_1", to_routing_path=f"{TEAM}_TeamArchitect"),
        msg_meta=MessageMeta(
            requester_type=RequesterType.AGENT_REQUESTER,
            is_response_requested=False,
            manager_escalation=ManagerEscalationContext(
                escalation_id="worker_report_1",
                escalation_type="worker_result",
                source_task_id="sub_w1",
            ),
        ),
    )
    assert await dispatch_agent_protocol1_outbound(agent, envelope=wr_env, routing_key=f"{TEAM}_TeamArchitect") is True
    assert bridge.send_task_report.await_args.kwargs["recipient_agent_id"] == "lead_1"
    assert bridge.send_task_report.await_args.kwargs["worker_result_task"].task_id == "worker_report_1"

    esc_env = MessageEnvelope(
        msg_content=Task(task_id="esc_block_1", parent_task_id="sub_w1", task_type=MessageMetaType.REQUEST, problem_statement="Need help"),
        msg_header=MessageHeader(from_agent_id="worker_1", to_routing_path=f"{TEAM}_TeamArchitect"),
        msg_meta=MessageMeta(
            requester_type=RequesterType.AGENT_REQUESTER,
            manager_escalation=ManagerEscalationContext(
                escalation_id="esc_block_1",
                escalation_type="needs_specialist_support",
                source_task_id="sub_w1",
                target_specialist_type="Coder",
            ),
        ),
    )
    assert await dispatch_agent_protocol1_outbound(agent, envelope=esc_env, routing_key=f"{TEAM}_TeamArchitect") is True
    assert bridge.send_agent_task_question.await_args.kwargs["recipient_agent_id"] == "lead_1"
    assert bridge.send_agent_task_question.await_args.kwargs["escalation_task"].task_id == "esc_block_1"

    aar_env = MessageEnvelope(
        msg_content=AfterActionReport(
            report_id="aar_1",
            source_task_id="sub_w1",
            parent_task_id="root_4c",
            summary="Lesson learned",
        ),
        msg_header=MessageHeader(from_agent_id="worker_1", to_routing_path="lead_1"),
        msg_meta=MessageMeta(requester_type=RequesterType.AGENT_REQUESTER),
    )
    assert await dispatch_agent_protocol1_outbound(agent, envelope=aar_env, routing_key="lead_1") is True
    assert bridge.send_task_report.await_args.kwargs["lessons_report"].report_id == "aar_1"

    q_req_env = MessageEnvelope(
        msg_content=TaskQuery(task_query_id="query_1", query_type=MessageMetaType.REQUEST, parent_task_id="sub_w1", message="Which env?"),
        msg_header=MessageHeader(from_agent_id="worker_1", to_routing_path="lead_1"),
        msg_meta=MessageMeta(requester_type=RequesterType.AGENT_REQUESTER),
    )
    assert await dispatch_agent_protocol1_outbound(agent, envelope=q_req_env, routing_key="lead_1") is True
    assert bridge.send_agent_task_question.await_args.kwargs["query"].task_query_id == "query_1"

    q_res_env = MessageEnvelope(
        msg_content=TaskQuery(
            task_query_id="query_1",
            query_type=MessageMetaType.RESPONSE,
            parent_task_id="sub_w1",
            message="Staging",
            selected_choice_ids=["staging"],
        ),
        msg_header=MessageHeader(from_agent_id="lead_1", to_routing_path="worker_1"),
        msg_meta=MessageMeta(requester_type=RequesterType.AGENT_REQUESTER),
    )
    assert await dispatch_agent_protocol1_outbound(agent, envelope=q_res_env, routing_key="worker_1") is True
    assert bridge.send_task_answer.await_args.kwargs["question_id"] == "query_1"
    assert bridge.send_task_answer.await_args.kwargs["selected_choice_ids"] == ["staging"]

    claim_env = MessageEnvelope(
        msg_content=DelegatedTaskClaimedV1(
            claim_id="claim_1",
            team_id=TEAM,
            task_id="sub_w1",
            parent_task_id="root_4c",
            worker_agent_id="worker_1",
            claimed_at_utc=clock.now,
        ),
        msg_header=MessageHeader(from_agent_id="worker_1", to_routing_path="lead_1"),
        msg_meta=MessageMeta(requester_type=RequesterType.AGENT_REQUESTER),
    )
    assert await dispatch_agent_protocol1_outbound(agent, envelope=claim_env, routing_key="lead_1") is True
    bridge.send_task_claimed.assert_awaited_once()


@pytest.mark.asyncio
async def test_build_agent_protocol1_work_bridge_step7a_handshake_escalation_and_handback_cap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Live build_agent_protocol1_work_bridge enforces awaiting_custody handshake, zero legacy writes,
    blocking escalation task.question/task.answer round-trip, terminal report provenance, and handback redispatch cap."""

    import json


    from access_control.authority_verifier import AuthorityTokenVerifier
    from custom_messages.wire.encoding import format_timestamp
    from custom_transport.protocol1.state_records import sign_state
    from tests.test_turn_action_outbox import _make_agent

    clock = _FakeClock()
    ids = _build_identities(tmp_path, clock)
    trust = ids["trust"]
    gw_id = ids["gw"]
    lead_id = ids["lead"]
    lead_agent_id = ids["lead_agent"]
    w1_id = ids["worker"]
    pool_type = ids["worker_agent_type"]
    ts_id = ids["ts"]
    # Register a second worker session worker_2 on the same worker host for spoof/non-holder checks.
    w2_session = sign_state(
        {
            "record": "agent_session",
            "protocol": "1.0-pre",
            "key": f"session.{INSTALLATION}.{TEAM}.s-worker-2",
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
                "session": "s-worker-2",
                "installation": INSTALLATION,
                "team": TEAM,
                "agent": "worker_2",
                "agent_type": pool_type,
                "agent_role": "worker",
                "runtime": w1_id.certificate.runtime,
                "placement_revision": 1,
                "started_at": format_timestamp(clock.now),
                "ends_at": format_timestamp(clock.now + timedelta(days=7)),
            },
        },
        ts_id.keys.application_key,
    )
    trust.add(json.dumps(w2_session, separators=(",", ":")).encode("utf-8"), now=clock.now)
    w2_id = w1_id.with_session("worker_2", "s-worker-2")
    storage = _sqlite(tmp_path, "bridge_4c.db")
    access_repo = AccessRepository(storage)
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
    verifier = AuthorityTokenVerifier(
        trust=trust,
        installation=INSTALLATION,
        people=access_repo,
    )
    team_custody = TeamCustodyRepository(storage)
    del_repo = DelegatedTaskRepository(storage)

    # Set up real worker agent + bridge (emit_claim_on_admit=True).
    worker_tm = TaskManager(storage_settings=storage)
    worker_tm.runtime_state_store.set_authority_verifier(verifier)
    worker_tm.set_owner_identity("worker_1", "Researcher-1", TEAM, pool_type)
    worker_agent = _make_agent(tmp_path / "worker", task_manager=worker_tm)
    worker_agent._authority_verifier = verifier
    worker_agent.team_id = TEAM
    worker_agent.named_agent_type = pool_type
    worker_agent.id = "worker_1"
    worker_agent.is_team_lead = False
    worker_agent._worker_ready = True
    monkeypatch.setattr(worker_agent, "_refresh_self_agent_state", AsyncMock())
    worker_js = _FakeJetStream()
    worker_host = SimpleNamespace(
        team=TEAM,
        profile=SimpleNamespace(runtime=w1_id.runtime),
        host=SimpleNamespace(identity=w1_id, nc=SimpleNamespace(jetstream=lambda: worker_js)),
        loop=None,
    )
    worker_admitted: list[int] = []
    worker_bridge = build_agent_protocol1_work_bridge(
        worker_agent,
        worker_host,
        inbox_ready=lambda: True,
        on_admitted=lambda: worker_admitted.append(1),
    )
    assert worker_bridge._pool_agent_type == pool_type
    assert worker_bridge._emit_claim_on_admit is True

    # 1. Deliver a Decision 43 pool task.request (NO authority token on pool primary).
    pool_req_signed = sign_durable_frame(
        identity=lead_id,
        kind="task.request",
        team=TEAM,
        body={
            "task_id": "sub_4c_1",
            "instructions": "Analyze logs",
            "target": {"kind": "pool", "id": pool_type},
            "work": {
                "origin": "delegation",
                "reply_to": {"target": "agent", "id": lead_agent_id},
                "root_task_id": "root_4c_1",
                "parent_task_id": "root_4c_1",
                "topology": "hub_and_spoke",
            },
        },
        audience={"installation": INSTALLATION, "team": TEAM, "target": "pool", "id": pool_type},
        agent=lead_agent_id,
        issued_at=clock.now,
    )
    pool_delivery = _make_delivery(
        trust,
        pool_req_signed,
        receiver=Receiver(INSTALLATION, TEAM, "pool", pool_type, w1_id.runtime, agent_role="worker"),
        receiver_scope=f"agent:{TEAM}:worker_1",
        now=clock.now,
    )
    assert await worker_bridge.handle_pool_delivery(pool_delivery) is ReplayStatus.NEW
    info = worker_tm.get_task_info("sub_4c_1")
    assert info is not None
    assert info.protocol1_custody is True
    assert info.awaiting_custody is True
    # Must NOT have woken execution before custody.confirmed, and ZERO legacy runtime_task_custody writes!
    assert worker_admitted == []
    assert worker_tm.get_next_task_to_process() is None
    assert worker_tm.runtime_state_store._repository.get_task_custody(TEAM, ["sub_4c_1"]) == {}
    # Emitted task.claimed (copy to work.team + primary to work.control.lead_1).
    assert any(".work.team" in subj for subj, _, _ in worker_js.published)

    # 2. Deliver custody.confirmed with Decision 43 authority token -> unblocks execution & attaches owner!
    root_tok = root_task_token(
        gw_id,
        team=TEAM,
        person_ref="p-alice11111111111111111",
        root_task_id="root_4c_1",
        request_id="req_4c_1",
        issued=clock.now,
    )
    conf_signed = sign_durable_frame(
        identity=ts_id,
        kind="custody.confirmed",
        team=TEAM,
        body={
            "task_id": "sub_4c_1",
            "custody_token": 1,
            "sequence": 1,
            "reason": "claimed",
            "custody_window": {"renewed_by": "host_record", "seconds": 300},
        },
        audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "worker_1"},
        authority=root_tok,
        issued_at=clock.now,
    )
    conf_delivery = _make_delivery(
        trust,
        conf_signed,
        receiver=Receiver(INSTALLATION, TEAM, "agent", "worker_1", w1_id.runtime, agent_role="worker"),
        receiver_scope=f"agent:{TEAM}:worker_1",
        now=clock.now,
    )
    assert await worker_bridge.handle_control_delivery(conf_delivery) is ReplayStatus.NEW
    info_after = worker_tm.get_task_info("sub_4c_1")
    assert info_after is not None and info_after.awaiting_custody is False
    assert info_after.custody_token == 1 and info_after.owner_person_id == "usr_alice"
    assert info_after.meta.gateway_context.task_context.bound_to.id == "root_4c_1"
    assert worker_admitted == [1]

    # 3. Blocking manager_escalation task.question -> lead admits turn with reply_question_id ->
    #    lead's task.answer completes the worker's pending escalation subtask while non-lead spoof is refused!
    worker_tm.add_task(
        Task(task_id="esc_sub_1", parent_task_id="sub_4c_1", task_type=MessageMetaType.REQUEST, problem_statement="Need advice"),
        MessageHeader(from_agent_id="worker_1", to_routing_path=lead_agent_id, response_routing_key="worker_1"),
        MessageMeta(
            requester_type=RequesterType.AGENT_REQUESTER,
            manager_escalation=ManagerEscalationContext(
                escalation_id="esc_sub_1",
                escalation_type="needs_specialist_support",
                source_task_id="sub_4c_1",
                target_specialist_type="Coder",
            ),
        ),
        owner_person_id="usr_alice",
    )
    # Non-lead worker_2 trying to answer worker_1's escalation subtask is refused with not_holder.
    spoof_ans = sign_durable_frame(
        identity=w2_id,
        kind="task.answer",
        team=TEAM,
        body={"question_id": "esc_sub_1", "task_id": "sub_4c_1", "text": "Spoofed answer"},
        audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "worker_1"},
        agent="worker_2",
        issued_at=clock.now,
    )
    with pytest.raises(DeliveryRefused) as spoof_exc:
        await worker_bridge.handle_inbox_delivery(
            _make_delivery(
                trust,
                spoof_ans,
                receiver=Receiver(INSTALLATION, TEAM, "agent", "worker_1", w1_id.runtime, agent_role="worker"),
                receiver_scope=f"agent:{TEAM}:worker_1",
                now=clock.now,
            )
        )
    assert spoof_exc.value.reason == "not_holder"

    # Real lead task.answer is accepted and synthesized as Task(RESPONSE, task_id="esc_sub_1") in deferred_inbox!
    lead_ans = sign_durable_frame(
        identity=lead_id,
        kind="task.answer",
        team=TEAM,
        body={"question_id": "esc_sub_1", "task_id": "sub_4c_1", "text": "Proceed with plan B."},
        audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "worker_1"},
        agent=lead_agent_id,
        issued_at=clock.now,
    )
    assert await worker_bridge.handle_inbox_delivery(
        _make_delivery(
            trust,
            lead_ans,
            receiver=Receiver(INSTALLATION, TEAM, "agent", "worker_1", w1_id.runtime, agent_role="worker"),
            receiver_scope=f"agent:{TEAM}:worker_1",
            now=clock.now,
        )
    ) is ReplayStatus.NEW
    assert len(worker_agent.deferred_inbox.messages) == 1
    synth = worker_agent.deferred_inbox.messages[0].msg_content
    assert isinstance(synth, Task) and synth.task_type == MessageMetaType.RESPONSE
    assert synth.task_id == "esc_sub_1" and synth.parent_task_id == "sub_4c_1" and synth.answer == "Proceed with plan B."

    # 4. Lead-side bridge: task.question -> admits lead escalation turn carrying reply_question_id;
    #    terminal task.report (worker_result) verifies scrubbed terminal custody provenance; non-holder refused!
    lead_tm = TaskManager(storage_settings=storage)
    lead_tm.runtime_state_store.set_authority_verifier(verifier)
    lead_tm.set_owner_identity(lead_agent_id, "Lead", TEAM, "TeamArchitect")
    lead_tm.add_task(
        Task(task_id="root_4c_1", task_type=MessageMetaType.REQUEST, problem_statement="Root"),
        MessageHeader(from_agent_id="gateway", to_routing_path=lead_agent_id),
        MessageMeta(
            requester_type=RequesterType.USER_REQUESTER,
            conversation_id="conv_4c",
            gateway_context=GatewayContext(
                canonical_user_id="usr_alice",
                delivery_ref="edge:web:1",
                task_context=AuthorityTokenRecord.model_validate(root_tok),
            ),
        ),
        owner_person_id="usr_alice",
    )
    lead_tm.add_subtask(
        "root_4c_1",
        Task(task_id="sub_4c_1", parent_task_id="root_4c_1", task_type=MessageMetaType.REQUEST, problem_statement="Sub"),
        MessageHeader(from_agent_id=lead_agent_id, to_routing_path=f"{TEAM}_{pool_type}", response_routing_key=lead_agent_id),
        MessageMeta(
            requester_type=RequesterType.AGENT_REQUESTER,
            to_named_agent_type=pool_type,
            gateway_context=GatewayContext(
                canonical_user_id="usr_alice",
                task_context=AuthorityTokenRecord.model_validate(root_tok),
            ),
        ),
    )
    team_custody.record_task_request_copy(
        NewTaskCustodyRequest(
            team_id=TEAM,
            task_id="sub_4c_1",
            root_task_id="root_4c_1",
            parent_task_id="root_4c_1",
            request_id="req_4c_1",
            task_number=1,
            origin="delegation",
            requester_id=lead_agent_id,
            requester_target="agent",
            target_kind="pool",
            target_id=pool_type,
            dispatch_message_id="msg_req_4c",
            authority_token=root_tok,
            person_ref="p-alice11111111111111111",
            schedule_id=None,
            objective_id=None,
            copy_expires_at=clock.now + timedelta(minutes=10),
            now=clock.now,
        )
    )
    team_custody.process_claim(
        team_id=TEAM,
        task_id="sub_4c_1",
        claimant_agent_id="worker_1",
        claimant_runtime_id=w1_id.runtime,
        claimant_agent_type=pool_type,
        claimant_roles=frozenset({"worker_host"}),
        claimant_agent_types=frozenset({pool_type}),
        claimant_session_role="worker",
        custody_window={"renewed_by": "host_record", "seconds": 300},
        now=clock.now,
    )
    lead_inbox = DeferredMessageInbox(
        owner=DeferredInboxOwner(agent_id=lead_agent_id, agent_name="Lead", team_id=TEAM, named_agent_type="TeamArchitect"),
        repository=lead_tm.runtime_state_store._repository,
        is_execution_cancelled=AsyncMock(return_value=False),
        logger=logging.getLogger("test.4c.lead_inbox"),
    )
    lead_agent = SimpleNamespace(
        id=lead_agent_id,
        name="Lead",
        team_id=TEAM,
        is_team_lead=True,
        named_agent_type="TeamArchitect",
        task_manager=lead_tm,
        deferred_inbox=lead_inbox,
        _logger=logging.getLogger("test.4c.lead"),
    )
    lead_host = SimpleNamespace(
        team=TEAM,
        profile=SimpleNamespace(runtime=lead_id.runtime),
        host=SimpleNamespace(identity=lead_id, nc=None),
        loop=None,
    )
    lead_admitted: list[int] = []
    lead_bridge = build_agent_protocol1_work_bridge(
        lead_agent,
        lead_host,
        inbox_ready=lambda: True,
        on_admitted=lambda: lead_admitted.append(1),
    )

    # Worker sends blocking task.question(help) -> lead admits escalation turn with reply_question_id.
    q_signed = sign_durable_frame(
        identity=w1_id,
        kind="task.question",
        team=TEAM,
        body={
            "question_id": "esc_from_w1",
            "task_id": "sub_4c_1",
            "sequence": 1,
            "text": "Need coder specialist",
            "can_answer": "lead",
            "purpose": {"type": "help", "agent_type": "Coder"},
        },
        audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": lead_agent_id},
        agent="worker_1",
        issued_at=clock.now,
    )
    assert await lead_bridge.handle_inbox_delivery(
        _make_delivery(
            trust,
            q_signed,
            receiver=Receiver(INSTALLATION, TEAM, "agent", lead_agent_id, lead_id.runtime, agent_role="lead"),
            receiver_scope=f"lead:{TEAM}",
            now=clock.now,
        )
    ) is ReplayStatus.NEW
    q_env = lead_inbox.messages[-1]
    assert isinstance(q_env.msg_content, Task) and q_env.msg_content.task_id == "esc_from_w1"
    esc_meta = q_env.msg_meta.manager_escalation
    assert esc_meta.reply_question_id == "esc_from_w1"
    assert esc_meta.reply_worker_agent_id == "worker_1"
    assert esc_meta.reply_worker_task_id == "sub_4c_1"
    assert q_env.msg_meta.gateway_context.canonical_user_id == "usr_alice"

    # Non-holder worker_2 sending task.report is refused with not_holder.
    bad_rep = sign_durable_frame(
        identity=w2_id,
        kind="task.report",
        team=TEAM,
        body={
            "report_id": "rep_spoof",
            "task_id": "sub_4c_1",
            "sequence": 1,
            "for_person": True,
            "summary": "Spoofed report",
            "kind": {"type": "worker_result", "text": "Spoof"},
        },
        audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": lead_agent_id},
        agent="worker_2",
        issued_at=clock.now,
    )
    with pytest.raises(DeliveryRefused) as bad_rep_exc:
        await lead_bridge.handle_control_delivery(
            _make_delivery(
                trust,
                bad_rep,
                receiver=Receiver(INSTALLATION, TEAM, "agent", lead_agent_id, lead_id.runtime, agent_role="lead"),
                receiver_scope=f"lead:{TEAM}",
                now=clock.now,
            )
        )
    assert bad_rep_exc.value.reason == "not_holder"

    # 5. Requester confirmation-timeout handback redispatches up to cap, then fails subtask + wakes parent via owned task.
    from custom_agents.delegated_work_runtime import record_publication

    record_publication(
        lead_agent,
        subtask_id="sub_4c_1",
        parent_task_id="root_4c_1",
        named_agent_type=pool_type,
        target_agent_name=None,
        publish_sequence=None,
    )
    sent_redispatches: list[MessageEnvelope] = []
    resumed_parents: list[str] = []

    async def _capture_send(**kwargs):
        sent_redispatches.append(kwargs["message"])

    async def _resume_parent(pid: str) -> None:
        resumed_parents.append(pid)

    owned: set[asyncio.Task[None]] = set()
    lead_for_hb = SimpleNamespace(
        id=lead_agent_id,
        team_id=TEAM,
        named_agent_type="TeamArchitect",
        named_agent_type_queue_map={pool_type: f"{TEAM}_{pool_type}"},
        schedule_workers={},
        task_manager=lead_tm,
        team_comms=SimpleNamespace(send_message=_capture_send),
        _resume_parent_task_if_ready=_resume_parent,
        _owned_tasks=owned,
        _should_exit=asyncio.Event(),
        _logger=logging.getLogger("test.4c.hb"),
    )
    for attempt in range(1, 4):
        outcome = await handle_protocol1_confirmation_timeout_handback(
            lead_for_hb,
            task_id="sub_4c_1",
            handback_id=f"hb_{attempt}",
            prior_holder_agent_id="worker_1",
            reason="custody_confirmation_timeout",
            already_requeued=True,
        )
        assert outcome == "redispatched"
    assert len(sent_redispatches) == 3
    assert sent_redispatches[-1].msg_meta.redispatch_notice.prior_disposition == "not_started"

    # 4th confirmation timeout exceeds cap (default 3) -> fails subtask and wakes parent via start_owned_task.
    cap_outcome = await handle_protocol1_confirmation_timeout_handback(
        lead_for_hb,
        task_id="sub_4c_1",
        handback_id="hb_4",
        prior_holder_agent_id="worker_1",
        reason="custody_confirmation_timeout",
        already_requeued=True,
    )
    assert cap_outcome == "failed_cap_reached"
    assert lead_tm.get_task_info("sub_4c_1").state == ProgressState.FAILED
    assert del_repo.get(TEAM, "sub_4c_1").status == DELEGATED_FAILED
    if owned:
        await asyncio.gather(*list(owned))
    assert resumed_parents == ["root_4c_1"]
    await worker_bridge._custody_coordinator.close()


@pytest.mark.asyncio
async def test_per_run_root_task_token_alignment_for_heartbeats_internal_improvement_and_memory_review(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C04: _verify_signed_reply enforces expected_root_task_id, sign_system_run_async(require_wire_token=True)
    bypasses standing permits, and sign_memory_review_for_protocol1 requests claim_purpose='lead_memory_review'."""

    from tests.broker_access_support import broker_person_ref
    from tests.scheduled_run_support import (
        ANN,
        SCHEDULE_ID,
        TEAM as SCHED_TEAM,
        build_world,
        claim,
        issue_permits,
        record_ann,
        save_schedule,
    )

    world = build_world(tmp_path, monkeypatch)
    record_ann(world, PersonStanding.ACTIVE, ("member",))
    save_schedule(world)
    issue_permits(world)

    # 1. _verify_signed_reply rejects a token whose bound_to.id disagrees with expected_root_task_id.
    claimed = claim(world)
    worker = SimpleNamespace(id="worker_1", team_id=SCHED_TEAM, _authority_verifier=world.verifier)
    tok = root_task_token(
        world.scheduler_state["identity"],
        team=SCHED_TEAM,
        root_task_id="task_wrong_root",
        request_id="req_sched_1",
        person_ref=broker_person_ref(ANN),
        schedule_id=SCHEDULE_ID,
        issued=datetime.now(timezone.utc),
    )
    reply = {"outcome": "ok", "system_work": False, "authority": tok}
    assert (
        _verify_signed_reply(
            worker,
            reply,
            expected_schedule_id=SCHEDULE_ID,
            expected_person_id=ANN,
            expected_root_task_id="task_expected_root",
        )
        == NOT_STARTED_REPLY_MISMATCH
    )
    verified_ok = _verify_signed_reply(
        worker,
        reply,
        expected_schedule_id=SCHEDULE_ID,
        expected_person_id=ANN,
        expected_root_task_id="task_wrong_root",
    )
    assert isinstance(verified_ok, AuthorityTokenRecord) and verified_ok.bound_to.id == "task_wrong_root"

    # 2. sign_system_run_async(require_wire_token=True) skips standing permit and passes root_task_id.
    asked: list[dict] = []

    async def _fake_ask_scheduler(_agent, kind: str, body: dict, **_kw):
        asked.append({"kind": kind, "body": dict(body)})
        is_mem = body.get("claim_purpose") == "lead_memory_review"
        return {
            "outcome": "ok",
            "system_work": not is_mem,
            "authority": root_task_token(
                world.scheduler_state["identity"],
                team=SCHED_TEAM,
                root_task_id=str(body["root_task_id"]),
                request_id="req_wire_1",
                person_ref=broker_person_ref(ANN) if is_mem else None,
                schedule_id=str(body["scheduled_job_id"]),
                issued=datetime.now(timezone.utc),
            ),
        }

    monkeypatch.setattr("custom_agents.scheduled_run_contexts.ask_scheduler", _fake_ask_scheduler)
    sys_meta = MessageMeta(conversation_id="conv_sys")
    sys_agent = SimpleNamespace(
        id="lead_1",
        team_id=SCHED_TEAM,
        _schedule_store=world.store,
        _authority_verifier=world.verifier,
    )
    ok_sys = await sign_system_run_async(
        sys_agent,
        sys_meta,
        schedule_id=SCHEDULE_ID,
        claim_token=claimed["claim_token"],
        root_task_id="task_ii_wire_1",
        require_wire_token=True,
    )
    assert ok_sys is True
    assert sys_meta.gateway_context.schedule_run is None
    assert sys_meta.gateway_context.task_context.bound_to.id == "task_ii_wire_1"
    assert asked[-1]["body"]["root_task_id"] == "task_ii_wire_1"

    # 3. sign_memory_review_for_protocol1 uses claim_purpose='lead_memory_review' without claim_token.
    from custom_messages.system_schedules import STALE_CONVERSATION_SCHEDULE_NAME_PREFIX

    mem_sched_id = "sched_mem_review_ann"
    world.store.add(
        ScheduledMessage(
            schedule_id=mem_sched_id,
            schedule_name=f"{STALE_CONVERSATION_SCHEDULE_NAME_PREFIX}{ANN}",
            management_class=ScheduleManagementClass.SYSTEM,
            system_schedule_kind=SystemScheduleKind.MEMORY_REVIEW_STALE_CONVERSATIONS,
            payload=Task(task_id="task_mem_tpl", task_type=MessageMetaType.REQUEST, problem_statement="Review"),
            payload_header=MessageHeader(from_agent_id="lead_1", to_routing_path="lead_1"),
            payload_meta=MessageMeta(gateway_context=GatewayContext(canonical_user_id=ANN)),
            interval_ms=3_600_000,
            next_fire_at=(datetime.now(timezone.utc) + timedelta(hours=1)).isoformat(),
        ),
        claim_team_id=SCHED_TEAM,
        claim_named_agent_type="TeamArchitect",
    )
    lead_mem_agent = SimpleNamespace(
        id="lead_1",
        team_id=SCHED_TEAM,
        task_manager=world.tasks,
        _schedule_store=world.store,
        _authority_verifier=world.verifier,
    )
    signed_mem = await sign_memory_review_for_protocol1(
        lead_mem_agent,
        MessageMeta(conversation_id="conv_ann"),
        person_id=ANN,
        review_job_id="job_1",
        root_task_id="task_mem_wire_1",
    )
    assert signed_mem is not None
    assert signed_mem.gateway_context.schedule_run is None
    assert signed_mem.gateway_context.task_context.bound_to.id == "task_mem_wire_1"
    assert asked[-1]["body"]["claim_purpose"] == "lead_memory_review"
    assert "claim_token" not in asked[-1]["body"]
    assert asked[-1]["body"]["root_task_id"] == "task_mem_wire_1"


@pytest.mark.asyncio
async def test_legacy_nats_publish_and_inbound_refuse_all_moved_7a_classes_while_preserving_7b_8_9() -> None:
    """A5: Both NatsTransportAdapter.publish and _is_legacy_moved_gateway_delivery refuse all 11 moved
    Step 6a/6b/7a wrapper classes while keeping Step 7b, Step 8, and Step 9 classes working."""

    adapter = NatsTransportAdapter(
        config=NatsTransportConfig(servers=["nats://127.0.0.1:4222"]),
        mapper=NatsSubjectMapper(team_id=TEAM, named_agent_type_queue_map={"Researcher": f"{TEAM}_Researcher"}),
    )
    adapter._nc = SimpleNamespace(is_connected=True)
    adapter.publish_subject = AsyncMock()

    moved_contents = [
        Task(task_id="t1", parent_task_id="r1", task_type=MessageMetaType.REQUEST, problem_statement="Sub"),
        Task(task_id="t1", parent_task_id="r1", task_type=MessageMetaType.RESPONSE, problem_statement="Sub", answer="Ok"),
        TaskQuery(task_query_id="q1", query_type=MessageMetaType.REQUEST, parent_task_id="t1", message="Ask"),
        TaskQuery(task_query_id="q1", query_type=MessageMetaType.RESPONSE, parent_task_id="t1", message="Ans"),
        AfterActionReport(report_id="r1", source_task_id="t1", parent_task_id="r1", summary="Lesson"),
        DelegatedTaskClaimedV1(
            claim_id="c1", team_id=TEAM, task_id="t1", parent_task_id="r1", worker_agent_id="w1", claimed_at_utc=NOW
        ),
        UserNotification(text="Hi"),
        SecureCredentialCollectionRequest(service_name="GH", credential_key="gh", purpose="Auth", parent_task_id="t1"),
        SecureCredentialCollectionResult(
            credential_request_id="cr1", status="credential_unavailable", credential_key="gh", service_name="GH", parent_task_id="t1"
        ),
        SignupAutomationRequest(service_name="GH", signup_url="https://gh.test", credential_key="gh", parent_task_id="t1"),
        SignupAutomationResult(
            signup_request_id="sr1", status="signup_completed", credential_key="gh", service_name="GH", parent_task_id="t1"
        ),
        ToolSetupRequestV1(parent_task_id="t1", tool_id="cli:gh", kind="sign_in", owner="person", reason="Sign in"),
        ToolSetupResultV1(
            setup_request_id="ts1", status="completed", parent_task_id="t1", tool_id="cli:gh", kind="sign_in", owner="person"
        ),
    ]
    for content in moved_contents:
        env = MessageEnvelope(
            msg_content=content,
            msg_header=MessageHeader(from_agent_id="lead_1", to_routing_path="worker_1"),
            msg_meta=MessageMeta(requester_type=RequesterType.AGENT_REQUESTER),
        )
        assert _is_legacy_moved_gateway_delivery(content, env.msg_meta, env.msg_header, is_team_lead=False) is True
        assert _is_legacy_moved_gateway_delivery(content, env.msg_meta, env.msg_header, is_team_lead=True) is True
        with pytest.raises(RuntimeError, match="moved to protocol 1"):
            await adapter.publish(envelope=env, routing_key="worker_1")
    assert adapter.publish_subject.await_count == 0

    # Step 7b moved non-operational ControlInstruction and non-operational agent-to-agent TaskSteering to protocol 1.
    from custom_messages.contracts.control_v1 import Instruction

    moved_7b_contents = [
        TaskSteering(steering_type=TaskSteeringType.PROACTIVE_GUIDANCE, target_task_id="r1"),
        ControlInstruction(type=ControlType.CONTROL_MSG, instruction=Instruction(instruction="stop")),
    ]
    for content in moved_7b_contents:
        env = MessageEnvelope(
            msg_content=content,
            msg_header=MessageHeader(from_agent_id="lead_1", to_routing_path="worker_1"),
            msg_meta=MessageMeta(requester_type=RequesterType.AGENT_REQUESTER),
        )
        assert _is_legacy_moved_gateway_delivery(content, env.msg_meta, env.msg_header, is_team_lead=False) is True
        with pytest.raises(RuntimeError, match="moved to protocol 1"):
            await adapter.publish(envelope=env, routing_key="worker_1")
    assert adapter.publish_subject.await_count == 0

    # Step 9 (AccessRequestResolvedV1) moved to protocol 1 and is refused on legacy subjects.
    moved_step9_env = MessageEnvelope(
        msg_content=AccessRequestResolvedV1(message_id="m_1", request_id="ar_1", team_id=TEAM),
        msg_header=MessageHeader(from_agent_id="gateway", to_routing_path="worker_1"),
        msg_meta=MessageMeta(requester_type=RequesterType.AGENT_REQUESTER),
    )
    assert _is_legacy_moved_gateway_delivery(
        moved_step9_env.msg_content, moved_step9_env.msg_meta, moved_step9_env.msg_header, is_team_lead=False
    ) is True
    with pytest.raises(RuntimeError, match="moved to protocol 1"):
        await adapter.publish(envelope=moved_step9_env, routing_key="worker_1")
    assert adapter.publish_subject.await_count == 0

    # Step 10 (ScheduledMessage) remains allowed.
    from custom_messages.contracts.schedule_v1 import ScheduledMessage

    preserved_contents = [
        ScheduledMessage(
            schedule_id="sched_1",
            payload=Task(task_id="t_sched", task_type=MessageMetaType.REQUEST, problem_statement="run"),
        ),
    ]
    for content in preserved_contents:
        env = MessageEnvelope(
            msg_content=content,
            msg_header=MessageHeader(from_agent_id="lead_1", to_routing_path="worker_1"),
            msg_meta=MessageMeta(requester_type=RequesterType.AGENT_REQUESTER),
        )
        assert _is_legacy_moved_gateway_delivery(content, env.msg_meta, env.msg_header, is_team_lead=False) is False
        await adapter.publish(envelope=env, routing_key="worker_1")
    assert adapter.publish_subject.await_count == len(preserved_contents)

    # Step 8 moved TaskSteering and deleted .operational (Decision 68): both are now refused!
    gw_reply_env = MessageEnvelope(
        msg_content=TaskSteering(steering_type=TaskSteeringType.STATUS, target_task_id="r1"),
        msg_header=MessageHeader(from_agent_id="lead_1", to_routing_path=f"{TEAM}_gateway_response"),
        msg_meta=MessageMeta(requester_type=RequesterType.AGENT_REQUESTER),
    )
    with pytest.raises(RuntimeError, match="moved to protocol 1"):
        await adapter.publish(envelope=gw_reply_env, routing_key=f"{TEAM}_gateway_response")
    op_env = MessageEnvelope(
        msg_content=TaskSteering(steering_type=TaskSteeringType.INTERRUPT_REQUEST, target_task_id="r1"),
        msg_header=MessageHeader(from_agent_id="gateway", to_routing_path="lead_1"),
        msg_meta=MessageMeta(requester_type=RequesterType.USER_REQUESTER),
    )
    assert _is_legacy_moved_gateway_delivery(
        op_env.msg_content, op_env.msg_meta, op_env.msg_header, transport_subject=f"{TEAM}.operational"
    ) is True
    assert adapter.publish_subject.await_count == len(preserved_contents)


@pytest.mark.asyncio
async def test_c30_delegated_authority_no_system_escalation_no_memory_misattribution_and_teamlead_wire_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C30: Standing system permits never escalate to owner permits; user standing permits never
    fall back to memory-review schedules; TeamLead scheduled runs obtain per-run root_task tokens
    from svc.scheduler first; and explicit schedule_owner_permit tasks still exchange cleanly."""

    from custom_agents.protocol1_work import _resolve_delegated_task_authority
    from custom_agents.schedule_permits import attach_owner_permit, attach_run_permit
    from custom_agents.scheduled_run_contexts import ScheduledRun, sign_scheduled_run
    from custom_agents.scheduled_runtime import _enqueue_owner_run
    from custom_messages.contracts.access_v2 import PersonStanding
    from custom_messages.contracts.schedule_v1 import ScheduledMessage
    from custom_messages.system_schedules import STALE_CONVERSATION_SCHEDULE_NAME_PREFIX
    from custom_transport.protocol1.authority_tokens import root_task_token
    from custom_transport.protocol1.live import NO_ANSWER_IN_TIME, ServiceUnavailable
    from tests.broker_access_support import broker_person_ref
    from tests.scheduled_run_support import (
        ANN,
        TEAM as SCHED_TEAM,
        build_world,
        claim,
        issue_permits,
        record_ann,
        save_schedule,
    )

    world = build_world(tmp_path, monkeypatch)
    record_ann(world, PersonStanding.ACTIVE, ("admin", "member"))

    # 1. System-managed maintenance schedule with BOTH a regular run permit (no person) and an owner permit (admin Ann).
    maint_sched_id = "sched_maint_c30"
    world.store.add(
        ScheduledMessage(
            schedule_id=maint_sched_id,
            schedule_name="maintenance_c30",
            management_class=ScheduleManagementClass.SYSTEM,
            system_schedule_kind=SystemScheduleKind.KNOWLEDGE_CURATION_TEAM,
            payload=Task(task_id="task_maint_tpl", task_type=MessageMetaType.REQUEST, problem_statement="Curate"),
            payload_header=MessageHeader(from_agent_id="lead_1", to_routing_path="lead_1"),
            payload_meta=MessageMeta(gateway_context=GatewayContext(canonical_user_id=ANN)),
            interval_ms=3_600_000,
            next_fire_at=(datetime.now(timezone.utc) + timedelta(hours=1)).isoformat(),
        ),
        claim_team_id=SCHED_TEAM,
        claim_named_agent_type="TeamArchitect",
        owner_vouched=True,
    )
    # 2. Normal user schedule owned by Ann + stale-conversation memory review schedule for Ann.
    user_sched_id = "sched_user_c30"
    user_sched = save_schedule(world, schedule_id=user_sched_id, vouched=True)
    mem_sched_id = "sched_mem_c30"
    world.store.add(
        ScheduledMessage(
            schedule_id=mem_sched_id,
            schedule_name=f"{STALE_CONVERSATION_SCHEDULE_NAME_PREFIX}{ANN}",
            management_class=ScheduleManagementClass.SYSTEM,
            system_schedule_kind=SystemScheduleKind.MEMORY_REVIEW_STALE_CONVERSATIONS,
            payload=Task(task_id="task_mem_tpl", task_type=MessageMetaType.REQUEST, problem_statement="Review"),
            payload_header=MessageHeader(from_agent_id="lead_1", to_routing_path="lead_1"),
            payload_meta=MessageMeta(gateway_context=GatewayContext(canonical_user_id=ANN)),
            interval_ms=3_600_000,
            next_fire_at=(datetime.now(timezone.utc) + timedelta(hours=1)).isoformat(),
        ),
        claim_team_id=SCHED_TEAM,
        claim_named_agent_type="TeamArchitect",
        owner_vouched=True,
    )
    issue_permits(world)

    scheduler_calls: list[dict[str, Any]] = []
    scheduler_mode = {"mode": "ok"}

    async def _fake_ask_scheduler(_agent: Any, kind: str, body: dict[str, Any], *, timeout: float = 20.0) -> dict[str, Any]:
        _ = timeout
        scheduler_calls.append({"kind": kind, "body": dict(body)})
        if scheduler_mode["mode"] == "unavailable":
            raise ServiceUnavailable(kind, "svc.scheduler", NO_ANSWER_IN_TIME)
        if scheduler_mode["mode"] == "stopped":
            return {"outcome": "schedule_stopped"}
        is_sys = body.get("claim_purpose") is None and body.get("schedule_id") == maint_sched_id
        person_ref = None if is_sys else broker_person_ref(ANN)
        tok = root_task_token(
            world.scheduler_state["identity"],
            team=SCHED_TEAM,
            root_task_id=str(body.get("root_task_id") or "root_fallback"),
            request_id="req_sched_c30",
            person_ref=person_ref,
            schedule_id=str(body["scheduled_job_id"]),
            issued=datetime.now(timezone.utc),
        )
        return {"outcome": "ok", "system_work": is_sys, "authority": tok}

    monkeypatch.setattr("custom_agents.scheduled_run_contexts.ask_scheduler", _fake_ask_scheduler)

    lead_agent = SimpleNamespace(
        id="lead_1",
        name="TeamArchitect",
        team_id=SCHED_TEAM,
        is_team_lead=True,
        named_agent_type="TeamArchitect",
        task_manager=world.tasks,
        _schedule_store=world.store,
        _authority_verifier=world.verifier,
        _protocol1_work_bridge=object(),
        _conversation_store=None,
        _logger=logging.getLogger("test.c30"),
        _refresh_self_agent_state=AsyncMock(),
        _notify_pending_work=lambda: None,
        _ensure_request_timezone=lambda meta, **_kw: meta,
    )

    # (a) System-work regular schedule_permit:<maint> MUST NOT escalate via lead_owner_escalation.
    sys_meta = MessageMeta(gateway_context=GatewayContext(scheduled_job_id=maint_sched_id))
    assert attach_run_permit(lead_agent, sys_meta, schedule_id=maint_sched_id, person_id=None) is True
    with pytest.raises(RuntimeError, match="standing schedule permit"):
        await _resolve_delegated_task_authority(
            lead_agent,
            task=Task(task_id="sub_sys_1", parent_task_id="root_sys_1", task_type=MessageMetaType.REQUEST, problem_statement="Sub"),
            meta=sys_meta,
        )
    assert scheduler_calls == [], "system-work standing permit must never ask svc.scheduler for owner escalation"

    # (b) User standing permit MUST NOT fall back to memory-review schedule signing.
    user_permit_meta = MessageMeta(gateway_context=GatewayContext(canonical_user_id=ANN, scheduled_job_id=user_sched_id))
    assert attach_run_permit(lead_agent, user_permit_meta, schedule_id=user_sched_id, person_id=ANN) is True
    with pytest.raises(RuntimeError, match="standing schedule permit"):
        await _resolve_delegated_task_authority(
            lead_agent,
            task=Task(task_id="sub_user_permit", parent_task_id="root_user_permit", task_type=MessageMetaType.REQUEST, problem_statement="Sub"),
            meta=user_permit_meta,
        )
    assert scheduler_calls == [], "user standing permit must never fall back to memory-review schedule"

    # (c) Explicit maintenance schedule_owner_permit:<maint> DOES exchange via lead_owner_escalation.
    owner_permit_meta = MessageMeta(gateway_context=GatewayContext(canonical_user_id=ANN))
    assert attach_owner_permit(lead_agent, owner_permit_meta, schedule_id=maint_sched_id, person_id=ANN) is True
    owner_auth, owner_root, owner_origin = await _resolve_delegated_task_authority(
        lead_agent,
        task=Task(task_id="sub_owner_1", parent_task_id="root_owner_1", task_type=MessageMetaType.REQUEST, problem_statement="Escalate"),
        meta=owner_permit_meta,
    )
    assert owner_auth is not None
    assert owner_auth["schedule_id"] == maint_sched_id
    assert owner_auth["person"] == broker_person_ref(ANN)
    assert owner_root == "root_owner_1"
    assert owner_origin == "delegation"
    assert scheduler_calls[-1]["body"]["claim_purpose"] == "lead_owner_escalation"

    # (d) Normal TeamLead scheduled run via _enqueue_owner_run asks svc.scheduler FIRST (even though a
    # standing permit exists), gets a real root_task token bound to task.task_id, and delegates cleanly.
    scheduler_calls.clear()
    claimed = claim(world, schedule_id=user_sched_id)
    enqueued_tasks: list[tuple[Task, MessageMeta]] = []

    async def _fake_queue_fired(_agent, _sid, _smsg, fired_task, _hdr, fired_meta, **_kw) -> bool:
        enqueued_tasks.append((fired_task, fired_meta))
        return True

    monkeypatch.setattr("custom_agents.scheduled_runtime._queue_fired_task", _fake_queue_fired)
    monkeypatch.setattr("custom_agents.scheduled_runtime._coalesce_scheduled_fire_if_active", AsyncMock(return_value=False))

    ok = await _enqueue_owner_run(
        lead_agent,
        user_sched_id,
        user_sched,
        owner=world.people.person(ANN),
        is_aar_review_schedule=False,
        schedule_admission=None,
        claim_token=claimed["claim_token"],
    )
    assert ok is True and len(enqueued_tasks) == 1
    fired_task, fired_meta = enqueued_tasks[0]
    assert fired_meta.gateway_context is not None
    assert fired_meta.gateway_context.schedule_run is None
    assert fired_meta.gateway_context.task_context is not None
    assert fired_meta.gateway_context.task_context.bound_to.id == fired_task.task_id
    assert fired_meta.gateway_context.task_context.schedule_id == user_sched_id
    assert scheduler_calls[-1]["body"]["root_task_id"] == fired_task.task_id
    assert scheduler_calls[-1]["body"]["scheduled_job_id"] == user_sched_id

    # Delegating a subtask from that normal TeamLead scheduled run reuses its real root_task token.
    del_auth, del_root, del_origin = await _resolve_delegated_task_authority(
        lead_agent,
        task=Task(task_id="sub_from_sched", parent_task_id=fired_task.task_id, task_type=MessageMetaType.REQUEST, problem_statement="Work"),
        meta=fired_meta,
    )
    assert del_auth is not None
    assert del_auth["schedule_id"] == user_sched_id
    assert del_root == fired_task.task_id
    assert del_origin == "delegation"

    # (e) prefer_wire_token falls back to standing permit ONLY when svc.scheduler is unavailable,
    # never when svc.scheduler explicitly refuses (e.g. schedule_stopped).
    scheduler_mode["mode"] = "unavailable"
    fallback_meta = MessageMeta(conversation_id="conv_fb", gateway_context=GatewayContext(canonical_user_id=ANN))
    assert await sign_scheduled_run(
        lead_agent,
        fallback_meta,
        ScheduledRun(user_sched, claimed["claim_token"], user_sched_id, world.people.person(ANN), root_task_id="t_fb", prefer_wire_token=True),
    ) is True
    assert fallback_meta.gateway_context.schedule_run is not None
    assert fallback_meta.gateway_context.task_context is None

    scheduler_mode["mode"] = "stopped"
    stopped_meta = MessageMeta(conversation_id="conv_stop", gateway_context=GatewayContext(canonical_user_id=ANN))
    assert await sign_scheduled_run(
        lead_agent,
        stopped_meta,
        ScheduledRun(user_sched, claimed["claim_token"], user_sched_id, world.people.person(ANN), root_task_id="t_stop", prefer_wire_token=True),
    ) is False
    assert stopped_meta.gateway_context.schedule_run is None
    assert stopped_meta.gateway_context.task_context is None


@pytest.mark.asyncio
async def test_c31_deferred_report_and_question_drain_zero_legacy_custody_and_zero_bogus_claims(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C31: Draining deferred protocol 1 task.report and blocking task.question turns through
    UniversalAgent._dispatch_message -> _handle_task_request writes ZERO runtime_task_custody rows,
    emits ZERO outbound task.claimed frames, and skips report_held_delegated_tasks on restart."""

    import sqlite3

    from custom_agents.delegated_work_runtime import report_held_delegated_tasks
    from custom_agents.strands_agent import UniversalAgent
    from custom_agents.task_message_runtime import _handle_task_request
    from tests.test_turn_action_outbox import _make_agent

    clock = _FakeClock()
    ids = _build_identities(tmp_path, clock)
    trust = ids["trust"]
    lead_id = ids["lead"]
    lead_agent_id = ids["lead_agent"]
    w1_id = ids["worker"]
    pool_type = ids["worker_agent_type"]
    storage = _sqlite(tmp_path, "c31.db")
    custody_repo = TeamCustodyRepository(storage)
    access_repo = AccessRepository(storage)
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

    custody_repo.record_task_request_copy(
        NewTaskCustodyRequest(
            team_id=TEAM,
            task_id="sub_c31",
            root_task_id="root_c31",
            parent_task_id="root_c31",
            request_id="req_c31",
            task_number=2,
            origin="delegation",
            requester_id=lead_agent_id,
            requester_target="agent",
            target_kind="agent",
            target_id="worker_1",
            dispatch_message_id="msg_c31",
            authority_token=None,
            person_ref="p-alice11111111111111111",
            schedule_id=None,
            objective_id=None,
            copy_expires_at=clock.now + timedelta(hours=1),
            now=clock.now,
        )
    )
    custody_repo.process_claim(
        team_id=TEAM,
        task_id="sub_c31",
        claimant_agent_id="worker_1",
        claimant_runtime_id=w1_id.runtime,
        claimant_agent_type=pool_type,
        claimant_roles=frozenset({"worker_host"}),
        claimant_agent_types=frozenset({pool_type}),
        claimant_session_role="worker",
        custody_window={"renewed_by": "host_record", "seconds": 300},
        now=clock.now,
    )

    lead_tm = TaskManager(storage_settings=storage)
    lead_tm.set_owner_identity(lead_agent_id, "TeamArchitect", TEAM, "TeamArchitect")
    lead_agent = _make_agent(tmp_path / "lead", task_manager=lead_tm)
    lead_agent.id = lead_agent_id
    lead_agent.team_id = TEAM
    lead_agent.is_team_lead = True
    lead_agent.named_agent_type = "TeamArchitect"
    monkeypatch.setattr(lead_agent, "_refresh_self_agent_state", AsyncMock())
    lead_inbox_msgs: list[MessageEnvelope] = []

    async def _admit_with_replay(env: MessageEnvelope, *, replay_admission: ReplayAdmission) -> ReplayStatus:
        lead_inbox_msgs.append(env)
        return ReplayStatus.NEW

    lead_agent._deferred_inbox = SimpleNamespace(admit_with_replay=_admit_with_replay)
    lead_agent._handle_task_request = lambda **kw: _handle_task_request(lead_agent, **kw)
    lead_agent._dispatch_message = lambda **kw: UniversalAgent._dispatch_message(lead_agent, **kw)

    outbound_claims: list[dict[str, Any]] = []
    lead_host = SimpleNamespace(
        team=TEAM,
        profile=SimpleNamespace(runtime=lead_id.runtime),
        host=SimpleNamespace(identity=lead_id, nc=None),
        loop=None,
    )
    lead_bridge = build_agent_protocol1_work_bridge(
        lead_agent,
        lead_host,
        inbox_ready=lambda: True,
        on_admitted=lambda: None,
    )
    lead_bridge._outbox._clock = lambda: clock.now
    lead_agent._protocol1_work_bridge = lead_bridge
    monkeypatch.setattr(
        lead_bridge,
        "send_task_claimed",
        AsyncMock(side_effect=lambda **kw: outbound_claims.append(kw)),
    )
    monkeypatch.setattr("custom_agents.task_message_runtime.schedule_pending_work", lambda _a: None)
    monkeypatch.setattr("custom_agents.task_message_runtime.check_queue_pressure", AsyncMock())
    monkeypatch.setattr("custom_agents.task_message_runtime.verified_meta_person_id_async", AsyncMock(return_value="usr_alice"))

    # 1. Deliver blocking task.question(help) and non-blocking task.report(worker_result).
    q_signed = sign_durable_frame(
        identity=w1_id,
        kind="task.question",
        team=TEAM,
        body={
            "question_id": "esc_c31_q1",
            "task_id": "sub_c31",
            "sequence": 1,
            "text": "Need coder specialist",
            "can_answer": "lead",
            "purpose": {"type": "help", "agent_type": "Coder"},
        },
        audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": lead_agent_id},
        agent="worker_1",
        issued_at=clock.now,
    )
    assert await lead_bridge.handle_inbox_delivery(
        _make_delivery(
            trust,
            q_signed,
            receiver=Receiver(INSTALLATION, TEAM, "agent", lead_agent_id, lead_id.runtime, agent_role="lead"),
            receiver_scope=f"lead:{TEAM}",
            now=clock.now,
        )
    ) is ReplayStatus.NEW

    rep_signed = sign_durable_frame(
        identity=w1_id,
        kind="task.report",
        team=TEAM,
        body={
            "report_id": "rep_c31_1",
            "task_id": "sub_c31",
            "sequence": 1,
            "for_person": True,
            "summary": "Worker result ready",
            "kind": {"type": "worker_result", "text": "Detailed report"},
        },
        audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": lead_agent_id},
        agent="worker_1",
        issued_at=clock.now,
    )
    assert await lead_bridge.handle_control_delivery(
        _make_delivery(
            trust,
            rep_signed,
            receiver=Receiver(INSTALLATION, TEAM, "agent", lead_agent_id, lead_id.runtime, agent_role="lead"),
            receiver_scope=f"lead:{TEAM}",
            now=clock.now,
        )
    ) is ReplayStatus.NEW

    assert len(lead_inbox_msgs) == 2

    # 2. Drain both deferred envelopes through UniversalAgent._dispatch_message -> _handle_task_request.
    for env in lead_inbox_msgs:
        await lead_agent._dispatch_message(
            msg_header=env.msg_header,
            msg_content=env.msg_content,
            msg_meta=env.msg_meta,
            message_handled_at=clock.now.isoformat(),
            source_queue_name="deferred",
            message_stored_at=clock.now,
        )

    conn = sqlite3.connect(str(tmp_path / "c31.db"))
    try:
        legacy_table = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='runtime_task_custody'"
        ).fetchone()
    finally:
        conn.close()
    assert legacy_table is None, f"runtime_task_custody must be retired in Step 7b, found {legacy_table}"

    for tid in ("esc_c31_q1", "rep_c31_1"):
        info = lead_tm.get_task_info(tid)
        assert info is not None
        assert info.protocol1_custody is True
        assert info.awaiting_custody is False

    assert outbound_claims == [], "draining synthetic protocol 1 question/report turns must never emit task.claimed"

    # 3. On lead restart, report_held_delegated_tasks skips manager_escalation tasks.
    sent_on_restart = await report_held_delegated_tasks(lead_agent)
    assert sent_on_restart == 0
    assert outbound_claims == []


@pytest.mark.asyncio
async def test_c32_default_task_query_id_routing_and_worker_setup_question_refusal_round_trip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C32: Production TaskQuery(task_query_id_*) routes as direct TaskQuery (not ManagerEscalationContext),
    and worker SecureCredentialCollectionRequest/SignupAutomationRequest round-trips cleanly through
    lead setup-question refusal -> worker SecureCredentialCollectionResult resume."""

    import json

    from custom_agents.protocol1_work import build_task_question_body
    from custom_agents.task_message_runtime import _handle_secure_credential_collection_result
    from custom_messages.contracts.credentials_v1 import DELEGATE_CREDENTIAL_REQUEST_REFUSAL
    from custom_messages.contracts.task_v1 import TaskQueryChoiceOption
    from custom_messages.wire.encoding import format_timestamp
    from custom_transport.protocol1.state_records import sign_state
    from tests.test_turn_action_outbox import _make_agent

    clock = _FakeClock()
    ids = _build_identities(tmp_path, clock)
    trust = ids["trust"]
    lead_id = ids["lead"]
    lead_agent_id = ids["lead_agent"]
    w1_id = ids["worker"]
    pool_type = ids["worker_agent_type"]
    ts_id = ids["ts"]
    w2_session = sign_state(
        {
            "record": "agent_session",
            "protocol": "1.0-pre",
            "key": f"session.{INSTALLATION}.{TEAM}.s-worker-c32",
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
                "session": "s-worker-c32",
                "installation": INSTALLATION,
                "team": TEAM,
                "agent": "worker_2",
                "agent_type": pool_type,
                "agent_role": "worker",
                "runtime": w1_id.certificate.runtime,
                "placement_revision": 1,
                "started_at": format_timestamp(clock.now),
                "ends_at": format_timestamp(clock.now + timedelta(days=7)),
            },
        },
        ts_id.keys.application_key,
    )
    trust.add(json.dumps(w2_session, separators=(",", ":")).encode("utf-8"), now=clock.now)
    w2_id = w1_id.with_session("worker_2", "s-worker-c32")

    storage = _sqlite(tmp_path, "c32.db")
    custody_repo = TeamCustodyRepository(storage)
    access_repo = AccessRepository(storage)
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
    custody_repo.record_task_request_copy(
        NewTaskCustodyRequest(
            team_id=TEAM,
            task_id="sub_c32",
            root_task_id="root_c32",
            parent_task_id="root_c32",
            request_id="req_c32",
            task_number=2,
            origin="delegation",
            requester_id=lead_agent_id,
            requester_target="agent",
            target_kind="agent",
            target_id="worker_1",
            dispatch_message_id="msg_c32",
            authority_token=None,
            person_ref="p-alice11111111111111111",
            schedule_id=None,
            objective_id=None,
            copy_expires_at=clock.now + timedelta(hours=1),
            now=clock.now,
        )
    )
    custody_repo.process_claim(
        team_id=TEAM,
        task_id="sub_c32",
        claimant_agent_id="worker_1",
        claimant_runtime_id=w1_id.runtime,
        claimant_agent_type=pool_type,
        claimant_roles=frozenset({"worker_host"}),
        claimant_agent_types=frozenset({pool_type}),
        claimant_session_role="worker",
        custody_window={"renewed_by": "host_record", "seconds": 300},
        now=clock.now,
    )

    # Set up lead with known delegated subtask sub_c32.
    lead_tm = TaskManager(storage_settings=storage)
    lead_tm.set_owner_identity(lead_agent_id, "TeamArchitect", TEAM, "TeamArchitect")
    lead_tm.add_task(
        Task(task_id="root_c32", task_type=MessageMetaType.REQUEST, problem_statement="Root"),
        MessageHeader(from_agent_id="gateway", to_routing_path=lead_agent_id),
        MessageMeta(requester_type=RequesterType.USER_REQUESTER),
        owner_person_id="usr_alice",
        protocol1_custody=True,
    )
    lead_tm.add_subtask(
        "root_c32",
        Task(task_id="sub_c32", parent_task_id="root_c32", task_type=MessageMetaType.REQUEST, problem_statement="Sub"),
        MessageHeader(from_agent_id=lead_agent_id, to_routing_path="worker_1"),
        MessageMeta(requester_type=RequesterType.AGENT_REQUESTER),
    )
    lead_inbox_msgs: list[MessageEnvelope] = []

    async def _lead_admit(env: MessageEnvelope, *, replay_admission: ReplayAdmission) -> ReplayStatus:
        lead_inbox_msgs.append(env)
        return ReplayStatus.NEW

    lead_js = _FakeJetStream()
    lead_agent = SimpleNamespace(
        id=lead_agent_id,
        name="TeamArchitect",
        team_id=TEAM,
        is_team_lead=True,
        named_agent_type="TeamArchitect",
        task_manager=lead_tm,
        deferred_inbox=SimpleNamespace(admit_with_replay=_lead_admit),
        _logger=logging.getLogger("test.c32.lead"),
        _schedule_store=None,
    )
    lead_host = SimpleNamespace(
        team=TEAM,
        profile=SimpleNamespace(runtime=lead_id.runtime),
        host=SimpleNamespace(identity=lead_id, nc=SimpleNamespace(jetstream=lambda: lead_js)),
        loop=None,
    )
    lead_bridge = build_agent_protocol1_work_bridge(
        lead_agent,
        lead_host,
        inbox_ready=lambda: True,
        on_admitted=lambda: None,
    )
    lead_bridge._outbox._clock = lambda: clock.now

    # (a) Production TaskQuery with default task_query_id ('task_query_id_<12hex>').
    prod_query = TaskQuery(
        query_type=MessageMetaType.REQUEST,
        parent_task_id="sub_c32",
        message="Which region should I scan?",
        choice_mode="single",
        allow_free_text=False,
        choices=[TaskQueryChoiceOption(option_id="us", label="US", recommended=True)],
    )
    assert prod_query.task_query_id.startswith("task_query_id_")

    q_body = build_task_question_body(
        query=prod_query,
        task_id="sub_c32",
        delivery_ref=None,
        can_answer="lead",
        require_delivery_ref=False,
    )
    q_signed = sign_durable_frame(
        identity=w1_id,
        kind="task.question",
        team=TEAM,
        body=q_body,
        audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": lead_agent_id},
        agent="worker_1",
        issued_at=clock.now,
    )
    assert await lead_bridge.handle_inbox_delivery(
        _make_delivery(
            trust,
            q_signed,
            receiver=Receiver(INSTALLATION, TEAM, "agent", lead_agent_id, lead_id.runtime, agent_role="lead"),
            receiver_scope=f"lead:{TEAM}",
            now=clock.now,
        )
    ) is ReplayStatus.NEW
    admitted_q = lead_inbox_msgs[-1]
    assert isinstance(admitted_q.msg_content, TaskQuery), "default task_query_id_* must route as TaskQuery, not ManagerEscalationContext"
    assert admitted_q.msg_content.task_query_id == prod_query.task_query_id
    assert admitted_q.msg_content.choice_mode == "single"
    assert admitted_q.msg_content.allow_free_text is False
    assert [c.option_id for c in admitted_q.msg_content.choices] == ["us"]

    # (b) Worker SecureCredentialCollectionRequest -> task.question(setup) -> lead refuses with task.answer
    # -> worker validates, translates to SecureCredentialCollectionResult, and resumes WAITING task.
    worker_tm = TaskManager(storage_settings=storage)
    worker_tm.set_owner_identity("worker_1", "Researcher-1", TEAM, pool_type)
    worker_tm.add_task(
        Task(task_id="sub_c32", parent_task_id="root_c32", task_type=MessageMetaType.REQUEST, problem_statement="Sub"),
        MessageHeader(from_agent_id=lead_agent_id, to_routing_path="worker_1", response_routing_key=lead_agent_id),
        MessageMeta(requester_type=RequesterType.AGENT_REQUESTER),
        owner_person_id="usr_alice",
        protocol1_custody=True,
        awaiting_custody=False,
    )
    worker_tm.update_main_task_state("sub_c32", ProgressState.WAITING, clock.now.isoformat())
    worker_inbox_msgs: list[MessageEnvelope] = []

    async def _worker_admit(env: MessageEnvelope, *, replay_admission: ReplayAdmission) -> ReplayStatus:
        worker_inbox_msgs.append(env)
        return ReplayStatus.NEW

    worker_agent = _make_agent(tmp_path / "worker_c32", task_manager=worker_tm)
    worker_agent.id = "worker_1"
    worker_agent.team_id = TEAM
    worker_agent.is_team_lead = False
    worker_agent.named_agent_type = pool_type
    worker_agent._deferred_inbox = SimpleNamespace(admit_with_replay=_worker_admit)
    monkeypatch.setattr(worker_agent, "_refresh_self_agent_state", AsyncMock())
    monkeypatch.setattr("custom_agents.task_message_runtime.schedule_pending_work", lambda _a: None)

    worker_host = SimpleNamespace(
        team=TEAM,
        profile=SimpleNamespace(runtime=w1_id.runtime),
        host=SimpleNamespace(identity=w1_id, nc=None),
        loop=None,
    )
    worker_bridge = build_agent_protocol1_work_bridge(
        worker_agent,
        worker_host,
        inbox_ready=lambda: True,
        on_admitted=lambda: None,
    )
    worker_agent._protocol1_work_bridge = worker_bridge
    worker_agent.known_agents = SimpleNamespace(
        agent_map={lead_agent_id: SimpleNamespace(is_team_lead=True, named_agent_type="TeamArchitect")}
    )

    cred_req = SecureCredentialCollectionRequest(
        service_name="Example API",
        credential_key="example_api_key",
        purpose="Call Example API",
        parent_task_id="sub_c32",
    )
    assert cred_req.credential_request_id.startswith("cred_req_")
    sent_setup_bodies: list[dict[str, Any]] = []
    orig_send_q = worker_bridge.send_agent_task_question

    async def _capture_setup(**kw: Any) -> Any:
        from custom_agents.protocol1_delegation import build_setup_task_question_body

        sent_setup_bodies.append(build_setup_task_question_body(kw["setup_request"], task_id=kw["task_id"]))
        return SimpleNamespace(published=True)

    worker_bridge.send_agent_task_question = _capture_setup  # type: ignore[method-assign]
    routed = await dispatch_agent_protocol1_outbound(
        worker_agent,
        envelope=MessageEnvelope(
            msg_content=cred_req,
            msg_header=MessageHeader(from_agent_id="worker_1", to_routing_path=lead_agent_id, response_routing_key="worker_1"),
            msg_meta=MessageMeta(requester_type=RequesterType.AGENT_REQUESTER),
        ),
        routing_key=lead_agent_id,
    )
    assert routed is True and len(sent_setup_bodies) == 1
    worker_bridge.send_agent_task_question = orig_send_q  # type: ignore[method-assign]

    setup_q_signed = sign_durable_frame(
        identity=w1_id,
        kind="task.question",
        team=TEAM,
        body=sent_setup_bodies[0],
        audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": lead_agent_id},
        agent="worker_1",
        issued_at=clock.now,
    )
    inbox_before = len(lead_inbox_msgs)
    setup_delivery = _make_delivery(
        trust,
        setup_q_signed,
        receiver=Receiver(INSTALLATION, TEAM, "agent", lead_agent_id, lead_id.runtime, agent_role="lead"),
        receiver_scope=f"lead:{TEAM}",
        now=clock.now,
    )
    assert await lead_bridge.handle_inbox_delivery(setup_delivery) is ReplayStatus.NEW
    assert len(lead_inbox_msgs) == inbox_before, "lead must not admit a lead turn for worker setup question"
    assert len(lead_js.published) == 1
    refusal_subject, refusal_wire, _ = lead_js.published[0]
    refusal_frame = json.loads(refusal_wire.decode("utf-8"))
    assert refusal_frame["kind"] == "task.answer"
    assert refusal_frame["body"]["question_id"] == cred_req.credential_request_id
    assert refusal_frame["body"]["task_id"] == "sub_c32"
    assert refusal_frame["body"]["text"] == DELEGATE_CREDENTIAL_REQUEST_REFUSAL

    # Replay of the same setup question returns DUPLICATE without publishing a second refusal.
    assert await lead_bridge.handle_inbox_delivery(setup_delivery) is ReplayStatus.DUPLICATE
    assert len(lead_js.published) == 1

    # Non-requester, non-lead peer worker_2 cannot answer worker_1's waiting setup request.
    spoof_ans = sign_durable_frame(
        identity=w2_id,
        kind="task.answer",
        team=TEAM,
        body={
            "question_id": cred_req.credential_request_id,
            "task_id": "sub_c32",
            "text": "spoofed",
        },
        audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "worker_1"},
        agent="worker_2",
        issued_at=clock.now,
    )
    with pytest.raises(DeliveryRefused) as spoof_exc:
        await worker_bridge.handle_inbox_delivery(
            _make_delivery(
                trust,
                spoof_ans,
                receiver=Receiver(INSTALLATION, TEAM, "agent", "worker_1", w1_id.runtime, agent_role="worker"),
                receiver_scope=f"agent:{TEAM}:worker_1",
                now=clock.now,
            )
        )
    assert spoof_exc.value.reason == "not_holder"

    # Lead's real refusal task.answer is accepted and translated into SecureCredentialCollectionResult.
    assert await worker_bridge.handle_inbox_delivery(
        _make_delivery(
            trust,
            SimpleNamespace(frame_bytes=refusal_wire, subject=refusal_subject),
            receiver=Receiver(INSTALLATION, TEAM, "agent", "worker_1", w1_id.runtime, agent_role="worker"),
            receiver_scope=f"agent:{TEAM}:worker_1",
            now=clock.now,
        )
    ) is ReplayStatus.NEW
    translated = worker_inbox_msgs[-1]
    assert isinstance(translated.msg_content, SecureCredentialCollectionResult)
    assert translated.msg_content.credential_request_id == cred_req.credential_request_id
    assert translated.msg_content.status == "credential_unavailable"
    assert translated.msg_content.error == DELEGATE_CREDENTIAL_REQUEST_REFUSAL
    assert translated.msg_content.continue_task is True
    assert translated.msg_content.service_name == "Example API"
    assert translated.msg_content.credential_key == "example_api_key"

    # Draining into _handle_secure_credential_collection_result resumes the WAITING specialist task
    # with the manager_escalation guidance directive.
    resumed_calls: list[tuple[str, str]] = []

    async def _capture_resume(_agent: Any, task_info: Any, directive: str) -> None:
        resumed_calls.append((task_info.task.task_id, directive))

    monkeypatch.setattr("custom_agents.task_message_runtime.resume_task_with_directive", _capture_resume)
    await _handle_secure_credential_collection_result(
        worker_agent,
        translated.msg_content,
        translated.msg_header,
        translated.msg_meta,
    )
    assert len(resumed_calls) == 1
    assert resumed_calls[0][0] == "sub_c32"
    assert "manager_escalation" in resumed_calls[0][1] and "needs_user_input" in resumed_calls[0][1]


@pytest.mark.asyncio
async def test_c33_post_restart_decision43_pool_root_task_finalizes_via_get_turn_by_task_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C33: After a worker restart (empty deferred_pool_root_tasks), _on_custody_confirmed uses
    ConversationStore.get_turn_by_task_id and calls finalize_confirmed_pool_root_task."""


    from access_control.authority_verifier import AuthorityTokenVerifier
    from custom_agents.conversation_store import ConversationStore
    from custom_agents.task_message_runtime import _handle_task_request
    from tests.test_turn_action_outbox import _make_agent

    clock = _FakeClock()
    ids = _build_identities(tmp_path, clock)
    trust = ids["trust"]
    gw_id = ids["gw"]
    lead_id = ids["lead"]
    w1_id = ids["worker"]
    pool_type = ids["worker_agent_type"]
    services_id = ids["ts"]
    storage = _sqlite(tmp_path, "c33.db")
    access_repo = AccessRepository(storage)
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
    verifier = AuthorityTokenVerifier(
        trust=trust,
        installation=INSTALLATION,
        people=access_repo,
    )
    conv_store = ConversationStore(
        db_path=str(tmp_path / "c33.db"),
        artifacts_dir=str(tmp_path / "c33_artifacts"),
        storage_settings=storage,
    )
    worker_tm = TaskManager(storage_settings=storage)
    worker_tm.runtime_state_store.set_authority_verifier(verifier)
    worker_tm.set_owner_identity("worker_1", "Researcher-1", TEAM, pool_type)

    def _make_worker_stub(tag: str) -> Any:
        stub = _make_agent(tmp_path / f"worker_{tag}", task_manager=worker_tm)
        stub.id = "worker_1"
        stub.team_id = TEAM
        stub.is_team_lead = False
        stub.named_agent_type = pool_type
        worker_tm.set_owner_identity("worker_1", "Researcher-1", TEAM, pool_type)
        stub._authority_verifier = verifier
        stub._conversation_store = conv_store
        stub._should_exit = asyncio.Event()
        monkeypatch.setattr(stub, "_refresh_self_agent_state", AsyncMock())
        stub._handle_task_request = lambda **kw: _handle_task_request(stub, **kw)
        return stub

    # 1. Admit a Decision 43 top-level pool task (parent_task_id=None, from_pool=True, no authority token yet).
    worker1 = _make_worker_stub("before")
    host1 = SimpleNamespace(
        team=TEAM,
        profile=SimpleNamespace(runtime=w1_id.runtime),
        host=SimpleNamespace(identity=w1_id, nc=SimpleNamespace(jetstream=lambda: _FakeJetStream())),
        loop=None,
    )
    bridge1 = build_agent_protocol1_work_bridge(
        worker1,
        host1,
        inbox_ready=lambda: True,
        on_admitted=lambda: None,
    )
    monkeypatch.setattr(bridge1, "send_task_claimed", AsyncMock())
    monkeypatch.setattr("custom_agents.task_message_runtime.schedule_pending_work", lambda _a: None)
    monkeypatch.setattr("custom_agents.task_message_runtime.check_queue_pressure", AsyncMock())

    pool_root_id = "pool_root_c33"
    req_signed = sign_durable_frame(
        identity=lead_id,
        kind="task.request",
        team=TEAM,
        body={
            "task_id": pool_root_id,
            "instructions": "Run scheduled pool root task",
            "target": {"kind": "pool", "id": pool_type},
            "work": {
                "origin": "schedule_run",
                "reply_to": {"target": "edge", "id": "gw_edge_1"},
                "root_task_id": pool_root_id,
                "conversation_id": "conv_c33",
                "topology": "hub_and_spoke",
            },
        },
        audience={"installation": INSTALLATION, "team": TEAM, "target": "pool", "id": pool_type},
        agent=ids["lead_agent"],
        issued_at=clock.now,
    )
    assert await bridge1.handle_pool_delivery(
        _make_delivery(
            trust,
            req_signed,
            receiver=Receiver(INSTALLATION, TEAM, "pool", pool_type, w1_id.runtime, agent_role="worker"),
            receiver_scope=f"pool:{TEAM}:{pool_type}",
            now=clock.now,
        )
    ) is ReplayStatus.NEW

    # Before custody.confirmed, conversation turn admission was deferred (Decision 43).
    assert conv_store.get_turn_by_task_id(pool_root_id) is None
    pre_info = worker_tm.get_task_info(pool_root_id)
    assert pre_info is not None and pre_info.awaiting_custody is True and pre_info.owner_person_id is None

    # 2. Simulate worker restart: construct a brand-new bridge instance (empty deferred_pool_root_tasks).
    worker2 = _make_worker_stub("after")
    host2 = SimpleNamespace(
        team=TEAM,
        profile=SimpleNamespace(runtime=w1_id.runtime),
        host=SimpleNamespace(identity=w1_id, nc=SimpleNamespace(jetstream=lambda: _FakeJetStream())),
        loop=None,
    )
    admitted_signals: list[int] = []
    bridge2 = build_agent_protocol1_work_bridge(
        worker2,
        host2,
        inbox_ready=lambda: True,
        on_admitted=lambda: admitted_signals.append(1),
    )
    admit_files_calls: list[str] = []

    def _fake_admit_files(task: Task, meta: MessageMeta, **_kw: Any) -> SimpleNamespace:
        _ = meta
        admit_files_calls.append(task.task_id)
        return SimpleNamespace(task=task, not_kept=0)

    monkeypatch.setattr("custom_agents.task_message_runtime.admit_request_files", _fake_admit_files)

    auth_tok = root_task_token(
        gw_id,
        team=TEAM,
        root_task_id=pool_root_id,
        request_id="req_pool_c33",
        person_ref="p-alice11111111111111111",
        issued=clock.now,
    )
    conf_signed = sign_durable_frame(
        identity=services_id,
        kind="custody.confirmed",
        team=TEAM,
        body={
            "task_id": pool_root_id,
            "reason": "claimed",
            "custody_token": 1,
            "sequence": 1,
            "custody_window": {"renewed_by": "host_record", "seconds": 300},
        },
        audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "worker_1"},
        authority=auth_tok,
        issued_at=clock.now,
    )
    assert await bridge2.handle_control_delivery(
        _make_delivery(
            trust,
            conf_signed,
            receiver=Receiver(INSTALLATION, TEAM, "agent", "worker_1", w1_id.runtime, agent_role="worker"),
            receiver_scope=f"agent:{TEAM}:worker_1",
            now=clock.now,
        )
    ) is ReplayStatus.NEW

    # Post-restart confirmation detected missing turn via get_turn_by_task_id and finalized root admission!
    turn = conv_store.get_turn_by_task_id(pool_root_id)
    assert turn is not None, "finalize_confirmed_pool_root_task must record conversation turn after restart"
    assert turn["conversation_id"] == "conv_c33"
    assert admit_files_calls == [pool_root_id]
    post_info = worker_tm.get_task_info(pool_root_id)
    assert post_info is not None and post_info.awaiting_custody is False and post_info.owner_person_id == "usr_alice"
    assert admitted_signals == [1]


@pytest.mark.asyncio
async def test_live_bug_regressions_delegated_result_parent_task_answer_and_lessons_report(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression coverage for production bugs caught during live-NATS verification:
    1) Protocol 1 ``task.result`` omits ``parent_task_id`` on the wire, so ``_admit_delegated_result``
       must enrich it from ``task_manager`` / ``delegated_repo`` / ``team_custody_repo`` and
       ``_handle_task_response`` must unwrap ``TaskAnswer`` before constructing ``TaskResultUpdate``.
    2) Protocol 1 ``task.report`` (``lessons``) must preserve ``verified.frame.issued_at`` as
       ``MessageHeader.timestamp``, enrich ``parent_task_id``, and attach verified person provenance.
    """
    import json

    from access_control.authority_verifier import AuthorityTokenVerifier
    from custom_agents.task_message_runtime import _handle_task_response
    from custom_messages.contracts.task_v1 import TaskAnswer

    clock = _FakeClock()
    ids = _build_identities(tmp_path, clock)
    trust = ids["trust"]
    lead_id = ids["lead"]
    w1_id = ids["worker"]
    gw_id = ids["gw"]
    lead_agent_id = ids["lead_agent"]
    pool_type = ids["worker_agent_type"]

    storage = _sqlite(tmp_path, "live_reg_1.db")
    access_repo = AccessRepository(storage)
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
    verifier = AuthorityTokenVerifier(
        trust=trust,
        installation=INSTALLATION,
        people=access_repo,
    )
    team_custody = TeamCustodyRepository(storage)
    root_tok = root_task_token(
        gw_id,
        team=TEAM,
        person_ref="p-alice11111111111111111",
        root_task_id="root_reg_1",
        request_id="req_reg_1",
        issued=clock.now,
    )
    lead_tm = TaskManager(storage_settings=storage)
    lead_tm.runtime_state_store.set_authority_verifier(verifier)
    lead_tm.set_owner_identity(lead_agent_id, "Lead", TEAM, "TeamArchitect")
    lead_tm.add_task(
        Task(task_id="root_reg_1", task_type=MessageMetaType.REQUEST, problem_statement="Root"),
        MessageHeader(from_agent_id="gateway", to_routing_path=lead_agent_id),
        MessageMeta(
            requester_type=RequesterType.USER_REQUESTER,
            conversation_id="conv_reg_1",
            gateway_context=GatewayContext(
                canonical_user_id="usr_alice",
                delivery_ref="edge:web:1",
                task_context=AuthorityTokenRecord.model_validate(root_tok),
            ),
        ),
        owner_person_id="usr_alice",
    )
    lead_tm.add_subtask(
        "root_reg_1",
        Task(task_id="sub_reg_1", parent_task_id="root_reg_1", task_type=MessageMetaType.REQUEST, problem_statement="Sub"),
        MessageHeader(from_agent_id=lead_agent_id, to_routing_path=f"{TEAM}_{pool_type}", response_routing_key=lead_agent_id),
        MessageMeta(
            requester_type=RequesterType.AGENT_REQUESTER,
            to_named_agent_type=pool_type,
            gateway_context=GatewayContext(
                canonical_user_id="usr_alice",
                task_context=AuthorityTokenRecord.model_validate(root_tok),
            ),
        ),
    )
    team_custody.record_task_request_copy(
        NewTaskCustodyRequest(
            team_id=TEAM,
            task_id="sub_reg_1",
            root_task_id="root_reg_1",
            parent_task_id="root_reg_1",
            request_id="req_reg_1",
            task_number=1,
            origin="delegation",
            requester_id=lead_agent_id,
            requester_target="agent",
            target_kind="pool",
            target_id=pool_type,
            dispatch_message_id="msg_reg_1",
            authority_token=root_tok,
            person_ref="p-alice11111111111111111",
            schedule_id=None,
            objective_id=None,
            copy_expires_at=clock.now + timedelta(minutes=10),
            now=clock.now,
        )
    )
    team_custody.process_claim(
        team_id=TEAM,
        task_id="sub_reg_1",
        claimant_agent_id="worker_1",
        claimant_runtime_id=w1_id.runtime,
        claimant_agent_type=pool_type,
        claimant_roles=frozenset({"worker_host"}),
        claimant_agent_types=frozenset({pool_type}),
        claimant_session_role="worker",
        custody_window={"renewed_by": "host_record", "seconds": 300},
        now=clock.now,
    )

    from tests.test_turn_action_outbox import _make_agent

    recorded_aars: list[tuple[AfterActionReport, MessageHeader, MessageMeta]] = []
    lead_agent = _make_agent(tmp_path / "lead", task_manager=lead_tm)
    lead_agent.id = lead_agent_id
    lead_agent.name = "Lead"
    lead_agent.team_id = TEAM
    lead_agent.is_team_lead = True
    lead_agent.named_agent_type = "TeamArchitect"
    lead_tm.set_owner_identity(lead_agent_id, "Lead", TEAM, "TeamArchitect")
    lead_agent._authority_verifier = verifier
    lead_agent._should_exit = asyncio.Event()
    lead_inbox = lead_agent.deferred_inbox
    monkeypatch.setattr(
        lead_agent,
        "_handle_after_action_report",
        lambda *, report, msg_header, msg_meta: recorded_aars.append((report, msg_header, msg_meta)),
    )
    lead_host = SimpleNamespace(
        team=TEAM,
        profile=SimpleNamespace(runtime=lead_id.runtime),
        host=SimpleNamespace(identity=lead_id, nc=None),
        loop=None,
    )
    lead_bridge = build_agent_protocol1_work_bridge(
        lead_agent,
        lead_host,
        inbox_ready=lambda: True,
        on_admitted=lambda: None,
    )

    # 1. Deliver delegated task.result (no parent_task_id on wire) -> enriched + TaskAnswer unwrapped cleanly.
    res_signed = sign_durable_frame(
        identity=w1_id,
        kind="task.result",
        team=TEAM,
        body={
            "task_id": "sub_reg_1",
            "sequence": 1,
            "outcome": {
                "state": "completed",
                "custody_token": 1,
                "answer": {"form": "text", "text": "Structured worker answer."},
            },
        },
        audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": lead_agent_id},
        agent="worker_1",
        issued_at=clock.now,
    )
    assert await lead_bridge.handle_inbox_delivery(
        _make_delivery(
            trust,
            res_signed,
            receiver=Receiver(INSTALLATION, TEAM, "agent", lead_agent_id, lead_id.runtime, agent_role="lead"),
            receiver_scope=f"lead:{TEAM}",
            now=clock.now,
        )
    ) is ReplayStatus.NEW
    assert len(lead_inbox.messages) == 1
    admitted_env = lead_inbox.messages[0]
    assert isinstance(admitted_env.msg_content, Task)
    assert admitted_env.msg_content.parent_task_id == "root_reg_1"
    assert isinstance(admitted_env.msg_content.answer, TaskAnswer)

    # Passing admitted_env through _handle_task_response must unwrap TaskAnswer into TaskResultUpdate(answer: str).
    resumed: list[str] = []
    lead_agent._resume_parent_task_if_ready = AsyncMock(side_effect=lambda pid: resumed.append(pid))
    lead_agent._refresh_self_agent_state = AsyncMock()
    await _handle_task_response(
        lead_agent,
        admitted_env.msg_content,
        admitted_env.msg_header,
        admitted_env.msg_meta,
    )
    sub_info = lead_tm.get_task_info("sub_reg_1")
    assert sub_info is not None and sub_info.task.answer == "Structured worker answer."
    assert resumed == ["root_reg_1"]

    # 2. Deliver task.report (lessons) with an earlier signed issued_at -> preserves timestamp, parent_task_id, and provenance.
    earlier = clock.now + timedelta(seconds=10)
    verify_now = clock.now + timedelta(seconds=55)
    aar_signed = sign_durable_frame(
        identity=w1_id,
        kind="task.report",
        team=TEAM,
        body={
            "report_id": "rep_lessons_reg_1",
            "task_id": "sub_reg_1",
            "sequence": 1,
            "for_person": False,
            "summary": "Lesson learned from delegated work.",
            "kind": {
                "type": "lessons",
                "importance": "high",
                "durable_context": ["Keep timestamps from signed frame."],
                "risks_or_followups": [],
                "evidence": [],
            },
        },
        audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": lead_agent_id},
        agent="worker_1",
        issued_at=earlier,
    )
    assert await lead_bridge.handle_control_delivery(
        _make_delivery(
            trust,
            aar_signed,
            receiver=Receiver(INSTALLATION, TEAM, "agent", lead_agent_id, lead_id.runtime, agent_role="lead"),
            receiver_scope=f"lead:{TEAM}:control",
            now=verify_now,
        )
    ) is ReplayStatus.NEW
    assert len(recorded_aars) == 1
    aar_obj, aar_header, aar_meta = recorded_aars[0]
    assert aar_obj.parent_task_id == "root_reg_1"
    assert aar_header.timestamp == json.loads(aar_signed.frame_bytes.decode("utf-8"))["issued_at"]
    assert aar_meta.gateway_context is not None
    assert aar_meta.gateway_context.canonical_user_id == "usr_alice"


@pytest.mark.asyncio
async def test_live_bug_regressions_wind_down_protocol1_handback_and_standalone_delivery_receipt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Regression coverage for production bugs caught during live-NATS verification and C38:
    3a) ``lease_loss_wind_down._publish_handback`` sends protocol 1 ``task.handback`` through the real
        ``AgentProtocol1WorkBridge`` + ``Protocol1DurableOutbox`` (``build_task_handback_body`` +
        ``PublishAttemptResult``) before notifying TeamLead, retrying when ``PublishAttemptResult.published``
        is False on transient NATS failure, and ``_release_task`` closes local custody tracking.
    3b) Legacy interrupted tasks (``protocol1_custody=False``), unheld tasks (``task_info=None``),
        and anomalous protocol 1 interrupted tasks missing a custody token skip ``send_task_handback``
        and still deliver ``WorkerTaskHandbackV1`` without spinning; protocol 1 ``not_started`` tasks
        without a custody token still publish ``task.handback``.
    4) ``TeamWorkInbox._handle_delivery_receipt`` succeeds when ``conversations=None`` and triggers
       custody cleanup for the delivered task.
    """
    import json

    import custom_agents.lease_loss_wind_down as wind_down
    from custom_agents.lease_loss_wind_down import (
        LeaseLossWindDown,
        _handed_back,
        _publish_handback,
        _release_task,
    )
    from custom_agents.protocol1_work import AgentProtocol1WorkBridge
    from custom_messages.contracts.worker_handback_v1 import (
        HANDBACK_INTERRUPTED,
        HANDBACK_NOT_STARTED,
        WIND_DOWN_LEASE_LOST,
        WorkerLeaseLossEvidenceV1,
    )
    from custom_transport.protocol1.durable_outbox import Protocol1DurableOutbox
    from storage.protocol1_durable_repository import Protocol1DurableOutboxRepository
    from storage.protocol1_replay_ledger import Protocol1ReplayLedger
    from team_services.work_inbox import TeamWorkInbox

    monkeypatch.setattr(wind_down, "HANDBACK_PUBLISH_RETRY_SECONDS", 0.01)

    clock = _FakeClock()
    ids = _build_identities(tmp_path, clock)
    trust = ids["trust"]
    gw_id = ids["gw"]
    ts_id = ids["ts"]
    w1_id = ids["worker"]

    # 3. Wind-down _publish_handback with real AgentProtocol1WorkBridge + Protocol1DurableOutbox.
    events_order: list[str] = []
    published_frames: list[tuple[str, dict[str, Any]]] = []
    closed_tasks: list[str] = []
    fail_next_publish = [True]

    class _FlakyHandbackJS:
        async def publish(
            self,
            subject: str,
            payload: bytes,
            *,
            headers: dict[str, str] | None = None,
            timeout: float | None = None,
        ) -> SimpleNamespace:
            if fail_next_publish[0]:
                fail_next_publish[0] = False
                events_order.append(f"p1_fail:{subject}")
                raise RuntimeError("transient NATS outage")
            frame = json.loads(payload.decode("utf-8"))
            published_frames.append((subject, frame))
            events_order.append(
                f"p1_ok:{frame['kind']}:{frame['body']['task_id']}:{frame['body']['disposition']}"
            )
            return SimpleNamespace(stream="UA1_TEAM_WORK", seq=len(published_frames))

    async def _fake_send_message(**kwargs: Any) -> None:
        env = kwargs["message"]
        events_order.append(f"lead:{kwargs['routing_key']}:{env.msg_content.handed_back.task_id}")

    storage = _sqlite(tmp_path, "live_reg_2.db")
    outbox_repo = Protocol1DurableOutboxRepository(storage)
    replay_ledger = Protocol1ReplayLedger(storage, receiver_scope=f"team~{TEAM}")
    worker_outbox = Protocol1DurableOutbox(
        repository=outbox_repo,
        js=_FlakyHandbackJS(),
        identity_provider=lambda: w1_id,
        owner_scope=f"agent:{TEAM}:worker_1",
        clock=clock,
    )
    real_bridge = AgentProtocol1WorkBridge(
        team_id=TEAM,
        agent_id="worker_1",
        outbox=worker_outbox,
        replay_ledger=Protocol1ReplayLedger(storage, receiver_scope="agent~worker_1"),
        identity_provider=lambda: w1_id,
        on_task_request=AsyncMock(return_value=ReplayStatus.NEW),
        custody_coordinator=SimpleNamespace(record_task_closed=lambda tid: closed_tasks.append(tid)),
        owns_outbox_drainer=False,
        clock=clock,
    )

    tm = TaskManager(storage_settings=storage)
    tm.set_owner_identity("worker_1", "Worker-1", TEAM, "WebResearchAgent")
    header = MessageHeader(
        from_agent_id="lead_1",
        to_routing_path=f"{TEAM}_WebResearchAgent",
        response_routing_key="lead_1",
    )
    meta = MessageMeta(requester_type=RequesterType.AGENT_REQUESTER, to_named_agent_type="WebResearchAgent")

    # (a) & (b) protocol1_custody=True task with custody_token=3:
    # attempt 1 returns PublishAttemptResult(published=False) -> retried;
    # attempt 2 publishes signed task.handback with custody_token=3 exclusively (zero legacy team_comms sends).
    p1_task = Task(task_id="hb_task_1", task_type=MessageMetaType.REQUEST, problem_statement="Run report")
    tm.add_task(p1_task, header, meta, owner_person_id="usr_alice", protocol1_custody=True)
    p1_info = tm.get_task_info("hb_task_1")
    assert p1_info is not None
    p1_info.custody_token = 3

    worker_stub = SimpleNamespace(
        id="worker_1",
        name="Worker-1",
        team_id=TEAM,
        named_agent_type="WebResearchAgent",
        task_manager=tm,
        team_comms=SimpleNamespace(send_message=AsyncMock(side_effect=_fake_send_message)),
        _protocol1_work_bridge=real_bridge,
        _lease_loss_wind_down=None,
        _logger=logging.getLogger("test.reg.wind_down"),
    )
    state = LeaseLossWindDown(
        evidence=WorkerLeaseLossEvidenceV1(
            launch_id="launch_reg_1",
            cause=WIND_DOWN_LEASE_LOST,
            reason="stale_launch_lease",
            lease_lost_at_utc=clock.now,
        ),
        deadline=datetime.now(timezone.utc) + timedelta(minutes=5),
    )
    worker_stub._lease_loss_wind_down = state
    handed = _handed_back(
        p1_task, header, meta, disposition=HANDBACK_INTERRUPTED, prior_state=ProgressState.IN_PROGRESS.value
    )
    assert await _publish_handback(worker_stub, state, handed) is True
    assert events_order == [
        f"p1_fail:ua.v1.{TEAM}.{w1_id.runtime}.work.team",
        "p1_ok:task.handback:hb_task_1:interrupted",
        "p1_ok:task.handback:hb_task_1:interrupted",
    ]
    worker_stub.team_comms.send_message.assert_not_awaited()
    assert len(published_frames) == 2
    assert published_frames[0][0].endswith(".work.team")
    assert published_frames[0][1]["body"]["custody_token"] == 3
    assert published_frames[0][1]["body"]["disposition"] == "interrupted"

    await _release_task(worker_stub, "hb_task_1")
    assert tm.get_task_info("hb_task_1") is None
    assert closed_tasks == ["hb_task_1"]

    # (c) Interrupted task with missing custody_token: logs error and returns False (keeps task in saved state)
    # without emitting an invalid interrupted frame or spinning on ValueError.
    events_order.clear()
    caplog.clear()
    missing_tok_task = Task(
        task_id="hb_p1_missing_tok", task_type=MessageMetaType.REQUEST, problem_statement="Missing token"
    )
    tm.add_task(missing_tok_task, header, meta, owner_person_id="usr_alice", protocol1_custody=True)
    handed_missing_tok = _handed_back(
        missing_tok_task,
        header,
        meta,
        disposition=HANDBACK_INTERRUPTED,
        prior_state=ProgressState.IN_PROGRESS.value,
    )
    with caplog.at_level(logging.ERROR, logger="test.reg.wind_down"):
        assert await _publish_handback(worker_stub, state, handed_missing_tok) is False
    assert events_order == []
    assert "worker_p1_handback_missing_custody_token" in caplog.text

    # (d) not_started task without custody_token still sends signed task.handback (copy-first + primary).
    events_order.clear()
    p1_unstarted = Task(
        task_id="hb_p1_unstarted", task_type=MessageMetaType.REQUEST, problem_statement="Unstarted p1"
    )
    tm.add_task(p1_unstarted, header, meta, owner_person_id="usr_alice", protocol1_custody=True)
    handed_unstarted = _handed_back(
        p1_unstarted, header, meta, disposition=HANDBACK_NOT_STARTED, prior_state=ProgressState.ACCEPTED.value
    )
    assert await _publish_handback(worker_stub, state, handed_unstarted) is True
    assert events_order == [
        "p1_ok:task.handback:hb_p1_unstarted:not_started",
        "p1_ok:task.handback:hb_p1_unstarted:not_started",
    ]
    assert "custody_token" not in published_frames[-1][1]["body"]

    # 4. TeamWorkInbox._handle_delivery_receipt works cleanly when conversations=None.
    cleaned_tasks: list[str] = []
    custody_stub = SimpleNamespace(
        handle_delivery_receipt_cleanup=AsyncMock(side_effect=lambda tid: cleaned_tasks.append(tid))
    )
    inbox = TeamWorkInbox(
        team_id=TEAM,
        live_fn=lambda: None,
        conversations=None,
        outbox_repository=outbox_repo,
        replay_ledger=replay_ledger,
        custody=custody_stub,
        outbox=None,
        refresh_trust_fn=None,
        owner_scope=f"team_services:{TEAM}",
        clock=clock,
        logger=logging.getLogger("test.reg.work_inbox"),
    )
    receipt_signed = sign_durable_frame(
        identity=gw_id,
        kind="delivery.receipt",
        team=TEAM,
        body={
            "receipt_id": "rcpt_reg_1",
            "delivered_message_id": "019a0000-0000-7000-8000-000000000001",
            "task_id": "hb_task_1",
            "conversation_id": "conv_reg_2",
            "via": "immediate",
        },
        audience={"installation": INSTALLATION, "team": TEAM, "target": "team_services", "id": TEAM},
        issued_at=clock.now,
    )
    receipt_delivery = _make_delivery(
        trust,
        receipt_signed,
        receiver=Receiver(INSTALLATION, TEAM, "team_services", TEAM, ts_id.runtime),
        receiver_scope=f"team~{TEAM}",
        now=clock.now,
    )
    assert await inbox._handle_delivery_receipt(receipt_delivery) is ReplayStatus.NEW
    assert cleaned_tasks == ["hb_task_1"]


@pytest.mark.asyncio
async def test_f20_empty_escalation_answer_produces_schema_valid_frame_and_di8_metadata_preserved(
    tmp_path: Path,
) -> None:
    """F20 (GEN-5) & F28 (DI-8): Empty escalation responses supply fallback text passing verify_frame;
    build_task_answer_body rejects empty any_of bodies; scheduled_job_id and inline replied_message
    are preserved across protocol 1 decode, confirm_protocol1_custody, handback, and delegated request."""

    import logging
    from unittest.mock import AsyncMock

    from custom_agents.lease_loss_wind_down import HANDBACK_NOT_STARTED, _handed_back
    from custom_agents.protocol1_delegation import build_task_answer_body
    from custom_agents.protocol1_work import (
        AgentProtocol1WorkBridge,
        decode_task_request_envelope,
        dispatch_agent_protocol1_outbound,
    )
    from custom_agents.task_manager import confirm_protocol1_custody
    from custom_messages.contracts.replied_message_v1 import RepliedMessage
    from custom_messages.wire.encoding import format_timestamp
    from custom_messages.wire.frame import Receiver, verify_frame
    from custom_transport.protocol1.authority_tokens import root_task_token
    from custom_transport.protocol1.durable_outbox import Protocol1DurableOutbox
    from storage.protocol1_durable_repository import Protocol1DurableOutboxRepository
    from storage.protocol1_replay_ledger import Protocol1ReplayLedger, ReplayStatus

    from tests.message_contract_support import NOW as FIXTURE_NOW

    clock = _FakeClock(FIXTURE_NOW)
    env = _build_identities(tmp_path / "trust", clock)
    trust, gw_id, lead_id, lead_agent, w1_id = (
        env["trust"],
        env["gw"],
        env["lead"],
        env["lead_agent"],
        env["worker"],
    )
    storage = _sqlite(tmp_path, "f20_di8.db")
    outbox_repo = Protocol1DurableOutboxRepository(storage)
    published: list[tuple[str, bytes, dict[str, str]]] = []

    class _CaptureJS:
        async def publish(
            self,
            subject: str,
            payload: bytes,
            *,
            headers: dict[str, str] | None = None,
            timeout: float | None = None,
        ) -> SimpleNamespace:
            _ = timeout
            published.append((subject, payload, dict(headers or {})))
            return SimpleNamespace(stream="UA1_TEST", seq=len(published))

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
        owns_outbox_drainer=False,
        clock=clock,
    )

    # 1. F20: build_task_answer_body fails fast when all any_of fields are absent.
    with pytest.raises(ValueError, match="at least one of"):
        build_task_answer_body(question_id="q_empty", task_id="t_empty", text="")

    # 2. F20: dispatch_agent_protocol1_outbound with empty escalation Task(RESPONSE) produces schema-valid task.answer!
    lead_tm = TaskManager(storage_settings=storage)
    lead_tm.set_owner_identity(lead_agent, "TeamLead", TEAM, "TeamArchitect")
    esc_ctx = ManagerEscalationContext(
        escalation_id="q_esc_empty_1",
        escalation_type="needs_user_input",
        source_task_id="work_esc_1",
        source_agent_id="worker_1",
        source_agent_name="Worker 1",
        original_requester="worker_task",
        reply_question_id="q_esc_empty_1",
        reply_worker_agent_id="worker_1",
        reply_worker_task_id="work_esc_1",
    )
    lead_tm.add_task(
        Task(task_id="q_esc_empty_1", parent_task_id="work_esc_1", task_type=MessageMetaType.REQUEST, problem_statement="Ask user"),
        MessageHeader(from_agent_id="worker_1", to_routing_path=lead_agent, response_routing_key="worker_1"),
        MessageMeta(from_agent_name="worker_1", manager_escalation=esc_ctx),
        owner_person_id="usr_alice",
    )
    lead_stub = SimpleNamespace(
        id=lead_agent,
        team_id=TEAM,
        is_team_lead=True,
        task_manager=lead_tm,
        _protocol1_work_bridge=bridge,
        _protocol1_custody_coordinator=None,
        _logger=logging.getLogger("test.f20"),
    )
    empty_resp = Task(
        task_id="q_esc_empty_1",
        parent_task_id="work_esc_1",
        task_type=MessageMetaType.RESPONSE,
        problem_statement="Ask user",
        task_state=[(ProgressState.CANCELLED, format_timestamp(clock.now))],
        answer=None,
        errors=None,
        attachments=[],
    )
    sent = await dispatch_agent_protocol1_outbound(
        lead_stub,
        envelope=MessageEnvelope(
            msg_content=empty_resp,
            msg_header=MessageHeader(from_agent_id=lead_agent, to_routing_path="worker_1", response_routing_key=lead_agent),
            msg_meta=MessageMeta(from_agent_name=lead_agent, manager_escalation=esc_ctx),
        ),
        routing_key="worker_1",
    )
    assert sent is True
    assert len(published) == 1
    subj, raw_bytes, hdrs = published[0]
    verified_ans = verify_frame(
        raw_bytes,
        arrived_on=subj,
        receiver=Receiver(INSTALLATION, TEAM, "agent", "worker_1", w1_id.runtime, agent_role="worker"),
        trust=trust,
        now=clock.now,
        replay=lambda _k: None,
        headers=hdrs,
        stored_at=clock.now,
    )
    assert verified_ans.frame.kind == "task.answer"
    assert verified_ans.raw["body"]["text"] == "Escalation ended (cancelled)."

    # 3. F28 (DI-8): Inline replied_message preserved on send_delegated_task_request -> decode_task_request_envelope,
    # and scheduled_job_id populated from task_context.schedule_id on decode, confirm_protocol1_custody, and _handed_back.
    published.clear()
    sched_auth = root_task_token(
        gw_id,
        team=TEAM,
        person_ref="p-alice11111111111111111",
        root_task_id="task_di8_1",
        request_id="req_di8_1",
        issued=clock.now,
    )
    sched_auth_record = AuthorityTokenRecord.model_validate({**sched_auth, "schedule_id": "sched_di8_42"})
    replied = RepliedMessage(
        author="requester",
        author_name="Alice",
        text="Prior context message",
        quoted_text="Prior context",
        sent_at=format_timestamp(clock.now),
        shortened=False,
    )
    req_task = Task(
        task_id="task_di8_1",
        parent_task_id="root_di8",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Summarize prior context",
        replied_message=replied,
    )
    await bridge.send_delegated_task_request(
        task=req_task,
        target_kind="agent",
        target_id="worker_1",
        root_task_id="task_di8_1",
        origin="delegation",
        reply_target="agent",
        reply_id=lead_agent,
        authority=sched_auth,
    )
    primary_pub = [item for item in published if ".work.agent." in item[0]][-1]
    verified_req = verify_frame(
        primary_pub[1],
        arrived_on=primary_pub[0],
        receiver=Receiver(INSTALLATION, TEAM, "agent", "worker_1", w1_id.runtime, agent_role="worker"),
        trust=trust,
        now=clock.now,
        replay=lambda _k: None,
        headers=primary_pub[2],
        stored_at=clock.now,
    )
    decoded_req = decode_task_request_envelope(verified_req, receiver_agent_id="worker_1")
    decoded_task = decoded_req.envelope.msg_content
    assert isinstance(decoded_task, Task)
    assert decoded_task.replied_message is not None
    assert decoded_task.replied_message.text == "Prior context message"
    assert decoded_task.replied_message.author_name == "Alice"

    # confirm_protocol1_custody copies task_context.schedule_id into GatewayContext.scheduled_job_id,
    # and _handed_back preserves it on HandedBackTaskV1.schedule_id.
    worker_tm = TaskManager(storage_settings=_sqlite(tmp_path, "di8_worker.db"))
    worker_tm.set_owner_identity("worker_1", "Worker 1", TEAM, "Researcher")
    worker_tm.add_task(
        Task(
            task_id="pool_di8_sched",
            parent_task_id="root_di8",
            task_type=MessageMetaType.REQUEST,
            problem_statement="Run scheduled job",
        ),
        MessageHeader(from_agent_id=lead_agent, to_routing_path="worker_1", response_routing_key=lead_agent),
        MessageMeta(from_agent_name=lead_agent),
        owner_person_id=None,
        protocol1_custody=True,
        awaiting_custody=True,
    )
    assert confirm_protocol1_custody(
        worker_tm,
        "pool_di8_sched",
        custody_token=1,
        sequence=1,
        custody_window={"renewed_by": "host_record", "seconds": 300},
        owner_person_id="usr_alice",
        task_context=sched_auth_record,
    )
    confirmed_info = worker_tm.get_task_info("pool_di8_sched")
    assert confirmed_info is not None
    assert confirmed_info.meta.gateway_context is not None
    assert confirmed_info.meta.gateway_context.scheduled_job_id == "sched_di8_42"
    hb_record = _handed_back(
        confirmed_info.task,
        confirmed_info.header,
        confirmed_info.meta,
        disposition=HANDBACK_NOT_STARTED,
        prior_state=ProgressState.ACCEPTED.value,
    )
    assert hb_record.schedule_id == "sched_di8_42"

    # When task_context has no schedule_id (MISSING sentinel), _handed_back produces schedule_id=None cleanly.
    unscheduled_meta = MessageMeta(
        from_agent_name=lead_agent,
        gateway_context=GatewayContext(
            task_context=AuthorityTokenRecord.model_validate(sched_auth),
            canonical_user_id="usr_alice",
        ),
    )
    hb_unscheduled = _handed_back(
        confirmed_info.task,
        confirmed_info.header,
        unscheduled_meta,
        disposition=HANDBACK_NOT_STARTED,
        prior_state=ProgressState.ACCEPTED.value,
    )
    assert hb_unscheduled.schedule_id is None
