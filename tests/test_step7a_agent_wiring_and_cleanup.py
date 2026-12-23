"""Checkpoint 4c tests: agent-side Step 7a protocol 1 wiring, per-run tokens, and legacy cleanup."""

from __future__ import annotations

import asyncio
import json
import logging
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest

import custom_agents.lease_loss_wind_down as wind_down
from access_control.authority_verifier import (
    AuthorityTokenVerifier,
    use_process_verifier,
)
from custom_agents.agent_runtime_state import (
    AgentPendingWorkState,
    AgentProtocol1Collaborators,
    AgentRuntimeHousekeepingState,
    AgentStoreRegistry,
    AgentTurnExecutionState,
    AgentWorkerPoolState,
)
from custom_agents.conversation_store import ConversationStore
from custom_agents.deferred_message_runtime import (
    DeferredInboxOwner,
    DeferredMessageInbox,
)
from custom_agents.delegated_work_runtime import (
    record_publication,
    report_held_delegated_tasks,
)
from custom_agents.lease_loss_wind_down import (
    HANDBACK_INTERRUPTED,
    HANDBACK_NOT_STARTED,
    WIND_DOWN_LEASE_LOST,
    LeaseLossWindDown,
    _handed_back,
    _publish_handback,
    _release_task,
)
from custom_agents.protocol1_delegation import (
    build_setup_task_question_body,
    build_task_answer_body,
)
from custom_agents.protocol1_work import (
    AgentProtocol1WorkBridge,
    _resolve_delegated_task_authority,
    build_agent_protocol1_work_bridge,
    build_task_question_body,
    decode_task_request_envelope,
    dispatch_agent_protocol1_outbound,
    dispatch_protocol1_outbound,
    send_agent_outbound,
)
from custom_agents.schedule_permits import attach_owner_permit, attach_run_permit
from custom_agents.scheduled_run_contexts import (
    NOT_STARTED_REPLY_MISMATCH,
    ScheduledRun,
    _verify_signed_reply,
    sign_memory_review_for_protocol1,
    sign_scheduled_run,
    sign_system_run_async,
)
from custom_agents.scheduled_runtime import _enqueue_owner_run
from custom_agents.strands_agent import UniversalAgent
from custom_agents.task_manager import TaskManager, confirm_protocol1_custody
from custom_agents.task_message_runtime import (
    _handle_task_response,
    handle_secure_credential_collection_result,
    handle_task_request,
)
from custom_agents.worker_handback_runtime import (
    handle_protocol1_confirmation_timeout_handback,
)
from custom_messages.contracts.access_v2 import (
    PersonStanding,
    ScheduleRunIdentityV1,
    TaskContextV1,
    TeamPersonV1,
)
from custom_messages.contracts.credentials_v1 import (
    DELEGATE_CREDENTIAL_REQUEST_REFUSAL,
    SecureCredentialCollectionRequest,
    SecureCredentialCollectionResult,
)
from custom_messages.contracts.delegated_work_v1 import DelegatedTaskClaimedV1
from custom_messages.contracts.envelope_v1 import MessageEnvelope
from custom_messages.contracts.replied_message_v1 import RepliedMessage
from custom_messages.contracts.routing_v1 import (
    GatewayContext,
    ManagerEscalationContext,
    MessageHeader,
    MessageMeta,
)
from custom_messages.contracts.schedule_v1 import ScheduledMessage
from custom_messages.contracts.task_v1 import (
    AfterActionReport,
    Task,
    TaskAnswer,
    TaskQuery,
    TaskQueryChoiceOption,
)
from custom_messages.contracts.worker_handback_v1 import WorkerLeaseLossEvidenceV1
from custom_messages.enums import (
    MessageMetaType,
    ProgressState,
    RequesterType,
    ScheduleManagementClass,
    SystemScheduleKind,
)
from custom_messages.system_schedules import STALE_CONVERSATION_SCHEDULE_NAME_PREFIX
from custom_messages.wire.authority_bindings import AuthorityTokenRecord
from custom_messages.wire.encoding import format_timestamp
from custom_messages.wire.frame import Receiver, verify_frame
from custom_transport.protocol1.authority_tokens import (
    root_task_token,
    schedule_permit_token,
)
from custom_transport.protocol1.live import NO_ANSWER_IN_TIME, ServiceUnavailable
from protocol1_durable.durable_outbox import Protocol1DurableOutbox, sign_durable_frame
from storage.protocol1_durable_types import DeliveryRefused, DurableDelivery
from storage.access_repository import AccessRepository
from storage.config import SqliteStorageSettings, StorageSettings
from storage.delegated_task_repository import DELEGATED_FAILED, DelegatedTaskRepository
from storage.protocol1_durable_repository import Protocol1DurableOutboxRepository
from storage.protocol1_replay_ledger import (
    Protocol1ReplayLedger,
    ReplayAdmission,
    ReplayStatus,
)
from storage.team_custody_repository import TeamCustodyRepository
from team_services.work_inbox import TeamWorkInbox
from tests.broker_access_support import broker_person_ref, broker_scheduler_identity
from tests.message_contract_support import NOW as FIXTURE_NOW
from tests.protocol1_custody_support import (
    claim_custody_record,
    make_new_custody_request,
    make_session_doc,
)
from tests.protocol1_receiver_support import example_identity
from tests.scheduled_run_support import (
    ANN,
    SCHEDULE_ID,
    build_world,
    claim,
    issue_permits,
    record_ann,
    save_schedule,
)
from tests.scheduled_run_support import TEAM as SCHED_TEAM
from tests.test_step7a_custody_runtime_and_bridge import (
    INSTALLATION,
    TEAM,
    _build_identities,
    _FakeClock,
    _FakeJetStream,
)
from tests.test_turn_action_outbox import _make_agent

NOW = datetime(2026, 12, 2, 10, 0, 0, tzinfo=timezone.utc)
ALICE_REF = "p-alice11111111111111111"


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
    raw_bytes = signed.frame_bytes if hasattr(signed, "frame_bytes") else signed.frame_text.encode("utf-8")
    verified = verify_frame(
        raw_bytes, trust=trust, receiver=receiver, arrived_on=signed.subject, now=now, replay=lambda _k: None
    )
    return DurableDelivery(
        verified=verified,
        admission=ReplayAdmission.from_verified(receiver_scope, verified, now=now),
        message=None,
        stored_at=now,
        arrived_on=signed.subject,
    )


def _open_worker2(trust: Any, ids: dict[str, Any], clock: _FakeClock, *, session_id: str) -> Any:
    w1_id = ids["worker"]
    doc = make_session_doc(
        ids["ts"],
        sess_id=session_id,
        agent_id="worker_2",
        agent_type=ids["worker_agent_type"],
        agent_role="worker",
        runtime=w1_id.certificate.runtime,
        placement_revision=1,
        started_at=clock.now,
        ends_at=clock.now + timedelta(days=7),
        issued_at=clock.now,
    )
    trust.add(json.dumps(doc, separators=(",", ":")).encode("utf-8"), now=clock.now)
    return w1_id.with_session("worker_2", session_id)


def _record_alice_verifier(
    storage: StorageSettings, trust: Any, clock: _FakeClock, *, with_clock: bool = False
) -> AuthorityTokenVerifier:
    access_repo = AccessRepository(storage)
    access_repo.record_person(
        TeamPersonV1(
            person_ref=ALICE_REF,
            team_id=TEAM,
            person_id="usr_alice",
            roles=("member",),
            standing=PersonStanding.ACTIVE,
            changed_at_utc=clock.now,
        )
    )
    kw: dict[str, Any] = {"trust": trust, "installation": INSTALLATION, "people": access_repo}
    if with_clock:
        kw["clock"] = clock
    return AuthorityTokenVerifier(**kw)


def _seed_claimed_custody(
    custody_repo: TeamCustodyRepository,
    *,
    task_id: str,
    root_task_id: str,
    request_id: str,
    lead_agent_id: str,
    w1_id: Any,
    pool_type: str,
    clock: _FakeClock,
    dispatch_message_id: str,
    authority_token: Any = None,
    target_kind: str = "pool",
    target_id: str | None = None,
    task_number: int = 1,
    copy_ttl_minutes: int = 10,
) -> None:
    custody_repo.record_task_request_copy(
        make_new_custody_request(
            task_id,
            team_id=TEAM,
            root_task_id=root_task_id,
            parent_task_id=root_task_id,
            request_id=request_id,
            task_number=task_number,
            requester_id=lead_agent_id,
            target_kind=target_kind,
            target_id=target_id or pool_type,
            dispatch_message_id=dispatch_message_id,
            authority_token=authority_token,
            person_ref=ALICE_REF,
            copy_expires_at=clock.now + timedelta(minutes=copy_ttl_minutes),
            now=clock.now,
        )
    )
    claim_custody_record(
        custody_repo,
        task_id,
        "worker_1",
        team_id=TEAM,
        claimant_runtime_id=w1_id.runtime,
        claimant_agent_type=pool_type,
        now=clock.now,
    )


def _make_host(identity: Any, *, js: Any = None) -> SimpleNamespace:
    nc = SimpleNamespace(jetstream=lambda: js) if js is not None else None
    return SimpleNamespace(
        team=TEAM,
        profile=SimpleNamespace(runtime=identity.runtime),
        host=SimpleNamespace(identity=identity, nc=nc),
        loop=None,
    )


def _agent_aud(agent_id: str) -> dict[str, str]:
    return {"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": agent_id}


def _agent_receiver(agent_id: str, runtime: str, *, role: str) -> Receiver:
    return Receiver(INSTALLATION, TEAM, "agent", agent_id, runtime, agent_role=role)


def _custody_confirmed_wire(task_id: str) -> dict[str, Any]:
    return {
        "task_id": task_id,
        "custody_token": 1,
        "sequence": 1,
        "reason": "claimed",
        "custody_window": {"renewed_by": "host_record", "seconds": 300},
    }


def _seed_lead_root_and_sub(
    lead_tm: TaskManager,
    *,
    lead_agent_id: str,
    root_id: str,
    sub_id: str,
    pool_type: str,
    root_tok: Any = None,
    conv_id: str = "conv_1",
    sub_to_path: str | None = None,
    protocol1_custody: bool = False,
) -> None:
    root_gw = (
        GatewayContext(
            canonical_user_id="usr_alice",
            delivery_ref="edge:web:1",
            task_context=AuthorityTokenRecord.model_validate(root_tok),
        )
        if root_tok is not None
        else None
    )
    sub_gw = (
        GatewayContext(canonical_user_id="usr_alice", task_context=AuthorityTokenRecord.model_validate(root_tok))
        if root_tok is not None
        else None
    )
    add_kw: dict[str, Any] = {"owner_person_id": "usr_alice"}
    if protocol1_custody:
        add_kw["protocol1_custody"] = True
    lead_tm.add_task(
        Task(task_id=root_id, task_type=MessageMetaType.REQUEST, problem_statement="Root"),
        MessageHeader(from_agent_id="gateway", to_routing_path=lead_agent_id),
        MessageMeta(
            requester_type=RequesterType.USER_REQUESTER,
            conversation_id=conv_id if root_gw is not None else None,
            gateway_context=root_gw,
        ),
        **add_kw,
    )
    lead_tm.add_subtask(
        root_id,
        Task(task_id=sub_id, parent_task_id=root_id, task_type=MessageMetaType.REQUEST, problem_statement="Sub"),
        MessageHeader(
            from_agent_id=lead_agent_id,
            to_routing_path=sub_to_path or f"{TEAM}_{pool_type}",
            response_routing_key=lead_agent_id if sub_to_path is None else None,
        ),
        MessageMeta(
            requester_type=RequesterType.AGENT_REQUESTER,
            to_named_agent_type=pool_type if sub_to_path is None else None,
            gateway_context=sub_gw,
        ),
    )


def _add_system_schedule(
    world: Any,
    *,
    schedule_id: str,
    schedule_name: str,
    system_kind: SystemScheduleKind,
    task_id: str,
    stmt: str,
    owner_vouched: bool = False,
) -> None:
    kw: dict[str, Any] = {"claim_team_id": SCHED_TEAM, "claim_named_agent_type": "TeamArchitect"}
    if owner_vouched:
        kw["owner_vouched"] = True
    world.store.add(
        ScheduledMessage(
            schedule_id=schedule_id,
            schedule_name=schedule_name,
            management_class=ScheduleManagementClass.SYSTEM,
            system_schedule_kind=system_kind,
            payload=Task(task_id=task_id, task_type=MessageMetaType.REQUEST, problem_statement=stmt),
            payload_header=MessageHeader(from_agent_id="lead_1", to_routing_path="lead_1"),
            payload_meta=MessageMeta(gateway_context=GatewayContext(canonical_user_id=ANN)),
            interval_ms=3_600_000,
            next_fire_at=(datetime.now(timezone.utc) + timedelta(hours=1)).isoformat(),
        ),
        **kw,
    )


@pytest.mark.asyncio
async def test_dispatch_agent_protocol1_outbound_covers_all_step7a_kinds_and_decision43_pool_rejoin(
    tmp_path: Path,
) -> None:
    """Outbound Step 7a dispatch routes every moved agent/pool kind through AgentProtocol1WorkBridge."""

    clock = _FakeClock()
    ids = _build_identities(tmp_path, clock)
    root_tok = AuthorityTokenRecord.model_validate(
        root_task_token(
            ids["gw"], team=TEAM, person_ref=ALICE_REF, root_task_id="root_4c", request_id="req_4c", issued=clock.now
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
    manager = TaskManager(storage_settings=_sqlite(tmp_path, "outbound_4c.db"))
    manager.set_owner_identity("lead_1", "TeamArchitect", TEAM, "TeamArchitect")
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
        logger=logging.getLogger("test.step7a.outbound"),
        named_agent_type_queue_map={"Researcher": f"{TEAM}_Researcher", "TeamArchitect": f"{TEAM}_TeamArchitect"},
        known_agents=SimpleNamespace(
            agent_map={"lead_1": SimpleNamespace(
                is_team_lead=True,
                named_agent_type="TeamArchitect",
                protocol1=AgentProtocol1Collaborators(),
                worker_pool_state=AgentWorkerPoolState(),
                runtime_housekeeping=AgentRuntimeHousekeepingState(),
            )}
        ),
        task_manager=manager,
        turn_execution=AgentTurnExecutionState(),
        protocol1=AgentProtocol1Collaborators(
            agent_host=SimpleNamespace(ensure_pool_type_granted=_ensure_pool),
            work_bridge=bridge,
        ),
        worker_pool_state=AgentWorkerPoolState(),
        runtime_housekeeping=AgentRuntimeHousekeepingState(),
    )

    # 1. Pool Task(REQUEST) -> proactive catalog rejoin + pool dispatch with Decision 43 token.
    pool_env = MessageEnvelope(
        msg_content=Task(
            task_id="sub_pool_1",
            parent_task_id="root_4c",
            task_type=MessageMetaType.REQUEST,
            problem_statement="Research",
        ),
        msg_header=MessageHeader(
            from_agent_id="lead_1", to_routing_path=f"{TEAM}_Researcher", response_routing_key="lead_1"
        ),
        msg_meta=MessageMeta(
            to_named_agent_type="Researcher",
            requester_type=RequesterType.AGENT_REQUESTER,
            gateway_context=GatewayContext(canonical_user_id="usr_alice", task_context=root_tok),
        ),
    )
    assert await dispatch_protocol1_outbound(agent, envelope=pool_env, routing_key=f"{TEAM}_Researcher") is True
    assert rejoined_types == ["Researcher"]
    kw = bridge.send_delegated_task_request.await_args.kwargs
    assert (kw["target_kind"], kw["target_id"], kw["root_task_id"], kw["authority"]["bound_to"]["id"]) == (
        "pool",
        "Researcher",
        "root_4c",
        "root_4c",
    )
    assert kw["worker_handoff_packet"] is not None
    assert kw["worker_handoff_packet"].root_task_id == "root_4c"
    assert kw["worker_handoff_packet"].parent_task_id == "root_4c"

    # 2. Named agent Task(REQUEST) -> target_kind="agent".
    named_env = MessageEnvelope(
        msg_content=Task(
            task_id="sub_named_1", parent_task_id="root_4c", task_type=MessageMetaType.REQUEST, problem_statement="Code"
        ),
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
    permit = AuthorityTokenRecord.model_validate(
        schedule_permit_token(
            broker_scheduler_identity(TEAM),
            team=TEAM,
            schedule_id="sched_local_1",
            person_ref=ALICE_REF,
            issued=clock.now,
        )
    )
    permit_env = MessageEnvelope(
        msg_content=Task(
            task_id="sub_bad_permit",
            parent_task_id="root_4c",
            task_type=MessageMetaType.REQUEST,
            problem_statement="Bad",
        ),
        msg_header=MessageHeader(from_agent_id="lead_1", to_routing_path="worker_9", response_routing_key="lead_1"),
        msg_meta=MessageMeta(
            requester_type=RequesterType.AGENT_REQUESTER,
            gateway_context=GatewayContext(
                canonical_user_id="usr_alice",
                schedule_run=ScheduleRunIdentityV1(
                    context_id="schedule_run_abc", started_at_utc=clock.now, permit=permit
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

    # 6. worker_result, blocking manager_escalation, AAR, TaskQuery(REQ/RES), DelegatedTaskClaimedV1.
    lead_route = f"{TEAM}_TeamArchitect"
    wr_env = MessageEnvelope(
        msg_content=Task(
            task_id="worker_report_1",
            parent_task_id="sub_w1",
            task_type=MessageMetaType.REQUEST,
            problem_statement="Audit summary",
        ),
        msg_header=MessageHeader(from_agent_id="worker_1", to_routing_path=lead_route),
        msg_meta=MessageMeta(
            requester_type=RequesterType.AGENT_REQUESTER,
            is_response_requested=False,
            manager_escalation=ManagerEscalationContext(
                escalation_id="worker_report_1", escalation_type="worker_result", source_task_id="sub_w1"
            ),
        ),
    )
    assert await dispatch_agent_protocol1_outbound(agent, envelope=wr_env, routing_key=lead_route) is True
    assert bridge.send_task_report.await_args.kwargs["recipient_agent_id"] == "lead_1"
    assert bridge.send_task_report.await_args.kwargs["worker_result_task"].task_id == "worker_report_1"

    esc_env = MessageEnvelope(
        msg_content=Task(
            task_id="esc_block_1",
            parent_task_id="sub_w1",
            task_type=MessageMetaType.REQUEST,
            problem_statement="Need help",
        ),
        msg_header=MessageHeader(from_agent_id="worker_1", to_routing_path=lead_route),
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
    assert await dispatch_agent_protocol1_outbound(agent, envelope=esc_env, routing_key=lead_route) is True
    assert bridge.send_agent_task_question.await_args.kwargs["recipient_agent_id"] == "lead_1"
    assert bridge.send_agent_task_question.await_args.kwargs["escalation_task"].task_id == "esc_block_1"

    for content, frm, to_id in (
        (
            AfterActionReport(
                report_id="aar_1", source_task_id="sub_w1", parent_task_id="root_4c", summary="Lesson learned"
            ),
            "worker_1",
            "lead_1",
        ),
        (
            TaskQuery(
                task_query_id="query_1",
                query_type=MessageMetaType.REQUEST,
                parent_task_id="sub_w1",
                message="Which env?",
            ),
            "worker_1",
            "lead_1",
        ),
        (
            TaskQuery(
                task_query_id="query_1",
                query_type=MessageMetaType.RESPONSE,
                parent_task_id="sub_w1",
                message="Staging",
                selected_choice_ids=["staging"],
            ),
            "lead_1",
            "worker_1",
        ),
        (
            DelegatedTaskClaimedV1(
                claim_id="claim_1",
                team_id=TEAM,
                task_id="sub_w1",
                parent_task_id="root_4c",
                worker_agent_id="worker_1",
                claimed_at_utc=clock.now,
            ),
            "worker_1",
            "lead_1",
        ),
    ):
        env = MessageEnvelope(
            msg_content=content,
            msg_header=MessageHeader(from_agent_id=frm, to_routing_path=to_id),
            msg_meta=MessageMeta(requester_type=RequesterType.AGENT_REQUESTER),
        )
        assert await dispatch_agent_protocol1_outbound(agent, envelope=env, routing_key=to_id) is True

    assert bridge.send_task_report.await_args.kwargs["lessons_report"].report_id == "aar_1"
    assert bridge.send_agent_task_question.await_args.kwargs["query"].task_query_id == "query_1"
    assert bridge.send_task_answer.await_args.kwargs["question_id"] == "query_1"
    assert bridge.send_task_answer.await_args.kwargs["selected_choice_ids"] == ["staging"]
    bridge.send_task_claimed.assert_awaited_once()


@pytest.mark.asyncio
async def test_build_agent_protocol1_work_bridge_step7a_handshake_escalation_and_handback_cap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Live build_agent_protocol1_work_bridge enforces awaiting_custody handshake, zero legacy writes,
    blocking escalation task.question/task.answer round-trip, terminal report provenance, and handback redispatch cap."""

    clock = _FakeClock()
    ids = _build_identities(tmp_path, clock)
    trust, gw_id, lead_id, lead_agent_id, w1_id, pool_type, ts_id = (
        ids["trust"],
        ids["gw"],
        ids["lead"],
        ids["lead_agent"],
        ids["worker"],
        ids["worker_agent_type"],
        ids["ts"],
    )
    w2_id = _open_worker2(trust, ids, clock, session_id="s-worker-2")
    storage = _sqlite(tmp_path, "bridge_4c.db")
    verifier = _record_alice_verifier(storage, trust, clock)
    team_custody = TeamCustodyRepository(storage)
    del_repo = DelegatedTaskRepository(storage)

    worker_tm = TaskManager(storage_settings=storage)
    worker_tm.runtime_state_store.set_authority_verifier(verifier)
    worker_tm.set_owner_identity("worker_1", "Researcher-1", TEAM, pool_type)
    worker_agent = _make_agent(tmp_path / "worker", task_manager=worker_tm)
    worker_agent._authority_verifier = verifier
    worker_agent.team_id, worker_agent.named_agent_type, worker_agent.id = TEAM, pool_type, "worker_1"
    worker_agent.is_team_lead, worker_agent.protocol1.worker_ready = False, True
    monkeypatch.setattr(type(worker_agent), "refresh_self_agent_state", AsyncMock())
    worker_js = _FakeJetStream()
    worker_admitted: list[int] = []
    worker_bridge = build_agent_protocol1_work_bridge(
        worker_agent,
        _make_host(w1_id, js=worker_js),
        inbox_ready=lambda: True,
        on_admitted=lambda: worker_admitted.append(1),
        clock=lambda: clock.now,
    )
    assert worker_bridge._pool_agent_type == pool_type and worker_bridge._emit_claim_on_admit is True

    w1_recv = _agent_receiver("worker_1", w1_id.runtime, role="worker")
    lead_recv = _agent_receiver(lead_agent_id, lead_id.runtime, role="lead")
    w1_scope = f"agent:{TEAM}:worker_1"
    lead_scope = f"lead:{TEAM}"

    # 1. Decision 43 pool task.request (NO authority token on pool primary).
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
        receiver_scope=w1_scope,
        now=clock.now,
    )
    assert await worker_bridge.handle_pool_delivery(pool_delivery) is ReplayStatus.NEW
    info = worker_tm.get_task_info("sub_4c_1")
    assert info is not None and info.protocol1_custody is True and info.awaiting_custody is True
    assert worker_admitted == [] and worker_tm.get_next_task_to_process() is None
    assert worker_tm.runtime_state_store._repository.get_task_custody(TEAM, ["sub_4c_1"]) == {}
    assert any(".work.team" in subj for subj, _, _ in worker_js.published)

    # 2. Deliver custody.confirmed with Decision 43 authority token -> unblocks execution & attaches owner!
    root_tok = root_task_token(
        gw_id, team=TEAM, person_ref=ALICE_REF, root_task_id="root_4c_1", request_id="req_4c_1", issued=clock.now
    )
    conf_signed = sign_durable_frame(
        identity=ts_id,
        kind="custody.confirmed",
        team=TEAM,
        body=_custody_confirmed_wire("sub_4c_1"),
        audience=_agent_aud("worker_1"),
        authority=root_tok,
        issued_at=clock.now,
    )
    assert await worker_bridge.handle_control_delivery(
        _make_delivery(trust, conf_signed, receiver=w1_recv, receiver_scope=w1_scope, now=clock.now)
    ) is ReplayStatus.NEW
    info_after = worker_tm.get_task_info("sub_4c_1")
    assert info_after is not None and info_after.awaiting_custody is False
    assert info_after.custody_token == 1 and info_after.owner_person_id == "usr_alice"
    assert info_after.meta.gateway_context.task_context.bound_to.id == "root_4c_1"
    assert worker_admitted == [1]

    # 3. Blocking escalation task.answer: non-lead spoof refused (edge_not_allowed), real lead accepted!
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
    spoof_ans = sign_durable_frame(
        identity=w2_id,
        kind="task.answer",
        team=TEAM,
        body={"question_id": "esc_sub_1", "task_id": "sub_4c_1", "text": "Spoofed answer"},
        audience=_agent_aud("worker_1"),
        agent="worker_2",
        issued_at=clock.now,
    )
    with pytest.raises(DeliveryRefused) as spoof_exc:
        await worker_bridge.handle_inbox_delivery(
            _make_delivery(trust, spoof_ans, receiver=w1_recv, receiver_scope=w1_scope, now=clock.now)
        )
    assert spoof_exc.value.reason == "edge_not_allowed"

    lead_ans = sign_durable_frame(
        identity=lead_id,
        kind="task.answer",
        team=TEAM,
        body={"question_id": "esc_sub_1", "task_id": "sub_4c_1", "text": "Proceed with plan B."},
        audience=_agent_aud("worker_1"),
        agent=lead_agent_id,
        issued_at=clock.now,
    )
    assert await worker_bridge.handle_inbox_delivery(
        _make_delivery(trust, lead_ans, receiver=w1_recv, receiver_scope=w1_scope, now=clock.now)
    ) is ReplayStatus.NEW
    assert len(worker_agent.deferred_inbox.messages) == 1
    synth = worker_agent.deferred_inbox.messages[0].msg_content
    assert isinstance(synth, Task) and synth.task_type == MessageMetaType.RESPONSE
    assert (synth.task_id, synth.parent_task_id, synth.answer) == ("esc_sub_1", "sub_4c_1", "Proceed with plan B.")

    # 4. Lead-side bridge: task.question -> escalation turn; non-holder task.report -> not_holder.
    lead_tm = TaskManager(storage_settings=storage)
    lead_tm.runtime_state_store.set_authority_verifier(verifier)
    lead_tm.set_owner_identity(lead_agent_id, "Lead", TEAM, "TeamArchitect")
    _seed_lead_root_and_sub(
        lead_tm,
        lead_agent_id=lead_agent_id,
        root_id="root_4c_1",
        sub_id="sub_4c_1",
        pool_type=pool_type,
        root_tok=root_tok,
        conv_id="conv_4c",
    )
    _seed_claimed_custody(
        team_custody,
        task_id="sub_4c_1",
        root_task_id="root_4c_1",
        request_id="req_4c_1",
        lead_agent_id=lead_agent_id,
        w1_id=w1_id,
        pool_type=pool_type,
        clock=clock,
        dispatch_message_id="msg_req_4c",
        authority_token=root_tok,
    )
    lead_inbox = DeferredMessageInbox(
        owner=DeferredInboxOwner(agent_id=lead_agent_id, agent_name="Lead", team_id=TEAM, named_agent_type="TeamArchitect"),
        repository=lead_tm.runtime_state_store._repository,
        is_execution_cancelled=AsyncMock(return_value=False),
        logger=logging.getLogger("test.4c.lead_inbox"),
    )
    from custom_agents.agent_runtime_state import AgentStoreRegistry

    lead_agent = SimpleNamespace(
        id=lead_agent_id,
        name="Lead",
        team_id=TEAM,
        is_team_lead=True,
        named_agent_type="TeamArchitect",
        task_manager=lead_tm,
        deferred_inbox=lead_inbox,
        stores=AgentStoreRegistry(),
        logger=logging.getLogger("test.4c.lead"),
        protocol1=AgentProtocol1Collaborators(),
        worker_pool_state=AgentWorkerPoolState(),
        runtime_housekeeping=AgentRuntimeHousekeepingState(),
    )
    lead_admitted: list[int] = []
    lead_bridge = build_agent_protocol1_work_bridge(
        lead_agent, _make_host(lead_id), inbox_ready=lambda: True, on_admitted=lambda: lead_admitted.append(1)
    )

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
        audience=_agent_aud(lead_agent_id),
        agent="worker_1",
        issued_at=clock.now,
    )
    assert await lead_bridge.handle_inbox_delivery(
        _make_delivery(trust, q_signed, receiver=lead_recv, receiver_scope=lead_scope, now=clock.now)
    ) is ReplayStatus.NEW
    q_env = lead_inbox.messages[-1]
    assert isinstance(q_env.msg_content, Task) and q_env.msg_content.task_id == "esc_from_w1"
    esc_meta = q_env.msg_meta.manager_escalation
    assert (esc_meta.reply_question_id, esc_meta.reply_worker_agent_id, esc_meta.reply_worker_task_id) == (
        "esc_from_w1",
        "worker_1",
        "sub_4c_1",
    )
    assert q_env.msg_meta.gateway_context.canonical_user_id == "usr_alice"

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
        audience=_agent_aud(lead_agent_id),
        agent="worker_2",
        issued_at=clock.now,
    )
    with pytest.raises(DeliveryRefused) as bad_rep_exc:
        await lead_bridge.handle_control_delivery(
            _make_delivery(trust, bad_rep, receiver=lead_recv, receiver_scope=lead_scope, now=clock.now)
        )
    assert bad_rep_exc.value.reason == "not_holder"

    # 5. Confirmation-timeout handback redispatches up to cap (3), then fails subtask + wakes parent.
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

    async def _capture_send(**kwargs: Any) -> None:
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
        resume_parent_task_if_ready=_resume_parent,
        pending_work=AgentPendingWorkState(owned_tasks=owned),
        should_exit=asyncio.Event(),
        logger=logging.getLogger("test.4c.hb"),
        protocol1=AgentProtocol1Collaborators(),
        worker_pool_state=AgentWorkerPoolState(),
        runtime_housekeeping=AgentRuntimeHousekeepingState(),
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

    world = build_world(tmp_path, monkeypatch)
    record_ann(world, PersonStanding.ACTIVE, ("member",))
    save_schedule(world)
    issue_permits(world)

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
    # 1. _verify_signed_reply rejects a token whose bound_to.id disagrees with expected_root_task_id.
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

    asked: list[dict[str, Any]] = []

    async def _fake_ask_scheduler(_agent: Any, kind: str, body: dict[str, Any], **_kw: Any) -> dict[str, Any]:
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

    # 2. sign_system_run_async(require_wire_token=True) skips standing permit and passes root_task_id.
    monkeypatch.setattr("custom_agents.scheduled_run_contexts.ask_scheduler", _fake_ask_scheduler)
    sys_meta = MessageMeta(conversation_id="conv_sys")
    sys_agent = SimpleNamespace(
        id="lead_1", team_id=SCHED_TEAM, _authority_verifier=world.verifier,
        stores=AgentStoreRegistry(schedule_store=world.store),
        protocol1=AgentProtocol1Collaborators(),
        worker_pool_state=AgentWorkerPoolState(),
        runtime_housekeeping=AgentRuntimeHousekeepingState(),
    )
    assert await sign_system_run_async(
        sys_agent,
        sys_meta,
        schedule_id=SCHEDULE_ID,
        claim_token=claimed["claim_token"],
        root_task_id="task_ii_wire_1",
        require_wire_token=True,
    ) is True
    assert sys_meta.gateway_context.schedule_run is None
    assert sys_meta.gateway_context.task_context.bound_to.id == "task_ii_wire_1"
    assert asked[-1]["body"]["root_task_id"] == "task_ii_wire_1"

    # 3. sign_memory_review_for_protocol1 uses claim_purpose='lead_memory_review' without claim_token.
    _add_system_schedule(
        world,
        schedule_id="sched_mem_review_ann",
        schedule_name=f"{STALE_CONVERSATION_SCHEDULE_NAME_PREFIX}{ANN}",
        system_kind=SystemScheduleKind.MEMORY_REVIEW_STALE_CONVERSATIONS,
        task_id="task_mem_tpl",
        stmt="Review",
    )
    lead_mem_agent = SimpleNamespace(
        id="lead_1",
        team_id=SCHED_TEAM,
        task_manager=world.tasks,
        _authority_verifier=world.verifier,
        stores=AgentStoreRegistry(schedule_store=world.store),
        protocol1=AgentProtocol1Collaborators(),
        worker_pool_state=AgentWorkerPoolState(),
        runtime_housekeeping=AgentRuntimeHousekeepingState(),
    )
    signed_mem = await sign_memory_review_for_protocol1(
        lead_mem_agent,
        MessageMeta(conversation_id="conv_ann"),
        person_id=ANN,
        review_job_id="job_1",
        root_task_id="task_mem_wire_1",
    )
    assert signed_mem is not None and signed_mem.gateway_context.schedule_run is None
    assert signed_mem.gateway_context.task_context.bound_to.id == "task_mem_wire_1"
    assert asked[-1]["body"]["claim_purpose"] == "lead_memory_review"
    assert "claim_token" not in asked[-1]["body"] and asked[-1]["body"]["root_task_id"] == "task_mem_wire_1"


@pytest.mark.asyncio
async def test_c30_delegated_authority_no_system_escalation_no_memory_misattribution_and_teamlead_wire_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C30: Standing system permits never escalate to owner permits; user standing permits never
    fall back to memory-review schedules; TeamLead scheduled runs obtain per-run root_task tokens
    from svc.scheduler first; and explicit schedule_owner_permit tasks still exchange cleanly."""

    world = build_world(tmp_path, monkeypatch)
    record_ann(world, PersonStanding.ACTIVE, ("admin", "member"))

    maint_sched_id = "sched_maint_c30"
    _add_system_schedule(
        world,
        schedule_id=maint_sched_id,
        schedule_name="maintenance_c30",
        system_kind=SystemScheduleKind.KNOWLEDGE_CURATION_TEAM,
        task_id="task_maint_tpl",
        stmt="Curate",
        owner_vouched=True,
    )
    user_sched_id = "sched_user_c30"
    user_sched = save_schedule(world, schedule_id=user_sched_id, vouched=True)
    _add_system_schedule(
        world,
        schedule_id="sched_mem_c30",
        schedule_name=f"{STALE_CONVERSATION_SCHEDULE_NAME_PREFIX}{ANN}",
        system_kind=SystemScheduleKind.MEMORY_REVIEW_STALE_CONVERSATIONS,
        task_id="task_mem_tpl",
        stmt="Review",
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
        tok = root_task_token(
            world.scheduler_state["identity"],
            team=SCHED_TEAM,
            root_task_id=str(body.get("root_task_id") or "root_fallback"),
            request_id="req_sched_c30",
            person_ref=None if is_sys else broker_person_ref(ANN),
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
        _authority_verifier=world.verifier,
        protocol1=AgentProtocol1Collaborators(work_bridge=object()),
        logger=logging.getLogger("test.c30"),
        refresh_self_agent_state=AsyncMock(),
        _notify_pending_work=lambda: None,
        ensure_request_timezone=lambda meta, **_kw: meta,
        stores=AgentStoreRegistry(
            schedule_store=world.store,
            conversation_store=None,
        ),
        worker_pool_state=AgentWorkerPoolState(),
        runtime_housekeeping=AgentRuntimeHousekeepingState(),
    )

    # (a) System-work regular permit must NOT escalate via lead_owner_escalation;
    # (b) User standing permit must NOT fall back to memory-review schedule signing (zero scheduler calls).
    for meta, sched_id, person_id, task_id, parent_id in (
        (
            MessageMeta(gateway_context=GatewayContext(scheduled_job_id=maint_sched_id)),
            maint_sched_id,
            None,
            "sub_sys_1",
            "root_sys_1",
        ),
        (
            MessageMeta(gateway_context=GatewayContext(canonical_user_id=ANN, scheduled_job_id=user_sched_id)),
            user_sched_id,
            ANN,
            "sub_user_permit",
            "root_user_permit",
        ),
    ):
        assert attach_run_permit(lead_agent, meta, schedule_id=sched_id, person_id=person_id) is True
        with pytest.raises(RuntimeError, match="standing schedule permit"):
            await _resolve_delegated_task_authority(
                lead_agent,
                task=Task(
                    task_id=task_id,
                    parent_task_id=parent_id,
                    task_type=MessageMetaType.REQUEST,
                    problem_statement="Sub",
                ),
                meta=meta,
            )
        assert scheduler_calls == []

    # (c) Explicit maintenance schedule_owner_permit exchanges via lead_owner_escalation.
    owner_permit_meta = MessageMeta(gateway_context=GatewayContext(canonical_user_id=ANN))
    assert attach_owner_permit(lead_agent, owner_permit_meta, schedule_id=maint_sched_id, person_id=ANN) is True
    owner_auth, owner_root, owner_origin = await _resolve_delegated_task_authority(
        lead_agent,
        task=Task(task_id="sub_owner_1", parent_task_id="root_owner_1", task_type=MessageMetaType.REQUEST, problem_statement="Escalate"),
        meta=owner_permit_meta,
    )
    assert owner_auth is not None and owner_auth["schedule_id"] == maint_sched_id
    assert owner_auth["person"] == broker_person_ref(ANN) and (owner_root, owner_origin) == (
        "root_owner_1",
        "delegation",
    )
    assert scheduler_calls[-1]["body"]["claim_purpose"] == "lead_owner_escalation"

    # (d) Normal TeamLead scheduled run via _enqueue_owner_run asks svc.scheduler first and reuses root_task token.
    scheduler_calls.clear()
    claimed = claim(world, schedule_id=user_sched_id)
    enqueued_tasks: list[tuple[Task, MessageMeta]] = []

    async def _fake_queue_fired(
        _agent: Any, _sid: Any, _smsg: Any, fired_task: Task, _hdr: Any, fired_meta: MessageMeta, **_kw: Any
    ) -> bool:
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
    assert fired_meta.gateway_context is not None and fired_meta.gateway_context.schedule_run is None
    assert fired_meta.gateway_context.task_context is not None
    assert fired_meta.gateway_context.task_context.bound_to.id == fired_task.task_id
    assert fired_meta.gateway_context.task_context.schedule_id == user_sched_id
    assert scheduler_calls[-1]["body"]["root_task_id"] == fired_task.task_id
    assert scheduler_calls[-1]["body"]["scheduled_job_id"] == user_sched_id

    del_auth, del_root, del_origin = await _resolve_delegated_task_authority(
        lead_agent,
        task=Task(task_id="sub_from_sched", parent_task_id=fired_task.task_id, task_type=MessageMetaType.REQUEST, problem_statement="Work"),
        meta=fired_meta,
    )
    assert del_auth is not None and del_auth["schedule_id"] == user_sched_id
    assert (del_root, del_origin) == (fired_task.task_id, "delegation")

    # (e) prefer_wire_token falls back to standing permit ONLY when svc.scheduler is unavailable, never on
    # schedule_stopped.
    for mode, conv_id, task_id, expected_ok, expect_permit in (
        ("unavailable", "conv_fb", "t_fb", True, True),
        ("stopped", "conv_stop", "t_stop", False, False),
    ):
        scheduler_mode["mode"] = mode
        meta = MessageMeta(conversation_id=conv_id, gateway_context=GatewayContext(canonical_user_id=ANN))
        res = await sign_scheduled_run(
            lead_agent,
            meta,
            ScheduledRun(
                user_sched,
                claimed["claim_token"],
                user_sched_id,
                world.people.person(ANN),
                root_task_id=task_id,
                prefer_wire_token=True,
            ),
        )
        assert res is expected_ok
        assert (meta.gateway_context.schedule_run is not None) is expect_permit
        assert meta.gateway_context.task_context is None


@pytest.mark.asyncio
async def test_c31_deferred_report_and_question_drain_zero_legacy_custody_and_zero_bogus_claims(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C31: Draining deferred protocol 1 task.report and blocking task.question turns through
    UniversalAgent._dispatch_message -> handle_task_request writes ZERO runtime_task_custody rows,
    emits ZERO outbound task.claimed frames, and skips report_held_delegated_tasks on restart."""

    clock = _FakeClock()
    ids = _build_identities(tmp_path, clock)
    trust, lead_id, lead_agent_id, w1_id, pool_type = (
        ids["trust"],
        ids["lead"],
        ids["lead_agent"],
        ids["worker"],
        ids["worker_agent_type"],
    )
    storage = _sqlite(tmp_path, "c31.db")
    _record_alice_verifier(storage, trust, clock)
    _seed_claimed_custody(
        TeamCustodyRepository(storage),
        task_id="sub_c31",
        root_task_id="root_c31",
        request_id="req_c31",
        lead_agent_id=lead_agent_id,
        w1_id=w1_id,
        pool_type=pool_type,
        clock=clock,
        dispatch_message_id="msg_c31",
        target_kind="agent",
        target_id="worker_1",
        task_number=2,
        copy_ttl_minutes=60,
    )

    lead_tm = TaskManager(storage_settings=storage)
    lead_tm.set_owner_identity(lead_agent_id, "TeamArchitect", TEAM, "TeamArchitect")
    lead_agent = _make_agent(tmp_path / "lead", task_manager=lead_tm)
    lead_agent.id, lead_agent.team_id, lead_agent.is_team_lead, lead_agent.named_agent_type = (
        lead_agent_id,
        TEAM,
        True,
        "TeamArchitect",
    )
    monkeypatch.setattr(type(lead_agent), "refresh_self_agent_state", AsyncMock())
    lead_inbox_msgs: list[MessageEnvelope] = []

    async def _admit_with_replay(env: MessageEnvelope, *, replay_admission: ReplayAdmission) -> ReplayStatus:
        lead_inbox_msgs.append(env)
        return ReplayStatus.NEW

    lead_agent._deferred_inbox = SimpleNamespace(admit_with_replay=_admit_with_replay)
    object.__setattr__(lead_agent, "handle_task_request", lambda **kw: handle_task_request(lead_agent, **kw))
    lead_agent._dispatch_message = lambda **kw: UniversalAgent._dispatch_message(lead_agent, **kw)

    outbound_claims: list[dict[str, Any]] = []
    lead_bridge = build_agent_protocol1_work_bridge(
        lead_agent, _make_host(lead_id), inbox_ready=lambda: True, on_admitted=lambda: None
    )
    lead_bridge._outbox._clock = lambda: clock.now
    lead_agent.protocol1.work_bridge = lead_bridge
    monkeypatch.setattr(
        lead_bridge, "send_task_claimed", AsyncMock(side_effect=lambda **kw: outbound_claims.append(kw))
    )
    monkeypatch.setattr("custom_agents.pending_work_runtime.schedule_pending_work", lambda _a: None)
    monkeypatch.setattr("custom_agents.task_queue_notifications.check_queue_pressure", AsyncMock())
    monkeypatch.setattr(
        "custom_agents.task_message_runtime.resolve_meta_identity_strict_async",
        AsyncMock(
            return_value=TaskContextV1(
                context_id="ctx_c31",
                issuer="gateway",
                issuer_roles=("gateway",),
                team_id=TEAM,
                person_id="usr_alice",
                person_roles=("member",),
                root_task_id="root_c31",
                issued_at_utc=clock.now,
                expires_at_utc=clock.now + timedelta(hours=1),
            )
        ),
    )

    lead_recv = _agent_receiver(lead_agent_id, lead_id.runtime, role="lead")
    lead_scope = f"lead:{TEAM}"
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
        audience=_agent_aud(lead_agent_id),
        agent="worker_1",
        issued_at=clock.now,
    )
    assert await lead_bridge.handle_inbox_delivery(
        _make_delivery(trust, q_signed, receiver=lead_recv, receiver_scope=lead_scope, now=clock.now)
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
        audience=_agent_aud(lead_agent_id),
        agent="worker_1",
        issued_at=clock.now,
    )
    assert await lead_bridge.handle_control_delivery(
        _make_delivery(trust, rep_signed, receiver=lead_recv, receiver_scope=lead_scope, now=clock.now)
    ) is ReplayStatus.NEW
    assert len(lead_inbox_msgs) == 2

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
        assert info is not None and info.protocol1_custody is True and info.awaiting_custody is False

    assert outbound_claims == []
    assert await report_held_delegated_tasks(lead_agent) == 0 and outbound_claims == []


@pytest.mark.asyncio
async def test_c32_default_task_query_id_routing_and_worker_setup_question_refusal_round_trip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C32: Production TaskQuery(task_query_id_*) routes as direct TaskQuery (not ManagerEscalationContext),
    and worker SecureCredentialCollectionRequest/SignupAutomationRequest round-trips cleanly through
    lead setup-question refusal -> worker SecureCredentialCollectionResult resume."""

    clock = _FakeClock()
    ids = _build_identities(tmp_path, clock)
    trust, lead_id, lead_agent_id, w1_id, pool_type = (
        ids["trust"],
        ids["lead"],
        ids["lead_agent"],
        ids["worker"],
        ids["worker_agent_type"],
    )
    w2_id = _open_worker2(trust, ids, clock, session_id="s-worker-c32")

    storage = _sqlite(tmp_path, "c32.db")
    _record_alice_verifier(storage, trust, clock)
    _seed_claimed_custody(
        TeamCustodyRepository(storage),
        task_id="sub_c32",
        root_task_id="root_c32",
        request_id="req_c32",
        lead_agent_id=lead_agent_id,
        w1_id=w1_id,
        pool_type=pool_type,
        clock=clock,
        dispatch_message_id="msg_c32",
        target_kind="agent",
        target_id="worker_1",
        task_number=2,
        copy_ttl_minutes=60,
    )

    lead_tm = TaskManager(storage_settings=storage)
    lead_tm.set_owner_identity(lead_agent_id, "TeamArchitect", TEAM, "TeamArchitect")
    _seed_lead_root_and_sub(
        lead_tm,
        lead_agent_id=lead_agent_id,
        root_id="root_c32",
        sub_id="sub_c32",
        pool_type=pool_type,
        sub_to_path="worker_1",
        protocol1_custody=True,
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
        logger=logging.getLogger("test.c32.lead"),
        stores=AgentStoreRegistry(schedule_store=None),
        protocol1=AgentProtocol1Collaborators(),
        worker_pool_state=AgentWorkerPoolState(),
        runtime_housekeeping=AgentRuntimeHousekeepingState(),
    )
    lead_bridge = build_agent_protocol1_work_bridge(
        lead_agent, _make_host(lead_id, js=lead_js), inbox_ready=lambda: True, on_admitted=lambda: None
    )
    lead_bridge._outbox._clock = lambda: clock.now

    lead_recv = _agent_receiver(lead_agent_id, lead_id.runtime, role="lead")
    w1_recv = _agent_receiver("worker_1", w1_id.runtime, role="worker")
    lead_scope = f"lead:{TEAM}"
    w1_scope = f"agent:{TEAM}:worker_1"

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

    q_signed = sign_durable_frame(
        identity=w1_id,
        kind="task.question",
        team=TEAM,
        body=build_task_question_body(
            query=prod_query, task_id="sub_c32", delivery_ref=None, can_answer="lead", require_delivery_ref=False
        ),
        audience=_agent_aud(lead_agent_id),
        agent="worker_1",
        issued_at=clock.now,
    )
    assert await lead_bridge.handle_inbox_delivery(
        _make_delivery(trust, q_signed, receiver=lead_recv, receiver_scope=lead_scope, now=clock.now)
    ) is ReplayStatus.NEW
    admitted_q = lead_inbox_msgs[-1]
    assert isinstance(admitted_q.msg_content, TaskQuery)
    assert admitted_q.msg_content.task_query_id == prod_query.task_query_id
    assert admitted_q.msg_content.choice_mode == "single" and admitted_q.msg_content.allow_free_text is False
    assert [c.option_id for c in admitted_q.msg_content.choices] == ["us"]

    # (b) Worker SecureCredentialCollectionRequest -> task.question(setup) -> lead refuses -> worker resumes.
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
    worker_agent.id, worker_agent.team_id, worker_agent.is_team_lead, worker_agent.named_agent_type = (
        "worker_1",
        TEAM,
        False,
        pool_type,
    )
    worker_agent._deferred_inbox = SimpleNamespace(admit_with_replay=_worker_admit)
    monkeypatch.setattr(type(worker_agent), "refresh_self_agent_state", AsyncMock())
    monkeypatch.setattr("custom_agents.pending_work_runtime.schedule_pending_work", lambda _a: None)

    worker_bridge = build_agent_protocol1_work_bridge(
        worker_agent, _make_host(w1_id), inbox_ready=lambda: True, on_admitted=lambda: None
    )
    worker_agent.protocol1.work_bridge = worker_bridge
    worker_agent.known_agents = SimpleNamespace(
        agent_map={lead_agent_id: SimpleNamespace(
            is_team_lead=True,
            named_agent_type="TeamArchitect",
            protocol1=AgentProtocol1Collaborators(),
            worker_pool_state=AgentWorkerPoolState(),
            runtime_housekeeping=AgentRuntimeHousekeepingState(),
        )}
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
        audience=_agent_aud(lead_agent_id),
        agent="worker_1",
        issued_at=clock.now,
    )
    inbox_before = len(lead_inbox_msgs)
    setup_delivery = _make_delivery(trust, setup_q_signed, receiver=lead_recv, receiver_scope=lead_scope, now=clock.now)
    assert await lead_bridge.handle_inbox_delivery(setup_delivery) is ReplayStatus.NEW
    assert len(lead_inbox_msgs) == inbox_before and len(lead_js.published) == 1
    refusal_subject, refusal_wire, _ = lead_js.published[0]
    refusal_frame = json.loads(refusal_wire.decode("utf-8"))
    assert refusal_frame["kind"] == "task.answer"
    assert (refusal_frame["body"]["question_id"], refusal_frame["body"]["task_id"], refusal_frame["body"]["text"]) == (
        cred_req.credential_request_id,
        "sub_c32",
        DELEGATE_CREDENTIAL_REQUEST_REFUSAL,
    )
    assert await lead_bridge.handle_inbox_delivery(setup_delivery) is ReplayStatus.DUPLICATE
    assert len(lead_js.published) == 1

    spoof_ans = sign_durable_frame(
        identity=w2_id,
        kind="task.answer",
        team=TEAM,
        body={"question_id": cred_req.credential_request_id, "task_id": "sub_c32", "text": "spoofed"},
        audience=_agent_aud("worker_1"),
        agent="worker_2",
        issued_at=clock.now,
    )
    with pytest.raises(DeliveryRefused) as spoof_exc:
        await worker_bridge.handle_inbox_delivery(
            _make_delivery(trust, spoof_ans, receiver=w1_recv, receiver_scope=w1_scope, now=clock.now)
        )
    assert spoof_exc.value.reason == "edge_not_allowed"

    assert await worker_bridge.handle_inbox_delivery(
        _make_delivery(
            trust,
            SimpleNamespace(frame_bytes=refusal_wire, subject=refusal_subject),
            receiver=w1_recv,
            receiver_scope=w1_scope,
            now=clock.now,
        )
    ) is ReplayStatus.NEW
    translated = worker_inbox_msgs[-1]
    assert isinstance(translated.msg_content, SecureCredentialCollectionResult)
    c_res = translated.msg_content
    assert (
        c_res.credential_request_id,
        c_res.status,
        c_res.error,
        c_res.continue_task,
        c_res.service_name,
        c_res.credential_key,
    ) == (
        cred_req.credential_request_id,
        "credential_unavailable",
        DELEGATE_CREDENTIAL_REQUEST_REFUSAL,
        True,
        "Example API",
        "example_api_key",
    )

    resumed_calls: list[tuple[str, str]] = []

    async def _capture_resume(_agent: Any, task_info: Any, directive: str) -> None:
        resumed_calls.append((task_info.task.task_id, directive))

    monkeypatch.setattr("custom_agents.task_resume_runtime.resume_task_with_directive", _capture_resume)
    await handle_secure_credential_collection_result(
        worker_agent, translated.msg_content, translated.msg_header, translated.msg_meta
    )
    assert len(resumed_calls) == 1 and resumed_calls[0][0] == "sub_c32"
    assert "manager_escalation" in resumed_calls[0][1] and "needs_user_input" in resumed_calls[0][1]


@pytest.mark.asyncio
async def test_c33_post_restart_decision43_pool_root_task_finalizes_via_get_turn_by_task_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C33: After a worker restart (empty deferred_pool_root_tasks), _on_custody_confirmed uses
    ConversationStore.get_turn_by_task_id and calls finalize_confirmed_pool_root_task."""

    clock = _FakeClock()
    ids = _build_identities(tmp_path, clock)
    trust, lead_id, w1_id, pool_type, services_id = (
        ids["trust"],
        ids["lead"],
        ids["worker"],
        ids["worker_agent_type"],
        ids["ts"],
    )
    scheduler_id = example_identity("scheduler-1", "test-scheduler-key-1", 1)
    storage = _sqlite(tmp_path, "c33.db")
    verifier = _record_alice_verifier(storage, trust, clock, with_clock=True)
    conv_store = ConversationStore(
        db_path=str(tmp_path / "c33.db"), artifacts_dir=str(tmp_path / "c33_artifacts"), storage_settings=storage
    )
    worker_tm = TaskManager(storage_settings=storage)
    worker_tm.runtime_state_store.set_authority_verifier(verifier)
    worker_tm.set_owner_identity("worker_1", "Researcher-1", TEAM, pool_type)

    def _make_worker_stub(tag: str) -> Any:
        stub = _make_agent(tmp_path / f"worker_{tag}", task_manager=worker_tm)
        stub.id, stub.team_id, stub.is_team_lead, stub.named_agent_type = "worker_1", TEAM, False, pool_type
        worker_tm.set_owner_identity("worker_1", "Researcher-1", TEAM, pool_type)
        stub._authority_verifier = verifier
        stub.stores.conversation_store = conv_store
        stub.should_exit = asyncio.Event()
        monkeypatch.setattr(type(stub), "refresh_self_agent_state", AsyncMock())
        object.__setattr__(stub, "handle_task_request", lambda **kw: handle_task_request(stub, **kw))
        return stub

    worker1 = _make_worker_stub("before")
    bridge1 = build_agent_protocol1_work_bridge(
        worker1, _make_host(w1_id, js=_FakeJetStream()), inbox_ready=lambda: True, on_admitted=lambda: None
    )
    monkeypatch.setattr(bridge1, "send_task_claimed", AsyncMock())
    monkeypatch.setattr("custom_agents.pending_work_runtime.schedule_pending_work", lambda _a: None)
    monkeypatch.setattr("custom_agents.task_queue_notifications.check_queue_pressure", AsyncMock())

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
    assert conv_store.get_turn_by_task_id(pool_root_id) is None
    pre_info = worker_tm.get_task_info(pool_root_id)
    assert pre_info is not None and pre_info.awaiting_custody is True and pre_info.owner_person_id is None

    # Simulate worker restart: brand-new bridge instance (empty deferred_pool_root_tasks).
    admitted_signals: list[int] = []
    bridge2 = build_agent_protocol1_work_bridge(
        _make_worker_stub("after"),
        _make_host(w1_id, js=_FakeJetStream()),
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
        scheduler_id,
        team=TEAM,
        root_task_id=pool_root_id,
        request_id="req_pool_c33",
        person_ref=ALICE_REF,
        schedule_id="sched_c33",
        issued=clock.now,
    )
    conf_signed = sign_durable_frame(
        identity=services_id,
        kind="custody.confirmed",
        team=TEAM,
        body=_custody_confirmed_wire(pool_root_id),
        audience=_agent_aud("worker_1"),
        authority=auth_tok,
        issued_at=clock.now,
    )
    with use_process_verifier(verifier):
        assert await bridge2.handle_control_delivery(
            _make_delivery(
                trust,
                conf_signed,
                receiver=_agent_receiver("worker_1", w1_id.runtime, role="worker"),
                receiver_scope=f"agent:{TEAM}:worker_1",
                now=clock.now,
            )
        ) is ReplayStatus.NEW

    turn = conv_store.get_turn_by_task_id(pool_root_id)
    assert turn is not None and turn["conversation_id"] == "conv_c33"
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
    task.result parent_task_id enrichment + TaskAnswer unwrapping, and task.report(lessons) timestamp/provenance."""

    clock = _FakeClock()
    ids = _build_identities(tmp_path, clock)
    trust, lead_id, w1_id, gw_id, lead_agent_id, pool_type = (
        ids["trust"],
        ids["lead"],
        ids["worker"],
        ids["gw"],
        ids["lead_agent"],
        ids["worker_agent_type"],
    )
    storage = _sqlite(tmp_path, "live_reg_1.db")
    verifier = _record_alice_verifier(storage, trust, clock)
    root_tok = root_task_token(
        gw_id, team=TEAM, person_ref=ALICE_REF, root_task_id="root_reg_1", request_id="req_reg_1", issued=clock.now
    )
    lead_tm = TaskManager(storage_settings=storage)
    lead_tm.runtime_state_store.set_authority_verifier(verifier)
    lead_tm.set_owner_identity(lead_agent_id, "Lead", TEAM, "TeamArchitect")
    _seed_lead_root_and_sub(
        lead_tm,
        lead_agent_id=lead_agent_id,
        root_id="root_reg_1",
        sub_id="sub_reg_1",
        pool_type=pool_type,
        root_tok=root_tok,
        conv_id="conv_reg_1",
    )
    _seed_claimed_custody(
        TeamCustodyRepository(storage),
        task_id="sub_reg_1",
        root_task_id="root_reg_1",
        request_id="req_reg_1",
        lead_agent_id=lead_agent_id,
        w1_id=w1_id,
        pool_type=pool_type,
        clock=clock,
        dispatch_message_id="msg_reg_1",
        authority_token=root_tok,
    )

    recorded_aars: list[tuple[AfterActionReport, MessageHeader, MessageMeta]] = []
    lead_agent = _make_agent(tmp_path / "lead", task_manager=lead_tm)
    lead_agent.id, lead_agent.name, lead_agent.team_id = lead_agent_id, "Lead", TEAM
    lead_agent.is_team_lead, lead_agent.named_agent_type = True, "TeamArchitect"
    lead_tm.set_owner_identity(lead_agent_id, "Lead", TEAM, "TeamArchitect")
    lead_agent._authority_verifier = verifier
    lead_agent.should_exit = asyncio.Event()
    lead_inbox = lead_agent.deferred_inbox
    monkeypatch.setattr(
        type(lead_agent),
        "handle_after_action_report",
        lambda _self, *, report, msg_header, msg_meta: recorded_aars.append((report, msg_header, msg_meta)),
    )
    lead_bridge = build_agent_protocol1_work_bridge(
        lead_agent, _make_host(lead_id), inbox_ready=lambda: True, on_admitted=lambda: None
    )
    lead_recv = _agent_receiver(lead_agent_id, lead_id.runtime, role="lead")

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
        audience=_agent_aud(lead_agent_id),
        agent="worker_1",
        issued_at=clock.now,
    )
    assert await lead_bridge.handle_inbox_delivery(
        _make_delivery(trust, res_signed, receiver=lead_recv, receiver_scope=f"lead:{TEAM}", now=clock.now)
    ) is ReplayStatus.NEW
    assert len(lead_inbox.messages) == 1
    admitted_env = lead_inbox.messages[0]
    assert isinstance(admitted_env.msg_content, Task) and admitted_env.msg_content.parent_task_id == "root_reg_1"
    assert isinstance(admitted_env.msg_content.answer, TaskAnswer)

    resumed: list[str] = []
    object.__setattr__(lead_agent, "resume_parent_task_if_ready", AsyncMock(side_effect=lambda pid: resumed.append(pid)))
    object.__setattr__(lead_agent, "refresh_self_agent_state", AsyncMock())
    await _handle_task_response(lead_agent, admitted_env.msg_content, admitted_env.msg_header, admitted_env.msg_meta)
    sub_info = lead_tm.get_task_info("sub_reg_1")
    assert sub_info is not None and sub_info.task.answer == "Structured worker answer." and resumed == ["root_reg_1"]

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
        audience=_agent_aud(lead_agent_id),
        agent="worker_1",
        issued_at=earlier,
    )
    assert await lead_bridge.handle_control_delivery(
        _make_delivery(trust, aar_signed, receiver=lead_recv, receiver_scope=f"lead:{TEAM}:control", now=verify_now)
    ) is ReplayStatus.NEW
    assert len(recorded_aars) == 1
    aar_obj, aar_header, aar_meta = recorded_aars[0]
    assert aar_obj.parent_task_id == "root_reg_1"
    assert aar_header.timestamp == json.loads(aar_signed.frame_bytes.decode("utf-8"))["issued_at"]
    assert aar_meta.gateway_context is not None and aar_meta.gateway_context.canonical_user_id == "usr_alice"


@pytest.mark.asyncio
async def test_live_bug_regressions_wind_down_protocol1_handback_and_standalone_delivery_receipt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Regression coverage for wind-down protocol 1 handback retry/guards and TeamWorkInbox delivery receipt."""

    monkeypatch.setattr(wind_down, "HANDBACK_PUBLISH_RETRY_SECONDS", 0.01)

    clock = _FakeClock()
    ids = _build_identities(tmp_path, clock)
    trust, gw_id, ts_id, w1_id = ids["trust"], ids["gw"], ids["ts"], ids["worker"]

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
            _ = (headers, timeout)
            if fail_next_publish[0]:
                fail_next_publish[0] = False
                events_order.append(f"p1_fail:{subject}")
                raise RuntimeError("transient NATS outage")
            frame = json.loads(payload.decode("utf-8"))
            published_frames.append((subject, frame))
            events_order.append(f"p1_ok:{frame['kind']}:{frame['body']['task_id']}:{frame['body']['disposition']}")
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
        agent_role="worker",
        outbox=worker_outbox,
        replay_ledger=Protocol1ReplayLedger(storage, receiver_scope="agent~worker_1"),
        identity_provider=lambda: w1_id,
        on_task_request=AsyncMock(return_value=ReplayStatus.NEW),
        custody_coordinator=SimpleNamespace(record_task_closed=lambda tid: closed_tasks.append(tid)),
        team_lead_id_provider=lambda: "lead_1",
        owns_outbox_drainer=False,
        clock=clock,
    )

    tm = TaskManager(storage_settings=storage)
    tm.set_owner_identity("worker_1", "Worker-1", TEAM, "WebResearchAgent")
    header = MessageHeader(
        from_agent_id="lead_1", to_routing_path=f"{TEAM}_WebResearchAgent", response_routing_key="lead_1"
    )
    meta = MessageMeta(requester_type=RequesterType.AGENT_REQUESTER, to_named_agent_type="WebResearchAgent")

    p1_task = Task(task_id="hb_task_1", task_type=MessageMetaType.REQUEST, problem_statement="Run report")
    tm.add_task(p1_task, header, meta, owner_person_id="usr_alice", protocol1_custody=True)
    p1_info = tm.get_task_info("hb_task_1")
    assert p1_info is not None
    p1_info.custody_token = 3

    state = LeaseLossWindDown(
        evidence=WorkerLeaseLossEvidenceV1(
            launch_id="launch_reg_1",
            cause=WIND_DOWN_LEASE_LOST,
            reason="stale_launch_lease",
            lease_lost_at_utc=clock.now,
        ),
        deadline=datetime.now(timezone.utc) + timedelta(minutes=5),
    )
    worker_stub = SimpleNamespace(
        id="worker_1",
        name="Worker-1",
        team_id=TEAM,
        named_agent_type="WebResearchAgent",
        task_manager=tm,
        team_comms=SimpleNamespace(send_message=AsyncMock(side_effect=_fake_send_message)),
        protocol1=AgentProtocol1Collaborators(
            work_bridge=real_bridge,
            lease_loss_wind_down=state,
        ),
        logger=logging.getLogger("test.reg.wind_down"),
        worker_pool_state=AgentWorkerPoolState(),
        runtime_housekeeping=AgentRuntimeHousekeepingState(),
    )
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
    assert len(published_frames) == 2 and published_frames[0][0].endswith(".work.team")
    assert (published_frames[0][1]["body"]["custody_token"], published_frames[0][1]["body"]["disposition"]) == (
        3,
        "interrupted",
    )

    await _release_task(worker_stub, "hb_task_1")
    assert tm.get_task_info("hb_task_1") is None and closed_tasks == ["hb_task_1"]

    # Interrupted task with missing custody_token logs error and returns False.
    events_order.clear()
    caplog.clear()
    missing_tok_task = Task(
        task_id="hb_p1_missing_tok", task_type=MessageMetaType.REQUEST, problem_statement="Missing token"
    )
    tm.add_task(missing_tok_task, header, meta, owner_person_id="usr_alice", protocol1_custody=True)
    handed_missing_tok = _handed_back(
        missing_tok_task, header, meta, disposition=HANDBACK_INTERRUPTED, prior_state=ProgressState.IN_PROGRESS.value
    )
    with caplog.at_level(logging.ERROR, logger="test.reg.wind_down"):
        assert await _publish_handback(worker_stub, state, handed_missing_tok) is False
    assert events_order == [] and "worker_p1_handback_missing_custody_token" in caplog.text

    # not_started task without custody_token still sends signed task.handback.
    events_order.clear()
    p1_unstarted = Task(task_id="hb_p1_unstarted", task_type=MessageMetaType.REQUEST, problem_statement="Unstarted p1")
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

    # TeamWorkInbox._handle_delivery_receipt works cleanly when conversations=None.
    cleaned_tasks: list[str] = []
    inbox = TeamWorkInbox(
        team_id=TEAM,
        live_fn=lambda: None,
        conversations=None,
        outbox_repository=outbox_repo,
        replay_ledger=replay_ledger,
        custody=SimpleNamespace(
            handle_delivery_receipt_cleanup=AsyncMock(side_effect=lambda tid: cleaned_tasks.append(tid))
        ),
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

    clock = _FakeClock(FIXTURE_NOW)
    env = _build_identities(tmp_path / "trust", clock)
    trust, gw_id, lead_id, lead_agent, w1_id = env["trust"], env["gw"], env["lead"], env["lead_agent"], env["worker"]
    storage = _sqlite(tmp_path, "f20_di8.db")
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
        repository=Protocol1DurableOutboxRepository(storage),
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

    with pytest.raises(ValueError, match="at least one of"):
        build_task_answer_body(question_id="q_empty", task_id="t_empty", text="")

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
        protocol1=AgentProtocol1Collaborators(
            work_bridge=bridge,
            custody_coordinator=None,
        ),
        logger=logging.getLogger("test.f20"),
        worker_pool_state=AgentWorkerPoolState(),
        runtime_housekeeping=AgentRuntimeHousekeepingState(),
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
    assert await dispatch_agent_protocol1_outbound(
        lead_stub,
        envelope=MessageEnvelope(
            msg_content=empty_resp,
            msg_header=MessageHeader(from_agent_id=lead_agent, to_routing_path="worker_1", response_routing_key=lead_agent),
            msg_meta=MessageMeta(from_agent_name=lead_agent, manager_escalation=esc_ctx),
        ),
        routing_key="worker_1",
    ) is True
    assert len(published) == 1
    w1_recv = _agent_receiver("worker_1", w1_id.runtime, role="worker")
    subj, raw_bytes, hdrs = published[0]
    verified_ans = verify_frame(
        raw_bytes,
        arrived_on=subj,
        receiver=w1_recv,
        trust=trust,
        now=clock.now,
        replay=lambda _k: None,
        headers=hdrs,
        stored_at=clock.now,
    )
    assert (
        verified_ans.frame.kind == "task.answer" and verified_ans.raw["body"]["text"] == "Escalation ended (cancelled)."
    )

    # F28 (DI-8): replied_message and scheduled_job_id preserved across decode, confirm_protocol1_custody, and
    # _handed_back.
    published.clear()
    sched_auth = root_task_token(
        gw_id, team=TEAM, person_ref=ALICE_REF, root_task_id="task_di8_1", request_id="req_di8_1", issued=clock.now
    )
    sched_auth_record = AuthorityTokenRecord.model_validate({**sched_auth, "schedule_id": "sched_di8_42"})
    req_task = Task(
        task_id="task_di8_1",
        parent_task_id="root_di8",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Summarize prior context",
        replied_message=RepliedMessage(
            author="requester",
            author_name="Alice",
            text="Prior context message",
            quoted_text="Prior context",
            sent_at=format_timestamp(clock.now),
            shortened=False,
        ),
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
        receiver=w1_recv,
        trust=trust,
        now=clock.now,
        replay=lambda _k: None,
        headers=primary_pub[2],
        stored_at=clock.now,
    )
    decoded_task = decode_task_request_envelope(verified_req, receiver_agent_id="worker_1").envelope.msg_content
    assert isinstance(decoded_task, Task) and decoded_task.replied_message is not None
    assert (decoded_task.replied_message.text, decoded_task.replied_message.author_name) == (
        "Prior context message",
        "Alice",
    )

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
    assert confirmed_info is not None and confirmed_info.meta.gateway_context is not None
    assert confirmed_info.meta.gateway_context.scheduled_job_id == "sched_di8_42"
    hb_record = _handed_back(
        confirmed_info.task,
        confirmed_info.header,
        confirmed_info.meta,
        disposition=HANDBACK_NOT_STARTED,
        prior_state=ProgressState.ACCEPTED.value,
    )
    assert hb_record.schedule_id == "sched_di8_42"

    unscheduled_meta = MessageMeta(
        from_agent_name=lead_agent,
        gateway_context=GatewayContext(
            task_context=AuthorityTokenRecord.model_validate(sched_auth), canonical_user_id="usr_alice"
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
