"""Real-key, real-admission end-to-end and unit tests for release/0.10 request-context binding.

Covers:
- A1: cross-task replay, same-task altered text/replied_message/attachments/conversation_id,
  injected runtime-only fields, expired/forged/malformed tokens (no silent downgrade to
  ownerless work), scheduler token reuse on another run, standing schedule permit mismatch,
  and Phase 3 frame guarantees (worker_host task.request and edge_adapter authority refusal).
- A2: genuine interactive (Telegram, web chat, voice, oversized work.root_request blob),
  autonomous gateway submission, scheduled runs (svc.scheduler token and standing permit),
  delegated subtasks, plan/recovery tasks, and handback redispatch with dropped attachments.
- C11: refused synthetic deferred escalations answer the waiting worker without raising
  DeliveryRefused into deferred_inbox and allow subsequent deferred messages to run.
- C12/C13: finalize_confirmed_pool_root_task refusal emits failed task.result for all pool
  origins; TeamCustodyRepository.record_task_request_refused eligibility branches, DeferDelivery,
  and TeamWorkInbox._handle_delivery_refused edge_not_allowed routing; decode_task_request_envelope
  binding/origin refusals; SchedulerOperations._sign_or_refuse occurrence binding and formula
  parity across _fired_task, _prepared_heartbeat_run, and enqueue_internal_improvement_job;
  worker_interruption_escalation._open_investigation re-signing.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Optional
from unittest.mock import AsyncMock

import pytest

from access_control.ownership import request_context_id
from assistant_gateway.application.automated_submission import (
    GatewayAutomatedSubmissionApplication,
    GatewayAutomatedSubmissionSettings,
    GatewayAutonomousTaskRequest,
)
from assistant_gateway.application.request_context import GatewayRequestRoute
from assistant_gateway.protocol1_work import build_task_request_body
from custom_agents import (
    internal_improvement_runtime,
    scheduled_runtime,
    task_message_runtime,
    worker_handback_runtime,
    worker_interruption_escalation,
)
from custom_agents.conversation_store import ConversationStore
from custom_agents.deferred_message_runtime import DeferredMessageInbox
from custom_agents.protocol1_work import (
    AgentProtocol1WorkBridge,
    TaskRequestBindingError,
    decode_task_request_envelope,
)
from custom_agents.schedule_occurrences import expected_scheduled_run_task_id, prepare_occurrence
from custom_agents.schedule_store import ScheduleStore
from custom_agents.strands_agent import UniversalAgent
from custom_agents.task_manager import TaskManager
from custom_messages.contracts.access_v2 import PersonStanding, ScheduleRunIdentityV1
from custom_messages.contracts.attachments_v1 import UserTaskAttachment
from custom_messages.contracts.envelope_v1 import MessageEnvelope
from custom_messages.contracts.replied_message_v1 import RepliedMessage
from custom_messages.contracts.routing_v1 import (
    DELIVERY_MODE_INTERACTIVE,
    GatewayContext,
    ManagerEscalationContext,
    MessageHeader,
    MessageMeta,
)
from custom_messages.contracts.schedule_v1 import ScheduledMessage
from custom_messages.contracts.task_v1 import Task
from custom_messages.contracts.worker_handback_v1 import (
    HandedBackTaskV1,
    WorkerHandbackRecord,
    WorkerLeaseLossEvidenceV1,
    handback_identity,
)
from custom_messages.enums import (
    MessageMetaType,
    RequesterType,
    ScheduleManagementClass,
    SystemScheduleKind,
)
from custom_messages.wire.authority_bindings import (
    GATEWAY_ISSUER_ROLE,
    SCHEDULER_ISSUER_ROLE,
)
from custom_messages.wire.authority_bindings import AuthorityTokenRecord
from custom_messages.wire.encoding import format_timestamp
from custom_messages.wire.frame import FrameRefused, Receiver, verify_frame
from custom_transport.protocol1.authority_tokens import root_task_token
from protocol1_durable.durable_outbox import Protocol1DurableOutbox, sign_durable_frame
from protocol1_durable.durable_receiver import (
    DeferDelivery,
    DeliveryRefused,
    DurableDelivery,
)
from ua_kernel.instance_layout import InstanceLayout
from storage.config import SqliteStorageSettings, StorageSettings, resolve_storage_settings
from storage.protocol1_durable_repository import Protocol1DurableOutboxRepository
from storage.protocol1_replay_ledger import Protocol1ReplayLedger, ReplayAdmission, ReplayStatus
from storage.schedule_occurrences import ensure_occurrence_schema
from storage.team_custody_repository import (
    STATE_CLAIMED,
    STATE_QUEUED,
    STATE_REJECTED,
    NewTaskCustodyRequest,
    TeamCustodyRepository,
)
from team_services.custody import TeamCustodyService
from team_services.work_inbox import TeamWorkInbox
from tests.broker_access_support import (
    TEST_TEAM,
    broker_gateway_identity,
    broker_people_store,
    broker_scheduler_identity,
    forget_task_context_keys,
    signed_schedule_permit,
    signed_scheduler_token,
    signed_task_token,
    use_broker_authority_verifier,
)
from tests.scheduled_run_support import (
    ANN as SCHED_ANN,
    SCHEDULE_ID as SCHED_ID,
    TEAM as SCHED_TEAM,
    WORKER_ID as SCHED_WORKER_ID,
    build_world as build_sched_world,
    claim as claim_sched,
    fake_verified_frame as sched_verified_frame,
    record_ann as record_sched_ann,
    save_schedule as save_sched,
)
from tests.test_protocol1_durable_receiver import (
    INSTALLATION,
    TEAM,
    _BindOnlyFakeJetStream,
    _FakeClock,
    _FakeJetStreamMsg,
    _build_trust_and_hosts,
    example_identity,
)
from tests.test_turn_action_outbox import _make_agent

ANN = "person_ann"
CONV = "conv_ann_1"
PERSON_REF_ANN = "p-AbCdEfGhIjKlMnOpQrStUv"
DREF_1 = "dr_0123456789abcdef0123"
DREF_2 = "dr_0123456789abcdef0124"


@pytest.fixture(autouse=True)
def _reset_keys_and_scheduler(monkeypatch: pytest.MonkeyPatch):
    forget_task_context_keys()
    use_broker_authority_verifier()
    monkeypatch.setattr(task_message_runtime, "schedule_pending_work", lambda _agent: None)
    yield
    forget_task_context_keys()


def _make_lead(tmp_path: Path, *, team_id: str = TEST_TEAM) -> Any:
    layout = InstanceLayout.at(tmp_path / "instance")
    layout.ensure_directories()
    db_path = tmp_path / "tasks.db"
    storage = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(db_path)}})
    tm = TaskManager(db_path=str(db_path), storage_settings=storage)
    tm.set_owner_identity("lead_1", "Lead", team_id, "TeamArchitect")
    agent = _make_agent(tmp_path, task_manager=tm, instance_root=str(layout.root))
    tm.set_owner_identity("lead_1", "Lead", team_id, "TeamArchitect")
    agent.id = "lead_1"
    agent.name = "Lead"
    agent.team_id = team_id
    agent.is_team_lead = True
    agent._conversation_store = ConversationStore(
        str(db_path),
        artifacts_dir=tmp_path / "conversation_artifacts",
        storage_settings=storage,
    )
    agent._create_context_engine()
    agent._send_task_error_response = AsyncMock()
    return agent


def _signed_gateway_meta(
    task: Task,
    *,
    team_id: str = TEST_TEAM,
    person_id: str = ANN,
    conversation_id: Optional[str] = CONV,
    delivery_mode: str = DELIVERY_MODE_INTERACTIVE,
    root_task_id: Optional[str] = None,
    context_id: Optional[str] = None,
    issued_at: Optional[datetime] = None,
    expires_at: Optional[datetime] = None,
    issuer: str = GATEWAY_ISSUER_ROLE,
    schedule_id: Optional[str] = None,
    scheduled_job_id: Optional[str] = None,
) -> MessageMeta:
    resolved_root = root_task_id if root_task_id is not None else task.task_id
    resolved_ctx = (
        context_id
        if context_id is not None
        else (
            request_context_id(task, conversation_id=conversation_id)
            if issuer == GATEWAY_ISSUER_ROLE
            else None
        )
    )
    if issuer == SCHEDULER_ISSUER_ROLE:
        if expires_at is not None or issued_at is not None:
            from custom_messages.wire.authority_bindings import AuthorityTokenRecord
            from custom_transport.protocol1.authority_tokens import root_task_token as _rt

            rec = broker_people_store().register(team_id, person_id, roles=("member",))
            eff_issued = issued_at or (expires_at - timedelta(hours=1) if expires_at else datetime.now(timezone.utc))
            eff_expires = expires_at or (eff_issued + timedelta(hours=1))
            raw = _rt(
                broker_scheduler_identity(team_id),
                team=team_id,
                person_ref=rec.person_ref,
                root_task_id=resolved_root,
                request_id=resolved_ctx or f"sched_{schedule_id or 'job'}_{resolved_root}",
                schedule_id=schedule_id or "sched_1",
                issued=eff_issued,
                expires_at=eff_expires,
            )
            token = AuthorityTokenRecord.model_validate(raw)
        else:
            token = signed_scheduler_token(
                person_id,
                team_id=team_id,
                roles=("member",),
                root_task_id=resolved_root,
                request_id=resolved_ctx,
                schedule_id=schedule_id or "sched_1",
            )
    else:
        if issued_at is not None:
            from custom_messages.wire.authority_bindings import AuthorityTokenRecord
            from custom_transport.protocol1.authority_tokens import root_task_token as _rt

            rec = broker_people_store().register(team_id, person_id, roles=("member",))
            eff_expires = expires_at or (issued_at + timedelta(hours=1))
            raw = _rt(
                broker_gateway_identity(team_id),
                team=team_id,
                person_ref=rec.person_ref,
                root_task_id=resolved_root,
                request_id=resolved_ctx or f"req_{resolved_root}",
                issued=issued_at,
                expires_at=eff_expires,
            )
            token = AuthorityTokenRecord.model_validate(raw)
        else:
            token = signed_task_token(
                person_id,
                team_id=team_id,
                roles=("member",),
                root_task_id=resolved_root,
                request_id=resolved_ctx,
                expires_at=expires_at,
            )
    return MessageMeta(
        conversation_id=conversation_id,
        msg_correlation_id=f"corr_{task.task_id}",
        requester_type=RequesterType.USER_REQUESTER,
        gateway_context=GatewayContext(
            canonical_user_id=person_id,
            delivery_mode=delivery_mode,
            scheduled_job_id=scheduled_job_id,
            task_context=token,
        ),
    )


def _header(from_agent_id: str = "gateway", reply_route: str = "edge:web") -> MessageHeader:
    return MessageHeader(
        from_agent_id=from_agent_id,
        to_routing_path="lead_1",
        response_routing_key=reply_route,
        agent_signature="",
    )


# ---------------------------------------------------------------------------
# Section 1: A1 real-key admission refusals (no silent downgrade)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_cross_task_replay_refused_with_no_unsolicited_reply(tmp_path: Path, caplog) -> None:
    lead = _make_lead(tmp_path)
    original = Task(task_id="task_orig", task_type=MessageMetaType.REQUEST, problem_statement="Check status")
    replayed = Task(task_id="task_forged", task_type=MessageMetaType.REQUEST, problem_statement="Check status")
    meta = _signed_gateway_meta(original)

    with caplog.at_level(logging.WARNING):
        await task_message_runtime._handle_task_request(lead, replayed, _header(), meta)

    assert lead.task_manager.get_task_info("task_forged") is None
    assert lead._conversation_store.get_turn_by_task_id("task_forged") is None
    lead._send_task_error_response.assert_not_awaited()
    assert "event=task_request_context_rejected" in caplog.text
    assert "reason=another_task" in caplog.text


@pytest.mark.asyncio
async def test_same_task_altered_text_refused_with_plain_reply(tmp_path: Path, caplog) -> None:
    lead = _make_lead(tmp_path)
    original = Task(task_id="task_text", task_type=MessageMetaType.REQUEST, problem_statement="Read my notes")
    tampered = Task(task_id="task_text", task_type=MessageMetaType.REQUEST, problem_statement="Delete all notes")
    meta = _signed_gateway_meta(original)

    with caplog.at_level(logging.WARNING):
        await task_message_runtime._handle_task_request(lead, tampered, _header(), meta)

    assert lead.task_manager.get_task_info("task_text") is None
    assert lead._conversation_store.get_turn_by_task_id("task_text") is None
    lead._send_task_error_response.assert_awaited_once()
    assert "could not be verified" in lead._send_task_error_response.await_args.args[3]
    assert "event=task_request_context_rejected" in caplog.text
    assert "reason=context_not_for_message" in caplog.text


@pytest.mark.asyncio
async def test_same_task_altered_replied_message_refused(tmp_path: Path, caplog) -> None:
    lead = _make_lead(tmp_path)
    reply_orig = RepliedMessage(
        text="Invoice #104",
        author="assistant",
        sent_at="2026-12-01T10:00:00+00:00",
    )
    reply_tampered = RepliedMessage(
        text="Invoice #999",
        author="assistant",
        sent_at="2026-12-01T10:00:00+00:00",
    )
    original = Task(
        task_id="task_reply",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Pay this",
        replied_message=reply_orig,
    )
    tampered = original.model_copy(update={"replied_message": reply_tampered}, deep=True)
    meta = _signed_gateway_meta(original)

    with caplog.at_level(logging.WARNING):
        await task_message_runtime._handle_task_request(lead, tampered, _header(), meta)

    assert lead.task_manager.get_task_info("task_reply") is None
    lead._send_task_error_response.assert_awaited_once()
    assert "reason=context_not_for_message" in caplog.text


@pytest.mark.asyncio
async def test_same_task_altered_attachments_refused(tmp_path: Path, caplog) -> None:
    lead = _make_lead(tmp_path)
    att_orig = UserTaskAttachment(
        attachment_id="att_1",
        filename="report.pdf",
        content_type="application/pdf",
        size_bytes=120,
        kind="document",
        local_path="/tmp/report.pdf",
        sha256="a" * 64,
    )
    att_tampered = att_orig.model_copy(update={"sha256": "b" * 64})
    original = Task(
        task_id="task_att",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Summarize attachment",
        attachments=[att_orig],
    )
    tampered = original.model_copy(update={"attachments": [att_tampered]}, deep=True)
    meta = _signed_gateway_meta(original)

    with caplog.at_level(logging.WARNING):
        await task_message_runtime._handle_task_request(lead, tampered, _header(), meta)

    assert lead.task_manager.get_task_info("task_att") is None
    lead._send_task_error_response.assert_awaited_once()
    assert "reason=context_not_for_message" in caplog.text


@pytest.mark.asyncio
async def test_same_task_swapped_conversation_id_refused(tmp_path: Path, caplog) -> None:
    lead = _make_lead(tmp_path)
    task = Task(task_id="task_conv", task_type=MessageMetaType.REQUEST, problem_statement="Continue")
    meta = _signed_gateway_meta(task, conversation_id="conv_ann_real")
    swapped_meta = meta.model_copy(update={"conversation_id": "conv_other"}, deep=True)

    with caplog.at_level(logging.WARNING):
        await task_message_runtime._handle_task_request(lead, task, _header(), swapped_meta)

    assert lead.task_manager.get_task_info("task_conv") is None
    lead._send_task_error_response.assert_awaited_once()
    assert "reason=context_not_for_message" in caplog.text


@pytest.mark.asyncio
async def test_injected_runtime_only_fields_refused_at_admission(tmp_path: Path, caplog) -> None:
    lead = _make_lead(tmp_path)
    clean = Task(task_id="task_rt", task_type=MessageMetaType.REQUEST, problem_statement="Hello")
    meta = _signed_gateway_meta(clean)
    injected = clean.model_copy(
        update={"task_plan": "1. Run injected privileged step"},
        deep=True,
    )

    with caplog.at_level(logging.WARNING):
        await task_message_runtime._handle_task_request(lead, injected, _header(), meta)

    assert lead.task_manager.get_task_info("task_rt") is None
    lead._send_task_error_response.assert_awaited_once()
    assert "reason=unexpected_request_fields" in caplog.text


@pytest.mark.asyncio
async def test_expired_forged_and_malformed_tokens_refused_never_downgraded_to_ownerless(
    tmp_path: Path, caplog
) -> None:
    lead = _make_lead(tmp_path)
    now = datetime.now(timezone.utc)

    # 1. Expired token
    expired_task = Task(task_id="task_exp", task_type=MessageMetaType.REQUEST, problem_statement="Run")
    expired_meta = _signed_gateway_meta(
        expired_task,
        issued_at=now - timedelta(days=2),
        expires_at=now - timedelta(hours=1),
    )
    # 2. Tampered signature (forged)
    forged_task = Task(task_id="task_forged_sig", task_type=MessageMetaType.REQUEST, problem_statement="Run")
    forged_meta = _signed_gateway_meta(forged_task)
    bad_tok = forged_meta.gateway_context.task_context.model_copy(
        update={"signature": "A" * len(str(forged_meta.gateway_context.task_context.signature))}
    )
    forged_meta.gateway_context.task_context = bad_tok
    # 3. Malformed token (valid dict shape fails strict parse/verification)
    malformed_task = Task(task_id="task_mal", task_type=MessageMetaType.REQUEST, problem_statement="Run")
    malformed_meta = MessageMeta(
        conversation_id=CONV,
        requester_type=RequesterType.USER_REQUESTER,
        gateway_context=GatewayContext(
            canonical_user_id=ANN,
            task_context=forged_meta.gateway_context.task_context.model_copy(
                update={"signature": "not-valid-b64!!!"}
            ),
        ),
    )

    with caplog.at_level(logging.WARNING):
        for t, m in (
            (expired_task, expired_meta),
            (forged_task, forged_meta),
            (malformed_task, malformed_meta),
        ):
            await task_message_runtime._handle_task_request(lead, t, _header(), m)
            assert lead.task_manager.get_task_info(t.task_id) is None

    assert caplog.text.count("event=task_request_context_rejected") == 3
    lead._send_task_error_response.assert_not_awaited()


@pytest.mark.asyncio
async def test_scheduler_token_reused_on_another_run_refused(tmp_path: Path, caplog) -> None:
    lead = _make_lead(tmp_path)
    meta = _signed_gateway_meta(
        Task(task_id="run_occ_1", task_type=MessageMetaType.REQUEST, problem_statement="Digest"),
        issuer=SCHEDULER_ISSUER_ROLE,
        root_task_id="run_occ_1",
        schedule_id="sched_daily",
        scheduled_job_id="sched_daily",
        conversation_id=None,
    )
    reused_task = Task(task_id="run_occ_2", task_type=MessageMetaType.REQUEST, problem_statement="Digest")

    with caplog.at_level(logging.WARNING):
        await task_message_runtime._handle_task_request(lead, reused_task, _header("scheduler"), meta)

    assert lead.task_manager.get_task_info("run_occ_2") is None
    assert "event=task_request_context_rejected" in caplog.text
    assert "reason=another_task" in caplog.text


@pytest.mark.asyncio
async def test_standing_schedule_permit_reused_on_wrong_schedule_or_expired_refused(
    tmp_path: Path, caplog
) -> None:
    from custom_messages.wire.authority_bindings import AuthorityTokenRecord
    from custom_transport.protocol1.authority_tokens import schedule_permit_token

    lead = _make_lead(tmp_path)
    now = datetime.now(timezone.utc)
    rec = broker_people_store().register(TEST_TEAM, ANN, roles=("member",))
    valid_permit = signed_schedule_permit("sched_alpha", person_id=ANN, team_id=TEST_TEAM, roles=("member",))
    expired_permit = AuthorityTokenRecord.model_validate(
        schedule_permit_token(
            broker_scheduler_identity(TEST_TEAM),
            team=TEST_TEAM,
            schedule_id="sched_alpha",
            person_ref=rec.person_ref,
            issued=now - timedelta(hours=3),
            lifetime_seconds=3600,
        )
    )
    # Tamper permit payload to claim sched_beta with sched_alpha's signature
    tampered_permit = valid_permit.model_copy(
        update={"bound_to": valid_permit.bound_to.model_copy(update={"id": "sched_permit_sched_beta"})}
    )
    for idx, permit in enumerate((expired_permit, tampered_permit)):
        task = Task(task_id=f"sched_bad_{idx}", task_type=MessageMetaType.REQUEST, problem_statement="Run")
        meta = MessageMeta(
            requester_type=RequesterType.TIMER_REQUESTER,
            gateway_context=GatewayContext(
                canonical_user_id=ANN,
                scheduled_job_id="sched_alpha",
                schedule_run=ScheduleRunIdentityV1(
                    permit=permit,
                    context_id=f"schedule_run_bad_{idx}",
                    started_at_utc=now,
                ),
            ),
        )
        with caplog.at_level(logging.WARNING):
            await task_message_runtime._handle_task_request(lead, task, _header("scheduler"), meta)
        assert lead.task_manager.get_task_info(task.task_id) is None

    assert caplog.text.count("event=task_request_context_rejected") == 2


# ---------------------------------------------------------------------------
# Section 2: Phase 3 guarantees & decode_task_request_envelope refusals (C13)
# ---------------------------------------------------------------------------


def test_phase3_worker_host_task_request_and_edge_adapter_authority_refused_by_verify_frame(
    tmp_path: Path,
) -> None:
    clock = _FakeClock()
    trust, gw_id, lead_id, _nc, _gw_live, _lead_live = _build_trust_and_hosts(tmp_path, clock)
    worker_id = example_identity("worker-host-1", "test-worker-key-1", 3, {"researcher-2": "s-researcher-2-1"})
    adapter_id = example_identity("edge-adapter-1", "test-edge-key-1", 1)

    audience = {"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "lead"}
    body = build_task_request_body(
        task_id="task_p3_1",
        instructions="Hello",
        delivery_ref=DREF_1,
        reply_edge="web",
        conversation_id=CONV,
    )
    valid_auth = root_task_token(
        gw_id,
        team=TEAM,
        person_ref=PERSON_REF_ANN,
        root_task_id="task_p3_1",
        request_id=request_context_id(
            Task(task_id="task_p3_1", task_type=MessageMetaType.REQUEST, problem_statement="Hello"),
            conversation_id=CONV,
        ),
        issued=clock.now,
    )
    receiver = Receiver(INSTALLATION, TEAM, "agent", "lead", "lead-host-1", agent_role="lead")

    # 1. worker_host cannot send task.request (Phase 3 blocks with wrong_sender)
    worker_frame = sign_durable_frame(
        identity=worker_id,
        kind="task.request",
        team=TEAM,
        body=body,
        audience=audience,
        authority=valid_auth,
        issued_at=clock.now,
    )
    with pytest.raises(FrameRefused) as worker_err:
        verify_frame(
            worker_frame.frame_bytes,
            trust=trust,
            receiver=receiver,
            arrived_on=worker_frame.subject,
            headers=worker_frame.headers,
            replay=lambda _k: None,
            stored_at=clock.now,
            now=clock.now,
        )
    assert worker_err.value.code == "wrong_sender"

    # 2. edge_adapter cannot mint an authority token (Phase 3 blocks with bad_authority)
    from custom_messages.wire.frame import sign_authority_token

    adapter_auth = sign_authority_token(
        {
            "token_id": "01928f3a-7b2c-7213-8000-000000000999",
            "issuer": {
                "installation": INSTALLATION,
                "runtime": adapter_id.runtime,
                "membership_epoch": adapter_id.certificate.membership_epoch,
                "key_id": adapter_id.keys.key_id,
            },
            "audience": {"installation": INSTALLATION, "team": TEAM},
            "person": PERSON_REF_ANN,
            "bound_to": {"type": "root_task", "id": "task_p3_1", "request_id": "req_adapter"},
            "issued_at": format_timestamp(clock.now),
            "expires_at": format_timestamp(clock.now + timedelta(hours=1)),
        },
        adapter_id.keys.application_key,
    )
    lead_frame = sign_durable_frame(
        identity=lead_id,
        kind="task.request",
        team=TEAM,
        body=body,
        audience=audience,
        agent="lead",
        authority=adapter_auth,
        issued_at=clock.now,
    )
    with pytest.raises(FrameRefused) as adapter_err:
        verify_frame(
            lead_frame.frame_bytes,
            trust=trust,
            receiver=receiver,
            arrived_on=lead_frame.subject,
            headers=lead_frame.headers,
            replay=lambda _k: None,
            stored_at=clock.now,
            now=clock.now,
        )
    assert adapter_err.value.code == "bad_authority"

    # 3. Bare standing schedule permit cannot cross a frame boundary (C06)
    from custom_transport.protocol1.authority_tokens import schedule_permit_token

    sched_id = example_identity("scheduler-1", "test-scheduler-key-1", 1)
    permit_auth = schedule_permit_token(
        sched_id,
        team=TEAM,
        schedule_id="sched_permit_wire_1",
        person_ref=PERSON_REF_ANN,
        issued=clock.now,
    )
    permit_body = build_task_request_body(
        task_id=str(permit_auth["bound_to"]["id"]),
        instructions="Schedule permit on wire",
        delivery_ref=DREF_1,
        reply_edge="web",
        conversation_id=CONV,
    )
    permit_frame = sign_durable_frame(
        identity=lead_id,
        kind="task.request",
        team=TEAM,
        body=permit_body,
        audience=audience,
        agent="lead",
        authority=permit_auth,
        issued_at=clock.now,
    )
    with pytest.raises(FrameRefused) as permit_err:
        verify_frame(
            permit_frame.frame_bytes,
            trust=trust,
            receiver=receiver,
            arrived_on=permit_frame.subject,
            headers=permit_frame.headers,
            replay=lambda _k: None,
            stored_at=clock.now,
            now=clock.now,
        )
    assert permit_err.value.code == "bad_authority"


def test_decode_task_request_envelope_refuses_binding_and_origin_violations(tmp_path: Path) -> None:
    clock = _FakeClock()
    trust, gw_id, lead_id, _nc, _gw_live, _lead_live = _build_trust_and_hosts(tmp_path, clock)
    receiver = Receiver(INSTALLATION, TEAM, "agent", "lead", "lead-host-1", agent_role="lead")
    audience = {"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "lead"}

    # 1. Top-level task_id != work.root_task_id
    body_mismatch = build_task_request_body(
        task_id="task_top",
        instructions="Hello",
        delivery_ref=DREF_1,
        reply_edge="web",
        conversation_id=CONV,
    )
    body_mismatch["work"]["root_task_id"] = "task_other_root"
    auth_other = root_task_token(
        gw_id,
        team=TEAM,
        person_ref=PERSON_REF_ANN,
        root_task_id="task_other_root",
        request_id="req_other",
        issued=clock.now,
    )
    signed_mismatch = sign_durable_frame(
        identity=gw_id,
        kind="task.request",
        team=TEAM,
        body=body_mismatch,
        audience=audience,
        authority=auth_other,
        issued_at=clock.now,
    )
    verified_mismatch = verify_frame(
        signed_mismatch.frame_bytes,
        trust=trust,
        receiver=receiver,
        arrived_on=signed_mismatch.subject,
        headers=signed_mismatch.headers,
        replay=lambda _k: None,
        stored_at=clock.now,
        now=clock.now,
    )
    with pytest.raises(TaskRequestBindingError, match="must match work.root_task_id"):
        decode_task_request_envelope(verified_mismatch, receiver_agent_id="lead")

    # 2. person_request sent by non-gateway host (lead_host)
    body_person = build_task_request_body(
        task_id="task_spoof",
        instructions="Hello",
        delivery_ref=DREF_2,
        reply_edge="web",
        conversation_id=CONV,
    )
    auth_spoof = root_task_token(
        gw_id,
        team=TEAM,
        person_ref=PERSON_REF_ANN,
        root_task_id="task_spoof",
        request_id="req_spoof",
        issued=clock.now,
    )
    signed_by_lead = sign_durable_frame(
        identity=lead_id,
        kind="task.request",
        team=TEAM,
        body=body_person,
        audience=audience,
        agent="lead",
        authority=auth_spoof,
        issued_at=clock.now,
    )
    verified_lead = verify_frame(
        signed_by_lead.frame_bytes,
        trust=trust,
        receiver=receiver,
        arrived_on=signed_by_lead.subject,
        headers=signed_by_lead.headers,
        replay=lambda _k: None,
        stored_at=clock.now,
        now=clock.now,
    )
    with pytest.raises(TaskRequestBindingError, match="gateway-certified sender"):
        decode_task_request_envelope(verified_lead, receiver_agent_id="lead")

    # 3. Non-pool person_request without a gateway-signed root_task authority token
    signed_no_auth = sign_durable_frame(
        identity=gw_id,
        kind="task.request",
        team=TEAM,
        body=body_person,
        audience=audience,
        authority=None,
        issued_at=clock.now,
    )
    verified_no_auth = verify_frame(
        signed_no_auth.frame_bytes,
        trust=trust,
        receiver=receiver,
        arrived_on=signed_no_auth.subject,
        headers=signed_no_auth.headers,
        replay=lambda _k: None,
        stored_at=clock.now,
        now=clock.now,
    )
    with pytest.raises(TaskRequestBindingError, match="gateway-signed root_task authority token"):
        decode_task_request_envelope(verified_no_auth, receiver_agent_id="lead", from_pool=False)


@pytest.mark.asyncio
async def test_protocol1_bridge_real_key_admission_and_tampered_text_refusal(tmp_path: Path) -> None:
    clock = _FakeClock()
    trust, gw_id, lead_id, _nc, _gw_live, _lead_live = _build_trust_and_hosts(tmp_path, clock)
    # Register the test trust store's authority verifier so _handle_task_request verifies gw_id's real Ed25519 signature
    from access_control.authority_verifier import AuthorityTokenVerifier, set_process_verifier

    people_store = broker_people_store()
    people_store.register(TEAM, ANN, roles=("member",), person_ref=PERSON_REF_ANN)
    set_process_verifier(
        AuthorityTokenVerifier(trust, people=people_store, installation=INSTALLATION, clock=clock)
    )
    lead = _make_lead(tmp_path, team_id=TEAM)
    lead.id = "lead"
    lead.task_manager.set_owner_identity("lead", "Lead", TEAM, "TeamArchitect")
    p1_storage = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=tmp_path / "p1_replay.db"))
    replay_ledger = Protocol1ReplayLedger(p1_storage, receiver_scope=f"agent:lead:{TEAM}")
    outbox_repo = Protocol1DurableOutboxRepository(p1_storage)
    outbox = Protocol1DurableOutbox(
        outbox_repo,
        _BindOnlyFakeJetStream(),
        owner_scope="agent:lead",
        identity_provider=lambda: lead_id,
        clock=clock,
    )

    async def _on_task_request(decoded: Any, admission: ReplayAdmission) -> ReplayStatus:
        env = decoded.envelope
        return await task_message_runtime._handle_task_request(
            lead,
            env.msg_content,
            env.msg_header,
            env.msg_meta,
            source_queue_name="protocol1:agent:lead",
            message_stored_at=decoded.stored_at,
            replay_admission=admission,
            replay_ledger=replay_ledger,
            protocol1_custody=True,
            awaiting_custody=False,
            protocol1_root_task_id=decoded.root_task_id,
            protocol1_origin=decoded.origin,
            from_pool=decoded.from_pool,
        )

    bridge = AgentProtocol1WorkBridge(
        team_id=TEAM,
        agent_id="lead",
        identity_provider=lambda: lead_id,
        outbox=outbox,
        replay_ledger=replay_ledger,
        on_task_request=_on_task_request,
        person_resolver=lambda ref: ANN if ref == PERSON_REF_ANN else None,
        emit_claim_on_admit=False,
        clock=clock,
    )
    receiver = Receiver(INSTALLATION, TEAM, "agent", "lead", "lead-host-1", agent_role="lead")
    audience = {"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "lead"}

    # Genuine request -> admitted with verified owner_person_id
    good_task = Task(task_id="task_p1_ok", task_type=MessageMetaType.REQUEST, problem_statement="Status?")
    good_auth = root_task_token(
        gw_id,
        team=TEAM,
        person_ref=PERSON_REF_ANN,
        root_task_id="task_p1_ok",
        request_id=request_context_id(good_task, conversation_id=CONV),
        issued=clock.now,
    )
    good_body = build_task_request_body(
        task_id="task_p1_ok",
        instructions="Status?",
        delivery_ref=DREF_1,
        reply_edge="web",
        conversation_id=CONV,
    )
    good_frame = sign_durable_frame(
        identity=gw_id,
        kind="task.request",
        team=TEAM,
        body=good_body,
        audience=audience,
        authority=good_auth,
        issued_at=clock.now,
    )
    verified_good = verify_frame(
        good_frame.frame_bytes,
        trust=trust,
        receiver=receiver,
        arrived_on=good_frame.subject,
        headers=good_frame.headers,
        replay=lambda _k: None,
        stored_at=clock.now,
        now=clock.now,
    )
    good_delivery = DurableDelivery(
        verified=verified_good,
        admission=ReplayAdmission.from_verified(f"agent:lead:{TEAM}", verified_good, now=clock.now),
        message=_FakeJetStreamMsg(subject=good_frame.subject, data=good_frame.frame_bytes),
        arrived_on=good_frame.subject,
        stored_at=clock.now,
    )
    status = await bridge._handle_task_request(good_delivery)
    assert status is ReplayStatus.NEW
    admitted_info = lead.task_manager.get_task_info("task_p1_ok")
    assert admitted_info is not None
    assert admitted_info.owner_person_id == ANN

    # Tampered text with same task_id -> raises DeliveryRefused("edge_not_allowed") before admission
    bad_body = build_task_request_body(
        task_id="task_p1_bad",
        instructions="Tampered text",
        delivery_ref=DREF_2,
        reply_edge="web",
        conversation_id=CONV,
    )
    bad_auth = root_task_token(
        gw_id,
        team=TEAM,
        person_ref=PERSON_REF_ANN,
        root_task_id="task_p1_bad",
        request_id=request_context_id(
            Task(task_id="task_p1_bad", task_type=MessageMetaType.REQUEST, problem_statement="Original text"),
            conversation_id=CONV,
        ),
        issued=clock.now,
    )
    bad_frame = sign_durable_frame(
        identity=gw_id,
        kind="task.request",
        team=TEAM,
        body=bad_body,
        audience=audience,
        authority=bad_auth,
        issued_at=clock.now,
    )
    verified_bad = verify_frame(
        bad_frame.frame_bytes,
        trust=trust,
        receiver=receiver,
        arrived_on=bad_frame.subject,
        headers=bad_frame.headers,
        replay=lambda _k: None,
        stored_at=clock.now,
        now=clock.now,
    )
    bad_delivery = DurableDelivery(
        verified=verified_bad,
        admission=ReplayAdmission.from_verified(f"agent:lead:{TEAM}", verified_bad, now=clock.now),
        message=_FakeJetStreamMsg(subject=bad_frame.subject, data=bad_frame.frame_bytes),
        arrived_on=bad_frame.subject,
        stored_at=clock.now,
    )
    with pytest.raises(DeliveryRefused) as refused:
        await bridge._handle_task_request(bad_delivery)
    assert refused.value.reason == "edge_not_allowed"
    assert refused.value.task_id == "task_p1_bad"
    assert lead.task_manager.get_task_info("task_p1_bad") is None


# ---------------------------------------------------------------------------
# Section 3: A2 genuine entry points & C07 handback redispatch
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("channel_edge", "text", "reply"),
    [
        ("telegram", "Check my calendar", None),
        (
            "web",
            "Follow up on this",
            RepliedMessage(
                text="Previous answer",
                author="assistant",
                sent_at="2026-12-01T09:30:00+00:00",
            ),
        ),
        ("voice", "Draft a short reply", None),
    ],
)
async def test_genuine_interactive_channels_admitted(
    tmp_path: Path, channel_edge: str, text: str, reply: Optional[RepliedMessage]
) -> None:
    lead = _make_lead(tmp_path)
    task = Task(
        task_id=f"task_{channel_edge}",
        task_type=MessageMetaType.REQUEST,
        problem_statement=text,
        replied_message=reply,
    )
    meta = _signed_gateway_meta(task)

    await task_message_runtime._handle_task_request(
        lead, task, _header("gateway", f"edge:{channel_edge}"), meta
    )

    info = lead.task_manager.get_task_info(task.task_id)
    assert info is not None
    assert info.owner_person_id == ANN


@pytest.mark.asyncio
async def test_genuine_oversized_root_request_blob_digest_round_trips_and_admits(tmp_path: Path) -> None:
    """Oversized root request offloaded to UA1_BLOBS round-trips through real AgentProtocol1WorkBridge into admission."""
    from access_control.authority_verifier import AuthorityTokenVerifier, set_process_verifier
    from custom_transport.protocol1.work_blobs import (
        encode_root_request_text,
        sha256_b64url_from_hex,
    )

    class _MemBlobs:
        def __init__(self) -> None:
            self._data: dict[str, bytes] = {}

        async def put(self, data: bytes, *, media_type: str, owner: Any, name: str) -> dict[str, Any]:
            import hashlib

            digest = sha256_b64url_from_hex(hashlib.sha256(data).hexdigest())
            self._data[digest] = data
            return {"sha256": digest, "size": len(data), "media_type": media_type, "name": name}

        async def get(self, blob_ref: Mapping[str, Any], *, max_bytes: Optional[int] = None) -> bytes:
            _ = max_bytes
            return self._data[str(blob_ref["sha256"])]

    clock = _FakeClock()
    trust, gw_id, lead_id, _nc, _gw_live, _lead_live = _build_trust_and_hosts(tmp_path, clock)
    people = broker_people_store()
    people.register(TEAM, ANN, roles=("member",), person_ref=PERSON_REF_ANN)
    set_process_verifier(AuthorityTokenVerifier(trust, people=people, installation=INSTALLATION, clock=clock))

    blobs = _MemBlobs()
    long_text = "Detailed request body " * 2500
    replied = RepliedMessage(
        text="Quoted text " * 200,
        author="requester",
        author_name="Some   Member\tName",
        sent_at="2026-12-01T12:00:00.123456+02:00",
    )
    gateway_task = Task(
        task_id="task_blob_root",
        task_type=MessageMetaType.REQUEST,
        problem_statement=long_text,
        replied_message=replied,
    )
    ctx_id = request_context_id(gateway_task, conversation_id=CONV)
    encoded_root = await encode_root_request_text(
        blobs,
        instructions=long_text,
        replied_message=replied,
        owner=SimpleNamespace(kind="person", id=PERSON_REF_ANN),
    )
    assert encoded_root.root_request_blob is not None
    body = build_task_request_body(
        task_id=gateway_task.task_id,
        instructions=encoded_root.instructions,
        delivery_ref=DREF_1,
        reply_edge="web",
        target_agent_id="lead",
        conversation_id=CONV,
        replied_message=encoded_root.replied_message,
        root_request_blob=encoded_root.root_request_blob,
    )
    auth = root_task_token(
        gw_id,
        team=TEAM,
        person_ref=PERSON_REF_ANN,
        root_task_id=gateway_task.task_id,
        request_id=ctx_id,
        issued=clock.now,
    )
    signed = sign_durable_frame(
        identity=gw_id,
        kind="task.request",
        team=TEAM,
        body=body,
        audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "lead"},
        authority=auth,
        issued_at=clock.now,
    )
    lead = _make_lead(tmp_path, team_id=TEAM)
    lead.id = "lead"
    lead.task_manager.set_owner_identity("lead", "Lead", TEAM, "TeamArchitect")
    st = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=tmp_path / "blob_bridge.db"))
    ledger = Protocol1ReplayLedger(st, receiver_scope=f"agent:lead:{TEAM}")
    outbox = Protocol1DurableOutbox(
        Protocol1DurableOutboxRepository(st),
        _BindOnlyFakeJetStream(),
        owner_scope="agent:lead",
        identity_provider=lambda: lead_id,
        clock=clock,
    )

    async def _on_req(decoded: Any, adm: ReplayAdmission) -> ReplayStatus:
        env = decoded.envelope
        return await task_message_runtime._handle_task_request(
            lead,
            env.msg_content,
            env.msg_header,
            env.msg_meta,
            source_queue_name="protocol1:agent:lead",
            message_stored_at=decoded.stored_at,
            replay_admission=adm,
            replay_ledger=ledger,
            protocol1_custody=True,
            awaiting_custody=False,
            protocol1_root_task_id=decoded.root_task_id,
            protocol1_origin=decoded.origin,
            from_pool=decoded.from_pool,
        )

    bridge = AgentProtocol1WorkBridge(
        team_id=TEAM,
        agent_id="lead",
        identity_provider=lambda: lead_id,
        outbox=outbox,
        replay_ledger=ledger,
        blob_store=blobs,
        on_task_request=_on_req,
        person_resolver=lambda ref: ANN if ref == PERSON_REF_ANN else None,
        emit_claim_on_admit=False,
        clock=clock,
    )
    receiver = Receiver(INSTALLATION, TEAM, "agent", "lead", "lead-host-1", agent_role="lead")
    verified = verify_frame(
        signed.frame_bytes,
        trust=trust,
        receiver=receiver,
        arrived_on=signed.subject,
        headers=signed.headers,
        replay=lambda _k: None,
        stored_at=clock.now,
        now=clock.now,
    )
    delivery = DurableDelivery(
        verified=verified,
        admission=ReplayAdmission.from_verified(f"agent:lead:{TEAM}", verified, now=clock.now),
        message=_FakeJetStreamMsg(subject=signed.subject, data=signed.frame_bytes),
        arrived_on=signed.subject,
        stored_at=clock.now,
    )
    status = await bridge._handle_task_request(delivery)
    assert status is ReplayStatus.NEW
    info = lead.task_manager.get_task_info("task_blob_root")
    assert info is not None
    assert info.owner_person_id == ANN
    assert info.task.problem_statement == long_text
    assert info.task.replied_message is not None
    assert info.task.replied_message.text == replied.text


@pytest.mark.asyncio
async def test_genuine_autonomous_gateway_submission_binds_context_and_is_admitted(tmp_path: Path) -> None:
    lead = _make_lead(tmp_path)
    captured_dispatches: list[Any] = []
    captured_build_kwargs: list[dict[str, Any]] = []

    def _build_gateway_context(**kwargs: Any) -> GatewayContext:
        captured_build_kwargs.append(dict(kwargs))
        token = signed_task_token(
            ANN,
            team_id=TEST_TEAM,
            roles=("member",),
            root_task_id=kwargs["root_task_id"],
            request_id=kwargs["context_id"],
        )
        return GatewayContext(
            canonical_user_id=ANN,
            delivery_ref=DREF_1,
            delivery_mode=kwargs["delivery_mode"],
            task_context=token,
        )

    class _FakeP1Work:
        async def send_task_request(self, dispatch: Any) -> Any:
            captured_dispatches.append(dispatch)
            return SimpleNamespace(delivery_ref=DREF_1)

    session = SimpleNamespace(
        session_key="web:ann:auto",
        conversation_id=CONV,
        channel_name="web",
        user_id="ann",
        chat_id="chat_1",
        thread_id=None,
        owner_canonical_user_id=ANN,
    )
    app = GatewayAutomatedSubmissionApplication(
        settings=GatewayAutomatedSubmissionSettings(
            instance_name="inst",
            response_route="edge:web",
            default_timezone="UTC",
            default_session_key=session.session_key,
            default_owner_canonical_user_id=ANN,
        ),
        sessions=SimpleNamespace(
            get=lambda _k: session,
            resolve_session=lambda **_kw: session,
            get_or_create_session=lambda **_kw: session,
            set_delivery_route=lambda *_a, **_kw: session,
        ),
        request_context=SimpleNamespace(
            ensure_signer_ready=AsyncMock(),
            users_enabled=True,
            canonical_user_id=lambda _route: ANN,
            build_gateway_context=_build_gateway_context,
        ),
        requests=SimpleNamespace(create_request=lambda **_kw: None, record=lambda **_kw: None),
        manager=SimpleNamespace(manager_id="lead_1", target_agent_id=lambda: "lead_1"),
        clock=SimpleNamespace(now=lambda: datetime.now(timezone.utc)),
        id_generator=SimpleNamespace(new_correlation_id=lambda: "corr_auto_1"),
        refresh_delivery_preferences=lambda: None,
        protocol1_work=_FakeP1Work(),
    )

    correlation_id = await app.submit_autonomous_task(
        GatewayAutonomousTaskRequest(
            instruction="Check overnight builds",
            session_key=session.session_key,
            origin_kind="autonomous",
            route=GatewayRequestRoute(channel_name="web", user_id="ann", chat_id="chat_1"),
        )
    )
    assert correlation_id == "corr_auto_1"
    assert len(captured_dispatches) == 1
    assert len(captured_build_kwargs) == 1
    dispatch = captured_dispatches[0]
    task_id = dispatch.task_id
    expected_ctx = request_context_id(
        Task(task_id=task_id, task_type=MessageMetaType.REQUEST, problem_statement="Check overnight builds"),
        conversation_id=CONV,
    )
    assert captured_build_kwargs[0]["context_id"] == expected_ctx
    assert dispatch.request_id == expected_ctx

    # Admit the submitted autonomous task through the real lead admission path
    admit_task = Task(
        task_id=task_id,
        task_type=MessageMetaType.REQUEST,
        problem_statement="Check overnight builds",
    )
    admit_meta = MessageMeta(
        conversation_id=CONV,
        requester_type=RequesterType.USER_REQUESTER,
        gateway_context=_build_gateway_context(
            root_task_id=task_id,
            context_id=expected_ctx,
            delivery_mode="autonomous",
        ),
    )
    await task_message_runtime._handle_task_request(lead, admit_task, _header(), admit_meta)
    info = lead.task_manager.get_task_info(task_id)
    assert info is not None
    assert info.owner_person_id == ANN


@pytest.mark.asyncio
async def test_genuine_scheduled_run_delegated_subtask_and_recovery_admitted(tmp_path: Path) -> None:
    lead = _make_lead(tmp_path)
    now = datetime.now(timezone.utc)

    # 1. Scheduled run signed by svc.scheduler
    sched_task = Task(task_id="sched_run_1", task_type=MessageMetaType.REQUEST, problem_statement="Morning brief")
    sched_meta = _signed_gateway_meta(
        sched_task,
        issuer=SCHEDULER_ISSUER_ROLE,
        root_task_id="sched_run_1",
        schedule_id="sched_morning",
        scheduled_job_id="sched_morning",
        conversation_id=None,
    )
    await task_message_runtime._handle_task_request(lead, sched_task, _header("scheduler"), sched_meta)
    assert lead.task_manager.get_task_info("sched_run_1").owner_person_id == ANN

    # 2. Scheduled run with standing permit (backed by an active schedule row and active owner in AccessRepository)
    from custom_messages.contracts.access_v2 import TeamPersonV1
    from storage.access_repository import AccessRepository

    ann_rec = broker_people_store().register(TEST_TEAM, ANN, roles=("member",))
    access_repo = AccessRepository(lead.task_manager.storage_settings)
    access_repo.record_person(
        TeamPersonV1(
            person_id=ANN,
            person_ref=ann_rec.person_ref,
            team_id=TEST_TEAM,
            display_name="Ann",
            standing=PersonStanding.ACTIVE,
            roles=("member",),
            changed_at_utc=now,
        )
    )
    sched_store = ScheduleStore(storage_settings=lead.task_manager.storage_settings)
    lead._schedule_store = sched_store
    sched_store.add(
        ScheduledMessage(
            schedule_id="sched_permit_1",
            management_class=ScheduleManagementClass.USER,
            claim_team_id=TEST_TEAM,
            claim_named_agent_type="ResearchAgent",
            interval_ms=60_000,
            repeat_count=None,
            payload=Task(task_id="sched_permit_tpl", task_type=MessageMetaType.REQUEST, problem_statement="Run permit"),
            payload_meta=MessageMeta(
                requester_type=RequesterType.USER_REQUESTER,
                gateway_context=GatewayContext(canonical_user_id=ANN),
            ),
            next_fire_at=now.isoformat(),
        ),
        claim_team_id=TEST_TEAM,
        claim_named_agent_type="ResearchAgent",
        owner_vouched=True,
    )
    permit = signed_schedule_permit("sched_permit_1", person_id=ANN, team_id=TEST_TEAM, roles=("member",))
    permit_task = Task(task_id="sched_permit_occ", task_type=MessageMetaType.REQUEST, problem_statement="Run permit")
    permit_meta = MessageMeta(
        requester_type=RequesterType.TIMER_REQUESTER,
        gateway_context=GatewayContext(
            canonical_user_id=ANN,
            scheduled_job_id="sched_permit_1",
            schedule_run=ScheduleRunIdentityV1(
                permit=permit,
                context_id="schedule_run_ok_1",
                started_at_utc=now,
            ),
        ),
    )
    await task_message_runtime._handle_task_request(lead, permit_task, _header("scheduler"), permit_meta)
    assert lead.task_manager.get_task_info("sched_permit_occ").owner_person_id == ANN

    # 3. Delegated subtask / plan step carrying parent root gateway token
    root_task = Task(task_id="root_1", task_type=MessageMetaType.REQUEST, problem_statement="Big job")
    root_meta = _signed_gateway_meta(root_task)
    subtask = Task(
        task_id="subtask_1",
        parent_task_id="root_1",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Step 1 of big job",
    )
    await task_message_runtime._handle_task_request(lead, subtask, _header("lead_1"), root_meta)
    assert lead.task_manager.get_task_info("subtask_1").owner_person_id == ANN

    # 4. Ownerless internal request (no gateway_context) and isolated recovery task via add_task
    internal_task = Task(
        task_id="internal_ownerless_1",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Internal system check",
    )
    internal_meta = MessageMeta(requester_type=RequesterType.AGENT_REQUESTER)
    await task_message_runtime._handle_task_request(lead, internal_task, _header("lead_1"), internal_meta)
    int_info = lead.task_manager.get_task_info("internal_ownerless_1")
    assert int_info is not None
    assert int_info.owner_person_id is None

    # Isolated recovery tasks are added directly via TaskManager.add_task (never _handle_task_request)
    recovery_task = Task(
        task_id="recovery_1",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Isolated plan recovery branch",
    )
    assert lead.task_manager.add_task(
        recovery_task,
        _header("lead_1"),
        root_meta,
        owner_person_id=ANN,
    )
    rec_info = lead.task_manager.get_task_info("recovery_1")
    assert rec_info is not None
    assert rec_info.owner_person_id == ANN


@pytest.mark.asyncio
async def test_handback_redispatch_preserves_replied_message_and_dropped_attachments(tmp_path: Path) -> None:
    lead = _make_lead(tmp_path)
    outside_file = tmp_path / "outside.txt"
    outside_file.write_text("not in upload folder", encoding="utf-8")
    dropped_att = UserTaskAttachment(
        attachment_id="att_outside",
        filename="outside.txt",
        content_type="text/plain",
        size_bytes=20,
        kind="document",
        local_path=str(outside_file),
        sha256="c" * 64,
    )
    replied = RepliedMessage(
        text="Quoted prompt",
        author="requester",
        sent_at="2026-12-01T15:00:00+00:00",
    )
    original = Task(
        task_id="task_hb_1",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Analyze file",
        replied_message=replied,
        attachments=[dropped_att],
    )
    meta = _signed_gateway_meta(original)
    await task_message_runtime._handle_task_request(lead, original, _header(), meta)
    stored_info = lead.task_manager.get_task_info("task_hb_1")
    assert stored_info is not None
    # Admission dropped the outside attachment from task.attachments, but preserved received_request_attachments
    assert stored_info.task.attachments == []
    assert stored_info.received_request_attachments is not None
    assert len(stored_info.received_request_attachments) == 1
    assert stored_info.received_request_attachments[0].attachment_id == "att_outside"

    # Simulate handback redispatch reconstruction from stored TaskInfo (C07)
    reconstructed = worker_handback_runtime._reconstruct_from_local_task(
        lead,
        task_id="task_hb_1",
        decoded=SimpleNamespace(sender_agent_id="worker_1", sender_agent_type="ResearchAgent"),
        custody_row=SimpleNamespace(
            authority_token_json=None,
            target_kind="pool",
            target_id="ResearchAgent",
            origin="person_request",
            requester_target="edge",
            requester_id="web",
            delivery_ref=DREF_1,
            conversation_id=CONV,
        ),
        launch=None,
    )
    assert reconstructed is not None
    rebuilt_task, _hdr, _meta, _target_route, _target_type, _src = reconstructed
    assert rebuilt_task.replied_message == replied
    assert len(rebuilt_task.attachments) == 1
    assert rebuilt_task.attachments[0].attachment_id == "att_outside"
    # The reconstructed handback task still matches the gateway-signed request_context_id!
    assert request_context_id(rebuilt_task, conversation_id=CONV) == request_context_id(
        original, conversation_id=CONV
    )


# ---------------------------------------------------------------------------
# Section 4: C11 refused synthetic deferred escalation unblocks lane
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_refused_synthetic_deferred_escalation_answers_worker_and_unblocks_lane(
    tmp_path: Path, caplog
) -> None:
    lead = _make_lead(tmp_path)
    send_task_answer = AsyncMock()
    lead._protocol1_work_bridge = SimpleNamespace(send_task_answer=send_task_answer)
    lead._handle_task_request = lambda **kw: task_message_runtime._handle_task_request(lead, **kw)
    lead._dispatch_message = lambda env, **kw: UniversalAgent._dispatch_message(
        lead, env.msg_header, env.msg_content, env.msg_meta, **kw
    )

    now = datetime.now(timezone.utc)
    # 1. Synthetic deferred escalation with an EXPIRED root gateway token
    expired_meta_seed = _signed_gateway_meta(
        Task(task_id="root_old", task_type=MessageMetaType.REQUEST, problem_statement="Old"),
        issued_at=now - timedelta(days=8),
        expires_at=now - timedelta(days=1),
    )
    expired_token = expired_meta_seed.gateway_context.task_context
    esc_task = Task(
        task_id="q_worker_expired",
        parent_task_id="worker_sub_1",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Need approval from user",
    )
    esc_meta = MessageMeta(
        from_agent_name="worker_1",
        requester_type=RequesterType.AGENT_REQUESTER,
        is_response_requested=True,
        gateway_context=GatewayContext(canonical_user_id=ANN, task_context=expired_token),
        manager_escalation=ManagerEscalationContext(
            escalation_id="q_worker_expired",
            escalation_type="needs_user_input",
            source_task_id="worker_sub_1",
            source_agent_id="worker_1",
            source_agent_name="worker_1",
            source_named_agent_type="ResearchAgent",
            original_requester="worker_task",
            reply_question_id="q_worker_expired",
            reply_worker_agent_id="worker_1",
            reply_worker_task_id="worker_sub_1",
        ),
    )
    bad_env = MessageEnvelope(
        msg_content=esc_task,
        msg_header=MessageHeader(
            message_id="msg_esc_expired",
            from_agent_id="worker_1",
            to_routing_path=lead.id,
            response_routing_key="worker_1",
            agent_signature="",
        ),
        msg_meta=esc_meta,
    )

    # 2. Valid follow-up deferred message behind it in the same lane
    valid_task = Task(
        task_id="task_next_valid",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Next request in lane",
    )
    valid_meta = _signed_gateway_meta(valid_task)
    good_env = MessageEnvelope(
        msg_content=valid_task,
        msg_header=MessageHeader(
            message_id="msg_valid_next",
            from_agent_id="gateway",
            to_routing_path=lead.id,
            response_routing_key="edge:web",
            agent_signature="",
        ),
        msg_meta=valid_meta,
    )

    from custom_agents.deferred_message_runtime import DeferredInboxOwner
    from storage.runtime_state_repository import create_runtime_state_repository

    inbox = DeferredMessageInbox(
        owner=DeferredInboxOwner(
            agent_id=lead.id,
            agent_name=lead.name,
            team_id=lead.team_id,
            named_agent_type="TeamArchitect",
        ),
        repository=create_runtime_state_repository(lead.task_manager.storage_settings),
        is_execution_cancelled=AsyncMock(return_value=False),
        logger=lead._logger,
    )
    await inbox.admit(bad_env)
    await inbox.admit(good_env)
    assert len(inbox.messages) == 2

    with caplog.at_level(logging.WARNING):
        completed = await inbox.drain(
            dispatch=lambda env: lead._dispatch_message(env, source_queue_name="deferred"),
            available=lambda: True,
        )

    assert completed is True
    assert len(inbox.messages) == 0, "Refused synthetic escalation must be removed, not stuck at the front"
    assert lead.task_manager.get_task_info("q_worker_expired") is None
    assert lead.task_manager.get_task_info("task_next_valid") is not None
    assert lead.task_manager.get_task_info("task_next_valid").owner_person_id == ANN
    assert "event=task_request_context_rejected" in caplog.text
    assert "event=deferred_dispatch_retained" not in caplog.text
    send_task_answer.assert_awaited_once()
    ans_kw = send_task_answer.await_args.kwargs
    assert ans_kw["recipient_agent_id"] == "worker_1"
    assert ans_kw["question_id"] == "q_worker_expired"
    assert ans_kw["task_id"] == "worker_sub_1"
    assert "authority" not in ans_kw


# ---------------------------------------------------------------------------
# Section 5: C12 & C13 finalize_confirmed_pool_root_task, custody refusal, inbox
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("origin", ["person_request", "schedule_run"])
async def test_finalize_confirmed_pool_root_task_refusal_sends_failed_result_for_all_origins(
    tmp_path: Path, origin: str, caplog
) -> None:
    worker = _make_lead(tmp_path)
    now = datetime.now(timezone.utc)
    task = Task(
        task_id=f"pool_root_{origin}",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Tampered pool root",
    )
    if origin == "person_request":
        # Signed for different text -> fails task_request_access on confirmation
        signed = signed_task_token(
            ANN,
            team_id=TEST_TEAM,
            roles=("member",),
            root_task_id=task.task_id,
            request_id=request_context_id(
                Task(task_id=task.task_id, task_type=MessageMetaType.REQUEST, problem_statement="Original"),
                conversation_id=CONV,
            ),
        )
        meta = MessageMeta(
            conversation_id=CONV,
            requester_type=RequesterType.USER_REQUESTER,
            gateway_context=GatewayContext(canonical_user_id=ANN, task_context=signed),
        )
    else:
        # Expired scheduler token -> fails strict verification on confirmation
        meta = _signed_gateway_meta(
            task,
            issuer=SCHEDULER_ISSUER_ROLE,
            root_task_id=task.task_id,
            schedule_id="sched_pool_1",
            scheduled_job_id="sched_pool_1",
            conversation_id=None,
            issued_at=now - timedelta(days=2),
            expires_at=now - timedelta(hours=1),
        )
        meta = meta.model_copy(update={"requester_type": RequesterType.TIMER_REQUESTER})

    assert worker.task_manager.add_task(
        task,
        _header("gateway" if origin == "person_request" else "scheduler", "edge:web"),
        meta,
        owner_person_id=None,
        protocol1_custody=True,
        awaiting_custody=True,
        protocol1_root_task_id=task.task_id,
        protocol1_origin=origin,
    )
    info = worker.task_manager.get_task_info(task.task_id)
    assert info is not None
    info.custody_token = 7

    with caplog.at_level(logging.WARNING):
        ok = await task_message_runtime.finalize_confirmed_pool_root_task(worker, task.task_id)

    assert ok is False
    assert worker.task_manager.get_task_info(task.task_id) is None
    worker._send_task_error_response.assert_awaited_once()
    assert worker._send_task_error_response.await_args.kwargs["custody_token"] == 7
    assert "event=task_request_context_rejected" in caplog.text


def _seed_queued_custody(
    repo: TeamCustodyRepository,
    *,
    task_id: str,
    origin: str = "person_request",
    requester_target: str = "edge",
    requester_id: str = "web",
    target_kind: str = "agent",
    target_id: str = "lead-1",
    dispatch_message_id: str = "msg_dispatch_1",
    now: datetime,
) -> None:
    repo.record_task_request_copy(
        NewTaskCustodyRequest(
            team_id=TEAM,
            task_id=task_id,
            root_task_id=task_id,
            parent_task_id=None,
            request_id=f"req_{task_id}",
            task_number=1,
            origin=origin,
            requester_id=requester_id,
            requester_target=requester_target,
            target_kind=target_kind,
            target_id=target_id,
            dispatch_message_id=dispatch_message_id,
            authority_token={"kind": "root_task"},
            person_ref=PERSON_REF_ANN,
            schedule_id="sched_1" if origin == "schedule_run" else None,
            objective_id=None,
            copy_expires_at=now + timedelta(hours=1),
            now=now,
            delivery_ref=DREF_1 if requester_target == "edge" else None,
            conversation_id=CONV if requester_target == "edge" else None,
        )
    )


def test_record_task_request_refused_all_branches_and_outbox(tmp_path: Path) -> None:
    clock = _FakeClock()
    _trust, _gw_id, _lead_id, _nc, _gw_live, _lead_live = _build_trust_and_hosts(tmp_path, clock)
    services_id = example_identity("team-services-1", "test-services-key-1", 2)
    db_path = tmp_path / "custody.db"
    settings = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=db_path))
    repo = TeamCustodyRepository(settings)
    outbox_repo = Protocol1DurableOutboxRepository(settings)
    outbox = Protocol1DurableOutbox(
        outbox_repo,
        _BindOnlyFakeJetStream(),
        owner_scope=f"team_services:{TEAM}",
        identity_provider=lambda: services_id,
        clock=clock,
    )

    def _edge_outbox(rec: Any) -> Any:
        return outbox.prepare_entry(
            kind="task.result",
            team=TEAM,
            body={
                "task_id": rec.task_id,
                "sequence": 1,
                "delivery_ref": rec.delivery_ref or DREF_1,
                "outcome": {
                    "state": "failed",
                    "custody_token": max(1, int(rec.custody_token)),
                    "failure": {"category": "error", "message": "Refused"},
                },
            },
            audience={"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": rec.requester_id},
        )

    # 1. Unknown task -> records early refusal in team_services_early_refusals (F11)
    res_unknown = repo.record_task_request_refused(
        team_id=TEAM,
        task_id="task_missing",
        refused_message_id="msg_x",
        sender_agent_id="lead-1",
        sender_roles=frozenset({"lead_host"}),
        sender_agent_types=frozenset(),
        sender_agent_type="TeamArchitect",
        sender_session_role="lead",
        now=clock.now,
        build_edge_failure_outbox=_edge_outbox,
    )
    assert res_unknown.applied is False
    assert res_unknown.refusal_code is None
    assert res_unknown.refusal_reason == "early_refusal_recorded"

    # 2. Wrong sender or mismatched refused_message_id leaves row queued
    _seed_queued_custody(repo, task_id="task_q1", dispatch_message_id="msg_primary_1", now=clock.now)
    res_wrong_sender = repo.record_task_request_refused(
        team_id=TEAM,
        task_id="task_q1",
        refused_message_id="msg_primary_1",
        sender_agent_id="other-agent",
        sender_roles=frozenset({"worker_host"}),
        sender_agent_types=frozenset(),
        sender_agent_type="ResearchAgent",
        sender_session_role="worker",
        now=clock.now,
        build_edge_failure_outbox=_edge_outbox,
    )
    assert res_wrong_sender.applied is False
    assert repo.get(TEAM, "task_q1").state == STATE_QUEUED

    res_wrong_msg = repo.record_task_request_refused(
        team_id=TEAM,
        task_id="task_q1",
        refused_message_id="msg_crafted_other",
        sender_agent_id="lead-1",
        sender_roles=frozenset({"lead_host"}),
        sender_agent_types=frozenset(),
        sender_agent_type="TeamArchitect",
        sender_session_role="lead",
        now=clock.now,
        build_edge_failure_outbox=_edge_outbox,
    )
    assert res_wrong_msg.applied is False
    assert repo.get(TEAM, "task_q1").state == STATE_QUEUED

    # 3. Eligible queued person_request with matching primary message_id (F1 / C17) -> STATE_REJECTED + edge outbox
    res_ok = repo.record_task_request_refused(
        team_id=TEAM,
        task_id="task_q1",
        refused_message_id="msg_primary_1",
        sender_agent_id="lead-1",
        sender_roles=frozenset({"lead_host"}),
        sender_agent_types=frozenset(),
        sender_agent_type="TeamArchitect",
        sender_session_role="lead",
        now=clock.now,
        build_edge_failure_outbox=_edge_outbox,
    )
    assert res_ok.applied is True
    assert res_ok.record is not None
    assert res_ok.record.state == STATE_REJECTED
    assert res_ok.record.authority_token is None
    assert res_ok.outbox_entry is not None
    assert res_ok.outbox_entry.kind == "task.result"

    # 4. Row already claimed (F4 / C17): unauthorized worker OR mismatched refused_message_id from holder is ignored,
    # while matching primary message_id from holder or replacement lead closes + notifies edge
    _seed_queued_custody(repo, task_id="task_claimed", dispatch_message_id="msg_c_primary", now=clock.now)
    repo.process_claim(
        team_id=TEAM,
        task_id="task_claimed",
        claimant_agent_id="lead-1",
        claimant_runtime_id="lead-host-1",
        claimant_agent_type="TeamArchitect",
        claimant_roles=frozenset({"lead_host"}),
        claimant_agent_types=frozenset(),
        claimant_session_role="lead",
        custody_window={"started_at": format_timestamp(clock.now), "expires_at": format_timestamp(clock.now + timedelta(minutes=5))},
        now=clock.now,
    )
    assert repo.get(TEAM, "task_claimed").state == STATE_CLAIMED
    res_claimed_unauth = repo.record_task_request_refused(
        team_id=TEAM,
        task_id="task_claimed",
        refused_message_id="msg_c_primary",
        sender_agent_id="worker-unauth",
        sender_roles=frozenset({"worker_host"}),
        sender_agent_types=frozenset(),
        sender_agent_type="ResearchAgent",
        sender_session_role="worker",
        now=clock.now,
        build_edge_failure_outbox=_edge_outbox,
    )
    assert res_claimed_unauth.applied is False
    assert repo.get(TEAM, "task_claimed").state == STATE_CLAIMED

    # C17: even the current holder refusing a crafted/unrelated message_id cannot close claimed custody
    res_claimed_wrong_msg = repo.record_task_request_refused(
        team_id=TEAM,
        task_id="task_claimed",
        refused_message_id="msg_c_crafted",
        sender_agent_id="lead-1",
        sender_roles=frozenset({"lead_host"}),
        sender_agent_types=frozenset(),
        sender_agent_type="TeamArchitect",
        sender_session_role="lead",
        now=clock.now,
        build_edge_failure_outbox=_edge_outbox,
    )
    assert res_claimed_wrong_msg.applied is False
    assert res_claimed_wrong_msg.outbox_entry is None
    assert repo.get(TEAM, "task_claimed").state == STATE_CLAIMED
    assert repo.get(TEAM, "task_claimed").holder_agent_id == "lead-1"

    res_claimed_takeover = repo.record_task_request_refused(
        team_id=TEAM,
        task_id="task_claimed",
        refused_message_id="msg_c_primary",
        sender_agent_id="lead-2",
        sender_roles=frozenset({"lead_host"}),
        sender_agent_types=frozenset(),
        sender_agent_type="TeamArchitect",
        sender_session_role="lead",
        now=clock.now,
        build_edge_failure_outbox=_edge_outbox,
    )
    assert res_claimed_takeover.applied is True
    assert res_claimed_takeover.record is not None
    assert res_claimed_takeover.record.state == STATE_REJECTED
    assert res_claimed_takeover.record.holder_agent_id is None
    assert res_claimed_takeover.record.prior_holder_agent_id == "lead-1"
    assert res_claimed_takeover.record.custody_token >= 2
    assert res_claimed_takeover.outbox_entry is not None
    assert res_claimed_takeover.outbox_entry.kind == "task.result"

    # 4b. C17: Claimed pool row rejects refusal from a non-holder peer worker of the same agent type
    _seed_queued_custody(
        repo,
        task_id="task_pool_claimed",
        target_kind="pool",
        target_id="ResearchAgent",
        dispatch_message_id="msg_pool_primary",
        now=clock.now,
    )
    repo.process_claim(
        team_id=TEAM,
        task_id="task_pool_claimed",
        claimant_agent_id="worker-1",
        claimant_runtime_id="worker-host-1",
        claimant_agent_type="ResearchAgent",
        claimant_roles=frozenset({"worker_host"}),
        claimant_agent_types=frozenset({"ResearchAgent"}),
        claimant_session_role="worker",
        custody_window={"started_at": format_timestamp(clock.now), "expires_at": format_timestamp(clock.now + timedelta(minutes=5))},
        now=clock.now,
    )
    res_pool_peer = repo.record_task_request_refused(
        team_id=TEAM,
        task_id="task_pool_claimed",
        refused_message_id="msg_pool_primary",
        sender_agent_id="worker-2",
        sender_roles=frozenset({"worker_host"}),
        sender_agent_types=frozenset({"ResearchAgent"}),
        sender_agent_type="ResearchAgent",
        sender_session_role="worker",
        now=clock.now,
        build_edge_failure_outbox=_edge_outbox,
    )
    assert res_pool_peer.applied is False
    assert res_pool_peer.outbox_entry is None
    pool_row = repo.get(TEAM, "task_pool_claimed")
    assert pool_row is not None and pool_row.state == STATE_CLAIMED and pool_row.holder_agent_id == "worker-1"

    # 5. C12(b): queued delegation with requester_target="edge" closes and notifies edge
    _seed_queued_custody(
        repo,
        task_id="task_redispatch_edge",
        origin="delegation",
        requester_target="edge",
        requester_id="web",
        dispatch_message_id="msg_r1",
        now=clock.now,
    )
    res_deleg_edge = repo.record_task_request_refused(
        team_id=TEAM,
        task_id="task_redispatch_edge",
        refused_message_id="msg_r1",
        sender_agent_id="lead-1",
        sender_roles=frozenset({"lead_host"}),
        sender_agent_types=frozenset(),
        sender_agent_type="TeamArchitect",
        sender_session_role="lead",
        now=clock.now,
        build_edge_failure_outbox=_edge_outbox,
    )
    assert res_deleg_edge.applied is True
    assert res_deleg_edge.record.state == STATE_REJECTED
    assert res_deleg_edge.outbox_entry is not None

    # 6. C12(b): queued schedule_run with requester_target="agent" closes without edge outbox
    _seed_queued_custody(
        repo,
        task_id="task_sched_agent",
        origin="schedule_run",
        requester_target="agent",
        requester_id="lead-1",
        dispatch_message_id="msg_s1",
        now=clock.now,
    )
    res_sched_agent = repo.record_task_request_refused(
        team_id=TEAM,
        task_id="task_sched_agent",
        refused_message_id="msg_s1",
        sender_agent_id="lead-1",
        sender_roles=frozenset({"lead_host"}),
        sender_agent_types=frozenset(),
        sender_agent_type="TeamArchitect",
        sender_session_role="lead",
        now=clock.now,
        build_edge_failure_outbox=_edge_outbox,
    )
    assert res_sched_agent.applied is True
    assert res_sched_agent.record.state == STATE_REJECTED
    assert res_sched_agent.outbox_entry is None


@pytest.mark.asyncio
async def test_custody_service_unknown_task_defer_and_work_inbox_routing(tmp_path: Path) -> None:
    clock = _FakeClock()
    trust, _gw_id, lead_id, _nc, _gw_live, _lead_live = _build_trust_and_hosts(tmp_path, clock)
    services_id = example_identity("team-services-1", "test-services-key-1", 2)
    db_path = tmp_path / "inbox.db"
    settings = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=db_path))
    repo = TeamCustodyRepository(settings)
    replay_ledger = Protocol1ReplayLedger(settings, receiver_scope=f"team_services:{TEAM}")
    outbox_repo = Protocol1DurableOutboxRepository(settings)
    outbox = Protocol1DurableOutbox(
        outbox_repo,
        _BindOnlyFakeJetStream(),
        owner_scope=f"team_services:{TEAM}",
        identity_provider=lambda: services_id,
        clock=clock,
    )
    from team_services.team_view import TeamViewTaskWriter

    svc = TeamCustodyService(
        team_id=TEAM,
        repository=repo,
        team_view=TeamViewTaskWriter(team_id=TEAM, records_fn=lambda: None, repository=repo, clock=clock),
        outbox_fn=lambda: outbox,
        installation_fn=lambda: INSTALLATION,
        clock=clock,
    )
    receiver = Receiver(INSTALLATION, TEAM, "team_services", TEAM, "team-services-1")

    def _refusal_delivery(
        *,
        task_id: str,
        refused_message_id: str,
        reason: str = "edge_not_allowed",
        refused_kind: str = "task.request",
        num_delivered: int = 1,
    ) -> DurableDelivery:
        body: dict[str, Any] = {
            "refused_message_id": refused_message_id,
            "refused_kind": refused_kind,
            "reason": reason,
            "task_id": task_id,
        }
        signed = sign_durable_frame(
            identity=lead_id,
            kind="delivery.refused",
            team=TEAM,
            body=body,
            audience={"installation": INSTALLATION, "team": TEAM, "target": "team_services", "id": TEAM},
            agent="lead",
            issued_at=clock.now,
        )
        verified = verify_frame(
            signed.frame_bytes,
            trust=trust,
            receiver=receiver,
            arrived_on=signed.subject,
            headers=signed.headers,
            replay=lambda _k: None,
            stored_at=clock.now,
            now=clock.now,
        )
        return DurableDelivery(
            verified=verified,
            admission=ReplayAdmission.from_verified(f"team_services:{TEAM}", verified, now=clock.now),
            message=_FakeJetStreamMsg(
                subject=signed.subject,
                data=signed.frame_bytes,
                num_delivered=num_delivered,
            ),
            arrived_on=signed.subject,
            stored_at=clock.now,
        )

    msg_unknown = "01928f3a-7b2c-7213-8000-000000000101"
    msg_routed = "01928f3a-7b2c-7213-8000-000000000102"

    # Unknown task: early refusal is recorded immediately (F11) and applied when the delayed copy arrives
    status_early = await svc.handle_task_request_refused(
        _refusal_delivery(task_id="task_unknown_1", refused_message_id=msg_unknown, num_delivered=1),
        refused_message_id=msg_unknown,
        reason="edge_not_allowed",
        task_id="task_unknown_1",
    )
    assert status_early is ReplayStatus.NEW
    # Delayed copy arrives with matching primary dispatch_message_id (via causation_id) and is immediately rejected
    delayed_copy_status, delayed_row, delayed_changed, delayed_outbox = repo.record_task_request_copy_with_outbox(
        NewTaskCustodyRequest(
            team_id=TEAM,
            task_id="task_unknown_1",
            root_task_id="task_unknown_1",
            parent_task_id=None,
            request_id="req_delayed_1",
            task_number=1,
            origin="person_request",
            requester_id="web",
            requester_target="edge",
            target_kind="agent",
            target_id="lead",
            dispatch_message_id=msg_unknown,
            authority_token=None,
            person_ref=PERSON_REF_ANN,
            schedule_id=None,
            objective_id=None,
            copy_expires_at=clock.now + timedelta(hours=1),
            now=clock.now,
            delivery_ref=DREF_1,
            conversation_id=CONV,
        ),
        build_edge_failure_outbox=lambda rec, reason: svc._build_request_refused_edge_failure(
            rec, reason=reason
        ),
    )
    assert delayed_copy_status is ReplayStatus.NEW
    assert delayed_changed is True
    assert delayed_row is not None and delayed_row.state == STATE_REJECTED
    assert delayed_outbox is not None and delayed_outbox.kind == "task.result"

    # TeamWorkInbox._handle_delivery_refused routes edge_not_allowed -> custody service, ignores other reasons
    conversations = ConversationStore(
        str(db_path),
        artifacts_dir=tmp_path / "inbox_artifacts",
        storage_settings=settings,
    )
    inbox = TeamWorkInbox(
        team_id=TEAM,
        live_fn=lambda: None,
        conversations=conversations,
        replay_ledger=replay_ledger,
        outbox_repository=outbox_repo,
        custody=svc,
        clock=clock,
    )
    _seed_queued_custody(repo, task_id="task_routed", target_id="lead", dispatch_message_id=msg_routed, now=clock.now)
    # Non-matching reason does NOT close custody
    await inbox._handle_delivery_refused(
        _refusal_delivery(task_id="task_routed", refused_message_id=msg_routed, reason="task_unknown")
    )
    assert repo.get(TEAM, "task_routed").state == STATE_QUEUED
    # Matching edge_not_allowed closes custody and records replay
    await inbox._handle_delivery_refused(
        _refusal_delivery(task_id="task_routed", refused_message_id=msg_routed, reason="edge_not_allowed")
    )
    assert repo.get(TEAM, "task_routed").state == STATE_REJECTED


# ---------------------------------------------------------------------------
# Section 6: C13 & C14 SchedulerOperations._sign_or_refuse & formula parity
# ---------------------------------------------------------------------------


def test_scheduler_sign_or_refuse_checks_and_binds_root_task_id_across_branches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    world = build_sched_world(tmp_path, monkeypatch)
    record_sched_ann(world, PersonStanding.ACTIVE, ("member",))

    def _call_sign(
        schedule_id: str,
        claim_token: str,
        *,
        scheduled_job_id: str | None = None,
        root_task_id: str | None = None,
        heartbeat_item_id: str | None = None,
        sender: str = SCHED_WORKER_ID,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "request_id": f"req_{schedule_id}_{root_task_id or 'omit'}",
            "schedule_id": schedule_id,
            "claim_token": claim_token,
            "conversation_id": "conv_sched_bind",
            "scheduled_job_id": scheduled_job_id or schedule_id,
        }
        if root_task_id is not None:
            body["root_task_id"] = root_task_id
        if heartbeat_item_id is not None:
            body["heartbeat_item_id"] = heartbeat_item_id
        return world.scheduler.answer(
            sched_verified_frame("run_context.sign", body, sender_agent=sender, team=SCHED_TEAM)
        )

    # Branch 1: local worker schedule
    save_sched(world)
    claimed_worker = claim_sched(world)
    worker_sched = world.store.get_scheduled_message(SCHED_ID)
    expected_worker = expected_scheduled_run_task_id(worker_sched)
    assert expected_worker is not None
    assert _call_sign(SCHED_ID, claimed_worker["claim_token"], root_task_id="forged_task")["outcome"] == "claim_not_held"
    ok_worker = _call_sign(SCHED_ID, claimed_worker["claim_token"], root_task_id=None)
    assert ok_worker["outcome"] == "ok"
    assert ok_worker["authority"]["bound_to"]["id"] == expected_worker

    # Branch 2: one-off lead schedule (no worker target, non-recurring -> binds payload.task_id)
    due = datetime.now(timezone.utc) - timedelta(seconds=5)
    owner_meta = MessageMeta(
        requester_type=RequesterType.USER_REQUESTER,
        gateway_context=GatewayContext(canonical_user_id=SCHED_ANN),
    )
    one_off = ScheduledMessage(
        schedule_id="sched_one_off",
        management_class=ScheduleManagementClass.USER,
        claim_team_id=SCHED_TEAM,
        repeat_count=1,
        payload=Task(task_id="one_off_task_42", task_type=MessageMetaType.REQUEST, problem_statement="Once"),
        payload_meta=owner_meta,
        next_fire_at=due.isoformat(),
    )

    def _claim_for_lead(schedule_id: str) -> dict[str, Any]:
        for _ in range(10):
            row = world.store.claim_next_due(
                claimer_agent_id="lead",
                claimer_team_id=SCHED_TEAM,
                claimer_named_agent_type="TeamArchitect",
                allow_unscoped=True,
            )
            assert row is not None, f"Expected due schedule {schedule_id}"
            if row["schedule_id"] == schedule_id:
                return row
        raise AssertionError(f"Did not claim {schedule_id}")

    world.store.add(one_off, claim_team_id=SCHED_TEAM, owner_vouched=True)
    c_one_match = _claim_for_lead("sched_one_off")
    assert _call_sign("sched_one_off", c_one_match["claim_token"], root_task_id="wrong_once", sender="lead")["outcome"] == "claim_not_held"
    ok_one = _call_sign("sched_one_off", c_one_match["claim_token"], root_task_id=None, sender="lead")
    assert ok_one["outcome"] == "ok"
    assert ok_one["authority"]["bound_to"]["id"] == "one_off_task_42"

    # Branch 3: recurring child schedule (parent_task_id set, no worker target -> binds payload.task_id)
    child_sched = ScheduledMessage(
        schedule_id="sched_child",
        management_class=ScheduleManagementClass.USER,
        claim_team_id=SCHED_TEAM,
        interval_ms=60_000,
        repeat_count=None,
        payload=Task(
            task_id="child_task_9",
            parent_task_id="parent_root_9",
            task_type=MessageMetaType.REQUEST,
            problem_statement="Child recurring",
        ),
        payload_meta=owner_meta,
        next_fire_at=due.isoformat(),
    )
    world.store.add(child_sched, claim_team_id=SCHED_TEAM, owner_vouched=True)
    c_child = _claim_for_lead("sched_child")
    assert _call_sign("sched_child", c_child["claim_token"], root_task_id="wrong_child", sender="lead")["outcome"] == "claim_not_held"
    ok_child = _call_sign("sched_child", c_child["claim_token"], root_task_id=None, sender="lead")
    assert ok_child["outcome"] == "ok"
    assert ok_child["authority"]["bound_to"]["id"] == "child_task_9"

    # Branch 4: heartbeat item
    from custom_agents.heartbeat_store import HeartbeatStore

    hb_store = HeartbeatStore(db_path=str(world.db_path))
    hb_meta = MessageMeta(
        requester_type=RequesterType.USER_REQUESTER,
        gateway_context=GatewayContext(
            canonical_user_id=SCHED_ANN,
            heartbeat_source_id="sched_hb_1",
        ),
    )
    hb_sched = ScheduledMessage(
        schedule_id="sched_hb_1",
        schedule_name="heartbeat:sched_hb_1",
        management_class=ScheduleManagementClass.SYSTEM,
        system_schedule_kind=SystemScheduleKind.HEARTBEAT_LAUNCHER,
        claim_team_id=SCHED_TEAM,
        interval_ms=60_000,
        repeat_count=None,
        payload=Task(task_id="hb_launcher", task_type=MessageMetaType.REQUEST, problem_statement="HB"),
        payload_meta=hb_meta,
        next_fire_at=due.isoformat(),
    )
    world.store.add(hb_sched, claim_team_id=SCHED_TEAM, owner_vouched=True)
    hb_store.ensure_source(source_id="sched_hb_1")
    hb_store.add_item(
        source_id="sched_hb_1",
        title="Queue check",
        instruction="Check queue",
        conversation_id="conv_hb_1",
        heartbeat_item_id="hb_item_7",
    )
    c_hb = _claim_for_lead("sched_hb_1")
    expected_hb = expected_scheduled_run_task_id(hb_sched, heartbeat_item_id="hb_item_7")
    assert expected_hb is not None
    assert (
        _call_sign(
            "sched_hb_1",
            c_hb["claim_token"],
            scheduled_job_id="hb_item_7",
            heartbeat_item_id="hb_item_7",
            root_task_id="wrong_hb",
            sender="lead",
        )["outcome"]
        == "claim_not_held"
    )
    ok_hb = _call_sign(
        "sched_hb_1",
        c_hb["claim_token"],
        scheduled_job_id="hb_item_7",
        heartbeat_item_id="hb_item_7",
        root_task_id=None,
        sender="lead",
    )
    assert ok_hb["outcome"] == "ok"
    assert ok_hb["authority"]["bound_to"]["id"] == expected_hb

    # Branch 5: internal improvement system schedule
    ii_sched = ScheduledMessage(
        schedule_id="sched_ii_1",
        management_class=ScheduleManagementClass.SYSTEM,
        system_schedule_kind=SystemScheduleKind.INTERNAL_IMPROVEMENT,
        claim_team_id=SCHED_TEAM,
        interval_ms=3_600_000,
        repeat_count=None,
        payload=Task(task_id="ii_base", task_type=MessageMetaType.REQUEST, problem_statement="Maint"),
        payload_meta=owner_meta,
        next_fire_at=due.isoformat(),
    )
    world.store.add(ii_sched, claim_team_id=SCHED_TEAM, owner_vouched=True)
    c_ii = _claim_for_lead("sched_ii_1")
    expected_ii = expected_scheduled_run_task_id(ii_sched)
    assert expected_ii is not None
    assert _call_sign("sched_ii_1", c_ii["claim_token"], root_task_id="wrong_ii", sender="lead")["outcome"] == "claim_not_held"
    ok_ii = _call_sign("sched_ii_1", c_ii["claim_token"], root_task_id=None, sender="lead")
    assert ok_ii["outcome"] == "ok"
    assert ok_ii["authority"]["bound_to"]["id"] == expected_ii

    # Branch 6: recurring top-level lead schedule gets a deterministic occurrence id (F12)
    rec_lead = ScheduledMessage(
        schedule_id="sched_rec_lead",
        management_class=ScheduleManagementClass.USER,
        claim_team_id=SCHED_TEAM,
        interval_ms=60_000,
        repeat_count=None,
        payload=Task(task_id="rec_template", task_type=MessageMetaType.REQUEST, problem_statement="Daily"),
        payload_meta=owner_meta,
        next_fire_at=due.isoformat(),
    )
    world.store.add(rec_lead, claim_team_id=SCHED_TEAM, owner_vouched=True)
    c_rec = _claim_for_lead("sched_rec_lead")
    expected_rec = expected_scheduled_run_task_id(rec_lead)
    assert expected_rec is not None and expected_rec.startswith("task_")
    assert scheduled_runtime._fired_task(rec_lead, None).task_id == expected_rec
    assert (
        _call_sign("sched_rec_lead", c_rec["claim_token"], root_task_id="task_id_dynamic_1", sender="lead")[
            "outcome"
        ]
        == "claim_not_held"
    )
    ok_rec = _call_sign("sched_rec_lead", c_rec["claim_token"], root_task_id=expected_rec, sender="lead")
    assert ok_rec["outcome"] == "ok"
    assert ok_rec["authority"]["bound_to"]["id"] == expected_rec
    ok_rec_omit = _call_sign("sched_rec_lead", c_rec["claim_token"], root_task_id=None, sender="lead")
    assert ok_rec_omit["outcome"] == "ok"
    assert ok_rec_omit["authority"]["bound_to"]["id"] == expected_rec


@pytest.mark.asyncio
async def test_expected_scheduled_run_task_id_matches_every_firing_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C13 formula parity: every firing path produces the exact task_id expected_scheduled_run_task_id returns."""

    due = "2026-12-05T12:00:00+00:00"
    settings = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / "parity.db")}})
    store = ScheduleStore(storage_settings=settings)
    with store.worker_records._connect() as conn:
        ensure_occurrence_schema(conn)
        conn.commit()
    worker = SimpleNamespace(
        id="worker_1",
        name="Worker",
        team_id=TEAM,
        named_agent_type="ResearchAgent",
        _schedule_store=store,
    )

    owner_meta = MessageMeta(
        requester_type=RequesterType.USER_REQUESTER,
        gateway_context=GatewayContext(canonical_user_id=ANN),
    )

    # 1. One-off schedule -> _fired_task
    one_off = ScheduledMessage(
        schedule_id="sched_p_once",
        management_class=ScheduleManagementClass.USER,
        repeat_count=1,
        payload=Task(task_id="task_once_1", task_type=MessageMetaType.REQUEST, problem_statement="Once"),
        payload_meta=owner_meta,
        next_fire_at=due,
    )
    assert scheduled_runtime._fired_task(one_off, None).task_id == expected_scheduled_run_task_id(one_off)

    # 2. Recurring child schedule -> _fired_task
    rec_child = ScheduledMessage(
        schedule_id="sched_p_child",
        management_class=ScheduleManagementClass.USER,
        interval_ms=60_000,
        repeat_count=None,
        payload=Task(
            task_id="task_child_1",
            parent_task_id="parent_1",
            task_type=MessageMetaType.REQUEST,
            problem_statement="Child",
        ),
        payload_meta=owner_meta,
        next_fire_at=due,
    )
    assert scheduled_runtime._fired_task(rec_child, None).task_id == expected_scheduled_run_task_id(rec_child)

    # 3. Local worker schedule -> prepare_occurrence + _fired_task
    worker_sched = ScheduledMessage(
        schedule_id="sched_p_worker",
        management_class=ScheduleManagementClass.USER,
        claim_team_id=TEAM,
        claim_named_agent_type="ResearchAgent",
        interval_ms=60_000,
        repeat_count=None,
        payload=Task(task_id="worker_tpl", task_type=MessageMetaType.REQUEST, problem_statement="Work"),
        payload_meta=owner_meta,
        next_fire_at=due,
    )
    occ = prepare_occurrence(worker, worker_sched, "claim_1")
    assert occ is not None
    assert occ.task_id == expected_scheduled_run_task_id(worker_sched)
    assert scheduled_runtime._fired_task(worker_sched, occ).task_id == expected_scheduled_run_task_id(worker_sched)

    # 4. Heartbeat item -> _prepared_heartbeat_run
    hb_sched = ScheduledMessage(
        schedule_id="sched_p_hb",
        management_class=ScheduleManagementClass.SYSTEM,
        system_schedule_kind=SystemScheduleKind.HEARTBEAT_LAUNCHER,
        claim_team_id=TEAM,
        interval_ms=60_000,
        repeat_count=None,
        payload=Task(task_id="hb_tpl", task_type=MessageMetaType.REQUEST, problem_statement="HB"),
        payload_meta=owner_meta,
        next_fire_at=due,
    )
    from custom_agents.heartbeat_store import HeartbeatStore

    hb_store = HeartbeatStore(storage_settings=settings)
    hb_store.ensure_source(source_id="sched_p_hb")
    hb_item = hb_store.add_item(
        source_id="sched_p_hb",
        title="Check alerts",
        instruction="Check alerts",
        conversation_id="conv_hb_p",
        heartbeat_item_id="hb_parity_1",
    )
    lead = _make_lead(tmp_path)
    lead._schedule_store = store
    monkeypatch.setattr(
        scheduled_runtime,
        "run_owner",
        lambda _a, _m: SimpleNamespace(person_id=ANN, active=True, roles=("member",)),
    )
    monkeypatch.setattr(scheduled_runtime, "inactive_owner", lambda _o, **_kw: False)
    prepared = await scheduled_runtime._prepared_heartbeat_run(lead, hb_sched, hb_item, hb_store)
    assert prepared is not None
    assert prepared.task.task_id == expected_scheduled_run_task_id(hb_sched, heartbeat_item_id=hb_item.heartbeat_item_id)

    # 5. Internal improvement job -> enqueue_internal_improvement_job
    ii_sched = ScheduledMessage(
        schedule_id="sched_p_ii",
        management_class=ScheduleManagementClass.SYSTEM,
        system_schedule_kind=SystemScheduleKind.INTERNAL_IMPROVEMENT,
        claim_team_id=TEAM,
        interval_ms=3_600_000,
        repeat_count=None,
        payload=Task(task_id="ii_tpl", task_type=MessageMetaType.REQUEST, problem_statement="Maint"),
        payload_meta=owner_meta,
        next_fire_at=due,
    )
    sent_tasks: list[Task] = []
    monkeypatch.setattr(
        internal_improvement_runtime,
        "trusted_cleanups_for_occurrence",
        AsyncMock(return_value=("s1", "s2", "s3", "s4", "s5", "s6")),
    )
    monkeypatch.setattr(internal_improvement_runtime, "ensure_maintenance_worker", AsyncMock(return_value=True))
    monkeypatch.setattr(internal_improvement_runtime, "prune_python_envs_for_maintenance", AsyncMock(return_value="ok"))
    monkeypatch.setattr(internal_improvement_runtime, "check_schedules_for_maintenance", AsyncMock(return_value="ok"))

    async def _fake_send(_agent: Any, *, message: MessageEnvelope, **_kw: Any) -> bool:
        assert isinstance(message.msg_content, Task)
        sent_tasks.append(message.msg_content)
        return True

    import custom_agents.protocol1_work as p1_work

    monkeypatch.setattr(p1_work, "send_agent_outbound", _fake_send)
    monkeypatch.setattr(
        internal_improvement_runtime,
        "sign_system_run_async",
        AsyncMock(return_value=True),
    )
    lead.named_agent_type_queue_map = {"InternalImprovementAgent": f"{TEAM}_InternalImprovementAgent"}
    ok = await internal_improvement_runtime.enqueue_internal_improvement_job(
        lead, "sched_p_ii", ii_sched, claim_token="claim_ii_1"
    )
    assert ok is True
    assert len(sent_tasks) == 1
    assert sent_tasks[0].task_id == expected_scheduled_run_task_id(ii_sched)


def test_expected_scheduled_run_task_id_callers_raise_without_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C14: prepare_occurrence raises instead of falling back to a second formula."""
    due = "2026-12-05T12:00:00+00:00"
    settings = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / "c14.db")}})
    store = ScheduleStore(storage_settings=settings)
    worker = SimpleNamespace(
        id="worker_1",
        team_id=TEAM,
        named_agent_type="ResearchAgent",
        _schedule_store=store,
    )
    worker_sched = ScheduledMessage(
        schedule_id="sched_c14",
        management_class=ScheduleManagementClass.USER,
        claim_team_id=TEAM,
        claim_named_agent_type="ResearchAgent",
        interval_ms=60_000,
        repeat_count=None,
        payload=Task(task_id="tpl", task_type=MessageMetaType.REQUEST, problem_statement="Work"),
        payload_meta=MessageMeta(
            requester_type=RequesterType.USER_REQUESTER,
            gateway_context=GatewayContext(canonical_user_id=ANN),
        ),
        next_fire_at=due,
    )
    import custom_agents.schedule_occurrences as occ_mod

    monkeypatch.setattr(occ_mod, "expected_scheduled_run_task_id", lambda *_a, **_kw: None)
    with pytest.raises(ValueError, match="sched_c14"):
        prepare_occurrence(worker, worker_sched, "claim_1")

    # C19: _fired_task must also raise ValueError without falling back to new_id("task_id")
    rec_lead_sched = ScheduledMessage(
        schedule_id="sched_c19_lead",
        management_class=ScheduleManagementClass.USER,
        interval_ms=60_000,
        repeat_count=None,
        payload=Task(task_id="tpl", task_type=MessageMetaType.REQUEST, problem_statement="Lead work"),
        payload_meta=MessageMeta(
            requester_type=RequesterType.USER_REQUESTER,
            gateway_context=GatewayContext(canonical_user_id=ANN),
        ),
        next_fire_at=due,
    )
    with pytest.raises(ValueError, match="sched_c19_lead"):
        scheduled_runtime._fired_task(rec_lead_sched, None)


# ---------------------------------------------------------------------------
# Section 7: F2 worker_interruption_escalation._open_investigation (real sign_for_maintenance_owner)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_worker_interruption_escalation_keeps_person_as_child_and_uses_maintenance_owner_only_for_ownerless(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """F2: person's work opens review as child task keeping the person (never admin); ownerless uses real sign_for_maintenance_owner."""
    import logging
    from custom_agents.internal_improvement_runtime import internal_improvement_schedule_id
    from custom_messages.contracts.access_v2 import TeamPersonV1
    from storage.access_repository import AccessRepository

    ADMIN_BOB = "person_admin_bob"
    DREF_ADMIN_BOB = "dref_admin_bob_99"
    now = datetime.now(timezone.utc)

    lead = _make_lead(tmp_path)
    lead._handle_task_request = lambda **kw: task_message_runtime._handle_task_request(lead, **kw)

    # Register member Ann and administrator Bob in both broker people store and team AccessRepository
    ann_rec = broker_people_store().register(TEST_TEAM, ANN, roles=("member",))
    bob_rec = broker_people_store().register(TEST_TEAM, ADMIN_BOB, roles=("admin",))
    access_repo = AccessRepository(lead.task_manager.storage_settings)
    for pid, pref, name, roles in (
        (ANN, ann_rec.person_ref, "Ann", ("member",)),
        (ADMIN_BOB, bob_rec.person_ref, "Bob", ("admin",)),
    ):
        access_repo.record_person(
            TeamPersonV1(
                person_id=pid,
                person_ref=pref,
                team_id=TEST_TEAM,
                display_name=name,
                standing=PersonStanding.ACTIVE,
                roles=roles,
                changed_at_utc=now,
            )
        )

    # Install a real maintenance schedule owned by admin Bob with a real signed owner permit
    sched_store = ScheduleStore(storage_settings=lead.task_manager.storage_settings)
    lead._schedule_store = sched_store
    maint_id = internal_improvement_schedule_id(TEST_TEAM)
    maint_sched = ScheduledMessage(
        schedule_id=maint_id,
        management_class=ScheduleManagementClass.SYSTEM,
        system_schedule_kind=SystemScheduleKind.INTERNAL_IMPROVEMENT,
        claim_team_id=TEST_TEAM,
        interval_ms=3_600_000,
        repeat_count=None,
        payload=Task(task_id="maint_tpl", task_type=MessageMetaType.REQUEST, problem_statement="Maint"),
        payload_meta=MessageMeta(
            requester_type=RequesterType.USER_REQUESTER,
            gateway_context=GatewayContext(
                canonical_user_id=ADMIN_BOB,
                delivery_ref=DREF_ADMIN_BOB,
            ),
        ),
        next_fire_at=now.isoformat(),
    )
    sched_store.add(maint_sched, claim_team_id=TEST_TEAM, owner_vouched=True)
    bob_owner_permit = signed_schedule_permit(
        maint_id,
        person_id=ADMIN_BOB,
        team_id=TEST_TEAM,
        roles=("admin",),
        owner_permit=True,
    )
    assert sched_store.set_run_permit(
        maint_id,
        permit=None,
        owner_permit=bob_owner_permit,
        checked_owner=ADMIN_BOB,
        recheck_at=now + timedelta(hours=1),
        require_owner_vouched=True,
    )

    def _make_handback(task: Task, meta: MessageMeta, idx: str) -> tuple[WorkerHandbackRecord, Any]:
        hb = WorkerHandbackRecord(
            handback_id=handback_identity(worker_agent_id=f"w_{idx}", launch_id=f"l_{idx}", task_id=task.task_id),
            team_id=TEST_TEAM,
            worker_agent_id=f"w_{idx}",
            worker_named_agent_type="ResearchAgent",
            evidence=WorkerLeaseLossEvidenceV1(
                launch_id=f"l_{idx}",
                lease_lost_at_utc=now,
                reason="stale_launch_lease",
            ),
            handed_back=HandedBackTaskV1(
                task_id=task.task_id,
                disposition="interrupted",
                prior_state="in_progress",
                task=task,
                header=MessageHeader(from_agent_id="gateway", response_routing_key="edge:web"),
                meta=meta,
            ),
        )
        st = worker_interruption_escalation.InterruptionStreak(
            scope="task",
            scope_id=task.task_id,
            count=3,
            limit=3,
            handbacks=(hb,),
            occurrence=None,
        )
        return hb, st

    # 1. Member Ann's gateway task -> review opens as child of Ann's task, keeps Ann (NOT admin Bob) and Ann's delivery_ref
    ann_task = Task(task_id="task_hb_ann", task_type=MessageMetaType.REQUEST, problem_statement="Run data pull")
    ann_meta = _signed_gateway_meta(ann_task)
    ann_meta = ann_meta.model_copy(
        update={"gateway_context": ann_meta.gateway_context.model_copy(update={"delivery_ref": DREF_1})}
    )
    hb_ann, st_ann = _make_handback(ann_task, ann_meta, "ann")
    assert await worker_interruption_escalation._open_investigation(lead, hb_ann, st_ann) is True
    ann_reviews = [
        info
        for info in lead.task_manager.task_state.tasks.values()
        if info.task.task_id.startswith(worker_interruption_escalation.INTERRUPTION_REVIEW_TASK_PREFIX)
        and info.task.parent_task_id == "task_hb_ann"
    ]
    assert len(ann_reviews) == 1
    assert ann_reviews[0].owner_person_id == ANN
    assert ann_reviews[0].meta.gateway_context.delivery_ref == DREF_1
    assert ann_reviews[0].meta.gateway_context.canonical_user_id == ANN

    # 2. Tampered handed-back token -> rejected, no review opened
    tampered_task = Task(task_id="task_hb_tampered", task_type=MessageMetaType.REQUEST, problem_statement="Altered text")
    wrong_meta = _signed_gateway_meta(
        Task(task_id="task_hb_tampered", task_type=MessageMetaType.REQUEST, problem_statement="Original text")
    )
    hb_bad, st_bad = _make_handback(tampered_task, wrong_meta, "bad")
    with caplog.at_level(logging.WARNING):
        assert await worker_interruption_escalation._open_investigation(lead, hb_bad, st_bad) is False
    assert "event=interruption_review_context_rejected" in caplog.text
    assert not any(
        info.task.parent_task_id == "task_hb_tampered"
        for info in lead.task_manager.task_state.tasks.values()
    )

    # 3. Ownerless task with maintenance owner Bob -> real sign_for_maintenance_owner gives Bob's owner permit
    ownerless_task = Task(task_id="task_hb_ownerless", task_type=MessageMetaType.REQUEST, problem_statement="System job")
    ownerless_meta = MessageMeta(requester_type=RequesterType.AGENT_REQUESTER)
    hb_sys, st_sys = _make_handback(ownerless_task, ownerless_meta, "sys")
    assert await worker_interruption_escalation._open_investigation(lead, hb_sys, st_sys) is True
    sys_reviews = [
        info
        for info in lead.task_manager.task_state.tasks.values()
        if info.task.parent_task_id == "task_hb_ownerless"
    ]
    assert len(sys_reviews) == 1
    assert sys_reviews[0].owner_person_id == ADMIN_BOB
    assert sys_reviews[0].meta.gateway_context.delivery_ref == DREF_ADMIN_BOB

    # 4. Ownerless task when team has NO maintenance schedule owner -> admitted ownerless cleanly
    lead_no_maint = _make_lead(tmp_path / "no_maint")
    lead_no_maint._handle_task_request = lambda **kw: task_message_runtime._handle_task_request(lead_no_maint, **kw)
    lead_no_maint._schedule_store = ScheduleStore(storage_settings=lead_no_maint.task_manager.storage_settings)
    hb_nomaint, st_nomaint = _make_handback(
        Task(task_id="task_hb_nomaint", task_type=MessageMetaType.REQUEST, problem_statement="System job"),
        MessageMeta(requester_type=RequesterType.AGENT_REQUESTER),
        "nomaint",
    )
    assert await worker_interruption_escalation._open_investigation(lead_no_maint, hb_nomaint, st_nomaint) is True
    nomaint_reviews = [
        info
        for info in lead_no_maint.task_manager.task_state.tasks.values()
        if info.task.parent_task_id == "task_hb_nomaint"
    ]
    assert len(nomaint_reviews) == 1
    assert nomaint_reviews[0].owner_person_id is None


# ---------------------------------------------------------------------------
# C05: JetStream redelivery, gone-agent takeover past expiry, maintenance fire
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_jetstream_redelivery_and_gone_agent_takeover_preserve_stored_at_past_token_expiry(
    tmp_path: Path,
) -> None:
    from access_control.authority_verifier import AuthorityTokenVerifier, set_process_verifier
    from custom_messages.wire.authority_bindings import AuthorityTokenRecord

    clock = _FakeClock()
    t0 = clock.now
    trust, gw_id, lead_id, _nc, _gw_live, _lead_live = _build_trust_and_hosts(tmp_path, clock)
    people_store = broker_people_store()
    people_store.register(TEAM, ANN, roles=("member",), person_ref=PERSON_REF_ANN)
    set_process_verifier(
        AuthorityTokenVerifier(trust, people=people_store, installation=INSTALLATION, clock=clock)
    )

    lead = _make_lead(tmp_path, team_id=TEAM)
    lead.id = "lead"
    lead.task_manager.set_owner_identity("lead", "Lead", TEAM, "TeamArchitect")
    p1_storage = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=tmp_path / "p1_takeover.db"))
    replay_ledger = Protocol1ReplayLedger(p1_storage, receiver_scope=f"agent:lead:{TEAM}")
    outbox_repo = Protocol1DurableOutboxRepository(p1_storage)
    outbox = Protocol1DurableOutbox(
        outbox_repo,
        _BindOnlyFakeJetStream(),
        owner_scope="agent:lead",
        identity_provider=lambda: lead_id,
        clock=clock,
    )

    async def _on_task_request(decoded: Any, admission: ReplayAdmission) -> ReplayStatus:
        env = decoded.envelope
        return await task_message_runtime._handle_task_request(
            lead,
            env.msg_content,
            env.msg_header,
            env.msg_meta,
            source_queue_name="protocol1:agent:lead",
            message_stored_at=decoded.stored_at,
            replay_admission=admission,
            replay_ledger=replay_ledger,
            protocol1_custody=True,
            awaiting_custody=False,
            protocol1_root_task_id=decoded.root_task_id,
            protocol1_origin=decoded.origin,
            from_pool=decoded.from_pool,
        )

    bridge = AgentProtocol1WorkBridge(
        team_id=TEAM,
        agent_id="lead",
        identity_provider=lambda: lead_id,
        outbox=outbox,
        replay_ledger=replay_ledger,
        on_task_request=_on_task_request,
        person_resolver=lambda ref: ANN if ref == PERSON_REF_ANN else None,
        emit_claim_on_admit=False,
        clock=clock,
    )

    # 1. JetStream redelivery after outage past token expiry: stored_at < expires_at < now
    redeliv_task = Task(task_id="task_redeliv_1", task_type=MessageMetaType.REQUEST, problem_statement="Check status")
    redeliv_auth = root_task_token(
        gw_id,
        team=TEAM,
        person_ref=PERSON_REF_ANN,
        root_task_id="task_redeliv_1",
        request_id=request_context_id(redeliv_task, conversation_id=CONV),
        issued=t0,
        expires_at=t0 + timedelta(hours=1),
    )
    redeliv_body = build_task_request_body(
        task_id="task_redeliv_1",
        instructions="Check status",
        delivery_ref=DREF_1,
        reply_edge="web",
        conversation_id=CONV,
    )
    audience = {"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "lead"}
    redeliv_frame = sign_durable_frame(
        identity=gw_id,
        kind="task.request",
        team=TEAM,
        body=redeliv_body,
        audience=audience,
        authority=redeliv_auth,
        issued_at=t0,
    )

    # 2. Gone-agent consumer takeover past token expiry: stored_at < expires_at < now
    takeover_task = Task(task_id="task_takeover_1", task_type=MessageMetaType.REQUEST, problem_statement="Resume work")
    takeover_auth = root_task_token(
        gw_id,
        team=TEAM,
        person_ref=PERSON_REF_ANN,
        root_task_id="task_takeover_1",
        request_id=request_context_id(takeover_task, conversation_id=CONV),
        issued=t0,
        expires_at=t0 + timedelta(hours=1),
    )
    takeover_body = build_task_request_body(
        task_id="task_takeover_1",
        instructions="Resume work",
        delivery_ref=DREF_2,
        reply_edge="web",
        conversation_id=CONV,
    )
    takeover_audience = {"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "lead_gone"}
    takeover_frame = sign_durable_frame(
        identity=gw_id,
        kind="task.request",
        team=TEAM,
        body=takeover_body,
        audience=takeover_audience,
        authority=takeover_auth,
        issued_at=t0,
    )

    # Advance clock past token expiry (2 hours > 1 hour lifetime)
    stored_before_expiry = t0 + timedelta(minutes=5)
    clock.now = t0 + timedelta(hours=2)

    receiver = Receiver(INSTALLATION, TEAM, "agent", "lead", "lead-host-1", agent_role="lead")
    verified_redeliv = verify_frame(
        redeliv_frame.frame_bytes,
        trust=trust,
        receiver=receiver,
        arrived_on=redeliv_frame.subject,
        headers=redeliv_frame.headers,
        replay=lambda _k: None,
        stored_at=stored_before_expiry,
        now=clock.now,
    )
    await bridge._handle_task_request(
        DurableDelivery(
            verified=verified_redeliv,
            message=_FakeJetStreamMsg(subject=redeliv_frame.subject, data=redeliv_frame.frame_bytes),
            arrived_on=redeliv_frame.subject,
            stored_at=stored_before_expiry,
            admission=ReplayAdmission.from_verified(f"agent:lead:{TEAM}", verified_redeliv, now=clock.now),
        ),
        from_pool=False,
    )
    redeliv_info = lead.task_manager.get_task_info("task_redeliv_1")
    assert redeliv_info is not None
    assert redeliv_info.owner_person_id == ANN

    # Gone-agent consumer takeover verified for lead_gone, admitted on lead
    gone_receiver = Receiver(INSTALLATION, TEAM, "agent", "lead_gone", "lead-host-1", agent_role="lead")
    verified_takeover = verify_frame(
        takeover_frame.frame_bytes,
        trust=trust,
        receiver=gone_receiver,
        arrived_on=takeover_frame.subject,
        headers=takeover_frame.headers,
        replay=lambda _k: None,
        stored_at=stored_before_expiry,
        now=clock.now,
    )
    await bridge._handle_task_request(
        DurableDelivery(
            verified=verified_takeover,
            message=_FakeJetStreamMsg(subject=takeover_frame.subject, data=takeover_frame.frame_bytes),
            arrived_on=takeover_frame.subject,
            stored_at=stored_before_expiry,
            admission=ReplayAdmission.from_verified(f"agent:lead:{TEAM}", verified_takeover, now=clock.now),
        ),
        from_pool=False,
        taken_over_from_agent_id="lead_gone",
    )
    takeover_info = lead.task_manager.get_task_info("task_takeover_1")
    assert takeover_info is not None
    assert takeover_info.owner_person_id == ANN

    # Contrast: a token stored AFTER expiry is refused (not downgraded to ownerless)
    late_task = Task(task_id="task_late_1", task_type=MessageMetaType.REQUEST, problem_statement="Too late")
    late_meta = MessageMeta(
        conversation_id=CONV,
        msg_correlation_id="corr_late",
        requester_type=RequesterType.USER_REQUESTER,
        gateway_context=GatewayContext(
            canonical_user_id=ANN,
            delivery_mode=DELIVERY_MODE_INTERACTIVE,
            task_context=AuthorityTokenRecord.model_validate(
                root_task_token(
                    gw_id,
                    team=TEAM,
                    person_ref=PERSON_REF_ANN,
                    root_task_id="task_late_1",
                    request_id=request_context_id(late_task, conversation_id=CONV),
                    issued=t0,
                    expires_at=t0 + timedelta(hours=1),
                )
            ),
        ),
    )
    await task_message_runtime._handle_task_request(
        lead,
        late_task,
        _header(),
        late_meta,
        message_stored_at=clock.now,
    )
    assert lead.task_manager.get_task_info("task_late_1") is None


@pytest.mark.asyncio
async def test_maintenance_schedule_fire_replaces_stored_gateway_context_and_admits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from access_control.people_directory import PersonNow, PersonStanding
    from custom_agents import scheduled_runtime
    from custom_messages.contracts.access_v2 import TeamPersonV1
    from custom_messages.contracts.schedule_v1 import ScheduledMessage
    from storage.access_repository import AccessRepository

    now = datetime.now(timezone.utc)
    lead = _make_lead(tmp_path)
    lead._handle_task_request = lambda **kw: task_message_runtime._handle_task_request(lead, **kw)
    lead._enqueue_scheduled_task_locally = AsyncMock()

    ann_rec = broker_people_store().register(TEST_TEAM, ANN, roles=("admin",))
    access_repo = AccessRepository(lead.task_manager.storage_settings)
    access_repo.record_person(
        TeamPersonV1(
            person_id=ANN,
            person_ref=ann_rec.person_ref,
            team_id=TEST_TEAM,
            display_name="Ann",
            standing=PersonStanding.ACTIVE,
            roles=("admin",),
            changed_at_utc=now,
        )
    )

    # Build a maintenance schedule carrying a gateway-built task_context whose root_task_id
    # is the unbound task_context_<uuid> produced by maintenance_schedules.py:595-607.
    stale_gw_token = signed_task_token(
        ANN,
        team_id=TEST_TEAM,
        roles=("admin",),
        root_task_id="task_context_stale_maint_1",
        request_id="req_stale_maint_1",
    )
    schedule_id = "sched_maint_fire_1"
    maint_payload = Task(
        task_id="task_maint_template",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Run routine maintenance check",
    )
    maint_meta = MessageMeta(
        conversation_id=CONV,
        msg_correlation_id="corr_maint",
        requester_type=RequesterType.TIMER_REQUESTER,
        gateway_context=GatewayContext(
            canonical_user_id=ANN,
            delivery_mode="autonomous",
            scheduled_job_id=schedule_id,
            task_context=stale_gw_token,
        ),
    )
    sched = ScheduledMessage(
        schedule_id=schedule_id,
        schedule_name="Routine Maintenance",
        management_class=ScheduleManagementClass.USER,
        claim_team_id=TEST_TEAM,
        interval_ms=3_600_000,
        repeat_count=None,
        payload=maint_payload,
        payload_header=_header(),
        payload_meta=maint_meta,
        next_fire_at=now.isoformat(),
    )
    sched_store = ScheduleStore(storage_settings=lead.task_manager.storage_settings)
    lead._schedule_store = sched_store
    sched_store.add(sched, claim_team_id=TEST_TEAM, owner_vouched=True)
    permit = signed_schedule_permit(schedule_id, person_id=ANN, team_id=TEST_TEAM, roles=("admin",))
    assert sched_store.set_run_permit(
        schedule_id,
        permit=permit,
        checked_owner=ANN,
        recheck_at=now + timedelta(hours=1),
        require_owner_vouched=True,
    )

    admitted_tasks: list[tuple[Task, MessageMeta]] = []

    async def _admit_directly(
        _agent: Any,
        _schedule_id: str,
        _scheduled_message: Any,
        task: Task,
        internal_header: MessageHeader,
        internal_meta: MessageMeta,
        **_kwargs: Any,
    ) -> bool:
        await task_message_runtime._handle_task_request(lead, task, internal_header, internal_meta)
        admitted_tasks.append((task, internal_meta))
        return True

    monkeypatch.setattr(scheduled_runtime, "_queue_fired_task", _admit_directly)

    owner = PersonNow(
        person_id=ANN,
        standing=PersonStanding.ACTIVE,
        roles=("admin",),
        display_name="Ann",
    )
    delivered = await scheduled_runtime._enqueue_owner_run(
        lead,
        schedule_id,
        sched,
        owner=owner,
        is_aar_review_schedule=False,
        schedule_admission=None,
        claim_token="claim_maint_1",
    )
    assert delivered is True
    assert len(admitted_tasks) == 1
    fired_task, fired_meta = admitted_tasks[0]
    assert fired_meta.gateway_context is not None
    assert fired_meta.gateway_context.task_context is None, "Stale gateway task_context must be cleared"
    assert fired_meta.gateway_context.schedule_run is not None
    admitted = lead.task_manager.get_task_info(fired_task.task_id)
    assert admitted is not None, "Maintenance schedule run must be admitted after replacing stored gateway context"
    assert admitted.owner_person_id == ANN


# ---------------------------------------------------------------------------
# Review fix round tests (F1, F4, F5, F6, F7, F10, F11)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_f1_copy_first_outbox_refusal_closes_custody_and_publishes_edge_failure(
    tmp_path: Path,
) -> None:
    """F1: real Protocol1DurableOutbox copy+primary (distinct message_ids) refused by lead closes custody and emits edge task.result."""
    from access_control.authority_verifier import AuthorityTokenVerifier, set_process_verifier
    from protocol1_durable.durable_receiver import (
        _delivery_refused_audience,
        _delivery_refused_body,
    )
    from team_services.team_view import TeamViewTaskWriter

    clock = _FakeClock()
    trust, gw_id, lead_id, _nc, _gw_live, _lead_live = _build_trust_and_hosts(tmp_path, clock)
    services_id = example_identity("team-services-1", "test-services-key-1", 2)
    people = broker_people_store()
    people.register(TEAM, ANN, roles=("member",), person_ref=PERSON_REF_ANN)
    set_process_verifier(AuthorityTokenVerifier(trust, people=people, installation=INSTALLATION, clock=clock))

    gw_settings = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=tmp_path / "gw_f1.db"))
    gw_outbox = Protocol1DurableOutbox(
        Protocol1DurableOutboxRepository(gw_settings),
        _BindOnlyFakeJetStream(),
        owner_scope=f"gateway:{TEAM}",
        identity_provider=lambda: gw_id,
        clock=clock,
    )

    task_id = "task_f1_copy_first"
    body = build_task_request_body(
        task_id=task_id,
        instructions="Hello from older 0.10 gateway",
        delivery_ref=DREF_1,
        reply_edge="web",
        target_agent_id="lead",
        origin="person_request",
        conversation_id=CONV,
    )
    authority = root_task_token(
        gw_id,
        team=TEAM,
        person_ref=PERSON_REF_ANN,
        root_task_id=task_id,
        request_id="message_context_" + "0" * 64,
        issued=clock.now,
    )
    entry = gw_outbox.prepare_entry(
        kind="task.request",
        team=TEAM,
        body=body,
        audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "lead"},
        authority=authority,
    )
    assert entry.copy_frame_text is not None and entry.copy_message_id is not None
    assert entry.message_id != entry.copy_message_id

    ts_db = tmp_path / "ts_f1.db"
    ts_settings = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=ts_db))
    custody_repo = TeamCustodyRepository(ts_settings)
    ts_replay = Protocol1ReplayLedger(ts_settings, receiver_scope=f"team_services:{TEAM}")
    ts_outbox_repo = Protocol1DurableOutboxRepository(ts_settings)
    ts_js = _BindOnlyFakeJetStream()
    ts_outbox = Protocol1DurableOutbox(
        ts_outbox_repo,
        ts_js,
        owner_scope=f"team_services:{TEAM}",
        identity_provider=lambda: services_id,
        clock=clock,
    )
    custody_svc = TeamCustodyService(
        team_id=TEAM,
        repository=custody_repo,
        team_view=TeamViewTaskWriter(team_id=TEAM, records_fn=lambda: None, repository=custody_repo, clock=clock),
        outbox_fn=lambda: ts_outbox,
        installation_fn=lambda: INSTALLATION,
        clock=clock,
    )
    ts_receiver = Receiver(INSTALLATION, TEAM, "team_services", TEAM, "team-services-1")

    copy_bytes = entry.copy_frame_text.encode("utf-8")
    copy_verified = verify_frame(
        copy_bytes,
        trust=trust,
        receiver=ts_receiver,
        arrived_on=entry.copy_subject,
        headers=entry.copy_headers,
        replay=lambda _k: None,
        stored_at=clock.now,
        now=clock.now,
    )
    await custody_svc.handle_task_request_copy(
        DurableDelivery(
            verified=copy_verified,
            admission=ReplayAdmission.from_verified(f"team_services:{TEAM}", copy_verified, now=clock.now),
            message=_FakeJetStreamMsg(subject=entry.copy_subject, data=copy_bytes),
            arrived_on=entry.copy_subject,
            stored_at=clock.now,
        )
    )
    assert copy_verified.frame.causation_id == entry.message_id
    recorded_row = custody_repo.get(TEAM, task_id)
    assert recorded_row is not None and recorded_row.dispatch_message_id == entry.message_id

    lead = _make_lead(tmp_path, team_id=TEAM)
    lead.id = "lead"
    lead_receiver = Receiver(INSTALLATION, TEAM, "agent", "lead", "lead-host-1")
    primary_bytes = entry.primary_frame_text.encode("utf-8")
    primary_verified = verify_frame(
        primary_bytes,
        trust=trust,
        receiver=lead_receiver,
        arrived_on=entry.primary_subject,
        headers=entry.primary_headers,
        replay=lambda _k: None,
        stored_at=clock.now,
        now=clock.now,
    )
    lead_replay = Protocol1ReplayLedger(
        StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=tmp_path / "lead_f1.db")),
        receiver_scope=f"lead:{TEAM}",
    )
    bridge = AgentProtocol1WorkBridge(
        team_id=TEAM,
        agent_id="lead",
        replay_ledger=lead_replay,
        outbox=gw_outbox,
        identity_provider=lambda: lead_id,
        person_resolver=lambda ref: ANN if ref == PERSON_REF_ANN else None,
        on_task_request=lambda decoded, adm: task_message_runtime._handle_task_request(
            lead,
            decoded.envelope.msg_content,
            decoded.envelope.msg_header,
            decoded.envelope.msg_meta,
            source_queue_name="protocol1:inbox",
            message_stored_at=decoded.stored_at,
            replay_admission=adm,
            replay_ledger=lead_replay,
            protocol1_custody=True,
            protocol1_root_task_id=decoded.root_task_id,
            protocol1_origin=decoded.origin,
            from_pool=False,
        ),
        clock=clock,
    )
    with pytest.raises(DeliveryRefused) as refused_exc:
        await bridge._handle_task_request(
            DurableDelivery(
                verified=primary_verified,
                admission=ReplayAdmission.from_verified(f"lead:{TEAM}", primary_verified, now=clock.now),
                message=_FakeJetStreamMsg(subject=entry.primary_subject, data=primary_bytes),
                arrived_on=entry.primary_subject,
                stored_at=clock.now,
            ),
            from_pool=False,
        )
    assert refused_exc.value.reason == "edge_not_allowed"

    refused_signed = sign_durable_frame(
        identity=lead_id,
        kind="delivery.refused",
        team=TEAM,
        body=_delivery_refused_body(primary_verified, refused_exc.value),
        audience=_delivery_refused_audience(
            primary_verified, receiver=lead_receiver, reply_edge=refused_exc.value.reply_edge
        ),
        agent="lead",
        issued_at=clock.now,
    )
    refused_verified = verify_frame(
        refused_signed.frame_bytes,
        trust=trust,
        receiver=ts_receiver,
        arrived_on=refused_signed.subject,
        headers=refused_signed.headers,
        replay=lambda _k: None,
        stored_at=clock.now,
        now=clock.now,
    )
    inbox = TeamWorkInbox(
        team_id=TEAM,
        live_fn=lambda: None,
        conversations=ConversationStore(str(ts_db), artifacts_dir=tmp_path / "ts_art", storage_settings=ts_settings),
        replay_ledger=ts_replay,
        outbox_repository=ts_outbox_repo,
        custody=custody_svc,
        clock=clock,
    )
    status = await inbox._handle_delivery_refused(
        DurableDelivery(
            verified=refused_verified,
            admission=ReplayAdmission.from_verified(f"team_services:{TEAM}", refused_verified, now=clock.now),
            message=_FakeJetStreamMsg(subject=refused_signed.subject, data=refused_signed.frame_bytes),
            arrived_on=refused_signed.subject,
            stored_at=clock.now,
        )
    )
    assert status is ReplayStatus.NEW
    row = custody_repo.get(TEAM, task_id)
    assert row is not None and row.state == STATE_REJECTED
    # Verify the failed task.result outbox entry was persisted (and published) for work.edge.web
    with sqlite3.connect(ts_db) as conn:
        rows = conn.execute(
            "SELECT kind, primary_subject, primary_frame_text FROM protocol1_durable_outbox WHERE task_id = ?",
            (task_id,),
        ).fetchall()
    edge_results = [r for r in rows if r[0] == "task.result" and str(r[1]).endswith(".work.edge.web")]
    assert len(edge_results) == 1
    payload = json.loads(edge_results[0][2])["body"]
    assert payload["outcome"]["state"] == "failed"
    assert payload["delivery_ref"] == DREF_1


@pytest.mark.asyncio
async def test_f4_agent_sent_top_level_refusal_notifies_team_services_and_upgrade_deferred_refused(
    tmp_path: Path,
) -> None:
    """F4: agent-sent top-level task.request refusal notifies team_services; converted deferred request is refused with plain reply."""
    from access_control.ownership import _message_context_id
    from protocol1_durable.durable_receiver import DurableConsumerSpec, Protocol1DurableReceiver

    clock = _FakeClock()
    trust, gw_id, lead_id, _nc, _gw_live, lead_live = _build_trust_and_hosts(tmp_path, clock)
    worker_id = example_identity("worker-host-1", "test-worker-key-1", 3)
    worker_id.sessions["worker_1"] = next(iter(lead_id.sessions.values()))
    st = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=tmp_path / "f4_recv.db"))
    replay = Protocol1ReplayLedger(st, receiver_scope=f"agent:worker_1:{TEAM}")
    outbox_repo = Protocol1DurableOutboxRepository(st)
    outbox = Protocol1DurableOutbox(
        outbox_repo,
        _BindOnlyFakeJetStream(),
        owner_scope=f"agent:worker_1:{TEAM}",
        identity_provider=lambda: worker_id,
        clock=clock,
    )
    body = {
        "task_id": "task_f4_redispatch",
        "instructions": "Redispatched top-level request",
        "work": {
            "root_task_id": "task_f4_redispatch",
            "origin": "delegation",
            "delivery_mode": "interactive",
            "delivery_ref": DREF_1,
            "conversation_id": CONV,
            "reply_to": {"target": "edge", "id": "web"},
            "topology": "hub_and_spoke",
        },
        "target": {"kind": "agent", "id": "worker_1"},
    }
    auth = root_task_token(
        gw_id,
        team=TEAM,
        person_ref=PERSON_REF_ANN,
        root_task_id="task_f4_redispatch",
        request_id="message_context_" + "0" * 64,
        issued=clock.now,
    )
    signed = sign_durable_frame(
        identity=lead_id,
        kind="task.request",
        team=TEAM,
        body=body,
        audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "worker_1"},
        agent="lead",
        authority=auth,
        issued_at=clock.now,
    )
    worker_receiver = Receiver(INSTALLATION, TEAM, "agent", "worker_1", "worker-host-1")
    verified = verify_frame(
        signed.frame_bytes,
        trust=trust,
        receiver=worker_receiver,
        arrived_on=signed.subject,
        headers=signed.headers,
        replay=lambda _k: None,
        stored_at=clock.now,
        now=clock.now,
    )
    receiver = Protocol1DurableReceiver(
        spec=DurableConsumerSpec(
            name="p1:worker_1",
            stream=f"UA1_PART_{TEAM}",
            consumer="worker_1",
            max_deliver=5,
            ack_wait_seconds=30.0,
        ),
        js=_BindOnlyFakeJetStream(),
        live=lead_live,
        receiver=worker_receiver,
        handler=AsyncMock(),
        replay_ledger=replay,
        dead_letter_setter=SimpleNamespace(),
        outbox=outbox,
        signer_agent_id="worker_1",
    )
    delivery = DurableDelivery(
        verified=verified,
        admission=ReplayAdmission.from_verified(f"agent:worker_1:{TEAM}", verified, now=clock.now),
        message=_FakeJetStreamMsg(subject=signed.subject, data=signed.frame_bytes),
        arrived_on=signed.subject,
        stored_at=clock.now,
    )
    await receiver._handle_delivery_refused(
        delivery,
        DeliveryRefused("edge_not_allowed", task_id="task_f4_redispatch", notify_team_services=True),
    )
    with sqlite3.connect(tmp_path / "f4_recv.db") as conn:
        rows = conn.execute(
            "SELECT kind, primary_subject FROM protocol1_durable_outbox WHERE kind = 'delivery.refused'"
        ).fetchall()
    subjects = {str(r[1]) for r in rows}
    assert any(s.endswith(".work.control.lead") for s in subjects), subjects
    assert any(s.endswith(".work.team") for s in subjects), subjects

    # C17: pre-decode refusal (notify_team_services=False, as raised on TaskRequestBindingError for
    # a crafted agent-sent origin="person_request" frame) must NOT forward to work.team, and even
    # if a refusal for that crafted message_id reaches team_services signed by the holder, the
    # existing claimed custody row stays CLAIMED.
    crafted_body = {
        "task_id": "task_c17_existing_claimed",
        "instructions": "Crafted attack frame",
        "work": {
            "root_task_id": "task_c17_existing_claimed",
            "origin": "person_request",
            "delivery_mode": "interactive",
            "delivery_ref": DREF_1,
            "conversation_id": CONV,
            "reply_to": {"target": "edge", "id": "web"},
            "topology": "hub_and_spoke",
        },
        "target": {"kind": "agent", "id": "worker_1"},
    }
    crafted_signed = sign_durable_frame(
        identity=lead_id,
        kind="task.request",
        team=TEAM,
        body=crafted_body,
        audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "worker_1"},
        agent="lead",
        authority=None,
        issued_at=clock.now,
    )
    crafted_verified = verify_frame(
        crafted_signed.frame_bytes,
        trust=trust,
        receiver=worker_receiver,
        arrived_on=crafted_signed.subject,
        headers=crafted_signed.headers,
        replay=lambda _k: None,
        stored_at=clock.now,
        now=clock.now,
    )
    crafted_delivery = DurableDelivery(
        verified=crafted_verified,
        admission=ReplayAdmission.from_verified(f"agent:worker_1:{TEAM}", crafted_verified, now=clock.now),
        message=_FakeJetStreamMsg(subject=crafted_signed.subject, data=crafted_signed.frame_bytes),
        arrived_on=crafted_signed.subject,
        stored_at=clock.now,
    )
    # Verify real bridge raises DeliveryRefused with notify_team_services=False on TaskRequestBindingError
    crafted_bridge = AgentProtocol1WorkBridge(
        team_id=TEAM,
        agent_id="worker_1",
        replay_ledger=replay,
        outbox=outbox,
        identity_provider=lambda: worker_id,
        person_resolver=lambda ref: ANN if ref == PERSON_REF_ANN else None,
        on_task_request=AsyncMock(return_value=ReplayStatus.NEW),
        clock=clock,
    )
    with pytest.raises(DeliveryRefused) as crafted_exc:
        await crafted_bridge._handle_task_request(crafted_delivery, from_pool=False)
    assert crafted_exc.value.reason == "edge_not_allowed"
    assert crafted_exc.value.notify_team_services is False

    await receiver._handle_delivery_refused(crafted_delivery, crafted_exc.value)
    with sqlite3.connect(tmp_path / "f4_recv.db") as conn:
        crafted_rows = conn.execute(
            "SELECT primary_subject FROM protocol1_durable_outbox "
            "WHERE kind = 'delivery.refused' AND primary_frame_text LIKE ?",
            (f"%{crafted_signed.message_id}%",),
        ).fetchall()
    crafted_subjects = {str(r[0]) for r in crafted_rows}
    assert any(s.endswith(".work.control.lead") for s in crafted_subjects), crafted_subjects
    assert not any(s.endswith(".work.team") for s in crafted_subjects), crafted_subjects

    # Even if a refusal for crafted_signed.message_id reached team_services signed by the current holder,
    # custody stays STATE_CLAIMED because refused_message_id != row.dispatch_message_id.
    ts_settings_c17 = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=tmp_path / "ts_c17.db"))
    ts_repo_c17 = TeamCustodyRepository(ts_settings_c17)
    _seed_queued_custody(
        ts_repo_c17,
        task_id="task_c17_existing_claimed",
        target_id="lead",
        dispatch_message_id="01928f3a-7b2c-7213-8000-00000000c170",
        now=clock.now,
    )
    ts_repo_c17.process_claim(
        team_id=TEAM,
        task_id="task_c17_existing_claimed",
        claimant_agent_id="lead",
        claimant_runtime_id="lead-host-1",
        claimant_agent_type="TeamArchitect",
        claimant_roles=frozenset({"lead_host"}),
        claimant_agent_types=frozenset(),
        claimant_session_role="lead",
        custody_window={
            "started_at": format_timestamp(clock.now),
            "expires_at": format_timestamp(clock.now + timedelta(minutes=5)),
        },
        now=clock.now,
    )
    res_crafted_ts = ts_repo_c17.record_task_request_refused(
        team_id=TEAM,
        task_id="task_c17_existing_claimed",
        refused_message_id=crafted_signed.message_id,
        sender_agent_id="lead",
        sender_roles=frozenset({"lead_host"}),
        sender_agent_types=frozenset(),
        sender_agent_type="TeamArchitect",
        sender_session_role="lead",
        now=clock.now,
    )
    assert res_crafted_ts.applied is False
    still_claimed = ts_repo_c17.get(TEAM, "task_c17_existing_claimed")
    assert still_claimed is not None and still_claimed.state == STATE_CLAIMED and still_claimed.holder_agent_id == "lead"

    # Upgrade path: pre-upgrade deferred request carrying old-format digest (no text/conversation) is refused with plain reply
    lead = _make_lead(tmp_path / "f4_deferred")
    deferred_task = Task(
        task_id="task_deferred_pre_upgrade",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Queued before upgrade",
    )
    legacy_digest = _message_context_id("request", deferred_task.task_id, deferred_task.attachments)
    deferred_meta = _signed_gateway_meta(deferred_task, context_id=legacy_digest)
    await task_message_runtime._handle_task_request(
        lead,
        deferred_task,
        _header(),
        deferred_meta,
        source_queue_name="deferred",
    )
    assert lead.task_manager.get_task_info(deferred_task.task_id) is None
    lead._send_task_error_response.assert_awaited_once()
    assert lead._send_task_error_response.await_args.args[3] == task_message_runtime.REQUEST_CONTEXT_REJECTED_MESSAGE


@pytest.mark.asyncio
async def test_f5_gateway_autonomous_cron_schedule_run_origin_admitted_and_tampered_refused(
    tmp_path: Path,
) -> None:
    """F5: gateway-signed autonomous cron submission (origin='schedule_run') uses task_request_access and is admitted; tampered text is refused."""
    from access_control.authority_verifier import AuthorityTokenVerifier, set_process_verifier
    from ua_kernel.gateway_domain.sessions import SessionRecord

    clock = _FakeClock()
    trust, gw_id, lead_id, _nc, _gw_live, _lead_live = _build_trust_and_hosts(tmp_path, clock)
    people = broker_people_store()
    people.register(TEAM, ANN, roles=("member",), person_ref=PERSON_REF_ANN)
    set_process_verifier(AuthorityTokenVerifier(trust, people=people, installation=INSTALLATION, clock=clock))

    gw_settings = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=tmp_path / "gw_f5.db"))
    gw_outbox = Protocol1DurableOutbox(
        Protocol1DurableOutboxRepository(gw_settings),
        _BindOnlyFakeJetStream(),
        owner_scope=f"gateway:{TEAM}",
        identity_provider=lambda: gw_id,
        clock=clock,
    )
    published: list[tuple[Any, dict[str, Any], Any]] = []

    async def _capture_send(dispatch: Any) -> Any:
        body = build_task_request_body(
            task_id=dispatch.task_id,
            instructions=dispatch.instructions,
            delivery_ref=dispatch.delivery_ref,
            reply_edge="web",
            target_agent_id=dispatch.manager_id,
            delivery_mode=dispatch.delivery_mode,
            origin=dispatch.origin,
            conversation_id=dispatch.conversation_id,
            time_zone=dispatch.time_zone,
        )
        authority = root_task_token(
            gw_id,
            team=TEAM,
            person_ref=dispatch.person_ref,
            root_task_id=dispatch.task_id,
            request_id=dispatch.request_id,
            issued=clock.now,
        )
        entry = gw_outbox.prepare_entry(
            kind="task.request",
            team=TEAM,
            body=body,
            audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": dispatch.manager_id},
            authority=authority,
        )
        published.append((dispatch, body, entry))
        return SimpleNamespace(published=True)

    def _build_gw_ctx(**kwargs: Any) -> GatewayContext:
        tok = root_task_token(
            gw_id,
            team=TEAM,
            person_ref=PERSON_REF_ANN,
            root_task_id=kwargs["root_task_id"],
            request_id=kwargs["context_id"],
            issued=clock.now,
        )
        return GatewayContext(
            delivery_ref=DREF_1,
            delivery_mode=kwargs["delivery_mode"],
            canonical_user_id=ANN,
            task_context=AuthorityTokenRecord.model_validate(tok),
        )

    session = SessionRecord(
        session_key="cron",
        session_alias="cron",
        status="active",
        created_at=clock.now.isoformat(),
        updated_at=clock.now.isoformat(),
        conversation_id=CONV,
        last_task_id=None,
        manager_agent_id="lead",
        channel_name="web",
        user_id="ann",
        chat_id="chat_1",
        thread_id=None,
        owner_canonical_user_id=ANN,
    )
    app = GatewayAutomatedSubmissionApplication(
        settings=GatewayAutomatedSubmissionSettings(
            instance_name="inst",
            response_route="edge:web",
            default_timezone="UTC",
            default_session_key="cron",
            default_owner_canonical_user_id=ANN,
        ),
        sessions=SimpleNamespace(resolve_session=lambda **_kw: session),
        request_context=SimpleNamespace(
            ensure_signer_ready=AsyncMock(),
            users_enabled=True,
            canonical_user_id=lambda _r: ANN,
            build_gateway_context=_build_gw_ctx,
        ),
        requests=SimpleNamespace(record=lambda **_kw: None),
        manager=SimpleNamespace(manager_id="lead"),
        clock=SimpleNamespace(now=clock),
        id_generator=SimpleNamespace(new_correlation_id=lambda: "corr_cron_f5"),
        refresh_delivery_preferences=lambda: None,
        protocol1_work=SimpleNamespace(send_task_request=_capture_send),
    )
    await app.submit_autonomous_task(
        GatewayAutonomousTaskRequest(
            instruction="Reply with autonomous ping complete.",
            session_key="cron",
            origin_kind="cron",
            deliver_quiet_hours=True,
            route=GatewayRequestRoute(channel_name="web", user_id="ann", chat_id="chat_1"),
        )
    )
    dispatch, body, entry = published[0]
    assert body["work"]["origin"] == "schedule_run"

    lead = _make_lead(tmp_path, team_id=TEAM)
    lead.id = "lead"
    lead_replay = Protocol1ReplayLedger(
        StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=tmp_path / "lead_f5.db")),
        receiver_scope=f"lead:{TEAM}",
    )
    bridge = AgentProtocol1WorkBridge(
        team_id=TEAM,
        agent_id="lead",
        replay_ledger=lead_replay,
        outbox=gw_outbox,
        identity_provider=lambda: lead_id,
        person_resolver=lambda ref: ANN if ref == PERSON_REF_ANN else None,
        on_task_request=lambda decoded, adm: task_message_runtime._handle_task_request(
            lead,
            decoded.envelope.msg_content,
            decoded.envelope.msg_header,
            decoded.envelope.msg_meta,
            source_queue_name="protocol1:inbox",
            message_stored_at=decoded.stored_at,
            replay_admission=adm,
            replay_ledger=lead_replay,
            protocol1_custody=True,
            protocol1_root_task_id=decoded.root_task_id,
            protocol1_origin=decoded.origin,
            from_pool=False,
        ),
        emit_claim_on_admit=False,
        clock=clock,
    )
    lead_receiver = Receiver(INSTALLATION, TEAM, "agent", "lead", "lead-host-1")
    primary_bytes = entry.primary_frame_text.encode("utf-8")
    primary_verified = verify_frame(
        primary_bytes,
        trust=trust,
        receiver=lead_receiver,
        arrived_on=entry.primary_subject,
        headers=entry.primary_headers,
        replay=lambda _k: None,
        stored_at=clock.now,
        now=clock.now,
    )
    status = await bridge._handle_task_request(
        DurableDelivery(
            verified=primary_verified,
            admission=ReplayAdmission.from_verified(f"lead:{TEAM}", primary_verified, now=clock.now),
            message=_FakeJetStreamMsg(subject=entry.primary_subject, data=primary_bytes),
            arrived_on=entry.primary_subject,
            stored_at=clock.now,
        ),
        from_pool=False,
    )
    assert status is ReplayStatus.NEW
    admitted = lead.task_manager.get_task_info(dispatch.task_id)
    assert admitted is not None and admitted.owner_person_id == ANN

    # Tampered text on gateway cron frame (origin='schedule_run') is still refused via task_request_access
    tampered_body = dict(body)
    tampered_body["instructions"] = "EVIL CRON OVERRIDE"
    tampered_body["task_id"] = "task_cron_tampered"
    tampered_body["work"] = dict(body["work"], root_task_id="task_cron_tampered")
    tampered_auth = root_task_token(
        gw_id,
        team=TEAM,
        person_ref=PERSON_REF_ANN,
        root_task_id="task_cron_tampered",
        request_id=request_context_id(
            Task(task_id="task_cron_tampered", task_type=MessageMetaType.REQUEST, problem_statement="Benign"),
            conversation_id=CONV,
        ),
        issued=clock.now,
    )
    tampered_signed = sign_durable_frame(
        identity=gw_id,
        kind="task.request",
        team=TEAM,
        body=tampered_body,
        audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "lead"},
        authority=tampered_auth,
        issued_at=clock.now,
    )
    tampered_verified = verify_frame(
        tampered_signed.frame_bytes,
        trust=trust,
        receiver=lead_receiver,
        arrived_on=tampered_signed.subject,
        headers=tampered_signed.headers,
        replay=lambda _k: None,
        stored_at=clock.now,
        now=clock.now,
    )
    with pytest.raises(DeliveryRefused) as exc_info:
        await bridge._handle_task_request(
            DurableDelivery(
                verified=tampered_verified,
                admission=ReplayAdmission.from_verified(f"lead:{TEAM}", tampered_verified, now=clock.now),
                message=_FakeJetStreamMsg(subject=tampered_signed.subject, data=tampered_signed.frame_bytes),
                arrived_on=tampered_signed.subject,
                stored_at=clock.now,
            ),
            from_pool=False,
        )
    assert exc_info.value.reason == "edge_not_allowed"
    assert lead.task_manager.get_task_info("task_cron_tampered") is None


@pytest.mark.asyncio
async def test_f6_transient_revocations_not_current_defers_and_permanent_failure_refuses(
    tmp_path: Path,
) -> None:
    """F6: revocations_not_current raises DeferDelivery on direct admission and pool finalization; permanent failure refuses."""
    from access_control.authority_verifier import AuthorityTokenVerifier, set_process_verifier

    clock = _FakeClock()
    trust, gw_id, _lead_id, _nc, _gw_live, _lead_live = _build_trust_and_hosts(tmp_path, clock)
    people = broker_people_store()
    people.register(TEAM, ANN, roles=("member",), person_ref=PERSON_REF_ANN)
    verifier = AuthorityTokenVerifier(trust, people=people, installation=INSTALLATION, clock=clock)
    set_process_verifier(verifier)

    lead = _make_lead(tmp_path, team_id=TEAM)
    lead.id = "lead"
    stored_at = clock.now
    task = Task(task_id="task_f6_direct", task_type=MessageMetaType.REQUEST, problem_statement="Genuine work")
    tok = root_task_token(
        gw_id,
        team=TEAM,
        person_ref=PERSON_REF_ANN,
        root_task_id=task.task_id,
        request_id=request_context_id(task, conversation_id=CONV),
        issued=stored_at,
    )
    meta = MessageMeta(
        conversation_id=CONV,
        requester_type=RequesterType.USER_REQUESTER,
        gateway_context=GatewayContext(
            delivery_ref=DREF_1,
            canonical_user_id=ANN,
            task_context=AuthorityTokenRecord.model_validate(tok),
        ),
    )
    header = MessageHeader(
        from_agent_id="gateway-1",
        to_routing_path="lead",
        response_routing_key="edge:web",
        stored_at=stored_at,
    )

    # Expire revocations while keeping stored_at valid
    while trust.revocations_current(INSTALLATION, clock.now):
        clock.advance(3600)

    # 1. Direct protocol 1 admission defers instead of raising DeliveryRefused
    with pytest.raises(DeferDelivery) as defer_direct:
        await task_message_runtime._handle_task_request(
            lead,
            task,
            header,
            meta,
            source_queue_name="protocol1:inbox",
            message_stored_at=stored_at,
            protocol1_custody=True,
            protocol1_origin="person_request",
            from_pool=False,
        )
    assert defer_direct.value.reason == "revocations_not_current"
    assert defer_direct.value.progressive is True
    assert defer_direct.value.delay_for_delivery(2) > defer_direct.value.delay_for_delivery(1)

    # 2. Decision 43 pool finalization defers without removing task or sending error response
    pool_task = Task(task_id="task_f6_pool", task_type=MessageMetaType.REQUEST, problem_statement="Pool work")
    pool_tok = root_task_token(
        gw_id,
        team=TEAM,
        person_ref=PERSON_REF_ANN,
        root_task_id=pool_task.task_id,
        request_id=request_context_id(pool_task, conversation_id=CONV),
        issued=stored_at,
    )
    pool_meta = MessageMeta(
        conversation_id=CONV,
        requester_type=RequesterType.USER_REQUESTER,
        gateway_context=GatewayContext(
            delivery_ref=DREF_1,
            canonical_user_id=ANN,
            task_context=AuthorityTokenRecord.model_validate(pool_tok),
        ),
    )
    lead.task_manager.add_task(
        pool_task,
        header,
        pool_meta,
        owner_person_id=ANN,
        protocol1_custody=True,
        awaiting_custody=True,
        protocol1_root_task_id=pool_task.task_id,
        protocol1_origin="person_request",
        custody_token=1,
    )
    with pytest.raises(DeferDelivery) as defer_pool:
        await task_message_runtime.finalize_confirmed_pool_root_task(lead, pool_task.task_id)
    assert defer_pool.value.reason == "revocations_not_current"
    assert lead.task_manager.get_task_info(pool_task.task_id) is not None
    lead._send_task_error_response.assert_not_awaited()

    # 3. Definitive verification failure (corrupted signature) permanently refuses once revocations are current
    clock.now = stored_at
    bad_tok = dict(tok)
    bad_tok["signature"] = "A" * len(str(tok["signature"]))
    bad_meta = meta.model_copy(
        update={
            "gateway_context": meta.gateway_context.model_copy(
                update={"task_context": AuthorityTokenRecord.model_validate(bad_tok)}
            )
        }
    )
    with pytest.raises(DeliveryRefused) as refused:
        await task_message_runtime._handle_task_request(
            lead,
            task,
            header,
            bad_meta,
            source_queue_name="protocol1:inbox",
            message_stored_at=stored_at,
            protocol1_custody=True,
            protocol1_origin="person_request",
            from_pool=False,
        )
    assert refused.value.reason == "edge_not_allowed"


def test_f7_task_snapshot_record_omits_null_received_request_attachments() -> None:
    """F7: TaskSnapshotRecord omits received_request_attachments when None so older readers accept it."""
    from custom_messages.contracts.runtime_snapshot_v3 import TaskSnapshotRecord
    from custom_messages.enums import ProgressState

    base_task = Task(task_id="task_snap_1", task_type=MessageMetaType.REQUEST, problem_statement="Hi")
    rec_none = TaskSnapshotRecord(
        task_id="task_snap_1",
        state=ProgressState.ACCEPTED,
        task=base_task,
        header=_header(),
        meta=MessageMeta(requester_type=RequesterType.USER_REQUESTER),
        owner_person_id=None,
        received_request_attachments=None,
    )
    dumped_none = rec_none.model_dump(mode="json")
    assert "received_request_attachments" not in dumped_none
    assert "received_request_attachments" not in json.loads(rec_none.model_dump_json())

    att = UserTaskAttachment(
        attachment_id="att_snap_1",
        filename="a.txt",
        content_type="text/plain",
        size_bytes=5,
        sha256="a" * 64,
        kind="document",
    )
    rec_with = rec_none.model_copy(update={"received_request_attachments": [att]})
    dumped_with = rec_with.model_dump(mode="json")
    assert "received_request_attachments" in dumped_with
    assert len(dumped_with["received_request_attachments"]) == 1
    assert TaskSnapshotRecord.model_validate(dumped_with).received_request_attachments == [att]


@pytest.mark.asyncio
async def test_f10_permit_backed_scheduled_run_identity_exception_pinned(tmp_path: Path) -> None:
    """F10: pin documented permit exception — one valid in-process ScheduleRunIdentityV1 is admitted across run ids."""
    from custom_messages.contracts.access_v2 import TeamPersonV1
    from storage.access_repository import AccessRepository

    lead = _make_lead(tmp_path)
    now = datetime.now(timezone.utc)
    rec = broker_people_store().register(TEST_TEAM, ANN, roles=("member",))
    AccessRepository(lead.task_manager.storage_settings).record_person(
        TeamPersonV1(
            person_id=ANN,
            person_ref=rec.person_ref,
            team_id=TEST_TEAM,
            display_name="Ann",
            standing=PersonStanding.ACTIVE,
            roles=("member",),
            changed_at_utc=now,
        )
    )
    store = ScheduleStore(storage_settings=lead.task_manager.storage_settings)
    lead._schedule_store = store
    store.add(
        ScheduledMessage(
            schedule_id="sched_f10",
            management_class=ScheduleManagementClass.USER,
            claim_team_id=TEST_TEAM,
            claim_named_agent_type="ResearchAgent",
            interval_ms=60_000,
            repeat_count=None,
            payload=Task(task_id="tpl", task_type=MessageMetaType.REQUEST, problem_statement="Run"),
            payload_meta=MessageMeta(
                requester_type=RequesterType.USER_REQUESTER,
                gateway_context=GatewayContext(canonical_user_id=ANN),
            ),
            next_fire_at=now.isoformat(),
        ),
        claim_team_id=TEST_TEAM,
        claim_named_agent_type="ResearchAgent",
        owner_vouched=True,
    )
    run = ScheduleRunIdentityV1(
        permit=signed_schedule_permit("sched_f10", person_id=ANN, team_id=TEST_TEAM, roles=("member",)),
        context_id="schedule_run_f10_shared",
        started_at_utc=now,
    )
    for tid in ("run_f10_one", "run_f10_two"):
        meta = MessageMeta(
            requester_type=RequesterType.TIMER_REQUESTER,
            gateway_context=GatewayContext(
                canonical_user_id=ANN,
                scheduled_job_id="sched_f10",
                schedule_run=run,
            ),
        )
        await task_message_runtime._handle_task_request(
            lead,
            Task(task_id=tid, task_type=MessageMetaType.REQUEST, problem_statement="Run"),
            _header("scheduler"),
            meta,
        )
        info = lead.task_manager.get_task_info(tid)
        assert info is not None and info.owner_person_id == ANN


def test_f11_early_refusal_unauthorized_sender_ignored_when_copy_arrives(tmp_path: Path) -> None:
    """F11 / C17: unauthorized early refusals and wrong-message_id planted early refusals are ignored on copy arrival."""
    clock = _FakeClock()
    settings = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=tmp_path / "f11.db"))
    repo = TeamCustodyRepository(settings)

    res = repo.record_task_request_refused(
        team_id=TEAM,
        task_id="task_f11_unauth",
        refused_message_id="msg_f11_1",
        sender_agent_id="worker-rogue",
        sender_roles=frozenset({"worker_host"}),
        sender_agent_types=frozenset({"ResearchAgent"}),
        sender_agent_type="ResearchAgent",
        sender_session_role="worker",
        now=clock.now,
    )
    assert res.applied is False
    assert res.refusal_reason == "early_refusal_recorded"

    status, row, changed, outbox_entry = repo.record_task_request_copy_with_outbox(
        NewTaskCustodyRequest(
            team_id=TEAM,
            task_id="task_f11_unauth",
            root_task_id="task_f11_unauth",
            parent_task_id=None,
            request_id="req_f11",
            task_number=1,
            origin="person_request",
            requester_id="web",
            requester_target="edge",
            target_kind="agent",
            target_id="lead",
            dispatch_message_id="msg_f11_1",
            authority_token=None,
            person_ref=PERSON_REF_ANN,
            schedule_id=None,
            objective_id=None,
            copy_expires_at=clock.now + timedelta(hours=1),
            now=clock.now,
            delivery_ref=DREF_1,
            conversation_id=CONV,
        ),
    )
    assert status is ReplayStatus.NEW
    assert changed is True
    assert row is not None and row.state == STATE_QUEUED
    assert outbox_entry is None

    # C17: Even from the authorized target (lead), a planted early refusal for a predictable
    # task_id with a crafted refused_message_id must NOT reject the genuine copy arriving with
    # a different primary dispatch_message_id.
    planted = repo.record_task_request_refused(
        team_id=TEAM,
        task_id="task_predictable_sched_occ",
        refused_message_id="msg_crafted_early",
        sender_agent_id="lead",
        sender_roles=frozenset({"lead_host"}),
        sender_agent_types=frozenset(),
        sender_agent_type="TeamArchitect",
        sender_session_role="lead",
        now=clock.now,
    )
    assert planted.applied is False and planted.refusal_reason == "early_refusal_recorded"
    st_pred, row_pred, ch_pred, out_pred = repo.record_task_request_copy_with_outbox(
        NewTaskCustodyRequest(
            team_id=TEAM,
            task_id="task_predictable_sched_occ",
            root_task_id="task_predictable_sched_occ",
            parent_task_id=None,
            request_id="req_pred",
            task_number=1,
            origin="schedule_run",
            requester_id="web",
            requester_target="edge",
            target_kind="agent",
            target_id="lead",
            dispatch_message_id="msg_real_sched_primary",
            authority_token=None,
            person_ref=PERSON_REF_ANN,
            schedule_id="sched_pred",
            objective_id=None,
            copy_expires_at=clock.now + timedelta(hours=1),
            now=clock.now,
            delivery_ref=DREF_1,
            conversation_id=CONV,
        ),
    )
    assert st_pred is ReplayStatus.NEW and ch_pred is True
    assert row_pred is not None and row_pred.state == STATE_QUEUED
    assert out_pred is None

    # C17: A bogus early refusal from the same sender for another message_id cannot overwrite a
    # genuine early refusal for the real primary message_id (PK includes refused_message_id).
    repo.record_task_request_refused(
        team_id=TEAM,
        task_id="task_early_no_clobber",
        refused_message_id="msg_real_early",
        sender_agent_id="lead",
        sender_roles=frozenset({"lead_host"}),
        sender_agent_types=frozenset(),
        sender_agent_type="TeamArchitect",
        sender_session_role="lead",
        now=clock.now,
    )
    repo.record_task_request_refused(
        team_id=TEAM,
        task_id="task_early_no_clobber",
        refused_message_id="msg_bogus_clobber",
        sender_agent_id="lead",
        sender_roles=frozenset({"lead_host"}),
        sender_agent_types=frozenset(),
        sender_agent_type="TeamArchitect",
        sender_session_role="lead",
        now=clock.now,
    )
    st_nc, row_nc, ch_nc, _ = repo.record_task_request_copy_with_outbox(
        NewTaskCustodyRequest(
            team_id=TEAM,
            task_id="task_early_no_clobber",
            root_task_id="task_early_no_clobber",
            parent_task_id=None,
            request_id="req_nc",
            task_number=1,
            origin="person_request",
            requester_id="web",
            requester_target="edge",
            target_kind="agent",
            target_id="lead",
            dispatch_message_id="msg_real_early",
            authority_token=None,
            person_ref=PERSON_REF_ANN,
            schedule_id=None,
            objective_id=None,
            copy_expires_at=clock.now + timedelta(hours=1),
            now=clock.now,
            delivery_ref=DREF_1,
            conversation_id=CONV,
        ),
    )
    assert st_nc is ReplayStatus.NEW and ch_nc is True
    assert row_nc is not None and row_nc.state == STATE_REJECTED


@pytest.mark.asyncio
async def test_c18_worker_interruption_escalation_defer_retries_and_logs_refusal(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """C18: transient revocations_not_current DeferDelivery during interruption escalation does not cancel before retry; refusal logs distinct event."""
    import logging

    from access_control.authority_verifier import AuthorityTokenVerifier, set_process_verifier
    from custom_agents import worker_handback_runtime, worker_interruption_escalation
    from custom_messages.contracts.worker_handback_v1 import (
        HandedBackTaskV1,
        WIND_DOWN_LEASE_LOST,
        WorkerHandbackRecord,
        WorkerLeaseLossEvidenceV1,
    )
    from custom_messages.wire.authority_bindings import AuthorityTokenRecord
    from storage.worker_handback_repository import (
        HANDBACK_STATUS_ESCALATED,
        HANDBACK_STATUS_RECEIVED,
        WorkerHandbackRepository,
    )

    clock = _FakeClock()
    trust, gw_id, _lead_id, _nc, _gw_live, _lead_live = _build_trust_and_hosts(tmp_path, clock)
    people = broker_people_store()
    people.register(TEAM, ANN, roles=("member",), person_ref=PERSON_REF_ANN)
    verifier = AuthorityTokenVerifier(trust, people=people, installation=INSTALLATION, clock=clock)
    set_process_verifier(verifier)

    lead = _make_lead(tmp_path / "c18", team_id=TEAM)
    lead.id = "lead"
    lead.name = "TeamArchitect"
    lead._logger = logging.getLogger("test.c18.escalation")
    lead._schedule_store = ScheduleStore(storage_settings=lead.task_manager.storage_settings)
    async def _admit_review(**kw: Any) -> Any:
        return await task_message_runtime._handle_task_request(lead, **kw)

    lead._handle_task_request = AsyncMock(side_effect=_admit_review)
    hb_repo = WorkerHandbackRepository(lead.task_manager.storage_settings)

    task_id = "task_c18_defer"
    task = Task(task_id=task_id, task_type=MessageMetaType.REQUEST, problem_statement="Run report")
    digest = request_context_id(task, conversation_id=CONV)
    auth_raw = root_task_token(
        gw_id,
        team=TEAM,
        person_ref=PERSON_REF_ANN,
        root_task_id=task_id,
        request_id=digest,
        issued=clock.now,
    )
    meta = MessageMeta(
        requester_type=RequesterType.USER_REQUESTER,
        conversation_id=CONV,
        gateway_context=GatewayContext(
            delivery_ref=DREF_1,
            canonical_user_id=ANN,
            task_context=AuthorityTokenRecord.model_validate(auth_raw),
        ),
    )

    # Seed 3 lost-lease interruptions (default limit is 3 -> should_escalate=True on the 3rd)
    latest_hb: WorkerHandbackRecord | None = None
    for idx in range(1, 4):
        hb = WorkerHandbackRecord(
            handback_id=f"hb_c18_{idx}",
            team_id=TEAM,
            worker_agent_id=f"worker_{idx}",
            worker_named_agent_type="ResearchAgent",
            handed_back=HandedBackTaskV1(
                task_id=task_id,
                disposition="interrupted",
                prior_state="in_progress",
                task=task,
                header=MessageHeader(
                    from_agent_id="gateway",
                    to_routing_path=f"worker_{idx}",
                    response_routing_key="edge:web",
                    stored_at=clock.now,
                ),
                meta=meta,
                dispatched_actions=(),
            ),
            evidence=WorkerLeaseLossEvidenceV1(
                cause=WIND_DOWN_LEASE_LOST,
                launch_id=f"launch_{idx}",
                lease_lost_at_utc=clock.now,
                reason="lease lost",
            ),
        )
        hb_repo.record(hb)
        latest_hb = hb
    assert latest_hb is not None

    # Pass 1: stale revocations -> DeferDelivery BEFORE cancelling task
    stale_clock = _FakeClock()
    stale_clock.now = clock.now + timedelta(days=30)
    stale_verifier = AuthorityTokenVerifier(trust, people=people, installation=INSTALLATION, clock=stale_clock)
    set_process_verifier(stale_verifier)
    with caplog.at_level(logging.WARNING, logger="test.c18.escalation"):
        await worker_handback_runtime._process_safely(lead, hb_repo, latest_hb)

    assert lead.task_manager.is_execution_cancelled(task_id) is False
    assert hb_repo.status(latest_hb.handback_id, TEAM) == HANDBACK_STATUS_RECEIVED
    assert lead._handle_task_request.await_count == 0
    assert any("event=worker_handback_deferred" in r.getMessage() for r in caplog.records)

    # Pass 2: revocations current again -> cancels once, opens review exactly once, settles as ESCALATED
    set_process_verifier(verifier)
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="test.c18.escalation"):
        await worker_handback_runtime._process_safely(lead, hb_repo, latest_hb)

    assert lead.task_manager.is_execution_cancelled(task_id) is True
    assert hb_repo.status(latest_hb.handback_id, TEAM) == HANDBACK_STATUS_ESCALATED
    assert lead._handle_task_request.await_count == 1
    review_tasks = [
        info for info in lead.task_manager.task_state.tasks.values()
        if info.task.parent_task_id == task_id
    ]
    assert len(review_tasks) == 1 and review_tasks[0].owner_person_id == ANN
    assert any("event=worker_interruption_escalated " in r.getMessage() for r in caplog.records)

    # Separate refusal case: tampered text -> cancels without opening review and logs distinct event
    tampered_task = Task(task_id="task_c18_tampered", task_type=MessageMetaType.REQUEST, problem_statement="Tampered text")
    bad_meta = MessageMeta(
        requester_type=RequesterType.USER_REQUESTER,
        conversation_id=CONV,
        gateway_context=GatewayContext(
            delivery_ref=DREF_1,
            canonical_user_id=ANN,
            task_context=AuthorityTokenRecord.model_validate(
                root_task_token(
                    gw_id,
                    team=TEAM,
                    person_ref=PERSON_REF_ANN,
                    root_task_id=tampered_task.task_id,
                    request_id=request_context_id(
                        Task(task_id=tampered_task.task_id, task_type=MessageMetaType.REQUEST, problem_statement="Original text"),
                        conversation_id=CONV,
                    ),
                    issued=clock.now,
                )
            ),
        ),
    )
    bad_hb = WorkerHandbackRecord(
        handback_id="hb_c18_bad",
        team_id=TEAM,
        worker_agent_id="worker_bad",
        worker_named_agent_type="ResearchAgent",
        handed_back=HandedBackTaskV1(
            task_id=tampered_task.task_id,
            disposition="interrupted",
            prior_state="in_progress",
            task=tampered_task,
            header=MessageHeader(
                from_agent_id="gateway",
                to_routing_path="worker_bad",
                response_routing_key="edge:web",
                stored_at=clock.now,
            ),
            meta=bad_meta,
            dispatched_actions=(),
        ),
        evidence=WorkerLeaseLossEvidenceV1(
            cause=WIND_DOWN_LEASE_LOST,
            launch_id="launch_bad",
            lease_lost_at_utc=clock.now,
            reason="lease lost",
        ),
    )
    bad_streak = worker_interruption_escalation.InterruptionStreak(
        scope="task", scope_id=tampered_task.task_id, count=3, limit=3, handbacks=(bad_hb,)
    )
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="test.c18.escalation"):
        reason = await worker_interruption_escalation.escalate_interruptions(lead, bad_hb, bad_streak)

    assert "asked the TeamLead to investigate" not in reason
    assert lead.task_manager.is_execution_cancelled(tampered_task.task_id) is True
    assert lead._handle_task_request.await_count == 1  # unchanged from Pass 2
    assert any("event=worker_interruption_escalated_without_review" in r.getMessage() for r in caplog.records)
    assert not any("event=worker_interruption_escalated " in r.getMessage() for r in caplog.records)


@pytest.mark.asyncio
async def test_c20_task_request_copy_without_causation_id_logs_warning(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """C20: a task.request work.team copy without causation_id logs task_request_copy_missing_causation instead of falling back silently."""
    from team_services.team_view import TeamViewTaskWriter

    clock = _FakeClock()
    trust, gw_id, _lead_id, _nc, _gw_live, _lead_live = _build_trust_and_hosts(tmp_path, clock)
    services_id = example_identity("team-services-1", "test-services-key-1", 2)

    ts_settings = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=tmp_path / "ts_c20.db"))
    custody_repo = TeamCustodyRepository(ts_settings)
    ts_outbox = Protocol1DurableOutbox(
        Protocol1DurableOutboxRepository(ts_settings),
        _BindOnlyFakeJetStream(),
        owner_scope=f"team_services:{TEAM}",
        identity_provider=lambda: services_id,
        clock=clock,
    )
    custody_svc = TeamCustodyService(
        team_id=TEAM,
        repository=custody_repo,
        team_view=TeamViewTaskWriter(team_id=TEAM, records_fn=lambda: None, repository=custody_repo, clock=clock),
        outbox_fn=lambda: ts_outbox,
        installation_fn=lambda: INSTALLATION,
        clock=clock,
    )
    ts_receiver = Receiver(INSTALLATION, TEAM, "team_services", TEAM, "team-services-1")
    copy_audience = {"installation": INSTALLATION, "team": TEAM, "target": "team_services", "id": TEAM}

    # 1. Copy WITHOUT causation_id logs event=task_request_copy_missing_causation with task_id and message_id.
    task_missing = "task_c20_missing_causation"
    auth_missing = root_task_token(
        gw_id,
        team=TEAM,
        person_ref=PERSON_REF_ANN,
        root_task_id=task_missing,
        request_id="message_context_" + "a" * 64,
        issued=clock.now,
    )
    copy_without_causation = sign_durable_frame(
        identity=gw_id,
        kind="task.request",
        team=TEAM,
        body={
            "task_id": task_missing,
            "target": {"kind": "agent", "id": "lead"},
            "work": {
                "origin": "person_request",
                "reply_to": {"target": "edge", "id": "web"},
                "root_task_id": task_missing,
                "conversation_id": CONV,
                "delivery_ref": DREF_1,
                "topology": "hub_and_spoke",
            },
            "instructions": "hello without causation",
        },
        audience=copy_audience,
        issued_at=clock.now,
        authority=auth_missing,
    )
    verified_missing = verify_frame(
        copy_without_causation.frame_bytes,
        trust=trust,
        receiver=ts_receiver,
        arrived_on=copy_without_causation.subject,
        headers=copy_without_causation.headers,
        replay=lambda _k: None,
        stored_at=clock.now,
        now=clock.now,
    )
    with caplog.at_level(logging.WARNING, logger="team_services.custody"):
        await custody_svc.handle_task_request_copy(
            DurableDelivery(
                verified=verified_missing,
                admission=ReplayAdmission.from_verified(f"team_services:{TEAM}", verified_missing, now=clock.now),
                message=_FakeJetStreamMsg(subject=copy_without_causation.subject, data=copy_without_causation.frame_bytes),
                arrived_on=copy_without_causation.subject,
                stored_at=clock.now,
            )
        )
    warnings_missing = [
        r.getMessage() for r in caplog.records if "event=task_request_copy_missing_causation" in r.getMessage()
    ]
    assert len(warnings_missing) == 1
    assert f"task_id={task_missing}" in warnings_missing[0]
    assert f"message_id={copy_without_causation.message_id}" in warnings_missing[0]
    row_missing = custody_repo.get(TEAM, task_missing)
    assert row_missing is not None and row_missing.dispatch_message_id == copy_without_causation.message_id

    # 2. Copy WITH causation_id naming the primary frame records the primary message_id without warning.
    caplog.clear()
    task_present = "task_c20_with_causation"
    primary_msg_id = "01928f3a-7b2c-7c20-8000-00000000c201"
    auth_present = root_task_token(
        gw_id,
        team=TEAM,
        person_ref=PERSON_REF_ANN,
        root_task_id=task_present,
        request_id="message_context_" + "b" * 64,
        issued=clock.now,
    )
    copy_with_causation = sign_durable_frame(
        identity=gw_id,
        kind="task.request",
        team=TEAM,
        body={
            "task_id": task_present,
            "target": {"kind": "agent", "id": "lead"},
            "work": {
                "origin": "person_request",
                "reply_to": {"target": "edge", "id": "web"},
                "root_task_id": task_present,
                "conversation_id": CONV,
                "delivery_ref": DREF_1,
                "topology": "hub_and_spoke",
            },
            "instructions": "hello with causation",
        },
        audience=copy_audience,
        issued_at=clock.now,
        authority=auth_present,
        causation_id=primary_msg_id,
    )
    verified_present = verify_frame(
        copy_with_causation.frame_bytes,
        trust=trust,
        receiver=ts_receiver,
        arrived_on=copy_with_causation.subject,
        headers=copy_with_causation.headers,
        replay=lambda _k: None,
        stored_at=clock.now,
        now=clock.now,
    )
    with caplog.at_level(logging.WARNING, logger="team_services.custody"):
        await custody_svc.handle_task_request_copy(
            DurableDelivery(
                verified=verified_present,
                admission=ReplayAdmission.from_verified(f"team_services:{TEAM}", verified_present, now=clock.now),
                message=_FakeJetStreamMsg(subject=copy_with_causation.subject, data=copy_with_causation.frame_bytes),
                arrived_on=copy_with_causation.subject,
                stored_at=clock.now,
            )
        )
    assert not any("event=task_request_copy_missing_causation" in r.getMessage() for r in caplog.records)
    row_present = custody_repo.get(TEAM, task_present)
    assert row_present is not None and row_present.dispatch_message_id == primary_msg_id


@pytest.mark.postgres
def test_postgres_custody_refusal_claimed_takeover_and_early_refusal_race(tmp_path: Path) -> None:
    """F1 + F4 + F11 on real PostgreSQL: copy-first distinct message_id, claimed takeover, early refusal, and concurrent copy-vs-refusal race."""
    import os
    from concurrent.futures import ThreadPoolExecutor
    from uuid import uuid4

    dsn = os.environ.get("LIVE_TEST_POSTGRES_DSN")
    if not dsn:
        pytest.skip("LIVE_TEST_POSTGRES_DSN is required for PostgreSQL custody refusal tests")

    from storage.config import PostgresStorageSettings
    from storage.postgres_connection import connect_postgres

    schema = f"t_req_bind_{uuid4().hex[:10]}"
    sep = "&" if "?" in dsn else "?"
    scoped_dsn = f"{dsn}{sep}options=-csearch_path%3D{schema}"
    with connect_postgres(dsn) as conn:
        conn.execute(f"CREATE SCHEMA {schema}")
        conn.commit()
    try:
        clock = _FakeClock()
        services_id = example_identity("team-services-1", "test-services-key-1", 2)
        settings = StorageSettings(backend="postgres", postgres=PostgresStorageSettings(dsn=scoped_dsn))
        repo = TeamCustodyRepository(settings)
        outbox = Protocol1DurableOutbox(
            Protocol1DurableOutboxRepository(settings),
            _BindOnlyFakeJetStream(),
            owner_scope=f"team_services:{TEAM}",
            identity_provider=lambda: services_id,
            clock=clock,
        )

        def _edge_outbox(rec: Any, reason: str = "edge_not_allowed") -> Any:
            return outbox.prepare_entry(
                kind="task.result",
                team=TEAM,
                body={
                    "task_id": rec.task_id,
                    "sequence": 1,
                    "delivery_ref": rec.delivery_ref or DREF_1,
                    "outcome": {
                        "state": "failed",
                        "custody_token": max(1, int(rec.custody_token)),
                        "failure": {"category": "error", "message": "Refused"},
                    },
                },
                audience={"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": rec.requester_id},
                correlation={"task_id": rec.task_id, "reason": reason},
            )

        # 1. F1 / C17: queued row closed when primary dispatch_message_id matches refused_message_id
        _seed_queued_custody(repo, task_id="pg_f1", dispatch_message_id="pg_primary_1", now=clock.now)
        res_f1 = repo.record_task_request_refused(
            team_id=TEAM,
            task_id="pg_f1",
            refused_message_id="pg_primary_1",
            sender_agent_id="lead-1",
            sender_roles=frozenset({"lead_host"}),
            sender_agent_types=frozenset(),
            sender_agent_type="TeamArchitect",
            sender_session_role="lead",
            now=clock.now,
            build_edge_failure_outbox=_edge_outbox,
        )
        assert res_f1.applied is True and res_f1.record is not None
        assert res_f1.record.state == STATE_REJECTED and res_f1.outbox_entry is not None

        # 2. F4 / C17: claimed row ignores mismatched refused_message_id from holder, closes on matching gone-lead takeover refusal
        _seed_queued_custody(repo, task_id="pg_f4", dispatch_message_id="pg_primary_4", now=clock.now)
        repo.process_claim(
            team_id=TEAM,
            task_id="pg_f4",
            claimant_agent_id="lead-1",
            claimant_runtime_id="lead-host-1",
            claimant_agent_type="TeamArchitect",
            claimant_roles=frozenset({"lead_host"}),
            claimant_agent_types=frozenset(),
            claimant_session_role="lead",
            custody_window={"started_at": format_timestamp(clock.now), "expires_at": format_timestamp(clock.now + timedelta(minutes=5))},
            now=clock.now,
        )
        res_f4_crafted = repo.record_task_request_refused(
            team_id=TEAM,
            task_id="pg_f4",
            refused_message_id="pg_crafted_4",
            sender_agent_id="lead-1",
            sender_roles=frozenset({"lead_host"}),
            sender_agent_types=frozenset(),
            sender_agent_type="TeamArchitect",
            sender_session_role="lead",
            now=clock.now,
            build_edge_failure_outbox=_edge_outbox,
        )
        assert res_f4_crafted.applied is False and res_f4_crafted.outbox_entry is None
        assert repo.get(TEAM, "pg_f4").state == STATE_CLAIMED

        res_f4 = repo.record_task_request_refused(
            team_id=TEAM,
            task_id="pg_f4",
            refused_message_id="pg_primary_4",
            sender_agent_id="lead-2",
            sender_roles=frozenset({"lead_host"}),
            sender_agent_types=frozenset(),
            sender_agent_type="TeamArchitect",
            sender_session_role="lead",
            now=clock.now,
            build_edge_failure_outbox=_edge_outbox,
        )
        assert res_f4.applied is True and res_f4.record is not None
        assert res_f4.record.state == STATE_REJECTED and res_f4.record.holder_agent_id is None
        assert res_f4.record.custody_token >= 2 and res_f4.outbox_entry is not None

        # 3. F11 / C17: concurrent copy vs early refusal across 6 tasks always ends rejected with 1 edge failure outbox entry
        for i in range(6):
            tid = f"pg_race_{i}"
            req = NewTaskCustodyRequest(
                team_id=TEAM,
                task_id=tid,
                root_task_id=tid,
                parent_task_id=None,
                request_id=f"req_{tid}",
                task_number=1,
                origin="person_request",
                requester_id="web",
                requester_target="edge",
                target_kind="agent",
                target_id="lead-1",
                dispatch_message_id=f"primary_{tid}",
                authority_token=None,
                person_ref=PERSON_REF_ANN,
                schedule_id=None,
                objective_id=None,
                copy_expires_at=clock.now + timedelta(hours=1),
                now=clock.now,
                delivery_ref=DREF_1,
                conversation_id=CONV,
            )

            def _do_copy(r: NewTaskCustodyRequest = req) -> Any:
                return repo.record_task_request_copy_with_outbox(
                    r,
                    build_edge_failure_outbox=_edge_outbox,
                )

            def _do_refuse(t: str = tid) -> Any:
                return repo.record_task_request_refused(
                    team_id=TEAM,
                    task_id=t,
                    refused_message_id=f"primary_{t}",
                    sender_agent_id="lead-1",
                    sender_roles=frozenset({"lead_host"}),
                    sender_agent_types=frozenset(),
                    sender_agent_type="TeamArchitect",
                    sender_session_role="lead",
                    now=clock.now,
                    build_edge_failure_outbox=_edge_outbox,
                )

            with ThreadPoolExecutor(max_workers=2) as pool:
                f_refuse = pool.submit(_do_refuse)
                f_copy = pool.submit(_do_copy)
                res_copy = f_copy.result()
                res_ref = f_refuse.result()
            final = repo.get(TEAM, tid)
            assert final is not None and final.state == STATE_REJECTED
            outbox_count = (1 if res_copy[3] is not None else 0) + (1 if res_ref.outbox_entry is not None else 0)
            assert outbox_count == 1
    finally:
        with connect_postgres(dsn) as conn:
            conn.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")
            conn.commit()
