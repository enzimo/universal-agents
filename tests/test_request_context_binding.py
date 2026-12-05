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

import logging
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
from custom_messages.wire.encoding import format_timestamp
from custom_messages.wire.frame import FrameRefused, Receiver, verify_frame
from custom_transport.protocol1.authority_tokens import root_task_token
from custom_transport.protocol1.durable_outbox import Protocol1DurableOutbox, sign_durable_frame
from custom_transport.protocol1.durable_receiver import (
    DeferDelivery,
    DeliveryRefused,
    DurableDelivery,
)
from runtime_settings.instance_layout import InstanceLayout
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
    from custom_transport.protocol1.work_blobs import (
        decode_root_request_blob,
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

    blobs = _MemBlobs()
    # Build an oversized text exceeding INLINE_ROOT_REQUEST_LIMIT so encode_root_request_text offloads to UA1_BLOBS
    long_text = "Detailed request body " * 2500
    replied = RepliedMessage(
        text="Quoted text " * 200,
        author="requester",
        sent_at="2026-12-01T12:00:00+00:00",
    )
    gateway_task = Task(
        task_id="task_blob_root",
        task_type=MessageMetaType.REQUEST,
        problem_statement=long_text,
        replied_message=replied,
    )
    meta = _signed_gateway_meta(gateway_task)
    _preview_instructions, _preview_replied, blob_ref = await encode_root_request_text(
        blobs,
        instructions=long_text,
        replied_message=replied,
        owner=SimpleNamespace(kind="person", id=PERSON_REF_ANN),
    )
    assert blob_ref is not None
    decoded_instructions, decoded_replied_raw = await decode_root_request_blob(blobs, blob_ref)
    from custom_agents.protocol1_work import decode_replied_message

    agent_task = Task(
        task_id="task_blob_root",
        task_type=MessageMetaType.REQUEST,
        problem_statement=decoded_instructions,
        replied_message=decode_replied_message(decoded_replied_raw),
    )
    lead = _make_lead(tmp_path)
    await task_message_runtime._handle_task_request(lead, agent_task, _header(), meta)
    info = lead.task_manager.get_task_info("task_blob_root")
    assert info is not None
    assert info.owner_person_id == ANN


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

    # 4. Ownerless system recovery / internal work (no gateway_context)
    recovery_task = Task(
        task_id="recovery_1",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Internal recovery check",
    )
    recovery_meta = MessageMeta(requester_type=RequesterType.AGENT_REQUESTER)
    await task_message_runtime._handle_task_request(lead, recovery_task, _header("lead_1"), recovery_meta)
    rec_info = lead.task_manager.get_task_info("recovery_1")
    assert rec_info is not None
    assert rec_info.owner_person_id is None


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

    # 1. Unknown task -> refusal_code="task_unknown"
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
    assert res_unknown.refusal_code == "task_unknown"

    # 2. Wrong sender & mismatched dispatch_message_id leave row queued
    _seed_queued_custody(repo, task_id="task_q1", dispatch_message_id="msg_real_1", now=clock.now)
    res_wrong_sender = repo.record_task_request_refused(
        team_id=TEAM,
        task_id="task_q1",
        refused_message_id="msg_real_1",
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
        refused_message_id="msg_wrong",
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

    # 3. Eligible queued person_request -> STATE_REJECTED + edge outbox entry
    res_ok = repo.record_task_request_refused(
        team_id=TEAM,
        task_id="task_q1",
        refused_message_id="msg_real_1",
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

    # 4. Row already claimed (not queued) -> ignored
    _seed_queued_custody(repo, task_id="task_claimed", dispatch_message_id="msg_c1", now=clock.now)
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
    res_not_queued = repo.record_task_request_refused(
        team_id=TEAM,
        task_id="task_claimed",
        refused_message_id="msg_c1",
        sender_agent_id="lead-1",
        sender_roles=frozenset({"lead_host"}),
        sender_agent_types=frozenset(),
        sender_agent_type="TeamArchitect",
        sender_session_role="lead",
        now=clock.now,
        build_edge_failure_outbox=_edge_outbox,
    )
    assert res_not_queued.applied is False
    assert res_not_queued.outbox_entry is None
    assert repo.get(TEAM, "task_claimed").state == STATE_CLAIMED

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

    # Unknown task: num_delivered <= 2 raises DeferDelivery; num_delivered == 3 returns NEW
    with pytest.raises(DeferDelivery):
        await svc.handle_task_request_refused(
            _refusal_delivery(task_id="task_unknown_1", refused_message_id=msg_unknown, num_delivered=1),
            refused_message_id=msg_unknown,
            reason="edge_not_allowed",
            task_id="task_unknown_1",
        )
    status_later = await svc.handle_task_request_refused(
        _refusal_delivery(task_id="task_unknown_1", refused_message_id=msg_unknown, num_delivered=3),
        refused_message_id=msg_unknown,
        reason="edge_not_allowed",
        task_id="task_unknown_1",
    )
    assert status_later is ReplayStatus.NEW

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

    # Branch 6: recurring top-level lead schedule (generated per run -> accepts caller root_task_id)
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
    assert expected_scheduled_run_task_id(rec_lead) is None
    ok_rec = _call_sign("sched_rec_lead", c_rec["claim_token"], root_task_id="task_id_dynamic_1", sender="lead")
    assert ok_rec["outcome"] == "ok"
    assert ok_rec["authority"]["bound_to"]["id"] == "task_id_dynamic_1"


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


# ---------------------------------------------------------------------------
# Section 7: C13 worker_interruption_escalation._open_investigation re-signing
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_worker_interruption_escalation_resigns_review_task_for_admission(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lead = _make_lead(tmp_path)
    lead._handle_task_request = lambda **kw: task_message_runtime._handle_task_request(lead, **kw)

    handed_task = Task(
        task_id="task_hb_orig",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Run data pull",
    )
    handed_meta = _signed_gateway_meta(handed_task)
    handback = WorkerHandbackRecord(
        handback_id=handback_identity(worker_agent_id="w_3", launch_id="l_3", task_id="task_hb_orig"),
        team_id=TEAM,
        worker_agent_id="w_3",
        worker_named_agent_type="ResearchAgent",
        evidence=WorkerLeaseLossEvidenceV1(
            launch_id="l_3",
            lease_lost_at_utc=datetime.now(timezone.utc),
            reason="stale_launch_lease",
        ),
        handed_back=HandedBackTaskV1(
            task_id="task_hb_orig",
            disposition="interrupted",
            prior_state="in_progress",
            task=handed_task,
            header=MessageHeader(from_agent_id="gateway", response_routing_key="edge:web"),
            meta=handed_meta,
        ),
    )
    streak = worker_interruption_escalation.InterruptionStreak(
        scope="task",
        scope_id="task_hb_orig",
        count=3,
        limit=3,
        handbacks=(handback,),
        occurrence=None,
    )

    signed_calls: list[tuple[str, str]] = []

    def _fake_sign_for_maintenance(
        _agent: Any,
        meta: MessageMeta,
        *,
        task_id: str,
        maintenance_schedule_id: str,
    ) -> MessageMeta:
        signed_calls.append((task_id, maintenance_schedule_id))
        tok = signed_scheduler_token(
            ANN,
            team_id=TEST_TEAM,
            roles=("admin",),
            root_task_id=task_id,
            schedule_id=maintenance_schedule_id,
        )
        return meta.model_copy(
            update={
                "gateway_context": meta.gateway_context.model_copy(
                    update={"task_context": tok}, deep=True
                )
            },
            deep=True,
        )

    import custom_agents.task_context_runtime as ctx_rt

    monkeypatch.setattr(ctx_rt, "sign_for_maintenance_owner", _fake_sign_for_maintenance)

    await worker_interruption_escalation._open_investigation(lead, handback, streak)

    assert len(signed_calls) == 1
    review_task_id, maint_sched_id = signed_calls[0]
    assert review_task_id.startswith(worker_interruption_escalation.INTERRUPTION_REVIEW_TASK_PREFIX)
    assert maint_sched_id.startswith("int_imp_review_")

    admitted = lead.task_manager.get_task_info(review_task_id)
    assert admitted is not None, "Re-signed review task must be admitted by real _handle_task_request"
    assert admitted.task.parent_task_id is None
    assert admitted.meta.manager_escalation.source_task_id == "task_hb_orig"
    assert admitted.owner_person_id == ANN
    assert admitted.meta.gateway_context.task_context.bound_to.id == review_task_id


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
