"""Unit tests for Step 7a Checkpoint 4a: protocol 1 delegation/custody codecs and host custody gating."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from custom_agents.pool_intake import may_take_pool_task
from custom_agents.protocol1_delegation import (
    build_delegated_task_request_body,
    build_escalation_task_question_body,
    build_lessons_report_body,
    build_reassignment_body,
    build_setup_task_question_body,
    build_task_answer_body,
    build_task_claimed_body,
    build_task_handback_body,
    build_task_progress_body,
    build_worker_result_report_body,
    decode_agent_task_question,
    decode_custody_confirmed,
    decode_custody_moved,
    decode_delegated_task_result,
    decode_reassignment_notice,
    decode_task_account,
    decode_task_claimed,
    decode_task_handback,
    decode_task_progress,
    decode_task_report,
    validate_custody_window_for_connection_class,
    verify_task_request_target,
)
from custom_agents.protocol1_work import build_task_question_body, build_task_result_body
from custom_agents.runtime_snapshot_codec import SnapshotSource, capture_task, restore_snapshot_state
from custom_agents.task_manager import (
    TaskManager,
    admit_task_with_replay,
    confirm_protocol1_custody,
    drop_unconfirmed_protocol1_task,
)
from custom_agents.task_queue_safety import QUEUE_REPAIR_EVENT, reconcile_queue
from custom_messages.contracts.credentials_v1 import (
    SecureCredentialCollectionRequest,
    SignupAutomationRequest,
)
from custom_messages.contracts.redispatch_v1 import (
    DispatchedActionNoteV1,
    TaskRedispatchNoticeV1,
)
from custom_messages.contracts.routing_v1 import (
    ManagerEscalationContext,
    MessageHeader,
    MessageMeta,
)
from custom_messages.contracts.runtime_snapshot_v3 import decode_runtime_snapshot
from custom_messages.contracts.task_v1 import (
    AfterActionReport,
    Task,
    TaskAnswer,
    TaskQuery,
)
from custom_messages.enums import (
    MessageMetaType,
    ProgressState,
    RecoverablePauseTrigger,
    TaskHistoryImportance,
    TaskQueryDecision,
    TaskQueryReason,
)
from custom_messages.wire.encoding import format_timestamp
from custom_messages.wire.frame import Receiver, verify_frame
from custom_messages.wire.refusals import FrameRefused
from custom_transport.protocol1.authority_tokens import root_task_token
from custom_transport.protocol1.durable_outbox import sign_durable_frame
from storage.config import SqliteStorageSettings, StorageSettings
from storage.runtime_state_repository import create_runtime_state_repository
from tests.message_contract_support import NOW as FIXTURE_NOW
from tests.test_protocol1_durable_receiver import (
    INSTALLATION,
    TEAM,
    _build_trust_and_hosts,
    _FakeClock,
    example_identity,
)

NOW = FIXTURE_NOW


def _verify(trust: Any, signed: Any, *, receiver: Receiver, now: datetime) -> Any:
    return verify_frame(
        signed.frame_bytes,
        arrived_on=signed.subject,
        receiver=receiver,
        trust=trust,
        now=now,
        replay=lambda _k: None,
        headers=signed.headers,
        stored_at=now,
    )


def test_protocol1_delegation_codecs_roundtrip_under_real_verify_frame(tmp_path: Path) -> None:
    """Every Step 7a codec produces schema-valid signed protocol 1 frames verified by verify_frame."""

    clock = _FakeClock(NOW)
    trust, gw_id, lead_id, _, _, _ = _build_trust_and_hosts(tmp_path, clock)
    services_id = example_identity("team-services-1", "test-services-key-1", 2)
    worker_id = example_identity("worker-host-1", "test-worker-key-1", 3)

    from custom_messages.wire.trust import sign_state

    worker_agent_type = next(iter(sorted(worker_id.certificate.agent_types)))
    worker_session = sign_state(
        {
            "record": "agent_session",
            "protocol": "1.0-pre",
            "key": f"session.{INSTALLATION}.{TEAM}.s-worker-1",
            "writer": {
                "type": "host",
                "installation": INSTALLATION,
                "runtime": services_id.certificate.runtime,
                "membership_epoch": services_id.certificate.membership_epoch,
                "key_id": services_id.keys.key_id,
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
        services_id.keys.application_key,
    )
    trust.add(json.dumps(worker_session, separators=(",", ":")).encode("utf-8"), now=clock.now)
    worker_id = worker_id.with_session("worker_1", "s-worker-1")
    lead_agent = next(iter(sorted(lead_id.sessions)))

    root_auth = root_task_token(
        gw_id,
        team=TEAM,
        person_ref="p-alice11111111111111111",
        root_task_id="task_root_1",
        request_id="req_root_1",
        issued=clock.now,
    )

    # 1. Named-agent task.request with authority token and body.target verification.
    named_body = build_delegated_task_request_body(
        task_id="sub_named_1",
        target_kind="agent",
        target_id="worker_1",
        instructions="Research quarterly metrics.",
        root_task_id="task_root_1",
        parent_task_id="task_root_1",
        reply_target="agent",
        reply_id=lead_agent,
        origin="delegation",
        conversation_id="conv_1",
        objective_id="obj_1",
    )
    signed_named = sign_durable_frame(
        identity=lead_id,
        kind="task.request",
        team=TEAM,
        body=named_body,
        audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "worker_1"},
        authority=root_auth,
        issued_at=clock.now,
        agent=lead_agent,
    )
    v_named = _verify(trust, signed_named, receiver=Receiver(INSTALLATION, TEAM, "agent", "worker_1", worker_id.runtime), now=clock.now)
    verify_task_request_target(v_named, expected_kind="agent", expected_id="worker_1")
    with pytest.raises(FrameRefused) as exc_target:
        verify_task_request_target(v_named, expected_kind="agent", expected_id="worker_2")
    assert exc_target.value.code == "wrong_audience"

    # 2. Pool task.request (Decision 43: NO authority on primary) + Step 7b reassignment round-trip.
    redispatch = TaskRedispatchNoticeV1(
        handback_id="hb_prior_1",
        prior_disposition="interrupted",
        prior_worker_agent_id="worker_0",
        interruption_count=2,
        interrupted_at_utc=clock.now - timedelta(seconds=30),
        dispatched_actions=(
            DispatchedActionNoteV1(
                action_id="act_1",
                action_type="Send Email!",
                status="dispatched",
                summary="Sent draft status email",
            ),
        ),
    )
    pool_body = build_delegated_task_request_body(
        task_id="sub_pool_1",
        target_kind="pool",
        target_id="Researcher",
        instructions="Analyze report.",
        root_task_id="task_root_1",
        parent_task_id="task_root_1",
        reply_target="agent",
        reply_id=lead_agent,
        origin="delegation",
        reassignment=redispatch,
    )
    signed_pool = sign_durable_frame(
        identity=lead_id,
        kind="task.request",
        team=TEAM,
        body=pool_body,
        audience={"installation": INSTALLATION, "team": TEAM, "target": "pool", "id": "Researcher"},
        authority=None,  # Decision 43
        issued_at=clock.now,
        agent=lead_agent,
    )
    assert "authority" not in json.loads(signed_pool.frame_bytes.decode("utf-8"))
    v_pool = _verify(trust, signed_pool, receiver=Receiver(INSTALLATION, TEAM, "pool", "Researcher", worker_id.runtime), now=clock.now)
    verify_task_request_target(v_pool, expected_kind="pool", expected_id="Researcher")
    decoded_reassignment = decode_reassignment_notice(v_pool.raw["body"]["reassignment"])
    assert decoded_reassignment.handback_id == "hb_prior_1"
    assert decoded_reassignment.prior_worker_agent_id == "worker_0"
    assert decoded_reassignment.interruption_count == 2
    assert len(decoded_reassignment.dispatched_actions) == 1
    assert decoded_reassignment.dispatched_actions[0].action_type == "send_email_"
    assert decoded_reassignment.dispatched_actions[0].status == "sent"
    assert build_reassignment_body(redispatch)["prior_holder"] == "worker_0"

    # 3. task.claimed encode/decode.
    claimed_body = build_task_claimed_body(
        claim_id="claim_1",
        task_id="sub_pool_1",
        parent_task_id="task_root_1",
        recovered=False,
    )
    signed_claimed = sign_durable_frame(
        identity=worker_id,
        kind="task.claimed",
        team=TEAM,
        body=claimed_body,
        audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "lead_1"},
        issued_at=clock.now,
        agent="worker_1",
    )
    v_claimed = _verify(trust, signed_claimed, receiver=Receiver(INSTALLATION, TEAM, "agent", "lead_1", lead_id.runtime), now=clock.now)
    dec_claimed = decode_task_claimed(v_claimed)
    assert dec_claimed.task_id == "sub_pool_1"
    assert dec_claimed.claimant_agent_id == "worker_1"
    assert dec_claimed.parent_task_id == "task_root_1"

    # 4. custody.confirmed (with Decision 43 authority token + connection_class validation).
    confirmed_signed = sign_durable_frame(
        identity=services_id,
        kind="custody.confirmed",
        team=TEAM,
        body={
            "task_id": "sub_pool_1",
            "custody_token": 1,
            "sequence": 1,
            "reason": "claimed",
            "custody_window": {"renewed_by": "host_record", "seconds": 300},
        },
        audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "worker_1"},
        authority=root_auth,
        issued_at=clock.now,
    )
    v_conf = _verify(trust, confirmed_signed, receiver=Receiver(INSTALLATION, TEAM, "agent", "worker_1", worker_id.runtime), now=clock.now)
    dec_conf = decode_custody_confirmed(v_conf, connection_class="connected")
    assert dec_conf.custody_token == 1
    assert dec_conf.sequence == 1
    assert dec_conf.authority_person_ref == "p-alice11111111111111111"
    assert dec_conf.authority_root_task_id == "task_root_1"
    assert dec_conf.authority_token_record is not None
    assert dec_conf.authority_token_record.bound_to.id == "task_root_1"
    with pytest.raises(FrameRefused) as exc_win:
        decode_custody_confirmed(v_conf, connection_class="intermittent")
    assert exc_win.value.code == "invalid_body"
    assert exc_win.value.at == "/body/custody_window"

    # Intermittent window validates for intermittent and fails for connected.
    intermittent_win = {"renewed_by": "reconnection", "ends_at": format_timestamp(clock.now + timedelta(days=5))}
    assert validate_custody_window_for_connection_class(intermittent_win, "intermittent") == intermittent_win
    with pytest.raises(FrameRefused):
        validate_custody_window_for_connection_class(intermittent_win, "connected")

    # 5. custody.moved encode/decode.
    moved_signed = sign_durable_frame(
        identity=services_id,
        kind="custody.moved",
        team=TEAM,
        body={
            "task_id": "sub_pool_1",
            "custody_token": 1,
            "sequence": 2,
            "reason": "claimed_elsewhere",
        },
        audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "worker_1"},
        issued_at=clock.now,
    )
    v_moved = _verify(trust, moved_signed, receiver=Receiver(INSTALLATION, TEAM, "agent", "worker_1", worker_id.runtime), now=clock.now)
    dec_moved = decode_custody_moved(v_moved)
    assert dec_moved.reason == "claimed_elsewhere" and dec_moved.sequence == 2

    # 6. task.handback: omitted custody_token allowed for unconfirmed not_started; required for interrupted.
    hb_body = build_task_handback_body(
        handback_id="hb_timeout_1",
        task_id="sub_pool_1",
        disposition="not_started",
        launch_id="launch_1",
        reason="custody_confirmation_timeout",
        custody_token=None,
        actions=(),
    )
    assert "custody_token" not in hb_body
    signed_hb = sign_durable_frame(
        identity=worker_id,
        kind="task.handback",
        team=TEAM,
        body=hb_body,
        audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "lead_1"},
        issued_at=clock.now,
        agent="worker_1",
    )
    v_hb = _verify(trust, signed_hb, receiver=Receiver(INSTALLATION, TEAM, "agent", "lead_1", lead_id.runtime), now=clock.now)
    dec_hb = decode_task_handback(v_hb)
    assert dec_hb.disposition == "not_started" and dec_hb.custody_token is None and dec_hb.sender_agent_id == "worker_1"
    with pytest.raises(ValueError):
        build_task_handback_body(
            handback_id="hb_bad",
            task_id="sub_pool_1",
            disposition="interrupted",
            launch_id="launch_1",
            reason="lease_lost",
            custody_token=None,
        )

    # 7. Delegated task.result decode.
    resp_task = Task(
        task_id="sub_pool_1",
        task_type=MessageMetaType.RESPONSE,
        problem_statement="",
        task_state=[(ProgressState.COMPLETED, format_timestamp(clock.now))],
        answer=TaskAnswer(answer="Done with findings.", summary="Completed"),
    )
    res_body = build_task_result_body(
        task=resp_task,
        delivery_ref=None,
        custody_version=1,
        sequence=1,
        summary="Completed",
        require_delivery_ref=False,
    )
    signed_res = sign_durable_frame(
        identity=worker_id,
        kind="task.result",
        team=TEAM,
        body=res_body,
        audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "lead_1"},
        issued_at=clock.now,
        agent="worker_1",
    )
    v_res = _verify(trust, signed_res, receiver=Receiver(INSTALLATION, TEAM, "agent", "lead_1", lead_id.runtime), now=clock.now)
    dec_res = decode_delegated_task_result(v_res, receiver_agent_id="lead_1")
    assert dec_res.progress_state is ProgressState.COMPLETED
    assert dec_res.custody_token == 1
    assert dec_res.sender_agent_id == "worker_1"
    assert isinstance(dec_res.envelope.msg_content, Task)
    assert dec_res.envelope.msg_content.answer.answer == "Done with findings."

    # 8. task.report (lessons + worker_result).
    aar = AfterActionReport(
        report_id="aar_1",
        source_task_id="sub_pool_1",
        summary="API rate limits apply.",
        durable_context_candidates=["Limit is 60 req/min"],
        risks_or_followups=["Monitor burst usage"],
        evidence_refs=["doc/api.md"],
        recommended_importance=TaskHistoryImportance.HIGH,
    )
    lessons_signed = sign_durable_frame(
        identity=worker_id,
        kind="task.report",
        team=TEAM,
        body=build_lessons_report_body(aar, sequence=1),
        audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "lead_1"},
        issued_at=clock.now,
        agent="worker_1",
    )
    v_lessons = _verify(trust, lessons_signed, receiver=Receiver(INSTALLATION, TEAM, "agent", "lead_1", lead_id.runtime), now=clock.now)
    dec_lessons = decode_task_report(v_lessons, receiver_agent_id="lead_1")
    assert dec_lessons.kind_type == "lessons" and dec_lessons.lessons_envelope is not None
    assert isinstance(dec_lessons.lessons_envelope.msg_content, AfterActionReport)
    assert dec_lessons.lessons_envelope.msg_content.durable_context_candidates == ["Limit is 60 req/min"]

    wr_signed = sign_durable_frame(
        identity=worker_id,
        kind="task.report",
        team=TEAM,
        body=build_worker_result_report_body(
            report_id="wr_1",
            task_id="sub_pool_1",
            summary="Scheduled digest ready",
            text="Full digest body text.",
            sequence=2,
        ),
        audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "lead_1"},
        issued_at=clock.now,
        agent="worker_1",
    )
    v_wr = _verify(trust, wr_signed, receiver=Receiver(INSTALLATION, TEAM, "agent", "lead_1", lead_id.runtime), now=clock.now)
    dec_wr = decode_task_report(v_wr, receiver_agent_id="lead_1")
    assert dec_wr.kind_type == "worker_result" and dec_wr.for_person is True
    assert dec_wr.worker_result_text == "Full digest body text."

    # 9. Agent-to-agent task.question (TaskQuery, blocking escalations, setup requests) and task.answer.
    tq = TaskQuery(
        task_query_id="tq_1",
        query_type=MessageMetaType.REQUEST,
        message="Budget reached, continue?",
        parent_task_id="sub_pool_1",
        query_reason=TaskQueryReason.RECOVERABLE_RUNTIME_PAUSE,
        recoverable_pause_trigger=RecoverablePauseTrigger.TOOL_CALL_BUDGET_EXCEEDED,
        allowed_decisions=[TaskQueryDecision.RESUME, TaskQueryDecision.CANCEL],
    )
    tq_signed = sign_durable_frame(
        identity=worker_id,
        kind="task.question",
        team=TEAM,
        body=build_task_question_body(
            query=tq,
            task_id="sub_pool_1",
            can_answer="lead",
            sequence=1,
            require_delivery_ref=False,
        ),
        audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "lead_1"},
        issued_at=clock.now,
        agent="worker_1",
    )
    v_tq = _verify(trust, tq_signed, receiver=Receiver(INSTALLATION, TEAM, "agent", "lead_1", lead_id.runtime), now=clock.now)
    dec_tq = decode_agent_task_question(v_tq, receiver_agent_id="lead_1")
    assert dec_tq.purpose_type == "runtime_pause" and dec_tq.task_query_envelope is not None

    esc_help = ManagerEscalationContext(
        escalation_id="esc_help_1",
        escalation_type="needs_specialist_support",
        source_task_id="sub_pool_1",
        target_specialist_type="Coder",
    )
    help_signed = sign_durable_frame(
        identity=worker_id,
        kind="task.question",
        team=TEAM,
        body=build_escalation_task_question_body(
            question_id="esc_help_1",
            task_id="sub_pool_1",
            text="Need Coder to patch schema.",
            escalation=esc_help,
            sequence=2,
        ),
        audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "lead_1"},
        issued_at=clock.now,
        agent="worker_1",
    )
    v_help = _verify(trust, help_signed, receiver=Receiver(INSTALLATION, TEAM, "agent", "lead_1", lead_id.runtime), now=clock.now)
    dec_help = decode_agent_task_question(v_help, receiver_agent_id="lead_1")
    assert dec_help.purpose_type == "help" and dec_help.escalation_context is not None
    assert dec_help.escalation_context.target_specialist_type == "Coder"

    esc_scope = ManagerEscalationContext(
        escalation_id="esc_scope_1",
        escalation_type="manager_review",
        source_task_id="sub_pool_1",
        proposed_config_changes=[{"name": "timeout_seconds", "value": "120"}],
    )
    scope_signed = sign_durable_frame(
        identity=worker_id,
        kind="task.question",
        team=TEAM,
        body=build_escalation_task_question_body(
            question_id="esc_scope_1",
            task_id="sub_pool_1",
            text="Increase timeout to 120s.",
            escalation=esc_scope,
            sequence=3,
        ),
        audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "lead_1"},
        issued_at=clock.now,
        agent="worker_1",
    )
    v_scope = _verify(trust, scope_signed, receiver=Receiver(INSTALLATION, TEAM, "agent", "lead_1", lead_id.runtime), now=clock.now)
    dec_scope = decode_agent_task_question(v_scope, receiver_agent_id="lead_1")
    assert dec_scope.purpose_type == "scope" and dec_scope.escalation_context is not None
    assert dec_scope.escalation_context.proposed_config_changes == [{"name": "timeout_seconds", "value": "120"}]

    cred_req = SecureCredentialCollectionRequest(
        credential_request_id="cred_req_w1",
        parent_task_id="sub_pool_1",
        service_name="GitHub",
        credential_key="github_pat",
        purpose="Clone private repo",
    )
    signup_req = SignupAutomationRequest(
        signup_request_id="signup_req_w1",
        parent_task_id="sub_pool_1",
        service_name="Acme",
        signup_url="https://acme.example/signup",
        credential_key="acme_login",
    )
    for idx, req_obj in enumerate((cred_req, signup_req), start=4):
        setup_q_signed = sign_durable_frame(
            identity=worker_id,
            kind="task.question",
            team=TEAM,
            body=build_setup_task_question_body(req_obj, task_id="sub_pool_1", sequence=idx),
            audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "lead_1"},
            issued_at=clock.now,
            agent="worker_1",
        )
        v_sq = _verify(trust, setup_q_signed, receiver=Receiver(INSTALLATION, TEAM, "agent", "lead_1", lead_id.runtime), now=clock.now)
        dec_sq = decode_agent_task_question(v_sq, receiver_agent_id="lead_1")
        assert dec_sq.purpose_type == "setup" and dec_sq.setup_service and dec_sq.setup_need

    ans_signed = sign_durable_frame(
        identity=lead_id,
        kind="task.answer",
        team=TEAM,
        body=build_task_answer_body(
            question_id="esc_help_1",
            task_id="sub_pool_1",
            text="Proceed with option A.",
            selected_choice_ids=["opt_a"],
            decision="resume",
        ),
        audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "worker_1"},
        authority=root_auth,
        issued_at=clock.now,
        agent=lead_agent,
    )
    v_ans = _verify(trust, ans_signed, receiver=Receiver(INSTALLATION, TEAM, "agent", "worker_1", worker_id.runtime), now=clock.now)
    assert v_ans.raw["body"]["question_id"] == "esc_help_1"

    # 10. task.progress & task.account.
    prog_signed = sign_durable_frame(
        identity=worker_id,
        kind="task.progress",
        team=TEAM,
        body=build_task_progress_body(
            task_id="sub_pool_1",
            sequence=1,
            custody_token=1,
            status="Running analysis",
            state="working",
        ),
        audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "lead_1"},
        issued_at=clock.now,
        agent="worker_1",
    )
    v_prog = _verify(trust, prog_signed, receiver=Receiver(INSTALLATION, TEAM, "agent", "lead_1", lead_id.runtime), now=clock.now)
    dec_prog = decode_task_progress(v_prog)
    assert dec_prog.custody_token == 1 and dec_prog.state == "working"

    acct_signed = sign_durable_frame(
        identity=worker_id,
        kind="task.account",
        team=TEAM,
        body={
            "task_id": "sub_pool_1",
            "steer_id": "steer_1",
            "sequence": 1,
            "stage": {"type": "safe_point", "note": "Paused cleanly before deploy."},
        },
        audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "lead_1"},
        issued_at=clock.now,
        agent="worker_1",
    )
    v_acct = _verify(trust, acct_signed, receiver=Receiver(INSTALLATION, TEAM, "agent", "lead_1", lead_id.runtime), now=clock.now)
    dec_acct = decode_task_account(v_acct)
    assert dec_acct.steer_id == "steer_1" and dec_acct.stage_type == "safe_point"


def test_protocol1_custody_gating_snapshot_persistence_and_zero_legacy_custody_writes(
    tmp_path: Path,
) -> None:
    """A2: protocol1_custody tasks skip runtime_task_custody, gate first turn on awaiting_custody,
    keep pool slots occupied until confirmed/dropped, and survive snapshot round-trips."""

    db_path = tmp_path / "runtime_custody_gating.db"
    storage = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(db_path)))
    repo = create_runtime_state_repository(storage)
    manager = TaskManager(storage_settings=storage)
    manager.set_owner_identity("worker_1", "Worker 1", TEAM, "Researcher")

    def _legacy_custody_rows() -> list[tuple[str, str]]:
        with sqlite3.connect(db_path) as conn:
            return conn.execute(
                "SELECT task_id, holder_agent_id FROM runtime_task_custody WHERE team_id = ? ORDER BY task_id",
                (TEAM,),
            ).fetchall()

    # 1. Admit protocol 1 pool task awaiting custody (owner_person_id=None until custody.confirmed).
    p1_task = Task(
        task_id="task_p1_pool",
        parent_task_id="task_root_pool",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Pool task",
    )
    p1_header = MessageHeader(from_agent_id="lead_1", to_routing_path="worker_1", agent_signature="")
    p1_meta = MessageMeta(from_agent_name="lead_1", is_response_requested=True)
    admitted, _ = admit_task_with_replay(
        manager,
        p1_task,
        p1_header,
        p1_meta,
        owner_person_id=None,
        protocol1_custody=True,
        protocol1_root_task_id="task_root_1",
        protocol1_origin="delegation",
        awaiting_custody=True,
        awaiting_custody_since=format_timestamp(NOW),
    )
    assert admitted is True
    # ZERO rows written to legacy runtime_task_custody for protocol 1 tasks!
    assert _legacy_custody_rows() == []

    # 2. Task stays in task_queue (blocking pool intake and NOT stripped by reconcile_queue),
    # while get_next_task_to_process refuses to start its first model turn.
    reconcile_queue(manager)
    assert list(manager.task_state.task_queue) == ["task_p1_pool"]
    info = manager.get_task_info("task_p1_pool")
    assert info is not None and info.awaiting_custody is True
    assert not any(
        (entry.details or {}).get("event") == QUEUE_REPAIR_EVENT for entry in info.task.execution_history
    )
    assert manager.get_next_task_to_process() is None

    fake_worker = SimpleNamespace(
        _worker_ready=True,
        get_exit_event=lambda: SimpleNamespace(is_set=lambda: False),
        paused=False,
        _pool_draining=False,
        is_executing=False,
        task_manager=manager,
        deferred_inbox=[],
    )
    assert may_take_pool_task(fake_worker) is False

    # Snapshot round-trip preserves protocol1_custody + awaiting_custody fields cleanly.
    loaded_rows = repo.load_task_runtime_by_owner("worker_1")
    assert len(loaded_rows) == 1
    raw_row = loaded_rows[0]
    snap = decode_runtime_snapshot(raw_row.runtime_state_json)
    assert len(snap.tasks) == 1
    assert snap.tasks[0].protocol1_custody is True
    assert snap.tasks[0].protocol1_root_task_id == "task_root_1"
    assert snap.tasks[0].protocol1_origin == "delegation"
    assert snap.tasks[0].awaiting_custody is True
    restored = restore_snapshot_state(
        [SnapshotSource(owner_agent_id="worker_1", updated_at=raw_row.updated_at, snapshot=snap)],
        cancelled=set(),
        plans_enabled=False,
        objectives_enabled=False,
        logger=manager._logger,
    )
    restored_info = restored.task_state.tasks["task_p1_pool"]
    assert restored_info.protocol1_custody is True and restored_info.awaiting_custody is True
    assert restored_info.protocol1_root_task_id == "task_root_1"
    assert restored_info.protocol1_origin == "delegation"

    # 3. Admit a legacy (7b) task alongside it: legacy task DOES claim runtime_task_custody,
    # and get_next_task_to_process skips the awaiting_custody p1 task to run the ready legacy task!
    legacy_task = Task(task_id="task_legacy_7b", task_type=MessageMetaType.REQUEST, problem_statement="Legacy task")
    assert manager.add_task(
        legacy_task,
        MessageHeader(from_agent_id="lead_1", to_routing_path="worker_1", agent_signature=""),
        MessageMeta(from_agent_name="lead_1", is_response_requested=True),
        owner_person_id="usr_alice",
    )
    assert _legacy_custody_rows() == [("task_legacy_7b", "worker_1")]
    assert manager.get_next_task_to_process() == "task_legacy_7b"
    assert list(manager.task_state.task_queue) == ["task_p1_pool"]

    # 4. confirm_protocol1_custody enforces monotonic sequence, attaches owner & window & task_context,
    # leaves runtime_task_custody untouched, and unblocks get_next_task_to_process!
    clock = _FakeClock(NOW)
    _, gw_id, _, _, _, _ = _build_trust_and_hosts(tmp_path / "trust_p1", clock)
    from custom_messages.wire.authority_bindings import AuthorityTokenRecord

    pool_auth = AuthorityTokenRecord.model_validate(
        root_task_token(
            gw_id,
            team=TEAM,
            person_ref="p-alice11111111111111111",
            root_task_id="task_root_pool",
            request_id="req_root_pool",
            issued=clock.now,
        )
    )
    assert confirm_protocol1_custody(
        manager,
        "task_p1_pool",
        custody_token=1,
        sequence=1,
        custody_window={"renewed_by": "host_record", "seconds": 300},
        owner_person_id="usr_alice",
        task_context=pool_auth,
    ) is True
    # Duplicate/stale sequence <= 1 is ignored.
    assert confirm_protocol1_custody(
        manager,
        "task_p1_pool",
        custody_token=1,
        sequence=1,
        custody_window={"renewed_by": "host_record", "seconds": 300},
    ) is False
    assert _legacy_custody_rows() == [("task_legacy_7b", "worker_1")]
    confirmed_info = manager.get_task_info("task_p1_pool")
    assert confirmed_info is not None
    assert confirmed_info.awaiting_custody is False
    assert confirmed_info.custody_token == 1
    assert confirmed_info.custody_sequence == 1
    assert confirmed_info.owner_person_id == "usr_alice"
    assert confirmed_info.meta.gateway_context is not None
    assert confirmed_info.meta.gateway_context.task_context == pool_auth
    assert manager.get_next_task_to_process() == "task_p1_pool"

    # Incremental single-task save (save_task_runtime_task) works for protocol1_custody=True
    # without falsely raising TaskCustodyTakenOver.
    p1_snap_rec = capture_task(confirmed_info)
    repo.save_task_runtime_task(
        owner_agent_id="worker_1",
        task=p1_snap_rec,
        task_plan_links={},
        task_objective_links={},
        plan_objective_links={},
    )

    # 5. drop_unconfirmed_protocol1_task removes a lost/timed-out pool task cleanly and frees pool intake.
    p1_lost = Task(task_id="task_p1_lost", task_type=MessageMetaType.REQUEST, problem_statement="Lost race")
    assert manager.add_task(
        p1_lost,
        p1_header,
        p1_meta,
        owner_person_id=None,
        protocol1_custody=True,
        awaiting_custody=True,
        awaiting_custody_since=format_timestamp(NOW),
        custody_sequence=2,
    )
    assert may_take_pool_task(fake_worker) is False
    # Stale custody.moved (sequence <= 2) is ignored.
    assert drop_unconfirmed_protocol1_task(manager, "task_p1_lost", sequence=2) is False
    assert manager.get_task_info("task_p1_lost") is not None
    # Higher sequence drops the task cleanly without touching runtime_task_custody.
    assert drop_unconfirmed_protocol1_task(manager, "task_p1_lost", sequence=3) is True
    assert manager.get_task_info("task_p1_lost") is None
    assert list(manager.task_state.task_queue) == []
    assert _legacy_custody_rows() == [("task_legacy_7b", "worker_1")]
    assert may_take_pool_task(fake_worker) is True


def test_c21_custody_timeout_race_legacy_guard_and_existing_task_context_preservation(
    tmp_path: Path,
) -> None:
    """C21: guard legacy tasks, prevent timeout-after-confirmation drops, and preserve existing task_context."""

    from custom_messages.contracts.routing_v1 import GatewayContext
    from custom_messages.wire.authority_bindings import AuthorityTokenRecord

    db_path = tmp_path / "c21.db"
    storage = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(db_path)))
    manager = TaskManager(storage_settings=storage)
    manager.set_owner_identity("worker_1", "Worker 1", TEAM, "Researcher")
    clock = _FakeClock(NOW)
    _, gw_id, _, _, _, _ = _build_trust_and_hosts(tmp_path / "trust_c21", clock)
    auth_a = AuthorityTokenRecord.model_validate(
        root_task_token(
            gw_id,
            team=TEAM,
            person_ref="p-alice11111111111111111",
            root_task_id="task_root_a",
            request_id="req_a",
            issued=clock.now,
        )
    )
    auth_b = AuthorityTokenRecord.model_validate(
        root_task_token(
            gw_id,
            team=TEAM,
            person_ref="p-bob2222222222222222222",
            root_task_id="task_root_b",
            request_id="req_b",
            issued=clock.now,
        )
    )

    # 1. Legacy task is refused by both confirm_protocol1_custody and drop_unconfirmed_protocol1_task.
    legacy = Task(task_id="task_legacy_guard", task_type=MessageMetaType.REQUEST, problem_statement="Legacy")
    assert manager.add_task(
        legacy,
        MessageHeader(from_agent_id="lead_1", to_routing_path="worker_1", agent_signature=""),
        MessageMeta(from_agent_name="lead_1", is_response_requested=True),
        owner_person_id="usr_alice",
    )
    assert confirm_protocol1_custody(
        manager,
        "task_legacy_guard",
        custody_token=1,
        sequence=1,
        custody_window={"renewed_by": "host_record", "seconds": 300},
    ) is False
    assert drop_unconfirmed_protocol1_task(
        manager,
        "task_legacy_guard",
        sequence=1,
        require_unconfirmed=False,
    ) is False
    legacy_info = manager.get_task_info("task_legacy_guard")
    assert legacy_info is not None and legacy_info.protocol1_custody is False

    # 2. Named protocol 1 subtask with existing owner_person_id and task_context preserves BOTH on confirm.
    named_task = Task(
        task_id="task_named_c21",
        parent_task_id="task_root_a",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Named",
    )
    assert manager.add_task(
        named_task,
        MessageHeader(from_agent_id="lead_1", to_routing_path="worker_1", agent_signature=""),
        MessageMeta(
            from_agent_name="lead_1",
            is_response_requested=True,
            gateway_context=GatewayContext(task_context=auth_a, canonical_user_id="usr_alice"),
        ),
        owner_person_id="usr_alice",
        protocol1_custody=True,
        awaiting_custody=True,
        awaiting_custody_since=format_timestamp(NOW),
    )
    assert confirm_protocol1_custody(
        manager,
        "task_named_c21",
        custody_token=1,
        sequence=1,
        custody_window={"renewed_by": "host_record", "seconds": 300},
        owner_person_id="usr_bob",
        task_context=auth_b,
    ) is True
    confirmed = manager.get_task_info("task_named_c21")
    assert confirmed is not None
    assert confirmed.owner_person_id == "usr_alice"
    assert confirmed.meta.gateway_context is not None
    assert confirmed.meta.gateway_context.task_context == auth_a

    # 3. Racing timeout (sequence=None) after custody.confirmed NEVER drops the confirmed task.
    assert drop_unconfirmed_protocol1_task(manager, "task_named_c21", sequence=None) is False
    assert drop_unconfirmed_protocol1_task(
        manager, "task_named_c21", sequence=None, require_unconfirmed=False
    ) is False
    assert drop_unconfirmed_protocol1_task(
        manager, "task_named_c21", sequence=2, require_unconfirmed=True
    ) is False
    assert manager.get_task_info("task_named_c21") is not None

    # 4. Explicit custody.moved with sequence > custody_sequence and require_unconfirmed=False drops it.
    assert drop_unconfirmed_protocol1_task(
        manager, "task_named_c21", sequence=1, require_unconfirmed=False
    ) is False
    assert drop_unconfirmed_protocol1_task(
        manager, "task_named_c21", sequence=2, require_unconfirmed=False
    ) is True
    assert manager.get_task_info("task_named_c21") is None


def test_c22_decode_delegated_task_result_all_outcomes_and_errors_propagation(tmp_path: Path) -> None:
    """C22: decode_delegated_task_result populates task.errors, paused detail/trigger, and file refs."""

    from custom_messages.wire.trust import sign_state

    clock = _FakeClock(NOW)
    trust, _, lead_id, _, _, _ = _build_trust_and_hosts(tmp_path / "trust_c22", clock)
    services_id = example_identity("team-services-1", "test-services-key-1", 2)
    worker_id = example_identity("worker-host-1", "test-worker-key-1", 3)
    worker_agent_type = next(iter(sorted(worker_id.certificate.agent_types)))
    worker_session = sign_state(
        {
            "record": "agent_session",
            "protocol": "1.0-pre",
            "key": f"session.{INSTALLATION}.{TEAM}.s-worker-c22",
            "writer": {
                "type": "host",
                "installation": INSTALLATION,
                "runtime": services_id.certificate.runtime,
                "membership_epoch": services_id.certificate.membership_epoch,
                "key_id": services_id.keys.key_id,
            },
            "sequence": 1,
            "issued_at": format_timestamp(clock.now),
            "expires_at": format_timestamp(clock.now + timedelta(days=7)),
            "body": {
                "session": "s-worker-c22",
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
        services_id.keys.application_key,
    )
    trust.add(json.dumps(worker_session, separators=(",", ":")).encode("utf-8"), now=clock.now)
    worker_id = worker_id.with_session("worker_1", "s-worker-c22")
    lead_agent = next(iter(sorted(lead_id.sessions)))
    receiver = Receiver(INSTALLATION, TEAM, "agent", lead_agent, lead_id.runtime)

    def _decode_outcome(task_id: str, outcome: dict[str, Any], **kwargs: Any) -> Any:
        signed = sign_durable_frame(
            identity=worker_id,
            kind="task.result",
            team=TEAM,
            body={"task_id": task_id, "sequence": 1, "outcome": outcome},
            audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": lead_agent},
            issued_at=clock.now,
            agent="worker_1",
        )
        verified = _verify(trust, signed, receiver=receiver, now=clock.now)
        return decode_delegated_task_result(verified, receiver_agent_id=lead_agent, **kwargs)

    # 1. failed with explicit message
    dec_failed = _decode_outcome(
        "sub_fail_msg",
        {"state": "failed", "custody_token": 1, "failure": {"category": "error", "message": "upstream 502"}},
    )
    assert dec_failed.progress_state is ProgressState.FAILED
    assert dec_failed.envelope.msg_content.errors == ["upstream 502"]
    assert dec_failed.envelope.msg_content.answer.answer == "upstream 502"

    # 2. failed with omitted optional message falls back to failure.category
    dec_failed_cat = _decode_outcome(
        "sub_fail_cat",
        {"state": "failed", "custody_token": 1, "failure": {"category": "deadline_reached"}},
    )
    assert dec_failed_cat.envelope.msg_content.errors == ["deadline_reached"]
    assert dec_failed_cat.envelope.msg_content.answer.answer == "deadline_reached"

    # 3. partial with form=="file" + answer_text_override preserves BOTH answer_text_file and outcome.missing
    file_ref = {
        "sha256": "A" * 43,
        "size": 4096,
        "media_type": "text/plain",
        "name": "partial.txt",
    }
    dec_partial = _decode_outcome(
        "sub_partial",
        {
            "state": "partial",
            "custody_token": 2,
            "answer": {"form": "file", "text_file": file_ref},
            "missing": "Appendix C was not available.",
        },
        answer_text_override="Loaded partial file text.",
    )
    assert dec_partial.progress_state is ProgressState.PARTIAL
    assert dec_partial.answer_text_file == file_ref
    assert dec_partial.envelope.msg_content.answer.answer == "Loaded partial file text."
    assert dec_partial.envelope.msg_content.errors == ["Appendix C was not available."]

    # 4. cancelled preserves wire reason in errors and answer
    dec_cancelled = _decode_outcome(
        "sub_cancelled",
        {"state": "cancelled", "custody_token": 1, "reason": "parent_ended"},
    )
    assert dec_cancelled.progress_state is ProgressState.CANCELLED
    assert dec_cancelled.envelope.msg_content.errors == ["parent_ended"]
    assert dec_cancelled.envelope.msg_content.answer.answer == "parent_ended"

    # 5. paused reads detail or falls back to trigger (not nonexistent outcome.reason)
    dec_paused_detail = _decode_outcome(
        "sub_paused_detail",
        {
            "state": "paused",
            "custody_token": 1,
            "trigger": "provider_overloaded",
            "detail": "Provider returned 529.",
        },
    )
    assert dec_paused_detail.progress_state is ProgressState.PAUSED
    assert dec_paused_detail.envelope.msg_content.answer.answer == "Provider returned 529."
    assert dec_paused_detail.envelope.msg_content.errors is None

    dec_paused_trigger = _decode_outcome(
        "sub_paused_trigger",
        {"state": "paused", "custody_token": 1, "trigger": "context_budget_exceeded"},
    )
    assert dec_paused_trigger.envelope.msg_content.answer.answer == "context_budget_exceeded"
    assert dec_paused_trigger.envelope.msg_content.errors is None

    # 6. yielded & rejected
    dec_yielded = _decode_outcome(
        "sub_yielded",
        {"state": "yielded", "custody_token": 1, "reason": "handoff requested"},
    )
    assert dec_yielded.envelope.msg_content.answer.answer == "handoff requested"
    assert dec_yielded.envelope.msg_content.errors is None

    dec_rejected = _decode_outcome(
        "sub_rejected",
        {"state": "rejected", "reason": "queue_full", "detail": "Worker queue at capacity."},
    )
    assert dec_rejected.progress_state is ProgressState.FAILED
    assert dec_rejected.envelope.msg_content.errors == ["Worker queue at capacity."]

    # 7. End-to-end check: TaskManager.update_subtask_status propagates failed errors into parent_task_info.
    db_path = tmp_path / "c22_tm.db"
    storage = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(db_path)))
    manager = TaskManager(storage_settings=storage)
    manager.set_owner_identity(lead_agent, "TeamArchitect", TEAM, "TeamArchitect")
    parent = Task(task_id="parent_c22", task_type=MessageMetaType.REQUEST, problem_statement="Parent")
    assert manager.add_task(
        parent,
        MessageHeader(from_agent_id="gateway", to_routing_path=lead_agent, agent_signature=""),
        MessageMeta(from_agent_name="gateway", is_response_requested=True),
        owner_person_id="usr_alice",
    )
    sub = Task(
        task_id="sub_fail_msg",
        parent_task_id="parent_c22",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Sub",
    )
    sub_info = manager.add_subtask(
        "parent_c22",
        sub,
        MessageHeader(from_agent_id=lead_agent, to_routing_path="worker_1", agent_signature=""),
        MessageMeta(from_agent_name=lead_agent, to_agent_name="Worker 1", is_response_requested=True),
    )
    assert sub_info is not None
    sub_info.state = dec_failed.progress_state
    sub_info.task.errors = dec_failed.envelope.msg_content.errors
    manager.bubble_subtask_result("parent_c22", "sub_fail_msg")
    parent_info = manager.get_task_info("parent_c22")
    assert parent_info is not None
    assert parent_info.task.errors and any("upstream 502" in err for err in parent_info.task.errors)


def test_c23_is_protocol1_custody_payload_ignores_nested_dict_true(tmp_path: Path) -> None:
    """C23: legacy tasks whose nested details contain {'protocol1_custody': True} are NOT misclassified."""

    from custom_messages.contracts.task_v1 import TaskHistoryEntry
    from storage.runtime_state_repository import _is_protocol1_custody_payload

    db_path = tmp_path / "c23.db"
    storage = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(db_path)))
    manager = TaskManager(storage_settings=storage)
    manager.set_owner_identity("worker_1", "Worker 1", TEAM, "Researcher")

    tricky_legacy = Task(
        task_id="task_legacy_nested_p1",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Inspect protocol1_custody metadata",
        execution_history=[
            TaskHistoryEntry(
                summary="Logged diagnostic payload",
                details={"nested": {"protocol1_custody": True}},
            )
        ],
    )
    assert manager.add_task(
        tricky_legacy,
        MessageHeader(from_agent_id="lead_1", to_routing_path="worker_1", agent_signature=""),
        MessageMeta(from_agent_name="lead_1", is_response_requested=True),
        owner_person_id="usr_alice",
    )

    info = manager.get_task_info("task_legacy_nested_p1")
    assert info is not None and info.protocol1_custody is False
    snap_json = capture_task(info).model_dump_json()
    assert '"protocol1_custody":true' in snap_json.replace(" ", "")
    assert _is_protocol1_custody_payload(snap_json) is False

    with sqlite3.connect(db_path) as conn:
        rows = conn.execute(
            "SELECT task_id, holder_agent_id FROM runtime_task_custody WHERE team_id = ?",
            (TEAM,),
        ).fetchall()
    assert rows == [("task_legacy_nested_p1", "worker_1")]


def test_f16_task_failure_v1_round_trips_through_protocol1_task_result(tmp_path: Path) -> None:
    """F16 (DI-5): _failed_outcome and decode_delegated_task_result preserve TaskFailureV1 across
    provider_limited and worker_lost categories and validate against TaskResultBodyAdapter."""

    from custom_agents.protocol1_work import build_task_result_body
    from custom_messages.contracts.delegated_work_v1 import TaskFailureCategory, TaskFailureV1
    from custom_messages.wire.models import TaskResultBodyAdapter
    from custom_messages.wire.trust import sign_state

    clock = _FakeClock(NOW)
    trust, _gw_id, lead_id, _, _, _ = _build_trust_and_hosts(tmp_path, clock)
    services_id = example_identity("team-services-1", "test-services-key-1", 2)
    worker_id = example_identity("worker-host-1", "test-worker-key-1", 3)
    worker_agent_type = next(iter(sorted(worker_id.certificate.agent_types)))
    worker_session = sign_state(
        {
            "record": "agent_session",
            "protocol": "1.0-pre",
            "key": f"session.{INSTALLATION}.{TEAM}.s-worker-1",
            "writer": {
                "type": "host",
                "installation": INSTALLATION,
                "runtime": services_id.certificate.runtime,
                "membership_epoch": services_id.certificate.membership_epoch,
                "key_id": services_id.keys.key_id,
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
        services_id.keys.application_key,
    )
    trust.add(json.dumps(worker_session, separators=(",", ":")).encode("utf-8"), now=clock.now)
    worker_id = worker_id.with_session("worker_1", "s-worker-1")
    worker_agent = "worker_1"

    # 1. PROVIDER_LIMITED with provider, model_id, status_code, attempts
    failed_provider = Task(
        task_id="sub_f16_rate_limit",
        parent_task_id="root_f16",
        task_type=MessageMetaType.RESPONSE,
        problem_statement="Work",
        task_state=[(ProgressState.FAILED, format_timestamp(clock.now))],
        errors=["HTTP 429 rate limit exceeded"],
        failure=TaskFailureV1(
            category=TaskFailureCategory.PROVIDER_LIMITED,
            provider="openai",
            model_id="gpt-5",
            status_code=429,
            attempts=4,
        ),
    )
    body_pl = build_task_result_body(
        task=failed_provider,
        delivery_ref=None,
        custody_version=2,
        require_delivery_ref=False,
    )
    TaskResultBodyAdapter.validate_python(body_pl)
    assert body_pl["outcome"]["failure"]["category"] == "provider_limited"
    assert body_pl["outcome"]["failure"]["provider"] == "openai"
    assert body_pl["outcome"]["failure"]["model_id"] == "gpt-5"
    assert body_pl["outcome"]["failure"]["status_code"] == 429
    assert body_pl["outcome"]["failure"]["attempts"] == 4

    signed_pl = sign_durable_frame(
        identity=worker_id,
        kind="task.result",
        team=TEAM,
        body=body_pl,
        audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "lead_1"},
        issued_at=clock.now,
        agent=worker_agent,
    )
    verified_pl = verify_frame(
        signed_pl.frame_bytes,
        arrived_on=signed_pl.subject,
        receiver=Receiver(INSTALLATION, TEAM, "agent", "lead_1", lead_id.runtime, agent_role="lead"),
        trust=trust,
        now=clock.now,
        replay=lambda _k: None,
        headers=signed_pl.headers,
        stored_at=clock.now,
    )
    decoded_pl = decode_delegated_task_result(verified_pl, receiver_agent_id="lead_1")
    decoded_task_pl = decoded_pl.envelope.msg_content
    assert isinstance(decoded_task_pl, Task)
    assert decoded_task_pl.failure == TaskFailureV1(
        category=TaskFailureCategory.PROVIDER_LIMITED,
        provider="openai",
        model_id="gpt-5",
        status_code=429,
        attempts=4,
    )
    assert decoded_task_pl.errors == ["HTTP 429 rate limit exceeded"]

    # 2. WORKER_LOST with attempts
    failed_lost = Task(
        task_id="sub_f16_worker_lost",
        parent_task_id="root_f16",
        task_type=MessageMetaType.RESPONSE,
        problem_statement="Work",
        task_state=[(ProgressState.FAILED, format_timestamp(clock.now))],
        errors=["Worker lost 3 times"],
        failure=TaskFailureV1(
            category=TaskFailureCategory.WORKER_LOST,
            attempts=3,
        ),
    )
    body_wl = build_task_result_body(
        task=failed_lost,
        delivery_ref=None,
        custody_version=1,
        require_delivery_ref=False,
    )
    TaskResultBodyAdapter.validate_python(body_wl)
    assert body_wl["outcome"]["failure"]["category"] == "worker_lost"
    assert body_wl["outcome"]["failure"]["attempts"] == 3

    signed_wl = sign_durable_frame(
        identity=worker_id,
        kind="task.result",
        team=TEAM,
        body=body_wl,
        audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "lead_1"},
        issued_at=clock.now,
        agent=worker_agent,
    )
    verified_wl = verify_frame(
        signed_wl.frame_bytes,
        arrived_on=signed_wl.subject,
        receiver=Receiver(INSTALLATION, TEAM, "agent", "lead_1", lead_id.runtime, agent_role="lead"),
        trust=trust,
        now=clock.now,
        replay=lambda _k: None,
        headers=signed_wl.headers,
        stored_at=clock.now,
    )
    decoded_wl = decode_delegated_task_result(verified_wl, receiver_agent_id="lead_1")
    decoded_task_wl = decoded_wl.envelope.msg_content
    assert isinstance(decoded_task_wl, Task)
    assert decoded_task_wl.failure == TaskFailureV1(
        category=TaskFailureCategory.WORKER_LOST,
        attempts=3,
    )
