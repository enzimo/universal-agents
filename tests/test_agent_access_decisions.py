"""Tests for agent-side protocol 1 ``access.decision`` on ``work.control.<agent>`` (Step 9 A3).

Covers:
- ``decode_access_decision`` across all schema states and malformed payloads.
- Sender (``team_services`` only) and audience verification, including C01 gone-predecessor
  drains (``taken_over_from_agent_id``) and ``team_services_task_custody`` holder/terminal checks.
- C02 ``set_up_tools`` deferral (``DeferDelivery('pending_custody_takeover')``) before
  ``on_access_decided`` while lead takeover adoption is in flight, followed by redelivery
  settling the run once adoption completes.
- C04 deterministic ``decision_response(request)`` (stored ``AccessRequestV1`` only, never
  wire-only fields), durable live recovery directive persistence before JetStream ACK,
  crash-recovery exact-block deduplication (single and batch), ``session.resuming`` /
  ``dedupe_key`` guards before ``append_runtime_resume_directive``, concurrent session loss
  fallthrough, and ``TurnStartNotes.append_trailing_directive`` release semantics.
- Store-is-source-of-truth security invariant: wire ``access.decision`` can never grant
  anything the access service has not recorded.
- Full ``AgentProtocol1WorkBridge.handle_control_delivery`` -> ``Protocol1ControlCoordinator``
  -> ``access_request_runtime.handle_access_decision`` + replay ledger integration.
"""

from __future__ import annotations

import asyncio
import copy
import json
import logging
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional
from unittest.mock import AsyncMock

import pytest
from strands.interrupt import InterruptException

from access_control.entities import AgentPrincipal, PersonPrincipal
from access_control.inbox import StoredAccessInbox
from access_control.requests import AccessRequests
from custom_agents import access_request_runtime, access_runtime
from custom_agents.agent_runtime_state import (
    AgentPendingWorkState,
    AgentProtocol1Collaborators,
    AgentRuntimeHousekeepingState,
    AgentStoreRegistry,
    AgentStrandsRuntimeState,
    AgentTurnExecutionState,
    AgentWorkerPoolState,
)
from custom_agents.protocol1_control_work import (
    DecodedAccessDecision,
    Protocol1ControlCoordinator,
    decode_access_decision,
    verify_access_decision_sender_and_audience,
)
from custom_agents.protocol1_work import build_agent_protocol1_work_bridge
from runtime_settings.requester_waits import INTERRUPT_RESPONSE_RECOVERY_EVENT
from custom_agents.task_human_interaction_blockers import (
    get_human_interaction_blocker,
    record_human_interaction_blocker,
)
from runtime_settings.task_blocker_rules import ACCESS_REQUEST_BLOCKER
from custom_agents.task_manager import TaskManager
from storage.task_runtime_state import TurnStartNotes, release_turn_start_notes
from custom_agents.task_steering_runtime import send_interrupt_request_for_result
from custom_agents.tool_setup_run_runtime import run_repository
from custom_messages.contracts.access_v2 import (
    AccessLevel,
    AccessReviewChoice,
    TargetKind,
    TargetRefV1,
)
from custom_messages.contracts.routing_v1 import (
    GatewayContext,
    MessageHeader,
    MessageMeta,
)
from custom_messages.contracts.task_v1 import (
    ACCESS_REQUEST_ID_KEY,
    ACCESS_REQUEST_IDS_KEY,
    Task,
)
from custom_messages.enums import MessageMetaType, ProgressState
from custom_messages.records.tool_setup_runs import (
    PIECE_ACCESS,
    RUN_WAITING,
    WAITING,
    RunPieceV1,
    ToolSetupRunV1,
)
from custom_messages.wire.encoding import format_timestamp
from custom_messages.wire.frame import (
    FrameRefused,
    Receiver,
    VerifiedFrame,
    verify_frame,
)
from custom_messages.wire.models import AccessDecisionBody
from custom_messages.wire.trust import sign_state
from protocol1_durable.durable_outbox import sign_durable_frame
from storage.protocol1_durable_types import DeferDelivery, DeliveryRefused, DurableDelivery
from storage.config import (
    SqliteStorageSettings,
    StorageSettings,
    resolve_storage_settings,
)
from storage.protocol1_replay_ledger import ReplayAdmission, ReplayStatus
from storage.team_custody_repository import NewTaskCustodyRequest, TeamCustodyRepository
from tests import message_contract_support as fixtures
from tests.access_workflow_support import BINARY, needs_cedar
from tests.broker_access_support import (
    forget_task_context_keys,
    signed_task_token,
    use_broker_authority_verifier,
)
from tests.task_work_support import acting_as, bind_turn, set_agent_ref
from tests.test_access_request_tools import Context
from tests.test_protocol1_durable_receiver import (
    INSTALLATION,
    TEAM,
    _BindOnlyFakeJetStream,
    _FakeClock,
)
from tests.test_protocol1_trust_kernel import example_identity

pytestmark = needs_cedar

OWNER = PersonPrincipal("user-1", TEAM, ("owner",))
SCHEDULES_TARGET = TargetRefV1(kind=TargetKind.TOOL, id="fn:schedules")


@pytest.fixture(autouse=True)
def _register_access_decision_hook():
    yield


@pytest.fixture
def access_env(tmp_path: Path):
    forget_task_context_keys()
    use_broker_authority_verifier()
    access_runtime._runtime_access.cache_clear()
    storage = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / "manager.db")}})
    yield storage
    access_runtime._runtime_access.cache_clear()
    forget_task_context_keys()
    set_agent_ref(None)


def _make_agent(
    tmp_path: Path,
    *,
    agent_id: str = "agent-worker-1",
    agent_type: str = "WebResearchAgent",
    lead: bool = False,
    task_id: str = "task_ad_1",
    add_task: bool = True,
) -> SimpleNamespace:
    manager = TaskManager(db_path=str(tmp_path / "manager.db"))
    manager.set_owner_identity(agent_id, agent_type, TEAM, agent_type)
    if add_task:
        signed = signed_task_token(OWNER.person_id, team_id=TEAM, roles=OWNER.roles)
        meta = MessageMeta(conversation_id="conv-1", msg_correlation_id="corr-1")
        meta.gateway_context = GatewayContext(
            task_context=signed,
            delivery_ref="dr_" + "A" * 43,
            canonical_user_id=OWNER.person_id,
        )
        manager.add_task(
            Task(task_id=task_id, task_type=MessageMetaType.REQUEST),
            MessageHeader(from_agent_id="gateway"),
            meta,
            owner_person_id=None,
        )
    return SimpleNamespace(
        id=agent_id,
        name=agent_type,
        named_agent_type=agent_type,
        team_id=TEAM,
        is_team_lead=lead,
        access_role="team_lead" if lead else "worker",
        authorization_config={"enabled": True, "cedar_binary_path": str(BINARY)},
        task_manager=manager,
        instance_root=None,
        instance_config_path=None,
        test_task_id=task_id,
        turn_execution=AgentTurnExecutionState(
            interrupted_turn_sessions={},
            pending_interrupt_responses={},
            processed_task_steering_ids=set(),
        ),
        paused=False,
        is_executing=False,
        main_lane_busy=False,
        should_exit=asyncio.Event(),
        pending_work=AgentPendingWorkState(task=None),
        stores=AgentStoreRegistry(),
        strands_runtime=AgentStrandsRuntimeState(),
        protocol1=AgentProtocol1Collaborators(),
        worker_pool_state=AgentWorkerPoolState(),
        continue_pending_work=AsyncMock(),
        mid_turn_steering={},
        runtime_housekeeping=AgentRuntimeHousekeepingState(agent_id_by_name={}),
        named_agent_type_queue_map={},
        logger=logging.getLogger(f"test.{agent_id}"),
        team_comms=SimpleNamespace(send_message=AsyncMock()),
    )


def _build_identities() -> tuple[Any, Any, Any]:
    trust = fixtures.trust_store()
    lead_id = example_identity("lead-host-1", "test-lead-key-1", 3, sessions={"lead": "s-lead-1"})
    ts_id = example_identity("team-services-1", "test-services-key-1", 2)
    return trust, lead_id, ts_id


def _record_claimed_custody(
    custody_repo: TeamCustodyRepository,
    *,
    clock: _FakeClock,
    task_id: str,
    holder_agent_id: str,
    terminal_outcome: Optional[str] = None,
) -> Any:
    from uuid import uuid4

    req = NewTaskCustodyRequest(
        team_id=TEAM,
        task_id=task_id,
        root_task_id=task_id,
        parent_task_id=None,
        request_id=f"req_{task_id}",
        task_number=1,
        origin="gateway_chat",
        requester_id="web",
        requester_target="edge",
        target_kind="agent",
        target_id=holder_agent_id,
        dispatch_message_id=str(uuid4()),
        authority_token=None,
        person_ref="p-Owner00000000000000001",
        schedule_id=None,
        objective_id=None,
        copy_expires_at=clock.now + timedelta(days=7),
        now=clock.now,
    )
    custody_repo.record_task_request_copy(req)
    claim = custody_repo.process_claim(
        team_id=TEAM,
        task_id=task_id,
        claimant_agent_id=holder_agent_id,
        claimant_runtime_id="lead-host-1",
        claimant_agent_type="TeamArchitect",
        claimant_roles=frozenset({"lead_host"}),
        claimant_agent_types=frozenset({"TeamArchitect"}),
        claimant_session_role="lead",
        custody_window={"renewed_by": "host_record", "seconds": 300},
        now=clock.now,
        claimant_session_id="s-lead-1",
    )
    assert claim.decision == "confirmed"
    assert claim.record is not None
    if terminal_outcome is not None:
        res = custody_repo.record_task_result_copy(
            team_id=TEAM,
            task_id=task_id,
            sender_agent_id=holder_agent_id,
            sender_is_team_services=False,
            outcome_state=terminal_outcome,
            outcome_custody_token=claim.record.custody_token,
            now=clock.now + timedelta(seconds=10),
        )
        assert res.applied is True
        return res.record
    return claim.record


def _sign_and_verify_access_decision(
    *,
    clock: _FakeClock,
    signer_identity: Any,
    trust: Any,
    target_agent_id: str,
    body: dict[str, Any],
    team_id: str = TEAM,
    receiver_agent_id: Optional[str] = None,
    receiver_team: Optional[str] = None,
    receiver_target: str = "agent",
    audience_override: Optional[dict[str, Any]] = None,
    signer_agent: Optional[str] = None,
) -> tuple[VerifiedFrame, bytes]:
    audience = audience_override or {
        "installation": INSTALLATION,
        "team": team_id,
        "target": receiver_target,
        "id": target_agent_id,
    }
    signed = sign_durable_frame(
        identity=signer_identity,
        kind="access.decision",
        team=team_id,
        body=body,
        audience=audience,
        agent=signer_agent,
        issued_at=clock.now,
    )
    subject = signed.subject
    receiver = Receiver(
        INSTALLATION,
        receiver_team or team_id,
        audience["target"],
        receiver_agent_id or audience["id"],
        "lead-host-1",
        agent_role="lead",
    )
    verified = verify_frame(
        signed.frame_bytes,
        arrived_on=subject,
        trust=trust,
        receiver=receiver,
        replay=lambda _key: None,
        now=clock.now,
        stored_at=clock.now,
        headers=signed.headers,
    )
    return verified, signed.frame_bytes


async def _pause_on_access_request(agent: SimpleNamespace, *, tool_id: str = "fn:schedules") -> str:
    from custom_tools.providers import access as access_tools

    set_agent_ref(agent)
    context = Context()
    with pytest.raises(InterruptException) as raised:
        await asyncio.to_thread(
            access_tools.request_access,
            tool_id=tool_id,
            level="write",
            reason="Need access",
            tool_context=context,
        )
    request_id = context.raised[0]["access_request_id"]
    task_id = agent.test_task_id
    info = agent.task_manager.get_task_info(task_id)
    bind_turn(info.task.task_id)
    await send_interrupt_request_for_result(
        agent,
        result=SimpleNamespace(interrupts=[raised.value.interrupt]),
        task=info.task,
        msg_header=info.header,
        msg_meta=info.meta,
        invoke_kwargs={},
        callback_handler=lambda **_: None,
        full_prompt="",
    )
    return request_id


def _people_requests(agent: Any) -> AccessRequests:
    service = access_runtime.runtime_access(agent).service
    return AccessRequests(service=service, inbox=StoredAccessInbox(service.store), lead_agent_type="TeamArchitect")


def test_decode_access_decision_all_states_and_invalid_inputs() -> None:
    clock = _FakeClock()
    trust, _lead_id, ts_id = _build_identities()

    until_ts = format_timestamp(clock.now + timedelta(hours=4))
    cases: list[tuple[dict[str, Any], dict[str, Any]]] = [
        (
            {
                "state": "granted",
                "level": "write",
                "lifetime": "until",
                "expires_at": until_ts,
            },
            {"state": "granted", "level": "write", "lifetime": "until", "expires_at": until_ts},
        ),
        (
            {"state": "handed_down", "level": "read", "lifetime": "task"},
            {"state": "handed_down", "level": "read", "lifetime": "task"},
        ),
        ({"state": "already_held"}, {"state": "already_held"}),
        (
            {"state": "denied", "note": "Use read-only next time"},
            {"state": "denied", "note": "Use read-only next time"},
        ),
        (
            {"state": "refused", "code": "invalid_target", "message": "Points to a file"},
            {"state": "refused", "refused_code": "invalid_target", "refused_message": "Points to a file"},
        ),
        ({"state": "withdrawn", "by": "person_message"}, {"state": "withdrawn", "withdrawn_by": "person_message"}),
        ({"state": "waiting", "decider": "administrator"}, {"state": "waiting", "decider": "administrator"}),
        ({"state": "change_decided", "choice": "use_change", "note": "ok"}, {"state": "change_decided", "note": "ok"}),
        ({"state": "change_not_decided"}, {"state": "change_not_decided"}),
    ]

    for idx, (status_obj, expected_attrs) in enumerate(cases):
        verified, _ = _sign_and_verify_access_decision(
            clock=clock,
            signer_identity=ts_id,
            trust=trust,
            target_agent_id="agent-w1",
            body={"request_id": f"req_{idx}", "task_id": f"task_{idx}", "status": status_obj},
        )
        decoded = decode_access_decision(verified)
        assert decoded.request_id == f"req_{idx}"
        assert decoded.task_id == f"task_{idx}"
        assert decoded.sender_is_team_services is True
        assert decoded.sender_agent_id is None
        for attr, value in expected_attrs.items():
            assert getattr(decoded, attr) == value

    # Wrong verified body type raises TypeError via VerifiedFrame.require_body.
    with pytest.raises(TypeError):
        decode_access_decision(replace(verified, body="not-a-map"))  # type: ignore[arg-type]

    # Malformed AccessDecisionBody payloads raise ValueError.
    for bad_body in (
        AccessDecisionBody.model_construct(
            request_id="",
            task_id="t1",
            status=SimpleNamespace(state="denied"),
        ),
        AccessDecisionBody.model_construct(
            request_id="r1",
            task_id="",
            status=SimpleNamespace(state="denied"),
        ),
        AccessDecisionBody.model_construct(
            request_id="r1",
            task_id="t1",
            status=SimpleNamespace(state="bogus_state"),
        ),
    ):
        with pytest.raises(ValueError):
            decode_access_decision(replace(verified, body=bad_body))


@pytest.mark.asyncio
async def test_sender_audience_and_waiting_phase4_guards(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    clock = _FakeClock()
    trust, _lead_id, ts_id = _build_identities()
    agent = _make_agent(tmp_path, agent_id="agent-w1")
    coord = Protocol1ControlCoordinator(agent_id="agent-w1", clock=lambda: clock.now)

    # Non-team_services sender is refused even if DecodedAccessDecision had matching audience.
    verified_ok, _ = _sign_and_verify_access_decision(
        clock=clock,
        signer_identity=ts_id,
        trust=trust,
        target_agent_id="agent-w1",
        body={"request_id": "req_1", "task_id": "task_ad_1", "status": {"state": "denied"}},
    )
    decoded_forged = DecodedAccessDecision(
        request_id="req_1",
        task_id="task_ad_1",
        state="denied",
        level=None,
        lifetime=None,
        expires_at=None,
        note=None,
        withdrawn_by=None,
        refused_code=None,
        refused_message=None,
        decider=None,
        sender_agent_id="lead-1",
        sender_runtime="rt_lead",
        sender_is_team_services=False,
        expires_at_frame=clock.now + timedelta(days=1),
    )
    with pytest.raises(FrameRefused) as refused_sender:
        verify_access_decision_sender_and_audience(
            decoded_forged,
            verified_ok,
            expected_agent_id="agent-w1",
            team_id=TEAM,
        )
    assert refused_sender.value.code == "wrong_sender"
    assert refused_sender.value.at == "/issuer"

    # Cross-installation and cross-team access.decision spoofing is refused with FrameRefused (F4 / SEC-1).
    bad_issuer_team = copy.deepcopy(verified_ok)
    object.__setattr__(bad_issuer_team.frame.issuer, "team", "other_team")
    with pytest.raises(FrameRefused) as refused_issuer_team:
        verify_access_decision_sender_and_audience(
            decode_access_decision(verified_ok),
            bad_issuer_team,
            expected_agent_id="agent-w1",
            team_id=TEAM,
        )
    assert refused_issuer_team.value.code == "wrong_sender"

    bad_issuer_inst = copy.deepcopy(verified_ok)
    object.__setattr__(bad_issuer_inst.frame.issuer, "installation", "install_peer")
    with pytest.raises(FrameRefused) as refused_issuer_inst:
        verify_access_decision_sender_and_audience(
            decode_access_decision(verified_ok),
            bad_issuer_inst,
            expected_agent_id="agent-w1",
            team_id=TEAM,
        )
    assert refused_issuer_inst.value.code == "wrong_sender"

    bad_aud_team = copy.deepcopy(verified_ok)
    object.__setattr__(bad_aud_team.frame.audience, "team", "other_team")
    with pytest.raises(FrameRefused) as refused_aud_team:
        verify_access_decision_sender_and_audience(
            decode_access_decision(verified_ok),
            bad_aud_team,
            expected_agent_id="agent-w1",
            team_id=TEAM,
        )
    assert refused_aud_team.value.code == "wrong_team"
    assert refused_aud_team.value.at == "/audience/team"

    # Mismatched audience.id is refused with FrameRefused('wrong_audience') (F4 / SEC-2).
    decoded_ok = decode_access_decision(verified_ok)
    with pytest.raises(FrameRefused) as refused_aud:
        await coord.handle_access_decision(
            decoded_ok,
            verified_ok,
            agent=agent,
            team_id=TEAM,
            taken_over_from_agent_id="other-agent",
        )
    assert refused_aud.value.code == "wrong_audience"
    assert refused_aud.value.at == "/audience/id"

    # 'waiting' is a clean no-op.
    verified_wait, _ = _sign_and_verify_access_decision(
        clock=clock,
        signer_identity=ts_id,
        trust=trust,
        target_agent_id="agent-w1",
        body={"request_id": "req_wait", "task_id": "task_ad_1", "status": {"state": "waiting", "decider": "person"}},
    )
    assert (
        await coord.handle_access_decision(
            decode_access_decision(verified_wait), verified_wait, agent=agent, team_id=TEAM
        )
        == "waiting_noop"
    )

    # Phase 4 change-review states now route through the access decision handler
    # (unknown cases log change_review_decision_notice_ignored and return ignored).
    for p4_status in ({"state": "change_decided", "choice": "use_change"}, {"state": "change_not_decided"}):
        verified_p4, _ = _sign_and_verify_access_decision(
            clock=clock,
            signer_identity=ts_id,
            trust=trust,
            target_agent_id="agent-w1",
            body={"request_id": f"req_{p4_status['state']}", "task_id": "task_ad_1", "status": p4_status},
        )
        with caplog.at_level(logging.WARNING, logger="custom_agents.change_review_runtime"):
            result = await coord.handle_access_decision(
                decode_access_decision(verified_p4), verified_p4, agent=agent, team_id=TEAM
            )
        assert result == "ignored"
    assert "event=change_review_decision_notice_ignored" in caplog.text


@pytest.mark.asyncio
async def test_c01_gone_predecessor_drain_and_custody_holder_checks(access_env, tmp_path: Path) -> None:
    """C01: taken_over_from_agent_id audience check, deposed-holder refusal, and terminal custody cleanup."""

    clock = _FakeClock()
    trust, _lead_id, ts_id = _build_identities()
    custody_repo = TeamCustodyRepository(
        StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "custody.db")))
    )

    # 1. Adopted task: old lead gone, new lead holds custody and drains control~lead-old.
    new_lead = _make_agent(tmp_path, agent_id="lead-new", agent_type="TeamArchitect", lead=True, task_id="task_c01")
    req_id = await _pause_on_access_request(new_lead)
    new_lead.turn_execution.interrupted_turn_sessions.clear()  # restarted lead holds adopted task without live turn
    _people_requests(new_lead).decide(req_id, OWNER, AccessReviewChoice.APPROVE)

    _record_claimed_custody(custody_repo, clock=clock, task_id="task_c01", holder_agent_id="lead-new")
    verified_for_old, _ = _sign_and_verify_access_decision(
        clock=clock,
        signer_identity=ts_id,
        trust=trust,
        target_agent_id="lead-old",
        body={
            "request_id": req_id,
            "task_id": "task_c01",
            "status": {"state": "granted", "level": "write", "lifetime": "until_revoked"},
        },
    )
    coord = Protocol1ControlCoordinator(agent_id="lead-new", clock=lambda: clock.now)

    # Without taken_over_from_agent_id, audience.id == lead-old is refused with FrameRefused('wrong_audience').
    with pytest.raises(FrameRefused) as refused_direct:
        await coord.handle_access_decision(
            decode_access_decision(verified_for_old),
            verified_for_old,
            agent=new_lead,
            team_id=TEAM,
            team_custody_repo=custody_repo,
        )
    assert refused_direct.value.code == "wrong_audience"

    # With taken_over_from_agent_id="lead-old", audience matches and custody confirms lead-new -> resumes!
    outcome = await coord.handle_access_decision(
        decode_access_decision(verified_for_old),
        verified_for_old,
        agent=new_lead,
        team_id=TEAM,
        team_custody_repo=custody_repo,
        taken_over_from_agent_id="lead-old",
    )
    assert outcome == "resumed_from_directive"
    assert new_lead.task_manager.get_task_info("task_c01").state == ProgressState.ACCEPTED
    await asyncio.wait_for(new_lead.pending_work.task, 2)

    # 2. Deposed holder: custody moved to "lead-other" before custody.moved arrived -> refuse with token!
    deposed_lead = _make_agent(
        tmp_path, agent_id="lead-deposed", agent_type="TeamArchitect", lead=True, task_id="task_c01_dep"
    )
    req_dep = await _pause_on_access_request(deposed_lead, tool_id="fn:publishing")
    _people_requests(deposed_lead).decide(req_dep, OWNER, AccessReviewChoice.APPROVE)
    row_dep = _record_claimed_custody(custody_repo, clock=clock, task_id="task_c01_dep", holder_agent_id="lead-other")
    verified_dep, _ = _sign_and_verify_access_decision(
        clock=clock,
        signer_identity=ts_id,
        trust=trust,
        target_agent_id="lead-deposed",
        body={
            "request_id": req_dep,
            "task_id": "task_c01_dep",
            "status": {"state": "granted", "level": "write", "lifetime": "until_revoked"},
        },
    )
    coord_dep = Protocol1ControlCoordinator(agent_id="lead-deposed", clock=lambda: clock.now)
    with pytest.raises(DeliveryRefused) as refused_deposed:
        await coord_dep.handle_access_decision(
            decode_access_decision(verified_dep),
            verified_dep,
            agent=deposed_lead,
            team_id=TEAM,
            team_custody_repo=custody_repo,
        )
    assert refused_deposed.value.reason == "not_holder"
    assert refused_deposed.value.task_id == "task_c01_dep"
    assert refused_deposed.value.current_custody_token == row_dep.custody_token
    # Local task was NOT resumed by the deposed holder.
    assert deposed_lead.task_manager.get_task_info("task_c01_dep").state == ProgressState.WAITING
    assert "task_c01_dep" not in deposed_lead.turn_execution.pending_interrupt_responses

    # 3. Terminal custody: clears stale ACCESS_REQUEST_BLOCKER and returns 'task_terminal'.
    term_dir = tmp_path / "term"
    term_dir.mkdir()
    term_lead = _make_agent(
        term_dir, agent_id="lead-term", agent_type="TeamArchitect", lead=True, task_id="task_c01_term"
    )
    req_term = await _pause_on_access_request(term_lead, tool_id="fn:schedules")
    _people_requests(term_lead).decide(req_term, OWNER, AccessReviewChoice.APPROVE)
    assert get_human_interaction_blocker(term_lead.task_manager, "task_c01_term") is not None
    _record_claimed_custody(
        custody_repo,
        clock=clock,
        task_id="task_c01_term",
        holder_agent_id="lead-term",
        terminal_outcome="completed",
    )
    verified_term, _ = _sign_and_verify_access_decision(
        clock=clock,
        signer_identity=ts_id,
        trust=trust,
        target_agent_id="lead-term",
        body={
            "request_id": req_term,
            "task_id": "task_c01_term",
            "status": {"state": "granted", "level": "write", "lifetime": "until_revoked"},
        },
    )
    coord_term = Protocol1ControlCoordinator(agent_id="lead-term", clock=lambda: clock.now)
    assert (
        await coord_term.handle_access_decision(
            decode_access_decision(verified_term),
            verified_term,
            agent=term_lead,
            team_id=TEAM,
            team_custody_repo=custody_repo,
        )
        == "task_terminal"
    )
    assert get_human_interaction_blocker(term_lead.task_manager, "task_c01_term") is None


@pytest.mark.asyncio
async def test_c02_set_up_tools_run_deferred_during_pending_custody_takeover(access_env, tmp_path: Path) -> None:
    """C02: When a new lead has a takeover in flight (task_info is None), access.decision defers
    BEFORE calling on_access_decided so the set_up_tools run is NOT stopped with task_ended."""

    clock = _FakeClock()
    trust, _lead_id, ts_id = _build_identities()
    custody_repo = TeamCustodyRepository(
        StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "custody_c02.db")))
    )

    # Old lead creates an access request and a waiting set_up_tools run.
    old_lead = _make_agent(tmp_path, agent_id="lead-old", agent_type="TeamArchitect", lead=True, task_id="task_setup_1")
    req_id = await _pause_on_access_request(old_lead, tool_id="fn:schedules")
    _people_requests(old_lead).decide(req_id, OWNER, AccessReviewChoice.APPROVE)

    setup_run = ToolSetupRunV1(
        run_id="run_c02_1",
        team_id=TEAM,
        task_id="task_setup_1",
        person_id=OWNER.person_id,
        agent_id="lead-old",
        agent_type="TeamArchitect",
        tool_ids=("fn:schedules",),
        purpose="Schedule reports",
        status=RUN_WAITING,
        pieces=(
            RunPieceV1(
                piece_id="p_access_1",
                tool_id="fn:schedules",
                kind=PIECE_ACCESS,
                status=WAITING,
                request_id=req_id,
            ),
        ),
    )
    run_repository(old_lead).create(setup_run)

    _record_claimed_custody(custody_repo, clock=clock, task_id="task_setup_1", holder_agent_id="lead-old")

    # New lead starts up in its own TaskManager DB (task_info not yet adopted!) while sharing the
    # team's setup run store & access store; takeover from lead-old is in flight.
    new_lead = _make_agent(
        tmp_path,
        agent_id="lead-new",
        agent_type="TeamArchitect",
        lead=True,
        task_id="task_setup_1",
        add_task=False,
    )
    # Remove task_setup_1 from new_lead's in-memory TaskManager so get_task_info returns None
    # (simulating adoption in flight), while the SQLite DB still holds the access + setup run tables.
    new_lead.task_manager.task_state.tasks.pop("task_setup_1", None)
    assert new_lead.task_manager.get_task_info("task_setup_1") is None

    takeover_in_flight = {"task_setup_1": "lead-old"}
    new_lead.protocol1.custody_coordinator = SimpleNamespace(
        pending_takeover_from_holder=lambda tid: takeover_in_flight.get(tid)
    )

    verified, _ = _sign_and_verify_access_decision(
        clock=clock,
        signer_identity=ts_id,
        trust=trust,
        target_agent_id="lead-old",
        body={
            "request_id": req_id,
            "task_id": "task_setup_1",
            "status": {"state": "granted", "level": "write", "lifetime": "until_revoked"},
        },
    )
    coord = Protocol1ControlCoordinator(agent_id="lead-new", clock=lambda: clock.now)

    # Delivery during in-flight takeover MUST defer rather than calling on_access_decided.
    with pytest.raises(DeferDelivery) as deferred:
        await coord.handle_access_decision(
            decode_access_decision(verified),
            verified,
            agent=new_lead,
            team_id=TEAM,
            team_custody_repo=custody_repo,
            taken_over_from_agent_id="lead-old",
        )
    assert deferred.value.reason == "pending_custody_takeover"
    assert deferred.value.delay_seconds == pytest.approx(0.5)

    # Setup run MUST still be RUN_WAITING (NOT stopped with task_ended!).
    preserved = run_repository(new_lead).get("run_c02_1")
    assert preserved is not None
    assert preserved.status == RUN_WAITING
    assert preserved.stop_reason == ""

    # Adoption finishes: task_info is restored and custody moves to lead-new.
    signed = signed_task_token(OWNER.person_id, team_id=TEAM, roles=OWNER.roles)
    meta = MessageMeta(conversation_id="conv-1", msg_correlation_id="corr-1")
    meta.gateway_context = GatewayContext(
        task_context=signed,
        delivery_ref="dr_" + "A" * 43,
        canonical_user_id=OWNER.person_id,
    )
    new_lead.task_manager.add_task(
        Task(task_id="task_setup_1", task_type=MessageMetaType.REQUEST),
        MessageHeader(from_agent_id="gateway"),
        meta,
        owner_person_id=None,
    )
    takeover_in_flight.clear()
    # Reassign custody explicitly to lead-new via take_over_custody / new claim after adoption.
    custody_repo_adopted = TeamCustodyRepository(
        StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "custody_c02_adopted.db")))
    )
    _record_claimed_custody(custody_repo_adopted, clock=clock, task_id="task_setup_1", holder_agent_id="lead-new")

    outcome = await coord.handle_access_decision(
        decode_access_decision(verified),
        verified,
        agent=new_lead,
        team_id=TEAM,
        team_custody_repo=custody_repo_adopted,
        taken_over_from_agent_id="lead-old",
    )
    assert outcome == "tool_setup_run_handled"
    settled = run_repository(new_lead).get("run_c02_1")
    assert settled is not None
    assert settled.status != RUN_WAITING
    assert settled.stop_reason != "task_ended"


@pytest.mark.asyncio
async def test_c04_durable_live_resume_crash_dedupe_resuming_guard_and_turn_notes(
    access_env, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C04: deterministic decision_response, durable recovery directive before ACK, crash-restart
    byte-identical deduplication, dedupe_key/session.resuming guards, concurrent session loss,
    and TurnStartNotes.append_trailing_directive release semantics."""

    worker = _make_agent(tmp_path, agent_id="agent-w-c04", task_id="task_c04")
    req_id = await _pause_on_access_request(worker)
    decided = _people_requests(worker).decide(
        req_id, OWNER, AccessReviewChoice.DENY, note="Not needed for this report"
    )

    # 1. decision_response is derived strictly from stored AccessRequestV1 (includes stored note,
    # never wire-only fields like level/lifetime/expires_at).
    resp = access_request_runtime.decision_response(decided)
    assert resp == {
        "kind": access_request_runtime.ACCESS_DECISION_RESPONSE_KIND,
        "access_request_id": req_id,
        "status": "denied",
        "note": "Not needed for this report",
    }

    wire_decision = DecodedAccessDecision(
        request_id=req_id,
        task_id="task_c04",
        state="denied",
        level=None,
        lifetime=None,
        expires_at=None,
        note="Wire note ignored in favor of stored AccessRequestV1",
        withdrawn_by=None,
        refused_code=None,
        refused_message=None,
        decider=None,
        sender_agent_id=None,
        sender_runtime="ts-1",
        sender_is_team_services=True,
        expires_at_frame=datetime.now(timezone.utc) + timedelta(days=7),
    )

    # 2. Live resume persists recovery directive + INTERRUPT_RESPONSE_RECOVERY_EVENT BEFORE returning.
    outcome = await access_request_runtime.handle_access_decision(worker, decision=wire_decision)
    assert outcome == "resumed_live"
    session = worker.turn_execution.interrupted_turn_sessions["task_c04"]
    persisted_directive = worker.task_manager.read_runtime_resume_directive("task_c04")
    assert persisted_directive is not None
    assert persisted_directive == session.pending_recovery_directive
    assert '"status": "denied"' in persisted_directive
    assert "Not needed for this report" in persisted_directive
    assert "Wire note ignored" not in persisted_directive
    recovery_events = [
        e.details
        for e in worker.task_manager.get_task_info("task_c04").task.execution_history
        if (e.details or {}).get("event") == INTERRUPT_RESPONSE_RECOVERY_EVENT
    ]
    assert len(recovery_events) == 1
    assert recovery_events[0]["request_id"] == req_id
    assert recovery_events[0]["status"] == "denied"
    await asyncio.wait_for(worker.pending_work.task, 2)

    # 3. C04 guard: duplicate dedupe_key or session.resuming=True returns duplicate_live_resume
    # WITHOUT calling append_runtime_resume_directive!
    append_spy = AsyncMock(side_effect=AssertionError("append_runtime_resume_directive must not be called"))
    original_append = worker.task_manager.append_runtime_resume_directive
    monkeypatch.setattr(worker.task_manager, "append_runtime_resume_directive", append_spy)
    assert await access_request_runtime.handle_access_decision(worker, decision=wire_decision) == "duplicate_live_resume"

    # Even if dedupe_key is cleared, session.resuming=True blocks append_runtime_resume_directive.
    worker.turn_execution.processed_task_steering_ids.clear()
    session.resuming = True
    assert await access_request_runtime.handle_access_decision(worker, decision=wire_decision) == "duplicate_live_resume"
    append_spy.assert_not_called()
    monkeypatch.setattr(worker.task_manager, "append_runtime_resume_directive", original_append)

    # 4. C04 TurnStartNotes.append_trailing_directive release semantics:
    # Simulate resume_interrupted_task_turn moving pending_recovery_directive into TurnStartNotes
    # and verify release_turn_start_notes removes only that exact block while preserving other notes.
    prior_note = "Earlier restart note kept for turn."
    worker.task_manager.task_state.runtime_resume_directives["task_c04"] = f"{prior_note}\n\n{persisted_directive}"
    start_notes = TurnStartNotes.append_trailing_directive(None, "task_c04", session.pending_recovery_directive)
    assert start_notes is not None
    assert start_notes.trailing_resume_directives == (persisted_directive,)
    changed = release_turn_start_notes(worker.task_manager.task_state, start_notes, logging.getLogger("test.notes"))
    assert changed is True
    assert worker.task_manager.task_state.runtime_resume_directives["task_c04"] == prior_note

    # 5. C04 crash window: restore persisted_directive as if agent crashed right after live persist
    # (before resume_interrupted_task_turn ran), clear live session, and run resume_decided_access_waits.
    worker.task_manager.task_state.runtime_resume_directives["task_c04"] = persisted_directive
    worker.turn_execution.interrupted_turn_sessions.clear()
    worker.turn_execution.pending_interrupt_responses.clear()
    worker.pending_work.task = None
    resumed = await access_request_runtime.resume_decided_access_waits(worker, now=100.0)
    assert resumed == 1
    # Exact-block dedupe keeps ONE copy (no stacked duplicate directives!).
    after_restart = worker.task_manager.read_runtime_resume_directive("task_c04")
    assert after_restart == persisted_directive
    assert get_human_interaction_blocker(worker.task_manager, "task_c04") is None
    assert worker.task_manager.get_task_info("task_c04").state == ProgressState.ACCEPTED
    await asyncio.wait_for(worker.pending_work.task, 2)


@pytest.mark.asyncio
async def test_c04_batch_crash_recovery_deduplicates_and_session_vanish_fallthrough(
    access_env, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Batch pause live persistence + crash recovery produces byte-identical directive,
    and vanishing live session during persist falls through cleanly without double-appending."""

    from custom_tools.providers import access as access_tools

    worker = _make_agent(tmp_path, agent_id="agent-w-batch", task_id="task_batch_c04")
    set_agent_ref(worker)
    c1 = Context("tu-1")
    with pytest.raises(InterruptException) as r1:
        await asyncio.to_thread(
            access_tools.request_access, tool_id="fn:schedules", level="write", reason="r1", tool_context=c1
        )
    c2 = Context("tu-2")
    with pytest.raises(InterruptException):
        await asyncio.to_thread(
            access_tools.request_access, tool_id="fn:publishing", level="write", reason="r2", tool_context=c2
        )
    req1 = c1.raised[0]["access_request_id"]
    req2 = c2.raised[0]["access_request_id"]

    # Pause once on a batch interrupt naming both requests.
    batch_interrupt = r1.value.interrupt
    batch_interrupt.reason[ACCESS_REQUEST_IDS_KEY] = [req1, req2]
    info = worker.task_manager.get_task_info("task_batch_c04")
    bind_turn(info.task.task_id)
    await send_interrupt_request_for_result(
        worker,
        result=SimpleNamespace(interrupts=[batch_interrupt]),
        task=info.task,
        msg_header=info.header,
        msg_meta=info.meta,
        invoke_kwargs={},
        callback_handler=lambda **_: None,
        full_prompt="",
    )

    _people_requests(worker).decide(req1, OWNER, AccessReviewChoice.APPROVE)
    _people_requests(worker).decide(req2, OWNER, AccessReviewChoice.DENY, note="No publish")

    # Simulate live session disappearing right after durable directive append.
    original_append_history = worker.task_manager.append_history_entry
    append_directive_calls = 0
    original_append_dir = worker.task_manager.append_runtime_resume_directive

    def _counting_append_dir(tid: str, text: str) -> Any:
        nonlocal append_directive_calls
        append_directive_calls += 1
        return original_append_dir(tid, text)

    def _drop_session_on_history(*args: Any, **kwargs: Any) -> Any:
        res = original_append_history(*args, **kwargs)
        worker.turn_execution.interrupted_turn_sessions.pop("task_batch_c04", None)
        return res

    monkeypatch.setattr(worker.task_manager, "append_runtime_resume_directive", _counting_append_dir)
    monkeypatch.setattr(worker.task_manager, "append_history_entry", _drop_session_on_history)

    decision = DecodedAccessDecision(
        request_id=req2,
        task_id="task_batch_c04",
        state="denied",
        level=None,
        lifetime=None,
        expires_at=None,
        note="No publish",
        withdrawn_by=None,
        refused_code=None,
        refused_message=None,
        decider=None,
        sender_agent_id=None,
        sender_runtime="ts-1",
        sender_is_team_services=True,
        expires_at_frame=datetime.now(timezone.utc) + timedelta(days=7),
    )
    outcome = await access_request_runtime.handle_access_decision(worker, decision=decision)
    assert outcome == "resumed_from_directive"
    assert append_directive_calls == 1
    directive = worker.task_manager.read_runtime_resume_directive("task_batch_c04") or ""
    assert req1 in directive and req2 in directive and "No publish" in directive
    assert get_human_interaction_blocker(worker.task_manager, "task_batch_c04") is None
    assert worker.task_manager.get_task_info("task_batch_c04").state == ProgressState.ACCEPTED
    await asyncio.wait_for(worker.pending_work.task, 2)


@pytest.mark.asyncio
async def test_store_is_source_of_truth_and_never_grants_unrecorded_access(
    access_env, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A3 security: wire access.decision claiming 'granted' when store has DENIED or WAITING
    never grants access and logs a warning."""

    worker = _make_agent(tmp_path, agent_id="agent-w-sec", task_id="task_sec_1")
    req_id = await _pause_on_access_request(worker, tool_id="fn:schedules")

    # 1. Store is still WAITING -> wire 'granted' is ignored completely.
    forged_granted = DecodedAccessDecision(
        request_id=req_id,
        task_id="task_sec_1",
        state="granted",
        level="full",
        lifetime="until_revoked",
        expires_at=None,
        note=None,
        withdrawn_by=None,
        refused_code=None,
        refused_message=None,
        decider=None,
        sender_agent_id=None,
        sender_runtime="ts-1",
        sender_is_team_services=True,
        expires_at_frame=datetime.now(timezone.utc) + timedelta(days=7),
    )
    with caplog.at_level(logging.WARNING, logger="custom_agents.access_request_runtime"):
        assert await access_request_runtime.handle_access_decision(worker, decision=forged_granted) == "ignored"
    assert "why=still_waiting" in caplog.text
    assert "task_sec_1" not in worker.turn_execution.pending_interrupt_responses

    # 2. Store records DENIED -> wire 'granted' logs state mismatch and resumes as DENIED; Cedar still denies!
    _people_requests(worker).decide(req_id, OWNER, AccessReviewChoice.DENY, note="Admin refused")
    with caplog.at_level(logging.WARNING, logger="custom_agents.access_request_runtime"):
        outcome = await access_request_runtime.handle_access_decision(worker, decision=forged_granted)
    assert outcome == "resumed_live"
    assert "event=access_decision_state_mismatch" in caplog.text
    staged = worker.turn_execution.pending_interrupt_responses["task_sec_1"]
    assert staged.interrupt_responses[0]["response"]["status"] == "denied"
    assert staged.interrupt_responses[0]["response"]["note"] == "Admin refused"
    with acting_as(worker):
        assert access_runtime.decide_call(worker, "create_scheduled_job", {}).allowed is False
    await asyncio.wait_for(worker.pending_work.task, 2)

    # 3. Wrong task_id -> ignored.
    wrong_task = DecodedAccessDecision(
        request_id=req_id,
        task_id="task_other",
        state="denied",
        level=None,
        lifetime=None,
        expires_at=None,
        note=None,
        withdrawn_by=None,
        refused_code=None,
        refused_message=None,
        decider=None,
        sender_agent_id=None,
        sender_runtime="ts-1",
        sender_is_team_services=True,
        expires_at_frame=datetime.now(timezone.utc) + timedelta(days=7),
    )
    assert await access_request_runtime.handle_access_decision(worker, decision=wrong_task) == "ignored"


@pytest.mark.asyncio
async def test_end_to_end_bridge_control_delivery_and_replay_ledger(access_env, tmp_path: Path) -> None:
    """build_agent_protocol1_work_bridge wires access.decision through Protocol1ControlCoordinator
    and records replay ONLY when handling succeeds (not on DeferDelivery or DeliveryRefused)."""

    clock = _FakeClock()
    trust, lead_id, ts_id = _build_identities()
    agent = _make_agent(tmp_path, agent_id="agent-e2e-lead", agent_type="TeamArchitect", lead=True, task_id="task_e2e")
    req_id = await _pause_on_access_request(agent)
    _people_requests(agent).decide(req_id, OWNER, AccessReviewChoice.APPROVE)

    host_stub = SimpleNamespace(
        team=TEAM,
        profile=SimpleNamespace(runtime=lead_id.runtime),
        host=SimpleNamespace(identity=lead_id, js=_BindOnlyFakeJetStream(), nc=None),
        loop=asyncio.get_running_loop(),
    )
    bridge = build_agent_protocol1_work_bridge(
        agent,
        host_stub,
        inbox_ready=lambda: True,
        on_admitted=lambda: None,
        clock=lambda: clock.now,
    )
    agent.protocol1.work_bridge = bridge

    verified_ok, raw_ok = _sign_and_verify_access_decision(
        clock=clock,
        signer_identity=ts_id,
        trust=trust,
        target_agent_id="agent-e2e-lead",
        body={
            "request_id": req_id,
            "task_id": "task_e2e",
            "status": {"state": "granted", "level": "write", "lifetime": "until_revoked"},
        },
    )
    admission_ok = ReplayAdmission.from_verified(
        bridge._replay_ledger.receiver_scope,
        verified_ok,
        now=clock.now,
    )
    delivery_ok = DurableDelivery(
        verified=verified_ok,
        admission=admission_ok,
        message=None,
        stored_at=clock.now,
        arrived_on=verified_ok.frame.subject,
    )

    # 1. Wrong audience refused with FrameRefused('wrong_audience') -> replay ledger NOT written!
    verified_wrong, _raw_wrong = _sign_and_verify_access_decision(
        clock=clock,
        signer_identity=ts_id,
        trust=trust,
        target_agent_id="other-agent",
        body={
            "request_id": req_id,
            "task_id": "task_e2e",
            "status": {"state": "granted", "level": "write", "lifetime": "until_revoked"},
        },
    )
    admission_wrong = ReplayAdmission.from_verified(
        bridge._replay_ledger.receiver_scope,
        verified_wrong,
        now=clock.now,
    )
    with pytest.raises(FrameRefused) as refused:
        await bridge.handle_control_delivery(
            DurableDelivery(
                verified=verified_wrong,
                admission=admission_wrong,
                message=None,
                stored_at=clock.now,
                arrived_on=verified_wrong.frame.subject,
            )
        )
    assert refused.value.code == "wrong_audience"
    assert bridge._replay_ledger.lookup(admission_wrong.replay_key) is None

    # 1b. F12 (TST-5): DeferDelivery through bridge.handle_control_delivery leaves replay ledger empty!
    saved_sessions = dict(agent.turn_execution.interrupted_turn_sessions)
    saved_blocker = agent.task_manager.task_state.human_interaction_blockers.pop("task_e2e", None)
    agent.turn_execution.interrupted_turn_sessions.clear()
    agent.task_manager.update_main_task_state("task_e2e", ProgressState.IN_PROGRESS, clock.now.isoformat())
    with pytest.raises(DeferDelivery) as deferred_bridge:
        await bridge.handle_control_delivery(delivery_ok)
    assert deferred_bridge.value.reason == "access_wait_not_staged"
    assert bridge._replay_ledger.lookup(admission_ok.replay_key) is None
    # Restore staged pause so step 2 succeeds.
    agent.turn_execution.interrupted_turn_sessions.update(saved_sessions)
    if saved_blocker is not None:
        agent.task_manager.task_state.human_interaction_blockers["task_e2e"] = saved_blocker
    agent.task_manager.update_main_task_state("task_e2e", ProgressState.WAITING, clock.now.isoformat())

    # 2. Valid delivery succeeds, persists recovery directive, stages live resume, and commits replay.
    status = await bridge.handle_control_delivery(delivery_ok)
    assert status is ReplayStatus.NEW
    assert bridge._replay_ledger.lookup(admission_ok.replay_key) is not None
    assert "task_e2e" in agent.turn_execution.pending_interrupt_responses
    assert agent.task_manager.read_runtime_resume_directive("task_e2e") is not None
    await asyncio.wait_for(agent.pending_work.task, 2)


@pytest.mark.asyncio
async def test_local_terminal_archived_and_unknown_task_handling(access_env, tmp_path: Path) -> None:
    """handle_access_decision clears stale access blockers for local terminal/archived tasks
    and returns 'no_waiting_task' when no active or archived task exists."""

    # 1. Local terminal task clears stale ACCESS_REQUEST_BLOCKER and returns 'task_terminal'.
    worker = _make_agent(tmp_path, agent_id="agent-term-local", task_id="task_term_local")
    req_id = await _pause_on_access_request(worker)
    _people_requests(worker).decide(req_id, OWNER, AccessReviewChoice.APPROVE)
    worker.turn_execution.interrupted_turn_sessions.clear()
    worker.task_manager.update_main_task_state(
        "task_term_local", ProgressState.COMPLETED, "2026-12-04T00:00:00+00:00"
    )
    record_human_interaction_blocker(
        worker.task_manager,
        "task_term_local",
        {"kind": ACCESS_REQUEST_BLOCKER, "access_request_id": req_id},
    )
    decision = DecodedAccessDecision(
        request_id=req_id,
        task_id="task_term_local",
        state="granted",
        level="write",
        lifetime="until_revoked",
        expires_at=None,
        note=None,
        withdrawn_by=None,
        refused_code=None,
        refused_message=None,
        decider=None,
        sender_agent_id=None,
        sender_runtime="ts-1",
        sender_is_team_services=True,
        expires_at_frame=datetime.now(timezone.utc) + timedelta(days=7),
    )
    assert await access_request_runtime.handle_access_decision(worker, decision=decision) == "task_terminal"
    assert get_human_interaction_blocker(worker.task_manager, "task_term_local") is None

    # 2. Archived task (removed from active tasks by complete_task, present in DB) -> 'task_terminal'.
    arch_dir = tmp_path / "archived"
    arch_dir.mkdir()
    worker_arch = _make_agent(arch_dir, agent_id="agent-arch", task_id="task_arch")
    req_arch = await _pause_on_access_request(worker_arch)
    _people_requests(worker_arch).decide(req_arch, OWNER, AccessReviewChoice.APPROVE)
    worker_arch.turn_execution.interrupted_turn_sessions.clear()
    worker_arch.task_manager.complete_task("task_arch", "2026-12-04T00:00:01+00:00")
    assert worker_arch.task_manager.get_task_info("task_arch") is None
    assert worker_arch.task_manager.get_task_from_db("task_arch") is not None
    decision_arch = DecodedAccessDecision(
        request_id=req_arch,
        task_id="task_arch",
        state="granted",
        level="write",
        lifetime="until_revoked",
        expires_at=None,
        note=None,
        withdrawn_by=None,
        refused_code=None,
        refused_message=None,
        decider=None,
        sender_agent_id=None,
        sender_runtime="ts-1",
        sender_is_team_services=True,
        expires_at_frame=datetime.now(timezone.utc) + timedelta(days=7),
    )
    assert await access_request_runtime.handle_access_decision(worker_arch, decision=decision_arch) == "task_terminal"

    # 3. Unknown task (neither in active tasks nor in DB) -> 'no_waiting_task'.
    unknown_dir = tmp_path / "unknown"
    unknown_dir.mkdir()
    worker2 = _make_agent(unknown_dir, agent_id="agent-unknown", task_id="task_gone")
    req_gone = await _pause_on_access_request(worker2)
    _people_requests(worker2).decide(req_gone, OWNER, AccessReviewChoice.APPROVE)
    worker2.turn_execution.interrupted_turn_sessions.clear()
    worker2.task_manager.task_state.tasks.pop("task_gone", None)
    decision_gone = DecodedAccessDecision(
        request_id=req_gone,
        task_id="task_gone",
        state="granted",
        level="write",
        lifetime="until_revoked",
        expires_at=None,
        note=None,
        withdrawn_by=None,
        refused_code=None,
        refused_message=None,
        decider=None,
        sender_agent_id=None,
        sender_runtime="ts-1",
        sender_is_team_services=True,
        expires_at_frame=datetime.now(timezone.utc) + timedelta(days=7),
    )
    assert await access_request_runtime.handle_access_decision(worker2, decision=decision_gone) == "no_waiting_task"


@pytest.mark.asyncio
async def test_resume_without_live_turn_is_atomic_and_rolls_back_on_persist_failure(
    access_env, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C10: a transient persistence failure rolls back blocker removal so redelivery never strands a WAITING task."""

    worker = _make_agent(tmp_path, agent_id="agent-c10", task_id="task_c10")
    request_id = await _pause_on_access_request(worker)
    _people_requests(worker).decide(request_id, OWNER, AccessReviewChoice.APPROVE)
    # Simulate restart: live interrupted turn is gone; task waits on ACCESS_REQUEST_BLOCKER.
    worker.turn_execution.interrupted_turn_sessions.clear()
    worker.task_manager.task_state.task_queue.clear()

    decision = DecodedAccessDecision(
        request_id=request_id,
        task_id="task_c10",
        state="granted",
        level="write",
        lifetime="until_revoked",
        expires_at=None,
        note=None,
        withdrawn_by=None,
        refused_code=None,
        refused_message=None,
        decider=None,
        sender_agent_id=None,
        sender_runtime="ts-1",
        sender_is_team_services=True,
        expires_at_frame=datetime.now(timezone.utc) + timedelta(days=7),
    )

    real_persist = worker.task_manager.runtime_snapshot_coordinator._persist_runtime_state
    persist_calls = 0
    fail_once = True

    def _flaky_persist(*args: Any, **kwargs: Any) -> Any:
        nonlocal persist_calls, fail_once
        persist_calls += 1
        if fail_once:
            fail_once = False
            raise RuntimeError("transient sqlite busy")
        return real_persist(*args, **kwargs)

    monkeypatch.setattr(
        worker.task_manager.runtime_snapshot_coordinator, "_persist_runtime_state", _flaky_persist
    )

    with pytest.raises(RuntimeError, match="transient sqlite busy"):
        await access_request_runtime.handle_access_decision(worker, decision=decision)

    # Full rollback: blocker intact, state still WAITING, not queued, no directive left behind.
    assert persist_calls == 1
    blocker = worker.task_manager.task_state.human_interaction_blockers.get("task_c10")
    assert blocker is not None and blocker.get("kind") == ACCESS_REQUEST_BLOCKER
    assert worker.task_manager.get_task_info("task_c10").state == ProgressState.WAITING
    assert "task_c10" not in worker.task_manager.task_state.task_queue
    assert worker.task_manager.read_runtime_resume_directive("task_c10") is None

    # JetStream redelivery succeeds in a single atomic _persist_runtime_state() call.
    outcome = await access_request_runtime.handle_access_decision(worker, decision=decision)
    assert outcome == "resumed_from_directive"
    assert persist_calls == 2
    assert "task_c10" not in worker.task_manager.task_state.human_interaction_blockers
    assert worker.task_manager.get_task_info("task_c10").state == ProgressState.ACCEPTED
    assert list(worker.task_manager.task_state.task_queue) == ["task_c10"]
    assert request_id in (worker.task_manager.read_runtime_resume_directive("task_c10") or "")


def test_legacy_access_request_resolved_removed_from_agent_and_deferred_exemption() -> None:
    """A4/A2: legacy AccessRequestResolvedV1 model, dispatch, and deferred slot exemption are removed."""

    from pydantic import ValidationError

    from custom_messages.contracts import access_v2
    from custom_messages.contracts.envelope_v1 import MessageEnvelope

    assert not hasattr(access_request_runtime, "handle_access_request_resolved")
    assert not hasattr(access_v2, "AccessRequestResolvedV1")
    with pytest.raises(ValidationError):
        MessageEnvelope.model_validate(
            {
                "msg_content": {
                    "message_class": "AccessRequestResolvedV1",
                    "message_id": "m_legacy",
                    "team_id": TEAM,
                    "request_id": "req_legacy",
                },
                "msg_header": {"from_agent_id": "gateway", "to_routing_path": "agent-1"},
                "msg_meta": {},
            }
        )


@pytest.mark.asyncio
async def test_f1_early_decision_defers_post_waiting_check_and_recovery_resumes_live_interrupt(
    access_env, tmp_path: Path
) -> None:
    """F1 (COR-1, CON-1): early access.decision while IN_PROGRESS raises DeferDelivery, post-WAITING check
    resumes already-decided live interrupt, and resume_decided_access_waits resumes live turns under task lock."""

    clock = _FakeClock()
    worker = _make_agent(tmp_path, agent_id="agent-f1", task_id="task_f1")

    # 1. Request persisted while turn is still IN_PROGRESS (before interrupt session / blocker staged).
    req = _people_requests(worker).submit(
        requester=AgentPrincipal(
            agent_id=worker.id, agent_type=worker.named_agent_type, role="worker", team_id=TEAM, work_id="work_f1"
        ),
        person=OWNER,
        target=SCHEDULES_TARGET,
        level=AccessLevel.WRITE,
        reason="Early decision race",
        task_id="task_f1",
        conversation_id="conv-1",
    ).request
    assert req is not None
    _people_requests(worker).decide(req.request_id, OWNER, AccessReviewChoice.APPROVE)
    worker.task_manager.update_main_task_state("task_f1", ProgressState.IN_PROGRESS, clock.now.isoformat())

    decision = DecodedAccessDecision(
        request_id=req.request_id,
        task_id="task_f1",
        state="granted",
        level="write",
        lifetime="until_revoked",
        expires_at=None,
        note=None,
        withdrawn_by=None,
        refused_code=None,
        refused_message=None,
        decider=None,
        sender_agent_id=None,
        sender_runtime="team-services-1",
        sender_is_team_services=True,
        expires_at_frame=clock.now + timedelta(days=1),
    )
    with pytest.raises(DeferDelivery) as deferred:
        await access_request_runtime.handle_access_decision(worker, decision=decision)
    assert deferred.value.reason == "access_wait_not_staged"
    assert deferred.value.delay_seconds == pytest.approx(0.5)

    # 2. Now the turn finishes staging WAITING + live session + blocker -> post-WAITING check resumes it immediately!
    interrupt = SimpleNamespace(
        interrupt_id="int-f1-1",
        reason={
            "kind": ACCESS_REQUEST_BLOCKER,
            ACCESS_REQUEST_ID_KEY: req.request_id,
            ACCESS_REQUEST_IDS_KEY: [req.request_id],
        },
    )
    worker.turn_execution.interrupted_turn_sessions["task_f1"] = SimpleNamespace(
        task_id="task_f1",
        interrupts=[interrupt],
        resuming=False,
        pending_recovery_directive=None,
    )
    record_human_interaction_blocker(
        worker.task_manager,
        "task_f1",
        {
            "kind": ACCESS_REQUEST_BLOCKER,
            ACCESS_REQUEST_ID_KEY: req.request_id,
            ACCESS_REQUEST_IDS_KEY: [req.request_id],
            "interrupt_id": "int-f1-1",
        },
    )
    worker.task_manager.update_main_task_state("task_f1", ProgressState.WAITING, clock.now.isoformat())

    resumed_post_wait = await access_request_runtime.resume_live_access_interrupt_if_decided(worker, "task_f1")
    assert resumed_post_wait is True
    assert "task_f1" in worker.turn_execution.pending_interrupt_responses
    assert worker.task_manager.read_runtime_resume_directive("task_f1") is not None
    await asyncio.wait_for(worker.pending_work.task, 2)

    # 3. Periodic resume_decided_access_waits also resumes a live interrupted turn whose notice never arrived!
    worker2 = _make_agent(tmp_path / "rec", agent_id="agent-f1-rec", agent_type="Analyst", task_id="task_f1_rec")
    req2_id = await _pause_on_access_request(worker2, tool_id="fn:internet")
    _people_requests(worker2).decide(req2_id, OWNER, AccessReviewChoice.APPROVE)
    assert "task_f1_rec" in worker2.turn_execution.interrupted_turn_sessions
    resumed_count = await access_request_runtime.resume_decided_access_waits(worker2, now=100.0)
    assert resumed_count == 1
    assert "task_f1_rec" in worker2.turn_execution.pending_interrupt_responses
    assert worker2.task_manager.read_runtime_resume_directive("task_f1_rec") is not None
    await asyncio.wait_for(worker2.pending_work.task, 2)


@pytest.mark.asyncio
async def test_f2_post_adoption_real_custody_coordinator_defers_and_setup_recovery_reconciles_access(
    access_env, tmp_path: Path
) -> None:
    """F2 (COR-2, CON-3): real Protocol1CustodyCoordinator after rearm_awaiting_tasks (source_owner_agent_id=None)
    defers access.decision with pending_custody_takeover instead of DeliveryRefused('not_holder'), and
    tool_setup_run_runtime._recover_task reconciles decided PIECE_ACCESS pieces."""

    from custom_agents import tool_setup_run_runtime
    from custom_agents.protocol1_custody_runtime import Protocol1CustodyCoordinator
    from custom_messages.records.tool_setup_runs import (
        PIECE_ACCESS,
        RUN_WAITING,
        WAITING,
        RunPieceV1,
        ToolSetupRunV1,
    )

    clock = _FakeClock()
    trust, _lead_id, ts_id = _build_identities()
    custody_repo = TeamCustodyRepository(
        StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "custody_f2.db")))
    )

    new_lead = _make_agent(tmp_path, agent_id="lead-new-f2", agent_type="TeamArchitect", lead=True, task_id="task_f2_pa")
    req = _people_requests(new_lead).submit(
        requester=AgentPrincipal(
            agent_id="lead-old-f2", agent_type="TeamArchitect", role="team_lead", team_id=TEAM, work_id="work_f2_pa"
        ),
        person=OWNER,
        target=SCHEDULES_TARGET,
        level=AccessLevel.WRITE,
        reason="Post-adoption setup run access",
        task_id="task_f2_pa",
        conversation_id="conv-1",
    ).request
    assert req is not None
    _people_requests(new_lead).decide(req.request_id, OWNER, AccessReviewChoice.APPROVE)

    # Mark task as already-adopted awaiting custody takeover from lead-old-f2 (like runtime_recovery).
    info = new_lead.task_manager.get_task_info("task_f2_pa")
    assert info is not None
    info.protocol1_custody = True
    info.awaiting_custody = True
    info.takeover_from_agent_id = "lead-old-f2"
    _record_claimed_custody(custody_repo, clock=clock, task_id="task_f2_pa", holder_agent_id="lead-old-f2")

    # Build a REAL Protocol1CustodyCoordinator and run rearm_awaiting_tasks_on_startup
    # (which leaves source_owner_agent_id=None on post-adoption PendingCustodyTakeover).
    real_custody_coord = Protocol1CustodyCoordinator(
        agent_id="lead-new-f2",
        task_manager=new_lead.task_manager,
        on_timeout_handback=AsyncMock(),
        clock=lambda: clock.now,
    )
    decide_gate = asyncio.Event()

    async def _waiting_custody_decide(*_args: Any, **_kwargs: Any) -> Any:
        await decide_gate.wait()
        return {"outcome": "retry"}

    await real_custody_coord.rearm_awaiting_tasks_on_startup(
        send_custody_decide=_waiting_custody_decide,
        lookup_custody_row=lambda tid: custody_repo.get(TEAM, tid),
    )
    # Pre-adoption lookup returns None because source_owner_agent_id is None, while any_pending returns lead-old-f2!
    assert real_custody_coord.pending_takeover_from_holder("task_f2_pa") is None
    assert real_custody_coord.any_pending_takeover_from_holder("task_f2_pa") == "lead-old-f2"
    new_lead.protocol1.custody_coordinator = real_custody_coord

    verified, _ = _sign_and_verify_access_decision(
        clock=clock,
        signer_identity=ts_id,
        trust=trust,
        target_agent_id="lead-old-f2",
        body={
            "request_id": req.request_id,
            "task_id": "task_f2_pa",
            "status": {"state": "granted", "level": "write", "lifetime": "until_revoked"},
        },
    )
    coord = Protocol1ControlCoordinator(agent_id="lead-new-f2", clock=lambda: clock.now)

    # MUST defer with pending_custody_takeover (NOT refuse with DeliveryRefused('not_holder')!).
    try:
        with pytest.raises(DeferDelivery) as deferred:
            await coord.handle_access_decision(
                decode_access_decision(verified),
                verified,
                agent=new_lead,
                team_id=TEAM,
                team_custody_repo=custody_repo,
                taken_over_from_agent_id="lead-old-f2",
            )
        assert deferred.value.reason == "pending_custody_takeover"
        assert deferred.value.delay_seconds == pytest.approx(0.5)
    finally:
        real_custody_coord.cancel_pending_takeovers(reason="test_done")
        decide_gate.set()

    # 2. tool_setup_run_runtime._recover_task reconciles a WAITING PIECE_ACCESS piece whose request is decided!
    old_updated = datetime.now(timezone.utc) - timedelta(seconds=120)
    setup_run = ToolSetupRunV1(
        run_id="run_f2_recover",
        team_id=TEAM,
        task_id="task_f2_pa",
        agent_id="lead-new-f2",
        agent_type="TeamArchitect",
        person_id=OWNER.person_id,
        interrupt_id="int_f2_setup",
        tool_ids=("fn:schedules",),
        status=RUN_WAITING,
        created_at_utc=old_updated,
        updated_at_utc=old_updated,
        pieces=(
            RunPieceV1(
                piece_id="p_access_f2",
                tool_id="fn:schedules",
                kind=PIECE_ACCESS,
                status=WAITING,
                request_id=req.request_id,
            ),
        ),
    )
    run_repository(new_lead).create(setup_run)
    record_human_interaction_blocker(
        new_lead.task_manager,
        "task_f2_pa",
        {"kind": "tool_setup_run", "run_id": "run_f2_recover", "interrupt_id": "int_f2_setup"},
    )
    new_lead.task_manager.update_main_task_state("task_f2_pa", ProgressState.WAITING, clock.now.isoformat())

    # While the adopted task is still awaiting custody confirmation, recovery does not resume it.
    assert await tool_setup_run_runtime.resume_ended_setup_runs(new_lead, now=400.0, at_start=True) == 0
    # Once custody is confirmed, setup recovery reconciles the decided PIECE_ACCESS piece.
    info.awaiting_custody = False
    resumed_runs = await tool_setup_run_runtime.resume_ended_setup_runs(new_lead, now=500.0, at_start=True)
    assert resumed_runs == 1
    reconciled_run = run_repository(new_lead).get("run_f2_recover")
    assert reconciled_run is not None
    assert reconciled_run.status != RUN_WAITING


def test_f4_federation_agreement_rejects_installation_local_access_kinds() -> None:
    """F4 (SEC-1): TrustStore._keep_agreement rejects installation-local access control kinds."""

    trust = fixtures.trust_store()
    agreement_path = fixtures.TRUST / "agreements" / "install_peer.json"
    base_agreement = json.loads(agreement_path.read_text(encoding="utf-8"))
    for idx, forbidden_kind in enumerate(("access.decision", "access.resolved", "access.request", "access.review"), start=2):
        doc = copy.deepcopy(base_agreement)
        doc["sequence"] = idx
        doc["body"]["kinds"] = ["task.stop", forbidden_kind]
        doc.pop("signature", None)
        doc.pop("body_digest", None)
        signed = sign_state(doc, fixtures.private_key("test-authority-key-1"))
        with pytest.raises(FrameRefused) as exc_info:
            trust.add(json.dumps(signed, separators=(",", ":")).encode("utf-8"), now=fixtures.NOW)
        assert exc_info.value.code == "invalid_body"
        assert exc_info.value.at == "/body/kinds/1"


@pytest.mark.asyncio
async def test_f12_tst5_decided_request_for_decision_ignore_branches_and_none_agent_type(
    access_env, tmp_path: Path
) -> None:
    """F4 + F12 (TST-5): _decided_request_for_decision ignores missing, wrong-team, mismatched-type, and empty-type requests."""

    clock = _FakeClock()
    worker = _make_agent(tmp_path, agent_id="agent-tst5", agent_type="Researcher", task_id="task_tst5")
    req_id = await _pause_on_access_request(worker)
    _people_requests(worker).decide(req_id, OWNER, AccessReviewChoice.APPROVE)

    def _dec(request_id: str, task_id: str = "task_tst5") -> DecodedAccessDecision:
        return DecodedAccessDecision(
            request_id=request_id,
            task_id=task_id,
            state="granted",
            level="write",
            lifetime="until_revoked",
            expires_at=None,
            note=None,
            withdrawn_by=None,
            refused_code=None,
            refused_message=None,
            decider=None,
            sender_agent_id=None,
            sender_runtime="team-services-1",
            sender_is_team_services=True,
            expires_at_frame=clock.now + timedelta(days=1),
        )

    # 1. Missing request -> ignored (unknown_request).
    assert await access_request_runtime.handle_access_decision(worker, decision=_dec("req_missing")) == "ignored"

    # 2. Wrong team -> ignored (unknown_request).
    saved_team = worker.team_id
    worker.team_id = "other_team"
    assert await access_request_runtime.handle_access_decision(worker, decision=_dec(req_id)) == "ignored"
    worker.team_id = saved_team

    # 3. Mismatched requester_agent_type -> ignored (not_this_agents_task).
    worker.named_agent_type = "OtherType"
    assert await access_request_runtime.handle_access_decision(worker, decision=_dec(req_id)) == "ignored"

    # 4. Guard against None == None when both agent.named_agent_type and request.requester_agent_type are None (F4).
    worker.named_agent_type = None
    assert await access_request_runtime.handle_access_decision(worker, decision=_dec(req_id)) == "ignored"