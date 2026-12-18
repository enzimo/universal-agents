"""CP3 tests for R2 ``ask_about_change``, agent-side change-review pause/resume, and C06 probe.

Covers A2 + C06:
- ``ask_about_change(case_id, question)`` input validation, bridge-missing refusal, wire
  ``access.request(what.type="change_review")`` schema conformance (no ``reason``),
  Strands local interrupt pause (``CHANGE_REVIEW_INTERRUPT_KIND``), and ``CHANGE_REVIEW_BLOCKER``
  recording + ``WaitReason.PERSON_DECISION``.
- C09: joining an already-``asked`` case without sending a duplicate wire request; returning
  already-decided cases immediately; forwarding foreign cases to ``team_services`` (``not_own_case``).
- Agent-side ``access.decision`` handling (``change_decided``, ``change_not_decided``, ``withdrawn``,
  ``refused``) for live resume (deterministic recovery directive persisted before ACK + blocker
  cleared via ``clear_answered_blocker_with_resume_note``), restart resume (byte-identical directive,
  atomic blocker clear + ACCEPTED + front enqueue), remote worker host without local DB, and
  still-waiting/tampered notice rejection.
- Scheduler-pass safety net (``resume_decided_change_reviews`` with ``rebind_reviews_for_task``)
  and task-end withdrawal (even with authorization disabled).
- C06 message-during-wait probe for BOTH ``request_access`` and ``ask_about_change`` on BOTH
  lead (root task) and worker (subtask) in BOTH arrival orders (``task.steer`` before
  ``access.decision(withdrawn)`` and ``access.decision`` before ``task.steer``).
"""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest
from strands.interrupt import InterruptException
from strands.types.tools import ToolContext

from access_control.entities import PersonPrincipal
from custom_agents import access_request_runtime, access_runtime
from custom_agents.agent_runtime_state import (
    AgentPendingWorkState,
    AgentProtocol1Collaborators,
    AgentTurnExecutionState,
)
from custom_agents.change_review_runtime import (
    build_change_review_resume_directive,
    decision_response_from_case,
    resume_decided_change_reviews,
)
from custom_agents.lead_steering_runtime import request_priority_steering_turn
from custom_agents.protocol1_control_work import (
    PERSON_GUIDANCE_SOURCE,
    DecodedTaskSteer,
    Protocol1ControlCoordinator,
    apply_protocol1_task_steer,
    decode_access_decision,
)
from custom_agents.runtime_snapshot_codec import capture_runtime_snapshot
from custom_agents.task_human_interaction_blockers import (
    CHANGE_REVIEW_BLOCKER,
    get_human_interaction_blocker,
)
from custom_agents.task_manager import TaskManager
from custom_agents.task_state_transitions import clear_answered_blocker_with_resume_note
from custom_agents.task_steering_runtime import (
    RuntimeSteeringPlugin,
    answers_waiting_question,
    register_protocol1_steering_hooks,
    send_interrupt_request_for_result,
)
from custom_agents.task_wait_reasons import SavedWork, WaitReason, saved_wait_reason
from custom_messages.contracts.routing_v1 import (
    GatewayContext,
    MessageHeader,
    MessageMeta,
)
from custom_messages.contracts.task_v1 import (
    ACCESS_REQUEST_ID_KEY,
    ACCESS_REQUEST_INTERRUPT_KIND,
    CHANGE_REVIEW_CASE_ID_KEY,
    CHANGE_REVIEW_INTERRUPT_KIND,
    CHANGE_REVIEW_REQUEST_ID_KEY,
    Task,
)
from custom_messages.enums import ChangeRecordKind, MessageMetaType, ProgressState
from custom_messages.wire.frame import Receiver, VerifiedFrame, body_model, verify_frame
from custom_tools.providers.change_review import ask_about_change
from custom_tools.runtime_context import task_work
from protocol1_durable.durable_outbox import sign_durable_frame
from storage.change_cases import ChangeCaseStore
from storage.change_ledger import (
    ChangeRequestStore,
    PendingReview,
    RecordRef,
    save_review,
)
from storage.config import resolve_storage_settings
from storage.sql_dialect import SQLITE
from storage.sqlite_connection import connect_sqlite
from tests import message_contract_support as fixtures
from tests.broker_access_support import (
    forget_task_context_keys,
    signed_task_token,
    use_broker_authority_verifier,
)
from tests.task_work_support import set_agent_ref
from tests.test_access_request_tools import Context
from tests.test_protocol1_durable_receiver import INSTALLATION, TEAM, _FakeClock
from tests.test_protocol1_trust_kernel import example_identity

OWNER = PersonPrincipal("user-1", TEAM, ("owner",))
NOW = datetime(2026, 12, 7, 15, 0, 0, tzinfo=timezone.utc)


@pytest.fixture(autouse=True)
def _register_hooks():
    access_request_runtime.register_protocol1_access_decision_hook()
    register_protocol1_steering_hooks()
    yield
    set_agent_ref(None)
    forget_task_context_keys()


@pytest.fixture
def env_storage(tmp_path: Path):
    forget_task_context_keys()
    use_broker_authority_verifier()
    access_runtime._runtime_access.cache_clear()
    storage = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / "manager.db")}})
    yield storage
    access_runtime._runtime_access.cache_clear()
    forget_task_context_keys()
    set_agent_ref(None)


def _build_identities():
    trust = fixtures.trust_store()
    ts_id = example_identity("team-services-1", "test-services-key-1", 2)
    return trust, ts_id


def _sign_and_verify_access_decision(
    *,
    clock: _FakeClock,
    signer_identity: Any,
    trust: Any,
    target_agent_id: str,
    body: dict[str, Any],
) -> VerifiedFrame:
    audience = {"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": target_agent_id}
    signed = sign_durable_frame(
        identity=signer_identity,
        kind="access.decision",
        team=TEAM,
        body=body,
        audience=audience,
        issued_at=clock.now,
    )
    receiver = Receiver(INSTALLATION, TEAM, "agent", target_agent_id, "lead-host-1", agent_role="lead")
    return verify_frame(
        signed.frame_bytes,
        arrived_on=signed.subject,
        trust=trust,
        receiver=receiver,
        replay=lambda _key: None,
        now=clock.now,
        stored_at=clock.now,
        headers=signed.headers,
    )


def _make_agent(
    tmp_path: Path,
    *,
    agent_id: str = "agent-lead-1",
    agent_type: str = "TeamArchitect",
    lead: bool = True,
    task_id: str = "task_cr_1",
    parent_task_id: str | None = None,
    with_storage: bool = True,
    bridge: Any = None,
    mid_turn_steering: bool = True,
) -> tuple[SimpleNamespace, str]:
    db_path = tmp_path / ("manager.db" if with_storage else f"remote_{agent_id}.db")
    manager = TaskManager(db_path=str(db_path))
    manager.set_owner_identity(agent_id, agent_type, TEAM, agent_type)
    req_id = f"req_{task_id}"
    signed = signed_task_token(
        OWNER.person_id,
        team_id=TEAM,
        roles=OWNER.roles,
        root_task_id=task_id if parent_task_id is None else parent_task_id,
        request_id=req_id,
    )
    request_id = req_id
    meta = MessageMeta(conversation_id="conv-cr-1", msg_correlation_id="corr-cr-1")
    meta.gateway_context = GatewayContext(
        task_context=signed,
        delivery_ref="dr_" + "A" * 43,
        canonical_user_id=OWNER.person_id,
    )
    manager.add_task(
        Task(task_id=task_id, parent_task_id=parent_task_id, task_type=MessageMetaType.REQUEST),
        MessageHeader(from_agent_id="gateway" if parent_task_id is None else "agent-lead-1"),
        meta,
        owner_person_id=None,
    )
    manager.update_main_task_state(task_id, ProgressState.IN_PROGRESS, NOW.isoformat())
    storage_settings = (
        resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(db_path)}}) if with_storage else None
    )
    if with_storage and storage_settings is not None:
        ChangeRequestStore(storage_settings).open(
            team_id=TEAM,
            request_id=request_id,
            person_id=OWNER.person_id,
            now=NOW,
            root_task_id=task_id if parent_task_id is None else parent_task_id,
        )
    agent = SimpleNamespace(
        id=agent_id,
        named_agent_type=agent_type,
        team_id=TEAM,
        is_team_lead=lead,
        task_manager=manager,
        storage_settings=storage_settings,
        authorization_config={"enabled": False},
        turn_execution=AgentTurnExecutionState(
            interrupted_turn_sessions={},
            pending_interrupt_responses={},
            pending_proactive_task_steering={},
            processed_task_steering_ids=set(),
            runtime_loop=None,
        ),
        protocol1=AgentProtocol1Collaborators(work_bridge=bridge),
        pending_work=AgentPendingWorkState(
            owned_tasks=set(),
            task=None,
        ),
        paused=False,
        main_lane_busy=False,
        should_exit=asyncio.Event(),
        continue_pending_work=AsyncMock(),
        mid_turn_steering={
            "enabled": mid_turn_steering,
            "apply_proactive_guidance_before_tools": True,
            "interrupt_response_timeout_seconds": 3600.0,
        },
        logger=logging.getLogger("test.cp3"),
        _request_conflict_checks=True,
    )
    return agent, request_id


def _seed_case(
    db_path: Path,
    *,
    request_id: str,
    case_id: str = "case_cp3_1",
    version_shown: str = "ver_digest_1234",
    record_key: str = "sched_1",
) -> ChangeCaseStore:
    storage = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(db_path)}})
    store = ChangeCaseStore(storage)
    review = PendingReview(
        team_id=TEAM,
        request_id=request_id,
        person_id=OWNER.person_id,
        record=RecordRef(ChangeRecordKind.SCHEDULE, record_key),
        shown_position=1,
        case_id=case_id,
        at=NOW,
        version_shown=version_shown,
        planned_fields=("prompt",),
        planned_digest="a" * 64,
        record_label="Weekly report",
        brief_json=json.dumps({"record": "Weekly report", "case_id": case_id, "now": {"prompt": "old"}, "you_planned": {"prompt": "new"}}),
    )
    with connect_sqlite(str(db_path)) as conn:
        conn.begin_write()
        save_review(conn, SQLITE, review)
        conn.commit()
    return store


def _fake_interrupt_result(interrupt_id: str, name: str, reason: dict[str, Any]) -> Any:
    return SimpleNamespace(
        stop_reason="interrupt",
        interrupts=[SimpleNamespace(id=interrupt_id, name=name, reason=reason)],
    )


def test_ask_about_change_validation_and_missing_bridge(env_storage, tmp_path: Path, caplog) -> None:
    agent, _req_id = _make_agent(tmp_path, bridge=None)
    set_agent_ref(agent)
    ctx = Context()
    with task_work("task_cr_1"):
        r1 = json.loads(ask_about_change("", "Which should I use?", tool_context=ctx))
        assert r1["status"] == "refused" and r1["code"] == "invalid_input"

        r2 = json.loads(ask_about_change("case_1", "   ", tool_context=ctx))
        assert r2["status"] == "refused" and r2["code"] == "invalid_input"

        with caplog.at_level(logging.WARNING, logger="custom_tools.providers.change_review"):
            r3 = json.loads(ask_about_change("case_1", "Keep current or use my change?", tool_context=ctx))
        assert r3["status"] == "refused" and r3["code"] == "bridge_unavailable"
        assert "event=change_review_bridge_missing" in caplog.text


@pytest.mark.asyncio
async def test_ask_about_change_wire_request_pause_and_wait_reason(env_storage, tmp_path: Path) -> None:
    sent_calls: list[dict[str, Any]] = []

    async def _fake_send(**kwargs: Any) -> dict[str, Any]:
        # Verify the exact protocol 1 access.request(change_review) body schema (no reason field).
        body = {
            "request_id": kwargs["request_id"],
            "task_id": kwargs["task_id"],
            "what": {
                "type": "change_review",
                "case_id": kwargs["case_id"],
                "question": kwargs["question"],
            },
        }
        adapter, _ = body_model("access.request")
        adapter.validate_python(body)
        sent_calls.append(kwargs)
        return {"state": "waiting", "decider": "person"}

    bridge = SimpleNamespace(send_change_review_request=_fake_send)
    agent, req_id = _make_agent(tmp_path, bridge=bridge)
    agent.turn_execution.runtime_loop = asyncio.get_running_loop()
    _seed_case(tmp_path / "manager.db", request_id=req_id, case_id="case_wire_1")
    set_agent_ref(agent)

    def _call_tool() -> Any:
        ctx = Context(tool_use_id="tu_cr_1")
        with task_work("task_cr_1"):
            return ask_about_change("case_wire_1", "Should I keep Wednesday or switch to Tuesday?", tool_context=ctx)

    with pytest.raises(InterruptException) as exc_info:
        await asyncio.to_thread(_call_tool)

    assert len(sent_calls) == 1
    assert sent_calls[0]["case_id"] == "case_wire_1"
    assert sent_calls[0]["task_id"] == "task_cr_1"
    reason = exc_info.value.interrupt.reason
    assert reason["kind"] == CHANGE_REVIEW_INTERRUPT_KIND
    assert reason[CHANGE_REVIEW_CASE_ID_KEY] == "case_wire_1"
    review_req_id = reason[CHANGE_REVIEW_REQUEST_ID_KEY]
    assert review_req_id == sent_calls[0]["request_id"]

    # Stage the pause through send_interrupt_request_for_result and verify blocker + WaitReason.
    info = agent.task_manager.get_task_info("task_cr_1")
    strands_parts = SimpleNamespace(agent=SimpleNamespace(), replace_before_next_turn=False)
    with task_work("task_cr_1") as work:
        work.strands = strands_parts
        await send_interrupt_request_for_result(
            agent,
            result=_fake_interrupt_result("int_cr_1", "change_review", reason),
            task=info.task,
            msg_header=info.header,
            msg_meta=info.meta,
            invoke_kwargs={},
            callback_handler=lambda **_: None,
            full_prompt="prompt",
        )

    blocker = get_human_interaction_blocker(agent.task_manager, "task_cr_1")
    assert blocker is not None
    assert blocker["kind"] == CHANGE_REVIEW_BLOCKER
    assert blocker[CHANGE_REVIEW_REQUEST_ID_KEY] == review_req_id
    assert blocker[CHANGE_REVIEW_CASE_ID_KEY] == "case_wire_1"
    assert agent.task_manager.get_task_info("task_cr_1").state == ProgressState.WAITING

    snapshot = capture_runtime_snapshot(agent.task_manager, plans_enabled=False, objectives_enabled=False)
    saved = SavedWork.from_snapshot(snapshot, owner_agent_id=agent.id, now=NOW)
    assert saved_wait_reason(saved, saved.tasks["task_cr_1"]) == WaitReason.PERSON_DECISION

    # Live Strands resume re-entry (including remote host without DB) skips duplicate wire send.
    class _ResumingContext:
        def __init__(self, tool_use_id: str, resume_response: dict[str, Any]) -> None:
            self.tool_use = {"toolUseId": tool_use_id}
            self._resume_response = resume_response

        def interrupt(self, _name: str, reason: Any = None) -> dict[str, Any]:
            return self._resume_response

    resume_ctx = _ResumingContext(
        "tu_cr_1",
        {
            "kind": "change_review_decision",
            CHANGE_REVIEW_REQUEST_ID_KEY: review_req_id,
            "case_id": "case_wire_1",
            "status": "change_decided",
            "choice": "use_change",
            "seen_version": "ver_digest_1234",
            "note": "Use Tuesday",
        },
    )
    with task_work("task_cr_1"):
        resumed_out = json.loads(
            ask_about_change("case_wire_1", "Should I keep Wednesday or switch to Tuesday?", tool_context=resume_ctx)
        )
    assert len(sent_calls) == 1  # ZERO duplicate wire requests on Strands resume!
    assert resumed_out["status"] == "change_decided"
    assert resumed_out["choice"] == "use_change"
    assert resumed_out["seen_version"] == "ver_digest_1234"
    assert resumed_out["note"] == "Use Tuesday"


@pytest.mark.asyncio
async def test_ask_about_change_c09_joins_asked_returns_decided_and_forwards_foreign(
    env_storage, tmp_path: Path
) -> None:
    wire_sender = AsyncMock(
        return_value={"state": "refused", "code": "not_own_case", "message": "Case belongs to another request."}
    )
    bridge = SimpleNamespace(send_change_review_request=wire_sender)
    agent, req_id = _make_agent(tmp_path, bridge=bridge)
    agent.turn_execution.runtime_loop = asyncio.get_running_loop()
    store = _seed_case(tmp_path / "manager.db", request_id=req_id, case_id="case_asked")
    store.open_review(
        team_id=TEAM,
        case_id="case_asked",
        review_request_id="cr_existing_99",
        question="Original question",
        expires_at=NOW + timedelta(days=2),
        task_id="task_cr_1",
        requester_agent_id=agent.id,
        requester_agent_type=agent.named_agent_type,
        now=NOW,
    )
    # Also seed an already-decided case for the same request.
    _seed_case(tmp_path / "manager.db", request_id=req_id, case_id="case_decided", version_shown="v_dec_1", record_key="sched_2")
    store.open_review(
        team_id=TEAM,
        case_id="case_decided",
        review_request_id="cr_dec_1",
        question="Already decided?",
        expires_at=NOW + timedelta(days=2),
        task_id="task_cr_1",
        requester_agent_id=agent.id,
        requester_agent_type=agent.named_agent_type,
        now=NOW,
    )
    store.record_decision(
        team_id=TEAM,
        review_request_id="cr_dec_1",
        choice="use_change",
        decided_by=OWNER.person_id,
        note="Use your planned value",
        now=NOW + timedelta(minutes=1),
    )
    # And seed a foreign case belonging to a DIFFERENT request!
    _seed_case(tmp_path / "manager.db", request_id="other-request-id", case_id="case_foreign", record_key="sched_3")
    set_agent_ref(agent)

    # 1. C09: already-asked case joins existing review_request_id with zero wire calls!
    with pytest.raises(InterruptException) as exc_info:
        with task_work("task_cr_1"):
            ask_about_change("case_asked", "Asking again", tool_context=Context(tool_use_id="tu_dup"))
    assert exc_info.value.interrupt.reason[CHANGE_REVIEW_REQUEST_ID_KEY] == "cr_existing_99"
    assert wire_sender.await_count == 0

    # 2. Already-decided case returns stored decision immediately with zero wire calls!
    with task_work("task_cr_1"):
        decided_out = json.loads(ask_about_change("case_decided", "Retry?", tool_context=Context(tool_use_id="tu_dec")))
    assert decided_out["status"] == "change_decided"
    assert decided_out["choice"] == "use_change"
    assert decided_out["seen_version"] == "v_dec_1"
    assert decided_out["note"] == "Use your planned value"
    assert wire_sender.await_count == 0

    # 3. Foreign case is NOT read locally; sent to team_services and gets not_own_case refusal.
    def _ask_foreign() -> str:
        with task_work("task_cr_1"):
            return ask_about_change("case_foreign", "Foreign case", tool_context=Context(tool_use_id="tu_for"))

    foreign_out = json.loads(await asyncio.to_thread(_ask_foreign))
    assert wire_sender.await_count == 1
    assert foreign_out["status"] == "refused"
    assert foreign_out["code"] == "not_own_case"


@pytest.mark.asyncio
async def test_handle_change_review_decision_live_restart_remote_and_tampered(env_storage, tmp_path: Path) -> None:
    clock = _FakeClock()
    trust, ts_id = _build_identities()

    # 1. Live resume + deterministic directive + blocker clear on resume.
    agent, req_id = _make_agent(tmp_path, agent_id="agent-live-1", task_id="task_live_1")
    store = _seed_case(tmp_path / "manager.db", request_id=req_id, case_id="case_live_1", version_shown="v_live_9")
    store.open_review(
        team_id=TEAM,
        case_id="case_live_1",
        review_request_id="cr_live_1",
        question="Keep or overwrite?",
        expires_at=NOW + timedelta(days=2),
        task_id="task_live_1",
        requester_agent_id=agent.id,
        requester_agent_type=agent.named_agent_type,
        now=NOW,
    )
    info = agent.task_manager.get_task_info("task_live_1")
    reason = {
        "kind": CHANGE_REVIEW_INTERRUPT_KIND,
        CHANGE_REVIEW_REQUEST_ID_KEY: "cr_live_1",
        CHANGE_REVIEW_CASE_ID_KEY: "case_live_1",
        "summary": "Waiting for person.",
    }
    with task_work("task_live_1") as work:
        work.strands = SimpleNamespace(agent=SimpleNamespace(), replace_before_next_turn=False)
        await send_interrupt_request_for_result(
            agent,
            result=_fake_interrupt_result("int_live_1", "change_review", reason),
            task=info.task,
            msg_header=info.header,
            msg_meta=info.meta,
            invoke_kwargs={},
            callback_handler=lambda **_: None,
            full_prompt="prompt",
        )

    coord = Protocol1ControlCoordinator(agent_id=agent.id)

    # Premature/tampered notice while store is still ASKED must be ignored!
    verified_early = _sign_and_verify_access_decision(
        clock=clock,
        signer_identity=ts_id,
        trust=trust,
        target_agent_id=agent.id,
        body={
            "request_id": "cr_live_1",
            "task_id": "task_live_1",
            "status": {"state": "change_decided", "choice": "use_change", "seen_version": "v_live_9"},
        },
    )
    assert (
        await coord.handle_access_decision(
            decode_access_decision(verified_early), verified_early, agent=agent, team_id=TEAM
        )
        == "ignored"
    )

    # Record real decision in ChangeCaseStore, then deliver signed access.decision.
    decided_case, transitioned = store.record_decision(
        team_id=TEAM,
        review_request_id="cr_live_1",
        choice="use_change",
        decided_by=OWNER.person_id,
        note="Yes, Tuesday is right.",
        now=NOW + timedelta(minutes=2),
    )
    assert transitioned and decided_case is not None
    outcome = await coord.handle_access_decision(
        decode_access_decision(verified_early), verified_early, agent=agent, team_id=TEAM
    )
    assert outcome == "resumed_live"
    assert "task_live_1" in agent.turn_execution.pending_interrupt_responses
    steering = agent.turn_execution.pending_interrupt_responses["task_live_1"]
    live_response = steering.interrupt_responses[0]["response"]
    assert live_response == decision_response_from_case(decided_case)
    assert live_response["seen_version"] == "v_live_9"
    assert live_response["note"] == "Yes, Tuesday is right."
    live_directive = agent.task_manager.task_state.runtime_resume_directives["task_live_1"]
    expected_directive = build_change_review_resume_directive(live_response)
    assert expected_directive in live_directive

    # Blocker is cleared cleanly by clear_answered_blocker_with_resume_note when turn resumes!
    cleared, _note = clear_answered_blocker_with_resume_note(
        agent.task_manager,
        "task_live_1",
        [("int_live_1", live_response)],
        resumed_interrupt_ids=["int_live_1"],
        answered_interrupt_ids=["int_live_1"],
    )
    assert cleared is True
    assert get_human_interaction_blocker(agent.task_manager, "task_live_1") is None

    # 2. Restart resume (no live session): produces BYTE-IDENTICAL directive & moves to ACCEPTED.
    agent2, req_id2 = _make_agent(tmp_path, agent_id="agent-restart-1", task_id="task_restart_1")
    _seed_case(tmp_path / "manager.db", request_id=req_id2, case_id="case_restart_1", version_shown="v_r_1", record_key="sched_r1")
    store.open_review(
        team_id=TEAM,
        case_id="case_restart_1",
        review_request_id="cr_restart_1",
        question="Keep or use?",
        expires_at=NOW + timedelta(days=2),
        task_id="task_restart_1",
        requester_agent_id=agent2.id,
        requester_agent_type=agent2.named_agent_type,
        now=NOW,
    )
    info2 = agent2.task_manager.get_task_info("task_restart_1")
    reason2 = {
        "kind": CHANGE_REVIEW_INTERRUPT_KIND,
        CHANGE_REVIEW_REQUEST_ID_KEY: "cr_restart_1",
        CHANGE_REVIEW_CASE_ID_KEY: "case_restart_1",
        "summary": "Waiting.",
    }
    with task_work("task_restart_1") as work:
        work.strands = SimpleNamespace(agent=SimpleNamespace(), replace_before_next_turn=False)
        await send_interrupt_request_for_result(
            agent2,
            result=_fake_interrupt_result("int_r_1", "change_review", reason2),
            task=info2.task,
            msg_header=info2.header,
            msg_meta=info2.meta,
            invoke_kwargs={},
            callback_handler=lambda **_: None,
            full_prompt="prompt",
        )
    # Simulate process restart: clear in-memory interrupted session.
    agent2.turn_execution.interrupted_turn_sessions.clear()
    expired_case, ok = store.record_decision(
        team_id=TEAM,
        review_request_id="cr_restart_1",
        choice="expired",
        decided_by="system",
        note="",
        now=NOW + timedelta(days=3),
    )
    assert ok and expired_case is not None
    coord2 = Protocol1ControlCoordinator(agent_id=agent2.id)
    verified_exp = _sign_and_verify_access_decision(
        clock=clock,
        signer_identity=ts_id,
        trust=trust,
        target_agent_id=agent2.id,
        body={"request_id": "cr_restart_1", "task_id": "task_restart_1", "status": {"state": "change_not_decided"}},
    )
    assert (
        await coord2.handle_access_decision(
            decode_access_decision(verified_exp), verified_exp, agent=agent2, team_id=TEAM
        )
        == "resumed_from_directive"
    )
    assert get_human_interaction_blocker(agent2.task_manager, "task_restart_1") is None
    assert agent2.task_manager.get_task_info("task_restart_1").state == ProgressState.ACCEPTED
    assert "task_restart_1" in agent2.task_manager.task_state.task_queue
    restart_dir = agent2.task_manager.task_state.runtime_resume_directives["task_restart_1"]
    assert build_change_review_resume_directive(decision_response_from_case(expired_case)) in restart_dir

    # 3. Remote worker host without local team DB: trusts verified team_services wire decision.
    remote_worker, _ = _make_agent(
        tmp_path,
        agent_id="worker-remote-1",
        agent_type="WebResearchAgent",
        lead=False,
        task_id="task_remote_1",
        parent_task_id="task_root_1",
        with_storage=False,
    )
    info_r = remote_worker.task_manager.get_task_info("task_remote_1")
    reason_r = {
        "kind": CHANGE_REVIEW_INTERRUPT_KIND,
        CHANGE_REVIEW_REQUEST_ID_KEY: "cr_remote_1",
        CHANGE_REVIEW_CASE_ID_KEY: "case_remote_1",
        "summary": "Waiting remotely.",
    }
    with task_work("task_remote_1") as work:
        work.strands = SimpleNamespace(agent=SimpleNamespace(), replace_before_next_turn=False)
        await send_interrupt_request_for_result(
            remote_worker,
            result=_fake_interrupt_result("int_rem_1", "change_review", reason_r),
            task=info_r.task,
            msg_header=info_r.header,
            msg_meta=info_r.meta,
            invoke_kwargs={},
            callback_handler=lambda **_: None,
            full_prompt="prompt",
        )
    coord_r = Protocol1ControlCoordinator(agent_id=remote_worker.id)
    verified_rem = _sign_and_verify_access_decision(
        clock=clock,
        signer_identity=ts_id,
        trust=trust,
        target_agent_id=remote_worker.id,
        body={
            "request_id": "cr_remote_1",
            "task_id": "task_remote_1",
            "status": {"state": "change_decided", "choice": "keep_current", "note": "Keep existing."},
        },
    )
    assert (
        await coord_r.handle_access_decision(
            decode_access_decision(verified_rem), verified_rem, agent=remote_worker, team_id=TEAM
        )
        == "resumed_live"
    )
    rem_resp = remote_worker.turn_execution.pending_interrupt_responses["task_remote_1"].interrupt_responses[0]["response"]
    assert rem_resp["status"] == "change_decided"
    assert rem_resp["choice"] == "keep_current"
    assert rem_resp["note"] == "Keep existing."


@pytest.mark.asyncio
async def test_scheduler_safety_net_rebinds_resumes_and_task_end_withdraws(env_storage, tmp_path: Path) -> None:
    # 1. Scheduler-pass safety net: rebinds open review to new agent id and resumes decided review without notice.
    agent, req_id = _make_agent(tmp_path, agent_id="agent-new-2", task_id="task_sched_1")
    store = _seed_case(tmp_path / "manager.db", request_id=req_id, case_id="case_sched_1", version_shown="v_s1")
    store.open_review(
        team_id=TEAM,
        case_id="case_sched_1",
        review_request_id="cr_sched_1",
        question="Open before restart",
        expires_at=NOW + timedelta(days=2),
        task_id="task_sched_1",
        requester_agent_id="agent-old-1",
        requester_agent_type=agent.named_agent_type,
        now=NOW,
    )
    info = agent.task_manager.get_task_info("task_sched_1")
    reason = {
        "kind": CHANGE_REVIEW_INTERRUPT_KIND,
        CHANGE_REVIEW_REQUEST_ID_KEY: "cr_sched_1",
        CHANGE_REVIEW_CASE_ID_KEY: "case_sched_1",
        "summary": "Waiting.",
    }
    with task_work("task_sched_1") as work:
        work.strands = SimpleNamespace(agent=SimpleNamespace(), replace_before_next_turn=False)
        await send_interrupt_request_for_result(
            agent,
            result=_fake_interrupt_result("int_s1", "change_review", reason),
            task=info.task,
            msg_header=info.header,
            msg_meta=info.meta,
            invoke_kwargs={},
            callback_handler=lambda **_: None,
            full_prompt="prompt",
        )
    agent.turn_execution.interrupted_turn_sessions.clear()

    # Pass 1 while still ASKED -> rebinds requester_agent_id to agent-new-2, resumes 0 tasks.
    assert await resume_decided_change_reviews(agent, now=100.0) == 0
    rebound = store.get_case(TEAM, "case_sched_1")
    assert rebound is not None and rebound.requester_agent_id == "agent-new-2"

    # Decide in DB without delivering a wire notice -> Pass 2 resumes task cleanly!
    store.record_decision(
        team_id=TEAM,
        review_request_id="cr_sched_1",
        choice="keep_current",
        decided_by=OWNER.person_id,
        note="Keep it.",
        now=NOW + timedelta(minutes=5),
    )
    assert await resume_decided_change_reviews(agent, now=200.0) == 1
    assert get_human_interaction_blocker(agent.task_manager, "task_sched_1") is None
    assert agent.task_manager.get_task_info("task_sched_1").state == ProgressState.ACCEPTED

    # 2. Task-end cleanup withdraws open ASKED reviews even when authorization is OFF.
    agent_end, req_end = _make_agent(tmp_path, agent_id="agent-end-1", task_id="task_end_1")
    access_runtime.register_task_access_cleanup(agent_end)
    _seed_case(tmp_path / "manager.db", request_id=req_end, case_id="case_end_1", record_key="sched_end")
    store.open_review(
        team_id=TEAM,
        case_id="case_end_1",
        review_request_id="cr_end_1",
        question="Open when task ends",
        expires_at=NOW + timedelta(days=2),
        task_id="task_end_1",
        requester_agent_id=agent_end.id,
        requester_agent_type=agent_end.named_agent_type,
        now=NOW,
    )
    agent_end.task_manager.update_main_task_state("task_end_1", ProgressState.CANCELLED, NOW.isoformat())
    ended_case = store.get_case(TEAM, "case_end_1")
    assert ended_case is not None
    assert ended_case.state.value == "withdrawn"
    assert ended_case.decided_by == "task_ended"


@pytest.mark.asyncio
@pytest.mark.parametrize("tool_kind", ["change_review", "access_request"])
@pytest.mark.parametrize("role", ["lead", "worker"])
@pytest.mark.parametrize("arrival_order", ["steer_first", "decision_first"])
async def test_c06_message_during_wait_probe_lead_and_worker_both_orders(
    env_storage,
    tmp_path: Path,
    tool_kind: str,
    role: str,
    arrival_order: str,
) -> None:
    """C06 probe: queued person message during local wait never cancels resuming tool and delivers guidance after."""

    clock = _FakeClock()
    trust, ts_id = _build_identities()
    is_lead = role == "lead"
    task_id = f"task_c06_{tool_kind}_{role}_{arrival_order}"
    agent, req_id = _make_agent(
        tmp_path,
        agent_id=f"agent-c06-{role}",
        agent_type="TeamArchitect" if is_lead else "WebResearchAgent",
        lead=is_lead,
        task_id=task_id,
        parent_task_id=None if is_lead else "root_c06",
    )
    store = _seed_case(
        tmp_path / "manager.db",
        request_id=req_id,
        case_id=f"case_{task_id}",
        record_key=f"rec_{task_id}",
    )

    plugin = RuntimeSteeringPlugin(agent)
    tool_name_str = "ask_about_change" if tool_kind == "change_review" else "request_access"
    tool_use_id = f"tu_{task_id}"

    # 1. Simulate the tool call starting and pausing (no AfterToolCallEvent; AfterInvocationEvent with stop_reason="interrupt").
    first_event = SimpleNamespace(tool_use={"name": tool_name_str, "toolUseId": tool_use_id}, cancel_tool=None)
    with task_work(task_id):
        await plugin.before_tool_call(first_event)
    assert first_event.cancel_tool is None
    plugin._paused_calls._invocation_ended(SimpleNamespace(result=SimpleNamespace(stop_reason="interrupt")))

    # Stage the local wait pause via send_interrupt_request_for_result.
    review_req_id = f"cr_{task_id}" if tool_kind == "change_review" else f"ar_{task_id}"
    if tool_kind == "change_review":
        store.open_review(
            team_id=TEAM,
            case_id=f"case_{task_id}",
            review_request_id=review_req_id,
            question="Should I overwrite?",
            expires_at=NOW + timedelta(days=2),
            task_id=task_id,
            requester_agent_id=agent.id,
            requester_agent_type=agent.named_agent_type,
            now=NOW,
        )
        reason = {
            "kind": CHANGE_REVIEW_INTERRUPT_KIND,
            CHANGE_REVIEW_REQUEST_ID_KEY: review_req_id,
            CHANGE_REVIEW_CASE_ID_KEY: f"case_{task_id}",
            "summary": "Waiting for change review.",
        }
    else:
        reason = {
            "kind": ACCESS_REQUEST_INTERRUPT_KIND,
            ACCESS_REQUEST_ID_KEY: review_req_id,
            "summary": "Waiting for access.",
        }

    info = agent.task_manager.get_task_info(task_id)
    with task_work(task_id) as work:
        work.strands = SimpleNamespace(agent=SimpleNamespace(), replace_before_next_turn=False)
        await send_interrupt_request_for_result(
            agent,
            result=_fake_interrupt_result(f"int_{task_id}", tool_kind, reason),
            task=info.task,
            msg_header=info.header,
            msg_meta=info.meta,
            invoke_kwargs={},
            callback_handler=lambda **_: None,
            full_prompt="prompt",
        )
    assert agent.task_manager.get_task_info(task_id).state == ProgressState.WAITING
    assert answers_waiting_question(agent, agent.task_manager.get_task_info(task_id)) is False

    decoded_steer = DecodedTaskSteer(
        task_id=task_id,
        steer_id=f"steer_{task_id}",
        action_type="guidance",
        guidance_text="Actually, switch the schedule to Friday instead.",
        attachments=(),
        replied_message=None,
        person_steering_id=f"ps_{task_id}",
        guidance_source=PERSON_GUIDANCE_SOURCE if is_lead else "lead",
        sender_agent_id=None if is_lead else "agent-lead",
        sender_runtime="ts-host-1",
        sender_is_team_services=is_lead,
        sender_is_lead=not is_lead,
        expires_at=NOW + timedelta(hours=1),
    )

    async def _deliver_steer() -> None:
        cur_info = agent.task_manager.get_task_info(task_id)
        outcome = await apply_protocol1_task_steer(
            agent,
            task_info=cur_info,
            decoded=decoded_steer,
            blob_store=None,
        )
        assert outcome == "guidance_applied"
        if is_lead:
            # While the local wait blocker is active, priority promotion stays blocked (does NOT wake prematurely).
            assert await request_priority_steering_turn(agent, task_id, reason="probe") is False

    async def _deliver_withdrawn_decision() -> None:
        if tool_kind == "change_review":
            store.record_decision(
                team_id=TEAM,
                review_request_id=review_req_id,
                choice="withdrawn_by_message",
                decided_by="person_message",
                note="person_message",
                now=NOW + timedelta(seconds=10),
            )
            coord = Protocol1ControlCoordinator(agent_id=agent.id)
            verified = _sign_and_verify_access_decision(
                clock=clock,
                signer_identity=ts_id,
                trust=trust,
                target_agent_id=agent.id,
                body={
                    "request_id": review_req_id,
                    "task_id": task_id,
                    "status": {"state": "withdrawn", "by": "person_message"},
                },
            )
            res = await coord.handle_access_decision(
                decode_access_decision(verified), verified, agent=agent, team_id=TEAM
            )
            assert res == "resumed_live"
            assert agent.turn_execution.pending_interrupt_responses[task_id].interrupt_responses[0]["response"]["by"] == "person_message"
        else:
            # Stage an access-request live interrupt response (mirroring handle_access_decision).
            from custom_messages.contracts.task_v1 import TaskSteering
            from custom_messages.enums import TaskSteeringStatus, TaskSteeringType

            agent.turn_execution.pending_interrupt_responses[task_id] = TaskSteering(
                steering_id=f"access_resume_{review_req_id}",
                steering_type=TaskSteeringType.INTERRUPT_RESPONSE,
                target_task_id=task_id,
                target_agent_id=agent.id,
                interrupt_responses=[
                    {
                        "interrupt_id": f"int_{task_id}",
                        "response": {
                            "kind": "access_request_decision",
                            ACCESS_REQUEST_ID_KEY: review_req_id,
                            "status": "withdrawn",
                        },
                    }
                ],
                status=TaskSteeringStatus.PENDING,
            )

    if arrival_order == "steer_first":
        await _deliver_steer()
        await _deliver_withdrawn_decision()
    else:
        await _deliver_withdrawn_decision()
        await _deliver_steer()

    # 2. Resume the paused tool call: RuntimeSteeringPlugin MUST NOT cancel the resuming call!
    resumed_event = SimpleNamespace(tool_use={"name": tool_name_str, "toolUseId": tool_use_id}, cancel_tool=None)
    with task_work(task_id):
        await plugin.before_tool_call(resumed_event)
    assert resumed_event.cancel_tool is None
    plugin._paused_calls._finished(resumed_event)

    # 3. The NEXT new tool call receives the queued person message cleanly!
    next_event = SimpleNamespace(tool_use={"name": "file_write", "toolUseId": f"tu_next_{task_id}"}, cancel_tool=None)
    with task_work(task_id):
        await plugin.before_tool_call(next_event)
    assert next_event.cancel_tool is not None
    assert "Actually, switch the schedule to Friday instead." in next_event.cancel_tool


@pytest.mark.asyncio
async def test_c22_real_strands_agent_serializes_pausing_tools_and_resumes_ask_about_change(
    env_storage, tmp_path: Path
) -> None:
    """C22: Real Strands Agent + ChangesFirstToolExecutor runs pauses_task tools sequentially and resumes ask_about_change."""

    from collections.abc import AsyncGenerator

    from strands import Agent
    from strands import tool as strands_tool
    from strands.models.model import Model

    from access_catalog.catalog import load_catalog
    from custom_agents.sdk.strands.changes_first import (
        NOT_RUN_TEXT,
        ChangesFirstToolExecutor,
    )

    catalog = load_catalog()
    assert catalog.pauses_task("request_access") is True
    assert catalog.pauses_task("ask_about_change") is True
    assert catalog.pauses_task("file_read") is False

    class _StepModel(Model):
        def __init__(self, steps: list[list[tuple[str, str, dict[str, Any]]]]) -> None:
            self._steps = steps
            self._index = 0
            self.seen_tool_results: list[dict[str, Any]] = []

        def update_config(self, **config: Any) -> None:
            pass

        def get_config(self) -> dict[str, Any]:
            return {"model_id": "scripted-c22"}

        async def stream(
            self,
            messages: Any,
            tool_specs: Any = None,
            system_prompt: Any = None,
            *,
            tool_choice: Any = None,
            system_prompt_content: Any = None,
            **kwargs: Any,
        ) -> AsyncGenerator[dict[str, Any], None]:
            for msg in messages:
                for block in msg.get("content", ()):
                    if isinstance(block, dict) and "toolResult" in block:
                        self.seen_tool_results.append(block["toolResult"])
            if self._index < len(self._steps):
                calls = self._steps[self._index]
                self._index += 1
                yield {"messageStart": {"role": "assistant"}}
                for name, use_id, inputs in calls:
                    yield {"contentBlockStart": {"start": {"toolUse": {"name": name, "toolUseId": use_id}}}}
                    yield {"contentBlockDelta": {"delta": {"toolUse": {"input": json.dumps(inputs)}}}}
                    yield {"contentBlockStop": {}}
                yield {"messageStop": {"stopReason": "tool_use"}}
                return
            yield {"messageStart": {"role": "assistant"}}
            yield {"contentBlockDelta": {"delta": {"text": "done"}}}
            yield {"messageStop": {"stopReason": "end_turn"}}

        async def structured_output(self, output_model: Any, prompt: Any, system_prompt: Any = None, **kwargs: Any):
            raise NotImplementedError

    # Part 1: One step requests BOTH request_access AND ask_about_change -> ONLY request_access runs and pauses;
    # ask_about_change gets NOT_RUN_TEXT and NEVER overwrites the single human_interaction_blocker!
    ran_calls: list[str] = []

    @strands_tool(context=True)
    def request_access(tool_context: ToolContext) -> str:
        """Pause on an access request."""
        ran_calls.append("request_access")
        tool_context.interrupt(
            "access_request",
            reason={"kind": ACCESS_REQUEST_INTERRUPT_KIND, ACCESS_REQUEST_ID_KEY: "ar_c22_1", "summary": "Access"},
        )
        return "granted"

    @strands_tool(context=True)
    def ask_about_change_stub(tool_context: ToolContext) -> str:
        """Should never run in the same step after request_access pauses."""
        ran_calls.append("ask_about_change")
        return "should not run"

    # Give the stub tool the real catalog function name so ChangesFirstToolExecutor sees pauses_task=True.
    ask_about_change_stub._tool_name = "ask_about_change"  # type: ignore[attr-defined]
    ask_about_change_stub._tool_spec["name"] = "ask_about_change"  # type: ignore[attr-defined]

    model_both = _StepModel(
        steps=[[("request_access", "tu_acc_1", {}), ("ask_about_change", "tu_cr_2", {})]]
    )
    executor = ChangesFirstToolExecutor(catalog.record_kind, pauses_task_of=catalog.pauses_task)
    strands_both = Agent(
        model=model_both,
        tools=[request_access, ask_about_change_stub],
        tool_executor=executor,
        callback_handler=None,
    )
    res_both = await strands_both.invoke_async("do both")
    assert res_both.stop_reason == "interrupt"
    assert ran_calls == ["request_access"]
    assert len(res_both.interrupts) == 1
    assert res_both.interrupts[0].reason["kind"] == ACCESS_REQUEST_INTERRUPT_KIND
    # Resume the first interrupt and verify the skipped ask_about_change STILL never ran and got NOT_RUN_TEXT!
    res_both_done = await strands_both.invoke_async(
        [{"interruptResponse": {"interruptId": res_both.interrupts[0].id, "response": "granted"}}]
    )
    assert res_both_done.stop_reason == "end_turn"
    assert ran_calls == ["request_access", "request_access"]
    skipped_texts = [
        b.get("text", "")
        for tr in model_both.seen_tool_results
        if tr.get("toolUseId") == "tu_cr_2"
        for b in tr.get("content", ())
        if isinstance(b, dict)
    ]
    assert any(NOT_RUN_TEXT in t for t in skipped_texts)

    # Part 2: Real ask_about_change tool on a real Strands Agent pauses, handle_access_decision delivers
    # the signed change_decided decision, and Strands resumes ask_about_change with zero duplicate wire sends!
    clock = _FakeClock()
    trust, ts_id = _build_identities()
    wire_calls: list[dict[str, Any]] = []

    async def _fake_send(**kwargs: Any) -> dict[str, Any]:
        wire_calls.append(kwargs)
        return {"state": "waiting", "decider": "person"}

    bridge = SimpleNamespace(send_change_review_request=_fake_send)
    agent, req_id = _make_agent(tmp_path, agent_id="agent-c22-real", task_id="task_c22_real", bridge=bridge)
    agent.turn_execution.runtime_loop = asyncio.get_running_loop()
    store = _seed_case(tmp_path / "manager.db", request_id=req_id, case_id="case_c22_real", version_shown="ver_c22_7")
    set_agent_ref(agent)

    model_real = _StepModel(
        steps=[[("ask_about_change", "tu_real_1", {"case_id": "case_c22_real", "question": "Use my change?"})]]
    )
    strands_real = Agent(
        model=model_real,
        tools=[ask_about_change],
        tool_executor=ChangesFirstToolExecutor(catalog.record_kind, pauses_task_of=catalog.pauses_task),
        callback_handler=None,
    )

    def _run_first_turn() -> Any:
        with task_work("task_c22_real"):
            return strands_real("check conflict")

    paused_result = await asyncio.to_thread(_run_first_turn)
    assert paused_result.stop_reason == "interrupt"
    assert len(paused_result.interrupts) == 1
    assert len(wire_calls) == 1
    review_req_id = str(wire_calls[0]["request_id"])

    # Open the review in store (as team_services does) and stage the pause via send_interrupt_request_for_result.
    store.open_review(
        team_id=TEAM,
        case_id="case_c22_real",
        review_request_id=review_req_id,
        question="Use my change?",
        expires_at=NOW + timedelta(days=2),
        task_id="task_c22_real",
        requester_agent_id=agent.id,
        requester_agent_type=agent.named_agent_type,
        now=NOW,
    )
    info = agent.task_manager.get_task_info("task_c22_real")
    with task_work("task_c22_real") as work:
        work.strands = SimpleNamespace(agent=strands_real, replace_before_next_turn=False)
        await send_interrupt_request_for_result(
            agent,
            result=paused_result,
            task=info.task,
            msg_header=info.header,
            msg_meta=info.meta,
            invoke_kwargs={},
            callback_handler=lambda **_: None,
            full_prompt="prompt",
        )

    # Person decides use_change -> deliver signed access.decision through Protocol1ControlCoordinator.
    store.record_decision(
        team_id=TEAM,
        review_request_id=review_req_id,
        choice="use_change",
        decided_by=OWNER.person_id,
        note="Approved via real Strands resume",
        now=NOW + timedelta(minutes=1),
    )
    coord = Protocol1ControlCoordinator(agent_id=agent.id)
    verified = _sign_and_verify_access_decision(
        clock=clock,
        signer_identity=ts_id,
        trust=trust,
        target_agent_id=agent.id,
        body={
            "request_id": review_req_id,
            "task_id": "task_c22_real",
            "status": {
                "state": "change_decided",
                "choice": "use_change",
                "seen_version": "ver_c22_7",
                "note": "Approved via real Strands resume",
            },
        },
    )
    assert (
        await coord.handle_access_decision(
            decode_access_decision(verified), verified, agent=agent, team_id=TEAM
        )
        == "resumed_live"
    )
    steering = agent.turn_execution.pending_interrupt_responses["task_c22_real"]
    resp_item = steering.interrupt_responses[0]
    interrupt_blocks = [
        {"interruptResponse": {"interruptId": resp_item["interrupt_id"], "response": resp_item["response"]}}
    ]

    # Resume the REAL Strands agent with the exact interruptResponse block!
    def _run_resume_turn() -> Any:
        with task_work("task_c22_real"):
            return strands_real(interrupt_blocks)

    resumed_result = await asyncio.to_thread(_run_resume_turn)
    assert resumed_result.stop_reason == "end_turn"
    assert len(wire_calls) == 1  # ZERO duplicate wire requests on real Strands resume!
    resumed_payloads = [
        json.loads(b["text"])
        for tr in model_real.seen_tool_results
        if tr.get("toolUseId") == "tu_real_1"
        for b in tr.get("content", ())
        if isinstance(b, dict) and "text" in b
    ]
    assert len(resumed_payloads) == 1
    assert resumed_payloads[0]["status"] == "change_decided"
    assert resumed_payloads[0]["choice"] == "use_change"
    assert resumed_payloads[0]["seen_version"] == "ver_c22_7"
    assert resumed_payloads[0]["note"] == "Approved via real Strands resume"


@pytest.mark.asyncio
async def test_c28_reads_listed_with_pausing_tools_complete_while_second_pause_skipped() -> None:
    """C28: ChangesFirstToolExecutor runs record changes -> parallel other calls -> pausing calls one at a time."""

    from strands import Agent
    from strands import tool as strands_tool
    from strands.models.model import Model
    from strands.types.streaming import StreamEvent

    from access_catalog.catalog import load_catalog
    from custom_agents.sdk.strands.changes_first import (
        NOT_RUN_TEXT,
        ChangesFirstToolExecutor,
    )

    catalog = load_catalog(None)
    calls_order: list[str] = []

    @strands_tool(name="file_read")
    def fake_file_read(path: str) -> str:
        calls_order.append(f"read:{path}")
        return f"contents-of-{path}"

    @strands_tool(name="request_access", context=True)
    def fake_request_access(tool_context: ToolContext) -> str:
        calls_order.append("request_access")
        return str(tool_context.interrupt("access_request", reason={"kind": "access_request"}))

    @strands_tool(name="ask_about_change", context=True)
    def fake_ask_about_change(tool_context: ToolContext) -> str:
        calls_order.append("ask_about_change")
        return str(tool_context.interrupt("change_conflict", reason={"kind": "change_conflict"}))

    class _Model(Model):
        def __init__(self) -> None:
            self.turn = 0
            self.seen_results: list[dict[str, Any]] = []

        def update_config(self, **model_config: Any) -> None:
            pass

        def get_config(self) -> Any:
            return {}

        async def structured_output(self, *_args: Any, **_kwargs: Any) -> Any:
            raise NotImplementedError

        async def stream(self, messages: list[dict[str, Any]], *_args: Any, **_kwargs: Any) -> Any:
            for msg in messages:
                for block in msg.get("content", ()):
                    if isinstance(block, dict) and "toolResult" in block:
                        self.seen_results.append(block["toolResult"])
            step = self.turn
            self.turn += 1
            if step == 0:
                events: list[StreamEvent] = [{"messageStart": {"role": "assistant"}}]
                for tid, name, inp in (
                    ("tu_read", "file_read", {"path": "notes.md"}),
                    ("tu_ra", "request_access", {}),
                    ("tu_cr", "ask_about_change", {}),
                ):
                    events.extend(
                        [
                            {"contentBlockStart": {"start": {"toolUse": {"name": name, "toolUseId": tid}}}},
                            {"contentBlockDelta": {"delta": {"toolUse": {"input": json.dumps(inp)}}}},
                            {"contentBlockStop": {}},
                        ]
                    )
                events.extend([{"messageStop": {"stopReason": "tool_use"}}])
                for ev in events:
                    yield ev
                return
            for ev in (
                {"messageStart": {"role": "assistant"}},
                {"contentBlockDelta": {"delta": {"text": "done"}}},
                {"contentBlockStop": {}},
                {"messageStop": {"stopReason": "end_turn"}},
            ):
                yield ev

    model = _Model()
    agent = Agent(
        model=model,
        tools=[fake_file_read, fake_request_access, fake_ask_about_change],
        tool_executor=ChangesFirstToolExecutor(catalog.record_kind, pauses_task_of=catalog.pauses_task),
        callback_handler=None,
    )
    paused = await asyncio.to_thread(agent, "read then pause")
    assert paused.stop_reason == "interrupt"
    assert len(paused.interrupts) == 1
    assert paused.interrupts[0].name == "access_request"
    # file_read ran BEFORE request_access paused; ask_about_change was skipped!
    assert calls_order == ["read:notes.md", "request_access"]

    resumed = await asyncio.to_thread(
        agent,
        [{"interruptResponse": {"interruptId": paused.interrupts[0].id, "response": "granted"}}],
    )
    assert resumed.stop_reason == "end_turn"
    by_id = {r["toolUseId"]: r for r in model.seen_results}
    assert by_id["tu_read"]["status"] == "success"
    assert any("contents-of-notes.md" in b.get("text", "") for b in by_id["tu_read"]["content"])
    assert by_id["tu_ra"]["status"] == "success"
    assert by_id["tu_cr"]["status"] == "error"
    assert any(NOT_RUN_TEXT in b.get("text", "") for b in by_id["tu_cr"]["content"])


@pytest.mark.asyncio
async def test_f6_remote_worker_defers_early_withdrawn_person_message_during_interrupt_staging(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F6: Remote worker without local ChangeCaseStore routes early withdrawn(person_message) and inflight refused to DeferDelivery."""

    from custom_agents import change_review_runtime
    from custom_agents.access_request_runtime import handle_access_decision
    from custom_agents.change_review_runtime import is_change_review_decision
    from custom_agents.protocol1_control_work import DecodedAccessDecision
    from protocol1_durable.durable_receiver import DeferDelivery

    remote_agent, _ = _make_agent(tmp_path, agent_id="worker-remote-f6", task_id="task_f6_rem", with_storage=False)
    monkeypatch.setattr(change_review_runtime, "change_case_store_for_agent", lambda _a: None)
    remote_agent.task_manager.update_main_task_state("task_f6_rem", ProgressState.IN_PROGRESS, NOW.isoformat())
    remote_agent.turn_execution.interrupted_turn_sessions = {}
    remote_agent._inflight_change_review_calls = {("task_f6_rem", "tu_f6"): "cr_f6_rem_1"}

    # 1. Early withdrawn(person_message) while interrupt is still unwinding -> recognized & deferred (NOT ignored!)
    early_withdrawn = DecodedAccessDecision(
        request_id="cr_f6_rem_1",
        task_id="task_f6_rem",
        state="withdrawn",
        level=None,
        lifetime=None,
        expires_at=None,
        note=None,
        refused_code=None,
        refused_message=None,
        decider=None,
        sender_agent_id=None,
        sender_runtime="team-services-1",
        sender_is_team_services=True,
        expires_at_frame=NOW + timedelta(hours=1),
        withdrawn_by="person_message",
    )
    assert is_change_review_decision(remote_agent, early_withdrawn) is True
    with pytest.raises(DeferDelivery):
        await handle_access_decision(remote_agent, decision=early_withdrawn)

    # 2. Early withdrawn(task_ended) matching _inflight_change_review_calls -> recognized & deferred!
    early_task_ended = DecodedAccessDecision(
        request_id="cr_f6_rem_1",
        task_id="task_f6_rem",
        state="withdrawn",
        level=None,
        lifetime=None,
        expires_at=None,
        note=None,
        refused_code=None,
        refused_message=None,
        decider=None,
        sender_agent_id=None,
        sender_runtime="team-services-1",
        sender_is_team_services=True,
        expires_at_frame=NOW + timedelta(hours=1),
        withdrawn_by="task_ended",
    )
    assert is_change_review_decision(remote_agent, early_task_ended) is True
    with pytest.raises(DeferDelivery):
        await handle_access_decision(remote_agent, decision=early_task_ended)
