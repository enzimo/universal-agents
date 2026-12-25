"""Acceptance tests A4 (11A.4, A6, C06, C32): Priority lead steering turn, intent propagation,
``task.result`` intent/steering tagging, stale-intent flagging in WorkLedger & Your Work digest,
and deletion of the 0.9.5 ``_forward_proactive_guidance_to_pending_subtasks`` bypass.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

import pytest

import custom_agents.task_steering_runtime as task_steering_runtime
from custom_agents.agent_runtime_state import (
    AgentProtocol1Collaborators,
    AgentStoreRegistry,
    AgentTurnExecutionState,
)
from custom_agents.lead_steering_context import build_worker_intent_context
from custom_agents.lead_steering_runtime import (
    build_turn_steering_instruction,
    build_turn_worker_intent_instruction,
    maybe_run_post_steering_turn_check,
    request_priority_steering_turn,
)
from custom_agents.protocol1_control_work import (
    DecodedLedgerFact,
    Protocol1ControlCoordinator,
)
from custom_agents.protocol1_work import (
    decode_task_request_envelope,
    dispatch_agent_protocol1_outbound,
)
from custom_agents.task_manager import TaskManager, admit_task_with_replay
from custom_agents.task_queue_safety import next_ready_task
from storage.thread_records import build_thread_record_from_protocol1_request
from custom_agents.work_ledger import LABEL_KIND_SUBTASK, WorkLedger
from storage.work_ledger_types import LedgerVisibilityScope
from custom_agents.work_ledger_digest import build_work_ledger_digest
from custom_agents.work_ledger_effects import build_ledger_effect_changes
from custom_agents.worker_steering_hold import get_worker_hold_registry
from custom_messages.contracts.envelope_v1 import MessageEnvelope
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import Task, TaskHistoryEntry
from custom_messages.enums import (
    MessageMetaType,
    ProgressState,
    TaskHistoryImportance,
    TaskHistoryType,
)
from custom_messages.wire.encoding import format_timestamp
from custom_messages.wire.kinds import KINDS
from custom_transport.protocol1.host_runtime import TEAM_SERVICES_ROLE
from storage.config import SqliteStorageSettings, StorageSettings
from storage.protocol1_replay_ledger import ReplayAdmission, ReplayStatus
from storage.runtime_state_repository import create_runtime_state_repository
from storage.team_custody_repository import TeamCustodyRepository
from storage.team_steering_sql import STEERING_STATE_WITH_LEAD
from storage.work_ledger_sql import (
    WorkLedgerChanges,
    WorkLedgerLabelAllocation,
    WorkLedgerTaskUpsert,
)
from tests import test_phase4_steering_decide_and_intent as _decide_helpers
from tests import test_phase4_steering_hold_service as _hold_helpers

TEAM = str(getattr(_hold_helpers, "TEAM"))
NOW = datetime(2026, 12, 6, 15, 0, 0, tzinfo=timezone.utc)


def _sqlite_settings(tmp_path: Path, name: str) -> StorageSettings:
    return StorageSettings(
        backend="sqlite",
        sqlite=SqliteStorageSettings(path=str(tmp_path / name)),
    )


def _make_verified_frame(
    *,
    kind: str,
    body: dict[str, Any],
    sender_agent: Optional[str] = "lead_1",
    sender_runtime: str = "lead-host-1",
    roles: tuple[str, ...] = ("lead_host",),
    message_id: str = "msg_1",
) -> Any:
    from tests.team_services_support import make_test_verified_frame

    return make_test_verified_frame(
        kind,
        body,
        frame=SimpleNamespace(
            kind=kind,
            message_id=message_id,
            idempotency_key=message_id,
            issuer=SimpleNamespace(installation="inst_1", team=TEAM, agent=sender_agent, runtime=sender_runtime),
            audience=SimpleNamespace(installation="inst_1", team=TEAM, target="agent", id="worker_1"),
            issued_at=NOW,
            expires_at=NOW + timedelta(minutes=30),
        ),
        raw={"kind": kind, "body": body},
        certificate=SimpleNamespace(installation="inst_1", team=TEAM, roles=roles),
        authority=None,
        session=None,
    )


def _replay_admission(message_id: str, kind: str, digest_char: str) -> ReplayAdmission:
    return ReplayAdmission(
        receiver_scope=f"agent:{TEAM}:worker_1",
        installation="inst_1",
        runtime="lead-host-1",
        membership_epoch=1,
        message_id=message_id,
        kind=kind,
        frame_digest=digest_char * 64,
        idempotency_key=message_id,
        admitted_at_utc=NOW,
        keep_until_utc=NOW + timedelta(hours=1),
    )


def test_a6_legacy_095_proactive_guidance_forwarding_bypass_deleted() -> None:
    """A6: The 0.9.5 blind proactive-guidance auto-forwarding bypass is completely removed."""

    for deleted_symbol in (
        "_forward_proactive_guidance_to_pending_subtasks",
        "_pass_on_person_guidance",
        "_count_pass_on_attempts",
        "_pass_on_failures",
        "_forwarded_guidance_text",
        "GuidanceForwarding",
        "GUIDANCE_PASS_ON_ATTEMPTS",
        "GUIDANCE_PASS_ON_RETRY_SECONDS",
        "FORWARDED_GUIDANCE_FILES_LINE",
    ):
        assert not hasattr(task_steering_runtime, deleted_symbol), (
            f"Obsolete 0.9.5 forwarding symbol {deleted_symbol!r} must be deleted (A6)"
        )


@pytest.mark.asyncio
async def test_a4_priority_lead_steering_turn_runs_next_after_settled_turn_with_fenced_context(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A4 + C34 + C35: Steering arriving while a lead turn is executing runs next as soon as
    that turn settles, jumping ahead of other queued requests with full fenced steering context."""

    monkeypatch.setattr("custom_agents.pending_work_runtime.schedule_pending_work", lambda _a: None)

    setup_env: Any = getattr(_hold_helpers, "_setup_env")
    verify: Any = getattr(_hold_helpers, "_verify")
    build_stack: Any = getattr(_decide_helpers, "_build_service_stack")
    seed_req: Any = getattr(_decide_helpers, "_seed_request_with_subtasks")

    from team_services.steering_decisions import SteeringDecisionService
    from team_services.tasks import TaskOperations

    ts_settings = _sqlite_settings(tmp_path, "ts_a4_priority.db")
    env = setup_env(ts_settings, tmp_path)
    clock = env["clock"]
    custody: TeamCustodyRepository = env["custody_repo"]
    seed_req(
        custody,
        person_ref=env["alice_ref"],
        now=clock.now,
        root_id="root_1",
        conversation_id="conv_1",
        subtasks=(("sub_1", "worker_1", "Researcher"),),
    )
    stack = build_stack(env)
    decisions = SteeringDecisionService(
        team_id=TEAM,
        repository=custody,
        custody_service=stack["custody"],
        person_steering=stack["steering"],
        team_view=stack["view"],
        clock=lambda: clock.now,
    )
    ops = TaskOperations(
        team_id=TEAM,
        custody_repository=custody,
        custody_service=stack["custody"],
        stopper=env["stopper"],
        people=env["people"],
        steering=stack["steering"],
        steering_decisions=decisions,
        team_view=stack["view"],
        clock=lambda: clock.now,
    )
    steer_reply = await ops.handle(
        verify(
            env,
            "tasks.steer",
            {"steer_id": "ps_prio_1", "task_id": "root_1", "text": "Switch scope to Q4 US only."},
            person_ref=env["alice_ref"],
            command_id="ps_prio_1",
        )
    )
    assert steer_reply["outcome"] == "ok" and steer_reply["holds_sent"] == 1
    with custody._connect() as conn:
        conn.execute(
            "UPDATE team_services_steering_sessions SET state = ? WHERE team_id = ? AND person_steering_id = ?",
            (STEERING_STATE_WITH_LEAD, TEAM, "ps_prio_1"),
        )
        conn.commit()

    # Real TaskManager with 3 roots: root_1 is currently executing (IN_PROGRESS), root_2 & root_3 are queued.
    tm = TaskManager(storage_settings=_sqlite_settings(tmp_path, "lead_tm.db"))
    tm.set_owner_identity("lead_1", "Lead", TEAM, "TeamArchitect")
    for tid in ("root_1", "root_2", "root_3"):
        assert tm.add_task(
            Task(task_id=tid, task_type=MessageMetaType.REQUEST, problem_statement=f"Request {tid}"),
            MessageHeader(from_agent_id="gateway"),
            MessageMeta(msg_correlation_id=f"corr_{tid}"),
            owner_person_id="person_1",
        )
    tm.update_main_task_state("root_1", ProgressState.IN_PROGRESS, format_timestamp(NOW))
    # Drain root_1 from queue as the executing turn would have popped it.
    if "root_1" in tm.task_state.task_queue:
        tm.task_state.task_queue.remove("root_1")
    assert list(tm.task_state.task_queue) == ["root_2", "root_3"]

    lead = SimpleNamespace(
        id="lead_1",
        team_id=TEAM,
        is_team_lead=True,
        task_manager=tm,
        stores=AgentStoreRegistry(team_custody_repository=custody),
        turn_execution=AgentTurnExecutionState(),
        logger=logging.getLogger("test.a4.lead"),
    )

    # Steering arrives while root_1 is still IN_PROGRESS -> deferred, does not disrupt queue yet.
    assert await request_priority_steering_turn(lead, "root_1", reason="accounts_ready") is True
    assert list(tm.task_state.task_queue) == ["root_2", "root_3"]

    # Current turn settles root_1 -> WAITING; post-settlement hook runs and promotes root_1 to front!
    await tm.operations_runtime.run(
        tm.update_main_task_state, "root_1", ProgressState.WAITING, format_timestamp(NOW)
    )
    assert await maybe_run_post_steering_turn_check(lead, "root_1") is True
    assert tm.get_task_info("root_1").state == ProgressState.ACCEPTED
    assert next_ready_task(tm) == "root_1"

    # Next turn on root_1 receives the full code-built fenced steering context.
    ctx = await build_turn_steering_instruction(lead, "root_1", custody_repo=custody)
    assert ctx is not None
    assert "PRIORITY STEERING REVIEW FOR REQUEST root_1" in ctx
    assert "ps_prio_1" in ctx
    assert "Switch scope to Q4 US only." in ctx
    assert "<<<" in ctx
    assert "decide_steering" in ctx


@pytest.mark.asyncio
async def test_a4_c32_c06_delegation_intent_propagation_durable_admission_prompt_and_intent_changed(
    tmp_path: Path,
) -> None:
    """A4 + C32 + C06:
    1. Lead delegation attaches root's current work.intent (version, text) onto task.request.
    2. Worker admission persists intent_version + intent_text durably in WorkLedger and
       ThreadRecordStore (without adding fields to Task/MessageMeta/ScheduledMessage),
       survives worker restart, and renders fenced CURRENT REQUEST INTENT in worker prompts.
    3. ledger.fact(intent_changed) updates BOTH WorkLedger AND ThreadRecordStore atomically on
       worker and lead, and an out-of-order older intent_changed never regresses version or text.
    """

    # 1. Lead resolves root intent from TeamCustodyRepository and attaches it on send_delegated_task_request.
    custody = TeamCustodyRepository(_sqlite_settings(tmp_path, "custody_a4.db"))
    # Seed v1 request intent for root_1 via TeamCustodyRepository.set_request_intent.
    from storage.team_custody_repository import CommandOutcome

    seed_req: Any = getattr(_decide_helpers, "_seed_request_with_subtasks")
    seed_req(
        custody,
        person_ref="person_1",
        now=NOW,
        root_id="root_1",
        conversation_id="conv_1",
        subtasks=(),
    )
    custody.set_request_intent(
        team_id=TEAM,
        root_task_id="root_1",
        seen_version=0,
        text="Focus strictly on Q4 US SaaS revenue; drop EMEA.",
        updated_by_agent_id="lead_1",
        now=NOW,
        command_outcome=CommandOutcome(
            team_id=TEAM,
            retry_key="cmd_intent_seed_1",
            person_id="person_1",
            kind="intent.set",
            body_digest="a" * 64,
            now=NOW,
            reply_for=lambda res: {"outcome": "ok", "version": getattr(res, "version", 1)},
        ),
        build_intent_fact_outbox=lambda *_a, **_kw: None,
    )

    captured_delegations: list[dict[str, Any]] = []

    class _RecordingBridge:
        team_id = TEAM
        team_custody_repo = custody

        def _work_ledger(self) -> Any:
            return None

        async def send_delegated_task_request(self, **kwargs: Any) -> Any:
            captured_delegations.append(dict(kwargs))
            return SimpleNamespace(published=True, entry_id="entry_1")

    lead_tm = TaskManager(storage_settings=_sqlite_settings(tmp_path, "lead_del.db"))
    lead_tm.set_owner_identity("lead_1", "Lead", TEAM, "TeamArchitect")
    lead_tm.add_task(
        Task(task_id="root_1", task_type=MessageMetaType.REQUEST, problem_statement="Original prompt"),
        MessageHeader(from_agent_id="gateway"),
        MessageMeta(msg_correlation_id="corr_1"),
        owner_person_id="person_1",
    )
    lead_agent = SimpleNamespace(
        id="lead_1",
        team_id=TEAM,
        is_team_lead=True,
        named_agent_type="TeamArchitect",
        logger=logging.getLogger("test.phase4.intent"),
        task_manager=lead_tm,
        protocol1=AgentProtocol1Collaborators(work_bridge=_RecordingBridge()),
        stores=AgentStoreRegistry(team_custody_repository=custody),
    )
    subtask_env = MessageEnvelope(
        msg_content=Task(
            task_id="sub_1",
            parent_task_id="root_1",
            task_type=MessageMetaType.REQUEST,
            problem_statement="Pull Q4 US SaaS revenue metrics.",
        ),
        msg_header=MessageHeader(from_agent_id="lead_1", to_routing_path=f"{TEAM}_Researcher"),
        msg_meta=MessageMeta(
            msg_correlation_id="corr_1",
            to_named_agent_type="Researcher",
            root_task_id="root_1",
        ),
    )
    assert (
        await dispatch_agent_protocol1_outbound(
            lead_agent, envelope=subtask_env, routing_key=f"{TEAM}_Researcher"
        )
        is True
    )
    assert len(captured_delegations) == 1
    assert captured_delegations[0]["intent_version"] == 1
    assert captured_delegations[0]["intent_text"] == "Focus strictly on Q4 US SaaS revenue; drop EMEA."
    sent_pkt = captured_delegations[0]["worker_handoff_packet"]
    assert sent_pkt is not None
    assert sent_pkt.intent_version == 1
    assert "Focus strictly on Q4 US SaaS revenue; drop EMEA." in sent_pkt.contract_summary

    # 2. Build real wire task.request body with work.intent and admit durably on worker (C32).
    from custom_agents.protocol1_delegation import build_delegated_task_request_body

    req_body = build_delegated_task_request_body(
        task_id="sub_1",
        target_kind="pool",
        target_id="Researcher",
        instructions="Pull Q4 US SaaS revenue metrics.",
        root_task_id="root_1",
        origin="delegation",
        reply_target="agent",
        reply_id="lead_1",
        parent_task_id="root_1",
        intent_version=captured_delegations[0]["intent_version"],
        intent_text=captured_delegations[0]["intent_text"],
    )
    KINDS["task.request"].body_model.validate_python(req_body)
    verified_req = _make_verified_frame(kind="task.request", body=req_body)
    decoded_req = decode_task_request_envelope(verified_req, receiver_agent_id="worker_1")
    assert decoded_req.intent_version == 1
    assert decoded_req.intent_text == "Focus strictly on Q4 US SaaS revenue; drop EMEA."

    worker_db = _sqlite_settings(tmp_path, "worker_a4.db")
    worker_tm = TaskManager(storage_settings=worker_db)
    worker_tm.set_owner_identity("worker_1", "Researcher-1", TEAM, "Researcher")
    thread_record = build_thread_record_from_protocol1_request(
        verified_req,
        decoded_req,
        owner_agent_id="worker_1",
        team_id=TEAM,
        now=format_timestamp(NOW),
    )
    assert thread_record.intent_version == 1

    admitted, replay_status = admit_task_with_replay(
        worker_tm,
        decoded_req.envelope.msg_content,
        decoded_req.envelope.msg_header,
        decoded_req.envelope.msg_meta,
        owner_person_id="person_1",
        replay_admission=_replay_admission("msg_req_1", "task.request", "d"),
        protocol1_custody=True,
        protocol1_root_task_id="root_1",
        protocol1_origin="delegation",
        thread_record=thread_record,
        request_intent_text=decoded_req.intent_text,
    )
    assert admitted is True and replay_status is ReplayStatus.NEW

    # Verify persistence across fresh repository reload (worker restart) — zero fields on Task/MessageMeta!
    reloaded_repo = create_runtime_state_repository(storage_settings=worker_db)
    reloaded_ledger = WorkLedger(
        repository=reloaded_repo, team_id=TEAM, owner_agent_id="worker_1", logger=logging.getLogger("test")
    )
    w_row = reloaded_ledger.get_task("sub_1")
    assert w_row is not None
    assert w_row.intent_version == 1
    assert w_row.intent_text == "Focus strictly on Q4 US SaaS revenue; drop EMEA."
    t_row = reloaded_repo.get_task_thread_record(team_id=TEAM, owner_agent_id="worker_1", task_id="sub_1")
    assert t_row is not None and t_row.intent_version == 1

    # Worker prompt renders fenced CURRENT REQUEST INTENT v1!
    worker_agent = SimpleNamespace(
        id="worker_1",
        team_id=TEAM,
        is_team_lead=False,
        task_manager=SimpleNamespace(runtime_state_store=reloaded_repo),
    )
    worker_prompt_ctx = await build_turn_worker_intent_instruction(worker_agent, "sub_1")
    assert worker_prompt_ctx is not None
    assert "version v1" in worker_prompt_ctx
    assert "CURRENT REQUEST INTENT V1" in worker_prompt_ctx
    assert "Focus strictly on Q4 US SaaS revenue; drop EMEA." in worker_prompt_ctx
    assert "<<<" in worker_prompt_ctx

    # 3. C06: ledger.fact(intent_changed) v2 updates BOTH WorkLedger AND ThreadRecordStore in one transaction!
    coord = Protocol1ControlCoordinator(agent_id="worker_1", logger=logging.getLogger("test.c06"))
    fact_v2_body = {
        "fact_id": "fact_iv2",
        "task_id": "root_1",
        "fact": {
            "type": "intent_changed",
            "root_task_id": "root_1",
            "version": 2,
            "text": "Q4 US SaaS revenue + gross margin YoY delta.",
        },
    }
    KINDS["ledger.fact"].body_model.validate_python(fact_v2_body)
    verified_fact_v2 = _make_verified_frame(
        kind="ledger.fact",
        body=fact_v2_body,
        sender_agent=None,
        sender_runtime="team-services-1",
        roles=(TEAM_SERVICES_ROLE,),
        message_id="msg_fact_v2",
    )
    status_v2 = await coord.handle_ledger_fact(
        worker_agent,
        decoded=DecodedLedgerFact(
            fact_id="fact_iv2",
            task_id="root_1",
            fact_type="intent_changed",
            fact=fact_v2_body["fact"],
            body=fact_v2_body,
            sender_agent_id=None,
            sender_runtime="team-services-1",
            sender_is_team_services=True,
        ),
        verified=verified_fact_v2,  # type: ignore[arg-type]
        replay_admission=_replay_admission("msg_fact_v2", "ledger.fact", "e"),
    )
    assert status_v2 is ReplayStatus.NEW
    w_row_v2 = reloaded_ledger.get_task("sub_1")
    assert w_row_v2 is not None
    assert w_row_v2.intent_version == 2
    assert w_row_v2.intent_text == "Q4 US SaaS revenue + gross margin YoY delta."
    t_row_v2 = reloaded_repo.get_task_thread_record(team_id=TEAM, owner_agent_id="worker_1", task_id="sub_1")
    assert t_row_v2 is not None and t_row_v2.intent_version == 2

    # Out-of-order stale intent_changed v1 must NOT regress intent_version OR intent_text!
    fact_stale_v1_body = {
        "fact_id": "fact_iv1_late",
        "task_id": "root_1",
        "fact": {
            "type": "intent_changed",
            "root_task_id": "root_1",
            "version": 1,
            "text": "OLD STALE TEXT THAT MUST NOT OVERWRITE V2",
        },
    }
    verified_fact_v1 = _make_verified_frame(
        kind="ledger.fact",
        body=fact_stale_v1_body,
        sender_agent=None,
        sender_runtime="team-services-1",
        roles=(TEAM_SERVICES_ROLE,),
        message_id="msg_fact_v1_late",
    )
    await coord.handle_ledger_fact(
        worker_agent,
        decoded=DecodedLedgerFact(
            fact_id="fact_iv1_late",
            task_id="root_1",
            fact_type="intent_changed",
            fact=fact_stale_v1_body["fact"],
            body=fact_stale_v1_body,
            sender_agent_id=None,
            sender_runtime="team-services-1",
            sender_is_team_services=True,
        ),
        verified=verified_fact_v1,  # type: ignore[arg-type]
        replay_admission=_replay_admission("msg_fact_v1_late", "ledger.fact", "f"),
    )
    w_row_after = reloaded_ledger.get_task("sub_1")
    assert w_row_after is not None
    assert w_row_after.intent_version == 2
    assert w_row_after.intent_text == "Q4 US SaaS revenue + gross margin YoY delta."
    t_row_after = reloaded_repo.get_task_thread_record(team_id=TEAM, owner_agent_id="worker_1", task_id="sub_1")
    assert t_row_after is not None and t_row_after.intent_version == 2
    updated_ctx = build_worker_intent_context(worker_agent, task_id="sub_1", work_ledger=reloaded_ledger)
    assert updated_ctx is not None and "version v2" in updated_ctx and "YoY delta" in updated_ctx


@pytest.mark.asyncio
async def test_a4_worker_task_result_tagging_and_lead_stale_intent_flagging_in_ledger_and_digest(
    tmp_path: Path,
) -> None:
    """A4:
    1. Worker outbound task.result tags intent_version (from WorkLedger) and steering_seen
       (live from WorkerHoldRegistry, and from persisted history after restart).
    2. Lead inbound task.result with intent_version < request.intent_version flags stale_intent
       on the WorkLedger subtask label & event AND surfaces [STALE INTENT v<r> < current v<c>]
       in the Your Work digest (both in Changes since last turn and across later turns).
    """

    # 1. Worker outbound task.result tagging (live steering_seen + after-restart history fallback).
    worker_repo = create_runtime_state_repository(storage_settings=_sqlite_settings(tmp_path, "w_res.db"))
    worker_ledger = WorkLedger(
        repository=worker_repo, team_id=TEAM, owner_agent_id="worker_1", logger=logging.getLogger("test")
    )
    worker_ledger.apply_changes(
        WorkLedgerChanges(
            task_upserts=(
                WorkLedgerTaskUpsert(
                    task_id="sub_1",
                    root_task_id="root_1",
                    parent_task_id="root_1",
                    person_ref="person_1",
                    state="open",
                    intent_version=1,
                    intent_text="v1 scope",
                ),
            )
        )
    )
    sent_results: list[dict[str, Any]] = []

    class _ResultBridge:
        team_id = TEAM
        thread_record_store = None

        def _work_ledger(self) -> WorkLedger:
            return worker_ledger

        async def send_delegated_task_result(self, **kwargs: Any) -> Any:
            sent_results.append(dict(kwargs))
            return SimpleNamespace(published=True, entry_id="res_1")

    worker_agent = SimpleNamespace(
        id="worker_1",
        team_id=TEAM,
        is_team_lead=False,
        task_manager=SimpleNamespace(get_task_info=lambda _tid: None),
        turn_execution=AgentTurnExecutionState(),
        protocol1=AgentProtocol1Collaborators(work_bridge=_ResultBridge()),
    )
    get_worker_hold_registry(worker_agent).record_steering_seen("sub_1", "steer_lead_42")

    res_env = MessageEnvelope(
        msg_content=Task(
            task_id="sub_1",
            parent_task_id="root_1",
            task_type=MessageMetaType.RESPONSE,
            answer="US revenue = $4.2M",
        ),
        msg_header=MessageHeader(from_agent_id="worker_1", to_agent_id="lead_1"),
        msg_meta=MessageMeta(msg_correlation_id="corr_1", root_task_id="root_1"),
    )
    assert (
        await dispatch_agent_protocol1_outbound(worker_agent, envelope=res_env, routing_key="lead_1")
        is True
    )
    assert len(sent_results) == 1
    assert sent_results[0]["intent_version"] == 1
    assert sent_results[0]["steering_seen"] == "steer_lead_42"

    # F6: Restarted worker (empty hold registry) recovers steering_seen from real persisted history
    # written by apply_protocol1_task_steer (canonical GUIDANCE_ACCEPTED_EVENT / STEERING_RELEASE_APPLIED_EVENT),
    # while ignoring synthetic refusal clears (reason='guidance_cleared_hold_before_refusal').
    from unittest.mock import AsyncMock

    from custom_agents.protocol1_control_work import (
        DecodedTaskSteer,
        apply_protocol1_task_steer,
    )
    from custom_agents.worker_steering_hold import extract_last_steering_seen_from_history
    from runtime_settings.requester_waits import (
        STEERING_RELEASE_APPLIED_EVENT,
        SYNTHETIC_REFUSAL_CLEAR_REASON,
    )

    sub_hist_task = Task(
        task_id="sub_1",
        parent_task_id="root_1",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Analyze US revenue",
        execution_history=[],
    )
    sub_hist_info = SimpleNamespace(
        task=sub_hist_task,
        meta=MessageMeta(msg_correlation_id="corr_1", root_task_id="root_1"),
        header=MessageHeader(from_agent_id="lead_1", to_agent_id="worker_1"),
        state=ProgressState.IN_PROGRESS,
    )

    def _append_hist(
        _tid: str,
        summary: str,
        *,
        entry_type: Any = TaskHistoryType.TASK_EVENT,
        importance: Any = TaskHistoryImportance.NORMAL,
        details: Optional[dict[str, Any]] = None,
    ) -> TaskHistoryEntry:
        entry = TaskHistoryEntry(
            entry_id=f"h_{len(sub_hist_task.execution_history) + 1}",
            task_id="sub_1",
            timestamp=format_timestamp(NOW),
            entry_type=entry_type,
            importance=importance,
            summary=summary,
            details=details or {},
        )
        sub_hist_task.execution_history.append(entry)
        return entry

    worker_pre_restart = SimpleNamespace(
        id="worker_1",
        team_id=TEAM,
        is_team_lead=False,
        paused=True,
        mid_turn_steering_enabled=True,
        turn_execution=AgentTurnExecutionState(),
        task_manager=SimpleNamespace(
            operations_runtime=SimpleNamespace(run=AsyncMock(side_effect=lambda fn, *a, **kw: fn(*a, **kw))),
            append_history_entry=_append_hist,
            get_task_info=lambda tid: sub_hist_info if tid == "sub_1" else None,
        ),
        protocol1=AgentProtocol1Collaborators(work_bridge=_ResultBridge()),
    )
    await apply_protocol1_task_steer(
        worker_pre_restart,
        task_info=sub_hist_info,
        decoded=DecodedTaskSteer(
            task_id="sub_1",
            steer_id="steer_persisted_99",
            person_steering_id="ps_99",
            action_type="guidance",
            guidance_source="lead",
            guidance_text="Focus on US SaaS only.",
            attachments=(),
            replied_message=None,
            sender_agent_id="lead_1",
            sender_runtime="team-services-1",
            sender_is_team_services=True,
            sender_is_lead=False,
            expires_at=NOW + timedelta(minutes=5),
            issued_at=NOW,
        ),
        blob_store=None,
    )
    # Append a trailing synthetic refusal clear — must be ignored when recovering steering_seen!
    sub_hist_task.execution_history.append(
        TaskHistoryEntry(
            entry_id="h_refusal_clear",
            task_id="sub_1",
            timestamp=format_timestamp(NOW + timedelta(seconds=1)),
            entry_type=TaskHistoryType.TASK_EVENT,
            importance=TaskHistoryImportance.NORMAL,
            summary="Synthetic hold clear on refusal",
            details={
                "event": STEERING_RELEASE_APPLIED_EVENT,
                "steer_id": "clear:steer_bad",
                "reason": SYNTHETIC_REFUSAL_CLEAR_REASON,
            },
        )
    )
    assert extract_last_steering_seen_from_history(sub_hist_task.execution_history) == "steer_persisted_99"

    worker_restarted = SimpleNamespace(
        id="worker_1",
        team_id=TEAM,
        is_team_lead=False,
        task_manager=SimpleNamespace(get_task_info=lambda _tid: None),
        turn_execution=AgentTurnExecutionState(),
        protocol1=AgentProtocol1Collaborators(work_bridge=_ResultBridge()),
    )
    # Rebuild holds from persisted history ALSO restores last_steering_seen accurately.
    rebuilt_reg = get_worker_hold_registry(worker_restarted)
    rebuilt_reg.rebuild_holds_from_history(task_id="sub_1", history=sub_hist_task.execution_history)
    assert rebuilt_reg.last_steering_seen("sub_1") == "steer_persisted_99"

    # Even with a brand-new empty hold registry (no rebuild called), protocol1_work history fallback recovers it!
    worker_restarted_empty = SimpleNamespace(
        id="worker_1",
        team_id=TEAM,
        is_team_lead=False,
        task_manager=SimpleNamespace(get_task_info=lambda _tid: None),
        turn_execution=AgentTurnExecutionState(),
        protocol1=AgentProtocol1Collaborators(work_bridge=_ResultBridge()),
    )
    res_with_history = MessageEnvelope(
        msg_content=Task(
            task_id="sub_1",
            parent_task_id="root_1",
            task_type=MessageMetaType.RESPONSE,
            answer="US revenue = $4.2M",
            execution_history=list(sub_hist_task.execution_history),
        ),
        msg_header=MessageHeader(from_agent_id="worker_1", to_agent_id="lead_1"),
        msg_meta=MessageMeta(msg_correlation_id="corr_1", root_task_id="root_1"),
    )
    assert (
        await dispatch_agent_protocol1_outbound(
            worker_restarted_empty, envelope=res_with_history, routing_key="lead_1"
        )
        is True
    )
    assert sent_results[1]["intent_version"] == 1
    assert sent_results[1]["steering_seen"] == "steer_persisted_99"

    # 2. Lead WorkLedger receives task.result (v1) while root_1 is already at v3 -> flagged stale in ledger & digest!
    lead_repo = create_runtime_state_repository(storage_settings=_sqlite_settings(tmp_path, "lead_stale.db"))
    lead_ledger = WorkLedger(
        repository=lead_repo, team_id=TEAM, owner_agent_id="lead_1", logger=logging.getLogger("test")
    )
    lead_ledger.apply_changes(
        WorkLedgerChanges(
            task_upserts=(
                WorkLedgerTaskUpsert(
                    task_id="root_1",
                    root_task_id="root_1",
                    person_ref="person_1",
                    state="open",
                    intent_version=3,
                    intent_text="Q4 US + Canada SaaS revenue only.",
                ),
            ),
            label_allocations=(
                WorkLedgerLabelAllocation(
                    task_id="root_1",
                    label_kind=LABEL_KIND_SUBTASK,
                    record_id="sub_1",
                    idempotency_key="subtask:sub_1",
                    summary="Pull Q4 US SaaS revenue",
                    metadata={"holder": "worker_1", "agent_type": "Researcher"},
                ),
                WorkLedgerLabelAllocation(
                    task_id="root_1",
                    label_kind=LABEL_KIND_SUBTASK,
                    record_id="sub_2",
                    idempotency_key="subtask:sub_2",
                    summary="Pull Q4 Canada SaaS revenue",
                    metadata={"holder": "worker_2", "agent_type": "Researcher"},
                ),
            ),
        )
    )
    # sub_1 returns stale v1 result; sub_2 returns fresh v3 result (real TaskResultBody contract).
    from custom_agents.protocol1_work import build_task_result_body

    stale_result_body = build_task_result_body(
        task=Task(
            task_id="sub_1",
            parent_task_id="root_1",
            task_type=MessageMetaType.RESPONSE,
            task_state=[(ProgressState.COMPLETED, format_timestamp(NOW))],
            answer="US revenue = $4.2M",
        ),
        delivery_ref=None,
        custody_version=1,
        sequence=1,
        require_delivery_ref=False,
        intent_version=1,
        steering_seen="steer_lead_42",
    )
    fresh_result_body = build_task_result_body(
        task=Task(
            task_id="sub_2",
            parent_task_id="root_1",
            task_type=MessageMetaType.RESPONSE,
            task_state=[(ProgressState.COMPLETED, format_timestamp(NOW))],
            answer="Canada revenue = $1.1M",
        ),
        delivery_ref=None,
        custody_version=1,
        sequence=1,
        require_delivery_ref=False,
        intent_version=3,
        steering_seen="steer_lead_55",
    )
    KINDS["task.result"].body_model.validate_python(stale_result_body)
    KINDS["task.result"].body_model.validate_python(fresh_result_body)

    lead_ledger.apply_changes(
        build_ledger_effect_changes(
            "task.result",
            stale_result_body,
            event_id="task.result:sub_1:m1",
            task_id="root_1",
            root_task_id="root_1",
            person_ref="person_1",
            current_request_intent_version=3,
        )
    )
    lead_ledger.apply_changes(
        build_ledger_effect_changes(
            "task.result",
            fresh_result_body,
            event_id="task.result:sub_2:m2",
            task_id="root_1",
            root_task_id="root_1",
            person_ref="person_1",
            current_request_intent_version=3,
        )
    )

    s1_label = lead_ledger.get_label_by_record_id(
        label_kind=LABEL_KIND_SUBTASK, record_id="sub_1", task_id="root_1"
    )
    s2_label = lead_ledger.get_label_by_record_id(
        label_kind=LABEL_KIND_SUBTASK, record_id="sub_2", task_id="root_1"
    )
    assert s1_label is not None
    assert s1_label.metadata["stale_intent"] is True
    assert s1_label.metadata["result_intent_version"] == 1
    assert s1_label.metadata["request_intent_version"] == 3
    assert s1_label.metadata["steering_seen"] == "steer_lead_42"
    assert s2_label is not None
    assert not s2_label.metadata.get("stale_intent")
    assert s2_label.metadata["result_intent_version"] == 3
    assert s2_label.metadata["steering_seen"] == "steer_lead_55"

    scope = LedgerVisibilityScope(
        verified_person_ref="person_1", is_team_lead=True, current_task_id="root_1"
    )
    digest_1 = build_work_ledger_digest(lead_ledger, scope=scope, execution_task_id="root_1", now=NOW)
    assert "STALE INTENT v1 < current v3" in digest_1.text
    assert "Stale-intent subtask results" in digest_1.text
    assert "S1 [resolved, STALE INTENT v1 < current v3" in digest_1.text
    # Fresh S2 is NOT flagged as stale!
    assert "S2 [resolved, STALE INTENT" not in digest_1.text

    # Even after committing the digest cursor on the next turn, S1 remains flagged in Your Work!
    assert digest_1.commit is not None
    digest_1.commit()
    digest_2 = build_work_ledger_digest(lead_ledger, scope=scope, execution_task_id="root_1", now=NOW)
    assert "S1 [resolved, STALE INTENT v1 < current v3" in digest_2.text
