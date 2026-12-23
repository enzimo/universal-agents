"""End-to-end tests for dual-topology context assembly, peer exchange ledger, and system run deltas."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional
from unittest.mock import AsyncMock

import pytest

from custom_agents.context_cache_diagnostics import (
    PROMPT_CACHE_CHECKS_STATE_KEY,
    PROMPT_CACHE_TURN_CONTEXT_KEY,
    register_prompt_cache_middleware,
)
from custom_agents.context_engine.base import ContextAssemblyRequest
from custom_agents.context_engine.context_profile import (
    InteractionClass,
    make_worker_conversation_id,
)
from custom_agents.context_engine.default import ContextEngineAdapters, DefaultContextEngine
from custom_agents.context_engine.peer_exchange_ledger import PeerExchangeLedger
from custom_agents.context_engine.system_run_deltas import build_system_run_deltas
from custom_agents.protocol1_delegation import (
    clear_trusted_peer_question_cache_for_agent,
    decode_agent_task_question,
    load_trusted_peer_question_metadata,
)
from custom_agents.protocol1_work import (
    decode_task_answer_envelope,
    dispatch_agent_protocol1_outbound,
)
from custom_agents.protocol1_work_bridge.setup_escalation import AgentBridgeSetupAndEscalationHandler
from custom_agents.task_manager import TaskManager
from custom_agents.task_message_runtime import _handle_task_query_for_parent
from custom_agents.work_ledger import WorkLedger
from custom_messages.contracts.envelope_v1 import MessageEnvelope
from custom_messages.contracts.routing_v1 import (
    GatewayContext,
    ManagerEscalationContext,
    MessageHeader,
    MessageMeta,
)
from custom_messages.contracts.task_v1 import Task, TaskQuery
from custom_messages.contracts.worker_handoff_v1 import WorkerHandoffPacketV1
from custom_messages.enums import MessageMetaType, RequesterType
from custom_messages.wire.encoding import format_timestamp
from custom_messages.wire.frame import Receiver, verify_frame
from custom_messages.wire.kinds import PROTOCOL
from custom_messages.wire.trust import sign_state
from protocol1_durable.durable_outbox import sign_durable_frame
from storage.config import resolve_storage_settings
from storage.conversation_repository import create_conversation_repository
from storage.pinned_memory_repository import COREMEM_BANK, USERMEM_BANK, create_pinned_memory_repository
from storage.protocol1_durable_types import DeliveryRefused
from storage.protocol1_replay_ledger import ReplayAdmission, ReplayStatus
from storage.thread_record_sql import TaskThreadRecordRow, ThreadRecordChanges
from storage.thread_records import ThreadRecordStore
from tests import message_contract_support as fixtures
from tests.test_protocol1_durable_receiver import INSTALLATION, TEAM
from tests.test_protocol1_trust_kernel import example_identity
from ua_kernel.storage_backends import STORAGE_BACKEND_SQLITE

NOW = fixtures.NOW


def _approx_model() -> Any:
    return SimpleNamespace(
        count_tokens=lambda messages=None, **_kw: max(1, len(str(messages or "")) // 4)
    )


def _sqlite_settings(tmp_path: Path, name: str) -> Any:
    return resolve_storage_settings(
        {"backend": STORAGE_BACKEND_SQLITE, STORAGE_BACKEND_SQLITE: {"path": str(tmp_path / name)}}
    )


def _adapters(
    *,
    verified_person: Optional[str] = "person_alice",
    ambient: str = "[Ambient Live Efforts]\n- Effort A",
    ref_cards: str = "[Referenced Thread]\n- Thread 1",
    person_role: str = "Person role: admin",
) -> ContextEngineAdapters:
    return ContextEngineAdapters(
        build_request_time_context=lambda _m: "Current time: 2026-10-22T12:00:00Z",
        build_request_conversation_context=lambda _m, _t: "",
        build_team_routing_prompt_context=lambda: "Available specialist targets:\n- `CodeWritingAgent`",
        verified_person_of=lambda _m: verified_person,
        build_person_role_context=lambda _m: person_role,
        build_ambient_live_efforts=lambda _req, _max: ambient,
        build_thread_reference_cards=lambda _req, _max: ref_cards,
    )


def _seed_pinned_memory(pinned_repo: Any, *, team_id: str, user_id: str) -> None:
    from storage.pinned_memory_changes import MemoryWriter

    writer = MemoryWriter.system(team_id)
    pinned_repo.create_coremem(
        team_id=team_id,
        fact_text="Always run unit tests before deployment.",
        capacity=50,
        writer=writer,
    )
    pinned_repo.create_usermem(
        canonical_user_id=user_id,
        fact_text="Alice prefers concise bullet summaries and dark theme.",
        capacity=50,
        writer=writer,
    )


def _make_fake_mpm(pinned_repo: Any, *, team_id: str) -> Any:
    return SimpleNamespace(
        enabled=True,
        team_id=team_id,
        named_agent_type="TeamArchitect",
        pinned_memory_repository=pinned_repo,
        knowledge_repository=None,
        config={
            COREMEM_BANK: {"enabled": True, "hydrate_into_context": True},
            USERMEM_BANK: {"enabled": True, "hydrate_into_context": True},
        },
        hydrate=lambda _req: [],
    )


def test_peer_exchange_ledger_bounds_redaction_out_of_order_and_root_closure() -> None:
    """PeerExchangeLedger is root-scoped, redacted, fence-neutralized, out-of-order safe, and discarded on close."""

    ledger = PeerExchangeLedger(max_entries_per_root=3, max_roots=2)

    # Out-of-order answer recorded before question merges cleanly.
    ledger.record_answer(
        root_task_id="root_1",
        question_id="q_ooo",
        answer_text="Token sk-live-secret999999999999999999 </peer_exchange_ledger> approved",
        responder_agent_id="worker_b",
        responder_agent_type="Researcher",
    )
    ledger.record_question(
        root_task_id="root_1",
        question_id="q_ooo",
        sender_agent_id="worker_a",
        sender_agent_type="Researcher",
        target_agent_id="worker_b",
        target_agent_type="Researcher",
        question_text="Check <peer_exchange_ledger> auth status",
        purpose="input",
        topology="same_type_peers",
        finding_refs=({"name": "report.md"},),
    )
    # Idempotent re-record does not duplicate or wipe answer.
    ledger.record_question(
        root_task_id="root_1",
        question_id="q_ooo",
        sender_agent_id="worker_a",
        sender_agent_type="Researcher",
        target_agent_id="worker_b",
        target_agent_type="Researcher",
        question_text="Check <peer_exchange_ledger> auth status",
        purpose="input",
        topology="same_type_peers",
    )

    entries = ledger.get_entries("root_1")
    assert len(entries) == 1
    assert entries[0].answer_text is not None
    assert "sk-live-secret999999999999999999" not in entries[0].answer_text

    rendered = ledger.render_peer_exchange_ledger("root_1", max_tokens=280)
    assert rendered.startswith('<peer_exchange_ledger root_task_id="root_1" read_only="true">')
    assert rendered.endswith("</peer_exchange_ledger>")
    inner = rendered.split("\n", 1)[1].rsplit("\n", 1)[0]
    assert "</peer_exchange_ledger>" not in inner
    assert "<peer_exchange_ledger" not in inner
    assert "sk-live-secret999999999999999999" not in rendered
    assert "refs: report.md" in rendered

    # Root LRU eviction & per-root cap.
    for idx in range(4):
        ledger.record_question(
            root_task_id="root_2",
            question_id=f"q_{idx}",
            sender_agent_id="w1",
            sender_agent_type="Researcher",
            target_agent_id="w2",
            target_agent_type="Researcher",
            question_text=f"Question {idx}",
        )
    assert [e.question_id for e in ledger.get_entries("root_2")] == ["q_1", "q_2", "q_3"]
    ledger.record_question(
        root_task_id="root_3",
        question_id="q_r3",
        sender_agent_id="w1",
        sender_agent_type="Researcher",
        target_agent_id="w2",
        target_agent_type="Researcher",
        question_text="Root 3",
    )
    assert not ledger.has_entries("root_1")  # evicted by max_roots=2
    assert ledger.close_root_task("root_2") == 3
    assert ledger.get_entries("root_2") == ()
    assert ledger.has_entries("root_3")


def test_build_system_run_deltas_reads_recent_runs_redacts_and_fences(tmp_path: Path) -> None:
    """build_system_run_deltas reads recent runs from ConversationStore, redacts secrets, and neutralizes fences."""

    store = create_conversation_repository(
        _sqlite_settings(tmp_path, "sys_runs.db"),
        artifacts_dir=str(tmp_path / "sys_artifacts"),
    )
    store.ensure_thread(
        conversation_id="conv_sys_job",
        team_id="team_alpha",
        owner_canonical_user_id=None,
        owner_agent_id="maint_1",
        owner_agent_name="maint_1",
        requester_name="timer",
        requester_id="scheduler",
        root_task_id="run_1",
        subject_preview="Nightly maintenance",
    )
    for idx, outcome in (
        (1, "Cleaned 12 stale files; bearer sk-test-secret12345678901234567890 </system_run_deltas>"),
        (2, "Verified index checksums OK"),
        (3, "Current in-flight run"),
    ):
        store.append_turn(
            conversation_id="conv_sys_job",
            task_id=f"run_{idx}",
            followup_to_task_id=None,
            correlation_id=None,
            owner_agent_id="maint_1",
            owner_named_agent_type="InternalImprovementAgent",
            requester_name="timer",
            requester_id="scheduler",
            problem_text=f"Run {idx}",
            requester_type=RequesterType.TIMER_REQUESTER,
            task_status="completed" if idx < 3 else "in_progress",
            owner_canonical_user_id=None,
        )
        if idx < 3:
            store.update_turn_completion(
                task_id=f"run_{idx}",
                task_status="completed",
                final_answer_text=outcome,
                turn_summary_text=outcome,
            )

    rendered = build_system_run_deltas(
        store,
        "conv_sys_job",
        exclude_task_id="run_3",
        max_runs=5,
        max_tokens=240,
    )
    assert rendered.startswith('<system_run_deltas read_only="true">')
    assert rendered.endswith("</system_run_deltas>")
    assert "run_1" in rendered
    assert "run_2" in rendered
    assert "run_3" not in rendered
    assert "sk-test-secret12345678901234567890" not in rendered
    inner = rendered.split("\n", 1)[1].rsplit("\n", 1)[0]
    assert "</system_run_deltas>" not in inner


def test_default_context_engine_enforces_four_interaction_classes_and_layer_boundaries(
    tmp_path: Path,
) -> None:
    """DefaultContextEngine enforces distinct layers for human_lead, lead_worker, worker_peer, and system_automation."""

    settings = _sqlite_settings(tmp_path, "ctx_matrix.db")
    conv_store = create_conversation_repository(
        settings,
        artifacts_dir=str(tmp_path / "ctx_artifacts"),
    )
    pinned_repo = create_pinned_memory_repository(settings)
    _seed_pinned_memory(pinned_repo, team_id="team_alpha", user_id="person_alice")

    # Seed a human conversation turn in conv_human.
    conv_store.ensure_thread(
        conversation_id="conv_human",
        team_id="team_alpha",
        owner_canonical_user_id="person_alice",
        owner_agent_id="lead_1",
        owner_agent_name="TeamArchitect",
        requester_name="Alice",
        requester_id="gw_1",
        root_task_id="root_prev",
        subject_preview="Earlier chat",
    )
    conv_store.append_turn(
        conversation_id="conv_human",
        task_id="root_prev",
        followup_to_task_id=None,
        correlation_id=None,
        owner_agent_id="lead_1",
        owner_named_agent_type="TeamArchitect",
        requester_name="Alice",
        requester_id="gw_1",
        problem_text="PRIVATE_HUMAN_HISTORY_SECRET_MARKER",
        requester_type=RequesterType.USER_REQUESTER,
        task_status="completed",
        owner_canonical_user_id="person_alice",
    )
    conv_store.update_turn_completion(
        task_id="root_prev",
        task_status="completed",
        final_answer_text="PRIVATE_HUMAN_ANSWER_MARKER",
        turn_summary_text="PRIVATE_HUMAN_ANSWER_MARKER",
    )

    # 1. human_lead: keeps usermem, coremem, conversation history, ambient live efforts, thread references.
    tm_lead = TaskManager(db_path=str(tmp_path / "tm_lead.db"))
    lead_engine = DefaultContextEngine(
        agent_id="lead_1",
        logger=logging.getLogger("test.ctx.lead"),
        task_manager=tm_lead,
        conversation_store=conv_store,
        conversation_compactor=None,
        model=_approx_model(),
        system_prompt="Lead system prompt",
        is_team_lead=True,
        named_agent_type="TeamArchitect",
        team_id="team_alpha",
        memory_plugin_manager=_make_fake_mpm(pinned_repo, team_id="team_alpha"),
        adapters=_adapters(verified_person="person_alice"),
    )
    human_task = Task(
        task_id="root_now",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Summarize progress",
    )
    human_meta = MessageMeta(
        conversation_id="conv_human",
        requester_type=RequesterType.USER_REQUESTER,
    )
    human_asm = lead_engine.assemble(
        ContextAssemblyRequest(
            incoming_content=human_task,
            incoming_header=MessageHeader(from_agent_id="gw_1", to_routing_path="lead_1"),
            incoming_meta=human_meta,
            identity_meta=human_meta,
            execution_task_id="root_now",
            incoming_message_json="{}",
        )
    )
    assert human_asm.interaction_class == InteractionClass.HUMAN_LEAD.value
    assert human_asm.manifest is not None
    assert human_asm.manifest.interaction_class == InteractionClass.HUMAN_LEAD.value
    assert human_asm.effective_conversation_id == "conv_human"
    assert "Alice prefers concise" in human_asm.stable_prompt
    assert "Always run unit tests" in human_asm.stable_prompt
    assert "PRIVATE_HUMAN_HISTORY_SECRET_MARKER" in human_asm.prompt
    assert "[Ambient Live Efforts]" in human_asm.dynamic_prompt

    # 2. lead_worker: isolated worker_conv_<hash>, immutable Layer-2 <worker_handoff_packet>,
    #    ZERO usermem, ZERO parent human chat history, ZERO ambient live efforts, Layer-4 superseding intent.
    tm_worker = TaskManager(db_path=str(tmp_path / "tm_worker.db"))
    worker_ledger = WorkLedger(
        repository=tm_worker.runtime_state_store,
        team_id="team_alpha",
        owner_agent_id="worker_1",
    )
    worker_ledger.register_task(
        task_id="root_now",
        root_task_id="root_now",
        intent_version=2,
        intent_text="Narrow scope to eu-west-1 only",
        durable=True,
    )
    worker_peer_ledger = PeerExchangeLedger()
    worker_engine = DefaultContextEngine(
        agent_id="worker_1",
        logger=logging.getLogger("test.ctx.worker"),
        task_manager=tm_worker,
        conversation_store=conv_store,
        conversation_compactor=None,
        model=_approx_model(),
        system_prompt="Worker system prompt",
        is_team_lead=False,
        named_agent_type="CodeWritingAgent",
        team_id="team_alpha",
        peer_exchange_ledger=worker_peer_ledger,
        memory_plugin_manager=_make_fake_mpm(pinned_repo, team_id="team_alpha"),
        adapters=_adapters(verified_person="person_alice"),
    )
    packet = WorkerHandoffPacketV1(
        root_task_id="root_now",
        parent_task_id="root_now",
        intent_version=1,
        domain_profile="coding",
        contract_summary="Intent: Ship migration | Assignment: Update schema validator",
        non_goals=("Do not touch billing tables",),
    )
    sub_task = Task(
        task_id="sub_1",
        parent_task_id="root_now",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Update schema validator",
        worker_handoff_packet=packet,
    )
    sub_meta = MessageMeta(
        conversation_id="conv_human",
        requester_type=RequesterType.AGENT_REQUESTER,
    )
    worker_asm = worker_engine.assemble(
        ContextAssemblyRequest(
            incoming_content=sub_task,
            incoming_header=MessageHeader(from_agent_id="lead_1", to_routing_path="worker_1"),
            incoming_meta=sub_meta,
            identity_meta=sub_meta,
            execution_task_id="sub_1",
            incoming_message_json="{}",
        )
    )
    assert worker_asm.interaction_class == InteractionClass.LEAD_WORKER.value
    assert worker_asm.domain_profile == "coding"
    assert worker_asm.effective_conversation_id == make_worker_conversation_id("sub_1")
    # Original meta.conversation_id stays intact for person-facing lookups.
    assert sub_meta.conversation_id == "conv_human"
    assert "<worker_handoff_packet" in worker_asm.stable_prompt
    assert "Update schema validator" in worker_asm.stable_prompt
    assert "Always run unit tests" in worker_asm.stable_prompt
    # Strictly omits usermem, parent human history, ambient live efforts, and person role.
    assert "Alice prefers concise" not in worker_asm.prompt
    assert "PRIVATE_HUMAN_HISTORY_SECRET_MARKER" not in worker_asm.prompt
    assert "[Ambient Live Efforts]" not in worker_asm.prompt
    assert "Person role:" not in worker_asm.prompt
    # Superseding intent note rendered in Layer 4 without mutating Layer 2.
    assert "<superseding_intent_note" in worker_asm.dynamic_prompt
    assert "v1 to v2" in worker_asm.dynamic_prompt
    assert "Narrow scope to eu-west-1 only" in worker_asm.dynamic_prompt
    assert "Narrow scope to eu-west-1 only" not in worker_asm.stable_prompt

    # 3. worker_peer: minimal shared-root contract + <peer_exchange_ledger> ONLY (no usermem/coremem/history).
    worker_peer_ledger.record_question(
        root_task_id="root_now",
        question_id="pq_1",
        sender_agent_id="worker_other",
        sender_agent_type="CodeWritingAgent",
        target_agent_id="worker_1",
        target_agent_type="CodeWritingAgent",
        question_text="Did migration v14 drop legacy column?",
        purpose="input",
        topology="same_type_peers",
    )
    tm_worker.add_task(
        sub_task,
        MessageHeader(from_agent_id="lead_1", to_routing_path="worker_1"),
        sub_meta,
        owner_person_id="person_alice",
    )
    peer_query = TaskQuery(
        task_query_id="pq_1",
        query_type=MessageMetaType.REQUEST,
        parent_task_id="sub_other",
        message="Did migration v14 drop legacy column?",
    )
    peer_meta = MessageMeta(
        conversation_id="conv_human",
        requester_type=RequesterType.AGENT_REQUESTER,
        peer_edge={
            "root_task_id": "root_now",
            "topology": "same_type_peers",
            "sender_agent_type": "CodeWritingAgent",
            "target_agent_type": "CodeWritingAgent",
            "answering_peer_question": True,
        },
    )
    peer_asm = worker_engine.assemble(
        ContextAssemblyRequest(
            incoming_content=peer_query,
            incoming_header=MessageHeader(from_agent_id="worker_other", to_routing_path="worker_1"),
            incoming_meta=peer_meta,
            identity_meta=peer_meta,
            execution_task_id="sub_other",
            incoming_message_json="{}",
        )
    )
    assert peer_asm.interaction_class == InteractionClass.WORKER_PEER.value
    assert peer_asm.effective_conversation_id is None
    assert "Shared Root Task: root_now" in peer_asm.stable_prompt
    assert "<peer_exchange_ledger" in peer_asm.dynamic_prompt
    assert "Did migration v14 drop legacy column?" in peer_asm.dynamic_prompt
    assert "Alice prefers concise" not in peer_asm.prompt
    assert "Always run unit tests" not in peer_asm.prompt
    assert "PRIVATE_HUMAN_HISTORY_SECRET_MARKER" not in peer_asm.prompt

    # 4. system_automation: person-owned schedule keeps dedicated thread & usermem;
    #    ownerless/internal maintenance omits usermem and emits <system_run_deltas>.
    conv_store.ensure_thread(
        conversation_id="conv_sched_alice",
        team_id="team_alpha",
        owner_canonical_user_id="person_alice",
        owner_agent_id="lead_1",
        owner_agent_name="TeamArchitect",
        requester_name="timer",
        requester_id="scheduler",
        root_task_id="sched_prev",
        subject_preview="Alice morning brief",
    )
    conv_store.append_turn(
        conversation_id="conv_sched_alice",
        task_id="sched_prev",
        followup_to_task_id=None,
        correlation_id=None,
        owner_agent_id="lead_1",
        owner_named_agent_type="TeamArchitect",
        requester_name="timer",
        requester_id="scheduler",
        problem_text="ALICE_SCHEDULE_HISTORY_MARKER",
        requester_type=RequesterType.TIMER_REQUESTER,
        delivery_state="delivered",
        task_status="completed",
        owner_canonical_user_id="person_alice",
    )
    conv_store.update_turn_completion(
        task_id="sched_prev",
        task_status="completed",
        final_answer_text="Morning brief delivered.",
        turn_summary_text="Morning brief delivered.",
    )
    sched_task = Task(
        task_id="sched_now",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Generate morning brief",
    )
    sched_meta = MessageMeta(
        conversation_id="conv_sched_alice",
        requester_type=RequesterType.TIMER_REQUESTER,
        gateway_context=GatewayContext(delivery_mode="cron", scheduled_job_id="job_morning"),
    )
    sched_asm = lead_engine.assemble(
        ContextAssemblyRequest(
            incoming_content=sched_task,
            incoming_header=MessageHeader(from_agent_id="scheduler", to_routing_path="lead_1"),
            incoming_meta=sched_meta,
            identity_meta=sched_meta,
            execution_task_id="sched_now",
            incoming_message_json="{}",
        )
    )
    assert sched_asm.interaction_class == InteractionClass.SYSTEM_AUTOMATION.value
    assert sched_asm.disable_cache_for_run is False
    assert "Alice prefers concise" in sched_asm.stable_prompt
    assert "ALICE_SCHEDULE_HISTORY_MARKER" in sched_asm.prompt
    assert "[Ambient Live Efforts]" not in sched_asm.prompt

    # Ownerless/internal system_automation omits usermem and includes <system_run_deltas>.
    maint_engine = DefaultContextEngine(
        agent_id="maint_1",
        logger=logging.getLogger("test.ctx.maint"),
        task_manager=tm_lead,
        conversation_store=conv_store,
        conversation_compactor=None,
        model=_approx_model(),
        system_prompt="Maint system prompt",
        is_team_lead=False,
        named_agent_type="InternalImprovementAgent",
        access_role="system",
        team_id="team_alpha",
        memory_plugin_manager=_make_fake_mpm(pinned_repo, team_id="team_alpha"),
        adapters=_adapters(verified_person=None),
    )
    maint_task = Task(
        task_id="maint_now",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Run nightly check",
    )
    maint_meta = MessageMeta(
        conversation_id="conv_sched_alice",
        requester_type=RequesterType.TIMER_REQUESTER,
        gateway_context=GatewayContext(delivery_mode="cron", scheduled_job_id="job_maint"),
    )
    maint_asm = maint_engine.assemble(
        ContextAssemblyRequest(
            incoming_content=maint_task,
            incoming_header=MessageHeader(from_agent_id="scheduler", to_routing_path="maint_1"),
            incoming_meta=maint_meta,
            identity_meta=maint_meta,
            execution_task_id="maint_now",
            incoming_message_json="{}",
            one_shot_flag=True,
        )
    )
    assert maint_asm.interaction_class == InteractionClass.SYSTEM_AUTOMATION.value
    assert maint_asm.disable_cache_for_run is True
    assert maint_asm.manifest is not None
    assert maint_asm.manifest.disable_cache_for_run is True
    assert "Alice prefers concise" not in maint_asm.prompt
    assert "<system_run_deltas" in maint_asm.dynamic_prompt
    assert "Morning brief delivered." in maint_asm.dynamic_prompt


def test_lead_derives_parent_interaction_class_and_fails_closed_when_missing(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """TeamLead answering worker escalations inherits parent task's class and fails closed if parent is absent."""

    settings = _sqlite_settings(tmp_path, "lead_parent_ic.db")
    pinned_repo = create_pinned_memory_repository(settings)
    _seed_pinned_memory(pinned_repo, team_id="team_alpha", user_id="person_alice")
    tm = TaskManager(db_path=str(tmp_path / "tm_ic.db"))

    # Seed a person-owned root task and a scheduled root task on TeamLead.
    human_root = Task(task_id="root_h", task_type=MessageMetaType.REQUEST, problem_statement="Plan launch")
    tm.add_task(
        human_root,
        MessageHeader(from_agent_id="gw_1", to_routing_path="lead_1"),
        MessageMeta(conversation_id="conv_h", requester_type=RequesterType.USER_REQUESTER),
        owner_person_id="person_alice",
    )
    sched_root = Task(task_id="root_s", task_type=MessageMetaType.REQUEST, problem_statement="Daily report")
    tm.add_task(
        sched_root,
        MessageHeader(from_agent_id="scheduler", to_routing_path="lead_1"),
        MessageMeta(
            conversation_id="conv_s",
            requester_type=RequesterType.TIMER_REQUESTER,
            gateway_context=GatewayContext(delivery_mode="cron", scheduled_job_id="job_daily"),
        ),
        owner_person_id="person_alice",
    )

    engine = DefaultContextEngine(
        agent_id="lead_1",
        logger=logging.getLogger("test.ctx.parent_ic"),
        task_manager=tm,
        conversation_store=None,
        conversation_compactor=None,
        model=_approx_model(),
        system_prompt="Lead",
        is_team_lead=True,
        named_agent_type="TeamArchitect",
        team_id="team_alpha",
        memory_plugin_manager=_make_fake_mpm(pinned_repo, team_id="team_alpha"),
        adapters=_adapters(verified_person="person_alice"),
    )

    def _assemble_esc(esc_id: str, source_task_id: str) -> Any:
        esc_task = Task(
            task_id=esc_id,
            parent_task_id=source_task_id,
            task_type=MessageMetaType.REQUEST,
            problem_statement="Worker needs decision",
        )
        esc_meta = MessageMeta(
            requester_type=RequesterType.AGENT_REQUESTER,
            manager_escalation=ManagerEscalationContext(
                escalation_id=esc_id,
                escalation_type="needs_user_input",
                source_task_id=source_task_id,
                source_agent_id="worker_1",
            ),
        )
        return engine.assemble(
            ContextAssemblyRequest(
                incoming_content=esc_task,
                incoming_header=MessageHeader(from_agent_id="worker_1", to_routing_path="lead_1"),
                incoming_meta=esc_meta,
                identity_meta=esc_meta,
                execution_task_id=esc_id,
                incoming_message_json="{}",
            )
        )

    # 1. Human parent -> human_lead (keeps usermem).
    asm_h = _assemble_esc("esc_h", "root_h")
    assert asm_h.interaction_class == InteractionClass.HUMAN_LEAD.value
    assert "Alice prefers concise" in asm_h.stable_prompt

    # 2. Scheduled parent -> system_automation.
    asm_s = _assemble_esc("esc_s", "root_s")
    assert asm_s.interaction_class == InteractionClass.SYSTEM_AUTOMATION.value

    # 3. Missing parent -> fails closed to system_automation without usermem + logs warning.
    with caplog.at_level(logging.WARNING):
        asm_missing = _assemble_esc("esc_missing", "root_nonexistent")
    assert asm_missing.interaction_class == InteractionClass.SYSTEM_AUTOMATION.value
    assert "Alice prefers concise" not in asm_missing.prompt
    assert any("lead_agent_turn_missing_parent_class" in rec.message for rec in caplog.records)


@pytest.mark.asyncio
async def test_prompt_cache_middleware_disables_cache_only_for_explicit_one_shot() -> None:
    """Explicit one_shot_flag=True sets cache_config=None; scheduled multi-call runs keep 5m caching."""

    from strands.middleware import InvokeModelStage

    middlewares: list[Any] = []

    class _FakeStrandsAgent:
        def add_middleware(self, stage: Any, fn: Any) -> None:
            assert stage == InvokeModelStage.Wrap
            middlewares.append(fn)

    class _FakeModel:
        config = {"model_id": "claude-sonnet-4-5"}

    agent = SimpleNamespace(
        id="maint_1",
        team_id="team_alpha",
        named_agent_type="InternalImprovementAgent",
        is_team_lead=False,
        model_provider="anthropic",
        model_id="claude-sonnet-4-5",
        litellm_api_mode="chat_completions",
        reasoning_effort=None,
        prompt_caching={"enabled": True, "ttl": "5m"},
        instance_root=None,
        workspace_dir=None,
        strands_runtime=SimpleNamespace(strands_agent=None),
    )
    fake_sa = _FakeStrandsAgent()
    assert register_prompt_cache_middleware(fake_sa, agent=agent, required=True) is True
    mw = middlewares[0]

    async def _run_call(*, is_one_shot: bool, is_scheduled: bool) -> dict[str, Any]:
        inv_state: dict[str, Any] = {
            PROMPT_CACHE_TURN_CONTEXT_KEY: {
                "team_id": "team_alpha",
                "named_agent_type": "InternalImprovementAgent",
                "is_team_lead": False,
                "is_scheduled": is_scheduled,
                "is_background_upkeep": True,
                "is_one_shot": is_one_shot,
                "provider": "anthropic",
                "model_id": "claude-sonnet-4-5",
                "task_id": "t_cache",
            }
        }
        ctx = SimpleNamespace(
            model=_FakeModel(),
            system_prompt="System",
            tool_specs=[],
            messages=[{"role": "user", "content": [{"text": "Hello"}]}],
            invocation_state=inv_state,
            dynamic_trailing_blocks=0,
            replace=lambda **kw: SimpleNamespace(**{**ctx.__dict__, **kw}),
        )

        async def _next(scoped: Any) -> Any:
            yield {"done": True}

        async for _ in mw(ctx, _next):
            pass
        return inv_state["request_state"][PROMPT_CACHE_CHECKS_STATE_KEY][-1]

    one_shot_check = await _run_call(is_one_shot=True, is_scheduled=True)
    assert one_shot_check["cache_enabled"] is False
    assert one_shot_check["cache_ttl"] is None

    scheduled_check = await _run_call(is_one_shot=False, is_scheduled=True)
    assert scheduled_check["cache_enabled"] is True
    assert scheduled_check["cache_ttl"] == "5m"


def _build_peer_trust_fixture() -> dict[str, Any]:
    trust = fixtures.trust_store()
    trust.partition_count = 8
    ts_id = example_identity("team-services-1", "test-services-key-1", 2)
    w_host = example_identity("worker-host-1", "test-worker-key-1", 3)

    def _open_session(agent_id: str, agent_type: str, session_id: str) -> Any:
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
                "issued_at": format_timestamp(NOW),
                "expires_at": format_timestamp(NOW + timedelta(days=7)),
                "body": {
                    "session": session_id,
                    "installation": INSTALLATION,
                    "team": TEAM,
                    "agent": agent_id,
                    "agent_type": agent_type,
                    "agent_role": "worker",
                    "runtime": w_host.certificate.runtime,
                    "placement_revision": 1,
                    "started_at": format_timestamp(NOW),
                    "ends_at": format_timestamp(NOW + timedelta(days=7)),
                },
            },
            ts_id.keys.application_key,
        )
        trust.add(json.dumps(rec, separators=(",", ":")).encode("utf-8"), now=NOW)
        return w_host.with_session(agent_id, session_id)

    worker_types = sorted(w_host.certificate.agent_types)
    w_type_a = worker_types[0]
    w_type_b = worker_types[1] if len(worker_types) > 1 else worker_types[0]
    return {
        "trust": trust,
        "w_a": _open_session("worker_a", w_type_a, "s-peer-a"),
        "w_b": _open_session("worker_b", w_type_a, "s-peer-b"),
        "w_c": _open_session("worker_c", w_type_b, "s-peer-c"),
        "type_a": w_type_a,
        "type_b": w_type_b,
    }


def _sign_and_verify_frame(
    fx: dict[str, Any],
    *,
    identity: Any,
    agent: str,
    kind: str,
    target_agent: str,
    body: dict[str, Any],
) -> Any:
    signed = sign_durable_frame(
        identity=identity,
        kind=kind,
        team=TEAM,
        audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": target_agent},
        body=body,
        agent=agent,
        issued_at=NOW,
    )
    receiver = Receiver(
        installation=INSTALLATION,
        team=TEAM,
        target="agent",
        id=target_agent,
        runtime="worker-host-1",
        agent_role="worker",
    )
    return verify_frame(
        signed.frame_bytes,
        arrived_on=signed.subject,
        receiver=receiver,
        trust=fx["trust"],
        replay=lambda _k: None,
        now=NOW,
    )


def _replay(msg_id: str, kind: str = "task.question") -> ReplayAdmission:
    return ReplayAdmission(
        receiver_scope="agent:team:worker",
        installation=INSTALLATION,
        runtime="worker-host-1",
        membership_epoch=3,
        message_id=msg_id,
        kind=kind,
        frame_digest=f"digest_{msg_id}",
        idempotency_key=f"idem_{msg_id}",
        admitted_at_utc=format_timestamp(NOW),
        keep_until_utc=format_timestamp(NOW + timedelta(hours=1)),
    )


@pytest.mark.asyncio
async def test_protocol1_sideways_peer_question_answer_restore_and_root_closure(
    tmp_path: Path,
) -> None:
    """Real signed Protocol 1.3 peer task.question -> worker_peer turn -> peer task.answer -> asking lead_worker."""

    # Runtime-only MessageMeta.peer_edge must never appear in JSON schema or wire dump.
    assert "peer_edge" not in MessageMeta.model_json_schema().get("properties", {})

    fx = _build_peer_trust_fixture()
    type_a = fx["type_a"]
    root_id = "root_peer_1"

    # Set up answering worker B with SQLite RuntimeStateStore + thread record + PeerExchangeLedger.
    tm_b = TaskManager(db_path=str(tmp_path / "tm_b.db"))
    now_iso = format_timestamp(NOW)
    thread_store_b = ThreadRecordStore(
        tm_b.runtime_state_store, team_id=TEAM, owner_agent_id="worker_b"
    )
    tm_b.runtime_state_store.save_task_runtime(
        owner_agent_id="worker_b",
        owner_agent_name="worker_b",
        team_id=TEAM,
        owner_named_agent_type=type_a,
        runtime_state_json=json.dumps({"schema_version": 3}),
        expect_existing=False,
        thread_changes=ThreadRecordChanges(
            upsert_records=(
                TaskThreadRecordRow(
                    team_id=TEAM,
                    owner_agent_id="worker_b",
                    task_id="sub_b",
                    requester_target="agent",
                    requester_id="lead_1",
                    requester_role="lead",
                    person_ref=None,
                    delivery_ref=None,
                    delivery_edge=None,
                    root_task_id=root_id,
                    parent_task_id=root_id,
                    origin="delegation",
                    authority_token_id=None,
                    authority_bound_type=None,
                    authority_bound_id=None,
                    authority_schedule_id=None,
                    topology="same_type_peers",
                    intent_version=1,
                    conversation_id="conv_human_peer",
                    status="open",
                    created_at=now_iso,
                    updated_at=now_iso,
                ),
            )
        ),
    )
    peer_ledger_b = PeerExchangeLedger()
    tm_b.peer_exchange_ledger = peer_ledger_b
    sub_b_pkt = WorkerHandoffPacketV1(
        root_task_id=root_id,
        parent_task_id=root_id,
        intent_version=1,
        domain_profile="coding",
        contract_summary="Intent: Fix the parser | Constraints: never touch production | Assignment: Inspect parser branch",
        non_goals=("Do not touch billing",),
    )
    tm_b.add_task(
        Task(
            task_id="sub_b",
            parent_task_id=root_id,
            task_type=MessageMetaType.REQUEST,
            problem_statement="Inspect parser branch",
            worker_handoff_packet=sub_b_pkt,
        ),
        MessageHeader(from_agent_id="lead_1", to_routing_path="worker_b"),
        MessageMeta(conversation_id="conv_human_peer", requester_type=RequesterType.AGENT_REQUESTER),
        owner_person_id="person_alice",
    )
    admitted_b: list[MessageEnvelope] = []

    class _FakeDeferredInbox:
        def __init__(self, sink: list[MessageEnvelope]) -> None:
            self._sink = sink

        async def admit_with_replay(self, envelope: MessageEnvelope, *, replay_admission: ReplayAdmission) -> ReplayStatus:
            # Simulate durable JSON round-trip (which strips exclude=True peer_edge!).
            dumped = envelope.model_dump(mode="json")
            assert "peer_edge" not in (dumped.get("msg_meta") or {})
            restored = MessageEnvelope.model_validate(dumped)
            self._sink.append(restored)
            return ReplayStatus.NEW

    agent_b = SimpleNamespace(
        id="worker_b",
        name="worker_b",
        team_id=TEAM,
        is_team_lead=False,
        named_agent_type=type_a,
        task_manager=tm_b,
        peer_exchange_ledger=peer_ledger_b,
        deferred_inbox=_FakeDeferredInbox(admitted_b),
        stores=SimpleNamespace(schedule_store=None, conversation_store=None),
        logger=logging.getLogger("test.peer.worker_b"),
    )
    bridge_b = SimpleNamespace(
        team_id=TEAM,
        agent_id="worker_b",
        thread_record_store=thread_store_b,
        _apply_registry_ledger_effect=AsyncMock(),
        send_task_answer=AsyncMock(),
    )
    handler_b = AgentBridgeSetupAndEscalationHandler(
        SimpleNamespace(
            agent=agent_b,
            team_id=TEAM,
            agent_id="worker_b",
            is_lead=False,
            logger=agent_b.logger,
            team_custody_repo=None,
            replay_ledger=SimpleNamespace(lookup=lambda _k: None, record_standalone=lambda _a: ReplayStatus.NEW),
            person_resolver=lambda _r: None,
            bridge=bridge_b,
            resolve_team_lead_id=lambda: "lead_1",
        ),
        custody_coordinator=SimpleNamespace(has_pending_pre_adoption_takeover=lambda _tid: False),
        on_admitted=lambda: None,
    )

    # 1. Wrong root_task_id is refused fail-closed.
    bad_q = _sign_and_verify_frame(
        fx,
        identity=fx["w_a"],
        agent="worker_a",
        kind="task.question",
        target_agent="worker_b",
        body={
            "question_id": "pq_bad_root",
            "task_id": "sub_a",
            "sequence": 1,
            "text": "Wrong root?",
            "can_answer": "peer",
            "purpose": {"type": "input", "allow_free_text": True},
            "peer_edge": {
                "root_task_id": "root_other",
                "topology": "same_type_peers",
                "sender_agent_type": type_a,
                "target_agent_type": type_a,
            },
        },
    )
    with pytest.raises(DeliveryRefused):
        await handler_b.handle_task_question(
            decode_agent_task_question(bad_q, receiver_agent_id="worker_b"),
            bad_q,
            _replay("m_bad"),
        )

    # 2. Valid signed peer task.question is admitted, recorded in PeerExchangeLedger, and persisted durably.
    good_q = _sign_and_verify_frame(
        fx,
        identity=fx["w_a"],
        agent="worker_a",
        kind="task.question",
        target_agent="worker_b",
        body={
            "question_id": "pq_valid_1",
            "task_id": "sub_a",
            "sequence": 1,
            "text": "Which parser branch handles v14?",
            "can_answer": "peer",
            "purpose": {"type": "input", "allow_free_text": True},
            "peer_edge": {
                "root_task_id": root_id,
                "topology": "same_type_peers",
                "sender_agent_type": type_a,
                "target_agent_type": type_a,
            },
        },
    )
    decoded_q = decode_agent_task_question(good_q, receiver_agent_id="worker_b")
    assert decoded_q.peer_edge is not None
    status = await handler_b.handle_task_question(
        decoded_q,
        good_q,
        _replay("m_good"),
    )
    assert status is ReplayStatus.NEW
    assert len(admitted_b) == 1
    assert peer_ledger_b.has_entries(root_id)

    # 3. Simulate restart: wipe in-memory cache + PeerExchangeLedger on worker B, then process the
    #    JSON-round-tripped envelope (whose meta.peer_edge was stripped!). Durable SQLite WorkLedger
    #    restores verified peer_edge so DefaultContextEngine runs under worker_peer.
    clear_trusted_peer_question_cache_for_agent(agent_b)
    peer_ledger_b.close_root_task(root_id)
    assert not peer_ledger_b.has_entries(root_id)

    pinned_repo = create_pinned_memory_repository(_sqlite_settings(tmp_path, "peer_mem.db"))
    _seed_pinned_memory(pinned_repo, team_id=TEAM, user_id="person_alice")
    engine_b = DefaultContextEngine(
        agent_id="worker_b",
        logger=logging.getLogger("test.peer.engine_b"),
        task_manager=tm_b,
        conversation_store=None,
        conversation_compactor=None,
        model=_approx_model(),
        system_prompt="Worker B",
        is_team_lead=False,
        named_agent_type=type_a,
        team_id=TEAM,
        peer_exchange_ledger=peer_ledger_b,
        memory_plugin_manager=_make_fake_mpm(pinned_repo, team_id=TEAM),
        adapters=_adapters(verified_person="person_alice"),
    )
    captured_asm: list[Any] = []

    async def _fake_process_llm(*, msg_content: Any, msg_header: Any, msg_meta: Any) -> TaskQuery:
        asm = engine_b.assemble(
            ContextAssemblyRequest(
                incoming_content=msg_content,
                incoming_header=msg_header,
                incoming_meta=msg_meta,
                identity_meta=msg_meta,
                execution_task_id=msg_content.parent_task_id,
                incoming_message_json="{}",
            )
        )
        captured_asm.append(asm)
        return TaskQuery(
            task_query_id=msg_content.task_query_id,
            query_type=MessageMetaType.RESPONSE,
            parent_task_id=msg_content.parent_task_id,
            message="Use parser_v14.py",
        )

    agent_b.process_llm_interaction = _fake_process_llm
    restored_env = admitted_b[0]
    assert restored_env.msg_meta.peer_edge is None  # stripped by JSON round-trip
    await _handle_task_query_for_parent(
        agent_b,
        restored_env.msg_content,
        restored_env.msg_header,
        restored_env.msg_meta,
    )
    assert len(captured_asm) == 1
    assert captured_asm[0].interaction_class == InteractionClass.WORKER_PEER.value
    assert "Shared Root Task: root_peer_1" in captured_asm[0].stable_prompt
    assert "Intent: Fix the parser" in captured_asm[0].stable_prompt
    assert "Constraints: never touch production" in captured_asm[0].stable_prompt
    assert "Non-Goals: Do not touch billing" in captured_asm[0].stable_prompt
    assert "Alice prefers concise" not in captured_asm[0].prompt
    assert "Always run unit tests" not in captured_asm[0].prompt
    assert "<peer_exchange_ledger" in captured_asm[0].dynamic_prompt
    assert "Which parser branch handles v14?" in captured_asm[0].dynamic_prompt
    assert load_trusted_peer_question_metadata(agent_b, question_id="pq_valid_1") is not None

    # 4. Outbound TaskQuery(RESPONSE) dispatch preserves peer_edge on send_task_answer.
    agent_b.protocol1 = SimpleNamespace(work_bridge=bridge_b, custody_coordinator=None)
    reply_query = TaskQuery(
        task_query_id="pq_valid_1",
        query_type=MessageMetaType.RESPONSE,
        parent_task_id="sub_a",
        message="Use parser_v14.py",
    )
    await dispatch_agent_protocol1_outbound(
        agent_b,
        envelope=MessageEnvelope(
            msg_content=reply_query,
            msg_header=MessageHeader(from_agent_id="worker_b", to_routing_path="worker_a"),
            msg_meta=MessageMeta(requester_type=RequesterType.AGENT_REQUESTER),
        ),
        routing_key="worker_a",
    )
    bridge_b.send_task_answer.assert_awaited_once()
    sent_kwargs = bridge_b.send_task_answer.await_args.kwargs
    assert sent_kwargs["peer_edge"] == {
        "root_task_id": root_id,
        "topology": "same_type_peers",
        "sender_agent_type": type_a,
        "target_agent_type": type_a,
    }

    # 5. Asking worker A receives signed peer task.answer: stays lead_worker with Layers 1-2 byte-identical.
    tm_a = TaskManager(db_path=str(tmp_path / "tm_a.db"))
    thread_store_a = ThreadRecordStore(
        tm_a.runtime_state_store, team_id=TEAM, owner_agent_id="worker_a"
    )
    tm_a.runtime_state_store.save_task_runtime(
        owner_agent_id="worker_a",
        owner_agent_name="worker_a",
        team_id=TEAM,
        owner_named_agent_type=type_a,
        runtime_state_json=json.dumps({"schema_version": 3}),
        expect_existing=False,
        thread_changes=ThreadRecordChanges(
            upsert_records=(
                TaskThreadRecordRow(
                    team_id=TEAM,
                    owner_agent_id="worker_a",
                    task_id="sub_a",
                    requester_target="agent",
                    requester_id="lead_1",
                    requester_role="lead",
                    person_ref=None,
                    delivery_ref=None,
                    delivery_edge=None,
                    root_task_id=root_id,
                    parent_task_id=root_id,
                    origin="delegation",
                    authority_token_id=None,
                    authority_bound_type=None,
                    authority_bound_id=None,
                    authority_schedule_id=None,
                    topology="same_type_peers",
                    intent_version=1,
                    conversation_id="conv_human_peer",
                    status="open",
                    created_at=now_iso,
                    updated_at=now_iso,
                ),
            )
        ),
    )
    peer_ledger_a = PeerExchangeLedger()
    tm_a.peer_exchange_ledger = peer_ledger_a
    pkt_a = WorkerHandoffPacketV1(
        root_task_id=root_id,
        parent_task_id=root_id,
        intent_version=1,
        domain_profile="coding",
        contract_summary="Intent: Fix parser | Assignment: Wire v14 parser",
    )
    sub_a = Task(
        task_id="sub_a",
        parent_task_id=root_id,
        task_type=MessageMetaType.REQUEST,
        problem_statement="Wire v14 parser",
        worker_handoff_packet=pkt_a,
    )
    sub_a_meta = MessageMeta(conversation_id="conv_human_peer", requester_type=RequesterType.AGENT_REQUESTER)
    tm_a.add_task(
        sub_a,
        MessageHeader(from_agent_id="lead_1", to_routing_path="worker_a"),
        sub_a_meta,
        owner_person_id="person_alice",
    )
    tm_a.add_task_query(
        "sub_a",
        TaskQuery(
            task_query_id="pq_valid_1",
            query_type=MessageMetaType.REQUEST,
            parent_task_id="sub_a",
            message="Which parser branch handles v14?",
        ),
    )

    engine_a = DefaultContextEngine(
        agent_id="worker_a",
        logger=logging.getLogger("test.peer.engine_a"),
        task_manager=tm_a,
        conversation_store=None,
        conversation_compactor=None,
        model=_approx_model(),
        system_prompt="Worker A",
        is_team_lead=False,
        named_agent_type=type_a,
        team_id=TEAM,
        peer_exchange_ledger=peer_ledger_a,
        memory_plugin_manager=_make_fake_mpm(pinned_repo, team_id=TEAM),
        adapters=_adapters(verified_person="person_alice"),
    )
    before_asm = engine_a.assemble(
        ContextAssemblyRequest(
            incoming_content=sub_a,
            incoming_header=MessageHeader(from_agent_id="lead_1", to_routing_path="worker_a"),
            incoming_meta=sub_a_meta,
            identity_meta=sub_a_meta,
            execution_task_id="sub_a",
            incoming_message_json="{}",
        )
    )

    admitted_a: list[MessageEnvelope] = []
    agent_a = SimpleNamespace(
        id="worker_a",
        team_id=TEAM,
        is_team_lead=False,
        named_agent_type=type_a,
        task_manager=tm_a,
        peer_exchange_ledger=peer_ledger_a,
        deferred_inbox=_FakeDeferredInbox(admitted_a),
        logger=logging.getLogger("test.peer.worker_a"),
    )
    bridge_a = SimpleNamespace(team_id=TEAM, agent_id="worker_a", thread_record_store=thread_store_a)
    handler_a = AgentBridgeSetupAndEscalationHandler(
        SimpleNamespace(
            agent=agent_a,
            team_id=TEAM,
            agent_id="worker_a",
            is_lead=False,
            logger=agent_a.logger,
            team_custody_repo=None,
            replay_ledger=SimpleNamespace(lookup=lambda _k: None, record_standalone=lambda _a: ReplayStatus.NEW),
            person_resolver=lambda _r: None,
            bridge=bridge_a,
            resolve_team_lead_id=lambda: "lead_1",
        ),
        custody_coordinator=SimpleNamespace(has_pending_pre_adoption_takeover=lambda _tid: False),
        on_admitted=lambda: None,
    )
    peer_ledger_a.record_question(
        root_task_id=root_id,
        question_id="pq_valid_1",
        sender_agent_id="worker_a",
        sender_agent_type=type_a,
        target_agent_id="worker_b",
        target_agent_type=type_a,
        question_text="Which parser branch handles v14?",
        purpose="input",
        topology="same_type_peers",
    )
    # Spoofed answer from a different colleague (worker_c) for worker_b's question is refused.
    spoof_ans = _sign_and_verify_frame(
        fx,
        identity=fx["w_c"],
        agent="worker_c",
        kind="task.answer",
        target_agent="worker_a",
        body={
            "question_id": "pq_valid_1",
            "task_id": "sub_a",
            "text": "Spoofed answer",
            "peer_edge": {
                "root_task_id": root_id,
                "topology": "same_type_peers",
                "sender_agent_type": fx["type_b"],
                "target_agent_type": type_a,
            },
        },
    )
    with pytest.raises(DeliveryRefused):
        handler_a.validate_task_answer(
            spoof_ans,
            decode_task_answer_envelope(spoof_ans, receiver_agent_id="worker_a"),
        )

    signed_ans = _sign_and_verify_frame(
        fx,
        identity=fx["w_b"],
        agent="worker_b",
        kind="task.answer",
        target_agent="worker_a",
        body={
            "question_id": "pq_valid_1",
            "task_id": "sub_a",
            "text": "Use parser_v14.py",
            "peer_edge": sent_kwargs["peer_edge"],
        },
    )
    decoded_ans = decode_task_answer_envelope(signed_ans, receiver_agent_id="worker_a")
    handler_a.validate_task_answer(signed_ans, decoded_ans)
    ans_status = await handler_a.admit_answer(
        decoded_ans,
        _replay("m_ans_1", kind="task.answer"),
    )
    assert ans_status is ReplayStatus.NEW

    # Resumed asking worker stays lead_worker with Layers 1-2 byte-identical and peer ledger in Layer 4.
    after_asm = engine_a.assemble(
        ContextAssemblyRequest(
            incoming_content=sub_a,
            incoming_header=MessageHeader(from_agent_id="lead_1", to_routing_path="worker_a"),
            incoming_meta=sub_a_meta,
            identity_meta=sub_a_meta,
            execution_task_id="sub_a",
            incoming_message_json="{}",
        )
    )
    assert after_asm.interaction_class == InteractionClass.LEAD_WORKER.value
    assert after_asm.stable_prompt == before_asm.stable_prompt
    assert "<peer_exchange_ledger" in after_asm.dynamic_prompt
    assert "Use parser_v14.py" in after_asm.dynamic_prompt

    # 6. Multi-subtask root: closing one sibling keeps PeerExchangeLedger alive until the last open task ends.
    sub_a2 = Task(
        task_id="sub_a2",
        parent_task_id=root_id,
        task_type=MessageMetaType.REQUEST,
        problem_statement="Sibling parser check",
        worker_handoff_packet=pkt_a,
    )
    tm_a.add_task(
        sub_a2,
        MessageHeader(from_agent_id="lead_1", to_routing_path="worker_a"),
        sub_a_meta,
        owner_person_id="person_alice",
    )
    assert peer_ledger_a.has_entries(root_id)
    tm_a.complete_task("sub_a2", datetime.now(timezone.utc).isoformat())
    assert peer_ledger_a.has_entries(root_id)
    tm_a.complete_task("sub_a", datetime.now(timezone.utc).isoformat())
    assert not peer_ledger_a.has_entries(root_id)

    # 7. Late peer answer after asking task closes is refused and does not repopulate the ledger.
    late_ans = _sign_and_verify_frame(
        fx,
        identity=fx["w_b"],
        agent="worker_b",
        kind="task.answer",
        target_agent="worker_a",
        body={
            "question_id": "pq_valid_1",
            "task_id": "sub_a",
            "text": "Late answer after closure",
            "peer_edge": sent_kwargs["peer_edge"],
        },
    )
    with pytest.raises(DeliveryRefused):
        handler_a.validate_task_answer(
            late_ans,
            decode_task_answer_envelope(late_ans, receiver_agent_id="worker_a"),
        )
    assert not peer_ledger_a.has_entries(root_id)

    # 8. Late peer question after receiver's thread record closes is refused and does not repopulate the ledger.
    peer_ledger_b.close_root_task(root_id)
    tm_b.runtime_state_store.save_task_runtime(
        owner_agent_id="worker_b",
        owner_agent_name="worker_b",
        team_id=TEAM,
        owner_named_agent_type=type_a,
        runtime_state_json=json.dumps({"schema_version": 3}),
        expect_existing=True,
        thread_changes=ThreadRecordChanges(
            upsert_records=(
                TaskThreadRecordRow(
                    team_id=TEAM,
                    owner_agent_id="worker_b",
                    task_id="sub_b",
                    requester_target="agent",
                    requester_id="lead_1",
                    requester_role="lead",
                    person_ref=None,
                    delivery_ref=None,
                    delivery_edge=None,
                    root_task_id=root_id,
                    parent_task_id=root_id,
                    origin="delegation",
                    authority_token_id=None,
                    authority_bound_type=None,
                    authority_bound_id=None,
                    authority_schedule_id=None,
                    topology="same_type_peers",
                    intent_version=1,
                    conversation_id="conv_human_peer",
                    status="closed",
                    created_at=now_iso,
                    updated_at=now_iso,
                ),
            )
        ),
    )
    late_q = _sign_and_verify_frame(
        fx,
        identity=fx["w_a"],
        agent="worker_a",
        kind="task.question",
        target_agent="worker_b",
        body={
            "question_id": "pq_late_after_close",
            "task_id": "sub_a",
            "sequence": 2,
            "text": "Are you still there?",
            "can_answer": "peer",
            "purpose": {"type": "input", "allow_free_text": True},
            "peer_edge": {
                "root_task_id": root_id,
                "topology": "same_type_peers",
                "sender_agent_type": type_a,
                "target_agent_type": type_a,
            },
        },
    )
    with pytest.raises(DeliveryRefused):
        await handler_b.handle_task_question(
            decode_agent_task_question(late_q, receiver_agent_id="worker_b"),
            late_q,
            _replay("m_late_q"),
        )
    assert not peer_ledger_b.has_entries(root_id)


@pytest.mark.asyncio
async def test_real_universal_agent_peer_question_keeps_queue_intent_and_reply_intact(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Real UniversalAgent + TaskManager answering a signed peer question preserves queue, intent, contract, and reply."""

    from unittest.mock import MagicMock, patch

    from custom_agents.delegation_runtime import resolve_request_intent_for_agent
    from custom_agents.strands_agent import UniversalAgent
    from custom_agents.structured_llm_messages import ModelWorkerTurnDecision
    from custom_agents.task_message_runtime import _handle_task_query_message
    from custom_messages.enums import ProgressState
    from storage.work_ledger_sql import LABEL_KIND_QUESTION
    from strands.agent.agent_result import AgentResult

    fx = _build_peer_trust_fixture()
    type_a = fx["type_a"]
    root_id = "root_real_peer_1"
    now_iso = format_timestamp(NOW)

    tm = TaskManager(db_path=str(tmp_path / "real_worker_b.db"))
    with (
        patch("custom_agents.strands_agent.Agent"),
        patch(
            "custom_agents.strands_agent.UniversalAgent.configure_model",
            return_value=_approx_model(),
        ),
    ):
        agent = UniversalAgent(
            id="worker_b",
            name="worker_b",
            role="Worker",
            tools=[],
            team_id=TEAM,
            named_agent_type=type_a,
            is_team_lead=False,
            task_manager=tm,
            instance_root=str(tmp_path / "instance_b"),
        )

    # Seed worker_b's real queued subtask sub_b with its own handoff packet, thread record, and ledger intent.
    tm.set_owner_identity("worker_b", "worker_b", TEAM, type_a)
    tm.runtime_state_store.save_task_runtime(
        owner_agent_id="worker_b",
        owner_agent_name="worker_b",
        team_id=TEAM,
        owner_named_agent_type=type_a,
        runtime_state_json=json.dumps({"schema_version": 3}),
        expect_existing=False,
        thread_changes=ThreadRecordChanges(
            upsert_records=(
                TaskThreadRecordRow(
                    team_id=TEAM,
                    owner_agent_id="worker_b",
                    task_id="sub_b",
                    requester_target="agent",
                    requester_id="lead_1",
                    requester_role="lead",
                    person_ref=None,
                    delivery_ref=None,
                    delivery_edge=None,
                    root_task_id=root_id,
                    parent_task_id=root_id,
                    origin="delegation",
                    authority_token_id=None,
                    authority_bound_type=None,
                    authority_bound_id=None,
                    authority_schedule_id=None,
                    topology="same_type_peers",
                    intent_version=1,
                    conversation_id="conv_real_peer",
                    status="open",
                    created_at=now_iso,
                    updated_at=now_iso,
                ),
            )
        ),
    )
    sub_b_pkt = WorkerHandoffPacketV1(
        root_task_id=root_id,
        parent_task_id=root_id,
        intent_version=1,
        domain_profile="coding",
        contract_summary="Intent: Fix the parser | Constraints: never touch production | Assignment: Inspect parser branch",
        non_goals=("Do not touch billing",),
    )
    sub_b = Task(
        task_id="sub_b",
        parent_task_id=root_id,
        task_type=MessageMetaType.REQUEST,
        problem_statement="Inspect parser branch",
        worker_handoff_packet=sub_b_pkt,
    )
    sub_b_meta = MessageMeta(
        conversation_id="conv_real_peer",
        requester_type=RequesterType.AGENT_REQUESTER,
    )
    assert tm.add_task(
        sub_b,
        MessageHeader(from_agent_id="lead_1", to_routing_path="worker_b"),
        sub_b_meta,
        owner_person_id="person_alice",
    )
    ledger = WorkLedger(repository=tm.runtime_state_store, team_id=TEAM, owner_agent_id="worker_b")
    ledger.register_task(
        task_id="sub_b",
        root_task_id=root_id,
        intent_version=1,
        intent_text="Fix the parser",
        durable=True,
    )

    # Wire real bridge stub (replacing only outgoing send_task_answer transport).
    thread_store = ThreadRecordStore(tm.runtime_state_store, team_id=TEAM, owner_agent_id="worker_b")
    bridge = SimpleNamespace(
        team_id=TEAM,
        agent_id="worker_b",
        thread_record_store=thread_store,
        _apply_registry_ledger_effect=AsyncMock(),
        send_task_answer=AsyncMock(),
    )
    agent.protocol1.work_bridge = bridge
    admitted: list[MessageEnvelope] = []

    async def _round_trip_admit(
        envelope: MessageEnvelope, *, replay_admission: ReplayAdmission
    ) -> ReplayStatus:
        dumped = envelope.model_dump(mode="json")
        assert "peer_edge" not in (dumped.get("msg_meta") or {})
        admitted.append(MessageEnvelope.model_validate(dumped))
        return ReplayStatus.NEW

    agent.deferred_inbox.admit_with_replay = _round_trip_admit  # type: ignore[method-assign]
    handler = AgentBridgeSetupAndEscalationHandler(
        SimpleNamespace(
            agent=agent,
            team_id=TEAM,
            agent_id="worker_b",
            is_lead=False,
            logger=agent.logger,
            team_custody_repo=None,
            replay_ledger=SimpleNamespace(lookup=lambda _k: None, record_standalone=lambda _a: ReplayStatus.NEW),
            person_resolver=lambda _r: None,
            bridge=bridge,
            resolve_team_lead_id=lambda: "lead_1",
        ),
        custody_coordinator=SimpleNamespace(has_pending_pre_adoption_takeover=lambda _tid: False),
        on_admitted=lambda: None,
    )

    signed_q = _sign_and_verify_frame(
        fx,
        identity=fx["w_a"],
        agent="worker_a",
        kind="task.question",
        target_agent="worker_b",
        body={
            "question_id": "pq_real_1",
            "task_id": "sub_a",
            "sequence": 1,
            "text": "Which parser handles v14?",
            "can_answer": "peer",
            "purpose": {"type": "input", "allow_free_text": True},
            "peer_edge": {
                "root_task_id": root_id,
                "topology": "same_type_peers",
                "sender_agent_type": type_a,
                "target_agent_type": type_a,
            },
        },
    )
    decoded_q = decode_agent_task_question(signed_q, receiver_agent_id="worker_b")
    assert await handler.handle_task_question(decoded_q, signed_q, _replay("m_real_1")) is ReplayStatus.NEW

    # Repeated delivery updates label cleanly without TypeError or fake root intent row.
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        assert await handler.handle_task_question(decoded_q, signed_q, _replay("m_real_1_dup")) is ReplayStatus.NEW
    assert not any("peer_question_metadata_persist_failed" in r.message for r in caplog.records)
    assert ledger.get_task(root_id) is None
    assert resolve_request_intent_for_agent(agent, parent_task_id="sub_b", root_task_id=root_id) == (
        1,
        "Fix the parser",
    )

    # Clear in-memory cache so _handle_task_query_message must restore verified peer_edge from durable storage.
    clear_trusted_peer_question_cache_for_agent(agent)

    # Replace ONLY the model invocation output inside real turn_executor while keeping real context assembly,
    # real execute_turn_decision outbox batch, and real dispatch_agent_protocol1_outbound.
    captured_assemblies: list[Any] = []

    async def _fake_invoke_model(turn: Any) -> None:
        captured_assemblies.append(turn.assembly)
        decision = ModelWorkerTurnDecision.model_validate(
            {
                "summary_for_history": "Answered colleague parser question",
                "actions": [
                    {
                        "action_type": "task_query",
                        "task_query": {
                            "query_type": "response",
                            "message": "Use parser_v14.py",
                        },
                    }
                ],
            }
        )
        turn.result = AgentResult(
            stop_reason="end_turn",
            message={"role": "assistant", "content": [{"text": "Use parser_v14.py"}]},
            metrics=MagicMock(),
            state={},
            structured_output=decision,
        )

    agent.turn_executor._invoke_model = _fake_invoke_model  # type: ignore[method-assign]

    env = admitted[0]
    assert env.msg_meta.peer_edge is None
    await _handle_task_query_message(agent, env.msg_content, env.msg_header, env.msg_meta)

    # 1. Context assembly ran under worker_peer with shared contract, constraints, and non-goals.
    assert len(captured_assemblies) == 1
    peer_asm = captured_assemblies[0]
    assert peer_asm.interaction_class == InteractionClass.WORKER_PEER.value
    assert "Shared Root Task: root_real_peer_1" in peer_asm.stable_prompt
    assert "Intent: Fix the parser" in peer_asm.stable_prompt
    assert "Constraints: never touch production" in peer_asm.stable_prompt
    assert "Non-Goals: Do not touch billing" in peer_asm.stable_prompt
    assert "<peer_exchange_ledger" in peer_asm.dynamic_prompt

    # 2. Real send step dispatched task.answer with swapped peer_edge and marked the label answered.
    bridge.send_task_answer.assert_awaited_once()
    sent_kw = bridge.send_task_answer.await_args.kwargs
    assert sent_kw["recipient_agent_id"] == "worker_a"
    assert sent_kw["question_id"] == "pq_real_1"
    assert sent_kw["task_id"] == "sub_a"
    assert sent_kw["text"] == "Use parser_v14.py"
    assert sent_kw["peer_edge"] == {
        "root_task_id": root_id,
        "topology": "same_type_peers",
        "sender_agent_type": type_a,
        "target_agent_type": type_a,
    }
    q_label = ledger.get_label_by_record_id(label_kind=LABEL_KIND_QUESTION, record_id="pq_real_1")
    assert q_label is not None
    assert q_label.state == "answered"
    assert (q_label.metadata or {}).get("answer_text") == "Use parser_v14.py"

    # 3. Real TaskManager list & queue stayed clean: sub_a was never registered, sub_b stays ACCEPTED & queued,
    #    and a subsequent reassigned sub_a is accepted cleanly.
    assert tm.get_task_info("sub_a") is None
    sub_b_info = tm.get_task_info("sub_b")
    assert sub_b_info is not None
    assert sub_b_info.state == ProgressState.ACCEPTED
    assert tm.get_next_task_to_process() == "sub_b"
    assert tm.add_task(
        Task(
            task_id="sub_a",
            parent_task_id=root_id,
            task_type=MessageMetaType.REQUEST,
            problem_statement="Reassigned parser task",
        ),
        MessageHeader(from_agent_id="lead_1", to_routing_path="worker_b"),
        MessageMeta(conversation_id="conv_real_peer", requester_type=RequesterType.AGENT_REQUESTER),
        owner_person_id="person_alice",
    )

    # 4. Intent stayed untouched: no fake 'Peer exchange scope' row and no false superseding_intent_note on sub_b.
    assert ledger.get_task(root_id) is None
    assert resolve_request_intent_for_agent(agent, parent_task_id="sub_b", root_task_id=root_id) == (
        1,
        "Fix the parser",
    )
    sub_b_asm = agent.strands_runtime.context_engine.assemble(
        ContextAssemblyRequest(
            incoming_content=sub_b,
            incoming_header=MessageHeader(from_agent_id="lead_1", to_routing_path="worker_b"),
            incoming_meta=sub_b_meta,
            identity_meta=sub_b_meta,
            execution_task_id="sub_b",
            incoming_message_json="{}",
        )
    )
    assert "Peer exchange scope" not in sub_b_asm.prompt
    assert "<superseding_intent_note" not in sub_b_asm.dynamic_prompt
