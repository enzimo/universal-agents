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


class _FakeCustodyRepo:
    """Minimal authoritative custody repository stub for peer-question holder/root verification."""

    def __init__(self, rows: Optional[dict[tuple[str, str], Any]] = None) -> None:
        self._rows: dict[tuple[str, str], Any] = dict(rows or {})

    def set_row(
        self,
        *,
        team_id: str,
        task_id: str,
        root_task_id: str,
        holder_agent_id: Optional[str],
        state: str = "claimed",
    ) -> None:
        self._rows[(team_id, task_id)] = SimpleNamespace(
            team_id=team_id,
            task_id=task_id,
            root_task_id=root_task_id,
            holder_agent_id=holder_agent_id,
            state=state,
            requester_target="agent",
            requester_id="lead_1",
        )

    def get(self, team_id: str, task_id: str) -> Any:
        return self._rows.get((team_id, task_id))


def _peer_custody_repo(root_task_id: str, *, task_id: str = "sub_a", holder: str = "worker_a") -> _FakeCustodyRepo:
    repo = _FakeCustodyRepo()
    repo.set_row(team_id=TEAM, task_id=task_id, root_task_id=root_task_id, holder_agent_id=holder, state="claimed")
    return repo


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

    # Ownerless/internal system_automation omits usermem, never reads a person-owned thread,
    # and includes <system_run_deltas> strictly from ownerless system threads.
    conv_store.ensure_thread(
        conversation_id="conv_sys_maint",
        team_id="team_alpha",
        owner_canonical_user_id=None,
        owner_agent_id="maint_1",
        owner_agent_name="maint_1",
        requester_name="timer",
        requester_id="scheduler",
        root_task_id="maint_prev",
        subject_preview="Nightly maintenance",
    )
    conv_store.append_turn(
        conversation_id="conv_sys_maint",
        task_id="maint_prev",
        followup_to_task_id=None,
        correlation_id=None,
        owner_agent_id="maint_1",
        owner_named_agent_type="InternalImprovementAgent",
        requester_name="timer",
        requester_id="scheduler",
        problem_text="Run previous nightly check",
        requester_type=RequesterType.TIMER_REQUESTER,
        delivery_state="delivered",
        task_status="completed",
        owner_canonical_user_id=None,
    )
    conv_store.update_turn_completion(
        task_id="maint_prev",
        task_status="completed",
        final_answer_text="Nightly index check passed.",
        turn_summary_text="Nightly index check passed.",
    )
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
    # Person-owned thread must never leak into ownerless <system_run_deltas>.
    leaked_meta = MessageMeta(
        conversation_id="conv_sched_alice",
        requester_type=RequesterType.TIMER_REQUESTER,
        gateway_context=GatewayContext(delivery_mode="cron", scheduled_job_id="job_maint"),
    )
    leaked_asm = maint_engine.assemble(
        ContextAssemblyRequest(
            incoming_content=maint_task,
            incoming_header=MessageHeader(from_agent_id="scheduler", to_routing_path="maint_1"),
            incoming_meta=leaked_meta,
            identity_meta=leaked_meta,
            execution_task_id="maint_now",
            incoming_message_json="{}",
            one_shot_flag=True,
        )
    )
    assert "<system_run_deltas" not in leaked_asm.dynamic_prompt
    assert "Morning brief delivered." not in leaked_asm.prompt

    maint_meta = MessageMeta(
        conversation_id="conv_sys_maint",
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
    assert "Nightly index check passed." in maint_asm.dynamic_prompt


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
        admitted_at_utc=NOW,
        keep_until_utc=NOW + timedelta(hours=1),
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
        def __init__(self, sink: list[MessageEnvelope], *, ledger: Optional[WorkLedger] = None) -> None:
            self._sink = sink
            self._ledger = ledger

        async def admit_with_replay(
            self,
            envelope: MessageEnvelope,
            *,
            replay_admission: ReplayAdmission,
            work_ledger_changes: Optional[Any] = None,
        ) -> ReplayStatus:
            # Simulate durable JSON round-trip (which strips exclude=True peer_edge!).
            dumped = envelope.model_dump(mode="json")
            assert "peer_edge" not in (dumped.get("msg_meta") or {})
            restored = MessageEnvelope.model_validate(dumped)
            if work_ledger_changes is not None and self._ledger is not None:
                self._ledger.apply_changes(work_ledger_changes, durable=True)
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
        deferred_inbox=_FakeDeferredInbox(
            admitted_b,
            ledger=WorkLedger(repository=tm_b.runtime_state_store, team_id=TEAM, owner_agent_id="worker_b"),
        ),
        stores=SimpleNamespace(schedule_store=None, conversation_store=None),
        logger=logging.getLogger("test.peer.worker_b"),
    )
    bridge_b = SimpleNamespace(
        team_id=TEAM,
        agent_id="worker_b",
        thread_store=thread_store_b,
        send_task_answer=AsyncMock(),
    )
    handler_b = AgentBridgeSetupAndEscalationHandler(
        SimpleNamespace(
            agent=agent_b,
            team_id=TEAM,
            agent_id="worker_b",
            is_lead=False,
            logger=agent_b.logger,
            team_custody_repo=_peer_custody_repo(root_id),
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
    bridge_a = SimpleNamespace(team_id=TEAM, agent_id="worker_a", thread_store=thread_store_a)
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


class _CaptureJS:
    def __init__(self) -> None:
        self.published: list[tuple[str, bytes, dict[str, str]]] = []

    async def publish(
        self,
        subject: str,
        payload: bytes,
        *,
        headers: dict[str, str] | None = None,
        timeout: float | None = None,
    ) -> Any:
        _ = timeout
        self.published.append((subject, bytes(payload), dict(headers or {})))
        return SimpleNamespace(stream="UA1_TEST", seq=len(self.published))


class _PeerTeamView:
    def __init__(self, roster: dict[str, str]) -> None:
        self._roster = {
            aid: SimpleNamespace(agent_id=aid, role=role)
            for aid, role in roster.items()
        }

    def roster_agent(self, agent_id: str) -> Any:
        return self._roster.get(agent_id)

    async def lookup_roster_agent(self, agent_id: str, *, refresh: bool = False) -> Any:
        _ = refresh
        return self._roster.get(agent_id)

    async def lookup_task(self, task_id: str, *, refresh: bool = False) -> Any:
        _ = (task_id, refresh)
        return None

    def snapshot(self) -> Any:
        return SimpleNamespace(roster=dict(self._roster))


def _make_real_peer_bridge(
    tmp_path: Path,
    *,
    db_name: str,
    agent_id: str,
    identity: Any,
    runtime_state_store: Any,
    team_view_reader: Any,
    task_info_lookup: Any = None,
    js: Optional[_CaptureJS] = None,
) -> tuple[Any, _CaptureJS]:
    from custom_agents.protocol1_work import AgentProtocol1WorkBridge
    from protocol1_durable.durable_outbox import Protocol1DurableOutbox
    from storage.protocol1_durable_repository import Protocol1DurableOutboxRepository
    from storage.protocol1_replay_ledger import Protocol1ReplayLedger

    settings = _sqlite_settings(tmp_path, db_name)
    capture = js or _CaptureJS()
    outbox = Protocol1DurableOutbox(
        repository=Protocol1DurableOutboxRepository(settings),
        js=capture,
        identity_provider=lambda: identity,
        owner_scope=f"agent:{TEAM}:{agent_id}",
        clock=lambda: NOW,
    )
    replay_ledger = Protocol1ReplayLedger(settings, receiver_scope=f"agent:{TEAM}:{agent_id}")
    bridge = AgentProtocol1WorkBridge(
        team_id=TEAM,
        agent_id=agent_id,
        agent_role="worker",
        outbox=outbox,
        replay_ledger=replay_ledger,
        identity_provider=lambda: identity,
        on_task_request=AsyncMock(return_value=ReplayStatus.NEW),
        on_task_answer=AsyncMock(return_value=ReplayStatus.NEW),
        on_task_result=AsyncMock(return_value=ReplayStatus.NEW),
        on_task_question=AsyncMock(return_value=ReplayStatus.NEW),
        on_task_stop=AsyncMock(return_value=ReplayStatus.NEW),
        on_task_steer=AsyncMock(return_value=ReplayStatus.NEW),
        runtime_state_store=runtime_state_store,
        team_view_reader=team_view_reader,
        task_info_lookup=task_info_lookup,
        owns_outbox_drainer=False,
        emit_claim_on_admit=False,
        clock=lambda: NOW,
    )
    return bridge, capture


def _count_ledger_rows_for_task(db_path: Path, *, table: str, task_id: str) -> int:
    import sqlite3

    with sqlite3.connect(str(db_path)) as conn:
        row = conn.execute(
            f"SELECT COUNT(*) FROM {table} WHERE task_id = ?",  # noqa: S608 - fixed table names in test
            (task_id,),
        ).fetchone()
    return int(row[0]) if row else 0


@pytest.mark.asyncio
async def test_real_universal_agent_peer_question_keeps_queue_intent_and_reply_intact(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Real UniversalAgent + real AgentProtocol1WorkBridge end-to-end sideways peer question/answer flow."""

    from unittest.mock import MagicMock, patch

    from custom_agents.context_engine.worker_handoff import assemble_worker_handoff_packet
    from custom_agents.delegation_runtime import resolve_request_intent_for_agent
    from custom_agents.protocol1_routing import TopologyEdgeNotAllowedError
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
    team_view = _PeerTeamView({"lead_1": "lead", "worker_a": "worker", "worker_b": "worker"})

    db_b_path = tmp_path / "real_worker_b.db"
    tm = TaskManager(db_path=str(db_b_path))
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
    # Seed an earlier answered non-peer question Q1 on sub_b so pq_real_1 becomes Q2 under sub_b.
    q1_row = ledger.allocate_label(
        task_id="sub_b",
        label_kind=LABEL_KIND_QUESTION,
        record_id="q_lead_prior",
        summary="Target Python version?",
        state="answered",
        metadata={"text": "Target Python version?", "answer_text": "Python 3.12"},
        durable=True,
    )
    assert q1_row.label == "Q1"

    # Build a REAL AgentProtocol1WorkBridge for worker_b with only JetStream publish captured.
    bridge_b, capture_b = _make_real_peer_bridge(
        tmp_path,
        db_name="bridge_b.db",
        agent_id="worker_b",
        identity=fx["w_b"],
        runtime_state_store=tm.runtime_state_store,
        team_view_reader=team_view,
        task_info_lookup=tm.get_task_info,
    )
    agent.protocol1.work_bridge = bridge_b
    admitted: list[MessageEnvelope] = []

    async def _round_trip_admit(
        envelope: MessageEnvelope,
        *,
        replay_admission: ReplayAdmission,
        work_ledger_changes: Optional[Any] = None,
    ) -> ReplayStatus:
        dumped = envelope.model_dump(mode="json")
        assert "peer_edge" not in (dumped.get("msg_meta") or {})
        if work_ledger_changes is not None:
            ledger.apply_changes(work_ledger_changes, durable=True)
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
            team_custody_repo=_peer_custody_repo(root_id),
            replay_ledger=SimpleNamespace(lookup=lambda _k: None, record_standalone=lambda _a: ReplayStatus.NEW),
            person_resolver=lambda _r: None,
            bridge=bridge_b,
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

    # Repeated delivery updates the single Q2 label cleanly without fake root intent or sub_a rows.
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        assert await handler.handle_task_question(decoded_q, signed_q, _replay("m_real_1_dup")) is ReplayStatus.NEW
    assert not any("peer_question_metadata_persist_failed" in r.message for r in caplog.records)
    assert ledger.get_task(root_id) is None
    assert _count_ledger_rows_for_task(db_b_path, table="agent_work_ledger_tasks", task_id="sub_a") == 0
    assert _count_ledger_rows_for_task(db_b_path, table="agent_work_ledger_labels", task_id="sub_a") == 0
    assert _count_ledger_rows_for_task(db_b_path, table="agent_work_ledger_waits", task_id="sub_a") == 0
    assert resolve_request_intent_for_agent(agent, parent_task_id="sub_b", root_task_id=root_id) == (
        1,
        "Fix the parser",
    )

    # Clear in-memory cache so _handle_task_query_message must restore verified peer_edge from durable storage.
    clear_trusted_peer_question_cache_for_agent(agent)

    # Replace ONLY the model invocation output inside real turn_executor while keeping real context assembly,
    # real execute_turn_decision outbox batch, real dispatch_agent_protocol1_outbound, and real bridge send_task_answer.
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

    # 2. Real AgentProtocol1WorkBridge passed Layer-2 send check and published a real signed task.answer frame.
    assert len(capture_b.published) == 1
    _pub_subject, pub_bytes, _pub_headers = capture_b.published[0]
    published_raw = json.loads(pub_bytes.decode("utf-8"))
    assert published_raw["kind"] == "task.answer"
    assert published_raw["body"]["question_id"] == "pq_real_1"
    assert published_raw["body"]["task_id"] == "sub_a"
    assert published_raw["body"]["text"] == "Use parser_v14.py"
    assert published_raw["body"]["peer_edge"] == {
        "root_task_id": root_id,
        "topology": "same_type_peers",
        "sender_agent_type": type_a,
        "target_agent_type": type_a,
    }

    # Only ONE label (Q2) exists for pq_real_1 under sub_b, marked answered; Q1 untouched; zero rows for sub_a.
    sub_b_q_labels = ledger.list_labels(task_id="sub_b", label_kind=LABEL_KIND_QUESTION)
    assert [row.label for row in sub_b_q_labels] == ["Q1", "Q2"]
    q2_label = ledger.get_label_by_record_id(
        label_kind=LABEL_KIND_QUESTION, record_id="pq_real_1", task_id="sub_b"
    )
    assert q2_label is not None
    assert q2_label.label == "Q2"
    assert q2_label.state == "answered"
    assert (q2_label.metadata or {}).get("answer_text") == "Use parser_v14.py"
    assert _count_ledger_rows_for_task(db_b_path, table="agent_work_ledger_tasks", task_id="sub_a") == 0
    assert _count_ledger_rows_for_task(db_b_path, table="agent_work_ledger_labels", task_id="sub_a") == 0
    assert _count_ledger_rows_for_task(db_b_path, table="agent_work_ledger_waits", task_id="sub_a") == 0

    # 3. Asker worker_a with a REAL AgentProtocol1WorkBridge verifies and admits the real published answer.
    tm_a = TaskManager(db_path=str(tmp_path / "real_worker_a.db"))
    tm_a.set_owner_identity("worker_a", "worker_a", TEAM, type_a)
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
                    conversation_id="conv_real_peer",
                    status="open",
                    created_at=now_iso,
                    updated_at=now_iso,
                ),
            )
        ),
    )
    peer_ledger_a = PeerExchangeLedger()
    tm_a.peer_exchange_ledger = peer_ledger_a
    tm_a.add_task(
        Task(
            task_id="sub_a",
            parent_task_id=root_id,
            task_type=MessageMetaType.REQUEST,
            problem_statement="Wire v14 parser",
            worker_handoff_packet=sub_b_pkt,
        ),
        MessageHeader(from_agent_id="lead_1", to_routing_path="worker_a"),
        sub_b_meta,
        owner_person_id="person_alice",
    )
    tm_a.add_task_query(
        "sub_a",
        TaskQuery(
            task_query_id="pq_real_1",
            query_type=MessageMetaType.REQUEST,
            parent_task_id="sub_a",
            message="Which parser handles v14?",
        ),
    )
    peer_ledger_a.record_question(
        root_task_id=root_id,
        question_id="pq_real_1",
        sender_agent_id="worker_a",
        sender_agent_type=type_a,
        target_agent_id="worker_b",
        target_agent_type=type_a,
        question_text="Which parser handles v14?",
        purpose="input",
        topology="same_type_peers",
    )
    bridge_a, _capture_a = _make_real_peer_bridge(
        tmp_path,
        db_name="bridge_a.db",
        agent_id="worker_a",
        identity=fx["w_a"],
        runtime_state_store=tm_a.runtime_state_store,
        team_view_reader=team_view,
        task_info_lookup=tm_a.get_task_info,
    )
    admitted_a: list[MessageEnvelope] = []

    class _SimpleInbox:
        async def admit_with_replay(
            self, envelope: MessageEnvelope, *, replay_admission: ReplayAdmission
        ) -> ReplayStatus:
            _ = replay_admission
            admitted_a.append(envelope)
            return ReplayStatus.NEW

    agent_a = SimpleNamespace(
        id="worker_a",
        team_id=TEAM,
        is_team_lead=False,
        named_agent_type=type_a,
        task_manager=tm_a,
        peer_exchange_ledger=peer_ledger_a,
        deferred_inbox=_SimpleInbox(),
        logger=logging.getLogger("test.real_peer.worker_a"),
    )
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
    verified_ans = verify_frame(
        pub_bytes,
        arrived_on=_pub_subject,
        receiver=Receiver(
            installation=INSTALLATION,
            runtime="worker-host-1",
            team=TEAM,
            target="agent",
            id="worker_a",
        ),
        trust=fx["trust"],
        replay=lambda _k: None,
        now=NOW,
    )
    decoded_ans = decode_task_answer_envelope(verified_ans, receiver_agent_id="worker_a")
    handler_a.validate_task_answer(verified_ans, decoded_ans)
    assert await handler_a.admit_answer(decoded_ans, _replay("m_real_ans_1", kind="task.answer")) is ReplayStatus.NEW
    assert len(admitted_a) == 1
    assert peer_ledger_a.has_entries(root_id)

    # 4. Outbound peer answer with a wrong root_task_id is refused by Layer-2 send check and publishes nothing.
    with pytest.raises(TopologyEdgeNotAllowedError):
        await bridge_b.send_task_answer(
            recipient_agent_id="worker_a",
            question_id="pq_wrong_root",
            task_id="sub_a",
            text="Should be refused",
            peer_edge={
                "root_task_id": "root_does_not_exist",
                "topology": "same_type_peers",
                "sender_agent_type": type_a,
                "target_agent_type": type_a,
            },
        )
    assert len(capture_b.published) == 1

    # 5. Nested child handoff packet built from worker_b's WorkLedger keeps Q1 (lead/person clarification)
    #    and excludes Q2 (colleague peer question answered by worker_b's own model).
    child_pkt = assemble_worker_handoff_packet(
        root_task_id=root_id,
        parent_task_id="sub_b",
        instructions="Run nested regression check",
        domain_profile="coding",
        resolved_intent_version=1,
        resolved_intent_text="Fix the parser",
        work_ledger=ledger,
        parent_handoff_packet=sub_b_pkt,
    )
    assert any("Target Python version?" in item and "Python 3.12" in item for item in child_pkt.resolved_clarifications)
    assert not any("Which parser handles v14?" in item or "Use parser_v14.py" in item for item in child_pkt.resolved_clarifications)

    # 6. Real TaskManager list & queue stayed clean: sub_a was never registered, sub_b stays ACCEPTED & queued,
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

    # 7. Intent stayed untouched: no fake 'Peer exchange scope' row and no false superseding_intent_note on sub_b.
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


@pytest.mark.asyncio
async def test_peer_question_reply_failures_isolate_waiting_worker_task(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Transient retry, exhausted retries, and wrong model output on a peer reply never alter a WAITING worker task."""

    from unittest.mock import MagicMock, patch

    from custom_agents.strands_agent import UniversalAgent
    from custom_agents.structured_llm_messages import ModelWorkerTurnDecision
    from custom_agents.task_message_runtime import _handle_task_query_message
    from custom_messages.enums import ProgressState
    from storage.work_ledger_sql import LABEL_KIND_QUESTION
    from strands.agent.agent_result import AgentResult

    fx = _build_peer_trust_fixture()
    type_a = fx["type_a"]
    root_id = "root_peer_fail_1"
    now_iso = format_timestamp(NOW)
    team_view = _PeerTeamView({"lead_1": "lead", "worker_a": "worker", "worker_b": "worker"})

    async def _make_waiting_worker(case_name: str, *, max_auto_attempts: int = 2) -> tuple[Any, TaskManager, WorkLedger, Any, _CaptureJS, Any, list[MessageEnvelope]]:
        sub_dir = tmp_path / case_name
        sub_dir.mkdir(parents=True, exist_ok=True)
        tm = TaskManager(db_path=str(sub_dir / "worker_b.db"))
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
                instance_root=str(sub_dir / "instance_b"),
                turn_action_outbox={
                    "max_auto_attempts": max_auto_attempts,
                    "initial_retry_delay_seconds": 60.0,
                    "max_retry_delay_seconds": 60.0,
                    "retry_jitter_ratio": 0.0,
                },
            )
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
                        conversation_id="conv_peer_fail",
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
            contract_summary="Intent: Fix parser | Assignment: Inspect parser branch",
        )
        tm.add_task(
            Task(
                task_id="sub_b",
                parent_task_id=root_id,
                task_type=MessageMetaType.REQUEST,
                problem_statement="Inspect parser branch",
                worker_handoff_packet=sub_b_pkt,
            ),
            MessageHeader(from_agent_id="lead_1", to_routing_path="worker_b"),
            MessageMeta(conversation_id="conv_peer_fail", requester_type=RequesterType.AGENT_REQUESTER),
            owner_person_id="person_alice",
        )
        # Dequeue sub_b and mark it WAITING (waiting for its lead's answer).
        assert tm.get_next_task_to_process() == "sub_b"
        tm.update_main_task_state("sub_b", ProgressState.WAITING, now_iso)
        assert tm.get_task_info("sub_b").state == ProgressState.WAITING
        assert tm.get_next_task_to_process() is None

        ledger = WorkLedger(repository=tm.runtime_state_store, team_id=TEAM, owner_agent_id="worker_b")
        ledger.register_task(
            task_id="sub_b",
            root_task_id=root_id,
            intent_version=1,
            intent_text="Fix parser",
            durable=True,
        )
        bridge, capture = _make_real_peer_bridge(
            sub_dir,
            db_name="bridge_b.db",
            agent_id="worker_b",
            identity=fx["w_b"],
            runtime_state_store=tm.runtime_state_store,
            team_view_reader=team_view,
            task_info_lookup=tm.get_task_info,
        )
        agent.protocol1.work_bridge = bridge
        admitted: list[MessageEnvelope] = []

        async def _round_trip_admit(
            envelope: MessageEnvelope,
            *,
            replay_admission: ReplayAdmission,
            work_ledger_changes: Optional[Any] = None,
        ) -> ReplayStatus:
            if work_ledger_changes is not None:
                ledger.apply_changes(work_ledger_changes, durable=True)
            admitted.append(MessageEnvelope.model_validate(envelope.model_dump(mode="json")))
            return ReplayStatus.NEW

        agent.deferred_inbox.admit_with_replay = _round_trip_admit  # type: ignore[method-assign]
        handler = AgentBridgeSetupAndEscalationHandler(
            SimpleNamespace(
                agent=agent,
                team_id=TEAM,
                agent_id="worker_b",
                is_lead=False,
                logger=agent.logger,
                team_custody_repo=_peer_custody_repo(root_id),
                replay_ledger=SimpleNamespace(lookup=lambda _k: None, record_standalone=lambda _a: ReplayStatus.NEW),
                person_resolver=lambda _r: None,
                bridge=bridge,
                resolve_team_lead_id=lambda: "lead_1",
            ),
            custody_coordinator=SimpleNamespace(has_pending_pre_adoption_takeover=lambda _tid: False),
            on_admitted=lambda: None,
        )
        return agent, tm, ledger, bridge, capture, handler, admitted

    def _assert_waiting_sub_b_untouched(tm: TaskManager) -> None:
        info = tm.get_task_info("sub_b")
        assert info is not None
        assert info.state == ProgressState.WAITING
        assert tm.get_next_task_to_process() is None
        assert tm.task_state.runtime_resume_directives.get("sub_b") is None

    # --- Case 1: One transient send failure, then automatic retry succeeds ---
    agent1, tm1, ledger1, bridge1, capture1, handler1, admitted1 = await _make_waiting_worker("transient_once")
    q1 = _sign_and_verify_frame(
        fx,
        identity=fx["w_a"],
        agent="worker_a",
        kind="task.question",
        target_agent="worker_b",
        body={
            "question_id": "pq_retry_1",
            "task_id": "sub_a",
            "sequence": 1,
            "text": "Which branch?",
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
    assert await handler1.handle_task_question(
        decode_agent_task_question(q1, receiver_agent_id="worker_b"),
        q1,
        _replay("m_fail_1"),
    ) is ReplayStatus.NEW

    real_send_1 = bridge1.send_task_answer
    send_attempts_1 = 0

    async def _fail_once_then_send(**kwargs: Any) -> Any:
        nonlocal send_attempts_1
        send_attempts_1 += 1
        if send_attempts_1 == 1:
            raise ConnectionError("transient transport error")
        return await real_send_1(**kwargs)

    bridge1.send_task_answer = _fail_once_then_send  # type: ignore[method-assign]

    async def _valid_reply_model(turn: Any) -> None:
        turn.result = AgentResult(
            stop_reason="end_turn",
            message={"role": "assistant", "content": [{"text": "Use v14"}]},
            metrics=MagicMock(),
            state={},
            structured_output=ModelWorkerTurnDecision.model_validate(
                {
                    "summary_for_history": "Answered peer question",
                    "actions": [
                        {
                            "action_type": "task_query",
                            "task_query": {"query_type": "response", "message": "Use v14"},
                        }
                    ],
                }
            ),
        )

    agent1.turn_executor._invoke_model = _valid_reply_model  # type: ignore[method-assign]
    await _handle_task_query_message(
        agent1, admitted1[0].msg_content, admitted1[0].msg_header, admitted1[0].msg_meta
    )
    assert send_attempts_1 == 1
    assert len(capture1.published) == 0
    _assert_waiting_sub_b_untouched(tm1)
    q1_lbl = ledger1.get_label_by_record_id(
        label_kind=LABEL_KIND_QUESTION, record_id="pq_retry_1", task_id="sub_b"
    )
    assert q1_lbl is not None and q1_lbl.state == "open"

    def _make_retries_due(agent_obj: Any, tm: TaskManager) -> None:
        for timer in list(agent_obj.pending_work.timers):
            timer.cancel()
        agent_obj.pending_work.timers.clear()
        future_now = datetime.now(timezone.utc) + timedelta(minutes=5)
        due_ts = (datetime.now(timezone.utc) - timedelta(seconds=1)).isoformat()
        for rec in tm.runtime_operations_coordinator.due_turn_action_retry_records(now=future_now):
            tm.runtime_operations_coordinator.mark_turn_action_record(
                rec.action_id,
                next_retry_at=due_ts,
            )

    # Drain automatic retry: reconstructs original peer TaskQuery(REQUEST) + peer_edge and publishes.
    _make_retries_due(agent1, tm1)
    assert await agent1.drain_due_turn_action_outbox() is True
    assert send_attempts_1 == 2
    assert len(capture1.published) == 1
    _assert_waiting_sub_b_untouched(tm1)
    q1_lbl_after = ledger1.get_label_by_record_id(
        label_kind=LABEL_KIND_QUESTION, record_id="pq_retry_1", task_id="sub_b"
    )
    assert q1_lbl_after is not None and q1_lbl_after.state == "answered"

    # --- Case 2: Every send fails -> retries exhaust, question closes with warning, sub_b stays WAITING ---
    agent2, tm2, ledger2, bridge2, capture2, handler2, admitted2 = await _make_waiting_worker(
        "always_fail", max_auto_attempts=2
    )
    q2 = _sign_and_verify_frame(
        fx,
        identity=fx["w_a"],
        agent="worker_a",
        kind="task.question",
        target_agent="worker_b",
        body={
            "question_id": "pq_exhaust_1",
            "task_id": "sub_a",
            "sequence": 1,
            "text": "Still failing?",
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
    assert await handler2.handle_task_question(
        decode_agent_task_question(q2, receiver_agent_id="worker_b"),
        q2,
        _replay("m_fail_2"),
    ) is ReplayStatus.NEW

    async def _always_fail_send(**kwargs: Any) -> Any:
        _ = kwargs
        raise ConnectionError("persistent transport outage")

    bridge2.send_task_answer = _always_fail_send  # type: ignore[method-assign]
    agent2.turn_executor._invoke_model = _valid_reply_model  # type: ignore[method-assign]

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        await _handle_task_query_message(
            agent2, admitted2[0].msg_content, admitted2[0].msg_header, admitted2[0].msg_meta
        )
        _assert_waiting_sub_b_untouched(tm2)
        _make_retries_due(agent2, tm2)
        assert await agent2.drain_due_turn_action_outbox() is True

    assert len(capture2.published) == 0
    _assert_waiting_sub_b_untouched(tm2)
    q2_lbl = ledger2.get_label_by_record_id(
        label_kind=LABEL_KIND_QUESTION, record_id="pq_exhaust_1", task_id="sub_b"
    )
    assert q2_lbl is not None and q2_lbl.state == "closed"
    assert any("event=peer_question_reply_failed_closed" in rec.message for rec in caplog.records)

    # --- Case 3: Wrong model output (TaskQuery REQUEST instead of RESPONSE) closes question, sub_b stays WAITING ---
    agent3, tm3, ledger3, _bridge3, capture3, handler3, admitted3 = await _make_waiting_worker("wrong_output")
    q3 = _sign_and_verify_frame(
        fx,
        identity=fx["w_a"],
        agent="worker_a",
        kind="task.question",
        target_agent="worker_b",
        body={
            "question_id": "pq_wrong_out_1",
            "task_id": "sub_a",
            "sequence": 1,
            "text": "Wrong model output test?",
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
    assert await handler3.handle_task_question(
        decode_agent_task_question(q3, receiver_agent_id="worker_b"),
        q3,
        _replay("m_fail_3"),
    ) is ReplayStatus.NEW

    async def _wrong_output_model(turn: Any) -> None:
        turn.result = AgentResult(
            stop_reason="end_turn",
            message={"role": "assistant", "content": [{"text": "Ask back"}]},
            metrics=MagicMock(),
            state={},
            structured_output=ModelWorkerTurnDecision.model_validate(
                {
                    "summary_for_history": "Wrongly emitted request",
                    "actions": [
                        {
                            "action_type": "task_query",
                            "task_query": {
                                "query_type": "request",
                                "message": "Can you clarify?",
                            },
                        }
                    ],
                }
            ),
        )

    agent3.turn_executor._invoke_model = _wrong_output_model  # type: ignore[method-assign]
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        await _handle_task_query_message(
            agent3, admitted3[0].msg_content, admitted3[0].msg_header, admitted3[0].msg_meta
        )
    assert len(capture3.published) == 0
    _assert_waiting_sub_b_untouched(tm3)
    q3_lbl = ledger3.get_label_by_record_id(
        label_kind=LABEL_KIND_QUESTION, record_id="pq_wrong_out_1", task_id="sub_b"
    )
    assert q3_lbl is not None and q3_lbl.state == "closed"
    assert any("event=peer_question_reply_failed_closed" in rec.message for rec in caplog.records)


@pytest.mark.asyncio
async def test_peer_question_turn_limits_and_failover_keep_waiting_task_untouched(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Overload, tool-call limit, and post-tool failover on a peer question never pause or requeue a WAITING task."""

    from unittest.mock import patch

    from access_catalog.tool_call_limits import ToolCallLimitExceeded
    from custom_agents.strands_agent import UniversalAgent
    from custom_agents.task_message_runtime import _handle_task_query_message
    from custom_messages.enums import ProgressState
    from storage.work_ledger_sql import LABEL_KIND_QUESTION

    fx = _build_peer_trust_fixture()
    type_a = fx["type_a"]
    root_id = "root_peer_limit_1"
    now_iso = format_timestamp(NOW)
    team_view = _PeerTeamView({"lead_1": "lead", "worker_a": "worker", "worker_b": "worker"})

    async def _setup_waiting_case(name: str, *, max_auto_attempts: int = 2) -> tuple[Any, TaskManager, WorkLedger, Any, _CaptureJS, Any]:
        sub_dir = tmp_path / name
        sub_dir.mkdir(parents=True, exist_ok=True)
        tm = TaskManager(db_path=str(sub_dir / "worker_b.db"))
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
                instance_root=str(sub_dir / "instance_b"),
                turn_action_outbox={
                    "max_auto_attempts": max_auto_attempts,
                    "initial_retry_delay_seconds": 60.0,
                    "max_retry_delay_seconds": 60.0,
                    "retry_jitter_ratio": 0.0,
                },
            )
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
                        conversation_id="conv_peer_limit",
                        status="open",
                        created_at=now_iso,
                        updated_at=now_iso,
                    ),
                )
            ),
        )
        tm.add_task(
            Task(
                task_id="sub_b",
                parent_task_id=root_id,
                task_type=MessageMetaType.REQUEST,
                problem_statement="Inspect parser branch",
                worker_handoff_packet=WorkerHandoffPacketV1(
                    root_task_id=root_id,
                    parent_task_id=root_id,
                    intent_version=1,
                    domain_profile="coding",
                    contract_summary="Intent: Fix parser | Assignment: Inspect parser branch",
                ),
            ),
            MessageHeader(from_agent_id="lead_1", to_routing_path="worker_b"),
            MessageMeta(conversation_id="conv_peer_limit", requester_type=RequesterType.AGENT_REQUESTER),
            owner_person_id="person_alice",
        )
        assert tm.get_next_task_to_process() == "sub_b"
        tm.update_main_task_state("sub_b", ProgressState.WAITING, now_iso)
        ledger = WorkLedger(repository=tm.runtime_state_store, team_id=TEAM, owner_agent_id="worker_b")
        ledger.register_task(
            task_id="sub_b",
            root_task_id=root_id,
            intent_version=1,
            intent_text="Fix parser",
            durable=True,
        )
        bridge, capture = _make_real_peer_bridge(
            sub_dir,
            db_name="bridge_b.db",
            agent_id="worker_b",
            identity=fx["w_b"],
            runtime_state_store=tm.runtime_state_store,
            team_view_reader=team_view,
            task_info_lookup=tm.get_task_info,
        )
        agent.protocol1.work_bridge = bridge
        handler = AgentBridgeSetupAndEscalationHandler(
            SimpleNamespace(
                agent=agent,
                team_id=TEAM,
                agent_id="worker_b",
                is_lead=False,
                logger=agent.logger,
                team_custody_repo=_peer_custody_repo(root_id),
                replay_ledger=SimpleNamespace(lookup=lambda _k: None, record_standalone=lambda _a: ReplayStatus.NEW),
                person_resolver=lambda _r: None,
                bridge=bridge,
                resolve_team_lead_id=lambda: "lead_1",
            ),
            custody_coordinator=SimpleNamespace(has_pending_pre_adoption_takeover=lambda _tid: False),
            on_admitted=lambda: None,
        )
        return agent, tm, ledger, bridge, capture, handler

    def _assert_waiting_and_no_lead_message(tm: TaskManager, capture: _CaptureJS) -> None:
        info = tm.get_task_info("sub_b")
        assert info is not None
        assert info.state == ProgressState.WAITING
        assert tm.get_next_task_to_process() is None
        assert tm.task_state.runtime_resume_directives.get("sub_b") is None
        assert capture.published == []

    def _cancel_timers(agent_obj: Any) -> None:
        for timer in list(agent_obj.pending_work.timers):
            timer.cancel()
        agent_obj.pending_work.timers.clear()

    # 1. 429 overload during peer question never pauses sub_b or messages lead_1.
    agent_ov, tm_ov, ledger_ov, _bridge_ov, capture_ov, handler_ov = await _setup_waiting_case(
        "overload", max_auto_attempts=2
    )
    q_ov = _sign_and_verify_frame(
        fx,
        identity=fx["w_a"],
        agent="worker_a",
        kind="task.question",
        target_agent="worker_b",
        body={
            "question_id": "pq_overload_1",
            "task_id": "sub_a",
            "sequence": 1,
            "text": "Overload check?",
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
    assert await handler_ov.handle_task_question(
        decode_agent_task_question(q_ov, receiver_agent_id="worker_b"),
        q_ov,
        _replay("m_ov_1"),
    ) is ReplayStatus.NEW
    assert len(agent_ov.deferred_inbox) == 1

    async def _raise_429(turn: Any) -> None:
        _ = turn
        raise RuntimeError("429 Too Many Requests: provider overloaded")

    agent_ov.turn_executor._invoke_model = _raise_429  # type: ignore[method-assign]
    async def _dispatch_ov(env: MessageEnvelope) -> None:
        await _handle_task_query_message(agent_ov, env.msg_content, env.msg_header, env.msg_meta)

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        # Attempt 1: retained in real deferred inbox, sub_b stays WAITING, nothing sent to lead_1.
        await agent_ov.deferred_inbox.drain(dispatch=_dispatch_ov, available=lambda: True)
        _cancel_timers(agent_ov)
        assert len(agent_ov.deferred_inbox) == 1
        _assert_waiting_and_no_lead_message(tm_ov, capture_ov)
        ov_lbl = ledger_ov.get_label_by_record_id(
            label_kind=LABEL_KIND_QUESTION, record_id="pq_overload_1", task_id="sub_b"
        )
        assert ov_lbl is not None and ov_lbl.state == "open"
        assert (ov_lbl.metadata or {}).get("turn_retry_attempts") == 1

        # Early wake before next_turn_retry_at does NOT burn attempt 2 or close the question.
        await agent_ov.deferred_inbox.drain(dispatch=_dispatch_ov, available=lambda: True)
        _cancel_timers(agent_ov)
        assert len(agent_ov.deferred_inbox) == 1
        _assert_waiting_and_no_lead_message(tm_ov, capture_ov)
        ov_lbl_early = ledger_ov.get_label_by_record_id(
            label_kind=LABEL_KIND_QUESTION, record_id="pq_overload_1", task_id="sub_b"
        )
        assert ov_lbl_early is not None and ov_lbl_early.state == "open"
        assert (ov_lbl_early.metadata or {}).get("turn_retry_attempts") == 1

        # Once next_turn_retry_at is due, Attempt 2 exhausts retries, closes label with warning, and leaves sub_b WAITING.
        clear_trusted_peer_question_cache_for_agent(agent_ov)
        ledger_ov.update_label_state(
            label_kind=LABEL_KIND_QUESTION,
            record_id="pq_overload_1",
            task_id="sub_b",
            state="open",
            metadata_patch={
                "next_turn_retry_at": (datetime.now(timezone.utc) - timedelta(seconds=1)).isoformat()
            },
            durable=True,
        )
        await agent_ov.deferred_inbox.drain(dispatch=_dispatch_ov, available=lambda: True)
        _cancel_timers(agent_ov)
        assert len(agent_ov.deferred_inbox) == 0
        _assert_waiting_and_no_lead_message(tm_ov, capture_ov)
        ov_lbl_closed = ledger_ov.get_label_by_record_id(
            label_kind=LABEL_KIND_QUESTION, record_id="pq_overload_1", task_id="sub_b"
        )
        assert ov_lbl_closed is not None and ov_lbl_closed.state == "closed"
        assert any("event=peer_question_turn_failed_closed" in rec.message for rec in caplog.records)

    # 2. ToolCallLimitExceeded during peer question closes label without pausing sub_b or messaging lead_1.
    agent_tc, tm_tc, ledger_tc, _bridge_tc, capture_tc, handler_tc = await _setup_waiting_case("tool_limit")
    q_tc = _sign_and_verify_frame(
        fx,
        identity=fx["w_a"],
        agent="worker_a",
        kind="task.question",
        target_agent="worker_b",
        body={
            "question_id": "pq_tool_limit_1",
            "task_id": "sub_a",
            "sequence": 1,
            "text": "Tool limit check?",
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
    assert await handler_tc.handle_task_question(
        decode_agent_task_question(q_tc, receiver_agent_id="worker_b"),
        q_tc,
        _replay("m_tc_1"),
    ) is ReplayStatus.NEW

    async def _raise_tool_limit(turn: Any) -> None:
        _ = turn
        raise ToolCallLimitExceeded(
            max_tool_calls=5,
            observed_tool_calls=6,
            tool_sequence=["shell"],
            last_attempted_tool="shell",
        )

    agent_tc.turn_executor._invoke_model = _raise_tool_limit  # type: ignore[method-assign]
    async def _dispatch_tc(env: MessageEnvelope) -> None:
        await _handle_task_query_message(agent_tc, env.msg_content, env.msg_header, env.msg_meta)

    await agent_tc.deferred_inbox.drain(dispatch=_dispatch_tc, available=lambda: True)
    _cancel_timers(agent_tc)
    assert len(agent_tc.deferred_inbox) == 0
    _assert_waiting_and_no_lead_message(tm_tc, capture_tc)
    tc_lbl = ledger_tc.get_label_by_record_id(
        label_kind=LABEL_KIND_QUESTION, record_id="pq_tool_limit_1", task_id="sub_b"
    )
    assert tc_lbl is not None and tc_lbl.state == "closed"

    # 3. Provider failover after tool use (retry_inline=False) never requeues sub_b or sets a resume directive.
    agent_fo, tm_fo, _ledger_fo, _bridge_fo, capture_fo, _handler_fo = await _setup_waiting_case("failover")
    fake_outcome = SimpleNamespace(
        retry_inline=False,
        from_candidate=SimpleNamespace(key="primary", provider="openai", model_id="m1"),
        to_candidate=SimpleNamespace(key="fallback", provider="anthropic", model_id="m2"),
        selection_reason="provider_overload",
        reason="provider_overload",
        notice="Switched to fallback model",
    )
    from dataclasses import replace as dc_replace

    agent_fo.turn_executor.effects = dc_replace(
        agent_fo.turn_executor.effects,
        handle_provider_failure=AsyncMock(return_value=fake_outcome),
    )
    peer_query = TaskQuery(
        task_query_id="pq_failover_1",
        query_type=MessageMetaType.REQUEST,
        parent_task_id="sub_a",
        message="Failover check?",
    )
    peer_meta = MessageMeta(
        requester_type=RequesterType.AGENT_REQUESTER,
        peer_edge={
            "root_task_id": root_id,
            "topology": "same_type_peers",
            "sender_agent_type": type_a,
            "target_agent_type": type_a,
            "answering_peer_question": True,
        },
    )
    retried_inline = await agent_fo.turn_executor._recover_after_provider_failure(
        error=RuntimeError("429 overloaded after tool use"),
        task_id="sub_b",
        tool_calls_started=True,
        msg_content=peer_query,
        msg_header=MessageHeader(from_agent_id="worker_a", to_routing_path="worker_b"),
        msg_meta=peer_meta,
        tool_call_limit_handler=None,
        turn_state=None,
    )
    assert retried_inline is False
    _assert_waiting_and_no_lead_message(tm_fo, capture_fo)


@pytest.mark.asyncio
async def test_peer_question_deferred_inbox_retains_transient_outage_and_stop(
    tmp_path: Path,
) -> None:
    """Real deferred inbox retains a peer question across a transient model outage or stop and publishes once healthy."""

    from unittest.mock import MagicMock, patch

    from custom_agents.strands_agent import UniversalAgent
    from custom_agents.structured_llm_messages import ModelWorkerTurnDecision
    from custom_agents.task_message_runtime import _handle_task_query_message
    from custom_messages.enums import ProgressState
    from storage.work_ledger_sql import LABEL_KIND_QUESTION
    from strands.agent.agent_result import AgentResult
    from ua_kernel.task_errors import AgentStopping

    fx = _build_peer_trust_fixture()
    type_a = fx["type_a"]
    root_id = "root_peer_inbox_1"
    now_iso = format_timestamp(NOW)
    team_view = _PeerTeamView({"lead_1": "lead", "worker_a": "worker", "worker_b": "worker"})

    async def _build_agent(case_name: str) -> tuple[Any, TaskManager, WorkLedger, _CaptureJS, Any]:
        sub_dir = tmp_path / case_name
        sub_dir.mkdir(parents=True, exist_ok=True)
        tm = TaskManager(db_path=str(sub_dir / "worker_b.db"))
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
                instance_root=str(sub_dir / "instance_b"),
                turn_action_outbox={
                    "max_auto_attempts": 3,
                    "initial_retry_delay_seconds": 60.0,
                    "max_retry_delay_seconds": 60.0,
                    "retry_jitter_ratio": 0.0,
                },
            )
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
                        conversation_id="conv_peer_inbox",
                        status="open",
                        created_at=now_iso,
                        updated_at=now_iso,
                    ),
                )
            ),
        )
        tm.add_task(
            Task(
                task_id="sub_b",
                parent_task_id=root_id,
                task_type=MessageMetaType.REQUEST,
                problem_statement="Inspect parser branch",
                worker_handoff_packet=WorkerHandoffPacketV1(
                    root_task_id=root_id,
                    parent_task_id=root_id,
                    intent_version=1,
                    domain_profile="coding",
                    contract_summary="Intent: Fix parser | Assignment: Inspect parser branch",
                ),
            ),
            MessageHeader(from_agent_id="lead_1", to_routing_path="worker_b"),
            MessageMeta(conversation_id="conv_peer_inbox", requester_type=RequesterType.AGENT_REQUESTER),
            owner_person_id="person_alice",
        )
        assert tm.get_next_task_to_process() == "sub_b"
        tm.update_main_task_state("sub_b", ProgressState.WAITING, now_iso)
        ledger = WorkLedger(repository=tm.runtime_state_store, team_id=TEAM, owner_agent_id="worker_b")
        ledger.register_task(
            task_id="sub_b",
            root_task_id=root_id,
            intent_version=1,
            intent_text="Fix parser",
            durable=True,
        )
        bridge, capture = _make_real_peer_bridge(
            sub_dir,
            db_name="bridge_b.db",
            agent_id="worker_b",
            identity=fx["w_b"],
            runtime_state_store=tm.runtime_state_store,
            team_view_reader=team_view,
            task_info_lookup=tm.get_task_info,
        )
        agent.protocol1.work_bridge = bridge
        handler = AgentBridgeSetupAndEscalationHandler(
            SimpleNamespace(
                agent=agent,
                team_id=TEAM,
                agent_id="worker_b",
                is_lead=False,
                logger=agent.logger,
                team_custody_repo=_peer_custody_repo(root_id),
                replay_ledger=SimpleNamespace(lookup=lambda _k: None, record_standalone=lambda _a: ReplayStatus.NEW),
                person_resolver=lambda _r: None,
                bridge=bridge,
                resolve_team_lead_id=lambda: "lead_1",
            ),
            custody_coordinator=SimpleNamespace(has_pending_pre_adoption_takeover=lambda _tid: False),
            on_admitted=lambda: None,
        )
        return agent, tm, ledger, capture, handler

    # 1. One transient connection outage followed by a healthy model publishes the peer answer.
    agent1, tm1, ledger1, capture1, handler1 = await _build_agent("outage_then_ok")
    q1 = _sign_and_verify_frame(
        fx,
        identity=fx["w_a"],
        agent="worker_a",
        kind="task.question",
        target_agent="worker_b",
        body={
            "question_id": "pq_outage_1",
            "task_id": "sub_a",
            "sequence": 1,
            "text": "Which parser?",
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
    assert await handler1.handle_task_question(
        decode_agent_task_question(q1, receiver_agent_id="worker_b"),
        q1,
        _replay("m_outage_1"),
    ) is ReplayStatus.NEW
    assert len(agent1.deferred_inbox) == 1

    calls = 0

    async def _outage_then_answer(turn: Any) -> None:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise ConnectionError("connection reset by peer")
        turn.result = AgentResult(
            stop_reason="end_turn",
            message={"role": "assistant", "content": [{"text": "Use parser_v14.py"}]},
            metrics=MagicMock(),
            state={},
            structured_output=ModelWorkerTurnDecision.model_validate(
                {
                    "summary_for_history": "Answered colleague after transient outage",
                    "actions": [
                        {
                            "action_type": "task_query",
                            "task_query": {"query_type": "response", "message": "Use parser_v14.py"},
                        }
                    ],
                }
            ),
        )

    agent1.turn_executor._invoke_model = _outage_then_answer  # type: ignore[method-assign]
    async def _dispatch1(env: MessageEnvelope) -> None:
        await _handle_task_query_message(agent1, env.msg_content, env.msg_header, env.msg_meta)

    # Pass 1: connection error retains message in real deferred inbox, label stays open.
    await agent1.deferred_inbox.drain(dispatch=_dispatch1, available=lambda: True)
    for timer in list(agent1.pending_work.timers):
        timer.cancel()
    agent1.pending_work.timers.clear()
    assert calls == 1
    assert len(agent1.deferred_inbox) == 1
    assert capture1.published == []
    assert tm1.get_task_info("sub_b").state == ProgressState.WAITING
    lbl1 = ledger1.get_label_by_record_id(
        label_kind=LABEL_KIND_QUESTION, record_id="pq_outage_1", task_id="sub_b"
    )
    assert lbl1 is not None and lbl1.state == "open"

    # Pass 1b (early wake before next_turn_retry_at): skips model call and retains envelope.
    await agent1.deferred_inbox.drain(dispatch=_dispatch1, available=lambda: True)
    for timer in list(agent1.pending_work.timers):
        timer.cancel()
    agent1.pending_work.timers.clear()
    agent1.pending_work.peer_retry = None
    assert calls == 1
    assert len(agent1.deferred_inbox) == 1

    # Advance next_turn_retry_at to the past so the retry deadline is due.
    ledger1.update_label_state(
        label_kind=LABEL_KIND_QUESTION,
        record_id="pq_outage_1",
        task_id="sub_b",
        state="open",
        metadata_patch={"next_turn_retry_at": (datetime.now(timezone.utc) - timedelta(seconds=1)).isoformat()},
        durable=True,
    )
    clear_trusted_peer_question_cache_for_agent(agent1)

    # Pass 2: once retry deadline is due, model succeeds, publishes real task.answer, drains inbox, marks label answered.
    await agent1.deferred_inbox.drain(dispatch=_dispatch1, available=lambda: True)
    assert calls == 2
    assert len(agent1.deferred_inbox) == 0
    assert len(capture1.published) == 1
    raw_ans = json.loads(capture1.published[0][1].decode("utf-8"))
    assert raw_ans["kind"] == "task.answer"
    assert raw_ans["body"]["question_id"] == "pq_outage_1"
    assert raw_ans["body"]["text"] == "Use parser_v14.py"
    assert tm1.get_task_info("sub_b").state == ProgressState.WAITING
    lbl1_after = ledger1.get_label_by_record_id(
        label_kind=LABEL_KIND_QUESTION, record_id="pq_outage_1", task_id="sub_b"
    )
    assert lbl1_after is not None and lbl1_after.state == "answered"

    # 2. AgentStopping leaves the peer question stored in the real deferred inbox and label open.
    agent2, tm2, ledger2, capture2, handler2 = await _build_agent("agent_stopping")
    q2 = _sign_and_verify_frame(
        fx,
        identity=fx["w_a"],
        agent="worker_a",
        kind="task.question",
        target_agent="worker_b",
        body={
            "question_id": "pq_stop_1",
            "task_id": "sub_a",
            "sequence": 1,
            "text": "Still open on stop?",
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
    assert await handler2.handle_task_question(
        decode_agent_task_question(q2, receiver_agent_id="worker_b"),
        q2,
        _replay("m_stop_1"),
    ) is ReplayStatus.NEW
    assert len(agent2.deferred_inbox) == 1

    async def _raise_stopping(turn: Any) -> None:
        _ = turn
        raise AgentStopping("worker shutting down")

    agent2.turn_executor._invoke_model = _raise_stopping  # type: ignore[method-assign]
    async def _dispatch2(env: MessageEnvelope) -> None:
        await _handle_task_query_message(agent2, env.msg_content, env.msg_header, env.msg_meta)

    await agent2.deferred_inbox.drain(dispatch=_dispatch2, available=lambda: True)
    assert len(agent2.deferred_inbox) == 1
    assert capture2.published == []
    assert tm2.get_task_info("sub_b").state == ProgressState.WAITING
    lbl2 = ledger2.get_label_by_record_id(
        label_kind=LABEL_KIND_QUESTION, record_id="pq_stop_1", task_id="sub_b"
    )
    assert lbl2 is not None and lbl2.state == "open"


@pytest.mark.asyncio
async def test_peer_question_default_outbox_uses_15s_backoff_and_survives_one_minute_outage(
    tmp_path: Path,
) -> None:
    """With shipped default turn_action_outbox settings, peer retries use 15s->30s->60s and stay open past 1 minute."""

    from unittest.mock import patch

    from custom_agents.protocol1_delegation import record_trusted_peer_question_retry_attempt
    from custom_agents.strands_agent import UniversalAgent
    from custom_agents.task_message_runtime import _handle_task_query_message
    from custom_messages.enums import ProgressState
    from storage.work_ledger_sql import LABEL_KIND_QUESTION

    fx = _build_peer_trust_fixture()
    type_a = fx["type_a"]
    root_id = "root_peer_default_backoff"
    now_iso = format_timestamp(NOW)
    team_view = _PeerTeamView({"lead_1": "lead", "worker_a": "worker", "worker_b": "worker"})

    tm = TaskManager(db_path=str(tmp_path / "default_backoff_worker_b.db"))
    with (
        patch("custom_agents.strands_agent.Agent"),
        patch(
            "custom_agents.strands_agent.UniversalAgent.configure_model",
            return_value=_approx_model(),
        ),
    ):
        # Deliberately pass NO custom turn_action_outbox so shipped AGENT_DEFAULTS (2s outbox) are active.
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
    assert agent.turn_action_outbox["initial_retry_delay_seconds"] == 2.0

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
                    conversation_id="conv_default_backoff",
                    status="open",
                    created_at=now_iso,
                    updated_at=now_iso,
                ),
            )
        ),
    )
    tm.add_task(
        Task(
            task_id="sub_b",
            parent_task_id=root_id,
            task_type=MessageMetaType.REQUEST,
            problem_statement="Inspect parser branch",
            worker_handoff_packet=WorkerHandoffPacketV1(
                root_task_id=root_id,
                parent_task_id=root_id,
                intent_version=1,
                domain_profile="coding",
                contract_summary="Intent: Fix parser | Assignment: Inspect parser branch",
            ),
        ),
        MessageHeader(from_agent_id="lead_1", to_routing_path="worker_b"),
        MessageMeta(conversation_id="conv_default_backoff", requester_type=RequesterType.AGENT_REQUESTER),
        owner_person_id="person_alice",
    )
    assert tm.get_next_task_to_process() == "sub_b"
    tm.update_main_task_state("sub_b", ProgressState.WAITING, now_iso)

    ledger = WorkLedger(repository=tm.runtime_state_store, team_id=TEAM, owner_agent_id="worker_b")
    ledger.register_task(
        task_id="sub_b",
        root_task_id=root_id,
        intent_version=1,
        intent_text="Fix parser",
        durable=True,
    )
    bridge, capture = _make_real_peer_bridge(
        tmp_path,
        db_name="bridge_default_backoff.db",
        agent_id="worker_b",
        identity=fx["w_b"],
        runtime_state_store=tm.runtime_state_store,
        team_view_reader=team_view,
        task_info_lookup=tm.get_task_info,
    )
    agent.protocol1.work_bridge = bridge
    handler = AgentBridgeSetupAndEscalationHandler(
        SimpleNamespace(
            agent=agent,
            team_id=TEAM,
            agent_id="worker_b",
            is_lead=False,
            logger=agent.logger,
            team_custody_repo=_peer_custody_repo(root_id),
            replay_ledger=SimpleNamespace(lookup=lambda _k: None, record_standalone=lambda _a: ReplayStatus.NEW),
            person_resolver=lambda _r: None,
            bridge=bridge,
            resolve_team_lead_id=lambda: "lead_1",
        ),
        custody_coordinator=SimpleNamespace(has_pending_pre_adoption_takeover=lambda _tid: False),
        on_admitted=lambda: None,
    )

    q = _sign_and_verify_frame(
        fx,
        identity=fx["w_a"],
        agent="worker_a",
        kind="task.question",
        target_agent="worker_b",
        body={
            "question_id": "pq_default_backoff_1",
            "task_id": "sub_a",
            "sequence": 1,
            "text": "Survive a 1-minute rate limit?",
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
    assert await handler.handle_task_question(
        decode_agent_task_question(q, receiver_agent_id="worker_b"),
        q,
        _replay("m_default_backoff_1"),
    ) is ReplayStatus.NEW

    async def _raise_rate_limit(turn: Any) -> None:
        _ = turn
        raise RuntimeError("429 Too Many Requests: rate limit")

    agent.turn_executor._invoke_model = _raise_rate_limit  # type: ignore[method-assign]

    async def _dispatch(env: MessageEnvelope) -> None:
        await _handle_task_query_message(agent, env.msg_content, env.msg_header, env.msg_meta)

    t0 = datetime.now(timezone.utc)
    await agent.deferred_inbox.drain(dispatch=_dispatch, available=lambda: True)
    for timer in list(agent.pending_work.timers):
        timer.cancel()
    agent.pending_work.timers.clear()

    lbl_1 = ledger.get_label_by_record_id(
        label_kind=LABEL_KIND_QUESTION, record_id="pq_default_backoff_1", task_id="sub_b"
    )
    assert lbl_1 is not None and lbl_1.state == "open"
    meta_1 = lbl_1.metadata or {}
    assert meta_1.get("turn_retry_attempts") == 1
    first_due = datetime.fromisoformat(str(meta_1["next_turn_retry_at"]))
    delta_first = (first_due - t0).total_seconds()
    assert 13.0 <= delta_first <= 18.0, f"Expected ~15s initial peer retry wait, got {delta_first:.2f}s"

    # Simulate failures across 1 full minute (t+16s attempt 2 -> +30s; t+47s attempt 3 -> +60s -> due at t+107s).
    # At t+61s (over one minute of outage), the question is STILL open and retained!
    attempts_2, retry_2, delay_2 = record_trusted_peer_question_retry_attempt(
        agent,
        question_id="pq_default_backoff_1",
        max_attempts=4,
        retry_delay_seconds=30.0,
        error="429",
        now=t0 + timedelta(seconds=16),
    )
    assert (attempts_2, retry_2, delay_2) == (2, True, 30.0)

    attempts_3, retry_3, delay_3 = record_trusted_peer_question_retry_attempt(
        agent,
        question_id="pq_default_backoff_1",
        max_attempts=4,
        retry_delay_seconds=60.0,
        error="429",
        now=t0 + timedelta(seconds=47),
    )
    assert (attempts_3, retry_3, delay_3) == (3, True, 60.0)

    # At 61 seconds into the outage, still within backoff window -> not closed, attempt count stays 3.
    attempts_61, retry_61, rem_61 = record_trusted_peer_question_retry_attempt(
        agent,
        question_id="pq_default_backoff_1",
        max_attempts=4,
        retry_delay_seconds=60.0,
        error="429",
        now=t0 + timedelta(seconds=61),
    )
    assert attempts_61 == 3
    assert retry_61 is True
    assert rem_61 > 40.0
    lbl_61 = ledger.get_label_by_record_id(
        label_kind=LABEL_KIND_QUESTION, record_id="pq_default_backoff_1", task_id="sub_b"
    )
    assert lbl_61 is not None and lbl_61.state == "open"
    assert len(agent.deferred_inbox) == 1
    assert capture.published == []


@pytest.mark.asyncio
async def test_peer_question_turn_preserves_start_notes_tool_limit_and_queued_guidance(
    tmp_path: Path,
) -> None:
    """Peer-answer turns never consume or inject local TurnStartNotes, tool limits, steering, or pending guidance."""

    from unittest.mock import MagicMock, patch

    from custom_agents.strands_agent import UniversalAgent
    from custom_agents.structured_llm_messages import ModelWorkerTurnDecision
    from custom_agents.task_message_runtime import _handle_task_query_message
    from custom_agents.task_steering_runtime import RuntimeSteeringPlugin
    from custom_messages.contracts.task_v1 import TaskSteering
    from custom_messages.enums import ProgressState, TaskSteeringType
    from strands.agent.agent_result import AgentResult

    fx = _build_peer_trust_fixture()
    type_a = fx["type_a"]
    root_id = "root_peer_preserve_notes"
    now_iso = format_timestamp(NOW)
    team_view = _PeerTeamView({"lead_1": "lead", "worker_a": "worker", "worker_b": "worker"})

    tm = TaskManager(db_path=str(tmp_path / "worker_notes.db"))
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
            instance_root=str(tmp_path / "instance_notes"),
        )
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
                    conversation_id="conv_preserve_notes",
                    status="open",
                    created_at=now_iso,
                    updated_at=now_iso,
                ),
            )
        ),
    )
    tm.add_task(
        Task(
            task_id="sub_b",
            parent_task_id=root_id,
            task_type=MessageMetaType.REQUEST,
            problem_statement="Inspect parser branch",
            worker_handoff_packet=WorkerHandoffPacketV1(
                root_task_id=root_id,
                parent_task_id=root_id,
                intent_version=1,
                domain_profile="coding",
                contract_summary="Intent: Fix parser | Assignment: Inspect parser branch",
            ),
        ),
        MessageHeader(from_agent_id="lead_1", to_routing_path="worker_b"),
        MessageMeta(conversation_id="conv_preserve_notes", requester_type=RequesterType.AGENT_REQUESTER),
        owner_person_id="person_alice",
    )
    assert tm.get_next_task_to_process() == "sub_b"
    tm.update_main_task_state("sub_b", ProgressState.WAITING, now_iso)

    # Seed all local-task turn-start state on sub_b:
    # 1) TurnStartNotes: runtime_resume_directive + partial_tool_call_limit
    tm.append_runtime_resume_directive("sub_b", "LOCAL_RESUME_DIRECTIVE_SECRET")
    tm.record_partial_tool_call_limit("sub_b", 2)
    # 2) Pending proactive steering guidance
    pending_steer = TaskSteering(
        steering_id="steer_local_1",
        steering_type=TaskSteeringType.PROACTIVE_GUIDANCE,
        target_task_id="sub_b",
        guidance_text="LOCAL_PROACTIVE_GUIDANCE_SECRET",
    )
    agent.turn_execution.pending_proactive_task_steering["sub_b"] = [pending_steer]
    # 3) Local steering hold timeout + lead/worker intent context hooks
    from dataclasses import replace as _dc_replace

    agent.turn_executor.effects = _dc_replace(
        agent.turn_executor.effects,
        is_steering_hold_timed_out_locally=lambda _tid: True,
        build_lead_steering_context=AsyncMock(return_value="LOCAL_LEAD_STEERING_SECRET"),
        build_worker_intent_context=AsyncMock(return_value="LOCAL_WORKER_INTENT_SECRET"),
    )

    bridge, capture = _make_real_peer_bridge(
        tmp_path,
        db_name="bridge_notes.db",
        agent_id="worker_b",
        identity=fx["w_b"],
        runtime_state_store=tm.runtime_state_store,
        team_view_reader=team_view,
        task_info_lookup=tm.get_task_info,
    )
    agent.protocol1.work_bridge = bridge
    handler = AgentBridgeSetupAndEscalationHandler(
        SimpleNamespace(
            agent=agent,
            team_id=TEAM,
            agent_id="worker_b",
            is_lead=False,
            logger=agent.logger,
            team_custody_repo=_peer_custody_repo(root_id),
            replay_ledger=SimpleNamespace(lookup=lambda _k: None, record_standalone=lambda _a: ReplayStatus.NEW),
            person_resolver=lambda _r: None,
            bridge=bridge,
            resolve_team_lead_id=lambda: "lead_1",
        ),
        custody_coordinator=SimpleNamespace(has_pending_pre_adoption_takeover=lambda _tid: False),
        on_admitted=lambda: None,
    )

    q = _sign_and_verify_frame(
        fx,
        identity=fx["w_a"],
        agent="worker_a",
        kind="task.question",
        target_agent="worker_b",
        body={
            "question_id": "pq_preserve_1",
            "task_id": "sub_a",
            "sequence": 1,
            "text": "Which parser module?",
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
    assert await handler.handle_task_question(
        decode_agent_task_question(q, receiver_agent_id="worker_b"),
        q,
        _replay("m_preserve_1"),
    ) is ReplayStatus.NEW

    steering_plugin = RuntimeSteeringPlugin(agent)
    captured_prompts: list[str] = []
    tool_cancelled: list[Any] = []

    async def _invoke_peer_with_tool_hook(turn: Any) -> None:
        captured_prompts.append(turn.full_prompt)
        # Exercise RuntimeSteeringPlugin.before_tool_call during the peer turn to prove it does
        # not cancel the tool or consume sub_b's queued proactive guidance.
        fake_event = SimpleNamespace(
            tool_use={"name": "read_file", "toolUseId": "tu_peer_1"},
            cancel_tool=None,
        )
        await steering_plugin.before_tool_call(fake_event)
        tool_cancelled.append(fake_event.cancel_tool)
        # Also exercise late-guidance check directly.
        assert await agent.turn_executor._reinvoke_for_late_guidance(turn) is False
        turn.result = AgentResult(
            stop_reason="end_turn",
            message={"role": "assistant", "content": [{"text": "parser_v14.py"}]},
            metrics=MagicMock(),
            state={},
            structured_output=ModelWorkerTurnDecision.model_validate(
                {
                    "summary_for_history": "Answered colleague",
                    "actions": [
                        {
                            "action_type": "task_query",
                            "task_query": {"query_type": "response", "message": "parser_v14.py"},
                        }
                    ],
                }
            ),
        )

    agent.turn_executor._invoke_model = _invoke_peer_with_tool_hook  # type: ignore[method-assign]
    env = agent.deferred_inbox.messages[0]
    await _handle_task_query_message(agent, env.msg_content, env.msg_header, env.msg_meta)

    assert len(capture.published) == 1
    assert len(captured_prompts) == 1
    peer_prompt = captured_prompts[0]
    assert "LOCAL_RESUME_DIRECTIVE_SECRET" not in peer_prompt
    assert "LOCAL_PROACTIVE_GUIDANCE_SECRET" not in peer_prompt
    assert "LOCAL_LEAD_STEERING_SECRET" not in peer_prompt
    assert "LOCAL_WORKER_INTENT_SECRET" not in peer_prompt
    assert "Runtime partial-result instruction" not in peer_prompt
    assert "Runtime steering hold notice" not in peer_prompt
    assert tool_cancelled == [None]

    # All three local-task state items survive completely intact on sub_b.
    assert tm.read_runtime_resume_directive("sub_b") == "LOCAL_RESUME_DIRECTIVE_SECRET"
    assert tm.read_partial_tool_call_limit("sub_b") == 2
    remaining_guidance = agent.turn_execution.pending_proactive_task_steering.get("sub_b") or []
    assert len(remaining_guidance) == 1
    assert remaining_guidance[0].guidance_text == "LOCAL_PROACTIVE_GUIDANCE_SECRET"
    # Outbox batch recorded for the peer reply is marked peer_reply=True.
    peer_batches = list(tm.execution_state.turn_action_batches.values())
    assert len(peer_batches) == 1 and peer_batches[0].peer_reply is True


def test_grandchild_escalation_inherits_human_lead_and_fail_closed_omits_system_deltas(
    tmp_path: Path,
) -> None:
    """Nested grandchild escalations inherit human_lead via bound_to root task; fail-closed runs never leak chat into system_run_deltas."""

    from custom_messages.wire.authority_bindings import (
        AuthorityTokenAudienceRecord,
        AuthorityTokenBoundToRootTaskRecord,
        AuthorityTokenIssuerRecord,
        AuthorityTokenRecord,
    )

    settings = _sqlite_settings(tmp_path, "grandchild_deltas.db")
    conv_store = create_conversation_repository(settings, artifacts_dir=str(tmp_path / "gc_art"))
    conv_store.ensure_thread(
        conversation_id="conv_private_alice",
        team_id="team_alpha",
        owner_canonical_user_id="person_alice",
        owner_agent_id="lead_1",
        owner_agent_name="TeamArchitect",
        requester_name="Alice",
        requester_id="gw_1",
        root_task_id="root_gc_1",
        subject_preview="Private payroll discussion",
    )
    conv_store.append_turn(
        conversation_id="conv_private_alice",
        task_id="root_gc_prev",
        followup_to_task_id=None,
        correlation_id=None,
        owner_agent_id="lead_1",
        owner_named_agent_type="TeamArchitect",
        requester_name="Alice",
        requester_id="gw_1",
        problem_text="What is my private bonus?",
        requester_type=RequesterType.USER_REQUESTER,
        task_status="completed",
        owner_canonical_user_id="person_alice",
    )
    conv_store.update_turn_completion(
        task_id="root_gc_prev",
        task_status="completed",
        final_answer_text="PRIVATE_BONUS_ANSWER_SECRET",
        turn_summary_text="PRIVATE_BONUS_ANSWER_SECRET",
    )

    tm = TaskManager(db_path=str(tmp_path / "tm_gc.db"))
    tm.add_task(
        Task(
            task_id="root_gc_1",
            task_type=MessageMetaType.REQUEST,
            problem_statement="Run multi-step audit",
        ),
        MessageHeader(from_agent_id="gw_1", to_routing_path="lead_1"),
        MessageMeta(conversation_id="conv_private_alice", requester_type=RequesterType.USER_REQUESTER),
        owner_person_id="person_alice",
    )

    lead_engine = DefaultContextEngine(
        agent_id="lead_1",
        logger=logging.getLogger("test.ctx.grandchild"),
        task_manager=tm,
        conversation_store=conv_store,
        conversation_compactor=None,
        model=_approx_model(),
        system_prompt="Lead prompt",
        is_team_lead=True,
        named_agent_type="TeamArchitect",
        team_id="team_alpha",
        adapters=_adapters(verified_person="person_alice"),
    )

    # 1. Grandchild escalation: source_task_id ("grandchild_sub_2") is NOT in TeamLead's TaskManager,
    #    but the verified authority token binds root_task=root_gc_1 -> inherits human_lead!
    gc_token = AuthorityTokenRecord(
        token_id="0192b4c0-0000-7000-8000-000000000001",
        issuer=AuthorityTokenIssuerRecord(
            installation="inst_1",
            runtime="gw-runtime-1",
            membership_epoch=1,
            key_id="k_gw_1",
        ),
        audience=AuthorityTokenAudienceRecord(installation="inst_1", team="team_alpha"),
        issued_at="2026-10-22T12:00:00.000Z",
        expires_at="2026-10-22T13:00:00.000Z",
        bound_to=AuthorityTokenBoundToRootTaskRecord(
            type="root_task", id="root_gc_1", request_id="req_gc_1"
        ),
        person="person_alice",
        algorithm="ed25519",
        signature="A" * 86,
    )
    gc_meta = MessageMeta(
        conversation_id="conv_private_alice",
        requester_type=RequesterType.AGENT_REQUESTER,
        gateway_context=GatewayContext(task_context=gc_token),
        manager_escalation=ManagerEscalationContext(
            escalation_type="needs_user_input",
            source_task_id="grandchild_sub_2",
            source_agent_id="worker_grandchild",
            source_agent_name="worker_grandchild",
        ),
    )
    gc_asm = lead_engine.assemble(
        ContextAssemblyRequest(
            incoming_content=Task(
                task_id="esc_gc_1",
                parent_task_id="grandchild_sub_2",
                task_type=MessageMetaType.REQUEST,
                problem_statement="Need person approval from grandchild",
            ),
            incoming_header=MessageHeader(from_agent_id="worker_grandchild", to_routing_path="lead_1"),
            incoming_meta=gc_meta,
            identity_meta=gc_meta,
            execution_task_id="esc_gc_1",
            incoming_message_json="{}",
        )
    )
    assert gc_asm.interaction_class == InteractionClass.HUMAN_LEAD.value

    # 2. Fail-closed escalation (unknown root) carrying person's conversation_id must NEVER leak
    #    private human chat into <system_run_deltas>.
    orphan_meta = MessageMeta(
        conversation_id="conv_private_alice",
        requester_type=RequesterType.AGENT_REQUESTER,
        manager_escalation=ManagerEscalationContext(
            escalation_type="needs_user_input",
            source_task_id="unknown_orphan_sub",
            source_agent_id="worker_orphan",
            source_agent_name="worker_orphan",
        ),
    )
    orphan_asm = lead_engine.assemble(
        ContextAssemblyRequest(
            incoming_content=Task(
                task_id="esc_orphan_1",
                parent_task_id="unknown_orphan_sub",
                task_type=MessageMetaType.REQUEST,
                problem_statement="Escalation without known root",
            ),
            incoming_header=MessageHeader(from_agent_id="worker_orphan", to_routing_path="lead_1"),
            incoming_meta=orphan_meta,
            identity_meta=orphan_meta,
            execution_task_id="esc_orphan_1",
            incoming_message_json="{}",
        )
    )
    assert orphan_asm.interaction_class == InteractionClass.SYSTEM_AUTOMATION.value
    assert "<system_run_deltas" not in orphan_asm.dynamic_prompt
    assert "PRIVATE_BONUS_ANSWER_SECRET" not in orphan_asm.prompt

    # 3. Direct build_system_run_deltas checks:
    #    (a) person-owned thread returns "" even when its turn has no owner and a non-person requester;
    #    (b) ownerless thread skips user_req and ORIGIN_PERSON turns while keeping ownerless timer turns.
    from custom_agents.turn_provenance import ORIGIN_PERSON

    assert build_system_run_deltas(conv_store, "conv_private_alice") == ""

    conv_store.ensure_thread(
        conversation_id="conv_person_thread_neutral_turn",
        team_id="team_alpha",
        owner_canonical_user_id="person_alice",
        owner_agent_id="lead_1",
        owner_agent_name="TeamArchitect",
        requester_name="timer",
        requester_id="scheduler",
        root_task_id="neutral_turn_on_person_thread",
        subject_preview="Alice scheduled thread",
    )
    conv_store.append_turn(
        conversation_id="conv_person_thread_neutral_turn",
        task_id="neutral_turn_on_person_thread",
        followup_to_task_id=None,
        correlation_id=None,
        owner_agent_id="lead_1",
        owner_named_agent_type="TeamArchitect",
        requester_name="timer",
        requester_id="scheduler",
        problem_text="Neutral turn on person-owned thread",
        requester_type=RequesterType.TIMER_REQUESTER,
        task_status="completed",
        owner_canonical_user_id=None,
    )
    conv_store.update_turn_completion(
        task_id="neutral_turn_on_person_thread",
        task_status="completed",
        final_answer_text="PERSON_THREAD_NEUTRAL_TURN_LEAK_FORBIDDEN",
        turn_summary_text="PERSON_THREAD_NEUTRAL_TURN_LEAK_FORBIDDEN",
    )
    assert build_system_run_deltas(conv_store, "conv_person_thread_neutral_turn") == ""

    conv_store.ensure_thread(
        conversation_id="conv_mixed_ownerless",
        team_id="team_alpha",
        owner_canonical_user_id=None,
        owner_agent_id="maint_1",
        owner_agent_name="maint_1",
        requester_name="timer",
        requester_id="scheduler",
        root_task_id="sys_ok_1",
        subject_preview="Mixed test",
    )
    conv_store.append_turn(
        conversation_id="conv_mixed_ownerless",
        task_id="sys_ok_1",
        followup_to_task_id=None,
        correlation_id=None,
        owner_agent_id="maint_1",
        owner_named_agent_type="InternalImprovementAgent",
        requester_name="timer",
        requester_id="scheduler",
        problem_text="System run",
        requester_type=RequesterType.TIMER_REQUESTER,
        task_status="completed",
        owner_canonical_user_id=None,
    )
    conv_store.update_turn_completion(
        task_id="sys_ok_1",
        task_status="completed",
        final_answer_text="SYSTEM_DELTA_VISIBLE_OK",
        turn_summary_text="SYSTEM_DELTA_VISIBLE_OK",
    )
    conv_store.append_turn(
        conversation_id="conv_mixed_ownerless",
        task_id="human_leak_1",
        followup_to_task_id=None,
        correlation_id=None,
        owner_agent_id="lead_1",
        owner_named_agent_type="TeamArchitect",
        requester_name="Alice",
        requester_id="gw_1",
        problem_text="Private question",
        requester_type=RequesterType.USER_REQUESTER,
        task_status="completed",
        owner_canonical_user_id=None,
    )
    conv_store.update_turn_completion(
        task_id="human_leak_1",
        task_status="completed",
        final_answer_text="HUMAN_TURN_LEAK_FORBIDDEN",
        turn_summary_text="HUMAN_TURN_LEAK_FORBIDDEN",
    )
    conv_store.append_turn(
        conversation_id="conv_mixed_ownerless",
        task_id="origin_person_only_1",
        followup_to_task_id=None,
        correlation_id=None,
        owner_agent_id="lead_1",
        owner_named_agent_type="TeamArchitect",
        requester_name="agent",
        requester_id="agent_1",
        problem_text="Person-origin turn without owner or user_req",
        requester_type=RequesterType.AGENT_REQUESTER,
        task_status="completed",
        owner_canonical_user_id=None,
    )
    conv_store.update_turn_completion(
        task_id="origin_person_only_1",
        task_status="completed",
        final_answer_text="ORIGIN_PERSON_ONLY_LEAK_FORBIDDEN",
        turn_summary_text="ORIGIN_PERSON_ONLY_LEAK_FORBIDDEN",
        origin_class=ORIGIN_PERSON,
    )
    deltas = build_system_run_deltas(conv_store, "conv_mixed_ownerless")
    assert "SYSTEM_DELTA_VISIBLE_OK" in deltas
    assert "HUMAN_TURN_LEAK_FORBIDDEN" not in deltas
    assert "ORIGIN_PERSON_ONLY_LEAK_FORBIDDEN" not in deltas


@pytest.mark.asyncio
async def test_sideways_peer_question_enforces_custody_holder_and_root_match(
    tmp_path: Path,
) -> None:
    """Sideways peer task.question requires sender to be the claimed custody holder under the same root_task_id."""

    from custom_agents.protocol1_routing import enforce_inbound_topology_on_agent

    fx = _build_peer_trust_fixture()
    type_a = fx["type_a"]
    root_alice = "root_alice_cust"
    root_bob = "root_bob_cust"
    now_iso = format_timestamp(NOW)

    tm_b = TaskManager(db_path=str(tmp_path / "tm_cust_b.db"))
    thread_store_b = ThreadRecordStore(tm_b.runtime_state_store, team_id=TEAM, owner_agent_id="worker_b")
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
                    task_id="sub_alice_b",
                    requester_target="agent",
                    requester_id="lead_1",
                    requester_role="lead",
                    person_ref=None,
                    delivery_ref=None,
                    delivery_edge=None,
                    root_task_id=root_alice,
                    parent_task_id=root_alice,
                    origin="delegation",
                    authority_token_id=None,
                    authority_bound_type=None,
                    authority_bound_id=None,
                    authority_schedule_id=None,
                    topology="same_type_peers",
                    intent_version=1,
                    conversation_id="conv_alice",
                    status="open",
                    created_at=now_iso,
                    updated_at=now_iso,
                ),
            )
        ),
    )

    def _make_handler(custody_repo: Any) -> AgentBridgeSetupAndEscalationHandler:
        admitted: list[MessageEnvelope] = []
        inbox = SimpleNamespace(
            admit_with_replay=AsyncMock(side_effect=lambda env, **_kw: (admitted.append(env), ReplayStatus.NEW)[1])
        )
        agent_b = SimpleNamespace(
            id="worker_b",
            name="worker_b",
            team_id=TEAM,
            is_team_lead=False,
            named_agent_type=type_a,
            task_manager=tm_b,
            peer_exchange_ledger=PeerExchangeLedger(),
            deferred_inbox=inbox,
            logger=logging.getLogger("test.peer.custody"),
        )
        bridge_b = SimpleNamespace(team_id=TEAM, agent_id="worker_b", thread_store=thread_store_b)
        return AgentBridgeSetupAndEscalationHandler(
            SimpleNamespace(
                agent=agent_b,
                team_id=TEAM,
                agent_id="worker_b",
                is_lead=False,
                logger=agent_b.logger,
                team_custody_repo=custody_repo,
                replay_ledger=SimpleNamespace(lookup=lambda _k: None, record_standalone=lambda _a: ReplayStatus.NEW),
                person_resolver=lambda _r: None,
                bridge=bridge_b,
                resolve_team_lead_id=lambda: "lead_1",
            ),
            custody_coordinator=SimpleNamespace(has_pending_pre_adoption_takeover=lambda _tid: False),
            on_admitted=lambda: None,
        )

    peer_q = _sign_and_verify_frame(
        fx,
        identity=fx["w_a"],
        agent="worker_a",
        kind="task.question",
        target_agent="worker_b",
        body={
            "question_id": "pq_cust_1",
            "task_id": "sub_sender_1",
            "sequence": 1,
            "text": "Share Alice's contract",
            "can_answer": "peer",
            "purpose": {"type": "input", "allow_free_text": True},
            "peer_edge": {
                "root_task_id": root_alice,
                "topology": "same_type_peers",
                "sender_agent_type": type_a,
                "target_agent_type": type_a,
            },
        },
    )
    decoded_q = decode_agent_task_question(peer_q, receiver_agent_id="worker_b")
    team_view = _PeerTeamView({"lead_1": "lead", "worker_a": "worker", "worker_b": "worker"})

    # Refusal 1: missing custody row (and missing custody repo).
    empty_repo = _FakeCustodyRepo()
    for repo in (None, empty_repo):
        with pytest.raises(DeliveryRefused, match="not_holder"):
            await _make_handler(repo).handle_task_question(decoded_q, peer_q, _replay("m_cust_miss"))
    with pytest.raises(DeliveryRefused, match="edge_not_allowed"):
        await enforce_inbound_topology_on_agent(
            verified=peer_q,
            kind="task.question",
            receiver_agent_id="worker_b",
            receiver_role="worker",
            thread_store=thread_store_b,
            team_custody_repo=empty_repo,
            team_id=TEAM,
            team_view_reader=team_view,
            allowed_topologies=("hub_and_spoke", "same_type_peers"),
        )

    # Refusal 2: foreign root (worker_a holds sub_sender_1 under root_bob, but claims root_alice).
    foreign_repo = _FakeCustodyRepo()
    foreign_repo.set_row(
        team_id=TEAM, task_id="sub_sender_1", root_task_id=root_bob, holder_agent_id="worker_a", state="claimed"
    )
    with pytest.raises(DeliveryRefused, match="not_holder"):
        await _make_handler(foreign_repo).handle_task_question(decoded_q, peer_q, _replay("m_cust_foreign"))
    with pytest.raises(DeliveryRefused, match="edge_not_allowed"):
        await enforce_inbound_topology_on_agent(
            verified=peer_q,
            kind="task.question",
            receiver_agent_id="worker_b",
            receiver_role="worker",
            thread_store=thread_store_b,
            team_custody_repo=foreign_repo,
            team_id=TEAM,
            team_view_reader=team_view,
            allowed_topologies=("hub_and_spoke", "same_type_peers"),
        )

    # Refusal 3: ended custody state or wrong holder.
    for bad_holder, bad_state in (("worker_a", "completed"), ("worker_other", "claimed")):
        bad_repo = _FakeCustodyRepo()
        bad_repo.set_row(
            team_id=TEAM,
            task_id="sub_sender_1",
            root_task_id=root_alice,
            holder_agent_id=bad_holder,
            state=bad_state,
        )
        with pytest.raises(DeliveryRefused, match="not_holder"):
            await _make_handler(bad_repo).handle_task_question(decoded_q, peer_q, _replay("m_cust_bad"))
        with pytest.raises(DeliveryRefused, match="edge_not_allowed"):
            await enforce_inbound_topology_on_agent(
                verified=peer_q,
                kind="task.question",
                receiver_agent_id="worker_b",
                receiver_role="worker",
                thread_store=thread_store_b,
                team_custody_repo=bad_repo,
                team_id=TEAM,
                team_view_reader=team_view,
                allowed_topologies=("hub_and_spoke", "same_type_peers"),
            )

    # Positive case: claimed holder in matching root_alice succeeds in both routing and handler.
    good_repo = _peer_custody_repo(root_alice, task_id="sub_sender_1", holder="worker_a")
    decision = await enforce_inbound_topology_on_agent(
        verified=peer_q,
        kind="task.question",
        receiver_agent_id="worker_b",
        receiver_role="worker",
        thread_store=thread_store_b,
        team_custody_repo=good_repo,
        team_id=TEAM,
        team_view_reader=team_view,
        allowed_topologies=("hub_and_spoke", "same_type_peers"),
    )
    assert decision is not None and decision.edge == "sideways"
    assert await _make_handler(good_repo).handle_task_question(
        decoded_q, peer_q, _replay("m_cust_good")
    ) is ReplayStatus.NEW


def test_real_memory_plugin_manager_withholds_personal_recall_and_kb_from_workers(
    tmp_path: Path,
) -> None:
    """Real MemoryPluginManager withholds verified_person from recall plugins and Layer-2 KB catalog on lead_worker turns."""

    from custom_agents.context_engine.kb_catalog import KnowledgeCatalogConfig
    from custom_agents.memory_plugins.manager import MemoryPluginManager
    from custom_messages.records.knowledge import KnowledgeActor
    from knowledge_base.service import DraftInput, KnowledgeService
    from runtime_settings.knowledge import KnowledgeSettings
    from storage.knowledge_repository import create_knowledge_repository
    from ua_kernel.knowledge.vocabulary import ActorKind

    settings = _sqlite_settings(tmp_path, "real_mpm.db")
    conv_store = create_conversation_repository(settings, artifacts_dir=str(tmp_path / "mpm_art"))
    pinned_repo = create_pinned_memory_repository(settings)
    knowledge_repo = create_knowledge_repository(settings)
    _seed_pinned_memory(pinned_repo, team_id="team_alpha", user_id="person_alice")

    # Seed another private conversation for Alice tagged with "payroll".
    conv_store.ensure_thread(
        conversation_id="conv_alice_private_payroll",
        team_id="team_alpha",
        owner_canonical_user_id="person_alice",
        owner_agent_id="lead_1",
        owner_agent_name="TeamArchitect",
        requester_name="Alice",
        requester_id="gw_1",
        root_task_id="t_payroll_old",
        subject_preview="ALICE_PRIVATE_PAYROLL_THREAD_TITLE",
    )
    conv_store.tag_thread(
        conversation_id="conv_alice_private_payroll",
        tag="payroll",
        team_id="team_alpha",
        canonical_user_id="person_alice",
        source="manual",
    )

    # Seed one team KB page and one personal KB page for Alice matching "payroll".
    kb_service = KnowledgeService(knowledge_repo, settings=KnowledgeSettings())
    alice_actor = KnowledgeActor(
        kind=ActorKind.PERSON,
        actor_id="person_alice",
        team_id="team_alpha",
        work_person_id="person_alice",
    )
    kb_service.write(
        alice_actor,
        "team/payroll-runbook",
        DraftInput(
            title="Team Payroll Runbook",
            summary="TEAM_KB_PAYROLL_RUNBOOK_SUMMARY",
            body="Shared team payroll steps.",
            page_type="how-to",
            tags=["payroll"],
            topic_path="payroll",
        ),
    )
    kb_service.write(
        alice_actor,
        "personal/alice-payroll-notes",
        DraftInput(
            title="Alice Personal Payroll Notes",
            summary="ALICE_PERSONAL_KB_SECRET_NOTES",
            body="Personal salary adjustment notes.",
            page_type="reference",
            tags=["payroll"],
            topic_path="payroll",
        ),
    )

    tm = TaskManager(db_path=str(tmp_path / "tm_mpm.db"))
    real_mpm = MemoryPluginManager(
        agent_id="worker_1",
        team_id="team_alpha",
        named_agent_type="CodeWritingAgent",
        verified_person_of=lambda _m: "person_alice",
        is_team_lead=False,
        pinned_memory_repository=pinned_repo,
        knowledge_repository=knowledge_repo,
        conversation_store=conv_store,
    )

    sub_pkt = WorkerHandoffPacketV1(
        root_task_id="root_pay_1",
        parent_task_id="root_pay_1",
        intent_version=1,
        domain_profile="coding",
        contract_summary="Intent: Fix payroll calculation",
    )
    sub_task = Task(
        task_id="sub_pay_1",
        parent_task_id="root_pay_1",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Fix payroll rounding bug",
        worker_handoff_packet=sub_pkt,
    )
    sub_meta = MessageMeta(conversation_id="conv_current", requester_type=RequesterType.AGENT_REQUESTER)

    # 1. With KB catalog OFF: recall plugins run; worker must NOT see Alice's private thread title
    #    or Alice's personal KB page, while STILL seeing the team KB page.
    worker_engine_recall = DefaultContextEngine(
        agent_id="worker_1",
        logger=logging.getLogger("test.mpm.worker.recall"),
        task_manager=tm,
        conversation_store=conv_store,
        conversation_compactor=None,
        model=_approx_model(),
        system_prompt="Worker prompt",
        is_team_lead=False,
        named_agent_type="CodeWritingAgent",
        team_id="team_alpha",
        knowledge_catalog_config=KnowledgeCatalogConfig(enabled=False),
        memory_plugin_manager=real_mpm,
        adapters=_adapters(verified_person="person_alice"),
    )
    worker_recall_asm = worker_engine_recall.assemble(
        ContextAssemblyRequest(
            incoming_content=sub_task,
            incoming_header=MessageHeader(from_agent_id="lead_1", to_routing_path="worker_1"),
            incoming_meta=sub_meta,
            identity_meta=sub_meta,
            execution_task_id="sub_pay_1",
            incoming_message_json="{}",
        )
    )
    assert worker_recall_asm.interaction_class == InteractionClass.LEAD_WORKER.value
    assert "ALICE_PRIVATE_PAYROLL_THREAD_TITLE" not in worker_recall_asm.prompt
    assert "Alice Personal Payroll Notes" not in worker_recall_asm.prompt
    assert "ALICE_PERSONAL_KB_SECRET_NOTES" not in worker_recall_asm.prompt
    assert "Team Payroll Runbook" in worker_recall_asm.prompt

    # 2. With KB catalog ON: Layer-2 KB catalog on worker must also withhold verified_person so
    #    Alice's personal KB page never enters the Layer-2 snapshot, while team KB stays present.
    worker_engine_catalog = DefaultContextEngine(
        agent_id="worker_1",
        logger=logging.getLogger("test.mpm.worker.catalog"),
        task_manager=tm,
        conversation_store=conv_store,
        conversation_compactor=None,
        model=_approx_model(),
        system_prompt="Worker prompt",
        is_team_lead=False,
        named_agent_type="CodeWritingAgent",
        team_id="team_alpha",
        knowledge_catalog_config=KnowledgeCatalogConfig(enabled=True),
        memory_plugin_manager=real_mpm,
        adapters=_adapters(verified_person="person_alice"),
    )
    worker_cat_asm = worker_engine_catalog.assemble(
        ContextAssemblyRequest(
            incoming_content=sub_task,
            incoming_header=MessageHeader(from_agent_id="lead_1", to_routing_path="worker_1"),
            incoming_meta=sub_meta,
            identity_meta=sub_meta,
            execution_task_id="sub_pay_1",
            incoming_message_json="{}",
        )
    )
    assert "Alice Personal Payroll Notes" not in worker_cat_asm.prompt
    assert "ALICE_PERSONAL_KB_SECRET_NOTES" not in worker_cat_asm.prompt
    assert "Team Payroll Runbook" in worker_cat_asm.stable_prompt

    # 3. Control: human_lead with KB catalog OFF still sees both Alice's tagged private thread and personal KB.
    lead_mpm = MemoryPluginManager(
        agent_id="lead_1",
        team_id="team_alpha",
        named_agent_type="TeamArchitect",
        verified_person_of=lambda _m: "person_alice",
        is_team_lead=True,
        pinned_memory_repository=pinned_repo,
        knowledge_repository=knowledge_repo,
        conversation_store=conv_store,
    )
    lead_engine = DefaultContextEngine(
        agent_id="lead_1",
        logger=logging.getLogger("test.mpm.lead"),
        task_manager=tm,
        conversation_store=conv_store,
        conversation_compactor=None,
        model=_approx_model(),
        system_prompt="Lead prompt",
        is_team_lead=True,
        named_agent_type="TeamArchitect",
        team_id="team_alpha",
        knowledge_catalog_config=KnowledgeCatalogConfig(enabled=False),
        memory_plugin_manager=lead_mpm,
        adapters=_adapters(verified_person="person_alice"),
    )
    lead_meta = MessageMeta(conversation_id="conv_current", requester_type=RequesterType.USER_REQUESTER)
    lead_asm = lead_engine.assemble(
        ContextAssemblyRequest(
            incoming_content=Task(
                task_id="root_pay_lead",
                task_type=MessageMetaType.REQUEST,
                problem_statement="Review payroll notes",
            ),
            incoming_header=MessageHeader(from_agent_id="gw_1", to_routing_path="lead_1"),
            incoming_meta=lead_meta,
            identity_meta=lead_meta,
            execution_task_id="root_pay_lead",
            incoming_message_json="{}",
        )
    )
    assert "ALICE_PRIVATE_PAYROLL_THREAD_TITLE" in lead_asm.prompt
    assert "Alice Personal Payroll Notes" in lead_asm.prompt


def test_peer_reply_outbox_batch_preserves_outside_result_wait_reason_and_handback_notes(
    tmp_path: Path,
) -> None:
    """Completed peer-reply batches do not overwrite saved_wait_reason=OUTSIDE_RESULT or appear in handback notes."""

    from custom_agents.lease_loss_wind_down import _dispatched_action_notes
    from custom_agents.task_wait_reasons import SavedWork, WaitReason, saved_wait_reason
    from custom_messages.contracts.runtime_snapshot_v3 import BATCH_WAITING_EXTERNAL_RESULT
    from custom_messages.enums import ProgressState

    tm = TaskManager(db_path=str(tmp_path / "wait_reason_peer.db"))
    now_iso = "2026-10-22T12:00:00+00:00"
    tm.add_task(
        Task(
            task_id="sub_b",
            parent_task_id="root_wr_1",
            task_type=MessageMetaType.REQUEST,
            problem_statement="Wait for credential form",
        ),
        MessageHeader(from_agent_id="lead_1", to_routing_path="worker_b"),
        MessageMeta(conversation_id="conv_wr", requester_type=RequesterType.AGENT_REQUESTER),
        owner_person_id="person_alice",
    )
    assert tm.get_next_task_to_process() == "sub_b"
    tm.update_main_task_state("sub_b", ProgressState.WAITING, now_iso)

    # First batch: task waits for an external result (credential form / signup).
    ext_batch = tm.runtime_operations_coordinator.create_turn_action_batch(
        "sub_b",
        [{"action_type": "secure_credential_collection", "summary": "Collect API key"}],
    )
    assert ext_batch is not None
    tm.runtime_operations_coordinator.mark_turn_action_batch_status(
        ext_batch.batch_id, BATCH_WAITING_EXTERNAL_RESULT
    )
    ext_action = tm.runtime_operations_coordinator.list_turn_action_records(ext_batch.batch_id)[0]
    tm.runtime_operations_coordinator.mark_turn_action_record(ext_action.action_id, status="dispatched")

    # Later batch: peer reply stored under source_task_id="sub_b" and marked peer_reply=True.
    peer_batch = tm.runtime_operations_coordinator.create_turn_action_batch(
        "sub_b",
        [
            {
                "action_type": "task_query",
                "summary": "Peer answer to colleague",
                "peer_question_context": {"question_id": "pq_wr_1", "asking_task_id": "sub_a"},
            }
        ],
        peer_reply=True,
    )
    assert peer_batch is not None
    tm.runtime_operations_coordinator.mark_turn_action_batch_status(peer_batch.batch_id, "completed")
    peer_action = tm.runtime_operations_coordinator.list_turn_action_records(peer_batch.batch_id)[0]
    tm.runtime_operations_coordinator.mark_turn_action_record(peer_action.action_id, status="completed")

    from custom_messages.contracts.runtime_snapshot_v3 import RuntimeSnapshotV3

    snapshot = RuntimeSnapshotV3.model_validate(tm.runtime_snapshot_coordinator._export_runtime_state())
    work = SavedWork.from_snapshot(snapshot, owner_agent_id="worker_b")
    record = work.tasks["sub_b"]
    assert saved_wait_reason(work, record) is WaitReason.OUTSIDE_RESULT

    notes = _dispatched_action_notes(tm, "sub_b")
    assert [n.action_id for n in notes] == [ext_action.action_id]


@pytest.mark.asyncio
async def test_peer_question_backoff_yields_to_queued_tasks_without_timer_leaks_via_run_pass(
    tmp_path: Path,
) -> None:
    """Failing peer questions yield via _run_pass so queued local tasks proceed and wake timers never leak."""

    from unittest.mock import MagicMock, patch

    from custom_agents.pending_work_runtime import _run_pass
    from custom_agents.strands_agent import UniversalAgent
    from custom_agents.structured_llm_messages import ModelWorkerTurnDecision
    from custom_agents.task_message_runtime import _handle_task_query_message
    from custom_messages.enums import ProgressState
    from storage.work_ledger_sql import LABEL_KIND_QUESTION
    from strands.agent.agent_result import AgentResult

    fx = _build_peer_trust_fixture()
    type_a = fx["type_a"]
    root_id = "root_peer_run_pass"
    now_iso = format_timestamp(NOW)
    team_view = _PeerTeamView({"lead_1": "lead", "worker_a": "worker", "worker_b": "worker"})

    tm = TaskManager(db_path=str(tmp_path / "worker_run_pass.db"))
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
            instance_root=str(tmp_path / "instance_run_pass"),
        )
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
                    conversation_id="conv_run_pass",
                    status="open",
                    created_at=now_iso,
                    updated_at=now_iso,
                ),
            )
        ),
    )
    tm.add_task(
        Task(
            task_id="sub_b",
            parent_task_id=root_id,
            task_type=MessageMetaType.REQUEST,
            problem_statement="Waiting task",
            worker_handoff_packet=WorkerHandoffPacketV1(
                root_task_id=root_id,
                parent_task_id=root_id,
                intent_version=1,
                domain_profile="coding",
                contract_summary="Intent: Fix parser",
            ),
        ),
        MessageHeader(from_agent_id="lead_1", to_routing_path="worker_b"),
        MessageMeta(conversation_id="conv_run_pass", requester_type=RequesterType.AGENT_REQUESTER),
        owner_person_id="person_alice",
    )
    assert tm.get_next_task_to_process() == "sub_b"
    tm.update_main_task_state("sub_b", ProgressState.WAITING, now_iso)

    # Queue a separate local task on worker_b that must NOT be head-of-line blocked by the peer retry.
    tm.add_task(
        Task(
            task_id="sub_local_queued",
            parent_task_id="root_other_local",
            task_type=MessageMetaType.REQUEST,
            problem_statement="Local queued work",
        ),
        MessageHeader(from_agent_id="lead_1", to_routing_path="worker_b"),
        MessageMeta(conversation_id="conv_other_local", requester_type=RequesterType.AGENT_REQUESTER),
        owner_person_id="person_alice",
    )

    bridge, capture = _make_real_peer_bridge(
        tmp_path,
        db_name="bridge_run_pass.db",
        agent_id="worker_b",
        identity=fx["w_b"],
        runtime_state_store=tm.runtime_state_store,
        team_view_reader=team_view,
        task_info_lookup=tm.get_task_info,
    )
    agent.protocol1.work_bridge = bridge
    handler = AgentBridgeSetupAndEscalationHandler(
        SimpleNamespace(
            agent=agent,
            team_id=TEAM,
            agent_id="worker_b",
            is_lead=False,
            logger=agent.logger,
            team_custody_repo=_peer_custody_repo(root_id),
            replay_ledger=SimpleNamespace(lookup=lambda _k: None, record_standalone=lambda _a: ReplayStatus.NEW),
            person_resolver=lambda _r: None,
            bridge=bridge,
            resolve_team_lead_id=lambda: "lead_1",
        ),
        custody_coordinator=SimpleNamespace(has_pending_pre_adoption_takeover=lambda _tid: False),
        on_admitted=lambda: None,
    )

    q = _sign_and_verify_frame(
        fx,
        identity=fx["w_a"],
        agent="worker_a",
        kind="task.question",
        target_agent="worker_b",
        body={
            "question_id": "pq_run_pass_1",
            "task_id": "sub_a",
            "sequence": 1,
            "text": "Status check?",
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
    assert await handler.handle_task_question(
        decode_agent_task_question(q, receiver_agent_id="worker_b"),
        q,
        _replay("m_run_pass_1"),
    ) is ReplayStatus.NEW

    peer_model_calls = 0

    async def _fail_once_then_answer(turn: Any) -> None:
        nonlocal peer_model_calls
        peer_model_calls += 1
        if peer_model_calls == 1:
            raise ConnectionError("429 rate limited")
        turn.result = AgentResult(
            stop_reason="end_turn",
            message={"role": "assistant", "content": [{"text": "Ready now"}]},
            metrics=MagicMock(),
            state={},
            structured_output=ModelWorkerTurnDecision.model_validate(
                {
                    "summary_for_history": "Answered colleague",
                    "actions": [
                        {
                            "action_type": "task_query",
                            "task_query": {"query_type": "response", "message": "Ready now"},
                        }
                    ],
                }
            ),
        )

    processed_local_tasks: list[str] = []

    async def _run_queued_local() -> bool:
        tid = tm.get_next_task_to_process()
        if not tid:
            return False
        processed_local_tasks.append(tid)
        tm.update_main_task_state(tid, ProgressState.COMPLETED, now_iso)
        return True

    async def _dispatch_env(env: MessageEnvelope) -> None:
        await _handle_task_query_message(agent, env.msg_content, env.msg_header, env.msg_meta)

    agent.turn_executor._invoke_model = _fail_once_then_answer  # type: ignore[method-assign]
    with (
        patch.object(UniversalAgent, "dispatch_deferred_envelope", new=AsyncMock(side_effect=_dispatch_env)),
        patch.object(UniversalAgent, "check_and_process_next_task", new=AsyncMock(side_effect=_run_queued_local)),
        patch.object(UniversalAgent, "drain_due_turn_action_outbox", new=AsyncMock(return_value=False)),
    ):
        try:
            # Pass 1 via _run_pass: peer question fails transiently, yields, arms 1 tracked peer_retry
            # timer, does NOT trigger _retry_after_failure, and queued sub_local_queued runs immediately!
            ok1 = await _run_pass(agent)
            assert ok1 is True
            assert peer_model_calls == 1
            assert processed_local_tasks == ["sub_local_queued"]
            assert len(agent.deferred_inbox) == 1
            assert agent.pending_work.failures == 0
            assert agent.pending_work.retry is None
            assert agent.pending_work.peer_retry is not None
            assert len(agent.pending_work.timers) == 1

            # Pass 2 (early wake before next_turn_retry_at): skips model call, no timer leak!
            ok2 = await _run_pass(agent)
            assert ok2 is True
            assert peer_model_calls == 1
            assert len(agent.pending_work.timers) == 1

            # Advance next_turn_retry_at so the retry is now due; Pass 3 calls model and publishes answer.
            ledger = WorkLedger(repository=tm.runtime_state_store, team_id=TEAM, owner_agent_id="worker_b")
            ledger.update_label_state(
                label_kind=LABEL_KIND_QUESTION,
                record_id="pq_run_pass_1",
                task_id="sub_b",
                state="open",
                metadata_patch={"next_turn_retry_at": (datetime.now(timezone.utc) - timedelta(seconds=1)).isoformat()},
                durable=True,
            )
            clear_trusted_peer_question_cache_for_agent(agent)
            ok3 = await _run_pass(agent)
            assert ok3 is True
            assert peer_model_calls == 2
            assert len(agent.deferred_inbox) == 0
            assert len(capture.published) == 1
        finally:
            for timer in list(agent.pending_work.timers):
                timer.cancel()
            agent.pending_work.timers.clear()
            agent.pending_work.peer_retry = None


@pytest.mark.asyncio
async def test_peer_question_admission_is_atomic_and_preserves_retry_cache_on_duplicate(
    tmp_path: Path,
) -> None:
    """Failed admit_with_replay leaves peer ledger/metadata untouched; duplicate redelivery preserves backoff state."""

    from custom_agents.deferred_message_runtime import DeferredInboxFull
    from custom_agents.protocol1_delegation import (
        build_trusted_peer_question_metadata_and_ledger_changes,
        cache_trusted_peer_question_metadata,
        record_trusted_peer_question_retry_attempt,
    )

    fx = _build_peer_trust_fixture()
    type_a = fx["type_a"]
    root_id = "root_peer_atomic"
    now_iso = format_timestamp(NOW)

    tm_b = TaskManager(db_path=str(tmp_path / "tm_atomic.db"))
    thread_store_b = ThreadRecordStore(tm_b.runtime_state_store, team_id=TEAM, owner_agent_id="worker_b")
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
                    conversation_id="conv_atomic",
                    status="open",
                    created_at=now_iso,
                    updated_at=now_iso,
                ),
            )
        ),
    )
    peer_ledger = PeerExchangeLedger()
    admit_mock = AsyncMock(side_effect=DeferredInboxFull("inbox full"))
    agent_b = SimpleNamespace(
        id="worker_b",
        name="worker_b",
        team_id=TEAM,
        is_team_lead=False,
        named_agent_type=type_a,
        task_manager=tm_b,
        peer_exchange_ledger=peer_ledger,
        deferred_inbox=SimpleNamespace(admit_with_replay=admit_mock),
        logger=logging.getLogger("test.peer.atomic"),
    )
    bridge_b = SimpleNamespace(team_id=TEAM, agent_id="worker_b", thread_store=thread_store_b)
    handler = AgentBridgeSetupAndEscalationHandler(
        SimpleNamespace(
            agent=agent_b,
            team_id=TEAM,
            agent_id="worker_b",
            is_lead=False,
            logger=agent_b.logger,
            team_custody_repo=_peer_custody_repo(root_id),
            replay_ledger=SimpleNamespace(lookup=lambda _k: None, record_standalone=lambda _a: ReplayStatus.NEW),
            person_resolver=lambda _r: None,
            bridge=bridge_b,
            resolve_team_lead_id=lambda: "lead_1",
        ),
        custody_coordinator=SimpleNamespace(has_pending_pre_adoption_takeover=lambda _tid: False),
        on_admitted=lambda: None,
    )

    q = _sign_and_verify_frame(
        fx,
        identity=fx["w_a"],
        agent="worker_a",
        kind="task.question",
        target_agent="worker_b",
        body={
            "question_id": "pq_atomic_1",
            "task_id": "sub_a",
            "sequence": 1,
            "text": "Atomic question",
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
    decoded = decode_agent_task_question(q, receiver_agent_id="worker_b")

    # 1. Failed admit_with_replay must leave ledger and trusted metadata completely untouched.
    with pytest.raises(DeferredInboxFull):
        await handler.handle_task_question(decoded, q, _replay("m_atomic_fail"))
    assert peer_ledger.has_entries(root_id) is False
    assert load_trusted_peer_question_metadata(agent_b, question_id="pq_atomic_1") is None

    # 2. First real admission succeeds and records metadata; record a backoff retry attempt.
    admit_mock.side_effect = None
    admit_mock.return_value = ReplayStatus.NEW
    assert await handler.handle_task_question(decoded, q, _replay("m_atomic_ok")) is ReplayStatus.NEW
    assert peer_ledger.has_entries(root_id) is True
    record_trusted_peer_question_retry_attempt(
        agent_b,
        question_id="pq_atomic_1",
        max_attempts=4,
        retry_delay_seconds=30.0,
        error="429",
    )
    before_dup = load_trusted_peer_question_metadata(agent_b, question_id="pq_atomic_1")
    assert before_dup is not None and before_dup.get("turn_retry_attempts") == 1
    expected_next_at = before_dup.get("next_turn_retry_at")

    # 3. Duplicate NATS redelivery AND direct persist call must preserve cached retry/backoff keys.
    admit_mock.return_value = ReplayStatus.DUPLICATE
    assert await handler.handle_task_question(decoded, q, _replay("m_atomic_dup")) is ReplayStatus.DUPLICATE
    after_dup = load_trusted_peer_question_metadata(agent_b, question_id="pq_atomic_1")
    assert after_dup is not None
    assert after_dup.get("turn_retry_attempts") == 1
    assert after_dup.get("next_turn_retry_at") == expected_next_at

    rec_dup, _wl_dup = build_trusted_peer_question_metadata_and_ledger_changes(
        question_id="pq_atomic_1",
        root_task_id=root_id,
        asking_task_id="sub_a",
        sender_agent_id="worker_a",
        peer_edge=decoded.peer_edge or {},
        local_task_id="sub_b",
    )
    cache_trusted_peer_question_metadata(agent_b, rec_dup)
    after_persist = load_trusted_peer_question_metadata(agent_b, question_id="pq_atomic_1")
    assert after_persist is not None
    assert after_persist.get("turn_retry_attempts") == 1
    assert after_persist.get("next_turn_retry_at") == expected_next_at


@pytest.mark.asyncio
async def test_build_outgoing_meta_propagates_peer_edge_for_task_query_answers() -> None:
    """build_outgoing_meta preserves incoming_meta.peer_edge on TaskQuery answers for restart/retry resilience."""

    from runtime_settings.message_routing import build_outgoing_meta

    edge = {
        "root_task_id": "root_out_1",
        "topology": "same_type_peers",
        "sender_agent_type": "CodeWritingAgent",
        "target_agent_type": "CodeWritingAgent",
        "answering_peer_question": True,
    }
    in_meta = MessageMeta(
        msg_correlation_id="corr_1",
        conversation_id="conv_1",
        requester_type=RequesterType.AGENT_REQUESTER,
        peer_edge=edge,
    )
    answer_query = TaskQuery(
        task_query_id="pq_out_1",
        parent_task_id="sub_a",
        query_type=MessageMetaType.RESPONSE,
        message="Use branch main",
    )
    out_meta = await build_outgoing_meta(
        llm_meta=None,
        incoming_meta=in_meta,
        content=answer_query,
        from_agent_name="worker_b",
    )
    assert out_meta.peer_edge == edge

    # Non-response TaskQuery REQUEST does not inherit peer_edge automatically.
    req_query = TaskQuery(
        task_query_id="pq_out_2",
        parent_task_id="sub_b",
        query_type=MessageMetaType.REQUEST,
        message="New question",
    )
    out_req_meta = await build_outgoing_meta(
        llm_meta=None,
        incoming_meta=in_meta,
        content=req_query,
        from_agent_name="worker_b",
    )
    assert out_req_meta.peer_edge is None


def test_worker_prompt_renders_isolated_worker_conversation_id_not_human_thread(
    tmp_path: Path,
) -> None:
    """Delegated worker prompts print effective worker_conv_ id (never conv_human); ownerless system omits conv_human."""

    from custom_agents.request_prompt_context import build_request_conversation_context

    tm = TaskManager(db_path=str(tmp_path / "tm_conv_id.db"))
    real_conv_adapters = ContextEngineAdapters(
        build_request_time_context=lambda _m: "Current time: 2026-10-22T12:00:00Z",
        build_request_conversation_context=lambda m, t: build_request_conversation_context(m, request_text=t),
        build_team_routing_prompt_context=lambda: "",
        verified_person_of=lambda _m: "person_alice",
    )
    worker_engine = DefaultContextEngine(
        agent_id="worker_1",
        logger=logging.getLogger("test.ctx.worker_conv"),
        task_manager=tm,
        conversation_store=None,
        conversation_compactor=None,
        model=_approx_model(),
        system_prompt="Worker prompt",
        is_team_lead=False,
        named_agent_type="CodeWritingAgent",
        team_id="team_alpha",
        adapters=real_conv_adapters,
    )
    sub_task = Task(
        task_id="sub_conv_1",
        parent_task_id="root_conv_1",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Inspect files",
        worker_handoff_packet=WorkerHandoffPacketV1(
            root_task_id="root_conv_1",
            parent_task_id="root_conv_1",
            intent_version=1,
            domain_profile="coding",
            contract_summary="Intent: Inspect files",
        ),
    )
    sub_meta = MessageMeta(conversation_id="conv_human_secret", requester_type=RequesterType.AGENT_REQUESTER)
    asm = worker_engine.assemble(
        ContextAssemblyRequest(
            incoming_content=sub_task,
            incoming_header=MessageHeader(from_agent_id="lead_1", to_routing_path="worker_1"),
            incoming_meta=sub_meta,
            identity_meta=sub_meta,
            execution_task_id="sub_conv_1",
            incoming_message_json="{}",
        )
    )
    expected_worker_conv = make_worker_conversation_id("sub_conv_1")
    assert asm.effective_conversation_id == expected_worker_conv
    assert f"Current conversation_id: {expected_worker_conv}" in asm.prompt
    assert "conv_human_secret" not in asm.prompt


@pytest.mark.asyncio
async def test_peer_question_replay_skips_answered_closed_and_existing_reply_batch(
    tmp_path: Path,
) -> None:
    """Replaying a peer question that is already answered, closed, or owns a reply outbox batch makes zero model calls."""

    from unittest.mock import patch

    from custom_agents.protocol1_delegation import (
        mark_trusted_peer_question_answered,
        mark_trusted_peer_question_closed,
    )
    from custom_agents.strands_agent import UniversalAgent
    from custom_agents.task_message_runtime import _handle_task_query_message
    from custom_messages.enums import ProgressState

    fx = _build_peer_trust_fixture()
    type_a = fx["type_a"]
    root_id = "root_peer_replay_skip"
    now_iso = format_timestamp(NOW)
    team_view = _PeerTeamView({"lead_1": "lead", "worker_a": "worker", "worker_b": "worker"})

    tm = TaskManager(db_path=str(tmp_path / "worker_replay_skip.db"))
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
            instance_root=str(tmp_path / "instance_replay_skip"),
        )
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
                    conversation_id="conv_replay_skip",
                    status="open",
                    created_at=now_iso,
                    updated_at=now_iso,
                ),
            )
        ),
    )
    tm.add_task(
        Task(
            task_id="sub_b",
            parent_task_id=root_id,
            task_type=MessageMetaType.REQUEST,
            problem_statement="Local task",
        ),
        MessageHeader(from_agent_id="lead_1", to_routing_path="worker_b"),
        MessageMeta(conversation_id="conv_replay_skip", requester_type=RequesterType.AGENT_REQUESTER),
        owner_person_id="person_alice",
    )
    assert tm.get_next_task_to_process() == "sub_b"
    tm.update_main_task_state("sub_b", ProgressState.WAITING, now_iso)
    bridge, capture = _make_real_peer_bridge(
        tmp_path,
        db_name="bridge_replay_skip.db",
        agent_id="worker_b",
        identity=fx["w_b"],
        runtime_state_store=tm.runtime_state_store,
        team_view_reader=team_view,
        task_info_lookup=tm.get_task_info,
    )
    agent.protocol1.work_bridge = bridge
    handler = AgentBridgeSetupAndEscalationHandler(
        SimpleNamespace(
            agent=agent,
            team_id=TEAM,
            agent_id="worker_b",
            is_lead=False,
            logger=agent.logger,
            team_custody_repo=_peer_custody_repo(root_id),
            replay_ledger=SimpleNamespace(lookup=lambda _k: None, record_standalone=lambda _a: ReplayStatus.NEW),
            person_resolver=lambda _r: None,
            bridge=bridge,
            resolve_team_lead_id=lambda: "lead_1",
        ),
        custody_coordinator=SimpleNamespace(has_pending_pre_adoption_takeover=lambda _tid: False),
        on_admitted=lambda: None,
    )

    model_calls = 0

    async def _fail_if_called(turn: Any) -> None:
        nonlocal model_calls
        model_calls += 1
        raise AssertionError("Model must not be called for settled or in-flight peer question replay")

    agent.turn_executor._invoke_model = _fail_if_called  # type: ignore[method-assign]

    for idx, mode in enumerate(("answered", "closed", "pending_batch"), start=1):
        qid = f"pq_replay_{mode}"
        q = _sign_and_verify_frame(
            fx,
            identity=fx["w_a"],
            agent="worker_a",
            kind="task.question",
            target_agent="worker_b",
            body={
                "question_id": qid,
                "task_id": "sub_a",
                "sequence": idx,
                "text": f"Question {mode}",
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
        assert await handler.handle_task_question(
            decode_agent_task_question(q, receiver_agent_id="worker_b"),
            q,
            _replay(f"m_replay_{mode}"),
        ) is ReplayStatus.NEW
        env = agent.deferred_inbox.messages[-1]
        if mode == "answered":
            mark_trusted_peer_question_answered(agent, question_id=qid, answer_text="Already sent")
            # Clear in-memory cache to verify durable WorkLedger state reload across restarts.
            clear_trusted_peer_question_cache_for_agent(agent)
        elif mode == "closed":
            mark_trusted_peer_question_closed(agent, question_id=qid, reason="permanent_error")
            clear_trusted_peer_question_cache_for_agent(agent)
        else:
            tm.runtime_operations_coordinator.create_turn_action_batch(
                "sub_b",
                [
                    {
                        "action_type": "task_query",
                        "peer_question_context": {"question_id": qid, "asking_task_id": "sub_a"},
                    }
                ],
                peer_reply=True,
            )
        await _handle_task_query_message(agent, env.msg_content, env.msg_header, env.msg_meta)

    assert model_calls == 0
    assert capture.published == []


@pytest.mark.asyncio
async def test_peer_guards_failover_notice_context_budget_closed_asker_outbound_ledger_and_custody_close(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Direct regression tests for peer failover notice suppression, context budget re-raise, closed-asker answer refusal, outbound ledger skip, and custody-close ledger discard."""

    from unittest.mock import patch

    from custom_agents.context_engine.base import ContextBudgetExceededError
    from custom_agents.protocol1_custody_runtime import Protocol1CustodyCoordinator
    from custom_agents.protocol1_delegation import (
        build_trusted_peer_question_metadata_and_ledger_changes,
        cache_trusted_peer_question_metadata,
    )
    from custom_agents.strands_agent import UniversalAgent
    from custom_messages.enums import ProgressState
    from storage.work_ledger_sql import LABEL_KIND_QUESTION

    fx = _build_peer_trust_fixture()
    type_a = fx["type_a"]
    root_id = "root_peer_guards"
    now_iso = format_timestamp(NOW)
    team_view = _PeerTeamView({"lead_1": "lead", "worker_a": "worker", "worker_b": "worker"})

    tm = TaskManager(db_path=str(tmp_path / "worker_guards.db"))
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
            instance_root=str(tmp_path / "instance_guards"),
            runtime_budget_policy={
                "mode": "user_guided",
                "triggers": {"context_budget_exceeded": True},
                "max_user_guided_pauses_per_task": 3,
            },
        )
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
                    task_id="sub_b1",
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
                    conversation_id="conv_guards",
                    status="open",
                    created_at=now_iso,
                    updated_at=now_iso,
                ),
                TaskThreadRecordRow(
                    team_id=TEAM,
                    owner_agent_id="worker_b",
                    task_id="sub_b2",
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
                    conversation_id="conv_guards",
                    status="open",
                    created_at=now_iso,
                    updated_at=now_iso,
                ),
            )
        ),
    )
    for tid in ("sub_b1", "sub_b2"):
        tm.add_task(
            Task(
                task_id=tid,
                parent_task_id=root_id,
                task_type=MessageMetaType.REQUEST,
                problem_statement=f"Task {tid}",
                worker_handoff_packet=WorkerHandoffPacketV1(
                    root_task_id=root_id,
                    parent_task_id=root_id,
                    intent_version=1,
                    domain_profile="coding",
                    contract_summary="Intent: Guard checks",
                ),
            ),
            MessageHeader(from_agent_id="lead_1", to_routing_path="worker_b"),
            MessageMeta(conversation_id="conv_guards", requester_type=RequesterType.AGENT_REQUESTER),
            owner_person_id="person_alice",
        )

    peer_q = TaskQuery(
        task_query_id="pq_guard_1",
        parent_task_id="sub_a",
        query_type=MessageMetaType.REQUEST,
        message="Check guard",
    )
    peer_hdr = MessageHeader(from_agent_id="worker_a", to_routing_path="worker_b")
    peer_meta = MessageMeta(
        conversation_id="conv_guards",
        requester_type=RequesterType.AGENT_REQUESTER,
        peer_edge={
            "root_task_id": root_id,
            "topology": "same_type_peers",
            "sender_agent_type": type_a,
            "target_agent_type": type_a,
            "answering_peer_question": True,
        },
    )

    # Guard A: Inline failover on a peer-answer turn suppresses _notify_user_of_model_failover.
    from dataclasses import replace as _dc_replace

    notify_mock = AsyncMock()
    pause_query_mock = AsyncMock()
    agent.turn_executor._notify_user_of_model_failover = notify_mock  # type: ignore[method-assign]
    agent.turn_executor.effects = _dc_replace(
        agent.turn_executor.effects,
        handle_provider_failure=AsyncMock(
            return_value=SimpleNamespace(
                retry_inline=True,
                from_candidate=SimpleNamespace(key="primary"),
                to_candidate=SimpleNamespace(key="fallback"),
                selection_reason="rate_limit",
            )
        ),
        send_runtime_pause_query=pause_query_mock,
    )
    retried = await agent.turn_executor._recover_after_provider_failure(
        error=RuntimeError("429"),
        task_id="sub_b1",
        tool_calls_started=False,
        msg_content=peer_q,
        msg_header=peer_hdr,
        msg_meta=peer_meta,
        tool_call_limit_handler=None,
    )
    assert retried is True
    notify_mock.assert_not_awaited()

    # Guard B: ContextBudgetExceededError during a peer-answer turn bound to held task sub_b2 with
    # user_guided budget policy enabled must re-raise without sending any pause query.
    pause_subtask_mock = AsyncMock()
    agent.turn_executor.effects = _dc_replace(
        agent.turn_executor.effects,
        send_paused_subtask_response=pause_subtask_mock,
    )
    guard_meta_rec, guard_wl_changes = build_trusted_peer_question_metadata_and_ledger_changes(
        question_id="pq_guard_1",
        root_task_id=root_id,
        asking_task_id="sub_a",
        sender_agent_id="worker_a",
        peer_edge=peer_meta.peer_edge or {},
        local_task_id="sub_b2",
    )
    if guard_wl_changes is not None:
        WorkLedger(repository=tm.runtime_state_store, team_id=TEAM, owner_agent_id="worker_b").apply_changes(
            guard_wl_changes, durable=True
        )
    cache_trusted_peer_question_metadata(agent, guard_meta_rec)
    agent.turn_executor._assemble_context_with_recovery = AsyncMock(  # type: ignore[method-assign]
        side_effect=ContextBudgetExceededError(
            "budget exceeded",
            estimated_tokens=50000,
            hard_limit_tokens=40000,
            max_context_tokens=40000,
            reserved_output_tokens=2000,
            source_lengths={"prompt": 50000},
        )
    )
    from custom_agents._ports import TURN_CONTEXT_PORT

    with TURN_CONTEXT_PORT.require().task_work("sub_b2") as work, pytest.raises(ContextBudgetExceededError):
        work.peer_answer_turn = True
        await agent.process_llm_interaction(
            msg_content=peer_q,
            msg_header=peer_hdr,
            msg_meta=peer_meta,
        )
    pause_query_mock.assert_not_awaited()
    pause_subtask_mock.assert_not_awaited()

    # Guard C: Peer task.answer is accepted while asking task sub_b1 is open, and refused with
    # event=agent_peer_answer_task_closed once sub_b1 reaches terminal state COMPLETED.
    tm.add_task_query(
        "sub_b1",
        TaskQuery(
            task_query_id="pq_closed_asker",
            parent_task_id="sub_b1",
            query_type=MessageMetaType.REQUEST,
            message="Question before close",
        ),
    )
    agent.peer_exchange_ledger.record_question(
        root_task_id=root_id,
        question_id="pq_closed_asker",
        sender_agent_id="worker_b",
        sender_agent_type=type_a,
        target_agent_id="worker_a",
        target_agent_type=type_a,
        question_text="Question before close",
        purpose="input",
        topology="same_type_peers",
    )
    bridge, capture = _make_real_peer_bridge(
        tmp_path,
        db_name="bridge_guards.db",
        agent_id="worker_b",
        identity=fx["w_b"],
        runtime_state_store=tm.runtime_state_store,
        team_view_reader=team_view,
        task_info_lookup=tm.get_task_info,
    )
    handler = AgentBridgeSetupAndEscalationHandler(
        SimpleNamespace(
            agent=agent,
            team_id=TEAM,
            agent_id="worker_b",
            is_lead=False,
            logger=agent.logger,
            team_custody_repo=_peer_custody_repo(root_id),
            replay_ledger=SimpleNamespace(lookup=lambda _k: None, record_standalone=lambda _a: ReplayStatus.NEW),
            person_resolver=lambda _r: None,
            bridge=bridge,
            resolve_team_lead_id=lambda: "lead_1",
        ),
        custody_coordinator=SimpleNamespace(has_pending_pre_adoption_takeover=lambda _tid: False),
        on_admitted=lambda: None,
    )
    late_ans = _sign_and_verify_frame(
        fx,
        identity=fx["w_a"],
        agent="worker_a",
        kind="task.answer",
        target_agent="worker_b",
        body={
            "question_id": "pq_closed_asker",
            "task_id": "sub_b1",
            "text": "Too late",
            "peer_edge": {
                "root_task_id": root_id,
                "topology": "same_type_peers",
                "sender_agent_type": type_a,
                "target_agent_type": type_a,
            },
        },
    )
    decoded_late = decode_task_answer_envelope(late_ans, receiver_agent_id="worker_b")
    # Control: before sub_b1 closes, this exact peer task.answer passes every validation check.
    handler.validate_task_answer(late_ans, decoded_late)

    tm.update_main_task_state("sub_b1", ProgressState.COMPLETED, now_iso)
    caplog.clear()
    with caplog.at_level(logging.WARNING), pytest.raises(DeliveryRefused, match="not_holder"):
        handler.validate_task_answer(late_ans, decoded_late)
    assert "event=agent_peer_answer_task_closed" in caplog.text

    # Guard D: send_task_answer with peer_edge skips outbound WorkLedger write for the asker's task_id.
    outbound_ledger_spy = AsyncMock()
    bridge._apply_outbound_registry_ledger_effect = outbound_ledger_spy  # type: ignore[method-assign]
    await bridge.send_task_answer(
        recipient_agent_id="worker_a",
        question_id="pq_skip_ledger",
        task_id="sub_a_foreign",
        text="Peer answer",
        peer_edge={
            "root_task_id": root_id,
            "topology": "same_type_peers",
            "sender_agent_type": type_a,
            "target_agent_type": type_a,
        },
    )
    outbound_ledger_spy.assert_not_awaited()
    ledger = WorkLedger(repository=tm.runtime_state_store, team_id=TEAM, owner_agent_id="worker_b")
    assert ledger.get_label_by_record_id(
        label_kind=LABEL_KIND_QUESTION, record_id="pq_skip_ledger", task_id="sub_a_foreign"
    ) is None

    # Guard E: Custody-close ledger discard clears peer_exchange_ledger when last local task for root closes,
    #          and preserves entries while a sibling task for the same root stays open.
    agent.peer_exchange_ledger.record_question(
        root_task_id=root_id,
        question_id="pq_cust_close_1",
        sender_agent_id="worker_a",
        sender_agent_type=type_a,
        target_agent_id="worker_b",
        target_agent_type=type_a,
        question_text="Keep until last local task closes",
        purpose="input",
        topology="same_type_peers",
    )
    custody_coord = Protocol1CustodyCoordinator(
        agent_id="worker_b",
        task_manager=tm,
        on_timeout_handback=AsyncMock(),
    )
    # Closing sub_b1 while sub_b2 is still open under root_id keeps ledger entries.
    custody_coord.record_task_closed("sub_b1")
    assert agent.peer_exchange_ledger.has_entries(root_id) is True
    # Closing sub_b2 (the last open local task under root_id) discards the root's peer ledger.
    tm.update_main_task_state("sub_b2", ProgressState.COMPLETED, now_iso)
    custody_coord.record_task_closed("sub_b2")
    assert agent.peer_exchange_ledger.has_entries(root_id) is False


@pytest.mark.asyncio
async def test_peer_question_crash_right_after_admit_survives_restart_and_answers(
    tmp_path: Path,
) -> None:
    """Crash immediately after admit_with_replay commits preserves durable peer metadata so restored inbox still answers."""

    from unittest.mock import MagicMock, patch

    from custom_agents.strands_agent import UniversalAgent
    from custom_agents.structured_llm_messages import ModelWorkerTurnDecision
    from custom_agents.task_message_runtime import _handle_task_query_message
    from custom_messages.enums import ProgressState
    from strands.agent.agent_result import AgentResult

    fx = _build_peer_trust_fixture()
    type_a = fx["type_a"]
    root_id = "root_peer_crash_atomic"
    now_iso = format_timestamp(NOW)
    team_view = _PeerTeamView({"lead_1": "lead", "worker_a": "worker", "worker_b": "worker"})
    db_file = str(tmp_path / "worker_crash_atomic.db")

    def _build_worker_instance() -> tuple[UniversalAgent, TaskManager, Any, _CaptureJS]:
        tm = TaskManager(db_path=db_file)
        with (
            patch("custom_agents.strands_agent.Agent"),
            patch(
                "custom_agents.strands_agent.UniversalAgent.configure_model",
                return_value=_approx_model(),
            ),
        ):
            ag = UniversalAgent(
                id="worker_b",
                name="worker_b",
                role="Worker",
                tools=[],
                team_id=TEAM,
                named_agent_type=type_a,
                is_team_lead=False,
                task_manager=tm,
                instance_root=str(tmp_path / "instance_crash_atomic"),
            )
        tm.set_owner_identity("worker_b", "worker_b", TEAM, type_a)
        bridge, capture = _make_real_peer_bridge(
            tmp_path,
            db_name="bridge_crash_atomic.db",
            agent_id="worker_b",
            identity=fx["w_b"],
            runtime_state_store=tm.runtime_state_store,
            team_view_reader=team_view,
            task_info_lookup=tm.get_task_info,
        )
        ag.protocol1.work_bridge = bridge
        return ag, tm, bridge, capture

    # First process: hold open local task sub_b and simulate a crash immediately after
    # admit_with_replay commits (before in-memory peer_ledger or _on_admitted runs).
    agent1, tm1, bridge1, _cap1 = _build_worker_instance()
    tm1.runtime_state_store.save_task_runtime(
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
                    conversation_id="conv_crash_atomic",
                    status="open",
                    created_at=now_iso,
                    updated_at=now_iso,
                ),
            )
        ),
    )
    tm1.add_task(
        Task(
            task_id="sub_b",
            parent_task_id=root_id,
            task_type=MessageMetaType.REQUEST,
            problem_statement="Inspect parser branch",
            worker_handoff_packet=WorkerHandoffPacketV1(
                root_task_id=root_id,
                parent_task_id=root_id,
                intent_version=1,
                domain_profile="coding",
                contract_summary="Intent: Fix parser",
            ),
        ),
        MessageHeader(from_agent_id="lead_1", to_routing_path="worker_b"),
        MessageMeta(conversation_id="conv_crash_atomic", requester_type=RequesterType.AGENT_REQUESTER),
        owner_person_id="person_alice",
    )
    assert tm1.get_next_task_to_process() == "sub_b"
    tm1.update_main_task_state("sub_b", ProgressState.WAITING, now_iso)
    tm1.runtime_snapshot_coordinator._persist_runtime_state()

    def _crash_after_commit(*_a: Any, **_kw: Any) -> None:
        raise RuntimeError("simulated crash right after admit_with_replay")

    agent1.peer_exchange_ledger.record_question = _crash_after_commit  # type: ignore[method-assign]
    handler1 = AgentBridgeSetupAndEscalationHandler(
        SimpleNamespace(
            agent=agent1,
            team_id=TEAM,
            agent_id="worker_b",
            is_lead=False,
            logger=agent1.logger,
            team_custody_repo=_peer_custody_repo(root_id),
            replay_ledger=SimpleNamespace(lookup=lambda _k: None, record_standalone=lambda _a: ReplayStatus.NEW),
            person_resolver=lambda _r: None,
            bridge=bridge1,
            resolve_team_lead_id=lambda: "lead_1",
        ),
        custody_coordinator=SimpleNamespace(has_pending_pre_adoption_takeover=lambda _tid: False),
        on_admitted=lambda: None,
    )
    q = _sign_and_verify_frame(
        fx,
        identity=fx["w_a"],
        agent="worker_a",
        kind="task.question",
        target_agent="worker_b",
        body={
            "question_id": "pq_crash_atomic_1",
            "task_id": "sub_a",
            "sequence": 1,
            "text": "Still survive crash?",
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
    with pytest.raises(RuntimeError, match="simulated crash right after admit_with_replay"):
        await handler1.handle_task_question(
            decode_agent_task_question(q, receiver_agent_id="worker_b"),
            q,
            _replay("m_crash_atomic_1"),
        )

    # Simulate restart: wipe in-memory cache and spin up a fresh worker instance against the same SQLite DB.
    clear_trusted_peer_question_cache_for_agent(agent1)
    agent2, tm2, bridge2, capture2 = _build_worker_instance()
    tm2.runtime_snapshot_coordinator.restore_runtime_state()
    assert await agent2.deferred_inbox.restore() is True
    assert len(agent2.deferred_inbox) == 1

    # Redelivering the same frame returns DUPLICATE without losing the atomically stored metadata.
    handler2 = AgentBridgeSetupAndEscalationHandler(
        SimpleNamespace(
            agent=agent2,
            team_id=TEAM,
            agent_id="worker_b",
            is_lead=False,
            logger=agent2.logger,
            team_custody_repo=_peer_custody_repo(root_id),
            replay_ledger=SimpleNamespace(lookup=lambda _k: None, record_standalone=lambda _a: ReplayStatus.NEW),
            person_resolver=lambda _r: None,
            bridge=bridge2,
            resolve_team_lead_id=lambda: "lead_1",
        ),
        custody_coordinator=SimpleNamespace(has_pending_pre_adoption_takeover=lambda _tid: False),
        on_admitted=lambda: None,
    )
    assert await handler2.handle_task_question(
        decode_agent_task_question(q, receiver_agent_id="worker_b"),
        q,
        _replay("m_crash_atomic_1"),
    ) is ReplayStatus.DUPLICATE

    # Drain the restored inbox: durable peer metadata survived the crash, so the worker runs
    # the worker_peer model turn and publishes the signed task.answer.
    model_called = 0

    async def _answer_after_restart(turn: Any) -> None:
        nonlocal model_called
        model_called += 1
        assert turn.is_peer_answer_turn is True
        turn.result = AgentResult(
            stop_reason="end_turn",
            message={"role": "assistant", "content": [{"text": "Recovered answer"}]},
            metrics=MagicMock(),
            state={},
            structured_output=ModelWorkerTurnDecision.model_validate(
                {
                    "summary_for_history": "Answered colleague after crash recovery",
                    "actions": [
                        {
                            "action_type": "task_query",
                            "task_query": {"query_type": "response", "message": "Recovered answer"},
                        }
                    ],
                }
            ),
        )

    agent2.turn_executor._invoke_model = _answer_after_restart  # type: ignore[method-assign]

    async def _dispatch2(env: MessageEnvelope) -> None:
        await _handle_task_query_message(agent2, env.msg_content, env.msg_header, env.msg_meta)

    await agent2.deferred_inbox.drain(dispatch=_dispatch2, available=lambda: True)
    assert model_called == 1
    assert len(agent2.deferred_inbox) == 0
    assert len(capture2.published) == 1
    raw_ans = json.loads(capture2.published[0][1].decode("utf-8"))
    assert raw_ans["kind"] == "task.answer"
    assert raw_ans["body"]["question_id"] == "pq_crash_atomic_1"
    assert raw_ans["body"]["text"] == "Recovered answer"

