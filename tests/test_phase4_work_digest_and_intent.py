"""Deterministic tests for Phase 4 Step 3 (A3):
- Every-turn bounded ``Your Work:`` digest in ``DefaultContextEngine`` across Task requests,
  worker ``TaskQuery`` turns (alongside full fenced question text — defect A3), steering /
  ``question.closed`` turns, and resumed turns;
- Retry-safe per-task cursor commit (C01: ``post_invocation`` commits ONLY when ``error is None``);
- Strict person scoping (C02) across digest, ``inspect_work_ledger``, and label resolution;
- Wait deadlines + OVERDUE markers, ``TeamViewReader.roster_agent`` availability, and
  ``Protocol1DurableOutboxRepository.count_pending``;
- Read-only Strands tool ``inspect_work_ledger`` registered in ``access_catalog`` at level ``read``;
- Label-based intent resolution in tool boundaries (``control_task_queue``, ``cancel_delegated_task``,
  ``inspect_user_attachment``), raw NATS/chat-ID rejection, and commit-before-show idempotent
  outbox ``action_id`` label allocation (C09).
"""

from __future__ import annotations

import json
import logging
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from access_catalog.catalog import load_catalog
from custom_agents.agent_runtime_state import (
    AgentProtocol1Collaborators,
    AgentRuntimeHousekeepingState,
    AgentWorkerPoolState,
)
from custom_agents.context_engine.base import ContextAssemblyRequest
from custom_agents.context_engine.default import (
    ContextEngineAdapters,
    DefaultContextEngine,
)
from custom_agents.label_intent import (
    LABEL_KIND_TASK,
    LabelIntentError,
    allocate_action_label_idempotent,
    is_forbidden_raw_transport_id,
    resolve_target_reference,
)
from custom_agents.runtime_state_store import RuntimeStateStore
from custom_agents.work_ledger import (
    LABEL_KIND_ATTACHMENT,
    LABEL_KIND_QUESTION,
    LABEL_KIND_REPORT,
    LABEL_KIND_SUBTASK,
    WorkLedger,
    WorkLedgerChanges,
    WorkLedgerEventAppend,
    WorkLedgerWaitUpsert,
)
from storage.work_ledger_types import LedgerVisibilityScope
from custom_agents.work_ledger_digest import (
    MAX_DIGEST_CHARS,
    build_work_ledger_digest,
    build_work_ledger_digest_for_agent,
)
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import Task, TaskQuery
from custom_messages.enums import MessageMetaType, ProgressState
from custom_tools.providers.task_queue import control_task_queue
from custom_tools.providers.work_ledger import inspect_work_ledger
from custom_tools.providers.worker_pools import cancel_delegated_task
from custom_tools.runtime_context import set_agent_ref, task_work
from custom_tools.user_attachment_tools import inspect_user_attachment
from storage.config import SqliteStorageSettings, StorageSettings
from storage.protocol1_durable_repository import (
    NewDurableOutboxEntry,
    Protocol1DurableOutboxRepository,
)


@contextmanager
def _bound_tool_context(agent: Any, *, task_id: str) -> Any:
    set_agent_ref(agent)
    try:
        with task_work(task_id):
            yield
    finally:
        set_agent_ref(None)


def _sqlite_settings(tmp_path: Path, name: str) -> StorageSettings:
    return StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / name)))


def _make_context_engine(
    *,
    agent_id: str,
    ledger_adapter: Any,
    verified_person: str | None = "person-a",
) -> DefaultContextEngine:
    fake_tm = SimpleNamespace(render_earlier_turn_work_markdown=lambda *_a, **_k: "", render_task_query_history_markdown=lambda *_a, **_k: "", render_execution_digest_markdown=lambda *_a, **_k: "", summarize_task_history_markdown=lambda *_a, **_k: "", render_task_runtime_timing_markdown=lambda *_a, **_k: "", get_task_info=lambda _tid: None, runtime_operations_coordinator=SimpleNamespace(resolve_root_task_id=lambda tid: tid))
    adapters = ContextEngineAdapters(
        build_request_time_context=lambda _m: "",
        build_request_conversation_context=lambda _m, _t: "",
        build_team_routing_prompt_context=lambda: "",
        verified_person_of=lambda _m: verified_person,
        build_work_ledger_digest=ledger_adapter,
    )
    return DefaultContextEngine(
        agent_id=agent_id,
        logger=logging.getLogger("test.a3.context"),
        task_manager=fake_tm,
        conversation_store=None,
        conversation_compactor=None,
        system_prompt="Test system prompt",
        model=SimpleNamespace(count_tokens=lambda messages, **_: max(1, len(str(messages)) // 4)),
        adapters=adapters,
    )


def test_your_work_digest_appears_on_every_turn_type_including_worker_task_query_defect_a3(
    tmp_path: Path,
) -> None:
    """Every turn type (Task request, worker TaskQuery with full fenced question text,
    steering/question.closed response, and resumed turn) receives the Your Work digest."""

    store = RuntimeStateStore(db_path=str(tmp_path / "turns.db"))
    ledger = WorkLedger(repository=store, team_id="team-1", owner_agent_id="worker-1")
    ledger.register_task(
        task_id="sub-1",
        root_task_id="root-1",
        person_ref="person-a",
        intent_version=2,
        intent_text="Compile EU compliance brief",
    )
    ledger.allocate_label(
        task_id="sub-1",
        label_kind=LABEL_KIND_QUESTION,
        record_id="q-1",
        summary="Clarify filing cutoff date",
    )

    scope = LedgerVisibilityScope(
        verified_person_ref="person-a",
        is_team_lead=False,
        current_task_id="sub-1",
        current_root_task_id="root-1",
    )
    engine = _make_context_engine(
        agent_id="worker-1",
        ledger_adapter=lambda req: build_work_ledger_digest(
            ledger, scope=scope, execution_task_id=req.execution_task_id
        ),
    )
    header = MessageHeader(
        from_agent_id="lead-1",
        to_routing_path="worker-1",
        agent_signature="",
        verified_issuer_kind="agent",
    )
    meta = MessageMeta()

    # (a) Task(REQUEST) turn
    req_task = ContextAssemblyRequest(
        incoming_content=Task(
            task_id="sub-1",
            parent_task_id="root-1",
            task_type=MessageMetaType.REQUEST,
            problem_statement="Compile EU compliance brief",
        ),
        incoming_header=header,
        incoming_meta=meta,
        identity_meta=meta,
        incoming_message_json="{}",
        execution_task_id="sub-1",
    )
    asm_task = engine.assemble(req_task)
    assert "Your Work:" in asm_task.prompt
    assert "Current task: T1 [open] | intent v2" in asm_task.prompt
    assert "Q1 [open]: Clarify filing cutoff date" in asm_task.prompt

    # (b) Worker TaskQuery(REQUEST) turn — closes defect A3: BOTH Your Work digest AND full fenced question text!
    req_query = ContextAssemblyRequest(
        incoming_content=TaskQuery(
            task_query_id="q-from-lead",
            query_type=MessageMetaType.REQUEST,
            message="Which exact EU directive version did you check?",
            parent_task_id="sub-1",
        ),
        incoming_header=header,
        incoming_meta=meta,
        identity_meta=meta,
        incoming_message_json="{}",
        execution_task_id="sub-1",
    )
    asm_query = engine.assemble(req_query)
    assert "Your Work:" in asm_query.prompt
    assert "Current task: T1 [open] | intent v2" in asm_query.prompt
    assert "Which exact EU directive version did you check?" in asm_query.prompt
    assert "<<<BEGIN" in asm_query.prompt

    # (c) Steering / question.closed TaskQuery(RESPONSE) turn
    req_closed = ContextAssemblyRequest(
        incoming_content=TaskQuery(
            task_query_id="q-1",
            query_type=MessageMetaType.RESPONSE,
            message="<<<BEGIN QUESTION CLOSED>>>\n> Question Q1 ended without an answer (reason: expired).\n<<<END QUESTION CLOSED>>>",
            parent_task_id="sub-1",
        ),
        incoming_header=header,
        incoming_meta=meta,
        identity_meta=meta,
        incoming_message_json="{}",
        execution_task_id="sub-1",
    )
    asm_closed = engine.assemble(req_closed)
    assert "Your Work:" in asm_closed.prompt
    assert "QUESTION CLOSED" in asm_closed.prompt

    # (d) Resumed / isolated recovery turn
    req_resumed = ContextAssemblyRequest(
        incoming_content=Task(
            task_id="sub-1",
            parent_task_id="root-1",
            task_type=MessageMetaType.REQUEST,
            problem_statement="Resume after pause",
        ),
        incoming_header=header,
        incoming_meta=meta,
        identity_meta=meta,
        incoming_message_json="{}",
        execution_task_id="sub-1",
        isolated_recovery_task=True,
        recovery_attempt=1,
    )
    asm_resumed = engine.assemble(req_resumed)
    assert "Your Work:" in asm_resumed.prompt
    assert "Current task: T1 [open]" in asm_resumed.prompt


def test_retry_safe_per_task_digest_cursor_commit_c01(tmp_path: Path) -> None:
    """C01: Failed turns (post_invocation with error!=None) NEVER advance digest_cursor_seq,
    so retries see the exact same changes; succeeding advances ONLY the executing task's cursor."""

    store = RuntimeStateStore(db_path=str(tmp_path / "cursor.db"))
    ledger = WorkLedger(repository=store, team_id="team-1", owner_agent_id="lead-1")
    ledger.register_task(task_id="root-1", root_task_id="root-1", person_ref="person-a")
    ledger.register_task(task_id="root-2", root_task_id="root-2", person_ref="person-a")
    ledger.apply_changes(
        WorkLedgerChanges(
            events=(
                WorkLedgerEventAppend(
                    event_id="ev-1",
                    task_id="root-1",
                    root_task_id="root-1",
                    person_ref="person-a",
                    kind="ledger.fact",
                    effect="fact_recorded",
                    summary="Worker-1 claimed S1",
                ),
                WorkLedgerEventAppend(
                    event_id="ev-2",
                    task_id="root-2",
                    root_task_id="root-2",
                    person_ref="person-a",
                    kind="ledger.fact",
                    effect="fact_recorded",
                    summary="Worker-2 claimed S2",
                ),
            )
        ),
        durable=True,
    )

    def _adapter(req: ContextAssemblyRequest) -> Any:
        scope = LedgerVisibilityScope(
            verified_person_ref="person-a",
            is_team_lead=True,
            current_task_id=req.execution_task_id,
            current_root_task_id=req.execution_task_id,
        )
        return build_work_ledger_digest(ledger, scope=scope, execution_task_id=req.execution_task_id)

    engine = _make_context_engine(agent_id="lead-1", ledger_adapter=_adapter)
    header = MessageHeader(from_agent_id="edge-1", to_routing_path="lead-1", agent_signature="")
    meta = MessageMeta()

    req_t1 = ContextAssemblyRequest(
        incoming_content=Task(task_id="root-1", task_type=MessageMetaType.REQUEST, problem_statement="Run T1"),
        incoming_header=header,
        incoming_meta=meta,
        identity_meta=meta,
        incoming_message_json="{}",
        execution_task_id="root-1",
    )

    # Turn 1 for T1 fails (e.g. context_length_exceeded) -> cursor MUST stay at 0!
    asm1 = engine.assemble(req_t1)
    assert "Changes since last turn:" in asm1.prompt
    assert "Worker-1 claimed S1" in asm1.prompt
    engine.post_invocation(req_t1, asm1, error=RuntimeError("context_length_exceeded"))
    t1_after_fail = ledger.get_task("root-1")
    assert t1_after_fail is not None and t1_after_fail.digest_cursor_seq == 0

    # Retry for T1 sees the EXACT same uncommitted change!
    asm_retry = engine.assemble(req_t1)
    assert "Worker-1 claimed S1" in asm_retry.prompt
    engine.post_invocation(req_t1, asm_retry, error=None)
    t1_after_ok = ledger.get_task("root-1")
    t2_after_t1 = ledger.get_task("root-2")
    assert t1_after_ok is not None and t1_after_ok.digest_cursor_seq == 2
    # Parallel task T2's cursor was NOT touched!
    assert t2_after_t1 is not None and t2_after_t1.digest_cursor_seq == 0

    # Next turn for T1 with no new events has no "Changes since last turn:" section
    asm_t1_next = engine.assemble(req_t1)
    assert "Changes since last turn:" not in asm_t1_next.prompt

    # Parallel task T2 still sees its own unseen event!
    req_t2 = ContextAssemblyRequest(
        incoming_content=Task(task_id="root-2", task_type=MessageMetaType.REQUEST, problem_statement="Run T2"),
        incoming_header=header,
        incoming_meta=meta,
        identity_meta=meta,
        incoming_message_json="{}",
        execution_task_id="root-2",
    )
    asm_t2 = engine.assemble(req_t2)
    assert "Changes since last turn:" in asm_t2.prompt
    assert "Worker-2 claimed S2" in asm_t2.prompt


def test_digest_person_scoping_deadlines_overdue_roster_availability_and_outbox_count(
    tmp_path: Path,
) -> None:
    """Verify strict person scoping (C02), wait deadlines + OVERDUE, owed answers,
    TeamViewReader.roster_agent availability, outbox count_pending, and bounded size."""

    db_path = str(tmp_path / "digest_full.db")
    settings = _sqlite_settings(tmp_path, "digest_full.db")
    store = RuntimeStateStore(db_path=db_path)
    outbox_repo = Protocol1DurableOutboxRepository(settings)
    now = datetime(2026, 12, 6, 12, 0, 0, tzinfo=timezone.utc)

    # Enqueue 2 pending outbox entries for lead-1
    for i in (1, 2):
        outbox_repo.enqueue(
            NewDurableOutboxEntry(
                message_id=f"01950000-0000-7000-8000-00000000000{i}",
                owner_scope="agent:lead-1",
                team_id="team-1",
                kind="task.request",
                primary_subject="work.team",
                primary_headers={},
                primary_frame_text="{}",
                primary_idempotency_key=f"idem-out-{i}",
                created_at_utc=now,
                next_attempt_at_utc=now,
                expires_at_utc=now + timedelta(hours=1),
                effective_expires_at_utc=now + timedelta(hours=1),
            )
        )

    ledger = WorkLedger(repository=store, team_id="team-1", owner_agent_id="lead-1")
    ledger.register_task(
        task_id="root-a",
        root_task_id="root-a",
        person_ref="person-a",
        deadline_at=(now - timedelta(minutes=5)).isoformat(),
    )
    ledger.register_task(
        task_id="root-b",
        root_task_id="root-b",
        person_ref="person-b",
        intent_text="SECRET PERSON B MERGER",
    )
    ledger.allocate_label(
        task_id="root-a",
        label_kind=LABEL_KIND_SUBTASK,
        record_id="sub-a1",
        summary="Analyze Q4 filings",
        metadata={"holder": "worker-1"},
    )
    ledger.allocate_label(
        task_id="root-b",
        label_kind=LABEL_KIND_SUBTASK,
        record_id="sub-b1",
        summary="SECRET PERSON B SUBTASK",
    )
    ledger.apply_changes(
        WorkLedgerChanges(
            wait_upserts=(
                WorkLedgerWaitUpsert(
                    wait_id="question:q-overdue",
                    task_id="root-a",
                    wait_kind="question",
                    target_id="q-overdue",
                    deadline_at=(now - timedelta(minutes=2)).isoformat(),
                    summary="Waiting for person-a confirmation",
                ),
                WorkLedgerWaitUpsert(
                    wait_id="owed_question:q-owed",
                    task_id="root-a",
                    wait_kind="owed_question",
                    target_id="q-owed",
                    deadline_at=(now + timedelta(minutes=15)).isoformat(),
                    summary="Worker-1 asked about schema",
                ),
                WorkLedgerWaitUpsert(
                    wait_id="question:q-b-secret",
                    task_id="root-b",
                    wait_kind="question",
                    target_id="q-b-secret",
                    summary="SECRET PERSON B WAIT",
                ),
            ),
            events=(
                WorkLedgerEventAppend(
                    event_id="ev-b-secret",
                    task_id="root-b",
                    root_task_id="root-b",
                    person_ref="person-b",
                    kind="ledger.fact",
                    effect="fact_recorded",
                    summary="SECRET PERSON B EVENT",
                ),
            ),
        ),
        durable=True,
    )

    fake_roster = {
        "worker-1": SimpleNamespace(display_name="Researcher", availability="offline"),
        "lead-1": SimpleNamespace(display_name="TeamLead", availability="available"),
    }
    fake_tv = SimpleNamespace(roster_agent=lambda aid: fake_roster.get(aid))

    scope_a = LedgerVisibilityScope(
        verified_person_ref="person-a",
        is_team_lead=True,
        current_task_id="root-a",
        current_root_task_id="root-a",
    )
    res = build_work_ledger_digest(
        ledger,
        scope=scope_a,
        execution_task_id="root-a",
        team_view_reader=fake_tv,
        outbox_repository=outbox_repo,
        outbox_owner_scope="agent:lead-1",
        requester_agent_id="worker-1",
        team_lead_id="lead-1",
        now=now,
    )
    assert "Your Work:" in res.text
    assert "OVERDUE" in res.text
    assert "Waiting on:" in res.text
    assert "Answers you owe:" in res.text
    assert "Worker-1 asked about schema" in res.text
    assert "Requester (Researcher): offline" in res.text
    assert "do not retry immediately" in res.text
    assert "Team lead (TeamLead): available" in res.text
    assert "Pending outbound messages in outbox: 2" in res.text
    assert "S1 [open, holder=worker-1]: Analyze Q4 filings" in res.text
    # C02: ZERO leakage of Person B!
    assert "SECRET PERSON B" not in res.text
    assert len(res.text) <= MAX_DIGEST_CHARS

    # Also verify strict max_chars truncation bound
    tiny = build_work_ledger_digest(
        ledger,
        scope=scope_a,
        execution_task_id="root-a",
        max_chars=220,
        now=now,
    )
    assert len(tiny.text) <= 220
    assert "inspect_work_ledger" in tiny.text


def test_inspect_work_ledger_catalog_registration_and_strict_scoped_lookup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify fn:work_ledger catalog registration (read, always_shown) and scoped lookup/refusals."""

    catalog = load_catalog()
    tool_entry = catalog.tools.get("fn:work_ledger")
    assert tool_entry is not None
    assert "agent_runtime" in tool_entry.tool_sets
    assert "standard" in tool_entry.tool_sets
    binding = catalog.functions.get("inspect_work_ledger")
    assert binding is not None
    assert binding.tool_id == "fn:work_ledger"
    assert binding.level is not None and binding.level.value == "read"

    store = RuntimeStateStore(db_path=str(tmp_path / "inspect.db"))
    ledger = WorkLedger(repository=store, team_id="team-1", owner_agent_id="lead-1")
    t1 = ledger.register_task(task_id="root-a", root_task_id="root-a", person_ref="person-a")
    t2 = ledger.register_task(task_id="root-b", root_task_id="root-b", person_ref="person-b")
    assert t1.label == "T1" and t2.label == "T2"
    ledger.allocate_label(
        task_id="root-a",
        label_kind=LABEL_KIND_SUBTASK,
        record_id="sub-a1",
        summary="Open subtask",
        metadata={"holder": "worker-1", "nats_subject": "work.agent.worker-1", "chat_id": "telegram:999"},
    )
    ledger.allocate_label(
        task_id="root-a",
        label_kind=LABEL_KIND_REPORT,
        record_id="rep-a1",
        summary="Draft report",
    )
    ledger.allocate_label(
        task_id="root-a",
        label_kind=LABEL_KIND_QUESTION,
        record_id="q-closed",
        summary="Closed question",
    )
    ledger.update_label_state(
        task_id="root-a",
        label_kind=LABEL_KIND_QUESTION,
        record_id="q-closed",
        state="answered",
    )
    ledger.allocate_label(
        task_id="root-b",
        label_kind=LABEL_KIND_SUBTASK,
        record_id="sub-b1",
        summary="Person B private subtask",
    )

    fake_agent = SimpleNamespace(
        id="lead-1",
        team_id="team-1",
        is_team_lead=True,
        task_manager=SimpleNamespace(runtime_state_store=store, runtime_operations_coordinator=SimpleNamespace(resolve_root_task_id=lambda tid: tid)),
        logger=logging.getLogger("test.inspect"),
        protocol1=AgentProtocol1Collaborators(),
        worker_pool_state=AgentWorkerPoolState(),
        runtime_housekeeping=AgentRuntimeHousekeepingState(),
    )
    monkeypatch.setattr("custom_agents.access_runtime.verified_person_id", lambda _a: "person-a")

    with _bound_tool_context(fake_agent, task_id="root-a"):
        # Empty label lists ONLY Person A's open work
        overview = json.loads(inspect_work_ledger())
        assert [t["label"] for t in overview["tasks"]] == ["T1"]
        assert {lbl["label"] for lbl in overview["labels"]} == {"S1", "R1"}
        assert "Person B" not in json.dumps(overview)
        # Raw NATS subject and chat_id scrubbed from metadata!
        s1_meta = next(lbl["metadata"] for lbl in overview["labels"] if lbl["label"] == "S1")
        assert s1_meta.get("holder") == "worker-1"
        assert "nats_subject" not in s1_meta
        assert "chat_id" not in s1_meta

        # Inspect by short label S1 and qualified T1.R1
        s1_detail = json.loads(inspect_work_ledger(label="S1"))
        assert s1_detail["item"]["label"] == "S1"
        assert s1_detail["item"]["summary"] == "Open subtask"
        r1_detail = json.loads(inspect_work_ledger(label="T1.R1"))
        assert r1_detail["item"]["label"] == "R1"

        # Closed label Q1 refused when include_closed=False, returned when include_closed=True
        q_closed_refused = json.loads(inspect_work_ledger(label="Q1", include_closed=False))
        assert q_closed_refused["error"] == "closed_label"
        q_closed_ok = json.loads(inspect_work_ledger(label="Q1", include_closed=True))
        assert q_closed_ok["item"]["label"] == "Q1"
        assert q_closed_ok["item"]["state"] == "answered"

        # Person B's T2 refused as unknown_label without confirming existence (C02)
        other_person = json.loads(inspect_work_ledger(label="T2"))
        assert other_person["error"] == "unknown_label"
        assert "T2" not in other_person["valid_open_labels"]

        # Raw NATS subject and chat ID refused
        raw_nats = json.loads(inspect_work_ledger(label="work.agent.worker-1"))
        assert raw_nats["error"] == "raw_transport_id_forbidden"
        raw_chat = json.loads(inspect_work_ledger(label="telegram:123456"))
        assert raw_chat["error"] == "raw_transport_id_forbidden"


@pytest.mark.asyncio
async def test_label_intent_resolution_tool_boundaries_and_idempotent_outbox_allocation_c09(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify label resolution at control_task_queue, cancel_delegated_task, inspect_user_attachment,
    raw NATS/chat-ID rejection, and idempotent outbox action_id label allocation (C09)."""

    assert is_forbidden_raw_transport_id("work.agent.worker-1")
    assert is_forbidden_raw_transport_id("svc.team.team-1.tasks")
    assert is_forbidden_raw_transport_id("chat:12345")
    assert is_forbidden_raw_transport_id("telegram:998877")
    assert not is_forbidden_raw_transport_id("T1")
    assert not is_forbidden_raw_transport_id("T1.S2")
    assert not is_forbidden_raw_transport_id("task_abc123")

    store = RuntimeStateStore(db_path=str(tmp_path / "intent.db"))
    ledger = WorkLedger(repository=store, team_id="team-1", owner_agent_id="lead-1")
    ledger.register_task(task_id="root-1", root_task_id="root-1", person_ref="person-a")
    ledger.register_task(task_id="root-2", root_task_id="root-2", person_ref="person-a")
    ledger.allocate_label(
        task_id="root-1",
        label_kind=LABEL_KIND_ATTACHMENT,
        record_id="att-pdf-1",
        summary="report.pdf",
    )

    class _SyncOps:
        async def run(self, fn: Any, *args: Any, **kwargs: Any) -> Any:
            return fn(*args, **kwargs)

    fake_tm = SimpleNamespace(
        runtime_state_store=store,
        operations_runtime=_SyncOps(),
        task_state=SimpleNamespace(subtask_to_parent_map={"child-sub-1": "root-1"}),
        get_task_info=lambda tid: SimpleNamespace(owner_person_id="person-a")
        if tid in {"root-1", "root-2", "child-sub-1"}
        else None,
        get_parent_task_id=lambda tid: "root-1" if tid == "child-sub-1" else None,
        is_terminal_state=lambda st: st == ProgressState.CANCELLED,
        runtime_operations_coordinator=SimpleNamespace(
            resolve_root_task_id=lambda tid: "root-1" if tid == "child-sub-1" else tid
        ),
    )
    fake_agent = SimpleNamespace(
        id="lead-1",
        name="TeamLead",
        team_id="team-1",
        is_team_lead=True,
        task_manager=fake_tm,
        logger=logging.getLogger("test.intent"),
        protocol1=AgentProtocol1Collaborators(),
        worker_pool_state=AgentWorkerPoolState(),
        runtime_housekeeping=AgentRuntimeHousekeepingState(),
    )
    monkeypatch.setattr("custom_agents.access_runtime.verified_person_id", lambda _a: "person-a")

    # C09: Commit-before-show idempotent label allocation keyed by outbox action_id
    s1_first = allocate_action_label_idempotent(
        fake_agent,
        task_id="root-1",
        label_kind=LABEL_KIND_SUBTASK,
        record_id="child-sub-1",
        idempotency_key="outbox:act-del-1",
        summary="Research EU law",
        durable=True,
    )
    s1_retry = allocate_action_label_idempotent(
        fake_agent,
        task_id="root-1",
        label_kind=LABEL_KIND_SUBTASK,
        record_id="child-sub-1",
        idempotency_key="outbox:act-del-1",
        summary="Research EU law",
        durable=True,
    )
    assert s1_first is not None and s1_retry is not None
    assert s1_first.label == "S1" and s1_retry.label == "S1"

    q1_first = allocate_action_label_idempotent(
        fake_agent,
        task_id="root-1",
        label_kind=LABEL_KIND_QUESTION,
        record_id="q-act-1",
        idempotency_key="outbox:act-q-1",
        summary="Confirm region?",
        durable=True,
    )
    q1_retry = allocate_action_label_idempotent(
        fake_agent,
        task_id="root-1",
        label_kind=LABEL_KIND_QUESTION,
        record_id="q-act-1",
        idempotency_key="outbox:act-q-1",
        summary="Confirm region?",
        durable=True,
    )
    assert q1_first is not None and q1_retry is not None
    assert q1_first.label == "Q1" and q1_retry.label == "Q1"

    with _bound_tool_context(fake_agent, task_id="root-1"):
        # Direct resolve_target_reference checks
        assert resolve_target_reference(fake_agent, "T2", expected_kind=LABEL_KIND_TASK) == "root-2"
        assert resolve_target_reference(fake_agent, "S1", expected_kind=LABEL_KIND_SUBTASK) == "child-sub-1"
        assert resolve_target_reference(fake_agent, "T1.S1", expected_kind=LABEL_KIND_SUBTASK) == "child-sub-1"
        assert resolve_target_reference(fake_agent, "A1", expected_kind=LABEL_KIND_ATTACHMENT) == "att-pdf-1"

        with pytest.raises(LabelIntentError) as kind_exc:
            resolve_target_reference(fake_agent, "Q1", expected_kind=LABEL_KIND_SUBTASK)
        assert kind_exc.value.code == "wrong_kind"
        assert "S1" in kind_exc.value.valid_labels

        with pytest.raises(LabelIntentError) as raw_exc:
            resolve_target_reference(fake_agent, "work.team.tasks", expected_kind=LABEL_KIND_SUBTASK)
        assert raw_exc.value.code == "raw_transport_id_forbidden"
        assert "S1" in raw_exc.value.valid_labels

        # Tool boundary 1: control_task_queue rejects raw NATS subject & resolves T2 -> root-2
        monkeypatch.setattr("custom_tools.providers.task_queue._private_user_scope", lambda _a, **_k: ("person-a", None))
        monkeypatch.setattr("custom_tools.providers.task_queue.verified_context_id", lambda _a: "req-1")
        captured_prepare: list[str] = []

        def _fake_prepare(_agent: Any, tid: str, *_args: Any) -> Any:
            captured_prepare.append(tid)
            return SimpleNamespace(state=ProgressState.PAUSED)

        monkeypatch.setattr("custom_tools.providers.task_queue._prepare_control", _fake_prepare)
        raw_q_res = json.loads(await control_task_queue("work.agent.lead-1", "pause", "Wait"))
        assert raw_q_res["code"] == "raw_transport_id_forbidden"
        assert "T1" in raw_q_res["valid_labels"]

        ok_q_res = json.loads(await control_task_queue("T2", "pause", "Hold T2"))
        assert captured_prepare == ["root-2"]
        assert ok_q_res["task_id"] == "root-2"

        # Tool boundary 2: cancel_delegated_task rejects raw chat ID & resolves S1 -> child-sub-1
        raw_c_res = json.loads(await cancel_delegated_task("telegram:555111", "No longer needed"))
        assert raw_c_res["code"] == "raw_transport_id_forbidden"
        assert "S1" in raw_c_res["valid_labels"]

        async def _fake_current_req(_a: Any) -> tuple[str, None]:
            return "root-1", None

        monkeypatch.setattr("custom_tools.providers.worker_pools._current_request", _fake_current_req)
        fake_tm.get_task_info = lambda tid: SimpleNamespace(state=ProgressState.CANCELLED) if tid == "child-sub-1" else None
        ok_c_res = json.loads(await cancel_delegated_task("S1", "No longer needed"))
        assert ok_c_res["task_id"] == "child-sub-1"

        # Tool boundary 3: inspect_user_attachment rejects raw NATS subject & resolves A1 -> att-pdf-1
        raw_a_res = inspect_user_attachment(attachment_id="svc.team.t1.blobs")
        assert raw_a_res["status"] == "raw_transport_id_forbidden"

        seen_att_ids: list[str] = []

        def _fake_source(att_id: str, path: str) -> dict[str, Any]:
            seen_att_ids.append(att_id)
            return {"status": "intercepted", "attachment_id": att_id}

        monkeypatch.setattr("custom_tools.user_attachment_tools._source", _fake_source)
        ok_a_res = inspect_user_attachment(attachment_id="A1")
        assert seen_att_ids == ["att-pdf-1"]
        assert ok_a_res["attachment_id"] == "att-pdf-1"

    # Also verify build_work_ledger_digest_for_agent fails closed when verified person and task_id are missing
    empty_req = SimpleNamespace(
        identity_meta=MessageMeta(),
        execution_task_id=None,
        incoming_header=None,
    )
    assert build_work_ledger_digest_for_agent(fake_agent, empty_req).text == ""


def test_c30_new_task_cursor_anchoring_newest_first_display_and_sql_scoped_events_past_450_other_person_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C30: (1) A new task after a closed request with 150 events starts at cursor=150 so old
    events never show as fresh changes, while same-tx events stay visible and >10 new events
    show the newest 10 of total_count; (2) >450 other-person events ahead of Person A's event
    never hide Person A's change; (3) inspect_work_ledger returns newest-first events."""

    store = RuntimeStateStore(db_path=str(tmp_path / "c30.db"))
    ledger = WorkLedger(repository=store, team_id="team-1", owner_agent_id="lead-1")

    # Scenario 1: Closed request old-1 with 150 events for person-a
    ledger.register_task(task_id="old-1", root_task_id="old-1", person_ref="person-a")
    old_events = tuple(
        WorkLedgerEventAppend(
            event_id=f"ev-old-{i}",
            task_id="old-1",
            root_task_id="old-1",
            person_ref="person-a",
            kind="ledger.fact",
            effect="fact_recorded",
            summary=f"old event {i}",
        )
        for i in range(150)
    )
    ledger.apply_changes(WorkLedgerChanges(events=old_events), durable=True)
    ledger.close_task(task_id="old-1", terminal_state="completed", durable=True)

    # New request new-1 created for person-a -> cursor anchors at 150, NOT 0!
    new_task = ledger.register_task(task_id="new-1", root_task_id="new-1", person_ref="person-a")
    assert new_task.digest_cursor_seq == 150

    scope_a_new = LedgerVisibilityScope(
        verified_person_ref="person-a",
        is_team_lead=True,
        current_task_id="new-1",
        current_root_task_id="new-1",
    )
    turn0 = build_work_ledger_digest(ledger, scope=scope_a_new, execution_task_id="new-1")
    assert "old event" not in turn0.text
    assert "Changes since last turn" not in turn0.text
    assert turn0.commit is None

    # Same-transaction task upsert + initial event stays visible on Turn 0!
    from storage.work_ledger_sql import WorkLedgerTaskUpsert

    ledger.apply_changes(
        WorkLedgerChanges(
            task_upserts=(
                WorkLedgerTaskUpsert(task_id="new-same-tx", root_task_id="new-same-tx", person_ref="person-a"),
            ),
            events=(
                WorkLedgerEventAppend(
                    event_id="ev-same-tx-0",
                    task_id="new-same-tx",
                    root_task_id="new-same-tx",
                    person_ref="person-a",
                    kind="ledger.fact",
                    effect="fact_recorded",
                    summary="Same-tx initial event",
                ),
            ),
        ),
        durable=True,
    )
    same_tx_digest = build_work_ledger_digest(
        ledger,
        scope=LedgerVisibilityScope(
            verified_person_ref="person-a",
            is_team_lead=True,
            current_task_id="new-same-tx",
            current_root_task_id="new-same-tx",
        ),
        execution_task_id="new-same-tx",
    )
    assert "Same-tx initial event" in same_tx_digest.text

    # Append 25 new events for new-1 -> digest shows NEWEST 10 of 26 (25 + 1 same-tx event for person-a)
    fresh_events = tuple(
        WorkLedgerEventAppend(
            event_id=f"ev-new-{i}",
            task_id="new-1",
            root_task_id="new-1",
            person_ref="person-a",
            kind="ledger.fact",
            effect="fact_recorded",
            summary=f"fresh event {i}",
        )
        for i in range(25)
    )
    ledger.apply_changes(WorkLedgerChanges(events=fresh_events), durable=True)
    res_fresh = build_work_ledger_digest(ledger, scope=scope_a_new, execution_task_id="new-1")
    assert "showing latest 10 of 26" in res_fresh.text
    assert "fresh event 24" in res_fresh.text
    assert "fresh event 15" in res_fresh.text
    assert "fresh event 0" not in res_fresh.text
    assert res_fresh.commit is not None
    res_fresh.commit()
    after_commit = ledger.get_task("new-1")
    assert after_commit is not None and after_commit.digest_cursor_seq == res_fresh.max_event_seq

    # Scenario 2: Busy lead — 450 events from person-b followed by 1 event for person-a
    ledger.register_task(task_id="a-1", root_task_id="a-1", person_ref="person-a")
    ledger.register_task(task_id="b-1", root_task_id="b-1", person_ref="person-b")
    b_events = tuple(
        WorkLedgerEventAppend(
            event_id=f"ev-b-{i}",
            task_id="b-1",
            root_task_id="b-1",
            person_ref="person-b",
            kind="ledger.fact",
            effect="fact_recorded",
            summary=f"person-b chatter {i}",
        )
        for i in range(450)
    )
    ledger.apply_changes(WorkLedgerChanges(events=b_events), durable=True)
    ledger.apply_changes(
        WorkLedgerChanges(
            events=(
                WorkLedgerEventAppend(
                    event_id="ev-a-done",
                    task_id="a-1",
                    root_task_id="a-1",
                    person_ref="person-a",
                    kind="task.result",
                    effect="delegated_resolved",
                    summary="WORKER FINISHED S1 FOR A",
                ),
            )
        ),
        durable=True,
    )
    scope_a1 = LedgerVisibilityScope(
        verified_person_ref="person-a",
        is_team_lead=True,
        current_task_id="a-1",
        current_root_task_id="a-1",
    )
    busy_res = build_work_ledger_digest(ledger, scope=scope_a1, execution_task_id="a-1")
    assert "WORKER FINISHED S1 FOR A" in busy_res.text
    assert "person-b chatter" not in busy_res.text
    assert busy_res.commit is not None

    # inspect_work_ledger returns newest-first events (so fresh event 24 is in top 5 for new-1)
    fake_agent = SimpleNamespace(
        id="lead-1",
        team_id="team-1",
        is_team_lead=True,
        task_manager=SimpleNamespace(
            runtime_state_store=store,
            runtime_operations_coordinator=SimpleNamespace(resolve_root_task_id=lambda tid: tid),
        ),
        logger=logging.getLogger("test.c30"),
        protocol1=AgentProtocol1Collaborators(),
        worker_pool_state=AgentWorkerPoolState(),
        runtime_housekeeping=AgentRuntimeHousekeepingState(),
    )
    monkeypatch.setattr("custom_agents.access_runtime.verified_person_id", lambda _a: "person-a")
    with _bound_tool_context(fake_agent, task_id="new-1"):
        inspected = json.loads(inspect_work_ledger(label=new_task.label, limit=5))
        summaries = [e["summary"] for e in inspected["events"]]
        assert "fresh event 24" in summaries
        assert "fresh event 0" not in summaries


@pytest.mark.asyncio
async def test_c31_owed_question_wait_closes_when_subtask_finishes_or_is_cancelled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """C31: When worker W asks lead L about child C and then finishes (task.result) or is
    cancelled (cancel_delegated_task) without L answering, owed_question:<qid> closes so L's
    Your Work digest stops showing 'Answers you owe'."""

    from custom_agents.work_ledger_effects import build_ledger_effect_changes

    store = RuntimeStateStore(db_path=str(tmp_path / "c31.db"))
    ledger = WorkLedger(repository=store, team_id="team-1", owner_agent_id="lead-1")
    ledger.register_task(task_id="root-c31", root_task_id="root-c31", person_ref="person-a")
    ledger.allocate_label(task_id="root-c31", label_kind=LABEL_KIND_SUBTASK, record_id="child-res-1")
    ledger.allocate_label(task_id="root-c31", label_kind=LABEL_KIND_SUBTASK, record_id="child-can-2")

    # 1. Worker asks about child-res-1 -> owed_question:q-1 opens under root-c31 with child_task_id metadata
    ledger.apply_changes(
        build_ledger_effect_changes(
            "task.question",
            {"question_id": "q-1", "task_id": "child-res-1", "purpose": {"type": "input"}},
            event_id="ev-q-1",
            task_id="root-c31",
            direction="inbound",
        ),
        durable=True,
    )
    scope = LedgerVisibilityScope(
        verified_person_ref="person-a",
        is_team_lead=True,
        current_task_id="root-c31",
        current_root_task_id="root-c31",
    )
    before = build_work_ledger_digest(ledger, scope=scope, execution_task_id="root-c31")
    assert "Answers you owe:" in before.text

    # 2. Worker finishes child-res-1 (task.result) with NO answer ever sent -> owed_question closes!
    ledger.apply_changes(
        build_ledger_effect_changes(
            "task.result",
            {"task_id": "child-res-1", "outcome": {"state": "completed"}},
            event_id="ev-res-1",
            task_id="root-c31",
            direction="inbound",
        ),
        durable=True,
    )
    after_res = build_work_ledger_digest(ledger, scope=scope, execution_task_id="root-c31")
    assert "Answers you owe:" not in after_res.text
    assert ledger.list_waits(task_id="root-c31", open_only=True) == []

    # 3. Worker asks about child-can-2 -> lead cancels S2 via cancel_delegated_task -> owed_question closes!
    ledger.apply_changes(
        build_ledger_effect_changes(
            "task.question",
            {"question_id": "q-2", "task_id": "child-can-2", "purpose": {"type": "input"}},
            event_id="ev-q-2",
            task_id="root-c31",
            direction="inbound",
        ),
        durable=True,
    )
    assert len(ledger.list_waits(task_id="root-c31", open_only=True)) == 1

    class _SyncOps:
        async def run(self, fn: Any, *args: Any, **kwargs: Any) -> Any:
            return fn(*args, **kwargs)

    fake_tm = SimpleNamespace(
        runtime_state_store=store,
        operations_runtime=_SyncOps(),
        task_state=SimpleNamespace(subtask_to_parent_map={"child-can-2": "root-c31"}),
        get_parent_task_id=lambda tid: "root-c31" if tid == "child-can-2" else None,
        get_task_info=lambda tid: SimpleNamespace(state=ProgressState.IN_PROGRESS, owner_person_id="person-a")
        if tid == "child-can-2"
        else None,
        is_terminal_state=lambda st: st == ProgressState.CANCELLED,
        record_execution_graph_cancelled=lambda **_k: None,
        bubble_subtask_result=lambda *_a, **_k: None,
        runtime_operations_coordinator=SimpleNamespace(
            resolve_root_task_id=lambda tid: "root-c31", try_transition_task_state=lambda *_a, **_k: True
        ),
    )
    fake_agent = SimpleNamespace(
        id="lead-1",
        team_id="team-1",
        is_team_lead=True,
        task_manager=fake_tm,
        logger=logging.getLogger("test.c31"),
        protocol1=AgentProtocol1Collaborators(),
        worker_pool_state=AgentWorkerPoolState(),
        runtime_housekeeping=AgentRuntimeHousekeepingState(),
    )
    monkeypatch.setattr("custom_agents.access_runtime.verified_person_id", lambda _a: "person-a")

    async def _fake_cur(_a: Any) -> tuple[str, None]:
        return "root-c31", None

    async def _fake_stop(*_a: Any, **_k: Any) -> bool:
        return True

    monkeypatch.setattr("custom_tools.providers.worker_pools._current_request", _fake_cur)
    monkeypatch.setattr("custom_agents.delegated_work_runtime.stop_delegated_task", _fake_stop)

    with _bound_tool_context(fake_agent, task_id="root-c31"):
        cancel_res = json.loads(await cancel_delegated_task("S2", "Superseded"))
        assert cancel_res["status"] == "cancelled"

    assert ledger.list_waits(task_id="root-c31", open_only=True) == []
    s2 = ledger.get_label_by_record_id(label_kind=LABEL_KIND_SUBTASK, record_id="child-can-2", task_id="root-c31")
    assert s2 is not None and s2.state == "cancelled"

    # 4. C36: Outbound ledger effect failure after publish NEVER raises (prevents duplicate wire sends);
    # it retries once, logs agent_work_ledger_outbound_effect_failed at ERROR, and returns the real PublishAttemptResult.
    from custom_agents.protocol1_work import AgentProtocol1WorkBridge
    from protocol1_durable.durable_outbox import PublishAttemptResult

    ledger.apply_changes(
        build_ledger_effect_changes(
            "task.question",
            {"question_id": "q-out-fail", "task_id": "child-res-1", "purpose": {"type": "input"}},
            event_id="ev-q-out-fail",
            task_id="root-c31",
            direction="inbound",
        ),
        durable=True,
    )
    br = object.__new__(AgentProtocol1WorkBridge)
    br.team_id = "team-1"
    br.agent_id = "lead-1"
    br._logger = logging.getLogger("test.c31.out")
    br._runtime_state_store = store
    br._blob_store = None
    br._identity_provider = lambda: SimpleNamespace(installation="inst-1", runtime="rt-lead")  # type: ignore[assignment,return-value]

    pub_calls = {"count": 0}

    async def _ok_pub(**_k: Any) -> PublishAttemptResult:
        pub_calls["count"] += 1
        return PublishAttemptResult(entry=SimpleNamespace(message_id="m-out"), status="published", published=True)  # type: ignore[arg-type]

    br._enqueue_and_publish_checked = _ok_pub  # type: ignore[method-assign]
    apply_calls = {"count": 0}

    def _always_fail(*_a: Any, **_k: Any) -> Any:
        apply_calls["count"] += 1
        raise RuntimeError("sqlite_busy_outbound")

    monkeypatch.setattr(store, "apply_work_ledger_changes", _always_fail)
    with caplog.at_level(logging.ERROR):
        pub_res = await br.send_task_answer(
            recipient_agent_id="worker-1",
            question_id="q-out-fail",
            task_id="child-res-1",
            text="Here is the answer",
        )
    assert pub_res.published is True
    assert pub_calls["count"] == 1
    assert apply_calls["count"] == 2
    assert "agent_work_ledger_outbound_effect_failed" in caplog.text
    assert any(r.levelno == logging.ERROR and "agent_work_ledger_outbound_effect_failed" in r.getMessage() for r in caplog.records)


def test_c32_and_c33_media_tool_delegation_attachments_answer_q_assembly_token_and_digest_sources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """C32 + C33: Verify load_local_media_for_model_context A1 resolution, per-assembly token
    isolation (no stale id(assembly) collision), public bridge.digest_sources(), and logged
    resolve_root_task_id fallback."""

    from custom_tools.local_media_context_tool import load_local_media_for_model_context

    store = RuntimeStateStore(db_path=str(tmp_path / "c32_c33.db"))
    ledger = WorkLedger(repository=store, team_id="team-1", owner_agent_id="lead-1")
    ledger.register_task(task_id="root-1", root_task_id="root-1", person_ref="person-a")
    ledger.allocate_label(
        task_id="root-1",
        label_kind=LABEL_KIND_ATTACHMENT,
        record_id="att-img-1",
        summary="chart.png",
    )
    ledger.allocate_label(
        task_id="root-1",
        label_kind=LABEL_KIND_QUESTION,
        record_id="q-open-1",
        summary="Confirm region?",
    )

    fake_agent = SimpleNamespace(
        id="lead-1",
        team_id="team-1",
        is_team_lead=True,
        task_manager=SimpleNamespace(
            runtime_state_store=store,
            runtime_operations_coordinator=SimpleNamespace(resolve_root_task_id=lambda tid: tid),
        ),
        protocol1=AgentProtocol1Collaborators(work_bridge=SimpleNamespace(
            digest_sources=lambda: {
                "team_view_reader": SimpleNamespace(
                    roster_agent=lambda aid: SimpleNamespace(display_name="Lead", availability="available")
                    if aid == "lead-1"
                    else None
                ),
                "outbox_repository": None,
                "outbox_owner_scope": None,
                "team_lead_id": "lead-1",
            }
        )),
        logger=logging.getLogger("test.c32_c33"),
        worker_pool_state=AgentWorkerPoolState(),
        runtime_housekeeping=AgentRuntimeHousekeepingState(),
    )
    monkeypatch.setattr("custom_agents.access_runtime.verified_person_id", lambda _a: "person-a")
    monkeypatch.setattr("custom_agents.access_runtime.verified_meta_person_id", lambda _a, _m: "person-a")

    # C32: load_local_media_for_model_context resolves A1 and rejects raw NATS subjects
    seen_media_ids: list[str] = []

    def _fake_media_source(_path: Any, att_id: str) -> dict[str, Any]:
        seen_media_ids.append(att_id)
        return {"status": "intercepted", "attachment_id": att_id}

    monkeypatch.setattr("custom_tools.local_media_context_tool._media_source", _fake_media_source)
    with _bound_tool_context(fake_agent, task_id="root-1"):
        bad_media = load_local_media_for_model_context(attachment_id="work.agent.w1")
        assert bad_media["status"] == "raw_transport_id_forbidden"
        ok_media = load_local_media_for_model_context(attachment_id="A1")
        assert seen_media_ids == ["att-img-1"]
        assert ok_media["attachment_id"] == "att-img-1"
        # Answer Q1 label resolution (used by TaskQuery RESPONSE in turn_action_outbox_runtime)
        assert resolve_target_reference(fake_agent, "Q1", expected_kind=LABEL_KIND_QUESTION) == "q-open-1"

    # C33(b): build_work_ledger_digest_for_agent reads public bridge.digest_sources()
    req_obj = SimpleNamespace(
        identity_meta=MessageMeta(),
        execution_task_id="root-1",
        incoming_header=None,
    )
    digest_via_bridge = build_work_ledger_digest_for_agent(fake_agent, req_obj)
    assert "Team lead (Lead): available" in digest_via_bridge.text
    assert "load_local_media_for_model_context" in digest_via_bridge.text

    # C33(a): Per-assembly token prevents stale CancelledError commit from firing on a later assembly
    commit_calls: list[str] = []
    commit_toggle = {"emit": True}

    def _toggle_adapter(_req: ContextAssemblyRequest) -> Any:
        if commit_toggle["emit"]:
            return SimpleNamespace(text="Your Work:\nCurrent task: T1 [open]", commit=lambda: commit_calls.append("committed"))
        return SimpleNamespace(text="", commit=None)

    engine = _make_context_engine(agent_id="lead-1", ledger_adapter=_toggle_adapter)
    hdr = MessageHeader(from_agent_id="edge-1", to_routing_path="lead-1", agent_signature="")
    req = ContextAssemblyRequest(
        incoming_content=Task(task_id="root-1", task_type=MessageMetaType.REQUEST, problem_statement="Run"),
        incoming_header=hdr,
        incoming_meta=MessageMeta(),
        identity_meta=MessageMeta(),
        incoming_message_json="{}",
        execution_task_id="root-1",
    )
    asm_cancelled = engine.assemble(req)
    assert asm_cancelled.assembly_token
    # Simulate CancelledError: post_invocation is NEVER called for asm_cancelled!
    commit_toggle["emit"] = False
    asm_next = engine.assemble(req)
    assert asm_next.assembly_token != asm_cancelled.assembly_token
    engine.post_invocation(req, asm_next, error=None)
    assert commit_calls == []

    # C33(c): resolve_root_task_id failure logs structured warning instead of silent pass
    def _boom(_tid: str) -> str:
        raise RuntimeError("boom_root")

    monkeypatch.setattr(fake_agent.task_manager.runtime_operations_coordinator, "resolve_root_task_id", _boom)
    with caplog.at_level(logging.WARNING):
        build_work_ledger_digest_for_agent(fake_agent, req_obj)
    assert "work_ledger_root_task_resolve_failed" in caplog.text


@pytest.mark.asyncio
async def test_c37_turn_action_delegate_attachment_a1_resolution_and_no_auto_retry_on_bad_label(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C37: Verify _execute_turn_action_record resolves DelegateTaskAction(attachment_ids=['A1'])
    to the raw attachment id when calling _create_subtask_request, and _schedule_turn_action_recovery
    treats LabelIntentError as non-retryable while surfacing valid_labels in failure_report."""

    from custom_agents.label_intent import LabelIntentError
    from custom_agents.structured_llm_messages import (
        DelegateTaskAction,
        StructuredTaskPayload,
    )
    from custom_agents.turn_action_outbox_runtime import (
        _execute_turn_action_record,
        _schedule_turn_action_recovery,
    )
    from custom_messages.contracts.envelope_v1 import CommsMessage

    store = RuntimeStateStore(db_path=str(tmp_path / "c37.db"))
    ledger = WorkLedger(repository=store, team_id="team-1", owner_agent_id="lead-1")
    ledger.register_task(task_id="root-1", root_task_id="root-1", person_ref="person-a")
    ledger.allocate_label(
        task_id="root-1",
        label_kind=LABEL_KIND_ATTACHMENT,
        record_id="att-img-1",
        summary="chart.png",
    )

    class _SyncOps:
        async def run(self, fn: Any, *args: Any, **kwargs: Any) -> Any:
            return fn(*args, **kwargs)

    seen_attachment_ids: list[Any] = []
    captured_failure_reports: list[dict[str, Any]] = []

    class _StopAfterCreate(RuntimeError):
        pass

    async def _fake_create_subtask(_comms: Any, *, attachment_ids: Any = None) -> Any:
        seen_attachment_ids.append(attachment_ids)
        raise _StopAfterCreate("captured")

    action_ok = DelegateTaskAction(
        target_named_agent_type="ResearchAgent",
        task=StructuredTaskPayload(task_type=MessageMetaType.REQUEST, problem_statement="Analyze chart"),
        attachment_ids=["A1"],
    )
    incoming_task = Task(task_id="root-1", task_type=MessageMetaType.REQUEST, problem_statement="Parent")
    outgoing_task = Task(
        task_id="sub-tmp",
        parent_task_id="root-1",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Analyze chart",
    )
    comms = CommsMessage(
        header=MessageHeader(from_agent_id="lead-1", to_routing_path="ResearchAgent", agent_signature=""),
        msg_content=outgoing_task,
        msg_meta=MessageMeta(to_named_agent_type="ResearchAgent"),
    )

    def _make_record(action: DelegateTaskAction) -> Any:
        return SimpleNamespace(
            action_id="act-1",
            batch_id="batch-1",
            source_task_id="root-1",
            action_index=0,
            action_type="delegate_task",
            phase="persist",
            attempt_count=1,
            recoverability="automatic_retry",
            target_route="ResearchAgent",
            message_id="msg-1",
            side_effects={},
            action_payload_json=action.model_dump_json(),
        )

    async def _noop_suppress(**_k: Any) -> None:
        return None

    async def _identity_defaults(c: Any, _inc: Any) -> Any:
        return c

    fake_tm = SimpleNamespace(
        runtime_state_store=store,
        operations_runtime=_SyncOps(),
        runtime_operations_coordinator=SimpleNamespace(
            resolve_root_task_id=lambda tid: tid,
            mark_turn_action_record=lambda *a, **k: captured_failure_reports.append(k.get("failure_report"))
            if k.get("failure_report") is not None
            else None,
            get_turn_action_record=lambda _aid: _make_record(action_ok),
            block_turn_actions_after=lambda *_a, **_k: None,
            mark_turn_action_batch_status=lambda *_a, **_k: None,
        ),
        plan_coordinator=SimpleNamespace(get_task_plan_id=lambda _tid: None),
        append_history_entry=lambda *_a, **_k: None,
        update_main_task_state=lambda *_a, **_k: None,
        enqueue_turn_action_recovery_prompt=lambda *_a, **_k: None,
    )
    fake_self = SimpleNamespace(
        id="lead-1",
        name="Lead",
        team_id="team-1",
        named_agent_type="TeamArchitect",
        is_team_lead=True,
        instance_config_path=None,
        named_agent_type_queue_map={"ResearchAgent": "work.pool.ResearchAgent"},
        runtime_housekeeping=AgentRuntimeHousekeepingState(agent_id_by_name={}),
        task_manager=fake_tm,
        logger=logging.getLogger("test.c37"),
        _apply_runtime_content_defaults=_identity_defaults,
        _validate_task_turn_llm_output=lambda **_k: None,
        _validate_outbound_request_routing=lambda **_k: None,
        _suppress_post_activation_plan_bypass=_noop_suppress,
        _turn_action_outbox_int=lambda _k, default: default,
        protocol1=AgentProtocol1Collaborators(),
        worker_pool_state=AgentWorkerPoolState(),
    )
    monkeypatch.setattr(
        "custom_agents.turn_action_outbox_runtime._comms_message_from_turn_action",
        lambda _agent, _act: comms,
    )
    monkeypatch.setattr(
        "custom_agents.sdk.strands.turn._parsed_comms_routing_snapshot",
        lambda _c, _h: {},
    )
    monkeypatch.setattr(
        "custom_agents.delegation_runtime._create_subtask_request",
        lambda _agent, *args, **kwargs: _fake_create_subtask(*args, **kwargs),
    )
    monkeypatch.setattr("custom_agents.access_runtime.verified_person_id", lambda _a: "person-a")

    # 1. Valid short label A1 resolves to att-img-1 before _create_subtask_request!
    with pytest.raises(_StopAfterCreate):
        await _execute_turn_action_record(
            fake_self,
            record_id="act-1",
            action=action_ok,
            incoming_content=incoming_task,
            incoming_header=MessageHeader(from_agent_id="edge-1", to_routing_path="lead-1", agent_signature=""),
            incoming_meta=MessageMeta(),
        )
    assert seen_attachment_ids == [["att-img-1"]]

    # 2. Unknown label A99 raises LabelIntentError with valid_labels=['A1']
    action_bad = DelegateTaskAction(
        target_named_agent_type="ResearchAgent",
        task=StructuredTaskPayload(task_type=MessageMetaType.REQUEST, problem_statement="Analyze chart"),
        attachment_ids=["A99"],
    )
    with pytest.raises(LabelIntentError) as exc_info:
        await _execute_turn_action_record(
            fake_self,
            record_id="act-1",
            action=action_bad,
            incoming_content=incoming_task,
            incoming_header=MessageHeader(from_agent_id="edge-1", to_routing_path="lead-1", agent_signature=""),
            incoming_meta=MessageMeta(),
        )
    assert "A1" in exc_info.value.valid_labels

    # 3. _schedule_turn_action_recovery skips automatic_retry for LabelIntentError, routes
    # directly into model_recovery, and includes valid_labels in failure_report!
    from ua_kernel.turn_errors import TurnActionRecoveryScheduled

    marked_statuses: list[str] = []
    marked_recoverabilities: list[str] = []

    def _record_turn_action(_aid: str, **k: Any) -> None:
        marked_statuses.append(str(k.get("status") or ""))
        marked_recoverabilities.append(str(k.get("recoverability") or ""))
        if "failure_report" in k:
            captured_failure_reports.append(k["failure_report"])

    monkeypatch.setattr(fake_tm.runtime_operations_coordinator, "mark_turn_action_record", _record_turn_action)
    monkeypatch.setattr(
        fake_tm.runtime_operations_coordinator,
        "get_turn_action_batch",
        lambda _bid: SimpleNamespace(inline_recovery_attempt_count=0),
        raising=False,
    )
    monkeypatch.setattr(
        fake_tm.runtime_operations_coordinator,
        "build_turn_action_recovery_brief",
        lambda _bid: "recovery brief",
        raising=False,
    )
    fake_tm.append_runtime_resume_directive = lambda *_a, **_k: None
    monkeypatch.setattr(fake_tm.plan_coordinator, "get_task_plan_id", lambda _tid: None)
    fake_tm.enqueue_task = lambda *_a, **_k: None
    with pytest.raises(TurnActionRecoveryScheduled):
        await _schedule_turn_action_recovery(
            fake_self,
            batch_id="batch-1",
            action_id="act-1",
            exc=exc_info.value,
        )
    assert "retry_scheduled" not in marked_statuses
    assert "failed_recoverable" in marked_statuses
    assert "model_recovery" in marked_recoverabilities
    assert any(
        r.get("valid_labels") == ["A1"] and r.get("error_code") == "unknown_label"
        for r in captured_failure_reports
        if isinstance(r, dict)
    )


def test_f3_bridge_digest_sources_reads_real_outbox_repository_and_owner_scope(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F3: AgentProtocol1WorkBridge.digest_sources() reads .repository and .owner_scope from a
    real Protocol1DurableOutbox so Your Work shows pending outbound message counts."""

    from custom_agents.protocol1_work import AgentProtocol1WorkBridge
    from protocol1_durable.durable_outbox import Protocol1DurableOutbox
    from storage.config import SqliteStorageSettings, StorageSettings
    from storage.protocol1_durable_repository import Protocol1DurableOutboxRepository
    from tests.test_protocol1_trust_kernel import example_identity

    store = RuntimeStateStore(db_path=str(tmp_path / "f3.db"))
    ledger = WorkLedger(repository=store, team_id="team-1", owner_agent_id="lead-1")
    ledger.register_task(task_id="root-f3", root_task_id="root-f3", person_ref="person-a")

    outbox_storage = StorageSettings(
        backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "f3_outbox.db"))
    )
    outbox_repo = Protocol1DurableOutboxRepository(outbox_storage)
    ident = example_identity("lead-host-1", "test-lead-key-1", 3, {"lead": "s-lead-1"})
    outbox = Protocol1DurableOutbox(
        outbox_repo,
        js=None,
        owner_scope="agent:team_example:lead",
        identity_provider=lambda: ident,
    )
    for idx in range(2):
        entry = outbox.prepare_entry(
            kind="question.closed",
            team="team_example",
            body={"question_id": f"q-{idx}", "task_id": "child-1", "reason": "request_ended"},
            audience={"installation": "install_example", "team": "team_example", "target": "agent", "id": "worker-1"},
            agent="lead",
        )
        outbox_repo.enqueue(entry)

    br = object.__new__(AgentProtocol1WorkBridge)
    br.team_id = "team-1"
    br.agent_id = "lead-1"
    br._logger = logging.getLogger("test.f3")
    br._team_view_reader = None
    br._team_view_reader_provider = None
    br._outbox = outbox
    br._team_lead_id_provider = lambda: "lead-1"

    sources = br.digest_sources()
    assert sources["outbox_repository"] is outbox_repo
    assert sources["outbox_owner_scope"] == "agent:team_example:lead"

    fake_agent = SimpleNamespace(
        id="lead-1",
        team_id="team-1",
        is_team_lead=True,
        task_manager=SimpleNamespace(
            runtime_state_store=store,
            runtime_operations_coordinator=SimpleNamespace(resolve_root_task_id=lambda tid: tid),
        ),
        protocol1=AgentProtocol1Collaborators(work_bridge=br),
        logger=logging.getLogger("test.f3"),
        worker_pool_state=AgentWorkerPoolState(),
        runtime_housekeeping=AgentRuntimeHousekeepingState(),
    )
    monkeypatch.setattr("custom_agents.access_runtime.verified_meta_person_id", lambda _a, _m: "person-a")
    req_obj = SimpleNamespace(identity_meta=MessageMeta(), execution_task_id="root-f3", incoming_header=None)
    digest = build_work_ledger_digest_for_agent(fake_agent, req_obj)
    assert "Pending outbound messages in outbox: 2" in digest.text


def test_f4_f6_f9_lead_task_query_child_scope_inbound_q_label_and_resumed_requester(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F4 + F6 + F9:
    1) Inbound worker task.question allocates Q1 (direction='inbound') on owning root task,
       displays Q1 under 'Answers you owe:', resolves Q1 during lead TaskQuery turn (where
       execution_task_id/bound_task_id() is child-1!), shows Current task T1, advances T1 cursor,
       and closes Q1 on outbound task.answer / question.closed / task.result.
    2) IdentityRejected fails closed to None without raising.
    3) Resumed worker turn falls back to stored task_info.header for requester availability.
    4) query_scoped_ledger_events_on_conn enforces filter_scope even when task_id is specified.
    """

    from ua_kernel.ports.identity import IdentityRejected
    from custom_agents.work_ledger_effects import build_ledger_effect_changes
    from storage.work_ledger_sql import WorkLedgerEventAppend

    store = RuntimeStateStore(db_path=str(tmp_path / "f4_f6_f9.db"))
    ledger = WorkLedger(repository=store, team_id="team-1", owner_agent_id="lead-1")
    t1 = ledger.register_task(task_id="root-1", root_task_id="root-1", person_ref="person-a")
    assert t1.label == "T1"
    ledger.allocate_label(task_id="root-1", label_kind=LABEL_KIND_SUBTASK, record_id="child-1", summary="Sub 1")
    ledger.allocate_label(task_id="root-1", label_kind=LABEL_KIND_ATTACHMENT, record_id="att-1", summary="doc.pdf")

    # Inbound worker question for child-1 (resolved to owner root-1) allocates Q1!
    ledger.apply_changes(
        build_ledger_effect_changes(
            "task.question",
            {"question_id": "q-in-1", "task_id": "child-1", "purpose": {"type": "input"}, "text": "Which tier?"},
            event_id="ev-q-in-1",
            task_id="root-1",
            direction="inbound",
        ),
        durable=True,
    )
    q1 = ledger.get_label_by_record_id(label_kind=LABEL_KIND_QUESTION, record_id="q-in-1", task_id="root-1")
    assert q1 is not None and q1.label == "Q1" and q1.metadata.get("direction") == "inbound"

    fake_agent = SimpleNamespace(
        id="lead-1",
        team_id="team-1",
        is_team_lead=True,
        task_manager=SimpleNamespace(runtime_state_store=store, runtime_operations_coordinator=SimpleNamespace(resolve_root_task_id=lambda _tid: "root-1")),
        logger=logging.getLogger("test.f4_f6_f9"),
        protocol1=AgentProtocol1Collaborators(),
        worker_pool_state=AgentWorkerPoolState(),
        runtime_housekeeping=AgentRuntimeHousekeepingState(),
    )
    monkeypatch.setattr("custom_agents.access_runtime.verified_person_id", lambda _a: "person-a")
    monkeypatch.setattr("custom_agents.access_runtime.verified_meta_person_id", lambda _a, _m: "person-a")

    # F4: Lead TaskQuery turn runs with execution_task_id='child-1' (delegated child!)
    req_tq = SimpleNamespace(identity_meta=MessageMeta(), execution_task_id="child-1", incoming_header=None)
    digest_tq = build_work_ledger_digest_for_agent(fake_agent, req_tq)
    assert "Current task: T1" in digest_tq.text
    assert "Answers you owe:" in digest_tq.text
    assert "- Q1 [owed_question]:" in digest_tq.text
    assert digest_tq.commit is not None
    digest_tq.commit()
    t1_after = ledger.get_task("root-1")
    assert t1_after is not None and t1_after.digest_cursor_seq == digest_tq.max_event_seq

    # Unqualified S1, A1, and Q1 all resolve cleanly while bound to child-1!
    with _bound_tool_context(fake_agent, task_id="child-1"):
        assert resolve_target_reference(fake_agent, "S1", expected_kind=LABEL_KIND_SUBTASK) == "child-1"
        assert resolve_target_reference(fake_agent, "A1", expected_kind=LABEL_KIND_ATTACHMENT) == "att-1"
        assert resolve_target_reference(fake_agent, "Q1", expected_kind=LABEL_KIND_QUESTION) == "q-in-1"

    # Outbound task.answer closes BOTH owed_question wait AND inbound Q1 label!
    ledger.apply_changes(
        build_ledger_effect_changes(
            "task.answer",
            {"question_id": "q-in-1", "task_id": "child-1"},
            event_id="ev-ans-1",
            task_id="root-1",
            direction="outbound",
        ),
        durable=True,
    )
    q1_closed = ledger.get_label_by_record_id(label_kind=LABEL_KIND_QUESTION, record_id="q-in-1", task_id="root-1")
    assert q1_closed is not None and q1_closed.state == "answered"
    assert ledger.list_waits(task_id="root-1", open_only=True) == []

    # Second inbound question closed by child task.result also closes Q2 label!
    ledger.apply_changes(
        build_ledger_effect_changes(
            "task.question",
            {"question_id": "q-in-2", "task_id": "child-1", "purpose": {"type": "input"}},
            event_id="ev-q-in-2",
            task_id="root-1",
            direction="inbound",
        ),
        durable=True,
    )
    q2 = ledger.get_label_by_record_id(label_kind=LABEL_KIND_QUESTION, record_id="q-in-2", task_id="root-1")
    assert q2 is not None and q2.label == "Q2"
    ledger.apply_changes(
        build_ledger_effect_changes(
            "task.result",
            {"task_id": "child-1", "outcome": {"state": "completed"}},
            event_id="ev-res-f6",
            task_id="root-1",
            direction="inbound",
        ),
        durable=True,
    )
    q2_after = ledger.get_label_by_record_id(label_kind=LABEL_KIND_QUESTION, record_id="q-in-2", task_id="root-1")
    assert q2_after is not None and q2_after.state == "closed"

    # F9(a): IdentityRejected fails closed without crashing digest or label resolution
    def _raise_id_rejected(*_a: Any, **_k: Any) -> Any:
        raise IdentityRejected("expired_token")

    monkeypatch.setattr("custom_agents.access_runtime.verified_meta_person_id", _raise_id_rejected)
    monkeypatch.setattr("custom_agents.access_runtime.verified_person_id", _raise_id_rejected)
    digest_fail_closed = build_work_ledger_digest_for_agent(fake_agent, req_tq)
    assert "T1" not in digest_fail_closed.text

    # F9(b): filter_scope=True enforces visibility even when task_id is explicitly provided
    ledger.register_task(task_id="root-other", root_task_id="root-other", person_ref="person-b")
    ledger.apply_changes(
        WorkLedgerChanges(
            events=(
                WorkLedgerEventAppend(
                    event_id="ev-other-person",
                    task_id="root-other",
                    root_task_id="root-other",
                    person_ref="person-b",
                    kind="ledger.fact",
                    effect="fact_recorded",
                    summary="Secret person B event",
                ),
            )
        ),
        durable=True,
    )
    scope_a = LedgerVisibilityScope(
        verified_person_ref="person-a",
        is_team_lead=True,
        current_task_id="root-1",
        current_root_task_id="root-1",
    )
    assert ledger.query_events_since(after_seq=0, task_id="root-other", scope=scope_a).events == ()

    # F9(e) + C41: Resumed worker turn AFTER a process restart (header round-tripped through
    # model_dump/model_validate so transient verified_issuer_kind=None) still shows requester
    # availability from the durable WorkLedgerTaskRow persisted at verified admission.
    from custom_agents.work_ledger import build_admission_work_ledger_changes

    worker_db = tmp_path / "f9_worker.db"
    worker_store = RuntimeStateStore(db_path=str(worker_db))
    worker_ledger = WorkLedger(repository=worker_store, team_id="team-1", owner_agent_id="worker-1")
    admission_hdr = MessageHeader(
        from_agent_id="lead-9",
        to_routing_path="worker-1",
        agent_signature="",
        verified_issuer_kind="agent",
    )
    admission_task_info = SimpleNamespace(
        task=SimpleNamespace(task_id="w-task-1", parent_task_id="root-1", attachments=[]),
        header=admission_hdr,
        meta=SimpleNamespace(redispatch_notice=None),
        owner_person_id="person-a",
        protocol1_root_task_id="root-1",
    )
    admission_changes = build_admission_work_ledger_changes(admission_task_info)
    assert admission_changes is not None
    worker_ledger.apply_changes(admission_changes, durable=True)

    # Unverified header at admission must NOT persist requester_target='agent'
    unverified_hdr = MessageHeader(
        from_agent_id="spoofed-lead",
        to_routing_path="worker-1",
        agent_signature="",
        verified_issuer_kind=None,
    )
    unverified_changes = build_admission_work_ledger_changes(
        SimpleNamespace(
            task=SimpleNamespace(task_id="w-task-unverified", parent_task_id="root-1", attachments=[]),
            header=unverified_hdr,
            meta=SimpleNamespace(redispatch_notice=None),
            owner_person_id="person-a",
            protocol1_root_task_id="root-1",
        )
    )
    assert unverified_changes is not None
    worker_ledger.apply_changes(unverified_changes, durable=True)

    # Simulate process restart: reload MessageHeader via model_dump/model_validate (clears verified_issuer_kind)
    # and open a brand-new RuntimeStateStore against the same SQLite DB.
    reloaded_hdr = MessageHeader.model_validate(admission_hdr.model_dump())
    assert reloaded_hdr.verified_issuer_kind is None
    restarted_store = RuntimeStateStore(db_path=str(worker_db))
    worker_agent = SimpleNamespace(
        id="worker-1",
        team_id="team-1",
        is_team_lead=False,
        task_manager=SimpleNamespace(runtime_state_store=restarted_store, get_task_info=lambda tid: SimpleNamespace(header=reloaded_hdr) if tid == "w-task-1" else None, runtime_operations_coordinator=SimpleNamespace(resolve_root_task_id=lambda _tid: "root-1")),
        protocol1=AgentProtocol1Collaborators(work_bridge=SimpleNamespace(
            digest_sources=lambda: {
                "team_view_reader": SimpleNamespace(
                    roster_agent=lambda aid: SimpleNamespace(display_name="Lead Nine", availability="available")
                    if aid == "lead-9"
                    else None
                ),
                "outbox_repository": None,
                "outbox_owner_scope": None,
                "team_lead_id": None,
            }
        )),
        logger=logging.getLogger("test.f9_worker"),
        worker_pool_state=AgentWorkerPoolState(),
        runtime_housekeeping=AgentRuntimeHousekeepingState(),
    )
    monkeypatch.setattr("custom_agents.access_runtime.verified_meta_person_id", lambda _a, _m: "person-a")
    resumed_req = SimpleNamespace(identity_meta=MessageMeta(), execution_task_id="w-task-1", incoming_header=None)
    resumed_digest = build_work_ledger_digest_for_agent(worker_agent, resumed_req)
    assert "Requester (Lead Nine): available" in resumed_digest.text

    unverified_req = SimpleNamespace(
        identity_meta=MessageMeta(), execution_task_id="w-task-unverified", incoming_header=None
    )
    unverified_digest = build_work_ledger_digest_for_agent(worker_agent, unverified_req)
    assert "Requester (" not in unverified_digest.text
