"""Deterministic tests for Phase 4 Step 3 (A1): durable WorkLedger, crash-safe S/Q/A/R/T labels,
person/request scoping (C02), per-task digest cursors (C01), terminalization sync (C08),
transactional allocation (C09), and bounded task.handback.ledger round-trip (C10).
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Sequence

import pytest

from custom_agents.protocol1_delegation import (
    build_delegated_task_request_body,
    build_reassignment_body,
    build_task_handback_body,
    decode_reassignment_notice,
    decode_task_handback,
)
from custom_agents.protocol1_work import AgentProtocol1WorkBridge
from custom_agents.runtime_recovery import recover_runtime_after_restart
from custom_agents.runtime_state_store import RuntimeStateStore
from protocol1_durable.durable_outbox import PublishAttemptResult
from custom_agents.work_ledger import (
    LABEL_KIND_ATTACHMENT,
    LABEL_KIND_QUESTION,
    LABEL_KIND_REPORT,
    LABEL_KIND_SUBTASK,
    MAX_SNAPSHOT_ASSUMPTIONS,
    MAX_SNAPSHOT_DELEGATIONS,
    MAX_SNAPSHOT_HELD_ACTIONS,
    MAX_SNAPSHOT_HISTORY_SUMMARY,
    MAX_SNAPSHOT_QUESTIONS,
    WorkLedger,
    WorkLedgerChanges,
    WorkLedgerEventAppend,
    WorkLedgerLabelAllocation,
    WorkLedgerTaskClosure,
    WorkLedgerTaskUpsert,
    WorkLedgerWaitUpsert,
    build_admission_work_ledger_changes,
    is_task_in_own_request,
    is_task_visible,
)
from storage.work_ledger_types import LabelResolutionError, LedgerVisibilityScope, parse_label_ref
from custom_messages.contracts.redispatch_v1 import DispatchedActionNoteV1, TaskRedispatchNoticeV1
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.runtime_snapshot_v3 import (
    RuntimeSnapshotV3,
    TaskSnapshotRecord,
    TaskTerminalizationRecord,
)
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType, ProgressState
from custom_messages.wire.frame import body_model
from storage.runtime_state_repository import (
    PostgresRuntimeStateRepository,
    SqliteRuntimeStateRepository,
    TaskRuntimeSnapshotRow,
)
from storage.sql_dialect import POSTGRES
from storage.sqlite_connection import SQLITE_SYNCHRONOUS
from storage.thread_record_sql import TaskThreadRecordRow, ThreadRecordChanges
from storage.work_ledger_sql import (
    CLOSED_TASK_PRUNE_KEEP,
    apply_work_ledger_changes_on_conn,
    ensure_work_ledger_schema,
    transfer_work_ledger_on_conn,
)


def _make_store(tmp_path: Path, name: str = "runtime.db") -> RuntimeStateStore:
    db_path = str(tmp_path / name)
    return RuntimeStateStore(db_path=db_path)


def _snapshot_json(task_id: str, *, state: ProgressState = ProgressState.ACCEPTED) -> str:
    task = Task(
        task_id=task_id,
        task_type=MessageMetaType.REQUEST,
        problem_statement=f"Handle {task_id}",
    )
    record = TaskSnapshotRecord(
        task_id=task_id,
        task=task,
        header=MessageHeader(
            from_agent_id="edge-1",
            to_routing_path="lead-1",
            response_routing_key="edge-1",
            agent_signature="",
        ),
        meta=MessageMeta(user_id="person-a"),
        owner_person_id="person-a",
        state=state,
    )
    snap = RuntimeSnapshotV3(schema_version=3, tasks=[record])
    return json.dumps(snap.model_dump(mode="json"))


def test_label_parsing_accepts_short_and_qualified_rejects_raw_addresses() -> None:
    assert parse_label_ref("T1") is not None
    assert parse_label_ref("T1").normalized == "T1"  # type: ignore[union-attr]
    assert parse_label_ref("s3").normalized == "S3"  # type: ignore[union-attr]
    assert parse_label_ref("T12.q4").normalized == "T12.Q4"  # type: ignore[union-attr]
    assert parse_label_ref("T2.A1").normalized == "T2.A1"  # type: ignore[union-attr]
    assert parse_label_ref("R7").normalized == "R7"  # type: ignore[union-attr]
    # Reject invalid / raw addresses / zero / leading-zero / chat IDs
    for bad in ("", "S0", "T01", "T1.S0", "work.agent.abc", "chat:12345", "task_abc", "X1", "T1.X1"):
        assert parse_label_ref(bad) is None


def test_idempotent_label_allocation_never_reuses_closed_and_survives_retry(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    ledger = WorkLedger(repository=store, team_id="team-1", owner_agent_id="lead-1")
    t1 = ledger.register_task(task_id="task-root-1", root_task_id="task-root-1", person_ref="p-alice")
    assert t1.label == "T1"

    s1 = ledger.allocate_label(
        task_id="task-root-1",
        label_kind=LABEL_KIND_SUBTASK,
        record_id="sub-1",
        idempotency_key="outbox:act-1",
        summary="Research EU",
    )
    s2 = ledger.allocate_label(
        task_id="task-root-1",
        label_kind=LABEL_KIND_SUBTASK,
        record_id="sub-2",
        idempotency_key="outbox:act-2",
        summary="Research US",
    )
    assert s1.label == "S1"
    assert s2.label == "S2"

    # Cancel S2 -> must NEVER be reused.
    ledger.update_label_state(
        task_id="task-root-1", label_kind=LABEL_KIND_SUBTASK, record_id="sub-2", state="cancelled"
    )

    s3 = ledger.allocate_label(
        task_id="task-root-1",
        label_kind=LABEL_KIND_SUBTASK,
        record_id="sub-3",
        idempotency_key="outbox:act-3",
        summary="Draft summary",
    )
    assert s3.label == "S3"

    # Retried turn with same idempotency_key returns exact same S3 and record_id (never S4).
    s3_retry = ledger.allocate_label(
        task_id="task-root-1",
        label_kind=LABEL_KIND_SUBTASK,
        record_id="sub-3-duplicate-attempt",
        idempotency_key="outbox:act-3",
        summary="Draft summary retry",
    )
    assert s3_retry.label == "S3"
    assert s3_retry.record_id == "sub-3"

    # Counter stayed at 3, next distinct action gets S4.
    s4 = ledger.allocate_label(
        task_id="task-root-1",
        label_kind=LABEL_KIND_SUBTASK,
        record_id="sub-4",
        idempotency_key="outbox:act-4",
    )
    assert s4.label == "S4"
    task_after = ledger.get_task("task-root-1")
    assert task_after is not None and task_after.subtask_counter == 4


def test_sqlite_synchronous_full_and_transactional_rollback_with_snapshot(tmp_path: Path) -> None:
    db_path = str(tmp_path / "sync.db")
    repo = SqliteRuntimeStateRepository(db_path=db_path)

    # Verify durable connection uses SQLITE_SYNCHRONOUS (FULL) with defer_flush=False (no unflushed_path)
    with repo._connect_durable() as conn:
        assert getattr(conn, "synchronous_level", None) == SQLITE_SYNCHRONOUS
        assert getattr(conn, "unflushed_path", "") == ""

    # Atomic commit with save_task_runtime (C09)
    repo.save_task_runtime(
        owner_agent_id="lead-1",
        owner_agent_name="Lead",
        team_id="team-1",
        owner_named_agent_type="TeamArchitect",
        runtime_state_json=_snapshot_json("task-1"),
        expect_existing=False,
        work_ledger_changes=WorkLedgerChanges(
            task_upserts=(
                WorkLedgerTaskUpsert(task_id="task-1", root_task_id="task-1", person_ref="p-a"),
            ),
            label_allocations=(
                WorkLedgerLabelAllocation(
                    task_id="task-1",
                    label_kind=LABEL_KIND_SUBTASK,
                    record_id="sub-1",
                    idempotency_key="outbox:1",
                ),
            ),
        ),
    )
    lbl = repo.get_work_ledger_label_by_idempotency(
        team_id="team-1",
        owner_agent_id="lead-1",
        task_id="task-1",
        label_kind=LABEL_KIND_SUBTASK,
        idempotency_key="outbox:1",
    )
    assert lbl is not None and lbl.label == "S1"

    # Crash before commit (expect_existing=True for missing owner raises RuntimeCustodyLost)
    # must leave zero orphan task or label rows.
    with pytest.raises(Exception):
        repo.save_task_runtime(
            owner_agent_id="lead-missing",
            owner_agent_name="LeadMissing",
            team_id="team-1",
            owner_named_agent_type="TeamArchitect",
            runtime_state_json=_snapshot_json("task-orphan"),
            expect_existing=True,
            work_ledger_changes=WorkLedgerChanges(
                task_upserts=(
                    WorkLedgerTaskUpsert(
                        task_id="task-orphan", root_task_id="task-orphan", person_ref="p-a"
                    ),
                ),
                label_allocations=(
                    WorkLedgerLabelAllocation(
                        task_id="task-orphan",
                        label_kind=LABEL_KIND_SUBTASK,
                        record_id="sub-orphan",
                        idempotency_key="outbox:orphan",
                    ),
                ),
            ),
        )
    assert (
        repo.get_work_ledger_task(
            team_id="team-1", owner_agent_id="lead-missing", task_id="task-orphan"
        )
        is None
    )
    assert (
        repo.list_work_ledger_labels(team_id="team-1", owner_agent_id="lead-missing") == []
    )


def test_postgres_dialect_sql_compatibility() -> None:
    """Verify DDL and transactional WorkLedger statements emit valid PostgreSQL %s SQL."""

    executed: list[tuple[str, tuple[Any, ...]]] = []

    class _FakeCursor:
        def __init__(self, row: Any = None, rows: list[Any] | None = None) -> None:
            self._row = row
            self._rows = rows or []
            self.rowcount = 1

        def fetchone(self) -> Any:
            return self._row

        def fetchall(self) -> list[Any]:
            return list(self._rows)

    class _FakePgConn:
        dialect = POSTGRES

        def execute(self, sql: str, params: Sequence[Any] = ()) -> _FakeCursor:
            executed.append((sql, tuple(params)))
            assert "?" not in sql, f"SQLite placeholder leaked into PostgreSQL SQL: {sql}"
            if "SELECT next_task_number, last_event_seq" in sql:
                return _FakeCursor(row=(0, 0))
            if "SELECT subtask_counter" in sql:
                return _FakeCursor(row=(0,))
            if "FROM agent_work_ledger_tasks" in sql and "WHERE team_id = %s AND owner_agent_id = %s AND task_id = %s" in sql:
                # Return None on first check before insert, row afterwards
                if any("INSERT INTO agent_work_ledger_tasks" in s for s, _ in executed):
                    return _FakeCursor(
                        row=(
                            "team-pg", "lead-pg", "task-pg", 1, "task-pg", None,
                            None, None, None, "p-pg", "open", 0, None, None, None,
                            None, None, None, 1, 0, 0, 0, "[]", "[]", "[]", 0,
                            "2026-12-06T00:00:00+00:00", "2026-12-06T00:00:00+00:00", 0,
                        )
                    )
                return _FakeCursor(row=None)
            if "FROM agent_work_ledger_labels" in sql and "label_number = %s" in sql:
                return _FakeCursor(
                    row=(
                        "team-pg", "lead-pg", "task-pg", "subtask", 1, "sub-pg", "idem-1",
                        "open", "PG subtask", "{}", "2026-12-06T00:00:00+00:00",
                        "2026-12-06T00:00:00+00:00", 0,
                    )
                )
            return _FakeCursor(row=None)

    conn = _FakePgConn()
    ensure_work_ledger_schema(conn)
    result = apply_work_ledger_changes_on_conn(
        conn,
        POSTGRES,
        team_id="team-pg",
        owner_agent_id="lead-pg",
        changes=WorkLedgerChanges(
            task_upserts=(
                WorkLedgerTaskUpsert(task_id="task-pg", root_task_id="task-pg", person_ref="p-pg"),
            ),
            label_allocations=(
                WorkLedgerLabelAllocation(
                    task_id="task-pg",
                    label_kind=LABEL_KIND_SUBTASK,
                    record_id="sub-pg",
                    idempotency_key="idem-1",
                    summary="PG subtask",
                ),
            ),
        ),
    )
    assert len(result.allocated_labels) == 1
    assert result.allocated_labels[0].label == "S1"
    for_update_indices = [
        idx for idx, (sql, _) in enumerate(executed) if "SELECT subtask_counter" in sql and "FOR UPDATE" in sql
    ]
    idem_lookup_indices = [
        idx for idx, (sql, _) in enumerate(executed) if "idempotency_key = %s" in sql
    ]
    assert for_update_indices and idem_lookup_indices
    # C18: Task row FOR UPDATE lock must happen strictly BEFORE idempotency/record lookups.
    assert for_update_indices[0] < idem_lookup_indices[0]


def test_label_resolution_refusals_and_person_scoping_c02(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    ledger = WorkLedger(repository=store, team_id="team-1", owner_agent_id="lead-1")

    # Person A has two requests T1 and T3; Person B has request T2; System work has T4.
    t1 = ledger.register_task(task_id="req-a1", root_task_id="req-a1", person_ref="person-a")
    t2 = ledger.register_task(task_id="req-b1", root_task_id="req-b1", person_ref="person-b")
    t3 = ledger.register_task(task_id="req-a2", root_task_id="req-a2", person_ref="person-a")
    t4 = ledger.register_task(task_id="sys-1", root_task_id="sys-1", person_ref=None)
    assert (t1.label, t2.label, t3.label, t4.label) == ("T1", "T2", "T3", "T4")

    ledger.allocate_label(task_id="req-a1", label_kind=LABEL_KIND_SUBTASK, record_id="sub-a1-1")
    ledger.allocate_label(task_id="req-a1", label_kind=LABEL_KIND_SUBTASK, record_id="sub-a1-2")
    ledger.update_label_state(
        task_id="req-a1", label_kind=LABEL_KIND_SUBTASK, record_id="sub-a1-2", state="cancelled"
    )
    ledger.allocate_label(task_id="req-a1", label_kind=LABEL_KIND_QUESTION, record_id="q-a1-1")
    ledger.allocate_label(task_id="req-a1", label_kind=LABEL_KIND_ATTACHMENT, record_id="att-a1-1")
    ledger.allocate_label(task_id="req-a1", label_kind=LABEL_KIND_REPORT, record_id="rep-a1-1")

    ledger.allocate_label(task_id="req-b1", label_kind=LABEL_KIND_SUBTASK, record_id="sub-b1-1")
    ledger.allocate_label(task_id="req-a2", label_kind=LABEL_KIND_SUBTASK, record_id="sub-a2-1")
    ledger.allocate_label(task_id="sys-1", label_kind=LABEL_KIND_SUBTASK, record_id="sub-sys-1")

    scope_a1 = LedgerVisibilityScope(
        verified_person_ref="person-a",
        is_team_lead=True,
        current_task_id="req-a1",
        current_root_task_id="req-a1",
    )

    # Local and qualified resolution for Person A
    assert ledger.resolve_label("S1", scope=scope_a1).record_id == "sub-a1-1"
    assert ledger.resolve_label("T1.S1", scope=scope_a1).record_id == "sub-a1-1"
    assert ledger.resolve_label("Q1", scope=scope_a1).record_id == "q-a1-1"
    assert ledger.resolve_label("A1", scope=scope_a1).record_id == "att-a1-1"
    assert ledger.resolve_label("R1", scope=scope_a1).record_id == "rep-a1-1"
    assert ledger.resolve_label("T3.S1", scope=scope_a1, require_own_request=False).record_id == "sub-a2-1"

    # Closed label refused when require_open=True with valid open labels list
    with pytest.raises(LabelResolutionError) as closed_exc:
        ledger.resolve_label("S2", scope=scope_a1, expected_kind=LABEL_KIND_SUBTASK, require_open=True)
    assert closed_exc.value.code == "closed_label"
    assert "S1" in closed_exc.value.valid_open_labels
    assert "S2" not in closed_exc.value.valid_open_labels
    assert all("T2" not in lbl for lbl in closed_exc.value.valid_open_labels)
    assert all("T4" not in lbl for lbl in closed_exc.value.valid_open_labels)

    # Closed label allowed when require_open=False (e.g. inspect_work_ledger)
    assert ledger.resolve_label("S2", scope=scope_a1, require_open=False).record_id == "sub-a1-2"

    # C02: Another person's label (T2 / T2.S1) MUST be refused as unknown_label, never confirming existence
    for other_person_label in ("T2", "T2.S1", "T4", "T4.S1"):
        with pytest.raises(LabelResolutionError) as other_exc:
            ledger.resolve_label(other_person_label, scope=scope_a1, require_open=False)
        assert other_exc.value.code == "unknown_label"
        assert "T2" not in str(other_exc.value).replace(other_person_label, "")
        assert "T4" not in str(other_exc.value).replace(other_person_label, "")

    # C02: Acting on another request of the SAME person (T3.S1) is refused when require_own_request=True
    with pytest.raises(LabelResolutionError) as cross_req_exc:
        ledger.resolve_label(
            "T3.S1", scope=scope_a1, expected_kind=LABEL_KIND_SUBTASK, require_own_request=True
        )
    assert cross_req_exc.value.code == "other_request_label"
    assert cross_req_exc.value.valid_open_labels == ("S1",)

    # C02: Ownerless system work sees ONLY ownerless entries
    scope_sys = LedgerVisibilityScope(
        verified_person_ref=None, is_team_lead=True, current_task_id="sys-1", current_root_task_id="sys-1"
    )
    assert [t.label for t in ledger.list_tasks(scope=scope_sys)] == ["T4"]
    with pytest.raises(LabelResolutionError) as sys_exc:
        ledger.resolve_label("T1.S1", scope=scope_sys)
    assert sys_exc.value.code == "unknown_label"


def test_per_task_digest_cursor_isolated_across_parallel_lanes_c01(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    ledger = WorkLedger(repository=store, team_id="team-1", owner_agent_id="lead-1")
    ledger.register_task(task_id="lane-a", root_task_id="lane-a", person_ref="person-a")
    ledger.register_task(task_id="lane-b", root_task_id="lane-b", person_ref="person-a")

    res = ledger.apply_changes(
        WorkLedgerChanges(
            events=(
                WorkLedgerEventAppend(
                    event_id="ev-a1",
                    task_id="lane-a",
                    root_task_id="lane-a",
                    person_ref="person-a",
                    kind="task.result",
                    effect="delegated_resolved",
                    summary="Lane A S1 finished",
                ),
                WorkLedgerEventAppend(
                    event_id="ev-b1",
                    task_id="lane-b",
                    root_task_id="lane-b",
                    person_ref="person-a",
                    kind="task.result",
                    effect="delegated_resolved",
                    summary="Lane B S1 finished",
                ),
            )
        )
    )
    assert len(res.appended_event_seqs) == 2
    seq_a, seq_b = res.appended_event_seqs

    # Lane A finishes and advances its own cursor past seq_b; Lane B's cursor MUST remain 0.
    ledger.advance_digest_cursor(task_id="lane-a", cursor_seq=seq_b)
    task_a = ledger.get_task("lane-a")
    task_b = ledger.get_task("lane-b")
    assert task_a is not None and task_a.digest_cursor_seq == seq_b
    assert task_b is not None and task_b.digest_cursor_seq == 0

    scope_b = LedgerVisibilityScope(
        verified_person_ref="person-a",
        is_team_lead=False,
        current_task_id="lane-b",
        current_root_task_id="lane-b",
    )
    unseen_b = ledger.list_events_since(after_seq=task_b.digest_cursor_seq, scope=scope_b)
    assert [ev.event_id for ev in unseen_b] == ["ev-b1"]
    assert seq_a < seq_b


def test_terminalization_auto_closes_ledger_and_startup_reconciles_drift_c08(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    store = _make_store(tmp_path)
    ledger = WorkLedger(repository=store, team_id="team-1", owner_agent_id="lead-1")

    # Save open task with ledger task + S1 + open wait
    store.save_task_runtime(
        owner_agent_id="lead-1",
        owner_agent_name="Lead",
        team_id="team-1",
        owner_named_agent_type="TeamArchitect",
        runtime_state_json=_snapshot_json("task-term-1", state=ProgressState.IN_PROGRESS),
        expect_existing=False,
        work_ledger_changes=WorkLedgerChanges(
            task_upserts=(
                WorkLedgerTaskUpsert(
                    task_id="task-term-1", root_task_id="task-term-1", person_ref="person-a"
                ),
            ),
            label_allocations=(
                WorkLedgerLabelAllocation(
                    task_id="task-term-1",
                    label_kind=LABEL_KIND_SUBTASK,
                    record_id="sub-term-1",
                ),
            ),
            wait_upserts=(
                WorkLedgerWaitUpsert(
                    wait_id="question:q-1",
                    task_id="task-term-1",
                    wait_kind="question",
                    summary="Waiting on Q1",
                ),
            ),
        ),
    )
    assert ledger.get_task("task-term-1").is_open  # type: ignore[union-attr]
    assert len(ledger.list_labels(task_id="task-term-1", open_only=True)) == 1
    assert len(ledger.list_waits(task_id="task-term-1", open_only=True)) == 1

    # Single-task terminal save (save_task_runtime_task) MUST close ledger task, labels, and waits atomically.
    term_record = TaskTerminalizationRecord(
        task_id="task-term-1",
        terminal_state=ProgressState.FAILED,
        timestamp=datetime.now(timezone.utc).isoformat(),
        archive_id="arch-1",
    )
    task_snap = TaskSnapshotRecord(
        task_id="task-term-1",
        task=Task(task_id="task-term-1", task_type=MessageMetaType.REQUEST, problem_statement="x"),
        header=MessageHeader(
            from_agent_id="edge-1", to_routing_path="lead-1", response_routing_key="edge-1", agent_signature=""
        ),
        meta=MessageMeta(user_id="person-a"),
        owner_person_id="person-a",
        state=ProgressState.FAILED,
    )
    store.save_task_runtime_task(
        owner_agent_id="lead-1",
        task=task_snap,
        task_plan_links={},
        task_objective_links={},
        plan_objective_links={},
        terminalization_record=term_record,
    )
    closed_task = ledger.get_task("task-term-1")
    assert closed_task is not None and closed_task.state == "failed" and not closed_task.is_open
    assert ledger.list_labels(task_id="task-term-1", open_only=True) == []
    assert ledger.list_waits(task_id="task-term-1", open_only=True) == []

    # Startup reconciliation closes drifted open rows and logs a warning
    ledger.register_task(task_id="task-drifted", root_task_id="task-drifted", person_ref="person-a")
    fake_tm = SimpleNamespace(
        get_task_info=lambda tid: SimpleNamespace(state=ProgressState.CANCELLED)
        if tid == "task-drifted"
        else None,
        is_terminal_state=lambda st: st in {ProgressState.COMPLETED, ProgressState.FAILED, ProgressState.CANCELLED},
        get_task_from_db=lambda _tid: None,
    )
    with caplog.at_level(logging.WARNING):
        reconciled = ledger.reconcile_terminal_tasks(fake_tm)
    assert reconciled == ["task-drifted"]
    assert "work_ledger_terminal_reconciled" in caplog.text
    drifted_after = ledger.get_task("task-drifted")
    assert drifted_after is not None and drifted_after.state == "cancelled"


def test_handback_ledger_snapshot_roundtrip_and_250_delegation_bounds_c10(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    old_holder = WorkLedger(repository=store, team_id="team-1", owner_agent_id="worker-old")
    new_holder = WorkLedger(repository=store, team_id="team-1", owner_agent_id="worker-new")

    old_holder.apply_changes(
        WorkLedgerChanges(
            task_upserts=(
                WorkLedgerTaskUpsert(
                    task_id="task-hb-1",
                    root_task_id="req-hb-1",
                    person_ref="person-a",
                    history_summary="x" * 5000,
                    assumptions=[
                        {"assumption_id": f"assump-{i}", "text": f"Assumption {i}"}
                        for i in range(1, 61)
                    ],
                    held_actions=[
                        {
                            "action_id": f"act-{i}",
                            "action_type": "send_email",
                            "summary": f"Action {i}",
                            "state": "outcome_unknown" if i == 1 else "held",
                        }
                        for i in range(1, 61)
                    ],
                ),
            ),
            label_allocations=tuple(
                [
                    WorkLedgerLabelAllocation(
                        task_id="task-hb-1",
                        label_kind=LABEL_KIND_SUBTASK,
                        record_id=f"child-{i}",
                        state="open" if i > 200 else "resolved",
                        metadata={"holder": "worker-sub"},
                    )
                    for i in range(1, 251)
                ]
                + [
                    WorkLedgerLabelAllocation(
                        task_id="task-hb-1",
                        label_kind=LABEL_KIND_QUESTION,
                        record_id=f"q-{i}",
                        state="open",
                        metadata={"purpose": "input"},
                    )
                    for i in range(1, 61)
                ]
                + [
                    WorkLedgerLabelAllocation(
                        task_id="task-hb-1",
                        label_kind=LABEL_KIND_ATTACHMENT,
                        record_id="att-1",
                    ),
                    WorkLedgerLabelAllocation(
                        task_id="task-hb-1",
                        label_kind=LABEL_KIND_REPORT,
                        record_id="rep-1",
                    ),
                ]
            ),
        ),
        durable=True,
    )

    snapshot = old_holder.export_ledger_snapshot("task-hb-1")
    assert snapshot is not None
    # C10: Schema bounds enforced; open delegations prioritized first; true counters preserved.
    assert len(snapshot["delegations"]) == MAX_SNAPSHOT_DELEGATIONS
    assert len(snapshot["questions"]) == MAX_SNAPSHOT_QUESTIONS
    assert len(snapshot["assumptions"]) == MAX_SNAPSHOT_ASSUMPTIONS
    assert len(snapshot["held_actions"]) == MAX_SNAPSHOT_HELD_ACTIONS
    assert len(snapshot["history_summary"]) == MAX_SNAPSHOT_HISTORY_SUMMARY
    assert snapshot["counters"] == {"subtask": 250, "question": 60, "attachment": 1, "report": 1}
    # All 50 open delegations (201..250) were exported ahead of resolved ones!
    exported_numbers = {d["number"] for d in snapshot["delegations"]}
    assert set(range(201, 251)).issubset(exported_numbers)
    # outcome_unknown preserved
    assert snapshot["held_actions"][0]["state"] == "outcome_unknown"

    # Wire validation: task.handback carries ledger_snapshot with zero string labels ("S1", "Q1", "T1") on wire.
    handback_body = build_task_handback_body(
        handback_id="hb-1",
        task_id="task-hb-1",
        disposition="interrupted",
        launch_id="launch-1",
        reason="lease_lost",
        custody_token=2,
        interrupted_at=datetime.now(timezone.utc),
        ledger=snapshot,
    )
    body_model("task.handback")[0].validate_python(handback_body)
    serialized_hb = json.dumps(handback_body)
    assert '"S250"' not in serialized_hb and '"Q1"' not in serialized_hb and '"T1"' not in serialized_hb

    # Decode handback -> TaskRedispatchNoticeV1 -> task.request.reassignment.ledger -> decode_reassignment_notice
    from custom_messages.wire.frame import ReplayKey, VerifiedFrame

    fake_verified = VerifiedFrame(
        raw={"body": handback_body},
        body=body_model("task.handback")[0].validate_python(handback_body),
        frame=SimpleNamespace(kind="task.handback", issuer=SimpleNamespace(agent="worker-old", runtime="rt-1")),  # type: ignore[arg-type]
        certificate=None,
        authority=None,
        session=SimpleNamespace(agent_type="ResearchAgent"),  # type: ignore[arg-type]
        replay_key=ReplayKey(installation="inst", runtime="rt-1", membership_epoch=1, message_id="hb-1"),
        frame_digest="0" * 64,
    )
    decoded_hb = decode_task_handback(fake_verified)  # type: ignore[arg-type]
    assert decoded_hb.ledger == snapshot

    notice = TaskRedispatchNoticeV1(
        handback_id=decoded_hb.handback_id,
        prior_disposition="interrupted",
        prior_worker_agent_id=decoded_hb.sender_agent_id,
        interruption_count=1,
        interrupted_at_utc=datetime.now(timezone.utc),
        dispatched_actions=(
            DispatchedActionNoteV1(
                action_id="act-1", action_type="send_email", status="outcome_unknown", summary="Action 1"
            ),
        ),
        ledger_snapshot=decoded_hb.ledger,
    )
    reassignment_body = build_reassignment_body(notice)
    req_body = build_delegated_task_request_body(
        task_id="task-hb-1",
        target_kind="agent",
        target_id="worker-new",
        instructions="Continue task",
        root_task_id="req-hb-1",
        reply_target="agent",
        reply_id="lead-1",
        reassignment=notice,
    )
    body_model("task.request")[0].validate_python(req_body)
    decoded_notice = decode_reassignment_notice(reassignment_body)
    assert decoded_notice.ledger_snapshot == snapshot

    # New holder restores snapshot and continues numbering from S251 / Q61 / A2 / R2 with zero collision!
    new_holder.register_task(task_id="task-hb-1", root_task_id="req-hb-1", person_ref="person-a")
    restored = new_holder.restore_ledger_snapshot(
        task_id="task-hb-1", snapshot=decoded_notice.ledger_snapshot or {}, durable=True
    )
    assert restored.subtask_counter == 250
    assert restored.question_counter == 60
    assert restored.attachment_counter == 1
    assert restored.report_counter == 1
    assert restored.held_actions[0]["state"] == "outcome_unknown"

    next_s = new_holder.allocate_label(
        task_id="task-hb-1", label_kind=LABEL_KIND_SUBTASK, record_id="child-251"
    )
    next_q = new_holder.allocate_label(
        task_id="task-hb-1", label_kind=LABEL_KIND_QUESTION, record_id="q-61"
    )
    next_a = new_holder.allocate_label(
        task_id="task-hb-1", label_kind=LABEL_KIND_ATTACHMENT, record_id="att-2"
    )
    next_r = new_holder.allocate_label(
        task_id="task-hb-1", label_kind=LABEL_KIND_REPORT, record_id="rep-2"
    )
    assert (next_s.label, next_q.label, next_a.label, next_r.label) == ("S251", "Q61", "A2", "R2")
    # Restored open delegation S250 still resolves on new holder!
    new_scope = LedgerVisibilityScope(
        verified_person_ref="person-a",
        is_team_lead=False,
        current_task_id="task-hb-1",
        current_root_task_id="req-hb-1",
    )
    assert new_holder.resolve_label("S250", scope=new_scope).record_id == "child-250"


def _snapshot_json_many(task_states: dict[str, ProgressState]) -> str:
    records = [
        TaskSnapshotRecord(
            task_id=tid,
            task=Task(task_id=tid, task_type=MessageMetaType.REQUEST, problem_statement=f"Handle {tid}"),
            header=MessageHeader(
                from_agent_id="edge-1",
                to_routing_path="lead-1",
                response_routing_key="edge-1",
                agent_signature="",
            ),
            meta=MessageMeta(),
            owner_person_id="person-a",
            state=st,
        )
        for tid, st in task_states.items()
    ]
    snap = RuntimeSnapshotV3(schema_version=3, tasks=records)
    return json.dumps(snap.model_dump(mode="json"))


@pytest.mark.asyncio
async def test_c11_startup_reconciliation_adoption_retirement_and_handback_reason(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    store = _make_store(tmp_path)
    ledger = WorkLedger(repository=store, team_id="team-1", owner_agent_id="lead-1")

    # 1. Startup recovery calls WorkLedger.reconcile_terminal_tasks even when no snapshot was restored.
    ledger.register_task(task_id="task-drifted-startup", root_task_id="task-drifted-startup", person_ref="person-a")
    ledger.allocate_label(task_id="task-drifted-startup", label_kind=LABEL_KIND_SUBTASK, record_id="sub-drift")

    class _SyncOps:
        async def run(self, fn: Any, *args: Any, **kwargs: Any) -> Any:
            return fn(*args, **kwargs)

    fake_tm = SimpleNamespace(operations_runtime=_SyncOps(), runtime_state_store=store, get_task_info=lambda _tid: None, get_task_from_db=lambda tid: {"status": ProgressState.COMPLETED}
        if tid == "task-drifted-startup"
        else None, is_terminal_state=lambda st: st in {ProgressState.COMPLETED, ProgressState.FAILED, ProgressState.CANCELLED}, runtime_snapshot_coordinator=SimpleNamespace(get_stored_runtime_team_id=lambda: None, restore_runtime_state=lambda: None))
    fake_deferred = SimpleNamespace(
        stored_team_id=lambda: _async_val(None),
        restore=lambda: _async_val(False),
    )
    fake_agent = SimpleNamespace(
        id="lead-1",
        team_id="team-1",
        is_team_lead=False,
        same_role_runtime_takeover_enabled=False,
        task_manager=fake_tm,
        deferred_inbox=fake_deferred,
        logger=logging.getLogger("test_c11"),
    )
    with caplog.at_level(logging.WARNING):
        await recover_runtime_after_restart(fake_agent)
    drifted = ledger.get_task("task-drifted-startup")
    assert drifted is not None and not drifted.is_open and drifted.state == "completed"
    assert ledger.list_labels(task_id="task-drifted-startup", open_only=True) == []
    assert "work_ledger_terminal_reconciled" in caplog.text

    # 2. commit_incremental_task_adoption retiring excluded source tasks closes their ledger rows & labels.
    store.save_task_runtime(
        owner_agent_id="src-agent",
        owner_agent_name="Src",
        team_id="team-1",
        owner_named_agent_type="ResearchAgent",
        runtime_state_json=_snapshot_json_many(
            {"task-keep": ProgressState.IN_PROGRESS, "task-retire": ProgressState.IN_PROGRESS}
        ),
        expect_existing=False,
        work_ledger_changes=WorkLedgerChanges(
            task_upserts=(
                WorkLedgerTaskUpsert(task_id="task-keep", root_task_id="task-keep", person_ref="person-a"),
                WorkLedgerTaskUpsert(task_id="task-retire", root_task_id="task-retire", person_ref="person-a"),
            ),
            label_allocations=(
                WorkLedgerLabelAllocation(
                    task_id="task-retire", label_kind=LABEL_KIND_SUBTASK, record_id="sub-retire"
                ),
            ),
        ),
    )
    src_row = store.load_task_runtime_by_owner("src-agent")[0]
    remaining_row = TaskRuntimeSnapshotRow(
        owner_agent_id="src-agent",
        owner_agent_name="Src",
        team_id="team-1",
        owner_named_agent_type="ResearchAgent",
        runtime_state_json=_snapshot_json_many({"task-keep": ProgressState.IN_PROGRESS}),
        updated_at=None,
    )
    store.commit_incremental_task_adoption(
        source=src_row,
        remaining_source=remaining_row,
        replacement=None,
        adopted_task_ids=(),
        expect_replacement_existing=False,
    )
    src_ledger = WorkLedger(repository=store, team_id="team-1", owner_agent_id="src-agent")
    retired_row = src_ledger.get_task("task-retire")
    assert retired_row is not None and not retired_row.is_open and retired_row.state == "abandoned"
    assert src_ledger.list_labels(task_id="task-retire", open_only=True) == []
    kept_row = src_ledger.get_task("task-keep")
    assert kept_row is not None and kept_row.is_open

    # 3. Explicit handed_back closure passed on removal save is NOT overwritten with blanket 'completed'.
    store.save_task_runtime(
        owner_agent_id="src-agent",
        owner_agent_name="Src",
        team_id="team-1",
        owner_named_agent_type="ResearchAgent",
        runtime_state_json=_snapshot_json_many(
            {"task-keep": ProgressState.IN_PROGRESS, "task-hb": ProgressState.IN_PROGRESS}
        ),
        expect_existing=True,
        work_ledger_changes=WorkLedgerChanges(
            task_upserts=(
                WorkLedgerTaskUpsert(task_id="task-hb", root_task_id="task-hb", person_ref="person-a"),
            )
        ),
    )
    store.save_task_runtime(
        owner_agent_id="src-agent",
        owner_agent_name="Src",
        team_id="team-1",
        owner_named_agent_type="ResearchAgent",
        runtime_state_json=_snapshot_json_many({"task-keep": ProgressState.IN_PROGRESS}),
        expect_existing=True,
        work_ledger_changes=WorkLedgerChanges(
            task_closures=(WorkLedgerTaskClosure(task_id="task-hb", terminal_state="handed_back"),)
        ),
    )
    hb_row = src_ledger.get_task("task-hb")
    assert hb_row is not None and hb_row.state == "handed_back"


async def _async_val(val: Any) -> Any:
    return val


def test_c12_clear_task_runtime_preserves_monotonic_counters_and_event_seq(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    ledger = WorkLedger(repository=store, team_id="team-1", owner_agent_id="lead-1")

    t1 = ledger.register_task(task_id="task-1", root_task_id="task-1", person_ref="person-a")
    assert t1.label == "T1"
    ev1 = ledger.apply_changes(
        WorkLedgerChanges(
            events=(
                WorkLedgerEventAppend(
                    event_id="ev-before-clear",
                    task_id="task-1",
                    root_task_id="task-1",
                    person_ref="person-a",
                    kind="task.request",
                    effect="task_admitted",
                    summary="T1 admitted",
                ),
            )
        )
    )
    assert ev1.appended_event_seqs == (1,)

    # Going idle clears active_task_runtime, but MUST preserve agent_work_ledger_counters & closed T1!
    store.clear_task_runtime("lead-1")
    t1_after_clear = ledger.get_task("task-1")
    assert t1_after_clear is not None and not t1_after_clear.is_open

    t2 = ledger.register_task(task_id="task-2", root_task_id="task-2", person_ref="person-a")
    assert t2.label == "T2"
    ev2 = ledger.apply_changes(
        WorkLedgerChanges(
            events=(
                WorkLedgerEventAppend(
                    event_id="ev-after-clear",
                    task_id="task-2",
                    root_task_id="task-2",
                    person_ref="person-a",
                    kind="task.request",
                    effect="task_admitted",
                    summary="T2 admitted",
                ),
            )
        )
    )
    assert ev2.appended_event_seqs == (2,)

    # Model referencing old T1 is refused as closed_label (never silently mapped to T2).
    scope = LedgerVisibilityScope(
        verified_person_ref="person-a", is_team_lead=True, current_task_id="task-2", current_root_task_id="task-2"
    )
    with pytest.raises(LabelResolutionError) as exc_info:
        ledger.resolve_label("T1", scope=scope, require_open=True)
    assert exc_info.value.code == "closed_label"
    assert exc_info.value.valid_open_labels == ("T2",)


def test_c13_reassignment_preserves_attachment_labels_a1_a2_and_higher_counter(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    old_holder = WorkLedger(repository=store, team_id="team-1", owner_agent_id="worker-old")
    new_holder = WorkLedger(repository=store, team_id="team-1", owner_agent_id="worker-new")

    attachments = [
        SimpleNamespace(attachment_id="att-a", filename="alpha.csv", kind="file", content_type="text/csv"),
        SimpleNamespace(attachment_id="att-b", filename="beta.pdf", kind="file", content_type="application/pdf"),
    ]
    old_info = SimpleNamespace(
        task=SimpleNamespace(task_id="task-att", parent_task_id=None, attachments=attachments),
        meta=SimpleNamespace(redispatch_notice=None),
        owner_person_id="person-a",
        protocol1_root_task_id="req-att",
    )
    old_changes = build_admission_work_ledger_changes(old_info)
    assert old_changes is not None
    old_holder.apply_changes(old_changes, durable=True)
    assert old_holder.get_label_by_record_id(label_kind=LABEL_KIND_ATTACHMENT, record_id="att-a", task_id="task-att").label == "A1"  # type: ignore[union-attr]
    assert old_holder.get_label_by_record_id(label_kind=LABEL_KIND_ATTACHMENT, record_id="att-b", task_id="task-att").label == "A2"  # type: ignore[union-attr]

    # Old holder also attached a 3rd file later during execution (counter -> 3).
    a3 = old_holder.allocate_label(
        task_id="task-att", label_kind=LABEL_KIND_ATTACHMENT, record_id="att-c"
    )
    assert a3.label == "A3"
    snapshot = old_holder.export_ledger_snapshot("task-att")
    assert snapshot is not None and snapshot["counters"]["attachment"] == 3

    # New holder admits reassigned task with the same 2 request attachments + ledger_snapshot.
    new_info = SimpleNamespace(
        task=SimpleNamespace(task_id="task-att", parent_task_id=None, attachments=attachments),
        meta=SimpleNamespace(redispatch_notice=SimpleNamespace(ledger_snapshot=snapshot)),
        owner_person_id="person-a",
        protocol1_root_task_id="req-att",
    )
    new_changes = build_admission_work_ledger_changes(new_info)
    assert new_changes is not None
    new_holder.apply_changes(new_changes, durable=True)

    # C13: Request attachments keep identical A1 and A2 (never A3/A4), AND counter stays 3 so next is A4.
    new_a1 = new_holder.get_label_by_record_id(
        label_kind=LABEL_KIND_ATTACHMENT, record_id="att-a", task_id="task-att"
    )
    new_a2 = new_holder.get_label_by_record_id(
        label_kind=LABEL_KIND_ATTACHMENT, record_id="att-b", task_id="task-att"
    )
    assert new_a1 is not None and new_a1.label == "A1" and new_a1.is_open
    assert new_a2 is not None and new_a2.label == "A2" and new_a2.is_open
    new_next = new_holder.allocate_label(
        task_id="task-att", label_kind=LABEL_KIND_ATTACHMENT, record_id="att-d"
    )
    assert new_next.label == "A4"


def test_c14_same_agent_readmission_reopens_labels_and_refuses_explicit_collision(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    store = _make_store(tmp_path)
    worker = WorkLedger(repository=store, team_id="team-1", owner_agent_id="worker-1")

    attachments = [
        SimpleNamespace(attachment_id="att-1", filename="doc1.txt", kind="file", content_type="text/plain"),
        SimpleNamespace(attachment_id="att-2", filename="doc2.txt", kind="file", content_type="text/plain"),
    ]
    first_info = SimpleNamespace(
        task=SimpleNamespace(task_id="task-re", parent_task_id=None, attachments=attachments),
        meta=SimpleNamespace(redispatch_notice=None),
        owner_person_id="person-a",
        protocol1_root_task_id="req-re",
    )
    worker.apply_changes(build_admission_work_ledger_changes(first_info), durable=True)  # type: ignore[arg-type]
    worker.allocate_label(task_id="task-re", label_kind=LABEL_KIND_SUBTASK, record_id="sub-1")
    worker.allocate_label(task_id="task-re", label_kind=LABEL_KIND_SUBTASK, record_id="sub-2")
    worker.allocate_label(task_id="task-re", label_kind=LABEL_KIND_QUESTION, record_id="q-1")
    worker.update_label_state(
        task_id="task-re", label_kind=LABEL_KIND_SUBTASK, record_id="sub-2", state="resolved"
    )

    snapshot = worker.export_ledger_snapshot("task-re")
    assert snapshot is not None

    # Close task (e.g. after not_started handback or lease loss) -> all labels closed.
    worker.close_task(task_id="task-re", terminal_state="handed_back", durable=True)
    assert worker.list_labels(task_id="task-re", open_only=True) == []

    # Same worker pulls the same task again with the snapshot -> A1, A2, S1, Q1 reopen; S2 stays resolved/closed.
    readmit_info = SimpleNamespace(
        task=SimpleNamespace(task_id="task-re", parent_task_id=None, attachments=attachments),
        meta=SimpleNamespace(redispatch_notice=SimpleNamespace(ledger_snapshot=snapshot)),
        owner_person_id="person-a",
        protocol1_root_task_id="req-re",
    )
    worker.apply_changes(build_admission_work_ledger_changes(readmit_info), durable=True)  # type: ignore[arg-type]

    scope = LedgerVisibilityScope(
        verified_person_ref="person-a",
        is_team_lead=False,
        current_task_id="task-re",
        current_root_task_id="req-re",
    )
    assert worker.resolve_label("A1", scope=scope, require_open=True).record_id == "att-1"
    assert worker.resolve_label("A2", scope=scope, require_open=True).record_id == "att-2"
    assert worker.resolve_label("S1", scope=scope, require_open=True).record_id == "sub-1"
    assert worker.resolve_label("Q1", scope=scope, require_open=True).record_id == "q-1"
    with pytest.raises(LabelResolutionError) as s2_exc:
        worker.resolve_label("S2", scope=scope, require_open=True)
    assert s2_exc.value.code == "closed_label"

    # C14: Explicit snapshot number colliding with a DIFFERENT record_id refuses with warning, never overwrites.
    colliding_snapshot = {
        "delegations": [{"task_id": "sub-DIFFERENT", "number": 1, "state": "open"}],
        "questions": [],
        "assumptions": [],
        "held_actions": [],
        "counters": {"subtask": 2, "question": 1, "attachment": 2, "report": 0},
    }
    with caplog.at_level(logging.WARNING):
        worker.restore_ledger_snapshot(task_id="task-re", snapshot=colliding_snapshot, durable=True)
    assert "work_ledger_snapshot_number_collision" in caplog.text
    s1_after = worker.get_label(task_id="task-re", label_kind=LABEL_KIND_SUBTASK, label_number=1)
    assert s1_after is not None and s1_after.record_id == "sub-1"


def test_c15_admission_canonical_owner_person_id_and_root_task_id(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    ledger = WorkLedger(repository=store, team_id="team-1", owner_agent_id="lead-1")

    # 1. Edge-admitted task with thread record carrying opaque person_ref MUST keep canonical owner_person_id.
    edge_info = SimpleNamespace(
        task=SimpleNamespace(task_id="edge-task-1", parent_task_id=None, attachments=[]),
        meta=MessageMeta(user_id="unchecked-meta-user"),
        owner_person_id="person-canonical-1",
        protocol1_root_task_id=None,
    )
    thread_changes = ThreadRecordChanges(
        upsert_records=(
            TaskThreadRecordRow(
                team_id="team-1",
                owner_agent_id="lead-1",
                task_id="edge-task-1",
                requester_target="edge",
                requester_id="edge-gw-1",
                requester_role="edge",
                person_ref="opaque-p1-person-ref-xyz",
                delivery_ref="deliv-1",
                delivery_edge="edge-gw-1",
                root_task_id="edge-task-1",
                parent_task_id=None,
                origin="edge",
                authority_token_id=None,
                authority_bound_type=None,
                authority_bound_id=None,
                authority_schedule_id=None,
                topology="direct",
                intent_version=1,
                conversation_id="conv-1",
                status="open",
                created_at="2026-12-06T00:00:00+00:00",
                updated_at="2026-12-06T00:00:00+00:00",
            ),
        )
    )
    edge_changes = build_admission_work_ledger_changes(edge_info, thread_changes=thread_changes)
    assert edge_changes is not None
    ledger.apply_changes(edge_changes, durable=True)
    edge_row = ledger.get_task("edge-task-1")
    assert edge_row is not None and edge_row.person_ref == "person-canonical-1"
    scope_canonical = LedgerVisibilityScope(
        verified_person_ref="person-canonical-1",
        is_team_lead=True,
        current_task_id="edge-task-1",
        current_root_task_id="edge-task-1",
    )
    assert is_task_visible(edge_row, scope_canonical)

    # 2. Ownerless system task whose MessageMeta carries unchecked user_id MUST get person_ref=None.
    sys_info = SimpleNamespace(
        task=SimpleNamespace(task_id="sys-task-1", parent_task_id=None, attachments=[]),
        meta=MessageMeta(user_id="spoofed-body-user"),
        owner_person_id=None,
        protocol1_root_task_id=None,
    )
    sys_changes = build_admission_work_ledger_changes(sys_info)
    assert sys_changes is not None
    ledger.apply_changes(sys_changes, durable=True)
    sys_row = ledger.get_task("sys-task-1")
    assert sys_row is not None and sys_row.person_ref is None

    # 3. Child/recovery task without thread record inherits protocol1_root_task_id or parent_root_task_id.
    child_p1 = SimpleNamespace(
        task=SimpleNamespace(task_id="plan-step-1", parent_task_id="edge-task-1", attachments=[]),
        meta=MessageMeta(),
        owner_person_id="person-canonical-1",
        protocol1_root_task_id="edge-task-1",
    )
    ledger.apply_changes(build_admission_work_ledger_changes(child_p1), durable=True)  # type: ignore[arg-type]
    child_p1_row = ledger.get_task("plan-step-1")
    assert child_p1_row is not None and child_p1_row.root_task_id == "edge-task-1"
    assert is_task_in_own_request(child_p1_row, scope_canonical)

    child_parent = SimpleNamespace(
        task=SimpleNamespace(task_id="recovery-step-2", parent_task_id="plan-step-1", attachments=[]),
        meta=MessageMeta(),
        owner_person_id="person-canonical-1",
        protocol1_root_task_id=None,
    )
    ledger.apply_changes(
        build_admission_work_ledger_changes(child_parent, parent_root_task_id="edge-task-1"),  # type: ignore[arg-type]
        durable=True,
    )
    child_parent_row = ledger.get_task("recovery-step-2")
    assert child_parent_row is not None and child_parent_row.root_task_id == "edge-task-1"
    assert is_task_in_own_request(child_parent_row, scope_canonical)


@pytest.mark.asyncio
async def test_c16_send_task_handback_survives_export_failure_and_closes_handed_back(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    store = _make_store(tmp_path)
    ledger = WorkLedger(repository=store, team_id="team-1", owner_agent_id="worker-1")
    ledger.register_task(task_id="task-hb-err", root_task_id="req-hb", person_ref="person-a")
    ledger.register_task(task_id="task-hb-ok", root_task_id="req-hb", person_ref="person-a")

    published: list[dict[str, Any]] = []

    bridge = object.__new__(AgentProtocol1WorkBridge)
    bridge.team_id = "team-1"
    bridge.agent_id = "worker-1"
    bridge._logger = logging.getLogger("test_c16")
    bridge._outbox = SimpleNamespace(cancel_unsent_for_task=lambda **_kw: 0)  # type: ignore[assignment]
    bridge._identity_provider = lambda: SimpleNamespace(installation="inst-1", runtime="rt-1")  # type: ignore[assignment,return-value]

    async def _fake_enqueue(**kwargs: Any) -> PublishAttemptResult:
        published.append(kwargs)
        return PublishAttemptResult(entry=SimpleNamespace(entry_id="out-1"), status="published", published=True)  # type: ignore[arg-type]

    bridge._enqueue_and_publish_checked = _fake_enqueue  # type: ignore[method-assign]

    # Case 1: export_ledger_snapshot raises -> warning logged, schema-valid task.handback STILL sent without ledger.
    failing_ledger = SimpleNamespace(
        export_ledger_snapshot=lambda _tid: (_ for _ in ()).throw(RuntimeError("database is locked")),
        close_task=ledger.close_task,
    )
    bridge._work_ledger = lambda: failing_ledger  # type: ignore[method-assign]
    with caplog.at_level(logging.WARNING):
        res_err = await bridge.send_task_handback(
            task_id="task-hb-err",
            disposition="not_started",
            reason="confirmation_timeout",
            reply_target="agent",
            reply_id="lead-1",
            handback_id="hb-err-1",
        )
    assert res_err.published is True
    assert "work_ledger_handback_export_failed" in caplog.text
    assert len(published) == 1
    assert "ledger" not in published[0]["body"]
    body_model("task.handback")[0].validate_python(published[0]["body"])
    err_row = ledger.get_task("task-hb-err")
    assert err_row is not None and err_row.state == "handed_back"

    # Case 2: normal handback exports ledger snapshot and closes task as handed_back.
    bridge._work_ledger = lambda: ledger  # type: ignore[method-assign]
    res_ok = await bridge.send_task_handback(
        task_id="task-hb-ok",
        disposition="not_started",
        reason="lease_lost",
        reply_target="agent",
        reply_id="lead-1",
        handback_id="hb-ok-1",
    )
    assert res_ok.published is True
    assert "ledger" in published[1]["body"]
    body_model("task.handback")[0].validate_python(published[1]["body"])
    ok_row = ledger.get_task("task-hb-ok")
    assert ok_row is not None and ok_row.state == "handed_back"


def test_c17_transfer_work_ledger_reanchors_digest_cursor_to_target_event_seq(tmp_path: Path) -> None:
    repo = SqliteRuntimeStateRepository(db_path=str(tmp_path / "transfer.db"))
    src_ledger = WorkLedger(repository=repo, team_id="team-1", owner_agent_id="lead-old")
    dst_ledger = WorkLedger(repository=repo, team_id="team-1", owner_agent_id="lead-new")

    src_ledger.register_task(task_id="task-adopt", root_task_id="task-adopt", person_ref="person-a")
    # Advance source event sequence far ahead of target (target is at seq=0).
    src_events = tuple(
        WorkLedgerEventAppend(
            event_id=f"src-ev-{i}",
            task_id="task-adopt",
            root_task_id="task-adopt",
            person_ref="person-a",
            kind="task.progress",
            effect="progress",
            summary=f"Source step {i}",
        )
        for i in range(1, 26)
    )
    src_ledger.apply_changes(WorkLedgerChanges(events=src_events), durable=True)
    src_ledger.advance_digest_cursor(task_id="task-adopt", cursor_seq=25)
    assert src_ledger.get_task("task-adopt").digest_cursor_seq == 25  # type: ignore[union-attr]

    with repo._connect_durable() as conn:
        moved = transfer_work_ledger_on_conn(
            conn,
            repo._dialect,
            team_id="team-1",
            source_owner_agent_ids=("lead-old",),
            target_owner_agent_id="lead-new",
            task_ids=("task-adopt",),
        )
        conn.commit()
    assert moved == 1

    adopted = dst_ledger.get_task("task-adopt")
    assert adopted is not None
    # C17: Cursor re-anchored to target's pre-transfer sequence (0), NOT source's 25.
    assert adopted.digest_cursor_seq == 0

    dst_ledger.apply_changes(
        WorkLedgerChanges(
            events=(
                WorkLedgerEventAppend(
                    event_id="dst-ev-1",
                    task_id="task-adopt",
                    root_task_id="task-adopt",
                    person_ref="person-a",
                    kind="task.result",
                    effect="delegated_resolved",
                    summary="Subtask finished on new lead",
                ),
            )
        ),
        durable=True,
    )
    scope = LedgerVisibilityScope(
        verified_person_ref="person-a",
        is_team_lead=True,
        current_task_id="task-adopt",
        current_root_task_id="task-adopt",
    )
    unseen = dst_ledger.list_events_since(after_seq=adopted.digest_cursor_seq, scope=scope)
    assert "dst-ev-1" in [ev.event_id for ev in unseen]
    assert any(ev.event_id.startswith("task_adopted:") for ev in unseen)


@pytest.mark.live
@pytest.mark.postgres
def test_c18_postgres_real_server_work_ledger_lifecycle() -> None:
    from uuid import uuid4
    from psycopg.conninfo import make_conninfo
    from storage.postgres_connection import connect_postgres

    base_dsn = (
        os.environ.get("LIVE_TEST_POSTGRES_DSN")
        or os.environ.get("UA_TEST_POSTGRES_DSN")
        or os.environ.get("POSTGRES_TEST_DSN")
        or ""
    ).strip()
    if not base_dsn:
        pytest.skip(
            "Set LIVE_TEST_POSTGRES_DSN (or UA_TEST_POSTGRES_DSN/POSTGRES_TEST_DSN) "
            "to run live PostgreSQL WorkLedger test."
        )
    schema = f"ua_work_ledger_{uuid4().hex[:12]}"
    with connect_postgres(base_dsn) as conn:
        conn.execute(f"CREATE SCHEMA {schema}")
    try:
        scoped_dsn = make_conninfo(base_dsn, options=f"-csearch_path={schema}")
        repo = PostgresRuntimeStateRepository(dsn=scoped_dsn)
        team_id = f"team-pg-wl-{int(datetime.now(timezone.utc).timestamp())}"
        ledger = WorkLedger(repository=repo, team_id=team_id, owner_agent_id="lead-pg-1")
        t1 = ledger.register_task(task_id="pg-task-1", root_task_id="pg-task-1", person_ref="person-pg")
        assert t1.label == "T1"
        s1 = ledger.allocate_label(
            task_id="pg-task-1", label_kind=LABEL_KIND_SUBTASK, record_id="pg-sub-1", idempotency_key="pg:1"
        )
        s1_dup = ledger.allocate_label(
            task_id="pg-task-1", label_kind=LABEL_KIND_SUBTASK, record_id="pg-sub-dup", idempotency_key="pg:1"
        )
        assert s1.label == "S1" and s1_dup.label == "S1" and s1_dup.record_id == "pg-sub-1"
    finally:
        with connect_postgres(base_dsn) as conn:
            conn.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")


def test_c19_closed_task_pruning_bounds_rows_and_preserves_monotonic_counters(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    ledger = WorkLedger(repository=store, team_id="team-1", owner_agent_id="lead-1")

    total = CLOSED_TASK_PRUNE_KEEP + 25
    for idx in range(1, total + 1):
        tid = f"task-hist-{idx}"
        ledger.register_task(task_id=tid, root_task_id=tid, person_ref="person-a")
        ledger.allocate_label(task_id=tid, label_kind=LABEL_KIND_SUBTASK, record_id=f"sub-{idx}")
        ledger.apply_changes(
            WorkLedgerChanges(
                wait_upserts=(
                    WorkLedgerWaitUpsert(wait_id=f"w-{idx}", task_id=tid, wait_kind="question", summary="Q"),
                )
            )
        )
        store.clear_task_runtime("lead-1")

    # Closed tasks, labels, and waits stay strictly bounded at CLOSED_TASK_PRUNE_KEEP!
    remaining_tasks = ledger.list_tasks(open_only=False)
    assert len(remaining_tasks) == CLOSED_TASK_PRUNE_KEEP
    assert len(ledger.list_labels(open_only=False)) == CLOSED_TASK_PRUNE_KEEP
    assert len(ledger.list_waits(open_only=False)) == CLOSED_TASK_PRUNE_KEEP
    assert ledger.list_tasks(open_only=True) == []

    # Counters stayed monotonic -> next task gets T(total + 1), never reusing T1.
    next_task = ledger.register_task(
        task_id="task-fresh", root_task_id="task-fresh", person_ref="person-a"
    )
    assert next_task.task_number == total + 1
    assert next_task.label == f"T{total + 1}"

    # Pruned old T1 refuses cleanly as unknown_label (never silently remapped).
    scope = LedgerVisibilityScope(
        verified_person_ref="person-a",
        is_team_lead=True,
        current_task_id="task-fresh",
        current_root_task_id="task-fresh",
    )
    with pytest.raises(LabelResolutionError) as pruned_exc:
        ledger.resolve_label("T1", scope=scope, require_open=True)
    assert pruned_exc.value.code == "unknown_label"
    assert pruned_exc.value.valid_open_labels == (f"T{total + 1}",)


def test_c20_clear_task_runtime_applies_final_work_ledger_changes_atomically(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    ledger = WorkLedger(repository=store, team_id="team-1", owner_agent_id="worker-last")

    store.save_task_runtime(
        owner_agent_id="worker-last",
        owner_agent_name="Worker",
        team_id="team-1",
        owner_named_agent_type="ResearchAgent",
        runtime_state_json=_snapshot_json("task-last", state=ProgressState.IN_PROGRESS),
        expect_existing=False,
        work_ledger_changes=WorkLedgerChanges(
            task_upserts=(
                WorkLedgerTaskUpsert(task_id="task-last", root_task_id="req-last", person_ref="person-a"),
            )
        ),
    )

    # Emptying the task list carries an R1 report allocation + explicit handed_back closure.
    store.clear_task_runtime(
        "worker-last",
        team_id="team-1",
        work_ledger_changes=WorkLedgerChanges(
            label_allocations=(
                WorkLedgerLabelAllocation(
                    task_id="task-last",
                    label_kind=LABEL_KIND_REPORT,
                    record_id="rep-final",
                    idempotency_key="rep:final",
                    summary="Final report",
                ),
            ),
            task_closures=(
                WorkLedgerTaskClosure(task_id="task-last", terminal_state="handed_back"),
            ),
        ),
    )
    row = ledger.get_task("task-last")
    assert row is not None and row.state == "handed_back"
    rep = ledger.get_label_by_record_id(
        label_kind=LABEL_KIND_REPORT, record_id="rep-final", task_id="task-last"
    )
    assert rep is not None and rep.label == "R1"
