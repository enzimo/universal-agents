"""Deterministic tests for Phase 4 Step 3 (A1): durable WorkLedger, crash-safe S/Q/A/R/T labels,
person/request scoping (C02), per-task digest cursors (C01), terminalization sync (C08),
transactional allocation (C09), and bounded task.handback.ledger round-trip (C10).
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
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
from custom_agents.runtime_state_store import RuntimeStateStore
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
    LabelResolutionError,
    LedgerVisibilityScope,
    WorkLedger,
    WorkLedgerChanges,
    WorkLedgerEventAppend,
    WorkLedgerLabelAllocation,
    WorkLedgerTaskUpsert,
    WorkLedgerWaitUpsert,
    parse_label_ref,
)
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
from storage.runtime_state_repository import SqliteRuntimeStateRepository
from storage.sql_dialect import POSTGRES
from storage.sqlite_connection import SQLITE_SYNCHRONOUS
from storage.work_ledger_sql import (
    apply_work_ledger_changes_on_conn,
    ensure_work_ledger_schema,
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
    assert any("FOR UPDATE" in sql for sql, _ in executed)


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
    fake_verified = SimpleNamespace(
        raw={"body": handback_body},
        frame=SimpleNamespace(issuer=SimpleNamespace(agent="worker-old", runtime="rt-1")),
        session=SimpleNamespace(agent_type="ResearchAgent"),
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
