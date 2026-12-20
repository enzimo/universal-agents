"""Focused regression tests for real-store coordination concurrency, stale-version refusals, and lane bookkeeping.

Covers multi-connection change-ledger and coordination-claim contention (SQLite and optional live PostgreSQL),
knowledge-page and memory-fact ``record_busy`` unchanged-version rollback, knowledge-page and schedule
stale-version refusals, fallback coordination-key derivation, and lead steering / queue backlog recovery.
"""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from functools import partial
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from custom_agents.agent_runtime_state import AgentTurnExecutionState
from custom_agents.execution_lanes_runtime import parallel_lanes_with_work
from custom_agents.lead_steering_runtime import LeadSteeringTurnCoordinator
from custom_agents.schedule_store import SCHEDULE_CHANGED, ScheduleStore, schedule_record_digest
from ua_kernel.task_errors import ScheduleWriteConflict
from custom_agents.task_manager import TaskManager
from custom_agents.task_queue_safety import next_ready_task
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.schedule_v1 import ScheduledMessage
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import ChangeRecordKind, ChangeRefusal, MessageMetaType
from custom_messages.records.knowledge import (
    CODE_CONFLICT,
    KnowledgeActor,
    KnowledgeError,
    PageChange,
    PageDraft,
    PageKey,
)
from ua_kernel.knowledge.vocabulary import ActorKind, ChangeKind, KnowledgeSpace, PageStatus
from storage.change_ledger import (
    ChangeRefused,
    ChangeType,
    PlannedChange,
    RecordRef,
    check_change,
    open_request,
    record_change,
    save_review,
    work_writer,
)
from storage.change_ledger_schema import ensure_ledger_tables
from storage.config import resolve_storage_settings
from storage.coordination_repository import (
    WORK_CLAIMS_TABLE,
    ensure_coordination_tables,
    find_overlapping_claims,
    insert_claim_tx,
    lock_team_coordination,
)
from storage.knowledge_repository import create_knowledge_repository
from storage.pinned_memory_changes import (
    MemoryWriter,
    fact_coordination_key,
    pinned_memory_record_digest_values,
)
from storage.pinned_memory_repository import create_pinned_memory_repository
from storage.postgres_connection import connect_postgres
from storage.sql_dialect import POSTGRES, SQLITE, SqlDialect
from storage.sqlite_connection import connect_sqlite

TEAM_ID = "team_coord_conc"
BASE_NOW = datetime(2026, 12, 8, 12, 0, tzinfo=timezone.utc)


def _begin_write(conn: Any, dialect: SqlDialect) -> None:
    if dialect is SQLITE:
        conn.execute("BEGIN IMMEDIATE")


@pytest.mark.parametrize(
    "backend",
    [
        "sqlite",
        pytest.param("postgres", marks=[pytest.mark.live, pytest.mark.postgres, pytest.mark.integration]),
    ],
)
def test_row_contending_ledger_and_coordination_locks_have_zero_deadlocks(
    tmp_path: Path,
    backend: str,
) -> None:
    """Multi-connection contention on change_ledger and coordination_repository has zero deadlocks or errors."""
    if backend == "postgres":
        dsn = os.environ.get("LIVE_TEST_POSTGRES_DSN")
        if not dsn:
            pytest.skip("LIVE_TEST_POSTGRES_DSN is required for PostgreSQL lock contention tests")
        dialect = POSTGRES
        connect_fn: Any = partial(connect_postgres, dsn)
    else:
        db_path = tmp_path / "lock_contention.db"
        dialect = SQLITE
        connect_fn = partial(connect_sqlite, str(db_path))

    shared_keys = ["9100", "9101", "9102"]
    workers = 4
    ops_per_worker = 6
    with connect_fn() as conn:
        ensure_ledger_tables(conn, dialect)
        ensure_coordination_tables(conn, dialect)
        conn.commit()
    with connect_fn() as conn:
        _begin_write(conn, dialect)
        open_request(conn, dialect, team_id=TEAM_ID, request_id="seed_req", person_id="alice", now=BASE_NOW)
        seed_writer = work_writer(request_id="seed_req", person_id="alice", checked=True)
        for sk in shared_keys:
            change = PlannedChange(
                record=RecordRef(kind=ChangeRecordKind.MEMORY_FACT, key=sk),
                change_type=ChangeType.CREATE,
                label=f"fact/{sk}",
                fields=frozenset({"fact_text"}),
                planned={"fact_text": "seed"},
                current_version="",
                coordination_key=(f"memory:person:alice/{sk}", "alice"),
            )
            record_change(conn, dialect, team_id=TEAM_ID, writer=seed_writer, change=change, version="v0", now=BASE_NOW)
        for w in range(workers):
            open_request(conn, dialect, team_id=TEAM_ID, request_id=f"req_w{w}", person_id="alice", now=BASE_NOW)
        lock_team_coordination(conn, dialect, TEAM_ID)
        conn.commit()

    def _run_ledger_worker(idx: int) -> tuple[int, int]:
        succeeded = refused = 0
        writer = work_writer(request_id=f"req_w{idx}", person_id="alice", checked=True)
        with connect_fn() as conn:
            for op in range(ops_per_worker):
                _begin_write(conn, dialect)
                sk = shared_keys[(idx + op) % len(shared_keys)]
                change = PlannedChange(
                    record=RecordRef(kind=ChangeRecordKind.MEMORY_FACT, key=sk),
                    change_type=ChangeType.CHANGE,
                    label=f"fact/{sk}",
                    fields=frozenset({"fact_text"}),
                    current={"fact_text": "prev"},
                    planned={"fact_text": f"w{idx}_{op}"},
                    current_version=f"v{op}",
                    coordination_key=(f"memory:person:alice/{sk}", "alice"),
                )
                try:
                    check_change(conn, dialect, team_id=TEAM_ID, writer=writer, change=change, now=BASE_NOW)
                    record_change(
                        conn, dialect, team_id=TEAM_ID, writer=writer, change=change, version=f"v{op + 1}", now=BASE_NOW
                    )
                    succeeded += 1
                except ChangeRefused as cre:
                    if cre.review is not None:
                        save_review(conn, dialect, cre.review)
                    refused += 1
                conn.commit()
        return succeeded, refused

    def _run_coord_worker(idx: int) -> int:
        succeeded = 0
        req_id = f"req_w{idx}"
        with connect_fn() as conn:
            for op in range(ops_per_worker):
                _begin_write(conn, dialect)
                lock_team_coordination(conn, dialect, TEAM_ID)
                claim_id = f"cl_{idx}_{op}"
                insert_claim_tx(
                    conn,
                    dialect,
                    team_id=TEAM_ID,
                    claim_id=claim_id,
                    request_id=req_id,
                    root_task_id=req_id,
                    person_id="alice",
                    agent_id="lead_conc",
                    task_id=f"t_{req_id}",
                    reason="lock probe",
                    resources=(f"file:team/conc-{idx}-{op}.txt",),
                    created_at=BASE_NOW,
                    ends_at=BASE_NOW + timedelta(minutes=10),
                )
                conn.execute(
                    f"UPDATE {WORK_CLAIMS_TABLE} SET state = {dialect.bind}, ended_at_utc = {dialect.bind} "
                    f"WHERE team_id = {dialect.bind} AND claim_id = {dialect.bind}",
                    ("released", BASE_NOW.isoformat(), TEAM_ID, claim_id),
                )
                conn.commit()
                succeeded += 1
        return succeeded

    with ThreadPoolExecutor(max_workers=workers) as pool:
        ledger_results = list(pool.map(_run_ledger_worker, range(workers)))
        coord_results = list(pool.map(_run_coord_worker, range(workers)))

    total_ok = sum(ok for ok, _ in ledger_results)
    total_refused = sum(ref for _, ref in ledger_results)
    assert total_ok + total_refused == workers * ops_per_worker
    assert total_refused > 0
    assert sum(coord_results) == workers * ops_per_worker


def test_real_store_record_busy_atomic_rollback_and_stale_version_refusals(tmp_path: Path) -> None:
    """Real stores refuse busy writes without bumping versions, enforce stale-version checks, and allow retry."""
    db_path = tmp_path / "real_stores.db"
    settings = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(db_path)}})
    with connect_sqlite(str(db_path)) as conn:
        ensure_ledger_tables(conn, SQLITE)
        ensure_coordination_tables(conn, SQLITE)
        conn.commit()

    kb = create_knowledge_repository(settings)
    mrepo = create_pinned_memory_repository(settings)
    sched_store = ScheduleStore(str(db_path))

    # 1. Seed a knowledge page and check stale base_revision + record_busy rollback + non-overlapping retry.
    key = PageKey(team_id=TEAM_ID, space=KnowledgeSpace.PERSONAL, owner_person_id="alice", slug="coord-page")
    actor_seed = KnowledgeActor(ActorKind.PERSON, "alice", TEAM_ID, work_person_id="alice")

    def _page_change(
        *, base_revision: int, title: str, body: str, actor: KnowledgeActor, kind: ChangeKind = ChangeKind.EDIT
    ) -> PageChange:
        return PageChange(
            key=key,
            base_revision=base_revision,
            draft=PageDraft(title=title, page_type="note", summary="seed", tags=(), body=body, topic_path=""),
            status=PageStatus.ACTIVE,
            change_kind=kind,
            change_summary="test edit",
            actor=actor,
            link_targets=(),
            fingerprint=f"fp-{base_revision}-{title}-{body}",
        )

    page = kb.apply_page_change(
        _page_change(base_revision=0, title="Initial", body="body v1", actor=actor_seed, kind=ChangeKind.CREATE),
        limits=None,
        now=BASE_NOW,
    )
    assert page.revision == 1

    res_key = f"record:knowledge_page:personal:{key.slug}"
    with connect_sqlite(str(db_path)) as conn:
        open_request(conn, SQLITE, team_id=TEAM_ID, request_id="req_holder", person_id="alice", now=BASE_NOW)
        open_request(conn, SQLITE, team_id=TEAM_ID, request_id="req_r1", person_id="alice", now=BASE_NOW)
        open_request(conn, SQLITE, team_id=TEAM_ID, request_id="req_r2", person_id="alice", now=BASE_NOW)
        insert_claim_tx(
            conn,
            SQLITE,
            team_id=TEAM_ID,
            claim_id="cl_kb_busy",
            request_id="req_holder",
            root_task_id="req_holder",
            person_id="alice",
            agent_id="lead_conc",
            task_id="t_holder",
            reason="hold page",
            resources=(res_key,),
            created_at=BASE_NOW,
            ends_at=BASE_NOW + timedelta(minutes=15),
        )
        conn.commit()

    actor_r1 = KnowledgeActor(
        ActorKind.AGENT,
        "agent_1",
        TEAM_ID,
        agent_type="Researcher",
        work_person_id="alice",
        task_id="req_r1",
        request_id="req_r1",
        conflict_checks=True,
    )
    with pytest.raises(KnowledgeError) as busy_exc:
        kb.apply_page_change(
            _page_change(base_revision=1, title="Blocked", body="body v1", actor=actor_r1),
            limits=None,
            now=BASE_NOW,
        )
    assert busy_exc.value.code == ChangeRefusal.RECORD_BUSY.value
    assert kb.get_page(key).revision == 1

    # Release the claim, and also prove find_overlapping_claims skips inactive/released index rows cleanly.
    with connect_sqlite(str(db_path)) as conn:
        conn.execute(
            f"UPDATE {WORK_CLAIMS_TABLE} SET state = ?, ended_at_utc = ? WHERE team_id = ? AND claim_id = ?",
            ("released", BASE_NOW.isoformat(), TEAM_ID, "cl_kb_busy"),
        )
        conn.commit()
        assert (
            find_overlapping_claims(
                conn,
                SQLITE,
                team_id=TEAM_ID,
                resource_key=res_key,
                person_scope="alice",
                now=BASE_NOW,
            )
            == []
        )

    # r1 updates title -> rev 2; r2 tries stale rev 1 -> change_conflict; r2 refreshes & updates body -> rev 3;
    # stale edit without ledger conflict -> CODE_CONFLICT.
    p2 = kb.apply_page_change(
        _page_change(base_revision=1, title="Title r1", body="body v1", actor=actor_r1),
        limits=None,
        now=BASE_NOW,
    )
    assert p2.revision == 2

    actor_r2 = KnowledgeActor(
        ActorKind.AGENT,
        "agent_2",
        TEAM_ID,
        agent_type="Researcher",
        work_person_id="alice",
        task_id="req_r2",
        request_id="req_r2",
        conflict_checks=True,
    )
    with pytest.raises(KnowledgeError) as conflict_exc:
        kb.apply_page_change(
            _page_change(base_revision=1, title="Initial", body="body r2", actor=actor_r2),
            limits=None,
            now=BASE_NOW,
        )
    assert conflict_exc.value.code == ChangeRefusal.CHANGE_CONFLICT.value

    p3 = kb.apply_page_change(
        _page_change(base_revision=2, title="Title r1", body="body r2", actor=actor_r2),
        limits=None,
        now=BASE_NOW,
    )
    assert p3.revision == 3 and p3.title == "Title r1" and p3.body == "body r2"

    with pytest.raises(KnowledgeError) as stale_kb:
        kb.apply_page_change(
            _page_change(base_revision=1, title="Stale", body="stale", actor=actor_seed),
            limits=None,
            now=BASE_NOW,
        )
    assert stale_kb.value.code == CODE_CONFLICT

    # 1b. Memory-fact record_busy refusal leaves stored fact text and version digest unchanged.
    created_fact = mrepo.create_usermem(
        canonical_user_id="alice",
        fact_text="initial fact text",
        tags=["initial"],
        capacity=50,
        writer=MemoryWriter.system(TEAM_ID),
    )
    assert created_fact.fact is not None
    mem_id = created_fact.fact.memory_id
    mem_digest_v1 = pinned_memory_record_digest_values(asdict(created_fact.fact))
    mem_res_key, _ = fact_coordination_key({"bank": "usermem", "memory_id": str(mem_id), "canonical_user_id": "alice"})
    mem_now = datetime.now(timezone.utc)
    with connect_sqlite(str(db_path)) as conn:
        insert_claim_tx(
            conn,
            SQLITE,
            team_id=TEAM_ID,
            claim_id="cl_mem_busy",
            request_id="req_holder",
            root_task_id="req_holder",
            person_id="alice",
            agent_id="lead_conc",
            task_id="t_holder",
            reason="hold memory fact",
            resources=(mem_res_key,),
            created_at=mem_now,
            ends_at=mem_now + timedelta(minutes=15),
        )
        conn.commit()
    with pytest.raises(ChangeRefused) as mem_busy_exc:
        mrepo.replace_usermem(
            canonical_user_id="alice",
            memory_id=mem_id,
            fact_text="blocked fact update",
            expected_record_digest=mem_digest_v1,
            writer=MemoryWriter(
                team_id=TEAM_ID, writer=work_writer(request_id="req_r1", person_id="alice", checked=True)
            ),
        )
    assert mem_busy_exc.value.reason is ChangeRefusal.RECORD_BUSY
    rows_after_busy = [row for row in mrepo.list_usermem(canonical_user_id="alice") if row.memory_id == mem_id]
    assert len(rows_after_busy) == 1
    assert rows_after_busy[0].fact_text == "initial fact text"
    assert pinned_memory_record_digest_values(asdict(rows_after_busy[0])) == mem_digest_v1

    # 2. Exercise change_ledger fallback coordination-key derivation when change.coordination_key is None.
    with connect_sqlite(str(db_path)) as conn:
        open_request(conn, SQLITE, team_id=TEAM_ID, request_id="req_fallback", person_id="alice", now=BASE_NOW)
        fallback_change = PlannedChange(
            record=RecordRef(kind=ChangeRecordKind.SCHEDULE, key="sched_fallback_1"),
            change_type=ChangeType.CHANGE,
            label="schedule/sched_fallback_1",
            fields=frozenset({"message"}),
            current={"message": "a"},
            planned={"message": "b"},
            current_version="v1",
            coordination_key=None,
        )
        check_change(
            conn,
            SQLITE,
            team_id=TEAM_ID,
            writer=work_writer(request_id="req_fallback", person_id="alice", checked=True),
            change=fallback_change,
            now=BASE_NOW,
        )
        conn.commit()

    # 3. ScheduleStore stale expected_record_digest (set_enabled) and stale base (update).
    sched = ScheduledMessage(
        schedule_id="sched_stale_1",
        owner_canonical_user_id="alice",
        agent_id="lead_conc",
        team_id=TEAM_ID,
        management_class="user",
        schedule_type="cron",
        cron_expression="0 9 * * *",
        cron_timezone="UTC",
        payload=Task(task_id="sched_t1", task_type=MessageMetaType.REQUEST, problem_statement="Original prompt"),
        enabled=True,
        next_fire_at=(BASE_NOW + timedelta(hours=1)).isoformat(),
    )
    sched_store.add(sched)
    saved_v1 = sched_store.get_scheduled_message("sched_stale_1")
    assert saved_v1 is not None
    digest_v1 = schedule_record_digest(saved_v1)

    updated = saved_v1.model_copy(
        update={
            "payload": Task(task_id="sched_t1", task_type=MessageMetaType.REQUEST, problem_statement="Updated prompt")
        }
    )
    sched_store.update(updated, base=saved_v1)

    with pytest.raises(ScheduleWriteConflict) as exc_enabled:
        sched_store.set_enabled("sched_stale_1", False, expected_record_digest=digest_v1)
    assert exc_enabled.value.reason_code == SCHEDULE_CHANGED

    with pytest.raises(ScheduleWriteConflict) as exc_update:
        sched_store.update(
            saved_v1.model_copy(
                update={
                    "payload": Task(
                        task_id="sched_t1", task_type=MessageMetaType.REQUEST, problem_statement="Stale edit"
                    )
                }
            ),
            base=saved_v1,
        )
    assert exc_update.value.reason_code == SCHEDULE_CHANGED


def test_steering_coordinator_clear_backlog_recovery_and_empty_lane_pop(tmp_path: Path) -> None:
    """Cover LeadSteeringTurnCoordinator.clear_for_root, single-lane skip, backlog recovery, and empty lane pop."""
    coord = LeadSteeringTurnCoordinator()
    coord.mark_priority_requested("root_1")
    coord.claim_undecided_followup("root_1", "steer_1")
    assert coord.is_priority_requested("root_1") is True
    coord.clear_for_root("root_1")
    assert coord.is_priority_requested("root_1") is False

    def _enqueue(task_id: str, text: str, *, parallel_lane_id: str | None = None) -> None:
        task = Task(
            task_id=task_id,
            task_type=MessageMetaType.REQUEST,
            problem_statement=text,
            parallel_lane_id=parallel_lane_id,
        )
        header = MessageHeader(
            message_id=f"msg_{task_id}",
            source_id="gateway",
            source_name="gateway",
            target_id="lead_1",
            target_name="lead_1",
            correlation_id=task_id,
        )
        meta = MessageMeta(message_type=MessageMetaType.REQUEST, task_id=task_id)
        tm.add_task(task, header, meta, owner_person_id="alice")

    settings = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / "tm.db")}})
    tm = TaskManager(storage_settings=settings, queue_warning_threshold=1)
    tm.set_owner_identity("lead_1", "lead_1", TEAM_ID, "TeamArchitect")
    _enqueue("t_main_1", "first")
    _enqueue("t_main_2", "second")
    assert tm._queue_backlog_warning_active is True

    # Popping a non-existent parallel lane returns None cleanly without modifying main lane tasks.
    assert next_ready_task(tm, "parallel:missing") is None

    # Draining tasks below threshold triggers backlog recovery.
    assert next_ready_task(tm) == "t_main_1"
    assert next_ready_task(tm) == "t_main_2"
    assert tm._queue_backlog_warning_active is False

    # parallel_lanes_with_work with <= 1 parallel lane skips priority reordering cleanly.
    fake_agent = SimpleNamespace(
        task_manager=tm,
        turn_execution=AgentTurnExecutionState(
            lead_steering_coordinator=coord,
            pending_interrupt_responses=(),
        ),
        deferred_inbox=None,
        get_runtime_coordinator=lambda: SimpleNamespace(enabled=lambda: False, available=lambda: False),
    )
    lanes = asyncio.run(parallel_lanes_with_work(fake_agent))
    assert lanes == []
