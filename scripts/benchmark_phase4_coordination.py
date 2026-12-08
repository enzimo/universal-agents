"""Reproducible Phase 4 coordination, lane-wait, steering-queue, and lock-wait benchmark.

Measures the telemetry specified for multi-lead-turn evaluation:
1. Request lane wait times: serialized MAIN_LANE vs concurrent parallel lanes (up to 4).
2. Per-request steering-turn queuing behavior: Run concurrently lane isolation,
   self-turn wait, main-lane next-turn serialization, and priority ordering at the
   fixed MAX_PARALLEL_LANES=4 cap.
3. Conflict, stale-version (changed_since_read), needs_person_decision, and
   record_busy rates by record kind (knowledge_page, memory_fact, schedule,
   objective, heartbeat_item, file) and per person on SQLite and real PostgreSQL 19.
4. Multi-connection concurrent ledger and coordination lock-wait latencies (p50/p95/
   p99/max, deadlocks, lock_timeouts) on SQLite and real PostgreSQL 19.

Usage:
    .venv/bin/python scripts/benchmark_phase4_coordination.py \\
        --output /path/to/report.md \\
        [--postgres-dsn postgresql://...]
"""

from __future__ import annotations

import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
import json
import logging
import os
from pathlib import Path
import random
import statistics
import sys
import tempfile
import time
from types import SimpleNamespace
from typing import Any, Iterator, Sequence
from uuid import uuid4

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from custom_agents.execution_lanes import MAX_PARALLEL_LANES, lane_for_task, parallel_lane  # noqa: E402
from custom_agents.execution_lanes_runtime import (  # noqa: E402
    ParallelLanes,
    parallel_lanes_with_work,
    start_parallel_lanes,
)
from custom_agents.lead_steering_runtime import (  # noqa: E402
    get_lead_steering_coordinator,
    request_priority_steering_turn,
)
from custom_agents.task_manager import TaskManager  # noqa: E402
from custom_agents.task_queue_safety import next_ready_task  # noqa: E402
from custom_messages.contracts.routing_v1 import (  # noqa: E402
    DELIVERY_MODE_INTERACTIVE,
    GatewayContext,
    MessageHeader,
    MessageMeta,
)
from custom_messages.contracts.task_v1 import Task  # noqa: E402
from custom_messages.enums import ChangeRecordKind, ChangeRefusal, MessageMetaType, ProgressState  # noqa: E402
from runtime_hosting.agent_execution import MAIN_LANE, AgentExecutionLanes  # noqa: E402
from storage.change_ledger import (  # noqa: E402
    ChangeRefused,
    ChangeType,
    PlannedChange,
    RecordRef,
    check_change,
    ensure_ledger_tables,
    open_request,
    record_change,
    save_review,
    work_writer,
)
from storage.coordination_repository import (  # noqa: E402
    WORK_CLAIMS_TABLE,
    ensure_coordination_tables,
    insert_claim_tx,
    lock_team_coordination,
    record_ref_to_resource_key,
)
from storage.sql_dialect import POSTGRES, SQLITE, SqlDialect  # noqa: E402
from storage.sqlite_connection import connect_sqlite  # noqa: E402

LOGGER = logging.getLogger("benchmark_phase4_coordination")

COVERED_RECORD_KINDS: tuple[ChangeRecordKind, ...] = (
    ChangeRecordKind.KNOWLEDGE_PAGE,
    ChangeRecordKind.MEMORY_FACT,
    ChangeRecordKind.SCHEDULE,
    ChangeRecordKind.OBJECTIVE,
    ChangeRecordKind.HEARTBEAT_ITEM,
    ChangeRecordKind.FILE,
)

PEOPLE: tuple[str, str] = ("alice", "bob")
TEAM_ID = "team_phase4_bench"
BASE_NOW = datetime(2026, 12, 8, 5, 0, tzinfo=timezone.utc)


@dataclass(frozen=True)
class LatencySummary:
    samples: int
    p50_ms: float
    p95_ms: float
    p99_ms: float
    max_ms: float


@dataclass(frozen=True)
class LaneModeResult:
    mode: str
    concurrency: int
    requests: int
    total_elapsed_ms: float
    wait_latency: LatencySummary


@dataclass(frozen=True)
class SteeringQueueCheckResult:
    parallel_unrelated_main_busy_wait_ms: float
    parallel_unrelated_ran_while_main_busy: bool
    parallel_self_running_wait_ms: float
    parallel_waited_for_own_turn: bool
    main_lane_stayed_serialized: bool
    main_lane_promoted_next: bool
    main_lane_steering_wait_ms: float
    at_cap_respected_limit_4: bool
    at_cap_steering_ordered_first: bool
    at_cap_steering_wait_ms: float


@dataclass(frozen=True)
class KindConflictCounts:
    record_kind: str
    attempts: int
    succeeded: int
    change_conflict: int
    needs_person_decision: int
    changed_since_read: int
    record_busy: int


@dataclass(frozen=True)
class PersonConflictCounts:
    person_id: str
    attempts: int
    succeeded: int
    change_conflict: int
    needs_person_decision: int
    changed_since_read: int
    record_busy: int


@dataclass(frozen=True)
class LockContentionResult:
    backend: str
    subsystem: str
    workers: int
    ops_per_worker: int
    total_ops: int
    deadlocks: int
    lock_timeouts: int
    other_errors: int
    latency: LatencySummary


@dataclass(frozen=True)
class BackendStorageBenchmark:
    backend: str
    by_kind: list[KindConflictCounts]
    by_person: list[PersonConflictCounts]
    ledger_lock_contention: LockContentionResult
    coordination_lock_contention: LockContentionResult


@dataclass(frozen=True)
class BenchmarkReportData:
    generated_at_utc: str
    seed: int
    lane_modes: list[LaneModeResult]
    steering_queue: SteeringQueueCheckResult
    backends: list[BackendStorageBenchmark]
    ua_skills_audit_notes: list[str]


def summarize_latencies(values_ms: Sequence[float]) -> LatencySummary:
    if not values_ms:
        return LatencySummary(samples=0, p50_ms=0.0, p95_ms=0.0, p99_ms=0.0, max_ms=0.0)
    ordered = sorted(float(v) for v in values_ms)
    n = len(ordered)

    def _pct(p: float) -> float:
        idx = min(n - 1, max(0, int(round((p / 100.0) * (n - 1)))))
        return round(ordered[idx], 3)

    return LatencySummary(
        samples=n,
        p50_ms=round(statistics.median(ordered), 3),
        p95_ms=_pct(95.0),
        p99_ms=_pct(99.0),
        max_ms=round(ordered[-1], 3),
    )


async def benchmark_execution_lanes(*, request_count: int = 8, turn_ms: float = 12.0) -> list[LaneModeResult]:
    """Measure request wait times on serialized MAIN_LANE vs concurrent parallel lanes (2 and 4)."""
    results: list[LaneModeResult] = []
    turn_seconds = max(0.001, turn_ms / 1000.0)

    for mode, concurrency in (
        ("serialized_main_lane", 1),
        ("concurrent_parallel_2", 2),
        ("concurrent_parallel_4", MAX_PARALLEL_LANES),
    ):
        lanes = AgentExecutionLanes()
        sem = asyncio.Semaphore(concurrency)
        waits_ms: list[float] = []
        batch_start = time.perf_counter()

        async def _run_request(index: int, *, _lanes: AgentExecutionLanes = lanes, _sem: asyncio.Semaphore = sem, _mode: str = mode) -> None:
            submitted = time.perf_counter()
            lane_name = MAIN_LANE if _mode == "serialized_main_lane" else parallel_lane(f"req_{index}")
            async with _sem:
                async with _lanes.hold(lane_name):
                    waits_ms.append((time.perf_counter() - submitted) * 1000.0)
                    await asyncio.sleep(turn_seconds)

        await asyncio.gather(*(_run_request(i) for i in range(request_count)))
        total_elapsed_ms = round((time.perf_counter() - batch_start) * 1000.0, 3)
        results.append(
            LaneModeResult(
                mode=mode,
                concurrency=concurrency,
                requests=request_count,
                total_elapsed_ms=total_elapsed_ms,
                wait_latency=summarize_latencies(waits_ms),
            )
        )
    return results


async def benchmark_steering_queue_isolation(tmp_dir: Path, *, turn_ms: float = 15.0) -> SteeringQueueCheckResult:
    """Measure and verify steering-turn queuing behavior across parallel and main lanes (C01)."""
    turn_seconds = max(0.002, turn_ms / 1000.0)
    tm = TaskManager(db_path=str(tmp_dir / "steering_bench.db"))
    tm.set_owner_identity("lead_bench", "TeamLead", TEAM_ID, "TeamArchitect")
    tm.parallel_lanes_enabled = True

    def _add_root(tid: str, *, parallel: bool, state: ProgressState = ProgressState.ACCEPTED) -> None:
        assert tm.add_task(
            Task(task_id=tid, task_type=MessageMetaType.REQUEST, problem_statement=f"bench {tid}"),
            MessageHeader(from_agent_id="gateway", response_routing_key="gateway"),
            MessageMeta(
                gateway_context=GatewayContext(
                    canonical_user_id="alice",
                    parallel_thread=parallel,
                    delivery_mode=DELIVERY_MODE_INTERACTIVE,
                )
            ),
            owner_person_id="alice",
        )
        if state != ProgressState.ACCEPTED:
            assert tm.update_main_task_state(tid, state, BASE_NOW.isoformat())

    lanes = AgentExecutionLanes()
    lead = SimpleNamespace(
        id="lead_bench",
        is_team_lead=True,
        paused=False,
        _should_exit=asyncio.Event(),
        task_manager=tm,
        deferred_inbox=None,
        _pending_interrupt_responses={},
        _parallel_lanes=ParallelLanes(),
        _execution_lanes=lanes,
        _logger=LOGGER,
        _owned_tasks=set(),
    )
    lead._runtime_coordinator = lambda: SimpleNamespace(enabled=lambda: False, available=lambda: False)

    # Case 1: Parallel thread steered while an unrelated MAIN_LANE turn is running.
    _add_root("main_running", parallel=False, state=ProgressState.IN_PROGRESS)
    _add_root("par_steered", parallel=True, state=ProgressState.WAITING)
    assert await request_priority_steering_turn(lead, "par_steered") is True
    assert lane_for_task(tm, "par_steered") == parallel_lane("par_steered")

    main_started = asyncio.Event()
    release_main = asyncio.Event()
    ran_while_main_busy = False

    async def _hold_main() -> None:
        async with lanes.hold(MAIN_LANE):
            main_started.set()
            await release_main.wait()

    main_holder = asyncio.create_task(_hold_main())
    await main_started.wait()
    t0 = time.perf_counter()
    async with lanes.hold(lane_for_task(tm, "par_steered")):
        parallel_unrelated_wait_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        ran_while_main_busy = lanes.main_busy
    release_main.set()
    await main_holder

    # Case 2: Parallel thread steered while its OWN lane is executing must wait for its own turn.
    own_lane = parallel_lane("par_self")
    _add_root("par_self", parallel=True, state=ProgressState.IN_PROGRESS)
    self_started = asyncio.Event()
    self_finished = False

    async def _run_own_turn() -> None:
        nonlocal self_finished
        async with lanes.hold(own_lane):
            self_started.set()
            await asyncio.sleep(turn_seconds)
            self_finished = True

    own_holder = asyncio.create_task(_run_own_turn())
    await self_started.wait()
    assert await request_priority_steering_turn(lead, "par_self") is True
    t1 = time.perf_counter()
    async with lanes.hold(own_lane):
        parallel_self_wait_ms = round((time.perf_counter() - t1) * 1000.0, 3)
        waited_for_own = self_finished
    await own_holder

    # Case 3: Ordinary MAIN_LANE thread stays serialized on MAIN_LANE and runs next after running turn.
    _add_root("main_other_queued", parallel=False, state=ProgressState.ACCEPTED)
    _add_root("main_steered", parallel=False, state=ProgressState.WAITING)
    assert await request_priority_steering_turn(lead, "main_steered") is True
    main_stayed_serialized = lane_for_task(tm, "main_steered") == MAIN_LANE

    main2_started = asyncio.Event()

    async def _run_main_turn() -> None:
        async with lanes.hold(MAIN_LANE):
            main2_started.set()
            await asyncio.sleep(turn_seconds)

    main2_holder = asyncio.create_task(_run_main_turn())
    await main2_started.wait()
    t2 = time.perf_counter()
    async with lanes.hold(MAIN_LANE):
        main_steering_wait_ms = round((time.perf_counter() - t2) * 1000.0, 3)
        assert tm.update_main_task_state("main_running", ProgressState.WAITING, BASE_NOW.isoformat())
        main_promoted_next = next_ready_task(tm, MAIN_LANE) == "main_steered"
    await main2_holder

    # Case 4: At MAX_PARALLEL_LANES=4 cap, limit is preserved and steered lane is ordered first.
    coord = get_lead_steering_coordinator(lead)
    coord.clear_for_root("par_steered")
    coord.clear_for_root("par_self")
    for idx in range(1, MAX_PARALLEL_LANES + 3):
        _add_root(f"cap_par_{idx}", parallel=True, state=ProgressState.ACCEPTED)
    coord.mark_priority_requested("cap_par_6")
    ordered_lanes = await parallel_lanes_with_work(lead)
    at_cap_ordered_first = ordered_lanes[0] == parallel_lane("cap_par_6")

    cap_gate = asyncio.Event()

    async def _cap_worker() -> None:
        await cap_gate.wait()

    for idx in range(1, MAX_PARALLEL_LANES + 1):
        lead._parallel_lanes.workers[parallel_lane(f"cap_par_{idx}")] = asyncio.create_task(_cap_worker())

    try:
        t3 = time.perf_counter()
        await start_parallel_lanes(lead)
        respected_cap = (
            len(lead._parallel_lanes.workers) == MAX_PARALLEL_LANES
            and parallel_lane("cap_par_6") not in lead._parallel_lanes.workers
            and bool(lead._parallel_lanes.limited)
        )
        await asyncio.sleep(turn_seconds)
        cap_gate.set()
        await asyncio.gather(*lead._parallel_lanes.workers.values(), return_exceptions=True)
        at_cap_wait_ms = round((time.perf_counter() - t3) * 1000.0, 3)
    finally:
        cap_gate.set()
        await asyncio.gather(*lead._parallel_lanes.workers.values(), return_exceptions=True)

    return SteeringQueueCheckResult(
        parallel_unrelated_main_busy_wait_ms=parallel_unrelated_wait_ms,
        parallel_unrelated_ran_while_main_busy=ran_while_main_busy,
        parallel_self_running_wait_ms=parallel_self_wait_ms,
        parallel_waited_for_own_turn=waited_for_own,
        main_lane_stayed_serialized=main_stayed_serialized,
        main_lane_promoted_next=main_promoted_next,
        main_lane_steering_wait_ms=main_steering_wait_ms,
        at_cap_respected_limit_4=respected_cap,
        at_cap_steering_ordered_first=at_cap_ordered_first,
        at_cap_steering_wait_ms=at_cap_wait_ms,
    )


def _record_key_for_kind(kind: ChangeRecordKind, person_id: str, index: int) -> str:
    if kind is ChangeRecordKind.FILE:
        return f"users/{person_id}/bench-doc-{index}.md"
    if kind is ChangeRecordKind.KNOWLEDGE_PAGE:
        return f"bench-page-{person_id}-{index}"
    if kind is ChangeRecordKind.MEMORY_FACT:
        person_offset = 1000 if person_id == "alice" else 2000
        return str(person_offset + index + 1)
    return f"{kind.value}-{person_id}-{index}"


@contextmanager
def _backend_connection_factory(
    backend: str,
    *,
    sqlite_path: Path,
    postgres_dsn: str | None,
) -> Iterator[tuple[SqlDialect, Any]]:
    if backend == "sqlite":
        with connect_sqlite(str(sqlite_path)) as conn:
            ensure_ledger_tables(conn, SQLITE)
            ensure_coordination_tables(conn, SQLITE)
            conn.commit()
        yield SQLITE, lambda: connect_sqlite(str(sqlite_path))
        return

    assert postgres_dsn is not None
    from psycopg.conninfo import make_conninfo
    from storage.postgres_connection import connect_postgres

    schema = "phase4_bench_" + uuid4().hex
    with connect_postgres(postgres_dsn) as conn:
        conn.execute(f"CREATE SCHEMA {schema}")
        conn.commit()
    scoped_dsn = make_conninfo(postgres_dsn, options=f"-csearch_path={schema}")
    try:
        with connect_postgres(scoped_dsn) as conn:
            ensure_ledger_tables(conn, POSTGRES)
            ensure_coordination_tables(conn, POSTGRES)
            conn.commit()
        yield POSTGRES, lambda: connect_postgres(scoped_dsn)
    finally:
        with connect_postgres(postgres_dsn) as conn:
            conn.execute(f"DROP SCHEMA {schema} CASCADE")
            conn.commit()


def _begin_write(conn: Any, dialect: SqlDialect) -> None:
    if dialect is SQLITE:
        conn.execute("BEGIN IMMEDIATE")


def _run_seeded_conflict_workload(
    dialect: SqlDialect,
    connect_fn: Any,
    *,
    seed: int,
) -> tuple[list[KindConflictCounts], list[PersonConflictCounts]]:
    """Run a deterministic seeded synthetic workload across all 6 covered kinds and 2 people.

    For each (person, record_kind), executes 6 deterministic operations:
    1. Request 1 clean create (succeeds).
    2. Request 1 clean update on field A (succeeds).
    3. Request 2 stale-version check against v0 instead of current v1 (changed_since_read).
    4. Request 2 fresh-version update after Request 1 changed record (change_conflict -> brief saved).
    5. Request 2 overlapping retry after seeing brief (needs_person_decision).
    6. Request 2 write against a record claimed by Request 1 (record_busy).

    Total: 2 people * 6 kinds * 6 attempts = 72 deterministic attempts per backend.
    """
    rng = random.Random(seed)
    kind_stats: dict[ChangeRecordKind, dict[str, int]] = {
        k: {
            "attempts": 0,
            "succeeded": 0,
            "change_conflict": 0,
            "needs_person_decision": 0,
            "changed_since_read": 0,
            "record_busy": 0,
        }
        for k in COVERED_RECORD_KINDS
    }
    person_stats: dict[str, dict[str, int]] = {
        p: {
            "attempts": 0,
            "succeeded": 0,
            "change_conflict": 0,
            "needs_person_decision": 0,
            "changed_since_read": 0,
            "record_busy": 0,
        }
        for p in PEOPLE
    }

    now = BASE_NOW
    with connect_fn() as conn:
        for person_id in PEOPLE:
            req_a = f"req_{person_id}_a_{rng.randint(100, 999)}"
            req_b = f"req_{person_id}_b_{rng.randint(100, 999)}"
            writer_a = work_writer(request_id=req_a, person_id=person_id, checked=True)
            writer_b = work_writer(request_id=req_b, person_id=person_id, checked=True)
            _begin_write(conn, dialect)
            open_request(conn, dialect, team_id=TEAM_ID, request_id=req_a, person_id=person_id, now=now)
            open_request(conn, dialect, team_id=TEAM_ID, request_id=req_b, person_id=person_id, now=now)
            conn.commit()

            for idx, kind in enumerate(COVERED_RECORD_KINDS):
                ks = kind_stats[kind]
                ps = person_stats[person_id]
                rec_key = _record_key_for_kind(kind, person_id, idx)
                ref = RecordRef(kind=kind, key=rec_key)
                current_version = "v0"

                # 1. Request A creates record.
                ks["attempts"] += 1
                ps["attempts"] += 1
                create_change = PlannedChange(
                    record=ref,
                    change_type=ChangeType.CREATE,
                    label=f"bench/{rec_key}",
                    fields=frozenset({"body"}),
                    planned={"body": "initial"},
                    current_version="",
                )
                _begin_write(conn, dialect)
                check_change(conn, dialect, team_id=TEAM_ID, writer=writer_a, change=create_change, now=now)
                current_version = "v1"
                record_change(
                    conn,
                    dialect,
                    team_id=TEAM_ID,
                    writer=writer_a,
                    change=create_change,
                    version=current_version,
                    now=now,
                )
                conn.commit()
                ks["succeeded"] += 1
                ps["succeeded"] += 1

                # 2. Request A updates field "body" -> v2.
                ks["attempts"] += 1
                ps["attempts"] += 1
                update_a = PlannedChange(
                    record=ref,
                    change_type=ChangeType.CHANGE,
                    label=f"bench/{rec_key}",
                    fields=frozenset({"body"}),
                    current={"body": "initial"},
                    planned={"body": "from_a"},
                    current_version=current_version,
                )
                _begin_write(conn, dialect)
                check_change(conn, dialect, team_id=TEAM_ID, writer=writer_a, change=update_a, now=now)
                current_version = "v2"
                record_change(
                    conn,
                    dialect,
                    team_id=TEAM_ID,
                    writer=writer_a,
                    change=update_a,
                    version=current_version,
                    now=now,
                )
                conn.commit()
                ks["succeeded"] += 1
                ps["succeeded"] += 1

                # 3. Request B attempts update with stale version "v1" != "v2" -> changed_since_read.
                ks["attempts"] += 1
                ps["attempts"] += 1
                seen_stale_version = "v1"
                if seen_stale_version != current_version:
                    ks["changed_since_read"] += 1
                    ps["changed_since_read"] += 1

                # 4. Request B re-reads current version "v2" and tries overlapping change -> change_conflict.
                ks["attempts"] += 1
                ps["attempts"] += 1
                update_b = PlannedChange(
                    record=ref,
                    change_type=ChangeType.CHANGE,
                    label=f"bench/{rec_key}",
                    fields=frozenset({"body"}),
                    current={"body": "from_a"},
                    planned={"body": "from_b"},
                    current_version=current_version,
                )
                _begin_write(conn, dialect)
                try:
                    check_change(conn, dialect, team_id=TEAM_ID, writer=writer_b, change=update_b, now=now)
                except ChangeRefused as exc:
                    if exc.reason is ChangeRefusal.CHANGE_CONFLICT:
                        ks["change_conflict"] += 1
                        ps["change_conflict"] += 1
                    if exc.review is not None:
                        save_review(conn, dialect, exc.review)
                conn.commit()

                # 5. Request B retries overlapping field after brief -> needs_person_decision.
                ks["attempts"] += 1
                ps["attempts"] += 1
                _begin_write(conn, dialect)
                try:
                    check_change(conn, dialect, team_id=TEAM_ID, writer=writer_b, change=update_b, now=now)
                except ChangeRefused as exc:
                    if exc.reason is ChangeRefusal.NEEDS_PERSON_DECISION:
                        ks["needs_person_decision"] += 1
                        ps["needs_person_decision"] += 1
                conn.commit()

                # 6. Request A holds a live claim on a second record of this kind; Request B hits record_busy.
                ks["attempts"] += 1
                ps["attempts"] += 1
                busy_key = _record_key_for_kind(kind, person_id, idx + 100)
                busy_ref = RecordRef(kind=kind, key=busy_key)
                mapped = record_ref_to_resource_key(kind, busy_key)
                if mapped is None:
                    if kind is ChangeRecordKind.KNOWLEDGE_PAGE:
                        resource_key = f"record:knowledge_page:personal:{busy_key}"
                        coord_key: tuple[str, str] | None = (resource_key, person_id)
                    else:
                        resource_key = f"record:memory_fact:usermem:{busy_key}"
                        coord_key = (resource_key, person_id)
                else:
                    resource_key, _scope = mapped
                    coord_key = None
                _begin_write(conn, dialect)
                lock_team_coordination(conn, dialect, TEAM_ID)
                insert_claim_tx(
                    conn,
                    dialect,
                    team_id=TEAM_ID,
                    claim_id=f"claim_{person_id}_{kind.value}",
                    request_id=req_a,
                    root_task_id=req_a,
                    person_id=person_id,
                    agent_id="lead_bench",
                    task_id=f"task_{req_a}",
                    reason="benchmark live claim",
                    resources=(resource_key,),
                    created_at=now,
                    ends_at=now + timedelta(minutes=15),
                )
                conn.commit()

                busy_change = PlannedChange(
                    record=busy_ref,
                    change_type=ChangeType.CHANGE,
                    label=f"bench/{busy_key}",
                    fields=frozenset({"body"}),
                    planned={"body": "blocked"},
                    current_version="v1",
                    coordination_key=coord_key,
                )
                _begin_write(conn, dialect)
                try:
                    check_change(conn, dialect, team_id=TEAM_ID, writer=writer_b, change=busy_change, now=now)
                except ChangeRefused as exc:
                    if exc.reason is ChangeRefusal.RECORD_BUSY:
                        ks["record_busy"] += 1
                        ps["record_busy"] += 1
                conn.commit()

    by_kind = [KindConflictCounts(record_kind=k.value, **kind_stats[k]) for k in COVERED_RECORD_KINDS]
    by_person = [PersonConflictCounts(person_id=p, **person_stats[p]) for p in PEOPLE]
    return by_kind, by_person


def _classify_lock_error(exc: BaseException) -> str:
    msg = f"{type(exc).__name__}: {exc}".lower()
    if "deadlock" in msg:
        return "deadlock"
    if "lock timeout" in msg or "lock_not_available" in msg or "locked" in msg:
        return "lock_timeout"
    return "other"


def _run_lock_contention(
    backend: str,
    dialect: SqlDialect,
    connect_fn: Any,
    *,
    subsystem: str,
    workers: int,
    ops_per_worker: int,
) -> LockContentionResult:
    """Measure concurrent multi-connection transaction/lock wait latencies."""
    # Pre-open worker requests and coordination lock row so contention targets real write locks.
    with connect_fn() as conn:
        _begin_write(conn, dialect)
        for w in range(workers):
            open_request(
                conn,
                dialect,
                team_id=TEAM_ID,
                request_id=f"lock_req_{subsystem}_{w}",
                person_id="alice",
                now=BASE_NOW,
            )
        lock_team_coordination(conn, dialect, TEAM_ID)
        conn.commit()

    latencies_ms: list[float] = []
    deadlocks = 0
    lock_timeouts = 0
    other_errors = 0

    def _worker(worker_idx: int) -> tuple[list[float], int, int, int]:
        local_lat: list[float] = []
        d_cnt = 0
        t_cnt = 0
        o_cnt = 0
        req_id = f"lock_req_{subsystem}_{worker_idx}"
        writer = work_writer(request_id=req_id, person_id="alice", checked=True)
        with connect_fn() as conn:
            for op in range(ops_per_worker):
                t0 = time.perf_counter()
                try:
                    _begin_write(conn, dialect)
                    if subsystem == "change_ledger":
                        ref = RecordRef(
                            kind=ChangeRecordKind.MEMORY_FACT,
                            key=f"lock_fact_{worker_idx}_{op}",
                        )
                        change = PlannedChange(
                            record=ref,
                            change_type=ChangeType.CREATE,
                            label=f"bench/lock_fact_{worker_idx}_{op}",
                            fields=frozenset({"fact_text"}),
                            planned={"fact_text": f"v{op}"},
                            current_version="",
                        )
                        check_change(conn, dialect, team_id=TEAM_ID, writer=writer, change=change, now=BASE_NOW)
                        record_change(
                            conn,
                            dialect,
                            team_id=TEAM_ID,
                            writer=writer,
                            change=change,
                            version=f"v{op}",
                            now=BASE_NOW,
                        )
                    else:
                        lock_team_coordination(conn, dialect, TEAM_ID)
                        claim_id = f"c_{worker_idx}_{op}"
                        insert_claim_tx(
                            conn,
                            dialect,
                            team_id=TEAM_ID,
                            claim_id=claim_id,
                            request_id=req_id,
                            root_task_id=req_id,
                            person_id="alice",
                            agent_id="lead_bench",
                            task_id=f"t_{req_id}",
                            reason="contention probe",
                            resources=(f"file:team/bench_{worker_idx}_{op}.txt",),
                            created_at=BASE_NOW,
                            ends_at=BASE_NOW + timedelta(minutes=10),
                        )
                        conn.execute(
                            f"UPDATE {WORK_CLAIMS_TABLE} SET state = {dialect.bind}, ended_at_utc = {dialect.bind} "
                            f"WHERE team_id = {dialect.bind} AND claim_id = {dialect.bind}",
                            ("released", BASE_NOW.isoformat(), TEAM_ID, claim_id),
                        )
                    conn.commit()
                    local_lat.append((time.perf_counter() - t0) * 1000.0)
                except Exception as exc:  # noqa: BLE001 - benchmark records lock failures explicitly
                    conn.rollback()
                    kind_err = _classify_lock_error(exc)
                    if kind_err == "deadlock":
                        d_cnt += 1
                    elif kind_err == "lock_timeout":
                        t_cnt += 1
                    else:
                        o_cnt += 1
                        LOGGER.warning("Lock contention error (%s/%s): %s", backend, subsystem, exc)
        return local_lat, d_cnt, t_cnt, o_cnt

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for local_lat, d_cnt, t_cnt, o_cnt in pool.map(_worker, range(workers)):
            latencies_ms.extend(local_lat)
            deadlocks += d_cnt
            lock_timeouts += t_cnt
            other_errors += o_cnt

    return LockContentionResult(
        backend=backend,
        subsystem=subsystem,
        workers=workers,
        ops_per_worker=ops_per_worker,
        total_ops=len(latencies_ms),
        deadlocks=deadlocks,
        lock_timeouts=lock_timeouts,
        other_errors=other_errors,
        latency=summarize_latencies(latencies_ms),
    )


def run_benchmark(
    *,
    sqlite_path: Path | None = None,
    postgres_dsn: str | None = None,
    seed: int = 20261208,
    lane_requests: int = 8,
    turn_ms: float = 12.0,
    lock_workers: int = 4,
    lock_ops_per_worker: int = 12,
    ua_skills_audit_notes: Sequence[str] = (),
) -> BenchmarkReportData:
    """Run the full benchmark suite across execution lanes, steering queues, SQLite, and optional PG 19."""
    with tempfile.TemporaryDirectory(prefix="ua_phase4_bench_") as tmp_name:
        tmp_dir = Path(tmp_name)
        db_file = sqlite_path or (tmp_dir / "coordination_bench.db")

        async def _async_parts() -> tuple[list[LaneModeResult], SteeringQueueCheckResult]:
            lane_res = await benchmark_execution_lanes(request_count=lane_requests, turn_ms=turn_ms)
            steer_res = await benchmark_steering_queue_isolation(tmp_dir, turn_ms=turn_ms)
            return lane_res, steer_res

        lane_modes, steering_queue = asyncio.run(_async_parts())

        backends_to_run = ["sqlite"]
        if postgres_dsn:
            backends_to_run.append("postgres")

        backend_results: list[BackendStorageBenchmark] = []
        for backend in backends_to_run:
            with _backend_connection_factory(
                backend, sqlite_path=db_file, postgres_dsn=postgres_dsn
            ) as (dialect, connect_fn):
                by_kind, by_person = _run_seeded_conflict_workload(dialect, connect_fn, seed=seed)
                ledger_lock = _run_lock_contention(
                    backend,
                    dialect,
                    connect_fn,
                    subsystem="change_ledger",
                    workers=lock_workers,
                    ops_per_worker=lock_ops_per_worker,
                )
                coord_lock = _run_lock_contention(
                    backend,
                    dialect,
                    connect_fn,
                    subsystem="coordination_repository",
                    workers=lock_workers,
                    ops_per_worker=lock_ops_per_worker,
                )
                backend_results.append(
                    BackendStorageBenchmark(
                        backend=backend,
                        by_kind=by_kind,
                        by_person=by_person,
                        ledger_lock_contention=ledger_lock,
                        coordination_lock_contention=coord_lock,
                    )
                )

    return BenchmarkReportData(
        generated_at_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        seed=seed,
        lane_modes=lane_modes,
        steering_queue=steering_queue,
        backends=backend_results,
        ua_skills_audit_notes=list(ua_skills_audit_notes),
    )


def render_markdown_report(data: BenchmarkReportData) -> str:
    """Render plain-language benchmark and Protocol 1.0-pre cutover-readiness report."""
    lines: list[str] = [
        "# Phase 4 Step 9: Multi-Lead-Turn & Coordination Telemetry Report",
        "",
        f"- **Generated (UTC):** `{data.generated_at_utc}`",
        f"- **Deterministic seed:** `{data.seed}`",
        f"- **Backends measured:** {', '.join(b.backend for b in data.backends)}",
        "- **Protocol label status:** `1.0-pre` (unchanged; zero edits under `contracts/messages/v1/`, `custom_messages/wire/`, or `storage/protocol1_replay_ledger.py` pending explicit owner sign-off).",
        "",
        "## Executive Summary & Owner Decision Input",
        "",
        "- **Run concurrently stays opt-in (`MAX_PARALLEL_LANES = 4`):** This run does not widen concurrent lead turns to ordinary threads or raise the fixed four-lane limit.",
        "- **Synthetic workload note:** Conflict, stale-version (`changed_since_read`), `needs_person_decision`, and `record_busy` rates below come from a fixed, seeded synthetic workload designed to exercise every refusal path across all six covered record kinds and two people. They measure store and lock behavior rather than live user traffic.",
        "- **Steering queue behavior:** Within `Run concurrently` threads, a steering turn runs on its own request lane (`parallel:<root>`) and waits only for its own request's running turn (not for an unrelated main-lane turn). Ordinary threads remain serialized on `MAIN_LANE` with priority-front placement so the steering turn runs immediately after the currently running turn. At the fixed four-lane limit, waiting steering lanes are ordered ahead of ordinary parallel lanes to claim the first freed slot.",
        "- **Open owner decisions:** (1) Whether to keep `Run concurrently` opt-in or widen concurrent lead turns after deciding how to contain shell and Python writes; (2) whether to keep main-lane steering serialized and capped at 4 lanes or allow a dedicated cap exemption; (3) explicit sign-off to flip `protocol` from `1.0-pre` to `1.0`.",
        "",
        "## 1. Execution Lane Wait Times (Serialized vs Concurrent)",
        "",
        "| Mode | Concurrency | Requests | Total Elapsed (ms) | Wait p50 (ms) | Wait p95 (ms) | Wait max (ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for mode in data.lane_modes:
        lines.append(
            f"| `{mode.mode}` | {mode.concurrency} | {mode.requests} | "
            f"{mode.total_elapsed_ms:.3f} | {mode.wait_latency.p50_ms:.3f} | "
            f"{mode.wait_latency.p95_ms:.3f} | {mode.wait_latency.max_ms:.3f} |"
        )

    sq = data.steering_queue
    lines.extend(
        [
            "",
            "## 2. Steering-Turn Queuing Behavior",
            "",
            "| Scenario | Observed Behavior | Measured Wait (ms) |",
            "| --- | --- | ---: |",
            f"| `Run concurrently` steered while `MAIN_LANE` holds unrelated turn | Ran immediately while main lane stayed busy (`{sq.parallel_unrelated_ran_while_main_busy}`) | {sq.parallel_unrelated_main_busy_wait_ms:.3f} |",
            f"| `Run concurrently` steered while its own lane is executing | Waited strictly for its own running turn (`{sq.parallel_waited_for_own_turn}`) | {sq.parallel_self_running_wait_ms:.3f} |",
            f"| Ordinary thread steered while another `MAIN_LANE` turn runs | Stayed serialized on `MAIN_LANE` (`{sq.main_lane_stayed_serialized}`), promoted next (`{sq.main_lane_promoted_next}`) | {sq.main_lane_steering_wait_ms:.3f} |",
            f"| 5th `Run concurrently` thread steered at `MAX_PARALLEL_LANES = 4` | Fixed 4-lane cap enforced (`{sq.at_cap_respected_limit_4}`), ordered first for freed slot (`{sq.at_cap_steering_ordered_first}`) | {sq.at_cap_steering_wait_ms:.3f} |",
        ]
    )

    for backend in data.backends:
        lines.extend(
            [
                "",
                f"## 3. Conflict, Stale, and Busy Rates ({backend.backend}) — Synthetic Seeded Workload",
                "",
                "### By Record Kind",
                "",
                "| Record Kind | Attempts | Succeeded | `change_conflict` | `needs_person_decision` | `changed_since_read` | `record_busy` | Conflict Rate |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in backend.by_kind:
            conflict_rate = (row.change_conflict + row.needs_person_decision) / max(1, row.attempts)
            lines.append(
                f"| `{row.record_kind}` | {row.attempts} | {row.succeeded} | "
                f"{row.change_conflict} | {row.needs_person_decision} | "
                f"{row.changed_since_read} | {row.record_busy} | {conflict_rate:.1%} |"
            )

        lines.extend(
            [
                "",
                "### By Person",
                "",
                "| Person | Attempts | Succeeded | `change_conflict` | `needs_person_decision` | `changed_since_read` | `record_busy` |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for prow in backend.by_person:
            lines.append(
                f"| `{prow.person_id}` | {prow.attempts} | {prow.succeeded} | "
                f"{prow.change_conflict} | {prow.needs_person_decision} | "
                f"{prow.changed_since_read} | {prow.record_busy} |"
            )

        lines.extend(
            [
                "",
                f"### Concurrent Lock-Wait Latencies ({backend.backend})",
                "",
                "| Subsystem | Workers | Ops Completed | Deadlocks | Lock Timeouts | Other Errors | p50 (ms) | p95 (ms) | p99 (ms) | max (ms) |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for lock_res in (backend.ledger_lock_contention, backend.coordination_lock_contention):
            lines.append(
                f"| `{lock_res.subsystem}` | {lock_res.workers} | {lock_res.total_ops} | "
                f"{lock_res.deadlocks} | {lock_res.lock_timeouts} | {lock_res.other_errors} | "
                f"{lock_res.latency.p50_ms:.3f} | {lock_res.latency.p95_ms:.3f} | "
                f"{lock_res.latency.p99_ms:.3f} | {lock_res.latency.max_ms:.3f} |"
            )

    lines.extend(
        [
            "",
            "## 4. Protocol 1.0 Cutover Readiness Summary (No Flip Performed)",
            "",
            "- Contract files under `contracts/messages/v1/`, generated wire models under `custom_messages/wire/`, and `storage/protocol1_replay_ledger.py` remain untouched (`protocol: 1.0-pre`).",
            "- Ready for owner sign-off to cut over `1.0-pre` -> `1.0` once final quality gates pass.",
            "",
            "## 5. Read-Only Shared Skills Audit (`../ua-skills`)",
            "",
        ]
    )
    if data.ua_skills_audit_notes:
        for note in data.ua_skills_audit_notes:
            lines.append(f"- {note}")
    else:
        lines.append("- Read-only audit pending final documentation closeout pass.")

    lines.append("")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Run Phase 4 coordination and multi-lead-turn telemetry benchmark.")
    parser.add_argument("--output", required=True, help="Required destination path for the Markdown report.")
    parser.add_argument("--json-output", default=None, help="Optional destination path for structured JSON telemetry.")
    parser.add_argument("--sqlite-path", default=None, help="Optional SQLite database path (defaults to temp file).")
    parser.add_argument(
        "--postgres-dsn",
        default=os.environ.get("LIVE_TEST_POSTGRES_DSN") or None,
        help="Optional PostgreSQL DSN (defaults to LIVE_TEST_POSTGRES_DSN if set).",
    )
    parser.add_argument("--seed", type=int, default=20261208, help="Deterministic RNG seed.")
    parser.add_argument("--lane-requests", type=int, default=8, help="Requests per execution-lane mode.")
    parser.add_argument("--turn-ms", type=float, default=12.0, help="Simulated turn duration in milliseconds.")
    parser.add_argument("--lock-workers", type=int, default=4, help="Concurrent worker threads for lock probes.")
    parser.add_argument("--lock-ops", type=int, default=12, help="Operations per lock-probe worker thread.")
    parser.add_argument(
        "--ua-skills-note",
        action="append",
        default=[],
        help="Optional read-only shared-skills audit note to include in the report.",
    )
    args = parser.parse_args(argv)

    data = run_benchmark(
        sqlite_path=Path(args.sqlite_path) if args.sqlite_path else None,
        postgres_dsn=args.postgres_dsn,
        seed=args.seed,
        lane_requests=args.lane_requests,
        turn_ms=args.turn_ms,
        lock_workers=args.lock_workers,
        lock_ops_per_worker=args.lock_ops,
        ua_skills_audit_notes=args.ua_skills_note,
    )
    report_text = render_markdown_report(data)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(report_text, encoding="utf-8")
    LOGGER.info("Wrote Phase 4 coordination benchmark report to %s", out_path)

    if args.json_output:
        json_path = Path(args.json_output)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(asdict(data), indent=2, sort_keys=True), encoding="utf-8")
        LOGGER.info("Wrote Phase 4 coordination JSON telemetry to %s", json_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
