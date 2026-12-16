"""Reproducible Phase 4 coordination, lane-wait, steering-queue, and lock-wait benchmark.

Measures the telemetry specified for multi-lead-turn evaluation:
1. Execution lane wait times via real TaskManager + AgentExecutionLanes +
   start_parallel_lanes (serialized MAIN_LANE vs concurrent Run concurrently
   lanes capped at MAX_PARALLEL_LANES=4).
2. Steering-turn queuing behavior: Run concurrently lane isolation, own-turn
   wait, main-lane next-turn serialization, and priority ordering within the
   fixed MAX_PARALLEL_LANES=4 cap.
3. Refusal-path verification matrix (yes/n/a per covered kind) using real store
   stale-version checks (KnowledgeRepository, PinnedMemoryRepository,
   ScheduleStore, ObjectiveRepository, HeartbeatStore; n/a for file) and real
   store coordination-key builders (_page_coordination_key, fact_coordination_key,
   record_ref_to_resource_key).
4. Seeded random concurrent conflict/stale/busy workload across all 6 covered
   record kinds and 2 people on SQLite and real PostgreSQL 19 (isolated schema).
5. Multi-connection concurrent row-contending lock-wait latencies for both
   change_ledger (contending on shared records) and coordination_repository
   (contending on coordination_team_locks FOR UPDATE).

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
from functools import partial
import json
import logging
import os
from pathlib import Path
import random
import statistics
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
from typing import Any, Iterator, Sequence
from uuid import uuid4

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from custom_agents.execution_lanes import (  # noqa: E402
    MAX_PARALLEL_LANES,
    lane_for_task,
    parallel_lane,
    root_of_lane,
)
from custom_agents.execution_lanes_runtime import (  # noqa: E402
    ParallelLanes,
    parallel_lanes_with_work,
    start_parallel_lanes,
)
from custom_agents.heartbeat_store import HeartbeatStore  # noqa: E402
from custom_agents.lead_steering_runtime import (  # noqa: E402
    get_lead_steering_coordinator,
    request_priority_steering_turn,
)
from custom_agents.schedule_store import (  # noqa: E402
    ScheduleStore,
    ScheduleWriteConflict,
    schedule_record_digest,
)
from custom_agents.task_manager import TaskManager  # noqa: E402
from custom_agents.task_queue_safety import next_ready_task  # noqa: E402
from custom_messages.contracts.routing_v1 import (  # noqa: E402
    DELIVERY_MODE_INTERACTIVE,
    GatewayContext,
    MessageHeader,
    MessageMeta,
)
from custom_messages.contracts.schedule_v1 import ScheduledMessage  # noqa: E402
from custom_messages.contracts.task_v1 import Task  # noqa: E402
from custom_messages.enums import (  # noqa: E402
    ChangeRecordKind,
    ChangeRefusal,
    MessageMetaType,
    ObjectiveHorizon,
    ProgressState,
    ScheduleManagementClass,
)
from custom_messages.records.objectives import (  # noqa: E402
    ObjectiveRecord,
    ObjectiveSuccessCriterion,
    objective_version,
)
from custom_messages.records.knowledge import (  # noqa: E402
    CODE_CONFLICT,
    KnowledgeActor,
    KnowledgeError,
    PageChange,
    PageDraft,
    PageKey,
)
from ua_kernel.knowledge.vocabulary import (  # noqa: E402
    ActorKind,
    ChangeKind,
    KnowledgeSpace,
    PageStatus,
    PageType,
)
from runtime_hosting.agent_execution import MAIN_LANE, AgentExecutionLanes  # noqa: E402
from storage.change_ledger import (  # noqa: E402
    ChangeRefused,
    ChangeType,
    ChangeWriter,
    ChangeWriterKind,
    PlannedChange,
    RecordRef,
    check_change,
    open_request,
    record_change,
    save_review,
    work_writer,
)
from storage.change_ledger_schema import ensure_ledger_tables  # noqa: E402
from storage.config import StorageSettings, resolve_storage_settings  # noqa: E402
from storage.coordination_repository import (  # noqa: E402
    WORK_CLAIMS_TABLE,
    ensure_coordination_tables,
    insert_claim_tx,
    lock_team_coordination,
    record_ref_to_resource_key,
)
from storage.heartbeat_changes import HeartbeatWriter  # noqa: E402
from storage.heartbeat_repository import heartbeat_item_version  # noqa: E402
from storage.knowledge_repository import _page_coordination_key, create_knowledge_repository  # noqa: E402
from storage.objective_changes import ObjectiveWriter  # noqa: E402
from storage.objective_repository import create_objective_repository  # noqa: E402
from storage.pinned_memory_changes import (  # noqa: E402
    MemoryWriter,
    fact_coordination_key,
    pinned_memory_record_digest_values,
)
from storage.pinned_memory_repository import (  # noqa: E402
    PinnedMemoryConflictError,
    create_pinned_memory_repository,
)
from storage.schedule_changes import ScheduleWriter  # noqa: E402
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
LOCK_TAIL_WARN_MS = 250.0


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
    turn_ms: float
    total_elapsed_ms: float
    wait_latency: LatencySummary
    add_task_avg_ms: float
    next_ready_task_avg_ms: float
    state_update_avg_ms: float
    per_request_bookkeeping_ms: float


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
class RefusalPathVerification:
    record_kind: str
    change_conflict: bool
    needs_person_decision: bool
    changed_since_read: bool | None  # None => n/a (files have no layer-1 version check)
    record_busy: bool


@dataclass(frozen=True)
class KindConflictCounts:
    record_kind: str
    attempts: int
    succeeded: int
    change_conflict: int
    needs_person_decision: int
    changed_since_read: int | None  # None => n/a for file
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
    succeeded: int
    refused_conflict: int
    deadlocks: int
    lock_timeouts: int
    other_errors: int
    latency: LatencySummary


@dataclass(frozen=True)
class BackendStorageBenchmark:
    backend: str
    refusal_matrix: list[RefusalPathVerification]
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


async def benchmark_execution_lanes(
    tmp_dir: Path,
    *,
    request_count: int = 8,
    turn_ms: float = 500.0,
) -> list[LaneModeResult]:
    """Measure admission wait times through real TaskManager + AgentExecutionLanes + parallel_lanes_with_work.

    C13: All requests are queued first (measuring ``add_task`` separately), then one common
    scheduling start timestamp is taken before any lane begins executing so each request's wait
    reflects real lane scheduling rather than setup time for subsequent ``add_task`` calls.
    Per-request bookkeeping (``add_task``, ``next_ready_task``, state transitions) is reported
    alongside the scheduling waits, using ``operations_runtime.run`` in both modes for parity (F6).

    Compares the two real product modes only:
    - ``serialized_main_lane``: ordinary threads on MAIN_LANE (1 turn at a time)
    - ``concurrent_parallel_4``: Run concurrently threads scheduled by ``parallel_lanes_with_work``
      within the fixed ``MAX_PARALLEL_LANES = 4`` cap.
    """
    turn_seconds = max(0.002, turn_ms / 1000.0)
    results: list[LaneModeResult] = []

    # 1. Serialized MAIN_LANE mode via real TaskManager + next_ready_task + AgentExecutionLanes.
    tm_main = TaskManager(db_path=str(tmp_dir / "lanes_main.db"))
    tm_main.set_owner_identity("lead_main", "TeamLead", TEAM_ID, "TeamArchitect")
    tm_main.parallel_lanes_enabled = True
    main_lanes = AgentExecutionLanes()
    add_ms_main: list[float] = []
    next_ms_main: list[float] = []
    state_ms_main: list[float] = []
    waits_main: list[float] = []

    for i in range(request_count):
        tid = f"main_req_{i}"
        t0 = time.perf_counter()
        assert tm_main.add_task(
            Task(task_id=tid, task_type=MessageMetaType.REQUEST, problem_statement=f"work {tid}"),
            MessageHeader(from_agent_id="gateway", response_routing_key="gateway"),
            MessageMeta(
                gateway_context=GatewayContext(
                    canonical_user_id="alice",
                    parallel_thread=False,
                    delivery_mode=DELIVERY_MODE_INTERACTIVE,
                )
            ),
            owner_person_id="alice",
        )
        add_ms_main.append((time.perf_counter() - t0) * 1000.0)

    # Common scheduling start timestamp after all requests are queued (C13).
    t_sched_main = time.perf_counter()
    while True:
        t_next = time.perf_counter()
        next_tid = await tm_main.operations_runtime.run(partial(next_ready_task, tm_main), MAIN_LANE)
        if next_tid is None:
            break
        next_ms_main.append((time.perf_counter() - t_next) * 1000.0)
        async with main_lanes.hold(MAIN_LANE):
            t_s1 = time.perf_counter()
            assert await tm_main.operations_runtime.run(
                tm_main.update_main_task_state, next_tid, ProgressState.IN_PROGRESS, BASE_NOW.isoformat()
            )
            s1_ms = (time.perf_counter() - t_s1) * 1000.0
            waits_main.append((time.perf_counter() - t_sched_main) * 1000.0)
            await asyncio.sleep(turn_seconds)
            t_s2 = time.perf_counter()
            assert await tm_main.operations_runtime.run(
                tm_main.update_main_task_state, next_tid, ProgressState.WAITING, BASE_NOW.isoformat()
            )
            state_ms_main.append(s1_ms + (time.perf_counter() - t_s2) * 1000.0)
    total_main_ms = round((time.perf_counter() - t_sched_main) * 1000.0, 3)
    add_avg_main = round(statistics.fmean(add_ms_main), 3) if add_ms_main else 0.0
    next_avg_main = round(statistics.fmean(next_ms_main), 3) if next_ms_main else 0.0
    state_avg_main = round(statistics.fmean(state_ms_main), 3) if state_ms_main else 0.0
    results.append(
        LaneModeResult(
            mode="serialized_main_lane",
            concurrency=1,
            requests=request_count,
            turn_ms=round(turn_ms, 3),
            total_elapsed_ms=total_main_ms,
            wait_latency=summarize_latencies(waits_main),
            add_task_avg_ms=add_avg_main,
            next_ready_task_avg_ms=next_avg_main,
            state_update_avg_ms=state_avg_main,
            per_request_bookkeeping_ms=round(add_avg_main + next_avg_main + state_avg_main, 3),
        )
    )

    # 2. Concurrent Run concurrently mode via real parallel_lanes_with_work + ParallelLanes (cap=4).
    tm_par = TaskManager(db_path=str(tmp_dir / "lanes_parallel.db"))
    tm_par.set_owner_identity("lead_par", "TeamLead", TEAM_ID, "TeamArchitect")
    tm_par.parallel_lanes_enabled = True
    par_lanes = AgentExecutionLanes()
    add_ms_par: list[float] = []
    next_ms_par: list[float] = []
    state_ms_par: list[float] = []
    waits_par: list[float] = []
    done_event = asyncio.Event()
    completed = {"count": 0}

    lead = SimpleNamespace(
        id="lead_par",
        is_team_lead=True,
        paused=False,
        _should_exit=asyncio.Event(),
        task_manager=tm_par,
        deferred_inbox=None,
        _pending_interrupt_responses={},
        _parallel_lanes=ParallelLanes(),
        _execution_lanes=par_lanes,
        _logger=LOGGER,
        _owned_tasks=set(),
    )
    lead._runtime_coordinator = lambda: SimpleNamespace(enabled=lambda: False, available=lambda: False)

    for i in range(request_count):
        tid = f"par_req_{i}"
        t0 = time.perf_counter()
        assert tm_par.add_task(
            Task(task_id=tid, task_type=MessageMetaType.REQUEST, problem_statement=f"work {tid}"),
            MessageHeader(from_agent_id="gateway", response_routing_key="gateway"),
            MessageMeta(
                gateway_context=GatewayContext(
                    canonical_user_id="alice",
                    parallel_thread=True,
                    delivery_mode=DELIVERY_MODE_INTERACTIVE,
                )
            ),
            owner_person_id="alice",
        )
        add_ms_par.append((time.perf_counter() - t0) * 1000.0)

    # Common scheduling start timestamp after all requests are queued (C13).
    t_sched_par = time.perf_counter()

    async def _run_real_parallel_lane(lane: str) -> None:
        tid = root_of_lane(lane)
        assert tid is not None
        async with par_lanes.hold(lane):
            t_next = time.perf_counter()
            popped = await tm_par.operations_runtime.run(partial(next_ready_task, tm_par), lane)
            if popped is None:
                return
            next_ms_par.append((time.perf_counter() - t_next) * 1000.0)
            t_s1 = time.perf_counter()
            await tm_par.operations_runtime.run(
                tm_par.update_main_task_state, popped, ProgressState.IN_PROGRESS, BASE_NOW.isoformat()
            )
            s1_ms = (time.perf_counter() - t_s1) * 1000.0
            waits_par.append((time.perf_counter() - t_sched_par) * 1000.0)
            await asyncio.sleep(turn_seconds)
            t_s2 = time.perf_counter()
            await tm_par.operations_runtime.run(
                tm_par.update_main_task_state, popped, ProgressState.WAITING, BASE_NOW.isoformat()
            )
            state_ms_par.append(s1_ms + (time.perf_counter() - t_s2) * 1000.0)
            completed["count"] += 1
            if completed["count"] >= request_count:
                done_event.set()

    active_workers: dict[str, asyncio.Task[None]] = {}
    while completed["count"] < request_count:
        finished = [ln for ln, t in active_workers.items() if t.done()]
        for ln in finished:
            del active_workers[ln]
        with_work = await parallel_lanes_with_work(lead)
        for ln in with_work:
            if ln in active_workers:
                continue
            if len(active_workers) >= MAX_PARALLEL_LANES:
                break
            active_workers[ln] = asyncio.create_task(_run_real_parallel_lane(ln))
        if active_workers:
            await asyncio.wait(active_workers.values(), return_when=asyncio.FIRST_COMPLETED)
        elif not done_event.is_set():
            break

    if active_workers:
        await asyncio.gather(*active_workers.values())

    total_par_ms = round((time.perf_counter() - t_sched_par) * 1000.0, 3)
    add_avg_par = round(statistics.fmean(add_ms_par), 3) if add_ms_par else 0.0
    next_avg_par = round(statistics.fmean(next_ms_par), 3) if next_ms_par else 0.0
    state_avg_par = round(statistics.fmean(state_ms_par), 3) if state_ms_par else 0.0
    results.append(
        LaneModeResult(
            mode="concurrent_parallel_4",
            concurrency=MAX_PARALLEL_LANES,
            requests=request_count,
            turn_ms=round(turn_ms, 3),
            total_elapsed_ms=total_par_ms,
            wait_latency=summarize_latencies(waits_par),
            add_task_avg_ms=add_avg_par,
            next_ready_task_avg_ms=next_avg_par,
            state_update_avg_ms=state_avg_par,
            per_request_bookkeeping_ms=round(add_avg_par + next_avg_par + state_avg_par, 3),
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


def _coordination_key_for(kind: ChangeRecordKind, rec_key: str, person_id: str) -> tuple[str, tuple[str, str] | None]:
    """Build coordination keys using each covered store's own builder (C10)."""
    if kind is ChangeRecordKind.KNOWLEDGE_PAGE:
        pk = PageKey(space=KnowledgeSpace.PERSONAL, team_id=TEAM_ID, slug=rec_key, owner_person_id=person_id)
        pair = _page_coordination_key(pk)
        return pair[0], pair
    if kind is ChangeRecordKind.MEMORY_FACT:
        pair = fact_coordination_key({"bank": "usermem", "memory_id": rec_key, "canonical_user_id": person_id})
        return pair[0], pair
    mapped = record_ref_to_resource_key(kind, rec_key)
    assert mapped is not None, f"Could not map {kind} key {rec_key!r}"
    return mapped[0], None


@contextmanager
def _backend_storage(
    backend: str,
    *,
    sqlite_path: Path,
    postgres_dsn: str | None,
) -> Iterator[tuple[SqlDialect, StorageSettings, Any]]:
    if backend == "sqlite":
        settings = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(sqlite_path)}})
        with connect_sqlite(str(sqlite_path)) as conn:
            ensure_ledger_tables(conn, SQLITE)
            ensure_coordination_tables(conn, SQLITE)
            conn.commit()
        yield SQLITE, settings, lambda: connect_sqlite(str(sqlite_path))
        return

    assert postgres_dsn is not None
    from psycopg.conninfo import make_conninfo
    from storage.postgres_connection import connect_postgres

    schema = "phase4_bench_" + uuid4().hex
    with connect_postgres(postgres_dsn) as conn:
        conn.execute(f"CREATE SCHEMA {schema}")
        conn.commit()
    scoped_dsn = make_conninfo(postgres_dsn, options=f"-csearch_path={schema}")
    settings = resolve_storage_settings({"backend": "postgres", "postgres": {"dsn": scoped_dsn}})
    try:
        with connect_postgres(scoped_dsn) as conn:
            ensure_ledger_tables(conn, POSTGRES)
            ensure_coordination_tables(conn, POSTGRES)
            conn.commit()
        yield POSTGRES, settings, lambda: connect_postgres(scoped_dsn)
    finally:
        with connect_postgres(postgres_dsn) as conn:
            conn.execute(f"DROP SCHEMA {schema} CASCADE")
            conn.commit()


def _begin_write(conn: Any, dialect: SqlDialect) -> None:
    if dialect is SQLITE:
        conn.execute("BEGIN IMMEDIATE")


def _probe_real_store_stale_version(settings: StorageSettings, kind: ChangeRecordKind, tag: str) -> bool | None:
    """Trigger and verify a real layer-1 CHANGED_SINCE_READ refusal through the record's real store (C10)."""
    if kind is ChangeRecordKind.FILE:
        return None  # Files have no layer-1 version check.

    if kind is ChangeRecordKind.KNOWLEDGE_PAGE:
        repo = create_knowledge_repository(settings)
        actor = KnowledgeActor(kind=ActorKind.PERSON, actor_id="alice", team_id=TEAM_ID, work_person_id="alice")
        pkey = PageKey(space=KnowledgeSpace.PERSONAL, team_id=TEAM_ID, slug=f"stale-{tag}", owner_person_id="alice")
        page1 = repo.apply_page_change(
            PageChange(
                key=pkey,
                base_revision=0,
                draft=PageDraft(title="V1", page_type=PageType.CONCEPT, summary="s1", body="body v1", tags=()),
                status=PageStatus.ACTIVE,
                change_kind=ChangeKind.CREATE,
                change_summary="create",
                actor=actor,
                link_targets=(),
                fingerprint=f"fp1-{tag}",
            ),
            limits=None,
            now=BASE_NOW,
        )
        repo.apply_page_change(
            PageChange(
                key=pkey,
                base_revision=page1.revision,
                draft=PageDraft(title="V2", page_type=PageType.CONCEPT, summary="s2", body="body v2", tags=()),
                status=PageStatus.ACTIVE,
                change_kind=ChangeKind.EDIT,
                change_summary="update",
                actor=actor,
                link_targets=(),
                fingerprint=f"fp2-{tag}",
            ),
            limits=None,
            now=BASE_NOW + timedelta(seconds=1),
        )
        try:
            repo.apply_page_change(
                PageChange(
                    key=pkey,
                    base_revision=page1.revision,
                    draft=PageDraft(title="Stale", page_type=PageType.CONCEPT, summary="st", body="stale", tags=()),
                    status=PageStatus.ACTIVE,
                    change_kind=ChangeKind.EDIT,
                    change_summary="stale update",
                    actor=actor,
                    link_targets=(),
                    fingerprint=f"fp3-{tag}",
                ),
                limits=None,
                now=BASE_NOW + timedelta(seconds=2),
            )
            return False
        except KnowledgeError as exc:
            return exc.code == CODE_CONFLICT == ChangeRefusal.CHANGED_SINCE_READ.value

    if kind is ChangeRecordKind.MEMORY_FACT:
        mrepo = create_pinned_memory_repository(settings)
        mem_writer = MemoryWriter(team_id=TEAM_ID, writer=ChangeWriter(ChangeWriterKind.PERSON, person_id="alice"))
        created = mrepo.create_usermem(
            canonical_user_id="alice",
            fact_text=f"initial fact {tag}",
            capacity=50,
            writer=mem_writer,
        )
        assert created.fact is not None
        old_digest = pinned_memory_record_digest_values(asdict(created.fact))
        mrepo.replace_usermem(
            canonical_user_id="alice",
            memory_id=int(created.fact.memory_id),
            fact_text=f"updated fact {tag}",
            expected_record_digest=old_digest,
            writer=mem_writer,
        )
        try:
            mrepo.replace_usermem(
                canonical_user_id="alice",
                memory_id=int(created.fact.memory_id),
                fact_text=f"stale fact {tag}",
                expected_record_digest=old_digest,
                writer=mem_writer,
            )
            return False
        except PinnedMemoryConflictError:
            return True

    if kind is ChangeRecordKind.SCHEDULE:
        sstore = ScheduleStore(storage_settings=settings, default_cron_timezone="UTC")
        sched_id = f"sched-stale-{tag}"
        sched = ScheduledMessage(
            schedule_id=sched_id,
            schedule_name=f"Check {tag}",
            interval_ms=3_600_000,
            repeat_count=None,
            next_fire_at=(BASE_NOW + timedelta(hours=1)).isoformat(),
            enabled=True,
            management_class=ScheduleManagementClass.USER,
            payload=Task(task_id=f"t-{tag}", task_type=MessageMetaType.REQUEST, problem_statement="Run v1"),
            payload_header=MessageHeader(from_agent_id="gateway", response_routing_key="gateway"),
            payload_meta=MessageMeta(gateway_context=GatewayContext(canonical_user_id="alice")),
            claim_team_id=TEAM_ID,
            claim_named_agent_type="TeamArchitect",
        )
        sstore.add(sched)
        stored = sstore.get_scheduled_message(sched_id)
        assert stored is not None
        old_digest = schedule_record_digest(stored)
        sstore.set_enabled(sched_id, False, expected_record_digest=old_digest)
        try:
            sstore.set_enabled(sched_id, True, expected_record_digest=old_digest)
            return False
        except ScheduleWriteConflict:
            return True

    if kind is ChangeRecordKind.OBJECTIVE:
        orepo = create_objective_repository(settings, logger=LOGGER)
        scope = "lead_bench"
        obj_id = f"obj-stale-{tag}"
        orepo.insert_objective(
            ObjectiveRecord(
                objective_id=obj_id,
                title="Old title",
                desired_outcome="Old outcome",
                why="Benchmark stale-version probe.",
                horizon=ObjectiveHorizon.FINITE,
                owner_agent_id=scope,
                owner_canonical_user_id="alice",
                team_id=TEAM_ID,
                success_criteria=[ObjectiveSuccessCriterion(criterion_id="crit_1", description="Done.")],
            )
        )
        loaded = orepo.get_objective(obj_id, owner_agent_id=scope)
        assert loaded is not None
        old_ver = objective_version(loaded)

        def _set_title(rec: ObjectiveRecord) -> bool:
            rec.title = "New title"
            return True

        def _set_outcome(rec: ObjectiveRecord) -> bool:
            rec.desired_outcome = "Stale"
            return True

        orepo.change_objective(
            obj_id,
            owner_agent_id=scope,
            change=_set_title,
            expected_version=old_ver,
        )
        try:
            orepo.change_objective(
                obj_id,
                owner_agent_id=scope,
                change=_set_outcome,
                expected_version=old_ver,
            )
            return False
        except ChangeRefused as exc:
            return exc.reason is ChangeRefusal.CHANGED_SINCE_READ

    if kind is ChangeRecordKind.HEARTBEAT_ITEM:
        hstore = HeartbeatStore(storage_settings=settings)
        src_id = f"src-{tag}"
        hstore.ensure_source(source_id=src_id)
        item = hstore.add_item(source_id=src_id, title="Old HB", instruction="Check v1", conversation_id="conv-1")
        old_ver = heartbeat_item_version(item)
        hstore.update_item(item.heartbeat_item_id, title="New HB", expected_version=old_ver)
        try:
            hstore.update_item(item.heartbeat_item_id, instruction="Stale HB", expected_version=old_ver)
            return False
        except ChangeRefused as exc:
            return exc.reason is ChangeRefusal.CHANGED_SINCE_READ

    return None


def _verify_refusal_paths(
    dialect: SqlDialect,
    settings: StorageSettings,
    connect_fn: Any,
) -> list[RefusalPathVerification]:
    """Verify every supported refusal path per covered record kind using real stores & key builders (C10)."""
    verifications: list[RefusalPathVerification] = []
    now = BASE_NOW
    with connect_fn() as conn:
        req_a = "verify_req_a"
        req_b = "verify_req_b"
        writer_a = work_writer(request_id=req_a, person_id="alice", checked=True)
        writer_b = work_writer(request_id=req_b, person_id="alice", checked=True)
        _begin_write(conn, dialect)
        open_request(conn, dialect, team_id=TEAM_ID, request_id=req_a, person_id="alice", now=now)
        open_request(conn, dialect, team_id=TEAM_ID, request_id=req_b, person_id="alice", now=now)
        conn.commit()

        for idx, kind in enumerate(COVERED_RECORD_KINDS):
            stale_ok = _probe_real_store_stale_version(settings, kind, tag=f"verify-{idx}")
            rec_key = _record_key_for_kind(kind, "alice", idx)
            ref = RecordRef(kind=kind, key=rec_key)
            _rk, coord_key = _coordination_key_for(kind, rec_key, "alice")

            # Seed create + update from req_a.
            _begin_write(conn, dialect)
            c1 = PlannedChange(
                record=ref,
                change_type=ChangeType.CREATE,
                label=f"verify/{rec_key}",
                fields=frozenset({"body"}),
                planned={"body": "v1"},
                current_version="",
                coordination_key=coord_key,
            )
            check_change(conn, dialect, team_id=TEAM_ID, writer=writer_a, change=c1, now=now)
            record_change(conn, dialect, team_id=TEAM_ID, writer=writer_a, change=c1, version="v1", now=now)
            c2 = PlannedChange(
                record=ref,
                change_type=ChangeType.CHANGE,
                label=f"verify/{rec_key}",
                fields=frozenset({"body"}),
                current={"body": "v1"},
                planned={"body": "v2"},
                current_version="v1",
                coordination_key=coord_key,
            )
            check_change(conn, dialect, team_id=TEAM_ID, writer=writer_a, change=c2, now=now)
            record_change(conn, dialect, team_id=TEAM_ID, writer=writer_a, change=c2, version="v2", now=now)
            conn.commit()

            # Check change_conflict + needs_person_decision from req_b.
            hit_conflict = False
            hit_needs_person = False
            b_change = PlannedChange(
                record=ref,
                change_type=ChangeType.CHANGE,
                label=f"verify/{rec_key}",
                fields=frozenset({"body"}),
                current={"body": "v2"},
                planned={"body": "from_b"},
                current_version="v2",
                coordination_key=coord_key,
            )
            _begin_write(conn, dialect)
            try:
                check_change(conn, dialect, team_id=TEAM_ID, writer=writer_b, change=b_change, now=now)
            except ChangeRefused as exc:
                hit_conflict = exc.reason is ChangeRefusal.CHANGE_CONFLICT
                if exc.review is not None:
                    save_review(conn, dialect, exc.review)
            conn.commit()

            _begin_write(conn, dialect)
            try:
                check_change(conn, dialect, team_id=TEAM_ID, writer=writer_b, change=b_change, now=now)
            except ChangeRefused as exc:
                hit_needs_person = exc.reason is ChangeRefusal.NEEDS_PERSON_DECISION
            conn.commit()

            # Check record_busy via live claim using real store coordination key.
            busy_key = _record_key_for_kind(kind, "alice", idx + 200)
            busy_ref = RecordRef(kind=kind, key=busy_key)
            busy_res_key, busy_coord_key = _coordination_key_for(kind, busy_key, "alice")
            _begin_write(conn, dialect)
            lock_team_coordination(conn, dialect, TEAM_ID)
            insert_claim_tx(
                conn,
                dialect,
                team_id=TEAM_ID,
                claim_id=f"verify_claim_{kind.value}",
                request_id=req_a,
                root_task_id=req_a,
                person_id="alice",
                agent_id="lead_bench",
                task_id="task_verify_a",
                reason="verify live claim",
                resources=(busy_res_key,),
                created_at=now,
                ends_at=now + timedelta(minutes=15),
            )
            conn.commit()

            hit_busy = False
            busy_change = PlannedChange(
                record=busy_ref,
                change_type=ChangeType.CHANGE,
                label=f"verify/{busy_key}",
                fields=frozenset({"body"}),
                planned={"body": "blocked"},
                current_version="v1",
                coordination_key=busy_coord_key,
            )
            _begin_write(conn, dialect)
            try:
                check_change(conn, dialect, team_id=TEAM_ID, writer=writer_b, change=busy_change, now=now)
            except ChangeRefused as exc:
                hit_busy = exc.reason is ChangeRefusal.RECORD_BUSY
            conn.commit()

            verifications.append(
                RefusalPathVerification(
                    record_kind=kind.value,
                    change_conflict=hit_conflict,
                    needs_person_decision=hit_needs_person,
                    changed_since_read=stale_ok,
                    record_busy=hit_busy,
                )
            )
    return verifications


@dataclass
class _SeededPoolSlot:
    kind: ChangeRecordKind
    person_id: str
    slot: int
    rec_key: str
    res_key: str
    coord_key: tuple[str, str] | None
    store_handle: Any
    initial_version: Any


@dataclass(frozen=True)
class _RealStoreBundle:
    krepo: Any
    mrepo: Any
    sstore: ScheduleStore
    orepo: Any
    hstore: HeartbeatStore


def _open_real_store_bundle(settings: StorageSettings) -> _RealStoreBundle:
    """Instantiate each real store once before concurrent workers run so schema setup runs once."""
    return _RealStoreBundle(
        krepo=create_knowledge_repository(settings),
        mrepo=create_pinned_memory_repository(settings),
        sstore=ScheduleStore(storage_settings=settings, default_cron_timezone="UTC"),
        orepo=create_objective_repository(settings, logger=LOGGER),
        hstore=HeartbeatStore(storage_settings=settings),
    )


def _seed_real_store_pool(
    stores: _RealStoreBundle,
    *,
    person_id: str,
    p_idx: int,
    seed: int,
    now: datetime,
) -> dict[ChangeRecordKind, list[_SeededPoolSlot]]:
    """Pre-seed 2 real records per kind per person so concurrent requests hit real store versions (C14)."""
    krepo, mrepo, sstore, orepo, hstore = stores.krepo, stores.mrepo, stores.sstore, stores.orepo, stores.hstore
    hb_src_id = f"hb-src-{person_id}-{seed}"
    hstore.ensure_source(source_id=hb_src_id)
    mem_writer = MemoryWriter(team_id=TEAM_ID, writer=ChangeWriter(ChangeWriterKind.PERSON, person_id=person_id))
    actor = KnowledgeActor(team_id=TEAM_ID, kind=ActorKind.PERSON, actor_id=person_id, display_name=person_id.title())

    pool: dict[ChangeRecordKind, list[_SeededPoolSlot]] = {}
    for k_idx, kind in enumerate(COVERED_RECORD_KINDS):
        slots: list[_SeededPoolSlot] = []
        for slot in range(2):
            idx = 500 + p_idx * 50 + k_idx * 4 + slot
            tag = f"pool-{seed}-{person_id}-{k_idx}-{slot}"
            handle: Any = None
            init_ver: Any = None
            coord_key: tuple[str, str] | None = None

            if kind is ChangeRecordKind.KNOWLEDGE_PAGE:
                pkey = PageKey(
                    team_id=TEAM_ID,
                    space=KnowledgeSpace.PERSONAL,
                    owner_person_id=person_id,
                    slug=f"bench-page-{tag}",
                )
                page = krepo.apply_page_change(
                    PageChange(
                        key=pkey,
                        base_revision=0,
                        draft=PageDraft(title="Init", page_type=PageType.CONCEPT, summary="s", body="b0", tags=()),
                        status=PageStatus.ACTIVE,
                        change_kind=ChangeKind.CREATE,
                        change_summary="seed",
                        actor=actor,
                        link_targets=(),
                        fingerprint=f"fp-seed-{tag}",
                    ),
                    limits=None,
                    now=now,
                )
                rec_key = f"personal:{person_id}:{pkey.slug}"
                coord_key = _page_coordination_key(pkey)
                # F2: Use the store's own coordination resource key (without the duplicate person_id segment).
                res_key = coord_key[0]
                handle = pkey
                init_ver = (int(page.revision), page.title, page.body)

            elif kind is ChangeRecordKind.MEMORY_FACT:
                created = mrepo.create_usermem(
                    canonical_user_id=person_id,
                    fact_text=f"seed fact {tag}",
                    capacity=50,
                    writer=mem_writer,
                )
                assert created.fact is not None
                mem_id = int(created.fact.memory_id)
                rec_key = str(mem_id)
                res_key, coord_key = _coordination_key_for(kind, rec_key, person_id)
                handle = mem_id
                init_ver = pinned_memory_record_digest_values(asdict(created.fact))

            elif kind is ChangeRecordKind.SCHEDULE:
                sched_id = f"sched-{tag}"
                sched = ScheduledMessage(
                    schedule_id=sched_id,
                    schedule_name=f"Pool {tag}",
                    interval_ms=3_600_000,
                    repeat_count=None,
                    next_fire_at=(now + timedelta(hours=1)).isoformat(),
                    enabled=True,
                    management_class=ScheduleManagementClass.USER,
                    payload=Task(task_id=f"t-{tag}", task_type=MessageMetaType.REQUEST, problem_statement="Run v0"),
                    payload_header=MessageHeader(from_agent_id="gateway", response_routing_key="gateway"),
                    payload_meta=MessageMeta(gateway_context=GatewayContext(canonical_user_id=person_id)),
                    claim_team_id=TEAM_ID,
                    claim_named_agent_type="TeamArchitect",
                )
                sstore.add(sched)
                stored = sstore.get_scheduled_message(sched_id)
                assert stored is not None
                rec_key = sched_id
                res_key, coord_key = _coordination_key_for(kind, rec_key, person_id)
                handle = sched_id
                init_ver = stored.model_copy(deep=True)

            elif kind is ChangeRecordKind.OBJECTIVE:
                obj_id = f"obj-{tag}"
                orepo.insert_objective(
                    ObjectiveRecord(
                        objective_id=obj_id,
                        title="Seed title",
                        desired_outcome="Seed outcome",
                        why="Concurrent benchmark pool.",
                        horizon=ObjectiveHorizon.FINITE,
                        owner_agent_id="lead_bench",
                        owner_canonical_user_id=person_id,
                        team_id=TEAM_ID,
                        success_criteria=[ObjectiveSuccessCriterion(criterion_id="crit_1", description="Done.")],
                    )
                )
                loaded = orepo.get_objective(obj_id, owner_agent_id="lead_bench")
                assert loaded is not None
                rec_key = obj_id
                res_key, coord_key = _coordination_key_for(kind, rec_key, person_id)
                handle = obj_id
                init_ver = objective_version(loaded)

            elif kind is ChangeRecordKind.HEARTBEAT_ITEM:
                item = hstore.add_item(
                    source_id=hb_src_id,
                    title=f"HB {tag}",
                    instruction="Check v0",
                    conversation_id=f"conv-{tag}",
                )
                rec_key = item.heartbeat_item_id
                res_key, coord_key = _coordination_key_for(kind, rec_key, person_id)
                handle = item.heartbeat_item_id
                init_ver = heartbeat_item_version(item)

            else:
                rec_key = _record_key_for_kind(kind, person_id, idx)
                res_key, coord_key = _coordination_key_for(kind, rec_key, person_id)

            slots.append(
                _SeededPoolSlot(
                    kind=kind,
                    person_id=person_id,
                    slot=slot,
                    rec_key=rec_key,
                    res_key=res_key,
                    coord_key=coord_key,
                    store_handle=handle,
                    initial_version=init_ver,
                )
            )
        pool[kind] = slots
    return pool


def _read_real_store_version(stores: _RealStoreBundle, slot_info: _SeededPoolSlot) -> Any:
    """Read the current optimistic-concurrency version of a seeded pool record from its real store."""
    kind = slot_info.kind
    if kind is ChangeRecordKind.KNOWLEDGE_PAGE:
        page = stores.krepo.get_page(slot_info.store_handle)
        return (int(page.revision), page.title, page.body) if page is not None else (0, "", "")
    if kind is ChangeRecordKind.MEMORY_FACT:
        rows = stores.mrepo.list_usermem(canonical_user_id=slot_info.person_id)
        for row in rows:
            if int(row.memory_id) == int(slot_info.store_handle):
                return pinned_memory_record_digest_values(asdict(row))
        return ""
    if kind is ChangeRecordKind.SCHEDULE:
        sched = stores.sstore.get_scheduled_message(str(slot_info.store_handle))
        return sched.model_copy(deep=True) if sched is not None else None
    if kind is ChangeRecordKind.OBJECTIVE:
        obj = stores.orepo.get_objective(str(slot_info.store_handle), owner_agent_id="lead_bench")
        return objective_version(obj) if obj is not None else ""
    if kind is ChangeRecordKind.HEARTBEAT_ITEM:
        item = stores.hstore.get_item(str(slot_info.store_handle))
        return heartbeat_item_version(item) if item is not None else ""
    return None


def _classify_change_refusal(exc: ChangeRefused, kind: ChangeRecordKind) -> str:
    if exc.reason is ChangeRefusal.CHANGED_SINCE_READ:
        return "changed_since_read"
    if exc.reason is ChangeRefusal.CHANGE_CONFLICT:
        return "change_conflict"
    if exc.reason is ChangeRefusal.NEEDS_PERSON_DECISION:
        return "needs_person_decision"
    if exc.reason is ChangeRefusal.RECORD_BUSY:
        return "record_busy"
    raise RuntimeError(f"Unexpected ChangeRefusal reason for {kind.value}: {exc.reason!r}")


def _try_real_store_checked_write(
    stores: _RealStoreBundle,
    slot_info: _SeededPoolSlot,
    *,
    expected_version: Any,
    req_id: str,
    writer: ChangeWriter,
    fields: frozenset[str],
    tag: str,
    now: datetime,
) -> tuple[str, Any]:
    """Attempt one atomic real-store write carrying the worker's verified request writer (F1, C23).

    Each of the five structured stores runs optimistic version checking, live-claim checking,
    and change-ledger checking inside one transaction, rolling back on any refusal so a refused
    write never bumps the stored version. On any refusal (``changed_since_read``,
    ``change_conflict``, ``needs_person_decision``, or ``record_busy``), the worker re-reads the
    current stored snapshot (matching the ledger's "read the record again and save it" guidance)
    so later retries do not carry stale fields or trigger artificial cascade refusals.
    Returns ``(outcome, next_version)``.
    """
    kind = slot_info.kind

    if kind is ChangeRecordKind.KNOWLEDGE_PAGE:
        base_rev, last_title, last_body = expected_version
        actor = KnowledgeActor(
            team_id=TEAM_ID,
            kind=ActorKind.AGENT,
            actor_id="lead_bench",
            display_name="Lead",
            work_person_id=slot_info.person_id,
            work_id=req_id,
            request_id=req_id,
            conflict_checks=True,
        )
        next_title = f"Title {tag}" if "title" in fields else last_title
        next_body = f"body {tag}" if "body" in fields else last_body
        try:
            updated = stores.krepo.apply_page_change(
                PageChange(
                    key=slot_info.store_handle,
                    base_revision=int(base_rev),
                    draft=PageDraft(
                        title=next_title,
                        page_type=PageType.CONCEPT,
                        summary="s",
                        body=next_body,
                        tags=(),
                    ),
                    status=PageStatus.ACTIVE,
                    change_kind=ChangeKind.EDIT,
                    change_summary=f"edit {tag}",
                    actor=actor,
                    link_targets=(),
                    fingerprint=f"fp-{tag}",
                ),
                limits=None,
                now=now,
            )
            return "succeeded", (int(updated.revision), updated.title, updated.body)
        except KnowledgeError as exc:
            if exc.code in {CODE_CONFLICT, ChangeRefusal.CHANGED_SINCE_READ.value}:
                return "changed_since_read", _read_real_store_version(stores, slot_info)
            if exc.code == ChangeRefusal.CHANGE_CONFLICT.value:
                return "change_conflict", _read_real_store_version(stores, slot_info)
            if exc.code == ChangeRefusal.NEEDS_PERSON_DECISION.value:
                return "needs_person_decision", _read_real_store_version(stores, slot_info)
            if exc.code == ChangeRefusal.RECORD_BUSY.value:
                return "record_busy", _read_real_store_version(stores, slot_info)
            raise

    if kind is ChangeRecordKind.MEMORY_FACT:
        mem_writer = MemoryWriter(team_id=TEAM_ID, writer=writer)
        fact_text = f"fact {tag}" if "body" in fields else None
        tags = [f"tag-{tag}"] if "title" in fields else None
        try:
            res = stores.mrepo.replace_usermem(
                canonical_user_id=slot_info.person_id,
                memory_id=int(slot_info.store_handle),
                fact_text=fact_text,
                tags=tags,
                expected_record_digest=str(expected_version),
                writer=mem_writer,
            )
            new_ver = pinned_memory_record_digest_values(asdict(res.fact)) if res and res.fact else expected_version
            return "succeeded", new_ver
        except PinnedMemoryConflictError:
            return "changed_since_read", _read_real_store_version(stores, slot_info)
        except ChangeRefused as exc:
            outcome = _classify_change_refusal(exc, kind)
            return outcome, _read_real_store_version(stores, slot_info)

    if kind is ChangeRecordKind.SCHEDULE:
        base_sched: ScheduledMessage = expected_version
        candidate = base_sched.model_copy(deep=True)
        if "title" in fields:
            candidate.schedule_name = f"Sched {tag}"
        if "body" in fields:
            candidate.payload.problem_statement = f"Run {tag}"
        try:
            saved_sched = stores.sstore.update(
                candidate,
                base=base_sched,
                change_writer=ScheduleWriter(team_id=TEAM_ID, writer=writer),
            )
            return "succeeded", saved_sched.model_copy(deep=True)
        except ScheduleWriteConflict:
            return "changed_since_read", _read_real_store_version(stores, slot_info)
        except ChangeRefused as exc:
            outcome = _classify_change_refusal(exc, kind)
            return outcome, _read_real_store_version(stores, slot_info)

    if kind is ChangeRecordKind.OBJECTIVE:
        def _mutate(rec: ObjectiveRecord) -> bool:
            if "title" in fields:
                rec.title = f"Title {tag}"
            if "body" in fields:
                rec.desired_outcome = f"Outcome {tag}"
            return True

        try:
            updated_obj = stores.orepo.change_objective(
                str(slot_info.store_handle),
                owner_agent_id="lead_bench",
                change=_mutate,
                expected_version=str(expected_version),
                writer=ObjectiveWriter(team_id=TEAM_ID, writer=writer),
            )
            assert updated_obj is not None
            return "succeeded", objective_version(updated_obj)
        except ChangeRefused as exc:
            outcome = _classify_change_refusal(exc, kind)
            return outcome, _read_real_store_version(stores, slot_info)

    if kind is ChangeRecordKind.HEARTBEAT_ITEM:
        try:
            updated_item = stores.hstore.update_item(
                str(slot_info.store_handle),
                title=f"HB {tag}" if "title" in fields else None,
                instruction=f"Check {tag}" if "body" in fields else None,
                expected_version=str(expected_version),
                writer=HeartbeatWriter(team_id=TEAM_ID, writer=writer),
            )
            assert updated_item is not None
            return "succeeded", heartbeat_item_version(updated_item)
        except ChangeRefused as exc:
            outcome = _classify_change_refusal(exc, kind)
            return outcome, _read_real_store_version(stores, slot_info)

    raise RuntimeError(f"Unsupported structured store kind: {kind!r}")


def _run_seeded_random_conflict_workload(
    dialect: SqlDialect,
    settings: StorageSettings,
    connect_fn: Any,
    *,
    seed: int,
    ops_per_person: int = 36,
) -> tuple[list[KindConflictCounts], list[PersonConflictCounts]]:
    """Run a truly concurrent seeded workload across separate threads & connections (C10, C14, F1).

    Three concurrent request workers per person (6 threads total, each opening its own DB
    connection) contend on a shared 2-record pool per kind in the real stores. For the five
    structured stores, each worker executes its version check, live-claim check, and
    change-ledger check inside one atomic store transaction using its own verified request
    writer so refused writes roll back cleanly and never bump stored versions.
    """
    requests_per_person = 3
    ops_per_worker = max(4, ops_per_person // requests_per_person)
    now = datetime.now(timezone.utc)
    field_choices = (frozenset({"body"}), frozenset({"title"}), frozenset({"body", "title"}))

    # Pre-seed real store records and file-ledger baseline BEFORE opening concurrent requests
    # so every worker starts at the same clean baseline version and ledger position.
    stores = _open_real_store_bundle(settings)
    pools: dict[str, dict[ChangeRecordKind, list[_SeededPoolSlot]]] = {}
    req_ids_by_person: dict[str, list[str]] = {}
    with connect_fn() as conn:
        for p_idx, person_id in enumerate(PEOPLE):
            req_ids = [f"rnd_{person_id}_r{r}_{seed}" for r in range(requests_per_person)]
            req_ids_by_person[person_id] = req_ids
            pool = _seed_real_store_pool(stores, person_id=person_id, p_idx=p_idx, seed=seed, now=now)
            pools[person_id] = pool
            person_writer = ChangeWriter(ChangeWriterKind.PERSON, person_id=person_id)
            _begin_write(conn, dialect)
            for slot_info in pool[ChangeRecordKind.FILE]:
                ref = RecordRef(kind=ChangeRecordKind.FILE, key=slot_info.rec_key)
                create = PlannedChange(
                    record=ref,
                    change_type=ChangeType.CREATE,
                    label=f"rnd/{slot_info.rec_key}",
                    fields=frozenset({"body", "title"}),
                    planned={"body": "init", "title": "init"},
                    current_version="",
                    coordination_key=slot_info.coord_key,
                )
                check_change(conn, dialect, team_id=TEAM_ID, writer=person_writer, change=create, now=now)
                record_change(
                    conn, dialect, team_id=TEAM_ID, writer=person_writer, change=create, version="v1", now=now
                )
            for rid in req_ids:
                open_request(conn, dialect, team_id=TEAM_ID, request_id=rid, person_id=person_id, now=now)
            conn.commit()

    stats_lock = threading.Lock()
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
    created_claims_lock = threading.Lock()
    created_claim_ids: list[str] = []
    start_barrier = threading.Barrier(len(PEOPLE) * requests_per_person)

    def _run_request_worker(person_id: str, req_idx: int, req_id: str, worker_seed: int) -> None:
        rng = random.Random(worker_seed)
        writer = work_writer(request_id=req_id, person_id=person_id, checked=True)
        pool = pools[person_id]
        # Each concurrent request begins with its own read snapshot of every pool record's version.
        last_read_ver: dict[tuple[ChangeRecordKind, int], Any] = {
            (kind, s.slot): s.initial_version
            for kind, slots in pool.items()
            for s in slots
        }
        held_claims: dict[str, str] = {}  # res_key -> claim_id owned by this worker

        start_barrier.wait()
        with connect_fn() as conn:
            for step in range(ops_per_worker):
                kind = rng.choice(COVERED_RECORD_KINDS)
                slot_info = rng.choice(pool[kind])
                fields = rng.choice(field_choices)
                ref = RecordRef(kind=kind, key=slot_info.rec_key)

                # Occasionally toggle a live coordination claim owned by this request on its own connection.
                if rng.random() < 0.18:
                    _begin_write(conn, dialect)
                    try:
                        lock_team_coordination(conn, dialect, TEAM_ID)
                        if slot_info.res_key in held_claims:
                            old_cid = held_claims.pop(slot_info.res_key)
                            conn.execute(
                                f"UPDATE {WORK_CLAIMS_TABLE} SET state = {dialect.bind}, ended_at_utc = {dialect.bind} "
                                f"WHERE team_id = {dialect.bind} AND claim_id = {dialect.bind}",
                                ("released", now.isoformat(), TEAM_ID, old_cid),
                            )
                        else:
                            new_cid = f"rnd_cl_{person_id}_r{req_idx}_{step}_{rng.randint(10, 99)}"
                            insert_claim_tx(
                                conn,
                                dialect,
                                team_id=TEAM_ID,
                                claim_id=new_cid,
                                request_id=req_id,
                                root_task_id=req_id,
                                person_id=person_id,
                                agent_id="lead_bench",
                                task_id=f"t_{req_id}",
                                reason="concurrent workload claim",
                                resources=(slot_info.res_key,),
                                created_at=now,
                                ends_at=now + timedelta(minutes=15),
                            )
                            held_claims[slot_info.res_key] = new_cid
                            with created_claims_lock:
                                created_claim_ids.append(new_cid)
                        conn.commit()
                    except Exception:
                        conn.rollback()
                        LOGGER.warning(
                            "Claim toggle rolled back during concurrent workload. "
                            "event=benchmark_claim_toggle_error request_id=%s resource=%s",
                            req_id,
                            slot_info.res_key,
                            exc_info=True,
                        )

                # Structured stores run optimistic version check + live-claim check + change-ledger
                # check in one atomic transaction (F1). Files have no structured DB row and run
                # check_change + record_change directly on conn.
                if kind is not ChangeRecordKind.FILE:
                    ver_key = (kind, slot_info.slot)
                    outcome, updated_ver = _try_real_store_checked_write(
                        stores,
                        slot_info,
                        expected_version=last_read_ver[ver_key],
                        req_id=req_id,
                        writer=writer,
                        fields=fields,
                        tag=f"s{seed}-{person_id}-r{req_idx}-{step}",
                        now=now,
                    )
                    last_read_ver[ver_key] = updated_ver
                else:
                    outcome = "succeeded"
                    planned = PlannedChange(
                        record=ref,
                        change_type=ChangeType.CHANGE,
                        label=f"rnd/{slot_info.rec_key}",
                        fields=fields,
                        current={f: "prev" for f in fields},
                        planned={f: f"r{req_idx}_val_{step}" for f in fields},
                        current_version=f"v{step + 1}",
                        coordination_key=slot_info.coord_key,
                    )
                    _begin_write(conn, dialect)
                    try:
                        check_change(conn, dialect, team_id=TEAM_ID, writer=writer, change=planned, now=now)
                        record_change(
                            conn,
                            dialect,
                            team_id=TEAM_ID,
                            writer=writer,
                            change=planned,
                            version=f"v{step + 2}",
                            now=now,
                        )
                        conn.commit()
                    except ChangeRefused as exc:
                        if exc.review is not None:
                            save_review(conn, dialect, exc.review)
                        conn.commit()
                        outcome = _classify_change_refusal(exc, kind)

                with stats_lock:
                    kind_stats[kind]["attempts"] += 1
                    kind_stats[kind][outcome] += 1
                    person_stats[person_id]["attempts"] += 1
                    person_stats[person_id][outcome] += 1

    with ThreadPoolExecutor(max_workers=len(PEOPLE) * requests_per_person) as pool_exec:
        futures = []
        w_idx = 0
        for person_id in PEOPLE:
            for req_idx, req_id in enumerate(req_ids_by_person[person_id]):
                w_idx += 1
                futures.append(
                    pool_exec.submit(_run_request_worker, person_id, req_idx, req_id, seed * 97 + w_idx * 13)
                )
        for fut in futures:
            fut.result()

    # Release all workload claims so subsequent lock-contention probes start clean.
    if created_claim_ids:
        with connect_fn() as conn:
            _begin_write(conn, dialect)
            lock_team_coordination(conn, dialect, TEAM_ID)
            for cid in created_claim_ids:
                conn.execute(
                    f"UPDATE {WORK_CLAIMS_TABLE} SET state = {dialect.bind}, ended_at_utc = {dialect.bind} "
                    f"WHERE team_id = {dialect.bind} AND claim_id = {dialect.bind}",
                    ("released", now.isoformat(), TEAM_ID, cid),
                )
            conn.commit()

    by_kind = [
        KindConflictCounts(
            record_kind=k.value,
            attempts=kind_stats[k]["attempts"],
            succeeded=kind_stats[k]["succeeded"],
            change_conflict=kind_stats[k]["change_conflict"],
            needs_person_decision=kind_stats[k]["needs_person_decision"],
            changed_since_read=None if k is ChangeRecordKind.FILE else kind_stats[k]["changed_since_read"],
            record_busy=kind_stats[k]["record_busy"],
        )
        for k in COVERED_RECORD_KINDS
    ]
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
    """Measure concurrent multi-connection row-contending transaction/lock wait latencies (C11).

    For ``change_ledger``, all workers contend on 3 shared records (``ChangeType.CHANGE``
    across distinct requests) rather than disjoint keys, catching ``ChangeRefused``
    separately from database lock errors. For ``coordination_repository``, all workers
    contend on ``coordination_team_locks FOR UPDATE``.
    """
    shared_record_keys = [str(9000 + i) for i in range(3)]
    with connect_fn() as conn:
        _begin_write(conn, dialect)
        seed_req = f"lock_seed_{subsystem}"
        seed_writer = work_writer(request_id=seed_req, person_id="alice", checked=True)
        open_request(conn, dialect, team_id=TEAM_ID, request_id=seed_req, person_id="alice", now=BASE_NOW)
        for sk in shared_record_keys:
            ref = RecordRef(kind=ChangeRecordKind.MEMORY_FACT, key=sk)
            _rk, ckey = _coordination_key_for(ChangeRecordKind.MEMORY_FACT, sk, "alice")
            create = PlannedChange(
                record=ref,
                change_type=ChangeType.CREATE,
                label=f"lock_shared/{sk}",
                fields=frozenset({"fact_text"}),
                planned={"fact_text": "seed"},
                current_version="",
                coordination_key=ckey,
            )
            record_change(conn, dialect, team_id=TEAM_ID, writer=seed_writer, change=create, version="v0", now=BASE_NOW)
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
    succeeded = 0
    refused_conflict = 0
    deadlocks = 0
    lock_timeouts = 0
    other_errors = 0

    def _worker(worker_idx: int) -> tuple[list[float], int, int, int, int, int]:
        local_lat: list[float] = []
        s_cnt = 0
        c_cnt = 0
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
                        sk = shared_record_keys[(worker_idx + op) % len(shared_record_keys)]
                        ref = RecordRef(kind=ChangeRecordKind.MEMORY_FACT, key=sk)
                        _rk, ckey = _coordination_key_for(ChangeRecordKind.MEMORY_FACT, sk, "alice")
                        change = PlannedChange(
                            record=ref,
                            change_type=ChangeType.CHANGE,
                            label=f"lock_shared/{sk}",
                            fields=frozenset({"fact_text"}),
                            current={"fact_text": "prev"},
                            planned={"fact_text": f"w{worker_idx}_op{op}"},
                            current_version=f"v{op}",
                            coordination_key=ckey,
                        )
                        try:
                            check_change(conn, dialect, team_id=TEAM_ID, writer=writer, change=change, now=BASE_NOW)
                            record_change(
                                conn,
                                dialect,
                                team_id=TEAM_ID,
                                writer=writer,
                                change=change,
                                version=f"v{op + 1}",
                                now=BASE_NOW,
                            )
                            s_cnt += 1
                        except ChangeRefused as cre:
                            if cre.review is not None:
                                save_review(conn, dialect, cre.review)
                            c_cnt += 1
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
                            resources=(f"file:team/bench-{worker_idx}-{op}.txt",),
                            created_at=BASE_NOW,
                            ends_at=BASE_NOW + timedelta(minutes=10),
                        )
                        conn.execute(
                            f"UPDATE {WORK_CLAIMS_TABLE} SET state = {dialect.bind}, ended_at_utc = {dialect.bind} "
                            f"WHERE team_id = {dialect.bind} AND claim_id = {dialect.bind}",
                            ("released", BASE_NOW.isoformat(), TEAM_ID, claim_id),
                        )
                        s_cnt += 1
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
        return local_lat, s_cnt, c_cnt, d_cnt, t_cnt, o_cnt

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for local_lat, s_cnt, c_cnt, d_cnt, t_cnt, o_cnt in pool.map(_worker, range(workers)):
            latencies_ms.extend(local_lat)
            succeeded += s_cnt
            refused_conflict += c_cnt
            deadlocks += d_cnt
            lock_timeouts += t_cnt
            other_errors += o_cnt

    return LockContentionResult(
        backend=backend,
        subsystem=subsystem,
        workers=workers,
        ops_per_worker=ops_per_worker,
        total_ops=succeeded + refused_conflict + deadlocks + lock_timeouts + other_errors,
        succeeded=succeeded,
        refused_conflict=refused_conflict,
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
    turn_ms: float = 500.0,
    ops_per_person: int = 36,
    lock_workers: int = 4,
    lock_ops_per_worker: int = 12,
    ua_skills_audit_notes: Sequence[str] = (),
) -> BenchmarkReportData:
    """Run the full benchmark suite across execution lanes, steering queues, SQLite, and optional PG 19."""
    with tempfile.TemporaryDirectory(prefix="ua_phase4_bench_") as tmp_name:
        tmp_dir = Path(tmp_name)
        db_file = sqlite_path or (tmp_dir / "coordination_bench.db")

        async def _async_parts() -> tuple[list[LaneModeResult], SteeringQueueCheckResult]:
            lane_res = await benchmark_execution_lanes(tmp_dir, request_count=lane_requests, turn_ms=turn_ms)
            steer_res = await benchmark_steering_queue_isolation(tmp_dir, turn_ms=min(turn_ms, 20.0))
            return lane_res, steer_res

        lane_modes, steering_queue = asyncio.run(_async_parts())

        backends_to_run = ["sqlite"]
        if postgres_dsn:
            backends_to_run.append("postgres")

        backend_results: list[BackendStorageBenchmark] = []
        for backend in backends_to_run:
            with _backend_storage(
                backend, sqlite_path=db_file, postgres_dsn=postgres_dsn
            ) as (dialect, settings, connect_fn):
                matrix = _verify_refusal_paths(dialect, settings, connect_fn)
                by_kind, by_person = _run_seeded_random_conflict_workload(
                    dialect,
                    settings,
                    connect_fn,
                    seed=seed,
                    ops_per_person=ops_per_person,
                )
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
                        refusal_matrix=matrix,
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


def _yn(val: bool | None) -> str:
    if val is None:
        return "n/a"
    return "yes" if val else "no"


def render_markdown_report(data: BenchmarkReportData) -> str:
    """Render data-driven, plain-language benchmark report for owner decision (C10, C11, C13, C14)."""
    tail_warnings: list[str] = []
    total_deadlocks = 0
    total_lock_timeouts = 0
    total_other_errors = 0
    for backend in data.backends:
        for lock_res in (backend.ledger_lock_contention, backend.coordination_lock_contention):
            total_deadlocks += lock_res.deadlocks
            total_lock_timeouts += lock_res.lock_timeouts
            total_other_errors += lock_res.other_errors
            if lock_res.latency.p99_ms > LOCK_TAIL_WARN_MS:
                tail_warnings.append(
                    f"`{backend.backend}` / `{lock_res.subsystem}` p99 lock wait was "
                    f"{lock_res.latency.p99_ms:.1f} ms (max {lock_res.latency.max_ms:.1f} ms), "
                    f"above the {LOCK_TAIL_WARN_MS:.0f} ms tail threshold with {lock_res.workers} concurrent writers."
                )

    lane_turn_ms = data.lane_modes[0].turn_ms if data.lane_modes else 0.0
    lane_reqs = data.lane_modes[0].requests if data.lane_modes else 0

    lines: list[str] = [
        "# Phase 4 Step 9: Multi-Lead-Turn & Coordination Telemetry Report",
        "",
        f"- **Generated (UTC):** `{data.generated_at_utc}`",
        f"- **Seed:** `{data.seed}` (fixes each worker's operation order; thread interleaving and observed counts vary per run)",
        f"- **Backends measured:** {', '.join(b.backend for b in data.backends)}",
        "- **Protocol label status:** `1.0` (Decision 26 cutover complete; wire-defining sources locked in `data/schemas/message-contract/released.json`).",
        "",
        "## Executive Summary & Owner Decision Input",
        "",
        "- **Run concurrently defaults to ON (`MAX_PARALLEL_LANES = 4`):** New threads and sessions default to concurrent execution within the fixed four-lane limit (Web Chat threads can still turn the switch off individually; shell and Python writes remain outside change-ledger checks and see live-claims pre-checks only).",
        "- **Synthetic workload disclosure:** Conflict, stale-version (`changed_since_read`), `needs_person_decision`, and `record_busy` rates in Section 3B come from 6 concurrent request threads (3 per person on separate DB connections) contending over small shared pools (2 real records per kind per person). Every `changed_since_read` refusal is genuinely observed when another concurrent request modifies a shared record between read and write (zero injected coin flips). They characterize contention under synthetic load rather than live user traffic.",
    ]
    if tail_warnings:
        for warn in tail_warnings:
            lines.append(f"- **Lock-wait tail flag:** {warn}")
    else:
        lines.append(
            f"- **Lock-wait tail check:** All measured backends stayed at or below {LOCK_TAIL_WARN_MS:.0f} ms p99 lock wait "
            f"(observed {total_deadlocks} deadlocks, {total_lock_timeouts} lock timeouts, {total_other_errors} other errors)."
        )

    lines.extend(
        [
            "- **Applied owner decisions:** (1) `Run concurrently` defaults to ON for new threads/sessions while keeping `MAX_PARALLEL_LANES = 4` and serialized main-lane steering (shell and Python writes are not conflict-checked by the change ledger, so users turn the switch off for overlapping shell/Python work); (2) Protocol 1 cut over from `1.0-pre` to `1.0` (Decision 26).",
            "",
            f"## 1. Execution Lane Wait Times ({lane_reqs} requests, {lane_turn_ms:.0f} ms simulated turn)",
            "",
            "All requests are queued first and measured from one common scheduling start time (`turn_start - sched_start`), separating queue-admission scheduling wait from `add_task` setup time.",
            "",
            "| Mode | Concurrency | Requests | Turn (ms) | Total Elapsed (ms) | Wait p50 (ms) | Wait p95 (ms) | Wait max (ms) |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for mode in data.lane_modes:
        lines.append(
            f"| `{mode.mode}` | {mode.concurrency} | {mode.requests} | {mode.turn_ms:.1f} | "
            f"{mode.total_elapsed_ms:.3f} | {mode.wait_latency.p50_ms:.3f} | "
            f"{mode.wait_latency.p95_ms:.3f} | {mode.wait_latency.max_ms:.3f} |"
        )
    lines.extend(
        [
            "",
            "Per-request `TaskManager` bookkeeping cost (measured separately from scheduling wait):",
            "",
            "| Mode | `add_task` avg (ms) | `next_ready_task` avg (ms) | State updates avg (ms) | Total Bookkeeping / Req (ms) |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for mode in data.lane_modes:
        lines.append(
            f"| `{mode.mode}` | {mode.add_task_avg_ms:.3f} | {mode.next_ready_task_avg_ms:.3f} | "
            f"{mode.state_update_avg_ms:.3f} | {mode.per_request_bookkeeping_ms:.3f} |"
        )

    sq = data.steering_queue
    lines.extend(
        [
            "",
            "## 2. Steering-Turn Queuing Behavior",
            "",
            "| Scenario | Result | Observed Detail | Measured Wait (ms) |",
            "| --- | --- | --- | ---: |",
            f"| `Run concurrently` steered while `MAIN_LANE` holds unrelated turn | {'PASS' if sq.parallel_unrelated_ran_while_main_busy else 'FAIL'} | {'Ran on its own lane while MAIN_LANE stayed busy' if sq.parallel_unrelated_ran_while_main_busy else 'Did not overlap busy MAIN_LANE'} | {sq.parallel_unrelated_main_busy_wait_ms:.3f} |",
            f"| `Run concurrently` steered while its own lane is executing | {'PASS' if sq.parallel_waited_for_own_turn else 'FAIL'} | {'Waited for its own running turn to finish' if sq.parallel_waited_for_own_turn else 'Overlapped its own running turn'} | {sq.parallel_self_running_wait_ms:.3f} |",
            f"| Ordinary thread steered while another `MAIN_LANE` turn runs | {'PASS' if (sq.main_lane_stayed_serialized and sq.main_lane_promoted_next) else 'FAIL'} | {'Stayed serialized on MAIN_LANE and ran next at queue front' if (sq.main_lane_stayed_serialized and sq.main_lane_promoted_next) else 'Failed serialization or priority-front check'} | {sq.main_lane_steering_wait_ms:.3f} |",
            f"| 5th `Run concurrently` thread steered at `MAX_PARALLEL_LANES = 4` | {'PASS' if (sq.at_cap_respected_limit_4 and sq.at_cap_steering_ordered_first) else 'FAIL'} | {'Fixed 4-lane cap held; steered lane ordered first for freed slot' if (sq.at_cap_respected_limit_4 and sq.at_cap_steering_ordered_first) else 'Cap or priority ordering check failed'} | {sq.at_cap_steering_wait_ms:.3f} |",
        ]
    )

    for backend in data.backends:
        lines.extend(
            [
                "",
                f"## 3. Storage Contention & Refusal Telemetry ({backend.backend})",
                "",
                "### 3A. Refusal-Path Verification Matrix (Real Stores & Coordination-Key Builders)",
                "",
                "| Record Kind | `change_conflict` | `needs_person_decision` | `changed_since_read` (real store) | `record_busy` |",
                "| --- | :---: | :---: | :---: | :---: |",
            ]
        )
        for m in backend.refusal_matrix:
            lines.append(
                f"| `{m.record_kind}` | {_yn(m.change_conflict)} | {_yn(m.needs_person_decision)} | "
                f"{_yn(m.changed_since_read)} | {_yn(m.record_busy)} |"
            )

        lines.extend(
            [
                "",
                "### 3B. Concurrent Workload Rates by Record Kind",
                "",
                "_Each worker's operation order is fixed by the seed above; thread interleaving and refusal counts vary across runs and backends._",
                "",
                "| Record Kind | Attempts | Succeeded | `change_conflict` | `needs_person_decision` | `changed_since_read` | `record_busy` | Conflict Rate |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in backend.by_kind:
            conflict_rate = (row.change_conflict + row.needs_person_decision) / max(1, row.attempts)
            stale_str = "n/a" if row.changed_since_read is None else str(row.changed_since_read)
            lines.append(
                f"| `{row.record_kind}` | {row.attempts} | {row.succeeded} | "
                f"{row.change_conflict} | {row.needs_person_decision} | "
                f"{stale_str} | {row.record_busy} | {conflict_rate:.1%} |"
            )

        lines.extend(
            [
                "",
                "### 3C. Concurrent Workload by Person",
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
                f"### 3D. Concurrent Row-Contending Lock-Wait Latencies ({backend.backend})",
                "",
                "| Subsystem | Workers | Ops | Succeeded | Refused (Conflict) | Deadlocks | Lock Timeouts | Other Errors | p50 (ms) | p95 (ms) | p99 (ms) | max (ms) |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for lock_res in (backend.ledger_lock_contention, backend.coordination_lock_contention):
            lines.append(
                f"| `{lock_res.subsystem}` | {lock_res.workers} | {lock_res.total_ops} | "
                f"{lock_res.succeeded} | {lock_res.refused_conflict} | "
                f"{lock_res.deadlocks} | {lock_res.lock_timeouts} | {lock_res.other_errors} | "
                f"{lock_res.latency.p50_ms:.3f} | {lock_res.latency.p95_ms:.3f} | "
                f"{lock_res.latency.p99_ms:.3f} | {lock_res.latency.max_ms:.3f} |"
            )

    lines.extend(
        [
            "",
            "## 4. Protocol 1.0 Cutover Status",
            "",
            "- Protocol 1 is cut over to `protocol: 1.0` (Decision 26), with wire models regenerated under `custom_messages/wire/` and wire-defining contract sources locked in `data/schemas/message-contract/released.json`.",
            "- Under `1.0`, peers follow standard v1 minor compatibility (digest informational) while rejecting `1.0-pre` labels as `malformed` at `/protocol`.",
            "",
            "## 5. Read-Only Shared Skills Audit (`../ua-skills`)",
            "",
        ]
    )
    if data.ua_skills_audit_notes:
        for note in data.ua_skills_audit_notes:
            lines.append(f"- {note}")
    else:
        lines.append("- Read-only audit notes not supplied in this benchmark invocation.")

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
    parser.add_argument("--turn-ms", type=float, default=500.0, help="Simulated turn duration in milliseconds.")
    parser.add_argument("--ops-per-person", type=int, default=36, help="Random workload operations per person.")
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
        ops_per_person=args.ops_per_person,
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
