"""Deterministic tests for the Phase 4 coordination & multi-lead-turn telemetry benchmark (A1, C01, C05, C10, C11).

Verifies:
- Required --output CLI argument (no hardcoded host path in tracked code).
- Real store stale-version refusal checks (KnowledgeRepository, PinnedMemoryRepository,
  ScheduleStore, ObjectiveRepository, HeartbeatStore; n/a for file) and real store
  coordination-key builders on SQLite and real PostgreSQL 19 (LIVE_TEST_POSTGRES_DSN).
- Seeded random concurrent workload totals add up cleanly, stale-version counts are
  measured from real stores (n/a for file), and different seeds produce different
  per-kind distributions.
- Real TaskManager + start_parallel_lanes execution-lane modes (serialized_main_lane
  and concurrent_parallel_4 only; no synthetic 2-lane mode) and steering-queue behavior.
- Row-contending change_ledger and coordination_repository lock probes produce zero
  deadlocks, zero lock timeouts, and zero unexpected errors.
- Data-driven Markdown report flags lock-wait p99 tails > 250 ms and reflects actual
  boolean outcomes without flaky wall-clock latency assertions.
"""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import pytest

from custom_messages.enums import ChangeRecordKind
from scripts.benchmark_phase4_coordination import (
    COVERED_RECORD_KINDS,
    PEOPLE,
    main as benchmark_main,
    render_markdown_report,
    run_benchmark,
)


def test_benchmark_cli_requires_output_argument() -> None:
    """C05: benchmark script must require --output and never default to a host path."""
    proc = subprocess.run(
        [sys.executable, "scripts/benchmark_phase4_coordination.py"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    assert "--output" in proc.stderr


@pytest.mark.parametrize(
    "backend",
    [
        "sqlite",
        pytest.param("postgres", marks=[pytest.mark.live, pytest.mark.postgres, pytest.mark.integration]),
    ],
)
def test_benchmark_real_store_checks_random_workload_locks_and_report(
    tmp_path: Path,
    backend: str,
) -> None:
    """A1/C10/C11: benchmark exercises real store stale-version checks, seeded random conflict
    rates, real lane admission, row-contending lock probes, and data-driven report rendering."""
    postgres_dsn: str | None = None
    if backend == "postgres":
        postgres_dsn = os.environ.get("LIVE_TEST_POSTGRES_DSN")
        if not postgres_dsn:
            pytest.skip("LIVE_TEST_POSTGRES_DSN is required for real PostgreSQL benchmark tests")

    data = run_benchmark(
        sqlite_path=tmp_path / f"bench_{backend}.db",
        postgres_dsn=postgres_dsn,
        seed=20261208,
        lane_requests=6,
        turn_ms=4.0,
        ops_per_person=30,
        lock_workers=4,
        lock_ops_per_worker=6,
        ua_skills_audit_notes=["Read-only audit verified no tracked changes to ../ua-skills."],
    )

    # 1. Real product execution lane modes only (serialized_main_lane and concurrent_parallel_4),
    # with common post-enqueue scheduling start and separate per-request bookkeeping metrics (C13).
    modes = {m.mode: m for m in data.lane_modes}
    assert set(modes) == {"serialized_main_lane", "concurrent_parallel_4"}
    for mode in modes.values():
        assert mode.requests == 6
        assert mode.turn_ms == 4.0
        assert mode.wait_latency.samples == 6
        assert mode.add_task_avg_ms > 0.0
        assert mode.per_request_bookkeeping_ms > 0.0

    # 2. Per-request steering queue behavior (C01-aligned).
    sq = data.steering_queue
    assert sq.parallel_unrelated_ran_while_main_busy is True
    assert sq.parallel_waited_for_own_turn is True
    assert sq.main_lane_stayed_serialized is True
    assert sq.main_lane_promoted_next is True
    assert sq.at_cap_respected_limit_4 is True
    assert sq.at_cap_steering_ordered_first is True

    # 3. Refusal-path verification matrix (real store stale checks; file -> n/a).
    backend_map = {b.backend: b for b in data.backends}
    assert backend in backend_map
    res = backend_map[backend]

    assert len(res.refusal_matrix) == len(COVERED_RECORD_KINDS)
    for m in res.refusal_matrix:
        assert m.change_conflict is True
        assert m.needs_person_decision is True
        assert m.record_busy is True
        if m.record_kind == ChangeRecordKind.FILE.value:
            assert m.changed_since_read is None
        else:
            assert m.changed_since_read is True

    # 4. Seeded random workload totals add up cleanly across kinds and people.
    assert len(res.by_kind) == len(COVERED_RECORD_KINDS)
    total_kind_attempts = 0
    for row in res.by_kind:
        total_kind_attempts += row.attempts
        stale_val = 0 if row.changed_since_read is None else row.changed_since_read
        if row.record_kind == ChangeRecordKind.FILE.value:
            assert row.changed_since_read is None
        assert (
            row.succeeded
            + row.change_conflict
            + row.needs_person_decision
            + stale_val
            + row.record_busy
            == row.attempts
        )
        # F1: A refused write rolls back atomically and never bumps stored versions, so
        # changed_since_read must be zero whenever no write succeeded for that kind.
        if row.succeeded == 0:
            assert stale_val == 0, f"{row.record_kind} had {stale_val} changed_since_read with 0 succeeded"
    assert total_kind_attempts == 60  # 2 people * 30 ops_per_person
    # C14: Real concurrent store updates across separate connections produce genuinely observed
    # stale-version refusals (zero coin-flip injection).
    total_stale = sum(r.changed_since_read for r in res.by_kind if r.changed_since_read is not None)
    assert total_stale > 0

    assert len(res.by_person) == len(PEOPLE)
    for prow in res.by_person:
        assert prow.attempts == 30
        assert (
            prow.succeeded
            + prow.change_conflict
            + prow.needs_person_decision
            + prow.changed_since_read
            + prow.record_busy
            == prow.attempts
        )

    # 5. Row-contending lock probes complete with zero deadlocks, lock timeouts, or errors.
    for lock_res in (res.ledger_lock_contention, res.coordination_lock_contention):
        assert lock_res.total_ops == 24
        assert lock_res.succeeded + lock_res.refused_conflict == 24
        assert lock_res.deadlocks == 0
        assert lock_res.lock_timeouts == 0
        assert lock_res.other_errors == 0
        assert lock_res.latency.samples == 24
    # Shared-record change_ledger contention exercises real conflicts under concurrent writers.
    assert res.ledger_lock_contention.refused_conflict > 0

    # 6. Markdown report renders cleanly with real-store matrix, n/a for file, and data-driven summary.
    report_md = render_markdown_report(data)
    assert "Phase 4 Step 9: Multi-Lead-Turn & Coordination Telemetry Report" in report_md
    assert "Synthetic workload disclosure" in report_md
    assert "Refusal-Path Verification Matrix" in report_md
    assert "| `file` | yes | yes | n/a | yes |" in report_md
    assert "`1.0`" in report_md
    assert "Run concurrently defaults to ON" in report_md
    assert "Per-request `TaskManager` bookkeeping cost" in report_md
    assert "6 concurrent request threads" in report_md
    assert f"Concurrent Row-Contending Lock-Wait Latencies ({backend})" in report_md


def test_benchmark_seed_drives_distinct_per_kind_distributions(tmp_path: Path) -> None:
    """C10: changing the seed genuinely changes the random per-kind workload distribution."""
    run_a = run_benchmark(
        sqlite_path=tmp_path / "seed_a.db",
        seed=101,
        lane_requests=4,
        turn_ms=3.0,
        ops_per_person=24,
        lock_workers=2,
        lock_ops_per_worker=4,
    )
    run_b = run_benchmark(
        sqlite_path=tmp_path / "seed_b.db",
        seed=202,
        lane_requests=4,
        turn_ms=3.0,
        ops_per_person=24,
        lock_workers=2,
        lock_ops_per_worker=4,
    )
    attempts_a = tuple(r.attempts for r in run_a.backends[0].by_kind)
    attempts_b = tuple(r.attempts for r in run_b.backends[0].by_kind)
    assert attempts_a != attempts_b


def test_benchmark_cli_writes_markdown_and_json_to_tmp_path(tmp_path: Path) -> None:
    """CLI writes both Markdown report and JSON telemetry to caller-specified paths."""
    md_out = tmp_path / "report.md"
    json_out = tmp_path / "telemetry.json"
    exit_code = benchmark_main(
        [
            "--output",
            str(md_out),
            "--json-output",
            str(json_out),
            "--sqlite-path",
            str(tmp_path / "cli.db"),
            "--lane-requests",
            "4",
            "--turn-ms",
            "3.0",
            "--ops-per-person",
            "18",
            "--lock-workers",
            "2",
            "--lock-ops",
            "4",
        ]
    )
    assert exit_code == 0
    assert md_out.exists() and "Execution Lane Wait Times" in md_out.read_text(encoding="utf-8")
    assert json_out.exists() and '"refusal_matrix"' in json_out.read_text(encoding="utf-8")


def test_benchmark_knowledge_page_claim_key_matches_store_and_refused_write_keeps_version(tmp_path: Path) -> None:
    """F1/F2: knowledge_page res_key matches _page_coordination_key so record_busy is reachable,
    and refused writes roll back cleanly without bumping the stored version."""
    from datetime import datetime, timedelta, timezone

    from scripts.benchmark_phase4_coordination import (
        TEAM_ID,
        _open_real_store_bundle,
        _read_real_store_version,
        _seed_real_store_pool,
        _try_real_store_checked_write,
    )
    from storage.change_ledger_schema import ensure_ledger_tables
    from storage.change_ledger import open_request, work_writer
    from storage.config import resolve_storage_settings
    from storage.coordination_repository import ensure_coordination_tables, insert_claim_tx
    from storage.sql_dialect import SQLITE
    from storage.sqlite_connection import connect_sqlite

    db_path = tmp_path / "f1_f2.db"
    settings = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(db_path)}})
    now = datetime.now(timezone.utc)
    with connect_sqlite(str(db_path)) as conn:
        ensure_ledger_tables(conn, SQLITE)
        ensure_coordination_tables(conn, SQLITE)
        conn.commit()

    stores = _open_real_store_bundle(settings)
    pool = _seed_real_store_pool(stores, person_id="alice", p_idx=0, seed=101, now=now)
    kp_slot = pool[ChangeRecordKind.KNOWLEDGE_PAGE][0]
    mf_slot = pool[ChangeRecordKind.MEMORY_FACT][0]

    # F2: res_key must match coord_key[0] (no duplicate person_id segment).
    assert kp_slot.coord_key is not None
    assert kp_slot.res_key == kp_slot.coord_key[0]

    with connect_sqlite(str(db_path)) as conn:
        open_request(conn, SQLITE, team_id=TEAM_ID, request_id="req_holder", person_id="alice", now=now)
        open_request(conn, SQLITE, team_id=TEAM_ID, request_id="req_other", person_id="alice", now=now)
        for slot in (kp_slot, mf_slot):
            insert_claim_tx(
                conn,
                SQLITE,
                team_id=TEAM_ID,
                claim_id=f"cl_{slot.kind.value}",
                request_id="req_holder",
                root_task_id="req_holder",
                person_id="alice",
                agent_id="lead_bench",
                task_id="t_holder",
                reason="hold record",
                resources=(slot.res_key,),
                created_at=now,
                ends_at=now + timedelta(minutes=15),
            )
        conn.commit()

    other_writer = work_writer(request_id="req_other", person_id="alice", checked=True)
    for slot in (kp_slot, mf_slot):
        before_ver = _read_real_store_version(stores, slot)
        outcome, next_ver = _try_real_store_checked_write(
            stores,
            slot,
            expected_version=before_ver,
            req_id="req_other",
            writer=other_writer,
            fields=frozenset({"body"}),
            tag="blocked",
            now=now,
        )
        assert outcome == "record_busy", f"{slot.kind.value} expected record_busy, got {outcome}"
        assert next_ver == before_ver
        # F1: Refused write rolled back atomically so underlying store version did NOT change.
        assert _read_real_store_version(stores, slot) == before_ver


def test_benchmark_c23_refusal_refreshes_snapshot_and_stored_versions_match_succeeded(tmp_path: Path) -> None:
    """C23/F1: (1) a non-overlapping retry after change_conflict on knowledge_page uses the refreshed
    snapshot and succeeds without reverting the other writer's field; (2) across the full concurrent
    workload, stored page revision deltas and memory replace event counts equal reported succeeded counts."""
    from datetime import datetime, timezone
    from functools import partial

    from scripts.benchmark_phase4_coordination import (
        TEAM_ID,
        _open_real_store_bundle,
        _read_real_store_version,
        _run_seeded_random_conflict_workload,
        _seed_real_store_pool,
        _try_real_store_checked_write,
    )
    from storage.change_ledger_schema import ensure_ledger_tables
    from storage.change_ledger import open_request, work_writer
    from storage.config import resolve_storage_settings
    from storage.coordination_repository import ensure_coordination_tables
    from storage.sql_dialect import SQLITE
    from storage.sqlite_connection import connect_sqlite

    # 1. Non-overlapping retry after change_conflict refreshes snapshot and succeeds cleanly.
    db_retry = tmp_path / "c23_retry.db"
    settings_retry = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(db_retry)}})
    now = datetime.now(timezone.utc)
    with connect_sqlite(str(db_retry)) as conn:
        ensure_ledger_tables(conn, SQLITE)
        ensure_coordination_tables(conn, SQLITE)
        conn.commit()
    stores = _open_real_store_bundle(settings_retry)
    pool = _seed_real_store_pool(stores, person_id="alice", p_idx=0, seed=202, now=now)
    kp_slot = pool[ChangeRecordKind.KNOWLEDGE_PAGE][0]
    with connect_sqlite(str(db_retry)) as conn:
        open_request(conn, SQLITE, team_id=TEAM_ID, request_id="req_r1", person_id="alice", now=now)
        open_request(conn, SQLITE, team_id=TEAM_ID, request_id="req_r2", person_id="alice", now=now)
        conn.commit()

    w1 = work_writer(request_id="req_r1", person_id="alice", checked=True)
    w2 = work_writer(request_id="req_r2", person_id="alice", checked=True)
    init_ver = _read_real_store_version(stores, kp_slot)

    out1, ver1 = _try_real_store_checked_write(
        stores, kp_slot, expected_version=init_ver, req_id="req_r1", writer=w1,
        fields=frozenset({"title"}), tag="r1", now=now,
    )
    assert out1 == "succeeded" and ver1[0] == 2

    # r2 tries to edit body using its pre-r1 snapshot -> refused with change_conflict, returns refreshed ver1.
    out2a, ver2a = _try_real_store_checked_write(
        stores, kp_slot, expected_version=init_ver, req_id="req_r2", writer=w2,
        fields=frozenset({"body"}), tag="r2a", now=now,
    )
    assert out2a == "change_conflict"
    assert ver2a == ver1  # C23: refreshed to r1's committed revision + title

    # r2 retries non-overlapping body edit using refreshed ver2a -> succeeds without reverting r1's title.
    out2b, ver2b = _try_real_store_checked_write(
        stores, kp_slot, expected_version=ver2a, req_id="req_r2", writer=w2,
        fields=frozenset({"body"}), tag="r2b", now=now,
    )
    assert out2b == "succeeded"
    assert ver2b == (3, "Title r1", "body r2b")

    # 2. Direct F1 proof across the full concurrent workload: stored version deltas == succeeded counts.
    db_wl = tmp_path / "c23_workload.db"
    settings_wl = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(db_wl)}})
    with connect_sqlite(str(db_wl)) as conn:
        ensure_ledger_tables(conn, SQLITE)
        ensure_coordination_tables(conn, SQLITE)
        conn.commit()
    by_kind, _by_person = _run_seeded_random_conflict_workload(
        SQLITE,
        settings_wl,
        partial(connect_sqlite, str(db_wl)),
        seed=20261208,
        ops_per_person=36,
    )
    counts = {row.record_kind: row for row in by_kind}
    with connect_sqlite(str(db_wl)) as conn:
        kp_delta = conn.execute(
            "SELECT COALESCE(SUM(revision - 1), 0) FROM knowledge_pages WHERE team_id = ?",
            (TEAM_ID,),
        ).fetchone()[0]
        mf_replaces = conn.execute(
            "SELECT COUNT(*) FROM pinned_memory_fact_events WHERE event_type = 'replace'"
        ).fetchone()[0]
    assert int(kp_delta) == counts[ChangeRecordKind.KNOWLEDGE_PAGE.value].succeeded
    assert int(mf_replaces) == counts[ChangeRecordKind.MEMORY_FACT.value].succeeded
