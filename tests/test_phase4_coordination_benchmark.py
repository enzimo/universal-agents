"""Deterministic tests for the Phase 4 coordination & multi-lead-turn telemetry benchmark (A1, C01, C05).

Verifies:
- Required --output CLI argument (no hardcoded host path in tracked code).
- Exact deterministic conflict, stale-version (changed_since_read), needs_person_decision,
  and record_busy counts across all 6 covered record kinds and 2 people on SQLite and real
  PostgreSQL 19 (via LIVE_TEST_POSTGRES_DSN using an isolated disposable schema).
- Zero deadlocks, zero lock timeouts, and zero unexpected errors under concurrent
  multi-connection ledger and coordination lock contention.
- Steering-turn queuing isolation on Run concurrently lanes, main-lane serialization with
  priority-front ordering, and priority ordering within the fixed MAX_PARALLEL_LANES=4 cap.
- Plain-language Markdown report structure with explicit synthetic-workload labeling.
- No flaky wall-clock latency or speedup threshold assertions.
"""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import pytest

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
def test_benchmark_deterministic_counts_locks_steering_and_report(
    tmp_path: Path,
    backend: str,
) -> None:
    """A1: benchmark produces exact deterministic conflict/stale/busy counts, zero lock errors,
    correct steering-queue isolation, and a complete plain-language Markdown report."""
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
        lock_workers=4,
        lock_ops_per_worker=6,
        ua_skills_audit_notes=["Read-only audit verified no tracked changes to ../ua-skills."],
    )

    # 1. Execution lane modes present and structurally complete (no wall-clock latency assertions).
    modes = {m.mode: m for m in data.lane_modes}
    assert set(modes) == {"serialized_main_lane", "concurrent_parallel_2", "concurrent_parallel_4"}
    for mode in modes.values():
        assert mode.requests == 6
        assert mode.wait_latency.samples == 6

    # 2. Per-request steering queue behavior (C01-aligned).
    sq = data.steering_queue
    assert sq.parallel_unrelated_ran_while_main_busy is True
    assert sq.parallel_waited_for_own_turn is True
    assert sq.main_lane_stayed_serialized is True
    assert sq.main_lane_promoted_next is True
    assert sq.at_cap_respected_limit_4 is True
    assert sq.at_cap_steering_ordered_first is True

    # 3. Storage backend deterministic counts and lock safety.
    backend_map = {b.backend: b for b in data.backends}
    assert backend in backend_map
    res = backend_map[backend]

    assert len(res.by_kind) == len(COVERED_RECORD_KINDS)
    for row in res.by_kind:
        # 2 people * 6 deterministic attempts per kind = 12 attempts:
        # 2 creates + 2 updates (4 succeeded), 2 stale, 2 change_conflict, 2 needs_person_decision, 2 record_busy.
        assert row.attempts == 12
        assert row.succeeded == 4
        assert row.changed_since_read == 2
        assert row.change_conflict == 2
        assert row.needs_person_decision == 2
        assert row.record_busy == 2

    assert len(res.by_person) == len(PEOPLE)
    for prow in res.by_person:
        # 6 kinds * 6 attempts per kind = 36 attempts per person.
        assert prow.attempts == 36
        assert prow.succeeded == 12
        assert prow.changed_since_read == 6
        assert prow.change_conflict == 6
        assert prow.needs_person_decision == 6
        assert prow.record_busy == 6

    for lock_res in (res.ledger_lock_contention, res.coordination_lock_contention):
        assert lock_res.total_ops == 24
        assert lock_res.deadlocks == 0
        assert lock_res.lock_timeouts == 0
        assert lock_res.other_errors == 0
        assert lock_res.latency.samples == 24

    # 4. Markdown report renders cleanly with explicit synthetic-workload disclosure and all sections.
    report_md = render_markdown_report(data)
    assert "Phase 4 Step 9: Multi-Lead-Turn & Coordination Telemetry Report" in report_md
    assert "Synthetic workload note" in report_md
    assert "`1.0-pre`" in report_md
    for kind in COVERED_RECORD_KINDS:
        assert f"`{kind.value}`" in report_md
    assert f"Concurrent Lock-Wait Latencies ({backend})" in report_md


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
            "--lock-workers",
            "2",
            "--lock-ops",
            "4",
        ]
    )
    assert exit_code == 0
    assert md_out.exists() and "Execution Lane Wait Times" in md_out.read_text(encoding="utf-8")
    assert json_out.exists() and '"change_ledger"' in json_out.read_text(encoding="utf-8")
