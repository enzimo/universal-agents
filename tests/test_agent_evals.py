"""Tests for the agent evaluation runner (schema, redaction, and comparison)."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from scripts.evals import (
    MODE_LIVE,
    MODE_REPLAY,
    OUTCOME_FAILED,
    OUTCOME_PASSED,
    SCHEMA_VERSION,
    VERDICT_IMPROVED,
    VERDICT_NO_DIFFERENCE,
    VERDICT_REGRESSED,
    EvalRunReport,
    SettingsSnapshot,
    TaskAttemptResult,
    baseline_spread,
    compare_reports,
    format_comparison_text,
    load_report,
    save_report,
)
from scripts.evals.compare import VERDICT_CHANGED_COMPLETION_FELL


def _make_settings(**overrides: Any) -> SettingsSnapshot:
    base: dict[str, Any] = {
        "model_provider": "openai",
        "model_id": "test-model-v1",
        "litellm_api_mode": "responses",
        "reasoning_effort": "medium",
        "disable_reasoning": False,
        "supports_image_input": True,
        "max_output_tokens": 1024,
        "default_agent_type": "CodeWritingAgent",
        "tool_presentation": "full_definitions",
        "authorization_enabled": False,
        "max_tool_calls": 12,
        "max_model_calls": 30,
    }
    base.update(overrides)
    return SettingsSnapshot(**base)


def _make_attempt(
    task_id: str,
    repeat_index: int,
    *,
    passed: bool = True,
    input_tokens: int = 1000,
    cached_tokens: int = 200,
    output_tokens: int = 150,
    model_calls: int = 2,
    tool_calls: int = 2,
    repeated_identical_calls: int = 0,
    seconds: float = 1.25,
    task_version: str = "1.0.0",
    agent_type: str = "CodeWritingAgent",
    failure_reasons: list[str] | None = None,
) -> TaskAttemptResult:
    return TaskAttemptResult(
        task_id=task_id,
        task_version=task_version,
        agent_type=agent_type,
        repeat_index=repeat_index,
        outcome=OUTCOME_PASSED if passed else OUTCOME_FAILED,
        passed=passed,
        failure_reasons=failure_reasons or ([] if passed else ["wrong answer"]),
        input_tokens=input_tokens,
        cached_tokens=cached_tokens,
        output_tokens=output_tokens,
        model_calls=model_calls,
        tool_calls=tool_calls,
        repeated_identical_calls=repeated_identical_calls,
        seconds=seconds,
    )


def _make_report(
    attempts: list[TaskAttemptResult],
    *,
    mode: str = MODE_LIVE,
    repeats: int = 3,
    git_commit: str = "abc123def456",
    git_dirty: bool | None = False,
    task_suite_version: str = "1.0.0",
    stopped_by_call_limit: bool = False,
    settings: SettingsSnapshot | None = None,
) -> EvalRunReport:
    selected = list(dict.fromkeys(item.task_id for item in attempts))
    return EvalRunReport(
        schema_version=SCHEMA_VERSION,
        mode=mode,
        git_commit=git_commit,
        git_dirty=git_dirty,
        task_suite_version=task_suite_version,
        repeats=repeats,
        selected_tasks=selected,
        stopped_by_call_limit=stopped_by_call_limit,
        settings=settings or _make_settings(),
        attempts=attempts,
    )


# -- Schema and redaction tests -----------------------------------------------------------------


def test_save_and_load_report_round_trip_and_redacts_secrets_and_personal_details(
    tmp_path: Path,
) -> None:
    planted_env_secret = "custom-eval-secret-token-998877"
    planted_api_key = "sk-evaltestsecret0123456789abcdef"
    planted_email = "alice@example.com"
    planted_phone = "+1-555-0199"
    planted_home = "/home/alice/private-notes/secret.txt"
    planted_url = "https://litellm.corp.example:8443/v1/chat/completions"

    report = _make_report(
        [
            _make_attempt(
                "read_large_file_slice",
                1,
                passed=False,
                failure_reasons=[
                    f"key={planted_api_key} custom={planted_env_secret}",
                    f"contact {planted_email} or {planted_phone} at {planted_home} via {planted_url}",
                ],
            )
        ],
        mode=MODE_REPLAY,
        repeats=1,
        git_dirty=True,
    )

    out_path = tmp_path / "results" / "run.json"
    save_report(report, out_path, extra_secrets=[planted_env_secret])

    raw_text = out_path.read_text(encoding="utf-8")
    for sensitive in (
        planted_env_secret,
        planted_api_key,
        planted_email,
        planted_phone,
        planted_home,
        "litellm.corp.example",
    ):
        assert sensitive not in raw_text

    loaded = load_report(out_path)
    assert loaded.schema_version == SCHEMA_VERSION
    assert loaded.git_dirty is True
    assert loaded.attempts[0].failure_reasons[0] == "key=[REDACTED] custom=[REDACTED]"
    assert "[REDACTED_EMAIL]" in loaded.attempts[0].failure_reasons[1]
    assert "[REDACTED_PHONE]" in loaded.attempts[0].failure_reasons[1]
    assert "[REDACTED_PATH]" in loaded.attempts[0].failure_reasons[1]
    assert "[REDACTED_URL]" in loaded.attempts[0].failure_reasons[1]


def test_settings_snapshot_forbids_endpoint_address_and_extra_fields() -> None:
    with pytest.raises(ValidationError):
        SettingsSnapshot(
            model_provider="litellm",
            model_id="gpt-4.1-mini",
            litellm_api_base="https://private-proxy.internal.example/v1",  # type: ignore[call-arg]
        )


def test_load_report_rejects_unsupported_schema_version(tmp_path: Path) -> None:
    bad_path = tmp_path / "bad.json"
    bad_path.write_text(json.dumps({"schema_version": 99}), encoding="utf-8")
    with pytest.raises(ValueError, match="schema_version"):
        load_report(bad_path)


# -- Comparison engine tests --------------------------------------------------------------------


def test_compare_requires_three_repeats_in_both_files_for_real_difference() -> None:
    baseline = _make_report(
        [_make_attempt("task_a", r, input_tokens=2000, output_tokens=500) for r in (1, 2, 3)],
        repeats=3,
    )
    candidate_two_repeats = _make_report(
        [_make_attempt("task_a", r, input_tokens=500, output_tokens=100) for r in (1, 2)],
        repeats=2,
    )
    comp = compare_reports(baseline, candidate_two_repeats)
    assert comp.tasks[0].metrics["total_tokens"].verdict == VERDICT_NO_DIFFERENCE
    assert "fewer than 3 repeats" in comp.tasks[0].metrics["total_tokens"].reason
    assert comp.overall is not None
    assert comp.overall.metrics["total_tokens"].verdict == VERDICT_NO_DIFFERENCE


def test_compare_respects_baseline_spread_and_non_overlapping_ranges() -> None:
    # Baseline spread is max(max_dev=100, stdev=100) = 100 around mean 1000 (range 900..1100).
    baseline = _make_report(
        [
            _make_attempt("task_a", 1, input_tokens=900, output_tokens=0),
            _make_attempt("task_a", 2, input_tokens=1000, output_tokens=0),
            _make_attempt("task_a", 3, input_tokens=1100, output_tokens=0),
        ]
    )
    # Candidate mean 850 is >100 below baseline mean, BUT noisy range (700..950) overlaps 900..1100.
    noisy_candidate = _make_report(
        [
            _make_attempt("task_a", 1, input_tokens=700, output_tokens=0),
            _make_attempt("task_a", 2, input_tokens=900, output_tokens=0),
            _make_attempt("task_a", 3, input_tokens=950, output_tokens=0),
        ]
    )
    noisy_comp = compare_reports(baseline, noisy_candidate)
    assert noisy_comp.tasks[0].metrics["total_tokens"].verdict == VERDICT_NO_DIFFERENCE
    assert "overlap" in noisy_comp.tasks[0].metrics["total_tokens"].reason

    # Clean saving: range 680..720 does not overlap 900..1100 and |delta|=300 > spread=100.
    clean_candidate = _make_report(
        [
            _make_attempt("task_a", 1, input_tokens=680, output_tokens=0),
            _make_attempt("task_a", 2, input_tokens=700, output_tokens=0),
            _make_attempt("task_a", 3, input_tokens=720, output_tokens=0),
        ]
    )
    clean_comp = compare_reports(baseline, clean_candidate)
    assert clean_comp.tasks[0].metrics["total_tokens"].verdict == VERDICT_IMPROVED
    assert baseline_spread([900.0, 1000.0, 1100.0]) == pytest.approx(100.0)


def test_compare_completion_requires_gap_larger_than_one_attempt_and_blocks_token_improvement() -> None:
    baseline = _make_report(
        [_make_attempt("task_a", r, passed=True, input_tokens=1000, output_tokens=0) for r in (1, 2, 3)]
    )
    # One failure (3/3 -> 2/3) with much lower tokens: completion is 'no difference shown',
    # and token reduction is NOT called 'improved' because completion fell.
    one_fail = _make_report(
        [
            _make_attempt("task_a", 1, passed=True, input_tokens=500, output_tokens=0),
            _make_attempt("task_a", 2, passed=True, input_tokens=510, output_tokens=0),
            _make_attempt("task_a", 3, passed=False, input_tokens=490, output_tokens=0),
        ]
    )
    comp_one = compare_reports(baseline, one_fail)
    assert comp_one.tasks[0].completion.counts_label == "3/3 to 2/3"
    assert comp_one.tasks[0].completion.verdict == VERDICT_NO_DIFFERENCE
    assert comp_one.tasks[0].metrics["total_tokens"].verdict == VERDICT_CHANGED_COMPLETION_FELL
    text = format_comparison_text(comp_one)
    assert "3/3 to 2/3" in text

    # Two failures (3/3 -> 1/3): gap is 2 attempts (>1) and outside spread -> regressed.
    two_fail = _make_report(
        [
            _make_attempt("task_a", 1, passed=True, input_tokens=1000, output_tokens=0),
            _make_attempt("task_a", 2, passed=False, input_tokens=1000, output_tokens=0),
            _make_attempt("task_a", 3, passed=False, input_tokens=1000, output_tokens=0),
        ]
    )
    comp_two = compare_reports(baseline, two_fail)
    assert comp_two.tasks[0].completion.counts_label == "3/3 to 1/3"
    assert comp_two.tasks[0].completion.verdict == VERDICT_REGRESSED


def test_compare_overall_uses_repeat_totals_over_mixed_task_sizes_and_excludes_unmatched() -> None:
    # 6 tasks spanning two orders of magnitude (200 tokens to 50,000 tokens),
    # with ~3% run noise and a true 30% token saving on every matched task.
    sizes = {
        "tiny": 200,
        "small": 800,
        "medium": 3_000,
        "large": 12_000,
        "xlarge": 30_000,
        "huge": 50_000,
    }
    noise = (0.98, 1.00, 1.02)
    base_attempts: list[TaskAttemptResult] = []
    cand_attempts: list[TaskAttemptResult] = []
    for task_id, base_tok in sizes.items():
        for idx, mult in enumerate(noise, start=1):
            base_attempts.append(
                _make_attempt(task_id, idx, input_tokens=int(base_tok * mult), output_tokens=0)
            )
            cand_attempts.append(
                _make_attempt(
                    task_id, idx, input_tokens=int(base_tok * 0.70 * mult), output_tokens=0
                )
            )

    # Add one unmatched task on each side; overall must exclude them and warn.
    for idx in (1, 2, 3):
        base_attempts.append(_make_attempt("only_base", idx, input_tokens=99_000, output_tokens=0))
        cand_attempts.append(_make_attempt("only_cand", idx, input_tokens=100, output_tokens=0))

    comp = compare_reports(_make_report(base_attempts), _make_report(cand_attempts))
    assert comp.only_in_baseline == ["only_base"]
    assert comp.only_in_candidate == ["only_cand"]
    assert any("only in baseline" in w for w in comp.warnings)
    assert any("only in candidate" in w for w in comp.warnings)
    assert comp.overall is not None
    # Repeat totals sum to ~96,000 baseline vs ~67,200 candidate (delta ~ -28,800, spread ~ 1,920).
    overall_tokens = comp.overall.metrics["total_tokens"]
    assert overall_tokens.verdict == VERDICT_IMPROVED
    assert overall_tokens.baseline_spread < 3_000


def test_compare_warns_on_mismatched_settings_model_versions_and_dirty_checkout() -> None:
    baseline = _make_report(
        [_make_attempt("task_a", r, task_version="1.0.0", agent_type="CodeWritingAgent") for r in (1, 2, 3)],
        mode=MODE_LIVE,
        git_dirty=True,
        task_suite_version="1.0.0",
        settings=_make_settings(model_id="model-a", tool_presentation="full_definitions"),
    )
    candidate = _make_report(
        [_make_attempt("task_a", r, task_version="1.1.0", agent_type="TeamArchitect") for r in (1, 2, 3)],
        mode=MODE_REPLAY,
        git_dirty=False,
        task_suite_version="1.1.0",
        stopped_by_call_limit=True,
        settings=_make_settings(model_id="model-b", tool_presentation="index"),
    )
    comp = compare_reports(baseline, candidate)
    joined = "\n".join(comp.warnings)
    assert "Run modes differ" in joined
    assert "Models differ" in joined
    assert "tool_presentation" in joined
    assert "Task suite versions differ" in joined
    assert "version differs" in joined
    assert "agent_type differs" in joined
    assert "Uncommitted changes" in joined
    assert "model-call limit" in joined


def test_compare_seeded_null_distribution_rarely_flags_identical_versions() -> None:
    rng = random.Random(20270101)
    trials = 200
    flagged_at_3 = 0
    flagged_at_5 = 0

    for _ in range(trials):
        b3 = [_make_attempt("t", r, input_tokens=max(1, int(rng.gauss(1000, 50))), output_tokens=0) for r in range(1, 4)]
        c3 = [_make_attempt("t", r, input_tokens=max(1, int(rng.gauss(1000, 50))), output_tokens=0) for r in range(1, 4)]
        if compare_reports(_make_report(b3, repeats=3), _make_report(c3, repeats=3)).tasks[0].metrics["total_tokens"].verdict != VERDICT_NO_DIFFERENCE:
            flagged_at_3 += 1

        b5 = [_make_attempt("t", r, input_tokens=max(1, int(rng.gauss(1000, 50))), output_tokens=0) for r in range(1, 6)]
        c5 = [_make_attempt("t", r, input_tokens=max(1, int(rng.gauss(1000, 50))), output_tokens=0) for r in range(1, 6)]
        if compare_reports(_make_report(b5, repeats=5), _make_report(c5, repeats=5)).tasks[0].metrics["total_tokens"].verdict != VERDICT_NO_DIFFERENCE:
            flagged_at_5 += 1

    # At n=3 non-overlapping range probability is <=10% (exact 2/20 = 10%, well below 31%).
    assert flagged_at_3 / trials <= 0.14
    # At n=5 non-overlapping range probability is <=0.8% (2/252).
    assert flagged_at_5 / trials <= 0.03
