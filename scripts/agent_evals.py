#!/usr/bin/env python3
"""Command-line runner for offline replay, opt-in live runs, and spread-aware comparison."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import asdict
import json
import logging
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import TextIO

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from runtime_settings.tool_presentation_contract import DEFAULT_TOOL_PRESENTATION
from scripts.evals import compare, harness, schema, tasks as eval_tasks
from ua_kernel.instance_layout import InstanceLayout


def _prepare_operator_script_process() -> None:
    from runtime_wiring import wire_operator_script_ports

    wire_operator_script_ports()


def _parse_task_ids(raw_values: Sequence[str] | None) -> list[str] | None:
    if raw_values is None:
        return None
    parsed = [p.strip() for raw in raw_values for p in raw.split(",") if p.strip()]
    if not parsed:
        raise ValueError("--tasks was given but named no task IDs.")
    return parsed


def _require_positive(value: int, name: str) -> int:
    if value < 1:
        raise ValueError(f"{name} must be >= 1 (got {value}).")
    return value


def _validate_out_path(out_path: str | Path | None, *, required: bool = False, overwrite: bool = False) -> Path | None:
    if out_path is None or not str(out_path).strip():
        if required:
            raise ValueError("Live mode requires a non-empty --out file path.")
        return None
    target = Path(out_path)
    if target.exists():
        if target.is_dir():
            raise IsADirectoryError(f"--out path is a directory, not a file: {target}")
        if not overwrite:
            raise FileExistsError(
                f"Refusing to overwrite existing report file: {target}. Pass --overwrite or choose a new --out path."
            )
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, probe = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".probe", dir=str(target.parent))
    os.close(fd)
    Path(probe).unlink(missing_ok=True)
    return target


def _budget_exhausted(budget: harness.CallBudget | None) -> bool:
    return budget is not None and (
        budget.exceeded or (budget.max_model_calls is not None and budget.model_calls >= budget.max_model_calls)
    )


def _run_suite(
    selected: Sequence[eval_tasks.EvalTask], *, mode: str, repeats: int, settings: schema.SettingsSnapshot,
    out_path: Path | None = None, live_spec: harness.LiveModelSpec | None = None,
    live_env: Mapping[str, str] | None = None, shared_budget: harness.CallBudget | None = None,
    extra_secrets: Sequence[str] = (), allow_signal_gap: bool = False, signal_gap_accepted: bool = False,
) -> schema.EvalRunReport:
    git_commit, git_dirty = schema.detect_git_state(ignore_paths=(out_path,) if out_path is not None else ())
    attempts: list[schema.TaskAttemptResult] = []
    stopped_by_limit = False

    def _build_report() -> schema.EvalRunReport:
        return schema.EvalRunReport(
            schema_version=schema.SCHEMA_VERSION, mode=mode, git_commit=git_commit, git_dirty=git_dirty,
            task_suite_version=schema.TASK_SUITE_VERSION, repeats=repeats,
            selected_tasks=[task.task_id for task in selected], stopped_by_call_limit=stopped_by_limit,
            signal_gap_accepted=signal_gap_accepted, settings=settings, attempts=attempts,
        )

    for repeat_index in range(1, repeats + 1):
        for task in selected:
            if _budget_exhausted(shared_budget):
                stopped_by_limit = True
                break
            run_id = f"eval_{task.task_id}_r{repeat_index}"
            attempt_started = time.perf_counter()
            try:
                with tempfile.TemporaryDirectory(prefix="ua-eval-", ignore_cleanup_errors=True) as tmp_dir:
                    layout = InstanceLayout.at(Path(tmp_dir))
                    setup = task.setup(layout, run_id)
                    outcome = harness.run_agent_turn(
                        layout=layout, agent_type=task.agent_type,
                        model=None if live_spec is not None else task.build_replay_model(layout, run_id),
                        live_spec=live_spec, live_env=live_env,
                        budget=shared_budget or harness.CallBudget(max_model_calls=task.suggested_max_model_calls),
                        prompt=task.prompt, task_id=run_id, max_tool_calls=task.max_tool_calls,
                        supports_image_input=(
                            live_spec.supports_image_input if live_spec is not None else task.supports_image_input
                        ),
                        seed_agent=setup.seed_agent, recover_agent=setup.recover_agent, attachments=setup.attachments,
                        allow_signal_gap=allow_signal_gap,
                    )
                    final_outcome, reasons = eval_tasks.score_task_safe(task, outcome, layout, run_id)
                attempt = schema.TaskAttemptResult(
                    task_id=task.task_id, task_version=task.version, agent_type=task.agent_type,
                    repeat_index=repeat_index, outcome=final_outcome, passed=(final_outcome == schema.OUTCOME_PASSED),
                    failure_reasons=reasons, input_tokens=outcome.input_tokens, cached_tokens=outcome.cached_tokens,
                    output_tokens=outcome.output_tokens, model_calls=outcome.model_calls,
                    failed_model_calls=outcome.failed_model_calls,
                    failed_model_call_tokens=outcome.failed_model_call_tokens,
                    tool_calls=len(outcome.tool_calls),
                    repeated_identical_calls=outcome.repeated_identical_calls, seconds=outcome.seconds,
                )
            except Exception as exc:  # noqa: BLE001 - one task failure must not abort the remaining suite
                attempt = schema.TaskAttemptResult(
                    task_id=task.task_id, task_version=task.version, agent_type=task.agent_type,
                    repeat_index=repeat_index, outcome=schema.OUTCOME_ERROR, passed=False,
                    failure_reasons=[schema.format_exception_failure_reason(exc, label="setup_error")],
                    seconds=time.perf_counter() - attempt_started,
                )
            attempts.append(attempt)
            if shared_budget is not None and shared_budget.exceeded:
                stopped_by_limit = True
            if out_path is not None:
                schema.save_report(_build_report(), out_path, extra_secrets=extra_secrets)
            if stopped_by_limit:
                break
        if stopped_by_limit:
            break

    report = _build_report()
    if out_path is not None and (not attempts or stopped_by_limit):
        schema.save_report(report, out_path, extra_secrets=extra_secrets)
    return report


def run_replay(
    *, tasks: Sequence[eval_tasks.EvalTask] | None = None, repeats: int = 1,
    out_path: str | Path | None = None, overwrite: bool = False,
) -> schema.EvalRunReport:
    """Run selected evaluation tasks offline with scripted models on throwaway folders."""
    _require_positive(repeats, "--repeats")
    selected = list(tasks) if tasks is not None else eval_tasks.get_tasks()
    if not selected:
        raise ValueError("No evaluation tasks selected.")
    validated_out = _validate_out_path(out_path, overwrite=overwrite)
    settings = schema.SettingsSnapshot(
        model_provider="scripted", model_id="scripted-eval", default_agent_type=selected[0].agent_type,
        tool_presentation=DEFAULT_TOOL_PRESENTATION, authorization_enabled=False,
    )
    return _run_suite(selected, mode=schema.MODE_REPLAY, repeats=repeats, settings=settings, out_path=validated_out)


def _prepare_live(
    config_path: str | Path, env_file: str | Path | None, tasks: Sequence[eval_tasks.EvalTask] | None,
    repeats: int, max_model_calls: int | None, out_path: str | Path | None, *, overwrite: bool = False,
    allow_signal_gap: bool = False,
) -> tuple[list[eval_tasks.EvalTask], Path, harness.LiveModelSpec, dict[str, str], int, bool]:
    _require_positive(repeats, "--repeats")
    selected = list(tasks) if tasks is not None else eval_tasks.get_tasks()
    if not selected:
        raise ValueError("No evaluation tasks selected.")
    spec, env_values = harness.load_live_model_spec(config_path, env_file=env_file)
    harness.require_live_retry_control(spec.provider)
    signal_gap_accepted = bool(harness.require_code_sandbox(allow_signal_gap=allow_signal_gap))
    call_limit = (
        _require_positive(max_model_calls, "--max-model-calls")
        if max_model_calls is not None
        else sum(task.suggested_max_model_calls for task in selected) * repeats
    )
    validated_out = _validate_out_path(out_path, required=True, overwrite=overwrite)
    assert validated_out is not None
    harness.validate_live_model_ready(spec, env_values)
    return selected, validated_out, spec, env_values, call_limit, signal_gap_accepted


def _execute_live(
    selected: Sequence[eval_tasks.EvalTask], validated_out: Path, spec: harness.LiveModelSpec,
    env_values: Mapping[str, str], call_limit: int, signal_gap_accepted: bool, repeats: int,
    stream: TextIO | None = None,
) -> schema.EvalRunReport:
    out_stream = stream if stream is not None else sys.stdout
    if signal_gap_accepted:
        out_stream.write(
            "WARNING: --allow-signal-gap is active (Landlock ABI < 6): commands in this run can signal "
            "other programs of the same user. Prefer a throwaway container or virtual machine.\n"
        )
    names = ", ".join(task.task_id for task in selected)
    out_stream.write(
        f"Starting live evaluation: model={spec.provider}/{spec.model_id}, "
        f"tasks ({len(selected)})=[{names}], repeats={repeats}, max_model_calls={call_limit}.\n"
    )
    out_stream.flush()
    settings = spec.to_settings_snapshot(default_agent_type=selected[0].agent_type, max_model_calls=call_limit)
    return _run_suite(
        selected, mode=schema.MODE_LIVE, repeats=repeats, settings=settings, out_path=validated_out,
        live_spec=spec, live_env=env_values, shared_budget=harness.CallBudget(max_model_calls=call_limit),
        extra_secrets=spec.extra_secrets, allow_signal_gap=signal_gap_accepted,
        signal_gap_accepted=signal_gap_accepted,
    )


def run_live(
    *, config_path: str | Path, env_file: str | Path | None = None,
    tasks: Sequence[eval_tasks.EvalTask] | None = None, repeats: int = 1,
    max_model_calls: int | None = None, out_path: str | Path | None = None,
    overwrite: bool = False, allow_signal_gap: bool = False, stream: TextIO | None = None,
) -> schema.EvalRunReport:
    """Run selected evaluation tasks against a configured live model with a hard call limit."""
    return _execute_live(
        *_prepare_live(
            config_path, env_file, tasks, repeats, max_model_calls, out_path,
            overwrite=overwrite, allow_signal_gap=allow_signal_gap,
        ),
        repeats, stream=stream,
    )


def _format_run_summary(report: schema.EvalRunReport) -> str:
    passed = sum(1 for item in report.attempts if item.passed)
    lines = [
        f"Mode: {report.mode} | Model: {report.settings.model_provider}/{report.settings.model_id} "
        f"| Repeats: {report.repeats} | Passed: {passed}/{len(report.attempts)}"
    ]
    if report.stopped_by_call_limit:
        lines.append("Stopped early: reached model-call limit.")
    for item in report.attempts:
        total = item.input_tokens + item.output_tokens
        retry_part = f", failed_calls={item.failed_model_calls}" if item.failed_model_calls else ""
        line = (
            f"  [{item.repeat_index}] {item.task_id}: {item.outcome} "
            f"(tokens={total}, cached={item.cached_tokens}, model_calls={item.model_calls}{retry_part}, "
            f"tool_calls={item.tool_calls}, repeats={item.repeated_identical_calls}, {item.seconds:.2f}s)"
        )
        if item.failure_reasons:
            line += " -> " + "; ".join(item.failure_reasons)
        lines.append(line)
    return "\n".join(lines) + "\n"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run and compare Universal Agents evaluations.")
    sub = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (("replay", "Run tasks offline with scripted model replies."), ("live", "Run tasks against a configured live model.")):
        p = sub.add_parser(name, help=help_text)
        if name == "live":
            p.add_argument("--config", type=Path, required=True, help="Path to a UA config YAML file.")
            p.add_argument("--env-file", type=Path, default=None, help="Optional env file holding provider keys.")
            p.add_argument("--max-model-calls", type=int, default=None, help="Hard limit on total model calls.")
            p.add_argument(
                "--allow-signal-gap", action="store_true",
                help="Allow live runs on Landlock ABI 4-5 where commands can signal other programs of the same user.",
            )
        p.add_argument("--tasks", action="append", help="Comma-separated task IDs to run.")
        p.add_argument("--repeats", type=int, default=1, help="Number of repeats per task.")
        p.add_argument("--out", type=Path, required=(name == "live"), help="JSON file path to save the report.")
        p.add_argument("--overwrite", action="store_true", help="Allow overwriting an existing --out file.")
    cmp_p = sub.add_parser("compare", help="Compare two saved evaluation report JSON files.")
    cmp_p.add_argument("baseline", type=Path, help="Baseline report JSON file.")
    cmp_p.add_argument("candidate", type=Path, help="Candidate report JSON file.")
    cmp_p.add_argument("--json", action="store_true", dest="as_json", help="Print comparison as JSON.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    _prepare_operator_script_process()
    prev_disable = logging.root.manager.disable
    logging.disable(logging.CRITICAL)
    try:
        parser = _build_parser()
        args = parser.parse_args(argv)
        try:
            if args.command == "replay":
                selected = eval_tasks.get_tasks(_parse_task_ids(args.tasks))
                _require_positive(args.repeats, "--repeats")
                validated_out = _validate_out_path(args.out, overwrite=args.overwrite)
            elif args.command == "live":
                prepared = _prepare_live(
                    args.config, args.env_file, eval_tasks.get_tasks(_parse_task_ids(args.tasks)),
                    args.repeats, args.max_model_calls, args.out, overwrite=args.overwrite,
                    allow_signal_gap=args.allow_signal_gap,
                )
            else:
                base_rep, cand_rep = schema.load_report(args.baseline), schema.load_report(args.candidate)
        except (FileNotFoundError, FileExistsError, ValueError, OSError, RuntimeError) as exc:
            parser.error(str(exc))

        if args.command == "replay":
            report = run_replay(tasks=selected, repeats=args.repeats, out_path=validated_out, overwrite=args.overwrite)
            sys.stdout.write(_format_run_summary(report))
            return 0 if all(item.passed for item in report.attempts) else 1
        if args.command == "live":
            report = _execute_live(*prepared, args.repeats)
            sys.stdout.write(_format_run_summary(report))
            return 0 if (not report.stopped_by_call_limit and all(item.passed for item in report.attempts)) else 1
        comp = compare.compare_reports(base_rep, cand_rep)
        text = json.dumps(asdict(comp), indent=2) + "\n" if args.as_json else compare.format_comparison_text(comp)
        sys.stdout.write(text)
        return 0
    finally:
        logging.disable(prev_disable)


if __name__ == "__main__":
    raise SystemExit(main())
