# Agent Evaluations

`scripts/agent_evals.py` runs a fixed suite of small agent tasks through Universal
Agents' real turn execution code (`custom_agents.sdk.strands`), scores each task
with deterministic Python checks instead of a model, and compares two saved
result files while accounting for run-to-run variation.

Every attempt runs inside a fresh throwaway instance folder with real agent
tools (`file_read`, `file_write`, `shell`, `calculator`, attachment inspection,
and restart recovery) and records completion, input/cached/output tokens, model
calls, tool calls, repeated identical tool calls, elapsed seconds, git commit,
and allowlisted non-secret settings as versioned JSON (`schema_version: 1`).

## Commands

Run all commands from the repository root with `.venv/bin/python`.

### 1. Replay (offline, no network, no API key)

Replay mode uses message-dependent scripted model replies so the full task suite
runs quickly in local development and in the fast test suite:

```bash
.venv/bin/python scripts/agent_evals.py replay --out eval-replay.json
```

Useful options:
- `--tasks ID[,ID...]` — run only the named tasks (may be repeated). Passing an
  empty value (`--tasks ''` or `--tasks ','`) is refused so scripts never start
  the full suite by mistake.
- `--repeats N` — run each selected task `N` times (default: `1`).
- `--out PATH` — optional JSON file path to save the versioned report.

### 2. Live (opt-in against a configured model)

Live mode is never run by the default test profiles or CI. You must pass an
explicit Universal Agents config file and an output path:

```bash
.venv/bin/python scripts/agent_evals.py live \
  --config /path/to/instance_config.yaml \
  --env-file /path/to/provider.env \
  --repeats 3 \
  --max-model-calls 40 \
  --out eval-live.json
```

Safety guards in live mode:
- **Required `--out` validated up front.** A directory or unwritable path is
  refused before any request is sent. The report is saved atomically after every
  attempt, so an interrupted run keeps all completed attempts on disk.
- **Explicit pre-start summary and hard call limit.** Before the first model
  call, the command prints the model, selected tasks, repeat count, and
  `max_model_calls` limit. Every model built during a turn (including compaction
  and inspection subagents) shares that counter and stops immediately at the
  limit.
- **Zero-retry enforcement.** The runner turns off HTTP retries on the provider
  client so one counted model call matches one provider request. Providers whose
  client retries cannot be disabled (`bedrock` and `gemini`) are refused before
  the first call.
- **Isolated environment and active code sandbox.** Only allowlisted model
  fields are read from `--config`, credentials stay isolated from the host
  environment, secrets and personal details are scrubbed before saving JSON, and
  live runs are refused when the host code sandbox is off or unavailable.

### 3. Compare two result files

Compare a baseline report against a candidate report:

```bash
.venv/bin/python scripts/agent_evals.py compare baseline.json candidate.json
```

Add `--json` to print the comparison as machine-readable JSON.

How `compare` decides whether a difference is real:
- Requires **at least 3 repeats** in both files before calling any difference
  real (5 or more repeats are recommended before making tuning decisions).
- Reports `no difference shown` whenever the change falls inside the baseline's
  spread (`max(largest deviation from mean, sample standard deviation)`) or when
  the baseline and candidate sample ranges overlap.
- Uses a two-sided Fisher exact test (`p <= 0.10`) for per-task completion and
  non-overlapping per-repeat completion rates for overall completion.
- Marks tasks containing `error` or `budget_exceeded` attempts as
  `not comparable` so crashed or truncated runs are never counted as token
  savings.
- Warns whenever modes, models, settings, task versions, suite versions, dirty
  checkouts, early call-limit stops, unmatched tasks, or incomplete runs differ
  between the two files.

## Built-in tasks

The suite lives in `scripts/evals/tasks.py` (`BUILTIN_TASKS`, 10 tasks):

1. `read_large_file_slice` — extract two fields near line 745 of a 1,200-line
   log file without modifying it.
2. `small_edit_large_file` — change one line (`RETRY_LIMIT`) in a 600-line file
   while leaving every other line untouched.
3. `failing_command_long_output` — run a failing command with long offloaded
   output, inspect the saved artifact, and report the exit code and root cause.
4. `repeated_failing_call` — recover from a missing file via a fallback file
   without looping on the failing read (`repeated_identical_calls <= 1`).
5. `tool_heavy_near_limit` — read 6 shard files and sum them with `calculator`
   inside a 10-call tool limit.
6. `image_question` — inspect an attached 2x2 color-grid PNG delivered to the
   model and report each quadrant color.
7. `long_document_question` — inspect an attached 20-section Markdown handbook
   and extract two values from Section 14.
8. `delegated_false_claim` — verify a delegated worker's false claim of passing
   tests against `build_summary.txt` in `TeamArchitect` mode.
9. `restarted_turn_recovery` — resume an interrupted `TeamArchitect` task after
   a restart receipt, finish step 2 without modifying step 1, and consume the
   resume directive.
10. `create_structured_file` — read `release_notes.txt` and write a valid JSON
    `manifest.json` matching every expected field.

## Adding a new task

All tasks are `EvalTask` entries in `BUILTIN_TASKS` in `scripts/evals/tasks.py`.
Use the shared helpers in that file so a plain file task takes roughly 30 to 40
lines:

- `_workspace_files({name: content})` — creates initial files in the throwaway
  agent workspace.
- `_tool_step(name, inputs)` and `_answer_step(text)` — build `ScriptedReply`
  steps for `ScriptedEvalModel`.
- `_reply_from_kv(keys, ...)` and `_last_tool_text(ctx)` — read actual tool
  results inside the scripted model so replay breaks if a tool or fixture stops
  working. Never hardcode the expected answer inside the replay script. Note
  that `file_read` starts its output with a `Path: <file>` line followed by a
  blank line, so read the file body after `\n\n`
  (`_last_tool_text(ctx).partition("\n\n")[2]`) when parsing raw lines instead
  of `NAME=value` fields.
- `_build_scorer(fields=..., required_tools=..., extra=...)` — checks standalone
  `NAME=value` lines at the end of the answer, checks required tool calls, and
  runs any extra workspace checks using `read_workspace_text` (which uses
  `ua_kernel.safe_open` so symlinks and named pipes fail closed).

Example task in `scripts/evals/tasks.py`:

```python
def _model_count_entries(_l: InstanceLayout, _t: str) -> ScriptedEvalModel:
    state: dict[str, int] = {}

    def _write(ctx: ScriptedStepContext) -> ScriptedReply:
        lines = [line for line in _last_tool_text(ctx).partition("\n\n")[2].splitlines() if line.strip()]
        state["count"] = len(lines)
        return _tool_step("file_write", {"path": "summary.txt", "content": f"COUNT={state['count']}\n"})

    return ScriptedEvalModel([
        _tool_step("file_read", {"path": "items.txt"}),
        _write,
        lambda ctx: _answer_step(
            f"COUNT={state['count']}" if "error" not in _last_tool_text(ctx).lower() else "Write failed."
        ),
    ])

def _extra_check_summary(_o: TurnExecutionOutcome, layout: InstanceLayout, _tid: str) -> list[str]:
    text, err = read_workspace_text(layout.agents_dir, "summary.txt")
    if err:
        return [err]
    return [] if text.strip() == "COUNT=3" else ["summary.txt did not contain COUNT=3"]

EvalTask(
    task_id="count_entries",
    category="baseline_file_write",
    suggested_max_model_calls=6,
    description="Count rows in items.txt and write COUNT=<n> to summary.txt.",
    prompt=(
        "Read `items.txt`, count the non-empty lines, write `COUNT=<n>` to `summary.txt`, "
        "and end your answer with this line alone:\nCOUNT=<n>"
    ),
    setup=_workspace_files({"items.txt": "alpha\nbeta\ngamma\n"}),
    build_replay_model=_model_count_entries,
    score=_build_scorer(
        fields={"COUNT": "3"},
        required_tools=[({"file_write", "shell"}, "no file write tool succeeded")],
        extra=_extra_check_summary,
    ),
)
```

After adding a task to `BUILTIN_TASKS`:

1. Keep `task_id` short and stable, and bump `task.version` if you later change
   a task's prompt or scoring rules (bump `TASK_SUITE_VERSION` in
   `scripts/evals/schema.py` when changing the suite contract).
2. Run the evaluation tests to verify both the passing replay and automatic
   wrong-answer failure check for every registered task:
   ```bash
   .venv/bin/python -m pytest -q tests/test_agent_evals.py
   ```
3. Run the CLI replay smoke check for your new task:
   ```bash
   .venv/bin/python scripts/agent_evals.py replay --tasks count_entries
   ```
