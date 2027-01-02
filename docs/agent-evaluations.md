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
.venv/bin/python scripts/agent_evals.py replay --out /tmp/eval-replay.json
```

Useful options:
- `--tasks ID[,ID...]` — run only the named tasks (may be repeated). Passing an
  empty value (`--tasks ''` or `--tasks ','`) is refused so scripts never start
  the full suite by mistake.
- `--repeats N` — run each selected task `N` times (default: `1`).
- `--out PATH` — optional JSON file path to save the versioned report. Existing
  files are refused unless `--overwrite` is passed so earlier results are never
  silently erased. Writing outside the checkout (such as `/tmp/eval-*.json`)
  keeps the repository clean; untracked evaluation report JSON files inside the
  checkout are also ignored when recording `git_dirty`.
- `--overwrite` — explicitly allow replacing an existing `--out` report file.

Replay estimates input and output tokens from the real assembled request
(`system_prompt_content` when given, otherwise `system_prompt`, never both,
plus tool definitions, messages, and reply payload) using UA's `estimate_tokens`,
fixing shell `duration_seconds` to `0.0` before output measurement/offloading
and replacing throwaway paths, generated agent display names and IDs, and
timestamps with fixed text so two replays of the same commit produce identical
token counts while prompt or tool-list size changes show up accurately. Replay
does not need `--accept-host-risk` because its commands are fixed.

### 2. Live (opt-in against a configured model)

Live mode is never run by the default test profiles or CI. Prefer running live
evaluations inside a throwaway container or virtual machine first. You must
pass an explicit Universal Agents config file, `--accept-host-risk`, and an
output path:

```bash
.venv/bin/python scripts/agent_evals.py live \
  --config /path/to/instance_config.yaml \
  --env-file /path/to/provider.env \
  --repeats 3 \
  --max-model-calls 220 \
  --accept-host-risk \
  --out /tmp/eval-live.json
```

Sizing `--max-model-calls`:
- One full replay pass across all 10 tasks uses **32 model calls** (**96** for
  the 3-repeat comparison minimum, **160** for 5 recommended repeats).
- Live models often take extra reasoning or tool steps, so omitting
  `--max-model-calls` defaults to `sum(suggested_max_model_calls) * repeats`
  (**71 calls per repeat**: **213** for 3 repeats, **355** for 5 repeats).

Safety guards in live mode:
- **Up-front config, provider, key, and `--out` validation.** Missing or
  unknown `llm` settings, missing `provider`/`model_id`, unsupported or
  personal sign-in providers (`openai-codex`, `xai-oauth`, `bedrock`,
  `gemini`), missing API keys (including `*_FILE` secrets), or an existing
  `--out` file (without `--overwrite`) are refused before printing the start
  line or spending any model call. The report is saved atomically after every
  attempt, and an error in one task records an `error` attempt without aborting
  the remaining tasks.
- **Explicit pre-start summary and hard call limit.** Before the first model
  call, the command prints the model, selected tasks, repeat count, and
  `max_model_calls` limit. Every model built during a turn (including compaction
  and inspection subagents) shares that counter and stops immediately at the
  limit.
- **Zero-retry enforcement.** The runner turns off HTTP retries on the provider
  client (`num_retries=0` / `max_retries=0`) so one counted model call matches
  one provider request. One exception: Strands' `OpenAIResponsesModel.stream()`
  keeps a single-shot inline schema fallback if an OpenAI-compatible Responses
  endpoint rejects `include=['reasoning.encrypted_content']` with HTTP 400.
  Providers whose client retries cannot be disabled (`bedrock` and `gemini`)
  are refused before the first call.
- **Strict isolation and active network-blocking sandbox.** Only allowlisted
  model fields are read from `--config`; `HOME` and `XDG_*` point inside the
  throwaway folder; `config.yaml` discovery and `CODE_SANDBOX_EXTRA_*_PATHS`
  are disabled; in both replay and live modes, the harness narrows the sandbox
  by dropping `/proc` and `/sys` and allowing only `/dev/null`, `/dev/zero`,
  `/dev/full`, `/dev/random`, and `/dev/urandom` (blocking `/proc/<pid>/cmdline`
  and `/dev/shm` reads and writes); live mode requires Landlock ABI >= 4
  (Linux 6.7+, covering filesystem and TCP blocking), the seccomp socket filter
  (`block_sockets=True`, blocking TCP, UDP, and Unix sockets), **and** the
  explicit command-line flag `--accept-host-risk` on every kernel, refusing
  before any provider call if any check fails; every sandboxed command
  (`shell`, `python_env`, and `run_tool_script`) receives an environment built
  from a short allowlist with standard system `PATH` entries only — applied
  before `rtk` planning as well as at sandbox launch (keeping host proxy
  settings strictly for the host-side model client so proxy addresses,
  passwords, and personal `PATH` entries never reach `rtk` or commands);
  host-process network, SSH, broker, and mutation tools stay visible to the
  model for realistic prompts but are refused when called; API keys are passed
  directly to the built model (never exported to child shells); and only
  free-text fields (`failure_reasons` and `model_id`) are scrubbed before
  saving JSON.
- **Remaining host risks and `--accept-host-risk` (every kernel).** Run live
  evaluations in a throwaway container or virtual machine first. Even with the
  file sandbox, `/proc`/`/sys`/`/dev/shm` narrowing, Landlock TCP blocking, and
  the seccomp socket filter active, a sandboxed command can still:
  1. stop other programs of the same user, by signals below Landlock ABI 6 and
     by lowering their CPU limit on every kernel;
  2. read and change System V shared memory, message queues, and semaphores of
     the same user;
  3. lower other programs' resource limits and priority;
  4. change permissions and dates of the user's other files, but not read or
     change their contents.

  Live mode refuses to run on every kernel unless you pass the command-line
  flag `--accept-host-risk` (there is no environment variable or config-file
  setting for it). Passing `--accept-host-risk` prints this warning before the
  run starts and records `"host_risk_accepted": true` in the saved JSON report,
  while still refusing if the file sandbox, Landlock ABI >= 4 network filter,
  or seccomp socket filter is missing. Replay does not need
  `--accept-host-risk`.

### 3. Compare two result files

Compare a baseline report against a candidate report:

```bash
.venv/bin/python scripts/agent_evals.py compare baseline.json candidate.json
```

Add `--json` to print the comparison as machine-readable JSON.

How `compare` decides whether a difference is real (single rule set in
`scripts/evals/compare.py`):
- **Minimum repeats:** requires **at least 3 repeats** in both files before
  calling any difference real (5 or more repeats are recommended before making
  tuning decisions).
- **Per-task completion:** requires >= 3 repeats per side, a change larger than
  1 attempt on the smaller side (`|delta| * min(n_b, n_c) > 1`), and two-sided
  Fisher exact `p <= 0.10` (so clear drops such as `4/5 -> 0/5`, `9/10 -> 0/10`,
  and `19/20 -> 0/20` are reported even on mixed baselines, while identical
  versions are rarely flagged).
- **Overall completion:** requires >= 3 complete repeats per side, a change
  larger than 1 attempt, `|delta| > baseline_spread`, and non-overlapping
  per-repeat completion rates.
- **Numeric figures** (`total_tokens`, `cached_tokens`, `model_calls`,
  `tool_calls`, `repeated_identical_calls`, `seconds`): report
  `no difference shown` whenever `|delta| <= baseline_spread`
  (`max(largest deviation from mean, sample standard deviation)`) or the
  baseline and candidate sample ranges overlap. For `seconds`, changes smaller
  than `max(0.25s, 5% of baseline mean)` are also reported as
  `no difference shown` so minor wall-clock jitter is ignored.
- **Errors, cut-off runs, and unfinished repeats are never dropped:** any
  `error` or `budget_exceeded` attempt marks its task and the overall row
  `not comparable`; any unfinished repeat, incomplete run, or early call-limit
  stop also marks overall `not comparable` while unaffected per-task rows still
  report their own verdicts.
- **Retried provider errors and empty replies:** each attempt records
  `failed_model_calls` (including provider exceptions, watchdog-cancelled
  stalls, and streams that end with no text or tool-call content) and
  `failed_model_call_tokens`. When `failed_model_calls > 0`, `compare` warns and
  marks `model_calls` and `seconds` as `not comparable` (and also marks
  `total_tokens` and `cached_tokens` as `not comparable` when
  `failed_model_call_tokens > 0`), so provider retries or empty replies are never
  reported as an agent regression. Watchdog timeouts (`ProviderTimeoutError` /
  `ModelStreamTimeoutError`) are labeled `model_error`, not `runtime_error`.
- **Mismatch warnings:** warns whenever modes, models, settings, task versions,
  suite versions, dirty checkouts, early call-limit stops, unmatched tasks,
  incomplete runs, errors, or retried provider calls appear.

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
