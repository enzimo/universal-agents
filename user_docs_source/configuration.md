# Configuration

## Routine database logs

Permission and task-archive repository initialization messages and
`gateway_transcript_page_loaded` history-read events use DEBUG logging. Set
`logging.level: DEBUG` to include them when diagnosing startup or browser
refreshes. Repository initialization checks an existing database as well as a
new one; the message does not mean the database was reset. Initialization
failures remain visible at ERROR.

## Active runtime state and admission

`agent.max_deferred_messages` limits durable inbox admission while an agent is busy
or paused. It defaults to 100 and must be positive. New messages beyond the limit
remain in NATS for redelivery. A duplicate already owned by the inbox can still be
acknowledged. Lowering the limit preserves an existing backlog during recovery,
logs a warning, and prevents new admission until the backlog falls below the limit.

NATS can deliver a task a second time, for example when the agent that took it
stopped before acknowledging it. Agents of a team that share one database then
handle the copy like this:

- While the agent holding the task looks alive, the copy is dropped
  (`event=task_copy_dropped_held_elsewhere`). If that agent stops later, the
  replacement that takes over its saved work runs the task.
- When the holder has stopped, or handed the task back after losing its launch
  lease, the agent that received the copy runs it (`event=task_custody_takeover`),
  and a later takeover of the stopped agent's saved work leaves that task out.
- If the holder only looked stopped and is still running, it drops the task the
  next time it saves its work and stops working on it without replying
  (`event=task_custody_taken_over`). Work it did before that may happen twice.
- A copy of a task any agent of the team already finished is dropped
  (`event=duplicate_archived_delivery_ignored`).

These rules need `agent.same_role_runtime_takeover_enabled` left on (the
default). With it off, nobody takes over a stopped agent's saved work, so a copy
dropped while its holder looked alive is not run if that holder stops later.

After upgrading to a release with this check, each agent's first start may log one
`event=runtime_snapshot_orphans_dropped` warning per saved snapshot. Earlier
releases left records of finished tasks in saved snapshots; they are dropped when
the snapshot is read. No action is needed.

Going back to an earlier release is not supported while agents hold unfinished
work. This release records an action the runtime held back (for example an answer
kept for a final review) with the outbox status `held_back`, which earlier releases
do not know: they refuse a saved snapshot that contains it, so that agent cannot
restore its work. Finish or abandon in-flight work before downgrading.

The active task snapshot layout now uses strict version-3 records and does not read
the previous monolithic layout. Before deploying this change, finish or explicitly
abandon in-flight work and stop affected runtimes. Back up the database before
removing obsolete active task snapshots under operator control. Clearing snapshots
does not recover their work. Archived task history, conversations and independent
schedule/authorization records are outside this layout change.

### Repair an active runtime snapshot upgrade

If config loading first fails with `Unknown memory plugin id(s)` for
`long_term_profile_full`, `memory_graph_retrieval`, `team_profile_summary`, or
`user_profile_summary`, remove those retired settings while the instance is
stopped:

```bash
python -m scripts.retire_memory_plugins --config /data/instance_config.yaml --dry-run
python -m scripts.retire_memory_plugins --config /data/instance_config.yaml --yes
```

This standalone script backs up the original config beside it, then removes
only those plugin entries and their references in `agent.memory.plugins.order`.
It preserves supported plugin settings and does not access stored memories.
The edited YAML is reformatted; original comments remain in the backup. Apply
the same cleanup to the deployment's source config so a redeploy retains it.
Then proceed with snapshot retirement below.

`Unsupported active task storage layout` means a persisted owner still has an
unsupported storage header. Updating authorization settings does not change it.
The wire document can already be version 3 while its database layout is obsolete.
The opposite is also possible: a supported storage header can contain records
that the current runtime rejects. Run the preflight below even when there is no
storage-layout error; it validates the complete snapshot with the same decoder
used during recovery.

If unfinished work must complete, run the previous build to drain it before
upgrading. Otherwise, explicitly abandon that work using the offline command
below. Stop every runtime using the affected manager database and retain a full
database backup before proceeding. The command archives raw snapshots for
inspection; it does not make their tasks resumable in the new build.

Run from the repository or `/app` in a maintenance container with the instance's
usual mounts and secret environment. Use the instance's `team_id` and config path:

```bash
python -m scripts.retire_runtime_snapshots \
  --config /data/instance_config.yaml --team-id TEAM_ID --dry-run
```

The preview lists incompatible owners without printing task contents. Select
the **stored owner IDs from this preview**, which can differ from the new agent
IDs in the startup log. Repeat `--owner-agent-id` for each owner to retire:

```bash
python -m scripts.retire_runtime_snapshots \
  --config /data/instance_config.yaml --team-id TEAM_ID \
  --owner-agent-id STORED_OWNER_ID --reason "Abandon old work for snapshot upgrade" --yes
```

`--config` accepts generic and instance YAML. Use `--env /path/to/team.env` if
the maintenance process needs an env file; mounted secret-file variables also
work. For an explicit SQLite target, replace `--config ...` with
`--sqlite-path /data/dbs/task_history.db`. Use the repository's `.venv`
Python when running outside the container.

Retirement copies each selected header and its child rows into
`retired_task_runtime`, verifies the archive, and removes those active rows in
one transaction. Archive or removal failure rolls back the whole operation.
Fully recoverable snapshots and owners outside the selected team are rejected.
Retirement revalidates the selected owners inside its transaction, so an old
preview cannot authorize removal of work that has since become recoverable.
Deferred messages, cancellation records, task history, conversations, schedules,
and permissions are left intact. This command does not cancel external work or
mark old gateway requests complete. Review unresolved requests after restart
before resubmitting them.

Run the preview again, then restart the new build once the affected team has no
incompatible owners. Do not use `reset_agent_storage.py` for this failure; it
resets the entire store.

The system uses two different YAML configuration tracks plus env files.

## Separate requests changing the same record

A person can have several requests running at once, for example in separate
Web Chat threads. When something else changes a record while a request is
working on it — one of the person's own knowledge pages, a memory fact, a
schedule, an Objective, a heartbeat item, or a workspace file changed through
the file tools — the request's own change is not saved over it straight away.
This applies to changes made by another request, a scheduled job (such as the
person's memory reviews), or the person in the app; for team memory, also
another team member's. Instead, the agent is shown what changed: who changed
which parts, and when, next to what it planned. It then decides:

- If its change touches only parts the other change left alone, it saves
  again and the change goes through.
- If both changes set the same part, or it wants to archive the page, delete
  the record, or overwrite a file another request changed, it does not choose
  for you. It leaves the record as it is and opens a **Change Review** card in
  **Settings → Inbox** (announced once in the chat thread) where you can choose
  **Keep current**, **Use this change**, or **Stop request**.

If the record changes again while the review is open, **Use this change** is
refused safely so you do not overwrite a newer edit. Unanswered reviews expire
after 2 days and are withdrawn automatically if you send a new message in that
thread or stop the request.

A memory fact's parts are its text, tags, details (metadata), start time and
expiry, so an agent may still add a tag to a fact whose text another request
just changed. Creating a new page, fact, schedule, Objective, heartbeat item,
or file is never held up this way.

If the record changes again before the agent saves, it is shown that change
too. After three such conflicts on one record within an hour, agents pause and
ask for your decision on that record for the rest of the hour. A request that
was stopped or has finished changes nothing, including a helper agent still
working on it. The memory review that runs right after a conversation turn is
not part of that request: it runs as one of your scheduled memory reviews.

Changes made to structured records (knowledge pages, including team pages,
memory facts, schedules, Objectives, and heartbeat items) from a copy that is
out of date ("changed since you read it") are always refused, and live
coordination claims stop another request from editing a record while a claim
is active. Team knowledge pages are governed by contribution review rather than
the change ledger, while still enforcing out-of-date version checks and live
claims. A file tool write replaces the whole file atomically and participates
in the change ledger and live-claims checks, though files do not carry a
separate version check. Commands the agent runs in its shell or Python are not
checked by the change ledger and see only a live-claims check before running.

`agent.request_conflict_checks` (default `true`) turns the checks between
requests on or off. With `false`, the later change is saved over the earlier
one without the agent being shown what changed or opening a Change Review card,
and the Status page shows a note while it is off. Agents cannot change this
setting. Turning it on again counts only changes made from then on.

## File Roles

| File | Role |
| --- | --- |
| `config.example.yaml` | Checked-in example for the generic `config.yaml` schema |
| `config.yaml` | Optional generic/base manager config, gitignored |
| `instance_config.yaml` | Onboarded instance runtime config |
| `team.env` | Secrets and generated internal credentials for one instance |
| `control/SOUL.md` and other `control/` files | TeamArchitect behavior, model overrides, the startup roster, team templates, agent definitions, and team skills |

`config.yaml` and `instance_config.yaml` have different schemas and migration
histories. Do not copy fields blindly between them.

## Tool allow and block lists

`agent.tool_allowlist` and `agent.tool_blocklist` use exact built-in tool
function names from this release's catalog. An unknown name stops configuration
loading and the error identifies its setting path. Both YAML formats check the
defaults and every `agent_types.<type>.agent` override, including types that are
not running and defaults that another list overrides. This avoids discovering
an invalid list only when a worker first starts.

Correct misspelled or removed names before restarting. For example, the old
`delete_coremem` function is now an action of `memory`, so a function-level block
must name `memory`. These lists cannot select individual actions; use
[access blocks](permissions.md) for operation-specific restrictions. MCP server
tools are not filtered by these lists and their names are refused.

When `agent.tool_presentation` is `index` or `index_and_scripts`, `call_tool`
and `describe_tools` are kept automatically alongside any non-empty
`agent.tool_allowlist` so allowed indexed tools remain callable. An empty
allowlist (`[]`) still allows no tools, and `agent.tool_blocklist` still
applies.

## How agents' tools are shown

`agent.tool_presentation` decides how the model sees an agent's tools:

- `index_and_scripts` (default): only a small core keeps full tool definitions
  (messages to the person, files, finding and calling tools, asking for access,
  the plan, the task queue, and a few frequently needed catalog functions marked
  `always_shown` in `ua_definitions/access/tools/functions.yaml`, such as
  `memory`, `get_known_agents`, and `get_available_agent_types`). Every other
  tool the agent holds is listed in one line in its instructions with its
  required inputs, key optional inputs marked in the catalog (`key_inputs`), and
  a count of its remaining optional inputs (`describe_tools` returns the full
  schema). The agent calls any indexed function in one step through
  `call_tool(name, inputs)` or directly by name without loading its group first
  and without counting against `max_tools_per_request`. Agents may also run a
  short Python script (`run_tool_script`) that chains read-only tool lookups in
  one step; the script runs in the code sandbox with no files, TCP closed by
  Landlock, and all socket creation (`socket`, `socketpair`, `io_uring_setup`,
  covering both UDP and TCP even through `ctypes`, and the same calls made
  through 32-bit or x32 system call forms) blocked by a Linux seccomp-bpf
  filter. If the sandbox is off or a host cannot apply Landlock
  network control (ABI 4+) and the seccomp socket filter, tool scripts are
  treated as off automatically with one logged warning and agents use the tool
  index directly. Tools already in the agent's tool list and MCP server tools
  are still called directly; MCP server tools load on their own before the
  agent's next model call once it has access, and `use_tools` loads a group's
  full definitions when the agent wants them.
- `index`: the same core and one-line tool index as `index_and_scripts`, without
  `run_tool_script`.
- `full_definitions`: every tool the agent holds is sent with its full
  definition, except the catalog's `on_request` groups, which wait for
  `use_tools` or a skill activation (`call_tool`, `describe_tools`, and
  `run_tool_script` are withheld).

Measured first-request system prompt size per role
(`scripts/measure_tool_context.py`, `o200k_base` tokens, including each role's
bundled skills menu): the **base prompt** is before appending the tool index or
loadable-tools list, and **as-sent (`index_and_scripts`)** includes the one-line
tool index appended to the system prompt:

| Role | Representative agent | Base system prompt (vs pre-adoption `release/0.10`) | As-sent system prompt in `index_and_scripts` (vs pre-adoption `release/0.10`) |
| --- | --- | ---: | ---: |
| `worker` | `WebResearchAgent` | 4,761 tokens / 22,605 chars (749 skills menu; -47.5% tokens) | 5,735 tokens (4,761 base + 974 index; -36.7% vs 9,060) |
| `team_lead` | `TeamArchitect` | 9,586 tokens / 46,057 chars (1,213 skills menu; -50.5% tokens) | 12,752 tokens (9,586 base + 3,166 index; -36.1% vs 19,948) |
| `system` | `InternalImprovementAgent` | 6,092 tokens / 29,292 chars (749 skills menu; -41.4% tokens) | 7,416 tokens (6,092 base + 1,324 index; -28.6% vs 10,391) |

Measured first-request tool definitions, as-sent system prompt, and combined
first-request total per role (`scripts/measure_tool_context.py`, `o200k_base`
tokens):

| Role | `full_definitions` | `index` | `index_and_scripts` (default) |
| --- | ---: | ---: | ---: |
| `worker` | 11,960 tool tokens (47 shown; 4,761 as-sent prompt; 16,721 total) | 3,734 tool + 868 index tokens (20 shown, 29 indexed; 5,629 as-sent prompt; 9,363 total) | 3,986 tool + 974 index tokens (21 shown, 29 indexed; 5,735 as-sent prompt; 9,721 total) |
| `team_lead` | 18,936 tool + 585 loadable tokens (77 shown; 10,171 as-sent prompt; 29,107 total) | 5,467 tool + 2,934 index tokens (26 shown, 98 indexed; 12,520 as-sent prompt; 17,987 total) | 5,719 tool + 3,166 index tokens (27 shown, 98 indexed; 12,752 as-sent prompt; 18,471 total) |
| `system` | 15,430 tool tokens (57 shown; 6,092 as-sent prompt; 21,522 total) | 4,652 tool + 1,189 index tokens (21 shown, 38 indexed; 7,281 as-sent prompt; 11,933 total) | 4,904 tool + 1,324 index tokens (22 shown, 38 indexed; 7,416 as-sent prompt; 12,320 total) |

Skills that name the tool groups they use (`ua-tools`, see [Skills](skills.md))
work in every setting. With `full_definitions`, activating such a skill loads
its groups for the task, within the model's tool cap. With `index` and
`index_and_scripts` the groups are not loaded, because the index already lists
their functions; the skill result tells the agent to call them through
`call_tool`.

Access does not change with this setting: every tool call is still checked,
including calls made through `call_tool`, direct calls to indexed functions, and
calls made inside `run_tool_script`.

## Instance Folders

Only the instance root is configurable (`instance_root` in
`instance_config.yaml`, `agent.instance_root` in `config.yaml`; `/data` in
Docker). Every other location is derived from it:

```text
<instance_root>/
├── instance_config.yaml, team.env     operator files
├── control/                           team control files
│   ├── SOUL.md, LLM_OVERRIDES.yaml, TEAM_AGENTS.yaml, TEAM_TEMPLATES.yaml
│   ├── agent_definitions/, agent_bundles/ (team_lead_generated/)
│   ├── skills/                        operator-added and external skills
│   ├── access/tools/                  web API tools and command-line tools
│   │                                  the team added
│   └── objective_execution_profiles/
├── dbs/                               task_history.db and other databases
├── state/                             runtime records: tool_results/, uploads/,
│                                      published_sites/ (page records),
│                                      attachment_copies/, model_failover/,
│                                      diagnostics/, execution_artifacts/
├── auth/                              model sign-in tokens (OpenAI Codex, xAI)
├── exports/                           team exports written by /upgrade
├── import/                            team exports copied in for onboarding's Import
├── runtime/                           records trusted services keep:
│                                      mcp-connections/ (installed MCP servers),
│                                      mcp-hosting/ (hosted MCP servers),
│                                      installed-permissions/,
│                                      skill-installation/ (reviewed skills),
│                                      team-import/ and team-export/ (team transfer)
└── workspaces/                        the only area agents work in
    ├── users/<person>/                one person's private folder, with
    │                                  sites/ (published pages) and scratch/
    │                                  (temporary files; scratch/sent/ holds
    │                                  copies of files sent to the person)
    ├── team/                          shared by the whole team; team-shared/ is
    │                                  everyone's common working folder, and
    │                                  administrators may name more when adding
    │                                  someone (/user ... --shared <name>)
    └── agents/                        shared by agents; the working folder
                                       for work that runs for no person
```

Agents work only in `workspaces/` and in the [data folders](#data-folders) an
administrator registers outside the instance. A task that works for a person
uses that person's folder as its default folder and can also use `team/` and
`agents/`; it cannot see anyone else's folder except what that person
[shared](permissions.md#sharing-files-with-people) with the task's person. File tools, shell and Python commands (in
the code sandbox), `notify_user` attachments, research files, and Python
environments all follow this rule, and with authorization on each folder is
also an access decision ([Files and folders](permissions.md#files-and-folders)).
Agents cannot open anything else under the root; they read and change team control files only through TeamArchitect's
typed settings, roster, and installation tools. The one exception is the two skill folders
(`control/skills` and `runtime/skill-installation/installed`): agents can read
a skill's files and run its scripts there but cannot change them. New or
changed team skills go through reviewed installation. Chat uploads are stored in
`state/uploads`; an agent copies one into its task's folder when shell or
Python needs to process it. Files agents attach to messages for people are
copied into `scratch/sent/` of the person's folder before they are sent, and
pages agents publish for a person are written into `sites/` of that folder
([Generated Sites](generated-sites.md)). Old files in every `scratch/` folder
are deleted automatically ([Scratch retention](#scratch-retention)), and so
are old saved tool outputs ([Saved tool output retention](#saved-tool-output-retention)).
The gateway also sweeps crashed temporary copies in `state/attachment_copies/`
older than 1 day at startup and every six hours, and manager maintenance
automatically removes old `state/diagnostics/context_dumps/` (14 days by
default, even when context dumping is turned off), expired never-applied
`runtime/skill-installation/` staging artifacts (7 days), and finished
`runtime/team-import/review/` folders (30 days after the import receipt).
Hosted MCP server logs under `runtime/mcp-hosting/state/logs/` rotate at 10 MiB
(keeping 3 backups), and optional `state/diagnostics/context_lifecycle.jsonl`
logs rotate at 50 MiB (keeping 3 backups).

### Scratch retention

Agents keep temporary files in `scratch/` of their task's folder
(`users/<person>/scratch/`, or `agents/scratch/` for work for no person), and
the gateway keeps its copies of files sent to a person there too. Each time the
internal-improvement maintenance schedule runs, the manager deletes files in
every `scratch/` folder that were last changed more than
`tool_policy.scratch_retention_days` days ago, removes folders that end up
empty, and never follows links:

```yaml
tool_policy:
  scratch_retention_days: 21   # 0 keeps scratch files
```

The same key is accepted in `instance_config.yaml`. The maintenance run's
report includes how many files it removed. Web Chat shows an attachment whose
copy was removed as no longer available. Administrators can also change the
number in **Settings → Team → File Retention**; the manager reads it when it
starts, so a change there applies after the next restart.

### Saved tool output retention

Agents' tools save what they produce while they work, so a large result does
not have to stay in the conversation. Each time the internal-improvement
maintenance schedule runs (every six hours by default), the manager deletes
those saved outputs written more than `tool_policy.output_retention_days` days
ago (90 by default, about three months; at most 3650):

- **Tool results** too large for one answer, in `state/tool_results/`, aged by
  the date in their folder name.
- **Long tool output saved from conversations** (conversation artifacts): the
  full text of a tool's output that was too long to keep in the conversation,
  in `dbs/conversation_artifacts/`, with its record in the task database, aged
  by the record's date. These files hold tool output, not chat messages.
- **Research results**, in `research/` of each person's folder and of `agents/`.
  Only the result folders the research tools wrote go: they are recognized by
  the date and time at the start of their names and aged by it. Folders and
  files people or agents made there themselves stay, however old.
- **Execution run folders** in `agents/execution/`: folders that an
  interrupted run left behind, and Rust build folders not used for the period,
  each aged by when the folder itself last changed (a build changes its
  folder). A run or build folder is never deleted while it may still be in
  use, and never when it is less than two days old.

```yaml
tool_policy:
  output_retention_days: 90   # 0 keeps saved tool outputs
```

Saved tool results and conversation artifacts are tracked by live references:
any output still referenced by an active Objective, Plan, running Task,
remembered fact, or active conversation context epoch stays protected and is
not deleted by age sweeps. For standing and recurring Objectives (and their
active Plans), automatic task-output protection covers the Objective's creation
and recovery tasks plus the 20 most recent linked runs so older periodic runs
still age out normally. Expired unreferenced tracked outputs are first marked
for deletion with a recoverable grace window (up to 7 days, or
`output_retention_days` when shorter) before their files are permanently
removed. Maintenance reports count outputs marked for recoverable deletion and
outputs kept because they are still in use separately from entries the cleanup
could not remove.

Conversations, their summaries, task links and completed tasks are kept
whatever this number is. After a saved output is deleted, an old conversation
still shows what the output was about, and an agent that tries to open it is
told that it was deleted under the retention policy; the agent can run the
tool again. Links are never followed. The maintenance run's record lists, for
each kind, how many items, files and bytes were deleted, and the manager keeps
the latest counts in `state/output_retention.json`. If no cleanup has
succeeded for two days, the **Status** page warns administrators.
Administrators can also change the number in **Settings → Team → File
Retention**; like scratch retention it applies after the next restart.

**A week's notice first.** When saved tool output retention first becomes
active on an installation (the first maintenance run after an upgrade to
this version, or after the number changes from 0 to a period), nothing is
deleted for 7 days. During that week each maintenance run only counts what it
would delete. Administrators get one Inbox notice saying on which date about
how many items (and how much space) will be deleted, why, and what they can
do: keep the default, change the number of days, or set it to 0 to keep
everything. The **Status** page shows the date and the latest counts for the
whole week and clears once deletion starts. A restart does not start the week
again. Lowering an active period is your own choice, so it applies without a
waiting week: the older outputs are deleted at the next maintenance run after
the restart.

**Upgrading:** the first maintenance run after the upgrade starts that week.
Seven days later, the backlog of saved tool output older than 90 days is
deleted, unless an administrator changed the number or set it to 0 first.

Both clean-ups (scratch and saved tool outputs) run only with the
internal-improvement maintenance schedule. They run even when the
maintenance agent itself cannot start, but if
`agent.schedule_maintenance.internal_improvement_review_interval_seconds` is
0 the schedule is never set up and nothing is ever deleted: the manager says
so in its log when it starts (`event=retention_cleanup_off`), and the Status
page warning appears. A paused or turned-off schedule also stops them.

### Upload retention

Files people send in any chat app are kept in `state/uploads`, with a record
in the gateway's database. The gateway deletes uploads older than
`retention_days` when it starts and every six hours after, together with
their records and the folders left empty, and never follows links. Agents
copy an upload into their task's folder to work on it, and those copies are
not affected.

```yaml
interactive_apps:
  plugins:
    builtin.internal_website:
      settings:
        attachments:
          retention_days: 90   # about three months; 0 keeps uploads
```

Administrators can also change the number in **Settings → Team → File
Retention**; the next cleanup uses it, without a restart. Everyone signed in
sees the current numbers there. Once an upload is deleted, opening it from an
older chat message says the attachment was not found.

While an upload is kept, agents can open it again later in the same
conversation: you can say "use the photo I sent earlier", and the team lead
can pass the file to a specialist. This covers files sent with a request,
with a follow-up message while the request runs, and with an answer to an
agent's question. Files sent with a follow-up message or an answer are kept
only when your chat account is linked to you as a member of the team. Until it
is linked, the team does not accept your messages, and an answer it does
accept arrives without its files. If your team runs without gateway users
(`gateway.users.enabled: false`), files sent with a follow-up message or an
answer in a chat app are not kept and earlier files are not offered; Web Chat
keeps them. After the retention period the agent says the file is no longer
stored, and you send it again. Agents cannot reach files from another chat or another person, nor
files sent before the team's update that started keeping each message's
files; send those again. The same holds for files sent with a request that
was still waiting to start when the team was updated: the request runs, but
without its files. To avoid this, update when no requests are waiting;
otherwise ask people to send those files again. Whenever files sent with a
request could not be accepted, the assistant is told how many, and asks for
them again if the request needs them.

A person's folder is named after their user id: generated ids such as
`usr_3f9a1b2c4d5e` are used as they are, and other ids become a readable name
plus a short hash.

### Schedule run receipt retention

When a scheduled worker admits a run, the manager saves a receipt in the
`schedule_occurrences` table so the same run time is never admitted twice and
inspection can report the latest run. The scheduled-worker controller prunes
finished receipts (for both live and deleted schedules) and ended worker launch
records once per hour, deleting records older than
`agent.schedule_workers.retention_days` days in small batches (14 days by
default, range 0 to 3650; 0 keeps receipts forever):

```yaml
agent:
  schedule_workers:
    retention_days: 14   # 0 keeps schedule receipts forever
```

Pruning always keeps:

- unfinished receipts for active runs (any unfinished receipt older than 7 days
  — past a run's signed identity lifetime — is first closed as `expired` so
  stuck records do not accumulate forever),
- the receipt matching a live schedule's current `next_fire_at` (so replay
  protection still holds even if a schedule was paused for more than 14 days),
- each live schedule's newest finished receipt (used for inspection and
  interruption-streak reset).

### Database record retention and SQLite compaction

To prevent databases and execution artifact folders from growing without bound
on long-running instances, Universal Agents prunes expired operational and audit
records in small, time-budgeted batches across the manager, gateway, activity
collector, and remote adapter client ledger. Administrators can view and change
the five configurable retention groups in **Settings → Team → File Retention**
or in `instance_config.yaml` (`0` keeps a group's records forever). The four
`retention.*` groups take effect after the next restart and use the 3-day
count-only dry run; `agent.schedule_workers.retention_days` (schedule receipts)
is read live at the next hourly check without a restart and does not use the
3-day dry-run grace window:

```yaml
retention:
  quiet_scheduled_runs_days: 14   # Silent scheduled runs that notified nobody (0 keeps forever)
  audit_history_days: 90          # Access refusals, decided requests, AAR reviews, identity events
  activity_events_days: 45        # Activity dashboard events and telemetry records (turns, tool actions/previews, local OTLP spans)
  execution_records_days: 60      # Terminal execution run attempts + unreferenced execution artifacts
```

#### 3-day dry run on first activation

When database record retention first becomes active on an installation (or when
a group is turned back on after being set to `0`), it runs in count-only dry-run
mode for **3 days**. Nothing is deleted during those 3 days. Administrators
receive one silent Inbox notice (never a chat message) listing the counted rows
and the date when pruning will begin, and the **Status** page shows a note with
the latest counts until real pruning starts. If any monitored process (manager,
gateway, or enabled activity collector) goes more than 2 days without a
successful retention pass, the **Status** page displays a warning.

#### What is pruned and what is always kept

- **Always kept:** Human chat transcripts (`gateway_transcript_messages`),
  human conversations and completed human tasks, scheduled runs that notified
  someone or are still pending/running, unread Inbox notices, all lasting access
  grants, active unexpired web tokens, and all knowledge pages and revision
  history (`knowledge_pages` and `knowledge_revisions`). Because every
  knowledge page revision is kept forever, administrators receive one silent
  Inbox notice when any page reaches 20, 50, or 100 revisions (personal pages
  are identified only by their opaque page ID, never by title or slug), and
  pages with 20 or more revisions appear on the **Status** page and in the
  Knowledge Curator's report.
- **Quiet scheduled runs (14 days):** Finished scheduled runs whose delivery was
  suppressed or not applicable (did not notify anyone), together with their
  paired archive/tag/delta/snapshot rows and emptied timer-only threads.
- **Audit and access history (90 days):** Allowed access decisions are logged to
  structured logs (`event=access_decision`) rather than stored in the database.
  When `audit_history_days > 0`, all historical `ALLOWED` rows in
  `access_events` are pruned once the 3-day grace window ends, while access
  refusals, grant events, decided access requests and plans, reviewed
  after-action reports, and gateway identity events prune after 90 days.
- **Activity events (45 days):** Activity collector events store one canonical
  column + `details_json` representation (no duplicate JSON blob) and prune
  every 6 hours after 45 days.
- **Execution records and artifacts (60 days):** Terminal, unleased execution
  run attempts prune after 60 days. Unreferenced files under
  `state/execution_artifacts/` older than 24 hours are swept only after
  verifying every remaining execution table (failing closed with zero deletions
  if any table is unreadable).
- **Internal bookkeeping:** Fixed-window operational tables prune automatically
  (closed delegated tasks after 7 days, finished handbacks and cancellation
  markers after 30 days, ended task-bound grants after 90 days, read-by-all
  notices and finished access workflows/tool setup runs after 180 days,
  knowledge edit logs after 90 days, decided knowledge contributions and
  resolved notes after 180 days, completed memory review jobs after 90 days,
  excess legacy context epochs beyond the newest 20, gateway delivered/closed
  bookkeeping after 30–90 days, and completed acknowledged adapter client ledger
  entries after 7 days). Because decided knowledge contributions older than 180
  days are pruned, later team-transfer exports only carry recent and pending
  contributions while continuing to export all published knowledge pages and
  their full revision history.

#### SQLite incremental auto-vacuum and manual compaction

Newly created SQLite databases enable `auto_vacuum=INCREMENTAL` automatically.
For existing databases upgraded from older releases (`auto_vacuum=NONE`), the
headless launcher checks free disk space at startup before worker processes
open the database: when free disk space is at least `2 × (db + wal) + 50 MiB`,
it runs a one-time `PRAGMA auto_vacuum=INCREMENTAL; VACUUM;` migration and
truncates the WAL. If disk headroom is too tight, startup logs a warning and
continues normally without failing. After retention passes delete rows, SQLite
reclaims up to 500 freelist pages incrementally (`PRAGMA incremental_vacuum`).

If startup skipped migration due to tight disk space, the **Status** page flags
any `auto_vacuum=NONE` SQLite database over 10 MB whose free pages exceed 30%
(with one silent Inbox notice to administrators). You can reclaim space
manually while the instance is stopped:

```bash
python assistant_cli.py storage compact --config <path/to/instance_config.yaml>
```

### Storage notices

Chat transcripts and completed tasks are kept; nothing deletes them. So that
nobody's stored data grows unnoticed, the gateway and the manager each
measure once a day how much they store for each active person, and the
gateway sends the person an Inbox notice each time the total passes another
step: at 5 GB, 10 GB, 15 GB and so on (1 GB is 1,000,000,000 bytes). The
notice lists what takes the space: their folder, their chats, their completed
tasks and conversation records, long texts saved with their conversations,
and chat uploads still kept.

```yaml
gateway:
  storage_warnings:
    person_step_gb: 5   # 0 turns personal storage notices off
    team_step_gb: 5     # 0 turns team-owned storage notices off
  inbox_muted_notice_kinds: []  # e.g. ["queued_message_expiring"] to hide noisy operational notices from Inbox
```

To hide specific operational notice types from the Inbox and unread badge while
keeping structured logs and the Status page active, list their kinds under
`gateway.inbox_muted_notice_kinds` (or ask TeamLead to propose adding or
removing a notice kind — changes take effect immediately without a restart).
Security-critical notices (`hand_down`, `credential_captured`,
`credential_expired`, and `account_link_needed`) cannot be muted.

Team-owned data — team knowledge pages and all their revisions,
`workspaces/team/`, and `workspaces/agents/` (measured without following
symbolic links) — is also measured once a day.
Each time the team total passes another multiple of `team_step_gb` (5 GB by
default, 0 off), administrators receive one silent Inbox notice with the
category breakdown, and the **Status** page shows the latest breakdown as a
note (and warns if measurement falls behind). Lowering team storage below an
announced step resets the watermark so growing past it again announces anew.

Administrators can also change both steps, and the levels below, in
**Settings → Team → File Retention**; the next check uses them, without a
restart.

Each crossing is announced once, also across restarts. Someone whose data is
first measured at 16 GB gets one notice, for 15 GB. When stored data falls
below a step, for example after files were deleted from the person's folder,
and later grows past it again, that is a new crossing and is announced again.
If the manager has not measured a person's data for three days, the gateway
sends them no notice, because the total would be incomplete. Status checks
both processes' measurements and warns administrators when either is out of
date, identifying the gateway or manager and which log to check. New people
have time for the next daily check, and the first gateway check waits 15
minutes after startup. A folder that
cannot be fully read keeps the previous total and measurement time, so a
permission or filesystem failure cannot make a smaller total look current.
The sizes are
approximate: they count the stored text and files, not the space the
databases and the disk use to hold them. Like other notices, these appear
only in **Settings → Inbox**, not in a chat.

Administrators hear about the instance's storage on the
[Status page](features.md#status-page): the disk holding the instance
folder, the disk of each SQLite database when it is another one, and the
message server's stored messages when its account has a limit. A place
nearing its limit is a warning and one Inbox notice; nearly full is a problem
and another notice:

```yaml
gateway:
  storage_warnings:
    nearing_limit_percent: 80   # warning, and administrators are told
    nearly_full_percent: 95     # problem; must be above nearing_limit_percent
```

If a disk cannot be measured, Status reports that its free space is unknown
and asks administrators to check the folder's availability and permissions.
Other disks and the message server still show their results.

Status also watches four long-term growth and bloat thresholds, sending one
silent administrator Inbox notice when each threshold is entered (never
repeating across restarts or rechecks while the condition holds, and never
sending chat messages):

- **Large databases (10 GB and doublings):** when any SQLite database (file
  plus `-wal`) or PostgreSQL database reaches 10 GB, 20 GB, 40 GB, 80 GB, and
  so on, Status lists the 10 largest tables by bytes in **Technical Details**.
- **Large knowledge base:** when the knowledge base reaches 10,000 pages or
  1 GB of page and revision text (alongside a Status note listing pages with
  20 or more revisions).
- **Large transfer archives (`exports/` and `import/`):** when finished export
  and import folders combined reach 5 GB. Universal Agents never auto-deletes
  archive files in `exports/` or `import/`; the notice reminds administrators to
  delete finished backups they no longer need.
- **Uncompacted SQLite free pages:** when a SQLite database is still in
  `auto_vacuum=NONE`, exceeds 10 MB, and has more than 30% unused free pages,
  Status shows `assistant_cli.py storage compact` instructions.

The bundled NATS server sets no limit for stored messages, so the page notes
how much they take instead of a percentage; they are on the instance's disk.
When a server does set a limit for the account, the percentage counts the
bytes stored, not the space its streams set aside. Every stream sets its
whole limit aside when it is created: each team's message streams about
2.1 GiB at the default `transport.queues.max_bytes` (including 128 MiB for
`UA1_DLQ_<team>` via `transport.queues.max_bytes.dead_letter`), the installation's
temporary blob store (`OBJ_UA1_BLOBS`) 512 MiB by default
(`transport.queues.max_bytes.blobs`, with blobs kept for
`agent.blob_retention_days`, 7 days by default, or deleted immediately when
their last owner departs). Leave room for those.

The bundled NATS server takes as its room, each time the whole instance
starts, three quarters of the free space on the disk that holds its store plus
three quarters of what its stored messages take. It refuses every new or
changed stream while its streams set aside that much or more, and every new
message once its stored messages take more than that room. Until then the
streams it has keep taking messages, but adding a team and a start after a
change to the message stream settings fail. So Status also warns, with one
Inbox notice, when three quarters of that disk's free space and the stored
messages together is no more than what the streams set aside: the server would
refuse new streams after its next start. The warning names one amount to free
from other files on that disk. Removing messages does not help, because the
server counts its stored messages back into its room. It also says what each
team's streams set aside and which setting changes it
(`transport.queues.max_bytes`). It ends once the free space and the stored
messages come to 3% of the disk's size more than the server needs, so it does
not come and go as other files on the disk grow and shrink. If the server
already runs with too little room, Status also shows a problem, with its own
title once the server refuses new messages too. Freeing space does not end
that one: the server takes its room only when the whole instance (the
container, or `ua start`) starts, and a team-wide restart keeps it running
with the room it has. While the server refuses new messages, it takes them
again as soon as its streams store less than its room, for example once agents
take queued work. Any stream created without a size limit can store more than
all the bounded streams set aside. A start then takes new messages only if the
disk's free space is more than a third of what they store, which the warning's
amount to free may not reach, so both findings say that too.
An external NATS server gets neither finding, because its storage is not on a
disk the gateway can measure; give its account a limit, and Status shows the
percentage.

Each of the team's message streams also has a limit of its own. When one
holds `transport.queues.warn_at_percent` of its limit (80 by default), Status
shows a problem naming the team, what the stream holds and the setting to
raise, and administrators get one Inbox notice. For a team's dead-letter
stream (`UA1_DLQ_<team>`, sized by `transport.queues.max_bytes.dead_letter`),
the warning explains that set-asides are refused while it is full and
receivers hold refused messages until room returns. The warning ends once the
stream falls 3 percentage points below that level.

Administrators get a Status notice only when a check finds a problem the
previous check did not. A problem that goes away, or stays while another one
goes away, sends nothing.

### Upgrading from the single workspace folder

Earlier 0.9 releases kept everything in `<instance_root>/workspace`. Moving a
0.9 instance onto 0.11 requires upgrading through `v0.10.0` first (or using
[team transfer](team-transfer.md)); see [Upgrading](upgrading.md). On `v0.10.0`,
upgrading the configuration (`assistant_cli.py migrate-config --config
<instance_config.yaml>`, or the prompt on start) drops location settings that
still hold their old defaults and stops with an explanation if one was
customized. The MCP folder settings (`mcp.registry_dir`,
`mcp.hosting.definitions_dir`, `mcp.hosting.state_dir`) are dropped the same
way by the `v0.10.0` upgrade to instance configuration version 12
(`config.yaml` version 10); if you had moved those folders, move their
contents to `runtime/mcp-connections`, `runtime/mcp-hosting/definitions` and
`runtime/mcp-hosting/state` under the instance root, remove the settings, and
upgrade again. Files are never moved for you:
startup refuses to run while old-layout files remain and prints the exact
`mv -n` commands. Existing shared workspace content moves to
`workspaces/team/`, because nothing records which person each file belongs to;
people can move private items into their own folders afterwards. Stop the
instance, run the printed commands, and start again.

### Upgrading from 0.9: the presence and concurrency settings

The `v0.10.0` upgrades to instance configuration versions 13, 14, and 16
(`config.yaml` versions 11, 12, and 14) removed three retired 0.9 setting
groups:

- `transport.presence_max_age_seconds` (version 13 / `config.yaml` version 11):
  nothing uses the old presence stream any more, because agents announce
  themselves through the team's signed agent records.
- `agent.max_concurrent_top_level_tasks` (version 14 / `config.yaml` version
  12): worker pools decide how many tasks run at once.
- The obsolete `ua_attachments` object-store settings (`nats_object_bucket`,
  `nats_object_ttl_seconds`, `nats_object_max_bytes`, and `remote_copy_enabled`,
  version 16 / `config.yaml` version 14): attachments and long request or answer
  text now travel through the bounded `UA1_BLOBS` store sized by
  `transport.queues.max_bytes.blobs` and kept for `agent.blob_retention_days`
  after a request ends (or deleted immediately when the person departs).

Universal Agents 0.11 only upgrades in place from 0.10.x (`instance_config.yaml`
schema version 17 or newer, `config.yaml` schema version 15 or newer). Starting
0.11 directly on a 0.9.x or earlier file stops without modifying settings or
databases and tells you to run `v0.10.0` first (or move the team with
[team transfer](team-transfer.md)); see [Upgrading](upgrading.md). For 0.10.x
files, the container and desktop app upgrade `instance_config.yaml`
automatically at first start and keep a `.bak.v<version>` backup; services you
start yourself (`assistant_cli.py run-gateway` and the other `run-*` commands)
prompt in a terminal or name `assistant_cli.py migrate-config --config
<instance_config.yaml>`, and `strands_main.py --config <config.yaml>
--migrate-config --yes` migrates a generic `config.yaml` non-interactively. A
file of the current version that still names any retired setting is refused
with a message that names it; remove the line.

## Data Folders

A data folder is a folder outside the instance that agents can be given
access to, such as a shared reports folder or a read-only reference library.
Data folders are not configuration settings: an owner or administrator
registers and removes them while Universal Agents runs, and every process sees
the change without a restart. The list is kept in the access store, in the
manager database.

```text
/access folders add reports /srv/team-reports
/access folders add reference /mnt/reference --read-only
/access folders
/access folders remove reports
```

```bash
.venv/bin/python assistant_cli.py access folders add reports /srv/team-reports \
  --config <instance_root>/instance_config.yaml --by <your user id>
```

The Access page's **Files** tab and an approved TeamLead proposal can register
them too. Agents, grants and blocks name a folder `data/<name>`, never its host
path. The path must be an existing absolute folder (in Docker, the path inside
the container, so mount the host folder there first), and a folder that holds
or sits inside the instance root, `instance_config.yaml` or the secure
broker's credentials folder is refused, because grants and shell commands would
then reach control files and secrets. The same check runs again whenever a
process reads the list; a folder that fails it is left out and logged
(`event=data_folder_refused`).

With authorization on, agents reach a data folder only with a folder grant,
such as `/access grant agent-type:WebResearchAgent data/reports read`. A grant
on a folder covers everything below it, so a grant on `data/reports/2026` gives
only that part. File tools, `notify_user` attachments and shell or Python
commands in the code sandbox follow the same grants. With authorization off,
every registered data folder is open to agents: read-write, or read-only when
registered with `--read-only`. In OpenShell mode, sandboxes hold copies of
only the person's folder, `team/` and `agents/`, so code there does not see
data folders at all. See [Data folders](permissions.md#data-folders) for the
rules and [Files and folders](permissions.md#files-and-folders) for levels,
requests and blocks.

`tool_policy.data_folders` is removed: startup refuses a configuration that
still lists folders there and names the key. Delete it and register each
folder again with `/access folders add`, under the same name so grants that
name `data/<name>` apply to it. Data folders also replace the removed
`tool_policy.restrict_to_workspace` switch. `tool_policy.allow_web_search`
and `tool_policy.allow_shell_commands` are removed too, because web research
is part of internet access and shell tools are given with grants, and so are
the environment variables `TOOL_RESTRICT_TO_WORKSPACE`, `TOOL_DENY_PATHS` and
`TOOL_DENIED_PATHS`. Startup refuses each of them by name; see
[Removed settings](permissions.md#removed-settings).

## Defaults and example values

Omitted settings follow the defaults documented in `config.example.yaml`,
with these exceptions:

- `agent.default_team_id` does not adopt the example's `team_ua` identity.
  Each instance supplies its own team identity.
- `agent.external_mcp_servers` defaults to an empty list. The example's
  Crawl4AI connection requires explicit configuration and review.

Memory hydration supports `coremem`, `usermem`, and `domain_topic_recall`, in that
default order. `coremem` and `usermem` hydrate one compact line per fact (number,
text or `[summary]`, and human-readable date) without tags, metadata, or raw UTC
timestamps; agents read full text, tags, and metadata on demand with
`read_memory_facts`. Background summarization for long facts is controlled by
`agent.memory.review.fact_summary_min_chars` (default `400`, minimum `50`) and
`agent.memory.review.fact_summary_max_chars` (default `240`, minimum `20`,
maximum `4000`, must be less than `fact_summary_min_chars`). Configuration now rejects unsupported plugin ids in either
`agent.memory.plugins.order` or the plugin settings, even when an entry or the
plugin manager is disabled. Remove `user_profile_summary`, `team_profile_summary`,
`long_term_profile_full`, and `memory_graph_retrieval` from existing configurations.
They no longer have implementations and are no longer silently discarded. Stored
memories are unaffected.

The website now defaults to port `18090` for both listening and generated
links. If an existing deployment omitted its website ports and relied on the
former `18500` default, configure the desired port explicitly or update its
container and reverse-proxy routing.

## `instance_config.yaml`

Gateway commands and headless launch use the onboarded `instance_config.yaml`.
It owns durable non-secret settings such as:

- Message broker, server URLs, credentials, stream settings, and team id.
- Gateway request timeout and delivery policy.
- Manager and gateway storage backend choices.
- The instance root, from which every folder is derived.
- Tool settings that are not access, such as
  `tool_policy.scratch_retention_days` and
  `tool_policy.output_retention_days` (see
  [Saved tool output retention](#saved-tool-output-retention)).
- How long chat uploads are kept (`attachments.retention_days` of the internal
  website; see [Upload retention](#upload-retention)).
- Database record retention periods (`retention.quiet_scheduled_runs_days`,
  `retention.audit_history_days`, `retention.activity_events_days`,
  `retention.execution_records_days`, and
  `agent.schedule_workers.retention_days`; see
  [Database record retention and SQLite compaction](#database-record-retention-and-sqlite-compaction)).
- LLM and embedding defaults.
- Activity collector bind/base URL settings.
- Voice settings.
- Interactive app enablement and allowlists.
- Shared website host settings for docs, skills, and generated sites.
- Secure broker mode, bind settings, and credential-state directory.
- Deterministic execution profiles, controller policy, artifact paths, Kubernetes
  placement, and pinned SSH targets.
- Reviewed GitHub skill-installation scanner and quarantine limits.

`instance_root` is the only location setting. `agent.workspace_dir` and the
former per-file location settings (for example `workspace.skills_dir`,
`workspace.llm_override_path`, the website `sites_dir`, and the MCP folders
`mcp.registry_dir`, `mcp.hosting.definitions_dir` and `mcp.hosting.state_dir`)
were removed; see [Instance Folders](#instance-folders).

### One saved file, and when changes take effect

Every process reads the saved `instance_config.yaml` in the instance root.
The gateway's settings pages and configuration editor save settings there;
TeamLead saves model overrides in `control/LLM_OVERRIDES.yaml`. A change takes effect as
it says: "takes effect now" at once, "at each running agent's next turn" when
that agent starts its next piece of work (model settings for other agent types
or the team's default model), "after a manager restart" (or gateway, or
team-wide) after that in-app restart, with no container restart. On an in-app
restart the launcher recomputes the environment variables it derived from the
saved file. It keeps the variables you set yourself (environment, `team.env`,
Docker secrets): such a variable, for example `LLM_MODEL_ID`, keeps overriding
the saved setting until you remove it. The Docker bundle adds its own NATS and
PostgreSQL details in memory and never writes them to the file.

Concurrent settings saves never overwrite a file changed since they read it.
If a save or backup restore asks you to reload, the newer settings were kept;
reload and reapply your edit. Open configuration editors from an earlier
version must reload before saving. Stop runtime writers before hand-editing
`instance_config.yaml` outside the browser, since external editors do not
share the application's file lock.

Model overrides need no restart. A change explicitly targeting TeamLead's own
type applies to it immediately. Changes to another type or the workspace default
reach affected running agents at their next turn, including TeamLead when it
inherits the default. New agents read them at startup. In an agent-type override,
omit a field to inherit its default; set an optional field to `null` to clear it.
For example, `reasoning_summary: null` disables an inherited summary even when
the entry does not name a provider or model. This applies with failover on or off.

### Time zone

`user.timezone` (an IANA name such as `America/Chicago`, asked during
onboarding) is the instance time zone:

- The launcher sets `TZ` to it for itself and every process it starts, so log
  times and local clocks use it. A `TZ` you set in the container's environment
  overrides it for all of them. An unknown name makes the C library fall back
  to UTC without an error, so check the launcher's
  `event=process_timezone` line.
- Requests without a person's own time zone, and cron schedules the runtime
  creates without a person, use it (`DEFAULT_REQUEST_TIMEZONE` overrides it
  for those). A person's own schedules run in the time zone of their profile;
  see [Time zones](scheduled-workers.md#time-zones).

## `team.env`

`launch.secrets_source` in `instance_config.yaml` (or in a base
`config.yaml`, as the starting value for onboarding) says where secrets come
from:

- `env_file` (default): onboarding writes secrets and generated internal
  credentials to `team.env` (`launch.env_file_path`), and the launcher reads
  it.
- `environment`: secrets come only from environment variables and Docker
  secrets (`<NAME>_FILE`). Onboarding writes no `team.env`, generates nothing,
  and lists any required secret the environment lacks; the launcher reads no
  env file and warns once if a `team.env` is still present.
  `launch.env_file_path` must then be empty. See
  [Secrets from the Environment](docker.md#secrets-from-the-environment).

With `env_file`, use `team.env` for secrets and generated internal credentials
(model keys are saved with `/auth model` instead; see below):

```dotenv
POSTGRES_DSN=
TELEGRAM_BOT_TOKEN=
DISCORD_BOT_TOKEN=
TWILIO_ACCOUNT_SID=
TWILIO_AUTH_TOKEN=
TWILIO_WHATSAPP_FROM=
SECURE_TOOL_BROKER_TOKEN=
ACTIVITY_COLLECTOR_USER_TOKEN=
ACTIVITY_COLLECTOR_ADMIN_TOKEN=
```

`SECURE_TOOL_BROKER_TOKEN` is the secure tool broker's secret. The supervisor
gives the broker that value and every other process its own token made from
it, so the broker knows which process is calling; the broker never accepts the
plain value. A gateway or agent started by hand makes its own token at start.
Who a task works for is proven by protocol 1 authority tokens signed with the
gateway's and team services' host certificates (managed automatically by the
installation authority), so no signing keys belong in `team.env` or Docker
secrets. See
[Tool access and account links](permissions.md#tool-access-and-account-links)
and [Upgrading](upgrading.md).

Every secret can also come from a Docker secret file: set `<NAME>_FILE` to the
mounted file instead of setting `<NAME>`. A secret file beats a `team.env`
value. [Docker](docker.md#useful-environment-variables) lists the supported
names.
See [Model Providers](model-providers.md) for the complete provider matrix.
For ChatGPT/Codex OAuth-backed model access, see
[OpenAI Codex OAuth](auth/openai-codex.md) for file-backed Codex CLI and Docker
token setup.
For xAI account OAuth-backed Grok access, see
[xAI Grok OAuth](auth/xai-oauth.md). Device login writes rotating credentials
to an instance-owned auth store rather than `team.env` or YAML.

When the external adapter host is enabled, also set
`ADAPTER_HOST_AUTH_TOKEN` (or `ADAPTER_HOST_AUTH_TOKEN_FILE`) to a random value
of at least 32 characters. Keep the value out of YAML.

## Public URLs and Reverse Proxies

`network.public_origin` is the shared browser-facing scheme and hostname for
the website and secure broker. It cannot contain a path. The service-specific
public ports control whether generated links append a port:

- `interactive_apps.plugins.builtin.internal_website.settings.public_port: null` uses the public origin
  as-is for Web Chat, docs, assets, and generated sites.
- `security_layer.broker_public_port: null` uses the same origin for generated
  `/auth/...`, `/credential-collection/...`, and `/account-link/...` broker links.
- Bind ports remain the private listener ports used by Docker or a reverse
  proxy and do not need to match public ports.

An explicit `null` is different from omitting either public-port field. Omission
uses that service's default public port, while `null` keeps the shared origin
unchanged. Generated instance and bundled runtime configs preserve this
distinction.

For Traefik routing, Docker Swarm labels, first-onboarding behavior, and the
supported public broker route split, see
[Reverse Proxy and Docker Swarm](reverse-proxy.md).

## Storage

Independent instances must use separate PostgreSQL schemas or databases.
Separate instance folders do not isolate records kept in the same schema.

Storage can be SQLite or Postgres. Postgres-backed instances should keep DSNs in
`team.env` or process env instead of `instance_config.yaml`.

Each active Universal Agents process keeps at most 1 idle PostgreSQL connection
per configured DSN (and at most 4 idle connections total across all DSNs), and
closes idle connections automatically after 45 seconds without use. The bundled
PostgreSQL server starts with `max_connections=200`. When sizing
`max_connections` on an external PostgreSQL server, budget up to 1 idle
connection per active process per distinct DSN plus peak concurrent bursts.

Check:

```bash
.venv/bin/python assistant_cli.py chat \
  --config <instance_root>/instance_config.yaml \
  --env <instance_root>/team.env
```

If storage fails, inspect `POSTGRES_DSN`, `STORAGE_BACKEND`, and any configured
manager or gateway storage blocks.

## Moving memories to a new instance

To move a whole team (settings, people, access, schedules, credentials and
pinned memory) to a fresh instance, use the team transfer instead:
[Moving a team to a fresh instance](team-transfer.md). Upgrading the instance
you have needs neither ([Upgrading](upgrading.md)). The commands below move
only pinned memories, and also read instances older than the team transfer.

`assistant_cli.py memory export` and `memory import` copy pinned memories from
an old instance to a new one: the team's memory (`coremem`, the facts every
agent sees) and each person's memory (`usermem`). Derived summaries of long
facts are not included; the new instance builds its own. Both work on SQLite
or PostgreSQL.

You run both commands with the new version. The export only reads the old
instance, and the old instance may run an earlier version:

- It needs only the old database. Name it with `--sqlite <path>` or
  `--postgres-dsn-file <file holding the connection string>`, or give the old
  `--config <instance_config.yaml or config.yaml>` and the export finds the
  database the way the old version did. Earlier versions kept it at
  `<old root>/workspace/dbs/task_history.db`; this version keeps it at
  `<root>/dbs/task_history.db`. The export looks in both places and stops if it
  finds none or both.
- It reads nothing else from the old configuration except the instance name,
  so settings this version removed do not matter.
- The team id comes from the stored team memory. If the database holds team
  memory for several teams, the export asks for `--team-id`. A name or team
  id it cannot tell is written as null in the file; `--instance-name` sets the
  name.
- It never changes the old database, so a read-only copy or mount works, and
  the old instance can keep running. Facts added after the export are not
  moved, so stop the old instance first if people still use it.
- With no choice flags it exports the team's memory and every person's;
  `--team`, `--person <id>` (repeatable) or `--all-people` narrow it. People
  removed from the team are left out, because their memories are held only
  until deletion. Earlier versions did not record removed people, so everyone
  is exported from them.

### With Docker

1. Before you stop the old instance, list its people: an administrator sends
   `/user list` in chat. Note each person's id (for example `usr_old123`).
2. Onboard and start the new instance on its own data volume, sign everyone in
   once, and list its people the same way with `/user list`. Starting the new
   gateway also records its people, which the import checks ids against.
3. Export with the new image, with the old data volume mounted read-only at
   `/old` and the new one at `/data`. Point `--config` at the old
   `instance_config.yaml` (in a subfolder if the old container used
   `TEAM_INSTANCE_ROOT`). The configuration records paths under `/data`; the
   export reads them under `/old`.

   ```bash
   docker run --rm --entrypoint python \
     -v <old-data>:/old:ro -v <new-data>:/data \
     <new-image> -m assistant_cli memory export \
     --config /old/instance_config.yaml --out /data/memories.json
   ```

   For PostgreSQL, give the connection string as a file and run the container
   on a network that reaches the old database server (for example the old
   Compose network):

   ```bash
   docker run --rm --entrypoint python --network <old-network> \
     -v <new-data>:/data -v <secrets>/postgres_dsn:/run/secrets/postgres_dsn:ro \
     <new-image> -m assistant_cli memory export \
     --postgres-dsn-file /run/secrets/postgres_dsn --out /data/memories.json
   ```

   The export prints the database it read, the team id and how many facts it
   wrote for each person id.
4. Check the import in the new container with `--dry-run`, which changes
   nothing. Map each old person id to the new one with `--map-person OLD=NEW`
   (repeatable); a person whose id is the same in both instances needs no
   mapping.

   ```bash
   docker exec <new-container> python -m assistant_cli memory import \
     --config /data/instance_config.yaml --in /data/memories.json \
     --map-person usr_old123=usr_new456 --dry-run
   ```

5. Run the same command without `--dry-run`, then delete the file:
   `docker exec <new-container> rm /data/memories.json`.

`python -m assistant_cli` works whether or not the image keeps its Python
source files. `--entrypoint python` is needed for `docker run` because the
image's entrypoint accepts only `run`, `onboard` and `onboard-web`.

### Without Docker

```bash
.venv/bin/python assistant_cli.py memory export \
  --config <old_root>/instance_config.yaml --out memories.json
.venv/bin/python assistant_cli.py memory import \
  --config <new_root>/instance_config.yaml --in memories.json \
  --map-person usr_old123=usr_new456 --dry-run
```

Then run the import again without `--dry-run`. If the old configuration cannot
be used, name the database instead, for example
`memory export --sqlite <old_root>/workspace/dbs/task_history.db --out memories.json`.

Rules the import follows:

- **People.** Person ids differ between instances. `--map-person OLD=NEW`
  (repeatable) says whose memory each old person's becomes. A person without a
  mapping keeps the same id only if the new instance's people records list them
  and they were not removed. Otherwise their facts are refused and listed.
  Mapped ids are checked against those records once the new gateway has
  started.
- **Team.** The team memory goes to the new instance's team, or to
  `--team-id <team>`.
- **Repeats.** A fact whose text is already in the same memory for the same
  owner is skipped, so running the import again is safe.
- **Limits.** The new instance's limits apply (`agent.memory.coremem.max_facts_per_team`,
  `agent.memory.usermem.max_facts_per_user` and the tag and metadata limits).
  Facts that do not fit are reported, not dropped silently. Facts whose end time
  has passed are skipped.
- **History.** Each imported fact is recorded as created by the memory import,
  with the original author and creation time kept in its metadata under
  `imported_from`.

The import prints counts per team and person and lists every fact it did not
import with the reason. It exits with status 1 when any fact was refused or did
not fit.

The export file is JSON (`format: universal-agents-pinned-memory`,
`schema_version: 1`). It holds the old instance's name and team id (null when
unknown) and each fact's text, tags, metadata, start and end times, author and
times, and its person id for personal facts. It holds no
secrets and no conversation, task or chat ids from the old instance. It does
hold people's memories, so it is written readable only by you and never over an
existing file: keep it private and delete it after the import.

## Message Broker

The manager, gateway, and spawned agents communicate through NATS with
JetStream-backed delivery where configured. Verify:

- `NATS_URL` or `NATS_SERVERS` points to reachable NATS servers. Any
  non-loopback NATS endpoint **must** use `tls://` — plaintext `nats://` to
  another host is refused at startup before any upgrade or connection runs
  (loopback `127.0.0.1`, `localhost`, and `::1` remain allowed on `nats://`,
  and mixing plaintext loopback entries with `tls://` entries in one server
  list is refused). When your external NATS server uses a private CA
  certificate, set `transport.tls.ca_cert_path` (or `NATS_TLS_CA_CERT`) to the
  PEM CA bundle; for mTLS also set `transport.tls.client_cert_path` and
  `transport.tls.client_key_path` (or `NATS_TLS_CLIENT_CERT` /
  `NATS_TLS_CLIENT_KEY`). Relative certificate paths are resolved from the
  instance folder. If processes connect over plaintext loopback
  (`nats://127.0.0.1:4222`) to a member of a NATS cluster, set
  `no_advertise: true` in that server's cluster block (or switch every server
  to `tls://`), because the runtime closes plaintext loopback connections if
  the server advertises non-loopback peers.
- Shared username/password NATS login (`NATS_USER`, `NATS_PASSWORD`, their
  `*_FILE` forms, `NATS_CREDENTIALS_FILE`, and
  `transport.nats_user`/`transport.nats_password`/`transport.credentials_file`)
  was removed in 0.10. Startup (both bundled and external NATS) refuses to run
  before modifying disk state if any retired variable or field is still set;
  remove them from `team.env`, your Compose file or Docker secrets, and
  `instance_config.yaml` (instances upgrading from 0.9.x must upgrade through
  `v0.10.0` first so its automatic 0.9-to-0.10 cleanup completes). Every
  process now authenticates in **NATS operator mode** with its own short-lived,
  least-privilege NATS user JWT issued by the installation authority.
- The bundled local NATS server runs strictly in operator mode. On first start,
  the launcher creates and stores the operator, account, account-signing, and
  system-account NKeys under `trust/authority/` (mode `0600`, directory `0700`)
  and writes the server's operator-mode configuration (`operator.jwt`,
  `FULL` resolver with preloaded installation and system account JWTs) into
  `<nats service root>/auth/` (mode `0600`). No secrets appear on the
  `nats-server` command line, and no shared `credentials.json` is generated.
  Later starts reuse those keys. Delete `trust/authority/` only while every
  runtime process is stopped (doing so creates a new installation identity).
- For an external NATS server (`TEAM_LOCAL_NATS_ENABLED=false`), configure the
  server in operator mode and run
  `python -m assistant_cli nats external-account-setup --config <path> --account-public-key <A...>`
  to create or import the installation's account signing key under
  `trust/authority/nats-account-signing.json` (mode `0600`, with no operator
  key on the instance) and print the exact account settings and partition
  mappings to install in your external operator. See
  [Message host trust](docker.md#message-host-trust) in the Docker guide.
- Bundle mode runs the bundled NATS service unless `TEAM_LOCAL_NATS_ENABLED=false`
  is set in `team.env` or the container's environment, for an external NATS
  deployment. With the bundled service on, it replaces `NATS_URL` and
  `NATS_SERVERS` with its own address.
- The NATS account applies the partition mappings, which put every agent's
  inbox, control queue and live control address in one of its team's
  partitions. The bundled server's installation account JWT carries them at
  every start, at the instance's partition count (`transport.queues.partitions`,
  96 unless chosen otherwise). An external server's operator adds them inside
  the installation's account JWT (printed by
  `assistant_cli nats external-account-setup`); the installation authority's
  refusal also prints the three lines at the instance's count. Before it
  serves, the installation authority checks each line at the instance's count
  on the server its connection is on, and otherwise stops the start
  (`event=installation_authority_start_refused`) naming the lines that are
  missing or wrong.
- `transport.nats.credential_lifetime_seconds` sets how long each issued user
  JWT lasts (default `900` seconds, or 15 minutes; valid range `60` to `86400`
  seconds), including bootstrap join credentials. Hosts renew and rotate their
  JWT in place before expiry. On the bundled server, the installation authority
  revokes a retiring or departing host's NATS key immediately via
  operator-signed account claims (`$SYS.REQ.CLAIMS.UPDATE`) and notifies
  `team_services` through the signed `trust/nats-revocations.json` signal; on
  an external server without an operator key, partition handovers wait out this
  lifetime plus the clock tolerance before another host takes the partition.
  This setting belongs to the installation and is not carried by team transfer.

When NATS goes away while the team runs, every process keeps trying to
reconnect, two seconds apart, for as long as the outage lasts, and picks up
its work again when NATS returns. Nothing needs restarting. While a process is
reconnecting it counts as not connected. A chat message or command sent then
waits up to 10 seconds for the connection; if NATS is still away, it is not
kept for later, and the person is told it was not sent and to send it again in
a moment. Only a message sent at the very moment the connection drops can
still be held and delivered when NATS returns. A process that starts while
NATS is unreachable waits about two minutes for it and then stops with an
error.

If a process's NATS connection closes for good, for example because the server
refuses its login twice in a row, the process logs why
(`event=nats_closed_unexpected`, then `event=agent_nats_close`,
`gateway_nats_close`, `installation_authority_nats_close` or
`team_services_nats_close`), stops and exits with code 1 so its supervisor
restarts it (in the Docker bundle, the container stops and its restart policy
starts it again). If its cleanup hangs, it is stopped after 45 seconds. Check the
NATS login settings above when this repeats.

Every durable consumer is an authority-owned pull consumer on the team's
protocol 1 streams: an agent asks for its next message when it can act on it,
and workers of one type share one pool queue and ask for a task only while they
are free, so a busy worker never holds tasks another worker could run. The
runtime requires NATS Server 2.15.1 or newer (see "Surviving a power loss");
the bundled image pins that release.

### Surviving a power loss

Once the runtime has accepted a message or sent one, a power loss does not undo
it:

- The managed local NATS server writes every confirmed message to disk before
  it confirms it (`jetstream { sync_interval: always }`). It also accepts the
  longest credentials hosts will use: its `max_control_line` is 69,632 bytes
  (the message contract's largest credential, 65,536 bytes, plus 4,096 bytes
  for the rest of the connection line). Its private configuration file gets
  both settings on every start.
- An agent's own records (its tasks, conversations, status and storage use)
  reach the disk before the agent sends any message or acknowledges one.
  Every other database the runtime writes, the secure tool broker's credential
  catalog included, is on the disk when each commit returns.

This needs storage that really writes to the disk when asked: a local disk, or
a network share that passes those requests on to its disk. A share that
confirms them early makes the guarantee void. It applies to both the databases
(`/data/dbs`) and the message server's store (`/data/services/nats`); see "Keep
the databases on local disk" in the Docker guide. With
`transport.storage: memory`, queued work is lost whenever the NATS server
restarts, and the runtime logs a warning (`nats_streams_in_memory`).

An external NATS server needs the same two settings and version 2.15.1 or
later. The values come from `contracts/messages/v1/generated/transport.json`
(`server`, and `limits.max_credential_bytes` plus 4,096 bytes). The runtime
logs an error at start when the bundled server is older than 2.15.1.

What it costs, measured on a local container disk where one flush takes about
4 ms:

- A short agent task takes about 10 ms longer (about 100 ms instead of
  90 ms): its records are flushed a few times per task rather than at each of
  its roughly 30 commits.
- Each confirmed message, and each acknowledgement, on the managed NATS server
  takes about 4 ms instead of 0.1 ms. With 16 senders at once, one stream
  confirms about 200 messages per second.

On slower storage these grow with the time one flush takes. A commit or flush
that takes longer than a second is logged (`sqlite_commit_slow`,
`sqlite_flush_slow`). If the disk refuses a flush, the agent stops sending and
acknowledging messages and logs `sqlite_flush_failed_sending_stopped`: a retry
could wrongly report success. Fix the disk and restart the runtime; agents then
recover from what is on the disk, and NATS delivers again what they had not
acknowledged.

## Worker pools

Delegated tasks wait in their worker type's shared queue until a free worker
takes one. The runtime starts workers while tasks wait and no worker is free, up
to each type's pool size, and workers leave again after their idle time. One
pool size per type covers delegated and scheduled work.

```yaml
agent:
  worker_pools:
    enabled: true                     # Start workers automatically for waiting delegated tasks.
    default_max_workers_per_type: 4   # Pool size until TeamArchitect sets another.
    max_workers_per_type_ceiling: 16  # Most workers of one type; TeamArchitect cannot go above it.
    max_total_workers_per_team: 32    # Most workers of the team, however they were started.
    max_launches_per_type_per_hour: 60 # Most starts of one worker type in an hour.
    scale_up_wait_seconds: 20         # A task waiting this long with no free worker starts another.
    start_failure_backoff_seconds: 10 # Initial wait after a failed worker start; doubles per consecutive failure (max 3600).
    start_failure_max_backoff_seconds: 600 # Longest wait between failed-start retries; capped by the one-hour failure memory (3600).
```

A worker that fails to start, or stops before it is ready, counts as a failed
start of its type. Starts the runtime stopped itself, for example during a
restart, starts ended because someone changed a schedule or the agent
definition at that moment, starts stopped by a schedule's own startup timeout
when it is shorter than the type's (`schedule_startup_timed_out`: the
schedule's setting is the cause), and failures an older release recorded
without a reason or with its error text do not count. The next start of a type
waits `start_failure_backoff_seconds` (10 seconds by default) after a failure,
twice as long after each further failure in a row, up to
`start_failure_max_backoff_seconds` (10 minutes by default, capped at 3600
seconds by the one-hour failure memory), and only one start is tried at a time; a start that
stopped responding for several minutes no longer holds the next one, but still
takes a pool slot (it is named as hung for an hour, then counted only among the
workers whose state cannot be checked). A worker of the type that becomes
ready resets the wait. A type whose workers keep crashing is
tried about 11 times in its first hour instead of reaching
`max_launches_per_type_per_hour`. When two starts in a row fail while tasks
wait, TeamArchitect gets a review and administrators get an Inbox notice; both
name the failure. A single failure only delays the next start. A start refused
by `max_launches_per_type_per_hour` opens that review and notice at once; when
no start failed, they point at why workers of the type start so often, for
example workers that stop soon after they become ready. A start the runtime
refuses before it begins, for example because the agent definition cannot be
read, opens them on the second refusal in a row, and is tried again on every
pass until the cause is fixed. So does a worker type whose queue the NATS
server refuses to create, for example because the work stream has reached its
consumer limit; a timeout or a temporarily unavailable NATS server is only
logged. The review and the notice say where to look for each kind of failure.

TeamArchitect sets pool sizes itself inside the ceilings, for a while or for
good, when it reviews a pool at its limit or a model provider that keeps
refusing calls. For workers that cannot start, a pool size does not help:
TeamArchitect reports the failure to administrators. Administrators get an
Inbox notice of each change and of problems that keep coming back. Only an operator changes the
ceilings. The full list of settings, with comments, is in `config.example.yaml`.

When upgrading from 0.9.x through `v0.10.0`, the configuration upgrade step
(instance configuration version 11, `config.yaml` version 9) moves
`agent.schedule_workers.max_total_workers_per_team` and
`max_launches_per_type_per_hour` to `agent.worker_pools` when they were changed
from their defaults, and drops `max_auto_workers_per_type`,
`max_auto_workers_per_team` and `agent.delegation_assurance`. Finish in-flight
delegated work before upgrading: the earlier release's pickup checks are not
carried over.

## Deterministic execution

`execution_control` configures immutable code jobs and managed services. The
controller stores source, build, revision, occurrence, lease, and service state
outside the agent process. Use a manager schedule for work that needs reasoning.
Use an execution job for fixed Python or single-file Rust code.

An OpenShell profile names the exact sandbox and toolchain. A Kubernetes profile
must specify a runtime image pinned by sha256 digest, artifact helper, namespace,
service account, and artifact PVC. If the program writes state that must survive
pod replacement, configure a different `kubernetes_workload_pvc_name`. The
container receives that volume at `UA_DATA_DIR=/ua/data`; it never receives
write access to promoted artifacts.

For Kubernetes deployments, mount `<instance_root>/state/execution_artifacts`
on the controller so it refers to the same bytes as the profile's artifact PVC.
Set `execution_control.kubernetes.network_policy_enforced: true` only after the
namespace enforces the `universal-agents.io/network` labels.

Brokered SSH is disabled by default (`execution_control.ssh.enabled: false`)
and also requires `execution_control.enabled: true`. Operators control where
the broker may connect and what administrators may delegate:

- **Network guardrails:** `execution_control.ssh.denied_cidrs` blocks loopback,
  unspecified, link-local, cloud metadata (`169.254.0.0/16`, `fe80::/10`,
  `fd00:ec2::254/128`), and their IPv4-mapped IPv6 forms by default (in
  containers, add the host gateway IP here as well). Setting any entry in
  `allowed_cidrs` or `allowed_domains` switches SSH to allowlist-only mode;
  resolved addresses are checked before `ssh-keyscan` or `ssh` runs.
- **Delegation and bootstrap limits:** `max_delegation_ttl_seconds` (default
  `7200`) caps how long an administrator-approved session delegation can stay
  active. `allow_password_bootstrap` (default `false`) gates one-time
  administrator-approved password login (`enroll_execution_ssh_key`) used to
  install a Sealbox SSH public key on a fresh host before permanently latching
  off password bootstrap for that host. Administrators can also approve named
  broker-owned secret recipes (such as `tailscale_up`) independently of
  unrestricted broker `sudo` (`allow_broker_sudo`), so a recipe-only delegation
  can run approved recipes while refusing free-form root commands. To prevent
  remote-account shell or file writes from intercepting broker `sudo`
  authentication, recipe-only delegations (`allow_broker_sudo: false`) cannot be
  combined with `allow_commands`, `allow_typing`, or `allow_workspace_transfer`
  on the same session; run key bootstrap and recipe-only setup before granting
  shell or upload access on that remote account and rotate bootstrap passwords
  afterward.
- **Operator-pinned disk-key targets:** Each `execution_control.ssh.targets`
  item pins the host, port, username, host-key algorithm and fingerprint, the
  id of its key material (`credential_binding_id`), identity file, and
  known-hosts file. Keep key files outside `workspaces/`. An optional
  `remote_persistent_session_name` uses remote `tmux` for explicit reattachment
  after a local broker restart.
- **Administrator-enrolled Sealbox targets:** Administrators can also enroll
  hosts dynamically through TeamLead's staged approval workflow using
  Sealbox-backed `ssh_private_key` and `ssh_host_bootstrap` credentials. The
  broker pins the host's Ed25519 fingerprint, keeps all keys and ephemeral
  `ssh-agent` sockets inside the broker process, scrubs touched secrets from
  all outputs and transcripts, and lets administrators review capabilities
  (distinguishing unrestricted broker `sudo` from named secret recipes), revoke
  hosts, or terminate live sessions immediately in **Settings → Tasks → Brokered
  SSH**.

Execution revisions accept non-secret environment entries only. Names beginning
with `UA_` are reserved. A revision that names credentials
(`broker_capability_binding_ids`) is refused, because secret injection into
deterministic workloads is not installed.

With authorization on, the execution controller checks access with the same
Cedar evaluator and access store as the agents (`authorization.cedar_binary_path`
and the manager storage). Each job, service and SSH session records who allowed
it; see [Features](features.md#deterministic-code-and-managed-services) for who
decides what. A profile with `backend: local` runs code on the controller host
outside any sandbox, so a job on it also needs the job's agent type and person
to hold lasting `full` access to `code:unconfined`, checked when the job is
turned on and before every run
([Shell and Python code](permissions.md#shell-and-python-code)).

Jobs, services and SSH sessions saved before access model 2 name approvals from
the removed permission store. The controller refuses to start while any remain
(`reason_code=old_execution_records_present`). With Universal Agents stopped, run
`assistant_cli.py execution-retire-old-records --config <instance_config.yaml>`.
It disables those jobs, sets those services to stopped (the controller stops their
workloads when it starts) and makes those SSH sessions unusable. Turn jobs on
again and restart services through TeamLead; a service needs a new approval.

## LLM and Embeddings

Non-secret model defaults belong in config:

- `llm.provider`
- `llm.model_id`
- provider-specific non-secret settings under `llm.openai_codex` and
  `llm.xai_oauth`
- OpenAI API-compatible base URL used by `llm.provider: litellm`
- embedding provider/model/api-base/dimensions

Model keys never go in config. Administrators save every model key (the
OpenAI-compatible endpoint, the embedding service, OpenAI, Anthropic, Gemini
and xAI) with `/auth model`,
which tests each key before storing it in the secure broker; agents use a
saved key on their next request, without a restart. These environment
variables override a saved key while they are set, and `/auth model` shows
when they do:

```dotenv
LITELLM_API_KEY=
EMBEDDING_API_KEY=
OPENAI_API_KEY=
GEMINI_API_KEY=
ANTHROPIC_API_KEY=
XAI_API_KEY=
```

See [Model Keys](model-providers.md#model-keys).

Fresh onboarding uses OpenRouter at `https://openrouter.ai/api/v1` and
pre-fills DeepSeek V4.1 Flash as `deepseek/deepseek-v4.1-flash`. In Universal Agents,
`llm.provider: litellm` is equivalent to selecting the OpenAI API-compatible
runtime path; a separate LiteLLM proxy is optional, not required.

Cross-provider model failover is disabled by default and starts with an empty
fallback list. Configure `llm.failover.fallbacks` and explicitly set
`llm.failover.enabled: true` only when automatic switching is appropriate for
the instance. Explicit model changes in `control/LLM_OVERRIDES.yaml`
supersede any active failover lease.

For `llm.provider: xai-oauth`, omit `llm.model_id` to use `grok-4.5` and run
`assistant_cli.py xai-oauth-login --config <instance_config.yaml>` to populate
the instance-owned auth store. `XAI_OAUTH_ACCESS_TOKEN` and its `_FILE` form
are ephemeral overrides; `XAI_API_KEY` belongs to API-key workflows and is not
accepted by the OAuth provider.

### Prompt caching

Provider prompt caching is enabled by default under `llm.prompt_caching` and
can also be overridden per agent type under
`agent_types.<AgentType>.llm.prompt_caching`:

- `llm.prompt_caching.enabled` (default `true`): enables provider prompt
  caching. Cold one-shot internal calls (cold conversation compaction, turn
  summaries, skill semantic review, and model/tool probes) always opt out of
  caching; when `agent.conversation_compactor.options.warm_compaction_enabled`
  is `true`, interactive compaction can reuse the live conversation's cached
  prefix.
- `llm.prompt_caching.strategy` (default `"auto"`): selects Strands'
  cache-point placement strategy (`"auto"` or `"anthropic"`).
- `llm.prompt_caching.ttl` (default `"auto"`): sets cache lifetime (`"auto"`,
  `"5m"`, or `"1h"`). Cache lifetimes apply to Anthropic, Bedrock, and LiteLLM
  Claude routes; OpenAI and xAI routes use content-derived cache routing keys
  only. In `"auto"` mode, interactive team-lead turns use `"1h"` and workers,
  scheduled runs, and maintenance agents use `"5m"`. Note that on Anthropic
  and Bedrock, a 1-hour cache write costs more per write than a 5-minute write
  when interactive turns are spaced more than an hour apart; set `ttl: "5m"`
  or `enabled: false` if that does not fit your usage. If a route rejects
  `ttl: "1h"`, the runtime falls back to `"5m"` (and omits `ttl` if `"5m"` is
  also rejected) for that model in the current process and logs
  `event=prompt_cache_ttl_rejected`.
- `llm.prompt_caching.upkeep_reasoning_effort` (default `"low"`): caps
  reasoning effort on background maintenance calls (conversation compaction,
  turn summaries, and `MemReviewAgent` runs) to `"low"` or `"medium"`, or set
  `"off"` for no cap.

For providers that accept `prompt_cache_key` (OpenAI, xAI, and compatible
LiteLLM routes), the key is derived using an instance-local HMAC secret stored
in `trust/prompt-cache-scope.key.json` (mode `0600`) so raw person IDs are never
sent to the model provider. Repeated requests from the same person and agent
type intentionally share the same pseudonymous routing key so provider caches
stay warm; set `llm.prompt_caching.enabled: false` if you do not want a provider
to link turns by a pseudonymous cache key.

### Optional System 1 reflex tier (`llm.system1`)

Universal Agents can optionally use a fast, non-reasoning reflex model under
`llm.system1` for low-latency background and helper tasks without changing the
main reasoning model. This tier is strictly optional and fail-open: startup and
normal turns never require it, every call runs without prompt caching, and any
timeout or model error falls back cleanly to deterministic behavior.

- `llm.system1.enabled` (default `"auto"`): `"auto"` activates System 1 only
  when `provider` and `model_id` are configured, `"on"` enables it when
  configured, and `"off"` disables it completely.
- `llm.system1.provider` and `llm.system1.model_id` (default `null`): choose a
  fast non-reasoning model such as `gpt-4o-mini`, `gpt-4.1-mini`,
  `claude-haiku-4-5`, or `gemini-2.5-flash-lite`. Mandatory-reasoning model
  families (`o1`, `o3`, `o4`, `deepseek-r1`, `qwq`) are automatically disabled
  fail-open so reflex calls stay fast and predictable.
- `llm.system1.timeout_ms` (default `500`, range `50`–`30000`): hard timeout in
  milliseconds for pre-turn ambiguity routing hints (attached only in Layer 4
  so prompt-cache prefixes stay stable). The router skips the call in 0 ms when
  explicit thread reference chips are attached, the turn answers a pending
  clarification question, the task is a resumed turn, the message matches the
  active topic, no background efforts or candidate threads exist, or System 1
  is off or bypassed for personal-model isolation; other messages with
  background candidates can wait up to `timeout_ms` before failing open.
- `llm.system1.post_turn_timeout_ms` (default `2500`, range `100`–`60000`): hard
  timeout in milliseconds for off-critical-path post-turn semantic tagging and
  chatter triage after a reply has already been finalized.
- `llm.system1.worker_compression_timeout_ms` (default `2500`, range
  `100`–`60000`): hard timeout in milliseconds for summarizing oversized
  offloaded worker responses into a compact executive digest with coverage and
  omission notes. If it times out or fails, the runtime keeps the deterministic
  head+tail preview and the full saved artifact remains readable via
  `inspect_tool_result_artifact` and `forward_subtask`.

When configured, System 1 also enriches person-to-TeamLead (`human_lead`) turns
asynchronously after reply delivery with semantic topic tags and chatter triage,
alongside deterministic zero-LLM structural turn tags written for `human_lead`
turns and terminal delegated worker outcomes (`lead_worker` turns linked to the
parent turn; `worker_peer` and `system_automation` turns skip personal tagging).

**Personal-model and key isolation:** turns belonging to a person who configured
their own model (`/auth model me`) or who uses a personal key without team-key
access (`may_use_team_keys: false`) automatically bypass the team's
`llm.system1` model and use deterministic local paths instead.

### Conversation history and batch compaction

Conversation history is projected from durable storage as native alternating
`user` and `assistant` messages so earlier turns stay unchanged across turns
and provider prompt caches remain warm. Rather than rewriting turns from full
text to summaries on every turn, long threads compact in batches when active
conversation history crosses a clarity ceiling:

- `agent.conversation_compactor.type` (default `"llm_summarizing"`): selects
  the compaction strategy (`"llm_summarizing"`, `"heuristic_sliding_window"`,
  or `"noop"`). Because `"llm_summarizing"` is the default when a model is
  configured, long conversations make an extra model call whenever a compaction
  batch runs (reusing the live prompt cache when warm compaction is eligible,
  or falling back to a cold structured call and then to deterministic heuristic
  compaction if the call fails or times out). Set `"heuristic_sliding_window"`
  (or `CONVERSATION_COMPACTOR_TYPE=heuristic_sliding_window`) if you want
  strictly deterministic local compaction with no extra model calls, or
  `"noop"` to disable compaction.
- `agent.conversation_compactor.options.workload_profile` (default `"chat"`):
  selects the domain clarity watermark profile (`"chat"`, `"objective"`,
  `"coding"`, `"research"`, or `"operations"`). An optional `domain_profile`
  key (and `CONTEXT_DOMAIN_PROFILE` environment variable) is accepted as a
  forward-compatible alias and normalized into `workload_profile`. Smaller/local
  models compact around 24K–32K active history tokens and frontier models
  around 40K–48K tokens unless overridden.
  - **Automatic specialist selection and override order:** Built-in specialists
    and non-lead agent definitions declaring a `workload_profile` (or
    `domain_profile`) automatically select their profile when the team-wide
    setting stays at its default `"chat"`: `CodeWritingAgent` -> `"coding"`,
    `WebResearchAgent` -> `"research"`, and `InternalImprovementAgent`,
    `MemReviewAgent`, and `KnowledgeCuratorAgent` -> `"operations"`. Conversation
    compactors use the agent's startup-resolved `workload_profile`, while
    per-turn context assembly (`DefaultContextEngine`) dynamically selects
    `"objective"` for unoverridden `"chat"` turns bound to an Objective and
    inherits a handoff packet's `domain_profile` for delegated workers without
    an explicit or definition profile. Explicit overrides take precedence in this
    order: (1) per-agent
    `agent_types.<Type>.agent.conversation_compactor.options.workload_profile`
    (for example setting `"chat"` under `agent_types.CodeWritingAgent` to opt
    out), (2) `CONTEXT_COMPACTION_WORKLOAD_PROFILE` / `CONTEXT_DOMAIN_PROFILE`,
    and (3) a non-default team-wide setting such as `"objective"`. Leaving the
    team-wide setting at `"chat"` does not opt specialists out.
  - **What `"coding"` enables:** In addition to coding compaction watermarks,
    coding turns append a bounded, pure-Python workspace/git and recent
    verification brief to Layer 4 (`CODING WORKSPACE STATE`, strictly within
    the verified person's workspace scope) and enable batched hysteresis
    clearing of stale already-seen tool results in
    `agent.inner_loop_context.coding_clarity_clearing` (default `56000` ->
    `32000` tokens for models with windows above `64000`, and `30000` ->
    `18000` tokens for models at or below `64000`, leaving unseen tool results
    untouched and prompt-cache prefixes unchanged between batches).
  - **What `"research"` enables:** In addition to research compaction
    watermarks, research turns append a bounded, pure-Python Layer-4 Research
    Sources Brief (`<research_sources_brief read_only="true">`, up to 280
    tokens within remaining headroom) summarizing sanitized URLs and queries
    from `fn:web_research` and `crawl4ai_*` tools, the newest owner-scoped
    active research artifacts with tool-matched inspectable paths
    (`inspect_tool_result_artifact` manifest paths for offloaded tool results
    under `state/tool_results` and `web_artifact_inspect` workspace-relative
    paths for workspace research artifacts), current focus, resolved findings,
    open unknowns, pending clarifications, and runtime budget pressure while
    keeping Layers 1–3 byte-identical for prompt caching.
  - **Interaction classes and personal memory review scope:** Runtime context
    assembly separates interaction topology (`human_lead`, `lead_worker`,
    `worker_peer`, `system_automation`) from the domain profile above. Only
    verified interactive `human_lead` turns enter personal `MemReviewAgent`
    review; `lead_worker` tasks (each running in an isolated `worker_conv_*`
    thread seeded with a bounded `WorkerHandoffPacketV1`), `worker_peer`
    exchanges, `system_automation` runs, and non-lead coding specialists skip
    personal `MemReviewAgent` enqueueing without consuming stale-conversation
    review quota.
- `agent.conversation_compactor.options.max_active_history_tokens` /
  `target_active_history_tokens` (default `null`): optional explicit token
  ceiling and post-batch target; `null` derives both from the active model tier
  and workload profile.
- `agent.conversation_compactor.options.min_recent_turns` (default `3`),
  `max_recent_turns` (default `null`), `target_recent_turns` (default `null`),
  and `min_batch_turns` (default `null`): control how many raw recent turns stay
  uncompacted and the minimum batch size. Leaving `max_recent_turns: null`
  avoids compacting on every turn after a small fixed turn count.
- `agent.conversation_compactor.options.warm_compaction_enabled` (default
  `true`): allows interactive compaction to reuse the live turn's cached prompt
  prefix (with no tool execution) when every turn in the compaction batch was
  part of that prefix.
- `agent.conversation_compactor.options.compaction_timeout_seconds` (default
  `45.0`): total time budget across warm and cold LLM compaction before falling
  back to deterministic heuristic compaction.
- `agent.context_engine.thread_window.max_turns_to_load` (default `null`):
  optional hard cap on raw uncompacted turns loaded from storage; `null` loads
  all uncompacted turns in the active epoch up to the clarity budget. The older
  `recent_full_turns` and `per_turn_summary_max_tokens` keys were retired when
  native conversation history replaced the shifting full/summary window and are
  removed automatically when upgrading older configuration files.

### Knowledge base catalog

At the start of each conversation, agents receive a compact, cache-stable list
of the knowledge topics and pages visible to the current person so they can
locate earlier notes before running deeper searches. Four settings under
`agent.knowledge.catalog` control how much of that list is expanded inline:

- `agent.knowledge.catalog.enabled` (default `true`): include the compact
  knowledge topic-and-page catalog at the start of each conversation.
- `agent.knowledge.catalog.token_budget` (default `4000`, range `2000`–`6000`):
  target token cap for the catalog (automatically scaled down on models with
  context windows of 64K tokens or less).
- `agent.knowledge.catalog.max_expanded_pages` (default `120`, range
  `1`–`500`): maximum number of pages expanded with title and short summary
  under their topic buckets; exact page counts per topic are always shown.
- `agent.knowledge.catalog.max_summary_chars` (default `140`, range
  `20`–`400`): maximum characters shown for each page's summary line.

## Access workflows

Access workflows are the plans the team lead publishes before it asks for
access; you follow them on the workflow page. Two settings bound them:

- `access_workflows.max_steps` (default 32, at most 64): the most steps one
  plan may have.
- `access_workflows.diagnostic_event_limit` (default 1000, 20 to 10000): the
  most events a diagnostic download keeps. It says when older events were left
  out.

These settings used to be `human_interactions.workflow_max_steps` and
`human_interactions.workflow_diagnostic_event_limit`. The `human_interactions`
block is removed; move the two values to the `access_workflows` block and
delete the rest (see
[Removed settings](permissions.md#removed-settings)).

## Authorization

Access control decides which agent may use which tool, for which person. How
it works (levels, grants, requests in the Inbox, blocks) is described in
[Access and approval](permissions.md). Four settings remain, in both
`config.yaml` and `instance_config.yaml`:

```yaml
authorization:
  enabled: true              # false runs trusted single-person mode
  cedar_binary_path: null    # null finds ua-cedar-authorizer
  starter_profile: trusted   # trusted, careful or manual
  presentation:
    mode: friendly           # friendly or technical
```

`authorization.enabled` (default `true`) turns access control on. With
`false`, Universal Agents runs in trusted single-person mode: every tool is
available without a grant, agents do not get the access tools, and nothing
waits in the Inbox. Platform changes, such as bounded runtime settings, new
specialists, team skills, and the new web API tools and data folders of an
access proposal, apply after the person agrees in the conversation. The signed record of whom a task works for, the secure
broker's checks, account links, the code sandbox, protected folders, and each
component's own checks still apply.

`authorization.cedar_binary_path` names the Cedar evaluator program. Agents,
the secure broker, the gateway and the execution controller all use it. With
`null` (the default), Universal Agents looks for `ua-cedar-authorizer` on
`PATH` and then in the Cargo build folder (`target/release`, then
`target/debug`); the Docker image includes it. The Cedar policies and schema
ship in `ua_definitions/access/cedar/` and are not configurable. When the
evaluator fails or reports an error, the operation is refused.

`authorization.starter_profile` chooses TeamLead's standing access for the
first user's work (the instance's user) when authorization is on: `trusted`
(default; full access to the standard tool set, handed on to workers without
asking, with a notice each time), `careful` (read access, handed on; changes
need approval) or `manual` (nothing). It is that user's default: the gateway
applies it at start, as that user, until they choose a profile themselves in
chat, on the Access page or with `assistant_cli.py access starter-profile`.
Until then, changing the setting replaces the grants the earlier profile made
at the next start; after that their own choice stays. It does not apply to anyone else: every other person
chooses their own with `/access profile` or on the Access page, and until they
do, every access for their work is asked for. See
[How agents get access](permissions.md#how-agents-get-access).

`authorization.presentation.mode` controls how much detail a refused or failed
action shows in Web Chat, such as an Access page button or an MCP control.
`friendly` (default) shows a plain-language explanation and the next step.
`technical` adds a stable error code, the HTTP-style status, the operation, and
the failure type. Internal exception text is never shown in either mode. The
setting applies to the whole instance after the gateway restarts and does not
change any access decision.

The settings of the earlier permission system (`authorization.engine`,
`fail_closed`, `policy_path`, `schema_path`, `cedar_request_timeout_seconds`,
`user_approval`, `admin_elevation`, `emergency_deny`, `permission_delegation`,
`shell_command_profiles`, and the top-level `human_interactions` block) are
removed. Startup refuses a configuration that still contains any of them and
names each one; delete them. See
[Removed settings](permissions.md#removed-settings) for what replaces each.

`workspace.skill_installation` controls the TeamArchitect-only reviewed install
pipeline. `enabled` exposes the workflow; `scanner_executable` names the
operator-owned SkillSpector binary (the supported Docker and native installers
put their isolated locked scanner on `PATH`); `scanner_timeout_seconds` limits
one static scan; `safe_max_score` may only narrow SkillSpector's LOW/SAFE band
from 20; `plan_ttl_seconds` (default one day, at most one day) is how long a
scanned plan waits for approval; and
`max_repository_bytes` caps the quarantined checkout. The selected skill has
separate 500-file, 20 MiB total, and 5 MiB per-file limits in the trusted
acquisition boundary.

`semantic_review.mode` defaults to `"off"`, so local checks finish without
extra model configuration. Set it to `"task_model"` to add semantic assessment
using the model selected for the calling task, including a person's own model
and its existing broker-managed authentication. Do not supply a key in these
settings or expose one to the scanner. Configure an existing provider with
`/auth model` or `/auth model me` when needed. This setting authorizes submitting
the quarantined skill contents to that selected model; a local model stays local.

`semantic_review.max_input_bytes` defaults to 262144 and accepts 1024-1048576.
It bounds the complete UTF-8 request, including metadata. Selected assessment
refuses binary content, exceeded bounds, partial coverage and provider failures
rather than truncating or silently dropping back to local-only review. It also
refuses when the task that staged the skill has no model or stops before the
review ends; only `mode: "off"` finishes on the local checks alone. MEDIUM
or higher semantic findings also prevent a plan. Both the result and settings
are bound to the approved snapshot: approval checks the report again against
the settings in force, so changing these settings means staging the skill
again. Existing pending installation plans must be re-staged after this
update; already installed attested skills remain valid.

```yaml
workspace:
  skill_installation:
    semantic_review:
      mode: "task_model"
      max_input_bytes: 262144
```

When a selected review does not pass, no installation is proposed. The lead
tells you the reason and what to do, the report shows that the local checks
passed, and the log line `event=skill_semantic_review_refused` names the
change id, skill, reason and model (never file contents or keys). The reasons:

- `task_model_unavailable` or `turn_finished`: the review needs the running
  task that staged the skill. Stage it again from a running task; if no model
  is found again, check the agent's model settings.
- `input_too_large`: the skill is larger than `max_input_bytes`. Raise
  `max_input_bytes` (up to 1 MiB), or use a smaller skill.
- `input_too_large_for_model`: the skill fits `max_input_bytes` but not the
  model's context window, so raising `max_input_bytes` does not help. Use a
  model with a larger context window for this agent, or lower
  `max_input_bytes` so such skills are refused before any model call.
- `model_key_refused` or `model_key_rejected`: the task may not use a model
  key, or the provider refused it. The refusal says who saves a working key
  with `/auth model` or `/auth model me`.
- `model_timed_out`, `model_unreachable` or `model_busy`: the provider did not
  answer. Try again later; check the endpoint if it continues.
- `model_did_not_finish`: the model stopped early, at its output token limit
  or at the provider's content filter. Raise the model's output token limit,
  or use a smaller skill.
- `model_output_invalid`, `incomplete_file_coverage` or
  `finding_outside_reviewed_files`: the model's answer could not be used. Try
  again, or choose a model that follows structured output well.
- `non_text_content`: the skill holds a binary file; remove it.
- `input_changed` or `artifact_changed`: a file changed during the review;
  stage the skill again.
- `findings`: the model found a MEDIUM or higher risk, so the skill cannot be
  installed as it is.
- `model_call_failed`: any other failure; the log names the error type.

Team skills belong to the team. With authorization on, TeamArchitect applies
a scanned plan with `apply_change`: a person approves each install, replacement
or removal in the Inbox, unless an administrator granted TeamArchitect full
access to `fn:team_skills` (for example `assistant_cli.py access grant --to
agent-type:TeamArchitect --tool fn:team_skills --level full`); then it applies
changes itself and administrators get a notice for each one. With
authorization off, the person's agreement in chat applies the plan.

TeamArchitect can also propose a new or changed team skill from a draft
folder an agent wrote in its task's folders (`plan_team_skill_change`). The
draft goes through the same quarantine, scan, and approval; replacing an
installed skill shows the added, removed, and changed files and keeps the old
version recoverable. Agents can read installed skills but never write them.

`workspace.external_skill_repositories` remains an operator-owned startup
refresh channel into `control/skills`. Each value is a credential-free public
GitHub repository; the importer discovers skills under directories named
`skills` at any depth. These trusted startup snapshots are distinct from an
agent-requested installation, which always uses quarantine, SkillSpector, and
the reviewed install workflow.

## MCP

An installed MCP server is one tool, `mcp:<name>`, and agents use it when they
hold access to it (see [MCP permissions](permissions.md#mcp-permissions)). Each
MCP operation needs full access until an administrator confirms a lower level,
so full access to the server covers every operation; see
[Access levels](permissions.md#access-levels).

`mcp.enabled: true` enables the secure-broker MCP control/data plane. All
onboarded `agent.external_mcp_servers` and top-level `mcp_profiles` are desired
state, not authorization grants: the runtime reconciles them into the
secret-free registry at `<instance_root>/runtime/mcp-connections` before an
agent starts. The folder is fixed; it is not a setting.
The one-time v4-to-v5 upgrade records the exact existing static baseline;
subsequent new or changed definitions wait for review in Settings before any
DNS or protocol traffic. With authorization off, each agent loads the active
servers meant for it: servers from its own configuration
(`agent.external_mcp_servers`, or `agent_types.<type>.agent.external_mcp_servers`
when its type has its own list, plus any profiles it was started with), and
servers that TeamArchitect installed or that run as managed services whose
definition names its type. With it on, an agent loads a server only while it
holds access to it, and approving a pending server in Settings gives the types
it names that access for everyone's work. In both modes agents load servers
before each step, not when they start: a server approved or installed while an
agent runs is available on its next step, and a server that does not answer
never stops an agent from starting.

An MCP definition cannot run from an ad hoc agent configuration that lacks a
persisted instance configuration and installed registry. That path fails
closed; initialize the instance and approve the reconciled definition instead.

Use Streamable HTTP (`streamable_http`), WebSocket (`websocket`), or `stdio`
for MCP servers; legacy SSE (`sse`/`legacy_sse`) has been removed. Loopback and
private-network targets are denied unless the matching `mcp.network_policy`
exception is explicitly enabled. Prefer an exact
`mcp.network_policy.allowed_private_hosts` entry for an approved internal DNS
name over the broad `allow_private_networks` switch. Exact-host exceptions
still reject loopback, link-local, reserved, multicast, and other hostnames,
and the resolved address remains pinned for the connection. The bundled
Docker configuration allows only `crawl4ai` this way. Do not put secrets in
MCP registry or hosted settings; use an environment reference or an account
link, described below.

Static operator configuration may use environment references such as
`Authorization: "Bearer ${DOCS_SEARCH_TOKEN}"` in header values and in `stdio`
`command`, `args`, `env`, and `cwd` fields. The secret-free reference is
included in the installed definition digest, while its value is materialized
only from the secure broker process environment immediately before the
transport is constructed. Missing or empty references fail closed and identify
the variable name without logging its value. A reference `${NAME}` can also
be filled from a Docker secret file named by `NAME_FILE`; a missing or
unreadable file fails closed the same way.

`server_url` is always a strictly literal HTTP(S) or WS(S) URL: it never
expands `$NAME` or `${NAME}` environment references and rejects any unencoded
`$` (percent-encode a literal dollar sign in a path or query as `%24`).
`server_url_env` is supported only in operator-owned static or profile MCP
configurations (never in agent proposals), cannot reference any secret,
withheld, broker-internal, or `*_FILE` variable (including every entry in
`docker/secret_env_vars.yaml`), overrides `server_url` when set, and its
resolved value is used literally without `$NAME` or `${NAME}` expansion before
network policy validation. Pre-existing stored records with `$` in `server_url`
or a disallowed `server_url_env` are refused at approval, team transfer import,
and broker connect time, while remaining listable and removable by
administrators.

A connection can instead use a credential from the credential store. Declare
where each credential field goes with `credential_injections`:

```yaml
agent:
  external_mcp_servers:
    - name: "docs_search"
      transport: "streamable_http"
      server_url_env: "DOCS_SEARCH_MCP_SERVER_URL"
      tool_name_prefix: "docs_search"
      credential_injections:
        - target_kind: header          # header for HTTP servers, env for stdio servers
          target_name: Authorization
          field_name: api_token        # the stored credential's field
          template: "Bearer {value}"   # optional; the value alone when omitted
```

A connection with credential slots becomes a catalog tool
(`mcp:<connection_name>`) that needs an account link. A team owner or
administrator links the team's account with `/link mcp:docs_search team`, or
TeamArchitect asks for a link when the broker reports that none exists. For a
call, the broker uses the link of the person the task works for first, then
the team's while the team shares the server (see
[Shared or private](permissions.md#shared-or-private); listing the server's
tools, which happens once without a person, uses the link of the person who
proposed it, then the team's); it fills the
slots when it connects, keeps one session per link, and removes any configured
header of the same name. No token is copied into chat or configuration. See
[Account links](permissions.md#account-links). Changing a server's
configuration changes its definition, so it waits for approval again.

After a link is created, the server's tools load on each allowed agent's next
step. When the broker refuses to list a server's tools (no access, no account
linked yet), an agent does not keep asking: it tries again when access changes
(such as a new account link), when the server's definition changes, or when
the agent restarts. When a server does not answer, an agent tries again after
1, 2, 4, 8 and 16 minutes, then every 30 minutes, for up to
`mcp.load_retry_window_minutes` (60 by default, 1 to 10080). Then it stops and
administrators get an Inbox notice naming the server, since when it has not
answered, and the last error; there is one notice per server per day, however
many agents gave up. Check that the server is running, then update or
reinstall it in Settings; agents try again when it changes or when they
restart. A hosted MCP server set to run whose sidecar could not start, for
example because another process holds its port, counts as a server that does
not answer: agents keep trying it on this schedule, and the first try after
the port is free starts the sidecar and loads its tools. Starting the server
is not a change agents watch, so agents that already stopped trying load its
tools only when they restart. Leave the server set to run meanwhile: the broker
refuses an agent that tries while it is stopped, and that agent also waits for
its restart. Agents see why a server's tools are missing (`load_status` in
`find_tools` and `mcp_connections(action="list")`) and can tell you. An `active`
inventory record describes installation, not a successful connection. An
OpenShell credential lease does not authorize MCP access. Removing the account
link stops further use of the credential, including through cached
connections.

An `external_mcp_servers` entry no longer takes `continue_on_error`: a server
that does not answer never stops an agent from starting. The runtime refuses
a configuration that still has it and names the entry. Deleting the key
changes the server's definition, so the server waits for approval in Settings
again.

`mcp.hosting.enabled` permits trusted data-only hosted definitions. The
definitions and state directories, local bind host, and reserved port range are
operator-owned. Agent proposals cannot contain code, imports, packages,
commands, executables, endpoints, or credentials. Hosted publication is a
separate high-impact authority and remains closed when no trusted ingress and
authentication profile is configured.

## Agent Definitions

Core agent definitions live under `ua_definitions/agent_definitions/`.
Additional shipped roles live in startup-loaded bundles under
`ua_definitions/agent_bundles/`, and remain available by default.

To add your own agent roles, place catalog files or bundle directories under
the team control folder:

```text
control/
  agent_bundles/
    custom_roles/
      agent.yaml
      prompts/
        custom_role.md
```

You can also list extra files or directories under
`agent.agent_definition_paths`; relative paths resolve under `control/`.
Validate definitions before restart:

```bash
.venv/bin/python scripts/validate_agent_catalog.py --config config.yaml
```

Agent YAML lists the tools a type works with under `default_tools`, as tool
catalog ids or tool set ids (`ua_definitions/agent_definitions/builtins.yaml`
has examples); it cannot import arbitrary Python tools. Specialist definitions may also set an optional `workload_profile` field
(`"chat"`, `"objective"`, `"coding"`, `"research"`, or `"operations"`; an
optional `domain_profile` alias is accepted if it does not conflict with
`workload_profile`). Declaring a specialist profile enables its automatic
domain policy (for example `"coding"` Layer-4 workspace state and batched
stale tool-result clearing, or `"research"` Layer-4 research sources brief)
unless an operator explicitly overrides that type under
`agent_types.<AgentType>`. With authorization on,
`default_tools` only tell TeamLead what to give a new type, and the agent's
tools follow the access it holds; with it off, they are the agent's tools. The
removed fields `tool_capabilities` and `capability_registry_ids` are refused
when a definition loads. Runtime/model overrides for a type still belong under
`agent_types.<AgentType>` in config.

TeamArchitect-managed composition lives in `control/TEAM_AGENTS.yaml`. It
records generated agent bundle location, startup-agent overrides, and ephemeral
child-agent TTL policy. Generated definitions are ordinary bundles under
`control/agent_bundles/team_lead_generated/` and are validated
through the same catalog loader, which reads them each time a type is listed or
started. A new generated type is available to the running manager as soon as it
is created, with no restart; startup roster overrides apply the next time the
headless supervisor launches.

TeamArchitect creates or removes a specialist by staging an exact plan and
calling `apply_change`. With authorization enabled, a person approves that plan
in the Inbox; with it off, the person agrees in the conversation.
If the plan or its task ended before the approval, TeamArchitect stages a fresh
plan. Approving a specialist never gives it access to tools or lets it publish
anything; its tool calls are checked like any other agent's (see
[How agents get access](permissions.md#how-agents-get-access)).

## Secure Broker

The secure tool broker always runs: every credentialed tool call (web research
tools, GitHub, Google, Hugging Face, X and MCP servers) goes through it, so
there is no setting that turns it off. `security_layer.mode` is `broker` (the
default) or `openshell`, which also runs agent commands in an OpenShell sandbox.
Startup refuses the removed `security_layer.mode: disabled`,
`security_layer.secure_cli_enabled` and `SECURE_CLI_ENABLED` with a message
that names them; delete them. Keep `security_layer.broker_internal_base_url`
reachable from agent/gateway processes. Browser-facing auth and credential form
links derive from `network.public_origin` plus
`security_layer.broker_public_port`. In Docker, this commonly means:

```yaml
network:
  public_origin: http://127.0.0.1
security_layer:
  broker_internal_base_url: http://127.0.0.1:18600
  broker_public_port: 18600
  broker_bind_host: 0.0.0.0
  broker_bind_port: 18600
  credential_catalog:
    enabled: true
    database_path: credential_catalog.db
    template_overrides_path: credential_template_overrides.yaml
    default_write_source: bitwarden
    openshell_binding_ttl_seconds: 900
    collection_session_ttl_seconds: 900
    notify_on_agent_capture: true
```

For broker-only credentials, prefer:

```dotenv
SECURE_TOOL_BROKER_ENV_FILE=/data/broker.env
```

and put `BW_SESSION_FILE`, `OP_SERVICE_ACCOUNT_TOKEN_FILE`,
`KEEPASSXC_DATABASE`, `KEEPASSXC_PASSWORD_FILE`, `VAULT_ADDR`,
`VAULT_TOKEN_FILE` and `GOG_KEYRING_PASSWORD_FILE` in that separate file. The
broker maps CLI state such as `GH_CONFIG_DIR`, Bitwarden app data, and
`OP_CONFIG_DIR` under `broker_credentials/`, one folder per person.

GitHub, Google, Hugging Face and X tokens are not configuration: each person
signs in with `/link cli:github`, `/link cli:google` and `/link cli:x`; an
administrator stores the team's sign-in apps with `/auth google team_client` and
`/auth x team_client`; Hugging Face uses account links (`/link cli:huggingface`,
with `team` for the team's account); and X falls back to the team's linked X
account (`/link cli:x team`) only after an administrator shares X with
`/accounts share cli:x` (see [Shared or private](permissions.md#shared-or-private)).
Startup stops while a removed token variable (`GH_TOKEN`,
`GITHUB_TOKEN`, `GH_ENTERPRISE_TOKEN`, `GITHUB_ENTERPRISE_TOKEN`,
`GOG_CLIENT_SECRET`, `GOG_REFRESH_TOKEN`, `GOOGLE_OAUTH_ACCESS_TOKEN`,
`GOOGLE_OAUTH_REFRESH_TOKEN`, `GOG_TOKEN_FILE`, `HF_TOKEN`,
`GOOGLE_APPLICATION_CREDENTIALS` and the other old Google file variables, or
their `_FILE` forms) is set. Google tools run with each person's own sign-in
(`/link cli:google`), never a service-account key file.

### Tool setup checks

The runtime remembers, for each person and each tool that acts with an
account, whether it last worked (and how: signed in, or which account is
linked) or what it still needs, so TeamLead does not check the setup every
time it uses a tool. Every call of the tool keeps this up to date. For a tool
that is set up but nobody used for a while, the broker checks again now and
then:

```yaml
security_layer:
  tool_setup_recheck_days: 30   # 0 turns the re-check off
```

Every `tool_setup_recheck_days` days (default 30) since a person last used or
checked a tool, the broker's 6-hour maintenance janitor re-checks it with the
same read-only checks as TeamLead's setup check. Setting
`tool_setup_recheck_days: 0` turns off only this tool setup re-check; temporary
credential deletion and per-tenant Sealbox cleanup continue on the 6-hour
schedule. For GitHub (`gh auth status`) and Google (a token check
with Google) this asks the service itself; for X it checks that the sign-in is
stored (X checks it when an agent posts), and for other tools that an account
is linked (the credential is checked when it is used). When a tool that
worked needs setting up again, the person gets one Inbox notice saying what to
do, such as "Your Google sign-in no longer works. Run /link cli:google, or ask
TeamLead to walk you through it." People who are disabled or removed are
skipped. Restart the broker after changing the setting.

The credential catalog defaults to `<instance_root>/credential_catalog.db`.
The one-time import of an old `credential_bindings.yaml` catalog has been
removed: startup stops while `security_layer.credential_catalog.path`,
`security_layer.credential_catalog.legacy_owner_canonical_user_id`,
`SECURE_TOOL_BROKER_CREDENTIAL_CATALOG_PATH` or
`SECURE_TOOL_BROKER_LEGACY_OWNER_CANONICAL_USER_ID` is set. Delete them.
The catalog stores names, purposes, usernames/emails, and password-manager source refs
for newly collected workflow credentials. Passwords and tokens are submitted
through broker forms and stay in the configured credential store. Which tool
uses a credential, and where the broker puts its values, is an
[account link](permissions.md#account-links), not part of the saved credential.
When an agent captures a temporary credential from a task file with
`credential.capture_file`, the person receives one Inbox notice naming the
agent type, display name, and UTC deletion time (worded as replaced when
updating an earlier agent capture) unless
`security_layer.credential_catalog.notify_on_agent_capture` is set to `false`
(default `true`; restart the broker after changing it). That switch only quiets
routine captures: when the captured key is used by any of the person's active
account links, changing what a linked tool signs in with is not routine, so the
broker always sends an Inbox notice naming the credential, the linked tools now
using the new value, the new expiry, and how to re-link with `/link <tool>`,
even when `notify_on_agent_capture` is `false` (the owed notice is recorded
atomically with the saved credential and retried by the maintenance janitor if
immediate delivery fails, without sending duplicates).

Agent web requests through the broker (`secure_requests` and
`credential.api_request`) reach only hosts that a
[web API tool](permissions.md#web-api-tools) covers. The broker adds the
linked credential and refuses `credential_key` parameters and `${VAR}`
placeholders. In OpenShell mode, `credential.bind_for_openshell` takes a
`tool_id` and gives the environment-variable (`env`) entries of that tool's
account link, for `openshell_binding_ttl_seconds`, to the sandbox of the person
the task works for; the broker picks that sandbox itself and refuses any
other. A link without
`env` entries is refused (`account_link_has_no_environment`); add `env`
entries to the tool definition and link the account again.
Credential onboarding templates help agents create the right broker form for a
service. Built-in templates live in `ua_definitions/credential_templates/builtins.yaml`;
operator-managed override variants default to
`<instance_root>/credential_template_overrides.yaml` (agents cannot write or
overwrite template overrides or shadow built-in template IDs); see
`ua_definitions/credential_templates/credential_template_overrides.example.yaml` for a
non-secret override example.

Workflow credentials in the catalog never read process environment variables,
`team.env`, or Docker secrets. Agents can register a credential only against an
existing password-manager item (`bitwarden`, `onepassword`, `keepass` or
`vault`) that no other key uses, and cannot create or overwrite keys bound by an
active account link or edit person-approved credentials. Over an existing
unlinked agent-created key, an agent may change only non-secret details such as
a username; it cannot point a secret at another item or add, remove or
reclassify fields. To add, edit, or replace a person-approved or linked
credential, use the broker's secure form or `/link`; deleting a credential
through the deletion form automatically revokes any active account links using
that key. The form saves the value in the instance's configured credential store
(Sealbox unless `SECURE_TOOL_BROKER_DEFAULT_CREDENTIAL_WRITE_SOURCE` names
another).

Catalog entries saved by older versions with an `env` source no longer resolve
(`credential_env_source_removed`). At startup and when a team transfer imports
such an entry, the broker logs one warning per entry naming its owner, key, and
each field's variable name, never a value. Re-enter each one through the
broker's form or `/link`. An entry whose only sources are environment variables
or Sealbox can also be removed through the broker's deletion form; one that also
names an external password-manager item cannot, so re-entering it is the fix.

To store reusable broker auth payloads in Vault or Bitwarden instead of
long-lived broker files, configure:

```yaml
security_layer:
  credential_state_backend:
    mode: credential_source
    source: vault  # or bitwarden
    namespace: agent-credential-store
    fallback_to_files: false
```

This currently covers GitHub token auth, GitHub browser-auth token mirroring,
and Google `gog` token/client JSON imports or web-auth exports. For Bitwarden,
the broker uses stable item names such as
`agent-credential-store :: github :: token` and requires broker-side `bw` to
already be authenticated/unlocked.

With Sealbox, a missing tenant means the owner has no stored record. Reads
create no tenant; the first authorized write creates it. Existing-tenant
authentication, missing or damaged key files and other storage errors stop
the operation, even with `fallback_to_files: true`. File fallback can supply
an absent record, but cannot repair a Sealbox failure.

## Code Execution Sandbox

The `python_env` tool gives each request its own default environment when the
agent omits `env_name`. Helpers working on that request share it. Every
scheduled run gets a separate default too. Trusted maintenance removes the
whole default environment after 7 days without use, keeping it intact while
a tool call is running. Save lasting results outside default environments.
For a reusable script or a schedule that needs earlier code, give the
environment a name explicitly. Named environments stay until deleted;
the earlier shared environment remains available by the name `default`.
This choice remains in effect if the original request later omits the name.
Cleanup skips busy environments and checks them on a later maintenance run,
so running Python code does not delay other scheduled work.

Agents with `shell` or `python_env` run every command in a Linux Landlock
sandbox unless `security_layer.mode` is `openshell` (see
[OpenShell mode](#openshell-mode)). What one command can reach follows the
access of the agent and of the person it works for, worked out again for each
command ([Shell and Python code](permissions.md#shell-and-python-code)). A
sandboxed command can:

- read and write the task's folders: the person's own folder (the default
  working folder) and the shared `workspaces/team` and `workspaces/agents`
  folders;
- read or write [data folders](#data-folders), folders the agent was given for
  this person's work, and what other people shared with the person, as far as
  the grants and shares allow: read-write where the agent and the person may
  write, read-only where they may only read;
- read and write a private temporary `HOME`/`TMPDIR` that is deleted after the
  command;
- read operating-system and Python interpreter files, and the team's skill
  folders (to run a skill's bundled scripts);
- use any extra paths you list outside the instance root.

Landlock can only add access, never take part of a folder away, so a folder
with a blocked folder or file inside it is left out of the command entirely;
the command result's sandbox note says so, and file tools still reach the rest.
Code mounts are folders only, and the sandbox never mounts a folder reached
through a symbolic link or a folder the runtime itself cannot open: each mount
is verified from its trusted root without following links during planning,
checked again when building the policy, and walked component by component with
`O_NOFOLLOW` by the Landlock launcher before starting the command.

It cannot read `team.env`, the instance configuration, control files,
credential files, databases, runtime records, other people's folders, or other
processes' memory and environment. The runtime sets `SKILLS_DIR` to
`control/skills` for each command.
Environment variables that name a path outside these areas (for example a
`GIT_CONFIG_GLOBAL` in your home directory) are removed for the command.
Commands may create links in the folders they can write (Python environments
need them); file tools, attachments, the gateway, and subsequent sandbox mounts
never follow those links.

**Network.** A command can open TCP connections and listen on a port when the
agent and its person hold [internet access](permissions.md#internet-access),
which every agent and person has until someone blocks it. The level on the
code tool does not matter for the network; installing packages with
`python_env` needs `write` on `code:python` and internet access. When internet
access is blocked, the sandbox closes TCP, which needs Landlock ABI 4 (Linux
6.7 or later). On an older kernel such a command is refused, with a message
saying so, rather than run with the network open; commands with internet
access still run. Landlock does not cover UDP, so commands can still send UDP
traffic such as DNS lookups. Internal services therefore still require
credentials that sandboxed code cannot read. With authorization off, the
network is open.

```yaml
security_layer:
  code_execution:
    sandbox: required        # or "off"
    extra_read_paths: []     # absolute paths code may read
    extra_write_paths: []    # absolute paths code may read and write
```

`required` refuses to run a command when the sandbox cannot be applied. Landlock
needs Linux 5.13 or later with Landlock enabled and a container security profile
that allows its system calls (Docker's default profile does); in Docker Desktop
and Colima, the kernel is the one in their Linux virtual machine. `off` runs
every agent command with the runtime's full filesystem access and an open
network, and logs `event=code_sandbox_disabled`; use it only when every agent
with code execution is fully trusted. With authorization off it is the only way
to run agent code outside the sandbox. With authorization on, a `shell` or
`python_env` call runs outside the sandbox when a person approved `full` access
to `code:unconfined` for that agent (a one-time grant covers one call and all
commands in it; [Shell and Python code](permissions.md#shell-and-python-code));
each such command is logged with `event=code_unconfined_run`. Extra paths must
be outside the instance root; the runtime refuses to grant any directory inside
or containing the instance root, and any directory containing the broker
credentials directory.

Command-line tools the team installed through an access proposal
([Command-line tools](permissions.md#command-line-tools-clis)) always run in
this sandbox on the secure broker's host, whatever `sandbox` says here, and
without the extra paths: they reach only system folders and their own private
run folder. On a broker host without Landlock they are refused
(`event=installed_cli_sandbox_unavailable`); the built-in tools are not
affected.

With authorization on, an agent sees `shell` and `python_env` only while it
holds access to `code:shell` or `code:python` for the person it works for now.
With authorization off, the agent types whose definitions list those tools
among their default tools get them.

### OpenShell mode

With `security_layer.mode: openshell`, commands run in
[OpenShell](https://github.com/NVIDIA/OpenShell) sandboxes instead of Landlock.
Each person gets their own sandbox, created the first time their code runs and
holding copies of only their folder and the shared `team/` and `agents/`
folders. Work that runs for no person uses a shared sandbox with the two shared
folders. Because OpenShell copies files in rather than sharing a folder with
the host, one sandbox for everyone would have given each person a copy of
everyone else's folder.

```yaml
security_layer:
  mode: openshell
  openshell:
    sandbox_name: null         # name prefix; null uses team-<instance name>
    policy_file: null          # the OpenShell policy each sandbox gets
    create_if_missing: true    # false: you create each sandbox yourself
    delete_on_shutdown: false  # true: delete this instance's sandboxes at stop
    upload_workspace: true     # copy the folders in when a sandbox is created
```

- Sandboxes are named `<prefix>-p-<part of the person's folder name>-<short
  hash>`, and `<prefix>-shared` for work with no person; the prefix is
  lowercased and cut to 24 characters. With
  `create_if_missing: false`, create each sandbox under that name first, or
  commands for that person are refused.
- Files are copied in once, when a sandbox is created. Files written on the
  host later are not in it, and files code writes inside the sandbox stay
  there; the file tools on the host do not see them.
- The OpenShell policy file decides the network and everything else a sandbox
  can reach. Folder grants, data folders and the network rule above do not
  apply to OpenShell sandboxes, and the skill folders are not copied in.
- `delete_on_shutdown: true` deletes every sandbox whose name starts with the
  prefix when Universal Agents stops.
- A command approved to run outside the sandbox (`code:unconfined`) runs on the
  host, not in OpenShell.

## Activity Collector

The activity collector needs user and admin tokens in env. Verify:

- `ACTIVITY_COLLECTOR_USER_TOKEN` is present.
- `ACTIVITY_COLLECTOR_ADMIN_TOKEN` is present.
- `ACTIVITY_COLLECTOR_INGEST_TOKEN` is present (write-only ingest for activity events, turns, tool actions, and local OTLP traces).
- `ACTIVITY_COLLECTOR_AGENT_QUERY_TOKEN` is present when using read-only `fn:telemetry` agent tools (generated automatically on setup and upgrades).
- `activity_collector.base_url` is reachable by manager and spawned agents.
- The collector process starts in logs.

### Telemetry Collector (`ua-telemetry`), Local OTLP Traces, and CLI

The activity and telemetry collector runs as the standalone Rust binary `ua-telemetry` (supporting both SQLite WAL and PostgreSQL via `ACTIVITY_COLLECTOR_POSTGRES_DSN` or `POSTGRES_DSN`). Alongside live activity panels on `/user` and `/admin`, it records per-turn raw token counts and usage coverage (`observed`, `partial`, or `missing` — never estimated dollar costs), correlated tool-action lifecycles (`proposed`, `allowed`, `denied`, `started`, `completed`, `failed`) with redacted previews (`preview_max_chars: 512` by default, optional admin-only `debug_preview_enabled: true` up to `4096` chars), diagnostic observations, and metadata-only local OTLP traces (`POST /v1/traces`).

- **OpenTelemetry traces (`otel.otlp_endpoint`):** When `otel.enabled: true` and `otel.enable_traces: true` are set with `otel.otlp_endpoint` left empty (and `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT` unset), traces auto-route locally to `{activity_collector.base_url}/v1/traces` with gzip compression, content redaction, and in-memory bearer authentication. To send traces to an external collector instead, set `otel.otlp_endpoint` explicitly (for example, the standard local external default `http://localhost:4318/v1/traces`); the collector ingest token is never sent to external endpoints. Metrics stay on their existing destination and are never sent to `ua-telemetry`.
- **Operator CLI:** Inspect telemetry directly from the terminal with `assistant_cli telemetry` (or `ua-telemetry` directly): `summary`, `timeline`, `actions`, `usage`, `observations`, `traces`, `trace <trace_id>`, `scope create|list|show` (immutable `through_sequence` watermarked snapshots), `doctor`, and `backup <dest_path>`.
- **Retention:** Telemetry turns, tool actions (including redacted and debug previews), and local OTLP spans follow the same `retention.activity_events_days` schedule (default 45 days) as `activity_events`.
- **Scoped agent tools (`fn:telemetry`):** TeamLead and `InternalImprovementAgent` can request read-only `fn:telemetry` tools on demand. Person-scoped runs see only that verified person's work plus shared team metadata; `InternalImprovementAgent` sees only team-wide metadata aggregates and structural observations and never private person previews.

API clients send the matching token in an `Authorization: Bearer ...` header.
Dashboard pages use the browser's sign-in prompt. Enter `user` or `admin` as
the username and that dashboard's token as the password. Tokens in URL query
parameters are refused, so they do not enter browser history or URL logs.

The Compose example publishes the secure broker's port on loopback only.
Access from another machine needs an explicitly configured authenticated HTTPS
proxy. Keep the broker's internal address reachable by the runtime processes.

## Voice

Voice settings live under `voice`. Grok voice uses the xAI key: save it with
`/auth model` (provider xAI; onboarding does this for the key you type), or
set `XAI_API_KEY`, which overrides the saved key. Voice in a separate adapter
host process reads only `XAI_API_KEY`, because that process has no broker
access.

Voice is disabled when `voice.enabled: false`. Inbound speech-to-text and
outbound text-to-speech are controlled separately.

## Website Host and Generated Sites

The shared website app serves user docs, generated skill docs, generated
article, comparison, how-to, app, and work report sites, plus embedded
generated-site chat.
The default settings are:

```yaml
interactive_apps:
  plugins:
    builtin.internal_website:
      settings:
        enabled: true
        bind_host: 0.0.0.0
        bind_port: 18090
        public_port: 18090
        docs_root: null
        skills_dir: null
```

Use `base_url` for the browser-reachable URL. A generated page is written into
`sites/<site_id>/` of the folder of the person it was made for, and a record of
it (which folder, whose, and the SHA-256 of each file) is kept in
`state/published_sites/<site_id>.json`. The website serves a page only through
its record and only while its files still match; see
[Generated Sites](generated-sites.md).

## External Adapter Host

Channel plugins may select `execution: adapter_host` under their registry entry.
Enable `interactive_apps.adapter_host` at the same time. Same-host deployments
should use the default permission-restricted Unix socket. Cross-container or
remote deployments must use mutual TLS and configure both the gateway listener
(`bind_host`/`bind_port`) and the host connection address (`connect_host`). The
TLS client certificate identity must match `host_id` exactly.

The internal Website/Web Chat entry must remain `execution: in_process`. See
[Interactive App Plugins](interactive-app-plugins.md) for registration,
acknowledgement, reconnect, queue, attachment, and health behavior.

## Verification Checklist

- `assistant_cli.py chat` works with `--config` and `--env`.
- `/docs` returns a browser docs URL.
- `/auth status` returns broker status when broker mode is enabled.
- `/docs/sites/` opens the generated-site index when the website app is
  enabled; it lists your pages when you are signed in to Web Chat in the same
  browser.
- Enabled channels start cleanly and receive a test message.
- Proactive delivery goes to the intended default channel.
- Secrets are absent from `instance_config.yaml` and workspace files.
- `assistant_cli.py execution-job-list` returns the team-scoped job inventory.
- Kubernetes profiles can read promoted code but only a separate data PVC is
  writable by the workload.

## Bounded Objective execution

Long-running Objectives can use explicitly activated, resumable work sessions
without changing normal task execution. The capability and its built-in policy
are available by default:

```yaml
workspace:
  objective_execution_enabled: true
  objective_execution_paths:
    - "builtin://objective-execution/default"
```

This loads the profiles but does not time-box any Objective. An Objective becomes
bounded only after you explicitly accept the manager's suggestion or ask it to
enable a named profile in an authenticated request. Each run must activate the
packaged `long-horizon-plan-execution` skill; skill authorization is still
enforced. Set `objective_execution_enabled: false` to remove the capability
globally. A TeamArchitect restart is required after changing these main-config
fields; activating another Objective does not require a restart.

If the built-in profiles do not fit, discuss the intended cadence, material-work
allowance, and all total and checkpoint-reserved budgets with TeamArchitect. It
can stage an immutable custom-profile
proposal within the operator envelope. The proposal is inert until you accept
its exact id and digest in an authenticated request. Choose either:

- an `objective` profile, applied once to one active Objective; or
- a `reusable` profile, installed in your private TeamArchitect profile catalog
  for selection on future Objectives.

Installing a reusable profile does not activate any Objective. Removing it
prevents future selection but leaves already accepted Objective policies
unchanged because every policy stores a profile snapshot. Profile replacement
and Objective reconfiguration reject state drift and require a fresh proposal
if the target changed after the proposal was staged. Reconfiguration updates
the existing protected schedule rather than creating a second recurring job.

Objective execution policies are strict schema-v2 YAML layers. Configure one or
more in an ordered list; later layers add profiles, replace same-named profiles,
and override only the policy fields they declare:

```yaml
workspace:
  objective_execution_paths:
    - "builtin://objective-execution/default"
    - "objective_execution_profiles/nightly.yaml"
    - "objective_execution_profiles/high-context.yaml"
```

Relative paths resolve under `control/`. A referenced file that is
absent emits an `objective_execution_policy_file_missing` warning and is skipped,
so the manager can continue with the remaining layers. A malformed or invalid
file fails startup rather than silently weakening bounds. If no configured file
is available, the manager still starts but bounded Objective execution is
unavailable. Changes to this list or any loaded layer require a manager restart.
The former singular `objective_execution_path` field is removed; replace it with
an array before upgrading to current `config.yaml` schema 7 or
`instance_config.yaml` schema 9.

Ask TeamArchitect to render a profile with
`objective_work_profiles(action="export")`. With explicit confirmation it can save an
inert layer under `objective_execution_profiles/`; the tool cannot edit the main
config, activate the layer, or restart the manager. Add the returned relative
path to `objective_execution_paths` when you want that YAML profile to become an
operator-loaded profile.

Each profile contains its cron cadence and cumulative work-session budgets.
The cadence runs in `cadence_timezone`: `owner` (the default) is the time zone
of the person who owns the Objective, else the instance time zone; any IANA
name such as `Europe/Berlin` fixes it.
No profile budget resets per model turn. `active_seconds` is the total
wall-clock window for one session. `turns` counts model cycles across the
session. `total_tokens` accumulates input plus output tokens across those
cycles, including repeated prompt and tool-schema input. `tool_calls` counts
the session's tool calls. One exception applies to all three counts: work
after a paused call resumes is not counted yet (see below). The checkpoint fields reserve subsets of
those totals, and the runtime withholds them from material work. If a safe boundary is reached
without a checkpoint, it uses the reserve for a narrow checkpoint-only model
invocation and falls back to a deterministic degraded checkpoint only if that
pass cannot persist the handoff. Input, output, total, and cache token usage are
stored separately for tuning. Suggestion rules, the required skill list,
default-profile selection, activity snapshot emission, and checkpoint retention
are policy-wide rather than per-profile.

A step can pause while it waits for a person, for example for an access
decision or a setup step. Such a step keeps its pause even when the session
reaches its limit or a required skill is not yet activated. The session
records the usage up to the pause. The work after the person answers is not
counted against the session budget yet: each resumed model call gets the
step's per-call turn and token allowance again, and the Objective work-session
step's tool-call limit is not enforced after a resume (unlike ordinary turns,
which still pause when they reach `agent.max_tool_calls_per_task` after a
resume). A step that pauses at the limit, once or
several times, can therefore do more work than the budget allows; counting
that work is planned. A required skill that is still missing stops the step
when the person has answered, before its result is used, and the session ends
with the runtime's degraded checkpoint. A session past its limit lets the
step finish; when the step belongs to a plan, the session then does not start
the next plan step and also ends with the degraded checkpoint, not the
model's own checkpoint pass.

The same policy file owns `custom_profiles`; these controls are deliberately
separate from the main runtime config. The built-in envelope enables one-time
and reusable proposals, keeps them acceptable for `86400s` (24h), requires at
least `3600s` (60min) between scheduled runs, and allows 50 installed profiles
per user and TeamArchitect. Agent-authored budgets are bounded as follows:

| Budget | Accounting scope | Minimum | Maximum |
| --- | --- | ---: | ---: |
| Active duration | Total wall-clock window per session | `300s` (5min) | `28800s` (8h) |
| Wall-clock checkpoint reserve | Subset of the session window | `60s` (1min) | `3600s` (60min) |
| Model cycles | Cumulative count per session | `2` | `200` |
| Checkpoint-reserved cycles | Subset of session cycles | `1` | `20` |
| Input plus output tokens | Cumulative total per session | `25000` | `3000000` |
| Checkpoint-reserved tokens | Subset of session tokens | `10000` | `500000` |
| Tool calls | Cumulative total per session, not per turn | `2` | `500` |
| Checkpoint-reserved tool calls | Subset of session tool calls | `1` | `5` |

Each reserve must be smaller than its corresponding total. Operators can tune
these fields in a later Objective execution policy layer without changing the
ordinary task-execution defaults. The built-in profiles are:

| Profile | Cadence | Session time total / reserve | Session turns total / reserve | Session token total / reserve | Session tool-call total / reserve |
| --- | --- | --- | --- | --- | --- |
| `nightly` | `0 9 * * *` (09:00 UTC daily) | `1800s` (30min) / `300s` (5min) | `30` / `2` | `1500000` / `150000` | `150` / `5` |
| `deep` | `0 10 * * *` (10:00 UTC daily) | `5400s` (90min) / `300s` (5min) | `50` / `3` | `3000000` / `250000` | `300` / `5` |

After a `limit_*` stop, `objective_work_sessions(action="status")` reports the binding
dimension, work-token overshoot, average tokens per turn, and input/output ratio.
TeamArchitect may use those observations to propose a complete replacement
profile, but it cannot apply wider bounds without the same exact user acceptance
flow.

`agent.max_tool_calls_per_task` defaults to `150` cumulative calls across one
ordinary task-processing invocation (including across live approval or wait
resumes). It is not a per-turn allowance. When a delegated worker crosses 90%
of this budget, the runtime asks it to include a brief `Found:` / `Done:` /
`Left:` handover in the same message as its next tool call. If the worker hits
the limit, the team lead receives that redacted handover (or, if the worker
wrote none, a redacted summary of its saved work notes) inside the paused
result within the existing 2,000-character detail limit.
An accepted Objective work profile is separate: its `tool_calls` total is the
authoritative session limit, while `checkpoint_reserve_tool_calls` holds at most
five attempts for the checkpoint-only `record_objective_work_checkpoint` pass.
The reserve does not fund research, shell, delegation, or other material work.

`agent.repeated_call_guard` controls the guard that catches an agent calling the
same tool with the exact same arguments and getting the same result repeatedly
within one task turn. Allowed values are:

- `observe` (default): counts consecutive identical calls and logs
  `event=repeated_call_guard_would_warn` once per loop (when call 3 matches) and
  `event=repeated_call_guard_would_refuse` for each later identical call (call 4
  and later) with the tool name, repeat count, and task id (never argument
  text), without changing what the model sees. Counting `would_warn` lines shows
  how many loops occurred, counting `would_refuse` lines shows how many calls
  `enforce` would have stopped, and the tool names show whether those calls are
  valid polls. `observe` is the default so operators can measure real-world
  repeat counts first before turning on refusals.
- `enforce`: appends a plain-language notice to the 3rd identical result and
  refuses the 4th and later identical calls before the tool or access checks
  run, so no one-time access grant is spent. Any changed arguments, changed
  result, wait call, or a different call that ran (status checks excepted) in
  between resets the count.
  `wait`, `long_wait`, `shared_work(action="wait")`, the structured turn answer,
  and read-only status checks on running work are never refused. Polling through
  `secure_cli`, `shell`, or MCP tools is not exempt and should use `wait`
  between checks.
- `off`: disables the guard completely.

You can set `agent.repeated_call_guard` as a team default or override it per
agent type under `agent_types.<type>.agent`. A tool result's `status` and
`content` (what the model receives) are compared as returned — JSON included —
with three exceptions: the call's own tool-use id, Universal Agents' own
appended warning notices (repeated-call notices and tool-call budget or
structured-output repair warnings), and the `shell` tool's own
`Duration Seconds:` header line (never command output or other tools' text).
Because everything else in `status` and `content` is compared as returned,
repeats of tools that return a new timestamp, generated id, or saved-output path
on every call (such as `brave_web_search_artifact`, `searxng`, or
`capture_web_screenshot`) are not caught; this avoids refusing a tool call whose
saved output or data actually changed.

`agent.max_wait_minutes_without_approval` (default `20`) and
`agent.max_wait_minutes_with_approval` (default `1440`, hard ceiling `1440` =
24 hours) set how many total minutes a single task may pause itself using
`wait` and `long_wait` respectively. Both budgets are tracked **per task**:
each delegated subtask has its own budget and its waits do not count against
its parent task's budget. Both values must be whole numbers of at
least `1`, and `max_wait_minutes_with_approval` must be at least
`max_wait_minutes_without_approval` and at most `1440`; invalid values refuse
to load. Both settings are team-wide only (per-agent-type overrides in
`agent_types` are refused) and operator-only (agents cannot stage changes to
them).

Objective, Plan, and bounded-session ownership survives TeamArchitect process
replacement. The durable owner is the same-team `TeamArchitect` role, represented
as `manager_scope:<team>:TeamArchitect`, rather than one process id. Startup
atomically adopts older rows from a prior same-team TeamArchitect process. It
does not transfer work across teams, roles, or canonical users. Protected
schedules already claim that team and role, so the replacement TeamArchitect
can fire and resume them without bypassing the schedule authorization boundary.
Authenticated Objective list/control also performs a targeted same-user,
same-team adoption for legacy rows whose old team metadata is absent. This is
observable and collision-safe; it never widens canonical-user, team, or named
role authority. If multiple legacy snapshots map to the same durable record,
reconciliation keeps the uniquely newest snapshot by `updated_at` and then
`created_at`, and archives each superseded snapshot in
`durable_owner_scope_reconciliation_archive` before removing it. An existing
durable record takes precedence. Equally fresh snapshots with different
payloads remain an error so startup cannot silently choose between ambiguous
workflow histories.

Profiles intentionally do not select a model, team, tools, credentials,
authorization, storage, Objective goals, Plan subgoals, or evaluation criteria.
Those remain controlled by their existing runtime, security, and Objective
configuration surfaces. Web Chat's **Runtime Controls** page reads current
Objective state and allowed mutations from the live manager, while Activity
Collector user/admin pages remain read-only history and telemetry projections.
Runtime Controls shows the current goal, Plan subgoals, progress, linked
schedules, work-policy status, and available lifecycle actions. Activity
Collector projections can additionally show the selected profile and its
`configured`, `installed`, or `one_time` source, session budgets, next run, and
recent checkpoints. TeamArchitect's `objective_work_profiles(action="list")` tool shows
the authenticated user's installed catalog and proposal history; those private
proposal records are not projected into the team-wide activity stream.

The built-in `nightly` profile allows 1,800 seconds (30 minutes), reserves 300
seconds (5 minutes) for checkpointing, and permits 1,500,000 cumulative input
and output tokens. The `deep` profile allows 5,400 seconds (90 minutes), reserves
300 seconds (5 minutes), and permits 3,000,000 cumulative tokens. Token usage
includes the system prompt, tool schemas, repeated model-cycle context, and
generated output. A TeamArchitect with a large tool set can therefore consume
tens of thousands of tokens before doing material work. Keep enough token
headroom for the final checkpoint. The runtime finishes an active model or tool
operation before applying a boundary, so actual usage can exceed a configured
limit by the cost of that final operation.
