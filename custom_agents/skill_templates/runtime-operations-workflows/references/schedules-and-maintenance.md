# Schedules, Generated Specialists, Heartbeats, and Recurring Work

## Schedule Reads and Changes

For a stuck schedule a person asks about, re-read the schedule and ledger
before acting. Treat it as a failure to admit work, not as a mailbox or
source-content result. Check the persisted claim type and exact agent ID; the
payload header alone does not decide which worker can claim it. Start an
existing registered type when appropriate, or explain the blocker and the
authorized repair. Preserve exact-instance requirements. Do not toggle or
recreate a job merely to clear its overdue state. Verify a real admitted task
and execution evidence before reporting recovery.

`list_scheduled_jobs`, `get_schedule_telemetry` and `record_scheduled_run` are
every agent's own work and return only the schedules of the person the task works
for. Changing schedules (`update_scheduled_job`, `pause_scheduled_job`,
`resume_scheduled_job`, `disable_scheduled_job`, `remove_scheduled_job`) needs
access to `fn:schedules`; when a call is refused with `access_denied`, call
`request_access` with the `tool_id` and `level` it names. Another person's
schedule is reported as not found.

Every change names the version of the schedule you read: pass the schedule's
`record_digest` as `expected_record_digest`. `list_scheduled_jobs` shows it for
each schedule. Use the new digest returned by a successful create or change
for the next change instead of the old one. If a later read fails, a saved
change can return warnings without a digest. Treat it as saved and do not
repeat it; inspect the schedule before another change and use its fresh digest.
If expiry removed the schedule, report that removal; there is no current digest.
Read the schedule in this task before changing it, and never invent or reuse
a digest from another schedule.

- **The person's own schedule** changes at once.
- **A schedule the runtime manages** (memory review, heartbeat, Objective work
  sessions, other system timers) returns `status="approval_required"` with a
  `change_id`, the exact `effect`, and nothing changed yet. Explain the change,
  then call `apply_change(change_id, reason)`: a person approves it in the Inbox
  and your call resumes with the result. With authorization off, get the
  person's agreement and pass `confirmed=true`. A refused change ("the schedule
  changed after this change was staged", because someone changed its settings)
  needs a fresh read and a fresh call of the same tool; never retry the old
  `change_id`.
- **A change refused with `reason_code` `changed_since_read` or
  `schedule_not_found`** means someone (often another of the person's
  requests) paused, turned off, changed or deleted the schedule after you read
  it. Nothing was saved. List it again, decide again from what it says now,
  tell the person what is different, and repeat the change with the new
  `record_digest` only if they still want it. A schedule that changed in this
  way is never staged for approval either.
  A run's own notes and automatic run times do not invalidate unrelated edits.
  When explicitly setting a next run time, a changed run time needs a fresh
  read too. A newer reminder time, schedule kind or notification setting
  always invalidates an older edit.
- A one-time schedule (no interval or cron) runs once: `repeat_count=0` keeps it
  at one run, and more runs need `interval_seconds` or `cron_expression`.

## Generated Specialist Provisioning

Use the dedicated provisioning tools instead of generic file/runtime-setting
writes when a new specialist type is needed. Call
`specialist_definitions(action="plan", ...)` with behavioral text and `default_tools`:
one to eight tool catalog ids or tool set ids from `find_tools` (for example
`fn:publishing`, `code:python` or `google_workspace`). Platform controls and
host commands (`code:shell`) cannot be defaults. The plan is immutable,
task/team/user-bound, source-bound, and short-lived.

- Call `apply_change(change_id, reason)`. With authorization on, a person
  approves the exact specialist in the Inbox and your task waits; with it off,
  explain the definition and its default tools, get the person's agreement,
  and pass `confirmed=true`. The specialist is available as soon as it is
  created; do not stage a restart for it.
- Default tools grant nothing. With authorization on, the specialist starts
  with its role's standard tools; each task you give it gets what its work
  needs from what you may hand on, and those tools appear on its next model
  call, with no restart. With authorization off its default tools are its
  tools.
- Use `specialist_definitions(action="status")` for ready/drifted/rolled-back
  state. Its `record` lists the approved default tools; what the specialist
  may use comes from its grants. A missing account link
  (`account_link_missing`) is not evidence that access is missing.
  `specialist_definitions(action="plan_removal")` stages removing an unchanged
  provisioned bundle; apply it with `apply_change`, approved the same way.

The plan lasts 24 hours so a person can approve later; if the roster, the
tool catalog or the destination changed meanwhile, stage a fresh plan.

The service accepts no model-supplied imports, installers, packages, commands,
endpoints, executable paths, headers, environment values, or credentials. A
new type can be started, delegated to and scheduled at once, without a
restart. In authorization-enabled mode, definition creation and each tool call
remain separate authorities; in disabled mode the default tools are ordinary
configuration while component-local guards remain.

## Heartbeat Items

Before creating a heartbeat item, inspect heartbeat state with
`list_heartbeat_items`.

If heartbeat is disabled or the launcher is missing, ask whether the user wants
to enable heartbeat and restart the runtime, or create a normal scheduled job
instead. Do not silently create heartbeat items that will not fire.

To change an item, pass the `version` that `list_heartbeat_items` (or the reply
of the last change) returned as `expected_version` to `update_heartbeat_item`,
`remove_heartbeat_item`, `enable_heartbeat_item` or `disable_heartbeat_item`. A
`changed_since_read` refusal means another request changed the item since you
listed it and nothing was changed: list it again, check that your change still
fits, and repeat it with the new version. Runs and conversation resets do not
change the version.

## Internal Maintenance Schedule

Team lead startup (`custom_agents.manager_bootstrap_runtime.run_manager_bootstrap`)
ensures one manager-owned maintenance schedule per team in-process
(`custom_agents.internal_improvement_runtime.ensure_internal_improvement_schedule_for_manager`).
Multiple `InternalImprovementAgent` worker instances intentionally share the stable
`internal_improvement:maintenance:<team_id>` job; do not create a replacement
per worker. Inspect it with `list_scheduled_jobs` or `get_schedule_telemetry`.
If the row is paused or disabled, preserve that operator choice. The configured
`agent.schedule_maintenance.internal_improvement_review_interval_seconds`
controls new installation and a non-positive value disables it; changing the
configured interval does not overwrite an already persisted schedule. At each
start the gateway refreshes only the schedule's owner and their chat session;
pause, off state, cadence and next fire time stay as they are. The owner's
roles are read at every run from the gateway's record of the team's people.

Each maintenance run works for no person: the scheduler signs it as system
work, and `InternalImprovementAgent` is a built-in system agent. The run may
use the shared `team/` and `agents/` folders, sandboxed shell and Python there,
the memory-review cleanup tools, model lookup, and its own schedule's record
(`record_scheduled_run`; the schedule tools show only that schedule). It cannot
open people's folders or schedules and never changes schedules. Its findings go
to TeamArchitect with a `manager_escalation`; TeamArchitect's task for that
escalation works for the person the maintenance schedule belongs to (the first
user, an administrator), with that person's access, and tells them with
`notify_user`.

Before each run, trusted code cleans scratch folders, deletes saved tool
outputs written longer ago than `tool_policy.output_retention_days` (tool
results, long tool output saved from conversations, research results and
execution run folders; tracked outputs referenced by active Objectives, Plans,
Tasks, memory facts, or context epochs stay protected and are reported
separately as kept in use, while expired unreferenced tracked outputs are first
marked for recoverable deletion before permanent file removal; the run records
the counts and bytes per kind; for the first 7 days after retention becomes
active it only counts them, and administrators get an Inbox notice and a Status
page note with the date; disposable converted document caches in
`state/converted_documents/` and abandoned converter staging folders are always
pruned after at most 7 days or `output_retention_days` when shorter, even when
saved output retention is off or in its grace period, and are also swept
independently by team services on startup and periodically so they still expire
when the maintenance schedule is turned off), runs
batched manager database row retention and fail-closed execution artifact
mark-and-sweep (configured under `retention.*` in **Settings → Team → File
Retention**, with a 3-day count-only dry run and one silent administrator Inbox
notice on first activation or re-activation after 0; Status warns when any
process goes more than 2 days without a successful pass; report any failed rule
logged as `event=store_retention_failed` to TeamArchitect), and
checks every schedule (`agent.schedule_maintenance.stale_schedules`): it deletes the own schedules of
people removed from the team, and sends Inbox notices to owners about schedules
that look unused (turned off for 30 days, paused more than 90 days ahead, for
an agent type that no longer exists, or for a closed objective) and to
administrators about schedules of disabled or unknown people and system
schedules of removed people. A disabled or removed person's schedules never
run. Each notice is sent once per list. The run only gets the counts. When a
person asks about such a notice, explain it; they remove a schedule with
`/delete schedule <id>` or keep it with `/resume schedule <id>`.

Knowledge page revisions are kept forever (never pruned). The manager's daily
storage-usage pass reconciles silent administrator Inbox notices when any page
reaches 20, 50, or 100 revisions and measures team-owned data for step notices
configured by `gateway.storage_warnings.team_step_gb` in **Settings → Team →
File Retention**. On the Status page, administrators also see warnings (with
one silent Inbox notice per threshold entry) for databases over 10 GB and each
doubling (listing the top 10 largest tables), knowledge bases over 10,000 pages
or 1 GB (plus a note for pages with 20+ revisions), `exports/` + `import/`
combined over 5 GB (archive files are never auto-deleted), and SQLite
`auto_vacuum=NONE` databases over 10 MB with >30% free pages needing
`assistant_cli.py storage compact`.

When `inspect_tool_result_artifact` or `web_artifact_inspect` answers
`deleted_by_retention`, or a conversation's artifact list says an output was
deleted under the retention policy, the output is gone and only its summary
remains. Say so plainly and run the original tool again if the content is
still needed; never retry the read or guess the content. Oversized delegated worker responses follow the same saved-output lifecycle:
inspect slices with `inspect_tool_result_artifact` (or scan across multiple
artifacts or files in a disposable context with `inspect_with_subagent`), while
`forward_subtask` continues to deliver the worker's recorded answer verbatim.
When `llm.system1` is configured, an offloaded worker response may carry a
compact executive digest (`summary_mode: "system1_executive_digest"`) instead
of a head+tail preview; treat its coverage and omission notes literally and
inspect the full saved artifact before concluding no blockers or open questions
exist in unread or omitted sections.

An overdue saved-output cleanup means it has not completed successfully for
two days. Permission errors and filesystem depth limits keep its previous
success time; links and busy builds are expected skips. Report the failed kind
and log event to TeamArchitect. Research cleanup deletes only complete
generated result names with a 12-character hex ending, so dated personal notes
remain in place.

The seven-day period starts only after the administrator notice is stored.
If storing it fails, cleanup reports a failure, keeps every output and retries
with a full seven days after successful delivery.

Use `inspect_memory_review_cleanup` during maintenance to review inactive expired
memory-review jobs. Archive exact IDs with `maintain_memory_review_jobs`; purge
only archived content after retention. Keep unknown outcomes unknown. Do not
replay expired jobs or delete recurring timers to clear this backlog. Both
tools are the agent's fixed duties and need no grant. If one is still refused
with `access_denied` (for example because an administrator blocked it), asking
again does not help: report the tool, the reason and the IDs to TeamArchitect.
The runtime ensures this maintenance timer when cleanup is pending
and preserves any existing pause, disabled state, and cadence.

## Recurring specialist work

Read [Scheduled worker repair](references/scheduled-worker-repair.md) when setting
up recurring specialist work, adding a custom worker type, or resolving an
unclaimed occurrence. Use its eligibility check and tuning table before launching
another worker. The default startup policy covers specialist types shipped with
Universal Agents, including ones added by later releases. Team-written types need
explicit eligibility and policy.
Memory-review timers target MemReviewAgent and use this same local path; older
timers require the explicit offline upgrade in the repair reference. The
gateway installs the core-facts audit once for the team and a personal-facts
audit and stale-conversation review for each active person
(`mem_rev_user_<instance>_<person>`, `mem_rev_stale_<instance>_<person>`); do
not create replacements for people who lack them, because the next gateway
start installs them.
Knowledge curation timers target KnowledgeCuratorAgent on the same path: one
per active person (`kb_cur_person_<instance>_<person>`, signed for them) and
the team run (`kb_cur_team_<instance>`, which works for no person). The
gateway installs them like the memory-review ones.
Keep knowledge publication and curation with KnowledgeCuratorAgent; other
system agents do not hold its review tools. Propose team changes during a
person's work instead of reverting or merging team pages directly. Leave notes
on frozen pages open until a later run can merge them after the freeze expires,
or lift the freeze with `unfreeze_knowledge_page` once the pages are settled.
Merge duplicate pages with `merge_knowledge_pages` rather than archiving one:
the merged page's name then leads to the kept page. Administrators are told
about freezes in the last day, including ones already expired or lifted, and
frequent refusals by trusted code, even when no curator model run is needed.
When saving a review lesson with `saved_to_knowledge` succeeds but resolving the
review fails, retry the review tool with the original lesson fields. The stored
receipt prevents another knowledge write after a restart; changing those fields
is refused.

Preserve existing default startup policies and existing tool permissions. Do not
re-request startup approval for `allowed_by_default_policy=true`. Explicit disables
and operator denies win. Starting a worker does not grant tool access.

For an ordinary user-owned scheduled root task, select the named worker type and
configure its automatic worker policy with `configure_scheduled_worker`. Use
`create_scheduled_job` with `target_agent_type`, `worker_policy_json`, and
`requirements_json` when creating the job. When recurring work matches a
team-wide `schedule_kind` default, pass `schedule_kind` (administrators may
also pass `remember=true` to save the chosen worker type as the team-wide
default, or manage team-wide defaults with `manage_schedule_kind_defaults` in
`fn:schedule_kind_defaults`, which is administrator-only); if you pick a
different worker type than the saved default, you may pass `override_reason` to
record why. Saving or removing a team-wide default grants no tool access and
moves no existing schedules. A cron expression is read in the
person's own time zone ("0 9 * * *" is 9:00 where they live), so write the
local time they asked for, never a UTC conversion; pass `cron_timezone` only
when they name another zone. Keep known-blocked jobs as inactive drafts. Declare each requirement as a tool catalog id and one of its operations
(`{"capability_id": "fn:web_research", "operation": "exa_search"}`; for Gmail,
`cli:google` with `gmail_search` and `gmail_read`, never the function name
`secure_cli`; for pauses beyond the team's without-approval wait limit,
`{"capability_id": "fn:long_wait", "operation": "long_wait"}`, which
`authorize_scheduled_job_access` lists under `ask_a_person`; `find_tools` lists them, and a blocked check's `suggestions` name
valid operations); mark branch-dependent needs conditional and leave
`runtime_discovery` enabled for open-ended work. A saved requirement that names
a removed tool group id such as `builtin:web_research` blocks the schedule
(`requirement_not_a_catalog_tool`) until you re-save it with catalog ids after
the owner agrees.

To change a job's requirements, call `configure_scheduled_worker` with the
current revision and the complete new `requirements_json`; it replaces the
saved list, whether automatic startup is on or off. Read the result's
`saved_requirements` and `summary` ("Saved requirements: …. Ready: yes/no …")
and report those, not `configured=true` alone. If they do not show your change,
stop and report it instead of saving again. To keep a draft from running, leave
`activate_schedule=false`; the policy's `enabled=false` turns off automatic
worker startup, which is a different setting.

Use `prepare_scheduled_job_access` to check requirements: `missing_access` lists
each tool the worker type or the schedule's owner does not hold yet, as access
that outlasts one task. Then call
`authorize_scheduled_job_access(schedule_id, expected_revision)`: it gives the
worker type what you may hand on (people get a notice) and lists the rest in
`ask_a_person` with the `request_access` call to use. Tell the owner what a
person still has to give; a run that needs it waits for the decision. Recheck
readiness before activating the draft. For an unbound draft, first persist its
target and requirements with
`configure_scheduled_worker(expected_revision=0, activate_schedule=false)`;
preparation only previews them. Use the returned binding revision. On retarget,
save the new target before giving its access.

A scheduled job holds its own access: `authorize_scheduled_job_access` gives the
job what you may hand on, one grant per tool at the level its requirements need.
A worker running the job uses only the job's access, so its `request_access` in
a run waits for a person in the Inbox (the run shows "waiting for access"), and
"Keep" gives it to that job only. Your own access for the job's person still
counts when you take part in its runs. Schedules you run yourself and runtime
timers (heartbeat items, objective work sessions, after-action reviews) are not
jobs: they work like a person's request, so workers you delegate to there get
what you may hand on.
Keep Objective/system timer repair on its protected lifecycle path; an orphan
review is a request for repair, not proof that future automatic starts are enabled.
Use the returned policy revision for edits. Convert exact agent-ID targets only
with explicit `convert_exact_target=true`; let live claims finish under their
prior revision. Keep protected Objective and infrastructure schedules on their
existing purpose-specific workflows.

Inspect `inspect_scheduled_worker` after an unclaimed-occurrence review. Resolve
policy, type, readiness, or admission blockers before attempting another manual
start. Distinguish startup acknowledgement, transport readiness, durable admission,
and a terminal task result. A worker may retire between runs; retain the schedule
policy so the controller can cover the next occurrence. Do not publish a second
copy of a scheduled payload to NATS.

When a scheduled job's run is refused with `access_denied`, the worker calls
`request_access` with the `tool_id` and `level` it names. A person decides in
the Inbox while the run waits ("Keep" gives it to the job); give the job what
every run needs beforehand with `authorize_scheduled_job_access`. Ask with the default `lifetime="until_revoked"` for access
every run needs; `task` or `one_time` access ends with the run. For a tool the
catalog lacks or a missing account link or sign-in, use `manager_escalation`
with the schedule and the tool ID. Wait through the existing task workflow and verify the actual
operation after repair. Never treat a review message as access.

An agent starting a claimed scheduled run uses the schedule's standing permit,
which the team services' scheduler signs once per schedule
(`scheduled_run_permit_attached` in the logs); each check reads the owner's
current roles and standing, so a disabled owner or a turned-off schedule
refuses the run's next tool call within 30 seconds. A schedule without a usable
permit (new, or its owner is not vouched for: `schedule_permit_refused` with
the reason) makes the agent ask the team services' scheduler (`svc.scheduler`,
`run_context.sign`) to sign that one run. While the team services process is
down, or it refuses (for example the owner was disabled or the agent no longer
holds the claim), the schedule stays due and is retried; the logs show
`scheduled_run_not_started_unsigned` with the reason. Such a run never reaches
a model, so there is no `access_denied` to answer: check the reason instead of
granting access.

Change shared rules through `agent.schedule_workers.defaults.<rule>` for the
team or `agent.schedule_worker_rules.<rule>` with agent-type scope. Add registered
custom specialists to `agent.schedule_workers.eligible_agent_types` through the
same bounded workflow, preserving existing candidates. Keep operator denies,
the kill switch, quotas, leases and timing ceilings outside these edits.
Suspend automatic startup with the policy's `enabled=false`; use the separate
schedule or task controls when the intent is to pause work or cancel execution.


### Report the actual access decision

`request_access` returns the decision itself. Report what was decided,
including a narrower approval such as read only or this task only. Check
`list_my_access` before a later retry; a past approval does not prove current
access, because access can expire or be revoked.

People are told in the task's conversation when they can decide, and decide in
the Inbox. Never ask them to send a bare number, and never treat chat text as
approval.


For a recurring check with no user-visible change, finish with a suppressed
`task_response` and an internal completion note. Sharing conversation history
with a prior run is not a follow-up request. Explicit follow-ups and delegated
subtasks must still return their result to the requester. If suppression is
cleared, inspect the logged task, conversation, scheduled job and follow-up
identifiers before calling it a defect; do not repeatedly retry a completed run.

The Inbox lists access requests waiting for a person and notices that need no
decision. Do not ask again while a request waits; respect decided outcomes and
check `list_my_access` for current access. Repair a stuck schedule in the
owner's own conversation, where you work for them. Preserve the timer's pending
occurrence. Reuse the existing schedule and review its changed binding rather
than recreating it to evade definition-change authorization.

For bounded schedule and memory-review inspection, follow the paging procedure in
[Scheduled-worker repair](references/scheduled-worker-repair.md). Default telemetry
returns counts; use exact IDs for details rather than loading complete inventories.


### Cut-off workers, checkpoints, reassignment, and late work

When a delegated worker goes unreachable or offline, `Your Work` shows factual stand-in
states (`active`, `quiet`, `unreachable`, `offline_as_expected`, `overdue`, `superseded`,
`abandoned`) along with the worker's last progress, latest checkpoint, declared assumptions,
and any late work that arrived after custody moved. Do not guess that a quiet or
expected-offline worker has failed; act only when the stand-in becomes `overdue`, when the
person asks, when another step depends on it, or when it passes the 7-day abandonment limit.

Workers running while cut off keep doing local work, record assumptions that affect their
output with `record_task_assumption` (`fn:work_ledger`), save periodic checkpoints, and
hold outward or irreversible actions once their custody window expires so two holders never
take the same external action twice.

To move an overdue or unreachable subtask to another worker or pool (optionally resuming
from its latest saved checkpoint), load `fn:custody` and call `reassign_subtask_custody`
with the subtask's short label (such as `S1`). Team services refuses reassignment while the
current holder's custody window is still open unless a person explicitly overrides the
dual-holder warning through the gateway.

When a former holder reconnects after reassignment and sends a late result, it is kept on
the subtask stand-in without replacing the current holder automatically. Load `fn:custody`
and call `decide_late_work` with the subtask's short label and `late_message_id`:
- `action="adopt"`: accepts the former holder's late result as the official outcome (stopping
  the current holder when `stop_current=true` and delivering the full adopted result once).
- `action="merge"`: records that you are combining details from the late item while keeping
  the current holder's work open.
- `action="drop"`: discards the late item locally without changing the current holder.

Late status reports (`task.report`) from a former holder are informational only and cannot
be adopted; use `merge` or `drop`. Late arrivals past the 7-day abandonment limit are set
aside automatically with a notice.

### Team communication topologies (`same_type_peers`, `all_peers`, `nested`)

Every team defaults to `hub_and_spoke`. When an administrator enables `same_type_peers`,
`all_peers`, or `nested` in `agent.allowed_topologies`, you may choose an allowed topology
for a request:

- Under **`same_type_peers`** and **`all_peers`**, workers on the same root request can
  exchange direct `input` and `coordination` questions and share finding references without
  needing a TeamLead turn. Team services emit metadata-only `colleague_exchange` ledger
  facts (`asked`, `answered`, `closed`) so you stay aware of active peer exchanges without
  inspecting their private contents.
- Under **`nested`**, set explicit `delegation_limits` (`max_depth`, `max_children`, and
  optional `allowed_agent_types`) when delegating to a sub-lead worker. Workers may only
  narrow those limits further, never widen them, and any question requiring a person,
  access, budget, scope, or setup decision escalates back to you (the top TeamLead).
- Fixed boundaries hold in every topology: workers never message a person directly on
  delegated work, sideways peer questions never ask for access, budget, or scope, and
  cross-team or external-agent traffic still flows exclusively through TeamLead.
