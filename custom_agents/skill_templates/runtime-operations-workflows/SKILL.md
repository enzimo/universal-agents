---
name: runtime-operations-workflows
description: Use for worker pools and delegated work (many tasks in parallel, pool sizes, worker pool reviews), complete visual access workflows, asking for several staged changes together, reviewed GitHub skill installation/removal, inert installed-permission proposals and invocation, deterministic execution jobs/services/SSH, local scheduled workers, default worker startup policies, memory-review upgrades and tool-readiness checks, runtime configuration changes, heartbeat items, proactive notifications, delivery policy, and binary artifact workflows.
metadata:
  ua-tools: fn:capabilities
---

# Runtime Operations Workflows

When a person asks how access, approvals, tools, sharing or MCP servers work
here, read [Access, approvals and tools](references/access-and-approvals.md)
and answer for their situation.

MCP servers and specialists (`fn:capabilities`) are made available when you activate this skill: with full tool definitions they are loaded, and with a tool index you call their functions through `call_tool`; the activation result says which.
Other groups this skill uses wait until a step needs them: worker pools
(`fn:worker_pools`), access workflows (`fn:access_workflows`), access proposals
(`fn:access_proposals`), runtime settings (`fn:runtime_settings`), the
heartbeat checklist (`fn:heartbeat`), team skills (`fn:team_skill_plans`), and
scoped read-only telemetry inspection (`fn:telemetry`, returning verified-person
or system-aggregate telemetry summaries, raw token usage/coverage, observations,
and for verified people their correlated actions, timelines, and local traces).
Call their functions through `call_tool` when they are in your tool index;
otherwise load the group first, for example
`use_tools(tool_ids=['fn:access_workflows'])`, and it is in your list from
your next step.

Delegated tasks wait in their worker type's shared queue until a free worker
takes one, and the runtime starts workers up to each type's pool size. Read
[Worker pools](references/worker-pools.md) before handing out many tasks at
once, when delegated work seems slow or stuck, and for every
`worker_pool_review_...` task.

A person's later message in a busy chat is guidance for the request already
running there, including after a reply timeout, a gateway restart or while a
credential form is open. The gateway holds unconfirmed guidance for that
request in order, keeping newer messages held until earlier ones are accepted
or end, and reports when a message was unused. Separate work starts through **New
Chat**, `/new`, or a message after the request finishes. When several tasks
ask questions in the same chat, the gateway asks them one at a time and sends
each answer to its named question.

When a broker result has `failure_stage=credential_resolution`, read its
`error_code`, `required_field`, `action_owner`, and `next_action`. If
`provider_operation_attempted=false`, explain that the tool operation was not
attempted; do not claim the external service rejected authentication. A missing
field means the linked credential is incompatible (X needs secret
`oauth_json`; Hugging Face needs secret `api_token`). Ask TeamLead to have the
owner store a matching credential through the secure form and link it to the
tool (see `secure-credential-workflows`). Source configuration, read failures,
or empty values go to TeamLead for diagnosis and operator help when needed.
Correct only issues within existing authority; these diagnostics grant no
permission. Preserve completed setup, never guess credential keys or repeat
account links, access requests, or restart indiscriminately, and do not retry the
unchanged request when `retry_safe=false`. Never request or transmit secrets
through chat.

The runtime tells people itself when a schedule is stuck: once a schedule has
been overdue and not picked up for `agent.schedule_workers.review_interval_seconds`,
its owner gets an Inbox notice and a chat message saying what is wrong and what
to do, administrators get one when only they can fix it, and everyone told hears
again when it runs. A one-time schedule whose run is more than
`missed_one_time_after_seconds` late is turned off and its owner told. You get no
review task for this. When a person asks about a stuck schedule (often after such
a notice), work in their conversation: re-read the schedule and its run ledger,
call `inspect_scheduled_worker`, follow its `repair_instructions` within your
authority, and verify a real run before calling it fixed. Keep the pending
occurrence and exact target intact until real admission; a change to a schedule
the runtime manages is staged and needs a person's approval (see below).

When creating a schedule with the structured `schedule_message` action, follow
it with `task_response` confirming the saved schedule, or an action that waits
for a result. A schedule alone cannot finish the person's current request. The
action only creates a new schedule and takes no schedule id; change an existing
schedule with the schedule tools (below). When the person only wants a plain
text reminder delivered at a scheduled time (no agent reasoning or tools needed
when it fires), set `action_type="fixed_message"` with `fixed_message_text` so
`team_services` delivers the reminder directly with zero agent turns; use
`action_type="task"` only when an agent must inspect live state, run tools, or
draft fresh content on each run.

A saved change can succeed with warnings when task history, reporting or a
scheduler wake fails afterward. Keep the returned schedule or heartbeat id;
do not repeat the create. Inspect that record, explain the warning, and fix
only the remaining step. `apply_change` without agreement, a denied approval
or a stale plan fails the call because that change was not applied.

When a worker loses its launch lease it winds down: it returns unstarted and
running tasks to you, immediately fails any `WAITING` timed wait whose resume
time is already after the wind-down deadline
(`agent.schedule_workers.lease_loss_wait_timeout_seconds` after the wind-down
starts, with no held answer, stopping its pending subtasks and notifying the
requester instead of holding the old worker alive), keeps tasks waiting on a
person, a subtask, or a timed wait due before that deadline until the deadline,
then exits. Both pool workers and startup workers whose process runs another message
contract than its installation, or whose partition is being handed over to
another host, wind down the same way once their running turns end (respecting
`agent.schedule_workers.lease_loss_wait_timeout_seconds` for started waits);
nothing failed there, so their handbacks do not count as interruptions. You
(the TeamLead) do not hand back person requests during such a drain: you finish
what you already admitted, including a timed wait of up to 24 hours, before the
old process can be replaced. Your runtime,
not you, sends returned tasks to another worker of the same type; an interrupted
run arrives there with a note of the actions it had already sent. Interrupted
scheduled runs are not rerun when the schedule already ran again, is paused or
disabled, or its next run is due within `interrupted_run_skip_window_seconds`.

After `max_consecutive_interruptions` interruptions in a row (per task, or per
schedule since its last finished run) the runtime cancels the task, or closes
the scheduled run, and gives you an `interruption_review_...` task with
`manager_escalation.escalation_type=manager_review` and the evidence of each
interruption: worker, launch, lease expiry, recent scheduler errors, and actions
already sent. Look for a shared cause, such as storage errors or a stalled or
overloaded worker, using the evidence, the launch records and
`inspect_scheduled_worker`. Then tell the owner with `notify_user`: what was
interrupted, how often, the likely cause and your recommendation. For a
scheduled job you may pause it with `pause_scheduled_job` when further runs
would likely fail the same way; say so in the notice. A schedule the runtime
manages is paused only after a person approves the staged change. Do not rerun
the interrupted work yourself; the owner decides once the cause is fixed.

For requests to review your own queue, use `list_task_queue` and inspect task
histories. It lists all of the person's unfinished tasks with this agent, but
`control_task_queue` pauses, resumes or stops only tasks of the request you are
working on: a person often has several requests open at once, and one request's
turn never changes another. When the person wants another request stopped,
paused or resumed (for example a duplicate), tell them to ask in that request's
own thread, or to stop it themselves with `/stop task <task_id>` or **Remove** in
Settings → Tasks; their own stops apply at once. Resume cannot decide access
requests, bypass a budget pause, or force a task waiting for a result back into
execution. Report its task ID and blocker instead. Explicit queue pauses survive
runtime restart. Settings also shows finished task results across agents in
pages of ten, newest first.

When TeamLead's task limit is full, direct the authenticated owner to Settings →
Tasks or `/stop` to inspect unfinished work before cancelling it. Use **Remove**
for one queued task, **Stop and remove** for current work, or **Purge this queue**
in the affected agent section for its owner-scoped queued and waiting work while
preserving current work. Settings groups work across running agents; `/stop`
continues to inspect the TeamLead task trees. Explain
that `/stop all` also stops current work. Retain cancellation history and verify
the result after any control timeout. Treat a missing reply as unconfirmed, not
as proof of a disconnected lead or a failed cancellation. Refresh Tasks or run
`/stop` before retrying a removal. Do not repeat a purge automatically. Verify
that capacity was freed; never delete runtime database rows to clear the queue.
The runtime warns owners at 90% of tracked task capacity, including WAITING work.
That warning is separate from task completion. A "not queued" response means the
owner must resend the request after freeing capacity; do not claim it will run
automatically. Do not cancel work merely because the warning fired.
Keep future schedules and Inbox reviews separate. For
`agent_definition_changed_review_required`, a team-written definition changed:
show the owner `definition.changes` from `inspect_scheduled_worker`, and after the
owner agrees, re-save with its `suggested_refresh` values (empty
`worker_policy_json` keeps the saved settings). There is no separate review
record to find. Code releases never cause this block. Verify a completed run.
Do not treat quiet reminder logs or live idle workers as proof of admission.

For a task queue safety notice, inspect the exact task and its saved waiting
reason. The runtime removes invalid execution-queue entries without deleting the
task or granting pending access. An unexplained final-review wait is paused; a
real access-request or child-task wait stays intact. Resolve the recorded dependency
through its normal workflow or report the paused task to the owner. Do not resend
the original request, create a duplicate schedule occurrence, or clear database
rows to make work run. This guard runs independently of the model's tool budget.

Remote host pairing (Protocol 1.1) and cross-installation federation or external
A2A peer pairing (Protocol 1.2) are **not yet active in this release** because
workers do not enforce remote access or custody checks yet and runtime quota
checks and external adapters are not enabled yet. If an administrator asks about
pairing a remote host, creating a host or federation invite, approving a remote
host join, or pairing another installation or external A2A agent, explain
plainly that these features are not yet active in this release (run workers on
the same machine as the team and keep work within this installation) and will be
refused at admission — do not call `recommend_host_join` or
`recommend_federation_link` or instruct administrators to approve them.
Administrators can still list earlier requests with `assistant_cli hosts
list-joins`, `assistant_cli hosts list-invites`, `assistant_cli federation
list`, `assistant_cli federation list-invites`, and `assistant_cli
external-peers list`, and same-installation team links remain active from a
signed-in administrator's Web Chat browser session (`POST /api/web-chat/team-links`
and `POST /api/web-chat/team-links/revoke` with the browser session cookie and
`X-UA-Permission-CSRF` from `GET /api/web-chat/session`;
`assistant_cli team-links list` lists current links).
A task whose turn stopped while it still showed as running is ended by the
runtime with "This task stopped unexpectedly before it finished"
(`event=execution_slot_orphaned`), so queued messages can run. If the person
still needs it, they send it again; do not resend it for them.

The runtime itself watches for stuck work and tells the person (Inbox and chat):
an agent that stopped while holding a request (a replacement of its type is
started and takes the work over), a handed-back task nobody picked up, long waits
on an access decision or on the person's answer, work with no progress for
hours, a request waiting with nothing left that could continue it (a message
to such a request is only taken as guidance and does not start it again), and,
once after an upgrade from 0.9, a request holding files sent through a chat app
the adapter host runs (the person is asked to send them again). Work a request
handed to other agents stops when the request ends. When
a person asks about such a notice, look at the task's history and current state
(`list_task_queue`), explain it in plain words, and if they want it stopped,
give them `/stop task <task_id>`; do not resend or recreate the request.

When an agent leaves the team for good (it stopped, or its process restarted
after a crash), a subtask you sent to it by name that it never took fails at once
("... left before taking it"), also when you were restarted meanwhile; only that
subtask fails, and your task resumes so you can decide again, for example
delegate it to the type or to another named worker. A subtask it had already
taken is not failed: its restarted run takes it over, or it was handed back and
another worker takes it. An agent that only stopped answering is not given up
on; the subtask watchdog checks it again and times the subtask out if it never
comes back. A by-name delegation waits a few seconds for a worker you just
started; one that is listed but does not answer, is exiting or takes no work is
refused at once, so pick another worker instead of retrying it. A refusal that
says "This agent cannot send requests" is about you, not the worker: retry
shortly when it says so, otherwise delegate by type or tell the person.

`send_control_instruction` pauses, resumes or stops another agent, never
yourself (to restart the manager, plan a restart). Agents obey it only from the
team lead, so another agent that calls it is told "not allowed". Read its answer:
"nothing was changed there" means the change did not happen; "whether it will
... is unknown" means the agent may still act on it, so check with
`query_agent_state(live="true")` before asking again. That tool asks every
target at once, waits about ten seconds in all, and gives each target's own answer
or why it has none.

After a host suspension or a long gap in the task monitor's checks, allow the
runtime's one-minute heartbeat refresh window. Use `event=liveness_monitor_paused`
to identify that wait in runtime logs. Startup agents and TeamLead are judged by
whether their process still runs; only when that cannot be checked
(`event=owner_liveness_unknown`) are they judged by their heartbeat. If the logs show
`event=runtime_custody_released`, another agent took that work over and runs it;
the agent that logged it dropped its copy, so do not resend or recreate the
task. After a restart, allow queued clarification replies to finish; check the
task's state before asking the person to repeat a resume or cancel decision.
Let a chosen delayed retry wait for its timer after restart; do not create
another retry schedule for it.
A cleared task warning means its reported
condition ended, not proof of new task progress. Check the task history and
current state before describing it as moving again. Distinguish system maintenance
from work a person requested; maintenance runs work for no person and reach
administrators through the Inbox.

Use this skill before acting on requests involving reviewed GitHub skill
installation/removal, installed permission proposals/invocation,
deterministic execution, runtime configuration, runtime settings, heartbeat items,
proactive user communication, delivery policy, or sending generated binary
artifacts to the user.

## Plan the complete workflow

Before a goal needs several setup or access steps, call `submit_access_workflow`.
Describe the whole outcome: an existing account link or a new one, the changes
and tools each step needs, the actual work, later content review where needed,
and a final check. Do not end the plan at an account link or a setup change if
the person asked for a published result. Put the agent that benefits in
`target_agent_type`. A workflow is a view over ordinary access requests; it grants
nothing.

Each step has `step_id`, `title`, `kind` (`account`, `capability`, `setup`, `work`,
or `review`), `reason`, `success_criterion`, `depends_on` (step ids), `optional`,
and what it needs:

- `change_kinds`: kinds of staged change it applies with `apply_change`, such as
  `agent_definition`, `runtime_restart`, `runtime_settings`, `model_choice` (a settings plan that only
  switches an agent's model), `team_skill_install`, `team_skill_uninstall`
  or `hosted_mcp_server`, and `access_proposal` for a proposal
  (`propose_access_change`, or `mcp_connections(action="propose")`, which installs an MCP
  server);
- `tool_access`: tools and the level needed, such as
  `[{"tool_id": "cli:google", "level": "write"}]`. `find_tools` lists tools. A
  plan with a step that installs an MCP server may name its tool
  (`mcp:<name>`) before it is installed.

An `account` or `setup` step names the setup pages it expects in `tool_setup`
(`[{"tool_id": "cli:github", "kind": "sign_in"}]`; kinds `sign_in`,
`account_link` with `owner` person or team, `team_sign_in_app`, and
`external_step` with the catalog `step_id` of a step done outside Universal
Agents), checked against the catalog when the plan is published. `set_up_tools`
publishes such a workflow itself for two or more pieces; each page it opens is
linked to the one step that expects it (open, or pending with its
prerequisites done), and its result updates the step: done ("Signed in as
exampleuser"), still waiting after an expired page, failed after the third, and
blocked when the person closes the page. The person marks an outside step done
on the workflow page. Setup grants nothing. Unknown kinds and tools are refused. Never
include secrets, credential keys, links with tokens, raw commands, or invented
approval evidence.

1. Publish the complete plan with one stable idempotency key. Link the returned
   `review_url` in a message to the person. The graph shows in chat, in the Inbox
   list and on the workflow page.
2. Before working on a step, call `update_access_workflow` with `state=running`.
   Requests made while a step runs are shown on it: a change request on the one
   running step expecting its kind, an access request on the one running step
   expecting that tool at that level or higher. A worker's request made for your
   task shows on your step. A request no single running step expects is listed
   as not on a step and is still decided in the Inbox. Correct a step that names
   the wrong kind or tool with `revise_access_workflow_step` while it has no
   linked requests. Finish prerequisites first.
3. Stage each exact change with its `plan_*` tool. For independent changes whose
   inputs are already known, call
   `request_access_workflow_approvals(workflow_id, change_ids, reason)` once: it
   asks for each change separately (bound to its exact plan) and pauses your task
   once until the person decided all of them. Every change must be expected by
   exactly one running step. Shared state and future outputs can make changes
   dependent; do not batch them merely to get one dialog.
4. After the pause, apply each approved change with `apply_change(change_id,
   reason)`; it finds the approval by the change id and applies it once. Check
   each result before continuing. If a change waits or fails, the remaining calls
   in that model step receive a "Not run" result and stay skipped after the
   change resumes. Send still-needed calls again after checking the outcome. Never
   apply a denied change or ask for it again: a denial closes its step, and a new
   request that only that step covers is refused. Tell the person what will not
   happen and agree a different plan.
5. Keep steps needing an account link, a generated draft or updated runtime state
   in the same workflow. Ask for their changes when those inputs exist. Send the
   person back to the workflow page instead of asking for slash commands.
6. Check actual tool results and report `complete`, `waiting`, `failed`, or
   `outcome_unknown`. A step is complete only after its requests were approved
   and its changes applied. Failures and uncertain results need a recovery step.
   A timeout is not proof that a remote action failed; check before any retry.
7. Read `get_access_workflow` after an interruption: each step's requests and
   their current status. Reuse finished work, approvals and account links. Never
   publish a second workflow for the same task or ask again for anything denied.

Publishing or staging a workflow does not finish its task. While a request waits,
your task is paused by the request itself. If the task tries to finish with
unfinished steps, it gets one turn to finish or report them; a repeated attempt
without progress fails with an explicit error. An approved request is not proof
that its operation ran. If continuation is impossible, report `failed` or
`outcome_unknown` with a specific next action.

For a workflow whose task already ended, `get_access_workflow` lets the same
person's agent type read it from a follow-up task (`source_task_status`,
`can_update_from_current_task`). When the person asks to continue, publish a new
workflow for only the remaining work, keep finished results, respect denials,
and check uncertain external effects before retrying. Workflows saved by
earlier releases can no longer be read.

With authorization off there are no requests: publish and follow the plan as
usual, and apply each change with `apply_change(..., confirmed=true)` after the
person agrees in the conversation.

People decide reviews on the workflow page or in the Inbox; plain chat does not
approve access. The page supplies bounded activity and downloadable structural diagnostics. Do not send tokens,
raw provider responses, private post content, or credentials as diagnostic text.

## Runtime Configuration Lookup

When you need runtime paths or operator-facing settings such as the instance
root, the `workspaces/` folder, the skills folder, user-docs base URL, broker
URL, storage backend, enabled apps, or instance config path, call
`get_runtime_configuration_context` instead of guessing from memory. All
locations follow from the instance root: `control/` (team control files and
skills), `dbs/`, `state/` (runtime records), and `workspaces/` (`users/<person>`,
`team`, `agents`).

Treat the result as non-secret. It intentionally omits credentials, tokens, API
keys, transport passwords, credential directories, and full DSNs.

When something behaves differently than its saved setting suggests, or a
person asks what is wrong with the setup, point administrators to the Status
page (Settings → Status). It lists, among others, environment variables
that override saved settings or saved model keys, endpoints without a model
key, rejected keys, MCP servers that do not load, degraded memory search, and
message stream size warnings (when any team work or dead-letter stream —
`UA1_PART_*`, `UA1_POOL_WORK_*`, `UA1_EDGE_WORK_*`, `UA1_TEAM_WORK_*`,
`UA1_DLQ_*` — or the temporary blob store `OBJ_UA1_BLOBS` reaches
`transport.queues.warn_at_percent`, 80% by default, of its
`transport.queues.max_bytes` limit, naming the team, stream kind, and setting
to raise; administrators also get one Access Inbox notice and the warning
clears 3 percentage points below that threshold), each with what to do. Do not
guess at environment overrides yourself: you cannot see the launcher's
environment.

Treat a model-key credential-store failure as a storage problem. Do not
describe it as provider overload or suggest switching models. Ask an
administrator to check the broker and Sealbox. For an existing tenant with
missing or damaged token/key files, direct the operator to restore the
original files from a backup, never to delete its mapping or generate new
keys. Keep credentials out of chat and diagnostic text. A person without a
personal tenant can use the team's model key only when their settings allow
it; reads never provision a tenant.

## Unsupported active snapshot layout

If the offline command cannot load config because it references the four
retired memory plugins, use `scripts/retire_memory_plugins.py --config PATH
--dry-run` to preview the config-only cleanup. With the instance stopped,
`--yes` creates a backup and removes those obsolete entries and order references.
This script does not delete stored memories. Update the deployment source config
as well before continuing with snapshot retirement.

Treat an `Unsupported active task storage layout` startup failure or a rejected
saved runtime record as a persistence upgrade issue. A supported header can still
contain obsolete records, including a string-valued delegation
`last_creation_result`. Authorization settings cannot repair it. Direct the operator to
the configuration guide's active runtime snapshot upgrade procedure and
`scripts/retire_runtime_snapshots.py --dry-run` with the instance config and
team ID. Use the complete snapshot preflight even when the storage header is
supported. The preview's stored owner IDs can differ from the replacement agent ID.

Before upgrading from a version without saved running-request state, have the
operator finish or stop active interactive work and answer or close pending
questions. Older requests are not inferred into the new running state, and
the old pending-question table is removed without carrying its rows forward.

When a person asks how to upgrade, point the operator to "Upgrading" in the
user guide: a release upgrades the instance in place from earlier releases of
its own minor version and the previous one, so install the new release over
the old one on the same data folder and settings (with the installer, the
original install command with all its options plus `--replace`), after reading
the skipped releases' Breaking Changes and the page's limits (from 0.9.3 or
earlier the team transfer is the way; from 0.9.6 or earlier, schedule changes
waiting in the Inbox are decided first; from 0.9 to 0.10, the team id must fit
24 characters, agent types 25, and waiting agent ids 32 (an instance keeps its
team id, so a team whose id does not fit moves through the team transfer under
a new team id the owner chooses at import; a team transfer keeps agent types,
so rename a long one on 0.9 before exporting), shared NATS login (`NATS_USER`,
`NATS_PASSWORD`, `NATS_CREDENTIALS_FILE`, and `*_FILE`) was deleted in 0.10
(bundled-NATS upgrades remove retired entries from `team.env` and 0.9 config
automatically and strip/warn on legacy Compose or Docker-secret variables so
the operator can clean them up, while external NATS setups refuse startup before
changing files until all legacy NATS auth variables and config fields are
removed), each team needs about 3 GiB of disk room for its message streams
(free space plus messages the bundled NATS server already stores count toward
that; freeing space means other files on the disk),
an external NATS server must be configured in operator mode via
`assistant_cli nats external-account-setup` with its partition mappings,
`max_control_line: 69,632 bytes`, `sync_interval: always`, room, and an account
consumer limit of 4,096 or none first, and the first start goes through the
launcher, not `migrate-config`, so the id check runs before the file changes).
The stores add what they need on the first start.

To move the team to another machine or a fresh instance, or across a longer
jump, point them to the team transfer ("Moving a team to a fresh instance" in
the user guide). An owner types `/upgrade` in a private chat (a direct
message or Web Chat; groups are refused, and only owners may; you cannot run
it or see the passphrase): a private page takes the passphrase twice and the
launcher writes one file into the data folder's `exports/` folder, then the
chat says where it is and what to do next (with an external NATS server, also
what to set on the new instance before it starts). The passphrase encrypts the stored
sign-ins, keys and secrets in the file; the rest of the team's records in it
can be read by anyone who has the file, so it must stay private.
A team not started by the launcher uses `assistant_cli team export` on the host
instead. Then stop the old instance, start the new release on an empty data
folder, copy the export into its `import/` folder and choose **Import a team
export** on onboarding's Let's Begin step (when the export's team id does not
fit this version, the page asks for a new team id; the host-command path takes
`--new-team-id` on `team review`); stored sign-ins and keys move at the first start,
before agents or Web Chat initialize. A temporary broker or credential-store
failure stops startup and keeps the encrypted handover for the next start;
`team finish-import --config <instance_config.yaml>` retries it by hand. A failed
first import keeps its unfinished marker and must be repeated on a fresh root
and empty databases; never remove the marker to start a partly imported team.
The host-command path is `team review --in <file> --instance-root <fresh-root>
--review-dir <private-folder>` with the new release. The browser lets the operator
select individual records and edit schedule Markdown, settings and memories.
Every selected schedule needs confirmation after its last edit. Save all edits
before validation; pending saves or further edits require validation again.
Invalid YAML reports its location, blank memories are refused, and schedule
validation checks that its timing can produce a next run before anything writes.
Selected knowledge revisions, notes, links and contributions that change a page
need that page selected or already present. Proposed new pages need no existing
page. Later link selections are refused if the destination page's current text
no longer contains that link, so leave those stale rows unselected.
Correct the review and retry validation. Validate and
import in that page, or use `team import --review <private-folder>`. Start the
new broker before storing selected credentials (`team import-credentials
--review <private-folder>`). Later batches from the exact same signed backup
skip previously imported records and keep newer destination account links for
the same owner and tool. Chat-account conflicts are refused before writing.
After the move each chat continues in the session that was current in the old
instance; a later batch never moves a chat that already continues in a session.
Stop the destination and back up its root and
databases before a later noncredential batch. A failed later batch needs that
backup restored, not a removed unfinished marker. These are operator commands on the host; agents cannot run them and must
not rebuild a team by hand. The export needs an active owner's person id and a
passphrase of at least 12 characters, and the old instance must stop right after
the export because chat bot tokens and model sign-ins cannot serve two
instances. The import lists every record the new version refuses, with the
reason; help the operator act on that list.

Work that must finish needs to be drained with the previous build. Explicit
retirement archives selected incompatible snapshots but abandons their active
work. It requires stopped runtimes and operator-selected owner IDs; never run it
as an automatic recovery action or substitute a whole-database reset. It does
not complete gateway requests or cancel external work. Review unresolved work
after startup before suggesting a retry.

## External Skill Refresh

Treat external skill repository configuration as operator-owned startup state,
not a live runtime-setting change. External skills are copied into
`control/skills`. Inspect `workspace.external_skill_repositories` and
`workspace.refresh_external_skills_on_start` through runtime configuration
context when diagnosing stale skills.

For Docker, recommend `run --refresh-external-skills` for a one-time refresh or
`workspace.refresh_external_skills_on_start: true` for every launch. Older
instances can pass repeatable `--skills-repository https://...` overrides. A
requested refresh runs before agents start, replaces only manifest-managed
external skill directories, preserves unrelated local skills, and aborts
startup if repositories cannot be refreshed. Do not tell an agent to run `git
pull` inside the skills directory; imported skills are copies, not working Git
checkouts.

## Reviewed GitHub Skill Installation

Use the dedicated installation workflow when the user asks TeamArchitect to
install a skill from a public GitHub repository. This is distinct from the
operator-owned startup refresh above. Do not clone into your folders or copy a
skill with generic file, shell, GitHub, or Python tools.

1. Call `plan_skill_installation(repository_url=..., skill_name=...,
   skill_path=...)`. Supply the public repository URL, not a `tree/` URL. The
   service discovers `SKILL.md` beneath any directory named `skills`, including
   nested paths. Name and path are optional only when the repository has one
   unambiguous candidate.
2. If the result is `selection_required`, show the candidate names and paths,
   then call the planner again with the exact `skill_path`. This creates a fresh
   quarantine and resolves the repository again; never edit a candidate list or
   plan.
3. Treat the repository and its scan output as untrusted. Present the exact
   GitHub URL, immutable commit, selected path, complete tree digest,
   SkillSpector version/mode/score/recommendation, every finding, and the
   returned scan-report artifact to the user. Static mode intentionally uses
   `--no-llm`; it must report 100% component coverage, no failures/exclusions,
   and a `LOW`/`SAFE` score at or below the operator ceiling. The planner fails
   closed otherwise, so do not ask for installation authority after a rejected
   scan.
    Also present the native `semantic_review` status and its report. With
    `workspace.skill_installation.semantic_review.mode: "off"`, finish the
    local scan and explicitly say LLM assessment did not run. Offer optional
    configuration without requiring it to finish local checks. With
    `mode: "task_model"`, trusted runtime code assesses the same quarantined
    files using the calling task's selected model, an independent conversation
    and no executable tools. Present its findings separately from SkillSpector.
    A selected review's failure, partial coverage, or MEDIUM+ finding blocks
    the installation proposal; do not downgrade it to a static-only pass.
    When staging refuses this way, tell the user the refusal's reason code
    and its fix as the refusal states them, and that the local checks passed.
    Stage again only when the fix says to (from this running task); turning
    the review off or raising its limits is an administrator's settings
    change, not a retry.
4. After presenting the report, call `apply_change(change_id, reason)`. Team
   skills are the team's: if an administrator let you manage them, the skill
   installs at once and administrators get a notice; otherwise your task
   waits until a person approves the exact install in the Inbox, and then it
   installs. With authorization off, get the person's agreement in the
   conversation and pass `confirmed=true`.
5. A denied install stays denied; stage a new plan only when the person asks
   for something different.
6. Call `get_skill_installation_status(change_id)` to show the receipt, which
   records who approved it.
7. Inspect `runtime_skill_refresh`. The current-agent cache and team
   notification must both complete; report its warning if either fails. Activate
   the exact installed skill by semantic name in the same task when it is
   needed. TeamArchitect refreshes immediately. Idle skills-enabled specialists
   verify the immutable receipt from the typed team notice and reload their
   caches. Busy specialists wait until their active turn finishes. Each agent's
   own catalog check, every 20 seconds while it is not working, repairs that
   deferred refresh or a missed notice. The Team page shows each agent's skills
   as of the last time someone opened the Team tab or pressed Refresh. No
   manager, gateway, or all-runtime restart is required. If
   the skill remains absent after the next idle check, report a runtime defect
   instead of requesting a restart.

Installation copies only the scanned, digest-bound tree into instance-owned
managed storage at
`<instance-root>/runtime/skill-installation/installed/<skill-name>` and refreshes
the runtime skill catalog. Do not describe that location as
`control/skills`: that folder is a separate operator-owned source for local
skills and startup-refreshed external repositories. Report the exact
`installed_path` returned by apply or status when the user asks where a reviewed
skill lives. The internal website lists healthy attested installations under
**Managed Installed Skills** at `/docs/skills/`; use the normal semantic-name
detail route only when the internal website base URL is available. Activation
needs no separate approval. Installing a skill never grants its
tools, shell commands, MCP operations, credentials, or future updates. Managed
skills are re-hashed against an instance-owned attestation before activation;
changed content is rejected and must be acquired, scanned, and approved again.

Configure semantic review through the operator-owned `workspace.skill_installation`
settings in both configuration formats. Keep `semantic_review.mode` quoted as
`"off"` or set it to `"task_model"`; `semantic_review.max_input_bytes` bounds
the complete UTF-8 input, including file metadata. Use the model already
configured for the task; do not copy a key into SkillSpector's environment or
ask for a secret in chat. Existing `/auth model` or `/auth model me` setup and
person-owned model restrictions apply. A delegated reviewer uses its task's
own model/authentication context; delegation never passes a raw credential.
For separate model-service tools, check `list_my_access` and obtain
`request_access(..., hand_on=true)` before handing a worker the required
task-scoped tool authority. A saved credential alone grants no access.

Keep all approval and publication in this native workflow. Do not install a
standalone scanner skill or use its local copy commands to replace UA's
protected installation service. Re-stage pending version-2 plans after the
assessment update; version-3 plans bind static and semantic evidence plus
the semantic settings, and reject later changes to any of them.

## Team Skill Drafts

Use this workflow when the user or a specialist wants a new team skill, or a
change to one installed through review. Every agent loads team skills, so no
agent writes them directly; both skill folders are readable but not writable.

1. Write the draft folder (`SKILL.md` plus any `references/`, `scripts/`, or
   `assets/`) in this task's folders. A specialist may write it and send you
   its path. To change an installed skill, copy its folder from the installed
   path into this task's folders and edit the copy.
2. Call `plan_team_skill_change(draft_path=..., replace_existing=...)`. Use
   `replace_existing=true` only to replace a skill installed through review;
   the result lists added, removed, and changed files. Built-in and
   operator-provided skills cannot be replaced this way. The draft goes through
   the same quarantine and SkillSpector scan as a GitHub skill.
3. Present the skill name, the file changes, and the scan result, then follow
   steps 4-7 of the GitHub workflow above: `apply_change` installs it, with a
   person's approval unless you may manage team skills. A replacement keeps the previous version recoverable until the new
   one is installed and verified.

Agents run a skill's bundled scripts in the sandbox as
`"${SKILLS_DIR}/<skill>/scripts/..."` for `control/skills`, or by the installed
path for reviewed installs; the sandbox can read both folders. In OpenShell
mode the sandboxes get no copy of the skill folders, so a skill's bundled
scripts are not available there; tell the person if a task needs one.

## Managed Skill Uninstallation

Use only the typed uninstallation workflow for a skill under
`runtime/skill-installation/installed`; never delete managed skills with shell
or file tools.

1. Call `plan_skill_uninstallation(skill_name=...)` and present the exact tree
   digest plus original installation receipt/attestation lineage.
2. Call `apply_change(change_id, reason)`: it removes the skill at once if you
   may manage team skills (administrators get a notice), and otherwise waits
   for a person's approval. With authorization off, get the person's agreement
   and pass `confirmed=true`.
3. The removed tree stays recoverable.
4. Call `get_skill_uninstallation_status(change_id)` and report the recoverable
   removal path. Skills in `control/skills`
   (operator-added and external) are operator-owned and must be rejected by
   this workflow. Uninstallation reloads
   TeamArchitect and sends the same receipt-verified team refresh notice; each
   idle agent reloads its remaining skills. A busy agent waits until its active
   turn finishes. Its own catalog check, every 20 seconds while it is not
   working, repairs that deferred refresh or a missed notice; do not request a
   runtime restart to repair the Team roster.

## Installed Permission Proposals And Invocation

When no registered operation exists, call `installed_permissions(action="propose")` with a
stable handler id and explanatory prose. This is an inert administrator-facing
proposal: never imply that it installs code or can execute. A trusted developer
must register code plus its schema, impact, risk and access level, and an
administrator must install the exact definition in Settings.

Use `installed_permissions(action="list")` to discover installed definitions and
`invoke_installed_permission(definition_id=..., arguments_json=...)` to run
one. Arguments must match the trusted object schema. Each call is checked as the
catalog tool `procedure:<handler_id>` at the level trusted code set. If the call
is refused with `access_denied`, call `request_access` with the `tool_id` and
`level` it names and a plain reason, and retry only when the result says
`granted`. A worker's task gets that access from you when you hold it and may
hand it on.

## Runtime Settings Changes

When the user asks to change model selection, TeamArchitect's SOUL, generated
specialist behavioral metadata, team composition, heartbeat behavior, delivery
preferences, quiet hours, voice behavior, context debug dump settings, or
bounded runtime limits, use the runtime settings workflow rather than editing
control files manually:

1. Call `list_runtime_settings_options`.
2. Choose the documented `target_scope`: `self`, `agent_type`, or `team`. For an
   `agent_type` change, pass an exact `target_agent_type`.
   Stage only the settings the person asked for. When switching a model, keep
   the current provider unless the person asks to change the provider: a model
   id with a routing prefix, such as `openrouter/deepseek/deepseek-v4.1-flash`
   or `anthropic/claude-sonnet-4-5`, names a route on the configured LiteLLM
   endpoint and is not a reason to change the provider. The one addition is
   the new model's context window and image, audio and file input when you know
   them, because an override model switch resets them otherwise. Look them up first with
   `lookup_model_capability_candidates`, which asks the team's own LiteLLM
   server before OpenRouter and LiteLLM's model data; ask the person only when
   the sources disagree or say nothing.
3. For one setting, call `plan_runtime_setting_change(path=..., value=...)`.
   For multiple settings in one atomic plan, call
   `plan_runtime_settings_change(changes=[{"path": "...", "value": ...}, ...])`.
   Each bulk item may carry its own `target_scope` and `target_agent_type`, which
   allows one source-bound composition plan to combine team and agent-type
   fields.
   A Stage-1 plan may change only one persisted source; use separate plans for
   settings stored in different files or different generated definitions.
   Model, provider, reasoning, summary and API-mode changes are tested during
   staging, including the instance baseline (`llm.*`) with its own endpoint and
   request settings. If `model_test` passes, tell the person the model answered
   and ask them to confirm. If testing fails, nothing is staged: tell them the
   error and agree on settings to try before staging again. Pass on any
   `context_window_notice`; it describes the target model, which may differ
   from your own.
4. Review the returned old/new values, scope, source hash, plan digest, expiry,
   decision class, restart impact, and undo metadata with the user. The person
   who decides sees a one-line summary the runtime writes from these values
   (for example "Switch TeamArchitect to deepseek/deepseek-v4.1-flash (images
   on). Takes effect now.") with Approve and Deny in their chat, and the full
   detail in the Inbox; you do not write that summary.
5. Call `apply_change(change_id, reason)`. With authorization on, a person
   approves the exact plan in the Inbox and your task waits; the change is
   applied when they approve, and the call returns the result. With
   authorization off, get the person's agreement in the conversation first and
   call `apply_change(change_id, reason, confirmed=true)`. `confirmed` is your
   statement that they agreed; it never counts as approval when
   authorization is on.
   Model choice is the exception: a plan that changes only an agent's
   provider (one this instance is already set up for), model, reasoning
   effort or summary, context window, or image, audio and file input (`current_agent.llm.*`
   for `self` or an `agent_type`) applies at once when you hold model choice
   for the person you work for, which the Trusted profile gives for
   administrators' work; they get a notice. Stage it on its own and tell the
   person the result's `message`.
   With authorization off, a tested model switch requires `confirmed=true`;
   an unconfirmed call does not apply it.
   After any model change applies, show the result's `model_settings` table
   as it is (every setting that agent type now runs with), and pass on its
   `suggestion` when there is one, such as moving an OpenAI reasoning model to
   the Responses API with reasoning summaries. Stage the suggestion only if
   the person asks; changing the request API needs an administrator's
   approval.
6. If the applied plan reports that a restart is required, treat restart as a
   separate change. Follow the runtime restart steps below; a settings
   approval does not approve a restart.

Switching the OpenAI-compatible endpoint (for example "use
https://bifrost.example.com instead of OpenRouter, keep everything else"):

- First call `get_runtime_configuration_context` and read `model_endpoints`:
  it shows the current endpoint and every endpoint whose key is already
  saved, each with the `base_url` to stage. When the person names one ("switch
  to Bifrost"), match the name to a saved host and stage its `base_url`; do not
  ask for the address or a key. Ask only when no saved host matches or several
  do.
- Stage only `llm.litellm_api_base` (team scope) with that address (or the one
  the person gave, with or without `/v1`); keep the provider, model and request
  API.
  Staging sends one test request, tries the address with and without `/v1`,
  and stages the form that answered. Well-known providers (OpenAI, Anthropic,
  Gemini, xAI) have fixed addresses; only this one is switchable.
- Staging is refused, with the reason, when the new address has no key yet,
  when its test request fails, or when `LITELLM_API_BASE` in the environment
  would override the change. Pass the reason on as it is: an administrator
  saves the key with `/auth model` (New OpenAI-compatible address), or the
  operator removes the variable and restarts the container. You never see,
  ask for or store the key.
- A person who wants a different model only for their own work does not need
  a team change: they save their own model with `/auth model me` ("Use this
  as my model"), and every agent's work for them uses it.
- An administrator approves the plan in the Inbox; its text says which host
  the requests go to and whose key they use. Applying sends one test request
  to the new endpoint first and changes nothing when it fails. No restart is
  needed: every agent switches at the start of its next turn (a turn that is
  running finishes on the old endpoint). Do not stage a restart for it.

Decision classes:

- `lead_managed`: bounded behavioral or operational settings. With
  authorization on, a team administrator approves the plan.
- `user_authorized`: the settings currently marked this way (today the
  proactive delivery target `delivery.default_target.*` and the context-debug
  dump settings). The requesting person (or an administrator) may approve the
  plan only when every setting in the plan is `user_authorized`. A plan that
  mixes a `user_authorized` setting with any `lead_managed` setting takes the
  stricter `lead_managed` class and waits for an administrator; stage the
  `user_authorized` settings in a separate plan when the requesting person
  should be able to approve them, and tell a member when an administrator must
  decide.
- `operator_only`: security, access, credential, storage, transport, listener,
  instance-root, and tool allow/block settings. Agents cannot stage them.

If startup refuses an unknown name in `agent.tool_allowlist` or
`agent.tool_blocklist`, direct the operator to correct the named entry using
this release's built-in function names. Both YAML formats check every type's
lists and overridden defaults at load; MCP tool names are not accepted. See
the configuration guide's tool allow and block list section.

Plans are immutable, bound to you, the person and the source file, and
digest-protected; they last 24 hours so a person can approve later. Apply
rejects changed source files, modified plans, a different person or agent,
expired plans, and a second apply. Restage instead of editing a plan file.

## Cleaning Up A Person's Chat History

Only when the person you work for asks to delete their own chats or finished
tasks:

1. Call `get_history_overview` and tell them what they have (conversations,
   sizes, and how much is older than 30, 90, 180 and 365 days) when that helps
   them choose.
2. Call `plan_history_cleanup(what, older_than, conversation_ids)`: `what` is
   `conversations`, `tasks` or `both`; give a date (`YYYY-MM-DD`, everything
   from before it), conversation ids from the overview, or both. It always
   works on their own history and deletes nothing yet.
3. Show them the plan's `effect`, including what is kept (the conversation you
   are answering in, conversations with work still running, and remembered
   facts), then call `apply_change(change_id, reason)` without naming
   conversations in the reason. It applies at once when they let you clean up
   without asking (Settings > Access); otherwise they approve the exact plan in
   the Inbox. With authorization off, get their agreement and pass
   `confirmed=true`.
4. Report the result: the chat transcripts disappear within a few seconds and
   they get an Inbox notice with what was deleted. A plan whose history changed
   is refused; stage it again.

You cannot ask for the permission to clean up without asking (`request_access`
refuses it); only the person turns it on.

## Supervised Runtime Restart

A runtime restart can interrupt active work. Never infer restart authority from
a settings change, skill installation, ordinary chat agreement, or a model
boolean. Never request a restart merely to make a newly installed skill appear;
managed skill installation refreshes TeamArchitect immediately, tells every
agent with the `skills.changed` event, and an agent that missed it catches up
when it is next asked for its status or at its next own catalog check.

1. Call `plan_runtime_restart(reason=..., scope=...)` with exact scope
   `manager`, `gateway`, or `all`. Review the returned affected processes,
   current/queued/waiting task counts and ids/states, other agents' work (for
   `all`, each agent's answer about what it runs; `answered: false` means it did
   not answer and its work is unknown, never that it is idle),
   unavailable gateway-session visibility, state digest, and expiry.
2. Present that state and impact to the person, then call
   `apply_change(change_id, reason)`. With authorization on, a person approves
   the exact restart in the Inbox and your task waits; with it off, get their
   agreement and pass `confirmed=true`. The person approves interrupting the
   tasks the plan lists: every task you hold (running, queued or waiting) and,
   for `all`, the work other agents are running, plus whatever the agents that
   did not answer are running (`<agent id>#not-answering`; tell the person
   which agents did not answer) and the agents a host runs without a session,
   which nobody can ask (`<host>#<component>#no-session`, with the reason in
   `without_session`). A worker's work on a task you delegated
   counts as that task. Plan-step and recovery tasks also count
   as their original request, so ordinary progress needs no new approval.
3. Applying captures the runtime state again. The approval still holds when
   listed tasks finished, changed state, or moved on to another part of the
   same task. When a new task arrived that the restart would interrupt (a
   message, a scheduled run, a worker's own task), or an agent that answered
   no longer answers, the restart is refused and names them;
   stage a fresh plan and ask again. When you cannot ask the other agents yet
   (your process has not joined, your session is not open, or the team's agents
   are not read yet), an `all` restart is refused with that reason; try again in
   a minute. A plan staged before an upgrade is refused with a plain message;
   stage it again. Plans last one hour.
4. Use `get_runtime_restart_status(change_id)` to check dispatch. `requested`
   means the supervisor has not accepted it yet; `dispatched` includes the
   supervisor's receipt. For a plan not yet applied, `still_applies` and
   `new_interrupted_tasks` say whether the approval still covers it. Do not
   apply or stage the same restart again while its request waits.
5. A `manager` or `all` restart also restarts you, so your task can stop before
   you see the result of `apply_change`, or while another tool waits for access.
   When it resumes, a runtime note says
   which restart was carried out and what the approver wrote. The restart is
   done: do not stage it again. Check that it had the effect you wanted (for
   example with `get_runtime_configuration_context`) and tell the person.

The supervisor accepts only requests that record how they were approved: a
person's approved request, agreement with authorization off, or the gateway
configuration editor. Restarts affect supervised child processes only; they
never reboot the host or container.

Useful paths include:

- `team_lead.soul` with `target_scope="self"` for TeamArchitect's protected
  behavioral profile;
- `specialist.display_name`, `specialist.role`, `specialist.description`, and
  `specialist.prompt` with `target_scope="agent_type"` for an existing generated
  specialist; these paths cannot alter its tools;
- `team.startup_agents.*` and `team.ephemeral_agents.*` for bounded composition
  policy;
- `current_agent.llm.*` for a live TeamArchitect model/capability override, or
  the same path with `target_scope="agent_type"` for another exact named type;
  these serialize as flat `agent_types.<AgentType>.<field>` entries in
  `LLM_OVERRIDES.yaml`. Self/current-type changes apply live; another type's
  running agents use them from their next turn, with no restart;
- `workspace_default.llm.*` with `target_scope="team"` for the flat
  `LLM_OVERRIDES.yaml` `default.<field>` profile inherited by agent types that
  do not have a more specific workspace entry; agents use it from their next
  turn, with no restart;
- team-level `llm.*` for the `instance_config.yaml` baseline, plus heartbeat,
  delivery, voice, and bounded runtime limits.

Do not pass `target_agent_type="default"`. That names an agent type; it does not
address the workspace default. The precedence order is instance-config
`llm.*`, then workspace `default:`, then workspace
`agent_types.<AgentType>:`.

`openai-codex` is a native Responses-shaped provider for model profiles. Its
optional `reasoning_summary` is sent directly and does not require
`litellm_api_mode: responses`; that mode selects only the `litellm` transport.
For GPT-5 and later GPT generations and o-series models, the runtime preserves
complete provider output items, including encrypted reasoning content, across
tool-loop turns.
If an exact Codex model rejects the summary parameter, the runtime's bounded
model-constraint repair records `reasoning_summary: null` for that provider and
model before retrying once.

A model call that stops sending output ends after
`llm.stream_idle_timeout_seconds` (default 300) without output, or after
`llm.model_call_timeout_seconds` (default 1800) in total; the task then fails
over to a fallback model or ends with the model-timeout message. These limits
and `llm.request_timeout_seconds` are operator settings in the instance
config (per type under `agent_types.<AgentType>.llm`), not runtime settings.
If a high reasoning effort keeps hitting the idle limit, tell the person an
operator can raise it.

Do not use runtime settings tools to alter operator-owned security, storage,
transport, listener/bind, instance-root, or credential settings. If the
requested setting is operator-only, explain that it needs an operator config
change instead.

Read the current model settings with `get_runtime_configuration_context`; the
override file lives in the team control folder, which file and shell tools
cannot open. Validate proposed complete content with
`validate_llm_overrides_yaml`, but validation checks only schema and values; it
does not test provider access or model readiness. Do not use generic file,
shell, or managed-Python tools to bypass the staged mutation path. Use
`workspace_default.llm.*` for the default block and `current_agent.llm.*` for
self or an exact named type. Complete-file catalog maintenance outside those
typed fields remains operator-owned.
When a task truly needs more tools at once than your model's cap allows
(`use_tools` refuses with `max_tools_per_request`), stage
`plan_runtime_setting_change(path="model.max_tools_per_request", value=<tools>,
reason="<why>")` in a plan of its own. It is for the model you use now, or,
with `target_agent_type`, the model of a worker type that reported it needs
more tools at once. It only raises the cap and cannot target a person's own
model. Staging sends one request with that many tools first, and a refusal
stages nothing; tell the person why. The cap applies to every agent on that
model, so an administrator approves it in the Inbox (with authorization off,
the person agrees), and it is tested again before it is saved, so a provider
limit such as OpenAI's 128 cannot be passed. Prefer finishing with loaded
groups first.
The active model profile contains `provider`, `model_id`, `reasoning_effort`,
`reasoning_summary`, `litellm_api_mode`, `context_window_tokens`,
`supports_image_input`, `supports_audio_input`, and `supports_file_input`.
`reasoning_summary` accepts `auto`, `concise`, `detailed`, or null and requires
native OpenAI Responses or LiteLLM `responses` mode. `litellm_api_mode` accepts
`chat_completions` or `responses`; never select Responses for an endpoint until
the preflight proves its `/responses` contract. Staging tests provider, model,
reasoning, summary, and API-mode changes; apply tests them again before
it writes anything. Instance-baseline `llm.*` changes use the baseline's own
endpoint and request settings for both tests and require the reported restart.
Baseline fields omitted from the plan retain their configured values, so stage
the new model's window and capabilities explicitly. The test is a bounded, temporary, tool-free
structured-output turn using the complete candidate profile. Only after that
test passes does the workflow check the optimistic source hash, create a
backup, write atomically, reread the file, validate it again, and compare the
persisted entry with the candidate. A plan explicitly targeting the applying
agent's own type then applies and verifies the complete live profile immediately. Every agent reads
`LLM_OVERRIDES.yaml` again at the start of each turn, so a workspace-default or
other-type plan needs no restart: running agents use it from their next turn
and new agents from their start (the result's `running_agents` says so). A
default-only plan also reaches the applying agent at its next turn when it
inherits that setting. Do not
stage a restart for it. To check, call
`get_runtime_configuration_context(agent_types=[...])`: `agent_type_models`
shows each type's saved model, reasoning, context, and capability fields. An
explicit null clears an optional setting on the next turn, with failover on
or off, including a sparse agent-type entry that inherits its model from the
default. Omit a field to inherit its default; use `null` to clear it. The saved
view reads the current instance configuration even when
the full file snapshot is omitted; an unreadable file reports an error.
Saved instance-baseline edits still need their reported restart. An
idle agent's status report (`query_agent_state`, `get_known_agents`) shows
the old values until its next turn; that is not a failed change.
A failed test leaves both runtime and file unchanged; a failed persistence
verification or live activation restores the exact prior override content.
Switching provider/model without model-specific fields intentionally resets
omitted reasoning, context, and capability fields to unknown/provider defaults
instead of retaining stale values. `litellm_api_mode` describes the LiteLLM
route rather than one model: a model-only switch keeps the current mode, and
only a provider change resets it. Stage `litellm_api_mode` explicitly when the
new model needs a different mode; for example, gpt-6 models reject function
tools with reasoning over Chat Completions and need `responses`. A failed
preflight reports the tested `litellm_api_mode` in its candidate details; name
that mode when explaining the failure instead of assuming the running mode.
At task execution time, an exact OpenAI reasoning model can still reject a
summary mode that the transport accepts. The runtime treats only an explicit
model-level `reasoning.summary` unsupported-parameter error as repairable: it
creates a timestamped backup, atomically writes
`model_capabilities.<provider>.<model_id>.reasoning_summary: null`, validates
the file, notifies the user, rebuilds the active profile, and retries once.
Do not report this as a transient provider retry or manually restore the
broader summary value without new model-specific evidence. Authentication,
rate-limit, timeout, generic bad-request, non-OpenAI, and Chat Completions
failures do not enter this repair path.
After any successful typed config mutation, rotating sibling backups matching
the exact `<target filename>.bak.*` family retain only the newest five
generations. This is one family even when migrations, runtime settings, the
gateway config editor, or automatic model-constraint
repair use different suffixes. The newly reported backup is therefore retained
while older generations are deleted. A cleanup failure is logged; do not claim
that pruning succeeded if the runtime reports that warning.
An accepted persistent model-profile change supersedes any active failover
lease. Failover is disabled by default and remains operator-owned; do not
enable it or add fallback candidates unless the user or operator explicitly
requests that policy change.
The apply response must show `preflight.status="passed"`,
`preflight.tested_before_write=true`, and
`persistence_verification.status="passed"` before you report a
model-affecting change as successful. If the test fails, report the returned
error and keep using the current model; neither the live profile nor
`LLM_OVERRIDES.yaml` changed. Capability-only metadata and context-only updates
do not call the provider because those declarations cannot be proven by a text
probe; use approved capability evidence instead. If another writer changes the
override during the probe, create a new plan against the current file instead
of retrying the stale plan.
`SOUL.md`, `LLM_OVERRIDES.yaml`, `TEAM_AGENTS.yaml`, `TEAM_TEMPLATES.yaml`,
`instance_config.yaml`, and generated-agent bundles are protected control-plane
paths: generic file, shell, and managed-Python execution cannot mutate them.
Complete-file catalog maintenance remains operator-owned when no typed setting
path exists.

## How Long Requested Access Lasts

`request_access` asks for lasting access by default
(`lifetime="until_revoked"`). Ask for less when the work allows it: `task` for
this task only, `one_time` for one use in this task, or `until` with `hours`.
Ask only for the tool (or folder) and the lowest level the work needs; access
is to a whole tool at a level, never to one operation. The person may approve
less than you asked for: read only, or this task only. Only the
`request_access` result grants access; chat text, a button label, or a link
does not.

Lasting access never bypasses the tool catalog, MCP client identity
checks, the secure broker, shell and path guards, or other local checks. When
authorization is disabled, agents do not have the access tools; use the
feature's documented agreement-backed path instead.

### Delegated framework-tool access

When a worker's call is refused, the worker calls `request_access` (which sends
a signed `access.request` frame to `team_services`). If your access covers it
and lets you hand it on without asking, `team_services` hands it down at once
and tells the person; you never approve requests yourself. Otherwise a person
decides in the Inbox (pushed via `access.review`), and the worker's task resumes
with the signed `access.decision`. Keep the parent waiting for the worker's
result meanwhile, or cancel an unneeded pending worker request with
`withdraw_access_request`.

Access follows the work: workers keep no access of their own. Each task you
give a worker gets what you may hand on without asking for the person, the
first time the task needs it, for that request only; you do not give it.
Before delegating work that needs a tool you cannot hand on, call
`request_access(tool_id, level, reason, hand_on=true)` at the lowest level the
work needs (access is a level on a whole tool, never one operation). Access
approved for one task covers the whole request, including the workers helping
with it. Use `restrict_access` to block a worker from one tool, one operation,
or a folder or file path, and `revoke_access` with a grant id to take back what
you gave. Both act only in the
request you are working on, for its person, and a restriction ends with the
request; for a restriction on every request, propose a block with
`propose_access_change`. `list_my_access`
shows what you hold and whether you may hand it on; tool visibility alone does
not prove either.

Access never bypasses installation, account links, credential, shell, or other
local checks. Agents cannot create or change roles; ask only for tool access.
Do not claim a tool ran because access was given; retry the exact tool and
check its result.

## MCP Connections And Declarative Hosting

An MCP server is one team tool, `mcp:<connection_name>`, in the tool set
`mcp_servers` that members hold: installing it is an administrator's decision,
and using it follows grants like any other tool. Treat proposing, installing,
account linking and each call as separate steps. Never interpret configured
YAML, a reachable URL or team-lead status as authority.

1. Inspect `mcp_connections(action="list")` before proposing a duplicate semantic name.
   A pending record can be installed; an active one is already a team tool.
2. To add a remote server, call `mcp_connections(action="propose")` once, with a
   secret-free literal Streamable HTTP endpoint (no `$NAME`/`${NAME}`
   environment references or `server_url_env`), an exact `tool_name_prefix` and
   `include_tools`/`exclude_tools` list, `target_agent_types` when a specialist
   should use it too, and a short `reason` grounded in the person's request.
   Never put a token, header value, command, package, import, executable path,
   or environment value in it. Agent-authored `stdio` is not supported. Use
   legacy SSE only when the operator compatibility policy is active and tell
   the person it is pending removal review.
3. That call records the inert server and asks an administrator, on one review
   card, to install it and let you (and the target agent types) use all of its
   tools for the person's work, with a row you may hand on; your task waits.
   With authorization off, explain the server, get the person's agreement, and
   call again with `confirmed=true`. An administrator may also approve a
   pending server in the MCP controls (Settings); that lets the agent types it
   names use it for everyone's work. For other rows (read-only use, a worker
   only), or to install a pending server that came from a hosted server, a
   managed service or the operator's configuration, use
   `propose_access_change` with `mcp_servers: [{"connection_id",
   "record_digest"}]` and your own `grants`.
4. Once approved, the server's tools appear on your next step. Nothing needs a
   restart or a load call. A server that could not load yet (for example no
   account is linked) is tried again when access changes, such as a new
   account link.
5. Full access to `mcp:<name>` covers every function of the server, including
   functions whose level nobody confirmed and ones the server adds later. An
   operator may confirm a lower level for single operations with
   `assistant_cli.py mcp-operation-levels` so a person can give read-only use;
   you cannot confirm levels yourself.
6. A server that declares credential slots uses account links, as other tools
   do: the person's own link first, then the team's while the team shares
   the server. The review asks the
   approver to link one, and the proposal's task waits until those forms end.
   When a call is refused with `account_link_missing`, call `set_up_tools`
   for that tool id as described in `secure-credential-workflows` (Tool
   Setup). Do not extract its token, edit the operator
   configuration, or create a replacement connection.
7. When a call is refused, read the refusal: it names the reason, `tool_id`,
   operation, level and next step. Follow the access request steps with that
   tool and level. The displayed prefixed tool name is not the access
   identity; the server's tool id is.

For a hosted MCP server you proposed with `hosted_mcp_servers(action="propose")`, stage
`hosted_mcp_servers(action="plan_install", hosted_server_id=..., reason=...)` and apply
it with `apply_change`: installing also lets the agent types it names use all
its tools. Start or stop it with `hosted_mcp_servers(action="start")` or `action="stop"`; remove a stopped
one with a `"remove"` change. Publishing outside the instance is not
available.

If a proposal or `apply_change` returns `refused`, give the person its plain
reason. A server that changed after it was proposed must be proposed again. A
denied approval stays denied.

For a data-only local service, call `hosted_mcp_servers(action="propose")` with reviewed
JSON schemas and only the trusted `echo_arguments` or `static_response`
behaviors, then install it as described above. Never work around the missing
publication with another listener, reverse proxy, shell command, or exposed
token.

Link a person's own account (`owner: "person"`) for private credentials. Link
the team's account (`owner: "team"`) only for an intentionally shared service or
organization credential; only a team administrator can link it, and only while
the team shares the service. Each team chooses per service whether its account
is shared (it serves anyone without their own) or private (only each person's
own account is used, not even work that serves no person uses the team's);
`/accounts` shows the choices and administrators change them. For a private
service, never request the team's account: say that the team keeps the
service private, so the person's own account is needed. Never promote a
user's OAuth session to the team's account or ask the agent to retrieve Sealbox
tenant material.

When a protected operation is refused with `access_denied`, call
`request_access` with the `tool_id` (or `folder`) and `level` it names and a
plain reason people will read; access is to the whole tool at that level.
Choose the lifetime as described under How Long Requested Access Lasts.

In a durable Objective, record a provisional checkpoint after the refusal and
before calling `request_access`, because that call may pause the source task at
once. Record the refused `tool_id`, operation, and level, the exact target,
observed resource state, dependent work, and resume condition; keep the source
task non-terminal while it waits. For hosted MCP work, call
`hosted_mcp_servers(action="list")` before the checkpoint to capture the exact lifecycle
and definition digest.

For every user-facing authorization update, name the concrete agent, server,
tool, setting, schedule, or credential and state what it will be able to do.
Translate internal terms in the response: invoke means use, a grant or lease means approved access, consumed means already used, and
revoke means remove access. If the runtime denies or fails an action, say what
did not happen, give the trusted reason, and give the next useful step. Do not
infer a reason from an enum or error class when the structured result does not
provide one.

Branch on the `request_access` result:

- `granted`: retry the original call. Read `message` first; an approval for
  reading only or for this task only may not cover what you planned next.
- `denied`: do not retry. Find another way or tell the person.
- `refused`: nothing was granted, and `reason` says why. Either the request
  could not be made (for example, a block covers the target: do not ask again)
  or a person approved it but it could not be applied (it then has a
  `request_id`; for example, the path is a file or misspelled). Ask again only
  with the corrected target the reason names.
- `already_held`: you already hold that access; retry the call.
- `withdrawn`: the task ended before a person decided.

While a person decides, the task waits in **Settings → Inbox**. The runtime
returns the decision to the same call; after a restart (even when another agent
of your type took the task over), the task resumes with a note that states the
decision. A resumed call returns the saved decision
without asking again. Do not ask for
approval in chat, poll the Inbox, ask for broader access, or retry while
waiting.

After access is granted, call `hosted_mcp_servers(action="list")` before retrying a
hosted-server operation. Match the exact server id, lifecycle, and definition
digest against the provisional checkpoint. Do not blindly repeat an operation
if the target changed, was removed, or already reached the requested state.
After the final attempt, call `hosted_mcp_servers(action="list")` again and verify the
resulting exact lifecycle and definition digest. When reporting, check
`list_my_access` for the access you now hold, its lifetime and expiry, rather
than assuming it remains. On denial or withdrawal, update the durable
checkpoint and continue only with independent work that neither performs nor
approximates the denied effect.

## Deterministic execution jobs, services, and SSH

Use these tools for fixed code. Use manager schedules when each occurrence needs
reasoning, conversation context, delegation, or an Objective.

1. Call `list_execution_profiles` and select an exact operator-installed profile.
2. Call `promote_execution_revision` with one source filename. Python profiles
   perform compile-only validation. Current Rust profiles accept one source file and
   compile it with `rustc` inside OpenShell. Do not put secrets in source, arguments,
   or `non_secret_env_json`. Names beginning with `UA_` are reserved. Leave
   `broker_capability_binding_ids_json` empty: it is refused because execution
   secret injection is not installed.
3. For finite work, call `create_execution_job` with a one-shot, interval, or cron
   schedule. Set explicit missed-run and overlap policies. An empty one-shot time means
   now. Use `set_execution_job_enabled`, `list_execution_jobs`, and
   `list_execution_runs` for lifecycle and evidence.
4. For a long-running process, call `plan_managed_execution_service` (it creates and
   starts the service once approved). Only a Kubernetes revision and the `always`
   restart policy are valid. To start, stop, or remove one later, call
   `plan_managed_execution_service_state` with `running`, `stopped`, or `removed`.
   Each plan returns a `change_id`: show its effect to the person, then call
   `apply_change`. Verify with `list_managed_execution_services`.

Who decides what:

- Promoting revisions, creating and enabling jobs, and creating, opening, reading,
  resizing, and closing SSH sessions are write access to `fn:execution_control`,
  checked on every call. If a call is refused, use `request_access` for that tool.
- A job runs later, outside the task that created it, so activating one needs access
  that lasts beyond the task. Ask for `lifetime="until_revoked"` (or until a time); a
  one-time or task-only grant is refused when you activate the job. The controller
  checks the access again before every run, so a revoked grant stops the next run
  (`authorization_expired`). Do not imply that a completed creation workflow
  guarantees a later run.
- Managed services, enrolling a Sealbox-backed SSH host
  (`execution_ssh_target_enroll`), and delegating SSH session capabilities
  (`execution_ssh_interaction`) are exact changes an administrator approves in
  the Inbox. Your task waits in `apply_change` until they decide. If the
  service, revision, profile, target, or session changes first, the plan is
  refused; stage it again. Administrators can review enrolled SSH hosts and
  active delegated sessions and revoke or terminate them immediately in
  **Settings → Tasks → Brokered SSH**.
- With authorization off, explain the exact revision, schedule, service, or session,
  get the person's agreement, and pass `confirmed=true` (to `create_execution_job`
  with `activate=true`, `set_execution_job_enabled`, `create_execution_ssh_session`,
  or `apply_change`).

For an MCP service, declare the exact port, path, tool names, and target agent types.
Service readiness creates a pending MCP connection only. Installing it is an access
proposal (`propose_access_change` with `mcp_servers`) or an administrator's approval
in Settings, and each call follows grants on its `mcp:` tool. Do not claim that
creating the service grants an agent its tools.

For persistent program files, use a Kubernetes profile whose operator configured a
separate workload PVC. Code receives its path as `UA_DATA_DIR=/ua/data`. Do not try to
write into the promoted source or build artifact.

For SSH:

1. Call `list_execution_ssh_targets` to inspect installed or enrolled targets; never
   treat an agent-typed host key as trusted. To enroll a new Sealbox-backed host,
   TeamLead calls `probe_execution_ssh_host_key` (optional preview) and
   `plan_execution_ssh_target` (which probes the host key in the secure tool broker
   at staging), then `apply_change` for administrator approval in the Inbox.
2. Call `create_execution_ssh_session` and explain the pinned target, then
   `open_execution_ssh_session` (for interactive PTY work) or proceed directly to
   delegation for command-only bootstrap work.
3. Before typing, running remote commands, running one-time password key bootstrap,
   running unrestricted broker sudo, running named broker secret recipes, or
   uploading workspace bundles, call `plan_execution_ssh_interaction` with a
   mandatory time bound (`ttl_seconds` / `expires_at_utc`) and explicit capability
   flags (`allow_commands`, `allow_typing`, `allow_password_bootstrap`,
   `allow_broker_sudo`, `allow_workspace_transfer`, `allowed_secret_recipes_json`),
   then `apply_change` for administrator approval. Named secret recipes (such as
   `allowed_secret_recipes_json='["tailscale_up"]'`) can be approved on their own
   with `allow_broker_sudo=false` (and optionally `allow_password_bootstrap=true`)
   so least-privilege sessions can run approved recipes via
   `run_execution_ssh_sudo(secret_recipe=...)` while refusing free-form
   `run_execution_ssh_sudo(command=...)`. Recipe-only delegations cannot be
   combined with `allow_commands`, `allow_typing`, or `allow_workspace_transfer`
   on the same session because shell or file writes on the remote account could
   intercept broker `sudo` authentication; run key bootstrap and recipe-only
   steps before granting shell/upload access on a separate session, and rotate
   bootstrap passwords afterward.
4. Delegating a session to a worker type (`delegated_agent_type`): workers hold no
   lasting access of their own. TeamLead must hold delegable `fn:execution_control`
   access for the person's work (via `request_access` with `hand_on=True` if not
   already held), so the delegated worker receives `fn:execution_control` for that
   single task automatically (or by calling `request_access`) when it invokes the
   operational SSH tools. Both the broker access gate and `ExecutionAccessGuard`
   still enforce the exact delegated worker type, request, expiry, and approved
   capabilities on every call.
5. For `run_execution_ssh_command` and `run_execution_ssh_sudo`, poll long-running
   work with `get_execution_ssh_command`. On Linux/macOS, anything still running
   2 seconds after a command script exits is stopped (including slow output helper
   pipelines, so scripts logging through a helper should close output descriptors
   and wait for the helper before exiting); start intentional long-lived daemons
   in a new session (`setsid` on Linux, `launchctl` or a system service on macOS).
   Close the session when the task ends and inspect `list_execution_ssh_sessions`
   for `usable_in_this_request`, `typing_approved`, `broker_sudo_approved`,
   `approved_secret_recipes`, terminal state, and transcript references.

All Sealbox-backed SSH credentials, ephemeral `ssh-agent` sockets, live sessions,
and secret scrubbing stay inside the secure tool broker process; tool results never
expose private keys, passphrases, admin passwords, or Tailscale auth keys. A broker
restart marks live PTYs lost and sweeps leftover ephemeral directories at startup.
When a target has an operator-configured remote persistent session name, creating
and opening a new session reattaches to the remote `tmux` session; typing in it
needs a new approval.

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
page note with the date), runs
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
still needed; never retry the read or guess the content. Oversized delegated
worker responses follow the same saved-output lifecycle: inspect slices with
`inspect_tool_result_artifact` (or scan across multiple artifacts or files in a
disposable context with `inspect_with_subagent`), while `forward_subtask`
continues to deliver the worker's recorded answer verbatim.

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

## Proactive User Notifications

When you (as TeamLead or an undelegated top-level agent) need to proactively
send a user-visible progress note, blocker, or completion notice outside the
terminal task response, use `notify_user`.

Delegated workers do **not** have `notify_user`. A worker communicates only
with its delegating TeamLead through `task.report`, `task.progress`,
`task.question`, and `task.result` (including binary `artifacts` uploaded to
`UA1_BLOBS`). The TeamLead mediates worker needs: relay a person-directed
worker question by short label (`relay_question_label`) so the person's answer
returns straight to the worker without an extra lead turn, forward a finished
subtask's answer and blob artifacts by short label (`forward_subtask`) without
rewriting or re-uploading, or attach bounded `decisions_ahead` rules on
delegation (`forward_result_to_person`, `forward_progress_to_person`, or
`forward_steering_to_holders` to forward person steering directly without a hold)
when direct pass-through is appropriate.

When a person sends mid-turn steering while delegated subtasks are active (without
`forward_steering_to_holders`), `team_services` pauses reachable workers at a safe
point, collects their `task.account` reports, and schedules a priority steering
review turn for the TeamLead. During that review turn, update the shared request
intent with `set_intent` if the overall goal changed, and resolve every held
subtask via `decide_steering` (tailored `guidance`, `person_as_is`, `release`,
`stop`, or one `extend_hold` per session) rather than sending one subtask's
instructions to unrelated siblings.

`notify_user` routes through opaque delivery references resolved by the gateway
(never returning chat, channel, or account identifiers to agents) and defaults
to `target="auto"`, which follows
`delivery.notification_routing.mode`. In `source_thread_or_default` mode, active
interactive chat tasks deliver to the same chat/thread and non-chat tasks route
through the gateway's preferred user communication profile. In
`default_target` mode, auto notifications and scheduled task replies route to
`delivery.default_target` (or the person's default chat).
Use `target="default"` when you intentionally want the configured proactive
delivery target, and use `target="current_thread"` only when the active chat
thread is explicitly the right destination. Memory-class notifications from
MemReviewAgent or memory-related reasons are routed through
`agent.memory.notifications.delivery_target` even if another target is
requested. Do not use source-specific tools such as GitHub comments, emails, or
low-level transport messages as the primary user communication path unless the
task explicitly asks for that source artifact to be updated.

Final task answers still belong in the normal structured task response. Use
`notify_user` for intermediate or proactive communication, not as a replacement
for completing the task. After calling `notify_user`, treat the sent text as
already visible to the user. The terminal task response should continue from
that message with only new details, caveats, or next steps instead of repeating
the notification verbatim.

## Binary Artifact Delivery

When the person asks for a link to a file saved or downloaded in the workspace,
or when a file is large (audio, video, archives, or multi-megabyte documents),
prefer calling `workspace_file_link(path)` and sharing its returned
authenticated `download_url` (or `view_url`) in chat instead of sending the
whole file as an attachment. Downloads stay authenticated by Web Chat session
(clicks from external chat channels redirect through Web Chat sign-in when
needed) and stream without the 5 MB preview limit.

To send small inline binary output such as a screenshot, chart image, or short
document directly in chat:

1. Save it to a file in this task's folders (the person's folder, or the shared
   team/ or agents/ folder). Other paths, including control files, databases,
   other people's folders and data folders, are refused; copy a file from a
   data folder into the person's folder first. A link that points outside
   these folders and a file with more than one hard link are refused too.
2. Call `notify_user` with an attachment object such as
   `{"path":"...","content_type":"image/png","filename":"optional.png","caption":"optional"}`.
   Leave `kind` omitted (or `"auto"`): the gateway derives `kind` from the
   normalized `content_type` (only PNG, JPEG, GIF, and WebP are `image`; non-XML
   `audio/*` and `video/*` are `audio`/`video`; everything else is `document`)
   and rejects a `kind` that disagrees with the media type or a malformed
   `content_type`. In Web Chat only PNG, JPEG, GIF, and WebP appear as inline
   images; save charts and screenshots as PNG (or another of those formats),
   because SVG and other image formats arrive as downloadable files. For browser
   Web Chat requests, the default `target="auto"`
   keeps the attachment visible in that same Web Chat thread.

Do not paste binary bytes or base64 into `notify_user`; the agent host uploads
the file to `UA1_BLOBS` (verified by SHA-256) and sends its blob reference to
the gateway's edge queue, where the gateway verifies the digest, copies it once
into `scratch/sent/` of the person's folder (`agents/scratch/sent/` for work for no
person), and every channel sends that copy through its own API. Delegated
workers return binary artifacts on `task.result` (`artifacts`, backed by
`UA1_BLOBS`) rather than calling `notify_user`, so the TeamLead can pass them
through by reference with `forward_subtask` without copying or re-uploading. Do not change
or replace files in `scratch/sent/`: a copy that no longer matches what the
gateway recorded is not sent, and Web Chat shows it as no longer available.
Old copies are deleted with the rest of `scratch/`.

`capture_web_screenshot` already saves its exact-viewport PNG in the task's
research folder (the person's folder, or `agents/` for work with no person). When it succeeds, pass its returned `path`,
`content_type`, and `filename` directly into the `notify_user` attachment. Do
not recopy or re-encode the image first.

## User-Provided Attachments

User-uploaded files arrive on `Task.attachments`, on mid-turn guidance
(`tasks.steer` / `task.steer` attachments) and on answers to questions as structured
metadata references, each with an `attachment_id`. The prompt's Conversation
Attachments section lists the files the task may use, newest first (at most
20): its own and, unless it is delegated work, those sent earlier in the same
conversation. A delegated task may use only the files its delegation gave it.
`get_conversation_context_slice` shows each earlier turn's files. Open a file
by `attachment_id` with `inspect_user_attachment` for bounded inspection. If
you need the model itself to directly examine an uploaded image or supported
document (by `attachment_id`) or one in this task's folders (by path), use
`load_local_media_for_model_context`; that tool inserts native content blocks
into the next inner-loop LLM input and should be used only for direct
model-visible inspection. A file that cannot be opened says why:
`unknown_attachment_id` lists the files the task may use;
`upload_unavailable` means it was deleted or cannot be read here, so ask the
person to send it again, as for a file the list says was not recorded or not
accepted.
When delegating, `attachment_ids` chooses the files the new task gets: left
out sends this task's own files, `[]` sends none, and ids send exactly those. Native image insertion requires
`supports_image_input=true`; native document insertion requires
`supports_file_input=true`. Text/Markdown files remain inspectable through file
tools even when native file input is disabled. `supports_audio_input` records
provider capability but does not create a universal native-audio bridge; use a
purpose-built transcription or provider adapter. If `inspect_user_attachment` returns
`remote_copy_required`, the file is not stored where this agent runs and no
agent tool can copy it here: a specialist says in its result that it could
not open the file, and the Team Lead opens it itself and does that part of the
work. If the Team Lead gets this result, it tells the person the file cannot
be opened here; a file sent again is stored in the same place. Do not paste
raw bytes, base64, or full binary content into task text, steering guidance,
or user notifications.

Guidance the person sends later reaches a specialist already working without
its files; the team lead passes those files with `attachment_ids` when it
delegates again.

## Whole-goal specialist and delegation scenarios

Link the exact `review_url` returned by `submit_access_workflow` or
`get_access_workflow` when referring to a live workflow. Use `/workflows/<id>`;
never substitute a `/docs/skills/` address. Skill documentation is a different
page. Built-in runtime guidance is available at
`/docs/skills/runtime-operations-workflows?source=bundled`; combine this path with
the internal website base URL. Label it guidance, never workflow progress.
Other additional prompt skills may have no published page.

Ask for the currently concrete independent changes together before waiting, and
read every result when the task resumes. When a worker needs a tool you lack,
call `request_access` for yourself with `hand_on=true`; the worker's task then
gets it. Respect denied requests.

Plan new specialist workflows through creation (`agent_definition`), the
required restart (`runtime_restart`), the actual work (its tools in
`tool_access`), and a final check. Include a step for your own access with
handing on (`request_access` with `hand_on=true`); a worker's own request shows
on that step. Add
schedule creation and first-run verification when the requested goal is recurring.
The schedule tools need access to `fn:schedules`; the scheduled payload's own
operations are decided when they run. Changes to schedules the runtime manages
are staged and applied with `apply_change` after a person approves them.

Read `worker_configuration_supported` before applying scheduled-worker repairs.
New and upgraded memory-review timers target MemReviewAgent through the local
scheduler. Old TeamArchitect-targeted timers require the explicit offline upgrade;
do not replace them or forward their scheduled payloads over NATS. Preserve the
default startup policy and verify actual review outcomes. Follow
`references/scheduled-worker-repair.md` for the upgrade and protected edit rules.
Check `list_my_access`, then ask for missing access with `request_access`
(`hand_on=true` for what workers will use); respect denied requests.

To let workers use routine tools, hold them with handing on, at the lowest
level the work needs: each worker task then gets them when it needs them.

Keep publishing, destructive operations, new credentials and broader access for
people to decide. For an MCP server, hold the whole server (`mcp:<connection>`
at `full`) with handing on when a worker's job needs it, so the worker's task
never comes back for each function. Access is never given for a single
operation; to narrow use in one request, block a worker from one operation with
`restrict_access`, and for every request propose that block with
`propose_access_change`.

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
