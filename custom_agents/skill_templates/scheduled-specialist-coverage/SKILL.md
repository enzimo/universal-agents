---
name: scheduled-specialist-coverage
description: Use before creating, editing, authorizing, or repairing a recurring specialist schedule, checking scheduled worker eligibility, tuning per-schedule worker policy, or changing runtime-managed schedules (memory review, heartbeat, Objective work sessions).
metadata:
  ua-tools: fn:schedules
---

# Scheduled Specialist Coverage

Use this skill when creating recurring specialist work, authorizing tools for a
scheduled job, changing an existing schedule, repairing an unclaimed or orphaned
occurrence, or changing a runtime-managed schedule.

Schedule management (`fn:schedules`) is declared on this skill and requires
access: when you hold it, activating this skill loads it with full tool
definitions or leaves its functions callable through `call_tool` with a tool
index; otherwise the activation result reports it as not available (request
access when a task needs to manage schedules). If eligibility repair needs a
runtime setting change (`fn:runtime_settings`), call its functions through
`call_tool` when in your tool index or load the group with
`use_tools(tool_ids=['fn:runtime_settings'])`.

Load `runtime-operations-workflows` and its scheduled-worker repair reference
when creating recurring specialist work or repairing an orphaned occurrence.

## Plain Reminders vs. Specialist Scheduled Jobs

- If the person only wants a fixed reminder message sent on a schedule (no live
  tool calls, workspace inspection, or fresh reasoning at run time), create a
  `fixed_message` schedule (`action_type="fixed_message"`, `fixed_message_text`)
  instead of a specialist job: `team_services` delivers `person.notify` directly
  with zero agent turns, and the person can toggle it to `task` later in
  Settings → Schedules & Tasks.
- Use an `action_type="task"` specialist schedule below whenever each run must
  actually inspect data, call tools, or produce fresh output.

## Eligibility And Default Startup Policy

- Choose the exact specialist type from `get_available_agent_types`, including
  registered custom specialists. Registration, automatic-start eligibility,
  per-schedule coverage, and tool authority are separate checks.
- The two default entries in `agent.schedule_workers.eligible_agent_types` are
  additional candidates. A saved default startup policy already covers the
  specialist types present at initial startup, including custom types. Preserve
  that startup policy and existing tool access; do not ask for renewed startup
  approval when `eligibility.allowed_by_default_policy=true`.
- New or changed types need explicit configuration. The runtime starts local
  workers independently of your conversation, even while you are paused.
- Use `inspect_scheduled_worker`, including on an unbound draft. If the intended
  registered type has no effective eligibility, plan and apply its
  `suggested_settings_change` through the runtime settings tools, preserving
  other candidates. You may make this bounded change without a separate
  conversational confirmation. Never change the operator's denied types, kill
  switch, capacity limits, or ceilings.
- The default startup policy covers starting workers only; it gives no tool
  access, no credentials, and no access to another person's data.

## Authorizing And Configuring Recurring Specialist Jobs

- For recurring specialist tasks, configure an explicit automatic worker policy
  when creating the schedule or resolving an unclaimed occurrence. Declare known
  exact tools, run `prepare_scheduled_job_access`, and leave blocked jobs
  inactive.
- A requirement names a tool catalog id and one of that tool's operations, never
  the function that runs it (`secure_cli` is not an operation); the schedule
  gets the whole tool at the highest level its requirements need. For a Gmail
  check:
  `{"requirements": [{"capability_id": "cli:google", "operation": "gmail_search", "necessity": "required"}, {"capability_id": "cli:google", "operation": "gmail_read", "necessity": "required"}]}`.
- Every worker already holds `wait` for timed pauses up to the team's
  without-approval limit per task (default 20 minutes; delegated subtasks have
  their own budget), without declaring it; if a scheduled job needs longer
  pauses (up to 24 hours per task, shorter than the gap to the next recurring
  run), declare
  `{"capability_id": "fn:long_wait", "operation": "long_wait", "necessity": "required"}`
  in its requirements (`authorize_scheduled_job_access` lists `fn:long_wait`
  under `ask_a_person` so the owner — or an administrator when the owner does
  not hold `fn:long_wait` — can approve it, or the worker can call
  `request_access(tool_id='fn:long_wait', level='write', ...)` during a run and
  the approver can keep it for that schedule).
- When a check says `not_in_tool_catalog`, use its `suggestions`; `find_tools`
  lists every operation.
- Before giving access on an unbound draft, save the target and requirements
  with `configure_scheduled_worker(expected_revision=0, activate_schedule=false)`.
- Preparation is preview-only: its `missing_access` lists the tools the worker
  type or the schedule's owner does not hold yet. On retarget, save the new
  target first.
- Then call `authorize_scheduled_job_access`: it gives the schedule itself what
  you may hand on (people get a notice; every agent in the schedule's runs uses
  it, and only there), ends setup access the requirements no longer need, and
  lists in `ask_a_person` what a person must give; tell the owner, because a run
  that needs missing access waits for a decision.
- Use `configure_scheduled_worker` with its expected revision to activate,
  retarget, tune, or suspend coverage. Inspect actual admission and task results
  through `inspect_scheduled_worker`; starting a worker alone does not resolve
  the job.
- Tune claim wait, startup/admission timeouts, retry count/backoff, busy-worker
  scale-out, and idle TTL according to observed evidence. Prefer per-schedule
  overrides for one job; use type or team defaults only for shared needs.
  Recheck saved eligibility, policy, readiness, and actual outcome before
  closing repair.
- Team-wide `schedule_kind` defaults map a kind of recurring work to a default
  worker type for the whole team. Only TeamLead working for a team administrator
  can view or change them with `manage_schedule_kind_defaults` (in
  `fn:schedule_kind_defaults`) or save one with `schedule_kind` and
  `remember=true` on `create_scheduled_job` (workers cannot pass
  `remember=true`). If a saved default exists for `schedule_kind` and you choose
  a different worker type, you may pass `override_reason` to explain why.
  Setting or removing a default never grants tool access and never moves
  existing schedules.

## Refusals During Runs

- A scheduled worker that is refused a tool during a run asks with
  `request_access`; a person decides, and access they keep goes to that schedule
  only.
- For a service the tool catalog lacks use `propose_access_change`, and for a
  missing sign-in or account `set_up_tools`. A notice or a message never grants
  access. Do not create duplicate tasks or workers to bypass a block.

## Editing Existing Schedules And Runtime-Managed Timers

- Schedules the runtime manages (memory review, heartbeat, Objective work
  sessions) are never changed at once: updating, pausing, resuming, turning off,
  or removing one returns `approval_required` with a `change_id`. Explain the
  exact change, then call `apply_change(change_id, reason)`; a person approves
  it in the Inbox (with authorization off, get the person's agreement and pass
  `confirmed=true`). If the schedule's settings changed before approval, the
  change is refused; stage it again (its regular runs do not count).
- Change a schedule only from what you read. Pass its `record_digest` (from
  `list_scheduled_jobs`, `create_scheduled_job`, or your last change to it) as
  `expected_record_digest` to `update_scheduled_job`, `pause_scheduled_job`,
  `resume_scheduled_job`, `disable_scheduled_job`, or `remove_scheduled_job`.
  `changed_since_read` means someone changed it after you read it, often another
  of the person's requests: read it again, decide again from what it says now,
  and tell the person when their request no longer fits. If an edit (or a write
  during a person's scheduled run) is refused with `change_conflict`, read the
  returned brief to see which fields changed (disjoint fields can still be
  saved); if refused with `needs_person_decision`, call
  `ask_about_change(case_id, question)` so the person can decide whether to keep
  the current version, use your planned change, or stop the request (pausing or
  disabling a schedule never waits for a change review). If a schedule change is
  refused with `record_busy`, another request holds a live shared-work claim on
  that schedule; review the returned holder and notes, then wait with
  `shared_work(action="wait")`, carry on with other work, or ask the person. The
  `schedule_message` action only creates new schedules; it never changes an
  existing one.
- Memory-review timers target `MemReviewAgent` directly and use the local
  scheduler. Do not forward these scheduled payloads over NATS. Old timers
  targeting you require the documented one-time offline upgrade, preserving
  their IDs and pending work; do not replace them with new schedules. Changing
  a memory-review timer's worker policy is a staged change applied with
  `apply_change`, like any change to a schedule the runtime manages. Other
  system timers retain their own paths.
