# Universal Agents architecture

Universal Agents is a runtime for teams of AI agents built around the AWS
Strands Agents SDK and NATS/JetStream. It can run on a workstation, in a single
container, or across several hosts.

The core architectural rule is simple: **models propose work; deterministic
runtime components own identity, validation, routing, persistence, authority,
credentials, delivery, retries, and recovery.** Model output requests actions,
and trusted code decides whether and how they take effect.

Each team normally has one manager (`TeamArchitect`, referred to in
conversation as the team lead), specialist workers started on demand, and
built-in system agents (`MemReviewAgent`, `KnowledgeCuratorAgent`, and
`InternalImprovementAgent`).

## System map

```text
users and external apps
          |
          v
channel adapters and assistant gateway
          |
          v
      NATS / JetStream
          |
          +----> TeamArchitect manager ----> named specialist queues
          |                                        |
          |                                        v
          |                                specialist runtimes
          |
          +----> replies, control, and presence

execution state ----> deterministic execution controller
                              |
                              +----> local processes
                              +----> OpenShell sandboxes
                              +----> Kubernetes jobs and services

domain repositories <---- gateway, agents, scheduler, controller
secure tool broker  <---- approved credentialed operations (+ Sealbox / vault)
activity collector  <---- curated status and progress events
```

The execution controller is a side service. Normal requests travel from the
gateway through NATS to `TeamArchitect` and specialists.

NATS and JetStream serve strictly as the inter-process transport for work,
replies, control messages, and presence. They are not the business-state,
authorization, or credential database.

## Component ownership

| Component | Owns |
| --- | --- |
| Assistant gateway | Canonical user identity, chat channels (Web Chat, Telegram, Discord, Signal, WhatsApp, Photon), sessions, attachments, presentation history, and delivery |
| `TeamArchitect` | Root `Task`s, `Plan`s, `Objective`s, model-interpreted schedules, delegation, recovery, and final synthesis |
| Specialists | One assigned `Task` and its model and tool loop |
| NATS and JetStream | Typed message delivery, shared worker queues read by pull consumers, routing, redelivery, control, and presence |
| Domain repositories | Durable workflow, conversation, memory, knowledge, authorization, gateway, and execution state (SQLite or PostgreSQL) |
| Secure tool broker | Credential catalog, secret-free references, credential hydration, external provider/CLI/MCP calls, model key release, and redaction. Always runs; no setting turns it off |
| Execution controller | Immutable code revisions, deterministic Python/Rust jobs, fenced attempts, and managed Kubernetes service reconciliation |
| SSH session broker | Pinned remote targets, broker-owned connection material, interactive PTYs, and bounded transcripts |
| Activity collector | Separate read model for progress and operational views |
| Trusted catalogs | Built-in agent definitions, prompt fragments, the tool catalog, credential templates, and approved runtime metadata |

Several components may run inside one process or container. Co-location never
transfers ownership or creates an alternate authority path.

## How a request runs

1. A channel adapter sends text, uploaded files, or an interactive event to the
   assistant gateway.
2. The gateway authenticates the person, resolves canonical identity, session,
   conversation, and request identifiers, records admission state, and publishes
   a signed, structured request.
3. JetStream delivers the request to `TeamArchitect`.
4. `TeamArchitect` admits the `Task`, assembles bounded context from the domain
   repositories, and runs its model and tool loop.
5. When specialist work is needed, `TeamArchitect` publishes a child `Task` to
   the specialist type's shared queue (or a specific agent). A free worker pulls
   it, claims custody, and returns a structured result over NATS.
6. `TeamArchitect` merges results, handles user clarifications or recovery when
   needed, and publishes the final response.
7. The gateway correlates the response, records what the person may see, and
   delivers it through the appropriate channel.

All inter-agent messages use typed Pydantic models serialized as JSON. Every
durable work consumer is a JetStream **pull consumer**: a worker asks for a
task only while it has capacity to start it, and messages that exhaust retries
move to a dead-letter path rather than looping silently. Users can also open
separate concurrent threads so independent requests run without blocking each
other.

## Work, scheduling, memory, and recovery

Universal Agents separates distinct kinds of work rather than collapsing them
into one prompt loop:

- **`Task`:** One routed unit of work with a durable lifecycle, explicit
  ownership, and structured result.
- **`Plan`:** Ordered or dependent `Task` steps coordinated deterministically by
  the manager.
- **`Objective`:** A longer-lived goal whose state, versioned updates, and
  child work are tracked durably by the runtime.
- **Model-interpreted schedules:** Recurring or one-off schedules (`Cron` or
  timestamps) run by `TeamArchitect` or delegated to scheduled worker types,
  alongside built-in system maintenance schedules.
- **Deterministic jobs:** Versioned Python or Rust programs promoted through an
  immutable artifact boundary and run directly by the execution controller
  without a model turn per run.

A deterministic worker pool controller starts and scales specialist workers on
demand within operator ceilings when delegated tasks are waiting, rather than
relying on a model to manage processes. Tasks that must wait for external
events or elapsed time (`wait` and `long_wait`) persist a durable pause record
and free their execution slot until the wake condition fires.

Context and state are split across five domain stores plus task history, all
isolated per person where appropriate:

- **Conversation history:** Bounded recent turns, with context compaction and
  large tool-result offloading to saved artifacts when prompts grow large.
- **User memory and team memory:** Pinned personal preferences and shared team
  facts, reviewed periodically by `MemReviewAgent`.
- **Memory graph:** Relationship and entity recall backed by embeddings.
- **Knowledge base:** Structured personal (`personal/`) and team (`team/`)
  pages, where agents propose team updates for review by `KnowledgeCuratorAgent`
  or a person rather than overwriting team pages directly.

Workflow snapshots, action outboxes, task custody records, and restart recovery
ensure in-flight work resumes cleanly after crashes or planned restarts instead
of silently dropping or duplicating side effects.

## Security, authorization, and credentials

Authorization is deny-by-default and evaluated by a Cedar policy engine on both
sides of every action: **the agent side and the person the task works for.**

- **Verified identity:** Who a task works for comes strictly from a
  gateway-signed task context or a manager-signed schedule permit—never from
  unsigned message fields or model text. Every new top-level gateway request
  (interactive chat, autonomous task, or `AutomationMessage`) is admitted as a
  person's work only when its gateway-signed context names that exact task
  (`root_task_id == task.task_id`, or `automation_id` for automations), matches
  its conversation, and carries `context_id == request_context_id(task)` (or
  `automation_context_id(message)`), covering the task id, text, replied
  message, and files, with no runtime-only fields (`task_plan`,
  `execution_digest`, etc.) populated (`task_request_access`). Manager-signed
  scheduler contexts must bind `root_task_id == task.task_id` and
  `conversation_id` (`scheduler_request_access`), and the manager verifies that
  a worker's `ScheduledRunContextRequestV1.task_id` matches the claimed
  occurrence's deterministic task id. Top-level scheduler runs arriving via
  `_handle_task_request` are admitted only when this agent owns the matching
  occurrence in `worker_records` (or the prior worker's occurrence on a
  worker's redispatched run); the documented exceptions without a
  `worker_records` row are in-process TeamLead worker-pool reviews,
  worker-targeted heartbeat items verified in `HeartbeatStore`, and ownerless
  (`person_id=None`) maintenance runs dispatched to `InternalImprovementAgent`.
  30-day schedule permits (`ScheduleRunIdentityV1`) remain the documented
  exception to per-task `root_task_id` binding and are checked live against the
  schedule row, active owner, and occurrence ownership. On TeamLead, parented
  tasks must match TeamLead's held or recorded parent context (or a recorded
  worker scheduled run / heartbeat item, or a recorded maintenance run
  validated without permits before `sign_system_escalation`; top-level
  system-work escalations are refused). Parented admission on TeamLead proves
  that the carried context matches TeamLead's admitted parent record—not which
  agent process sent the message—and remains valid for the context's 7-day
  lifetime including after the parent completes; late `worker_result` reports
  naming an already-archived delegated subtask are refused as
  `unknown_parent_task`. Memory reviews and worker interruption reviews link to
  their source task and verify its context rather than minting a new scheduler
  context. Any carried signed context or permit that fails verification or
  binding is refused at admission with structured logging
  (`event=task_request_context_rejected`) and is never silently downgraded to
  ownerless work. Proactive guidance sent to a person's top-level task—with or
  without attachments—likewise requires a gateway-signed context bound to that
  task, conversation, and message (`task_guidance_access` and
  `steering_context_id`). In return, the gateway settles held guidance only on a
  `TaskSteering(STATUS)` reply carrying a `SignedGuidanceStatusProofV1`
  (`TaskSteering.status_proof`) signed by the manager runtime's existing
  scheduler key (`ACCESS_SCHEDULER_SIGNING_KEY`, issuer `scheduler`, dedicated
  domain `ua-guidance-status-v1`, verified with `ACCESS_CONTEXT_VERIFY_KEYS`)
  and bound to the current `manager_id`, `correlation_id`,
  `steering_context_id`, `target_task_id`, `delivery_digest` (SHA-256 of the
  re-signed `GatewayContext.task_context` received on that delivery), and exact
  status fields; reusing the manager-only scheduler key adds no new secret and
  keeps signing keys out of worker agent processes. To stop another process from
  using the team lead as a signing oracle against held guidance, the lead signs
  a status proof only when the incoming guidance passes
  `access_control.ownership.guidance_message_intact` against its verified
  gateway context (genuine gateway-signed refusals still get a valid proof,
  while forged, stripped, or unverifiable copies get an unsigned reply and a
  warning log). Each status reply leaves `MessageHeader.idempotency_key` unset
  so its unique per-reply `MessageHeader.message_id` becomes `Nats-Msg-Id`,
  ensuring only true transport resends dedupe in JetStream and an ignored,
  forged, unsigned, or prior-lead reply cannot suppress a later genuine signed
  reply. Unverified replies are logged (rate-limited per held message and
  reason) and ignored without settling the held copy; the gateway wait loop
  discards them until a verified reply arrives or its `loop.time()` deadline
  expires, backs off retries exponentially (capped) when an attempt gets only
  unsigned replies from the current manager without delaying other threads, and
  never tells the person the message will be passed when only unsigned refusals
  came back. Known limit: each status proof binds the specific delivery's
  `delivery_digest` and the gateway accepts only the current or most recent
  attempt's proof, so an earlier attempt's proof (for example an earlier
  `STALE`/`TARGET_TASK_NOT_FOUND`) cannot be replayed onto a newer resend;
  however, while a delivery remains the latest attempt (before a newer resend
  replaces `delivery_digest` or the message settles), another NATS process that
  overheard that delivery can replay the overheard guidance to the lead to mint
  fresh proofs for that same delivery for up to the gateway task context's
  7-day lifetime (`DEFAULT_CONTEXT_LIFETIME`), not merely the 24-hour proof
  lifetime. Because `request_context_id`, `automation_context_id`,
  `steering_context_id`, and `ScheduledRunContextRequestV1.task_id` must match on
  both sides and the gateway requires signed status proofs (leaving guidance
  held and blocking later messages if an older lead sends unsigned replies), the
  gateway, manager, team-lead runtimes, and remote workers must run the same
  build (upgrade them together rather than running mixed builds). Incoming task
  requests arrive with no trusted
  `execution_history` (any entries present are dropped at admission), and
  `written_by_this_task` keeps a task's own runtime events separate from
  bubbled subtask copies. `get_proposal_status` reports only proposals
  belonging to the task's verified person (or system work's own), and unmapped
  turn faults return a fixed plain message naming only the fault type and task
  id to both people and agent requesters (preserving trusted setup/limit
  messages such as `ProviderConnectivityError` and keeping full tracebacks in
  logs).
- **Access follows the work:** Every callable operation has an explicit access
  level in the tool catalog. Grants apply per tool and per person's work (or to
  a `SubjectKind.SCHEDULE` for a recurring worker job—workers never keep lasting
  grants for a person's work). Administrators hold team controls; members hold
  standard everyday tools, sandboxed code execution, MCP servers, and knowledge
  review. Blocks take effect immediately and always override grants. One-time
  grants are consumed on both the agent side and the person side in one
  all-or-nothing store transaction (consuming nothing on a side already covered
  by an unlimited grant or built-in policy, and never caching folder allows
  backed by a one-time grant). When a single tool call needs more than one
  access decision (for example `shell` or `python_env` running with
  `code:unconfined`, `resolve_after_action_report_review` saving a lesson to
  `fn:knowledge`, execution job activation or SSH session operations checking
  lasting or non-one-time access, or a file-using tool checking folders), the
  pre-tool hook bundles every required check into one `AccessService.decide_all`
  transaction (`custom_agents.call_access_checks`, adding `code:unconfined` and
  `fn:knowledge` only after the same cheap input and state checks the tool runs
  first via shared helpers, and bundling folder checks whenever primary/extra
  checks would spend a one-time grant or an active one-time folder/file grant
  exists for the task) so a refused second decision leaves every one-time use
  unspent. Once a call's access checks pass and its one-time grants are spent,
  a later non-access failure during execution (such as a command failing, a
  runtime error, or a task stop) still uses up those one-time grants. One use
  covers one tool call—including all
  commands in one unconfined `shell` or `python_env` call or multiple file
  opens inside one folder—while every in-tool recheck still evaluates Cedar
  fresh using the call's remembered grant ids (`ToolCallScope`) so blocks,
  removals, levels, and single-file scope take effect immediately, and the next
  tool call is refused.
- **Approval-driven changes and durable waits:** Agents request missing access
  through `request_access`. All waiting operations (`request_access`,
  `apply_change`, `request_access_workflow_approvals`, `propose_access_change`,
  `mcp_connections(action="propose")`, `set_up_tools`, `wait`, `long_wait`)
  record a durable wait blocker and end their turn cleanly into `WAITING` with
  zero sticky in-process Strands session state in RAM; once delegated, approved,
  completed, or timed out, the task resumes onto a fresh turn through one
  unified durable resume path (`resume_from_note`) identical to restart and
  cross-worker recovery. Tasks left waiting on setup or timer records saved by
  an older version fail closed cleanly with a plain message telling the person
  to ask again instead of hanging silently, and a task whose waited
  access-request row no longer exists resumes from a note saying so instead of
  stalling. When a task moves to another agent while waiting on an access or
  change request, the old holder withdraws its waiting cards with
  `CUSTODY_MOVE_WITHDRAWAL_REASON` (guarded in the store transaction so a late
  release cannot withdraw a request already rebound to the new holder, and
  periodic wait recovery skips tasks whose custody moved); when the
  new holder asks again for the same access or kind of staged change (for
  staged changes, replacing at most one oldest unreplaced withdrawn change per
  new request or applied held-access change so any other withdrawn change of
  that kind stays visible as `task_moved`), the replacement request swaps onto the open
  workflow step (or clears the stale card when the access is already held) and
  shows only the live card in the Inbox, completing on approval or closing on
  denial. If the new holder never asks again, the open step shows the withdrawn
  card as `task_moved` without blocking completion, while unrelated withdrawals
  (ended tasks, person withdrawals) continue to block. Team-wide proposals—new web API tools, tool
  removals, grants, blocks, data folders, hosted MCP servers, and account
  links—go through `propose_access_change`. Platform changes (runtime settings,
  restarts, specialists, team skills, managed services, SSH targets) are staged
  as digest-bound plans and applied once through `apply_change` after approval
  (with narrow held-access paths for admin-only model choice on `fn:model_choice`
  and team skill management on `fn:team_skills`). Held-access changes consume
  any one-time grants on both `fn:changes` and the change target together right
  before applying, and Inbox-approved changes consume any `fn:changes` one-time
  grant and claim the approval in one store transaction. Team skill
  installations run static SkillSpector checks and optional native semantic
  review before approval.
- **Guaranteed task archival and exactly-once terminal effects:** All three
  terminal transitions (`fail_task`, `cancel_task`, `complete_task`) share one
  engine (`custom_agents.task_manager_terminalization`) backed by a task-scoped
  `TaskTerminalizationRecord` persisted alongside the terminal state in
  `RuntimeSnapshotV3.terminalization_records`. Each post-transition effect
  (errors, history, activity, recovery merge, plan-step merge, objective finish,
  objective review, and archive) runs in isolation with store-level idempotency
  so partial failures or restarts never duplicate retries, resumes, history,
  activity, objective reviews, or AAR batch schedules, and `completed_tasks`
  remains the final seal. Callers handle post-save errors through
  `custom_agents.task_terminalization_runtime` (with synchronous manager-side
  helpers in `custom_agents.task_manager_terminalization`), keep `FAILED` tasks
  whose requester expects a reply unarchived until `requester_notified` is saved
  (bounded by the spaced retry limit), record `turn_finalized` so retried failure
  replies do not re-run conversation finalization or context `after_turn` hooks,
  and finish archival once the reply is
  recorded; startup recovery (before re-queuing waiting roots) and periodic
  scheduler passes send any pending failure replies and finish remaining records
  without touching terminal delegated subtasks held by a live parent. Workers
  holding pending records count as holding work for idle/drain exits and
  orphaned-work takeover, and lease-loss wind-down runs a final finishing pass
  before exit. Upgrade note: because `RuntimeSnapshotV3.terminalization_records`
  is the sole sweep trigger, terminal tasks (`failed`, `completed`, `cancelled`)
  left unarchived by an earlier version without a `TaskTerminalizationRecord`
  are not swept or migrated automatically on restart. To find them, inspect
  `active_task_runtime_records` for rows with `section = 'tasks'` in a terminal
  state that have no matching `section = 'terminalization_records'` row (and are
  not delegated subtasks listed in `section = 'subtask_to_parent_map'`); to
  finish and archive one while its owning agent is stopped, run
  `python strands_main.py --fail-runtime-task <task_id> --owner-agent-id <owner_agent_id>`.
  Downgrade note: an older binary's `assemble_snapshot` reads only the
  `MAP_SECTIONS` it knows, so it silently ignores `terminalization_records`
  rather than rejecting the snapshot, and its next full save deletes those rows;
  any tasks left unarchived across a rollback then require the same operator
  command after upgrading again.
- **Tools follow access:** An agent's available tools are synchronized from its
  grants before model calls; on-request tool groups load into a task on demand
  without granting new authority, and MCP server tools load dynamically rather
  than at startup.
- **Filesystem and code isolation:** Every instance path derives from a single
  `InstanceLayout` (`control/`, `dbs/`, `state/`, `workspaces/`). Agent file
  access stays inside authorized workspace and registered data folders using
  link-safe opens so symlinks cannot escape boundaries. Agent-run shell and
  Python commands execute inside a Linux Landlock sandbox (or a person's
  OpenShell sandbox), with network access gated by `fn:internet` and unconfined
  host execution gated by `code:unconfined`.
- **Credential and model-key isolation:** All credentialed operations (web
  APIs, GitHub, Google, X, Hugging Face, MCP servers) run through the Secure
  Tool Broker backed by Sealbox or an external vault. Accounts are selected via
  per-tool, per-owner account links; GitHub and Google are always personal
  sign-ins, while other services follow administrator-controlled team sharing.
  Model provider API keys are bound to endpoint addresses, stored in the broker,
  and released only to agent runtimes (or the gateway for voice), never to
  agent tools. All broker and tool outputs pass through secret redaction.

## Deterministic execution, managed services, and SSH

When recurring or sensitive automation should not depend on model reasoning at
runtime, code moves through an explicit promotion boundary: content-addressed
source → bounded build → attestation → immutable revision.

- **Finite jobs:** Run immutable Python or Rust revisions locally, in OpenShell
  sandboxes, or as Kubernetes jobs with fenced attempt tracking.
- **Managed services and hosted MCP servers:** Reconciled as desired-state
  Kubernetes deployments under explicit operator approval.
- **Brokered SSH:** Connects only to pinned remote targets using broker-owned
  keys, exposing bounded PTY sessions and transcripts without handing keys to
  agents.

## Deployment, upgrades, and observability

- **Configuration:** One `instance_config.yaml` drives all runtime processes.
  The launcher filters environment secrets per process so each component
  receives only the credentials it needs, and container builds apply a
  maintained distrusted root CA list across Python, system, and Node/Photon
  trust stores.
- **Deployment shapes:** Runs out of the box as a single bundled container or
  split across separate processes and hosts backed by external NATS,
  PostgreSQL, and remote channel adapters.
- **Upgrading across versions:** Teams move to a new release through signed,
  versioned `team_transfer` archives (`/upgrade` with browser review and
  encrypted credential handover) rather than ad-hoc in-place database
  migrations.
- **Observability:** Components emit structured logs, the Web Chat **Status**
  page surfaces live health, model-key, and storage-capacity findings for
  administrators, and the Activity Collector provides a separate read model for
  operational views and generated reports.

## Where to look next

- [README.md](README.md) — product overview and capabilities
- [QUICKSTART.md](QUICKSTART.md) — fastest path to running a team
- [BUILD_README.md](BUILD_README.md) — building images and local binaries
- [ACCESS_WORKFLOWS.md](ACCESS_WORKFLOWS.md) — visual access workflow model
- [config.example.yaml](config.example.yaml) — full configuration schema and
  defaults
- [Features](user_docs_source/features.md) and
  [Configuration](user_docs_source/configuration.md) — user-facing guides
- [Permissions](user_docs_source/permissions.md) and
  [Model providers](user_docs_source/model-providers.md) — access control and
  provider setup
- [Scheduled workers](user_docs_source/scheduled-workers.md) and
  [Team transfer](user_docs_source/team-transfer.md) — automation and upgrades
- [Docker deployment](user_docs_source/docker.md) and
  [Reverse proxy](user_docs_source/reverse-proxy.md) — deployment guides
- [Generated sites](user_docs_source/generated-sites.md),
  [Skills](user_docs_source/skills.md),
  [Tools](user_docs_source/tools/index.md), and
  [Interactive app plugins](user_docs_source/interactive-app-plugins.md) —
  extension points
