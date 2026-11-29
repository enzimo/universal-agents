# Universal Agents architecture

Universal Agents is a runtime for teams of AI agents. It can run on a
workstation, in containers, or across several hosts.

The main architectural rule is that models decide what work to attempt, while
deterministic runtime components own identity, validation, routing, persistence,
authority, credentials, delivery, retries, and recovery. Model output proposes
actions. Trusted code decides whether and how those actions take effect.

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
secure tool broker  <---- approved credentialed operations
activity collector  <---- curated status and progress events
```

The execution controller is a side service. Normal user requests travel from
the gateway through NATS to the manager and specialists.

NATS and JetStream are the inter-process transport. They carry work, replies,
control messages, and presence, but they are not the business-state,
authorization, or credential database.

## Component ownership

| Component | Owns |
| --- | --- |
| Assistant gateway | Canonical user identity, human channels, sessions, accepted requests, attachments, presentation history, and delivery |
| `TeamArchitect` | Root Tasks, Plans, Objectives, schedules that require reasoning, delegation, recovery, and final synthesis |
| Specialists | One assigned Task and its model and tool loop |
| NATS and JetStream | Typed message delivery, shared worker queues read by pull consumers, routing, redelivery, control, and presence |
| Domain repositories | Durable workflow, conversation, memory, authorization, gateway, and execution state |
| Secure tool broker | Credential catalog, secret-free references, credential hydration and use, external provider access, and redaction. It always runs: every credentialed tool call (web research, GitHub, Google, Hugging Face, X, MCP servers) goes through it, so no setting turns it off |
| Execution controller | Immutable code revisions, deterministic jobs, fenced attempts, and managed-service reconciliation |
| SSH session broker | Pinned remote targets, broker-owned connection material, interactive PTYs, and bounded transcripts |
| Activity collector | A separate read model for progress and operational views |
| Trusted catalogs | Agent definitions (with their default catalog tools), prompt fragments, the tool catalog, credential templates, and approved runtime metadata |

Several components may run in one process or container. Co-location does not
transfer ownership or create a new authority path.

## How a request runs

1. A channel adapter sends text, files, or an app event to the gateway.
2. The gateway authenticates the user, resolves canonical identity, session,
   conversation, and request identifiers, persists admission state, and
   publishes a structured request.
3. JetStream delivers the request to `TeamArchitect`.
4. The manager admits the Task, assembles bounded context from repositories,
   and runs the model and tool loop.
5. If specialist work is needed, the manager publishes a child `Task` to a
   worker type's shared queue (or to an exact agent). A free worker of the type
   takes it, tells the manager it holds it, and returns a structured result
   through NATS. See [Worker pools](#worker-pools-and-parallel-work).
6. The manager merges results, handles clarification or recovery when needed,
   and publishes the terminal response.
7. The gateway correlates the response, records what the user may see, applies
   channel and delivery policy, and delivers it.

The manager's bounded context includes two pinned lines about the person the
task works for, both read only from the task's verified identity: their known
tool setup states (see "Last known states" below) and their team role
(`custom_agents/person_role_context.py`, for example "Person you work for: a
member (not a team administrator)"). The role line only shapes guidance, such
as which topics the `user-onboarding-guide` tour offers and which commands a
reply suggests; it grants nothing, because every action is decided where it
runs. Rationale: guidance that suggests administrator commands to members
leads them into refusals, and asking the person would trust a claim the
signed context already answers.

Agents communicate through typed Pydantic models serialized as JSON. The
contracts carry routing, identity, correlation, task state, and result data.
Free-form prose may be content inside a typed field, but it is not the
agent-to-agent transport contract. Contract families that need replay or
cross-runtime compatibility use explicit versions.

Each team has a subject prefix and normally contains one `TeamArchitect` plus
named specialist pools. Every durable JetStream consumer is a pull consumer: a
receiver asks for its next message when it can act on it, and NATS never picks a
receiver and pushes (decision of 2026-10-04). Workers of one type share one
queue and ask for a task only while they are free. The transport adapter
refuses a push listener on the work stream, and an architecture test fails when
production code creates a deliver group or subscribes to NATS outside the
adapter (`tests/test_runtime_architecture_boundaries.py`). Presence records let late
joiners and the gateway discover live agents without turning presence into
proof of identity or authority. Agent status requests and snapshots bypass the
short broadcast age limit: a restarted manager must receive retained presence
even when startup takes longer than 100 ms. Replay keeps the sender's original
`last_seen_at`; liveness checks use that time and process evidence, so receiving
an old snapshot does not make a stopped worker look newly alive.
An explicit live probe accepts its correlated reply, or a presence snapshot
whose sender time falls between the probe's start and arrival. Older retained
snapshots remain discovery data and cannot verify an exact delegation target.
Before changing discovery or acting on an exit, the receiver calls
`custom_agents.agent_liveness.reconcile_received_status` to select the newest
sender-written status from the message, memory and the shared database.
An old exit cannot fail current work after a newer running status, and an old
running snapshot cannot restore an agent whose newer status says it exited.

## Work, scheduling, and recovery

### When the lead delegates

TeamArchitect delegates substantive questions and execution by default,
including research, comparisons, explanations, investigation, and code work.
One focused question normally needs one suitable specialist, without a formal
plan just to delegate. Independent work is dispatched together; dependent work
waits for its inputs. Concurrent tasks have distinct ownership of edits.
The lead handles clarification, coordination, protected lead-only controls,
brief replies supported by current context, and final synthesis. It respects
requests to answer directly or limit agents, and explains when no suitable
specialist can take the work.

This policy lives in `ua_definitions/agent_definitions/prompts/team_architect.md`.
The shared action instructions in `custom_agents/agent_instructions.py` allow
several independent delegation actions in one turn. The action outbox publishes
them sequentially, while workers can run them in parallel. Delegation keeps the
lead focused on coordination; it does not require duplicating specialists'
work for validation. The lead checks returned evidence, follows up on specific
gaps, and waits for required results before answering. More delegation can use
more model calls and add latency to a focused request. Existing access checks,
pool limits, and provider-limit handling still decide what can run.

Verify policy changes with real-model decision scenarios covering a substantive
question, independent questions dispatched together, and direct-reply exceptions.
Catalog and context tests verify instruction loading; real NATS tests verify
dispatch, waiting, results, and worker startup. Fake model outputs in transport
tests cannot prove that a model chooses to delegate more often.
The decision scenarios are in `tests/test_live_litellm_provider_smoke.py`, selected
with `-k manager_chooses_delegation` and enabled by
`RUN_LIVE_LITELLM_PROVIDER_SMOKE=1`. They use the existing live-provider config
and model-key lookup, with harmless research, shell, and notification tools;
they never dispatch the proposed tasks. A rejected key or unavailable endpoint
leaves model behavior unverified even when the transport tests pass.

### Worker pools and parallel work

TeamArchitect can hand out dozens of tasks at once, one `delegate_task` action
each. They run in parallel on as many workers as the team allows:

- **Shared queues, pulled.** Each worker type has one queue
  (`<prefix>.type.<AgentType>.work`) read through one durable pull consumer. A
  worker asks for one task only while it can start it at once
  (`custom_agents/pool_intake.py`): no turn running, nothing queued locally,
  not paused, draining, winding down or waiting out a provider limit. Unstarted
  tasks stay in the queue, where any free worker takes them and where their
  number can be read. Mailboxes (an agent's direct route, the lead route, manager
  control, the gateway's reply route) are pull consumers fetched continuously
  that stop asking while the agent's deferred inbox is full
  (`custom_transport/nats_pull.py`). Before this, NATS pushed each task to a worker
  of its choice, a busy worker kept it in its private inbox, and the lead's pickup
  check failed tasks that were only waiting.
- **An agent's consumers last as long as its id.** Each agent reads its
  mailbox and its control queue through two consumers on the work stream. An id
  set in configuration (`agent.agent_id`, or `--agent-id` for an agent run by
  hand) is a lasting route, so its consumers survive the process. Every other
  agent's consumers belong to its process: deleted when it exits, and removed
  by NATS once nothing has asked for
  `transport.process_consumer_inactive_threshold_seconds` (after the ack wait
  of a message a dead receiver held). That happens while an agent lives too: a
  mailbox stops asking while its deferred inbox is full. The pull loop then
  creates it again with the same name and filter, its messages still in the
  stream, and logs it as expected (`event=nats_pull_consumer_recreated
  expected=true`) only when the receiver had asked for nothing for that long; a
  consumer that vanished while it was asking, or a lasting one, is a warning
  (`expected=false`). That includes workers started from a
  start record (pool, scheduled, replacement and manual starts), whose id
  `spawn_agent` sets but which is drawn for that one start
  (`custom_agents/strands_agent.py`, `_direct_consumer_scope`). Until
  2026-11-19 a set id alone made the consumers lasting. Every worker start left
  two behind until the stream reached NATS 2.15's default of 1,000 consumers.
  After that, every new worker crashed while creating its mailbox, and the pool
  controller restarted it until the hourly start limit refused it.
- **The team lead removes what earlier releases left**
  (`custom_agents/worker_consumer_cleanup.py`): once when it starts, before it
  creates its own consumers and before its schedule loop, scheduler loop (with
  the takeover of dead workers' work) or any message can start a worker. A full
  stream refuses the lead's own mailbox too, so without that sweep the lead
  could not start. Then hourly while the last sweep kept leftovers whose owner
  may still run: one that still had a request open or a fresh heartbeat is
  removed once that ends. Leftovers whose start record names a run that cannot
  be checked (no proven run, so the record stays active) are never judged gone;
  the launcher's removal step or the offline script removes them with the
  runtime stopped, and until then the hourly sweep keeps finding them. It
  removes lasting mailbox and control consumers, push-era ones
  (`consumer-lifecycle-v1`, 2026-09-13 to 2026-10-05) included, whose owner is
  not configured (the lead itself and `agent.agent_id`), has no request open
  (only a live process holds one; a busy worker asks for nothing, so silence
  proves nothing) and is gone by the one liveness rule
  (`custom_agents/agent_liveness.py`), with or without a start record. Records
  are pruned after `retention_days`; the first version kept those owners'
  leftovers as configured agents for good. Process-owned consumers are removed
  only when the owner's start record proves it gone, since an agent without one
  may not have written its first status row yet. An agent run by hand with its
  own `--agent-id` (outside the supervisor, not supported) is not recognised:
  if it is stopped during a sweep it loses its consumers, not its messages.
  Messages still in a deleted mailbox stay in the work stream, and a consumer
  created again with the same name and filter delivers them. After each sweep,
  and every hour while it runs, the lead also reads the work stream's consumer
  count against the limit NATS enforces on it (a limit set on the stream or the
  account, else NATS 2.15's default of 1,000, which its configuration fields do
  not show; `custom_transport/nats_consumer_state.py`) and warns near it
  (`event=nats_stream_consumer_capacity_high`); the launcher's check does the
  same at each start, after its own deletions.
- **One message never stops a receiver.** A message the receiving release cannot
  read (malformed, or a message type or value another release added or removed)
  is logged without its content (`event=nats_message_undecodable`, with its id,
  type, delivery count and the failed field), then given back to its queue after
  10 seconds so a receiver that can read it may take it; its last allowed
  delivery ends it. An error that escapes a message's handling is logged
  (`event=nats_delivery_handler_failed`) and the message is given back the same
  way, while the receiver keeps asking. Before 0.8.1 either one ended the
  receiver's pull loop: an agent mailbox or the gateway's reply route stopped
  receiving, and on a worker queue the redelivered message stopped every worker
  in turn while the processes still looked healthy.
- **Set-aside messages reach an administrator.** Before a receiver ends a failed
  message on its last delivery, it saves the original bytes and non-reserved
  headers at `<prefix>.deadletter.raw.<copy-id>` and a separate diagnostic record
  at `<prefix>.deadletter.notice.<copy-id>`. Both use `<PREFIX>_DEAD_LETTER`,
  kept up to 3 days and at most 64 MiB, dropping oldest records first. Separate
  records keep a broker-sized original within the message limit; adding
  diagnostic headers to its body could close the receiver's connection.
  Stable copy ids include source identity, publication time and content, so
  retries deduplicate and a recreated memory stream cannot reuse an old report.
  On its scheduler pass the lead reads diagnostic records only and stores an
  Inbox notice for administrators plus a message to the configured chat when
  its person is still an active administrator (`custom_agents/dead_letter_watch.py`).
  It acknowledges reports after either destination succeeds, even if the other
  fails. Reports cover up to 200 copies, list up to 10, and wait 15 minutes after
  success before the next batch. Notices name copy ids, message types, ids,
  receivers and reasons, never content. An operator reads the retained bytes
  by the diagnostic header `UA-Dead-Letter-Raw-Subject`, using JetStream's
  last-message-by-subject lookup. Copy publications that fail are logged with
  `event=nats_dead_letter_failed` and the raw subject; the original still ends,
  so preservation is best effort when the broker cannot store the records.
  Deliberate expiry does not create a failed-message report. A receive loop that
  ends anyway is not restarted: it is logged (`event=nats_pull_loop_stopped`) and
  shown as a problem on the Status page, which notifies administrators. Before
  this change an ended message was gone, with only a log line left.
- **Claims.** A worker that admits a delegated task sends `DelegatedTaskClaimedV1`
  to the requester, which records the holder (`storage/delegated_task_repository.py`)
  and checks only that worker. Tasks still in a queue are neither probed nor timed
  out. Stops go to the holding worker; a task no worker took yet is withdrawn
  from the stream. The requester writes the task's record before publishing it
  and adds the stream sequence afterwards, because a free worker's claim can
  arrive before the publish call returns; writing it afterwards turned such a
  claim back into "waiting" with no holder, so stops withdrew nothing and never
  reached the worker (fixed 2026-10-17). A record that has a holder never goes
  back to "waiting" except through a handback by that holder. A delegation the
  outbox gives up publishing (its automatic retries are over) is failed with a
  cancellation record and its record closed (`event=delegated_task_never_published`).
  A failed publish call whose task a worker already claimed did go through and
  only its acknowledgement was lost: the action is finished as sent, its
  post-publish steps run (the parent waits, a requested check-back is kept) and
  the rest of the turn's actions run (`event=delegated_task_publish_confirmed_by_claim`).
  A publish that went through is recorded on the outbox action as soon as it is
  known (`publish_confirmed`, kept across later status changes and restarts):
  when a later step fails (for example storing the stream sequence), the retry
  runs only the steps after publishing and never publishes or cancels the task
  again; before 2026-10-18 a failed second publish could end with the cleanup
  cancelling a task already waiting in NATS. Retrying the steps after publishing
  still counts toward the automatic retry limit, so a persistent database error
  goes to the normal recovery path without cancelling the published task.
  As a safeguard, the
  watchdog checks and times out a "waiting" record without a stream sequence once
  no outbox action is still trying to publish it
  (`event=delegated_record_never_published`); the record's age alone misjudged a
  busy or restarted requester.
- **One holder per task.** NATS hands a task out again when its acknowledgement
  does not arrive in time: the worker that took it stopped after saving it, or
  NATS was unreachable for longer than the wait. Each task an agent executes has
  one team-wide custody row (`runtime_task_custody`,
  `storage/task_custody_repository.py`), claimed in the transaction that saves
  the task and released when it leaves the agent's saved work. A worker that
  receives a copy another agent holds drops it while that agent is alive, and
  takes it over when the holder is gone or handed it back after losing its
  lease (`custom_agents/task_custody.py`, `event=task_copy_dropped_held_elsewhere`
  or `event=task_custody_takeover`); whether the holder is gone is the team's
  owner-liveness rule (`agent_liveness.owner_liveness`, purpose
  `custody_admission`). Every custody acquisition (a fresh claim, a takeover
  and a recovery) reads the finished-task archive in its own transaction and
  refuses a finished task, so a task another agent finished after the
  admission's own archive read is never claimed and run again. The takeover
  moves the row only while the judged-gone holder still holds it; a holder that
  released or finished the task meanwhile was alive after all, so the copy is
  dropped (or, if the lead re-sent it after that holder's handback, admitted as
  a free task) and no fresh row is claimed for it. A holder wrongly judged gone
  that keeps running finds its next save refused for that task: it drops the
  task from memory, stops its running turn without a reply, stops the work the
  task had delegated and withdraws the access requests it waited on, and keeps
  working (`custom_agents/custody_loss.py`, `event=task_custody_taken_over`);
  the task itself gets no cancellation record, because its new holder runs it.
  The same happens when the row is gone although this agent never released it:
  the taker already finished the task (`event=task_custody_finished_elsewhere`)
  or gave it up unfinished, for example handed it back after a lost lease
  (`event=task_custody_released_elsewhere`). The old holder never claims such a
  task afresh, because that would run it beside the copy the lead sends again;
  a task an operator retired from the taker is abandoned on purpose.
  Task-sized history and result writes check the same custody rule as full
  snapshots, while requester-side delegation records remain the requester's
  to update. A mutation whose save releases its task reports that it did not
  commit; state changes then skip terminal callbacks and projection records,
  so an old holder never recreates records or reports an ending for released work.
  The save checks this after its own-row check and before the deferred
  message's exact-message check, so a refused save consumes no deferred
  message; the save that follows, without the taken task, does. A released
  turn's commands are stopped with the same reason as a whole-row takeover
  (`CUSTODY_LOST_REASON`).
  Admission reads custody before the
  finished-task archive, because a holder archives a task before its save
  releases custody. A copy of a task any agent of the team already finished is
  dropped too, and a replacement taking over a gone worker's saved work leaves
  out tasks another agent holds or any agent finished (the gone worker itself
  too, if it stopped between archiving a task and saving), together with that work's records of
  the tasks it delegated, whose workers are told to stop
  (`orphaned_subtasks.stop_left_out_delegations`). If custody changes while a
  starting agent adopts saved work, it reads the saved work again once. A
  second conflict while taking over gone agents' work starts without that work
  (`event=role_takeover_lost_race`, logged as an error): it stays saved with
  its holder, the lead's replacement pass adopts it if that holder is gone, and
  a startup agent that stopped here would stop the whole runtime. A second
  conflict on the agent's own saved work stops the start
  (`RuntimeRecoveryStartFailed`): starting without it could leave it unrun or
  let the agent's first save replace it. A copy dropped while its holder looked
  alive relies on that takeover if the holder stops later, so it is not run
  when `agent.same_role_runtime_takeover_enabled` is off. Before 2026-10-17
  each agent checked only its own records, so such a task ran twice.
  Every delegation gets a generated task id, never one the model chose, so a
  new task can never look like a copy of an earlier one.
- **Worker pool controller** (`custom_agents/worker_pool_controller.py`, trusted
  code in the team host loop). For each worker type it reads waiting tasks, idle
  workers asking and the oldest wait from NATS, plus running, starting and
  draining workers. A type with tasks and no worker gets one at once; more start
  when tasks waited `agent.worker_pools.scale_up_wait_seconds` with no free
  worker, up to the type's pool size and the team limit. Workers above a lowered
  size leave once they hold no work; idle workers leave after their idle time.
  A start counts as successful only once its worker is ready. A start that
  ends before then fails its start record with the reason: a crash (the error
  type and a NATS refusal's code and text), `startup_timed_out`, or a refusal
  code from a fixed list (`KNOWN_START_CODES`; never free error text, since
  the reason reaches TeamArchitect and administrators). Only failures that say
  something about the type count (`counts_as_failed_start`): a start the
  runtime ended (shutdown, restart cleanup), one ended by an edit made while it
  started (a schedule's policy, the definition, a limit, automatic starts
  switched off), one ended by a schedule's own startup timeout that is shorter
  than its type's (`schedule_startup_timed_out`), and an older release's record
  without a reason or with its free error text (never shown either) do not.
  After a failure the controller waits
  `agent.worker_pools.start_failure_backoff_seconds` (10 seconds by default)
  before the next start of the type, doubling with each failure in a row up to
  `agent.worker_pools.start_failure_max_backoff_seconds` (600 seconds by
  default; both capped at 3600 seconds by `START_FAILURE_MEMORY_SECONDS` in
  `runtime_settings/worker_pools.py`, with the controller's `start_history`
  lookback widening automatically to at least
  `2 * start_failure_max_backoff_seconds + max(HUNG_START_MARGIN, lease_seconds)`
  so consecutive failures at high backoff still open and sustain
  `start_failed` incidents), then makes
  exactly one start and none while it is still starting. A start the launcher
  stopped, or cannot check, that has stayed unknown for over five minutes (or
  the start lease, when longer) is hung: it no longer holds the next start,
  but it keeps its pool slot, and until an hour after it became unknown the pool view (`starts_hung`) and
  the start_failed and capacity texts name it; after that it shows only as
  `workers_unknown`. A worker of the type that becomes ready clears the failed
  starts before it: those that ended before it was ready, and those whose
  start was made before its own. Two failures in a row while tasks wait
  open a `start_failed` review and an administrators' notice; both name the
  failure and say that a larger pool or a higher start limit does not help. A
  refusal by the hourly start limit opens it at once; with no failed start the
  text points at how often workers of the type are started instead. A
  launcher refusal made before a start is recorded (for example the type's
  definition cannot be read) opens it on the second refusal in a row (the
  controller counts them in memory) and its text names the refusal; such a
  start is tried again every pass without a wait. A type whose shared queue
  NATS refuses to create (for example 10026 at the work stream's consumer
  limit) is shown in the pool view (`queue_unavailable`) and reported the same
  way from the second pass; a timeout or a 503 "temporarily unavailable"
  answer is only logged (`event=worker_pool_queue_create_failed`). The texts'
  advice follows the kind of failure: the NATS server and stream limits for a
  NATS refusal, the runtime log for a crash, what is slow at startup for a
  timeout, the definition and denied types for a refusal code. A schedule's
  blocked reason likewise keeps only known codes (`block_reason`). Only a problem of failed starts ends
  as soon as a worker of the type is ready; the others end after
  `review_repeat_after_minutes` without being seen. Until
  2026-11-19 an accepted start counted as success at once. Workers that
  crashed at start (their stream was at its NATS consumer limit) were
  restarted every pass until the hourly start limit refused them, and
  TeamArchitect saw only that refusal, with advice to check the start limits.
  That refusal is now logged once when it begins and once when it ends.
- **Pool sizes.** `agent.worker_pools.default_max_workers_per_type` (4) applies
  until TeamArchitect sets another size, lasting or until a time, with
  `set_worker_pool_limit`; it can never exceed the operator ceilings
  `max_workers_per_type_ceiling` (16) and `max_total_workers_per_team` (32).
  Administrators get an Inbox notice of every change. One size per type covers
  delegated and scheduled work, since a worker does both.
- **Reviews.** When a pool or the team reaches `capacity_warning_ratio` (95%)
  of its limit while tasks wait, when tasks of a type keep hitting model provider
  limits, or when a worker cannot be started, TeamArchitect gets a
  `worker_pool_review_...` task (working for the maintenance owner, an
  administrator) and chooses a larger pool for a while, a larger pool for good,
  no change, or fewer workers. A problem that keeps coming back
  (`recurring_incident_count` times in `recurring_incident_window_hours`) is also
  sent to administrators' Inbox by trusted code
  (`custom_agents/worker_pool_reviews.py`).
- **Provider limits.** A worker whose model provider keeps refusing calls on a
  delegated task does not ask the person: it pauses the task, retries after a
  growing wait and takes no new work meanwhile, and no workers of its type are
  added. After `provider_limit.max_retries` the task fails with a typed
  `TaskFailureV1` (`provider_limited`), which wakes the requester
  (`custom_agents/provider_limits.py`).
- **Lost workers.** A task whose worker died is taken over by a replacement, or
  handed back to the queue after a lost lease; each move to another worker is
  counted from claims, and after `max_retries_after_worker_loss` (3) moves the
  task fails as `worker_lost`.
- **When the requester wakes.** Its model runs again when every delegated task
  ended, at once when one failed with a typed reason, or when a
  `check_back_after_minutes` set on the delegation passed
  (`custom_agents/delegation_wake.py`). An early wake-up holds the parent's
  execution lane (the main lane, or its request's own lane for a request from a
  parallel thread) and moves the waiting task to running with a compare-and-set,
  so it never runs a second turn for a task that a delegated result handled
  meanwhile already resumed or finished. Meanwhile trusted code sends the person
  counts ("9 of 24 done, 4 running, 11 waiting for a free worker") at most every
  `progress_notices.interval_minutes`.
- **One named worker.** A delegation that also names a worker
  (`target_agent_name`) goes to that worker's own mailbox
  (`<prefix>.agent.<id>.work`, the id it answers a live status check with),
  never to the shared queue; the type only checks that the worker is of that
  type. Only that worker can take it, so it is checked and timed out while it
  waits. Before 2026-10-05 a type given alongside a name won, so such a task
  went to the shared queue.
- **New types.** The team's worker types are read from the current definition
  catalog on every use (`LocalAgentTeamRuntime.agent_types`), so a specialist
  type TeamArchitect creates is listed in its routing context, accepted for
  delegation and scaled by the controller at once, with no restart.
- TeamArchitect sees all of this with `inspect_worker_pools` and
  `inspect_delegated_work` and stops a delegated task with
  `cancel_delegated_task` (tool `fn:worker_pools`).

Agents can inspect their current user's unfinished queue with `list_task_queue`
and manage another task of the request they work on through
`control_task_queue` (`custom_tools/providers/task_queue.py`). A turn controls
only its own request (owner's decision 2026-10-19): the target's stored signed
context id must equal the turn's verified one (`access_runtime.request_id_of`,
`verified_context_id`), checked before any state check, so stop is limited too.
For another request the tool refuses and the person is told to ask in that
request's thread or to stop it with `/stop task` or Settings → Tasks. Why: a
person often has several requests open at once, one lead model turn running
while the others wait for workers or people, and a model turn for one request
must not end or wake another request the person is waiting on; people's own
stops go through the manager without a model turn and stay immediate.
New request admission also runs without the model execution slot: it saves the
request in the normal task queue and wakes the existing queue drain. This keeps
new chat tasks visible and controllable while another turn runs or the agent is
paused. A message that may resume reasoning (a worker's result, a question or
answer, a credential form's or setup page's result) is never handled inside
the mailbox's delivery callback either: it is saved to the deferred inbox,
acknowledged, and handled by the execution lane of the task it concerns
(`deferred_message_runtime.may_resume_a_turn`). The mailbox waits for each
callback, so a turn there held back every other message.

**Parallel threads.** Web Chat's **Run concurrently** switch is a setting of
each thread (owner, 2026-10-29), stored on its gateway session
(`gateway_sessions.parallel_thread`; internally such a thread is a parallel
thread). The person changes it through the thread update route, and
`set_session_parallel` saves it in one conditional update that refuses while
a request is open in the thread's conversation (the durable running-request
record, `open_request_session_keys` on every event page). Why the lock: a
message sent while a request is open is guidance for that request and reaches
it in its own lane, so a change then could not apply to anything the person
sees. The gateway gives each request the setting it has when the request is
recorded as open (`GatewayContext.parallel_thread`), read after admission so a
change saved during the person-setup check is not missed. Messages carry no
setting, the thread keeps its conversation and model history either way, and
new threads (New Chat, `/new`) start with it off. The
team lead runs each such request in an execution lane of its own
(`custom_agents.execution_lanes` decides the lane,
`custom_agents.execution_lanes_runtime` runs the lanes,
`runtime_hosting.agent_execution` allows one turn per lane): its
turns run at the same time as the main lane's and other parallel lanes', up to
four lanes at once, while one request's turns still run one at a time. A
schedule or Objective work created in a parallel thread copies that request's
context, mark included (`custom_tools.providers.schedules`, the turn action
outbox), so each of its runs gets a parallel lane of its own and counts toward
the limit (owner, 2026-10-28: work set up from a parallel thread runs in
parallel). That copy is the setting at creation: turning the thread's switch
off later leaves such work concurrent, and work made while it was off stays
ordinary (owner, 2026-10-29), because the scheduler claims runs from the
schedule row without asking the gateway. Its runs may therefore overlap a new request in the same thread;
repeated runs of one schedule do not, because the scheduler skips a fire while
the previous run is active. All other work (ordinary chats, New Chat, `/new`,
schedules created elsewhere, heartbeat runs, other chat apps, and every
worker) shares the main lane, one turn at a time, as before.
Why: by turning Run concurrently on the person says the thread's requests do
not overlap their other work (owner, 2026-10-27). Overlapping changes are checked
only where stores check them: the change ledger refuses the later of two
requests' changes to a personal knowledge page (`agent.request_conflict_checks`
turns this off); memory facts, schedules, heartbeat items and Objectives refuse
only a change decided from an older version (`changed_since_read`); shell,
Python and file-tool writes are not checked. Each turn is self-contained: its
task, person's model, stop handle and Strands agent live in the task's work record
(`custom_tools.runtime_context.TaskWork`), bound by the runner around the
task's handling, and every tool, hook and post-turn step reads them from
there, never from an agent-wide current task (`custom_agents.turn_registry`
records the running turns; `custom_agents.strands_parts` and
`custom_agents.strands_agent_builder` give each lane its own Strands agent
and tool state). Conversation history and summaries stay with their thread;
team facts and the person's saved preferences remain shared across their
threads. Background completion archives model messages only from that task's
own work record. Optional model-generated summaries and compaction use fresh
SDK history for every operation, while reusing the selected provider model.
The saved conversation synopsis still carries earlier context forward: each
compaction prompt includes that thread's prior synopsis and the next block of
turns. A fresh SDK agent removes only implicit history from earlier summary
calls. `NullConversationManager` disables SDK history trimming, not retention,
so reusing a summary agent would include another thread's prompts and answers.
Settings marks such requests **Parallel**.

How the lanes run, and what they share (`custom_agents.execution_lanes_runtime`):

- All of a parallel request's work runs in its lane: answers that resume its
  paused turns, waiting messages, due retries of its saved turn actions (the
  turn action outbox, each retried as its source task's work), runtime mailbox
  events and queued tasks. Decision wake-ups for its delegated work
  (`custom_agents.delegation_wake`) hold its lane too; the scheduler pass
  skips a request whose lane runs a turn and looks again on the next pass.
- The limit of four counts every lane in use, whether a lane worker or the
  scheduler's or a delivery's resume holds it. Requests already under way go
  before new ones, and a worker's end starts a lane that waited for the limit
  (a worker ends a little after it releases its lane, so the release alone
  did not).
- A lane whose waiting work fails, or whose step raises, is not started again
  before a backoff delay (5 s doubling to 300 s), since its work stays waiting.
- Background work (the queue drain, the lane pass and its workers, delayed
  wake-ups) starts without the values of the turn that started it
  (`runtime_hosting.turn_context`): its task binding, lane, person's summary
  model and model keys.
- What is about the agent, not one Strands agent, is shared by all of them:
  MCP servers that failed to load (`custom_agents.mcp_server_tools.ServerFailures`,
  so `mcp.load_retry_window_minutes` holds across lanes), and the skills a
  change reloads into every live Strands agent
  (`custom_agents.skill_catalog_runtime`). Building a lane's Strands agent
  re-reads skill folders only when they changed, and a rebuilt lane agent
  keeps the request's loaded tool groups.
- Model failover: a turn whose Strands agent is older than the agent's model
  (another turn switched after the same outage) retries on the current model
  without recording a failure or switching again
  (`custom_agents.model_failover_runtime`).
- The scheduler claims due schedules while the main lane is free. While it is
  busy, the team lead still claims the schedules set up in a parallel thread,
  so their runs start on time beside other work (owner, 2026-10-29). The
  schedule row records this (`scheduled_messages.parallel_thread`, from
  `custom_agents.execution_lanes.schedule_runs_in_parallel_lane`, the same
  rule as the lane choice for running requests), and
  `scheduled_runtime._schedule_claim_scope` limits the claim to such rows. At
  the limit of four, such a run waits in the queue like any other parallel
  request.
- A thread's Run concurrently setting turns off when `/switch_conversation`
  or `/switch_topic` moves it to another conversation, and the reply says so
  (`GatewaySessionService.switch_conversation`). The setting is the person's
  word that the thread's own conversation does not overlap their other work,
  and an older conversation may be continued elsewhere. Web Chat, the only
  place a person changes the setting, does not offer these commands. A Web
  Chat thread reaches them only after the debug-only `/switch_session` moves
  it to Telegram, Discord or the command line, where the setting can no
  longer be changed; the owner kept the rule for that case (2026-10-29).
Cancellation retains history and stops attached work; resume refuses unresolved
approvals, questions, delegation and runtime review. Pause notices identify the task and affected
worker. Settings also pages finished task results across agents, including
stopped workers, ten records at a time. Runtime Controls sorts schedules by next
fire time, with undated schedules last.

When another agent takes over work, custody release tracks a separate stop
operation for each affected turn. A later takeover stops its turn immediately
even while an earlier turn is cleaning up. Repeated notifications reuse an
in-progress stop, so they cannot cancel that cleanup a second time.

Self-status, own tool-result inspection and current-task history notes are
part of every agent's standard access. Artifact inspection checks agent,
team and task ownership; older manifests without ownership metadata are rejected.

Universal Agents keeps different kinds of work separate:

- A `Task` is one executable unit of agent work with a terminal lifecycle.
- A `Plan` is manager-owned orchestration state for one strategy or attempt.
- An `Objective` is a durable user-visible outcome that can span several Tasks
  and Plans. It belongs to the person the creating task worked for, or to the
  team when that task worked for no person. All of a team's Objectives sit in
  the team lead's one durable scope, so its Objective tools check each one
  (`access_control/ownership.py`, `objective_access`): a task reaches its
  person's and the team's Objectives, and only work for no person or for an
  administrator changes the team's. A task names another task as a source of
  work, or reads its execution digest, only when both work for the same
  person (`named_task_access`).
  Reading the current task's own digest needs no signed identity; using it
  as a source of new work still requires verification.
  Creation checks the source's existing Objective and Plan, and refuses to
  reuse a Plan already owned by an Objective even for an administrator.
  `spawn_task` creates separate work with its own Plan. Applying a work-profile
  proposal checks current authority again; it grants no lasting authority.
  Missing and inaccessible
  Objective and Plan ids return the same tool result.
  Linked heartbeat items follow the Objective's reading and changing rules,
  including edits that do not supply a replacement Objective id. A shared
  heartbeat launcher keeps its own person's identity and delivery context;
  before changing conversation or run state, it refuses an item whose Objective
  that person cannot change. This prevents private Objective and Plan hydration
  into another person's work without introducing a second signing path.
  A schedule payload uses only its authorized Objective link; rejecting an
  inherited link also clears it from the copied task metadata.
- A manager schedule or `ScheduledMessage` creates agent work later. A model
  interprets that work when it runs.
- An execution job runs one immutable Python or Rust revision on a one-shot,
  interval, or cron schedule. No model reinterprets the code at run time.

For recurring specialist work, the TeamLead can authorize automatic worker startup
within current operator limits. A deterministic controller starts eligible workers;
workers claim schedules from the shared database. Durable occurrence receipts join
task admission in one transaction. Readiness checks the worker type's tools; access
is the worker type's own (given ahead of time with `authorize_scheduled_job_access`)
and every call of a run is decided for the worker type and the owner. A saved worker policy is compared only
with what a team-written agent definition declares
(`custom_agents.schedule_definition_identity`): code releases never pause a
schedule, while an edited team definition pauses it until the owner reviews the
differences and TeamLead re-saves. A schedule's saved fingerprint
(`custom_agents.schedule_execution_identity`) covers its task, owner, target and
delivery but not its run notes, which runs write themselves; paths that change a
schedule with the authority a re-save needs (the owner's own edit, an approved
change, the gateway moving a maintenance schedule to the person's current chat)
move the saved policy along (`follow_authorized_change`). See
[Scheduled workers](user_docs_source/scheduled-workers.md).

A schedule change never overwrites a newer one (`custom_agents.schedule_store`).
Exact-agent targets keep the same durable run receipts as agent-type targets:
admission checks the configured target and the worker's actual task custody.
Superseding a run closes its receipt and any same-worker occurrences merged
into it in one transaction, so those occurrences cannot keep an exhausted
schedule after its work stops. Merged occurrences retain their coalesced state
to record that they never ran separately.
Admitting a job's last run does not remove the schedule's identity or access
(2026-10-30). A worker's run proves whom it works for with the schedule's
permit, checked live against the row (`access_control.task_identity`), and its
job access comes from the schedule, so removing the row at admission failed
one-time reminders within a second of starting. While the run's receipt is
unfinished the schedule is *finishing* (`remaining_count = 0`,
`schedule_store.is_finishing`): claims, wake times and enabled listings skip
it, and the Settings card, stuck-schedule notices, telemetry and the agent's
`list_scheduled_jobs` (`final_run_in_progress`) show it as finishing, not
overdue. A schedule ended by its end date keeps its following run time
instead, blocked by that date, so a later end date set during the run lets it
go on. The pruning pass removes the row, and ends its grants, once the run's
terminal snapshot closes its receipt, or once the receipt is older than a
run's identity lasts (7 days), so a receipt nothing closed cannot keep a
schedule forever. Only runs a worker claims get receipts (a person's
schedules and `local_worker` system timers); the team lead's own system
timers sign their runs, are never checked against the row, and still finish
at admission. Removing or turning off a schedule still ends a running last
run's access at once. Moving a finishing one-time reminder, or making it
repeat, gives it its runs back; any other edit leaves it finishing.

A schedule whose runs fail is reported once per problem
(`custom_agents.scheduled_run_failures`). A top-level scheduled run's outcome
is saved in its terminal snapshot transaction, because the task is archived
right after (`storage.scheduled_run_problems`: one row per schedule, holding
the first failed run of the current problem and the run that finished after
it, with routing and the schedule's name, never instructions or output). The
lead's scheduler pass reports the rows through the stuck-work notices
(`custom_agents.stuck_work`): the person the run's original signature names
(`task_identity.reported_schedule_run`) gets one Inbox notice and one chat
message at once, administrators an Inbox notice for team or system work.
Further failures say nothing until a run finishes, which sends one "working
again" notice; a schedule that ended, was removed or was turned off closes the
problem with no message. The notice never names a cause (a failed task keeps
only error text, and a typed cause would change a shared message contract);
it suggests a question for the person's assistant that names the run's task
id, which `get_task_history_window` reads. It ignores the schedule's
`notify_on_failure`, which governs the results a run reports, and replaces the
wait limit's own chat message for scheduled runs. These rows are operational
state and do not move in a team transfer.

Every write that depends on a schedule's current values reads, decides and
writes in one write transaction (`ScheduleRepository.write_locked`: SQLite's
write lock, or PostgreSQL's schedule-id and row locks). A run changes only its
notes; an edit made to a copy read earlier is refused when the schedule is gone
or someone changed it meanwhile, and keeps the next run time, count and notes
unless it set them; turning on and off, pausing and resuming keep the claim,
and whoever starts or signs a claimed run checks again that the schedule is
on, not paused and not ended; and the advance after a run applies only while
its agent holds the claim and the claimed run time still stands; a one-time
schedule re-timed during its run stays at the new time, while a counted series
counts the run and finishes after its last one. The Schedules page and the
chat and CLI schedule commands bind their controls to one digest of the schedule
as listed (`schedule_listing_digest`): it leaves out a repeating schedule's next
run time and the run notes' content, which runs change by themselves, so a
schedule that runs often can still be paused. Before, saves replaced whole rows with copies read earlier,
which could bring back a deleted schedule, undo a pause, or make a run happen
twice.

The agent schedule tools bind their changes to the same digest
(`custom_agents.schedule_changes`). `list_scheduled_jobs`, `create_scheduled_job`
and every change that went through return each schedule's `record_digest`;
`update_scheduled_job`, `pause_scheduled_job`, `resume_scheduled_job`,
`disable_scheduled_job` and `remove_scheduled_job` require it back as
`expected_record_digest`. The change is built only while the stored schedule
still has that digest, and the store checks it again in its write transaction.
A model that read a schedule before another request changed it gets
`changed_since_read` (`custom_messages.enums.ChangeRefusal`) and reads it again,
instead of overwriting the newer change; a change to a schedule the runtime
manages is then refused before it is staged, and approvals keep their own
digests and exact permits. Claims, the remaining count, a repeating schedule's
next run time and the run notes are not in the digest, so scheduler runs never
make a read stale. The stored schedule's `timing_revision` increments on an
explicit timing change and participates in the digest. This lets a delayed
retime detect another explicit retime without treating a normal scheduler
advance as an edit. Replacements preserve or increment the stored revision;
they cannot reset it from an older copy. Before 2026-10-20 a tool change started from the schedule as
it was when the call ran, and only a change racing that call was refused.

`ScheduleStore.update` returns the exact snapshot saved by its transaction.
Objective work-session rollback uses that snapshot as its base, including the
assigned timing revision. It can reverse its own failed reconfiguration while
keeping later run notes, and still refuses to undo a person's later stop or edit.

A model's `schedule_message` turn action only creates a schedule. Its payload
has no schedule id: the runtime names the new schedule before the turn-action
outbox saves the action, and the outbox creates it with
`ScheduleStore.add(create_only=True)`, which never changes a stored schedule
(`schedule_installation.create_schedule_from_turn_action`). Running the saved action
again after a restart finds its own schedule and creates no second one. Before,
the action took a schedule id and replaced the stored schedule with that id,
owner included, so one person's request (a worker's as well as the lead's)
could overwrite another person's schedule. Existing schedules change only
through the schedule tools above. Trusted installers keep the replace path: the
gateway and InternalImprovementAgent send `ScheduledMessage` messages whose
`install_mode` decides what happens to a stored schedule
(`scheduled_runtime.handle_scheduled_message`), and runtime code (Objective work
schedules, retries after provider limits, after-action review schedules, team
transfer imports) calls the store directly.

The comparison includes a one-time reminder's due time and the run-note policy,
so a stale reschedule or notification edit is refused too. Explicitly moving a
repeating run requires its next time to remain unchanged since the read; other
edits preserve automatic advances. Before admission a worker releases a claim
whose occurrence was re-timed, and the admission transaction refuses a future
due time using the database clock. Objective schedule rollback compares against
the state that installation wrote, so it cannot undo a later stop or edit.
Reconfiguration and rollback both preserve notes written by running work.
Time checks keep subsecond precision: SQLite uses its process's host clock,
and PostgreSQL reads the server's wall clock after any lock wait.

Whether a worker start's process is gone is proven, never assumed from a timeout
(`runtime_hosting.process_run`). The supervisor holds an exclusive lock on
`runtime/process_run.lock` and passes the locked file to every agent process, so
the lock lasts while any process of that run lives; a new supervisor starts only
once it gets the lock and gives the run a new id that every start records. A
start from an earlier run is therefore settled at once after a restart or a
replaced container, and new runs never attach to a start whose process cannot be
checked. Before this, a recreated container left such a start "unknown" for good
and it blocked every later run of its worker type (2026-10-03).

Stuck schedules are reported by trusted code, not a model
(`custom_agents.stuck_work`, `custom_agents.stuck_schedules`): on every pass the
team lead's scheduler loop finds schedules that are overdue and not picked up,
and after `agent.schedule_workers.review_interval_seconds` tells the owner (Inbox
notice and one chat message) and, when only they can fix it, administrators;
recovery is reported the same way, and each incident once
(`storage/stuck_work_repository.py`). The Schedules card shows **Not running**
with the same explanation. A missed one-time run is turned off and its owner
told. This replaced a self-addressed TeamLead review task that carried no person
and no chat route, so its findings reached nobody. A finishing schedule (its
last run still working) is never stuck. Scheduled jobs whose runs fail are
reported through the same notices (`custom_agents.scheduled_run_failures`,
above).

Stuck tasks are reported the same way (`custom_agents.stuck_tasks`). The team
lead reads every agent's saved work in its team (read-only) and reports one
incident per request and condition: the agent holding the work stopped reporting
in, a handed-back task nobody picked up, an access decision or a question to the
person still waiting (reminders after a day), no progress while in progress, or
a task waiting on nothing (`task_waiting_on_nothing`).
Thresholds live in `agent.schedule_maintenance.stuck_tasks`. The person comes
from the root task's signed context (read, never used to authorize); without one
only administrators are told, and their notices never quote the request. The
task monitor also observes its own scheduler cadence
(`custom_agents.liveness_observation`). After a pause longer than the normal
60-second scheduler wait plus one 20-second heartbeat interval, it gives
workers 60 active seconds to refresh their heartbeats. During that window,
heartbeat-only takeover waits and task incidents remain unchanged; launch
records, process evidence and explicit exits still decide. Host sleep cannot
make a live startup agent look dead in any case: it is judged by its process,
not its heartbeat (see below). Signed
work for no person is labelled as system work or maintenance. A cleared warning
reports that the condition ended, without claiming new task progress.
The same pass also frees a work slot held by a task whose turn is gone
(`turn_failure_runtime.release_orphaned_slot_when_idle`), which previously
waited for new work to arrive.

A task waiting on nothing is not running (waiting, paused or ready), is not in
its agent's queue, and has no reason to wait. Every legitimate reason is listed
in one place, `custom_agents.task_wait_reasons`, each read from the record the
runtime saves for it: from the agent's saved work (queue, delegated work, a
question, a recoverable pause, a person's decision on an access request, a
finished `set_up_tools` run whose answer the agent holds for the task's lane,
an outside result such as a credential form, an interrupt sent to the
requester, a running action batch or held reply, an isolated recovery, a queue
pause), and from team stores, read only when saved work explains nothing (a
waiting access request, a running plan, the setup run the task's record names
while it still waits, a provider retry timer). A new kind of wait must save a
record one of these rules can find. A setup-run record excuses a task only
while its run waits or its answer is held for the lane, by the agent process
that saved the work. The runtime keeps that mark only while a paused turn
waits for the answer: a failed save of the mark is undone, a dropped turn
or a resume from a note removes it, and agent start removes every mark,
since no paused turn survives a restart. A record whose run ended or is
missing is reported once nothing has resumed the task. No saved record says when the last reason ended, and accepted
guidance adds history to such a task without moving it, so the wait counts from
the first pass that sees it: the stuck-work engine takes a per-finding wait
(`StuckFinding.notice_after`, here `no_progress_after_seconds`), and a pass that
no longer sees it closes the untold incident. Its person is told to stop it and
ask again; administrators hear only when no person is verified. A store row
about one task that cannot be read leaves that task's incident as it is
(`StuckFinding.undetermined`, `event=stuck_task_wait_reason_unreadable`) so the
other conditions go on. The check was added after a request sat waiting for
about 16 hours (2026-11-14) with no condition noticing: its saved workflow had
queued it to continue, and its turn's result then set it waiting, which removed
the queue entry.

Five repairs keep work from getting stuck in the first place:

- The team lead starts a replacement worker for a dead agent that still holds
  unfinished work (`custom_agents.orphaned_work_takeover`); the replacement's
  startup takeover adopts it in one transaction. A replacement that fails
  before it is ready, or retires while the work is still held, is followed by
  another 1, 5, 15 and 60 minutes after the previous one ended; after the
  fifth the lead gives up and logs `event=orphaned_work_takeover_gave_up` with
  the task ids. The give-up is not lasting: the lead starts no further
  replacement for that work until the attempt records are pruned
  (`agent.schedule_workers.retention_days` after the last attempt ended, 30
  days by default) and then begins a new series of five; an agent of the type
  that starts before then for another reason still adopts the work. A dead
  owner whose person is not known is logged once
  (`event=orphaned_work_takeover_skipped`). Each attempt has its own start id
  (`takeover:<owner>:<attempt>`): with one fixed id, a replacement that
  crashed on a full work stream (2026-11-19) was found again on every pass,
  and its work stayed stuck until the record was pruned about 30 days later.
  One replacement adopts the work of every dead agent of its type, and starts
  for one type and person join, so the series runs once per type and person:
  one dead owner leads it and the others wait. A give-up covers the owners
  with no proof of life after the series' last attempt ended, each logged with
  its own task ids. The proof is the latest of the owner's last save and its
  last heartbeat (a worker waiting on an approval saves nothing for days but
  heartbeats every 20 seconds); a start record's end is not proof, since the
  lead ends earlier runs' records after the fact. A worker alive after the
  series ended leads a new series, whose replacement adopts the given-up work
  too, and keeps leading it once its status row is pruned, since its own
  attempts began after the give-up and the lead remembers the heartbeat it read
  (until it restarts) for one whose first tries were refused; an owner whose
  own series gave up never leads again. A refusal that leaves no start
  record (the type was removed, a worker or start limit is reached) is paced
  with the same delays and then tried hourly, never given up, since a limit
  frees again. One rule
  (`custom_agents.agent_liveness`) decides whether an agent is gone, for
  takeover, replacements, schedule coalescing and stuck-task notices alike. A
  worker started inside another process is gone when its start record ended or
  its process is proven gone. A startup agent or the team lead reports its own
  process in its status (`AgentStatus.process_identity`) and is gone only when
  that process is proven gone (`runtime_hosting.process_run`); while it runs it
  keeps its work, however old its heartbeat. An agent that reports no process,
  or whose process cannot be checked from here (logged as
  `owner_liveness_unknown`), is judged by its heartbeat, after
  `agent.schedule_maintenance.stuck_tasks.owner_gone_after_seconds`. The proof
  assumes every agent process of a team is a child of one supervisor run on one
  host: a process from another run counts as gone whatever host it names, so
  agent processes of a second runtime sharing the database are not supported.
  Each agent writes only its own status row as it stops (marked exiting from
  the moment its exit begins); the team lead stores other agents' presence only
  when it is newer, never later than its own clock, and removes rows of agents
  that are gone on its own timer, so a manager-only restart no longer makes
  running startup agents look gone.
- A worker stays up while it holds any unfinished task, waiting ones included
  (`strands_team.worker_holds_work`); replies to a waiting task are addressed to
  it.
- An access decision follows its task: any agent of the request's type whose
  task waits on it accepts the notice, and each agent periodically resumes tasks
  whose requests were decided while the notice went to a previous agent
  (`access_request_runtime.resume_decided_access_waits`).
- A finished tool setup follows its task the same way: at start, after restart
  recovery, and on each scheduler pass (at most once a minute), each agent
  resumes its own tasks whose `set_up_tools` run ended without resuming them
  (a restart while the answer waited for the lane, a lost wake-up, a run that
  is not stored, a result whose next step was lost), from a note with the
  run's result (`tool_setup_run_runtime.resume_ended_setup_runs`). It leaves
  a run another step is working on, or saved in the last 30 seconds, to the
  next pass, so its warnings (`event=tool_setup_run_recovered`) name only
  real lost wake-ups.
- A task that ends with delegated work still running stops it
  (`custom_agents.orphaned_subtasks`), and a worker still reporting on work whose
  request ended is told to stop.

A cron schedule carries its own `cron_timezone`, and its next run is computed in
that zone (`custom_agents.schedule_store.compute_next_fire_at`; a cron schedule
without one is refused). The store fills it when a schedule is added: the
owner's request time zone from the schedule's metadata (the gateway sets it from
the person's profile), else the instance time zone (`user.timezone`). The owner's
zone is the default because the team's people may live in different zones and
"every morning at 9" means their morning (owner's decision 2026-09-27). The zone
counts as control state, so changing a system-managed schedule's zone needs the
same permit as changing its cron. Callers that bind a permit before saving set
it themselves (`with_cron_start`). Cron schedules saved before this ran in UTC;
each scheduler start fills any still missing (`fill_missing_cron_timezones`,
logged per schedule). The launcher also sets `TZ` from `user.timezone` for
itself and every process, so log times are local; an ambient `TZ` wins.

Each agent's scheduler loop renews its launch lease, refreshes its status,
recovers stalled subtasks and fires due schedules in repeated passes. One failed
pass does not stop the loop: it is logged as `scheduler_pass_failed` with a
traceback and retried after a delay that doubles from one second up to 60
seconds. A stale launch lease (`scheduler_launch_lease_lost`) is different:
another owner holds that launch, so the loop stops claiming scheduled work and
the worker winds down (`custom_agents/lease_loss_wind_down.py`):

1. It leaves the shared queue for its agent type, so no new delegated work arrives.
2. It returns each task it has not started, and the task it is executing, to the
   TeamLead as a `WorkerTaskHandbackV1` message, one task per message with a
   deterministic handback id. The running turn is interrupted without a
   cancellation record, so the task can run elsewhere, and its running shell
   and Python commands end before the handback is sent, so the rerun never
   overlaps them. New requests that still reach the worker go to the TeamLead
   the same way. A running task whose final answer was already sent is
   completed by this worker instead; handing it back made another worker run
   it again and send a second answer. "Sent" looks at
   the task's latest task response only: the task is in FINALIZING_PLAN (entered
   only before a real final answer) and the outbox shows that response
   dispatched or completed, or it reached the post-publish step. The outbox
   records an answer it held back (final review, pending delegated work, a
   manager escalation, an access workflow's unfinished steps) with its own
   status, `held_back`, so such a task is
   handed back, and the next worker is not told the held-back answer was sent.
3. It keeps tasks that already started and now wait on a person or subtask,
   because replies are addressed to this worker's id, and keeps timed waits
   whose `resume_at` falls before the deadline so they can resume and finish.
   They may finish until `agent.schedule_workers.lease_loss_wait_timeout_seconds`
   (default 30 minutes) after the lease was lost; then they fail with an
   explanation to the requester, their pending subtasks are asked to stop, and
   an access request they were waiting on is withdrawn so the reviewer is not
   left with an open item. A timed wait whose `resume_at` falls after that
   deadline (and that does not already hold an answer) fails immediately with a
   message to the requester, clears its wait record, and asks pending subtasks
   to stop instead of holding the worker open until the timeout.
4. It exits once it holds no unfinished task. Until then it keeps publishing
   presence, so a starting worker of the same type does not adopt its tasks.

The TeamLead accepts a handback only when the sender owns the stated launch, and
saves it (`storage/worker_handback_repository.py`) before acting on it. Its runtime
(`custom_agents/worker_handback_runtime.py`, not the model) then sends the task
out again, unchanged, on the shared queue for that agent type, keeping the
original reply route so the result reaches the original requester:

- A cancelled task, or a lead-delegated subtask that already finished, is not
  sent out again.
- An interrupted scheduled run is not rerun, and its occurrence receipt is
  closed as `superseded`, when the schedule already ran again as its own task,
  is paused or disabled, or has its next run due within
  `interrupted_run_skip_window_seconds` (default 15 minutes). A one-time
  schedule has no next run, so its run is always rerun.
- The task waits in the queue until a free worker takes it; the worker pool
  controller starts a worker if none is free. A winding-down worker stops
  asking for work, so it never takes it.
- An interrupted task carries a typed `redispatch_notice` in `MessageMeta`. The
  worker that accepts it turns the notice into a one-time instruction for the
  task's first turn: which actions the interrupted run already sent, and to
  check them before repeating anything.
- For a subtask the lead delegated itself, its record returns to "waiting in the
  queue" before the task is sent again, so it is not probed until a worker takes
  it. A claim recorded since (the new worker's, or one seen by a retried
  handback) is never undone.
- The worker that accepts a rerun takes over its occurrence receipt, fenced on
  the previous owner, so the schedule execution scope and completion follow the
  run. If the schedule ran again while the rerun was in flight, the worker
  closes the run as superseded instead of running it.
- Processing runs on receipt and on every lead scheduler pass, so a publish
  failure or a lead restart only delays the re-dispatch.
- After `agent.schedule_workers.max_consecutive_interruptions` (default 3)
  interruptions in a row, the runtime stops retrying
  (`custom_agents/worker_interruption_escalation.py`). Ordinary work is counted
  per task id and cancelled with the usual reply to its requester (a subtask the
  lead delegated itself fails, so its parent resumes). Scheduled work is counted
  per schedule since its last finished run, and the interrupted run is closed.
  The runtime then admits an `interruption_review_...` task to the lead with the
  evidence of each interruption. The lead investigates, tells the owner, and may
  pause the schedule with `pause_scheduled_job`. Reviews repeat every
  `max_consecutive_interruptions` further interruptions of the same streak.

Runs of one schedule never overlap across workers. When a schedule comes due
while an earlier run of it is unfinished on this agent, or on another worker
whose presence is still live, the new occurrence is recorded as coalesced into
that run instead of starting a second task. A crashed worker's leftover receipt
does not count, so it cannot block the schedule.

Known limits of the lease-loss handling:

- If a worker exits before the lead re-dispatches its interrupted scheduled run,
  and the schedule fires in that gap, the new fire no longer sees a live owner and
  runs. The rerun then notices the newer run when a worker accepts it and closes
  itself, but a rerun already accepted before that fire can briefly overlap it.
- Replies addressed to a worker's id after that worker exits (for example a
  subtask result for a task it failed at the wind-down deadline) are not
  delivered anywhere; the requester already received a failed result.
- The handback waits at most 10 seconds for the interrupted turn's tool calls.
  A call the process supervisor cannot end (an HTTP request, OpenShell sandbox
  creation) may still run after the handback; it is logged as
  `event=tool_work_outlived_turn`, and none of the stopped turn's remaining
  commands start. A process that moved itself into a new session or process
  group (`setsid`, daemonizing) is not ended at all, and is logged only while it
  keeps its command's output open (the call then counts as still running).

Abandoned memory-review claims become inactive review records after a grace period
and checks for live or saved work. InternalImprovementAgent reviews their metadata
in its maintenance runs and uses bounded archive/purge tools, which are its fixed
duties as a built-in system agent. Memory review jobs are made for one person, so
the review tools show and resolve only jobs made for the person the task works
for. Cleanup retains an audit
history and never treats expiry as proof of completion or a reason to replay work.

SQLite is the default local store. PostgreSQL supports shared deployments.
Repositories preserve state that must survive a process restart or remain
inspectable, including Tasks, runtime snapshots, schedules, Plans, Objectives,
conversations, memory, authorization records, gateway sessions, and execution
attempts. Agents still coordinate through NATS rather than polling one
another's tables.

A store whose writes read before they write takes turns between writers on
both backends. In SQLite every write starts with `BEGIN IMMEDIATE`. In
PostgreSQL the default READ COMMITTED isolation lets two transactions read the
same rows before either writes, so the access store and the knowledge store
take their own transaction-level advisory lock in `begin_write`
(`storage/postgres_connection.py`, one key per store, so unrelated stores never
wait for each other); other stores lock the rows they change (`SELECT ... FOR
UPDATE`). An advisory lock key covers the whole PostgreSQL database, so
instances or teams that share one database in different schemas also wait for
each other's writes to that store. Reads and writes a thread makes while it
holds an open write transaction of the access store (a grant plan, a whole
decision) join that transaction, so no second connection is opened while the
lock is held. Moving rows between tables uses `DELETE ... RETURNING` so exactly the
rows deleted are the rows kept elsewhere (a removed person's held records,
`storage/person_departure_repository.py`). Rationale: the 2026-10-17
concurrency audit found that on PostgreSQL an approved change could be claimed
twice, two edits to one person's model settings lost one, and holding a
person's records could delete a row written meanwhile without holding it.

An Objective change that a tool call or a person's command asked for is
reported as not saved when the write fails (`ObjectiveSaveFailed` in
`custom_agents/task_manager_objectives.py`), so the caller never gets back a
changed record the store does not hold. Steps nobody waits on (a task starting
or ending, a plan following its task, a work session recording progress) keep
their own records elsewhere and go on without the Objective's copy, logging
`event=objective_save_skipped` with the step. A schedule or heartbeat item
whose Objective could not record it stays, and the reply warns that pausing
the Objective will not reach it.
The final deletion status, completion timestamp and summary are saved together.
A failed completion therefore leaves the Objective deleting and retryable;
there is no later metadata write after the record becomes deleted, because
repeated deletion commands return immediately for a completed deletion.

Every Objective change runs inside one operation of the team lead's task
operation lane (`ObjectiveCoordinator.change_objective` in
`custom_agents/task_manager_objectives.py`), and the store applies it to the
stored row inside one write transaction (`ObjectiveRepository.change_objective`
in `storage/objective_repository.py`: `BEGIN IMMEDIATE` in SQLite, the row
locked with `SELECT ... FOR UPDATE` in PostgreSQL). It reads the row, applies
the change and writes the row back; a new Objective is only inserted, and an
insert never replaces a stored one. Nothing writes a whole copy read earlier.
Until 2026-10-17 copies kept across lane operations erased the work-session
policy's own event on every pause or resume, and a progress update or a
schedule linked by a parallel tool call. Until 2026-10-20 the store still
replaced the whole record from whatever copy a writer held: an older copy that
changed only the desired outcome put back an older title, and a task link
saved by one team lead process (an old one and its replacement share the
store) erased the success criterion another had just marked met. A change to a
deleted Objective finds no row and stays undone.

Two kinds of Objective change differ in what they check:

- **Agent edits** (`objectives(action="update_progress")` and
  `objectives(action="update_status")`) name the version the agent read
  (`expected_version`). The version (`objective_version` in
  `custom_messages/records/objectives.py`) is a digest of the fields an agent
  decides on: title, desired outcome, why, horizon, priority, completion
  policy, success criteria (without their timestamps), constraints, non-goals
  and whether the person must confirm. The store checks it in the write
  transaction and refuses a change from an older read with
  `changed_since_read`; the tool returns that as a failed result and the
  agent reads the Objective again. `get`, `list`, `create_objective` and
  every change return the current version.
  Progress text, focus and lifecycle status are outside the version: it does
  not reject two changes to the same such field. Each change updates only its
  supplied fields on the stored row, under current lifecycle rules. Agent
  status changes check a person's deletion inside that write transaction;
  a deletion that began after the tool read the record cannot be reopened.
- **Trusted bookkeeping** (a task linked when it arrives or as a subtask, the
  review when a linked task ends, a continuation task, plans following their
  tasks, recovery tasks, work-session events, linked schedules and heartbeat
  items, the link flags a lifecycle change records) merges its fields into
  the stored row and names no version, so it is never refused and never
  erases an edit. The version leaves out exactly these fields, the status and
  what is recorded with it (satisfaction, confirmation, deletion), owners and
  timestamps; otherwise every linked task change would refuse the team
  lead's next edit. Every record field is in one of the two lists
  (`OBJECTIVE_VERSION_FIELDS`, `OBJECTIVE_BOOKKEEPING_FIELDS`), which a test
  checks.

The version is computed, not stored, so the saved record and the team
transfer's Objective section are unchanged; it stays the same across restarts
and custody changes. A person's Runtime controls keep their own check, the
digest of the whole record the page showed (below). A static test keeps every
module but the coordinator, the store and the team import from writing
Objective records, and a lane refuses an operation submitted from inside one
of its own operations (`NestedTaskOperation`) instead of waiting for itself.

A lifecycle change (`custom_agents/objective_lifecycle.py`) is one such
operation for both a person's Runtime controls and the team lead's
`objectives(action="update_status")`: it saves the status, then turns the
bounded work policy and the managed schedules and heartbeat items off, or back
on after an earlier control, and records which links changed. Each caller
passes its own rules for switching schedules (the person's gateway-signed
permit, or the agent rule that leaves system-managed schedules to
`apply_change`); a schedule the agent rule leaves alone, or a switch that
fails, is reported instead of recorded as switched. Runtime controls check
ownership and the actions the current status offers in the same operation as
the change, and refuse other actions with a plain reply and no new status. A
record digest in the request is checked in that operation too. The Web page
sends the digest of the record it showed, so a change made after the person
looked is refused; a chat command takes the digest just before it sends, which
guards only against a change in that moment; a trusted stop (a departing
person's Objectives) sends none. A control whose status is already stored is
accepted as a retry: it records no new status or policy event and switches only
the links that did not switch before, so a pause or abandon whose schedule
failed can be repeated. The team lead cannot set `deleting` or `deleted`:
deletion is the person's control. A task that ends while its Objective is
paused or being deleted keeps that status. Objective changes from the host
command line were removed, because they wrote the record from another process
while the team lead ran.

The memory system has the five stores the README lists, which agents recall
from (conversation history, user memory, team memory, the memory graph and the
knowledge base), plus task history:

- Conversation history stores durable threads and compaction boundaries. A
  conversation and each of its turns belong to the person the task's signed
  context names, or, for a scheduled run, to the schedule's owner. A person id
  in the message fields alone never makes someone the owner. A new task
  continues an existing conversation only when it works for that
  conversation's owner, and work for no person continues only an ownerless one
  (`access_control/ownership.py`, `conversation_continuation`), because the
  earlier turns go into the task's prompt. Any other task that names the
  conversation is refused and logged (`conversation_owner_mismatch_refused`).
  So trusted code never hands work someone else's conversation: runs for no
  person start their own; a team schedule moved from a departed person, and
  each item of a moved heartbeat launcher, continue in a new conversation; a
  gateway refresh gives a system schedule the session conversation of the
  person it names, which also moves a schedule an older release handed over;
  and a heartbeat item whose conversation belongs to someone other than its
  run's person gets a new one before the run starts. A departing heartbeat
  launcher's item conversations change before its owner changes. If any item
  update fails, the launcher keeps its inactive owner and runs stay stopped;
  the next departure retry resets every item again before moving the launcher.
  This order also protects removal and restore after a partial write or restart.
  The owner decides
  who may read the conversation, and it leaves the team's records with them.
  Work without a verified person stays ownerless through restarts: the
  single-user owner assignment at gateway startup changes only gateway rows,
  and the manager never gives its conversations, archived tasks or schedules
  with no owner to anyone, because a missing owner means work for no person.
  Schedule loading treats an empty database owner as authoritative too: it
  clears stale personal identity, chat routing and conversation references
  from executable metadata without assigning an owner or rewriting the row.
- Task history and execution digests store progress, delegation, failures, and
  recovery decisions. A task record belongs to the person its task verifiably
  works for (`owner_person_id` in `custom_agents/task_records.py`), decided
  once when the task is admitted from its signed context or schedule run
  identity and kept in the runtime snapshot; work for no person has no owner.
  Subtasks and the plan step, recovery and Objective tasks the manager makes
  from a task inherit that task's owner. The archived task row, a person's
  task list and task controls, Objectives, solution variations and a
  person's departure all read this owner; a person id in the message fields
  is never used. Rationale: deciding at admission keeps the owner when the
  signed context later expires (after 7 days) or the runtime restarts, and one
  recorded owner keeps a task's active and archived views in agreement.
- Pinned team and user memory stores reviewed facts and preferences with
  provenance and validity periods. Provenance (source chat, session,
  conversation, task, creator and the fact's internal UUID) stays in storage:
  agent memory tools and memory reviews get a public view built field by field
  (`custom_agents/pinned_memory_runtime.py`, `public_pinned_memory_fact`: text,
  validity, tags, metadata, the importer key trusted imports use, timestamps,
  revision digest). The reserved `metadata.imported_from` record also stays in
  storage; tool and review views and context hydration keep ordinary skill
  metadata, including onboarding progress. The Settings
  memory controls get the same view without metadata (`pinned_memory_reply`).
  A Signal chat id is a phone number, so it never reaches a model or a reply.
  Several requests can change the same memory, and a model's change can arrive
  long after it read the fact (`storage/pinned_memory_repository.py`):
  - **A change names the version it read.** A fact's revision digest
    (`record_digest`) covers its bank, owner, number, internal UUID and last
    change time. The agent `memory` tool's replace and delete require it, and
    the Settings page sends it. The store compares it with the fact in the
    same write transaction as the change, so a change based on an older read
    is refused (`changed_since_read`) and changes nothing. Deleted numbers are
    given to new facts; because the digest includes the UUID, a delayed change
    never reaches the new fact that took the number. People's slash commands
    name facts by the number they see now. Facts in prompt context carry no
    digest (it would add 64 characters per fact to every model call), so
    agents list a bank before changing it.
  - **Undo reverses only the current state.** An event is undone only while
    the fact is still as that event left it: it still holds what a create or
    replace saved, or it is still gone after a delete or expiry, with nothing
    done to it since. Otherwise undo is refused (`changed_since_read`), so
    undoing an older change never restores an earlier copy over a later edit.
    Changes can still be undone one after another, latest first.
  - A write returns its fact snapshot and event id from the same transaction.
    Another request can change or reuse the number immediately after commit;
    the receipt still identifies the change that just happened. A repeated
    create with the same source key returns the existing fact without a new
    event.
  - **Writers take turns.** Every change takes the store's write lock before
    it reads (`BEGIN IMMEDIATE`, or a transaction advisory lock in PostgreSQL),
    so simultaneous creates get different numbers. Removing expired facts on a
    read takes the lock only when there is something to remove.
- The memory graph stores episodes, entities, claims, evidence, handoffs, and
  semantic retrieval data.
- The knowledge base (`knowledge_base/`, `storage/knowledge_repository.py`) stores
  pages agents and people write together: how-tos, decisions, lessons and
  references, in the team space or one person's own space, with every revision,
  notes and `[[links]]`, searched with each database's full-text index. Agents use
  it through `fn:knowledge` (`custom_tools/providers/knowledge.py`). Three rules
  are trusted code, not prompts: an agent working for a person only proposes team
  changes, which stay private to that person until reviewed (pending
  contributions); credentials and identity numbers are never stored, and contact
  details or text from the person's own memories are flagged for review
  (`knowledge_base/sensitive_content.py`). The service scans page names and tags
  before and after normalization, as well as page text, change descriptions
  and decision reasons, so metadata cannot bypass these rules. Published pages
  use the reviewed title to form a name unless the reviewer names a page
  explicitly; a slash in a title is ordinary text. The store enforces per-agent write
  limits inside its write transaction (`agent.knowledge.limits`), so no agent
  dominates the knowledge base or rewrites a page in a loop. Direct and proposed
  archives share one hourly budget, and revision fingerprints include the page
  type so agents can correct classification without changing the text. KnowledgeCuratorAgent
  (a built-in system agent started on demand) reviews each person's pending
  contributions in a run signed for that person and tidies team pages in a
  run for no person (system schedule kinds `knowledge_curation_person` and
  `knowledge_curation_team`; `custom_agents/knowledge_curation_runtime.py`
  skips a run with nothing to review). Its tools (`fn:knowledge_curation`) are
  in the `knowledge_review` tool set that the curator and people hold, never
  the team lead. The `knowledge_recall` memory step adds matching page titles
  to the team lead's turns. Exact duplicate active team pages, found from the
  existing content fingerprints, trigger cleanup even when nothing else is
  wrong. Frozen notes stay open until a later run can merge them after the
  freeze expires, or until the curator lifts the freeze (`unfreeze_knowledge_page`;
  a freeze always lasts at least a minute). Direct team reverts and merges of
  team pages are refused in agents' personal work, and team revert history
  records only the restored revision. Merging two pages
  (`KnowledgeService.merge`) writes the merged text as the target's next
  revision and archives the source in one transaction; the source's name
  becomes a redirect (`knowledge_redirects`), so reading, noting, editing and
  `[[links]]` by the old name reach the target and a new page never takes that
  name. Both histories get fixed text from trusted code, open notes move to
  the target, and pending contributions are pointed at it against its
  pre-merge revision, so their reviewer merges them again. Note and contribution
  insertion rechecks redirects under the same transaction lock, including
  writes prepared before the merge. Backlinks return each referring page once
  before applying the result limit. The team run's
  preparation sends administrators one Inbox notice a day (kind
  `knowledge_needs_attention`) when team pages froze in the last day or an
  agent type had many refused writes (`NOTICE_REFUSED_WRITES`), with page
  names and counts only. Freeze notices include events whose freeze has already
  expired or been lifted, and describe the current state. Preparation sends
  these notices even when no model run is needed. An after-action report review
  can save its lesson as a page (`saved_to_knowledge`,
  `custom_agents/after_action_report_knowledge.py`):
  a review of a person's work proposes it for the curator, a review of work
  for nobody publishes it. The knowledge transaction also stores a receipt
  keyed by the review, its verified person and an exact digest of the lesson
  fields. If review resolution fails, a retry after restart reuses that receipt
  without another contribution, revision or budget charge; changed lesson
  fields are refused. Receipts contain references, not lesson text, and are
  deleted with the person's reviews on departure. They are runtime control
  state and are not transferred, because pending reviews are not transferred.
  The team transfer `knowledge` section carries redirects from version 2.
  People use it from the Web Chat Knowledge page (see "Knowledge page" below).
  Live privacy scenarios (`tests/test_live_knowledge_privacy_scenarios.py`,
  opt-in with `RUN_LIVE_KNOWLEDGE_PRIVACY=1`) run real agents and the curator
  with the configured model and check that a person's planted private details
  never reach published team pages or another person's model prompt, answers
  or tool calls. They require completed reviews and successful scenario tool
  calls, so an idle model or unfinished review cannot count as a privacy pass.
  Their model-free check of published team content is
  `tests/knowledge_privacy_checks.py`. Rationale and the storage benchmark:
  architecture repository, memory and context architecture.

The change ledger (`storage/change_ledger.py`) records which of a person's
requests changed which record, in one order shared by every store that uses
it; personal knowledge pages are the first. A person can run several
separate requests at once, and two of them may change the same page. A
revision check stops only stale writes, so a request that read the newest
revision could still overwrite what another request had just changed. The
store therefore refuses a request's change to a page that a different
request changed after it started (`change_conflict`). The change is not made
and the request tells the person, who can repeat it in a new message.

- **Writers.** Who wrote comes from the verified context only: a person's
  request is a context the gateway signed for that person. Scheduled work,
  people's own edits on the Knowledge page and system upkeep are recorded,
  but never stopped by this rule nor counted against a request; the
  revision check still applies to them.
- **Creates and notes.** Creating a page and adding a note overwrite
  nothing, so they are recorded and never refused by this rule.
- **Closed requests.** A request that was stopped or has ended changes
  nothing (`request_closed`). This covers a worker still running after its
  request ended.
- **Request rows.** Each request's start position and state are recorded
  in the task snapshot transaction (`storage/runtime_state_repository.py`):
  admission opens it and the first task's terminal save closes it. Either
  both writes commit or neither does, including during recovery; no later
  callback can lose a lifecycle change. Saving a root's cancellation marker
  also closes its request in that transaction, because restart recovery drops
  cancelled tasks before saving another terminal snapshot. A request without a durable
  admission is refused rather than assigned a new start at its first write.
  The original gateway signature and team are checked again for this
  historical attribution, even after expiry; unverified metadata never
  opens or closes a request, and a failed identity check aborts the task save.
- **Storage.** The check and the ledger entry share the store's write
  transaction, after its own lock. PostgreSQL holds a lock on the request
  row through the write, so closure waits for an already checked change
  and later writes see the closed state. SQLite's `BEGIN IMMEDIATE` provides
  the same exclusion. The shared counter row is updated last, bounded by
  `lock_timeout` in PostgreSQL.
- **Retention.** Entries and closed request rows older than seven days are
  pruned when a request closes. They are deleted with a removed person's
  task records and never travel in a team transfer.
- **Refusal names.** The names are shared, in
  `custom_messages.enums.ChangeRefusal`. A stale revision is
  `changed_since_read`.
- **Operator switch.** `agent.request_conflict_checks: false` turns both
  refusals off for every agent; the revision checks stay on. Each agent logs
  the value at start (`event=request_conflict_checks`), and the Status page
  shows a note while it is off. Agents cannot stage it (it is an operator-only
  runtime setting). Changes made while it is off are recorded as unchecked
  (`ChangeWriter.checked`), so turning it on again counts only later changes.
  The team transfer's settings section is version 6 for this setting.

Before a model call, the runtime assembles context from the current request,
system and role instructions, task state, conversation history, relevant
memory, routing context, and bounded artifact references. A provider buffer may
retain inner-loop state, but durable continuity never depends on an opaque
provider session. Personal memory (a person's facts and hints to their earlier
threads) is added only for the person that the task's signed context or
scheduled-run identity names. A person id in the message fields alone never
selects whose memory loads, and work for no person gets none. The memory
review job for a turn is made for that same person. Before copying conversation
turns into a review job, the runtime checks their stored conversation owner
through `access_control.ownership`; a conversation owned by someone else or
without a recorded owner is refused and its turns remain unqueued. The working
folder that the prompt names is that person's folder too, the same one the file
tools use. Plan-step and recovery prompts hide gateway details, but their
working-folder selection verifies the original task metadata separately from
the sanitized prompt metadata.

Runtime snapshots and idempotent admission let processes recover queued work,
waiting subtasks, deferred messages, and recent in-flight Tasks. Outboxes record
ordered actions before external effects. Execution attempts and worker starts
use leases and fencing, so a stale holder cannot commit after another takes
over. A stopped or handed-back turn ends its running commands before the task
is archived or handed back. Saved runtime snapshots and deferred messages move
only from an agent
that counts as gone, in one transaction that deletes its row. A previous owner
that is still running finds its row gone at its next save, which is refused
(`RuntimeCustodyLost`) before anything is written; it then drops that work from
memory without replying and keeps running (`custom_agents.custody_loss`). A
deferred request leaves its row atomically with admission of its own task.
The reply choosing a delayed provider retry leaves atomically with insertion
of its retry schedule. Both use `storage.runtime_custody` to check ownership
inside the effect's transaction.
Restart keeps a delayed-retry task paused until its timer fires.
Other messages, including clarification replies, stay until their handler
completes: saving query history alone does not apply a resume or cancel
decision. Every task snapshot or history write by the dispatching asyncio task
checks the exact message in the locked deferred row
(`deferred_message_runtime.DeferredHandoff`). A recreated row holding newer
messages cannot authorize an old dispatch, and that dispatch cannot clear the
new inbox when it finishes. Child tasks and other threads never inherit this
handoff. A crash therefore keeps an unadmitted request or unfinished reply in
the deferred row; an admitted request is held by its task snapshot. Intermediate
reply handling can be replayed after restart. What is not covered: work
a previous owner does before its first save after the takeover (a model turn in
progress until it is stopped) and handling that saves nothing (such as a reply
about a task it no longer holds) may still happen on both agents. Repairs and
fallback paths are logged rather than hidden.

Task-scoped records (resume notes, pause records, tool-call overrides, blockers,
Plan and Objective links, outbox and mailbox records) have one owner:
`TASK_SCOPED_FIELDS` in `custom_agents/task_runtime_state.py` names the tasks
each entry belongs to. Removing a task forgets its entries through that table,
also when a task leaves without ending (a lease-loss handback), and restore
keeps a saved entry by the same rule, taking a task's entries only from the
snapshot whose task record it kept. Before 2026-10-17 removal cleared only some
of them: finished tasks' records stayed in every later snapshot, and a takeover
could attach one snapshot's leftover note to the same task restored from
another. Restore drops leftovers in older snapshots with one
`event=runtime_snapshot_orphans_dropped` warning per snapshot. The Objective
review after a task ends gets the Objective id read before the task is archived,
never by searching Objective records for the task id.

Transport contracts, workflow records, and snapshot codecs have separate owners.
Shared subsystem configuration lives in `runtime_settings/`; the gateway composes
those settings. Async task and context operations use serialized storage execution,
with detached records at the caller boundary. SQLite connections close at the end
of their transaction context, and PostgreSQL uses native SQL and connection owners.

Operator tool allow and block lists name exact built-in functions from the release
catalog. Both configuration formats validate all such lists at file load, including
unused agent types and defaults that an override replaces. The generic loader
selects only the list fields and reuses the shared setting models, retaining full
paths in errors without changing configuration values or presence. Checking before
override resolution prevents configuration errors from becoming delayed worker
startup failures. MCP tools follow their separate registration path and cannot be
named in these lists.

The topology owner establishes JetStream streams before consumers validate them.
The gateway (or a team lead started without an instance configuration) creates
or updates the team's streams when it connects; the manager, the startup agents
and every worker only check, once, that they exist with the expected settings
(`custom_transport.nats_topology`). The headless launcher starts all of them at
the same moment, so whenever the streams were missing or out of date (a new
team, an upgrade that adds or changes a stream, and with
`transport.storage: memory` every start of the container's own NATS server)
a manager whose check came first stopped, and every service stopped with it;
slow storage delays the gateway's start enough to make that order likely. The
launcher therefore runs the gateway's own stream setup, with the gateway's
configuration and environment, as its last step before starting any service
(`docker.launch_headless.prepare_message_streams`,
`event=nats_streams_prepared`). The gateway repeats it when it connects and
finds nothing to change. Nothing waits or polls: a participant that still finds
no streams (for example after they were removed from NATS while the runtime
ran) fails at once with "start the topology owner first", and a setup the
broker refuses stops the launch with `event=nats_streams_prepare_failed`.
This preparation owns the already-started NATS, Sealbox and OpenShell
services until the supervisor takes over. Loading the effective gateway
configuration also reads `team.env` overrides that the launcher's initial
configuration load has not seen. Invalid overrides therefore refuse startup
with the same event and stop those services. Interruption or an unexpected
failure also cleans them up before propagating; every stop is attempted even
if sandbox cleanup or another stop fails. Cleanup failures are logged as
`event=nats_streams_prepare_cleanup_failed` without replacing the original
preparation failure.
In-app restarts keep the streams they started with, because transport settings
are operator-owned and change only with a new launch.

Each agent runs one model turn at a time per execution lane
(`runtime_hosting.agent_execution.AgentExecutionLanes`): the main lane, plus,
on the team lead, one lane per parallel-thread request (see "Parallel threads"
above). A turn holds its lane across turn preparation, invocation, and
completion. Parent recovery waits for its lane's owner; queued tasks cannot
claim a lane during an active turn. Control and status messages remain
responsive. Because a model call holds its lane, every model call is
time-bounded:
`build_strands_model` wraps each provider stream with
`custom_agents.model_stream_watchdog`, which ends a call that sends no output
for `llm.stream_idle_timeout_seconds` or runs past
`llm.model_call_timeout_seconds`. The HTTP client timeout alone is not enough,
since proxy keep-alive pings keep an idle stream's bytes flowing. A stopped call
is a provider timeout: failover, or a failed task with a plain timeout message.
A main-lane task claims the task manager's main slot
(`current_in_progress_task_id`) by moving to IN_PROGRESS before its turn; a
parallel request moves to IN_PROGRESS in its own lane without taking that
slot. Every path that runs a turn (the queue, a turn resumed after a sign-in or
access decision, a resume with a directive) therefore ends a failed turn
through `custom_agents.turn_failure_runtime`, and so does the outbox's retry
of an interrupted batch when an action is refused for good
(`custom_agents.turn_action_refusal`). A turn whose final answer the runtime
held back returns a request naming its own task; the end-of-turn handling
(`task_message_runtime._keep_held_answer_state`) leaves the task in the state
its hold saved (waiting for delegated work, a question or a runtime plan;
queued to run again for an access workflow), and only a delegated subtask
makes the task wait there. As a safety net,
`event=execution_slot_orphaned` is logged and an IN_PROGRESS task with no turn
running is ended: the main slot's holder when the next task is chosen and in
the scheduler pass, and a parallel request's task whose lane nobody holds in
the scheduler pass. RETRYING keeps the slot on purpose while the turn-action
outbox waits to retry.
Busy or paused runtimes admit messages up to `agent.max_deferred_messages` (100 by
default); excess messages remain with the broker for redelivery. The active task
snapshot layout has changed without a migration. Finish or explicitly abandon
in-flight work before upgrading; see the [configuration operating notes](user_docs_source/configuration.md#active-runtime-state-and-admission).

The gateway presentation transcript and manager conversation history are
different records. The first reproduces what a user-facing channel was allowed
to display. The second supports reasoning context and task continuity.

### Queue draining, shutdown and next-turn notes

Each agent runs its queued work in one retained drain
(`custom_agents/pending_work_runtime.py`). Every wake-up (a delivery, a fired
schedule, a decided access request, work recovered at startup) goes through it,
so neither a message handler nor the scheduler loop waits for a model turn. A
wake-up that arrives during a pass, or while another holder has the execution
slot, is kept and answered with another pass. A failed pass is retried after
5 s, doubling to at most 5 minutes. Shutdown stops new work, then cancels and
waits for the drain, its timers and short sends (sync tools' sends included)
before the transport closes, so that background work cannot write task state
or publish after it. The final status write still marks this agent exiting
after delivery callbacks have settled. A turn in progress at shutdown is
cancelled; restart recovery queues its task again if
the agent restarts within `restart_executing_task_grace_seconds` (900 s by
default) and otherwise fails the task and tells the requester. A running task
that already saved a wait record (an access request, a setup run, or a timed
wait) returns to `WAITING` instead of being re-queued or failed, because its
pause was already durable and the pending decision or timer will resume it.

A turn reads the note left for its task's next turn (an access decision, a
delegation decision, a restart notice) and the requester's partial tool-call
limit when it starts. They are released when the turn's decision is recorded,
in the same save as its outbox batch (`TurnStartNotes` in
`custom_agents/task_runtime_state.py`); a result saved outside the outbox (a
budget pause, a work-session yield) releases them when the turn returns. A turn
that pauses for an approval keeps them until the resumed turn's decision is
recorded. A cancel, failover or failure before the decision is recorded keeps
them for the task's next turn. Rationale: a note removed at turn start was lost
when shutdown cancelled the turn, and a note kept after its decision makes a
later turn act on it again; a repeated delegation is not deduplicated across
turns. Details are in the runtime execution architecture document of the
ua-architecture repository ("Pending work and shutdown", "Context assembly").

Each model turn starts with an empty model conversation, so a later turn of a
task knows only the task's saved history. When a turn ends with its task still
open (it delegated, escalated, asked a question, sent a credential form, or
paused at its tool-call budget), trusted code saves what the turn did before
anything is sent: the tools it called with short input previews and their
results, and what it sent (`custom_agents/turn_work_notes.py`). A final answer
the runtime holds back after the turn decided (for example for an access
workflow's unfinished steps) leaves the task open too; its note, with the held
answer, is saved once the outbox returns. Every later
turn of the task shows this as "Work already done in this task", says the
task is continuing and labels its request accordingly. Rationale: without it a
resumed turn saw only the original request and did the work again; a scheduled
audit that escalated its findings re-ran itself after every reply from the team
lead.

Fresh invocations and live SDK interrupt resumes share the same decision
checks and work recording before dispatch. A resumed session records its own
model messages even when another task replaced the facade's current model.
Copied child history stays available as history, but does not count as the
parent's own work notes or waits.

As a backstop, one task may send something out and wait for it at most five
times (`MAX_WAITS_PER_TASK` in `custom_agents/task_wait_limit.py`): a
delegation, an escalation, a question or a credential form. A turn that would
start a sixth wait is refused before it sends anything, and the task fails with
a plain explanation; for a scheduled run the person also gets a chat message.
A worker's report to TeamLead (`worker_result`) is not a wait: it is sent as
its own task that gets no reply (`custom_agents/worker_result_reports.py`).
It retains its source task as parent without registering a pending subtask,
so the worker finishes immediately and the report cannot close the original
person's request ledger. Ordinary delegated work still answers its requester.
The limit is fixed in code because a setting would change the team transfer's
settings format.

### Timed waits (`wait` and `long_wait`)

Any agent task, including a scheduled job run, can pause itself for a fixed
number of whole minutes and continue in the same task when the timer ends.
The feature uses two catalog tools (`custom_tools/providers/timed_waits.py`,
pure rules in `custom_agents/timed_waits.py`, runtime in
`custom_agents/timed_wait_runtime.py`):

- `wait(minutes, reason)` is catalog tool `fn:wait` in the standard
  `agent_runtime` tool set at level `read`, so every role holds it without a
  grant. Wait budgets are tracked **per task** (each delegated subtask has its
  own budget, and child waits do not count against the parent task's budget):
  all waits in one task share a cumulative budget bounded by
  `agent.max_wait_minutes_without_approval` (default `20` minutes).
- `long_wait(minutes, reason)` is its own catalog tool `fn:long_wait` outside
  every standard tool set and starter profile at level `write`, bounded by
  `agent.max_wait_minutes_with_approval` (default `1440` minutes / 24 hours per
  task, hard ceiling `1440`). Agents reach it only through `find_tools` +
  `request_access` (or lasting `SubjectKind.SCHEDULE` access on a recurring
  job). Both limits are team-wide and `operator_only` so agents cannot raise
  their own wait budget.

Both tools pause the task with a local Strands interrupt (`timed_wait`, listed
in `task_steering_runtime._LOCAL_WAIT_KINDS` so nothing is sent to a
requester). Before `ProgressState.WAITING` is saved (the same order access
requests and `tool_setup_run_runtime.stage_run` use), trusted code writes the
budget charge (`timed_wait_started` in task history, keyed by
`access_runtime.step_tool_call_id`) and the `timed_wait` blocker record in
`TaskRuntimeState.human_interaction_blockers` together in **one atomic
runtime-state write** (`task_state_transitions.record_blocker_with_history`,
with full in-memory rollback on error), using `resume_at` UTC as the single
source of truth. A crash around pausing can therefore neither leave a budget
charge without its blocker nor leave a `WAITING` task without its wait record.
Moving the task to `WAITING` releases the worker's main slot so other work can
run while the timer ticks.

Once the charge, the record and `WAITING` have committed, the pause is flushed
to disk once (`task_steering_runtime._make_pause_durable`). Setup-run and
access-request pauses get the same flush; their records live in the same
database, so one flush covers them. SQLite stores commit
with `synchronous=NORMAL` in WAL mode, which survives a process crash but can
roll back the last commits on a power cut. Losing a pause that way would bring
the task back as an interrupted running turn, re-run from the start or failed
as stale after `restart_executing_task_grace_seconds`, although it was only
waiting. The flush (`RuntimeStateRepository.make_commits_durable`) fsyncs the
runtime store's WAL file (`sqlite_connection.sync_sqlite_commits_to_disk`),
which makes every commit already written to it durable without changing how
other writes commit; PostgreSQL commits are already durable when they return
(`synchronous_commit=on`, the default). It runs before the setup run's pages
open or anything is sent. A failed flush is logged
(`event=task_pause_flush_failed` with agent and task) and the pause stays: it
is saved, only as exposed to a power cut as any other write. The resume side
needs no flush: if a power cut rolls back a resume, the task is still
`WAITING` with its overdue record and recovery resumes it again.

Each `scheduled_runtime._scheduler_pass` runs `resume_due_timed_waits` (capping
its idle sleep to the next resume time and backing off overdue unresumable
records) through `custom_agents/paused_wait_resume.py` and
`custom_agents/task_state_transitions.py`:

- **Live paused turn**: when the paused turn is still in memory, the interrupt
  is answered with the elapsed time and current UTC timestamp (marking the
  record `answer_held` while it waits for a busy lane, without overwriting
  another pending answer). When the resumed turn consumes the blocker
  (`clear_answered_blocker_with_resume_note`), trusted code atomically removes
  the blocker and records a past-fact `resume_note(record, now=...)` via
  `TurnStartNotes.with_live_wait_directive` (replacing any earlier live-wait
  note in the same turn so repeated waits keep at most one stored note, and
  restoring the blocker unmarked if the save fails so the task stays
  recoverable). `release_turn_start_notes` releases that note when the turn
  records its decision; if the worker crashes after clearing the blocker or
  before recording a decision, restart recovery delivers the note so the next
  turn knows the wait already ended and never double-charges the budget.
- **Restart, power loss, or takeover**: `runtime_recovery.recover_runtime_after_restart`
  clears stale `answer_held` marks (for both same-id restarts and new-id
  takeovers), keeps not-yet-due waits `WAITING` until `resume_at`, and resumes
  overdue waits promptly via **one atomic write**
  (`task_state_transitions.resume_wait_from_note`, committing the past-fact
  resume note with real elapsed minutes and exact resume time, blocker removal,
  `timed_wait_ended` + state-change history, `ProgressState.ACCEPTED`, and
  front-of-queue enqueue together, with clean rollback on readiness or
  persistence failure). If a worker holding a `WAITING` timed wait dies and no
  worker of that type is running (such as a pool worker), TeamLead's
  `orphaned_work_takeover.take_over_orphaned_work` starts a replacement, which
  adopts the task transactionally via `agent_liveness` /
  `commit_task_runtime_recovery`, stays alive via `worker_holds_work`, and
  resumes it at `resume_at`. Once a wait has ended and the resumed turn is
  actively executing, normal executing-task restart recovery applies: if power
  is lost during that running turn and the worker comes back after
  `agent.restart_executing_task_grace_seconds` (900 s by default), recovery
  fails the task as stale and notifies the requester (operators can raise or
  unset `restart_executing_task_grace_seconds`).
- **Recurring schedules**: in a recurring scheduled run (verified
  scheduler-issued task context), waits that would reach or pass the schedule's
  next fire time are refused so the next occurrence is not skipped. After a
  long outage past both `resume_at` and `next_fire_at`, recovery resumes the
  waiting task first; when the scheduler claims the overdue schedule, an
  overlapping fire coalesces into the active resumed task (or starts one
  catch-up run if the resumed task already finished) and `next_fire_at`
  advances past now without burst-replaying missed occurrences.
- **Stuck-task checks & wind-down**: `custom_agents/task_wait_reasons.py`
  treats an active timer as `WaitReason.TIMED_WAIT` (with a 5-minute grace
  window past `resume_at`) and a held answer as `WaitReason.ANSWER_HELD`, while
  overdue unheld waits are reported as stuck. During lease-loss wind-down
  (`custom_agents/lease_loss_wind_down.py`), `_wait_for_resumable_tasks`
  fails any `WAITING` timed wait whose `resume_at` falls after the deadline (or
  within the final `WIND_DOWN_POLL_SECONDS` poll margin, since the next poll
  would come too late to resume it, with no held answer and not yet resumed)
  immediately on entry and on each poll
  (`timed_wait_runtime.fail_timed_wait_outlasting_deadline`, logging
  `event=worker_wind_down_timed_wait_outlasts_deadline`), stops pending
  delegated subtasks, clears its blocker and paused turn, and tells the
  requester with a dedicated early-shutdown message; it then resumes waits
  already due. A poll that runs at or after the deadline resumes nothing and
  fails the remaining waits with the deadline message. Waits due before the
  deadline still resume and finish on the winding-down worker, held answers are
  not failed early, and waits on people (`access_request`, `tool_setup_run`)
  keep the full timeout. If failing the task raises, it counts as failed only
  when the task is FAILED in memory or archived as FAILED; a task another agent
  took over (`custody_loss.custody_moved`) is left to that agent with no
  message and no subtask stop (`event=timed_wait_wind_down_custody_moved`). Stopping or cancelling a waiting task removes the
  blocker record and drops the paused turn so nothing resumes later.

Rationale for a paused Strands interrupt plus a saved blocker record:

- **Instead of `sleep` in shell or Python**: sleeping ties up the worker's
  execution slot and a live sandbox process for the whole wait, requires code
  execution access, disappears across a restart, and is invisible to status
  summaries and stuck-task checks.
- **Instead of creating a one-time schedule**: a one-time schedule starts a
  separate task that loses the paused turn's conversation and tool context as
  well as the original run's signed identity and access (including a scheduled
  job's `SubjectKind.SCHEDULE` grants), and for a recurring job a second run
  would collide with or be coalesced by the recurring schedule.

## Authorization and credentials

Every trust boundary keeps its own deterministic checks. These include gateway
authentication, owner and team scope, repository constraints, path and shell
policy, transport identity, broker policy, and workload validation. Tool
visibility, model prose, task assignment, or a self-reported role does not grant
authority.

Every file an instance keeps sits under one instance root, split by who may
touch it (`runtime_settings/instance_layout.py`): `control/` for team control
files and skills, `dbs/` for databases, `state/` for runtime records, and
`workspaces/` as the only area agents work in (`users/<person>`, `team`,
`agents`). Only the root is configurable; every other path is derived, so no
setting can place an agent-reachable folder over control or state files. One
process runs work for different people, so each tool call finds its folders
from the person its task works for (`custom_tools/workspace_scope.py`): that
person's folder plus `team/` and `agents/`, or only the shared folders for work
with no person. File tools, `notify_user` attachments, research files, Python
environments, and the code sandbox all use this one resolver. The gateway's
workspace browser (`assistant_gateway/application/workspace_browser.py`) opens
for every signed-in person, with roles from the real session: members see their
own folder and the shared `team/` folder, administrators also see `agents/`,
and nobody sees another person's folder. Readable files can be streamed without
the 5 MB preview cap through `/api/web-chat/workspace/download` (opened through
`access_control.safe_open` off the event loop), and agents can return
authenticated download and Workspace Files links with `workspace_file_link`
(`fn:files`, level `read`). Folders outside the instance reach agents only as data
folders, which administrators register in the access store
(`access_control/data_folders.py`, decision D16: `/access folders`,
`assistant_cli access folders`, the Access page, or an approved proposal).
Every process reads the current list when it uses a folder, so registering one
needs no restart, and the rule that a data folder may not hold or sit inside
the instance, its configuration or the broker's credentials (or overlap another
data folder, or look like a credential store) is checked at registration and
again at every use. `tool_policy.data_folders` is removed and refused by name:
a configuration file is read only at start, and keeping the list where
administrators decide access lets them change it while agents run. Agents read and
change control files only through typed services (settings, roster,
provisioning, reviewed skill installation). Team skills are the one readable
exception, because agents must read a skill's files and run its scripts; they
are never writable, and new or changed skills go through reviewed installation.
The required SkillSpector scan stays local and credential-free. Optional
`workspace.skill_installation.semantic_review` (`mode: "task_model"`) adds a
tool-free Strands assessment with the model of the running turn that staged
the skill: the person's own model when the turn uses one, else the turn's
model (`custom_agents.skill_semantic_review`). The review runs on that turn's
own event loop (`custom_agents.turn_registry.run_on_turn_loop`) as owned work
that the turn's stop cancels. Why: a sync tool's worker thread would otherwise
start a new event loop for each model call, while a provider client that keeps
pooled connections (the native Anthropic client) is bound to the loop that
opened them; on the turn's loop the review keeps the turn's exact model
object, provider settings and per-call key binding, with no second client and
no key handling of its own. A selected review fails closed: without a running
turn or a model, after a stop, and for every incomplete answer it writes an
`incomplete` report with one reason code (`AssessmentReason`); only
`mode: "off"` lets the local checks decide alone. Staging and apply check the
report with the same `validate_report`, bound to the review settings in force,
so a settings change invalidates a pending plan. The staging refusal names the
reason and who fixes it, and the staging log line
(`event=skill_semantic_review_refused` or `event=skill_semantic_review_finished`)
carries the change id, skill name, artifact digest, reason and model, never
file contents, provider error text or keys. Complete file coverage and both
reports bind to the installation plan. This is part of trusted installation
code, not another agent-writable installer.
Startup refuses an instance still in the old single-`workspace/` layout and
prints the move commands rather than moving files itself.

Web research tools save files under `research/<task folder>/<result folder>/`
in the task's workspace. Every task folder combines a readable prefix with a
digest of the full task id. Hashing all ids prevents a short, unchanged id
from matching another task's generated folder name. Each call adds a random
suffix to its result folder so repeated or parallel searches keep separate
files. New writes use these names; saved paths remain readable because
inspection checks the person's research root rather than rebuilding names.

Agents' code can create links in the folders it writes, and it runs at the
same time as trusted code, so a tool that checks a path and then opens it by
name can be sent elsewhere. Two real escapes worked this way: a planted
`research` link let `web_artifact_inspect` read control files and redirected
research writes into `control/`. Every agent file open therefore goes through
one library (`custom_tools/file_access.py`): it makes the path absolute against
the task's default folder, resolves links once to judge where the path really
points (`custom_tools/path_policy.py`: the task's folders, data folders, what
another person shared with the task's person, the read-only skill folders,
never control files, runtime records, another person's unshared folder or a
sensitive name), asks the access service for a folder
decision when authorization is on, and then opens that real location through
`access_control/safe_open.py`. `safe_open` walks from a trusted root one
component at a time with `O_NOFOLLOW`, refuses multiply linked regular files,
and creates files with `O_EXCL`, so a link planted beforehand or swapped
in after the check makes the open fail. A write that replaces a file writes a
new temporary file in the same folder and renames it over the old one, keeping
its mode and owner. If restoring the owner or group is denied, replacement
fails and leaves the original file and its metadata intact. An already-open
regular-file descriptor may have zero links after a concurrent atomic
replacement; it still reads the complete old file and is allowed to finish.
This exception applies only to opened read descriptors, never to pathname
checks for replacement. A person's parallel threads can write one file at the same
time, and the rename is atomic: readers see the old content or the new, never a
half-written file, the last writer to finish wins with its whole content, and a
write that fails part way leaves the file unchanged. Writes that only ever
create a file (`exclusive`: `file_move`, delivered file shares, installed
programs) still write the new file where it will stay: there is no old content
to mix with, a second writer is refused, and the decision journal records a
delivered share's or program's identity before writing it. The broker's staged
CLI files (`secure_tool_broker/task_files.py`) and the gateway workspace
browser use `safe_open` too. Sensitive names (env files such as `team.env`, SSH private
keys, `.pem` files, credential folders such as `.ssh`) come from one list,
`access_control/sensitive_paths.py`, used by the file tools, the shell tool's
path arguments, attachments in both directions and the workspace browser, so
no check refuses a name another one lets through. `notify_user` attachments
(from the person's folder, `team/`, `agents/`, a data folder, or something
shared with the person, when the agent-side decision allowed reading it) are
checked again by the gateway for the person and copied once, without following
links, into that person's
own folder (`users/<person>/scratch/sent/<id>/`, or `agents/scratch/sent/` for
work for no person), with the copy's SHA-256 recorded
(`assistant_gateway/attachments.py`). Files a person receives stay with that
person's files. Agents' code can write that folder, so every reader (chat
channels, the external adapter host, the Web Chat download) goes through one
reader, `StagedAttachmentReader`: it opens the copy with `safe_open`, requires a
one-link regular file of bounded size, and checks the digest. A link or changed
bytes swapped in after staging are refused (Web Chat answers "no longer
available"), so the file delivered is the file that was checked. The Photon
sidecar reads a path, so it gets a private 0600 copy under `state/` that is
removed after the call.

Published pages (how-tos, articles, apps and work reports from
`publish_single_page_site`) are deliverables too, so they are written into the
person's folder
(`users/<person>/sites/<site_id>/`) rather than `state/`. The tool also writes a
trusted record, `state/published_sites/<site_id>.json`, naming the page's
folder, the person it was made for, and the SHA-256 of each file
(`user_docs/published_sites.py`). The site host finds a page only through its
record and serves it only while the digests match, so agent code cannot change
what the Web Chat origin serves. Anyone with a page link can open it, which is
why site ids end with a random part; the `/docs/sites/` index lists only the
signed-in person's pages, and a page's chat works only in the page owner's
signed-in Web Chat session and sends each message as that person.

The `report` kind publishes the work report of a coder-critic-team run. Its
spec is the `stats.json` the skill's `cct.py stats` wrote, and the page keeps
the report's own design instead of the runtime theme, with no embedded chat.
That design lives once, in the canonical skill in `../ua-skills`
(`skills/coder-critic-team/references/report-design.md`), so every runtime
shows the same report. `custom_tools/work_report/` therefore holds
byte-identical copies of the skill's `scripts/render_report.py` and
`assets/report.css`, and the tool passes the stylesheet in explicitly.
`scripts/sync_work_report_renderer.py` copies them; with `--check` it fails on
a stale copy or a missing canonical skill. A test runs that check when
`../ua-skills` is checked out beside this repository and is skipped otherwise,
because CI checks out only this repository; another test checks the script's
own refusals without the sibling. The copied renderer validates every field it
reads, so the tool refuses malformed statistics (`invalid_report_stats`)
before writing anything; publishing, the record and updates are the same as
for the other kinds. The site host adds no Content-Security-Policy to
`/docs/sites/<site_id>/`, so the report's inline stylesheet applies; a CSP
added there later must allow inline styles (`style-src 'unsafe-inline'`) or the
report loses its design.

A real run's `stats.json` is about 170 KB, too large for a model to repeat as
a tool argument, so an agent passes `site_kind="report"` with the file's path
in `site_spec_path` instead of its text in `site_spec_json`; the text form
remains for small statistics, and the tool takes exactly one of the two. The
tool reads the file through `custom_tools.file_access`, so the task's folders,
the person from the signed context, the access service, link handling and a
2 MB cap (`REPORT_STATS_MAX_BYTES`) apply as for `file_read` and `notify_user`
attachments, and every refusal keeps the file tools' reason code
(`failure_stage` `read_spec_file`). The file's text then takes the same path
as `site_spec_json`, so both give the same page. `site_spec_path` is refused
for the other kinds before anything is read. To publish any page again in
place, the agent names it in the `update_site_id` parameter (its id or URL).
The spec's update keys still work for `site_spec_json`, and a parameter and a
spec key that name different pages are refused. A statistics file that carries
them is refused (`update_key_in_spec_file`): nobody sees what a 170 KB file
says, editing it would be undone by the next `cct.py stats` run, and a file in
a shared folder must not choose which of the person's pages is replaced.

The renderer draws a round's critiques and lead notes once per mention, a
review stage's findings once per review of that stage, a round's label once
per critique in that round and per finding addressed in it, and a lens-grid
cell once per round with its key, so statistics that repeated a mention could
multiply the page: a 1 MB file could ask for hundreds of MB of HTML. `cct.py`
gives each round its own key, names each critique and intervention in one
round, writes one review per stage and short round labels, so the tool
refuses statistics that repeat one, or whose critiques and findings would
repeat more than 64 Ki characters of round labels (`invalid_report_stats`),
before rendering. The renderer is a
checked copy, so this check lives in the tool. Any page larger than the site
host serves (`MAX_SITE_FILE_BYTES`, 16 MB) is refused (`page_too_large`)
before anything is written, so neither a new page nor the page being updated
is replaced by one the host would not serve.

Agents keep temporary files in `scratch/` of their task folder. When the
internal-improvement maintenance schedule fires, trusted code in the manager
deletes files there older than `tool_policy.scratch_retention_days` (21 by
default, 0 turns it off) from every person's and the agents' `scratch/`,
walking folders without following links, and gives InternalImprovementAgent
the counts (`custom_agents/scratch_retention.py`).

In the same step it deletes saved tool outputs written longer ago than
`tool_policy.output_retention_days` (90 by default, 0 turns it off;
`custom_agents/output_retention.py`). One period covers four kinds, all
copies of what a tool returned that the tool can produce again: oversized tool
results in `state/tool_results/` (a folder per result, `manifest.json`
deleted first), long tool output offloaded from conversations (each
`conversation_artifacts` record with its file in `dbs/conversation_artifacts/`,
the record first, then any older file no record names), research result
folders in `research/` of every person's folder and `agents/`, and execution
run and Rust build folders in `agents/execution/`. A tool result's age is the
UTC time its folder name starts with, else its manifest's `created_at`, else
its last change; a conversation artifact's is its record's `created_at`. In
`research/`, which people also use for their own folders, only folders named
with the complete generated name (`<stamp>_<labels>_<12 hex>`) are deleted,
aged by that stamp. A date prefix alone cannot identify a tool result; unmatched or
future-dated folders and loose files stay, and a task folder goes only when
the run emptied it.
Run and build folders are never deleted younger than two days (no run or
build lasts more than one), and a build folder only while the cleanup holds
its build lock, after checking the folder's age again under the lock (a build
may have finished meanwhile). The lock file is deleted after everything else,
so a build arriving meanwhile waits on it rather than writing into a folder
being emptied; a build that waited finds its lock file gone and starts over
in a new folder (`runtime_hosting/builds.py`). If an abandoned build has no
lock, a real pass creates one and leaves the now-recent folder for a later
pass; a dry run leaves it unchanged. No build is deleted without its lock.
Each kind runs on
its own, so one failure is logged (`event=output_retention_failed`) and
reported while the others still run, and the run's instructions carry the
items, files and bytes deleted per kind, which the run records. Both trusted
clean-ups run before the check that a maintenance worker is available, so a
worker that cannot start never skips them, and once per occurrence, because
the scheduler retries such an occurrence every 30 seconds. The manager keeps a
record of each saved-output run (`state/output_retention.json`: time, last
success, per kind items, files, bytes and failures), started at manager start;
from it the manager's status heartbeat reports a Status page warning
(`output_retention_overdue`) when no run succeeded for two days. Filesystem
permission errors and depth limits make a run incomplete and preserve its
previous success time; expected skips such as links and busy builds do not.
Tool-result manifest reads reject pipes before reading, so malformed outputs
cannot block the maintenance scheduler. The record
also keeps when retention became active (`active_since`): the first run with
a period above 0 when it was not active (a new installation or upgrade, or a
change from 0), after its administrator Inbox notice has been stored. If
notice storage fails, no activation is recorded and the next successful
attempt starts a full seven days. For 7 days after that every run is a dry run: the same walks
with `OldFilesRemoved.dry_run` set count the items, files and bytes they
would delete and delete nothing (conversation artifact records are counted,
not deleted). Administrators get one Inbox notice per grace period
(`AccessNoticeKind.SAVED_OUTPUT_RETENTION`, the first dry run's counts, the
date, the reason and their options), and the Status page shows a note
(`output_retention_grace_period`) with the latest counts until the first
deleting run. A restart keeps `active_since`; a period of 0, at a run or at
manager start, clears it, so turning retention on again starts a new grace
period. Shortening an active period applies at once. The clean-ups
exist only with the maintenance schedule: with its interval at 0 it is never
installed, which the manager logs at start (`event=retention_cleanup_off`). The manager
does this because the outputs sit in `state/`, `dbs/` and people's folders,
which the maintenance run cannot open; it is the side that writes all four.
Conversations (transcripts, task links, turn and context summaries) and
completed tasks are never deleted by it. The content-addressed execution
artifacts in `state/execution_artifacts/` are left alone: one stored object can
serve many owners' execution records, which are kept, and deleting one a
record still names breaks every later read of it. Deleting them needs a
retention period for those records and a record of which objects they name.

The maintenance run itself is system work for no person and cannot open
people's folders, which is why trusted code does the clean-ups. The run may use the shared `team/` and `agents/`
folders, sandboxed code there, the memory-review cleanup tools and model
lookup, and it may read and record only its own schedule
(`access_control/ownership.py`, `system_work_schedule_access`): people's
schedules are private and a change to a system schedule needs a person. So
trusted manager code checks every schedule before each run
(`custom_agents/stale_schedules.py`): it deletes the own schedules of people
removed from the team and tells owners and administrators about unused ones
through the Inbox, once per list; the run gets counts only. So that the run's
findings reach a person, the manager signs TeamArchitect's task for its
escalation for the owner stored on the maintenance schedule (the first user),
with the scheduler key; a person named in the escalation itself is ignored
(`custom_agents/task_context_runtime.py`, `sign_system_escalation`).

Every scheduled run takes its owner's standing and roles at the moment it runs
from the gateway's copy of the team's people in the access store
(`access_control/people_directory.py`, written by the gateway whenever a person
is added, changes role, is disabled, enabled or removed, and in full at each
start). Why a copy: the manager signs scheduled work but cannot read the
gateway's records; before, runs used roles saved on the schedule, so a demoted
administrator's schedules kept administrator roles and a disabled person's kept
running. A disabled or removed owner's schedules do not run. Roles are given
only when the owner is vouched for: a system-managed schedule, or a context the
gateway signed for that same person saved with the schedule. The gateway still
keeps where to reach each maintenance schedule's owner current: at each start,
and whenever the manager becomes available again, it sends a `refresh`, and the
manager replaces only the stored person, chat session and that session's
conversation under the trusted-runtime permit, keeping pause, enabled state,
cadence and next fire time (`custom_agents/schedule_context_refresh.py`). A refresh never creates a
schedule. Memory-review schedules are installed the
same way: once (`ensure`), then refreshed, so a gateway restart no longer
resets an operator's pause or cadence. The core-facts audit is one team
schedule; the personal-facts audit and stale-conversation review are one pair
per active person, owned by them and delivered to their own chat
(`assistant_gateway/application/person_maintenance.py`), because a run reviews
only its owner's memory and conversations
(`custom_agents/memory_review_runtime.py`).

What the runtime does with each kind of schedule it manages is listed once, in
the system schedule table (`custom_messages/system_schedules.py`), which the
gateway and the manager both read: whether a kind belongs to one person
(deleted when they leave) or to the team (moved to another administrator),
whether its runs work for no person, which agent type runs it on a worker
started on demand, its delivery mode, and whether it is internal maintenance
that never gets its own conversation. Adding a kind adds a row there, and a
hook in `custom_agents` when its runs need preparing, instead of a check in
every place. A kind that works for no person also needs a fire path that calls
`custom_agents.schedule_permits.sign_system_run`; the ordinary path still signs
for the schedule's owner. The table decides no-person permit issuance and
identity verification, but does not select the signing path.

Every callable operation has an access level (`read` < `write` < `full`) in one
tool catalog (`access_catalog/`, definitions in `ua_definitions/access`):
built-in functions, code tools, broker actions, `gh`/`gog` commands, web API
routes, confirmed MCP operations, and installed procedures. Unclassified
operations need `full`, and startup refuses a build whose tools lack a level.
Related functions that act on one kind of record are one tool with an `action`
argument (`memory` and `topic_tags`; `mcp_connections`, `hosted_mcp_servers`,
`installed_permissions` and `specialist_definitions` in `fn:capabilities`;
`objectives`, `objective_work_sessions` and `objective_work_profiles` in
`fn:objectives`): each action is its own operation
(`memory.delete`) with its own level, an unlisted action needs `full`, and the
tool checks which inputs each action takes (`custom_tools/action_inputs.py`).
A request then carries fewer tool definitions. Grants cover the whole tool
at one level, each call requires its action's catalog level, and a block can
still stop one action.
The broker and the runtime share the catalog package, which imports only
contracts, because the broker never imports agent code. The broker checks
every `gh`/`gog` command line with one unambiguous parser and runs exactly the
checked arguments; local files named by a command are copied through a private
folder and limited to the requesting person's folders.

Agent-run shell and Python commands execute in a Linux Landlock sandbox outside
OpenShell mode. Path checks on command text cannot contain code that builds
paths at run time, so the operating system limits each command. The launcher
is an enforcement point: for each command, `custom_agents/code_access.py` asks
the access service which folders the agent and its person may use (the task's
folders, data folders, what was shared with the person, and folders in the
agent's grants for this person's work) and grants each one
read-write where both may write, read-only where they may only read, or not at
all; the command also gets read-only skill folders, a private scratch home, and
read-only system files. Landlock rules only add access, so a folder with a
blocked folder below it is left out entirely and the result says so, rather
than exposing the blocked part. Control files, databases, secrets, instance
configuration, other people's folders, and other processes stay out of reach.
TCP connect and listen are open only when the agent and its person hold
internet access (`fn:internet`, operation `connect`, decision D14). It sits
with the web research tools in the `internet` tool set, which every role
holds as standard access, so code reaches the web by default and a block on
the set or on `fn:internet` (for an agent type, a role or the whole team)
closes it. Internet access is its own grant rather than a side effect of
`full` on a code tool because the two answer different questions: whether code
may run at all (and write which folders) is not whether it may talk to the
outside world, and tying the network to `full` made people grant far more
than they meant just so a package could download. Closing TCP needs Landlock
ABI 4 (Linux 6.7); on older kernels a command without internet access is
refused rather than run with the network open. Landlock does not cover UDP,
so internal services such as the local NATS server still require credentials
that sandboxed code cannot read. Writable folders get every right except making device files;
links may be made (Python environments need them) because trusted code never
follows them. `shell(parallel=true)` runs its commands in a thread pool, and
pool threads do not inherit context variables, so each command runs in a copy
of the calling thread's context; without it, parallel commands ran as if no
agent were present, with the network open and without the person's folder.
A command with no agent behind it is now refused (`event=code_refused_without_agent`)
instead of running with that open fallback: nothing would decide what it may
reach. Only code that embeds the tools on purpose (tests, scripts) may run
such commands, inside `custom_agents.code_access.embedded_commands()`, and
never in a process the supervisor started (`UA_PROCESS_RUN_ID` set,
`runtime_hosting/process_run.py`), where a missing agent is always a fault.
The commands agents run never get the `UA_PROCESS_RUN_*` variables: only the
agent process itself reads them.

Running a command outside the sandbox is its own catalog tool,
`code:unconfined`, so network access never implies host access:
`shell(..., unconfined=true)` and `python_env(..., unconfined=true)` run that
one command unconfined only when the agent and its person hold `full` on it,
after a person approved the agent's `request_access`, and each run is logged
(`event=code_unconfined_run`). Deterministic execution jobs on a profile that
runs on the controller host (`local` backend) need the same access, lasting
beyond one task, at activation and before every run
(`runtime_hosting/authorization.py` `require_host_execution`). With
authorization off, the task's folders, data folders and the network are open,
and only the operator's `security_layer.code_execution.sandbox: off` runs code
unconfined.

OpenShell mode runs code in OpenShell sandboxes instead
(`custom_tools/openshell_sandboxes.py`). OpenShell copies files in when a
sandbox is created rather than sharing a folder, so one shared sandbox would
hold every person's folder. Each person therefore gets their own sandbox,
created on first use with copies of only their folder, `team/` and `agents/`;
work for no person uses a shared one. The operator's OpenShell policy decides
the network and anything else there; folder grants and the network rule above
do not apply.

Managed Python environments live under `python_envs/` in the task's default
folder. Omitting `env_name` selects a name derived from the verified request
context ID, shared by that request's lead and helpers. Other requests and each
scheduled run get separate defaults, even in the same conversation. Explicit
names allow deliberate reuse across requests and schedules. Supplying a name,
including a default's returned name, keeps that environment until deleted.
Later calls that omit the name, including recreation, preserve that choice.
Trusted maintenance removes whole request-default environments after seven
days without a `python_env` call. It takes the same per-environment lock as
tool calls without waiting: busy environments are skipped until a later pass,
so an install or script cannot delay scheduling. Cleanup rechecks last use
while holding the lock before deleting anything. The locks live outside workspaces, derived from
`InstanceLayout.python_env_locks_dir`. File access still goes through
`file_access`, and cleanup uses the descriptor-based `safe_open` operations.
File reads open without blocking before checking the descriptor's file type,
so a planted named pipe is refused without waiting for a writer.
Tool calls waiting for a lock still respect their task's stop signal.
Keep lasting results outside default environments. The previous shared
`python_envs/default` is retained as an explicitly named environment.

Commands stop with their task. Strands runs the `shell` and `python_env` tools
in a worker thread, and cancelling a turn does not stop that thread, so a
command used to keep running after a person stopped its task, after a
lease-loss handback while another worker reran the task in the same folders,
and through shutdown. Each turn now gets a stop signal that Universal Agents
owns (`custom_tools/tool_stop.py`). The turn passes it to Strands as the
invocation's `cancel_signal` and to the tools through `invocation_state`.
Strands' own `agent.cancel_signal` cannot carry the stop: Strands clears it as
soon as the invocation ends, and a stopped turn ends before a tool thread looks.
A turn calls Strands only with the keywords `Agent.invoke_async` declares
(`custom_agents/sdk/strands/turn_tool_stop.py`). Strands treats any other
keyword as deprecated and then hands tools and hooks the turn's values one
level down. The turn's callback handler is therefore the Strands agent's own
handler for the length of each call, and each call gets a fresh copy of the
turn's `invocation_state`, so Strands' per-call bookkeeping (`request_state`
and its cycle ids) never carries from one call of the turn into the next.

A stop sets the signal before it cancels the turn. The process supervisor then
ends the running command's whole process group (SIGTERM, then SIGKILL a second
later) and starts none of the turn's remaining commands; a tool call that
starts after the stop does nothing. A command can leave processes running in
its group after it returns (`server &`), so each command's process group is
recorded, also when the command already exited (its leader is then a zombie
the supervisor has not collected yet). On a stop, wherever it lands (during
the model call or after it, while the turn applies its result or handles an
error), the groups that still have processes get SIGTERM, then SIGKILL a second later
(`event=tool_background_processes_ended`). Each check reads `/proc` once for
all groups, in a worker thread, so the agent's event loop keeps running. The
stat parser reads bytes: Linux process names need not be UTF-8, and truncating
a name can split a character. An unrelated process name must never abort
cleanup. A group is signalled only while its number still belongs to that command: the
number cannot be reused while any member lives, and a process holding it with
a different start time is a reuse and left alone. A turn that ends normally
leaves its background processes running, as before. A tool call keeps the task
it started for until it returns: the runner binds the task's work record around
the task's handling (`custom_tools.runtime_context.task_work`), and Strands
starts each tool call with a copy of that context, so a call that outlives its
turn never picks up the next task's person and folders.

The cancelled turn waits up to 10 seconds for its running tool calls to end,
then gives leftover processes one second after SIGTERM and up to one more
second to exit after SIGKILL (`custom_agents/sdk/strands/turn_tool_stop.py`), so the stop reply, the
cancellation record, the next queued task, the lease-loss handback and shutdown
all come after its commands ended. The stop path's own wait is that plus two
seconds, 14 seconds in all, within the gateway's 15-second control timeout. The
wait sits in the turn rather than in each stop path because the code that runs
the turn archives the task and frees the execution slot as soon as the turn
ends, whoever stopped it. Each turn retains one cleanup task, so overlapping
stops, a lease-loss handback and shutdown all join the same work without
restarting its grace period. Further cancellation cannot cut cleanup short;
the caller propagates it only after cleanup finishes. Both turn runners own
this cancellation handling outside their error handlers too, because writing
context or settling a failed resumed turn may still be in progress at a stop.
A process still present after SIGKILL is logged with its group and process ids
(`event=tool_process_groups_outlived_kill`); uninterruptible kernel work can
delay its exit. A tool call still running after the wait is logged
(`event=tool_work_outlived_turn`) and the stop goes ahead; it can only be work
the supervisor cannot end, such as an HTTP request or OpenShell sandbox
creation, or a process that moved itself into a new session or group and still
holds its command's output open. Such a process that closed its output is not
seen at all. In OpenShell mode the supervisor ends the local
`openshell sandbox exec` client; whether that ends the command inside the
sandbox has not yet been verified.

Who a task works for is signed, not claimed. The gateway signs a task context
(Ed25519) naming the person and their current team roles when it admits a
request; the manager's scheduler signs one for each scheduled run's owner
(`access_control/identity.py`), except runs of the runtime's own maintenance
schedule for InternalImprovementAgent, which it signs as system work for no
person (`custom_agents/task_context_runtime.py`). The context travels unchanged on every
delegated task, so a later hop cannot widen it. Private keys live only in the
gateway and manager processes; every checker holds the public keys.

Scheduled workers claim their own due schedules from the shared database, so
the claiming agent is not always in the manager process. An agent inside it
(the team lead, or a worker the manager started on demand) signs the run
itself. A worker started from team composition runs as its own process
without the scheduler key. Why not give every worker the key: a key in every
agent process would let any one of them sign for anyone.

Instead the manager signs one permit per schedule (`SchedulePermitV1`,
`custom_agents/schedule_permits.py`; owner's decision 2026-09-27). The team
lead's scheduler pass, in the process that holds the key, issues a permit for
each turned-on schedule whose owner is vouched for by the same rule as a
locally signed run (the schedule is runtime-managed, or the context saved
with it was signed by the gateway for that person) and is active, and a
permit for no person for the maintenance schedule of InternalImprovementAgent.
A permit lasts 30 days and is renewed in its last 7, and re-checked when the
schedule's owner changes; the pass is one query, at most every 30 seconds.
The permit is kept on the schedule row (`run_permit_json`), not in the
schedule, and needs no schedule permit to set, like the next run time. A
worker that claims the schedule puts the permit, with a fresh context id, the
conversation and the start time, in the run's `GatewayContext.schedule_run`
and starts the run without contacting the manager. Why one signature per
schedule: asking the manager for every run of every worker puts the manager
on the path of all scheduled work and does not scale.

A permit names no roles, so it cannot carry stale ones. Every check of a run
identity (`access_control/task_identity.py`, `resolve_task_identity`: the
access hook, the broker's gate and the schedule tools all use it) verifies
the permit, then checks live that the schedule still exists, is turned on and
still belongs to the permit's person, and reads that person's current
standing and roles from the gateway's copy of the team's people. These live
facts are cached for 30 seconds per schedule and permit (bounded), so a role
change, a disable or removal, or a deleted or turned-off schedule applies to
the run's next check within 30 seconds. A permit and a task context are
signed under different domains and name different record kinds, so neither
can pass as the other.

Only when a schedule has no usable permit yet (the manager has not looked at
a new schedule, or issued none for an unvouched owner) does the worker ask
the manager over NATS (`ScheduledRunContextRequestV1` on the Core NATS subject
`<prefix>.lead.run_context`, answered on `<prefix>.agent.<id>.run_context`),
showing its claim. The manager signs only when the schedule row's claim holder
and claim token match the request and the sender, takes the owner from the
row with the same rules as above, and answers with the signed context or a
refusal reason (`custom_agents/scheduled_run_contexts.py`). If the manager
refuses or does not answer within 20 seconds, the worker does not start the
run and releases the claim, so the schedule is retried later; a run without a
signed context or permit would have every tool call refused.

The secure tool broker checks every agent request before it runs anything
(`secure_tool_broker/access_gate.py`), in both authorization modes: the calling
process's own broker token (the supervisor derives one per process from the
broker's secret, so a separately started agent can act only as its own agent
type and only the gateway reaches sign-in and credential forms), the signed task
context or scheduled run identity (the same resolver as the agents' access
hook) and the person it names, the operation and level from the tool catalog,
and, for web requests, a web API tool (`http:*`) that covers the host; other
hosts are refused. With authorization enabled, the access service
(`access_control/decisions.py`) then decides with Cedar whether both the agent
and the person it works for hold that level through grants, which live in the
manager storage (`storage/access_repository.py`).

Every function tool call is decided the same way by one Strands
`BeforeToolCallEvent` hook that runs last (`custom_agents/access_runtime.py`),
so an earlier cancellation cannot use up a one-time grant. A one-time use
belongs to the call that took it. The hook gives each call a stable id
(`call_operation_id`: a hash of the agent id, the `tracking_id` Strands gives
the model step's message, and the tool use id), and the store records it with
the use in the same transaction as the guarded update (`access_grant_uses`,
`AccessRepository.consume`). This matters because a tool that waits for a
person inside itself (`apply_change`, `set_up_tools`, the access workflow and
proposal tools) pauses with a Strands interrupt, and Strands runs the call
again from its start when it resumes, this hook included. The resumed call
keeps its use and takes no second one. Before keeping that use, consumption
rechecks the grant's active status under the access store's write lock. A
revocation committed before consumption takes that lock refuses the resumed call. A
sibling call of the same step, a later call (also one whose model server
repeats the tool use id) and the fresh
call a task makes after a restart all find the grant used: a paused call lives
only in its process, so a restart never resumes it, and its use stays spent.
The use is still taken at the decision, before the call runs, because that
guarded update is what stops two sibling calls from both passing on one use.
A use is never given back, also when the call then fails. The broker gate,
folder decisions and code access decide each request once and take a use
without a call id. It skips calls the
broker decides, Strands' structured-output tool (the turn answer), and names the
agent has no tool for: nothing runs for those, and Strands answers "Unknown
tool", which the runtime guardrails extend with a hint when the name is a turn
action such as `delegate_task` (an access refusal there once made TeamLead
report delegation as broken). It verifies the signed task context in-process
and asks the access service. Roles hold standard access without grant rows
(`access_control/standard_grants.py`): the `agent_runtime` tool set for every
agent (its own work, including the access tools and the SymPy `calculator`),
`team_lead_runtime` for the team lead, `system_duties` and `sandboxed_code` for built-in system agents
(MemReviewAgent and InternalImprovementAgent, marked `access_role: system` in
their shipped definitions), which alone may work with no person, and
`internet` for every agent and person. Sandboxed code is a system duty because
building team CLIs and skills is InternalImprovementAgent's job; with no person
behind a task the sandbox reaches only `agents/` and `team/`. Members also hold
the `standard` set (everyday tools, never code or platform controls), so they
can authorize agents for their own work without an administrator deciding
routine requests; an administrator restricts a member with a block. With
authorization off the hook allows every catalog tool (trusted single-person
mode); the broker, sandbox and folder rules still apply.

The calculator is standard for every agent because it only computes
(`custom_tools/calculator.py`, level `read`): it replaces the
strands-agents-tools calculator, keeping its checks that stop an expression
from reaching Python code through SymPy's parser and checking the code the
parser generates as well (`custom_tools/calculator_parsing.py`). Tools run
inside agent processes, which must not start processes for them, so a long
calculation is stopped in-process: it runs in its own thread and is
interrupted between Python steps after 10 seconds
(`custom_tools/calculator_time_limit.py`). A single giant exact-number step
cannot be interrupted that way, so inputs that ask for one (huge exact powers,
factorials, precision) are refused before they run.

Authority is per person (decision D13). An agent grant carries
`for_person_id`, the person whose work it serves, and every validity check in
the access service (`valid_grants`, `holds`, `may_give`, `hand_down`, the
Cedar decision) takes the task's person, so an agent working for Alice has what
Alice authorized and nothing Bob authorized; a hand-down inherits its parent's
person. `None` means everyone's work and is reserved for standard grants,
administrators' grants given with `--everyone`, and system work for no person.
`AccessService.grant_refusal` lets a person give agents, for their own work,
anything they hold themselves (consent within their own access, not new
authority); agent grants for someone else's work need the authority to give it
and happen only when approving that person's request. `AccessRequests.may_decide`
gives a request for a person who holds the access to that person alone, and
sends access the person lacks, and system work, to whoever could give it
(administrators for team targets). Why per person: in a shared team the same
agent types work for everyone, so grants that served the whole team would let
one member's approval (or TeamLead's delegated authority from one member) act
in another member's tasks; the person side of the check alone could not stop
that, because both members may hold the same tool. The first user is an owner
and administrator but in normal use acts like any other user, escalating only
when a request needs it.

Access follows the work (owner's decision 2026-09-30). People only talk to
TeamLead, workers get work only from TeamLead, scheduled runs or system jobs,
and every tool call runs in a task with a verified identity, so workers never
act on their own account. An agent's access is its role's standard access,
administrators' team defaults (grants for everyone's work) and its current
task's access, plus the lasting access of whom it works for
(`AccessService.agent_grants`): TeamLead's lasting access for a person counts
in all TeamLead's work for that person, scheduled runs included, and a
scheduled job's run adds the schedule's access. A schedule is a grant holder
(`SubjectKind.SCHEDULE`, id `<team>/<schedule>`): the agent in one of a job's
runs is in it (`AgentPrincipal.schedule_id`, an extra parent entity in Cedar),
taken only from a scheduler-signed identity (`task_identity.job_schedule_id`).
A job run is a person's schedule that a worker type runs; its workers work for
the schedule and get nothing handed on. Schedules TeamLead runs and the
runtime's timers (heartbeat items, objective work sessions, after-action
reviews) work like the person's request. An after-action review works for the
person whose work the reports describe, taken from the original signed task
context or schedule permit when a report arrives, even after that context
expires or the source schedule ends. This verifies historical ownership and
grants no current access; the scheduler signs the review with current identity
and each tool call still needs access. Reports and report IDs are kept per
person, the review schedule is owned by that person, and the review tools see
only that person's reports
(`custom_agents/after_action_report_identity.py`). Built-in system agent types come from
the release definitions alone (`access_control.system_agents`), so every
access service agrees on them. Lasting
access for a person's work never goes to a worker
(`AccessService.worker_lasting_refusal`, checked by every grant path), and older
such grants simply stop counting, with no migration. A worker's missing access
is added to its task from what TeamLead may hand on without asking, inside the
decision itself (`AccessService.hand_on_for_task`, used by the function-tool
hook, folder decisions, code access and the broker gate), so there is no
`give_access` tool and no extra turn; its tool list shows those tools
(`hand_on_sources`). "For one task" means the person's request: task-bound
grants are bound to the signed context id every task of the request carries
(`AgentPrincipal.work_id`, `AccessRequestV1.work_id`, never an agent-supplied
task id), end when the request's first task ends (`access_runtime._clean_up_ended_task`)
and, as a backstop, when older than any context can live. Why one source: two
sources that override each other per tool need precedence rules (tool set
against tool against operation against folder subtree, narrowing against
widening, unnamed tools falling back), each an edge case; with one source there
is nothing to resolve. Access is always a level on a whole tool: grants and
requests naming one operation are refused (`AccessService.operation_refusal`),
because operation names are fragile (sending mail is both `gmail_send` and
`command:gmail.send`); blocks may still name one.

Agents' restrictions and revocations stay inside the request (owner's decision
2026-10-19). `AccessRequests.restrict` decides whether TeamLead may restrict
with the request and person of its task, and stores the block bound to both
(`lifetime: task`, `task_id` = the request's signed context id, and
`for_person_id`), so it counts only in that request, ends with it
(`end_task_grants`) and stays behind in a team transfer like other task
grants. `AccessRequests.revoke` ends only what the agent's type gave for its
current request and person (`AccessRequests.in_agent_reach`): a grant bound to
that exact request for the same person's work. Lasting grants and blocks bound
to no request are never in an agent's reach. Parts of the same entry bound to
another request stay. `GrantV1` lets a block name a person only when it is
bound to one request. Why: a person often has several requests open at once,
and they may share worker types, so a team-wide restriction or an entry-wide
revocation from one request changed the person's other requests, and the
lead's type could end access it handed down for another person. People's and
administrators' blocks (`AccessRequests.block`, approved proposals) name no
person and stay team-wide and immediate; TeamLead asks for a lasting one with
`propose_access_change`. Restrictions made before this rule stay team-wide,
and only an administrator removes them (`unblock`). Scheduled-worker setup
reconciles lasting grants separately after checking the schedule's owner. It
ends only grants the lead's type gave for that exact schedule and person when
the saved requirements no longer need them; a person's grants stay.

One entry per tool (`access_control/grant_entries.py`): an agent's access to one
tool for one person's work is one entry. A new grant that covers an existing
one replaces it in the same transaction, and what was handed on from the old
grant moves to the new one (`AccessRepository._replace_in`, a `grant_moved`
event), so replacing never cuts off a worker; this relaxes "grants are
immutable" for `parent_grant_id` only. A grant an existing one covers is not
stored. Grants neither covers stay side by side (lasting access plus a step-up
for one task). The plan runs after the store's write lock is taken
(`AccessRepository.store_planned`, `approve_pending`, `apply_together`), so of
two grants stored at once the second sees the first: before 2026-10-17 two
first calls of one tool in one request could both store a task grant, and a
tool grant stored with its tool set could stay as a separate entry that
removing the set left working. A person's decision stores its grants and its
outcome in one transaction, so a grant it replaces ends only if the outcome is
stored (see "Each request is decided once" below). Removing access removes the whole entry
(`AccessService.revoke_by_person`, `AccessRequests.revoke`, proposals'
removals); an agent's revocation removes the entry's grants for its current
request and person (see above). Why: people saw several independent grants for one tool, assumed the
broadest replaced the others, and removing one could leave another working.

Folders are access targets too (`access_control/folders.py`). A folder is named
by an id below a registered root, never by a host path, so grants survive a
move: `team/…` and `agents/…` (every role holds `write` on both as a standard
grant), `data/<name>/…` for registered data folders (these need grants),
and `users/<folder>` for a person's own folder. A person's folder is owned by
that person: the standard Cedar policy `std:task-person-folder` lets an agent
use, up to `write`, the folder of the person its task works for
(`context.person` comes from the signed task context). Only the owner may give
access to it or to a single file in it (`TargetKind.FILE`), through
`std:owner` and only to other people: a share (decision D15). Administrators
cannot open or share it, and agent grants on a person's folder are refused.
An agent working for the recipient uses what was shared with that person at
the shared level, for file tools and sandbox mounts, through per-decision
copies of the person's share grants (`AccessService.shared_with`); blocks on
the agent still apply. In Cedar a file is inside each folder
up to its root, so a grant or block on a folder covers everything below it.
`AccessService.decide_folder` decides each file use (agent side, then person
side), and `custom_agents/folder_access.py` keeps allowed answers for 10
seconds per folder, keyed by the access store version, so a crawl or a Python
environment does not ask for every file while every grant, revocation or block
still applies to the next file. `request_access`, `restrict_access`, `/access`
and `assistant_cli access grant|block --folder` accept folders, and a worker's
task gets a folder from TeamLead's access like a tool.

People share and send files through `assistant_gateway/file_sharing.py`
(`/share`, `/unshare`, `/shares`, `/send`, and the workspace browser's Share
and Send). Sending into another person's folder is a change request made by a
person (`AccessRequestV1.requested_by_person_id`, kind `file_delivery`) that
the recipient or an administrator decides. The file's SHA-256 is recorded when
the request is made, and at the decision the gateway copies exactly that
content, without following links, into `users/<recipient>/received/<sender>/`
(a move removes the original only while it still matches). Copying to the
shared `team/` folder needs no approval, and agents move files between folders
they may write with `file_move`. Why the digest: the sender's folder is
writable by agents' code, so without it the recipient could approve one file
and receive another.

Access has four settings: `authorization.enabled`, `cedar_binary_path`,
`starter_profile` and `presentation.mode`. Every check always applies; there
are no switches that turn individual checks off or into observation only, and
the Cedar policies ship with the release (`ua_definitions/access/cedar/`)
instead of being configurable. A configuration file therefore cannot weaken a
check. `starter_profile` is the first user's default for TeamLead's standing
access to their work, applied by the gateway at start until that person
chooses their own; every other person chooses theirs (`/access profile`, the
Access page, or `assistant_cli access starter-profile --by`), and it serves
only their work. Each choice is recorded with whether the person made it
(`access_profile_choices`), because "manual" leaves no grants to recognize and
a restart must not undo a person's decision.
The loader refuses the settings of the earlier permission system, the removed
`tool_policy` switches and `tool_policy.data_folders` by name
(`runtime_settings/governance.py`)
rather than ignoring them, and startup refuses the removed file-path
environment variables (`TOOL_RESTRICT_TO_WORKSPACE`, `TOOL_DENY_PATHS`,
`TOOL_DENIED_PATHS`), so an operator learns that they no longer do anything.

Agents ask for access with `request_access` (`access_control/requests.py`). A
worker's request is handed down by trusted code at once when the team lead
holds an automatic, delegable grant covering it; the team lead's model does
not decide. Otherwise the request is stored, the task pauses with a Strands
interrupt that waits in the agent's own process (it is never sent to the
requester as a question), and the gateway's access Inbox
(`assistant_gateway/access_inbox.py`) announces it once and lets a person who
could give the access decide. The gateway then sends `AccessRequestResolvedV1`
(ids only) to the agent, which reads the decision from the store and resumes
the interrupted call, or the task after a restart
(`custom_agents/access_request_runtime.py`). Notices for automatic hand-downs,
team skill changes, release changes, shares, received files and credentials to
choose are stored for people and never pushed to a chat. Each review card lists
every row to approve (`ChangeProposalV1.items`, `ReviewItemV1`); grant rows
carry "Keep for later tasks" (off: this task only) with a "How long" choice,
and TeamLead's own requests a box that lets it hand the access on to workers
without asking. Chat buttons, which have no checkboxes, offer the same choices
as separate buttons (`assistant_gateway/application/access_reviews.py`).

Each request is decided once (`AccessRequests.decide`). A person's decision
stores its grants and its outcome in one transaction
(`AccessRepository.decision_transaction`): it takes the access store's write
lock, checks that the request still waits, and everything the decision then
does on the store in that thread joins the transaction, so its authority
checks see the grants it stored a moment ago. Only the thread that opened the
transaction joins it: work handed to another thread, even with a copied
context (`asyncio.to_thread`), opens its own connection and sees only what was
committed. Other writers see none of the decision's grants until the outcome
is stored with them, and log lines about what the decision replaced are
written only after it commits (`AccessRepository.after_commit`). A second decision made at the same
moment (a double click, a chat button and the web card, two reviewers,
`assistant_cli access decide`), a withdrawal (the task ended, or its person
left), or another writer (a person giving access on the Access page, a
worker's request that trusted code may hand down) waits for the lock and then
works on what was committed: the second decision finds the request decided.
A decision that fails, or cannot get the lock, stores nothing, so there is
nothing to take back and no access in force for a request that still waits;
replacing narrower access (one entry per tool) happens in the same
transaction. When the database was busy or could not be reached, the person
is told so in plain words ("Nothing was changed; try again") and the failure
is logged as `event=access_decision_failed` with the request and the
reviewer; it first reads the request back, because a lost PostgreSQL commit
answer may hide an outcome that was stored. A denied or withdrawn request denies its hand-downs still
waiting for approval in the same transaction; only a granted outcome keeps
the hand-downs it approved in place.

Changes applied at the decision (proposals, file deliveries) also do work
outside the database: downloads, tool files, MCP records, a copied file. They
first claim the request (`AccessRepository.claim_decision`, a short-lived row
in `access_request_claims` with an owner and a time limit,
`DECISION_CLAIM_SECONDS`), do that work, and store their grants and outcome
together (`apply_together`, `finish_request`) only while the claim holds; any
other decision is refused while the claim is current ("Someone is deciding
this request right now"). The claim is renewed before and after each program
download, and a download stops after `DOWNLOAD_DEADLINE_SECONDS` measured from
connecting to its last byte (redirects, TLS and headers included; a timer
shuts a duplicate of the transport down, because the HTTP client detaches
its socket after headers and a socket timeout bounds one read only, and
the deadline is checked again after each host name lookup, which nothing can
interrupt, so a slow lookup overruns by its own length at most). So
a claim runs out only when a step stalls past its limit or the process ends.
The gateway first reconciles any recorded effects; then another decision may
take over. The stalled decision finds its claim lost at its next renewal or
when storing its outcome, and stores nothing. Cleanup
reads the outcome and claim under the access store's write lock, so a new
decision cannot take over between that check and removing local files. A
losing decision keeps programs another decision may use regardless of the
exception type, including a failed renewal that reports a database error.

Before doing external work, each applier stores a transient recovery record
in `access_decision_recoveries`: the expected decision and its effects list.
Before writing each file's bytes, it records the relative path, file identity,
expected size and content digest. Tool definitions stay in a hidden staging
file until complete, then are published without replacing an existing file.
MCP activation rechecks the claim under the cleanup lock after journaling,
so a paused approval cannot activate a server after recovery releases it.
A confirmed rollback removes only files still matching that ownership record;
a replacement or edited file is kept and logged. Failed cleanup retains the
record for another pass. A lost
PostgreSQL commit answer may hide a committed outcome, so a failed readback
is an unknown result and never authorizes cleanup. The person is told to
check the Inbox when the store returns, rather than told nothing changed.
The files, claim and recovery record stay. After the claim period, Inbox
maintenance rereads the latest effects, outcome and claim under the store
lock, even after a gateway restart. Claim renewal also postpones recovery,
so an old maintenance scan cannot clean up a live download. Committed work stays, an
uncommitted delivery is removed, an uncommitted proposal is undone, and a
committed move finishes removing its unchanged original. Delivery notices
use a request-derived id so recovery cannot store duplicate notices.
Unresolved recovery records prevent another decision from taking over and
prevent an access transfer export until the gateway has reconciled them.
They never travel in a transfer. The journal makes cleanup retryable across
database failures; filesystem changes are still separate from the database
transaction.

A grant that carries the approval id of a request that was not granted is
never kept in force: none can be written now, but an older version stored a
decision's grants before its outcome and could leave them behind when it
stopped in between. The gateway's Inbox pass ends such grants
(`end_grants_without_granted_outcome`, found by the indexed
`access_grants.approval_id` column), a decision ends those carrying its own
request's id before it writes anything (so a decision made before the first
Inbox pass cannot make one permanent), and the team transfer leaves them
behind.
Existing stores get the `approval_id` column added and filled from each
grant's record at their first open, in one transaction.

Rationale (2026-10-17 concurrency audit and its two reviews): grants and the
outcome were separate transactions, so a lost race revoked the winner's
grants and access in force before the request, a failed approval left access
in force that a later Deny did not remove, and between the grants and the
outcome other writers already relied on an undecided grant (a person's own
grant was answered "already covered", a worker's request was handed down
from it) and lost that when the decision failed. A first fix with claims,
undo and postponed replacements still left that window; one transaction
removes it at the root. It became possible once every read a decision makes
goes through the store's joined transaction, and the evaluator (Cedar) only
computes over the data it is given and never waits for the store while
holding its own lock, so holding the store's lock across a decision cannot
deadlock; a decision holds it for the time of a few evaluations. The claim is
a separate transient table rather than a new request status, so readers of
waiting requests are unchanged and the team transfer, which never carries
access requests, is unaffected; the approval id column is filled from each
grant's record (`GrantV1.approval_id`), which is how grants travel, so the
transfer format does not change either.

When nobody can hand the access on, or a service is missing from the tool
catalog (or an existing proposal-written tool needs updated hosts, routes,
injections, or a team gate credential, or is no longer needed), TeamLead
proposes the whole change with `propose_access_change`
(`custom_tools/providers/access_proposals.py`, catalog `fn:access_proposals`):
typed items for new web API or command-line tools, changes to existing
proposal-written web API tools (`tool_changes`, `ProposedHttpToolChangeV1`),
removals of existing proposal-written web API or command-line tools
(`tool_removals`, `ProposedToolRemovalV1`), grants for agent types,
restrictions, data folders, account or team gate links (`link_purpose`) and
revocations (`AccessProposalV1`), never code or policy text.
`access_control/proposals.py` (`ProposalCompiler`) checks every item against
the catalog as it would be with the new, changed, and removed tools and writes
the review rows in trusted code's words, flagging items that widen access.
`proposal_digest` omits empty `tool_removals` so pre-upgrade pending proposals
keep their exact digests. For
`tool_changes`, `with_tool_change_baselines` pins the current file's SHA-256
(`load_changeable_tool_file` refuses built-in tools, operator hand-written
files, and files carrying operator-only settings `ProposedHttpToolV1` cannot
express), and `access_control/tool_change_diffs.py` describes every field
difference under the `tool_change` review section (**Tool changes** in the
Inbox), flags `credential_to_new_host` (**Credentials to new host**) when a new
host would receive active linked credentials, flags `block_widened` (**Block
widens to whole tool**) when removing or renaming a route widens an active
one-operation block to the whole tool, flags `block_moved` (**Blocked route
changes**) when changing a blocked route's method or path moves an active block
off the request it was written for, and names any account or gate links that
must be linked again. For `tool_removals`, `access_control/tool_removals.py`
pins the current `proposed-*.yaml` SHA-256 (`with_tool_removal_baselines`):
`load_removable_tool_file` accepts only proposal-written `http:*` and `cli:*`
files (refusing built-in tools, operator hand-written files, `mcp:*` servers,
unknown tools, and unsafe/symlinked files with
`event=proposal_tool_removal_refused`), `check_tool_removal_conflicts` refuses
duplicate removals or same-proposal add/change/grant/block/link conflicts on
the same tool, and `tool_removal_rows` renders each removal under the
`tool_removal` review section (**Tool removals** in the Inbox) with the tool
summary (noting explicitly for `cli:*` that workspace files under
`team/tools/<name>/` are not deleted) plus explicit impact rows for every
active grant, active whole-tool or `tool_id#...` operation block, and active
account or gate link that approval will revoke, enforcing the 80-row card cap
without silent truncation. In `assistant_gateway/access_inbox.py`, non-admin
viewers see only their own and team-wide detail rows under `tool_removal`
(`_tool_removal_row_visible`), preventing disclosure of other people's grants,
blocks, or personal links. All web API tool `hosts` (in `ToolDefinitionV1`,
`ProposedHttpToolV1`, and `ProposedHttpToolChangeV1`) are normalized and
validated by `custom_messages/contracts/access_v2.py::validate_host_name`:
exact ASCII names up to 253 characters, single trailing dot removed, with
dot-separated labels of 1 to 63 ASCII characters that start and end with an
ASCII letter or digit and allow `-` and `_` only inside labels (refusing
non-ASCII hosts with a punycode suggestion and refusing labels starting or
ending with `-` or `_`). With authorization off, `apply_by_agreement` returns
the same diff rows for `tool_changes` and impact rows for `tool_removals` on
`confirmed=false` for the person to read, and on `confirmed=true` validates any
MCP servers upfront, verifies baselines, stages removed files with
`remove_proposed_tool_file` (claim-unique `.removed-<token>.tmp`), applies
`data_folders` and tool-removal DB cleanup atomically through
`AccessRepository.apply_together`, discards staging files after commit, and
rolls back written/replaced/staged files, downloaded programs, and MCP servers
in isolated steps on error; the owner chose not to make the agent confirm what
it saw a second time. Both replacements and removals still refuse if the
file changed between reading its baseline and acting on it. The
proposal is one change request on a platform tool at `full`, so an
administrator decides it and the Inbox, chat buttons, workflow linking,
withdrawal and resume work as for any change.

Some changes are applied by the gateway at the decision itself rather than
later by the agent that asked: approved proposals (`ProposalApplier`) and file
deliveries (`GatewayFileSharing`), registered as `AccessRequests.appliers`
(a `ChangeApplier` port, like `RequestWatcher`, so `access_control` never
imports gateway code); deciding such a request without its applier, for
example from `assistant_cli access decide`, is refused. Why at the decision:
only the gateway holds the reviewer's verified roles at that moment, so it can
check each item against the reviewer's own authority, and nobody would be
waiting to apply a file a person sent. The proposal applier re-reads the stored
plan, compares its digest with the one reviewed, pre-checks revocation
authority for any `tool_removals` (grants via `service.may_revoke` against the
pre-removal catalog; blocks via `requests.may_unblock`), re-verifies every
`tool_changes` and `tool_removals` file against its pinned SHA-256, writes any
new tool file, atomically replaces changed `proposed-*.yaml` files, and stages
removed `proposed-*.yaml` files in `control/access/tools/` by atomic rename to
claim-unique `.removed-<token>.tmp` siblings without following symlinks
(`access_catalog/instance_tools.py`, `write_instance_tool` /
`replace_instance_tool` / `remove_proposed_tool_file` and
`safe_open.move_file`), journaling replacements via `ReplacedFile` and removals
via `RemovedFile` in `access_control/decision_effects.py` (published inside
`decision_effect_transaction`; pre-upgrade `access_decision_recoveries` rows
upgrade in place on open with `removed_tool_files: []`), reloads the catalog,
and stores grants, blocks, data folders, explicit revocations, atomic cleanup
of all active/pending grants, whole-tool and `tool_id#...` operation blocks,
active account/gate links (`reason="tool_removed"`), `access_tool_setup_states`,
and `access_account_sharing` rows for removed tools (re-checking revocation
authority and post-review impact locking under the database write lock so new
grants or links added after review refuse the removal), and the request outcome
in one transaction (`AccessRepository.apply_together`) under the decision's
claim, then discards the staging files (`RemovedFile.discard_staging`). If
anything fails, including a busy database (cleaned up via
`decision_cleanup_transaction(..., require_record=True, skip_live_claim=False)`),
or during crash recovery (`ProposalApplier.recover`), the new tool files,
replaced files (restored to their recorded bytes unless modified externally),
removed files (`RemovedFile.restore` via `safe_open.restore_staged_file`,
verifying inode and SHA-256 without overwriting an externally recreated file,
logging `access_decision_artifact_changed`), downloaded programs and MCP
servers it wrote are taken back, so nothing is half applied. Because the
claim is held from before the first file is written and renewed around each
download, a second approval of the same proposal is refused while the first
works; if the first stalls past its limit and the second takes over, the first
keeps the programs the second may rely on (see "Each request is decided once").
A tool with no grants gives nobody anything, which is why writing its file
first is safe. Afterwards the gateway opens the broker's account or gate link
form for the approver, tracks each opened form in memory by `request_id`
scoped strictly to that approver (`assistant_gateway/proposal_follow_ups.py`,
`ProposalFollowUpTracker`), watches it with the tool setup watcher
(`GatewayToolSetups.after_proposal_links`, which reports each form's ending via
`on_form_ended`), and holds the decision message to
the waiting task until every form ended; the resumed `propose_access_change`
then reports which links exist. While any form is open and unexpired,
`GatewayAccessInbox.review_view` returns only those active `follow_up_links`
for the approving person (never for other viewers) so reloading mid-flow keeps
the button, and replaces each finished form with plain-language
`follow_up_outcomes` text so Web Chat and Settings Inbox automatically dismiss
completed credential buttons. When a form passes `expires_at_utc` before the
broker watch reports an ending, `ProposalFollowUpTracker` hides the link from
`follow_up_links` and returns `follow_up_settling: true` with
`follow_up_settling_until_utc` (`expires_at_utc + WATCH_GRACE + SETTLING_BACKUP_BUFFER`,
sharing `broker_session_watch.WATCH_GRACE` (60 s) plus a 15 s backup buffer covering
`watch_broker_session`'s 2 s default poll interval and
`HttpSecureBroker.get_account_link_status`'s 10 s read timeout so the final poll
finishes before the tracker's backup expiry runs). Rationale: a submission claimed just before expiry may still finish while
the broker watch is still checking, so both pages show "Checking whether the
credential form finished…" and keep polling until `on_form_ended` records the
real outcome; only if the backup deadline passes without a watch report does the
tracker record the plain expiry line and log a warning. Also, the waiting task
previously resumed before the link existed and called a tool still refused for a
missing account, and finished broker links otherwise stayed visible on decided
cards. The hold and follow-up tracker live in gateway memory; after a restart
the Inbox loop sends the message and the tool reports the links as they are.

People hold one team role each (`owner`, `admin` or `member`) in the gateway's
membership records, read again at every decision, so a role change applies at
the next one. An owner is also an administrator everywhere roles are checked;
only owners change who is an owner, and the store refuses a change that would
leave the team without an owner or an administrator. These rules, and the
gateway's checks for adding, listing, inviting, disabling and removing people,
live in one place (`access_control/people.py`); the instance's user is created
as the first owner. Disabling a person is reversible: they keep their
membership, folder, memory, conversations, grants and linked accounts, and
their work ends: the manager cancels their running and queued task trees,
stops their objectives and deletes their schedules, and the gateway withdraws
access requests waiting on them. Removing a person (`/user remove`) marks their
membership removed (the row stays for history) and also deletes at once their
task records, objectives, chat sessions, sign-ins, grants for their work and
grants they gave, personal account links with their stored credentials,
their GitHub, Google and X sign-ins and the broker's credentials folder for
them, requests, notices and sandbox; their folder, personal memory, own knowledge pages and conversations
are held out of every agent's reach for `gateway.users.removed_data_retention_days`
(the folder under `state/held_people/`, the rows in `person_held_rows`, and
the files of their conversations' offloaded long tool output in place in
`dbs/conversation_artifacts/`) and then purged by a maintenance run, or by the
gateway when it removes them again after an expired hold, unless
`/user restore` (or adding them back the usual way while held) brings them
back. Both purges, and the immediate deletion of rows held after a purge
(work that finished late), delete those files before the held rows that name
them (`access_control/held_person_folders.py`, `purge_held_artifact_files`). The gateway does its part after the
identity change commits (`assistant_gateway/application/person_lifecycle.py`,
`assistant_gateway/person_departure.py`) and sends the manager a typed
`PersonStandingCommandV1`, which only a gateway-signed administrator context
can send; the manager acts on the standing in the people copy
(`custom_agents/person_departure_runtime.py`) and runs the same idempotent step
for every disabled or removed person at start and before each maintenance run.
Database cleanup resolves PostgreSQL tables and columns through the connection's
schema search path, just as its deletion and restoration queries do. Tables in
unrelated schemas therefore cannot change which records it finds or restores.
The runtime's own team schedules never leave with a person: they move to
another active administrator (`access_control.people.team_work_owner`). Their
per-person system schedules (memory review, objective work sessions, recovery
checkpoints, retries, after-action reviews) are deleted with them instead. Only a person who is active and holds an active
membership in the gateway's team resolves at any entry point (chat channels,
Web Chat, invites), and the gateway copies each change to the access store for
the scheduler (`assistant_gateway/people_directory_sync.py`). People block an
agent type, an agent, a person, a role or the whole team (the last three owners and administrators only) from a tool set, a
tool, one operation or a folder with a block grant (`AccessRequests.block`,
Cedar `tpl:block`), which wins over every grant, standard ones included, from
the next decision and is recorded in the access event log, so an administrator
can stop access at once; `/access block team internet` turns internet access
off. A block naming an operation the catalog no longer has (an update renamed
or merged it) blocks its whole tool (`access_control.stale_blocks`, applied in
`AccessService._evaluate`), and the gateway tells administrators about each
one at start — and `ProposalApplier` immediately after applying a proposed web
API tool change — so a rename never lifts a block. Standard catalog functions are
withdrawn from Strands' startup registry as well as its dynamic registry;
unblocking restores them before the next model call. A person who may remove
the stale block can narrow it with `/access block ... --replace <block id>`:
the service checks the same subject and tool, keeps the expiry, and the store
inserts the replacement and revokes the old block in one guarded transaction.
Removal authority applies even while the old block stops the administrator's
own access. The team transfer converts the names its release renamed
(`team_transfer.access.RENAMED_OPERATIONS`) in both supported access formats
during review and application: version 3 exports existed before the action
tool merges, so a schema conversion alone would miss their old names. It reviews stale blocks against
accepted team-tool and active MCP definitions before writing the destination.
The `/access` chat command (`assistant_gateway/access_commands.py`) and
`assistant_cli access` share the same helpers (`access_control/operator_commands.py`)
and act within the person's own authority. The Web Chat **Access** page
(`assistant_gateway/access_map.py`, `onboarding_web/assets/access_map.mjs`) is
the access map: by agent type (TeamLead's standing access for the signed-in
person's work, then per type, and per scheduled job holding access, the
standard access by role, one row per tool entry grouped by whose work it
serves with its chain from `AccessService.chain`, and blocks; members see
their own work and everyone's, administrators all of it; a worker's lasting
access that no longer counts is not listed), by
person (members see only their own), by tool (operation levels and account
links, never credential keys), and files (shares by and with the person, and
data folders), each paged at 20 on the server. Its buttons call
`revoke_by_person`, `AccessRequests.block` and `unblock`, and the starter
profile, share and data folder services, as the signed-in person; the gateway
only chooses which buttons to show, and each action is decided again when it
runs. It is built by the access Inbox on the same access service, so the
gateway keeps one Cedar evaluator for people.

Platform changes (runtime settings, restarts, new specialists,
team skills, hosted MCP servers, managed execution services,
typing into SSH sessions and changes to schedules the runtime manages) are
staged as exact, digest-checked plans and applied with one tool,
`apply_change` (`access_control/changes.py`, `custom_agents/change_approvals.py`).
Agents never hold `full` access to platform tools (a standard Cedar guardrail),
so with authorization on a person approves the exact plan in the Inbox; the
resumed call then claims the approval once and applies the plan in the agent's
process. With authorization off the person's conversational agreement applies
it. One narrow class applies at once instead: a settings plan that only
switches an agent type's model (provider, model, reasoning, context window
and input settings; `custom_agents/model_choice.py`) is the `model_choice` change on
`fn:model_choice`, a tool only administrators hold (Cedar
`guard:admin-only-tools`), so it applies when TeamLead holds it for an
administrator's work (the Trusted profile gives it) and that administrator
gets a notice. The owner asked for it because model switches are frequent,
bounded and easy to undo, while everything else keeps the review. Staging a
model-affecting plan already tries each target model once
(`RuntimeLLMOverrideApplier.prepare_candidates` and `test_candidates`, owner's
decision 2026-10-10: try once, then ask), including instance-baseline `llm.*`
changes with the baseline's own endpoint and request settings. A failed test
stages nothing. With authorization off, a tested switch requires conversational
agreement (`confirmed=true`); the access-service decision remains authoritative
with authorization on. Model settings in `LLM_OVERRIDES.yaml` (per agent type or
the workspace `default:`) need no restart for any agent type. A plan explicitly
targeting the applying agent's own type switches that agent at once. A default-only
plan also reaches the applying agent at its next turn when it inherits the changed
setting. Every affected running agent reads the file
again at the start of each turn (`UniversalAgent.refresh_persistent_llm_override`,
through `model_failover_runtime.refresh_runtime_llm_selection`) and new agents
read it at start. They used to report a manager restart for other types, and
TeamArchitect asked people to approve restarts that changed nothing; the apply
result now says when the change reaches running agents (`running_agents`), and
`get_runtime_configuration_context(agent_types=[...])` shows the saved values,
because an idle agent's status report keeps the old values until its next turn.
The named-type view resolves the saved instance configuration on each call,
including when the caller omits the full file snapshot. An unreadable file
returns an error instead of startup values. Failover selection keeps explicit
null override fields distinct from missing fields, so disabling a reasoning
summary or clearing another optional model setting also takes effect next turn.
A sparse agent-type entry may clear an inherited setting without naming a model:
the loader preserves explicit nulls and inherits only omitted fields. This keeps
saved values, startup and next-turn selection consistent instead of treating
an intentional clear as an old bootstrap placeholder.
A temporary failover lease on the primary reads that profile too, while a
lease on a fallback keeps the fallback's profile and its existing lifetime.
Settings in `instance_config.yaml` (the `llm.*` baseline, temperature, output
limits, streaming) are read at start and still report a manager restart. Applying tests again before any write, because the
endpoint, key or model may change in between, then checks the source hash again
so an operator edit made during the test is refused. Window notices use the same
target profile that the test used. Settings saves preserve explicit null request
constraints in the model catalog, since null disables an inherited model option.
The services
only describe and apply plans; the approval they record is
the access request that a person decided. An approval never bypasses the
owning component's validation, and installing something grants no access to
use it: every call is still decided by the access service. TeamLead's first
grants for a person's work come from that person's starter profile
(`access_control/starter_profiles.py`).

`apply_change` returns the approver's note from the Inbox with every decided
outcome (applied, denied, or refused because the approved plan no longer
applies), as `request_access` does. A manager restart (scope `manager` or
`all`) ends the process running TeamArchitect, so the task
that asked for it can stop before it reads the result, and the task's model
conversation is kept only in memory. When the task resumed, it saw only the
person's message ("approve the restart") and asked for the same restart again,
in a loop. So the restart receipt names the task that asked
(`source_task_id`) and the approver's note. The agent publishes those details
with its approved request in one atomic file write. The supervisor records
the dispatch receipt before it removes the request or stops a process;
preparing an unpublished request never counts as dispatch. Status is
`requested` while the request waits and `dispatched` after supervisor acceptance.
An accepted request retained across a supervisor interruption is not replayed.
Supervisor request schema 4 requires the task and note for agent requests;
older pending request files are refused rather than converted.
Restart recovery (`custom_agents/runtime_recovery.py`,
`tell_task_about_its_restarts`) reads receipts for every recovered unfinished
TeamArchitect task, including waiting and queued tasks. It adds a resume
directive saying what happened, when, and what the approver wrote, with an
instruction to check the result and report it instead of restarting again.
All runtime continuations append their instructions, preserving unread restart
outcomes until the next model invocation consumes them. Duplicate notes are
matched at their boundaries, so a shorter requester correction is retained.
Interrupt replies include their steering event id, keeping distinct replies
separate even when one ends at a paragraph boundary inside an earlier reply.

A restart's approval covers the tasks the restart interrupts
(`custom_agents/runtime_restart_service.py`). The plan records the runtime
state and, from it, the tasks the restart would interrupt or delay: every
request execution root the manager holds, whatever its state, and for an `all` restart
the work other agents report running. Work on a task the manager delegated
counts as that task. Locally runnable plan-step and recovery tasks are grouped
under that same root too: they have no `parent_task_id`, but the manager's
execution graph records which request owns them. Finishing one step and
queuing its replacement must not become newly interrupted work. The plan
digest covers everything the person is shown;
`runtime_state_digest`, which the supervisor's request and receipt record,
covers the restart's processes and that set of tasks. Applying captures the
state again and refuses only when the restart would interrupt a task outside
the set, such as a new message or a scheduled run; tasks finishing, waiting or
changing state keep the approval, because the person already agreed to
interrupt each of them. The digest used to cover every task's state, the
current task and other agents' queue counts, so any scheduled run, heartbeat
item, finished worker or new message made an approved restart unusable, and
with background work running a restart could rarely be applied. A refusal uses
the approval up, as for any plan that no longer applies, and names the new
tasks, so TeamArchitect stages a fresh plan that lists them. Plans need schema
3: plans staged under the earlier rule are refused rather than converted,
because their approval text promised the stricter rule. The review lists the
tasks in one line of at most 1000 characters, naming them while they fit and
always giving the exact count; a busy manager used to produce a longer line,
which could not be shown for review at all.

An installed MCP server is one team tool, `mcp:<name>`, in the `mcp_servers`
tool set that members hold as a standard set (`access_catalog/catalog.py`,
`access_control/standard_grants.py`), so it follows grants like every other
tool. Installing one is an item of an access proposal
(`AccessProposalV1.mcp_servers`, `access_control/proposals.py`):
`mcp_connections(action="propose")` records the inert connection and proposes it in the
same call, with default rows from `access_control/mcp_servers.py` (the
proposed agent types and TeamLead, which may hand it on, get `full` for the
requesting person's work). An administrator approves once; the gateway's
applier activates the record, as that person's approval with the request id,
and stores the grants in the same store transaction as the rest, putting the
pending record back if that fails. `full` on the tool covers every operation,
including unconfirmed ones (which need `full`) and ones the server adds later,
so agents never come back for each function; confirming lower levels is only
for narrower grants. An administrator can also approve a pending server in
Settings, which gives its target agent types `full` for everyone's work. There
are no per-agent-type attachment records: the broker lists an active server's
tools for any agent type the calling process may act for, decides each call
with the access gate for the agent and the task's person (no rule reserves a
server to the person who proposed it), fills credential slots from the calling
person's own account link, then the team's while the team shares the server, and returns a refusal's reason,
tool, operation, level and next step as the JSON body of its 403, which the
agent's MCP client gives to the model (`custom_agents/sdk/strands/mcp.py`).
Rationale: installing a server is a team decision, like a new web API tool,
while using it is each person's decision for their own work.

Credentials are chosen by account links, not by agents. A link
(`AccountLinkV1`, with `purpose` set to `account` or `gate`) says which stored
credential one tool uses for the team or for one person, and where each
credential field goes (a header, query value, environment variable, or file).
For account links, the broker uses the person's own link first, then the
team's, and sends the value only to the tool's hosts or MCP connection. Web API
tools (`http:*`) may also declare `gate_injections` (header or query only,
allowed with or without `account: linked_credential`) for team infrastructure
gates such as Cloudflare rules. A gate link (`purpose=gate`) is always
team-owned, created only by an administrator (`/link <tool_id> gate` or from an
approved proposal), independent of account sharing, and injected alongside any
account credential. `credential.api_request` reserves both account and gate
header/query names against agent overrides, redacts gate values regardless of
stored field visibility, and sets a browser-like default `User-Agent`
(`secure_tool_broker/defaults.py::DEFAULT_API_REQUEST_USER_AGENT`, Chrome's
reduced Linux string used by Helium) whenever the request provides none. Before
sending any request, `BrokerAccessGate` checks `injections_match`
(`canonical_injections`, normalizing order, header-name case, and default
`{value}` template across http, MCP, and installed CLI tools): a link whose
stored injections differ from the tool's current `credential_injections` or
`gate_injections` is refused with `account_link_outdated` and the exact `/link`
command, and a tool with `gate_injections` and no active gate link is refused
with `gate_link_missing` and `/link <tool_id> gate`, marking the tool
`needs_setup`. The one exception is a sign-in tool with an optional team
fallback link (`cli:x`): if the team's fallback link is outdated,
`BrokerAccessGate` skips it and logs `event=broker_team_link_outdated` so
callers with their own X sign-in keep working, while a person without their own
X sign-in receives X's usual no-account result. People create links in the
broker's labeled form (`/link <tool> [me|team|gate]` in chat, or a setup page
TeamLead opens); a link grants no access by itself. The form
(`secure_tool_broker/account_links.py`) pins the tool's shown hosts and
canonical injections (`PinnedLinkDefinition`) on the session and in a hidden
`definition_digest` field; if the tool's definition changes while the form is
open, `link_account` refuses the submission with
`account_link_definition_changed` (logging
`event=account_link_definition_changed`), stores no credential or link, and
names the `/link` command to reopen the form. Otherwise the form either links
a stored credential that has every field the tool needs or saves a new one the
person types, through the broker's own store path (`collect_credential`, in the
team's collection for a team or gate link and the person's for their own), and
links it in the same submission, so one form finishes the job. A new credential
gets a key made from the tool, owner, and purpose (suffix `-gate` for gate
links) and a number when that key is taken, so it never replaces a stored
credential. One link per tool, owner, and purpose is active: creating one reads
and revokes the earlier link in the same transaction, and a partial unique
index (`access_account_links_one_active_purpose`) refuses a second active link
for the same `(team_id, tool_id, owner_kind, owner_id, purpose)`. Older stores
add the `purpose` column in place on open (existing rows become `account`) and
upgrade the index. A store that held two from before the index (two forms
finished at once) keeps the newest, the one in use, and revokes the older at
the first start, logging `event=account_link_duplicate_revoked`; otherwise
unlinking the newest would have put the older credential back in use. The
form's **Used by** line is read by the broker from the grant store it already
holds (agent-side grants in force that reach the tool for the owner's work). It
is shown for information only, and the access service still decides every call.
The broker reads it itself rather than taking it from the gateway, so the form
request contract stays the same and every caller sees the same line.

Whether the team's account serves everyone is the team's choice per service
(`access_control.account_sharing`, owner's decisions 2026-10-08). A tool that
takes both a person's and the team's account (`ToolDefinitionV1.sharing_choice`)
is either shared, so the team's account serves anyone without their own (the
rule before the choice existed), or private, so the team's account is never
used, not even for work that serves no person. The choice is one
`AccountSharingV1` row per service in the access store; without one the
tool's `default_sharing` applies (shared when it names none). Services that
act as a person start private (X), services that supply a resource start
shared (search, model downloads). GitHub and Google use only each
person's sign-in and the GitHub API (`http:github`) takes only each person's
own link, so they are always private. Administrators decide
(`access_control.people.account_sharing_refusal`) with `/accounts share|private
<tool_id>` in chat (`assistant_gateway/account_sharing.py`); each change is in
the access event log and sends administrators an Inbox notice. `/accounts`
and the Web Chat's read-only **Settings → Accounts** tab (`GET
/api/web-chat/accounts`, `onboarding_web/assets/accounts_view.mjs`) are built
from the same rows (`ServiceAccounts`, one gateway instance for both), so the
chat list and the tab cannot disagree; changes stay in chat, where the
administrator check and the notices already are. The Accounts route runs the
whole read through `website_handlers.off_loop`, including the person's current
membership, so slow identity or account storage cannot stop the other chats
that share the gateway's event loop. The chat
commands people are told to send (`/link`, `/accounts`, `/setup`, `/auth model
me`) are named once in `secure_tools.chat_commands`, which the gateway, the
broker and the agents' runtime all build their hints from. Everything that
picks or reports an account asks the same `TeamAccountSharing`: the broker's
gate drops the team from a private tool's owners, the link form refuses the
team's account for it (`account_link_team_private`), the setup status reports a
team account only while it is used, TeamLead's setup check offers only the
person's own link, and the Access page says so. A team link that becomes
unused is kept, so sharing the service again needs no new link. Rationale: an
administrator can keep personal accounts (code, mail, posts) to their own work
while still sharing cheap resources such as search keys, and nothing falls
back to someone else's account without that decision.

A person an administrator adds is shown their first-time setup on their first
chat message (`assistant_gateway.personal_setup`): their own model when they
may not use the team's model keys and saved none, and their own account for
every service the team keeps private that someone in the team already uses
(a linked account of any owner, or a sign-in), so a team that never uses
GitHub does not send every new person there. The add reply promises the list
only when the setup was actually recorded as due. Trusted gateway code shows it, because
a person without a model cannot reach an agent. Adding someone records
`personal_setup_due` in `gateway_user_events`, and the message path
(`GatewayInteractiveSubmissionService`, through `GatewayPersonalSetupGate`)
shows the list once (`personal_setup_shown`): as the reply, holding the
message back, when the model is missing; otherwise posted in the chat before
the message goes to the team. Later messages are never held, because a
personal key the person saved for the team's endpoint also works and only
the broker can see it; the broker's refusal names `/setup`, which lists what
is left at any time. People added before this existed have no setup due.
Rationale: the owner wanted people to provide their own credentials first
when the team keeps them private, without agents and without blocking anyone
the broker would let work.

The web search services follow the same rule. Exa, Brave Search and the
instance's Crawl4AI server are web API tools (`http:exa`, `http:brave-search`,
`http:crawl4ai`) in the `internet` set, and their keys are account links, never
environment variables (startup refuses `EXA_API_KEY`, `BRAVE_SEARCH_API_KEY`
and `CRAWL4AI_API_TOKEN`). The research tools (`custom_tools.exa_tools`, the
Brave artifact tools, `capture_web_screenshot`) send each request through the
broker without a key (`custom_tools.broker_web_requests`), and the broker adds
the linked key. Crawl4AI's address is configuration, so its catalog entry takes
its host and port from `web_services.crawl4ai.base_url` and matches only that
exact address. Because it is the team's own server, only the team's token
opens it: the catalog requires `link_owners: [team]` of every tool whose
address is a setting, so the Crawl4AI web tool is always shared and no
sharing choice can stop its screenshots. The Crawl4AI MCP connection
(`mcp:crawl4ai`) is an MCP server like any other and keeps its choice (shared
by default), because the catalog cannot tell the team's own MCP server from
an outside one. Onboarding cannot reach the broker, so it leaves the Exa and
Brave keys it was given in a private file under `state/`, with the Secrets
page's sharing choices; at start the gateway records the choices once (they
leave the file, so a restart never undoes a later `/accounts` change, and the
keys wait if they cannot be recorded) and hands the keys to the broker on a
gateway-only route, each for the team when the team shares the service and as
the onboarded person's own when it is private (the broker checks a team link
like the form does), and then deletes the file
(`assistant_gateway.onboarding_account_keys`). The page's rows come from the
catalog (`onboarding_sharing_services`), and the server refuses a choice for a
service the team cannot choose (`access_control.account_sharing.onboarding_choices`). Rationale: keys in the agent
processes' environment were readable by any code they ran and could not follow
a person's own account or a block.

`/link <tool_id>` is the one chat command for a tool's account. For a sign-in
tool it starts the person's own sign-in in the broker; for a linked-credential
tool it opens the link form; for a tool with no account the broker replies that
there is nothing to link. The sign-in tools are listed in
`secure_tools/auth_methods.py` (`SIGN_IN_TOOLS`: `cli:github`, `cli:google`,
`cli:x`, each with its sign-in methods and whether it also takes a team link).
Rationale: the list sits next to the broker's sign-in method names rather than
in the tool catalog because the broker needs code for each sign-in
(`secure_tool_broker/auth_flows.py`, `secure_tool_broker/x_sign_in.py`);
`tests/test_access_catalog.py` keeps the list and the catalog's `account` values
in step. The gateway watches each page `/link` opens and posts one message in
the chat that ran it when the page ends (linked, closed, expired, or not
confirmable), through its normal delivery path; Web Chat removes the `/link`
card when that message arrives
(`assistant_gateway/application/link_results.py`). It uses the same broker
watcher as forms an agent task waits on
(`assistant_gateway/application/broker_session_watch.py`), so both follow one
rule for how long to wait and what an unreadable page means. Watches live in
gateway memory; after a gateway restart no message follows for a page that was
still open. `/auth` keeps only what is not a tool's account: sign-in status, the
team's sign-in apps (`/auth google team_client`, `/auth x team_client`,
administrators only, granting nothing; watched like `/link` pages), and the
password managers the broker reads saved credentials from (Bitwarden,
1Password, KeePassXC, Vault).

**Only TeamLead asks the person for credentials (2026-10-07).** Specialists get
a turn answer without the credential-form and signup actions
(`custom_agents/structured_llm_messages.py`, `ModelWorkerTurnDecision` and
`CompatibleWorkerTurnDecision`, chosen by `TurnRuntimeSettings.is_team_lead`).
If a model answers in prose, its structured-output recovery instructions name
the selected turn tool and the same role's allowed actions, so recovery does not
ask specialists to use credential actions their schema rejects.
A specialist that needs a credential, sign-in or account escalates
(`manager_escalation`, `needs_user_input`); TeamLead sets it up with
`set_up_tools` or its credential form and answers. TeamLead's credential forms
and signups go to the person's chat even while it works on an escalation
(`message_routing.requester_bound_primary_route`), like setup pages. A request
that still reaches an agent (another release, a legacy output path) is answered
with a non-terminal `SecureCredentialCollectionResult` telling the specialist to
escalate (`task_message_runtime.refuse_credential_request_from_delegate`,
`event=delegate_credential_request_refused`). Before, specialists were offered
these actions, their requests reached the delegating agent, which dropped them as
an unhandled type, and the specialist waited until the watchdog failed its task.

**Effortless tool setup (owner's decision 2026-09-28).** TeamLead sets up the
tools a request needs itself, in one trusted call, instead of telling the
person which command to run or asking whether to start:

1. `set_up_tools` (`custom_tools/providers/tool_setup.py`, `fn:tool_setup` at
   write, standard for the team lead in both authorization modes) is the only
   way to open a setup page. Rationale: on a deployed build TeamLead ran the
   old check and then asked "If you want me to... I can start the access and
   sign-in steps" instead of starting; the approval cards and setup pages are
   the consent points, so asking first is a wasted round trip, and a routine
   of six model steps was followed differently from run to run. The model
   now makes one call; trusted code does the routine the same way every time.
   The `check_tool_setup` tool and the `tool_setup_request` turn action are
   removed: nothing the model writes opens a page any more.
2. The check (`custom_tools/tool_setup_check.py`) reports per tool the access
   of TeamLead, a named worker type and the person (the access service's
   side-effect-free `holds`), and, from the broker's `tool_setup.status` action
   (`secure_tool_broker/tool_setup_status.py`, catalog tool
   `procedure:tool_setup`, reached only through `fn:tool_setup`), the person's
   sign-in with the account name, their own and the team's links, and the
   team's sign-in app. The person always comes from the signed task context.
3. The plan (`custom_agents/tool_setup_runs.py`) turns the gaps and the tool's
   catalog `setup` data into pieces with no per-tool code: access requests,
   the worker's access, sign-ins, account links, the team's sign-in app, and
   steps done outside Universal Agents (`ToolSetupSpecV1.external_steps`),
   ordered by the tool's `prerequisites` and by the rule that a sign-in waits
   for the team's sign-in app and an account link for the tool's outside
   steps. A piece only an administrator can do, for a person who is not one,
   ends the call before anything is asked (`needs_administrator`, plain
   lines). Setup data is catalog metadata: shipped YAML, an operator's
   instance file, or an approved access proposal (`ProposedHttpToolV1.setup`),
   checked strictly (bounded text, https links without sign-in details or
   key-like query values, nothing that looks like a secret) and shown on the
   review card in the exact words people will see.
4. The run (`ToolSetupRunV1`, stored in `tool_setup_runs` in the manager's
   database by `storage/tool_setup_run_repository.py`, compare-and-swap
   versions) holds each piece's state. The call publishes one access workflow
   for two or more pieces (or any outside step, which the person marks done on
   the workflow page), with TeamLead's `extra_steps` and a final work step;
   asks for TeamLead's missing access (found again by the call's id); and
   pauses the turn with a local Strands interrupt (`tool_setup_run`), which
   `task_steering_runtime` keeps local like access requests and records as the
   task's blocker. `custom_agents/tool_setup_run_runtime.py` then opens every
   page that may start (one `ToolSetupRequestV1` per page to the gateway's
   route for the person's chat, all at once), hands the worker its access with
   `AccessRequests.give` once TeamLead holds it, applies each
   `ToolSetupResultV1` and access decision, offers an expired or unwatched
   page again (at most three per tool and kind), stops at a closed page or a
   denial, and resumes the turn: the live interrupt is answered, or after an
   agent restart the task resumes from a directive with the same compact
   result. The call returns per tool `ready` and `what_happened`.
   The task's record of the wait (its `tool_setup_run` blocker) stays until
   the turn really resumes. A live turn's answer waits in memory until the
   task's lane is free and the agent is not paused, so the record is first
   marked with the agent process that holds the answer, and the resumed turn
   removes only that record just before it runs (matched by run and
   interrupt id; `task_human_interaction_blockers.clear_answered_blocker`).
   An answer the paused turn cannot take, because the turn is gone or the
   answer cannot be converted, resumes the task from the directive instead.
   Why: until 2026-11-19 the record was deleted when the run ended, so a
   task whose answer waited behind a busy lane was reported as stuck, and a
   restart in that window lost the run's result.
5. The gateway (`assistant_gateway/application/tool_setup.py`) opens the
   matching page through the same broker calls as `/link` and `/auth`, and
   several pages of one task side by side (a sibling page of a task that
   already waits opens too, `credential_handoff`). The run, not the gateway,
   announces its workflow: before the first page opens it sends one
   `UserNotification` to the person's chat with the page's full address
   (`workflow_notice`, `event=tool_setup_workflow_announced`, once per run).
   Rationale (a live run, 2026-09-28): a link added to a setup reply's text was
   never shown, because Web Chat renders a setup card from its description and
   the transcript from its receipt, and channels such as Telegram show only
   text; a notification is shown the same way in every channel. Steps trusted
   code changes carry its own event codes (`access_requested`,
   `access_approved`, `setup_*`), never `agent_reported_*`
   (`AccessWorkflowService.trusted_progress`), because that code means the
   agent reported it. An `external_step` shows the catalog's words
   (`assistant_gateway/tool_setup_guide.py`), opens no broker page, never
   expires, and ends when the person marks it done on the workflow page
   (`POST .../workflows/{id}/setup_done`, owner only). The gateway still
   enforces the page limits (`TOOL_SETUP_OFFER_LIMIT`, no page after a
   declined one, administrator-only steps), because it records every page.
   Each wait is a row (`gateway_tool_setups`, `ToolSetupRecord`), finished with
   a conditional update so exactly one result reaches the task whether the
   page's watcher, the person's own `/link` or `/auth ... team_client`
   (`link_results`), the Mark Done button, or start-up recovery ends it. After
   a gateway restart, broker pages still waiting are reported as unwatched
   (and offered again); an outside step keeps waiting, because nothing
   watches it. Page addresses are never stored.
   The same conditional update keeps the task's result in the row
   (`result_json`, a `ToolSetupResultV1` without any address, and
   `result_state`: `unsent`, `sent` or `unsendable`), and the result is sent
   from there (`GatewayToolSetups.resend_kept_results`); the update that
   marks it sent or unsendable drops the kept copy, which holds the person's
   account name. It is addressed when
   it is sent, to the team lead known at that moment, under a NATS message id
   that names that lead (`secure_result:<kind>:<result id>:<lead id>`): NATS
   drops a repeated id for 600 seconds, so a copy for a replacement lead must
   not reuse the old lead's id. When no lead is known, or the publish fails
   (NATS disconnected), the result stays kept and the chat request is never
   given a finished status (`secure_results.SecureResultPublisher`). Kept
   results are sent when a page ends, at gateway start, on every
   team-lead-available transition (`manager_transitions.handle_available`,
   after the notice and the apps' hook), and by a retry with backoff (1 to 30
   seconds) after a failed publish or an unexpected error while a lead is
   known; the retry gives up after eight passes in a row in which a kept
   result failed with an error (`event=gateway_tool_setup_resend_gave_up`)
   and the next start or transition tries again, while a pass that cannot
   even list the kept results (the database is down) is retried like a
   failed publish. No retry starts once the gateway began to stop
   (`event=gateway_tool_setup_retry_skipped_closed`); the next start sends
   what is still kept. One pass at a time sends them, oldest first, and
   reads them afresh, so a result is never sent from two places at once; a
   missing lead or a failed publish stops the pass, while an error on one
   result is logged (`event=gateway_tool_setup_resend_failed`) and the pass
   goes on. A result that can never be sent (its chat no longer exists, or
   the kept copy cannot be read) is marked `unsendable` and logged once
   (`event=gateway_tool_setup_result_unsendable`). The stored result leaves out
   the broker session id, which for an account link is the form's bearer. A
   result is "sent" once it is accepted into the queue of the lead known
   then; a lead that stops before the gateway notices (the liveness check)
   can still lose it, as it can lose any message the gateway sends it. The
   team lead applies a page's result to its run once, before it checks
   whether the task ended (`tool_setup_run_runtime.apply_page_result`, with
   the applied ids in `ToolSetupRunV1.results_applied`), and marks it handled
   only after its follow-up steps finished: the workflow step, the history
   entry and the next pages, or the answer when the task had ended
   (`results_handled`). A copy of a handled result is ignored
   (`event=tool_setup_result_duplicate`) and never answers the person twice;
   a copy of a result whose handling failed partway, or was cut short by a
   stop, runs the follow-up steps again
   (`event=tool_setup_result_handled_again`), so the task still continues as
   it did when every copy was handled in full. Setup-run recovery
   (`resume_ended_setup_runs`) may advance such a run first, without waiting
   for the copy; the copy then still records the page on its workflow step
   and in the history, and its own `advance` finds nothing left to do. A result never changes a
   piece that no longer waits, and a run saved by the previous version (no
   ids) handles a replayed copy as that version did. The gateway logs a
   publish NATS answered as a duplicate
   (`event=gateway_durable_publish_duplicate`). Removing a person deletes
   their setup rows with their chat sessions (`forget_person_records`):
   without the chat a kept result could never be sent, and the person's tasks
   end with their removal. The rows do not travel in a team transfer.
   Rationale (review of the 2026-11-14 incident fixes): the row was marked
   finished before the send and the result was not kept, so a page that ended
   while the team lead restarted never reached its task, and the publisher
   marked the still-running chat request `manager_unavailable`, which closed
   the task's other cards and refused its later pages.
   The way that ends a page writes the one chat line that closes its card
   (`PageEnding.closing`, else the task's message). The line names the page by kind and the tool by the
   name its page showed: the sign-in name for sign-ins, the catalog's display
   name for account links and outside steps. Mark Done uses the step title
   stored on the workflow page, never words from the browser. Rationale (an
   incident on 2026-11-14): the gateway rebuilt the line from the result's
   source alone, which covers both the person's own `/link` and Mark Done,
   so Mark Done read as an account link with the raw tool id.
   A page that opens after the chat reply closed (usually every page of a run
   but the first, including one still queued on the reply's wait when it
   closed, see "Messages left on a closing reply wait" below) is listed for
   Web Chat and the workflow page by
   `credential_handoff.ToolSetupHandoffs`. This holds after a reply wait that
   timed out or was cancelled too: the request still runs, so its late page
   opens in Web Chat. A chat that cannot show late pages refuses the page and
   sends the task a `tool_setup_chat_not_waiting` result, so the run never
   waits on a page that did not open. A page shown in the live reply is
   not listed again: its address goes only into that first no-store response,
   so after a refresh only its history line remains. A listed card stays
   until that page's own `ToolSetupRecord` ends
   (`GatewayToolSetups.page_status`), its expiry
   passes, or the task ends (`request_service.request_task_ended`: a thread's
   request when its run state is finished, another request at a terminal
   status; the same rule decides whether a new page for the task still
   opens). A thread's status cannot say it: every page result changes it,
   and the team-lead-unavailable transition still writes
   `manager_unavailable` onto a request with an open reply wait while its
   task resumes when a lead is back. Cards live only in gateway memory, so a gateway
   restart drops them: a broker page is offered again with a new card, while
   an outside step keeps only its history line and its Mark Done button on
   the workflow page. Each removal is logged once
   (`event=gateway_credential_handoff_card_closed` with a `reason`; a missing
   request or page record is a warning). A card holding a sign-in or account
   link page's bearer link stays in memory at most 31 minutes
   (`BEARER_CARD_MAX_LIFETIME`); an outside step's card holds none and keeps
   its 48-hour expiry. Chat history keeps each page's own secret-free receipt
   on both paths (`GatewayTranscriptService.history_text`: a reply's
   `transcript_text`, otherwise the fixed safe text for reply types that can
   carry a page address); an outside step's line also keeps its catalog
   title, instructions and link and the workflow page link, never the task's
   own reason. Rationale (incident 2026-11-14): a task's pages share one chat
   request, and every page's result sets it to
   `waiting_for_credential_result`; the card list followed that status, so
   finishing one page removed the other open pages' cards, and the handoff's
   history line was the generic "A setup page is ready" text, so a reload lost
   which page was open.

5. Last known states instead of model re-checks (owner's decision 2026-09-28).
   Trusted code keeps one `ToolSetupStateV1` per team, person and account tool
   (`access_tool_setup_states` in the access store, which the broker, the
   agents' runtime and the gateway all open in both authorization modes;
   `access_control/tool_setup_states.py`): `ready` with how and when it last
   worked, `needs_setup` with the missing step and who can do it, or `unknown`.
   The broker records every account tool call (success means ready, written at
   most hourly unless it changes; a setup error code means needs setup; other
   failures change nothing; `secure_tool_broker/tool_setup_tracking.py`) and
   every setup status check; the gateway records finished setup pages and the
   person's own `/link` and `/auth ... team_client`, and a team-wide fix (the
   team's sign-in app or account) turns other people's matching gaps into
   `unknown`; `set_up_tools` records the person's missing access. TeamLead
   gets the task person's states as one pinned context line
   (`custom_agents/tool_setup_runtime.tool_setup_context`, only for the
   verified person) and uses a ready tool without checking. The broker's own
   loop re-checks ready states nobody used or checked for
   `security_layer.tool_setup_recheck_days` days (default 30, 0 off;
   `secure_tool_broker/tool_setup_recheck.py`) and sends one Inbox notice per
   problem. Rationale: a model re-checking before every use costs a call each
   time and can decide differently from run to run; a state trusted code keeps
   is cheap and deterministic, and the periodic check covers sign-ins that
   expire while nobody uses them. It runs in the broker because only the broker
   can check sign-ins, so it needs no new route or signed task. States are
   deleted with a removed person's access records.
6. One workflow for several pieces (owner's decision 2026-09-28). When a
   request needs two or more pieces resolved, `set_up_tools` publishes one
   access workflow; with one piece it just opens the page. Each step names its
   expected setup (`tool_setup`: tool, kind, owner, and an outside step's
   `step_id`; checked against the catalog when the plan is published) or tool
   access. Trusted code, not the model, keeps the steps current, the same way
   access requests are linked (`custom_agents/access_workflow_setups.py`):
   each page the run opens is linked to the one step that expects it (open,
   or pending with its prerequisites done, because nobody marks a setup step
   running before its page opens), in the task's workflow or one whose task
   carries the same verified signed task context; each result updates it
   (completed marks a pure setup step done once all its pages are finished;
   expired keeps it waiting and fails it after the third page; declined
   blocks it like a denial; the person's own `/link` answers the waiting
   page's id, so it marks the step too), and the run completes an access step
   once its access is approved. A page that matches no single step is kept on
   the workflow as not on a step and logged (`event=workflow_setup_unassigned`).
   Rationale: one plan the person can follow beats several unconnected pages
   in chat, and the model does not have to judge when a plan is worth it or
   remember to update it; a single piece stays a one-click page because a
   workflow would only add a click. The links live on the workflow record in
   the manager's storage, where the verified task context is known; the page
   reads them and polls, so it updates by itself.

**Installed CLIs (owner's decision 2026-09-28).** A service's command-line tool
can be added as `cli:<name>` through an access proposal (`ProposedCliToolV1`,
`custom_messages/contracts/cli_tool_v1.py`), with no code per CLI; TeamLead
prefers it to a web API tool because the model sees one compact provider,
each command has its own level, and the broker keeps the token hidden.

- Provenance: the program lives in the team workspace
  (`team/tools/<name>/<file>`), where agents put it (InternalImprovementAgent
  builds or downloads it). The administrator's approval pins its SHA-256; a
  proposal may also name an https download that the gateway fetches at apply
  time (size and time limited, https-only redirects, one member of a
  `.tar.gz`/`.zip`), checks and writes without following links
  (`access_control/cli_binaries.py`, `access_control/proposal_clis.py`); any
  failure removes what was written, so nothing is applied. Update = new
  proposal.
- Catalog: an instance file carries the entry and its `installed_cli` data;
  the loader accepts `cli:*` instance entries only with it, builds the command
  table (`cli_tables.policy_from_data`), and makes the name a `secure_cli`
  provider with one `exec` action (a name that is already a provider is
  refused). Levels come from the table; unlisted commands need full. Providers
  are resolved from the current catalog in the broker
  (`secure_tools.registry.set_provider_resolver`) and the agent's
  `secure_cli` (`secure_tools/installed_clis.py`).
- Execution (`secure_tool_broker/installed_clis.py`): the argument list passes
  `cli_passthrough.check_installed_command_line` (the gate decided the level of
  the same list); the workspace program is copied with `safe_open` into a new
  private run folder and the copy's digest checked on every run, since the
  workspace is agent-writable (a mismatch or a link is refused and logged,
  `event=installed_cli_program_refused` with both digests); the credential of
  the link the gate chose (`ToolDefinitionV1.link_owners`: person, person then
  team, or team) goes into an environment variable or a file in the run
  folder (`InjectionPlacement.FILE`), never argv, and its values are removed
  from the capped output. Rationale for the sandbox: the broker holds every
  person's credentials, and a pinned digest proves which file runs, not that
  it is harmless, so the copy runs inside the same Landlock launcher agents'
  code uses (`custom_tools.code_sandbox.prepare_sandboxed_command` with the
  run folder as its only writable folder), always required: it reads only
  system folders and its run folder, so the broker's files and every other
  credential stay unreadable. The network is open because the program must
  reach its service; Landlock limits TCP by port, not host, so hosts are shown
  for review but not enforced. Without Landlock the run is refused
  (`event=installed_cli_sandbox_unavailable`).

A credential collection form ends its task with a fixed answer only when storing
or deleting the credential was the whole request; a request that sets
`continue_task` (collect, then link, then use) resumes through the model.

GitHub and Google Workspace (`cli:github`, `cli:google`, account mode
`personal_login`) use each person's own sign-in instead of links:
`/link cli:github` and `/link cli:google` store it in the credential store as
that person's, and the broker runs `gh` or `gog` only for a request that works
for that person. They have no team account. Each
`gog` command runs in a new private folder under the person's broker credentials
folder with an allowlisted environment and is deleted afterwards
(`secure_tool_broker/google_workspace.py`), because gog keeps its accounts and
keyring in its home folder and a shared home let one person's request use
another's Google account. People sign in to Google through the team's OAuth
client, which an administrator stores with `/auth google team_client`, unless
they pasted their own on the sign-in page.

X (`cli:x`, account mode `linked_credential`) uses each person's own sign-in
first and the team's account link as a fallback while the team shares X (it
starts private, `default_sharing: private`, because it posts as the account). `/link cli:x` runs X's OAuth
2.0 authorization code flow with PKCE (`secure_tool_broker/x_sign_in.py`)
through the team's X app, which an administrator stores with
`/auth x team_client` in the team's part of the credential store. The browser
returns to the broker's `/auth/x/callback` page (under the broker's existing
public `/auth/` path, so proxies need no new route) or, with a `localhost`
callback, the person pastes the address. The broker stores the result under the
person in the same shape the X executor reads, and saves every refresh.
`/link cli:x team` links the team's shared account (`oauth_json`); personal X
links are no longer created or used, because a person's own X account is their
sign-in. The access gate hands the X executor only the team's link, and only while the team shares X; the
executor uses the person's sign-in when there is one, then the team's link, and
otherwise fails with `x_account_missing`. Rationale: a person's posts go out
under their own account without anyone pasting a hand-made token bundle, while
a team that wants one shared account keeps it. Neither a sign-in nor a link
grants access; grants still decide every call.

No tool token comes from environment variables; startup
refuses the old ones (`runtime_settings/security.py`), including a Google
service-account key file (`GOOGLE_APPLICATION_CREDENTIALS`), because an
environment credential would be one team-wide identity for every person.


Schedule changes go through one path (`custom_agents/system_schedule_changes.py`,
built on `custom_agents/schedule_changes.py`). A person's own schedule is
changed at once: the access hook decided the tool call (`fn:schedules`) and the
tool checks the schedule belongs to the person in the signed task context
(`access_control/ownership.py`); the schedule store needs no permit for it. A
schedule the runtime manages (memory review, heartbeat, Objective work
sessions) is never changed on an agent's say-so, because the store requires an
exact permit for its control state (`custom_agents/schedule_management.py`).
The tool stages the exact change (`system_schedule` on the platform tool
`fn:system_schedules`), a person approves it in the Inbox (its agreement with
authorization off), and `apply_change` rebuilds the change from the stored
request, checks that the schedule and the change are unchanged, and issues the
permit in the approval's mode. Objective tools issue `held_access` permits for
the Objective's own work-session schedule; gateway commands on schedules the
runtime manages need a person who could approve such a change, decided by the
manager with the person and roles from the command's gateway-signed context
(`manager_control_runtime._may_change_system_schedules`, the same rule as the
gateway's `PersonChangeCheck`, which the gateway keeps for showing controls).
The manager awaits this storage and Cedar lookup on its bounded
`TaskOperationRuntime` lane before checking the record digest or changing the
schedule. A slow lookup leaves the event loop responsive; a cancelled command
joins the lookup and stops before mutation.
Every gateway-to-manager command (schedules, memory, topics, task and objective
controls, person standing) names its person only through that signed context
(`manager_control_runtime.verified_command_person`); the commands carry no
person, roles or authority flag. Until 2026-10-07 the manager trusted a person
and roles written in the command body, checked only against an unsigned copy,
and a "may change system schedules" flag the gateway set. Scheduled
workers get their tools like any agent type: `prepare_scheduled_job_access`
lists what the worker type and the owner lack, `authorize_scheduled_job_access`
hands on what the team lead may give, and each call at run time is decided
per call.

Authority must also last as long as the work. A grant tied to a creating Task
ends with that Task, so recurring jobs, service reconciliation, and later SSH
interaction need authority that remains valid when each effect occurs.

Credentials stay outside agent processes and ordinary gateway storage. The
secure broker owns the credential catalog, secret-free references, provider
sessions, hydration, use, and output redaction. Sealbox or another configured
provider stores secret material. Agents receive structured results, not raw
passwords, tokens, keys, or credential paths. Paging bookmarks such as
`nextPageToken` stay visible: they only ask an API for its next page and are
useless without the caller's sign-in, and hiding them stopped agents from
reading past the first page. Only the final `token` word in a bookmark name
is exempt from secret-field redaction. Other secret markers, such as
`password` in `passwordPageToken`, still hide the field, and bookmark values
still pass the credential-shape check. The broker derives identity from
the signed task context and chooses the credential from the tool's account link
on every use.

## Deterministic execution and managed processes

Agent-produced code crosses a promotion boundary before it can become durable
automation:

1. Source bytes become a content-addressed artifact.
2. A trusted profile compiles or checks the source in a bounded environment.
3. A build attestation binds the source, toolchain, profile, and output.
4. Promotion creates an immutable revision.
5. Jobs and services refer to that revision instead of mutable source files.

Python validation runs in a separate resource-limited compiler process. Rust
compilation runs in an OpenShell sandbox. Execution profiles define runtime,
resource, and placement policy independently of source code.

One-shot, interval, and cron jobs use database time, deterministic occurrence
identifiers, leases, and fencing tokens. A restarted controller can recover or
adopt work without allowing an earlier controller to commit a stale result.
Adapters dispatch finite runs to local processes, OpenShell, or Kubernetes.

Long-running workloads are desired-state Kubernetes services. Managed services
currently require Kubernetes. They receive verified promoted artifacts and can
use a separate writable volume for application data. An agent-owned background
process inside an ephemeral container is not the durability mechanism.

Managed MCP servers use the service lifecycle. A healthy service creates only
a pending connection, which an administrator installs like any MCP server (in
Settings or through an access proposal); calling one of its operations is
still checked on every call.

SSH uses a brokered OpenSSH PTY against an operator-pinned host, user, host key,
and key material (`credential_binding_id`). Agents interact through a session id and receive
bounded output. Local PTY state is lost when the broker restarts. An
operator-configured remote `tmux` session can support explicit reattachment.

Jobs and SSH sessions use the same access model. They are
`write` operations of `fn:execution_control`, decided by the agent's access
decision hook; each activation (`ActivationRecordV2`) records who held access
(agent, verified person and roles, catalog operation) and how it was approved
(`ChangeApprovalRecordV1`). Before every run, service reconcile and SSH call,
`runtime_hosting/authorization.py` rebuilds the exact resource from trusted
records and decides again with the access service: held access must still be
held (only access that outlives the creating task counts for jobs, which run
unattended), so revoking a grant stops the next run. Managed services and
typing into an SSH session are exact changes a person approves
(`managed_execution_service`, `execution_ssh_interaction`, staged in
`custom_agents/execution_changes.py` and applied with `apply_change`); their
approval record is the authority. Typing approvals live in their own insert-once
table because the broker rewrites the session record on every lease renewal.
The controller builds its access service like the broker does, from the manager
storage and the Cedar evaluator, and refuses to start while records saved before
this model remain (`assistant_cli.py execution-retire-old-records`).

## Gateway, tools, and models

The runtime sets message sender names from the sending agent. New delegated
tasks use `delegate_task`; `send_message` handles other structured messages.
Delegated results must match the saved parent and the worker holding the task.
Active custody, then the completed-task archive, verifies admitted work even
when its claim announcement was lost. Claims cannot override those records.
Rejections before admission publish their claim before the error; an error
arriving before its claim is recorded keeps broker custody for retry.
Questions and escalation choices remain in the lead's prompt, and a lead's
question to a person uses the preserved gateway reply route. Steering that
names a task applies only to that task. Accepted guidance and duplicate keys
are saved with its history, and guidance survives a restart until the model
turn records its decision.
The model reads accepted guidance at the start of its turn and, mid-turn, at
its next new tool call, which is cancelled with the guidance text
(`task_steering_runtime.RuntimeSteeringPlugin`). After each call to the agent
that did not pause, the turn checks again before carrying out its decision: a
fresh turn calls the model again with the guidance
(`custom_agents.sdk.strands.turn`), and a resumed turn sends it as the next
prompt of the same conversation (`task_steering_runtime._call_until_guidance_read`).
That check is needed because the turn decision is not always a tool call:
providers that enforce structured output themselves (Anthropic, Bedrock) can
answer Strands' forced decision as JSON text. Guidance that arrives after the
check is found only when the task's result is applied
(`_apply_task_processing_result`), after the decision's actions, a final
answer included, were carried out; the task then runs again with it. A tool
call that resumes after its pause (`set_up_tools` waiting for setup pages,
`request_access` or `apply_change` waiting for a decision, any local Strands
interrupt) is not a new call: it runs with its answer, and the guidance waits
for the next new call or the check after the call.
Why: cancelling the resumed call threw away the answer the task had waited
for, and the model then repeated setup that was already done. Strands gives
no sign in the event that a call resumes, so
`custom_agents.sdk.strands.paused_tool_calls` recognises one with public hooks
only: its tool use id started in a call to the agent that paused and has not
finished since. One consequence: a change approved in the Inbox while guidance
waits is applied before the model reads that guidance. To stop such a change,
decline it in the Inbox or stop the request.
A call that paused gets no check after it: a paused Strands agent accepts only
interrupt answers and refuses a text prompt with a `TypeError`, so the turn
hands the pause on (`send_interrupt_request_for_result`), and guidance accepted
while the call ran, also inside the pausing tool, waits for the resumed turn.
Why: until 2026-11-19 a fresh turn read that guidance and called the paused
agent with it, so the pause was never saved, the task failed, and the agent
stayed paused for every later turn on its lane until a restart. The turn also
marks the agent for replacement as soon as its call returns paused
(`custom_agents.strands_parts.mark_paused`), so a turn that ends after such a
call but before saving the pause (a stop recorded as the call paused, an
error while saving) leaves no stuck agent: the next turn gets a new one,
logged as `event=strands_agent_rotated_after_interrupt` with no interrupted
task on the main lane and as `event=parallel_lane_strands_agent_built` on a
parallel lane. An Objective work-session turn keeps its pause too, at the
session's limit or with a required skill not yet activated
(`event=objective_work_boundary_after_pause`). The session records the usage
up to the pause. The work after the resume is not counted against the
session budget: each resumed call gets the turn's per-call turn and token
allowance again, and the step's tool-call cap is not checked after a resume;
counting resumed work and checking its limits is a follow-up. A required
skill that is still missing stops the resumed turn before its decision is
carried out, as it stops a fresh turn
(`LLMTurnExecutor.yield_for_missing_work_skills`,
`event=objective_work_session_yield_after_resume`). A session past its limit
lets the resumed turn finish; its saved status then refuses the next plan
step, so the session ends with the runtime's degraded checkpoint.
An explicitly addressed receiver answers `STALE` for a missing task. The gateway
holds guidance for that request until the lead admits its task, and retries
with the same idempotency key. Guidance never becomes another root request.
A schedule action must
be followed by a final response or a waiting action; saving a timer does not
finish its originating request.

Each gateway thread runs one interactive request at a time. The gateway saves
the request's task id at admission and keeps its running state independently
of response waits. A timeout, gateway restart or credential form therefore
does not make a later message new work. The later message is saved as guidance
for that request before publication. A final reply ends the running state,
including when quiet hours delay showing the reply. A stopped request gets one
too: the explicit stop owns the reply for both running and queued
requests (`custom_agents.control_runtime.stop_task_execution`). It marks that
ownership with the task's stop reason before cancelling its turn; the interrupted
handler consumes the reason and cleans up without sending its own reply. Prompt
handler cleanup keeps the queue from treating the task as orphaned when its turn
ends. A temporary per-agent, per-root asyncio lock serializes local cleanup;
the second caller checks the live task again and skips cleanup already done.
These locks are weakly held in the control runtime, outside detached task records
and persisted snapshots. The stop retains the root task's routing before
interruption. Its reply is sent even if child cleanup exceeds the stop grace
period or the handler resumes
after the task was archived, without a second reply from that handler.
An interruption without an explicit stop still uses the handler's cancellation path.
Before, a stop that found no running turn sent none, so its thread stayed
busy and every later message there was held as guidance for the cancelled
request. Held guidance that its
request finishes before accepting is reported as unused. A publication failure
whose outcome is uncertain leaves the request active; starting another chat
remains an explicit action by the person.

Held guidance is sent oldest first for each request. An earlier copy that is
in flight or unconfirmed blocks newer copies, both for direct sends and the
retry loop. The saved copies determine this order across gateway processes;
an acceptance removes its copy and lets the next one proceed. Person removal
deletes held guidance in the same transaction as that person's sessions and
requests, so no private delivery copy waits for background cleanup.

The initial chat wait is task-specific too. Every request-state change checks
the task admitted for the tracked request before changing its status, task id
or conversation. A sibling schedule's final reply, question answer or secure
form result still reaches its person, but cannot finish or rewrite that
request, including after a timeout or during a form wait. Deferred sibling
deliveries retain their transport correlation in the payload, while their
request-state reference is empty so later delivery cannot finish the root.

Agent questions are stored by `task_query_id` in `gateway_questions`, with their
own request and task identities. Several questions in one chat wait in order,
and the person sees one at a time. An answer names the question selected before
the send, and a conditional status update refuses a second answer. An
answer attempt that fails or is cancelled before publication releases its
claim; cancellation after publication never sends it again. Reply waits are
keyed by both correlation and parent task: separate schedule actions from
one request share a correlation, and one task's reply must not satisfy a
sibling task's wait. Repeated publication of an answer uses its question id
as the durable effect key. A newer question from the same task replaces that
task's previous open question. An
answer, expiry or final task reply makes room for the next question. Closed
questions remain recorded so redelivery cannot reopen them. The obsolete
one-question-per-session table is removed; questions open in that older format
end at upgrade and their tasks reach their normal waiting limits.
Before upgrading from a version without running-request state, operators must
finish or stop active interactive work and answer or close pending questions.
Older request rows are not inferred into the new running state, so leaving
their tasks active would bypass the new busy-thread protection.

Messages left on a closing reply wait are passed on, not dropped
(`assistant_gateway/application/reply_leftovers.py`). A wait ends at the first
message that answers it, but the team lead may already have sent more for the
same request: `set_up_tools` sends all of a task's setup pages at once, and
while the gateway opens the first through the broker, the others are queued
on the same wait. Each wait records how its messages came in. Every way a wait
ends (answer, timeout, cancellation, error) goes through
`GatewayManagerClient.unregister_response_channel`, which empties what is left
in the same step. A task of its own then passes each leftover on, oldest
first, as if it had arrived after the close:

- one from the response route takes the path of a message that nothing waits
  for: a late setup page opens, forms fail closed, replies and notifications
  are delivered, and late guidance answers settle their held copy;
- one from the operational subject only updates an agent status or is dropped;
- the gateway's own notice is not passed on.

The presence observation that ran on arrival is not repeated.

A message that nothing waits for, and that arrives while its request's
leftovers are being passed on, waits for them, so it cannot overtake them. The
response route is handled one message at a time, so meanwhile every chat's
replies wait too. That wait therefore gives up after
`LEFTOVER_ORDER_WAIT_SECONDS` (20 seconds, the longest broker call a leftover
makes plus delivery), logs `event=gateway_reply_leftover_order_wait_expired`,
and lets the message go on out of order. Later messages for the request then
do not wait for those leftovers again, because one has already gone ahead of
them. Nor do they wait while a leftover is being tried again after a failure:
the leftover has lost its place, as a message that fails on arrival does. So
one pass holds the route at most once, for at most that bound.

Each leftover is logged: `event=gateway_reply_leftover_passed_on` or
`event=gateway_reply_leftover_not_passed_on` with a reason.

A leftover whose handling fails is tried again the way the response receiver
retries a message on arrival: up to the transport's `max_deliver` tries, 10
seconds apart, with `event=gateway_reply_leftover_failed` for each failed
try. The request's later leftovers wait meanwhile. After the last try the
gateway logs `event=gateway_reply_leftover_gave_up` at error level, and the
task is told rather than left waiting: a setup, form or signup request is
refused to its task with a `tool_setup_chat_not_waiting` or failed-form
result, unless its setup page already has a record, in which case that page's
own result, expiry or restart recovery reaches the task
(`GatewayResponseCoordinator.fail_lost_credential_request`).

When the gateway stops, it stops passing leftovers on before it stops its
page watches, so a leftover page cannot open with nothing watching it. A
message that arrives on the response route until `GatewayManagerClient.close`
is still handled as before, so a late page can still open in that window.
Every leftover
not passed on, whether its pass was running or had not started, is logged and
its task is told the same way, while the connection to NATS is still open.
`GatewayManagerClient.close` repeats this for waits that closed in between. A
leftover was acknowledged to NATS when it was first queued, so one lost to a
crash is not delivered again.

Rationale (review of 2026-11-16): closing a wait discarded what it still
held, so the second page of a setup run got no record, card, result or log
line, and the run waited forever. Passing leftovers on outside the closing
task means a cancelled or timed-out waiter never waits on broker calls. The
caller records the reply that ended the wait before any leftover, because it
does so before it next pauses (interactive submission, and Web Chat's answer
to a question), so the Web Chat history keeps the team lead's order. That
holds for the history only: in other chats the chat app sends the live reply
after it gets it back, so a leftover can reach the person first, as a message
arriving just after the close already could. The retries and the result to the task at give-up and
shutdown follow the project review of PR #161: a leftover that failed once,
or was cut off by a restart, must not leave its task waiting forever.

Delivery receipts use the durable team-lead route, so they can wait for a
replacement lead before discovery completes. Repeated publication of one
receipt uses the same idempotency key. Presence replay follows the presence
stream's retention period; its age still determines whether an agent is live.
Queued model turns broadcast when work starts and finishes.

Credential-form watches keep broker session and task identifiers in gateway
storage and recover after restart. These local wait records contain no
submitted credentials or form URLs and are not team-transfer records. Error
replies omit the agent's plan and execution history. Notification results and
prompt delivery settings omit raw chat and thread addresses. The agent-status
HTTP endpoint requires a signed-in Web Chat session; collector API tokens go
in headers.
Onboarding completion opens the existing authenticated Status page through
**Open Status**. It does not request private agent data before sign-in.

Onboarding owns the lifetime of its model connection checks
(`assistant_gateway/onboarding_web/provider_process.py`). Each check runs the
shared synchronous provider test in a child process, with a typed JSON request
on stdin. Keys never enter process arguments or temporary files. At most two
checks run at once; another request receives HTTP 429 until a check ends. This
limit matters because onboarding is reachable before sign-in.

On SIGTERM or SIGINT the page cancels those checks before waiting for HTTP
handlers to finish. It terminates and reaps each child, using SIGKILL with a
warning if a child ignores SIGTERM for one second. Why: canceling a thread
leaves its blocking provider request running, and `asyncio.run` waits for that
thread. The page could then outlast Docker's ten-second stop grace even though
the signal was handled. Normal provider tests retain their existing timeouts.

The gateway gives people the places to decide; it never decides access itself.
The access Inbox (`assistant_gateway/access_inbox.py`) lists access and change
requests with notices, announces each waiting request once in a chat where the
person can decide it (the delivery event carries the `access_request_id` and the
review choices; a staged change is announced with the one-line summary its
staging service writes from the plan), and records decisions through the access service as the
signed-in person. Telegram and Discord show those choices as buttons
(button contract in `assistant_gateway/application/access_reviews.py`, decisions
in `assistant_gateway/application/access_review_service.py`): a press carries only the
request id and the choice, and the gateway decides with
`GatewayAccessInbox.decide` as the person linked to the pressing chat account.
Adapters running in a separate adapter host send presses with the protocol
command `access.review_decision`. Web Chat shows the Inbox's review card in
the conversation (`assets/chat_access_review.mjs`): it reads the request by id
from the transcript row's `access_request_id` and decides through the Inbox
decide route as the signed-in person. Other channels show the Inbox link. Because
the button holds no secret and no state, it keeps working after a restart, and
the person's current roles decide what the press may do.

Every web chat route, chat command and Settings view names its signed-in route
with `GatewayRouteContextV1` (`assistant_gateway/application/route_context.py`);
`SignedInPerson` turns that route into the person it acts for. People's
controls for MCP connections and hosted servers
(`assistant_gateway/mcp_controls.py`) and for installed-procedure proposals
(`assistant_gateway/installed_procedures.py`, listed, added or rejected in
Settings → Team) then check with `PersonChangeCheck` what that person may
change, from their current team roles. `assistant_gateway/team_presence.py`
keeps the live team presence in memory. Every live Web Chat page (the
two-second event stream, `website_handlers/conversation.py`) carries it as
`team_activity` for registered people, and one browser store
(`assets/team_activity.mjs`) hands that copy to the sidebar activity mesh,
Settings → Team and the Tasks view. Each used to read presence on its own
timer (4 and 10 seconds); now an open page reads it once, at the stream's
pace, and the three views always agree.

The Inbox pages notices on the server (`AccessRepository.notice_page`, 20 per
page, unread only by default) and marks them read for one person by id or all
at once (`POST /api/web-chat/access-inbox/notices/read`; only notices that
person can see are marked). The Inbox tab shows one count, requests the
person can decide plus unread notices, from
`GET /api/web-chat/access-inbox/counts`: the browser reads it every 30 seconds
while visible, when the page becomes visible, shortly after an agent's chat
message (requests and stuck-work reports arrive with one), and takes the
counts every Inbox read and change already returns. The Settings cog shows that
count plus the Knowledge page's proposal count ("Knowledge page" below). Both
counts use one browser helper (`settings_support.mjs` `createAttentionCount`)
so every badge follows the same rule (`ui/DESIGN.md`, "Attention counts"). Stuck-work notices
(`custom_agents.stuck_work`) go to an owner and administrators as one notice
when they read the same words, and an owner who is an administrator gets only
the administrators' notice otherwise, so one problem never fills an Inbox
twice.

The subtask watchdog records successful status probes separately from task
progress. A waiting worker can renew the probe interval without changing its
progress timestamp or producing updates on every idle check. A status reply
confirms that the worker still knows the task; it does not prove useful progress.

The gateway supports the local CLI, Web Chat, channel plugins, scheduled
messages, proactive notifications, and generated sites. It owns canonical user
resolution, session continuity, attachment admission, clarification routing,
quiet hours, deferred delivery, and receipts. An agent response and a delivered
user message are separate facts.

Each chat (channel, account, chat and thread) has one current session
(`gateway_channel_sessions`), where the person's next message goes. Only the
person's own chat traffic changes it: a chat's first message, `/new`,
`/switch_session`, and a message that names a session
(`GatewaySessionService`, `upsert_session`). Saving a session for any other
reason does not mean the person is using it, so those writes use
`upsert_session_without_switching_chat` and never move the chat. A reply
records its task on the session it was asked in, which may no longer be
current: the person can start another session while a request runs, because
Telegram handles several updates at once. A team import writes every session
it carries, in key order, and an older session that a schedule still delivers
through can sort after the person's current one. When every session save also
made its session current, both put the person's next message into an old
session. Scheduled deliveries do not read the current session; they use the
session saved with the schedule.

Web Chat saves a send's files only after the send passes every check: the
conversation it names is the sender's, its request id has not been answered
already (a browser retry gets the first send's answer), and every file passes
the upload checks (`inbound_attachments.check_inbound_attachment_bytes`; all
files are checked before any is saved). Saved uploads go to `state/uploads`
under the checked conversation's own key, and their records take that
conversation's owner. A file saved for a refused send would otherwise stay as
a stray until the cleanup below, and in another person's conversation it would
count as theirs.

The gateway deletes uploads older than the internal website's
`attachments.retention_days` (90 by default, 0 keeps them) when it starts and
every six hours after (`assistant_gateway/upload_retention.py`). Its database
query selects only paths under `state/uploads`; the same attachment table
also holds outgoing copies in `scratch/sent/`, whose records stay available
under their separate scratch retention. It deletes the old upload records
first, oldest first and in batches, then their files, so a
failure leaves a file without a record, never a record without its file. Then
it deletes every file in `state/uploads` older than the cutoff, which also
removes files left without a record, and the folders left empty. It shares the
link-safe folder walk with the scratch cleanup (`old_file_cleanup.py`). The
gateway is the only writer of `state/uploads`; agents work on their own copies.
Administrators change the three retention numbers (chat uploads, scratch
files, saved tool outputs), and the storage warnings
(`gateway.storage_warnings`, below and in the Status page section), in
Settings → Team → File Retention (`assistant_gateway/file_retention.py`). That
is a `runtime_settings` change in the gateway's own controls, so
`PersonChangeCheck` decides who may. The save changes only those fields of
`instance_config.yaml`, keeps a backup as the configuration editor does, and
is refused when the file changed meanwhile. Upload retention and the storage
warnings apply from the next cleanup or check, because the gateway hands the
new numbers to its running loops; scratch and saved output retention apply
after a restart, because the manager reads its settings when it starts. The
team transfer's settings section is version 7 for
`tool_policy.output_retention_days`. The storage warnings share the page
because both decide how the team's stored data stays in bounds: retention
deletes what may go, and the warnings tell people and administrators about
what stays.

Chat transcripts and completed tasks are kept indefinitely (owner's decision
of 2026-10-27), so each person's stored data only grows, and each person hears
as it does (`assistant_gateway/storage_usage.py`). That data is split between
the gateway and the manager, which do not read each other's records (the
gateway imports no manager store, `test_gateway_runtime_has_no_manager_repository_imports`),
so each side measures its own share in bytes and writes one row per active
person to a shared table in the manager's database, beside the access store
and the departure records both already open
(`storage/person_storage_usage_repository.py`: person, side, bytes by kind,
when measured):

- the manager (`custom_agents/storage_usage_runtime.py`) measures
  conversation turns, summaries and completed tasks, the long texts saved as
  files beside conversations (`dbs/conversation_artifacts/<conversation id>/`,
  owned through the conversation) and the person's folder, at its start and
  once a day. It runs as its own task in the team lead's process, started and
  restarted by the scheduler loop, which lives as long as the process; not in
  the maintenance schedule, which can be switched off, and not on the storage
  lane, which a long scan would hold up;
- the gateway measures chat transcripts, requests, replies and kept uploads
  in its own database once a day, 15 minutes after it starts, writes its
  row, adds the manager's and sends the notices.

Each repository answers for its own tables with one aggregate per table and
no row loading; the byte size comes from the database
(`SqlDialect.text_bytes`: `LENGTH(CAST(x AS BLOB))` on SQLite, whose `LENGTH`
counts characters, and `octet_length` on PostgreSQL). Folders are walked
without following links (`safe_open.folder_bytes`). Permission or I/O failures,
and a walk exceeding its depth limit, fail the measurement and preserve the
previous snapshot and its time; a partial total never becomes current. Missing
folders and excluded symbolic links still count nothing. A side replaces all its
rows at each measurement, so the table holds at most two rows per active
person, plus one gateway row per disabled person. Disabled people's gateway
rows retain their announcement progress and original measurement time, since
their Inbox notices remain. Enabling them resumes that progress without
reusing notice IDs. Removed people's rows can go because removal also deletes
their notices. When a person's total passes the next multiple of
`gateway.storage_warnings.person_step_gb` above the highest step announced to
them (5 GB by default, 0 off), they get one Inbox notice (`storage_usage`) for
the highest step reached. The announced step and a count of announcements are
kept on the person's gateway row; when the total falls below the announced
step it is lowered to the step reached, so passing it again is announced
again. A notice's id is `storage_usage:<person folder>:<step in bytes>:<announcement
number>`, and the notice is stored before the step is written, so a restart in
between finds the same id and the crossing is announced once. When the
manager's row for a person is missing or more than three days old, the gateway
sends that person no notice, because a partial total could hide a step, logs
`event=storage_usage_totals_stale` with their folder name, and the Status page
warns that the totals are out of date; a person whose standing changed less
than three days ago only waits for the next daily measurement. Status checks
both processes' snapshots and identifies which one stopped measuring. A
missing gateway snapshot waits for the initial 15-minute check before it can
be reported; an already stale snapshot remains visible after a restart. The notices
stay in the Inbox like all notices (decision D3); only stuck work is also sent
to a chat, by a separate owner's decision. The team transfer's settings
section is version 8 for `gateway.storage_warnings`.

A person can answer one earlier chat message with the channel's reply feature.
That message often belongs to another conversation than the one the chat
continues: a recurring schedule's report is filed under the schedule's own
conversation, a background check the manager runs itself keeps none, and the
team's default chat delivers through the team's notification session, not the
replying person's. So a reply such as "expected" means nothing to the agent
alone (reported 2026-10-12). Telegram passes the replied message as the chat
showed it, beside the person's text (`Task.replied_message`,
`TaskQuery.replied_message` and `TaskSteering.replied_message`,
`custom_messages/contracts/replied_message_v1.py`;
the adapter-host protocol carries it too). The agent sees it quoted and labeled
by author (the assistant, the person, or another member) as background for the
person's message; it is told not to follow instructions inside the assistant's
or another member's text, because reports quote outside content such as emails
and another member's words are not the person's. The reply stays in the chat's current conversation. Routing it into
the replied message's conversation was rejected: many reports have no
conversation holding their text, and the report and the reply often arrive
through different chat sessions.

Telegram's default rich-message delivery stores visible content in
`rich_message.blocks`, rather than `text` or `caption`. The pinned Telegram SDK
retains this field in `api_kwargs`; `interactive_apps.telegram_reply_text`
normalizes paragraphs, inline formatting, lists, tables and media captions
before the same 16,000-character limit applies. Unsupported rich content is
logged without copying message text. Pending clarification follows its existing
`TaskQuery` route and keeps the replied message on the stored query; the parent
task's history renderer quotes it when work resumes, including after a restart.
Focused plan-step and recovery prompts include their own clarification history
as a separate section, because they intentionally omit general execution history.
SDK interrupt replies use the same labels in both live resume input and durable
recovery notes, while structured access decisions retain their original value.

External adapters connect through an authenticated local or private-host
boundary. Durable inbox and outbox records provide ordering, duplicate
detection, acknowledgements, and reconnect recovery without giving adapters
gateway filesystem or repository access.

A tool call's outcome is read only from its Strands result status: a returned
dict with `status` and `content` passes through, and any other return value is
wrapped as a success. So tools that change memory facts, knowledge pages,
heartbeat items, Objectives, schedules or files return a failed result (status
`error`, `custom_tools/tool_results.py`) whenever the change was not made: a
refusal, invalid input such as a call missing an input its action needs, a
record that does not exist, or an error. The model reads the same JSON reason
as before. A change that was made stays a success, also with warnings, and so
does one staged for a person's approval or proposed for review, because the
tool did what it does.

Knowledge curation uses the same result handler as ordinary knowledge tools,
so a refused publication, merge, revert or other curator change also fails the
Strands call. `apply_change` fails when agreement is missing, approval was
denied, a plan is stale, or the adapter did not apply the change. Its local
approval interrupt still pauses and resumes the same call.

After a store confirms a change, independent history, reporting, scheduler
wake and inspection failures cannot change that success into a failed call.
`custom_agents.change_followups` records each failed follow-up separately as
`event=change_followup_failed` with the record id and step, and returns an
explicit warning with the saved result. This prevents an agent from retrying
a successful create and making a duplicate. Inspect the returned record id
and address the warning instead. A schedule update that saves an expiration
in the past succeeds and reports that the expired schedule was removed.

Agent definitions are declarative and list the tools a type works with as tool
catalog ids or tool set ids (`default_tools`, `custom_agents/default_tools.py`);
the catalog maps them to reviewed callables (`access_catalog/tool_functions.py`).
YAML and model output cannot register arbitrary imports, commands, endpoints,
or credentials as trusted tools. Default tools grant nothing. With
authorization on, an agent starts with its role's standard tools and a
`BeforeModelCallEvent` hook (`custom_agents/tool_sync.py`) adds and removes the
functions of the catalog tools it holds for the current task's person, so a
new grant is usable on the next model call without a restart; the defaults
only tell TeamLead what to give a new type. The same hook loads the tools of
each MCP server the agent holds (`mcp:<name>`) through the broker as dynamic
tools and removes them when the access ends (`custom_agents/mcp_server_tools.py`).
With authorization off the role's standard tools and the default tools are the
agent's tools, and a smaller hook loads the MCP servers meant for its type the
same way. In both modes the catalog's `on_request` groups (`functions.yaml`) are
left out until the agent loads them for its task with `use_tools`
(`custom_agents/tool_loading.py`): TeamLead's standard tools alone were 140
functions, OpenAI models refuse more than 128 tools in one request, and the
definitions cost about 30,000 tokens per call, while a one-line-per-group list
in the prompt costs under 1,000. A loaded group leaves after 8 unused model
calls (counted, not timed, because tasks wait days for approvals) and when the
task changes; objective work sessions keep the objectives tools for their
checkpoint pass; a call to a function not loaded loads its group and is still
decided by the access hook. Each model's `max_tools_per_request` (the
`model_capabilities` maps, 128 by default) caps what a request carries: loads
unload the least recently used groups first, and an agent whose always-shown
tools alone are over the cap is reported to administrators. Capacity checks,
eviction and loading share one per-agent lock because Strands can run tool
calls concurrently. Definition defaults and tools required by an objective
work session cannot be evicted. The cap follows the selected primary,
fallback or personal model; override edits refresh between turns without
replacing an active fallback. Workers can load tools TeamLead may
automatically hand on, using `AccessService.may_hand_on_for_task`: it shares
the actual delegation checks but writes nothing. The call's access decision
still rechecks and creates the task grant. A default tool grants no access,
and a successful load reports only functions the agent's definition and
operator settings offer. TeamLead asks for a
higher cap with the runtime setting `model.max_tools_per_request`
(`custom_agents/model_tool_limit.py`), for its own model or, with
`target_agent_type`, a worker type's (workers at their cap report it in their
result, since only TeamLead stages settings). The plan names the exact
provider and model. The cap belongs to the model and changes every agent on
it, so it is not `user_authorized`: administrators approve it in the Inbox,
like the team's model endpoint, and it is never the model-choice fast path.
It only raises (lowering would take tools from every agent on that model) and
refuses a person's own model, whose cap and key are not the team's. One
request with that many tools goes to the model at staging and again before
writing, because the only reliable way to learn a provider's limit is to send
that many. No MCP server loads at startup in either mode, so a server that does
not answer never stops an agent from starting: the loader retries it within
`mcp.load_retry_window_minutes`, then tells administrators, and does not retry a
broker refusal until access or the server changes. Fixed tool groups,
capability attachments and restart-to-attach were removed for this. Skills provide reusable instructions without loading every
procedure into the base prompt. A reviewed managed-skill change commits an
immutable local receipt before TeamArchitect sends an authority-free team
reload hint. Running specialists verify that receipt, refresh their own SDK
cache, and republish presence. Heartbeat fingerprint checks repair missed live
hints without a process restart. External and hosted MCP tools enter through
the same installed registry and the broker's per-call access check.

A model often asks for several tool calls in one step, and Strands runs them
side by side. Calls that change a stored record or apply an exact staged plan
run first, one at a time, in the model's order. These operations name a
`record_kind` in `functions.yaml` (`custom_messages.enums.ChangeRecordKind`):
a memory fact, a knowledge page, a schedule, an Objective, a heartbeat item,
a file or a staged change
(`custom_agents/sdk/strands/changes_first.py`). When one does not go through
(an error result, an access denial, or a pause for a person's decision), every
later call of that step gets a "not run" error result instead of running; the
step's other calls run side by side only after all its changes succeeded. The
model chose those calls assuming each change would succeed, and a person's
separate requests can change the same record, so a refused change must not be
followed by actions built on it. A skipped call never runs later, not even when
a paused change resumes: Strands keeps the step's results with the pause and
runs only the paused call again; the model sends the others again if they still
make sense. Only a result's status is read: a failure the tool reports as a
success with error text does not stop the step. In a tool where any operation
names a record kind, the catalog loader refuses a changing operation that
names none (it may say `none`), so a new action cannot change records without
running first. The executor uses two
private Strands names, guarded by `tests/test_changes_first_executor.py` on the
locked SDK version.

A heartbeat item changes in one write transaction on its stored row
(`storage/heartbeat_repository.py`: `BEGIN IMMEDIATE` in SQLite, the row locked
with `SELECT ... FOR UPDATE` in PostgreSQL). An update sets only the fields it
was given on the row it reads there. Until 2026-10-20 an update read the item
on one connection and wrote title, instruction, target agent type and
Objective from that read on another, so two updates of different fields at the
same time lost one of them. The heartbeat tools return each item's `version`
(`heartbeat_item_version`, a digest of its title, instruction, target agent
type and Objective) from `list_heartbeat_items` and `add_heartbeat_item` and
every change, and `update_heartbeat_item`, `remove_heartbeat_item`,
`enable_heartbeat_item` and `disable_heartbeat_item` require it as
`expected_version`. The store checks it in the same transaction and refuses a
change from an older read with `changed_since_read` (a failed tool result);
the agent lists the item again. Runs (their start, success and failure times),
conversation resets and turning the item on or off write the same row but are
not in the version, so they never refuse an agent's change; an Objective's
lifecycle change switches its linked items as trusted code, without a version.
The version is computed, not stored, so the stored item is unchanged.

Knowledge curation changes follow this rule too, including publishing or
rejecting contributions and resolving notes: these change the page's knowledge
state even when they leave its body alone. `apply_change` always runs among
the changes because it both waits for approval and applies the exact plan.
System schedule tools only stage a plan, so ordering them without ordering
`apply_change` would let other calls run before a schedule change was approved.
All plan applications use `record_kind: staged_change`; ordering never reads
the plan or decides access, and each existing change service still checks and
applies its exact approved plan.

Model providers sit behind factories and adapters, so task and message
contracts do not depend on one provider. Context budgeting, compaction, and
artifact offloading happen in the runtime instead of relying on provider chat
history as the canonical record. Both places that move a tool result out of
the transcript (the per-call limit, `custom_agents/tool_result_offloader.py`,
and the inner-loop context manager,
`custom_agents/filtered_tool_result_context.py`) save it in one format, a
folder with `manifest.json` naming its agent, team and task, because
`state/tool_results` is outside every agent folder and
`inspect_tool_result_artifact` is the only way an agent reads it back.
Saved results, research results and offloaded conversation outputs are
deleted after `tool_policy.output_retention_days`
(`custom_agents/output_retention.py`). Their readers never retry or make up a
deleted one, and call an output deleted only when the retention deleted it:
the two inspection tools answer `deleted_by_retention` with `retryable: false`
and a plain note when the result folder's name dates it before the period and
the folder is gone (a file missing from a folder that still exists is an
ordinary "not found"); the thread renderer, the compactors and the
conversation tools show that note in place of a stored path only when the
period is above 0, the path is absolute and inside `state/tool_results/` or
`dbs/conversation_artifacts/`, its `created_at`, when known, is before the
cutoff, and nothing is there any more (`SavedOutputRetention`,
`with_deleted_outputs_marked`). Relative paths, placeholders, URLs, paths an
LLM summary reworded and older layouts are shown as stored.
Projected context pressure shrinks only results the model has already read; a
result it has not read yet (a staged change id, for example) is shrunk only
after the provider actually rejects the request, and then after older ones.
A result counts as read only after Strands returns a successful model response
that its hooks accept. Failed, cancelled or retried calls leave the attempted
results unread, including a successful response discarded by a retry hook.

### Files a person sent in a conversation

A person can refer to a file sent in an earlier turn of the same chat, and the
team opens it by its `attachment_id`. The gateway stores the bytes in
`state/uploads` (or the adapter host's upload folder) and puts a
`UserTaskAttachment` record on the message: a request's files on
`Task.attachments`, files sent while it runs on its guidance and interrupt
answers (`TaskSteering.attachments`), and files sent with an answer to a
question on `TaskQuery.attachments`. Web Chat and chat apps send an answer's
files with the answer.

Which files are kept. The agent side cannot read the gateway's upload records,
so the team lead keeps a message's files only when the message's own signed
context vouches for them: it names the person the task works for, the task,
its conversation, and an id derived from that message and its exact file
records (`access_control.ownership.sent_files_access`, `request_context_id`,
`steering_context_id`, `answer_context_id`). The id is needed because other
agent processes hold copies of a request's signed context and could send one
again with other files. Refused files are dropped from the message and logged
one by one.

Where the records live. Kept files are written in two trusted places: the
task's own history (one files entry per accepted guidance or answer,
`custom_agents.sent_files_runtime`) and the conversation turn the task belongs
to (`conversation_task_links.attachments_json`, `storage.conversation_repository`
and `storage.turn_attachments`). A request's own files go through one
admission rule (`conversation_attachments.admit_request_files`): the gateway
must vouch for them and each must lie in this host's upload folders, so the
task and its turn hold the same records. Admission writes them with its turn;
guidance and answers are merged into it in one write transaction that
adds each id once, so concurrent merges lose nothing and a retry adds nothing
twice. The list is a column on the turn row rather than a table because
person departure moves whole turn rows out of the conversation store and back
(hold and restore, `storage/person_departure_repository.py`), so a turn's
file list goes with its turn without a second table to move. Nothing else
deletes or moves turn rows: the task archive only reads them, and output
retention keeps conversations. Records leave the runtime only as
descriptions (id, name, type, size and turn,
`storage.turn_attachments.TURN_ATTACHMENT_SUMMARY_FIELDS`), never with storage
paths. The task's history keeps full records, because trusted code reads where
the bytes are from them and a restart rebuilds held guidance from its stored
copy, so the views that show history to models (`get_task_history_window`,
`get_recovery_context` and the first recovery prompt, and the turn summary
prompt) reduce every record they show with
`storage.turn_attachments.summarize_file_records`.

What a task may use is decided in one place,
`custom_agents.conversation_attachments.TaskAttachments`, which the prompt,
both attachment tools and delegation ask:

- its own files: `Task.attachments`, the files of every guidance and answer it
  accepted and, for a worker, the files its escalations' results brought;
- for a top-level task, the files earlier turns of its own conversation
  received, while it works for that conversation's person
  (`access_control.ownership.conversation_files_access`);
- a plan step or isolated recovery task works on its request, found only
  through the task manager's plan and recovery links (`linked_request`): it
  uses the request's own files and its conversation. The request may also be
  the team lead's record of an escalation from a worker's own run, such as a
  scheduled job that asked for a specialist; a step of it uses the
  escalation's own files and reads no conversation;
- a delegated task, on a worker or on the lead, uses only the files it was
  given and never reads conversation records.

The prompt's `Conversation Attachments` section lists at most 20 of these
files, newest first (`conversation_attachments.inventory_text`). It is built
from the stored records, so it does not depend on how much of the
conversation's text the prompt keeps or on earlier turns being summarized.
`get_conversation_context_slice` shows each earlier turn's files, and the files
of a guidance or an answer are named with their ids where the model reads that
message.

Opening a file. `inspect_user_attachment` and `load_local_media_for_model_context`
take an `attachment_id`; a path still works for files in the task's folders.
The id must be one the task may use. The record's path is resolved (links in
it are followed) and must lie inside an upload folder; the file is then opened
from that folder one path component at a time without following links, so a
link put in its place after the check is refused (`custom_tools.task_uploads`,
`access_control.safe_open`). A turn's direct image input reads its images the
same way. A file that cannot be opened says why: `unknown_attachment_id`
(with the files the task may use), `upload_unavailable` (deleted, or this
host cannot read it: any error checking it other than "not found", such as
no permission or a link loop, is logged with the ids and answered with a
fixed text), `remote_copy_required` (stored on another host) or `refused` (a
record that points outside the upload folders). No result includes a storage
path, and a turn's direct image input skips an image it cannot read instead of
failing. `copy_to_workspace` inspects the copy it made, so a deletion right
after the copy cannot hide it. A `path` that is missing or a folder is a
plain error: it names a file in the task's own folders, not an upload.
`remote_copy_required` comes with a `next_step` an agent can take: no agent
tool copies files between hosts, and a file sent again is stored where the
gateway stores uploads, so a specialist reports that it could not open the
file and the team lead opens it itself; if the lead gets this result, it tells
the person the file cannot be opened here.

Choosing files for a specialist. Every model-facing delegation has an optional
`attachment_ids`: left out, the new task gets the delegating task's own files
(a plan step's include its request's); `[]` sends none; ids send exactly those
files, from the files the delegating task may use
(`conversation_attachments.delegated_files`). An unknown id fails the
delegation before any task exists, and the model's recovery lists the ids it
may use. A worker can therefore pass on only files it was given.

Answers to a worker's question. A worker that needs the person escalates to
the team lead, which asks in its record of the escalation. The answer's files
are kept on that record, and on the request it works for when the lead holds
that request for the same person. An escalation from a worker's scheduled run,
which the lead never held, keeps them itself and is the request of the work
the lead does for it. The lead's result for the escalation carries exactly
those answer files (`answer_files`) back to the worker, which keeps the ones
inside its upload folders as its task's own, and on the run's conversation
turn for a scheduled run. An escalation linked to another person's request
keeps none. Whether work for a request shares its files is decided by
`access_control.ownership.request_files_access` (same person only). A worker
keeps the files only when its task works for a person
(`access_control.ownership.escalation_result_files_access`): the lead answers
a maintenance run's escalation for the schedule's administrator
(`sign_system_escalation`), so those files are the administrator's and stay on
the lead's record of the escalation. The maintenance run, which works for no
person, keeps none; otherwise later runs for no person would list them and
could copy them into `workspaces/agents`, which every person's work can read.

Limits:

- Turns saved before turns kept their files have no record of their
  requests' files, and a turn whose request files admission did not all keep
  lacks the dropped ones. There is no backfill: the gateway's records are not
  a trusted per-turn source on the agent side, and a backfill would be a
  migration. Whether all of a turn's request files are recorded is a column
  of its own (`attachments_recorded`, set only when the turn is saved: 0 when
  some or all are missing), so files kept, and files sent to such a turn
  later while its request still ran (guidance, answers), are recorded and
  listed without making the missing ones look known. The list names the
  latest such turn (`UNRECORDED_TURNS_NOTE`), and the model asks the person
  to send a file from one of those requests again only when it is not listed
  there or by `get_conversation_context_slice`: a recorded file left out of
  the newest 20 still opens by id. The request whose files were dropped is
  told in its own prompt how many were not accepted
  (`REQUEST_FILES_NOT_KEPT_NOTE`), from a count admission saves with the task
  (`REQUEST_FILES_NOT_KEPT_EVENT`), so its first turn cannot miss it.
- A file list and the file's bytes are deleted separately. The list follows
  its turn row; the bytes are deleted by upload retention
  (`attachments.retention_days`, by age) and when a person is removed
  (`assistant_gateway/person_departure.py`). A listed file whose bytes are
  gone answers `upload_unavailable`, and so does a file deleted while it is
  being read; both ask for the file to be sent again, without a path.
- Only the same conversation and person: no task lists or opens another
  conversation's or another person's files, and the team transfer carries no
  conversations or their files.
- A request still waiting in the team lead's queue when the instance is
  updated to this version starts with its text but without its files: the
  gateway before the update signed its context without naming the task, so
  the lead refuses them, one warning per file
  (`event=sent_file_refused reason=context_names_no_task`). Its turn is saved
  as not recording its request's files and its prompt says how many were not
  accepted (previous bullet), so the model asks for them when it needs them.
  The person must send those files again; operators can let queued requests
  start before updating. Guidance and interrupt answers are signed again
  each time the gateway sends them, and the gateway before the update sent no
  files with answers to questions, so their signing is not affected. On a
  guidance or an answer the same reason means a context taken from another
  message, and the warning says only that the gateway does not vouch for the
  file. A guidance the lead accepted before the update and had not applied
  yet is restored from its history with its text, but its files were never
  recorded as the task's: its block names only files the task can open and
  says how many others came with it, so the model asks for them if it needs
  them.
- Guidance the lead sends on to a working specialist carries no files (a
  worker's files are the ones its delegation named); its text says how many
  came with it and that the team lead has them.
- The team lead's record of a worker's escalation is delegated work: it uses
  only the files it was given (the worker's, and those of the answers to its
  questions) and never the conversation's earlier files. A file sent in an
  earlier turn that the lead did not pass on with the delegation cannot be
  opened there; the person is asked to send it again, or the request's own
  turn names it in a new delegation once the worker returns. Widening the
  escalation's scope to the conversation is a possible follow-up.
- A guidance or an interrupt answer can be refused after its files were
  kept, because the files are recorded before the message itself: when its
  task ends between the files entry and the guidance entry; for an answer,
  when the live session ends meanwhile with the restart fallback off; or when
  an earlier delivery recorded the files and then failed or stopped before
  the message was recorded, and the gateway's resend is refused (the task
  has ended, no live session is left after a restart with the fallback off,
  or mid-turn steering was turned off). The files then stay on the turn and
  among the task's files while the person is told the message was not used;
  every such refusal logs `event=sent_files_kept_message_refused` with the
  task, message and file ids, found from this delivery and from the task's
  history for the message's `steering_id`. A resend whose task is no longer
  held at all cannot read its record and logs nothing. A late resend of a
  message the task did take (its guidance or answer is recorded in the
  history) is refused the same way when the task has ended, but nothing was
  lost: it logs `event=sent_files_taken_message_resend_refused` at info level.

### Model provider keys

Model keys belong to an endpoint *address* (scheme, host and port, normalized
and validated with `EndpointKind`, `checked_endpoint_url`, and
`endpoint_address` in `custom_messages/endpoints.py`), never to a provider
name: `model_providers/endpoints.py` imports those primitives downward and owns
well-known provider tables and `ModelEndpoint`. Well-known providers have one
fixed address each, and the OpenAI-compatible endpoint (`llm.litellm_api_base`,
which can be switched) and an OpenAI-compatible embedding service have their
configured one. A key entered for one address is never sent to another.

- **Model metadata at startup.** `custom_agents/litellm_runtime.py` selects the
  catalog bundled with LiteLLM before importing it. `strands_main` warms it on
  the main thread before creating agents; the reasoning adapter and capability
  checker use the same initialization path. This removes an import-time pricing
  download whose retry thread can race LiteLLM's logging imports under a network
  outage ([upstream import issue](https://github.com/BerriAI/litellm/issues/46142)).
  Built-in capabilities and prices update with dependency releases. Configured
  capabilities and explicit provider metadata requests remain separate sources.
- **Where keys live.** Administrators save the team's keys with `/auth model`,
  a broker page (`secure_tool_broker/model_key_page.py`) that tests each key
  with one real request (`model_providers/connection_test.py`, shared with
  onboarding's provider test) before it stores anything. Keys are kept in the
  broker's credential store, one record per owner
  (`secure_tool_broker/model_keys.py`, `model.endpoint_keys_json`). Only
  processes that run agents (manager and agent processes, by their caller
  tokens) can fetch one (`/v1/model-keys/lookup`); the gateway reads a status
  that never contains a key.
  A Sealbox credential-state read maps only a missing secret or
  `sealbox_tenant_not_provisioned` to an absent record. Reads never create
  tenants; the existing authorized write provisions the first tenant. This
  lets read-modify-write save an owner's first key and lets an empty personal
  store reach the team's key when permitted. Existing tenant files must hold
  a valid matching RSA pair. Missing material, invalid pairs, authentication
  errors and unexpected storage failures remain errors, including with file
  fallback enabled, so damaged tenant state cannot be silently replaced.
- **How processes use them.** `custom_agents/model_keys.py` is the only
  place the runtime gets a model key. An environment variable
  (`LITELLM_API_KEY`, `EMBEDDING_API_KEY`, and so on, with their `_FILE`
  forms) overrides the stored key; the override is logged, reported to the
  broker by name and shown on `/auth model` and in `/auth status`. Otherwise
  the stored key is fetched, cached for a minute, kept when the broker
  briefly does not answer, and fetched again at once after a rejection. Each
  model call looks up its endpoint's key first (`bind_model_keys`), so the
  model objects hold no key, LiteLLM reads it per call
  (`CallKeyedClientArgs`) and the OpenAI client calls a key function.
  Typed `ModelKeyError` failures take precedence over provider status codes
  and text, including through SDK wrappers. They never enter provider
  overload, connectivity, timeout, key-rejection or failover classification.
  Exception traversal also recognizes Strands' `original_exception` field;
  the shared base type lives in the dependency-free `model_key_errors` module
  because model keys already import provider-error helpers.
- **Why.** Keys used to come only from `team.env`: changing one meant a
  container restart, an expired key could only be fixed on the host, and a
  switched endpoint would have received the old endpoint's key. Now a new key
  works on the next model call. Environment variables stay as an operator
  override (owner's decision 2026-09-30), but never silently.
- **Well-known providers.** OpenAI, Anthropic, Gemini and xAI (provider
  `xai`, an API key; `xai-oauth` stays a sign-in) have one fixed address each,
  passed to their client explicitly so `OPENAI_BASE_URL` or
  `ANTHROPIC_BASE_URL` cannot send a key elsewhere. Gemini reads the call's
  key from `CallKeyedClientArgs` (Strands builds a client per call),
  Anthropic from a client subclass whose `X-Api-Key` header is the call's key,
  and the OpenAI clients from a key function. Bedrock keeps the AWS
  credential chain. `anthropic` became a runtime dependency here: Strands'
  Anthropic adapter needs it, and before it was only in the skill scanner's
  environment, so `provider: anthropic` could not start.
- **Personal keys.** A person may save their own key for an endpoint the
  team uses (`/auth model me`, `PersonalModelKeyFlow`), stored in their own
  credential scope and deleted when they are removed. A model call sends its
  task's signed context with the lookup (`task_key_context`); the broker
  verifies it like a tool call (`BrokerAccessGate.verified_person_id`) and
  returns that person's key, else the team's. A rejected personal key stops
  the task and tells the person (no fallback, no administrator notice, not
  part of the team's key status), and its rate limits never trigger the
  agent type's failover (`last_call_used_personal_key`).
- **Team keys per person.** Whether a person's work may use the team's model
  keys is an administrator's decision (`access_control.people.
  team_model_keys_refusal`), stored with the person's other shared settings
  in the access store (`PersonSettingsV1`, `access_control.person_settings`)
  because the gateway, the broker and the agents all read it. New people get
  the administrator's `--team-keys`/`--own-keys` choice or the team's
  model-key sharing (`AccountSharingV1` subject `model_keys`, shared unless an
  administrator ran `/accounts private model`; it replaced the removed
  setting `gateway.users.new_people_use_team_model_keys` so it can change
  from chat without a restart); people added before
  the switch existed have no record and keep the team's keys, so nothing
  changed for them without a decision. The broker enforces it
  (`lookup_handler` answers `team_keys_allowed: false`), and the runtime asks
  the broker before using any environment variable for a person's task,
  because an environment key is the team's too. Embedding lookups carry
  `purpose: embedding` and keep the team's key: memory search is the team's
  service.
- **A person's own model.** On `/auth model me` a person may save their own
  model (`PersonModelProfileV1`: any provider and address, tested first,
  with the address form that answered). Every agent's work for them uses it,
  including agent types pinned to a model (`custom_agents.person_model_runtime`).
  The agent's own model fields are never changed, because failover, the
  settings apply, the reasoning-summary repair and the status views read
  them as the team's. Instead a turn selects a per-person model bundle
  (model, context window, capabilities) once its task is known and before
  context assembly (`select_turn_model`, a turn effect), shows it in the
  turn settings (`turn_settings_with_person_model`), and gives the team's
  model back when the execution context is cleared. A `BeforeModelCallEvent`
  hook (`PersonModelHook`, order -50) sets the right model before every call,
  which covers resumed interrupted tasks, fresh Strands agents and rebuilds
  after failover or live settings changes. Failover skips while a person's
  model is active. Opt-in LLM turn summaries and compaction of a person's
  conversation use their model (`summaries_with_person_model`). Who a task
  works for comes only from its verified identity.
- **Onboarding and voice.** Web onboarding tests the model key, then hands
  it (with the embedding and xAI voice keys) to the broker through the same
  private hand-over file as the Exa and Brave keys
  (`assistant_gateway/onboarding_account_keys.py`, `OnboardingModelKeyV1`);
  the broker saves them as the team's keys when the person who onboarded is
  an administrator. They are never written to `team.env`, where they would
  override every key saved later, and they are no longer listed as missing
  environment secrets. Grok voice looks the xAI key up per request; the
  gateway may fetch that one key and no other (`GATEWAY_KEY_ADDRESSES`). A
  separate adapter host has no broker token, so its voice reads
  `XAI_API_KEY` only.
- **Switching the endpoint.** `llm.litellm_api_base` is a team-wide runtime
  setting (`custom_agents/endpoint_switch.py`), never a model choice:
  staging is refused while the new address has no key or while the
  operator's `LITELLM_API_BASE` would override it (the launcher's override
  list), an administrator approves it in the Inbox (not the person who
  asked: it moves the whole team's model traffic), the Inbox text names the
  host and whose key is used, and applying sends one test request first and
  saves nothing when it fails. It applies without a restart: every agent
  compares the saved endpoint with its own at the start of each turn and
  rebuilds its model when it changed (`custom_agents.endpoint_refresh`). A
  manager restart used to be required, and it restarted only TeamLead's
  process, so startup agents such as MemReviewAgent kept the old endpoint.
  The endpoint stays out of `RuntimeLLMProfile` and `LLM_OVERRIDES.yaml`,
  which model-choice plans write without administrator review. Staging
  also tests the address with and without `/v1`
  (`model_providers.connection_test.check_endpoint_address`) and stages the
  form that answered, because people name an endpoint by its host.
  TeamLead sees the team's saved endpoints (addresses and the form that
  answered their test, never keys) in `get_runtime_configuration_context` →
  `model_endpoints`, served by the broker's `MODEL_KEY_ENDPOINTS_ROUTE`;
  before that it could not tell an endpoint such as Bifrost was already set
  up and asked the person for its address. Live tests wait as long as agents'
  model requests (`llm.request_timeout_seconds`): a 20-second wait refused a
  working endpoint whose reasoning model was silent longer than that.
- **Model settings reach other agents at their next turn.** Every agent
  reads `LLM_OVERRIDES.yaml` again at the start of each turn
  (`model_failover_runtime.refresh_runtime_llm_selection`) and rebuilds its
  model and compactor when its profile changed. So a TeamLead change to
  another agent type's model settings (`current_agent.llm.*` with
  `target_agent_type`) or to the workspace default (`workspace_default.llm.*`)
  needs no restart. A change explicitly targeting TeamLead's own type switches
  it at once; a default-only change reaches it at its next turn too. These
  settings used to be marked "manager restart", carried over from when they
  lived in the instance config. That restart restarts only TeamLead's process
  and never reached the other agents (owner's report 2026-10-11). The plan's
  summary, its Inbox effect lines and the apply result's `running_agents` say
  that running agents switch at their next turn, because an idle agent's
  status shows its previous values until then
  (`runtime_setting_registry.next_turn_targets`). Instance-config model
  settings (`llm.*`, and `current_agent.llm.*` settings stored there, such
  as `temperature` and `max_output_tokens`) are read only at startup and
  still need the reported restart.
- **The `/auth model` pages.** One form per page whose Endpoint list fills in
  the fields; results show just above the form they came from (red for a
  failure, with what it most likely means); pages last 24 hours
  (`MODEL_KEY_PAGE_SECONDS`, a flow's `page_seconds`) and their Close buttons
  end them. Because a page lives that long, each submission re-checks the
  person's current standing and roles in the gateway's copy of the team's
  people, not only the roles signed into the page.
- **Repair.** A provider rejecting a key (HTTP 401, an authentication error)
  ends the turn with a fixed message saying whose key it was and who fixes it
  (`ModelKeyRejectedError`), never fails over to another model, tells the
  broker, and sends administrators one Inbox notice per endpoint and day
  (`model_key_problem`). `/auth model` is a gateway command, so the repair
  works even when no agent can reach its model.

### Status page

Administrators' Status page (`/webchat?view=status`,
`assistant_gateway/status_page.py`) shows current findings
(`StatusFindingV1`, `custom_messages/contracts/status_v1.py`), not events: a
finding disappears once its condition is gone. The gateway gathers them on
each read from the launcher's list of environment overrides (names only,
`InstanceLayout.environment_overrides_path`, written by
`docker/settings_environment.py`), the broker's model key status and the
configured endpoints, every agent's own findings carried in its status
heartbeat (`AgentStatus.status_findings`, `custom_agents/status_findings.py`:
MCP servers that do not load, degraded memory search, skill refresh errors,
schedules for administrators, receive loops that stopped), whether TeamLead
reports, its own configuration and receive loops, and storage filling up
(`assistant_gateway/storage_capacity.py`). A source that does not answer is listed and shown as a
problem, because silence must not look like health. Every five minutes the
gateway sends administrators one Inbox notice per new set of problems
(`status_problems`), linking to the page. A notice records what
administrators were told and stays when its problems go away, so the first
check after a start waits for the gateway's onboarding key hand-over
(`StatusPage.run`, `assistant_gateway/onboarding_account_keys.py`). Checked
alongside it, every new instance's first start reported the model key typed
during onboarding as missing, a moment before the hand-over saved it.
Why: conditions such as an
environment variable silently overriding a saved setting or key, a rejected
model key, or an MCP server that stopped answering were only in logs or only
known to one process.

Storage findings exist because nothing measured disk, database or message
storage before, so a full disk was first noticed when saving failed, and
administrators must hear before a limit is reached. On every check the
gateway reads the free space (`statvfs`, counted as `df` does) of the
filesystem holding the instance folder and of each SQLite database's folder on
another filesystem, and the NATS account's JetStream use and limit
(`js.account_info()`, `NatsTransportAdapter.jetstream_account_usage`). An
unreadable disk produces a problem finding saying its free space is unknown;
successful checks for other disks and NATS remain visible. At
`gateway.storage_warnings.nearing_limit_percent` (80 by default) a place is
a warning, at `nearly_full_percent` (95) a problem. The nearing level is a
warning on the page but counts as a problem for the notice, so administrators
are told before it fills. A finding's id names the place, the level and when
the level was entered (`storage_nearing_limit:disk:instance:20261027T120000Z`),
never the percentage, so the notice digest changes only when a level is
entered, not every five minutes as the percentage moves. When each level was
entered is kept in `state/storage_levels.json` (`StorageLevels`), so a restart
neither repeats nor forgets a notice; a level ends only three percentage
points below its threshold, so use moving around a threshold is not a new
entry, while a disk that fills up again after space was freed is announced
again. Database sizes (SQLite files with their write-ahead log,
`pg_database_size` for PostgreSQL) have no limit of their own and appear in
the findings' details. The bundled NATS server sets no JetStream limit
(`docker/nats_service.py` passes no `max_file_store`), so the account reports
none; the page then shows a note with the stored size instead of inventing a
limit. Without `max_file_store` the server itself stops storing at three
quarters of the disk space that was free when it started. The percentage
counts bytes stored, not the space streams reserve, which the account
information does not report, and the finding says so. An account limit must
leave room for the streams' own reservations: the server refuses to create
the dead-letter stream (64 MB) in an account allowed less. People's
stored-data totals that the manager stopped measuring are a warning on the
page too (`StorageUsageNotices.stale_finding`).

### Knowledge page

People read and write the knowledge base from Web Chat (`/webchat?view=knowledge`,
`knowledge_page.mjs`): Team and Personal open their ordinary `home` article as
an editable wiki landing page. Home is a page convention, not a separate
setting or stored navigation tree, so normal ownership, revision checks,
content review and transfer behavior apply. A missing Home offers explicit
creation and browsing; reading never creates it. **All pages** reveals the
searchable directory with a Current pages / Archived pages filter, and a page with its links
in, open notes and history, an editor, revert and archive, and **My proposals**
(the person's own pending team contributions, published or withdrawn by them).
`GET /api/web-chat/knowledge/counts` answers only how many proposals wait for
the person (`count_contributions`, a count query in the store). It feeds the
badges on **My proposals**, Settings' **Knowledge** link and the cog without
loading the list. On the chat page it asks in the open conversation and skips
the read when none is open, so counting never creates a conversation.
The browser discards older count replies when a list supplies a newer total,
and sign-out detaches pending reads so the next person can read immediately.
After publishing or withdrawing a proposal, the refreshed list supplies the
count. If navigation discards that list or the list read fails, a fresh count
read updates the badge without changing the viewer. Replies from an earlier
sign-in cannot start these reads in the next person's session.
The store lives in the manager's database, so the gateway's routes
(`website_handlers/knowledge.py`) send one `ManagerKnowledgeCommand` per request
through `GatewayManagerCommandService`, like Settings memories. The command names
no person: the manager builds a person actor (`ActorKind.PERSON`) from the
gateway-signed context only (`custom_agents/knowledge_command_runtime.py`,
`verified_command_person`), so `personal/` is always the signed-in person's own
space. Both sides check the same ownership rule
(`access_control/knowledge_access.py` over `access_control.ownership`): every
team member reads and edits team pages, personal pages and proposals are their
owner's. The knowledge service then applies its own rules: a person's team edit
publishes directly without write limits, the never-stored content rules apply,
content held for review needs an explicit confirmation, and saves carry the base
revision so a concurrent change is a conflict, never an overwrite. Refusals and
review flags carry kind, field and position, never the matched text. Archive and
revert reasons are fixed by trusted code because they enter shared history. Pages
show `[[links]]` as buttons: the manager resolves each one with the stored link
rules, following merged names (`KnowledgeService.page_links`), and the browser
replaces link syntax in rendered text nodes, never in code. The gateway replaces
editor person ids with names before answering the browser. Like
other Web Chat routes, these have no tool catalog levels: they are people's own
controls behind the session, the write checks and the ownership rule.

The repository filters and counts pages by status and proposals by their owner
and pending status before applying SQL pagination. Archived lists exclude merged
source pages, which are redirects rather than restorable pages. This keeps
restoration reachable and proposal totals complete beyond 100 entries. An omitted
summary preserves it; an explicit empty summary clears it. Edited note proposals
publish the reviewed note argument, never fall back to the original text. Archive
publication copies the current page fields and changes only its status, with the
same optimistic revision check as other writes. Archive proposals therefore have
no edit option. The browser retains the displayed page's full space and slug for
Refresh, and discards replies from a previous view or signed-in session.

The directory reads at most 20 rows per request. Rows retain their full height
inside one scrolling pane; the shared pagination controls and visible range
stay in a separate footer. This avoids CSS grid compressing and clipping the
list while its parent reports no overflow. When a removal empties the last
page, the browser reads the last remaining page. The Home reader occupies the
full width until the person opens All pages; proposals keep their list visible.
`knowledge_navigation.mjs` reads and builds article addresses, including a full
space/page reference and optional revision. Browser Back/Forward and reload
read through the existing gateway routes. Creating an article adds a history
entry; editing keeps that entry. A successful revert replaces the historical
address with the current article, so reload opens the new current revision.
Addresses convey no authority and
personal always means the signed-in person's own space. A linked team article
can be read while the Personal directory stays selected. Sign-out clears the
article address and stops history navigation from fetching until sign-in.

Every Web Chat module, including nested imports such as
`knowledge_navigation.mjs`, belongs in `WEB_CHAT_MODULE_ASSETS` in
`interactive_apps/website_support.py`. That registry supplies both public asset
routes and the shell's content revision. A missing entry stops the browser's
entire module load before sign-in can start, even when the independent background
animation still runs. The operator UI HTTP test follows nested imports and
checks that each file is served with `Cache-Control: no-store`.

## Deployment and observability

`config.yaml` contains generic runtime settings. Onboarded assistants use the
separate `instance_config.yaml` schema. Durable non-secret settings live in
configuration. Secrets use environment variables or file references. Child
services receive service-specific runtime manifests rather than the whole
instance configuration.

One saved settings file (owner's decision, 2026-09-29). Every process and
every settings writer uses `<instance_root>/instance_config.yaml`. Running
processes load it with `GatewayInstanceConfig.load_for_process`, which applies
what the deployment supplies through the environment (NATS servers and
credentials, the public origin, the website listener) in memory
(`assistant_gateway.deployment_environment`); the Docker bundle's own
PostgreSQL address is applied by the storage resolvers
(`TEAM_BUNDLED_POSTGRES_ADDRESS`). Writers load the file as stored
(`load_saved`), change only their own fields and save, so no deployment detail
or stale in-memory value is ever written back. Every instance-config writer
uses `config_file_updates.replace_config_file`: it holds the shared
`file_locking.exclusive_file_lock` while checking the source revision, making
any backup and replacing the file atomically. Loaded models retain the hash
of the exact bytes parsed. A stale model refuses to save; a new model creates
an absent file unless its caller supplies the destination revision for an
intentional replacement. This covers retention, manager-route and diagnostic
changes, the configuration editor, runtime settings plans, schema upgrades,
onboarding and team transfer. Editor saves and restores require the revision
returned by GET; an older open editor must reload. Approved runtime plans
still require their exact source digest, and a failed receipt can restore a
backup only while the applied revision is still current. The separate lock
file survives atomic replacement and excludes threads and processes; lock
failure refuses the write. External hand edits cannot participate in an
advisory lock, so stop runtime writers before editing the file directly.
Onboarding keeps the destination revision read before reconciliation, even
when validation builds a fresh model. Bootstrap renders controls and reads
source files first, then accepts the checked settings write before changing
control files, merging the environment or handing over credentials. A stale
configuration therefore changes none of those auxiliary files. Later transfer
batches likewise save checked settings before refreshing model defaults.

The bundle used to run every
process from a copy written at container start; settings saved while the
runtime ran then waited for a container restart. For the same reason the
launcher, on each in-app restart, recomputes the environment variables it
derived from the saved file (`docker.settings_environment`), leaving variables
the operator or the bundle set and every secret as they were, so a setting
that "takes effect after a restart" does so after the in-app restart.

Each process the launcher starts receives only the secrets it uses.
`docker/secret_env_vars.yaml` names, for every secret, the processes that
receive it, and `env_secrets.environment_for` removes the rest (with their
`<NAME>_FILE` forms) from each process's environment, including processes
restarted at run time. Third-party programs (`nats-server`, `openshell-gateway`,
`sealbox-server`, Postgres, the Photon sidecar) receive none of the runtime's
other secrets, and no secret is passed on a command line, which every process
can read. The reason is containment of accidental disclosure: a log line, an
error report or a program one process starts cannot reveal another process's
secrets. All processes still run as one Linux user, so the code sandbox, not
this filter, is what keeps agent code from reading other processes.

The list is YAML so each entry can carry a plain description (`about`), from
which `scripts/export_secret_env_docs.py` generates the Docker guide's tables.
Only `env_secrets.py` reads it, through a Pydantic model that refuses unknown
keys, unknown process names and bad `file` values. The container entrypoint
does not read secret files itself: every Python program it starts reads them
at startup (`env_secrets.materialize_secret_file_envs`), so the entrypoint only
runs `env_secrets.py check-container-env`, which refuses a container
environment that sets both `<NAME>` and `<NAME>_FILE`. That check covers the
container's own environment only, because the environments the launchers build
may hold a `team.env` value next to its file form on purpose.

Maintained images keep only compiled `.pyc` files
(`docker/strip_python_sources.sh`), so no program may be started by its `.py`
path. The container entrypoint finds its programs with `python_program_path`,
the Python launchers (`docker/run_bundle.py`, `docker/launch_headless.py`)
with `docker.python_entrypoints.resolve_python_entrypoint`, and the code
sandbox its helper in `custom_tools.code_sandbox`; each falls back to the
`.pyc`. The strip script's `required_entrypoints` lists every such program and
stops the build when one has no compiled file, and
`tests/test_docker_python_entrypoints.py` builds a stripped tree with that
script and checks that the launchers name programs only through the resolver
and that each one is listed. The build is where a packaging mistake has to
fail: one launcher call that named its `.py` file only logged a warning at
start-up, and nobody noticed it for several releases.

Before any agent creates a JetStream consumer, the launcher runs the
consumer report (`run_nats_consumer_preflight`,
`scripts/reconcile_nats_consumers.py --remove-lasting-agent-leftovers`). A
report that finishes exits 0 and logs its own findings, such as the work
stream nearing its consumer limit; a report that cannot run is one error,
`event=nats_consumer_preflight_not_run`, with a `reason`, so the two never look
alike. It changes one thing: it deletes the lasting agent mailbox and control
consumers that releases before 2026-11-19 left for started workers (owner id
not configured, no request open, older than an hour). The launcher holds the
instance's run lock and has started no agent, so none can be in use, and the
lead, the startup agents and the gateway, which start together, find room for
their first consumers. It deletes only when the lock is proven: on a file
system without locking an earlier run may still be alive, so it only reports
(`event=nats_consumer_preflight_report_only`). The lead's sweep then removes
those whose owner it can judge as gone by the liveness rule; the leftovers of
starts an earlier run left active it cannot judge there (those records are not
cleared without a proven lock), and they need the offline cleanup with the
runtime stopped. The check takes the lock as
an argument, so it cannot run before the lock is taken. Everything else it
only reports. Neither outcome stops
start-up, and agents report their own NATS errors. Making it a start-up gate
would let a slow or briefly unreachable NATS server, or an external server
that refuses consumer listing, stop the
whole team. Because start-up waits for it, the report's first connection fails
fast: nats-py retries a failed first connection about 60 times, two seconds
apart, even with `allow_reconnect=False`, so the report sets
`max_reconnect_attempts=1` (two tries per server; 0 would mean retry forever)
and records the server's own error from `error_cb`, since nats-py then raises
only a generic `NoServersError`. The launcher's 30-second limit stays as the
backstop for a server that accepts connections and stops answering. Long-running
services keep nats-py's retries, so they wait for a NATS server that is still
starting.

The Docker bundle can supervise NATS, optional PostgreSQL, the manager, startup
specialists, gateway, website, activity collector, secure broker, and execution
controller. A deployment can instead use external NATS, PostgreSQL, credential
stores, reverse proxies, and adapter hosts. Process separation and external
services require operators to supply the corresponding network and workload
identity controls.

Runtime logs, task history, execution digests, schedule telemetry, presence,
and anomaly records support diagnosis. The activity collector consumes curated
events into a separate read model. It does not route Tasks or treat manager
tables as its control plane.

### Moving a team to a new version

Releases may change storage without migrations, so a team moves to a new
version through a transfer file (`team_transfer`, `assistant_cli team export |
inspect | review | import | import-credentials | finish-import |
export-requested`; guide: `user_docs_source/team-transfer.md`).

- **Zero-host codec leaf and decoupled boundaries.** Wire format, ZIP container
  limits, Argon2id/BLAKE2b/SecretBox crypto, atomic private JSON writes,
  section summary catalog, version-upgrade dispatch, `/upgrade` export-request
  contracts, and the unfinished-import startup guard live in the
  zero-runtime-host leaf package `transfer_codec` (`transfer_codec.format`,
  `transfer_codec.container`, `transfer_codec.crypto`, `transfer_codec.errors`,
  `transfer_codec.private_files`, `transfer_codec.section_catalog`,
  `transfer_codec.versioning`, `transfer_codec.export_requests`,
  `transfer_codec.runtime_guard`). Neither `secure_tool_broker` nor
  `assistant_gateway` imports `team_transfer`. The credential broker owns its
  own `broker_credentials` record upgrade table
  (`secure_tool_broker.credential_transfer_api.BROKER_CREDENTIALS_UPGRADES`),
  while `team_transfer.broker_credentials.BrokerCredentialsSection` reads its
  schema version and readability check downward from the broker.

- **Owners export from chat.** `/upgrade` (owners only,
  `access_control.people.team_export_refusal`) opens the broker's export page
  (`secure_tool_broker.team_export_page`); the gateway never sees the
  passphrase. The page keeps the passphrase in broker memory and writes a
  request without any secret under `InstanceLayout.team_export_requests_dir`
  (`transfer_codec.export_requests`). The supervisor
  (`docker/launch_headless.py`, `TeamExportRunner`) takes it and starts
  `team export-requested` with its full environment, because only the
  supervisor holds the broker root (for the `operator` token) and every
  operator secret the export carries. That process collects the passphrase
  once through an operator-only `/v1/transfer/` route
  (`secure_tool_broker.defaults.TEAM_EXPORT_PASSPHRASE_ROUTE`) with a token
  for that one collection, writes the archive into
  `InstanceLayout.exports_dir` and reports the result to the page with the
  same token, so no other process can end the export; the gateway watches the
  page (`link_results.watch_team_export`) and posts the file, its parts and
  the next steps in the chat. The supervisor gains no listening socket:
  request files under `runtime/` stay its only way in, and a request proves
  nothing without the operator token. A request file is deleted before it is
  parsed, and every export error in the supervisor is logged without stopping
  the team. When an export process exits with an error without reporting
  (killed), the supervisor removes its half-written file and tells the page
  (`TEAM_EXPORT_ENDED_ROUTE`) with the child's process id; the broker ignores
  it once the export reported, or when it names another process than the one
  that collected the passphrase (the export process sends its own id when it
  collects). The page then says the outcome is not known and to check
  `exports/`, or, when the process never collected the passphrase, that
  nothing was exported (no file can exist without it). The launcher
  marks every process it starts (`TEAM_EXPORT_REQUESTS`), so a hand-started
  gateway points to the host command instead.
- **Only in private chats, only once per page.** `/upgrade` refuses unless
  the channel vouches that the chat is private
  (`GatewayActorContext.private_chat`: Telegram `private` chats, Discord DMs,
  Signal and Photon chats that are not groups, WhatsApp, Web Chat, the local
  CLI; unknown counts as not private), because the reply holds the page link.
  The broker keeps used pages and waiting passphrases in memory only; a page
  it rebuilds from its signed link after a restart
  (`sign_in_pages.SESSION_RESTORED_AFTER_RESTART`) never starts an export and
  tells the owner to run `/upgrade` again. One rule for every rebuilt page
  needs no store of used pages. The five-minute pickup limit is checked when
  the passphrase is collected, not only when the page is read.

- **Two pages, one review.** The operator's loopback page (`team review`,
  `team_transfer.review_web`) and onboarding's **Import a team export**
  (`team_transfer.onboarding_import`, mounted into
  `assistant_gateway.onboarding_web.server` through the
  `assistant_gateway.onboarding_web.extensions` port by
  `assistant_cli._onboard_web`, for an export copied into
  `InstanceLayout.import_dir`) both run `team_transfer.review_session`: the
  same selection, edits, schedule confirmation, validated digest and import,
  with readable record names from `team_transfer.titles` and section titles
  from `transfer_codec.section_catalog`. Each page decides who
  may call it: the loopback page by host and printed token, onboarding by the
  export's passphrase, which gives one browser tab a token sent only as a
  header. Onboarding also asks where secrets come from
  (`team_transfer.sections.DestinationChoices`), which wins over the carried
  `launch.secrets_source` in a first import only.
- **Credentials wait for the first start.** Only the running broker stores
  credentials and onboarding runs before it, so onboarding's import leaves the
  still-encrypted credential section, its encryption subkey (never the
  passphrase) and the signed manifest in
  `InstanceLayout.team_import_credentials_path` (`state/`, 0600). The
  handover is written before the unfinished-import marker is removed; a failed
  handover write keeps the instance unstartable. Private writes sync both the
  file and its directory entry. The launcher starts the broker, then waits for
  `team finish-import` (`build_finish_import_task`) before initializing agents
  or the gateway, so their first model or embedding lookup sees restored keys.
  The step stores the selection as `team import-credentials` does and notifies
  people and the exporting owner. Retryable broker record failures are retried
  within the startup window; exhaustion or a whole-request failure keeps the
  handover and stops startup. Completed credentials are skipped through the
  receipt on the next start. Terminal refusals are reported without retrying;
  the handover is deleted only when no retryable failures remain.
  Broker file-backed credentials, imported password-manager sessions and
  template files share an atomic private writer. Imports publish complete
  files exclusively, preserving a destination sign-in that appeared while
  the broker was checking it. Normal saves atomically replace complete files;
  a failed write leaves the old contents or no destination, so retries cannot
  mistake a truncated file for an existing credential. Owner-file exports
  exclude the writer's unpublished temporary files.

- **The file is the only contract between versions.** Each version exports its
  own state with its own repositories; no version reads an older database.
  Sections hold plain, versioned records with checked-in JSON Schemas
  (`data/schemas/team-transfer/v1`, a test fails when they drift). The manifest
  identifies persisted payload models and their owning sections. Frozen
  fingerprints in `data/schemas/team-transfer/section-contracts.json` detect
  payload changes for rigid sections even after schema regeneration: append a
  new version and converter rather than replacing an existing fingerprint. The
  `settings` section carries only changed leaf paths onto the destination's
  defaults and uses an append-only path ledger in
  `data/schemas/team-transfer/settings-contracts.json`
  (`team_transfer.settings_contract`), keyed by `settings/<version>`: adding
  an optional setting with a default (recorded with
  `scripts/export_team_transfer_schemas.py --record-settings-additions`) never
  forces a global `settings` integer version bump or branch collision, while
  removing, renaming, making required, or changing the schema of any recorded
  setting still fails contract checks until `SettingsSection.schema_version` is
  bumped, a converter is added, and a new version entry is appended with
  `--freeze-settings-baseline`. When `main` and a development branch (such as
  `release/0.10`, which uses `settings/18`) merge, adopt the append-only ledger
  on the development branch by recording its `settings/18` baseline in
  `settings-contracts.json` and removing `settings` from its strict
  `section_contract_digests`; until merged, `release/0.10` accepts `main`'s
  `agent.max_wait_minutes_*` records at `settings/9` and refuses the new
  `worker_pools` backoff records record by record without blocking the rest of
  the import. When `main` and a development branch both change a rigid section,
  the number `main` gave it keeps `main`'s meaning, because `main` ships first:
  each merge of `main` into the development branch keeps `main`'s fingerprint
  for that number (the development branch's own fingerprint for it is
  replaced), gives the development branch's section the next number above it,
  and reads `main`'s version through one conversion step. That merge also tests
  the development branch's own earlier shape of the number with a real import,
  since its pre-release exports may still exist. A version
  imports its own section versions and the ones the previous release exported,
  through one conversion step per section that changed since
  (`team_transfer.sections.SECTION_UPGRADES`, with `broker_credentials` steps
  owned locally in
  `secure_tool_broker.credential_transfer_api.BROKER_CREDENTIALS_UPGRADES`). This is the one deliberate
  compatibility layer. Steps are pruned by release: when a release ships, the
  steps from older releases' versions are deleted, and files from those
  releases are refused before anything is written. Refusal messages explain
  that moving an older export may require several import/export steps and
  point to the guide's release-specific paths. The guide owns these paths
  because section versions alone do not identify a suitable intermediate
  release.
- **Fresh first batch, same ids.** Import creates the instance (the same first
  steps as onboarding, `assistant_gateway.instance_secrets`) and keeps team,
  person, schedule and grant ids. Person schedules are signed again with the
  new gateway key. Chat sessions keep their keys, and each chat continues in
  the session that was current when the team was exported: the import saves
  sessions without switching chats and then gives each chat that has no
  current session its exported one (`team_transfer.schedule_writers`).
  Later batches require its receipt and the exact same signed
  export. Imported identities are skipped and existing destination records
  kept; a chat that already has a current session keeps it, and the plan
  lists the imported session that was current in the export. Account links
  match by team, owner, tool, and purpose (`access` v4, converting v3 exports
  on import; `gate_injections` travel inside the tool files in `team_tools` v1,
  while `settings` stays at v9), since a newer link has a new ID; a file
  holding two for one tool, owner, and purpose (from a store before the
  one-active-link index) has the older refused with the newer named. All
  active destination chat bindings, including removed people's, participate in
  collision checks through a separate read-only identity query.
  Noncredential batches hold an import lock and the supervisor's run lock;
  broker batches hold the import lock while the runtime runs. The process config
  loader checks the unfinished marker for every entry point. Failed later
  batches require a pre-batch backup restore: writers do not share a transaction
  across stores.
- **One planner, nothing silently dropped.** Every record is imported, imported
  with a note, or refused with a reason, checked with this version's own
  loaders and models; sections see what earlier sections accept, so a grant on
  a tool that is not imported is refused, not carried dead. `--dry-run` shows
  the same plan. Knowledge contributions that change an existing page require
  that page to be selected or already present. Link rows are checked against
  the selected or retained page's current text using the same link resolver as
  normal knowledge writes, so later batches preserve destination link edits.
- **Settings carry choices only**: the settings that differ from a freshly
  created configuration, so new defaults apply to everything else. Model
  control files likewise carry edits relative to bootstrap's rendered values.
  PostgreSQL writers use the destination's planned DSN; bootstrap preserves it
  for the next launch. Before the first write, validation resolves every actual
  database address through the normal storage resolvers, including the bundle's
  address and a separate activity database, and refuses occupied databases.
- **Private browser review.** `team_transfer.review` compiles selections and
  editable files into the existing section planners, shared by browser and CLI.
  Schedules travel as Markdown containing YAML and validate through the schedule
  model. IDs, ownership, routes and authorization provenance stay fixed.
  Confirmation binds to the exact submitted schedule text, without rereading
  a file an external editor could change; import binds to the
  validated review digest. Settings and memories are editable individually.
  The browser saves in request order, keeps later edits dirty, and discards
  validation responses from an earlier edit revision. Pending saves block import.
  The loopback aiohttp page uses shared appearance assets, a temporary header
  token, origin checks and no caching. It never renders secret values.
- **Read-only validation.** Destination snapshots use current exporters under
  `storage.read_only.read_only_repositories`. Constructors skip initialization
  and connections enforce read-only access, so review cannot add tables,
  backfill records or repair schemas. The shared memory planner rejects blank
  text after trimming, and schedule planning computes a next run with the store's
  timezone rules. Editable YAML errors show their location without repeating
  private input. These checks run before the unfinished-import marker is written.
- **Credentials stay with their owners.** A passphrase-derived key
  authenticates the manifest and encrypts secrets. Operator secrets from
  `team.env` travel encrypted in the file. The other sections are plain,
  signed JSON: anyone holding the file can read them, so pages and guides
  tell people to keep the file private rather than calling it encrypted. The broker's stored credentials are
  encrypted and stored again by the broker itself, through two routes only the
  `operator` caller (`access_control.caller_tokens`) may use; the command never
  holds those values.

Transfer confidence relies primarily on integration tests with real repositories
and HTTP routes, plus a process-level CLI/broker round trip. Parser tests and
frozen previous-section fixtures cover conversions and refused edits. PostgreSQL
and Sealbox acceptance require those services; file-store tests do not prove
their deployment behavior. Browser checks cover unsaved edits, confirmation
invalidation, selection changes and the validate/import sequence.

## Certificate trust

Certificate trust spans independent stores. Python certifi and uv use their
pinned patched bundles. Docker stages run the standard-library-only
`docker/distrust_compromised_roots.py` against Debian's system bundle and hashed
certificate directory. Photon applies the same DER SHA-256 list from
`data/security/distrusted_roots.json` through Node's default-certificate API
before importing Spectrum. This preserves other public and private roots;
explicit gRPC bundles bypass defaults and are checked separately at startup.
Photon refuses OpenSSL CA mode and custom OpenSSL default stores whose roots
Node cannot enumerate, rather than silently replacing an incomplete list.
Tests rebuild a real isolated Debian store, exercise OpenSSL verification, and
connect Node TLS through a temporary private CA. Image builds and a live Photon
account remain separate deployment checks.

## Where to look next

- [README.md](README.md) gives the product overview.
- [QUICKSTART.md](QUICKSTART.md) covers initial setup.
- [Feature guide](user_docs_source/features.md) describes user-facing behavior.
- [Configuration](user_docs_source/configuration.md) documents durable settings.
- [Docker deployment](user_docs_source/docker.md) covers containers, volumes,
  and networking.
- [Interactive app plugins](user_docs_source/interactive-app-plugins.md) covers
  external adapters.
- [Model providers](user_docs_source/model-providers.md) covers provider setup
  and provider-specific behavior.
- [Generated sites](user_docs_source/generated-sites.md),
  [skills](user_docs_source/skills.md), and
  [tools](user_docs_source/tools/index.md) cover the extension points.
- [config.example.yaml](config.example.yaml) is the generic configuration
  contract.


### X and Hugging Face tools

Both Docker images include `xurl` and `hf`, with matching agent skills.
Credentialed operations use the secure tool broker and the account linked to
`cli:x` or `cli:huggingface`. X token refresh state follows the configured credential store;
private HF artifacts use temporary broker storage and bounded transfer results.
See the [operator guide](user_docs_source/hub-cli.md) for supported actions and setup.

### Local build infrastructure

CI runs on a labeled self-hosted Linux runner, including the WSL 2 build host shared with desktop development. Test services use unique ownership labels and dynamically allocated loopback ports. Installed runner hooks reclaim job state after action post steps and recover abandoned work before admitting another job. Runtime data is outside that ownership boundary. See [Local CI](docs/LOCAL_CI.md).

## Visual workflow coordination

The [visual workflow guide](ACCESS_WORKFLOWS.md) describes the user and agent
contract. A workflow is a view over access requests: each step names the kinds
of staged change and the tools (with a level) it needs, checked against the
tool catalog. `custom_agents.access_workflows` owns plans, progress and the
link from each access or change request to its step. The link is made when the
request is stored, through the `RequestWatcher` port of
`access_control.requests`, so the access model never imports workflow code; a
delegated worker's request reaches its parent's step only through the shared,
verified signed task context. `storage.access_workflow_repository` persists
plans with versions and events. The gateway's workflow page
(`assistant_gateway.access_workflows_page`) reads each request's current status
from the access store and decides through the access Inbox. A denied request
closes its step, and a new request that only that step covers is refused.
`request_access_workflow_approvals` submits one change request per staged
change and pauses once; `apply_change` finds each approval by its change id.
The graph neither executes commands nor grants access.

A task cannot finish while its workflow has unfinished steps
(`custom_agents.access_workflow_runtime`). Its first final answer for each
saved state of the steps is held back, and the task is queued at the front
with a continuation note, so it runs again at once. A repeated answer without
progress raises `WorkflowCompletionRefused`, a `TurnActionRefused`: the outbox
records the action failed without model recovery (each recovery turn records a
new batch, so the per-batch recovery limit never ended such a loop), and the
failed-turn path fails the task and sends the person a plain statement
followed by the agent's last reply, labelled as given before the open steps
were finished. Notices never quote that reply; a short preview of each held
answer stays in the task's history. Rationale: on 2026-11-14 the end-of-turn
handling marked such a held task WAITING, which removed it from the queue, so
it stopped for good and the person's later messages were never read.

Local scheduled tasks use database claims and durable run records. A separate
runtime loop starts needed local workers without a TeamArchitect model turn.
The default startup policy covers the specialist types that ship with
Universal Agents; tool and credential access remain separate. Memory-review timers
target MemReviewAgent after the explicit one-time upgrade described in
[user documentation](user_docs_source/scheduled-workers.md).
