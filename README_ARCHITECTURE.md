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
          +----> replies and control; signed agent and host records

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
control messages, and the signed records of which agents and hosts are live, but
they are not the business-state, authorization, or credential database.

## Component ownership

| Component | Owns |
| --- | --- |
| Assistant gateway | Canonical user identity, human channels, sessions, accepted requests, attachments, presentation history, and delivery |
| `TeamArchitect` | Root Tasks, Plans, Objectives, schedules that require reasoning, delegation, recovery, and final synthesis |
| Specialists | One assigned Task and its model and tool loop |
| NATS and JetStream | Typed message delivery, shared worker queues read by pull consumers, routing, redelivery, control, and the signed agent and host records |
| Domain repositories | Durable workflow, conversation, memory, authorization, gateway, and execution state |
| Secure tool broker | Credential catalog, secret-free references, credential hydration and use, external provider access, and redaction. It always runs: every credentialed tool call (web research, GitHub, Google, Hugging Face, X, MCP servers) goes through it, so no setting turns it off |
| Execution controller | Immutable code revisions, deterministic jobs, fenced attempts, and managed-service reconciliation |
| SSH session broker | Pinned remote targets, broker-owned connection material, interactive PTYs, and bounded transcripts |
| Activity collector | A separate read model for progress and operational views |
| Trusted catalogs | Agent definitions (with their default catalog tools), prompt fragments, the tool catalog, credential templates, and approved runtime metadata |

Several components may run in one process or container. Co-location does not
transfer ownership or create a new authority path.

### Typed role interfaces and state holders

Runtime helpers, coordinators, and tool providers depend on narrow `typing.Protocol`
role interfaces defined in `ua_kernel.agent_roles` (`agent.py`, `task_manager.py`,
`host.py`) instead of reading private attributes directly off `UniversalAgent`,
`TaskManager`, or `AgentProcessHost`. Every Protocol in `ua_kernel.agent_roles` has
at most 10 combined own and inherited members, zero leading-underscore names, and
zero imports from higher project packages.

Component-owned mutable state lives in dedicated `slots=True, repr=False` state
holders rather than private fields on the facade classes:

- `UniversalAgent` (`custom_agents.agent_runtime_state`): `stores`
  (`AgentStoreRegistry`), `pending_work` (`AgentPendingWorkState`),
  `turn_execution` (`AgentTurnExecutionState`), `strands_runtime`
  (`AgentStrandsRuntimeState`), `protocol1` (`AgentProtocol1Collaborators`),
  `worker_pool_state` (`AgentWorkerPoolState`), and `runtime_housekeeping`
  (`AgentRuntimeHousekeepingState`), excluded from `repr()` and `model_dump()`
  so logs and serialized payloads never leak clients or stores.
- `TaskManager` (`storage.task_runtime_state`): `lifecycle_callbacks`
  (`TaskLifecycleCallbackRegistry`, isolating callback errors across archive,
  custody-confirmed, terminal, and release hooks) and `archived_lineage`
  (`ArchivedLineageCache`, an in-process bounded cache that survives snapshot
  restore and adoption merge), alongside public `db_path`, `logger`, and
  coordinator interfaces.
- `AgentProcessHost` (`ua_kernel.agent_roles.HostRuntime`): public lifecycle
  events and loop-marshaling methods (`joined_event`, `stop_event`,
  `drain_started_event`, `run_on_host_loop`, `loop`, `team`, `register_blob`,
  and `blob_store_handle`).

`tests/test_runtime_architecture_boundaries.py` enforces zero external access to
declared private fields on these three owners (`test_r1_external_private_field_access_ratchet`),
freezes remaining
pre-existing dynamic/undeclared private attributes and dynamic-name lookups on owner
receivers shrink-only (`test_dynamic_owner_private_attr_ratchet`), enforces canonical
ownership for moved helpers (with zero non-owner imports or `__all__` re-exports in
production or tests), and enforces **zero** package cycles, **zero** module cycles
(`MAX_ALL_IMPORT_MODULE_SCCS == 0`), and **zero** upward cross-layer imports across
the layer order in `tests/layer_order_map.py` (`FROZEN_UPWARD_DP_EDGES == frozenset()`).
Static conformance of the real facades, holders, and cross-layer port adapters is
checked under `mypy --strict` in `tests/test_ua_kernel_agent_roles.py` and
`tests/port_conformance_check.py` (via `scripts/check_port_types.py`).

### Cross-layer ports and fail-closed startup wiring

Cross-layer dependencies flow strictly downward through narrow `typing.Protocol` ports
(each capped at 10 combined members, zero private names, single implementer layer)
backed by fail-closed `PortSlot` instances (`ua_kernel.port_slot.PortSlot`). Shared
lower-stack ports live in `ua_kernel.ports`; consumer-layer ports live at the lowest
layer that can name their concrete contract/storage/config types (`access_control`,
`secure_tools._ports`, and DP9c modules
`custom_agents.{_agent_service_ports,_coordination_ports,_task_runtime_ports,_ports}`).
Pure stateless rules move downward directly (for example `storage.team_custody_rules`,
`runtime_settings.cutoff_waiting_rules`, `ua_kernel.tool_action_keys`,
`access_catalog.skill_manifest`) rather than sitting behind runtime ports, while
mutable module state and OS-process execution never cross layers (enforced by AST
guards across `ua_kernel/`, `custom_messages/`, and `FROZEN_OS_PROCESS_EXEC_MODULES`).

Every process entry point binds its required adapters lazily per `ProcessKind` at
startup through `runtime_wiring.bootstrap` (DPc composition root, above all library
packages and never imported by them) and ends with `assert_ports_wired(ProcessKind.*)`
so the broker stays isolated from upper-layer packages, the installation authority
keeps heavy upper-layer packages out at startup (loading `custom_agents.agent_catalog`
lazily only on catalog reads), and any missing binding fails startup synchronously
before NATS subscriptions, HTTP servers, or worker pools start
(`tests/test_runtime_port_wiring.py`).

### Core runtime decomposition (custody state machine, Protocol 1 work bridge, and `MessageEnvelope`)

Three core runtime boundaries are separated so state transitions, message routing,
and persistence remain independently testable without SQL or NATS coupling:

- **Pure custody transition state machine (`storage/team_custody_fsm.py`):**
  All claim, handback, and reassignment decision rules (fencing tokens, idempotent
  replays, withdrawal and terminal refusals, takeover handoffs, and transaction
  commit/rollback/replay directives) live as pure, side-effect-free functions
  (`decide_claim_transition`, `decide_handback_transition`,
  `decide_reassign_transition`) verified by exhaustive transition-table tests
  (`tests/test_team_custody_fsm.py`). `storage/team_custody_repository.py` keeps the
  canonical public constants/types and executes the returned plans inside its
  SQLite/PostgreSQL transactions with unchanged table schemas and stored rows.
- **Decomposed Protocol 1 work bridge (`custom_agents/protocol1_work_bridge/`):**
  `build_agent_protocol1_work_bridge()` in `custom_agents/protocol1_work.py` is a
  thin composition factory (`<= 200` lines) wiring five focused collaborator
  classes plus a pure leaf helper module:
  - `AgentBridgeHostContext` (`context.py`): host/repository/lock setup, read-only
    `blob_store`, topology/lead resolution, and bridge binding;
  - `AgentBridgeOutboundCoordinator` (`outbound.py`): outbox lifecycle, attachment
    loading, timeout/compensating handbacks, `custody.decide` / `access.withdraw`
    sends, and expiry routing;
  - `AgentBridgeSetupAndEscalationHandler` (`setup_escalation.py`): pending setup
    requests, `task.answer` / `question.closed` validation, worker questions, and
    credential/tool-setup results;
  - `AgentBridgeInboundWorkHandler` (`inbound.py`): `task.request` admission under
    the shared per-task lock, deferred pool-root tracking, delegated results, claims,
    handbacks, reports, progress, and accounts;
  - `AgentBridgeControlHandler` (`control.py`): `Protocol1ControlCoordinator` and
    `Protocol1CustodyCoordinator` ownership plus control/steering/cancellation and
    custody lifecycle callbacks.
  `AgentProtocol1WorkBridge` exposes read-only `blob_store`, `outbox`,
  `reconnect_barrier`, and `current_team_view_reader()` public accessors, while
  bridge-owned agent state lives on typed fields of `AgentProtocol1Collaborators`
  (`agent_host`, `control_coordinator`, `pending_setup_requests`, `default_edge`,
  `gateway_route_cache`, `reconnect_barrier`) and `AgentStoreRegistry`
  (`team_custody_repository`) rather than dynamic private attributes on
  `UniversalAgent`.
- **`MessageEnvelope` audit (`custom_messages/contracts/envelope_v1.py`):**
  Protocol 1 NATS/JetStream wire traffic uses typed `contracts/messages/v1/` bodies
  exclusively (`custom_messages.wire.*`); zero modules in `custom_transport/`,
  `protocol1_durable/`, `team_services/`, or `installation_authority/` import
  `MessageEnvelope` (enforced by test). Dead-letter streams may still hold legacy
  `MessageEnvelope` copies from earlier releases, and
  `custom_transport.protocol1.dead_letters` reads them as raw dicts for
  person-departure clean-up. `MessageEnvelope` stays intentionally as the
  in-process runtime message container across `assistant_gateway/` and `custom_agents/`
  and as the persisted JSON payload format in `agent_deferred_messages.messages_json`
  and `gateway_deliveries.payload_json`, so the current release still reads envelopes
  stored by 0.9.x and earlier 0.10.x releases without schema churn.

### Single-writer SQL table ownership and shared storage helpers

Every production SQL table has one owning module in `storage/` for table creation and
all literal writes; non-owner writes are limited to the four pinned exception kinds
below (whose dynamic `DELETE` and departure hold-restore exceptions still delete from
or restore into tables owned by other modules, including `completed_tasks`,
`objectives`, `plans`, `conversation_*`, `execution_run_attempts`, and
`memory_review_jobs`, alongside `access_*`, `knowledge_*`, `pinned_memory_*`, and
other tables; see `_ALLOWED_DYNAMIC_BULK_DELETER_TABLES` in
`tests/test_runtime_architecture_boundaries.py` and `_HOLDABLE_TABLES` in
`storage/person_departure_repository.py` for the full per-module lists).
Multi-table workflows that must commit or roll back in one transaction — including
manager row retention (`storage/manager_retention.py`), execution retention
(`storage/execution_retention.py`), history clean-up
(`storage/history_cleanup_repository.py`), memory-review clean-up
(`storage/memory_review_cleanup_repository.py`), person departure
(`storage/person_departure_repository.py`), owner-scope reconciliation
(`storage/durable_owner_scope_repository.py`), runtime snapshot maintenance
(`storage/runtime_snapshot_maintenance.py`), and single-user-to-multi-user owner
migration (`storage/multi_user_owner_migration.py`) — call explicit
`*_in_tx(conn, dialect, ...)` commands exported by each table's owning repository
inside the caller's existing transaction. Those commands never commit, roll back, or
open nested transactions, and each documents the caller's locking precondition.

Key ownership boundaries and guarded exceptions enforced by
`tests/test_runtime_architecture_boundaries.py::test_single_writer_sql_table_ratchet`:

- **Dedicated `agent_deferred_messages` owner (`storage/deferred_messages_sql.py`):**
  Owns table creation, schema upgrades (`begin_schema_setup`, `ensure_column` for
  `team_id` before indexes), and every SQL read/write for `agent_deferred_messages`,
  leaving `storage/runtime_custody.py` as pure SQL-free custody types so
  `storage/runtime_state_repository.py` and `storage/schedule_repository.py` share
  deferred-message custody checks without an import cycle.
- **Consolidated gateway state (`storage/gateway_state_repository.py`):**
  Owns gateway sessions, requests, owner-migration updates
  (`assign_unowned_gateway_rows_in_tx`), and Web Chat agent trails
  (`record_request_agent`, `rebuild_thread_trail`) in one module.
- **Zero multi-writer tables (`FROZEN_MULTI_WRITER_SQL_TABLES == {}` and
  `FROZEN_IMPORTED_CONST_MULTI_WRITER_TABLES == {}`):**
  Literal SQL writes, local or imported `{CONST}` writes, `.format(...)`, `%`, and
  string-concatenation SQL writes are all scanned, and every persisted table has a
  single owning writer module (`storage.change_ledger` owns `change_requests`,
  `storage.operation_outcomes` owns `protocol1_operation_outcomes`, and
  `storage.coordination_repository` owns the five coordination tables).
- **Pinned narrow exceptions:**
  - `_ALLOWED_UPGRADE_SQL_WRITERS == frozenset()`: zero one-time upgrade SQL
    writer exceptions remain after the `0.9 -> 0.10` upgrade modules retired in
    `0.11`.
  - `_ALLOWED_DYNAMIC_BULK_DELETERS` permits `DELETE`-only bulk clean-up sites in
    `history_cleanup_repository`, `manager_retention`, `person_departure_repository`,
    and `retention_runner`, pinned by exact `(module, "DELETE", call_site_count)` and
    exact allowed target table sets.
  - `_ALLOWED_DYNAMIC_HOLD_RESTORERS` permits the single hold-restore `INSERT` in
    `storage/person_departure_repository.py`, which checks every restored row against
    the `_HOLDABLE_TABLES` allowlist at runtime, leaves refused rows intact in
    `person_held_rows` for operator review, and reports any un-restored count in
    `PersonWorkOutcomeV1.problems` (`custom_agents/person_departure_runtime.py`).
  - `_ALLOWED_OWN_TABLE_DYNAMIC_SQL_WRITERS` pins exact `(module, verb, call_site_count)`
    entries for modules whose dynamic SQL writes only the tables they create (or a
    companion schema module such as `storage.change_ledger_schema`), plus
    `storage.db_locks` lease tables (`storage.change_ledger`, `storage.db_locks`,
    `storage.execution_control_repository`, `storage.gateway_state_repository`,
    `storage.knowledge_repository`,
    `storage.thread_record_sql`, `storage.work_ledger_sql`). Own-table helpers that
    accept a table parameter (`_put_immutable`, `import_rows`) must validate the
    parameter against an allowlist constant before executing SQL and must not
    reassign the parameter.

Shared storage infrastructure under `storage/` eliminates duplicated SQLite/PostgreSQL
boilerplate while keeping both backends, every `ensure_*_schema` and `ADD COLUMN`
step, and SQL dialect behavior intact (all checked under strict mypy by
`scripts/check_port_types.py`):

- **`storage/sql_dialect.py`:** `SqlDialect` (`SQLITE`, `POSTGRES`, bind markers,
  `placeholders`, `for_update`, `for_share`, `for_update_skip_locked`, `text_bytes`,
  `contains`, `json_text_field`), `table_exists` (using `pg_catalog.pg_class` with
  `to_regclass(%s) AND relkind IN ('r', 'p')` on PostgreSQL so lookups follow the
  connection's `search_path` and match only real or partitioned tables),
  `begin_row_claim` (`BEGIN IMMEDIATE` on SQLite; no-op on PostgreSQL so worker
  claims rely on `FOR UPDATE SKIP LOCKED` without a store-wide advisory lock),
  `is_integrity_error`, and `pg_advisory_xact_lock`.
- **`storage/repository_base.py`:** `SqliteRepositoryMixin`, `PostgresRepositoryMixin`,
  `DualBackendStore`, and `create_backend_repository`, preserving each repository's
  exact `row_factory`, `defer_flush`, PostgreSQL `write_lock_key`, read-only startup
  behavior, and capability checks.
- **`storage/row_codecs.py`:** Explicitly named timestamp, JSON, and batching codecs
  (`as_utc`, `utc_now_iso`, `iso_utc_fixed`, `opt_iso_utc_fixed`, `parse_utc`,
  `parse_utc_naive_local`, `opt_parse_utc_naive_local`, `parse_utc_str_optional`,
  `json_dumps_sorted`, `json_dumps_compact`, `json_dumps_compact_unicode`,
  `json_loads_dict`, `chunks`). Distinct wire and storage formats — fixed-width
  `%Y-%m-%dT%H:%M:%S.%fZ` versus variable-width `isoformat()`, naive-as-UTC versus
  naive-as-local parsing, and ASCII-escaped versus raw-UTF-8 JSON — are kept separate
  so stored ordering and content digests never drift.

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
production code creates a deliver group, subscribes to NATS outside the adapter
and the protocol 1 kernel, or uses a raw NATS handle (publishing, requests,
key-value and object-store buckets, streams, consumers) outside the modules it
lists (`NATS_CLIENT_MODULES` in `tests/test_runtime_architecture_boundaries.py`).
Protocol 1's request/reply and key-value calls live in `custom_transport.protocol1`
rather than in the adapter: they sign and verify frames and records, which the
adapter knows nothing about, and the list keeps them, the adapter and the topology
code the only places that reach NATS directly (plan 13B.6). Agents learn who is
live on their team from the team's signed agent records ("Agent records and who
is live", "Agents asking each other"), not from presence messages: a record says
an agent is live only while its host keeps reporting, so an old message can no
longer make a stopped worker look alive. The gateway follows its team and its lead from
the same records ("The gateway follows its team"), and the presence stream, the heartbeat
and the broadcast subject were removed in step 7d.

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
The shared action instructions in `ua_kernel/agent_instructions.py` allow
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
- **Authority-owned pull consumers.** The installation authority creates and
  reconciles every protocol 1 JetStream stream and pull consumer (`UA1_PART_<team>~<p>`,
  `UA1_POOL_WORK_<team>`, `UA1_EDGE_WORK_<team>`, `UA1_TEAM_WORK_<team>`,
  `UA1_DLQ_<team>`, and `OBJ_UA1_BLOBS`); `PullRunner`
  (`custom_transport/nats_pull.py`) binds only to existing authority-owned pull
  consumers. The pre-protocol-1 `<PREFIX>_WORK` / `<PREFIX>_DEAD_LETTER` streams,
  per-process consumer creation/recreation, `worker_consumer_cleanup.py`,
  `nats_consumer_reconciler.py`, and `scripts/reconcile_nats_consumers.py` were
  removed in Phase 3 Step 10.
- **One message never stops a receiver.** A message the receiving release cannot
  read or whose handling fails is set aside into `UA1_DLQ_<team>` through
  `DeadLetterSetter` (`custom_transport/protocol1/dead_letters.py`) and reported to
  administrators by `DeadLetterService` (`team_services/dead_letters.py`). A protocol 1
  receive loop that ends anyway is not restarted: it is logged
  (`event=nats_pull_loop_stopped`), recorded on the adapter/gateway runtime via
  `record_stopped_receiver`, and shown as a problem on the Status page
  (`custom_transport/dead_letters.py`), which notifies administrators. A loop
  that ends because the connection closed for good logs
  `event=nats_pull_connection_closed` instead, and the process exits (see
  [NATS connection outages](#nats-connection-outages)).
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
- **One holder per task (protocol 1 team-services custody, Steps 7a–7b).**
  Delegated tasks to named agents (`work.agent.<agent>`) and worker pools
  (`work.pool.<type>` on `UA1_POOL_WORK_<team>`, with no authority token on the
  pool frame and the signed root-task token on its copy-first `work.team` copy,
  Decision 43), along with delegated outcomes, reports, questions, answers,
  stops, steering, and handbacks (`task.result`, `task.report`, `task.question`,
  `task.answer`, `task.progress`, `task.account`, `task.stop`, `task.steer`,
  `task.handback`), travel exclusively on signed protocol 1 frames
  (`custom_agents/protocol1_delegation.py`, `custom_agents/protocol1_control_work.py`,
  `custom_agents/protocol1_work.py`). `team_services` is the single authority
  for task custody in `team_services_task_custody` (`storage/team_custody_repository.py`,
  `team_services/custody.py`, with row locking via `BEGIN IMMEDIATE` /
  `SELECT ... FOR UPDATE`), withdraws unclaimed messages from
  `UA1_POOL_WORK_<team>` and partition streams on `task.stop` (Decision 53,
  `team_services/stream_withdrawal.py`, answering racing claimants with
  `custody.moved(reason="withdrawn")`), handles gone-holder custody takeover
  via `custody.decide` on `svc.team` (`team_services/custody_operations.py`,
  enforcing custody windows + clock tolerance and host liveness, emitting
  `custody.moved(reason="adopted_elsewhere")` to the former holder and
  `custody.confirmed(reason="reassigned")` to the new holder), and writes and
  reconciles all five signed `UA1_TEAM_VIEW_<team>` entry types (`roster`, `task`,
  `request`, `objective`, `topologies`; `team_services/team_view.py`), watched by
  agents for person-scoped turn digests (`custom_agents/team_view_reader.py`) and
  by the gateway for holder checks and offline cached status fallback with
  writer-bounded cache age (`assistant_gateway/team_view_tasks.py`).
  Hosts admit protocol 1 tasks locally with `awaiting_custody=True`, emit
  `task.claimed`, wait for `custody.confirmed` (carrying `custody_token`,
  `custody_window`, and for pool work the verified `AuthorityToken`) before
  starting the first model turn, drop losing claims on `custody.moved`, and
  emit `task.handback` (`disposition="not_started"`, omitting `custody_token`)
  if confirmation never arrives within `ack_wait_seconds`
  (`custom_agents/protocol1_custody_runtime.py`). Lead-to-holder steering
  (`hold`, `guidance` with `UA1_BLOBS` attachments and `replied_message`, and
  `release`) travels exclusively via signed `task.steer` frames on
  `work.control.<holder>`, while lease-loss and contract-drain/handover
  handbacks travel exclusively via signed `task.handback` frames (redispatched
  with `body.reassignment` and supporting settled 0.9 handbacks with >32-char
  agent ids per Decision 105). `team_services`, hosts, and the gateway
  (`assistant_gateway/team_view_tasks.py`, `assistant_gateway/protocol1_work.py`)
  enforce holder and `custody_token` checks and refuse non-holders with signed
  `delivery.refused`. `custom_agents/worker_pool_controller.py` inspects
  `UA1_POOL_WORK_<team>` solely through generated `CONSUMER.INFO` grants
  (`protocol1_pool_queue_state`) without `STREAM.MSG.GET` or consumer creation.
  Legacy `runtime_task_custody` host reads/writes and moved Step 7b legacy
  wrapper paths (`WorkerTaskHandbackV1`, non-operational agent-to-agent
  `ControlInstruction`/`TaskSteering`) are removed (the one-time `0.9 -> 0.10`
  `runtime_task_custody` migration ran in `0.10` and retired in `0.11`).
- **Incremental snapshot takeover and lost-custody handling.** When a
  replacement starts for a gone holder, it leaves the gone holder's
  `active_task_runtime` row intact until `team_services` approves each task via
  `custody.decide` and then adopts approved tasks incrementally
  (`custom_agents/runtime_recovery.py`, `custom_agents/task_manager_runtime_snapshots.py`).
  If a former holder judged gone continues running and saves after one or more
  of its tasks moved elsewhere, the store refuses the save with
  `RuntimeCustodyLost` naming the moved task IDs: the former holder drops only
  the moved tasks from memory, stops their running turns and delegated subtasks
  without a cancellation record, withdraws access requests they waited on, and
  retries saving the tasks it still holds (`custom_agents/custody_loss.py`,
  `event=task_custody_taken_over`). A replacement taking over a gone worker's
  saved work leaves out tasks another live holder owns or any agent already
  finished, together with those tasks' delegated records whose workers are told
  to stop (`orphaned_subtasks.stop_left_out_delegations`). A second snapshot
  conflict on the agent's own saved work stops startup
  (`RuntimeRecoveryStartFailed`) rather than silently overwriting saved state.
  Every delegation gets a generated task id, never one the model chose, so a
  new task can never look like a copy of an earlier one.
- **Guaranteed task archival and exactly-once terminal effects.** All three
  terminal transitions (`fail_task`, `cancel_task`, `complete_task`) share one
  engine (`custom_agents/task_manager_terminalization.py`) backed by a
  task-scoped `TaskTerminalizationRecord` persisted atomically alongside the
  terminal state in `RuntimeSnapshotV3.terminalization_records`. Each
  post-transition effect (errors, history, activity, recovery merge, plan-step
  merge, objective finish, objective review, and archive) runs in isolation with
  store-level idempotency (`entry_written_by_this_task`, keyed plan-step and
  recovery merges and `RESUME_TASK` actions that never revert a completed plan
  step, Objective review `event_log` dedup plus durable `OBJECTIVE_REVIEW`
  completion persistence before archival, lineage-scoped deterministic terminal
  activity ids, recomputed `COMPLETED` AAR batches, and lineage-scoped
  `archive_id` dedup on `completed_tasks`) so partial failures or restarts never
  duplicate retries, resumes, history, activity, objective reviews, or archive
  rows, and `completed_tasks` remains the final seal; archiving a parent first
  finishes or detaches any delegated subtask holding its own pending record so
  child archive rows are never lost silently. Async callers handle post-save
  errors through `custom_agents/task_terminalization_runtime.py` (with
  synchronous manager-side helpers in `custom_agents/task_manager_terminalization.py`
  reporting the real archive state), keep `FAILED` tasks whose requester expects
  a reply unarchived until `requester_notified` is saved (bounded by the spaced
  retry policy: 30s minimum spacing, at least 5 spaced attempts and 300s
  elapsed, with a reference-counted in-flight reply guard and `Task.failure`
  saved before `run_fail_task` so retried replies preserve provider-limit
  reasons), record `turn_finalized` so retried failure replies do not re-run
  conversation finalization or context `after_turn` hooks, and finish archival
  once the reply is recorded. On Protocol 1, failure replies forward valid
  `custody_token` values and adopted unnotified `FAILED` tasks stay
  `awaiting_custody` until `team_services` confirms or resolves custody
  (bounded strictly from `awaiting_custody_since` with its own attempt counter
  and recording a drop watermark + reply metadata so a late `custody.confirmed`
  emits a closing result — including a cancelled `task.result` rather than
  `task.handback(not_started)` when `task.stop` arrived before custody
  confirmation — instead of buffering forever): takeover preparation
  (`runtime_recovery.py`), startup rearm and confirmation timeouts
  (`protocol1_custody_runtime.py`, reusing `can_drop_protocol1_task`'s sequence,
  token, and confirmation guards so stale `custody.moved` frames or late
  refusals never drop a held terminal task), custody recovery guards
  (`storage/runtime_state_repository.py::allows_unarchived_terminal_recovery`),
  and terminalization sweeps check `team_services_task_custody` and
  `runtime_task_cancellations` so a row closed in any terminal state for this
  lineage or bearing a cancellation tombstone is kept across restore and
  archived without sending a reply, while a `STATE_CLAIMED` row held by this
  agent (including `stop_requested`) confirms locally via
  `confirm_protocol1_custody_from_row`/`derive_protocol1_custody_confirmation_from_row`
  and delivers one failure reply to close the row. Startup recovery (before
  re-queuing waiting roots) and periodic scheduler passes send any pending
  failure replies and finish remaining records without touching terminal
  delegated subtasks held by a live parent. Workers holding pending records count
  as holding work for idle/drain exits (`contract_drain.holds_work` and
  `lease_loss_wind_down` remaining-id tracking without re-arm loops) and
  orphaned-work takeover, and lease-loss wind-down runs a final finishing pass
  before exit. Upgrade note: because `RuntimeSnapshotV3.terminalization_records`
  is the sole sweep trigger, terminal tasks (`failed`, `completed`, `cancelled`)
  left unarchived by an earlier version without a `TaskTerminalizationRecord`
  are not swept or migrated automatically on restart, but recovery preserves
  them (including when `team_services_task_custody` is already closed for this
  lineage or a cancellation tombstone exists) instead of dropping them without
  archiving. To find them, inspect `active_task_runtime_records` for rows with
  `section = 'tasks'` in a terminal state that have no matching
  `section = 'terminalization_records'` row (and are not delegated subtasks
  listed in `section = 'subtask_to_parent_map'`); to finish and archive one while
  its owning agent is stopped, run
  `python strands_main.py --fail-runtime-task <task_id> --owner-agent-id <owner_agent_id>`.
  Downgrade note: an older binary's `assemble_snapshot`
  (`storage/runtime_snapshot_layout.py`) reads only the `MAP_SECTIONS` it knows,
  so it silently ignores `terminalization_records` rather than rejecting the
  snapshot, and its next full save deletes those rows; moreover, older binaries
  exclude and drop unarchived terminal tasks whose team custody row is already
  closed (`ALREADY_FINISHED`) without archiving them, so drain or finish
  pending `terminalization_records` before rolling back to an older binary (any
  remaining tasks whose custody row is still open can be finished with
  `--fail-runtime-task` after upgrading again).
- **Single-task runtime snapshot writes** (`custom_agents/task_manager_runtime_snapshots.py`,
  `storage/runtime_state_repository.py`). `RuntimeSnapshotV3` rows are stored split
  into a compact header (`active_task_runtime`) and per-record rows
  (`active_task_runtime_records`). Audited single-task call sites in `TaskManager`,
  `TaskManagerTerminalizationMixin`, and `task_message_runtime` (plan-summary updates,
  post-query activity saves, Protocol 1 custody updates, pre-archive `archive_id`
  writes, terminalization progress updates, and admitted-root attachment updates)
  pass `single_task=True` to `_persist_runtime_state`, which routes through
  `save_task_runtime_task` so unrelated task histories are not re-serialized. A site
  may opt into `single_task=True` only when every unsaved change since the last save
  is confined to `tasks[task_id]`, `terminalization_records[task_id]`, or newly
  inserted/updated entries in `task_to_plan_id`, `task_to_objective_id`, or
  `plan_to_objective_id` (audited sites are pinned by an AST test in
  `tests/test_runtime_snapshot_contract.py`). Before each single-task write,
  `RuntimeSnapshotCoordinator` compares cached digests of the storage header and all
  18 `MAP_SECTIONS`; unexpected drift logs `WARNING` with
  `event=single_task_save_fell_back` (naming the section and, for
  `terminalization_records`, `drifted_task_id`) and falls back to a full
  `save_task_runtime` write, and any failed save clears the cached digests so the
  next save takes the full path. `UA_VERIFY_SINGLE_TASK_SAVES` is a test-only switch
  enabled in `tests/conftest.py` (not an operator configuration setting) that reads
  back every single-task save and fails the test on any divergence from a full
  snapshot capture.
- **PostgreSQL connection pool** (`storage/postgres_connection.py`,
  `PostgresConnection`, `connect_postgres`, `close_postgres_pools`):
  `PostgresConnection` reuses native `psycopg.Connection` handles through a
  process-local, stdlib-backed non-blocking idle pool. Pooled connections must
  carry no session state, and session-level advisory lock connections
  (`storage/db_locks.py`, `PersonDepartureRepository`, `ObjectiveRepository`)
  open with `connect_postgres(..., pooled=False)` so they are never pooled and
  closing them always terminates the PostgreSQL session immediately; releasing a
  wrapper also replaces its inner handle with a closed stand-in so a closed
  wrapper can never touch a parked or re-checked-out connection. Checkout never
  blocks: when an idle connection is available for the DSN it is reused (LIFO)
  after verifying idle TTL (45s), local health (`closed`/`broken`/IDLE
  transaction status), and a `SELECT 1` + rollback ping when idle at least 5s
  or when a zero-timeout socket readability poll detects pending server input /
  EOF (closing and transparently replacing stale connections on failure);
  otherwise a fresh connection is opened immediately with
  `prepare_threshold=None` so pooled sessions do not accumulate server-side
  prepared statements. On clean release, healthy IDLE `psycopg.Connection`
  instances reset `read_only=None` (restoring the server/DSN default) and park
  up to 1 idle connection per DSN and 4 total across all DSNs (evicting the
  globally oldest idle connection when the total cap is reached); excess,
  dirty, exception-exit, or non-psycopg test double connections are closed
  immediately. Bundled PostgreSQL starts with `-c max_connections=200` in
  `docker/run_bundle.py`, and `validate_postgres_connection` uses `pooled=False`
  so startup health checks never park an idle connection. A daemon timer
  closes expired idle connections after 45s even when a process goes quiet (and
  stops once the pool is empty). Forked children reset the pool lock-free
  (`os.register_at_fork`) without closing parent sockets, `atexit` and
  `docker/run_bundle.py` close idle handles before bundled PostgreSQL shutdown,
  and `tests/conftest.py` calls `close_postgres_pools()` after every test.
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
  via `start_failure_memory` so consecutive failures at high backoff still open
  and sustain `start_failed` incidents; both settings joined team transfer's
  `settings` section at version 30), then makes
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
  task fails as `worker_lost`. A move after a worker whose process runs another
  message contract handed the task back is recorded but not counted: nothing
  failed, and the requester reads that hand-back's cause, which the lead saved in
  the team's database before it sent the task out again.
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

**Web Chat's thread list.** The sidebar lists a person's threads in sections
(Needs you, Pinned, Recent, Snoozed, Dismissed; owner, 2026-11-19). Where a
thread sits is stored on its gateway session, like `parallel_thread`:
`gateway_sessions.pinned`, `hidden_as` (snoozed or dismissed), `hidden_until`
(the snooze's wake time) and `hidden_at_sequence` (the last message the
person's page showed when they set it aside; the store keeps the smaller of
that and the thread's last sequence, so a message the person never saw brings
it back). Waking and coming back are derived when the list is read
(`assistant_gateway.application.web_chat_threads.thread_list_state`), never
written by the code that posts messages: a snoozed thread wakes at its time
or when the team posts after it was snoozed and stays marked woke until the
person opens it; a dismissed thread comes back with any new message. Every
message the team writes wakes it (owner's rule); only the person's own rows
and the gateway's automatic answers to something the person did stay silent,
each told by what produced it and marked when it is written: a slash
command's reply (its own message types), a /link result, the answer to "?",
and the answer to a message sent while a request runs (source kind
`gateway_guidance_answer`, because the team's own pause that asks for a reply
shares its message type). They are listed once in
`ua_kernel.gateway_domain.sessions` (`SNOOZE_SILENT_SOURCE_KINDS`,
`SNOOZE_SILENT_MESSAGE_TYPES`); anything not listed wakes the thread, the
safe side when a new kind of message appears. Opening a woke thread sends
`clear_woke`, not `restore`: the gateway judges the stored placement by the
list's own rule and clears it only while it is unchanged (compare-and-set),
because the page's copy of the list can be older than a snooze or dismiss
saved on another device; the menu's Restore stays unconditional. Why: no
background job or hook on the transcript path has to remember to clear anything, and live pages read the list every two
seconds, so a wake shows within seconds. "Needs you" comes from what is
already stored: an open question (`question`), a waiting setup page (`setup`),
the running request waiting for a credential or an unexpired credential form
(`credential`; its row stays until the result reaches the task, which can be
later when the manager is unreachable, so the expiry time decides), or a
waiting approval the signed-in person is allowed to decide (`approval`,
`NeedsYouReason.APPROVAL`). Waiting approvals combine waiting `AccessRequestV1`
rows (when authorization is enabled, filtered through `AccessRequests.may_decide`
so non-deciders never see another person's or admin-only approval indicator)
and unclaimed waiting `ChangeCaseRecord` reviews for `person_id`
(`GatewayAccessInbox.list_waiting_approvals_for_person`, wired into
`WebsiteSessionApplication._with_approvals`). To keep the two-second
`web_chat_thread_states` poll fast, `GatewayAccessRequestsSource.store()` reads
waiting `AccessRequestV1` rows from the cached `AccessRepository` without
refreshing the tool catalog or starting Cedar, short-circuits immediately when
zero approvals are waiting, and narrows candidates to the viewer's listed
threads (matching non-empty `conversation_id` and/or one batched
`find_announced_access_review_sessions` lookup backed by
`idx_gateway_transcript_owner_source` on `(owner_canonical_user_id,
source_kind, source_id)`) before calling `person()`, `requests()`, or Cedar
`may_decide`. `GatewayAccessRequestsSource.close()` marks the source closed
under `_service_lock` so late shutdown polls cannot spawn a new Cedar process,
and any approval-read error degrades safely with rate-limited warning logging
(`event=web_chat_thread_approvals_unreadable`, at most once a minute per
person). Each approval-waiting thread also carries `needs_you_agent_type`,
`needs_you_agent_lead`, and catalog-resolved `needs_you_agent_name` (populated
by `_with_agents` even when the waiting worker has not appeared in the thread's
trail, such as in **Updates**). The list query reads only primary-key and index
lookups per thread on that two-second read; the latest message (for the row's
second line) is read only for the sessions route. The thread list revision
follows names, the Run concurrently setting, placement, snooze time, waiting
reason, and waiting agent (`needs_you_agent_type`, `needs_you_agent_lead`), not
messages; pages update a row's time and snippet from the transcript events
they already receive. Pin, snooze, dismiss and restore use the thread update
route with `thread_action`, with the same checks as rename. This state is not
carried by the team transfer, like `parallel_thread`.

**The agent trail.** Each thread row starts its second line with up to six triangles, one
per turn: a request the person sent, then each agent type that worked on it (owner,
2026-11-19 and 2026-11-20). The gateway learns who worked from the agents' signed records
("The requests an agent works for"): `assistant_gateway.application.request_agents_service`
hears every member change from the team view (`on_change`, each observer guarded on its
own, `team_view.change_observers`) and hands each new (request, agent type) pair to one
writer thread, which records it with `RequestRepository.record_request_agent`; the store
changes only a request the gateway admitted as a thread's request (a row with a run state,
running or finished) whose `active_task_id` the id names, so an id the gateway does not hold
changes nothing (a plain read checks that before the write lock is taken), and the thread
and its owner come from the gateway's own request record, never from the agent. The
request's kind does not decide: the answer to the lead's question and a setup-page or
credential-form result are recorded on the request's own row and rewrite its kind and
creation time, so the trail is ordered by `first_agent_at`, written once when the first
agent (the team lead, at hand-over) is recorded (review F1). A record that arrives after
the request finished still counts (review F4). The writer's queue is bounded
(4,096 pairs; a pair that does not fit is logged and taken again at the record's next
change). The team lead is recorded when the
gateway hands it the request (`interactive_submission`), because a lead turn shorter than
the record's write interval would otherwise be missed. The writer keeps first-reported
order and tries a failed write again after 0.5, 2 and 5 seconds, since the team view tells
observers only when a record changes; a type the store refuses is final. The agent types
live with the request (`gateway_requests.agent_types_json`); the thread keeps a copy
(`gateway_sessions.agent_trail_json`: the last six entries, whether older ones exist, and
every agent type that worked in it) because the thread list is read every two seconds and
may only use index lookups. The copy is a pure function of the requests
(`ua_kernel.gateway_domain.agent_trail`), rebuilt from them in the same transaction
whenever a request's agents change and after history cleanup, under the store's write
lock (BEGIN IMMEDIATE on SQLite) and with the session row locked `FOR UPDATE` on
PostgreSQL before the requests are read, so two writers of one thread take turns and
neither writes a copy made before the other's change (`storage.gateway_state_repository`
`record_request_agent` and `rebuild_thread_trail`).
Who works now is not stored: each list and live read matches the live records against
the running request of each thread that page lists (`GatewayRequestAgents.working`), so a
page only ever sees its own person's threads; a failure there leaves the stored trails and
nobody working, logged once a minute per person. The list revision follows the trail, not
who works, which every live read carries as `working`. Neither the requests nor this copy
is carried by the team transfer.

**Parallel threads.** Web Chat's **Run concurrently** switch is a setting of
each thread (owner, 2026-10-29), stored on its gateway session
(`gateway_sessions.parallel_thread`; internally such a thread is a parallel
thread). New threads and sessions across Web Chat and other chat apps default
to **Run concurrently** on (`parallel_thread = 1`) while keeping the fixed
four-lane cap (`MAX_PARALLEL_LANES = 4`). Why (owner v0.10 decision: keep the
four-lane cap for now and make concurrent the default): each thread still
serializes its own requests one at a time, overlapping edits to tracked records
are caught by the change ledger and live coordination claims, and a person can
turn **Run concurrently** off in Web Chat for a thread whose shell or Python
work overlaps other running work. Existing persisted sessions from an
in-place upgrade keep their stored `parallel_thread` value (`0` for pre-0.10
rows until the person turns the switch on or starts a new chat), whereas
sessions created by a team-transfer import start with the concurrent default
because team transfer does not carry per-thread UI settings. The person changes
the setting in Web Chat through the thread update route, and
`set_session_parallel` saves it in one conditional update that refuses while
a request is open in the thread's conversation (the durable running-request
record, `open_request_session_keys` on every event page); routine session
upserts never modify `parallel_thread` on existing rows. Why the lock: a
message sent while a request is open is guidance for that request and reaches
it in its own lane, so a change then could not apply to anything the person
sees. The gateway gives each request the setting it has when the request is
recorded as open (`GatewayContext.parallel_thread`), read after admission so a
change saved during the person-setup check is not missed. Messages carry no
setting, the thread keeps its conversation and model history either way, and
new threads (New Chat, `/new`) start with it on. The
team lead runs each such request in an execution lane of its own
(`runtime_hosting.execution_lanes` decides the lane,
`custom_agents.execution_lanes_runtime` runs the lanes,
`runtime_hosting.agent_execution` allows one turn per lane): its
turns run at the same time as the main lane's and other parallel lanes', up to
four lanes at once, while one request's turns still run one at a time. A
schedule or Objective work created in a concurrent thread inherits that request's
context, mark included (`custom_tools.providers.schedules`, the turn action
outbox), so each of its runs gets a parallel lane of its own and counts toward
the limit (owner, 2026-10-28: work set up from a parallel thread runs in
parallel). That copy is the setting at creation: turning the thread's switch
off later leaves such work concurrent, and work made while it was off stays
sequential (owner, 2026-10-29), because the scheduler claims runs from the
schedule row without asking the gateway. Its runs may therefore overlap a new request in the same thread;
repeated runs of one schedule do not, because the scheduler skips a fire while
the previous run is active. Work without the mark (threads switched off in Web
Chat, pre-upgrade sessions until `/new` or New Chat, schedules created in
sequential threads, heartbeat runs, maintenance schedules, and every worker)
shares the main lane, one turn at a time.
Overlapping changes are checked
across all six change-ledger record kinds: personal knowledge pages, pinned
memory facts, schedules, Objectives, heartbeat items, and workspace files
(`file_write` / `file_move`). Team knowledge pages stay outside the change
ledger (governed by contribution review) while still enforcing optimistic
version checks (`changed_since_read`) and live coordination claims (`record_busy`).
Before letting a second request overwrite another
writer's change, the change ledger shows what changed (`change_conflict`),
escalates overlapping edits on the same fields to an Inbox change review card
(`needs_person_decision` via `ask_about_change`, unless an operator turned these
checks off with `agent.request_conflict_checks`), and checks live coordination
claims (`shared_work` -> `record_busy`). All five structured stores also enforce
optimistic version checks (`changed_since_read`, while files have no version
check). Shell and Python commands are not checked by the change ledger and see
only a coordination-claims pre-check (skipped when `claims_seen=true`), so
people should turn **Run concurrently** off for a chat whose shell or Python
work intentionally overlaps other work. Steering
turns for a `Run concurrently` thread run on that thread's own parallel lane
(ordered first when one of the four `MAX_PARALLEL_LANES = 4` slots frees up),
while steering for an ordinary thread stays serialized at the front of
`MAIN_LANE`. Confirmed `task.stop` marks `requester_notified` only after its
cancelled reply is sent (or immediately for internal no-reply stops), keeping
unnotified cancellations eligible for startup/sweep recovery. Each turn is self-contained: its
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
compaction prompt includes that thread's prior synopsis (bounded to the newest
40 distinct entries per list before sending) and the next block of uncompacted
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
  `runtime_hosting.execution_lanes.schedule_runs_in_parallel_lane`, the same
  rule as the lane choice for running requests), and
  `scheduled_runtime._schedule_claim_scope` limits the claim to such rows. At
  the limit of four, such a run waits in the queue like any other parallel
  request.
- `/switch_conversation` and `/switch_topic` (`GatewaySessionService.switch_conversation`)
  preserve the session's `parallel_thread` setting: concurrent sessions stay
  concurrent and threads explicitly toggled off stay off. Why: with concurrent
  execution as the default, the switch records a person's explicit choice to
  turn concurrency off, so moving to another conversation should not quietly
  undo it or force every non-Web-Chat switch back to sequential execution.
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
(`access_control.schedule_execution_identity`) covers its task, owner, target and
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

Occurrence receipts (`schedule_occurrences`, `storage.schedule_occurrences`,
`storage.schedule_worker_repository`) store indexed `state`, `due_at`,
`admitted_at` and `finished_at` columns alongside `payload_json` (fixed-width
UTC ISO-8601 strings, added in place via `ensure_column` on SQLite and
PostgreSQL with batched `backfill_occurrences` for pre-upgrade rows). Partial
indexes (`WHERE finished_at IS NULL` and `WHERE state IS NULL`) keep task-close
lookups (`record_terminal_task`), custody transfers, unfinished-run checks and
backfill independent of table history, while composite indexes on
`(team_id, schedule_id, due_at)`, `(team_id, schedule_id, admitted_at)` and a
covering partial index `(team_id, finished_at, occurrence_id, schedule_id)
WHERE finished_at IS NOT NULL` serve schedule inspection, rerun guardrails and
batched pruning. `ScheduleWorkerRepository.prune` runs at most once per hour
from `ScheduleWorkerController.prune_if_due` (with a 60-second catch-up cadence
while an upgrade backlog remains), never on every 5-second supervision tick:
it backfills legacy rows in bounded batches, closes unfinished receipts older
than 7 days (`ua_kernel.identity_defaults.DEFAULT_CONTEXT_LIFETIME`) as
`state="expired"`, deletes finished receipts older than
`agent.schedule_workers.retention_days` (14 days by default) for both live and
deleted schedules in bounded 500-row transactions while strictly keeping
unfinished receipts, each live schedule's current `next_fire_at` replay receipt
and each live schedule's newest closed and newest `state="finished"` receipts,
cleans up deleted schedules' attempts, bindings and definition records via
indexed `EXISTS`/`NOT EXISTS`, and logs `event=schedule_occurrences_pruned`.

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
through the schedule tools above. Trusted installers keep the replace/refresh
path: the gateway installs and refreshes schedules via `schedules.install` on
`team_services.schedules`, TeamArchitect bootstrap installs the singleton
`InternalImprovementAgent` maintenance schedule in-process via
`ensure_internal_improvement_schedule_for_manager` (retrying on scheduler
passes after transient DB errors), and runtime code (Objective work schedules,
retries after provider limits, after-action review schedules, team transfer
imports) calls the store directly.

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
Thresholds live in `agent.schedule_maintenance.stuck_tasks`. One more
condition, `task_files_sent_before_upgrade`, is an upgrade step told at once
and closed with no message ("Upgrading an instance in place"). The person comes
from the root task's signed context (read, never used to authorize). Without
one, the request's own chat (its gateway reply route, never a configured
person's chat) still gets the message, and administrators are told; their
notices never quote the request. The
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
  (`agent.schedule_workers.retention_days` after the last attempt ended, 14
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
  Each agent writes only its own status row, including as it stops (marked
  exiting from the moment its exit begins); nobody else writes it (until step
  7b the team lead also copied other agents' presence into it). The team lead
  removes rows of agents that are gone on its own timer, so a manager-only
  restart does not make running startup agents look gone.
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
  real lost wake-ups. An agent that drains for another message contract does
  this too, as it resumes its decided access waits and due timed waits
  (`timed_wait_runtime.resume_due_timed_waits`; once a pool worker winds down,
  its wind-down loop resumes timed waits instead): these are tasks it
  already holds, the recovery takes over nothing and starts no agent, and a
  resumed task already ran, so even a draining pool worker starts it.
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
   requester or TeamLead as a signed protocol 1 `task.handback` message (copy-first to
   `work.team` and primary to `work.control.<requester|lead>`), one task per message with a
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
3. It keeps tasks that already started and now wait on a person or a subtask,
   because their replies live on this worker, and timed waits whose `resume_at`
   falls before the deadline, because their paused turns live here and can
   resume and finish. They may finish until
   `agent.schedule_workers.lease_loss_wait_timeout_seconds` (default 30
   minutes) after the wind-down started. Only the wind-down loop resumes due
   timed waits meanwhile: after a lost lease the scheduler loop has stopped, and
   during a contract drain the scheduler pass skips them while the agent winds
   down (`scheduled_runtime._resume_due_timed_waits_step`), so no resume lands
   between a poll's snapshot and the step that fails what remains. Then they fail with an
   explanation to the requester, their pending subtasks are asked to stop, and
   an access request they were waiting on is withdrawn so the reviewer is not
   left with an open item. A timed wait whose `resume_at` falls after that
   deadline (and that does not already hold an answer) fails immediately with a
   message to the requester, clears its wait record, and asks pending subtasks
   to stop instead of holding the worker open until the timeout.
4. It exits once it holds no unfinished task. Until then it keeps refreshing its own
   status row and its record says it takes no work, so a starting worker of the same
   type does not adopt its tasks (adoption is decided by launch records).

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
whose own status row is still fresh, the new occurrence is recorded as coalesced into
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

Confirmed work survives a power loss (decisions 60, 75 and 82). The runtime
records a message before it publishes it and saves a task before it
acknowledges the message that brought it; with SQLite's `NORMAL` a power loss
could undo those commits while NATS still treats the message as sent or
delivered (a crashed process loses nothing either way). So:

- Every SQLite connection commits with `synchronous=FULL`
  (`storage.sqlite_connection.SQLITE_SYNCHRONOUS`), on macOS with `fullfsync`.
  The setting is per connection and the database path is configurable, so it
  applies to every database the module opens. The secure tool broker's
  credential catalog (`secure_tool_broker.credential_catalog_store`) opens its
  file itself and calls the same `configure_sqlite_connection`. A test parses
  every tracked module and fails when one opens SQLite without that setup,
  read-only or in memory (`tests/test_sqlite_connection.py`).
- An agent process flushes its own records before it sends, not in each
  commit (decision 82). A trivial task made about 31 commits between receiving
  its task and publishing its reply, and with `FULL` each flushed the disk once
  or twice: about 60 flushes, a reply 0.25 s later on a local container disk,
  and "database is locked" for other writers on a disk that takes 0.6 s per
  flush. Only what leaves the process needs those records on the disk. So in
  an agent process (`custom_agents.commit_flushes`, called by `strands_main`)
  the task runtime, conversation, agent status and storage-usage stores
  (`connect_sqlite(defer_flush=True)`) commit with `NORMAL` and note their
  file, and the NATS adapter awaits `custom_transport.send_barrier.before_send()`
  before every publish, dead-letter copy, object upload, queued-task
  withdrawal, acknowledgement and ending of a message; the barrier flushes the
  noted files' write-ahead logs. One flush of a WAL file makes every commit in
  it durable, whichever connection wrote it, so a power loss leaves the state
  the agent had when it last sent something: what a crash at that moment
  leaves, which recovery already handles. The one exception is a pause whose
  every interrupt waits locally (an access request, a setup run or a timed
  wait): it sends nothing, so the pause function flushes once after `WAITING`
  is saved (see "Timed waits" below). One flush runs at a time, on a
  thread of its own (Strands runs synchronous tools on asyncio's shared pool),
  and a file stays noted until a flush that started after its last commit
  succeeds, so a sender arriving mid-flush waits. A failed flush stops all
  later sends and acknowledgements of the process (a retried `fsync` can report
  success for pages it never wrote) until it is restarted. The gateway, the
  broker and every other store keep flushing in each commit. Measured: about 100 ms per short
  task instead of 90 ms with `NORMAL` and 330 ms with `FULL` on every commit,
  4 to 9 flushes instead of about 60.
- Schema setup run outside a transaction (`CREATE ... IF NOT EXISTS`,
  `ALTER TABLE ... ADD COLUMN`) commits without a flush in every process: it
  re-runs at every start, and stores creating their tables on first use cost
  an agent's first task about ten flushes and made services starting together
  on a slow disk wait on each other.
- A task save writes its snapshot, the consumed deferred message, the
  schedule-run admission, custody and the change ledger's request row in one
  transaction, and the covered stores write the change ledger inside their own
  transactions, so these tables share `dbs/task_history.db`: SQLite keeps a
  transaction atomic within one file, not across files in WAL mode.
- The bundled NATS server's generated configuration sets
  `jetstream { sync_interval: always }`, so a confirmed JetStream write is on
  the disk too (about 4 ms per confirmed message or acknowledgement on that
  disk), and a `max_control_line` that fits the largest host credential the
  message contract allows (`docker.nats_service.contract_server_settings`).
  It also carries the account's partition mappings at the saved
  `transport.queues.partitions` (`docker.nats_service.mappings_block`), which
  add the agent's partition to each agent's inbox, control queue and live
  control address; hosts subscribe to an agent's live control address with
  that partition token. The installation authority checks that the server
  applies them before it serves (`custom_transport.protocol1.mapping_check`);
  an external server's operator adds the same lines inside the installation's
  account, as the authority's refusal prints them (the configuration guide's
  "Message Broker"; in a source checkout
  `scripts/write_nats_mapping_config.py --partitions N` writes them as a
  top-level block, for a server without named accounts).
- All of it needs storage that flushes when asked: a local disk, or a network
  share that passes the request on. Slow commits and flushes are logged
  (`sqlite_commit_slow`, `sqlite_flush_slow`). The hermetic tests commit with
  `NORMAL` in their own process (`tests/conftest.py`).

A store whose writes read before they write takes turns between writers on
both backends. In SQLite every write starts with `BEGIN IMMEDIATE`. In
PostgreSQL the default READ COMMITTED isolation lets two transactions read the
same rows before either writes, so the access store, the knowledge store,
pinned memory, the conversation store's thread tags and stored command
refusals, and the delegated-task store take their own transaction-level
advisory lock in `begin_write` (`storage/postgres_connection.py`, one key per
store, so unrelated stores never wait for each other); other stores lock the
rows they change (`SELECT ... FOR UPDATE`). A row lock cannot cover a row
that does not exist yet, so the delegated-task store, whose first check-back
time and first progress note for a parent both create the parent's wait, uses
the advisory lock. An advisory lock key covers the whole PostgreSQL database,
so instances or teams that share one database in different schemas also wait
for each other's writes to that store. Reads and writes a thread makes while
it holds an open write transaction of the access store (a grant plan, a whole
decision) join that transaction, so no second connection is opened while the
lock is held. Moving rows between tables uses `DELETE ... RETURNING` so exactly the
rows deleted are the rows kept elsewhere (a removed person's held records,
`storage/person_departure_repository.py`). Rationale: the 2026-10-17
concurrency audit found that on PostgreSQL an approved change could be claimed
twice, two edits to one person's model settings lost one, and holding a
person's records could delete a row written meanwhile without holding it.
The delegated-task store takes its lock because a later review of recovered
requesters found that, on PostgreSQL, an earlier requester runtime still
running beside its recovered replacement could erase a later check-back time,
take one due check-back twice, or reopen a closed task
(`tests/test_delegated_task_store_postgres.py`).

Opening a store takes turns too. Each store creates its tables and indexes
and adds missing columns when it opens, and the launcher starts the manager,
the startup agents and the gateway together, so several processes often open
one store at once. In PostgreSQL, `CREATE ... IF NOT EXISTS` statements
running together are not safe: two transactions that both find an index or
table missing both create it, and one fails with a duplicate key in the system
catalog; creating an index while another process adds a column to the same
table can deadlock. Either error stops that process, and the launcher then
stops the runtime. So every store's setup starts with
`storage.schema_setup.begin_schema_setup`, a transaction-level advisory lock
named after the module that owns the tables (nothing in SQLite, where a schema
change takes the database's write lock). Table sets that several stores create
(the change ledger, schedule occurrences, scheduled-run problems, task custody)
take their own lock after the store's, so locks are always taken in the same
order. `tests/test_store_schema_setup.py` checks that every module creating
tables takes the lock, or names why it does not, and opens every store from
several connections at once against PostgreSQL. Like the write locks, the lock
covers the whole database, so instances sharing one database set up a store in
turn.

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

- **Agent edits** (`objectives(action="update_progress")`,
  `objectives(action="update_status")`, and `objective_tracking`) name the
  version the agent read (`expected_version`). The version (`objective_version`
  in `custom_messages/records/objectives.py`) is a digest of the fields an agent
  decides on: title, desired outcome, why, horizon, priority, completion
  policy, success criteria (without their timestamps), constraints, non-goals,
  whether the person must confirm, `target_date` (omitted when `None` so
  pre-upgrade digests stay identical), and `needs` (omitted when empty, without
  their `updated_at` timestamps). The store checks it in the write transaction
  and refuses a change from an older read with `changed_since_read`; the tool
  returns that as a failed result and the agent reads the Objective again.
  `get`, `list`, `create_objective` and every change return the current
  version.
  Progress text, focus, lifecycle status, `measurements`, and `proposals` are
  outside the version: `measurements` and `proposals` evolve incrementally as
  scheduled runs report data points or as chat replies arrive and merge by
  entry id/date in the store while still being tracked per entry in
  `storage/objective_changes.py` (which detects same-entry concurrent
  conflicts). Each change updates only its supplied fields on the stored row,
  under current lifecycle rules. Agent status changes check a person's deletion
  inside that write transaction; a deletion that began after the tool read the
  record cannot be reopened.
- **Trusted bookkeeping** (a task linked when it arrives or as a subtask, the
  review when a linked task ends, a continuation task, plans following their
  tasks, recovery tasks, work-session events, linked schedules and heartbeat
  items, the link flags a lifecycle change records) merges its fields into
  the stored row and names no version, so it is never refused and never
  erases an edit. The version leaves out exactly these fields, `measurements`
  and `proposals`, the status and what is recorded with it (satisfaction,
  confirmation, deletion), owners and timestamps; otherwise every linked task
  change would refuse the team lead's next edit. Every record field is in one
  of the two lists (`OBJECTIVE_VERSION_FIELDS`, `OBJECTIVE_BOOKKEEPING_FIELDS`),
  which a test checks.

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

The memory system has the four stores the README lists, which agents recall
from (conversation history, user memory, team memory, and the knowledge base),
plus task history:

- Conversation history stores durable threads and compaction boundaries. Each
  rolling conversation synopsis caps every summary list (`goals`, `decisions`,
  `rationales`, `constraints`, `active_assumptions`, `important_facts`,
  `tool_results`, `artifacts`, `rejected_approaches`, `open_risks`, and
  `open_questions`) at the newest 40 entries with newest-wins deduplication
  (`custom_agents/conversation_compaction/synopsis.py`, `MAX_SYNOPSIS_LIST_ENTRIES = 40`),
  renders the newest 8 entries per list (12 for `important_facts`) in
  chronological order into `summary_markdown`, and shrinks any oversized legacy
  synopsis rows on the next compaction. Prompt assembly and compaction read only
  uncompacted turns after `summarized_through_turn_index` in SQL
  (`get_recent_turns(..., after_turn_index=...)`, backed by the
  `(conversation_id, turn_index)` index on SQLite and PostgreSQL). Each
  `conversation_context_epochs` row stores compact per-epoch added deltas in
  `summary_json` alongside the bounded `summary_markdown`, and creation
  atomically trims the table to keep at most the newest 20 epochs per
  conversation (`MAX_CONTEXT_EPOCHS_PER_CONVERSATION = 20`). The first time
  compaction trims a summary list past 40 entries on an interactive user-facing
  thread, the runtime claims `conversation_threads.summary_trim_warned_at` once
  and sends a one-time inline system notice (`conversation_summary_trimmed` via
  Protocol 1 `person.notify` -> `SYSTEM_NOTIFICATION_MESSAGE_TYPE` ->
  `TRANSCRIPT_ROLE_SYSTEM`) suggesting starting a new thread or saving long-term
  notes to a knowledge page; silent, system, and scheduled runs do not emit this
  chat notice. A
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
  works for (`owner_person_id` in `storage/task_records.py`), decided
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
  storage; tool and review views (including `read_memory_facts`) keep ordinary
  skill metadata, including onboarding progress, while compact context hydration
  omits tags and metadata. People's memory commands and the Settings memory
  controls get the same full-text view without metadata
  (`team_services.memory.wire_fact`).
  A Signal chat id is a phone number, so it never reaches a model or a reply.
  - **Compact context hydration and on-demand full reads.** Each turn's
    `## Core Memory` and `## User Memory` sections
    (`custom_agents/memory_plugins/hydration.py`) render one compact line per
    active fact: `[memory_id] text (since <date>)`, with `, until <date>` only
    when `invalid_after_utc` is set, formatted in the request's timezone via
    `time_presentation.format_user_date`. Tags, metadata, and raw UTC timestamps
    stay out of prompt context, and each section header tells agents to call
    `read_memory_facts(bank="...", memory_ids=[...])` for full text, tags, or
    metadata. Facts longer than `agent.memory.review.fact_summary_min_chars`
    (default `400`) display their version-bound summary marked `[summary]` when
    a current summary exists and shortens the rendered line; otherwise the full
    fact text is rendered with no mechanical truncation. Every agent holds
    `read_memory_facts` (`fn:memory_read`, read level in `agent_runtime`,
    `custom_tools/providers/memory_read.py`), which returns full fact text,
    dates, tags, public metadata, `summary_text`, and `record_digest` per id
    (reporting unknown ids in `not_found`); `usermem` reads only the task's
    verified person (`custom_tools.providers._user_scope`) and refuses system or
    unverified tasks, and calls are refused when the requested bank is disabled
    or not hydrated for the calling agent (`enabled` / `hydrate_into_context`).
  - **Sensitive memories and who reads the chat.** A personal fact and a Dream
    topic are each `sensitive`, `ordinary` or not reviewed
    (`ua_kernel/memory_sensitivity.py` holds the vocabulary, the rules for
    changing a mark and the prompt wording). Prompts show `[sensitive]` beside
    everything that is not `ordinary`, with one rule under `## User Memory`, and
    `render_current_request_context` adds who reads the reply. Why a mark and a
    rule rather than leaving sensitive facts out: in tests an agent that could
    not see a limit broke it, and one that saw the mark, the chat line and the
    rule kept to it without giving the reason (`ua-architecture`,
    `research/2027-01-01-memory-use`). It is a rule for the model, not an access
    control.
    - *Chat:* each channel adapter sets `ChannelInboundMessage.private_chat`; it
      travels as `work.private_chat` (protocol 1.10, only when true) into
      `GatewayContext.private_chat`. Missing counts as a group, and so does a
      page opened on another chat's session. Scheduled runs are told the chat is
      unknown, because the gateway may redirect a result to the person's default
      chat when it delivers it.
    - *Marks:* agents propose them with `memory(action="create", sensitivity=...)`
      and `memory_marks` (`custom_agents/memory_marks.py`), people set them in
      Settings, with `/usermem mark`, or by telling the team lead
      (`person_said`, refused outside the person's own message). A task that read
      outside content marks nothing `ordinary`. The stores enforce that an agent
      never changes the person's mark and never turns `sensitive` into
      `ordinary`. A mark is a field of the fact, so changing it is an ordinary
      replace with an event and a new version. `ordinary` was decided about the
      words a memory had: an agent's new text for a fact, or a new episode in a
      topic an agent called `ordinary`, sends the memory back to review.
    - *Review:* Dream sorts topics without a model, so it cannot judge them.
      Each of a person's memory review runs counts what has no mark and asks
      MemReviewAgent to mark it.
    - *Telling the person:* `tell_person_about_marks` sends one
      `memories_marked_sensitive` Inbox notice for what agents marked since the
      last one, and stores `sensitivity_told_at_utc` with each memory, so a
      notice that failed is sent by a later run.
    - *Prompt cache:* a memory that becomes sensitive rebuilds the frozen
      Layer 2 snapshot, so no older unmarked line stays beside the marked one;
      the other direction is an ordinary delta.
    - *Not covered:* earlier-thread hints, running work, and personal knowledge
      pages carry no mark.
  - **Version-bound derived summaries and background summarizing.**
    `pinned_memory_facts_active` stores derived summary and attempt columns
    (`summary_text`, `summary_source_sha256`, `summary_attempt_sha256`,
    `summary_attempt_count`, `summary_attempt_job_id`,
    `summary_declined_sha256`, added via `ensure_column` on existing SQLite and
    PostgreSQL tables). Only `MemReviewAgent` working an active in-scope
    `fact_summary` review job that lists the target fact and exact text hash may
    write summaries through `memory(action="summarize")`
    (`custom_tools/providers/memory.py`, `storage/pinned_memory_repository.py`):
    the write takes the store's write lock, verifies `expected_record_digest`
    and the job's listed text hash inside the same transaction, refuses empty,
    over-limit (`fact_summary_max_chars`, default `240`), or non-shorter
    summaries, updates only the derived summary columns without changing
    `updated_at_utc`, `record_digest`, `pinned_memory_fact_events`, undo
    eligibility, or `change_ledger`, and logs `event=pinned_memory_summary_saved`
    (with team, person, agent, task, review job, fact UUID, digest, text hash,
    and length) or `event=pinned_memory_summary_refused`. Current summaries are
    visible read-only in people's `/coremem` and `/usermem` views, Settings
    memory payloads, and `coremem_audit`/`usermem_audit` review payloads.
    Replacing a fact with new text or undoing a text change clears the derived
    summary and tracking columns so full text renders again; tag-, metadata-, or
    date-only edits (and undos that leave text unchanged) keep the summary and
    decline marker intact. After a team lead's completed top-level turn for a
    verified person, trusted code (`FactSummaryReviewPlugin` ->
    `enqueue_fact_summary_review_job` in `custom_agents/memory_review_runtime.py`)
    queues up to 10 unsummarized long facts per bank into `memory_review_jobs`
    when review is enabled and the bank is hydrated and open to agent writes,
    enforcing at most one active pending job per `(team, bank)` for `coremem`
    (`fact_summary:{team}:coremem`) and per `(team, bank, person)` for `usermem`
    (`fact_summary:{team}:usermem:{person}`) atomically under the review-store
    write lock, superseding stale-queued (> 2h) or expired-claim jobs in the
    same transaction with a warning log. Post-turn dispatch
    (`strands_agent._publish_memory_review_task`) marks all memory review work
    with `delivery_mode="memory_review"`, sends `fact_summary` jobs outside the
    person's conversation (`conversation_id=None`, `followup_to_task_id=None`)
    so `MemReviewAgent` never reads, compacts, or modifies the person's thread,
    and runs as fire-and-forget background work on Protocol 1 (`is_response_requested=False`,
    prunable `delivery_state`, no parentless response returned) so quiet-run
    retention prunes finished memory review turns and ephemeral review threads.
    Memory review turns (identified solely by trusted fields
    `owner_named_agent_type="MemReviewAgent"` or `delivery_mode="memory_review"`
    in `is_memory_review_turn`, never by user text) are hidden from every
    agent's rendered conversation context, conversation compaction, context
    epochs, `get_latest_task_link`, thread record updates, overlap-window
    counting, and conversation history tools while `MemReviewAgent` receives its
    review window or trimmed fact entries (`memory_id`, `record_digest`,
    `fact_text`) directly in the job payload. Scheduled pickup
    (`prepare_memory_review_schedule`) bounds unresolved queued review jobs
    across all review kinds to 3 pickups (`pickup_count`), failing them at cap
    and updating conversation turns or fact attempt counts. Summarized or
    reviewer-declined fact versions (declined only for facts whose
    `summary_attempt_job_id` matches the resolving job) are not queued again
    until their text changes; only ended unsuccessful jobs count toward the 3-attempt
    retry cap per exact fact text version. Derived summaries are intentionally
    omitted from `pinned_memory` team transfers (regenerated on the destination
    instance), while team transfer `settings`
    schema version 24 carries `fact_summary_min_chars` and
    `fact_summary_max_chars`.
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
- The knowledge base (`knowledge_base/`, `storage/knowledge_repository.py`) stores
  pages agents and people write together: how-tos, decisions, lessons and
  references, in the team space or one person's own space, with every revision,
  notes and `[[links]]`, searched with each database's full-text index. Agents use
  it through `fn:knowledge` (`custom_tools/providers/knowledge.py`). Three rules
  are trusted code, not prompts: an agent working for a person only proposes team
  changes, which stay private to that person until reviewed (pending
  contributions); credentials and identity numbers are never stored, and contact
  details or text from the person's own memories are flagged for review
  (`ua_kernel/knowledge/sensitive_content.py`). The card and SSN regexes
  deliberately stay broad because real numbers often appear directly adjacent to
  letters (such as `visa4111...`, `SSN123-45-6789`, or `...CVV123`) or right
  after JSON-escaped newlines in telemetry previews; only card candidates whose
  bounded surrounding token is a full lowercase RFC 4122 UUID, a generated
  `ask_<16 lowercase hex>` ID, or a separator-free lowercase hex ID/digest of
  length 32, 40, or 64 containing at least one `a-f` letter (and not preceded by
  `\` or `%`) are exempt in both `scan()` and `redact()`. The service scans page names and tags
  before and after normalization, as well as page text, change descriptions
  and decision reasons, so metadata cannot bypass these rules. A new page the
  person publishes keeps its proposed name, which the Knowledge page shows beside
  every proposal, so links between pages an agent proposed together keep working;
  the curator's publications use the reviewed title to form a name unless it names
  a page explicitly (a private proposed name once reached the team that way). A
  slash in a title is ordinary text. The store enforces per-agent write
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
  the team lead. Advance approval (`fn:knowledge_publish`, owner's decision
  2026-12-08) is the one exception to "agents only propose": when the agent
  and the person both hold it for this work, the service applies an agent's
  team write, note or archive at once with a fixed history entry, unless it
  has review flags. The service asks through a port
  (`may_publish`, `custom_agents/knowledge_publish_access.py`) only for agents'
  team changes in work for a person; the check
  (`access_control/knowledge_publish.py`) reads grants without spending any,
  counts no one-time grant, and records a worker's hand-on from TeamLead's
  delegable grant through the ordinary decision. It never refuses a call, so
  it is not bundled into the pre-tool hook's `decide_all`. People give it in
  the Inbox (for one request or until revoked), with `/access`, or with the
  Knowledge page switch (`assistant_gateway/knowledge_advance_approval.py`),
  which gives TeamLead a lasting, automatically delegable grant for the
  person's work and, turned off, removes every grant of the tool for it. The `knowledge_recall` memory step adds matching page titles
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
  An open-format exporter (`knowledge_base/exporter.py` for pure bundle models,
  Markdown vault and static HTML rendering, and deterministic ZIP building;
  `knowledge_base/export_offline.py` for read-only store collection and safe
  atomic folder/ZIP writes; `assistant_gateway/knowledge_export_cli.py` for
  `assistant_cli knowledge export` and `scripts/export_knowledge.py`, which
  reads `instance_config.yaml` so `knowledge_base` never imports the gateway) runs in
  two modes over one shared renderer: offline CLI exports call
  `KnowledgeRepository.export_snapshot` inside a single read-only transaction
  under `storage.read_only.read_only_repositories()` (never creating or mutating
  tables), while browser downloads build an `ExportBundle` through the existing
  `knowledge.*` commands and call `build_export_zip_bytes` without importing
  store or CLI modules. Static HTML rendering uses `markdown-it-py` (raw HTML
  disabled, explicit URL allowlist, `img-src 'none'` with remote images rendered
  as labelled links, no inline scripts or inline styles) so offline exports work
  from `file://` with zero runtime dependencies.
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

The change ledger (`storage/change_ledger.py` and `storage/change_cases.py`) records
which of a person's requests or scheduled runs changed which record, in one order shared
by every covered store and tool: personal knowledge pages, memory facts (both banks),
schedules (`storage/schedule_changes.py`), objectives (`storage/objective_changes.py`),
heartbeat items (`storage/heartbeat_changes.py`), workspace files changed through the
agent file tools (`file_write` and `file_move`, with `keep_original=True` for copies, in
`custom_tools/non_interactive_file_tools.py` via `custom_tools/file_change_ledger.py`
under `team/`, `agents/`, `users/<person>/`, and `data/<name>/`), and Python environment
files written or deleted through `custom_tools/python_env_tool.py` (via
`custom_tools/file_change_ledger.py`: `checked_write_text` and `checked_remove_env_tree`).
Writes made directly by sandboxed shell or Python commands do not pass through those
agent tools and are outside ledger tracking. A person can run several separate requests or
scheduled jobs at once, and two of them may change the same record. A revision check stops
only stale writes, so a request that read the newest revision could still overwrite what
another writer had just changed without noticing. The store therefore refuses a request's
change to a record that another writer changed after the request started, until the
request has seen that change (`change_conflict`). The refusal carries a `case_id` and a
brief written by code: who changed which fields and when, the record's current values, and
the request's planned ones. Seeing it lets the request decide whether to adapt; neither
the newer change nor the request's older instruction wins on its own (coordination plan
7.10, accepted 2026-10-30).

- **Writers and scheduled runs (R3).** Who wrote comes from the verified context only: a
  person's request is a context the gateway signed for that person, and a person's
  scheduled run carries either a scheduler-signed `task_context` or a permit-backed
  `ScheduleRunIdentityV1` (including child escalation/review tasks carrying a fresh
  owner-permit `ScheduleRunIdentityV1`). Changes by another request, by a person's
  scheduled run, and by people in the UI count against a request; system upkeep, system
  schedules without a person, and the request's own tasks never do. The revision check
  applies to everyone. Checked scheduled runs for a person admit and close their own
  `change_requests` row, write as `ChangeWriterKind.SCHEDULED` with their verified run id
  as `request_id`, and are subject to the same conflict rule (rule (b)); a checked
  scheduled writer without a verified `request_id` is refused fail-closed. For
  permit-backed `schedules.install` calls (which carry no `task_context`, so the permit
  does not carry `schedule_run.context_id`), `ScheduleOperations._resolve_permit_run_request_id`
  (`team_services/schedules.py`) gathers the sender's active task ids from worker
  occurrences (`unfinished_occurrences`), in-process lead runtime snapshots
  (`local_scheduled_run_task_ids`), and `schedule_run` custody rows and maps them through
  `ChangeCaseStore.find_request_id_for_root_task` to the run's admitted `request_id`. If
  there is not exactly one admitted match, the install is refused with `request_closed`
  (`event=team_schedule_install_permit_run_unresolved`), except when
  `agent.request_conflict_checks` is disabled, in which case it falls back to an
  unchecked scheduled writer (`event=team_schedule_install_permit_checks_disabled`).
- **Seen changes and single-use `use_change`.** The ledger records the names of the fields
  each change set, never their values. After the brief, the store saves how far the
  request has seen (`change_reviews`, in a transaction of its own, because the refused one
  rolled back) and its case (`change_cases`, including `version_shown` and
  `planned_digest`). Each newly shown ledger position has a distinct case, even for
  the same request and record; concurrent retries share its deterministic id and count
  only once. The request may then save fields those changes did not set. A change that
  sets one of them, or archives/deletes the record, is refused with
  `needs_person_decision`: the person decides which to keep. When the person approves
  `use_change`, the approval is single-use and bound to both `version_shown` and
  `planned_digest`: `check_change` consumes it once (`used_at_utc`) inside the
  matching write transaction, rejects stale versions or altered planned values without
  consuming it, and refuses a second write. Pausing or disabling a schedule never waits
  for a change review. A later change shows a new brief. If a review cannot be saved, the
  store logs `event=<store>_ledger_review_failed` and the request is shown the same change
  again.
- **Turn-start changed-record context line (R1d).** At the start of each model turn
  (`custom_agents/context_engine/default.py`), if another writer changed any record the
  request had previously touched since the last turn, `render_changed_records_line`
  (`custom_agents/changed_records_context.py`) injects one short value-free line naming
  the changed record kinds, labels, and writers, and advances `noticed_position` in
  `change_reviews` once the invocation succeeds so each change is surfaced once.
- **Change reviews over Protocol 1 (R2/R3).** When a write is refused with
  `change_conflict` or `needs_person_decision`, the task holder calls
  `ask_about_change(case_id, question)` (`custom_tools/providers/change_review.py`,
  `fn:change_review`). It sends a signed Protocol 1 `access.request`
  (`what.type='change_review'`) to `team_services` and pauses the task with a local
  interrupt (`CHANGE_REVIEW_INTERRUPT_KIND`, `custom_agents/change_review_runtime.py`).
  `TeamChangeReviewService` (`team_services/change_reviews.py`) stores the redacted brief
  JSON in `OBJ_UA1_BLOBS`, enforces strict person-only authority (administrators, team
  leads, and other members are refused with `not_the_decider`), emits
  `access.review` (`open`, `decided`, `closed`, `refused`) and `access.decision`
  (`waiting`, `change_decided`, `change_not_decided`, `withdrawn`, `refused`), invokes
  `TeamTaskStopper.stop_root_tree` when the person chooses `stop_request`, caps scheduled
  review expiry via `schedule_aware_expiry(schedule_store)` at
  `min(now + 2 days, schedule.next_fire_at)`, and sweeps expired reviews periodically.
  `GatewayAccessInbox` (`assistant_gateway/access_inbox.py`) lists open change reviews
  strictly for the owning person (never administrators), works regardless of whether Cedar
  authorization is enabled, announces each review once in Web Chat, Telegram, or Discord
  when a delivery reference is present (or keeps it Inbox-only for scheduled runs without
  a delivery reference), and withdraws open reviews (sending `access.resolved` with
  `choice='withdrawn_by_message'`, recorded and delivered as `by='person_message'`) when
  the person sends a new message in that conversation thread (including during
  `tasks.steer`). The gateway reads/claims `change_cases` locally for Inbox listing and
  single-announcement coordination while `team_services/change_reviews.py` owns all
  authoritative state transitions and wire decisions. After restarts or lost notices,
  `resume_decided_change_reviews` rebinds open reviews and resumes decided waits from the
  persisted case record with the same deterministic directive as live delivery.
- **Briefs.** Values come from the record the request is about to change, so
  its person may read them; anything that looks like a credential or an
  identity number is hidden, and each value is cut to 1,000 characters.
  Another person's writer is named only as "another team member".
- **Escalation.** After three conflicts (`opened_by='conflict'`) on one record within an
  hour, every request's change to it is refused with `needs_person_decision` until the
  hour has passed or a person decision (`kept`, `used`, or `stopped`; never `withdrawn`
  or `expired`) lifts escalation for earlier conflicts. Repeated conflicts in a single
  request count too.
- **Creates and notes.** Creating a record and adding a note overwrite
  nothing, so they are recorded and never refused by this rule. Objective
  measurement appends (adding a point or creating a new series) still check
  for an overlapping change made since the request started—such as removing
  the series or changing its name, unit, or target—so a concurrent point
  cannot resurrect a deleted series or apply under changed semantics; plan
  step date updates are recorded per step (`plan_steps:<plan_id>:<step_id>`)
  so concurrent edits to different steps do not collide while two requests
  moving the same step go to a person decision.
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
- **Retention.** Entries, reviews, cases and closed request rows older than
  seven days are pruned when a request closes. They are deleted with a
  removed person's task records and never travel in a team transfer.
- **Upgrading in place from 0.9.** `CREATE TABLE IF NOT EXISTS` leaves a
  0.9 ledger table without the `changed_fields` column, and every knowledge
  page save would then fail. Opening the ledger adds the column
  (`storage.table_columns.ensure_column` under the ledger tables' setup lock:
  a read on later opens). 0.9 entries did not record their fields, so they default to
  every field (`*`): a request that saw one leaves an overlapping change to
  the person rather than overwriting it. The new review and case tables are
  created as usual.
- **Memory facts.** A fact is a record keyed by its internal id
  (`fact_uuid`), never its number, which a deleted fact gives to the next new
  one. Its fields are what the agent `memory` tool sets: `fact_text`, `tags`,
  `metadata`, `valid_from_utc` and `invalid_after_utc`
  (`storage/pinned_memory_changes.py`), so a request may still change a
  fact's tags after another request changed its text. A delete, and an undo
  of a create, set every field; an undo of a replace sets the fields it
  restores; an undo that brings a fact back creates it. Every store write
  names its writer (`MemoryWriter`), required so no path can skip the check:
  agent tools build it from the task (`custom_agents/change_writers.py`, the
  same reading knowledge pages use), people's commands and the Settings page
  from the person the gateway signed for, imports as system upkeep. Expiry is
  not recorded: it is system upkeep, and a personal fact's row has no team id.
  The fact's version check still runs first. A review that cannot be saved is
  logged as `event=pinned_memory_ledger_review_failed`.
- **Memory reviews after a turn.** The review the team lead sends right after
  a person's turn used to carry the turn's signed context, which names the
  person's request; that request has usually ended, so its memory changes
  would be refused as `request_closed`. The manager instead attaches the
  scheduler-signed standing run permit from the person's own stale-conversation
  review schedule (`task_context_runtime.sign_memory_review`), wrapped in a
  `ScheduleRunIdentityV1` with a fresh `schedule_run_<hex>` request id: it
  counts as one of the person's scheduled jobs without holding any signing key
  in the lead. Without that schedule, for a disabled or removed person, or
  while the schedule has no usable permit yet, nothing is sent
  (`event=memory_review_not_signed`) and the job waits for the schedule's
  next run.
- **Refusal names.** The names are shared, in
  `custom_messages.enums.ChangeRefusal`. A stale revision is
  `changed_since_read`; the message contract's replies use the same
  `case_id` and `brief` names.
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
`TASK_SCOPED_FIELDS` in `storage/task_runtime_state.py` names the tasks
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

The installation authority owns and reconciles all protocol 1 JetStream streams
and consumers (`installation_authority.queues`) before `team-services`, the manager,
startup agents, and the gateway start. In-app restarts keep the streams they started
with, because transport settings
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
(`ua_kernel.turn_errors`). A turn whose final answer the runtime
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
`storage/task_runtime_state.py`); a result saved outside the outbox (a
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
times (`MAX_WAITS_PER_TASK` in `ua_kernel/task_wait_limit.py`): a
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
pure rules in `runtime_settings/timed_wait_rules.py`, runtime in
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
to disk once. An agent process defers its SQLite flushes until it sends
something (decision 82, `storage/sqlite_connection.py` "Flushing before
sending"). Every pause waits locally (an access request, a setup run or a timed
wait) and sends nothing to a requester, while upstream Strands interrupts are
refused before anything is saved (`UnroutableTaskInterruptError`).
`task_steering_runtime.send_interrupt_request_for_result` therefore flushes
once unconditionally through the send barrier
(`custom_agents.commit_flushes.flush_local_pause_commits`), right after
`WAITING` is saved and before the setup run's pages open or the scheduler is
woken. Without the flush, a power cut could roll back the pause and bring the task
back as an interrupted running turn, re-run from the start or failed as stale
after `restart_executing_task_grace_seconds`, although it was only waiting
(a person may decide an access request hours later). The records of all three
kinds live in deferred stores whose WAL files the one flush makes durable, or
in stores that flush every commit. A failed flush is logged
(`event=local_pause_commit_flush_failed` with agent, task and pause kinds), the
pause stays, and the process sends nothing more, as after any failed flush.
The resume side needs no flush: if a power cut rolls back a resume, the task is
still `WAITING` with its overdue record and recovery resumes it again.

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
  overdue unheld waits are reported as stuck. During a wind-down (after a lost
  launch lease, or a pool worker's contract drain; `custom_agents/lease_loss_wind_down.py`),
  `_wait_for_resumable_tasks`
  fails any `WAITING` timed wait whose `resume_at` falls after the deadline (or
  within the final `WIND_DOWN_POLL_SECONDS` poll margin, since the next poll
  would come too late to resume it, with no held answer and not yet resumed)
  immediately on entry and on each poll
  (`timed_wait_runtime.fail_timed_wait_outlasting_deadline`, logging
  `event=worker_wind_down_timed_wait_outlasts_deadline`), stops pending
  delegated subtasks, clears its blocker and paused turn, and tells the
  requester with a dedicated early-shutdown message; it then resumes waits
  already due. A poll that runs at or after the deadline resumes nothing and
  fails the remaining waits with the deadline message, which names why the worker wound down. Waits due before the
  deadline still resume and finish on the winding-down worker, held answers are
  not failed early, and waits on people (`access_request`, `tool_setup_run`)
  keep the full timeout. A draining team lead or startup agent does not wind
  down: it keeps its timed waits, up to 24 hours, until they end. If failing the task raises, it counts as failed only
  when the task is FAILED in memory or archived as FAILED; a task another agent
  took over (`custody_loss.custody_moved`) is left to that agent with no
  message and no subtask stop (`event=timed_wait_wind_down_custody_moved`).
  Stopping or cancelling a waiting task removes the blocker record and drops
  the paused turn so nothing resumes later.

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
touch it (`ua_kernel/instance_layout.py`): `control/` for team control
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
`ua_kernel.safe_open` off the event loop), and agents can return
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
`ua_kernel/safe_open.py`. `safe_open` walks from a trusted root one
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
path arguments, attachments in both directions, the workspace browser and the
broker's staged CLI files, so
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
removed after the call. Attachment media types and inline display follow one
shared policy (`assistant_gateway/attachment_media.py`). The Web Chat page keeps
its own copy in `chat_attachments.mjs`; a test compares the inline image list
and runs a shared table of sample media types (malformed, mixed-case,
whitespace-padded and non-ASCII ones included) through both parsers and kind
rules, so the page shows a file the way the server sends it. Outgoing
`notify_user` validation rejects malformed `content_type` strings and rejects
explicit `kind` values that disagree with the normalized media type (only
`image/png`, `image/jpeg`, `image/gif`, and `image/webp` have `kind="image"`),
so an agent cannot label SVG, HTML, or arbitrary bytes as an inline image.
The gateway runs the same check again on every notification it receives, so a
notification in the older format (queued during an upgrade, or sent by a worker
still on older code) arrives without the files this check refuses; each one is
logged as `event=outgoing_attachment_skipped` and the message text is still
delivered. No compatibility path keeps them. The older code produced these
refused shapes: a non-raster image (SVG, HEIC, AVIF, BMP, TIFF) labelled
`kind: image`, which older code did for every `image/*` type; an explicit
`application/octet-stream` on a `.png`, `.jpg`, `.jpeg`, `.gif` or `.webp`
file, which older code called an image by its suffix; any explicit `kind` that
disagrees with the media type, such as `kind: document` on `image/png`, or
`kind: audio` on a file whose suffix gives no media type (such as `.caf`); and a
`content_type` that is not a media type, such as `png`. A `.opus` file with
`kind: audio` is refused only when it was also sent with an explicit
`application/octet-stream` type; without a type its suffix gives `audio/opus`.
Every `/api/web-chat/attachments/{attachment_id}` response sends
`Content-Security-Policy: sandbox; default-src 'none'`,
`X-Content-Type-Options: nosniff`, `Cache-Control: no-store`,
`Cross-Origin-Resource-Policy: same-origin`, `Referrer-Policy: no-referrer`,
and a sanitized RFC 5987 `Content-Disposition` derived from the stored
normalized media type rather than `kind`. Only allowlisted raster images open
with `Content-Disposition: inline`; non-XML `audio/*` and `video/*` keep their
normalized `Content-Type` so `<audio>` and `<video>` players inside Web Chat
play normally, while sending `Content-Disposition: attachment` so opening the
raw attachment URL in its own tab downloads the file instead of showing a
sandbox-blocked empty player. Every other attachment type (including
`image/svg+xml`, `text/html`, `text/javascript`, and `text/css`) is sent with
`Content-Disposition: attachment` and `Content-Type: application/octet-stream`
so it cannot execute as a page, script, or stylesheet on the Web Chat origin.
Workspace image previews (`/api/web-chat/workspace/content`) also send
`Content-Security-Policy: sandbox; default-src 'none'` alongside `nosniff`.
PDF previews are sent without that policy only so a PDF opened directly in its
own tab still shows in the browser's built-in PDF viewer, which needs scripts;
the in-page preview frame is sandboxed by the page either way.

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
the counts (`storage/scratch_retention.py`).

In the same step it deletes saved tool outputs written longer ago than
`tool_policy.output_retention_days` (90 by default, 0 turns it off;
`custom_agents/saved_output_retention.py`). One period covers four kinds of
saved tool output, all copies of what a tool returned that the tool can produce
again: oversized tool results in `state/tool_results/` (a folder per result,
`manifest.json` deleted first), long tool output offloaded from conversations
(each `conversation_artifacts` record with its file in
`dbs/conversation_artifacts/`, the record first, then any older file no record
names), research result folders in `research/` of every person's folder and
`agents/`, and execution run and Rust build folders in `agents/execution/`. A fifth kind — disposable converted document caches in
`state/converted_documents/<sha256>/<version>.md` written by
`inspect_user_attachment`, together with any abandoned converter staging
folders (`ua-anydoc-staging-*` under `TMPDIR`) — always expires after at most
`CONVERTED_DOCUMENTS_MAX_AGE_DAYS` (7 days, or `output_retention_days` when
shorter), even when `output_retention_days` is 0 or during the 7-day grace
period (omitted from grace-period dry-run notices so those notices count only
the four kinds scheduled for deletion after the grace week, while any cleanup
failure still prevents `last_success_at` from advancing). The same shared sweep
(`old_file_cleanup.sweep_converted_documents`) also runs from
`team_services.blobs.BlobService.maintain` on startup and periodically (and at
manager startup), so caches and abandoned staging folders are reclaimed even
when the internal-improvement maintenance schedule is turned off; each live
conversion holds an exclusive `flock` on `.conversion.lock` inside its staging
folder so the sweep never deletes a folder in use. Uploaded blobs' caches are
also evicted immediately on blob deletion (`team_services.blobs`,
`custom_tools.user_attachment_tools`,
`old_file_cleanup.remove_converted_document_cache`). A tool result's age is the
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
from it the manager's answer to `agent.status` reports a Status page warning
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
Conversations (transcripts, human task links, turn and context summaries) and
completed human tasks are never deleted by saved-output retention.

**Shared database row retention and execution artifact sweep:** All four database
owners (`manager`, `gateway`, `activity_collector`, and `adapter_client`) prune
expired operational and audit rows through one shared declarative catalog
(`storage/retention_rules.py`) and batched, time-budgeted executor
(`storage/retention_runner.py`, SQLite and PostgreSQL compatible, acquiring each
owning repository's PostgreSQL advisory write-lock key). Each monitored process
writes only its own atomic run record (`state/retention_run_manager.json`,
`state/retention_run_gateway.json`,
`state/retention_run_activity_collector.json`) so processes never race; the
Status page (`assistant_gateway/status_page.py`) warns when any active process
goes more than two days without a successful pass (`row_retention_overdue:*`,
skipping `activity_collector` when `retention.activity_events_days` is 0). On
first activation (or re-activation after 0), row retention runs a 3-day
count-only dry run (`ROW_RETENTION_GRACE_DAYS = 3`): the manager emits one
silent administrator Inbox notice (`AccessNoticeKind.DATABASE_ROW_RETENTION`),
persisting `active_since` only after notice storage succeeds, while gateway and
activity collector read the manager's record read-only and stay in dry run until
three full days elapse. Status displays a grace-period note
(`row_retention_grace_period`) with dry-run counts until deletions start.

- **Manager** (`storage/manager_retention.py`, `storage/execution_retention.py`,
  run inside `trusted_cleanups_for_occurrence` every 6 hours): prunes finished
  quiet scheduled runs (`requester_type='timer_req'`, `delivery_state`
  `suppressed`/`not_applicable`, finished `task_status`, default 14d) together
  with their `completed_tasks`, `conversation_turn_tags`, `task_turn_deltas`,
  `task_state_snapshots`, and emptied timer-only `conversation_threads` (never
  touching human chats or delivered/visible/pending scheduled runs); caps
  remaining `task_state_snapshots` to the newest 1 per task ordered by
  `(through_turn_index, created_at, snapshot_id)`; stops writing `ALLOWED`
  decisions to `access_events` in `access_control/decisions.py` while keeping
  structured `event=access_decision` logs, prunes historical `ALLOWED` rows plus
  remaining `access_events`, decided `access_requests` (guarding unresolved
  `access_decision_recoveries`, cascading `access_change_plans` and
  `access_request_claims`), and closed `after_action_report_reviews`/`_batches`
  after 90d; prunes terminal unleased `execution_run_attempts` after 60d and
  performs a fail-closed mark-and-sweep of `state/execution_artifacts/` across
  all 8 execution tables (`execution_code_artifacts`,
  `execution_build_attestations`, `execution_revisions`,
  `execution_ssh_interactions`, `execution_automation_jobs`,
  `execution_run_attempts`, `execution_managed_services`,
  `execution_interactive_sessions`), refreshing artifact mtime before
  verification on dedup reuse in `FilesystemArtifactStore.put_bytes()`, sweeping
  only unreferenced regular files older than `mark_started_at - 24h` via
  `ua_kernel.safe_open` (no symlinks, TOCTOU identity check, atomic empty
  shard cleanup); and prunes internal bookkeeping tables (`delegated_tasks`/waits
  7d, finished/redispatched `worker_task_handbacks` 30d,
  `runtime_task_cancellations` 30d, ended task-bound `access_grants`/uses 90d
  while keeping all lasting grants, read-by-all `access_notices`/reads 180d with
  owner-to-admin effective roles and disabled direct-recipient guards, finished
  `access_workflows_v2` and `tool_setup_runs` 180d, `knowledge_write_events` 90d,
  decided `knowledge_contributions` and resolved `knowledge_notes` 180d while
  always keeping `knowledge_pages` and `knowledge_revisions` forever (emitting
  one silent administrator Inbox notice per `(page_id, milestone)` at 20, 50,
  and 100 revisions via `knowledge_base/milestones.py` and the durable
  `knowledge_revision_milestone_notices` marker table on write and during daily
  manager reconciliation, anonymizing personal pages, and listing >=20-revision
  pages on the Status page and in the Knowledge Curator's `knowledge_problems`
  report), completed
  `memory_review_jobs` and cleanup events 90d, and excess legacy
  `conversation_context_epochs` beyond newest 20).
- **Gateway** (`storage/gateway_retention.py`, run inside
  `assistant_gateway/upload_retention.py`'s 6-hourly loop): prunes
  `gateway_user_events` (90d), delivered `gateway_deliveries` (30d), closed
  `gateway_questions` (90d), stale `gateway_held_guidance` whose target request
  is no longer active (90d), finished sent `gateway_tool_setups` (90d), expired
  `gateway_credential_collections` (90d), expired/used link codes and web
  invites (30d), and revoked/expired `gateway_user_web_tokens` (90d), while
  never touching `gateway_transcript_messages`, `gateway_requests`, or active
  unexpired tokens.
- **Activity collector / Rust telemetry (`rust/ua-telemetry`, launched via
  `activity_collector/binary.py`)**: stops writing duplicate `full_event_json`
  (storing `""` while reconstructing from scalar columns + `details_json` and
  reading legacy 0.9/0.10 `full_event_json` rows seamlessly), and prunes
  `activity_events`, `telemetry_turns`, `telemetry_actions` (including redacted
  and admin debug previews), and `telemetry_spans` older than
  `retention.activity_events_days` (default 45d) on a 6-hourly single-flight
  background loop that respects the 3-day manager grace anchor in
  `state/retention_run_manager.json` and writes
  `state/retention_run_activity_collector.json` atomically. Telemetry previews
  follow this 45-day retention schedule rather than per-person chat clean-up
  (there is no delete-by-owner path). Declarative rules in
  `storage/retention_rules.py` match the Rust retention tables 1-to-1.
- **Adapter client ledger** (`assistant_gateway/adapter_host/client_state.py`,
  `runtime.py`): prunes accepted inbox rows and completed, acknowledged delivery
  rows older than 7 days on startup and once daily.
- **SQLite incremental auto-vacuum & compaction** (`storage/sqlite_connection.py`,
  `docker/launch_headless.py`, `assistant_cli.py storage compact`): new SQLite
  databases enable `PRAGMA auto_vacuum = INCREMENTAL` before their first write.
  At startup, `prepare_sqlite_database()` converts existing `auto_vacuum = 0`
  databases once via `VACUUM` + `PRAGMA wal_checkpoint(TRUNCATE)` when free disk
  headroom is at least `2 * (db + wal) + 50 MiB` (logging a warning and skipping
  safely without failing startup if disk space is tight). After retention passes
  delete rows, `incremental_vacuum_sqlite()` reclaims up to 500 freelist pages
  outside write transactions; operators can also compact manually while stopped
  with `assistant_cli.py storage compact`.

The maintenance run itself is system work for no person and cannot open
people's folders, which is why trusted code does the clean-ups. The run may use the shared `team/` and `agents/`
folders, sandboxed code there, the memory-review cleanup tools and model
lookup, and it may read and record only its own schedule
(`access_control/ownership.py`, `system_work_schedule_access`): people's
schedules are private and a change to a system schedule needs a person. So
trusted manager code checks every schedule before each run
(`custom_agents/stale_schedules.py`): it deletes the own schedules of people
removed from the team and tells owners and administrators about unused ones
through the Inbox, once per list; the run gets counts only. So that the run's findings reach a person, the lead attaches the
scheduler-signed `owner_permit_json` from the maintenance schedule (the first
user) to TeamArchitect's escalation task, wrapped in a `ScheduleRunIdentityV1`
with a fresh `schedule_run_<hex>` request id; no signing key lives in the lead,
and any person named in the escalation itself is ignored
(`custom_agents/task_context_runtime.py`, `sign_system_escalation`).

Every scheduled run takes its owner's standing and roles at the moment it runs
from the gateway's copy of the team's people in the access store
(`access_control/people_directory.py`, written by the gateway whenever a person
is added, changes role, is disabled, enabled or removed, and in full at each
start). Why a copy: `team_services.scheduler` signs scheduled runs and standing
permits, and verifiers resolve live roles from that copy without reading the
gateway's private store; before, runs used roles saved on the schedule, so a
demoted administrator's schedules kept administrator roles and a disabled
person's kept running. A disabled or removed owner's schedules do not run.
Roles are given only when the schedule's `owner_vouched` mark is set (or the
schedule is system-managed); an unvouched person's schedule runs with a signed
no-roles marker (`unvouched_run_<hex>` / `schedule_unvouched_permit:<id>`) and
resolves with `person_roles=()`. The gateway keeps where to reach each
maintenance schedule's owner current: at each start, and whenever the team
services become available again, it sends `schedules.install` with
`mode="refresh"` (`team_services/schedules.py`), replacing only the stored
person, delivery reference, and conversation under the trusted-runtime permit
while keeping pause, enabled state, cadence, and next fire time. A refresh
never creates a schedule. Memory-review schedules are installed the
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
folder and limited to the requesting person's folders. Credential names
(`access_control/sensitive_paths.py`) are refused first, for every input,
output and file written below an output folder, before any access decision,
with the file tools' `sensitive_path_denied` code. Each remaining file is
also decided by the access service (`secure_tool_broker/task_files.py` through
`BrokerAccessGate.decide_folder_for_context`), with the same verified agent and
person as the broker's action check, by the same rules as the agent's file
tools. In a default install every role's standard access already includes
writing in `team/` and `agents/`, so what usually refuses a file there is a
block or the person's own access, not a worker's hand-on limit. The broker
runs outside the code sandbox with the credentials, so this check is the only
one between an agent's file and, for example, Google Drive. Inputs are decided
for read and outputs for write before the command runs, without spending
one-time grants; the inputs' uses are spent right before the process starts,
after the person's sign-in is ready, so any refusal before that (another file,
a missing Google sign-in) leaves them for a retry. After the command runs,
every file it wrote (each file below an output folder, because the CLI picks
those names) is decided again, all before any is written, so a block added
while the command ran, or one on a single file name, a credential name or a
misspelling refuses the whole publish and writes nothing. Files are then
written one by one, so a failure while writing (for example, a target that is
now a hard-linked file or a folder) can leave earlier files written; the
error reply lists them in `local_files_written`. All checks of one broker call
share one operation id, so a one-time grant counts that call as one use however
many files it names; uses of different one-time grants are spent one at a
time, not in one transaction. With authorization off the decision
returns nothing and only the folder limits apply; a broker without an access
gate refuses every local file.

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
blocked folder or file below it (or a file block naming the folder itself) is
left out entirely and the result says so, rather than exposing the blocked
part. Before mounting, `custom_agents/code_access.py` walks every granted
folder from its trusted root (`workspaces/` or the registered data folder)
with `ua_kernel.safe_open.open_directory`: folders reached through a
symbolic link, non-directories (code mounts are folders only), and folders the
runtime itself cannot open are skipped with a warning and a sandbox note. As
independent layers, `custom_tools/code_sandbox.py` (`sandbox_policy`) drops
symlinked or instance-private task and granted-read roots while passing the
planned link-free paths unresolved to `custom_tools/code_sandbox_exec.py`,
which opens every Landlock rule path from `/` component by component with
`O_NOFOLLOW` and `fstat` and refuses any symbolic link with exit 126 before
`execvp` (closing the check-then-use race). Control files, databases, secrets,
instance configuration, other people's folders, and other processes stay out
of reach.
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
(`access_control/execution_authorization.py` `require_host_execution`). With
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

Who a task works for is proven only by a protocol 1 authority token
(`custom_transport/protocol1/authority_tokens.py`), never claimed in message
fields. The gateway signs a root-task token with its `gateway` host certificate
key when it admits a person's request, guidance, or answer, naming the person
only by their opaque `person_ref` and binding the token to the root task and
request id (`bound_to.request_id`, lifetime capped at
`AUTHORITY_TOKEN_MAX_SECONDS`). The token travels unchanged in
`GatewayContext.task_context` down every delegation and reply, so a later hop
cannot widen it. No model-running process (neither the team lead nor any
worker) holds a signing key (decision 58).

The `scheduler` role and schedule signing live in the `team-services` process
(`team_services/scheduler.py`, holding both `team_services` and `scheduler`
roles in its host certificate; decisions 58 and 66). `team-services` maintains
one standing scheduler-signed protocol 1 schedule permit per active vouched
schedule (`run_permit_json`, bound as `schedule_permit:<schedule_id>`, plus
`owner_permit_json` as `schedule_owner_permit:<schedule_id>` for system-work
schedules that also name a vouched administrator owner), renewed within 2 days
of its 7-day cap and re-checked whenever the schedule's owner changes. System
work schedules (such as `internal_improvement`) get a scheduler-signed permit
naming `schedule_id` and no person. When a worker or the team lead claims a due
schedule, it attaches that standing permit with a fresh `schedule_run_<hex>`
context id in `GatewayContext.schedule_run` (`custom_agents/schedule_permits.py`)
and starts without asking `team-services`.

Neither a root-task token nor a permit carries roles. Every enforcement point
— the agent access hook (`custom_agents/access_runtime.py`), the secure tool
broker gate (`secure_tool_broker/access_gate.py`), the change ledger, the
gateway, working requests, person model runtime, runtime context, and team
transfer — routes through the single verifier and resolver
(`access_control/authority_verifier.py` and `access_control/task_identity.py`,
`resolve_task_identity`). The verifier checks the Ed25519 signature against the
issuer's host certificate, team and installation membership, current
revocations record, validity window (at stream storage time for queued work
per decision 52, else arrival time), and resolves `person_ref` live through the
team's people copy (`access_control/people_directory.py`, cached 30 seconds for
permits), so role changes, disabled or removed owners, revoked host
certificates, and deleted or turned-off schedules take effect promptly. Bare
schedule permits are refused anywhere a root-task token is expected.

Only when a schedule has no usable standing permit yet (a newly installed
schedule before permit upkeep, an expired or mismatched permit, or a heartbeat
item) does the claiming agent ask `team-services` with `run_context.sign` on
`svc.scheduler` (`custom_agents/scheduled_run_contexts.py`,
`team_services/scheduler.py`). The scheduler verifies the live claim against
the asking agent's session (`verified.frame.issuer.agent`, refusing others as
`claim_not_held`), verifies the schedule is active and vouched (or system
work), and returns a fresh scheduler-signed protocol 1 root-task token. If
`svc.scheduler` refuses or does not answer, the agent does not start the run
and releases the claim so the schedule is retried later. Schedule creation from
both the gateway (with a command token) and agents (with a root-task token)
runs through `schedules.install` on `svc.team` (`team_services/schedules.py`),
recording `owner_vouched` and storing the idempotent reply in the schedule
write transaction.

`build_process_env` and individually started runtime processes refuse the
retired `0.9` signing-key environment variables
(`ACCESS_GATEWAY_SIGNING_KEY`, `ACCESS_SCHEDULER_SIGNING_KEY`,
`ACCESS_CONTEXT_VERIFY_KEYS`, and their `_FILE` forms in
`ua_kernel.removed_env_vars.REMOVED_SIGNING_KEY_ENV_VARS`) fail-closed (the
one-time `0.9 -> 0.10` authority-token conversion and signing-key cleanup step
retired when `0.11` opened; `0.9` instances upgrade through `v0.10.0` first).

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
manager storage (`storage/access_repository.py`). Ancestor grants in
`AccessService.valid_grants` and `AccessService.plan_grants` are batch-loaded
through `AccessRepository.get_many` in at most 8 breadth-first rounds (with
chunked SQL `IN (...)` queries and deliberately no fallback to per-id `get`, so
any grant store passed to `AccessService` must implement `get_many`). Inside
`team_services/process.py`, all access decision services (`KnowledgeOperations`,
`TeamAccessRequestService`, `SharedWorkOperations`, and `TaskAccessListBuilder`)
share one `CedarAccessClient` evaluator process that `serve_team` closes on
shutdown after in-flight requests drain.

Every function tool call is decided the same way by one Strands
`BeforeToolCallEvent` hook that runs last (`custom_agents/access_runtime.py`),
so an earlier cancellation cannot use up a one-time grant. A one-time use
belongs to the call that took it. The hook gives each call a stable id
(`call_operation_id`: a hash of the agent id, the `tracking_id` Strands gives
the model step's message, the block's position in that step — or
`script:<parent_idx>` for inner `run_tool_script` calls — and the tool use id,
so two sibling calls in one step stay distinct even if a model server repeats
`toolUseId`; or an ephemeral per-call id when no unambiguous model step exists),
and the store records every spent grant on both sides (agent and person) with
that id in one all-or-nothing transaction (`access_grant_uses`,
`AccessRepository.consume` and `AccessRepository.consume_all`, with
`_use_row_matches_scope` binding person-side and agent-side rows to their
exact agent, task, and person scope). When a side is already covered by an
unlimited or standard grant, no one-time grant is spent on that side; when
checks in one call rely on one-time grants on either or both sides (including
folder and D15 share checks), `AccessService.decide_all` selects one minimal
cover across both sides (preferring grants already held by `operation_id`, then
agent-bound person grants carrying `GrantV1.for_agent_type` before general
unbound person grants, so a shared `TEAM` one-time grant spends one use rather
than two) and commits all needed uses atomically or rolls back every use on
refusal or conflict. When a concurrent call wins a non-held one-time grant
between evaluation and `consume_all`, `_commit_evaluated` excludes that grant
and re-covers from any remaining candidate grants already matched by Cedar
before refusing. A person's one-time grant created when an administrator
approves an agent's request (`person_lacks_access`) records
`GrantV1.for_agent_type` so another agent on the same request cannot spend the
requester's approval.

When one tool call needs more than one access decision — `shell` or `python_env`
running with `code:unconfined`, `resolve_after_action_report_review` saving a
lesson to `fn:knowledge`, `fn:web_research` tools (`exa_search`,
`exa_get_contents`, `brave_web_search_artifact`, `brave_llm_context_artifact`,
`capture_web_screenshot`) calling backing broker web services (`http:exa`,
`http:brave-search`, `http:crawl4ai`), `set_up_tools` calling
`procedure:tool_setup#status` when the call reaches the broker (a resumed
`set_up_tools` call that finds its stored run makes no broker call, so it is
decided on `fn:tool_setup` alone, spends no `procedure:tool_setup` use, and is
not stopped by a `procedure:tool_setup` block), execution job activation or SSH session tools
calling `ExecutionAccessGuard` (excluding `get_execution_ssh_command`, whose
guard call depends on in-broker tracked command state), or a file-using tool
(including `upload_execution_ssh_bundle`) checking folders — the hook bundles
every required check into one `AccessService.decide_all` call through
`custom_agents/call_access_checks.py` (using Strands'
`selected_tool._metadata.validate_input` — logging
`event=backing_check_input_unvalidated` when a non-`None` tool lacks it — and
shared `access_control/call_arg_rules/`, `assistant_gateway/attachments.py`, and
`custom_tools/path_rules.py` helpers so `code:unconfined`, `fn:knowledge`, and
`broker_claimable=True` backing broker checks are added only after the same
cheap input and state checks the tool runs first, running the real
`ExecutionAccessGuard` and local invalid-path refusal via `before_consume`
projected past pending spends on both sides whenever one-time grants would be
consumed and exact inputs can be built — with
`ExecutionAccessGuard._decide_for_holder` passing `include_one_time=False` so
held-access jobs and SSH sessions resting on any number of one-time agent or
person grants are refused before anything is spent — and evaluating folder
checks lazily via `extra_checks_if_consuming` whenever primary/extra checks
would spend a one-time grant or an active one-time folder/file grant exists for
the task). A refused secondary or backing-tool decision or invalid planned path
therefore leaves every one-time grant unspent; when one grant (such as a
tool-set grant) covers both the primary function check and a `broker_claimable`
backing check, `decide_all` records the backing `(tool_id, operation)` on
`access_grant_uses` so the broker can claim that exact row once. For allowed
calls, the hook pushes the
call's `operation_id` onto `ActiveToolCall` (`custom_tools/runtime_context.py`,
pushing `operation_id=None` for undecided calls so nested `run_tool_script` calls
never inherit an outer id), and `custom_agents/code_access.py`,
`custom_agents/folder_access.py`, and `custom_agents/after_action_report_knowledge.py`
pass that `operation_id` to their in-tool checks so Cedar still evaluates fresh
(honoring mid-call blocks, removals, levels, and scope) without taking a second
use, logging `event=unplanned_in_tool_decision` if a post-spend in-tool check
unexpectedly refuses or spends an unpredicted grant. One use covers one tool
call — including all commands in an unconfined `shell` or `python_env` call or
multiple file opens in one folder — and the next tool call is refused.

This per-call `operation_id` also preserves Strands interrupt/resume semantics
for tools that wait for a person inside themselves (`apply_change`,
`set_up_tools`, the access workflow and proposal tools): Strands runs the call
again from its start when it resumes, this hook included, and the resumed call
keeps its recorded use and takes no second one. Before keeping that use,
consumption rechecks the grant's active status under the access store's write
lock. A revocation committed before consumption takes that lock refuses the
resumed call. A sibling call of the same step, a later call (also one whose
model server repeats the tool use id) and the fresh call a task makes after a
restart all find the grant used: a paused call lives only in its process, so a
restart never resumes it, and its use stays spent. The use is still taken at
the decision, before the call runs, because that guarded update is what stops
two sibling calls from both passing on one use. Once a call passes its access
checks, a later non-access failure (such as a command error, missing or expired
linked account, unlisted host, or task stop) still uses up those one-time
grants. For broker-backed `fn:execution_control` SSH tools
(`custom_tools/broker_execution_ssh.py`), `fn:web_research` HTTP tools
(`custom_tools/broker_web_requests.py`), and `set_up_tools`
(`custom_tools/tool_setup_check.py`), trusted runtime code attaches the active
hook call's `operation_id` via
`custom_tools/secure_cli_tool.py::attach_active_call_operation_id`
(`call_operation_id`, never model-chosen, never attached by
`trusted_broker_context` for `secure_cli` or `model_keys`) in the broker request
context. `secure_tool_broker/access_gate.py` still evaluates Cedar fresh
(blocks, revocations, levels, and person side) and, for its explicit 5-tool
allowlist (`fn:execution_control`, `http:exa`, `http:brave-search`,
`http:crawl4ai`, `procedure:tool_setup`), claims matching hook-held
`access_grant_uses` rows on both sides (agent and person) via
`storage.access_repository.HeldUseMatch` (bound to team, agent, task, person,
tool, and allowed operation) in one `consume_all` transaction at most once
(`broker_claimed_at`), so agent and person one-time grants spend once across
hook and broker while mismatched, forged, or replayed ids cannot reuse a held
use (and direct broker callers without a hook continue to spend agent and person
one-time grants once normally). Other broker
actions are decided once at the broker gate without a hook call id. It skips calls the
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

Each catalog tool has an owner scope (`owner_scope` in `ua_definitions/access`,
`OwnerScope` in `custom_messages/contracts/access_v2.py`), which says who may
hold and give it:

- `team` (the default): the team's tools. Administrators hold and give them
  (`std:admin`); members give agents, for their own work, what they hold.
- `platform`: platform objects (settings, access, capabilities, restarts).
  Only administrators hold `full`; agents never do and only propose
  (`guard:agents-no-platform-full`).
- `administrators`: settings every person shares, such as model choice. Only
  administrators hold or give them at any level (`guard:admin-only-tools`);
  an agent holds them only for an administrator's work.
- `person`: a tool that acts on each person's own records, such as the clean-up
  of their chat history (`fn:history_cleanup`). It belongs to the person whose
  work or request it is, never to whoever acts: Cedar marks that person as its
  owner (`AccessService.person_owner`), so `std:owner` lets that person use and
  give it, and `std:admin`, which skips owned targets, gives administrators
  nothing over anyone else's. Only that person opens it to agents, only to
  TeamLead, only for their own work and never handed on: grants for everyone,
  for someone else's work, to workers, schedules, roles or people, and with
  delegation are refused (`AccessService.person_owned_refusal`), agents cannot
  ask for it with `request_access`, and its reviews are decided by that person
  alone (`AccessRequests.may_decide`). A block on it applies to the whole team,
  so only administrators add one. It belongs to no tool set (the catalog
  refuses one) and to no starter profile. Without the person's grant each use
  is reviewed by that person.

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
immutable" for `parent_grant_id` only. A grant an existing one covers is not stored, except that a finite-use one-time
grant (`uses_remaining is not None`) never covers another grant in
`grant_covers` so concurrent approved one-time grants each keep their own use
while reusable grants still replace them. Request routing (`AccessRequests.submit`, `may_decide`) checks
`request.work_id` and counts only reusable grants (`include_one_time=False`)
when deciding `person_lacks_access` and who may decide. `AccessRequests.submit_change`
counts matching one-time grants without spending them (person grants only when
`for_agent_type` matches), leaving `decide_held_change` to spend any one-time
grants on `fn:changes` and the change target together right before applying. In
`submit`, the "already held" short-circuit counts unspent one-time grants only
for `one_time` requests (so asking twice before using a one-time approval does
not open a duplicate Inbox request, while asking for `task`, `until`, or
`until_revoked` after a `held_access` refusal creates a real request). In
`may_decide`, if a waiting request's person no longer holds reusable access,
routing falls back to someone who `may_give` (an administrator) so every waiting
request can still be approved (granting the person too) or denied. Grants neither covers stay
side by side (lasting access plus a step-up for one task). The plan runs after the store's write lock is taken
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
the agent still apply. In Cedar a file is inside each folder up to its root, so a grant or block on a
folder covers everything below it. Every `TargetKind.FOLDER` block also emits a
forbid link (`block-file:<grant_id>`) targeting `File::<id>` alongside
`Folder::<id>` (`access_control/entities.py`), and `AccessService._evaluate`
normalizes those ids back to `block:<grant_id>`, so blocking a file path (via
`/access block`, `assistant_cli access block --folder`, or `restrict_access`)
stops file tools from opening that file while siblings remain accessible and
keeps the containing folder out of sandboxed code (`custom_agents/code_access.py`).
Every existing path component below a registered root must match the disk's
exact spelling (letter case and Unicode normalization) whenever files are
accessed or access targets are created (`access_control.folders.check_exact_spelling`,
`check_spelling_below`, `check_folder_id_spelling`, walking one `dir_fd` at a
time with `O_NOFOLLOW`, stopping at the first mismatched component without
opening anything below it, and probing per parent directory so case-sensitive
filesystems do not list directories for ordinary ASCII-letter names, while
names with no ASCII letters list the parent directly): `custom_tools/file_access.py`
runs the check after the access decision (so unauthorized callers get no
existence or filename oracle), `notify_user` runs the agent-side `file_access`
decision before gateway attachment validation, `assistant_gateway/attachments.py` and
`secure_tool_broker/task_files.py` runs it after the file's access decision,
like the file tools, and
`custom_agents/code_access.py` skips stored folder grants whose spelling no
longer matches disk with a structured warning and sandbox note. Non-existent
components (new files being created or future block/grant targets) are not
checked; if a block is stored on a path that does not exist yet and a file is
later created under a different letter case or Unicode form, the old block
will not match that file. At gateway startup,
`access_control.folders.report_folder_target_problems` inspects active stored
folder/file grants and blocks without modifying or deleting them, logging
structured warnings and storing problem-kind-scoped deterministic
administrators' Inbox notices (`AccessNoticeKind.FOLDER_TARGET_PROBLEM`) for
confirmed legacy file-path grants, misspelled grants/shares, or misspelled
blocks (targets that cannot be verified due to a transient I/O error are logged
and checked again at the next start without storing a notice, and store errors
are handled per item).
`AccessService.decide_folder` decides each file use (agent side, then person
side). `AccessService.reusable_folder_allowance` decides when a folder allowance
covers its direct children and returns the set of blocked direct-child ids
(skipping the second Cedar check on folder listings when neither side holds a
one-time grant). `custom_agents/folder_access.py` keeps allowed answers for up
to 10 seconds, keyed by team, access store version, agent, work/schedule/task,
person, level, scope (`folder` or `file`), and target id: a folder-level entry
holds its blocked direct-child exclusions so crawls beside a blocked sibling
still reuse one answer per folder while blocked files fall through to Cedar,
whereas a single-file share (or any file-only allowance) is kept only under its
exact `file` key and never opens siblings or the parent folder. Because the
access store version is part of every key, every grant, revocation, or block
applies to the next file. `request_access`, `restrict_access`, `/access`,
`assistant_cli access grant|block --folder`, and `propose_access_change` accept
folders (and blocks accept file paths as well), and a worker's task gets a
folder from TeamLead's access like a tool. A folder-kind access grant on a file
path links only `Folder::<id>`, so it never opens `File::<id>` (only blocks get
the extra file link); creating or applying a `TargetKind.FOLDER` access grant
on an existing file path is therefore refused at creation and apply time
(`access_control.folders.check_folder_target` across `AccessService.grant_refusal`,
`_prepare_hand_down`, `approve_pending`, `AccessRequests.submit`,
`GatewayAccessCommands.grant`, `assistant_cli._access_grant`, `ProposalCompiler`,
and `ProposalApplier`), naming the containing folder to grant instead (or
`/share` for a person's own file), while blocks on file paths and
`TargetKind.FILE` single-file shares remain allowed. `AccessService.grant_refusal`,
`_prepare_hand_down`, `approve_pending`, `GatewayAccessCommands.grant`, and
`assistant_cli._access_grant` run disk checks only after authority checks pass,
and `AccessRequests.submit` refuses `users/…` targets and agent/person blocks
before any disk check. `request_access` (`AccessRequests.submit`) and
`propose_access_change` (`ProposalCompiler.compile`, through its
`can_read_folder` callback) then run the file-path refusal and the
exact-spelling check at request time only when the requester can already read
the folder holding the named path (`access_control.folders.parent_folder_for_read_check`,
decided by `AccessService.can_read_folder`: the same agent-side and person-side
Cedar decision as a folder read, including what the team lead may hand on for
the task, with no decision record and no one-time use consumed; like the real
read, it checks only that hand-on's own folder on disk, so a folder that has
become a file is not readable here either). Otherwise no reply depends on the
disk: the request is stored unchanged and goes to review the same way whether
or not the path exists. A worker that cannot read the folder holding the path
gets from the team lead only a hand-down that waits for approval (checked when
it is approved); one that would be active at once is not made, because it
would need the disk check, so the request goes to a person instead
(`HandDownDiskCheck` `"pending_only"`). Automatic hand-down of folder and file
access is therefore limited to workers that can already read the folder
holding the path (tools are unaffected). Newly proposed data folders are not
checked until `ProposalApplier` runs after administrator approval.
Rationale: the request-time checks only save a review round trip, and checking
paths the requester cannot read gave it an existence and spelling oracle (PR
#228 review, CRIT-1/F10). Because more defects now reach the apply step, a
confirmed target defect found there (`FolderTargetRefused`: a file path, a
misspelling or a malformed id; `ProposalFolderTargetRefused` from the compiler)
closes the request as `AccessRequestStatus.REFUSED` with the reason in
`apply_error` and nothing stored (the applier rolls back first, then
`AccessRequests._close_refused` records the outcome in a second transaction that
closes the request only while it still waits, keeping the `grant_ids` of a
hand-down that waited for the approval, which closing denies), logs
`event=access_request_closed_refused` (a refusal that leaves the request waiting
logs `access_decision_folder_target_refused`), and the gateway sends signed
protocol 1 `access.resolved` to `team_services`, which delivers
`access.decision` (`state="refused"`, `code="invalid_target"`, and the reason)
to resume the waiting task (which still reads the stored decision and reason
from the access store via `decision_response`, including in the batch restart
directive). A target
that cannot be checked right now (`PathSpellingUnverifiableError`, including a
data folder root that cannot be opened) keeps the request waiting so a later
approval can apply it. The Inbox shows a refused approval as **Approved, not
applied** with the reason, chat buttons close with it, and workflows show it as
`apply_failed`: it holds its step open until a request made after it in the
same step succeeds (it granted nothing, so the corrected request replaces it).
Misspelled existing targets are refused with the disk's exact spelling up to the
first mismatched component at every grant, block, restriction, request, proposal,
and share creation site. `AccessService._prepare_hand_down` refuses to hand on a folder when the
grantor holds a block on a path inside it (`access_control.folders.paths_inside`,
the rule the sandbox uses), because the worker holds no such block and would
reach the blocked path through the folder. That refusal is
`HandDownBlockedInside`; when a person approves a worker's folder request with
"Keep", `AccessRequests._give_specs` catches it and gives the worker its task
grant on the reviewer's authority, as "approve for this task only" does, and
logs `event=approval_worker_grant_by_person` with the block ids. A block added
after a folder was already handed on to a running task does not take that
task's grant back; the grant ends with the task.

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
could give the access decide. The gateway then sends a signed protocol 1
`access.resolved` frame (with an `access_request` authority token) to
`team_services` on `work.team`, and `team_services` delivers `access.decision`
(carrying the recorded outcome) to the task's current live holder on
`work.control.<agent>`. The agent verifies the sender and audience, reads the
recorded decision from the access store (never granting anything unrecorded),
and resumes the interrupted call, or the task after a restart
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
without silent truncation. All web API tool `hosts` (in `ToolDefinitionV1`,
`ProposedHttpToolV1`, and `ProposedHttpToolChangeV1`) are normalized and
validated by `custom_messages/contracts/access_v2.py::validate_host_name`:
exact ASCII names up to 253 characters, single trailing dot removed, with
dot-separated labels of 1 to 63 ASCII characters that start and end with an
ASCII letter or digit and allow `-` and `_` only inside labels (refusing
non-ASCII hosts with a punycode suggestion and refusing labels starting or
ending with `-` or `_`). With authorization off, `apply_by_agreement` returns
the same diff rows for `tool_changes` and impact rows for `tool_removals` on
`confirmed=false` for the person to read, and on `confirmed=true` applies the
change or removal directly (for `tool_removals`, verifying baselines, removing
files atomically, revoking active links and clearing setup states via
`AccessRepository.revoke_links_for_tools`, and restoring removed files on
error); the owner chose not to make the agent confirm what it saw a second
time. Both replacements and removals still refuse if the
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
new tool file, atomically replaces changed `proposed-*.yaml` files, and
atomically unlinks removed `proposed-*.yaml` files in `control/access/tools/`
without following symlinks (`access_catalog/instance_tools.py`,
`write_instance_tool` / `replace_instance_tool` / `remove_proposed_tool_file`
and `safe_open.remove_file`), journaling replacements via `ReplacedFile` and
removals via `RemovedFile` in `access_control/decision_effects.py` (published
inside `decision_effect_transaction`; pre-upgrade `access_decision_recoveries`
rows upgrade in place on open with `removed_tool_files: []`), reloads the
catalog, and stores grants, blocks, data folders, explicit revocations, atomic
cleanup of all active/pending grants, whole-tool and `tool_id#...` operation
blocks, active account/gate links (`reason="tool_removed"`), and
`access_tool_setup_states` for removed tools (re-checking revocation authority
under the database write lock), and the request outcome in one transaction
(`AccessRepository.apply_together`) under the decision's claim; if anything
fails, including a busy database, or during crash recovery
(`ProposalApplier.recover`), the new tool files, replaced files (restored to
their recorded bytes unless modified externally), removed files (restored
atomically via `safe_open.write_bytes_exclusive` unless recreated externally,
which logs `access_decision_artifact_changed`), downloaded programs and
MCP servers it wrote are taken back, so nothing is half applied. Because the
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
then reports which links exist. Each tracked `PendingFollowUpLink` keeps its
`frame_url` (`card_view_url(form.form_url)`) alongside `url` and
`expires_at_utc`. While any form is open and unexpired,
`GatewayAccessInbox.review_view` returns only those active `follow_up_links`
for the approving person (never for other viewers) so reloading mid-flow keeps
inline broker cards (or fallback link buttons), and replaces each finished form
with plain-language `follow_up_outcomes` text so Web Chat and Settings Inbox
automatically dismiss both inline-card prompts and completed credential buttons. When a form passes `expires_at_utc` before the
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
`assistant_gateway/person_departure.py`) and calls `people.set_standing` on
`svc.team`, which only a gateway-signed administrator command token can send;
`team_services` acts on the standing in the people copy
(`team_services/person_standing.py`, idempotent via `CommandOnce`), serializing
hold/restore/purge with `PersonDepartureRepository.person_departure_lock`, and
runs the same idempotent sweep for every disabled or removed person at start and
periodically while holding the team lock.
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
resumed call re-checks the stored request's change id, plan digest, owner and
change kind against a fresh description, atomically consumes any deferred
`fn:changes` one-time grant together with claiming the approval once
(`decide_call_and_claim_change` / `AccessRepository.consume_and_claim_change`),
and applies the plan in the agent's process. Changes that apply directly under
held access (`fn:model_choice` and `fn:team_skills`) consume any one-time
grants on both `fn:changes` and the change target together right before
applying (`decide_held_change`), never while staging or waiting in the Inbox.
When the same change's digest, owner or kind
no longer matches (for example after an upgrade that tightened who may approve
it, or if the plan file changed), trusted code uses up the approval and records
why so a stale approval cannot be reused; a request for a different change id
is refused without consuming that other change's approval. A request that was
waiting before such an upgrade can still be decided by the person it named
then, but nothing applies: the resumed call refuses it and uses up the
approval. `ChangeApproval` carries the described or approved `plan_digest` in
all three approval modes (person approval, held access and agreement); the
owner and kind re-check runs only when a person-approval request resumes. Only
`RuntimeSettingsService` compares that digest with the plan it reloads and
refuses when it is missing or differs today; the other change services do not
yet. For runtime settings (`custom_agents/runtime_settings_service.py`), a
plan's decision class is the most restrictive class of its changes
(`operator_only`, then `lead_managed`, then `user_authorized`), `describe` sets
`owner_person_id` to the requester only when every change in the plan is
`user_authorized` (mixed plans wait for an administrator), and `load_plan`
refuses stored plans whose class no longer matches their changes or the
setting registry. With authorization off the person's conversational agreement
applies it. One narrow class applies at once instead: a settings plan that only
switches an agent type's model (provider, model, reasoning, context window
and input settings; `custom_agents/model_choice.py`) is the `model_choice` change on
`fn:model_choice`, a tool only administrators hold (Cedar
`guard:admin-only-tools`), so it applies when TeamLead holds it for an
administrator's work (the Trusted profile gives it) and that administrator
gets a notice. The owner asked for it because model switches are frequent,
bounded and easy to undo, while everything else keeps the review.

A person's chat transcripts and finished tasks are kept until they are
deleted; only the person, through TeamLead, deletes them (owner's decision
2026-10-27), apart from removing the person from the team.
`custom_agents/history_cleanup.py` gives TeamLead `get_history_overview` (the
person's conversations, sizes and ages) and `plan_history_cleanup`, which
stages an exact plan for the person the task verifiably works for: by age,
by named conversations of theirs, or both, for chats, finished tasks or both.
It leaves out the conversation the request is asked in and conversations with
unfinished work, including tasks waiting for a person regardless of age.
That exclusion is checked again before applying a plan. In a scheduled run only a schedule the person made
themselves (`ScheduleManagementClass.USER`) may stage one. `apply_change`
applies it as the `history_cleanup` change of `fn:history_cleanup`, each
person's own tool (owner scope `person`): at once when the person gave TeamLead
that tool at `full` (Settings > Access or `/access grant`), otherwise after the person
approves the exact plan in the Inbox, whose card names the conversations by
the start of their first request and keeps only ids, dates and counts once
decided (`ChangeProposalV1.effect_after_decision`). The manager never opens the
gateway's database, so the clean-up is an order in the manager's database
(`storage/history_cleanup_repository.py`), which both processes already open.
TeamLead's process deletes the manager's records in one transaction (turns,
summaries and tags, conversation artifacts and their files, memory-review jobs,
any residual legacy 0.10.x memory-graph and SQLite vector rows, finished tasks
and the tasks delegated from them) and leaves
the order for the gateway; a gateway loop in both authorization modes
(`assistant_gateway/history_cleanup.py`) deletes the chat transcripts and their
copies, sends the person an Inbox notice with what was deleted and how it was
approved, and closes the order. Each side logs a `history_cleanup` access
event. The manager commits the deleted-row counts (and empties any retired
SQLite vector tables) with the deletion, so a retry only finishes remaining
file or saved-Ask-page removal (and, for an order journaled by an earlier
release with `case_memory_ids`, empties the retired SQLite vector tables). It never
replays SQL against a conversation that has started afresh and reused turn
indexes. The gateway similarly journals its original counts and upload paths
in `gateway_history_cleanups` in the same transaction as record deletion;
failed file removals keep the order waiting. The notice therefore reports the
original clean-up after a retry. Journals stay with their manager order for
30 days so concurrent retries still find the original result, then are
removed. These are runtime records, excluded from
team transfer. The manager finishes interrupted orders at start and in
maintenance. An age sweep leaves explicitly cut conversations to their own
boundary, and preserves known conversations with no selected turns, so a
kept turn's question stays even if the gateway wrote it just before the cutoff.
Remembered facts are not part of it. A message that follows up a deleted
conversation before the gateway applied its part starts the conversation
afresh (`custom_agents.conversation_runtime`). Staging a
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
the work other agents are running. Work on a task the manager delegated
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
tasks, so TeamArchitect stages a fresh plan that lists them. The review lists the
tasks in one line of at most 1000 characters, naming them while they fit and
always giving the exact count; a busy manager used to produce a longer line,
which could not be shown for review at all.

Other agents' work comes from their own answers. The team's agent records say
which agents are live, but not which task each runs, so while it captures an
`all` restart's state (when staging, before a person is asked, when applying,
and for `get_runtime_restart_status`) the team lead sends every other live agent
a full `agent.status` request and names each one's work by the task it reports.
It asks them all at once and waits at most five seconds in total
(`TEAM_STATUS_TIMEOUT_SECONDS`), however many agents there are. An agent that
does not answer in time, refuses or cannot be reached is recorded as not
answering (`answered: false`, with its task, counts and running flag left empty
rather than false or zero) and counts as `<agent id>#not-answering`: the person
approves interrupting whatever it runs, and the review lists those agents on a
line of their own. An agent a live host runs without a session cannot be asked;
its host's record lists it (`components`), so it is recorded too, under
`<host>#<component>#no-session`, with why it has no session, and the review lists
it on another line ("runs without a session, so nobody can ask what it is
doing"). Every key an answer cannot set holds `#`, which no task id, agent id,
host id or component may contain (the contract's id patterns), so one agent's
answer can never equal another agent's key and switch off its re-check. The
approval keys stay free of ages, counts and clocks, so the same work gives the
same `runtime_state_digest`. On a re-check the same rule as
for tasks applies: an agent that answered and no longer does is refused (it may
now run a task nobody approved), one that did not answer and now reports a task
outside the approved ones is refused (nobody can tell whether it started after
planning), and one that did not answer either time keeps the approval, since a
team with an agent that hangs is when a restart is needed most. When the team
lead cannot ask yet (its process has not joined, its own session is not open, or
it has not read the team's agents), an `all` restart is refused with that reason
rather than shown as interrupting no other agent's work, or every other agent's;
a `manager` restart does not need the team.

The capture runs in the tool's worker thread (Strands runs synchronous tools
there; `apply_change` describes and applies plans there). It runs the requests
on a private event loop in that thread, and they reach the other agents through
the process's host, which works on the team lead's own loop; that loop is free
while the tool waits, so the capture never waits on a loop it blocks. A capture
on an event loop is refused (`event=runtime_restart_capture_on_event_loop`).

Plans need schema 4, which records whether each other agent answered. Plans of
earlier schemas are refused rather than converted: schema 3 plans took other
agents' work from what they reported on their own, and their review never said an
agent was not answering. The stored version is read before the plan is
validated, so approving, applying or checking such a plan gives one plain
sentence (planned by another version, ask TeamArchitect to plan it again) and no
validation detail. Plans last an hour, so only a plan staged just before an
upgrade is affected.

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
Remote MCP server URLs are strictly literal (`mcp_control/registry.py`,
`mcp_control/transports.py`, `secure_tool_broker/mcp_runtime.py`): `server_url`
never expands `$NAME` or `${NAME}` environment variables and rejects unencoded
`$`, operator environment materialization applies only to `headers` and `stdio`
fields (`command`, `args`, `env`, `cwd`), `server_url_env` is restricted to
operator-owned static/profile configs and non-secret, non-internal variables
(never `docker/secret_env_vars.yaml` entries, removed secret variables,
`SECURE_TOOL_BROKER_*`/`SEALBOX_*` prefixes, or `*_FILE` variables) with no
re-expansion of the resolved value, and legacy stored records violating these
rules are refused at approval, team transfer import, and broker connect time
before DNS resolution.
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
stored field visibility, and sets a configurable browser-like default
`User-Agent` (`security_layer.api_request_user_agent`, defaulting to Chrome's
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
that share the gateway's event loop. The `/accounts` command and its
share/private wording are named once in `ua_kernel.chat_commands`, while
`/link`, `/setup`, `/auth model me`, and `/upgrade` are named in
`custom_messages.contracts.chat_commands` (which uses account-link enums from
`custom_messages`); the gateway, the broker, and the agents' runtime build
their hints from these two modules. Everything that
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
`ua_kernel/auth_methods.py` (`SIGN_IN_TOOLS`: `cli:github`, `cli:google`,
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
(`message_routing.requester_bound_primary_route`), like setup pages. Worker
credential and signup escalations routed to an agent travel as signed protocol 1
`task.question` frames with `purpose.type="setup"` and `can_answer="lead"`
(`custom_agents/protocol1_delegation.py`); legacy agent-to-agent
`SecureCredentialCollectionRequest`, `SignupAutomationRequest`, and
`SecureCredentialCollectionResult` wrapper paths were removed in Step 7a.

**Presentation-only turn-decision schema trimming.** All five model-facing
turn-decision models (`ModelAgentTurnDecision`, `ModelWorkerTurnDecision`,
`CompatibleModelAgentTurnDecision`, `CompatibleWorkerTurnDecision`, and
`FireworksModelAgentTurnDecision`) inherit `_ModelTurnSchemaBase`, whose
`model_json_schema` defaults to `_TurnDecisionJsonSchema`
(`custom_agents/structured_llm_messages.py`). Because Strands and the provider
adapters call `model_json_schema()` with no arguments, overriding the default
schema generator on the model-facing base keeps presentation trimming in one
place while leaving internal message contracts (`custom_messages/contracts/`),
`data/schemas/`, and Pydantic validation unchanged:

- Automatic JSON Schema `title` annotations are stripped while preserving
  property/definition names and literal data (`default`, `const`, `enum`,
  `examples`).
- OpenAPI `discriminator` blocks (whose `#/$defs/...` mapping pointers break
  when Strands flattens `$defs`) and redundant `default` values beside each
  `oneOf` variant's `action_type` `const` are omitted, and `action_type` is
  added to every `oneOf` variant's `required` list so every variant remains
  strictly and uniquely identified by `action_type.const`.
- Runtime-owned or constant fields are hidden from JSON Schema only via
  `_HIDDEN_CONTRACT_SCHEMA_FIELDS` (validated fail-fast at import time, with
  orphaned `$defs` pruned) and `SkipJsonSchema` (`ModelTaskAnswer.message_class`,
  `ModelScheduledMessagePayload.created_at`). `turn_action_outbox_runtime._supply_reply_linkage`
  enforces the batch's source task (`_history_task_id_for_content`, regardless
  of incoming message type) as `parent_task_id` on
  `SecureCredentialCollectionAction` and `SignupAutomationAction` before durable
  outbox serialization and before dispatch: missing or empty values are filled
  quietly, and a non-empty supplied value that differs is overwritten with a
  `*_parent_task_id_corrected` repair anomaly.
- Embedded contract descriptions are shortened for the model schema via
  `_CONTRACT_SCHEMA_DESCRIPTIONS` (validated fail-fast against real, visible
  fields, and pinned in `tests/test_turn_decision_schema_trim.py` against the
  underlying contract docstrings and `Field` descriptions so contract edits
  cannot drift silently) without altering internal contracts.
- Role-scoped schema differences: TeamLead hides `manager_escalation` on
  `delegate_task` (`SkipJsonSchema` on `ModelDelegateTaskAction`,
  `FireworksModelTurnAction`, and `CompatibleModelTurnAction`) because TeamLead
  never escalates to itself, while `ModelWorkerDelegateTaskAction` and
  `CompatibleWorkerTurnAction` keep `manager_escalation` visible for specialists
  that pass explicit `attachment_ids` when escalating. Both roles keep
  `after_action_report` visible on `task_response` because TeamArchitect also
  answers delegated worker escalations. `CompatibleWorkerTurnDecision` validates
  its action batch against `ModelWorkerTurnDecision` via
  `_canonical_decision_model`, and its recovery prompt names
  `ModelWorkerTurnDecision`.
- `scripts/measure_turn_decision_schemas.py` reports the exact Strands-flattened
  `inputSchema.json` and per-variant character counts for all five models.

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
3. The plan (`custom_messages/records/tool_setup_runs.py`) turns the gaps and the tool's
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
   versions) holds each piece's state. If the task already has an open
   same-person workflow (for example, after a `custody.moved` `reassigned` move
   where a new TeamLead starts a fresh `set_up_tools` call), the run re-links
   each `PIECE_ACCESS` piece to its matching open unblocked `capability` step
   (a single-piece run attaches only when a piece links to a step, and
   attaching to an already-announced workflow skips repeating the chat notice;
   replaying a call after a crash between workflow publish and run storage
   matches its own `{task_id}:set_up_tools:{run_id}` idempotency key and
   re-runs `_publish` so sign-in, account-link, and app pieces keep their
   workflow step links);
   otherwise the call publishes one access
   workflow for two or more pieces (or any outside step, which the person marks
   done on the workflow page), with TeamLead's `extra_steps` and a final work
   step (`access_workflows_v2` enforces at most one *open* workflow per
   `(team_id, owner_id, source_task_id)` via partial unique index
   `access_workflow_v2_one_open_per_task`, so an earlier completed or cancelled
   workflow does not block publishing a fresh workflow); pre-checks every
   unsubmitted access piece for denied covering steps; asks for TeamLead's
   missing access (found again by the call's id); stores the `ToolSetupRunV1`
   row only after workflow attach/publish and access submission succeed (if
   anything raises after publish or after a request is submitted, rollback
   withdraws the call's waiting requests and cancels the newly published
   workflow via `AccessWorkflowService.cancel_aborted` so refusals leave no
   waiting setup run, waiting request, or open workflow); and
   pauses the turn with a local Strands interrupt (`tool_setup_run`), which
   `task_steering_runtime` keeps local like access requests and records as the
   task's blocker. `custom_agents/tool_setup_run_runtime.py` then opens every
   page that may start (one signed protocol 1 `tool.setup.request` per page to
   the gateway's edge queue for the person's chat, carrying `delivery_ref`,
   `root_task` authority, and `step_id` persisted on `gateway_tool_setups`, all
   at once), hands the worker its access with
   `AccessRequests.give` once TeamLead holds it, applies each signed
   `tool.setup.result` (`ToolSetupResultV1`) and access decision, offers an
   expired or unwatched page again (at most three per tool and kind), stops at
   a closed page or a denial, and resumes the turn: the live interrupt is answered, or after an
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
   results are sent when a page ends; on every team-lead-available transition
   (`manager_transitions.handle_available`, after the notice and the apps'
   hook), which the lead follower reaches through
   `GatewayManagerClient.set_lead`; when records the follower read name the
   lead chats already go to (`GatewayManagerClient.confirm_lead`,
   `manager_transitions.handle_lead_confirmed`, no transition), once per
   stretch of read records, so a route saved by the previous run whose lead
   is still live gets them without waiting for a lead change; and by a retry
   with backoff (1 to 30
   seconds) after a failed publish or an unexpected error while a lead is
   known; the retry gives up after eight passes in a row in which a kept
   result failed with an error (`event=gateway_tool_setup_resend_gave_up`)
   and the next start or transition tries again, while a pass that cannot
   even list the kept results (the database is down) is retried like a
   failed publish. No retry starts once the gateway began to stop
   (`event=gateway_tool_setup_retry_skipped_closed`); after the next start
   the lead follower sends what is still kept. The start decision itself
   sends nothing: the gateway starts its transitions after it, so the
   follower's first regular check (within 5 seconds) confirms the lead it
   set or kept at start and sends them. With a team view, kept results go
   only to a lead that records the follower read named
   (`GatewayManagerClient.lead_from_records`, set by `set_lead`,
   `confirm_lead` and the start decision's `note_lead_from_records`,
   cleared while the records are not read, on a refused join and when the
   route is cleared). While the team's records are not read yet the follower
   keeps the saved route, which chats may still reach
   (`event=gateway_tool_setup_resend_deferred` at start), but no kept result
   goes to it, not even when a page ends, including start-up page recovery:
   the previous run's lead may be gone. Such a pass stops with no retry
   (`event=gateway_tool_setup_resend_waits_for_records`,
   `reason=lead_not_from_records`), and the follower's transition or
   confirmation sends the results once the records name the lead. With no
   lead routed at all, for example while the team lead restarts, the result
   is kept as `no_route` (`event=gateway_secure_result_not_sent`). A start
   decision from read records notes that they name the lead without
   sending, so a page that ends at start sends its result at once. A
   gateway without a team view, which uses its saved route as it is, sends
   them at start instead. One pass at a time sends them, oldest first, and
   reads them afresh, so a result is never sent from two places at once; a
   missing lead or a failed publish stops the pass, while an error on one
   result is logged (`event=gateway_tool_setup_resend_failed`) and the pass
   goes on. A result that can never be sent (its chat no longer exists, or
   the kept copy cannot be read) is marked `unsendable` and logged once
   (`event=gateway_tool_setup_result_unsendable`). The stored result leaves out
   the broker session id, which for an account link is the form's bearer. A
   result is "sent" once it is accepted into the queue of the lead known
   then, and nothing sends it again. Two cases can still lose it, as they
   can lose any message the gateway sends then: a lead that stops before the
   gateway sees it leave the team's records (at most about 35 seconds); and,
   while a lead on another message contract drains, a result for a task it
   still holds, which goes
   to the new lead the chats go to: that lead does not hold the task, so it
   tells the person to send a new message, while the draining lead's own
   setup-run recovery continues the task (`resume_ended_setup_runs`). Moving
   setup results to protocol 1 ends these cases. The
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
   verified person) and uses a ready tool without checking. The broker's single
   periodic janitor (`secure_tool_broker/janitor.py`, running ~10 minutes after
   start and every 6 hours thereafter) includes the tool setup re-check for ready
   states nobody used or checked for `security_layer.tool_setup_recheck_days`
   days (default 30, 0 off; `secure_tool_broker/tool_setup_recheck.py`) and
   sends one Inbox notice per problem. Rationale: a model re-checking before every use costs a call each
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
exact permit for its control state (`storage/schedule_permits.py`).
The tool stages the exact change (`system_schedule` on the platform tool
`fn:system_schedules`), a person approves it in the Inbox (its agreement with
authorization off), and `apply_change` rebuilds the change from the stored
request, checks that the schedule and the change are unchanged, and issues the
permit in the approval's mode. Objective tools issue `held_access` permits for
the Objective's own work-session schedule; people's commands on schedules the
runtime manages need a person who could approve such a change, decided by the
team services with the person from the command token and their current roles
from the people copy (`team_services.schedules.SystemScheduleCheck`, the
gateway's own `PersonChangeCheck`, which the gateway also uses for showing
controls). The decision runs in the team services' worker thread before the
store checks the listed version and the permit, so a change made meanwhile is
still caught in the write.
All gateway operational commands (memory, knowledge, topics, schedules, task
and Objective controls, and person standing) run on `team_services` via
`svc.team` and name their person only through the gateway-signed command token
(`team_services.people.command_person`), carrying no person, roles or authority
flag in the body (`manager_control_runtime.verified_command_person` remains only
for pre-upgrade retired 0.9 commands). Until 2026-10-07 the manager trusted a
person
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

Catalog credentials never read process environment variables, `team.env`, or
`*_FILE` pointers (`secure_tool_broker/credential_catalog.py`). The broker's
environment holds internal secrets such as the gateway signing key and the
broker token. If an agent could point a catalog key at an environment variable,
a brokered action could send those secrets out, and an unset name would tell the
agent which variables exist.

`credential.register_existing_source` therefore:

- accepts only password-manager items an agent can name (`bitwarden`,
  `onepassword`, `keepass`, `vault`; Sealbox is refused for the reason given
  under temporary credentials below). A request that names `source: env` or an
  environment variable is refused before any catalog or source lookup with
  `credential_env_source_unsupported`; the log names owner, agent and the
  requested variable (cut to 128 characters), never a value.
- over an existing key, follows the same ownership, active-link, and exact-layout
  rules as `credential.collect` (described below): person-approved credentials
  and keys bound by an active `AccountLinkV1` are refused before probing any
  password manager, and over an agent-registered key only non-secret details may
  change, so an agent cannot hijack a linked key or re-point an existing key's
  secret at another item.

Team-wide credential onboarding template overrides
(`secure_tool_broker/credential_templates.py`, default
`<instance_root>/credential_template_overrides.yaml`) are read-only for agents:
`template.save_approved_variant` is removed from `CredentialCatalogProvider` and
`broker.yaml` (and explicitly refused in `execute_credential_catalog_action`),
session creation in `secure_tool_broker/service.py` never writes template
overrides from caller-supplied `user_approved` flags, `save_approved_template_variant`
requires keyword-only `verified_approval=True` and rejects caller `path` params
and built-in `template_id` collisions, `load_credential_templates` ignores any
override attempting to shadow a built-in template ID, and both template loading
and team transfer export/import resolve paths without following symlinks on the
target or below `instance_root` (`ua_kernel.safe_open` and
`secure_tool_broker.private_files.write_private_file`).

Catalog entries saved by older versions with `source: env` are no longer
resolved. Using one fails with `credential_env_source_removed`, also when a
later password-manager fallback on the same field fails, because re-entering
the credential is what fixes it. The broker logs one warning per such entry,
listing each env field with its variable name but never a value
(`warn_legacy_env_catalog_entry`), at startup and when a team transfer imports
the entry (`secure_tool_broker/credential_transfer.py`); neither refuses to
start or import. The startup scan reads the catalog read-only and decodes rows
one at a time (`scan_all_credentials_readonly`), so one unreadable row is
logged with its owner and key and does not hide the others. An entry whose only
references are env or Sealbox can be removed through the deletion form, inside
the same per-key lock and compare-and-delete flow as any other deletion; an
entry that also names an external password-manager item cannot, so the warning
tells the person to re-enter it through the secure form or `/link`.
`CatalogSourceRef` keeps its `env_var` and `file_fallback` fields and its
`source` field description unchanged but unused, so the frozen team-transfer
formats do not change and the warning can still name the old variable.

### Temporary credentials and the broker janitor

People can save a Sealbox-backed password, token, or auth file with an expiry
timestamp through the broker's secure credential collection form (presets from
15 minutes to 3 months, or a local date and time at least 5 minutes in the
future; `secure_tool_broker/credential_expiry.py`,
`secure_tool_broker/credential_collection_form.py`). An agent may pre-fill a
proposed UTC `expires_at` in `SecureCredentialCollectionRequest`, or store a
secret it already holds in a task file through `credential.capture_file`
(`secure_tool_broker/credential_capture.py`). Only those three paths — the
person's form submission, team transfer import (re-applying remaining TTL), and
`credential.capture_file` — may set or clear an expiry; direct
`credential.collect` and `credential.register_existing_source` calls cannot set
or clear one, and non-Sealbox write sources refuse an expiry
(`credential_expiry_unsupported_source`).

- **Agent file-only capture (`secure_tool_broker/credential_capture.py`).**
  `credential.capture_file` (`procedure:credentials`, level `write`) lets an
  agent save an auth file or temporary secret it already holds in a task file
  into the verified task person's Sealbox tenant without the secret ever
  crossing a tool parameter, reply, log, or notice. Rationale for its
  invariants:
  - *File-only single read*: tool parameters are kept in the model's context,
    transcripts, and logs, so passing a secret as a broker parameter would leak
    it outside Sealbox (the one owner-accepted exception is writing a temporary
    password an agent already holds as text to the person's `scratch/` folder
    with the file tool and capturing it immediately; no secret is ever passed
    to `credential.capture_file`, `credential.collect`, or other broker tools).
    Capture parameters use a strict allowlist that rejects secret-bearing keys
    (`capture_secret_param_rejected`) and require `credential_key` and
    `field_name` to already be in normalized Sealbox form; the broker locates
    the file via `secure_tool_broker.task_files.locate_task_file` (the person's
    folder plus `team/` and `agents/`, naming refusals by `folder_id` only,
    never host paths), requires a `BrokerAccessGate` and checks folder write
    access (`access_gate.decide_folder_for_context`, returning
    `capture_folder_check_unavailable` on backend/storage errors), then reads
    the file once through `ua_kernel.safe_open.opened_file` (no symlinks,
    regular UTF-8 files only, non-empty, capped at the broker's 256 KiB
    credential file limit).
  - *Required bounded expiry*: an agent-stored secret must not outlive its
    intended use (an explicit owner decision), so every capture requires a
    timezone-aware UTC `expires_at` between 5 minutes and 90 days ahead
    (`validate_capture_expiry`), reusing `collect_credential`'s Sealbox `--ttl`
    and catalog `expires_at` storage so immediate expiry checks, the janitor,
    link revocation, and team transfer apply identically to form-entered
    temporary credentials.
  - *Strict person scope, fresh-record re-capture, record locks, and agent
    provenance*: an agent — or untrusted text that steers it — must never be
    able to supply a secret to overwrite a person's existing credentials or
    modify team-wide credentials. Captures work only for a verified `user` task
    context (never system work, never team scope) and write each capture to a
    fresh Sealbox record name (`agent-capture:<key>:<nonce>`). On re-capture of
    the same person's own Sealbox-only `agent_file_capture` row (including
    after team transfer or instance rename), `collect_credential` commits the
    new catalog row and deletes the old record via
    `allow_drop_captured_for_person=person_id` (queued under `agent_capture` if
    deletion fails); `capture_file` never passes `allow_drop_stored_records=True`
    and can never drop records of a person-entered, external-source, or team
    credential. Inside `credential_key_lock`, Sealbox writes, janitor deletes,
    and pending dropped-record retries acquire per-owner normalized Sealbox
    record locks (`sealbox_record_locks`) in sorted order before entering
    `_scope_catalog_lock` so aliased catalog keys cannot race. The team-key
    check runs only pre-write, and any exception after
    `write_credential_to_source` before catalog commit routes through
    `_rollback_new_sealbox_writes` so a failed re-capture leaves the prior
    record's value and TTL untouched. Both agent-callable catalog saves
    (`credential.collect` and `credential.register_existing_source`) also
    enforce three shared ownership and link invariants (checked pre-write /
    pre-lookup and again inside the commit lock):
    1. *Active account link protection*: when `access_gate` is wired (always in
       `SecureToolBrokerService`, failing closed with
       `credential_links_check_unavailable` if the link store is missing or
       raises), both actions refuse to create or overwrite any `credential_key`
       bound by an active `AccountLinkV1` in that scope
       (`credential_linked_key_form_only`), even when the catalog row is absent
       (blocking dangling-link hijacks). Deleting any credential via the broker
       deletion form revokes all active links in that scope first
       (`secure_tool_broker.janitor.revoke_credential_links_before_delete`,
       failing closed before Sealbox or catalog deletion), and
       `secure_tool_broker.account_links.create_link` acquires
       `credential_key_lock(scope, credential_key)` so link creation cannot race
       with deletion or agent saves (strict lock order: `_NEW_CREDENTIAL_LOCK`
       released before `create_link` -> `credential_key_lock` ->
       `sealbox_record_locks` -> `_scope_catalog_lock` -> leaf `AccessRepository`
       calls).
    2. *Person-approved credential protection*: both actions fail closed with
       `credential_replacement_form_only` over any existing row not created by
       that same agent action (protecting person-approved metadata, secrets, and
       `approved_by="user"` provenance — including the metadata-only
       `skip_secret_store_write` path — so only the person's secure broker form
       may edit or replace person-approved credentials).
    3. *Exact-layout rule over agent-managed keys*: over an existing unlinked
       agent-created key, field names and secret/non-secret status per field must
       stay identical (no field added, removed, or reclassified), only existing
       non-secret metadata values may change, and every existing secret field
       either stays untouched (by omitting it from the request or, in
       `credential.register_existing_source`, naming its exact current stored
       password-manager references) or, in `credential.collect` only, rotates to
       a store-generated value (`store_generated_secret`) on its existing stored
       record; any other change is refused before writing with
       `credential_replacement_form_only`.
    Rotation never touches a field registered from an existing source
    (`value_source="existing_source"`): that value belongs to an environment
    variable (in entries saved by older versions), a password-manager item or
    a record the broker did not write.
    Agents never name a stored record (`credential_record_name_not_allowed`),
    because a name an agent picks can point at a record that belongs to
    something else, such as the person's stored sign-in or model key in the
    same Sealbox tenant, or another key's Bitwarden item through the broker's
    shared Bitwarden session: `credential.collect` refuses `item_id`,
    `item_name` and `sealbox_key` (an existing key rotates on the record or
    Bitwarden item its fields already reference, and a new key's derived
    Bitwarden item must not already exist), and
    `credential.register_existing_source` refuses `sealbox_key`, every Sealbox
    source (the broker writes every Sealbox record itself, so an agent never
    has one of its own to register; existing Sealbox-backed fields stay
    untouched when omitted) and any password-manager item another catalog key
    of the same owner references. `credential.collect` also refuses secret
    values (`allow_submitted_secrets=False`), refuses saving over an agent
    capture (`credential_captured_key_capture_only`, next step
    `credential.capture_file`, so the row keeps its capture provenance and stays
    open to the next capture), and checks before the first write that every
    rotated username-and-password Sealbox record has a username in the request
    (`credential_rotation_username_required`), so a multi-secret rotation cannot
    write one secret and then fail on the next. `credential.register_existing_source`
    refuses secret-field inline values, and both actions refuse any Sealbox
    record already referenced by another catalog key (`temporary_only=False`),
    while first registration of a new password-manager key keeps
    working. Every agent write (`credential.capture_file`,
    `credential.collect`, `credential.register_existing_source`) records agent
    provenance (agent type, person) rather than person approval, never
    rewriting a captured row as person-approved.
  - *Post-commit source deletion, timeout safety, and Inbox notice*: the secret
    must not stay on disk in a workspace folder that agents and sandboxed code
    can read, and the person must know when an agent stores a credential for
    them; therefore, after catalog commit, the broker removes the source file
    with `safe_open.remove_file(..., expected_identity=...)` so a concurrently
    swapped file is never deleted — reporting `source_file_changed_after_read`
    when rewritten after read (so the agent re-captures instead of deleting)
    and `source_file_already_gone` when already removed by a concurrent capture
    — leaves the source file untouched on refusals (dropping the "left in
    place" note on `capture_file_not_found`), marks `credential.capture_file`
    and `credential.collect` as `outcome_unknown` writes in `secure_cli` on
    transport timeout/error, and sends the person one
    `AccessNoticeKind.CREDENTIAL_CAPTURED` Inbox notice. Before writing to
    Sealbox and again before catalog commit (inside `_make_overwrite_guard`),
    the broker reads the person's active personal account links for
    `credential_key` through the shared link helper
    (`secure_tool_broker.credential_links.active_links_for_credential`, shared
    with `secure_tool_broker.janitor`), failing closed with
    `capture_links_check_unavailable` when the access store is missing or raises
    and refusing pre-write with `capture_linked_field_mismatch` when the
    captured `field_name` does not cover every injection field read by those
    active links (Call 1 refuses before any write; Call 2 narrows the
    concurrent link-creation window during the Sealbox write and rolls back the
    fresh Sealbox record on refusal or read failure). After the catalog commit
    succeeds, `capture_file_credential` reads the person's active links once
    more (`_refresh_notice_plan_after_save`) and builds `linked_tools` and the
    notice from that read, falling back to the pre-save set with a warning if
    the post-save read fails (never refusing after commit). Routine unlinked
    captures send the notice (worded as "saved" or "replaced") unless
    `security_layer.credential_catalog.notify_on_agent_capture` is `false`;
    captures onto a key used by any of the person's active account links (on
    re-capture or first capture) keep the links working with the new value and
    **always** send a notice naming the credential, the linked tools' catalog
    display names, the expiry, and `/link <tool>` undo commands even when that
    setting is `false`, because changing what a linked tool signs in with is not
    routine. Owed linked notices use a deterministic `notice_id` derived from
    the capture's fresh Sealbox record id and are persisted atomically with the
    catalog row in `pending_capture_notices` (`CredentialCatalogStore.put_credential`),
    cleared on successful immediate delivery, and retried idempotently by the
    maintenance janitor (`janitor.retry_pending_capture_notices` inside
    `clean_expired_credentials`) if immediate delivery fails or the broker
    restarts before delivery. Success results also return `replaced` (bool) and
    `linked_tools` (sorted catalog tool ids) so the agent can tell the person.

- **Why catalog expiry checks are the primary guard and Sealbox TTL is a second
  guard.** Every Sealbox write for a temporary credential passes `--ttl <seconds
  remaining>` so Sealbox itself drops expired secret versions. However,
  Sealbox's real read behavior is to delete a key's expired versions on read
  and then return the newest remaining non-expired version. When a temporary
  value replaces an existing lasting credential key, Sealbox alone would fall
  back to the older version after expiry until the janitor deletes all versions
  of that record. Therefore, every broker read path checks the catalog row's
  `expires_at` immediately (before and after slow source reads) and refuses
  with `credential_expired` (or `account_link_credential_expired` on linked
  tool calls when no shared team fallback applies): metadata reads, secret
  resolution, the in-memory `_SECRET_CACHE` (each entry carries its hard UTC
  expiry so cached values can never serve or extend past expiry), `cli:sealbox`
  action use (including `credential.search` and `credential.get_metadata`,
  which hide Sealbox records owned by expired catalog entries so expired
  secrets cannot be discovered or inspected before the janitor removes them),
  the account-link picker (which hides expired credentials and labels active
  temporary ones with their UTC deletion time), web API / CLI / MCP / OpenShell
  binding paths, tool setup status, and team transfer export. Shared-record
  alias prevention (`credential_expiry_shared_record`) forbids two catalog keys
  in the same owner scope from referencing the same Sealbox record when either
  key is temporary, closing both alias-read leaks and janitor data loss on
  lasting credentials.
- **Deleting dropped Sealbox records on overwrite.** Deleting a person's stored
  Sealbox data requires the person's own action. Direct agent-callable saves
  (`credential.collect` with `allow_drop_stored_records=False` and
  `credential.register_existing_source`), and any other `collect_credential`
  caller without `allow_drop_stored_records=True`, refuse before writing
  anything with `credential_replacement_form_only` (and a next step directing
  the agent to request a secure form via `secure_credential_collection_request`)
  whenever the save would drop any Sealbox record referenced by the existing
  row (a different `item_id`, removed secret field, or move to another source),
  regardless of `allow_expiry_change`; saves that keep the same Sealbox records
  proceed unchanged. `allow_expiry_change` and `allow_drop_stored_records` are
  kept separate so a caller can set an expiry without gaining the right to drop
  stored Sealbox records. Only the person's submitted secure form sets
  `allow_drop_stored_records=True` (team transfer import writes directly and
  runs its own replacement cleanup through
  `_save_credential_and_cleanup_dropped`); both check under
  `credential_key_lock` and `_scope_catalog_lock` whether the new row drops any
  Sealbox record referenced by the previous row: they refuse before saving if
  another catalog entry still references any dropped record
  (`credential_expiry_shared_record`), retry any queued target record inline
  before writing to Sealbox (refusing with `credential_dropped_cleanup_pending`
  only if deletion still fails), record dropped targets in the broker-local
  `pending_dropped_sealbox_deletes` table inside the same SQLite transaction as
  the catalog commit, and delete every version of those dropped records while
  still holding `_scope_catalog_lock` (so no other key can adopt them in between
  and no earlier lasting version can outlive a later expiry). If deleting a
  dropped record fails, the target stays in `pending_dropped_sealbox_deletes`
  (hidden from `cli:sealbox` `credential.search`, `credential.get_metadata`, and
  `credential.use_for_action`), the result reports `dropped_records_not_deleted`
  with `dropped_cleanup_retry_scheduled: true` (the secure form shows a red
  warning and keeps inline cards open; team transfer import returns a retryable
  outcome), and the janitor retries the deletion per owner scope (isolating one
  owner's unreadable catalog from other owners, and skipping any record that a
  catalog entry references again).
- **Expired and missing-row link semantics.** From the expiry instant onward,
  an expired personal link behaves identically to a missing link: if the team
  shares the service and holds an active, unexpired team link, work falls back
  to the team's shared account; otherwise calls fail with
  `account_link_credential_expired` and the `/link` command. Likewise, a link
  whose `credential_key` has no catalog row counts as a missing link on use
  (`account_link_missing`, falling back to a shared team account when the
  service is shared). There is deliberately no janitor job that auto-revokes
  links with no catalog row: during a team transfer, links are imported before
  credentials arrive in a later batch, so auto-revoking missing-row links would
  destroy valid links before their credentials arrive. Deleting any credential
  by hand through `delete_credential` runs the
  `revoke_credential_links_before_delete` hook before removing the Sealbox
  records and catalog row (revoking active links for all deleted credentials,
  and delegating already-expired credentials to
  `revoke_links_for_expired_credential` with one expiry notice) so hand deletion
  never leaves active links dangling.
- **Team transfer of temporary and expired credentials.** `broker_credentials/3`
  carries `expires_at` on active `catalog_entry` records (import applies the
  remaining TTL to Sealbox and refuses or retries if dropped-record deletion
  fails) and carries entries that were already expired at export as key-only
  `expired_catalog_entry` records with no secret values. On import, expired
  entries are skipped without storing and the broker revokes any active
  destination links for that owner and key with
  `revoke_links_for_expired_credential`.
- **Single broker janitor (`secure_tool_broker/janitor.py`).** Replaces the old
  standalone re-check loop with one background loop running once 10 minutes
  after start and every 6 hours thereafter (module constants, no new settings;
  each run catches unexpected errors so the loop never stops the broker). It
  runs isolated jobs:
  1. *Expired temporary credentials, link revocation, and dropped-record
     cleanup*: scans all owner scopes row-by-row (one unreadable row is logged
     and skipped without halting other owners). For each expired row, under
     `credential_key_lock` and after verifying `updated_at` and `expires_at`
     have not changed (compare-and-delete so concurrently renewed or replaced
     credentials survive untouched; if the row was rewritten concurrently while
     still expired, the janitor reloads the row and retries up to 3 times with
     the new `updated_at` and `expires_at`), it runs in retry-safe order:
     revoke each active link referencing the key first with the team's system
     role actor (`<team_id>/system`, never a fake person), and only when that
     revocation actually changed the link (so a person who relinked
     concurrently never gets a false expiry notice) create one deterministic
     `AccessNoticeKind.CREDENTIAL_EXPIRED` Inbox notice (keyed by team, link
     id, credential key, and `expires_at`, naming whether a shared team account
     now applies and the exact `/link` command; sent to the link owner for
     personal links or to team administrators for team/gate links). If notice
     creation fails after revocation, the catalog row stays intact and a later
     run finds the system-revoked link (revoked at or after `expires_at` by the
     system actor) and delivers the missing notice once without duplicating
     already-sent notices. Only after all link revocations and notices succeed
     does `delete_credential` remove all Sealbox versions (`already_absent`
     counts as deleted) and compare-and-delete the catalog row. Team transfer
     import reuses the same `revoke_links_for_expired_credential` helper when
     an imported temporary credential expired before import; a failed link
     revocation during import is a retryable outcome because the import has no
     catalog row to retry from. Finally, job 1 retries any rows queued in the
     broker-local `pending_dropped_sealbox_deletes` table (under each owner's
     `_scope_catalog_lock`, skipping any record a catalog entry references
     again).
  2. *Per-tenant Sealbox expired-secret cleanup*: runs `sealbox-cli secret
     cleanup-expired --output json` for each tenant mapping using a strictly
     isolated environment built by `sealbox_tenants._build_tenant_environment`
     (allowlisted OS variables only, isolated `HOME`/`XDG_CONFIG_HOME`, never
     inheriting `SEALBOX_TOKEN`, `SEALBOX_TOKEN_FILE`, `SEALBOX_ROOT_TOKEN_FILE`,
     or `SEALBOX_CONFIG`), with a 90-second subprocess limit (above Sealbox's
     10s connect + 60s request budget) that logs timeouts as an unknown server
     outcome to be repeated next run, and warns once per run if an older
     `sealbox-cli` lacks the subcommand.
  3. *Periodic tool setup re-check*: runs `tool_setup_recheck.recheck_due`
     unchanged (`security_layer.tool_setup_recheck_days == 0` disables it).

### Broker pages inside Web Chat cards

When Web Chat needs a credential, sign-in, account link, model key or the
`/upgrade` passphrase, the broker's own page appears inside the conversation as
a card instead of in a new tab (owner's request, 2026-11-19). Every other
channel (Telegram, Signal and the rest) still gets the plain link. The chat
page, the gateway, agents and models still never see what is typed.

- **One page, two views.** Each broker page (`/auth/...`,
  `/credential-collection/...`, `/account-link/...`) has its full page and its
  card view, the same address with `?view=card`
  (`secure_tools/broker_pages.py`, `secure_tool_broker/page_view.py`). The full
  page sends `frame-ancestors 'none'` and `X-Frame-Options: DENY`. The card
  view sends `frame-ancestors <Web Chat origin>; sandbox allow-scripts
  allow-forms allow-popups allow-popups-to-escape-sandbox` and never
  `allow-same-origin`. Both send `Referrer-Policy: no-referrer`, so a link out
  of a page never carries its private address. The broker derives the Web Chat
  origin from the existing public-address settings
  (`network.public_origin` with the internal website's public port), only when
  the internal website and Web Chat are on, and rebuilds it from checked parts
  (`policy_origin`) so a setting can never add a directive: a host of letters,
  digits, dots and hyphens or a plain IPv6 address and a numeric port; a scoped
  IPv6 address (`[fe80::1%eth0]`, where Python accepts any text after the `%`)
  and an unparsable address are refused. Without it every
  request gets the full page. Diagnosis: `event=broker_card_view_origin` or
  `event=broker_card_view_off` at broker start, `broker_card_view_origin_unusable`
  and the gateway's `web_chat_broker_frame_origin_unusable` for an address that
  cannot go into a header, `broker_card_bridge_missing`, and the browser console
  warning naming a card that fell back to its own tab.
- **Why a sandboxed frame.** Behind a reverse proxy the broker is path-routed
  on the chat's own address, so a plain frame would be same-origin with the
  chat page and its script could read the form. The sandbox in the response
  itself, not only on Web Chat's iframe, gives the page an opaque origin
  however it is framed. The rejected alternative, a gateway form that posts to
  the broker, would put the secret in the chat page.
- **What stays the same.** The private link in the address, the one-time claim
  (`secure_tool_broker/form_claims.py`), expiry, and the per-submission standing
  checks of `/auth model` and `/upgrade` are unchanged. Forms posted from the
  card arrive with `Origin: null`, which the broker never checked: a `null`
  origin cannot tell the card from another sandboxed page, so the private link
  remains the check, and a cross-site post without it gets 404. While the card
  view is on, the sign-in status route answers a request whose `Origin` is
  `null` with `Access-Control-Allow-Origin: null` (no credentials, errors
  included) so the page's own polling works inside the card; it still
  needs the private link and returns nothing secret. Page errors render as
  broker pages; the status route keeps plain errors.
- **The bridge.** In the card view the broker inlines
  `secure_tool_broker/page_assets/card_bridge.js`. It posts to the Web Chat
  origin only `{type, height}` and, when the handler marked a confirmed end,
  `{type, outcome: finished|declined}`. It reads no field and listens to no
  message. Refusals, failures and pages with a next step (Bitwarden's "restart
  the broker now") carry no outcome, so the card stays readable. Web Chat (`assets/broker_card.mjs`) builds the iframe with the same
  sandbox, accepts a message only from that card's own frame and only in those
  two shapes, clamps the height (at most 70% of the window; a longer page
  scrolls inside), and falls back to "Open in its own tab" when a loaded frame
  says nothing for 3 seconds or a frame does not load in 20. It adds the
  chat's light or dark mode (`&mode=`) so the card matches; a card keeps the
  mode it opened with until it is opened again. The chat's
  Content-Security-Policy allows framing only the broker's checked public
  origin (`frame-src`, `website_support.web_chat_csp`).
- **Keeping what was typed.** An iframe that leaves the page reloads.
  `renderMessages` builds the conversation and places it around open cards
  (`replaceChildrenKeeping`) instead of emptying the list, and warns in the
  console with the item ids when it has to rebuild. A card's frame closes when
  its item leaves, when another thread is shown, at expiry and on sign-out. A
  thread switch therefore reloads a half-filled form; long forms can use "Open
  in its own tab" (accepted trade-off: keeping hidden frames per thread would
  need one live message list per thread).
- **A page that already ended.** The card and "Open in its own tab" are two
  views of one page, and a thread switch rebuilds the card. Once the page ended
  in one view, every later GET or POST shows how it ended and applies nothing
  (`secure_tool_broker/ended_pages.py`, `event=broker_auth_form_already_ended`):
  declined, the closed `/auth model` or `/upgrade` page, or a token form's own
  success page, built by the same functions as the submission's answer, so the
  card shrinks to its note instead of showing an error until it expires. A
  failed token form opened again says the page did not finish and names the
  command that opens a new one (`ua_kernel.auth_methods.page_command`). A
  form whose body was still arriving when the other view finished gets that
  ending too. Closing `/upgrade` after a plain failed export reads as declined;
  after a success, or an outcome the broker does not know, as finished.
- **Recording before the claim ends.** A form's worker stores or deletes the
  credential in a thread; its result (`used`, status, what a later view shows)
  is recorded in the worker's done callback before the one-time claim is
  released (`run_claimed_form_thread(on_result=...)`), so a Decline cannot be
  accepted after the credential was stored, and the result is recorded even
  when the browser disconnected. A recording that fails ends the page
  (`event=broker_form_result_record_failed`) rather than leaving it answerable.
- **Credential forms after an approval.** When an administrator approves an
  access proposal that needs account links, the gateway opens the forms for
  that administrator and returns each one's card view and expiry with the
  decision. Web Chat puts them into the open conversation as account link
  cards (`chat_delivery.js followUpPageItems`, the same address checks as every
  card): right under the review card for a decision made there, after the
  latest message for a decision in the Inbox panel, whose decided card says
  where they are and has **Show in the conversation**. The Inbox list is
  redrawn after every decision, so a frame inside it would reload at once. The
  cards live only in that browser tab, like every broker card; while any form
  remains open, `ProposalFollowUpTracker` preserves its `frame_url` and
  `expires_at_utc` for the approving person so reloading mid-flow restores the
  still-pending inline cards. One form may be held as a card in two threads
  (where the Inbox placed it and under the review message), and stable
  URL-derived item ids (`account_link:<requestId>:<urlHash>`) let the
  page-wide card registry keep one live frame per id and propagate an outcome
  to close every copy. While any inline proposal card remains non-terminal, a
  page-level watcher (`access_inbox.mjs createFollowUpPageWatcher`, gated only
  on document visibility so it outlives closing Settings, reloading the Inbox,
  and threads without a review card) tracks them: review reads from the chat
  card and Inbox feed into `noteReview` with the monotonic read sequence number
  assigned when the read started so both cards update on the same read, except
  that a read which started at or before a card was handed off is ignored for
  that card (the server commits the decision before it opens the forms and
  registers their links in `ProposalFollowUpTracker`, so a late pre-hand-off
  read can return either `waiting` or `granted` with empty `follow_up_links`),
  and the page watcher polls only requests no card watcher is actively polling,
  closing cards whose URLs leave `follow_up_links` once settling ends: cards
  past their expiry close as expired, cards ended before expiry show the neutral
  `"This secure page is closed."` line (while the decided card's
  `follow_up_outcomes` says
  whether the form was done or declined), and frame-reported `finished` or
  `declined` states stay intact; once all forms finish or expire, the decided
  card clears both the inline-card prompt and any fallback buttons in favor of
  plain `follow_up_outcomes`. The Inbox
  notice keeps the forms' links. The standalone workflow page is not Web Chat;
  its decided card shows no follow-up today (`workflow.mjs` passes no links),
  so an approver there reaches the forms through the Inbox notice (proposed
  follow-up).
- **Keyboard.** The frame is in the tab order with the page's title: Tab moves
  into the broker page (its fields, its button, Decline) and on to "Open in
  its own tab". When a card whose frame has focus closes (an outcome, expiry,
  its item leaving), focus moves to the message box, which re-renders never
  rebuild, and the closed line is a status so it is announced
  (`broker_card.mjs onFocusLost`).
- **Decline.** Every open form a person or task waits on has a Decline button
  of its own (a separate form with only `ua_decline`, so no typed value travels
  with it, `secure_tool_broker/page_decline.py`) and goes through the same
  one-time claim. Credential forms end as `credential_declined` (a status in
  the `credential.form.result` contract; the agent answers without asking to
  try again), account links as `account_link_declined`, sign-ins as `declined`
  with their `gh`/`gog` process stopped; the process monitor then stores
  nothing. A Decline from a stale second view is ignored once the page ended or
  its process already finished signing in. `gh` keeps its own sign-in in
  `hosts.yml` in the person's `GH_CONFIG_DIR`; if it finished signing in, or
  wrote that file, just before Decline stopped it, a sign-in may remain. The
  Decline compares a fingerprint of the file taken before `gh` started, once
  `gh` is gone (`auth_flows.sign_in_may_remain_after_decline`, also used by the
  process monitor for its log line), and then the page says a sign-in may
  remain and to check `/auth status`, the card reads "Done." instead of
  "Declined. Nothing was saved.", the status route carries
  `sign_in_may_remain` and the gateway's messages say so; until that decision
  is made the status route reports the page as pending. The file is not
  removed: it may hold an earlier sign-in of the person's, or one another of
  their pages finished at the same moment (partial decline of review finding
  F9, recorded with the lead). `/auth model` and `/upgrade` keep
  their own Close. A declined sign-in or account link ends the task's wait as
  `TOOL_SETUP_DECLINED`, so the same page is not offered again in that task. A
  declined credential form in a task that continues (`continue_task`) relies
  on the resume instruction alone not to ask again: nothing in the gateway
  refuses a second form for the same key in that task yet (follow-up proposed
  to the lead).
- **What is left.** A script running in the chat page (an injected script) can
  still show a fake form of its own; it cannot read what the person types into
  the genuine broker frame, however it frames the card view. Behind a
  path-routed reverse proxy the full page shares the chat's address, has no
  sandbox and no response sends `Cross-Origin-Opener-Policy`, so such a script
  can open the full page with `window.open` and read what is typed there. This
  existed before the cards; the chat's own links use `noopener`, and sending
  the sandbox on the full page as well (with the status route's `null` answer
  there) is a possible follow-up.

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
`access_control/execution_authorization.py` rebuilds the exact resource from trusted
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

The runtime sets message sender identity strictly from verified Protocol 1 frame
and store metadata (`custom_agents.verified_sender`); raw `send_message` (tool
and `SendMessageAction`) and model-facing `StructuredLLMResponse.msg_meta` are
deleted so models emit only typed turn actions (`delegate_task`, `task_response`,
`task_query`, `schedule_message`, `secure_credential_collection_request`,
`signup_automation_request`, `noop`).
Every admitted task writes a durable per-task thread record
(`storage.thread_records`, `storage.thread_record_sql`, SQLite
`synchronous=FULL` + PostgreSQL compatible) with verified requester, requester
role, opaque `person_ref`, `delivery_ref`, `root_task_id`, `parent_task_id`,
`origin`, authority binding, `topology` (default `hub_and_spoke`, configured via
`agent.allowed_topologies` and published to `UA1_TEAM_VIEW_<team>`),
`intent_version`, and indexed delegations/questions. Non-named reply and question
routes resolve deterministically from the thread record without unverified name
fallbacks (`runtime_settings.message_routing` fails with `OutgoingRoutingError`
instead of guessing from `from_agent_name` or leaving `NULL_ROUTE`).
Registry-driven routing and 3-layer `hub_and_spoke` topology enforcement
(`custom_agents.protocol1_routing`, backed by `custom_messages.wire.kinds.KINDS`
and `custom_messages.wire.topology.edge_allowed`) guard every message at:
(1) model tool/action exposure plus verified self-identity and generated
`contact_text` from `team-topologies.yaml` in every agent system prompt,
(2) sending-host pre-publish checks (returning a plain tool refusal for
`notify_user` in delegated work without failing the task), and
(3) receiving-host admission checks on agent and gateway edge queues that refuse
disallowed edges with durable `delivery.refused(reason='edge_not_allowed')` while
preserving `fixed_rules` (direct `schedule_run`/`system_work` output to person,
`task.probe` on `down`, and `access.request` to `team_services`).
On release 0.10, `team_services/custody.py` also requires an authenticated lead
session (`lead_host` certificate plus `session_role == "lead"`) for every
agent-replying `task.request` copy on `work.team` so colocated workers on a lead
host match remote workers and worker-originated delegations are refused under
every topology (peer-delegation custody is not enabled).
Every prompt renderer replaces self-claimed `from_agent_name` with a code-built
`Verified Sender:` line derived from thread records, verified issuer roles,
`TeamViewReader` roster, or verified people directory, and wraps all untrusted
sender-written text inside `<<<BEGIN ...>>>` / `<<<END ...>>>` fences with
per-line `> ` quoting (`custom_agents.verified_sender.render_fenced_message_content`).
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
(`apply_task_processing_result`), after the decision's actions, a final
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
an acceptance removes its copy and lets the next one proceed. Signed
`team_services` refusals (`feature_off`, `not_allowed`) settle the held copy as
refused immediately, whereas unsigned `UA-Refused` transport headers
(`TeamCommandRefused`) are never treated as final decisions. Codes in
`TRANSIENT_REFUSAL_CODES` (`{"handler_failed", "revocations_not_current"}`,
defined in `assistant_gateway.application.team_commands`) stay on the plain
retry cadence (`retry_seconds=15 s`), logging `ERROR`
(`event=gateway_held_guidance_repeated_transient_refusal`) every
`transient_refusal_alert_after` (10) consecutive refusals and `WARNING`
(`event=gateway_held_guidance_send_failed`) on all other attempts.
Every other unsigned `UA-Refused` code stays unconfirmed, logs `WARNING` below
internal constant `refusal_alert_after` (3), and at or above 3 logs `ERROR`
(`event=gateway_held_guidance_repeated_refusal`), enters per-message monotonic
exponential backoff capped at internal constant `max_refusal_backoff_seconds`
(300 s), and sends the person one plain-language notice explaining that the
message has not reached the running request yet and later messages in the thread
will wait until it goes through or the request finishes (followed by a one-line
confirmation notice if that stuck message is later accepted; backoff and alert
state clear on any signed reply or when the request finishes; these retry timing
and threshold fields on `GatewayThreadGuidanceSettings` are internal constants
rather than operator configuration knobs). Person removal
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
- the gateway's own notice is not passed on.

An agent status message is ignored, as it is on arrival: the
gateway learns who leads and who is live only from the team's records
(`assistant_gateway.team_view`).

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
replacement lead before the gateway sees it in the team's records. Repeated
publication of one receipt uses the same idempotency key. An agent's record
changes when its work starts and finishes, so the activity mesh follows it.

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
`SignedInPerson` turns that route into the person it acts for.

Hosted chat adapters running in the external adapter host (`execution: adapter_host`)
are strictly bound to the exact channel names registered under their operator-owned
allowlist and can never claim or impersonate reserved local or gateway-internal
channels (`cli`, `local`, `website`, `web_chat`, matched case-insensitively and
whitespace-stripped; `assistant_gateway/adapter_host/channels.py`). Those
reserved channels are refused fail-closed when building policy or host specs
(`adapter_host/composition.py`, `adapter_host/runtime.py`,
`adapter_host/remote_host.py`), at registration (`AdapterHostApplicationService.register`,
HTTP 403 `reserved_channel_not_allowed`), before capability checks, duplicate
lookup, or inbox admission on every inbound message and command
(`AdapterHostApplicationService.accept_request`, HTTP 403 `channel_not_allowed`),
on crash-recovery replay (`_process_record`) and outbound queueing
(`enqueue_event`), and again inside `GatewayAdapterRequestHandler.handle_inbound`
and `handle_command` (`adapter_host/gateway_application.py`). For `interactive.raw`
commands, `GatewayAdapterRequestHandler` also rejects any `current_session_key`
that targets a reserved local channel prefix or does not match the active session
of the adapter's exact `(channel_name, external_user_id, chat_id, thread_id)` route,
preventing a hosted adapter from impersonating the local `cli` console owner or
acting on another channel's session. People's
controls for MCP connections and hosted servers
(`assistant_gateway/mcp_controls.py`) and for installed-procedure proposals
(`assistant_gateway/installed_procedures.py`, listed, added or rejected in
Settings → Team) then check with `PersonChangeCheck` what that person may
change, from their current team roles. `assistant_gateway/team_presence.py`
shows the team as the gateway's team view builds it from the team's agent records at
each read ("The gateway follows its team"); nothing is stored. Every live Web Chat page (the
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

Chat apps the operator runs in the adapter host (`execution: adapter_host`)
save each file a person sends with their own attachment store (in
`adapter-host-attachments` beside the adapter host's client state), send it
into the adapter host's transfer folder
(`interactive_apps.adapter_host.upload_dir`) and then send the message naming
it. The adapter host then removes its own copy, also when sending failed
(`adapter_host/remote_host.py`, `RemoteChannelBridge`); a message is never
sent twice. The gateway checks those files with the same upload policy as the
chat apps it runs itself (`inbound_attachments.gateway_inbound_attachment_policy`;
all files of a message before any is saved), saves them in `state/uploads`
under the chat's session and removes the transfer copies
(`adapter_host/gateway_application.py`). When the policy refuses a file, the
person gets the reason in the chat, as in the chat apps the gateway runs, and
nothing of the message is sent on. So a person's file is kept in one folder
that agents open by id in later turns ("Files a person sent in a
conversation" below), and that the retention below, history clean-up and
person departure cover. A message is handled once (a failure
marks it failed), so its transfer copies are removed even when its files are
refused or a later file of it cannot be found. Files the gateway sends to a
hosted chat are downloaded beside the client state and not removed yet.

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
Administrators change file retention (chat uploads, scratch files, saved tool
outputs), database record retention (`retention.quiet_scheduled_runs_days`,
`retention.audit_history_days`, `retention.activity_events_days`,
`agent.schedule_workers.retention_days`, `retention.execution_records_days`),
and the storage warnings (`gateway.storage_warnings`, below and in the Status
page section), in Settings → Team → File Retention
(`assistant_gateway/file_retention.py`). That is a `runtime_settings` change in
the gateway's own controls, so `PersonChangeCheck` decides who may. The save
changes only those fields of `instance_config.yaml`, keeps a backup as the
configuration editor does, and is refused when the file changed meanwhile.
Upload retention and the storage warnings apply from the next cleanup or check,
because the gateway hands the new numbers to its running loops, and schedule
receipt retention (`agent.schedule_workers.retention_days`) applies at the next
hourly check without a restart or 3-day dry run because the schedule worker
controller reads `instance_config.yaml` live; scratch, saved output, and the
four `retention.*` database record retention groups apply after a restart,
because each process reads those retention settings when it starts. The team transfer's
settings section is version 23 (adding `gateway.storage_warnings.team_step_gb`; version 22 added `retention.*`). The storage warnings share the
page because both decide how the team's stored data stays in bounds: retention
deletes what may go, and the warnings tell people and administrators about what
stays.

Additional runtime logs, leftover staging folders, and gateway memory bounds
keep long-running instances from accumulating uncleaned files or unbounded
process memory:

- **Container and sidecar logs:** `docker-compose.yml` caps local Docker logs
  for `ua`, `searxng`, `valkey-searxng`, and `crawl4ai` at 5 files of 50 MB
  (250 MB per service, `json-file`). Hosted MCP server sidecar logs
  (`runtime/mcp-hosting/state/logs/<server>.log`,
  `secure_tool_broker/mcp_hosting_runtime.py`) rotate at 10 MiB keeping 3
  backups (`0o600`) through a non-blocking broker pipe drainer, and the optional
  context lifecycle recorder (`state/diagnostics/context_lifecycle.jsonl`,
  `custom_agents/context_engine/plugins.py`) rotates at 50 MiB keeping 3
  backups (`0o600`). Both use the shared link-safe, `flock`-serialized
  `rotating_log.py` helper (`O_NOFOLLOW`, `O_NONBLOCK`, single-link regular-file
  checks).
- **Crashed attachment copies:** The gateway's upload-retention loop
  (`assistant_gateway/upload_retention.py`) also sweeps orphaned private copies
  in `state/attachment_copies` older than 1 day at startup and every six hours
  (`assistant_gateway/attachments.py:sweep_orphaned_attachment_copies`),
  independently of chat upload `retention_days` and without following symlinks.
- **Manager trusted maintenance leftovers:** Each six-hour occurrence of
  `trusted_cleanups_for_occurrence` (`custom_agents/internal_improvement_runtime.py`)
  runs three link-safe sweeps before dispatching `InternalImprovementAgent` and
  reports counts in logs and run instructions: `state/diagnostics/context_dumps`
  older than `agent.debug.context_dump.retention_days` (14 days by default,
  running even when `agent.debug.context_dump.enabled` is false,
  `custom_agents/context_debug_dump.py:prune_context_dumps`), expired
  never-applied `runtime/skill-installation` staging plans, quarantine folders,
  and orphaned scan reports older than 7 days
  (`custom_agents/skill_installation.py:prune_expired_skill_staging`), and
  finished `runtime/team-import/review` folders older than 30 days after
  `receipt.json` when no import is in progress and no file in the review folder
  was modified within 30 days
  (`team_transfer/review_cleanup.py:prune_finished_team_import_reviews`).
- **Gateway seen-notice deduplication:** `GatewayActivityNoticeCoordinator`
  (`assistant_gateway/application/activity_notices.py`) caps `_seen_event_ids`
  at 10,000 IDs using an `OrderedDict` with O(1) FIFO eviction.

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
to a chat, by a separate owner's decision.

Team-owned data (team knowledge pages and revisions, `workspaces/team`, and
`workspaces/agents`, walked without following links via
`safe_open.folder_bytes`) follows the same daily split in a sibling
`team_storage_usage` table (`storage/person_storage_usage_repository.py`): the
manager measures those team totals once a day alongside per-person usage (and
reconciles knowledge revision milestones in the same pass), while the gateway's
`StorageUsageNotices` compares the team total against
`gateway.storage_warnings.team_step_gb` (5 GB by default, 0 off). Each step
crossed emits one silent administrator Inbox notice (`team_storage_usage:<team
token>:<step>:<announcement>`), lowering the announced step when team data
shrinks and skipping notices when the manager snapshot is missing or older than
three days (`event=team_storage_usage_totals_stale`); the Status page shows
both the team-owned data breakdown (note) and stale-measurement warnings. The
team transfer's settings section is version 23 for
`gateway.storage_warnings.team_step_gb`.

A person can answer one earlier chat message with the channel's reply feature.
That message often belongs to another conversation than the one the chat
continues: a recurring schedule's report is filed under the schedule's own
conversation, a background check the manager runs itself keeps none, and the
team's default chat delivers through the team's notification session, not the
replying person's. So a reply such as "expected" means nothing to the agent
alone (reported 2026-10-12). Telegram passes the replied message as the chat
showed it, beside the person's text (`Task.replied_message`,
`TaskQuery.replied_message`, and protocol 1 mid-turn guidance `tasks.steer` /
`task.steer` `replied_message` encoded via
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
catalog ids or tool set ids (`default_tools`, `access_catalog/default_tools.py`);
the catalog maps them to reviewed callables (`access_catalog/tool_functions.py`).
YAML and model output cannot register arbitrary imports, commands, endpoints,
or credentials as trusted tools. Default tools grant nothing. With
authorization on, an agent starts with its role's standard tools and a
`BeforeModelCallEvent` hook (`custom_agents/tool_sync.py`) adds and removes the
functions of the catalog tools it holds for the current task's person, so a
new grant is usable on the next model call without a restart; the defaults
only tell TeamLead what to give a new type. The same hook discovers the tools of each MCP server the agent holds
(`mcp:<name>`) through the broker (`custom_agents/mcp_server_tools.py`): in
`full_definitions` mode they register directly as dynamic tools, while in
`index` / `index_and_scripts` mode they stay indexed in `MCPServerTools` and
appear as compact one-line entries in `ToolIndexHook` (callable via
`call_tool`, direct call, or `describe_tools`, and loadable in full on demand
via `use_tools`) so adding many MCP servers never bloats Call #1 context.
With authorization off the role's standard tools and the default tools are the
agent's tools, and a smaller hook manages the MCP servers meant for its type
the same way. In `full_definitions` mode, `default_tools` stay shown and only
the catalog's `on_request` groups (`functions.yaml`) wait until `use_tools`;
in `index` / `index_and_scripts` mode, `default_tools` also wait in the
compact one-line index so broad agent definitions (such as `TeamArchitect`)
keep only the catalog's `always_shown` core inline. TeamLead's standard tools alone were 140
functions, OpenAI models refuse more than 128 tools in one request, and the
definitions cost about 30,000 tokens per call, while a one-line-per-group list
in the prompt costs under 1,000. A loaded group stays for the active task (so
the cached tool list stays stable across a multi-step turn) and leaves when the
task changes or when least-recently-used eviction keeps the request under
`max_tools_per_request`; objective work sessions keep the objectives tools for
their checkpoint pass; a call to a function not loaded loads its group and is
still decided by the access hook. Agent tools are deterministically sorted
(`sort_tools=True` on the Strands `Agent`) for the same reason so tool
definitions stay byte-identical across model calls. Each model's
`max_tools_per_request` (the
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
operator settings offer. A skill may name the groups its procedure uses in its
`SKILL.md` frontmatter (`metadata: {ua-tools: "..."}`); activating it runs the
same per-group load (`custom_tools/providers/tool_loading.py`
`load_skill_tool_groups`), names groups the agent lacks as not available without
suggesting `request_access` (a declaration says what the skill can use, not what
one task needs), and never loads an MCP server, whose tools load on their own
from access. With `agent.tool_presentation` (default `index_and_scripts`; `index` and
`full_definitions` remain selectable in `runtime_settings/tool_presentation_contract.py`),
held tools outside the catalog's `always_shown` groups and per-function
`always_shown` entries (`ua_definitions/access/tools/functions.yaml`, such as
`memory`, `get_known_agents`, and `get_available_agent_types`—kept in full
because live runs showed models skipping or mis-calling `memory` when it lived
only in the index, while `fn:agent_management`'s rarer control functions stay
indexed) wait in a compact one-line prompt index (`custom_agents/tool_index.py`,
`custom_agents/tool_signatures.py`). `ToolIndexHook` applies the index as the
final system-prompt block on the first model call of a turn (re-anchoring it
after `AgentSkills`'s `<available_skills>` menu so block order never flips
between turns) and freezes it for the rest of that turn so mid-turn holding
changes do not invalidate the cached system prompt; deferred updates are logged
as `event=tool_index_mid_turn_update_deferred` and applied on the next turn.
Each index line shows required inputs plus
catalog-declared optional `key_inputs` (suffix `?`, validated against each
tool's real JSON schema in `tests/test_access_catalog.py`) so models do not have
to guess common optional fields like `query` (`knowledge_search`, `searxng`) or
`objective_id` (`objectives`), and omits functions marked `pauses_task: true` (such as `wait` and `long_wait`) from
`run_tool_script` because scripts cannot pause on a Strands interrupt. Tool scripts
(`custom_agents/tool_script_runtime.py`) run inside the Landlock sandbox with no
folders, TCP closed, and a Linux seccomp-bpf filter (`custom_tools/code_sandbox_exec.py`)
denying `socket`, `socketpair`, and `io_uring_setup`, every non-native system call
ABI and, on x86_64, every x32 call (x32 calls share the native ABI tag and would
otherwise skip the per-call checks), so UDP, TCP, and other sockets
stay blocked even through `ctypes`; when a host cannot provide Landlock ABI 4 or
the seccomp socket filter (or the operator turned the sandbox off), tool scripts are
treated as off with one logged warning (`event=tool_scripts_unavailable`) and
`run_tool_script` and `[script]` marks are withheld. In `full_definitions`,
`call_tool`, `describe_tools`, and `run_tool_script` are all withheld. In index
setups, a non-empty `agent.tool_allowlist` keeps `call_tool` and `describe_tools`
automatically so indexed tools remain callable (`[]` still allows no tools, and
`agent.tool_blocklist` still applies).

The always-shown `call_tool(name, inputs)` (`custom_agents/tool_calling.py`)
reaches any indexed function in one model step without paying a `use_tools`
round-trip first: its hook decides `call_tool` itself with `decide_call`, then
rewrites the call to the real function before every other hook so the access
hook, approvals, the trail, and changes-first ordering act on that function.
Live runs showed recurring model call shapes that `call_tool` now handles
directly (each logged with a structured `event=`): a single-function group id
(`fn:calculator`, or a multi-function group narrowed to one function by the
agent's tool settings) unwraps to that function through one agent-aware resolver
(`custom_agents/tool_loading.py::group_target_resolver`) shared by `CallToolHook`,
`ChangesFirstToolExecutor`, and every stream/history reader; a multi-function group id returns
that group's index lines and signatures (with a complete `request_access` hint
when unheld); an active `StructuredOutputTool` turn decision is rewritten in
place so Strands `extract_result` captures it instead of derailing on a refusal;
`describe_tools` and `find_tools` forward directly; recursion into `call_tool`
and `use_tools` stays refused. While streaming tool inputs,
`StreamingToolUseUnwrapper` (`access_catalog/tool_use_unwrap.py`) caches partial
target extraction per `toolUseId` in O(1) and parses JSON once at completion so
large inputs do not stall the event loop and repeated `"name"` keys report only
the function that runs. Direct calls by name to indexed functions also run
through `OnRequestToolHook` (`custom_agents/tool_loading.py`) without loading
their group into `LoadedTools` or consuming a `max_tools_per_request` slot,
keeping the same authorization-off guard and appending the full signature on
errors just like `call_tool`; skills then report their catalog groups as
callable through `call_tool` instead of loading their definitions.

To cut per-call input tokens alongside tool indexing, task-specific guidance
that only some requests need lives in bundled skills under
`custom_agents/skill_templates/` attached by `custom_agents/strands_team.py`.
`PromptBoundedAgentSkills.skills(skill_name, reference=None)`
(`custom_agents/sdk/strands/skills.py`) uses progressive disclosure: activating
a skill returns only its concise `SKILL.md` plus a compact list of any
`references/*.md` files, and individual references are loaded on demand via
`skills(skill_name=..., reference='<file>')` without exposing bundled package
paths (`secure-credential-workflows` and `runtime-operations-workflows` keep
core rules in `SKILL.md` and detailed procedures in `references/`).
`STANDARD_RUNTIME_SKILL_DIRS` for all skills-enabled agents (`xurl`, `hf-cli`,
`secure-credential-workflows`, `runtime-operations-workflows`,
`shell-execution-workflows`, `convert-documents-to-markdown`, and
`publishing-and-user-guides`) and `TEAM_ARCHITECT_SKILL_DIRS` for TeamArchitect
(`long-horizon-plan-execution`, `team-settings-and-channels`,
`team-capabilities-and-integrations`, and `scheduled-specialist-coverage`). Every-task
rules—safety, access, approvals, `apply_change`, refusal handling, and never-do
rules—stay in the always-sent prompts (`ua_kernel/agent_instructions.py`,
`ua_definitions/agent_definitions/prompts/team_architect.md`) with one-line
pointers telling agents when to open each skill. `ToolIndexHook` replaces only its
own block in the current system prompt so `AgentSkills`'s `<available_skills>` menu
stays intact on first invocation and across index updates. `scripts/measure_tool_context.py`
and `tests/test_tool_presentation_budget.py` measure both system prompt tokens
and tool definition/index tokens per role so future edits cannot silently erode
either budget. TeamLead asks for a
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
broker refusal until access or the server's connection record changes. The
broker answers a hosted server whose sidecar could not start with 503 and the
reason (`mcp_control.hosting.HostedMCPStartError`), never as a refusal (403):
freeing its port changes nothing the loader watches, so only the retry schedule
brings its tools back. For the same reason a hosted server's start does not
bring back agents that gave up on it; they load it when they restart. An agent
that tries while a server set to run is stopped is refused (403) and waits the
same way, so the Status page and the docs say to leave the server set to run
while its port is freed. Fixed tool groups,
capability attachments and restart-to-attach were removed for this. Skills provide reusable instructions without loading every
procedure into the base prompt. A reviewed managed-skill change commits an
immutable local receipt before TeamArchitect sends an authority-free team
reload hint, the `skills.changed` event, which every agent process receives once
and hands to each agent it runs; only the team lead's own session may send it.
Running specialists verify that receipt and refresh their own SDK cache.
Fingerprint checks at each heartbeat and each `agent.status` request repair
missed hints without a process restart. External and hosted MCP tools enter through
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
the transcript (ingestion-time offloading in
`custom_agents/tool_result_offloader.py` using the shared 12-category
classifier in `custom_agents/tool_result_hygiene.py`, and overflow/pressure
reduction in `custom_agents/filtered_tool_result_context.py`) save it in one
format, a folder with `manifest.json` naming its agent, team and task, because
`state/tool_results` is outside every agent folder and
`inspect_tool_result_artifact` is the only way an agent reads it back.
Ingestion-time hygiene runs once in `AfterToolCallEvent` before the model sees
the tool result, independently of whether `max_tokens_per_call` is set.
Valid structured JSON is classified first so compact single-line JSON and
communications payloads are never hijacked by minified-noise detectors.
Otherwise, payloads with high markup density (angle-bracket markup density at
or above 30%) or long lines combined with a strong bundle or binary marker
(webpack/Next markers, `<script`, or a long base64 run) run pure-noise
detectors first so HTML documents carrying inline `||` expressions or repeated
timestamps and bundled scripts still offload eagerly. Clean text — including
long-line agent transcripts, JSON-lines logs, and wide CSV exports — checks
semantic categories (`log_or_trace`, `csv_or_table`, `agent_transcript`,
`code_file`) structurally before pure-noise categories regardless of token
count. Semantic categories default their
`ingestion_trigger_tokens` to `max_tokens_per_call` (or 6,250 tokens when
unset) unless explicitly overridden; when clean text matches a semantic
category below its threshold, pure-noise detectors are skipped so normal
tracebacks, diffs, and source files containing markers like `self.__dict__`,
`<header>`, or inline `<svg>` reach the model whole. Pure-noise categories
(`html_document`, `javascript_or_bundle`, `css_or_style_blob`,
`base64_or_binary_like`, `minified_or_low_entropy_noise`, `xml_or_svg`,
`html_boilerplate_text`) require structural noise signals alongside anchored
markers (for example, angle-bracket markup density at or above 30% for HTML
and XML/SVG, or long-line/low-whitespace ratios for JavaScript bundles),
pipe-delimited tables require at least five lines with the same pipe count of
three or more, and offload runs only when the serialized replacement payload
is meaningfully smaller than the original block (at most 60% of the original
token count, checked before writing any artifact so small blobs near low
thresholds stay inline instead of adding overhead). `file_read`, `inspect_tool_result_artifact`,
nested `in_tool_script` calls, and structured output tools are exempt from
eager hygiene offload (per-call limits and overflow reduction still protect
the window). Because noisy outputs are cleaned once at ingestion, `FilteredToolResultConversationManager` does not
rewrite already-seen tool results in place while below projected-pressure or
overflow thresholds, keeping multi-tool inner-loop prefixes byte-stable for
prompt caching while preserving projected-pressure, aggressive-budget, and
reactive-overflow reduction (which collapses old previews to
`artifact_only=True`). Because raw `offloaded_tool_result` /
`filtered_tool_result` JSON keys in tool output are untrusted,
`TaskAwareToolResultOffloader` skips re-offloading only for blocks it actually
produced (per-block `(tool_use_id, sha256)` provenance and replaced-index
tracking) so forged markers cannot shield sibling or oversized blocks, and
`FilteredToolResultConversationManager` reuses an existing
`artifact_manifest_path` only when it resolves to a `manifest.json` file under
`storage.artifact_root` whose `tool_use_id` matches the block (saving the
block's raw text to a new artifact otherwise).
Saved results, research results and offloaded conversation outputs are
deleted after `tool_policy.output_retention_days`
(`custom_agents/saved_output_retention.py`). Their readers never retry or make up a
deleted one, and call an output deleted only when the retention deleted it:
the two inspection tools answer `deleted_by_retention` with `retryable: false`
and a plain note when the result folder's name dates it before the period and
the folder is gone (a file missing from a folder that still exists is an
ordinary "not found"); native history projection, the compactors and the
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
`state/uploads`, also for chat apps an adapter host runs, and puts a
`UserTaskAttachment` record on the message: a request's files on
`Task.attachments`, files sent while it runs on mid-turn guidance and interrupt
answers (`tasks.steer` / `task.steer` `attachments`), and files sent with an answer to a
question on `TaskQuery.attachments`. Web Chat and chat apps send an answer's
files with the answer.

Which files and requests are admitted. The agent side cannot read the gateway's
upload records, so the team lead keeps a request's or question answer's files
only when the message's own signed context vouches for them: it names the person
the task works for, the task, its conversation, and an id derived from that
message and its exact file records (`access_control.ownership.sent_files_access`,
`request_context_id`, `answer_context_id`); protocol 1 `task.steer` attachments
have their per-person ownership checked by team services
(`team_services.tasks.TaskOperations._attachments_owned` /
`team_services.blobs.BlobService.attachment_owned_by`) before signing
`task.steer`, and the receiving agent then verifies `UA1_BLOBS` blob integrity
(SHA-256 digest and byte size) in
`custom_agents.protocol1_control_work.verify_and_keep_protocol1_steer_attachments`. For a new top-level request,
`request_context_id` digests the task id, text (`problem_statement`), canonical
`replied_message` (`custom_messages/contracts/replied_message_v1.py`, shared across
inline frames, `work.root_request` blobs, and digesting), `conversation_id`, and
file records. Top-level admission in `custom_agents.task_message_runtime` resolves identity strictly
(`custom_agents.access_runtime.resolve_meta_identity_strict_async`, preserving
`message_stored_at` for JetStream redelivery and takeover, deferring with bounded
backoff on transient `revocations_not_current` instead of permanently refusing, and
never silently downgrading invalid tokens to ownerless work) and picks the binding
check from the verified token issuer:
`access_control.ownership.task_request_access` (exact `root_task_id == task.task_id`,
matching `request_context_id`, clean runtime-only `Task` fields) for gateway tokens
(including gateway autonomous `cron` requests carrying `origin == "schedule_run"`)
and `access_control.ownership.scheduler_request_access` (exact
`root_task_id == task_id` for per-run `svc.scheduler` tokens, paired with
`team_services.scheduler` binding `run_context.sign` to
`custom_agents.schedule_occurrences.expected_scheduled_run_task_id` for every claimed
schedule occurrence; bare schedule permits are refused on the wire by `verify_frame`
so in-process permit runs are not bound to one run task id) for scheduler identities,
with `origin == "person_request"` additionally requiring a gateway issuer.
Protocol 1 intake (`custom_agents.protocol1_work.decode_task_request_envelope`) and
`team_services.custody` also reject top-level `task_id != root_task_id` and
non-gateway `origin == "person_request"` (and non-`root_task` tokens). Each durable `work.team` copy frame carries its original frame's `message_id` in
`causation_id` (documented under `contracts/messages/v1/README.md` "Durable copies" and
`frame.schema.json`), which `team_services.custody` stores as `dispatch_message_id` (and
logs `event=task_request_copy_missing_causation` when a `task.request` copy omits it). When an eligible target or current holder refuses a
top-level `task.request` with `DeliveryRefused("edge_not_allowed")` (gateway
submissions, gone-lead takeovers on `claimed` rows, or agent-sent top-level
redispatches that passed decode and failed admission context verification, which
set `notify_team_services=True` to notify `team_services` alongside the sending
agent), `team_services.custody` closes open custody (`queued` from an eligible
target, or `claimed` only from the current holder or a replacement lead taking
over an edge-bound root task — never a peer worker on a claimed pool row) to
`rejected` only when `refused_message_id == dispatch_message_id` — or stores an
early refusal in `team_services_early_refusals` if the refusal arrives before
the copy commits and applies it atomically only when the arriving copy matches
both target eligibility and `refused_message_id == dispatch_message_id` — and
sends a failed `task.result` with a plain retry message when
`requester_target == "edge"`. Handback redispatches
preserve `replied_message` and any dropped original `received_request_attachments`
(omitted from serialized `TaskSnapshotRecord` JSON when `None`) so a second pool
worker verifies the same gateway digest directly. Worker-interruption reviews
(`custom_agents.worker_interruption_escalation`) verify the handed-back task's own
token and open as its child task (`parent_task_id = handed_back.task_id`) so a
person's review stays with that person and notifies them directly, using the
maintenance schedule owner only for ownerless work.

Upgrade and mixed-version requirements: gateway, agent runtime, and `team_services`
must be upgraded together when the `request_context_id` digest changes, and operators
should let queued, deferred, and handed-back work finish before upgrading. Older
gateways sending old digests, converted pre-upgrade deferred requests, and
pre-upgrade handed-back or redelivered tasks are refused with the plain retry message
(closing open custody) rather than downgraded; there is no fallback for legacy
digests. Refused files on admitted messages are dropped from the message and logged
one by one.

Who a message is signed for: with gateway users on (`gateway.users.enabled`,
the default), a chat account linked to nobody cannot send requests or
follow-up messages at all: the gateway refuses them and says how to link the
account (`request_context.admit_interactive_route`). An answer to a question
is signed for the owner of the chat session it is given in, or else for the
person the account is linked to; an answer with neither reaches the team lead
with its text and without its files. With gateway users off, messages from
chat apps are signed for nobody, so files sent there with guidance or an
answer are never kept and the earlier files of a conversation are not
offered; a request's own files still are. Web Chat and the console sign for
their signed-in person in both modes.
`tests/test_question_answer_files.py`
(`test_a_web_chat_answer_with_a_file_reaches_the_request_named_by_id_and_stays_usable`)
round-trips a gateway-signed answer with a file from Web Chat through the
transport codec (encode and decode, as NATS delivery does) into the team
lead's answer handler; it does not run a NATS server.

Where the records live. Kept files are written in two trusted places: the
task's own history (one files entry per accepted guidance or answer,
`custom_agents.sent_files_runtime`) and the conversation turn the task belongs
to (`conversation_task_links.attachments_json`, `storage.conversation_repository`
and `storage.turn_attachments`). A request's own files go through one
admission rule (`conversation_attachments.admit_request_files`): the gateway
must vouch for them and each must lie in this host's upload folder (`state/uploads`), so the
task and its turn hold the same records. Admission writes them with its turn;
guidance and answers are merged into it in one write transaction that
adds each id once, so concurrent merges lose nothing and a retry adds nothing
twice. The list is a column on the turn row rather than a table because
person departure moves whole turn rows out of the conversation store and back
(hold and restore, `storage/person_departure_repository.py`) and history
clean-up deletes them (`storage/history_cleanup_repository.py`), so a turn's
file list goes with its turn without a second table to move or delete. The
task archive only reads turn rows, and output retention keeps conversations.
The files themselves are deleted separately, by the gateway from its own
upload records (`storage/gateway_state_repository.py`): by age for retention
and, in a clean-up, by time, not by turn, so a partial clean-up can delete a
kept turn's file while its list still names it (Limits below). Records leave the runtime only as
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
`ua_kernel.safe_open`). A turn's direct image input reads its images the
same way. `inspect_user_attachment` supports paged reading via `start_char`
(`custom_tools.document_reading`, validated identically in
`custom_agents.call_access_checks` via `access_control.call_arg_rules.common.validate_start_char`
with `start_char: Any = 0` so Strands does not coerce bool/str/float inputs
before validation, and checking `copy_to_workspace` without `attachment_id`
before opening paths, so invalid calls never spend a one-time folder grant):
text files return exact consecutive character slices in `lines` plus
`last_line_has_newline`, totals (`total_chars`, `total_lines`,
`returned_chars`, `start_char`, `end_char`, `next_start_char`, `past_end`), and
a bounded heading `outline` on the first part of long truncated documents.
Office, OpenDocument, RTF, EPUB, and PDF files are converted on demand to
Markdown by running the bundled `anydoc` executable strictly inside
`custom_tools.code_sandbox` (`custom_tools.document_conversion`): no network,
seccomp socket blocking (transient probe start errors/timeouts are logged and
never cached), private locked single-file read-only input and output staging
folders, wall-clock timeout, `RLIMIT_FSIZE`, `RLIMIT_AS`, `RLIMIT_CPU`,
`RLIMIT_CORE=0`, `PR_SET_PDEATHSIG` (`SIGKILL` on parent exit), bounded
concurrency, and `ToolStop` cancellation, with no unsandboxed fallback and no
OCR (only converter-reported image-only/scanned PDFs report
`pdf_no_extractable_text`, vendored `anydoc` disables `pdf-inspector`'s
page-number and header/footer stripping so text is not deleted silently, and
PDF parts note that there are no page markers, printed page numbers, headers,
and footers are kept as ordinary text and may be joined to nearby sentences,
and scanned or image-only pages are not OCRed). Conversion uses the tool's
existing `fn:local_context` read access rather than shell/Python grants; in
OpenShell mode conversion still runs only in the host Landlock+seccomp sandbox
and returns `sandbox_unavailable` when the host lacks it. Converted Markdown is
cached in instance-private
`state/converted_documents/<content_sha256>/<version_hash>.md` keyed by the
SHA-256 of the actual bytes read and the SHA-256 of the resolved `anydoc`
binary plus staging extension (cache hit/miss status is logged and omitted from
tool results); every read re-checks per-task attachment scope and upload
liveness, and deletes the cache entry immediately if the original upload is
missing or deleted mid-conversion. A file that cannot be opened says why: `unknown_attachment_id`
(with the files the task may use), `upload_unavailable` (deleted, or this
host cannot read it: any error checking it other than "not found", such as
no permission, a link loop or a file where the session folder should be,
is logged with the ids and answered with a fixed text), `remote_copy_required` (stored on another host) or `refused` (a
record that points outside the upload folder). No result includes a storage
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
inside its upload folder as its task's own, and on the run's conversation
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
  of its own (`attachments_recorded`, set when the turn is saved: 0 when
  some or all are missing; the adapter-host files upgrade step also sets it
  to 0 when it drops a file it could not move, "Upgrading an instance in
  place"), so files kept, and files sent to such a turn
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
  (`attachments.retention_days`, by age), by history clean-up (by time) and
  when a person is removed (`assistant_gateway/person_departure.py`). A
  listed file whose bytes are gone answers `upload_unavailable`, and so does
  a file deleted while it is being read; both ask for the file to be sent
  again, without a path.
- A partial history clean-up (one that keeps a conversation's newer turns)
  deletes the uploads older than the first kept turn's earliest transcript or
  request row (`_history_cut_end`). The gateway stores a message's files a
  moment before it writes that message's rows, so the first kept turn's own
  file is deleted while its file list still names it: the file stays listed,
  and opening or delegating it answers that it is no longer stored. This is
  older gateway behavior that the file lists make visible. It is not fixed
  here; the follow-up deletes uploads by the turns a clean-up deletes, not by
  time.
- Files sent with an answer to a question stay with the conversation of the
  chat they were sent in. The gateway records each upload under the
  conversation of the chat, or Web Chat page, it came from, and a clean-up
  deletes uploads by that record; the team lead lists an answer's files with
  the turn of the request the question serves, which can be another
  conversation (a scheduled run with its own conversation, or a request in
  another Web Chat thread). A clean-up of the request's conversation then
  leaves the file stored until the upload retention ends, and a clean-up of
  the chat's conversation deletes it while the request's turn still lists it,
  so the tools answer that it is no longer stored. Moving the gateway's record
  to the question's conversation would not fix this: a question that a plan
  step or recovery task asks carries that task's own private conversation id
  (`task_manager_plans`), not the request's. The same follow-up (a clean-up
  deletes the uploads its deleted turns list) covers answers too.
- Copies in the adapter host's transfer folder that no gateway record or
  conversation turn names stay there. The upgrade step counts and names
  the ones left at the upgrade once, at the start that finishes it (copies
  0.9 made whose records are gone, "Upgrading an instance in place"), and
  lists them beside its marker, but does not delete them: the owner chose
  reporting over deleting. An administrator deletes exactly the listed files
  once the gateway has started on 0.10 since the marker and the team has run
  a few minutes, while the instance is stopped. Copies of a message
  the 0.10 gateway never handled still stay unreported. Retention, history
  clean-up and person removal cover only `state/uploads`, and the adapter
  host's own prune deletes its rows, not their files. Follow-up: delete each
  expired row's transfer file.
- Protocol 1's `task.answer` carries `attachments` (the same blob-backed attachment
  records as `task.request` and `task.result`, offloaded to `UA1_BLOBS` when oversized).
  Both gateway-to-lead answers and lead-to-worker escalation answers travel over protocol 1
  `task.answer` with their file attachments preserved.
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
and validated by the stdlib-only `custom_messages/endpoints.py` so contracts
can share `EndpointKind`, `checked_endpoint_url`, and `endpoint_address`
without importing `model_providers`; `model_providers/endpoints.py` imports
downward from `custom_messages/endpoints.py` and owns the well-known provider
tables and `ModelEndpoint`), never to a provider name: well-known
providers have one fixed address each, and the OpenAI-compatible endpoint
(`llm.litellm_api_base`, which can be switched) and an OpenAI-compatible
embedding service have their configured one. A key entered for one address
is never sent to another.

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
  the shared base type lives in the dependency-free `ua_kernel.provider_errors` module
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
  `purpose: embedding` and keep the team's key: the optional embedding service
  is shared at the team level.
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
MCP servers that do not load, skill refresh errors,
schedules for administrators, and receive loops that stopped), whether TeamLead
reports, its own configuration and receive loops, storage filling up
(`assistant_gateway/storage_capacity.py`), and the team's message streams
filling up (`assistant_gateway/queue_capacity.py`). A source that does not answer is listed and shown as a
problem, because silence must not look like health. Every five minutes the
gateway checks, and sends administrators one Inbox notice (`status_problems`),
linking to the page, when the check finds a problem the previous check did
not. The notice lists every current problem, and its id is the digest of
their ids, so the store never keeps the same notice twice. A problem that goes
away, or stays while another goes away, sends nothing. The previous check's
problem ids are kept in `state/status_problems.json` (`PreviousProblems`), so
a restart neither repeats nor forgets a notice, and while a source cannot be
asked the problems it found before stay remembered, so they are not
announced again when it answers. Why: with a notice per new set, one full
stream draining while another stayed full sent a notice repeating the one
still full. A notice records what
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
another filesystem, and the NATS account's JetStream use, limit and what its
streams set aside (`NatsTransportAdapter.jetstream_account_usage`, which sends
the raw `$JS.API.INFO` request through `custom_transport.jetstream_account`
because nats-py's `account_info()` drops the set-aside figure; the
installation authority reads the account through the same module). An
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
quarters of the disk space that was free or held its messages when it started.
The percentage
counts bytes stored, not the space streams set aside, and the finding says
so: every stream sets its whole byte limit aside when it is created, each
team's protocol 1 work and dead-letter streams about 2.1 GiB at the default
`transport.queues.max_bytes`, and the installation's `OBJ_UA1_BLOBS` blob store
stream 512 MiB (`transport.queues.max_bytes.blobs`), and the
server refuses a new or changed stream in an account allowed less (the
authority checks before it creates any, `installation_authority/queues.py`). People's and team-owned
stored-data totals that stopped being measured are warnings on the page too,
alongside a note showing the team-owned data breakdown
(`StorageUsageNotices.status_findings`).

`StorageCapacity` also runs four long-term growth and bloat checks
(`assistant_gateway/storage_growth.py`) tracked in `StorageLevels` under
`GROWTH_FINDING_PREFIX` (`storage_growth:`), each emitting one silent
administrator Inbox notice on threshold entry via `tells_administrators` and
never repeating across restarts or rechecks while the condition holds:
(1) any SQLite (file + `-wal`, deduplicated by resolved path) or PostgreSQL
database crossing 10 GB and each doubling (20, 40, 80 GB...), listing the top
10 largest tables by bytes (SQLite `dbstat` joined with `sqlite_master` so
table and index bytes sum together, with a safe non-virtual-table fallback if
`dbstat` is absent; PostgreSQL `pg_total_relation_size`);
(2) the knowledge base crossing 10,000 pages or 1 GB of page + revision text,
paired with a Status `NOTE` listing pages with >=20 revisions (personal pages
anonymized by opaque `page_id`);
(3) `exports/` + `import/` combined crossing 5 GB (measured via
`safe_open.folder_bytes` without ever deleting archive files); and
(4) any SQLite database still in `auto_vacuum=NONE` with `freelist_count /
page_count > 0.30` and file size > 10 MB, with `assistant_cli.py storage
compact` instructions. Expensive table and KB text scans use a 1-hour
single-flight TTL cache and open SQLite read-only (`?mode=ro`, `PRAGMA
query_only = ON`, bounded busy timeout) under `read_only_repositories()` so
disabled features never create tables.

The bundled server's room has two findings of its own, because the
percentages miss it (FA-2 of pull request 152's review). The server takes
three quarters of the free space (`f_bavail` times `f_bsize`, as NATS counts
it) on the disk holding its store plus three quarters of what its streams
already store as its room, once, each time it starts: it adds the stored bytes
back once it has recovered its streams (measured on 2.15.1 to the byte). It
refuses every new or changed stream (10047) while its streams set aside as
much or more (equality included), and every new message (10023) once they
store more than that room; until then the streams it has keep taking
messages. Since each team's streams (plus `OBJ_UA1_BLOBS`, created at startup
with `transport.queues.max_bytes.blobs`) set aside about 2.1 GiB per team, a
new team or a start after a change to the stream settings can fail on a disk
the percentage findings call healthy. The warning (`storage_message_room:<entered at>`)
compares three quarters of the store disk's free space and the account's
stored bytes together with the account's `reserved_storage` (`MessageRoom`):
at or below it, the next start would leave the server short. The server moves
every message between the free space and what it stores, so that sum hardly
moves as the streams fill or drain: a work backlog does not raise the
warning, removing messages does not end it, and the one amount it names to
free is judged against the files other than the message store. It is
announced like nearing the limit (`storage_capacity.tells_administrators`),
and ends only once the free space and the stored bytes exceed what is needed
by 3% of the disk: the percentage levels' margin applied to this comparison,
expressed as a reading of 100 at the line so `StorageLevels.track_one` applies
unchanged. The problem (`storage_message_room_now:<entered at>`) reads the room
the server runs with and what its streams store from one reply of its loopback
monitoring endpoint (`/varz` `jetstream.config.max_storage` and
`jetstream.stats.storage`, `custom_transport.bundled_nats_monitor.bundled_running_room`, read
under one deadline, at most 1 MiB, following no redirect), because only a
start of the whole instance changes that room: freeing space does not end the
problem, and a team-wide restart keeps the server running. When the streams
store more than that room it refuses every new message too; the problem then
says so first under its own title, on the same level, so administrators are
not told twice. Any stream created without a byte limit can
store more than the room while less is set aside; that alone raises neither
finding yet, though a finding shown for another reason says so. A start then
takes new messages only once the free space is more than a third of what is
stored (`MessageRoom.stored_decides_start`); the warning's amount to free can
fall short of that, so both findings name that free space instead of leaving the
amount as the remedy.
While the endpoint does not answer, the problem's level is kept and the check
lists the endpoint as an unavailable source, so `notify_new_problems` keeps
the problem instead of announcing it again. The check runs only where a
launcher started the bundled server: `start_local_nats` puts the store folder
in `TEAM_BUNDLED_NATS_STORE_DIR` for the processes it starts, the bundle drops
a value the container supplied and `build_process_env` one from `team.env`,
and `ua_kernel.nats_service_config.bundled_nats_store_dir` accepts it only beside the bundled server's own
address in both `NATS_URL` and `NATS_SERVERS` (otherwise it is ignored with a
warning). This is a hand-off to child processes, not a setting: the launcher's
start of the server is the one place that knows the server is the bundled one
and where its store is. The check reads the account's file figures whatever
`transport.storage` says: the protocol 1 streams and `OBJ_UA1_BLOBS` are file
streams in the message contract. An external
server's store is on a disk the gateway cannot measure, so it gets neither
finding; one with an account limit keeps the percentage finding, whose details
show what the streams set aside. Neither finding has a
setting: the line is NATS's rule, and a setting would need a change to the
team transfer's settings section.

Queue stream findings (`assistant_gateway/queue_capacity.py`) exist because a
full work, dead-letter, or blob store stream refuses new messages (`discard: new`):
senders keep refused work and send it again until it expires, receivers
hold what they would set aside, and long blob writes wait until space is freed.
On each check the gateway lists its team's streams (`ua.v1.<team>.>`) and the
installation's blob store stream (`$O.UA1_BLOBS.>`) via filtered
`$JS.API.STREAM.LIST` calls (`NatsTransportAdapter.jetstream_streams`, metadata
only) and measures each work, dead-letter, and object-store stream the contract
names against its own limit. At `transport.queues.warn_at_percent` (80 by
default) a stream is a problem whose id names the stream and when it entered
the level (`queue_filling:UA1_PART_team_a~7:20261118T120000Z`). When it
entered is kept with the storage levels, through the storage check's own
`StorageLevels` object (each object holds and rewrites the whole file, so two
would overwrite each other), and the level ends three points below its
threshold. A stream list that fails marks the message server unavailable.
So does a list that names one of the team's streams as missing: in a NATS
cluster, the server answering the list names the streams whose servers did not
answer within its 4 seconds or are all offline, and lists the offline ones with
no state. Those are never measured as empty; the streams that were measured are
still judged, and the missing stream's level and earlier problem are kept until
it can be measured again. The next page of the list starts after the distinct
names of the last page, since a stream can be listed and named missing at once.
Each gateway checks only its own team.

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
The store lives in the team's database, so the gateway's page, note, history and
proposal routes (`website_handlers/knowledge.py`) send one `knowledge.*` command
per request to the team services (`assistant_gateway/application/knowledge_pages.py`,
converted by `knowledge_wire.py`), like Settings memories. Two aggregate routes —
`GET /api/web-chat/knowledge/health` (Wiki Health) and
`GET /api/web-chat/knowledge/export` (authenticated Markdown vault or static HTML
ZIP download) — live in `assistant_gateway/application/knowledge_health.py` and
fan out bounded `knowledge.list` and `knowledge.read` commands through the same
`GatewayKnowledgePages` boundary (at most 500 pages and 1,000 returned findings
per category with exact total counts for health, 200 pages and
100 merged-page redirect lookups for browser export, 6 concurrent reads,
single-flight per-person health scans with 60-second reuse, a 90-second scan
timeout, and a target-bounded link-scan cache of at most 2,048 page revisions
and 100,000 targets, a 50 MiB uncompressed export size limit checked before and while
rendering, at most 2 concurrent exports gateway-wide, off-loop link scanning
and archive rendering, and client-disconnect cancellation that stops worker
threads and keeps each export slot held until its thread exits). Because `knowledge.read`
returns at most the 5 newest open notes per page (`OPEN_NOTES_READ_LIMIT = 5`),
Wiki Health labels capped counts as "5 or more" and browser exports note that
limit in their manifest and README while pointing to `assistant_cli knowledge export`
for full offline exports (including revision history and all notes). Standalone
editorial workspace shells and static assets are served at `/knowledge` and
`/knowledge-assets/*` with a strict local-only CSP, `Cache-Control: no-store`,
`safe_open` containment, and compression for text assets, keeping `/webchat?view=knowledge`
intact. The command names its person only
by their opaque reference in the authority token: the team services build a person
actor (`ActorKind.PERSON`) from it (`team_services/knowledge.py`), so `personal/`
is always the signed-in person's own space. They check the ownership rule
(`access_control/knowledge_access.py` over `access_control.ownership`): every
team member reads and edits team pages, personal pages and proposals are their
owner's. The knowledge service then applies its own rules: a person's team edit
publishes directly without write limits, the never-stored content rules apply,
content held for review needs an explicit confirmation, and saves carry the base
revision so a concurrent change is a conflict, never an overwrite. Refusals and
review flags carry kind, field and position, never the matched text. Archive and
revert reasons are fixed by trusted code because they enter shared history. Pages
show `[[links]]` as buttons: the team services resolve each one with the stored link
rules, following merged names (`KnowledgeService.page_links`), and the browser
replaces link syntax in rendered text nodes, never in code. Replies name a person
editor by reference; the gateway turns references into "You" or names before
answering the browser. Like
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

**Shared visual language, page designs, and `/knowledge` Ask (Phase 2).**
`visual_language/` is a pure leaf package (`registry.json`, `yaml_subset.py`,
`design.py`, `components.py`, `visual_language.css`, and locally bundled
`@fontsource` `.woff2` fonts with SIL OFL license texts) imported directly by
Python services and by `knowledge_ui/` via Vite so both stacks share one
registry, one pinned YAML subset parser, and one stylesheet with zero package
cycles and zero external network requests. `KnowledgeService` validates any
leading `design:` YAML front-matter block (`style`, `accent`, `cover`, `type`,
`layout`) on every write path (`_draft`, `publish_contribution`, `merge`, and
`revert`) and refuses unknown names or non-mapping values with plain errors
while preserving unrelated front matter verbatim. On those same write paths
(`_draft`, `publish_contribution`, `merge`, and `revert`), `KnowledgeService`
also runs `knowledge_base.component_fences.validate_ua_component_fences` and
refuses newly added or changed invalid `ua-*` component blocks while tolerating
unchanged pre-existing blocks so unrelated edits are not blocked. Markdown vault
exports
(`knowledge_base/exporter.py`) merge the page's front matter with exporter
metadata into a single YAML block preserving `design:`; offline HTML exports
(`knowledge_base/export_html.py`) and classic `/webchat?view=knowledge`
(`knowledge_render.mjs`) strip leading front matter before rendering. In
`/knowledge`, browser-local reading preferences (`ua.knowledge.workspace.prefs.v2`,
Wide default) always override page designs; the Design panel edits only the
`design:` block and saves an ordinary revision (so agent design edits on team
pages go through normal proposal review); `ua-*` fenced component blocks render
as structural `data-vl-*` HTML with no `style`, `class`, `id`, or script
attributes; and the Ask window opens or reuses one dedicated per-person Web
Chat thread (`POST /api/web-chat/knowledge/ask-thread`, titled
`Ask · Knowledge · <name>`) and sends messages through `POST /api/web-chat/chat`
with an optional Protocol 1.4 `knowledge_view` payload. Generated sites
(`custom_tools/single_page_site_tools.py`, `user_docs/service.py`) share the
same `visual_language` registry, component renderer, stylesheet
(`/docs/assets/ua-visual-language.css`), and local fonts
(`/docs/assets/fonts/*.woff2`) for `article`, `comparison`, `how_to`, and `app`
kinds while keeping the default look congruent with the main interface and
leaving `report` unchanged.

**Saved Ask conversations as read-only personal pages (Phase 3).**
Pressing **New conversation** in `/knowledge` turns the signed-in person's
current Ask thread into a permanent, read-only personal knowledge page (or
linked parts above `agent.knowledge.limits.max_body_chars`, default 24,000),
locks and archives the Web Chat thread with a link to its saved page, and
starts a fresh Ask thread (`POST /api/web-chat/knowledge/ask-thread/new`,
owner-only, CSRF-protected, serialized per owner).
- **Front-matter schema and read-only enforcement:** `visual_language/ask_conversation.py`
  (mirrored in `knowledge_ui/src/visual_language/askConversation.mjs`) defines
  the validated leading `ask_conversation:` YAML block (`started_at`,
  `ended_at`, `message_count`, `thread_id`, `conversation_id`, `thread_name`,
  optional `last_page`, `pages`, `proposals`, `part`/`part_count`/`previous_part`/`next_part`)
  and one canonical saved-page definition used everywhere (`is_saved_ask_conversation_page`:
  `personal` space + strictly valid `ask_conversation:` block + matching reserved tag
  `ask-conversation` on single-part/Part 1 or `ask-conversation-part` on parts 2+).
  Pre-upgrade pages that carry only a raw `ask_conversation:` key or only the reserved
  tag stay ordinary, editable (keeping their existing tag or unchanged front matter),
  included in the personal-text overlap check, excluded from Ask History and Wiki Health
  exclusions, and never deleted by person removal or history clean-up. The broad detector
  `is_saved_ask_conversation_body` is used only to refuse new ordinary writes that try to
  add or alter `ask_conversation:` front matter. To keep front matter bounded, saved
  metadata keeps up to the first 20 asked-from pages and first 10 proposals and trims
  further if needed to stay within the 2,048-byte block limit, recording omitted counts
  (`pages_omitted`, `proposals_omitted`, shown as `+N more` in the reader). Links inside
  `ask_conversation:` remain counted by `knowledge_base.text.written_links` and
  `link_targets`. `KnowledgeService.save_ask_conversation` is the only write
  path that accepts an `ask_conversation:` block—requiring an `ActorKind.PERSON`
  actor in their own `personal` space, validating the block, reserved tag, size limits,
  and `SensitiveContentRules` (masking only a validated `ask_<16hex>` `thread_id`
  line in place inside the leading front matter so body line numbers stay exact
  and all-digit generated thread IDs never false-positive on save or on status-only
  restore of an archived saved page), archiving any superseded trailing continuation parts
  before committing Part 1's idempotency receipt (`command_outcome`), and making retries
  idempotent on the deterministic slug (`ask-<yyyymmdd-hhmm>-<10-hex session hash>`,
  with `-part-<N>` suffixes for Parts 2+). `KnowledgeService` refuses `write`, `add_note`,
  `revert`, `merge` (source or target), `publish_contribution`, `freeze`, and
  `unfreeze` on saved Ask pages for both people and agents with
  `CODE_NOT_ALLOWED` (`not_allowed`) and plain messages, while allowing
  `archive` and status-only `restore` (without opening the editor) and keeping
  the pages searchable and readable by the person and agents working for them.
  Wiki Health excludes genuine saved Ask conversation pages from broken-link,
  orphan, stale, open-note, and frozen-page findings.
- **Trusted save pipeline and locked threads:** `assistant_gateway/application/ask_conversation_pages.py`
  builds saved pages strictly from the stored gateway transcript (never
  browser-supplied text), replaces messages blocked by `SensitiveContentRules`
  with a plain redaction note, neutralizes invalid `ua-*` fences inside message
  text, splits oversized transcripts cleanly under `max_body_chars`, and saves
  every part via Protocol 1.5 `knowledge.save_ask_conversation` before locking
  the session (`lock_saved_ask_session`, refusing while a request is running, a
  delivery is pending, or a newer transcript message arrived after the saved
  sequence; if the lock is refused after pages were already persisted, the
  refusal tells the person a saved copy was kept and will be updated on retry).
  To ensure a saved page never misses its last answer when `New conversation`
  races a completing turn, terminal interactive and clarification replies commit
  the transcript reply and `gateway_requests.run_state = 'finished'` in one
  atomic repository transaction (taking the `gateway_requests` row lock
  `FOR UPDATE` first on PostgreSQL to preserve the `gateway_requests ->
  gateway_sessions` lock order shared with `record_request_agent` and history
  clean-up; bounded retries handle brief lock contention, while a prolonged
  database outage or cancellation tries one final synchronous atomic commit
  before falling back to finishing the request alone and logging
  `reply_omitted=true` so the thread cannot wedge in `running`).
  A save failure leaves the thread unlocked and usable; a retry reuses the same
  deterministic slugs without duplicating pages; an empty conversation skips
  saving and starts fresh (and a missing `session_key` still finds and saves an
  archived unlocked Ask thread instead of reopening it).
  `GET /api/web-chat/knowledge/ask-history` returns the person's newest 25
  active saved Ask conversation pages sorted by conversation end time
  (`ended_at`, not page `updated_at_utc`, so restoring an archived saved page
  keeps its chronological place) using `knowledge.list`'s validated
  `ask_conversation` summary.
- **Gateway persistence upgrades and team transfer:** `storage/gateway_state_repository.py`
  adds nullable `knowledge_view_summary_json` on `gateway_transcript_messages`
  (display-only summary of each sent `knowledge_view`—never `selection.text`—so
  Ask's **Sent with** notes survive page reload), nullable `saved_knowledge_page`
  on `gateway_sessions`, and nullable `origin_session_key` on
  `gateway_scheduled_targets` in `CREATE TABLE` and via forward-only
  `storage.table_columns.ensure_column` on both SQLite and PostgreSQL.
  `append_transcript_message` enforces the `saved_knowledge_page IS NOT NULL`
  lock check for every transcript role (`user`, `assistant`, and `system`), and
  `GatewayTranscriptService` redirects any late or concurrent non-user reply or
  delivery (interactive replies, slash-command replies, or async notifications)
  away from a locked thread onto the owner's fresh unlocked Ask thread rather
  than dropping it or mutating the locked thread. Locking moves
  `gateway_scheduled_targets` onto the person's fresh unlocked Ask thread in the
  same transaction while recording `origin_session_key` (preserved across
  chained locks), so Protocol 1 worker (`scheduled_targets_only=True`),
  TeamLead, and fixed-reminder deliveries carrying the original `delivery_ref`
  keep resolving to the fresh thread even after history clean-up deletes the
  emptied locked session. Locked threads refuse new messages (Web Chat and Ask),
  unarchiving, renaming, pinning, snoozing, and dismissing, and appear in Web
  Chat's collapsible **Archived** section with a link to their saved page.
  Gateway transcripts do not travel in team transfer; the `schedules` section
  (`team_transfer/schedules.py`) carries the sessions that schedules and current
  chats use and never exports a locked saved Ask thread (export skips locked Ask
  threads while redirecting any remaining schedule target or `delivery_ref` to
  the unlocked Ask thread); saved Ask knowledge pages travel normally in the
  `knowledge` section (`team_transfer/knowledge.py`) because their
  `ask_conversation:` block lives in `body`.
- **Narrow permanent deletion (history clean-up and person removal):**
  `KnowledgeService.permanently_delete_saved_ask_pages` (never exposed as an
  agent tool or wire command) runs inside one knowledge write transaction,
  verifying every requested `page_id` belongs to the team, `personal` space,
  and owner and satisfies `is_saved_ask_conversation_page`, and deleting rows across pages,
  revisions, notes, links, redirects, write events, milestone notices, and the
  search index triggers. TeamLead's history clean-up (`custom_agents/history_cleanup.py`,
  `storage/history_cleanup_repository.py`) stages matching saved Ask pages by
  opaque `SavedAskPageSelectionV1` ids (omitting empty `saved_ask_pages` from
  `HistoryCleanupPlanV1` serialization so clean-ups staged on 0.10.0 keep their
  digest across upgrade): for age-based clean-ups (`older_than`), every saved
  Ask page whose conversation **started** before the cut-off (any overlap with
  deleted messages) is selected and permanently deleted so no read-only copy of
  deleted messages survives, while conversations that started on or after the
  cut-off are kept. The review card lists those pages by title before the person
  decides, re-verifies the selection before applying, and journals deletion
  counts (falling back to the plan's page count on crash recovery between
  deletion and journaling).
  Person removal (`/user remove`, `custom_agents/person_departure_runtime.py`)
  permanently deletes all of the removed person's saved Ask pages before holding
  their remaining personal pages, skips holding on failure so upkeep retries,
  leaves disabled people's saved Ask pages intact, and reports
  `saved_ask_pages_deleted` in Protocol 1.5 `people.set_standing.reply`. Restore
  never brings deleted saved Ask pages back.

### Browser and UI security boundaries

Security-relevant invariants enforced across browser surfaces and tests
(consolidated here during the `ui/DESIGN.md` clean-up so visual-design rules
remain concise without losing enforcement records):

- **Team transfer review (`team_review.js`, onboarding import):** Runs on a
  temporary loopback page with `Cache-Control: no-store` and a review token
  separate from the person's gateway session; the token is never stored in
  browser storage. Credential rows list name and owner only and never display
  secret values. Every selected schedule requires fresh confirmation after its
  last edit; ownership and approval-provenance edits are refused; and import
  re-verifies the exact saved digest on the server. During onboarding import,
  no review folder path is exposed and the private review folder is deleted
  after import (`tests/team_transfer_review.test.mjs`,
  `tests/test_broker_private_files.py`).
- **Sign-in, tokens, and Device OAuth:** The pre-sign-in greeting name
  (`ua.webchat.greeting_name`) is browser-local only so no lasting server
  cookie identifies whose device opened the page before authentication.
  Reusable Web Chat tokens and one-time invitation codes are exchanged via POST
  for HTTP-only sessions and never placed in URLs. Permanent enrollment tokens
  (`uauser_...`) are shown once in page memory only (never in a URL, cookie,
  `localStorage`, or `sessionStorage`), stay pending until confirmed, and
  replacement revokes the prior pending credential. One-time `/user` capability
  notices live in page memory only and clear on refresh. Onboarding Device
  OAuth returns only display-safe fields (verification URL, user code, expiry,
  status); device codes, access tokens, refresh tokens, and token files stay
  server-side (`tests/test_gateway_website_app.py`,
  `tests/test_xai_oauth_onboarding.py`). When onboarding uses environment
  secrets, missing-secret callouts list secret names and `<NAME>_FILE`
  alternatives only (never values), and onboarding completion never polls
  private agent data before Web Chat sign-in.
- **Broker forms, follow-up links, and Safety:** Broker bearer URLs are never
  printed as text and never enter transcript history, replay events,
  `localStorage`, or `sessionStorage`; forms open inside a sandboxed frame
  (`assets/broker_card.mjs`) or a separate tab with `noopener noreferrer`.
  Pre-claim validation failures clear secret fields while keeping non-secret
  inputs; non-Sealbox write sources refuse temporary expiry at the handler.
  Opened proposal follow-up links (`frame_url`, `expires_at_utc`) are tracked
  per `request_id` scoped strictly to `approver_person_id` and never exposed to
  other viewers (`tests/test_proposal_follow_ups.py`). Manual-signup actions
  reject non-HTTP(S) URLs and URLs containing credentials. Onboarding Safety
  offers no switch or security-mode option to disable the secure tool broker.
- **Server-authoritative controls and untrusted agent text:** Browser storage
  and Activity Collector projections never authorize actions or infer
  administrator status (`can_change` and available actions come only from the
  gateway); for Memory team facts in particular, team facts remain readable to
  active team members while only administrators receive mutation actions from
  the gateway, and the browser must never infer administrator access from client
  state. Settings rail page links open new windows on the signed-in Web Chat
  origin, and no Collector token, broker token, or credential material belongs
  in either link or browser state. For task and queue removals, when a removal
  response times out, the UI reports the result as unconfirmed, clears
  confirmation, fetches the current task state, resumes polling, and never
  retries a destructive request automatically. Opening a tab, following a link,
  toggling checkboxes, viewing info
  popups, or typing free-text replies ("approve", "yes") never approves a
  request. Decision buttons submit only gateway-owned choice keys (or proposal
  IDs for installed procedures, never handler IDs, schemas, risk text, or
  digests) with the signed session and same-origin CSRF token. All server and
  agent text in Tasks, Inbox, Access, Team, and Web Chat renders as escaped
  plain text (never raw HTML); agent prose never defines button labels,
  choices, keys, trusted impact copy, or executable workflow edges. Host join,
  team link, and federation approvals remain admin-only and never go through
  agents; unpinned administrator invites open a confirmation card rather than
  auto-admitting.
- **Team MCP tables and Objective MCP cards:** Team's **MCP Connections** and
  **Hosted MCP Servers** tables never render endpoint credentials, injected
  headers, Sealbox keys, bearer tokens, or sidecar log contents. In the
  **Credentials** column, **Set by administrator** never renders as **None** and
  never exposes the administrator's header or environment reference value, and
  **Uses a linked account** never shows the account's details. Objective Work
  Dashboard MCP cards expose exact connection attachment and hosted-server
  lifecycle controls without showing secrets or accepting arbitrary endpoints.
- **Workspace Files sandboxing and path filtering:** Direct path reads enforce
  the exact same exclusions as directory listings (sensitive paths, VCS
  internals, dependency trees, virtual environments, every symlink, and every
  multi-linked file). HTML previews render only inside a separate iframe with
  an empty `sandbox` attribute and a CSP blocking scripts, forms, network
  access, nested frames, and parent-document access. Audio/video native
  controls render only for served safe content types. Unauthenticated non-HTML
  requests to `/api/web-chat/workspace/download` return `401 Unauthorized`.
- **Errors, alerts, diagnostics, offline guides, and dashboards:** Error copy
  and broker setup confirmations never expose secrets, credential keys, tokens,
  opaque internal IDs, raw workflow status values, or raw stack traces;
  authorization API failures keep internal exceptions in logs only. Browser
  notifications carry generic text with no message bodies or request details and
  close on sign-out. Workflow diagnostic exports come exclusively from
  authenticated, owner-scoped, redacted server records (excluding credentials,
  bearer links, raw provider responses, and conversation/post content) and never
  grant authority. Offline `setup-guide.html` never collects credentials or
  writes configuration to browser storage. Performance Dashboard queries and
  analyst tools are read-only, owner/team-scoped, bounded by query time and row
  limits, served through an application API (never browser-held database
  credentials or unrestricted model-authored SQL), and never silently change
  runtime settings, deploy models, or promote policies. Investigation views
  distinguish organic task executions from synthetic, replayed, sandboxed, and
  live experimental runs; experimental results must not silently enter ordinary
  training cohorts or production success metrics.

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
(`runtime_settings.deployment_environment`); the Docker bundle's own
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

Maintained images keep app-local Python source files in `/app` and precompile
standard `__pycache__/*.pyc` bytecode during the image build
(`python -m compileall -q /app`), while `PYTHONDONTWRITEBYTECODE=1` prevents
processes from writing bytecode at runtime. Container entrypoints and launchers
start Python programs directly by their `.py` paths (`docker/entrypoint.sh`,
`docker/run_bundle.py`, `docker/launch_headless.py`, `docker/message_hosts.py`,
`custom_tools/code_sandbox.py`), and brokered SSH runs its askpass helper
through the executable POSIX wrapper `runtime_hosting/_ssh_askpass_helper.sh`
(which dispatches to sibling `_ssh_askpass_helper.py`). The broker passes its
resolved interpreter in `UA_SSH_ASKPASS_PYTHON` (logging
`event=ssh_askpass_python_unresolved` and falling back to `python3`/`python` on
`PATH` only when the configured interpreter cannot be resolved) so askpass
always uses the expected Python binary. `tests/test_docker_python_entrypoints.py`
verifies that both Dockerfiles precompile bytecode without stripping `.py`
sources, that every path-launched program exists in the repository, and that
`runtime_hosting/_ssh_askpass_helper.sh` works over both FIFO and inherited
pipe FD with interpreter pinning and fail-closed checks.

The Docker bundle can supervise NATS, optional PostgreSQL, the installation
authority, team services, the manager, startup specialists, gateway, website,
activity collector, secure broker, and execution controller. A deployment can
instead use external NATS, PostgreSQL, credential stores, reverse proxies, and
adapter hosts. Process separation and external services require operators to
supply the corresponding network and workload identity controls.

Runtime logs, task history, execution digests, schedule telemetry, agent and host
records, and anomaly records support diagnosis. The activity collector consumes curated
events into a separate read model. It does not route Tasks or treat manager
tables as its control plane.

### NATS connection outages

Every long-lived process keeps its NATS connection through an outage of any
length, says truthfully whether it is connected, and stops when the
connection closes for good, so its supervisor restarts it (in the Docker
bundle, `docker/launch_headless.py` stops the other processes when one exits
and the container's restart policy starts it again). Before this
(audit finding 16, 2026-11), nats-py gave up after 60 reconnect attempts,
about two minutes; the client then stayed closed while the process ran on and
`connected` still said True, so a NATS restart longer than that left
processes that looked healthy but never received work again.

- **Reconnect without limit.** `NatsTransportAdapter.connect()`
  (`custom_transport/nats_adapter.py`) makes the first connection with 60
  attempts two seconds apart, so a process started before NATS still fails in
  about two minutes, and after it succeeds sets `max_reconnect_attempts=-1`.
  The client callbacks log `event=nats_disconnected`, `event=nats_reconnected`
  and `event=nats_closed_unexpected` with the server (credentials removed from
  its address), the attempt and the last error; repeated reconnect errors are
  thinned. After a reconnect the adapter checks the streams again, because the
  server it reached may have lost its JetStream state: streams that are missing
  or changed close the client (`event=nats_reconnect_topology_mismatch`), so
  the process exits and its restart sets them up again; a check that keeps
  failing for another reason is retried a few times and then logged
  (`event=nats_reconnect_topology_check_failed`) with the connection kept.
- **Real connected state.** `connected` is True only while the client is
  connected, never while it is reconnecting. Protocol 1 gateway calls that hit
  a reconnecting or unavailable server raise `GatewayMessageServerReconnecting`
  (`assistant_gateway/application/ports.py`), so the application layer does not
  import the NATS adapter layer (`tests/test_gateway_command_boundaries.py`). Gateway
  callers answer the person instead of failing
  quietly: a chat message or command gets "Your message was not sent because
  the gateway is reconnecting to the message server. Please send it again in
  a moment." (the request is marked `not_sent`), a task status request says
  status is temporarily unavailable while the gateway reconnects, an access
  decision is saved and the agent is told by the next maintenance pass, and a
  delivery receipt is persisted in the gateway's durable outbox (keyed by
  deterministic `receipt_id` without blocking on a disconnected publish timeout,
  or stored unsigned pre-join and signed once joined) and delivered once on
  reconnect. Each case is logged (`event=gateway_*_reconnecting`,
  `event=access_resolution_deferred`,
  `event=gateway_delivery_receipt_queued_for_retry`,
  `event=gateway_delivery_receipt_deferred_pre_join`, or
  `event=gateway_delivery_receipt_not_sent` if a bridge without a durable outbox
  refuses it).
- **Credential refusals stop retrying.** Two credential refusals with no
  successful connection between them end the attempts
  (`event=nats_connect_aborted` or `event=nats_reconnect_aborted`,
  `reason=credential_refused`), as the NATS Go client does. Only a successful
  connection resets the count: nats-py reports the socket drop that follows a
  refusal as a separate error, and resetting on it delayed or prevented the
  stop. A future change to issued, rotating credentials for agent adapters
  should check this rule again.
- **Exit on a final close.** A close the process did not ask for calls the
  handler the process gave the adapter (`set_unexpected_close_handler`); a
  deliberate `close()` never does. The handler is an
  `UnexpectedCloseSignal` (`custom_transport/unexpected_close.py`): it logs
  `event=<role>_nats_close`, starts the process's normal stop, and the entry
  point exits with code 1 after its cleanup (`exit_if_triggered`). The agent
  process (`strands_main.run_agent_with_signal_handlers`, `agent_nats_close`),
  the gateway service (`assistant_cli`, `gateway_nats_close`), the
  installation authority (`installation_authority_nats_close`) and team
  services (`team_services_nats_close`) use it. If cleanup hangs on the dead
  connection, a watchdog exits the process after 45 seconds
  (`event=<role>_nats_close_exit_forced`). A spawned worker thread ends only
  itself (`worker_nats_close`): its start record shows the crash as a
  `RuntimeError` naming the NATS error, and a stuck cleanup is cancelled on
  the worker's own loop (`worker_nats_close_run_cancelled`); when NATS is gone
  for the whole process, the lead's own handler exits it.
- **Receivers stop with the connection.** A pull receiver (`PullRunner`,
  `custom_transport/nats_pull.py`) that sees `ConnectionClosedError` stops
  asking, logs `event=nats_pull_connection_closed` once and leaves recovery to
  the process exit, instead of retrying the dead client every 10 seconds. The
  adapter drops its dead-letter reader subscriptions on close and on a failed
  fetch, so the next read binds again.

### Upgrading an instance in place

A release upgrades a running instance in place from every earlier release of
its own minor version and of the previous one (0.11.x opens what any 0.10.x
wrote; 0.9.x instances upgrade through v0.10.0 first), keeping settings,
people, access, memory, knowledge, schedules and history. Owners upgrade by installing the new version over the old one, and a
team transfer for every release would be a heavy step for that. Upgrades only
go forward: each change that alters what older releases stored brings an
upgrade step, and the running code reads only the current format, with no
fallback that accepts both. No release has to open what a newer one wrote, so
the desktop app never offers an older version.

- **Stores** add a new column to a table an earlier release created when they
  open, because `CREATE TABLE IF NOT EXISTS` never changes an existing table.
  Every store calls `storage.table_columns.ensure_column`, which reads the
  table's columns first, so a later open does not take the exclusive lock
  `ALTER TABLE` takes even when the column exists. It adds a missing one and
  logs `event=storage_column_added`. Processes opening one store at once take
  turns through the store's setup lock (`storage.schema_setup`), so each column
  is added and logged once. The line is written inside the setup transaction:
  if that transaction fails, the store's start fails with the error and the
  next start adds the column again. A new install's `CREATE TABLE` statements
  carry every column, so it logs no additions. Without the lock, a caller
  still does not fail on a column added after its read (`ADD COLUMN IF NOT
  EXISTS` on PostgreSQL, a re-read after "duplicate column" on SQLite). SQLite
  catches the connection's `OperationalError`. Columns come before the indexes, which may name
  them. PostgreSQL finds the table through the search path, as the store's own
  statements do, so an instance kept in its own schema works. The default
  keeps older rows correct, as the change ledger's `*` does (see "Upgrading in
  place from 0.9" above).
- **Phase-keyed startup upgrade registry (`instance_upgrades.registry`).**
  Both launchers (`docker/launch_headless.py` and `docker/run_bundle.py`) check
  `team_transfer.import_state.require_finished_import` first and run every
  active one-time upgrade step through `instance_upgrades.registry.default_upgrade_registry()`
  (`ua_kernel.ports.upgrades.UpgradePhase`). Active `0.10.x -> 0.11.x` steps in
  `POST_ENV_PREFLIGHT` ensure upgraded instances receive
  `ACTIVITY_COLLECTOR_AGENT_QUERY_TOKEN` (`instance_upgrades.telemetry_credentials`)
  and archive any saved legacy-SSE MCP connection records with an administrator
  Inbox notice (`instance_upgrades.mcp_legacy_sse_cleanup`). The five one-time
  `0.9 -> 0.10` upgrade modules (`adapter_host_files`, `authority_tokens`,
  `gateway_work`, `nats_auth_cleanup`, `protocol1_ids`) retired when `0.11`
  opened; `0.9.x` instances upgrade through `v0.10.0` first.
- **Configuration files** carry a `schema_version` and are upgraded one version
  at a time (`runtime_settings.instance_config.migrate_instance_config_file`,
  `config_loader.migrate_config_file`); startup offers the upgrade or names the
  `migrate-config` command.
- **What cannot carry over**, such as work still running in an old format, is
  reported at startup with what to do, rather than failing later. People learn
  it before they upgrade: the pull request carries the `breaking-change` label
  and a title that says what breaks and what to do first. The generated release
  notes list only titles, under "Breaking Changes", and the desktop app shows
  the notes of every skipped release, warns on that heading and requires an
  acknowledgment before it switches versions.

- **Checked on every release candidate.** `scripts/run_tests.sh upgrade` runs
  the hermetic tests with `--upgrade-from` (`tests/upgrade_schemas.py`): every
  new SQLite database a store opens starts with the oldest form of each ordinary table,
  index and trigger the previous minor version created, with the columns its
  stores added when they opened
  (`tests/fixtures/upgrade/<version>-sqlite.sql`), so a store that misses an
  upgrade step fails the tests that use it. The fixture comes from the
  previous minor release's own test suite run with `--capture-schema` (for
  0.11: `0.10-sqlite.sql` and `0.10-postgres.sql` captured from `v0.10.0`),
  which records
  only the statements product code runs (tables, indexes, triggers and added
  columns).
  A capture is saved only from a run that passed and lists the tests the run
  skipped, because tables only failed, unrun or skipped tests create would be
  missing from it. `scripts/upgrade_schema_fixture.py` merges captures and
  warns about their skipped tests; its `diff` command lists what a newer
  release changes in those tables, comparing indexes and triggers by their
  whole statements, and exits with status 1 when an older database differs in
  a way `CREATE ... IF NOT EXISTS` does not fix. Replay runs tables first,
  then added columns, then indexes and triggers; it skips retired `vec0`
  virtual tables from 0.10 fixtures and rejects errors other than duplicate
  definitions, columns a table already has and indexes on later-added columns.
  A dedicated upgrade test constructs an upgraded 0.10 SQLite database holding
  an unloadable `vec0` entry and its shadow tables and proves active stores,
  storage-growth inspection, manager retention, and history cleanup (including
  legacy vector table purging) work cleanly without `sqlite-vec`. Standard-library
  `sqlite3` is intercepted, and a test helper that
  wraps `connect` leaves the decision to the store that called it. A failure to
  create the older tables fails the run even when product code catches the
  error. In upgrade and capture runs, tests that spawn worker processes
  initialize the shared store in the parent fixture first, so the workers
  reopen historical tables and capture includes their schema; normal runs
  leave its creation to the workers. Normal and upgrade CI profiles run as
  separate matrix jobs, each with its own 75-minute budget; checks that do not
  depend on the database (access-policy validation, SkillSpector, the GitHub
  skill-installation canary, runner tests) run only in the normal job. PostgreSQL
  in-place upgrades are covered by `tests/fixtures/upgrade/<minor>-postgres.sql`,
  captured from real release tags by `scripts/capture_postgres_schema.py capture`
  (which replays every PostgreSQL store initializer oldest-first and orders
  `CREATE TABLE` statements by foreign-key dependencies). `scripts/run_tests.sh
  upgrade-postgres` (and CI's `postgres-live` job on PostgreSQL 18) replays that
  fixture into an isolated schema and runs `open_all_postgres_stores` against it,
  covering PostgreSQL-only tables such as `knowledge_page_search` as well as shared
  stores through `ensure_column`. Tables first created in the current minor
  version's releases are not yet in the previous minor fixture: compare their
  `CREATE` statements with the last release tag before pushing (AGENTS.md,
  "Change-specific requirements").

When a minor version ships, the upgrade steps for releases before the previous
minor version are removed, as the team transfer's conversion steps are.

### Moving a team to a fresh instance

A team moves to a fresh instance, on another machine or across a jump the
in-place upgrade does not cover, through a transfer file (`team_transfer`,
`assistant_cli team export | inspect | review | import | import-credentials |
finish-import | export-requested`; guide: `user_docs_source/team-transfer.md`).

- **Owners export from chat.** `/upgrade` (owners only,
  `access_control.people.team_export_refusal`) opens the broker's export page
  (`secure_tool_broker.team_export_page`); the gateway never sees the
  passphrase. The page keeps the passphrase in broker memory and writes a
  request without any secret under `InstanceLayout.team_export_requests_dir`
  (`ua_kernel.transfer.export_requests`). The supervisor
  (`docker/launch_headless.py`, `TeamExportRunner`) takes it and starts
  `team export-requested` with its full environment, because only the
  supervisor holds the broker root (for the `operator` token) and every
  operator secret the export carries. That process collects the passphrase
  once through an operator-only `/v1/transfer/` route
  (`ua_kernel.broker_defaults.TEAM_EXPORT_PASSPHRASE_ROUTE`) with a token
  for that one collection, writes the archive into
  `InstanceLayout.exports_dir` and reports the result to the page with the
  same token, so no other process can end the export; the gateway watches the
  page (`link_results.watch_team_export`) and posts the file, its parts and
  the next steps in the chat. The result also carries the export's notices
  (the `NATS:` lines an external-NATS owner needs before starting the new
  instance), which the page and the chat show before the next steps. Each is
  logged (`event=team_export_notice`); the result holds at most
  `EXPORT_NOTICES_MAX`, so a published archive's result always validates, and
  any beyond it stay in the log with a warning (`event=team_export_notices_cut`)
  rather than failing a finished export. The supervisor gains no listening socket:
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
  (`team_transfer.onboarding_import`, mounted through
  `assistant_gateway.onboarding_web.extensions` from `assistant_cli._onboard_web`,
  for an export copied into
  `InstanceLayout.import_dir`) both run `team_transfer.review_session`: the
  same selection, edits, schedule confirmation, validated digest and import,
  with readable record names from `ua_kernel.transfer.titles`. Each page decides who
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
  payload changes even after schema regeneration: append a new version and
  converter rather than replacing an existing fingerprint. When `main` and the
  development branch (such as `release/0.10`) both change one section, the
  number `main` gave it keeps `main`'s meaning, because `main` ships first:
  each merge of `main` into the development branch keeps `main`'s fingerprint
  for that number (the development branch's own fingerprint for it is
  replaced), gives the development branch's section the next number above it,
  and reads `main`'s version through one conversion step. That merge also tests
  the development branch's own earlier shape of the number with a real import,
  since its pre-release exports may still exist. A version
  imports its own section versions and the ones the previous release exported,
  through one conversion step per section that changed since
  (`team_transfer.sections.SECTION_UPGRADES`). Steps are pruned by release:
  when a release ships, the
  steps from older releases' versions are deleted, and files from those
  releases are refused before anything is written. Refusal messages explain
  that moving an older export may require several import/export steps and
  point to the guide's release-specific paths. The guide owns these paths
  because section versions alone do not identify a suitable intermediate
  release.
- **Fresh first batch, same ids.** Import creates the instance (the same first
  steps as onboarding, `runtime_settings.instance_secrets`) and keeps team,
  person, schedule and grant ids (a team id that does not fit is the one
  exception, below). Person schedules are signed again with the
  new gateway key. Chat sessions keep their keys, and each chat continues in
  the session that was current when the team was exported: the import saves
  sessions without switching chats and then gives each chat that has no
  current session its exported one (`team_transfer.schedule_writers`). Locked
  saved Ask conversation threads (`gateway_sessions.saved_knowledge_page IS NOT
  NULL`) are never exported as routing or current sessions: locking moves any
  `gateway_scheduled_targets` rows off the locked thread onto the person's fresh
  unlocked Ask thread in the same transaction, and `team_transfer.schedules`
  skips locked Ask threads (redirecting any remaining schedule target or
  `delivery_ref` to the person's unlocked Ask thread), so the `schedules` v12
  transfer format stays unchanged and a saved Ask thread is never reopened on
  import.
  Later batches require its receipt and the exact same signed
  export. Imported identities are skipped and existing destination records
  kept; a chat that already has a current session keeps it, and the plan
  lists the imported session that was current in the export. Account links
  match by team, owner, tool, and purpose (`access` v4, converting v3 exports
  on import; `gate_injections` travel inside the tool files in `team_tools` v1,
  and `security_layer.api_request_user_agent` travels in `settings` v13,
  converting v12 exports on import), since a newer link has a new ID; a file
  holding two for one tool, owner, and purpose (from a store before the
  one-active-link index) has the older refused with the newer named. All
  active destination chat bindings, including removed people's, participate in
  collision checks through a separate read-only identity query.
  Noncredential batches hold an import lock and the supervisor's run lock;
  broker batches hold the import lock while the runtime runs. The process config
  loader checks the unfinished marker for every entry point. Failed later
  batches require a pre-batch backup restore: writers do not share a transaction
  across stores.
- **A new team id for a team whose id does not fit** (owner's decision 103,
  `ua_kernel.team_ids` for the mapping and its rename rule,
  `team_transfer.team_id_choice` for choosing it). 0.9 built team ids from the
  assistant's name with no cap, and protocol 1 carries the team id in every message address (at most
  24 characters), while an instance never changes its own id. So a first
  import into a fresh root may give such a team a new id; this is the one
  exception to "same ids", and only for a team whose id does not fit (the
  owner's answer, 2026-11-19), since import otherwise keeps ids. The id is
  checked with onboarding's rule for a typed id
  (`onboarding_engine.team_id_answer`) before anything is written, and
  suggested as the old id cut to fit (`onboarding_engine.shortened_team_id`,
  the same cut onboarding applies to a derived id). Where it comes from: the
  first choice is onboarding's id step or `--new-team-id`; after that the
  review folder records it (`ImportReviewV1.team_id`) and the first import's
  receipt holds it for later batches and the credentials
  (`team_id_choice.recorded_team_ids`), so one team never gets two ids. The
  choosing steps live apart from the mapping because they call onboarding's
  rule and read the receipt, both of which lead back to the gateway, while
  every section imports the mapping and the gateway's `/upgrade` command
  reaches the sections; one module would close an import loop
  (`test_runtime_architecture_boundaries`). How it is applied: `TransferReader.with_team_ids` gives the open file both ids, and
  `sections.read_section_records` renames each section's records right after
  its version step, through the rename the section registers in
  `sections.TEAM_ID_RENAMES` (`holds_no_team_id` when its records name no
  team; a section without one is refused under a new id). Review keys,
  selections, digests, plans, writers and receipts therefore all see one set
  of records under the new id, and the export file is never edited. Every
  rename goes through `TeamIds.rename` or `rename_derived`: a value changes only
  when it is the old id, starts with it and a separator the section names, or
  equals an id the runtime derives from it (the maintenance schedule's id, name
  and task id, a hosted MCP server's id and its connection locator), computed
  with the owning module's function. Anything else, a third team's id
  included, keeps today's outcome. What is not rewritten: free text (task
  instructions, `SOUL.md`, grant reasons) stays as written; a carried setting
  that names the old id, other than `transport.subject_prefix` and
  `gateway.response_queue_name`, is imported and listed for attention;
  schedules carry their `owner_vouched` flag without old signing keys (version 7
  of the schedules section drops legacy task contexts on import), and team
  services on the new instance issues fresh scheduler-signed permits; plan digests of approved
  specialists and skills, MCP approval records and notice ids stay as
  history. MCP record digests and a binding digest that matched are computed
  again. Credentials take the receipt's id (`import_credential_bundle`), and
  the broker's operator-only transfer route is told the export's id
  (`source_team_id`), so it renames the team's own records to the new id as
  it reads them (`renamed_credential_owners`); any other team's records are
  still refused. Onboarding asks for the
  id once per opening: preparing the review under another id replaces the
  review folder (`prepare_review(restart_for_another_id=True)`, which first
  reads the new records, so an id a section refuses leaves the saved review
  as it was), so it runs only before the opening has a review, while every
  review route of that opening refuses; another id needs the export opened
  again. Opening the export again first closes the earlier opening's review
  session under that session's lock (`ReviewSession.close`), then its reader,
  before the newer opening gets its token. A review write of the earlier
  opening accepted before then (its body still arriving, or waiting behind
  its validation) either finishes first, in the folder the newer opening then
  keeps or prepares again, or is refused. So a settings save built from the
  earlier id (such as `gateway.response_queue_name`) never reaches the newer
  review, where the import would carry it with no note, and the reader is
  never closed under a running validation. An import
  whose request was accepted for an export opened again before its body
  arrived is refused, so no import runs beside that step.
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
  private input. The `skills` section (`team_transfer.skills`) restricts unit
  names to a single folder name and file paths to relative paths inside their
  skill, and verifies reviewed installs in memory against their attested tree
  digest without writing or deleting on disk
  (`access_catalog.skill_manifest.build_skill_tree_manifest_from_files`,
  `custom_agents.skill_installation.verify_managed_skill_attestation_digest`).
  These checks run before the unfinished-import marker is written. During apply,
  after the marker is written, each skill is staged and checked in a sibling
  temporary entry beside its destination and swapped in only when complete. A
  failure the import catches restores the previous folder and attestation. A
  process killed mid-import restores nothing and can leave a dot-named staging or
  backup folder that the skill loader would read; the unfinished-import marker
  (`team_transfer.runtime_guard`) keeps that instance from starting.
- **Credentials stay with their owners.** A passphrase-derived key
  authenticates the manifest and encrypts secrets. Operator secrets from
  `team.env` travel encrypted in the file. The other sections are plain,
  signed JSON: anyone holding the file can read them, so pages and guides
  tell people to keep the file private rather than calling it encrypted. The broker's stored credentials are
  encrypted and stored again by the broker itself, through two routes only the
  `operator` caller (`access_control.caller_tokens`) may use; the command never
  holds those values. Generated secrets and NATS operator/account keys stay
  behind: under operator mode (phase 3 step 11), team transfer never exports or
  imports NATS login credentials (`NATS_USER`, `NATS_PASSWORD`, and
  `NATS_CREDENTIALS_FILE` are refused on import if carried by an older 0.9
  archive). Whether an instance targets a local or external NATS server is
  decided from its saved `instance_config.yaml` plus `team.env` (or the
  process environment with environment secrets) using `NATS_SERVERS` and
  `NATS_URL`; the export command's shell does not decide. When the instance
  targets an external server, the export notices name `TEAM_LOCAL_NATS_ENABLED=false`
  and any `NATS_URL`/`NATS_SERVERS` variables that do not travel, and remind
  the operator to run `assistant_cli nats external-account-setup` on the
  destination instance. Because the launcher lays the container's environment
  over `team.env`, the export also warns when `NATS_SERVERS` or `NATS_URL` in
  the command's environment differs from `team.env`. An import that cannot read
  the new instance's NATS address stops in its plan before writing.

Transfer confidence relies primarily on integration tests with real repositories
and HTTP routes, plus a process-level CLI/broker round trip. Parser tests and
frozen previous-section fixtures cover conversions and refused edits. PostgreSQL
and Sealbox acceptance require those services; file-store tests do not prove
their deployment behavior. Browser checks cover unsaved edits, confirmation
invalidation, selection changes and the validate/import sequence.

## Message hosts and their trust

The message contract (`contracts/messages/v1`, protocol 1) has every process that sends
its messages sign them as a host, with a key of its own, and every receiver check who
signed against records that chain to the installation's authority keys.

**Where each kind of traffic runs (message contract phase 3 complete).** Phase 2 moved to
protocol 1 what the team services answer from shared stores, what an agent answers about
itself, and who is live; phase 3 steps 1–7 added partitions, blobs, dead letters, and
protocol 1 authority tokens, moved the scheduler role (`run_context.sign` on `svc.scheduler`
and standing schedule permits) and `schedules.install` (`svc.team`) into `team-services`,
removed the old `team.env` signing keys, moved gateway-to-lead requests, answers, results,
notifications, credential/tool-setup handoffs, agent/pool delegation (`task.request` with
Decision 43 pool token withholding), delegated replies (`task.result`, `task.report`,
`task.question`, `task.answer`), claims, delegated stops and `team_services` stream
withdrawal (`task.stop`, `custody.moved(withdrawn)`, Decision 53), lead-to-holder steering
(`task.steer`), lease-loss and contract-drain/handover handbacks (`task.handback` +
`body.reassignment`), gone-holder custody takeover (`custody.decide`,
`custody.confirmed(reassigned)`, `custody.moved(adopted_elsewhere)`), team-services task
custody (`team_services_task_custody`, retiring `runtime_task_custody`),
all five `UA1_TEAM_VIEW_<team>` entry types (`roster`, `task`, `request`, `objective`,
`topologies`) with agent `TeamViewReader` digests and gateway holder checks / offline cached status fallback, and the
worker pool controller (`UA1_POOL_WORK_<team>` `CONSUMER.INFO`) onto signed protocol 1
frames. Step 8 moved every gateway operational command (`tasks.inventory`, `tasks.cancel`,
`tasks.progress`, `tasks.probe`, `tasks.steer`, `objectives.*`, and
`people.set_standing`) onto signed protocol 1 `svc.team` operations on
`team_services` and deleted the legacy `.operational` subject (decisions 67–68).
Step 9 moved access decisions onto protocol 1: `assistant_gateway` sends signed
`access.resolved` frames to `work.team` with a gateway-signed `access_request` authority
token, and `team_services.access_decisions` verifies the token and stored decision and sends
`access.decision` (carrying the recorded outcome, Decision 37) to `work.control.<agent>`.
Step 10 deleted the 0.9 message wrapper completely (dead wire-only models, `transport_codec.py`,
`data/schemas/transport/v1/`, legacy `<PREFIX>_WORK` and `<PREFIX>_DEAD_LETTER` streams,
subjects, consumers, dead-letter watch, worker consumer cleanup, retired gateway command
handler, and offline reconciler) and advanced `instance_upgrades.gateway_work` to Stage 7
so upgrading instances drain every remaining message from `<PREFIX>_WORK` into `UA1_DLQ_<team>`
and delete both legacy streams. Step 11 switched the bundled NATS server to strict operator mode
(`FULL` resolver + `resolver_preload` with `iat=1`, 0600 operator/account/system keys in
`trust/authority/`), gave every supervised process, `TrustReader`, CLI inspector, and one-shot
upgrade command its own short-lived scoped NATS user JWT, deleted shared `NATS_USER`/`NATS_PASSWORD`
login (with automatic `team.env`/0.9 config cleanup and ambient container stripping during bundled
NATS upgrades via `instance_upgrades.nats_auth_cleanup`, while external NATS setups remain strictly
refused before any disk mutation), added `assistant_cli nats external-account-setup` for
external operator-mode servers, replaced `PartitionService`'s in-process revocation hook with the
signed cross-process `trust/nats-revocations.json` signal, and added bounded JetStream KV
`NoRespondersError` retry during `$SYS.REQ.CLAIMS.UPDATE` account reloads. Step 12 aligned
`installation_authority/queues.py` (`QueueTopology._bundled_room`) with NATS's start-time room
add-back rule (`custom_transport.jetstream_account.bundled_free_and_stored_needed`, `#167 F13`)
and added the live operator-mode parity, wire-tap privacy, 0.9 upgrade fixture, 500,000-character
Knowledge blob, and max-capacity JWT size verification suite (`tests/test_live_phase3_parity.py`).
Who a task or command works for is verified only from protocol 1 authority tokens
(`access_control.authority_verifier`, `access_control.task_identity`). Task
custody holder checks run against `team_services_task_custody` and `UA1_TEAM_VIEW_<team>`.

| On protocol 1 (signed messages and records) |
| --- |
| Joining, certificates, revocations (the installation authority) |
| Agent sessions and placement (`sessions.*`) |
| People's memory, knowledge, topics and schedule lists, creation (`schedules.install`) and controls (`svc.team`) |
| Gateway operational commands on running work (`tasks.inventory`, `tasks.cancel`, `tasks.progress`, `tasks.probe`, `tasks.steer`, `objectives.*`, `people.set_standing` on `svc.team`, end of `.operational`, decisions 67–68) |
| Access request decisions and resolution notices (`access.resolved` on `work.team` -> `access.decision` on `work.control.<agent>`, Decision 37) |
| Scheduler role (`run_context.sign` on `svc.scheduler` and scheduler-signed standing schedule permits, decision 66) |
| Authority tokens for root tasks, commands, scheduled runs, and access requests (`access_request`, signed by `gateway` and `team-services` host certificates; no signing keys in `team.env`, decision 58) |
| Gateway-to-lead work (`task.request`, `task.result`, `task.question`, `task.answer`, `person.notify`, `credential.form.*`, `tool.setup.*`) with `UA1_BLOBS` offloading |
| Agent and worker-pool delegation (`task.request` + `work.team` copy with Decision 43), delegated replies (`task.result`, `task.report`, `task.question`, `task.answer`), claims, stops and `team_services` withdrawal (`task.stop`, Decision 53), lead-to-holder steering (`task.steer`), lease-loss and contract-drain/handover handbacks (`task.handback` + `body.reassignment`), gone-holder custody takeover (`custody.decide`), team-services custody (`custody.confirmed`, `custody.moved`), full five-entry `UA1_TEAM_VIEW_<team>` (`roster`, `task`, `request`, `objective`, `topologies`) with agent `TeamViewReader` digests and gateway holder checks / offline cached status fallback, and `worker_pool_controller` (`UA1_POOL_WORK_<team>`) |
| The Tasks page's lists and removals and the context dump setting, relayed to the agent |
| Asking an agent (`agent.status`, `.pause`, `.resume`, `.exit`, `task.probe`): other agents, and the gateway for `agent.status` |
| The `skills.changed` team event |
| Protocol 1 dead letters (`UA1_DLQ_<team>`, `dlq.notice`, `team.delete_person_data`, CRIT-1 sweep) |
| Agent and host records: who is live, who leads, busy or idle |

**Appendix A parity mapping (all 24 behaviors from the 0.9 baseline).** Every item from the message contract plan's Appendix A parity checklist maps to its protocol 1 implementation and primary verification suites:

| # | 0.9 behavior | Protocol 1 home | Primary verification |
| ---: | --- | --- | --- |
| 1 | Pull-only mailboxes & worker pools | `custom_agents.protocol1_work` (`agent~`/`control~` + `pool~` `WHEN_READY` pull consumers) | `tests/test_live_delegation_custody.py`, `tests/test_live_phase3_parity.py` |
| 2 | Ack timing & `+WPI` keepalive | `protocol1_durable.durable_receiver` (`_dispatch_with_wpi`, post-admission/post-turn ack) | `tests/test_protocol1_durable_receiver.py`, `tests/test_live_step7b_stops_handbacks.py` |
| 3 | Admission classes (slot-exempt, pause-exempt, ungated control) | Separate `control~<agent>` always-ready queue (Decision 54) and `svc.team`/`ctl.agent.*` request/reply | `tests/test_live_step7b_stops_handbacks.py`, `tests/test_live_phase3_parity.py` |
| 4 | Record before publish; withdraw by sequence; stop claimed holder | `team_services.stream_withdrawal` (Decision 53) and `team_services.tasks.TeamTaskStopper` (`task.stop` to holder) | `tests/test_live_step7b_stops_handbacks.py`, `tests/test_live_step8_gateway_ops.py` |
| 5 | Team custody & prior-holder redispatch guard | `team_services.custody` + `storage.team_custody_repository` (`custody.confirmed`, `body.reassignment` prior-holder check) | `tests/test_live_delegation_custody.py`, `tests/test_live_step7b_stops_handbacks.py`, `tests/test_live_phase3_parity.py` |
| 6 | Duplicate suppression & deterministic ids | `Nats-Msg-Id` from idempotency key + `storage.protocol1_replay_ledger` (`Protocol1ReplayLedger`) | `tests/test_protocol1_durable_receiver.py`, `tests/test_live_gateway_work.py` |
| 7 | Dead-letter layout, admin notice, receivers stay up | `UA1_DLQ_<team>`, `UA1_DLQ_ADVISORY_<team>`, `team_services.dead_letters` (`Protocol1AdminNoticeSender`), `nats_pull` | `tests/test_live_dead_letters.py`, `tests/test_live_phase3_parity.py` |
| 8 | Correlation tree & targeted steering | `work.root_task_id`/`parent_task_id`, `tasks.steer` on `svc.team` -> `task.steer` to active holder | `tests/test_live_step8_gateway_ops.py`, `tests/test_live_phase3_parity.py` |
| 9 | Reply-routing fallbacks with repair records | Retired: reply destination is signed in `body.reply_to` (no fallback repair records) | `tests/test_message_contract.py`, `tests/test_live_phase3_parity.py` |
| 10 | Echoed gateway context, late replies, quiet hours | Local `DeliveryRefs` (`dr_...`) in `assistant_gateway.protocol1_work` + `GatewayDeliveryProjection` | `tests/test_live_gateway_work.py`, `tests/test_live_phase3_parity.py` |
| 11 | Stale steering resubmits; timeouts keep questions | `tasks.steer` reply states in `team_services.tasks`; gateway question timeout retention unchanged | `tests/test_live_step8_gateway_ops.py`, `tests/test_gateway_task_steering.py` |
| 12 | Delivery receipts gate later prompts | Signed `delivery.receipt` on `work.team` -> `TeamWorkInbox` -> `ConversationStore.apply_protocol1_delivery_receipt` | `tests/test_live_gateway_work.py`, `tests/test_live_phase3_parity.py` |
| 13 | Digest-bound controls, rendered memory, editor labels | `team_services.memory`, `team_services.knowledge`, `team_services.schedules`, `team_services.topics` | `tests/test_live_team_memory.py`, `tests/test_live_knowledge_transport.py`, `tests/test_live_team_schedules.py`, `tests/test_live_team_topics.py` |
| 14 | Last status replayed, heartbeat, exit notice | Signed `UA1_HOSTS`/`UA1_AGENTS` KV records (`StateRecords`, `TeamView`) | `tests/test_live_team_services.py`, `tests/test_live_gateway_team_view.py` |
| 15 | Sender clock cap; newest wins; single writer per record | `TrustStore._checked` clock tolerance; each host writes only its own KV key; lead maintains derived table | `tests/test_live_team_services.py`, `tests/test_runtime_architecture_boundaries.py` |
| 16 | Exiting agents never satisfy probes | `tasks.probe` / `task.probe` answered by holder; exiting agents marked in `UA1_AGENTS` | `tests/test_live_step8_gateway_ops.py`, `tests/test_live_agent_controls.py` |
| 17 | Lead availability & synthetic unavailable | NATS no-responders + `UA1_AGENTS` lead record in `assistant_gateway.team_view` | `tests/test_live_gateway_team_view.py` |
| 18 | Schedule install modes & system-schedule permits | `schedules.install` on `svc.team` (`team_services.schedules.SystemScheduleCheck`) | `tests/test_live_team_schedules.py`, `tests/test_team_schedules.py`, `tests/test_message_contract_schedules.py` |
| 19 | Idempotent schedule firing, catch-up, coalescing | Unchanged in `custom_agents.scheduler_runtime` + `storage.schedule_occurrences` | `tests/test_local_schedule_runtime.py`, `tests/test_schedule_worker_transactions.py` |
| 20 | Signed context life cycle & `run_context.sign` | Protocol 1 authority tokens + `svc.scheduler` `run_context.sign` (10 refusal codes) + standing permits | `tests/test_scheduled_run_contexts.py`, `tests/test_schedule_permits.py`, `tests/test_authority_token_upgrade.py`, `tests/test_live_phase3_parity.py` |
| 21 | Credential form & tool setup flows | Signed `credential.form.*` (with `UA1_BLOBS` `template_variant`) and `tool.setup.*` | `tests/test_live_gateway_work.py`, `tests/test_live_phase3_parity.py` |
| 22 | Skill catalog hint + heartbeat repair | Signed `skills.changed` team event + 20-second `_self_refresh_loop` | `tests/test_live_external_skills_refresh.py`, `tests/test_managed_skill_catalog_runtime.py` |
| 23 | Person-standing sweep at start | `people.set_standing` on `svc.team` (`team_services.person_standing`) + startup/periodic sweeps | `tests/test_live_step8_gateway_ops.py`, `tests/test_person_departure.py` |
| 24 | Adapter host & secure tool broker guarantees | Unchanged local HTTP/IPC boundary (`secure_tool_broker`, `access_control.caller_tokens`) | `tests/test_secure_tool_broker.py`, `tests/test_runtime_architecture_boundaries.py` |

The presence stream, the heartbeat broadcast, the broadcast subject and the gateway's
discovery of the lead are gone ("The end of presence and fan-out" below). Upgrading in
place from 0.9: the launcher creates the trust folder and keys, and the installation
authority creates the `UA1_*` key-value buckets (which NATS lists as streams named
`KV_UA1_*`) plus each team's protocol 1 work, pool, edge, dead-letter, advisory, and blob
streams (Stage-7 `instance_upgrades.gateway_work` drains any remaining 0.9 work stream
messages into `UA1_DLQ_<team>` and deletes the legacy work and dead-letter streams). Startup
leaves the team's old presence stream alone and needs no right to
it: nothing uses the stream any more, so it can stay ("The end of presence and fan-out"
below). What an external NATS server needs is in the user docs: the server version and settings in the configuration guide's "Surviving a power
loss", and what the NATS login needs in the Docker guide's "Message host trust".

`custom_transport.protocol1` is what a running host needs to sign and check messages:

- **Keys** (`host_keys`): each host's Ed25519 application key and NATS user key, and
  the installation authority's key, in the instance's `trust/` folder
  (`InstanceLayout.trust_dir`), written whole, readable only by their owner and
  created exclusively. The launcher creates missing keys; each process loads only its
  own. All processes run as one operating-system user, so this keeps keys apart by
  path, not by permission: a broken-into process could read another host's key file.
  Remote hosts keep their keys on their own machines.
- **The bootstrap bundle** (`bootstrap`): the authority public keys, the installation's
  partition count and the records a new host needs before it has a certificate. The
  authority keys are the root of trust, so only the launcher and the installation
  authority write the file, in the owner-only trust folder; the records in it are
  verified like any other copy. The launcher writes the partition count from the saved
  `transport.queues.partitions` at every start, and each host's trust store takes it
  from the bundle, so every process computes agents' partitions with one count. No
  release wrote a bundle without a count, so one that lacks it is refused like a damaged
  one and the launcher writes a new bundle at the next start (the authority signs its
  records into it again from its own folder).
- **Kept trust records** (`trust_state`): the revocations record the host holds, plus
  any older one that still lists an entry the newer one left out early, and the
  highest block-list sequence of each team survive a restart, as the contract
  requires, so a host restarted from an older bundle never trusts a revoked key again.
  Kept records are added before the bundle's and verified again; one that cannot be
  checked yet (another installation's, before its agreement) stays kept and comes
  first once it can. Saves are merged under a file lock, so two copies of one host
  never drop each other's records; a failed save is retried at the next change. A
  file that cannot be read is moved aside with an error and the host continues from
  the bundle, since it reads the current record from the buckets when it starts.
- **Live messages** (`live`): signed requests and replies over NATS with the host's
  own reply inbox (`NatsTransportConfig.reply_inbox_runtime`; `request` refuses a
  connection with another), every received frame checked by
  `custom_messages.wire.frame.verify_frame` before a handler sees it, and refused
  requests answered at once with only the refusal's code and known pointer. A served
  address answers only on the requester's own inbox (`answer_subject`): NATS lets a
  receiver answer once past its own grants, so an answer on a subject the requester
  named, such as a JetStream API subject, would act with the receiver's rights. An
  agent's live control address is mapped to its partition, so the host subscribes to it
  with the agent's partition token at its trust store's count and takes the token off the
  arrival subject before the subject check
  (`custom_messages.wire.partitions.signed_subject_of`). Each
  request is handled in a task of its own: kinds run one at a time in arrival order
  unless the caller lets them run side by side (handlers that only wait on another
  host), an address holds at most 64 requests, and one that waited past its expiry is
  not handled. The replay record keeps each frame only until it can no longer be
  accepted, and lives in memory: only a frame's signer could reuse its id after a
  restart.
- **Signed records** (`state_records`): records in the key-value buckets, signed with
  the identity the host has when it signs (a renewal switches frames and records
  together), with compare-and-set for placements, and verified on every read; a record
  stored under another key than its own is refused.
- **Bucket reads** (`bucket_reads`): every listing of a key-value bucket's keys
  (`list_keys`) and every watch of its records (`watch_keys`). `StateRecords.keys` and
  `watch` and the installation authority's certificate reads use them. The architecture
  boundary test refuses nats-py's own `keys`, `watch`, `watchall` and `history` calls in
  modules that can open a bucket, and `NoKeysError` anywhere in product code. A watch
  first gives each key's current value (its first values), then each change; a listing
  stops where the first values end, and a watch's reader is caught up there. nats-py
  decides where they end from the consumer's pending count, which ends them early while
  other processes write to the bucket. Phase 3 step 2a's live runs found it: the team
  services removed a running agent's placement as abandoned, and a restarted agent host
  was refused because its earlier session was not found. There are two causes. First,
  nats-py puts its end marker first when the consumer information it asks for says
  nothing is pending and the client has received nothing; nats-server answers that
  request on another path than the messages, so the answer can arrive before messages it
  already counted as delivered. The listing comes back empty, and nats-py's `NoKeysError`
  was read as an empty bucket. Second, the server's pending count lags a rewrite:
  rewriting a key the consumer has not sent yet lowers the count at once and raises it
  for the new message only a moment later, so a message stamped "0 pending" in between
  can be followed by keys the bucket held all along, and the listing comes back short.

  On nats-server 2.15.1 with nats-py 2.16.0, with 150 keys nobody touches and 100 that
  four writers on their own connections keep rewriting or deleting, 135 to 168 of 500
  listings and 149 to 192 of 500 watches ended early (`tests/test_live_bucket_reads.py`,
  five runs); nats-py 2.17.0 behaves the same. So these reads do not use the pending
  count. Right after its consumer exists, a read asks the stream which keys it holds
  under the same filter (stream information with a subjects filter, which every bucket
  reader is already granted), and the first values end once each of those keys has
  arrived, as a value or a deletion. A key the stream held then was either already passed
  by the consumer, and so sent, or is still ahead of it and will be sent, in that version
  or a later one. While keys are awaited, the read asks again after each second it spent
  waiting and stops waiting for keys the stream dropped by age (`UA1_HOSTS`,
  `UA1_AGENTS`; `event=bucket_read_keys_expired`). After 10 seconds spent waiting it
  raises `BucketReadTimedOut`.

  During `$SYS.REQ.CLAIMS.UPDATE` account reloads, JetStream can briefly answer with
  503 No Responders (retried with bounded backoff by `retry_kv_no_responders`) or drop
  a single 5 s consumer-create / `STREAM.INFO` reply. A timed-out `add_consumer` leaves
  no client subscription; a consumer the server created anyway is removed after its
  inactive threshold (`WATCH_INACTIVE_SECONDS` for watches, a few seconds for listings),
  so one retry adds at most one short-lived consumer, and `_subjects_page` is a read-only
  `STREAM.INFO` query. `retry_kv_read` therefore allows at most one retry
  (`KV_TIMEOUT_MAX_RETRIES = 1`, `event=protocol1_kv_timeout_retry` /
  `event=protocol1_kv_timeout_exhausted`) on transient `nats.errors.TimeoutError` /
  `asyncio.TimeoutError` unless the NATS connection is closed or draining. KV write
  mutations (`put`, `create`, `update`, `delete`) never retry `TimeoutError`. In
  `team_services.partitions.PartitionService` (`run` and `_reconcile_loop`), a single
  transient timeout logs a concise `WARNING` (`event=partition_reconcile_timeout`) without
  a traceback and escalates consecutive failures (`>= 2`) or non-timeout errors to `ERROR`
  with traceback (`event=partition_reconcile_failed`).

  One stream information reply lists at most 100,000 subjects, sorted, from an offset the
  request names, and says how many match. Deleted keys count, because their delete markers
  stay: every worker launch leaves a placement key and a session key behind in
  `UA1_PLACEMENT` and `UA1_CERTS`. nats-py's `stream_info` sends no offset, so the read
  sends that request (`$JS.API.STREAM.INFO.<stream>`) itself, with an offset, through
  nats-py's JetStream request helper, and reads the list page by page. Each page after
  the first starts at the previous page's last subject. A page that holds that subject
  joins the one before with nothing left out; a key written in between only moves the
  boundary, and a subject is read twice. A page that does not hold it (keys before it
  were dropped by age between the two requests) starts the list over
  (`event=bucket_read_pages_shifted`); after three tries the read raises
  `BucketKeyListShifted`. The read sets no cap of its own on the subject count: a cap
  would lock a long-running team out of its own session listings for good once its
  deleted keys reached it.

  One limit remains, in nats-py. The server sends a read's messages while the read is
  still asking for the pages, and it is not held back: for a subscription with a
  callback, nats-py answers flow control at once and keeps what the reader has not taken
  in its own queue, at most 524,288 messages (or 256 MiB of values) per subscription.
  It drops the rest and reports a slow consumer only to the connection's error callback
  (one error line per message). So once one filter holds more than about 524,000
  subjects, deleted keys included, the dropped keys never arrive and the read raises
  `BucketReadTimedOut`: on nats-server 2.15.1, 500,001 subjects listed correctly in
  4.6 seconds, and 560,001 failed after about 30 seconds (10 seconds of waiting plus the
  repeated key-list reads), waiting for the 35,456 keys after the first 524,545. It fails
  every time until the delete markers are removed, which is a follow-up. A watch that
  falls that far behind after its first values misses the dropped changes.

  A failed read is never an empty bucket. On a failed listing the team services remove no
  placement as abandoned and open no second lead: the opening is refused (the agent host
  asks again) and the upkeep pass runs again. A person's command for the team lead is
  answered that the lead could not be looked up, and nothing is sent. An agent host
  closes its earlier sessions and removes its earlier records at its next upkeep. The
  installation authority fails its start, refuses a join or renewal (the host asks
  again), and runs its daily forgetting again the next day. A failed watch ends;
  `TeamAgents` and the contract follower open it again, and `TeamAgents` removes the
  records it held only once the new watch has caught up. The reads use nats-py's ordered
  consumer with the settings of nats-py's own watch, so they need no permission beyond
  the contract's read grants. A listing's consumer leaves the server within seconds; a
  watch's stays 5 minutes after its client stops answering, as nats-py sets it. nats-py's
  listings kept theirs 5 minutes too, so a burst of listings could reach the stream's
  consumer limit.

  Watch teardown preserves cancellation through three invariants. Every caller that
  iterates `watch_keys`, `StateRecords.watch`, or `StateRecords.watch_revisions` wraps
  the async generator in `contextlib.aclosing(...)` so breaking out or cancelling runs
  generator cleanup immediately instead of deferring it to garbage collection. In watch
  retry loops, each `except Exception:` block calls `reraise_if_cancelling(...)` first,
  before mutating state, detaching connections, or sleeping to retry, so a teardown error
  raised while `current_task().cancelling() > 0` never replaces `asyncio.CancelledError`.
  Finally, `_unsubscribe` logs and suppresses unexpected teardown errors while cancelling
  (`event=bucket_read_unsubscribe_failed_on_cancel`) and always cancels nats-py's
  ordered-consumer heartbeat and flow-control tasks (`_hbtask`, `_fctask`) in a `finally:`
  block so failed unsubscribes cannot leak background tasks or reset orphan consumers.
- **Private files** (`private_files`): keys, the bundle and kept records are written
  whole (a temporary file, flushed, then published and the folder flushed), 0600, in
  folders that are 0700 at every level.

Protocol 1 joins, requests, replies, refusals, events and key-value writes and
deletions await
`custom_transport.send_barrier.before_send()` before sending. They use the same
flush barrier as the NATS adapter, so a power loss cannot undo an agent's local
records after another process has acted on its message. A failed flush prevents
the send. Hosts outside an agent process install no barrier and keep flushing
each commit.

**The installation authority** (`installation_authority`, `assistant_cli
run-installation-authority`) vouches for the hosts. It runs no model. The launcher
prepares the trust folder first (`docker.message_hosts`): it keeps the installation's
id, which the authority's key file holds (a missing key file gives a new id, since a new
key could check nothing the old one signed), creates any missing key, writes the hosts it
starts with their public keys (`expected-hosts.json`; empty until the launcher starts
message hosts), and the bundle's authority keys and partition count, from the saved
configuration as it is at each start. It starts the authority once NATS is ready
and waits until the bundle carries the authority's certificate and a freshly signed
revocations record; a host that joins before the authority serves waits for it
(`joining.join`). How long it waits grows with `transport.replicas`
(`docker.message_hosts.authority_ready_timeout`): 60 seconds for the mapping check and the
records, plus 30 seconds for the team's streams with one copy each or 300 with more,
measured on nats-server 2.15.1 with room for a disk about 15 times slower; the team
services' wait grows by the same. A failed or interrupted start stops the authority and
the services already started. The authority receives no listed environment
secrets (`env_secrets.PROCESS_INSTALLATION_AUTHORITY`); it authenticates to
NATS with short-lived per-process user JWTs signed directly from
`trust/authority/nats-account-signing.json` (and on bundled servers a scoped
`$SYS` JWT from `nats-bundled-operator.json`). The authority:

- checks, before it changes anything, that the bundle holds its own
  `transport.queues.partitions` (`PartitionCountMismatch`) and that the NATS server maps
  agents' addresses to their partitions at that count
  (`custom_transport.protocol1.mapping_check`, `PartitionMappingRefused`), with probe
  messages that name the mapping line that is missing or maps with another count;
- creates, or brings up to date at each start before it serves, what the contract's
  topology owner owns (plan decision 71, `installation_authority/queues.py`,
  `QueueTopology`): every team's work, dead-letter, and delivery-advisory streams from
  `custom_messages.wire.queues` (a stream per partition plus the pool, edge,
  team-services, dead-letter, and delivery-advisory streams; 101 streams at the default 96
  partitions), the key-value buckets, and the four fixed consumers each team has once (the
  team services' inbox, dead-letter notices, and the two delivery-advisory consumers), with the instance's `transport.queues` byte
  limits and per-subject cap and `transport.replicas`. It first reads every stream it wants
  and refuses the start, changing nothing, when a team's partition streams were made with
  another partition count (each records its count, `PARTITION_COUNT_METADATA`), when a
  lowered per-subject cap would drop queued messages (NATS keeps messages above a lowered
  byte limit but drops the oldest above a lowered `max_msgs_per_subject`), or when the NATS
  account or server has no room or too few streams left, or the account allows fewer
  consumers per stream than a stream takes (NATS refuses such a stream, 10026); each
  refusal names the stream, the limit and the setting to change
  (`event=installation_authority_start_refused`). Then it lowers the streams whose limits
  go down, which gives back the room they set aside, and creates or enlarges the others.
  The server's own refusals, and requests it does not answer, stop the start the same
  way (`QueueTopology._server_refusal`, FA-3 of pull request 152's review): one table
  names a setting or limit only for the errors it fixes (storage, streams, consumers,
  subjects another stream takes, copies the servers cannot hold), says to enable
  JetStream when none answers or the account has none (10039), and shows any other
  error as the server sent it. A cluster's 10005 is read by its reason: "insufficient
  storage" (how a cluster refuses a new stream too large for its servers; a raised limit
  of an existing stream gets 10047 there, as on one server) gets the storage refusal, no
  reason means fewer servers than copies, and any other reason is shown as sent. A
  stream whose fields the contract sets already
  match is not sent to NATS, so a restart with the same settings asks for no change: a
  server whose storage is now smaller than what its streams set aside (the bundled server
  measures it at every start as three quarters of free disk space plus three quarters of
  what its streams already store; `QueueTopology._bundled_room` shares
  `custom_transport.jetstream_account.bundled_free_and_stored_needed` with
  `assistant_gateway.storage_capacity` so `stored` bytes are added back rather than
  double-counted when `stored <= set_aside`, while requiring `free > stored / 3` when
  unbounded or oversized streams store more than `set_aside`, `#167 F13`) keeps serving the
  streams it has but refuses every new or changed one. The Status page warns before the
  bundled server would start that short and shows a problem once it runs that short (the
  storage findings above). Per-team buckets use
  `custom_messages.wire.buckets.bucket_name` and every bucket's stream `bucket_stream`.
  The contract disables rollup, stream deletion and purge, so writing one key cannot
  erase the bucket. Repeated setup reconciles those settings without discarding records;
- follows each team's placements in `UA1_PLACEMENT` (`installation_authority/placements.py`,
  `PlacedConsumers`) once it serves: a placement that verifies gets the agent's inbox and
  control consumers in its partition's stream. A deleted placement removes them only once
  the agent's queues hold nothing (nothing waiting, delivered and unacknowledged, or stored
  on their subjects); while they hold work they stay (`event=agent_consumers_kept`) and are
  checked again every minute. At start and whenever its watch opens again, one sweep ends
  the agent consumers of agents with no placement by the same rule, which covers placements
  that ended while the authority was down. One lock serialises every consumer change, and
  each change acts on the placement key as it is then, so an answer read earlier never
  undoes a newer placement. Pools' (`pool~<team>~<type>` on `UA1_POOL_WORK_<team>`) and
  edges' (`edge~<team>~<edge>` on `UA1_EDGE_WORK_<team>`) consumers are reconciled alongside
  agent consumers, and all protocol 1 work, control, pool, edge, and dead-letter streams
  carry live traffic;
- keeps its records current by the wall clock, checking every minute (`keep_current`), so
  a laptop or a paused virtual machine that slept wakes to a current record within a
  minute: it signs the revocations record again once it is six hours old (it lasts a day,
  with an ever higher sequence, so a restored authority never writes a lower one), renews
  its own certificate at two thirds of its life and signs with the new one from then on,
  and once a day forgets old trust records and deletes from `UA1_CERTS` the certificates
  receivers forget (`custom_messages.wire.trust.kept_for`; revoked ones stay). It also creates
  each team's `UA1_DLQ_ADVISORY_<team>` workqueue stream (capturing `$JS.EVENT.ADVISORY.CONSUMER.MAX_DELIVERIES`
  for every work stream of the team) with its two disjoint pull consumers (`adv_team~<team>` for
  team services and `adv_auth~<team>` for the authority, both with unlimited redeliveries), watches `adv_auth~<team>`
  (`watch_delivery_advisories`) to set exhausted `UA1_TEAM_WORK_<team>` messages aside immediately
  even on busy consumers, runs the idle-cutoff sweep backstop and near-expiry log check on
  `UA1_TEAM_WORK_<team>` (`sweep_delivery_limits`, fault-isolated inside `upkeep`, staying completely
  free of the manager's database; `DeadLetterService` writes the Inbox notice via its read-only
  `STREAM.INFO` grant on `UA1_TEAM_WORK_<team>`), and provides `dead_letter_setter()` so installation-traffic (`_install`)
  dead-letter notices route to a team its certificate serves. A failed
  step is tried again a minute later, except the forgetting: it notes the day it ran
  before it starts, so after a failure it runs again the next day. Hosts read the
  authority's renewed certificate from `UA1_CERTS` when a reply names it, joining hosts
  too (`joining.join(fetch_trust=...)`,
  the same lookup as `MessageHost.fetch_trust`): a host on another machine holds its own
  copy of the bundle, made when it was set up, which never learns of the new certificate.
  The contract's pre-join permissions (`joining_host.json`) do not let a host that has not
  joined read `UA1_CERTS`; local joining hosts connect with `fetch_trust=None` over their
  short-lived `_INBOX.<runtime>.join.>` bootstrap connection and read the authority's
  refreshed certificate from `trust/bootstrap.json`, then close the bootstrap connection,
  remove `bootstrap-nats.json`, and connect on their scoped main JWT. When its NATS
  connection closes for good the authority exits, so the launcher's supervisor sees it;
- keeps in its own trust folder (`installation_authority.ledger`,
  `trust/hosts/authority/issued.json`) the highest membership epoch it issued per host,
  each renewal's answer for 7 days and the newest revocations record it signed. Each
  record is checked by its own trust store, kept there, and only then written to the
  bucket. So a lost or rewritten `UA1_CERTS` never makes one epoch name two certificates,
  and a record the authority would refuse itself is never published;
- uses a record it reads from `UA1_CERTS` (the revocations record it signs again, a
  certificate it hands back) only when it verifies against the authority's own key
  (defense in depth alongside per-process operator-mode NATS permissions). A key whose record does not
  verify counts for nothing, at any epoch. It signs the next revocations record from the
  newest one it verified: in the bucket, the bundle, its kept copy, the ones its trust
  store keeps (`trust-state.json`) or its memory. It writes
  over a record that does not verify. When the bucket holds a record that does not verify
  and it has verified none, it does not start, since an empty list would accept every
  revoked host again; its log (`event=installation_authority_start_refused`) says to
  restore the trust folder from the backup taken with the NATS data, or to delete that
  record to start an empty list. A record dated ahead of the machine's clock is reported
  as a clock to correct instead;
- answers `host.join` and `host.renew`. A join from a host the launcher listed, with
  that key, asking for no more than listed, in the listed connection class and
  deployment, gets a 30-day certificate; any other join is denied, so a local
  installation never takes in a host nobody approved. A host asking again with the keys
  of its newest certificate, for the same grants, gets that certificate back while over a
  third of its life is left; otherwise, or when it asks for other grants (an agent type
  the launcher now lists, say), it gets a new one with the next membership epoch that
  replaces it. A renewal is checked against the list too (`not_allowed` when the list no
  longer covers its certificate) and gets a certificate that replaces the one signing it;
  its answer is stored under its renewal id, so a host retrying after a lost reply gets
  the same certificate. Every certificate states the profile it grants. While
  the contract is a pre-release, a host running another contract digest gets
  `protocol_mismatch`, naming the digest the authority runs. The digest is read before
  the rest of a join or renewal (`verify_frame` marks such a frame `other_contract`), so
  a host of another revision learns this even when that revision shapes the body
  differently. The one exception is a renewal that only gives up the host's agents (its
  profile without agent types or sessions, `HostProfile.giving_up`): it is answered on
  any contract, when this revision can read it, with a certificate that grants no agents,
  so a host on another contract can hand its agents over;
- keeps every certificate it issued, so a restarted authority still recognises the
  hosts that renew;
- enforces partition-based credentials and key lifecycles (`installation_authority/service.py`,
  `installation_authority/revocation.py`, `custom_transport/protocol1/nats_jwt.py`): joins and
  renewals name only teams with streams (`team_not_allowed` otherwise, FA-6) and enforce
  `single_team_roles` (every role except `gateway` and `installation_authority` serves one
  team); `host.renew` accepts `partitions` and issues only partitions whose verified
  `partition_owner` record is `owned` by that host (refusing unowned or `released` ones as
  `invalid_body`), requires `new_nats_public_key` when a host gives up a partition or pool or
  presents a revoked key, refuses reissuing credentials for any revoked NATS key or bootstrap
  key (CR-1/S1), checks exact NATS user JWT byte size against `max_credential_bytes` (65,536,
  using per-role filling in `custom_messages.wire.permissions.roles_permissions`, S3:
  `credential_too_large` on join, `not_allowed` on renewal), and revokes departed/retired NATS
  keys via `OperatorModeRevoker` (`$SYS.REQ.CLAIMS.UPDATE` with an operator signing key on the
  bundled server, flushing step-3 renewal replies first) or falls back to
  `LifetimeWaitRevoker` on external servers using `transport.nats.credential_lifetime_seconds`
  (default 900 s, bounded 60–86,400 s, measured on nats-server 2.15.1 and excluded from team
  transfer as an installation setting). Installations may also list several distinct gateway
  runtimes in `expected-hosts.json` (`assistant_gateway/message_host.py`,
  `docker/message_hosts.py`, decision 102), each scoped to its own team subset and per-team
  routes (`edges`), while `"gateway"` stays the default single-gateway runtime.

Hosts join with `custom_transport.protocol1.joining`, which waits for an authority that
is still starting and checks the returned certificate against the bundle's authority
keys. Every process authenticates in NATS operator mode with its own short-lived user JWT
(`custom_transport.protocol1.nats_operator`, `NatsJwtCredentialSource`): hosts reuse an
unexpired persisted `nats-credential.json` or perform a two-phase bootstrap join over a
short-lived `joining_host` connection (`_INBOX.<runtime>.join`) before connecting their main
`NatsTransportAdapter` on `_INBOX.<runtime>` and rotating credentials in-place via
`NatsTransportAdapter.rotate_credentials` on routine renewals and partition handovers. On
the bundled server, `installation_authority` confirms `$SYS.REQ.CLAIMS.UPDATE` revocations
and writes the signed cross-process signal `trust/nats-revocations.json`
(`custom_transport.protocol1.nats_revocations_signal`, retained across the 30-day host
certificate lifetime) so `team_services`'s `PartitionService` (`credentials_enforced=True`)
completes handovers promptly; on an external operator-mode server without an operator key
(`assistant_cli nats external-account-setup`), `supports_instant_revocation` is `false` and
`PartitionService` waits `credential_lifetime_seconds + CLOCK_SKEW_SECONDS`. JetStream KV
reads, writes, watches, and locks wrap transient `NoRespondersError` during account reloads
in `custom_transport.protocol1.bucket_reads.retry_kv_no_responders`. For an external NATS
server, the Docker guide's "Message host trust" says how to set it up.

**Every host's upkeep** (`custom_transport.protocol1.host_runtime.MessageHost`): it joins,
reads the authority's newest revocations record at start and every half hour, renews its
certificate when two thirds of its life are gone (each renewal's id names the certificate,
the release and the contract digest, so retries keep it and a host upgraded in place never
gets an earlier renewal's stored answer back), and writes its own liveness record
(`UA1_HOSTS`) every 10 seconds, each lasting 30 seconds, so a stopped host shows as gone
within 30 seconds of its last write, as the presence heartbeat did, while one or two lost
writes do not make a running host look gone; nothing moves because of it. Liveness has a
loop of its own: the trust and certificate upkeep (the revocations record every half hour,
forgetting trust records nothing can still need every six hours, `TrustStore.forget`,
renewal when due) runs beside it, so a renewal that waits 30 seconds for the authority, one
the authority keeps refusing, or a join for more agent types that holds the certificate's
lock never delays or skips a write; once the host stops, no write goes out and a renewal
still waiting is cut off (it is asked again with the same id). The record lists the parts of
the host that are not healthy (`components`, at most 16, each with a code saying why), such
as an agent whose session was refused, and then says the host is `degraded`, since it still
serves the rest; a component the contract cannot carry is left out and logged
(`protocol1_host_components_invalid`), so it never stops the record. When they change, the
host writes its record again at once.
It signs its frames and its records (its host record, and the placements, sessions and agent records it
writes) with one identity, so a renewal switches all of them at once: a record still signed
with the old certificate would name another certificate than its signer, or be refused once
the old one's overlap ends. A host whose certificate lacks an agent type it now runs, such
as a specialist the team created while it runs, joins again for it (`MessageHost.rejoin`):
the join asks for the types its certificate names plus the new ones, the authority grants
it whole or refuses it, and a granted join gives a certificate at the next membership epoch
that the host signs everything with from then on. A type whose name no certificate can
carry is not asked for, and the caller is told. When a frame or
record names a certificate or an agent session this host does not hold yet, it reads it
from `UA1_CERTS`, where the authority and the team services publish them, verifies it, and
checks the frame again, once; a join reply too (`joining.join(fetch_trust=...)`). A lookup
that fails is logged (`protocol1_trust_lookup_failed`) and the frame is refused as it was,
at once.

**A host on another contract.** While the contract's label is a pre-release, hosts of one
installation refuse a peer whose contract digest differs (`kinds.CONTRACT_SHA256`, the one
reading of it; joins, renewals and host records carry it). A host learns that it runs
another contract than the installation from the team services' host record, which it reads
when it starts and whenever it changes (`MessageHost.follow_contract`; only a record the team
services signed counts, and the watch starts again after a NATS failure), or from a
`protocol_mismatch` answer to its join or renewal. It logs both digests once
(`protocol1_host_other_contract`) and tells its listeners, which drain its work; its record
then says `draining` and, once it holds nothing, `drained`. From then on it renews only to
give up its agents: a renewal for more is turned away, so it asks for none while it drains,
and the renewal once drained gets a certificate that grants no agents. Readers cannot read
the rest of such a host's record, only that it names another digest, and that it is
authentic, and that its key and runtime name the host that signed it: a host writes only its
own liveness record, so no host can say another runs another contract
(`TrustStore._checked`). Under one launcher every process starts from the same release, so
this happens only when a process is restarted on its own after the code under it changed.

**The team services** (`team_services`, `assistant_cli run-team-services`) run as host
`team-services` with the `team_services` and `scheduler` roles (plan decisions 44 and 66;
signing scheduled run contexts on `svc.scheduler` and standing schedule permits), started
by the launcher right after the authority. They use a placement or session they
read from `UA1_PLACEMENT` or `UA1_CERTS` only when it verifies (signed by a team services
host and stored under its own key) as defense in depth alongside per-process NATS permissions:
one that does not counts as absent and is logged with its key and the
refusal (`team_services_record_refused`), and a renewal or close signs again only the
session they hold. One instance serves a team at a time:
it takes the key `team_services.<team>` in `UA1_LOCKS` with compare-and-set, holding a
30-second lease renewed every 10 seconds. The lock names the process instance, not only
the runtime, so a second copy of the same host, or a restart while the old process still
runs, waits as a standby (keeping its trust and short-lived NATS JWT renewed without
publishing liveness), logs which instance serves, and takes over when the lease runs
out or the first releases it on a clean stop. The lease is kept from the moment an instance
takes the lock, also while it prepares to serve, and an instance that loses it before it
serves serves nothing. A lock value no instance can have written (an empty one, or a lease
ending later than a whole lease from now plus the clock tolerance, such as a holder whose
clock ran ahead) is taken over once the key's revision stayed
unchanged for a lease (`team_services_lock_invalid`), since a live holder renews every 10
seconds. A stop first stops taking requests and waits, at most 30 seconds, for the ones
being handled to finish and be answered, so no change commits after the lock is released.
It releases the lock even when
unsubscribing or writing the last host record failed, after that record, so the next
instance does not wait out the lease. Every instance runs as one host with one
certificate, so an instance that takes the lock first signs with the host's newest
certificate in `UA1_CERTS`, which the serving instance may have renewed while this one
waited (a replaced certificate signs nothing new five minutes after its replacement, and
readers and the authority then refuse it), renews it at once when it is due, and reads the
current revocations record, since a standby may have waited longer than the one it read at
start lasts. An
instance that finds another holding the lock stops at once. A renewal that fails for another reason (NATS not answering in time, a
short outage) is tried again every 2 seconds while the lease lasts, each failure logged
(`team_services_lock_renew_failed`), and the instance keeps serving: its lease still keeps
others out, and stopping would stop the whole team, because the launcher stops every
service when one exits. When the lease runs out unrenewed it tries one last
compare-and-set at the revision it wrote, cut off well before a standby may take over: it
succeeds only when no other instance wrote the lock since, so nobody else served, and the
instance keeps serving (`team_services_lock_lease_resumed`). That is what a laptop's sleep
or a paused virtual machine looks like, since the event loop's timers stop with the machine
while the wall clock runs on. Otherwise it stops (`team_services_lock_lease_ended`), since a
standby may take over from then on. A NATS connection that closed for good stops it at once
(`team_services_nats_closed`), and every lost lock ends the process with exit code 1. A renewal
whose write reached NATS but whose answer was lost is recognised by the lock still naming
this instance, not taken as a lost lock. Taking the lock follows the same rule: when NATS
or the connection to it fails while a standby checks the lock, or while a first instance
starts during a short outage, the attempt is tried again every 2 seconds until it succeeds
or the process is stopped, logged the first time and whenever the error changes
(`team_services_lock_acquire_failed`). The instance serves only after its own write of the
lock succeeded, and a malformed lock record or a closed NATS connection still stops it.
Every instance writes the same host record (`team-services` in `UA1_HOSTS`), so only the
one that holds the lock writes it, once it serves: a standby never looks like the serving
instance, the record appearing means the team services answer, and an instance that lost
the lock writes it no more.
They serve the team's addresses (`svc.team` and `svc.scheduler`) and answer:

- `sessions.open`: the host's certificate must allow the agent's type and have room under
  its session limit, and the agent must not run on another host (agents stay on their
  host; `already_placed` names it). Under the same mutation lock (`SessionService._changing`,
  shared with `team_services.partitions.PartitionService`, CR-2), `sessions.open` re-reads
  the agent's partition ownership record (`<team>.partition.<p>` in `UA1_PLACEMENT`) before
  its placement compare-and-set and refuses unowned, foreign-owned or `released` partitions
  with `partition_not_owned` naming the partition. The placement is written with
  compare-and-set, under a sequence that never goes back, also after a close deleted the
  key (its signed sequence is the placement's fencing token); the session, naming the
  placement's revision, is signed into `UA1_CERTS`, and its start is the placement's
  `placed_at`, which each new placement of an agent moves later. Only the team lead's type
  on a lead host gets the `lead` role;
- **Partition ownership and four-step handovers** (`team_services.partitions.PartitionService`,
  decisions 92 and 96–100): team services maintain signed `partition_owner` records for
  partitions `0..N-1`, assign empty partitions balanced across live lead/worker hosts after
  checking credential fit with `custom_messages.wire.permissions.roles_permissions` and
  `nats_jwt.user_credential_bytes`, never move an occupied partition without a handover or
  cut-off/retired release, and execute the four-step handover (1: `released` via CAS, one
  connected handover at a time per host; 2: old host drains and hands back within
  `handover_seconds`; 3: old host renews with `new_nats_public_key` omitting the partition
  and authority revokes the old key where supported; 4: `owned` written for the new host
  with group placement moves after revocation or `credential_lifetime_seconds +
  clock_skew_seconds`). On fresh or upgraded starts in `run-team-services`, `PartitionService`
  uses an internal startup spread settle window (5.0 s quiet window after the last host join,
  30.0 s maximum cap; 0.0 s default on `PartitionService` and `serve_team` for deterministic
  tests): while settling, each newly joined host owning zero partitions immediately receives
  one starter partition so `wait_for_usable_partition()` unblocks without delay, occupied
  partitions assign immediately, and `sessions.open` on an unowned partition immediately claims
  only that partition for the requesting host (paired with `stable_agent_identity.py` keeping
  unique unowned prior/persisted IDs and `AgentProcessHost` settling lost unowned claims before
  runtime recovery and refreshing/rotating the host's scoped NATS JWT for the claimed partition
  before serving control subjects or writing `UA1_AGENTS`); once the settle window expires,
  remaining unowned partitions spread evenly
  across all joined hosts in one pass with zero startup handovers or NATS revocations. Hosts
  joining after the 30 s startup cap still trigger one-at-a-time connected empty-partition
  rebalancing (preserving Protocol 1.0's no-overlapping-release invariant); empty rebalancing
  iterates from the highest partition number downward and skips partitions assigned within a
  10.0 s recent-assignment grace window (`empty_rebalance_grace_seconds`) for hosts that already
  own at least one partition (scheduling a reconcile wake-up when grace expires), while never
  blocking a zero-partition late joiner from receiving its first partition immediately. On the host side, `AgentProcessHost._renew_for_partitions` treats verified
  transient `RequestRefused(invalid_body, /body/partitions)` responses as ownership-changed
  races (concise `INFO`, escalating to `WARNING` on unchanged repeats and `ERROR` after 5
  consecutive unchanged failures) while re-raising structural refusals. Under operator-mode
  NATS (`credentials_issued=True`), `AgentProtocol1WorkBridge` gates taken-over gone-lead
  consumer drains (`control~<old>` and `agent~<old>` in `UA1_PART_<team>~<p>`) on the host's
  live NATS credential partitions and `HostPartitionTracker` ownership
  (`classify_gone_drain_partition`): partitions granted in `host.credential_partitions` (and
  neither released, rejected, nor unowned after tracker catch-up) drain normally; partitions
  owned by the host while awaiting tracker readiness or credential renewal wait without
  calling JetStream until granted or lost; and unowned, released, or rejected partitions are
  never bound or inspected, log once at `WARNING`
  (`event=agent_gone_lead_drain_skipped_unowned_partition`), are kept in an in-memory deferred
  map for the current process lifetime (automatically resuming if this process later acquires
  that partition), and are excluded from `active_gone_agent_drains()` so
  `prune_departed_agent_rows()` can prune stale dead lead status rows instead of deadlocking
  (across a lead process restart, pruned rows are not rediscovered, while any non-empty
  leftover consumers remain observable through `installation_authority`
  `event=agent_consumers_kept`). Before any handover or partition-shrinking key rotation,
  `AgentProcessHost._execute_handover` (early in step 2) and `_renew_for_partitions` (for
  every `current - working` shrink, with `_is_renewal_paused()` keeping routine `renew_if_due`
  from bypassing it) await `stop_gone_agent_drains_for_partitions()` so active gone-lead
  drains unsubscribe cleanly before `host.renew(rotate_nats_key=True)` with zero NATS
  permissions violations; `rejoin()` rotates the adapter before `on_credential` fires (a brief
  bounded window shared with the host's own receivers), after which
  `notify_credential_partitions_changed()` immediately stops active gone-lead drains and holds
  them pending until credentials re-grant. Cut-off and retired
  hosts release all partitions at once, while a
  host on another contract keeps occupied partitions until its agents finish draining so
  control commands stay reachable. A forged host record in `UA1_HOSTS` cannot immediately
  evict a live host before its last verified liveness record expires. If a receiving host
  reports `partition_credential_too_large` in `UA1_HOSTS`, team services reassign the
  partition to another fitting host or leave it unowned;
- `sessions.renew` and `sessions.close`, for sessions on the asking host. A renewal is
  refused (`not_allowed`) for a session that has ended or whose placement is no longer the
  one it was opened for (its host and `placed_at`), so a session closed earlier never comes
  back when its agent is placed on the same host again. A close removes the session's own
  placement unless the agent is handed over, never a newer placement of the agent; a session
  that has already ended is not signed again (the answer is its recorded end), so a
  repeated or late close changes nothing, while a retry still finishes a close whose
  removal failed. A placement kept by a `handed_over` close continues to name the prior host
  while `PartitionService`'s four-step partition handover completes and moves the placement
  to the receiving host via compare-and-set; separately, task-level gone-holder takeovers
  are coordinated by `CustodyOperations` using protocol 1 custody windows (`custody.decide`,
  `custody.confirmed(reassigned)`, `custody.moved(adopted_elsewhere)`). Every refusal is logged (`agent_session_refused`, with the
  outcome, agent and host).
  A host whose record names another contract digest gets no new placement (`sessions.open`
  answers `not_allowed`, logged with both digests as `agent_session_refused_other_contract`);
  its sessions are still renewed and closed, so it keeps receiving control messages for the
  tasks it holds while it finishes or hands them back;
- people's memory commands, `memory.list`, `.show`, `.create`, `.replace`, `.delete` and
  `.undo` (`team_services.memory`), which the gateway sent the team lead's process as a
  durable `ManagerMemoryCommand` until phase 2. They run the same memory service on the
  same database, with the team lead's memory settings (its agent type's overrides
  included, `config_loader.lead_memory_config`), in a worker thread so
  the lock and upkeep keep running. Memory commands run side by side (at most 16 at once,
  `LiveHost.serve`): the store's write lock and the stored outcomes order them, and a slow
  database must not hold up the session renewals queued behind them. The person comes
  only from the command's authority token: a token presented by another host than the one
  that signed it is refused `bad_authority` (contract "Who may present a token"); its
  person reference is read back from the gateway's copy of the team's people
  (`team_services.people`, `PeopleDirectory.person_by_ref`), and a person who is unknown,
  disabled or removed, or a sender that is not a gateway, is answered `not_allowed`.
  Agents' own memory operations (root task tokens) are not answered here yet; agents
  still use their tools in their own process. The same ownership rule decides as before
  (`access_control.ownership`). A person's command no longer records the chat it came
  from with the fact's events. Replies fit the contract's limits (README "Reply size"): a
  list returns as many facts as fit in one frame and says where to continue. Fact text
  travels inline, at most 32,768 characters (`INLINE_TEXT_MAX_CHARS`); a longer
  fact (only agents and imports write one) is never cut or skipped, as plan decision 77
  has it for knowledge: showing it explains why it cannot be shown, a list page ends just
  before it (or explains it and where to continue), a change whose reply would carry it
  is refused, and an undo that restores it answers without it. Only a command's own
  mistakes are `invalid_request` (`PinnedMemoryInputError`); any other failure is logged
  and answered `runtime_error`.
- the Web Chat Knowledge page's commands and agent merge command, `knowledge.list`,
  `.read`, `.history`, `.write`, `.add_note`, `.archive`, `.revert`, `.merge`,
  `.list_contributions`, `.count_contributions`, `.read_contribution`,
  `.publish_contribution` and `.withdraw_contribution` (`team_services.knowledge`),
  the durable `ManagerKnowledgeCommand` until phase 2, on the same knowledge service
  (`knowledge_base.service.knowledge_service_for`, shared with the agents' tools),
  with the team's knowledge settings (`agent.knowledge`; agent types cannot override
  them), which also decide whether the gateway shows the Knowledge page. Replies name
  a person editor by reference, and an agent by its type (from `verified.session.agent_type`
  on `knowledge.merge`); a historical type longer than the contract's 25-character cap
  (plan decision 56) is shown as "Agent" and logged once.
  Text up to 32,768 characters (`custom_messages.wire.sizes.INLINE_TEXT_MAX_CHARS`)
  travels inline when it fits within one frame (262,144 bytes); longer text (up to
  `agent.knowledge.limits.max_body_chars`, 24,000 by default and at most 500,000, and
  `max_note_chars`, up to 50,000) or inline text that would push a request or reply
  over the frame budget travels transparently as `text/plain` blob references in
  `UA1_BLOBS` (`custom_transport.protocol1.knowledge_blobs`), and an oversized detailed
  `page` (or `contribution.current`) travels as a validated `application/json` blob.
  List replies (`pages`, `contributions`, `revisions`) paginate with `next_offset`
  without spilling sub-limit inline snippets or page text when pagination alone fits,
  and the gateway fetches continuations until it has the browser's page of 20. Review
  flags are capped at the contract's 100, and the message says how many there are. The
  gateway refuses empty notes before sending, normalizes tags as the service stores
  them, and keeps the browser's values within the contract's bounds.
- the team's `UA1_BLOBS` object-store ownership index and lifecycle command
  `blobs.register` (`team_services.blobs`,
  `storage.blob_index_repository`, SQLite and PostgreSQL): writers register ownership
  of `{team}~{sha256}` objects in `OBJ_UA1_BLOBS` (written and verified directly via
  `custom_transport.protocol1.blobs` using ADR-20 subjects/metadata, 131,072-byte
  chunks, `Nats-Expected-Last-Subject-Sequence` CAS, no rollup headers, and direct
  `$JS.API.STREAM.MSG.GET.OBJ_UA1_BLOBS` chunk reads without reader consumer-create
  grants). Ownership registration, retention expiration (`agent.blob_retention_days`,
  default 7, operator-only, exported in team transfer settings schema v16), and
  immediate person-departure deletion (called via gateway-only `team.delete_person_data`
  on `svc.team` from `assistant_gateway.application.person_lifecycle` and invoked
  in-process through the same `TeamPersonDepartureService.delete_person_data`
  helper from `team_services.person_standing` on disable/remove) are serialized under one
  lock in the single lock-holding `team_services` instance so reusing an existing blob
  cannot race last-owner deletion. Unowned blobs are queued durably in
  `protocol1_blob_pending_deletes` in the same transaction that removes the last owner,
  retried on startup before serving `svc.team`, deleted via a `deleted: true` marker
  keeping owner headers plus chunk and earlier-metadata purge (reclaiming the blob's
  own chunks first if `OBJ_UA1_BLOBS` is at `transport.queues.max_bytes.blobs`), and
  backed by an orphan-chunk sweep that removes unreferenced chunks and chunks
  referenced only by `deleted: true` markers after `orphan_chunk_grace_seconds` plus
  clock tolerance;
- protocol 1 dead letters and unified person-data departure cleanup
  (`custom_transport.protocol1.dead_letters`, `team_services.dead_letters`,
  `team.delete_person_data` on `svc.team`): every protocol 1 durable receiver sets aside
  refused or failed messages through `DeadLetterSetter`, deriving an unguessable
  deterministic `copy_id` via domain-separated HMAC-SHA256 from a receiver-local key
  materialized from its application key plus `(stream, stream_sequence, stored_timestamp_ns)`
  so redeliveries replace half-finished raw copies (`max_msgs_per_subject: 1`) without
  leaving orphans and recreated streams reusing sequence 1 never collide with prior
  receipts. Raw copies (`ua.v1.<team>.<runtime>.dlq.raw.<copy>`) are stored only up to
  `max_frame_bytes` (otherwise `raw.stored: false`), followed by a signed `dlq.notice`
  (`ua.v1.<team>.<runtime>.dlq.notice.<copy>`) carrying identifiers only, and the
  original message is acknowledged only after both writes succeed. When `UA1_DLQ_<team>`
  is full (JetStream `10077`), `set_aside_and_ack` (tracked per `(stream, seq)` in
  `DeadLetterHoldTracker`) holds the message with `+WPI` and re-publishes both raw copy
  and notice on each attempt until space returns; non-full publish errors do bounded
  short retries and leave the message unacknowledged so deliveries count and exhaustion
  handling can recover it. Messages that exhaust `max_deliveries` without a set-aside are
  primarily caught by `DeliveryAdvisoryWatch` pulling JetStream's
  `$JS.EVENT.ADVISORY.CONSUMER.MAX_DELIVERIES.<stream>.<consumer>` advisories from each
  team's `UA1_DLQ_ADVISORY_<team>` workqueue stream (`adv_team~<team>` in `DeadLetterService`
  for partition, pool, and edge streams; `adv_auth~<team>` in `InstallationAuthority` for
  `UA1_TEAM_WORK_<team>`): each advisory reads its named `(stream, stream_seq)` via
  `STREAM.MSG.GET`, acks and does nothing if already gone, or sets aside as `delivery_limit`
  (holding with `+WPI` while `UA1_DLQ_<team>` is full) and deletes the exact sequence even
  while later messages remain in flight on a busy consumer. `sweep_exhausted_streams` stays as
  the periodic idle-consumer cutoff backstop (`delivered.stream_seq` when `num_ack_pending == 0`,
  else `ack_floor.stream_seq`) and `DeadLetterService` checks `STREAM.INFO` `state.first_ts` on every non-empty
  work stream of its team (partition, pool, edge, and read-only metadata on `UA1_TEAM_WORK_<team>`),
  posting an idempotent administrators' Inbox notice (`queued_message_expiring`)
  naming the stream and `first_seq` when the oldest stored message comes within 24 hours of
  `max_age` (surfacing CRIT-1's no-pull case before JetStream drops it, while keeping
  `InstallationAuthority` free of the database).
  `DeadLetterService` runs both the notice watch on `dlq~<team>` and the advisory watch on
  `adv_team~<team>`, verifies each raw copy's
  size and SHA-256, deletes copies naming already-departed people immediately, alerts
  administrators via Inbox (`AccessRepository.record_dlq_notice_report`, atomic with
  per-`(team_id, issuer_runtime, copy_id)` receipts in `protocol1_dlq_reported_notices`
  and per-`(team_id, original_stream, original_stream_sequence, raw_sha256)` receipts in
  `protocol1_dlq_reported_originals` so cross-runtime duplicates never repeat alerts)
  and the owner's configured chat (holding on Inbox+receipt store outages without re-sending
  chat; a crash between committing Inbox+receipts and sending chat loses that batch's chat
  copy while keeping the durable Inbox notice, and `Protocol1AdminNoticeSender` in
  `team_services/dead_letters.py` sends administrator chat copies as durable signed
  `person.notify` frames with `recipient: {"type": "administrators"}` and a C36 loop guard
  suppressing chat re-alerts when every set-aside item is itself an administrator
  `person.notify`),
  names the person (by `PeopleDirectory` display name or `"a person not in the team's records"`)
  and validated task/request ids for `upgrade_old_format` copies without quoting personal
  request text, recovers exhausted notices from `UA1_DLQ_<team>` using persisted scan
  cursors (`protocol1_dlq_scan_cursors`; all three tables are local JetStream reporting state
  and never travel in a team transfer), and sweeps departed copies and aged orphaned raw
  copies under a per-pass time budget tied to the departed set. Unified
  `team.delete_person_data` (`TeamPersonDataOperations`, `TeamPersonDepartureService`)
  removes both blob ownership and protocol 1 + `upgrade_old_format` dead-letter raw
  copies naming the departed person under one operation with single-continuation
  deduplication and `retry_later` overflow semantics;
- the chat's topic commands, `topics.list_tags`, `.find_threads` and `.tag_thread`
  (`team_services.topics`), on the same conversation store. All requested tags and
  the reply commit in one transaction, with the retry key checked under the store's
  write lock. An old retry never restores tags or privacy settings changed later.
  Tags are at most 64 characters after normalization, with at most 20 per tagging
  command. The gateway, agent tools and automatic tagger use `topic_tags`; invalid
  typed input is refused in plain words before sending. Automatic oversized hashtags
  are skipped with a warning. Existing oversized tags stay stored but are omitted
  from lists with `event=topic_tags_omitted`, without logging the tag text.
- people's schedule lists and controls, `schedules.list`, `.pause`, `.resume`, `.disable`
  and `.remove` (`team_services.schedules`, the durable `ManagerScheduleCommand` until
  phase 2), on the same schedule store and with the same rules
  (`custom_agents.person_schedule_controls`). A person sees and changes only the
  schedules they own. Every schedule change is signed for the person the request's route
  verifies (`GatewayScheduleApplication._resolve_change_caller`), never for the
  instance's default person because a route or session key is missing; an unidentified
  route is refused. Web Chat and chat commands forward the caller's route, while the
  operator command line's `cron-*` and `heartbeat-*` commands send the console's own route
  (`GatewayRequestContextService.console_route`) and act as the instance's person. With
  gateway users off (`gateway.users.enabled: false`), a console route still resolves to
  the instance's person, while a chat-app route without a canonical id is refused (even
  for a leftover owned session). A system schedule changes only for people who could
  approve a `system_schedule` change: the gateway's own rule (`PersonChangeCheck`,
  wrapped as `team_services.schedules.SystemScheduleCheck`) with the person's current
  roles from the people copy. A change names the version the person listed
  (`seen_version`, the listing digest); the store checks it and the change's permit in its write
  transaction, and stores the reply, with the new version, in that same transaction.
  PostgreSQL locks the command's retry key before its schedule, so even concurrent
  reuse of one request id with different schedule ids cannot make two changes.
  A changed listing digest answers `changed_since_read`. A permit mismatch with an
  unchanged listing digest answers `not_allowed` with a warning in the log, including
  when a regular run advanced the next fire time during the permission check.
  Storage failures answer `runtime_error` without storing a refusal; a lost commit
  acknowledgement is answered from the stored outcome. A chat's own list names the chat by its
  delivery reference (below). Creating schedules runs on `svc.team` via `schedules.install`,
  with the same modes and system-schedule permit checks.
  The team lead's scheduler wakes at once for its own changes; a change made here reaches
  it at its next pass, within a minute.
  Lists read a snapshot without pruning, restrict rows to the person's team and
  ownership, and page by schedule id so scheduler advances do not move rows between
  pages. Each reply fits the contract's byte limit and returns `next_offset` when
  more rows remain. Long names are shortened only in the view, with a warning.
  Run-note settings and state are included within the schema and frame limits;
  oversized structured notes are omitted with a warning and remain stored unchanged.
  An invalid saved optional time is omitted with a warning; `invalid_time_fields`
  keeps an invalid pause's Resume control available without inventing a timestamp.
  New pause writes reject invalid or zone-less stored times.

**Delivery references and protocol 1 gateway work** (`custom_transport.protocol1.delivery_refs`,
`assistant_gateway.protocol1_work`, `custom_agents.protocol1_work`, `team_services.work_inbox`):
a person's request (`task.request`), result (`task.result`), question (`task.question`),
answer (`task.answer`), notice (`person.notify`), delivery receipt (`delivery.receipt`),
credential and manual-signup forms (`credential.form.request` and `credential.form.result`),
and tool setup (`tool.setup.request` and `tool.setup.result`) travel as signed protocol 1
durable frames through persistent SQLite/PostgreSQL outboxes
(`protocol1_durable.durable_outbox`, sign-once saved bytes, copy-first to
`UA1_TEAM_WORK_<team>`, backoff on JetStream `10077`) and pull receivers
(`protocol1_durable.durable_receiver` on `PullRunner(bind_only=True)` with
atomic domain + replay-ledger transactions in `storage.protocol1_replay_ledger`).
When an agent-signed `pending_sign` outbox row belongs to a retired, unknown, or
non-local agent ID that will never obtain a signing session on the host (never
re-signed under another `agent_id`, preserving sign-once / `idempotency_key` integrity),
`AgentProcessHost._pending_sign_unrecoverable` lets `Protocol1DurableOutbox` expire it
once through `_expire_entry` and `on_expired` (`last_error_code=pending_sign_unrecoverable`)
instead of warning every 60 s for up to 7 days. Active local stable identities
(`agent_stable_identities`), attached or renaming agents, host-signed rows, expired
host certificates, shutdown/draining hosts, and rows still within the 120 s startup
attach grace window (`PENDING_SIGN_ATTACH_GRACE_SECONDS`, giving configured startup
agents time to join and attach before evaluating unhosted rows) always keep waiting.
Kept `credential.form.result` and `tool.setup.result` sends sign and publish directly to the
currently known lead with `/audience/id` in their idempotency key so resending to a
replacement lead inside NATS's 600-second duplicate window is never dropped; recovered
credential-form and tool-setup results wait until team records confirm the routed lead
(`route_not_confirmed`) and wake on `confirm_lead` / `set_lead`.
Every chat is named on the wire and in agent-side state only by an opaque `delivery_ref`
(`dr_` plus a keyed HMAC-SHA256 of the gateway's session key, using
`InstanceLayout.trust_delivery_ref_key_path`, mode 0600) and `delivery_mode`; no agent-side
record, prompt, form/setup frame, or `notify_user` result holds chat, channel, or account ids.
Each gateway reads only its own `edge~<team>~<edge>` consumer(s) on `UA1_EDGE_WORK_<team>`
(provisioned by the authority from explicit, disjoint per-team `edges` in
`trust/expected-hosts.json`), accepts `credential.form.request` and `tool.setup.request` only
from a verified `lead_host` (`agent_role == "lead"`) with a matching `root_task` authority
token, and resolves `delivery_ref` strictly from its own sessions, requests, and scheduled
targets (logging and refusing unknown references, never guessing). Attachments, oversized
text, and non-secret credential form `template_variant` JSON travel through `UA1_BLOBS`
(`OBJ_UA1_BLOBS`) with SHA-256 verification and owner-tracked retention (`TeamWorkInbox`
records `root_task_id -> request_id` on `task.request` copies and starts retention countdown
when the lead's terminal root `task.result` copy arrives; departure deletion in
`team.delete_person_data` also passes the departing person's `delivery_refs` so dead-letter
raw copies—including set-aside `credential.form.request` and `tool.setup.request` frames
naming them only by `delivery_ref`—are deleted). When `team.delete_person_data` receives an
unsigned `UA-Refused` header, `GatewayTeamData` and `GatewayPersonLifecycle` keep the pending
`delivery_refs` for retry rather than treating it as a decision. `GatewayTeamData` owns the
consecutive refusal counters and `ERROR` alerts: codes in `TRANSIENT_REFUSAL_CODES`
(`{"handler_failed", "revocations_not_current"}`) stay on the plain retry cadence (`RETRY`,
60 s), logging `ERROR` (`event=person_team_data_delete_repeated_transient_refusal`) every
`transient_refusal_alert_after` (10) consecutive refusals and `WARNING`
(`event=person_team_data_delete_unavailable`) otherwise; all other unsigned refusal codes
return `UNCONFIRMED_BACKOFF`, logging `WARNING` (`event=person_team_data_delete_unconfirmed`)
below internal constant `refusal_alert_after` (3) and `ERROR`
(`event=person_team_data_delete_repeated_refusal`) at or above 3. `GatewayPersonLifecycle`
records the exponential backoff (`300 s` doubling to `3600 s`) at `WARNING`
(`event=person_delivery_refs_retry_unconfirmed`) and clears `GatewayTeamData` counters through
`GatewayPersonTeamData.clear_refusal_state` on success, when pending rows are empty or pruned,
or on person restoration (any signed reply also clears them in `GatewayTeamData`). A signed
`not_allowed` reply from `team_services`
logs `ERROR` (`event=person_team_data_delete_refused`,
`event=person_delivery_refs_retry_refused`) and enters `REFUSED_BACKOFF` while retaining the
pending `delivery_refs` for retry once an administrator resolves the block.

- people's task lists and removals, `tasks.list`, `.list_finished`, `.remove` and `.purge`,
  and the team lead's context dump setting, `debug.dump` (`team_services.relays`): the agent
  itself answers these, so the team services find its host in its placement and pass the
  same body to its address (`ctl.agent.<agent>`) with the gateway's command token unchanged,
  then answer with the agent's reply. `debug.dump` without an agent goes to the team lead.
  An agent that runs nowhere is answered with a plain refusal. They use a placement only when
  it verifies, as for sessions, so a forged or stale one never sends a command to another
  agent, and one unreadable placement never hides the lead's.

Every unknown operation is answered `unsupported` at once.


**Agent processes as hosts** (`custom_agents.agent_host`,
`custom_transport.protocol1.host_partitions`): the launcher starts the team
lead's process as host `lead` (roles `lead_host` and `worker_host`) and each startup agent's
process as a bounded host id derived from its label and a SHA-256 suffix (role `worker_host`), lists them for the authority, and tells
each process its host id (`strands_main.py --host-runtime`). Each host watches verified
`partition_owner` records through `HostPartitionTracker` (gating usable partitions on
those named in the host's current authority-issued operator-mode credential), resolves stable persisted `agent_id`s (`<= 32` characters,
preferring least-filled owned partitions, decision 98) per configured slot (`agent_stable_identities` via `custom_agents/stable_agent_identity.py`) for the team lead and configured startup workers while drawing fresh IDs for dynamically launched workers (`custom_agents/agent_instantiation_service.py`), and
executes handover steps 2 and 3 (draining/handing back held work within `handover_seconds`,
closing sessions as `handed_over`, rotating its NATS key on renewal, and excluding any
partition whose renewal hits `not_allowed` credential size while reporting
`partition_credential_too_large` in `UA1_HOSTS`). Every agent in the team lead's
process has its own NATS connection and event loop, so the host joins once, on the first
agent's connection, and each agent opens its own fresh session when it connects
(`sessions.open`, with its definition digest) and closes it as it leaves. Attaching never
waits: joining and opening sessions retry in the background, and protocol 1 work queues
begin pulling once the host joins and opens its agent session. A request to an agent runs on that agent's own loop and is
answered signed as the agent (`custom_agents.relayed_task_controls`: the task controls run for
the person the gateway's token names, read back from the people copy). Configured agents reuse their persisted `agent_id` across restarts while opening a fresh `session_id` per launch, so a host closes any earlier sessions its previous run left behind
by reading the verified agent-session records in UA1_CERTS (keeping the active session open and re-arming cleanup if a new session is still opening). A placement's KV revision
cannot identify its session: certificate upkeep rewrites placements without changing
the session id. A malformed or forged record, or one removed meanwhile, is skipped with a log line
(`event=agent_host_record_refused`) and never keeps the agents from their sessions. The team
lead's host may run any agent type in the instance's catalog, including specialists created
while it runs: the launcher lists it with `agent_types_from_catalog`, the authority reads the
catalog at each join, and a join asking for different grants gets a new certificate (a join
asking for exactly the same gets its certificate back). A join with the key of the host's
current certificate keeps the types that certificate grants, as a renewal does: removing a
specialist from the catalog leaves its running worker running, and the lead's host asks for
every type it holds again whenever it joins for a new one, so a removed type no longer gets
every later join for a new specialist refused. The type leaves the certificate when the
process restarts and asks for the catalog's types afresh. A host that meets a relayed frame
whose token another host signed reads that host's certificate from `UA1_CERTS` too.

Failed session closes stay in a pending list and retry every ten seconds while the host
runs. A failed startup scan retries too. Refused openings double their delay only to
five minutes, so refusals can continue for days without arithmetic overflow. Background
openings, renewal, contract watching and drain steps log unexpected failures and retry.
Startup type names must fit the contract's 25-character agent-type token and are checked
when configuration is loaded. Runtime ids use a bounded readable label plus a digest,
so replica labels cannot collide with a hyphenated type name. A manually started agent
without --host-runtime logs that Tasks controls and live context dump changes need the
team launcher.

Relays run beside session operations, rather than holding the team-services command
queue while an agent answers. Their ten-second deadline leaves time for the gateway's
fifteen-second deadline. A missing agent, a slow answer and a refused command have
different plain messages; a timeout says the result is still uncertain. Context dump
routing uses the newest live lead session and matching placement on an accepting host,
preferring it over a draining one. Lists return complete rows that fit the encoded
frame limit, with next_offset; the gateway follows those offsets to fill the existing
browser page. One purge returns at most 100 receipts; another reviewed purge removes
remaining queued tasks.

Agent commands that change state save admission and the final reply in the manager
database using storage.relayed_command_outcomes. Retrying an older command returns
its reply without undoing a newer command. Runtime settings and cancellation cannot
share one transaction with this reply, so admission is saved first. A crash before the
final reply leaves an explicit unknown result; a retry never carries that command out
again. The person refreshes the queue or setting to inspect its actual result. Web Chat
uses a typed live_applied result instead of parsing the reply text.

Every running agent holds a session (plan 13B.5, decided 2026-11-06). Without one an agent
has no address, so nothing can ask it anything and its exit goes unseen. So:

- A refused session is asked for again, 5 seconds after the refusal and twice as long after
  each further one, up to every 5 minutes, for as long as the agent runs, one opening at a
  time: `limit_reached` (a worker leaving makes room; raising the worker limit takes a
  restart of "all", which lists the lead's new limit), `already_placed` and `runtime_error`
  alike. Each change of refusal is logged once (`event=agent_host_session_refused`), and so
  is the opening that finally succeeds (`event=agent_host_session_opened`, with how many
  refusals came before). Waiting for the first answer at start is not a refusal.
- `not_allowed` for a type the host's certificate lacks, such as a specialist the team
  created while the process runs: the host reads the team's agent catalog again, and when
  the type is there it joins again for it (`MessageHost.rejoin`) and opens the session at
  once. A type whose name no certificate can carry (over 25 characters, or characters other
  than letters, digits, `-` and `_`) is never asked for.
- While an agent has no session, its host's record lists it as an unhealthy component named
  `<agent type>-<agent id>` (the type cut to 25 characters, other characters as `_`), with
  why as its code: `session_limit_reached`, `session_not_allowed`, `session_type_not_granted`
  (the authority did not add the type), `agent_type_not_certifiable`,
  `session_already_placed`, `session_runtime_error`. A record holds 16 components, so with
  more such agents the last is `more-agents` (`sessions_refused`). The host writes its record
  again at once when the list changes. Readers of the team pass on what live hosts of the
  team list (`custom_transport.protocol1.team_agents.TeamAgents.host_components`), since
  such an agent has no record of its own.
- Each opening that got an answer is followed by one with a new request id, and each daily
  renewal has its own (the session and the sequence of the record it renews, as a digest),
  kept only for retries of that one request. Session operations keep no stored reply;
  repeating an open replaces its placement and session. A refused renewal opens a new session.

**Agent records and who is live** (step 7a): each agent's host signs the agent's state into
`UA1_AGENTS` (key `<team>.<partition>.<agent>`, the partition computed by
`custom_messages.wire.partitions.agent_record_key` with the count the host's trust store took
from the bootstrap bundle, the saved `transport.queues.partitions`, so a host's grant can
name the partitions it owns: starting, idle, busy, paused or exiting, whether it
accepts work, and its `display_name`, plan decision 69) when the agent reports a change
(`custom_agents.agent_host.report_agent_state`, called wherever the agent refreshes its own
state row, when a worker starts winding down after losing its launch lease, and when an
agent begins draining for another contract). Starting and paused agents accept no new work.
The agent reports `starting` until routes and recovery are ready. It writes at
most every 2 seconds, so a burst of busy and idle turns costs one write. "Exiting" is
written at once as the agent leaves, before its session closes, and the record is then
removed, since agent ids are new at every start; a host's start also removes the records
its earlier run left, read verified as its own (one that does not verify is left and
logged). Unfinished removals and failed startup listings retry during upkeep. Removal
checks the current signed record and deletes only that exact bucket revision, so a
concurrent replacement survives. Under operator-mode NATS, stale-record and departure
deletes are gated on `host.credential_partitions`: when the partition is not yet on the
active NATS credential, the host defers quietly at DEBUG while ownership is ours or
unsettled (retrying during upkeep once credential rotation covers it) and skips retries
for partitions owned by another host, released, or rejected so the three-minute bucket
TTL expires them without hitting NATS permission-violation timeouts. An unchanged record is signed again every minute with
the current certificate; this also repairs removed records. A missing placement is
reopened through the team services, which own placements. A record whose ownership
cannot be verified is left in place rather than deleted on the strength of its key alone.
Refreshes and unfinished exits run as separate supervised jobs, one of each per agent,
so an agent waiting for a replacement session cannot prevent healthy agents refreshing.
Closure is tracked per session, including one returned after its agent detached.
Every agent record expires within three minutes, and the bucket enforces that lifetime
even for unverifiable data, so abandoned records leave without a claim of ownership.
This is a pre-release contract change: records without the new expiry are refused.
Readers use `custom_transport.protocol1.team_agents.TeamAgents`, which
watches `UA1_AGENTS`, `UA1_PLACEMENT`, `UA1_HOSTS` and the team's session records in
`UA1_CERTS`, verifies each record's signature and bucket key, and counts an
agent live while its record is not exiting, its placement names the type and host that signed the
record, and that host's liveness record has not expired (checked again every 5 seconds,
since an expired record gives no change), so a stopped host's agents drop out at most 35
seconds after its last liveness write. Whether an agent is the team lead comes from its
session's `agent_role`, which the team services signed. That session must name this agent,
type and signing host and still be current; a role is never cached by session id alone.
The host's liveness certificate must be at least the placement's `host_epoch`.
Replay protection is kept per key and signing host, including after deletion. A refused
record cannot consume another host's sequences. Temporary trust failures retry without
waiting for an agent to change state; failed watches reopen and expiry checks continue.
A reopened watch is no departure: the records already held stay until the new watch has
caught up, and only those it did not deliver are removed then, as deletions; clearing them
at once had made the gateway mark a healthy lead unavailable and available again.
`ready` clears when the reader stops, `running` reports its state, and listeners can read
`departure_reason` to distinguish exit from host unavailability. Duplicate names or lead
roles produce no selected agent, since sorting attacker-chosen ids proves no authority.
The view is replaced as a whole on
each change, so agents on other threads read it without locks. The team lead's process and
the gateway start reading it in steps 7b and 7c, which replace the presence heartbeat.
A record the reader cannot verify yet for a reason that can pass (the writer's certificate
is not readable yet while hosts join, revocations not current, a record dated just ahead
of its clock) is kept and verified again at each check, since placements and an idle
agent's record are written only once (`event=team_agents_record_refused retrying=true`).
A host record that names another contract digest is authentic but its body is not read, so
the host's certificate epoch comes from the record's signer. The signed key still names
that signer and the record still expires within 30 seconds; neither check depends on the
other contract's body schema. Its agents stay in the view,
so control messages about the tasks they hold still reach them, marked with that digest
(`TeamAgent.other_contract`): they take no new work (`TeamAgent.takes_work`), the host is
logged once with both digests (`event=team_agents_host_other_contract`), and
`other_contract_hosts` lists such hosts for the Status page. A draining agent's own record
says it takes no work too.

**The requests an agent works for** (Web Chat's agent trail, 2026-11-20): an agent record
may also carry `requests`, the root task ids of the people's requests the agent's model
turns ran for now or since its previous record. Agents send no status messages any more,
so the record is where the gateway can learn it live; `AgentStatus.request_task_ids` is a
private attribute the gateway's team view sets from the record (`team_view.record_status`),
never a field a message can set or a dump can carry. Each turn decides once, when it starts
(`custom_agents.working_requests.turn_request_id`, kept on `TaskWork.request_task_id`):
only a task whose authority token the gateway issued for a person, with no schedule, counts,
and its `root_task_id` is the gateway's own request task, which delegated tasks carry
unchanged. A schedule-run identity or a task without an authority token is answered without
reading the store, and scheduled runs and system work report nothing. The signed
`context_id` was not used because for a new request it is a digest of the request's task,
text, replied message, conversation and files (`access_control.ownership.request_context_id`),
which the gateway does not keep.
Turn start and end report the agent's state (`turn_registry`, through the agent's own
`report_record_state`); a changed set rewrites the record within the 2-second rule but
does not move `since`, which says when the state began. Ids reported since the last
write are named once in the next record, so a turn shorter than the interval still
reaches one. Only ids the contract takes go in (`RecordId`, at most 16): an id it refused
would make the whole record unwritable and drop the agent from the team. The record names
no person; any host of the installation can read these opaque task ids, as it can the
task ids in work frames. This changed the contract digest, so every host of an
installation must run this build (the pre-release rule); the ua-rust hosts follow later.

**An agent process on another contract or partition handover drains**
(`custom_agents.agent_host`, `custom_agents.contract_drain`). When its host learns that the
process runs another contract than the installation (from the team services' host record,
which it follows from its join on, or from `protocol_mismatch`), or when a partition is
handed over to another host, it opens no new session and drains each affected agent on the
agent's own loop. Draining an agent stops protocol 1 pool pulling (`UA1_POOL_WORK_<team>`) and
new inbox task pulls (keeping `control~<agent>` open for stops, steers, and custody updates),
leaves shared queues, cancels unstarted pre-adoption gone-holder takeovers while letting any
in-flight `custody.decide` attempt settle and hand back cleanly so zero custody rows are
stranded, refuses new agent starts (`process_runs_another_message_contract`) and new
delegation actions, and skips schedule claims so the next team lead on the installation's
contract fires due schedules once. Running turns finish without interruption. Both pool
workers (launch-record workers) and non-lead startup workers with an attached protocol 1 work
bridge then wind down through `custom_agents.lease_loss_wind_down`: unstarted and queued
tasks are handed back via signed protocol 1 `task.handback` (carrying cause
`other_message_contract` or `partition_handover`, neither counted toward the lost-lease
interruption limit) so the requester redispatches them with `body.reassignment`; started
tasks waiting on a person, a subtask, or a timed wait due before
`agent.schedule_workers.lease_loss_wait_timeout_seconds` (30 minutes by default) finish here
until that deadline, while timed waits outlasting the deadline fail immediately. Pool workers
exit when done; startup workers stay attached (continuing to retry handback delivery if NATS
is briefly unavailable) until the host flushes its protocol 1 durable outboxes, closes their
sessions (`exited` / `handed_over`), and completes `finish_drain` or a partial give-up
renewal (dropping released partitions with NATS key rotation while re-checking the launcher's
expected-hosts list via `_renewal_refusal`). The TeamLead does not hand back edge-bound
person requests (the gateway never receives `task.handback`): it finishes already-admitted
person requests and timed waits before its process gives up its agents (`event=agent_host_drained`).
Startup counts as held work until recovery finishes, and `holds_work` also reports active
in-flight custody takeovers and running wind-downs. Admission reads the leaf module
`contract_drain_state`; drain execution can depend on turn and control handlers without
creating an import cycle.

**Agents asking each other** (step 7b, `custom_agents.agent_host`,
`custom_agents.live_controls`, `custom_agents.team_directory`): each agent process reads
the team's live agents once, as a supervised step of its host, and keeps every agent's
in-memory directory (`known_agents`, the name-to-id map the model and messages use) in step
with it on the agent's own loop. Each update replaces the directory with the whole view, as
a plain callback in the order the views were read, so an older update can never put back an
agent that left or remove one that came back. An entry says only what the records say: id,
type, name, lead or not, paused, busy, and whether it accepts work; its `last_seen_at` is
when this directory took the entry as it stands, not a time the other agent wrote. A name
two live agents share names neither of them until one leaves (logged with both ids), so a
second agent cannot take over a name. An agent whose host runs another contract stays in the
directory, so the requests below about the tasks it holds still reach it, but its entry says
it accepts no work and delegation passes it over.

*Leaving for good.* The reader (`custom_transport.protocol1.team_agents`) says an agent left
for good when its record said it was exiting, or when its session was closed: the team
services re-sign a session with its end when its host closes it, as the agent exits or as
the host's next start cleans up after a crash. That evidence often arrives after the agent
already left the view (a reader that reconnects sees only the record's deletion, because the
bucket keeps one value per key; the placement's deletion can be read before the exiting
record), so the reader keeps a departed agent's last entry for ten minutes and tells its
listeners once more, once, when the evidence comes. Only the team services' signed session
or the agent's own last host count, so another host cannot fake an exit. One run of an agent
can hold several sessions (a refused renewal, a missing placement or a lost open reply opens
another, and the earlier one runs out seven days later), so only the agent's newest known
session counts, and, for an agent the reader did not see leave, only while no placement of
the agent is held and its held record does not name a session the reader lacks. Then every
agent that delegated work to it by name (not only the lead) fails, at once, each subtask that
still waits in the departed agent's own mailbox and that nobody took: the requester's
delegated-task record shows no worker took it, and its message can still be withdrawn from
the work stream. Only that subtask fails, as with the watchdog's timeout, a handback or a
worker loss: the parent task and its other subtasks go on, and the parent's turn resumes to
decide again. Subtasks of different requests are failed side by side, those of one request one
after another. A subtask a worker took is left alone: a restarted agent takes it over from
saved state and reports it again, and a handed-back one goes to another worker. An agent
whose host only stopped reporting is not given up for; the subtask watchdog handles work that
never comes back.

A fresh reader also recognises agents that exited while its process was down, using the
retained signed closed sessions without needing the old agent record or placement. It records
those it finds at its first reading without telling anyone and logs one count
(`event=team_agents_unseen_exits`): a process start can find weeks of them, and its agents
have not restored their saved work yet. Instead each agent, once it has restored its saved
work at the end of its start (`agent_host.report_restored_work`), waits until its process has
read the view, reads its waiting subtasks once and fails those sent by name to an agent that
is not live and left for good, the same way (`team_directory.check_departed_targets`). So a
restarted requester fails what its departed workers never took, whichever comes first, and a
start costs one read per restored agent. Exits found later, also after the reader's run
restarts, are told as usual. The reader drops what it kept about a departure once the
agent's last session record is deleted (about 37 days after a closed session ended). Beyond
that the watchdog still decides overdue work. A handback records its worker in the delegated
task's holder history even if the worker's claim never arrived: its new message belongs to
the type queue and must never be withdrawn as an abandoned by-name task.

Agents ask each other on `ctl.agent.<agent>`, signed with the asking agent's session, through
`custom_agents.agent_requests` (`ask_agent`, `ask_each`, `announce`, `team_view`, which hold
this process's host apart from the host's own module so the import graph stays free of
loops). `cannot_ask` says when this process cannot ask yet (not joined, the agent's session
not open, the view not read) and whether that clears by itself; callers that judge other
agents by their answers then wait instead of counting everyone as silent. `ask_each` asks
several agents at once under one deadline and keeps each answer or error apart.
- Delegation by type reads the directory and sends nothing. By name, the requester waits up
  to ten seconds for a just-started worker to take work in the view (a started worker took
  3.6 s in the live tests), and the team lead also asks it for its basic status: one that
  does not answer, is exiting or takes no work is refused at once. When it is the lead that
  cannot ask yet (its own session is not open after a restart, or its process drains), it
  waits within the same ten seconds while that clears by itself; otherwise the delegation is
  refused with the lead's own reason (`requester_cannot_ask`), and the worker is not judged.
  Other agents skip that ask; the contract lets only the lead's host, the team services and
  the gateway send it.
  The maintenance worker check accepts a started launch: the occurrence waits in the type's
  queue.
- The team lead's pause, resume and exit tool sends `agent.pause`, `agent.resume` and
  `agent.exit`. A receiver obeys them only from the team lead's session, or from the team
  services for pause and resume, and never from its own session: stopping the lead's agent
  would end the manager process without the approval a restart needs. Anything else is
  answered `not_allowed` and logged. The tool refuses to send them to the agent using it.
  The legacy unsigned `ControlInstruction` path was removed in phase 3 step 10; pause,
  resume, exit, and task stops travel exclusively as signed protocol 1 frames verified under
  operator-mode per-host credentials. Nor can the lead start
  another TeamArchitect (`manager_launch_forbidden`, for every kind of start): on the lead's
  host its session would carry the lead role, and it could pause or stop the real lead.
  The team services enforce this too: only one unended lead session per team, read from
  signed retained records under the session mutation lock, including after a service
  restart. Reopening the same lead ends its previous sessions before signing a replacement.
  A restarting lead host closes its earlier sessions before asking for its new lead's session;
  an unavailable host alone never authorizes a second lead. Nor does a stored session record
  that does not verify: a lead's open is answered `runtime_error` naming the first such key
  and how many more, within the reply's 500 characters, and the team services log each key
  (`event=lead_session_record_unreadable`) until it verifies or an operator deletes it
  (user docs, Docker, "Message host trust"); other agents still open.
  It waits the request's whole lifetime (30 s), says nothing changed only when nothing can
  have run, and says the outcome is unknown after a lost reply, `handler_failed` or an
  unreadable answer.
- The live status tool sends `agent.status` to all its targets at once, within ten seconds.
  A basic answer, which any allowed sender gets, has the agent's state, queue, context and
  budget measurements, skills and findings; a full one adds its diagnostics and goes only to
  the team lead, checked against the sender's session. Tools are left out: the contract
  names them by catalog ids, which the agent's tool list does not carry.
- The subtask watchdog sends `task.probe` to the holder, or to every live worker of the
  task's type, and only a worker that knows the task counts. One target's error counts as no
  answer from it and never ends the probe or the scheduler pass. Any agent may delegate, so
  worker hosts may send `task.probe` too, and every topology lets a task's requester ask its
  holder (`requester_kinds` in `team-topologies.yaml`, plan decision 70). Receivers enforce
  that rule: only the signed lead session, the team services without an agent session,
  or the current holder of the parent task may probe. Parent ownership comes from durable
  task custody, not the agent id recorded when work was delegated, so a recovered requester
  keeps access while its previous identity and unrelated workers receive `wrong_sender`.
  No task state is included in that refusal. When this process
  cannot ask yet for a reason that clears, the watchdog waits, up to one more timeout past a
  subtask's deadline, rather than fail work that still runs.
- The managed skill hint is the `skills.changed` team event, which every agent process
  receives once and hands to every agent it runs.

Agents no longer subscribe to presence, the broadcast subject, or `.operational` (removed in
Step 8, plan decision 68), and the team lead no longer writes other agents' rows in `agent_states`.
Restart approvals name other agents' running work by task: the team lead asks each live
agent for its full status while it captures an `all` restart's state, and shows an agent
that does not answer, or that a host runs without a session, as unknown work (see the restart
approvals under "Authorization and credentials").

**The end of presence and fan-out** (step 7d): agents no longer publish presence. Each
agent refreshes its own `agent_states` row and checks its skill catalog every 20 seconds
(`UniversalAgent._self_refresh_loop`, `custom_agents.liveness_observation.SELF_REFRESH_SECONDS`):
the row is the heartbeat the liveness rules read, and the check picks up a missed
`skills.changed`. The presence stream, the broadcast subject, `TeamComms.broadcast_message`,
the publish options for them and the JetStream push listener that only presence used are
removed, so nothing on JetStream is pushed. Startup reconciles current streams only and
never inspects or deletes the retired `<PREFIX>_PRESENCE` stream, which keeps obsolete
stream access out of the per-host operator-mode runtime permissions. Nothing reads or writes the
stream, so an upgraded installation may keep it; an operator with an administrator login
on an external NATS server may remove it, and its old consumer, when convenient.
`transport.presence_max_age_seconds` is retired
through versioned upgrade steps, so the running code reads only the current format: the
instance configuration's step 12 -> 13 and `config.yaml`'s step 10 -> 11 remove it
(`runtime_settings.transport.drop_retired_presence_setting`, with the usual backup of the
old file), a current file that still names it is refused by name like other removed
settings, and the team transfer's settings section (version 10) drops it from older
exports, main's version 9 included (`RETIRED_PRESENCE_SETTING`, the one name for the
path). The settings export reads the file
through the upgrade steps (`read_upgraded_instance_config`), so an export taken after the
code upgrade but before the launcher rewrote the file carries only what this version reads.
The same rule now removes the ignored `agent.max_concurrent_top_level_tasks` setting:
instance configuration 13 -> 14 and `config.yaml` 11 -> 12 drop it before validation or
export, current-format files refuse it by name, and settings section version 11 removes it
from older transfers (`RETIRED_CONCURRENCY_SETTING`). Worker pools control concurrency; the
obsolete value had no effect. Instance configuration 14 -> 15 writes the protocol 1
partition count (`transport.queues.partitions`) into a file that holds none
(`runtime_settings.transport.store_partition_count`): the count is fixed when an
installation is created, and the launcher's upgrade writes the upgraded settings as they
are rather than saving them through the settings model, so without this step an upgraded
instance would follow the code's default and a release with another default would stop
its start. The same step, `config.yaml` 12 -> 13 and the team transfer's settings
conversion from versions before 12 write a saved `transport.replicas` as the whole number
earlier releases read (`runtime_settings.transport.upgraded_replicas`): they read the
setting as a pydantic `int`, which also takes `"3"`, `1.0` and `true`, and made every
stream with `int(replicas or 1)` copies, so 0 meant one. The settings now accept only a
whole number from 1 to 5, so that every stream the installation authority makes has the
count they name; a value earlier releases refused, or one outside 1 to 5, is left for
validation to refuse by name.

The watchdog, delegated-work progress notes and check-back timers find records by parents
in the recovered task tree, rather than by the requester's earlier agent id. The check-back
pass reads those waits once, but each wake runs its request's turn before the next, so it
clears a time only if the time is still due when the pass reaches that request
(`DelegatedTaskRepository.take_due_check_back`); a later time the request's own turn set
meanwhile is kept. The read and the clear run under the store's write lock on both
backends, so a time set by another runtime after the read is kept too, and of two passes
taking the same due time only one wakes the request. The watchdog prefers current task custody over an older worker claim. During a mixed-contract upgrade,
the gateway tracks retained waiting replies separately for each draining lead, and every
unavailable transition except a refused join leaves them out
(`GatewayManagerTransition.kept_replies`), so a lead that leaves, whether it drained or left
normally, fails only its own replies. A refused join fails every waiting reply while a lead
is routed, because the gateway can then hear no lead at all.
The legacy `.operational` subject and all agent `.operational` subscriptions are deleted
(Step 8, plan decision 68). The gateway's task progress, parent-task probe, and thread
guidance (including live Strands interrupt answers) now travel exclusively as signed protocol 1
`svc.team` commands (`tasks.progress`, `tasks.probe`, `tasks.steer`) handled by
`team_services` (`team_services.tasks`, `team_services.person_steering`); clarifying-question
answers travel over `task.answer`, while `tasks.probe` checks whether the question's parent
task is still open. For `tasks.steer`, `team_services` (`team_services.person_steering`) authorizes the person,
checks mid-turn steering and `UA1_BLOBS` attachment ownership, durably persists a
`team_services_steering_sessions` row before replying `accepted`, and enforces intent-driven
steering (Phase 4 Step 5, 11A.4, A6): instead of blindly auto-forwarding raw person text from
the lead to every worker (the 0.9.5 `_forward_proactive_guidance_to_pending_subtasks` bypass
is deleted), `team_services` sends signed `task.steer(action.type="hold")` frames to reachable
active subtask holders (unless a subtask has the standing `forward_steering_to_holders` rule,
which forwards directly as `person_as_is`), marks offline/cut-off holders unreachable,
collects worker `task.account` (`immediate` and `safe_point`) reports during
`steering_account_wait_seconds` (15s default), and then wakes the lead with a priority
steering turn. The lead reviews the code-built fenced context, optionally updates the shared
request intent via `set_intent` (`intent.set`), and decides per held subtask via
`decide_steering` (`steering.decide`: tailored `guidance`, `person_as_is`, `release`, `stop`,
or one `extend_hold` per session). If the hold expires (`steering_hold_seconds`, 300s default)
before the lead decides, `team_services` delivers `task.steer(guidance, source="person_after_timeout")`
to still-held workers, emits `ledger.fact(hold_timed_out)` to the lead, and reports `timed_out`
in `tasks.progress.reply.steering`. The skill hint is no longer a message type.

Agents now find each other only through the records, which only an agent holding a session
has, so a run with several agents needs the launcher (`docker/launch_headless.py`, which
the container and the desktop app use). Tests and `scripts/launch_agent_type.py` start an
agent without `--host-runtime`, so without a host and a session: it still works through its
queues, but other agents, the gateway (its Team and Status pages) and restart approvals do
not see it, and it can neither ask nor be asked anything.

**The gateway follows its team** (step 7c, `assistant_gateway.team_view`): the gateway's
host reads the team's live agents once it has joined (the same reader the agents use), and
the gateway acts on that view in four places.

- *The route to the team lead.* One `TeamLeadFollower` compares the manager client's route
  with the records and is its only writer while the gateway runs; comparing state instead
  of following events means a change it missed, records read late, a clock that steps back
  or a failed attempt cannot leave a dead or wrong route, since the next check repairs it.
  At start, before the transitions start and before the chat apps set their hooks and
  notices, it waits up to 15 seconds for a lead in the records (not only for the records):
  at a normal team start the gateway reads them before the lead has written its own, and
  deciding then had marked the lead unavailable and available again (Telegram paused and
  resumed, a false Status notice). A lead found then is routed to directly, also in place
  of the route the previous run saved; read records without a lead clear a saved route with
  one unavailable transition; records not read yet keep it (chats may still reach a live
  lead), and it is checked as soon as they are read. Afterwards it checks on every change
  and every 5 seconds, and a differing route goes through the usual transitions (the
  current lead unavailable, so replies waiting on a dead route are failed, then the new one
  available). Read records that name the lead chats already go to confirm it once per
  stretch of read records (`confirm_lead`, no transition), so the setup results kept for
  the team lead are sent even when the lead did not change; the start decision is never
  confirmed, because the transitions start after it, so the first regular check confirms
  it. Among several lead records it keeps the current lead while it is live, and
  otherwise takes the one whose record changed last (a crashed run's lead has not changed
  since the crash); it never flips between them (`event=gateway_multiple_leads`). A lead
  whose process runs another contract takes no new chats but finishes the tasks it holds,
  so the replies people wait for are kept as that lead's, and failed only if that lead then
  leaves; a later lead that leaves fails only the replies that were waiting for it. A join
  the installation refused for good clears the route whenever it comes. The lead saying it
  leaves makes it unavailable at once; a lead whose host stopped reporting is unavailable
  at most 35 seconds after the host's last liveness write (its record's 30 seconds plus the
  reader's 5-second check), about the 30 seconds after which the presence heartbeat counted
  it gone. The manager client keeps no clock: the presence-era ordering by report times is
  gone with the presence.
- *The Team page.* Members are built from the records each time a page reads them, so a
  change shows at once and a member is listed while its records say it is live, whether or
  not it answers anything; one that left is shown as exiting for a minute, and the reader's
  own stop or restart is no departure. Labels: Available, Busy, Paused, Not accepting work
  (a member whose record takes no new work, such as one on another contract, unless it is
  busy with work it holds) and Exiting. A blank display name shows as `Agent_<id>`, and one
  member that does not fit the page is logged and left out instead of breaking everyone's
  list.
- *Details on demand* (decision 69). Skills, an agent's own Status page findings and
  whether a busy agent could start more are not in the records; the gateway asks for them
  with `agent.status` (basic) when the Team tab is opened or refreshed and when the Status
  page is checked, at most once in 10 seconds, one round at a time, at most 16 asks at
  once, never of agents on another contract. Answers stay with their member while it is
  shown; an answered capacity counts only while the member's record is the one it was asked
  under, so an agent that finished is not still Busy.
- *The Status page.* The view gives the gateway's own judgement of the team: whether a lead
  record is live (any counts: answers play no part), what the hosts' records list, and
  whether the gateway can see the team at all (a refused join, saying why and what to do,
  or records not read for longer than the start's wait). An agent whose session was refused
  has no record and no address, so it cannot report findings; the hosts' records list it
  instead (`host_findings`): one problem per process and reason, naming the agents
  (`<agent type>-<agent id>`), saying why in plain words (the worker limit reached, a type
  the process may not run, a type name no certificate can carry, ...) and what to do. It
  goes once the session opens or the agent stops; starting up, before the first answer, is
  no finding. A host whose record names another contract digest than the gateway's gets one
  problem naming both digests and saying to install one release everywhere and restart the
  whole team. The agents' own findings come last, with the source their record names, and
  the page waits for them at most about one ask, so an agent cannot hide or stand in for a
  gateway finding and one that does not answer does not hold the page. A gateway without a
  message host (command-line runs, or a service on an instance the launcher never prepared)
  has no records: it keeps its saved route, does not judge the team on its Status page, and
  says so once (`event=gateway_team_view_unavailable`).

Each part of the view (the reader, the details) and the follower run supervised: one that
fails or ends early is logged and started again after 5 seconds, doubling to 5 minutes,
and stopping the gateway never waits for the records to be read. Before this the gateway
asked for the lead on the operational subject at start ("discovery"), followed presence,
and polled the lead's consumer and heartbeat every 5 seconds; all three are removed, with
the transport adapter's consumer probe. Agent status messages that still arrive on the
gateway's routes are ignored, never shown.

**Stored outcomes** (`storage.operation_outcomes`, table `protocol1_operation_outcomes`
in the manager database): a change command is carried out once however often it is
retried. The store that makes the change checks for a stored reply under its write
lock, before changing anything, and stores the reply under the team and the command's
retry key (the frame's idempotency key) in the same transaction as the change
(`CommandOutcome`, passed to the memory, knowledge and conversation stores' writes). A repeat is looked
up first, so it gets its stored reply even if its body would no longer pass the checks;
the knowledge and topic commands look again after a failure (`storage.command_outcomes`), which
finds a change whose commit's acknowledgement was lost. Every final
refusal is stored too, in a transaction of its own (a refused person, refused access, a
wrong command, a change the store refused), except outcomes that ask for a retry
(`runtime_error`, `record_busy` and others); a refusal that cannot be stored is answered
`runtime_error` instead, so the command is decided again rather than answered
differently later. Each reply records the person the command acted for: the retry key
comes from the sender's request id alone, so another person's command under a reused id
is refused and never shown that reply, and removing a person deletes the replies of
their commands with their task records (`storage.person_departure_repository`), since a
reply can quote their memory. Replies are kept seven days, the longest life of an
authority token, and deleted when a new one is stored and by the team services' upkeep;
a repeated key with another body gets the stored reply, and both body digests are
logged. A reply that shows the result as readers see it after the commit (a knowledge
page with its links in and notes) cannot be built in the change's transaction, so the
change stores a receipt instead (a stored reply whose only key is `receipt`): what it
changed, by id, and the review kinds the person confirmed, never page text. The reply is
built from the receipt after the commit, on the first try and every retry alike; a retry
gets the same outcome for the same records, shown as they are then. When the reply
cannot be built, the change is already made, so the request is answered
`handler_failed` (result unknown), never as refused
(`storage.command_outcomes.AnswerUnknown`). The table is created when a store that uses it opens, so an older database gets
it at its first start on this version.

**People's commands from the gateway** (`assistant_gateway.application.team_commands`):
the gateway reads the person's reference from the access store, after writing the
team's copy of the person when it differs from its own records (a failed copy write is
otherwise retried only at the person's next change or the gateway's next start, so a
demoted administrator could still change team memory, and a person added meanwhile
could not act at all); when that write fails, the command is not sent and the person is
told why (`PeopleDirectorySync.person_ref`). It gives each command a
fresh `request_id` (a UUIDv7, the contract's "Fresh ids"), and sends it through its host
(`assistant_gateway.team_services_client`); it no longer checks memory access itself,
since the team services decide. When no answer comes in time, it sends the same command
once more under the same request id, so a slow change is answered from its stored reply
and never carried out twice; after that the person is told the change may still be made.
Refusals, unavailable team services and gateway errors reach people as plain sentences,
and a body the contract would refuse (an empty or over-long fact, a replace that changes
nothing, too many tags) is refused before it is sent. For memory,
`assistant_gateway.pinned_memory_commands.RuntimePinnedMemoryCodec` keeps the chat
grammar and rendering: times a person writes are read in their own time zone before
sending (the contract carries UTC times), `never` clears an expiry, a list asks for at
most 100 facts, and the typed reply becomes the view the Settings page and the chat
renderer use. For schedules (`assistant_gateway.application.schedule_management`), the
Schedules page sends the version it listed; a chat or CLI command names only the schedule,
so the gateway lists the person's schedules first and acts on the version it finds. A
typed pause time uses the person's time zone unless it includes an offset; a daylight
saving gap or ambiguous time requires an explicit offset. Invalid input and service
failures are shown as explanations, never an empty list or a generic missing schedule.
A gateway started without the launcher runs no host, so its memory and schedule commands say
the team services cannot be reached.

They also look after their own records every half hour (`SessionService.maintain`): after
they renew, they write each placement an earlier certificate of theirs signed again under
the current one, the same placement (body and `placed_at` unchanged) under the next
sequence, since a reader that forgot the old certificate refuses what it signed (contract
"State reports outlive certificates"); and they delete from `UA1_CERTS` the sessions
receivers have forgotten (`custom_messages.wire.trust.kept_for`). Signing a placement again
gives it a new revision, which is why a session's placement is recognised by its host and
`placed_at`, not by the revision it names.

**The gateway as a host** (`assistant_gateway.message_host.GatewayMessageHost`): the
launcher lists the gateway (host `gateway`, role `gateway`) beside the team services, and
the gateway service joins in the background when its NATS runtime connects, so nothing
else in the gateway waits for the authority. Only the gateway service runs this host
(`NatsGatewayManagerRuntime.for_gateway_service`): command-line runs (`ask`, `chat`,
`cron`, `heartbeat`) open a gateway of their own, and a second process joining as host
`gateway` would load the gateway's key and mark the running gateway's host record
`drained` when it ended, so they run none. The gateway sends a person's operation to the
team services with a command token
(`custom_transport.protocol1.authority_tokens.command_token`): signed with the gateway's
own key, bound to that one command (the body field the contract names for the kind,
`request_id` for most), lasting at most five minutes, and naming the person only by their
**person reference** (`TeamPersonV1.person_ref`, `p-` and 22 random URL-safe characters,
plan decision 64); anything else is refused before it is signed. People's canonical ids
can be names or chat handles, so they never travel in frames. The reference is stored
with the person in the access store's people table (`access_people.person_ref`, unique
per team), and created for existing people when an older store is opened. The store
keeps the reference it holds whenever the people copy is written again, checked inside
its write transaction, and a full copy drops only people it found in the store before it
read the gateway's records, so a writer that read the copy before another stored someone
(the running gateway and a command-line run both copy people) neither drops them nor
gives them a second reference.
`AccessRepository.team_person_by_ref` turns a reference back into the person, whatever
their standing: a receiver checks that the person is active and holds the roles the
operation needs before it acts for them. The team transfer does not carry the people
copy, so a moved team's people get new references; nothing outside the instance keeps
them. After this upgrade an instance cannot go back to 0.9 in place: 0.9 refuses people
records that carry a reference. A gateway service on an instance whose launcher never
prepared the message hosts has no bootstrap bundle, so it runs no host and logs
`event=gateway_host_not_prepared`; one started by hand on an instance the launcher
prepared joins like any other. Answers to the join that cannot change while the process
runs (`denied`: the launcher listed another key, team or connection; `protocol_mismatch`)
end the joining, and a person's command then says why; a join that waits for approval or
an authority that does not answer is asked again every 10 seconds. Stopping cancels a
join still under way (it can wait two minutes for the authority), and a joined host
writes its last record (`drained`) before the gateway closes its connection.

**Starting and restarting the authority and the team services** (`docker.message_hosts.MessageServices`).
The launcher starts the team lead, the startup agents and the gateway only once the team
services serve. Once they hold the lock, answer at `svc.team` and have written their host
record, they write `runtime/team-services-serving.json` naming their process
(`team_services.serving`); the
launcher removes that file before it starts them and waits until it names the process it
started. A cleanly stopped instance releases the lock, so the next one serves at once.
After an unclean stop the new instance waits until the stopped one's lease runs out (up to
38 seconds), and the launcher waits with it, for at most 98 seconds, saying every 10
seconds what it waits for (`message_service_waiting`); then the launch is refused. A
process that is not ready in time, or whose wait ends any other way, is stopped, so nothing
a failed start began keeps running, and a stop signal during the wait (`docker stop`,
Ctrl+C) stops what started, the team services releasing their lock, and ends the launch
cleanly (`message_services_start_stopped`). A
restart of everything (the configuration editor's, or an approved `all` restart) stops the
other processes, then the team services and the authority. It then writes
`expected-hosts.json` again from the saved configuration, and starts the authority, the
team services and the rest in that order, each once the one before is ready, with each
process's copies of saved settings recomputed (`docker.settings_environment`). So the
authority approves what the saved settings allow now, and the team services read their
settings again. If either cannot start again, the runtime stops.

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
verified authority token. `storage.access_workflow_repository` persists
plans with versions and events, enforcing at most one open workflow
(`phase NOT IN ('complete','cancelled')`) per `(team_id, owner_id, source_task_id)`
through partial unique index `access_workflow_v2_one_open_per_task` (upgraded in
place from earlier releases' unconditional table-level unique constraint). The
gateway's workflow page
(`assistant_gateway.access_workflows_page`) reads each request's current status
from the access store and decides through the access Inbox. A denied request
closes its step, and a new request that only that step covers is refused.
When a task waiting on a request moves to another agent, two production paths
apply on `release/0.10`:
- **Takeover after restart or lost lease (`RuntimeCustodyLost` / `custody.decide`
  takeover producing `adopted_elsewhere`):** the predecessor's adopted requests
  are not withdrawn. When `awaiting_custody` first clears on `custody.confirmed`
  (`TaskManager.add_task_custody_confirmed_callback`), the adopting holder
  rebinds its `ACCESS_REQUEST_BLOCKER` and `SETUP_RUN_BLOCKER` (waiting
  `PIECE_ACCESS`) request ids to itself through
  `custom_agents.access_runtime.rebind_waiting_task_requests` (scoped to
  `task_id`, moving unapplied non-`WITHDRAWN` rows with payload CAS so a change
  approved or denied while the lead restarted stays bound to the new holder for
  `apply_change`, while periodic recovery also rebinds and checks fail-closed
  `holds_task_custody`). When a verified current holder
  (`authoritatively_holds_custody`) confirms custody with no adopted blocker
  for a predecessor's waiting request — and again on each periodic
  `access_request_runtime.resume_decided_access_waits` pass via
  `withdraw_predecessor_waiting_requests_for_task` — it withdraws stale
  predecessor waiting requests on that task with
  `CUSTODY_MOVE_WITHDRAWAL_REASON` (guarded per target on
  `expected_requester_agent_id`), so a dead or unresponsive old holder (even
  one that submits a request mid-turn after confirmation before dying) cannot
  strand an Inbox card. If the adopted task is already in a terminal state when
  `awaiting_custody` clears on confirmation, `_on_custody_confirmed_task_requests`
  skips rebinding and withdraws any remaining waiting requests with the
  task-ended wording (`The task ended (<state>) first.`) so workflow steps keep
  blocking as withdrawn instead of leaving a waiting card on an archived task.
- **Explicit reassignment (`custody.moved` with reason `reassigned`, emitted by
  `team_services.custody_operations.CustodyOperations` on a gateway
  `custody.decide` `reassign` command; no gateway caller sends `reassign` yet
  on `release/0.10`, though team-services, agent release, and workflow handling
  are wired end-to-end):** the departing holder withdraws only its own waiting
  requests with `CUSTODY_MOVE_WITHDRAWAL_REASON`
  (`custom_agents.access_runtime._clean_up_released_task`, guarded with
  `expected_requester_agent_id=agent.id`, as `_clean_up_ended_task` also does).
  Unrelated release reasons (`cancelled`, `withdrawn`, or a missing reason,
  which logs `event=task_release_missing_reason`) withdraw as task-ended
  instead; `CUSTODY_MOVE_WITHDRAWAL_REASON` uses wording distinct from earlier
  releases' generic release note so pre-upgrade stopped-task rows stay blocking.
  When a task-moved withdrawal completes after a replacement was already
  approved, `complete_open_access_steps_for_task` retries settled
  `set_up_tools` access steps.
- **Task archive and finished-task recovery (`TaskManagerTerminalizationMixin._save_completed_task`
  -> `add_task_archive_callback` -> `custom_agents.access_runtime._clean_up_archived_task`,
  paired with `withdraw_requests_of_finished_tasks` on team lead startup and
  isolated periodic `access_request_runtime.resume_decided_access_waits` passes):** after a
  task commits to `completed_tasks`, `_clean_up_archived_task` reads
  `store.waiting_for_task_id` and `ToolSetupRunRepository.for_task` first
  (skipping custody queries when nothing is waiting), then classifies both own
  and foreign waits through the shared fail-closed helper
  `custom_agents.task_custody.archived_task_request_cleanup_mode`: when
  `stop_requested` is true or custody state is in `TERMINAL_CUSTODY_STATES`,
  every waiting request is withdrawn with task-ended wording
  (`The task ended (<status>) first.`) guarded per request by
  `expected_requester_agent_id` and waiting `ToolSetupRunV1` rows are stopped
  (`status=RUN_STOPPED, stop_reason=TASK_ENDED_STOP_REASON`); when custody is
  `STATE_CLAIMED` by the archiving agent without `stop_requested`, own waits
  get task-ended wording while a predecessor's leftover waits get non-blocking
  `CUSTODY_MOVE_WITHDRAWAL_REASON` (so parent workflow steps are not poisoned)
  and waiting setup runs are stopped; local non-Protocol-1 tasks (no custody
  row) clean up only the archiving agent's own waits; live foreign holders,
  unclaimed open custody without `stop_requested`, missing custody rows for
  foreign waits, and store errors fail closed for both own and foreign waits.
  If a crash, transient store error, or dead-holder custody closure without an
  archive row (`close_dead_holder_stop_requested`) leaves waits behind,
  `withdraw_requests_of_finished_tasks` catches and withdraws waiting requests
  and stops `RUN_WAITING` setup runs using the exact same
  `archived_task_request_cleanup_mode` rule for archived tasks plus direct
  task-ended cleanup for unarchived tasks in `TERMINAL_CUSTODY_STATES` (logging
  `event=task_request_outlived_task` / `event=tool_setup_run_outlived_task` on
  recovery and logging `event=finished_task_request_no_custody_row` once per
  un-cleanable request id across periodic passes). Both startup and periodic
  recovery still stop outlived waiting setup runs when authorization is off
  (`withdraw_requests_of_finished_tasks(None, archive, team_id=...)`), and
  `custom_agents.tool_setup_run_runtime` shares `storage.tool_setup_run_repository.run_repository_for_agent`
  and handles `ToolSetupRunConflict` from concurrent archive/recovery `stop_waiting`
  writes cleanly without raising spurious errors.
In `custom_agents.access_workflows`, an owned custody-move withdrawal reads as
`OUTCOME_TASK_MOVED` and does not block its step: the new holder's replacement
request links onto the same open step and is the only live request, approving
it unblocks the step (trusted code completes `set_up_tools` access steps; for
other steps the agent reports completion once the work or `apply_change`
finishes), denying it closes the step, and a step cannot complete while any
moved request lacks a later 1-for-1 approved access replacement (or applied
change replacement). While any moved request on a step has no later live or
successful replacement for its target and level, the step reports
`task_moved_to_another_agent` (and the Inbox, chat buttons, and workflow page
show distinct moved-task copy without altering task-ended or person-withdrawn
copy). Unrelated withdrawals remain `OUTCOME_WITHDRAWN` and keep blocking the
step.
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

## Unified work ledger, short labels, and lead request controls (Phase 4 Step 3)

Each agent maintains a unified, persistent per-agent **work ledger** (`custom_agents.work_ledger`,
SQLite `synchronous=FULL` and PostgreSQL-compatible tables in `storage.work_ledger_sql` inside the
agent's `RuntimeStateStore`) alongside its task snapshots. Every tracked task (`T<n>`) and its scoped subtasks (`S<n>`), questions (`Q<n>`),
attachments (`A<n>`), and reports (`R<n>`) receive monotonic, crash-safe short labels whose
counters persist transactionally with task state and survive restarts and handbacks:

- **Handback snapshots:** When a worker sends `task.handback`, `AgentProtocol1WorkBridge.send_task_handback`
  exports a schema-valid `common.$defs.ledger_snapshot` (active delegations, questions,
  assumptions, held actions, and monotonic label counters) directly into `task.handback.ledger`.
  The adopting holder restores that snapshot via `WorkLedger.restore_ledger_snapshot` and continues
  numbering without collisions.
- **Registry-driven ledger effects and `ledger.fact`:** `custom_agents.work_ledger_effects` maps
  every wire message kind in `KINDS` to a deterministic effect (`WorkLedgerChanges`), ensuring
  inbound and outbound frames keep labels, waits, and recent events aligned with runtime state.
  `storage.ledger_facts` (`TeamLedgerFactPublisher`) commits durable signed `ledger.fact`
  frames atomically with custody and access-withdrawal transactions on `work.control.<agent>`.
  Receiving agents apply `ledger.fact` atomically with replay admission via
  `Protocol1ControlCoordinator.handle_ledger_fact` without waking the model (`wakes_model: never`).
- **`question.closed`:** `AgentProtocol1WorkBridge.send_question_closed` and
  `_handle_question_closed` support all six contract closure reasons (`answered_elsewhere`,
  `case_closed`, `expired`, `replaced`, `request_ended`, `withdrawn_by_guidance`), closing the
  open `Q<n>` label and `question:<qid>` wait and waking the waiting asker (`wakes_model: always`)
  with a fenced, line-quoted summary.
- **Every-turn `Your Work:` digest, `inspect_work_ledger`, and short-label intent resolution:**
  `DefaultContextEngine` injects a bounded `Your Work:` digest (`custom_agents.work_ledger_digest`)
  on every model turn (tasks, worker questions with full fenced text, steering/`question.closed`,
  and resumed turns), filtered to the active verified person and task scope in SQL
  (`query_scoped_ledger_events_on_conn`). The digest cursor advances only after the model call
  succeeds, keyed by a per-assembly `assembly_token` so retried or cancelled turns never lose
  unseen events. `inspect_work_ledger` (`custom_tools.providers.work_ledger`, catalog entry
  `fn:work_ledger` at level `read`) lets an agent page through full task, label, wait, and event
  detail on demand. `custom_agents.label_intent` resolves short labels (`S<n>`, `Q<n>`, `A<n>`,
  `T<n>`) back to raw runtime IDs across `cancel_delegated_task`, `control_task_queue`,
  `inspect_user_attachment`, `load_local_media_for_model_context`,
  `DelegateTaskAction.attachment_ids`, and `TaskQuery` responses while rejecting raw transport
  subjects and routing bad labels straight into model recovery with the current valid labels.
- **Lead request and access controls on `svc.team`:** `team_services.tasks.TaskOperations`
  handles `requests.pause`, `requests.resume`, and `access.withdraw` for lead hosts presenting a
  verified `root_task` authority token matching the target request (`not_own_request` on any
  mismatch, idempotent by `request_id` via `CommandOnce`). Pausing and resuming update
  `team_services_task_custody.request_paused` and transition `UA1_TEAM_VIEW_<team>`
  `request.state` between `open` and `paused`. `access.withdraw` marks the waiting access request
  `WITHDRAWN` and delivers signed `access.decision(state='withdrawn', by='lead')` to the current
  holder (or persists a pending withdrawal in `team_services_pending_access_withdrawals` to commit
  atomically when a handed-back or queued task is next claimed) plus `ledger.fact(access_decided)`
  to the lead. Lead-side callers live in `custom_agents.lead_request_controls`;
  `pause_own_request` and `resume_own_request` are called from `control_task_queue`, and
  `custom_agents.lead_request_controls.withdraw_request_access` is exposed to TeamLead via the
  `custom_tools.providers.access.withdraw_access_request` tool (`fn:access`, wired end-to-end
  in Phase 4 Step 4).

## Worker mediation, pass-by-reference content, wire access requests, and fixed-message schedules (Phase 4 Step 4)

Phase 4 Step 4 completes the strict lead-mediated worker boundary, eliminates unnecessary model
copy/relay turns, moves agent access requests and gateway review cards onto signed protocol 1
frames, and adds zero-turn fixed-message reminders:

- **Strict worker-to-lead boundary (delegated `notify_user` removal):**
  `custom_agents.tool_presentation` and `custom_agents.tool_sync` withhold `notify_user` from
  delegated-worker tool sets (never advertised via `available_tools`), and
  `custom_tools.providers.communication.notify_user` refuses the call at runtime if a delegated
  worker invokes it. Workers communicate only with their delegating TeamLead through
  typed `task.report` (`lessons`, `worker_result`, `record_changed`, `notice`), `task.progress`,
  `task.question` (with structured `purpose`: `input`, `setup`, `scope`, `budget`,
  `coordination`, `help`, `outside_help`, `runtime_pause`, `recovery_checkpoint`), and
  `task.result` (carrying `UA1_BLOBS`-backed `artifacts`).
- **Lead worker mediation, 1-turn question relay, and coordination waits (`custom_agents.worker_mediation`):**
  Every worker need reaches the TeamLead with untrusted worker text isolated inside
  `<<<BEGIN ...>>>` content fences plus trusted `WorkLedger` enrichment (active intent,
  sibling subtask state, and task deadline). When a worker asks a question only the person can
  answer, the lead relays it by short label (`relay_question_label` / `relays_question_id` on
  `TaskQuery`) strictly to the root task's verified gateway person route (never back to a
  worker), recording a durable relay wait keyed by `worker_task_id`. When the person's
  `task.answer` (or `question.closed`) arrives at the lead, `AgentProtocol1WorkBridge`
  intercepts it pre-turn (`try_forward_relayed_task_answer` /
  `try_propagate_relayed_question_closed`), resolves the worker's live custody holder from
  `team_services_task_custody`, and delivers the answer directly to the worker with zero extra
  lead model turns. For `coordination` needs waiting on a sibling subtask, the lead can open a
  durable `wait_for_subtask` coordination wait (`link_coordination_wait_to_subtask` /
  `deliver_coordination_waits_for_subtask`) that automatically answers the waiting worker when
  the target subtask completes or fails, or answer immediately from an already-finished sibling
  (`answer_coordination_from_subtask`).
- **Pass-by-reference content & `work.root_request` (CG-4):**
  Delegated `task.request` frames carry only a bounded delegation brief (`work.root_request`
  with original request text/blob ref and explicit `attachments` blob refs, capped at 20) —
  never full conversation transcripts or raw base64 payloads. Workers produce binary outputs by
  uploading once to `UA1_BLOBS` and referencing them in `task.result.outcome.artifacts`.
  The TeamLead can forward a completed subtask's answer and blob artifacts straight to the person
  by short label (`forward_subtask` on `TaskResponseAction`, writing `forwarded_from_task_id`)
  without rewriting text or re-uploading bytes; the gateway downloads and verifies SHA-256 once
  before staging for channel delivery.
- **Bounded `decisions_ahead` standing delegation rules (`team_services.decisions_ahead`, `team_services.custody`):**
  On delegation, the TeamLead may attach at most 8 bounded standing rules (`MAX_DECISIONS_AHEAD`)
  drawn from `VALID_DECISION_AHEAD_KINDS` (`forward_result_to_person`,
  `forward_progress_to_person`, and `forward_steering_to_holders`) stored on
  `team_services_task_custody.decisions_ahead_json`. When the worker's matching frame arrives at
  `team_services`, trusted code evaluates the rule without waking the lead:
  `forward_result_to_person` / `forward_progress_to_person` forwards directly to the root
  request's gateway edge and emits `ledger.fact(decision_ahead_used)` to the lead (never
  duplicating edge-replying `schedule_run` frames, and clearing `decisions_ahead` on worker job
  runs). To prevent double-answer races across >6s `team_services` outages:
  (1) `team_services_task_custody` (`storage/team_custody_repository.py`) retains
  `holder_agent_id` when `decisions_ahead` closes the root row (`decision_ahead_forwarded_at` /
  `decision_ahead_result_forwarded`) and accepts a matching late lead `completed`/`partial` root
  `task.result` copy idempotently without creating former-holder or late-work rows;
  (2) the lead (`custom_agents/protocol1_work_bridge/helpers.py::root_already_forwarded_by_decision_ahead`)
  consults both durable root custody state and its paged `WorkLedger` (`decision_ahead_used`
  facts) before publishing a root `task.result`; and
  (3) the gateway (`gateway_requests` in `storage/gateway_state_repository.py` and
  `assistant_gateway/protocol1_work.py`) persists the atomic `answered_message_id` /
  `answered_at` single-answer claim via `claim_request_terminal_result` (serialized via SQLite
  `BEGIN IMMEDIATE` and a per-task PostgreSQL `pg_advisory_xact_lock`, idempotent for the
  winning `message_id` and refusing late non-winning messages) so at most one terminal answer is
  delivered to the person across restarts or concurrent deliveries.
- **Bounded post-rotation grace on idempotent session RPCs (`custom_transport.protocol1.live`, `custom_agents.agent_host`):**
  When operator-mode NATS credential rotation (`rotate_credentials`) reconnects the client socket
  in place, `MessageHost._notify_credential_change` calls `LiveHost.notify_connection_rotated()`.
  Only idempotent session RPCs (`sessions.open`, `sessions.close`, `sessions.renew` via
  `AgentProcessHost._request`) opt into `SESSION_RPC_POST_ROTATION_GRACE_SECONDS` (1.0 s) so a
  core-NATS reply dropped during reconnect retries promptly with the same `request_id` instead of
  stalling for the full 30 s kind expiry, while non-idempotent or slow host/gateway RPCs keep
  their normal expiry window.
- **Wire `access.request`, `access.review`, `access.resolved`, `access.decision`, and `access.withdraw`:**
  Agents submit access requests over signed protocol 1 `access.request` frames to `work.team`
  (`AgentProtocol1WorkBridge.send_access_request` / `custom_tools.providers.access`, with
  thread-safe cross-loop wakeup on `access.decision`). `team_services.access_requests`
  (`TeamAccessRequestService`) evaluates Cedar via `AccessService`: if the lead's automatic
  delegable grant covers the request, `team_services` hands it down immediately and replies with
  `access.decision(handed_down)`; otherwise it persists the pending request (storing one-time
  `action_digest` bindings per C02 so a one-time grant can only authorize the matching action
  digest), pushes `access.review(state="open")` to the gateway edge so the person's Inbox
  updates without polling, and records `ledger.fact(access_requested)` for the lead. When the
  person decides in the Inbox, `assistant_gateway` closes its local card and sends signed
  `access.resolved` to `work.team`, and `team_services.access_decisions` delivers
  `access.decision` to the requester and `ledger.fact(access_decided)` to the lead. A TeamLead
  can cancel a pending worker request via `withdraw_access_request` (`access.withdraw` on
  `svc.team`), which delivers `access.decision(withdrawn, by="lead")` to the worker,
  `access.review(state="closed", reason="withdrawn")` to the gateway edge so the Inbox card
  closes, and `ledger.fact(access_decided, status="withdrawn")` to the lead in one outbox
  transaction.
  Refused one-time/denied actions are tracked per task under a lock on `RuntimeAccess` and
  cleared only after end-of-task cleanup.
- **Zero-turn `fixed_message` schedules (`team_services.scheduler.FixedMessageScheduleRunner`, B13):**
  Plain scheduled reminders (`action_type="fixed_message"`, selectable in `schedule_message`
  via `fixed_message_text`, `create_scheduled_job`, and the Settings → Schedules & Tasks UI
  toggle) store their fixed text and validated `person.notify` attachment specs on the schedule
  record. `FixedMessageScheduleRunner` runs its own dedicated polling loop on
  `SchedulerOperations` (woken immediately on `fixed_message` install/resume, independent of
  30-minute permit maintenance), claims due rows in SQLite/PostgreSQL (`exclude_schedule_ids`
  so a broken row never starves healthy schedules), enqueues signed `person.notify` frames
  directly to the gateway edge with `deduplicate_unsent=True` and deterministic `notice_id`s
  (deduplicated at `assistant_gateway.protocol1_work._handle_person_notify` via
  `Protocol1ReplayLedger` if a crash occurs between enqueue and `update_after_fire`), and
  advances the schedule with zero agent turns. Toggling `fixed_message` <-> `task` in
  Settings → Schedules & Tasks preserves the original `delivery_ref`.
- **Verification:** Unit and integration suites cover every invariant (`tests/test_phase4_worker_mediation.py`,
  `tests/test_phase4_pass_by_ref_content.py`, `tests/test_phase4_decisions_ahead.py`,
  `tests/test_phase4_wire_access_requests.py`, `tests/test_phase4_fixed_message_schedules.py`),
  and `tests/test_live_phase4_step4_mediation_and_access.py` exercises all four end-to-end
  flows against a live operator-mode `nats-server v2.15.3` with `OBJ_UA1_BLOBS` and real
  `ua-cedar-authorizer`.

### Phase 4 Step 5: Intent-Driven Steering (11A.4, A6, B4, CG-1)

- **Settings & storage (`runtime_settings`, `team_transfer.settings` v27, `storage.team_steering_sql`, `storage.team_custody_repository`):**
  Three bounded team steering timers are configured per team (and transferred in settings
  version 27): `steering_account_wait_seconds` (default 15s, 1–120s, strictly less than
  `steering_hold_seconds`), `steering_hold_seconds` (default 300s, 2–3600s), and
  `steering_hold_margin_seconds` (default 30s, 1–600s). Three durable SQLite/PostgreSQL tables
  (`team_services_steering_sessions`, `team_services_steering_targets`, and
  `team_services_request_intent`) store open/closed steering sessions, per-subtask hold/account
  snapshots, and versioned shared request intent so holds survive lead and `team_services`
  restarts (B4).
- **Hold, account collection, and `svc.team` decision controls (`team_services.person_steering`, `team_services.steering_decisions`, `team_services.tasks`):**
  On `tasks.steer`, `PersonSteeringService` holds reachable active subtask holders via signed
  `task.steer(action.type="hold")`, directly forwards `person_as_is` for subtasks carrying
  `decisions_ahead: forward_steering_to_holders`, and marks unreachable/offline holders without
  holding them. `TeamCustodyService.handle_task_account` ingests `task.account` (`immediate`
  and `safe_point`) frames copy-first from `work.team`, waking the lead early once every
  reachable held worker reaches a safe point (or when `account_wait_until` elapses).
  `SteeringDecisionService` handles `steering.decide` (validating complete coverage of held
  subtasks, atomic `decided` per-subtask `guidance` / `person_as_is` / `release` / `stop`, and
  single `extend_hold` per session refreshing worker holds per CG-1) and `intent.set`
  (optimistic `seen_version` concurrency from implicit v0, capping intent text at 2000 chars,
  broadcasting `ledger.fact(intent_changed)` to lead and active workers, and updating
  `UA1_TEAM_VIEW_<team>`). `tasks.progress` returns `reply.steering` (`state`, `held`,
  `reached`, `total`) rendered in plain language by
  `assistant_gateway.application.task_progress.GatewayTaskProgressService`.
- **Worker safe-point hold (`custom_agents.worker_steering_hold`, `custom_agents.protocol1_control_work`):**
  `WorkerHoldRegistry` and `WorkerSteeringHoldPlugin` (`BeforeToolCallEvent` order `-100.0`,
  ahead of `AccessDecisionHook` order `+inf`) cancel outward/non-local tool calls while a
  subtask is held without spending one-time Cedar grants, let in-flight tools finish, emit
  `task.account(immediate)` and `task.account(safe_point)` (with trailing flush if a hold
  arrives mid-commit), pause before committing turn decisions, rebuild active holds and closed
  sessions across restarts, and continue local-only work if the worker's local hold margin
  expires without word from `team_services`. Outbound `task.progress(steering_seen=...)`
  confirms delivery back to `team_services`.
- **Priority lead steering turn, intent propagation, and stale-intent flagging (`custom_agents.lead_steering_context`, `custom_agents.lead_steering_runtime`, `custom_agents.lead_steering_controls`, `custom_tools.providers.steering`, `custom_agents.work_ledger_effects`, `custom_agents.work_ledger_digest`):**
  `LeadSteeringTurnCoordinator` promotes the steered root task to the front of its queue inside
  `TaskOperationRuntime` (and after host turn settlement if a turn was running) and enforces
  at most one follow-up turn if a steering turn ends undecided (C10); B4 restart recovery
  re-queues open `with_lead` roots during `_transition_recovered_tasks`. `build_lead_steering_context`
  assembles a sanitized, content-fenced steering review showing all open sessions, current
  intent, subtask instructions/accounts, unreachable workers, and allowed choices for the
  lead-only `fn:steering` Strands tools (`decide_steering`, `set_intent`). Delegated
  `task.request` frames carry `work.intent`, persisted atomically into `WorkLedger` and
  `ThreadRecordStore` (without adding fields to `Task`/`MessageMeta`/`ScheduledMessage`) and
  rendered fenced in worker prompts; `ledger.fact(intent_changed)` updates every local task
  row for `root_task_id` via monotonic SQL (`WorkLedgerIntentUpdate` +
  `ThreadIntentVersionUpdate`). Outbound `task.result` frames tag `intent_version` and
  `steering_seen`, and lead `WorkLedger` + `Your Work` digest flag stale-intent subtask results
  (`result_intent_version < request_intent_version`). The 0.9.5 blind proactive-guidance
  auto-forwarding bypass (`_forward_proactive_guidance_to_pending_subtasks`) is deleted (A6).
- **Verification:** `tests/test_phase4_steering_settings.py`,
  `tests/test_phase4_steering_storage.py`, `tests/test_phase4_steering_hold_service.py` (A1),
  `tests/test_phase4_steering_decide_and_intent.py` (A2), `tests/test_phase4_steering_codecs.py`,
  `tests/test_phase4_worker_steering_hold_unit.py`,
  `tests/test_phase4_worker_steering_hold.py` (A3),
  `tests/test_phase4_lead_steering_controls_and_context.py`,
  `tests/test_phase4_lead_steering_turn_and_intent.py` (A4), and
  `tests/test_live_phase4_step5_intent_steering.py` (A5, live operator-mode NATS 2.15.3).

### Phase 4 Step 6: Cut-Off Work (11A.10, A5, B3)

- **Waiting-rule settings & transfer (`runtime_settings`, `team_transfer.settings` v28, `assistant_gateway`, `custom_agents.strands_agent`, `custom_agents.strands_team`):**
  Three bounded team cut-off rules are configured per team (and transferred in `SettingsSection`
  version 28, forwarded onto `UniversalAgent`): `unreachable_overdue_seconds` (default 86400s = 24h,
  capped at 604800s = 7d per Decision 45), `checkpoint_interval_seconds` (default 300s = 5m,
  range 5–300s per Decision 63's `<= 5m` bound), and `cutoff_deadline_action` (default
  `"partial_result"`, enum `"partial_result" | "continue" | "stop"`).
- **Factual requester stand-ins & `Your Work` digest (`custom_agents.work_ledger`, `custom_agents.work_ledger_digest`, `custom_agents.subtask_watchdog_runtime`):**
  Requester subtask stand-ins derive factual status from `UA1_TEAM_VIEW_<team>` / host liveness
  (requiring `last_host_record_at` to be older than 30s before treating a host as cut off),
  `task.progress`, `expected_offline_until`, and the team waiting rule via one shared rule
  (`derive_standin_state`): `active`, `quiet`, `unreachable` (with `unreachable_since`),
  `offline_as_expected`, `overdue`, `resolved`, `superseded`, and `abandoned` (past 7 days with
  notice). `Your Work` renders stand-ins, latest checkpoint/progress, assumptions (including
  `[rework]` markers), pending steering, and pending late-work items (`decide_late_work` in
  `fn:custody`); `evaluate_subtask_standins` wakes the lead only when a decision is needed
  (dependency, person query, overdue waiting rule, or 7-day abandonment) via
  `wake_parent_for_decision`.
- **Holder pending reports, Decision 51 outward-action guard, checkpoints, and deadline handling (`custom_agents.pending_report_runtime`, `custom_agents.worker_steering_hold`, `custom_agents.code_access`, `custom_tools.providers.work_ledger`):**
  `PendingReportRuntime` persists owed outputs, outbox depth, declared assumptions with
  dependent rework markers (`record_task_assumption` in `fn:work_ledger`), Decision 51 held
  outward actions once a cut-off host's custody window expires (enforced BEFORE
  `AccessDecisionHook` so one-time grants stay unspent, with shell/Python sandbox network
  disabled in broker mode and held in OpenShell mode while the window is expired, and never-sent
  held actions dropped on `custody.moved` so at most one outward effect occurs), post-access
  durable in-flight outward markers (with deterministic `action_id` normalization) that reconcile
  to `outcome_unknown` across host crashes without eviction, content-addressed `UA1_BLOBS`
  running checkpoints with coalesced periodic `task.progress` emissions
  (`<= checkpoint_interval_seconds`), and cut-off deadline execution (`partial_result`,
  `continue`, or `stop`) through `stop_task_execution` + `send_prepared_task_result` with
  per-task error isolation.
- **Late-work storage, `custody.decide`, and lead controls (`storage.team_late_work_sql`, `storage.team_custody_repository`, `team_services.custody`, `team_services.custody_operations`, `custom_agents.protocol1_late_work`, `custom_tools.providers.custody`):**
  Two durable SQLite/PostgreSQL tables (`team_services_task_former_holders` and
  `team_services_late_work`, with `FOR UPDATE`, strict `#1 -> #2 -> #3` lock order, and separate
  short retention transactions) track every displaced holder and store late `task.result` frames
  keyed by primary `message_id` without discarding or auto-adopting, atomically queueing
  `custody.moved` (carrying the former holder's displaced `custody_token`) to the former holder
  and `ledger.fact(late_work)` to the requester while keeping strict `delivery.refused(not_holder)`
  for unrelated non-holders (A5), `task_closed` on already-terminal tasks, and suppressing benign
  `cancelled` acks from displaced holders. Late `task.report` frames from a former holder are
  recorded only on the requester's `WorkLedger` stand-in (`adoptable=False`, informational only)
  and are never inserted into `team_services_late_work`. `CustodyOperations` handles
  `custody.decide(adopt_late_work)` (advancing `custody_token`, always queueing
  `custody.moved(adopted_elsewhere)` to a displaced claimed holder while `stop_current` gates
  `task.stop`, and emitting `team_services`' single durable signed `task.result` carrying the
  full adopted answer, assumptions, `intent_version`, `steering_seen`, and `coordination` to
  either edge or agent requesters) and `custody.decide(reassign)` with `from_checkpoint`
  persisted on custody and delivered to the taking-over worker via a signed `task.steer(guidance)`
  attachment (recorded onto the worker's `WorkLedger.checkpoint_ref` without wire contract
  changes) and `custody_window_open` enforcement (overridable only by an authorized gateway
  command carrying `warning_shown="both_holders_may_act"`). TeamLead controls
  `reassign_subtask_custody` and `decide_late_work` live in `fn:custody` using short `S<n>` labels.
- **Reconnect control-queue ordering & 7-day boundaries (`custom_agents.protocol1_reconnect_barrier`, `protocol1_durable.durable_receiver`, `custom_transport.nats_adapter`, `custom_agents.agent_host`):**
  `ReconnectControlBarrier` observes the existing continuous `control~<agent>`
  `Protocol1DurableReceiver` (no second consumer), reads its arm-time target strictly from
  `CONSUMER.INFO` (`consumer_watermark`, marshaled onto the host JetStream loop when awaited from
  an agent runtime loop, because agent hosts are intentionally not granted `STREAM.MSG.GET` on
  partition streams), arms on every unplanned NATS reconnect (including renewal reconnects
  following an unplanned disconnect), blocks `BeforeModelCallEvent` (order `-175.0`, ahead of
  `WorkerSteeringHoldPlugin` at `-150.0`) and `AgentProtocol1WorkBridge._check_inbox_ready` /
  `_check_pool_ready` until every control frame queued at arm time has completed at least one
  handler attempt cleanly (`in_flight == 0` and `last_completed_stream_seq >= target_seq`,
  advancing only on ack, duplicate, permanent set-aside, `DeliveryRefused`, or `DeferDelivery` —
  never on `PAUSE_PULL`, `NAK_DELAY`, unexpected exceptions, or cancellation — so deferred
  control frames leaving `num_ack_pending > 0` never deadlock with the inbox gate while transient
  errors cannot release the barrier early), wakes all concurrent cross-loop waiters via
  `call_soon_threadsafe`, and keeps admissions blocked on timeout without repeating full waits on
  later model calls. Late arrivals past 7 days are set aside with notice using the same
  `derive_standin_state` abandonment rule; rapid re-claims within 60s use fresh `claim_id`s
  advancing `custody_token` (B3).
- **Verification:** `tests/test_phase4_cutoff_standins_and_settings.py` (A1),
  `tests/test_phase4_pending_report_and_checkpoints.py` (A2),
  `tests/test_phase4_late_work_and_custody_decide.py` (A3),
  `tests/test_phase4_cutoff_scenarios.py` (A4, reconnect barrier + all 13 scenarios of 11A.10),
  and `tests/test_live_phase4_step6_cut_off_work.py` (A5, live operator-mode NATS 2.15.3 + A5/B3).

### Phase 4 Step 8: Shared-Work Coordination, Schedule Kind Defaults (Phase S), and Account Setup Deduplication (11A.12, B11, CG-3)

- **Coordination storage (`storage.coordination_repository`, `storage.change_ledger`, `storage.retention_rules`, `storage.person_departure_repository`):**
  Six durable SQLite/PostgreSQL tables store team-scoped shared-work coordination under strict
  per-team transaction serialization (`coordination_team_locks` via `FOR UPDATE` on PostgreSQL and
  `BEGIN IMMEDIATE` on SQLite): `work_claims`, `work_claim_resources`, `resource_notes`,
  `work_waits`, and `coordination_pending_wait_ends`. Claims cover normalized resource keys
  (`file:<folder>/`, `file:<path>`, `record:<kind>:...`, `account:<tool_id>:<team|person>`) with
  ancestor/descendant folder overlap checks, strict `person_scope` isolation (personal folders and
  records never collide across people), idempotent `(team_id, request_id)` retries, bounded
  `expires_at` renewal and pruning, FIFO resource-wait granting, atomic `coordination_pending_wait_ends`
  intent logging so `wait.ended` notices survive restarts, and covered-write `ChangeRefusal.RECORD_BUSY`
  enforcement inside `check_change` (returning slim holder details plus `notes_total`). Departure
  cleanup (`storage.person_departure_repository`) and retention pruning (`storage.retention_rules`)
  clean up personal claims, waits, notes, and expired rows cleanly.
- **Team services `shared_work.*` & durable `wait.ended` (`team_services.shared_work`, `team_services.wire_helpers`, `team_services.tasks`, `team_services.schedules`, `team_services.memory`, `team_services.custody`):**
  `SharedWorkOperations` serves all eight frozen-wire `svc.team` operations (`shared_work.count`,
  `shared_work.list`, `shared_work.check`, `shared_work.claim`, `shared_work.extend`,
  `shared_work.release`, `shared_work.note`, `shared_work.wait`) with zero wire contract changes.
  Privacy filtering (`coordination_seen_claim_wire`, `coordination_seen_note_wire`,
  `collect_check_resources_tx`) exposes holder titles/reasons only to `this_request`,
  `same_person`, or `team_maintenance` and hides other members' details behind `another_member`.
  When claims release or expire, FIFO waiters are granted atomically and queued through
  `Protocol1DurableOutbox` onto `work.control.<agent>` as `wait.ended` (`claim_granted`,
  `request_ended`, `record_removed`, `limit_reached`). Background reconciliation sweeps expired
  claims/waits, closed/terminal request claims, non-held task waits, expired backing records, and
  unqueued `coordination_pending_wait_ends` rows across restarts. `tasks.inventory.reply` includes
  live `claims` and `waiting_for` per task, and covered agent/scheduled/system record mutations
  propagate `ChangeRefusal.RECORD_BUSY` (while exempting direct `ChangeWriterKind.PERSON` actions)
  and `record_removed` wakes.
- **Agent `shared_work` tool, waits, covered-write enrichment, Phase D `claims_seen`, and UI (`custom_tools.providers.shared_work`, `custom_agents.shared_work_runtime`, `custom_agents.shared_work_keys`, `custom_agents.shared_work_context`, `ua_kernel.shared_work_text`, `custom_agents.record_busy_enrichment`, `custom_agents.protocol1_control_work`, `assistant_gateway.application.website_tasks`, `assistant_gateway/onboarding_web/assets/task_controls.js`):**
  Agents use `shared_work` (catalog tool `fn:shared_work`, read/write levels in
  `ua_definitions/access/tools/functions.yaml`) with trusted resource-key derivation
  (`custom_agents.shared_work_keys`, never probing the filesystem before authorization), durable
  `WaitReason.SHARED_WORK_WAIT` waits that wake via `work.control.<agent>` even while an agent's
  work inbox is busy, prompt context and periodic renewal reminders
  (`custom_agents.shared_work_context`), quoted external text sanitization
  (`ua_kernel.shared_work_text`), host-side `shared_work.check` enrichment for
  `ChangeRefusal.RECORD_BUSY` across file/knowledge/memory/schedule/objective/heartbeat write
  tools (`custom_agents.record_busy_enrichment`), and Phase D pre-execution checks on `shell` and
  `python_env` (`check_writable_folder_claims`, pausing once with
  `reason_code=claims_in_writable_folders` until re-called with `claims_seen=true`). Settings ->
  Tasks and thread status cards (`assistant_gateway.application.website_tasks`,
  `assistant_gateway/onboarding_web/assets/task_controls.js`, `chat_thread_list.mjs`) display live
  claims and waits and allow authorized owners/administrators to stop or remove waiting tasks.
- **Schedule kind defaults — Phase S (`storage.schedule_repository`, `custom_tools.providers.schedules`, `custom_agents.call_access_checks`, `assistant_gateway.application.schedule_management`, `team_transfer.schedules`):**
  Team-wide defaults mapping normalized `schedule_kind` keys to a configured worker type live in
  `schedule_kind_defaults` (exported/imported in `ScheduleTransferRecordV2` and
  `data/schemas/team-transfer/section-contracts.json`). TeamLead manages them only when working for
  a team administrator through `manage_schedule_kind_defaults` (dedicated catalog tool
  `fn:schedule_kind_defaults` with `owner_scope: administrators` in `team_lead_runtime`) or
  `create_scheduled_job(..., schedule_kind=..., remember=True)` (with
  `custom_agents.call_access_checks` bundling `fn:schedule_kind_defaults` into the same atomic
  Cedar decision so refusals never spend a one-time `fn:schedules` grant; workers always refuse
  `remember=True`), and `override_reason` is optional (recording an explanation when picking a
  different worker type than the saved default). Team administrators manage these team-wide
  defaults in Settings -> Schedules (`assistant_gateway.application.schedule_management`,
  `SCHEDULE_KIND_DEFAULT_CHANGE_KIND`). Changing or removing a default grants no tool access and
  never moves existing schedules.
- **Account setup deduplication — 11A.12, B11, CG-3 (`secure_tools.credential_dedupe`, `storage.gateway_state_repository`, `assistant_gateway.account_sharing`, `assistant_gateway.application.credential_workflow`, `custom_agents.work_ledger`, `custom_agents.protocol1_work`):**
  Concurrent credential-collection requests for the same canonical dedupe key
  (`credential_form_dedupe_key`) coalesce onto one active primary browser form while durable
  secondary rows in `gateway_credential_waiters` wait on the primary collection across gateway
  restarts. Dedupe scope always matches the opened broker form's storage scope: because
  `credential.form.request` forms store at user scope (`CredentialOwnerScope.user`, carrying no
  `owner_scope_kind="team"`), `GatewayCredentialWorkflow` deduplicates strictly per
  `(person_id, credential_key)` on that path so another person is never attached to a personal
  form or falsely told a credential was stored; team-wide scope requires both an
  `owner_scope_kind="team"` broker form and the trusted gateway catalog + `TeamAccountSharing`
  check (`is_team_shared_credential_for_team`, never lead-supplied hints and never
  `SIGN_IN_TOOLS`). When the primary finishes, same-person waiters receive the stored outcome,
  different-person team waiters receive a scrubbed stored outcome (omitting the primary's
  `broker_session_id` and restricting metadata), and all non-stored outcomes (decline, expiry,
  cancel, error) settle waiters as `credential_unavailable`. On the lead side, `WorkLedger`
  records display-only pending credential-form waits with bounded deadlines
  (`DEFAULT_CREDENTIAL_FORM_WAIT_SECONDS`), closed on `credential.form.result` or outbox expiry
  (`_fail_expired_credential_form_request`), without blocking independent requests or changing
  wire contracts.
- **Verification:** `tests/test_phase4_shared_work_store.py` (A1, SQLite + PostgreSQL 19),
  `tests/test_phase4_shared_work_service.py` (A2), `tests/test_phase4_shared_work_agent.py` (A3),
  `tests/test_website_tasks.py`, `tests/task_controls.test.mjs`, `tests/chat_thread_list.test.mjs`,
  `tests/test_phase4_schedule_kind_defaults.py` (A4 Phase S, real Cedar + SQLite/PG 19),
  `tests/test_phase4_account_setup_dedupe.py` (A4 B11/CG-3, SQLite + PG 19), and
  `tests/test_live_phase4_step8_shared_work.py` (A5, live operator-mode NATS 2.15.3).

### Web Chat Live Working Status Bubble

- **TeamLead-only thinking emission & waiting deduplication (`custom_messages/enums.py`, `custom_agents/activity_callbacks.py`, `custom_agents/task_manager.py`, `custom_agents/sdk/strands/turn.py`):**
  `TaskActivityType.THINKING` is emitted strictly when `is_team_lead=True`
  (workers never emit thinking events). `ActivityPhaseCallbackHandler` reads
  only Strands `reasoningText` chunks, debounces to at least `1.5 s` per
  snippet (flushing on whitespace-terminated sentence/paragraph boundaries or
  forced message/tool boundaries), caps snippets at `180` characters, and
  sanitizes every chunk with a rolling raw look-back window through
  `ua_kernel.knowledge.sensitive_content.SensitiveContentRules` (dropping and
  suppressing the remainder of the model message on any blocked secret or
  sensitive finding without logging raw text). After scanning and look-back
  updates, `_truncate_thinking_text` normalizes excessive ellipsis punctuation
  (such as `trip....` or `.…`) and tool-start forced flushes suppress tiny
  incomplete trailing fragments (`< 3` words and `< 15` chars without terminal
  sentence punctuation) while preserving short complete sentences. Events are
  written with `user_visible=False` so team-wide activity dashboards never show
  them. Models that do not emit `reasoningText` produce no `THINKING` events;
  users still see TeamLead tool phases and delegation counters without any prose
  fallback. `TaskManager` tracks `_last_waiting_activity_type` across
  `update_main_task_state` and `add_task_query` so repeated `WAITING -> WAITING`
  updates do not emit duplicate `WAITING_ON_AGENT` / `WAITING_ON_USER` events
  while genuine wait-kind switches and resumed delegation rounds still emit once
  (cleared on non-WAITING transitions, task release, and `_forget_task`).
- **Rust Telemetry & Activity Collector (`rust/ua-telemetry`, `activity_collector/binary.py`, `custom_agents/telemetry_capture.py`, `custom_tools/providers/telemetry.py`):**
  The standalone Rust binary `ua-telemetry` completely replaces the retired
  Python collector with SQLite WAL + PostgreSQL (libpq-compatible DSN, TLS
  `sslmode`, `search_path`, and advisory schema-setup lock) parity, monotonic
  cross-table `telemetry_seq` watermarks for immutable `through_sequence`
  analysis scopes, and in-place 0.9/0.10 upgrade compatibility (`ua-telemetry
  schema --dialect sqlite|postgres`). Python capture hooks (`turn.py`,
  `activity_callbacks.py`, `access_runtime.py`, `activity_client.py` with
  isolated activity vs. telemetry buffers) emit per-turn raw token/cache/
  reasoning/latency/failover records (explicit `usage_status`: `observed`,
  `partial`, `missing` — no dollar pricing tables) and correlated tool-action
  lifecycle events unified on `step_tool_call_id` (`action_id`) with
  `SensitiveContentRules` + Rust defense-in-depth redaction (`preview_max_chars`
  default 512 chars; admin opt-in `debug_preview` up to 4 KB). When `otel.enabled`
  is true and no external `otel.otlp_endpoint` or
  `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT` is configured, `otel_runtime.py`
  auto-routes traces locally to `{activity_collector.base_url}/v1/traces` with
  gzip compression, SDK content redaction, and in-memory bearer auth (never via
  `OTEL_EXPORTER_OTLP_HEADERS` and never sent to external endpoints); `ua-telemetry`
  stores metadata-only spans in `telemetry_spans` with strict attribute allowlists
  and message-event stripping. All team-wide `/api/user/*` and `/api/admin/*`
  activity listings and upgraded dashboards exclude `TaskActivityType.THINKING`,
  and ingests consisting solely of excluded types skip dashboard SSE
  `_broadcast_refresh()` fan-out. Four separate bearer tokens with constant-time
  SHA-256 verification enforce strict audience boundaries: write-only
  `ACTIVITY_COLLECTOR_INGEST_TOKEN`, `ACTIVITY_COLLECTOR_USER_TOKEN`,
  `ACTIVITY_COLLECTOR_ADMIN_TOKEN`, and `ACTIVITY_COLLECTOR_AGENT_QUERY_TOKEN`
  for read-only `fn:telemetry` agent tools (`/api/agent/telemetry/person/*`
  for verified-person callers via `verified_person_id`, `/api/agent/telemetry/system/*`
  aggregate-only for `InternalImprovementAgent`, failing closed on unverified
  claims or verification errors). Operators inspect telemetry via `ua-telemetry`
  or `assistant_cli telemetry` (`summary`, `timeline`, `actions`, `usage`,
  `observations`, `traces`, `trace`, `scope`, `doctor`, `backup`). A dedicated
  endpoint `GET /api/user/conversation-progress` queries indexed
  `top_level_task_id` rows in SQL to return TeamLead-only condensed steps
  (including TeamLead `DELEGATED` events where `parent_task_id == root`),
  defensively collapsing consecutive `WAITING_ON_AGENT` duplicates while
  preserving the earliest step id and `created_at` timestamp, and direct-child
  delegation counts unaffected by chatty worker events. **Residual collector-token
  boundary:** because `/api/user/conversation-progress` shares
  `ACTIVITY_COLLECTOR_USER_TOKEN` with other `/api/user/*` endpoints, any holder
  of that token can query it directly; Web Chat browsers never receive the
  collector token and always read through the owner-scoped gateway endpoint below.
- **Owner-scoped gateway endpoint (`assistant_gateway/application/web_chat_live_progress.py`, `assistant_gateway/application/task_progress.py`, `assistant_gateway/http_activity_source.py`, `assistant_gateway/interactive_apps/website_handlers/conversation.py`):**
  `GET /api/web-chat/sessions/{session_key}/live-progress` requires a signed-in
  Web Chat session (`401` otherwise), enforces canonical owner access (`404` on
  missing, foreign, or non-Web-Chat sessions), and sets `Cache-Control: no-store`.
  Idle threads return `active=false` immediately with zero backend calls. For
  active threads, `WebChatLiveProgressService` coalesces concurrent polls per
  `(owner, session_key)` within a bounded `2 s` TTL cache, queries the activity
  collector by running `top_level_task_id` (never `conversation_id`-only),
  defensively collapses consecutive `waiting_on_agent` steps before applying
  `LIVE_PROGRESS_MAX_STEPS = 30`, calls `tasks.progress` only when delegation is
  observed or the collector is disabled/unreachable, ignores `tasks.progress`
  replies whose `root_task_id` belongs to another open run in the same
  conversation, keeps sticky delegation counts per root across transient
  `tasks.progress` failures, and throttles backend outage warnings to once per
  minute per backend with the real failure reason plus a single info log on
  recovery.
- **Web Chat client (`assistant_gateway/onboarding_web/assets/chat_live_progress.mjs`, `chat_transcript_window.mjs`, `chat_transcript_view.mjs`, `chat_thread_list.mjs`, `chat_appearance.mjs`, `chat.js`, `chat.html`, `styles.css`):**
  Polls every `2 s` (exponential backoff `2 s -> 16 s` on failure) only while
  the per-browser **Live Working Status** toggle (`localStorage`, default ON,
  synced across tabs via `storage` events) is enabled, the user is signed in,
  the tab is visible, and the viewed thread has active or open work. Enforces
  `LIVE_PROGRESS_MAX_STEPS = 30` on the client, renders `.live-progress-bubble`
  10% wider (`min(814px, 92%)`), renders steps via `textContent` and static
  `createElementNS` SVG icons, displays a 15-second elapsed duration timer
  (`< 1m`, `1m`, `12m`, `1h 05m`) on the active collector-backed
  `waiting_on_agent` step inside `aria-live="off"`, preserves the bubble node
  across interim-message re-renders via `replaceChildrenKeeping`, and clears
  immediately on completion or toggle-off with `AbortController` and generation
  gating. Transcript and sidebar DOM/memory bounds are owned by
  `chat_transcript_window.mjs` (registered in `WEB_CHAT_MODULE_ASSETS`, keeping
  `#message-list` at `<= 60` mounted items sliding in `30`-item chunks, pinning
  active `[data-broker-frame]` cards off-window without reloading, showing a
  floating Jump to latest pill with keyboard focus return to `#message-input`,
  trimming threads above `150` messages to recorded server `before_cursor` page
  boundaries or tail re-hydration, and evicting older idle background threads
  beyond a `3`-thread LRU) and `chat_thread_list.mjs` (bounding sidebar sections
  with `> 40` rows to `<= 50` mounted rows sliding in `25`-row chunks).
- **Verification:** `tests/test_activity_callbacks.py`,
  `tests/test_activity_collector.py`, `tests/test_web_chat_live_progress.py`,
  `tests/chat_live_progress.test.mjs`, `tests/chat_transcript_window.test.mjs`,
  `tests/chat_thread_list.test.mjs`, `tests/web_chat_thread_sync.test.cjs`,
  `tests/test_web_chat_transcript_window_browser.py`, and
  `tests/test_web_chat_live_progress_browser.py` (`RUN_CHROMIUM_TESTS=1`).

---

## Remote Hosts, Protocol 1.1 Pairing, Remote Access, and Custody Windows

> **Current release status (disabled in this release; no setting turns it on):** Non-loopback NATS TLS enforcement (`tls://`, `transport.tls.*` / `NATS_TLS_*`) is **active today**. Remote host pairing, invites, remote host joins, and renewals of remote hosts are **disabled at admission** (`ua_kernel/protocol_features.py`: `remote_hosts_active() == False`; no configuration setting enables them). `team_services/process.py` already constructs and runs `TeamBlockListPublisher` (`team_services/block_list.py`), `TaskAccessListBuilder`/`TaskAccessListNotifier` (`team_services/access_lists.py`, calling `certificate_tools` in `access_control/remote_access.py`), and `CustodyWindowRenewalService` (`team_services/custody_renewal.py`), but no worker process enforces those records yet because `RemoteAccessDecider` (`access_control/remote_access.py`) and `HostCustodyWindowGuard` (`custom_agents/custody_window_guard.py`) have no production callers. The authority (`installation_authority/service.py`), Gateway Inbox HTTP routes (`website_handlers/host_joins.py`), CLI (`assistant_cli.py hosts`), and advisory tool (`recommend_host_join`) refuse new remote joins, invites, approvals, recommendations, and renewals of previously approved remote hosts cleanly (`event=remote_host_admission_inactive`); read-only listing via the CLI and deny/revoke/retire cleanup through the running authority API remain available.

Protocol `1.1` extends Protocol `1.0` additively so worker hosts can run on
remote machines (including laptops and intermittent hosts) without opening
direct database connections or widening trust boundaries:

- **Protocol `1.1` contract (`contracts/messages/v1/`, `custom_messages/wire/`):**
  Adds optional `invite` on `host.join`, `invite_id` / `invite_*` /
  `host_retired` outcomes on `host.join.reply`, and seven `_install.{sender}.svc`
  authority operations: `host_joins.list`, `host_joins.decide`,
  `host_joins.recommend`, `host_invites.create`, `host_invites.list`,
  `host_invites.revoke`, and `hosts.retire`.
- **TLS between machines and local NATS leaf servers (`custom_transport/tls_policy.py`, `custom_transport/nats_adapter.py`, `runtime_settings/transport.py`):**
  `require_tls_for_remote_nats_endpoints` (enforced at settings/launcher startup and
  before socket open in both `bootstrap_join_connection` and
  `NatsTransportAdapter.connect`) rejects plaintext `nats://` addresses and
  non-`tls://` schemes for any non-loopback host (`tls://` required;
  loopback `127.0.0.1`/`localhost`/`::1` remains permitted for local processes
  talking to a local NATS server or local leaf node, and mixing loopback plaintext
  with `tls://` in one server list is refused). Operators connecting to a
  private-CA external NATS server configure `transport.tls.ca_cert_path` (or
  `NATS_TLS_CA_CERT`) and optional mTLS `client_cert_path`/`client_key_path`. `render_hub_tls_leafnode_block` and
  `render_remote_leaf_server_config` configure TLS hub-to-leaf links, set
  `max_control_line: 32768` so operator-mode host NATS user JWTs connect
  cleanly, and map `$JS.API.>` and `$KV.>` to the hub's JetStream domain
  (`hub_jetstream_domain`) so remote hosts reach hub state buckets (`UA1_CERTS`,
  `UA1_HOSTS`, `UA1_REVOCATIONS`, `UA1_T_<team>_STATE`) transparently while
  keeping local leaf traffic working during WAN disconnects.
- **Remote access enforcement (`access_control/remote_access.py`, `team_services/block_list.py`, `team_services/access_lists.py`, `ua_definitions/access/`):**
  Every operation in the access catalog declares `fresh_check: true|false` (true
  for high-impact actions such as external sends, publishing, deletions,
  credential/broker mutations, unconfined code execution, and access changes).
  Remote hosts enforce all three signed access lists locally:
  1. The host's signed certificate `tools` list (issued by the installation
     authority).
  2. The task's signed `access_list` (`team_services/access_lists.py`,
     pre-evaluated by `team_services` and carrying standing grants and one-time
     approvals).
  3. The team's signed `block_list` (`team_services/block_list.py`, published in
     `UA1_T_<team>_STATE` with blocked tools, blocked people/standing changes,
     and `fresh_until` / `expires_at`).
  `fresh_check: true` calls fail closed if the block list is older than 15
  minutes; `fresh_check: false` calls continue until `expires_at` (24 hours).
  A standing `disabled` or `removed` entry immediately triggers task stop.
  One-time approvals are consumed atomically in a durable local SQLite WAL
  ledger (`synchronous=FULL`) so crashes never replay a one-time grant.
- **Custody windows and remote coordination (`team_services/custody_renewal.py`, `custom_agents/custody_window_guard.py`, `team_services/shared_work.py`):**
  `team_services/custody_renewal.py` manages signed custody windows (permanent
  hosts: continuous liveness without gaps; intermittent hosts: explicit
  `reconnection` `ends_at` deadline with `renewed` higher-sequence renewals and
  `custody.moved` fencing). `HostCustodyWindowGuard` enforces those windows on
  the worker host so disconnected or fenced workers stop admitting work and
  never commit stale results. Remote workers coordinate on shared team resources
  through signed `shared_work.claim` and `shared_work.release` requests on
  `svc.team`.
- **Host pairing, invites, retirement, and Gateway Inbox (`installation_authority/joins.py`, `installation_authority/service.py`, `assistant_gateway/host_joins_client.py`, `assistant_gateway/interactive_apps/website_handlers/host_joins.py`, `assistant_gateway/onboarding_web/assets/host_joins.mjs`, `assistant_cli.py`, `custom_tools/providers/runtime_control.py`):**
  Unlisted remote hosts that connect with `host.join` enter a `pending` queue on
  the installation authority with a deterministic 8-character Crockford Base32
  `review_code` (`derive_review_code`) derived from installation, runtime,
  key ID, and public key. Administrators review pending joins in Gateway Inbox
  (or `assistant_cli hosts`), compare the `review_code`, optionally narrow
  `teams`, `roles`, `agent_types`, `tools`, or `session_limit`, and approve or
  deny. Administrators can also create one-time invites (`host_invites.create`,
  optionally pre-pinned to a runtime/scope or requiring confirmation) and retire
  hosts (`hosts.retire`), which immediately revokes all active certificates for
  that runtime, increments `revocation_epoch`, and rejects future joins from
  that runtime with `host_retired`. TeamLead has only the read-only advisory
  tool `recommend_host_join` (`fn:runtime_control`, `host_joins.recommend`) and
  can never approve, deny, create invites, or retire hosts.
- **Verification:** `tests/test_phase5_remote_access.py`,
  `tests/test_phase5_custody_and_coordination.py`,
  `tests/test_phase5_tls_leaf_and_host_joins.py`, and
  `tests/host_joins_ui.test.mjs`.

### Protocol 1.2 Outside Participants: Federation, Team Links, and External Adapters

> **Current release status (federation and external peers disabled in this release; no setting turns them on; same-installation team links active):** Same-installation signed `team_link.<from_team>.<to_team>` delegation (lead/team_services only) is **active today**. Cross-installation federation pairing and external A2A/ACP peer pairing and traffic are **disabled** (`ua_kernel/protocol_features.py`: `federation_active() == False`; no configuration setting enables them) because `FederationQuotaTracker` (`team_services/federation_quotas.py`) and `A2AEdgeAdapter` (`external_adapters/a2a.py`) have no production callers yet. Proposals, approvals, invites, recommendations, cross-installation frames arriving at `LiveHost.verify`, and inbound/outbound A2A adapter calls are refused cleanly (`event=federation_admission_inactive`, `event=federation_traffic_inactive`); read-only listing via the CLI and deny/revoke cleanup through the running authority API remain available.

- **Additive Protocol `1.2` message contract (`contracts/messages/v1/`):**
  Extends `state/agreement.schema.json` with optional `contract_sha256`,
  `quotas` (`messages_per_hour`, `max_queued_bytes`, `max_dead_letter_copies`),
  `peer_teams`, and `peer_endpoint`; adds signed `state/team_link.schema.json`
  (`team_link.<from_team>.<to_team>` in `UA1_CERTS`); adds optional
  `peer_person` and `outside_party` metadata to `work_context`; and defines 16
  installation-scoped operations (`federation.{list,propose,decide,recommend,revoke}`,
  `federation_invites.{create,list,revoke}`, `team_links.{set,list,revoke}`, and
  `external_peers.{list,propose,decide,recommend,revoke}`).
- **Wire trust & sender boundary (`custom_messages/wire/{trust,frame}.py`):**
  `TrustStore` validates and retains `TeamLink` and `FederationQuotas` alongside
  `Agreement` (forbidding self-links and installation-local `access.*` kinds).
  `_verify_sender` allows same-installation cross-team durable work only when an
  active signed `team_link.<from>.<to>` covers the frame's issue time and the
  sender is the team lead or `team_services`; unlinked cross-team frames remain
  refused at `/audience/team`. Cross-installation frames additionally enforce
  `agreement.peer_teams` at `/issuer/team`.
- **Installation Authority pairing, invites & team links (`installation_authority/federation.py`, `installation_authority/service.py`):**
  Persists pairings, single-use invites (SHA-256 secret hashes checked in
  constant time; key-pinned invites can auto-admit while unpinned invites hold
  for Inbox confirmation), team links, and external peer pins under `0600`
  `trust/authority/federation.json`, deriving symmetric 8-character
  `derive_federation_code` and `derive_external_peer_code` values for out-of-band
  verification and publishing/revoking signed `agreement.<peer>` and
  `team_link.<from>.<to>` records in `UA1_CERTS`.
- **TLS leaf isolation & per-peer quotas (`custom_transport/tls_policy.py`, `team_services/federation_quotas.py`):**
  `render_federation_leaf_remote_block` connects paired installations over TLS
  only and blocks `$JS.API.>`, `$KV.>`, `$OBJ.>`, and `$SYS.>` so neither
  installation can touch the other's JetStream streams, KV buckets, or system
  subjects. `FederationQuotaTracker` enforces sliding-window `messages_per_hour`,
  `max_queued_bytes`, and `max_dead_letter_copies`, and `validate_peer_person_ref`
  binds `work_context.peer_person.installation` to the verified issuer.
- **Pluggable external adapters & bidirectional A2A 1.0 (`external_adapters/{base,a2a}.py`):**
  `ExternalTeamAdapter` and `AdapterRegistry` ship `"a2a"` (bidirectional A2A
  1.0 JSON-RPC 2.0 client/server with HTTPS Agent Card SHA-256 pinning and full
  8-state lifecycle mapping) while reserving `"acp"` for a future coding-agent
  adapter. Inbound requests are built strictly from the verified agreement
  (`origin="outside_agent"`, `outside_party`, no person authority token) and
  reach only TeamLead (`_verify_outside_boundary`).
- **Gateway Inbox, CLI & advisory TeamLead tool (`assistant_gateway/federation_client.py`, `assistant_gateway/interactive_apps/website_handlers/federation.py`, `assistant_gateway/onboarding_web/assets/federation_links.mjs`, `assistant_cli.py`, `custom_tools/providers/runtime_control.py`):**
  Administrators manage pairings, invites, team links, and external peers in
  **Gateway Inbox → Links** or via `assistant_cli federation`,
  `assistant_cli team-links`, and `assistant_cli external-peers`. TeamLead has
  only the read-only advisory tool `recommend_federation_link`
  (`fn:runtime_control`).
- **Verification:** `tests/test_phase6_protocol12_contract.py`,
  `tests/test_phase6_federation_and_team_links.py`,
  `tests/test_phase6_a2a_external_adapters.py`,
  `tests/test_phase6_cross_installation_cutoff.py`, and
  `tests/federation_links_ui.test.mjs`.

### Protocol 1.3 Active Team Topologies: `same_type_peers`, `all_peers`, and `nested`

- **Additive Protocol `1.3` message contract (`contracts/messages/v1/`):**
  Promotes `same_type_peers`, `all_peers`, and `nested` to `status: active`
  alongside the default `hub_and_spoke` in `team-topologies.yaml`; adds
  optional `delegation_limits` (`max_depth`, `max_children`,
  `allowed_agent_types`) and `nested_chain` to `work_context`; extends
  `task.question` (`can_answer: "peer"`) and `task.answer` (`passed_on.from: "peer"`)
  with optional `peer_edge` (`root_task_id`, `topology`, `sender_agent_type`,
  `target_agent_type`, `finding_refs`); and allows `worker_host` to send
  `task.request` (agent/pool only, never `work.edge.*`) and `task.steer` and
  receive delegated subtask replies while keeping `task.stop` restricted to
  `lead_host` and `team_services`.
- **Wire enforcement (`custom_messages/wire/frame.py`):**
  `_verify_topology_body_rules` and `_verify_peer_edge_body` verify that
  `delegation_limits` and `nested_chain` appear only when `work.topology == "nested"`,
  that `nested_chain` starts at the team lead, stays cycle-free across task IDs
  and agent IDs, and stays within `delegation_limits.max_depth`, and that
  `peer_edge` enforces `can_answer == "peer"`, `input`/`coordination` purposes
  only, unique `finding_refs` digests, and matching agent types under
  `same_type_peers`.
- **3-layer routing, peer recorder, and nested custody (`custom_agents/nested_delegation.py`, `storage/thread_records.py`, `custom_agents/protocol1_routing.py`, `team_services/peer_exchanges.py`, `team_services/custody.py`):**
  - Layer 1 (`render_topology_contact_paragraph`) renders the active topology's
    contact rules from `team-topologies.yaml` (falling back safely to
    `hub_and_spoke` only for unknown topology names).
  - Layer 2 (`classify_outbound_publish`, `enforce_outbound_topology`) and
    Layer 3 (`enforce_inbound_topology_on_agent`) verify sideways peer frames
    against the receiver's own durable thread record for `peer_edge.root_task_id`
    and verified roster agent types, and validate downward `nested` worker
    requests against team `allowed_topologies` and `validate_nested_delegation`.
  - `PeerExchangeRecorder` emits schema-valid, metadata-only
    `colleague_exchange` `ledger.fact` entries (`asked`, `answered`, `closed`)
    so the lead tracks peer exchanges without inspecting worker message or
    finding content.
  - `TeamCustodyService` admits worker-originated `nested` `task.request` copies
    only when `"nested"` is enabled for the team, the sender holds claimed
    custody on `parent_task_id`, `validate_nested_delegation` succeeds, and
    `open_children < max_children`.
  - Fixed safety rules remain enforced in every topology: workers never talk
    directly to a person (except direct person-given scheduled/system work),
    person-involving needs escalate to `top_lead_from_nested_chain`, and
    sideways peer exchanges never ask for access, budget, scope, or outside help.
- **Verification:** `tests/test_phase7_protocol13_contract.py`,
  `tests/test_phase7_peer_and_nested_topologies.py`, and live NATS JetStream
  end-to-end coverage in `tests/test_live_phase7_topologies.py`.

### Protocol 1.4 Knowledge View Context (`knowledge_view`)

- **Additive Protocol `1.4` message contract (`contracts/messages/v1/`):**
  Adds `$defs/knowledge_view` (`knowledge_view_block`,
  `knowledge_view_selection`, `knowledge_view`) to `schemas/common.schema.json`
  and references it as an optional field on `task.request`, `task.answer`,
  `tasks.steer`, and `task.steer` (`action.type == "guidance"`). Bounds
  `page` to `(team|personal)/<slug>`, positive integer `revision`, up to 20
  `blocks_in_view` (`label <= 80` chars), and `selection.text <= 4,000` chars
  with `char_count >= len(text)`. Recorded in
  `data/schemas/message-contract/released.json` and documented in
  `contracts/messages/v1/README.md`.
- **Wire enforcement (`custom_messages/wire/frame.py`):**
  The view travels only with the person's own words (their request, their answer
  to whoever asked, and their steering guidance, including guidance relayed to
  held workers) and is never copied into work the lead creates.
  `_verify_knowledge_view_body_rules` refuses `knowledge_view` unless:
  `task.request` has `work.origin == "person_request"` and a `gateway` issuer;
  `task.answer` or `tasks.steer` comes from a `gateway` issuer; or `task.steer`
  is `guidance` with `source` in `("person_as_is", "person_after_timeout")` from
  `team_services`. It also enforces `selection.char_count >= len(selection.text)`.
- **Authority digest, blobs, and steering hold persistence:**
  `access_control/ownership.py` adds `"knowledge_view"` to
  `_ALLOWED_REQUEST_FIELDS` and includes the canonical vouched view in
  `request_context_id` only when present, leaving every digest without
  `knowledge_view` byte-for-byte unchanged.
  `custom_transport/protocol1/work_blobs.py` accounts for `knowledge_view` in
  `needs_root_request_blob`, stores/restores it via `RootRequestBlobPayload`
  when offloaded, and omits it inline when offloaded.
  `storage/team_steering_sql.py` adds nullable `knowledge_view_json TEXT` to
  `team_services_steering_sessions` via forward-only
  `storage.table_columns.ensure_column` on open so held steering turns retain
  their view across subtask waits.
- **Gateway read check and prompt fencing:**
  Before storing uploads or dispatching any Web Chat turn carrying
  `knowledge_view` (`assistant_gateway/interactive_apps/website_handlers/conversation.py`),
  the gateway enforces strict schema/size bounds and verifies that the
  signed-in person can read that exact `page` and `revision` through
  `GatewayKnowledgePages` (`KnowledgeService.read`), replacing client-supplied
  `title` with the authoritative page title and refusing unauthorized or
  missing pages without dispatching work.
  `custom_agents/prompt_context_sanitization.py` renders `knowledge_view` as
  labelled, fenced background blocks—`<<<BEGIN KNOWLEDGE VIEW>>>` /
  `<<<END KNOWLEDGE VIEW>>>` for the page title, section heading/slug, visible
  block labels, and selection block id, and `<<<BEGIN SELECTED PASSAGE>>>` /
  `<<<END SELECTED PASSAGE>>>` for `selection.text`—never as instructions.
  TeamLead's prompt (`ua_definitions/agent_definitions/prompts/team_architect.md`)
  directs it to call `knowledge_read(page, revision)`, emit page-qualified
  fragment citations matching `/knowledge?space=<space>&page=<slug>#<section-slug>`
  (for example `[Label](/knowledge?space=team&page=<slug>#<section-slug>)`) that
  `/knowledge` turns into scroll-and-flash chips, and propose edits via
  `knowledge_write`.
- **Verification:** `tests/test_message_contract.py`, `tests/test_ownership.py`,
  `tests/test_protocol1_work_blobs.py`, `tests/test_knowledge_view_context.py`,
  `tests/test_gateway_website_app.py`, `tests/test_gateway_knowledge_workspace.py`,
  and `tests/test_knowledge_workspace_browser.py` (`RUN_CHROMIUM_TESTS=1`).

### Protocol 1.5 Saved Ask Conversations (`knowledge.save_ask_conversation`)

- **Additive Protocol `1.5` message contract (`contracts/messages/v1/`):**
  Adds the gateway-only request/reply command `knowledge.save_ask_conversation`
  (`senders: [gateway]`, `receivers: [team_services]`, bound to a person's
  gateway `command` authority token) for writing deterministic, read-only saved
  Ask conversation pages in the signed-in person's own personal space (with
  inline-or-`UA1_BLOBS` `content`); adds optional `ask_conversation` summary
  metadata (`started_at`, `ended_at`, `message_count`, optional `part`,
  `part_count`, `last_page_title`) on `knowledge.list` page summaries; and adds
  optional `saved_ask_pages_deleted` on `people.set_standing.reply` for person
  removal reporting. Recorded in `data/schemas/message-contract/released.json`
  and documented in `contracts/messages/v1/README.md`.
- **Authorization and read-only boundary:** `access_control/knowledge_access.py`
  authorizes `SAVE_ASK_CONVERSATION` strictly as `PRIVATE_CREATE` on
  `RESOURCE_KNOWLEDGE_PERSONAL_PAGE` for the signed-in person. Wire admission
  refuses `knowledge.save_ask_conversation` from non-gateway senders, and
  `KnowledgeService` refuses `ask_conversation:` front matter on every ordinary
  write/edit/merge/revert/contribution path.
- **Verification:** `tests/test_message_contract.py`,
  `tests/test_message_contract_knowledge.py`, `tests/test_knowledge_save_ask_wire.py`,
  `tests/test_knowledge_service_ask_conversations.py`,
  `tests/test_knowledge_tools.py`, `tests/test_gateway_ask_conversation_routes.py`,
  `tests/test_history_cleanup.py`, `tests/test_history_cleanup_gateway.py`,
  `tests/test_step8_people_set_standing.py`, `knowledge_ui/tests/*.test.mjs`,
  and `tests/test_knowledge_workspace_browser.py` (`RUN_CHROMIUM_TESTS=1`).

### Protocol 1.9 Objective Tracking and External Workspace Thread Controls

- **Objective and Plan tracking records (`custom_messages/records/objectives.py`, `custom_messages/records/plans.py`, `custom_messages/contracts/task_v1.py`, `storage/objective_changes.py`, `team_transfer/objectives.py`, `team_transfer/schedules.py`):**
  `ObjectiveRecord` adds optional bounded fields: `target_date` (`YYYY-MM-DD`),
  `needs` (up to 25 same-owner cross-objective needs with cycle detection
  serialized under an owner-scoped lifecycle lock), `measurements` (up to 12
  series of up to 60 dated finite points; newer points thin the oldest, while
  dates older than the 60-point window are refused), and `proposals` (up to 12
  conversational choices with 2–4 options each; pruning oldest closed when full
  and refusing if all 12 are open). `PlanStepRecord` and `ExecutionPlanItem`
  add optional `expected_start`, `expected_end` (`YYYY-MM-DD`, never guessed),
  `started_at` (first real start), and `ended_at` (real terminal time). Team
  transfer bumps `objectives` to schema version `2` and `schedules` to `15`
  with identity upgrades from prior versions.
- **Lead tooling (`custom_tools/providers/objectives.py`, `custom_agents/task_manager_objectives.py`, `custom_agents/task_manager_plans.py`, `ua_definitions/access/tools/functions.yaml`):**
  Adds `objective_tracking` under `fn:objectives` (`write` level) with actions
  `set_target_date`, `upsert_need`, `remove_need`, `record_measurement`,
  `remove_measurement` (whole series or one `point_date`), `upsert_proposal`
  (deduplicating identical repeated open questions, refusing mismatched edits
  without `proposal_id`, and allowing withdrawing or answering
  open proposals on closed Objectives), and `set_step_dates`, plus optional
  `target_date` on `create_objective` and `expected_start`/`expected_end` on
  `activate_plan_execution` and `update_execution_plan_step`. `objectives` tool
  replies return compact measurement summaries by default (and full points for
  one named series via `objectives(action="get", measurement=...)`), and
  tracking activity events carry only the changed fields. For plans that are
  not activated, steps stay in the task's `execution_digest.plan_items` and
  `set_step_dates` updates them through `upsert_execution_plan_item` (saving
  the task's runtime state and syncing it to the plan) after running the
  request and change-ledger checks in the objective coordinator. For activated
  plans, steps live in `PlanRecord.plan_steps` in the plan store and
  `set_step_dates` updates the target step inside the existing Objective
  lifecycle lock without touching any task. Existing task and plan paths take
  no new locks. Tracking mutations never alter
  `ObjectiveStatus`, never decide access, and never start or stop work.
- **Additive Protocol `1.9` wire contract and Gateway hydration (`contracts/messages/v1/`, `team_services/objectives.py`, `assistant_gateway/application/operational_control.py`, `assistant_gateway/application/website_services.py`):**
  Bumps Protocol 1 to `1.9` with optional fields only (keeping `1.8` and `1.9`
  mutually compatible; decimal measurement values/targets travel as canonical
  `decimal_string`). `objectives.list.reply` carries `created_at`,
  `satisfied_at`, `target_date`, `next_scheduled_run` (derived from enabled
  linked schedules and active work policy), `needs` (annotated with
  `target_missing`), `measurements`, `proposals`, and enriched `subgoals[]`
  (`order_index`, `depends_on_step_ids`, `expected_start`, `expected_end`,
  `started_at`, `ended_at`, `created_at`, `updated_at`). The gateway resolves
  `root_session_key` and `root_session_status` from `root_conversation_id` (and
  `created_by_task_id` for `spawn_task` Objectives) strictly within the same
  owner and Web Chat channel, failing closed on ownership errors.
- **External Workspace API thread controls and SSE journal (`assistant_gateway/interactive_apps/website_handlers/workspace_api.py`, `workspace_auth.py`, `workspace_events.py`, `conversation.py`, `docs/workspace-api.md`):**
  Adds informational `capabilities` to `/api/workspace/auth` and
  `/api/workspace/session`; `GET /api/workspace/sessions?view=archived`
  (newest-first keyset-paginated ordinary archived Web Chat threads) with
  `truncated` always returned (`true` or `false`) on both active and archived
  session lists; thread
  `PATCH /api/workspace/sessions/{session_id}`, `POST .../archive`,
  `POST .../restore`, `GET .../live-progress`, and Web-Chat-scoped
  `GET /api/workspace/attachments/{attachment_id}`; `default_session_key`
  skipping empty pinned delivery threads and falling back to the newest
  ordinary archived Web Chat thread when no active thread exists; and a 1 MiB
  per-user byte cap (`MAX_STATE_EVENT_BYTES_PER_USER`) alongside the 1000-event
  cap on the SSE state journal.

### Protocol 1.8 Dual-Topology Context Profiles, Fresh Seeded Worker Handoff Packets, Peer Exchange Ledger, and Research Sources Brief

- **Two-axis context profile resolution and personal memory-review gating (`custom_agents/context_engine/context_profile.py`, `custom_agents/coding_workload_profile.py`, `custom_agents/conversation_compaction/watermark_policy.py`, `custom_agents/agent_catalog.py`, `runtime_settings/`, `custom_agents/memory_review_runtime.py`, `custom_agents/memory_plugins/maintenance.py`):**
  - *Orthogonal axes:* `DefaultContextEngine` resolves every turn along two
    independent axes: `InteractionClass` (`human_lead`, `lead_worker`,
    `worker_peer`, `system_automation`) derived strictly from verified
    agent/task/message metadata, and `DomainProfile` (`chat`, `coding`,
    `research`, `objective`, `operations`) resolved with full forward-only
    compatibility for existing `workload_profile` settings and optional
    `domain_profile` / `CONTEXT_DOMAIN_PROFILE` aliases.
  - *Layer boundaries:* `human_lead` retains personal `usermem`, frozen
    Layer-2 snapshots, Layer-3 conversation history, Active Working Brief,
    Ambient Live-Efforts Index, Thread Reference Cards, and personal
    `MemReviewAgent` eligibility. `lead_worker` always omits personal `usermem`
    (no message or handoff-packet field can enable it), omits human chat
    history, ordinary Working Brief, and Ambient Live-Efforts, and renders its
    immutable `<worker_handoff_packet>` inside Layer 2 so worker prompt
    prefixes stay byte-stable across inner-loop tool calls and pause/resume
    cycles. `worker_peer` renders only shared `root_task_id`
    contract/constraints and `<peer_exchange_ledger>` (zero `usermem`,
    `coremem`, `kb_catalog`, or human history). `system_automation` splits into
    two cases: internal or ownerless runs keep team policy baseline (`coremem`,
    `kb_catalog`), omit personal `usermem` and human chat transcripts, and
    render structured `<system_run_deltas>`
    (`custom_agents/context_engine/system_run_deltas.py`); person-owned
    schedules keep personal `usermem`, the schedule's own conversation history,
    and the Active Working Brief (without `<system_run_deltas>`,
    `<ambient_live_efforts>`, or `<thread_references>`). Neither
    `system_automation` case enters personal `MemReviewAgent`.
  - *Prompt-cache one-shot flag:* `ContextAssemblyRequest.one_shot_flag` is
    supported through `DefaultContextEngine`,
    `custom_agents/sdk/strands/turn.py` (`is_one_shot`), and
    `custom_agents/context_cache_diagnostics.py` and is available for
    single-call `system_automation` runs (`one_shot_flag=True` passes
    `cache_config=None`; no production caller sets `one_shot_flag=True` yet,
    and multi-call scheduled runs keep 5-minute prompt caching).
  - *Personal memory-review boundary:* `is_eligible_for_personal_memory_review`
    permits personal `MemReviewAgent` enqueueing strictly for `human_lead`
    turns; all `lead_worker`, `worker_peer`, `system_automation`, and isolated
    `worker_conv_*` threads are skipped without consuming stale-conversation
    review quota.
- **Fresh isolated worker threads and additive Protocol `1.8` `WorkerHandoffPacketV1` (`custom_messages/contracts/worker_handoff_v1.py`, `custom_agents/context_engine/worker_handoff.py`, `custom_agents/delegation_runtime.py`, `custom_agents/protocol1_delegation.py`, `custom_agents/protocol1_work.py`, `custom_agents/task_message_runtime.py`, `custom_agents/worker_handback_runtime.py`, `custom_agents/turn_provenance.py`, `contracts/messages/v1/`, `team_transfer/schedules.py`):**
  - *Fresh per-task worker threads:* Each delegated `lead_worker` task derives
    a deterministic isolated thread ID `worker_conv_<sha256(task_id)[:24]>` at
    context assembly (`DefaultContextEngine`), keeping worker prompts,
    Layer-2 snapshots, and context epochs isolated from human chat transcripts
    and sibling worker threads across retries and restarts while wire frames
    and custody records preserve the person's `conversation_id` for audit and
    person-facing review flows.
  - *Authoritative deterministic assembly & wire contract:*
    `assemble_worker_handoff_packet` builds a bounded frozen
    `WorkerHandoffPacketV1` (`schema_version=1`, ~300–900 tokens) from
    authoritative parent `WorkLedger` state (excluding colleague peer-question
    answers from `resolved_clarifications`), ownership-verified
    `ObjectiveRepository`/`PlanRepository` records, owner-scoped active
    `ArtifactRepository` handles, pure-Python `_git_workspace` anchors, and
    monotonic `inherited_taint` (failing closed on storage errors). Protocol
    `1.8` carries `worker_handoff_packet` as an optional field on
    `task.request` (forbidden on `work.origin == "person_request"`),
    `decode_task_request_envelope` enforces `root_task_id`/`parent_task_id`
    lineage equality, `HANDBACK_REQUEST_FIELDS` preserves it across worker
    handback/redispatch, `team_transfer/schedules.py` bumps to schema v14 with
    forward-only upgrades, and worker admission + `resolve_turn_provenance`
    durably and monotonically OR `inherited_taint` before any model turn runs.
- **Minimal `worker_peer` exchange ledger and Protocol `1.3` receive/reply path (`custom_agents/context_engine/peer_exchange_ledger.py`, `custom_agents/protocol1_routing.py`, `custom_agents/protocol1_work.py`, `custom_agents/protocol1_work_bridge/setup_escalation.py`, `custom_agents/turn_action_outbox_runtime.py`, `custom_agents/sdk/strands/turn.py`):**
  - *Receive, reply, and Layer-2/Layer-3 verification:* Verified Protocol 1.3
    sideways peer `task.question` and `task.answer` frames populate a
    runtime-only `MessageMeta.peer_edge` (excluded from JSON serialization and
    restored from durable `WorkLedger` metadata across restarts), resolve the
    agent's own open/active thread record for `peer_edge.root_task_id` through
    shared `resolve_open_peer_root_thread_record` on both Layer-3 inbound
    admission and Layer-2 outbound publish, keep one durable question label
    under the responder's own local task ID without writing ledger rows for
    the asker's task, and record bounded Q->A pairs in `PeerExchangeLedger`
    keyed strictly by `root_task_id` (cleared when the last open task for that
    root closes on the agent, while `team_services.peer_exchanges.PeerExchangeRecorder`
    keeps emitting metadata-only `colleague_exchange` ledger facts).
  - *Local task isolation:* Peer-question turns and outbox retries never modify
    the responder's own local task state, queue order, intent, or resume
    directives (skipping pause queries, tool-call limit pauses, and
    `requeue_task_after_failover` on peer-answer turns; retaining transient
    provider outages and `AgentStopping`/`RuntimeCustodyLost` in
    `DeferredMessageInbox` with backoff respecting `next_turn_retry_at` so
    early wakes do not burn attempts; and closing permanent or exhausted
    failures cleanly). Outbound peer-question initiation from a worker via a
    new worker tool is a follow-up outside this change; notifying the asking
    peer on permanent responder-turn failure belongs to that outbound
    peer-question sender follow-up.
- **Pure-Python Layer-4 Research Sources Brief (`custom_agents/context_engine/research_brief.py`, `custom_agents/turn_work_notes.py`, `custom_agents/context_engine/default.py`):**
  - For `domain_profile=research` turns (`WebResearchAgent`, definitions
    declaring `workload_profile: research`, or handoff packets selecting
    `research`), `DefaultContextEngine._attach_layer4_research_brief` attaches
    a bounded `<research_sources_brief read_only="true">` block (up to 280
    tokens within remaining Layer-4 headroom below `hard_limit -
    warning_headroom`) without modifying Layers 1–3 (`diverged_at=none`).
  - Tracks real `fn:web_research` catalog tools (`exa_search`,
    `exa_get_contents`, `brave_web_search_artifact`,
    `brave_llm_context_artifact`, `capture_web_screenshot`, `searxng`,
    `web_artifact_inspect`) and `crawl4ai_*` MCP tools, sanitizes http(s) URLs
    (rejecting unsafe schemes/control chars, stripping userinfo, and redacting
    camelCase/delimited/suffix secret query parameters in both structured URL
    fields and saved turn-work input previews), preserves the newest
    owner-scoped active `ArtifactRepository` rows labeled by `source_tool_name`
    with tool-matched inspectable paths (`inspect_tool_result_artifact`
    manifest paths for offloaded results under `state/tool_results`, and
    `web_artifact_inspect` workspace-relative paths for workspace research
    artifacts), separates `Current focus` from resolved findings and open
    unknowns on `ExecutionDigest`, and neutralizes structural fence tags.

### Protocol 1.7 Explicit Thread References (`referenced_conversations`), Layer-4 Ambient Live-Efforts Index, and `search_past_threads`

- **Additive Protocol `1.7` wire contract (`contracts/messages/v1/`, `custom_messages/contracts/conversation_reference_v1.py`, `storage/team_steering_sql.py`, `team_transfer/schedules.py`):**
  Adds optional `referenced_conversations` (array of 1–5 deduplicated
  `{"conversation_id": "<record_id>"}` items) to `task.request`, `task.answer`,
  `tasks.steer`, and `task.steer` (with corresponding `work_blobs` offload and
  restore support, `referenced_conversations_json` persistence on
  `team_services_steering_sessions`, and `team_transfer/schedules.py` schema
  v13 forward-upgrade steps). Ownership vouching (`access_control/ownership.py`)
  binds `referenced_conversations` into `request_context_id` and
  `answer_context_id` so references cannot be tampered with in flight.
- **Dual fail-closed authorization and Web Chat UI (`assistant_gateway/interactive_apps/website_handlers/conversation.py`, `assistant_gateway/application/website_services.py`, `assistant_gateway/onboarding_web/assets/chat_thread_references.mjs`, `custom_agents/context_engine/thread_references.py`):**
  - *Web Chat composer:* Sidebar thread rows across all sections (Needs you,
    Pinned, Recent, Snoozed, Dismissed, Archived/saved Ask) are draggable onto
    the composer using MIME `application/x-ua-thread-ref` (distinct from OS
    file drops); keyboard and touch users can open the accessible `@thread`
    listbox picker (typing `@` or pressing the `@` composer button, with
    `ArrowUp`/`ArrowDown` scroll-into-view, `Enter`/`Tab`, and `Escape`).
    Attached Thread Reference Chips show title + relative age/short date, cap
    at 5 deduplicated entries excluding the active conversation, survive
    read-only thread visits (hidden rather than cleared), preserve across slash
    commands and `?` with a plain notice, and synchronize removals with failed
    deliveries so **Retry** never re-sends a removed reference.
  - *Gateway edge gate:* Validates bounds, deduplication, and self-reference
    (HTTP 400) plus active standing (`is_web_chat_user_active`) and
    `private_access(..., RESOURCE_CONVERSATION, PRIVATE_READ)` (uniform HTTP
    403 with `event=referenced_conversation_access_refused` and identical body
    for foreign, missing, and inactive-standing references) BEFORE saving any
    uploads or dispatching work. Forwards verified references on new requests,
    running-request guidance (including `ThreadRequestRunning` races), and
    waiting-question answers, while ignoring them on slash commands and `?`.
  - *TeamLead independent verification & Layer-5 Thread Reference Cards:*
    TeamLead independently verifies active person standing via
    `task_context_runtime.people_directory(agent)` (failing closed on missing
    directory or storage errors) and conversation ownership + team match via
    `private_access(..., RESOURCE_CONVERSATION, PRIVATE_READ)`. Authorized
    cards render in Layer 5 (`DefaultContextEngine._attach_layer5_thread_references`)
    **after** Layer-3 history projection within remaining headroom (progressive
    shrinking across detail levels 2 -> 1 -> 0 -> compact ID notice -> fixed
    budget-omitted notice, keeping Layers 1–3 byte-identical and
    `diverged_at=none`). When both a request and its latest clarification
    answer carry references, answer references take precedence and any overflow
    beyond 5 emits a neutral count notice and `event=thread_reference_cards_merged_cap_exceeded`.
    Attached thread references are scoped strictly to the turn (message,
    guidance, or clarification answer) they accompany and do not stay pinned on
    later turns. Task history and already-rendered steering summaries record
    only neutral reference counts (never raw unverified or refused IDs), and
    interrupt-response recovery directives persist only neutral reference
    metadata so restart recovery re-checks access and renders cards in Layer 5
    outside authoritative steering prose. Refusals and worker deliveries emit
    neutral count-only notices (zero IDs, titles, or reasons).
  - *Monotonic taint & structural fencing:* Summary and recent-turn sections
    render inside `render_fenced_message_content` at every detail level with
    forged closing-tag neutralization and secret redaction; tainted cards carry
    an explicit untrusted-historical-data warning line and durably OR taint
    (`referenced_thread:<conversation_id>`) via `record_durable_task_taint`
    **before** the model is invoked.
- **Layer-4 Ambient Live-Efforts Index (`custom_agents/context_engine/live_efforts.py`, `custom_agents/runtime_state_store.py`, `storage/plan_repository.py`, `storage/work_ledger_sql.py`, `storage/scheduled_run_problems.py`):**
  Emitted strictly on verified-person human-to-TeamLead top-level turns
  (omitted on worker, scheduled/system, unverified, focused, memory-review, or
  empty turns) as a compact (~250–450 tokens), structurally fenced
  `<ambient_live_efforts read_only="true">` index attached after Layer-3
  history projection without mutating Layers 1–3. Pulls bounded, person-scoped
  SQL views across four sources: active/recent (24h) delegated subtasks
  (`subtask_target_agent_type` reading `target` first, no raw worker outputs),
  other recent or open-task threads (14d), active Objectives & Plans visible to
  the person, and strictly person-owned user schedules (flagging unrecovered
  crashes from `ScheduledRunProblems` as `last run failed` without error text,
  consecutive failures, and overdue unclaimed schedules via
  `stuck_schedules.not_running` with batched row lookup and fail-soft storage
  guards). Balanced budget trimming trims from the longest section while
  preserving anomalous schedules until last and annotating trimmed headings
  with `(+N more)`.
- **Read-only person-scoped `search_past_threads` tool (`custom_tools/providers/context_memory.py`, `storage/conversation_repository.py`, `custom_agents/turn_provenance.py`):**
  TeamLead-only `fn:conversations` read tool (also permitted inside
  `inspect_with_subagent` via `READONLY_SUBAGENT_ALLOWED_TOOLS`) with SQLite
  and PostgreSQL parity, bounded candidate scan, person/team ownership
  filtering, `query`, `tags`, `date_from`, `date_to`, `include_archived`, and
  `limit` filters (with `include_archived=False` not yet applied at the
  repository layer; the tool reports `archive_filter_applied: false` with a
  note),
  redact-before-truncation previews, and per-turn taint propagation when any
  matched thread is tainted (keeping the consuming turn clean on empty,
  clean-only, or error outcomes).
- **Optional System 1 Reflex Tier, Structural/Post-Turn Tagging, and Layer-4 Ambiguity Routing (`custom_agents/system1_client.py`, `custom_agents/structural_turn_tagging.py`, `custom_agents/system1_post_turn_tagger.py`, `custom_agents/context_engine/ambiguity_router.py`, `storage/conversation_repository.py`, `custom_agents/conversation_runtime.py`, `custom_agents/sdk/strands/turn.py`):**
  - *Fail-open reflex client (`llm.system1`):* Strictly optional non-reasoning
    model tier (`enabled: auto|on|off`, `provider`, `model_id`,
    `timeout_ms=500`, `post_turn_timeout_ms=2500`,
    `worker_compression_timeout_ms=2500`). Never required at startup or for
    turn completion, always sets `cache_config=None`, refuses
    mandatory-reasoning model families (`o1`/`o3`/`o4`, `deepseek-r1`, `qwq`)
    and unexpected streamed reasoning chunks fail-open, logs fallback-rate
    warnings, and skips System 1 completely whenever a person uses `/auth model
    me`, a personal model bundle, or personal-key isolation
    (`may_use_team_keys=False`) so user data never leaves to a team-configured
    reflex model.
  - *Additive `conversation_turn_tags` metadata and zero-LLM structural tagging:*
    Adds backward-compatible columns `scope_kind` (`'personal'`, `'task'`, or
    `'team'`), `tag_kind` (`'structural'`, `'semantic'`, or `'manual'`),
    `from_tainted_turn`, and `signal_flags_json` with SQLite and PostgreSQL
    parity (upgraded in place on store open, cleaned up by history cleanup and
    retention, and held/restored/deleted on person departure). Turn tagging is
    scoped by interaction class: `human_lead` turns receive deterministic
    catalog-backed structural tags (`scope_kind='personal'`) across the eight
    prefixes `repo:*`, `pr:*`, `issue:*`, `obj:*`, `sched:*`, `kb:*`,
    `worker:*`, and `tool:*` plus async semantic tagging; `lead_worker` turns
    receive deterministic structural tags (`scope_kind='task'`) on terminal
    delegated task outcomes only (linked onto the parent conversation turn);
    and `worker_peer` and `system_automation` turns skip personal tagging
    completely. Turn-signal flags from System 1 triage persist on the reserved
    `__turn_signals__` carrier row (`tag_kind='semantic'`,
    `status='signal_meta'`, absent when System 1 does not run, and excluded
    from user-facing tag listings and topic searches), ranking
    `manual > structural > semantic` and treating `ORIGIN_UNKNOWN` as tainted.
  - *Off-critical-path async System 1 post-turn tagging and inline fallback:*
    After durable `human_lead` turn finalization returns without blocking
    delivery, a bounded per-agent worker (`System1PostTurnTagger`, bounded by
    `llm.system1.post_turn_timeout_ms`, default 2,500 ms) asynchronously runs
    System 1 semantic tagging and chatter triage (scrubbing secrets on bounded
    excerpts before any model call and cancelling cleanly on shutdown). On
    substantive turns it writes active semantic tags and carrier triage flags;
    when System 1 marks a turn `is_ephemeral_chatter=true` with `tags=[]`, no
    active semantic tags are written and only the `__turn_signals__` carrier
    row (`status='signal_meta'`) records the triage flags. When System 1 is
    off, skipped for personal-model isolation, or fails/times out, the runtime
    falls back seamlessly to optional `lead_inline` semantic tags from
    `AgentTurnDecision.turn_tags` (workers always coerce `turn_tags` to `None`).
  - *Conditional off-lane Layer-4 ambiguity router:* Before TeamLead invokes
    the main model on a verified-person top-level turn, `ambiguity_router`
    bypasses System 1 in 0 ms when explicit thread reference chips are
    attached, the turn answers a pending clarification question, the task is a
    resumed turn, the message matches the active topic deterministically, no
    background effort/thread/dormant-topic candidates exist, or System 1 is
    disabled/isolated. Any other verified-person first-turn message with
    background candidates (including standalone messages that do not match the
    active topic) gathers bounded post-epoch turns, active topic checkpoint
    (`TopicState.goals` / `TopicDecision.value`), and person-scoped effort
    labels (`WorkLedger` / `ScheduleStore`) off the task storage lane and calls
    System 1 within `llm.system1.timeout_ms` (default 500 ms, failing open on
    timeout). When matched, it emits an advisory
    `<ambiguity_router_hint read_only="true">` block solely in Layer 4 (keeping
    Layers 1–3 byte-identical with `diverged_at=none`, degradable via
    `overflow_recovery.degrade_sections`, and durably propagating monotonic
    taint only when the rendered hint incorporates tainted context).
- **Verification:** `tests/test_message_contract.py`,
  `tests/test_system1_client.py`, `tests/test_conversation_turn_tags_schema.py`,
  `tests/test_structural_and_post_turn_tagging.py`,
  `tests/test_ambiguity_router.py`,
  `tests/test_worker_response_system1_compression.py`,
  `tests/test_ambient_live_efforts.py` (including real `UniversalAgent`
  TeamLead verification), `tests/test_thread_reference_cards.py`,
  `tests/test_tool_presentation_budget.py`, `tests/test_turn_provenance.py`,
  `tests/test_storage_dialect_and_codecs.py`, `tests/test_gateway_website_app.py`,
  `tests/chat_thread_references.test.mjs`, `tests/chat_submission.test.mjs`,
  `tests/chat_send_retry.test.cjs`, `tests/web_chat_thread_sync.test.cjs`, and
  `tests/test_web_chat_thread_references_browser.py` (`RUN_CHROMIUM_TESTS=1`).

### Volatility-Tiered Context Assembly and Cache-Stable Memory Hydration

- **Volatility-ordered prompt assembly (`custom_agents/context_engine/default.py`, `custom_agents/sdk/strands/turn.py`):**
  `DefaultContextEngine.assemble()` orders context sections strictly from least
  volatile to most volatile so prompt prefixes stay stable across turns and
  inner-loop model calls without changing any security or verified-person
  boundary:
  1. **Agent-static system prompt** (`system_prompt`, passed separately to Strands).
  2. **Stable team/person context and stable memory** (`AssembledContext.stable_prompt`,
     `volatility="stable"`): `workspace_user_context`, `instance_delivery_context`,
     `team_routing_context`, `person_role_context`, and hydrated memory plugins
     declaring `volatility = "stable"` (`coremem`, `usermem`), frozen per epoch
     and delivered per call in `system_prompt_content` alongside Layer 1 when
     prompt-cache middleware is active.
  3. **Native conversation history** (`AssembledContext.history_messages`,
     `custom_agents/context_engine/native_history.py`): append-only alternating
     `(user, assistant)` Strands messages rebuilt deterministically from SQL
     (`conversation_task_links` and `conversation_context_epochs`), starting with an
     optional leading frozen Epoch Checkpoint followed by immutable uncompacted
     turn pairs (fenced user/unfinished previews and plain assistant answers).
     Because turns never rewrite from full to summary as new turns arrive, the
     conversation prefix stays byte-identical across turns, restarts, worker
     handovers, and parallel threads while preserving verified-sender and
     owner-isolation boundaries.
  4. **Per-turn dynamic tail and current request** (`AssembledContext.dynamic_prompt`,
     `volatility="turn"`): `execution_digest`, `task_history`,
     `task_clarifications` (focused turns), `earlier_turn_work`, the trailing
     Active Working Brief (when applicable), turn-dependent memory recall
     plugins (`domain_topic_recall`, `knowledge_recall`), `request_time_context`,
     `request_conversation_context`, `tool_setup_context`,
     `changed_records_context`, `shared_work_context`, `work_ledger_digest`,
     `team_view_context`, `conversation_attachments`, `task_runtime_timing`,
     optional `context_preflight_warning`, `incoming_message`,
     `current_request`, and `provider_prompt_suffix`.
  All pending dynamic-tail texts are precomputed before history budgeting so
  `NativeHistoryProjector` reserves their exact token cost.
- **Tier decisions for runtime digests:**
  - `tool_setup_context` lives in the dynamic tail rather than the stable tier
    because `access_control.tool_setup_states.describe_states` orders tools by
    `changed_at_utc` and formats relative day labels (`worked today`,
    `worked N days ago`), both of which change when an account tool runs or a
    setup page finishes.
  - `changed_records_context`, `shared_work_context`, `work_ledger_digest`, and
    `team_view_context` are per-turn live state and stay in the dynamic tail
    with their retry-safe post-invocation cursor commits preserved.
- **Two-block user message cache boundary:** When both `stable_prompt` and
  `dynamic_prompt` are non-empty, `LLMTurnExecutor._build_strands_prompt_input`
  emits the first user message as separate content blocks
  (`[{"text": stable_prompt}, {"text": dynamic_prompt}, *image_blocks]`,
  appending any multimodal note to `dynamic_prompt` so `stable_prompt` stays
  byte-identical) and records the trailing block count in
  `invocation_state["prompt_cache_dynamic_trailing_blocks"]`. Inside the
  prompt-cache middleware (`custom_agents/context_cache_diagnostics.py`),
  `effective_dynamic_trailing_blocks` forwards that trailing count only while
  the latest user message is still the initial two-block prompt message (exact
  first-block match with no `toolResult` blocks) and uses `0` for its own count
  once any `toolResult` message follows, combining with any higher incoming
  `context.dynamic_trailing_blocks` via `max(...)` so outer Strands middleware
  trailing counts are preserved; cache-point providers (Anthropic, Bedrock,
  LiteLLM Claude routes) therefore place the managed conversation cache point
  after the stable block on the first call of a turn and at the end of the
  latest `toolResult` message on every subsequent inner-loop call within the
  4-cache-point budget. Placing the single conversation cache point after the
  stable block (`S` tokens) rather than at the end of the initial message
  (`S + D` tokens) saves roughly `1.15S + 0.25D` input-token equivalents on
  single-call turns at 5m TTL (`1.90S + 1.00D` at 1h TTL) when `S` hits cache,
  while multi-call turns pay roughly `+0.90D - 1.15S` at 5m (`+0.90D - 1.90S`
  at 1h) because the second call writes `D`; the runtime keeps the boundary
  enabled and records separate `stable_boundary` telemetry (`stable_block_tokens`,
  `dynamic_block_tokens`, `model_calls`, and estimated net delta vs
  end-of-message placement) so real traffic can be measured before altering
  the default.
- **Out-of-band context manifest, prefix-divergence tracking, and cache cost telemetry (`custom_agents/context_cache_diagnostics.py`):**
  - `DefaultContextEngine.assemble()` attaches a privacy-safe `ContextManifest`
    to `AssembledContext` with per-layer token budgets (`agent_static`,
    `stable_context`, `history`, `dynamic_tail`),
    `stable_block_tokens`, `dynamic_block_tokens`, and `included_count`,
    `omitted_count`, `degraded_count`, and `offloaded_count`. Manifest data is
    never inserted into prompt text; `DefaultContextEngine.post_invocation()`
    updates `offloaded_count` from `tool_result_budget_events` and logs
    `event=context_manifest`, and `ContextLifecycleRecorderPlugin.assemble()`
    records the summary counts.
  - `register_prompt_cache_middleware` registers an `InvokeModelStage.Wrap`
    middleware in `custom_agents/strands_agent_builder.py` that computes the
    privacy-safe scope+prefix `prompt_cache_key`, runs a thread-safe bounded
    `PrefixDivergenceTracker` keyed per `(scope_hash, lane_key)` so concurrent
    lanes for the same person stay isolated without adding the lane key to the
    provider cache key or logs (reusing shared SHA-256 helpers with
    `custom_agents/context_debug_dump.py` and memoizing per-message digests
    across inner-loop calls so hashing stays linear in newly appended
    messages), logs `event=prompt_cache_prefix_check` with
    `diverged_at` (`none|model|tools|system|messages`) plus message and block
    divergence indices and zero private text or raw person identifiers, clones
    `context.model` per call with the scoped `CacheConfig` (leaving shared
    model instances untouched across concurrent lanes), and applies one-step
    TTL fallback (`event=prompt_cache_ttl_rejected`) if a provider rejects
    `ttl="1h"`.
  - `compute_cache_cost_telemetry` extends turn telemetry in
    `custom_agents/sdk/strands/turn.py` (`event=prompt_cache_turn_telemetry`
    and `TelemetryTurnRecord.metadata["prompt_cache"]` / `["context_manifest"]`)
    using Strands' numeric inclusive/exclusive check
    (`input_tokens + output_tokens == total_tokens`) over LiteLLM's offline
    bundled price table (zero network fetches; USD fields degrade to `None`
    when pricing is unavailable) to report `effective_input_tokens`,
    `cache_hit_ratio`, `cached_cost_usd`, `uncached_equivalent_cost_usd`,
    `estimated_cache_savings_usd`, and the `stable_boundary` estimate.
- **Plugin-declared volatility and deterministic domain-grouped memory (`custom_agents/memory_plugins/`):**
  `BaseHydrationPlugin` declares `volatility: Literal["stable", "turn"] = "turn"`,
  propagated through `MemoryHydrationSection` and `ContextSection`. Unknown or
  custom plugins default to `"turn"` so query-dependent output can never
  invalidate the stable prefix regardless of configured `priority`. `coremem`
  and `usermem` declare `"stable"` and render facts in deterministic
  `(domain_group_key, memory_id, fact_uuid)` order (preferring normalized
  `metadata["domain"]`, then `metadata["category"]`, then the first sorted
  normalized tag, with untagged facts following by `memory_id`) without
  printing raw tags or metadata values into the prompt.
- **Frozen Layer-2 epoch snapshots and bounded deltas (`custom_agents/context_engine/layer2_snapshot.py`):**
  Layer-2 stable context (workspace/routing/role context and domain-grouped
  `coremem`/`usermem`) is canonically frozen per conversation epoch
  (`base_snapshot_sha256`, `base_snapshot_json`, `delta_rev`, and `deltas_json`
  on `conversation_context_epochs` in SQLite and PostgreSQL). On the first turn
  of a conversation, the runtime creates an initial `conversation_context_epochs`
  row (`trigger="snapshot_init"`) that holds the frozen Layer-2 snapshot until
  the first compaction. Routine mid-epoch additions or edits
  append bounded Last-Write-Wins `<context_delta rev="k">` entries without
  breaking the cached Layer-2 prefix; Layer-1 system instructions tell the model
  that newer `<context_delta>` revisions override earlier frozen facts. Explicit
  memory deletion or retraction, person departure, delta-cap overflow, or a
  batch compaction immediately forces a clean snapshot rebake so retracted rules
  physically disappear from the frozen snapshot.
- **Clarity-capped watermark batch compaction, topic-keyed checkpoints, Gate-1 verification, and warm compaction (`custom_agents/conversation_compaction/`):**
  `watermark_policy.py` replaces 1-turn sliding compaction with batch compaction
  triggered when active conversation history crosses a clarity ceiling (24K–32K
  tokens for smaller/local models, 40K–48K tokens for frontier models, adjusted
  by `workload_profile`: `chat`, `objective`, `coding`, `research`, or `operations`). The default
  compactor (`llm_summarizing`) produces structured topic-keyed checkpoints
  (`topic_states_json` via `custom_agents/context_engine/topic_state.py`) and
  falls back automatically to a conservative deterministic heuristic merger
  when no model is configured or the model call fails or times out; the
  heuristic preserves per-topic decisions across interleaved topics, clears
  explicitly cancelled next steps and `Correction:`-superseded assumptions, and
  records unconfirmed prose claims without fabricating confirmed facts. Before
  committing a successor epoch via compare-and-swap (`commit_context_epoch`),
  `gate1_verifier.py` deterministically verifies cited `turn_index`, `task_id`,
  `attachment_id`, `artifact_manifest_path`, and visible `memory_id` entries
  against authoritative stores (stripping fabricated citations and recording
  `quality_degraded=True` on degradation or fallback). On cache-capable
  interactive routes where every batch turn appeared in the live request prefix,
  warm compaction reuses the exact live prompt prefix with tools disabled to
  emit the checkpoint JSON in one cached call, and rebakes the Layer-2 snapshot
  in the same cache-bust boundary.

### Hierarchical Knowledge Base Topics and Frozen Layer-2 Knowledge Catalog

- **Hierarchical topic paths (`knowledge_base/text.py`, `storage/knowledge_repository.py`):**
  Every knowledge page and pending team contribution carries an optional
  normalized hierarchical `topic_path` (`""` for uncategorized pages, or up to
  4 slash-separated lowercase segments below the space prefix such as
  `team/engineering/deployment/nats`).
  The additive `topic_path` column is backfilled on SQLite and PostgreSQL
  schema setup and carried in `team_transfer` knowledge exports (v3 with
  automatic v2->v3 upgrade). `knowledge_search` accepts an optional
  `topic_path` filter so agents can search strictly within a topic subtree,
  `knowledge_write` / `knowledge_propose_team_change` accept optional `topic_path`,
  page topics are preserved across publish, revert, and merge, and Web Chat
  exposes topic badges and topic filtering.
- **Frozen Layer-2 Hierarchical Knowledge Catalog and `<kb_delta>` (`custom_agents/context_engine/kb_catalog.py`, `layer2_snapshot.py`):**
  Instead of running a volatile per-turn keyword recall over the knowledge base
  when the catalog is active, Layer 2 freezes a deterministic two-level
  overview (`space -> topic bucket -> top pages`) wrapped in a structural
  read-only fence (`<knowledge_catalog read_only="true">...</knowledge_catalog>`)
  built from unbounded `GROUP BY` topic counts (`count_catalog_topics`) and
  deterministic non-recency page ordering (`list_catalog_entries`). Snapshots
  hash only rendered metadata `(reference, topic_path, title, summary_sha256)`
  and exact topic counts—never `revision` or `updated_at_utc`—so body-only
  edits keep the frozen prefix byte-identical with zero delta noise. Mid-epoch
  page additions, renames, topic moves, or summary edits append bounded
  `<kb_delta>` entries; page deletions, archives, and reverts invalidate
  affected Layer-2 snapshots in the same transaction (skipping saved Ask pages
  which are excluded from the catalog). Configured under
  `agent.knowledge.catalog` (`enabled`, `token_budget` 2000–6000 scaled down
  on <=64K windows, `max_expanded_pages`, `max_summary_chars`).
- **Structural recall-loop fences and retired legacy `memory_graph` subsystem:**
  Memory hydration and KB catalog sections are wrapped in explicit read-only
  XML fences (`<recalled_memory read_only="true">`,
  `<knowledge_catalog read_only="true">`) with inner closing-tag neutralization
  so recalled text can never escape its fence or feed back into memory writes.
  The legacy `memory_graph` subsystem and `sqlite-vec` extension plumbing are
  retired; `storage/history_cleanup_repository.py` and `storage/manager_retention.py`
  retain conditional `table_exists` cleanup guards for upgraded 0.10.x databases,
  and SQLite history cleanup empties any residual `memory_graph_vector*` metadata
  and shadow tables directly in-transaction (and when finishing pre-upgrade orders
  that journaled `case_memory_ids`) without loading `sqlite-vec`.

### Per-Turn External-Content Provenance and Memory Review Anti-Poisoning

- **Durable per-root-task provenance taint (`custom_agents/turn_provenance.py`, `storage/conversation_repository.py`):**
  A default-external tool classifier marks every tool call external unless it
  appears on an explicit trusted-internal allowlist (and unwraps
  `inspect_tool_result_artifact` manifests back to their originating
  `tool_name`). `TurnProvenanceHook` runs ahead of `tool_result_offloader` and
  persists per-root-task taint durably in `task_provenance_taint` (cleaned up
  on history cleanup, person departure, and 90-day retention). Store read
  errors fail closed so an unreadable taint row is treated as tainted rather
  than trusted.
- **MemReview anti-poisoning and hard `memory` write/undo gate (`custom_agents/memory_review_runtime.py`, `custom_tools/providers/memory.py`):**
  `MemReviewAgent` receives only person-authored turns before the earliest
  tainted turn in the review window (omitting post-taint assistant replies and
  summaries) with all structural recall fences stripped so recalled facts and
  external web/tool text cannot be recycled into permanent memory. At the
  tool boundary, `memory` writes (`add`, `replace`, `delete`) and `undo` from
  `MemReviewAgent` enforce a hard provenance gate requiring a valid
  `review_job_id` and `source_turn_index`, grounding new or replacement text in
  the cited person-authored turn, verifying target-fact overlap on `replace`,
  and checking `event_id` scope, overlap, and taint on `undo`.
- **Pre-compaction memory-review enqueueing and `clear_summary`:**
  Before batch compaction compresses uncompacted turns, a bounded,
  deduplicated, fail-open pre-compaction hook enqueues a memory-review job for
  the turns about to be summarized so durable user preferences are captured
  before raw turns leave active context. `memory(action="clear_summary", ...)`
  clears an unwanted `summary_text` on an active fact and records
  `summary_declined_sha256 = sha256(fact_text)` in the same transaction
  (invalidating Layer-2 snapshots without altering `fact_text`,
  `updated_at_utc`, or `record_digest`) so future review runs do not
  re-summarize unchanged text.

### Oversized Worker-Response Offloading, Coding Workload Profile, and Bounded Read-Only Sub-Agent Inspection

- **Automatic offloading of oversized delegated worker responses (`custom_agents/worker_response_offloader.py`, `custom_agents/task_message_runtime.py`, `custom_tools/providers/work_ledger.py`, `custom_tools/tool_result_artifact_tools.py`):**
  Before a completed delegated worker's `task_response` text enters TeamLead's
  prompt context, `_handle_task_response` runs an exact UTF-8 byte pre-check
  and off-event-loop token check against the worker-response inline budget
  (default 6,000 tokens; when `max_tool_result_tokens_per_call` is set,
  `min(6000, max(2000, cap // 2))`). Responses above the threshold are saved
  into `state/tool_results` and registered in `ArtifactRepository` with owner,
  team, task, and durable taint provenance metadata (with objective references
  transferred on `release_task_artifacts` when an active Objective links the
  parent task via `related_task_ids`); TeamLead receives a compact summary
  plus the artifact handle readable via `inspect_tool_result_artifact`
  (including across tasks within the same objective for the verified person).
  When `llm.system1` is active and the parent owner is verified (or confirmed
  ownerless system work with no person named in metadata, never bypassing
  `/auth model me` or personal-key isolation), `_maybe_offload_subtask_answer`
  runs off-lane System 1 executive compression
  (`compress_offloaded_worker_response_async`, bounded by
  `llm.system1.worker_compression_timeout_ms`, default 2,500 ms) **after** the
  raw artifact is already saved, and `_handle_task_response` commits the
  digest, parent task taint, and subtask terminal transition
  (`try_transition_task_state`) in one serialized task-lane operation (checking
  terminal/cancellation eligibility before writing, and writing answer and
  taint before the terminal transition so a failed write leaves the subtask
  redeliverable while concurrent writers cannot interleave). The formatted digest
  (`summary_mode: "system1_executive_digest"`, structurally fenced with
  `<worker_response_digest>` and monotonic `untrusted_external_content="true"`
  plus parent task taint propagation whenever the worker response was tainted)
  preserves `Outcome`, `Blockers`, and `Open questions` ahead of `Key findings`
  and `Files/artifacts`, trims lowest-priority items first within its token
  budget with explicit `Omitted for length` counts (including shortened-item
  ellipsis and counts) and coverage notes, and falls back seamlessly to the
  deterministic head+tail preview on timeout, invalid output, disabled System
  1, or personal-model isolation. `WorkLedger.result_answer`
  retains the verbatim answer so `forward_subtask` delivers the full worker
  output to the person without loss even after artifact retention cleanup,
  while `inspect_work_ledger` bounds its returned text view.
- **Coding workload profile (`custom_agents/coding_workload_profile.py`, `custom_agents/context_engine/_git_workspace.py`, `custom_agents/context_engine/coding_brief.py`, `custom_agents/context_engine/default.py`, `custom_agents/filtered_tool_result_context.py`):**
  - *Definition-driven selection:* Coding-specialist detection keys on an agent
    definition declaring `workload_profile: "coding"` (as the built-in
    `CodeWritingAgent` bundle does, with an exact `CodeWritingAgent` fallback
    when constructed without a catalog definition) rather than agent-name
    substrings, avoiding false matches on similarly named non-coding agents.
    Per-agent overrides (`agent_types.<Type>.agent.conversation_compactor.options.workload_profile`)
    and `CONTEXT_COMPACTION_WORKLOAD_PROFILE` take precedence over
    auto-selection; a team-wide default `"chat"` does not opt out coding
    specialists.
  - *Memory review scoping:* Post-turn, pre-compaction, and stale-conversation
    `MemReviewAgent` enqueueing skip turns belonging to non-lead coding
    specialists (`is_coding_worker_for_memory_review`, keyed on specialist
    identity rather than the team-wide compactor profile so a team-wide
    `coding` compactor setting never silences non-coding workers).
    Person-facing TeamLead turns continue queuing normally; direct
    person-to-coder turns are skipped without consuming stale-conversation
    review quota.
  - *Pure-Python Layer-4 coding brief:* On `coding` turns (including delegated
    coding turns), `DefaultContextEngine` appends a bounded, content-fenced
    `CODING WORKSPACE STATE` block to Layer 4 without modifying Layers 1–3 or
    spawning subprocesses. It discovers the repository from recorded in-scope
    `shell` `work_dir` / edited-file paths (walking upward within
    `WorkspaceScope.roots`, stopping at `scope.home`), reads `.git/HEAD`, loose
    and packed refs, worktree `gitdir`/`commondir` pointers (refusing any path
    outside `WorkspaceScope.roots`), and bounded v2/v3 `.git/index` stats
    (skipping submodules, v3 skip-worktree/intent-to-add flags, and absolute
    paths, and noting partial scans above 2,000 entries). It also summarizes
    capped task-edited files (keeping `python_env` writes scoped to
    `python_envs/<env_name>/...` or their own default-env label) and recent
    shell/`python_env` verification outcomes (preserving late test/lint runs
    past the 40-call turn-note limit) while reserving soft-limit warning
    headroom and falling back to the ordinary working brief if combined output
    would overflow.
  - *Batched hysteresis clearing:* `FilteredToolResultConversationManager`
    receives `workload_profile` as an explicit keyword argument and, on
    `coding` turns, clears stale already-seen tool results in coarse batches
    above the coding clarity ceiling (configured under
    `agent.inner_loop_context.coding_clarity_clearing`: default 56K -> 32K for
    models with windows above 64K; 30K -> 18K for windows at or below 64K) via
    the existing `_reduce_for_pressure` / `_aggressively_reduce_tool_results`
    path with a minimum net-savings guard and high-water cooldown. Unseen tool
    results and recent messages are never mutated, and prompt-cache prefixes
    remain byte-identical between batches. Native Anthropic
    `clear_tool_uses_20250919` is intentionally kept disabled because the
    installed Strands SDK strips `context_management` before requests are sent.
- **Bounded disposable-context read-only sub-agent inspection (`custom_agents/readonly_inspection_subagent.py`, `custom_tools/readonly_inspection_tools.py`, `fn:readonly_inspection`):**
  Every agent holds `inspect_with_subagent` (`fn:readonly_inspection` in
  `agent_runtime`; excluded from `run_tool_script` via `SCRIPT_EXCLUDED_TOOLS`).
  It runs a short disposable Strands `Agent` inside the caller's turn on the
  same event loop (no NATS messages, no push consumers, and no new processes),
  exposing only the intersection of `READONLY_SUBAGENT_ALLOWED_TOOLS` and the
  caller's held/offered read-only tools through thin `AgentTool` proxies backed
  by `tool_script_runtime.check_call` and `execute_call` with
  `SequentialToolExecutor` and atomic pre-await call-slot reservation. It
  selects the upkeep/fast model via the shared `build_upkeep_strands_model`
  helper (applying `resolve_upkeep_reasoning_effort` even when reusing the
  caller's default model and disabling prompt caching with
  `clone_model_without_cache_config`), invokes Strands through
  `invoke_with_tool_stop` on a child `ToolStopHandle` linked to the caller's
  stop signal, enforces hard step/tool-call/timeout/summary caps and a token
  budget with an 85% wrap-up threshold from real Strands per-step usage
  metadata (reserving ~15% and the final step for a compact cited summary, so
  the final summary step can exceed the nominal token budget by up to one step,
  or returning `status="partial"`), refuses recursion via a
  `ContextVar` guard, surfaces `readonly_subagent_usage` in turn telemetry
  metadata, and classifies inner calls consistently with `run_tool_script`
  while flushing durable external-content taint in `finally:` via
  `turn_provenance.record_durable_task_taint`.

### Backend-Neutral Reference-Counted Artifact Repository

- **Single-writer store and lock ordering (`storage/artifact_repository.py`):**
  SQLite and PostgreSQL parity across three tables (`artifacts`,
  `artifact_references`, `artifact_audit_log`) owned exclusively by
  `storage/artifact_repository.py` (all other repositories coordinate through
  exported `*_in_tx` helpers). Every transaction that touches both
  `conversation_threads` and artifacts acquires the thread lock before
  `ARTIFACT_REPOSITORY_WRITE_LOCK_KEY` (`7_302_211_559`). Artifacts record
  `owner_canonical_user_id`, `source_task_id`, `source_conversation_id`,
  `source_tool_name`, `source_tool_use_id`, `sha256`, `media_type`,
  `size_bytes`, and one of five retention classes (`transient`: 1 day,
  `session`: 7 days, `task`: `output_retention_days`, `objective`:
  `output_retention_days`, `durable`: never age-swept), enforcing verified-person
  owner isolation and recording state-change-only audit events pruned after
  180 days.
- **Live reference lifecycle across all five kinds:**
  - **`task`**: bound on tool-result offload (`TaskAwareWorkspaceStorage.write_artifact`)
    and conversation offload (`offload_large_text`); on task archive
    (`release_task_artifacts` -> `release_task_references_with_handoff`),
    active artifacts produced by the task are atomically handed off in one
    write transaction to any live durable Objective or Plan protecting that
    task before `(task, task_id)` is deleted.
  - **`context_epoch`**: bound in-transaction on `commit_context_epoch`
    (dropping inactive/purged citations with a warning) and released across all
    four epoch deletion paths (cap pruning, history cleanup, turn-batch
    deletion, and legacy epoch retention).
  - **`objective`**: bound on `insert_objective`/`change_objective` (and
    received atomically on task archive handoff), moved atomically on owner
    rebind (`rebind_objective_owner_in_tx`), and released on terminal status
    (`satisfied`, `failed`, `cancelled`, `abandoned`, `deleting`, `deleted`) or
    deletion. **Bounded task protection rule:** `FINITE` and `LONG_HORIZON`
    Objectives protect all linked tasks (`created_by_task_id`,
    `promoted_from_task_id`, `recovery_task_ids`, and `related_task_ids`);
    `STANDING` and `RECURRING` Objectives protect `created_by_task_id`,
    `promoted_from_task_id`, `recovery_task_ids`, and only the **20 most
    recent** `related_task_ids` (`MAX_STANDING_OBJECTIVE_PROTECTED_TASKS = 20`)
    so older periodic run outputs fall back to normal retention cutoffs.
  - **`plan`**: bound on `save_plan` (and received atomically on task archive
    handoff), moved atomically on owner rebind (`rebind_plan_owner_in_tx`), and
    released on terminal status (`completed`, `failed`, `cancelled`,
    `abandoned`) or deletion. **Bounded task protection rule:** active Plans
    always protect `root_task_id`, `active_execution_task_id`,
    `source_task_id`, `recovery_task_ids`, plan-step task IDs, and plan-action
    task IDs, plus only the **20 most recent** `related_task_ids` so active
    Plans attached to standing or recurring Objectives do not retain periodic
    run outputs indefinitely.
  - **`memory`**: bound on pinned memory create/update/replace/undo and
    released on delete or when an edit removes the path.
  - **Durable crash repair:** `reconcile_durable_stale_references` runs
    team-scoped, keyset-paged single-transaction checks across all five kinds
    using durable database tables only (never treating "absent from process
    memory" as dead, and handing off finished task artifacts to live owning
    Objectives/Plans before dropping stale task references).
- **Concurrency-safe retention sweeps, recoverable deletion, departure holds, and history cleanup:**
  `saved_output_retention.remove_old_outputs` integrates the two-stage sweep
  (`active` -> `soft_deleted` -> recoverable grace -> `purged` -> root-anchored
  symlink-safe unlink via `old_file_cleanup.remove_artifact_output_path` ->
  `mark_artifact_files_removed` crash-retry confirmation), respecting
  `output_retention_days = 0`, the 7-day installation grace dry run (reporting
  uncapped tracked candidate counts and bytes), and failing closed on sweep
  errors. `conversation_repository` excludes protected artifacts and active
  per-conversation context epochs in SQL (with Python keyset filtering for
  escaped pre-upgrade non-ASCII paths so SQLite/PostgreSQL parameter limits are
  never exceeded). `inspect_tool_result_artifact` returns non-retryable
  unavailable/deleted errors for `soft_deleted`, `held`, and `purged` outputs
  without leaking across owners. Person departure holds artifacts in place
  without unlinking (`STATE_HELD`), restores them intact on `/user restore`,
  and removes files, rows, references, and person audit PII on hold expiry
  (leaving disabled users untouched). History cleanup purges only unreferenced
  outputs matching the cleaned-up conversation cutoffs or deleted tasks while
  preserving newer turns' outputs and Objective/Plan/Memory-referenced files,
  retrying failed unlinks cleanly.
- **Active Working Brief (`custom_agents/context_engine/working_brief.py`):**
  For multi-turn, multi-topic, or active-delta threads, the runtime persists a
  compact (~300–600 token) topic-scoped working brief per `(lineage_key,
  owner_agent_id)` in `task_working_briefs` (SQLite and PostgreSQL parity). It
  consolidates active `<context_delta>` overrides since `rev=0`, emits in the
  trailing uncached block so it never busts cached prefixes, survives waits and
  restarts, and is deleted when the task completes without auto-promoting
  ephemeral notes into `coremem` or `usermem`.

### Unified Dream Consolidation, Bi-Temporal Topic Graph, and Longitudinal Recall

Personal longitudinal topics across interleaved human-to-TeamLead conversations
are consolidated into a bi-temporal SQLite 3 / PostgreSQL 17 topic graph unified
with `MemReviewAgent` sweeps and post-compaction triggers, ranked identically
across both backends by a bounded per-person in-memory ranker, and surfaced via
a cache-stable Layer-2 Active Topic Map, Layer-3 compacted epoch breadcrumbs,
Layer-4 Top-3 decision micro-cards with retraction/supersession tripwires, and a
TeamLead-only read-only `recall_topic_history` tool.

- **Single-writer storage and canonical lock order (`storage/dream_topic_repository.py`):**
  SQLite 3 and PostgreSQL 17 parity across seven live tables
  (`dream_topic_threads`, `dream_topic_episodes`, `dream_topic_decisions`,
  `dream_topic_edges`, `dream_tag_aliases`, `dream_topic_cues`,
  `dream_index_version`) plus `dream_topic_held_rows` for person departure holds,
  and additive `conversation_task_links.dream_consolidated_at_utc` and
  `dream_episode_id` columns installed forward-only via `begin_schema_setup`.
  All schema rows carry `(team_id, scope_kind, owner_scope_key)` while runtime
  reads and writes enforce `scope_kind = 'personal'` fail-closed. Transactions
  follow the canonical acyclic PostgreSQL lock order:
  `PINNED_MEMORY_WRITE_LOCK_KEY` -> `KNOWLEDGE_WRITE_LOCK_KEY` ->
  `conversation_threads` (ordered ASC) -> `DREAM_TOPIC_WRITE_LOCK_KEY`
  (`7_302_211_560`) -> `ARTIFACT_REPOSITORY_WRITE_LOCK_KEY` ->
  `team_coordination`. Every decision statement and learned cue records its
  `source_conversation_id` and `source_turn_index`; bi-temporal decision state
  (`active` / `superseded` / `retracted`) is recomputed commutatively from
  surviving statement rows. `HistoryCleanupRepository` removes deleted turn
  indices, erases invalidated episodes, decisions, aliases, and learned cues,
  deterministically rebuilds surviving topics strictly from intact episodes (or
  deletes topics with zero intact episodes), bumps `dream_index_version`, and
  invalidates Layer-2 snapshots in one transaction. `PersonDepartureRepository`
  holds, restores, and purges all `dream_*` rows with zero residual rows after
  purge.
- **Word-only cue learning and unified per-person ranker (`custom_agents/dream_cue_learning.py`, `custom_agents/dream_recall_ranker.py`):**
  `dream_cue_learning` provides a linear-time O(N) credential redactor and
  high-entropy filter that harvests rare user-authored words strictly from
  untainted person turns into episode-anchored `dream_topic_cues`
  (`origin='dream'` or `'confirmed'`) with zero vector blending, so deleting an
  episode or source turn erases its learned words cleanly with exact score
  restoration. `DreamRecallRanker` keeps a bounded per-process LRU of up to 32
  active owners gated by `(generation_id, version)` from `dream_index_version`
  (preventing cross-process ABA staleness across purge and return), ranks topics
  identically across SQLite and PostgreSQL using pure-Python/NumPy BM25 plus
  optional pluggable int8 cosine similarity with Bayesian small-N shrinkage
  (`z_shrunk(cosine) + 0.055 * BM25`, falling back cleanly to lexical-only BM25
  when embeddings are absent), and enforces the Active-Topic Suppression Guard
  without a static emit cutoff.
- **Four-stage consolidation pipeline (`custom_agents/dream_consolidation_runtime.py`):**
  Runs deterministically and bounded (`max_turns_per_pass=40`,
  `max_seconds_per_pass=5.0`) during `prepare_memory_review_schedule` sweeps and
  deduplicated `HeuristicSlidingWindowCompactor` post-compaction hooks, with
  failure isolation so review scheduling and compaction never fail if Dream
  raises. Processes only verified completed `human_lead` turns, skips ephemeral
  chatter, filters out runtime structural tags (`tool:*`, `worker:*`,
  `sched:*`) so they never become topic keys, titles, tags, or attach signals,
  ranks explicit person headings and manual tags ahead of automatic tags (never
  displaying entity tags such as `obj:*`/`repo:*`/`kb:*` as topic titles;
  `repo:*` alone never attaches, `pr:*`/`issue:*` require a matching `repo:*`,
  `kb:*` requires distinctive subject overlap, and exact `obj:*` attaches),
  keeps same-conversation follow-ups in their conversation's topic identically
  across single-sweep and per-turn sweeps (reading newest-first conversation
  episodes via `list_episodes(..., order_by="newest")`, resolving each turn to
  its stored topic and loading that topic's decisions immediately, routing
  retractions and explicit `instead of <old>` / `from <old> to <new>`
  replacements first to the topic holding the named choice (preferring
  in-conversation topics sharing the turn's entity tag, then stored topics
  matching the turn's tag from earlier conversations, then remaining
  in-conversation topics, skipping entity-tag attachment only when routing moves
  to another topic or disjoint work so a topic's own first issue/PR/objective
  tag is retained), resolving entity tags without switching away from a current
  topic that already carries the tag and disambiguating prose-derived slugs that
  collide with disjoint same-repo or cross-repo issue/PR work (or
  cross-conversation issue-vs-PR in one repo), routing general replacements back
  to an older topic only when naming the old choice/topic or replacing a
  non-generic key after the current topic already has its own decision, and
  requiring >=0.70 coverage of a stored topic's title words before switching
  mid-conversation vs >=50% shorter-text coverage on opening messages while
  skipping word-overlap attach for scripts without a common-word list such as
  Arabic, Thai, or Hindi), resolves `merged_into_topic_id` redirects, verifies
  all
  cited conversation, turn, artifact, objective, knowledge-page, and schedule
  references via Gate-1 checks, applies explicit untainted merge directives
  chronologically inside `commit_episode_with_turn_guards`, propagates monotonic
  `external_content_tainted` (Dream does not directly write to `coremem` or
  `usermem` today; `can_promote_dream_to_pinned_memory` is pre-wired as a guard
  for any future promotion path), performs flag-gated non-rolling deterministic
  summary rebuilds from episode summaries (every `K=5` touches or on
  decision/open-loop/missing triggers; production MemReview and post-compaction
  entry points currently run strictly deterministically with
  `allow_llm_synthesis=False`, while optional model-written synthesis and
  fail-closed `/auth model me` isolation are reserved for an explicit
  synthesizer hook), and computes version-guarded ACT-R activation decay
  (`active <-> dormant`). Operators can disable Dream consolidation, Layer-2
  topic maps, cue learning, and recall via `agent.memory.dream.enabled: false`
  or `agent.memory.plugin_manager.enabled: false`.
- **Cache-stable Layer-2 topic map, Layer-3 breadcrumbs, and Layer-4 recall (`custom_agents/context_engine/dream_context.py`, `layer2_snapshot.py`, `native_history.py`, `thread_references.py`, `default.py`):**
  - **Layer 2 (`<dream_topic_map read_only="true">`):** For verified
    human-to-TeamLead turns only, selects the most active/recent untainted
    active topics within budget (~250 tokens, up to 15 topics) via recent SQL
    ordering and single-query batched decision loading, then sorts selected
    topics stably by `(epoch_inserted_seq ASC, topic_id ASC)`. Entries compare
    strictly by `(topic_id, title, active_decisions_sha256)` so routine touches
    and dormancy keep the frozen prefix byte-identical (`diverged_at=none`).
    Mid-epoch topic additions and non-retraction decision updates append compact
    `<topic_delta rev="k">` lines including `| NOW: <decisions>`, while topic
    deletion, merge, decision retraction, newly-tainted topics, person
    departure, or delta-cap overflow force an immediate clean rebake.
  - **Layer 3 (`conversation_context_epochs` breadcrumbs):** Post-compaction
    Dream consolidation persists `dream_breadcrumbs` (`topic_id`, `episode_ids`)
    into the compacted epoch's `rehydration_manifest`, projected by
    `NativeHistoryProjector` into the epoch header.
  - **Layer 4 (`<dream_recall_cards read_only="true">`):** On verified
    human-to-TeamLead turns within remaining headroom, renders up to Top-3
    compact decision micro-cards (suppressing topics already active in the
    current conversation) and narrow deterministic `[RETRACTED]` / `[SUPERSEDED]`
    tripwire badges read directly from `dream_topic_decisions` (excluding words
    still present in the active decision for the same key). Matching requires a
    distinctive structural match (preserving 2-character CJK/Thai tokens and
    exact title/tag matches while excluding multilingual common polite/function
    words and summary-only filler; tainted topics and tainted tripwires require
    a learned cue, exact full title containment, or shared distinctive title
    tokens covering >=50% of the title and at least two non-overlapping word
    units without double-counting overlapping 2-character pieces). Tainted cards
    omit `NOW:` with an `UNVERIFIED EXTERNAL CONTENT` fence, and
    `record_durable_task_taint` runs only after budget checks confirm the block
    is actually rendered.
  - **Dragged-thread confirmed cues:** When a verified person drags an
    authorized prior thread on an untainted TeamLead turn, `thread_references`
    harvests redacted rare user words into episode-anchored confirmed cues tied
    to `(source_conversation_id, source_turn_index)` so cleanup erases them
    cleanly.
- **TeamLead-only `recall_topic_history` and upgraded `search_past_threads` (`custom_agents/dream_recall_tools.py`, `custom_tools/providers/context_memory.py`):**
  `recall_topic_history` is registered as read-only under TeamLead-only
  `fn:conversations` and `READONLY_SUBAGENT_ALLOWED_TOOLS`. It enforces
  TeamLead-only private access and active person standing, resolves
  `merged_into_topic_id` redirects, returns bi-temporal decisions and episodes,
  computes per-resource authorized `'Changed since'` metadata deltas across
  explicitly linked conversations (checking for turns strictly newer than the
  topic's latest consolidated turn), objectives, knowledge pages, schedules, and
  artifacts (silently omitting missing, revoked, or foreign records), and
  propagates monotonic external-content taint through `turn_provenance.py` and
  `tool_result_offloader.py`. `search_past_threads` enriches results with
  matching Dream topic summaries and `dream_topic_ids` when available,
  propagating Dream topic taint monotonically.
