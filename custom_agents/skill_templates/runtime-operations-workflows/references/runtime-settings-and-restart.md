# Runtime Configuration, Settings Changes, Chat Cleanup, and Restart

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
key, rejected keys, MCP servers that do not load, and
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
over to a fallback model or ends with the model-timeout message. These limits,
`llm.request_timeout_seconds`, and the optional `llm.system1.*` reflex-tier
settings (`enabled`, `provider`, `model_id`, `timeout_ms`,
`post_turn_timeout_ms`, `worker_compression_timeout_ms`, which fail open when
unset or slow and are automatically bypassed for people using `/auth model me`
or personal-only keys)
are operator settings in the instance config (per type under
`agent_types.<AgentType>.llm` for request/stream/call timeouts), not runtime
settings. If a high reasoning effort keeps hitting the idle limit, tell the
person an operator can raise it.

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
