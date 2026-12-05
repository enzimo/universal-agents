# Universal Agents

This file is the top-level operating contract for agents working in this repo.
Keep it short, actionable, and stable. Project detail belongs in the project
reference docs such as `README.md`, `QUICKSTART.md`, and
`README_ARCHITECTURE.md`.

## 1. Change Process

Keep running instances working across upgrades. A release upgrades an instance in place from every earlier release of its own minor version and of the previous one (0.10.x opens what any 0.9.x wrote) and keeps what people saved: settings, people, access, memory, knowledge, schedules and history. Upgrades only go forward: upgrade steps convert what older releases wrote (stores add missing columns when they open, configuration files have versioned upgrade steps), so the running code reads only the current format, and no release has to open what a newer one wrote. When you replace a function, message, setting or stored format, still change every caller and remove the old one, with no fallback that accepts both. When something cannot carry over, such as work still running in an old format, startup says what to do instead of failing later, and people learn it before they upgrade: label the pull request `breaking-change` and say in its title what breaks and what to do first, because the generated release notes show only titles and the desktop app shows them, with a warning, before anyone can switch versions. Let me know whenever a change breaks something people or operators rely on. When a minor version ships, remove the upgrade steps for releases before the previous minor version.

### Communicate clearly with the user

- Apply plain language to all user communication: explanations, plans, progress updates, questions, error messages, UI labels, documentation, and completion reports.
- Before you start, say in a line what you're about to do; brief updates while you work help the user follow along. Close with a short recap that stands on its own — what you found, what you did, and what's next — so a reader who only sees the last message has the full picture.
- Lead with the goal or outcome. Say who is doing what, why it matters, and what the user needs to do, if anything. Describe concrete behavior instead of naming an abstract concept and expecting the user to decode it.
- Avoid jargon and engineering metaphors such as "surface", "landed", "envelope", "plumbing", and "wired up". Name the actual thing or action: "available tools", "settings page", "connected the scheduler to the worker", or "delegation boundaries". Choose words that explain the meaning in context; do not merely substitute another obscure term.
- Remove all mannered prose.
- Be precise about progress. Say "implemented", "tested", "committed", "merged", or "deployed" only when that specific step happened. "The fix landed" does not tell the user whether their running instance has changed.
- Use technical terms when they help the user understand or act. Explain unfamiliar terms on first use with a short definition or concrete example. Include exact code or configuration names when needed to locate something, alongside a plain-language explanation.
- Explain blockers as a specific missing condition and a next step. For example: "The lead has no approved rules for granting workers tool access. It can prepare those rules for your review." Do not make the user translate an internal error or design the technical solution themselves.
- Keep sentences direct and focused. Break complicated behavior into understandable steps, preserve important distinctions, and omit implementation details that do not help the user assess the result or make a decision.

### Questions + Research, Impact, Design + Structure Outline, Implement

Follow the general **Questions + Research, Impact, Design + Structure Outline, Implement** pattern when asked to create any new features or code for the user. Individual steps may vary in complexity and may require multiple iterations (loops) depending on the nature of the request.

Before making a change to an existing implementation, ask yourself why the current implementation exists the way it does. After you answer that question, go back and ask it again to see if you have missed anything. Trace the full extent of existing logic and consult any architecture documents so that you deeply understand the rationale and the impact of the changes you are about to make. In situations where the existing logic is complicated or touches many parts of the system, break down your implementation into multiple phases so that the impact of change in each phase is manageable, tracktable and well understood.

For trivial, low-risk, tightly scoped changes such as small doc fixes, obvious typo corrections, or similarly simple edits, agents may compress this process and proceed without waiting for explicit user acknowledgment between each stage. For all other changes, keep the full pattern and user verification steps intact.

After initial request, examine the repo and **make sure you understand the user's intent**. You need to show the user in your thought process that you have grasped the scope and intent of the request and thought through the design. Get back to the user with any additional questions that need to be asked (but don't pester the user if the task is straightforward). Then perform any additional research within the repo, as well as, online, until you have a good understanding of the impacts of the changes and clearly state them to the user. Present the user with a detailed **design** and a **structured outline** of the implementation and re-evaluate against prior stated impact to make sure the design has not changed the stated impact. Iterate with the user on any points of clarification or redesign. Make sure your understanding of the user's intent (and not just the mechanical nature of the change) is **crystal clear** before proceeding.

Determine whether confidence for this project should lean primarily on unit tests, integration tests, live tests, or a deliberate mix of them.

When the project is still being established, proactively recommend an appropriate testing emphasis based on the system's shape and failure modes. Favor stronger integration or live coverage when important behavior depends on external services, persistence, routing, async workflows, deployment wiring, or other runtime interactions that unit tests may not reveal well.

For each change, define a verification plan that matches that strategy. Generate the most relevant unit tests and any integration / live tests that thoroughly verify the new functionality where practical. Finally, implement the changes exactly as designed. Run the relevant tests at the end, to make sure the implementation is successful and behaves as intended, and document important coverage gaps when full automation is not yet feasible.

### Plan before acting
- For any non-trivial task, form a short execution plan and a verification plan before editing.
- Re-plan when new evidence invalidates the current approach.
- Prefer simple, durable solutions over clever patches.
- Git stashes are shared by every worktree. During parallel work, use commits or uniquely named patch files instead of git stash.

## Intent is king
- Make sure you execute to intent rather than to your written plan. If you find during implementation of the plan that it is drifting from the intent, stop and adjust your approach. Executing to intent is **paramount**. We must make sure to verify that the intent is clear and whenever there are deviations in code or plan, to communicate with the user to clarify intent and to change the plan + code to execute to intent.

### Fix root causes
- Treat recovered anomalies as defects to investigate, not acceptable outcomes.
- Do not stop at fallback logic if the underlying cause is still unknown.
- If a fallback must remain, keep it explicitly secondary, emit a warning with useful identifiers, and add tests that prove both the primary path and the warning path.
- If testing reveals unanticipated or cascading effects, do not just patch the first visible symptom and continue silently.
- Instead, document what changed, what failed, what secondary effects appeared, and what you believe the causal chain is, then present that report to the user for verification or correction before continuing with broader corrective changes.

### Verify before calling work done
- Do not mark work complete without evidence.
- Run the most relevant tests, checks, or realistic manual validation you can for the change.
- Run linting, compiler, static analysis or any other available tools and examine their output. Fix obvious bugs. When in doubt, ask the user for input on how to resolve issues before fixing.
- Compare expected versus actual behavior and resolve mismatches before finishing.
- Surface to the user any tests that are trivial or can be consolidated into a simpler set without losing much coverage. E.g. if you can remove 20% of tests but only lose 2% coverage, it's likely a good tradeoff.

### Keep documentation synchronized
- When behavior, architecture, configuration, or operator workflows change, update the relevant docs in the same change.
- After making code changes, always review whether the change affects any skill instructions or bundled skill resources. Update the applicable workspace skills, canonical shared skills such as `../ua-skills`, and tracked runtime skill templates before calling the work complete; if no skill adjustment is needed, make that an explicit completion-check decision rather than skipping the review.
- Remove stale instructions, dead compatibility notes, and obsolete knobs instead of letting them accumulate.
- Always document rationale for current architectural and implementation approaches when they are being written. Include enough detail so that future review of the architecture and code can map existing structure to rationale.

### Write code that is easy to operate
- Prefer clear, maintainable implementations over clever or highly compressed code.
- Actively identify opportunities for abstraction that replaces hard-wired implementation with flexible, modular and common components. Point out opportunities to consolidate code and generate sensible abstractions to the user as you find them, even if they are not directly related to current effort.
- Avoid hardcoding strings when the same string is being reused in code (e.g. in `equals` logic etc). Prefer a common string library that defines the string once and then reuses it across other code blocks.
- Follow existing project patterns unless there is a concrete reason to change them.
- Keep modules and functions focused; split work when responsibilities start to blur.
- Keep cognitive complexity low using the project guidance in `CONTRIBUTING.md`;
  treat the Complexipy changed-function report as an advisory review signal,
  and explain cases where protocol or state-machine complexity is intentional.
- Add comments to help a future reader understand intent, invariants, or function / intended behavior.
- Make failure paths observable with structured logging that includes enough context to diagnose production issues.
- Consider the larger scope when making changes and look for opportunities to optimize or consolidate code.
- Keep runtime behavior deterministic where practical.
- Avoid silent fallbacks or hidden repair logic; if the runtime has to compensate for anomalous input or state, log it clearly.
- Do not just write a patch to an issue without first understanding whether the patch only masks the underlying problem. Think deeply about **why** the problem exists in the first place and write code that addresses the root cause.
- Remove stale code, upgrade steps for releases no longer upgraded in place, and dead configuration when they no longer serve the current architecture.
- Keep tests aligned with real behavior, especially when changing persisted schemas, message contracts, or recovery flows.
- Review your implementation one more time critically after the original pass and before PR. Pay attention to edge cases or multi-step (e.g. circular dependencies, infinite resource blocks etc) failures. Fix any issues or edge-cases that you uncover.

### Work safely beside parallel agents
- Git stashes are shared by every worktree. During parallel work, use commits or uniquely named patch files instead of `git stash`.

### Writing Pull (Merge) Requests

- When writing a PR clearly state:
    - The observed problem, bug or requested feature
    - The proposed solution in words
    - The solution as implemented in code (high-level architecture)
    - The tests (unit, integration etc) created to validate the solution and to validate that the solution completely covers the requested wrok

- Do not include any extraneous information e.g.:
    - "Generated with Claude Code"

- Give every PR one size label when you open it, and change it when later pushes move
  the PR into another size. Count lines added plus lines deleted (`gh pr view <n> --json
  additions,deletions,files`), leaving out files a script writes, such as the message
  contract's `generated/` files, the generated `custom_messages/wire/` models and lock
  files:
    - `size:XS`: under 10 lines
    - `size:S`: under 50
    - `size:M`: under 250
    - `size:L`: under 1,000
    - `size:XL`: under 2,500
    - `size:XXL`: 2,500 or more

### Capture durable lessons in the right place
- Convert repeated mistakes or tricky repo-specific constraints into documentation, tests, or automation.
- Prefer reusable system improvements over one-off reminders in task output.

### Plan carefully to utilize any fitting existing facilities / libraries
- Do not reinvent a feature or process if it can be created with the help of existing functionality inside of the already-used libraries. E.g. For working with agents, always consult the strands sdk documentation first to see if it can be utilized when dealing with tools, turn taking, telemetry etc.

## 2. Project-Specific Guidance

### Core invariants
- This project is a NATS/JetStream-based multi-agent system built around the AWS Strands Agents SDK.
- Inter-agent communication must use structured Pydantic message models serialized as JSON. Do not introduce free-form agent-to-agent text channels.
- Use `logging`, not `print`, for runtime output.
- Durable work is pulled, never pushed (ADR-019, `custom_transport.nats_pull`): every durable NATS consumer is a pull consumer, and a worker asks for a task only while it can start it. Never add push consumers or deliver groups for work, or subscribe to NATS outside the transport adapter and the protocol 1 kernel (`custom_transport.protocol1`: `live` serves request/reply and event addresses, `state_records` watches key-value buckets); only the modules `tests/test_runtime_architecture_boundaries.py` lists (`NATS_CLIENT_MODULES`) use a raw NATS handle, and a served address answers only on the requester's own inbox (`custom_messages.wire.frame.answer_subject`). Workers for waiting delegated tasks are started by the worker pool controller (`custom_agents.worker_pool_controller`), not by a model (TeamArchitect may still start agents deliberately with `instantiate_agent`), and a delegated task is stopped at the worker holding it or withdrawn from its queue (`delegated_work_runtime.stop_delegated_task`).
- NATS runs strictly in operator mode with one scoped, short-lived NATS user JWT per process (`custom_transport.protocol1.nats_operator`, `docker.nats_service`, `installation_authority.process`): shared `NATS_USER`/`NATS_PASSWORD` login (and `_FILE` / `transport.nats_user` / `transport.nats_password` forms) is deleted and refused at startup (`runtime_settings.transport.reject_removed_nats_auth_env_vars`). Bundled servers run a `FULL` resolver with `resolver_preload` (`iat=1`) using 0600 operator/account/system keys in `InstanceLayout.trust_authority_dir`; external operator-mode servers hold only `nats-account-signing.json` (configured via `assistant_cli nats external-account-setup`) and wait `credential_lifetime_seconds + CLOCK_SKEW_SECONDS` on handovers. Hosts connect via two-phase bootstrap join cutover (`_INBOX.<runtime>.join` -> `_INBOX.<runtime>`) or valid persisted `nats-credential.json`, rotate credentials in-place via `NatsTransportAdapter.rotate_credentials`, and coordinate bundled-server revocations across processes through the signed `trust/nats-revocations.json` signal (`custom_transport.protocol1.nats_revocations_signal`, `PartitionService` with `credentials_enforced=True`). JetStream KV calls retry transient `NoRespondersError` during `$SYS.REQ.CLAIMS.UPDATE` account reloads via `custom_transport.protocol1.bucket_reads.retry_kv_no_responders`. Bundled NATS start-time storage room calculations share `custom_transport.jetstream_account.bundled_free_and_stored_needed` across `installation_authority.queues.QueueTopology._bundled_room` and `assistant_gateway.storage_capacity` so bytes already stored by streams are added back (`3/4 * (free + stored)` when `stored <= set_aside`, and `free > stored / 3` when `stored > set_aside`) instead of double-counted.
- Strands-exposed tools belong in the documented tool surface and should use the project’s established Strands tool patterns.
- Agent-run shell and Python commands must go through `custom_tools.code_sandbox` (or the person's own sandbox from `custom_tools.openshell_sandboxes`), and what a command reaches comes only from `custom_agents.code_access`: folder mounts from both sides' access, the network only when both sides hold internet access (`fn:internet`), and running outside the sandbox only at `full` on `code:unconfined` (jobs on host execution profiles too, `runtime_hosting.authorization.require_host_execution`). Never add a code-execution path that bypasses these. Landlock does not cover UDP, so every internal service must require credentials that sandboxed code cannot read, and no secret may appear on a process command line.
- Every callable operation needs a level in the tool catalog (`access_catalog`, `ua_definitions/access`); a new tool, broker action, CLI command or route adds its level in the same change, and unclassified operations need `full`. The broker must never run a CLI argument list other than the one `secure_tool_broker.cli_passthrough` checked.
- Derive every instance path from `runtime_settings.instance_layout.InstanceLayout`; never add a location setting. Agent tools resolve folders per task through `custom_tools.workspace_scope` (the person's folder plus shared `team/` and `agents/`); nothing under the root outside `workspaces/` is agent-reachable except read-only skill folders. Control files change only through typed services.
- Every agent-side file open goes through `custom_tools.file_access`; never open a path an agent named by name. Trusted code never follows links in agent-writable folders: broker and gateway code opens such files with `access_control.safe_open`.
- Folders are access targets (`access_control.folders`), named `team/…`, `agents/…`, `data/<name>/…` or `users/<folder>/…`, never by host path. Only its owner shares a person's folder or files, and only with other people (`assistant_gateway.file_sharing`); agent grants on it are refused. Folders outside the instance reach agents only as data folders that administrators register in the access store (`access_control.data_folders`), never through configuration.
- Access decisions go through the access service (`access_control.decisions.AccessService`, real Cedar): the agent side, then the person the task works for. Grants serve one person's work: the agent side counts only grants for the task's person (`GrantV1.for_person_id`; `None` only for standard grants, administrators' `--everyone` grants and system work), and a request for a person who holds the access is theirs alone to decide. Agents' restrictions and revocations stay inside the request and person they work for (`AccessRequests.restrict` stores the block bound to both; `AccessRequests.revoke` reaches only `in_agent_reach`); people's and administrators' blocks stay team-wide. Every agent function-tool call is decided by the one hook in `custom_agents.access_runtime`; broker actions and MCP calls by `secure_tool_broker.access_gate`. Do not add ad hoc admin, owner or role checks. Whose private records a request may touch is decided only in `access_control.ownership`, with the person from the verified authority token (`custom_agents.access_runtime.verified_person_id`), the signed-in session, or, for people's commands at the team services, the gateway's command token (`team_services.people.command_person`). People acting in the gateway's own controls are checked with `assistant_gateway.access_setup.PersonChangeCheck`. Who administers people (roles, owner implies admin, the last owner, blocking a person) is decided only in `access_control.people`; people stop access with blocks (`AccessRequests.block`), not the old emergency deny.
- A person's departure (disable, remove, restore) runs only through `assistant_gateway.application.person_lifecycle` and `people.set_standing` on `svc.team` (`team_services.person_standing`, gateway-signed administrator command token only, idempotent via `CommandOnce`, acting on the people copy, with single-owner startup and periodic departure sweeps); held data is moved, never copied, out of `workspaces/` (serialized across gateway and `team_services` via `PersonDepartureRepository.person_departure_lock`) and team schedules move to an administrator, never with the person.
- A person's chat transcripts and finished tasks are deleted only by person removal or by that person's own clean-up through TeamLead (`custom_agents.history_cleanup`): a plan staged for the verified person and applied with `apply_change` as the `history_cleanup` change of `fn:history_cleanup`, a tool with owner scope `person` (only that person holds and gives it, only to TeamLead for their own work, never handed on, and only they decide its reviews; `AccessService.person_owner`, `person_owned_refusal`), at once with their grant and otherwise after their Inbox approval, with a notice every time. The manager deletes its records and leaves an order in its database (`storage.history_cleanup_repository`) that the gateway applies to its own (`assistant_gateway.history_cleanup`), both bounded by the plan.
- Access follows the work (`AccessService.agent_grants`): an agent's access is its role's standard access, administrators' team defaults and its task's access, plus the lasting access of whom it works for: the team lead's per-person access (in all its work for that person, scheduled runs too) and, in a scheduled job's run, the schedule's (`SubjectKind.SCHEDULE`; a job run is a person's schedule a worker type runs, schedule id only from `task_identity.job_schedule_id`; lead-run schedules and system timers work like a person's request). Workers keep no lasting access for a person's work (`AccessService.worker_lasting_refusal`); a worker's task outside a job run gets what the team lead may hand on inside the decision (`AccessService.hand_on_for_task`); built-in system agent types come only from the release definitions (`access_control.system_agents`, read by `entities.agent_role_resolver`); "one task" is the person's request (authority token `bound_to.request_id`, `AgentPrincipal.work_id`). Access is a level on a whole tool, never one operation (blocks may name one; a block naming an operation the catalog no longer has blocks the whole tool, `access_control.stale_blocks`), and one entry per tool per holder and person's work (`access_control.grant_entries`): broader replaces narrower, removal takes the whole entry. Never add lasting worker grants, per-operation grants or a tool that gives agents access.
- Agents ask for access only through `request_access` (`access_control.requests`), and TeamLead proposes what nobody can hand on (new web API tools, grants, blocks, data folders, account links) only through `propose_access_change` (`access_control.proposals`, typed items, one administrator review): trusted code hands a worker's request down, for its task, when the team lead holds an automatic delegable grant covering it, otherwise a person decides in the gateway's access Inbox (`assistant_gateway.access_inbox`). The waiting task pauses with a local Strands interrupt, never a question to the requester, and resumes from the stored decision; `access.resolved` carries the person's decision to `team_services`, and `access.decision` carries the recorded outcome from `team_services` to the waiting task (it grants nothing the access service has not recorded). Agents never approve requests, and notices never grant anything.
- Access workflows (`custom_agents.access_workflows`) are a view over access requests and grant nothing: requests reach a step only through the `RequestWatcher` port of `AccessRequests` (the parent's step only through the shared verified authority token), a denied request closes its step, and the page decides through the access Inbox.
- Staged platform changes (runtime settings including SOUL.md and the roster, restarts, specialists, team skills, hosted MCP servers, managed execution services, SSH target enrollment and bounded SSH session delegation) are applied only through `apply_change` (`access_control.changes`, adapters in `custom_agents.change_approvals`). With authorization on, a person approves the exact plan digest in the Inbox and trusted code applies it once; agents never hold `full` on platform tools. The one exception is model choice (`custom_agents.model_choice`): a runtime settings plan that changes only an agent type's provider (one the instance is already set up for), model, reasoning effort or summary, context window, or image, audio and file input, is the `model_choice` change on `fn:model_choice`, which only administrators hold (`owner_scope: administrators`, Cedar `guard:admin-only-tools`); it applies at once (`held_access`) when TeamLead and the person it works for both hold it, and the person gets a notice; anything else in the plan, team-wide defaults, the request API mode, endpoints and credentials keep the Inbox review. `confirmed` is conversational agreement and counts only with authorization off. Change services describe and apply plans; they never decide authority.
- Brokered SSH (`runtime_hosting.ssh`, `runtime_hosting.ssh_network`, `runtime_hosting.ssh_credentials`, `secure_tool_broker.execution_ssh`) stays off by default (`execution_control.ssh.enabled: false`, gated by `execution_control.enabled`), enforces operator CIDR/domain/denied-host guardrails before probing or connecting, keeps all Sealbox keys, passphrases, `SSH_ASKPASS` helpers, ephemeral `ssh-agent` sockets, live sessions and exact secret scrubbing (`SessionSecretScrubber` + `redact_text`) inside the secure tool broker, re-checks `ExecutionAccessGuard` (activation, expiry, delegated agent/task, capability flags, immutable host-key digest, password-bootstrap latch) on every SSH action, preserves backward compatibility with operator-pinned `execution_control.ssh.targets` disk-key configs, and exposes admin-only review and fail-closed DB-first live revocation in **Settings → Tasks → Brokered SSH** (`assistant_gateway.execution_ssh`, checked only through `PersonChangeCheck`).
- Changes the gateway applies at the decision (file deliveries, access proposals) are `AccessRequests.appliers`: the applier re-checks the stored plan digest and the reviewer's authority and records the outcome with its effects so a failure leaves nothing applied; deciding them without their applier is refused.
- An agent's tool list follows its grants (`custom_agents.tool_sync`), never fixed tool groups or restart-to-attach; the catalog's `on_request` groups are shown only after the agent loads them for its task with `use_tools` (`custom_agents.tool_loading`), within the model's `max_tools_per_request`, and loading never gives access. Agent definitions name catalog tool ids as `default_tools` (`custom_agents.default_tools`); they grant nothing and, with authorization off, are the agent's tools beside its role's standard ones. Agents reach a missing tool with `find_tools` and `request_access`, and a service the catalog lacks with `propose_access_change`. An installed MCP server is the team tool `mcp:<name>` (tool set `mcp_servers`): installing it is an access-proposal item an administrator approves (`mcp_connections(action="propose")`, `access_control.proposals`, default rows in `access_control.mcp_servers`), its tools load before model calls, never at startup, from grants (with authorization off, from the records meant for the agent's type) through one loader (`custom_agents.mcp_server_tools`) that retries a server that does not answer only within `mcp.load_retry_window_minutes` and then tells administrators, and there are no per-agent-type MCP attachments or owner-only rules; never add them back.
- Treat system-managed schedule control state as a mandatory authorization boundary: the store changes it only with an exact `custom_agents.schedule_management` permit, and missing provenance is system/unclassified and fails closed. Agents change schedules through one path (`custom_agents.system_schedule_changes`): a person's own schedule changes after the per-call hook and the owner check, with no permit; a system-managed one is staged as the exact `system_schedule` change (platform `fn:system_schedules`) and applied only through `apply_change`, which rebuilds it, checks its digests and issues a `person_approval` (or `agreement`) permit. Objective tools use `held_access` permits, people's schedule and operational commands name their person only through the gateway's command token on `svc.team` and the team services decide their system schedule changes with the person's current roles (`team_services.schedules.SystemScheduleCheck`, the `PersonChangeCheck` rule, `system_schedule`), and scheduler maintenance and trusted runtime installation keep their own modes. Agent objective cascades never bypass this, and agents never forge gateway manager-control messages.
- Broker pages shown in Web Chat (`secure_tools.broker_pages`, `secure_tool_broker.page_view`, `assistant_gateway/onboarding_web/assets/broker_card.mjs`) are the broker's own page in a frame: the card view is always sandboxed without `allow-same-origin`, both in its response's Content-Security-Policy and on the iframe; the chat page never draws a credential form itself; the bridge sends only height and a finished or declined outcome and takes no messages; an address goes into a security header only through `broker_pages.policy_origin`.
- Route agent-authored new specialist creation and removal through `custom_agents.generated_agent_provisioning` (staged plans applied with `apply_change`); accept only behavioral fields and catalog tool ids as default tools. `authorization.enabled: false` must remain fully operational: the person's conversational agreement applies bounded settings, specialists and skills, without weakening local guards.
- Trust who a task works for only from its protocol 1 authority token or schedule run permit, checked by the one resolver `access_control.task_identity.resolve_task_identity` and `access_control.authority_verifier.AuthorityTokenVerifier`: the gateway signs people's tasks (root-task tokens, with `bound_to.id == task.task_id` and `bound_to.request_id == access_control.ownership.request_context_id(task, conversation_id=...)` covering task id, text, canonical `replied_message` from `custom_messages.contracts.replied_message_v1`, conversation id and files) and protocol 1 commands (command tokens) with its `gateway` host certificate key (`custom_transport.protocol1.authority_tokens`, `assistant_gateway.message_host`; no other process joins as that host), and the team services process (`team-services`, holding the `scheduler` role in its host certificate, `team_services.scheduler`) signs every scheduled run's token (`run_context.sign` on `svc.scheduler`, checking the claim against the asking agent's session and checking or binding `root_task_id` against `custom_agents.schedule_occurrences.expected_scheduled_run_task_id` for `claim_purpose == "claim"`) and one standing schedule permit per schedule (`run_permit_json`, read by `custom_agents.schedule_permits`; `custom_agents.scheduled_run_contexts` asks `svc.scheduler` only when no usable permit is stored; `verify_frame` refuses bare permits on the wire); no model-running process (lead or worker) holds a signing key. Task admission resolves identity strictly (`custom_agents.access_runtime.resolve_meta_identity_strict_async`, preserving `message_stored_at` for redelivery and takeover, never silently downgrading an invalid token to ownerless work) and enforces `access_control.ownership.task_request_access` (gateway tokens) and `access_control.ownership.scheduler_request_access` (scheduler identities) on every top-level request (`custom_agents.task_message_runtime`, `custom_agents.protocol1_work.decode_task_request_envelope`, `team_services.custody`); refused protocol 1 gateway submissions (`delivery.refused`, `reason="edge_not_allowed"`) close queued custody to `rejected` in `team_services.custody` and emit a failed `task.result` when `requester_target == "edge"` (agent-sent `task.request` refusals route `delivery.refused` back to the sending agent). Schedule creation from the gateway and agents runs through `schedules.install` on `svc.team` (`team_services.schedules`). Tokens name the person only by opaque `person_ref` and carry no roles; verifiers resolve the person's current standing and roles live from the team's people copy (`access_control.people_directory`, `AccessRepository.team_person_by_ref`; cached 30 seconds for permits; a disabled or removed owner's schedules do not run) and check the current revocations record; never trust person, team or role fields from message or request bodies. Stored 0.9 signed contexts and permits are converted once at the first start (`instance_upgrades.authority_tokens`), after which startup refuses the removed signing-key variables (`runtime_settings.security.REMOVED_SIGNING_KEY_ENV_VARS`). Every agent broker request (actions and MCP calls) goes through `secure_tool_broker.access_gate` in both authorization modes; each supervised process calls the broker with its own derived token (`access_control.caller_tokens`), and only the gateway reaches sign-in, credential and account-link forms.
- Credentials are chosen by account links (`AccountLinkV1` in `storage.access_repository`): per tool and owner (team or person), created by a person in the broker's labeled form. The team's account serves people only while the team shares that service (`access_control.account_sharing`, changed by administrators with `/accounts`); every place that picks or reports an account asks `TeamAccountSharing`, and GitHub, Google and the GitHub API are always personal. Agents never select credential keys, send credential placeholders, or carry binding references, and a link never grants access by itself. Tools with `account: personal_login` (`cli:github`, `cli:google`) run only under the task person's own stored sign-in (`/link <tool>`, the one command for every tool's account; sign-in tools are listed in `secure_tools.auth_methods.SIGN_IN_TOOLS`), never without a person; X (`cli:x`) uses the person's own browser sign-in first and the team's account link only as the fallback while the team shares X (it starts private), and its team app is an administrator's setting (`/auth x team_client`); gog runs in a fresh private home with an allowlisted environment (`secure_tool_broker.google_workspace`), and the team's Google OAuth client is an administrator's setting (`/auth google team_client`). No tool credential comes from environment variables; startup refuses the removed ones (`runtime_settings.security.REMOVED_TOOL_CREDENTIAL_ENV_VARS`). Temporary credentials (`secure_tool_broker.credential_expiry`, `secure_tool_broker.credential_capture`, `secure_tool_broker.janitor`) set or clear `expires_at` only through the person's secure form (`allow_expiry_change=True`), team transfer import, or `credential.capture_file` (file-only, required UTC expiry 5 minutes to 90 days ahead, person-scoped Sealbox only, never replacing a person-entered, external-source, or team key, deleting the source file after commit, checking the person's active account links fail-closed through `secure_tool_broker.credential_links` before commit and refusing pre-write (`capture_linked_field_mismatch`) when `field_name` does not cover every injection field of those links, re-reading links after commit to build `linked_tools` and the notice, and sending one Inbox notice — always when any active personal link uses the key (persisted atomically in `pending_capture_notices` and retried idempotently by `secure_tool_broker.janitor` if delivery fails), and otherwise unless `security_layer.credential_catalog.notify_on_agent_capture` is false); they never share a Sealbox record with another catalog key, are refused on every broker read path past `expires_at` before any janitor run, and are cleaned up (notice, link revocation, Sealbox deletion, catalog compare-and-delete, plus per-tenant Sealbox cleanup and tool setup re-checks) by the broker's single periodic janitor loop (`secure_tool_broker.janitor`); saves an agent starts never pass `allow_drop_stored_records=True` (set only by the person's submitted form, while team transfer import handles its own replacement cleanup) and never drop records of a person-entered, external-source, or team credential (`credential.capture_file` writes each capture to a fresh Sealbox record name and drops old records only when replacing that same person's own Sealbox-only agent capture via `allow_drop_captured_for_person`); agent-callable saves (`credential.collect` with `allow_submitted_secrets=False`, and `credential.register_existing_source`) refuse agent-submitted secrets, refuse keys bound by an active `AccountLinkV1` (`credential_linked_key_form_only`, failing closed with `credential_links_check_unavailable` when `access_gate` lacks a usable link store; deleting any credential via the broker form revokes active links first via `revoke_credential_links_before_delete`, and `account_links.create_link` holds `credential_key_lock`), refuse overwriting person-approved or non-matching-agent keys (`credential_replacement_form_only`, protecting metadata, secrets, and approval provenance), never let an agent name a stored record (`credential_record_name_not_allowed`: `item_id`/`item_name`/`sealbox_key` on `credential.collect`, `sealbox_key` and every Sealbox source on `credential.register_existing_source`, since the broker writes every Sealbox record itself, and any password-manager item another catalog key uses; a new agent key's Bitwarden item must not already exist), refuse Sealbox records referenced by any other catalog key (`temporary_only=False`), refuse `credential.collect` over an agent capture (`credential_captured_key_capture_only`, next step `credential.capture_file`), and over an existing unlinked agent-managed key preserve exact field names and secret/non-secret status per field (no field added, removed, or reclassified; only existing non-secret metadata values may change; every existing secret field either stays untouched when omitted — or keeps its exact stored password-manager references in `credential.register_existing_source` — or, in `credential.collect` only, rotates to a store-generated value on its stored record, never a registered `existing_source` field, with a rotated username-and-password record's username checked before the first write; any other change is refused pre-write with `credential_replacement_form_only`), while first registration of a new password-manager key keeps working and every agent catalog write records agent provenance (agent type, person) rather than person approval; agents cannot write team credential template overrides (`template.save_approved_variant` removed and refused, pre-form template writes removed, `save_approved_template_variant` requires keyword-only `verified_approval=True`, rejects caller `path` and built-in IDs, and reads/writes through `safe_open`/`write_private_file` without resolving target symlinks).
- Model provider keys belong to an endpoint address (`model_providers.endpoints`) and are stored in the broker's credential store (`secure_tool_broker.model_keys`, saved with `/auth model` only after a live test; onboarding and the team transfer store keys tested when first saved); the runtime gets them only through `custom_agents.model_keys`, which sends a key only to its own address. Their environment variables (`LITELLM_API_KEY` and others) override stored keys but never silently: the override is logged, reported to the broker by name and shown to people. A person's own key (`/auth model me`) is released only for a task whose verified authority token names them, never falls back to the team's key, and never triggers team-wide failover. Never hand a model object a fixed key; the key routes serve only processes that run agents, plus the gateway for the xAI key Grok voice uses, and never agent tools. Onboarding hands typed model keys to the store, never to `team.env`. Whether a person's work may use the team's keys and a person's own model live in `access_control.person_settings` (access store): the broker refuses team keys (environment overrides included) for people without them, and a person's own model is swapped in per turn by `custom_agents.person_model_runtime`, never written into the agent's model fields.
- A team moves to a fresh instance (another machine, or a jump the in-place upgrade does not cover) only through the team transfer (`team_transfer`): each version exports its own state into versioned sections with tracked schemas, and a version imports its own section versions and the previous ones through one conversion step per section. The first import writes into a fresh instance; later reviewed batches require its receipt and the exact same signed backup, skip imported identities and keep existing destination records. Schedules travel through editable Markdown and each selected schedule needs confirmation after its last edit in the browser review, which the operator's loopback page and onboarding's Import share (`team_transfer.review_session`). Noncredential batches require a stopped runtime; credentials go through the running broker, and onboarding's Import leaves them encrypted for the first start (`team_transfer.credential_handover`), never with the passphrase. An owner's `/upgrade` export runs only in the supervisor (`team_transfer.export_requests`): the passphrase is typed on the broker's page, kept in broker memory and collected once by the operator-only export process, never through the gateway, chat, a model or a file. Import keeps ids, checks every record with this version's own loaders and models, and refuses rather than drops what it cannot accept. The one exception is a team id this version cannot carry (owner's decision 103): a first import into a fresh instance gives that team a new id the person chooses, checked like a typed onboarding id, and later batches take it from the receipt; sections rename their records only through `team_transfer.team_ids` as they are read, never by editing the export: a value changes only when it is the old team id, starts with it and a separator the section names (such as a `<team>/<name>` subject), or is an id the runtime builds from it (the maintenance schedule's id, name and task id; a hosted MCP server's id and connection address); agent types and agent, person and grant ids, and the ids of people's schedules, keep theirs. Validation reads stores without initialization; failed later batches require restoring the pre-batch backup. A change to a persisted record a section carries updates that section, its schema and, when the format changes, its conversion step in the same change. The broker's stored credentials are exported and stored again only by the broker, through the transfer routes only the `operator` caller reaches; host commands have no catalog level, like other operator commands.
- Knowledge base writes go through `knowledge_base.service.KnowledgeService` with the actor built from verified identity only (`custom_tools.providers.knowledge.knowledge_actor`): `personal/` is always the verified person's own space, an agent working for a person only proposes team changes (pending contributions, published by the curator working for that person or by the person), credentials and identity numbers are refused by `knowledge_base.sensitive_content`, and per-agent write limits are checked inside the store's write transaction (`storage.knowledge_repository`); never add a knowledge write path that skips them.
- Route team skill installs and removals through `custom_agents.skill_installation` and `custom_agents.skill_uninstallation` (scanned, digest-bound plans applied with `apply_change`); removal requires an attested managed install and a recoverable atomic move. Team skills are team-owned (`fn:team_skills`): an administrator may let the team lead manage them, and every change then sends administrators a notice. Route unknown-operation proposals and execution through `custom_agents.installed_permissions`; agent proposals are inert prose/handler ids, trusted code plus registry metadata own schemas/impact/risk, administrators install definitions in the gateway, and each call is decided by the access hook as `procedure:<handler>`.
- Keep optional skill semantic assessment in this native installation workflow (`custom_agents.skill_semantic_review`). Use the staging turn's selected model and existing person-aware broker authentication, with a fresh tool-free conversation run on that turn's own event loop (`custom_agents.turn_registry.run_on_turn_loop`). Preserve local-only completion only for `mode: "off"`; refuse failed, partial or model-less selected assessments (no running turn or model, or a stopped turn) with a reason code, check reports with the same `validate_report` at staging and apply, and bind both reports plus review settings to the plan. Never hand scanner subprocesses a model key or introduce a parallel installer skill.

### Architecture and boundaries
- Onboarding imports persist their encrypted credential handover before clearing the unfinished-import marker. The launcher completes that broker import before initializing agents or the gateway; retryable failures keep the handover and stop startup, while terminal refusals are reported to the exporting owner.
- Record major subsystems, external integrations, ownership boundaries, and places where coupling is intentional.

### Design steering
- The design of all UI elements must be consistent within the project. Before generating or adjusting UI elements, read the `ui/DESIGN.md` document and make sure to adhere to the instructions and aesthetics captured there. If the user instructs you to change the design or create new UI elements, confirm whether the DESIGN.md file should be updated to capture user design choices.

### Testing strategy
- Record which test types this project should lean on, what must be covered by integration or live tests, and any required test environments or fixtures. Be diligent in executing all tests and do not skip live tests unless they have a dependency that you cannot fulfill.
- For all live tests attempt to utilize the `config.yaml` and `debug.env`, if they exist. If those fail, surface the failure to the user and attempt to utilize other means for live testing.

### Debugging strategy
- When I ask you to debug an issue, do not just assume you know the answer or that the answer you find online is sufficient. Do not rush to fix the bug. Instead take care to replicate the exact issue first, and if necessary, iterate on the testing probes such that you catch the exact bug and know exactly why it is happening. Fix the bug in the most efficient way possible, making sure that the fix fits in well with the architecture and is not a one-off. Try not to disrupt any other logic. At the end, report to me the root cause and the fix you applied.

### Code preferences
- Record repo-specific implementation preferences beyond the general guidance above, such as framework patterns, naming conventions, or observability expectations.
- New operator/runtime parameters must be represented in `config.yaml` and `instance_config.yaml` schemas and documented there first. Environment variables may remain override, secret, or child-process transport mechanisms, but they must not be the only durable configuration surface.
- In `config.example.yaml`, prefer inline comments on the same line as the
  parameter. Use comments above the YAML node only for whole-section
  explanations.

### Other Guidance
- Never put personal details in tracked files or commit metadata: no real names, handles, assistant names, emails, chat or account IDs, domains, machine or runner names, host paths, instance IDs, or copied chats, emails and logs. Use the placeholders and rules in `CONTRIBUTING.md` ("Personal details"), and summarize real incidents instead of copying them. Before the first commit in a clone or worktree, run `git config core.hooksPath .githooks` and check that `git config user.email` is a GitHub noreply address; run `python3 scripts/check_personal_details.py` before every push. If a personal detail was already pushed, stop and tell the user and follow `docs/personal-details-cleanup.md` together with them.
- Canonical shared workspace skills normally live in the sibling `../ua-skills` repository; check and update them when runtime or operator behavior changes.
- Use the workspace `.venv` for Python commands whenever it exists
  (`.venv/bin/python`, `.venv/bin/pytest`, etc.); do not infer dependency
  state from the global Python environment.
- When your task completes, take a moment to review the requirements.txt and the lock file and suggest any improvements / updates to the user (e.g. newer library versions).
- Do **not** put architectural details into QUICKSTART.md. It is purely designed to give users a quick overview and a fast way to start the framework.

### Release process
- Make a release only when the user explicitly asks for one. `VERSION` is the
  canonical public version and must use `MAJOR.MINOR.PATCH` without a leading
  `v`.
- The next minor release is developed on `release/0.10`, cut from `main`. Every
  pull request targets that branch, including the bottom of a stack, and `main`
  stays at the last release until the branch is merged into it for the release.
  Testing candidates (`v0.10.0-beta.N`, `v0.10.0-rc.N`) are signed tags on that
  branch. CI runs only for release-candidate tags (`vX.Y.Z-rc.N`) and when
  started by hand: pull requests and branch pushes start none, so run the
  relevant tests locally before pushing.
- Interpret release requests as semantic-version increments from the current
  `VERSION`: patch increments `X.Y.N` to `X.Y.(N+1)`; minor increments
  `X.N.Y` to `X.(N+1).0`; major increments `N.X.Y` to `(N+1).0.0`. Do not infer
  a prerelease or skip a number unless the user explicitly requests it.
- Start from a clean, up-to-date `main` with all intended changes merged.
  Confirm that neither the local repository nor `origin` already has the
  target `vX.Y.Z` tag. Never move or reuse a published release tag; correct a
  bad release with a new patch version.
- Synchronize the new version in `VERSION`, the current-version banner in
  `README.md`, `[workspace.package].version` in `Cargo.toml`, the root package
  entry in `Cargo.lock`, and the Photon sidecar's `package.json` plus both root
  entries in `package-lock.json`, and the install instructions: the
  `install.sh` tag and image tag in `QUICKSTART.md`,
  `user_docs_source/quickstart.md` and `user_docs_source/docker.md`, and the
  runtime release in `docker-compose-setup.html`. Use `npm version X.Y.Z
  --no-git-tag-version` from the sidecar directory and refresh the Cargo
  lockfile with Cargo instead of hand-editing generated lock metadata.
- Repository setup-guide download links use `docker-compose-setup.html` from
  `main`, so install corrections merged after a release reach new readers.
  Release attachments are snapshots of their tagged source.
  Setup-guide attachments belong only to stable releases; the tracked guide
  still installs the last stable version on pre-release commits.
- Review changes since the previous `v*` tag and identify the most noteworthy
  user-facing features, fixes, security changes, breaking changes, migrations,
  and operator actions. Ensure pull-request labels support the categories in
  `.github/release.yml`; generated GitHub notes are the public release notes,
  so do not bury important upgrade information in an unlabeled or vague PR.
- Run the full release verification appropriate to the change, including the
  synchronized-version tests, CI workflow tests, strict documentation build,
  Python tests, the in-place upgrade run (`scripts/run_tests.sh upgrade`),
  Cargo checks/tests, and Photon sidecar tests. Do not tag a commit
  with failing or skipped-required release checks.
- After a release, add its schema to the upgrade fixture of its minor version:
  run its tests with `--capture-schema` and merge the capture with
  `scripts/upgrade_schema_fixture.py merge` (`tests/fixtures/upgrade/`). When
  work on the next minor version starts, point `UPGRADE_FROM` in
  `scripts/run_tests.sh` at the minor version just released and remove the
  upgrade steps for releases before it.
- Commit the synchronized version as `Release vX.Y.Z`, push `main`, then create
  an annotated signed tag `vX.Y.Z` on that exact commit and push the tag. If
  signing is unavailable, stop and ask the user rather than silently creating
  an unsigned release tag.
- A pushed `vX.Y.Z` tag must trigger all three release surfaces:
  `.github/workflows/publish-docs.yml`,
  `.github/workflows/publish-container.yml`, and
  `.github/workflows/publish-release.yml`. The release workflow validates that
  the tag matches `VERSION`, archives every tracked file under a versioned root
  directory, and publishes the resulting `.zip` plus its SHA-256 checksum to a
  GitHub Release with generated categorized notes.
- Public releases must publish an image attestation. If the repository is
  private and the GitHub plan does not support attestations, obtain an explicit
  per-release user waiver and set the repository variable
  `PRIVATE_RELEASE_ATTESTATION_WAIVER` to the exact `vX.Y.Z` tag. The container
  workflow must emit a visible warning for that exact-tag waiver; never use a
  blanket or silent attestation skip. The only standing waiver is
  `PRIVATE_NIGHTLY_ATTESTATION_WAIVER=true`, set by the owner, covering
  nightly pre-releases only, with a warning on every waived run.
- Pre-release tags lead up to the next release after `VERSION`:
  `vX.Y.Z-beta.N` and `vX.Y.Z-rc.N` (tagged by a person, only when the user
  asks) and `vX.Y.Z-nightly.YYYYMMDDHHMM` (created by `nightly.yml`). They
  publish GitHub pre-releases and exact-version images only, never `latest`
  or the docs site, and are never proposed for the desktop compatibility list.
  A stable release's container workflow opens that proposal automatically.
  See `docs/LOCAL_CI.md` for the rules, secrets and manual fallback.

### Change-specific requirements
- If you change SQLite-backed stores, persisted schemas, or DB-owned models, update the affected tests and fixtures in the same change so validation exercises the real schema.
- A change to a table an earlier release created brings its upgrade step in the same change, because `CREATE TABLE IF NOT EXISTS` never changes an existing table: a new column is added and logged when the store opens (`storage.table_columns.ensure_column`, for both backends), with a default that keeps older rows correct, and a test starts from the previous release's table. Put new columns in `CREATE TABLE` too, add columns before indexes, and start a store's setup with `storage.schema_setup.begin_schema_setup` so processes opening it at once take turns on PostgreSQL. `scripts/run_tests.sh upgrade` runs the tests on databases holding the previous minor version's SQLite tables; for tables first created in this minor version's releases and for PostgreSQL-only tables, which it does not cover, compare the `CREATE` statements with the last release tag before pushing.

## 3. What Belongs Where
- Keep this file focused on cross-project behavior and repo-level operating rules.
- Keep high-level orientation in this repo: `README.md`, `QUICKSTART.md`, and `README_ARCHITECTURE.md`.
- Use `ua_definitions/` for checked-in Universal Agents definition catalogs, including agent definitions, agent prompt fragments, and credential templates. Do not place these under `data/`, because Docker deployments may mount over `/data`.
- Use `data/` for checked-in sample data, fixtures, static assets, schemas, seeds, or other project data files that are part of the repository contract.
- `AGENTS.md` is a **living** document. Update it with project-specific guidance as appropriate but keep it brief and to the point.

### Additional Info

- In addition to this file, read and carefully follow `../ua-architecture/AGENTS.md`.

### RTK shell requirement

- Route every shell command through RTK. Prefer the matching wrapper, such as
  `rtk git`, `rtk grep`, `rtk read`, `rtk find`, `rtk diff`, `rtk pytest`,
  `rtk ruff`, `rtk mypy`, or `rtk cargo`.
- Preserve the repository `.venv` requirement. Put `$PWD/.venv/bin` first on
  `PATH` when an RTK wrapper needs a Python executable from the virtual
  environment.
- Use `rtk proxy <command> ...` for an unsupported command. Use
  `rtk proxy sh -c '<commands>'` for a compound command or pipeline without a
  direct wrapper.
- Do not add an RTK prefix to commands passed to Universal Agents' own `shell`
  tool; its process boundary applies RTK automatically.
- This requirement applies to shell execution, not first-class editor, browser,
  image, collaboration, or other non-shell tools.
- If an RTK wrapper behaves differently from the underlying command, inspect
  `rtk rewrite '<command>'` and use the narrowest correct wrapper or proxy form.
