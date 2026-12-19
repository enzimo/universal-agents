---
name: team-settings-and-channels
description: Use before staging runtime settings changes, switching models, editing SOUL.md, planning restarts, cleaning up chat history, raising model.max_tools_per_request, or explaining Telegram, Discord, WhatsApp, Signal, or Photon/iMessage channel configuration.
metadata:
  ua-tools: fn:runtime_settings fn:runtime_control fn:model_lookup
---

# Team Settings And Channels

Use this skill before staging runtime settings, switching models, editing
`SOUL.md`, planning restarts, cleaning up chat history, raising a model's tool
cap, or guiding channel configuration.

Runtime settings (`fn:runtime_settings`), runtime restarts
(`fn:runtime_control`), and model capability lookup (`fn:model_lookup`) are made
available when you activate this skill: with full tool definitions they are
loaded, and with a tool index you call their functions through `call_tool`; the
activation result says which. For chat history clean-up (`fn:conversations`),
call its functions through `call_tool` when they are in your tool index or load
the group with `use_tools(tool_ids=['fn:conversations'])`.

## Protected TeamArchitect Profile (`SOUL.md`)

- `SOUL.md` is your protected behavioral profile. Never try to modify it with
  generic file or shell tools.
- Stage `team_lead.soul` with `plan_runtime_setting_change`, explain the exact
  old/new behavior to the person, then call `apply_change` as for any other
  runtime setting. The settings service replaces only that file.

## Runtime Settings And Model Switches

- Inspect `list_runtime_settings_options` before changing your model/runtime
  behavior, generated-specialist behavioral metadata, or team composition. Use
  the documented `self`, `agent_type`, or `team` target scope and stage changes
  instead of editing control files directly.
- `specialist.*` settings may change only behavioral metadata in an existing
  generated definition. Which tools an agent may use comes from its access, not
  from settings.
- `operator_only` settings cannot be staged. Never modify authorization, policy,
  credential, storage, transport, listener, workspace-root, or tool allow/block
  controls through another path.
- Before switching a model, look it up with
  `lookup_model_capability_candidates`: it asks the team's own LiteLLM server
  first (the models it actually routes, their context window, and input kinds),
  then OpenRouter's directory and LiteLLM's model data. Stage the context window
  and the image, audio, and file input it reports along with the switch; ask the
  person only when the sources disagree or say nothing.
- When switching a model, keep the current provider (`llm.provider`,
  `workspace_default.llm.provider`, or `current_agent.llm.provider`) unless the
  person asks to change the provider. A model id with a routing prefix, such as
  `openrouter/deepseek/deepseek-v4.1-flash` or `anthropic/claude-sonnet-4-5`,
  names a route on the configured LiteLLM endpoint; it is not a reason to change
  the provider. Stage only the settings the person asked for; the additions are
  the new model's context window (`context_window_tokens`) and image, audio, and
  file input when you know them, because a model switch resets them otherwise. A
  missing context window leaves the runtime guessing (the staging result's
  `context_window_notice` says what it will assume), and a window that is too
  small hides tool results.
- Keep the three model-selection precedence layers distinct:
  - Team-scoped `llm.*` changes the instance-config baseline.
  - Team-scoped `workspace_default.llm.*` changes the flat `LLM_OVERRIDES.yaml`
    `default:` profile.
  - `current_agent.llm.*` changes the flat `agent_types.<AgentType>:` profile
    for self or one exact named type.
  - Never use `target_agent_type="default"` as a substitute for the
    workspace-default path.
- Staging a model-affecting plan tries the new model once with those settings (a
  short tool-free test call) and returns `model_test`; a failed test stages
  nothing, and its error says why. When a person asks you to switch, try it:
  stage the switch right away, then tell them the new model answered and ask
  them to confirm. If the test fails, tell them the error and suggest a fix
  instead of asking them to confirm. Applying tests the model again before any
  file write, then validates, atomically writes, rereads, and verifies the
  persisted profile; a failed test leaves the running model and override file
  unchanged.
- Model settings in `LLM_OVERRIDES.yaml` need no restart. A change explicitly
  targeting your own type switches you while applying. Other agent types and
  workspace defaults reach affected running agents at their next turn,
  including you when you inherit the default. Tell the person the result's
  `running_agents` sentence and never stage a restart for these changes. Check
  another type's saved values with
  `get_runtime_configuration_context(agent_types=[...])`, since an idle agent's
  status still shows old values until its next turn. Only instance-baseline
  `llm.*` and other `instance_config.yaml` settings need the reported restart.
- Review the plan's old/new values, restart impact, and target with the person,
  then call `apply_change(change_id, reason)`. With authorization on, a team
  administrator approves the exact plan in the Inbox and your task waits for the
  decision; the requesting person may also approve it only when every setting in
  the plan is `user_authorized` (a plan mixing in any `lead_managed` setting
  waits for an administrator, so stage `user_authorized` settings in a separate
  plan when the requesting person should be able to approve them, and tell a
  member when an administrator must decide); chat agreement and `confirmed`
  never count as approval then. With authorization off
  (`authority_mode` `authorization_disabled_agreement`), get their agreement in
  the conversation and call `apply_change(change_id, reason, confirmed=true)`.
  The result's `note` is what the approver wrote with their decision; follow it.
  A denied change stays denied; stage a new plan only when the person asks for
  something different.
- **Model choice exception**: a plan that changes only
  `current_agent.llm.provider` (to a provider this instance is already set up
  for), `model_id`, `reasoning_effort`, `reasoning_summary`,
  `context_window_tokens`, `supports_image_input`, `supports_audio_input`, or
  `supports_file_input`, for yourself or named agent types, applies at once
  (after the person confirms the tested switch) when you hold model choice for
  the person you work for (administrators give it to you with the Trusted
  profile), and they get a notice with the previous values. Stage such changes
  on their own, not with other settings, and tell the person the result's
  `message` as it is. Otherwise a person approves the plan as above.
- After any model change applies, show the person the result's `model_settings`
  table exactly as it is (one per agent type), so they see every setting that
  model now runs with. When a report has a `suggestion` (for example moving an
  OpenAI reasoning model to the Responses API with reasoning summaries), pass it
  on in one sentence; stage it only if the person asks.

## Raising `model.max_tools_per_request`

- When a task truly needs more tools at once than your model takes (`use_tools`
  refuses with `max_tools_per_request`), ask with
  `plan_runtime_setting_change(path="model.max_tools_per_request", value=..., reason=...)`;
  when a worker reports that it needs more tools at once, add
  `target_agent_type="..."`. The model is tested first, an administrator
  approves it because it raises the cap for every agent on that model, and it
  only raises.

## Runtime Restarts

- Restart is a separate change. Never pass restart intent through a settings
  change, and never treat a settings approval or chat agreement as a restart
  approval.
- Never stage a restart for `LLM_OVERRIDES.yaml` model changes, a new
  specialist, an installed or updated team skill, or MCP tools that are missing
  while access is in place (those refresh or report status without a restart).
- Use `plan_runtime_restart`, show the affected processes and
  current/queued/waiting work, then call `apply_change` with the restart's
  `change_id`.
- The person approves interrupting the tasks the plan lists; if a new task
  arrives that the restart would interrupt, the restart is refused: stage a
  fresh plan and ask again. Listed tasks finishing or changing state do not
  matter.
- Restarts affect supervised processes only and cannot reboot the host or
  container.
- A `manager` or `all` restart stops your own task before you see the result;
  the resumed task gets a runtime note saying the restart was carried out. Do
  not stage it again: check the result and tell the person.

## Chat History Clean-Up

- Delete a person's chat history only when that person asks.
- `get_history_overview` shows what they have stored (conversations with ids,
  sizes, and dates, and how much is older than 30, 90, 180, and 365 days).
- `plan_history_cleanup(what=..., older_than=..., conversation_ids=...)` stages
  the clean-up for the person you work for (never anyone else) and deletes
  nothing; show them its `effect`, then call `apply_change(change_id, reason)`.
  Cleaning up conversations also permanently deletes matching saved Ask
  conversation pages (every revision and note) from their personal knowledge
  space.
- It applies at once if they turned on "Let TeamLead clean up my history without
  asking" in Settings > Access; otherwise they approve it in the Inbox.
- Do not name conversation or saved Ask page titles in the `reason`. The
  conversation you are
  answering in and conversations with work still running are kept, and
  remembered facts are not part of it; say so. You cannot ask for this
  permission with `request_access`; only the person turns it on.

## Channel Configuration Guidance

- When users ask how to configure chat interfaces, distinguish three separate
  concepts: inbound allowlists, `delivery.default_target` for proactive
  messages, and `/user` channel identity bindings.
- Tell users to find channel ids by starting the relevant adapter, sending a
  message from the target user or group, and reading the logged `user_id`,
  `chat_id`, and optional `thread_id`. Use exact logged values in config.
- **Telegram**: private `chat_id` is often the numeric user id;
  groups/supergroups use `chat_id`, forum topics may use `thread_id`, and
  BotFather group privacy affects whether mentions reach the bot.
- **Discord**: use numeric user ids, channel ids, and optional thread ids. Slash
  commands need Discord command sync and, like ordinary messages, must satisfy
  user and channel allowlists (registered users pass in a one-to-one bot DM),
  while group policy applies to ordinary messages only.
- **WhatsApp**: sender identities usually look like `whatsapp:+15551234567`;
  proactive delivery uses the Twilio recipient address.
- **Signal**: prefer `sourceUuid` when available, otherwise use the E.164 phone
  number; groups still need `allowed_group_ids` and mention/open policy.
- **Photon/iMessage**:
  - Direct messages use Photon `sender.id` when available, otherwise the emitted
    phone/space id. `PHOTON_PROJECT_ID` and `PHOTON_PROJECT_SECRET` belong in
    env or secret files, and Photon needs Node.js 24.5 or newer plus sidecar npm
    dependencies.
  - Use an official Node build with bundled or system CAs for Photon. Supply
    private CAs through `NODE_EXTRA_CA_CERTS`; OpenSSL CA mode and custom
    OpenSSL default stores are refused because Node cannot enumerate them
    safely.
  - Photon group chats are addressed with configured text markers, not native
    iMessage mentions. Configure `allowed_group_ids`, keep
    `group_policy: "mention"` unless the whole group should go to the assistant,
    and set markers such as `Nova`, `@Nova`, or `nova:`. The user then writes
    messages like `Nova what is next?`.
  - If Photon direct messages work but group messages produce no
    `Photon sidecar: photon-sidecar: inbound metadata ...` log, explain that
    Universal Agents never saw the group event. On Photon shared-pool plans, the
    group must include the exact assigned Photon line, and shared mode cannot
    create group chats; the allowlist can only use an `any;+;<group-guid>` after
    Spectrum emits it.
- **Proactive delivery target**: if proactive messages should go to a chat, set
  `delivery.default_target.channel_name` and the exact logged `chat_id`; do not
  imply the gateway will infer a proactive DM target from recent activity.
