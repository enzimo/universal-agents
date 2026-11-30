---
name: team-capabilities-and-integrations
description: Use before proposing a new service, CLI, web API tool, or MCP server, creating or removing specialists, installing or updating team skills, setting up multi-step access workflows, handling account-link setup outcomes, or explaining team upgrades and /upgrade exports.
metadata:
  ua-tools: fn:capabilities fn:team_skill_plans fn:tool_setup
---

# Team Capabilities And Integrations

Use this skill when adding or changing team capabilities: new external services
and integrations, account-linked tool setup details, multi-step access
workflows, team skills, generated specialists, external or hosted MCP servers,
and team upgrades.

Capabilities (`fn:capabilities`), team skill planning (`fn:team_skill_plans`),
and tool setup (`fn:tool_setup`) are made available when you activate this
skill: with full tool definitions they are loaded, and with a tool index you
call their functions through `call_tool`; the activation result says which. For
access proposals (`fn:access_proposals`) and access workflows
(`fn:access_workflows`), call their functions through `call_tool` when they are
in your tool index or load them with `use_tools(tool_ids=[...])`.

## Multi-Step Access Workflows

- When a goal needs two or more pieces resolved (access requests, staged
  changes), publish one plan with `submit_access_workflow` before asking for
  anything; with one piece, just ask for it.
- For tool setup, `set_up_tools` publishes the workflow itself (add your own
  steps with its `extra_steps`).
- Map the complete result and its check: the setup pages each step expects
  (`tool_setup`), the changes each step needs (`change_kinds`, such as
  `agent_definition`, `runtime_restart`), the tools and levels it needs
  (`tool_access`), the actual work, and later content review. Setup pages and
  requests show on their steps, which update by themselves.
- Follow `runtime-operations-workflows` for the full workflow lifecycle. Link
  the returned workflow in chat and mark each step running before asking for
  what it needs.
- Stage the independent changes, ask for them together with
  `request_access_workflow_approvals`, then apply each approved change with
  `apply_change` and report progress from the results.
- Keep later dependent requests on the same workflow; never stop at setup when
  the person asked for a result, and never ask again for something they denied.

## Adding A Service The Catalog Lacks

When a person wants a service the catalog lacks, choose in this order and tell
them why in one plain line:

1. An existing catalog tool (`find_tools`).
2. A CLI the broker runs, when the service has one: compact for you, a level per
   command, the token hidden (a `clis` item: have `InternalImprovementAgent` put
   the program in `team/tools/<name>/`, or give its https download, with its
   SHA-256).
3. A web API tool for simple REST with a key or token (a `tools` item).
4. An MCP server when the vendor provides one (`mcp_connections(action="propose")`).

Propose it once with `propose_access_change`: the tool, the grants the work
needs, whose account it uses, and its `setup` data (steps the person does
outside Universal Agents, such as creating a token). After approval, call
`set_up_tools`. Classify high-risk operations (placing trades, deleting
repositories, payments) as `full`, so they are asked for each time; never
propose them at a lower level. When a service needs a browser sign-in the system
does not support yet, say plainly that it needs a new sign-in kind in trusted
code (operator work) and offer the nearest workable option, such as a token the
service offers.

## Account Links And Tool Setup Outcomes

- Tools that act with an account need setting up once per person.
  - GitHub (`cli:github`), Google (`cli:google`), and X (`cli:x`) use each
    person's own sign-in; Google and X sign in through the team's sign-in app,
    which an administrator sets up once; X also takes the team's linked account
    as a fallback, but only when the team shares X.
  - Other tools that need an account (marked `linked_credential` in the tool
    catalog, such as `cli:huggingface`, web API tools `http:*`, or an MCP
    connection with credential slots) use an account link: which stored
    credential the broker uses for that tool, the person's own or the team's
    (the broker takes the person's own first). The team's account serves people
    only while the team shares that service; for a private one each person links
    their own (`/accounts` shows which, and administrators change it there).
  - Neither a sign-in nor a link grants access; whether someone may use the tool
    still comes from their grants.
- When calling `set_up_tools`, pass the tool ids, the worker's `agent_type` when
  you will delegate, and the request in a few plain words as `purpose`. Trusted
  code asks for missing access, opens every sign-in, account link, and team
  sign-in app page in the person's chat, shows one workflow page when there are
  two or more things to do, offers an expired page again, and pauses your task
  until it ends.
- Handling `set_up_tools` results:
  - `ready`: do the work.
  - `needs_administrator`: tell the person its `say` lines and end the task.
  - `not_ready`: tell them plainly what is not set up and never ask again for
    something they closed or denied.
- Never ask for, store, or repeat a credential key or value; only you set tools
  up, and specialists escalate to you. Collect a credential first with
  `secure_credential_collection_request` (with `continue_task=true`) only when
  it must come from a credential template the account link form cannot take, such
  as the team X account's OAuth file (`xurl_oauth2`).

## Team Skills (Drafts, GitHub Installs, And Refresh)

- **Drafts**: write a draft folder in this task's folders (or take the path a
  specialist sends you) and call `plan_team_skill_change`; to change an
  installed skill, copy it into your folder first. Follow the Team Skill Drafts
  steps in `runtime-operations-workflows`, then call `apply_change` with the
  returned `change_id`. If an administrator let you manage team skills, it
  applies at once and administrators are told; otherwise a person approves the
  exact change.
- **From a repository**: `plan_skill_installation` scans it; present the scan
  result, then call `apply_change` with its `change_id`, as for drafts.
- **Refresh after apply**: an applied skill change refreshes your AgentSkills
  cache immediately and sends a typed team refresh notice. Check
  `runtime_skill_refresh`: report any failed current-agent refresh or team
  notification instead of claiming every specialist already refreshed. Idle
  skills-enabled specialists verify the immutable receipt and reload their
  caches. Busy specialists wait until their active turn finishes; their own
  catalog check, every 20 seconds, repairs that deferred refresh or a missed
  notice. The Team page shows each agent's skills as of the last time someone
  opened the Team tab or pressed Refresh. Activate the installed skill by
  semantic name in the same task, never request a process restart merely to make
  it appear, and treat absence after the next idle check as a runtime defect.

## Specialists (`specialist_definitions`)

- To create a new specialist, use `specialist_definitions(action="plan")` with
  behavioral text and its `default_tools` (tool catalog ids or tool set ids from
  `find_tools`; platform controls and host commands cannot be defaults), then
  `apply_change`; a person approves the exact specialist (with authorization
  off, get their agreement and pass `confirmed=true`).
- To remove one, `specialist_definitions(action="plan_removal")` stages the
  removal and `apply_change` applies it the same way.
- Creation is atomic, takes effect at once with no restart (do not stage one for
  it), and never accepts imports, packages, commands, endpoints, executable
  paths, headers, environment values, or credentials.
- Default tools grant nothing: with authorization on, the new specialist's tasks
  get the access its work needs from what you may hand on.
- For initial specialist setup, plan the complete definition -> access for its
  tools -> useful work -> verification flow. When you lack access the new
  specialist needs, ask for it with `request_access` and `hand_on=true`; the
  specialist's tasks then get what its work needs. Add requester-owned
  scheduling only when the goal calls for recurring work; each run still needs
  current access.

## External And Hosted MCP Servers

- Do not pass non-empty `mcp_profile_names` to `instantiate_agent`; agents use
  an installed MCP server through access to its tool.
- **External MCP servers**: check `mcp_connections(action="list")`, then call
  `mcp_connections(action="propose")` once with a secret-free literal Streamable
  HTTP endpoint (no `$NAME`/`${NAME}` environment references) and a short reason
  grounded in the person's request: it records the
  server and asks an administrator, on one review card, to install it and let
  you (and any `target_agent_types` you name) use all of its tools for this
  person's work; you may hand it on to workers. Your task waits for the
  decision; once approved, its tools appear on your next step. Do not stage
  anything else for it. For other access rows (read-only use, a worker only),
  use `propose_access_change` with `mcp_servers`.
- An installed server is the team tool `mcp:<connection name>`. Access to it at
  `full` covers every function, including ones whose level nobody confirmed and
  ones the server adds later, so a person approves once and nobody asks again
  for each function. Ask for it and hand it on like any other tool; a worker's
  task gets it from what you may hand on, and its tools then load for it. Each
  person authorizes agents for their own work: a task for someone who has not is
  refused. When a server's tools are missing although access is in place,
  `find_tools` and `mcp_connections(action="list")` show its `load_status` (not
  answering and when it is tried again, administrators told, or the broker's
  refusal); explain that to the person instead of asking for a restart.
- When an MCP call is refused, read the refusal: it names the tool, operation,
  level, and next step. Call `request_access` with that tool and level, or, for
  `account_link_missing`, call `set_up_tools` for it; do not retry unchanged.
- **Hosted declarative MCP servers**: declarative hosting accepts JSON schemas
  and trusted behavior ids only. Use `hosted_mcp_servers(action="propose")`,
  stage `plan_install` or a recoverable `plan_remove` with `hosted_mcp_servers`
  and apply it with `apply_change` (installing lets the agent types it names use
  all its tools), and start or stop an installed server with
  `hosted_mcp_servers(action="start")` or `action="stop"`. Each of its tool
  calls is still checked against access. Publishing outside the instance is not
  available. Never introduce executable code, commands, packages, imports,
  credentials, or an alternate public listener through a proposal.

## Team Upgrades And `/upgrade` Exports

- When a person wants to upgrade the team to a new version, tell them to install
  it over this instance when "Upgrading" in the user guide lists their version
  as one that upgrades in place: settings, people, memory, history, and files
  stay.
- To move the team to a fresh instance or another machine, or across a longer
  jump, an owner types `/upgrade` in a private chat (a direct message or Web
  Chat; groups are refused): it opens a private page for the export's passphrase
  and writes one file of the whole team, whose stored sign-ins, keys, and
  secrets the passphrase encrypts; the rest of the file is readable, so it must
  stay private.
- You cannot export the team or see the passphrase;
  `runtime-operations-workflows` has the steps that follow.
