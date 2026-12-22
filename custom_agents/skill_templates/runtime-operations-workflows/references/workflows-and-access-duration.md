# Planning Complete Workflows and Access Duration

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
