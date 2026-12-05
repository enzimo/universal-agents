# Visual workflows

Before the team lead asks for anything, it can show you the whole goal as a
map: the steps, what each one needs, and the order they run in. The map is a
view over the ordinary access requests and change requests you decide in the
Inbox. A plan grants nothing. Each request is still decided on its own, by
you or by the access service, and every tool call is checked again when it is
made.

Open **Inbox → Open Workflows**, or the workflow card the agent posts in chat.

## What the page shows

- **Steps and their order.** Arrows show what each step needs first.
- **Each step's requests and their current status**: waiting for a decision,
  approved, approved and applied (for a change), denied, withdrawn because
  the task moved to another agent, or withdrawn because the task ended first.
  A waiting request has an **Open in Inbox** link to its review. A request
  that a worker made shows the worker's name.
- **Each step's setup pages**: the sign-ins, account links and team sign-in
  apps the step waits for, with how each one stands: waiting for you to
  finish the page, **Signed in as ...**, the page expired (a new one is
  offered, at most three), or closed without finishing. These lines update by
  themselves when you finish or close a page in chat.
- **Other requests from this task**: requests that matched no single step of
  the plan, including every folder request, because steps name tools and
  changes, not folders. They are decided in the Inbox as usual. Setup pages
  that matched no single step are listed here too.
- **Activity**: what the agent reported and what people decided. Progress
  marked "Agent reported" is the agent's own report; request status comes from
  the access service.

If the task that published the plan ends before the plan is finished, the page
says so and explains how to continue.

## Deciding requests

**Review Ready Requests** shows every request of the plan that waits for a
decision now, as the same review cards the Inbox shows. For a staged change
or an access proposal you choose **Approve** or **Deny**. For access you tick
**Keep for later tasks** on each grant you want to last beyond this task
(with **How long**: until you remove it, or 1, 7 or 30 days), then choose
**Approve**, **Approve reading only** (when more than read was asked), or
**Deny**. You can also **Approve All** or **Deny All**. Each decision is saved
exactly as if you made it in the Inbox, and the waiting agent is told. If one
request was decided elsewhere meanwhile, the page says how many decisions were
saved.

A request that only someone else can decide is shown without choices. Access
for the work of a person who holds it is decided only by that person. Access
the person lacks, proposals and platform changes are decided by an
administrator; a change to one person's own setting can also be decided by
that person.

When you deny a request, its step is closed: it is marked **Denied: it will
not be asked for again**, and the agent cannot ask for anything that step
covers again in this plan. Agree a different plan with the agent instead.

Some steps depend on a result that does not exist yet, such as a linked
account or a written draft. Their requests appear later on the same page.

When a request needs two or more things set up or approved (for example
"What repos can you access in GitHub?" when TeamLead has no GitHub access and
you are not signed in), TeamLead's `set_up_tools` publishes one workflow with
a step for each of them and a final step for the work, and one chat message
links it before any page opens. TeamLead never asks first whether to start. When only
one thing is missing, there is no workflow: the page just opens.

When a step needs an account, the setup page opens in chat (a sign-in,
**Choose your account for ...**, or the team's sign-in app for an
administrator). Complete the broker's page; the step on the workflow page
changes by itself:

- finished: the step shows **Signed in as ...** (or **Set up**) and is done
  once every page it waits for is finished;
- the page expired: the step keeps waiting and a new page is offered; after
  the third expired page the step fails and says you can set it up later with
  `/link <tool>`;
- closed without finishing: the step is blocked, like a denied request, and
  is not asked for again in this plan.

A step you do outside Universal Agents, such as creating a token on the
service's website, shows its instructions in chat and on its step, with a
**Mark Done** button on the workflow page. Only you can mark it done; chat
then says which step you finished, such as "You marked the Gitea setup step
'Create a Gitea token' done.", and the waiting task continues (the account
link that stores the token opens next). These steps come from the tool's catalog setup data, in the exact
words an administrator approved, never from the agent.

Each setup page's card stays until that page itself ends, whatever happens
to the plan's other pages: marking one step done never removes another step's
card. If the team lead is restarting when a page ends, the result waits in
the gateway and the task gets it as soon as the team lead is back; the other
steps' cards stay meanwhile, and new pages for the plan still open. Pages that open after the chat's first reply (usually every page but
the first) also show on the workflow page and come back after a refresh. A
page shown in the chat's first reply keeps its card in that chat until the
page ends, but a refresh removes the card and the workflow page does not list
it; a step outside Universal Agents can still be marked done on its step.
Chat history keeps one line per page; for a step outside Universal Agents it
keeps the step's title, instructions and link, so a refresh never loses them.
A gateway restart removes the cards of pages still open: a sign-in or account
link page is offered again as a fresh page, while a step outside Universal
Agents keeps waiting with its line in chat history and its **Mark Done**
button on the workflow page.

Setting the tool up yourself with `/link <tool>` while the task waits marks
the step the same way. The task continues by itself: when the last page or
decision ends, it carries on as soon as its agent is free (another request in
the same lane, or a paused agent, can hold it back; it is not reported as
stuck meanwhile). If the agent restarts in between, the task still continues,
with the setup's result. The agent learns only
whether the setup finished, never a credential. Setting a tool up grants no
access by itself.

**Download Diagnostic Logs** saves the steps, request outcomes, event times and
codes, and task references. It leaves out chat, request reasons, work content,
credentials, and form links, and says when older events were left out.

## How the agent uses workflows

These tools belong to the team lead's standard tools. They coordinate and
grant nothing.

1. `submit_access_workflow` publishes the complete goal, including the work
   itself and a final check. Each step lists what it needs:
   - `change_kinds`: kinds of staged change applied with `apply_change`, such
     as `agent_definition`, `runtime_restart` or `team_skill_install`, and
     `access_proposal` for a proposal (`propose_access_change`, or
     `mcp_connections(action="propose")`, which proposes installing an MCP server);
   - `tool_access`: tools with the level they need, such as
     `{"tool_id": "cli:google", "level": "write"}`. `find_tools` lists tools.
     A plan with a step that installs an MCP server (`access_proposal` or
     `hosted_mcp_server`) may name its tool (`mcp:<name>`) before it is
     installed. Folders cannot be named; a folder request is
     shown with the requests that are not on a step.

   - `tool_setup`: the setup pages an `account` or `setup` step waits for,
     such as `{"tool_id": "cli:github", "kind": "sign_in"}` (kinds
     `sign_in`, `account_link` with `owner` `person` or `team`,
     `team_sign_in_app`, and `external_step` with the catalog `step_id`).
     They are checked against the tool: a tool without a personal sign-in
     cannot expect one, and an external step must be in the tool's setup
     data.

   Account steps name no changes or tool access. Unknown kinds and tools are
   refused. For tool setup TeamLead does not publish the plan itself:
   `set_up_tools` publishes one for two or more things to set up or ask for
   (or any step done outside Universal Agents), with TeamLead's own
   `extra_steps` before the final work step.
2. `update_access_workflow` marks a step running before the agent asks for
   what it needs. A request made then is shown on the one running step that
   expects it: the same kind of change, or the same tool at the requested
   level or lower. A worker's request is shown on its parent's step, because
   the worker's task carries the same signed task context as the parent task.
   A setup page TeamLead opens is shown on the one step that expects that
   tool, kind and owner and is running, waiting, or ready to start (its
   prerequisites are done); the step then waits for the person. Trusted code
   marks the step from the page's result, as described above. A step with an
   unfinished setup page cannot be reported complete.
3. `request_access_workflow_approvals(workflow_id, change_ids, reason)` asks
   for several staged changes together: one change request per change, bound
   to that exact plan, and one pause until every one is decided. The agent
   then applies each approved change with `apply_change(change_id, reason)`,
   which finds the approval by its change id. Consuming any one-time access
   to `apply_change` and claiming the approval happen together in one database
   transaction, so a crash or restart cannot spend the one-time access without
   claiming the change. A change that applies right away under held access
   (such as model choice or team skills) consumes any one-time access on both
   `apply_change` and that change's target together right before applying,
   never while staging or waiting in the Inbox. Denied changes are reported
   and never asked for again.
4. `get_access_workflow` reads the plan and each request's status before the
   agent continues, for example after a restart.
5. `revise_access_workflow_step` corrects what an unfinished step needs, as
   long as no request is linked to it.

A step is reported complete only after its requests were approved and its
changes applied. A step cannot start until every step it depends on is complete:
leaving an optional prerequisite out, denying its request, or closing its setup
page still keeps dependent steps blocked. The one exception is crash-recovery
superseding in `set_up_tools`: if a worker crashes before pausing and a retried
`set_up_tools` call replaces an earlier waiting setup run with a different tool
set or level, trusted code moves matching step links onto the replacement run,
withdraws unreferenced waiting requests, and closes leftover setup steps as
omitted with `setup_superseded` so the final work step is not blocked by steps
the replacement run no longer asks for. If the retried call matches the waiting
setup run, it reuses that run and its open cards directly.

When a task moves to another agent while waiting on an access or staged-change
request, the previous agent withdraws its waiting request, noting that the task
moved, so only one live card stays in the Inbox (guarded so a late release
cannot withdraw a request already taken over by the new agent). When the new
agent asks again for the same access or the same kind of staged change, the
replacement request takes the old one's place on the open workflow step (or
clears the stale card if the access is already held), including re-attaching
open steps in `set_up_tools` and closing unneeded leftover steps when an
earlier setup run stopped from that move. For staged changes, each new request
(or applied held-access change) replaces at most one oldest unreplaced withdrawn
change of that kind, so any other withdrawn change of that kind stays visible as
moved.
The step completes when the
replacement is approved (and applied, for a change) and closes when it is
denied. If the new agent never asks again, the open step shows **Withdrawn: the
task moved to another agent** (and any earlier chat card says the task moved to
another agent) without blocking completion. Unrelated withdrawals—such as an
ended task or a request withdrawn by a person—keep blocking the step as before.
A denied request closes the step.

A task cannot finish while its plan has unfinished steps. Its
first answer for each saved state of the plan is held back, and the task runs
again at once to finish or report the steps; a message you send meanwhile is
read on that turn. If it answers again without progress on the steps, the
task is stopped as failed: you get a message that says so, followed by the
agent's last reply, labelled as given before the open steps were finished. An
uncertain external result is checked before any retry.

With authorization off there are no requests: the agent can still publish and
follow a plan, and applies each change after you agree in the conversation.
`request_access_workflow_approvals` is not available then.

The default limit is 32 steps (`access_workflows.max_steps`, at most 64).
Diagnostic downloads keep up to 1,000 events
(`access_workflows.diagnostic_event_limit`). Both settings are in generic and
instance configuration. Lists and activity use pages of 20.

Runnable plan examples are in
[`data/examples/access_workflows.json`](data/examples/access_workflows.json):
a new research specialist with a schedule, a reviewed announcement, and adding
a crawler MCP server to a specialist. Adapt them to the goal; do not stop at
setup.

## Changes in this release

- A task that waits for a decision, a tool setup, or a timer (`request_access`,
  `apply_change`, `request_access_workflow_approvals`, `propose_access_change`,
  `mcp_connections(action="propose")`, `set_up_tools`, `wait`, `long_wait`) now
  ends its turn cleanly and starts a fresh turn when the wait ends, the same way
  as after a restart. **Before upgrading:** let every unfinished task finish or
  cancel it, or move to a fresh instance with `team_transfer` — especially any
  task waiting on a timer or on a tool setup, and any unfinished task that has
  already used `set_up_tools` (even if its setup finished). **If you upgrade
  with those tasks still open:** a task left waiting on a timer or a tool setup
  saved by an older version ends cleanly as failed with a plain message telling
  the person it cannot continue and to ask again, clears its wait record, stops
  retrying, and logs one warning instead of hanging silently. For an unfinished
  task that only carries an older finished setup record alongside a newer access
  wait, the unreadable historical row is skipped with a warning and the current
  access decision continues immediately. Existing databases keep the unused `access_grant_uses`
  table and the unused nullable `access_requests.tool_use_key` column without
  requiring a migration. To inspect and remove retired tables, run
  `assistant_cli.py access drop-old-tables --config <instance_config.yaml>` to
  list them and `assistant_cli.py access drop-old-tables --config <instance_config.yaml> --yes`
  to delete them.
- A task whose answer was held back for unfinished plan steps now runs again
  at once. Before, it could stop for good without telling you, and messages
  you sent to it were accepted but never read. A repeated answer without
  progress now stops the task with a message, instead of running it again
  and again.
- Steps name kinds of change and tools with a level instead of action ids.
  Workflows saved by earlier releases are not shown and cannot be continued;
  the agent publishes a new plan.
- Routine delegation limits and `plan_routine_team_delegation` are removed.
  The team lead hands on access from the starter profile you chose.
- The workflow page no longer has a review conversation; ask questions in chat.
- Steps can name the setup pages they wait for (`tool_setup`), and the page
  shows each one's status; a request that needs two or more things set up
  gets one workflow, published by `set_up_tools`. Steps done outside
  Universal Agents have **Mark Done**. `check_tool_setup` and the
  `tool_setup_request` action are removed: TeamLead calls `set_up_tools`.
- The settings `human_interactions.workflow_max_steps` and
  `human_interactions.workflow_diagnostic_event_limit` moved to
  `access_workflows.max_steps` and `access_workflows.diagnostic_event_limit`.
  The whole `human_interactions` block is removed: startup refuses it, and the
  refusal names the new keys for these two values. Copy the values over and
  delete the block.
