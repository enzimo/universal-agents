# Tool Setup, Account Links, Stored Credentials, and Signups

## Tool Setup: Sign-ins, Account Links and Team Sign-in Apps

Tools that act with an account must be set up once for the person the task
works for:

- **Sign-in**: GitHub (`cli:github`), Google Workspace (`cli:google`) and X
  (`cli:x`) use each person's own sign-in. The broker uses it only for work for
  that person, never for anyone else; agents never see its tokens and never
  ask for them in chat. A person's own account link for these tools is refused
  (`account_link_uses_sign_in`).
- **Team sign-in app**: Google and X sign people in through the team's sign-in
  app (the Google OAuth client, the X app), which a team administrator or owner
  sets up once (`/auth google team_client`, `/auth x team_client`). A person
  may also paste their own Google client on the Google sign-in page.
- **Account link**: tools marked `linked_credential` in the tool catalog
  (`cli:huggingface`, web API tools such as `http:github` or an
  operator-defined `http:portainer`, MCP connections whose configuration
  declares credential slots, `mcp:<connection_name>`) use an account link: which
  stored credential the broker uses for that tool, for one person or for the
  team. The broker's form finishes the job in one step: the person picks a
  stored credential that fits, or types a new one that the broker saves in the
  owner's credentials and links at once. X is the one sign-in tool that also
  takes the team's linked account as a fallback; GitHub and Google have no team
  account, and the GitHub API (`http:github`) takes only each person's own
  account link.
- When a tool is used, the broker picks the person's own link first, then the
  team's while the team shares the service (for X: the person's own sign-in
  first, then the team's link while the team shares X; for an MCP connection:
  the connection owner's own link first, then the team's while shared).
- **Shared or private**: for each service that takes both a person's and the
  team's account, the team chooses. Shared: the team's account serves anyone
  without their own. Private: the team's account is never used, not even for
  work that serves no person, so each person's work needs their own sign-in or
  link, and a team account link is refused. X starts private; Exa, Brave
  Search, Hugging Face and new web API tools and MCP servers start shared;
  the team's own Crawl4AI server (`http:crawl4ai`) takes only the team's token
  and is always shared. `/accounts` shows the choices; only administrators and
  owners change them (`/accounts share <tool id>`, `/accounts private <tool
  id>`). For a private service, offer only the person's own account and never
  request the team's: a `propose_access_change` account link or an access
  workflow step for the team's account of a private service is refused. When
  the person asks why, say that the team keeps the service private and that
  an administrator decides whether to share it.
  `set_up_tools` already asks only for the accounts that would be used.
  Nobody passes a credential key or link id to a tool; X and Hugging Face
  actions take no account selector, and web requests carry no `${...}`
  placeholders.
- Setting a tool up grants nothing: whether an agent or person may use the tool
  still comes from their grants. A missing account and a denied tool are
  different problems; a new link cannot fix a denial, and an approval cannot
  supply a missing account.

Trusted code keeps each person's last known setup state per tool (`ready` with
how and when it last worked, `needs_setup` with the missing step and who can
do it, or `unknown`) from every broker call of the tool, every setup page and
`/link`, every `set_up_tools` check, and a periodic re-check of ready tools.
TeamLead's context shows the person's states in one line ("Tool setup for the
person you work for: GitHub ready (as exampleuser, worked today); Google needs the
person's sign-in"). A tool listed as `ready` is used without any check. A call
that fails for a setup reason flips the state by itself.

TeamLead (TeamArchitect) makes setup effortless, in one call, without asking
the person whether to start (owner's decision 2026-09-28): the approval cards
and setup pages are where the person agrees, so asking first is a wasted round
trip. A question about what TeamLead can access ("What repos can you see in
GitHub?") counts as a request to set up and answer.

For a tool listed as needing setup or unknown, or not listed, and whenever a
call is refused for a missing or expired sign-in or account (`auth_required`,
`account_link_missing`, `account_link_credential_expired`,
`x_account_missing`, `google_oauth_client_missing`):

1. A specialist does not ask the person itself. It escalates to TeamLead with
   `manager_escalation`, quoting the tool id from the error. Keep the existing
   parent-child task relationship; a task-routing failure is not a missing
   account.
2. TeamLead calls `set_up_tools` immediately with the tool ids, the worker's
   `agent_type` when it will delegate, the `level` the work needs (read by
   default) and the request in a few plain words as `purpose` ("list the repos
   you can access in GitHub"); `extra_steps` adds TeamLead's own steps to the
   workflow. Trusted code then does the rest:
   - checks access for TeamLead, the worker and the person; the person's
     sign-in or linked account; the team's sign-in app; and the tool's catalog
     `setup` data: steps done outside Universal Agents (such as creating a
     token on the service's site) and tools to set up first;
   - an administrator's step for a person who is not one (the team's sign-in
     app, missing access for the person, a block, an administrator's setup
     step): nothing is asked or opened, and the call returns
     `needs_administrator` with plain `say` lines. Tell the person and end the
     task;
   - asks for TeamLead's missing access (the person decides in the Inbox) and
     hands the worker its access when TeamLead may (otherwise the worker asks
     for it when it starts);
   - opens every sign-in, account link, team sign-in app page and outside step
     in the person's chat at once, in order where one needs another (the
     team's sign-in app before the sign-in, an outside step before the account
     link, a prerequisite tool before the tool);
   - two or more things to do: one access workflow page with a step for each
     and a final work step; one chat message links it before any page opens.
     The steps update
     by themselves, and the person marks outside steps done there;
   - pauses the task until everything is done, offers an expired page again
     by itself (at most three pages per tool and kind), and stops when the
     person closes a page or denies a request.
3. The call returns per tool `ready` and `what_happened` ("Signed in to GitHub
   as exampleuser."). `ready`: do the work, starting with a
   read-only check such as `auth.status` before a write. `not_ready`: tell the person plainly what is
   not set up and that they can do it any time with `/link <tool id>`; never
   ask again for something they closed or denied. When it returns a
   `workflow`, trusted code has closed its setup steps; mark its work step
   (`work_step_id`) running with `update_access_workflow`, and complete it
   when the person has the answer.

The person may also finish a setup with `/link` or `/auth ... team_client`
while the task waits; the run hears about it the same way. If the wrong
account was used (for example `auth.status` returns another username), call
`set_up_tools` again after the person unlinks it; a new link replaces the
owner's earlier link for that tool. Never put a credential key or value,
token, password, header value, endpoint, or environment material anywhere. The
account link form takes a new credential when none is stored yet; collect one
beforehand with a `secure_credential_collection_request` (with
`continue_task=true`, and wait for `credential_stored`) only when it must come
from a template the form cannot take, such as X's OAuth file (`xurl_oauth2`).
Every broker form a person answers has a **Decline** button (the `/auth model`
and `/upgrade` pages end with **Close** instead). A form that comes back
`credential_declined`, or a setup page that ends `declined`, means the person
chose not to give it: do not ask for the same form or page again in this task;
say what could not be done without it. When a declined sign-in's message says a
sign-in may remain, the person may already be signed in: say so, and suggest
`/auth status` rather than a new sign-in.

People can also set tools up themselves with one command for every tool's
account: `/link <tool id>` for their own sign-in or account, `/link <tool id>
team` for the team's (administrators only), and `/auth <provider> team_client`
for the team's sign-in app. The chat where they ran it gets one message saying
how it ended: linked or signed in, closed, expired, or not confirmed (then they
check Settings → Access → By Tool, or `/auth status` for sign-ins).

Model provider keys (the keys agents' model requests use) are not tool
credentials and never pass through you: an administrator saves each one for
its endpoint address with `/auth model`, which tests the key before storing it
and needs no working model. Anyone can save their own key for an endpoint
the team uses, or their own model (any provider and address) for all their
work, with `/auth model me`; agents then use it only for that person's work.
Administrators decide whether a person's work may use the team's keys
(`/user team-keys <usr_...> on|off`), and the team's model-key sharing
(`/accounts share model`, `/accounts private model`; shared until someone
chooses) decides it for people added from then on; someone without them and
without their
own model is told "You haven't set up your own model yet. Use /auth model me."
and their requests do not run; the message also names `/setup`, which lists
everything they still set up for their own work (a newly added person sees
that list on their first message). When a person reports that a model key was
rejected, asks to change one, or gets that message, tell them that: their own
key or model with `/auth model me`, the team's with `/auth model`
(administrators). Never ask for a key, never
put one in a file, setting or message, and never collect one with a credential
request. `/auth status` shows each endpoint's key state, including an
environment variable such as `LITELLM_API_KEY` overriding the saved key (then
the operator removes it from `team.env` and restarts the container).

For an installed MCP server that declares credential slots, the account link is
for `mcp:<connection_name>`. After a completed setup, retry: the server's tools
load by themselves on the next step. Do not create a duplicate connection or
edit YAML. Treat inventory `active` as installation state and
`operator_configured` as the configuration's baseline, not proof of successful
authentication.

The broker checks every `secure_cli` and MCP call against the access your
agent type holds and the access of the person the task is for. A refused call
returns `status: "access_denied"` with `tool_id` (for example `cli:google`,
`cli:github`, `mcp:<connection>`, or `http:<name>`), `operation`, `level`,
`reason`, and `next_step`. Call `request_access` with that `tool_id` and
`level` and a plain reason people will read; do not choose a
broader tool or level yourself. When TeamLead may hand the access on, you get
it at once. Otherwise your task pauses until a person decides in the Inbox,
and the call returns the decision. Never ask people to grant access in chat.

Retry only the same non-secret broker operation, and only when the result says
`granted`. An approval for reading only does not cover a write action. After
`denied`, do not retry or use another tool to get around it. Access does not
replace the broker's own checks: account links, credential ownership, provider
validation, action allowlists, expiry, and redaction still apply. With
authorization off, agents do not have the access tools; use the tool normally
(it is one of your default tools) and rely on the same broker checks.

## Discovering Stored Credentials

When the user asks what credentials are stored, available, or configured:

1. When a `credential_key` is known, when a recent
   `SecureCredentialCollectionResult` returned `credential_stored`, or when the
   user names a stored workflow credential, inspect catalog metadata first with
   `secure_cli` provider `credential_catalog` action `credential.get_metadata`.
2. Treat the current user's Sealbox tenant as the default live credential store
   for broad inventory, but
   do not use `sealbox.credential.search` as proof that a known catalog-managed
   credential is missing.
3. API tokens, OAuth client secrets, service-account files, and other custom
   secret fields may be stored as Sealbox `secret` records and referenced only
   through the catalog. They will not necessarily appear in Sealbox
   username/password `credential.search` results.
4. Use `secure_cli` with `provider="sealbox"` and
   `action="credential.search"` for metadata-only discovery of live
   username/password credential records when no catalog key is known.
5. Do not infer the answer from another user's result, Bitwarden status, memory, filesystem scans,
   environment variables, or credential templates alone.

## New Named Credentials

When a workflow needs a new named credential:

1. Use `secure_cli` provider `credential_catalog` template actions first:
   `template.list`, `template.get`, and `template.render_request`.
2. Prefer a repo built-in or approved template when one fits.
3. You may augment non-secret template details for the specific use case before
   prompting the user.
4. Propose the service, URL/domain, metadata-visible username/email, credential
   key, purpose, store target, field names, and source type. Use the field
   names the tool needs, so the account link form can offer the credential.
5. If required choices are missing or need approval, ask through a terminal
   `task_query` action.
6. Storing the credential does not link it. When a tool needs it, TeamArchitect
   requests an account link afterwards (see Tool Setup). A credential that
   only one tool's account needs, such as an API token, can instead be typed
   straight into the account link form.
- When the user has already chosen an API/token credential and identifies the
  service as GitHub, use the built-in `github_pat` template directly. Do not
  ask whether they want a GitHub username/password credential unless they
  explicitly change the credential kind away from API/token.

## Updating Or Repairing Credentials

- First call `credential_catalog.credential.get_metadata` for the named
  `credential_key` when available.
- Reuse the same `credential_key` in the secure credential collection request so
  the broker edits the existing password-manager item and refreshes catalog
  metadata.
- If no catalog metadata exists but the user names the exact key to repair,
  reuse that key.
- Do not invent a new credential key unless the user asks for a separate
  credential.
- `credential_catalog.credential.register_existing_source` registers only
  existing password-manager items (Bitwarden, 1Password, KeePass or Vault). It
  refuses environment variables, `*_FILE` pointers and `team.env`
  (`credential_env_source_unsupported`): never ask the broker to read a
  catalog credential from an environment variable or a Docker secret, and do
  not scan env vars or ask the person to paste the secret. Ask the person to
  enter it through the secure form instead.
- Older catalog entries that still name an environment variable no longer
  resolve (`credential_env_source_removed`). Ask the person to enter the
  credential again through the secure form with the same `credential_key`, or
  to link the account with `/link`. An entry whose only references are
  environment variables or Sealbox records can also be removed through the
  deletion form; one that also names an external password-manager item cannot,
  so re-entering it is the repair.
- Direct agent saves (`credential.collect` and
  `credential.register_existing_source`) cannot create or overwrite keys bound
  by an active account link (`credential_linked_key_form_only`), cannot edit or
  overwrite person-approved credentials (`credential_replacement_form_only`),
  and over an existing unlinked agent-created key cannot add, remove, or
  reclassify fields, change stored source references, or drop Sealbox records
  (for example adding a field, changing a secret field's source, or moving a
  Sealbox-backed key to another record). To update existing non-secret metadata
  on an unlinked agent-created key without rotating secrets, omit the existing
  secret fields from the request so they stay untouched; to rotate a secret
  field on an unlinked agent-created key, pass
  `value_source="store_generated_secret"` in `credential.collect`. Any change to
  a person-approved or linked credential, or any other layout or source change,
  is refused before writing; return a terminal
  `secure_credential_collection_request` action so the person decides through
  the secure form. Agent `credential.collect` also refuses `item_id`,
  `item_name` and `sealbox_key` and keys stored by `credential.capture_file`,
  `credential.register_existing_source` refuses Sealbox sources and
  password-manager items another key uses, and both actions refuse Sealbox
  records already referenced by another catalog key.
- When the person saves over an existing key through the secure form using a
  different item or field layout (or moving it to another source), the broker
  permanently deletes every version of the replaced Sealbox records. Confirm
  that consequence with the person before asking them to replace a key under a
  new layout.
- If a credential write fails with `credential_dropped_cleanup_pending`, tell
  the person that the broker is still removing an earlier Sealbox value for
  that record (it retries automatically within 6 hours) and ask them to try
  again later.
- If a successful storage result includes `dropped_records_not_deleted` with
  `dropped_cleanup_retry_scheduled: true`, tell the person that their new
  credential is stored and working, and that the broker queued the earlier
  replaced Sealbox record(s) for automatic deletion.

## Deleting Credentials

When the user asks to delete a credential:

1. Do not tell them to use the Sealbox CLI.
2. Do not attempt a direct destructive `secure_cli` action.
3. Identify the credential with `sealbox.credential.search` and, when available,
   `credential_catalog.credential.get_metadata`.
4. Return a terminal structured action with
   `action_type="secure_credential_collection_request"` and
   `secure_credential_collection_request.flow="credential_deletion"`.
5. Include the stable `credential_key`.
6. If the credential is only known from live Sealbox search metadata, include
   `source="sealbox"` and `source_item_id` from the Sealbox credential ref.

The gateway will show a broker-hosted deletion confirmation form, and the broker
will dispatch the current Sealbox all-version delete command after user
confirmation.

## Signups

For new service signups, attempt approved signup automation when practical. Stop
automation and request manual signup through the secure broker form if CAPTCHA,
bot detection, MFA, passkey-only registration, payment or identity verification,
blocked browser automation, repeated unexplained submission failure, or extra
human terms confirmation appears.

## Credentials for scheduled work

Use `inspect_scheduled_worker` to identify the current job and its declared tool
needs. Treat prospective readiness as provisional when an account link or
broker validation depends on concrete runtime input. Send missing tool or
account needs to TeamLead through `manager_escalation`; TeamLead uses the
collection and Tool Setup steps above. Never store credential keys
or values with the schedule. Keep a schedule-specific tool approval separate
from the account link and verify the concrete broker operation after repair.
