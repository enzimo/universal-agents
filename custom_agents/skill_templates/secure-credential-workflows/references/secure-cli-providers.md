# `secure_cli` Providers, Brokered HTTP, and SSH Credentials

## Brokered HTTP Requests

For broker-proxied HTTP calls, prefer `secure_cli` provider `secure_requests`.
Use it like a brokered `requests` library:

- Pass method, URL, headers, query params, JSON/body, and timeout.
- Each request belongs to the web API tool (`http:*`) in the tool catalog that
  covers its host. The broker refuses a host that no web API tool covers
  (`access_unlisted_host`). Ask TeamLead to have the operator define a web API
  tool for that service, or use the web research tools for public pages.
- If that tool needs an account, the broker adds the linked credential where
  the tool definition says (a header or a query value) and sends it only to the
  tool's hosts. Requests carry no credentials and no `${...}` placeholders: the
  broker refuses placeholders (`api_request_placeholders_unsupported`) and
  refuses a header or query value that the linked account already sets
  (`api_request_header_reserved`).
- `account_link_missing` means no account is linked for that tool; follow
  Tool Setup.
- Redirects are not followed, so credentials never reach another host. A 3xx
  response includes `redirect_location`; make a new request to it, which the
  broker checks again.
- The broker returns only redacted response content.
- Do not use the Bitwarden provider, `bw`, shell, or Python to fetch or decrypt
  catalog-managed tokens.

The operator defines web API tools in the instance's `control/access/tools/`
folder: their hosts, any named routes with their levels, and which credential
field goes into which header or query value. Agents cannot define or change
them. `credential.api_request` behaves the same way as `secure_requests`.
Brokered web requests do not need `credential.bind_for_openshell`.

### Porkbun API

Porkbun accepts its keys in the `X-API-Key` and `X-Secret-API-Key` headers, so
the broker can add them. A credentialed Porkbun call needs:

- a web API tool for `api.porkbun.com` that the operator defined (for example
  `http:porkbun`), which sends the credential's `api_key` field in `X-API-Key`
  and its `secret_key` field in `X-Secret-API-Key`;
- a stored Porkbun credential with those fields, for example catalog key
  `porkbun_api`; and
- an account link from that credential to the tool.

1. Inspect the stored credential's metadata with this exact shape:

   ```json
   {
     "provider": "credential_catalog",
     "action": "credential.get_metadata",
     "params": {"credential_key": "porkbun_api"},
     "reason": "Inspect the stored Porkbun credential metadata."
   }
   ```

2. Call the current Porkbun API host through `secure_requests`. Use
   `json_body` for the request object so provider-compatible tool schemas do not
   confuse it with the boolean `json` option on `google.gog.exec`. The domain
   belongs in the `checkDomain/<domain>` URL path. Do not use `/domain/check`
   and do not move the domain into a `json_body.domain` field. Do not put keys
   in the body; the broker adds them as headers:

   ```json
   {
     "provider": "secure_requests",
     "action": "post",
     "params": {
       "url": "https://api.porkbun.com/api/json/v3/domain/checkDomain/example.com",
       "json_body": {},
       "timeout": 30
     },
     "reason": "Check example.com availability with the linked Porkbun account."
   }
   ```

   `access_unlisted_host` means no web API tool covers `api.porkbun.com`, and
   `account_link_missing` means no account is linked to it. Do not repeat the
   call; follow Brokered HTTP Requests or Tool Setup.

Use `https://api.porkbun.com`, not the retired `https://porkbun.com` API host.
Availability responses report `response.avail` as `yes` or `no`. The same
response contains the registration `price`, `firstYearPromo`, `regularPrice`,
`premium`, `minDuration`, and `additional.renewal` / `additional.transfer`
pricing. Use those fields for a single-domain availability-and-pricing request;
do not fetch the entire pricing catalog.

If the user asks for TLD catalog pricing independent of one domain, call the
public `POST /api/json/v3/pricing/get` endpoint with
`json_body: {"tlds": ["xyz"]}`. It does not require credentials. Never omit
`tlds` unless the full catalog is actually needed, because the unfiltered
response is large enough to exceed normal tool-result budgets.

A successful catalog lookup shows that the credential is stored, not that it is
linked to a tool.

## `secure_cli` Provider And Action Contract

Every call has top-level `provider`, `action`, `params`, and a concise non-secret
`reason`. Provider arguments belong inside `params`; never put a user/owner id or
raw credential in any field.

- `github` actions: `gh.exec`, `auth.status`, `auth.logout`, `auth.login.credential`,
  `repo.view`, `issue.list`, `issue.view`, `issue.create`, `issue.comment`,
  `pr.list`, `pr.view`, `pr.create`, `pr.comment`, `workflow.run.list`,
  `project.item.list`, `api.get`, and `api.post`.
  - If an action reports `auth_required` (`user_action` `/link cli:github`),
    the person has not signed in: follow Tool Setup (TeamLead calls
    `set_up_tools`; a specialist escalates). The person
    may also sign in themselves with `/link cli:github` for browser/MFA
    sign-in, `/link cli:github token` to paste a token, or `/link cli:github web-all`
    only after explicit approval for high-privilege scope. Never run or
    recommend shell `gh auth login`.
  - Use `gh.exec` with `{"argv": [...]}` only for a needed non-auth command
    without a first-class action. `argv` starts after the `gh` executable and is
    never a shell string. Put options after the full command
    (`["issue", "list", "--repo", "o/r"]`) and pass each short flag and its value
    as separate arguments (`"-X", "GET"`, not `"-XGET"`). File flags such as
    `--body-file`/`-F` accept only `-` with the text in `params.stdin`, and field
    values must not start with `@`. The broker disables prompts and rejects
    auth/config, extension/alias, secret/key, interactive-browser, local-copy,
    and non-GET/POST API calls.
  - `project.item.list` takes `owner`, `number` or `project_number`, and optional
    `limit`; use it first for Projects v2 boards. For uncovered Projects v2
    queries use `api.post` with `path="graphql"`; do not retry REST project paths
    or shell `gh project`.
  - `api.get` accepts only `path`. `api.post` accepts `path` plus optional JSON
    `body` and always uses POST. Do not send `method`, `field`, or argv-style
    params. For PATCH-only operations use an appropriate GraphQL mutation or
    report that the broker surface lacks the operation.
  - Issue/PR view and comment actions use `repo`, `number`, and comment `body`;
    `issue_number`, `pr_number`, and `pull_request_number` are accepted aliases.
  - `auth.login.credential` fetches the provider secret inside the broker and
    never returns it.
- `google` actions: `gog.exec`, `gmail_search`, `gmail_read`, `gmail_send`,
  `calendar_list`, `calendar_create`, `drive_list`, `drive_export`,
  `docs_export`, and `sheets_read`. Use `gog.exec` with `{"argv": [...]}` for a
  policy-approved non-auth command without a first-class action. It runs argv
  directly. Put options after the full command (`["gmail", "messages",
  "search", "from:x", "--max", "5"]`; only `--account` and output-format flags
  may come first) and pass short flags separately. Local files (`drive upload`,
  `--attach`, `--body-file`, `--out`, `--out-dir`, `@file` JSON) must be in this
  task's folders: the person's folder (relative paths start there) or the
  shared `team/` and `agents/` folders. They obey the same file access as your
  file tools: a blocked file or a folder you or your person may not use is
  refused with `access_denied` before the command runs; follow the reply's
  next step rather than trying the same file another way. Credential files
  (`.env`, `team.env`, `.ssh` keys, `.pem` files) are always refused with
  `sensitive_path_denied`; never rename or copy one to get past this. The broker copies
  them through a private folder, so links to other places are refused; outputs appear at the path you
  gave, listed in `local_files_written`. It refuses auth, credential, config,
  service-account, impersonation, verbose, self-update, local server, hook and
  whole-folder commands (`drive changes poll/serve`, `drive sync`,
  `appscript pull`, `update`, `mcp`, `backup`), and options such as `--home`,
  `--quota-project` or `--access-token`. Read-level commands run with gog's
  `--readonly`; `request blocked by --readonly` means the command needs write
  access.
  - Google and GitHub run only under the requesting person's own sign-in; the
    broker never uses another person's or an environment token. `auth_required`
    means that person has not signed in, and `google_oauth_client_missing` that
    the team's Google sign-in app is not set up (an administrator's step:
    `/auth google team_client`; the person may instead paste their own Desktop
    app client on the sign-in page). Follow Tool Setup: `set_up_tools`
    finds which it is and who can fix it. The person may also sign in themselves
    with `/link cli:google` (or `/link cli:google json_token` to import a gog
    token).
    `google_keyring_password_missing` is an operator setting
    (`GOG_KEYRING_PASSWORD`), not something a sign-in fixes.
- `bitwarden`, `onepassword`, `keepass`, and `vault` actions:
  `credential.search`, `credential.get_metadata`, and
  `credential.use_for_action`. Searches and reads return names, refs,
  usernames, URLs, and field labels only. Use `credential.use_for_action` or a
  target action such as `github.auth.login.credential`; never request a raw
  secret.
- `sealbox` actions: `credential.search`, `credential.get_metadata`, and
  `credential.use_for_action`. Search params are optional `query`, `key` or
  `name`, `username`, and `limit`. After search, metadata lookup accepts
  `item_id` or `item_name`/key. Search covers username/password credential
  records, not every catalog-backed Sealbox `secret` record.
- `secure_requests` actions: `request`, `get`, `post`, `put`, `patch`, `delete`,
  and `head`. Pass method/URL/headers/query params/JSON or body/timeout as
  appropriate. The host must belong to a web API tool (`http:*`); if that tool
  needs an account, the broker adds the linked credential. Never send a
  `credential_key` or `${...}` placeholder. `get`, `post`, and the other method
  actions always send that method; use `request` to choose one. Redirects are
  returned with `redirect_location`, not followed. The broker returns redacted
  response content.
- `credential_catalog` actions: `credential.collect`,
  `credential.capture_file`, `credential.get_metadata`,
  `credential.register_existing_source`,
  `template.list`, `template.get`, `template.render_request`,
  `credential.bind_for_openshell`,
  `credential.release_openshell_binding`, `credential.api_request`,
  `signup.prepare`, and `signup.execute_approved`.
  - Common collection templates include `generic_username_password`,
    `generic_signup_username_password`, `generic_api_token`,
    `generic_oauth_client_secret`, `generic_service_account_file`,
    `ssh_private_key`, and `ssh_host_bootstrap`.
    `credential.collect` is the broker-owned storage action for
    store-generated secrets and non-secret metadata (refusing agent-submitted
    secrets, agent-chosen `item_id`/`item_name`/`sealbox_key`, records shared
    with another catalog key, keys bound by an active account link,
    person-approved credentials, and keys stored by `credential.capture_file`;
    over an existing unlinked agent-created key, omit existing secret fields to
    leave them untouched while updating existing non-secret metadata, or pass
    `value_source="store_generated_secret"` to rotate them on their existing
    stored record, never a field registered from an existing source; editing
    person-approved or linked credentials, or adding, removing, or reclassifying
    fields, always requires the person's secure form);
    `signup.prepare` only validates. A user-facing form requires the terminal
    `secure_credential_collection_request` structured action.
  - `credential.capture_file` stores a temporary person-scoped Sealbox
    credential directly from a task file (required `path`, `credential_key`,
    `display_name`, `purpose`, `expires_at` 5 minutes to 90 days ahead;
    optional `field_name`, default `secret`), deletes the source file after
    commit (reporting `source_file_deleted`, `source_file_status`,
    `source_file_changed_after_read`, and `source_file_already_gone`), reports
    `replaced` and `linked_tools` (tell the person which tools now use the new
    value when `linked_tools` is non-empty), and reports `notice_status`
    (`sent`, `off`, or `failed`). See Temporary Credentials above; fix
    `capture_linked_field_mismatch` by passing the linked tool's `field_name`
    (or using a different `credential_key`), report
    `capture_access_gate_required` as a broker fault, and retry
    `capture_folder_check_unavailable` or `capture_links_check_unavailable` at
    most once before reporting a broker fault.
  - New instances default to `write_source="sealbox"`: username/password fields
    become Sealbox credential records, custom secret fields become Sealbox
    secrets, and the catalog retains only source refs.
  - `credential.register_existing_source` maps a catalog key's `field_name`
    to an existing password-manager source (`item_id` or `item_name` and
    `field_ref`), refusing environment variables and `team.env`
    (`credential_env_source_unsupported`), `sealbox_key`, every Sealbox source,
    and any password-manager item another catalog key uses. A spaced manager
    item name such as `team-nats-agents :: default :: home_assistant` is valid
    as `item_name`, but do not reuse it as the catalog key. `::` is valid
    inside a catalog key; ` :: ` with spaces is not. Keys bound by an active
    account link (`credential_linked_key_form_only`) and person-approved
    credentials (`credential_replacement_form_only`) are refused before probing
    any password manager. Over an existing unlinked agent-registered key, only
    existing non-secret metadata may change (omit existing secret fields to
    keep them untouched, or repeat their exact existing password-manager
    references).
  - `credential.collect` and `credential.register_existing_source` refuse with
    `credential_linked_key_form_only` if an active account link uses the key and
    with `credential_replacement_form_only` if the existing key is
    person-approved or saving over an existing agent-managed key would add,
    remove, or reclassify fields, change a secret's stored source reference, or
    drop any Sealbox record it currently uses (use
    `secure_credential_collection_request` so the person decides on the form).
    Either action can also return `credential_dropped_cleanup_pending` while a
    replaced Sealbox record is still waiting to be deleted (retried within
    6 hours), and a form save can report `dropped_records_not_deleted` with
    `dropped_cleanup_retry_scheduled: true` when the new credential is stored
    and cleanup of the older record is queued.
  - `credential.bind_for_openshell` takes the `tool_id` whose linked account
    code should use and returns a `lease_id`; release it afterward with
    `credential.release_openshell_binding` and that `lease_id`. See OpenShell
    Credential Use.
  - `credential.api_request` follows the same web API tool, account link, and
    no-placeholder rules as `secure_requests`.

The broker validates the provider/action pair and returns the valid action list
on an invalid action. Change an invalid payload materially before retrying.

## GitHub

For credentialed GitHub work, use `secure_cli` with `provider="github"` instead
of shelling out to `gh`.

- Prefer first-class broker actions when they exist.
- When no first-class action exists, use `action="gh.exec"` with an `argv` list
  containing arguments after the `gh` executable; do not pass a shell string.
- The broker executes argv without a shell and blocks auth/config/secret/local
  file escape paths. Put options after the full command and pass each short
  flag and its value as separate arguments.
- For GitHub Projects v2 / kanban item listing, use
  `action="project.item.list"` with `owner`, `project_number` or `number`, and
  optional `limit`.
- Do not try REST `/projects` endpoints for Projects v2.
- Do not retry raw `gh project ...` from shell.
- Use `action="api.post"` with `path="graphql"` only for Projects operations not
  covered by a first-class broker action or safe `gh.exec`.

## Home Assistant

- Home Assistant username/password is for browser login automation, not direct
  REST API password grants.
- For Home Assistant API work, use `home_assistant_api_token` or another API
  token template with credential key `home_assistant_token`.
- Call `/api/` or other Home Assistant REST endpoints through
  `secure_requests.get` or `secure_requests.request` with no credential in the
  request. This needs a web API tool for the Home Assistant host that the
  operator defined to send the token as `Authorization: Bearer <token>`, and an
  account link from the stored token to that tool (see Tool Setup).
- For site login, use the `home_assistant_login` or
  `generic_username_password` template. Code in OpenShell receives login values
  only through `credential.bind_for_openshell` (see OpenShell Credential Use).

## X and Hugging Face

Use the `xurl` and `hf-cli` skills for their exact broker request formats and
limits.
`xurl` provides `auth.status` and `post.create`; `huggingface` provides
`auth.status`, `file.download`, `file.upload`, and `model.info`. They take no
credential key or other account selector. For X the broker uses the person's
own X sign-in (`/link cli:x`) first, then the account linked to `cli:x` for the
team, only while the team shares X (X starts private). For Hugging Face it uses
the account linked to `cli:huggingface`, the person's own link first, then the
team's while the team shares Hugging Face. Never hydrate their credentials into
the agent's own shell.
When X has neither, the call fails with `x_account_missing` (`user_action`
`/link cli:x`): follow Tool Setup. TeamLead offers the person's own X sign-in
(`kind: sign_in`), or, only while the team shares X and for an intentionally
shared team account, a team account
link for `cli:x` (`kind: account_link`, `owner: team`, administrators only; the
form takes the `oauth_json` file, or collect it first with the `xurl_oauth2`
template). A Hugging Face token can be typed straight into the account link
form for `cli:huggingface`.
Reconcile unknown write outcomes before another publish or upload.

## Brokered SSH Credentials

When a person wants agents to connect to or bootstrap a remote host over
brokered SSH (see `runtime-operations-workflows`):

- Use the built-in `ssh_private_key` template (`ssh_public_key` metadata-visible,
  `ssh_private_key` secret file, optional `ssh_passphrase` secret) for key-based
  SSH access, and `ssh_host_bootstrap` (`username` metadata-visible,
  `admin_password` secret, optional `ssh_public_key` / `ssh_private_key` /
  `ssh_passphrase`, optional `tailscale_auth_key` secret) for initial host
  bootstrapping, unrestricted broker `sudo`, or named broker secret recipes
  (which can be approved without unrestricted root `sudo` on sessions without
  shell, typing, or upload access; run recipe-only bootstrap before granting
  shell/upload access on that remote account and rotate bootstrap passwords
  afterward).
- Collect missing SSH credentials through the broker's secure form
  (`secure_credential_collection_request`), never in chat, prompts, workspace
  files, or shell commands.
- Attach a stored Sealbox credential to a host only through TeamLead's staged
  `plan_execution_ssh_target` + `apply_change` workflow (administrator approval
  in the Inbox). The broker resolves keys, unlocks passphrases in a private
  ephemeral `ssh-agent`, injects `admin_password` or named secret fields via
  `SSH_ASKPASS` / `sudo -S`, and scrubs every touched secret from outputs and
  transcripts. Agents never receive the raw key, passphrase, password, or auth
  key.
