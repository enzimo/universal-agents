# Temporary Credentials and OpenShell Leases

## Temporary Credentials

- When the person asks to store a temporary password, token, or auth file,
  offer automatic deletion directly on the secure broker form by setting
  `expires_at` (timezone-aware UTC ISO-8601 timestamp) on
  `secure_credential_collection_request`. Convert relative or local wording
  such as "in 2 hours" or "Friday 5 PM" from the person's time zone to UTC.
- The person always decides on the form: the form pre-fills your proposed
  expiry in their local time, and they can choose a preset (15 minutes to 3
  months), pick another date and time, or untick automatic deletion.
- Never offer a reminder or scheduled message as a workaround for deleting a
  temporary credential. Temporary credentials stop working everywhere in the
  broker at their expiry time and are deleted automatically by the broker
  janitor, which also revokes any account links that used them and sends the
  link owner an Inbox notice with the `/link` command.
- Saving a new value without automatic deletion over a temporary credential
  through the secure form clears its expiry; direct agent `credential.collect`
  or `credential.register_existing_source` calls cannot set or clear an expiry.
  Both agent-callable saves (`credential.collect` and
  `credential.register_existing_source`) refuse to create or overwrite any key
  bound by an active account link (`credential_linked_key_form_only`) and refuse
  to edit, rotate, or overwrite person-approved credentials
  (`credential_replacement_form_only` — ask the person to use the secure broker
  form). Over an existing unlinked key created by that same agent action, field
  names and secret/non-secret status per field must stay identical (no field
  added, removed, or reclassified; adding a field always requires the person's
  secure form), only values of existing non-secret metadata fields may change,
  and every existing secret field either stays untouched (omit it from the
  request, or in `credential.register_existing_source` pass its exact current
  password-manager reference) or, in `credential.collect` only, rotates to a
  store-generated value (`value_source="store_generated_secret"`) on its
  existing stored record. You cannot rotate a field registered from an existing
  source; when rotating a username-and-password record, send the username field
  with kind `username`, `email` or `login` (otherwise
  `credential_rotation_username_required`, nothing written). You never name
  where a secret is stored (`credential_record_name_not_allowed`): agent
  `credential.collect` refuses `item_id`, `item_name` and `sealbox_key` (an
  existing key rotates on the record it already uses; a new key's Bitwarden
  item must not already exist), and `credential.register_existing_source`
  refuses `sealbox_key`, every Sealbox source and any password-manager item
  another key uses. Agent `credential.collect` also refuses secret values and
  refuses keys stored by `credential.capture_file`
  (`credential_captured_key_capture_only`: capture a new file into the key
  instead); `credential.register_existing_source` refuses inline secret
  values; both refuse Sealbox records already referenced by another catalog
  key; and every agent write records agent provenance rather than person
  approval.
- **Capturing a secret you already hold (`credential.capture_file`)**: when you
  already hold a temporary secret in a file (for example an auth file a sign-in
  wrote in the sandbox), store it in the verified person's Sealbox credential
  store with `secure_cli(provider="credential_catalog",
  action="credential.capture_file", params=...)` so its bytes never pass
  through a tool parameter or reply. **One narrow exception (owner-accepted)**:
  if you already hold a temporary password or token as text, you may write it
  once to a file inside the person's `scratch/` folder with the file tool and
  capture it immediately with `credential.capture_file` (the broker then
  deletes that file). For every other tool and parameter — including
  `credential.capture_file`, `credential.collect`, other `secure_cli` calls,
  and your reply — never pass a secret value in a tool parameter or message.
  - Required `params`: `path` (regular UTF-8 file in the person's folder or
    shared `team/` / `agents/`, no symbolic links; relative paths start in the
    person's folder), `credential_key` (already in normalized form: ASCII
    letters, digits, `.`, `_`, or `-`, starting and ending with a letter or
    digit, no surrounding spaces), `display_name`, `purpose`, and `expires_at`
    (required timezone-aware UTC ISO-8601 timestamp, 5 minutes to 90 days
    ahead; because the 5-minute floor moves with the clock, pick a time
    comfortably past it). Optional `field_name` (same normalized rule) defaults
    to `"secret"` (pass the specific field name an account link expects, such
    as `token` or `api_token`).
  - `credential.capture_file` works only for a verified person's task (never
    system work, never team scope) and refuses to replace a credential the
    person entered, an external-source key, or a team key. Capturing a
    credential does not link it to a tool; when a tool needs it, TeamArchitect
    requests an account link afterwards (see Tool Setup). After a successful
    save, the broker deletes the source file (check `source_file_deleted` and
    `source_file_status`), reports `replaced` (whether an earlier agent capture
    was replaced) and `linked_tools` (sorted tool ids whose active personal
    account links now use the stored value), and sends the person one Inbox
    notice — always when `linked_tools` is non-empty (even if
    `notify_on_agent_capture` is `false`; if immediate delivery fails, the
    maintenance janitor retries it automatically without duplicating it), and
    otherwise unless the operator turned routine capture notices off (check
    `notice_status`: `sent`, `off`, or `failed` beside `notice_sent`). If
    `field_name` does not cover every injection field read by active personal
    account links using `credential_key`, the broker refuses before writing
    with `capture_linked_field_mismatch` (re-run with the required `field_name`
    or pick a different `credential_key`).
  - **Checking the post-capture file state and timeouts**:
    - If `credential.capture_file` or `credential.collect` returns
      `outcome_unknown` (for example after a client timeout or connection drop),
      do not retry blindly — call `credential_catalog` action
      `credential.get_metadata` for `credential_key` first to check whether the
      save already succeeded before retrying.
    - If `source_file_changed_after_read` is `true` (`source_file_status` is
      `"changed_after_read"`), the source file was rewritten after the broker
      read it (for example a sign-in tool refreshed it), so the stored value
      may be stale and the newer file was left in place: **re-capture the
      updated file instead of deleting it**.
    - If `source_file_already_gone` is `true` (`source_file_status` is
      `"already_gone"`), the source file was already removed (for example by a
      concurrent capture) and nothing remains to delete.
    - Only when `source_file_status` is `"left_in_place"` (or after a refusal
      you will not retry and the file still exists) should you delete the
      secret file you wrote with the file tool so it does not linger in
      `scratch/`. Treat `capture_access_gate_required` as a broker fault to
      stop and report; treat `capture_folder_check_unavailable` as a transient
      check error worth one retry before reporting; treat
      `capture_links_check_unavailable` as either a transient access-store error
      or a missing broker access store — retry at most once, and if it fails
      again stop and report it as a broker fault. Tell the person in plain
      language that the temporary credential was saved (or replaced), when it
      will be deleted, and — when `linked_tools` is non-empty — which tools now
      use the new value, without repeating any secret or machine error code.

## OpenShell Credential Use

- OpenShell credential use is per use. Code in the OpenShell sandbox receives a
  linked account's values only as environment variables, and only when the
  tool's account names environment variables for its credential fields.
- Request a lease with `credential_catalog.credential.bind_for_openshell` and
  `params={"tool_id": "<tool id>"}`, for example `http:github`. The optional
  param is `provider_type` (default `generic`). The broker gives the values to
  the sandbox of the person the task works for; it picks that sandbox itself.
  This needs full access to that tool. The broker uses the tool's account link (the
  person's own first, then the team's while the team shares the tool) and
  returns a `lease_id` and the variable names, never the values.
- `account_link_missing` means no account is linked for that tool; follow
  Tool Setup. `account_link_has_no_environment` means the linked account
  names no environment variables, so there is nothing to give the sandbox. Use
  brokered web requests instead, or ask TeamLead to have the operator add
  environment variables to the tool definition and then link the account again.
- Release the lease with `credential_catalog.credential.release_openshell_binding`
  and its `lease_id` when finished.
- Never retrieve the password into shell, Python, task text, or normal tool
  params.
