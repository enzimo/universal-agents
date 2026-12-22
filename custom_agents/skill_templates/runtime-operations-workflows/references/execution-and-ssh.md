# Deterministic Execution Jobs, Managed Services, and SSH

## Deterministic execution jobs, services, and SSH

Use these tools for fixed code. Use manager schedules when each occurrence needs
reasoning, conversation context, delegation, or an Objective.

1. Call `list_execution_profiles` and select an exact operator-installed profile.
2. Call `promote_execution_revision` with one source filename. Python profiles
   perform compile-only validation. Current Rust profiles accept one source file and
   compile it with `rustc` inside OpenShell. Do not put secrets in source, arguments,
   or `non_secret_env_json`. Names beginning with `UA_` are reserved. Leave
   `broker_capability_binding_ids_json` empty: it is refused because execution
   secret injection is not installed.
3. For finite work, call `create_execution_job` with a one-shot, interval, or cron
   schedule. Set explicit missed-run and overlap policies. An empty one-shot time means
   now. Use `set_execution_job_enabled`, `list_execution_jobs`, and
   `list_execution_runs` for lifecycle and evidence.
4. For a long-running process, call `plan_managed_execution_service` (it creates and
   starts the service once approved). Only a Kubernetes revision and the `always`
   restart policy are valid. To start, stop, or remove one later, call
   `plan_managed_execution_service_state` with `running`, `stopped`, or `removed`.
   Each plan returns a `change_id`: show its effect to the person, then call
   `apply_change`. Verify with `list_managed_execution_services`.

Who decides what:

- Promoting revisions, creating and enabling jobs, and creating, opening, reading,
  resizing, and closing SSH sessions are write access to `fn:execution_control`,
  checked on every call. If a call is refused, use `request_access` for that tool.
- A job runs later, outside the task that created it, so activating one needs access
  that lasts beyond the task. Ask for `lifetime="until_revoked"` (or until a time); a
  one-time or task-only grant is refused when you activate the job. The controller
  checks the access again before every run, so a revoked grant stops the next run
  (`authorization_expired`). Do not imply that a completed creation workflow
  guarantees a later run.
- Managed services, enrolling a Sealbox-backed SSH host
  (`execution_ssh_target_enroll`), and delegating SSH session capabilities
  (`execution_ssh_interaction`) are exact changes an administrator approves in
  the Inbox. Your task waits in `apply_change` until they decide. If the
  service, revision, profile, target, or session changes first, the plan is
  refused; stage it again. Administrators can review enrolled SSH hosts and
  active delegated sessions and revoke or terminate them immediately in
  **Settings → Tasks → Brokered SSH**.
- With authorization off, explain the exact revision, schedule, service, or session,
  get the person's agreement, and pass `confirmed=true` (to `create_execution_job`
  with `activate=true`, `set_execution_job_enabled`, `create_execution_ssh_session`,
  or `apply_change`).

For an MCP service, declare the exact port, path, tool names, and target agent types.
Service readiness creates a pending MCP connection only. Installing it is an access
proposal (`propose_access_change` with `mcp_servers`) or an administrator's approval
in Settings, and each call follows grants on its `mcp:` tool. Do not claim that
creating the service grants an agent its tools.

For persistent program files, use a Kubernetes profile whose operator configured a
separate workload PVC. Code receives its path as `UA_DATA_DIR=/ua/data`. Do not try to
write into the promoted source or build artifact.

For SSH:

1. Call `list_execution_ssh_targets` to inspect installed or enrolled targets; never
   treat an agent-typed host key as trusted. To enroll a new Sealbox-backed host,
   TeamLead calls `probe_execution_ssh_host_key` (optional preview) and
   `plan_execution_ssh_target` (which probes the host key in the secure tool broker
   at staging), then `apply_change` for administrator approval in the Inbox.
2. Call `create_execution_ssh_session` and explain the pinned target, then
   `open_execution_ssh_session` (for interactive PTY work) or proceed directly to
   delegation for command-only bootstrap work.
3. Before typing, running remote commands, running one-time password key bootstrap,
   running unrestricted broker sudo, running named broker secret recipes, or
   uploading workspace bundles, call `plan_execution_ssh_interaction` with a
   mandatory time bound (`ttl_seconds` / `expires_at_utc`) and explicit capability
   flags (`allow_commands`, `allow_typing`, `allow_password_bootstrap`,
   `allow_broker_sudo`, `allow_workspace_transfer`, `allowed_secret_recipes_json`),
   then `apply_change` for administrator approval. Named secret recipes (such as
   `allowed_secret_recipes_json='["tailscale_up"]'`) can be approved on their own
   with `allow_broker_sudo=false` (and optionally `allow_password_bootstrap=true`)
   so least-privilege sessions can run approved recipes via
   `run_execution_ssh_sudo(secret_recipe=...)` while refusing free-form
   `run_execution_ssh_sudo(command=...)`. Recipe-only delegations cannot be
   combined with `allow_commands`, `allow_typing`, or `allow_workspace_transfer`
   on the same session because shell or file writes on the remote account could
   intercept broker `sudo` authentication; run key bootstrap and recipe-only
   steps before granting shell/upload access on a separate session, and rotate
   bootstrap passwords afterward.
4. Delegating a session to a worker type (`delegated_agent_type`): workers hold no
   lasting access of their own. TeamLead must hold delegable `fn:execution_control`
   access for the person's work (via `request_access` with `hand_on=True` if not
   already held), so the delegated worker receives `fn:execution_control` for that
   single task automatically (or by calling `request_access`) when it invokes the
   operational SSH tools. Both the broker access gate and `ExecutionAccessGuard`
   still enforce the exact delegated worker type, request, expiry, and approved
   capabilities on every call.
5. For `run_execution_ssh_command` and `run_execution_ssh_sudo`, poll long-running
   work with `get_execution_ssh_command`. On Linux/macOS, anything still running
   2 seconds after a command script exits is stopped (including slow output helper
   pipelines, so scripts logging through a helper should close output descriptors
   and wait for the helper before exiting); start intentional long-lived daemons
   in a new session (`setsid` on Linux, `launchctl` or a system service on macOS).
   Close the session when the task ends and inspect `list_execution_ssh_sessions`
   for `usable_in_this_request`, `typing_approved`, `broker_sudo_approved`,
   `approved_secret_recipes`, terminal state, and transcript references.

All Sealbox-backed SSH credentials, ephemeral `ssh-agent` sockets, live sessions,
and secret scrubbing stay inside the secure tool broker process; tool results never
expose private keys, passphrases, admin passwords, or Tailscale auth keys. A broker
restart marks live PTYs lost and sweeps leftover ephemeral directories at startup.
When a target has an operator-configured remote persistent session name, creating
and opening a new session reattaches to the remote `tmux` session; typing in it
needs a new approval.
