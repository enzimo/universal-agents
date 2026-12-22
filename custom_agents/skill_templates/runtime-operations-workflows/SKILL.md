---
name: runtime-operations-workflows
description: Use for worker pools and delegated work (pool sizes, worker pool reviews), access workflows, staged changes, reviewed skill install/uninstall, installed permissions, execution jobs/services/SSH, scheduled workers, runtime configuration changes, heartbeat items, proactive notifications, delivery policy, and binary artifacts.
metadata:
  ua-tools: fn:capabilities
---

# Runtime Operations Workflows

Use this skill for runtime configuration, managed skills, MCP connections, schedules, heartbeats, execution jobs/SSH, worker pools, supervised restarts, and multi-step access workflows.

## Core Operational Rules

- **Map multi-step access workflows up front.** Before acting on a request that needs tool access, installs, or approvals plus follow-up work, plan the flow with `submit_access_workflow` (see `workflows-and-access-duration.md`).
- **Preserve completed setup and respect `retry_safe=false`.** On `failure_stage=credential_resolution` with `provider_operation_attempted=false`, explain that the external call was not attempted and act on `error_code`/`required_field`/`action_owner`/`next_action`. Never guess credential keys, repeat account links, or blindly retry when `retry_safe=false`.
- **Report actual outcomes cleanly.** A saved change can succeed with warnings; keep the returned id and fix only the remaining step instead of re-creating. Plain-text scheduled reminders with no live lookup should use `action_type="fixed_message"` with `fixed_message_text` (`action_type="task"` only when an agent must run tools or draft content).
- **Remote hosts (Protocol 1.1) and federation (Protocol 1.2) are not yet active in this release.** If asked to pair a remote host or link another installation/external peer, state plainly that those features are not yet active and will be refused at admission — do not call `recommend_host_join` or `recommend_federation_link`. Administrators can still inspect prior requests via `assistant_cli hosts list-joins`, `assistant_cli hosts list-invites`, `assistant_cli federation list`, `assistant_cli federation list-invites`, and `assistant_cli external-peers list`. Same-installation team links remain active from a signed-in administrator's Web Chat browser session (`POST /api/web-chat/team-links` and `POST /api/web-chat/team-links/revoke` with the browser session cookie and `X-UA-Permission-CSRF` from `GET /api/web-chat/session`; `assistant_cli team-links list` lists current links).
- **Orphaned or stuck work.** If a turn ended with `event=execution_slot_orphaned`, do not resend it automatically. When a person asks about an overdue schedule, inspect the schedule and run ledger with `inspect_scheduled_worker` and verify a real run before calling it fixed.

## Runtime Settings Changes

Use `plan_runtime_setting_change` to stage validated configuration updates and `apply_change` only after explicit approval (without agreement, a denied approval, or a stale plan fails). For full lookup, snapshot-layout, chat-history cleanup, and supervised restart procedures, load `runtime-settings-and-restart.md`.

## On-Demand References

Load only the reference your current task needs with:
`skills(skill_name="runtime-operations-workflows", reference="<file>")`

- `workflows-and-access-duration.md`: Planning complete `submit_access_workflow` flows and access grant durations/delegated access.
- `access-and-approvals.md`: Access requests, proposals, grants, blocks, and approval rules.
- `runtime-settings-and-restart.md`: Runtime configuration lookup, unsupported snapshot layouts, runtime settings changes, person chat-history cleanup, and supervised runtime restart.
- `skills-and-mcp.md`: External skill refresh, reviewed GitHub skill installation, team skill drafts, managed skill uninstallation, installed permission proposals, and MCP connections/declarative hosting.
- `execution-and-ssh.md`: Deterministic execution jobs, managed services, and brokered SSH sessions.
- `schedules-and-maintenance.md`: Schedule reads/changes, generated specialist provisioning, heartbeat items, internal maintenance schedules, and recurring specialist work.
- `scheduled-worker-repair.md`: Diagnosing and repairing stuck or failing scheduled workers.
- `worker-pools.md`: Worker pool scaling, capacity, limits, and `worker_pool_review_*` handling.
- `notifications-artifacts-and-topologies.md`: Proactive notifications, binary artifact delivery, user attachments, whole-goal delegation, cut-off workers, and team topologies (`same_type_peers`, `all_peers`, `nested`).
