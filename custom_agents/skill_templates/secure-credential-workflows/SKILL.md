---
name: secure-credential-workflows
description: Use for credentialed tools, secure_cli, credential catalog work, password-manager storage, account links, brokered auth, secure HTTP requests, OpenShell credential leases, signup flows, or GitHub/Google/Bitwarden/Home Assistant credential workflows.
metadata:
  ua-tools: fn:access_workflows fn:access_proposals
---

# Secure Credential Workflows

Use this skill for credentials, authentication, password managers, brokered CLI/HTTP access (`secure_cli`), account links, credential collection forms, signups, and OpenShell leases.

For multi-step goals that also need tool access or follow-up work, map the complete flow first with `submit_access_workflow` (see `runtime-operations-workflows`). Reuse an existing account link; never re-link after a later setup timeout.

## Core Rules

- **Never handle secrets in chat or plain tool arguments.** Never ask a person to paste passwords, tokens, TOTP seeds, or credential files into chat, shell, Python, or normal tool inputs.
- **Broker-owned secret entry only.** To collect secrets from a person, return a terminal `secure_credential_collection_request` action (TeamArchitect only). Specialists escalate with `manager_escalation` (`escalation_type=needs_user_input`) naming the service and purpose. Never claim a form is ready in a normal `task_response`, and never use `credential_catalog.credential.collect` or `signup.prepare` to open a form.
- **Shell policy blocks credentialed CLIs and loopback.** Do not run `gh`, `gog`, `bw`, or localhost/loopback requests in `shell`. Use `secure_cli` (or broker-owned tools) instead.
- **Owner scope is automatic.** Never pass `canonical_user_id` or `owner_id` in tool parameters. Treat `canonical_user_required` as a runtime identity-routing failure, not a missing or expired credential.
- **Never repeat an identical broker validation error.** If `secure_cli` reports a missing/invalid `credential_key` or field, check nesting inside `secure_cli.params` and retry once with a corrected payload.
- **Plain-language completion summaries.** When a setup, form, signup, or deletion resumes the task, state the outcome naturally (naming the service/tool). Do not repeat machine codes, credential keys, link ids, or completed setup steps.

## Everyday `secure_cli` Quick Path (Already-Linked Tools)

When the person already has access and a linked account, call `secure_cli` directly without loading setup references:

- **Brokered HTTP (`provider="secure_requests"`):** `action="get"|"post"|"put"|"patch"|"delete"`, `params={"url": "https://...", "headers": {...}, ...}` (optional `body`/`json_body`/`query`). The broker injects the linked auth header automatically — never pass raw tokens.
- **GitHub (`provider="github"`):** `action="api.get"|"api.post"|...`, `params={"endpoint": "/repos/owner/repo/...", ...}`.
- **Other CLI providers (`gog`, `bw`, `xurl`, `hf_cli`, `homeassistant`, `credential_catalog`):** pass `provider`, `action`, and `params` matching the broker contract.

If a broker call returns `failure_stage=credential_resolution` with `provider_operation_attempted=false`, read `error_code`, `required_field`, `action_owner`, and `next_action` — do not claim the external service rejected auth.

## On-Demand References

Load a specific reference only when your task actually needs it:
`skills(skill_name="secure-credential-workflows", reference="<file>")`

- `tool-setup-and-account-links.md`: `set_up_tools`, OAuth/sign-ins, account links, team sign-in apps, discovering/creating/updating/deleting stored credentials, signups, and scheduled-work credentials.
- `temporary-credentials.md`: Short-lived temporary credentials and OpenShell credential leases.
- `secure-cli-providers.md`: Full `secure_cli` provider/action contracts, brokered HTTP & Porkbun API, GitHub, Home Assistant, X, Hugging Face, and brokered SSH credentials.
