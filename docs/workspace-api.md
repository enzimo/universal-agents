# External Workspace API (`/api/workspace/*`)

The external workspace API lets a trusted external workspace server sign in as a
registered Universal Agents user, inspect and manage Web Chat threads (create,
rename, pin/unpin, snooze/dismiss, archive, restore, read messages, follow live
progress, download Web Chat attachments, and chat with thread references), read
and decide Access Inbox requests, inspect Access Map rules, inspect and control
Objectives and Tasks (including Objective tracking dates, needs, measurements,
and proposals), and subscribe to a resumable Server-Sent Events (SSE) stream of
user-scoped updates.

All browser `/api/web-chat/*` SameSite cookie, `Origin`, `Sec-Fetch-Site`, and
`X-UA-Permission-CSRF` protections remain unchanged and strictly separate.

## Configuration gate (off by default)

The API is **disabled by default** and must be opted in explicitly in the
gateway instance configuration (`config.yaml`):

```yaml
interactive_apps:
  plugins:
    builtin.internal_website:
      settings:
        workspace_api:
          enabled: true
```

- When `workspace_api.enabled` is `false` (default), every request under
  `/api/workspace/*` returns `404` JSON with `code: "workspace_api_disabled"`
  without checking credentials, consuming invites, or writing state.
- On startup, the internal website emits one structured log entry recording the
  configured state: `event=workspace_api_config_loaded enabled=True|False`.

## Security and trust boundary

- **Bearer-only channel isolation:** `/api/workspace/*` accepts only
  `Authorization: Bearer <access_token>` tokens issued by
  `POST /api/workspace/auth`. Browser cookies (`ua_web_chat_session`) and
  `X-Web-Chat-Session` headers are ignored on `/api/workspace/*`, and workspace
  bearer tokens are rejected on `/api/web-chat/*`.
- **Registered user tokens only:** `POST /api/workspace/auth` accepts only an
  active registered user's permanent Web Chat token. Host bootstrap tokens are
  refused with `403` (`code: "bootstrap_token_refused"`). Invalid, expired, or
  revoked tokens return `401`. One-time browser enrollment invite codes are
  rejected with `401` and are **not** consumed.
- **Web Chat channel and owner isolation:** All thread, message, live-progress,
  attachment, chat, Objective, and Task routes enforce both registered-user
  ownership and the Web Chat channel (`channel_name="website"`,
  `chat_id="web-chat"`). Foreign users' resources and non-Web-Chat sessions or
  attachments (such as Telegram or Discord) return `404 not_found`.
- **Keep user tokens isolated from agents:** Unlike `/api/web-chat/*`
  permission routes (which require a human browser session with SameSite cookie,
  same-origin `Origin`, and `X-UA-Permission-CSRF`),
  `POST /api/workspace/inbox/requests/{request_id}/decision` authorizes Access
  Inbox decisions using the user's bearer session. Only inbox review/decision,
  notices-read, and read-only access-map views are exposed; host joins,
  federation, team links, access-map writes, and grant revocation remain
  browser-only. Operators running an external workspace server must ensure
  coding or workspace agents cannot read the user's Web Chat token or workspace
  bearer token.
- **Audit tagging:** Decisions submitted through the workspace API are logged
  with `source=workspace_api` (`event=workspace_api_inbox_decision_applied` /
  `event=workspace_api_inbox_decision_refused`). Raw tokens are never logged.
- **Session TTL, caps, and revocation:**
  - Bearer sessions expire after **12 hours** (`43200` seconds). Clients must
    re-authenticate via `POST /api/workspace/auth` on `401`.
  - Sessions are stored keyed by SHA-256 digest (capped at **16** per user,
    evicting only that user's oldest session; capped at **1024** globally,
    returning `503` `code: "session_capacity_exceeded"` rather than evicting
    other users).
  - Underlying UA Web Chat token standing is re-verified via a read-only check
    off the event loop on every `GET /api/workspace/session` and every **60
    seconds** on regular calls and SSE ticks. Revoking or expiring a user's
    Web Chat token revokes all workspace sessions issued from it and closes
    their active SSE streams with `event: unauthorized`.
- Every `/api/workspace/*` response sets `Cache-Control: no-store` and
  `Pragma: no-cache`.

## Error format

Every `4xx` and `5xx` HTTP response from `/api/workspace/*` uses a uniform
`application/json` envelope (preserving non-body headers such as `Allow` on
`405`):

```json
{
  "status": "error",
  "code": "<stable_code>",
  "message": "<human-readable explanation>"
}
```

Stable error codes:

- `bad_request` (`400`): malformed JSON, invalid parameter, mismatched
  `session_key`/`session_id`, invalid cursor syntax, invalid `view`/`limit`,
  invalid `referenced_conversation_ids`, or invalid action/digest.
- `unauthorized` (`401`): missing, invalid, expired, or revoked bearer session
  or Web Chat user token.
- `forbidden` (`403`): caller lacks permission for the requested action or sent
  a disallowed privileged slash command on `/api/workspace/chat`.
- `bootstrap_token_refused` (`403`): host bootstrap token presented to
  `POST /api/workspace/auth`.
- `not_found` (`404`): unknown route, missing or foreign thread/attachment,
  non-Web-Chat session/attachment, or hidden inbox review.
- `workspace_api_disabled` (`404`): `workspace_api.enabled` is `false`.
- `method_not_allowed` (`405`): unsupported HTTP method (includes `Allow`).
- `conflict` (`409`): stale digest, duplicate session alias, open request lock,
  or backend refusal.
- `no_thread` (`409`): objective or task control requested without `session_key`
  when the user has no existing Web Chat thread yet (neither active nor
  archived).
- `refused` (`409`): access control service refused the decision.
- `thread_archived` (`409`): chat message sent to an archived thread.
- `thread_saved` (`409`): write, rename, placement, archive, restore, or chat
  attempted on a locked saved Knowledge Ask thread (also includes
  `saved_knowledge_page` and `saved_knowledge_url`).
- `gone` (`410`): requested attachment is no longer available on disk or failed
  integrity verification.
- `payload_too_large` (`413`): request body exceeds the gateway's maximum size
  limit.
- `unsupported_media_type` (`415`): unsupported media type on the request.
- `unprocessable_entity` (`422`): semantically invalid payload (for example an
  unacceptable `knowledge_view` on `POST /api/workspace/chat`).
- `service_unavailable` (`503`): required backend service is unavailable.
- `session_capacity_exceeded` (`503`): global workspace session limit reached.
- `timeout` (`504`): downstream team service timed out.
- `internal_error` (`500`): unexpected server failure (internal details are
  logged server-side and omitted from the response).
- `error` (any other `4xx`/`5xx` status): fallback code for HTTP statuses not
  listed above; clients should handle unknown codes by HTTP status code rather
  than failing deserialization on a closed enum.

## Endpoints

### Authentication and Capabilities

`POST /api/workspace/auth` and `GET /api/workspace/session` return an optional
`capabilities` object describing which workspace features this server serves.
`capabilities` is strictly informational about the server and **never grants
access**. Clients should inspect capability booleans rather than inferring
support from server version numbers or failed calls:

- `thread_rename`: `PATCH /api/workspace/sessions/{session_id}` rename support
- `thread_archive`: `POST /api/workspace/sessions/{session_id}/archive`
- `thread_restore`: `POST /api/workspace/sessions/{session_id}/restore`
- `thread_pin`: `PATCH /api/workspace/sessions/{session_id}` placement (`pin`/`unpin`/`snooze`/`dismiss`/`restore`/`clear_woke`)
- `thread_live_progress`: `GET /api/workspace/sessions/{session_id}/live-progress`
- `attachment_download`: `GET /api/workspace/attachments/{attachment_id}` (`true` when the gateway attachment runtime is attached)
- `objective_tracking`: Protocol 1.9 Objective tracking fields (`target_date`, `needs`, `measurements`, `proposals`, step dates/times, `root_session_key`, `root_session_status`, `next_scheduled_run`, `created_at`, `satisfied_at`)
- `thread_archived_list`: `GET /api/workspace/sessions?view=archived`
- `chat_recipient_lead`: optional `"recipient": "lead"` field on `POST /api/workspace/chat` to address the team lead directly without answering a waiting agent question

- `POST /api/workspace/auth`
  - Request JSON: `{"token": "<ua_web_chat_user_token>"}`
  - Complete example reply (`200`):
    ```json
    {
      "status": "ok",
      "access_token": "uaws_example_bearer_token",
      "token_type": "Bearer",
      "expires_at": 1798255683,
      "canonical_user_id": "user_alpha",
      "display_name": "User Alpha",
      "roles": [
        "owner"
      ],
      "assistant_name": "Assistant",
      "capabilities": {
        "thread_rename": true,
        "thread_archive": true,
        "thread_restore": true,
        "thread_pin": true,
        "thread_live_progress": true,
        "attachment_download": true,
        "objective_tracking": true,
        "thread_archived_list": true,
        "chat_recipient_lead": true
      }
    }
    ```
- `GET /api/workspace/session` (Bearer required)
  - Complete example reply (`200`):
    ```json
    {
      "status": "ok",
      "canonical_user_id": "user_alpha",
      "display_name": "User Alpha",
      "roles": [
        "owner"
      ],
      "expires_at": 1798255683,
      "assistant_name": "Assistant",
      "capabilities": {
        "thread_rename": true,
        "thread_archive": true,
        "thread_restore": true,
        "thread_pin": true,
        "thread_live_progress": true,
        "attachment_download": true,
        "objective_tracking": true,
        "thread_archived_list": true,
        "chat_recipient_lead": true
      }
    }
    ```
- `POST /api/workspace/logout` (Bearer required)
  - Revokes the caller's bearer token and wakes any active SSE stream for the
    user to close with `event: unauthorized`.
  - Complete example reply (`200`):
    ```json
    {
      "status": "ok"
    }
    ```

### Access Inbox and Access Map

All inbox and access-map endpoints require Bearer auth and enforce per-user
authorization via `GatewayAccessInbox` and `GatewayAccessMap`.

**Review card shapes and status values:**
- An **access request card** (`kind: "access"` or `kind: "change"`, built by
  `GatewayAccessInbox.review_view`) always carries the 41 fields shown below.
  Its `status` is one of `AccessRequestStatus`:
  - `waiting`: awaiting a decision (`can_decide: true` with non-empty `choices`
    when the signed-in person may decide it)
  - `granted`: approved by a person and applied (`can_decide: false`, `choices: []`)
  - `denied`: denied by a person (`can_decide: false`, `choices: []`)
  - `refused`: approved by a person, then refused when applied (see `apply_error`)
  - `withdrawn`: closed without a decision (for example when the waiting task
    ended, or with `withdrawal_reason: "task_moved"` when the task moved to
    another agent)
- A **staged change review card** (`kind: "change_review"`, built by
  `GatewayAccessInbox.change_review_view`) carries the exact same 41 fields
  **plus `case_id`** (42 fields total) and uses its own status values:
  `waiting`, `sending` (decision queued in the durable outbox), `kept`
  (`keep_current`), `used` (`use_change`), `stopped` (`stop_request`),
  `withdrawn` (see `withdrawal_reason`), or `expired`.
- A **notice row** (`GatewayAccessInbox.notice_view`) carries 7 fields:
  `notice_id`, `kind`, `title`, `summary`, `grant_id`, `created_at_utc`, and
  `read`.

- `GET /api/workspace/inbox`
  - Query: `notices=unread|all` (default `unread`), `offset` (default `0`),
    `limit` (default `20`, max `20`).
  - Complete example reply (`200`):
    ```json
    {
      "status": "ok",
      "reviews": [
        {
          "request_id": "access_req_3bc1ad63ab47",
          "kind": "access",
          "change_kind": null,
          "effect": [],
          "rows": [
            {
              "item_id": "access",
              "section": "access",
              "text": "WebResearchAgent: read-and-change access to Schedules",
              "flags": [],
              "keepable": true,
              "can_hand_on": false
            }
          ],
          "choice_effects": {
            "approve": {
              "task": "WebResearchAgent can use Schedules (read-and-change) for this task only; nothing is kept.",
              "kept": "TeamArchitect keeps read-and-change access to Schedules for your later tasks and gives it to WebResearchAgent and its other workers' tasks without asking; WebResearchAgent can use it now. Remove it on the Access page any time."
            },
            "approve_task": {
              "any": "WebResearchAgent can use Schedules (read-and-change) for this task only; nothing is kept."
            },
            "deny": {
              "any": "Nothing is given, and WebResearchAgent is told you said no."
            },
            "approve_read": {
              "task": "WebResearchAgent can use Schedules (read) for this task only; nothing is kept.",
              "kept": "TeamArchitect keeps read access to Schedules for your later tasks and gives it to WebResearchAgent and its other workers' tasks without asking; WebResearchAgent can use it now. Remove it on the Access page any time."
            }
          },
          "choice_effects_default": "kept",
          "keep_help": "Off: only for this task. On: TeamArchitect keeps it for you and gives it to WebResearchAgent and its other workers in later tasks, until it is removed.",
          "kept_item_ids": [],
          "title": "WebResearchAgent asks for read-and-change access to Schedules",
          "summary": "WebResearchAgent asks for read-and-change access to Schedules (until someone removes it).",
          "agent_type": "WebResearchAgent",
          "requested_by": null,
          "for_whose_work": "your work",
          "working_for_you": true,
          "working_for_name": "User Alpha",
          "recipient": "WebResearchAgent",
          "target": "fn:schedules",
          "target_name": "Schedules",
          "level": "write",
          "level_words": "read-and-change",
          "lifetime": "until_revoked",
          "lifetime_words": "until someone removes it",
          "expires_at_utc": null,
          "reason": "Schedule weekly release checks",
          "working_for": "user_alpha",
          "person_lacks_access": false,
          "task_id": "task_alpha_1",
          "status": "waiting",
          "withdrawal_reason": null,
          "created_at_utc": "2026-12-25T15:28:02.562955+00:00",
          "decision": null,
          "decided_by_name": null,
          "decided_at_utc": null,
          "apply_error": null,
          "can_decide": true,
          "choices": [
            {
              "choice": "approve",
              "label": "Approve"
            },
            {
              "choice": "approve_read",
              "label": "Approve reading only"
            },
            {
              "choice": "deny",
              "label": "Deny"
            }
          ],
          "follow_up_links": [],
          "follow_up_outcomes": [],
          "follow_up_settling": false,
          "follow_up_settling_until_utc": null
        }
      ],
      "notices": [
        {
          "notice_id": "access_notice_doc_1",
          "kind": "hand_down",
          "title": "TeamArchitect handed read access to WebResearchAgent",
          "summary": "WebResearchAgent received read access to Web research for this task.",
          "grant_id": "grant_doc_1",
          "created_at_utc": "2026-12-25T13:00:00+00:00",
          "read": false
        }
      ],
      "notices_offset": 0,
      "notices_total": 1,
      "notices_all_total": 1,
      "unread_notices": 1
    }
    ```
- `GET /api/workspace/inbox/counts`
  - Complete example reply (`200`):
    ```json
    {
      "status": "ok",
      "decidable_requests": 1,
      "unread_notices": 1
    }
    ```
- `GET /api/workspace/inbox/requests/{request_id}`
  - Returns one review card in any status (`404 not_found` when missing or not
    visible to the signed-in user).
  - Complete example reply (`200`, waiting request):
    ```json
    {
      "status": "ok",
      "review": {
        "request_id": "access_req_3bc1ad63ab47",
        "kind": "access",
        "change_kind": null,
        "effect": [],
        "rows": [
          {
            "item_id": "access",
            "section": "access",
            "text": "WebResearchAgent: read-and-change access to Schedules",
            "flags": [],
            "keepable": true,
            "can_hand_on": false
          }
        ],
        "choice_effects": {
          "approve": {
            "task": "WebResearchAgent can use Schedules (read-and-change) for this task only; nothing is kept.",
            "kept": "TeamArchitect keeps read-and-change access to Schedules for your later tasks and gives it to WebResearchAgent and its other workers' tasks without asking; WebResearchAgent can use it now. Remove it on the Access page any time."
          },
          "approve_task": {
            "any": "WebResearchAgent can use Schedules (read-and-change) for this task only; nothing is kept."
          },
          "deny": {
            "any": "Nothing is given, and WebResearchAgent is told you said no."
          },
          "approve_read": {
            "task": "WebResearchAgent can use Schedules (read) for this task only; nothing is kept.",
            "kept": "TeamArchitect keeps read access to Schedules for your later tasks and gives it to WebResearchAgent and its other workers' tasks without asking; WebResearchAgent can use it now. Remove it on the Access page any time."
          }
        },
        "choice_effects_default": "kept",
        "keep_help": "Off: only for this task. On: TeamArchitect keeps it for you and gives it to WebResearchAgent and its other workers in later tasks, until it is removed.",
        "kept_item_ids": [],
        "title": "WebResearchAgent asks for read-and-change access to Schedules",
        "summary": "WebResearchAgent asks for read-and-change access to Schedules (until someone removes it).",
        "agent_type": "WebResearchAgent",
        "requested_by": null,
        "for_whose_work": "your work",
        "working_for_you": true,
        "working_for_name": "User Alpha",
        "recipient": "WebResearchAgent",
        "target": "fn:schedules",
        "target_name": "Schedules",
        "level": "write",
        "level_words": "read-and-change",
        "lifetime": "until_revoked",
        "lifetime_words": "until someone removes it",
        "expires_at_utc": null,
        "reason": "Schedule weekly release checks",
        "working_for": "user_alpha",
        "person_lacks_access": false,
        "task_id": "task_alpha_1",
        "status": "waiting",
        "withdrawal_reason": null,
        "created_at_utc": "2026-12-25T15:28:02.562955+00:00",
        "decision": null,
        "decided_by_name": null,
        "decided_at_utc": null,
        "apply_error": null,
        "can_decide": true,
        "choices": [
          {
            "choice": "approve",
            "label": "Approve"
          },
          {
            "choice": "approve_read",
            "label": "Approve reading only"
          },
          {
            "choice": "deny",
            "label": "Deny"
          }
        ],
        "follow_up_links": [],
        "follow_up_outcomes": [],
        "follow_up_settling": false,
        "follow_up_settling_until_utc": null
      }
    }
    ```
- `POST /api/workspace/inbox/requests/{request_id}/decision`
  - Request JSON:
    `{"choice": "<choice>", "note": "", "keep": false, "kept_item_ids": [], "keep_hours": null, "hand_on": true}`
  - Valid `choice` values:
    - Access requests (`AccessReviewChoice`): `approve`, `approve_read` (read-only), `approve_task` (for the waiting task only), `approve_all` (approve whole change/proposal keeping proposed rows), or `deny`.
    - Staged change reviews (`CHANGE_REVIEW_CHOICES`): `keep_current`, `use_change`, or `stop_request`.
  - Optional checkbox fields forwarded directly to `GatewayAccessInbox.decide`:
    `keep` (bool), `kept_item_ids` (list of strings, up to 80), `keep_hours` (int), and `hand_on` (bool).
  - Returns `409 refused` if unauthorized or already decided, and `400 bad_request`
    if `request_id` contains control characters. Once decided, the returned
    review card has `can_decide: false`, `choices: []`, and its terminal status
    (such as `granted` or `denied`).
  - Complete example reply (`200`, approved):
    ```json
    {
      "status": "ok",
      "review": {
        "request_id": "access_req_3bc1ad63ab47",
        "kind": "access",
        "change_kind": null,
        "effect": [],
        "rows": [
          {
            "item_id": "access",
            "section": "access",
            "text": "WebResearchAgent: read-and-change access to Schedules",
            "flags": [],
            "keepable": true,
            "can_hand_on": false
          }
        ],
        "choice_effects": {
          "approve": {
            "task": "WebResearchAgent can use Schedules (read-and-change) for this task only; nothing is kept.",
            "kept": "TeamArchitect keeps read-and-change access to Schedules for your later tasks and gives it to WebResearchAgent and its other workers' tasks without asking; WebResearchAgent can use it now. Remove it on the Access page any time."
          },
          "approve_task": {
            "any": "WebResearchAgent can use Schedules (read-and-change) for this task only; nothing is kept."
          },
          "deny": {
            "any": "Nothing is given, and WebResearchAgent is told you said no."
          },
          "approve_read": {
            "task": "WebResearchAgent can use Schedules (read) for this task only; nothing is kept.",
            "kept": "TeamArchitect keeps read access to Schedules for your later tasks and gives it to WebResearchAgent and its other workers' tasks without asking; WebResearchAgent can use it now. Remove it on the Access page any time."
          }
        },
        "choice_effects_default": "kept",
        "keep_help": "Off: only for this task. On: TeamArchitect keeps it for you and gives it to WebResearchAgent and its other workers in later tasks, until it is removed.",
        "kept_item_ids": [],
        "title": "WebResearchAgent asks for read-and-change access to Schedules",
        "summary": "WebResearchAgent asks for read-and-change access to Schedules (until someone removes it).",
        "agent_type": "WebResearchAgent",
        "requested_by": null,
        "for_whose_work": "your work",
        "working_for_you": true,
        "working_for_name": "User Alpha",
        "recipient": "WebResearchAgent",
        "target": "fn:schedules",
        "target_name": "Schedules",
        "level": "write",
        "level_words": "read-and-change",
        "lifetime": "until_revoked",
        "lifetime_words": "until someone removes it",
        "expires_at_utc": null,
        "reason": "Schedule weekly release checks",
        "working_for": "user_alpha",
        "person_lacks_access": false,
        "task_id": "task_alpha_1",
        "status": "granted",
        "withdrawal_reason": null,
        "created_at_utc": "2026-12-25T15:28:02.562955+00:00",
        "decision": "approve",
        "decided_by_name": "User Alpha",
        "decided_at_utc": "2026-12-25T15:28:03.980571+00:00",
        "apply_error": null,
        "can_decide": false,
        "choices": [],
        "follow_up_links": [],
        "follow_up_outcomes": [],
        "follow_up_settling": false,
        "follow_up_settling_until_utc": null
      }
    }
    ```
- `POST /api/workspace/inbox/notices/read`
  - Request JSON: `{"all": true}` or `{"notice_ids": ["..."]}` (up to 100 IDs).
  - Complete example reply (`200`):
    ```json
    {
      "status": "ok",
      "marked": 1,
      "unread_notices": 0
    }
    ```
- `GET /api/workspace/access-map`
  - Query: `view=agents|people|tools|files` (default `agents`), `offset`
    (default `0`), `agent` (optional filter for `view=agents`).
  - Complete example reply (`GET /api/workspace/access-map?view=agents`, `200`;
    `block_tools` is abbreviated to two entries here, while a real reply lists
    every tool in the catalog):
    ```json
    {
      "status": "ok",
      "enabled": true,
      "view": "agents",
      "notice": "",
      "total": 2,
      "offset": 0,
      "page_size": 20,
      "has_more": false,
      "items": [
        {
          "key": "agent_type:TeamArchitect",
          "subject_kind": "agent_type",
          "subject": "TeamArchitect",
          "title": "TeamArchitect",
          "role_words": "Team lead",
          "standard": [
            {
              "target": "agent_runtime",
              "target_kind": "tool_set",
              "target_kind_words": "tool set",
              "target_name": "Agent runtime tools",
              "level": "full",
              "level_words": "full"
            },
            {
              "target": "team_lead_runtime",
              "target_kind": "tool_set",
              "target_kind_words": "tool set",
              "target_name": "Team lead tools",
              "level": "full",
              "level_words": "full"
            },
            {
              "target": "internet",
              "target_kind": "tool_set",
              "target_kind_words": "tool set",
              "target_name": "Internet access",
              "level": "read",
              "level_words": "read"
            },
            {
              "target": "team",
              "target_kind": "folder",
              "target_kind_words": "folder",
              "target_name": "the team/ folder",
              "level": "write",
              "level_words": "read-and-change"
            },
            {
              "target": "agents",
              "target_kind": "folder",
              "target_kind_words": "folder",
              "target_name": "the agents/ folder",
              "level": "write",
              "level_words": "read-and-change"
            }
          ],
          "grants": [],
          "blocks": [],
          "can_block": true
        },
        {
          "key": "agent_type:WebResearchAgent",
          "subject_kind": "agent_type",
          "subject": "WebResearchAgent",
          "title": "WebResearchAgent",
          "role_words": "Worker",
          "standard": [
            {
              "target": "agent_runtime",
              "target_kind": "tool_set",
              "target_kind_words": "tool set",
              "target_name": "Agent runtime tools",
              "level": "full",
              "level_words": "full"
            },
            {
              "target": "internet",
              "target_kind": "tool_set",
              "target_kind_words": "tool set",
              "target_name": "Internet access",
              "level": "read",
              "level_words": "read"
            },
            {
              "target": "team",
              "target_kind": "folder",
              "target_kind_words": "folder",
              "target_name": "the team/ folder",
              "level": "write",
              "level_words": "read-and-change"
            },
            {
              "target": "agents",
              "target_kind": "folder",
              "target_kind_words": "folder",
              "target_name": "the agents/ folder",
              "level": "write",
              "level_words": "read-and-change"
            }
          ],
          "grants": [
            {
              "grant_id": "grant_e8fd045b3385",
              "for_person_id": "user_alpha",
              "for_whose_work": "your work",
              "for_your_work": true,
              "status": "active",
              "target": "fn:schedules",
              "target_kind": "tool",
              "target_kind_words": "tool",
              "target_name": "Schedules",
              "level": "write",
              "level_words": "read-and-change",
              "lifetime": "task",
              "lifetime_words": "while one task runs",
              "expires_at_utc": null,
              "task_id": "req_work_1",
              "hand_on_words": "Cannot hand it on.",
              "chain": [
                "You",
                "WebResearchAgent"
              ],
              "given_by": "You",
              "reason": "Approved request from WebResearchAgent: Schedule weekly release checks",
              "created_at_utc": "2026-12-25T15:28:04.107928+00:00",
              "can_revoke": true,
              "grant_ids": [
                "grant_e8fd045b3385"
              ]
            }
          ],
          "blocks": [],
          "can_block": true
        }
      ],
      "block_tools": [
        {
          "tool_id": "internet",
          "display_name": "Internet access (all of it)"
        },
        {
          "tool_id": "cli:onepassword",
          "display_name": "1Password"
        }
      ],
      "starter_profile": {
        "current": null,
        "choices": [
          {
            "name": "trusted",
            "display_name": "Trusted team",
            "description": "TeamLead gets full access to the standard tool set and may run shell commands and Python in the sandbox, and may give both to workers without asking you; you get a notice each time. For an administrator, TeamLead may also switch agents' models without asking; you get a notice each time. TeamLead may also look up your saved credentials (names and usernames, never the secrets) without asking; using or saving one still asks you."
          },
          {
            "name": "careful",
            "display_name": "Careful team",
            "description": "TeamLead gets read access to the standard tool set and may give it to workers; any change needs your approval."
          },
          {
            "name": "manual",
            "display_name": "Manual",
            "description": "TeamLead gets nothing; every access is asked for."
          }
        ]
      },
      "history_cleanup": {
        "available": true,
        "on": false,
        "grant_id": null,
        "description": "When you ask TeamLead to delete your old chats or finished tasks, it does so without asking you to approve each clean-up, and you get a notice of what was deleted. Off: you approve each clean-up in the Inbox. Only you can turn this on, and TeamLead never passes it on. Remembered facts are kept; you manage them under Memories."
      },
      "focus_key": "",
      "focus_missing": false
    }
    ```

### Web Chat Threads, Live Progress, Attachments, and Chat / Steering

All thread endpoints require Bearer auth and expose only the signed-in user's
Web Chat threads (`channel_name="website"`, `chat_id="web-chat"`), never
Telegram or Discord channel histories.

- `GET /api/workspace/sessions`
  - Query: `view=active|archived` (default `active`). Invalid `view` values
    return `400 bad_request`.
  - Default (`view=active` or omitted): returns up to `100` active Web Chat
    threads under `sessions` and archived saved Knowledge Ask threads under
    `archived_sessions`. The reply always includes `"truncated"` (`true` when
    more active Web Chat threads exist beyond the 100-row cap, `false`
    otherwise) so a display does not mistake an unreturned thread for a deleted
    one.
  - Complete example reply (`GET /api/workspace/sessions`, `200`):
    ```json
    {
      "status": "ok",
      "sessions": [
        {
          "session_key": "session_97ddf6c0a05f",
          "session_alias": "Q1 Release Plan",
          "conversation_id": "conversation_id_a7c1bd68feb9",
          "title": "Q1 Release Plan",
          "updated_at": "2026-12-25T15:28:03.395139+00:00",
          "parallel_thread": true,
          "last_message": {
            "role": "assistant",
            "text": "Reply: For proposal obj_prop_rollout, go with option obj_opt_canary (5% canary).",
            "created_at": "2026-12-25T15:28:03.524024+00:00"
          },
          "last_activity_at": "2026-12-25T15:28:03.524024+00:00",
          "last_sequence": 2,
          "needs_you": null,
          "needs_you_agent_type": null,
          "needs_you_agent_lead": false,
          "needs_you_agent_name": null,
          "pinned": true,
          "list_state": null,
          "snoozed_until": null,
          "trail": {
            "entries": [],
            "has_older": false,
            "agents": []
          },
          "working": [],
          "waiting_for": null,
          "claims": [],
          "claims_total": 0
        }
      ],
      "archived_sessions": [
        {
          "session_key": "website:web-chat:alpha-saved-ask-1",
          "session_alias": "Ask: Q2 Rollout",
          "conversation_id": "conv_saved_ask_1",
          "title": "Ask: Q2 Rollout",
          "updated_at": "2026-12-25T15:28:03.489116+00:00",
          "last_activity_at": null,
          "last_sequence": 0,
          "saved_knowledge_page": "personal/ask-20261220-q2-rollout",
          "saved_knowledge_url": "/knowledge?space=personal&page=ask-20261220-q2-rollout",
          "read_only": true
        }
      ],
      "event_cursor": "eyJraW5kIjoiZXZlbnRzIiwic2VxdWVuY2UiOjIsInN0cmVhbSI6IndlYl9zdHJlYW1fMTFlNjg2MDQ2YTRhIiwidiI6MX0",
      "threads_revision": "a044eb687184fa18ddf771e30e60fab6",
      "truncated": false
    }
    ```
- `GET /api/workspace/sessions?view=archived`
  - Query: `limit` (default `50`, max `100`, must be a positive integer),
    `before` (optional opaque cursor from the previous page's `next_before`).
    Invalid `limit` or malformed `before` returns `400 bad_request`.
  - Lists the signed-in user's ordinary archived Web Chat threads **newest
    first** under `sessions` using the exact same row shape as the active list,
    with `next_before` (`string` or `null`) for keyset pagination and
    `"truncated"` (`true` when more archived threads exist beyond this page,
    `false` otherwise). Excludes
    saved Knowledge Ask threads, empty delivery threads, other users' threads,
    and non-Web-Chat channels.
  - Complete example reply (`GET /api/workspace/sessions?view=archived&limit=1`, `200`):
    ```json
    {
      "status": "ok",
      "sessions": [
        {
          "session_key": "session_09045589c34d",
          "session_alias": "Budget Review",
          "conversation_id": "conversation_id_f45f954bb2d6",
          "title": "Budget Review",
          "updated_at": "2026-12-25T15:28:03.549108+00:00",
          "parallel_thread": true,
          "last_message": null,
          "last_activity_at": null,
          "last_sequence": 0,
          "needs_you": null,
          "needs_you_agent_type": null,
          "needs_you_agent_lead": false,
          "needs_you_agent_name": null,
          "pinned": false,
          "list_state": null,
          "snoozed_until": null,
          "trail": {
            "entries": [],
            "has_older": false,
            "agents": []
          },
          "working": [],
          "waiting_for": null,
          "claims": [],
          "claims_total": 0
        }
      ],
      "next_before": null,
      "truncated": false
    }
    ```
- `POST /api/workspace/sessions`
  - Creates a new active Web Chat thread for the signed-in user and notifies
    `thread.status`.
  - Complete example reply (`201`):
    ```json
    {
      "status": "ok",
      "session": {
        "session_key": "session_97ddf6c0a05f",
        "session_alias": null,
        "conversation_id": "conversation_id_a7c1bd68feb9",
        "title": null,
        "updated_at": "2026-12-25T15:28:03.379784+00:00",
        "parallel_thread": true
      },
      "event_cursor": "eyJraW5kIjoiZXZlbnRzIiwic2VxdWVuY2UiOjAsInN0cmVhbSI6IndlYl9zdHJlYW1fMTFlNjg2MDQ2YTRhIiwidiI6MX0"
    }
    ```
- `PATCH /api/workspace/sessions/{session_id}`
  - Applies exactly one thread update per request (sending more than one kind of
    change returns `400 bad_request`) and notifies `thread.status`:
    - **Rename:** `{"session_alias": "New Name"}` or `{"title": "New Name"}`
      (`409 conflict` on duplicate alias; `400 bad_request` on reserved
      Knowledge Ask prefix). Complete example reply (`200`):
      ```json
      {
        "status": "ok",
        "session_key": "session_97ddf6c0a05f",
        "session_alias": "Q1 Release Plan"
      }
      ```
    - **Placement:** `{"thread_action": "pin|unpin|snooze|dismiss|restore|clear_woke"}`
      (`snooze` requires `snooze_until` and `seen_sequence`; `dismiss` requires
      `seen_sequence`). Complete example reply (`200`):
      ```json
      {
        "status": "ok",
        "session_key": "session_97ddf6c0a05f",
        "thread_action": "pin"
      }
      ```
    - **Concurrent execution switch:**
      `{"parallel_thread": true|false, "conversation_id": "<current_conversation_id>"}`
      (`409 conflict` if `conversation_id` is stale or a request is open).
      Complete example reply (`200`):
      ```json
      {
        "status": "ok",
        "session_key": "session_97ddf6c0a05f",
        "conversation_id": "conversation_id_a7c1bd68feb9",
        "parallel_thread": false
      }
      ```
  - Returns `404 not_found` for missing, foreign, or non-Web-Chat threads and
    `409 thread_saved` for locked saved Knowledge Ask threads.
- `POST /api/workspace/sessions/{session_id}/archive`
  - Archives an active Web Chat thread and notifies `thread.status`,
    `objective.updated`, and `task.updated`.
  - Complete example reply (`200`):
    ```json
    {
      "status": "ok"
    }
    ```
  - Returns `404 not_found` for missing, foreign, or non-Web-Chat threads and
    `409 thread_saved` for locked saved Knowledge Ask threads.
- `POST /api/workspace/sessions/{session_id}/restore`
  - Restores an ordinary archived Web Chat thread back to `"active"` (idempotent
    if already active), clears hidden placement, and notifies `thread.status`,
    `objective.updated`, and `task.updated`.
  - Complete example reply (`200`):
    ```json
    {
      "status": "ok"
    }
    ```
  - Returns `404 not_found` for missing, foreign, or non-Web-Chat threads and
    `409 thread_saved` for locked saved Knowledge Ask threads.
- `GET /api/workspace/sessions/{session_id}/messages`
  - Query: `before` (optional opaque cursor), `limit` (default `50`),
    `turn_count=1` (optional; adds `turn_count` to the reply).
  - Returns `404 not_found` for missing, foreign, or non-Web-Chat threads.
    Includes `session_title` when the thread has a title and
    `saved_knowledge_page` / `saved_knowledge_url` for saved Knowledge Ask
    threads.
  - Complete example reply (`200`):
    ```json
    {
      "status": "ok",
      "schema_version": 1,
      "messages": [
        {
          "schema_version": 1,
          "message_id": "web_msg_1b2728484b0e",
          "client_request_id": "req-doc-chat-1",
          "access_request_id": null,
          "session_key": "session_97ddf6c0a05f",
          "conversation_id": "conversation_id_a7c1bd68feb9",
          "session_sequence": 1,
          "event_sequence": 1,
          "role": "user",
          "content": "For proposal obj_prop_rollout, go with option obj_opt_canary (5% canary).",
          "message_type": "user_message",
          "message_level": "normal",
          "correlation_id": null,
          "attachments": [],
          "knowledge_view_summary": null,
          "delivery_status": "accepted",
          "created_at_utc": "2026-12-25T15:28:03.509254Z"
        },
        {
          "schema_version": 1,
          "message_id": "web_msg_30a60cd66889",
          "client_request_id": null,
          "access_request_id": null,
          "session_key": "session_97ddf6c0a05f",
          "conversation_id": "conversation_id_a7c1bd68feb9",
          "session_sequence": 2,
          "event_sequence": 2,
          "role": "assistant",
          "content": "Reply: For proposal obj_prop_rollout, go with option obj_opt_canary (5% canary).",
          "message_type": "assistant_message",
          "message_level": "normal",
          "correlation_id": "corr_reply",
          "attachments": [],
          "knowledge_view_summary": null,
          "delivery_status": "presented",
          "created_at_utc": "2026-12-25T15:28:03.524024Z"
        }
      ],
      "before_cursor": null,
      "has_more": false,
      "session_status": "active",
      "conversation_id": "conversation_id_a7c1bd68feb9",
      "session_title": "Q1 Release Plan",
      "event_cursor": "eyJraW5kIjoiZXZlbnRzIiwic2VxdWVuY2UiOjIsInN0cmVhbSI6IndlYl9zdHJlYW1fMTFlNjg2MDQ2YTRhIiwidiI6MX0"
    }
    ```
- `GET /api/workspace/sessions/{session_id}/live-progress`
  - Returns owner-scoped live TeamLead working/thinking and delegation progress
    for a running answer on the thread.
  - Complete example reply (`200`, idle):
    ```json
    {
      "status": "ok",
      "schema_version": 1,
      "active": false,
      "session_key": "session_97ddf6c0a05f",
      "conversation_id": "conversation_id_a7c1bd68feb9",
      "top_level_task_id": null,
      "stage": null,
      "steps": [],
      "delegated_total": 0,
      "delegated_responded": 0,
      "source": "idle"
    }
    ```
  - Returns `404 not_found` for missing, foreign, or non-Web-Chat threads.
- `GET /api/workspace/attachments/{attachment_id}`
  - Downloads a staged or uploaded Web Chat attachment belonging to the
    signed-in user's Web Chat thread (`channel_name="website"`,
    `chat_id="web-chat"`).
  - Returns raw file bytes with `Content-Type`, `Content-Disposition`,
    `X-Content-Type-Options: nosniff`, and `Cache-Control: no-store`.
  - Returns `404 not_found` for missing attachments, foreign owners, orphan
    attachments whose session row is missing, or attachments on non-Web-Chat
    channels (Telegram/Discord). Returns `410 gone` (JSON error envelope) when
    the staged file was cleaned up or fails SHA-256 verification.
- `POST /api/workspace/chat`
  - Accepts `application/json` or `multipart/form-data`.
  - Fields:
    - `session_key` (or `session_id` alias; if both are given they must match)
    - `client_request_id` (required idempotency key matching
      `^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$`)
    - `message`
    - `conversation_id` (optional; `409 conflict` if it does not match the
      server session)
    - `knowledge_view` (optional JSON object, or JSON-encoded string in
      multipart)
    - `referenced_conversation_ids` (optional JSON array of up to 5 non-empty
      conversation IDs belonging to the signed-in user, or a JSON-encoded array
      string in `multipart/form-data`; referencing the current conversation
      returns `400 bad_request`, and referencing any missing or foreign
      conversation returns `403 forbidden` fail-closed before storing uploads or
      dispatching work). When accepted and forwarded to the team lead, the reply
      sets `"referenced_conversations_sent": true`.
    - `recipient` (optional; only accepted when `capabilities.chat_recipient_lead`
      is `true`, in JSON or as a single non-file text field in
      `multipart/form-data`). Its only valid value is `"lead"`; any other value
      (including `null`, blank/whitespace text, a different string, non-string
      types, a file part named `recipient`, or repeated `recipient` parts) is
      refused with `400 bad_request` before anything is stored. When `"lead"` is
      sent, the message is never taken as the answer to a waiting agent
      question: it goes to the team lead as an ordinary message in the same
      thread. Sending `"recipient": "lead"` does not close a waiting question;
      that question can still be answered by a later message without `recipient`
      until it expires or its task ends. Like any ordinary message sent while a
      request is running, it withdraws change reviews that are open for the
      sender in that thread. The field grants no new authority
      (same bearer sign-in, thread ownership, slash-command restrictions,
      archived/saved Ask refusals, and never decides an Access Inbox request).
      Omitting `recipient` keeps the default behavior.
  - Replaying the same `client_request_id` on the same thread returns the
    recorded exchange without dispatching a duplicate turn. When `recipient` is
    omitted and the thread has a waiting question, the message steers/answers
    that pending query.
  - **Archived threads:** Sending a chat message to an archived thread is
    always refused with `409 thread_archived` (restore the thread first or send
    in another active thread).
  - **Answering Objective proposals:** When an Objective has an open entry in
    `proposals`, external displays should **always** send `"recipient": "lead"`
    on `POST /api/workspace/chat` in the Objective's thread (when
    `capabilities.chat_recipient_lead` is `true`, naming the `proposal_id` and
    chosen option) so the choice reaches the team lead even while another
    agent's question waits in that thread. Proposals are conversational choices
    only: answering a proposal **never decides access**, **never approves an
    Access Inbox request**, and **never starts or stops work directly**; the
    team lead reads the chat message and updates the proposal state and plan.
    Any proposal still stored as `open` on a closed Objective (`satisfied`,
    `abandoned`, `deleting`, or `deleted`) is returned with
    `state: "withdrawn"`.
  - **Slash-command restriction:** Privileged administrative/credential slash
    commands (`/user`, `/access`, `/auth`, `/link`, `/accounts`, `/setup`,
    `/mcp`, `/disable`, `/upgrade`) are refused with `403 forbidden` on
    `/api/workspace/chat` so a derived 12-hour bearer session cannot mint
    permanent tokens or bypass Access Inbox controls. Non-Web-Chat session keys
    (such as Telegram or Discord sessions) are rejected with `404 not_found`.
  - Complete example reply (`200`):
    ```json
    {
      "status": "ok",
      "session_key": "session_97ddf6c0a05f",
      "conversation_id": "conversation_id_a7c1bd68feb9",
      "messages": [
        {
          "schema_version": 1,
          "message_id": "web_msg_1b2728484b0e",
          "client_request_id": "req-doc-chat-1",
          "access_request_id": null,
          "session_key": "session_97ddf6c0a05f",
          "conversation_id": "conversation_id_a7c1bd68feb9",
          "session_sequence": 1,
          "event_sequence": 1,
          "role": "user",
          "content": "For proposal obj_prop_rollout, go with option obj_opt_canary (5% canary).",
          "message_type": "user_message",
          "message_level": "normal",
          "correlation_id": null,
          "attachments": [],
          "knowledge_view_summary": null,
          "delivery_status": "accepted",
          "created_at_utc": "2026-12-25T15:28:03.509254Z"
        },
        {
          "schema_version": 1,
          "message_id": "web_msg_30a60cd66889",
          "client_request_id": null,
          "access_request_id": null,
          "session_key": "session_97ddf6c0a05f",
          "conversation_id": "conversation_id_a7c1bd68feb9",
          "session_sequence": 2,
          "event_sequence": 2,
          "role": "assistant",
          "content": "Reply: For proposal obj_prop_rollout, go with option obj_opt_canary (5% canary).",
          "message_type": "assistant_message",
          "message_level": "normal",
          "correlation_id": "corr_reply",
          "attachments": [],
          "knowledge_view_summary": null,
          "delivery_status": "presented",
          "created_at_utc": "2026-12-25T15:28:03.524024Z"
        }
      ],
      "event_cursor": "eyJraW5kIjoiZXZlbnRzIiwic2VxdWVuY2UiOjIsInN0cmVhbSI6IndlYl9zdHJlYW1fMTFlNjg2MDQ2YTRhIiwidiI6MX0",
      "knowledge_view_sent": false,
      "referenced_conversations_sent": true
    }
    ```

### Objectives and Tasks

Objective and task endpoints require Bearer auth and never create synthetic
sessions on read.

**Default session fallback rule (`default_session_key`):**
When `session_key` is omitted on Objective or Task endpoints (and inside the
SSE broker's Objective and Task probes), the gateway resolves an owner-checked
Web Chat context in this order:
1. The signed-in user's most recent visible active Web Chat thread
   (`channel_name="website"`, `chat_id="web-chat"`), skipping empty pinned
   delivery threads such as `Updates` or `Memory review`.
2. If the user has no active Web Chat thread, their newest ordinary archived
   Web Chat thread (`status="archived"`, `saved_knowledge_page IS NULL`).
   Archiving a user's last open thread therefore keeps Objectives, Tasks,
   `root_session_status: "archived"`, and Objective controls working without
   emitting false removals. (Chat messages to an archived thread are still
   refused with `409 thread_archived`.)
3. Only when the user has neither an active nor an ordinary archived Web Chat
   thread yet do read endpoints return empty lists and control endpoints return
   `409` with `code: "no_thread"`.

If `session_key` is supplied explicitly, it must belong to the signed-in user
on the Web Chat channel (`404 not_found` otherwise).

- `GET /api/workspace/objectives`
  - Query: optional `session_key`.
  - Objective tracking fields carried on every `WebObjectiveV1` item (all
    optional/nullable when not recorded; missing dates stay `null` and are
    never guessed):
    - `created_at` (UTC ISO timestamp or `null`)
    - `satisfied_at` (UTC ISO timestamp or `null`)
    - `root_conversation_id` (conversation ID or `null`; omitted/null fail-closed if the conversation belongs to another person)
    - `root_session_key` (Web Chat `session_key` when the root conversation or `spawn_task` creating request maps to an owner-accessible Web Chat session; `null` for Telegram/Discord or unknown threads)
    - `root_session_status` (`"active"` or `"archived"` when `root_session_key` is present; `null` otherwise)
    - `target_date` (`YYYY-MM-DD` or `null`)
    - `next_scheduled_run` (earliest valid upcoming UTC ISO run timestamp across enabled linked schedules and active work policy, or `null`)
    - `needs` (up to 25 same-owner cross-objective needs: `need_id`, `from_objective_id`, `what`, `needed_by` (`YYYY-MM-DD` or `null`), `state` (`"open"` | `"met"`), `updated_at`, `target_missing` (`true` if the referenced objective was deleted/is no longer present))
    - `measurements` (up to 12 series per objective: `measurement_id`, `name`, `unit`, `target` (`number` or `null`), `better_direction` (`"higher"` | `"lower"`), `points` (up to 60 dated points sorted ascending by `date` (`YYYY-MM-DD`), finite `value`, optional `note`; newer points beyond 60 thin the oldest point), `updated_at`)
    - `proposals` (up to 12 conversational choices per objective: `proposal_id`, `question`, `options` (2 to 4 entries with `option_id`, `label`, `cost`, `consequence`), `recommended_option_id`, `state` (`"open"` | `"answered"` | `"withdrawn"`), `chosen_option_id`, `answer_summary`, `created_at`, `updated_at`)
    - `subgoals[]` step fields: `step_id`, `title`, `status`, `status_detail`, `result_summary`, `order_index`, `depends_on_step_ids`, `expected_start` (`YYYY-MM-DD` or `null`), `expected_end` (`YYYY-MM-DD` or `null`), `started_at` (actual first start UTC ISO timestamp or `null`), `ended_at` (actual terminal UTC ISO timestamp or `null`), `created_at`, `updated_at`.
  - Complete example reply (`GET /api/workspace/objectives`, `200`, hydrated with every new field):
    ```json
    {
      "status": "ok",
      "schema_version": 1,
      "objectives": [
        {
          "schema_version": 1,
          "objective_id": "obj_launch_q1",
          "record_digest": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
          "title": "Q1 Service Launch",
          "desired_outcome": "Ship v2 billing pipeline with zero data loss and p95 latency under 200ms.",
          "status": "active",
          "horizon": "finite",
          "priority": "high",
          "progress_summary": "Load tests passed; canary rollout pending choice.",
          "current_focus": "Confirm rollout strategy",
          "current_plan_id": "plan_launch_1",
          "plan_summary": "Validate shadow traffic, then roll out in stages.",
          "subgoals": [
            {
              "schema_version": 1,
              "step_id": "step_shadow",
              "title": "Run 48h shadow traffic comparison",
              "status": "completed",
              "status_detail": "Zero diff mismatches across 1.2M events.",
              "result_summary": "Shadow comparison clean.",
              "order_index": 0,
              "depends_on_step_ids": [],
              "expected_start": "2026-12-20",
              "expected_end": "2026-12-22",
              "started_at": "2026-12-20T09:00:00Z",
              "ended_at": "2026-12-22T09:15:00Z",
              "created_at": "2026-12-19T16:00:00Z",
              "updated_at": "2026-12-22T09:15:00Z"
            },
            {
              "schema_version": 1,
              "step_id": "step_canary",
              "title": "Roll out to 5% canary traffic",
              "status": "in_progress",
              "status_detail": "Waiting for rollout window choice.",
              "result_summary": null,
              "order_index": 1,
              "depends_on_step_ids": [
                "step_shadow"
              ],
              "expected_start": "2026-12-26",
              "expected_end": "2026-12-28",
              "started_at": "2026-12-25T10:00:00Z",
              "ended_at": null,
              "created_at": "2026-12-19T16:00:00Z",
              "updated_at": "2026-12-25T10:00:00Z"
            }
          ],
          "success_criteria": [
            {
              "schema_version": 1,
              "criterion_id": "crit_latency",
              "message_class": "ObjectiveSuccessCriterion",
              "description": "p95 checkout latency stays below 200ms over 24h",
              "status": "open",
              "evidence_summary": "Shadow p95 measured at 182.5ms.",
              "updated_at": "2026-12-24T18:00:00Z"
            }
          ],
          "schedule_ids": [
            "sched_daily_check"
          ],
          "heartbeat_item_ids": [
            "hb_launch_watch"
          ],
          "work_policy_status": "active",
          "created_at": "2026-12-19T15:30:00Z",
          "satisfied_at": null,
          "root_conversation_id": "conversation_id_a7c1bd68feb9",
          "root_session_key": "session_97ddf6c0a05f",
          "root_session_status": "active",
          "target_date": "2027-01-15",
          "next_scheduled_run": "2026-12-26T08:00:00Z",
          "needs": [
            {
              "schema_version": 1,
              "need_id": "obj_need_schema",
              "from_objective_id": "obj_billing_schema",
              "what": "Freeze invoice ledger schema v2",
              "needed_by": "2026-12-27",
              "state": "met",
              "updated_at": "2026-12-23T14:00:00Z",
              "target_missing": false
            },
            {
              "schema_version": 1,
              "need_id": "obj_need_audit",
              "from_objective_id": "obj_deleted_prereq",
              "what": "Archived pre-launch audit note",
              "needed_by": null,
              "state": "open",
              "updated_at": "2026-12-24T09:00:00Z",
              "target_missing": true
            }
          ],
          "measurements": [
            {
              "schema_version": 1,
              "measurement_id": "obj_meas_p95",
              "name": "Checkout p95 latency",
              "unit": "ms",
              "target": 200.0,
              "better_direction": "lower",
              "points": [
                {
                  "schema_version": 1,
                  "date": "2026-12-21",
                  "value": 245.5,
                  "note": "Before index tuning"
                },
                {
                  "schema_version": 1,
                  "date": "2026-12-24",
                  "value": 182.5,
                  "note": "After composite index"
                }
              ],
              "updated_at": "2026-12-24T18:00:00Z"
            }
          ],
          "proposals": [
            {
              "schema_version": 1,
              "proposal_id": "obj_prop_rollout",
              "question": "Which rollout pace should we use for the billing cutover?",
              "options": [
                {
                  "schema_version": 1,
                  "option_id": "obj_opt_canary",
                  "label": "5% canary for 48 hours",
                  "cost": "Adds 2 days to schedule",
                  "consequence": "Limits blast radius if an edge case appears."
                },
                {
                  "schema_version": 1,
                  "option_id": "obj_opt_direct",
                  "label": "Full cutover in one window",
                  "cost": "Higher rollback risk",
                  "consequence": "Finishes 2 days sooner with one maintenance window."
                }
              ],
              "recommended_option_id": "obj_opt_canary",
              "state": "open",
              "chosen_option_id": null,
              "answer_summary": null,
              "created_at": "2026-12-24T19:00:00Z",
              "updated_at": "2026-12-24T19:00:00Z"
            },
            {
              "schema_version": 1,
              "proposal_id": "obj_prop_region",
              "question": "Which region should receive shadow traffic first?",
              "options": [
                {
                  "schema_version": 1,
                  "option_id": "obj_opt_west",
                  "label": "us-west",
                  "cost": "Lower peak traffic",
                  "consequence": "Safer initial baseline."
                },
                {
                  "schema_version": 1,
                  "option_id": "obj_opt_east",
                  "label": "us-east",
                  "cost": "Higher load",
                  "consequence": "Faster sample collection."
                }
              ],
              "recommended_option_id": "obj_opt_west",
              "state": "answered",
              "chosen_option_id": "obj_opt_west",
              "answer_summary": "Person chose us-west in thread chat.",
              "created_at": "2026-12-20T08:00:00Z",
              "updated_at": "2026-12-20T08:45:00Z"
            }
          ],
          "updated_at": "2026-12-25T10:00:00Z",
          "deletion_requested_at": null,
          "deleted_at": null,
          "deletion_summary": null,
          "available_actions": [
            "pause",
            "stop",
            "abandon",
            "delete"
          ]
        }
      ]
    }
    ```
- `POST /api/workspace/objectives/{objective_id}/control`
  - Request JSON:
    `{"action": "pause|resume|stop|abandon|delete", "expected_record_digest": "<64-hex>", "session_key": "<optional>"}`
  - Note: because `WebObjectiveControlResultV1` defines a `status` field for the
    Objective's post-action lifecycle state, `status` in the `200` reply holds
    that Objective status rather than `"ok"`; check `success` and the HTTP
    status code. Both `"pause"` and `"stop"` give `"paused"`, `"resume"` gives
    `"active"`, `"abandon"` gives `"abandoned"`, and `"delete"` gives
    `"deleting"` or `"deleted"`; when `success` is `false` because the control
    was refused, `status` is the Objective's current status or `"unknown"`.
  - Complete example reply (`200`):
    ```json
    {
      "status": "paused",
      "schema_version": 1,
      "objective_id": "obj_launch_q1",
      "action": "pause",
      "success": true,
      "message": "Objective obj_launch_q1 is now paused.",
      "cancellation_receipts": []
    }
    ```
- `GET /api/workspace/tasks`
  - Query: optional `session_key`, optional `agent_id` (defaults to the
    observed team lead), `view=active|finished` (default `active`), `offset`,
    `limit` (max `20`).
  - Returns `WebTaskListV1` (with `schema_version: 1` and 16-field `WebTaskV1`
    rows including `claims`, `claims_total`, and `waiting_for`). When the user
    has no Web Chat thread yet or no active team agent is observed, the empty
    reply returns `status`, `agent_id`, `tasks: []`, `total: 0`,
    `queued_count: 0`, `current_count: 0`, and `inventory_digest` (without
    `schema_version`).
  - Complete example reply (`200`, `view=active`):
    ```json
    {
      "status": "ok",
      "schema_version": 1,
      "tasks": [
        {
          "schema_version": 1,
          "root_task_id": "task_alpha_1",
          "state": "in_progress",
          "problem_statement": "Monitor 5% canary error rate",
          "is_current": true,
          "is_parallel": true,
          "queue_position": 0,
          "latest_activity_at": "2026-12-25T13:05:00Z",
          "latest_activity": "Comparing canary error budget against baseline",
          "blocker": null,
          "owner_agent_id": null,
          "owner_agent_name": null,
          "answer": null,
          "claims": [
            {
              "schema_version": 1,
              "claim_id": "claim_deploy_window",
              "resources": [
                "deploy:billing-v2"
              ],
              "ends_at": "2026-12-25T14:00:00Z",
              "extensions_left": 2,
              "reason": "Hold billing cutover window while canary metrics settle"
            }
          ],
          "claims_total": 1,
          "waiting_for": null
        }
      ],
      "total": 1,
      "queued_count": 0,
      "current_count": 1,
      "inventory_digest": "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc"
    }
    ```
- `POST /api/workspace/tasks/control`
  - Request JSON:
    `{"action": "cancel|remove|purge", "task_id": "<required for cancel/remove>", "inventory_digest": "<64-hex>", "agent_id": "<optional, defaults to lead>", "session_key": "<optional>"}`
  - `action: "cancel"` is normalized to UA's `"remove"` operation (which
    cancels a running task or removes a queued task using optimistic
    concurrency on `inventory_digest`).
  - Complete example reply (`200`):
    ```json
    {
      "status": "ok",
      "schema_version": 1,
      "success": true,
      "message": "Removed 1 task. Cancellation history is retained; recurring schedules are unchanged.",
      "cancellation_receipts": [
        {
          "schema_version": 1,
          "root_task_id": "task_alpha_1",
          "confirmed": true,
          "cancelled_task_count": 1,
          "stop_signals_sent": 1,
          "unconfirmed_worker_count": 0,
          "message": ""
        }
      ]
    }
    ```

## Resumable SSE Event Stream (`GET /api/workspace/events/stream`)

- **Authentication & cursor validation:** Unauthenticated requests return `401`
  JSON and syntactically malformed cursors return `400` JSON **before** sending
  `200 text/event-stream` headers.
- **Resume precedence:** `Last-Event-ID` header takes precedence over `?after=`
  query parameter (per standard SSE reconnect semantics).
- **Cursor format:** `ws1:<stream_id>:<state_seq>:<transcript_cursor>`
  - `stream_id` (`ws_<12-hex>`) identifies one per-user in-memory broker stream
    generation (changes on gateway restart or idle stream eviction).
  - `state_seq` is a monotonic non-negative integer for snapshot-diffed state
    events within `stream_id`.
  - `transcript_cursor` is UA's durable owner-scoped transcript cursor.
- **Monotonicity rule:** Every resumable event frame carries `id: <cursor>` and
  JSON payload fields `cursor`, `seq` (`state_seq + transcript_seq`),
  `state_seq`, `transcript_seq`, `stream_id`, `type`, `timestamp`, and `data`.
  `seq` is **strictly monotonically increasing within a single `stream_id`**.
  When `stream_id` changes (restart or idle eviction), `state_seq` resets to `0`
  while `transcript_seq` stays durably monotonic, so clients must reset their
  `seq` watermark whenever `stream_id` changes (signaled by `event: resync`).
- **Retention bounds:** The per-user state-event journal is bounded by both
  **1000 events** (`MAX_STATE_EVENTS_PER_USER`) and **1 MiB** of serialized
  event payload bytes (`MAX_STATE_EVENT_BYTES_PER_USER`). A single large refresh
  is never self-evicted mid-batch so connected readers receive the whole batch;
  older events are trimmed on subsequent writes and stale cursors receive
  `cursor_reset_required`.
- **Event types:**
  - `ready`: initial frame on a fresh connection (no `Last-Event-ID`/`?after=`),
    providing the baseline cursor immediately.
  - `thread.message`: durable Web Chat transcript message paged directly from
    the transcript store (never overflows the in-memory ring buffer and resumes
    across gateway restarts without loss).
  - Snapshot-diffed domain events (**latest state, not every intermediate
    transition**):
    - `thread.status`: live thread revision, busy threads, open requests,
      working agents, coordination state, and saved Ask references (polled ~2s
      or on write).
    - `inbox.request`, `inbox.decision`, `inbox.notices`: waiting request
      arrivals, resolved decisions, and unread notice counts (polled ~5s or on
      write).
    - `objective.updated`: objective upserts (`action: "upserted"` with the
      full `WebObjectiveV1` payload) and removals (`action: "removed"` with
      `objective_id`) (polled ~15s, on write, or when `thread.status` changes;
      uses `default_session_key`, so it falls back to the newest ordinary
      archived Web Chat thread when no active thread exists and emits empty
      lists only when the user has no Web Chat thread at all).
    - `task.updated`: active task queue snapshots across currently observed
      team agents (up to 16 observed agents from team presence, probed
      concurrently and keyed by `agent_id`; polled ~15s, on write, or when
      `thread.status` changes). Departed agents emit `task.updated` with
      `"removed": true` and an empty task list.
  - `resync`: emitted **first** on `stream_id` mismatch (restart or idle
    eviction) carrying `cursor = ws1:<new_stream_id>:<state_seq>:<requested_transcript_cursor>`
    and an atomic snapshot of `thread_status`, `inbox`, `objectives`,
    `tasks_by_agent`, and `stale_domains` (names of any probes that failed
    during resync), followed by any missed durable `thread.message` frames.
    Disconnecting after `resync` and reconnecting with `resync`'s ID safely
    drains all missed durable messages without duplicating `resync`.
  - `cursor_reset_required`: emitted (without `id:`) when `state_seq` fell
    behind the retained window, is ahead of the stream, or the durable
    transcript stream was replaced. Carries `{"current_cursor": "...", "reason": "..."}`;
    the client should refetch REST snapshots and reconnect with
    `current_cursor`.
  - `unauthorized`: emitted (without `id:`) when the bearer session is logged
    out, expired, or its issuing user/Web Chat token is revoked, after which
    the server closes the stream.
  - `: heartbeat`: SSE comment sent while idle without advancing
    `Last-Event-ID`.

### Complete SSE Event Examples

Every example below is captured directly from the real application's
`GET /api/workspace/events/stream` backed by `GatewayAccessInbox`,
`website_tasks.list_tasks` (`WebTaskListV1`), `WebObjectiveListV1`,
`WebsiteTranscriptApplication`, and `build_owner_thread_states`.

#### `ready`

```text
id: ws1:ws_f8118fb3a3f9:0:eyJraW5kIjoiZXZlbnRzIiwic2VxdWVuY2UiOjIsInN0cmVhbSI6IndlYl9zdHJlYW1fMTFlNjg2MDQ2YTRhIiwidiI6MX0
event: ready
data: {"cursor":"ws1:ws_f8118fb3a3f9:0:eyJraW5kIjoiZXZlbnRzIiwic2VxdWVuY2UiOjIsInN0cmVhbSI6IndlYl9zdHJlYW1fMTFlNjg2MDQ2YTRhIiwidiI6MX0","seq":2,"state_seq":0,"transcript_seq":2,"stream_id":"ws_f8118fb3a3f9","type":"ready","timestamp":"2026-12-25T15:28:04.177127Z","data":{"canonical_user_id":"user_alpha"}}
```

#### `thread.message`

```text
id: ws1:ws_f8118fb3a3f9:0:eyJraW5kIjoiZXZlbnRzIiwic2VxdWVuY2UiOjMsInN0cmVhbSI6IndlYl9zdHJlYW1fMTFlNjg2MDQ2YTRhIiwidiI6MX0
event: thread.message
data: {"cursor":"ws1:ws_f8118fb3a3f9:0:eyJraW5kIjoiZXZlbnRzIiwic2VxdWVuY2UiOjMsInN0cmVhbSI6IndlYl9zdHJlYW1fMTFlNjg2MDQ2YTRhIiwidiI6MX0","seq":3,"state_seq":0,"transcript_seq":3,"stream_id":"ws_f8118fb3a3f9","type":"thread.message","timestamp":"2026-12-25T15:28:04.181927Z","data":{"schema_version":1,"message_id":"web_msg_172d88d87e2b","client_request_id":"req-doc-sse-1","access_request_id":null,"session_key":"session_97ddf6c0a05f","conversation_id":"conversation_id_a7c1bd68feb9","session_sequence":3,"event_sequence":3,"role":"user","content":"Check status of step_canary.","message_type":"user_message","message_level":"normal","correlation_id":null,"attachments":[],"knowledge_view_summary":null,"delivery_status":"accepted","created_at_utc":"2026-12-25T15:28:04.181927Z"}}
```

#### `thread.status`

```text
id: ws1:ws_f8118fb3a3f9:1:eyJraW5kIjoiZXZlbnRzIiwic2VxdWVuY2UiOjQsInN0cmVhbSI6IndlYl9zdHJlYW1fMTFlNjg2MDQ2YTRhIiwidiI6MX0
event: thread.status
data: {"cursor":"ws1:ws_f8118fb3a3f9:1:eyJraW5kIjoiZXZlbnRzIiwic2VxdWVuY2UiOjQsInN0cmVhbSI6IndlYl9zdHJlYW1fMTFlNjg2MDQ2YTRhIiwidiI6MX0","seq":5,"state_seq":1,"transcript_seq":4,"stream_id":"ws_f8118fb3a3f9","type":"thread.status","timestamp":"2026-12-25T15:28:04.225840Z","data":{"schema_version":1,"threads_revision":"41cf6b1e174406db9765149a2aa730de","busy_session_keys":[],"open_request_session_keys":[],"working":[],"coordination":[],"saved_ask_sessions":[{"schema_version":1,"session_key":"website:web-chat:alpha-saved-ask-1","saved_knowledge_page":"personal/ask-20261220-q2-rollout","saved_knowledge_url":"/knowledge?space=personal&page=ask-20261220-q2-rollout"}]}}
```

#### `inbox.request`

```text
id: ws1:ws_f8118fb3a3f9:2:eyJraW5kIjoiZXZlbnRzIiwic2VxdWVuY2UiOjQsInN0cmVhbSI6IndlYl9zdHJlYW1fMTFlNjg2MDQ2YTRhIiwidiI6MX0
event: inbox.request
data: {"cursor":"ws1:ws_f8118fb3a3f9:2:eyJraW5kIjoiZXZlbnRzIiwic2VxdWVuY2UiOjQsInN0cmVhbSI6IndlYl9zdHJlYW1fMTFlNjg2MDQ2YTRhIiwidiI6MX0","seq":6,"state_seq":2,"transcript_seq":4,"stream_id":"ws_f8118fb3a3f9","type":"inbox.request","timestamp":"2026-12-25T15:28:04.966185Z","data":{"request_id":"access_req_98052020c94d","request":{"request_id":"access_req_98052020c94d","kind":"access","change_kind":null,"effect":[],"rows":[{"item_id":"access","section":"access","text":"WebResearchAgent: read-and-change access to Published pages","flags":[],"keepable":true,"can_hand_on":false}],"choice_effects":{"approve":{"task":"WebResearchAgent can use Published pages (read-and-change) for this task only; nothing is kept.","kept":"TeamArchitect keeps read-and-change access to Published pages for your later tasks and gives it to WebResearchAgent and its other workers' tasks without asking; WebResearchAgent can use it now. Remove it on the Access page any time."},"approve_task":{"any":"WebResearchAgent can use Published pages (read-and-change) for this task only; nothing is kept."},"deny":{"any":"Nothing is given, and WebResearchAgent is told you said no."},"approve_read":{"task":"WebResearchAgent can use Published pages (read) for this task only; nothing is kept.","kept":"TeamArchitect keeps read access to Published pages for your later tasks and gives it to WebResearchAgent and its other workers' tasks without asking; WebResearchAgent can use it now. Remove it on the Access page any time."}},"choice_effects_default":"kept","keep_help":"Off: only for this task. On: TeamArchitect keeps it for you and gives it to WebResearchAgent and its other workers in later tasks, until it is removed.","kept_item_ids":[],"title":"WebResearchAgent asks for read-and-change access to Published pages","summary":"WebResearchAgent asks for read-and-change access to Published pages (until someone removes it).","agent_type":"WebResearchAgent","requested_by":null,"for_whose_work":"your work","working_for_you":true,"working_for_name":"User Alpha","recipient":"WebResearchAgent","target":"fn:publishing","target_name":"Published pages","level":"write","level_words":"read-and-change","lifetime":"until_revoked","lifetime_words":"until someone removes it","expires_at_utc":null,"reason":"Publish release notes draft","working_for":"user_alpha","person_lacks_access":false,"task_id":"task_alpha_1","status":"waiting","withdrawal_reason":null,"created_at_utc":"2026-12-25T15:28:04.228070+00:00","decision":null,"decided_by_name":null,"decided_at_utc":null,"apply_error":null,"can_decide":true,"choices":[{"choice":"approve","label":"Approve"},{"choice":"approve_read","label":"Approve reading only"},{"choice":"deny","label":"Deny"}],"follow_up_links":[],"follow_up_outcomes":[],"follow_up_settling":false,"follow_up_settling_until_utc":null},"counts":{"decidable_requests":1,"unread_notices":1}}}
```

#### `inbox.decision`

```text
id: ws1:ws_f8118fb3a3f9:6:eyJraW5kIjoiZXZlbnRzIiwic2VxdWVuY2UiOjQsInN0cmVhbSI6IndlYl9zdHJlYW1fMTFlNjg2MDQ2YTRhIiwidiI6MX0
event: inbox.decision
data: {"cursor":"ws1:ws_f8118fb3a3f9:6:eyJraW5kIjoiZXZlbnRzIiwic2VxdWVuY2UiOjQsInN0cmVhbSI6IndlYl9zdHJlYW1fMTFlNjg2MDQ2YTRhIiwidiI6MX0","seq":10,"state_seq":6,"transcript_seq":4,"stream_id":"ws_f8118fb3a3f9","type":"inbox.decision","timestamp":"2026-12-25T15:28:05.555285Z","data":{"request_id":"access_req_98052020c94d","review":{"request_id":"access_req_98052020c94d","kind":"access","change_kind":null,"effect":[],"rows":[{"item_id":"access","section":"access","text":"WebResearchAgent: read-and-change access to Published pages","flags":[],"keepable":true,"can_hand_on":false}],"choice_effects":{"approve":{"task":"WebResearchAgent can use Published pages (read-and-change) for this task only; nothing is kept.","kept":"TeamArchitect keeps read-and-change access to Published pages for your later tasks and gives it to WebResearchAgent and its other workers' tasks without asking; WebResearchAgent can use it now. Remove it on the Access page any time."},"approve_task":{"any":"WebResearchAgent can use Published pages (read-and-change) for this task only; nothing is kept."},"deny":{"any":"Nothing is given, and WebResearchAgent is told you said no."},"approve_read":{"task":"WebResearchAgent can use Published pages (read) for this task only; nothing is kept.","kept":"TeamArchitect keeps read access to Published pages for your later tasks and gives it to WebResearchAgent and its other workers' tasks without asking; WebResearchAgent can use it now. Remove it on the Access page any time."}},"choice_effects_default":"kept","keep_help":"Off: only for this task. On: TeamArchitect keeps it for you and gives it to WebResearchAgent and its other workers in later tasks, until it is removed.","kept_item_ids":[],"title":"WebResearchAgent asks for read-and-change access to Published pages","summary":"WebResearchAgent asks for read-and-change access to Published pages (until someone removes it).","agent_type":"WebResearchAgent","requested_by":null,"for_whose_work":"your work","working_for_you":true,"working_for_name":"User Alpha","recipient":"WebResearchAgent","target":"fn:publishing","target_name":"Published pages","level":"write","level_words":"read-and-change","lifetime":"until_revoked","lifetime_words":"until someone removes it","expires_at_utc":null,"reason":"Publish release notes draft","working_for":"user_alpha","person_lacks_access":false,"task_id":"task_alpha_1","status":"granted","withdrawal_reason":null,"created_at_utc":"2026-12-25T15:28:04.228070+00:00","decision":"approve","decided_by_name":"User Alpha","decided_at_utc":"2026-12-25T15:28:05.035444+00:00","apply_error":null,"can_decide":false,"choices":[],"follow_up_links":[],"follow_up_outcomes":[],"follow_up_settling":false,"follow_up_settling_until_utc":null},"counts":{"decidable_requests":0,"unread_notices":1}}}
```

#### `inbox.notices`

```text
id: ws1:ws_f8118fb3a3f9:3:eyJraW5kIjoiZXZlbnRzIiwic2VxdWVuY2UiOjQsInN0cmVhbSI6IndlYl9zdHJlYW1fMTFlNjg2MDQ2YTRhIiwidiI6MX0
event: inbox.notices
data: {"cursor":"ws1:ws_f8118fb3a3f9:3:eyJraW5kIjoiZXZlbnRzIiwic2VxdWVuY2UiOjQsInN0cmVhbSI6IndlYl9zdHJlYW1fMTFlNjg2MDQ2YTRhIiwidiI6MX0","seq":7,"state_seq":3,"transcript_seq":4,"stream_id":"ws_f8118fb3a3f9","type":"inbox.notices","timestamp":"2026-12-25T15:28:04.966204Z","data":{"counts":{"decidable_requests":1,"unread_notices":1}}}
```

#### `objective.updated` (upserted)

```text
id: ws1:ws_f8118fb3a3f9:4:eyJraW5kIjoiZXZlbnRzIiwic2VxdWVuY2UiOjQsInN0cmVhbSI6IndlYl9zdHJlYW1fMTFlNjg2MDQ2YTRhIiwidiI6MX0
event: objective.updated
data: {"cursor":"ws1:ws_f8118fb3a3f9:4:eyJraW5kIjoiZXZlbnRzIiwic2VxdWVuY2UiOjQsInN0cmVhbSI6IndlYl9zdHJlYW1fMTFlNjg2MDQ2YTRhIiwidiI6MX0","seq":8,"state_seq":4,"transcript_seq":4,"stream_id":"ws_f8118fb3a3f9","type":"objective.updated","timestamp":"2026-12-25T15:28:04.966260Z","data":{"action":"upserted","objective":{"schema_version":1,"objective_id":"obj_launch_q1","record_digest":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","title":"Q1 Service Launch","desired_outcome":"Ship v2 billing pipeline with zero data loss and p95 latency under 200ms.","status":"active","horizon":"finite","priority":"high","progress_summary":"Load tests passed; canary rollout pending choice.","current_focus":"Canary 5% rollout started","current_plan_id":"plan_launch_1","plan_summary":"Validate shadow traffic, then roll out in stages.","subgoals":[{"schema_version":1,"step_id":"step_shadow","title":"Run 48h shadow traffic comparison","status":"completed","status_detail":"Zero diff mismatches across 1.2M events.","result_summary":"Shadow comparison clean.","order_index":0,"depends_on_step_ids":[],"expected_start":"2026-12-20","expected_end":"2026-12-22","started_at":"2026-12-20T09:00:00Z","ended_at":"2026-12-22T09:15:00Z","created_at":"2026-12-19T16:00:00Z","updated_at":"2026-12-22T09:15:00Z"},{"schema_version":1,"step_id":"step_canary","title":"Roll out to 5% canary traffic","status":"in_progress","status_detail":"Waiting for rollout window choice.","result_summary":null,"order_index":1,"depends_on_step_ids":["step_shadow"],"expected_start":"2026-12-26","expected_end":"2026-12-28","started_at":"2026-12-25T10:00:00Z","ended_at":null,"created_at":"2026-12-19T16:00:00Z","updated_at":"2026-12-25T10:00:00Z"}],"success_criteria":[{"schema_version":1,"criterion_id":"crit_latency","message_class":"ObjectiveSuccessCriterion","description":"p95 checkout latency stays below 200ms over 24h","status":"open","evidence_summary":"Shadow p95 measured at 182.5ms.","updated_at":"2026-12-24T18:00:00Z"}],"schedule_ids":["sched_daily_check"],"heartbeat_item_ids":["hb_launch_watch"],"work_policy_status":"active","created_at":"2026-12-19T15:30:00Z","satisfied_at":null,"root_conversation_id":"conversation_id_a7c1bd68feb9","root_session_key":"session_97ddf6c0a05f","root_session_status":"active","target_date":"2027-01-15","next_scheduled_run":"2026-12-26T08:00:00Z","needs":[{"schema_version":1,"need_id":"obj_need_schema","from_objective_id":"obj_billing_schema","what":"Freeze invoice ledger schema v2","needed_by":"2026-12-27","state":"met","updated_at":"2026-12-23T14:00:00Z","target_missing":false},{"schema_version":1,"need_id":"obj_need_audit","from_objective_id":"obj_deleted_prereq","what":"Archived pre-launch audit note","needed_by":null,"state":"open","updated_at":"2026-12-24T09:00:00Z","target_missing":true}],"measurements":[{"schema_version":1,"measurement_id":"obj_meas_p95","name":"Checkout p95 latency","unit":"ms","target":200.0,"better_direction":"lower","points":[{"schema_version":1,"date":"2026-12-21","value":245.5,"note":"Before index tuning"},{"schema_version":1,"date":"2026-12-24","value":182.5,"note":"After composite index"}],"updated_at":"2026-12-24T18:00:00Z"}],"proposals":[{"schema_version":1,"proposal_id":"obj_prop_rollout","question":"Which rollout pace should we use for the billing cutover?","options":[{"schema_version":1,"option_id":"obj_opt_canary","label":"5% canary for 48 hours","cost":"Adds 2 days to schedule","consequence":"Limits blast radius if an edge case appears."},{"schema_version":1,"option_id":"obj_opt_direct","label":"Full cutover in one window","cost":"Higher rollback risk","consequence":"Finishes 2 days sooner with one maintenance window."}],"recommended_option_id":"obj_opt_canary","state":"open","chosen_option_id":null,"answer_summary":null,"created_at":"2026-12-24T19:00:00Z","updated_at":"2026-12-24T19:00:00Z"},{"schema_version":1,"proposal_id":"obj_prop_region","question":"Which region should receive shadow traffic first?","options":[{"schema_version":1,"option_id":"obj_opt_west","label":"us-west","cost":"Lower peak traffic","consequence":"Safer initial baseline."},{"schema_version":1,"option_id":"obj_opt_east","label":"us-east","cost":"Higher load","consequence":"Faster sample collection."}],"recommended_option_id":"obj_opt_west","state":"answered","chosen_option_id":"obj_opt_west","answer_summary":"Person chose us-west in thread chat.","created_at":"2026-12-20T08:00:00Z","updated_at":"2026-12-20T08:45:00Z"}],"updated_at":"2026-12-25T10:00:00Z","deletion_requested_at":null,"deleted_at":null,"deletion_summary":null,"available_actions":["pause","stop","abandon","delete"]}}}
```

#### `objective.updated` (removed)

```text
id: ws1:ws_f8118fb3a3f9:7:eyJraW5kIjoiZXZlbnRzIiwic2VxdWVuY2UiOjQsInN0cmVhbSI6IndlYl9zdHJlYW1fMTFlNjg2MDQ2YTRhIiwidiI6MX0
event: objective.updated
data: {"cursor":"ws1:ws_f8118fb3a3f9:7:eyJraW5kIjoiZXZlbnRzIiwic2VxdWVuY2UiOjQsInN0cmVhbSI6IndlYl9zdHJlYW1fMTFlNjg2MDQ2YTRhIiwidiI6MX0","seq":11,"state_seq":7,"transcript_seq":4,"stream_id":"ws_f8118fb3a3f9","type":"objective.updated","timestamp":"2026-12-25T15:28:05.564381Z","data":{"action":"removed","objective_id":"obj_launch_q1"}}
```

#### `task.updated` (active)

```text
id: ws1:ws_f8118fb3a3f9:5:eyJraW5kIjoiZXZlbnRzIiwic2VxdWVuY2UiOjQsInN0cmVhbSI6IndlYl9zdHJlYW1fMTFlNjg2MDQ2YTRhIiwidiI6MX0
event: task.updated
data: {"cursor":"ws1:ws_f8118fb3a3f9:5:eyJraW5kIjoiZXZlbnRzIiwic2VxdWVuY2UiOjQsInN0cmVhbSI6IndlYl9zdHJlYW1fMTFlNjg2MDQ2YTRhIiwidiI6MX0","seq":9,"state_seq":5,"transcript_seq":4,"stream_id":"ws_f8118fb3a3f9","type":"task.updated","timestamp":"2026-12-25T15:28:04.966281Z","data":{"agent_id":"agent_architect","schema_version":1,"tasks":[{"schema_version":1,"root_task_id":"task_alpha_1","state":"in_progress","problem_statement":"Monitor 5% canary error rate","is_current":true,"is_parallel":true,"queue_position":0,"latest_activity_at":"2026-12-25T13:05:00Z","latest_activity":"Canary error rate 0.01% (within budget)","blocker":null,"owner_agent_id":null,"owner_agent_name":null,"answer":null,"claims":[{"schema_version":1,"claim_id":"claim_deploy_window","resources":["deploy:billing-v2"],"ends_at":"2026-12-25T14:00:00Z","extensions_left":2,"reason":"Hold billing cutover window while canary metrics settle"}],"claims_total":1,"waiting_for":null}],"total":1,"queued_count":0,"current_count":1,"inventory_digest":"dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd"}}
```

#### `task.updated` (agent departed / removed)

```text
id: ws1:ws_f8118fb3a3f9:8:eyJraW5kIjoiZXZlbnRzIiwic2VxdWVuY2UiOjQsInN0cmVhbSI6IndlYl9zdHJlYW1fMTFlNjg2MDQ2YTRhIiwidiI6MX0
event: task.updated
data: {"cursor":"ws1:ws_f8118fb3a3f9:8:eyJraW5kIjoiZXZlbnRzIiwic2VxdWVuY2UiOjQsInN0cmVhbSI6IndlYl9zdHJlYW1fMTFlNjg2MDQ2YTRhIiwidiI6MX0","seq":12,"state_seq":8,"transcript_seq":4,"stream_id":"ws_f8118fb3a3f9","type":"task.updated","timestamp":"2026-12-25T15:28:05.564403Z","data":{"agent_id":"agent_architect","removed":true,"tasks":[],"total":0,"queued_count":0,"current_count":0,"inventory_digest":"b8cce95f94bb3842447a35cad31d68789df636e11353ab4a75179d86761d804c"}}
```

#### `resync`

```text
id: ws1:ws_f8118fb3a3f9:11:eyJraW5kIjoiZXZlbnRzIiwic2VxdWVuY2UiOjIsInN0cmVhbSI6IndlYl9zdHJlYW1fMTFlNjg2MDQ2YTRhIiwidiI6MX0
event: resync
data: {"cursor":"ws1:ws_f8118fb3a3f9:11:eyJraW5kIjoiZXZlbnRzIiwic2VxdWVuY2UiOjIsInN0cmVhbSI6IndlYl9zdHJlYW1fMTFlNjg2MDQ2YTRhIiwidiI6MX0","seq":13,"state_seq":11,"transcript_seq":2,"stream_id":"ws_f8118fb3a3f9","type":"resync","timestamp":"2026-12-25T15:28:06.443315Z","data":{"thread_status":{"schema_version":1,"threads_revision":"41cf6b1e174406db9765149a2aa730de","busy_session_keys":[],"open_request_session_keys":[],"working":[],"coordination":[],"saved_ask_sessions":[{"schema_version":1,"session_key":"website:web-chat:alpha-saved-ask-1","saved_knowledge_page":"personal/ask-20261220-q2-rollout","saved_knowledge_url":"/knowledge?space=personal&page=ask-20261220-q2-rollout"}]},"inbox":{"counts":{"decidable_requests":1,"unread_notices":1},"pending_request_ids":["access_req_00e063e3693d"],"requests":[{"request_id":"access_req_00e063e3693d","kind":"access","change_kind":null,"effect":[],"rows":[{"item_id":"access","section":"access","text":"WebResearchAgent: read-and-change access to Team and personal memory","flags":[],"keepable":true,"can_hand_on":false}],"choice_effects":{"approve":{"task":"WebResearchAgent can use Team and personal memory (read-and-change) for this task only; nothing is kept.","kept":"TeamArchitect keeps read-and-change access to Team and personal memory for your later tasks and gives it to WebResearchAgent and its other workers' tasks without asking; WebResearchAgent can use it now. Remove it on the Access page any time."},"approve_task":{"any":"WebResearchAgent can use Team and personal memory (read-and-change) for this task only; nothing is kept."},"deny":{"any":"Nothing is given, and WebResearchAgent is told you said no."},"approve_read":{"task":"WebResearchAgent can use Team and personal memory (read) for this task only; nothing is kept.","kept":"TeamArchitect keeps read access to Team and personal memory for your later tasks and gives it to WebResearchAgent and its other workers' tasks without asking; WebResearchAgent can use it now. Remove it on the Access page any time."}},"choice_effects_default":"kept","keep_help":"Off: only for this task. On: TeamArchitect keeps it for you and gives it to WebResearchAgent and its other workers in later tasks, until it is removed.","kept_item_ids":[],"title":"WebResearchAgent asks for read-and-change access to Team and personal memory","summary":"WebResearchAgent asks for read-and-change access to Team and personal memory (until someone removes it).","agent_type":"WebResearchAgent","requested_by":null,"for_whose_work":"your work","working_for_you":true,"working_for_name":"User Alpha","recipient":"WebResearchAgent","target":"fn:memory","target_name":"Team and personal memory","level":"write","level_words":"read-and-change","lifetime":"until_revoked","lifetime_words":"until someone removes it","expires_at_utc":null,"reason":"Record release checklist lessons in team memory","working_for":"user_alpha","person_lacks_access":false,"task_id":"task_alpha_1","status":"waiting","withdrawal_reason":null,"created_at_utc":"2026-12-25T15:28:05.564891+00:00","decision":null,"decided_by_name":null,"decided_at_utc":null,"apply_error":null,"can_decide":true,"choices":[{"choice":"approve","label":"Approve"},{"choice":"approve_read","label":"Approve reading only"},{"choice":"deny","label":"Deny"}],"follow_up_links":[],"follow_up_outcomes":[],"follow_up_settling":false,"follow_up_settling_until_utc":null}]},"objectives":[{"schema_version":1,"objective_id":"obj_launch_q1","record_digest":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","title":"Q1 Service Launch","desired_outcome":"Ship v2 billing pipeline with zero data loss and p95 latency under 200ms.","status":"active","horizon":"finite","priority":"high","progress_summary":"Load tests passed; canary rollout pending choice.","current_focus":"Canary 5% rollout started","current_plan_id":"plan_launch_1","plan_summary":"Validate shadow traffic, then roll out in stages.","subgoals":[{"schema_version":1,"step_id":"step_shadow","title":"Run 48h shadow traffic comparison","status":"completed","status_detail":"Zero diff mismatches across 1.2M events.","result_summary":"Shadow comparison clean.","order_index":0,"depends_on_step_ids":[],"expected_start":"2026-12-20","expected_end":"2026-12-22","started_at":"2026-12-20T09:00:00Z","ended_at":"2026-12-22T09:15:00Z","created_at":"2026-12-19T16:00:00Z","updated_at":"2026-12-22T09:15:00Z"},{"schema_version":1,"step_id":"step_canary","title":"Roll out to 5% canary traffic","status":"in_progress","status_detail":"Waiting for rollout window choice.","result_summary":null,"order_index":1,"depends_on_step_ids":["step_shadow"],"expected_start":"2026-12-26","expected_end":"2026-12-28","started_at":"2026-12-25T10:00:00Z","ended_at":null,"created_at":"2026-12-19T16:00:00Z","updated_at":"2026-12-25T10:00:00Z"}],"success_criteria":[{"schema_version":1,"criterion_id":"crit_latency","message_class":"ObjectiveSuccessCriterion","description":"p95 checkout latency stays below 200ms over 24h","status":"open","evidence_summary":"Shadow p95 measured at 182.5ms.","updated_at":"2026-12-24T18:00:00Z"}],"schedule_ids":["sched_daily_check"],"heartbeat_item_ids":["hb_launch_watch"],"work_policy_status":"active","created_at":"2026-12-19T15:30:00Z","satisfied_at":null,"root_conversation_id":"conversation_id_a7c1bd68feb9","root_session_key":"session_97ddf6c0a05f","root_session_status":"active","target_date":"2027-01-15","next_scheduled_run":"2026-12-26T08:00:00Z","needs":[{"schema_version":1,"need_id":"obj_need_schema","from_objective_id":"obj_billing_schema","what":"Freeze invoice ledger schema v2","needed_by":"2026-12-27","state":"met","updated_at":"2026-12-23T14:00:00Z","target_missing":false},{"schema_version":1,"need_id":"obj_need_audit","from_objective_id":"obj_deleted_prereq","what":"Archived pre-launch audit note","needed_by":null,"state":"open","updated_at":"2026-12-24T09:00:00Z","target_missing":true}],"measurements":[{"schema_version":1,"measurement_id":"obj_meas_p95","name":"Checkout p95 latency","unit":"ms","target":200.0,"better_direction":"lower","points":[{"schema_version":1,"date":"2026-12-21","value":245.5,"note":"Before index tuning"},{"schema_version":1,"date":"2026-12-24","value":182.5,"note":"After composite index"}],"updated_at":"2026-12-24T18:00:00Z"}],"proposals":[{"schema_version":1,"proposal_id":"obj_prop_rollout","question":"Which rollout pace should we use for the billing cutover?","options":[{"schema_version":1,"option_id":"obj_opt_canary","label":"5% canary for 48 hours","cost":"Adds 2 days to schedule","consequence":"Limits blast radius if an edge case appears."},{"schema_version":1,"option_id":"obj_opt_direct","label":"Full cutover in one window","cost":"Higher rollback risk","consequence":"Finishes 2 days sooner with one maintenance window."}],"recommended_option_id":"obj_opt_canary","state":"open","chosen_option_id":null,"answer_summary":null,"created_at":"2026-12-24T19:00:00Z","updated_at":"2026-12-24T19:00:00Z"},{"schema_version":1,"proposal_id":"obj_prop_region","question":"Which region should receive shadow traffic first?","options":[{"schema_version":1,"option_id":"obj_opt_west","label":"us-west","cost":"Lower peak traffic","consequence":"Safer initial baseline."},{"schema_version":1,"option_id":"obj_opt_east","label":"us-east","cost":"Higher load","consequence":"Faster sample collection."}],"recommended_option_id":"obj_opt_west","state":"answered","chosen_option_id":"obj_opt_west","answer_summary":"Person chose us-west in thread chat.","created_at":"2026-12-20T08:00:00Z","updated_at":"2026-12-20T08:45:00Z"}],"updated_at":"2026-12-25T10:00:00Z","deletion_requested_at":null,"deleted_at":null,"deletion_summary":null,"available_actions":["pause","stop","abandon","delete"]}],"tasks_by_agent":{"agent_architect":{"agent_id":"agent_architect","schema_version":1,"tasks":[{"schema_version":1,"root_task_id":"task_alpha_1","state":"in_progress","problem_statement":"Monitor 5% canary error rate","is_current":true,"is_parallel":true,"queue_position":0,"latest_activity_at":"2026-12-25T13:05:00Z","latest_activity":"Canary error rate 0.01% (within budget)","blocker":null,"owner_agent_id":null,"owner_agent_name":null,"answer":null,"claims":[{"schema_version":1,"claim_id":"claim_deploy_window","resources":["deploy:billing-v2"],"ends_at":"2026-12-25T14:00:00Z","extensions_left":2,"reason":"Hold billing cutover window while canary metrics settle"}],"claims_total":1,"waiting_for":null}],"total":1,"queued_count":0,"current_count":1,"inventory_digest":"dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd"}},"stale_domains":[]}}
```

#### `cursor_reset_required`

```text
event: cursor_reset_required
data: {"current_cursor":"ws1:ws_f8118fb3a3f9:11:eyJraW5kIjoiZXZlbnRzIiwic2VxdWVuY2UiOjQsInN0cmVhbSI6IndlYl9zdHJlYW1fMTFlNjg2MDQ2YTRhIiwidiI6MX0","reason":"Transcript cursor is malformed."}
```

#### `unauthorized`

```text
event: unauthorized
data: {"reason":"session_invalid"}
```
