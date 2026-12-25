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

- `POST /api/workspace/auth`
  - Request JSON: `{"token": "<ua_web_chat_user_token>"}`
  - Example response `200`:
    ```json
    {
      "status": "ok",
      "access_token": "uaws_example_bearer_token",
      "token_type": "Bearer",
      "expires_at": 1798247352,
      "canonical_user_id": "user_alpha",
      "display_name": "User Alpha",
      "roles": ["owner"],
      "assistant_name": "Assistant",
      "capabilities": {
        "thread_rename": true,
        "thread_archive": true,
        "thread_restore": true,
        "thread_pin": true,
        "thread_live_progress": true,
        "attachment_download": true,
        "objective_tracking": true,
        "thread_archived_list": true
      }
    }
    ```
- `GET /api/workspace/session` (Bearer required)
  - Example response `200`:
    ```json
    {
      "status": "ok",
      "canonical_user_id": "user_alpha",
      "display_name": "User Alpha",
      "roles": ["owner"],
      "expires_at": 1798247352,
      "assistant_name": "Assistant",
      "capabilities": {
        "thread_rename": true,
        "thread_archive": true,
        "thread_restore": true,
        "thread_pin": true,
        "thread_live_progress": true,
        "attachment_download": true,
        "objective_tracking": true,
        "thread_archived_list": true
      }
    }
    ```
- `POST /api/workspace/logout` (Bearer required)
  - Revokes the caller's bearer token and wakes any active SSE stream for the
    user to close with `event: unauthorized`.
  - Response `200`: `{"status": "ok"}`

### Access Inbox and Access Map

All inbox and access-map endpoints require Bearer auth and enforce per-user
authorization via `GatewayAccessInbox` and `GatewayAccessMap`.

- `GET /api/workspace/inbox`
  - Query: `notices=unread|all` (default `unread`), `offset` (default `0`),
    `limit` (default `20`, max `20`).
  - Response `200`:
    `{"status": "ok", "reviews": [...], "notices": [...], "notices_offset": 0, "notices_total": 1, "notices_all_total": 2, "unread_notices": 1}`
- `GET /api/workspace/inbox/counts`
  - Response `200`:
    `{"status": "ok", "decidable_requests": 1, "unread_notices": 1}`
- `GET /api/workspace/inbox/requests/{request_id}`
  - Response `200`: `{"status": "ok", "review": {...}}` (`404 not_found` when
    missing or not visible to the signed-in user).
- `POST /api/workspace/inbox/requests/{request_id}/decision`
  - Request JSON:
    `{"choice": "<choice>", "note": "", "keep": false, "kept_item_ids": [], "keep_hours": null, "hand_on": true}`
  - Valid `choice` values:
    - Access requests (`AccessReviewChoice`): `approve`, `approve_read` (read-only), `approve_task` (for the waiting task only), `approve_all` (approve whole change/proposal keeping proposed rows), or `deny`.
    - Staged change reviews (`CHANGE_REVIEW_CHOICES`): `keep_current`, `use_change`, or `stop_request`.
  - Optional checkbox fields forwarded directly to `GatewayAccessInbox.decide`:
    `keep` (bool), `kept_item_ids` (list of strings, up to 80), `keep_hours` (int), and `hand_on` (bool).
  - Response `200`: `{"status": "ok", "review": {...}}` (`409 refused` if
    unauthorized or already decided; `400 bad_request` if `request_id` contains
    control characters).
- `POST /api/workspace/inbox/notices/read`
  - Request JSON: `{"all": true}` or `{"notice_ids": ["..."]}` (up to 100 IDs).
  - Response `200`: `{"status": "ok", "marked": 1, "unread_notices": 0}`
- `GET /api/workspace/access-map`
  - Query: `view=agents|tools|data` (default `agents`), `offset` (default `0`),
    `agent` (optional filter).
  - Response `200`: `{"status": "ok", ...}` (the user-scoped access-map view).

### Web Chat Threads, Live Progress, Attachments, and Chat / Steering

All thread endpoints require Bearer auth and expose only the signed-in user's
Web Chat threads (`channel_name="website"`, `chat_id="web-chat"`), never
Telegram or Discord channel histories.

- `GET /api/workspace/sessions`
  - Query: `view=active|archived` (default `active`). Invalid `view` values
    return `400 bad_request`.
  - Default (`view=active` or omitted): returns up to `100` active Web Chat
    threads under `sessions` and archived saved Knowledge Ask threads under
    `archived_sessions`. When more active Web Chat threads exist beyond the
    100-row cap, the reply includes `"truncated": true` (omitted when not
    truncated) so a display does not mistake an unreturned thread for a deleted
    one.
  - Complete example reply (`GET /api/workspace/sessions`, `200`):
    ```json
    {
      "status": "ok",
      "sessions": [
        {
          "session_key": "session_4e17e8296da6",
          "session_alias": "Q1 Release Plan",
          "conversation_id": "conversation_id_1444036bbbfb",
          "title": "Q1 Release Plan",
          "updated_at": "2026-12-25T13:09:12.491838+00:00",
          "parallel_thread": true,
          "last_message": {
            "role": "assistant",
            "text": "Reply: For proposal obj_prop_1, go with option obj_opt_1 (canary rollout).",
            "created_at": "2026-12-25T13:09:12.509086+00:00"
          },
          "last_activity_at": "2026-12-25T13:09:12.509086+00:00",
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
          "updated_at": "2026-12-25T13:09:12.428234+00:00",
          "last_activity_at": null,
          "last_sequence": 0,
          "saved_knowledge_page": "personal/ask-20261220-q2-rollout",
          "saved_knowledge_url": "/knowledge?space=personal&page=ask-20261220-q2-rollout",
          "read_only": true
        }
      ],
      "event_cursor": "eyJraW5kIjoiZXZlbnRzIiwic2VxdWVuY2UiOjIsInN0cmVhbSI6IndlYl9zdHJlYW1fYzNhYWQ0YTg5M2Y0IiwidiI6MX0",
      "threads_revision": "d5f1da09edf86cf247cf4905ef7e6001"
    }
    ```
- `GET /api/workspace/sessions?view=archived`
  - Query: `limit` (default `50`, max `100`, must be a positive integer),
    `before` (optional opaque cursor from the previous page's `next_before`).
    Invalid `limit` or malformed `before` returns `400 bad_request`.
  - Lists the signed-in user's ordinary archived Web Chat threads **newest
    first** under `sessions` using the exact same row shape as the active list,
    with `next_before` (`string` or `null`) for keyset pagination. Excludes
    saved Knowledge Ask threads, empty delivery threads, other users' threads,
    and non-Web-Chat channels.
  - Complete example reply (`GET /api/workspace/sessions?view=archived&limit=1`, `200`):
    ```json
    {
      "status": "ok",
      "sessions": [
        {
          "session_key": "session_1a32a7ee432f",
          "session_alias": "Budget Review",
          "conversation_id": "conversation_id_31d04ccbff5a",
          "title": "Budget Review",
          "updated_at": "2026-12-25T13:09:12.530598+00:00",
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
      "next_before": "eyJraW5kIjoiYXJjaGl2ZWRfdGhyZWFkcyIsInNlc3Npb25fa2V5Ijoic2Vzc2lvbl8xYTMyYTdlZTQzMmYiLCJ1cGRhdGVkX2F0IjoiMjAyNi0xMi0yNVQxMzowOToxMi41MzA1OTgrMDA6MDAiLCJ2IjoxfQ"
    }
    ```
- `POST /api/workspace/sessions`
  - Creates a new active Web Chat thread for the signed-in user and notifies
    `thread.status`.
  - Response `201`:
    `{"status": "ok", "session": {"session_key": "...", "session_alias": null, "conversation_id": "...", "title": null, "updated_at": "...", "parallel_thread": true}, "event_cursor": "..."}`
- `PATCH /api/workspace/sessions/{session_id}`
  - Applies exactly one thread update per request (sending more than one kind of
    change returns `400 bad_request`) and notifies `thread.status`:
    - **Rename:** `{"session_alias": "New Name"}` or `{"title": "New Name"}`
      (`409 conflict` on duplicate alias; `400 bad_request` on reserved
      Knowledge Ask prefix). Example `200`:
      `{"status": "ok", "session_key": "session_4e17e8296da6", "session_alias": "Q1 Release Plan"}`
    - **Placement:** `{"thread_action": "pin|unpin|snooze|dismiss|restore|clear_woke"}`
      (`snooze` requires `snooze_until` and `seen_sequence`; `dismiss` requires
      `seen_sequence`). Example `200`:
      `{"status": "ok", "session_key": "session_4e17e8296da6", "thread_action": "pin"}`
    - **Concurrent execution switch:**
      `{"parallel_thread": true|false, "conversation_id": "<current_conversation_id>"}`
      (`409 conflict` if `conversation_id` is stale or a request is open).
  - Returns `404 not_found` for missing, foreign, or non-Web-Chat threads and
    `409 thread_saved` for locked saved Knowledge Ask threads.
- `POST /api/workspace/sessions/{session_id}/archive`
  - Archives an active Web Chat thread and notifies `thread.status`,
    `objective.updated`, and `task.updated`.
  - Response `200`: `{"status": "ok"}` (`404 not_found` for missing, foreign, or
    non-Web-Chat threads; `409 thread_saved` for locked saved Knowledge Ask
    threads).
- `POST /api/workspace/sessions/{session_id}/restore`
  - Restores an ordinary archived Web Chat thread back to `"active"` (idempotent
    if already active), clears hidden placement, and notifies `thread.status`,
    `objective.updated`, and `task.updated`.
  - Response `200`: `{"status": "ok"}` (`404 not_found` for missing, foreign, or
    non-Web-Chat threads; `409 thread_saved` for locked saved Knowledge Ask
    threads).
- `GET /api/workspace/sessions/{session_id}/messages`
  - Query: `before` (optional opaque cursor), `limit` (default `50`),
    `turn_count=1` (optional).
  - Response `200`:
    `{"status": "ok", "messages": [...], "before_cursor": null, "has_more": false, "session_status": "active", "conversation_id": "...", "event_cursor": "..."}` (`404 not_found` for missing, foreign, or non-Web-Chat threads).
- `GET /api/workspace/sessions/{session_id}/live-progress`
  - Returns owner-scoped live TeamLead working/thinking and delegation progress
    for a running answer on the thread.
  - Complete example reply (`200`, idle):
    ```json
    {
      "status": "ok",
      "schema_version": 1,
      "active": false,
      "session_key": "session_4e17e8296da6",
      "conversation_id": "conversation_id_1444036bbbfb",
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
      conversation returns `404 not_found` fail-closed before storing uploads or
      dispatching work). When accepted and forwarded to the team lead, the reply
      sets `"referenced_conversations_sent": true`.
  - Replaying the same `client_request_id` on the same thread returns the
    recorded exchange without dispatching a duplicate turn. When the thread has
    a waiting question, the message steers/answers that pending query.
  - **Archived threads:** Sending a chat message to an archived thread is
    always refused with `409 thread_archived` (restore the thread first or send
    in another active thread).
  - **Answering Objective proposals:** When an Objective has an open entry in
    `proposals`, the person answers it by sending a normal chat message via
    `POST /api/workspace/chat` in the Objective's thread (for example naming the
    `proposal_id` and chosen option). Proposals are conversational choices only:
    answering a proposal **never decides access**, **never approves an Access
    Inbox request**, and **never starts or stops work directly**; the team lead
    reads the chat message and updates the proposal state and plan.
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
      "session_key": "session_4e17e8296da6",
      "conversation_id": "conversation_id_1444036bbbfb",
      "messages": [
        {
          "schema_version": 1,
          "message_id": "web_msg_3ef5d2f15ff1",
          "client_request_id": "req-doc-chat-1",
          "access_request_id": null,
          "session_key": "session_4e17e8296da6",
          "conversation_id": "conversation_id_1444036bbbfb",
          "session_sequence": 1,
          "event_sequence": 1,
          "role": "user",
          "content": "For proposal obj_prop_1, go with option obj_opt_1 (canary rollout).",
          "message_type": "user_message",
          "message_level": "normal",
          "correlation_id": null,
          "attachments": [],
          "knowledge_view_summary": null,
          "delivery_status": "accepted",
          "created_at_utc": "2026-12-25T13:09:12.505149Z"
        },
        {
          "schema_version": 1,
          "message_id": "web_msg_addf5cf56672",
          "client_request_id": null,
          "access_request_id": null,
          "session_key": "session_4e17e8296da6",
          "conversation_id": "conversation_id_1444036bbbfb",
          "session_sequence": 2,
          "event_sequence": 2,
          "role": "assistant",
          "content": "Reply: For proposal obj_prop_1, go with option obj_opt_1 (canary rollout).",
          "message_type": "assistant_message",
          "message_level": "normal",
          "correlation_id": "corr_reply",
          "attachments": [],
          "knowledge_view_summary": null,
          "delivery_status": "presented",
          "created_at_utc": "2026-12-25T13:09:12.509086Z"
        }
      ],
      "event_cursor": "eyJraW5kIjoiZXZlbnRzIiwic2VxdWVuY2UiOjIsInN0cmVhbSI6IndlYl9zdHJlYW1fYzNhYWQ0YTg5M2Y0IiwidiI6MX0",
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
              "depends_on_step_ids": ["step_shadow"],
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
          "schedule_ids": ["sched_daily_check"],
          "heartbeat_item_ids": ["hb_launch_watch"],
          "work_policy_status": "active",
          "created_at": "2026-12-19T15:30:00Z",
          "satisfied_at": null,
          "root_conversation_id": "conversation_id_1444036bbbfb",
          "root_session_key": "session_4e17e8296da6",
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
          "available_actions": ["pause", "stop", "abandon", "delete"]
        }
      ]
    }
    ```
- `POST /api/workspace/objectives/{objective_id}/control`
  - Request JSON:
    `{"action": "pause|resume|stop|abandon|delete", "expected_record_digest": "<64-hex>", "session_key": "<optional>"}`
  - Response `200`:
    `{"status": "ok", "schema_version": 1, "objective_id": "...", "action": "...", "status": "...", "success": true, "message": "...", "cancellation_receipts": [...]}`
- `GET /api/workspace/tasks`
  - Query: optional `session_key`, optional `agent_id` (defaults to the
    observed team lead), `view=active|finished` (default `active`), `offset`,
    `limit` (max `20`).
  - Response `200`:
    `{"status": "ok", "tasks": [...], "total": 0, "queued_count": 0, "current_count": 0, "inventory_digest": "<64-hex>"}`
- `POST /api/workspace/tasks/control`
  - Request JSON:
    `{"action": "cancel|remove|purge", "task_id": "<required for cancel/remove>", "inventory_digest": "<64-hex>", "agent_id": "<optional, defaults to lead>", "session_key": "<optional>"}`
  - `action: "cancel"` is normalized to UA's `"remove"` operation (which
    cancels a running task or removes a queued task using optimistic
    concurrency on `inventory_digest`).
  - Response `200`:
    `{"status": "ok", "success": true, "message": "...", "cancellation_receipts": [...]}`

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

Every example below is taken directly from the test application's
`GET /api/workspace/events/stream` output.

#### `ready`

```text
id: ws1:ws_430bc14301cc:0:eyJraW5kIjoiZXZlbnRzIiwic2VxdWVuY2UiOjIsInN0cmVhbSI6IndlYl9zdHJlYW1fYzNhYWQ0YTg5M2Y0IiwidiI6MX0
event: ready
data: {"cursor":"ws1:ws_430bc14301cc:0:eyJraW5kIjoiZXZlbnRzIiwic2VxdWVuY2UiOjIsInN0cmVhbSI6IndlYl9zdHJlYW1fYzNhYWQ0YTg5M2Y0IiwidiI6MX0","seq":2,"state_seq":0,"transcript_seq":2,"stream_id":"ws_430bc14301cc","type":"ready","timestamp":"2026-12-25T13:09:12.556968Z","data":{"canonical_user_id":"user_alpha"}}
```

#### `thread.message`

```text
id: ws1:ws_430bc14301cc:0:eyJraW5kIjoiZXZlbnRzIiwic2VxdWVuY2UiOjMsInN0cmVhbSI6IndlYl9zdHJlYW1fYzNhYWQ0YTg5M2Y0IiwidiI6MX0
event: thread.message
data: {"cursor":"ws1:ws_430bc14301cc:0:eyJraW5kIjoiZXZlbnRzIiwic2VxdWVuY2UiOjMsInN0cmVhbSI6IndlYl9zdHJlYW1fYzNhYWQ0YTg5M2Y0IiwidiI6MX0","seq":3,"state_seq":0,"transcript_seq":3,"stream_id":"ws_430bc14301cc","type":"thread.message","timestamp":"2026-12-25T13:09:12.563255Z","data":{"schema_version":1,"message_id":"web_msg_569fd5eca141","client_request_id":"req-doc-sse-1","access_request_id":null,"session_key":"session_4e17e8296da6","conversation_id":"conversation_id_1444036bbbfb","session_sequence":3,"event_sequence":3,"role":"user","content":"Check status of step_canary.","message_type":"user_message","message_level":"normal","correlation_id":null,"attachments":[],"knowledge_view_summary":null,"delivery_status":"accepted","created_at_utc":"2026-12-25T13:09:12.563255Z"}}
```

#### `thread.status`

```text
id: ws1:ws_430bc14301cc:1:eyJraW5kIjoiZXZlbnRzIiwic2VxdWVuY2UiOjQsInN0cmVhbSI6IndlYl9zdHJlYW1fYzNhYWQ0YTg5M2Y0IiwidiI6MX0
event: thread.status
data: {"cursor":"ws1:ws_430bc14301cc:1:eyJraW5kIjoiZXZlbnRzIiwic2VxdWVuY2UiOjQsInN0cmVhbSI6IndlYl9zdHJlYW1fYzNhYWQ0YTg5M2Y0IiwidiI6MX0","seq":5,"state_seq":1,"transcript_seq":4,"stream_id":"ws_430bc14301cc","type":"thread.status","timestamp":"2026-12-25T13:09:12.597622Z","data":{"schema_version":1,"threads_revision":"382367dec1c9def44eae97dd5cbacf2f","busy_session_keys":[],"open_request_session_keys":[],"working":[],"coordination":[],"saved_ask_sessions":[{"schema_version":1,"session_key":"website:web-chat:alpha-saved-ask-1","saved_knowledge_page":"personal/ask-20261220-q2-rollout","saved_knowledge_url":"/knowledge?space=personal&page=ask-20261220-q2-rollout"}]}}
```

#### `inbox.request`

```text
id: ws1:ws_430bc14301cc:2:eyJraW5kIjoiZXZlbnRzIiwic2VxdWVuY2UiOjQsInN0cmVhbSI6IndlYl9zdHJlYW1fYzNhYWQ0YTg5M2Y0IiwidiI6MX0
event: inbox.request
data: {"cursor":"ws1:ws_430bc14301cc:2:eyJraW5kIjoiZXZlbnRzIiwic2VxdWVuY2UiOjQsInN0cmVhbSI6IndlYl9zdHJlYW1fYzNhYWQ0YTg5M2Y0IiwidiI6MX0","seq":6,"state_seq":2,"transcript_seq":4,"stream_id":"ws_430bc14301cc","type":"inbox.request","timestamp":"2026-12-25T13:09:12.597660Z","data":{"request_id":"req_doc_new","request":{"request_id":"req_doc_new","status":"waiting","title":"Allow web search for release notes","can_decide":true},"counts":{"decidable_requests":2,"unread_notices":2}}}
```

#### `inbox.decision`

```text
id: ws1:ws_430bc14301cc:6:eyJraW5kIjoiZXZlbnRzIiwic2VxdWVuY2UiOjQsInN0cmVhbSI6IndlYl9zdHJlYW1fYzNhYWQ0YTg5M2Y0IiwidiI6MX0
event: inbox.decision
data: {"cursor":"ws1:ws_430bc14301cc:6:eyJraW5kIjoiZXZlbnRzIiwic2VxdWVuY2UiOjQsInN0cmVhbSI6IndlYl9zdHJlYW1fYzNhYWQ0YTg5M2Y0IiwidiI6MX0","seq":10,"state_seq":6,"transcript_seq":4,"stream_id":"ws_430bc14301cc","type":"inbox.decision","timestamp":"2026-12-25T13:09:12.614104Z","data":{"request_id":"req_doc_new","review":{"request_id":"req_doc_new","status":"approved","title":"Allow web search for release notes","can_decide":true,"decision":"approve","note":"Approved for release check"},"counts":{"decidable_requests":1,"unread_notices":2}}}
```

#### `inbox.notices`

```text
id: ws1:ws_430bc14301cc:3:eyJraW5kIjoiZXZlbnRzIiwic2VxdWVuY2UiOjQsInN0cmVhbSI6IndlYl9zdHJlYW1fYzNhYWQ0YTg5M2Y0IiwidiI6MX0
event: inbox.notices
data: {"cursor":"ws1:ws_430bc14301cc:3:eyJraW5kIjoiZXZlbnRzIiwic2VxdWVuY2UiOjQsInN0cmVhbSI6IndlYl9zdHJlYW1fYzNhYWQ0YTg5M2Y0IiwidiI6MX0","seq":7,"state_seq":3,"transcript_seq":4,"stream_id":"ws_430bc14301cc","type":"inbox.notices","timestamp":"2026-12-25T13:09:12.597668Z","data":{"counts":{"decidable_requests":2,"unread_notices":2}}}
```

#### `objective.updated` (upserted)

```text
id: ws1:ws_430bc14301cc:4:eyJraW5kIjoiZXZlbnRzIiwic2VxdWVuY2UiOjQsInN0cmVhbSI6IndlYl9zdHJlYW1fYzNhYWQ0YTg5M2Y0IiwidiI6MX0
event: objective.updated
data: {"cursor":"ws1:ws_430bc14301cc:4:eyJraW5kIjoiZXZlbnRzIiwic2VxdWVuY2UiOjQsInN0cmVhbSI6IndlYl9zdHJlYW1fYzNhYWQ0YTg5M2Y0IiwidiI6MX0","seq":8,"state_seq":4,"transcript_seq":4,"stream_id":"ws_430bc14301cc","type":"objective.updated","timestamp":"2026-12-25T13:09:12.597724Z","data":{"action":"upserted","objective":{"schema_version":1,"objective_id":"obj_launch_q1","record_digest":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","title":"Q1 Service Launch","desired_outcome":"Ship v2 billing pipeline with zero data loss and p95 latency under 200ms.","status":"active","horizon":"finite","priority":"high","progress_summary":"Load tests passed; canary rollout pending choice.","current_focus":"Canary 5% rollout started","current_plan_id":"plan_launch_1","plan_summary":"Validate shadow traffic, then roll out in stages.","subgoals":[{"schema_version":1,"step_id":"step_shadow","title":"Run 48h shadow traffic comparison","status":"completed","status_detail":"Zero diff mismatches across 1.2M events.","result_summary":"Shadow comparison clean.","order_index":0,"depends_on_step_ids":[],"expected_start":"2026-12-20","expected_end":"2026-12-22","started_at":"2026-12-20T09:00:00Z","ended_at":"2026-12-22T09:15:00Z","created_at":"2026-12-19T16:00:00Z","updated_at":"2026-12-22T09:15:00Z"},{"schema_version":1,"step_id":"step_canary","title":"Roll out to 5% canary traffic","status":"in_progress","status_detail":"Waiting for rollout window choice.","result_summary":null,"order_index":1,"depends_on_step_ids":["step_shadow"],"expected_start":"2026-12-26","expected_end":"2026-12-28","started_at":"2026-12-25T10:00:00Z","ended_at":null,"created_at":"2026-12-19T16:00:00Z","updated_at":"2026-12-25T10:00:00Z"}],"success_criteria":[{"schema_version":1,"criterion_id":"crit_latency","message_class":"ObjectiveSuccessCriterion","description":"p95 checkout latency stays below 200ms over 24h","status":"open","evidence_summary":"Shadow p95 measured at 182.5ms.","updated_at":"2026-12-24T18:00:00Z"}],"schedule_ids":["sched_daily_check"],"heartbeat_item_ids":["hb_launch_watch"],"work_policy_status":"active","created_at":"2026-12-19T15:30:00Z","satisfied_at":null,"root_conversation_id":"conversation_id_1444036bbbfb","root_session_key":"session_4e17e8296da6","root_session_status":"active","target_date":"2027-01-15","next_scheduled_run":"2026-12-26T08:00:00Z","needs":[{"schema_version":1,"need_id":"obj_need_schema","from_objective_id":"obj_billing_schema","what":"Freeze invoice ledger schema v2","needed_by":"2026-12-27","state":"met","updated_at":"2026-12-23T14:00:00Z","target_missing":false},{"schema_version":1,"need_id":"obj_need_audit","from_objective_id":"obj_deleted_prereq","what":"Archived pre-launch audit note","needed_by":null,"state":"open","updated_at":"2026-12-24T09:00:00Z","target_missing":true}],"measurements":[{"schema_version":1,"measurement_id":"obj_meas_p95","name":"Checkout p95 latency","unit":"ms","target":200.0,"better_direction":"lower","points":[{"schema_version":1,"date":"2026-12-21","value":245.5,"note":"Before index tuning"},{"schema_version":1,"date":"2026-12-24","value":182.5,"note":"After composite index"}],"updated_at":"2026-12-24T18:00:00Z"}],"proposals":[{"schema_version":1,"proposal_id":"obj_prop_rollout","question":"Which rollout pace should we use for the billing cutover?","options":[{"schema_version":1,"option_id":"obj_opt_canary","label":"5% canary for 48 hours","cost":"Adds 2 days to schedule","consequence":"Limits blast radius if an edge case appears."},{"schema_version":1,"option_id":"obj_opt_direct","label":"Full cutover in one window","cost":"Higher rollback risk","consequence":"Finishes 2 days sooner with one maintenance window."}],"recommended_option_id":"obj_opt_canary","state":"open","chosen_option_id":null,"answer_summary":null,"created_at":"2026-12-24T19:00:00Z","updated_at":"2026-12-24T19:00:00Z"},{"schema_version":1,"proposal_id":"obj_prop_region","question":"Which region should receive shadow traffic first?","options":[{"schema_version":1,"option_id":"obj_opt_west","label":"us-west","cost":"Lower peak traffic","consequence":"Safer initial baseline."},{"schema_version":1,"option_id":"obj_opt_east","label":"us-east","cost":"Higher load","consequence":"Faster sample collection."}],"recommended_option_id":"obj_opt_west","state":"answered","chosen_option_id":"obj_opt_west","answer_summary":"Person chose us-west in thread chat.","created_at":"2026-12-20T08:00:00Z","updated_at":"2026-12-20T08:45:00Z"}],"updated_at":"2026-12-25T10:00:00Z","deletion_requested_at":null,"deleted_at":null,"deletion_summary":null,"available_actions":["pause","stop","abandon","delete"]}}}
```

#### `objective.updated` (removed)

```text
id: ws1:ws_430bc14301cc:7:eyJraW5kIjoiZXZlbnRzIiwic2VxdWVuY2UiOjQsInN0cmVhbSI6IndlYl9zdHJlYW1fYzNhYWQ0YTg5M2Y0IiwidiI6MX0
event: objective.updated
data: {"cursor":"ws1:ws_430bc14301cc:7:eyJraW5kIjoiZXZlbnRzIiwic2VxdWVuY2UiOjQsInN0cmVhbSI6IndlYl9zdHJlYW1fYzNhYWQ0YTg5M2Y0IiwidiI6MX0","seq":11,"state_seq":7,"transcript_seq":4,"stream_id":"ws_430bc14301cc","type":"objective.updated","timestamp":"2026-12-25T13:09:12.614128Z","data":{"action":"removed","objective_id":"obj_launch_q1"}}
```

#### `task.updated` (active)

```text
id: ws1:ws_430bc14301cc:5:eyJraW5kIjoiZXZlbnRzIiwic2VxdWVuY2UiOjQsInN0cmVhbSI6IndlYl9zdHJlYW1fYzNhYWQ0YTg5M2Y0IiwidiI6MX0
event: task.updated
data: {"cursor":"ws1:ws_430bc14301cc:5:eyJraW5kIjoiZXZlbnRzIiwic2VxdWVuY2UiOjQsInN0cmVhbSI6IndlYl9zdHJlYW1fYzNhYWQ0YTg5M2Y0IiwidiI6MX0","seq":9,"state_seq":5,"transcript_seq":4,"stream_id":"ws_430bc14301cc","type":"task.updated","timestamp":"2026-12-25T13:09:12.597741Z","data":{"agent_id":"agent_architect","tasks":[{"root_task_id":"task_alpha_2","state":"in_progress","problem_statement":"Monitor 5% canary error rate","is_current":true}],"total":1,"queued_count":0,"current_count":1,"inventory_digest":"cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc"}}
```

#### `task.updated` (agent departed / removed)

```text
id: ws1:ws_430bc14301cc:8:eyJraW5kIjoiZXZlbnRzIiwic2VxdWVuY2UiOjQsInN0cmVhbSI6IndlYl9zdHJlYW1fYzNhYWQ0YTg5M2Y0IiwidiI6MX0
event: task.updated
data: {"cursor":"ws1:ws_430bc14301cc:8:eyJraW5kIjoiZXZlbnRzIiwic2VxdWVuY2UiOjQsInN0cmVhbSI6IndlYl9zdHJlYW1fYzNhYWQ0YTg5M2Y0IiwidiI6MX0","seq":12,"state_seq":8,"transcript_seq":4,"stream_id":"ws_430bc14301cc","type":"task.updated","timestamp":"2026-12-25T13:09:12.614144Z","data":{"agent_id":"agent_architect","removed":true,"tasks":[],"total":0,"queued_count":0,"current_count":0,"inventory_digest":"b8cce95f94bb3842447a35cad31d68789df636e11353ab4a75179d86761d804c"}}
```

#### `resync`

```text
id: ws1:ws_430bc14301cc:10:eyJraW5kIjoiZXZlbnRzIiwic2VxdWVuY2UiOjQsInN0cmVhbSI6IndlYl9zdHJlYW1fYzNhYWQ0YTg5M2Y0IiwidiI6MX0
event: resync
data: {"cursor":"ws1:ws_430bc14301cc:10:eyJraW5kIjoiZXZlbnRzIiwic2VxdWVuY2UiOjQsInN0cmVhbSI6IndlYl9zdHJlYW1fYzNhYWQ0YTg5M2Y0IiwidiI6MX0","seq":14,"state_seq":10,"transcript_seq":4,"stream_id":"ws_430bc14301cc","type":"resync","timestamp":"2026-12-25T13:09:12.626461Z","data":{"thread_status":{"schema_version":1,"threads_revision":"382367dec1c9def44eae97dd5cbacf2f","busy_session_keys":[],"open_request_session_keys":[],"working":[],"coordination":[],"saved_ask_sessions":[{"schema_version":1,"session_key":"website:web-chat:alpha-saved-ask-1","saved_knowledge_page":"personal/ask-20261220-q2-rollout","saved_knowledge_url":"/knowledge?space=personal&page=ask-20261220-q2-rollout"}]},"inbox":{"counts":{"decidable_requests":1,"unread_notices":2},"pending_request_ids":["req_alpha_1"],"requests":[{"request_id":"req_alpha_1","status":"waiting","title":"Allow read access to team docs","can_decide":true}]},"objectives":[{"schema_version":1,"objective_id":"obj_launch_q1","record_digest":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","title":"Q1 Service Launch","desired_outcome":"Ship v2 billing pipeline with zero data loss and p95 latency under 200ms.","status":"active","horizon":"finite","priority":"high","progress_summary":"Load tests passed; canary rollout pending choice.","current_focus":"Canary 5% rollout started","current_plan_id":"plan_launch_1","plan_summary":"Validate shadow traffic, then roll out in stages.","subgoals":[{"schema_version":1,"step_id":"step_shadow","title":"Run 48h shadow traffic comparison","status":"completed","status_detail":"Zero diff mismatches across 1.2M events.","result_summary":"Shadow comparison clean.","order_index":0,"depends_on_step_ids":[],"expected_start":"2026-12-20","expected_end":"2026-12-22","started_at":"2026-12-20T09:00:00Z","ended_at":"2026-12-22T09:15:00Z","created_at":"2026-12-19T16:00:00Z","updated_at":"2026-12-22T09:15:00Z"},{"schema_version":1,"step_id":"step_canary","title":"Roll out to 5% canary traffic","status":"in_progress","status_detail":"Waiting for rollout window choice.","result_summary":null,"order_index":1,"depends_on_step_ids":["step_shadow"],"expected_start":"2026-12-26","expected_end":"2026-12-28","started_at":"2026-12-25T10:00:00Z","ended_at":null,"created_at":"2026-12-19T16:00:00Z","updated_at":"2026-12-25T10:00:00Z"}],"success_criteria":[{"schema_version":1,"criterion_id":"crit_latency","message_class":"ObjectiveSuccessCriterion","description":"p95 checkout latency stays below 200ms over 24h","status":"open","evidence_summary":"Shadow p95 measured at 182.5ms.","updated_at":"2026-12-24T18:00:00Z"}],"schedule_ids":["sched_daily_check"],"heartbeat_item_ids":["hb_launch_watch"],"work_policy_status":"active","created_at":"2026-12-19T15:30:00Z","satisfied_at":null,"root_conversation_id":"conversation_id_1444036bbbfb","root_session_key":"session_4e17e8296da6","root_session_status":"active","target_date":"2027-01-15","next_scheduled_run":"2026-12-26T08:00:00Z","needs":[{"schema_version":1,"need_id":"obj_need_schema","from_objective_id":"obj_billing_schema","what":"Freeze invoice ledger schema v2","needed_by":"2026-12-27","state":"met","updated_at":"2026-12-23T14:00:00Z","target_missing":false},{"schema_version":1,"need_id":"obj_need_audit","from_objective_id":"obj_deleted_prereq","what":"Archived pre-launch audit note","needed_by":null,"state":"open","updated_at":"2026-12-24T09:00:00Z","target_missing":true}],"measurements":[{"schema_version":1,"measurement_id":"obj_meas_p95","name":"Checkout p95 latency","unit":"ms","target":200.0,"better_direction":"lower","points":[{"schema_version":1,"date":"2026-12-21","value":245.5,"note":"Before index tuning"},{"schema_version":1,"date":"2026-12-24","value":182.5,"note":"After composite index"}],"updated_at":"2026-12-24T18:00:00Z"}],"proposals":[{"schema_version":1,"proposal_id":"obj_prop_rollout","question":"Which rollout pace should we use for the billing cutover?","options":[{"schema_version":1,"option_id":"obj_opt_canary","label":"5% canary for 48 hours","cost":"Adds 2 days to schedule","consequence":"Limits blast radius if an edge case appears."},{"schema_version":1,"option_id":"obj_opt_direct","label":"Full cutover in one window","cost":"Higher rollback risk","consequence":"Finishes 2 days sooner with one maintenance window."}],"recommended_option_id":"obj_opt_canary","state":"open","chosen_option_id":null,"answer_summary":null,"created_at":"2026-12-24T19:00:00Z","updated_at":"2026-12-24T19:00:00Z"},{"schema_version":1,"proposal_id":"obj_prop_region","question":"Which region should receive shadow traffic first?","options":[{"schema_version":1,"option_id":"obj_opt_west","label":"us-west","cost":"Lower peak traffic","consequence":"Safer initial baseline."},{"schema_version":1,"option_id":"obj_opt_east","label":"us-east","cost":"Higher load","consequence":"Faster sample collection."}],"recommended_option_id":"obj_opt_west","state":"answered","chosen_option_id":"obj_opt_west","answer_summary":"Person chose us-west in thread chat.","created_at":"2026-12-20T08:00:00Z","updated_at":"2026-12-20T08:45:00Z"}],"updated_at":"2026-12-25T10:00:00Z","deletion_requested_at":null,"deleted_at":null,"deletion_summary":null,"available_actions":["pause","stop","abandon","delete"]}],"tasks_by_agent":{"agent_architect":{"agent_id":"agent_architect","tasks":[{"root_task_id":"task_alpha_2","state":"in_progress","problem_statement":"Monitor 5% canary error rate","is_current":true}],"total":1,"queued_count":0,"current_count":1,"inventory_digest":"cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc"}},"stale_domains":[]}}
```

#### `cursor_reset_required`

```text
event: cursor_reset_required
data: {"current_cursor":"ws1:ws_430bc14301cc:10:eyJraW5kIjoiZXZlbnRzIiwic2VxdWVuY2UiOjQsInN0cmVhbSI6IndlYl9zdHJlYW1fYzNhYWQ0YTg5M2Y0IiwidiI6MX0","reason":"Transcript cursor is malformed."}
```

#### `unauthorized`

```text
event: unauthorized
data: {"reason":"session_invalid"}
```
