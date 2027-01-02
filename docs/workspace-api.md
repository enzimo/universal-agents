# External Workspace API (`/api/workspace/*`)

The external workspace API lets a trusted external workspace server (such as
`harness-ua`) sign in as a registered Universal Agents user, inspect and steer
Web Chat threads, read and decide Access Inbox requests, inspect Access Map
rules, inspect and control Objectives and Tasks, and subscribe to a resumable
Server-Sent Events (SSE) stream of user-scoped updates.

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
- **Keep user tokens isolated from agents:** Unlike `/api/web-chat/*`
  permission routes (which require a human browser session with SameSite cookie,
  same-origin `Origin`, and `X-UA-Permission-CSRF`), `POST /api/workspace/inbox/requests/{request_id}/decision`
  authorizes Access Inbox decisions using the user's bearer session. Only
  inbox review/decision, notices-read, and read-only access-map views are
  exposed; host joins, federation, team links, access-map writes, and grant
  revocation remain browser-only. Operators running an external workspace server
  must ensure coding or workspace agents cannot read the user's Web Chat token
  or workspace bearer token.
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
  `session_key`/`session_id`, invalid cursor syntax, or invalid action/digest.
- `unauthorized` (`401`): missing, invalid, expired, or revoked bearer session
  or Web Chat user token.
- `forbidden` (`403`): caller lacks permission for the requested action.
- `bootstrap_token_refused` (`403`): host bootstrap token presented to
  `POST /api/workspace/auth`.
- `not_found` (`404`): unknown route, missing or foreign thread, or hidden
  inbox review.
- `workspace_api_disabled` (`404`): `workspace_api.enabled` is `false`.
- `method_not_allowed` (`405`): unsupported HTTP method (includes `Allow`).
- `conflict` (`409`): stale digest, open request lock, or backend refusal.
- `no_thread` (`409`): objective or task control requested without `session_key`
  when the user has no existing Web Chat thread yet.
- `refused` (`409`): access control service refused the decision.
- `thread_archived` (`409`): message sent to an archived thread.
- `thread_saved` (`409`): message sent to a locked saved Knowledge Ask thread
  (also includes `saved_knowledge_page` and `saved_knowledge_url`).
- `gone` (`410`): requested resource is no longer available.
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

### Authentication

- `POST /api/workspace/auth`
  - Request JSON: `{"token": "<ua_web_chat_user_token>"}`
  - Response `200`:
    ```json
    {
      "status": "ok",
      "access_token": "uaws_...",
      "token_type": "Bearer",
      "expires_at": 1766491200,
      "canonical_user_id": "user_id",
      "display_name": "Display Name",
      "roles": ["owner"],
      "assistant_name": "Assistant"
    }
    ```
- `GET /api/workspace/session` (Bearer required)
  - Response `200`:
    ```json
    {
      "status": "ok",
      "canonical_user_id": "user_id",
      "display_name": "Display Name",
      "roles": ["owner"],
      "expires_at": 1766491200,
      "assistant_name": "Assistant"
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
  - Query: `view=agents|people|tools|files` (default `agents`), `offset`
    (default `0`), `agent` (optional filter).
  - Response `200`: `{"status": "ok", ...}` (the user-scoped access-map view).

### Web Chat Threads and Chat / Steering

All thread endpoints require Bearer auth and expose only the signed-in user's
Web Chat threads (never unrecorded Telegram or Discord channel histories).

- `GET /api/workspace/sessions`
  - Response `200`:
    `{"status": "ok", "sessions": [...], "archived_sessions": [...], "event_cursor": "...", "threads_revision": "..."}`
- `POST /api/workspace/sessions`
  - Creates a new active Web Chat thread for the signed-in user.
  - Response `201`:
    `{"status": "ok", "session": {"session_key": "...", "session_alias": null, "conversation_id": "...", "title": null, "updated_at": "...", "parallel_thread": true}, "event_cursor": "..."}`
- `GET /api/workspace/sessions/{session_id}/messages`
  - Query: `before` (optional opaque cursor), `limit` (default `50`),
    `turn_count=1` (optional).
  - Response `200`:
    `{"status": "ok", "messages": [...], "before_cursor": null, "has_more": false, "event_cursor": "..."}` (`404 not_found` for missing or foreign threads).
- `POST /api/workspace/chat`
  - Accepts `application/json` or `multipart/form-data`.
  - Fields: `session_key` (or `session_id` alias; if both are given they must
    match), `client_request_id` (required idempotency key matching
    `^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$`), `message`, optional
    `conversation_id`, optional `knowledge_view`.
  - Replaying the same `client_request_id` on the same thread returns the
    recorded exchange without dispatching a duplicate turn. When the thread has
    a waiting question, the message steers/answers that pending query.
  - **Slash-command restriction:** `/api/workspace/chat` allows only the
    non-privileged slash commands `/help`, `/docs`, `/tour`, `/new`,
    `/objectives`, `/pause`, `/resume`, `/stop`, `/abandon`, `/delete`, and
    `/schedules`. All other slash commands — including privileged
    administrative/credential commands such as `/user`, `/access`, `/auth`,
    `/link`, `/accounts`, `/setup`, `/mcp`, `/disable`, and `/upgrade` — are
    refused with `403 forbidden` so a derived 12-hour bearer session cannot
    mint permanent tokens or bypass Access Inbox controls. Non-Web-Chat session
    keys (such as Telegram or Discord sessions) are rejected with
    `404 not_found`.
  - Response `200`:
    `{"status": "ok", "session_key": "...", "conversation_id": "...", "messages": [...], "event_cursor": "...", "knowledge_view_sent": false}`

### Objectives and Tasks

Objective and task endpoints require Bearer auth and never create synthetic
sessions on read. When `session_key` is omitted, the gateway uses the user's
most recent existing Web Chat thread (`chat_id="web-chat"`). If the user has no
Web Chat thread yet, read endpoints return empty lists and control endpoints
return `409` with `code: "no_thread"`. If `session_key` is supplied, it must
belong to the signed-in user (`404 not_found` otherwise).

- `GET /api/workspace/objectives`
  - Query: optional `session_key`.
  - Response `200`: `{"status": "ok", "schema_version": 1, "objectives": [...]}`
- `POST /api/workspace/objectives/{objective_id}/control`
  - Request JSON:
    `{"action": "pause|resume|stop|abandon|delete", "expected_record_digest": "<64-hex>", "session_key": "<optional>"}`
  - Response `200`:
    `{"status": "<objective_status>", "schema_version": 1, "objective_id": "...", "action": "...", "success": true, "message": "...", "cancellation_receipts": [...]}`
    (here `"status"` carries the objective's resulting lifecycle status from
    `WebObjectiveControlResultV1`, such as `"paused"` or `"active"`).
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
- **Monotonicity rule:** Every event payload includes `cursor`, `seq`
  (`state_seq + transcript_seq`), `state_seq`, `transcript_seq`, `stream_id`,
  `type`, `timestamp`, and `data`. `seq` is **strictly monotonically
  increasing within a single `stream_id`**. When `stream_id` changes (restart
  or idle eviction), `state_seq` resets to `0` while `transcript_seq` stays
  durably monotonic, so clients must reset their `seq` watermark whenever
  `stream_id` changes (signaled by `event: resync`).
- **Event types:**
  - `ready`: initial frame on a fresh connection (no `Last-Event-ID`/`?after=`),
    providing the baseline cursor immediately.
  - `thread.message`: durable Web Chat transcript message paged directly from
    the transcript store (never overflows the in-memory ring buffer and resumes
    across gateway restarts without loss).
  - Snapshot-diffed domain events (**latest state, not every intermediate
    transition**):
    - `thread.status`: live thread revision, busy threads, open requests,
      working agents, and coordination state (polled ~2s or on write).
    - `inbox.request`, `inbox.decision`, `inbox.notices`: waiting request
      arrivals, resolved decisions, and unread notice counts (polled ~5s or on
      write).
    - `objective.updated`: objective upserts (`action: "upserted"`) and
      removals (`action: "removed"`) (polled ~15s, on write, or when
      `thread.status` changes; skipped when user has no Web Chat thread).
    - `task.updated`: active task queue snapshots across currently observed
      team agents (up to 16 observed agents from team presence, probed
      concurrently and keyed by `agent_id`; polled ~15s, on write, or when
      `thread.status` changes). Departed agents emit `task.updated` with
      `"removed": true` and an empty task list. Archiving the user's last Web
      Chat thread clears cached objectives and tasks.
  - `resync`: emitted **first** on `stream_id` mismatch (restart or idle
    eviction) carrying `cursor = ws1:<new_stream_id>:<state_seq>:<requested_transcript_cursor>`
    and an atomic snapshot of `thread_status`, `inbox`, `objectives`,
    `tasks_by_agent`, and `stale_domains` (names of any probes that failed
    during resync), followed by any missed durable `thread.message` frames.
    Disconnecting after `resync` and reconnecting with `resync`'s ID safely
    drains all missed durable messages without duplicating `resync`.
  - `cursor_reset_required`: emitted (without `id:`) when `state_seq` fell
    behind the 1000-event ring buffer, is ahead of the stream, or the durable
    transcript stream was replaced. Carries `{"current_cursor": "...", "reason": "..."}`;
    the client should refetch REST snapshots and reconnect with
    `current_cursor`.
  - `unauthorized`: emitted (without `id:`) when the bearer session is logged
    out, expired, or its issuing user/Web Chat token is revoked, after which
    the server closes the stream.
  - `: heartbeat`: SSE comment sent while idle without advancing
    `Last-Event-ID`.
