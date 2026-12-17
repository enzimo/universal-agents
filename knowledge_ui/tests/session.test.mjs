import test from "node:test";
import assert from "node:assert/strict";

import {
  ASK_SESSION_STORAGE_KEY,
  ASK_THREAD_BASE_TITLE,
  CSRF_HEADER,
  EXPIRED_SESSION_MESSAGE,
  SIGN_IN_REDIRECT_URL,
  createKnowledgeApiClient,
  parseContentDispositionFilename,
} from "../src/api/session.mjs";

function jsonResponse(payload, status = 200, headers = {}) {
  const map = new Map(Object.entries(headers).map(([k, v]) => [k.toLowerCase(), String(v)]));
  return {
    ok: status >= 200 && status < 300,
    status,
    headers: { get: name => map.get(String(name).toLowerCase()) ?? null },
    async json() {
      return payload;
    },
    async text() {
      return JSON.stringify(payload);
    },
  };
}

test("bootstrap handles unauthenticated, permanent-token enrollment, and disabled knowledge states (C05)", async () => {
  const unauth = createKnowledgeApiClient({
    fetchImpl: async () => jsonResponse({ error: { code: "unauthorized" } }, 401),
  });
  const r1 = await unauth.bootstrap();
  assert.deepEqual(r1, { status: "unauthenticated", redirectUrl: SIGN_IN_REDIRECT_URL });

  const enroll = createKnowledgeApiClient({
    fetchImpl: async () =>
      jsonResponse({
        display_name: "Ada",
        permanent_token_required: true,
        permission_csrf_token: "csrf-enroll",
      }),
  });
  const r2 = await enroll.bootstrap();
  assert.equal(r2.status, "enrollment_required");
  assert.equal(r2.redirectUrl, SIGN_IN_REDIRECT_URL);
  assert.equal(enroll.hasCsrfToken(), false);

  const disabled = createKnowledgeApiClient({
    fetchImpl: async url => {
      if (url === "/api/web-chat/session") {
        return jsonResponse({ display_name: "Ada", permission_csrf_token: "csrf-1" });
      }
      if (url === "/api/web-chat/knowledge/access") {
        return jsonResponse({ status: "ok", enabled: false });
      }
      throw new Error(`Unexpected URL: ${url}`);
    },
  });
  const r3 = await disabled.bootstrap();
  assert.equal(r3.status, "knowledge_disabled");
  assert.equal(r3.session.displayName, "Ada");
});

test("bootstrap reuses existing thread, single-flights empty thread creation, and sends CSRF only in memory (C05)", async () => {
  const calls = [];
  let postSessionCount = 0;

  const client = createKnowledgeApiClient({
    fetchImpl: async (url, opts = {}) => {
      calls.push({ url, method: opts.method || "GET", headers: opts.headers || {}, body: opts.body || null });
      if (url === "/api/web-chat/session") {
        return jsonResponse({
          assistant_name: "Team Guide",
          display_name: "Ada",
          permission_csrf_token: "mem-csrf-token",
        });
      }
      if (url === "/api/web-chat/knowledge/access") {
        return jsonResponse({ status: "ok", enabled: true });
      }
      if (url === "/api/web-chat/sessions" && (!opts.method || opts.method === "GET")) {
        return jsonResponse({ sessions: [] });
      }
      if (url === "/api/web-chat/sessions" && opts.method === "POST") {
        postSessionCount += 1;
        await new Promise(r => setTimeout(r, 15));
        return jsonResponse({ session: { session_key: "web:created-1" } });
      }
      if (url.startsWith("/api/web-chat/knowledge/pages/team/overview/save")) {
        return jsonResponse({ status: "ok", page: { space: "team", page: "overview", revision: 2 } });
      }
      if (url.startsWith("/api/web-chat/knowledge/counts")) {
        return jsonResponse({ status: "ok", pending_proposals: 3 });
      }
      if (url.startsWith("/api/web-chat/knowledge/pages?")) {
        return jsonResponse({ status: "ok", pages: [], total: 0 });
      }
      throw new Error(`Unexpected fetch: ${opts.method || "GET"} ${url}`);
    },
  });

  const boot = await client.bootstrap();
  assert.equal(boot.status, "ready");
  assert.equal(boot.sessionKey, "web:created-1");
  assert.equal(postSessionCount, 1);

  // Concurrent reads share the resolved session key without creating another thread.
  const [list, counts] = await Promise.all([client.listPages({ space: "team" }), client.counts()]);
  assert.equal(list.total, 0);
  assert.equal(counts.pending_proposals, 3);
  assert.equal(postSessionCount, 1);

  // Writes carry X-UA-Permission-CSRF and session_key in the JSON body.
  await client.savePage("team", "overview", { title: "Overview", body: "# Overview", base_revision: 1 });
  const saveCall = calls.find(c => c.url.endsWith("/pages/team/overview/save"));
  assert.equal(saveCall.headers[CSRF_HEADER], "mem-csrf-token");
  assert.equal(JSON.parse(saveCall.body).session_key, "web:created-1");
});

test("single-flight ensureSessionKey deduplicates concurrent calls before any thread exists (C05)", async () => {
  let getCount = 0;
  let postCount = 0;
  const client = createKnowledgeApiClient({
    fetchImpl: async (url, opts = {}) => {
      if (url === "/api/web-chat/sessions" && (!opts.method || opts.method === "GET")) {
        getCount += 1;
        await new Promise(r => setTimeout(r, 10));
        return jsonResponse({ sessions: [] });
      }
      if (url === "/api/web-chat/sessions" && opts.method === "POST") {
        postCount += 1;
        await new Promise(r => setTimeout(r, 10));
        return jsonResponse({ session: { session_key: "web:single-flight" } });
      }
      throw new Error(`Unexpected: ${url}`);
    },
  });

  const [k1, k2, k3] = await Promise.all([
    client.ensureSessionKey(),
    client.ensureSessionKey(),
    client.ensureSessionKey(),
  ]);
  assert.equal(k1, "web:single-flight");
  assert.equal(k2, "web:single-flight");
  assert.equal(k3, "web:single-flight");
  assert.equal(getCount, 1);
  assert.equal(postCount, 1);
});

test("401 clears auth state and notifies onUnauthorized, structured 409/422 errors keep payload, and stale sessions abort (C05)", async () => {
  const unauthorizedEvents = [];
  let mode = "ok";

  const client = createKnowledgeApiClient({
    onUnauthorized: info => unauthorizedEvents.push(info),
    fetchImpl: async (url, opts = {}) => {
      if (url === "/api/web-chat/session") {
        return jsonResponse({ display_name: "Ada", permission_csrf_token: "csrf-live" });
      }
      if (url === "/api/web-chat/knowledge/access") {
        return jsonResponse({ status: "ok", enabled: true });
      }
      if (url === "/api/web-chat/sessions") {
        return jsonResponse({ sessions: [{ session_key: "web:s1" }] });
      }
      if (mode === "review") {
        return jsonResponse(
          {
            status: "refused",
            error: { code: "review_required", message: "Review these details first." },
            review_flags: [{ category: "email", line: 3 }],
          },
          409,
        );
      }
      if (mode === "unauthorized") {
        return jsonResponse({ error: { code: "unauthorized", message: "Session expired." } }, 401);
      }
      if (mode === "slow") {
        await new Promise(r => setTimeout(r, 25));
        return jsonResponse({ status: "ok", pages: [] });
      }
      return jsonResponse({ status: "ok" });
    },
  });

  await client.bootstrap();

  // Structured 409 preserves status, code, and review_flags payload.
  mode = "review";
  await assert.rejects(
    () => client.savePage("team", "ops", { title: "Ops", body: "x", base_revision: 1 }),
    err =>
      err.status === 409 &&
      err.code === "review_required" &&
      Array.isArray(err.payload.review_flags) &&
      err.payload.review_flags.length === 1,
  );

  // Generation guard: resetting while a read is in flight aborts the stale request cleanly.
  mode = "slow";
  const inFlight = client.listPages({ space: "team" });
  client.reset();
  await assert.rejects(() => inFlight, err => err.name === "AbortError");

  // HTTP 401 notifies onUnauthorized once per ended session and clears CSRF token so UI keeps drafts safely.
  mode = "ok";
  await client.bootstrap();
  mode = "unauthorized";
  await assert.rejects(
    () => client.savePage("team", "ops", { title: "Ops", body: "draft", base_revision: 1 }),
    err => err.status === 401,
  );
  assert.equal(unauthorizedEvents.length, 1);
  assert.equal(unauthorizedEvents[0].reason, "session_expired");
  assert.equal(unauthorizedEvents[0].redirectUrl, SIGN_IN_REDIRECT_URL);
  assert.equal(client.hasCsrfToken(), false);
});

test("downloadExport parses gateway export metadata headers and Content-Disposition filename", async () => {
  assert.equal(
    parseContentDispositionFilename("attachment; filename*=UTF-8''team-knowledge%20vault.zip"),
    "team-knowledge vault.zip",
  );
  assert.equal(
    parseContentDispositionFilename('attachment; filename="vault.zip"'),
    "vault.zip",
  );

  const client = createKnowledgeApiClient({
    fetchImpl: async url => {
      if (url === "/api/web-chat/session") {
        return jsonResponse({ display_name: "Ada", permission_csrf_token: "csrf-exp" });
      }
      if (url === "/api/web-chat/knowledge/access") {
        return jsonResponse({ status: "ok", enabled: true });
      }
      if (url === "/api/web-chat/sessions") {
        return jsonResponse({ sessions: [{ session_key: "web:exp" }] });
      }
      if (url.startsWith("/api/web-chat/knowledge/export?")) {
        const hdrs = new Map([
          ["content-disposition", 'attachment; filename="knowledge-team-markdown.zip"'],
          ["x-knowledge-export-scope", "team"],
          ["x-knowledge-export-format", "markdown"],
          ["x-knowledge-export-page-count", "200"],
          ["x-knowledge-export-truncated", "true"],
          ["x-knowledge-export-incomplete", "false"],
          ["x-knowledge-export-page-limit", "200"],
          ["x-knowledge-export-total-available", "245"],
          ["x-knowledge-export-failed-reads", "0"],
        ]);
        return {
          ok: true,
          status: 200,
          headers: { get: name => hdrs.get(String(name).toLowerCase()) ?? null },
          async blob() {
            return new Blob([new Uint8Array([80, 75, 5, 6])], { type: "application/zip" });
          },
        };
      }
      throw new Error(`Unexpected: ${url}`);
    },
  });

  await client.bootstrap();
  const exp = await client.downloadExport({ format: "markdown", space: "team" });
  assert.equal(exp.filename, "knowledge-team-markdown.zip");
  assert.equal(exp.scope, "team");
  assert.equal(exp.format, "markdown");
  assert.equal(exp.pageCount, 200);
  assert.equal(exp.truncated, true);
  assert.equal(exp.incomplete, false);
  assert.equal(exp.pageLimit, 200);
  assert.equal(exp.totalAvailable, 245);
  assert.equal(exp.failedReads, 0);
  assert.equal(exp.blob.size, 4);
});

test("parseJsonResponse handles real Fetch Response plain-text errors and Retry-After without double-reading body", async () => {
  const client = createKnowledgeApiClient({
    fetchImpl: async url => {
      if (url === "/api/web-chat/session") {
        return new Response(JSON.stringify({ display_name: "Ada", permission_csrf_token: "csrf-1" }), { status: 200 });
      }
      if (url === "/api/web-chat/knowledge/access") {
        return new Response(JSON.stringify({ status: "ok", enabled: true }), { status: 200 });
      }
      if (url === "/api/web-chat/sessions") {
        return new Response(JSON.stringify({ sessions: [{ session_key: "web:real" }] }), { status: 200 });
      }
      if (url.startsWith("/api/web-chat/knowledge/export?")) {
        return new Response("Another export is already running.", {
          status: 429,
          headers: { "Retry-After": "5" },
        });
      }
      throw new Error(`Unexpected: ${url}`);
    },
  });

  await client.bootstrap();
  await assert.rejects(
    () => client.downloadExport({ format: "markdown", space: "team" }),
    err =>
      err.status === 429 &&
      err.retryAfter === "5" &&
      err.message === "Another export is already running.",
  );
});

test("cross-tab session changes recover same-person saves (stale CSRF and post-401) and block different-person saves (C69)", async () => {
  let activePerson = "person-alice";
  let activeCsrf = "csrf-1";
  let activeThread = "web:alice-1";
  let signedIn = true;
  let savedPayloads = [];
  const unauthorized = [];

  const client = createKnowledgeApiClient({
    onUnauthorized: info => unauthorized.push(info),
    fetchImpl: async (url, opts = {}) => {
      if (url === "/api/web-chat/session") {
        if (!signedIn) {
          return new Response("Your sign-in session expired.", {
            status: 401,
            headers: { "Content-Type": "text/plain" },
          });
        }
        return jsonResponse({
          display_name: activePerson === "person-alice" ? "Alice" : "Bob",
          canonical_user_id: activePerson,
          user_bound: true,
          permission_csrf_token: activeCsrf,
        });
      }
      if (url === "/api/web-chat/knowledge/access") {
        return jsonResponse({ status: "ok", enabled: true });
      }
      if (url === "/api/web-chat/sessions") {
        if (!signedIn) return new Response("Unauthorized", { status: 401, headers: { "Content-Type": "text/plain" } });
        return jsonResponse({ sessions: [{ session_key: activeThread }] });
      }
      if (url.startsWith("/api/web-chat/knowledge/pages/team/ops/save")) {
        if (!signedIn) return new Response("Unauthorized", { status: 401, headers: { "Content-Type": "text/plain" } });
        const sentCsrf = opts.headers?.[CSRF_HEADER];
        if (sentCsrf !== activeCsrf) {
          return new Response("Your sign-in session expired. Sign in again and retry.", {
            status: 403,
            headers: { "Content-Type": "text/plain" },
          });
        }
        const body = JSON.parse(opts.body);
        savedPayloads.push({ person: activePerson, body });
        return jsonResponse({ status: "ok", page: { space: "team", page: "ops", revision: 2 } });
      }
      if (url.startsWith("/api/web-chat/knowledge/counts")) {
        if (!signedIn) return new Response("Unauthorized", { status: 401, headers: { "Content-Type": "text/plain" } });
        if (!url.includes(encodeURIComponent(activeThread))) {
          return new Response("Thread not found.", { status: 404, headers: { "Content-Type": "text/plain" } });
        }
        return jsonResponse({ status: "ok", pending_proposals: 1 });
      }
      throw new Error(`Unexpected fetch: ${url}`);
    },
  });

  const boot = await client.bootstrap();
  assert.equal(boot.status, "ready");
  assert.equal(boot.personId, "person-alice");
  assert.equal(client.getSessionInfo().personId, "person-alice");

  // Case 1: Same person re-signs in in another tab (new CSRF token). Save refreshes token and succeeds without reload.
  activeCsrf = "csrf-2";
  const res1 = await client.savePage("team", "ops", { title: "Ops", body: "draft 1", base_revision: 1 });
  assert.equal(res1.status, "ok");
  assert.equal(savedPayloads.length, 1);
  assert.equal(savedPayloads[0].person, "person-alice");
  assert.equal(unauthorized.length, 0);

  // Case 2: Real 401 occurs; repeated 401 reads fire onUnauthorized only once; then Alice signs back in and Save succeeds.
  signedIn = false;
  await assert.rejects(() => client.counts(), err => err.status === 401);
  await assert.rejects(() => client.counts(), err => err.status === 401);
  assert.equal(unauthorized.length, 1);
  assert.equal(unauthorized[0].reason, "session_expired");

  signedIn = true;
  activeCsrf = "csrf-3";
  const res2 = await client.savePage("team", "ops", { title: "Ops", body: "draft 2", base_revision: 2 });
  assert.equal(res2.status, "ok");
  assert.equal(savedPayloads.length, 2);
  assert.equal(savedPayloads[1].person, "person-alice");

  // Case 3a: Different person (Bob) signs in in another tab -> save is refused and NEVER sent under Bob's account.
  activePerson = "person-bob";
  activeCsrf = "csrf-bob";
  activeThread = "web:bob-1";
  await assert.rejects(
    () => client.savePage("team", "ops", { title: "Ops", body: "alice secret draft", base_revision: 2 }),
    err => err.status === 403 && err.code === "person_changed",
  );
  assert.equal(savedPayloads.length, 2);
  assert.equal(unauthorized.length, 2);
  assert.equal(unauthorized[1].reason, "person_changed");

  // Case 3b: Different person detected on a read returning plain-text 404 ("Thread not found.").
  activePerson = "person-alice";
  activeCsrf = "csrf-alice-2";
  activeThread = "web:alice-2";
  await client.bootstrap();
  activePerson = "person-bob";
  activeCsrf = "csrf-bob-2";
  activeThread = "web:bob-2";
  await assert.rejects(
    () => client.counts(),
    err => err.status === 403 && err.code === "person_changed",
  );
  assert.equal(unauthorized[unauthorized.length - 1].reason, "person_changed");
});

test("session client supports AbortSignal, falls back cleanly on 502 HTML errors, reports not_registered, and keeps technical error details (C70)", async () => {
  // 1. not_registered status when session is not bound to a registered person.
  const unregistered = createKnowledgeApiClient({
    fetchImpl: async url => {
      if (url === "/api/web-chat/session") {
        return jsonResponse({
          display_name: "Guest",
          canonical_user_id: null,
          user_bound: false,
          permission_csrf_token: "csrf-guest",
        });
      }
      throw new Error(`Unexpected: ${url}`);
    },
  });
  const bootUnreg = await unregistered.bootstrap();
  assert.equal(bootUnreg.status, "not_registered");
  assert.equal(bootUnreg.redirectUrl, SIGN_IN_REDIRECT_URL);

  // 2. AbortSignal, HTML 502 fallback, and technical presentation details via settings_support.mjs.
  let seenSignal = null;
  let errorMode = "html502";
  const client = createKnowledgeApiClient({
    fetchImpl: async (url, opts = {}) => {
      if (url === "/api/web-chat/session") {
        return jsonResponse({ canonical_user_id: "person-1", user_bound: true, permission_csrf_token: "csrf-1" });
      }
      if (url === "/api/web-chat/knowledge/access") {
        return jsonResponse({ status: "ok", enabled: true });
      }
      if (url === "/api/web-chat/sessions") {
        return jsonResponse({ sessions: [{ session_key: "web:s1" }] });
      }
      seenSignal = opts.signal || null;
      if (opts.signal?.aborted) {
        throw new DOMException("Aborted", "AbortError");
      }
      if (errorMode === "html502") {
        return new Response("<html><head><title>502 Bad Gateway</title></head><body><h1>502</h1></body></html>", {
          status: 502,
          headers: { "Content-Type": "text/html" },
        });
      }
      return jsonResponse(
        {
          error: {
            code: "runtime_error",
            message: "Knowledge service failed.",
            technical: { status_code: 503, operation: "read", failure_type: "timeout" },
          },
        },
        503,
      );
    },
  });
  await client.bootstrap();

  const ac = new AbortController();
  ac.abort();
  await assert.rejects(() => client.listPages({ space: "team", signal: ac.signal }), err => err.name === "AbortError");
  assert.equal(seenSignal, ac.signal);

  errorMode = "html502";
  await assert.rejects(
    () => client.readPage("team", "home"),
    err => err.status === 502 && err.message === "Could not load this page.",
  );

  errorMode = "technical";
  await assert.rejects(
    () => client.readPage("team", "home"),
    err => err.status === 503 && err.message.includes("Technical: code=runtime_error"),
  );
});

test("person_changed stays sticky across subsequent saves, reads, and exports with zero gateway calls (C72)", async () => {
  let activePerson = "person-alice";
  let activeCsrf = "csrf-a";
  let activeThread = "web:alice";
  let gatewayHits = 0;

  const client = createKnowledgeApiClient({
    fetchImpl: async (url, opts = {}) => {
      gatewayHits += 1;
      if (url === "/api/web-chat/session") {
        return jsonResponse({
          display_name: activePerson,
          canonical_user_id: activePerson,
          user_bound: true,
          permission_csrf_token: activeCsrf,
        });
      }
      if (url === "/api/web-chat/knowledge/access") {
        return jsonResponse({ status: "ok", enabled: true });
      }
      if (url === "/api/web-chat/sessions") {
        return jsonResponse({ sessions: [{ session_key: activeThread }] });
      }
      if (url.startsWith("/api/web-chat/knowledge/pages/team/ops/save")) {
        if (opts.headers?.[CSRF_HEADER] !== activeCsrf) {
          return new Response("Invalid CSRF.", { status: 403, headers: { "Content-Type": "text/plain" } });
        }
        return jsonResponse({ status: "ok", page: { space: "team", page: "ops", revision: 2 } });
      }
      return new Response("Thread not found.", { status: 404, headers: { "Content-Type": "text/plain" } });
    },
  });

  const boot = await client.bootstrap();
  assert.equal(boot.status, "ready");

  // Bob signs in in another tab.
  activePerson = "person-bob";
  activeCsrf = "csrf-b";
  activeThread = "web:bob";

  // First save detects person_changed.
  await assert.rejects(
    () => client.savePage("team", "ops", { title: "Ops", body: "alice draft", base_revision: 1 }),
    err => err.status === 403 && err.code === "person_changed",
  );

  // Subsequent save, read, counts, and export MUST all refuse locally with ZERO gateway requests.
  const hitsBefore = gatewayHits;
  await assert.rejects(
    () => client.savePage("team", "ops", { title: "Ops", body: "alice draft again", base_revision: 1 }),
    err => err.status === 403 && err.code === "person_changed",
  );
  await assert.rejects(
    () => client.readPage("personal", "home"),
    err => err.status === 403 && err.code === "person_changed",
  );
  await assert.rejects(
    () => client.counts(),
    err => err.status === 403 && err.code === "person_changed",
  );
  await assert.rejects(
    () => client.downloadExport({ format: "markdown", space: "personal" }),
    err => err.status === 403 && err.code === "person_changed",
  );
  assert.equal(gatewayHits, hitsBefore, "No request should reach the gateway after person_changed");
});

test("onSessionRestored fires when a read or refresh succeeds after 401 and re-arms future expiry notifications (C77.1)", async () => {
  let signedIn = true;
  let unauthorizedCount = 0;
  let restoredCount = 0;

  const client = createKnowledgeApiClient({
    onUnauthorized: () => {
      unauthorizedCount += 1;
    },
    onSessionRestored: () => {
      restoredCount += 1;
    },
    fetchImpl: async url => {
      if (url === "/api/web-chat/session") {
        if (!signedIn) return new Response("Expired", { status: 401, headers: { "Content-Type": "text/plain" } });
        return jsonResponse({
          canonical_user_id: "person-alice",
          display_name: "Alice",
          user_bound: true,
          permission_csrf_token: "csrf-1",
        });
      }
      if (url === "/api/web-chat/knowledge/access") {
        return jsonResponse({ status: "ok", enabled: true });
      }
      if (url === "/api/web-chat/sessions") {
        if (!signedIn) return new Response("Expired", { status: 401, headers: { "Content-Type": "text/plain" } });
        return jsonResponse({ sessions: [{ session_key: "web:alice" }] });
      }
      if (!signedIn) return new Response("Expired", { status: 401, headers: { "Content-Type": "text/plain" } });
      return jsonResponse({ status: "ok", pending_proposals: 0 });
    },
  });

  await client.bootstrap();
  signedIn = false;
  await assert.rejects(() => client.counts(), err => err.status === 401);
  assert.equal(unauthorizedCount, 1);
  assert.equal(restoredCount, 0);

  // Person signs back in and retries a plain read (not only editor save).
  signedIn = true;
  await client.counts();
  assert.equal(restoredCount, 1);

  // A second expiry later notifies onUnauthorized again.
  signedIn = false;
  await assert.rejects(() => client.counts(), err => err.status === 401);
  assert.equal(unauthorizedCount, 2);
});

test("cross-tab account switch after 401 expiry blocks counts, reads, exports, and session-key lookup with person_changed (F1)", async () => {
  const cases = [
    { name: "counts", invoke: client => client.counts() },
    { name: "readPage", invoke: client => client.readPage("personal", "notes") },
    { name: "downloadExport", invoke: client => client.downloadExport({ format: "markdown", space: "personal" }) },
    { name: "ensureSessionKey", invoke: client => client.ensureSessionKey() },
  ];

  for (const scenario of cases) {
    let signedIn = true;
    let activePerson = "person-alice";
    let activeCsrf = "csrf-alice";
    let activeThread = "web:alice";
    const unauthorized = [];
    const postSwitchUrls = [];

    const client = createKnowledgeApiClient({
      onUnauthorized: info => unauthorized.push(info),
      fetchImpl: async url => {
        if (activePerson === "person-bob") {
          postSwitchUrls.push(url);
        }
        if (url === "/api/web-chat/session") {
          if (!signedIn) {
            return new Response("Expired", { status: 401, headers: { "Content-Type": "text/plain" } });
          }
          return jsonResponse({
            canonical_user_id: activePerson,
            display_name: activePerson === "person-alice" ? "Alice" : "Bob",
            user_bound: true,
            permission_csrf_token: activeCsrf,
          });
        }
        if (url === "/api/web-chat/knowledge/access") {
          return jsonResponse({ status: "ok", enabled: true });
        }
        if (url === "/api/web-chat/sessions") {
          if (!signedIn) return new Response("Expired", { status: 401, headers: { "Content-Type": "text/plain" } });
          return jsonResponse({ sessions: [{ session_key: activeThread }] });
        }
        if (!signedIn) {
          return new Response("Expired", { status: 401, headers: { "Content-Type": "text/plain" } });
        }
        if (url.startsWith("/api/web-chat/knowledge/export?")) {
          return new Response(new Uint8Array([80, 75, 5, 6]), { status: 200 });
        }
        return jsonResponse({ status: "ok", pending_proposals: 99, page: { space: "personal", page: "notes", body: "Bob private" } });
      },
    });

    const boot = await client.bootstrap();
    assert.equal(boot.status, "ready");

    // 1. Alice's session expires (401 clears sessionInfo/csrfToken/sessionKey while keeping boundPersonId).
    signedIn = false;
    await assert.rejects(() => client.counts(), err => err.status === 401);
    assert.equal(unauthorized.length, 1);
    assert.equal(unauthorized[0].reason, "session_expired");

    // 2. Bob signs into Web Chat in another tab.
    signedIn = true;
    activePerson = "person-bob";
    activeCsrf = "csrf-bob";
    activeThread = "web:bob";

    // 3. Any read, export, counts poll, or session-key lookup MUST verify /api/web-chat/session first
    //    and reject with person_changed without ever touching /api/web-chat/sessions or Bob's data.
    await assert.rejects(
      () => scenario.invoke(client),
      err => err.status === 403 && err.code === "person_changed",
      `Expected person_changed for ${scenario.name}`,
    );
    assert.deepEqual(
      postSwitchUrls,
      ["/api/web-chat/session"],
      `Expected only /api/web-chat/session after switch for ${scenario.name}, saw: ${postSwitchUrls.join(", ")}`,
    );
    assert.equal(unauthorized.length, 2);
    assert.equal(unauthorized[1].reason, "person_changed");
  }
});

test("cross-tab switch via enrollment or unbound session keeps bound person and locks with person_changed (F1, C108)", async () => {
  // Sequence A: Bob starts invitation enrollment (answer names Bob's canonical_user_id) while Alice's tab polls.
  // Sequence B: An enrollment answer without canonical_user_id arrives in between, then Bob finishes enrollment.
  // Sequence C: An unbound session (user_bound: false) arrives in between, then Bob signs in.
  const sequences = [
    {
      name: "enrollment_naming_bob",
      intermediateSession: {
        permanent_token_required: true,
        canonical_user_id: "person-bob",
        display_name: "Bob",
        user_bound: true,
        permission_csrf_token: "csrf-bob-enroll",
      },
      locksImmediately: true,
    },
    {
      name: "enrollment_without_person_id",
      intermediateSession: {
        permanent_token_required: true,
        canonical_user_id: "",
        display_name: "",
        user_bound: false,
        permission_csrf_token: "",
      },
      intermediateReason: "enrollment_required",
      intermediateStatus: 401,
      locksImmediately: false,
    },
    {
      name: "unbound_session_in_between",
      intermediateSession: {
        permanent_token_required: false,
        canonical_user_id: null,
        display_name: "Guest",
        user_bound: false,
        permission_csrf_token: "csrf-guest",
      },
      intermediateReason: "not_registered",
      intermediateStatus: 403,
      locksImmediately: false,
    },
  ];

  for (const seq of sequences) {
    let phase = "alice";
    const unauthorized = [];
    let restoredCount = 0;
    const postSwitchUrls = [];

    const client = createKnowledgeApiClient({
      onUnauthorized: info => unauthorized.push(info),
      onSessionRestored: () => {
        restoredCount += 1;
      },
      fetchImpl: async url => {
        if (phase === "intermediate" || phase === "bob") {
          postSwitchUrls.push(url);
        }
        if (url === "/api/web-chat/session") {
          if (phase === "expired") {
            return new Response("Expired", { status: 401, headers: { "Content-Type": "text/plain" } });
          }
          if (phase === "alice") {
            return jsonResponse({
              canonical_user_id: "person-alice",
              display_name: "Alice",
              user_bound: true,
              permission_csrf_token: "csrf-alice",
            });
          }
          if (phase === "intermediate") {
            return jsonResponse(seq.intermediateSession);
          }
          return jsonResponse({
            canonical_user_id: "person-bob",
            display_name: "Bob",
            user_bound: true,
            permission_csrf_token: "csrf-bob",
          });
        }
        if (url === "/api/web-chat/knowledge/access") {
          return jsonResponse({ status: "ok", enabled: true });
        }
        if (url === "/api/web-chat/sessions") {
          if (phase === "expired") return new Response("Expired", { status: 401, headers: { "Content-Type": "text/plain" } });
          return jsonResponse({ sessions: [{ session_key: phase === "alice" ? "web:alice" : "web:bob" }] });
        }
        if (phase === "expired") {
          return new Response("Expired", { status: 401, headers: { "Content-Type": "text/plain" } });
        }
        return jsonResponse({ status: "ok", pending_proposals: 99, page: { space: "personal", page: "notes", body: "bob private" } });
      },
    });

    const boot = await client.bootstrap();
    assert.equal(boot.status, "ready");

    // 1. Alice's session expires on a counts poll.
    phase = "expired";
    await assert.rejects(() => client.counts(), err => err.status === 401);
    assert.equal(unauthorized.length, 1);
    assert.equal(unauthorized[0].reason, "session_expired");

    // 2. Intermediate step occurs in another tab while Alice's tab polls counts().
    phase = "intermediate";
    if (seq.locksImmediately) {
      await assert.rejects(
        () => client.counts(),
        err => err.status === 403 && err.code === "person_changed",
        `Expected immediate person_changed for ${seq.name}`,
      );
    } else {
      await assert.rejects(
        () => client.counts(),
        err => err.status === seq.intermediateStatus && err.code === seq.intermediateReason,
        `Expected ${seq.intermediateReason} for ${seq.name}`,
      );
    }

    // 3. Bob completes sign-in; counts, readPage, and savePage MUST all refuse with person_changed.
    phase = "bob";
    await assert.rejects(
      () => client.counts(),
      err => err.status === 403 && err.code === "person_changed",
      `Expected person_changed on counts for ${seq.name}`,
    );
    await assert.rejects(
      () => client.readPage("personal", "notes"),
      err => err.status === 403 && err.code === "person_changed",
      `Expected person_changed on readPage for ${seq.name}`,
    );
    await assert.rejects(
      () => client.savePage("team", "ops", { title: "Ops", body: "alice draft", base_revision: 1 }),
      err => err.status === 403 && err.code === "person_changed",
      `Expected person_changed on savePage for ${seq.name}`,
    );

    assert.ok(
      postSwitchUrls.length > 0 && postSwitchUrls.every(u => u === "/api/web-chat/session"),
      `Expected only /api/web-chat/session after switch for ${seq.name}, saw: ${postSwitchUrls.join(", ")}`,
    );
    assert.equal(restoredCount, 0, `Expected onSessionRestored never to fire for ${seq.name}`);
    assert.equal(unauthorized[unauthorized.length - 1].reason, "person_changed");
  }
});

function createMemoryStorage() {
  const map = new Map();
  return {
    getItem: key => (map.has(key) ? map.get(key) : null),
    setItem: (key, value) => map.set(key, String(value)),
    removeItem: key => map.delete(key),
    _map: map,
  };
}

test("Ask reuses existing 'Ask · Knowledge' thread by exact alias in a fresh tab with empty storage", async () => {
  const storage = createMemoryStorage();
  const calls = [];

  const client = createKnowledgeApiClient({
    askStorage: storage,
    fetchImpl: async (url, opts = {}) => {
      const method = opts.method || "GET";
      calls.push({ url, method, body: opts.body ? JSON.parse(opts.body) : null });
      if (url === "/api/web-chat/session") {
        return jsonResponse({
          canonical_user_id: "person_alice",
          display_name: "Alice",
          permission_csrf_token: "csrf-ask-fresh",
        });
      }
      if (url === "/api/web-chat/knowledge/access") {
        return jsonResponse({ status: "ok", enabled: true });
      }
      if (url === "/api/web-chat/sessions" && method === "GET") {
        return jsonResponse({
          sessions: [
            { session_key: "web:general-1", session_alias: "General chat" },
            { session_key: "web:ask-archived", session_alias: ASK_THREAD_BASE_TITLE, archived: true },
            { session_key: "web:ask-existing-1", session_alias: ASK_THREAD_BASE_TITLE },
          ],
          event_cursor: "cur-42",
        });
      }
      if (url === "/api/web-chat/chat" && method === "POST") {
        return jsonResponse({
          status: "ok",
          session_key: "web:ask-existing-1",
          conversation_id: "conv-ask-existing",
          knowledge_view_sent: true,
          messages: [{ message_id: "m1", role: "user", content: JSON.parse(opts.body).message }],
          event_cursor: "cur-43",
        });
      }
      throw new Error(`Unexpected fetch: ${method} ${url}`);
    },
  });

  const boot = await client.bootstrap();
  assert.equal(boot.status, "ready");
  assert.equal(storage.getItem(ASK_SESSION_STORAGE_KEY), null);

  // Fresh tab looks up by name and reuses 'web:ask-existing-1' without POSTing a new thread.
  const resolved = await client.ensureAskSessionKey();
  assert.equal(resolved.sessionKey, "web:ask-existing-1");
  assert.equal(resolved.title, ASK_THREAD_BASE_TITLE);
  assert.equal(resolved.created, false);
  assert.equal(calls.filter(c => c.url === "/api/web-chat/sessions" && c.method === "POST").length, 0);

  const saved = JSON.parse(storage.getItem(ASK_SESSION_STORAGE_KEY));
  assert.equal(saved.personId, "person_alice");
  assert.equal(saved.sessionKey, "web:ask-existing-1");
  assert.equal(saved.title, ASK_THREAD_BASE_TITLE);

  const kv = { page: "team/release-process", revision: 7, section_slug: "rollback" };
  await client.sendAskMessage({
    message: "What triggers a rollback?",
    clientRequestId: "req-fresh-1",
    knowledgeView: kv,
  });
  const chatCall = calls.find(c => c.url === "/api/web-chat/chat");
  assert.equal(chatCall.body.session_key, "web:ask-existing-1");
  assert.deepEqual(chatCall.body.knowledge_view, kv);
});

test("Ask defers thread creation until first send, single-flights concurrent calls, and uses plain title", async () => {
  const storage = createMemoryStorage();
  const calls = [];
  let createdCount = 0;

  const client = createKnowledgeApiClient({
    askStorage: storage,
    fetchImpl: async (url, opts = {}) => {
      const method = opts.method || "GET";
      calls.push({ url, method, body: opts.body ? JSON.parse(opts.body) : null });
      if (url === "/api/web-chat/session") {
        return jsonResponse({
          canonical_user_id: "person_alice",
          display_name: "Alice",
          permission_csrf_token: "csrf-ask-1",
        });
      }
      if (url === "/api/web-chat/knowledge/access") {
        return jsonResponse({ status: "ok", enabled: true });
      }
      if (url === "/api/web-chat/sessions" && method === "GET") {
        return jsonResponse({
          sessions: [{ session_key: "web:general-1", session_alias: null }],
          event_cursor: "cur-1",
        });
      }
      if (url === "/api/web-chat/sessions" && method === "POST") {
        createdCount += 1;
        return jsonResponse(
          { session: { session_key: "web:ask-dedicated-1" }, event_cursor: "cur-2" },
          201,
        );
      }
      if (url === "/api/web-chat/sessions/web%3Aask-dedicated-1" && method === "PATCH") {
        return jsonResponse({
          status: "ok",
          session_key: "web:ask-dedicated-1",
          session_alias: JSON.parse(opts.body).session_alias,
        });
      }
      if (url === "/api/web-chat/chat" && method === "POST") {
        return jsonResponse({
          status: "ok",
          session_key: "web:ask-dedicated-1",
          conversation_id: "conv-ask-1",
          knowledge_view_sent: Boolean(JSON.parse(opts.body).knowledge_view),
          messages: [{ message_id: "m1", role: "user", content: JSON.parse(opts.body).message }],
          event_cursor: "cur-3",
        });
      }
      if (url.startsWith("/api/web-chat/sessions/web%3Aask-dedicated-1/messages")) {
        return jsonResponse({ status: "ok", messages: [], event_cursor: "cur-10" });
      }
      if (url === "/api/web-chat/sessions/web%3Aask-dedicated-1/live-progress") {
        return jsonResponse({ status: "ok", active: true, steps: [{ id: "s1", summary: "Reading page" }] });
      }
      throw new Error(`Unexpected fetch: ${method} ${url}`);
    },
  });

  const boot = await client.bootstrap();
  assert.equal(boot.status, "ready");
  assert.equal(boot.sessionKey, "web:general-1");

  // Opening Ask (read-only lookup, messages, live-progress) must NOT create a thread.
  const preOpen = await client.findAskSessionKey();
  assert.equal(preOpen.sessionKey, "");
  const emptyMsgs = await client.getAskMessages();
  assert.deepEqual(emptyMsgs.messages, []);
  const emptyProgress = await client.getAskLiveProgress();
  assert.equal(emptyProgress.active, false);
  assert.equal(createdCount, 0);

  // Concurrent ensureAskSessionKey calls single-flight to one dedicated Ask session with plain title.
  const [r1, r2] = await Promise.all([client.ensureAskSessionKey(), client.ensureAskSessionKey()]);
  assert.equal(r1.sessionKey, "web:ask-dedicated-1");
  assert.equal(r2.sessionKey, "web:ask-dedicated-1");
  assert.notEqual(r1.sessionKey, boot.sessionKey);
  assert.equal(r1.title, ASK_THREAD_BASE_TITLE);
  assert.equal(createdCount, 1);

  const patchCalls = calls.filter(c => c.method === "PATCH");
  assert.equal(patchCalls.length, 1);
  assert.equal(patchCalls[0].body.session_alias, ASK_THREAD_BASE_TITLE);

  // Sending with knowledge_view targets the dedicated Ask thread; null omits the field.
  const kv = { page: "team/release-process", revision: 7, section_slug: "rollback" };
  await client.sendAskMessage({ message: "What triggers a rollback?", clientRequestId: "req-1", knowledgeView: kv });
  await client.sendAskMessage({ message: "Thanks!", clientRequestId: "req-2", knowledgeView: null });
  const chatCalls = calls.filter(c => c.url === "/api/web-chat/chat");
  assert.equal(chatCalls[0].body.session_key, "web:ask-dedicated-1");
  assert.deepEqual(chatCalls[0].body.knowledge_view, kv);
  assert.equal("knowledge_view" in chatCalls[1].body, false);

  const msgs = await client.getAskMessages();
  assert.equal(msgs.event_cursor, "cur-10");
  const progress = await client.getAskLiveProgress();
  assert.equal(progress.active, true);
});

test("Ask resolves concurrent first-send 409 race by adopting the winner and archiving its spare thread", async () => {
  // Simulate a shared gateway backend where two tabs send their first Ask message concurrently.
  const serverSessions = [{ session_key: "web:general-1", session_alias: null, archived: false }];
  let nextSeq = 0;
  const archivedKeys = [];
  const renameTitles = [];
  const chatSessionKeys = [];

  // Barrier so both tabs see the empty list before either creates/renames.
  let listCount = 0;
  let releaseBothLists;
  const bothListed = new Promise(resolve => {
    releaseBothLists = resolve;
  });

  function makeFetch() {
    return async (url, opts = {}) => {
      const method = opts.method || "GET";
      if (url === "/api/web-chat/session") {
        return jsonResponse({
          canonical_user_id: "person_alice",
          display_name: "Alice",
          permission_csrf_token: "csrf-race",
        });
      }
      if (url === "/api/web-chat/knowledge/access") {
        return jsonResponse({ status: "ok", enabled: true });
      }
      if (url === "/api/web-chat/sessions" && method === "GET") {
        // Bootstrap calls GET once per tab (calls 1 & 2); Ask lookup calls 3 & 4 race together.
        listCount += 1;
        if (listCount === 3) {
          await bothListed;
        } else if (listCount === 4) {
          releaseBothLists();
        }
        return jsonResponse({
          sessions: serverSessions.filter(s => !s.archived).map(s => ({ ...s })),
          event_cursor: "cur-race",
        });
      }
      if (url === "/api/web-chat/sessions" && method === "POST") {
        nextSeq += 1;
        const key = `web:ask-race-${nextSeq}`;
        serverSessions.unshift({ session_key: key, session_alias: null, archived: false });
        return jsonResponse({ session: { session_key: key }, event_cursor: "cur-race-post" }, 201);
      }
      if (url.startsWith("/api/web-chat/sessions/") && url.endsWith("/archive") && method === "POST") {
        const key = decodeURIComponent(
          url.slice("/api/web-chat/sessions/".length, -"/archive".length),
        );
        const found = serverSessions.find(s => s.session_key === key);
        if (found) found.archived = true;
        archivedKeys.push(key);
        return jsonResponse({ status: "ok" });
      }
      if (url.startsWith("/api/web-chat/sessions/") && method === "PATCH") {
        const key = decodeURIComponent(url.slice("/api/web-chat/sessions/".length));
        const alias = JSON.parse(opts.body).session_alias;
        renameTitles.push(alias);
        const taken = serverSessions.some(
          s => !s.archived && s.session_key !== key && s.session_alias === alias,
        );
        if (taken) {
          return {
            ok: false,
            status: 409,
            headers: { get: () => "text/plain" },
            async text() {
              return `Thread name already exists: ${alias}`;
            },
          };
        }
        const row = serverSessions.find(s => s.session_key === key);
        if (row) row.session_alias = alias;
        return jsonResponse({ status: "ok", session_key: key, session_alias: alias });
      }
      if (url === "/api/web-chat/chat" && method === "POST") {
        const body = JSON.parse(opts.body);
        chatSessionKeys.push(body.session_key);
        return jsonResponse({
          status: "ok",
          session_key: body.session_key,
          conversation_id: "conv-winner",
          knowledge_view_sent: false,
          messages: [{ message_id: `m-${chatSessionKeys.length}`, role: "user", content: body.message }],
          event_cursor: "cur-chat",
        });
      }
      throw new Error(`Unexpected fetch: ${method} ${url}`);
    };
  }

  const tab1 = createKnowledgeApiClient({ askStorage: createMemoryStorage(), fetchImpl: makeFetch() });
  const tab2 = createKnowledgeApiClient({ askStorage: createMemoryStorage(), fetchImpl: makeFetch() });
  await tab1.bootstrap();
  await tab2.bootstrap();

  await Promise.all([
    tab1.sendAskMessage({ message: "Question from tab 1", clientRequestId: "req-t1" }),
    tab2.sendAskMessage({ message: "Question from tab 2", clientRequestId: "req-t2" }),
  ]);

  // Both tabs converged on the exact same winning thread with plain 'Ask · Knowledge'.
  assert.equal(tab1.getAskSessionKey(), tab2.getAskSessionKey());
  assert.equal(tab1.getAskThreadTitle(), ASK_THREAD_BASE_TITLE);
  assert.equal(tab2.getAskThreadTitle(), ASK_THREAD_BASE_TITLE);
  assert.deepEqual(chatSessionKeys, [tab1.getAskSessionKey(), tab1.getAskSessionKey()]);

  // Every rename attempted ONLY the plain title (never '(2)' or key suffixes).
  assert.ok(renameTitles.length >= 2);
  assert.ok(renameTitles.every(title => title === ASK_THREAD_BASE_TITLE));

  // Exactly one spare thread was archived via POST /api/web-chat/sessions/<key>/archive.
  assert.equal(archivedKeys.length, 1);
  assert.notEqual(archivedKeys[0], tab1.getAskSessionKey());
  const activeAskThreads = serverSessions.filter(
    s => !s.archived && s.session_alias === ASK_THREAD_BASE_TITLE,
  );
  assert.equal(activeAskThreads.length, 1);
});

test("Ask creates a fresh plain-titled thread if the person renamed or archived the previous one", async () => {
  const storage = createMemoryStorage();
  storage.setItem(
    ASK_SESSION_STORAGE_KEY,
    JSON.stringify({
      personId: "person_alice",
      sessionKey: "web:ask-old-renamed",
      title: ASK_THREAD_BASE_TITLE,
    }),
  );

  const renamedAliases = [];
  const client = createKnowledgeApiClient({
    askStorage: storage,
    fetchImpl: async (url, opts = {}) => {
      const method = opts.method || "GET";
      if (url === "/api/web-chat/session") {
        return jsonResponse({
          canonical_user_id: "person_alice",
          display_name: "Alice",
          permission_csrf_token: "csrf-renamed",
        });
      }
      if (url === "/api/web-chat/knowledge/access") {
        return jsonResponse({ status: "ok", enabled: true });
      }
      if (url === "/api/web-chat/sessions" && method === "GET") {
        return jsonResponse({
          sessions: [
            { session_key: "web:general-1", session_alias: null },
            { session_key: "web:ask-old-renamed", session_alias: "Q4 release notes" },
          ],
          event_cursor: "cur-r1",
        });
      }
      if (url === "/api/web-chat/sessions" && method === "POST") {
        return jsonResponse({ session: { session_key: "web:ask-fresh-1" } }, 201);
      }
      if (url === "/api/web-chat/sessions/web%3Aask-fresh-1" && method === "PATCH") {
        const alias = JSON.parse(opts.body).session_alias;
        renamedAliases.push(alias);
        return jsonResponse({ status: "ok", session_key: "web:ask-fresh-1", session_alias: alias });
      }
      throw new Error(`Unexpected fetch: ${method} ${url}`);
    },
  });

  await client.bootstrap();
  const res = await client.ensureAskSessionKey();
  assert.equal(res.sessionKey, "web:ask-fresh-1");
  assert.equal(res.title, ASK_THREAD_BASE_TITLE);
  assert.equal(res.created, true);
  assert.deepEqual(renamedAliases, [ASK_THREAD_BASE_TITLE]);
});

test("Ask clears stored thread on person_changed and closes/reopens SSE stream from stored cursor", async () => {
  const storage = createMemoryStorage();
  storage.setItem(
    ASK_SESSION_STORAGE_KEY,
    JSON.stringify({
      personId: "person_alice",
      sessionKey: "web:alice-ask-1",
      title: ASK_THREAD_BASE_TITLE,
    }),
  );

  let currentUser = "person_alice";
  const unauthorized = [];
  const sseSources = [];

  const client = createKnowledgeApiClient({
    askStorage: storage,
    onUnauthorized: info => unauthorized.push(info),
    eventSourceFactory: url => {
      const listeners = new Map();
      const src = {
        url,
        closed: false,
        onmessage: null,
        onerror: null,
        addEventListener(type, fn) {
          listeners.set(type, fn);
        },
        emit(type, evt) {
          listeners.get(type)?.(evt);
        },
        close() {
          this.closed = true;
        },
      };
      sseSources.push(src);
      return src;
    },
    fetchImpl: async url => {
      if (url === "/api/web-chat/session") {
        return jsonResponse({
          canonical_user_id: currentUser,
          display_name: currentUser === "person_alice" ? "Alice" : "Bob",
          permission_csrf_token: `csrf-${currentUser}`,
        });
      }
      if (url === "/api/web-chat/knowledge/access") {
        return jsonResponse({ status: "ok", enabled: true });
      }
      if (url === "/api/web-chat/sessions") {
        if (currentUser === "person_alice") {
          return jsonResponse({
            sessions: [
              { session_key: "web:general-alice", session_alias: null },
              { session_key: "web:alice-ask-1", session_alias: ASK_THREAD_BASE_TITLE },
            ],
            event_cursor: "cur-1",
          });
        }
        return jsonResponse({
          sessions: [
            { session_key: "web:general-bob", session_alias: null },
            { session_key: "web:bob-ask-1", session_alias: ASK_THREAD_BASE_TITLE },
          ],
          event_cursor: "cur-bob-1",
        });
      }
      throw new Error(`Unexpected URL: ${url}`);
    },
  });

  await client.bootstrap();

  // SSE subscription delivers messages, tracks cursor across close/reopen, and handles cursor_reset_required.
  const pages = [];
  const resets = [];
  let storedCursor = "cur-1";
  const sub1 = client.subscribeAskEvents({
    afterCursor: storedCursor,
    onPage: p => {
      pages.push(p);
      if (p.next_cursor) storedCursor = p.next_cursor;
    },
    onCursorReset: p => resets.push(p),
  });
  assert.equal(sseSources.length, 1);
  assert.equal(sseSources[0].url, "/api/web-chat/events/stream?after=cur-1");
  sseSources[0].onmessage({
    data: JSON.stringify({
      status: "ok",
      messages: [{ session_key: "web:alice-ask-1", content: "Hi" }],
      next_cursor: "cur-2",
    }),
  });
  assert.equal(pages.length, 1);
  assert.equal(storedCursor, "cur-2");
  // Close stream (e.g. window minimized or tab hidden) and reopen from stored cursor.
  sub1.close();
  assert.equal(sseSources[0].closed, true);

  const sub2 = client.subscribeAskEvents({
    afterCursor: storedCursor,
    onPage: p => {
      pages.push(p);
      if (p.next_cursor) storedCursor = p.next_cursor;
    },
    onCursorReset: p => resets.push(p),
  });
  assert.equal(sseSources.length, 2);
  assert.equal(sseSources[1].url, "/api/web-chat/events/stream?after=cur-2");
  sseSources[1].onmessage({
    data: JSON.stringify({
      status: "ok",
      messages: [{ session_key: "web:alice-ask-1", content: "Follow-up" }],
      next_cursor: "cur-3",
    }),
  });
  assert.equal(pages.length, 2);
  sseSources[1].onmessage({ data: JSON.stringify({ status: "cursor_reset_required", event_cursor: "cur-9" }) });
  assert.equal(resets.length, 1);
  sub2.close();
  assert.equal(sseSources[1].closed, true);

  // Switch signed-in person in another tab -> ensureAskSessionKey detects person_changed,
  // clears storage, and NEVER adopts Bob's 'Ask · Knowledge' thread.
  currentUser = "person_bob";
  await assert.rejects(
    () => client.ensureAskSessionKey(),
    err => err.status === 403 && err.code === "person_changed",
  );
  assert.equal(storage.getItem(ASK_SESSION_STORAGE_KEY), null);
  assert.equal(client.getAskSessionKey(), "");
  assert.equal(unauthorized[unauthorized.length - 1].reason, "person_changed");
});
