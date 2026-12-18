import test from "node:test";
import assert from "node:assert/strict";

import {
  ASK_THREAD_BASE_TITLE,
  ASK_THREAD_ENDPOINT,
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

test("Ask resolves its dedicated thread via GET/POST /api/web-chat/knowledge/ask-thread without browser-side session guessing (C49)", async () => {
  const calls = [];
  let postAskCount = 0;

  const client = createKnowledgeApiClient({
    fetchImpl: async (url, opts = {}) => {
      const method = opts.method || "GET";
      calls.push({
        url,
        method,
        headers: opts.headers || {},
        body: opts.body ? JSON.parse(opts.body) : null,
      });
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
      if (url === ASK_THREAD_ENDPOINT && method === "GET") {
        return jsonResponse({
          status: "ok",
          canonical_user_id: "person_alice",
          session: null,
          event_cursor: "cur-2",
        });
      }
      if (url === ASK_THREAD_ENDPOINT && method === "POST") {
        postAskCount += 1;
        return jsonResponse(
          {
            status: "ok",
            canonical_user_id: "person_alice",
            session: {
              session_key: "web:ask-alice-1",
              session_alias: "Ask · Knowledge · Alice",
            },
            created: true,
            reopened: false,
            event_cursor: "cur-3",
          },
          201,
        );
      }
      if (url === "/api/web-chat/chat" && method === "POST") {
        return jsonResponse({
          status: "ok",
          session_key: "web:ask-alice-1",
          conversation_id: "conv-ask-1",
          knowledge_view_sent: Boolean(JSON.parse(opts.body).knowledge_view),
          messages: [{ message_id: "m1", role: "user", content: JSON.parse(opts.body).message }],
          event_cursor: "cur-4",
        });
      }
      if (url.startsWith("/api/web-chat/sessions/web%3Aask-alice-1/messages")) {
        return jsonResponse({ status: "ok", messages: [], event_cursor: "cur-10" });
      }
      if (url === "/api/web-chat/sessions/web%3Aask-alice-1/live-progress") {
        return jsonResponse({ status: "ok", active: true, steps: [{ id: "s1", summary: "Reading page" }] });
      }
      throw new Error(`Unexpected fetch: ${method} ${url}`);
    },
  });

  const boot = await client.bootstrap();
  assert.equal(boot.status, "ready");
  assert.equal(boot.sessionKey, "web:general-1");

  // Opening Ask (read-only GET) must NOT create a thread.
  const preOpen = await client.findAskSessionKey();
  assert.equal(preOpen.sessionKey, "");
  assert.equal(preOpen.title, ASK_THREAD_BASE_TITLE);
  const emptyMsgs = await client.getAskMessages();
  assert.deepEqual(emptyMsgs.messages, []);
  const emptyProgress = await client.getAskLiveProgress();
  assert.equal(emptyProgress.active, false);
  assert.equal(postAskCount, 0);

  // Concurrent ensureAskSessionKey calls single-flight to one POST with CSRF header.
  const [r1, r2] = await Promise.all([client.ensureAskSessionKey(), client.ensureAskSessionKey()]);
  assert.equal(r1.sessionKey, "web:ask-alice-1");
  assert.equal(r2.sessionKey, "web:ask-alice-1");
  assert.equal(r1.title, "Ask · Knowledge · Alice");
  assert.equal(r1.created, true);
  assert.equal(client.getAskThreadTitle(), "Ask · Knowledge · Alice");
  assert.equal(postAskCount, 1);

  const postAskCall = calls.find(c => c.url === ASK_THREAD_ENDPOINT && c.method === "POST");
  assert.equal(postAskCall.headers[CSRF_HEADER], "csrf-ask-1");

  // Never calls browser-side POST/PATCH/archive on /api/web-chat/sessions for Ask.
  assert.equal(
    calls.filter(c => c.url.startsWith("/api/web-chat/sessions") && c.method !== "GET").length,
    0,
  );

  // Sending with knowledge_view targets the server-resolved Ask thread; null omits the field.
  const kv = { page: "team/release-process", revision: 7, section_slug: "rollback" };
  await client.sendAskMessage({ message: "What triggers a rollback?", clientRequestId: "req-1", knowledgeView: kv });
  await client.sendAskMessage({ message: "Thanks!", clientRequestId: "req-2", knowledgeView: null });
  const chatCalls = calls.filter(c => c.url === "/api/web-chat/chat");
  assert.equal(chatCalls[0].body.session_key, "web:ask-alice-1");
  assert.deepEqual(chatCalls[0].body.knowledge_view, kv);
  assert.equal("knowledge_view" in chatCalls[1].body, false);

  const msgs = await client.getAskMessages();
  assert.equal(msgs.event_cursor, "cur-10");
  const progress = await client.getAskLiveProgress();
  assert.equal(progress.active, true);
});

test("Ask reuses existing thread via GET /api/web-chat/knowledge/ask-thread and retries stale CSRF on POST (C49)", async () => {
  let activeCsrf = "csrf-old";
  let askPostAttempts = 0;

  const client = createKnowledgeApiClient({
    fetchImpl: async (url, opts = {}) => {
      const method = opts.method || "GET";
      if (url === "/api/web-chat/session") {
        return jsonResponse({
          canonical_user_id: "person_alice",
          display_name: "Alice",
          permission_csrf_token: activeCsrf,
        });
      }
      if (url === "/api/web-chat/knowledge/access") {
        return jsonResponse({ status: "ok", enabled: true });
      }
      if (url === "/api/web-chat/sessions" && method === "GET") {
        return jsonResponse({ sessions: [{ session_key: "web:general-1" }] });
      }
      if (url === ASK_THREAD_ENDPOINT && method === "GET") {
        return jsonResponse({
          status: "ok",
          canonical_user_id: "person_alice",
          session: {
            session_key: "web:ask-existing",
            session_alias: "Ask · Knowledge · Alice · a1b2c3",
          },
          event_cursor: "cur-20",
        });
      }
      if (url === ASK_THREAD_ENDPOINT && method === "POST") {
        askPostAttempts += 1;
        if (opts.headers?.[CSRF_HEADER] !== activeCsrf) {
          return new Response("Your sign-in session expired. Sign in again and retry.", {
            status: 403,
            headers: { "Content-Type": "text/plain" },
          });
        }
        return jsonResponse({
          status: "ok",
          canonical_user_id: "person_alice",
          session: {
            session_key: "web:ask-reopened",
            session_alias: "Ask · Knowledge · Alice · a1b2c3",
          },
          created: false,
          reopened: true,
          event_cursor: "cur-21",
        });
      }
      throw new Error(`Unexpected fetch: ${method} ${url}`);
    },
  });

  await client.bootstrap();
  const found = await client.findAskSessionKey();
  assert.equal(found.sessionKey, "web:ask-existing");
  assert.equal(found.title, "Ask · Knowledge · Alice · a1b2c3");
  assert.equal(found.created, false);
  assert.equal(askPostAttempts, 0);

  // Reset and simulate stale CSRF on POST: client refreshes session and retries once.
  await client.bootstrap();
  activeCsrf = "csrf-fresh";
  const reopened = await client.ensureAskSessionKey();
  assert.equal(reopened.sessionKey, "web:ask-reopened");
  assert.equal(reopened.title, "Ask · Knowledge · Alice · a1b2c3");
  assert.equal(reopened.reopened, true);
  assert.equal(askPostAttempts, 2);
});

test("Ask detects person_changed on GET/POST ask-thread and closes/reopens SSE stream from stored cursor (C49)", async () => {
  let currentUser = "person_alice";
  const unauthorized = [];
  const sseSources = [];

  const client = createKnowledgeApiClient({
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
    fetchImpl: async (url, opts = {}) => {
      const method = opts.method || "GET";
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
        return jsonResponse({
          sessions: [{ session_key: `web:general-${currentUser}` }],
          event_cursor: "cur-1",
        });
      }
      if (url === ASK_THREAD_ENDPOINT && method === "GET") {
        return jsonResponse({
          status: "ok",
          canonical_user_id: currentUser,
          session: {
            session_key: `web:ask-${currentUser}`,
            session_alias: `Ask · Knowledge · ${currentUser === "person_alice" ? "Alice" : "Bob"}`,
          },
          event_cursor: "cur-ask",
        });
      }
      if (url === ASK_THREAD_ENDPOINT && method === "POST") {
        if (opts.headers?.[CSRF_HEADER] !== `csrf-${currentUser}`) {
          return new Response("Your sign-in session expired.", {
            status: 403,
            headers: { "Content-Type": "text/plain" },
          });
        }
        return jsonResponse({
          status: "ok",
          canonical_user_id: currentUser,
          session: {
            session_key: `web:ask-${currentUser}`,
            session_alias: `Ask · Knowledge · ${currentUser === "person_alice" ? "Alice" : "Bob"}`,
          },
          created: false,
          reopened: false,
          event_cursor: "cur-ask-post",
        });
      }
      throw new Error(`Unexpected URL: ${method} ${url}`);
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
      messages: [{ session_key: "web:ask-person_alice", content: "Hi" }],
      next_cursor: "cur-2",
    }),
  });
  assert.equal(pages.length, 1);
  assert.equal(storedCursor, "cur-2");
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
      messages: [{ session_key: "web:ask-person_alice", content: "Follow-up" }],
      next_cursor: "cur-3",
    }),
  });
  assert.equal(pages.length, 2);
  sseSources[1].onmessage({ data: JSON.stringify({ status: "cursor_reset_required", event_cursor: "cur-9" }) });
  assert.equal(resets.length, 1);
  // F3: EventSource must be closed immediately on cursor_reset_required before onCursorReset.
  assert.equal(sseSources[1].closed, true);
  sub2.close();

  // Switch signed-in person in another tab -> GET findAskSessionKey immediately detects person_changed
  // via canonical_user_id and NEVER adopts Bob's Ask thread.
  currentUser = "person_bob";
  await assert.rejects(
    () => client.findAskSessionKey(),
    err => err.status === 403 && err.code === "person_changed",
  );
  assert.equal(client.getAskSessionKey(), "");
  assert.equal(unauthorized[unauthorized.length - 1].reason, "person_changed");

  // Re-bootstrap as Alice, switch to Bob, and verify POST ensureAskSessionKey also refuses with person_changed.
  currentUser = "person_alice";
  await client.bootstrap();
  currentUser = "person_bob";
  await assert.rejects(
    () => client.ensureAskSessionKey(),
    err => err.status === 403 && err.code === "person_changed",
  );
  assert.equal(client.getAskSessionKey(), "");
  assert.equal(unauthorized[unauthorized.length - 1].reason, "person_changed");
});

test("F17: sendAskMessage does not retry plain-text 404 knowledge_view refusals as missing threads", async () => {
  const calls = [];
  const client = createKnowledgeApiClient({
    fetchImpl: async (url, opts = {}) => {
      const method = opts.method || "GET";
      calls.push(`${method} ${url}`);
      if (url === "/api/web-chat/session") {
        return jsonResponse({
          canonical_user_id: "person_alice",
          display_name: "Alice",
          user_bound: true,
          permission_csrf_token: "csrf-alice",
        });
      }
      if (url === "/api/web-chat/knowledge/access") {
        return jsonResponse({ status: "ok", enabled: true });
      }
      if (url === "/api/web-chat/sessions") {
        return jsonResponse({ sessions: [{ session_key: "web:alice" }] });
      }
      if (url === "/api/web-chat/knowledge/ask-thread") {
        return jsonResponse({
          status: "ok",
          canonical_user_id: "person_alice",
          session: { session_key: "web:ask-alice", session_alias: "Ask · Knowledge · Alice" },
          created: false,
          reopened: false,
          event_cursor: "cur-1",
        });
      }
      if (url === "/api/web-chat/chat" && method === "POST") {
        return new Response("team/missing-page has no revision 99.", {
          status: 404,
          headers: { "Content-Type": "text/plain" },
        });
      }
      throw new Error(`Unexpected request: ${method} ${url}`);
    },
  });

  await client.bootstrap();
  calls.length = 0;
  await assert.rejects(
    () =>
      client.sendAskMessage({
        message: "Explain this",
        knowledgeView: { page: "team/missing-page", revision: 99 },
      }),
    err => err.status === 404 && err.message.includes("no revision 99"),
  );
  // Only ensureAskSessionKey + single POST /api/web-chat/chat — zero missing-thread retries.
  assert.deepEqual(calls, [
    "POST /api/web-chat/knowledge/ask-thread",
    "POST /api/web-chat/chat",
  ]);
});

test("startNewAskConversation saves, rotates cached Ask thread, retries stale CSRF, and keeps thread on refusal", async () => {
  const calls = [];
  let csrfVersion = 1;
  let newAttempts = 0;
  let shouldRefuse = false;
  const client = createKnowledgeApiClient({
    fetchImpl: async (url, opts = {}) => {
      const method = opts.method || "GET";
      calls.push({ method, url, headers: opts.headers || {}, body: opts.body || "" });
      if (url === "/api/web-chat/session") {
        return jsonResponse({
          canonical_user_id: "person_alice",
          display_name: "Alice",
          user_bound: true,
          permission_csrf_token: `csrf-v${csrfVersion}`,
        });
      }
      if (url === "/api/web-chat/knowledge/access") {
        return jsonResponse({ status: "ok", enabled: true });
      }
      if (url === "/api/web-chat/sessions") {
        return jsonResponse({ sessions: [{ session_key: "web:alice" }] });
      }
      if (url === "/api/web-chat/knowledge/ask-thread") {
        return jsonResponse({
          status: "ok",
          canonical_user_id: "person_alice",
          session: { session_key: "web:ask-1", session_alias: "Ask · Knowledge · Alice" },
          created: false,
          reopened: false,
          event_cursor: "cur-1",
        });
      }
      if (url === "/api/web-chat/knowledge/ask-thread/new" && method === "POST") {
        newAttempts += 1;
        if (shouldRefuse) {
          return jsonResponse(
            {
              status: "refused",
              error: {
                code: "request_open",
                message: "Wait for the current answer to finish before starting a new conversation.",
              },
            },
            409,
          );
        }
        if (newAttempts === 1) {
          csrfVersion = 2;
          return new Response("Invalid CSRF token.", { status: 403 });
        }
        return jsonResponse({
          status: "ok",
          canonical_user_id: "person_alice",
          saved: true,
          already_saved: false,
          saved_page: "personal/ask-20261218-0100-topic-abc123",
          saved_page_slug: "ask-20261218-0100-topic-abc123",
          saved_page_url: "/knowledge?space=personal&page=ask-20261218-0100-topic-abc123",
          previous_session_key: "web:ask-1",
          part_count: 1,
          message_count: 4,
          redacted_count: 0,
          session: { session_key: "web:ask-2", session_alias: "Ask · Knowledge · Alice" },
          event_cursor: "cur-2",
        });
      }
      throw new Error(`Unexpected request: ${method} ${url}`);
    },
  });

  await client.bootstrap();
  await client.ensureAskSessionKey({ createIfMissing: true });
  assert.equal(client.getAskSessionKey(), "web:ask-1");

  // Refusal keeps the cached Ask session intact so the conversation stays usable.
  shouldRefuse = true;
  await assert.rejects(
    () => client.startNewAskConversation(),
    err => err.status === 409 && err.code === "request_open",
  );
  assert.equal(client.getAskSessionKey(), "web:ask-1");

  // Success after stale CSRF 403 refresh switches to the fresh thread.
  shouldRefuse = false;
  newAttempts = 0;
  const outcome = await client.startNewAskConversation();
  assert.equal(outcome.saved, true);
  assert.equal(outcome.savedPage, "personal/ask-20261218-0100-topic-abc123");
  assert.equal(outcome.savedPageSlug, "ask-20261218-0100-topic-abc123");
  assert.equal(outcome.sessionKey, "web:ask-2");
  assert.equal(outcome.messageCount, 4);
  assert.equal(client.getAskSessionKey(), "web:ask-2");

  const newPosts = calls.filter(c => c.url === "/api/web-chat/knowledge/ask-thread/new");
  assert.equal(newPosts.length, 3);
  assert.equal(JSON.parse(newPosts[2].body).session_key, "web:ask-1");
  assert.equal(newPosts[2].headers["X-UA-Permission-CSRF"], "csrf-v2");
});

test("listAskHistory returns saved conversation items from /api/web-chat/knowledge/ask-history", async () => {
  const client = createKnowledgeApiClient({
    fetchImpl: async url => {
      if (url === "/api/web-chat/session") {
        return jsonResponse({
          canonical_user_id: "person_alice",
          display_name: "Alice",
          user_bound: true,
          permission_csrf_token: "csrf-alice",
        });
      }
      if (url === "/api/web-chat/knowledge/access") {
        return jsonResponse({ status: "ok", enabled: true });
      }
      if (url === "/api/web-chat/sessions") {
        return jsonResponse({ sessions: [{ session_key: "web:alice" }] });
      }
      if (url === "/api/web-chat/knowledge/ask-history") {
        return jsonResponse({
          status: "ok",
          items: [
            {
              page: "ask-20261218-0100-deploys-abc123",
              title: "How do deploys work?",
              started_at: "2026-12-18T01:00:00Z",
              ended_at: "2026-12-18T01:05:00Z",
              message_count: 6,
              part_count: 2,
            },
          ],
          total: 1,
        });
      }
      throw new Error(`Unexpected request: ${url}`);
    },
  });

  await client.bootstrap();
  const history = await client.listAskHistory();
  assert.equal(history.total, 1);
  assert.equal(history.items.length, 1);
  assert.equal(history.items[0].page, "ask-20261218-0100-deploys-abc123");
  assert.equal(history.items[0].message_count, 6);
});

test("C12: sendAskMessage, getAskMessages, and subscribeAskEvents recover when another tab saves the Ask thread", async () => {
  let activeAskKey = "web:ask-old";
  const sentToKeys = [];
  const messageFetches = [];
  let fakeEventSource = null;

  const client = createKnowledgeApiClient({
    eventSourceFactory: url => {
      fakeEventSource = { url, onmessage: null, onerror: null, closed: false, close() { this.closed = true; } };
      return fakeEventSource;
    },
    fetchImpl: async (url, opts = {}) => {
      const method = opts.method || "GET";
      if (url === "/api/web-chat/session") {
        return jsonResponse({
          canonical_user_id: "person_alice",
          display_name: "Alice",
          user_bound: true,
          permission_csrf_token: "csrf-alice",
        });
      }
      if (url === "/api/web-chat/knowledge/access") {
        return jsonResponse({ status: "ok", enabled: true });
      }
      if (url === "/api/web-chat/sessions") {
        return jsonResponse({ sessions: [{ session_key: "web:alice" }] });
      }
      if (url === "/api/web-chat/knowledge/ask-thread") {
        return jsonResponse({
          status: "ok",
          canonical_user_id: "person_alice",
          session: { session_key: activeAskKey, session_alias: "Ask · Knowledge · Alice" },
          created: false,
          reopened: false,
          event_cursor: "cur-1",
        });
      }
      if (url === "/api/web-chat/chat" && method === "POST") {
        const body = JSON.parse(opts.body);
        sentToKeys.push(body.session_key);
        if (body.session_key === "web:ask-old") {
          activeAskKey = "web:ask-fresh";
          return jsonResponse(
            {
              status: "refused",
              code: "thread_saved",
              error: {
                code: "thread_saved",
                message: "This Ask conversation was saved to a knowledge page and can no longer receive messages.",
              },
              saved_knowledge_page: "personal/ask-20261218-0100-old-abc123",
              saved_knowledge_url: "/knowledge?space=personal&page=ask-20261218-0100-old-abc123",
            },
            409,
          );
        }
        return jsonResponse({
          status: "ok",
          session_key: body.session_key,
          conversation_id: "conv_fresh",
          messages: [{ message_id: "m-1", role: "user", content: body.message, session_sequence: 1 }],
          event_cursor: "cur-2",
        });
      }
      if (url.startsWith("/api/web-chat/sessions/") && url.includes("/messages")) {
        messageFetches.push(url);
        if (url.includes("web%3Aask-fresh")) {
          activeAskKey = "web:ask-third";
          return jsonResponse({
            status: "ok",
            messages: [{ message_id: "m-old", role: "user", content: "Old", session_sequence: 1 }],
            has_more: false,
            event_cursor: "cur-3",
            saved_knowledge_page: "personal/ask-20261218-0200-fresh-def456",
            saved_knowledge_url: "/knowledge?space=personal&page=ask-20261218-0200-fresh-def456",
          });
        }
        if (url.includes("web%3Aask-third")) {
          return jsonResponse({
            status: "ok",
            messages: [],
            has_more: false,
            event_cursor: "cur-4",
          });
        }
      }
      throw new Error(`Unexpected request: ${method} ${url}`);
    },
  });

  await client.bootstrap();
  await client.ensureAskSessionKey({ createIfMissing: true });
  assert.equal(client.getAskSessionKey(), "web:ask-old");

  // 1. Stale send gets 409 thread_saved -> clears cache, resolves fresh thread, throws recovery error.
  let caught = null;
  try {
    await client.sendAskMessage({ message: "Follow up in stale tab" });
  } catch (err) {
    caught = err;
  }
  assert.ok(caught);
  assert.equal(caught.status, 409);
  assert.equal(caught.code, "thread_saved");
  assert.match(caught.message, /Send your message again to start in the new one/);
  assert.equal(caught.savedKnowledgePage, "personal/ask-20261218-0100-old-abc123");
  assert.equal(caught.freshSession?.sessionKey, "web:ask-fresh");
  assert.equal(client.getAskSessionKey(), "web:ask-fresh");

  // Re-sending goes to the fresh thread cleanly.
  const resent = await client.sendAskMessage({ message: "Follow up in stale tab" });
  assert.equal(resent.session_key, "web:ask-fresh");
  assert.deepEqual(sentToKeys, ["web:ask-old", "web:ask-fresh"]);

  // 2. getAskMessages sees saved_knowledge_page on cached thread -> switches to web:ask-third without old cursor.
  const msgResult = await client.getAskMessages({ limit: 50, before: "seq-99" });
  assert.equal(msgResult.thread_saved, true);
  assert.equal(msgResult.previous_session_key, "web:ask-fresh");
  assert.equal(msgResult.saved_knowledge_page, "personal/ask-20261218-0200-fresh-def456");
  assert.equal(client.getAskSessionKey(), "web:ask-third");
  assert.equal(messageFetches[1].includes("before="), false, "fresh thread fetch drops old before cursor");

  // 3. subscribeAskEvents receiving saved_ask_sessions for cached key clears cache and notifies caller.
  const savedEvents = [];
  const sub = client.subscribeAskEvents({
    afterCursor: "cur-4",
    onThreadSaved: info => savedEvents.push(info),
  });
  fakeEventSource.onmessage({
    data: JSON.stringify({
      status: "ok",
      messages: [],
      saved_ask_sessions: [
        {
          session_key: "web:ask-third",
          saved_knowledge_page: "personal/ask-20261218-0300-third-789012",
          saved_knowledge_url: "/knowledge?space=personal&page=ask-20261218-0300-third-789012",
        },
      ],
    }),
  });
  assert.equal(client.getAskSessionKey(), "");
  assert.deepEqual(savedEvents, [
    {
      sessionKey: "web:ask-third",
      savedKnowledgePage: "personal/ask-20261218-0300-third-789012",
      savedKnowledgeUrl: "/knowledge?space=personal&page=ask-20261218-0300-third-789012",
    },
  ]);
  sub.close();
});
