import test from "node:test";
import assert from "node:assert/strict";

import {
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

  // Writes without a CSRF token fail locally with EXPIRED_SESSION_MESSAGE.
  await assert.rejects(
    () => client.savePage("team", "ops", { title: "Ops", body: "x", base_revision: 1 }),
    err => err.status === 401 && err.message === EXPIRED_SESSION_MESSAGE,
  );

  // HTTP 401 notifies onUnauthorized and clears CSRF token so UI keeps unsaved drafts safely.
  mode = "ok";
  await client.bootstrap();
  mode = "unauthorized";
  await assert.rejects(
    () => client.savePage("team", "ops", { title: "Ops", body: "draft", base_revision: 1 }),
    err => err.status === 401,
  );
  assert.equal(unauthorizedEvents.length, 1);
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
