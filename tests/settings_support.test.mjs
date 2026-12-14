import assert from "node:assert/strict";
import test from "node:test";

import { parseResponse } from "../assistant_gateway/onboarding_web/assets/settings_support.mjs";

test("parseResponse reads JSON success and empty 200 bodies cleanly", async () => {
  const okJson = new Response(JSON.stringify({ status: "ok", count: 3 }), {
    status: 200,
    headers: { "Content-Type": "application/json" },
  });
  assert.deepEqual(await parseResponse(okJson, "Fallback"), { status: "ok", count: 3 });

  const emptyOk = new Response("", { status: 200 });
  assert.deepEqual(await parseResponse(emptyOk, "Fallback"), {});
});

test("parseResponse surfaces structured JSON errors, code, payload, and Retry-After", async () => {
  let unauthorizedCalled = 0;
  const resp = new Response(
    JSON.stringify({
      error: {
        code: "rate_limited",
        message: "Too many requests.",
        recovery: "Wait a moment and try again.",
      },
      extra: 42,
    }),
    {
      status: 429,
      headers: {
        "Content-Type": "application/json",
        "Retry-After": "15",
      },
    },
  );

  await assert.rejects(
    () =>
      parseResponse(resp, "Fallback", () => {
        unauthorizedCalled += 1;
      }),
    err => {
      assert.equal(err.status, 429);
      assert.equal(err.code, "rate_limited");
      assert.equal(err.message, "Too many requests. Wait a moment and try again.");
      assert.equal(err.retryAfter, "15");
      assert.equal(err.payload.extra, 42);
      return true;
    },
  );
  assert.equal(unauthorizedCalled, 1);
});

test("parseResponse accepts short text/plain errors and rejects long text, HTML proxy pages, and non-text bodies", async () => {
  const shortPlain = new Response("Invalid permission CSRF token.", {
    status: 403,
    headers: { "Content-Type": "text/plain; charset=utf-8" },
  });
  await assert.rejects(
    () => parseResponse(shortPlain, "Fallback error."),
    err => {
      assert.equal(err.status, 403);
      assert.equal(err.code, "");
      assert.equal(err.message, "Invalid permission CSRF token.");
      return true;
    },
  );

  const longPlain = new Response("x".repeat(300), {
    status: 500,
    headers: { "Content-Type": "text/plain" },
  });
  await assert.rejects(
    () => parseResponse(longPlain, "Fallback error."),
    err => {
      assert.equal(err.status, 500);
      assert.equal(err.message, "Fallback error.");
      return true;
    },
  );

  const htmlProxy = new Response("<html><body><h1>502 Bad Gateway</h1></body></html>", {
    status: 502,
    headers: { "Content-Type": "text/html" },
  });
  await assert.rejects(
    () => parseResponse(htmlProxy, "Fallback error."),
    err => {
      assert.equal(err.status, 502);
      assert.equal(err.message, "Fallback error.");
      return true;
    },
  );

  const htmlMarkedPlain = new Response("<!doctype html><html><body>Error</body></html>", {
    status: 502,
    headers: { "Content-Type": "text/plain" },
  });
  await assert.rejects(
    () => parseResponse(htmlMarkedPlain, "Fallback error."),
    err => {
      assert.equal(err.status, 502);
      assert.equal(err.message, "Fallback error.");
      return true;
    },
  );
});
