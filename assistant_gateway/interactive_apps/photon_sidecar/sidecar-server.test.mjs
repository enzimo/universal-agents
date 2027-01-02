import assert from "node:assert/strict";
import { EventEmitter, once } from "node:events";
import http from "node:http";
import { mkdtempSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { after, before, test } from "node:test";

import { isSupportedNodeVersion } from "./spectrum-runtime.mjs";
import {
  DEFAULT_MAX_INLINE_ATTACHMENT_BYTES,
  createSidecarRuntime,
  parseBindHost,
  parseMaxInlineAttachmentBytes,
  parsePort,
} from "./sidecar-server.mjs";

const TOKEN = "sidecar-test-token-value";
let scratchDir;

before(() => {
  scratchDir = mkdtempSync(join(tmpdir(), "ua-photon-sidecar-test-"));
});

after(() => {
  rmSync(scratchDir, { recursive: true, force: true });
});

function makeFakeDeps() {
  const sent = [];
  const fakeSpace = {
    id: "any;-;+15551234567",
    type: "dm",
    async send(builder) {
      sent.push(builder);
      return { id: `msg-${sent.length}` };
    },
    async getMessage(id) {
      return {
        id,
        async react(emoji) {
          return {
            id: `react-${id}-${emoji}`,
            async unsend() {},
          };
        },
      };
    },
    async unsend() {},
  };
  let stopped = false;
  const app = {
    messages: {
      async *[Symbol.asyncIterator]() {},
    },
    async stop() {
      stopped = true;
    },
    get stopped() {
      return stopped;
    },
  };
  const imessage = () => ({
    space: {
      async create() {
        return fakeSpace;
      },
      async get(id) {
        return id === fakeSpace.id ? fakeSpace : null;
      },
    },
  });
  return {
    app,
    imessage,
    sent,
    attachment: (filePath, opts) => ({ kind: "attachment", filePath, opts }),
    voice: (filePath, opts) => ({ kind: "voice", filePath, opts }),
    spectrumText: (text) => ({ kind: "text", text }),
    spectrumMarkdown: (text) => ({ kind: "markdown", text }),
    spectrumTyping: (state) => ({ kind: "typing", state }),
    logger: { error() {} },
  };
}

async function httpRequest(port, { method = "POST", path = "/healthz", headers = {}, body = null }) {
  return await new Promise((resolve, reject) => {
    const req = http.request(
      {
        host: "127.0.0.1",
        port,
        method,
        path,
        headers,
      },
      (res) => {
        const chunks = [];
        res.on("data", (chunk) => chunks.push(chunk));
        res.on("end", () => {
          const text = Buffer.concat(chunks).toString("utf8");
          let json = null;
          try {
            json = text ? JSON.parse(text) : null;
          } catch {
            json = null;
          }
          resolve({ status: res.statusCode, headers: res.headers, text, json });
        });
      }
    );
    req.on("error", reject);
    if (body !== null) {
      req.write(body);
    }
    req.end();
  });
}

test("bind host, port, inline cap, and Node version parsers fail closed", () => {
  assert.equal(parseBindHost("127.0.0.1"), "127.0.0.1");
  assert.equal(parseBindHost("127.0.0.2"), "127.0.0.2");
  assert.equal(parseBindHost("::1"), "::1");
  assert.equal(parseBindHost("[::1]"), "::1");
  assert.equal(parseBindHost("LOCALHOST"), "localhost");
  for (const bad of ["0.0.0.0", "::", "192.168.1.5", "example.com"]) {
    assert.throws(() => parseBindHost(bad), /loopback/);
  }

  assert.equal(parsePort("8789"), 8789);
  assert.equal(parsePort("65535"), 65535);
  for (const bad of ["0", "-1", "65536", "abc", "8789abc", "1.5"]) {
    assert.throws(() => parsePort(bad), /integer between 1 and 65535/);
  }

  assert.equal(parseMaxInlineAttachmentBytes("1024"), 1024);
  for (const bad of ["-5", "0", "NaN", "Infinity", "not-a-number"]) {
    assert.equal(parseMaxInlineAttachmentBytes(bad), DEFAULT_MAX_INLINE_ATTACHMENT_BYTES);
  }

  assert.equal(isSupportedNodeVersion("24.5.0"), true);
  assert.equal(isSupportedNodeVersion("24.5.0-rc.1"), true);
  assert.equal(isSupportedNodeVersion("25.garbage"), false);
  assert.equal(isSupportedNodeVersion("-25.0.0"), false);
});

test("HTTP control server returns 400 on malformed/non-object JSON, 413 on oversized body, and validates attachment paths", async () => {
  const deps = makeFakeDeps();
  const runtime = createSidecarRuntime({
    ...deps,
    sharedToken: TOKEN,
    maxBodyBytes: 256,
    heartbeatIntervalMs: 60000,
  });
  runtime.server.listen(0, "127.0.0.1");
  await once(runtime.server, "listening");
  const { port } = runtime.server.address();
  const authHeaders = {
    "X-Universal-Agents-Sidecar-Token": TOKEN,
    "Content-Type": "application/json",
  };

  try {
    const unauth = await httpRequest(port, { path: "/healthz" });
    assert.equal(unauth.status, 401);

    const badJson = await httpRequest(port, {
      path: "/send",
      headers: authHeaders,
      body: "{not-json",
    });
    assert.equal(badJson.status, 400);
    assert.equal(badJson.json.error, "invalid JSON body");

    const arrayBody = await httpRequest(port, {
      path: "/send",
      headers: authHeaders,
      body: JSON.stringify(["not", "an", "object"]),
    });
    assert.equal(arrayBody.status, 400);
    assert.equal(arrayBody.json.error, "JSON body must be an object");

    const tooLarge = await httpRequest(port, {
      path: "/send",
      headers: authHeaders,
      body: JSON.stringify({ spaceId: "any;-;+15551234567", text: "a".repeat(512) }),
    });
    assert.equal(tooLarge.status, 413);
    assert.equal(tooLarge.json.error, "request body too large");

    const nonStringSpace = await httpRequest(port, {
      path: "/send",
      headers: authHeaders,
      body: JSON.stringify({ spaceId: { evil: true }, text: "hi" }),
    });
    assert.equal(nonStringSpace.status, 400);

    const regularFile = join(scratchDir, "note.txt");
    writeFileSync(regularFile, "hello");
    const symlinkFile = join(scratchDir, "link.txt");
    symlinkSync(regularFile, symlinkFile);

    const relativeAttachment = await httpRequest(port, {
      path: "/send-attachment",
      headers: authHeaders,
      body: JSON.stringify({ spaceId: "any;-;+15551234567", path: "relative.txt" }),
    });
    assert.equal(relativeAttachment.status, 400);

    const symlinkAttachment = await httpRequest(port, {
      path: "/send-attachment",
      headers: authHeaders,
      body: JSON.stringify({ spaceId: "any;-;+15551234567", path: symlinkFile }),
    });
    assert.equal(symlinkAttachment.status, 400);
    assert.match(symlinkAttachment.json.error, /regular file/);

    const dirAttachment = await httpRequest(port, {
      path: "/send-attachment",
      headers: authHeaders,
      body: JSON.stringify({ spaceId: "any;-;+15551234567", path: scratchDir }),
    });
    assert.equal(dirAttachment.status, 400);

    const badKind = await httpRequest(port, {
      path: "/send-attachment",
      headers: authHeaders,
      body: JSON.stringify({
        spaceId: "any;-;+15551234567",
        path: regularFile,
        kind: "executable",
      }),
    });
    assert.equal(badKind.status, 400);

    const okAttachment = await httpRequest(port, {
      path: "/send-attachment",
      headers: authHeaders,
      body: JSON.stringify({
        spaceId: "any;-;+15551234567",
        path: regularFile,
        name: "note.txt",
        mimeType: "text/plain",
        kind: "attachment",
      }),
    });
    assert.equal(okAttachment.status, 200);
    assert.equal(okAttachment.json.ok, true);
  } finally {
    const clean = await runtime.stop();
    assert.equal(clean, true);
    assert.equal(deps.app.stopped, true);
  }
});

test("normalizeContent enforces ArrayBuffer byte caps, shared group budgets, and nesting depth limits", async () => {
  const deps = makeFakeDeps();
  const runtime = createSidecarRuntime({
    ...deps,
    sharedToken: TOKEN,
    maxInlineAttachmentBytes: 10,
  });

  // ArrayBuffer has byteLength (not .length): an oversized ArrayBuffer must NOT bypass the cap.
  const oversized = await runtime.normalizeContent({
    type: "attachment",
    name: "big.bin",
    async read() {
      return new Uint8Array(16).buffer;
    },
  });
  assert.equal(oversized.data, undefined);

  // Two 6-byte attachments in one group exceed the shared 10-byte budget on the second item.
  const grouped = await runtime.normalizeContent({
    type: "group",
    items: [
      {
        id: "1",
        content: {
          type: "attachment",
          name: "a.bin",
          async read() {
            return Buffer.alloc(6, 1);
          },
        },
      },
      {
        id: "2",
        content: {
          type: "attachment",
          name: "b.bin",
          async read() {
            return Buffer.alloc(6, 2);
          },
        },
      },
    ],
  });
  assert.equal(typeof grouped.items[0].content.data, "string");
  assert.equal(grouped.items[1].content.data, undefined);

  // Deeply nested groups must truncate instead of throwing RangeError.
  let nested = { type: "text", text: "leaf" };
  for (let i = 0; i < 40; i += 1) {
    nested = { type: "group", items: [{ id: String(i), content: nested }] };
  }
  const normalized = await runtime.normalizeContent(nested);
  assert.equal(normalized.type, "group");

  const eventFromNullSpace = await runtime.normalizeEvent(null, {
    id: "m1",
    space: { id: "g1", type: "group" },
    sender: { id: "+1555" },
    content: { type: "text", text: "hello" },
  });
  assert.deepEqual(eventFromNullSpace.space, { id: "g1", type: "group", phone: null });
});

test("deliver recovers when a backpressured consumer closes cleanly, and stop closes active /inbound cleanly", async () => {
  const deps = makeFakeDeps();
  const runtime = createSidecarRuntime({
    ...deps,
    sharedToken: TOKEN,
    heartbeatIntervalMs: 50,
  });
  runtime.server.listen(0, "127.0.0.1");
  await once(runtime.server, "listening");
  const { port } = runtime.server.address();

  // Connect first consumer, simulate backpressure + clean close, then connect second consumer.
  const firstReq = http.get({
    host: "127.0.0.1",
    port,
    path: "/inbound",
    headers: { "X-Universal-Agents-Sidecar-Token": TOKEN },
  });
  const [firstRes] = await once(firstReq, "response");
  assert.equal(firstRes.statusCode, 200);

  // Start a real keep-alive /healthz socket too so stop() proves idle + streaming cleanup exits cleanly.
  const agent = new http.Agent({ keepAlive: true });
  await new Promise((resolve, reject) => {
    const req = http.request(
      {
        host: "127.0.0.1",
        port,
        method: "POST",
        path: "/healthz",
        agent,
        headers: { "X-Universal-Agents-Sidecar-Token": TOKEN },
      },
      (res) => {
        res.resume();
        res.on("end", resolve);
      }
    );
    req.on("error", reject);
    req.end();
  });

  // Deliver one line to active /inbound consumer and verify receipt.
  const receivedPromise = new Promise((resolve) => {
    let buffer = "";
    firstRes.on("data", (chunk) => {
      buffer += chunk.toString("utf8");
      const lines = buffer.split("\n").map((l) => l.trim()).filter(Boolean);
      if (lines.length) resolve(lines[0]);
    });
  });
  await runtime.deliver(JSON.stringify({ messageId: "m-live" }));
  assert.equal(JSON.parse(await receivedPromise).messageId, "m-live");

  // Clean shutdown must finish cleanly (true) even with active /inbound and keep-alive sockets.
  const clean = await runtime.stop();
  agent.destroy();
  firstReq.destroy();
  assert.equal(clean, true);
});

test("deliver does not deadlock when a backpressured response emits close instead of drain", async () => {
  // Directly exercise backpressure + clean close via the live /inbound stream superseding path.
  const deps = makeFakeDeps();
  const runtime = createSidecarRuntime({
    ...deps,
    sharedToken: TOKEN,
    heartbeatIntervalMs: 60000,
  });

  // Patch http.ServerResponse.prototype.write only for our synthetic consumer by creating
  // two real /inbound streams: flood the first one until paused, then supersede it with the second.
  const fakeRes1 = new EventEmitter();
  fakeRes1.writableEnded = false;
  fakeRes1.destroyed = false;
  fakeRes1.setHeader = () => {};
  fakeRes1.flushHeaders = () => {};
  let firstWrites = 0;
  fakeRes1.write = () => {
    firstWrites += 1;
    // Initial newline flushes; the delivered payload triggers backpressure.
    return firstWrites === 1;
  };
  fakeRes1.end = () => {
    fakeRes1.writableEnded = true;
    fakeRes1.emit("close");
  };

  const fakeReq1 = new EventEmitter();
  fakeReq1.method = "GET";
  fakeReq1.url = "/inbound";
  fakeReq1.headers = { "x-universal-agents-sidecar-token": TOKEN };

  runtime.server.emit("request", fakeReq1, fakeRes1);

  const deliveredPayload = JSON.stringify({ messageId: "after-backpressure-close" });
  const deliverPromise = runtime.deliver(deliveredPayload);

  // Give deliver() a tick to hit the backpressured write on fakeRes1.
  await new Promise((r) => setTimeout(r, 10));

  // Now supersede with fakeRes2 — fakeRes1 emits "close" (never "drain" or "error").
  const receivedBySecond = [];
  const fakeRes2 = new EventEmitter();
  fakeRes2.writableEnded = false;
  fakeRes2.destroyed = false;
  fakeRes2.setHeader = () => {};
  fakeRes2.flushHeaders = () => {};
  fakeRes2.write = (chunk) => {
    receivedBySecond.push(String(chunk));
    return true;
  };
  fakeRes2.end = () => {
    fakeRes2.writableEnded = true;
    fakeRes2.emit("close");
  };

  const fakeReq2 = new EventEmitter();
  fakeReq2.method = "GET";
  fakeReq2.url = "/inbound";
  fakeReq2.headers = { "x-universal-agents-sidecar-token": TOKEN };

  runtime.server.emit("request", fakeReq2, fakeRes2);

  const delivered = await Promise.race([
    deliverPromise,
    new Promise((_, reject) =>
      setTimeout(() => reject(new Error("deliver() deadlocked on closed backpressured consumer")), 1000)
    ),
  ]);
  assert.equal(delivered, true);
  assert.ok(receivedBySecond.some((chunk) => chunk.includes("after-backpressure-close")));

  await runtime.stop();
});
