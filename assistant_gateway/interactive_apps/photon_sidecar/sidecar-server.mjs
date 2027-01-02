// Core HTTP control server, inbound pump, and payload normalization for the
// Photon Spectrum sidecar. Kept dependency-injected so it can be unit-tested
// directly with `node --test` without requiring the optional Spectrum SDK.

import http from "node:http";
import crypto from "node:crypto";
import net from "node:net";
import path from "node:path";
import { lstat } from "node:fs/promises";
import { normalizeSpace } from "./inbound-space.mjs";

export const DEFAULT_SIDECAR_PORT = 8789;
export const DEFAULT_SIDECAR_BIND = "127.0.0.1";
export const DEFAULT_MAX_INLINE_ATTACHMENT_BYTES = 20 * 1024 * 1024;
export const DEFAULT_MAX_BODY_BYTES = 2 * 1024 * 1024;
export const DEFAULT_HEARTBEAT_INTERVAL_MS = 25000;
export const MAX_CONTENT_DEPTH = 8;

const DM_CHAT_GUID_RE = /^any;-;(\+\d{6,})$/;
const E164_RE = /^\+\d{6,}$/;
const MAX_KNOWN_SPACES = 2048;
const MAX_KNOWN_MESSAGES = 1024;
const MAX_REACTION_HANDLES = 512;

export class HttpError extends Error {
  constructor(statusCode, message) {
    super(message);
    this.statusCode = statusCode;
  }
}

export function parseBindHost(rawBind = DEFAULT_SIDECAR_BIND) {
  const trimmed = String(rawBind ?? "").trim();
  const value = trimmed || DEFAULT_SIDECAR_BIND;
  const unwrapped =
    value.startsWith("[") && value.endsWith("]") ? value.slice(1, -1) : value;
  const lower = unwrapped.toLowerCase();
  if (lower === "localhost" || lower === "::1") {
    return lower;
  }
  if (net.isIPv4(unwrapped) && unwrapped.startsWith("127.")) {
    return unwrapped;
  }
  throw new Error(
    `PHOTON_SIDECAR_BIND must be a loopback address (127.0.0.1, ::1, or localhost); got ${JSON.stringify(value)}`
  );
}

export function parsePort(rawPort = String(DEFAULT_SIDECAR_PORT)) {
  const trimmed = String(rawPort ?? "").trim();
  const value = trimmed || String(DEFAULT_SIDECAR_PORT);
  if (!/^\d+$/.test(value)) {
    throw new Error(
      `PHOTON_SIDECAR_PORT must be an integer between 1 and 65535; got ${JSON.stringify(value)}`
    );
  }
  const parsed = Number(value);
  if (!Number.isSafeInteger(parsed) || parsed < 1 || parsed > 65535) {
    throw new Error(
      `PHOTON_SIDECAR_PORT must be an integer between 1 and 65535; got ${JSON.stringify(value)}`
    );
  }
  return parsed;
}

export function parseMaxInlineAttachmentBytes(rawValue) {
  if (rawValue === undefined || rawValue === null || String(rawValue).trim() === "") {
    return DEFAULT_MAX_INLINE_ATTACHMENT_BYTES;
  }
  const parsed = Number(rawValue);
  if (!Number.isFinite(parsed) || parsed <= 0) {
    return DEFAULT_MAX_INLINE_ATTACHMENT_BYTES;
  }
  return Math.floor(parsed);
}

function lruSet(map, key, value, cap) {
  if (map.has(key)) map.delete(key);
  map.set(key, value);
  if (map.size > cap) {
    const oldest = map.keys().next().value;
    if (oldest !== undefined) map.delete(oldest);
  }
}

function nonEmptyString(value) {
  return typeof value === "string" && value.trim().length > 0;
}

function phoneTargetFromSpaceId(spaceId) {
  if (typeof spaceId !== "string") return null;
  if (E164_RE.test(spaceId)) return spaceId;
  const dmGuid = spaceId.match(DM_CHAT_GUID_RE);
  return dmGuid ? dmGuid[1] : null;
}

function toBuffer(raw) {
  if (Buffer.isBuffer(raw)) return raw;
  if (ArrayBuffer.isView(raw)) {
    return Buffer.from(raw.buffer, raw.byteOffset, raw.byteLength);
  }
  if (raw instanceof ArrayBuffer) {
    return Buffer.from(raw);
  }
  return null;
}

export async function readJsonObjectBody(req, maxBodyBytes = DEFAULT_MAX_BODY_BYTES) {
  const chunks = [];
  let size = 0;
  for await (const chunk of req) {
    size += chunk.length;
    if (size > maxBodyBytes) {
      throw new HttpError(413, "request body too large");
    }
    chunks.push(chunk);
  }
  const raw = Buffer.concat(chunks).toString("utf-8");
  if (!raw) return {};
  let parsed;
  try {
    parsed = JSON.parse(raw);
  } catch {
    throw new HttpError(400, "invalid JSON body");
  }
  if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
    throw new HttpError(400, "JSON body must be an object");
  }
  return parsed;
}

function sendJson(res, statusCode, payload, { close = false, onFinished } = {}) {
  if (res.writableEnded || res.destroyed) return;
  res.statusCode = statusCode;
  res.setHeader("Content-Type", "application/json");
  if (close) {
    res.setHeader("Connection", "close");
  }
  res.end(JSON.stringify(payload), onFinished);
}

export function createSidecarRuntime({
  app,
  imessage,
  attachment,
  voice,
  spectrumText,
  spectrumMarkdown,
  spectrumTyping,
  sharedToken,
  maxInlineAttachmentBytes = DEFAULT_MAX_INLINE_ATTACHMENT_BYTES,
  maxBodyBytes = DEFAULT_MAX_BODY_BYTES,
  heartbeatIntervalMs = DEFAULT_HEARTBEAT_INTERVAL_MS,
  onShutdownRequest = null,
  logger = console,
}) {
  const logError = (...args) => logger.error(...args);
  const tokenBuf = Buffer.from(sharedToken);

  function tokenOk(header) {
    if (typeof header !== "string") return false;
    const h = Buffer.from(header);
    return h.length === tokenBuf.length && crypto.timingSafeEqual(h, tokenBuf);
  }

  let consumerRes = null;
  let consumerCleanup = null;
  let consumerWaiters = [];
  const activeDrainAborters = new Set();
  let stopping = false;
  let inboundBackoffTimer = null;
  let inboundBackoffResolve = null;

  const knownSpaces = new Map();
  const knownMessages = new Map();
  const reactionHandles = new Map();

  function rememberKnownSpace(id, space) {
    if (!id || typeof id !== "string" || !space) return;
    lruSet(knownSpaces, id, space, MAX_KNOWN_SPACES);
  }

  function rememberKnownMessage(message) {
    const id = message?.id;
    if (!id || typeof id !== "string") return;
    lruSet(knownMessages, id, message, MAX_KNOWN_MESSAGES);
  }

  function rememberInboundSpace(space, message) {
    const msgSpace = message?.space || {};
    const ids = [space?.id, msgSpace.id];
    for (const id of ids) {
      rememberKnownSpace(id, space);
      const phone = phoneTargetFromSpaceId(id);
      if (phone) rememberKnownSpace(phone, space);
    }
  }

  function wakeConsumerWaiters() {
    const waiters = consumerWaiters;
    consumerWaiters = [];
    for (const resolve of waiters) resolve();
  }

  function waitForConsumer() {
    if (stopping || consumerRes) return Promise.resolve();
    return new Promise((resolve) => consumerWaiters.push(resolve));
  }

  function clearConsumer(res) {
    if (consumerRes === res) {
      consumerRes = null;
      consumerCleanup = null;
    }
  }

  function endActiveConsumer() {
    const oldRes = consumerRes;
    const oldCleanup = consumerCleanup;
    consumerRes = null;
    consumerCleanup = null;
    if (oldCleanup) {
      try {
        oldCleanup();
      } catch {
        /* ignore */
      }
    }
    if (oldRes && !oldRes.writableEnded && !oldRes.destroyed) {
      try {
        oldRes.end();
      } catch {
        /* ignore */
      }
    }
  }

  function setConsumer(res, cleanup) {
    consumerRes = res;
    consumerCleanup = cleanup;
    wakeConsumerWaiters();
  }

  // Wait for `drain` on a backpressured consumer, aborting cleanly if the
  // consumer disconnects/errors or shutdown begins so deliver() never hangs.
  function waitForDrainOrClose(res) {
    if (stopping) return Promise.resolve("stopping");
    if (res.destroyed || res.writableEnded) return Promise.resolve("closed");
    return new Promise((resolve) => {
      let settled = false;
      const finish = (outcome) => {
        if (settled) return;
        settled = true;
        res.off("drain", onDrain);
        res.off("close", onClosed);
        res.off("error", onClosed);
        activeDrainAborters.delete(onStop);
        resolve(outcome);
      };
      const onDrain = () => finish("drained");
      const onClosed = () => finish("closed");
      const onStop = () => finish("stopping");
      res.on("drain", onDrain);
      res.on("close", onClosed);
      res.on("error", onClosed);
      activeDrainAborters.add(onStop);
    });
  }

  // Write one NDJSON line to the active consumer. Blocks until a consumer is
  // connected; if the write fails or the consumer vanishes while backpressured,
  // we wait for a new consumer and retry, so a message is never silently dropped
  // and deliver() never deadlocks.
  async function deliver(line) {
    while (!stopping) {
      await waitForConsumer();
      if (stopping) return false;
      const res = consumerRes;
      if (!res || res.destroyed || res.writableEnded) {
        if (res) clearConsumer(res);
        continue;
      }
      try {
        const flushed = res.write(line + "\n");
        if (flushed) return true;
        const outcome = await waitForDrainOrClose(res);
        if (outcome === "drained") return true;
        if (outcome === "stopping") return false;
        clearConsumer(res);
      } catch {
        clearConsumer(res);
      }
    }
    return false;
  }

  async function normalizeBinaryContent(content, budget) {
    const meta = {
      type: content.type,
      id: content.id ?? null,
      name: content.name ?? null,
      mimeType: content.mimeType ?? null,
      size: typeof content.size === "number" ? content.size : null,
    };
    if (content.type === "voice" && typeof content.duration === "number") {
      meta.duration = content.duration;
    }

    const label = `${content.type} ${meta.name ?? meta.id ?? "(unnamed)"}`;
    if (meta.size !== null && meta.size > budget.remaining) {
      logError(
        `photon-sidecar: ${label} (${meta.size} bytes) ` +
          `exceeds remaining inline cap ${budget.remaining}; forwarding metadata only`
      );
      return meta;
    }
    if (typeof content.read === "function") {
      try {
        const raw = await content.read();
        const bytes = toBuffer(raw);
        if (!bytes) {
          logError(
            `photon-sidecar: ${label} read() did not return binary bytes; forwarding metadata only`
          );
          return meta;
        }
        if (bytes.byteLength > budget.remaining) {
          logError(
            `photon-sidecar: ${label} (${bytes.byteLength} bytes) ` +
              `exceeds remaining inline cap after read; forwarding metadata only`
          );
          return meta;
        }
        budget.remaining -= bytes.byteLength;
        meta.data = bytes.toString("base64");
        meta.encoding = "base64";
      } catch (e) {
        logError(
          `photon-sidecar: failed to read ${content.type} bytes ` +
            "(forwarding metadata only): " +
            (e && e.stack ? e.stack : String(e))
        );
      }
    }
    return meta;
  }

  async function normalizeContent(
    content,
    budget = { remaining: maxInlineAttachmentBytes },
    depth = 0
  ) {
    if (!content || typeof content !== "object") {
      return { type: "unknown" };
    }
    if (content.type === "text") {
      return { type: "text", text: typeof content.text === "string" ? content.text : "" };
    }
    if (content.type === "attachment" || content.type === "voice") {
      return await normalizeBinaryContent(content, budget);
    }
    if (content.type === "group") {
      if (depth >= MAX_CONTENT_DEPTH) {
        logError(
          `photon-sidecar: inbound group nesting exceeded depth ${MAX_CONTENT_DEPTH}; truncating`
        );
        return { type: "group", items: [] };
      }
      const items = [];
      for (const item of Array.isArray(content.items) ? content.items : []) {
        items.push({
          id: item && typeof item === "object" ? item.id ?? null : null,
          content: await normalizeContent(item?.content, budget, depth + 1),
        });
      }
      return { type: "group", items };
    }
    if (content.type === "reaction") {
      return {
        type: "reaction",
        emoji: typeof content.emoji === "string" ? content.emoji : "",
        targetMessageId: content.target?.id ?? null,
        targetDirection: content.target?.direction ?? null,
      };
    }
    return { type: typeof content.type === "string" && content.type ? content.type : "unknown" };
  }

  async function normalizeEvent(space, message) {
    try {
      if (!message || typeof message !== "object") {
        return null;
      }
      const ts = message.timestamp;
      return {
        messageId: message.id ?? null,
        platform: message.platform || space?.__platform || "imessage",
        space: normalizeSpace(space, message.space),
        sender: { id: message.sender ? message.sender.id : null },
        content: await normalizeContent(message.content, {
          remaining: maxInlineAttachmentBytes,
        }),
        timestamp:
          ts instanceof Date ? ts.toISOString() : ts ? String(ts) : null,
      };
    } catch (e) {
      logError(
        "photon-sidecar: failed to normalize inbound message: " + String(e)
      );
      return null;
    }
  }

  function logInboundMetadata(space, message, event, skippedReason = null) {
    const msgSpace = message?.space || {};
    const eventSpace = event?.space || {};
    const content = event?.content || message?.content || {};
    const rendered = {
      messageId: message?.id ?? event?.messageId ?? null,
      direction: message?.direction ?? null,
      spaceId: space?.id ?? msgSpace.id ?? eventSpace.id ?? null,
      spaceType: space?.type ?? msgSpace.type ?? eventSpace.type ?? null,
      messageSpaceId: msgSpace.id ?? null,
      senderId: message?.sender?.id ?? event?.sender?.id ?? null,
      contentType: content?.type ?? null,
    };
    if (skippedReason) {
      rendered.skippedReason = skippedReason;
    }
    logError(`photon-sidecar: inbound metadata ${JSON.stringify(rendered)}`);
  }

  function sleepBackoff(ms) {
    if (stopping) return Promise.resolve();
    return new Promise((resolve) => {
      inboundBackoffResolve = resolve;
      inboundBackoffTimer = setTimeout(() => {
        inboundBackoffTimer = null;
        inboundBackoffResolve = null;
        resolve();
      }, ms);
      inboundBackoffTimer.unref?.();
    });
  }

  function startInboundPump() {
    return (async () => {
      let backoff = 1000;
      while (!stopping) {
        try {
          for await (const [space, message] of app.messages) {
            if (stopping) break;
            backoff = 1000;
            if (message && message.direction && message.direction !== "inbound") {
              logInboundMetadata(space, message, null, "non-inbound-direction");
              continue;
            }
            rememberInboundSpace(space, message);
            rememberKnownMessage(message);
            const event = await normalizeEvent(space, message);
            if (!event) continue;
            logInboundMetadata(space, message, event);
            await deliver(JSON.stringify(event));
          }
          if (!stopping) {
            logError("photon-sidecar: inbound stream ended — re-subscribing");
          }
        } catch (e) {
          if (!stopping) {
            logError(
              "photon-sidecar: inbound stream errored — restarting: " +
                (e && e.message ? e.message : String(e))
            );
          }
        }
        if (stopping) break;
        await sleepBackoff(backoff + Math.random() * backoff * 0.2);
        backoff = Math.min(backoff * 2, 30000);
      }
    })();
  }

  function handleInbound(req, res) {
    if (stopping) {
      return sendJson(res, 503, { ok: false, error: "sidecar is stopping" }, { close: true });
    }
    req.setTimeout?.(0);
    res.setTimeout?.(0);
    res.statusCode = 200;
    res.setHeader("Content-Type", "application/x-ndjson");
    res.setHeader("Cache-Control", "no-store");
    res.setHeader("Connection", "keep-alive");

    // One consumer at a time — clean up and close any superseded stream first.
    if (consumerRes && consumerRes !== res) {
      endActiveConsumer();
    }

    let cleaned = false;
    const heartbeat = setInterval(() => {
      if (cleaned || stopping || res.writableEnded || res.destroyed) {
        cleanup();
        return;
      }
      try {
        res.write("\n");
      } catch {
        cleanup();
      }
    }, heartbeatIntervalMs);
    heartbeat.unref?.();

    const cleanup = () => {
      if (cleaned) return;
      cleaned = true;
      clearInterval(heartbeat);
      clearConsumer(res);
    };

    setConsumer(res, cleanup);
    if (typeof res.flushHeaders === "function") {
      res.flushHeaders();
    }
    res.write("\n");

    req.on("close", cleanup);
    req.on("aborted", cleanup);
    res.on("close", cleanup);
    res.on("error", cleanup);
  }

  async function resolveSpace(spaceId) {
    const cached = knownSpaces.get(spaceId);
    if (cached) return cached;

    const im = imessage(app);
    const phoneTarget = phoneTargetFromSpaceId(spaceId);
    let space = null;

    if (phoneTarget) {
      try {
        space = await im.space.create(phoneTarget);
      } catch (e) {
        logError(
          "photon-sidecar: phone->DM space.create failed: " +
            (e && e.stack ? e.stack : String(e))
        );
      }
    }
    if (!space) {
      try {
        space = await im.space.get(spaceId);
      } catch (e) {
        logError(
          "photon-sidecar: space.get failed: " +
            (e && e.stack ? e.stack : String(e))
        );
      }
    }
    if (!space) throw new Error(`unable to resolve space id ${spaceId}`);

    rememberKnownSpace(spaceId, space);
    if (phoneTarget) rememberKnownSpace(phoneTarget, space);
    rememberKnownSpace(space?.id, space);
    return space;
  }

  function unauthorized(res) {
    sendJson(res, 401, { ok: false, error: "unauthorized" });
  }

  function badRequest(res, msg) {
    sendJson(res, 400, { ok: false, error: msg });
  }

  function serverError(res) {
    sendJson(res, 500, { ok: false, error: "internal sidecar error" });
  }

  function ok(res, data) {
    sendJson(res, 200, { ok: true, ...data });
  }

  async function handleRequest(req, res) {
    if (!tokenOk(req.headers["x-universal-agents-sidecar-token"])) {
      return unauthorized(res);
    }
    if (req.method === "GET" && req.url === "/inbound") {
      return handleInbound(req, res);
    }
    if (req.method !== "POST") {
      if (!res.writableEnded && !res.destroyed) {
        res.statusCode = 405;
        res.end();
      }
      return;
    }
    if (req.url === "/healthz") {
      return ok(res, {});
    }
    if (req.url === "/shutdown") {
      sendJson(res, 200, { ok: true }, { close: true });
      if (typeof onShutdownRequest === "function") {
        onShutdownRequest();
      }
      return;
    }
    const body = await readJsonObjectBody(req, maxBodyBytes);
    if (req.url === "/send") {
      const { spaceId, text, format = "text" } = body;
      if (!nonEmptyString(spaceId) || typeof text !== "string") {
        return badRequest(res, "spaceId and text are required");
      }
      if (format !== "text" && format !== "markdown") {
        return badRequest(res, "format must be text or markdown");
      }
      const space = await resolveSpace(spaceId);
      const builder =
        format === "markdown" ? spectrumMarkdown(text) : spectrumText(text);
      const result = await space.send(builder);
      return ok(res, { messageId: result?.id || null });
    }
    if (req.url === "/send-attachment") {
      const { spaceId, path: filePath, name, mimeType, caption, kind } = body;
      if (!nonEmptyString(spaceId) || !nonEmptyString(filePath)) {
        return badRequest(res, "spaceId and path are required");
      }
      if (filePath.includes("\0") || !path.isAbsolute(filePath)) {
        return badRequest(res, "path must be an absolute file path");
      }
      if (
        kind !== undefined &&
        kind !== null &&
        kind !== "attachment" &&
        kind !== "voice"
      ) {
        return badRequest(res, "kind must be attachment or voice");
      }
      if (name !== undefined && name !== null && typeof name !== "string") {
        return badRequest(res, "name must be a string");
      }
      if (mimeType !== undefined && mimeType !== null && typeof mimeType !== "string") {
        return badRequest(res, "mimeType must be a string");
      }
      if (caption !== undefined && caption !== null && typeof caption !== "string") {
        return badRequest(res, "caption must be a string");
      }
      let fileInfo;
      try {
        fileInfo = await lstat(filePath);
      } catch {
        return badRequest(res, "attachment file not found");
      }
      if (fileInfo.isSymbolicLink() || !fileInfo.isFile()) {
        return badRequest(res, "attachment path must be a regular file");
      }
      const space = await resolveSpace(spaceId);

      const opts = {};
      if (name) opts.name = name;
      if (mimeType) opts.mimeType = mimeType;
      const builder =
        kind === "voice"
          ? voice(filePath, Object.keys(opts).length ? opts : undefined)
          : attachment(filePath, Object.keys(opts).length ? opts : undefined);

      const result = await space.send(builder);

      if (caption) {
        try {
          await space.send(spectrumText(caption));
        } catch (e) {
          logError(
            "photon-sidecar: attachment sent but caption failed: " +
              (e && e.stack ? e.stack : String(e))
          );
        }
      }
      return ok(res, { messageId: result?.id || null });
    }
    if (req.url === "/react") {
      const { spaceId, messageId, emoji } = body;
      if (
        !nonEmptyString(spaceId) ||
        !nonEmptyString(messageId) ||
        !nonEmptyString(emoji)
      ) {
        return badRequest(res, "spaceId, messageId and emoji are required");
      }
      const space = await resolveSpace(spaceId);
      const target =
        knownMessages.get(messageId) ?? (await space.getMessage(messageId));
      if (!target) {
        return badRequest(res, "message not found");
      }
      const handle = await target.react(emoji);
      if (!handle) {
        return badRequest(res, "reactions not supported on this platform");
      }
      lruSet(
        reactionHandles,
        `${spaceId}\u0000${messageId}`,
        { emoji, handle },
        MAX_REACTION_HANDLES
      );
      return ok(res, { reactionId: handle.id ?? null });
    }
    if (req.url === "/unreact") {
      const { spaceId, messageId, reactionId } = body;
      if (!nonEmptyString(spaceId) || !nonEmptyString(messageId)) {
        return badRequest(res, "spaceId and messageId are required");
      }
      if (
        reactionId !== undefined &&
        reactionId !== null &&
        !nonEmptyString(reactionId)
      ) {
        return badRequest(res, "reactionId must be a non-empty string");
      }
      const key = `${spaceId}\u0000${messageId}`;
      const slot = reactionHandles.get(key);
      if (slot) {
        await slot.handle.unsend();
        reactionHandles.delete(key);
        return ok(res, {});
      }
      if (reactionId) {
        try {
          const space = await resolveSpace(spaceId);
          const msg = await space.getMessage(reactionId);
          if (msg) {
            await space.unsend(msg);
            return ok(res, {});
          }
        } catch (e) {
          logError(
            "photon-sidecar: best-effort unreact failed: " +
              (e && e.message ? e.message : String(e))
          );
        }
        return badRequest(res, "reaction not removable");
      }
      return badRequest(res, "no tracked reaction for message");
    }
    if (req.url === "/typing") {
      const { spaceId, state = "start" } = body;
      if (!nonEmptyString(spaceId)) return badRequest(res, "spaceId is required");
      if (state !== "start" && state !== "stop") {
        return badRequest(res, "state must be start or stop");
      }
      const space = await resolveSpace(spaceId);
      await space.send(spectrumTyping(state));
      return ok(res, {});
    }
    return sendJson(res, 404, { ok: false, error: "not found" });
  }

  const server = http.createServer((req, res) => {
    handleRequest(req, res).catch((e) => {
      if (e instanceof HttpError) {
        const shouldClose = e.statusCode === 413;
        sendJson(
          res,
          e.statusCode,
          { ok: false, error: e.message },
          {
            close: shouldClose,
            onFinished: shouldClose ? () => req.destroy() : undefined,
          }
        );
        return;
      }
      logError(
        "photon-sidecar: handler error: " +
          (e && e.stack ? e.stack : String(e))
      );
      serverError(res);
    });
  });

  async function stop({ appStopTimeoutMs = 3000, closeTimeoutMs = 500 } = {}) {
    if (stopping) return;
    stopping = true;
    if (inboundBackoffTimer) {
      clearTimeout(inboundBackoffTimer);
      inboundBackoffTimer = null;
    }
    if (inboundBackoffResolve) {
      const resolve = inboundBackoffResolve;
      inboundBackoffResolve = null;
      resolve();
    }
    wakeConsumerWaiters();
    for (const abort of Array.from(activeDrainAborters)) {
      abort();
    }
    endActiveConsumer();

    let appTimer = null;
    try {
      await Promise.race([
        Promise.resolve(app?.stop?.()),
        new Promise((resolve) => {
          appTimer = setTimeout(resolve, appStopTimeoutMs);
          appTimer.unref?.();
        }),
      ]);
    } catch (e) {
      logError("photon-sidecar: app.stop() failed: " + String(e));
    } finally {
      if (appTimer) clearTimeout(appTimer);
    }

    if (!server.listening) return true;
    return await new Promise((resolve) => {
      let finished = false;
      const done = (clean) => {
        if (finished) return;
        finished = true;
        clearTimeout(forceCloseTimer);
        resolve(clean);
      };
      const forceCloseTimer = setTimeout(() => {
        server.closeAllConnections?.();
        done(false);
      }, closeTimeoutMs);
      forceCloseTimer.unref?.();
      server.closeIdleConnections?.();
      server.close(() => done(true));
    });
  }

  return {
    server,
    startInboundPump,
    deliver,
    normalizeContent,
    normalizeEvent,
    resolveSpace,
    stop,
  };
}
