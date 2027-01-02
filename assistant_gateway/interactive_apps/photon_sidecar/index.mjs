// Universal Agents — Photon Spectrum sidecar
//
// Spawned by the Python Photon interactive app to bridge BOTH directions
// of messaging to Photon's Spectrum platform via the Spectrum TypeScript SDK
// (the SDK is TypeScript-only, so a Node sidecar is unavoidable — there is no
// Python SDK and no public HTTP message API).
//
// Inbound  (Spectrum -> Universal Agents): the SDK's `app.messages` async
//   iterator is a long-lived provider stream. We serialize each
//   `[space, message]` to a normalized JSON event and stream it to the Python
//   adapter over a
//   loopback `GET /inbound` (NDJSON). We pause pulling from the stream while
//   no consumer is attached so a backlog isn't pulled-and-lost before the
//   gateway connects.
// Outbound (Universal Agents -> Photon): `/send` drives `space.send(...)`;
//   `/typing` sends the documented `typing("start" | "stop")` content builder.
//
// Protocol (all requests require `X-Universal-Agents-Sidecar-Token: ${TOKEN}`):
//   - GET  /inbound    -> 200 NDJSON stream; one JSON event per line, blank
//                         lines are heartbeats. One consumer at a time.
//   - POST /healthz     -> {"ok": true}
//   - POST /send        -> {"ok": true, "messageId": "..."}
//       body: {"spaceId": "...", "text": "...",
//              "format": "text" | "markdown" (default "text")}
//   - POST /send-attachment -> {"ok": true, "messageId": "..."}
//       body: {"spaceId": "...", "path": "...", "name": "..." | null,
//              "mimeType": "..." | null, "caption": "..." | null,
//              "kind": "attachment" | "voice"}
//   - POST /react       -> {"ok": true, "reactionId": "..." | null}
//       body: {"spaceId": "...", "messageId": "<target msg id>",
//              "emoji": "👀"}
//   - POST /unreact     -> {"ok": true} | 400 soft failure
//       body: {"spaceId": "...", "messageId": "<target msg id>",
//              "reactionId": "..." | null (restart-recovery fallback)}
//   - POST /typing      -> {"ok": true}
//       body: {"spaceId": "...", "state": "start" | "stop"}
//   - POST /shutdown    -> {"ok": true}; then process exits
//
// On SIGINT/SIGTERM the sidecar calls `app.stop()` (3s graceful) before
// exiting. Logs go to stderr; Python supervises restart.
//
// Requires the exactly pinned @spectrum-ts/core and @spectrum-ts/imessage
// packages in package.json. The sidecar runs on the repository's Node 24
// runtime.
//
// Env vars (required):
//   PHOTON_PROJECT_ID      (== the project's spectrumProjectId)
//   PHOTON_PROJECT_SECRET
//   PHOTON_SIDECAR_PORT
//   PHOTON_SIDECAR_TOKEN
// Optional:
//   PHOTON_SIDECAR_BIND    (default 127.0.0.1; loopback only)
//   PHOTON_SIDECAR_WATCH_STDIN  "1" = exit when stdin hits EOF (set by the
//                          adapter, which holds our stdin pipe — parent-death
//                          detection so a dead gateway can't orphan us)
//   PHOTON_TELEMETRY       enable Spectrum SDK telemetry ("true"/"1"/"on"/"yes";
//                          default off)

import { isSupportedNodeVersion } from "./spectrum-runtime.mjs";
import { configureTrustStore } from "./trust-store.mjs";
import {
  createSidecarRuntime,
  parseBindHost,
  parseMaxInlineAttachmentBytes,
  parsePort,
} from "./sidecar-server.mjs";

const projectId = process.env.PHOTON_PROJECT_ID;
const projectSecret = process.env.PHOTON_PROJECT_SECRET;
const sharedToken = process.env.PHOTON_SIDECAR_TOKEN;
const telemetry = /^(1|true|yes|on)$/i.test(
  (process.env.PHOTON_TELEMETRY || "").trim()
);

if (!projectId || !projectSecret || !sharedToken) {
  console.error(
    "photon-sidecar: PHOTON_PROJECT_ID, PHOTON_PROJECT_SECRET and " +
      "PHOTON_SIDECAR_TOKEN must all be set."
  );
  process.exit(2);
}

let bind;
let port;
try {
  bind = parseBindHost(process.env.PHOTON_SIDECAR_BIND);
  port = parsePort(process.env.PHOTON_SIDECAR_PORT);
} catch (error) {
  console.error(`photon-sidecar: invalid listener configuration: ${error.message}`);
  process.exit(2);
}

const maxInlineAttachmentBytes = parseMaxInlineAttachmentBytes(
  process.env.PHOTON_MAX_INLINE_ATTACHMENT_BYTES
);

if (!isSupportedNodeVersion()) {
  console.error(
    `photon-sidecar: Node ${process.versions.node} is unsupported; ` +
      "Photon requires Node.js 24.5 or newer."
  );
  process.exit(3);
}

try {
  const removed = configureTrustStore();
  if (removed) {
    console.error(`photon-sidecar: removed ${removed} distrusted TLS root(s).`);
  }
} catch (error) {
  console.error(`photon-sidecar: could not secure TLS trust store: ${error.message}`);
  process.exit(3);
}

// Lazy-load the Spectrum packages so a missing install fails with a clear
// message instead of a cryptic module-resolution error during import.
let Spectrum,
  imessage,
  attachment,
  voice,
  spectrumText,
  spectrumMarkdown,
  spectrumTyping;
try {
  ({
    Spectrum,
    attachment,
    voice,
    text: spectrumText,
    markdown: spectrumMarkdown,
    typing: spectrumTyping,
  } = await import("@spectrum-ts/core"));
  ({ imessage } = await import("@spectrum-ts/imessage"));
} catch (e) {
  console.error(
    "photon-sidecar: Spectrum packages are not installed. Run `npm install` " +
      "inside assistant_gateway/interactive_apps/photon_sidecar/. Original error: " +
      (e && e.stack ? e.stack : String(e))
  );
  process.exit(3);
}

const app = await Spectrum({
  projectId,
  projectSecret,
  providers: [imessage.config()],
  options: { flattenGroups: true },
  telemetry,
});

let shutdownPromise = null;
const runtime = createSidecarRuntime({
  app,
  imessage,
  attachment,
  voice,
  spectrumText,
  spectrumMarkdown,
  spectrumTyping,
  sharedToken,
  maxInlineAttachmentBytes,
  onShutdownRequest: () => {
    const timer = setTimeout(() => process.kill(process.pid, "SIGTERM"), 50);
    timer.unref?.();
  },
});

function shutdown(signal, exitCodeOnClean = 0) {
  if (shutdownPromise) return shutdownPromise;
  console.error(`photon-sidecar: received ${signal}, stopping...`);
  shutdownPromise = runtime
    .stop()
    .then((clean) => process.exit(clean ? exitCodeOnClean : 1))
    .catch((e) => {
      console.error("photon-sidecar: shutdown failed: " + String(e));
      process.exit(1);
    });
  return shutdownPromise;
}

runtime.startInboundPump();

runtime.server.on("error", (error) => {
  console.error(
    `photon-sidecar: HTTP server error on ${bind}:${port}: ${error.message}`
  );
  shutdown("server error", 1);
});

runtime.server.listen(port, bind, () => {
  console.error(`photon-sidecar: listening on ${bind}:${port}`);
});

process.on("SIGINT", () => shutdown("SIGINT"));
process.on("SIGTERM", () => shutdown("SIGTERM"));

// Lifetime binding to the parent. The adapter spawns us with stdin as a pipe
// it holds open; EOF means the gateway process is gone — including hard
// deaths (crash, SIGKILL) where no signal and no /shutdown ever reaches us.
// Without this, an orphaned sidecar squats the port and keeps consuming the
// inbound Spectrum stream, and every replacement spawn dies on EADDRINUSE.
// Opt-in via env so manual `node index.mjs` runs aren't affected.
if (process.env.PHOTON_SIDECAR_WATCH_STDIN === "1") {
  process.stdin.resume();
  process.stdin.on("end", () => shutdown("stdin EOF (parent exited)"));
  process.stdin.on("error", () => shutdown("stdin error (parent exited)"));
}

// Don't let a stray promise rejection take the process down silently — handlers
// catch their own errors, so log and keep serving (Python supervises restart on
// a real fatal exit).
process.on("unhandledRejection", (reason) => {
  console.error(
    "photon-sidecar: unhandledRejection: " +
      (reason instanceof Error && reason.stack ? reason.stack : String(reason))
  );
});
