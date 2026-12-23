// Run production send handling with controlled HTTP outcomes, including lost replies.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const { test } = require("node:test");
require("../assistant_gateway/onboarding_web/assets/chat_delivery.js");

const source = fs.readFileSync(path.join(__dirname,
  "../assistant_gateway/onboarding_web/assets/chat.js"), "utf8");

const { createThreadReferenceState } = require("../assistant_gateway/onboarding_web/assets/chat_thread_references.mjs");

function harness({ active = null } = {}) {
  const original = { id: "original", sessionKey: "original", conversationId: "conv_original", messages: [], title: "Earlier request", pendingDeliveries: new Map() };
  const destination = { id: "destination", sessionKey: "destination", conversationId: "conversation", messages: [], title: "New Chat", pendingDeliveries: new Map() };
  const refAThread = { id: "ref_a", sessionKey: "ref_a", conversationId: "conv_ref_a", messages: [], title: "Ref A", pendingDeliveries: new Map() };
  let activeSelection = active === "destination" ? destination : original;
  const requests = [], renders = [], refStatuses = [];
  let refRenders = 0;
  const failures = () => Array.from(destination.pendingDeliveries.values()).filter(delivery => delivery.error);
  let nextId = 0;
  const threadReferenceState = createThreadReferenceState();
  const sandbox = {
    NEW_CHAT_TITLE: "New Chat", Date,
    sharedState: { authSessionActive: true, authSessionGeneration: 1, activeThreadId: activeSelection.id, archivedPreviewThread: null, threads: [original, destination, refAThread] },
    shellState: {
      operationalIds: { newId: () => `request_${++nextId}` },
      deliveryTracker: { watch() {}, acknowledge() {} },
      SYSTEM_ERROR_SOURCE: {},
      threadReferenceState,
      threadPickerOpen: false,
    },
    window: { UAChatDelivery: globalThis.UAChatDelivery, URL: { revokeObjectURL() {} } },
    activeThread: () => sandbox.sharedState.threads.find(t => t.id === sandbox.sharedState.activeThreadId) || activeSelection,
    activeConversationIdForReferences: () => {
      const cur = sandbox.activeThread();
      return cur && cur.conversationId ? cur.conversationId : "";
    },
    isReadOnlyThread: thread => Boolean(thread && (thread.savedKnowledgePage || thread.archivedReadOnly)),
    clearSessionLinkFromLocation() {},
    enforceThreadMemoryBudget() {},
    touchAndEvictHydratedThreads() {},
    closeThreadReferencePicker() {},
    isReadingThread: thread => thread === sandbox.activeThread(),
    normalizeThreadTitle: text => text,
    setThreadUnread() {}, clearSystemError() {}, saveThreads() {}, renderThreads() {},
    setThreadReferenceStatus(msg) { refStatuses.push(String(msg || "")); },
    renderPendingThreadReferences() { refRenders += 1; },
    refreshThreadReferencePicker() {},
    optimisticMessage: (clientRequestId, content, attachments) => ({ messageId: `optimistic:${clientRequestId}`, optimistic: true, clientRequestId, content, attachments }),
    pendingReplyCount: () => 0, startTerminalReplyWait() {}, finishTerminalReplyWait() {}, setThreadPending() {},
    sendStartsRequest: () => true,
    renderMessages: options => renders.push(options),
    buildChatRequestBody: (content, thread, attachments, id, threadReferences) => ({
      body: { content, thread, attachments, id, threadReferences: threadReferences || [] },
    }),
    liveEvents: { start() {} }, attention: { receive: () => false },
    authentication: { handleUnauthorizedResponse() { throw new Error("Must not sign out a later session"); } },
    normalizeMessageLevel: value => value || "normal",
    requestClient: { fetch(url, options) {
      let resolve, reject;
      const promise = new Promise((yes, no) => { resolve = yes; reject = no; });
      requests.push({ ...options.body, resolve, reject });
      return promise;
    } },
  };
  vm.createContext(sandbox);
  for (const name of [
    "normalizeMessageList",
    "mergeTranscriptMessages",
    "releaseMessageAttachmentPreviews",
    "clearThreadOptimisticDeliveries",
    "stripThreadReferenceFromFailedDeliveries",
    "removeThreadReference",
    "switchActiveThread",
  ]) {
    const start = source.indexOf(`function ${name}(`);
    const end = source.indexOf("\nfunction ", start + 1);
    vm.runInContext(source.slice(start, end), sandbox);
  }
  const start = source.indexOf("function sendMessage(");
  const end = source.indexOf('\nlifecycle.listen(sharedState.authReveal', start);
  vm.runInContext(source.slice(start, end), sandbox);
  const settle = () => new Promise(resolve => setImmediate(resolve));
  const succeed = request => request.resolve({ ok: true, json: async () => ({ messages: [
    { message_id: `accepted:${request.id}`, client_request_id: request.id, session_sequence: 1, role: "user", content: request.content },
    { message_id: `reply:${request.id}`, session_sequence: 2, role: "assistant", content: "Completed in the separate chat" },
  ] }) });
  return {
    sandbox, requests, failures, renders, refStatuses,
    refRenders: () => refRenders, threadReferenceState,
    original, destination, refAThread, settle, succeed,
    setActive(thread) {
      activeSelection = thread;
      sandbox.sharedState.activeThreadId = thread.id;
    },
  };
}

test("Retry reuses the request, files and destination and does not add another optimistic row", async () => {
  const h = harness();
  const attachments = [{ file: new Blob(["notes"]), filename: "notes.txt" }];
  h.sandbox.sendMessage("New work", { thread: h.destination, attachments });
  assert.equal(h.original.messages.length, 0);
  assert.equal(h.destination.messages.length, 1);
  assert.equal(h.renders.length, 0, "a background send must not scroll the selected chat");
  h.requests[0].reject(new Error("Lost HTTP reply"));
  await h.settle();
  const failed = h.failures()[0];
  failed.retry();
  failed.retry();
  assert.equal(h.requests.length, 2, "double-click Retry sends once");
  assert.equal(h.requests[1].id, h.requests[0].id);
  assert.equal(h.requests[1].thread, h.destination);
  assert.equal(h.requests[1].attachments, attachments);
  assert.equal(h.destination.messages.length, 1);
  h.succeed(h.requests[1]);
  await h.settle();
  assert.equal(h.original.messages.length, 0);
  assert.equal(h.destination.messages.at(-1).content, "Completed in the separate chat");
  assert.equal(h.destination.pendingDeliveries.size, 0);
});

test("a lost reply arriving after another sign-in cannot modify the new person's chat", async () => {
  const h = harness();
  h.sandbox.sendMessage("New work", { thread: h.destination });
  h.sandbox.sharedState.authSessionGeneration++;
  h.succeed(h.requests[0]);
  await h.settle();
  assert.equal(h.destination.messages.length, 1);
  assert.equal(h.failures().length, 0);
});

test("a Retry from an earlier sign-in cannot submit work as the new person", async () => {
  const h = harness();
  h.sandbox.sendMessage("New work", { thread: h.destination });
  h.requests[0].reject(new Error("Connection lost"));
  await h.settle();
  h.sandbox.sharedState.authSessionGeneration++;
  h.failures()[0].retry();
  assert.equal(h.requests.length, 1);
});

test("an old unauthorized HTTP reply cannot sign out a later session", async () => {
  const h = harness();
  h.sandbox.sendMessage("New work", { thread: h.destination });
  h.sandbox.sharedState.authSessionGeneration++;
  let parsed = false;
  h.requests[0].resolve({ ok: false, status: 401, json: async () => { parsed = true; return {}; } });
  await h.settle();
  assert.equal(parsed, false);
  assert.equal(h.failures().length, 0);
});

test("signing in while an unauthorized response body loads still discards the old reply", async () => {
  const h = harness();
  let resolveBody, bodyStarted, unauthorized = 0;
  const started = new Promise(resolve => { bodyStarted = resolve; });
  const body = new Promise(resolve => { resolveBody = resolve; });
  h.sandbox.authentication.handleUnauthorizedResponse = () => { unauthorized++; };
  h.sandbox.sendMessage("New work", { thread: h.destination });
  h.requests[0].resolve({ ok: false, status: 401, json: () => { bodyStarted(); return body; } });
  await started;
  h.sandbox.sharedState.authSessionGeneration++;
  resolveBody({});
  await h.settle();
  assert.equal(unauthorized, 0);
  assert.equal(h.failures().length, 0);
});

test("later sends and live acknowledgements preserve each failed request's files and Retry", async () => {
  const h = harness();
  const attachments = [{ file: new Blob(["notes"]), filename: "notes.txt" }];
  h.sandbox.sendMessage("First work", { thread: h.destination, attachments });
  h.requests[0].reject(new Error("Connection lost"));
  await h.settle();
  const first = h.failures()[0];
  h.sandbox.sendMessage("Later work", { thread: h.destination });
  h.succeed(h.requests[1]);
  await h.settle();
  assert.deepEqual(h.failures(), [first]);
  h.sandbox.sendMessage("Other failed work", { thread: h.destination });
  h.requests[2].reject(new Error("Offline"));
  await h.settle();
  assert.equal(h.failures().length, 2);
  first.retry();
  assert.equal(h.requests[3].id, h.requests[0].id);
  assert.equal(h.requests[3].attachments, attachments);
  assert.equal(h.requests[3].content, "First work");
  h.succeed(h.requests[3]);
  await h.settle();
  assert.equal(h.failures().length, 1);
  assert.equal(h.failures()[0].clientRequestId, h.requests[2].id);
});

test("live acceptance removes only its Retry and a late HTTP failure cannot restore it", async () => {
  const h = harness();
  h.sandbox.sendMessage("Accepted live", { thread: h.destination });
  h.sandbox.mergeTranscriptMessages(h.destination, [{
    message_id: "accepted-live", client_request_id: h.requests[0].id,
    session_sequence: 1, role: "user", content: "Accepted live",
  }]);
  h.requests[0].reject(new Error("Lost HTTP reply"));
  await h.settle();
  assert.equal(h.failures().length, 0);
  assert.equal(h.destination.pendingDeliveries.size, 0);
});

test("archive or sign-out cleanup drops retained files and disables stale Retry callbacks", async () => {
  const h = harness();
  h.sandbox.sendMessage("Unsent work", { thread: h.destination });
  h.requests[0].reject(new Error("Offline"));
  await h.settle();
  const retry = h.failures()[0].retry;
  h.sandbox.clearThreadOptimisticDeliveries(h.destination);
  assert.equal(h.destination.pendingDeliveries.size, 0);
  retry();
  assert.equal(h.requests.length, 1);
});

test("failed send with two references restores chips, removing one chip updates Retry to send only the other, and Retry clears failure status", async () => {
  const h = harness({ active: "destination" });
  const refA = { conversationId: "conv_ref_a", title: "Ref A" };
  const refB = { conversationId: "conv_ref_b", title: "Ref B" };
  h.sandbox.sendMessage("Compare both", { thread: h.destination, threadReferences: [refA, refB] });
  assert.deepEqual(h.requests[0].threadReferences.map(r => r.conversationId), ["conv_ref_a", "conv_ref_b"]);

  // Simulate 403 refusal from Gateway
  h.requests[0].resolve({
    ok: false,
    status: 403,
    json: async () => ({ error: "You do not have permission to reference one or more selected conversations." }),
  });
  await h.settle();
  assert.deepEqual(h.threadReferenceState.ids(), ["conv_ref_a", "conv_ref_b"]);
  assert.match(h.refStatuses.at(-1), /referenced conversations were kept/i);

  // Person removes refA chip before pressing Retry
  h.sandbox.removeThreadReference("conv_ref_a");
  assert.deepEqual(h.threadReferenceState.ids(), ["conv_ref_b"]);

  // Retry sends ONLY refB and clears the failure status line + composer chip
  h.failures()[0].retry();
  assert.equal(h.requests.length, 2);
  assert.deepEqual(h.requests[1].threadReferences.map(r => r.conversationId), ["conv_ref_b"]);
  assert.deepEqual(h.threadReferenceState.ids(), []);
  assert.equal(h.refStatuses.at(-1), "");

  h.succeed(h.requests[1]);
  await h.settle();
  assert.equal(h.failures().length, 0);
});

test("removing a chip while another thread is active still removes it from Retry on the failed thread", async () => {
  const h = harness({ active: "destination" });
  const refA = { conversationId: "conv_ref_a", title: "Ref A" };
  const refB = { conversationId: "conv_ref_b", title: "Ref B" };
  h.sandbox.sendMessage("Compare both", { thread: h.destination, threadReferences: [refA, refB] });
  h.requests[0].resolve({
    ok: false,
    status: 403,
    json: async () => ({ error: "You do not have permission to reference one or more selected conversations." }),
  });
  await h.settle();
  assert.deepEqual(h.threadReferenceState.ids(), ["conv_ref_a", "conv_ref_b"]);

  // Switch to another conversation, remove refA there, then return and press Retry on destination.
  h.setActive(h.original);
  h.sandbox.removeThreadReference("conv_ref_a");
  assert.deepEqual(h.threadReferenceState.ids(), ["conv_ref_b"]);

  h.setActive(h.destination);
  h.failures()[0].retry();
  assert.equal(h.requests.length, 2);
  assert.deepEqual(h.requests[1].threadReferences.map(r => r.conversationId), ["conv_ref_b"]);
  assert.deepEqual(h.threadReferenceState.ids(), []);

  h.succeed(h.requests[1]);
  await h.settle();
  assert.equal(h.failures().length, 0);
});

test("opening a referenced writable chat auto-prunes its chip and also removes it from Retry on the failed thread", async () => {
  const h = harness({ active: "destination" });
  const refA = { conversationId: "conv_ref_a", title: "Ref A" };
  const refB = { conversationId: "conv_ref_b", title: "Ref B" };
  h.sandbox.sendMessage("Compare both", { thread: h.destination, threadReferences: [refA, refB] });
  h.requests[0].resolve({
    ok: false,
    status: 403,
    json: async () => ({ error: "You do not have permission to reference one or more selected conversations." }),
  });
  await h.settle();
  assert.deepEqual(h.threadReferenceState.ids(), ["conv_ref_a", "conv_ref_b"]);

  // Opening the referenced writable chat prunes conv_ref_a automatically with a notice.
  h.sandbox.switchActiveThread(h.refAThread);
  assert.deepEqual(h.threadReferenceState.ids(), ["conv_ref_b"]);
  assert.equal(h.refStatuses.at(-1), "Removed reference to the active conversation.");

  // Return to destination and press Retry -> sends ONLY conv_ref_b.
  h.sandbox.switchActiveThread(h.destination);
  h.failures()[0].retry();
  assert.equal(h.requests.length, 2);
  assert.deepEqual(h.requests[1].threadReferences.map(r => r.conversationId), ["conv_ref_b"]);
  assert.deepEqual(h.threadReferenceState.ids(), []);

  h.succeed(h.requests[1]);
  await h.settle();
  assert.equal(h.failures().length, 0);
});

test("live delivery acknowledgement clears failure-restored reference chips and status while keeping newly attached chips", async () => {
  const h = harness({ active: "destination" });
  const refA = { conversationId: "conv_ref_a", title: "Ref A" };
  const refB = { conversationId: "conv_ref_b", title: "Ref B" };
  h.sandbox.sendMessage("Lost HTTP reply with ref", { thread: h.destination, threadReferences: [refA] });

  // Simulate dropped HTTP reply -> refA is restored with a failure status line.
  h.requests[0].reject(new Error("Lost HTTP reply"));
  await h.settle();
  assert.deepEqual(h.threadReferenceState.ids(), ["conv_ref_a"]);
  assert.match(h.refStatuses.at(-1), /referenced conversations were kept/i);

  // Person attaches a second chip while waiting.
  h.threadReferenceState.add(refB, { activeConversationId: h.destination.conversationId });
  assert.deepEqual(h.threadReferenceState.ids(), ["conv_ref_a", "conv_ref_b"]);

  // Live transcript event acknowledges the original message -> restored refA and failure status clear, refB stays.
  h.sandbox.mergeTranscriptMessages(h.destination, [{
    message_id: "accepted-live-ref",
    client_request_id: h.requests[0].id,
    session_sequence: 1,
    role: "user",
    content: "Lost HTTP reply with ref",
  }]);
  assert.deepEqual(h.threadReferenceState.ids(), ["conv_ref_b"]);
  assert.equal(h.refStatuses.at(-1), "");
  assert.equal(h.destination.pendingDeliveries.size, 0);
});
