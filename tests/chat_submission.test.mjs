import assert from "node:assert/strict";
import { test } from "node:test";
import { createChatSubmission } from "../assistant_gateway/onboarding_web/assets/chat_submission.mjs";

function deferred() {
  let resolve, reject;
  const promise = new Promise((yes, no) => { resolve = yes; reject = no; });
  return { promise, resolve, reject };
}

// `draft.parallel` is the switch's position while no chat exists yet; a chat
// that exists keeps its own saved setting, which a message never carries.
// New server threads default to parallelThread=true.
function harness({ destinationParallel = true, draftParallel = true } = {}) {
  const creation = deferred();
  let saving = deferred();
  const original = { id: "original", parallelThread: true };
  const destination = { id: "destination", parallelThread: destinationParallel };
  const draft = { content: "Research the options", hasAttachments: true, parallel: draftParallel };
  const state = { authenticated: true, generation: 1, thread: original };
  const files = [{ file: new Blob(["notes"]), filename: "notes.txt" }];
  const sends = [], failures = [], saves = [];
  let creations = 0, taken = 0, busy = false;
  const creationOptions = [];
  const submission = createChatSubmission({
    readDraft: () => ({ ...draft }), context: () => ({ ...state }),
    createThread(options) { creations++; creationOptions.push(options); return creation.promise; },
    setParallel(thread, value) {
      saves.push({ thread, value });
      const current = saving;
      return current.promise.then(() => { thread.parallelThread = value; });
    },
    takeDraft() { taken++; draft.content = ""; return files; },
    send(content, options) { sends.push({ content, ...options }); },
    preparing(value) { busy = value; },
    failed(error, retry, stage) { failures.push({ error, retry, stage }); },
  });
  return {
    submission, creation,
    get saving() { return saving; },
    nextSaving() { saving = deferred(); return saving; },
    state, draft, files, original, destination, sends, failures, saves,
    creationOptions, creations: () => creations, taken: () => taken, busy: () => busy,
  };
}

test("a reply keeps the selected conversation and carries no setting", async () => {
  const h = harness();
  const sending = h.submission.submit();
  assert.equal(h.creations(), 0, "a reply must not create an empty conversation");
  await sending;
  assert.equal(h.sends[0].thread, h.original);
  assert.equal("parallelThread" in h.sends[0], false);
  assert.deepEqual(h.saves, [], "an existing chat keeps its own saved setting");
});

test("with the switch on by default a new chat sends without a redundant PATCH and files-only works", async () => {
  const h = harness({ destinationParallel: true, draftParallel: true });
  h.draft.content = "";
  h.state.thread = null;
  const sending = h.submission.submit();
  await h.submission.submit();
  assert.equal(h.creations(), 1);
  assert.equal(h.creationOptions[0], undefined);
  assert.equal(h.taken(), 0);
  assert.equal(h.busy(), true);
  h.state.thread = { id: "selected-during-creation" };
  h.creation.resolve(h.destination);
  await sending;
  assert.deepEqual(h.saves, [], "server already created the chat with Run concurrently on");
  assert.equal(h.sends.length, 1);
  assert.equal(h.sends[0].thread, h.destination);
  assert.equal(h.sends[0].attachments, h.files);
  assert.equal(h.sends[0].content, "");
  assert.equal(h.busy(), false);
});

test("turning the switch off before the first message saves false before sending", async () => {
  const h = harness({ destinationParallel: true, draftParallel: false });
  h.state.thread = null;
  const sending = h.submission.submit();
  assert.equal(h.creations(), 1);
  h.creation.resolve(h.destination);
  await Promise.resolve();
  await Promise.resolve();
  assert.deepEqual(h.saves, [{ thread: h.destination, value: false }]);
  assert.equal(h.sends.length, 0, "the message waits for the setting");
  h.saving.resolve();
  await sending;
  assert.equal(h.destination.parallelThread, false);
  assert.equal(h.sends.length, 1);
  assert.equal(h.sends[0].thread, h.destination);
  assert.equal(h.sends[0].attachments, h.files);
  assert.equal(h.busy(), false);
});

test("C03: retrying after a failed off PATCH re-applies false on the created thread before sending", async () => {
  const h = harness({ destinationParallel: true, draftParallel: false });
  h.state.thread = null;
  const firstAttempt = h.submission.submit();
  // createThread succeeds and makes the new thread active with server default parallelThread=true.
  h.state.thread = h.destination;
  h.creation.resolve(h.destination);
  h.saving.reject(new Error("Server busy"));
  await firstAttempt;

  assert.equal(h.creations(), 1);
  assert.equal(h.taken(), 0);
  assert.equal(h.draft.content, "Research the options");
  assert.equal(h.sends.length, 0);
  assert.equal(h.failures.length, 1);
  assert.equal(h.failures[0].stage, "setParallel");
  assert.equal(typeof h.failures[0].retry, "function");
  assert.equal(h.destination.parallelThread, true, "failed PATCH left server default on");

  // Person clicks Retry while the created thread is now active.
  const retrySave = h.nextSaving();
  const retryAttempt = h.failures[0].retry();
  await Promise.resolve();
  assert.equal(h.creations(), 1, "must not create a second thread on retry");
  assert.deepEqual(h.saves, [
    { thread: h.destination, value: false },
    { thread: h.destination, value: false },
  ]);
  assert.equal(h.sends.length, 0, "send must wait for retried PATCH to succeed");
  retrySave.resolve();
  await retryAttempt;
  assert.equal(h.destination.parallelThread, false);
  assert.equal(h.sends.length, 1);
  assert.equal(h.sends[0].thread, h.destination);
  assert.equal(h.busy(), false);
});

test("C03: manual switch interaction clears pendingParallel override before retry", async () => {
  const h = harness({ destinationParallel: true, draftParallel: false });
  h.state.thread = null;
  const firstAttempt = h.submission.submit();
  h.state.thread = h.destination;
  h.creation.resolve(h.destination);
  h.saving.reject(new Error("Server busy"));
  await firstAttempt;

  h.submission.clearPendingParallel(h.destination);
  await h.failures[0].retry();
  assert.equal(h.saves.length, 1, "manual override respected; no second PATCH forced");
  assert.equal(h.sends.length, 1);
});

test("a failed creation preserves the draft and files and reports createThread stage", async () => {
  const h = harness();
  h.state.thread = null;
  const sending = h.submission.submit();
  h.creation.reject(new Error("Connection lost"));
  await sending;
  assert.equal(h.taken(), 0);
  assert.equal(h.draft.content, "Research the options");
  assert.deepEqual(h.saves, []);
  assert.equal(h.sends.length, 0);
  assert.equal(h.busy(), false);
  assert.equal(h.failures[0].stage, "createThread");
  assert.equal(typeof h.failures[0].retry, "function");
});

test("slash commands retain their existing routing even with the switch on", async () => {
  const h = harness();
  h.draft.content = "/new";
  h.draft.hasAttachments = false;
  await h.submission.submit();
  assert.equal(h.creations(), 0);
  assert.deepEqual(h.saves, []);
  assert.equal(h.sends[0].thread, h.original);
});

test("a creation completing after sign-out cannot consume another person's draft", async () => {
  const h = harness({ destinationParallel: true, draftParallel: false });
  h.state.thread = null;
  const sending = h.submission.submit();
  h.state.generation++;
  h.creation.resolve(h.destination);
  await sending;
  assert.deepEqual(h.saves, [], "nor change the new chat's setting");
  assert.equal(h.taken(), 0);
  assert.equal(h.sends.length, 0);
});

test("reset cancels preparation ownership and pendingParallel even before an old creation settles", async () => {
  const h = harness({ destinationParallel: true, draftParallel: false });
  h.state.thread = null;
  const sending = h.submission.submit();
  h.submission.reset();
  assert.equal(h.busy(), false);
  h.creation.resolve(h.destination);
  await sending;
  assert.equal(h.taken(), 0);
  assert.equal(h.sends.length, 0);
});

test("thread references are forwarded on normal messages and preserved on /command, ?, and creation failure", async () => {
  let refs = [{ conversationId: "conv_prior_1", title: "Prior Plan" }];
  const preserved = [];
  const sends = [];
  const failures = [];
  let failCreate = false;
  const draft = { content: "Compare with prior plan", hasAttachments: false, threadReferenceCount: 1, parallel: true };
  const state = { authenticated: true, generation: 1, thread: { id: "cur", parallelThread: true } };

  const submission = createChatSubmission({
    readDraft: () => ({ ...draft, threadReferenceCount: refs.length }),
    context: () => ({ ...state }),
    createThread: () => failCreate ? Promise.reject(new Error("offline")) : Promise.resolve({ id: "new", parallelThread: true }),
    setParallel: () => Promise.resolve(),
    takeDraft: () => { draft.content = ""; return []; },
    takeThreadReferences: () => { const out = refs.slice(); refs = []; return out; },
    onReferencesPreserved: (count, kind) => preserved.push({ count, kind }),
    send: (content, options) => sends.push({ content, ...options }),
    preparing: () => {},
    failed: (error, retry, stage) => failures.push({ error, retry, stage }),
  });

  // 1. Slash command preserves chips and notifies without sending them
  draft.content = "/help";
  await submission.submit();
  assert.equal(refs.length, 1);
  assert.deepEqual(sends[0].threadReferences, []);
  assert.deepEqual(preserved[0], { count: 1, kind: "command" });

  // 2. Progress query "?" preserves chips and notifies without sending them
  draft.content = "?";
  await submission.submit();
  assert.equal(refs.length, 1);
  assert.deepEqual(sends[1].threadReferences, []);
  assert.deepEqual(preserved[1], { count: 1, kind: "progress" });

  // 3. Thread creation failure preserves chips untouched
  state.thread = null;
  failCreate = true;
  draft.content = "Start new thread with ref";
  await submission.submit();
  assert.equal(refs.length, 1);
  assert.equal(failures.length, 1);

  // 4. Ordinary message consumes and forwards threadReferences
  state.thread = { id: "cur", parallelThread: true };
  failCreate = false;
  draft.content = "Compare with prior plan";
  await submission.submit();
  assert.equal(refs.length, 0);
  assert.deepEqual(sends[2].threadReferences, [{ conversationId: "conv_prior_1", title: "Prior Plan" }]);
});
