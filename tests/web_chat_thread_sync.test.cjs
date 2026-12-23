// Live thread-list state from event pages: busy dots and renames reach every open page.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const { test } = require("node:test");

const source = fs.readFileSync(path.join(__dirname,
  "../assistant_gateway/onboarding_web/assets/chat.js"), "utf8");

// The thread list module chat.js imports (sections, snippets, default thread).
const threadList = require("../assistant_gateway/onboarding_web/assets/chat_thread_list.mjs");
const { THREAD_MENU_ACTION } = require("../assistant_gateway/onboarding_web/assets/chat_thread_menu.mjs");
// The status line's wording (chat.js imports it from chat_thread_status.mjs).
const threadStatus = require("../assistant_gateway/onboarding_web/assets/chat_thread_status.mjs");
// The agent trail (chat.js imports it from agent_trail.mjs).
const agentTrail = require("../assistant_gateway/onboarding_web/assets/agent_trail.mjs");
const transcriptWindow = require("../assistant_gateway/onboarding_web/assets/chat_transcript_window.mjs");
const {
  DEFAULT_COMPOSER_PLACEHOLDER,
  createThreadReferenceState,
} = require("../assistant_gateway/onboarding_web/assets/chat_thread_references.mjs");
const { FOLLOW_UP_AFTER_REVIEW } = require("../assistant_gateway/onboarding_web/assets/access_inbox.mjs");
require("../assistant_gateway/onboarding_web/assets/chat_delivery.js");

// The page's name for an unnamed thread, read from chat.js itself.
const NEW_CHAT_TITLE = source.match(/const NEW_CHAT_TITLE = "([^"]+)";/)[1];
// The id of the hidden sentence each row points to (chat.html).
const THREAD_ROW_MENU_HINT_ID = source.match(/const THREAD_ROW_MENU_HINT_ID = "([^"]+)";/)[1];

function loadFunctions(sandbox, names) {
  if (!("NEW_CHAT_TITLE" in sandbox)) sandbox.NEW_CHAT_TITLE = NEW_CHAT_TITLE;
  if (!("DEFAULT_COMPOSER_PLACEHOLDER" in sandbox)) sandbox.DEFAULT_COMPOSER_PLACEHOLDER = DEFAULT_COMPOSER_PLACEHOLDER;
  if (!("THREAD_ROW_MENU_HINT_ID" in sandbox)) sandbox.THREAD_ROW_MENU_HINT_ID = THREAD_ROW_MENU_HINT_ID;
  if (!("THREAD_MENU_ACTION" in sandbox)) sandbox.THREAD_MENU_ACTION = THREAD_MENU_ACTION;
  for (const [name, value] of Object.entries({ ...threadList, ...threadStatus, ...agentTrail, ...transcriptWindow })) {
    if (!(name in sandbox)) sandbox[name] = value;
  }
  vm.createContext(sandbox);
  for (const name of names) {
    const start = source.indexOf(`function ${name}(`);
    assert.ok(start >= 0, `chat.js defines ${name}`);
    const end = source.indexOf("\nfunction ", start + 1);
    vm.runInContext(source.slice(start, end < 0 ? undefined : end), sandbox);
  }
}

// Where a failed thread change is shown: the status line beside the list (review F5).
const STATUS_LINE = "thread_list_status";

function harness() {
  const server = {
    revision: "rev-1",
    sessions: [
      { session_key: "alpha", session_alias: "Repair Memory", updated_at: "2026-09-12T00:00:02Z" },
      { session_key: "beta", session_alias: "Control-Center", updated_at: "2026-09-12T00:00:01Z" },
    ],
  };
  const calls = [];
  const patches = [];
  const errors = [];
  const announced = [];
  let renders = 0, switchRenders = 0;
  const sandbox = {
    AbortSignal,
    Set,
    sharedState: { authSessionActive: true, authSessionGeneration: 1, activeThreadId: "alpha",
      editingThreadId: "", threads: [], asyncEventCursor: "", threadsRevision: "" },
    shellState: {
      SYSTEM_ERROR_SOURCE: { FETCH_SESSIONS: "sessions" },
      // The thread list's status line: failures join `errors`, confirmations `announced`.
      threadListStatus: {
        fail(message, { retry = null } = {}) { errors.push({ target: "status line", source: STATUS_LINE, message, retry }); },
        announce(message) { announced.push(message); },
        clear() {},
      },
    },
    authentication: { handleUnauthorizedResponse() {} },
    // The person is reading the selected thread.
    isReadingThread: item => item.id === sandbox.sharedState.activeThreadId,
    normalizeThreadTitle: value => String(value || ""),
    threadFromSeed: seed => ({ ...seed, messages: [], pendingReply: false, pendingReplyCount: 0 }),
    saveThreads() {},
    renderThreads() { renders += 1; },
    renderMessages() {},
    renderParallelSwitch() { switchRenders += 1; },
    renderActiveThreadCoordinationStatus() {},
    clearSystemError() { return false; },
    appendSystemError(target, source, message, retry) { errors.push({ target, source, message, retry }); },
    isSavedAskThread: item => Boolean(item && item.savedKnowledgePage),
    safeSavedKnowledgeUrl: url => (String(url || "").trim().startsWith("/knowledge") ? String(url || "").trim() : ""),
    renderSavedThreadState() {},
    ensureActiveThreadHistory: () => Promise.resolve(),
    requestClient: { async fetch(url, init = {}) {
      if (init.method === "PATCH") {
        patches.push({ url, body: JSON.parse(init.body) });
        if (server.offline) throw new TypeError("Failed to fetch");
        const refusal = server.refusal;
        return { ok: !refusal, status: refusal ? 400 : 200, text: async () => refusal || "{}" };
      }
      calls.push(url);
      // A slow list read waits for the test to open its gate; a failed one answers 503.
      if (server.gate) await server.gate;
      if (server.failReads) return { ok: false, status: 503, json: async () => ({}) };
      return { ok: true, json: async () => ({
        sessions: server.sessions,
        archived_sessions: server.archivedSessions || [],
        event_cursor: "snapshot",
        threads_revision: server.revision,
      }) };
    } },
  };
  loadFunctions(sandbox, [
    "fetchSessions", "threadIsBusy", "workingKey", "coordinationKey", "applySavedAskState", "applyThreadStates", "applyServerThreadRow", "applyEventToThreadRow",
    "restoreWokeThreadWhenRead", "changeThreadPlacement", "runThreadPlacement", "sendThreadPlacement",
    "threadChangeRequest", "refusalReason", "threadChangeFailure", "threadForSession", "quotedThreadTitle",
  ]);
  sandbox.fullThreadTitle = item => item.title;
  const thread = key => sandbox.sharedState.threads.find(item => item.sessionKey === key);
  const page = (busy = [], revision = server.revision, open = [], working = []) => ({
    threads_revision: revision, busy_session_keys: busy, open_request_session_keys: open, working });
  const settle = () => sandbox.fetchSessions();
  return { sandbox, server, calls, patches, errors, announced, thread, page, settle,
    renders: () => renders, switchRenders: () => switchRenders };
}

test("a task running for another page shows the busy dot here too", async () => {
  const { sandbox, thread, page, renders } = harness();
  await sandbox.fetchSessions();
  const before = renders();
  sandbox.applyThreadStates(page(["beta"]));
  assert.equal(sandbox.threadIsBusy(thread("beta")), true);
  assert.equal(sandbox.threadIsBusy(thread("alpha")), false);
  assert.equal(renders(), before + 1);
  // An unchanged heartbeat does not redraw the list.
  sandbox.applyThreadStates(page(["beta"]));
  assert.equal(renders(), before + 1);
  sandbox.applyThreadStates(page([]));
  assert.equal(sandbox.threadIsBusy(thread("beta")), false);
  assert.equal(renders(), before + 2);
});

test("who works now reaches the rows from the live read without reloading the list (A3)", async () => {
  const { sandbox, thread, page, calls, renders } = harness();
  await sandbox.fetchSessions();
  const reads = calls.length;
  const before = renders();
  const worker = { agent_type: "WebResearchAgent", lead: false, name: "Web Research Agent" };
  sandbox.applyThreadStates(page(["beta"], undefined, [], [{ session_key: "beta", agents: [worker] }]));
  assert.deepEqual(thread("beta").working.map(agent => agent.name), ["Web Research Agent"]);
  assert.equal(thread("alpha").working.length, 0);
  assert.equal(renders(), before + 1);
  sandbox.applyThreadStates(page(["beta"], undefined, [], [{ session_key: "beta", agents: [worker] }]));
  assert.equal(renders(), before + 1, "an unchanged read does not redraw");
  sandbox.applyThreadStates(page(["beta"], undefined, [], []));
  assert.equal(thread("beta").working.length, 0);
  assert.equal(renders(), before + 2);
  assert.equal(calls.length, reads, "no list reload");
});

test("the server's row brings its trail and who works", async () => {
  const { sandbox, server, thread } = harness();
  server.sessions[0] = { ...server.sessions[0], trail: TRAIL,
    working: [{ agent_type: "TeamArchitect", lead: true, name: "Team lead" }] };
  await sandbox.fetchSessions();
  assert.deepEqual(thread("alpha").trail, TRAIL);
  assert.deepEqual(thread("alpha").working.map(agent => agent.name), ["Team lead"]);
});

test("the server clearing its busy state keeps this page's own reply wait", async () => {
  const { sandbox, thread, page } = harness();
  await sandbox.fetchSessions();
  thread("alpha").pendingReply = true;
  sandbox.applyThreadStates(page(["alpha"]));
  sandbox.applyThreadStates(page([]));
  assert.equal(sandbox.threadIsBusy(thread("alpha")), true);
});

test("each thread shows its saved Run concurrently setting and is locked while a request is open", async () => {
  const { sandbox, server, thread, page, settle, switchRenders } = harness();
  server.sessions = [{ ...server.sessions[0], parallel_thread: true }, server.sessions[1]];
  await sandbox.fetchSessions();
  assert.equal(thread("alpha").parallelThread, true);
  assert.equal(thread("beta").parallelThread, false);
  const before = switchRenders();
  sandbox.applyThreadStates(page([], server.revision, ["beta"]));
  assert.equal(thread("beta").serverRequestOpen, true);
  assert.equal(thread("alpha").serverRequestOpen, false);
  assert.equal(switchRenders(), before + 1, "the switch is redrawn when its lock changes");
  sandbox.applyThreadStates(page([], server.revision, ["beta"]));
  assert.equal(switchRenders(), before + 1);
  sandbox.applyThreadStates(page([], server.revision, []));
  assert.equal(thread("beta").serverRequestOpen, false);
  // A save in flight keeps its position when the list reloads meanwhile.
  thread("beta").parallelSaving = true;
  thread("beta").parallelThread = true;
  await settle();
  assert.equal(thread("beta").parallelThread, true);
});

test("fresh Web Chat defaults Run concurrently to on in HTML and chat.js, and renderParallelSwitch reflects thread state and locks", () => {
  const html = fs.readFileSync(path.join(__dirname, "../assistant_gateway/onboarding_web/assets/chat.html"), "utf8");
  assert.match(html, /id="separate-request-toggle"[^>]*\bchecked\b/);
  assert.match(source, /shellState\.newThreadParallel\s*=\s*true;/);
  assert.doesNotMatch(source, /shellState\.newThreadParallel\s*=\s*false;/);

  const toggle = { checked: false, disabled: false };
  const classes = new Set();
  const attrs = {};
  const message = {
    textContent: "",
    hidden: true,
    classList: { toggle(name, on) { if (on) classes.add(name); else classes.delete(name); } },
    setAttribute(name, value) { attrs[name] = String(value); },
    removeAttribute(name) { delete attrs[name]; },
  };
  let current = null;
  const switchSandbox = {
    shellState: {
      separateRequest: toggle,
      separateRequestMessage: message,
      newThreadParallel: true,
      chatSubmission: { isPreparing: () => false },
    },
    activeThread: () => current,
    isSavedAskThread: item => Boolean(item && item.savedKnowledgePage),
  };
  loadFunctions(switchSandbox, ["threadIsBusy", "pendingReplyCount", "threadRequestOpen", "renderParallelSwitch"]);

  // No thread selected yet: switch renders checked (default ON) and unlocked.
  switchSandbox.renderParallelSwitch();
  assert.equal(toggle.checked, true);
  assert.equal(toggle.disabled, false);
  assert.equal(message.hidden, true);

  // Selected thread saved as OFF renders unchecked and unlocked.
  current = { id: "t1", parallelThread: false, parallelSaving: false, parallelError: "", serverRequestOpen: false, pendingReply: false, pendingReplyCount: 0, serverBusy: false };
  switchSandbox.renderParallelSwitch();
  assert.equal(toggle.checked, false);
  assert.equal(toggle.disabled, false);

  // Selected thread saved as ON with an open request renders checked, locked, with helper message.
  current = { id: "t2", parallelThread: true, parallelSaving: false, parallelError: "", serverRequestOpen: true, pendingReply: false, pendingReplyCount: 0, serverBusy: false };
  switchSandbox.renderParallelSwitch();
  assert.equal(toggle.checked, true);
  assert.equal(toggle.disabled, true);
  assert.equal(message.hidden, false);
  assert.equal(message.textContent, "Available after this chat replies.");
  assert.equal(attrs.role, undefined);

  // Refused switch change renders alert error.
  current.serverRequestOpen = false;
  current.parallelError = "Run concurrently was not changed. Try again.";
  switchSandbox.renderParallelSwitch();
  assert.equal(toggle.disabled, false);
  assert.equal(classes.has("is-error"), true);
  assert.equal(attrs.role, "alert");

  // Saved Ask thread locks the switch with a read-only explanation.
  current = { id: "t3", parallelThread: true, parallelSaving: false, parallelError: "", serverRequestOpen: false, pendingReply: false, pendingReplyCount: 0, serverBusy: false, savedKnowledgePage: "personal/ask-20261218-0100-topic" };
  switchSandbox.renderParallelSwitch();
  assert.equal(toggle.disabled, true);
  assert.equal(message.textContent, "Saved Ask conversations are read-only.");
  assert.equal(message.hidden, false);
});

test("a rename on another device reloads the thread list once", async () => {
  const { sandbox, server, calls, thread, page, settle } = harness();
  await sandbox.fetchSessions();
  sandbox.applyThreadStates(page());
  assert.equal(calls.length, 1, "matching revision needs no reload");
  server.sessions = [{ ...server.sessions[0] }, { ...server.sessions[1], session_alias: "Ops" }];
  server.revision = "rev-2";
  sandbox.applyThreadStates(page());
  await settle();
  assert.equal(calls.length, 2);
  assert.equal(thread("beta").title, "Ops");
  assert.equal(sandbox.sharedState.threadsRevision, "rev-2");
  sandbox.applyThreadStates(page());
  assert.equal(calls.length, 2);
});

test("an open rename field is never redrawn; the list reloads after it closes", async () => {
  const { sandbox, server, calls, thread, page, renders } = harness();
  await sandbox.fetchSessions();
  sandbox.sharedState.editingThreadId = "alpha";
  server.revision = "rev-2";
  const before = renders();
  sandbox.applyThreadStates(page(["beta"]));
  assert.equal(renders(), before);
  assert.equal(calls.length, 1);
  assert.equal(sandbox.threadIsBusy(thread("beta")), true, "state is kept for the next draw");
  sandbox.sharedState.editingThreadId = "";
  sandbox.applyThreadStates(page(["beta"]));
  assert.equal(calls.length, 2);
});

test("pages without thread state and signed-out pages change nothing", async () => {
  const { sandbox, calls, thread } = harness();
  await sandbox.fetchSessions();
  sandbox.applyThreadStates({ messages: [] });
  sandbox.sharedState.authSessionActive = false;
  sandbox.applyThreadStates({ threads_revision: "other", busy_session_keys: ["alpha"] });
  assert.equal(calls.length, 1);
  assert.equal(sandbox.threadIsBusy(thread("alpha")), false);
});

test("a thread keeps the server's fixed name while later messages arrive", async () => {
  const { sandbox, server, calls, thread, page } = harness();
  server.sessions = [{ session_key: "gamma", title: "Plan my week", updated_at: "2026-09-12T00:00:03Z" }];
  await sandbox.fetchSessions();
  assert.equal(thread("gamma").title, "Plan my week");
  // Later messages leave the server's name and revision alone, so nothing reloads or renames.
  const reads = calls.length;
  sandbox.applyThreadStates(page());
  sandbox.applyThreadStates(page());
  assert.equal(calls.length, reads);
  assert.equal(thread("gamma").title, "Plan my week");
  // A thread the server has not named yet shows "New Chat".
  server.sessions = [{ session_key: "delta", title: null, updated_at: "2026-09-12T00:00:04Z" }];
  await sandbox.fetchSessions();
  assert.equal(thread("delta").title, NEW_CHAT_TITLE);
});

// A small element stand-in for drawing the thread list.
function element(tagName) {
  return {
    tagName, className: "", textContent: "", children: [], attributes: {},
    setAttribute(name, value) { this.attributes[name] = String(value); },
    appendChild(child) { this.children.push(child); return child; },
    set innerHTML(value) { if (value === "") this.children = []; },
  };
}

function listHarness() {
  const listeners = [];
  let focused = 0;
  const sandbox = {
    document: { createElement: element },
    lifecycle: { listen(target, type, handler) { listeners.push({ target, type, handler }); } },
    sharedState: { threads: [], threadsRevision: "", activeThreadId: "", editingThreadId: "",
      threadList: element("div"), messageInput: { focus() { focused += 1; } } },
    attention: { refresh() {} },
    hideThreadTitleTooltip() {},
    saveThreads() {},
    renderSavedThreadState() {},
    renderActiveThreadCoordinationStatus() {},
    shellState: { threadPreview: { refresh() {} } },
  };
  loadFunctions(sandbox, ["renderThreads", "unsavedThreadRow", "focusedThreadListTarget", "restoreThreadListFocus", "restoreWokeThreadWhenRead", "uiElement"]);
  const click = target => listeners.filter(item => item.target === target && item.type === "click")
    .forEach(item => item.handler());
  return { sandbox, rows: () => sandbox.sharedState.threadList.children, click, focused: () => focused };
}

test("with no thread yet the list shows one unsaved New Chat row, once the server has answered", () => {
  const { sandbox, rows, click, focused } = listHarness();
  sandbox.renderThreads();
  assert.equal(rows().length, 0, "nothing before the server answers, so no row flashes over real threads");
  sandbox.sharedState.threadsRevision = "rev-empty";
  sandbox.renderThreads();
  assert.equal(rows().length, 1);
  const [row] = rows();
  assert.equal(row.className, "thread-row is-active is-unsaved");
  assert.equal(row.children.length, 1, "no rename or archive: there is nothing to keep yet");
  const titleLine = row.children[0].children[0];
  assert.equal(titleLine.className, "thread-line thread-title-line");
  assert.equal(titleLine.children[0].className, "thread-monogram");
  assert.equal(titleLine.children[0].textContent, "NC");
  assert.equal(titleLine.children[1].className, "thread-title");
  assert.equal(titleLine.children[1].textContent, NEW_CHAT_TITLE);
  click(row.children[0]);
  assert.equal(focused(), 1, "choosing it puts the cursor in the composer");
  // Drawing again replaces it rather than adding a second one.
  sandbox.renderThreads();
  assert.equal(rows().length, 1);
});


// Pin, snooze and dismiss on the page (A5, plan review C02, C09, C10).

const SNOOZED = { session_key: "gamma", title: "Renew the certificate", updated_at: "2026-11-19T10:00:00Z",
  list_state: "snoozed", snoozed_until: "2026-11-19T12:00:00+00:00", last_sequence: 4,
  last_activity_at: "2026-11-19T10:00:00Z", last_message: { role: "assistant", text: "**Staging** expires soon" } };

test("the server's row fields reach the thread, with the plain snippet", async () => {
  const { sandbox, server, thread } = harness();
  server.sessions = [SNOOZED, { session_key: "delta", updated_at: "2026-11-19T09:00:00Z", pinned: true, needs_you: "question" }];
  await sandbox.fetchSessions();
  const gamma = thread("gamma");
  assert.equal(gamma.listState, "snoozed");
  assert.equal(gamma.snoozedUntil, SNOOZED.snoozed_until);
  assert.equal(gamma.lastSequence, 4);
  assert.deepEqual({ ...gamma.lastMessage }, { role: "assistant", text: "Staging expires soon" });
  assert.equal(gamma.lastActivityAt, Date.parse(SNOOZED.last_activity_at));
  assert.equal(thread("delta").pinned, true);
  assert.equal(thread("delta").needsYou, "question");
});

test("with no selection the page opens the first visible thread, never a hidden one (C02)", async () => {
  const { sandbox, server } = harness();
  sandbox.sharedState.activeThreadId = "";
  server.sessions = [
    { session_key: "hidden", updated_at: "2026-11-19T12:00:00Z", list_state: "dismissed" },
    { session_key: "older", updated_at: "2026-11-19T08:00:00Z" },
  ];
  await sandbox.fetchSessions();
  assert.equal(sandbox.sharedState.activeThreadId, "older");
});

test("a snooze that wakes moves the thread to Recent marked Woke, and reading it restores it once (A5)", async () => {
  const { sandbox, server, calls, patches, thread, page } = harness();
  server.sessions = [SNOOZED, { session_key: "alpha", updated_at: "2026-11-19T09:00:00Z" }];
  await sandbox.fetchSessions();
  assert.equal(threadList.threadSection(thread("gamma")), threadList.THREAD_SECTION.SNOOZED);

  // The wake time passes: the next live page carries a new revision and the list reloads.
  server.sessions = [{ ...SNOOZED, list_state: "woke", snoozed_until: null }, server.sessions[1]];
  server.revision = "rev-woke";
  sandbox.applyThreadStates(page());
  await new Promise(resolve => setImmediate(resolve));
  await sandbox.fetchSessions();
  assert.equal(calls.length >= 2, true);
  assert.equal(thread("gamma").listState, "woke");
  assert.equal(threadList.threadSection(thread("gamma")), threadList.THREAD_SECTION.RECENT);

  // Not read yet: nothing is sent.
  sandbox.restoreWokeThreadWhenRead(thread("gamma"));
  assert.equal(patches.length, 0);
  // The person opens it: one restore, however often the list is drawn meanwhile.
  sandbox.sharedState.activeThreadId = "gamma";
  sandbox.restoreWokeThreadWhenRead(thread("gamma"));
  sandbox.restoreWokeThreadWhenRead(thread("gamma"));
  assert.equal(patches.length, 1);
  assert.deepEqual(patches[0].body, { thread_action: "clear_woke" });
  assert.match(patches[0].url, /\/api\/web-chat\/sessions\/gamma$/);
});

// A gate the test opens to let a slow list read answer.
function gate() {
  let open;
  const promise = new Promise(resolve => { open = resolve; });
  return { promise, open };
}
const flush = async () => { for (let i = 0; i < 6; i += 1) await new Promise(resolve => setImmediate(resolve)); };
// A thread as the page draws it from the browser's saved list after a reload: no server row yet.
const cachedThread = fields => ({ id: "gamma", sessionKey: "gamma", title: "Renew the certificate", persisted: true,
  lastSequence: 0, listState: "", hasServerRow: false, messages: [], ...fields });

test("a Woke mark from the saved list is cleared only after the server's list shows it (F1)", async () => {
  const { sandbox, server, patches, thread } = harness();
  sandbox.sharedState.activeThreadId = "gamma";
  sandbox.sharedState.threads = [cachedThread({ listState: "woke" })];
  sandbox.restoreWokeThreadWhenRead(thread("gamma"));
  assert.equal(patches.length, 0, "nothing is sent from the saved list");
  server.sessions = [{ ...SNOOZED, list_state: "woke", snoozed_until: null }];
  await sandbox.fetchSessions();
  sandbox.restoreWokeThreadWhenRead(thread("gamma"));
  assert.deepEqual(patches.map(item => item.body), [{ thread_action: "clear_woke" }]);
});

test("a clear the gateway answered but left woke is asked again later, not never (C05)", async () => {
  const { sandbox, server, patches, thread } = harness();
  sandbox.sharedState.activeThreadId = "gamma";
  server.sessions = [{ ...SNOOZED, list_state: "woke", snoozed_until: null }];
  await sandbox.fetchSessions();
  sandbox.restoreWokeThreadWhenRead(thread("gamma"));
  await flush();
  assert.equal(patches.length, 1);
  assert.equal(thread("gamma").listState, "woke", "the server's list still says woke");
  assert.equal(thread("gamma").restoreRequested, false);
  assert.ok(thread("gamma").restoreRetryAt > Date.now(), "a retry is due later");
  sandbox.restoreWokeThreadWhenRead(thread("gamma"));
  assert.equal(patches.length, 1, "not on the next draw");
});

test("Dismiss on a thread from the saved list waits for the server's list and sends its real number (F2)", async () => {
  const { sandbox, server, patches, thread } = harness();
  sandbox.sharedState.activeThreadId = "alpha";
  sandbox.sharedState.threads = [cachedThread()];
  server.sessions = [{ ...SNOOZED, list_state: null }];
  const slow = gate();
  server.gate = slow.promise;
  const dismissed = sandbox.changeThreadPlacement(thread("gamma"), "dismiss");
  await flush();
  assert.equal(patches.length, 0, "no PATCH with the saved list's number");
  server.gate = null;
  slow.open();
  assert.equal(await dismissed, true);
  assert.deepEqual(patches.map(item => item.body), [{ thread_action: "dismiss", seen_sequence: 4 }]);
});

test("a later choice is sent after a Dismiss that waits for the list; a thread gone by then is left alone (C06)", async () => {
  const { sandbox, server, patches, errors, thread } = harness();
  sandbox.sharedState.threads = [cachedThread()];
  server.sessions = [{ ...SNOOZED, list_state: null }];
  const slow = gate();
  server.gate = slow.promise;
  const first = sandbox.changeThreadPlacement(thread("gamma"), "dismiss");
  const second = sandbox.changeThreadPlacement(thread("gamma"), "pin");
  await flush();
  assert.equal(patches.length, 0, "the pin waits behind the dismiss");
  server.gate = null;
  slow.open();
  await Promise.all([first, second]);
  assert.deepEqual(patches.map(item => item.body.thread_action), ["dismiss", "pin"]);

  // Deleted on another device while the list was read: no PATCH, nothing shown.
  const other = harness();
  other.sandbox.sharedState.threads = [cachedThread()];
  other.server.sessions = [{ session_key: "alpha", updated_at: "2026-11-19T09:00:00Z" }];
  assert.equal(await other.sandbox.changeThreadPlacement(other.thread("gamma"), "dismiss"), false);
  assert.equal(other.patches.length, 0);
  assert.equal(other.errors.length, 0);
  assert.equal(errors.length, 0);
});

test("a change still queued when the sign-in ends is dropped, even for the same person signing in again (C13)", async () => {
  const { sandbox, server, patches, errors, thread } = harness();
  sandbox.sharedState.threads = [cachedThread()];
  server.sessions = [{ ...SNOOZED, list_state: null }];
  const slow = gate();
  server.gate = slow.promise;
  const first = sandbox.changeThreadPlacement(thread("gamma"), "dismiss");
  const second = sandbox.changeThreadPlacement(thread("gamma"), "pin");
  await flush();
  // The session ends and the same person signs in again before the slow read answers.
  sandbox.sharedState.authSessionGeneration += 1;
  sandbox.sharedState.threads = [cachedThread()];
  server.gate = null;
  slow.open();
  assert.deepEqual(await Promise.all([first, second]), [false, false]);
  assert.equal(patches.length, 0);
  assert.equal(errors.length, 0);
});

test("Delete reports in the status line: the gateway's reason, Retry only when it did not get through, and a confirmation (F5, F13, C14)", async () => {
  const { sandbox, server, errors, announced, thread } = harness();
  server.sessions = [{ ...SNOOZED, list_state: null }];
  await sandbox.fetchSessions();
  loadFunctions(sandbox, ["archiveThread"]);
  const removed = [];
  sandbox.removeArchivedThread = threadId => removed.push(threadId);
  // As the archive route answers: plain text for a refusal, an empty body
  // with no status text behind an HTTP/2 proxy, JSON on success.
  const answers = [
    { ok: false, status: 503, statusText: "", text: async () => "" },
    { ok: false, status: 404, statusText: "Not Found", text: async () => "Thread not found." },
    { ok: false, status: 404, statusText: "", text: async () => "" },
    { ok: true, status: 200, text: async () => JSON.stringify({ status: "ok" }) },
  ];
  sandbox.requestClient.fetch = async () => answers.shift();
  sandbox.archiveThread(thread("gamma").id);
  await flush();
  assert.equal(errors[0].message, "\u201cRenew the certificate\u201d was not deleted. Try again.");
  assert.equal(typeof errors[0].retry, "function");
  errors[0].retry();
  await flush();
  assert.deepEqual([errors[1].message, errors[1].retry], ["\u201cRenew the certificate\u201d was not deleted. Thread not found.", null]);
  sandbox.archiveThread(thread("gamma").id);
  await flush();
  assert.deepEqual([errors[2].message, errors[2].retry], ["\u201cRenew the certificate\u201d was not deleted.", null],
    "a refusal without a reason does not say Try again");
  sandbox.archiveThread(thread("gamma").id);
  await flush();
  assert.deepEqual(removed, ["gamma"]);
  assert.deepEqual(announced, ["Deleted \u201cRenew the certificate\u201d."]);
});

test("Dismiss on a thread from the saved list fails with Retry when the list cannot be read (F2)", async () => {
  const { sandbox, server, patches, errors, thread } = harness();
  sandbox.sharedState.activeThreadId = "alpha";
  sandbox.sharedState.threads = [cachedThread()];
  server.failReads = true;
  assert.equal(await sandbox.changeThreadPlacement(thread("gamma"), "dismiss"), false);
  assert.equal(patches.length, 0);
  const notice = errors.find(item => item.source === STATUS_LINE);
  assert.equal(notice.message, "\u201cRenew the certificate\u201d was not moved. Try again.");
  assert.equal(typeof notice.retry, "function");
  server.failReads = false;
  server.sessions = [{ ...SNOOZED, list_state: null }];
  await notice.retry();
  assert.deepEqual(patches.map(item => item.body), [{ thread_action: "dismiss", seen_sequence: 4 }]);
});

test("a change answered after sign-out shows nothing and offers no Retry (F3)", async () => {
  const { sandbox, server, errors, thread } = harness();
  server.sessions = [{ ...SNOOZED, list_state: null }];
  await sandbox.fetchSessions();
  const gamma = thread("gamma");
  const original = sandbox.requestClient.fetch;
  sandbox.requestClient.fetch = async (url, init = {}) => {
    if (init.method === "PATCH") {
      // The session ends while Pin is in flight; another person signs in on this tab.
      sandbox.sharedState.authSessionGeneration += 1;
      return { ok: false, status: 401, text: async () => "Sign in again." };
    }
    return original(url, init);
  };
  assert.equal(await sandbox.changeThreadPlacement(gamma, "pin"), false);
  assert.equal(errors.length, 0);
});

test("a change saved while a list read is in flight is followed by a fresh read (F16)", async () => {
  const { sandbox, server, calls, thread } = harness();
  server.sessions = [{ ...SNOOZED, list_state: null }];
  await sandbox.fetchSessions();
  const slow = gate();
  server.gate = slow.promise;
  const heartbeat = sandbox.fetchSessions();
  await flush();
  const readsBefore = calls.length;
  // The pin is saved; the read in flight left before it and still says unpinned.
  const pinned = sandbox.changeThreadPlacement(thread("gamma"), "pin");
  await flush();
  server.sessions = [{ ...SNOOZED, list_state: null, pinned: true }];
  server.gate = null;
  slow.open();
  await Promise.all([heartbeat, pinned]);
  assert.equal(calls.length, readsBefore + 1, "one more read after the one in flight");
  assert.equal(thread("gamma").pinned, true);
});

test("snooze and dismiss send the last message this page showed", async () => {
  const { sandbox, server, patches, announced, thread } = harness();
  server.sessions = [{ ...SNOOZED, list_state: null }];
  await sandbox.fetchSessions();
  // A live reply arrives after the list was read.
  sandbox.applyEventToThreadRow(thread("gamma"), { session_sequence: 5, role: "assistant", content: "Renewed.", created_at_utc: "2026-11-19T10:05:00Z" });
  // A card later in the thread moves the time but not the line.
  sandbox.applyEventToThreadRow(thread("gamma"), { session_sequence: 6, role: "system", content: "Status: idle", created_at_utc: "2026-11-19T10:06:00Z" });
  // An older event never moves it back.
  sandbox.applyEventToThreadRow(thread("gamma"), { session_sequence: 3, role: "user", content: "old", created_at_utc: "2026-11-19T09:00:00Z" });
  assert.deepEqual({ ...thread("gamma").lastMessage }, { role: "assistant", text: "Renewed." });
  assert.equal(thread("gamma").lastSequence, 6);
  assert.equal(await sandbox.changeThreadPlacement(thread("gamma"), "dismiss"), true);
  assert.deepEqual(patches[0].body, { thread_action: "dismiss", seen_sequence: 6 });
  assert.deepEqual(announced, ["Dismissed \u201cRenew the certificate\u201d."], "the change is announced (F4, F5)");
  await sandbox.changeThreadPlacement(thread("gamma"), "snooze", { snooze_until: "2026-11-20T09:00:00+01:00" });
  assert.deepEqual(patches[1].body, { thread_action: "snooze", snooze_until: "2026-11-20T09:00:00+01:00", seen_sequence: 6 });
  await sandbox.changeThreadPlacement(thread("gamma"), "pin");
  assert.deepEqual(patches[2].body, { thread_action: "pin" });
});

test("a refused change keeps the row where it was and tells the person why", async () => {
  const { sandbox, server, calls, errors, thread } = harness();
  server.sessions = [{ ...SNOOZED, list_state: null }, { session_key: "alpha", updated_at: "2026-11-19T09:00:00Z" }];
  await sandbox.fetchSessions();
  assert.equal(sandbox.sharedState.activeThreadId, "alpha");
  const reads = calls.length;
  server.refusal = "Choose a time in the future to snooze until.";
  assert.equal(await sandbox.changeThreadPlacement(thread("gamma"), "snooze", { snooze_until: "2020-01-01T00:00:00Z" }), false);
  assert.equal(thread("gamma").listState, "");
  assert.equal(calls.length, reads, "the list is not reloaded");
  // Shown in the status line beside the list, naming the chat that was not moved, with no Retry (F5).
  assert.deepEqual(errors.map(item => [item.source, item.message, item.retry]), [
    [STATUS_LINE, "\u201cRenew the certificate\u201d was not moved. Choose a time in the future to snooze until.", null],
  ]);
  // The open chat is named too: the line sits beside the list, not in the chat.
  sandbox.sharedState.activeThreadId = "gamma";
  await sandbox.changeThreadPlacement(thread("gamma"), "dismiss");
  assert.equal(errors[1].message, "\u201cRenew the certificate\u201d was not moved. Choose a time in the future to snooze until.");
});

test("a failed automatic restore shows nothing and is tried again later, not on every draw (C23)", async () => {
  const { sandbox, server, patches, errors, thread } = harness();
  server.sessions = [{ ...SNOOZED, list_state: "woke", snoozed_until: null }];
  sandbox.sharedState.activeThreadId = "gamma";
  await sandbox.fetchSessions();
  server.refusal = "Thread not found.";
  sandbox.restoreWokeThreadWhenRead(thread("gamma"));
  await new Promise(resolve => setImmediate(resolve));
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(patches.length, 1);
  assert.equal(errors.length, 0, "the person did not ask for it, so nothing is shown");
  sandbox.restoreWokeThreadWhenRead(thread("gamma"));
  assert.equal(patches.length, 1, "no retry on the next draw");
  thread("gamma").restoreRetryAt = 0;
  server.refusal = "";
  sandbox.restoreWokeThreadWhenRead(thread("gamma"));
  assert.equal(patches.length, 2, "tried again once the wait is over");
});

// Keyboard focus and a rename draft survive the list being drawn again (C25).

const fakeDom = require("./fake_dom.mjs");

function domHarness() {
  const document = fakeDom.fakeDocument();
  const proto = Object.getPrototypeOf(document.body);
  // The rename buttons' icons are trusted markup from chat.js; this stand-in ignores it.
  Object.defineProperty(proto, "innerHTML", { configurable: true, set() {}, get() { return ""; } });
  const list = document.createElement("div");
  document.body.appendChild(list);
  const timers = [];
  const newThreadButton = document.createElement("button");
  document.body.appendChild(newThreadButton);
  const sandbox = {
    document,
    sharedState: { threadList: list, threads: [], newThreadButton },
    lifecycle: { listen: (target, type, handler) => target.addEventListener(type, handler), timeout: fn => timers.push(fn) },
    fullThreadTitle: item => item.title,
    renameThread() {},
    renderThreads() {},
    checkIconMarkup: () => "",
    closeIconMarkup: () => "",
  };
  loadFunctions(sandbox, [
    "isThreadListTargetVisible", "focusThreadListElement",
    "focusedThreadListTarget", "restoreThreadListFocus", "visibleThreadRows", "sectionHeader", "threadRowElement",
    "threadRowButton", "appendRenameControls", "threadTrailView", "threadIsBusy",
  ]);
  return { sandbox, document, list, newThreadButton, runTimers: () => timers.splice(0).forEach(fn => fn()) };
}

// Draw the list as the page does (renderThreadSections), Snoozed and
// Dismissed collapsed; `renaming` draws that row as a rename field.
function drawSections(document, list, sessionKeys, { renaming = "" } = {}) {
  threadList.renderThreadSections({
    document,
    container: list,
    groups: Object.entries(sessionKeys).map(([id, keys]) => ({ id, label: id, threads: keys.map(key => ({ key })) })),
    collapse: { isCollapsed: id => id === "snoozed" || id === "dismissed", toggle() {} },
    renderRow: ({ key }) => {
      const row = Object.assign(document.createElement("div"), { className: "thread-row" + (key === renaming ? " is-renaming" : "") });
      row.dataset.sessionKey = key;
      row.appendChild(Object.assign(document.createElement(key === renaming ? "input" : "button"),
        { className: key === renaming ? "thread-rename-input" : "thread-button" }));
      return row;
    },
  });
}

const rowButton = (list, key) => list.querySelectorAll(".thread-row").find(row => row.dataset.sessionKey === key).children[0];
const headerOf = (list, id) => list.querySelectorAll(".thread-section").find(section => section.dataset.section === id).children[0];

test("a focused section header or row is focused again after the list is drawn again", () => {
  const { sandbox, document, list } = domHarness();
  drawSections(document, list, { recent: ["alpha"], snoozed: ["beta"] });
  headerOf(list, "snoozed").focus();
  const header = sandbox.focusedThreadListTarget();
  assert.deepEqual({ ...header }, { section: "snoozed", wasVisible: false });
  drawSections(document, list, { recent: ["alpha"], snoozed: ["beta"] });
  sandbox.restoreThreadListFocus(header);
  assert.equal(document.activeElement, headerOf(list, "snoozed"));

  rowButton(list, "alpha").focus();
  const row = sandbox.focusedThreadListTarget();
  assert.deepEqual({ ...row }, { sessionKey: "alpha", next: "", previous: "", rowSection: "recent", wasVisible: false });
  drawSections(document, list, { recent: ["alpha"], snoozed: ["beta"] });
  const focusCalls = [];
  const scrollCalls = [];
  const redrawnAlpha = rowButton(list, "alpha");
  const origFocus = redrawnAlpha.focus.bind(redrawnAlpha);
  redrawnAlpha.focus = options => { focusCalls.push(options); origFocus(options); };
  redrawnAlpha.scrollIntoView = options => { scrollCalls.push(options); };
  sandbox.restoreThreadListFocus(row);
  assert.equal(document.activeElement, redrawnAlpha);
  assert.deepEqual(focusCalls.map(opts => ({ ...opts })), [{ preventScroll: true }], "restoring focus after redraw does not jump scrollTop (F3)");
  assert.deepEqual(scrollCalls, [], "off-screen row stays off-screen when user scrolled away (F3)");
});

test("a previously visible focused row moved off-screen by Pin/Restore scrolls back into view (C08)", () => {
  const { sandbox, document, list } = domHarness();
  drawSections(document, list, { recent: ["alpha", "beta"] });
  const primary = list.querySelector(".thread-list-primary");
  primary.getBoundingClientRect = () => ({ top: 100, bottom: 400, height: 300 });
  const beforeBtn = rowButton(list, "beta");
  beforeBtn.getBoundingClientRect = () => ({ top: 340, bottom: 390, height: 50 });
  beforeBtn.focus();
  const target = sandbox.focusedThreadListTarget();
  assert.equal(target.wasVisible, true);

  // Redraw after Pin moves beta above the scrolled viewport.
  drawSections(document, list, { pinned: ["beta"], recent: ["alpha"] });
  const movedBtn = rowButton(list, "beta");
  movedBtn.getBoundingClientRect = () => ({ top: 20, bottom: 70, height: 50 });
  const focusCalls = [];
  const scrollCalls = [];
  const origFocus = movedBtn.focus.bind(movedBtn);
  movedBtn.focus = options => { focusCalls.push(options); origFocus(options); };
  movedBtn.scrollIntoView = options => { scrollCalls.push(options); };
  sandbox.restoreThreadListFocus(target);
  assert.equal(document.activeElement, movedBtn);
  assert.deepEqual(focusCalls.map(opts => ({ ...opts })), [{ preventScroll: true }]);
  assert.deepEqual(scrollCalls.map(opts => ({ ...opts })), [{ block: "nearest" }], "moved row scrolls back into view");

  // If the previously visible row is still in view after redraw, no scrollIntoView is called.
  const stillBtn = rowButton(list, "beta");
  stillBtn.getBoundingClientRect = () => ({ top: 150, bottom: 200, height: 50 });
  const noScrollCalls = [];
  stillBtn.scrollIntoView = options => { noScrollCalls.push(options); };
  sandbox.restoreThreadListFocus(target);
  assert.deepEqual(noScrollCalls, []);
});

test("a row that moves out of view or goes away hands focus on, never to the page (F4)", () => {
  const { sandbox, document, list, newThreadButton } = domHarness();
  // Dismiss the middle row: the row that took its place gets focus.
  drawSections(document, list, { recent: ["a", "b", "c"], dismissed: [] });
  rowButton(list, "b").focus();
  let target = sandbox.focusedThreadListTarget();
  assert.deepEqual({ ...target }, { sessionKey: "b", next: "c", previous: "a", rowSection: "recent", wasVisible: false });
  drawSections(document, list, { recent: ["a", "c"], dismissed: ["b"] });
  sandbox.restoreThreadListFocus(target);
  assert.equal(document.activeElement, rowButton(list, "c"));

  // Snooze the last row: the one before it.
  target = sandbox.focusedThreadListTarget();
  drawSections(document, list, { recent: ["a"], snoozed: ["c"], dismissed: ["b"] });
  sandbox.restoreThreadListFocus(target);
  assert.equal(document.activeElement, rowButton(list, "a"));

  // Delete the only row of its section, with nothing else in view: its header.
  drawSections(document, list, { pinned: ["p"], snoozed: ["c"] });
  rowButton(list, "p").focus();
  target = sandbox.focusedThreadListTarget();
  drawSections(document, list, { recent: [], snoozed: ["c"] });
  sandbox.restoreThreadListFocus(target);
  assert.equal(document.activeElement, newThreadButton, "its section is gone, so New Chat");

  drawSections(document, list, { recent: ["r"], snoozed: ["c"] });
  rowButton(list, "r").focus();
  target = sandbox.focusedThreadListTarget();
  drawSections(document, list, { recent: [], snoozed: ["c"] });
  sandbox.restoreThreadListFocus(target);
  assert.equal(document.activeElement, headerOf(list, "recent"));
});

test("a row tells screen readers about its menu, its reply mark and its age in words, with monogram badge and no left dot (F9, F12, F18)", () => {
  const { sandbox } = domHarness();
  Object.assign(sandbox, {
    LIST_STATE: threadList.LIST_STATE,
    sharedState: { ...sandbox.sharedState, activeThreadId: "", editingThreadId: "", assistantName: "Ava" },
    scheduleThreadTitleTooltip() {},
    hideThreadTitleTooltip() {},
  });
  loadFunctions(sandbox, ["threadRow", "threadReplyMark", "threadAgeWords", "threadIsBusy",
    "threadTrailView", "lastActivityTimestamp", "uiElement"]);
  const now = Date.now();
  const thread = {
    id: "gamma", sessionKey: "gamma", title: "Renew the certificate", listState: "woke", hasUnreadReply: true,
    unreadReplyLevel: "normal", lastActivityAt: now - 5 * 60 * 1000, lastMessage: { role: "assistant", text: "Renewed." },
  };
  const row = sandbox.threadRow(thread);
  assert.equal(fakeDom.byClass(row, "thread-active-indicator").length, 0, "the left dot is removed");
  assert.ok(row.className.includes("has-unread"), "unread highlight border class stays");
  assert.equal(row.children.length, 1);
  const [button] = row.children;
  assert.equal(button.getAttribute("aria-keyshortcuts"), "Shift+F10 ContextMenu");
  assert.equal(button.getAttribute("aria-describedby"), THREAD_ROW_MENU_HINT_ID);
  assert.equal(button.getAttribute("aria-haspopup"), null, "Enter opens the chat, not a menu");
  const badge = fakeDom.byClass(button, "thread-monogram")[0];
  assert.ok(badge, "monogram badge is rendered");
  assert.equal(badge.textContent, "RT");
  assert.equal(badge.getAttribute("aria-hidden"), "true");
  const hidden = fakeDom.byClass(button, "sr-only").map(node => node.textContent);
  assert.deepEqual(hidden, ["New reply", "active 5 minutes ago"]);
  const age = fakeDom.byClass(button, "thread-age")[0];
  assert.equal(age.getAttribute("aria-hidden"), "true", "the short age is read in words instead");
  assert.equal(age.textContent, "5m");
  // Attention unread keeps .has-attention without any dot.
  const attention = sandbox.threadRow({ ...thread, unreadReplyLevel: "attention" });
  assert.ok(attention.className.includes("has-unread") && attention.className.includes("has-attention"));
  assert.equal(fakeDom.byClass(attention, "thread-active-indicator").length, 0);
  // A thread the team works in says who, instead of a busy dot (A5, A6).
  const busy = sandbox.threadRow({ ...thread, serverBusy: true });
  assert.deepEqual(fakeDom.byClass(busy.children[0], "sr-only").map(node => node.textContent)[0],
    "Working: team lead. New reply", "and its unread reply (review F5)");
  // Snoozed and Dismissed rows render compact 1-line (badge + title + age, no detail line).
  const snoozed = sandbox.threadRow({ ...thread, listState: "snoozed", hasUnreadReply: false });
  assert.ok(snoozed.className.includes("is-compact"));
  assert.equal(fakeDom.byClass(snoozed, "thread-detail").length, 0);
  assert.equal(fakeDom.byClass(snoozed, "thread-monogram")[0].textContent, "RT");
  assert.equal(fakeDom.byClass(snoozed, "thread-age")[0].textContent, "5m");
  const dismissed = sandbox.threadRow({ ...thread, listState: "dismissed", hasUnreadReply: false });
  assert.ok(dismissed.className.includes("is-compact"));
  assert.equal(fakeDom.byClass(dismissed, "thread-detail").length, 0);
  // A snoozed thread that needs the person routes to Needs you and keeps its full 2-line waiting card.
  const urgentSnoozed = sandbox.threadRow({ ...thread, listState: "snoozed", needsYou: "question", hasUnreadReply: false });
  assert.ok(!urgentSnoozed.className.includes("is-compact"));
  assert.equal(fakeDom.byClass(urgentSnoozed, "thread-detail").length, 1);
});

const TRAIL = {
  entries: [{ by: "person" }, { by: "agent", agent_type: "TeamArchitect", lead: true, name: "Team lead" },
    { by: "agent", agent_type: "WebResearchAgent", lead: false, name: "Web Research Agent" }],
  has_older: false,
  agents: [],
};

function trailRow(overrides) {
  const { sandbox } = domHarness();
  Object.assign(sandbox, {
    LIST_STATE: threadList.LIST_STATE,
    sharedState: { ...sandbox.sharedState, activeThreadId: "", editingThreadId: "", assistantName: "Ava" },
    scheduleThreadTitleTooltip() {},
    hideThreadTitleTooltip() {},
  });
  loadFunctions(sandbox, ["threadRow", "threadReplyMark", "threadAgeWords", "threadIsBusy",
    "threadTrailView", "lastActivityTimestamp", "uiElement"]);
  const row = sandbox.threadRow({ id: "delta", sessionKey: "delta", title: "Compare databases", trail: TRAIL, working: [],
    trailAtSend: null, lastMessage: { role: "assistant", text: "Here is the comparison." }, ...overrides });
  const [button] = row.children;
  const line = fakeDom.byClass(button, "thread-detail")[0];
  const triangles = line ? fakeDom.byTag(line, "svg") : [];
  return {
    row, line, triangles,
    said: fakeDom.byClass(button, "sr-only").map(node => node.textContent)[0],
    pulsing: triangles.filter(svg => svg.getAttribute("class").includes("is-working")).map(svg => svg.getAttribute("data-who")),
  };
}

test("a row draws its agent trail before the snippet and no busy dot (A4, A5)", () => {
  const { row, line, triangles, pulsing } = trailRow({ serverBusy: true,
    working: [{ agent_type: "WebResearchAgent", lead: false, name: "Web Research Agent" }] });
  assert.ok(!row.className.includes("is-pending"), "the busy dot is gone");
  assert.deepEqual(line.children.map(child => child.className), ["thread-trail", "thread-detail-text"]);
  // While someone works, line 2 says who in words instead of the latest message (lead ruling on C22); the
  // hidden mark already tells screen readers, so the words are not read twice.
  assert.ok(line.className.includes("is-working"));
  assert.equal(line.children[1].textContent, "Web Research Agent working");
  assert.equal(line.children[1].getAttribute("aria-hidden"), "true");
  assert.equal(line.title, "Working: Web Research Agent");
  assert.deepEqual(triangles.map(svg => svg.getAttribute("data-who")), ["person", "lead", "agent"]);
  assert.deepEqual(pulsing, ["agent"]);
  assert.equal(trailRow({ serverBusy: true, working: [{ agent_type: "WebResearchAgent", lead: false,
    name: "Web Research Agent" }] }).said, "Working: Web Research Agent");
  // Nobody works and nothing is busy: the trail stays still, line 2 shows the latest message again and the row
  // says nothing about work.
  const still = trailRow({});
  assert.deepEqual(still.pulsing, []);
  assert.equal(still.said, undefined);
  assert.ok(still.line.className.includes("is-message"));
  assert.equal(still.line.children[1].textContent, "Ava: Here is the comparison.");
  // A waiting reason wins over who works; the waiting lead triangle stays paused while parallel specialist pulses.
  const waiting = trailRow({ needsYou: "setup", serverBusy: true,
    working: [{ agent_type: "WebResearchAgent", lead: false, name: "Web Research Agent" }] });
  assert.ok(waiting.line.className.includes("is-waiting"));
  assert.equal(waiting.line.children[1].textContent, "Finish the setup page");
  assert.deepEqual(waiting.pulsing, ["agent"]);
  assert.deepEqual(
    waiting.triangles.filter(svg => String(svg.getAttribute("class") || "").includes("is-needs-input")).map(svg => svg.getAttribute("data-who")),
    ["lead"],
  );

  // Approval waiting with serverBusy + pendingReply: never pulses or says "Team lead working", marks waiting triangle is-needs-input.
  const approval = trailRow({
    needsYou: "approval",
    needsYouAgentType: "TeamArchitect",
    needsYouAgentLead: true,
    serverBusy: true,
    pendingReply: true,
    trailAtSend: agentTrail.trailKey({ trail: TRAIL }),
  });
  assert.ok(approval.line.className.includes("is-waiting"));
  assert.equal(approval.line.children[1].textContent, "Needs your approval");
  assert.deepEqual(approval.pulsing, []);
  assert.equal(approval.said, undefined, "accessible row mark never says Working: team lead while paused for approval");
  assert.deepEqual(
    approval.triangles.filter(svg => String(svg.getAttribute("class") || "").includes("is-needs-input")).map(svg => svg.getAttribute("data-who")),
    ["lead"],
  );

  // Resuming after decision (needsYou cleared while serverBusy stays true): resumes pulsing and wording.
  const resumed = trailRow({ needsYou: "", needsYouAgentType: "", serverBusy: true });
  assert.ok(resumed.line.className.includes("is-working"));
  assert.equal(resumed.line.children[1].textContent, "Team lead working");
  assert.deepEqual(resumed.pulsing, ["lead"]);
  assert.equal(resumed.said, "Working: team lead");
});

test("applyServerThreadRow syncs needs_you_agent_* fields and liveProgress suppresses working bubble when needsYou is set (C07, C11)", async () => {
  const { sandbox, server, thread } = harness();
  let syncCalls = 0;
  sandbox.shellState.liveProgress = { sync() { syncCalls += 1; } };
  server.sessions = [{
    session_key: "alpha",
    session_alias: "Approve deploy",
    updated_at: "2026-11-19T09:00:00Z",
    needs_you: "approval",
    needs_you_agent_type: "WebResearchAgent",
    needs_you_agent_lead: false,
    needs_you_agent_name: "Web Research Agent",
  }];
  await sandbox.fetchSessions();
  assert.equal(thread("alpha").needsYou, "approval");
  assert.equal(thread("alpha").needsYouAgentType, "WebResearchAgent");
  assert.equal(thread("alpha").needsYouAgentLead, false);
  assert.equal(thread("alpha").needsYouAgentName, "Web Research Agent");
  assert.equal(syncCalls, 1, "fetchSessions syncs liveProgress when thread needsYou changes");

  // C11: Execute the real liveProgress getContext from chat.js against an active thread.
  const lpStart = source.indexOf("const liveProgress = createLiveProgressController(");
  const lpEnd = source.indexOf("\nconst appearance =", lpStart);
  assert.ok(lpStart >= 0 && lpEnd > lpStart, "chat.js defines liveProgress controller");
  let capturedGetContext = null;
  const lpSandbox = {
    window: {},
    document: { querySelector: () => null },
    lifecycle: {},
    requestClient: {},
    sharedState: { authSessionActive: true },
    shellState: {},
    authentication: { handleUnauthorizedResponse() {} },
    renderMessages() {},
    threadIsBusy: sandbox.threadIsBusy,
    activeThread: () => currentThread,
    createLiveProgressController(opts) {
      capturedGetContext = opts.getContext;
      return { sync() {} };
    },
  };
  let currentThread = {
    sessionKey: "alpha",
    serverBusy: true,
    serverRequestOpen: true,
    pendingReply: true,
    needsYou: "approval",
  };
  vm.createContext(lpSandbox);
  vm.runInContext(source.slice(lpStart, lpEnd), lpSandbox);
  assert.equal(typeof capturedGetContext, "function");

  const pausedCtx = capturedGetContext();
  assert.equal(pausedCtx.busy, false, "live-progress bubble stays hidden while approval waits");
  assert.equal(pausedCtx.serverBusy, false, "serverBusy gated off while approval waits");

  currentThread = { ...currentThread, needsYou: "" };
  const resumedCtx = capturedGetContext();
  assert.equal(resumedCtx.busy, true, "live-progress bubble resumes once needsYou clears");
  assert.equal(resumedCtx.serverBusy, true, "serverBusy resumes once needsYou clears");
});

test("a reply this page sent before any agent reported pulses the new team-lead triangle (A5, C10)", () => {
  const sent = trailRow({ pendingReply: true, trailAtSend: agentTrail.trailKey({ trail: TRAIL }) });
  assert.deepEqual(sent.triangles.map(svg => svg.getAttribute("data-who")), ["person", "lead", "agent", "person", "lead"]);
  assert.deepEqual(sent.pulsing, ["lead"]);
  assert.equal(sent.said, "Working: team lead");
  // A new thread with no trail yet still pulses one team-lead triangle.
  const fresh = trailRow({ trail: null, lastMessage: null, pendingReply: true, trailAtSend: agentTrail.trailKey({ trail: null }) });
  assert.deepEqual(fresh.triangles.map(svg => svg.getAttribute("data-who")), ["person", "lead"]);
  assert.deepEqual(fresh.pulsing, ["lead"]);
});

test("a focused header whose section is gone hands focus to New Chat (C17)", () => {
  const { sandbox, document, list, newThreadButton } = domHarness();
  drawSections(document, list, { pinned: ["p"], recent: ["r"] });
  headerOf(list, "pinned").focus();
  const target = sandbox.focusedThreadListTarget();
  drawSections(document, list, { recent: ["p", "r"] });
  sandbox.restoreThreadListFocus(target);
  assert.equal(document.activeElement, newThreadButton);
});

test("Rename keeps focus in its field, then on the renamed row after Save or Cancel (F4)", () => {
  const { sandbox, document, list } = domHarness();
  drawSections(document, list, { recent: ["a", "b"] });
  rowButton(list, "a").focus();
  // Rename chosen from the menu: the field focuses itself, nothing else moves focus.
  let target = sandbox.focusedThreadListTarget();
  drawSections(document, list, { recent: ["a", "b"] }, { renaming: "a" });
  sandbox.restoreThreadListFocus(target);
  assert.notEqual(document.activeElement, rowButton(list, "b"));
  rowButton(list, "a").focus();
  // Enter or Escape: the row is drawn as a row again and gets focus.
  target = sandbox.focusedThreadListTarget();
  assert.equal(target.sessionKey, "a");
  drawSections(document, list, { recent: ["a", "b"] });
  sandbox.restoreThreadListFocus(target);
  assert.equal(document.activeElement, rowButton(list, "a"));
});

test("what the person typed in a rename field survives a redraw", () => {
  const { sandbox, document, runTimers } = domHarness();
  const thread = { id: "alpha", title: "Old name" };
  const firstRow = document.createElement("div");
  sandbox.appendRenameControls(firstRow, thread);
  const input = firstRow.children[0].children[0];
  input.setSelectionRange = (start, end) => { input.selected = [start, end]; };
  input.select = () => { input.selected = "all"; };
  runTimers();
  assert.equal(input.selected, "all", "a new rename starts with the name selected");
  input.value = "New na";
  input.selectionStart = 6;
  input.selectionEnd = 6;
  input.dispatchEvent(new Event("input"));

  const secondRow = document.createElement("div");
  sandbox.appendRenameControls(secondRow, thread);
  const redrawn = secondRow.children[0].children[0];
  redrawn.setSelectionRange = (start, end) => { redrawn.selected = [start, end]; };
  runTimers();
  assert.equal(redrawn.value, "New na");
  assert.deepEqual(redrawn.selected, [6, 6], "the caret stays where it was");
  assert.equal(document.activeElement, redrawn);
});

test("a change that did not get through offers Retry for the same change; a refusal does not (C28)", async () => {
  const { sandbox, server, patches, errors, thread } = harness();
  server.sessions = [{ ...SNOOZED, list_state: null }, { session_key: "alpha", updated_at: "2026-11-19T09:00:00Z" }];
  await sandbox.fetchSessions();
  server.offline = true;
  assert.equal(await sandbox.changeThreadPlacement(thread("gamma"), "snooze", { snooze_until: "2026-11-20T09:00:00+00:00" }), false);
  assert.equal(errors[0].message, "\u201cRenew the certificate\u201d was not moved. Try again.");
  server.offline = false;
  await errors[0].retry();
  assert.deepEqual(patches.map(item => item.body.thread_action), ["snooze", "snooze"]);
  assert.equal(patches[1].body.snooze_until, "2026-11-20T09:00:00+00:00");

  server.refusal = "Thread not found.";
  await sandbox.changeThreadPlacement(thread("gamma"), "pin");
  assert.equal(errors[1].message, "\u201cRenew the certificate\u201d was not moved. Thread not found.");
  assert.equal(errors[1].retry, null, "repeating a refusal cannot help");
});

test("guidance and slash commands add no turn: the worker keeps pulsing (C18)", () => {
  const sandbox = {};
  loadFunctions(sandbox, ["sendStartsRequest", "threadRequestOpen", "threadIsBusy", "pendingReplyCount",
    "startTerminalReplyWait", "setThreadPending"]);
  sandbox.renderParallelSwitch = () => {};
  const idle = { trail: TRAIL, working: [], pendingReplyCount: 0 };
  assert.equal(sandbox.sendStartsRequest(idle, "Compare them again"), true);
  assert.equal(sandbox.sendStartsRequest(idle, "  /status"), false, "a slash command");
  assert.equal(sandbox.sendStartsRequest({ ...idle, serverRequestOpen: true }, "Also check prices"), false,
    "guidance for a request another page started");
  assert.equal(sandbox.sendStartsRequest({ ...idle, serverBusy: true }, "Also check prices"), false);
  // Guidance from a page that was not waiting: the wait starts, but no turn is added.
  const guided = { ...idle, serverRequestOpen: true,
    working: [{ agent_type: "WebResearchAgent", lead: false, name: "Web Research Agent" }] };
  sandbox.startTerminalReplyWait(guided, sandbox.sendStartsRequest(guided, "Also check prices"));
  assert.equal(guided.trailAtSend, null);
  const row = trailRow(guided);
  assert.deepEqual(row.triangles.map(svg => svg.getAttribute("data-who")), ["person", "lead", "agent"]);
  assert.deepEqual(row.pulsing, ["agent"]);
  assert.equal(row.said, "Working: Web Research Agent");
  // A new request records the trail it started from.
  const fresh = { ...idle };
  sandbox.startTerminalReplyWait(fresh, sandbox.sendStartsRequest(fresh, "Compare them again"));
  assert.equal(fresh.trailAtSend, agentTrail.trailKey(fresh));
});

test("screen readers hear who works and an unread reply together (review F5)", () => {
  const worker = [{ agent_type: "WebResearchAgent", lead: false, name: "Web Research Agent" }];
  assert.equal(trailRow({ serverBusy: true, working: worker, hasUnreadReply: true, unreadReplyLevel: "attention" }).said,
    "Working: Web Research Agent. Reply needs attention");
  assert.equal(trailRow({ serverBusy: true, working: worker, hasUnreadReply: true, unreadReplyLevel: "normal" }).said,
    "Working: Web Research Agent. New reply");
});

test("a busy row being renamed keeps its working triangles pulsing beside the field (review F7)", () => {
  const { sandbox, document } = domHarness();
  const row = document.createElement("div");
  sandbox.sharedState.renameDraft = null;
  sandbox.appendRenameControls(row, { id: "delta", sessionKey: "delta", title: "Compare databases", trail: TRAIL,
    working: [{ agent_type: "WebResearchAgent", lead: false, name: "Web Research Agent" }], serverBusy: true,
    trailAtSend: null });
  const form = fakeDom.byClass(row, "thread-rename-form")[0];
  assert.deepEqual(form.children.map(child => child.className), ["thread-trail", "thread-rename-input"]);
  const triangles = fakeDom.byTag(form, "svg");
  assert.deepEqual(triangles.map(svg => [svg.getAttribute("data-who"), svg.getAttribute("class")]),
    [["agent", "trail-tri is-working"]]);
  // Nobody works: the field stands alone.
  const idle = document.createElement("div");
  sandbox.sharedState.renameDraft = null;
  sandbox.appendRenameControls(idle, { id: "echo", sessionKey: "echo", title: "Idle", trail: TRAIL, working: [],
    trailAtSend: null });
  assert.deepEqual(fakeDom.byClass(idle, "thread-rename-form")[0].children.map(child => child.className),
    ["thread-rename-input"]);
});

function memoryHarness() {
  const fetchQueue = [];
  const fetchCalls = [];
  const renderCalls = [];
  const sandbox = {
    AbortSignal,
    Date,
    Map,
    Set,
    URL,
    FOLLOW_UP_AFTER_REVIEW,
    window: {
      UAChatDelivery: globalThis.UAChatDelivery,
      location: { origin: "https://chat.example" },
      URL: { revokeObjectURL() {} },
    },
    console: { warn() {} },
    sharedState: {
      authSessionActive: true,
      authSessionGeneration: 1,
      activeThreadId: "t1",
      threads: [],
    },
    shellState: {
      SYSTEM_ERROR_SOURCE: { HYDRATE_THREAD: "history" },
      deliveryTracker: { acknowledge() {} },
      hydratedThreadLru: transcriptWindow.createHydratedThreadLru({ limit: 3 }),
      transcriptWindow: transcriptWindow.createTranscriptWindowState(),
      reviewRequestThreads: new Map(),
      transcriptView: {
        followsLatest: true,
        hasMoreBelow: false,
        distanceFromBottom: 0,
        noteScroll() { return false; },
      },
      jumpToLatestButton: null,
    },
    lifecycle: {
      timeout(fn) { fn(); return 1; },
    },
    attention: { receive: () => true },
    normalizeMessageLevel: value => value || "normal",
    messageLevelFromPayload: () => "normal",
    releaseMessageAttachmentPreviews() {},
    isReadingThread: thread => thread.id === sandbox.sharedState.activeThreadId,
    setThreadUnread(thread, unread) { thread.hasUnreadReply = unread; },
    clearSystemError() { return false; },
    appendSystemError() {},
    saveThreads() {},
    renderThreads() {},
    renderMessages(options) { renderCalls.push(options || {}); },
    safeSavedKnowledgeUrl: url => (String(url || "").trim().startsWith("/knowledge") ? String(url || "").trim() : ""),
    requestClient: {
      fetch(url) {
        fetchCalls.push(url);
        return new Promise((resolve, reject) => {
          fetchQueue.push({ url, resolve, reject });
        });
      },
    },
  };
  loadFunctions(sandbox, [
    "activeThread",
    "threadForSession",
    "applySavedAskState",
    "normalizeMessageList",
    "mergeTranscriptMessages",
    "openBrokerItemIdSet",
    "isBrokerCardTerminalForThread",
    "rehydrateThreadTail",
    "enforceThreadMemoryBudget",
    "touchAndEvictHydratedThreads",
    "stripThreadReferenceFromFailedDeliveries",
    "switchActiveThread",
    "parseApiResponse",
    "historyRequestIsCurrent",
    "hydrateThread",
    "ensureActiveThreadHistory",
    "loadEarlierHistory",
    "applyTranscriptEvent",
    "applyEventToThreadRow",
    "isReviewOf",
    "addFollowUpPages",
    "showFollowUpPages",
    "syncJumpToLatestButton",
  ]);
  const makeMsg = (seq, extra = {}) => ({
    message_id: `m-${seq}`,
    session_sequence: seq,
    role: seq % 2 === 0 ? "assistant" : "user",
    content: `Body ${seq}`,
    ...extra,
  });
  const makePage = (startSeq, count, beforeCursor, hasMore) => ({
    messages: Array.from({ length: count }, (_, idx) => makeMsg(startSeq + idx)),
    before_cursor: beforeCursor,
    has_more: hasMore,
  });
  const makeThreadObj = (id) => ({
    id,
    sessionKey: `website:web-chat:${id}`,
    conversationId: `conv-${id}`,
    title: id,
    titleFull: id,
    persisted: true,
    messages: [],
    transientItems: [],
    pendingDeliveries: new Map(),
    pendingReply: false,
    pendingReplyCount: 0,
    historyBeforeCursor: "",
    hasMoreHistory: false,
    historyLoaded: false,
    historyPageBoundaries: [],
    historyRevision: 0,
    historyRequest: null,
    lastSequence: 0,
    updatedAt: 0,
  });
  const finishNextFetch = (payload) => {
    const next = fetchQueue.shift();
    assert.ok(next, "expected an in-flight fetch");
    next.resolve({ ok: true, json: async () => payload });
  };
  return { sandbox, fetchQueue, fetchCalls, renderCalls, makeMsg, makePage, makeThreadObj, finishNextFetch };
}

test("C01: stale loadEarlierHistory resolving after a Jump-to-latest trim is discarded without leaving a transcript gap", async () => {
  const { sandbox, makePage, makeThreadObj, finishNextFetch } = memoryHarness();
  const thread = makeThreadObj("t1");
  sandbox.sharedState.threads = [thread];
  sandbox.sharedState.activeThreadId = "t1";

  // Hydrate 4 pages (201..250, 151..200, 101..150, 51..100) so thread holds 200 messages.
  const p1 = sandbox.ensureActiveThreadHistory();
  finishNextFetch(makePage(201, 50, "cur-201", true));
  await p1;

  const p2 = sandbox.loadEarlierHistory();
  finishNextFetch(makePage(151, 50, "cur-151", true));
  await p2;

  const p3 = sandbox.loadEarlierHistory();
  finishNextFetch(makePage(101, 50, "cur-101", true));
  await p3;

  const p4 = sandbox.loadEarlierHistory();
  finishNextFetch(makePage(51, 50, "cur-51", true));
  await p4;
  assert.equal(thread.messages.length, 200);
  assert.equal(thread.historyBeforeCursor, "cur-51");

  // Start loading page 5 (1..50, cursor cur-51); before it resolves, trim back to 150 (101..250, cur-101).
  const staleOlderFetch = sandbox.loadEarlierHistory();
  const trimmed = sandbox.enforceThreadMemoryBudget(thread);
  assert.equal(trimmed.trimmed, true);
  assert.equal(thread.messages.length, 150);
  assert.equal(thread.historyBeforeCursor, "cur-101");

  // Now resolve the stale page-5 fetch -> must be discarded completely.
  finishNextFetch(makePage(1, 50, "", false));
  await staleOlderFetch;

  assert.equal(thread.messages.length, 150);
  assert.equal(thread.historyBeforeCursor, "cur-101");
  assert.equal(thread.hasMoreHistory, true);
  assert.deepEqual(
    thread.messages.map(m => m.sessionSequence),
    Array.from({ length: 150 }, (_, idx) => 101 + idx),
  );
});

test("C02: switching away trims outgoing scrolled-up thread, and >150 live messages without a boundary re-hydrate the newest page", async () => {
  const { sandbox, fetchCalls, makeMsg, makePage, makeThreadObj, finishNextFetch } = memoryHarness();
  const threadA = makeThreadObj("tA");
  const threadB = makeThreadObj("tB");
  sandbox.sharedState.threads = [threadA, threadB];
  sandbox.sharedState.activeThreadId = "tA";

  // Load 200 messages in thread A (4 pages of 50), then switch to thread B.
  const p1 = sandbox.ensureActiveThreadHistory();
  finishNextFetch(makePage(201, 50, "cur-201", true));
  await p1;
  for (const [start, cur] of [[151, "cur-151"], [101, "cur-101"], [51, "cur-51"]]) {
    const req = sandbox.loadEarlierHistory();
    finishNextFetch(makePage(start, 50, cur, true));
    await req;
  }
  assert.equal(threadA.messages.length, 200);

  sandbox.switchActiveThread(threadB);
  assert.equal(threadA.messages.length, 150, "outgoing thread trimmed on switch");
  assert.equal(threadA.historyBeforeCursor, "cur-101");
  assert.equal(threadA.hasMoreHistory, true);

  // Thread B receives 160 live messages with no recorded page boundary -> triggers tail re-hydrate (?limit=50).
  threadB.historyLoaded = true;
  sandbox.mergeTranscriptMessages(threadB, Array.from({ length: 160 }, (_, idx) => makeMsg(idx + 1)));
  assert.equal(threadB.messages.length, 160);
  const res = sandbox.enforceThreadMemoryBudget(threadB);
  assert.equal(res.needsTailRehydrate, true);
  assert.equal(fetchCalls.at(-1), "/api/web-chat/sessions/website%3Aweb-chat%3AtB/messages?limit=50");

  // While tail rehydrate is in flight, one newer live message (seq 161) arrives.
  sandbox.mergeTranscriptMessages(threadB, [makeMsg(161)]);
  finishNextFetch(makePage(111, 50, "fresh-cur-111", true));
  await new Promise(resolve => setImmediate(resolve));

  assert.equal(threadB.messages.length, 51, "newest 50 server messages plus newer seq 161");
  assert.equal(threadB.messages[0].sessionSequence, 111);
  assert.equal(threadB.messages[50].sessionSequence, 161);
  assert.equal(threadB.historyBeforeCursor, "fresh-cur-111");
  assert.equal(threadB.hasMoreHistory, true);
});

test("C03: approved follow-up credential forms still land in the review thread after LRU eviction", async () => {
  const { sandbox, makeMsg, makePage, makeThreadObj, finishNextFetch } = memoryHarness();
  const threads = ["tReview", "t2", "t3", "t4", "t5"].map(makeThreadObj);
  sandbox.sharedState.threads = threads;
  sandbox.sharedState.activeThreadId = "tReview";

  // Hydrate tReview containing an access review message at seq 12.
  const first = sandbox.ensureActiveThreadHistory();
  finishNextFetch({
    messages: [makeMsg(11), makeMsg(12, { access_request_id: "req-42" })],
    before_cursor: "",
    has_more: false,
  });
  await first;
  threads[0].lastSequence = 12;

  // Open 4 other threads so tReview is evicted from the 3-thread background LRU.
  for (const nextThread of threads.slice(1)) {
    sandbox.switchActiveThread(nextThread);
    const req = sandbox.ensureActiveThreadHistory();
    finishNextFetch(makePage(1, 5, "", false));
    await req;
  }
  assert.equal(threads[0].historyLoaded, false);
  assert.equal(threads[0].messages.length, 0);
  assert.equal(sandbox.sharedState.activeThreadId, "t5");

  // Approve the review card: forms MUST land in tReview (not currently open t5).
  const shown = sandbox.addFollowUpPages(
    "req-42",
    [{ label: "Link token", url: "https://chat.example/broker/1", frameUrl: "https://chat.example/broker/1?view=card" }],
    FOLLOW_UP_AFTER_REVIEW,
  );
  assert.equal(shown.length, 1);
  assert.equal(threads[0].transientItems.length, 1);
  assert.equal(threads[0].transientItems[0].sessionSequence, 12);
  assert.equal(threads[4].transientItems.length, 0);
});

test("C04: showFollowUpPages reveals an off-window card via revealItem and scrolls it into view", () => {
  const { sandbox, renderCalls, makeMsg, makeThreadObj } = memoryHarness();
  const thread = makeThreadObj("tLong");
  sandbox.sharedState.threads = [thread];
  sandbox.sharedState.activeThreadId = "tLong";
  sandbox.mergeTranscriptMessages(thread, Array.from({ length: 200 }, (_, idx) => makeMsg(idx + 1)));
  thread.transientItems = [{
    itemId: "account_link:req-99:formhash",
    kind: "account_link",
    correlationId: "req-99",
    sessionSequence: 20,
    url: "https://chat.example/broker/99",
  }];
  const timeline = globalThis.UAChatDelivery.buildTimeline(thread.messages, thread.transientItems);
  transcriptWindow.reconcileTranscriptWindow(sandbox.shellState.transcriptWindow, timeline, {
    threadId: "tLong",
    followsLatest: true,
    scrollToBottom: true,
  });
  assert.equal(sandbox.shellState.transcriptWindow.start, 141);

  let scrolledIntoView = false;
  sandbox.sharedState.messageList = {
    querySelectorAll() {
      // Only return the card once the window includes index 20.
      if (sandbox.shellState.transcriptWindow.start <= 20 && sandbox.shellState.transcriptWindow.end > 20) {
        return [{
          getAttribute: name => (name === "data-item-id" ? "account_link:req-99:formhash" : ""),
          scrollIntoView() { scrolledIntoView = true; },
        }];
      }
      return [];
    },
  };

  sandbox.showFollowUpPages("req-99");
  assert.ok(sandbox.shellState.transcriptWindow.start <= 20 && sandbox.shellState.transcriptWindow.end > 20);
  assert.equal(renderCalls.at(-1).windowAdjusted, true);
  assert.equal(renderCalls.at(-1).reveal, true);
  assert.equal(scrolledIntoView, true);
});

test("C07(c): evicted background thread receives an SSE message and reopens with contiguous duplicate-free history", async () => {
  const { sandbox, makeMsg, makePage, makeThreadObj, finishNextFetch } = memoryHarness();
  const threads = ["tBg", "t2", "t3", "t4", "t5"].map(makeThreadObj);
  sandbox.sharedState.threads = threads;
  sandbox.sharedState.activeThreadId = "tBg";

  const p0 = sandbox.ensureActiveThreadHistory();
  finishNextFetch(makePage(1, 5, "", false));
  await p0;
  for (const nextThread of threads.slice(1)) {
    sandbox.switchActiveThread(nextThread);
    const req = sandbox.ensureActiveThreadHistory();
    finishNextFetch(makePage(1, 5, "", false));
    await req;
  }
  assert.equal(threads[0].historyLoaded, false);
  assert.equal(threads[0].messages.length, 0);

  // Live SSE reply arrives for evicted background thread tBg: updates metadata only.
  sandbox.applyTranscriptEvent({
    session_key: "website:web-chat:tBg",
    message_id: "m-6",
    session_sequence: 6,
    role: "assistant",
    content: "Fresh background reply",
  });
  assert.equal(threads[0].historyLoaded, false);
  assert.equal(threads[0].messages.length, 0);
  assert.equal(threads[0].hasUnreadReply, true);

  // Reopen tBg: fetches newest page cleanly with contiguous, duplicate-free messages 1..6.
  sandbox.switchActiveThread(threads[0]);
  const reopen = sandbox.ensureActiveThreadHistory();
  finishNextFetch(makePage(1, 6, "", false));
  await reopen;
  assert.equal(threads[0].historyLoaded, true);
  assert.deepEqual(threads[0].messages.map(m => m.sessionSequence), [1, 2, 3, 4, 5, 6]);
});

test("C16: tail rehydrate discards response when active reader scrolls up and backs off with warning on failure", async () => {
  const { sandbox, fetchQueue, fetchCalls, renderCalls, makeMsg, makePage, makeThreadObj, finishNextFetch } = memoryHarness();
  const warnings = [];
  sandbox.console = { warn(...args) { warnings.push(args); } };
  const thread = makeThreadObj("tLive");
  thread.historyLoaded = true;
  sandbox.sharedState.threads = [thread];
  sandbox.sharedState.activeThreadId = "tLive";
  sandbox.mergeTranscriptMessages(thread, Array.from({ length: 160 }, (_, idx) => makeMsg(idx + 1)));

  // (1) Tail refresh starts while following latest; user scrolls up before it returns -> discarded, no scrollToBottom.
  const firstRes = sandbox.enforceThreadMemoryBudget(thread);
  assert.equal(firstRes.needsTailRehydrate, true);
  assert.equal(fetchCalls.length, 1);
  sandbox.shellState.transcriptView.followsLatest = false;
  renderCalls.length = 0;

  finishNextFetch(makePage(111, 50, "fresh-cur-111", true));
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(thread.messages.length, 160, "reader's scrolled-up messages stay intact");
  assert.equal(renderCalls.length, 0, "no scrollToBottom jump");

  // (2) Failing tail refresh logs warning with threadId + sessionKey and backs off for 30s.
  sandbox.shellState.transcriptView.followsLatest = true;
  sandbox.enforceThreadMemoryBudget(thread);
  assert.equal(fetchCalls.length, 2);
  const failing = fetchQueue.shift();
  failing.reject(new Error("gateway timeout"));
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(warnings.length, 1);
  assert.equal(warnings[0][1].threadId, "tLive");
  assert.equal(warnings[0][1].sessionKey, "website:web-chat:tLive");
  assert.ok(thread.tailRehydrateRetryAt > Date.now());

  // Subsequent calls during the 30s backoff window do not issue another fetch.
  sandbox.enforceThreadMemoryBudget(thread);
  sandbox.enforceThreadMemoryBudget(thread);
  assert.equal(fetchCalls.length, 2);
});

test("C18: hydrated background thread trims automatically when live SSE events push it past 150 messages", async () => {
  const { sandbox, makeMsg, makePage, makeThreadObj, finishNextFetch } = memoryHarness();
  const bg = makeThreadObj("tBgLive");
  const fg = makeThreadObj("tFg");
  sandbox.sharedState.threads = [bg, fg];
  sandbox.sharedState.activeThreadId = "tBgLive";

  // Hydrate 3 pages (150 messages: 51..200) on bg with recorded boundaries, then switch to fg.
  const p1 = sandbox.ensureActiveThreadHistory();
  finishNextFetch(makePage(151, 50, "cur-151", true));
  await p1;
  const p2 = sandbox.loadEarlierHistory();
  finishNextFetch(makePage(101, 50, "cur-101", true));
  await p2;
  const p3 = sandbox.loadEarlierHistory();
  finishNextFetch(makePage(51, 50, "cur-51", true));
  await p3;
  assert.equal(bg.messages.length, 150);

  sandbox.switchActiveThread(fg);
  assert.equal(bg.historyLoaded, true);

  // Live SSE event arrives on background thread -> pushes to 151 -> trims to 101..201 (101 messages) with cur-101.
  sandbox.applyTranscriptEvent({
    session_key: bg.sessionKey,
    message_id: "m-201",
    session_sequence: 201,
    role: "assistant",
    content: "Background event 201",
  });
  assert.equal(bg.messages.length, 101);
  assert.equal(bg.messages[0].sessionSequence, 101);
  assert.equal(bg.messages.at(-1).sessionSequence, 201);
  assert.equal(bg.historyBeforeCursor, "cur-101");
  assert.equal(bg.hasMoreHistory, true);
});

test("F1: concurrent rehydrateThreadTail and loadEarlierHistory do not share historyRevision or create a gap", async () => {
  const { sandbox, fetchQueue, makeMsg, makePage, makeThreadObj } = memoryHarness();
  const thread = makeThreadObj("tRace");
  thread.historyLoaded = true;
  thread.hasMoreHistory = true;
  thread.historyBeforeCursor = "cur-51";
  // 151 live messages (51..201) with no internal page boundary triggers rehydrateThreadTail.
  sandbox.mergeTranscriptMessages(thread, Array.from({ length: 151 }, (_, idx) => makeMsg(51 + idx)));
  sandbox.sharedState.threads = [thread];
  sandbox.sharedState.activeThreadId = "tRace";

  // Start tail rehydrate (in flight), then user scrolls up and triggers loadEarlierHistory.
  const tailPromise = sandbox.rehydrateThreadTail(thread);
  assert.equal(thread.tailRehydrateInFlight, true);
  assert.equal(fetchQueue.length, 1);

  const earlierPromise = sandbox.loadEarlierHistory();
  assert.equal(fetchQueue.length, 2);

  // Tail rehydrate resolves FIRST with 152..201, then loadEarlierHistory resolves SECOND with 1..50.
  const tailFetch = fetchQueue.shift();
  const earlierFetch = fetchQueue.shift();
  tailFetch.resolve({ ok: true, json: async () => makePage(152, 50, "cur-152", true) });
  await tailPromise;

  earlierFetch.resolve({ ok: true, json: async () => makePage(1, 50, "", false) });
  await earlierPromise;

  // Tail replacement was invalidated by hydrateThread's revision bump, so 1..201 is contiguous with zero gap.
  const seqs = thread.messages.map(m => m.sessionSequence);
  assert.equal(seqs.length, 201, "no messages dropped between 1..50 and 152..201");
  assert.equal(seqs[0], 1);
  assert.equal(seqs.at(-1), 201);
  for (let i = 1; i < seqs.length; i += 1) {
    assert.equal(seqs[i], seqs[i - 1] + 1, `contiguous at index ${i}`);
  }

  // Also verify committing rehydrateThreadTail bumps historyRevision and clears historyRequest.
  const thread2 = makeThreadObj("tCommitRev");
  thread2.historyLoaded = true;
  sandbox.mergeTranscriptMessages(thread2, Array.from({ length: 160 }, (_, idx) => makeMsg(idx + 1)));
  sandbox.sharedState.threads.push(thread2);
  sandbox.sharedState.activeThreadId = "tCommitRev";
  const commitPromise = sandbox.rehydrateThreadTail(thread2);
  const revBeforeCommit = thread2.historyRevision;
  const staleRequest = { authGeneration: sandbox.sharedState.authSessionGeneration, revision: revBeforeCommit };
  thread2.historyRequest = staleRequest;
  fetchQueue.shift().resolve({ ok: true, json: async () => makePage(111, 50, "cur-111", true) });
  await commitPromise;
  assert.equal(thread2.historyRevision, revBeforeCommit + 1, "commit bumps historyRevision");
  assert.equal(thread2.historyRequest, null, "commit clears historyRequest");
  assert.equal(sandbox.historyRequestIsCurrent(thread2, staleRequest.authGeneration, revBeforeCommit), false);
});

test("F3: duplicate SSE echo does not set unreadWhileScrolledBack, while new SSE and HTTP POST replies do", async () => {
  const { sandbox, makeMsg, makeThreadObj } = memoryHarness();
  const thread = makeThreadObj("tUnread");
  thread.historyLoaded = true;
  sandbox.mergeTranscriptMessages(thread, [makeMsg(1), makeMsg(2)]);
  sandbox.sharedState.threads = [thread];
  sandbox.sharedState.activeThreadId = "tUnread";
  sandbox.shellState.transcriptView.followsLatest = false;
  sandbox.shellState.transcriptView.hasMoreBelow = true;
  sandbox.shellState.transcriptWindow.unreadWhileScrolledBack = false;

  // Duplicate SSE echo of already-present assistant message m-2 must NOT flip unreadWhileScrolledBack.
  sandbox.applyTranscriptEvent({
    session_key: thread.sessionKey,
    message_id: "m-2",
    session_sequence: 2,
    role: "assistant",
    content: "Body 2",
  });
  assert.equal(sandbox.shellState.transcriptWindow.unreadWhileScrolledBack, false);

  // Genuinely new assistant SSE event m-3 MUST flip unreadWhileScrolledBack.
  sandbox.applyTranscriptEvent({
    session_key: thread.sessionKey,
    message_id: "m-3",
    session_sequence: 3,
    role: "assistant",
    content: "New SSE reply",
  });
  assert.equal(sandbox.shellState.transcriptWindow.unreadWhileScrolledBack, true);

  // HTTP POST reply arriving in sendMessage while scrolled back MUST set unreadWhileScrolledBack.
  const postQueue = [];
  const seenIds = new Set();
  const sendSandbox = {
    URL,
    Date,
    Promise,
    Set,
    Map,
    Array,
    Number,
    String,
    Boolean,
    NEW_CHAT_TITLE: "New chat",
    window: {
      location: { origin: "http://127.0.0.1" },
      UAChatDelivery: {
        latestDurableSessionSequence: () => 3,
      },
    },
    sharedState: {
      authSessionActive: true,
      authSessionGeneration: 1,
      threads: [thread],
      activeThreadId: thread.id,
    },
    shellState: {
      operationalIds: { newId: () => "req-f3" },
      deliveryTracker: { watch() {} },
      transcriptView: { followsLatest: false, hasMoreBelow: true },
      transcriptWindow: { unreadWhileScrolledBack: false },
    },
    attention: {
      receive(msg) {
        if (!msg.message_id || msg.role === "user" || seenIds.has(msg.message_id)) return false;
        seenIds.add(msg.message_id);
        return true;
      },
    },
    liveEvents: { start() {} },
    requestClient: {
      fetch(_url, opts) {
        return new Promise(resolve => postQueue.push({ opts, resolve }));
      },
    },
    authentication: { handleUnauthorizedResponse() {} },
    activeThread() { return thread; },
    normalizeThreadTitle: value => String(value || "").trim(),
    isReadingThread: () => true,
    setThreadUnread() {},
    messageLevelFromPayload: () => "normal",
    optimisticMessage: (id, content) => ({ id, clientRequestId: id, role: "user", content, optimistic: true }),
    pendingReplyCount: () => 0,
    sendStartsRequest: () => true,
    startTerminalReplyWait() {},
    finishTerminalReplyWait() {},
    setThreadPending() {},
    saveThreads() {},
    renderThreads() {},
    renderMessages() {},
    buildChatRequestBody: () => ({ headers: {}, body: "{}" }),
    mergeTranscriptMessages(t, msgs) { t.messages.push(...msgs); },
    persistThreadAlias: async () => null,
    fetchSessions() {},
    errorTextFromPayload: threadList.errorTextFromPayload,
  };
  vm.createContext(sendSandbox);
  const sendStart = source.indexOf("function sendMessage(");
  const sendEnd = source.indexOf("\nlifecycle.listen(sharedState.authReveal", sendStart);
  vm.runInContext(source.slice(sendStart, sendEnd), sendSandbox);
  sendSandbox.sendMessage("Follow up", { thread });
  assert.equal(postQueue.length, 1);
  // User scrolls back while HTTP POST is in flight.
  sendSandbox.shellState.transcriptView.followsLatest = false;
  sendSandbox.shellState.transcriptView.hasMoreBelow = true;
  sendSandbox.shellState.transcriptWindow.unreadWhileScrolledBack = false;
  postQueue.shift().resolve({
    ok: true,
    json: async () => ({
      session_key: thread.sessionKey,
      conversation_id: thread.conversationId,
      messages: [
        { message_id: "m-4", session_sequence: 4, role: "user", content: "Follow up" },
        { message_id: "m-5", session_sequence: 5, role: "assistant", content: "HTTP POST reply" },
      ],
    }),
  });
  await new Promise(resolve => setImmediate(resolve));
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(sendSandbox.shellState.transcriptWindow.unreadWhileScrolledBack, true);

  // When following latest at the bottom, an HTTP POST reply does NOT set unreadWhileScrolledBack.
  sendSandbox.shellState.transcriptView.followsLatest = true;
  sendSandbox.shellState.transcriptView.hasMoreBelow = false;
  sendSandbox.shellState.transcriptWindow.unreadWhileScrolledBack = false;
  sendSandbox.shellState.operationalIds.newId = () => "req-f3-2";
  sendSandbox.sendMessage("Follow up 2", { thread });
  postQueue.shift().resolve({
    ok: true,
    json: async () => ({
      session_key: thread.sessionKey,
      conversation_id: thread.conversationId,
      messages: [
        { message_id: "m-6", session_sequence: 6, role: "user", content: "Follow up 2" },
        { message_id: "m-7", session_sequence: 7, role: "assistant", content: "HTTP POST reply 2" },
      ],
    }),
  });
  await new Promise(resolve => setImmediate(resolve));
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(sendSandbox.shellState.transcriptWindow.unreadWhileScrolledBack, false);
});

test("F2 & F4: clearThreadListOverlays resets window/pill state and live-progress hides when hasMoreBelow", () => {
  let resetTarget = null;
  const pillClasses = new Set(["has-unread"]);
  const overlaySandbox = {
    Map,
    sharedState: {
      threadList: { id: "thread-list-el" },
      renameDraft: { text: "draft" },
    },
    shellState: {
      threadMenu: { close() {} },
      threadPreview: { clear() {} },
      placementChains: new Map([["a", 1]]),
      threadListStatus: { clear() {} },
      hydratedThreadLru: { cleared: false, clear() { this.cleared = true; } },
      reviewRequestThreads: new Set(["r1"]),
      transcriptWindow: { threadId: "t1", start: 60, end: 120, unreadWhileScrolledBack: true },
      jumpToLatestButton: {
        hidden: false,
        classList: { remove(cls) { pillClasses.delete(cls); } },
      },
    },
    resetThreadSectionWindows(el) { resetTarget = el; },
    createTranscriptWindowState: transcriptWindow.createTranscriptWindowState,
  };
  loadFunctions(overlaySandbox, ["clearThreadListOverlays"]);
  overlaySandbox.clearThreadListOverlays();
  assert.equal(resetTarget, overlaySandbox.sharedState.threadList);
  assert.equal(overlaySandbox.shellState.transcriptWindow.threadId, "");
  assert.equal(overlaySandbox.shellState.transcriptWindow.start, 0);
  assert.equal(overlaySandbox.shellState.transcriptWindow.unreadWhileScrolledBack, false);
  assert.equal(overlaySandbox.shellState.jumpToLatestButton.hidden, true);
  assert.equal(pillClasses.has("has-unread"), false);

  // F4: CSS hides off-window live progress bubble and renderMessages toggles class + aria-hidden.
  const css = fs.readFileSync(path.join(__dirname, "../assistant_gateway/onboarding_web/assets/styles.css"), "utf8");
  assert.match(css, /\.live-progress-bubble\.live-progress-offwindow\s*\{[^}]*display:\s*none;/s);
  assert.match(source, /liveProgressBubble\.classList\.toggle\("live-progress-offwindow",\s*liveProgressOffWindow\)/);
  assert.match(source, /liveProgressBubble\.setAttribute\("aria-hidden",\s*"true"\)/);
});

test("Web Chat merges archived saved Ask sessions, reacts to saved_ask_sessions events, and locks the composer with a page link (A4)", async () => {
  const { sandbox, server, thread, page } = harness();
  server.archivedSessions = [{
    session_key: "ask_saved_1",
    conversation_id: "conv_ask_saved_1",
    session_alias: "Ask · Knowledge · Alice",
    updated_at: "2026-12-18T01:00:00Z",
    saved_knowledge_page: "personal/ask-20261218-0100-topic-abcdef",
    saved_knowledge_url: "/knowledge?space=personal&page=ask-20261218-0100-topic-abcdef",
  }];
  await sandbox.fetchSessions();
  const saved = thread("ask_saved_1");
  assert.ok(saved, "archived saved Ask session is loaded into threads");
  assert.equal(saved.savedKnowledgePage, "personal/ask-20261218-0100-topic-abcdef");
  assert.equal(saved.savedKnowledgeUrl, "/knowledge?space=personal&page=ask-20261218-0100-topic-abcdef");

  // Live event page reporting saved_ask_sessions marks a previously active thread immediately.
  sandbox.applyThreadStates({
    ...page([], server.revision),
    saved_ask_sessions: [{
      session_key: "alpha",
      saved_knowledge_page: "personal/ask-20261218-0200-alpha-123456",
      saved_knowledge_url: "/knowledge?space=personal&page=ask-20261218-0200-alpha-123456",
    }],
  });
  assert.equal(thread("alpha").savedKnowledgePage, "personal/ask-20261218-0200-alpha-123456");
  assert.equal(thread("alpha").savedKnowledgeUrl, "/knowledge?space=personal&page=ask-20261218-0200-alpha-123456");

  // renderSavedThreadState shows the read-only banner + validated link and disables composer controls.
  const banner = { hidden: true };
  const bannerText = { textContent: "" };
  const bannerAttrs = {};
  const bannerLink = {
    hidden: true,
    setAttribute(k, v) { bannerAttrs[k] = String(v); },
    removeAttribute(k) { delete bannerAttrs[k]; },
  };
  const inputControl = { disabled: false, placeholder: "Type your message here..." };
  const sendControl = { disabled: false };
  const attachControl = { disabled: false };
  const parallelControl = { disabled: false };
  const formClasses = new Set();
  const form = {
    classList: { toggle(name, on) { if (on) formClasses.add(name); else formClasses.delete(name); } },
    querySelectorAll() { return [attachControl, inputControl, sendControl, parallelControl]; },
  };
  let active = saved;
  let clearedAttachments = 0;
  const threadRefState = createThreadReferenceState();
  threadRefState.add({ conversationId: "conv_keep_me", title: "Keep Me" });
  const refChipContainer = { hidden: false };
  const bannerSandbox = {
    document: {
      getElementById(id) {
        if (id === "thread-saved-banner") return banner;
        if (id === "thread-saved-banner-text") return bannerText;
        if (id === "thread-saved-banner-link") return bannerLink;
        return null;
      },
    },
    sharedState: { messageForm: form, messageInput: inputControl },
    shellState: {
      separateRequest: parallelControl,
      chatSubmission: { isPreparing: () => false },
      pendingAttachments: [{ name: "draft.txt" }],
      threadReferenceState: threadRefState,
      threadReferencesContainer: refChipContainer,
      threadPickerOpen: false,
    },
    activeThread: () => active,
    isSavedAskThread: item => Boolean(item && item.savedKnowledgePage),
    isReadOnlyThread: item => Boolean(item && (item.savedKnowledgePage || item.archivedReadOnly)),
    safeSavedKnowledgeUrl: url => (String(url || "").trim().startsWith("/knowledge") ? String(url || "").trim() : ""),
    clearPendingAttachments() { clearedAttachments += 1; bannerSandbox.shellState.pendingAttachments = []; },
    closeThreadReferencePicker() { bannerSandbox.shellState.threadPickerOpen = false; },
    renderPendingThreadReferences() {
      const ro = bannerSandbox.isReadOnlyThread(bannerSandbox.activeThread());
      refChipContainer.hidden = ro || threadRefState.count() === 0;
    },
  };
  loadFunctions(bannerSandbox, ["renderSavedThreadState"]);

  bannerSandbox.renderSavedThreadState();
  assert.equal(banner.hidden, false);
  assert.match(bannerText.textContent, /saved to your personal Knowledge Base and is read-only/);
  assert.equal(bannerAttrs.href, "/knowledge?space=personal&page=ask-20261218-0100-topic-abcdef");
  assert.equal(bannerLink.hidden, false);
  assert.equal(formClasses.has("is-read-only"), true);
  assert.equal(inputControl.disabled, true);
  assert.equal(sendControl.disabled, true);
  assert.equal(attachControl.disabled, true);
  assert.equal(clearedAttachments, 1);
  // Read-only chat hides thread reference chips without clearing them!
  assert.equal(refChipContainer.hidden, true);
  assert.deepEqual(threadRefState.ids(), ["conv_keep_me"]);

  // Switching to an ordinary thread restores composer controls, hides the banner, and reveals preserved chips.
  active = thread("beta");
  bannerSandbox.renderSavedThreadState();
  assert.equal(banner.hidden, true);
  assert.equal(bannerLink.hidden, true);
  assert.equal("href" in bannerAttrs, false);
  assert.equal(formClasses.has("is-read-only"), false);
  assert.equal(inputControl.disabled, false);
  assert.equal(sendControl.disabled, false);
  assert.equal(attachControl.disabled, false);
  assert.equal(inputControl.placeholder, DEFAULT_COMPOSER_PLACEHOLDER);
  assert.equal(refChipContainer.hidden, false);
  assert.deepEqual(threadRefState.ids(), ["conv_keep_me"]);
});

test("a 409 thread_saved send shows a plain refusal message instead of [object Object] and marks the thread saved (C35)", async () => {
  const responses = [
    {
      ok: false,
      status: 409,
      statusText: "Conflict",
      async json() {
        return {
          status: "refused",
          code: "thread_saved",
          error: {
            code: "thread_saved",
            message: "This Ask conversation was saved to a knowledge page and can no longer receive messages.",
          },
          saved_knowledge_page: "personal/ask-20261218-0100-topic-abcdef",
          saved_knowledge_url: "/knowledge?space=personal&page=ask-20261218-0100-topic-abcdef",
        };
      },
    },
    {
      ok: false,
      status: 409,
      statusText: "Conflict",
      async json() {
        return {
          status: "refused",
          code: "thread_saved",
          error: { code: "thread_saved" },
          saved_knowledge_page: "personal/ask-20261218-0200-second-123456",
          saved_knowledge_url: "/knowledge?space=personal&page=ask-20261218-0200-second-123456",
        };
      },
    },
  ];
  const fetchSessionsCalls = [];
  let renderThreadsCount = 0;
  let renderMessagesCount = 0;
  const threadA = {
    id: "ask_stale_1",
    sessionKey: "ask_stale_1",
    title: "Ask · Knowledge · Alice",
    titleFull: "Ask · Knowledge · Alice",
    messages: [],
    pendingDeliveries: new Map(),
    updatedAt: 1,
    savedKnowledgePage: "",
    savedKnowledgeUrl: "",
  };
  const threadB = {
    id: "ask_stale_2",
    sessionKey: "ask_stale_2",
    title: "Ask · Knowledge · Alice",
    titleFull: "Ask · Knowledge · Alice",
    messages: [],
    pendingDeliveries: new Map(),
    updatedAt: 1,
    savedKnowledgePage: "",
    savedKnowledgeUrl: "",
  };
  let nextReq = 0;
  const sendSandbox = {
    NEW_CHAT_TITLE,
    window: {
      location: { origin: "http://localhost" },
      UAChatDelivery: { latestDurableSessionSequence: () => 0 },
    },
    sharedState: {
      authSessionActive: true,
      authSessionGeneration: 1,
      threads: [threadA, threadB],
    },
    shellState: {
      operationalIds: { newId: () => `web_request_${++nextReq}` },
      deliveryTracker: { watch() {} },
    },
    authentication: { handleUnauthorizedResponse() {} },
    requestClient: {
      fetch: async () => responses.shift(),
    },
    liveEvents: { start() {} },
    activeThread: () => threadA,
    isReadingThread: () => true,
    setThreadUnread() {},
    optimisticMessage: (id, content) => ({ clientRequestId: id, role: "user", content }),
    sendStartsRequest: () => false,
    startTerminalReplyWait() {},
    finishTerminalReplyWait() {},
    setThreadPending() {},
    pendingReplyCount: () => 0,
    saveThreads() {},
    renderThreads() { renderThreadsCount += 1; },
    renderMessages() { renderMessagesCount += 1; },
    buildChatRequestBody: () => ({ headers: {}, body: "{}" }),
    fetchSessions(opts) { fetchSessionsCalls.push(opts); },
  };
  loadFunctions(sendSandbox, ["applySavedAskState", "refusalReason"]);
  const sendStart = source.indexOf("function sendMessage(");
  const sendEnd = source.indexOf("\nlifecycle.listen(sharedState.authReveal", sendStart);
  vm.runInContext(source.slice(sendStart, sendEnd), sendSandbox);

  // Case 1: server returns error object {code, message} (the exact _saved_ask_locked_response shape).
  sendSandbox.sendMessage("Still typing in stale tab", { thread: threadA });
  await new Promise(resolve => setImmediate(resolve));
  await new Promise(resolve => setImmediate(resolve));

  const deliveryA = [...threadA.pendingDeliveries.values()][0];
  assert.ok(deliveryA, "pending delivery recorded");
  assert.equal(
    deliveryA.error,
    "This Ask conversation was saved to a knowledge page and can no longer receive messages.",
  );
  assert.doesNotMatch(deliveryA.error, /\[object Object\]/);
  assert.equal(threadA.savedKnowledgePage, "personal/ask-20261218-0100-topic-abcdef");
  assert.equal(threadA.savedKnowledgeUrl, "/knowledge?space=personal&page=ask-20261218-0100-topic-abcdef");
  assert.deepEqual({ ...fetchSessionsCalls[0] }, { fresh: true });
  assert.ok(renderThreadsCount >= 2);
  assert.ok(renderMessagesCount >= 2);

  // Case 2: server returns error object without message -> falls back to plain thread_saved line.
  sendSandbox.sendMessage("Second stale send", { thread: threadB });
  await new Promise(resolve => setImmediate(resolve));
  await new Promise(resolve => setImmediate(resolve));

  const deliveryB = [...threadB.pendingDeliveries.values()][0];
  assert.equal(
    deliveryB.error,
    "This conversation was saved to your Knowledge Base. Start a new conversation to keep going.",
  );
  assert.doesNotMatch(deliveryB.error, /\[object Object\]/);
  assert.equal(threadB.savedKnowledgePage, "personal/ask-20261218-0200-second-123456");

  // refusalReason also extracts error.message from nested JSON error objects.
  assert.equal(
    sendSandbox.refusalReason(JSON.stringify({
      status: "refused",
      code: "thread_saved",
      error: { code: "thread_saved", message: "Saved Ask threads cannot be renamed." },
    })),
    "Saved Ask threads cannot be renamed.",
  );
});

test("live transcript events for an unknown session with unchanged threads_revision do not fabricate a ghost New Chat row", async () => {
  const { sandbox } = harness();
  loadFunctions(sandbox, ["applyTranscriptEvent", "createThread", "applyEventToThreadRow"]);
  await sandbox.fetchSessions();
  const initialKeys = sandbox.sharedState.threads.map(item => item.sessionKey);

  sandbox.applyTranscriptEvent(
    {
      session_key: "archived_sched_1",
      conversation_id: "conv_archived_1",
      message_id: "msg_ghost_1",
      session_sequence: 9,
      role: "assistant",
      content: "Internal completion: Read-only Prometheus check.",
      created_at_utc: "2026-12-19T12:00:00Z",
    },
    { allowCreateThread: false },
  );

  assert.deepEqual(
    sandbox.sharedState.threads.map(item => item.sessionKey),
    initialKeys,
    "unknown session event with unchanged revision must not create a placeholder New Chat row",
  );
});

test("opening an archived chat link shows it read-only outside the sidebar and exits cleanly on back or thread switch", async () => {
  const replacedUrls = [];
  const announcements = [];
  const banner = { hidden: true };
  const bannerText = { textContent: "" };
  const bannerAttrs = {};
  const bannerLink = {
    hidden: true,
    textContent: "",
    setAttribute(k, v) { bannerAttrs[k] = String(v); },
    getAttribute(k) { return bannerAttrs[k]; },
    removeAttribute(k) { delete bannerAttrs[k]; },
  };
  const inputControl = { disabled: false, placeholder: "Type your message here..." };
  const sendControl = { disabled: false };
  const parallelControl = { disabled: false, checked: true };
  const parallelMessage = { textContent: "", hidden: true, classList: { toggle() {} }, setAttribute() {}, removeAttribute() {} };
  const formClasses = new Set();
  const form = {
    classList: { toggle(name, on) { if (on) formClasses.add(name); else formClasses.delete(name); } },
    querySelectorAll() { return [inputControl, sendControl, parallelControl]; },
  };
  const savedLocalStorage = [];
  const sharedState = {
    authSessionActive: true,
    authSessionGeneration: 1,
    activeThreadId: "alpha",
    archivedPreviewThread: null,
    threads: [{
      id: "alpha",
      sessionKey: "alpha",
      conversationId: "conv_alpha",
      title: "Alpha",
      titleFull: "Alpha",
      messages: [],
      historyLoaded: true,
      pendingDeliveries: new Map(),
      parallelThread: true,
      updatedAt: 100,
    }],
    messageForm: form,
    messageInput: inputControl,
  };
  const shellState = {
    separateRequest: parallelControl,
    separateRequestMessage: parallelMessage,
    chatSubmission: { isPreparing: () => false },
    pendingAttachments: [],
    SYSTEM_ERROR_SOURCE: { HYDRATE_THREAD: "hydrate_thread" },
    threadListStatus: { announce(msg) { announcements.push(msg); } },
    liveProgress: { sync() {} },
  };
  const viewSandbox = {
    URLSearchParams,
    AbortSignal,
    Date,
    NEW_CHAT_TITLE: "New Chat",
    document: {
      title: "Web Chat",
      getElementById(id) {
        if (id === "thread-saved-banner") return banner;
        if (id === "thread-saved-banner-text") return bannerText;
        if (id === "thread-saved-banner-link") return bannerLink;
        return null;
      },
    },
    window: {
      location: { pathname: "/webchat", search: "?session=archived_prom_1", hash: "" },
      history: {
        replaceState(_state, _title, nextUrl) { replacedUrls.push(nextUrl); },
      },
    },
    sharedState,
    shellState,
    requestClient: {
      async fetch(url) {
        if (url.startsWith("/api/web-chat/sessions/archived_prom_1/messages")) {
          return {
            ok: true,
            status: 200,
            async json() {
              return {
                status: "ok",
                session_status: "archived",
                session_title: "Prometheus alerts",
                conversation_id: "conv_prom_1",
                messages: [{
                  message_id: "m1",
                  session_key: "archived_prom_1",
                  session_sequence: 1,
                  role: "user",
                  content: "Check Prometheus every hour",
                  created_at_utc: "2026-12-18T10:00:00Z",
                }],
                before_cursor: "",
                has_more: false,
              };
            },
          };
        }
        return { ok: false, status: 404, statusText: "Not Found", async json() { return { error: "Thread not found." }; } };
      },
    },
    stripChatSessionParam(location) {
      const params = new URLSearchParams(location.search || "");
      if (!params.has("session")) return "";
      params.delete("session");
      const q = params.toString();
      return location.pathname + (q ? "?" + q : "");
    },
    isSavedAskThread: item => Boolean(item && item.savedKnowledgePage),
    safeSavedKnowledgeUrl: () => "",
    normalizeMessageList: list => Array.isArray(list) ? list : [],
    normalizeThreadTitle: value => String(value || "").replace(/\s+/g, " ").trim(),
    recoveredFullThreadTitle: (_seed, title) => title,
    applySavedAskState: () => false,
    mergeTranscriptMessages(thread, rows) { thread.messages.push(...rows); },
    recordHistoryPageBoundary() {},
    touchAndEvictHydratedThreads() {},
    enforceThreadMemoryBudget() {},
    clearSystemError() {},
    appendSystemError() {},
    clearPendingAttachments() {},
    closeThreadReferencePicker() {},
    renderPendingThreadReferences() {},
    saveThreads() { savedLocalStorage.push(sharedState.threads.map(t => t.sessionKey)); },
    renderThreads() {},
    renderMessages() {
      viewSandbox.renderSavedThreadState();
      viewSandbox.renderParallelSwitch();
    },
    ensureActiveThreadHistory() { return Promise.resolve(); },
    authentication: { handleUnauthorizedResponse() {} },
    errorTextFromPayload: p => (p && p.error) || "",
    threadIsBusy: () => false,
  };
  loadFunctions(viewSandbox, [
    "threadFromSeed",
    "threadForSession",
    "activeThread",
    "isArchivedReadOnlyThread",
    "isReadOnlyThread",
    "clearSessionLinkFromLocation",
    "exitArchivedPreviewThread",
    "openRequestedSessionLink",
    "stripThreadReferenceFromFailedDeliveries",
    "switchActiveThread",
    "parseApiResponse",
    "hydrateThread",
    "historyRequestIsCurrent",
    "renderSavedThreadState",
    "pendingReplyCount",
    "threadRequestOpen",
    "renderParallelSwitch",
  ]);

  const opened = await viewSandbox.openRequestedSessionLink("archived_prom_1");
  assert.equal(opened, true);
  assert.equal(sharedState.threads.length, 1, "archived preview must not be added to sidebar threads");
  assert.equal(savedLocalStorage.length, 0, "archived preview must not be written to localStorage");
  assert.equal(viewSandbox.activeThread().sessionKey, "archived_prom_1");
  assert.equal(viewSandbox.activeThread().title, "Prometheus alerts");
  assert.equal(viewSandbox.activeThread().messages.length, 1);
  assert.equal(banner.hidden, false);
  assert.match(bannerText.textContent, /Viewing archived chat "Prometheus alerts" \(read-only\)/);
  assert.equal(bannerLink.textContent, "Back to active chats");
  assert.equal(bannerAttrs["data-action"], "exit-archived");
  assert.equal(formClasses.has("is-read-only"), true);
  assert.equal(inputControl.disabled, true);
  assert.equal(parallelControl.disabled, true);
  assert.equal(parallelMessage.textContent, "Archived chats are read-only.");

  // Exiting returns to active threads and clears ?session= from the address bar.
  viewSandbox.exitArchivedPreviewThread();
  assert.equal(sharedState.archivedPreviewThread, null);
  assert.equal(viewSandbox.activeThread().sessionKey, "alpha");
  assert.equal(banner.hidden, true);
  assert.equal(inputControl.disabled, false);
  assert.deepEqual(replacedUrls, ["/webchat"]);

  // Opening a missing/unauthorized archived link announces an error and stays on active threads.
  const missing = await viewSandbox.openRequestedSessionLink("archived_missing");
  assert.equal(missing, false);
  assert.equal(sharedState.archivedPreviewThread, null);
  assert.deepEqual(announcements, ["That archived chat could not be found."]);
});

test("switchActiveThread keeps a referenced read-only thread chip intact and prunes with notice only when opening a referenced writable thread", () => {
  const threadReferenceState = createThreadReferenceState();
  const active = { id: "active", sessionKey: "active", conversationId: "conv_active", title: "Active" };
  const normalRef = { id: "normal", sessionKey: "normal", conversationId: "conv_normal", title: "Normal Ref" };
  const savedAskRef = {
    id: "saved",
    sessionKey: "saved",
    conversationId: "conv_saved",
    title: "Saved Ask Ref",
    savedKnowledgePage: "personal/saved",
  };
  threadReferenceState.add(normalRef, { activeConversationId: active.conversationId });
  threadReferenceState.add(savedAskRef, { activeConversationId: active.conversationId });

  const statuses = [];
  let renderCount = 0;
  const sharedState = {
    activeThreadId: active.id,
    archivedPreviewThread: null,
    threads: [active, normalRef, savedAskRef],
  };
  const sandbox = {
    sharedState,
    shellState: { threadReferenceState, threadPickerOpen: false },
    isSavedAskThread: item => Boolean(item && item.savedKnowledgePage),
    clearSessionLinkFromLocation() {},
    enforceThreadMemoryBudget() {},
    touchAndEvictHydratedThreads() {},
    closeThreadReferencePicker() {},
    setThreadReferenceStatus(msg) { statuses.push(String(msg || "")); },
    renderPendingThreadReferences() { renderCount += 1; },
  };
  loadFunctions(sandbox, [
    "activeThread",
    "isArchivedReadOnlyThread",
    "isReadOnlyThread",
    "stripThreadReferenceFromFailedDeliveries",
    "switchActiveThread",
  ]);

  // Opening the referenced read-only saved Ask thread keeps both chips intact with no prune notice.
  sandbox.switchActiveThread(savedAskRef);
  assert.deepEqual(threadReferenceState.ids(), ["conv_normal", "conv_saved"]);
  assert.deepEqual(statuses, []);

  // Returning to the original writable thread still has both chips.
  sandbox.switchActiveThread(active);
  assert.deepEqual(threadReferenceState.ids(), ["conv_normal", "conv_saved"]);
  assert.deepEqual(statuses, []);

  // Switching to the referenced writable thread prunes that chip and reports the removal.
  sandbox.switchActiveThread(normalRef);
  assert.deepEqual(threadReferenceState.ids(), ["conv_saved"]);
  assert.deepEqual(statuses, ["Removed reference to the active conversation."]);
  assert.ok(renderCount >= 3);
});
