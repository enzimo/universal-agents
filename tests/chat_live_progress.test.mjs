import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

import {
  DEFAULT_POLL_INTERVAL_MS,
  LIVE_PROGRESS_MAX_STEPS,
  LIVE_WORKING_STATUS_STORAGE_KEY,
  WAIT_ELAPSED_REFRESH_INTERVAL_MS,
  createLiveProgressController,
  findActiveWaitingStepId,
  formatDelegationStatus,
  formatWaitElapsed,
  readLiveWorkingStatusPreference,
  writeLiveWorkingStatusPreference,
} from "../assistant_gateway/onboarding_web/assets/chat_live_progress.mjs";
import { createAppearance } from "../assistant_gateway/onboarding_web/assets/chat_appearance.mjs";

function makeClassList(element) {
  const classes = new Set();
  return {
    add(...names) {
      names.forEach((n) => {
        if (n) classes.add(String(n));
      });
      element._syncClassName();
    },
    remove(...names) {
      names.forEach((n) => classes.delete(String(n)));
      element._syncClassName();
    },
    toggle(name, force) {
      const has = classes.has(name);
      const next = force === undefined ? !has : Boolean(force);
      if (next) classes.add(name);
      else classes.delete(name);
      element._syncClassName();
      return next;
    },
    contains(name) {
      return classes.has(name);
    },
    toArray() {
      return Array.from(classes);
    },
    _setFromString(str) {
      classes.clear();
      String(str || "")
        .split(/\s+/)
        .filter(Boolean)
        .forEach((n) => classes.add(n));
    },
  };
}

function makeElement(tagName, ns = null) {
  const attrs = new Map();
  const listeners = new Map();
  const el = {
    tagName: String(tagName).toUpperCase(),
    namespaceURI: ns,
    children: [],
    parentNode: null,
    hidden: false,
    type: "",
    checked: false,
    id: "",
    _textContent: "",
    scrollTop: 0,
    scrollHeight: 0,
    clientHeight: 0,
    scrollCalls: [],
    dataset: {},
    _syncClassName() {
      this._className = this.classList.toArray().join(" ");
    },
    get className() {
      return this._className || "";
    },
    set className(value) {
      this.classList._setFromString(value);
      this._className = this.classList.toArray().join(" ");
    },
    get textContent() {
      if (this.children.length === 0) return this._textContent;
      return this.children.map((c) => c.textContent).join("");
    },
    set textContent(value) {
      this._textContent = String(value ?? "");
      this.children.forEach((c) => { c.parentNode = null; });
      this.children = [];
    },
    setAttribute(name, value) {
      attrs.set(name, String(value));
    },
    getAttribute(name) {
      return attrs.has(name) ? attrs.get(name) : null;
    },
    removeAttribute(name) {
      attrs.delete(name);
    },
    hasAttribute(name) {
      return attrs.has(name);
    },
    appendChild(child) {
      if (child.parentNode && child.parentNode !== this) {
        child.parentNode.removeChild(child);
      }
      child.parentNode = this;
      this.children.push(child);
      return child;
    },
    removeChild(child) {
      const idx = this.children.indexOf(child);
      if (idx >= 0) {
        this.children.splice(idx, 1);
        child.parentNode = null;
      }
      return child;
    },
    replaceChildren(...nextChildren) {
      this.children.forEach((c) => { c.parentNode = null; });
      this.children = [];
      nextChildren.forEach((c) => this.appendChild(c));
    },
    addEventListener(type, fn) {
      if (!listeners.has(type)) listeners.set(type, []);
      listeners.get(type).push(fn);
    },
    dispatchEvent(type, event = {}) {
      (listeners.get(type) || []).forEach((fn) => fn(event));
    },
    scrollTo(opts) {
      this.scrollCalls.push(opts);
      if (opts && typeof opts.top === "number") {
        this.scrollTop = opts.top;
      }
    },
    querySelectorAll(predicate) {
      const found = [];
      const visit = (node) => {
        for (const child of node.children) {
          if (predicate(child)) found.push(child);
          visit(child);
        }
      };
      visit(this);
      return found;
    },
  };
  el.classList = makeClassList(el);
  return el;
}

function makeFakeDocument({ reducedMotion = false, uiMotion = "on" } = {}) {
  const listeners = new Map();
  const doc = {
    hidden: false,
    documentElement: {
      dataset: { uiMotion },
    },
    createElement(tag) {
      return makeElement(tag, null);
    },
    createElementNS(ns, tag) {
      return makeElement(tag, ns);
    },
    addEventListener(type, fn) {
      if (!listeners.has(type)) listeners.set(type, []);
      listeners.get(type).push(fn);
    },
    dispatchEvent(type, event = {}) {
      (listeners.get(type) || []).forEach((fn) => fn(event));
    },
  };
  const browserListeners = new Map();
  const browser = {
    AbortController,
    matchMedia(query) {
      return {
        matches: query.includes("prefers-reduced-motion: reduce") ? reducedMotion : false,
      };
    },
    addEventListener(type, fn) {
      if (!browserListeners.has(type)) browserListeners.set(type, []);
      browserListeners.get(type).push(fn);
    },
    dispatchEvent(type, event = {}) {
      (browserListeners.get(type) || []).forEach((fn) => fn(event));
    },
  };
  return { doc, browser };
}

function makeFakeLifecycle() {
  let nextId = 1;
  const timers = new Map();
  const intervals = new Map();
  const frames = [];
  const listeners = [];
  return {
    timers,
    intervals,
    frames,
    timeout(fn, delay) {
      const id = nextId++;
      timers.set(id, { fn, delay });
      return id;
    },
    clearTimeout(id) {
      timers.delete(id);
    },
    interval(fn, delay) {
      const id = nextId++;
      intervals.set(id, { fn, delay });
      return id;
    },
    clearInterval(id) {
      intervals.delete(id);
    },
    runIntervals() {
      for (const { fn } of Array.from(intervals.values())) {
        fn();
      }
    },
    frame(fn) {
      frames.push(fn);
      return frames.length;
    },
    listen(target, event, callback) {
      listeners.push({ target, event, callback });
      if (target && typeof target.addEventListener === "function") {
        target.addEventListener(event, callback);
      }
    },
    async runNextTimer() {
      const entry = timers.entries().next();
      if (entry.done) return false;
      const [id, { fn }] = entry.value;
      timers.delete(id);
      await fn();
      return true;
    },
  };
}

function makeMemoryStorage(initial = {}) {
  const map = new Map(Object.entries(initial));
  return {
    getItem: (k) => (map.has(k) ? map.get(k) : null),
    setItem: (k, v) => { map.set(k, String(v)); },
    raw: map,
  };
}

function jsonResponse(body, status = 200) {
  return {
    ok: status >= 200 && status < 300,
    status,
    async json() {
      return body;
    },
  };
}

function flushMicrotasks() {
  return new Promise((resolve) => setImmediate(resolve));
}

test("Live Working Status preference defaults ON and persists per browser safely", () => {
  const storage = makeMemoryStorage();
  assert.equal(readLiveWorkingStatusPreference(storage), true);

  assert.equal(writeLiveWorkingStatusPreference(false, storage), false);
  assert.equal(storage.getItem(LIVE_WORKING_STATUS_STORAGE_KEY), "false");
  assert.equal(readLiveWorkingStatusPreference(storage), false);

  assert.equal(writeLiveWorkingStatusPreference(true, storage), true);
  assert.equal(readLiveWorkingStatusPreference(storage), true);

  const throwingStorage = {
    getItem() { throw new Error("SecurityError"); },
    setItem() { throw new Error("QuotaExceededError"); },
  };
  assert.equal(readLiveWorkingStatusPreference(throwingStorage), true);
  assert.equal(writeLiveWorkingStatusPreference(false, throwingStorage), false);
});

test("formatDelegationStatus formats singular/plural counts and clamps responded", () => {
  assert.equal(formatDelegationStatus(0, 0), null);
  assert.deepEqual(formatDelegationStatus(1, 0), {
    total: 1,
    responded: 0,
    totalLabel: "Delegated work to 1 agent",
    respondedLabel: "Responded: 0/1",
    text: "Delegated work to 1 agent · Responded: 0/1",
  });
  assert.equal(
    formatDelegationStatus(3, 1).text,
    "Delegated work to 3 agents · Responded: 1/3",
  );
  assert.equal(
    formatDelegationStatus(3, 9).text,
    "Delegated work to 3 agents · Responded: 3/3",
  );
});

test("polling gates: zero fetches when OFF, unauthenticated, idle, or hidden; resumes cleanly", async () => {
  const { doc, browser } = makeFakeDocument();
  const lifecycle = makeFakeLifecycle();
  const storage = makeMemoryStorage({ [LIVE_WORKING_STATUS_STORAGE_KEY]: "false" });
  const fetches = [];
  const ctx = { authenticated: false, sessionKey: "website:web-chat:s1", busy: false, serverBusy: false };

  const controller = createLiveProgressController({
    browser,
    document: doc,
    lifecycle,
    storage,
    requestClient: {
      async fetch(url, init) {
        fetches.push({ url, init });
        return jsonResponse({
          active: true,
          steps: [{ id: "e1", kind: "thinking", summary: "Checking release notes." }],
          delegated_total: 0,
          delegated_responded: 0,
        });
      },
    },
    getContext: () => ({ ...ctx }),
  });

  // Disabled, unauthenticated, idle -> zero fetches.
  controller.sync();
  assert.equal(fetches.length, 0);

  // Busy & authenticated, still disabled -> zero fetches.
  ctx.authenticated = true;
  ctx.busy = true;
  controller.sync();
  assert.equal(fetches.length, 0);

  // Enable while document hidden -> still zero fetches.
  doc.hidden = true;
  controller.setEnabled(true);
  assert.equal(fetches.length, 0);

  // Tab becomes visible -> immediately polls once and shows bubble.
  doc.hidden = false;
  doc.dispatchEvent("visibilitychange");
  await flushMicrotasks();
  assert.equal(fetches.length, 1);
  assert.equal(
    fetches[0].url,
    "/api/web-chat/sessions/website%3Aweb-chat%3As1/live-progress",
  );
  assert.equal(controller.isVisible(), true);
  assert.equal(lifecycle.timers.size, 1);

  // Hide tab -> pauses timer and makes zero background fetches.
  doc.hidden = true;
  doc.dispatchEvent("visibilitychange");
  assert.equal(lifecycle.timers.size, 0);

  // Disable toggle -> immediately hides bubble and keeps zero fetches when visible again.
  doc.hidden = false;
  controller.setEnabled(false);
  assert.equal(controller.isVisible(), false);
  assert.equal(controller.getElement(), null);
  doc.dispatchEvent("visibilitychange");
  await flushMicrotasks();
  assert.equal(fetches.length, 1);
});

test("C05 lifecycle: stays visible through interim messages, aborts and discards late active=true on idle or thread switch", async () => {
  const { doc, browser } = makeFakeDocument();
  const lifecycle = makeFakeLifecycle();
  const storage = makeMemoryStorage();
  const visibilityEvents = [];
  const ctx = { authenticated: true, sessionKey: "s-one", busy: true, serverBusy: true };

  let resolveSlowFetch = null;
  let abortedSignals = 0;
  let callIndex = 0;

  const controller = createLiveProgressController({
    browser,
    document: doc,
    lifecycle,
    storage,
    requestClient: {
      fetch(_url, init) {
        callIndex += 1;
        if (callIndex === 1) {
          return Promise.resolve(jsonResponse({
            active: true,
            steps: [{ id: "step-1", kind: "thinking", summary: "Analyzing logs." }],
            delegated_total: 3,
            delegated_responded: 1,
          }));
        }
        // Second poll hangs until manually resolved, simulating a slow response racing with idle.
        return new Promise((resolve) => {
          init.signal.addEventListener("abort", () => {
            abortedSignals += 1;
          });
          resolveSlowFetch = resolve;
        });
      },
    },
    getContext: () => ({ ...ctx }),
    onVisibilityChange: (shown) => visibilityEvents.push(shown),
  });

  controller.sync();
  await flushMicrotasks();
  assert.equal(controller.isVisible(), true);
  assert.deepEqual(visibilityEvents, [true]);

  // Interim message arrives while still busy: renderMessages calls sync({ notify: false }).
  // Bubble MUST remain visible with its existing steps intact (C05).
  const elBefore = controller.getElement();
  controller.sync({ notify: false });
  assert.equal(controller.isVisible(), true);
  assert.equal(controller.getElement(), elBefore);

  // Start the second (slow) poll.
  await lifecycle.runNextTimer();
  assert.equal(callIndex, 2);

  // Request finishes (busy flips to false) before slow poll settles.
  ctx.busy = false;
  ctx.serverBusy = false;
  controller.sync();
  assert.equal(abortedSignals, 1, "in-flight fetch must be aborted on busy->idle");
  assert.equal(controller.isVisible(), false);
  assert.equal(controller.getElement(), null);

  // Even if the slow fetch still resolves with active: true after abort, generation discards it.
  resolveSlowFetch(jsonResponse({
    active: true,
    steps: [{ id: "late", kind: "thinking", summary: "Late ghost step." }],
    delegated_total: 3,
    delegated_responded: 2,
  }));
  await flushMicrotasks();
  assert.equal(controller.isVisible(), false);
  assert.equal(controller.getElement(), null);
});

test("switching threads immediately clears old steps and discards stale responses from the previous thread", async () => {
  const { doc, browser } = makeFakeDocument({ reducedMotion: true, uiMotion: "off" });
  const lifecycle = makeFakeLifecycle();
  const storage = makeMemoryStorage();
  const ctx = { authenticated: true, sessionKey: "thread-A", busy: true, serverBusy: true };

  let resolveThreadA = null;
  let fetchCount = 0;

  const controller = createLiveProgressController({
    browser,
    document: doc,
    lifecycle,
    storage,
    requestClient: {
      fetch(url) {
        fetchCount += 1;
        if (url.includes("thread-A")) {
          if (fetchCount === 1) {
            return Promise.resolve(jsonResponse({
              active: true,
              delegated_total: 2,
              delegated_responded: 1,
              steps: [{ id: "a1", kind: "thinking", summary: "Thread A secret work." }],
            }));
          }
          return new Promise((resolve) => { resolveThreadA = resolve; });
        }
        return Promise.resolve(jsonResponse({
          active: true,
          delegated_total: 0,
          delegated_responded: 0,
          steps: [{ id: "b1", kind: "step", summary: "Thread B fresh step." }],
        }));
      },
    },
    getContext: () => ({ ...ctx }),
  });

  controller.sync();
  await flushMicrotasks();
  assert.equal(controller.isVisible(), true);
  assert.ok(controller.getElement().textContent.includes("Thread A secret work."));

  // Start second poll on thread A, then switch to busy thread B before thread A resolves.
  await lifecycle.runNextTimer();
  ctx.sessionKey = "thread-B";
  controller.sync();
  assert.equal(controller.isVisible(), false, "old thread A bubble clears immediately on switch");

  await flushMicrotasks();
  assert.equal(controller.isVisible(), true);
  assert.ok(controller.getElement().textContent.includes("Thread B fresh step."));
  assert.equal(controller.getElement().textContent.includes("Thread A secret work."), false);

  // Late response from thread A must not overwrite thread B.
  resolveThreadA(jsonResponse({
    active: true,
    delegated_total: 9,
    delegated_responded: 9,
    steps: [{ id: "a2", kind: "thinking", summary: "Stale thread A step." }],
  }));
  await flushMicrotasks();
  assert.equal(controller.getElement().textContent.includes("Stale thread A step."), false);

  // Reduced-motion mode uses instant scrollTop (no smooth scrollTo calls).
  const viewport = controller.getElement().querySelectorAll(
    (n) => n.hasAttribute("data-live-progress-viewport"),
  )[0];
  assert.equal(viewport.scrollCalls.length, 0);
});

test("safe textContent rendering, incremental DOM patching, delegation progression, and scroll yield", async () => {
  const { doc, browser } = makeFakeDocument({ reducedMotion: false, uiMotion: "on" });
  const lifecycle = makeFakeLifecycle();
  const storage = makeMemoryStorage();
  const ctx = { authenticated: true, sessionKey: "s-dom", busy: true, serverBusy: true };

  const payloads = [
    {
      active: true,
      delegated_total: 3,
      delegated_responded: 0,
      steps: [
        { id: "s1", kind: "thinking", summary: "Check <img src=x onerror=alert(1)> safely" },
        { id: "s2", kind: "delegation", summary: "Delegated to 3 specialists" },
      ],
    },
    {
      active: true,
      delegated_total: 3,
      delegated_responded: 2,
      steps: [
        { id: "s1", kind: "thinking", summary: "Check <img src=x onerror=alert(1)> safely" },
        { id: "s2", kind: "delegation", summary: "Delegated to 3 specialists" },
        { id: "s3", kind: "step", summary: "Collecting specialist replies" },
      ],
    },
  ];
  let idx = 0;

  const controller = createLiveProgressController({
    browser,
    document: doc,
    lifecycle,
    storage,
    requestClient: {
      async fetch() {
        return jsonResponse(payloads[Math.min(idx++, payloads.length - 1)]);
      },
    },
    getContext: () => ({ ...ctx }),
  });

  controller.sync();
  await flushMicrotasks();

  const root = controller.getElement();
  assert.ok(root, "bubble element mounted");
  assert.equal(root.hasAttribute("data-message-id"), false, "no data-message-id so transcript anchoring ignores bubble");

  // Malicious markup stays literal text, never an <img> element.
  const imgNodes = root.querySelectorAll((n) => n.tagName === "IMG");
  assert.equal(imgNodes.length, 0);
  const stepNodesBefore = root.querySelectorAll((n) => n.hasAttribute("data-step-id"));
  assert.equal(stepNodesBefore.length, 2);
  assert.ok(stepNodesBefore[0].textContent.includes("<img src=x onerror=alert(1)>"));

  // SVG icons are built in SVG namespace.
  const svgNodes = root.querySelectorAll((n) => n.tagName === "SVG");
  assert.ok(svgNodes.length >= 3);
  assert.ok(svgNodes.every((n) => n.namespaceURI === "http://www.w3.org/2000/svg"));

  // Delegation row shows 0/3 initially.
  const delegationRow = root.querySelectorAll((n) => n.hasAttribute("data-live-progress-delegation"))[0];
  assert.equal(delegationRow.hidden, false);
  assert.equal(delegationRow.getAttribute("data-delegated-total"), "3");
  assert.equal(delegationRow.getAttribute("data-delegated-responded"), "0");

  // Simulate overflow and verify smooth auto-scroll + top fade (including intermediate smooth scroll frames).
  const viewport = root.querySelectorAll((n) => n.hasAttribute("data-live-progress-viewport"))[0];
  viewport.clientHeight = 120;
  viewport.scrollHeight = 260;
  viewport.scrollTo = (opts) => {
    viewport.scrollCalls.push(opts);
    // Simulate a real browser firing an intermediate downward frame before reaching opts.top.
    viewport.scrollTop = Math.round(opts.top / 2);
    viewport.dispatchEvent("scroll");
    viewport.scrollTop = opts.top;
    viewport.dispatchEvent("scroll");
  };

  // Second poll appends s3, keeps existing s1 DOM node identity, updates counter to 2/3, and scrolls smoothly.
  await lifecycle.runNextTimer();
  await flushMicrotasks();
  const stepNodesAfter = root.querySelectorAll((n) => n.hasAttribute("data-step-id"));
  assert.equal(stepNodesAfter.length, 3);
  assert.equal(stepNodesAfter[0], stepNodesBefore[0], "existing step element patched in place");
  assert.equal(delegationRow.getAttribute("data-delegated-responded"), "2");
  assert.equal(viewport.scrollTop, 140);
  assert.equal(viewport.scrollCalls.at(-1).behavior, "smooth");
  assert.equal(controller.getState().followBottom, true, "intermediate smooth scroll frames must not cancel followBottom");
  assert.equal(viewport.classList.contains("has-top-fade"), true);

  // User scrolls up: followBottom yields and subsequent step does not yank scrollTop back down.
  viewport.scrollTop = 30;
  viewport.dispatchEvent("scroll");
  assert.equal(controller.getState().followBottom, false);

  payloads.push({
    active: true,
    delegated_total: 3,
    delegated_responded: 3,
    steps: [
      ...payloads[1].steps,
      { id: "s4", kind: "thinking", summary: "Synthesizing final answer." },
    ],
  });
  await lifecycle.runNextTimer();
  await flushMicrotasks();
  assert.equal(viewport.scrollTop, 30, "scroll position must stay where user scrolled up");
  assert.equal(delegationRow.getAttribute("data-delegated-responded"), "3");
});

test("exponential backoff on errors, recovery reset, and immediate stop on 401", async () => {
  const { doc, browser } = makeFakeDocument({ reducedMotion: true, uiMotion: "off" });
  const lifecycle = makeFakeLifecycle();
  const storage = makeMemoryStorage();
  const unauthorizedCalls = [];
  const ctx = { authenticated: true, sessionKey: "s-err", busy: true, serverBusy: true };

  const responses = [
    () => Promise.resolve(jsonResponse({}, 503)),
    () => Promise.reject(new TypeError("network down")),
    () => Promise.resolve(jsonResponse({ active: true, steps: [], delegated_total: 0, delegated_responded: 0 }, 200)),
    () => Promise.resolve(jsonResponse({}, 401)),
  ];
  let idx = 0;

  const controller = createLiveProgressController({
    browser,
    document: doc,
    lifecycle,
    storage,
    requestClient: { fetch: () => responses[idx++]() },
    getContext: () => ({ ...ctx }),
    onUnauthorized: (res) => unauthorizedCalls.push(res.status),
  });

  controller.sync();
  await flushMicrotasks();
  assert.equal(controller.getState().backoffMs, DEFAULT_POLL_INTERVAL_MS * 2);

  await lifecycle.runNextTimer();
  await flushMicrotasks();
  assert.equal(controller.getState().backoffMs, DEFAULT_POLL_INTERVAL_MS * 4);

  await lifecycle.runNextTimer();
  await flushMicrotasks();
  assert.equal(controller.getState().backoffMs, DEFAULT_POLL_INTERVAL_MS);
  assert.equal(controller.isVisible(), true);

  await lifecycle.runNextTimer();
  await flushMicrotasks();
  assert.deepEqual(unauthorizedCalls, [401]);
  assert.equal(controller.isVisible(), false);
  assert.equal(lifecycle.timers.size, 0);
});

test("Settings -> Appearance Live Working Status switch updates local preference with zero server PUT", () => {
  const { doc } = makeFakeDocument();
  const lifecycle = makeFakeLifecycle();
  const prevWindow = globalThis.window;
  const prevDocument = globalThis.document;

  const content = doc.createElement("div");
  const status = doc.createElement("div");
  const serverRequests = [];
  let liveEnabled = true;

  globalThis.document = doc;
  globalThis.window = {
    localStorage: makeMemoryStorage(),
    UAAppearance: {
      current: () => ({ mode: "dark", animation: true }),
      setUserPreference: (v) => v,
      saved: (v) => v,
      baseline: () => ({}),
      normalize: (v) => v,
      preview: () => {},
      endPreview: () => {},
    },
  };

  try {
    const appearance = createAppearance({
      appearanceState: {
        settingsAppearanceContent: content,
        settingsAppearanceStatus: status,
        settingsAppearanceMutationChain: Promise.resolve(),
        lightDefinitions: [],
        chatPreview: null,
      },
      sharedState: { runtimeControlsCsrfToken: "csrf-1", appearance: { lightColors: {} } },
      lifecycle,
      requestClient: {
        fetch(url, init) {
          serverRequests.push({ url, init });
          return Promise.resolve(jsonResponse({ status: "ok" }));
        },
      },
      operations: {
        handleUnauthorizedResponse() {},
        getLiveWorkingStatus: () => liveEnabled,
        setLiveWorkingStatus: (next) => { liveEnabled = Boolean(next); },
      },
    });

    appearance.renderSettingsAppearance();
    const toggle = content.querySelectorAll(
      (n) => n.getAttribute && n.getAttribute("data-setting") === "live-working-status",
    )[0];
    assert.ok(toggle, "Live Working Status switch must render in Settings -> Appearance");
    assert.equal(toggle.checked, true);

    toggle.checked = false;
    toggle.dispatchEvent("change");
    assert.equal(liveEnabled, false);
    assert.equal(serverRequests.length, 0, "Live Working Status toggle must never PUT /api/web-chat/appearance");

    toggle.checked = true;
    toggle.dispatchEvent("change");
    assert.equal(liveEnabled, true);
    assert.equal(serverRequests.length, 0);
  } finally {
    globalThis.window = prevWindow;
    globalThis.document = prevDocument;
  }
});

test("C16: open request without pendingReply or serverBusy still polls and clears when closed", async () => {
  const { doc, browser } = makeFakeDocument();
  const lifecycle = makeFakeLifecycle();
  const storage = makeMemoryStorage();
  const thread = {
    sessionKey: "website:web-chat:long-delegation",
    pendingReply: false,
    serverBusy: false,
    serverRequestOpen: true,
  };
  const fetches = [];

  const controller = createLiveProgressController({
    browser,
    document: doc,
    lifecycle,
    storage,
    requestClient: {
      async fetch(url) {
        fetches.push(url);
        return jsonResponse({
          active: true,
          delegated_total: 3,
          delegated_responded: 1,
          steps: [{ id: "d1", kind: "delegation", summary: "Waiting on 2 workers." }],
        });
      },
    },
    getContext: () => ({
      authenticated: true,
      sessionKey: thread.sessionKey,
      busy: Boolean(thread.pendingReply || thread.serverBusy || thread.serverRequestOpen),
      serverBusy: Boolean(thread.serverBusy || thread.serverRequestOpen),
    }),
  });

  controller.sync();
  await flushMicrotasks();
  assert.equal(fetches.length, 1);
  assert.equal(controller.isVisible(), true);
  const root = controller.getElement();
  assert.ok(root.textContent.includes("Delegated work to 3 agents"));

  // Request closes (serverRequestOpen -> false): bubble clears and polling stops.
  thread.serverRequestOpen = false;
  controller.sync();
  assert.equal(controller.isVisible(), false);
  assert.equal(controller.getElement(), null);
  assert.equal(lifecycle.timers.size, 0);
});

test("C18: only concise status summary uses aria-live=polite; scrolling steps list has aria-live=off", async () => {
  const { doc, browser } = makeFakeDocument();
  const lifecycle = makeFakeLifecycle();
  const storage = makeMemoryStorage();

  const controller = createLiveProgressController({
    browser,
    document: doc,
    lifecycle,
    storage,
    requestClient: {
      async fetch() {
        return jsonResponse({
          active: true,
          delegated_total: 2,
          delegated_responded: 1,
          steps: [{ id: "t1", kind: "thinking", summary: "Reviewing build metrics." }],
        });
      },
    },
    getContext: () => ({ authenticated: true, sessionKey: "s-a11y", busy: true, serverBusy: true }),
  });

  controller.sync();
  await flushMicrotasks();
  const root = controller.getElement();
  assert.equal(root.getAttribute("aria-live"), null, "root container must not be an aria-live region");
  assert.equal(root.getAttribute("role"), null);

  const header = root.querySelectorAll((n) => n.classList.contains("live-progress-header"))[0];
  const delegation = root.querySelectorAll((n) => n.hasAttribute("data-live-progress-delegation"))[0];
  const stepsList = root.querySelectorAll((n) => n.hasAttribute("data-live-progress-steps"))[0];
  assert.equal(header.getAttribute("role"), "status");
  assert.equal(header.getAttribute("aria-live"), "polite");
  assert.equal(delegation.getAttribute("role"), "status");
  assert.equal(delegation.getAttribute("aria-live"), "polite");
  assert.equal(stepsList.getAttribute("aria-live"), "off");
});

test("C19: cross-tab storage event stops polling immediately without writing back and resumes when turned on", async () => {
  const { doc, browser } = makeFakeDocument();
  const lifecycle = makeFakeLifecycle();
  const storage = makeMemoryStorage();
  let setItemCalls = 0;
  const watchedStorage = {
    getItem: (k) => storage.getItem(k),
    setItem: (k, v) => {
      setItemCalls += 1;
      storage.setItem(k, v);
    },
  };
  const enabledChanges = [];
  let fetchCount = 0;

  const controller = createLiveProgressController({
    browser,
    document: doc,
    lifecycle,
    storage: watchedStorage,
    requestClient: {
      async fetch() {
        fetchCount += 1;
        return jsonResponse({
          active: true,
          delegated_total: 0,
          delegated_responded: 0,
          steps: [{ id: "s1", kind: "thinking", summary: "Working..." }],
        });
      },
    },
    getContext: () => ({ authenticated: true, sessionKey: "s-tab", busy: true, serverBusy: true }),
    onEnabledChange: (val) => enabledChanges.push(val),
  });

  controller.sync();
  await flushMicrotasks();
  assert.equal(fetchCount, 1);
  assert.equal(controller.isVisible(), true);

  // Another tab writes "false" to localStorage and the browser dispatches a storage event.
  storage.setItem(LIVE_WORKING_STATUS_STORAGE_KEY, "false");
  browser.dispatchEvent("storage", { key: LIVE_WORKING_STATUS_STORAGE_KEY, newValue: "false" });
  assert.equal(controller.isEnabled(), false);
  assert.equal(controller.isVisible(), false);
  assert.equal(lifecycle.timers.size, 0);
  assert.equal(setItemCalls, 0, "storage event handler must not write back to storage");
  assert.deepEqual(enabledChanges, [false]);

  // Unrelated storage key is ignored.
  browser.dispatchEvent("storage", { key: "other.key", newValue: "true" });
  assert.equal(controller.isEnabled(), false);

  // Other tab turns it back on -> resumes polling immediately.
  storage.setItem(LIVE_WORKING_STATUS_STORAGE_KEY, "true");
  browser.dispatchEvent("storage", { key: LIVE_WORKING_STATUS_STORAGE_KEY, newValue: "true" });
  await flushMicrotasks();
  assert.equal(controller.isEnabled(), true);
  assert.equal(fetchCount, 2);
  assert.equal(controller.isVisible(), true);
  assert.equal(setItemCalls, 0);
  assert.deepEqual(enabledChanges, [false, true]);
});

test("F4: unchanged 2s poll does not rewrite dom.title.textContent inside aria-live header", async () => {
  const { doc, browser } = makeFakeDocument();
  const lifecycle = makeFakeLifecycle();
  const storage = makeMemoryStorage();

  const payloads = [
    {
      active: true,
      delegated_total: 2,
      delegated_responded: 0,
      steps: [{ id: "s1", kind: "thinking", summary: "Waiting on specialists." }],
    },
    {
      active: true,
      delegated_total: 2,
      delegated_responded: 0,
      steps: [{ id: "s1", kind: "thinking", summary: "Waiting on specialists." }],
    },
    {
      active: true,
      delegated_total: 2,
      delegated_responded: 2,
      steps: [{ id: "s1", kind: "thinking", summary: "Ready to synthesize." }],
    },
  ];
  let idx = 0;

  const controller = createLiveProgressController({
    browser,
    document: doc,
    lifecycle,
    storage,
    requestClient: {
      async fetch() {
        return jsonResponse(payloads[Math.min(idx++, payloads.length - 1)]);
      },
    },
    getContext: () => ({ authenticated: true, sessionKey: "s-f4", busy: true, serverBusy: true }),
  });

  controller.sync();
  await flushMicrotasks();

  const root = controller.getElement();
  const titleEl = root.querySelectorAll((n) => n.classList.contains("live-progress-title"))[0];
  assert.equal(titleEl.textContent, "Delegating");

  // Wrap titleEl.textContent setter to count writes across unchanged vs changed polls.
  let titleWrites = 0;
  let backingText = titleEl.textContent;
  Object.defineProperty(titleEl, "textContent", {
    get() {
      return backingText;
    },
    set(val) {
      titleWrites += 1;
      backingText = String(val ?? "");
    },
    configurable: true,
  });

  // Poll 2 has identical title ("Delegating") -> zero textContent writes (F4).
  await lifecycle.runNextTimer();
  await flushMicrotasks();
  assert.equal(titleWrites, 0, "unchanged poll must not mutate dom.title.textContent");

  // Poll 3 transitions title ("Delegating" -> "Synthesizing") -> exactly one write.
  await lifecycle.runNextTimer();
  await flushMicrotasks();
  assert.equal(titleWrites, 1);
  assert.equal(titleEl.textContent, "Synthesizing");
});

test("F6: active=false while busy stays true clears steps and resets followBottom for the next active run", async () => {
  const { doc, browser } = makeFakeDocument({ reducedMotion: true, uiMotion: "off" });
  const lifecycle = makeFakeLifecycle();
  const storage = makeMemoryStorage();

  const payloads = [
    {
      active: true,
      delegated_total: 0,
      delegated_responded: 0,
      steps: [
        { id: "old-1", kind: "thinking", summary: "Run 1 step 1." },
        { id: "old-2", kind: "step", summary: "Run 1 step 2." },
      ],
    },
    {
      active: false,
      delegated_total: 0,
      delegated_responded: 0,
      steps: [],
    },
    {
      active: true,
      delegated_total: 0,
      delegated_responded: 0,
      steps: [{ id: "new-1", kind: "thinking", summary: "Run 2 fresh step." }],
    },
  ];
  let idx = 0;

  const controller = createLiveProgressController({
    browser,
    document: doc,
    lifecycle,
    storage,
    requestClient: {
      async fetch() {
        return jsonResponse(payloads[Math.min(idx++, payloads.length - 1)]);
      },
    },
    getContext: () => ({ authenticated: true, sessionKey: "s-f6", busy: true, serverBusy: true }),
  });

  // Run 1 active -> user scrolls up so followBottom becomes false.
  controller.sync();
  await flushMicrotasks();
  const viewport = controller.getElement().querySelectorAll(
    (n) => n.hasAttribute("data-live-progress-viewport"),
  )[0];
  viewport.clientHeight = 100;
  viewport.scrollHeight = 240;
  viewport.scrollTop = 140;
  viewport.dispatchEvent("scroll");
  viewport.scrollTop = 20;
  viewport.dispatchEvent("scroll");
  assert.equal(controller.getState().followBottom, false);

  // Poll 2 returns active: false while busy stays true -> hides bubble AND resets followBottom=true (F6).
  await lifecycle.runNextTimer();
  await flushMicrotasks();
  assert.equal(controller.isVisible(), false);
  assert.equal(controller.getState().followBottom, true);

  // Poll 3 starts Run 2 active: true -> renders only Run 2 steps and auto-scrolls to bottom.
  viewport.scrollHeight = 260;
  await lifecycle.runNextTimer();
  await flushMicrotasks();
  assert.equal(controller.isVisible(), true);
  assert.equal(controller.getState().followBottom, true);
  assert.equal(viewport.scrollTop, 160);
  const stepTexts = controller.getElement()
    .querySelectorAll((n) => n.hasAttribute("data-step-id"))
    .map((n) => n.textContent);
  assert.deepEqual(stepTexts, ["Run 2 fresh step."]);
});

test("Feature 4(a): client-side LIVE_PROGRESS_MAX_STEPS=30 caps rendered DOM items", async () => {
  assert.equal(LIVE_PROGRESS_MAX_STEPS, 30);
  const { doc, browser } = makeFakeDocument({ reducedMotion: true, uiMotion: "off" });
  const lifecycle = makeFakeLifecycle();
  const storage = makeMemoryStorage();

  const oversizedSteps = Array.from({ length: 55 }, (_, i) => ({
    id: `step-${i}`,
    kind: "step",
    activity_type: "tool_phase",
    stage: "running",
    summary: `Step number ${i}.`,
    created_at: "2026-12-13T04:00:00Z",
  }));

  const controller = createLiveProgressController({
    browser,
    document: doc,
    lifecycle,
    storage,
    requestClient: {
      async fetch() {
        return jsonResponse({
          active: true,
          stage: "running",
          delegated_total: 0,
          delegated_responded: 0,
          source: "activity_collector",
          steps: oversizedSteps,
        });
      },
    },
    getContext: () => ({ authenticated: true, sessionKey: "s-cap", busy: true, serverBusy: true }),
  });

  controller.sync();
  await flushMicrotasks();

  const stepNodes = controller.getElement().querySelectorAll((n) => n.hasAttribute("data-step-id"));
  assert.equal(stepNodes.length, 30);
  assert.equal(stepNodes[0].getAttribute("data-step-id"), "step-25");
  assert.equal(stepNodes[29].getAttribute("data-step-id"), "step-54");
});

test("consecutive streamed thinking chunks coalesce in place with zero delay and split cleanly around tool steps", async () => {
  const { doc, browser } = makeFakeDocument({ reducedMotion: true, uiMotion: "off" });
  const lifecycle = makeFakeLifecycle();
  const storage = makeMemoryStorage();

  const payloads = [
    {
      active: true,
      stage: "running",
      delegated_total: 0,
      delegated_responded: 0,
      source: "activity_collector",
      steps: [
        { id: "t1", kind: "thinking", activity_type: "thinking", stage: "running", summary: "I'm" },
      ],
    },
    {
      active: true,
      stage: "running",
      delegated_total: 0,
      delegated_responded: 0,
      source: "activity_collector",
      steps: [
        { id: "t1", kind: "thinking", activity_type: "thinking", stage: "running", summary: "I'm" },
        { id: "t2", kind: "thinking", activity_type: "thinking", stage: "running", summary: "going to save the PNG locally." },
        { id: "s1", kind: "step", activity_type: "tool_phase", stage: "running", summary: "Researching references." },
        { id: "t3", kind: "thinking", activity_type: "thinking", stage: "running", summary: "I've saved the" },
        { id: "t4", kind: "thinking", activity_type: "thinking", stage: "running", summary: "file and will attach it now." },
      ],
    },
  ];
  let idx = 0;

  const controller = createLiveProgressController({
    browser,
    document: doc,
    lifecycle,
    storage,
    requestClient: {
      async fetch() {
        return jsonResponse(payloads[Math.min(idx++, payloads.length - 1)]);
      },
    },
    getContext: () => ({ authenticated: true, sessionKey: "s-coalesce", busy: true, serverBusy: true }),
  });

  // First poll displays the initial fragment immediately with no delay.
  controller.sync();
  await flushMicrotasks();
  let nodes = controller.getElement().querySelectorAll((n) => n.hasAttribute("data-step-id"));
  assert.equal(nodes.length, 1);
  assert.equal(nodes[0].getAttribute("data-step-id"), "t1");
  assert.equal(nodes[0].textContent, "I'm");
  const initialThinkingNode = nodes[0];

  // Next poll updates the same DOM node in place and starts a fresh thinking node after the tool step.
  await lifecycle.runNextTimer();
  await flushMicrotasks();
  nodes = controller.getElement().querySelectorAll((n) => n.hasAttribute("data-step-id"));
  assert.equal(nodes.length, 3);
  assert.equal(nodes[0], initialThinkingNode);
  assert.equal(nodes[0].getAttribute("data-step-id"), "t1");
  assert.equal(nodes[0].textContent, "I'm going to save the PNG locally.");
  assert.equal(nodes[1].getAttribute("data-step-id"), "s1");
  assert.equal(nodes[1].textContent, "Researching references.");
  assert.equal(nodes[2].getAttribute("data-step-id"), "t3");
  assert.equal(nodes[2].textContent, "I've saved the file and will attach it now.");
});

test("Feature 4(e) & C05: formatWaitElapsed and findActiveWaitingStepId handle minutes/hours, multi-round waits, and skip fallback tp: steps", () => {
  const base = Date.parse("2026-12-13T04:00:00Z");
  assert.equal(formatWaitElapsed("2026-12-13T04:00:00Z", base - 5000), "< 1m");
  assert.equal(formatWaitElapsed("2026-12-13T04:00:00Z", base + 59 * 1000), "< 1m");
  assert.equal(formatWaitElapsed("2026-12-13T04:00:00Z", base + 60 * 1000), "1m");
  assert.equal(formatWaitElapsed("2026-12-13T04:00:00Z", base + 5 * 60 * 1000), "5m");
  assert.equal(formatWaitElapsed("2026-12-13T04:00:00Z", base + 12 * 60 * 1000), "12m");
  assert.equal(formatWaitElapsed("2026-12-13T04:00:00Z", base + 60 * 60 * 1000), "1h 00m");
  assert.equal(formatWaitElapsed("2026-12-13T04:00:00Z", base + 65 * 60 * 1000), "1h 05m");
  assert.equal(formatWaitElapsed("", base), "");
  assert.equal(formatWaitElapsed("not-a-timestamp", base), "");

  // Multi-round delegation: only the active trailing wait is matched.
  assert.equal(
    findActiveWaitingStepId({
      active: true,
      stage: "waiting",
      source: "merged",
      steps: [
        { id: "w1", activityType: "waiting_on_agent", stage: "waiting", createdAt: "2026-12-13T04:00:00Z" },
        { id: "r1", activityType: "resumed", stage: "running", createdAt: "2026-12-13T04:02:00Z" },
        { id: "w2", activityType: "waiting_on_agent", stage: "waiting", createdAt: "2026-12-13T04:03:00Z" },
      ],
    }),
    "w2",
  );

  // Waiting ended by resumed step -> null.
  assert.equal(
    findActiveWaitingStepId({
      active: true,
      stage: "running",
      source: "merged",
      steps: [
        { id: "w1", activityType: "waiting_on_agent", stage: "waiting", createdAt: "2026-12-13T04:00:00Z" },
        { id: "r1", activityType: "resumed", stage: "running", createdAt: "2026-12-13T04:02:00Z" },
      ],
    }),
    null,
  );

  // C05: tasks_progress fallback and tp:* synthesized blocker steps never get a wait timer.
  assert.equal(
    findActiveWaitingStepId({
      active: true,
      stage: "waiting",
      source: "tasks_progress",
      steps: [
        { id: "tp:root-1:blocker", activityType: "waiting_on_agent", stage: "waiting", createdAt: "2026-12-13T04:00:00Z" },
      ],
    }),
    null,
  );
  assert.equal(
    findActiveWaitingStepId({
      active: true,
      stage: "waiting",
      source: "merged",
      steps: [
        { id: "tp:root-1:blocker", activityType: "waiting_on_agent", stage: "waiting", createdAt: "2026-12-13T04:00:00Z" },
      ],
    }),
    null,
  );
});

test("Feature 4(e): active delegation wait line shows 15s elapsed timer outside aria-live=polite and stops on hide/end", async () => {
  const { doc, browser } = makeFakeDocument({ reducedMotion: true, uiMotion: "off" });
  const lifecycle = makeFakeLifecycle();
  const storage = makeMemoryStorage();
  const waitStart = Date.parse("2026-12-13T04:00:00Z");
  let fakeNow = waitStart + 20 * 1000;

  const payloads = [
    {
      active: true,
      stage: "waiting",
      delegated_total: 2,
      delegated_responded: 0,
      source: "merged",
      steps: [
        {
          id: "del-1",
          kind: "delegation",
          activity_type: "delegated",
          stage: "delegating",
          summary: "Delegated task to ResearchAgent.",
          created_at: "2026-12-13T03:59:55Z",
        },
        {
          id: "wait-1",
          kind: "delegation",
          activity_type: "waiting_on_agent",
          stage: "waiting",
          summary: "Waiting on delegated work to complete.",
          created_at: "2026-12-13T04:00:00Z",
        },
      ],
    },
    {
      active: true,
      stage: "running",
      delegated_total: 2,
      delegated_responded: 2,
      source: "merged",
      steps: [
        {
          id: "del-1",
          kind: "delegation",
          activity_type: "delegated",
          stage: "delegating",
          summary: "Delegated task to ResearchAgent.",
          created_at: "2026-12-13T03:59:55Z",
        },
        {
          id: "wait-1",
          kind: "delegation",
          activity_type: "waiting_on_agent",
          stage: "waiting",
          summary: "Waiting on delegated work to complete.",
          created_at: "2026-12-13T04:00:00Z",
        },
        {
          id: "res-1",
          kind: "step",
          activity_type: "resumed",
          stage: "running",
          summary: "Task resumed after a blocking wait.",
          created_at: "2026-12-13T05:06:00Z",
        },
      ],
    },
  ];
  let pollIdx = 0;

  const controller = createLiveProgressController({
    browser,
    document: doc,
    lifecycle,
    storage,
    now: () => fakeNow,
    requestClient: {
      async fetch() {
        return jsonResponse(payloads[Math.min(pollIdx++, payloads.length - 1)]);
      },
    },
    getContext: () => ({ authenticated: true, sessionKey: "s-wait", busy: true, serverBusy: true }),
  });

  controller.sync();
  await flushMicrotasks();

  const root = controller.getElement();
  const stepsList = root.querySelectorAll((n) => n.hasAttribute("data-live-progress-steps"))[0];
  assert.equal(stepsList.getAttribute("aria-live"), "off");
  const elapsedNodes = root.querySelectorAll((n) => n.hasAttribute("data-live-progress-wait-elapsed"));
  assert.equal(elapsedNodes.length, 1);
  assert.equal(elapsedNodes[0].textContent, "< 1m");
  assert.equal(lifecycle.intervals.size, 1);
  assert.equal(Array.from(lifecycle.intervals.values())[0].delay, WAIT_ELAPSED_REFRESH_INTERVAL_MS);

  // Advance clock to 5m and 1h 05m and tick the 15s interval.
  fakeNow = waitStart + 5 * 60 * 1000;
  lifecycle.runIntervals();
  assert.equal(elapsedNodes[0].textContent, "5m");

  fakeNow = waitStart + 65 * 60 * 1000;
  lifecycle.runIntervals();
  assert.equal(elapsedNodes[0].textContent, "1h 05m");

  // Tab hidden stops the interval; tab visible while still waiting restarts it.
  payloads.splice(1, 0, payloads[0]);
  doc.hidden = true;
  doc.dispatchEvent("visibilitychange");
  assert.equal(lifecycle.intervals.size, 0);
  doc.hidden = false;
  doc.dispatchEvent("visibilitychange");
  await flushMicrotasks();
  assert.equal(lifecycle.intervals.size, 1);
  assert.equal(root.querySelectorAll((n) => n.hasAttribute("data-live-progress-wait-elapsed")).length, 1);

  // Next poll returns resumed -> elapsed badge removed & interval stopped.
  await lifecycle.runNextTimer();
  await flushMicrotasks();
  assert.equal(root.querySelectorAll((n) => n.hasAttribute("data-live-progress-wait-elapsed")).length, 0);
  assert.equal(lifecycle.intervals.size, 0);
});

test("C12: wait elapsed timer stops cleanly when active becomes false or the user switches threads", async () => {
  const { doc, browser } = makeFakeDocument({ reducedMotion: true, uiMotion: "off" });
  const lifecycle = makeFakeLifecycle();
  const storage = makeMemoryStorage();
  const waitStart = Date.parse("2026-12-13T04:00:00Z");
  const waitingPayload = {
    active: true,
    stage: "waiting",
    delegated_total: 1,
    delegated_responded: 0,
    source: "merged",
    steps: [
      {
        id: "wait-c12",
        kind: "delegation",
        activity_type: "waiting_on_agent",
        stage: "waiting",
        summary: "Waiting on delegated work to complete.",
        created_at: "2026-12-13T04:00:00Z",
      },
    ],
  };
  let nextPayload = waitingPayload;
  let sessionKey = "s-wait-a";

  const controller = createLiveProgressController({
    browser,
    document: doc,
    lifecycle,
    storage,
    now: () => waitStart + 120 * 1000,
    requestClient: {
      async fetch() {
        return jsonResponse(nextPayload);
      },
    },
    getContext: () => ({ authenticated: true, sessionKey, busy: true, serverBusy: true }),
  });

  // 1) Active wait starts interval; active=false hides bubble and stops interval.
  controller.sync();
  await flushMicrotasks();
  assert.equal(controller.isVisible(), true);
  assert.equal(lifecycle.intervals.size, 1);

  nextPayload = { active: false, delegated_total: 0, delegated_responded: 0, steps: [] };
  await lifecycle.runNextTimer();
  await flushMicrotasks();
  assert.equal(controller.isVisible(), false);
  assert.equal(lifecycle.intervals.size, 0);

  // 2) Active wait resumes; switching to another thread clears interval and elapsed node.
  nextPayload = waitingPayload;
  await lifecycle.runNextTimer();
  await flushMicrotasks();
  assert.equal(controller.isVisible(), true);
  assert.equal(lifecycle.intervals.size, 1);

  sessionKey = "s-wait-b";
  nextPayload = { active: false, delegated_total: 0, delegated_responded: 0, steps: [] };
  controller.sync();
  assert.equal(controller.isVisible(), false);
  assert.equal(lifecycle.intervals.size, 0);
  await flushMicrotasks();
  assert.equal(lifecycle.intervals.size, 0);
});

test("Feature 4(b): styles.css widens .live-progress-bubble by 10% to min(814px, 92%)", () => {
  const css = readFileSync(
    new URL("../assistant_gateway/onboarding_web/assets/styles.css", import.meta.url),
    "utf8",
  );
  assert.match(
    css,
    /\.live-progress-bubble\s*\{[^}]*width:\s*min\(814px,\s*92%\);[^}]*max-width:\s*min\(875px,\s*92%\);/s,
  );
  assert.match(css, /\.live-progress-step-elapsed\s*\{[^}]*font-variant-numeric:\s*tabular-nums;/s);
});
