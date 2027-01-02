import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import vm from "node:vm";

import {
  bindTablistKeys,
  setStatusLine,
} from "../assistant_gateway/onboarding_web/assets/settings_support.mjs";
import { validateTeamIdInput } from "../assistant_gateway/onboarding_web/assets/app_model_setup.mjs";
import { createFinalization } from "../assistant_gateway/onboarding_web/assets/app_finalization.mjs";
import {
  createRuntimeViews,
  formatLocalDatetimeInput,
} from "../assistant_gateway/onboarding_web/assets/chat_runtime_views.mjs";
import {
  answer,
  byTag,
  fakeBrowser,
  jsonResponse,
  openRequests,
  settle,
  withElements,
} from "./settings_fake_dom.mjs";

const ASSET = name => readFileSync(new URL(`../assistant_gateway/onboarding_web/assets/${name}`, import.meta.url), "utf8");

test("setStatusLine switches between role=alert for errors and polite role=status otherwise", () => {
  const { document } = fakeBrowser();
  const node = document.createElement("p");

  setStatusLine(node, "Saved changes.", false);
  assert.equal(node.hidden, false);
  assert.equal(node.classList.contains("is-error"), false);
  assert.equal(node.getAttribute("role"), "status");
  assert.equal(node.getAttribute("aria-live"), "polite");

  setStatusLine(node, "Could not save changes.", true);
  assert.equal(node.hidden, false);
  assert.equal(node.classList.contains("is-error"), true);
  assert.equal(node.getAttribute("role"), "alert");
  assert.equal(node.getAttribute("aria-live"), null);

  setStatusLine(node, "", false);
  assert.equal(node.hidden, true);
  assert.equal(node.getAttribute("role"), "status");
});

test("bindTablistKeys navigates horizontal, vertical, and responsive tablists and skips hidden/disabled tabs", () => {
  const { document } = fakeBrowser();
  const clicked = [];
  const makeTab = label => {
    const btn = document.createElement("button");
    btn.textContent = label;
    btn.addEventListener("click", () => clicked.push(label));
    return btn;
  };
  const tabs = [makeTab("First"), makeTab("Hidden"), makeTab("Disabled"), makeTab("Last")];
  tabs[1].hidden = true;
  tabs[2].disabled = true;
  bindTablistKeys(tabs, { orientation: "both" });

  const sendKey = (target, key) => {
    const event = Object.assign(new Event("keydown", { cancelable: true }), { key });
    target.dispatchEvent(event);
    return event;
  };

  tabs[0].focus();
  assert.equal(sendKey(tabs[0], "ArrowRight").defaultPrevented, true);
  assert.equal(document.activeElement, tabs[3]);
  assert.deepEqual(clicked, ["Last"]);

  assert.equal(sendKey(tabs[3], "ArrowDown").defaultPrevented, true);
  assert.equal(document.activeElement, tabs[0]);
  assert.deepEqual(clicked, ["Last", "First"]);

  assert.equal(sendKey(tabs[0], "End").defaultPrevented, true);
  assert.equal(document.activeElement, tabs[3]);

  assert.equal(sendKey(tabs[3], "Home").defaultPrevented, true);
  assert.equal(document.activeElement, tabs[0]);
});

test("validateTeamIdInput enforces Protocol 1.0 team id length and characters inline", () => {
  assert.equal(validateTeamIdInput(""), "");
  assert.equal(validateTeamIdInput("team_lisa"), "");
  assert.equal(validateTeamIdInput("a".repeat(24)), "");
  assert.match(validateTeamIdInput("a".repeat(25)), /25 characters long.*at most 24/);
  assert.match(validateTeamIdInput("_leading"), /start with a letter or digit/);
  assert.match(validateTeamIdInput("has spaces"), /only letters, digits/);
});

test("onboarding skills repository summary pluralizes correctly", () => {
  const finalization = createFinalization({
    finalizationState: {},
    sharedState: { state: {} },
    operations: {},
    lifecycle: { listen() {}, timeout() {} },
    requestClient: { fetch() {} },
  });
  assert.equal(
    finalization.summarizeSkillsRepositoryCompletion([{ url: "https://github.com/a/b", ok: true, copied: 2 }]),
    "Imported skills from 1 skills repository.",
  );
  assert.equal(
    finalization.summarizeSkillsRepositoryCompletion([
      { url: "https://github.com/a/b", ok: true, copied: 2 },
      { url: "https://github.com/c/d", ok: true, copied: 1 },
    ]),
    "Imported skills from 2 skills repositories.",
  );
});

test("formatLocalDatetimeInput uses browser local wall time and schedule pause rejects past times", async () => {
  const sample = new Date(2026, 4, 9, 7, 5, 0, 0);
  assert.equal(formatLocalDatetimeInput(sample), "2026-05-09T07:05");

  const { browser, document, requests } = fakeBrowser();
  const prevDoc = globalThis.document;
  const prevWin = globalThis.window;
  globalThis.document = document;
  globalThis.window = browser;
  try {
    const status = document.createElement("p");
    const content = document.createElement("div");
    const updatedAt = document.createElement("span");
    const refresh = document.createElement("button");
    const views = createRuntimeViews({
      runtime_viewsState: {
        objectivesStatus: status,
        objectivesRefresh: refresh,
        runtimeObjectivesTab: document.createElement("button"),
        runtimeSchedulesTab: document.createElement("button"),
        runtimeMcpTab: document.createElement("button"),
      },
      sharedState: {
        authSessionActive: true,
        runtimeControlsCsrfToken: "csrf-1",
        runtimeControlsSessionKey: "sess-1",
        runtimeControlsView: "schedules",
        runtimeControlSnapshots: new Map(),
        objectivesContent: content,
        objectivesUpdatedAt: updatedAt,
        objectivesSnapshotSignature: "",
      },
      operations: {
        uiElement(tag, className, textValue) {
          const el = document.createElement(tag);
          el.dataset = {};
          if (className) el.className = className;
          if (typeof textValue === "string") el.textContent = textValue;
          return el;
        },
        timestampElement() { return null; },
        formatShortLocalTimestamp: v => v,
        parseApiResponse: async r => r.json(),
      },
      lifecycle: {
        listen(target, type, fn) { target.addEventListener(type, fn); },
        timeout: fn => browser.setTimeout(fn, 0),
      },
      requestClient: { fetch: browser.fetch },
    });

    const card = views.scheduleCard({
      schedule_id: "sched_1",
      schedule_name: "Morning brief",
      enabled: true,
      action_type: "task",
      management_class: "user",
      worker_assignment: { agent_type: "TeamArchitect", automatic_creation: "default_policy" },
      available_actions: ["pause"],
    });
    const pauseInput = card.querySelector("input");
    const pauseButton = card.querySelector("button");
    assert.match(pauseInput.value, /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}$/);
    assert.match(pauseInput.min, /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}$/);

    // Set a past local timestamp and verify no API call is made and an alert is raised.
    pauseInput.value = "2000-01-01T00:00";
    pauseButton.click();
    await settle();
    assert.equal(requests.length, 0);
    assert.equal(status.getAttribute("role"), "alert");
    assert.match(status.textContent, /in the future/);
  } finally {
    globalThis.document = prevDoc;
    globalThis.window = prevWin;
  }
});

test("workspace_browser supports WAI-ARIA tree arrow navigation, aria-selected, and download hint", async () => {
  const script = ASSET("workspace_browser.js");
  const { browser, document, requests } = fakeBrowser();
  const patchClosest = el => {
    if (!el.style) {
      el.style = { setProperty() {}, removeProperty() {} };
    }
    if (!el.closest) {
      el.closest = selector => {
        for (let cur = el; cur; cur = cur.parentNode) {
          if (selector === '[role="treeitem"]' && cur.getAttribute("role") === "treeitem") return cur;
          if (cur.matches && cur.matches(selector)) return cur;
        }
        return null;
      };
    }
    Object.defineProperty(el, "parentElement", {
      configurable: true,
      get() { return this.parentNode; },
    });
    return el;
  };
  const origCreate = document.createElement.bind(document);
  document.createElement = tag => patchClosest(origCreate(tag));
  document.createElementNS = (_ns, tag) => patchClosest(origCreate(tag));
  browser.addEventListener = () => {};

  const context = { window: browser, document };
  vm.runInNewContext(script, context);

  const tree = document.createElement("div");
  const viewer = document.createElement("div");
  const viewerTitle = document.createElement("h2");
  const viewerMeta = document.createElement("p");
  const viewerTools = document.createElement("div");
  const itemActions = document.createElement("div");
  const status = document.createElement("p");
  const refreshButton = document.createElement("button");
  document.body.append(tree, viewer, viewerTitle, viewerMeta, viewerTools, itemActions, status, refreshButton);

  const controller = browser.UAWorkspaceBrowser.create({
    tree, viewer, viewerTitle, viewerMeta, viewerTools, itemActions, status, refreshButton,
    markdownRenderer: { render: value => value },
  });

  const loadPromise = controller.load();
  await answer(requests, "/api/web-chat/workspace?path=", jsonResponse({
    entries: [
      { path: "team", name: "team", kind: "directory" },
      { path: "archive.bin", name: "archive.bin", kind: "file", size_bytes: 512 },
    ],
  }));
  await loadPromise;

  const rows = () => tree.querySelectorAll(".workspace-tree-row");
  assert.equal(rows().length, 2);
  const folderRow = rows()[0];
  const fileRow = rows()[1];
  const key = (target, name) => {
    const ev = Object.assign(new Event("keydown", { bubbles: true, cancelable: true }), { key: name });
    Object.defineProperty(ev, "target", { value: target });
    tree.dispatchEvent(ev);
    return ev;
  };

  folderRow.focus();
  key(folderRow, "ArrowDown");
  assert.equal(document.activeElement, fileRow);

  key(fileRow, "ArrowUp");
  assert.equal(document.activeElement, folderRow);

  // ArrowRight expands collapsed folder.
  key(folderRow, "ArrowRight");
  await answer(requests, "/api/web-chat/workspace?path=team", jsonResponse({
    entries: [{ path: "team/notes.bin", name: "notes.bin", kind: "file", size_bytes: 64 }],
  }));
  await settle();
  assert.equal(folderRow.getAttribute("aria-expanded"), "true");
  assert.equal(folderRow.closest('[role="treeitem"]').getAttribute("aria-selected"), "true");

  // ArrowRight on expanded folder moves into first child; ArrowLeft returns to parent.
  key(folderRow, "ArrowRight");
  const childRow = rows()[1];
  assert.equal(document.activeElement, childRow);
  key(childRow, "ArrowLeft");
  assert.equal(document.activeElement, folderRow);

  // Selecting an unpreviewable binary file points the user to Download above.
  fileRow.click();
  await answer(requests, "/api/web-chat/workspace/file?path=archive.bin", jsonResponse({
    path: "archive.bin", name: "archive.bin", size_bytes: 512, preview_kind: "unsupported",
  }));
  await settle();
  assert.equal(fileRow.closest('[role="treeitem"]').getAttribute("aria-selected"), "true");
  assert.equal(folderRow.closest('[role="treeitem"]').getAttribute("aria-selected"), "false");
  assert.match(viewer.textContent, /Use Download above/);
});

test("config-editor tracks unsaved changes, saves on Ctrl+S, and guards Reload when dirty", async () => {
  const script = ASSET("config-editor.js");
  const html = ASSET("config_editor.html");
  const { browser, document, requests } = fakeBrowser();
  const ids = [...script.matchAll(/document.getElementById\("([^"]+)"\)/g)].map(match => match[1]);
  for (const id of ids) {
    assert.ok(html.includes(`id="${id}"`), `config_editor.html must contain #${id}`);
  }
  const nodes = withElements(document, ids.map(id => [id]));
  for (const id of ["config-editor-highlight", "config-editor-backups"]) {
    Object.defineProperty(nodes[id], "innerHTML", {
      set(value) { this.html = value; this.replaceChildren(); },
      get() { return this.html || ""; },
    });
  }
  vm.runInNewContext(script, { window: browser, document });
  await answer(requests, "/api/web-chat/settings", jsonResponse({}));
  await answer(requests, "/api/config-editor/config", jsonResponse({ content: "a: 1\n", revision: "r1" }));

  assert.equal(nodes["config-editor-dirty"].hidden, true);
  nodes["config-editor-yaml"].value = "a: 2\n";
  nodes["config-editor-yaml"].dispatchEvent(new Event("input"));
  assert.equal(nodes["config-editor-dirty"].hidden, false);

  // First Reload click while dirty asks for confirmation instead of discarding edits.
  nodes["config-editor-reload"].click();
  await settle();
  assert.equal(openRequests(requests).length, 0);
  assert.equal(nodes["config-editor-reload"].textContent, "Discard changes & reload");

  // Ctrl+S saves immediately and clears the unsaved indicator.
  const saveKey = Object.assign(new Event("keydown", { cancelable: true }), { key: "s", ctrlKey: true });
  nodes["config-editor-yaml"].dispatchEvent(saveKey);
  assert.equal(saveKey.defaultPrevented, true);
  await settle();
  assert.equal(openRequests(requests)[0].method, "PUT");
  await answer(requests, "/api/config-editor/config", jsonResponse({ revision: "r2", backups: [] }));
  assert.equal(nodes["config-editor-dirty"].hidden, true);
  assert.equal(nodes["config-editor-reload"].textContent, "Reload");
});

test("team_review shows actionable reload recovery without token, marks dirty edits, and shows empty filter state", async () => {
  const html = readFileSync(new URL("../team_transfer/review_assets/review.html", import.meta.url), "utf8");
  const script = ASSET("team_review.js");

  // 1. Missing token (browser refresh): no network call, clear role=alert recovery message.
  {
    const env = fakeBrowser();
    const nodes = withElements(env.document, [...html.matchAll(/\sid="([^"]+)"/g)].map(m => [m[1]]));
    env.document.documentElement = { dataset: { colorMode: "dark" } };
    vm.runInNewContext(script, {
      document: env.document, fetch: env.browser.fetch, window: {},
      location: { hash: "", pathname: "/" }, history: { replaceState() {} },
    });
    await settle();
    assert.equal(env.requests.length, 0);
    assert.equal(nodes.status.getAttribute("role"), "alert");
    assert.equal(nodes.status.classList.contains("is-error"), true);
    assert.match(nodes.status.textContent, /review link can only be opened once/i);
  }

  // 2. Dirty edit tracking, schedule confirmation summary, and empty filter state.
  {
    const env = fakeBrowser();
    const nodes = withElements(env.document, [...html.matchAll(/\sid="([^"]+)"/g)].map(m => [m[1]]));
    env.document.documentElement = { dataset: { colorMode: "dark" } };
    vm.runInNewContext(script, {
      document: env.document, fetch: env.browser.fetch, window: {},
      location: { hash: "#tok", pathname: "/" }, history: { replaceState() {} },
    });
    await answer(env.requests, "/api/review", jsonResponse({
      team_id: "team_a", target_root: "/tmp/new", review_directory: "/tmp/review",
      records: [{ section: "schedules", key: "daily", selected: true, text: "every day", details: {} }],
    }));

    assert.match(nodes.count.textContent, /1 selected schedule needs confirmation/);
    const details = nodes.records.querySelector(".review-record");
    assert.equal(details.classList.contains("is-needs-confirm"), true);

    const textarea = nodes.records.querySelector("textarea");
    textarea.value = "every week";
    textarea.dispatchEvent(new Event("input"));
    assert.equal(details.classList.contains("is-dirty"), true);
    assert.match(nodes.count.textContent, /1 with unsaved edits/);

    // Filter with no match displays a helpful empty-state message instead of blank space.
    nodes.filter.value = "does-not-exist";
    nodes.filter.dispatchEvent(new Event("input"));
    assert.match(nodes.records.textContent, /No records match your filter/);
  }
});

test("static HTML/CSS/JS usability contracts remain intact across onboarding, chat, and workflows", () => {
  const appJs = ASSET("app.js");
  const modelSetupJs = ASSET("app_model_setup.mjs");
  const chatHtml = ASSET("chat.html");
  const workflowHtml = ASSET("workflow.html");
  const workflowCss = ASSET("workflow.css");
  const stylesCss = ASSET("styles.css");

  assert.doesNotMatch(appJs, /Communication Chanels/);
  assert.match(appJs, /Communication Channels/);
  assert.doesNotMatch(appJs, /"Keep current values",\s*"Mention only"/);
  assert.doesNotMatch(modelSetupJs, /Login via OpenAI/);

  assert.match(chatHtml, /id="chat-auth-error"[^>]*role="alert"/);
  assert.match(chatHtml, /id="composer-shortcut-hint"/);
  assert.match(chatHtml, /class="runtime-control-tabs"[^>]*role="tablist"/);
  assert.match(chatHtml, /id="runtime-objectives-tab"[^>]*role="tab"/);

  assert.match(workflowHtml, /src="\/action_feedback\.js"/);
  assert.match(workflowHtml, /class="button danger" id="workflow-deny-all"/);
  assert.match(workflowCss, /#workflow-info-text\s*\{\s*white-space:\s*pre-line;\s*\}/);

  assert.doesNotMatch(stylesCss, /\.start-option\.is-disabled\s*\{[^}]*opacity:\s*0\./);
  assert.doesNotMatch(stylesCss, /\.voice-card\.is-disabled \.voice-mode-row\s*\{[^}]*opacity:\s*0\./);
  assert.doesNotMatch(stylesCss, /\.preference-card\.is-disabled \.preferences-grid\s*\{[^}]*opacity:\s*0\./);
});
