/**
 * Usability flows of the `/knowledge` workspace: finding pages (sidebar search,
 * quick switcher), keyboard shortcuts and their hints, saving in the editor,
 * the narrow-screen navigation drawer, and recovery from empty or failed states.
 */
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { JSDOM } from "jsdom";
import createDOMPurify from "dompurify";
import React, { act } from "react";
import { createServer as createViteServer } from "vite";

import { getAskSendShortcut } from "../src/workspace/askState.mjs";
import { disarmOnLeave } from "../src/workspace/focus.mjs";
import {
  DEFAULT_PREFERENCES,
  NARROW_LAYOUT_MEDIA_QUERY,
  isNarrowLayout,
  spaceLabel,
} from "../src/workspace/preferences.mjs";
import {
  SHORTCUT_KEYS,
  WORKSPACE_SHORTCUTS,
  ariaKeyShortcut,
  formatShortcut,
  handleWorkspaceKeydown,
  isSaveShortcut,
} from "../src/workspace/shortcuts.mjs";

const TESTS_DIR = path.dirname(fileURLToPath(import.meta.url));
const UI_DIR = path.resolve(TESTS_DIR, "..");
const WORKSPACE_CSS_PATH = path.join(UI_DIR, "src", "styles", "workspace.css");
const dompurify = createDOMPurify(new JSDOM("").window);

const COMPONENT_MODULES = {
  KnowledgeApp: "/src/App.jsx",
  ArticleReader: "/src/components/ArticleReader.jsx",
  CommandPalette: "/src/components/CommandPalette.jsx",
  PageEditorShell: "/src/components/PageEditorShell.jsx",
  RevisionDiffView: "/src/components/RevisionDiffView.jsx",
  ShortcutsDialog: "/src/components/ShortcutsDialog.jsx",
  Sidebar: "/src/components/Sidebar.jsx",
  WikiHealthView: "/src/components/WikiHealthView.jsx",
};

async function loadComponents(names) {
  const vite = await createViteServer({
    root: UI_DIR,
    logLevel: "silent",
    server: { middlewareMode: true, hmr: false, ws: false },
    appType: "custom",
    optimizeDeps: { noDiscovery: true },
  });
  const loaded = { vite };
  for (const name of names) {
    loaded[name] = (await vite.ssrLoadModule(COMPONENT_MODULES[name]))[name];
  }
  return loaded;
}

function installJsdomGlobals() {
  const dom = new JSDOM('<!doctype html><html><body><div id="root"></div></body></html>', {
    url: "http://127.0.0.1/knowledge",
  });
  const names = [
    "window",
    "document",
    "HTMLElement",
    "Node",
    "Event",
    "MouseEvent",
    "KeyboardEvent",
    "CustomEvent",
  ];
  const prev = { navigator: globalThis.navigator, IS_REACT_ACT_ENVIRONMENT: globalThis.IS_REACT_ACT_ENVIRONMENT };
  for (const name of names) prev[name] = globalThis[name];
  globalThis.window = dom.window;
  globalThis.document = dom.window.document;
  Object.defineProperty(globalThis, "navigator", { value: dom.window.navigator, configurable: true });
  for (const name of names.slice(2)) globalThis[name] = dom.window[name];
  globalThis.IS_REACT_ACT_ENVIRONMENT = true;
  dom.window.HTMLElement.prototype.scrollIntoView = function scrollIntoView() {};
  return {
    dom,
    doc: dom.window.document,
    rootEl: dom.window.document.getElementById("root"),
    cleanup() {
      for (const [k, v] of Object.entries(prev)) {
        if (k === "navigator") {
          Object.defineProperty(globalThis, "navigator", { value: v, configurable: true });
        } else if (v === undefined) {
          delete globalThis[k];
        } else {
          globalThis[k] = v;
        }
      }
      dom.window.close();
    },
  };
}

function sleep(ms) {
  return new Promise(resolve => setTimeout(resolve, ms));
}

/** Types into a React-controlled input the way a browser does. */
function typeInto(input, value) {
  const proto = Object.getPrototypeOf(input);
  Object.getOwnPropertyDescriptor(proto, "value").set.call(input, value);
  input.dispatchEvent(new input.ownerDocument.defaultView.Event("input", { bubbles: true }));
}

function keydown(target, init) {
  const win = target.ownerDocument?.defaultView || target;
  const event = new win.KeyboardEvent("keydown", { bubbles: true, cancelable: true, ...init });
  target.dispatchEvent(event);
  return event;
}

function fakeKey(key, target, extra = {}) {
  return {
    key,
    target,
    defaultPrevented: false,
    preventDefault() {
      this.defaultPrevented = true;
    },
    ...extra,
  };
}

test("shortcut hints name the keys of the person's own platform from one shared list", () => {
  assert.equal(formatShortcut(SHORTCUT_KEYS.palette, "MacIntel"), "⌘K");
  assert.equal(formatShortcut(SHORTCUT_KEYS.palette, "Win32"), "Ctrl+K");
  assert.equal(formatShortcut(SHORTCUT_KEYS.ask, "iPhone"), "⌘J");
  assert.equal(formatShortcut(SHORTCUT_KEYS.ask, "Linux x86_64"), "Ctrl+J");
  assert.equal(formatShortcut(SHORTCUT_KEYS.search, "MacIntel"), "/");
  assert.equal(ariaKeyShortcut(SHORTCUT_KEYS.save, "MacIntel"), "Meta+S");
  assert.equal(ariaKeyShortcut(SHORTCUT_KEYS.save, "Win32"), "Control+S");

  // The Ask composer's send badge and the shortcut list agree on both platforms.
  for (const platform of ["MacIntel", "Win32"]) {
    assert.equal(formatShortcut(SHORTCUT_KEYS.askSend, platform), getAskSendShortcut(platform).badgeLabel);
  }

  const ids = WORKSPACE_SHORTCUTS.map(item => item.id);
  assert.equal(new Set(ids).size, ids.length, "Shortcut ids must be unique");
  for (const id of Object.keys(SHORTCUT_KEYS)) {
    assert.ok(ids.includes(id), `Shortcut dialog must list "${id}"`);
  }
  assert.deepEqual(
    WORKSPACE_SHORTCUTS.filter(item => item.singleKey).map(item => item.id).sort(),
    ["help", "search", "sidebar", "width"],
  );
});

test("/ focuses search, ? lists shortcuts, Escape closes the drawer first, and Cmd/Ctrl+S is the only save chord", () => {
  const dom = new JSDOM('<body><p id="para">Text</p><input id="field" /></body>');
  const para = dom.window.document.getElementById("para");
  const field = dom.window.document.getElementById("field");
  const calls = [];
  const handlers = {
    onFocusSearch: () => calls.push("search"),
    onShowShortcuts: () => calls.push("help"),
    onCloseNavDrawer: () => calls.push("close-drawer"),
    onClosePrefs: () => calls.push("close-prefs"),
    onCloseDesign: () => calls.push("close-design"),
    onMinimizeAsk: () => calls.push("minimize-ask"),
    onTogglePalette: () => calls.push("palette"),
    onCycleWidth: () => calls.push("width"),
  };

  const slash = fakeKey("/", para);
  assert.equal(handleWorkspaceKeydown(slash, handlers), "focus-search");
  assert.equal(slash.defaultPrevented, true, "/ must not also start the browser's find-as-you-type");
  assert.equal(handleWorkspaceKeydown(fakeKey("?", para, { shiftKey: true }), handlers), "show-shortcuts");
  assert.deepEqual(calls, ["search", "help"]);

  // Typing "/" or "?" in a field is text, not a shortcut.
  calls.length = 0;
  assert.equal(handleWorkspaceKeydown(fakeKey("/", field), handlers), null);
  assert.equal(handleWorkspaceKeydown(fakeKey("?", field), handlers), null);
  // The Single-key shortcuts preference and open panels turn both off.
  assert.equal(handleWorkspaceKeydown(fakeKey("/", para), { ...handlers, singleKeyShortcuts: false }), null);
  assert.equal(handleWorkspaceKeydown(fakeKey("?", para), { ...handlers, prefsOpen: true }), null);
  assert.deepEqual(calls, []);

  // Escape closes the navigation drawer before the Design panel or Ask, but after Reading preferences.
  const drawerState = { ...handlers, navDrawerOpen: true, designOpen: true, askOpen: true };
  assert.equal(handleWorkspaceKeydown(fakeKey("Escape", para), drawerState), "close-nav-drawer");
  assert.equal(handleWorkspaceKeydown(fakeKey("Escape", field), drawerState), "close-nav-drawer");
  assert.equal(
    handleWorkspaceKeydown(fakeKey("Escape", para), { ...drawerState, prefsOpen: true }),
    "close-prefs",
  );

  // While the shortcut dialog is open it owns the keyboard: Escape closes it (never Ask
  // behind it), other keys do nothing, and Cmd/Ctrl+K still switches to the quick switcher.
  calls.length = 0;
  const dialogState = {
    ...handlers,
    shortcutsOpen: true,
    askOpen: true,
    onCloseShortcuts: () => calls.push("close-shortcuts"),
  };
  assert.equal(handleWorkspaceKeydown(fakeKey("w", para), dialogState), null);
  assert.equal(handleWorkspaceKeydown(fakeKey("Escape", para), dialogState), "close-shortcuts");
  assert.equal(handleWorkspaceKeydown(fakeKey("k", para, { ctrlKey: true }), dialogState), "toggle-palette");
  assert.deepEqual(calls, ["close-shortcuts", "palette"]);

  assert.equal(isSaveShortcut({ key: "s", ctrlKey: true }), true);
  assert.equal(isSaveShortcut({ key: "S", metaKey: true }), true);
  assert.equal(isSaveShortcut({ key: "s" }), false);
  assert.equal(isSaveShortcut({ key: "s", ctrlKey: true, shiftKey: true }), false, "Save As stays the browser's");
  assert.equal(isSaveShortcut({ key: "s", ctrlKey: true, altKey: true }), false);
  assert.equal(isSaveShortcut({ key: "s", ctrlKey: true, repeat: true }), false);
  assert.equal(isSaveShortcut({ key: "s", ctrlKey: true, defaultPrevented: true }), false);
});

test("Sidebar search clears in one step, keeps rows while loading, and every empty list offers a way forward", async () => {
  const { vite, Sidebar } = await loadComponents(["Sidebar"]);
  const env = installJsdomGlobals();
  try {
    const { createRoot } = await import("react-dom/client");
    const root = createRoot(env.rootEl);
    const calls = [];
    const base = {
      assistantName: "Nova",
      view: "article",
      space: "team",
      status: "active",
      query: "",
      pages: [],
      total: 0,
      offset: 0,
      loadingList: false,
      listError: "",
      selectedSlug: "home",
      pendingProposals: 0,
      exportBusy: false,
      exportNotice: "",
      onSelectView: () => {},
      onSelectSpace: () => {},
      onChangeStatus: next => calls.push(["status", next]),
      onChangeQuery: next => calls.push(["query", next]),
      onChangeOffset: next => calls.push(["offset", next]),
      onSelectPage: () => {},
      onNewPage: () => calls.push(["new-page"]),
      onOpenPalette: () => {},
      onDownloadExport: () => {},
    };
    const render = async props => {
      calls.length = 0;
      await act(async () => {
        root.render(React.createElement(Sidebar, { ...base, ...props }));
      });
    };
    const q = sel => env.rootEl.querySelector(sel);
    const rows = count =>
      Array.from({ length: count }, (_, i) => ({ space: "team", page: `page-${i}`, title: `Page ${i}` }));

    // Empty space: say so and offer to create the first page; no "0–0 of 0" pager.
    await render({});
    assert.equal(q('[data-testid="sidebar-empty"] p').textContent, "No pages in Team yet.");
    assert.equal(q('[data-testid="sidebar-empty-action"]').textContent, "Create the first page");
    await act(async () => q('[data-testid="sidebar-empty-action"]').click());
    assert.deepEqual(calls, [["new-page"]]);
    assert.equal(q(".kb-dir-pager"), null);
    assert.equal(q('[data-testid="sidebar-search"]').getAttribute("placeholder"), "Search Team pages…");
    assert.equal(q('[data-testid="open-palette-btn"] kbd').textContent, formatShortcut(SHORTCUT_KEYS.palette));

    // No archived pages: offer to go back to current pages.
    await render({ status: "archived", space: "personal" });
    assert.equal(q('[data-testid="sidebar-empty"] p').textContent, "No archived pages in Personal.");
    await act(async () => q('[data-testid="sidebar-empty-action"]').click());
    assert.deepEqual(calls, [["status", "active"]]);

    // A search with no match names the search and offers to clear it.
    await render({ query: "rollback" });
    assert.equal(
      q('[data-testid="sidebar-empty"] p').textContent,
      "No current Team pages match “rollback”.",
    );
    await act(async () => q('[data-testid="sidebar-empty-action"]').click());
    assert.deepEqual(calls, [["query", ""]]);
    assert.equal(env.doc.activeElement, q('[data-testid="sidebar-search"]'));

    // The clear button and Escape both empty the box; Escape on an empty box is left for the workspace.
    await render({ query: "rollback" });
    assert.equal(q(".kb-search-key"), null, "The / hint gives way to the clear button while text is typed");
    await act(async () => q('[data-testid="sidebar-search-clear"]').click());
    assert.deepEqual(calls, [["query", ""]]);
    calls.length = 0;
    let escape;
    await act(async () => {
      escape = keydown(q('[data-testid="sidebar-search"]'), { key: "Escape" });
    });
    assert.equal(escape.defaultPrevented, true);
    assert.deepEqual(calls, [["query", ""]]);
    await render({ query: "" });
    assert.equal(q('[data-testid="sidebar-search-clear"]'), null);
    assert.ok(q(".kb-search-key"));
    await act(async () => {
      escape = keydown(q('[data-testid="sidebar-search"]'), { key: "Escape" });
    });
    assert.equal(escape.defaultPrevented, false);
    assert.deepEqual(calls, []);

    // One screenful: a plain count, no Prev/Next.
    await render({ pages: rows(3), total: 3 });
    assert.equal(q('[data-testid="sidebar-count"]').textContent, "3 pages");
    assert.equal(q(".kb-dir-pager button"), null);
    await render({ pages: rows(1), total: 1, query: "page" });
    assert.equal(q('[data-testid="sidebar-count"]').textContent, "1 match");

    // More than one screenful: a range with labelled Prev/Next.
    await render({ pages: rows(20), total: 57, offset: 20 });
    assert.equal(q('[data-testid="sidebar-count"]').textContent, "21–40 of 57");
    const [prevBtn, nextBtn] = env.rootEl.querySelectorAll(".kb-dir-pager button");
    assert.equal(prevBtn.getAttribute("aria-label"), "Previous pages");
    assert.equal(nextBtn.getAttribute("aria-label"), "Next pages");
    await act(async () => nextBtn.click());
    assert.deepEqual(calls, [["offset", 40]]);

    // While a search loads, the rows already shown stay (dimmed); only a first load shows "Loading pages…".
    await render({ pages: rows(3), total: 3, loadingList: true, query: "pa" });
    const list = q(".kb-dir-list");
    assert.equal(list.getAttribute("aria-busy"), "true");
    assert.ok(list.classList.contains("is-refreshing"));
    assert.equal(list.querySelectorAll(".kb-dir-item").length, 3);
    assert.doesNotMatch(list.textContent, /Loading pages/);
    await render({ loadingList: true });
    assert.match(q(".kb-dir-list").textContent, /Loading pages…/);
    assert.equal(q(".kb-dir-list").classList.contains("is-refreshing"), false);

    // The drawer's own Close button exists only when the sidebar is shown as a drawer.
    assert.equal(q('[data-testid="nav-drawer-close-btn"]'), null);
    await render({ onCloseDrawer: () => calls.push(["close-drawer"]) });
    await act(async () => q('[data-testid="nav-drawer-close-btn"]').click());
    assert.deepEqual(calls, [["close-drawer"]]);

    await act(async () => root.unmount());
  } finally {
    env.cleanup();
    await vite.close();
  }
});

test("Quick switcher groups pages and actions, keeps actions in reach, and creates the page that was typed", async () => {
  const { vite, CommandPalette } = await loadComponents(["CommandPalette"]);
  const env = installJsdomGlobals();
  try {
    const { createRoot } = await import("react-dom/client");
    const root = createRoot(env.rootEl);
    const teamPages = Array.from({ length: 12 }, (_, i) => ({
      space: "team",
      page: `guide-${i}`,
      title: i === 0 ? "Deploy Guide" : `Guide ${i}`,
    }));
    const created = [];
    let shortcutsShown = 0;
    let closed = 0;
    const apiClient = {
      async listPages({ space, query }) {
        if (space !== "team") return { pages: [] };
        const needle = String(query || "").toLowerCase();
        return { pages: teamPages.filter(p => p.title.toLowerCase().includes(needle)) };
      },
    };
    await act(async () => {
      root.render(
        React.createElement(CommandPalette, {
          open: true,
          space: "team",
          prefs: DEFAULT_PREFERENCES,
          apiClient,
          onClose: () => {
            closed += 1;
          },
          onOpenPage: () => {},
          onNewPage: title => created.push(title),
          onSelectView: () => {},
          onUpdatePrefs: () => {},
          onDownloadExport: () => {},
          onShowShortcuts: () => {
            shortcutsShown += 1;
          },
        }),
      );
    });
    // The first search starts once the open switcher has rendered.
    await act(async () => {
      await sleep(160);
    });
    const q = sel => env.rootEl.querySelector(sel);
    const options = () => Array.from(env.rootEl.querySelectorAll('[role="option"]'));
    const input = q('[data-testid="palette-input"]');

    // Nothing typed: a short page list under "Pages", then every action under "Actions".
    const pagesGroup = q('[data-testid="palette-group-pages"]');
    const actionsGroup = q('[data-testid="palette-group-actions"]');
    assert.equal(pagesGroup.getAttribute("role"), "group");
    assert.equal(
      env.doc.getElementById(pagesGroup.getAttribute("aria-labelledby")).textContent,
      "Pages",
    );
    assert.equal(
      env.doc.getElementById(actionsGroup.getAttribute("aria-labelledby")).textContent,
      "Actions",
    );
    assert.equal(pagesGroup.querySelectorAll('[role="option"]').length, 5);
    assert.ok(actionsGroup.querySelectorAll('[role="option"]').length > 8);
    // Option ids run in display order across both groups for aria-activedescendant.
    options().forEach((el, idx) => assert.equal(el.id, `kb-palette-opt-${idx}`));
    assert.doesNotMatch(env.rootEl.textContent, /Create page “/);
    assert.match(q(".kb-palette-footer").textContent, /to move.*to open.*to close/);

    // A typed title that no page has: offered last, never as the first Enter target.
    await act(async () => {
      typeInto(input, "Rollback plan");
    });
    assert.doesNotMatch(env.rootEl.textContent, /Create page “/, "Not offered until the search has answered");
    await act(async () => {
      await sleep(160);
    });
    const afterSearch = options();
    assert.equal(afterSearch.length, 1);
    assert.equal(afterSearch[0].querySelector("span").textContent, "Create page “Rollback plan”");
    assert.match(afterSearch[0].textContent, /New Team page/);
    await act(async () => {
      keydown(input, { key: "Enter" });
    });
    assert.deepEqual(created, ["Rollback plan"]);
    assert.equal(closed, 1);

    // A title that already exists (any letter case) is opened, not duplicated.
    await act(async () => {
      typeInto(input, "deploy guide");
      await sleep(160);
    });
    assert.equal(options()[0].querySelector("span").textContent, "Deploy Guide");
    assert.doesNotMatch(env.rootEl.textContent, /Create page “/);

    // A partial match lists the matching pages first and the create offer last.
    await act(async () => {
      typeInto(input, "Guide");
      await sleep(160);
    });
    const partial = options().map(el => el.querySelector("span").textContent);
    assert.equal(partial.length, 13, "A typed search lists every match, not the short idle list");
    assert.equal(partial[0], "Deploy Guide");
    assert.equal(partial.at(-1), "Create page “Guide”");

    // The shortcut list is reachable as an action.
    await act(async () => {
      typeInto(input, "keyboard");
      await sleep(160);
    });
    const shortcutsOption = options().find(el => /Show keyboard shortcuts/.test(el.textContent));
    assert.ok(shortcutsOption);
    await act(async () => shortcutsOption.click());
    assert.equal(shortcutsShown, 1);

    await act(async () => root.unmount());
  } finally {
    env.cleanup();
    await vite.close();
  }
});

test("Editor focuses Title on a new page, shows unsaved changes, saves on Cmd/Ctrl+S, and points at a missing title", async () => {
  const { vite, PageEditorShell } = await loadComponents(["PageEditorShell"]);
  const env = installJsdomGlobals();
  try {
    const { createRoot } = await import("react-dom/client");
    const root = createRoot(env.rootEl);
    const q = sel => env.rootEl.querySelector(sel);
    const createCalls = [];
    const saved = [];
    const apiClient = {
      async createPage(space, payload) {
        createCalls.push({ space, payload });
        return { page: { space, page: "rollback-plan", title: payload.title, revision: 1 } };
      },
    };
    const saveKey = () => keydown(env.dom.window, { key: "s", ctrlKey: true });

    await act(async () => {
      root.render(
        React.createElement(PageEditorShell, {
          mode: "create",
          space: "team",
          initialPage: { slug: "", title: "", body: "" },
          apiClient,
          onSaved: page => saved.push(page),
          onCancel: () => {},
        }),
      );
    });

    const titleInput = q('[data-testid="editor-title-input"]');
    assert.equal(q("h1").textContent, "New Team page");
    assert.equal(env.doc.activeElement, titleInput, "A new page starts with the cursor in Title");
    assert.equal(titleInput.getAttribute("aria-required"), "true");
    const saveState = q('[data-testid="editor-save-state"]');
    assert.equal(saveState.getAttribute("role"), "status");
    assert.equal(saveState.textContent, "");

    // Typing in the body is reported as unsaved work.
    await act(async () => {
      typeInto(q('[data-testid="raw-markdown-textarea"]'), "Step one.");
    });
    assert.equal(saveState.textContent, "Unsaved changes");
    assert.ok(saveState.classList.contains("is-dirty"));

    // Saving without a title: nothing is sent, the failure says what to do, and Title gets focus.
    q('[data-testid="raw-markdown-textarea"]').focus();
    let event;
    await act(async () => {
      event = saveKey();
    });
    assert.equal(event.defaultPrevented, true, "Cmd/Ctrl+S must not open the browser's save dialog");
    assert.equal(createCalls.length, 0);
    const alert = q('[data-testid="editor-alert"]');
    assert.equal(alert.getAttribute("role"), "alert");
    assert.match(alert.textContent, /was not saved because it has no title\. Enter a title, then save again\./);
    assert.equal(titleInput.getAttribute("aria-invalid"), "true");
    assert.equal(env.doc.activeElement, titleInput);

    // Typing the title clears that failure at once.
    await act(async () => {
      typeInto(titleInput, "Rollback plan");
    });
    assert.equal(q('[data-testid="editor-alert"]'), null);
    assert.equal(titleInput.getAttribute("aria-invalid"), null);

    // Cmd/Ctrl+S saves from anywhere on the page; Cmd/Ctrl+Shift+S is left to the browser.
    await act(async () => {
      event = keydown(env.dom.window, { key: "s", ctrlKey: true, shiftKey: true });
    });
    assert.equal(event.defaultPrevented, false);
    assert.equal(createCalls.length, 0);
    await act(async () => {
      saveKey();
      await sleep(10);
    });
    assert.equal(createCalls.length, 1);
    assert.equal(createCalls[0].payload.title, "Rollback plan");
    assert.equal(createCalls[0].payload.body, "Step one.");
    assert.equal(saved.length, 1);

    // Editing an existing page: nothing to save yet, the Save button names its shortcut, and focus is left alone.
    await act(async () => root.unmount());
    const editRoot = createRoot(env.rootEl);
    env.doc.body.focus();
    await act(async () => {
      editRoot.render(
        React.createElement(PageEditorShell, {
          mode: "edit",
          space: "personal",
          initialPage: { space: "personal", page: "notes", title: "Notes", body: "Hello", revision: 3 },
          apiClient,
          onSaved: () => {},
          onCancel: () => {},
        }),
      );
    });
    assert.equal(q('[data-testid="editor-save-state"]').textContent, "No changes yet");
    assert.notEqual(env.doc.activeElement, q('[data-testid="editor-title-input"]'));
    const saveBtn = q('[data-testid="save-page-btn"]');
    assert.equal(saveBtn.getAttribute("aria-keyshortcuts"), ariaKeyShortcut(SHORTCUT_KEYS.save));
    assert.equal(saveBtn.querySelector("kbd").textContent, formatShortcut(SHORTCUT_KEYS.save));
    assert.ok(q(".kb-editor-actions-bar"), "Save and Cancel sit in the sticky action bar");

    // Once the editor is closed the shortcut belongs to the browser again.
    await act(async () => editRoot.unmount());
    event = saveKey();
    assert.equal(event.defaultPrevented, false);
    assert.equal(createCalls.length, 1);
  } finally {
    env.cleanup();
    await vite.close();
  }
});

test("Shortcut dialog lists every shortcut, marks the ones turned off, traps Tab, and returns focus on Escape", async () => {
  const { vite, ShortcutsDialog } = await loadComponents(["ShortcutsDialog"]);
  const env = installJsdomGlobals();
  try {
    const { createRoot } = await import("react-dom/client");
    const root = createRoot(env.rootEl);
    const q = sel => env.rootEl.querySelector(sel);

    function Harness({ singleKeyShortcuts }) {
      const [open, setOpen] = React.useState(false);
      return React.createElement(
        "div",
        null,
        React.createElement("button", { type: "button", id: "opener", onClick: () => setOpen(true) }, "?"),
        React.createElement(ShortcutsDialog, { open, singleKeyShortcuts, onClose: () => setOpen(false) }),
      );
    }

    await act(async () => {
      root.render(React.createElement(Harness, { singleKeyShortcuts: true }));
    });
    assert.equal(q('[data-testid="shortcuts-dialog"]'), null);
    const opener = q("#opener");
    opener.focus();
    await act(async () => opener.click());

    const dialog = q('[data-testid="shortcuts-dialog"]');
    assert.equal(dialog.getAttribute("role"), "dialog");
    assert.equal(dialog.getAttribute("aria-modal"), "true");
    assert.equal(env.doc.getElementById(dialog.getAttribute("aria-labelledby")).textContent, "Keyboard shortcuts");
    const closeBtn = q('[data-testid="shortcuts-close-btn"]');
    assert.equal(env.doc.activeElement, closeBtn);
    assert.equal(dialog.querySelectorAll(".kb-shortcuts-row").length, WORKSPACE_SHORTCUTS.length);
    assert.equal(
      q('[data-testid="shortcut-row-palette"] kbd').textContent,
      formatShortcut(SHORTCUT_KEYS.palette),
    );
    assert.equal(dialog.querySelectorAll(".kb-shortcuts-row.is-off").length, 0);

    let tab;
    await act(async () => {
      tab = keydown(closeBtn, { key: "Tab" });
    });
    assert.equal(tab.defaultPrevented, true);
    assert.equal(env.doc.activeElement, closeBtn);

    await act(async () => {
      keydown(closeBtn, { key: "Escape" });
    });
    assert.equal(q('[data-testid="shortcuts-dialog"]'), null);
    assert.equal(env.doc.activeElement, opener);

    // With single-key shortcuts off, the keys that do nothing say so instead of looking broken.
    await act(async () => {
      root.render(React.createElement(Harness, { singleKeyShortcuts: false }));
    });
    await act(async () => opener.click());
    const offRows = Array.from(env.rootEl.querySelectorAll(".kb-shortcuts-row.is-off"));
    assert.equal(offRows.length, 4);
    for (const row of offRows) assert.match(row.textContent, /\(turned off\)/);
    assert.match(q(".kb-shortcuts-note").textContent, /Turn them on again in Reading preferences/);

    await act(async () => root.unmount());
  } finally {
    env.cleanup();
    await vite.close();
  }
});

test("Armed Archive and Revert confirmations disarm on blur or Escape instead of waiting for a stray click", async () => {
  // The shared helper adds nothing to an unarmed button.
  assert.deepEqual(disarmOnLeave(false, () => {}), {});
  let disarmed = 0;
  const props = disarmOnLeave(true, () => {
    disarmed += 1;
  });
  const other = fakeKey("Enter", null);
  props.onKeyDown(other);
  assert.equal(disarmed, 0);
  assert.equal(other.defaultPrevented, false);
  const esc = fakeKey("Escape", null);
  props.onKeyDown(esc);
  assert.equal(disarmed, 1);
  assert.equal(esc.defaultPrevented, true, "Escape is used up so it does not also minimize Ask");

  const { vite, ArticleReader, RevisionDiffView } = await loadComponents(["ArticleReader", "RevisionDiffView"]);
  const env = installJsdomGlobals();
  try {
    const { createRoot } = await import("react-dom/client");
    const root = createRoot(env.rootEl);
    const q = sel => env.rootEl.querySelector(sel);
    let archived = 0;
    const page = {
      space: "team",
      page: "home",
      title: "Home",
      revision: 2,
      status: "active",
      body: "Hello world.",
      backlinks: [],
      open_notes: [],
    };
    await act(async () => {
      root.render(
        React.createElement(ArticleReader, {
          page,
          actionBusy: false,
          apiClient: {},
          previewCacheRef: { current: new Map() },
          onOpenPage: () => {},
          onCreateMissingPage: () => {},
          onArchive: () => {
            archived += 1;
          },
          dompurify,
        }),
      );
    });
    const archiveBtn = q('[data-testid="archive-page-btn"]');
    archiveBtn.focus();
    await act(async () => archiveBtn.click());
    assert.equal(archiveBtn.textContent.trim(), "Confirm archive");
    await act(async () => archiveBtn.blur());
    assert.equal(archiveBtn.textContent.trim(), "Archive", "Moving focus away disarms the confirmation");

    archiveBtn.focus();
    await act(async () => archiveBtn.click());
    assert.equal(archiveBtn.textContent.trim(), "Confirm archive");
    await act(async () => {
      keydown(archiveBtn, { key: "Escape" });
    });
    assert.equal(archiveBtn.textContent.trim(), "Archive", "Escape disarms the confirmation");
    assert.equal(archived, 0);

    // Two deliberate clicks still archive.
    await act(async () => archiveBtn.click());
    await act(async () => archiveBtn.click());
    assert.equal(archived, 1);

    // History: a failed load offers Retry, the compared row is marked, and Revert disarms the same way.
    let failHistory = true;
    let reverted = 0;
    const historyApi = {
      async pageHistory() {
        if (failHistory) throw new Error("Gateway unavailable");
        return {
          revisions: [
            { revision: 2, change_kind: "edit", created_at_utc: "2026-12-18T01:15:00Z" },
            { revision: 1, change_kind: "create", created_at_utc: "2026-12-18T01:00:00Z" },
          ],
        };
      },
      async readPage() {
        return { page: { ...page, body: "Older text." } };
      },
    };
    await act(async () => {
      root.render(
        React.createElement(RevisionDiffView, {
          page,
          apiClient: historyApi,
          onClose: () => {},
          onOpenRevision: () => {},
          onRevert: () => {
            reverted += 1;
          },
          actionBusy: false,
        }),
      );
    });
    await act(async () => {
      await sleep(20);
    });
    const historyError = q('[data-testid="history-error"]');
    assert.equal(historyError.getAttribute("role"), "alert");
    assert.match(historyError.textContent, /Gateway unavailable/);
    failHistory = false;
    await act(async () => {
      q('[data-testid="history-retry-btn"]').click();
      await sleep(20);
    });
    assert.equal(q('[data-testid="history-error"]'), null);
    const buttons = () => Array.from(env.rootEl.querySelectorAll("button"));
    const comparing = buttons().filter(b => b.textContent.trim() === "Comparing");
    assert.equal(comparing.length, 1);
    assert.equal(comparing[0].getAttribute("aria-pressed"), "true");
    assert.equal(
      buttons().find(b => b.textContent.trim() === "Compare").getAttribute("aria-pressed"),
      "false",
    );
    const revertBtn = buttons().find(b => b.textContent.trim() === "Revert");
    revertBtn.focus();
    await act(async () => revertBtn.click());
    assert.equal(revertBtn.textContent.trim(), "Confirm revert");
    await act(async () => revertBtn.blur());
    assert.equal(revertBtn.textContent.trim(), "Revert");
    assert.equal(reverted, 0);

    await act(async () => root.unmount());
  } finally {
    env.cleanup();
    await vite.close();
  }
});

test("Wiki Health offers Retry inside its failure banner", async () => {
  const { vite, WikiHealthView } = await loadComponents(["WikiHealthView"]);
  const env = installJsdomGlobals();
  try {
    const { createRoot } = await import("react-dom/client");
    const root = createRoot(env.rootEl);
    const q = sel => env.rootEl.querySelector(sel);
    const requests = [];
    const apiClient = {
      async health({ refresh }) {
        requests.push(refresh);
        if (requests.length === 1) throw new Error("Gateway unavailable");
        return { counts: {}, broken_links: [], orphans: [], stale_pages: [], open_notes: [], frozen_pages: [] };
      },
    };
    await act(async () => {
      root.render(
        React.createElement(WikiHealthView, {
          apiClient,
          initialSpace: "team",
          onOpenPage: () => {},
          onCreateMissingPage: () => {},
        }),
      );
    });
    await act(async () => {
      await sleep(20);
    });
    assert.match(q('[data-testid="health-error"]').textContent, /Gateway unavailable/);
    await act(async () => {
      q('[data-testid="health-retry-btn"]').click();
      await sleep(20);
    });
    assert.equal(q('[data-testid="health-error"]'), null);
    assert.deepEqual(requests, [false, true], "Retry asks for a fresh scan");
    assert.match(env.rootEl.textContent, /No broken wikilinks found/);
    await act(async () => root.unmount());
  } finally {
    env.cleanup();
    await vite.close();
  }
});

function makeWorkspaceApi() {
  const home = {
    space: "team",
    page: "home",
    title: "Team Home",
    status: "active",
    revision: 1,
    body: "## Overview\n\nWelcome.",
    tags: [],
    links: [],
    backlinks: [],
    open_notes: [],
  };
  const deploy = { ...home, page: "deploy", title: "Deploy Guide", body: "## Steps\n\nShip it." };
  const pages = { "team/home": home, "team/deploy": deploy };
  return {
    bootstrap: async () => ({ status: "ready", session: { displayName: "Alice", assistantName: "Nova" } }),
    reset: () => {},
    counts: async () => ({ pending_proposals: 0 }),
    listPages: async () => ({ total: 2, pages: [home, deploy] }),
    readPage: async (space, slug) => {
      const found = pages[`${space}/${slug}`];
      if (!found) {
        const err = new Error("Not found");
        err.status = 404;
        throw err;
      }
      return { page: { ...found } };
    },
    findAskSessionKey: async () => ({ sessionKey: "ask-1", eventCursor: "cur-1" }),
    ensureAskSessionKey: async () => ({ sessionKey: "ask-1", eventCursor: "cur-1" }),
    getAskSessionKey: () => "ask-1",
    getAskMessages: async () => ({ status: "ok", event_cursor: "cur-1", messages: [] }),
    getAskLiveProgress: async () => ({ active: false, steps: [] }),
    subscribeAskEvents: () => ({ close() {} }),
  };
}

/** `matchMedia` stand-in whose narrow-layout answer the test can flip. */
function installMatchMedia(win, state) {
  const listeners = [];
  win.matchMedia = query => ({
    media: query,
    get matches() {
      return query === NARROW_LAYOUT_MEDIA_QUERY ? state.narrow : false;
    },
    addEventListener(_type, fn) {
      if (query === NARROW_LAYOUT_MEDIA_QUERY) listeners.push(fn);
    },
    removeEventListener() {},
  });
  return () => listeners.forEach(fn => fn());
}

test("On a narrow screen the sidebar is a drawer: closed at first, opened from Menu or /, closed by Escape, backdrop, or going to a page", async () => {
  const env = installJsdomGlobals();
  const layout = { narrow: true };
  const notifyLayoutChange = installMatchMedia(env.dom.window, layout);
  assert.equal(isNarrowLayout(env.dom.window), true);
  const { vite, KnowledgeApp } = await loadComponents(["KnowledgeApp"]);
  try {
    const { createRoot } = await import("react-dom/client");
    const root = createRoot(env.rootEl);
    const q = sel => env.doc.querySelector(sel);
    const shell = () => q('[data-testid="knowledge-workspace"]');
    const settle = async () => {
      await act(async () => {
        await sleep(30);
      });
    };

    await act(async () => {
      root.render(React.createElement(KnowledgeApp, { apiClient: makeWorkspaceApi(), dompurify }));
    });
    await settle();
    assert.equal(q('[data-testid="article-title"]').textContent, "Team Home");

    // Closed at first, whatever the saved sidebar preference: the article is what a phone shows.
    assert.equal(env.doc.documentElement.getAttribute("data-sidebar"), "on");
    assert.equal(shell().getAttribute("data-nav-drawer"), "closed");
    assert.equal(q('[data-testid="nav-drawer-backdrop"]'), null);
    const menuBtn = q('[data-testid="toggle-sidebar-btn"]');
    assert.equal(menuBtn.textContent, "Menu");
    assert.equal(menuBtn.getAttribute("aria-expanded"), "false");
    assert.equal(menuBtn.getAttribute("aria-controls"), "kb-sidebar");

    // Menu opens it over the page and moves keyboard focus into it.
    await act(async () => menuBtn.click());
    assert.equal(shell().getAttribute("data-nav-drawer"), "open");
    assert.equal(menuBtn.getAttribute("aria-expanded"), "true");
    assert.ok(q('[data-testid="nav-drawer-backdrop"]'));
    assert.equal(env.doc.activeElement, q("#kb-sidebar"));
    assert.equal(env.doc.documentElement.getAttribute("data-sidebar"), "on", "The saved preference is untouched");

    // Escape closes it and returns focus to Menu.
    await act(async () => {
      keydown(env.doc.body, { key: "Escape" });
    });
    await settle();
    assert.equal(shell().getAttribute("data-nav-drawer"), "closed");
    assert.equal(env.doc.activeElement, menuBtn);

    // "/" opens it with the cursor in the search box.
    menuBtn.blur();
    await act(async () => {
      keydown(env.doc.body, { key: "/" });
    });
    await settle();
    assert.equal(shell().getAttribute("data-nav-drawer"), "open");
    assert.equal(env.doc.activeElement, q('[data-testid="sidebar-search"]'));

    // Choosing a page closes it so the page is visible.
    const deployRow = Array.from(env.doc.querySelectorAll(".kb-dir-item")).find(el =>
      /Deploy Guide/.test(el.textContent),
    );
    await act(async () => deployRow.click());
    await settle();
    assert.equal(shell().getAttribute("data-nav-drawer"), "closed");
    assert.equal(q('[data-testid="article-title"]').textContent, "Deploy Guide");

    // The backdrop and the drawer's own Close button close it too.
    await act(async () => menuBtn.click());
    await act(async () => q('[data-testid="nav-drawer-backdrop"]').click());
    assert.equal(shell().getAttribute("data-nav-drawer"), "closed");
    await act(async () => menuBtn.click());
    await act(async () => q('[data-testid="nav-drawer-close-btn"]').click());
    assert.equal(shell().getAttribute("data-nav-drawer"), "closed");

    // "[" toggles the drawer here, not the saved preference.
    await act(async () => {
      keydown(env.doc.body, { key: "[" });
    });
    assert.equal(shell().getAttribute("data-nav-drawer"), "open");
    assert.equal(env.doc.documentElement.getAttribute("data-sidebar"), "on");

    // Widening the window ends drawer mode: the usual Hide/Show sidebar toggle is back.
    layout.narrow = false;
    await act(async () => notifyLayoutChange());
    assert.equal(shell().getAttribute("data-nav-drawer"), "closed");
    const wideBtn = q('[data-testid="toggle-sidebar-btn"]');
    assert.equal(wideBtn.textContent, "Hide sidebar");
    assert.equal(wideBtn.getAttribute("aria-pressed"), "true");
    await act(async () => wideBtn.click());
    assert.equal(env.doc.documentElement.getAttribute("data-sidebar"), "off");
    assert.equal(q('[data-testid="nav-drawer-close-btn"]'), null);

    // "/" on a wide screen shows the hidden sidebar and focuses its search.
    await act(async () => {
      keydown(env.doc.body, { key: "/" });
    });
    await settle();
    assert.equal(env.doc.documentElement.getAttribute("data-sidebar"), "on");
    assert.equal(env.doc.activeElement, q('[data-testid="sidebar-search"]'));

    // "?" and the top-bar button both open the shortcut list.
    q('[data-testid="sidebar-search"]').blur();
    await act(async () => {
      keydown(env.doc.body, { key: "?", shiftKey: true });
    });
    assert.ok(q('[data-testid="shortcuts-dialog"]'));
    await act(async () => q('[data-testid="shortcuts-close-btn"]').click());
    assert.equal(q('[data-testid="shortcuts-dialog"]'), null);
    const helpBtn = q('[data-testid="shortcuts-help-btn"]');
    assert.equal(helpBtn.getAttribute("aria-label"), "Keyboard shortcuts");
    await act(async () => helpBtn.click());
    assert.ok(q('[data-testid="shortcuts-dialog"]'));
    assert.match(q('[data-testid="ask-topbar-btn"]').textContent, new RegExp(`Ask\\s*${formatShortcut(SHORTCUT_KEYS.ask).replace("+", "\\+")}`));

    await act(async () => root.unmount());
  } finally {
    env.cleanup();
    await vite.close();
  }
});

test("Stylesheet keeps the drawer breakpoint in step with the script and hides keyboard-only hints on narrow screens", () => {
  const css = fs.readFileSync(WORKSPACE_CSS_PATH, "utf8");
  const start = css.indexOf(`@media ${NARROW_LAYOUT_MEDIA_QUERY} {\n  .kb-shell {`);
  assert.ok(start >= 0, "The drawer rules must use NARROW_LAYOUT_MEDIA_QUERY's breakpoint");
  const narrowBlock = css.slice(start, css.indexOf("\n}\n", start));
  assert.match(narrowBlock, /\.kb-sidebar,\s*:root\[data-sidebar="on"\] \.kb-sidebar\s*\{\s*display:\s*none/);
  assert.match(
    narrowBlock,
    /\.kb-shell\[data-nav-drawer="open"\] \.kb-sidebar\s*\{[^}]*display:\s*flex[^}]*position:\s*fixed/,
  );
  assert.match(narrowBlock, /\.kb-nav-backdrop\s*\{[^}]*position:\s*fixed/);
  assert.match(narrowBlock, /\.kb-topbar\s*\{[^}]*position:\s*sticky/);
  assert.match(narrowBlock, /\.kb-shortcuts-btn,[^{]*\.kb-btn-key\s*\{\s*display:\s*none/);
  // Outside the narrow block the backdrop never shows, and the editor action bar sticks to the top.
  assert.match(css, /\.kb-nav-backdrop,\s*\.kb-drawer-close\s*\{\s*display:\s*none/);
  assert.match(css, /\.kb-editor-actions-bar\s*\{[^}]*position:\s*sticky[^}]*top:\s*0/);
  assert.match(css, /\.kb-dir-list\.is-refreshing\s*\{/);
  assert.equal(spaceLabel("personal"), "Personal");
  assert.equal(spaceLabel("team"), "Team");
});
