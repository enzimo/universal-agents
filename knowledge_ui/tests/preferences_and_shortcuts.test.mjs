import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { JSDOM } from "jsdom";
import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { createServer as createViteServer } from "vite";

import {
  APPEARANCE_MODES,
  DEFAULT_PREFERENCES,
  PREFERENCES_STORAGE_KEY,
  READING_WIDTHS,
  TEXT_SIZES,
  applyPreferencesToDocument,
  cycleReadingWidth,
  loadPreferences,
  normalizePreferences,
  prefersSystemHighContrast,
  resolveColorMode,
  resolveEffectiveReadingState,
  resolveHighContrast,
  resolveHighContrastSwitchState,
  resolveMermaidTheme,
  savePreferences,
} from "../src/workspace/preferences.mjs";
import { handleWorkspaceKeydown, isEditableTarget } from "../src/workspace/shortcuts.mjs";

const TESTS_DIR = path.dirname(fileURLToPath(import.meta.url));
const UI_DIR = path.resolve(TESTS_DIR, "..");

function makeMatchMedia({ dark = false, moreContrast = false } = {}) {
  return {
    matchMedia(query) {
      if (query === "(prefers-color-scheme: dark)") return { matches: dark };
      if (query === "(prefers-contrast: more)") return { matches: moreContrast };
      return { matches: false };
    },
  };
}

function makeKeyEvent(key, { target = null, metaKey = false, ctrlKey = false, altKey = false, shiftKey = false, isComposing = false, defaultPrevented = false } = {}) {
  let prevented = Boolean(defaultPrevented);
  return {
    key,
    target,
    metaKey,
    ctrlKey,
    altKey,
    shiftKey,
    isComposing,
    get defaultPrevented() {
      return prevented;
    },
    preventDefault() {
      prevented = true;
    },
  };
}

test("normalize/load/save/apply cover every reading preference option with Wide as default (A1)", () => {
  assert.equal(PREFERENCES_STORAGE_KEY, "ua.knowledge.workspace.prefs.v2");
  assert.deepEqual(
    APPEARANCE_MODES.map(m => m.id),
    ["light", "dark", "system"],
  );
  assert.deepEqual(
    READING_WIDTHS.map(w => w.id),
    ["page", "comfortable", "wide", "full"],
  );
  assert.deepEqual(
    TEXT_SIZES.map(s => s.id),
    ["s", "m", "l"],
  );
  assert.deepEqual(DEFAULT_PREFERENCES, {
    mode: "light",
    width: "wide",
    size: "m",
    sidebar: true,
    rail: true,
    designs: true,
    highContrast: false,
    singleKeyShortcuts: true,
  });

  // Corrupt / non-object / partial inputs normalize safely.
  assert.deepEqual(normalizePreferences(null), DEFAULT_PREFERENCES);
  assert.deepEqual(normalizePreferences("bad"), DEFAULT_PREFERENCES);
  assert.deepEqual(
    normalizePreferences({
      mode: "system",
      width: "page",
      size: "l",
      sidebar: false,
      rail: false,
      designs: false,
      highContrast: true,
      singleKeyShortcuts: false,
    }),
    {
      mode: "system",
      width: "page",
      size: "l",
      sidebar: false,
      rail: false,
      designs: false,
      highContrast: true,
      singleKeyShortcuts: false,
    },
  );
  assert.deepEqual(
    normalizePreferences({
      mode: "sepia",
      width: "normal",
      size: "xl",
      sidebar: "false",
      rail: 0,
      designs: null,
      highContrast: "yes",
    }),
    DEFAULT_PREFERENCES,
  );

  // Round-trip save & load in localStorage, plus corrupt JSON recovery.
  const store = new Map();
  const storage = {
    getItem: k => (store.has(k) ? store.get(k) : null),
    setItem: (k, v) => store.set(k, String(v)),
  };
  assert.deepEqual(loadPreferences(storage), DEFAULT_PREFERENCES);

  const custom = {
    mode: "system",
    width: "comfortable",
    size: "s",
    sidebar: false,
    rail: false,
    designs: true,
    highContrast: false,
    singleKeyShortcuts: false,
  };
  savePreferences(custom, storage);
  assert.deepEqual(loadPreferences(storage), custom);

  storage.setItem(PREFERENCES_STORAGE_KEY, "{not-valid-json");
  assert.deepEqual(loadPreferences(storage), DEFAULT_PREFERENCES);

  // System mode & prefers-contrast: more resolve via matchMedia and apply to documentElement.
  const dom = new JSDOM("<!doctype html><html><body></body></html>");
  const darkMoreWin = makeMatchMedia({ dark: true, moreContrast: true });
  applyPreferencesToDocument(custom, dom.window.document, darkMoreWin);
  const root = dom.window.document.documentElement;
  assert.equal(root.getAttribute("data-color-mode"), "dark");
  assert.equal(root.getAttribute("data-color-pref"), "system");
  assert.equal(root.getAttribute("data-width"), "comfortable");
  assert.equal(root.getAttribute("data-size"), "s");
  assert.equal(root.getAttribute("data-sidebar"), "off");
  assert.equal(root.getAttribute("data-rail"), "off");
  assert.equal(root.getAttribute("data-designs"), "on");
  assert.equal(root.getAttribute("data-vl-contrast"), "high");

  // Explicit light mode still wins even when OS prefers dark.
  applyPreferencesToDocument(
    { ...custom, mode: "light", highContrast: false },
    dom.window.document,
    makeMatchMedia({ dark: true, moreContrast: false }),
  );
  assert.equal(root.getAttribute("data-color-mode"), "light");
  assert.equal(root.getAttribute("data-color-pref"), "light");
  assert.equal(root.getAttribute("data-vl-contrast"), "normal");
});

test("reader preferences always override page designs (width, appearance, high contrast, designs off) (A1)", () => {
  const editorialEssay = {
    style: "editorial",
    accent: "vermilion",
    cover: "none",
    type: "classic",
    layout: "essay",
  };

  // Default reader width (Wide) beats the page's essay layout (64ch).
  const defaultState = resolveEffectiveReadingState(
    DEFAULT_PREFERENCES,
    editorialEssay,
    makeMatchMedia(),
  );
  assert.equal(defaultState.width, "wide");
  assert.equal(defaultState.measure, "112ch");
  assert.equal(defaultState.layoutMax, "1760px");
  assert.deepEqual(defaultState.activeDesign, editorialEssay);

  // Comfortable and Full widths override the page layout too.
  assert.equal(
    resolveEffectiveReadingState({ width: "comfortable" }, editorialEssay, makeMatchMedia()).measure,
    "66ch",
  );
  const fullState = resolveEffectiveReadingState(
    { width: "full", sidebar: false },
    editorialEssay,
    makeMatchMedia(),
  );
  assert.equal(fullState.measure, "100%");
  assert.equal(fullState.layoutMax, "100%");
  assert.equal(fullState.sidebar, false);

  // Page's choice honors the page's layout when designs are on.
  const pageChoiceState = resolveEffectiveReadingState(
    { width: "page", designs: true },
    editorialEssay,
    makeMatchMedia(),
  );
  assert.equal(pageChoiceState.measure, "64ch");
  assert.equal(pageChoiceState.layoutMax, "1180px");

  // Turning page designs off suppresses the page design and falls back to reference width.
  const designsOff = resolveEffectiveReadingState(
    { width: "page", designs: false },
    editorialEssay,
    makeMatchMedia(),
  );
  assert.equal(designsOff.designsEnabled, false);
  assert.equal(designsOff.activeDesign, null);
  assert.equal(designsOff.measure, "72ch");

  // Reader appearance (Light/Dark/System) and High Contrast override page design.
  const darkHighContrast = resolveEffectiveReadingState(
    { mode: "dark", highContrast: true },
    editorialEssay,
    makeMatchMedia({ dark: false, moreContrast: false }),
  );
  assert.equal(darkHighContrast.colorMode, "dark");
  assert.equal(darkHighContrast.highContrast, true);
  assert.equal(darkHighContrast.mermaidTheme, "high-contrast-dark");

  assert.equal(resolveColorMode("system", makeMatchMedia({ dark: true })), "dark");
  assert.equal(resolveColorMode("system", makeMatchMedia({ dark: false })), "light");
  assert.equal(resolveHighContrast(false, makeMatchMedia({ moreContrast: true })), true);
  assert.equal(
    resolveMermaidTheme({ mode: "light", highContrast: true }, makeMatchMedia()),
    "high-contrast-light",
  );

  // Width cycle walks page -> comfortable -> wide -> full -> page.
  assert.deepEqual(cycleReadingWidth("wide"), { width: "full", label: "Full" });
  assert.deepEqual(cycleReadingWidth("full"), { width: "page", label: "Page's choice" });
  assert.deepEqual(cycleReadingWidth("page"), { width: "comfortable", label: "Comfortable" });
  assert.deepEqual(cycleReadingWidth("comfortable"), { width: "wide", label: "Wide" });

  // CSS rules in workspace.css override [data-vl-style] width, dark mode, high contrast, and panels.
  const css = fs.readFileSync(path.join(UI_DIR, "src/styles/workspace.css"), "utf8");
  assert.match(css, /:root\[data-width="comfortable"\]\s+\[data-vl-style\]/);
  assert.match(css, /:root\[data-width="wide"\]\s+\[data-vl-style\]/);
  assert.match(css, /:root\[data-width="full"\]\s+\[data-vl-style\]/);
  assert.match(css, /--vl-measure:\s*112ch/);
  assert.match(css, /--vl-layout-max:\s*1760px/);
  assert.match(css, /:root\[data-vl-contrast="high"\]/);
  assert.match(css, /@media\s*\(prefers-contrast:\s*more\)/);
  assert.match(css, /:root\[data-sidebar="off"\]\s+\.kb-sidebar/);
  assert.match(css, /:root\[data-rail="off"\]\s+\.kb-toc-rail/);
});

test("keyboard shortcuts work on reading canvas and never fire while typing in inputs or the editor (A1)", () => {
  const dom = new JSDOM(`<!doctype html><html><body>
    <main id="reader"><p id="para">Article paragraph</p></main>
    <input id="search" type="text" />
    <textarea id="raw-md"></textarea>
    <select id="status-select"><option>active</option></select>
    <div id="tiptap" class="ProseMirror" contenteditable="true"><p id="ed-p">Editor text</p></div>
    <div data-ask-window="true"><textarea id="ask-input"></textarea></div>
  </body></html>`);
  const { document } = dom.window;

  const readerPara = document.getElementById("para");
  const input = document.getElementById("search");
  const textarea = document.getElementById("raw-md");
  const select = document.getElementById("status-select");
  const editorPara = document.getElementById("ed-p");
  const editorTextNode = editorPara.firstChild;
  const askInput = document.getElementById("ask-input");

  assert.equal(isEditableTarget(readerPara), false);
  assert.equal(isEditableTarget(input), true);
  assert.equal(isEditableTarget(textarea), true);
  assert.equal(isEditableTarget(select), true);
  assert.equal(isEditableTarget(editorPara), true);
  assert.equal(isEditableTarget(editorTextNode), true);
  assert.equal(isEditableTarget(askInput), true);

  const calls = [];
  const handlers = {
    onTogglePalette: () => calls.push("palette"),
    onClosePrefs: () => calls.push("close-prefs"),
    onCloseDesign: () => calls.push("close-design"),
    onToggleAsk: () => calls.push("ask"),
    onMinimizeAsk: () => calls.push("minimize-ask"),
    onCycleWidth: () => calls.push("width"),
    onToggleSidebar: () => calls.push("sidebar"),
  };

  // Reading canvas shortcuts work cleanly.
  const evW = makeKeyEvent("w", { target: readerPara });
  assert.equal(handleWorkspaceKeydown(evW, handlers), "cycle-width");
  assert.equal(evW.defaultPrevented, true);

  const evShiftW = makeKeyEvent("W", { target: readerPara, shiftKey: true });
  assert.equal(handleWorkspaceKeydown(evShiftW, handlers), "cycle-width");

  const evBracket = makeKeyEvent("[", { target: readerPara });
  assert.equal(handleWorkspaceKeydown(evBracket, handlers), "toggle-sidebar");
  assert.equal(evBracket.defaultPrevented, true);

  const evCmdJ = makeKeyEvent("j", { target: readerPara, metaKey: true });
  assert.equal(handleWorkspaceKeydown(evCmdJ, handlers), "toggle-ask");
  assert.equal(evCmdJ.defaultPrevented, true);

  const evCtrlJ = makeKeyEvent("J", { target: readerPara, ctrlKey: true });
  assert.equal(handleWorkspaceKeydown(evCtrlJ, handlers), "toggle-ask");

  const evCmdK = makeKeyEvent("k", { target: readerPara, metaKey: true });
  assert.equal(handleWorkspaceKeydown(evCmdK, handlers), "toggle-palette");

  // Escape closes preferences popover first, then design panel, then minimizes Ask.
  const evEscPrefs = makeKeyEvent("Escape", { target: readerPara });
  assert.equal(
    handleWorkspaceKeydown(evEscPrefs, { ...handlers, prefsOpen: true, designOpen: true, askOpen: true }),
    "close-prefs",
  );
  const evEscDesign = makeKeyEvent("Escape", { target: readerPara });
  assert.equal(
    handleWorkspaceKeydown(evEscDesign, { ...handlers, prefsOpen: false, designOpen: true, askOpen: true }),
    "close-design",
  );
  const evEscAsk = makeKeyEvent("Escape", { target: readerPara });
  assert.equal(
    handleWorkspaceKeydown(evEscAsk, { ...handlers, prefsOpen: false, designOpen: false, askOpen: true }),
    "minimize-ask",
  );
  const evEscInsideAsk = makeKeyEvent("Escape", { target: askInput });
  assert.equal(
    handleWorkspaceKeydown(evEscInsideAsk, { ...handlers, prefsOpen: false, askOpen: true }),
    "minimize-ask",
  );

  // Escape inside the TipTap editor does not hijack editor Escape when Ask is open.
  const evEscEditor = makeKeyEvent("Escape", { target: editorPara });
  assert.equal(
    handleWorkspaceKeydown(evEscEditor, { ...handlers, prefsOpen: false, askOpen: true }),
    null,
  );
  assert.equal(evEscEditor.defaultPrevented, false);

  assert.deepEqual(calls, [
    "width",
    "width",
    "sidebar",
    "ask",
    "ask",
    "palette",
    "close-prefs",
    "close-design",
    "minimize-ask",
    "minimize-ask",
  ]);

  // Typing in input, textarea, select, contenteditable, or ProseMirror text node blocks W, [, and Cmd/Ctrl+J.
  calls.length = 0;
  for (const editable of [input, textarea, select, editorPara, editorTextNode, askInput]) {
    for (const ev of [
      makeKeyEvent("w", { target: editable }),
      makeKeyEvent("W", { target: editable, shiftKey: true }),
      makeKeyEvent("[", { target: editable }),
      makeKeyEvent("j", { target: editable, metaKey: true }),
      makeKeyEvent("j", { target: editable, ctrlKey: true }),
    ]) {
      assert.equal(handleWorkspaceKeydown(ev, handlers), null);
      assert.equal(ev.defaultPrevented, false);
    }
  }
  assert.equal(calls.length, 0);

  // Palette open, Alt/Ctrl modified single keys, IME composition, and already-handled events are ignored.
  assert.equal(
    handleWorkspaceKeydown(makeKeyEvent("w", { target: readerPara }), {
      ...handlers,
      paletteOpen: true,
    }),
    null,
  );
  assert.equal(
    handleWorkspaceKeydown(makeKeyEvent("w", { target: readerPara, ctrlKey: true }), handlers),
    null,
  );
  assert.equal(
    handleWorkspaceKeydown(makeKeyEvent("[", { target: readerPara, altKey: true }), handlers),
    null,
  );
  assert.equal(
    handleWorkspaceKeydown(makeKeyEvent("w", { target: readerPara, isComposing: true }), handlers),
    null,
  );
  assert.equal(
    handleWorkspaceKeydown(
      makeKeyEvent("w", { target: readerPara, defaultPrevented: true }),
      handlers,
    ),
    null,
  );
  assert.equal(calls.length, 0);
});

test("PreferencesPopover shows High contrast as on, disabled, and explained when OS prefers-contrast: more matches (C45)", async () => {
  const moreContrastWin = makeMatchMedia({ moreContrast: true });
  const normalContrastWin = makeMatchMedia({ moreContrast: false });

  assert.equal(prefersSystemHighContrast(moreContrastWin), true);
  assert.equal(prefersSystemHighContrast(normalContrastWin), false);
  assert.deepEqual(
    resolveHighContrastSwitchState({ ...DEFAULT_PREFERENCES, highContrast: false }, moreContrastWin),
    {
      checked: true,
      disabled: true,
      systemForced: true,
      description: "On because your system asks for more contrast",
    },
  );
  assert.deepEqual(
    resolveHighContrastSwitchState({ ...DEFAULT_PREFERENCES, highContrast: false }, normalContrastWin),
    {
      checked: false,
      disabled: false,
      systemForced: false,
      description: "stronger borders and clearer ink",
    },
  );

  const server = await createViteServer({
    root: UI_DIR,
    server: { middlewareMode: true, hmr: false, ws: false },
    appType: "custom",
    logLevel: "error",
  });
  const prevWindow = globalThis.window;
  try {
    const { PreferencesPopover } = await server.ssrLoadModule("/src/components/PreferencesPopover.jsx");

  // When matchMedia('(prefers-contrast: more)') matches, popover shows switch ON + aria-disabled + note (C45, F22).
    globalThis.window = moreContrastWin;
    const forcedHtml = renderToStaticMarkup(
      React.createElement(PreferencesPopover, {
        open: true,
        prefs: { ...DEFAULT_PREFERENCES, highContrast: false },
        onToggleOpen: () => {},
        onClose: () => {},
        onUpdatePrefs: () => {},
      }),
    );
    const forcedDoc = new JSDOM(`<body>${forcedHtml}</body>`).window.document;
    const forcedBtn = forcedDoc.querySelector('[data-testid="pref-toggle-high-contrast"]');
    assert.ok(forcedBtn, "Expected High contrast switch button");
    assert.equal(forcedBtn.getAttribute("aria-checked"), "true");
    assert.equal(forcedBtn.getAttribute("aria-disabled"), "true");
    assert.equal(forcedBtn.hasAttribute("disabled"), false);
    assert.ok(forcedBtn.classList.contains("is-on"));
    assert.ok(
      forcedBtn.textContent.includes("On because your system asks for more contrast"),
      `Unexpected switch text: ${forcedBtn.textContent}`,
    );

    // When OS does not force more contrast, switch reflects stored preference and stays interactive.
    globalThis.window = normalContrastWin;
    const normalHtml = renderToStaticMarkup(
      React.createElement(PreferencesPopover, {
        open: true,
        prefs: { ...DEFAULT_PREFERENCES, highContrast: false },
        onToggleOpen: () => {},
        onClose: () => {},
        onUpdatePrefs: () => {},
      }),
    );
    const normalDoc = new JSDOM(`<body>${normalHtml}</body>`).window.document;
    const normalBtn = normalDoc.querySelector('[data-testid="pref-toggle-high-contrast"]');
    assert.ok(normalBtn);
    assert.equal(normalBtn.getAttribute("aria-checked"), "false");
    assert.equal(normalBtn.getAttribute("aria-disabled"), null);
    assert.equal(normalBtn.hasAttribute("disabled"), false);
    assert.ok(!normalBtn.classList.contains("is-on"));
    assert.ok(normalBtn.textContent.includes("stronger borders and clearer ink"));
  } finally {
    if (prevWindow === undefined) {
      delete globalThis.window;
    } else {
      globalThis.window = prevWindow;
    }
    await server.close();
  }
});

test("single-key shortcuts suppress in open panels and when disabled, and Escape inside Ask prioritizes Ask (F21)", () => {
  const dom = new JSDOM(
    '<!doctype html><html><body><div data-ask-window=""><button id="ask-btn">Dock</button></div><button id="page-btn">Edit</button></body></html>',
  );
  const askBtn = dom.window.document.getElementById("ask-btn");
  const pageBtn = dom.window.document.getElementById("page-btn");
  const calls = [];
  const handlers = {
    onCycleWidth: () => calls.push("cycle-width"),
    onToggleSidebar: () => calls.push("toggle-sidebar"),
    onCloseDesign: () => calls.push("close-design"),
    onMinimizeAsk: () => calls.push("minimize-ask"),
  };
  const makeEvt = (key, target) => ({ key, target, preventDefault() {} });

  // Single-key shortcuts suppressed while prefsOpen or designOpen or singleKeyShortcuts=false.
  assert.equal(
    handleWorkspaceKeydown(makeEvt("w", pageBtn), { ...handlers, prefsOpen: true }),
    null,
  );
  assert.equal(
    handleWorkspaceKeydown(makeEvt("[", pageBtn), { ...handlers, designOpen: true }),
    null,
  );
  assert.equal(
    handleWorkspaceKeydown(makeEvt("w", pageBtn), { ...handlers, singleKeyShortcuts: false }),
    null,
  );
  assert.equal(calls.length, 0);

  // Escape inside Ask minimizes Ask even when DesignPanel is also open.
  assert.equal(
    handleWorkspaceKeydown(makeEvt("Escape", askBtn), {
      ...handlers,
      designOpen: true,
      askOpen: true,
    }),
    "minimize-ask",
  );
  assert.deepEqual(calls, ["minimize-ask"]);
});
