import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { JSDOM } from "jsdom";
import createDOMPurify from "dompurify";
import React, { act } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { createServer as createViteServer } from "vite";

import { DEFAULT_PREFERENCES } from "../src/workspace/preferences.mjs";

const TESTS_DIR = path.dirname(fileURLToPath(import.meta.url));
const UI_DIR = path.resolve(TESTS_DIR, "..");
const WORKSPACE_CSS_PATH = path.join(UI_DIR, "src", "styles", "workspace.css");
const dompurify = createDOMPurify(new JSDOM("").window);

async function loadComponents() {
  const vite = await createViteServer({
    root: UI_DIR,
    logLevel: "silent",
    server: { middlewareMode: true, hmr: false, ws: false },
    appType: "custom",
    optimizeDeps: { noDiscovery: true },
  });
  const [
    { CommandPalette },
    { Sidebar },
    { TocRail },
    { PageEditorShell },
    { ProposalsView },
    { WikiHealthView },
    { ArticleReader },
  ] = await Promise.all([
    vite.ssrLoadModule("/src/components/CommandPalette.jsx"),
    vite.ssrLoadModule("/src/components/Sidebar.jsx"),
    vite.ssrLoadModule("/src/components/TocRail.jsx"),
    vite.ssrLoadModule("/src/components/PageEditorShell.jsx"),
    vite.ssrLoadModule("/src/components/ProposalsView.jsx"),
    vite.ssrLoadModule("/src/components/WikiHealthView.jsx"),
    vite.ssrLoadModule("/src/components/ArticleReader.jsx"),
  ]);
  return {
    vite,
    CommandPalette,
    Sidebar,
    TocRail,
    PageEditorShell,
    ProposalsView,
    WikiHealthView,
    ArticleReader,
  };
}

function installJsdomGlobals() {
  const dom = new JSDOM('<!doctype html><html><body><div id="root"></div></body></html>', {
    url: "http://127.0.0.1/knowledge",
  });
  const prev = {
    window: globalThis.window,
    document: globalThis.document,
    navigator: globalThis.navigator,
    HTMLElement: globalThis.HTMLElement,
    Node: globalThis.Node,
    Event: globalThis.Event,
    MouseEvent: globalThis.MouseEvent,
    KeyboardEvent: globalThis.KeyboardEvent,
    CustomEvent: globalThis.CustomEvent,
    IS_REACT_ACT_ENVIRONMENT: globalThis.IS_REACT_ACT_ENVIRONMENT,
  };
  globalThis.window = dom.window;
  globalThis.document = dom.window.document;
  Object.defineProperty(globalThis, "navigator", {
    value: dom.window.navigator,
    configurable: true,
  });
  globalThis.HTMLElement = dom.window.HTMLElement;
  globalThis.Node = dom.window.Node;
  globalThis.Event = dom.window.Event;
  globalThis.MouseEvent = dom.window.MouseEvent;
  globalThis.KeyboardEvent = dom.window.KeyboardEvent;
  globalThis.CustomEvent = dom.window.CustomEvent;
  globalThis.IS_REACT_ACT_ENVIRONMENT = true;

  return {
    dom,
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

test("CommandPalette exposes combobox ARIA, scrolls active options into view, traps Tab, restores focus on Escape, and shows search errors inline", async () => {
  const { vite, CommandPalette } = await loadComponents();
  const env = installJsdomGlobals();
  const scrolledIds = [];
  env.dom.window.HTMLElement.prototype.scrollIntoView = function scrollIntoView() {
    if (this.id) scrolledIds.push(this.id);
  };

  try {
    const { createRoot } = await import("react-dom/client");
    const rootEl = env.dom.window.document.getElementById("root");
    const root = createRoot(rootEl);

    let failSearch = false;
    const apiClient = {
      async listPages({ space }) {
        if (failSearch) {
          throw new Error("Gateway unavailable");
        }
        return {
          pages:
            space === "team"
              ? [
                  { space: "team", page: "home", title: "Team Home" },
                  { space: "team", page: "deploy", title: "Deploy Guide" },
                ]
              : [{ space: "personal", page: "notes", title: "My Notes" }],
        };
      },
    };

    function Harness() {
      const [open, setOpen] = React.useState(false);
      return React.createElement(
        "div",
        null,
        React.createElement(
          "button",
          {
            type: "button",
            "data-testid": "open-palette-btn",
            onClick: () => setOpen(true),
          },
          "Quick switcher…",
        ),
        React.createElement(CommandPalette, {
          open,
          space: "team",
          prefs: DEFAULT_PREFERENCES,
          apiClient,
          onClose: () => setOpen(false),
          onOpenPage: () => {},
          onNewPage: () => {},
          onSelectView: () => {},
          onUpdatePrefs: () => {},
          onDownloadExport: () => {},
        }),
      );
    }

    await act(async () => {
      root.render(React.createElement(Harness));
    });

    const openerBtn = rootEl.querySelector('[data-testid="open-palette-btn"]');
    openerBtn.focus();
    assert.equal(env.dom.window.document.activeElement, openerBtn);

    await act(async () => {
      openerBtn.click();
      await sleep(160);
    });

    const input = rootEl.querySelector('[data-testid="palette-input"]');
    assert.ok(input, "Expected palette input");
    assert.equal(input.getAttribute("role"), "combobox");
    assert.equal(input.getAttribute("aria-autocomplete"), "list");
    assert.equal(input.getAttribute("aria-expanded"), "true");
    assert.equal(input.getAttribute("aria-controls"), "kb-palette-listbox");
    assert.equal(input.getAttribute("aria-activedescendant"), "kb-palette-opt-0");
    assert.equal(env.dom.window.document.activeElement, input);

    const listbox = rootEl.querySelector("#kb-palette-listbox");
    assert.ok(listbox, "Expected listbox with id matching aria-controls");
    assert.equal(listbox.getAttribute("role"), "listbox");

    // ArrowDown moves aria-activedescendant and scrolls the active option into view.
    scrolledIds.length = 0;
    await act(async () => {
      input.dispatchEvent(
        new env.dom.window.KeyboardEvent("keydown", { key: "ArrowDown", bubbles: true, cancelable: true }),
      );
    });
    assert.equal(input.getAttribute("aria-activedescendant"), "kb-palette-opt-1");
    assert.ok(scrolledIds.includes("kb-palette-opt-1"), "Expected active option to scroll into view");

    // Tab stays inside the modal combobox without escaping focus.
    const tabEvent = new env.dom.window.KeyboardEvent("keydown", {
      key: "Tab",
      bubbles: true,
      cancelable: true,
    });
    await act(async () => {
      input.dispatchEvent(tabEvent);
    });
    assert.equal(tabEvent.defaultPrevented, true);
    assert.equal(env.dom.window.document.activeElement, input);

    // Home/End stay available for text cursor movement inside the search input.
    const homeEvent = new env.dom.window.KeyboardEvent("keydown", {
      key: "Home",
      bubbles: true,
      cancelable: true,
    });
    await act(async () => {
      input.dispatchEvent(homeEvent);
    });
    assert.equal(homeEvent.defaultPrevented, false);

    // Escape closes the palette and restores focus to the opener button.
    await act(async () => {
      input.dispatchEvent(
        new env.dom.window.KeyboardEvent("keydown", { key: "Escape", bubbles: true, cancelable: true }),
      );
    });
    assert.equal(rootEl.querySelector('[data-testid="command-palette"]'), null);
    assert.equal(env.dom.window.document.activeElement, openerBtn);

    // Reopen when search fails: inline role="alert" is rendered rather than failing silently.
    failSearch = true;
    await act(async () => {
      openerBtn.click();
      await sleep(160);
    });
    const alertEl = rootEl.querySelector('[data-testid="palette-error"]');
    assert.ok(alertEl, "Expected inline error banner when page search fails");
    assert.equal(alertEl.getAttribute("role"), "alert");
    assert.match(alertEl.textContent, /Gateway unavailable/);

    await act(async () => {
      root.unmount();
    });
  } finally {
    env.cleanup();
    await vite.close();
  }
});

test("Sidebar uses semantic nav + aria-current, surfaces directory errors with Retry, and wires Export ZIP disclosure + Escape", async () => {
  const { vite, Sidebar } = await loadComponents();
  const env = installJsdomGlobals();
  try {
    const { createRoot } = await import("react-dom/client");
    const rootEl = env.dom.window.document.getElementById("root");
    const root = createRoot(rootEl);

    let retries = 0;
    const baseProps = {
      assistantName: "Universal Agents",
      view: "article",
      space: "team",
      status: "active",
      query: "",
      pages: [],
      total: 0,
      offset: 0,
      loadingList: false,
      listError: "Could not load pages.",
      selectedSlug: "home",
      pendingProposals: 2,
      exportBusy: false,
      exportNotice: "",
      onSelectView: () => {},
      onSelectSpace: () => {},
      onChangeStatus: () => {},
      onChangeQuery: () => {},
      onChangeOffset: () => {},
      onRetryList: () => {
        retries += 1;
      },
      onSelectPage: () => {},
      onNewPage: () => {},
      onOpenPalette: () => {},
      onDownloadExport: () => {},
    };

    await act(async () => {
      root.render(React.createElement(Sidebar, baseProps));
    });

    // Workspace sections use <nav> with aria-current="page" instead of an invalid role="tablist".
    const sectionsNav = rootEl.querySelector('nav[aria-label="Workspace sections"]');
    assert.ok(sectionsNav, "Expected <nav aria-label='Workspace sections'>");
    assert.equal(rootEl.querySelector('[role="tablist"]'), null);
    assert.equal(rootEl.querySelector('[data-testid="nav-team"]').getAttribute("aria-current"), "page");
    assert.equal(rootEl.querySelector('[data-testid="nav-personal"]').getAttribute("aria-current"), null);
    assert.equal(rootEl.querySelector('[data-testid="nav-proposals"]').getAttribute("aria-current"), null);

    // Inline error alert + Retry button when sidebar directory fails.
    const errEl = rootEl.querySelector('[data-testid="sidebar-list-error"]');
    assert.ok(errEl, "Expected sidebar directory error banner");
    assert.equal(errEl.getAttribute("role"), "alert");
    const retryBtn = errEl.querySelector("button");
    assert.ok(retryBtn, "Expected Retry button inside sidebar error banner");
    await act(async () => {
      retryBtn.click();
    });
    assert.equal(retries, 1);

    // Empty current-pages filter matches the UI label ("current pages", not "active pages").
    await act(async () => {
      root.render(React.createElement(Sidebar, { ...baseProps, listError: "" }));
    });
    assert.match(rootEl.querySelector(".kb-dir-list").textContent, /No current pages match this filter/);

    // Export ZIP disclosure sets aria-expanded / aria-controls and closes on Escape restoring focus.
    const exportBtn = rootEl.querySelector('[data-testid="export-menu-btn"]');
    assert.equal(exportBtn.getAttribute("aria-expanded"), "false");
    assert.equal(exportBtn.getAttribute("aria-controls"), "kb-export-menu");

    await act(async () => {
      exportBtn.click();
    });
    assert.equal(exportBtn.getAttribute("aria-expanded"), "true");
    const exportMenu = rootEl.querySelector("#kb-export-menu");
    assert.ok(exportMenu, "Expected #kb-export-menu when expanded");
    const mdBtn = rootEl.querySelector('[data-testid="export-markdown-btn"]');
    mdBtn.focus();

    await act(async () => {
      mdBtn.dispatchEvent(
        new env.dom.window.KeyboardEvent("keydown", { key: "Escape", bubbles: true, cancelable: true }),
      );
    });
    assert.equal(exportBtn.getAttribute("aria-expanded"), "false");
    assert.equal(rootEl.querySelector("#kb-export-menu"), null);
    assert.equal(env.dom.window.document.activeElement, exportBtn);

    await act(async () => {
      root.unmount();
    });
  } finally {
    env.cleanup();
    await vite.close();
  }
});

test("TocRail, PageEditorShell, ProposalsView, WikiHealthView, and ArticleReader expose current/busy/status semantics and responsive layout classes", async () => {
  const {
    vite,
    TocRail,
    PageEditorShell,
    ProposalsView,
    WikiHealthView,
    ArticleReader,
  } = await loadComponents();

  try {
    // TocRail sets aria-current="location" on the active heading only.
    const tocHtml = renderToStaticMarkup(
      React.createElement(TocRail, {
        headings: [
          { slug: "overview", text: "Overview", level: 2 },
          { slug: "rollback", text: "Rollback", level: 2 },
        ],
        activeSlug: "rollback",
      }),
    );
    const tocDoc = new JSDOM(`<body>${tocHtml}</body>`).window.document;
    const tocBtns = Array.from(tocDoc.querySelectorAll(".kb-toc-link"));
    assert.equal(tocBtns[0].getAttribute("aria-current"), null);
    assert.equal(tocBtns[1].getAttribute("aria-current"), "location");

    // PageEditorShell uses responsive .kb-editor-meta-grid instead of hardcoded 2-col inline grid.
    const editorHtml = renderToStaticMarkup(
      React.createElement(PageEditorShell, {
        mode: "create",
        space: "team",
        initialPage: { slug: "runbook", title: "Runbook", body: "" },
        apiClient: {},
        onSaved: () => {},
        onCancel: () => {},
      }),
    );
    const editorDoc = new JSDOM(`<body>${editorHtml}</body>`).window.document;
    assert.ok(editorDoc.querySelector(".kb-editor-meta-grid"), "Expected responsive .kb-editor-meta-grid");

    // ArticleReader shows busy label & aria-busy="true" when actionBusy is true.
    const articleHtml = renderToStaticMarkup(
      React.createElement(ArticleReader, {
        page: {
          space: "team",
          page: "home",
          title: "Home",
          revision: 2,
          status: "active",
          body: "Hello world.",
        },
        actionBusy: true,
        apiClient: {},
        previewCacheRef: { current: new Map() },
        onOpenPage: () => {},
        onCreateMissingPage: () => {},
        dompurify,
      }),
    );
    const articleDoc = new JSDOM(`<body>${articleHtml}</body>`).window.document;
    const archiveBtn = articleDoc.querySelector('[data-testid="archive-page-btn"]');
    assert.equal(archiveBtn.getAttribute("aria-busy"), "true");
    assert.equal(archiveBtn.textContent.trim(), "Archiving…");
    assert.equal(articleDoc.querySelector('[data-testid="page-mark"]'), null, "Team pages carry no mark");

    // A personal page says in words who may hear about it, with a button for each choice left.
    const personalPage = fields => {
      const html = renderToStaticMarkup(
        React.createElement(ArticleReader, {
          page: { space: "personal", page: "travel", title: "Travel", revision: 1, status: "active", body: "Hi.", ...fields },
          onMark: () => {},
          apiClient: {},
          previewCacheRef: { current: new Map() },
          onOpenPage: () => {},
          onCreateMissingPage: () => {},
          dompurify,
        }),
      );
      const row = new JSDOM(`<body>${html}</body>`).window.document.querySelector('[data-testid="page-mark"]');
      return [row.querySelector(".kb-mark").textContent, [...row.querySelectorAll("button")].map(b => b.textContent)];
    };
    assert.deepEqual(personalPage({}), ["Not reviewed · treated as sensitive", ["Keep sensitive", "Fine to mention"]]);
    assert.deepEqual(personalPage({ sensitivity: "ordinary", marked_by: "person" }), ["Fine to mention in groups", ["Mark sensitive"]]);
    assert.deepEqual(personalPage({ status: "archived" })[1], []);

    // ProposalsView marks selected row with aria-pressed + .is-active and uses role="status" for loading.
    const env = installJsdomGlobals();
    try {
      const { createRoot } = await import("react-dom/client");
      const rootEl = env.dom.window.document.getElementById("root");
      const root = createRoot(rootEl);
      const propApi = {
        async getAdvanceApproval() {
          return { advance_approval: { available: true, on: false, description: "Review first." } };
        },
        async listContributions() {
          return {
            total: 1,
            contributions: [
              {
                contribution_id: "c1",
                kind: "edit",
                page: "deploy",
                title: "Deploy Guide",
                agent_type: "KnowledgeCuratorAgent",
                created_at_utc: "2026-12-24T12:00:00Z",
              },
            ],
          };
        },
        async readContribution() {
          return {
            contribution: {
              contribution_id: "c1",
              kind: "edit",
              page: "deploy",
              title: "Deploy Guide",
              agent_type: "KnowledgeCuratorAgent",
              body: "Updated body",
              current: { revision: 1, body: "Old body" },
            },
          };
        },
      };

      await act(async () => {
        root.render(
          React.createElement(ProposalsView, {
            apiClient: propApi,
            onCountsChanged: () => {},
            onOpenPage: () => {},
          }),
        );
        await sleep(30);
      });

      const rowBtn = Array.from(rootEl.querySelectorAll("button")).find(
        b => b.textContent.trim() === "Deploy Guide",
      );
      assert.ok(rowBtn, "Expected proposal row button");
      assert.equal(rowBtn.getAttribute("aria-pressed"), "false");

      await act(async () => {
        rowBtn.click();
        await sleep(30);
      });
      assert.equal(rowBtn.getAttribute("aria-pressed"), "true");
      assert.ok(rowBtn.classList.contains("is-active"));
      assert.ok(rootEl.querySelector('[data-testid="proposal-detail"]'));

      // WikiHealthView renders responsive .kb-health-row items.
      const healthApi = {
        async health() {
          return {
            counts: { stale_pages: 1, open_notes: 1, frozen_pages: 1 },
            broken_links: [],
            orphans: [],
            stale_pages: [{ space: "team", page: "old", title: "Old Guide", age_days: 200, updated_at_utc: "2026-01-01T00:00:00Z" }],
            open_notes: [{ space: "team", page: "notes", title: "Notes Page", open_note_count: 2 }],
            frozen_pages: [{ space: "team", page: "frozen", title: "Frozen Page", frozen_until_utc: "2027-01-01T00:00:00Z" }],
          };
        },
      };
      await act(async () => {
        root.render(
          React.createElement(WikiHealthView, {
            apiClient: healthApi,
            initialSpace: "team",
            onOpenPage: () => {},
            onCreateMissingPage: () => {},
          }),
        );
        await sleep(30);
      });
      assert.equal(rootEl.querySelectorAll(".kb-health-row").length, 3);

      await act(async () => {
        root.unmount();
      });
    } finally {
      env.cleanup();
    }

    // CSS includes wrapping rules for narrow viewports.
    const css = fs.readFileSync(WORKSPACE_CSS_PATH, "utf8");
    assert.match(css, /\.kb-switch-row\s*\{[^}]*flex-wrap:\s*wrap/);
    assert.match(css, /\.kb-editor-meta-grid\s*\{[^}]*repeat\(auto-fit,\s*minmax\(220px,\s*1fr\)\)/);
    assert.match(css, /\.kb-health-row\s*\{[^}]*flex-wrap:\s*wrap/);
    assert.match(css, /\.kb-dir-title\s*\{[^}]*overflow-wrap:\s*anywhere/);
  } finally {
    await vite.close();
  }
});
