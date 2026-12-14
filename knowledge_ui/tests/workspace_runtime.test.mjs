import test from "node:test";
import assert from "node:assert/strict";
import { JSDOM } from "jsdom";
import createDOMPurify from "dompurify";

import {
  DEFAULT_PREFERENCES,
  PREFERENCES_STORAGE_KEY,
  applyPreferencesToDocument,
  formatEditorName,
  formatLocationUrl,
  loadPreferences,
  parseLocationState,
  savePreferences,
  titleFromSlug,
} from "../src/workspace/preferences.mjs";
import {
  highlightCodeBlocks,
  renderMermaidBlocks,
  resolveArticleHashTarget,
} from "../src/workspace/renderRuntime.mjs";
import { renderMarkdownToSafeHtml } from "../src/markdown/reader.mjs";

test("preferences persist safely, normalize unknown values, and format person-free URLs", () => {
  const store = new Map();
  const fakeStorage = {
    getItem: k => (store.has(k) ? store.get(k) : null),
    setItem: (k, v) => store.set(k, String(v)),
  };

  assert.deepEqual(loadPreferences(fakeStorage), DEFAULT_PREFERENCES);
  savePreferences({ theme: "ink", font: "serif", width: "wide" }, fakeStorage);
  assert.deepEqual(loadPreferences(fakeStorage), { theme: "ink", font: "serif", width: "wide" });

  // Invalid stored values fall back cleanly.
  fakeStorage.setItem(PREFERENCES_STORAGE_KEY, JSON.stringify({ theme: "neon", font: "comic", width: "huge" }));
  assert.deepEqual(loadPreferences(fakeStorage), DEFAULT_PREFERENCES);

  // Storage throwing errors never crashes.
  const brokenStorage = {
    getItem: () => {
      throw new Error("denied");
    },
    setItem: () => {
      throw new Error("quota");
    },
  };
  assert.deepEqual(loadPreferences(brokenStorage), DEFAULT_PREFERENCES);
  assert.deepEqual(savePreferences({ theme: "sepia" }, brokenStorage).theme, "sepia");

  const dom = new JSDOM("<!doctype html><html><body></body></html>");
  applyPreferencesToDocument({ theme: "contrast", font: "serif", width: "wide" }, dom.window.document);
  assert.equal(dom.window.document.documentElement.getAttribute("data-theme"), "contrast");
  assert.equal(dom.window.document.documentElement.getAttribute("data-font"), "serif");
  assert.equal(dom.window.document.documentElement.getAttribute("data-width"), "wide");

  assert.deepEqual(parseLocationState("?space=personal&page=notes&revision=3"), {
    view: "article",
    space: "personal",
    page: "notes",
    revision: 3,
  });
  assert.equal(
    formatLocationUrl({ view: "article", space: "team", page: "release-process", revision: 2 }),
    "/knowledge?space=team&page=release-process&revision=2",
  );
  assert.equal(formatLocationUrl({ view: "health", space: "personal" }), "/knowledge?view=health&space=personal");
  assert.equal(titleFromSlug("rollback-plan"), "Rollback plan");
  assert.equal(formatEditorName({ kind: "agent", agent_type: "KnowledgeCuratorAgent" }), "KnowledgeCuratorAgent");
});

test("highlightCodeBlocks highlights local grammars safely without injecting HTML", () => {
  const dom = new JSDOM(
    '<!doctype html><html><body><div id="root"><pre data-code-lang="python"><code data-code-lang="python">def greet():\n    return "&lt;script&gt;alert(1)&lt;/script&gt;"</code></pre></div></body></html>',
  );
  const root = dom.window.document.getElementById("root");
  const count = highlightCodeBlocks(root, dom.window.document);
  assert.equal(count, 1);
  assert.equal(root.querySelectorAll("script").length, 0);
  assert.ok(root.querySelectorAll("span.hljs-keyword").length >= 1);
  assert.ok(root.textContent.includes("<script>alert(1)</script>"));
});

test("renderMermaidBlocks enforces strict config, sanitizes directives and SVG output, and falls back on errors", async () => {
  const dom = new JSDOM("<!doctype html><html><body><div id='root'></div></body></html>");
  const purifier = createDOMPurify(dom.window);
  const root = dom.window.document.getElementById("root");

  const md = [
    "```mermaid",
    "%%{init: {'theme': 'dark'}}%%",
    "graph TD",
    "  A --> B",
    '  click A "javascript:alert(1)"',
    "```",
  ].join("\n");
  const rendered = renderMarkdownToSafeHtml(md, { dompurify: purifier });
  root.innerHTML = rendered.html;

  let initCfg = null;
  let receivedSource = "";
  const fakeMermaid = {
    initialize(cfg) {
      initCfg = cfg;
    },
    async render(_id, src) {
      receivedSource = src;
      return {
        svg: '<svg xmlns="http://www.w3.org/2000/svg"><script>alert(1)</script><foreignObject>bad</foreignObject><a href="javascript:alert(1)"><g onload="evil()"><text>Safe</text></g></a></svg>',
      };
    },
  };

  const count = await renderMermaidBlocks(root, rendered.mermaidBlocks, {
    mermaidLib: fakeMermaid,
    dompurify: purifier,
  });
  assert.equal(count, 1);
  assert.equal(initCfg.securityLevel, "strict");
  assert.ok(!receivedSource.includes("%%{init"));
  assert.equal(root.querySelectorAll("script, foreignObject").length, 0);
  assert.ok(!root.innerHTML.includes("onload"));
  assert.ok(!root.innerHTML.includes("javascript:"));
  assert.ok(root.textContent.includes("Safe"));
});

test("resolveArticleHashTarget resolves footnote references before matching heading slugs (C66.5)", () => {
  const dom = new JSDOM("<!doctype html><html><body><div id='root'></div></body></html>");
  const purifier = createDOMPurify(dom.window);
  const root = dom.window.document.getElementById("root");

  const md = [
    "## fn src",
    "",
    "See the [heading](#fn-src) and the footnote[^src].",
    "",
    "[^src]: Footnote body text.",
  ].join("\n");
  const rendered = renderMarkdownToSafeHtml(md, { dompurify: purifier });
  root.innerHTML = rendered.html;

  const fnAnchor = root.querySelector('sup[data-footnote-ref="src"] a');
  assert.ok(fnAnchor, "footnote link should render");
  const fnTarget = resolveArticleHashTarget(root, fnAnchor);
  assert.equal(fnTarget?.kind, "footnote");
  assert.equal(fnTarget?.element?.getAttribute("data-footnote-def"), "src");

  const headingAnchor = Array.from(root.querySelectorAll('a[href="#fn-src"]')).find(
    a => !a.closest("sup[data-footnote-ref]"),
  );
  assert.ok(headingAnchor, "heading link should render");
  const headingTarget = resolveArticleHashTarget(root, headingAnchor);
  assert.equal(headingTarget?.kind, "heading");
  assert.equal(headingTarget?.element?.getAttribute("data-heading-slug"), "fn-src");
});

test("renderMermaidBlocks re-initializes Mermaid with high-contrast dark colors on Ink and High Contrast themes (C04, C74)", async () => {
  const dom = new JSDOM("<!doctype html><html><body><div id='root'></div></body></html>");
  const purifier = createDOMPurify(dom.window);
  const root = dom.window.document.getElementById("root");

  const rendered = renderMarkdownToSafeHtml("```mermaid\ngraph LR\n  A --> B\n```", {
    dompurify: purifier,
  });
  root.innerHTML = rendered.html;

  const initCalls = [];
  const fakeMermaid = {
    initialize(cfg) {
      initCalls.push(cfg);
    },
    async render(_id, _src) {
      return { svg: "<svg><line stroke='#ffffff'/><text>A</text></svg>" };
    },
  };

  await renderMermaidBlocks(root, rendered.mermaidBlocks, {
    mermaidLib: fakeMermaid,
    dompurify: purifier,
    theme: "paper",
  });
  await renderMermaidBlocks(root, rendered.mermaidBlocks, {
    mermaidLib: fakeMermaid,
    dompurify: purifier,
    theme: "ink",
  });
  await renderMermaidBlocks(root, rendered.mermaidBlocks, {
    mermaidLib: fakeMermaid,
    dompurify: purifier,
    theme: "contrast",
  });

  assert.ok(initCalls.length >= 2);
  const inkCfg = initCalls.find(c => c.theme === "dark" && c.themeVariables?.background === "#1b1d22");
  const contrastCfg = initCalls.find(
    c => c.theme === "dark" && c.themeVariables?.background === "#000000",
  );
  assert.ok(inkCfg, "Ink theme should initialize Mermaid with dark theme variables");
  assert.equal(inkCfg.securityLevel, "strict");
  assert.ok(inkCfg.secure.includes("theme"));
  assert.ok(contrastCfg, "High Contrast theme should initialize Mermaid with pure white lines on black");
  assert.equal(contrastCfg.themeVariables.lineColor, "#ffffff");
  assert.equal(contrastCfg.themeVariables.primaryTextColor, "#ffffff");
});
