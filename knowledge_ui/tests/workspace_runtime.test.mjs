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
  diagramHasBlockedImage,
  highlightCodeBlocks,
  renderMermaidBlocks,
  renderSingleMermaidDiagram,
  resolveArticleHashTarget,
} from "../src/workspace/renderRuntime.mjs";
import { MERMAID_CONFIG } from "../src/markdown/sanitizer.mjs";
import { renderMarkdownToSafeHtml } from "../src/markdown/reader.mjs";

test("preferences persist safely, normalize unknown values, and format person-free URLs", () => {
  const store = new Map();
  const fakeStorage = {
    getItem: k => (store.has(k) ? store.get(k) : null),
    setItem: (k, v) => store.set(k, String(v)),
  };

  assert.deepEqual(loadPreferences(fakeStorage), DEFAULT_PREFERENCES);
  assert.equal(DEFAULT_PREFERENCES.width, "wide");
  savePreferences(
    {
      mode: "dark",
      width: "full",
      size: "l",
      sidebar: false,
      rail: false,
      designs: false,
      highContrast: true,
    },
    fakeStorage,
  );
  assert.deepEqual(loadPreferences(fakeStorage), {
    mode: "dark",
    width: "full",
    size: "l",
    sidebar: false,
    rail: false,
    designs: false,
    highContrast: true,
    singleKeyShortcuts: true,
  });

  // Invalid stored values fall back cleanly.
  fakeStorage.setItem(
    PREFERENCES_STORAGE_KEY,
    JSON.stringify({ mode: "neon", width: "huge", size: "xl", sidebar: "no", highContrast: 1 }),
  );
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
  assert.equal(savePreferences({ mode: "dark" }, brokenStorage).mode, "dark");

  const dom = new JSDOM("<!doctype html><html><body></body></html>");
  applyPreferencesToDocument(
    {
      mode: "dark",
      width: "comfortable",
      size: "s",
      sidebar: false,
      rail: true,
      designs: false,
      highContrast: true,
    },
    dom.window.document,
    dom.window,
  );
  const root = dom.window.document.documentElement;
  assert.equal(root.getAttribute("data-color-mode"), "dark");
  assert.equal(root.getAttribute("data-color-pref"), "dark");
  assert.equal(root.getAttribute("data-width"), "comfortable");
  assert.equal(root.getAttribute("data-size"), "s");
  assert.equal(root.getAttribute("data-sidebar"), "off");
  assert.equal(root.getAttribute("data-rail"), "on");
  assert.equal(root.getAttribute("data-designs"), "off");
  assert.equal(root.getAttribute("data-vl-contrast"), "high");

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
    mermaidAPI: {
      async getDiagramFromText() {
        return { db: { getVertices: () => new Map([["A", { text: "A" }]]) } };
      },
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

test("renderMermaidBlocks re-initializes Mermaid with high-contrast colors on Dark and High Contrast modes (C04, C74)", async () => {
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
    mermaidAPI: {
      async getDiagramFromText() {
        return { db: { getVertices: () => new Map([["A", { text: "A" }]]) } };
      },
    },
    async render(_id, _src) {
      return { svg: "<svg><line stroke='#ffffff'/><text>A</text></svg>" };
    },
  };

  await renderMermaidBlocks(root, rendered.mermaidBlocks, {
    mermaidLib: fakeMermaid,
    dompurify: purifier,
    theme: "light",
  });
  await renderMermaidBlocks(root, rendered.mermaidBlocks, {
    mermaidLib: fakeMermaid,
    dompurify: purifier,
    theme: "dark",
  });
  await renderMermaidBlocks(root, rendered.mermaidBlocks, {
    mermaidLib: fakeMermaid,
    dompurify: purifier,
    theme: "high-contrast-dark",
  });
  await renderMermaidBlocks(root, rendered.mermaidBlocks, {
    mermaidLib: fakeMermaid,
    dompurify: purifier,
    theme: "high-contrast-light",
  });

  assert.ok(initCalls.length >= 4);
  const darkCfg = initCalls.find(c => c.theme === "dark" && c.themeVariables?.background === "#181a1e");
  const hcDarkCfg = initCalls.find(
    c => c.theme === "dark" && c.themeVariables?.background === "#000000",
  );
  const hcLightCfg = initCalls.find(
    c => c.theme === "default" && c.themeVariables?.lineColor === "#000000",
  );
  assert.ok(darkCfg, "Dark mode should initialize Mermaid with dark theme variables");
  assert.equal(darkCfg.securityLevel, "strict");
  assert.ok(darkCfg.secure.includes("theme"));
  assert.ok(hcDarkCfg, "High Contrast Dark should initialize Mermaid with pure white lines on black");
  assert.equal(hcDarkCfg.themeVariables.lineColor, "#ffffff");
  assert.equal(hcDarkCfg.themeVariables.primaryTextColor, "#ffffff");
  assert.ok(hcLightCfg, "High Contrast Light should initialize Mermaid with pure black lines on white");
  assert.equal(hcLightCfg.themeVariables.background, "#ffffff");
});

test("oversized Mermaid blocks skip cleanup and Mermaid rendering and show the error fallback immediately (C113)", async () => {
  const dom = new JSDOM("<!doctype html><html><body><div id='root'></div></body></html>");
  const purifier = createDOMPurify(dom.window);
  const root = dom.window.document.getElementById("root");

  const oversizedDiagram = `flowchart LR\nA${"@".repeat(60000)}${"{img}".repeat(60000)}`;
  assert.ok(oversizedDiagram.length > MERMAID_CONFIG.maxTextSize);
  const md = `\`\`\`mermaid\n${oversizedDiagram}\n\`\`\``;

  const start = performance.now();
  const rendered = renderMarkdownToSafeHtml(md, { dompurify: purifier });
  root.innerHTML = rendered.html;

  assert.equal(rendered.mermaidBlocks.length, 1);
  assert.equal(rendered.mermaidBlocks[0].tooLarge, true);
  assert.equal(rendered.mermaidBlocks[0].renderSource, "");

  let mermaidRenderCalled = false;
  const fakeMermaid = {
    initialize() {
      mermaidRenderCalled = true;
    },
    async render() {
      mermaidRenderCalled = true;
      return { svg: "<svg></svg>" };
    },
  };

  const count = await renderMermaidBlocks(root, rendered.mermaidBlocks, {
    mermaidLib: fakeMermaid,
    dompurify: purifier,
  });
  const single = await renderSingleMermaidDiagram(oversizedDiagram, {
    mermaidLib: fakeMermaid,
    dompurify: purifier,
  });
  const elapsedMs = performance.now() - start;

  assert.equal(count, 0);
  assert.equal(mermaidRenderCalled, false, "Mermaid should not be initialized or called for oversized blocks");
  assert.equal(root.querySelector('[data-mermaid-source="0"]')?.getAttribute("data-mermaid-state"), "error");
  assert.ok(root.textContent.includes("Diagram could not be rendered"));
  assert.equal(single.ok, false);
  assert.equal(single.tooLarge, true);
  assert.ok(single.error.includes("50,000"));
  assert.ok(elapsedMs < 1000, `Expected oversized Mermaid fallback in <1s, took ${elapsedMs.toFixed(0)}ms`);
});

test("Mermaid parser-level image guard blocks flowchart img nodes, sequence actor icon URLs, and missing parser API before render (C114)", async () => {
  assert.equal(
    diagramHasBlockedImage({ db: { getVertices: () => new Map([["A", { text: "Resize img tool" }]]) } }),
    false,
  );
  assert.equal(
    diagramHasBlockedImage({ db: { getVertices: () => new Map([["A", { img: "/api/web-chat/status" }]]) } }),
    true,
  );
  assert.equal(
    diagramHasBlockedImage({ db: { getActors: () => new Map([["A", { properties: { icon: "@local-ref" } }]]) } }),
    false,
  );
  assert.equal(
    diagramHasBlockedImage({ db: { getActors: () => new Map([["A", { properties: { icon: "/api/web-chat/status" } }]]) } }),
    true,
  );

  const dom = new JSDOM("<!doctype html><html><body><div id='root'></div></body></html>");
  const purifier = createDOMPurify(dom.window);
  const root = dom.window.document.getElementById("root");
  const md = [
    "```mermaid",
    'flowchart LR',
    '  A@{ label: "x',
    '%% " }',
    '", img: "/api/web-chat/status" }',
    "  A --> B",
    "```",
  ].join("\n");
  const rendered = renderMarkdownToSafeHtml(md, { dompurify: purifier });
  root.innerHTML = rendered.html;

  let renderCalls = 0;
  const imgMermaid = {
    initialize() {},
    mermaidAPI: {
      async getDiagramFromText() {
        return {
          db: {
            getVertices: () => new Map([["A", { img: "/api/web-chat/status" }]]),
          },
        };
      },
    },
    async render() {
      renderCalls += 1;
      return { svg: "<svg></svg>" };
    },
  };

  const blockCount = await renderMermaidBlocks(root, rendered.mermaidBlocks, {
    mermaidLib: imgMermaid,
    dompurify: purifier,
  });
  const singleRes = await renderSingleMermaidDiagram(rendered.mermaidBlocks[0].source, {
    mermaidLib: imgMermaid,
    dompurify: purifier,
  });

  assert.equal(blockCount, 0);
  assert.equal(renderCalls, 0, "mermaid.render must never be called when parsed diagram has a blocked image");
  assert.equal(root.querySelector('[data-mermaid-source="0"]')?.getAttribute("data-mermaid-state"), "error");
  assert.ok(root.textContent.includes("embedded images are disabled"));
  assert.equal(singleRes.ok, false);
  assert.equal(singleRes.blockedImage, true);
  assert.ok(singleRes.error.includes("embedded images are disabled"));

  // Fail closed when mermaidAPI.getDiagramFromText is missing (e.g. unexpected Mermaid API change).
  let failClosedRenderCalls = 0;
  const brokenApiMermaid = {
    initialize() {},
    async render() {
      failClosedRenderCalls += 1;
      return { svg: "<svg></svg>" };
    },
  };
  root.innerHTML = rendered.html;
  const failClosedCount = await renderMermaidBlocks(root, rendered.mermaidBlocks, {
    mermaidLib: brokenApiMermaid,
    dompurify: purifier,
  });
  assert.equal(failClosedCount, 0);
  assert.equal(failClosedRenderCalls, 0);
  assert.equal(root.querySelector('[data-mermaid-source="0"]')?.getAttribute("data-mermaid-state"), "error");
  await assert.rejects(
    () =>
      renderSingleMermaidDiagram("flowchart LR\nA-->B", {
        mermaidLib: brokenApiMermaid,
        dompurify: purifier,
      }),
    /getDiagramFromText/,
  );
  assert.equal(failClosedRenderCalls, 0);

  // Concurrent renderSingleMermaidDiagram calls are serialized so shared Mermaid parser state cannot interleave.
  const events = [];
  let active = 0;
  let maxConcurrent = 0;
  const serialMermaid = {
    initialize() {},
    mermaidAPI: {
      async getDiagramFromText(text) {
        active += 1;
        maxConcurrent = Math.max(maxConcurrent, active);
        events.push(`parse:${text.trim()}`);
        await new Promise(r => setTimeout(r, 15));
        return { db: { getVertices: () => new Map() } };
      },
    },
    async render(_id, text) {
      events.push(`render:${text.trim()}`);
      await new Promise(r => setTimeout(r, 10));
      active -= 1;
      return { svg: `<svg><text>${text.trim()}</text></svg>` };
    },
  };
  const [r1, r2] = await Promise.all([
    renderSingleMermaidDiagram("graph LR\nA-->B", { mermaidLib: serialMermaid, dompurify: purifier }),
    renderSingleMermaidDiagram("graph LR\nC-->D", { mermaidLib: serialMermaid, dompurify: purifier }),
  ]);
  assert.equal(r1.ok, true);
  assert.equal(r2.ok, true);
  assert.equal(maxConcurrent, 1, "Mermaid parse+render calls should not interleave concurrently");
  assert.deepEqual(events, [
    "parse:graph LR\nA-->B",
    "render:graph LR\nA-->B",
    "parse:graph LR\nC-->D",
    "render:graph LR\nC-->D",
  ]);
});
