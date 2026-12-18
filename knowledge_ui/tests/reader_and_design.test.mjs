import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import createDOMPurify from "dompurify";
import { JSDOM } from "jsdom";
import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { createServer as createViteServer } from "vite";

import {
  extractToc,
  renderMarkdownToSafeHtml,
  sanitizeMarkdownHtml,
} from "../src/markdown/index.mjs";
import {
  VISUAL_LANGUAGE_REGISTRY,
  resolvePageDesignLenient,
} from "../src/visual_language/index.mjs";

const TESTS_DIR = path.dirname(fileURLToPath(import.meta.url));
const UI_DIR = path.resolve(TESTS_DIR, "..");
const REPO_DIR = path.resolve(UI_DIR, "..");
const COMPONENTS_FIXTURES = JSON.parse(
  fs.readFileSync(path.join(REPO_DIR, "visual_language/fixtures/components.json"), "utf8"),
);

const { window: purifyWindow } = new JSDOM("");
const dompurify = createDOMPurify(purifyWindow);

function wrapInFence(lang, body) {
  const runs = String(body || "").match(/`+/g) || [];
  const maxRun = runs.reduce((m, s) => Math.max(m, s.length), 0);
  const fence = "`".repeat(Math.max(3, maxRun + 1));
  const cleanBody = String(body || "").endsWith("\n") ? String(body) : `${body}\n`;
  return `${fence}${lang}\n${cleanBody}${fence}\n`;
}

test("reader strips leading design front matter, ignores unknown values leniently, and excludes front matter from TOC (A2)", () => {
  const md = [
    "---",
    "owner: platform",
    "design:",
    "  style: unknown-style",
    "  accent: cyan",
    "  cover: bogus-cover",
    "  type: technical",
    "  layout: huge",
    "---",
    "",
    "Opening overview paragraph.",
    "",
    "## Release checklist",
    "",
    "Run every check before tagging.",
    "",
    "## Rollback",
    "",
    "Revert cleanly if metrics degrade.",
  ].join("\n");

  const resolved = resolvePageDesignLenient(md);
  assert.deepEqual(resolved, {
    style: "studio",
    accent: "cyan",
    cover: "facets",
    type: "technical",
    layout: "reference",
  });

  const toc = extractToc(md);
  assert.deepEqual(toc, [
    { level: 2, text: "Release checklist", slug: "release-checklist" },
    { level: 2, text: "Rollback", slug: "rollback" },
  ]);

  const rendered = renderMarkdownToSafeHtml(md, { dompurify });
  assert.ok(!rendered.html.includes("unknown-style"));
  assert.ok(!rendered.html.includes("owner: platform"));
  assert.deepEqual(rendered.toc, toc);
  assert.deepEqual(rendered.sections, [
    { slug: "overview", title: "Overview" },
    { slug: "release-checklist", title: "Release checklist" },
    { slug: "rollback", title: "Rollback" },
  ]);

  const doc = new JSDOM(`<body>${rendered.html}</body>`).window.document;
  const sections = Array.from(doc.querySelectorAll("section[data-kb-section]"));
  assert.equal(sections.length, 3);
  assert.equal(sections[0].getAttribute("data-kb-section"), "overview");
  assert.equal(sections[0].hasAttribute("data-kb-section-title"), false);
  assert.equal(sections[1].getAttribute("data-kb-section"), "release-checklist");
  assert.equal(sections[2].getAttribute("data-kb-section"), "rollback");
  assert.deepEqual(rendered.sectionTitles, {
    overview: "Overview",
    "release-checklist": "Release checklist",
    rollback: "Rollback",
  });

  const blocks = Array.from(doc.querySelectorAll("[data-kb-block-id]"));
  assert.equal(blocks.length, 3);
  assert.deepEqual(
    blocks.map(el => el.getAttribute("data-kb-block-id")),
    ["b-1", "b-2", "b-3"],
  );
  assert.equal(blocks[0].hasAttribute("data-kb-block-label"), false);
  assert.ok(rendered.blockLabels["b-1"].includes("Opening overview paragraph"));
});

test("reader keeps exact colons in section titles and block labels and caps both by Unicode code points (C46)", () => {
  const longHeading = `Step 1: ${"🚀".repeat(260)}`;
  const longCalloutTitle = `Alert: ${"🧭".repeat(75)}`;
  const md = [
    `## ${longHeading}`,
    "",
    "Step 1: Plan the release carefully.",
    "",
    "```ua-callout",
    "tone: note",
    `title: "${longCalloutTitle}"`,
    'body: "Check every service."',
    "```",
  ].join("\n");

  const rendered = renderMarkdownToSafeHtml(md, { dompurify });
  const section = rendered.sections[0];
  assert.ok(section.title.startsWith("Step 1: "), `Expected verbatim colon in section title, got: ${section.title}`);
  assert.equal([...section.title].length, 240);
  assert.ok(section.title.endsWith("…"));
  assert.ok(!/[\ud800-\udfff]/.test(section.title.replace(/[\ud800-\udbff][\udc00-\udfff]/g, "")));

  assert.equal(rendered.blockLabels["b-1"], "Step 1: Plan the release carefully.");
  assert.ok(rendered.blockLabels["b-2"].startsWith("Callout — Alert: "));
  assert.equal([...rendered.blockLabels["b-2"]].length, 80);
  assert.ok(rendered.blockLabels["b-2"].endsWith("…"));
  assert.ok(!/[\ud800-\udfff]/.test(rendered.blockLabels["b-2"].replace(/[\ud800-\udbff][\udc00-\udfff]/g, "")));
});

test("reader humanizes inline math in block labels and numbers math, figure, table, code, and diagram blocks by page order", () => {
  // Single code and diagram blocks get 'Code' and 'Diagram'; equation/figure/table are always numbered.
  const singleMd = [
    "## Reliability targets",
    "",
    "API latency stays within $p_{99} \\le 120\\text{ ms}$, and availability follows:",
    "",
    "$$",
    "\\text{SLO} = \\frac{\\text{good}}{\\text{total}}",
    "$$",
    "",
    "```mermaid",
    "graph TD",
    "  A --> B",
    "```",
    "",
    "```python",
    "print('ok')",
    "```",
    "",
    "| Name | Value |",
    "| --- | --- |",
    "| p99 | 120 ms |",
    "",
    "```ua-figure",
    "src: data:image/png;base64,iVBORw0KGgo=",
    "alt: Latency chart",
    "caption: Latency over 7 days",
    "```",
  ].join("\n");

  const single = renderMarkdownToSafeHtml(singleMd, { dompurify });
  assert.equal(
    single.blockLabels["b-1"],
    "API latency stays within p99 ≤ 120 ms, and availability…",
  );
  assert.ok(!single.blockLabels["b-1"].includes("\\le"));
  assert.ok(!single.blockLabels["b-1"].includes("\\text"));
  assert.ok(!single.blockLabels["b-1"].includes("_{"));
  assert.equal(single.blockLabels["b-2"], "Equation (1)");
  assert.equal(single.blockLabels["b-3"], "Diagram");
  assert.equal(single.blockLabels["b-4"], "Code");
  assert.equal(single.blockLabels["b-5"], "Table 1");
  assert.equal(single.blockLabels["b-6"], "Figure 1");

  // Multiple blocks of each type are numbered by page order across sections.
  const multiMd = [
    "## First",
    "",
    "$$",
    "a = 1",
    "$$",
    "",
    "![First chart](data:image/png;base64,iVBORw0KGgo=)",
    "",
    "```mermaid",
    "graph LR",
    "  A --> B",
    "```",
    "",
    "```bash",
    "echo one",
    "```",
    "",
    "| A | B |",
    "| --- | --- |",
    "| 1 | 2 |",
    "",
    "## Second",
    "",
    "$$",
    "b = 2",
    "$$",
    "",
    "```ua-figure",
    "src: data:image/png;base64,iVBORw0KGgo=",
    "alt: Second chart",
    "```",
    "",
    "```mermaid",
    "graph TD",
    "  C --> D",
    "```",
    "",
    "```python",
    "print('two')",
    "```",
    "",
    "```ua-comparison",
    "columns: [Option, Speed]",
    "rows:",
    "  - label: Mode",
    "    values: [Fast, High]",
    "```",
  ].join("\n");

  const multi = renderMarkdownToSafeHtml(multiMd, { dompurify });
  assert.deepEqual(Object.values(multi.blockLabels), [
    "Equation (1)",
    "Figure 1",
    "Diagram 1",
    "Code 1",
    "Table 1",
    "Equation (2)",
    "Figure 2",
    "Diagram 2",
    "Code 2",
    "Table 2",
  ]);
  for (const label of Object.values(multi.blockLabels)) {
    assert.ok([...label].length <= 80);
  }
});

test("reader renders every valid shared component fixture identically through DOMPurify and refuses every invalid/hostile fixture safely (A3, C32)", () => {
  // C32: ALLOW_ARIA_ATTR stays false globally; only aria-hidden="true" on data-vl-part="mark" survives.
  const strippedAria = sanitizeMarkdownHtml(
    '<span aria-hidden="true">nope</span><span data-vl-part="mark" aria-hidden="false">nope</span><span data-vl-part="mark" aria-hidden="true">✓</span>',
    dompurify,
  );
  const ariaDoc = new JSDOM(`<body>${strippedAria}</body>`).window.document;
  const spans = Array.from(ariaDoc.querySelectorAll("span"));
  assert.equal(spans[0].hasAttribute("aria-hidden"), false);
  assert.equal(spans[1].hasAttribute("aria-hidden"), false);
  assert.equal(spans[2].getAttribute("aria-hidden"), "true");

  const seenKinds = new Set();
  for (const fixture of COMPONENTS_FIXTURES.valid_cases) {
    const md = wrapInFence(`ua-${fixture.kind}`, fixture.source);
    const rendered = renderMarkdownToSafeHtml(md, { dompurify });

    assert.deepEqual(
      rendered.componentsRendered,
      [fixture.kind],
      `Expected valid fixture '${fixture.id}' to render component '${fixture.kind}'`,
    );
    assert.deepEqual(rendered.componentsRejected, []);
    seenKinds.add(fixture.kind);

    const expectedDoc = new JSDOM(`<body>${fixture.expected_html}</body>`).window.document;
    const readerDoc = new JSDOM(`<body>${rendered.html}</body>`).window.document;

    const compEl = readerDoc.querySelector(`[data-vl-component="${fixture.kind}"]`);
    assert.ok(compEl, `Missing rendered [data-vl-component="${fixture.kind}"] for '${fixture.id}'`);
    assert.equal(
      compEl.outerHTML,
      expectedDoc.body.firstElementChild.outerHTML,
      `Sanitized reader DOM drifted from expected_html for '${fixture.id}'`,
    );

    // Zero scripts, styles, classes, ids, or event handlers anywhere in reader output.
    assert.equal(readerDoc.querySelectorAll("script, style, iframe, button, form, input, svg").length, 0);
    for (const el of readerDoc.querySelectorAll("*")) {
      for (const attr of Array.from(el.attributes)) {
        assert.ok(!/^on/i.test(attr.name), `Unexpected event attr ${attr.name} in '${fixture.id}'`);
        assert.notEqual(attr.name, "style", `Unexpected style attr in '${fixture.id}'`);
        assert.notEqual(attr.name, "class", `Unexpected class attr in '${fixture.id}'`);
        assert.notEqual(attr.name, "id", `Unexpected id attr in '${fixture.id}'`);
      }
    }

    const blockWrapper = compEl.closest("[data-kb-block-id]");
    assert.ok(blockWrapper, `Expected block id wrapper around '${fixture.id}'`);
    const blockId = blockWrapper.getAttribute("data-kb-block-id");
    assert.ok(rendered.blockLabels[blockId], `Expected plain-text block label for '${fixture.id}'`);
    assert.ok([...rendered.blockLabels[blockId]].length <= 80);
  }

  assert.deepEqual(
    [...seenKinds].sort(),
    Object.keys(VISUAL_LANGUAGE_REGISTRY.components).sort(),
    "All 10 shared visual-language components must be exercised through the /knowledge reader",
  );

  for (const fixture of COMPONENTS_FIXTURES.refused_cases) {
    const md = wrapInFence(`ua-${fixture.kind}`, fixture.source);
    const rendered = renderMarkdownToSafeHtml(md, { dompurify });

    assert.deepEqual(
      rendered.componentsRendered,
      [],
      `Refused fixture '${fixture.id}' must not render as a visual-language component`,
    );
    assert.equal(
      rendered.componentsRejected.length,
      1,
      `Expected rejected entry for '${fixture.id}'`,
    );
    assert.ok(rendered.componentsRejected[0].notice.includes("could not be shown:"));

    const doc = new JSDOM(`<body>${rendered.html}</body>`).window.document;
    assert.equal(doc.querySelectorAll("[data-vl-component]").length, 0);
    assert.equal(doc.querySelectorAll("script, style, iframe, img, button, form, input, svg").length, 0);
    const errorBox = doc.querySelector('[data-vl-component-error="true"]');
    assert.ok(errorBox, `Expected inline error wrapper for '${fixture.id}'`);
    const noticeEl = errorBox.querySelector('[data-vl-part="notice"]');
    assert.ok(noticeEl && noticeEl.textContent.includes("could not be shown:"), `Expected inline notice for '${fixture.id}'`);
    assert.ok(errorBox.querySelector("pre > code"), `Expected escaped code fallback for '${fixture.id}'`);
    for (const anchor of doc.querySelectorAll("a")) {
      assert.ok(!String(anchor.getAttribute("href") || "").toLowerCase().startsWith("javascript:"));
    }
  }

  // Unknown component and invalid known component both show plain inline notices (C47).
  const badMd = [
    "```ua-infobx",
    "title: Typo",
    "```",
    "",
    "```ua-infobox",
    "title: Missing rows",
    "```",
  ].join("\n");
  const badRendered = renderMarkdownToSafeHtml(badMd, { dompurify });
  assert.equal(badRendered.componentsRejected.length, 2);
  const badDoc = new JSDOM(`<body>${badRendered.html}</body>`).window.document;
  const notices = Array.from(badDoc.querySelectorAll('[data-vl-component-error="true"] > [data-vl-part="notice"]'));
  assert.equal(notices.length, 2);
  assert.ok(notices[0].textContent.startsWith("This ua-infobx block could not be shown:"));
  assert.ok(notices[1].textContent.startsWith("This Info box block could not be shown:"));
});

test("all 11 styles define light and dark tokens and DesignPanel renders every registry choice and live YAML preview (A2)", async () => {
  const vlCss = fs.readFileSync(path.join(REPO_DIR, "visual_language/visual_language.css"), "utf8");
  const wsCss = fs.readFileSync(path.join(UI_DIR, "src/styles/workspace.css"), "utf8");

  const styleIds = Object.keys(VISUAL_LANGUAGE_REGISTRY.styles);
  assert.equal(styleIds.length, 11);
  for (const styleId of styleIds) {
    assert.ok(
      vlCss.includes(`[data-vl-style="${styleId}"]`),
      `Missing light visual_language.css block for style '${styleId}'`,
    );
    assert.ok(
      vlCss.includes(`[data-color-mode="dark"] [data-vl-style="${styleId}"]`),
      `Missing dark visual_language.css block for style '${styleId}'`,
    );
  }
  assert.ok(wsCss.includes(".kb-canvas[data-vl-style]"));
  assert.ok(wsCss.includes(".kb-design-panel"));

  const server = await createViteServer({
    root: UI_DIR,
    server: { middlewareMode: true, hmr: false, ws: false },
    appType: "custom",
    logLevel: "error",
  });
  const prevWindow = globalThis.window;
  const prevDocument = globalThis.document;
  globalThis.window = purifyWindow;
  globalThis.document = purifyWindow.document;
  try {
    const { DesignPanel, defaultDesignForStyle } = await server.ssrLoadModule(
      "/src/components/DesignPanel.jsx",
    );
    const { ArticleReader } = await server.ssrLoadModule("/src/components/ArticleReader.jsx");

    const blueprintDesign = defaultDesignForStyle("blueprint");
    const panelHtml = renderToStaticMarkup(
      React.createElement(DesignPanel, {
        open: true,
        page: {
          space: "team",
          page: "release-process",
          title: "Release process",
          revision: 3,
          body: "# Release\n",
        },
        savedDesign: null,
        draftDesign: blueprintDesign,
        colorMode: "dark",
        readerDesignsEnabled: true,
        previewDesignsOff: false,
        readOnly: false,
        saving: false,
      }),
    );
    const panelDoc = new JSDOM(`<body>${panelHtml}</body>`).window.document;

    for (const styleId of styleIds) {
      assert.ok(
        panelDoc.querySelector(`[data-testid="design-style-${styleId}"]`),
        `Missing style tile for '${styleId}'`,
      );
    }
    assert.equal(
      panelDoc.querySelector('[data-testid="design-style-blueprint"]')?.getAttribute("aria-pressed"),
      "true",
    );
    assert.equal(
      panelDoc.querySelector('[data-testid="design-mode-dark"]')?.getAttribute("aria-pressed"),
      "true",
    );
    assert.equal(
      panelDoc.querySelectorAll('[data-testid^="design-accent-"]').length,
      Object.keys(VISUAL_LANGUAGE_REGISTRY.accents).length,
    );
    assert.equal(
      panelDoc.querySelectorAll('[data-testid^="design-cover-"]').length,
      Object.keys(VISUAL_LANGUAGE_REGISTRY.covers).length,
    );
    assert.equal(
      panelDoc.querySelectorAll('[data-testid^="design-type-"]').length,
      Object.keys(VISUAL_LANGUAGE_REGISTRY.types).length,
    );
    assert.equal(
      panelDoc.querySelectorAll('[data-testid^="design-layout-"]').length,
      Object.keys(VISUAL_LANGUAGE_REGISTRY.layouts).length,
    );
    const yamlPreview = panelDoc.querySelector('[data-testid="design-yaml-preview"]')?.textContent || "";
    assert.ok(yamlPreview.includes("style: blueprint"));
    assert.ok(yamlPreview.includes("accent: cyan"));
    assert.ok(yamlPreview.includes("cover: grid"));
    assert.ok(yamlPreview.includes("type: technical"));
    assert.ok(yamlPreview.includes("layout: reference"));

    // Verify ArticleReader renders decorative cover SVG and hides design front matter.
    const readerHtml = renderToStaticMarkup(
      React.createElement(ArticleReader, {
        page: {
          space: "team",
          page: "release-process",
          title: "Release process",
          summary: "How we ship releases.",
          revision: 3,
          status: "active",
          tags: ["release"],
          links: [],
          backlinks: [],
          open_notes: [],
          body: [
            "---",
            "design:",
            "  style: blueprint",
            "  accent: cyan",
            "  cover: grid",
            "  type: technical",
            "  layout: reference",
            "---",
            "",
            "## Before you tag",
            "",
            "```ua-callout",
            "tone: note",
            "title: Gate",
            "body: Confirm green checks.",
            "```",
          ].join("\n"),
        },
        theme: "dark",
        colorMode: "dark",
        effectiveDesign: blueprintDesign,
        designOpen: true,
        previewCacheRef: { current: new Map() },
        dompurify,
      }),
    );
    const artDoc = new JSDOM(`<body>${readerHtml}</body>`).window.document;
    assert.ok(artDoc.querySelector('[data-testid="article-cover"] svg'), "Expected cover SVG");
    assert.ok(
      artDoc.querySelector('[data-testid="design-panel-btn"]')?.getAttribute("aria-pressed") === "true",
    );
    const bodyEl = artDoc.querySelector('[data-testid="article-body"]');
    assert.ok(bodyEl);
    assert.ok(!bodyEl.textContent.includes("style: blueprint"));
    assert.ok(bodyEl.querySelector('[data-vl-component="callout"]'));
    assert.ok(bodyEl.querySelector('section[data-kb-section="before-you-tag"]'));
  } finally {
    if (prevWindow === undefined) delete globalThis.window;
    else globalThis.window = prevWindow;
    if (prevDocument === undefined) delete globalThis.document;
    else globalThis.document = prevDocument;
    await server.close();
  }
});
