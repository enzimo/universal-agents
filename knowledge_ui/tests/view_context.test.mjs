import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { JSDOM } from "jsdom";

import {
  BLOCK_ID_RE,
  KNOWLEDGE_VIEW_LIMITS,
  PAGE_REF_RE,
  SECTION_SLUG_RE,
  countCodePoints,
  normalizeSelectionText,
  shortenSingleLine,
  sliceCodePoints,
} from "../src/workspace/knowledgeViewLimits.mjs";
import {
  ASK_HIGHLIGHT_NAME,
  buildKnowledgeViewPayload,
  collectVisibleBlocksInSection,
  computeActiveSection,
  extractArticleSelection,
  isScrolledToBottom,
  parseMessageCitations,
  resolveCitationTarget,
  resolveVisibleContainerRect,
  syncSelectionHighlight,
} from "../src/workspace/viewContext.mjs";

const TESTS_DIR = path.dirname(fileURLToPath(import.meta.url));
const REPO_DIR = path.resolve(TESTS_DIR, "../..");
const COMMON_SCHEMA_PATH = path.join(
  REPO_DIR,
  "contracts/messages/v1/schemas/common.schema.json",
);

test("knowledgeViewLimits matches Protocol 1.4 common.schema.json exactly (C12, C46)", () => {
  const schema = JSON.parse(fs.readFileSync(COMMON_SCHEMA_PATH, "utf8"));
  const defs = schema.$defs;
  const kv = defs.knowledge_view.properties;
  const block = defs.knowledge_view_block.properties;
  const sel = defs.knowledge_view_selection.properties;

  assert.equal(KNOWLEDGE_VIEW_LIMITS.pagePattern, kv.page.pattern);
  assert.equal(KNOWLEDGE_VIEW_LIMITS.revisionMin, kv.revision.minimum);
  assert.equal(KNOWLEDGE_VIEW_LIMITS.revisionMax, kv.revision.maximum);
  assert.equal(KNOWLEDGE_VIEW_LIMITS.titleMaxChars, kv.title.maxLength);
  assert.equal(KNOWLEDGE_VIEW_LIMITS.sectionHeadingMaxChars, kv.section_heading.maxLength);
  assert.equal(KNOWLEDGE_VIEW_LIMITS.sectionSlugPattern, kv.section_slug.pattern);
  assert.equal(KNOWLEDGE_VIEW_LIMITS.maxBlocks, kv.blocks_in_view.maxItems);

  assert.equal(KNOWLEDGE_VIEW_LIMITS.blockIdPattern, block.id.pattern);
  assert.equal(KNOWLEDGE_VIEW_LIMITS.blockLabelMaxChars, block.label.maxLength);
  assert.equal(KNOWLEDGE_VIEW_LIMITS.blockLabelMaxChars, 80);

  assert.equal(KNOWLEDGE_VIEW_LIMITS.selectionMaxChars, sel.text.maxLength);
  assert.equal(KNOWLEDGE_VIEW_LIMITS.blockIdPattern, sel.block_id.pattern);
  assert.equal(KNOWLEDGE_VIEW_LIMITS.selectionCharCountMax, sel.char_count.maximum);

  assert.equal(PAGE_REF_RE.test("team/release-process"), true);
  assert.equal(PAGE_REF_RE.test("personal/my-notes"), true);
  assert.equal(PAGE_REF_RE.test("other/page"), false);
  assert.equal(SECTION_SLUG_RE.test("before-you-tag"), true);
  assert.equal(BLOCK_ID_RE.test("b-14"), true);
});

test("code-point shortening never splits surrogate pairs and preserves colons verbatim (C12, C46)", () => {
  const emojiHeavy = "Step 1: " + "🚀".repeat(90);
  assert.equal(countCodePoints(emojiHeavy), 98);
  const sliced = sliceCodePoints(emojiHeavy, 10);
  assert.equal(countCodePoints(sliced), 10);
  assert.equal(sliced, "Step 1: 🚀🚀");

  const shortenedLabel = shortenSingleLine(emojiHeavy, KNOWLEDGE_VIEW_LIMITS.blockLabelMaxChars);
  assert.equal(countCodePoints(shortenedLabel), 80);
  assert.ok(shortenedLabel.startsWith("Step 1: "));
  assert.ok(shortenedLabel.endsWith("…"));
  // No lone UTF-16 surrogates remain.
  assert.equal(shortenedLabel.replace(/[\ud800-\udbff][\udc00-\udfff]/g, "").match(/[\ud800-\udfff]/), null);

  // Selection shortening caps at 4,000 code points (not UTF-16 code units) and strips lone surrogates.
  const hugeSelection = "🚀".repeat(4500) + "\ud800" + "tail";
  const normalized = normalizeSelectionText(hugeSelection);
  assert.ok(normalized);
  assert.equal(countCodePoints(normalized.text), 4000);
  assert.equal(normalized.charCount, 4504);
  assert.equal(normalized.shortened, true);
  assert.equal(normalized.text.replace(/[\ud800-\udbff][\udc00-\udfff]/g, "").match(/[\ud800-\udfff]/), null);

  // Selections exceeding char_count schema max (100,000) still produce valid charCount <= 100,000.
  const giant = "a".repeat(120_000);
  const giantNorm = normalizeSelectionText(giant);
  assert.equal(countCodePoints(giantNorm.text), 4000);
  assert.equal(giantNorm.charCount, 100_000);
  assert.equal(giantNorm.shortened, true);
});

test("computeActiveSection honors pinned > selection > scroll viewport precedence", () => {
  const sections = [
    { slug: "overview", title: "Overview" },
    { slug: "before-you-tag", title: "Before you tag" },
    { slug: "rollback", title: "Rollback" },
  ];
  const makeEl = (slug, top) => ({
    getAttribute: name => (name === "data-kb-section" ? slug : null),
    getBoundingClientRect: () => ({ top, bottom: top + 300, height: 300, width: 600 }),
  });
  const elements = [
    makeEl("overview", -400),
    makeEl("before-you-tag", 50),
    makeEl("rollback", 420),
  ];
  const containerRect = { top: 0, bottom: 700 };

  assert.equal(
    computeActiveSection({ sections, sectionElements: elements, containerRect }),
    "before-you-tag",
  );
  assert.equal(
    computeActiveSection({
      sections,
      sectionElements: elements,
      containerRect,
      selectionSectionSlug: "rollback",
    }),
    "rollback",
  );
  assert.equal(
    computeActiveSection({
      sections,
      sectionElements: elements,
      containerRect,
      pinnedSlug: "overview",
      selectionSectionSlug: "rollback",
    }),
    "overview",
  );
  // Stale pinned slug from a previous page falls back cleanly.
  assert.equal(
    computeActiveSection({
      sections,
      sectionElements: elements,
      containerRect,
      pinnedSlug: "missing-section",
    }),
    "before-you-tag",
  );
});

test("collectVisibleBlocksInSection enforces 20-block cap and uses exact blockLabels map (C46)", () => {
  const blocks = [];
  const blockLabels = {};
  for (let i = 1; i <= 25; i += 1) {
    const id = `b-${i}`;
    blockLabels[id] = `Step ${i}: Verify item ${i}`;
    blocks.push({
      getAttribute: name => (name === "data-kb-block-id" ? id : null),
      getBoundingClientRect: () => ({ top: i * 10, bottom: i * 10 + 20, height: 20, width: 400 }),
      textContent: `Fallback ${i}`,
    });
  }
  // Add an offscreen block below the viewport.
  blocks.push({
    getAttribute: () => "b-99",
    getBoundingClientRect: () => ({ top: 1200, bottom: 1240, height: 40, width: 400 }),
    textContent: "Offscreen",
  });

  const sectionElement = {
    querySelectorAll: () => blocks,
  };
  const visible = collectVisibleBlocksInSection({
    sectionElement,
    containerRect: { top: 0, bottom: 800 },
    blockLabels,
  });
  assert.equal(visible.length, 20);
  assert.deepEqual(visible[0], { id: "b-1", label: "Step 1: Verify item 1" });
  assert.deepEqual(visible[19], { id: "b-20", label: "Step 20: Verify item 20" });
});

test("resolveVisibleContainerRect clamps document-flow canvas to viewport so scrolled-window section and blocks track accurately", () => {
  const sections = [
    { slug: "overview", title: "Overview" },
    { slug: "reliability-targets", title: "Reliability targets" },
    { slug: "operations", title: "Operations" },
  ];
  const viewportHeight = 800;
  // Document layout coordinates: .kb-canvas sits below a 58px topbar and grows to 2600px tall.
  const canvasDocTop = 58;
  const canvasDocBottom = 2658;
  const sectionDocRects = {
    overview: { top: 120, bottom: 700 },
    "reliability-targets": { top: 740, bottom: 1900 },
    operations: { top: 1940, bottom: 2500 },
  };
  const reliabilityBlocksDoc = [
    { id: "b-1", top: 760, bottom: 820, label: "Intro paragraph" },
    { id: "b-2", top: 1000, bottom: 1120, label: "Equation (1)" },
    { id: "b-3", top: 1450, bottom: 1620, label: "Diagram" },
    { id: "b-4", top: 1760, bottom: 1860, label: "Code" },
  ];
  const blockLabels = Object.fromEntries(reliabilityBlocksDoc.map(b => [b.id, b.label]));

  const atScrollY = scrollY => {
    const rawCanvasRect = { top: canvasDocTop - scrollY, bottom: canvasDocBottom - scrollY };
    const visibleContainer = resolveVisibleContainerRect(rawCanvasRect, viewportHeight);
    const sectionElements = sections.map(({ slug }) => ({
      getAttribute: name => (name === "data-kb-section" ? slug : null),
      getBoundingClientRect: () => ({
        top: sectionDocRects[slug].top - scrollY,
        bottom: sectionDocRects[slug].bottom - scrollY,
        height: sectionDocRects[slug].bottom - sectionDocRects[slug].top,
        width: 720,
      }),
    }));
    const reliabilityEl = {
      querySelectorAll: () =>
        reliabilityBlocksDoc.map(b => ({
          getAttribute: name => (name === "data-kb-block-id" ? b.id : null),
          getBoundingClientRect: () => ({
            top: b.top - scrollY,
            bottom: b.bottom - scrollY,
            height: b.bottom - b.top,
            width: 720,
          }),
          textContent: b.label,
        })),
    };
    return { visibleContainer, sectionElements, reliabilityEl };
  };

  // At scrollY=0, top of page: overview is active and canvas rect clamps bottom to viewportHeight.
  const topState = atScrollY(0);
  assert.deepEqual(topState.visibleContainer, { top: 58, bottom: 800 });
  assert.equal(
    computeActiveSection({
      sections,
      sectionElements: topState.sectionElements,
      containerRect: topState.visibleContainer,
    }),
    "overview",
  );

  // Scrolled down to reliability-targets (scrollY=880): raw canvas top is -822, clamped top is 0.
  // Active section switches to reliability-targets, and blocks_in_view excludes b-1 (scrolled above top)
  // and b-4 (still below bottom of viewport).
  const midState = atScrollY(880);
  assert.deepEqual(midState.visibleContainer, { top: 0, bottom: 800 });
  assert.equal(
    computeActiveSection({
      sections,
      sectionElements: midState.sectionElements,
      containerRect: midState.visibleContainer,
    }),
    "reliability-targets",
  );
  const midVisibleBlocks = collectVisibleBlocksInSection({
    sectionElement: midState.reliabilityEl,
    containerRect: midState.visibleContainer,
    blockLabels,
  });
  assert.deepEqual(
    midVisibleBlocks.map(b => b.id),
    ["b-2", "b-3"],
  );

  // Scrolled down to operations (scrollY=1900): active section switches to operations,
  // unless reliability-targets is locked/pinned.
  const bottomState = atScrollY(1900);
  assert.deepEqual(bottomState.visibleContainer, { top: 0, bottom: 758 });
  assert.equal(
    computeActiveSection({
      sections,
      sectionElements: bottomState.sectionElements,
      containerRect: bottomState.visibleContainer,
    }),
    "operations",
  );
  assert.equal(
    computeActiveSection({
      sections,
      sectionElements: bottomState.sectionElements,
      containerRect: bottomState.visibleContainer,
      pinnedSlug: "reliability-targets",
    }),
    "reliability-targets",
  );

  // Nested scroll container smaller than viewport keeps its own bounds; offscreen container yields zero blocks.
  assert.deepEqual(
    resolveVisibleContainerRect({ top: 64, bottom: 620 }, 900),
    { top: 64, bottom: 620 },
  );
  const offscreenRect = resolveVisibleContainerRect({ top: -900, bottom: -40 }, 900);
  assert.deepEqual(offscreenRect, { top: 0, bottom: 0 });
  assert.deepEqual(
    collectVisibleBlocksInSection({
      sectionElement: midState.reliabilityEl,
      containerRect: offscreenRect,
      blockLabels,
    }),
    [],
  );
});

test("isScrolledToBottom and computeActiveSection reach closing sections at scroll bottom while keeping precedence (F2)", () => {
  // Non-scrollable pages and top-of-page never report atScrollBottom.
  assert.equal(isScrolledToBottom({ scrollTop: 0, clientHeight: 900, scrollHeight: 700 }), false);
  assert.equal(isScrolledToBottom({ scrollTop: 0, clientHeight: 900, scrollHeight: 900 }), false);
  assert.equal(isScrolledToBottom({ scrollTop: 0, clientHeight: 900, scrollHeight: 1600 }), false);
  assert.equal(isScrolledToBottom({ scrollTop: 500, clientHeight: 900, scrollHeight: 1600 }), false);
  // Exact bottom and within default 4px epsilon report true.
  assert.equal(isScrolledToBottom({ scrollTop: 700, clientHeight: 900, scrollHeight: 1600 }), true);
  assert.equal(isScrolledToBottom({ scrollTop: 697, clientHeight: 900, scrollHeight: 1600 }), true);
  assert.equal(isScrolledToBottom({ scrollTop: 695, clientHeight: 900, scrollHeight: 1600 }), false);

  const sections = [
    { slug: "reliability-targets", title: "Reliability targets" },
    { slug: "operations", title: "Operations" },
    { slug: "closing-notes", title: "Closing notes" },
  ];
  const makeEl = (slug, top) => ({
    getAttribute: name => (name === "data-kb-section" ? slug : null),
    getBoundingClientRect: () => ({ top, bottom: top + 160, height: 160, width: 700 }),
  });
  // Closing section sits in view at top=262px (below the 140px line).
  const elements = [
    makeEl("reliability-targets", -148),
    makeEl("operations", 108),
    makeEl("closing-notes", 262),
  ];
  const containerRect = { top: 0, bottom: 920 };

  // Away from bottom, the 140px line selects operations.
  assert.equal(
    computeActiveSection({
      sections,
      sectionElements: elements,
      containerRect,
      atScrollBottom: false,
    }),
    "operations",
  );
  // At scroll bottom, the last section whose top is inside the viewport wins.
  assert.equal(
    computeActiveSection({
      sections,
      sectionElements: elements,
      containerRect,
      atScrollBottom: true,
    }),
    "closing-notes",
  );
  // A section starting strictly at or below containerRect.bottom is not inside the viewport.
  const withOffscreen = [...elements, makeEl("below-fold", 920)];
  assert.equal(
    computeActiveSection({
      sections: [...sections, { slug: "below-fold", title: "Below fold" }],
      sectionElements: withOffscreen,
      containerRect,
      atScrollBottom: true,
    }),
    "closing-notes",
  );
  // When the closing section is tall so its top scrolled above containerRect.top, fallback picks it.
  assert.equal(
    computeActiveSection({
      sections: [
        { slug: "overview", title: "Overview" },
        { slug: "tall-closing", title: "Tall closing" },
      ],
      sectionElements: [makeEl("overview", -2000), makeEl("tall-closing", -300)],
      containerRect,
      atScrollBottom: true,
    }),
    "tall-closing",
  );
  // Pinned and selection precedence still beat bottom-of-page scroll.
  assert.equal(
    computeActiveSection({
      sections,
      sectionElements: elements,
      containerRect,
      selectionSectionSlug: "reliability-targets",
      atScrollBottom: true,
    }),
    "reliability-targets",
  );
  assert.equal(
    computeActiveSection({
      sections,
      sectionElements: elements,
      containerRect,
      pinnedSlug: "operations",
      selectionSectionSlug: "reliability-targets",
      atScrollBottom: true,
    }),
    "operations",
  );
});

test("extractArticleSelection, syncSelectionHighlight, and buildKnowledgeViewPayload stay within contract bounds", () => {
  const dom = new JSDOM(`
    <body>
      <div id="outside">Outside text</div>
      <article id="article">
        <section data-kb-section="reliability-gate">
          <h2 data-heading-slug="reliability-gate">Reliability gate: checks</h2>
          <p data-kb-block-id="b-7">Canary error rate must stay below 1% for 30 minutes.</p>
        </section>
      </article>
    </body>
  `);
  const { document } = dom.window;
  const articleRoot = document.getElementById("article");
  const paraText = articleRoot.querySelector("p").firstChild;
  const range = document.createRange();
  range.setStart(paraText, 0);
  range.setEnd(paraText, 34);

  const selectionStub = {
    isCollapsed: false,
    rangeCount: 1,
    getRangeAt: () => range,
    toString: () => "Canary error rate must stay below ",
  };

  const captured = extractArticleSelection({ selection: selectionStub, articleRoot });
  assert.ok(captured);
  assert.equal(captured.text, "Canary error rate must stay below");
  assert.equal(captured.blockId, "b-7");
  assert.equal(captured.sectionSlug, "reliability-gate");
  assert.equal(captured.charCount, 33);
  assert.equal(captured.shortened, false);

  // Selection outside articleRoot is ignored.
  const outRange = document.createRange();
  outRange.selectNodeContents(document.getElementById("outside"));
  assert.equal(
    extractArticleSelection({
      selection: { isCollapsed: false, rangeCount: 1, getRangeAt: () => outRange, toString: () => "Outside text" },
      articleRoot,
    }),
    null,
  );

  // CSS Custom Highlight API sync sets and deletes `askctx`.
  const registry = new Map();
  class FakeHighlight {
    constructor(r) {
      this.range = r;
    }
  }
  assert.equal(
    syncSelectionHighlight(captured.range, { cssApi: { highlights: registry }, HighlightCtor: FakeHighlight }),
    true,
  );
  assert.ok(registry.has(ASK_HIGHLIGHT_NAME));
  assert.equal(
    syncSelectionHighlight(null, { cssApi: { highlights: registry }, HighlightCtor: FakeHighlight }),
    false,
  );
  assert.equal(registry.has(ASK_HIGHLIGHT_NAME), false);

  // Share off returns null.
  assert.equal(
    buildKnowledgeViewPayload({
      space: "team",
      pageSlug: "release-process",
      revision: 7,
      shareView: false,
    }),
    null,
  );

  // Share on builds exact Protocol 1.4 payload preserving colons verbatim.
  const view = buildKnowledgeViewPayload({
    space: "team",
    pageSlug: "release-process",
    revision: 7,
    title: "Release process: v2",
    shareView: true,
    activeSectionSlug: "reliability-gate",
    sectionTitles: { "reliability-gate": "Reliability gate: checks" },
    sectionPinned: true,
    blocksInView: [{ id: "b-7", label: "Note: Canary error rate" }],
    selection: captured,
  });
  assert.deepEqual(view, {
    page: "team/release-process",
    revision: 7,
    title: "Release process: v2",
    section_slug: "reliability-gate",
    section_heading: "Reliability gate: checks",
    section_pinned: true,
    blocks_in_view: [{ id: "b-7", label: "Note: Canary error rate" }],
    selection: {
      text: "Canary error rate must stay below",
      char_count: 33,
      shortened: false,
      block_id: "b-7",
    },
  });
});

test("parseMessageCitations and resolveCitationTarget distinguish current-page chips from other pages safely", () => {
  const reply = [
    "See [Rollback steps](/knowledge?space=team&page=release-process#rollback-steps): \"Revert cleanly if metrics degrade\" and [Canary note](#b-4).",
    "Also check [Incident playbook](/knowledge?space=team&page=incident-playbook#triage).",
    "```md",
    "[Ignored code link](/knowledge?space=team&page=release-process#fake)",
    "```",
  ].join("\n\n");

  const citations = parseMessageCitations(reply, {
    currentSpace: "team",
    currentPage: "release-process",
  });
  assert.equal(citations.length, 3);
  assert.equal(citations[0].kind, "current_page");
  assert.equal(citations[0].fragment, "rollback-steps");
  assert.equal(citations[0].quoteText, "Revert cleanly if metrics degrade");
  assert.equal(citations[1].kind, "current_page");
  assert.equal(citations[1].fragment, "b-4");
  assert.equal(citations[2].kind, "other_page");
  assert.equal(citations[2].page, "incident-playbook");

  const dom = new JSDOM(`
    <article>
      <section data-kb-section="rollback-steps">
        <h2 data-heading-slug="rollback-steps">Rollback steps</h2>
        <p data-kb-block-id="b-4">Revert cleanly if metrics degrade after deploy.</p>
      </section>
    </article>
  `);
  const root = dom.window.document.querySelector("article");
  assert.equal(resolveCitationTarget(root, { fragment: "b-4" })?.getAttribute("data-kb-block-id"), "b-4");
  assert.equal(resolveCitationTarget(root, { fragment: "rollback-steps" })?.tagName, "H2");
  // Fallback verbatim quote match works when fragment is missing or hostile characters are passed.
  assert.equal(
    resolveCitationTarget(root, {
      fragment: 'nope"][onclick="x',
      quoteText: "Revert cleanly if metrics degrade",
    })?.getAttribute("data-kb-block-id"),
    "b-4",
  );
});
