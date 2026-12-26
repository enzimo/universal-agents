import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

const TESTS_DIR = path.dirname(fileURLToPath(import.meta.url));
const UI_DIR = path.resolve(TESTS_DIR, "..");
const REPO_ROOT = path.resolve(UI_DIR, "..");

const WORKSPACE_CSS_PATH = path.join(UI_DIR, "src", "styles", "workspace.css");
const ONBOARDING_CSS_PATH = path.join(
  REPO_ROOT,
  "assistant_gateway",
  "onboarding_web",
  "assets",
  "styles.css",
);
const VL_CSS_PATH = path.join(REPO_ROOT, "visual_language", "visual_language.css");
const REGISTRY_PATH = path.join(REPO_ROOT, "visual_language", "registry.json");

const WCAG_AA_TEXT = 4.5;
const WCAG_AAA_HIGH_CONTRAST = 7.0;

/**
 * Strip CSS block comments while preserving line structure.
 */
function stripCssComments(cssText) {
  return cssText.replace(/\/\*[\s\S]*?\*\//g, "");
}

/**
 * Parse `#rgb`, `#rrggbb`, `rgb(...)`, or `rgba(...)` into `[r, g, b]` in 0..255.
 * Translucent colors are alpha-composited over `backdropRgb`.
 */
function parseCssColor(raw, backdropRgb = [255, 255, 255]) {
  const value = String(raw || "").trim().toLowerCase();
  if (value.startsWith("#")) {
    let hex = value.slice(1);
    if (hex.length === 3) {
      hex = hex
        .split("")
        .map(ch => ch + ch)
        .join("");
    }
    assert.equal(hex.length, 6, `Unsupported hex color: ${raw}`);
    return [
      parseInt(hex.slice(0, 2), 16),
      parseInt(hex.slice(2, 4), 16),
      parseInt(hex.slice(4, 6), 16),
    ];
  }
  const match = value.match(
    /^rgba?\(\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)(?:\s*,\s*([\d.]+))?\s*\)$/,
  );
  if (match) {
    const r = Number(match[1]);
    const g = Number(match[2]);
    const b = Number(match[3]);
    const a = match[4] === undefined ? 1 : Number(match[4]);
    return [
      Math.round(r * a + backdropRgb[0] * (1 - a)),
      Math.round(g * a + backdropRgb[1] * (1 - a)),
      Math.round(b * a + backdropRgb[2] * (1 - a)),
    ];
  }
  throw new Error(`Unsupported CSS color value: ${raw}`);
}

/**
 * WCAG 2.1 relative luminance for an sRGB `[r, g, b]` triple (0..255).
 */
function relativeLuminance([r, g, b]) {
  const linear = [r, g, b].map(channel => {
    const s = channel / 255;
    return s <= 0.03928 ? s / 12.92 : ((s + 0.055) / 1.055) ** 2.4;
  });
  return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2];
}

/**
 * WCAG 2.1 contrast ratio between two sRGB `[r, g, b]` triples.
 */
function contrastRatio(fgRgb, bgRgb) {
  const l1 = relativeLuminance(fgRgb);
  const l2 = relativeLuminance(bgRgb);
  const lighter = Math.max(l1, l2);
  const darker = Math.min(l1, l2);
  return (lighter + 0.05) / (darker + 0.05);
}

/**
 * Parse top-level and `@media`-nested CSS rule blocks as `{ media, selector, body }`.
 */
function parseRuleBlocks(cssText) {
  const clean = stripCssComments(cssText);
  const blocks = [];
  let i = 0;
  const len = clean.length;

  function parseChunk(endIndex, media = null) {
    while (i < endIndex) {
      while (i < endIndex && /\s/.test(clean[i])) i += 1;
      if (i >= endIndex) break;
      const start = i;
      const openBrace = clean.indexOf("{", i);
      if (openBrace === -1 || openBrace >= endIndex) break;
      const prelude = clean.slice(start, openBrace).trim().replace(/\s+/g, " ");
      let depth = 1;
      let j = openBrace + 1;
      while (j < endIndex && depth > 0) {
        if (clean[j] === "{") depth += 1;
        else if (clean[j] === "}") depth -= 1;
        j += 1;
      }
      const closeBrace = j - 1;
      if (prelude.startsWith("@media") || prelude.startsWith("@container")) {
        i = openBrace + 1;
        parseChunk(closeBrace, prelude);
        i = j;
      } else {
        blocks.push({
          media,
          selector: prelude,
          body: clean.slice(openBrace + 1, closeBrace),
        });
        i = j;
      }
    }
  }

  parseChunk(len, null);
  return blocks;
}

function extractCustomProps(body) {
  const props = {};
  for (const match of body.matchAll(/(--[a-z0-9-]+)\s*:\s*([^;]+);/gi)) {
    props[match[1]] = match[2].trim();
  }
  return props;
}

function extractDeclarations(body) {
  const decls = {};
  for (const match of body.matchAll(/([a-z-]+)\s*:\s*([^;]+);/gi)) {
    decls[match[1].toLowerCase()] = match[2].trim();
  }
  return decls;
}

function findBlock(blocks, predicate, label) {
  const found = blocks.find(predicate);
  assert.ok(found, `Expected CSS rule block for ${label}`);
  return found;
}

test("workspace.css tokens meet WCAG AA (4.5:1) in Light/Dark and AAA (7:1) in High Contrast (F2, C53)", () => {
  const cssText = fs.readFileSync(WORKSPACE_CSS_PATH, "utf8");
  const blocks = parseRuleBlocks(cssText);

  const modeSelectors = [
    {
      name: "light",
      selector: ':root, :root[data-color-mode="light"]',
      minPrimary: WCAG_AA_TEXT,
    },
    {
      name: "dark",
      selector: ':root[data-color-mode="dark"]',
      minPrimary: WCAG_AA_TEXT,
    },
    {
      name: "light-high-contrast",
      selector: ':root[data-vl-contrast="high"]',
      minPrimary: WCAG_AAA_HIGH_CONTRAST,
    },
    {
      name: "dark-high-contrast",
      selector: ':root[data-color-mode="dark"][data-vl-contrast="high"]',
      minPrimary: WCAG_AAA_HIGH_CONTRAST,
    },
  ];

  for (const mode of modeSelectors) {
    const block = findBlock(
      blocks,
      b => b.media === null && b.selector === mode.selector,
      `workspace.css ${mode.name}`,
    );
    const tokens = extractCustomProps(block.body);
    const bg = parseCssColor(tokens["--kb-bg"]);
    const surface = parseCssColor(tokens["--kb-surface"], bg);
    const surfaceMuted = parseCssColor(tokens["--kb-surface-muted"], surface);
    const ink = parseCssColor(tokens["--kb-ink"]);
    const inkMuted = parseCssColor(tokens["--kb-ink-muted"]);
    const accent = parseCssColor(tokens["--kb-accent"]);
    const onAccent = parseCssColor(tokens["--kb-on-accent"]);
    const accentSoft = parseCssColor(tokens["--kb-accent-soft"], surface);

    const primaryPairs = [
      ["--kb-on-accent on --kb-accent", onAccent, accent],
      ["--kb-accent on --kb-accent-soft", accent, accentSoft],
      ["--kb-ink on --kb-bg", ink, bg],
      ["--kb-ink on --kb-surface", ink, surface],
      ["--kb-ink on --kb-surface-muted (off switch thumb)", ink, surfaceMuted],
      ["--kb-ink-muted on --kb-bg", inkMuted, bg],
      ["--kb-ink-muted on --kb-surface", inkMuted, surface],
    ];
    for (const [pairLabel, fg, backdrop] of primaryPairs) {
      const ratio = contrastRatio(fg, backdrop);
      assert.ok(
        ratio >= mode.minPrimary,
        `workspace.css [${mode.name}] ${pairLabel} contrast ${ratio.toFixed(2)}:1 < ${mode.minPrimary}:1`,
      );
    }

    const semanticPairs = [
      ["--kb-redlink on --kb-redlink-bg", tokens["--kb-redlink"], tokens["--kb-redlink-bg"]],
      ["--kb-danger on --kb-danger-bg", tokens["--kb-danger"], tokens["--kb-danger-bg"]],
      ["--kb-warn on --kb-warn-bg", tokens["--kb-warn"], tokens["--kb-warn-bg"]],
      ["--kb-ok on --kb-ok-bg", tokens["--kb-ok"], tokens["--kb-ok-bg"]],
    ];
    for (const [pairLabel, fgToken, bgToken] of semanticPairs) {
      const ratio = contrastRatio(parseCssColor(fgToken), parseCssColor(bgToken, surface));
      assert.ok(
        ratio >= WCAG_AA_TEXT,
        `workspace.css [${mode.name}] ${pairLabel} contrast ${ratio.toFixed(2)}:1 < ${WCAG_AA_TEXT}:1`,
      );
    }
  }
});

test("workspace.css accent controls and switch thumbs use semantic tokens without hardcoded white (F2, C53)", () => {
  const cssText = fs.readFileSync(WORKSPACE_CSS_PATH, "utf8");
  const blocks = parseRuleBlocks(cssText);

  const requiredOnAccentForeground = [
    ".kb-ask-bubble",
    ".kb-ask-send-btn",
    ".kb-badge",
    ".kb-btn-primary",
    ".kb-sel-ask-btn",
    ".kb-ask-avatar",
  ];
  for (const selector of requiredOnAccentForeground) {
    const block = findBlock(blocks, b => b.selector === selector, selector);
    const decls = extractDeclarations(block.body);
    assert.equal(decls.background, "var(--kb-accent)", `${selector} must fill with var(--kb-accent)`);
    assert.equal(decls.color, "var(--kb-on-accent)", `${selector} must set color: var(--kb-on-accent)`);
  }

  const requiredOnSwitchTracks = [
    ".kb-pref-switch.is-on .kb-pref-switch-track",
    ".kb-ask-share-switch.is-on .kb-ask-switch-track",
  ];
  for (const selector of requiredOnSwitchTracks) {
    const block = findBlock(blocks, b => b.selector === selector, selector);
    const decls = extractDeclarations(block.body);
    assert.equal(decls.background, "var(--kb-accent)", `${selector} must set background: var(--kb-accent)`);
  }

  const requiredOnSwitchThumbs = [
    ".kb-pref-switch.is-on .kb-pref-switch-track::after",
    ".kb-ask-share-switch.is-on .kb-ask-switch-track::after",
  ];
  for (const selector of requiredOnSwitchThumbs) {
    const block = findBlock(blocks, b => b.selector === selector, selector);
    const decls = extractDeclarations(block.body);
    assert.equal(decls.background, "var(--kb-on-accent)", `${selector} must set background: var(--kb-on-accent)`);
  }

  const requiredOffSwitchTracks = [
    ".kb-pref-switch-track",
    ".kb-ask-switch-track",
  ];
  for (const selector of requiredOffSwitchTracks) {
    const block = findBlock(blocks, b => b.selector === selector, selector);
    const decls = extractDeclarations(block.body);
    assert.equal(decls.background, "var(--kb-surface-muted)", `${selector} must set background: var(--kb-surface-muted)`);
  }

  const requiredOffSwitchThumbs = [
    ".kb-pref-switch-track::after",
    ".kb-ask-switch-track::after",
  ];
  for (const selector of requiredOffSwitchThumbs) {
    const block = findBlock(blocks, b => b.selector === selector, selector);
    const decls = extractDeclarations(block.body);
    assert.equal(decls.background, "var(--kb-ink)", `${selector} must set background: var(--kb-ink)`);
  }

  // No rule outside :root token definitions should hardcode white foreground/background colors.
  for (const block of blocks) {
    if (block.selector.startsWith(":root")) continue;
    const decls = extractDeclarations(block.body);
    for (const prop of ["color", "background", "background-color"]) {
      const val = decls[prop];
      if (!val) continue;
      assert.doesNotMatch(
        val,
        /(?:#fff(?:fff)?\b|\bwhite\b)/i,
        `workspace.css rule '${block.selector}' hardcodes white in '${prop}: ${val}'`,
      );
    }
  }
});

test("workspace.css sets root color-scheme, Ask theme scrollbars, log wrapping, and AA/AAA Send button states (A1, A2, A4)", () => {
  const cssText = fs.readFileSync(WORKSPACE_CSS_PATH, "utf8");
  const blocks = parseRuleBlocks(cssText);

  // A1 + C05: root color-scheme follows resolved data-color-mode without dead [data-color-mode="system"] CSS.
  const lightRoot = findBlock(
    blocks,
    b => b.media === null && b.selector === ':root, :root[data-color-mode="light"]',
    "workspace.css light root",
  );
  assert.equal(extractDeclarations(lightRoot.body)["color-scheme"], "light");

  const darkRoot = findBlock(
    blocks,
    b => b.media === null && b.selector === ':root[data-color-mode="dark"]',
    "workspace.css dark root",
  );
  assert.equal(extractDeclarations(darkRoot.body)["color-scheme"], "dark");
  assert.equal(
    blocks.some(b => b.selector.includes('data-color-mode="system"')),
    false,
    "C05: workspace.css must not include dead data-color-mode=\"system\" rules",
  );

  // A1: Ask scroll areas set standard thin theme-colored scrollbars plus WebKit fallbacks.
  const expectedScrollAreas = [
    ".kb-ask-log",
    ".kb-ask-history",
    ".kb-ask-history-list",
    ".kb-ask-chips",
    ".kb-ask-sent-preview",
    ".kb-ask-input",
    ".kb-ask-msg-html pre",
    ".kb-ask-msg-html table",
    '.kb-ask-msg-html div[data-math-mode="block"]',
    '.kb-ask-msg-html span[data-math-mode="inline"]',
    ".kb-ask-msg-html [data-vl-component]",
    '.kb-ask-msg-html [data-vl-component-error="true"]',
  ];
  const thinScrollBlock = findBlock(
    blocks,
    b => b.media === null && extractDeclarations(b.body)["scrollbar-width"] === "thin",
    "Ask thin scrollbar rule",
  );
  const thinScrollDecls = extractDeclarations(thinScrollBlock.body);
  assert.equal(thinScrollDecls["scrollbar-color"], "var(--kb-border-strong) transparent");
  for (const area of expectedScrollAreas) {
    assert.ok(
      thinScrollBlock.selector.includes(area),
      `Ask thin scrollbar rule must include ${area}`,
    );
  }
  const webkitThumb = findBlock(
    blocks,
    b => b.media === null && b.selector.includes(".kb-ask-log::-webkit-scrollbar-thumb") && !b.selector.includes(":hover"),
    "Ask ::-webkit-scrollbar-thumb",
  );
  assert.equal(extractDeclarations(webkitThumb.body).background, "var(--kb-border-strong)");
  const webkitThumbHover = findBlock(
    blocks,
    b => b.media === null && b.selector.includes(".kb-ask-log::-webkit-scrollbar-thumb:hover"),
    "Ask ::-webkit-scrollbar-thumb:hover",
  );
  assert.equal(extractDeclarations(webkitThumbHover.body).background, "var(--kb-ink-muted)");

  // A2 + C01: Ask log wraps long words/links, tables/code/VL components scroll in their own box, and quick row has divider.
  const logDecls = extractDeclarations(
    findBlock(blocks, b => b.selector === ".kb-ask-log", ".kb-ask-log").body,
  );
  assert.equal(logDecls["overflow-y"], "auto");
  assert.equal(logDecls["overflow-x"], "hidden");

  const msgHtmlDecls = extractDeclarations(
    findBlock(blocks, b => b.selector === ".kb-ask-msg-html", ".kb-ask-msg-html").body,
  );
  assert.equal(msgHtmlDecls["overflow-wrap"], "anywhere");

  const preDecls = extractDeclarations(
    findBlock(blocks, b => b.selector === ".kb-ask-msg-html pre", ".kb-ask-msg-html pre").body,
  );
  assert.equal(preDecls["overflow-x"], "auto");
  assert.equal(preDecls["max-width"], "100%");

  const tableDecls = extractDeclarations(
    findBlock(blocks, b => b.selector === ".kb-ask-msg-html table", ".kb-ask-msg-html table").body,
  );
  assert.equal(tableDecls["overflow-x"], "auto");
  assert.equal(tableDecls["max-width"], "100%");

  const cellDecls = extractDeclarations(
    findBlock(blocks, b => b.selector === ".kb-ask-msg-html th, .kb-ask-msg-html td", "Ask table cells").body,
  );
  assert.equal(cellDecls["overflow-wrap"], "normal");

  const inlineCodeIndex = blocks.findIndex(
    b => b.selector === ".kb-ask-msg-html a, .kb-ask-msg-html :not(pre) > code",
  );
  const tableCodeIndex = blocks.findIndex(
    b => b.selector === ".kb-ask-msg-html th code, .kb-ask-msg-html td code",
  );
  assert.ok(inlineCodeIndex >= 0, "Expected Ask inline-code overflow-wrap rule");
  assert.ok(
    tableCodeIndex > inlineCodeIndex,
    "C08: .kb-ask-msg-html th code, .kb-ask-msg-html td code must appear after .kb-ask-msg-html :not(pre) > code",
  );
  assert.equal(
    extractDeclarations(blocks[tableCodeIndex].body)["overflow-wrap"],
    "normal",
  );

  const blockMathDecls = extractDeclarations(
    findBlock(
      blocks,
      b => b.selector === '.kb-ask-msg-html div[data-math-mode="block"]',
      "Ask block math scroll box",
    ).body,
  );
  assert.equal(blockMathDecls["overflow-x"], "auto");
  assert.equal(blockMathDecls["max-width"], "100%");
  assert.equal(blockMathDecls.padding, "4px 2px", "C10: Block math leaves overhang cushion");

  const inlineMathDecls = extractDeclarations(
    findBlock(
      blocks,
      b => b.selector === '.kb-ask-msg-html span[data-math-mode="inline"]',
      "Ask inline math scroll box",
    ).body,
  );
  assert.equal(inlineMathDecls["overflow-x"], "auto");
  assert.equal(inlineMathDecls["max-width"], "100%");
  assert.equal(
    inlineMathDecls.padding,
    "0.35em 0.25em 0.55em",
    "C10: Inline math pads KaTeX italic/sup/sub/sqrt/frac overhang so ordinary formulas do not scroll or clip",
  );
  assert.equal(
    inlineMathDecls.margin,
    "-0.35em -0.25em -0.55em",
    "C10: Inline math offsets its overhang padding so line spacing stays unchanged",
  );

  const chipsDecls = extractDeclarations(
    findBlock(blocks, b => b.selector === ".kb-ask-chips", ".kb-ask-chips").body,
  );
  assert.equal(chipsDecls.padding, "4px", "F5: .kb-ask-chips must leave room for focus outlines");
  assert.equal(chipsDecls.margin, "-4px", "F5: .kb-ask-chips must offset focus padding cleanly");

  // #382 (C03): Circular info button + frosted section-context popup bounded inside Ask window.
  const infoBtnDecls = extractDeclarations(
    findBlock(blocks, b => b.selector === ".kb-ask-info-btn", ".kb-ask-info-btn").body,
  );
  assert.equal(infoBtnDecls["border-radius"], "50%");
  assert.equal(infoBtnDecls.background, "var(--kb-surface)");
  assert.equal(infoBtnDecls.color, "var(--kb-ink)");

  const infoPopoverDecls = extractDeclarations(
    findBlock(blocks, b => b.selector === ".kb-ask-section-info-popover", ".kb-ask-section-info-popover").body,
  );
  assert.equal(infoPopoverDecls.position, "absolute");
  assert.equal(infoPopoverDecls["overflow-y"], "auto");
  assert.ok(infoPopoverDecls["max-height"]?.includes("calc(100%"), "C03: popover must clamp height inside Ask window");
  assert.ok(infoPopoverDecls["backdrop-filter"]?.includes("blur("), "#382: popover must use frosted backdrop-filter");
  const hcInfoPopoverDecls = extractDeclarations(
    findBlock(
      blocks,
      b => b.selector === ':root[data-vl-contrast="high"] .kb-ask-section-info-popover',
      "high-contrast section info popover",
    ).body,
  );
  assert.equal(hcInfoPopoverDecls.background, "var(--kb-surface)");
  assert.equal(hcInfoPopoverDecls["backdrop-filter"], "none");

  const vlCompDecls = extractDeclarations(
    findBlock(
      blocks,
      b => b.selector === '.kb-ask-msg-html [data-vl-component], .kb-ask-msg-html [data-vl-component-error="true"]',
      "Ask visual-language component box",
    ).body,
  );
  assert.equal(vlCompDecls["overflow-x"], "auto");
  assert.equal(vlCompDecls["max-width"], "100%");

  const quickDecls = extractDeclarations(
    findBlock(blocks, b => b.selector === ".kb-ask-quick", ".kb-ask-quick").body,
  );
  assert.equal(quickDecls["border-top"], "1px solid var(--kb-border)");

  // A4: Send button enabled and disabled states use full-opacity theme tokens meeting AA (and AAA in HC).
  const sendEnabled = extractDeclarations(
    findBlock(blocks, b => b.selector === ".kb-ask-send-btn", ".kb-ask-send-btn").body,
  );
  assert.equal(sendEnabled.background, "var(--kb-accent)");
  assert.equal(sendEnabled.color, "var(--kb-on-accent)");
  assert.equal(sendEnabled.border, "1px solid var(--kb-accent)");

  const sendDisabled = extractDeclarations(
    findBlock(blocks, b => b.selector === ".kb-ask-send-btn:disabled", ".kb-ask-send-btn:disabled").body,
  );
  assert.equal(sendDisabled.opacity, "1");
  assert.equal(sendDisabled.background, "var(--kb-surface)");
  assert.equal(sendDisabled.color, "var(--kb-ink-muted)");
  assert.equal(sendDisabled["border-color"], "var(--kb-border-strong)");

  // Disabled standard/primary/danger buttons follow DESIGN.md full-opacity outlined tokens (AA / AAA in HC).
  const kbBtnDisabled = extractDeclarations(
    findBlock(
      blocks,
      b =>
        b.media === null &&
        b.selector === ".kb-btn:disabled, .kb-btn-primary:disabled, .kb-btn-danger:disabled",
      ".kb-btn:disabled",
    ).body,
  );
  assert.equal(kbBtnDisabled.opacity, "1");
  assert.equal(kbBtnDisabled.background, "var(--kb-surface)");
  assert.equal(kbBtnDisabled.color, "var(--kb-ink-muted)");
  assert.equal(kbBtnDisabled["border-color"], "var(--kb-border-strong)");

  const vlBtnDisabled = extractDeclarations(
    findBlock(
      blocks,
      b =>
        b.media === null &&
        b.selector ===
          ".kb-canvas[data-vl-style] .kb-btn:disabled, .kb-canvas[data-vl-style] .kb-btn-primary:disabled, .kb-canvas[data-vl-style] .kb-btn-danger:disabled",
      ".kb-canvas[data-vl-style] .kb-btn:disabled",
    ).body,
  );
  assert.equal(vlBtnDisabled.opacity, "1");
  assert.equal(vlBtnDisabled.background, "var(--vl-surface)");
  assert.equal(vlBtnDisabled.color, "var(--vl-muted)");
  assert.equal(vlBtnDisabled["border-color"], "var(--vl-rule-strong)");

  const sendShortcut = extractDeclarations(
    findBlock(blocks, b => b.media === null && b.selector === ".kb-ask-send-shortcut", ".kb-ask-send-shortcut").body,
  );
  assert.equal(sendShortcut.color, "inherit");
  assert.equal(sendShortcut.opacity, undefined);

  // F10: Composer form uses an inline-size container query to hide the shortcut badge at narrow widths.
  const askFormDecls = extractDeclarations(
    findBlock(blocks, b => b.media === null && b.selector === ".kb-ask-form", ".kb-ask-form").body,
  );
  assert.equal(askFormDecls["container-type"], "inline-size");
  const narrowShortcutBlock = findBlock(
    blocks,
    b =>
      b.media &&
      b.media.startsWith("@container") &&
      b.selector === ".kb-ask-send-shortcut",
    "F10 narrow composer shortcut badge hide rule",
  );
  assert.equal(extractDeclarations(narrowShortcutBlock.body).display, "none");

  const sendModes = [
    { name: "light", selector: ':root, :root[data-color-mode="light"]', minRatio: WCAG_AA_TEXT },
    { name: "dark", selector: ':root[data-color-mode="dark"]', minRatio: WCAG_AA_TEXT },
    { name: "light-high-contrast", selector: ':root[data-vl-contrast="high"]', minRatio: WCAG_AAA_HIGH_CONTRAST },
    { name: "dark-high-contrast", selector: ':root[data-color-mode="dark"][data-vl-contrast="high"]', minRatio: WCAG_AAA_HIGH_CONTRAST },
  ];
  for (const mode of sendModes) {
    const tokens = extractCustomProps(
      findBlock(blocks, b => b.media === null && b.selector === mode.selector, mode.name).body,
    );
    const bg = parseCssColor(tokens["--kb-bg"]);
    const surface = parseCssColor(tokens["--kb-surface"], bg);
    const enabledRatio = contrastRatio(
      parseCssColor(tokens["--kb-on-accent"]),
      parseCssColor(tokens["--kb-accent"]),
    );
    const disabledRatio = contrastRatio(
      parseCssColor(tokens["--kb-ink-muted"]),
      surface,
    );
    assert.ok(
      enabledRatio >= mode.minRatio,
      `Send enabled [${mode.name}] contrast ${enabledRatio.toFixed(2)}:1 < ${mode.minRatio}:1`,
    );
    assert.ok(
      disabledRatio >= mode.minRatio,
      `Send disabled [${mode.name}] contrast ${disabledRatio.toFixed(2)}:1 < ${mode.minRatio}:1`,
    );
  }
});

test("visual_language.css passes WCAG AA (4.5:1) across all 11 styles x 13 accents x Light/Dark and AAA (7:1) in High Contrast (F11, F15, C53)", () => {
  const registry = JSON.parse(fs.readFileSync(REGISTRY_PATH, "utf8"));
  const cssText = fs.readFileSync(VL_CSS_PATH, "utf8");
  const blocks = parseRuleBlocks(cssText);

  const styleTokens = { light: {}, dark: {} };
  for (const styleName of Object.keys(registry.styles)) {
    const lightBlock = findBlock(
      blocks,
      b => b.media === null && b.selector === `[data-vl-style="${styleName}"]`,
      `style ${styleName} (light)`,
    );
    const darkBlock = findBlock(
      blocks,
      b =>
        b.media === null &&
        b.selector ===
          `:is([data-color-mode="dark"] [data-vl-style="${styleName}"], [data-color-mode="dark"][data-vl-style="${styleName}"])`,
      `style ${styleName} (dark)`,
    );
    const systemDarkBlock = findBlock(
      blocks,
      b =>
        b.media === "@media (prefers-color-scheme: dark)" &&
        b.selector ===
          `:is([data-color-mode="system"] [data-vl-style="${styleName}"], [data-color-mode="system"][data-vl-style="${styleName}"])`,
      `style ${styleName} (system dark)`,
    );
    const lightProps = extractCustomProps(lightBlock.body);
    const darkProps = extractCustomProps(darkBlock.body);
    const systemDarkProps = extractCustomProps(systemDarkBlock.body);
    assert.equal(
      systemDarkProps["--vl-bg"],
      darkProps["--vl-bg"],
      `style ${styleName} system dark --vl-bg must match explicit dark`,
    );
    assert.equal(
      systemDarkProps["--vl-surface"],
      darkProps["--vl-surface"],
      `style ${styleName} system dark --vl-surface must match explicit dark`,
    );
    styleTokens.light[styleName] = lightProps;
    styleTokens.dark[styleName] = darkProps;
  }

  const accentTokens = { light: {}, dark: {} };
  for (const [accentName, meta] of Object.entries(registry.accents)) {
    const lightBlock = findBlock(
      blocks,
      b => b.media === null && b.selector === `[data-vl-accent="${accentName}"]`,
      `accent ${accentName} (light)`,
    );
    const darkBlock = findBlock(
      blocks,
      b =>
        b.media === null &&
        b.selector ===
          `:is([data-color-mode="dark"] [data-vl-accent="${accentName}"], [data-color-mode="dark"][data-vl-accent="${accentName}"])`,
      `accent ${accentName} (dark)`,
    );
    const systemDarkBlock = findBlock(
      blocks,
      b =>
        b.media === "@media (prefers-color-scheme: dark)" &&
        b.selector ===
          `:is([data-color-mode="system"] [data-vl-accent="${accentName}"], [data-color-mode="system"][data-vl-accent="${accentName}"])`,
      `accent ${accentName} (system dark)`,
    );
    const lightProps = extractCustomProps(lightBlock.body);
    const darkProps = extractCustomProps(darkBlock.body);
    const systemDarkProps = extractCustomProps(systemDarkBlock.body);

    // Registry and CSS stay in lockstep on fill and on-accent colors.
    assert.equal(
      lightProps["--vl-acc"].toLowerCase(),
      meta.hex.toLowerCase(),
      `registry.json hex must match visual_language.css --vl-acc for ${accentName}`,
    );
    assert.equal(
      lightProps["--vl-on-acc"].toLowerCase(),
      meta.on_accent.toLowerCase(),
      `registry.json on_accent must match visual_language.css --vl-on-acc for ${accentName}`,
    );
    assert.equal(
      systemDarkProps["--vl-link"],
      darkProps["--vl-link"],
      `accent ${accentName} system dark --vl-link must match explicit dark`,
    );

    const onAccRatio = contrastRatio(
      parseCssColor(lightProps["--vl-on-acc"]),
      parseCssColor(lightProps["--vl-acc"]),
    );
    assert.ok(
      onAccRatio >= WCAG_AA_TEXT,
      `accent ${accentName}: --vl-on-acc on --vl-acc contrast ${onAccRatio.toFixed(2)}:1 < ${WCAG_AA_TEXT}:1`,
    );

    accentTokens.light[accentName] = lightProps;
    accentTokens.dark[accentName] = { ...lightProps, ...darkProps };
  }

  // Generated-site integration tokens (--verify, --warn) in light and dark modes (F15).
  const siteLightBlock = findBlock(
    blocks,
    b =>
      b.media === null &&
      b.selector.includes("html:root[data-vl-style]") &&
      b.selector.includes('html:root[data-color-mode="light"][data-vl-style]'),
    "generated-site light integration tokens",
  );
  const siteDarkBlock = findBlock(
    blocks,
    b => b.media === null && b.selector === 'html:root[data-color-mode="dark"][data-vl-style]',
    "generated-site dark integration tokens",
  );
  const siteTokens = {
    light: extractCustomProps(siteLightBlock.body),
    dark: extractCustomProps(siteDarkBlock.body),
  };

  let checkedStyleAccentModes = 0;
  for (const styleName of Object.keys(registry.styles)) {
    for (const mode of ["light", "dark"]) {
      const st = styleTokens[mode][styleName];
      const bg = parseCssColor(st["--vl-bg"]);
      const surface = parseCssColor(st["--vl-surface"], bg);
      const ink = parseCssColor(st["--vl-ink"]);

      for (const [surfaceName, backdrop] of [
        ["--vl-bg", bg],
        ["--vl-surface", surface],
      ]) {
        const inkRatio = contrastRatio(ink, backdrop);
        assert.ok(
          inkRatio >= WCAG_AA_TEXT,
          `${styleName}/${mode}: --vl-ink on ${surfaceName} contrast ${inkRatio.toFixed(2)}:1 < ${WCAG_AA_TEXT}:1`,
        );

        for (const siteVar of ["--verify", "--warn"]) {
          const siteFg = parseCssColor(siteTokens[mode][siteVar]);
          const siteRatio = contrastRatio(siteFg, backdrop);
          assert.ok(
            siteRatio >= WCAG_AA_TEXT,
            `${styleName}/${mode}: generated-site ${siteVar} on ${surfaceName} contrast ${siteRatio.toFixed(2)}:1 < ${WCAG_AA_TEXT}:1`,
          );
        }
      }

      for (const accentName of Object.keys(registry.accents)) {
        const ac = accentTokens[mode][accentName];
        const link = parseCssColor(ac["--vl-link"]);
        for (const [surfaceName, backdrop] of [
          ["--vl-bg", bg],
          ["--vl-surface", surface],
        ]) {
          const linkRatio = contrastRatio(link, backdrop);
          assert.ok(
            linkRatio >= WCAG_AA_TEXT,
            `${styleName}/${accentName}/${mode}: --vl-link on ${surfaceName} contrast ${linkRatio.toFixed(2)}:1 < ${WCAG_AA_TEXT}:1`,
          );
        }
        checkedStyleAccentModes += 1;
      }
    }
  }
  assert.equal(checkedStyleAccentModes, 11 * 13 * 2);

  // High contrast overrides in light and dark modes (WCAG AAA 7:1).
  const hcLightBlock = findBlock(
    blocks,
    b =>
      b.media === null &&
      b.selector.includes('[data-vl-contrast="high"] [data-vl-style][data-vl-accent]') &&
      !b.selector.includes("data-color-mode"),
    "visual_language.css high-contrast light",
  );
  const hcDarkBlock = findBlock(
    blocks,
    b =>
      b.media === null &&
      b.selector.includes('[data-color-mode="dark"][data-vl-contrast="high"] [data-vl-style][data-vl-accent]'),
    "visual_language.css high-contrast dark",
  );
  const hcSystemDarkBlock = findBlock(
    blocks,
    b =>
      b.media === "@media (prefers-color-scheme: dark)" &&
      b.selector.includes('[data-color-mode="system"][data-vl-contrast="high"] [data-vl-style][data-vl-accent]'),
    "visual_language.css high-contrast system dark",
  );

  for (const [hcName, hcBlock] of [
    ["high-contrast light", hcLightBlock],
    ["high-contrast dark", hcDarkBlock],
    ["high-contrast system dark", hcSystemDarkBlock],
  ]) {
    const props = extractCustomProps(hcBlock.body);
    const bg = parseCssColor(props["--vl-bg"]);
    const surface = parseCssColor(props["--vl-surface"], bg);
    const acc = parseCssColor(props["--vl-acc"]);
    const onAcc = parseCssColor(props["--vl-on-acc"]);
    const onAccRatio = contrastRatio(onAcc, acc);
    assert.ok(
      onAccRatio >= WCAG_AAA_HIGH_CONTRAST,
      `${hcName}: --vl-on-acc on --vl-acc contrast ${onAccRatio.toFixed(2)}:1 < ${WCAG_AAA_HIGH_CONTRAST}:1`,
    );

    for (const fgVar of ["--vl-ink", "--vl-muted", "--vl-link", "--vl-red"]) {
      const fg = parseCssColor(props[fgVar]);
      for (const [surfaceName, backdrop] of [
        ["--vl-bg", bg],
        ["--vl-surface", surface],
      ]) {
        const ratio = contrastRatio(fg, backdrop);
        assert.ok(
          ratio >= WCAG_AAA_HIGH_CONTRAST,
          `${hcName}: ${fgVar} on ${surfaceName} contrast ${ratio.toFixed(2)}:1 < ${WCAG_AAA_HIGH_CONTRAST}:1`,
        );
      }
    }
  }
});

test("#381 (C04/C05/C13/C15/C16): zero disabled button styles rely on lowered opacity (< 1) and final disabled rules meet WCAG AA/AAA", () => {
  const wsBlocks = parseRuleBlocks(fs.readFileSync(WORKSPACE_CSS_PATH, "utf8"));
  const obBlocks = parseRuleBlocks(fs.readFileSync(ONBOARDING_CSS_PATH, "utf8"));
  const vlBlocks = parseRuleBlocks(fs.readFileSync(VL_CSS_PATH, "utf8"));

  // Non-button disabled/locked rules explicitly audited and out of scope for disabled buttons.
  const ALLOWED_NON_BUTTON_DISABLED_SELECTORS = [
    ".single-range:disabled",
    ".toggle input:disabled + span",
    ".agent-row.is-locked .toggle",
  ];

  // Split selector lists at top-level commas (outside parentheses) so allow-list checks apply per selector (C15).
  function splitSelectors(selectorText) {
    const parts = [];
    let depth = 0;
    let start = 0;
    for (let idx = 0; idx < selectorText.length; idx += 1) {
      const ch = selectorText[idx];
      if (ch === "(") depth += 1;
      else if (ch === ")") depth = Math.max(0, depth - 1);
      else if (ch === "," && depth === 0) {
        parts.push(selectorText.slice(start, idx).trim());
        start = idx + 1;
      }
    }
    parts.push(selectorText.slice(start).trim());
    return parts.filter(Boolean);
  }

  function resolveTokenValue(rawValue, tokens) {
    let value = String(rawValue || "").trim();
    for (let guard = 0; guard < 5; guard += 1) {
      const m = value.match(/^var\(\s*(--[a-z0-9-]+)(?:\s*,\s*([^)]+))?\s*\)$/i);
      if (!m) break;
      const resolved = tokens[m[1]];
      if (resolved !== undefined) {
        value = resolved.trim();
      } else if (m[2] !== undefined) {
        value = m[2].trim();
      } else {
        break;
      }
    }
    return value;
  }

  function assertNoFadedDisabledButtons(blocks, fileLabel) {
    for (const block of blocks) {
      const decls = extractDeclarations(block.body);
      if (decls.opacity === undefined) continue;
      const num = Number(decls.opacity);
      if (Number.isFinite(num) && num >= 1) continue;
      for (const singleSel of splitSelectors(block.selector)) {
        if (
          !singleSel.includes(":disabled") &&
          !singleSel.includes("[disabled]") &&
          !singleSel.includes('aria-disabled="true"') &&
          !singleSel.includes(".is-locked") &&
          !singleSel.includes("is-action-pending") &&
          !singleSel.includes("channel-item.is-unavailable")
        ) {
          continue;
        }
        if (ALLOWED_NON_BUTTON_DISABLED_SELECTORS.some(allowed => singleSel.includes(allowed))) {
          continue;
        }
        assert.fail(
          `${fileLabel} disabled button selector '${singleSel}' must not lower opacity (got opacity: ${decls.opacity})`,
        );
      }
    }
  }

  assertNoFadedDisabledButtons(wsBlocks, "workspace.css");
  assertNoFadedDisabledButtons(obBlocks, "onboarding styles.css");
  assertNoFadedDisabledButtons(vlBlocks, "visual_language.css");

  // workspace.css disabled buttons use full-opacity outlined tokens (AA in light/dark, AAA in HC).
  const kbBtnDisabled = extractDeclarations(
    findBlock(
      wsBlocks,
      b =>
        b.selector.includes(".kb-btn:disabled") &&
        b.selector.includes(".kb-btn-primary:disabled") &&
        b.selector.includes(".kb-btn-danger:disabled") &&
        !b.selector.includes("[data-vl-style]"),
      "workspace.css .kb-btn:disabled",
    ).body,
  );
  assert.equal(kbBtnDisabled.opacity, "1");
  assert.equal(kbBtnDisabled.background, "var(--kb-surface)");
  assert.equal(kbBtnDisabled.color, "var(--kb-ink-muted)");
  assert.equal(kbBtnDisabled["border-color"], "var(--kb-border-strong)");

  const vlCanvasBtnDisabled = extractDeclarations(
    findBlock(
      wsBlocks,
      b => b.selector.includes(".kb-canvas[data-vl-style] .kb-btn-primary:disabled"),
      "workspace.css [data-vl-style] .kb-btn-primary:disabled",
    ).body,
  );
  assert.equal(vlCanvasBtnDisabled.opacity, "1");
  assert.equal(vlCanvasBtnDisabled.background, "var(--vl-surface)");
  assert.equal(vlCanvasBtnDisabled.color, "var(--vl-muted)");

  // C13 + PR-6: Locked /knowledge preference switch uses full opacity (1) with muted strong text and non-accent outlined track.
  const lockedSwitchRoot = extractDeclarations(
    findBlock(
      wsBlocks,
      b =>
        b.selector.includes(".kb-pref-switch:disabled") &&
        b.selector.includes('.kb-pref-switch[aria-disabled="true"]') &&
        b.selector.includes(".kb-pref-switch.is-locked") &&
        !b.selector.includes(".kb-pref-switch-copy") &&
        !b.selector.includes(".kb-pref-switch-track"),
      "workspace.css locked pref switch root",
    ).body,
  );
  assert.equal(lockedSwitchRoot.opacity, "1");

  const lockedSwitchTrack = extractDeclarations(
    findBlock(
      wsBlocks,
      b => b.selector.includes(".kb-pref-switch.is-locked .kb-pref-switch-track") && !b.selector.includes("::after"),
      "workspace.css locked pref switch track",
    ).body,
  );
  assert.equal(lockedSwitchTrack.background, "var(--kb-surface)");

  // visual_language.css button:disabled uses full opacity with --vl-muted on --vl-surface.
  const vlBtnDisabled = extractDeclarations(
    findBlock(vlBlocks, b => b.selector === "html[data-vl-style] button:disabled", "visual_language button:disabled").body,
  );
  assert.equal(vlBtnDisabled.opacity, "1");
  assert.equal(vlBtnDisabled.background, "var(--vl-surface)");
  assert.equal(vlBtnDisabled.color, "var(--vl-muted)");

  // C15: Read actual declarations from onboarding styles.css final unified light & dark disabled blocks,
  // resolve var(...) against :root tokens, and assert computed WCAG AA contrast directly.
  const obLightTokens = extractCustomProps(
    findBlock(obBlocks, b => b.media === null && b.selector === ":root", "onboarding styles.css :root").body,
  );
  const obDarkTokens = {
    ...obLightTokens,
    ...extractCustomProps(
      findBlock(obBlocks, b => b.media === null && b.selector === ':root[data-color-mode="dark"]', "onboarding styles.css dark :root").body,
    ),
  };

  const unifiedLightDisabled = extractDeclarations(
    findBlock(
      obBlocks,
      b =>
        !b.selector.startsWith(':root[data-color-mode="dark"]') &&
        b.selector.includes(".button.primary:not(.is-refreshing)") &&
        b.selector.includes(".send-icon-button") &&
        b.selector.includes(":disabled"),
      "onboarding unified light disabled buttons",
    ).body,
  );
  assert.equal(unifiedLightDisabled.opacity, "1");
  assert.ok(unifiedLightDisabled["border-color"], "Light disabled buttons must declare border-color");
  const lightDisabledBg = parseCssColor(
    resolveTokenValue(unifiedLightDisabled.background, obLightTokens),
    [255, 255, 255],
  );
  const lightDisabledFg = parseCssColor(
    resolveTokenValue(unifiedLightDisabled.color, obLightTokens),
    lightDisabledBg,
  );
  const lightRatio = contrastRatio(lightDisabledFg, lightDisabledBg);
  assert.ok(
    lightRatio >= WCAG_AA_TEXT,
    `onboarding styles.css light disabled button rule contrast ${lightRatio.toFixed(2)}:1 < ${WCAG_AA_TEXT}:1`,
  );

  const unifiedDarkDisabled = extractDeclarations(
    findBlock(
      obBlocks,
      b =>
        b.selector.startsWith(':root[data-color-mode="dark"]') &&
        b.selector.includes(".button.primary:not(.is-refreshing)") &&
        b.selector.includes(".send-icon-button") &&
        b.selector.includes(":disabled"),
      "onboarding unified dark disabled buttons",
    ).body,
  );
  assert.equal(unifiedDarkDisabled.opacity, "1");
  assert.ok(unifiedDarkDisabled["border-color"], "Dark disabled buttons must declare border-color");
  const darkDisabledBg = parseCssColor(
    resolveTokenValue(unifiedDarkDisabled.background, obDarkTokens),
    [11, 21, 27],
  );
  const darkDisabledFg = parseCssColor(
    resolveTokenValue(unifiedDarkDisabled.color, obDarkTokens),
    darkDisabledBg,
  );
  const darkRatio = contrastRatio(darkDisabledFg, darkDisabledBg);
  assert.ok(
    darkRatio >= WCAG_AA_TEXT,
    `onboarding styles.css dark disabled button rule contrast ${darkRatio.toFixed(2)}:1 < ${WCAG_AA_TEXT}:1`,
  );

  // C13 + C15: Verify step-button locked/disabled, channel-item.is-unavailable + channel-title:disabled, and thread-ref-chip-remove:disabled rules directly.
  const lightStepDisabled = extractDeclarations(
    findBlock(obBlocks, b => b.selector === ".step-button.is-locked, .step-button:disabled", "light .step-button:disabled").body,
  );
  assert.equal(lightStepDisabled.opacity, "1");
  assert.equal(lightStepDisabled.background, "transparent");
  const lightStepFg = parseCssColor(resolveTokenValue(lightStepDisabled.color, obLightTokens), [246, 254, 251]);
  assert.ok(contrastRatio(lightStepFg, [246, 254, 251]) >= WCAG_AA_TEXT);

  const channelUnavailable = extractDeclarations(
    findBlock(obBlocks, b => b.selector === ".channel-item.is-unavailable", ".channel-item.is-unavailable").body,
  );
  assert.equal(channelUnavailable.opacity, "1");
  const channelUnavailableBg = parseCssColor(
    resolveTokenValue(channelUnavailable.background, obLightTokens),
    [255, 255, 255],
  );
  const channelTitleDisabled = extractDeclarations(
    findBlock(obBlocks, b => b.selector.includes(".channel-title:disabled") && !b.selector.includes("dark"), ".channel-title:disabled").body,
  );
  assert.equal(channelTitleDisabled.opacity, "1");
  const channelTitleFg = parseCssColor(resolveTokenValue(channelTitleDisabled.color, obLightTokens), channelUnavailableBg);
  assert.ok(contrastRatio(channelTitleFg, channelUnavailableBg) >= WCAG_AA_TEXT);

  const threadRefRemoveLight = extractDeclarations(
    findBlock(
      obBlocks,
      b => b.selector.includes(".thread-ref-chip-remove:disabled") && !b.selector.includes("dark"),
      "light .thread-ref-chip-remove:disabled",
    ).body,
  );
  assert.equal(threadRefRemoveLight.opacity, "1");
  const threadRefRemoveDark = extractDeclarations(
    findBlock(
      obBlocks,
      b => b.selector.includes(".thread-ref-chip-remove:disabled") && b.selector.includes("dark"),
      "dark .thread-ref-chip-remove:disabled",
    ).body,
  );
  assert.equal(threadRefRemoveDark.opacity, "1");

  const refreshingRule = extractDeclarations(
    findBlock(
      obBlocks,
      b => b.selector.includes(".button.is-refreshing:disabled"),
      ".button.is-refreshing:disabled",
    ).body,
  );
  assert.equal(refreshingRule.color, "transparent");
  assert.equal(refreshingRule.opacity, "1");
});
