#!/usr/bin/env node
/**
 * Real Chromium Playwright browser probe for the standalone Quiet/Notion-style
 * Knowledge workspace (`/knowledge`) served by the test-only fixture
 * `tests/knowledge_browser_fixture.py`.
 *
 * Covers Acceptance Criterion A4 plus the TipTap visual editor runtime checks
 * (C78–C98):
 * - Zero external network requests, console errors, page errors, or CSP violations
 * - Unauthenticated boot gate -> Web Chat sign-in -> `/knowledge` workspace
 * - Local KaTeX math and sanitized Mermaid diagram rendering
 * - Sticky Table of Contents and Wikipedia-style `[[wikilink]]` hover preview card
 * - Clickable red link creating a missing page pre-filled with slug/title
 * - Quiet/Notion TipTap editor: `/` slash menu, `[[` wikilink autocomplete,
 *   Raw Markdown source toggle, KaTeX editor previews (C80), soft line ends (C78),
 *   caret stability in source fields (C79), refusal recovery + Undo (C81),
 *   stable always-mounted table controls with zero mouse-down shift & real drag
 *   selection (C82/C96), real drag + Ctrl+C/Ctrl+V table cell paste (C92/C98),
 *   HTML inline code paste preserving `__init__` and backticks (C97), and save
 * - Cmd/Ctrl+K quick switcher and visual revision diff viewer
 * - Theme switching (Paper -> Ink dark Mermaid re-render -> Warm Sepia -> High Contrast)
 *   and typography/width controls
 * - Wiki Health dashboard
 * - Export ZIP downloads (Markdown vault and offline static HTML) validated with zipfile
 * - Classic `/webchat?view=knowledge` parity and cross-link to `/knowledge`
 *
 * Run it through pytest, which starts the fixture on a free port, runs this probe
 * against it and fails on any route the fixture does not serve:
 *   RUN_CHROMIUM_TESTS=1 .venv/bin/pytest tests/test_knowledge_workspace_browser.py
 *
 * Usage when a fixture is already running:
 *   node tests/knowledge_workspace_browser_probe.mjs <base-url> [<screenshots-dir>]
 */

import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import { createRequire } from "node:module";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const require = createRequire(import.meta.url);
const { chromium } = require("playwright");

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");

function resolvePythonBin() {
  const venvPy = path.join(REPO_ROOT, ".venv", "bin", "python");
  return fs.existsSync(venvPy) ? venvPy : "python3";
}

function inspectZipBytes(zipBuffer, readEntries = []) {
  const py = resolvePythonBin();
  const tmpFile = path.join(os.tmpdir(), `ua-kb-export-check-${process.pid}-${Date.now()}.zip`);
  fs.writeFileSync(tmpFile, zipBuffer);
  try {
    const out = execFileSync(
      py,
      [
        "-c",
        [
          "import json, sys, zipfile",
          "wanted = json.loads(sys.argv[2])",
          "with zipfile.ZipFile(sys.argv[1], 'r') as zf:",
          "    bad = zf.testzip()",
          "    names = zf.namelist()",
          "    entries = {n: zf.read(n).decode('utf-8', 'replace') for n in wanted if n in names}",
          "    print(json.dumps({'bad': bad, 'names': names, 'entries': entries}))",
        ].join("\n"),
        tmpFile,
        JSON.stringify(readEntries),
      ],
      { encoding: "utf8" },
    );
    return JSON.parse(out);
  } finally {
    fs.rmSync(tmpFile, { force: true });
  }
}

async function selectSubstringInArticle(page, needle, subNeedle = null) {
  const selected = await page.evaluate(
    ({ target, sub }) => {
      const root = document.querySelector('[data-testid="article-body"]');
      if (!root) return false;
      const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
      let node;
      while ((node = walker.nextNode())) {
        const idx = node.nodeValue.indexOf(target);
        if (idx !== -1) {
          const start = sub ? idx + target.indexOf(sub) : idx;
          const len = sub ? sub.length : target.length;
          const range = document.createRange();
          range.setStart(node, start);
          range.setEnd(node, start + len);
          const sel = window.getSelection();
          sel.removeAllRanges();
          sel.addRange(range);
          root.dispatchEvent(new MouseEvent("mouseup", { bubbles: true }));
          return true;
        }
      }
      return false;
    },
    { target: needle, sub: subNeedle },
  );
  assert.equal(selected, true, `Could not select "${subNeedle || needle}" in article body`);
}

async function placeCaretInText(page, needle, offsetFromStart) {
  const placed = await page.evaluate(
    ({ target, offset }) => {
      const root = document.querySelector('[data-testid="tiptap-editor-content"]');
      if (!root) return false;
      const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
      let node;
      while ((node = walker.nextNode())) {
        const idx = node.nodeValue.indexOf(target);
        if (idx !== -1) {
          const range = document.createRange();
          const pos = Math.min(node.nodeValue.length, Math.max(0, idx + offset));
          range.setStart(node, pos);
          range.collapse(true);
          const sel = window.getSelection();
          sel.removeAllRanges();
          sel.addRange(range);
          return true;
        }
      }
      return false;
    },
    { target: needle, offset: offsetFromStart },
  );
  assert.equal(placed, true, `Could not place caret at "${needle}" + ${offsetFromStart}`);
}

async function selectSubstringInEditor(page, needle, subNeedle = null) {
  const selected = await page.evaluate(
    ({ target, sub }) => {
      const root = document.querySelector('[data-testid="tiptap-editor-content"]');
      if (!root) return false;
      const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
      let node;
      while ((node = walker.nextNode())) {
        const idx = node.nodeValue.indexOf(target);
        if (idx !== -1) {
          const start = sub ? idx + target.indexOf(sub) : idx;
          const len = sub ? sub.length : target.length;
          const range = document.createRange();
          range.setStart(node, start);
          range.setEnd(node, start + len);
          const sel = window.getSelection();
          sel.removeAllRanges();
          sel.addRange(range);
          return true;
        }
      }
      return false;
    },
    { target: needle, sub: subNeedle },
  );
  assert.equal(selected, true, `Could not select "${subNeedle || needle}" in "${needle}"`);
}

async function getSubstringRectInEditor(page, needle, subNeedle) {
  const rect = await page.evaluate(
    ({ target, sub }) => {
      const root = document.querySelector('[data-testid="tiptap-editor-content"]');
      if (!root) return null;
      const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
      let node;
      while ((node = walker.nextNode())) {
        const idx = node.nodeValue.indexOf(target);
        if (idx !== -1) {
          const start = idx + target.indexOf(sub);
          const range = document.createRange();
          range.setStart(node, start);
          range.setEnd(node, start + sub.length);
          const r = range.getBoundingClientRect();
          return { x: r.left, y: r.top, width: r.width, height: r.height };
        }
      }
      return null;
    },
    { target: needle, sub: subNeedle },
  );
  assert.ok(rect && rect.width > 0, `Could not measure "${subNeedle}" in "${needle}"`);
  return rect;
}

/**
 * Measure rendered WCAG 2.1 contrast ratios in Chromium for F2 / F11 / C53:
 * Ask bubble, Send button, Ask avatar, Ask & Preferences switch thumbs (on/off),
 * and the active article canvas's visual-language link/accent pairs.
 */
async function assertRenderedContrast(page, modeLabel, minRatio) {
  // Wait briefly for CSS color transitions on switches to settle.
  await page.waitForTimeout(240);
  const results = await page.evaluate(() => {
    function parseRgb(raw) {
      const m = String(raw || "").match(/rgba?\(\s*([\d.]+)[,\s]+([\d.]+)[,\s]+([\d.]+)(?:[,\s/]+([\d.]+))?\s*\)/);
      if (!m) return null;
      return [Number(m[1]), Number(m[2]), Number(m[3]), m[4] === undefined ? 1 : Number(m[4])];
    }
    function composite(fg, bg) {
      const a = fg[3];
      return [
        Math.round(fg[0] * a + bg[0] * (1 - a)),
        Math.round(fg[1] * a + bg[1] * (1 - a)),
        Math.round(fg[2] * a + bg[2] * (1 - a)),
        1,
      ];
    }
    function lum(rgb) {
      const [r, g, b] = rgb.slice(0, 3).map(c => {
        const s = c / 255;
        return s <= 0.03928 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4);
      });
      return 0.2126 * r + 0.7152 * g + 0.0722 * b;
    }
    function ratio(fg, bg) {
      const la = lum(fg);
      const lb = lum(bg);
      return (Math.max(la, lb) + 0.05) / (Math.min(la, lb) + 0.05);
    }
    function resolveVarColor(el, propName, backdrop = [255, 255, 255, 1]) {
      const probe = document.createElement("span");
      probe.style.color = `var(${propName})`;
      probe.style.display = "none";
      el.appendChild(probe);
      const computed = getComputedStyle(probe).color;
      probe.remove();
      const parsed = parseRgb(computed);
      return parsed ? composite(parsed, backdrop) : null;
    }

    const pairs = [];
    const checkEl = (name, selector) => {
      const el = document.querySelector(selector);
      if (!el) {
        pairs.push({ name, missing: true });
        return;
      }
      const st = getComputedStyle(el);
      const fg = parseRgb(st.color);
      const bg = parseRgb(st.backgroundColor);
      pairs.push({ name, ratio: fg && bg ? ratio(fg, bg) : 0, fg: st.color, bg: st.backgroundColor });
    };
    const checkSwitchThumb = (name, trackSelector) => {
      const track = document.querySelector(trackSelector);
      if (!track) {
        pairs.push({ name, missing: true });
        return;
      }
      const trackBg = parseRgb(getComputedStyle(track).backgroundColor);
      const thumbBg = parseRgb(getComputedStyle(track, "::after").backgroundColor);
      pairs.push({
        name,
        ratio: thumbBg && trackBg ? ratio(thumbBg, trackBg) : 0,
        fg: getComputedStyle(track, "::after").backgroundColor,
        bg: getComputedStyle(track).backgroundColor,
      });
    };

    checkEl("ask-user-bubble", ".kb-ask-bubble");
    checkEl("ask-send-btn", '[data-testid="ask-send-btn"]');
    checkEl("ask-avatar", ".kb-ask-avatar");
    checkSwitchThumb("ask-share-switch-on", ".kb-ask-share-switch.is-on .kb-ask-switch-track");
    checkSwitchThumb("pref-switch-on", '[data-testid="pref-toggle-sidebar"] .kb-pref-switch-track');
    checkSwitchThumb("pref-switch-off", '[data-testid="pref-toggle-rail"] .kb-pref-switch-track');

    const canvas = document.querySelector('[data-testid="article-canvas"]');
    if (canvas) {
      const vlBg = resolveVarColor(canvas, "--vl-bg");
      const vlSurface = resolveVarColor(canvas, "--vl-surface", vlBg || [255, 255, 255, 1]);
      const vlAcc = resolveVarColor(canvas, "--vl-acc");
      const vlOnAcc = resolveVarColor(canvas, "--vl-on-acc");
      const vlLink = resolveVarColor(canvas, "--vl-link");
      if (vlOnAcc && vlAcc) {
        pairs.push({ name: "canvas-vl-on-acc-on-acc", ratio: ratio(vlOnAcc, vlAcc) });
      }
      if (vlLink && vlBg) {
        pairs.push({ name: "canvas-vl-link-on-bg", ratio: ratio(vlLink, vlBg) });
      }
      if (vlLink && vlSurface) {
        pairs.push({ name: "canvas-vl-link-on-surface", ratio: ratio(vlLink, vlSurface) });
      }
    }
    return pairs;
  });

  for (const item of results) {
    assert.equal(item.missing, undefined, `Contrast check [${modeLabel}]: missing element for ${item.name}`);
    assert.ok(
      item.ratio >= minRatio,
      `Contrast check [${modeLabel}] failed for ${item.name}: ${item.ratio.toFixed(2)}:1 < ${minRatio}:1 (fg=${item.fg}, bg=${item.bg})`,
    );
  }
}

async function assertDisabledSendContrast(page, modeLabel, minRatio) {
  await page.waitForTimeout(100);
  const info = await page.evaluate(() => {
    function parseRgb(raw) {
      const m = String(raw || "").match(/rgba?\(\s*([\d.]+)[,\s]+([\d.]+)[,\s]+([\d.]+)(?:[,\s/]+([\d.]+))?\s*\)/);
      if (!m) return null;
      return [Number(m[1]), Number(m[2]), Number(m[3]), m[4] === undefined ? 1 : Number(m[4])];
    }
    function lum(rgb) {
      const [r, g, b] = rgb.slice(0, 3).map(c => {
        const s = c / 255;
        return s <= 0.03928 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4);
      });
      return 0.2126 * r + 0.7152 * g + 0.0722 * b;
    }
    function ratio(fg, bg) {
      const la = lum(fg);
      const lb = lum(bg);
      return (Math.max(la, lb) + 0.05) / (Math.min(la, lb) + 0.05);
    }
    function composite(fg, bg) {
      const a = fg[3];
      return [
        Math.round(fg[0] * a + bg[0] * (1 - a)),
        Math.round(fg[1] * a + bg[1] * (1 - a)),
        Math.round(fg[2] * a + bg[2] * (1 - a)),
        1,
      ];
    }
    const btn = document.querySelector('[data-testid="ask-send-btn"]');
    if (!btn) return { missing: true };
    const st = getComputedStyle(btn);
    const fg = parseRgb(st.color);
    const bg = parseRgb(st.backgroundColor);

    // #381 (C05): Also measure disabled .kb-btn / .kb-btn-primary / .kb-btn-danger in both
    // workspace chrome and the active [data-vl-style] article canvas.
    const measureButton = (host, cls, label) => {
      const probe = document.createElement("button");
      probe.type = "button";
      probe.className = cls;
      probe.disabled = true;
      probe.textContent = "Disabled Action";
      host.appendChild(probe);
      const pst = getComputedStyle(probe);
      const opacity = pst.opacity;
      const borderStyle = pst.borderTopStyle;
      const borderWidth = parseFloat(pst.borderTopWidth || "0");
      const fgStr = pst.color;
      const bgStr = pst.backgroundColor;
      const pFg = parseRgb(fgStr);
      const rawBg = parseRgb(bgStr);
      const hostBg = parseRgb(getComputedStyle(host).backgroundColor) || [255, 255, 255, 1];
      const effBg = rawBg ? composite(rawBg, hostBg) : hostBg;
      const effFg = pFg ? composite(pFg, effBg) : null;
      probe.remove();
      return {
        label,
        opacity,
        borderStyle,
        borderWidth,
        fg: fgStr,
        bg: bgStr,
        ratio: effFg && effBg ? ratio(effFg, effBg) : 0,
      };
    };

    const canvas = document.querySelector('[data-testid="article-canvas"]');
    const extraButtons = [
      measureButton(document.body, "kb-btn", "chrome .kb-btn:disabled"),
      measureButton(document.body, "kb-btn kb-btn-primary", "chrome .kb-btn-primary:disabled"),
      measureButton(document.body, "kb-btn kb-btn-danger", "chrome .kb-btn-danger:disabled"),
    ];
    if (canvas) {
      extraButtons.push(
        measureButton(canvas, "kb-btn", "canvas .kb-btn:disabled"),
        measureButton(canvas, "kb-btn kb-btn-primary", "canvas .kb-btn-primary:disabled"),
        measureButton(canvas, "kb-btn kb-btn-danger", "canvas .kb-btn-danger:disabled"),
      );
    }

    return {
      disabled: btn.disabled,
      opacity: st.opacity,
      borderStyle: st.borderTopStyle,
      borderWidth: parseFloat(st.borderTopWidth || "0"),
      fg: st.color,
      bg: st.backgroundColor,
      ratio: fg && bg ? ratio(fg, bg) : 0,
      extraButtons,
    };
  });
  assert.equal(info.missing, undefined, `Disabled Send check [${modeLabel}]: missing ask-send-btn`);
  assert.equal(info.disabled, true, `Disabled Send check [${modeLabel}]: expected button disabled`);
  assert.equal(info.opacity, "1", `Disabled Send check [${modeLabel}]: expected opacity 1, got ${info.opacity}`);
  assert.equal(info.borderStyle, "solid", `Disabled Send check [${modeLabel}]: expected solid outline`);
  assert.ok(info.borderWidth >= 1, `Disabled Send check [${modeLabel}]: expected >=1px border`);
  assert.ok(
    info.ratio >= minRatio,
    `Disabled Send check [${modeLabel}] failed: ${info.ratio.toFixed(2)}:1 < ${minRatio}:1 (fg=${info.fg}, bg=${info.bg})`,
  );
  for (const extra of info.extraButtons || []) {
    assert.equal(extra.opacity, "1", `#381 [${modeLabel}] ${extra.label}: expected opacity 1, got ${extra.opacity}`);
    assert.equal(extra.borderStyle, "solid", `#381 [${modeLabel}] ${extra.label}: expected solid outline`);
    assert.ok(extra.borderWidth >= 1, `#381 [${modeLabel}] ${extra.label}: expected >=1px border`);
    assert.ok(
      extra.ratio >= minRatio,
      `#381 [${modeLabel}] ${extra.label} failed: ${extra.ratio.toFixed(2)}:1 < ${minRatio}:1 (fg=${extra.fg}, bg=${extra.bg})`,
    );
  }
}

async function main() {
  const baseUrl = process.argv[2];
  if (!baseUrl) {
    throw new Error("Usage: node tests/knowledge_workspace_browser_probe.mjs <base-url> [<screenshots-dir>]");
  }
  const shotsDir = process.argv[3] ? path.resolve(process.argv[3]) : "";
  if (shotsDir) {
    fs.mkdirSync(shotsDir, { recursive: true });
  }
  const savedScreenshots = [];
  async function saveShot(page, filename) {
    if (!shotsDir) return;
    const outPath = path.join(shotsDir, filename);
    await page.screenshot({ path: outPath });
    const stat = fs.statSync(outPath);
    assert.ok(stat.size > 0, `Saved screenshot ${filename} was empty`);
    savedScreenshots.push(filename);
  }

  const preview = { baseUrl: baseUrl.replace(/\/+$/, "") };
  const browser = await chromium.launch({
    headless: true,
    ignoreDefaultArgs: ["--hide-scrollbars"],
  });

  const consoleErrors = [];
  const pageErrors = [];
  const cspViolations = [];
  const externalRequests = [];
  const checks = [];

  try {
    const context = await browser.newContext({
      viewport: { width: 1400, height: 920 },
      acceptDownloads: true,
    });
    const page = await context.newPage();

    page.on("request", req => {
      const url = req.url();
      if (!url.startsWith(preview.baseUrl) && !url.startsWith("data:") && !url.startsWith("blob:")) {
        externalRequests.push(url);
      }
    });
    page.on("console", msg => {
      if (msg.type() === "error") consoleErrors.push(msg.text());
    });
    page.on("pageerror", err => pageErrors.push(String(err)));
    await page.addInitScript(() => {
      window.__cspViolations = [];
      window.addEventListener("securitypolicyviolation", e => {
        window.__cspViolations.push(`${e.violatedDirective}: ${e.blockedURI}`);
      });
    });

    // --- 1. Unauthenticated boot gate, sign-in, and /knowledge rich rendering ---
    await page.goto(`${preview.baseUrl}/knowledge`, { waitUntil: "load" });
    await page.waitForSelector('[data-testid="boot-gate"][data-boot-status="unauthenticated"]');
    // Clear the expected 401 console error from the unauthenticated session probe before signing in.
    consoleErrors.length = 0;

    const authStatus = await page.evaluate(async () => {
      const resp = await fetch("/api/web-chat/auth", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ token: "preview-token" }),
      });
      return resp.status;
    });
    assert.equal(authStatus, 200, "Expected preview Web Chat sign-in to succeed");

    await page.goto(`${preview.baseUrl}/knowledge`, { waitUntil: "load" });
    await page.waitForSelector('[data-testid="article-reader"]');
    assert.equal(await page.locator('[data-testid="article-title"]').innerText(), "Home");

    // Verify KaTeX math (inline + block fraction) and sanitized Mermaid SVG.
    const katexCount = await page.locator('[data-testid="article-body"] .katex').count();
    const fracCount = await page.locator('[data-testid="article-body"] .mfrac, [data-testid="article-body"] .frac-line').count();
    assert.ok(katexCount >= 2, `Expected >= 2 KaTeX formulas in article, got ${katexCount}`);
    assert.ok(fracCount > 0, "Expected KaTeX fraction layout in article block math");
    const articleInlineMathOverflow = await page.evaluate(() =>
      Array.from(document.querySelectorAll('[data-testid="article-body"] span[data-math-mode="inline"]')).map(el => ({
        text: (el.textContent || "").slice(0, 40),
        scrollWidth: el.scrollWidth,
        clientWidth: el.clientWidth,
        scrollHeight: el.scrollHeight,
        clientHeight: el.clientHeight,
      })),
    );
    assert.ok(articleInlineMathOverflow.length > 0, "Expected at least one inline KaTeX formula in article");
    for (const item of articleInlineMathOverflow) {
      assert.ok(
        item.scrollWidth <= item.clientWidth && item.scrollHeight <= item.clientHeight,
        `Article inline KaTeX formula must not scroll (${item.text}: scrollWidth=${item.scrollWidth}, clientWidth=${item.clientWidth}, scrollHeight=${item.scrollHeight}, clientHeight=${item.clientHeight})`,
      );
    }

    await page.waitForSelector('[data-testid="article-body"] svg');
    const mermaidCheck = await page.evaluate(() => {
      const svg = document.querySelector('[data-testid="article-body"] svg');
      if (!svg) return null;
      const html = svg.outerHTML;
      return {
        hasNodes: svg.querySelectorAll("g, path").length > 0,
        hasUnsafeTags: Boolean(svg.querySelector("script, foreignObject, iframe, object, embed")),
        hasInlineHandler: /\son[a-z]+\s*=/i.test(html),
      };
    });
    assert.ok(mermaidCheck?.hasNodes, "Expected rendered Mermaid SVG elements");
    assert.equal(mermaidCheck.hasUnsafeTags, false, "Mermaid SVG contained forbidden tags");
    assert.equal(mermaidCheck.hasInlineHandler, false, "Mermaid SVG contained inline event handlers");

    assert.ok((await page.locator('[data-testid="article-body"] .hljs-keyword, [data-testid="article-body"] .hljs').count()) > 0, "Expected syntax-highlighted code block");
    assert.ok((await page.locator('[data-testid="article-body"] blockquote[data-callout]').count()) > 0, "Expected rendered callout");
    checks.push("A4.1: Sign-in, /knowledge boot, local KaTeX math, sanitized Mermaid SVG, callout, and highlighted code");

    // --- 2. Sticky TOC & Wikipedia-style hover link preview (C99.1) ---
    const tocLinks = page.locator('[data-testid="toc-rail"] button.kb-toc-link');
    const tocCount = await tocLinks.count();
    assert.ok(tocCount >= 4, `Expected >= 4 sticky TOC entries, got ${tocCount}`);
    const tocText = await page.locator('[data-testid="toc-rail"]').innerText();
    assert.ok(tocText.includes("Reliability targets") && tocText.includes("Team roster"), `Unexpected TOC text: ${tocText}`);

    // Verify sticky positioning + active heading tracking on scroll, then TOC click scrolls back up.
    await page.evaluate(() => window.scrollTo(0, 1200));
    await page.waitForFunction(() => {
      const title = document.querySelector('[data-testid="article-title"]');
      const active = document.querySelector('[data-testid="toc-rail"] button.kb-toc-link.is-active');
      return title && title.getBoundingClientRect().top < -200 && active && active.textContent.trim() === "Team roster";
    });
    const stickyMetrics = await page.evaluate(() => {
      const rail = document.querySelector('[data-testid="toc-rail"]');
      const title = document.querySelector('[data-testid="article-title"]');
      const active = document.querySelector('[data-testid="toc-rail"] button.kb-toc-link.is-active');
      return {
        railTop: rail ? rail.getBoundingClientRect().top : -1,
        titleTop: title ? title.getBoundingClientRect().top : 0,
        viewportHeight: window.innerHeight,
        activeText: active ? active.textContent.trim() : "",
      };
    });
    assert.ok(
      stickyMetrics.titleTop < -200,
      `Expected article title scrolled above viewport, got top=${stickyMetrics.titleTop}`,
    );
    assert.ok(
      stickyMetrics.railTop >= -1 && stickyMetrics.railTop < stickyMetrics.viewportHeight / 2,
      `Expected sticky TOC rail to remain at top of viewport after scroll, got top=${stickyMetrics.railTop}`,
    );
    assert.equal(stickyMetrics.activeText, "Team roster");

    await tocLinks.filter({ hasText: "Shipping software" }).first().click();
    await page.waitForFunction(() => {
      const target = document.querySelector('[data-testid="article-body"] h2[data-heading-slug="shipping-software"]');
      if (!target) return false;
      const top = target.getBoundingClientRect().top;
      return top >= -20 && top <= 160;
    });

    const existingLink = page.locator('[data-testid="article-body"] [data-wikilink-slug="release-process"][data-wikilink-exists="true"]').first();
    await existingLink.scrollIntoViewIfNeeded();
    await existingLink.hover();
    await page.waitForSelector('[data-testid="hover-preview-card"]');
    const previewCardText = await page.locator('[data-testid="hover-preview-card"]').innerText();
    assert.ok(
      previewCardText.includes("How we tag, test and publish a release."),
      `Expected hover preview summary for Release process, got: ${previewCardText}`,
    );
    await page.mouse.move(10, 10);
    await page.waitForSelector('[data-testid="hover-preview-card"]', { state: "detached" });
    checks.push("A4.2: Sticky TOC positioning/navigation and [[wikilink]] hover preview card");

    // --- 2b. Wiki Health before red-link creation reports [[rollback-plan]], frozen pages, and open notes (C99.3) ---
    await page.click('[data-testid="nav-health"]');
    await page.waitForSelector('[data-testid="wiki-health-view"] .kb-health-grid');
    const preHealthText = await page.locator('[data-testid="wiki-health-view"]').innerText();
    assert.ok(
      preHealthText.includes("[[rollback-plan]]") && preHealthText.includes("Home"),
      `Expected broken link [[rollback-plan]] referenced in Home before creation, got: ${preHealthText}`,
    );
    assert.ok(
      preHealthText.includes("On-call handbook"),
      `Expected frozen page 'On-call handbook' in Wiki Health, got: ${preHealthText}`,
    );
    assert.ok(
      preHealthText.includes("Release process"),
      `Expected open-notes page 'Release process' in Wiki Health, got: ${preHealthText}`,
    );
    assert.equal(await page.locator('[data-testid="wiki-health-view"] [role="alert"]').count(), 0);
    await page.locator('[data-testid="knowledge-workspace"] button', { hasText: "Home" }).first().click();
    await page.locator('[data-testid="article-title"]', { hasText: "Home" }).waitFor();

    // --- 3. Clickable red link opens New Page pre-filled and creates missing page ---
    const redLink = page.locator('[data-testid="article-body"] [data-wikilink-slug="rollback-plan"][data-wikilink-exists="false"]').first();
    await redLink.click();
    await page.waitForSelector('[data-testid="page-editor"]');
    assert.equal(await page.locator('[data-testid="editor-slug-input"]').inputValue(), "rollback-plan");
    assert.equal(await page.locator('[data-testid="editor-title-input"]').inputValue(), "Rollback plan");
    await page.locator('[data-testid="tiptap-editor-content"]').click();
    await page.keyboard.type("Revert the release tag and notify [[on-call-handbook]].");
    await page.waitForTimeout(300);
    await page.click('[data-testid="save-page-btn"]');
    await page.waitForSelector('[data-testid="article-reader"]');
    assert.equal(await page.locator('[data-testid="article-title"]').innerText(), "Rollback plan");
    assert.ok((await page.locator('[data-testid="article-body"]').innerText()).includes("Revert the release tag"));
    checks.push("A4.3: Clickable red link created [[rollback-plan]] cleanly");

    // --- 4. Open Home in Quiet/Notion TipTap editor: C96 stability, C98 real drag/copy/paste, C97 HTML code paste, / menu, [[ autocomplete, C79, C81, Raw Markdown toggle ---
    await page.locator('[data-testid="knowledge-workspace"] button', { hasText: "Home" }).first().click();
    await page.locator('[data-testid="article-title"]', { hasText: "Home" }).waitFor();

    await page.click('[data-testid="edit-page-btn"]');
    await page.waitForSelector('[data-testid="tiptap-editor-content"]');

    // C80: Editor formula previews have KaTeX layout classes and inline formulas never acquire scrollbars.
    assert.ok((await page.locator('[data-testid="editor-math-block"] .katex').count()) > 0);
    assert.ok((await page.locator('[data-testid="editor-math-inline"] .katex').count()) > 0);
    assert.ok((await page.locator('[data-testid="editor-math-block"] .mfrac, [data-testid="editor-math-block"] .frac-line').count()) > 0);
    const editorInlineMathOverflow = await page.evaluate(() =>
      Array.from(document.querySelectorAll('[data-testid="editor-math-inline"]')).map(el => {
        const st = getComputedStyle(el);
        return {
          text: (el.textContent || "").slice(0, 40),
          overflowX: st.overflowX,
          overflowY: st.overflowY,
          scrollWidth: el.scrollWidth,
          clientWidth: el.clientWidth,
          scrollHeight: el.scrollHeight,
          clientHeight: el.clientHeight,
        };
      }),
    );
    assert.ok(editorInlineMathOverflow.length > 0, "Expected inline math preview in editor");
    for (const item of editorInlineMathOverflow) {
      const scrollsX = item.overflowX === "scroll" || (item.overflowX === "auto" && item.scrollWidth > item.clientWidth);
      const scrollsY = item.overflowY === "scroll" || (item.overflowY === "auto" && item.scrollHeight > item.clientHeight);
      assert.ok(
        !scrollsX && !scrollsY && item.scrollWidth <= item.clientWidth,
        `Editor inline KaTeX preview must not scroll (${item.text}: overflowX=${item.overflowX}, overflowY=${item.overflowY}, scrollWidth=${item.scrollWidth}, clientWidth=${item.clientWidth}, scrollHeight=${item.scrollHeight}, clientHeight=${item.clientHeight})`,
      );
    }

    // C82/C96/C100: Table bar is always mounted in visual mode, explains disabled state inline
    // (no native tooltip dependency), and causes ZERO layout shift on mousedown.
    const tableBar = page.locator(".kb-ed-table-bar");
    await tableBar.waitFor({ state: "visible" });
    const addRowBtn = tableBar.locator("button", { hasText: "+ Row" });
    const delRowBtn = tableBar.locator("button", { hasText: "- Row" });
    const tableHint = tableBar.locator('[data-testid="table-bar-hint"]');
    assert.equal(await addRowBtn.isDisabled(), true, "Expected '+ Row' disabled outside table");
    assert.equal(await delRowBtn.isDisabled(), true, "Expected '- Row' disabled outside table");
    assert.equal(await addRowBtn.getAttribute("title"), null, "Disabled table buttons should not rely on native title tooltips");
    assert.equal((await tableHint.innerText()).trim(), "Place the cursor in a table");

    const annCell = page.locator('[data-testid="tiptap-editor-content"] td', { hasText: "Ann Smith" }).first();
    await annCell.scrollIntoViewIfNeeded();
    const beforeBox = await annCell.boundingBox();
    assert.ok(beforeBox, "Expected Ann Smith cell bounding box");
    await page.mouse.move(beforeBox.x + 12, beforeBox.y + beforeBox.height / 2);
    await page.mouse.down();
    await page.waitForTimeout(100);
    const duringBox = await annCell.boundingBox();
    assert.ok(duringBox, "Expected Ann Smith cell bounding box while mouse is down");
    assert.ok(
      Math.abs(duringBox.y - beforeBox.y) < 0.5,
      `C96 regression: table cell moved on mousedown from y=${beforeBox.y} to y=${duringBox.y}`,
    );
    await page.mouse.up();

    // Verify table header disables '- Row' with inline hint, body row enables it, and block inserts stay disabled in cells.
    await page.locator('[data-testid="tiptap-editor-content"] th').first().click();
    await page.waitForTimeout(60);
    assert.equal(await addRowBtn.isDisabled(), false, "Expected '+ Row' enabled in table header");
    assert.equal(await delRowBtn.isDisabled(), true, "Expected '- Row' disabled in table header");
    assert.equal((await tableHint.innerText()).trim(), "Header row cannot be removed");
    await annCell.click();
    await page.waitForTimeout(60);
    assert.equal(await delRowBtn.isDisabled(), false, "Expected '- Row' enabled in table body row");
    const calloutBtn = page.locator('[role="toolbar"][aria-label="Markdown formatting"] button', { hasText: "Callout" });
    const blockHint = page.locator('[data-testid="block-insert-hint"]');
    assert.equal(await calloutBtn.isDisabled(), true, "Expected Callout button disabled inside a table cell");
    assert.equal(await calloutBtn.getAttribute("aria-describedby"), "kb-block-insert-hint");
    assert.equal(await calloutBtn.getAttribute("title"), "Insert callout");
    assert.equal(await blockHint.isVisible(), true, "Expected inline block-insert hint visible inside table cell");
    assert.equal((await blockHint.innerText()).trim(), "Block formatting cannot be placed inside a table cell.");

    // Move cursor outside the table, then drag over the word "Smith" in the table cell -> must select exactly "Smith".
    await placeCaretInText(page, "API latency", 0);
    await page.waitForTimeout(80);
    assert.equal(await addRowBtn.isDisabled(), true, "Expected table controls disabled after leaving table");
    assert.equal(await blockHint.isVisible(), false, "Expected inline block-insert hint hidden outside table cell");
    await annCell.scrollIntoViewIfNeeded();
    const smithRect = await getSubstringRectInEditor(page, "Ann Smith", "Smith");
    await page.mouse.move(smithRect.x + 1, smithRect.y + smithRect.height / 2);
    await page.mouse.down();
    await page.mouse.move(smithRect.x + smithRect.width - 1, smithRect.y + smithRect.height / 2, { steps: 6 });
    await page.mouse.up();
    await page.waitForTimeout(60);
    const draggedWord = await page.evaluate(() => window.getSelection()?.toString().trim() || "");
    assert.equal(draggedWord, "Smith", `C96 regression: expected drag to select "Smith", got "${draggedWord}"`);

    // C98.2: Real mouse drag across two cells (Ann Smith -> Lead engineer), Ctrl+C, click Bob Jones, Ctrl+V.
    const roleCell = page.locator('[data-testid="tiptap-editor-content"] td', { hasText: "Lead engineer" }).first();
    const bobCell = page.locator('[data-testid="tiptap-editor-content"] td', { hasText: "Bob Jones" }).first();
    const annBox = await annCell.boundingBox();
    const roleBox = await roleCell.boundingBox();
    await page.mouse.move(annBox.x + 10, annBox.y + annBox.height / 2);
    await page.mouse.down();
    await page.mouse.move(roleBox.x + roleBox.width - 10, roleBox.y + roleBox.height / 2, { steps: 8 });
    await page.mouse.up();
    await page.waitForTimeout(60);
    await page.keyboard.press("Control+c");
    await page.waitForTimeout(60);
    await bobCell.click();
    await page.waitForTimeout(60);
    await page.keyboard.press("Control+v");
    await page.waitForTimeout(120);
    const tableRowsAfterCopyPaste = await page.evaluate(() =>
      Array.from(document.querySelectorAll('[data-testid="tiptap-editor-content"] tbody tr, [data-testid="tiptap-editor-content"] table tr')).map(tr =>
        Array.from(tr.querySelectorAll("th, td")).map(c => c.innerText.trim()),
      ),
    );
    assert.deepEqual(
      tableRowsAfterCopyPaste,
      [
        ["Name", "Role"],
        ["Ann Smith", "Lead engineer"],
        ["Ann Smith", "Lead engineer"],
      ],
      `Expected real Ctrl+C / Ctrl+V cell paste to overwrite Bob's row, got ${JSON.stringify(tableRowsAfterCopyPaste)}`,
    );
    assert.equal(await page.locator('[data-testid="fidelity-notice-banner"]').count(), 0);
    checks.push("C80/C82/C96/C98: Zero mouse-down layout shift, accurate drag selection, and real drag+Ctrl+C/Ctrl+V cell paste");

    // C97: Pasted HTML inline code preserves underscores and backticks verbatim.
    await placeCaretInText(page, "API latency", "API latency".length);
    await page.keyboard.press("End");
    await page.keyboard.press("Enter");
    await page.evaluate(() => {
      const target = document.querySelector('[data-testid="tiptap-editor-content"]');
      const dt = new DataTransfer();
      dt.setData(
        "text/html",
        "<p>Python calls <code>__init__</code> when <code>__name__ == '__main__'</code>; shell: <code>echo `date`</code>.</p>",
      );
      target.dispatchEvent(new ClipboardEvent("paste", { clipboardData: dt, bubbles: true, cancelable: true }));
    });
    await page.waitForTimeout(100);
    assert.equal(await page.locator('[data-testid="fidelity-notice-banner"]').count(), 0);

    // A4: `/` slash insert menu and `[[` wikilink autocomplete.
    await page.keyboard.press("Enter");
    await page.keyboard.type("/callout");
    await page.waitForSelector('[data-testid="slash-menu"]');
    await page.keyboard.press("Enter");
    await page.waitForTimeout(80);
    assert.ok((await page.locator('[data-testid="editor-callout"]').count()) >= 2, "Expected /callout slash insert to create a callout");

    await page.keyboard.type("Slash callout note with ");
    await page.keyboard.type("[[ci-pip");
    await page.waitForSelector('[data-testid="wikilink-menu"]');
    await page.locator('[data-testid="wikilink-menu"] button', { hasText: "CI pipeline" }).first().click();
    await page.waitForTimeout(80);

    // C79: Caret stability mid-string in Mermaid source field.
    const mermaidEditBtn = page.locator('[data-testid="editor-mermaid-block"] button', { hasText: "Edit source" }).first();
    await mermaidEditBtn.scrollIntoViewIfNeeded();
    await mermaidEditBtn.click();
    const mermaidArea = page.locator('textarea[aria-label="Mermaid diagram source"]').first();
    await mermaidArea.click();
    await mermaidArea.evaluate(el => el.setSelectionRange(8, 8));
    await page.keyboard.press("Backspace");
    await page.waitForTimeout(80);
    await page.keyboard.press("Backspace");
    await page.waitForTimeout(80);
    await page.keyboard.type("LR", { delay: 80 });
    assert.ok((await mermaidArea.inputValue()).startsWith("graph LR\n"), "Mermaid caret jumped during mid-string edit");

    // C81: Refused edit marks draft dirty (Cancel prompts) and recovers via Undo button.
    await selectSubstringInEditor(page, "Slash callout note with ", "w");
    await page.keyboard.press("Control+b");
    await page.waitForTimeout(320);
    // Bold on a letter inside a word works; bold on a trailing punctuation mark in the footnote triggers refusal cleanly.
    await page.keyboard.press("Control+z");
    await selectSubstringInEditor(page, "offline HTML.", ".");
    await page.keyboard.press("Control+b");
    await page.waitForSelector('[data-testid="codec-error-banner"]');
    let confirmPrompted = false;
    page.once("dialog", async dialog => {
      confirmPrompted = true;
      await dialog.dismiss();
    });
    await page.locator('[data-testid="page-editor"] button', { hasText: "Cancel" }).click();
    await page.waitForTimeout(80);
    assert.equal(confirmPrompted, true, "Cancel closed refused visual edit without asking");
    await page.click('[data-testid="codec-error-undo-btn"]');
    await page.waitForSelector('[data-testid="codec-error-banner"]', { state: "detached" });

    // A4: Raw Markdown source toggle round-trip and save.
    await page.click('[data-testid="toggle-raw-markdown"]');
    await page.waitForSelector('[data-testid="raw-markdown-textarea"]');
    const rawMd = await page.locator('[data-testid="raw-markdown-textarea"]').inputValue();
    assert.ok(
      rawMd.includes("Python calls `__init__` when `__name__ == '__main__'`; shell: `` echo `date` ``."),
      `C97 regression in Raw Markdown:\n${rawMd}`,
    );
    assert.ok(rawMd.includes("[[ci-pipeline]]"), `Expected [[ci-pipeline]] from autocomplete in Raw Markdown:\n${rawMd}`);
    assert.ok(rawMd.includes("graph LR"), "Expected edited Mermaid source in Raw Markdown");

    await page.click('[data-testid="toggle-raw-markdown"]');
    await page.waitForSelector('[data-testid="tiptap-editor-content"]');
    await page.click('[data-testid="save-page-btn"]');
    await page.waitForSelector('[data-testid="article-reader"]');
    assert.ok((await page.locator('[data-testid="article-body"]').innerText()).includes("__init__"));
    checks.push("A4.4/C79/C81/C97: TipTap / menu, [[ autocomplete, HTML code paste, caret stability, Undo recovery, Raw Markdown toggle, and save");

    // --- 5. Cmd/Ctrl+K command palette, Visual Revision Diff (F5), Edit->Create reset (F4), and archived historical Restore guard (F2) ---
    await page.keyboard.press("Control+k");
    await page.waitForSelector('[data-testid="command-palette"]');
    await page.locator('[data-testid="palette-input"]').fill("Release process");
    await page.locator('[data-testid="command-palette"] button[role="option"]', { hasText: "Release process" }).first().waitFor();
    await page.keyboard.press("Enter");
    await page.locator('[data-testid="article-title"]', { hasText: "Release process" }).waitFor();

    await page.click('[data-testid="history-btn"]');
    await page.waitForSelector('[data-testid="revision-diff-view"]');
    await page.waitForSelector('[data-testid="visual-diff"]');
    assert.ok((await page.locator('[data-testid="visual-diff"] .kb-diff-add').count()) > 0, "Expected added lines in visual revision diff");
    assert.ok((await page.locator('[data-testid="visual-diff"] .kb-diff-del').count()) > 0, "Expected removed lines in visual revision diff");

    // F5: Read historical r1, then reopen History & Diff -> must diff r1 against current r4, not against r1 itself.
    await page.locator('[data-testid="revision-diff-view"] button', { hasText: "Read r1" }).click();
    await page.locator('[data-testid="article-reader"]', { hasText: "Viewing historical revision r1" }).waitFor();
    await page.click('[data-testid="history-btn"]');
    await page.waitForSelector('[data-testid="revision-diff-view"]');
    await page.waitForSelector('[data-testid="visual-diff"] .kb-diff-add');
    assert.ok((await page.locator('[data-testid="visual-diff"] .kb-diff-add').count()) > 0, "F5 regression: historical History & Diff lost added lines vs current r4");
    await page.locator('[data-testid="revision-diff-view"] button', { hasText: "Back to article" }).click();
    await page.locator('[data-testid="edit-page-btn"]').waitFor();

    // F6 / C111: Entering Edit on Release process must not re-fetch the page (subMode excluded from readPage effect).
    let releaseReadOnEdit = 0;
    const onReleaseRead = req => {
      if (
        req.method() === "GET" &&
        req.url().includes("/api/web-chat/knowledge/pages/team/release-process?")
      ) {
        releaseReadOnEdit += 1;
      }
    };
    page.on("request", onReleaseRead);
    await page.click('[data-testid="edit-page-btn"]');
    await page.waitForSelector('[data-testid="editor-title-input"]');
    await page.waitForTimeout(150);
    page.off("request", onReleaseRead);
    assert.equal(
      releaseReadOnEdit,
      0,
      `F6 regression: opening Edit triggered ${releaseReadOnEdit} extra readPage request(s)`,
    );

    // F4: Switching directly from Edit mode on Release process to New page mounts a clean empty editor.
    assert.equal(await page.locator('[data-testid="editor-title-input"]').inputValue(), "Release process");
    await page.click('[data-testid="new-page-btn"]');
    await page.waitForSelector('[data-testid="editor-slug-input"]');
    assert.equal(await page.locator('[data-testid="editor-title-input"]').inputValue(), "", "F4 regression: previous title leaked into New page editor");
    assert.equal(
      (await page.locator('[data-testid="tiptap-editor-content"]').innerText()).trim(),
      "",
      "F4 regression: previous page body leaked into New page editor",
    );
    await page.locator('[data-testid="page-editor"] button', { hasText: "Cancel" }).click();
    await page.waitForSelector('[data-testid="article-reader"]');

    // F6 / C111: Delayed editor save and archive completions stay guarded when navigating away,
    // while re-clicking the same active page during archive still applies the archived result.
    await page.locator('[data-testid="knowledge-workspace"] button', { hasText: "Rollback plan" }).first().click();
    await page.locator('[data-testid="article-title"]', { hasText: "Rollback plan" }).waitFor();

    // (a) Delayed save while navigating away to Home must not yank the user back to Rollback plan.
    const rollbackSaveUrl = "**/api/web-chat/knowledge/pages/team/rollback-plan/save";
    await page.route(rollbackSaveUrl, async route => {
      await new Promise(r => setTimeout(r, 350));
      await route.continue();
    });
    await page.click('[data-testid="edit-page-btn"]');
    await page.waitForSelector('[data-testid="tiptap-editor-content"]');
    await page.locator('[data-testid="tiptap-editor-content"]').click();
    await page.keyboard.type(" Verify checkpoints.");
    const delayedSaveResp = page.waitForResponse(r => r.url().includes("/pages/team/rollback-plan/save"));
    await page.click('[data-testid="save-page-btn"]');
    page.once("dialog", async dialog => {
      await dialog.accept();
    });
    await page.locator('[data-testid="knowledge-workspace"] button', { hasText: "Home" }).first().click();
    await page.locator('[data-testid="article-title"]', { hasText: "Home" }).waitFor();
    await delayedSaveResp;
    await page.waitForTimeout(150);
    await page.unroute(rollbackSaveUrl);
    assert.equal(
      await page.locator('[data-testid="article-title"]').innerText(),
      "Home",
      "C111 regression: late editor save yanked reader away from Home",
    );
    assert.ok(page.url().includes("page=home"), `Expected URL to remain on Home, got ${page.url()}`);

    // (b) Delayed archive while navigating away to Home must leave Home untouched.
    await page.locator('[data-testid="knowledge-workspace"] button', { hasText: "Rollback plan" }).first().click();
    await page.locator('[data-testid="article-title"]', { hasText: "Rollback plan" }).waitFor();
    const rollbackArchiveUrl = "**/api/web-chat/knowledge/pages/team/rollback-plan/archive";
    await page.route(rollbackArchiveUrl, async route => {
      await new Promise(r => setTimeout(r, 350));
      await route.continue();
    });
    await page.click('[data-testid="archive-page-btn"]');
    const delayedArchiveAwayResp = page.waitForResponse(r => r.url().includes("/pages/team/rollback-plan/archive"));
    await page.click('[data-testid="archive-page-btn"]');
    await page.locator('[data-testid="knowledge-workspace"] button', { hasText: "Home" }).first().click();
    await page.locator('[data-testid="article-title"]', { hasText: "Home" }).waitFor();
    await delayedArchiveAwayResp;
    await page.waitForTimeout(150);
    await page.unroute(rollbackArchiveUrl);
    assert.equal(
      await page.locator('[data-testid="article-title"]').innerText(),
      "Home",
      "F6 regression: late archive overwrote Home",
    );
    assert.ok(page.url().includes("page=home"), `Expected URL to remain on Home after late archive, got ${page.url()}`);
    assert.equal(
      await page.locator('[data-testid="article-reader"]').innerText().then(t => t.includes("This page is archived.")),
      false,
      "F6 regression: Home rendered archived banner from Rollback plan",
    );

    // Restore Rollback plan so Wiki Health sees [[rollback-plan]] resolved, and verify C111(2):
    // clicking the same open page in the sidebar during a delayed archive still shows the archived result.
    await page.goto(`${preview.baseUrl}/knowledge?space=team&page=rollback-plan`, { waitUntil: "load" });
    await page.waitForSelector('[data-testid="restore-page-btn"]');
    await page.click('[data-testid="restore-page-btn"]');
    await page.waitForSelector('[data-testid="edit-page-btn"]');

    await page.route(rollbackArchiveUrl, async route => {
      await new Promise(r => setTimeout(r, 350));
      await route.continue();
    });
    await page.click('[data-testid="archive-page-btn"]');
    const delayedArchiveSameResp = page.waitForResponse(r => r.url().includes("/pages/team/rollback-plan/archive"));
    await page.click('[data-testid="archive-page-btn"]');
    await page.locator('[data-testid="knowledge-workspace"] button', { hasText: "Rollback plan" }).first().click();
    await delayedArchiveSameResp;
    await page.waitForSelector('[data-testid="restore-page-btn"]');
    await page.unroute(rollbackArchiveUrl);
    await page.click('[data-testid="restore-page-btn"]');
    await page.waitForSelector('[data-testid="edit-page-btn"]');

    // F2: Archived page shows Restore on current revision, and hides Restore on historical revision r1.
    await page.goto(`${preview.baseUrl}/knowledge?space=team&page=retired-runbook`, { waitUntil: "load" });
    await page.waitForSelector('[data-testid="article-reader"]');
    assert.equal(await page.locator('[data-testid="restore-page-btn"]').count(), 1, "Expected Restore button on current revision of archived page");
    await page.goto(`${preview.baseUrl}/knowledge?space=team&page=retired-runbook&revision=1`, { waitUntil: "load" });
    await page.waitForSelector('[data-testid="article-reader"]');
    assert.ok(
      (await page.locator('[data-testid="article-reader"]').innerText()).includes("Viewing historical revision r1"),
      "Expected historical banner on archived r1",
    );
    assert.equal(await page.locator('[data-testid="restore-page-btn"]').count(), 0, "F2 regression: Restore button must be hidden on historical view of archived page");

    checks.push("A4.5/F2/F4/F5/F6: Ctrl+K switcher, visual revision diff, clean Edit->Create reset, Edit/save/archive race guards, and archived historical Restore guard");

    // --- 6. Phase 2 Reading preferences, shortcuts, Page designs (Light & Dark), and reader overrides (A1, A2, A6) ---
    await page.locator('[data-testid="knowledge-workspace"] button', { hasText: "Home" }).first().click();
    await page.locator('[data-testid="article-title"]', { hasText: "Home" }).waitFor();

    // Default reading preferences: Wide width, Light mode, Sidebar open.
    assert.equal(await page.evaluate(() => document.documentElement.getAttribute("data-width")), "wide");
    assert.equal(await page.evaluate(() => document.documentElement.getAttribute("data-color-mode")), "light");
    assert.equal(await page.evaluate(() => document.documentElement.getAttribute("data-sidebar")), "on");

    // F13: Per-heading 'Ask' button is a sibling inside .kb-section-heading-row (never a child of <h2>),
    // stays hidden at rest (opacity 0), reveals on heading hover and keyboard focus.
    const headingButtonChildCount = await page.evaluate(
      () => document.querySelectorAll('[data-testid="article-body"] h2 button').length,
    );
    assert.equal(headingButtonChildCount, 0, "F13 regression: Ask button must not be a child of <h2>");
    await page.mouse.move(10, 10);
    const headingAskBtn = page.locator('[data-testid="section-ask-btn-shipping-software"]');
    await headingAskBtn.waitFor({ state: "attached" });
    await page.waitForFunction(() => {
      const btn = document.querySelector('[data-testid="section-ask-btn-shipping-software"]');
      return btn && parseFloat(getComputedStyle(btn).opacity) === 0;
    });
    await saveShot(page, "01-wide-default.png");

    await page.locator('[data-testid="article-body"] h2[data-heading-slug="shipping-software"]').hover();
    await page.waitForFunction(() => {
      const btn = document.querySelector('[data-testid="section-ask-btn-shipping-software"]');
      return btn && parseFloat(getComputedStyle(btn).opacity) >= 0.95;
    });
    await page.mouse.move(10, 10);
    await page.waitForFunction(() => {
      const btn = document.querySelector('[data-testid="section-ask-btn-shipping-software"]');
      return btn && parseFloat(getComputedStyle(btn).opacity) === 0;
    });
    await headingAskBtn.focus();
    await page.waitForFunction(() => {
      const btn = document.querySelector('[data-testid="section-ask-btn-shipping-software"]');
      return btn && document.activeElement === btn && parseFloat(getComputedStyle(btn).opacity) >= 0.95;
    });
    await headingAskBtn.evaluate(el => el.blur());

    // Keyboard shortcuts: W cycles Wide -> Full, [ hides sidebar, and typing in an input does NOT trigger shortcuts.
    await page.keyboard.press("w");
    assert.equal(await page.evaluate(() => document.documentElement.getAttribute("data-width")), "full");
    await page.keyboard.press("[");
    assert.equal(await page.evaluate(() => document.documentElement.getAttribute("data-sidebar")), "off");
    await saveShot(page, "02-full-width-no-sidebar.png");
    await page.keyboard.press("[");
    assert.equal(await page.evaluate(() => document.documentElement.getAttribute("data-sidebar")), "on");

    const searchInput = page.locator('.kb-sidebar input[type="search"], .kb-sidebar input[placeholder*="Filter"]').first();
    if ((await searchInput.count()) > 0) {
      await searchInput.focus();
      await page.keyboard.type("w[");
      assert.equal(await page.evaluate(() => document.documentElement.getAttribute("data-width")), "full");
      assert.equal(await page.evaluate(() => document.documentElement.getAttribute("data-sidebar")), "on");
      await searchInput.fill("");
      await searchInput.blur();
    }

    // Reading preferences popover: width back to Wide, Dark mode (re-renders Mermaid), High contrast, back to Light.
    await page.click('[data-testid="prefs-trigger-btn"]');
    await page.waitForSelector('[data-testid="prefs-popover"]');
    await page.click('[data-testid="pref-width-wide"]');
    assert.equal(await page.evaluate(() => document.documentElement.getAttribute("data-width")), "wide");
    await page.click('[data-testid="pref-mode-dark"]');
    await page.waitForFunction(() => {
      const pathEl = document.querySelector(
        '[data-testid="article-body"] svg path.flowchart-link, [data-testid="article-body"] svg .edgePath path',
      );
      return (
        document.documentElement.getAttribute("data-color-mode") === "dark" &&
        Boolean(pathEl && getComputedStyle(pathEl).stroke && getComputedStyle(pathEl).stroke !== "rgb(0, 0, 0)")
      );
    });
    await page.click('[data-testid="pref-toggle-high-contrast"]');
    assert.equal(await page.evaluate(() => document.documentElement.getAttribute("data-vl-contrast")), "high");
    await page.click('[data-testid="pref-toggle-high-contrast"]');
    assert.equal(await page.evaluate(() => document.documentElement.getAttribute("data-vl-contrast")), "normal");
    await page.click('[data-testid="pref-mode-light"]');
    assert.equal(await page.evaluate(() => document.documentElement.getAttribute("data-color-mode")), "light");
    await page.keyboard.press("Escape");
    await page.waitForSelector('[data-testid="prefs-popover"]', { state: "detached" });

    // Design panel: F10 focus moves into panel on open and restores on close; switch styles in Light and Dark.
    await page.locator('[data-testid="design-panel-btn"]').focus();
    await page.keyboard.press("Enter");
    await page.waitForSelector('[data-testid="design-panel"]');
    assert.equal(
      await page.evaluate(() => document.activeElement?.getAttribute("data-testid")),
      "design-panel-close",
      "F10 regression: opening DesignPanel must move focus into the dialog",
    );
    await page.click('[data-testid="design-style-editorial"]');
    assert.equal(await page.locator('[data-testid="article-canvas"]').getAttribute("data-vl-style"), "editorial");
    assert.ok(
      (await page.locator('[data-testid="design-yaml-preview"]').innerText()).includes("style: editorial"),
      "Expected Design panel YAML preview to reflect Editorial style",
    );

    await page.click('[data-testid="design-style-blueprint"]');
    assert.equal(await page.locator('[data-testid="article-canvas"]').getAttribute("data-vl-style"), "blueprint");
    await page.waitForSelector('[data-testid="article-cover"] svg');
    const lightBlueprintBg = await page.evaluate(() =>
      getComputedStyle(document.querySelector('[data-testid="article-canvas"]')).backgroundColor,
    );
    await saveShot(page, "03-design-panel-light.png");

    await page.click('[data-testid="design-mode-dark"]');
    await page.waitForFunction(() => document.documentElement.getAttribute("data-color-mode") === "dark");
    const darkBlueprintBg = await page.evaluate(() =>
      getComputedStyle(document.querySelector('[data-testid="article-canvas"]')).backgroundColor,
    );
    assert.notEqual(
      darkBlueprintBg,
      lightBlueprintBg,
      `Expected Blueprint dark navy background to differ from light whiteprint (${lightBlueprintBg})`,
    );
    await saveShot(page, "04-design-panel-dark.png");

    await page.click('[data-testid="design-mode-light"]');
    await page.waitForFunction(() => document.documentElement.getAttribute("data-color-mode") === "light");
    await page.click('[data-testid="design-save-btn"]');
    await page.waitForFunction(() => {
      const btn = document.querySelector('[data-testid="design-save-btn"]');
      return btn && btn.disabled === true && btn.textContent.trim() === "Save design";
    });
    await page.click('[data-testid="design-panel-close"]');
    await page.waitForSelector('[data-testid="design-panel"]', { state: "detached" });
    await page.waitForFunction(
      () => document.activeElement?.getAttribute("data-testid") === "design-panel-btn",
    );

    assert.equal(await page.locator('[data-testid="article-canvas"]').getAttribute("data-vl-style"), "blueprint");
    const bodyAfterDesignSave = await page.locator('[data-testid="article-body"]').innerText();
    assert.ok(
      !bodyAfterDesignSave.includes("style: blueprint") && !bodyAfterDesignSave.includes("design:"),
      `Front-matter design block leaked into rendered article body: ${bodyAfterDesignSave}`,
    );

    // Turning Page designs off in Reading preferences overrides the saved Blueprint design.
    await page.click('[data-testid="prefs-trigger-btn"]');
    await page.waitForSelector('[data-testid="prefs-popover"]');
    await page.click('[data-testid="pref-toggle-designs"]');
    assert.equal(await page.locator('[data-testid="article-canvas"]').getAttribute("data-vl-style"), null);
    assert.equal(await page.locator('[data-testid="article-cover"]').count(), 0);
    await page.click('[data-testid="pref-toggle-designs"]');
    assert.equal(await page.locator('[data-testid="article-canvas"]').getAttribute("data-vl-style"), "blueprint");
    await page.keyboard.press("Escape");
    await page.waitForSelector('[data-testid="prefs-popover"]', { state: "detached" });
    checks.push("A6.1: Reading preferences (Wide default, Full + hidden sidebar shortcuts, Dark Mermaid, High contrast) and Design panel (Light/Dark Blueprint save + designs-off override)");

    // --- 6a. Usability: "/" search with a way out of an empty result, "?" shortcut list, Cmd/Ctrl+S in the
    // editor, sticky editor action bar, and the narrow-screen navigation drawer (layout only a browser shows) ---
    await page.keyboard.press("/");
    await page.waitForFunction(() => document.activeElement?.getAttribute("data-testid") === "sidebar-search");
    await page.keyboard.type("no-such-page-zz");
    await page.waitForSelector('[data-testid="sidebar-empty-action"]');
    assert.match(
      await page.locator('[data-testid="sidebar-empty"]').innerText(),
      /No current Team pages match “no-such-page-zz”\./,
    );
    assert.equal(await page.locator(".kb-sidebar .kb-dir-pager").count(), 0, "An empty list shows no 0-0 pager");
    await page.keyboard.press("Escape");
    await page.waitForFunction(() => document.querySelector('[data-testid="sidebar-search"]').value === "");
    await page.waitForSelector(".kb-sidebar .kb-dir-item");
    assert.match(await page.locator('[data-testid="sidebar-count"]').innerText(), /^\d+ pages?$/);
    await page.locator('[data-testid="sidebar-search"]').blur();

    await page.keyboard.press("?");
    await page.waitForSelector('[data-testid="shortcuts-dialog"]');
    assert.ok((await page.locator('[data-testid="shortcuts-dialog"] .kb-shortcuts-row').count()) >= 8);
    await page.keyboard.press("Escape");
    await page.waitForSelector('[data-testid="shortcuts-dialog"]', { state: "detached" });

    // New page: Title has the cursor; Ctrl+S is taken by the editor (no browser save dialog) and, with no
    // title, shows the reason inline; the action bar stays at the top of the window while the page scrolls.
    await page.click('[data-testid="new-page-btn"]');
    await page.waitForSelector('[data-testid="page-editor"]');
    await page.waitForFunction(() => document.activeElement?.getAttribute("data-testid") === "editor-title-input");
    await page.keyboard.press("Control+s");
    await page.waitForSelector('[data-testid="editor-alert"]');
    assert.match(await page.locator('[data-testid="editor-alert"]').innerText(), /has no title/);
    assert.equal(await page.locator('[data-testid="editor-title-input"]').getAttribute("aria-invalid"), "true");
    const stickyBar = await page.evaluate(() => {
      const spacer = document.createElement("div");
      spacer.style.height = "2400px";
      spacer.setAttribute("data-probe-spacer", "true");
      document.querySelector('[data-testid="page-editor"]').appendChild(spacer);
      window.scrollTo(0, 900);
      const bar = document.querySelector(".kb-editor-actions-bar");
      const out = { top: bar.getBoundingClientRect().top, scrollY: window.scrollY };
      spacer.remove();
      window.scrollTo(0, 0);
      return out;
    });
    assert.ok(stickyBar.scrollY > 0, "Expected the editor page to scroll for the sticky check");
    assert.ok(
      Math.abs(stickyBar.top) <= 1,
      `Editor action bar must stay at the top while scrolling, got top=${stickyBar.top}`,
    );
    await page.locator('[data-testid="page-editor"] button', { hasText: "Cancel" }).click();
    await page.locator('[data-testid="article-title"]', { hasText: "Home" }).waitFor();

    // Narrow screen: the article is first, the sidebar is a drawer behind Menu, and Escape closes it.
    await page.setViewportSize({ width: 390, height: 780 });
    await page.waitForFunction(
      () => document.querySelector('[data-testid="toggle-sidebar-btn"]')?.textContent === "Menu",
    );
    const narrowClosed = await page.evaluate(() => ({
      sidebarDisplay: getComputedStyle(document.querySelector(".kb-sidebar")).display,
      titleTop: document.querySelector('[data-testid="article-title"]').getBoundingClientRect().top,
      topbarPosition: getComputedStyle(document.querySelector(".kb-topbar")).position,
      helpDisplay: getComputedStyle(document.querySelector('[data-testid="shortcuts-help-btn"]')).display,
      sidebarPref: document.documentElement.getAttribute("data-sidebar"),
    }));
    assert.equal(narrowClosed.sidebarPref, "on");
    assert.equal(narrowClosed.sidebarDisplay, "none", "Narrow screens hide the sidebar until Menu opens it");
    assert.ok(
      narrowClosed.titleTop < 780,
      `The article title must be on the first screen at 390px, got top=${narrowClosed.titleTop}`,
    );
    assert.equal(narrowClosed.topbarPosition, "sticky");
    assert.equal(narrowClosed.helpDisplay, "none", "Keyboard-only hints are hidden on narrow screens");
    await page.click('[data-testid="toggle-sidebar-btn"]');
    await page.waitForSelector('[data-testid="nav-drawer-backdrop"]');
    const drawer = await page.evaluate(() => {
      const el = document.querySelector(".kb-sidebar");
      const rect = el.getBoundingClientRect();
      const style = getComputedStyle(el);
      const backdrop = getComputedStyle(document.querySelector('[data-testid="nav-drawer-backdrop"]'));
      return {
        display: style.display,
        position: style.position,
        left: rect.left,
        width: rect.width,
        height: rect.height,
        aboveBackdrop: Number(style.zIndex) > Number(backdrop.zIndex),
        closeVisible:
          getComputedStyle(document.querySelector('[data-testid="nav-drawer-close-btn"]')).display !== "none",
      };
    });
    assert.equal(drawer.display, "flex");
    assert.equal(drawer.position, "fixed");
    assert.equal(drawer.left, 0);
    assert.ok(drawer.width <= 390 * 0.88 + 1 && drawer.width >= 280, `Unexpected drawer width ${drawer.width}`);
    assert.ok(Math.abs(drawer.height - 780) <= 1, `Drawer must fill the screen height, got ${drawer.height}`);
    assert.equal(drawer.aboveBackdrop, true);
    assert.equal(drawer.closeVisible, true);
    await saveShot(page, "04b-narrow-navigation-drawer.png");
    await page.keyboard.press("Escape");
    await page.waitForSelector('[data-testid="nav-drawer-backdrop"]', { state: "detached" });
    await page.waitForFunction(
      () => document.activeElement?.getAttribute("data-testid") === "toggle-sidebar-btn",
    );
    await page.setViewportSize({ width: 1400, height: 920 });
    // The stylesheet reacts to the width at once; the button label follows on the app's next render.
    await page.waitForFunction(() => getComputedStyle(document.querySelector(".kb-sidebar")).display !== "none");
    await page.waitForFunction(
      () => document.querySelector('[data-testid="toggle-sidebar-btn"]')?.textContent === "Hide sidebar",
    );
    checks.push("U1: / search with Clear path, ? shortcut list, Ctrl+S and sticky action bar in the editor, and the narrow-screen navigation drawer");

    // --- 6b. Phase 2 Ask window: selection chip, What's sent preview, drag/dock/minimize, sent knowledge_view, SSE reply + citation chip + proposal card + page divider (A6) ---
    await page.evaluate(() => {
      const sec = document.querySelector('[data-testid="article-body"] section[data-kb-section="reliability-targets"]');
      if (sec) sec.scrollIntoView({ block: "start" });
      window.dispatchEvent(new Event("scroll"));
    });
    await selectSubstringInArticle(page, "API latency stays within");
    await page.waitForSelector('[data-testid="selection-ask-bar"]');
    await page.click('[data-testid="selection-ask-btn"]');
    await page.waitForSelector('[data-testid="ask-window"]');

    assert.ok((await page.locator('[data-testid="ask-chip-page"]').innerText()).includes("Home"));
    assert.ok((await page.locator('[data-testid="ask-chip-section"]').innerText()).includes("Reliability targets"));

    // A3, A4, C09: Verify quick prompts (no Make a checklist), Send shortcut badge/attrs, and single-line idle placeholder.
    assert.equal(
      await page.locator('[data-testid="ask-quick-checklist"]').count(),
      0,
      "A3: Make a checklist quick prompt must be removed",
    );
    const quickButtonLabels = await page.locator('[data-testid="ask-quick-actions"] button').allInnerTexts();
    assert.deepEqual(quickButtonLabels.map(s => s.trim()), [
      "Explain this",
      "Summarize",
      "Find sources",
      "Suggest an edit",
    ]);
    const initialComposerMetrics = await page.evaluate(() => {
      const input = document.querySelector('[data-testid="ask-input"]');
      const sendBtn = document.querySelector('[data-testid="ask-send-btn"]');
      const kbd = sendBtn?.querySelector("kbd.kb-ask-send-shortcut");
      const isApple = /Mac|iPhone|iPad|iPod/.test(navigator.platform || "");
      return {
        isApple,
        placeholder: input?.getAttribute("placeholder") || "",
        scrollHeight: input ? input.scrollHeight : 0,
        clientHeight: input ? input.clientHeight : 0,
        sendDisabled: Boolean(sendBtn?.disabled),
        badge: kbd?.textContent || "",
        title: sendBtn?.getAttribute("title") || "",
        ariaLabel: sendBtn?.getAttribute("aria-label") || "",
        ariaKeyshortcuts: sendBtn?.getAttribute("aria-keyshortcuts") || "",
      };
    });
    assert.equal(initialComposerMetrics.sendDisabled, true);
    assert.equal(initialComposerMetrics.badge, initialComposerMetrics.isApple ? "⌘↵" : "Ctrl+↵");
    assert.equal(
      initialComposerMetrics.title,
      initialComposerMetrics.isApple ? "Send (Cmd+Enter)" : "Send (Ctrl+Enter)",
    );
    assert.equal(
      initialComposerMetrics.ariaLabel,
      initialComposerMetrics.isApple ? "Send question (Cmd+Enter)" : "Send question (Ctrl+Enter)",
    );
    assert.equal(
      initialComposerMetrics.ariaKeyshortcuts,
      initialComposerMetrics.isApple ? "Meta+Enter" : "Control+Enter",
    );
    assert.equal(initialComposerMetrics.placeholder, "Ask about what you're reading…");
    assert.ok(
      initialComposerMetrics.scrollHeight <= initialComposerMetrics.clientHeight,
      `C09: Idle placeholder must fit on one line at default Ask width (scrollHeight=${initialComposerMetrics.scrollHeight}, clientHeight=${initialComposerMetrics.clientHeight})`,
    );
    assert.ok(
      (await page.locator('[data-testid="ask-chip-selection"]').innerText()).includes("API latency stays within"),
      "Expected selection chip in Ask window",
    );
    assert.equal(
      await page.locator('[data-testid="article-body"] section[data-kb-section="reliability-targets"]').getAttribute("data-kb-in-context"),
      "true",
      "Expected Reliability targets section marked in context",
    );

    // Open 'What's sent' preview and verify exact JSON knowledge_view contents (and clean demo-style block labels).
    const blocksChipText = await page.locator('[data-testid="ask-chip-blocks"]').innerText();
    assert.ok(
      !blocksChipText.includes("\\le") && !blocksChipText.includes("\\text") && !blocksChipText.includes("_{"),
      `Expected no raw LaTeX in In view chip, got: ${blocksChipText}`,
    );
    assert.ok(
      blocksChipText.includes("p99 ≤ 120 ms"),
      `Expected humanized inline math in In view chip, got: ${blocksChipText}`,
    );

    await page.click('[data-testid="ask-whats-sent-btn"]');
    await page.waitForSelector('[data-testid="ask-whats-sent-preview"]');
    const previewJson = JSON.parse(await page.locator('[data-testid="ask-whats-sent-preview"]').innerText());
    assert.equal(previewJson.page, "team/home");
    assert.ok(Number.isInteger(previewJson.revision) && previewJson.revision >= 1);
    assert.equal(previewJson.section_slug, "reliability-targets");
    assert.equal(previewJson.section_heading, "Reliability targets");
    assert.ok(Array.isArray(previewJson.blocks_in_view) && previewJson.blocks_in_view.length > 0);
    const sentBlockLabels = previewJson.blocks_in_view.map(b => b.label);
    for (const lbl of sentBlockLabels) {
      assert.ok(
        !lbl.includes("\\le") && !lbl.includes("\\text") && !lbl.includes("_{"),
        `Expected no raw LaTeX in knowledge_view block label, got: ${lbl}`,
      );
    }
    assert.ok(
      sentBlockLabels.includes("Equation (1)"),
      `Expected 'Equation (1)' in blocks_in_view, got: ${JSON.stringify(sentBlockLabels)}`,
    );
    assert.ok(
      sentBlockLabels.includes("Diagram"),
      `Expected 'Diagram' in blocks_in_view, got: ${JSON.stringify(sentBlockLabels)}`,
    );
    assert.ok(
      sentBlockLabels.includes("Code"),
      `Expected 'Code' in blocks_in_view, got: ${JSON.stringify(sentBlockLabels)}`,
    );
    assert.equal(previewJson.selection?.text, "API latency stays within");
    await saveShot(page, "05-ask-window-selection-preview.png");
    await page.click('[data-testid="ask-whats-sent-btn"]');
    await page.waitForSelector('[data-testid="ask-whats-sent-preview"]', { state: "detached" });

    // Drag the Ask window by its header and confirm its floating coordinates move.
    const askWinBeforeDrag = await page.locator('[data-testid="ask-window"]').boundingBox();
    const askHeaderBox = await page.locator('[data-testid="ask-drag-header"]').boundingBox();
    assert.ok(askWinBeforeDrag && askHeaderBox, "Expected Ask window and header bounding boxes");
    await page.mouse.move(askHeaderBox.x + 60, askHeaderBox.y + askHeaderBox.height / 2);
    await page.mouse.down();
    await page.mouse.move(askHeaderBox.x - 80, askHeaderBox.y - 40, { steps: 6 });
    await page.mouse.up();
    const askWinAfterDrag = await page.locator('[data-testid="ask-window"]').boundingBox();
    assert.ok(
      Math.abs(askWinAfterDrag.x - askWinBeforeDrag.x) > 40 ||
        Math.abs(askWinAfterDrag.y - askWinBeforeDrag.y) > 20,
      `Expected Ask window drag to move window: before=${JSON.stringify(askWinBeforeDrag)}, after=${JSON.stringify(askWinAfterDrag)}`,
    );

    // Dock to the side, verify F16 static ARIA label + 24px selection remove target + F12 log live region.
    const askA11y = await page.evaluate(() => {
      const log = document.querySelector('[data-testid="ask-log"]');
      const clearBtn = document.querySelector('[data-testid="ask-clear-selection-btn"]');
      const rect = clearBtn ? clearBtn.getBoundingClientRect() : null;
      return {
        logRole: log?.getAttribute("role"),
        logLive: log?.getAttribute("aria-live"),
        clearW: rect ? Math.round(rect.width) : 0,
        clearH: rect ? Math.round(rect.height) : 0,
      };
    });
    assert.equal(askA11y.logRole, "log", "F12 regression: ask-log must have role=log");
    assert.equal(askA11y.logLive, "polite", "F12 regression: ask-log must have aria-live=polite");
    assert.ok(askA11y.clearW >= 24 && askA11y.clearH >= 24, `F16 regression: ask-clear-selection-btn too small (${askA11y.clearW}x${askA11y.clearH})`);

    await page.click('[data-testid="ask-dock-btn"]');
    assert.equal(await page.locator('[data-testid="ask-window"]').getAttribute("data-ask-docked"), "true");
    assert.equal(await page.locator('[data-testid="ask-dock-btn"]').getAttribute("aria-label"), "Dock to the side");
    assert.equal(await page.locator('[data-testid="ask-dock-btn"]').getAttribute("aria-pressed"), "true");
    assert.equal(await page.locator('[data-testid="knowledge-workspace"]').getAttribute("data-ask-docked"), "true");
    await saveShot(page, "06-ask-window-docked.png");
    await page.click('[data-testid="ask-dock-btn"]');
    assert.equal(await page.locator('[data-testid="ask-window"]').getAttribute("data-ask-docked"), "false");

    // Minimize via Escape -> F10 focus moves to pill -> click pill to reopen.
    await page.locator('[data-testid="ask-drag-header"]').click();
    await page.keyboard.press("Escape");
    await page.waitForSelector('[data-testid="ask-pill"]');
    assert.equal(
      await page.evaluate(() => document.activeElement?.getAttribute("data-testid")),
      "ask-pill",
      "F10 regression: minimizing Ask must move focus to ask-pill",
    );
    assert.ok(
      (await page.locator('[data-testid="ask-pill"]').innerText()).includes("Reliability targets"),
      "Expected minimized Ask pill to display active section",
    );
    await page.click('[data-testid="ask-pill"]');
    await page.waitForSelector('[data-testid="ask-window"]');

    // F1: Send a question against the blocking POST /api/web-chat/chat fixture; verify live progress
    // renders WHILE the POST is still pending AND composer accepts mid-turn follow-up guidance.
    const sentAskBodies = [];
    const onAskChatReq = req => {
      if (req.method() === "POST" && req.url().includes("/api/web-chat/chat")) {
        try {
          sentAskBodies.push(JSON.parse(req.postData() || "{}"));
        } catch {
          // Ignore non-JSON bodies.
        }
      }
    };
    page.on("request", onAskChatReq);
    let firstPostFinished = false;
    const firstPostRespPromise = page
      .waitForResponse(
        r =>
          r.request().method() === "POST" &&
          r.url().includes("/api/web-chat/chat") &&
          (r.request().postData() || "").includes("Explain this latency target"),
      )
      .then(r => {
        firstPostFinished = true;
        return r;
      });
    await page.fill('[data-testid="ask-input"]', "Explain this latency target");
    await page.click('[data-testid="ask-send-btn"]');
    await page.waitForFunction(() => {
      const prog = document.querySelector('[data-testid="ask-live-progress"]');
      return prog && !prog.classList.contains("is-idle") && prog.textContent.includes("Reading team/home");
    });
    assert.equal(
      firstPostFinished,
      false,
      "F1 regression: live progress must render while blocking POST /api/web-chat/chat is still pending",
    );
    // C09: Busy placeholder must also fit on one line at default Ask width while empty.
    const busyPlaceholderMetrics = await page.evaluate(() => {
      const input = document.querySelector('[data-testid="ask-input"]');
      return {
        value: input?.value || "",
        placeholder: input?.getAttribute("placeholder") || "",
        scrollHeight: input ? input.scrollHeight : 0,
        clientHeight: input ? input.clientHeight : 0,
      };
    });
    assert.equal(busyPlaceholderMetrics.value, "");
    assert.equal(busyPlaceholderMetrics.placeholder, "Send follow-up guidance…");
    assert.ok(
      busyPlaceholderMetrics.scrollHeight <= busyPlaceholderMetrics.clientHeight,
      `C09: Busy placeholder must fit on one line at default Ask width (scrollHeight=${busyPlaceholderMetrics.scrollHeight}, clientHeight=${busyPlaceholderMetrics.clientHeight})`,
    );
    // Mid-turn follow-up guidance while the first POST is still blocked.
    await page.fill('[data-testid="ask-input"]', "Focus on p99 specifically");
    await page.click('[data-testid="ask-send-btn"]');
    await firstPostRespPromise;
    await page.waitForSelector('[data-testid="ask-sent-stamp"]');
    await page.waitForSelector('[data-testid="ask-msg-assistant"]');
    assert.equal(sentAskBodies.length, 2, "Expected initial POST + mid-turn follow-up guidance POST");
    assert.notEqual(
      sentAskBodies[0].session_key,
      "website:web-chat:dev",
      "Ask must use its own dedicated Web Chat thread, never the first general thread",
    );
    assert.equal(sentAskBodies[0].knowledge_view?.page, "team/home");
    assert.equal(sentAskBodies[0].knowledge_view?.section_slug, "reliability-targets");
    assert.equal(sentAskBodies[0].knowledge_view?.selection?.text, "API latency stays within");
    assert.equal(sentAskBodies[1].message, "Focus on p99 specifically");
    assert.equal(sentAskBodies[1].knowledge_view?.page, "team/home");

    // Verify reply cites using TeamLead's page-qualified /knowledge?space=...&page=...#slug form (C50)
    // and clicking the current-page citation chip scrolls to and flashes the cited passage.
    const replyHrefs = await page.evaluate(() =>
      Array.from(document.querySelectorAll('[data-testid="ask-msg-assistant"] .kb-ask-msg-html a')).map(a =>
        a.getAttribute("href") || "",
      ),
    );
    assert.ok(
      replyHrefs.includes("/knowledge?space=team&page=home#reliability-targets"),
      `Expected page-qualified current-page citation link in Ask reply, got: ${JSON.stringify(replyHrefs)}`,
    );
    assert.ok(
      replyHrefs.every(href => !href.startsWith("#")),
      `Ask reply must not use bare '#...' citations when exercising TeamLead format, got: ${JSON.stringify(replyHrefs)}`,
    );
    assert.ok(
      (await page.locator('[data-testid="ask-citation-chip"][data-citation-kind="other_page"]').count()) >= 1,
      "Expected an other-page citation chip from page-qualified link",
    );
    const citationChip = page.locator('[data-testid="ask-citation-chip"][data-citation-kind="current_page"]').first();
    await citationChip.waitFor();
    await page.evaluate(() => window.scrollTo(0, 0));
    await citationChip.click();
    await page.waitForFunction(() => {
      const el = document.querySelector('[data-testid="article-body"] .kb-citation-flash');
      if (!el) return false;
      const r = el.getBoundingClientRect();
      return r.bottom > 0 && r.top < window.innerHeight;
    });

    // Quick action 'Suggest an edit' triggers a pending proposal card in the Ask timeline.
    await page.click('[data-testid="ask-quick-edit"]');
    await page.waitForSelector('[data-testid="ask-proposal-card"]');
    const propCardText = await page.locator('[data-testid="ask-proposal-card"]').innerText();
    assert.ok(propCardText.includes("Proposed edit: Home"), `Unexpected proposal card text: ${propCardText}`);
    await saveShot(page, "07-ask-window-reply-citation-proposal.png");
    page.off("request", onAskChatReq);

    // A1/A4/F2/F11/C53: Verify root color-scheme, Ask thin scrollbars, and real Chromium computed
    // WCAG contrast across all four modes (Light, Dark, Dark High Contrast, Light High Contrast)
    // for BOTH enabled and disabled Send button states, plus system-dark / system-light color-scheme.
    // Fill Ask input before opening prefs-popover so focusing the input does not dismiss the popover.
    await page.fill('[data-testid="ask-input"]', "Contrast check");
    await page.click('[data-testid="prefs-trigger-btn"]');
    await page.waitForSelector('[data-testid="prefs-popover"]');
    await page.click('[data-testid="pref-toggle-rail"]'); // keep one OFF switch visible alongside ON switches

    for (const modeCheck of [
      { label: "light", minRatio: 4.5, expectedScheme: "light", activate: null },
      {
        label: "dark",
        minRatio: 4.5,
        expectedScheme: "dark",
        activate: async () => {
          await page.click('[data-testid="pref-mode-dark"]');
          await page.waitForFunction(() => document.documentElement.getAttribute("data-color-mode") === "dark");
        },
      },
      {
        label: "dark-high-contrast",
        minRatio: 7.0,
        expectedScheme: "dark",
        activate: async () => {
          await page.click('[data-testid="pref-toggle-high-contrast"]');
          await page.waitForFunction(() => document.documentElement.getAttribute("data-vl-contrast") === "high");
        },
      },
      {
        label: "light-high-contrast",
        minRatio: 7.0,
        expectedScheme: "light",
        activate: async () => {
          await page.click('[data-testid="pref-mode-light"]');
          await page.waitForFunction(() => document.documentElement.getAttribute("data-color-mode") === "light");
        },
      },
    ]) {
      if (modeCheck.activate) {
        await modeCheck.activate();
      }
      await assertRenderedContrast(page, modeCheck.label, modeCheck.minRatio);

      const schemeAndScroll = await page.evaluate(() => {
        const rootStyle = getComputedStyle(document.documentElement);
        const log = document.querySelector('[data-testid="ask-log"]');
        const input = document.querySelector('[data-testid="ask-input"]');
        return {
          colorScheme: rootStyle.colorScheme,
          logScrollbarWidth: log ? getComputedStyle(log).scrollbarWidth : "",
          logScrollbarColor: log ? getComputedStyle(log).scrollbarColor : "",
          inputScrollbarWidth: input ? getComputedStyle(input).scrollbarWidth : "",
        };
      });
      assert.equal(
        schemeAndScroll.colorScheme,
        modeCheck.expectedScheme,
        `A1: Expected root color-scheme=${modeCheck.expectedScheme} in ${modeCheck.label}, got ${schemeAndScroll.colorScheme}`,
      );
      if (modeCheck.label === "dark") {
        assert.equal(schemeAndScroll.logScrollbarWidth, "thin", "A1: Ask log must use thin scrollbars");
        assert.equal(schemeAndScroll.inputScrollbarWidth, "thin", "A1: Ask input must use thin scrollbars");
        assert.notEqual(schemeAndScroll.logScrollbarColor, "auto", "A1: Ask log must use theme scrollbar-color");
      }
    }

    // Clear Ask input and verify disabled Send button contrast (opacity: 1, outlined) across all 4 modes.
    await page.click('[data-testid="pref-toggle-rail"]'); // restore rail ON
    await page.click('[data-testid="prefs-trigger-btn"]');
    await page.waitForSelector('[data-testid="prefs-popover"]', { state: "detached" });
    await page.fill('[data-testid="ask-input"]', "");
    await page.click('[data-testid="prefs-trigger-btn"]');
    await page.waitForSelector('[data-testid="prefs-popover"]');

    // Currently in light-high-contrast; sweep all 4 modes back to normal light.
    await assertDisabledSendContrast(page, "light-high-contrast", 7.0);
    await page.click('[data-testid="pref-mode-dark"]');
    await page.waitForFunction(() => document.documentElement.getAttribute("data-color-mode") === "dark");
    await assertDisabledSendContrast(page, "dark-high-contrast", 7.0);
    await page.click('[data-testid="pref-toggle-high-contrast"]');
    await page.waitForFunction(() => document.documentElement.getAttribute("data-vl-contrast") === "normal");
    await assertDisabledSendContrast(page, "dark", 4.5);
    await page.click('[data-testid="pref-mode-light"]');
    await page.waitForFunction(() => document.documentElement.getAttribute("data-color-mode") === "light");
    await assertDisabledSendContrast(page, "light", 4.5);

    // A1 + C05: System color mode resolves color-scheme dark/light from OS prefers-color-scheme.
    await page.emulateMedia({ colorScheme: "dark" });
    await page.click('[data-testid="pref-mode-system"]');
    await page.waitForFunction(() => document.documentElement.getAttribute("data-color-mode") === "dark");
    assert.equal(
      await page.evaluate(() => getComputedStyle(document.documentElement).colorScheme),
      "dark",
      "A1: System mode with dark OS preference must set root color-scheme to dark",
    );
    await page.emulateMedia({ colorScheme: "light" });
    await page.waitForFunction(() => document.documentElement.getAttribute("data-color-mode") === "light");
    assert.equal(
      await page.evaluate(() => getComputedStyle(document.documentElement).colorScheme),
      "light",
      "A1: System mode with light OS preference must set root color-scheme to light",
    );
    await page.emulateMedia({ colorScheme: null });
    await page.click('[data-testid="pref-mode-light"]');
    await page.waitForFunction(() => document.documentElement.getAttribute("data-color-mode") === "light");
    await page.click('[data-testid="prefs-trigger-btn"]');
    await page.waitForSelector('[data-testid="prefs-popover"]', { state: "detached" });
    checks.push("A1/A4/F2/F11/C53: Root color-scheme (light/dark/system), Ask thin scrollbars, and enabled+disabled Send WCAG contrast verified in Chromium across all four modes");

    // A2 + A5 + C01 + C02 + C08: Composer Enter/Shift+Enter newline + auto-resize, IME/repeat guard,
    // Cmd/Ctrl+Enter send, and no horizontal overflow in Ask log with per-box pre/table/VL-component scroll.
    const countBeforeShortcut = await page.locator('[data-testid="ask-msg-assistant"]').count();
    const singleLineHeight = await page.evaluate(() => {
      const input = document.querySelector('[data-testid="ask-input"]');
      return input ? input.clientHeight : 0;
    });
    const askInput = page.locator('[data-testid="ask-input"]');
    await askInput.click();
    await page.keyboard.type(
      "Check https://example.internal/user/unbroken-path-segment-alpha-beta-gamma-delta-epsilon-zeta-eta-theta-iota-kappa-lambda-mu",
    );
    await page.keyboard.press("Enter");
    await page.keyboard.type("Line two [simulate-long-links]");
    await page.keyboard.press("Shift+Enter");
    await page.keyboard.type("Line three");

    const multiLineState = await page.evaluate(() => {
      const input = document.querySelector('[data-testid="ask-input"]');
      return {
        value: input?.value || "",
        clientHeight: input ? input.clientHeight : 0,
        assistantCount: document.querySelectorAll('[data-testid="ask-msg-assistant"]').length,
        isApple: /Mac|iPhone|iPad|iPod/.test(navigator.platform || ""),
      };
    });
    assert.equal(multiLineState.assistantCount, countBeforeShortcut, "A5: Enter and Shift+Enter must not send");
    assert.equal(multiLineState.value.split("\n").length, 3, "A5: Enter and Shift+Enter must insert newlines");
    assert.ok(
      multiLineState.clientHeight > singleLineHeight && multiLineState.clientHeight <= 110,
      `C02: Multiline composer must grow above single-line height (${singleLineHeight}) and stay <= 110, got ${multiLineState.clientHeight}`,
    );

    // F13: IME composition and key repeat must never send (assert synchronously on defaultPrevented,
    // unchanged draft, zero outgoing POST /api/web-chat/chat requests, and unchanged user-message count).
    let askChatPostCount = 0;
    const onAskChatRequest = req => {
      if (req.method() === "POST" && req.url().includes("/api/web-chat/chat")) {
        askChatPostCount += 1;
      }
    };
    page.on("request", onAskChatRequest);
    try {
      const userCountBeforeGuard = await page.locator('[data-testid="ask-msg-user"]').count();
      const guardResult = await page.evaluate(() => {
        const input = document.querySelector('[data-testid="ask-input"]');
        const mod = /Mac|iPhone|iPad|iPod/.test(navigator.platform || "") ? "metaKey" : "ctrlKey";
        const composingEv = new KeyboardEvent("keydown", {
          key: "Enter",
          [mod]: true,
          isComposing: true,
          bubbles: true,
          cancelable: true,
        });
        input.dispatchEvent(composingEv);
        const repeatEv = new KeyboardEvent("keydown", {
          key: "Enter",
          [mod]: true,
          repeat: true,
          bubbles: true,
          cancelable: true,
        });
        input.dispatchEvent(repeatEv);
        return {
          composingPrevented: composingEv.defaultPrevented,
          repeatPrevented: repeatEv.defaultPrevented,
          draftAfter: input?.value || "",
          userCountAfter: document.querySelectorAll('[data-testid="ask-msg-user"]').length,
        };
      });
      assert.equal(guardResult.composingPrevented, false, "F13: IME composing Enter must not call preventDefault");
      assert.equal(guardResult.repeatPrevented, false, "F13: key-repeat Enter must not call preventDefault");
      assert.equal(guardResult.draftAfter, multiLineState.value, "F13: IME/repeat must leave draft intact");
      assert.equal(guardResult.userCountAfter, userCountBeforeGuard, "F13: IME/repeat must not append a user bubble");
      await page.waitForTimeout(200);
      assert.equal(askChatPostCount, 0, "F13: IME composition and key repeat must trigger zero send requests");
      assert.equal(
        await page.locator('[data-testid="ask-msg-user"]').count(),
        userCountBeforeGuard,
        "F13: IME composition and key repeat must not enqueue a user message",
      );

      // Send with platform Cmd/Ctrl+Enter and verify exactly one send request fires.
      await page.keyboard.press(multiLineState.isApple ? "Meta+Enter" : "Control+Enter");
      await page.waitForFunction(
        expectedCount => {
          const msgs = document.querySelectorAll('[data-testid="ask-msg-assistant"]');
          if (msgs.length <= expectedCount) return false;
          const last = msgs[msgs.length - 1];
          return last.textContent.includes("agent.allowed_topologies_setting_name");
        },
        countBeforeShortcut,
      );
      assert.equal(askChatPostCount, 1, "F13: real Cmd/Ctrl+Enter must fire exactly one send request");
    } finally {
      page.off("request", onAskChatRequest);
    }
    const resetHeightAfterSend = await page.evaluate(() => {
      const input = document.querySelector('[data-testid="ask-input"]');
      return { value: input?.value || "", clientHeight: input ? input.clientHeight : 0 };
    });
    assert.equal(resetHeightAfterSend.value, "");
    assert.ok(
      resetHeightAfterSend.clientHeight <= singleLineHeight + 2,
      `C02: Composer height must reset after send (single=${singleLineHeight}, after=${resetHeightAfterSend.clientHeight})`,
    );

    await page.evaluate(() => document.fonts.ready);
    const overflowAudit = await page.evaluate(() => {
      const log = document.querySelector('[data-testid="ask-log"]');
      const quick = document.querySelector('[data-testid="ask-quick-actions"]');
      const userMsgs = document.querySelectorAll('[data-testid="ask-msg-user"] .kb-ask-bubble');
      const lastUserBubble = userMsgs[userMsgs.length - 1];
      const replies = document.querySelectorAll('[data-testid="ask-msg-assistant"] .kb-ask-msg-html');
      const lastReply = replies[replies.length - 1];
      const logRect = log.getBoundingClientRect();
      const quickRect = quick.getBoundingClientRect();
      const quickStyle = getComputedStyle(quick);

      const proseLinks = Array.from(lastReply.querySelectorAll("a")).filter(a => !a.closest("table"));
      const maxLinkRight = Math.max(0, ...proseLinks.map(a => a.getBoundingClientRect().right));
      const proseBlocks = Array.from(lastReply.querySelectorAll("p, li")).filter(el => !el.closest("table"));
      const maxProseRight = Math.max(0, ...proseBlocks.map(el => el.getBoundingClientRect().right));
      const bubbleRect = lastUserBubble.getBoundingClientRect();
      const pre = lastReply.querySelector("pre");
      const codeTable = Array.from(lastReply.querySelectorAll("table")).find(tbl => tbl.querySelector("td code"));
      const codeCell = codeTable?.querySelector("td code")?.closest("td");
      const codeCellFontSize = codeCell ? parseFloat(getComputedStyle(codeCell).fontSize || "12") : 12;
      const blockMath = lastReply.querySelector('div[data-math-mode="block"]');
      if (blockMath) blockMath.scrollLeft = 40;
      const inlineMaths = Array.from(lastReply.querySelectorAll('span[data-math-mode="inline"]'));
      const inlineMath = inlineMaths.find(el => (el.textContent || "").includes("slo_budget_alpha")) || null;
      if (inlineMath) inlineMath.scrollLeft = 40;
      const ordinaryInlineMaths = inlineMaths
        .filter(el => el !== inlineMath)
        .map(el => ({
          text: (el.textContent || "").slice(0, 40),
          scrollWidth: el.scrollWidth,
          clientWidth: el.clientWidth,
          scrollHeight: el.scrollHeight,
          clientHeight: el.clientHeight,
          right: el.getBoundingClientRect().right,
        }));
      const vlComp = lastReply.querySelector('[data-vl-component="comparison"]');

      return {
        logScrollWidth: log.scrollWidth,
        logClientWidth: log.clientWidth,
        logRight: logRect.right,
        logLeft: logRect.left,
        logBottom: logRect.bottom,
        bubbleLeft: bubbleRect.left,
        bubbleRight: bubbleRect.right,
        linkCount: proseLinks.length,
        maxLinkRight,
        maxProseRight,
        preScrollWidth: pre ? pre.scrollWidth : 0,
        preClientWidth: pre ? pre.clientWidth : 0,
        preRight: pre ? pre.getBoundingClientRect().right : 0,
        hasCodeTable: Boolean(codeTable),
        tableScrollWidth: codeTable ? codeTable.scrollWidth : 0,
        tableClientWidth: codeTable ? codeTable.clientWidth : 0,
        tableRight: codeTable ? codeTable.getBoundingClientRect().right : 0,
        codeCellWidth: codeCell ? codeCell.getBoundingClientRect().width : 0,
        codeCellMinExpected: 4 * codeCellFontSize,
        hasBlockMath: Boolean(blockMath),
        blockMathOverflowX: blockMath ? getComputedStyle(blockMath).overflowX : "",
        blockMathScrollWidth: blockMath ? blockMath.scrollWidth : 0,
        blockMathClientWidth: blockMath ? blockMath.clientWidth : 0,
        blockMathScrollHeight: blockMath ? blockMath.scrollHeight : 0,
        blockMathClientHeight: blockMath ? blockMath.clientHeight : 0,
        blockMathScrollLeft: blockMath ? blockMath.scrollLeft : 0,
        blockMathRight: blockMath ? blockMath.getBoundingClientRect().right : 0,
        hasInlineMath: Boolean(inlineMath),
        inlineMathOverflowX: inlineMath ? getComputedStyle(inlineMath).overflowX : "",
        inlineMathScrollWidth: inlineMath ? inlineMath.scrollWidth : 0,
        inlineMathClientWidth: inlineMath ? inlineMath.clientWidth : 0,
        inlineMathScrollHeight: inlineMath ? inlineMath.scrollHeight : 0,
        inlineMathClientHeight: inlineMath ? inlineMath.clientHeight : 0,
        inlineMathScrollLeft: inlineMath ? inlineMath.scrollLeft : 0,
        inlineMathRight: inlineMath ? inlineMath.getBoundingClientRect().right : 0,
        ordinaryInlineMaths,
        hasVlComp: Boolean(vlComp),
        vlCompRight: vlComp ? vlComp.getBoundingClientRect().right : 0,
        quickTop: quickRect.top,
        quickBorderTopWidth: parseFloat(quickStyle.borderTopWidth || "0"),
        quickBorderTopStyle: quickStyle.borderTopStyle,
        quickPaddingTop: parseFloat(quickStyle.paddingTop || "0"),
      };
    });
    assert.ok(
      overflowAudit.logScrollWidth <= overflowAudit.logClientWidth,
      `A2: Ask log must not scroll horizontally (scrollWidth=${overflowAudit.logScrollWidth}, clientWidth=${overflowAudit.logClientWidth})`,
    );
    assert.ok(
      overflowAudit.bubbleLeft >= overflowAudit.logLeft - 1 && overflowAudit.bubbleRight <= overflowAudit.logRight + 1,
      `A2: Long user bubble URL must wrap inside log bounds`,
    );
    assert.ok(overflowAudit.linkCount >= 3, `C03: Expected fixture long links to render, got ${overflowAudit.linkCount}`);
    assert.ok(
      overflowAudit.maxLinkRight <= overflowAudit.logRight + 1,
      `A2: Long reply links must wrap inside log bounds (maxLinkRight=${overflowAudit.maxLinkRight}, logRight=${overflowAudit.logRight})`,
    );
    assert.ok(
      overflowAudit.maxProseRight <= overflowAudit.logRight + 1,
      `A2: Long unbroken reply URLs/paragraphs must wrap inside log bounds (maxProseRight=${overflowAudit.maxProseRight}, logRight=${overflowAudit.logRight})`,
    );
    assert.ok(
      overflowAudit.preScrollWidth > overflowAudit.preClientWidth && overflowAudit.preRight <= overflowAudit.logRight + 1,
      `A2: Code block must scroll inside its own box (scrollWidth=${overflowAudit.preScrollWidth}, clientWidth=${overflowAudit.preClientWidth})`,
    );
    assert.equal(overflowAudit.hasCodeTable, true, "C08: Expected fixture table with inline code cells");
    assert.ok(
      overflowAudit.tableScrollWidth > overflowAudit.tableClientWidth && overflowAudit.tableRight <= overflowAudit.logRight + 1,
      `C01/C08: Wide table with inline code cells must scroll inside its own box (scrollWidth=${overflowAudit.tableScrollWidth}, clientWidth=${overflowAudit.tableClientWidth})`,
    );
    assert.ok(
      overflowAudit.codeCellWidth >= overflowAudit.codeCellMinExpected,
      `C01/C08: Inline-code table cell must keep readable width (>= ${overflowAudit.codeCellMinExpected.toFixed(1)}px), got ${overflowAudit.codeCellWidth.toFixed(1)}px`,
    );
    assert.equal(overflowAudit.hasBlockMath, true, "F1: Expected wide block KaTeX formula in Ask reply");
    assert.equal(overflowAudit.blockMathOverflowX, "auto", "F1: Block math must have overflow-x: auto");
    assert.ok(
      overflowAudit.blockMathScrollWidth > overflowAudit.blockMathClientWidth &&
        overflowAudit.blockMathScrollLeft > 0 &&
        overflowAudit.blockMathScrollHeight <= overflowAudit.blockMathClientHeight &&
        overflowAudit.blockMathRight <= overflowAudit.logRight + 1,
      `F1: Wide block math must scroll horizontally inside its own box without vertical clipping (scrollWidth=${overflowAudit.blockMathScrollWidth}, clientWidth=${overflowAudit.blockMathClientWidth}, scrollHeight=${overflowAudit.blockMathScrollHeight}, clientHeight=${overflowAudit.blockMathClientHeight}, scrollLeft=${overflowAudit.blockMathScrollLeft})`,
    );
    assert.equal(overflowAudit.hasInlineMath, true, "F1: Expected wide inline KaTeX formula in Ask reply");
    assert.equal(overflowAudit.inlineMathOverflowX, "auto", "F1: Inline math must have overflow-x: auto");
    assert.ok(
      overflowAudit.inlineMathScrollWidth > overflowAudit.inlineMathClientWidth &&
        overflowAudit.inlineMathScrollLeft > 0 &&
        overflowAudit.inlineMathScrollHeight <= overflowAudit.inlineMathClientHeight &&
        overflowAudit.inlineMathRight <= overflowAudit.logRight + 1,
      `F1: Wide inline math must scroll horizontally inside its own box without vertical clipping (scrollWidth=${overflowAudit.inlineMathScrollWidth}, clientWidth=${overflowAudit.inlineMathClientWidth}, scrollHeight=${overflowAudit.inlineMathScrollHeight}, clientHeight=${overflowAudit.inlineMathClientHeight}, scrollLeft=${overflowAudit.inlineMathScrollLeft})`,
    );
    assert.equal(
      overflowAudit.ordinaryInlineMaths.length,
      5,
      `C10: Expected 5 ordinary inline KaTeX formulas in Ask reply, got ${overflowAudit.ordinaryInlineMaths.length}`,
    );
    for (const item of overflowAudit.ordinaryInlineMaths) {
      assert.ok(
        item.scrollWidth <= item.clientWidth &&
          item.scrollHeight <= item.clientHeight &&
          item.right <= overflowAudit.logRight + 1,
        `C10: Ordinary inline KaTeX formula must not scroll or clip (${item.text}: scrollWidth=${item.scrollWidth}, clientWidth=${item.clientWidth}, scrollHeight=${item.scrollHeight}, clientHeight=${item.clientHeight})`,
      );
    }
    assert.equal(overflowAudit.hasVlComp, true, "C01: Expected ua-comparison visual-language component to render in Ask reply");
    assert.ok(
      overflowAudit.vlCompRight <= overflowAudit.logRight + 1,
      `C01: Visual-language component must stay within Ask log bounds`,
    );
    assert.ok(
      overflowAudit.quickBorderTopWidth >= 1 && overflowAudit.quickBorderTopStyle === "solid",
      `A2: Suggestion row must have a solid top divider`,
    );
    assert.ok(overflowAudit.quickPaddingTop >= 8, `A2: Suggestion row must have top spacing`);
    assert.ok(
      overflowAudit.quickTop >= overflowAudit.logBottom - 1,
      `A2: Suggestion row must sit cleanly below Ask log`,
    );

    // F11: Submitting with Tab + Enter on the Send button returns focus to ask-input (never document.body).
    const countBeforeBtnSend = await page.locator('[data-testid="ask-msg-assistant"]').count();
    await askInput.click();
    await askInput.fill("Keyboard send focus check");
    await page.keyboard.press("Tab");
    assert.equal(
      await page.evaluate(() => document.activeElement?.getAttribute("data-testid") || ""),
      "ask-send-btn",
      "F11: Tab from ask-input should land on ask-send-btn",
    );
    await page.keyboard.press("Enter");
    assert.equal(
      await page.evaluate(() => document.activeElement?.getAttribute("data-testid") || ""),
      "ask-input",
      "F11: Enter on Send button must return focus to ask-input instead of dropping to body",
    );
    await page.waitForFunction(
      expectedCount => document.querySelectorAll('[data-testid="ask-msg-assistant"]').length > expectedCount,
      countBeforeBtnSend,
    );

    // F4: Composer height recomputes when resizing or docking/undocking the Ask window.
    await askInput.fill(
      "This single paragraph wraps across multiple lines inside a narrow Ask window and flattens when widened cleanly.",
    );
    await page.waitForTimeout(50);
    const heightAtDefault = await page.evaluate(() => {
      const el = document.querySelector('[data-testid="ask-input"]');
      return { clientHeight: el.clientHeight, scrollHeight: el.scrollHeight };
    });
    assert.ok(
      heightAtDefault.clientHeight >= heightAtDefault.scrollHeight - 1 && heightAtDefault.clientHeight > singleLineHeight,
      `F4: Wrapping draft at default width must grow cleanly (client=${heightAtDefault.clientHeight}, scroll=${heightAtDefault.scrollHeight})`,
    );
    await page.evaluate(() => {
      const win = document.querySelector('[data-testid="ask-window"]');
      win.style.width = "650px";
    });
    await page.waitForFunction(
      prevH => {
        const el = document.querySelector('[data-testid="ask-input"]');
        return el && el.clientHeight < prevH && el.clientHeight >= el.scrollHeight - 1;
      },
      heightAtDefault.clientHeight,
    );
    const heightAtWide = await page.evaluate(() => document.querySelector('[data-testid="ask-input"]').clientHeight);
    await page.click('[data-testid="ask-dock-btn"]');
    await page.waitForFunction(
      wideH => {
        const el = document.querySelector('[data-testid="ask-input"]');
        return el && el.clientHeight > wideH && el.clientHeight >= Math.min(el.scrollHeight, 110) - 1;
      },
      heightAtWide,
    );
    await page.click('[data-testid="ask-dock-btn"]');
    await page.evaluate(() => {
      const win = document.querySelector('[data-testid="ask-window"]');
      win.style.width = "";
    });
    await askInput.fill("");

    // F10: At narrow widths (340px floating and 375px viewport), the shortcut badge hides so the
    // empty single-line placeholder never wraps or clips; at normal 420px width the badge is visible.
    const normalComposerFit = await page.evaluate(() => {
      const input = document.querySelector('[data-testid="ask-input"]');
      const badge = document.querySelector('[data-testid="ask-send-btn"] .kb-ask-send-shortcut');
      return {
        badgeDisplay: badge ? getComputedStyle(badge).display : "",
        clientHeight: input ? input.clientHeight : 0,
        scrollHeight: input ? input.scrollHeight : 0,
      };
    });
    assert.notEqual(normalComposerFit.badgeDisplay, "none", "F10: shortcut badge must show at normal Ask width");
    assert.ok(
      normalComposerFit.scrollHeight <= normalComposerFit.clientHeight + 1,
      `F10: empty placeholder must stay single-line at normal width (client=${normalComposerFit.clientHeight}, scroll=${normalComposerFit.scrollHeight})`,
    );
    await page.evaluate(() => {
      document.querySelector('[data-testid="ask-window"]').style.width = "340px";
    });
    const narrow340Fit = await page.evaluate(() => {
      const input = document.querySelector('[data-testid="ask-input"]');
      const badge = document.querySelector('[data-testid="ask-send-btn"] .kb-ask-send-shortcut');
      return {
        badgeDisplay: badge ? getComputedStyle(badge).display : "",
        clientHeight: input ? input.clientHeight : 0,
        scrollHeight: input ? input.scrollHeight : 0,
      };
    });
    assert.equal(narrow340Fit.badgeDisplay, "none", "F10: shortcut badge must hide at 340px Ask width");
    assert.ok(
      narrow340Fit.scrollHeight <= narrow340Fit.clientHeight + 1,
      `F10: empty placeholder must stay single-line at 340px width (client=${narrow340Fit.clientHeight}, scroll=${narrow340Fit.scrollHeight})`,
    );
    await page.evaluate(() => {
      document.querySelector('[data-testid="ask-window"]').style.width = "";
    });
    await page.setViewportSize({ width: 375, height: 800 });
    const narrow375Fit = await page.evaluate(() => {
      const input = document.querySelector('[data-testid="ask-input"]');
      const badge = document.querySelector('[data-testid="ask-send-btn"] .kb-ask-send-shortcut');
      return {
        badgeDisplay: badge ? getComputedStyle(badge).display : "",
        clientHeight: input ? input.clientHeight : 0,
        scrollHeight: input ? input.scrollHeight : 0,
      };
    });
    assert.equal(narrow375Fit.badgeDisplay, "none", "F10: shortcut badge must hide at 375px viewport");
    assert.ok(
      narrow375Fit.scrollHeight <= narrow375Fit.clientHeight + 1,
      `F10: empty placeholder must stay single-line at 375px viewport (client=${narrow375Fit.clientHeight}, scroll=${narrow375Fit.scrollHeight})`,
    );
    await page.setViewportSize({ width: 1400, height: 920 });
    checks.push("A2/A3/A5/F1/F4/F10/F11/F13/C01/C02/C08/C09: Ask composer shortcut/IME/repeat/auto-resize/focus-return/narrow-fit, zero horizontal log overflow including block & inline math, per-box pre/table-code/VL-component scroll, and quick-action divider verified in Chromium");

    // A6 + F2 + F3 + F5: Section chip states ('From your selection', 'Follows scrolling', 'Locked'),
    // scroll-bottom detection on closing sections, focus-ring room on .kb-ask-chips, sharing-off
    // tooltip, and long-title ellipsis truncation.
    const clearSelBtn = page.locator('[data-testid="ask-clear-selection-btn"]');
    assert.ok((await clearSelBtn.count()) > 0, "F3: Expected active text selection before clearing");
    {
      // F3: While the earlier text selection holds the section, scrolling away keeps 'From your selection'.
      await page.evaluate(() => {
        const sec = document.querySelector('[data-testid="article-body"] section[data-kb-section="reliability-targets"]');
        if (sec) sec.scrollIntoView({ block: "start" });
        window.dispatchEvent(new Event("scroll"));
      });
      await page.waitForTimeout(150);
      const chipSelection = await page.evaluate(() => {
        const chip = document.querySelector('[data-testid="ask-chip-section"]');
        return {
          text: chip?.textContent || "",
          title: chip?.getAttribute("title"),
          pressed: chip?.getAttribute("aria-pressed"),
          hasLock: Boolean(document.querySelector('[data-testid="ask-chip-section-lock-icon"]')),
        };
      });
      assert.ok(
        chipSelection.text.endsWith(" · From your selection"),
        `F3: Active text selection must label chip 'From your selection', got '${chipSelection.text}'`,
      );
      assert.equal(chipSelection.title, null, "#382: section chip must not have native title tooltip in selection state");
      assert.equal(chipSelection.pressed, "false");
      assert.equal(chipSelection.hasLock, false);
      await page.click('[data-testid="ask-chip-section-info-btn"]');
      await page.waitForSelector('[data-testid="ask-section-info-popover"]');
      assert.match(
        await page.locator('[data-testid="ask-section-info-explanation"]').innerText(),
        /text you selected/i,
      );
      await page.click('[data-testid="ask-section-info-close-btn"]');
      await page.waitForSelector('[data-testid="ask-section-info-popover"]', { state: "detached" });
      // Clicking while in 'From your selection' still locks the section; clicking again returns to selection state.
      await page.click('[data-testid="ask-chip-section"]');
      assert.ok(
        (await page.locator('[data-testid="ask-chip-section"]').textContent()).endsWith(" · Locked"),
        "F3: Clicking chip in 'From your selection' state must lock it",
      );
      assert.equal(
        await page.locator('[data-testid="ask-chip-section"]').getAttribute("aria-pressed"),
        "true",
      );
      await page.click('[data-testid="ask-chip-section"]');
      assert.ok(
        (await page.locator('[data-testid="ask-chip-section"]').textContent()).endsWith(" · From your selection"),
        "F3: Unlocking while selection remains must return to 'From your selection'",
      );
      await clearSelBtn.click();
    }
    await page.evaluate(() => {
      window.scrollTo(0, 0);
      window.dispatchEvent(new Event("scroll"));
    });
    await page.waitForFunction(() =>
      (document.querySelector('[data-testid="ask-chip-section"]')?.textContent || "").includes(
        "Section: Overview · Follows scrolling",
      ),
    );
    // Scroll down to Reliability targets and verify the chip changes to follow the section in view.
    await page.evaluate(() => {
      const sec = document.querySelector('[data-testid="article-body"] section[data-kb-section="reliability-targets"]');
      if (sec) sec.scrollIntoView({ block: "start" });
      window.dispatchEvent(new Event("scroll"));
    });
    await page.waitForFunction(() =>
      (document.querySelector('[data-testid="ask-chip-section"]')?.textContent || "").includes(
        "Section: Reliability targets · Follows scrolling",
      ),
    );
    const chipFollowing = await page.evaluate(() => {
      const chip = document.querySelector('[data-testid="ask-chip-section"]');
      const infoBtn = document.querySelector('[data-testid="ask-chip-section-info-btn"]');
      const chips = document.querySelector(".kb-ask-chips");
      chip?.focus?.();
      const chipRect = chip?.getBoundingClientRect();
      const infoRect = infoBtn?.getBoundingClientRect();
      const chipsRect = chips?.getBoundingClientRect();
      return {
        text: chip?.textContent || "",
        title: chip?.getAttribute("title"),
        pressed: chip?.getAttribute("aria-pressed"),
        hasLock: Boolean(document.querySelector('[data-testid="ask-chip-section-lock-icon"]')),
        hasInfoBtn: Boolean(infoBtn),
        topRoom: chipRect && chipsRect ? chipRect.top - chipsRect.top : 0,
        bottomRoom: chipRect && chipsRect ? chipsRect.bottom - chipRect.bottom : 0,
        leftRoom: chipRect && chipsRect ? chipRect.left - chipsRect.left : 0,
        rightRoom: chipRect && chipsRect ? chipsRect.right - chipRect.right : 0,
        infoTopRoom: infoRect && chipsRect ? infoRect.top - chipsRect.top : 0,
        infoBottomRoom: infoRect && chipsRect ? chipsRect.bottom - infoRect.bottom : 0,
        infoRightRoom: infoRect && chipsRect ? chipsRect.right - infoRect.right : 0,
      };
    });
    assert.equal(chipFollowing.text, "Section: Reliability targets · Follows scrolling");
    assert.equal(chipFollowing.title, null, "#382: section chip must not have hover-only title attribute");
    assert.equal(chipFollowing.pressed, "false");
    assert.equal(chipFollowing.hasLock, false);
    assert.equal(chipFollowing.hasInfoBtn, true, "#382: expected circular i info button");
    assert.ok(
      chipFollowing.topRoom >= 3.5 &&
        chipFollowing.bottomRoom >= 3.5 &&
        chipFollowing.leftRoom >= 3.5 &&
        chipFollowing.rightRoom >= 3.5 &&
        chipFollowing.infoTopRoom >= 3.5 &&
        chipFollowing.infoBottomRoom >= 3.5 &&
        chipFollowing.infoRightRoom >= 3.5,
      `F5/#382: .kb-ask-chips must leave >=4px focus-ring room around section chip and i button`,
    );

    // #382 (C03/C09): Open frosted popup via keyboard Enter, verify frosted style + explanation + focus on Close.
    await page.locator('[data-testid="ask-chip-section-info-btn"]').focus();
    await page.keyboard.press("Enter");
    await page.waitForSelector('[data-testid="ask-section-info-popover"]');
    const popupCheck = await page.evaluate(() => {
      const pop = document.querySelector('[data-testid="ask-section-info-popover"]');
      const closeBtn = document.querySelector('[data-testid="ask-section-info-close-btn"]');
      const exp = document.querySelector('[data-testid="ask-section-info-explanation"]');
      const st = pop ? getComputedStyle(pop) : null;
      const highContrast = document.documentElement.getAttribute("data-vl-contrast") === "high";
      return {
        role: pop?.getAttribute("role"),
        describedBy: pop?.getAttribute("aria-describedby") || "",
        highContrast,
        backdropFilter: st?.backdropFilter || "",
        explanation: exp?.textContent || "",
        activeTestId: document.activeElement?.getAttribute?.("data-testid") || "",
        hasClose: Boolean(closeBtn),
      };
    });
    assert.equal(popupCheck.role, "dialog");
    assert.equal(popupCheck.describedBy, "kb-ask-section-info-explanation", "PR-2: dialog must declare aria-describedby");
    if (popupCheck.highContrast) {
      assert.equal(popupCheck.backdropFilter, "none", "#382: high-contrast popover should use solid surface");
    } else {
      assert.ok(popupCheck.backdropFilter.includes("blur("), `#382: expected frosted backdrop-filter, got ${popupCheck.backdropFilter}`);
    }
    assert.match(popupCheck.explanation, /section you're reading/i);
    assert.equal(popupCheck.activeTestId, "ask-section-info-close-btn");

    // C09: Clicking popup text then pressing Escape closes ONLY the popup (Ask stays open) and returns focus to i.
    await page.click('[data-testid="ask-section-info-explanation"]');
    await page.keyboard.press("Escape");
    await page.waitForSelector('[data-testid="ask-section-info-popover"]', { state: "detached" });
    assert.equal(await page.locator('[data-testid="ask-window"]').count(), 1, "C09: Escape after clicking popup text must NOT minimize Ask");
    assert.equal(
      await page.evaluate(() => document.activeElement?.getAttribute?.("data-testid") || ""),
      "ask-chip-section-info-btn",
      "C09: Escape must return focus to i button",
    );

    // C09: Second pointer press at the i button's screen coordinates closes the open popup cleanly.
    await page.click('[data-testid="ask-chip-section-info-btn"]');
    await page.waitForSelector('[data-testid="ask-section-info-popover"]');
    const iBox = await page.locator('[data-testid="ask-chip-section-info-btn"]').boundingBox();
    assert.ok(iBox && iBox.width > 0);
    await page.mouse.click(iBox.x + iBox.width / 2, iBox.y + iBox.height / 2);
    await page.waitForSelector('[data-testid="ask-section-info-popover"]', { state: "detached" });

    // C09 + PR-2: Tab from open popup closes it and lands on the exact next focusable control after i (never BODY);
    // Shift+Tab closes it and returns focus to i (never ask-input); touch outside-tap on a non-focusable area inside Ask restores focus to i.
    const expectedNextAfterI = await page.evaluate(() => {
      const win = document.querySelector('[data-testid="ask-window"]');
      const trigger = document.querySelector('[data-testid="ask-chip-section-info-btn"]');
      const focusables = Array.from(
        win.querySelectorAll('button:not([disabled]), a[href], input:not([disabled]), textarea:not([disabled]), select:not([disabled]), [tabindex]:not([tabindex="-1"])'),
      ).filter(el => el.getClientRects().length > 0 && !el.closest('[data-testid="ask-section-info-popover"]'));
      const idx = focusables.indexOf(trigger);
      const next = idx >= 0 ? focusables[idx + 1] : null;
      window.__probeExpectedNextAfterI = next;
      return next
        ? {
            tag: next.tagName,
            testId: next.getAttribute("data-testid") || "",
            className: next.className || "",
            text: (next.textContent || "").trim().slice(0, 40),
          }
        : null;
    });
    assert.ok(expectedNextAfterI, "Expected a focusable control after ask-chip-section-info-btn inside Ask");

    await page.locator('[data-testid="ask-chip-section-info-btn"]').focus();
    await page.keyboard.press("Enter");
    await page.waitForSelector('[data-testid="ask-section-info-popover"]');
    await page.keyboard.press("Tab");
    await page.waitForSelector('[data-testid="ask-section-info-popover"]', { state: "detached" });
    const afterTab = await page.evaluate(() => ({
      tag: document.activeElement?.tagName || "",
      testId: document.activeElement?.getAttribute?.("data-testid") || "",
      className: document.activeElement?.className || "",
      text: (document.activeElement?.textContent || "").trim().slice(0, 40),
      matchesExpected: document.activeElement === window.__probeExpectedNextAfterI,
      insideAsk: Boolean(document.querySelector('[data-testid="ask-window"]')?.contains(document.activeElement)),
    }));
    assert.notEqual(afterTab.tag, "BODY", "PR-2: Tab out of section info popup must not drop focus to BODY");
    assert.equal(afterTab.insideAsk, true, `PR-2: Tab out of popup should land on next control in Ask, got ${JSON.stringify(afterTab)}`);
    assert.equal(
      afterTab.matchesExpected,
      true,
      `PR-2: forward Tab must move to exact next control after i (${JSON.stringify(expectedNextAfterI)}), got ${JSON.stringify(afterTab)}`,
    );

    await page.locator('[data-testid="ask-chip-section-info-btn"]').focus();
    await page.keyboard.press("Enter");
    await page.waitForSelector('[data-testid="ask-section-info-popover"]');
    await page.keyboard.press("Shift+Tab");
    await page.waitForSelector('[data-testid="ask-section-info-popover"]', { state: "detached" });
    assert.equal(
      await page.evaluate(() => document.activeElement?.getAttribute?.("data-testid") || ""),
      "ask-chip-section-info-btn",
      "PR-2: Shift+Tab out of section info popup must return focus to i trigger",
    );

    // C20: Real mouse clicks on non-focusable areas inside Ask dismiss the popup and keep focus on i (never BODY),
    // while clicking a focusable control like ask-input moves focus there normally.
    for (const [selector, yMode] of [
      [".kb-ask-ctx-heading", "mid"],
      ['[data-testid="ask-chip-page"]', "mid"],
      [".kb-ask-log", "bottom"],
    ]) {
      await page.click('[data-testid="ask-chip-section-info-btn"]');
      await page.waitForSelector('[data-testid="ask-section-info-popover"]');
      const box = await page.locator(selector).first().boundingBox();
      assert.ok(box && box.width > 0 && box.height > 0, `Expected visible bounding box for ${selector}`);
      const clickX = box.x + Math.min(box.width / 2, 16);
      const clickY = yMode === "bottom" ? box.y + box.height - 12 : box.y + box.height / 2;
      await page.mouse.click(clickX, clickY);
      await page.waitForSelector('[data-testid="ask-section-info-popover"]', { state: "detached" });
      assert.equal(
        await page.evaluate(() => document.activeElement?.getAttribute?.("data-testid") || document.activeElement?.tagName || ""),
        "ask-chip-section-info-btn",
        `C20: real mouse click on ${selector} must keep focus on i instead of dropping to BODY`,
      );
    }
    await page.click('[data-testid="ask-chip-section-info-btn"]');
    await page.waitForSelector('[data-testid="ask-section-info-popover"]');
    await page.click('[data-testid="ask-input"]');
    await page.waitForSelector('[data-testid="ask-section-info-popover"]', { state: "detached" });
    assert.equal(
      await page.evaluate(() => document.activeElement?.getAttribute?.("data-testid") || ""),
      "ask-input",
      "C20: clicking ask-input while popup is open must still focus ask-input",
    );

    // C20: Real touch context (hasTouch: true, touchscreen.tap) verifies outside-tap dismissal keeps focus on i.
    const touchContext = await browser.newContext({ viewport: { width: 390, height: 780 }, hasTouch: true });
    try {
      const authCookies = await context.cookies();
      if (authCookies.length > 0) {
        await touchContext.addCookies(authCookies);
      }
      const touchPage = await touchContext.newPage();
      await touchPage.goto(`${preview.baseUrl}/knowledge`, { waitUntil: "load" });
      await touchPage.waitForSelector('[data-testid="article-title"]');
      await touchPage.click('[data-testid="ask-topbar-btn"]');
      await touchPage.waitForSelector('[data-testid="ask-chip-section-info-btn"]');
      for (const [selector, yMode] of [
        [".kb-ask-ctx-heading", "mid"],
        ['[data-testid="ask-chip-page"]', "mid"],
        [".kb-ask-log", "bottom"],
      ]) {
        const infoBox = await touchPage.locator('[data-testid="ask-chip-section-info-btn"]').boundingBox();
        assert.ok(infoBox && infoBox.width > 0);
        await touchPage.touchscreen.tap(infoBox.x + infoBox.width / 2, infoBox.y + infoBox.height / 2);
        await touchPage.waitForSelector('[data-testid="ask-section-info-popover"]');
        const targetBox = await touchPage.locator(selector).first().boundingBox();
        assert.ok(targetBox && targetBox.width > 0);
        const tapX = targetBox.x + Math.min(targetBox.width / 2, 16);
        const tapY = yMode === "bottom" ? targetBox.y + targetBox.height - 12 : targetBox.y + targetBox.height / 2;
        await touchPage.touchscreen.tap(tapX, tapY);
        await touchPage.waitForSelector('[data-testid="ask-section-info-popover"]', { state: "detached" });
        assert.equal(
          await touchPage.evaluate(() => document.activeElement?.getAttribute?.("data-testid") || document.activeElement?.tagName || ""),
          "ask-chip-section-info-btn",
          `C20: real touchscreen tap on ${selector} must keep focus on i instead of dropping to BODY`,
        );
      }
      const infoBox2 = await touchPage.locator('[data-testid="ask-chip-section-info-btn"]').boundingBox();
      await touchPage.touchscreen.tap(infoBox2.x + infoBox2.width / 2, infoBox2.y + infoBox2.height / 2);
      await touchPage.waitForSelector('[data-testid="ask-section-info-popover"]');
      const inputBox = await touchPage.locator('[data-testid="ask-input"]').boundingBox();
      await touchPage.touchscreen.tap(inputBox.x + inputBox.width / 2, inputBox.y + inputBox.height / 2);
      await touchPage.waitForSelector('[data-testid="ask-section-info-popover"]', { state: "detached" });
      assert.equal(
        await touchPage.evaluate(() => document.activeElement?.getAttribute?.("data-testid") || ""),
        "ask-input",
        "C20: real touchscreen tap on ask-input while popup is open must focus ask-input",
      );
    } finally {
      await touchContext.close();
    }

    // C03: At 380px Ask window height with What's sent open, AND at narrow touch viewport (390x780),
    // popup and Close button stay completely inside the Ask window.
    await page.click('[data-testid="ask-whats-sent-btn"]');
    await page.evaluate(() => {
      const win = document.querySelector('[data-testid="ask-window"]');
      if (win) win.style.height = "380px";
    });
    await page.click('[data-testid="ask-chip-section-info-btn"]');
    await page.waitForSelector('[data-testid="ask-section-info-popover"]');
    const fit380 = await page.evaluate(() => {
      const win = document.querySelector('[data-testid="ask-window"]').getBoundingClientRect();
      const pop = document.querySelector('[data-testid="ask-section-info-popover"]').getBoundingClientRect();
      const close = document.querySelector('[data-testid="ask-section-info-close-btn"]').getBoundingClientRect();
      return {
        popInside: pop.top >= win.top - 1 && pop.bottom <= win.bottom + 1 && pop.left >= win.left - 1 && pop.right <= win.right + 1,
        closeInside: close.top >= win.top - 1 && close.bottom <= win.bottom + 1 && close.left >= win.left - 1 && close.right <= win.right + 1,
      };
    });
    assert.equal(fit380.popInside, true, "C03: section info popover must fit inside 380px Ask window with What's sent open");
    assert.equal(fit380.closeInside, true, "C03: Close button must fit inside 380px Ask window with What's sent open");
    await page.click('[data-testid="ask-section-info-close-btn"]');
    await page.waitForSelector('[data-testid="ask-section-info-popover"]', { state: "detached" });
    await page.click('[data-testid="ask-whats-sent-btn"]');
    await page.evaluate(() => {
      const win = document.querySelector('[data-testid="ask-window"]');
      if (win) win.style.height = "";
    });

    await page.setViewportSize({ width: 390, height: 780 });
    await page.click('[data-testid="ask-chip-section-info-btn"]');
    await page.waitForSelector('[data-testid="ask-section-info-popover"]');
    const fitMobile = await page.evaluate(() => {
      const win = document.querySelector('[data-testid="ask-window"]').getBoundingClientRect();
      const pop = document.querySelector('[data-testid="ask-section-info-popover"]').getBoundingClientRect();
      const close = document.querySelector('[data-testid="ask-section-info-close-btn"]').getBoundingClientRect();
      return {
        popInside: pop.top >= win.top - 1 && pop.bottom <= win.bottom + 1 && pop.left >= win.left - 1 && pop.right <= win.right + 1,
        closeInside: close.top >= win.top - 1 && close.bottom <= win.bottom + 1 && close.left >= win.left - 1 && close.right <= win.right + 1,
      };
    });
    assert.equal(fitMobile.popInside, true, "C03: section info popover must fit inside Ask window at 390x780");
    assert.equal(fitMobile.closeInside, true, "C03: Close button must fit inside Ask window at 390x780");
    await page.click('[data-testid="ask-section-info-close-btn"]');
    await page.setViewportSize({ width: 1400, height: 920 });
    // Move the floating Ask window back to the right half so the left sidebar stays unobstructed.
    const dragHeaderBox = await page.locator('[data-testid="ask-drag-header"]').boundingBox();
    if (dragHeaderBox) {
      await page.mouse.move(dragHeaderBox.x + 80, dragHeaderBox.y + 14);
      await page.mouse.down();
      await page.mouse.move(1020, dragHeaderBox.y + 14, { steps: 4 });
      await page.mouse.up();
    }

    // F2: Scrolling to the bottom of the page selects the closing section even on a tall viewport
    // where the closing section's top stays below the 140px threshold.
    await page.evaluate(() => {
      window.scrollTo(0, document.documentElement.scrollHeight);
      window.dispatchEvent(new Event("scroll"));
    });
    await page.waitForFunction(() =>
      (document.querySelector('[data-testid="ask-chip-section"]')?.textContent || "").includes(
        "Comprehensive cross-team incident coordination",
      ),
    );
    assert.ok(
      (await page.locator('[data-testid="ask-chip-section"]').textContent()).endsWith(" · Follows scrolling"),
      "F2: Reaching bottom at 1400x920 must select closing section while following",
    );
    await page.setViewportSize({ width: 1400, height: 1300 });
    await page.evaluate(() => {
      window.scrollTo(0, document.documentElement.scrollHeight);
      window.dispatchEvent(new Event("scroll"));
    });
    await page.waitForFunction(() =>
      (document.querySelector('[data-testid="ask-chip-section"]')?.textContent || "").includes(
        "Comprehensive cross-team incident coordination",
      ),
    );
    assert.ok(
      (await page.locator('[data-testid="ask-chip-section"]').textContent()).endsWith(" · Follows scrolling"),
      "F2: Reaching bottom at tall 1400x1300 viewport must still select closing section",
    );
    await page.setViewportSize({ width: 1400, height: 920 });

    // Scroll back to Reliability targets before testing Lock persistence.
    await page.evaluate(() => {
      const sec = document.querySelector('[data-testid="article-body"] section[data-kb-section="reliability-targets"]');
      if (sec) sec.scrollIntoView({ block: "start" });
      window.dispatchEvent(new Event("scroll"));
    });
    await page.waitForFunction(() =>
      (document.querySelector('[data-testid="ask-chip-section"]')?.textContent || "").includes(
        "Section: Reliability targets · Follows scrolling",
      ),
    );

    // Click to lock; scrolling back to the top keeps the chip locked to Reliability targets.
    await page.click('[data-testid="ask-chip-section"]');
    const chipLocked = await page.evaluate(() => {
      const chip = document.querySelector('[data-testid="ask-chip-section"]');
      return {
        text: chip?.textContent || "",
        title: chip?.getAttribute("title"),
        pressed: chip?.getAttribute("aria-pressed"),
        hasLock: Boolean(document.querySelector('[data-testid="ask-chip-section-lock-icon"]')),
      };
    });
    assert.equal(chipLocked.text, "Section: Reliability targets · Locked");
    assert.equal(chipLocked.title, null);
    assert.equal(chipLocked.pressed, "true");
    assert.equal(chipLocked.hasLock, true);

    await page.evaluate(() => window.scrollTo(0, 0));
    await page.waitForTimeout(250);
    assert.equal(
      await page.locator('[data-testid="ask-chip-section"]').textContent(),
      "Section: Reliability targets · Locked",
      "A6: Locked section chip must stay locked while scrolling",
    );

    // Sharing off disables the section chip (no title tooltip) while keeping the i button enabled to explain why.
    await page.click('[data-testid="ask-share-toggle"]');
    const chipOff = await page.evaluate(() => {
      const chip = document.querySelector('[data-testid="ask-chip-section"]');
      const infoBtn = document.querySelector('[data-testid="ask-chip-section-info-btn"]');
      return {
        disabled: Boolean(chip?.disabled),
        title: chip?.getAttribute("title"),
        pressed: chip?.getAttribute("aria-pressed"),
        infoDisabled: Boolean(infoBtn?.disabled),
      };
    });
    assert.equal(chipOff.disabled, true);
    assert.equal(chipOff.title, null);
    assert.equal(chipOff.pressed, "true");
    assert.equal(chipOff.infoDisabled, false, "#382: i button must stay enabled when View sharing is off");
    await page.click('[data-testid="ask-chip-section-info-btn"]');
    await page.waitForSelector('[data-testid="ask-section-info-popover"]');
    assert.match(
      await page.locator('[data-testid="ask-section-info-explanation"]').innerText(),
      /View sharing is off/i,
    );
    await page.click('[data-testid="ask-section-info-close-btn"]');
    await page.click('[data-testid="ask-share-toggle"]');

    // Unlocking resumes following the scrolled-to section at the top of the page.
    await page.click('[data-testid="ask-chip-section"]');
    await page.waitForFunction(() => {
      const txt = document.querySelector('[data-testid="ask-chip-section"]')?.textContent || "";
      return txt.endsWith(" · Follows scrolling") && !txt.includes("Reliability targets");
    });

    // Focus the long-title section via its heading Ask button: chip truncates with ellipsis and never widens Ask window.
    const askWidthBeforeLong = await page.evaluate(
      () => document.querySelector('[data-testid="ask-window"]').getBoundingClientRect().width,
    );
    const longSection = page.locator(
      '[data-testid="article-body"] section[data-kb-section^="comprehensive-cross-team-incident-coordination"]',
    );
    await longSection.scrollIntoViewIfNeeded();
    await longSection.locator(".kb-section-ask-btn").focus();
    await longSection.locator(".kb-section-ask-btn").click();
    await page.waitForFunction(() =>
      (document.querySelector('[data-testid="ask-chip-section"]')?.textContent || "").includes(
        "Comprehensive cross-team incident coordination",
      ),
    );
    const longChipMetrics = await page.evaluate(() => {
      const win = document.querySelector('[data-testid="ask-window"]');
      const chips = document.querySelector(".kb-ask-chips");
      const chip = document.querySelector('[data-testid="ask-chip-section"]');
      chip?.focus?.();
      const chipsRect = chips?.getBoundingClientRect();
      const chipRect = chip?.getBoundingClientRect();
      const textSpan = chip?.querySelector(".kb-ask-chip-text");
      const textStyle = textSpan ? getComputedStyle(textSpan) : null;
      return {
        winWidth: win ? win.getBoundingClientRect().width : 0,
        chipRight: chipRect ? chipRect.right : 0,
        winRight: win ? win.getBoundingClientRect().right : 0,
        textScrollWidth: textSpan ? textSpan.scrollWidth : 0,
        textClientWidth: textSpan ? textSpan.clientWidth : 0,
        textOverflow: textStyle?.textOverflow || "",
        topRoom: chipRect && chipsRect ? chipRect.top - chipsRect.top : 0,
        bottomRoom: chipRect && chipsRect ? chipsRect.bottom - chipRect.bottom : 0,
        leftRoom: chipRect && chipsRect ? chipRect.left - chipsRect.left : 0,
        rightRoom: chipRect && chipsRect ? chipsRect.right - chipRect.right : 0,
      };
    });
    assert.ok(
      longChipMetrics.winWidth <= askWidthBeforeLong + 1,
      `A6: Long section title must not widen Ask window (before=${askWidthBeforeLong}, after=${longChipMetrics.winWidth})`,
    );
    assert.ok(
      longChipMetrics.chipRight <= longChipMetrics.winRight + 1,
      "A6: Section chip must stay inside Ask window width",
    );
    assert.ok(
      longChipMetrics.topRoom >= 3.5 &&
        longChipMetrics.bottomRoom >= 3.5 &&
        longChipMetrics.leftRoom >= 3.5 &&
        longChipMetrics.rightRoom >= 3.5,
      `F5: .kb-ask-chips must leave >=4px focus-ring room around wrapped full-width section chip (top=${longChipMetrics.topRoom}, bottom=${longChipMetrics.bottomRoom}, left=${longChipMetrics.leftRoom}, right=${longChipMetrics.rightRoom})`,
    );
    assert.equal(longChipMetrics.textOverflow, "ellipsis");
    assert.ok(
      longChipMetrics.textScrollWidth > longChipMetrics.textClientWidth,
      `A6: Long section title must truncate with ellipsis (scrollWidth=${longChipMetrics.textScrollWidth}, clientWidth=${longChipMetrics.textClientWidth})`,
    );
    // Unpin so subsequent navigation starts unpinned.
    await page.click('[data-testid="ask-chip-section"]');
    checks.push("A6: Section chip labels, lock icon, tooltips, scroll-lock behavior, sharing-off state, and long-title ellipsis truncation verified in Chromium");

    // Navigating to another page while Ask is open adds a 'Now looking at <Page>' divider.
    await page.locator('[data-testid="knowledge-workspace"] button', { hasText: "Release process" }).first().click();
    await page.locator('[data-testid="article-title"]', { hasText: "Release process" }).waitFor();
    await page.waitForSelector('[data-testid="ask-page-divider"]');
    assert.ok(
      (await page.locator('[data-testid="ask-page-divider"]').innerText()).includes("Now looking at Release process"),
      "Expected 'Now looking at Release process' divider in Ask timeline",
    );
    await page.click('[data-testid="ask-close-btn"]');
    await page.waitForSelector('[data-testid="ask-window"]', { state: "detached" });

    // F1 (504 timeout after acceptance) & reload mid-turn resume checks.
    await page.click('[data-testid="ask-topbar-btn"]');
    await page.waitForSelector('[data-testid="ask-window"]');
    const beforeTimeoutReplies = await page.locator('[data-testid="ask-msg-assistant"]').count();
    const errorsBefore504 = consoleErrors.length;
    await page.fill('[data-testid="ask-input"]', "Check timeout recovery [simulate-timeout]");
    await page.click('[data-testid="ask-send-btn"]');
    await page.waitForFunction(
      expectedCount =>
        document.querySelectorAll('[data-testid="ask-msg-assistant"]').length > expectedCount,
      beforeTimeoutReplies,
    );
    assert.equal(
      await page.locator('[data-testid="ask-input"]').inputValue(),
      "",
      "F1 regression: 504 after acceptance must not restore the accepted question into the draft",
    );
    if (
      consoleErrors.length === errorsBefore504 + 1 &&
      consoleErrors[errorsBefore504].includes("504")
    ) {
      consoleErrors.pop();
    }

    // F1: Reload mid-turn resumes waiting via getAskLiveProgress and receives the reply.
    const beforeReloadReplies = await page.locator('[data-testid="ask-msg-assistant"]').count();
    await page.fill('[data-testid="ask-input"]', "Long turn across reload [simulate-slow]");
    await page.click('[data-testid="ask-send-btn"]');
    await page.waitForFunction(() => {
      const prog = document.querySelector('[data-testid="ask-live-progress"]');
      return prog && !prog.classList.contains("is-idle") && prog.textContent.includes("Reading team/release-process");
    });
    assert.equal(
      await page.locator('[data-testid="ask-new-conversation-btn"]').isDisabled(),
      true,
      "A6: New conversation button must be disabled while Ask waits for an answer",
    );
    await page.reload({ waitUntil: "load" });
    await page.waitForSelector('[data-testid="article-reader"]');
    await page.click('[data-testid="ask-topbar-btn"]');
    await page.waitForSelector('[data-testid="ask-window"]');
    await page.waitForFunction(
      expectedCount =>
        document.querySelectorAll('[data-testid="ask-msg-assistant"]').length > expectedCount,
      beforeReloadReplies,
    );
    // A5 (#360): 'Sent with' stamp survives page reload from stored knowledge_view_summary.
    const reloadedStamps = await page.locator('[data-testid="ask-sent-stamp"]').allInnerTexts();
    assert.ok(
      reloadedStamps.some(text => text.includes("Sent with team/home") || text.includes("Sent with team/release-process")),
      `A5 (#360): Expected 'Sent with' stamp after reload, got: ${JSON.stringify(reloadedStamps)}`,
    );

    // --- 6c. Phase 3: New conversation saves read-only page, History opens it, Archive/Restore & Ask work on it (A5, A6, C05) ---
    assert.equal(
      await page.locator('[data-testid="ask-new-conversation-btn"]').isDisabled(),
      false,
      "A6: New conversation button re-enables once waiting finishes",
    );
    await page.click('[data-testid="ask-new-conversation-btn"]');
    await page.waitForSelector('[data-testid="ask-saved-notice"]');
    assert.equal(
      await page.locator('[data-testid="ask-msg-user"]').count(),
      0,
      "New conversation should clear the Ask timeline for the fresh thread",
    );
    await page.click('[data-testid="ask-history-btn"]');
    await page.waitForSelector('[data-testid="ask-history-list"]');
    const historyItem = page.locator('[data-testid="ask-history-item"]').first();
    await historyItem.waitFor();
    const historyItemText = await historyItem.innerText();
    assert.ok(
      historyItemText.includes("Explain this latency target") && historyItemText.includes("messages"),
      `Expected saved conversation title and message count in History, got: ${historyItemText}`,
    );
    // #374: Activate the saved Ask conversation from History via keyboard Enter and assert focus lands on the newly loaded saved page heading (not body or previous heading).
    const previousHeadingText = await page.locator('[data-testid="article-title"]').innerText();
    await historyItem.focus();
    await page.keyboard.press("Enter");
    await page.waitForSelector('[data-testid="saved-ask-banner"]');
    await page.waitForSelector('[data-testid="saved-ask-meta-panel"]');
    const historyFocusAfterLoad = await page.evaluate(() => ({
      activeTestId: document.activeElement?.getAttribute?.("data-testid") || "",
      activeText: document.activeElement?.textContent?.trim() || "",
      titleText: document.querySelector('[data-testid="article-title"]')?.textContent?.trim() || "",
    }));
    assert.equal(
      historyFocusAfterLoad.activeTestId,
      "article-title",
      `#374: expected focus on article-title after keyboard History activation, got ${JSON.stringify(historyFocusAfterLoad)}`,
    );
    assert.equal(historyFocusAfterLoad.activeText, historyFocusAfterLoad.titleText);
    assert.notEqual(historyFocusAfterLoad.titleText, previousHeadingText);
    const savedBannerText = await page.locator('[data-testid="saved-ask-banner"]').innerText();
    const savedMetaText = await page.locator('[data-testid="saved-ask-meta-panel"]').innerText();
    assert.ok(
      savedBannerText.includes("Saved Ask conversation") && savedBannerText.includes("Read-only"),
      `Unexpected saved Ask banner: ${savedBannerText}`,
    );
    assert.ok(
      savedMetaText.includes("Release process") &&
        savedMetaText.includes("r4") &&
        savedMetaText.includes("Ask · Knowledge · Preview User"),
      `Unexpected saved Ask metadata panel: ${savedMetaText}`,
    );
    assert.equal(await page.locator('[data-testid="edit-page-btn"]').count(), 0, "Saved Ask page must hide Edit");
    assert.equal(await page.locator('[data-testid="design-panel-btn"]').count(), 0, "Saved Ask page must hide Design");
    assert.equal(await page.locator("#kb-add-note-input").count(), 0, "Saved Ask page must hide Add note form");
    await saveShot(page, "08-saved-ask-conversation-page.png");

    // #368: Keyboard Archive and status-only Restore on a saved Ask page keep it read-only, move focus to Restore/Archive, and announce via live region.
    await page.locator('[data-testid="archive-page-btn"]').focus();
    await page.keyboard.press("Enter");
    await page.keyboard.press("Enter");
    await page.waitForSelector('[data-testid="restore-page-btn"]');
    assert.equal(
      await page.evaluate(() => document.activeElement?.getAttribute?.("data-testid") || ""),
      "restore-page-btn",
      "#368: keyboard Archive on saved Ask page must land focus on restore-page-btn",
    );
    assert.match(
      await page.locator('[data-testid="workspace-status-live"]').innerText(),
      /Archived "/,
      "#368: Archive must announce status via persistent polite live region",
    );
    await page.keyboard.press("Enter");
    await page.waitForSelector('[data-testid="archive-page-btn"]');
    assert.equal(
      await page.evaluate(() => document.activeElement?.getAttribute?.("data-testid") || ""),
      "archive-page-btn",
      "#368: keyboard Restore on saved Ask page must land focus on archive-page-btn",
    );
    assert.match(
      await page.locator('[data-testid="workspace-status-live"]').innerText(),
      /Restored "/,
      "#368: Restore must announce status via persistent polite live region",
    );
    assert.equal(await page.locator('[data-testid="saved-ask-banner"]').count(), 1);
    assert.equal(await page.locator('[data-testid="edit-page-btn"]').count(), 0);
    assert.equal(await page.locator('[data-testid="design-panel-btn"]').count(), 0);

    // Ask works normally on a saved Ask conversation page, using it as view context.
    const chipOnSaved = await page.locator('[data-testid="ask-chip-page"]').innerText();
    assert.ok(
      chipOnSaved.includes("Explain this latency target"),
      `Expected Ask view chip to show the opened saved Ask page, got: ${chipOnSaved}`,
    );
    await page.fill('[data-testid="ask-input"]', "Summarize what we decided in this saved conversation");
    await page.click('[data-testid="ask-send-btn"]');
    await page.waitForSelector('[data-testid="ask-msg-assistant"]');
    await page.click('[data-testid="ask-close-btn"]');
    await page.waitForSelector('[data-testid="ask-window"]', { state: "detached" });

    checks.push("A1/A2/A3/A5/A6/C05/F1: Ask reload 'Sent with' stamp, New conversation (disabled while waiting), keyboard History focus (#374), read-only saved conversation banner + metadata panel, hidden Edit/Design/notes, keyboard Archive/Restore focus + live region (#368), section info popup (#382), and Ask on saved page");

    // Return to Team space and also verify #368 keyboard Archive/Restore focus + live region on an ordinary page.
    await page.click('[data-testid="nav-team"]');
    await page.locator('[data-testid="article-title"]', { hasText: "Home" }).waitFor();
    await page.locator('[data-testid="archive-page-btn"]').focus();
    await page.keyboard.press("Enter");
    await page.keyboard.press("Enter");
    await page.waitForSelector('[data-testid="restore-page-btn"]');
    assert.equal(
      await page.evaluate(() => document.activeElement?.getAttribute?.("data-testid") || ""),
      "restore-page-btn",
      "#368: keyboard Archive on ordinary page must land focus on restore-page-btn",
    );
    assert.match(await page.locator('[data-testid="workspace-status-live"]').innerText(), /Archived "Home"\./);
    await page.keyboard.press("Enter");
    await page.waitForSelector('[data-testid="archive-page-btn"]');
    assert.equal(
      await page.evaluate(() => document.activeElement?.getAttribute?.("data-testid") || ""),
      "archive-page-btn",
      "#368: keyboard Restore on ordinary page must land focus on archive-page-btn",
    );
    assert.match(await page.locator('[data-testid="workspace-status-live"]').innerText(), /Restored "Home"\./);

    // --- 7. Wiki Health view after creating rollback-plan (C99.3) ---
    await page.click('[data-testid="nav-health"]');
    await page.waitForSelector('[data-testid="wiki-health-view"] .kb-health-grid');
    const healthText = await page.locator('[data-testid="wiki-health-view"]').innerText();
    assert.ok(healthText.includes("Wiki Health") && healthText.includes("Frozen pages"), `Unexpected Wiki Health view: ${healthText}`);
    assert.ok(
      !healthText.includes("[[rollback-plan]]"),
      `Expected [[rollback-plan]] broken link cleared after page creation, got: ${healthText}`,
    );
    assert.ok(
      healthText.includes("On-call handbook") && healthText.includes("Release process"),
      `Expected frozen page and open notes findings in Wiki Health, got: ${healthText}`,
    );
    assert.equal(await page.locator('[data-testid="wiki-health-view"] [role="alert"]').count(), 0);
    checks.push("A4.7: Wiki Health dashboard verified before and after broken-link fix with sample findings");

    // --- 7b. Create a page with a spaced page name ('Release Notes'), safe Mermaid @{...}, and all blocked img/directive spellings (C101, C109, C112, C114) ---
    const mermaidImageRequests = [];
    const onMermaidImgReq = req => {
      if (req.url().includes("probe-mermaid-img-")) {
        mermaidImageRequests.push(req.url());
      }
    };
    page.on("request", onMermaidImgReq);
    await page.click('[data-testid="new-page-btn"]');
    await page.waitForSelector('[data-testid="page-editor"]');
    await page.fill('[data-testid="editor-title-input"]', "Release Notes");
    await page.fill('[data-testid="editor-slug-input"]', "Release Notes");
    await page.click('[data-testid="toggle-raw-markdown"]');
    await page.waitForSelector('[data-testid="raw-markdown-textarea"]');
    const releaseNotesMd = [
      "Summary of shipped changes.",
      "",
      // Safe diagram: tests assembled directives, C114 comment-shaped directive assembly,
      // unclosed trailing directive, multi-line @{...}, brace-in-label @{...}, and safe "img" text in label.
      "```mermaid",
      '%%%%{x}%%{init: {"look": "handDrawn"}}%%',
      '%%@{img}{init: {"look": "handDrawn"}}%%',
      "flowchart TD",
      "  A@{",
      "    shape: rect",
      '    label: "Multi line node"',
      "  }",
      "  B@{",
      "    label: a{b",
      "  }",
      '  C@{ shape: rect, label: "Resize img tool" }',
      "  A --> B --> C",
      '%%{init: {"look": "handDrawn"}',
      "```",
      "",
      // Blocked diagram 1: YAML hex-escaped key `"\x69mg"`
      "```mermaid",
      "flowchart LR",
      '  A@{ "\\x69mg": "/knowledge-assets/probe-mermaid-img-1.png" } --> B',
      "```",
      "",
      // Blocked diagram 2: YAML explicit key `? img :`
      "```mermaid",
      "flowchart LR",
      '  A@{ ? img : "/knowledge-assets/probe-mermaid-img-2.png" } --> B',
      "```",
      "",
      // Blocked diagram 3 (C114 bypass 1): comment line inside `@{...}` changes Mermaid's quote parity
      "```mermaid",
      "flowchart LR",
      '  A@{ label: "x',
      '%% " }',
      '", img: "/knowledge-assets/probe-mermaid-img-3.png" }',
      "  A --> B",
      "```",
      "",
      // Blocked diagram 4 (C114 bypass 2): HTML-like tag quote rewrite in Mermaid's `cleanupText`
      "```mermaid",
      "flowchart LR",
      '  A@{ label: " <t =" } ">", img: "/knowledge-assets/probe-mermaid-img-4.png" }',
      "  A --> B",
      "```",
      "",
      // Blocked diagram 5 (C114 bypass 3): comment/directive-shaped payload inside `@{...}`
      "```mermaid",
      "flowchart LR",
      '  A@{ label: "a %%@{?}{x " }%% ", img: "/knowledge-assets/probe-mermaid-img-5.png" }',
      "  A --> B",
      "```",
      "",
      // Blocked diagram 6: sequenceDiagram actor `properties` icon URL
      "```mermaid",
      "sequenceDiagram",
      "  participant A",
      '  properties A: {"icon": "/knowledge-assets/probe-mermaid-img-6.png"}',
      "  A->>A: ping",
      "```",
      "",
      "```ua-infobox",
      "title: Release summary",
      "rows:",
      "  - label: Channel",
      "    value: Stable",
      "  - label: Checks",
      "    value: Chromium + unit tests",
      "```",
    ].join("\n");
    await page.fill('[data-testid="raw-markdown-textarea"]', releaseNotesMd);
    // Preview's simple "@" heuristic flags `A@{` as a review_required email check; confirm once.
    const errorsBeforeReviewConfirm = consoleErrors.length;
    await page.click('[data-testid="save-page-btn"]');
    await page.waitForSelector('[data-testid="save-anyway-btn"]');
    await page.click('[data-testid="save-anyway-btn"]');
    await page.waitForSelector('[data-testid="article-reader"]');
    if (
      consoleErrors.length === errorsBeforeReviewConfirm + 1 &&
      consoleErrors[errorsBeforeReviewConfirm].includes("409")
    ) {
      consoleErrors.pop();
    }
    assert.equal(await page.locator('[data-testid="article-title"]').innerText(), "Release Notes");
    const createdBody = await page.locator('[data-testid="article-body"]').innerText();
    assert.ok(
      createdBody.includes("Summary of shipped changes.") && !createdBody.includes("does not exist yet"),
      `C101 regression: newly created spaced page name did not open cleanly: ${createdBody}`,
    );
    await page.waitForFunction(() => {
      const blocks = Array.from(document.querySelectorAll('[data-testid="article-body"] [data-mermaid-source]'));
      return blocks.length === 7 && blocks.every(b => b.getAttribute("data-mermaid-state"));
    });
    await page.waitForTimeout(150);
    page.off("request", onMermaidImgReq);
    const mermaidProbeResult = await page.evaluate(() => {
      const blocks = Array.from(document.querySelectorAll('[data-testid="article-body"] [data-mermaid-source]'));
      const states = blocks.map(b => b.getAttribute("data-mermaid-state"));
      const svgs = Array.from(document.querySelectorAll('[data-testid="article-body"] svg'));
      const errorTexts = blocks.slice(1).map(b => b.querySelector(".kb-mermaid-error")?.textContent || "");
      return {
        states,
        svgCount: svgs.length,
        svgText: svgs.map(svg => svg.textContent || "").join("\n"),
        imageTagCount: svgs.reduce((acc, svg) => acc + svg.querySelectorAll("image, feImage").length, 0),
        safeUsesClassicNodes: Boolean(svgs[0] && svgs[0].querySelector("rect.basic")),
        errorTexts,
      };
    });
    assert.deepEqual(
      mermaidProbeResult.states,
      ["rendered", "error", "error", "error", "error", "error", "error"],
      `C114 regression: expected 1 rendered safe diagram and 6 refused image diagrams, got ${JSON.stringify(mermaidProbeResult.states)}`,
    );
    assert.equal(mermaidProbeResult.svgCount, 1, "C114 regression: expected only the safe Mermaid diagram to render SVG");
    assert.equal(
      mermaidProbeResult.safeUsesClassicNodes,
      true,
      "C114 regression: assembled/unclosed %%{init: {\"look\": \"handDrawn\"}}%% directive was applied to the rendered SVG",
    );
    assert.ok(
      mermaidProbeResult.svgText.includes("Multi line node") &&
        mermaidProbeResult.svgText.includes("a{b") &&
        mermaidProbeResult.svgText.includes("Resize img tool"),
      `C109/C114 regression: safe node labels missing from rendered SVG: ${mermaidProbeResult.svgText}`,
    );
    assert.equal(mermaidProbeResult.imageTagCount, 0, "C114 regression: rendered SVG contained image/feImage");
    for (let i = 0; i < mermaidProbeResult.errorTexts.length; i += 1) {
      const msg = mermaidProbeResult.errorTexts[i];
      if (i !== 4) {
        // Diagrams 1-4 (escaped/explicit/comment-line/HTML-tag img) and 6 (sequence actor icon)
        // must be explicitly caught by the parser-level image guard, not a generic parse error.
        assert.ok(
          msg.includes("embedded images are disabled"),
          `C114 regression: blocked diagram #${i + 1} was not caught by parser-level image guard: ${msg}`,
        );
      } else {
        assert.ok(
          msg.includes("Diagram could not be rendered"),
          `C114 regression: blocked diagram #${i + 1} missing fallback error message: ${msg}`,
        );
      }
    }
    assert.deepEqual(
      mermaidImageRequests,
      [],
      `C114 regression: Mermaid initiated blocked image request(s): ${mermaidImageRequests.join(", ")}`,
    );
    const infoboxCheck = await page.evaluate(() => {
      const box = document.querySelector('[data-testid="article-body"] [data-vl-component="infobox"]');
      if (!box) return null;
      return {
        text: box.textContent || "",
        hasForbiddenAttrs: Boolean(box.getAttribute("style") || box.getAttribute("class") || box.getAttribute("id")),
      };
    });
    assert.ok(
      infoboxCheck && infoboxCheck.text.includes("Release summary") && infoboxCheck.text.includes("Stable"),
      `Expected ua-infobox component rendered on Release Notes, got ${JSON.stringify(infoboxCheck)}`,
    );
    assert.equal(infoboxCheck.hasForbiddenAttrs, false, "ua-infobox emitted forbidden style/class/id attributes");
    checks.push("C109/C112/C114/F7/A3: Real Chromium Mermaid safe/blocked checks and trusted ua-infobox component rendering");

    // --- 8. Export ZIP browser downloads (Markdown vault + offline HTML) (C99.2, C101) ---
    await page.click('[data-testid="export-menu-btn"]');
    const [mdDownload, mdResp] = await Promise.all([
      page.waitForEvent("download"),
      page.waitForResponse(r => r.url().includes("/api/web-chat/knowledge/export") && r.url().includes("format=markdown")),
      page.click('[data-testid="export-markdown-btn"]'),
    ]);
    assert.equal(mdResp.status(), 200);
    assert.ok((mdResp.headers()["content-type"] || "").includes("application/zip"));
    assert.equal(mdDownload.suggestedFilename(), "knowledge-team-markdown.zip");
    const mdFilePath = await mdDownload.path();
    assert.ok(mdFilePath, "Expected Playwright to save Markdown export download");
    const mdZip = fs.readFileSync(mdFilePath);
    assert.equal(mdZip.subarray(0, 4).toString("hex"), "504b0304", "Markdown export is not a valid ZIP header");
    const mdCheck = inspectZipBytes(mdZip, ["team/home.md"]);
    assert.equal(mdCheck.bad, null, `Corrupt Markdown export ZIP entry: ${mdCheck.bad}`);
    assert.ok(
      mdCheck.names.includes("README.md") &&
        mdCheck.names.includes("team/home.md") &&
        mdCheck.names.includes("team/release-notes.md"),
      `Unexpected Markdown ZIP entries: ${mdCheck.names.join(", ")}`,
    );
    const exportedHomeMd = mdCheck.entries["team/home.md"] || "";
    assert.ok(
      exportedHomeMd.startsWith("---\n") && exportedHomeMd.includes("style: blueprint"),
      "Expected exported team/home.md to preserve saved design front matter",
    );
    assert.equal(
      exportedHomeMd.split("\n---\n").length,
      2,
      "Expected exported team/home.md to have exactly one merged YAML front-matter block",
    );

    await page.click('[data-testid="export-menu-btn"]');
    const [htmlDownload, htmlResp] = await Promise.all([
      page.waitForEvent("download"),
      page.waitForResponse(r => r.url().includes("/api/web-chat/knowledge/export") && r.url().includes("format=html")),
      page.click('[data-testid="export-html-btn"]'),
    ]);
    assert.equal(htmlResp.status(), 200);
    assert.equal(htmlDownload.suggestedFilename(), "knowledge-team-html.zip");
    const htmlFilePath = await htmlDownload.path();
    assert.ok(htmlFilePath, "Expected Playwright to save HTML export download");
    const htmlZip = fs.readFileSync(htmlFilePath);
    const htmlCheck = inspectZipBytes(htmlZip, ["pages/team/home.html"]);
    assert.equal(htmlCheck.bad, null, `Corrupt HTML export ZIP entry: ${htmlCheck.bad}`);
    assert.ok(
      htmlCheck.names.includes("index.html") &&
        htmlCheck.names.includes("assets/wiki.css") &&
        htmlCheck.names.includes("pages/team/home.html") &&
        htmlCheck.names.includes("pages/team/release-notes.html"),
      `Unexpected HTML ZIP entries: ${htmlCheck.names.join(", ")}`,
    );
    const exportedHomeHtml = htmlCheck.entries["pages/team/home.html"] || "";
    assert.ok(
      !exportedHomeHtml.includes("style: blueprint"),
      "Offline HTML export must never display design front matter as text",
    );
    checks.push("A4.8/A9: Real browser download events and valid Markdown (single merged front matter) + HTML (stripped front matter) export ZIP files verified");

    // --- 9. Classic /webchat?view=knowledge renders pages cleanly without front matter and links to /knowledge (C99.4, A9) ---
    await page.goto(`${preview.baseUrl}/webchat?view=knowledge`, { waitUntil: "load" });
    await page.waitForSelector('a[href="/knowledge"]');
    await page.waitForFunction(() => {
      const title = document.querySelector("#knowledge-viewer-title");
      const viewer = document.querySelector("#knowledge-viewer");
      return (
        Boolean(title && title.textContent.trim() === "Home") &&
        Boolean(viewer && viewer.textContent.includes("Shipping software")) &&
        Boolean(viewer && !viewer.textContent.includes("style: blueprint"))
      );
    });
    await page.click("#knowledge-browse");
    await page.waitForFunction(() => {
      const list = document.querySelector("#knowledge-list");
      return Boolean(list && list.textContent.includes("Release process"));
    });
    checks.push("A4.9/A9: Classic /webchat?view=knowledge renders Home without design front matter and lists Release process alongside /knowledge link");

    const pageCsp = await page.evaluate(() => window.__cspViolations || []);
    cspViolations.push(...pageCsp);

    assert.deepEqual(externalRequests, [], `Unexpected external requests: ${externalRequests.join(", ")}`);
    assert.deepEqual(consoleErrors, [], `Console errors: ${consoleErrors.join("; ")}`);
    assert.deepEqual(pageErrors, [], `Page errors: ${pageErrors.join("; ")}`);
    assert.deepEqual(cspViolations, [], `CSP violations: ${cspViolations.join("; ")}`);

    // One compact line: tests/browser_probe.py reads the last stdout line as JSON.
    console.log(JSON.stringify({ ok: true, checks, screenshots: savedScreenshots }));
  } finally {
    await browser.close();
  }
}

main().catch(err => {
  console.error(err);
  process.exitCode = 1;
});
