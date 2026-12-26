#!/usr/bin/env node
/**
 * Real-Chromium cascade and contrast verification for:
 * - mode="onboarding-disabled": loads assistant_gateway/onboarding_web/assets/styles.css
 *   and verifies computed color, background, border, opacity (including ancestor opacity),
 *   and WCAG AA (>= 4.5:1) contrast for every disabled button class & variant in light and
 *   dark modes, at rest and hovered, plus .is-refreshing and .is-action-pending (C04, C05, C13, C16).
 * - mode="docs-links": opens a served UserDocsService URL (/docs/permissions/ and /docs/skills/)
 *   in light and dark modes and verifies plain links AND inline-code links meet WCAG AA (>= 4.5:1)
 *   both at rest and on hover (A5, C14).
 *
 * Usage:
 *   node tests/ui_contrast_browser_probe.mjs onboarding-disabled <styles-css-path>
 *   node tests/ui_contrast_browser_probe.mjs docs-links <base-url>
 */

import assert from "node:assert/strict";
import fs from "node:fs";
import { createRequire } from "node:module";

const require = createRequire(import.meta.url);
const { chromium } = require("playwright");

const [mode, target] = process.argv.slice(2);
if (!mode || !target) {
  throw new Error("Usage: ui_contrast_browser_probe.mjs <onboarding-disabled|docs-links> <target>");
}

const HELPER_SCRIPT = `
function parseRgb(raw) {
  const m = String(raw || "").match(/rgba?\\(\\s*([\\d.]+)[,\\s]+([\\d.]+)[,\\s]+([\\d.]+)(?:[,\\s/]+([\\d.]+))?\\s*\\)/);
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
  return 0.2126 * r + 0.7152 * g + 0.7152 * 0 + 0.0722 * b;
}
function contrastRatio(fg, bg) {
  const la = lum(fg);
  const lb = lum(bg);
  return (Math.max(la, lb) + 0.05) / (Math.min(la, lb) + 0.05);
}
function effectiveOpacity(el) {
  let op = 1;
  let cur = el;
  while (cur && cur.nodeType === 1) {
    op *= parseFloat(getComputedStyle(cur).opacity || "1");
    cur = cur.parentElement;
  }
  return op;
}
function effectiveBackground(el, fallbackRgb) {
  const chain = [];
  let cur = el;
  while (cur && cur.nodeType === 1) {
    const bg = parseRgb(getComputedStyle(cur).backgroundColor);
    if (bg && bg[3] > 0) chain.push(bg);
    cur = cur.parentElement;
  }
  let acc = fallbackRgb;
  for (let i = chain.length - 1; i >= 0; i -= 1) {
    acc = composite(chain[i], acc);
  }
  return acc;
}
`;

async function runOnboardingDisabled(stylesPath) {
  const cssText = fs.readFileSync(stylesPath, "utf8");
  const browser = await chromium.launch({ headless: true });
  try {
    const context = await browser.newContext({ viewport: { width: 1280, height: 900 } });
    const page = await context.newPage();

    const html = `<!doctype html>
<html>
<head><meta charset="utf-8"><style>${cssText}</style></head>
<body style="padding: 24px;">
  <div id="harness" class="page-panel" style="display:grid;gap:12px;max-width:720px;padding:20px;">
    <button id="b-default" type="button" class="button" disabled>Default</button>
    <button id="b-primary" type="button" class="button primary" disabled>Primary</button>
    <button id="b-secondary" type="button" class="button secondary" disabled>Secondary</button>
    <button id="b-danger" type="button" class="button danger" disabled>Danger</button>
    <button id="b-launch" type="button" class="button launch" disabled>Launch</button>
    <button id="b-ghost" type="button" class="button ghost" disabled>Ghost</button>
    <button id="b-runtime-sec" type="button" class="button runtime-secondary" disabled>Runtime Secondary</button>
    <div class="message-transient-notice is-link-card">
      <button id="b-link-dismiss" type="button" class="message-transient-dismiss button ghost" disabled>Dismiss</button>
    </div>
    <button id="b-token-icon" type="button" class="token-icon-button" style="position:static" disabled>Copy</button>
    <button id="b-token-mini" type="button" class="token-mini-button" disabled>Generate</button>
    <button id="b-runtime" type="button" class="runtime-control-button" disabled>Runtime Action</button>
    <button id="b-runtime-danger" type="button" class="runtime-control-button is-danger" disabled>Runtime Danger</button>
    <form class="message-form">
      <button id="b-composer-icon" type="button" class="composer-icon-button" disabled>@</button>
      <button id="b-send-icon" type="button" class="button primary send-icon-button" disabled>Send</button>
    </form>
    <button id="b-step-avail" type="button" class="step-button"><span class="step-index">1</span><span class="step-label">Available Step</span></button>
    <button id="b-step-locked" type="button" class="step-button is-locked" disabled><span class="step-index">2</span><span class="step-label">Locked Step</span></button>
    <section class="channel-item is-unavailable">
      <button id="b-channel-unavail" type="button" class="channel-title" disabled>Unavailable Channel</button>
    </section>
    <span class="thread-ref-chip">
      <span>Referenced</span>
      <button id="b-thread-ref-rm" type="button" class="thread-ref-chip-remove" disabled>×</button>
    </span>
    <button id="b-pending" type="button" class="button primary is-action-pending" disabled>Saving…</button>
    <button id="b-refreshing" type="button" class="button secondary is-refreshing" disabled>Refresh</button>
  </div>
</body>
</html>`;

    await page.setContent(html, { waitUntil: "load" });
    const checkedIds = [
      "b-default",
      "b-primary",
      "b-secondary",
      "b-danger",
      "b-launch",
      "b-ghost",
      "b-runtime-sec",
      "b-link-dismiss",
      "b-token-icon",
      "b-token-mini",
      "b-runtime",
      "b-runtime-danger",
      "b-composer-icon",
      "b-send-icon",
      "b-step-locked",
      "b-channel-unavail",
      "b-thread-ref-rm",
      "b-pending",
    ];

    const summary = {};
    for (const colorMode of ["light", "dark"]) {
      await page.evaluate(m => {
        if (m === "dark") {
          document.documentElement.setAttribute("data-color-mode", "dark");
        } else {
          document.documentElement.removeAttribute("data-color-mode");
        }
      }, colorMode);

      const fallbackRgb = colorMode === "dark" ? [11, 21, 27, 1] : [248, 250, 247, 1];
      summary[colorMode] = {};

      for (const state of ["rest", "hover"]) {
        for (const id of checkedIds) {
          if (state === "hover") {
            await page.locator(`#${id}`).hover({ force: true });
          } else {
            await page.mouse.move(2, 2);
          }
          const res = await page.evaluate(
            ({ elId, fb, helper }) => {
              eval(helper);
              const el = document.getElementById(elId);
              const st = getComputedStyle(el);
              const op = effectiveOpacity(el);
              const bg = effectiveBackground(el, fb);
              const rawFg = parseRgb(st.color);
              const fg = rawFg ? composite([rawFg[0], rawFg[1], rawFg[2], rawFg[3] * op], bg) : null;
              return {
                opacity: op,
                color: st.color,
                backgroundColor: st.backgroundColor,
                borderColor: st.borderTopColor,
                cursor: st.cursor,
                ratio: fg ? contrastRatio(fg, bg) : 0,
              };
            },
            { elId: id, fb: fallbackRgb, helper: HELPER_SCRIPT },
          );
          assert.equal(
            res.opacity,
            1,
            `[${colorMode}/${state}] #${id} effective opacity must be 1, got ${res.opacity}`,
          );
          assert.ok(
            res.ratio >= 4.5,
            `[${colorMode}/${state}] #${id} contrast ${res.ratio.toFixed(2)}:1 < 4.5:1 (fg=${res.color}, bg=${res.backgroundColor})`,
          );
          if (id === "b-pending") {
            assert.equal(res.cursor, "progress", `[${colorMode}/${state}] .is-action-pending must keep cursor: progress`);
          }
          if (state === "rest") {
            summary[colorMode][id] = Number(res.ratio.toFixed(2));
          }
        }

        // Verify .button.is-refreshing:disabled preserves transparent text and opacity 1 at rest and hover.
        if (state === "hover") {
          await page.locator("#b-refreshing").hover({ force: true });
        }
        const refreshRes = await page.evaluate(
          ({ helper }) => {
            eval(helper);
            const el = document.getElementById("b-refreshing");
            const st = getComputedStyle(el);
            return {
              opacity: effectiveOpacity(el),
              color: st.color,
              cursor: st.cursor,
            };
          },
          { helper: HELPER_SCRIPT },
        );
        assert.equal(refreshRes.opacity, 1, `[${colorMode}/${state}] .is-refreshing opacity must be 1`);
        assert.equal(
          refreshRes.color,
          "rgba(0, 0, 0, 0)",
          `[${colorMode}/${state}] .is-refreshing:disabled must keep transparent label color, got ${refreshRes.color}`,
        );
        assert.equal(refreshRes.cursor, "progress");
      }

      // C13: Verify light-mode locked step has transparent background (does not stand out as a filled card).
      if (colorMode === "light") {
        const stepVisual = await page.evaluate(() => {
          const locked = getComputedStyle(document.getElementById("b-step-locked"));
          const avail = getComputedStyle(document.getElementById("b-step-avail"));
          return {
            lockedBg: locked.backgroundColor,
            lockedColor: locked.color,
            availColor: avail.color,
          };
        });
        assert.equal(stepVisual.lockedBg, "rgba(0, 0, 0, 0)", "C13: locked light step must have transparent background");
        assert.notEqual(stepVisual.lockedColor, stepVisual.availColor, "C13: available step must be visually distinct from locked step");
      }
    }

    console.log(JSON.stringify({ ok: true, mode, summary }));
  } finally {
    await browser.close();
  }
}

async function runDocsLinks(baseUrl) {
  const browser = await chromium.launch({ headless: true });
  try {
    const context = await browser.newContext({ viewport: { width: 1280, height: 900 } });
    const page = await context.newPage();
    const results = {};

    for (const colorMode of ["light", "dark"]) {
      results[colorMode] = {};
      // 1. Static MkDocs permissions page: verify both a plain link and a link containing <code> at rest and on hover (A5, C14).
      await page.goto(`${baseUrl}/docs/permissions/`, { waitUntil: "load" });
      await page.evaluate(m => {
        document.documentElement.setAttribute("data-color-mode", m);
      }, colorMode);
      await page.waitForTimeout(100);

      const fallbackRgb = colorMode === "dark" ? [0, 112, 7, 1] : [248, 250, 247, 1];
      const measureElement = async (loc, label, state) => {
        // Wait for MkDocs Material's 125ms-250ms color/opacity transitions to settle before sampling.
        await page.waitForTimeout(300);
        const res = await loc.evaluate(
          (el, { fb, helper }) => {
            eval(helper);
            const st = getComputedStyle(el);
            const bg = effectiveBackground(el, fb);
            const fg = composite(parseRgb(st.color), bg);
            return {
              text: el.textContent?.trim() || "",
              color: st.color,
              ratio: contrastRatio(fg, bg),
            };
          },
          { fb: fallbackRgb, helper: HELPER_SCRIPT },
        );
        assert.ok(
          res.ratio >= 4.5,
          `Docs [${colorMode}/${state}] ${label} (${res.text}) contrast ${res.ratio.toFixed(2)}:1 < 4.5:1 (color=${res.color})`,
        );
        results[colorMode][`${label}_${state}`] = Number(res.ratio.toFixed(2));
      };

      const selectors = [
        ["plain_link", ".md-typeset a[href]:not(.headerlink):not(:has(code))", null],
        ["code_link", ".md-typeset a[href]:not(.headerlink):has(code)", "code"],
      ];
      for (const [label, anchorSel, childSel] of selectors) {
        const anchorLoc = page.locator(anchorSel).first();
        await anchorLoc.waitFor();
        const targetLoc = childSel ? anchorLoc.locator(childSel).first() : anchorLoc;
        await page.mouse.move(2, 2);
        await page.evaluate(() => document.activeElement?.blur?.());
        await measureElement(targetLoc, label, "rest");

        await anchorLoc.hover();
        await measureElement(targetLoc, label, "hover");

        await page.mouse.move(2, 2);
        await anchorLoc.focus();
        await measureElement(targetLoc, label, "focus");

        // Trigger keyboard focus-visible modality via real Tab, then focus the anchor and assert :focus-visible matches.
        await page.keyboard.press("Tab");
        await anchorLoc.focus();
        const matchesFocusVisible = await anchorLoc.evaluate(el => el.matches(":focus-visible"));
        assert.equal(
          matchesFocusVisible,
          true,
          `Docs [${colorMode}] ${label} must match :focus-visible during keyboard focus check`,
        );
        await measureElement(targetLoc, label, "focus_visible");
      }

      // PR-1: Verify .headerlink:focus and sidebar .md-nav__link:hover/:focus meet WCAG AA (>= 4.5:1).
      const headerLink = page.locator(".md-typeset .headerlink").first();
      await headerLink.waitFor();
      await headerLink.focus();
      await measureElement(headerLink, "headerlink", "focus");

      const navLink = page.locator(".md-sidebar--primary .md-nav__link[href]").first();
      await navLink.waitFor();
      await navLink.hover();
      await measureElement(navLink, "sidebar_nav_link", "hover");
      await page.mouse.move(2, 2);
      await navLink.focus();
      await measureElement(navLink, "sidebar_nav_link", "focus");

      // C22: Scroll down and slightly back up to reveal MkDocs Material's .md-top ("Back to top")
      // button, which uses --md-accent-fg-color as background and --md-accent-bg-color as ink.
      await page.evaluate(() => window.scrollTo(0, 900));
      await page.waitForTimeout(150);
      await page.evaluate(() => window.scrollTo(0, 500));
      await page.waitForTimeout(200);
      const backToTop = page.locator(".md-top").first();
      await backToTop.waitFor({ state: "visible" });
      await backToTop.hover();
      await measureElement(backToTop, "back_to_top", "hover");
      await page.mouse.move(2, 2);
      await backToTop.focus();
      await measureElement(backToTop, "back_to_top", "focus");

      // 2. Dynamic /docs/skills/ page using user_docs/assets/styles.css.
      await page.goto(`${baseUrl}/docs/skills/`, { waitUntil: "load" });
      await page.evaluate(m => {
        document.documentElement.setAttribute("data-color-mode", m);
      }, colorMode);
      await page.waitForTimeout(100);
      const dynLoc = page.locator("main a[href]").first();
      await dynLoc.waitFor();
      const dynRes = await dynLoc.evaluate(
        (el, { fb, helper }) => {
          eval(helper);
          const st = getComputedStyle(el);
          const bg = effectiveBackground(el, fb);
          const fg = composite(parseRgb(st.color), bg);
          return {
            text: el.textContent?.trim() || "",
            color: st.color,
            ratio: contrastRatio(fg, bg),
          };
        },
        { fb: fallbackRgb, helper: HELPER_SCRIPT },
      );
      assert.ok(
        dynRes.ratio >= 4.5,
        `Dynamic docs [${colorMode}] link (${dynRes.text}) contrast ${dynRes.ratio.toFixed(2)}:1 < 4.5:1 (color=${dynRes.color})`,
      );
      results[colorMode].dynamic_skills_link = Number(dynRes.ratio.toFixed(2));
    }

    console.log(JSON.stringify({ ok: true, mode, results }));
  } finally {
    await browser.close();
  }
}

async function main() {
  if (mode === "onboarding-disabled") {
    await runOnboardingDisabled(target);
  } else if (mode === "docs-links") {
    await runDocsLinks(target);
  } else {
    throw new Error(`Unknown mode: ${mode}`);
  }
}

main().catch(err => {
  console.error(err);
  process.exitCode = 1;
});
