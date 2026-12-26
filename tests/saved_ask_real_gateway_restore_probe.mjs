#!/usr/bin/env node
/**
 * Real-gateway Chromium probe verifying status-only Archive + Restore of a
 * saved Ask conversation page through the REAL aiohttp gateway routes
 * (`/api/web-chat/knowledge/pages/personal/<slug>/archive` and `/save`) in
 * both `/knowledge` and classic `/webchat?view=knowledge` (C05, C34, A6).
 *
 * Usage:
 *   node tests/saved_ask_real_gateway_restore_probe.mjs <base-url> <saved-slug> <user-token>
 */

import assert from "node:assert/strict";
import { createRequire } from "node:module";

const require = createRequire(import.meta.url);
const { chromium } = require("playwright");

const [baseUrl, savedSlug, userToken] = process.argv.slice(2);
if (!baseUrl || !savedSlug || !userToken) {
  throw new Error("Usage: saved_ask_real_gateway_restore_probe.mjs <base-url> <saved-slug> <user-token>");
}

async function main() {
  const browser = await chromium.launch({
    headless: true,
    ignoreDefaultArgs: ["--hide-scrollbars"],
  });
  const consoleErrors = [];
  const pageErrors = [];
  try {
    const context = await browser.newContext({ viewport: { width: 1280, height: 860 } });
    const page = await context.newPage();
    page.on("console", msg => {
      if (msg.type() === "error") consoleErrors.push(msg.text());
    });
    page.on("pageerror", err => pageErrors.push(String(err)));

    // Sign in through the real Web Chat auth endpoint inside the browser context.
    await page.goto(`${baseUrl}/webchat`, { waitUntil: "load" });
    const loginStatus = await page.evaluate(async token => {
      const resp = await fetch("/api/web-chat/auth", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        credentials: "same-origin",
        body: JSON.stringify({ token }),
      });
      return resp.status;
    }, userToken);
    assert.equal(loginStatus, 200, `Expected real gateway login 200, got ${loginStatus}`);
    // Clear expected pre-sign-in 401s logged when /webchat first loaded unauthenticated.
    consoleErrors.length = 0;

    // 1. Standalone /knowledge: Archive then status-only Restore through the real gateway.
    const savedUrl = `${baseUrl}/knowledge?space=personal&page=${encodeURIComponent(savedSlug)}`;
    await page.goto(savedUrl, { waitUntil: "load" });
    await page.waitForSelector('[data-testid="saved-ask-banner"]');
    await page.waitForSelector('[data-testid="saved-ask-meta-panel"]');
    assert.equal(await page.locator('[data-testid="edit-page-btn"]').count(), 0);
    assert.equal(await page.locator('[data-testid="design-panel-btn"]').count(), 0);
    const bodyBefore = await page.locator('[data-testid="article-body"]').innerText();
    assert.ok(bodyBefore.includes("real gateway restore"), `Unexpected saved body: ${bodyBefore}`);

    // #368: Keyboard Archive and status-only Restore through the real gateway restore focus and announce via live region.
    await page.locator('[data-testid="archive-page-btn"]').focus();
    await page.keyboard.press("Enter");
    await page.keyboard.press("Enter");
    await page.waitForSelector('[data-testid="restore-page-btn"]');
    assert.equal(
      await page.evaluate(() => document.activeElement?.getAttribute?.("data-testid") || ""),
      "restore-page-btn",
      "#368: real-gateway keyboard Archive must move focus to restore-page-btn",
    );
    assert.match(await page.locator('[data-testid="workspace-status-live"]').innerText(), /Archived "/);

    const restoreRespPromise = page.waitForResponse(
      resp =>
        resp.url().includes(`/api/web-chat/knowledge/pages/personal/${savedSlug}/save`) &&
        resp.request().method() === "POST",
    );
    await page.keyboard.press("Enter");
    const restoreResp = await restoreRespPromise;
    assert.equal(restoreResp.status(), 200, `Expected real gateway restore 200, got ${restoreResp.status()}`);
    await page.waitForSelector('[data-testid="archive-page-btn"]');
    assert.equal(
      await page.evaluate(() => document.activeElement?.getAttribute?.("data-testid") || ""),
      "archive-page-btn",
      "#368: real-gateway keyboard Restore must move focus to archive-page-btn",
    );
    assert.match(await page.locator('[data-testid="workspace-status-live"]').innerText(), /Restored "/);

    // Reload /knowledge to confirm persisted active + read-only state from real SQLite store.
    await page.reload({ waitUntil: "load" });
    await page.waitForSelector('[data-testid="saved-ask-banner"]');
    await page.waitForSelector('[data-testid="archive-page-btn"]');
    assert.equal(await page.locator('[data-testid="edit-page-btn"]').count(), 0);
    assert.equal(await page.locator('[data-testid="design-panel-btn"]').count(), 0);
    const bodyAfter = await page.locator('[data-testid="article-body"]').innerText();
    assert.equal(bodyAfter, bodyBefore);

    // 2. Classic /webchat?view=knowledge: Archive then status-only Restore through the real gateway.
    await page.goto(
      `${baseUrl}/webchat?view=knowledge&space=personal&page=${encodeURIComponent(`personal/${savedSlug}`)}`,
      { waitUntil: "load" },
    );
    await page.waitForFunction(() => {
      const el = document.querySelector("#knowledge-viewer");
      return Boolean(el && el.textContent.includes("Saved Ask conversation"));
    });
    const classicArchiveBtn = page.locator("#knowledge-viewer-tools button", { hasText: "Archive" });
    await classicArchiveBtn.click();
    await page.locator("#knowledge-viewer-tools button", { hasText: "Confirm archive" }).click();
    const classicRestoreBtn = page.locator("#knowledge-viewer-tools button", { hasText: "Restore" });
    await classicRestoreBtn.waitFor();

    const classicRestorePromise = page.waitForResponse(
      resp =>
        resp.url().includes(`/api/web-chat/knowledge/pages/personal/${savedSlug}/save`) &&
        resp.request().method() === "POST",
    );
    await classicRestoreBtn.click();
    const classicRestoreResp = await classicRestorePromise;
    assert.equal(
      classicRestoreResp.status(),
      200,
      `Expected classic real gateway restore 200, got ${classicRestoreResp.status()}`,
    );
    await page.locator("#knowledge-viewer-tools button", { hasText: "Archive" }).waitFor();
    assert.equal(
      await page.locator("#knowledge-viewer .knowledge-editor").count(),
      0,
      "Classic Restore of saved Ask page must not open the editor",
    );
    assert.equal(await page.locator("#knowledge-viewer-tools button", { hasText: "Edit" }).count(), 0);

    assert.deepEqual(consoleErrors, [], `Console errors: ${consoleErrors.join("; ")}`);
    assert.deepEqual(pageErrors, [], `Page errors: ${pageErrors.join("; ")}`);
    console.log(JSON.stringify({ ok: true, slug: savedSlug }));
  } finally {
    await browser.close();
  }
}

main().catch(err => {
  console.error(err);
  process.exitCode = 1;
});
