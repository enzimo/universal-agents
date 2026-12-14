#!/usr/bin/env node
/**
 * Real Chromium browser probe for the Knowledge Workspace TipTap visual editor
 * (C78–C91). Runs the built Knowledge app under a local stand-in API server
 * mirroring the gateway's Knowledge CSP (`website_support.py:_KNOWLEDGE_CSP`)
 * until the full A4 preview-server probe (`tests/knowledge_workspace_browser_probe.mjs`)
 * supersedes it.
 *
 * Usage:
 *   node tests/knowledge_editor_browser_probe.mjs [--bundle-dir /path/to/dist]
 */

import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import http from "node:http";
import { createRequire } from "node:module";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const require = createRequire(import.meta.url);
const { chromium } = require("playwright");

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const DEFAULT_BUNDLE_DIR = path.join(
  REPO_ROOT,
  "assistant_gateway",
  "onboarding_web",
  "assets",
  "knowledge_app",
);

const STRICT_CSP = [
  "default-src 'self'",
  "base-uri 'none'",
  "connect-src 'self'",
  "font-src 'self'",
  "form-action 'self'",
  "frame-src 'none'",
  "frame-ancestors 'none'",
  "img-src 'self' data: blob:",
  "object-src 'none'",
  "script-src 'self'",
  "style-src 'self' 'unsafe-inline'",
].join("; ");

const MIME_BY_EXT = {
  ".html": "text/html; charset=utf-8",
  ".js": "application/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".woff2": "font/woff2",
  ".txt": "text/plain; charset=utf-8",
  ".svg": "image/svg+xml",
  ".png": "image/png",
};

function parseArgs(argv) {
  let bundleDir = null;
  for (let i = 0; i < argv.length; i += 1) {
    if (argv[i] === "--bundle-dir" && argv[i + 1]) {
      bundleDir = path.resolve(argv[i + 1]);
      i += 1;
    }
  }
  return { bundleDir };
}

function resolveBundleDir(requestedDir) {
  if (requestedDir) {
    return { dir: requestedDir, cleanup: () => {} };
  }
  if (fs.existsSync(path.join(DEFAULT_BUNDLE_DIR, "index.html"))) {
    return { dir: DEFAULT_BUNDLE_DIR, cleanup: () => {} };
  }
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "ua-kb-editor-probe-"));
  execFileSync("npx", ["vite", "build", "--outDir", tmpDir], {
    cwd: path.join(REPO_ROOT, "knowledge_ui"),
    stdio: "pipe",
  });
  return {
    dir: tmpDir,
    cleanup: () => fs.rmSync(tmpDir, { recursive: true, force: true }),
  };
}

function createInitialPages() {
  return {
    "team/home": {
      space: "team",
      page: "home",
      title: "Team Home",
      summary: "Editor probe fixture",
      tags: ["probe"],
      revision: 1,
      status: "active",
      body: [
        "Intro with **bold word** and [[roadmap]] and $a+b$.",
        "",
        "The popups opening and",
        "closing (panel) and the",
        "intro's word.",
        "",
        "- List item line one",
        "  list item line two",
        "",
        "> Quote line one",
        "> quote line two",
        "",
        "> [!NOTE] Heads up",
        "> Callout line one",
        "> callout line two",
        "",
        "| Name | Role |",
        "| --- | --- |",
        "| Alice | Lead |",
        "| Bob | Ops |",
        "",
        "$$",
        "x = \\frac{1}{2}",
        "$$",
        "",
        "```mermaid",
        "graph TD",
        "  A[Start] --> B[End]",
        "```",
        "",
        "Last one.",
      ].join("\n"),
      updated_at: "2026-12-14T12:00:00Z",
    },
    "team/roadmap": {
      space: "team",
      page: "roadmap",
      title: "Roadmap",
      summary: "Upcoming plans",
      tags: ["plan"],
      revision: 1,
      status: "active",
      body: "Planned milestones.",
      updated_at: "2026-12-14T12:00:00Z",
    },
  };
}

function startStandInServer(bundleDir) {
  const pages = createInitialPages();
  const savedBodies = [];

  const server = http.createServer((req, res) => {
    const url = new URL(req.url || "/", "http://127.0.0.1");
    const pathname = url.pathname;

    const sendJson = (status, payload) => {
      const data = JSON.stringify(payload);
      res.writeHead(status, {
        "Content-Type": "application/json; charset=utf-8",
        "Cache-Control": "no-store",
      });
      res.end(data);
    };

    const readBody = () =>
      new Promise(resolve => {
        const chunks = [];
        req.on("data", c => chunks.push(c));
        req.on("end", () => {
          try {
            resolve(JSON.parse(Buffer.concat(chunks).toString("utf8") || "{}"));
          } catch {
            resolve({});
          }
        });
      });

    if (pathname === "/knowledge") {
      const indexPath = path.join(bundleDir, "index.html");
      const html = fs.readFileSync(indexPath);
      res.writeHead(200, {
        "Content-Type": "text/html; charset=utf-8",
        "Content-Security-Policy": STRICT_CSP,
        "Cache-Control": "no-store",
      });
      res.end(html);
      return;
    }

    if (pathname.startsWith("/knowledge-assets/")) {
      const rel = pathname.slice("/knowledge-assets/".length);
      const target = path.resolve(bundleDir, rel);
      if (!target.startsWith(path.resolve(bundleDir) + path.sep) || !fs.existsSync(target)) {
        res.writeHead(404);
        res.end("Not found");
        return;
      }
      const ext = path.extname(target).toLowerCase();
      res.writeHead(200, {
        "Content-Type": MIME_BY_EXT[ext] || "application/octet-stream",
        "Content-Security-Policy": STRICT_CSP,
        "Cache-Control": "no-store",
      });
      fs.createReadStream(target).pipe(res);
      return;
    }

    if (pathname === "/api/web-chat/session") {
      sendJson(200, {
        canonical_user_id: "person-1",
        display_name: "Ada",
        assistant_name: "Universal Agents",
        principal_kind: "person",
        user_bound: true,
        permanent_token_required: false,
        permission_csrf_token: "probe-csrf-token",
      });
      return;
    }

    if (pathname === "/api/web-chat/knowledge/access") {
      sendJson(200, { enabled: true });
      return;
    }

    if (pathname === "/api/web-chat/sessions") {
      sendJson(200, { sessions: [{ session_key: "sk-1" }] });
      return;
    }

    if (pathname === "/api/web-chat/knowledge/pages") {
      const space = url.searchParams.get("space") || "team";
      const list = Object.values(pages)
        .filter(p => p.space === space)
        .map(({ body: _b, ...meta }) => meta);
      sendJson(200, {
        pages: list,
        total: list.length,
        has_more: false,
      });
      return;
    }

    if (pathname === "/api/web-chat/knowledge/counts") {
      sendJson(200, { team_waiting: 0, personal_waiting: 0, waiting_total: 0 });
      return;
    }

    if (pathname === "/api/web-chat/knowledge/advance-approval") {
      sendJson(200, { on: true, available: true });
      return;
    }

    if (pathname === "/api/web-chat/knowledge/contributions") {
      sendJson(200, { contributions: [], total: 0 });
      return;
    }

    const saveMatch = /^\/api\/web-chat\/knowledge\/pages\/([^/]+)\/([^/]+)\/save$/.exec(pathname);
    if (saveMatch && req.method === "POST") {
      const space = decodeURIComponent(saveMatch[1]);
      const slug = decodeURIComponent(saveMatch[2]);
      const key = `${space}/${slug}`;
      readBody().then(payload => {
        const existing = pages[key] || {
          space,
          page: slug,
          revision: 0,
          status: "active",
        };
        const updated = {
          ...existing,
          title: payload.title ?? existing.title,
          summary: payload.summary ?? existing.summary,
          tags: payload.tags ?? existing.tags,
          body: payload.body ?? existing.body,
          revision: Number(existing.revision || 0) + 1,
          updated_at: "2026-12-14T12:05:00Z",
        };
        pages[key] = updated;
        savedBodies.push(updated.body);
        sendJson(200, { page: updated });
      });
      return;
    }

    const historyMatch = /^\/api\/web-chat\/knowledge\/pages\/([^/]+)\/([^/]+)\/history$/.exec(pathname);
    if (historyMatch && req.method === "GET") {
      sendJson(200, { revisions: [] });
      return;
    }

    const pageMatch = /^\/api\/web-chat\/knowledge\/pages\/([^/]+)\/([^/]+)$/.exec(pathname);
    if (pageMatch && req.method === "GET") {
      const space = decodeURIComponent(pageMatch[1]);
      const slug = decodeURIComponent(pageMatch[2]);
      const key = `${space}/${slug}`;
      const page = pages[key];
      if (!page) {
        sendJson(404, { error: "not_found", message: "Page not found" });
        return;
      }
      sendJson(200, { page, notes: [], backlinks: [] });
      return;
    }

    sendJson(404, { error: "not_found", path: pathname });
  });

  return new Promise(resolve => {
    server.listen(0, "127.0.0.1", () => {
      const addr = server.address();
      resolve({
        server,
        baseUrl: `http://127.0.0.1:${addr.port}`,
        pages,
        savedBodies,
      });
    });
  });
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

async function main() {
  const { bundleDir: requestedDir } = parseArgs(process.argv.slice(2));
  const { dir: bundleDir, cleanup } = resolveBundleDir(requestedDir);
  const { server, baseUrl, pages, savedBodies } = await startStandInServer(bundleDir);
  const browser = await chromium.launch({ headless: true });

  const consoleErrors = [];
  const pageErrors = [];
  const cspViolations = [];
  const checks = [];

  try {
    const page = await browser.newPage({ viewport: { width: 1280, height: 900 } });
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

    await page.goto(`${baseUrl}/knowledge`, { waitUntil: "networkidle" });
    await page.waitForSelector('[data-testid="article-reader"]');
    await page.click('[data-testid="edit-page-btn"]');
    await page.waitForSelector('[data-testid="tiptap-editor-content"]');

    // --- C80: KaTeX layout classes inside editor formula previews ---
    const blockKatexCount = await page.locator('[data-testid="editor-math-block"] .katex').count();
    const inlineKatexCount = await page.locator('[data-testid="editor-math-inline"] .katex').count();
    const blockHasFrac = await page
      .locator('[data-testid="editor-math-block"] .mfrac, [data-testid="editor-math-block"] .frac-line')
      .count();
    assert.ok(blockKatexCount > 0, `Expected .katex inside editor math block, got ${blockKatexCount}`);
    assert.ok(inlineKatexCount > 0, `Expected .katex inside editor inline math, got ${inlineKatexCount}`);
    assert.ok(blockHasFrac > 0, "Expected KaTeX fraction layout inside editor math block");
    checks.push("C80: KaTeX layout classes rendered in editor block & inline formulas");

    // --- C82 & C86.3: Toolbar follows cursor & table controls + header '- Row' disabled ---
    const boldBtn = page.locator('.kb-ed-toolbar button[title="Bold"]');
    await placeCaretInText(page, "bold word", 2);
    await page.waitForTimeout(80);
    assert.equal(
      await boldBtn.evaluate(el => el.classList.contains("kb-btn-primary")),
      true,
      "Expected Bold toolbar button active when cursor is inside bold text",
    );

    const tableBar = page.locator('.kb-ed-table-bar');
    assert.equal(await tableBar.count(), 0, "Table controls should be hidden outside table");
    await page.locator('[data-testid="tiptap-editor-content"] th').first().click();
    await tableBar.waitFor({ state: "visible" });
    const delRowBtn = tableBar.locator("button", { hasText: "- Row" });
    assert.equal(
      await delRowBtn.isDisabled(),
      true,
      "Expected '- Row' disabled while cursor is in table header row",
    );
    await page.locator('[data-testid="tiptap-editor-content"] td').first().click();
    await page.waitForTimeout(80);
    assert.equal(
      await delRowBtn.isDisabled(),
      false,
      "Expected '- Row' enabled while cursor is in table body row",
    );
    // C91.4: Block insert buttons are disabled while cursor is inside a table cell.
    assert.equal(
      await page.locator('[role="toolbar"][aria-label="Markdown formatting"] button', { hasText: "Callout" }).isDisabled(),
      true,
      "Expected Callout toolbar button disabled inside a table cell",
    );
    assert.equal(
      await page.locator('[role="toolbar"][aria-label="Markdown formatting"] button', { hasText: "Table" }).isDisabled(),
      true,
      "Expected Table toolbar button disabled inside a table cell",
    );
    await placeCaretInText(page, "Last one.", 1);
    await page.waitForTimeout(80);
    assert.equal(await tableBar.count(), 0, "Table controls should disappear after clicking out of table");
    checks.push("C82/C86.3/C91.4: Toolbar tracks selection, table controls toggle, header '- Row' and table block inserts disabled");

    // --- C78: Typing into wrapped paragraph, wrapped list item, and wrapped quote preserves soft line ends ---
    const originalBody = pages["team/home"].body;
    await page.locator('[data-testid="tiptap-editor-content"]').click();
    await placeCaretInText(page, "popups", "popups".length);
    await page.keyboard.type("X");
    await placeCaretInText(page, "List item", "List item".length);
    await page.keyboard.type("Y");
    await placeCaretInText(page, "Quote line", "Quote line".length);
    await page.keyboard.type("Z");

    await page.click('[data-testid="save-page-btn"]');
    await page.waitForSelector('[data-testid="article-reader"]');
    const savedAfterC78 = savedBodies[savedBodies.length - 1];
    const expectedAfterC78 = originalBody
      .replace("popups", "popupsX")
      .replace("List item", "List itemY")
      .replace("Quote line", "Quote lineZ");
    assert.equal(savedAfterC78, expectedAfterC78, "Wrapped paragraph/list/quote edit altered line ends!");
    assert.equal(savedAfterC78.includes("\\\n"), false, "Found unintended hard line break backslash!");
    checks.push("C78: Wrapped paragraph, list item, and quote saved with exact soft line ends");

    // Re-open editor for C79, C81, C83, C86 checks.
    await page.click('[data-testid="edit-page-btn"]');
    await page.waitForSelector('[data-testid="tiptap-editor-content"]');

    // --- C79: Caret stays in place in source fields when typing slowly mid-string ---
    // 1. Mermaid diagram source: change 'TD' -> 'LR'
    await page.locator('[data-testid="editor-mermaid-block"] button', { hasText: "Edit source" }).click();
    const mermaidArea = page.locator('textarea[aria-label="Mermaid diagram source"]');
    await mermaidArea.click();
    await mermaidArea.evaluate(el => el.setSelectionRange(8, 8)); // right after "graph TD"
    await page.keyboard.press("Backspace");
    await page.waitForTimeout(120);
    await page.keyboard.press("Backspace");
    await page.waitForTimeout(120);
    await page.keyboard.type("LR", { delay: 120 });
    assert.equal(
      await mermaidArea.inputValue(),
      "graph LR\n  A[Start] --> B[End]",
      "Mermaid source caret jumped during mid-string edit",
    );

    // 2. Block LaTeX formula: insert 'yy' at position 1
    await page.locator('[data-testid="editor-math-block"] button', { hasText: "Edit LaTeX" }).click();
    const mathBlockArea = page.locator('textarea[aria-label="Block LaTeX source"]');
    await mathBlockArea.click();
    await mathBlockArea.evaluate(el => el.setSelectionRange(1, 1));
    await page.keyboard.type("yy", { delay: 120 });
    assert.equal(
      await mathBlockArea.inputValue(),
      "xyy = \\frac{1}{2}",
      "Block math caret jumped during mid-string edit",
    );

    // 3. Inline LaTeX formula: insert 'qq' at position 1
    await page.locator('[data-testid="editor-math-inline"]').first().click();
    const mathInlineInput = page.locator('input[aria-label="Inline LaTeX formula"]');
    await mathInlineInput.evaluate(el => el.setSelectionRange(1, 1));
    await page.keyboard.type("qq", { delay: 120 });
    assert.equal(
      await mathInlineInput.inputValue(),
      "aqq+b",
      "Inline math caret jumped during mid-string edit",
    );
    await page.keyboard.press("Enter");

    // 4. Callout title: insert 'AB' at position 0
    const calloutInput = page.locator('input[aria-label="Optional callout heading"]');
    await calloutInput.click();
    await calloutInput.evaluate(el => el.setSelectionRange(0, 0));
    await page.keyboard.type("AB", { delay: 120 });
    assert.equal(
      await calloutInput.inputValue(),
      "ABHeads up",
      "Callout title caret jumped during mid-string edit",
    );

    // 5. Wikilink target: insert 'my-' at position 0
    await page.locator('[data-testid="editor-wikilink"]').first().click();
    const wikiTargetInput = page.locator('input[aria-label="Wikilink target page"]');
    await wikiTargetInput.evaluate(el => el.setSelectionRange(0, 0));
    await page.keyboard.type("my-", { delay: 120 });
    assert.equal(
      await wikiTargetInput.inputValue(),
      "my-roadmap",
      "Wikilink target caret jumped during mid-string edit",
    );
    await page.keyboard.press("Enter");
    checks.push("C79: Mid-string typing kept caret stable across all 5 source fields");

    // Save C79 edits so editor starts clean for C81 test.
    await page.click('[data-testid="save-page-btn"]');
    await page.waitForSelector('[data-testid="article-reader"]');
    await page.click('[data-testid="edit-page-btn"]');
    await page.waitForSelector('[data-testid="tiptap-editor-content"]');

    // --- C81: Refused edit marks draft dirty (Cancel asks), shows Undo button, and recovers ---
    await page.locator('[data-testid="tiptap-editor-content"]').click();
    await selectSubstringInEditor(page, "Last one.", ".");
    await page.keyboard.press("Control+b");
    await page.waitForSelector('[data-testid="codec-error-banner"]');
    const errText = await page.locator('[data-testid="codec-error-banner"]').innerText();
    assert.ok(errText.includes("Undo"), `Expected Undo guidance in refusal banner: ${errText}`);
    assert.equal(
      errText.includes("Switch to Raw Markdown"),
      false,
      `Refusal banner should not direct user to blocked Raw Markdown switch: ${errText}`,
    );

    // Click Cancel -> must prompt window.confirm because refused visual edit counts as dirty!
    let confirmPrompted = false;
    page.once("dialog", async dialog => {
      confirmPrompted = true;
      await dialog.dismiss();
    });
    await page.locator('[data-testid="page-editor"] button', { hasText: "Cancel" }).click();
    await page.waitForTimeout(80);
    assert.equal(confirmPrompted, true, "Cancel closed refused visual edit without asking!");

    // Click Undo button in banner -> refusal clears and editor is back in sync.
    await page.click('[data-testid="codec-error-undo-btn"]');
    await page.waitForSelector('[data-testid="codec-error-banner"]', { state: "detached" });
    checks.push("C81: Refused edit keeps Cancel confirmation active and recovers via Undo button");

    // --- C83/C88/C89: Typed [[home]], $x^2$, safe prices & stars, pasted Markdown and spreadsheet table ---
    await placeCaretInText(page, "Last one.", "Last one.".length);
    await page.keyboard.press("Enter");
    await page.keyboard.type("See [[home]] and $x^2$ and 2 * 3 * 4 and costs $5-$10 and 2 ** 3 ** 4");
    await page.keyboard.press("Enter");

    // Dispatch a real plain-text ClipboardEvent containing Markdown blocks.
    await page.evaluate(() => {
      const target = document.querySelector('[data-testid="tiptap-editor-content"]');
      const dt = new DataTransfer();
      dt.setData("text/plain", "# Pasted heading\n\n- [[roadmap]]");
      const evt = new ClipboardEvent("paste", {
        clipboardData: dt,
        bubbles: true,
        cancelable: true,
      });
      target.dispatchEvent(evt);
    });
    await page.keyboard.press("Enter");
    await page.keyboard.press("Enter");

    // Dispatch a real HTML ClipboardEvent containing a headerless spreadsheet table (C89).
    await page.evaluate(() => {
      const target = document.querySelector('[data-testid="tiptap-editor-content"]');
      const dt = new DataTransfer();
      dt.setData(
        "text/html",
        "<table><tr><td>Name</td><td>Role</td></tr><tr><td>Ann</td><td>Lead</td></tr></table>",
      );
      dt.setData("text/plain", "Name\tRole\nAnn\tLead");
      const evt = new ClipboardEvent("paste", {
        clipboardData: dt,
        bubbles: true,
        cancelable: true,
      });
      target.dispatchEvent(evt);
    });
    await page.waitForTimeout(350);

    await page.click('[data-testid="save-page-btn"]');
    await page.waitForSelector('[data-testid="article-reader"]');
    const savedAfterC83 = savedBodies[savedBodies.length - 1];
    assert.ok(
      savedAfterC83.includes("See [[home]] and $x^2$ and 2 * 3 * 4 and costs $5-$10 and 2 ** 3 ** 4"),
      `Expected typed [[home]], $x^2$, prices, and stars intact; got:\n${savedAfterC83}`,
    );
    assert.ok(
      savedAfterC83.includes("# Pasted heading\n\n- [[roadmap]]"),
      `Expected pasted Markdown heading and list intact; got:\n${savedAfterC83}`,
    );
    assert.ok(
      savedAfterC83.includes("| Name | Role |\n| --- | --- |\n| Ann | Lead |"),
      `Expected pasted spreadsheet table promoted and saved; got:\n${savedAfterC83}`,
    );
    checks.push("C83/C88/C89: Typed [[home]], $x^2$, $5-$10, 2 ** 3 ** 4, pasted Markdown, and spreadsheet table saved cleanly");

    // --- C92/C93/C94: Cell paste in table, <caption> table, Docs multi-paragraph cell, `---` in cell, math prose + Enter, paste notice clearing ---
    await page.click('[data-testid="edit-page-btn"]');
    await page.waitForSelector('[data-testid="tiptap-editor-content"]');

    // 1. C92: Paste 2 spreadsheet cells into Bob's cell -> overwrites row to `| X | Y |` with no notice.
    await page.locator('[data-testid="tiptap-editor-content"] td', { hasText: "Bob" }).click();
    await page.waitForTimeout(50);
    await page.evaluate(() => {
      const target = document.querySelector('[data-testid="tiptap-editor-content"]');
      const dt = new DataTransfer();
      dt.setData("text/html", "<table><tr><td>X</td><td>Y</td></tr></table>");
      dt.setData("text/plain", "X\tY");
      target.dispatchEvent(new ClipboardEvent("paste", { clipboardData: dt, bubbles: true, cancelable: true }));
    });
    await page.waitForTimeout(80);
    assert.equal(await page.locator('[data-testid="fidelity-notice-banner"]').count(), 0);

    // 2. C94.2: Typing `---` in a table cell stays literal `---` and does not split the table.
    await placeCaretInText(page, "Lead", 0);
    await page.keyboard.type("--- ");

    // 3. C92 + C93 + C94.3 + C94.4: Caption table, Docs multi-paragraph cell, math prose + Enter, and notice clearing.
    await placeCaretInText(page, "Last one.", "Last one.".length);
    await page.keyboard.press("Enter");
    await page.keyboard.type("an $n$-dimensional ratio $a$/$b$ and see $x^2$");
    await page.keyboard.press("Enter");

    // Trigger fallback paste notice via unsaveable inline HTML, then verify an immediate valid paste clears it (C94.4).
    await page.keyboard.type("Guard");
    await page.evaluate(() => {
      const target = document.querySelector('[data-testid="tiptap-editor-content"]');
      const dt = new DataTransfer();
      dt.setData("text/html", "<strong>.</strong>");
      dt.setData("text/plain", ".");
      target.dispatchEvent(new ClipboardEvent("paste", { clipboardData: dt, bubbles: true, cancelable: true }));
    });
    await page.waitForSelector('[data-testid="fidelity-notice-banner"]');
    await page.evaluate(() => {
      const target = document.querySelector('[data-testid="tiptap-editor-content"]');
      const dt = new DataTransfer();
      dt.setData("text/html", "<em>ok</em>");
      dt.setData("text/plain", "ok");
      target.dispatchEvent(new ClipboardEvent("paste", { clipboardData: dt, bubbles: true, cancelable: true }));
    });
    await page.waitForSelector('[data-testid="fidelity-notice-banner"]', { state: "detached" });

    await page.keyboard.press("Enter");
    await page.evaluate(() => {
      const target = document.querySelector('[data-testid="tiptap-editor-content"]');
      const dt = new DataTransfer();
      dt.setData(
        "text/html",
        "<table><caption>Population</caption><tbody><tr><th>City</th><th>People</th></tr><tr><td>A</td><td>10</td></tr></tbody></table>",
      );
      target.dispatchEvent(new ClipboardEvent("paste", { clipboardData: dt, bubbles: true, cancelable: true }));
    });
    await page.waitForTimeout(80);
    assert.equal(await page.locator('[data-testid="fidelity-notice-banner"]').count(), 0);

    await page.keyboard.press("Enter");
    await page.evaluate(() => {
      const target = document.querySelector('[data-testid="tiptap-editor-content"]');
      const dt = new DataTransfer();
      dt.setData(
        "text/html",
        "<table><tr><td><p>Who</p></td><td><p>Team</p></td></tr><tr><td><p>Ann</p><p>Smith</p></td><td><p>Core</p></td></tr></table>",
      );
      target.dispatchEvent(new ClipboardEvent("paste", { clipboardData: dt, bubbles: true, cancelable: true }));
    });
    await page.waitForTimeout(350);

    await page.click('[data-testid="save-page-btn"]');
    await page.waitForSelector('[data-testid="article-reader"]');
    const savedAfterC92 = savedBodies[savedBodies.length - 1];
    assert.ok(
      savedAfterC92.includes("| Alice | --- Lead |\n| X | Y |"),
      `Expected table cell paste and literal --- in cell; got:\n${savedAfterC92}`,
    );
    assert.ok(
      savedAfterC92.includes("an $n$-dimensional ratio $a$/$b$ and see $x^2$"),
      `Expected math prose and Enter-terminated $x^2$ preserved; got:\n${savedAfterC92}`,
    );
    assert.ok(
      savedAfterC92.includes("Population\n\n| City | People |\n| --- | --- |\n| A | 10 |"),
      `Expected caption table preserved; got:\n${savedAfterC92}`,
    );
    assert.ok(
      savedAfterC92.includes("| Who | Team |\n| --- | --- |\n| Ann Smith | Core |"),
      `Expected Docs multi-paragraph cell flattened without column shift; got:\n${savedAfterC92}`,
    );
    checks.push("C92/C93/C94: Table cell paste, caption table, multi-paragraph cells, literal --- in cell, math prose + Enter, and notice clear verified in Chromium");

    // --- C86.2 & C86.5: Slash menu near viewport bottom opens above; dark theme re-renders Mermaid ---
    await page.click('[data-testid="edit-page-btn"]');
    await page.waitForSelector('[data-testid="tiptap-editor-content"]');
    await page.setViewportSize({ width: 1280, height: 600 });
    await page.evaluate(() => window.scrollTo(0, document.body.scrollHeight));
    await placeCaretInText(page, "Pasted heading", "Pasted heading".length);
    await page.keyboard.press("Enter");
    await page.keyboard.type("/");
    await page.waitForSelector('[data-testid="slash-menu"]');
    const slashRect = await page.locator('[data-testid="slash-menu"]').boundingBox();
    assert.ok(slashRect, "Expected slash menu bounding box");
    assert.ok(
      slashRect.y + slashRect.height <= 620,
      `Expected slash menu visible inside 600px viewport, got bottom=${slashRect.y + slashRect.height}`,
    );
    await page.keyboard.press("Escape");

    // Switch theme to Ink while editor is open and verify Mermaid diagram re-renders for dark theme.
    await page.selectOption('[data-testid="theme-select"]', "ink");
    await page.waitForTimeout(400);
    const edgeColor = await page.evaluate(() => {
      const pathEl = document.querySelector(
        '[data-testid="editor-mermaid-block"] svg path.flowchart-link, [data-testid="editor-mermaid-block"] svg .edgePath path',
      );
      return pathEl ? getComputedStyle(pathEl).stroke : "";
    });
    assert.ok(edgeColor && edgeColor !== "rgb(0, 0, 0)", `Expected light Mermaid edge on Ink theme, got ${edgeColor}`);
    checks.push("C86.2/C86.5: Slash menu stays in viewport and editor Mermaid follows Ink theme");

    const pageCsp = await page.evaluate(() => window.__cspViolations || []);
    cspViolations.push(...pageCsp);

    assert.deepEqual(consoleErrors, [], `Console errors: ${consoleErrors.join("; ")}`);
    assert.deepEqual(pageErrors, [], `Page errors: ${pageErrors.join("; ")}`);
    assert.deepEqual(cspViolations, [], `CSP violations: ${cspViolations.join("; ")}`);

    console.log(JSON.stringify({ ok: true, checks }, null, 2));
  } finally {
    await browser.close();
    server.close();
    cleanup();
  }
}

main().catch(err => {
  console.error(err);
  process.exitCode = 1;
});
