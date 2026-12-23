// Headless Chromium checks for Web Chat thread references against tests/web_chat_browser_fixture.py:
//   node web_chat_thread_references_probe.cjs <base url> [screenshot folder]
// Verifies drag-and-drop thread attachment, keyboard @thread picker with arrow-key
// scroll-into-view, title + date on chips and picker rows, failed 403 send -> chip
// removal (including while another thread is open) -> Retry sending only the remaining
// reference and clearing the error status, read-only saved-Ask round trips (both a
// different read-only thread and the referenced read-only thread itself), and
// pruning with a status notice when switching to a referenced writable thread.
const assert = require("node:assert/strict");
const { chromium } = require("playwright");

const SESSION_COOKIE = { name: "ua_web_chat_session", value: "dev-preview-session" };

async function run(baseUrl) {
  const browser = await chromium.launch();
  const checked = [];
  try {
    const context = await browser.newContext({ viewport: { width: 1280, height: 860 }, colorScheme: "dark" });
    await context.addCookies([{ ...SESSION_COOKIE, url: baseUrl }]);
    const page = await context.newPage();
    const errors = [];
    page.on("pageerror", error => errors.push(String(error)));

    // Tag two fixture sessions as saved-Ask (archived read-only) threads so the
    // Archived section is always present and exercised end-to-end in Chromium.
    await page.route("**/api/web-chat/sessions", async (route) => {
      if (route.request().method() !== "GET") {
        await route.continue();
        return;
      }
      const response = await route.fetch();
      const body = await response.json();
      if (body && Array.isArray(body.sessions)) {
        const candidates = body.sessions.filter(
          (row) => row && row.conversation_id && row.session_key !== "website:web-chat:dev" && !row.needs_you && !row.pinned,
        );
        const toArchive = candidates.slice(-2);
        toArchive.forEach((row, index) => {
          row.saved_knowledge_page = `personal/saved-ask-${index + 1}`;
          row.saved_knowledge_url = `/knowledge/personal/saved-ask-${index + 1}`;
          row.list_state = null;
          row.pinned = false;
          row.needs_you = null;
        });
      }
      await route.fulfill({
        status: response.status(),
        contentType: "application/json",
        body: JSON.stringify(body),
      });
    });

    await page.goto(baseUrl + "/webchat");
    await page.waitForSelector(".thread-section");
    await page.waitForSelector(".thread-row[data-conversation-id]");
    await page.waitForTimeout(300);

    // 1. Drag a non-active writable sidebar thread row onto the composer -> chip shows title + date.
    const draggedInfo = await page.evaluate(() => {
      const rows = [...document.querySelectorAll('.thread-section:not([data-section="archived"]) .thread-row[data-conversation-id]')];
      const active = rows.find(r => r.classList.contains("is-active"));
      const activeCid = active ? active.dataset.conversationId : "";
      const target = rows.find(r => r.dataset.conversationId && r.dataset.conversationId !== activeCid);
      if (!target) throw new Error("No draggable non-active writable thread row found");
      const dt = new DataTransfer();
      target.dispatchEvent(new DragEvent("dragstart", { bubbles: true, cancelable: true, dataTransfer: dt }));
      const form = document.querySelector("#message-form");
      form.dispatchEvent(new DragEvent("dragover", { bubbles: true, cancelable: true, dataTransfer: dt }));
      const highlighted = form.classList.contains("is-thread-drag-over");
      form.dispatchEvent(new DragEvent("drop", { bubbles: true, cancelable: true, dataTransfer: dt }));
      target.dispatchEvent(new DragEvent("dragend", { bubbles: true, cancelable: true, dataTransfer: dt }));
      const chip = document.querySelector("#message-thread-references .thread-ref-chip");
      return {
        activeCid,
        cid: target.dataset.conversationId,
        highlighted,
        chipCid: chip ? chip.dataset.conversationId : "",
        chipTitle: chip ? chip.querySelector(".thread-ref-chip-title")?.textContent : "",
        chipDate: chip ? chip.querySelector(".thread-ref-chip-date")?.textContent : "",
        removeLabel: chip ? chip.querySelector(".thread-ref-chip-remove")?.getAttribute("aria-label") : "",
      };
    });
    assert.equal(draggedInfo.highlighted, true);
    assert.equal(draggedInfo.chipCid, draggedInfo.cid);
    assert.ok(draggedInfo.chipTitle.length > 0);
    assert.ok(draggedInfo.chipDate.length > 0, "chip must display date/age");
    assert.ok(draggedInfo.removeLabel.includes(draggedInfo.chipDate), "remove aria-label must include date");
    checked.push("drag_drop_chip_with_title_and_date");

    // 2. Open @thread picker via keyboard '@', press ArrowUp to wrap to the last row,
    //    verify scroll-into-view inside the picker, and select via Enter.
    const input = page.locator("#message-input");
    await input.focus();
    await input.type("Compare with @");
    await page.waitForSelector("#thread-reference-picker:not([hidden]) .thread-reference-option");
    const optionCount = await page.locator("#thread-reference-picker .thread-reference-option").count();
    assert.ok(optionCount >= 2, `expected >= 2 picker options, got ${optionCount}`);
    await page.keyboard.press("ArrowUp");
    await page.waitForTimeout(100);
    const scrollCheck = await page.evaluate(() => {
      const list = document.querySelector("#thread-reference-picker");
      const active = list.querySelector(".thread-reference-option.is-active");
      const lBox = list.getBoundingClientRect();
      const aBox = active.getBoundingClientRect();
      return {
        activeCid: active.dataset.conversationId,
        hasDate: Boolean(active.querySelector(".thread-reference-option-date")?.textContent),
        inView: aBox.top >= lBox.top - 1 && aBox.bottom <= lBox.bottom + 1,
      };
    });
    assert.equal(scrollCheck.hasDate, true, "picker row must show date/age");
    assert.equal(scrollCheck.inView, true, "highlighted last option must scroll into view");
    await page.keyboard.press("Enter");
    await page.waitForTimeout(100);

    const chipsAfterPick = await page.evaluate(() =>
      [...document.querySelectorAll("#message-thread-references .thread-ref-chip")].map(el => el.dataset.conversationId)
    );
    assert.deepEqual(chipsAfterPick, [draggedInfo.cid, scrollCheck.activeCid]);
    const inputAfterPick = await input.inputValue();
    assert.equal(inputAfterPick.includes("@"), false, "@ trigger should be removed on pick");
    checked.push("keyboard_picker_scroll_into_view_and_select");

    // 3. Failed 403 send restores both chips; switching to another writable thread,
    //    removing the first chip there, returning, and pressing Retry sends ONLY the
    //    second reference and clears the failure status line.
    const postedBodies = [];
    let attempt = 0;
    await page.route("**/api/web-chat/chat", async (route) => {
      const req = route.request();
      const body = JSON.parse(req.postData());
      postedBodies.push(body);
      attempt += 1;
      if (attempt === 1 || attempt === 3) {
        await route.fulfill({
          status: 403,
          contentType: "application/json",
          body: JSON.stringify({ error: "You do not have permission to reference one or more selected conversations." }),
        });
        return;
      }
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({
          session_key: body.session_key,
          conversation_id: body.conversation_id,
          referenced_conversations_sent: true,
          messages: [
            {
              message_id: `m_user_${attempt}`,
              client_request_id: body.client_request_id,
              session_sequence: 90 + attempt * 2,
              role: "user",
              content: body.message,
            },
            {
              message_id: `m_asst_${attempt}`,
              session_sequence: 91 + attempt * 2,
              role: "assistant",
              content: "Compared.",
            },
          ],
        }),
      });
    });

    await page.locator('#message-form button[type="submit"]').click();
    await page.waitForSelector(".message-delivery-status.is-error button");
    await page.waitForTimeout(150);
    assert.deepEqual(postedBodies[0].referenced_conversation_ids, [draggedInfo.cid, scrollCheck.activeCid]);

    const restoredChips = await page.evaluate(() =>
      [...document.querySelectorAll("#message-thread-references .thread-ref-chip")].map(el => el.dataset.conversationId)
    );
    assert.deepEqual(restoredChips, [draggedInfo.cid, scrollCheck.activeCid]);

    // Switch to another non-referenced writable thread, remove the first chip there, then return and Retry.
    const otherWritableCid = await page.evaluate((excluded) => {
      const rows = [...document.querySelectorAll('.thread-section:not([data-section="archived"]) .thread-row[data-conversation-id]')];
      const other = rows.find(r => r.dataset.conversationId && !excluded.includes(r.dataset.conversationId));
      return other ? other.dataset.conversationId : "";
    }, [draggedInfo.activeCid, draggedInfo.cid, scrollCheck.activeCid]);
    assert.ok(otherWritableCid, "need a third writable thread to test cross-thread chip removal");
    await page.locator(`.thread-row[data-conversation-id="${otherWritableCid}"] .thread-button`).click();
    await page.waitForTimeout(100);
    await page.locator("#message-thread-references .thread-ref-chip-remove").first().click();
    await page.waitForTimeout(50);
    await page.locator(`.thread-row[data-conversation-id="${draggedInfo.activeCid}"] .thread-button`).click();
    await page.waitForTimeout(150);
    await page.locator(".message-delivery-status.is-error button").first().click();
    await page.waitForTimeout(250);

    assert.equal(postedBodies.length, 2);
    assert.deepEqual(postedBodies[1].referenced_conversation_ids, [scrollCheck.activeCid]);
    const statusAfterRetry = await page.locator("#thread-reference-status").textContent();
    assert.equal((statusAfterRetry || "").trim(), "", "failure status must clear when Retry runs");
    checked.push("failed_send_remove_chip_and_retry_sends_remaining");

    // 3b. Failed 403 send with two writable references -> opening the FIRST referenced writable
    //     chat auto-prunes its chip -> returning and pressing Retry sends ONLY the second ref.
    await page.evaluate((cids) => {
      const form = document.querySelector("#message-form");
      cids.forEach((cid) => {
        const target = document.querySelector(`.thread-row[data-conversation-id="${cid}"]`);
        const dt = new DataTransfer();
        target.dispatchEvent(new DragEvent("dragstart", { bubbles: true, cancelable: true, dataTransfer: dt }));
        form.dispatchEvent(new DragEvent("drop", { bubbles: true, cancelable: true, dataTransfer: dt }));
      });
    }, [draggedInfo.cid, otherWritableCid]);
    await input.focus();
    await input.fill("Compare after auto-prune");
    await page.locator('#message-form button[type="submit"]').click();
    await page.waitForSelector(".message-delivery-status.is-error button");
    await page.waitForTimeout(150);
    assert.deepEqual(postedBodies[2].referenced_conversation_ids, [draggedInfo.cid, otherWritableCid]);

    // Open the first referenced writable chat (auto-prunes draggedInfo.cid), then return and Retry.
    await page.locator(`.thread-row[data-conversation-id="${draggedInfo.cid}"] .thread-button`).click();
    await page.waitForTimeout(150);
    assert.match((await page.locator("#thread-reference-status").textContent()) || "", /Removed reference to the active conversation\./);
    await page.locator(`.thread-row[data-conversation-id="${draggedInfo.activeCid}"] .thread-button`).click();
    await page.waitForTimeout(150);
    await page.locator(".message-delivery-status.is-error button").first().click();
    await page.waitForTimeout(250);
    assert.equal(postedBodies.length, 4);
    assert.deepEqual(postedBodies[3].referenced_conversation_ids, [otherWritableCid]);
    checked.push("failed_send_auto_prune_on_open_updates_retry");

    // 4. Read-only saved-Ask round trips (both a DIFFERENT saved-Ask thread and the
    //    REFERENCED saved-Ask thread itself) hide chips while read-only and preserve
    //    every attached chip on return; switching to a referenced WRITABLE thread
    //    prunes that chip and displays a plain notice.
    const archivedSectionHeader = page.locator('.thread-section[data-section="archived"] .thread-section-header');
    assert.equal(await archivedSectionHeader.count(), 1, "Archived section must render");
    await archivedSectionHeader.click();
    await page.waitForTimeout(100);
    const archivedRows = page.locator('.thread-section[data-section="archived"] .thread-row[data-conversation-id]');
    const archivedCount = await archivedRows.count();
    assert.ok(archivedCount >= 2, `expected >= 2 archived saved-Ask threads, got ${archivedCount}`);
    const savedAsk1Cid = await archivedRows.nth(0).getAttribute("data-conversation-id");
    const savedAsk2Cid = await archivedRows.nth(1).getAttribute("data-conversation-id");
    assert.ok(savedAsk1Cid && savedAsk2Cid && savedAsk1Cid !== savedAsk2Cid);

    // Attach both a writable thread (draggedInfo.cid) and the first saved-Ask thread (savedAsk1Cid).
    await page.evaluate((cids) => {
      const form = document.querySelector("#message-form");
      cids.forEach((cid) => {
        const target = document.querySelector(`.thread-row[data-conversation-id="${cid}"]`);
        if (!target) throw new Error(`Missing sidebar row for ${cid}`);
        const dt = new DataTransfer();
        target.dispatchEvent(new DragEvent("dragstart", { bubbles: true, cancelable: true, dataTransfer: dt }));
        form.dispatchEvent(new DragEvent("drop", { bubbles: true, cancelable: true, dataTransfer: dt }));
      });
    }, [draggedInfo.cid, savedAsk1Cid]);
    await page.waitForTimeout(50);

    const readChips = () => page.evaluate(() =>
      [...document.querySelectorAll("#message-thread-references .thread-ref-chip")].map(el => el.dataset.conversationId)
    );
    assert.deepEqual(await readChips(), [draggedInfo.cid, savedAsk1Cid]);

    // 4a. Open a DIFFERENT saved-Ask thread -> chips hidden; return -> both chips intact.
    await archivedRows.nth(1).locator(".thread-button").click();
    await page.waitForTimeout(150);
    assert.equal(await page.locator("#message-thread-references").isHidden(), true);
    await page.locator(`.thread-row[data-conversation-id="${draggedInfo.activeCid}"] .thread-button`).click();
    await page.waitForTimeout(150);
    assert.equal(await page.locator("#message-thread-references").isHidden(), false);
    assert.deepEqual(await readChips(), [draggedInfo.cid, savedAsk1Cid]);

    // 4b. Open the REFERENCED saved-Ask thread itself -> chips hidden, NOT pruned; return -> both chips intact.
    await archivedRows.nth(0).locator(".thread-button").click();
    await page.waitForTimeout(150);
    assert.equal(await page.locator("#message-thread-references").isHidden(), true);
    await page.locator(`.thread-row[data-conversation-id="${draggedInfo.activeCid}"] .thread-button`).click();
    await page.waitForTimeout(150);
    assert.equal(await page.locator("#message-thread-references").isHidden(), false);
    assert.deepEqual(await readChips(), [draggedInfo.cid, savedAsk1Cid]);

    // 4c. Open the REFERENCED WRITABLE thread -> its chip IS pruned and a notice appears.
    await page.locator(`.thread-row[data-conversation-id="${draggedInfo.cid}"] .thread-button`).click();
    await page.waitForTimeout(150);
    assert.deepEqual(await readChips(), [savedAsk1Cid]);
    const pruneNotice = await page.locator("#thread-reference-status").textContent();
    assert.match(pruneNotice || "", /Removed reference to the active conversation\./);
    checked.push("readonly_roundtrip_preserves_chips");

    assert.deepEqual(errors, [], `unexpected page errors: ${errors.join("; ")}`);
    console.log(JSON.stringify(checked));
  } finally {
    await browser.close();
  }
}

run(process.argv[2]).catch(err => {
  console.error(err);
  process.exit(1);
});
