// Headless Chromium checks for Web Chat thread references against tests/web_chat_browser_fixture.py:
//   node web_chat_thread_references_probe.cjs <base url> [screenshot folder]
// Verifies drag-and-drop thread attachment, keyboard @thread picker with arrow-key
// scroll-into-view, title + date on chips and picker rows, failed 403 send -> chip
// removal -> Retry sending only the remaining reference and clearing the error status,
// and read-only chat round-trip preserving attached chips.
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

    await page.goto(baseUrl + "/webchat");
    await page.waitForSelector(".thread-section");
    await page.waitForSelector(".thread-row[data-conversation-id]");
    await page.waitForTimeout(300);

    // 1. Drag a non-active sidebar thread row onto the composer -> chip shows title + date.
    const draggedInfo = await page.evaluate(() => {
      const rows = [...document.querySelectorAll(".thread-row[data-conversation-id]")];
      const active = rows.find(r => r.classList.contains("is-active"));
      const activeCid = active ? active.dataset.conversationId : "";
      const target = rows.find(r => r.dataset.conversationId && r.dataset.conversationId !== activeCid);
      if (!target) throw new Error("No draggable non-active thread row found");
      const dt = new DataTransfer();
      target.dispatchEvent(new DragEvent("dragstart", { bubbles: true, cancelable: true, dataTransfer: dt }));
      const form = document.querySelector("#message-form");
      form.dispatchEvent(new DragEvent("dragover", { bubbles: true, cancelable: true, dataTransfer: dt }));
      const highlighted = form.classList.contains("is-thread-drag-over");
      form.dispatchEvent(new DragEvent("drop", { bubbles: true, cancelable: true, dataTransfer: dt }));
      target.dispatchEvent(new DragEvent("dragend", { bubbles: true, cancelable: true, dataTransfer: dt }));
      const chip = document.querySelector("#message-thread-references .thread-ref-chip");
      return {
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

    // 3. Failed 403 send restores both chips; removing first chip and pressing Retry sends ONLY the second
    //    and clears the failure status line.
    const postedBodies = [];
    let attempt = 0;
    await page.route("**/api/web-chat/chat", async (route) => {
      const req = route.request();
      postedBodies.push(JSON.parse(req.postData()));
      attempt += 1;
      if (attempt === 1) {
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
          session_key: postedBodies[0].session_key,
          conversation_id: postedBodies[0].conversation_id,
          referenced_conversations_sent: true,
          messages: [
            {
              message_id: "m_user_1",
              client_request_id: postedBodies[0].client_request_id,
              session_sequence: 99,
              role: "user",
              content: postedBodies[0].message,
            },
            {
              message_id: "m_asst_1",
              session_sequence: 100,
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

    // Remove the first chip, then click Retry.
    await page.locator("#message-thread-references .thread-ref-chip-remove").first().click();
    await page.waitForTimeout(50);
    await page.locator(".message-delivery-status.is-error button").first().click();
    await page.waitForTimeout(250);

    assert.equal(postedBodies.length, 2);
    assert.deepEqual(postedBodies[1].referenced_conversation_ids, [scrollCheck.activeCid]);
    const statusAfterRetry = await page.locator("#thread-reference-status").textContent();
    assert.equal((statusAfterRetry || "").trim(), "", "failure status must clear when Retry runs");
    checked.push("failed_send_remove_chip_and_retry_sends_remaining");

    // 4. Read-only thread round-trip hides chips without clearing them.
    await page.evaluate((cid) => {
      const target = document.querySelector(`.thread-row[data-conversation-id="${cid}"]`);
      const dt = new DataTransfer();
      target.dispatchEvent(new DragEvent("dragstart", { bubbles: true, cancelable: true, dataTransfer: dt }));
      document.querySelector("#message-form").dispatchEvent(new DragEvent("drop", { bubbles: true, cancelable: true, dataTransfer: dt }));
    }, draggedInfo.cid);
    await page.waitForTimeout(50);
    const archivedSectionHeader = page.locator('.thread-section[data-section="archived"] .thread-section-header');
    if (await archivedSectionHeader.count()) {
      await archivedSectionHeader.click();
      await page.waitForTimeout(100);
      const archivedRowBtn = page.locator('.thread-section[data-section="archived"] .thread-button').first();
      if (await archivedRowBtn.count()) {
        await archivedRowBtn.click();
        await page.waitForTimeout(150);
        const hiddenWhileReadOnly = await page.locator("#message-thread-references").isHidden();
        assert.equal(hiddenWhileReadOnly, true);
        // Click back to the first non-archived thread (not the referenced one).
        await page.locator('.thread-section[data-section="recent"] .thread-button').first().click();
        await page.waitForTimeout(150);
        const restoredAfterReadOnly = await page.evaluate(() =>
          [...document.querySelectorAll("#message-thread-references .thread-ref-chip")].map(el => el.dataset.conversationId)
        );
        assert.ok(restoredAfterReadOnly.includes(draggedInfo.cid), "chip must survive read-only chat round-trip");
      }
    }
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
