// Headless Chromium browser checks for Web Chat transcript sliding window,
// memory bounds, Jump to latest pill (with WCAG AA contrast & keyboard focus C17),
// pinned off-window [data-broker-frame] retention (C07b), C19 real-browser scroll/trim
// invariants, and >40-row sidebar section windowing (A4).
//
// Usage: node web_chat_transcript_window_probe.cjs <base url> [screenshot folder]
const assert = require("node:assert/strict");
const path = require("node:path");
const { chromium } = require("playwright");

const SESSION_COOKIE = { name: "ua_web_chat_session", value: "dev-preview-session" };
const LONG_SESSION = "website:web-chat:long-250";

const channel = value => {
  const v = value / 255;
  return v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4;
};
const luminance = ([r, g, b]) => 0.2126 * channel(r) + 0.7152 * channel(g) + 0.0722 * channel(b);
const contrast = (a, b) => {
  const [hi, lo] = [a, b].sort((x, y) => y - x);
  return (hi + 0.05) / (lo + 0.05);
};
function parseRgb(cssColor) {
  const parts = String(cssColor || "").match(/[\d.]+/g);
  assert.ok(parts && parts.length >= 3, `unparseable color: ${cssColor}`);
  return [Number(parts[0]), Number(parts[1]), Number(parts[2])];
}

function makeServerMessage(seq) {
  const role = seq % 2 === 0 ? "assistant" : "user";
  return {
    message_id: `msg-${seq}`,
    session_sequence: seq,
    event_sequence: seq,
    role,
    content: `Message #${seq}: detailed transcript entry used to verify sliding window bounds and anchor stability across long conversations.`,
    message_type: role === "user" ? "user_message" : "assistant_reply",
    message_level: "normal",
    created_at_utc: new Date(Date.UTC(2026, 11, 13, 0, 0, seq)).toISOString(),
  };
}

function buildPaginatedMessages(allMessages, beforeCursor) {
  const pageSize = 50;
  let endExclusive = allMessages.length;
  if (beforeCursor) {
    const match = /^cur_(\d+)$/.exec(beforeCursor);
    if (match) {
      const targetSeq = Number(match[1]);
      endExclusive = allMessages.findIndex(m => m.session_sequence >= targetSeq);
      if (endExclusive < 0) endExclusive = 0;
    }
  }
  const start = Math.max(0, endExclusive - pageSize);
  const page = allMessages.slice(start, endExclusive);
  const hasMore = start > 0;
  const nextCursor = hasMore && page.length ? `cur_${page[0].session_sequence}` : null;
  return { messages: page, before_cursor: nextCursor, has_more: hasMore };
}

function brokerCardHtml(parentOrigin) {
  return `<!doctype html>
<html data-card-parent-origin="${parentOrigin}">
<head><meta charset="utf-8"><style>body{margin:0;padding:12px;font-family:sans-serif;min-height:110px;}</style></head>
<body>
  <label for="draft-field">API Token</label>
  <input id="draft-field" type="text" value="" />
  <script>
    (function () {
      var origin = document.documentElement.getAttribute("data-card-parent-origin");
      var lastH = -1;
      function report() {
        var h = Math.ceil(document.body.getBoundingClientRect().height);
        if (!(h > 0) || h === lastH) return;
        lastH = h;
        window.parent.postMessage({ type: "ua-broker-card", height: h }, origin);
      }
      report();
      if (typeof ResizeObserver === "function") {
        new ResizeObserver(report).observe(document.body);
      }
    })();
  </script>
</body>
</html>`;
}

async function runTranscriptAndBrokerChecks(browser, baseUrl, shots) {
  const context = await browser.newContext({
    viewport: { width: 1280, height: 880 },
    colorScheme: "dark",
    reducedMotion: "reduce",
  });
  await context.addCookies([{ ...SESSION_COOKIE, url: baseUrl }]);
  await context.addInitScript(() => {
    window.__probeEventSources = [];
    window.EventSource = function MockEventSource(url) {
      this.url = url;
      this.readyState = 1;
      this.onopen = null;
      this.onmessage = null;
      this.onerror = null;
      this.addEventListener = () => {};
      this.removeEventListener = () => {};
      this.close = () => { this.readyState = 2; };
      window.__probeEventSources.push(this);
      setTimeout(() => { if (typeof this.onopen === "function") this.onopen({}); }, 0);
    };
  });

  const page = await context.newPage();
  const errors = [];
  page.on("pageerror", error => errors.push(String(error)));

  const allMessages = Array.from({ length: 250 }, (_, idx) => makeServerMessage(idx + 1));
  let brokerFrameLoads = 0;
  let extraLiveSeq = 250;
  let activeBrokerAction = null;

  const nowIso = new Date().toISOString();
  const sessionsPayload = {
    status: "ok",
    event_cursor: "evt-250",
    threads_revision: "rev-long-1",
    sessions: [
      {
        session_key: LONG_SESSION,
        conversation_id: "conv-long-250",
        session_alias: "Long 250-message thread",
        title: "Long 250-message thread",
        updated_at: nowIso,
        parallel_thread: true,
        pinned: false,
        list_state: "",
        needs_you: "",
        last_activity_at: nowIso,
        last_sequence: 250,
        last_message: { role: "assistant", text: "Message #250" },
      },
      ...Array.from({ length: 119 }, (_, idx) => ({
        session_key: `website:web-chat:recent-${idx + 1}`,
        conversation_id: `conv-recent-${idx + 1}`,
        session_alias: `Recent chat ${idx + 1}`,
        title: `Recent chat ${idx + 1}`,
        updated_at: new Date(Date.now() - (idx + 1) * 60000).toISOString(),
        parallel_thread: true,
        pinned: false,
        list_state: "",
        needs_you: "",
        last_activity_at: new Date(Date.now() - (idx + 1) * 60000).toISOString(),
        last_sequence: 1,
        last_message: { role: "assistant", text: `Summary ${idx + 1}` },
      })),
      ...Array.from({ length: 80 }, (_, idx) => ({
        session_key: `website:web-chat:dismissed-${idx + 1}`,
        conversation_id: `conv-dismissed-${idx + 1}`,
        session_alias: `Dismissed chat ${idx + 1}`,
        title: `Dismissed chat ${idx + 1}`,
        updated_at: new Date(Date.now() - (idx + 200) * 60000).toISOString(),
        parallel_thread: true,
        pinned: false,
        list_state: "dismissed",
        needs_you: "",
        last_activity_at: new Date(Date.now() - (idx + 200) * 60000).toISOString(),
        last_sequence: 1,
        last_message: { role: "assistant", text: `Archived ${idx + 1}` },
      })),
    ],
  };

  await page.route("**/preview-broker-card*", async route => {
    brokerFrameLoads += 1;
    await route.fulfill({
      status: 200,
      contentType: "text/html; charset=utf-8",
      body: brokerCardHtml(baseUrl),
    });
  });

  await page.route("**/api/web-chat/sessions", async route => {
    if (route.request().method() !== "GET") {
      await route.continue();
      return;
    }
    await route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify(sessionsPayload),
    });
  });

  await page.route("**/api/web-chat/sessions/*/messages*", async route => {
    const parsed = new URL(route.request().url());
    const before = parsed.searchParams.get("before") || "";
    const pageData = parsed.pathname.includes("long-250")
      ? buildPaginatedMessages(allMessages, before)
      : { messages: [makeServerMessage(1)], before_cursor: null, has_more: false };
    await route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({ status: "ok", ...pageData }),
    });
  });

  await page.route("**/api/web-chat/events?*", async route => {
    await route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({
        status: "ok",
        events: [],
        cursor: "evt-250",
        has_more: false,
        transient_actions: activeBrokerAction ? [activeBrokerAction] : [],
        thread_states: {
          threads_revision: "rev-long-1",
          busy_session_keys: [],
          open_request_session_keys: [],
          working: [],
          coordination: [],
        },
      }),
    });
  });

  await page.goto(baseUrl + "/webchat");
  await page.waitForSelector('#message-list [data-message-id="msg-250"]');

  // 1) Sidebar > 40 rows windowing checks (120 Recent, 80 Dismissed).
  const sidebarInitial = await page.evaluate(() => {
    const primary = document.querySelector(".thread-list-primary");
    const settled = document.querySelector(".thread-list-settled");
    const recentRows = primary.querySelector('.thread-section[data-section="recent"] .thread-section-rows');
    const recentCount = primary.querySelector('.thread-section[data-section="recent"] .thread-section-count');
    const dismissedSection = settled.querySelector('.thread-section[data-section="dismissed"]');
    const dismissedRows = dismissedSection.querySelector(".thread-section-rows");
    const dismissedCount = dismissedSection.querySelector(".thread-section-count");
    return {
      recentMounted: recentRows.querySelectorAll(".thread-row").length,
      recentCount: recentCount.textContent,
      dismissedMounted: dismissedRows.querySelectorAll(".thread-row").length,
      dismissedHidden: dismissedRows.hidden,
      dismissedCount: dismissedCount.textContent,
    };
  });
  assert.equal(sidebarInitial.recentCount, "120");
  assert.equal(sidebarInitial.recentMounted, 50);
  assert.equal(sidebarInitial.dismissedCount, "80");
  assert.equal(sidebarInitial.dismissedHidden, true);
  assert.equal(sidebarInitial.dismissedMounted, 0);

  // Expand Dismissed in place: mounts <= 50 rows and header keeps focus.
  await page.click('.thread-section[data-section="dismissed"] .thread-section-header');
  const dismissedExpanded = await page.evaluate(() => {
    const section = document.querySelector('.thread-section[data-section="dismissed"]');
    const header = section.querySelector(".thread-section-header");
    const rows = section.querySelector(".thread-section-rows");
    return {
      mounted: rows.querySelectorAll(".thread-row").length,
      hidden: rows.hidden,
      headerFocused: document.activeElement === header,
    };
  });
  assert.equal(dismissedExpanded.hidden, false);
  assert.equal(dismissedExpanded.mounted, 50);
  assert.equal(dismissedExpanded.headerFocused, true);

  // Scroll down inside .thread-list-primary -> slides Recent window by 25 while staying <= 50 mounted.
  const sidebarAfterSlide = await page.evaluate(async () => {
    const primary = document.querySelector(".thread-list-primary");
    primary.scrollTop = primary.scrollHeight - primary.clientHeight - 40;
    primary.dispatchEvent(new Event("scroll"));
    await new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)));
    const recentRows = primary.querySelector('.thread-section[data-section="recent"] .thread-section-rows');
    return {
      start: Number(recentRows.dataset.windowStart),
      end: Number(recentRows.dataset.windowEnd),
      mounted: recentRows.querySelectorAll(".thread-row").length,
    };
  });
  assert.equal(sidebarAfterSlide.start, 25);
  assert.equal(sidebarAfterSlide.end, 75);
  assert.equal(sidebarAfterSlide.mounted, 50);

  // 2) Inject a live same-origin broker frame at seq 248 and type into its input (C07b).
  activeBrokerAction = {
    session_key: LONG_SESSION,
    kind: "tool_setup",
    item_id: "tool_setup:broker-probe",
    request_id: "broker-probe",
    correlation_id: "broker-probe",
    session_sequence: 248,
    created_at_utc: nowIso,
    content: "Store your API token.\nSent directly to the secure broker.",
    action: {
      label: "Store API token",
      url: `${baseUrl}/preview-broker-card`,
      frame_url: `${baseUrl}/preview-broker-card?view=card`,
      expires_at_utc: new Date(Date.now() + 15 * 60 * 1000).toISOString(),
    },
  };
  await page.waitForFunction(() =>
    window.__probeEventSources.some(
      es => String(es.url || "").includes("/api/web-chat/events/stream") && typeof es.onmessage === "function",
    ),
  );
  await page.evaluate(action => {
    const es = window.__probeEventSources.findLast(
      item => String(item.url || "").includes("/api/web-chat/events/stream") && typeof item.onmessage === "function",
    );
    es.onmessage({
      data: JSON.stringify({
        status: "ok",
        messages: [],
        next_cursor: "evt-250",
        has_more: false,
        transient_actions: [action],
        threads_revision: "rev-long-1",
        busy_session_keys: [],
        open_request_session_keys: [],
        working: [],
        coordination: [],
      }),
    });
  }, activeBrokerAction);

  await page.waitForSelector('[data-broker-frame][data-item-id="tool_setup:broker-probe"] iframe');
  const brokerFrameLocator = page.frameLocator('[data-broker-frame][data-item-id="tool_setup:broker-probe"] iframe');
  await brokerFrameLocator.locator("#draft-field").fill("typed-secret-value");
  await page.evaluate(() => {
    const card = document.querySelector('[data-broker-frame][data-item-id="tool_setup:broker-probe"]');
    card.__sameCardNode = true;
  });
  const initialBrokerHeight = await page.evaluate(() => {
    const iframe = document.querySelector('[data-broker-frame][data-item-id="tool_setup:broker-probe"] iframe');
    return iframe.getBoundingClientRect().height;
  });
  assert.ok(initialBrokerHeight >= 64, `initial broker frame height ${initialBrokerHeight}`);
  assert.equal(brokerFrameLoads, 1);

  // 3) Scroll up across all 5 pages (250 messages): DOM stays <= 60, prepend never trims (C19), zero scroll jump.
  let maxMountedObserved = 0;
  let scrollUpJumpMax = 0;
  for (let step = 0; step < 12; step += 1) {
    const before = await page.evaluate(() => {
      const list = document.getElementById("message-list");
      const listTop = list.getBoundingClientRect().top;
      const rows = Array.from(list.querySelectorAll("[data-message-id]"));
      const firstVisible = rows.find(r => r.getBoundingClientRect().bottom > listTop);
      return {
        scrollTop: list.scrollTop,
        anchorId: firstVisible ? firstVisible.getAttribute("data-message-id") : "",
        anchorOffset: firstVisible ? firstVisible.getBoundingClientRect().top - listTop : 0,
        windowStart: Number(list.getAttribute("data-window-start") || 0),
        windowTotal: Number(list.getAttribute("data-window-total") || 0),
      };
    });
    if (before.windowStart === 0 && before.windowTotal >= 250) {
      break;
    }
    // Move near the top edge (scrollTop = 80px <= 240px) to trigger slide-up or loadEarlierHistory.
    const nextAnchorBefore = await page.evaluate(async () => {
      const list = document.getElementById("message-list");
      list.scrollTop = Math.min(80, Math.max(0, list.scrollTop - 10));
      const listTop = list.getBoundingClientRect().top;
      const rows = Array.from(list.querySelectorAll("[data-message-id]"));
      const firstVisible = rows.find(r => r.getBoundingClientRect().bottom > listTop);
      const snapshot = {
        anchorId: firstVisible ? firstVisible.getAttribute("data-message-id") : "",
        anchorOffset: firstVisible ? firstVisible.getBoundingClientRect().top - listTop : 0,
      };
      list.dispatchEvent(new Event("scroll"));
      await new Promise(r => setTimeout(r, 80));
      return snapshot;
    });
    const after = await page.evaluate(anchorId => {
      const list = document.getElementById("message-list");
      const listTop = list.getBoundingClientRect().top;
      const rows = Array.from(list.querySelectorAll("[data-message-id]"));
      const anchor = rows.find(r => r.getAttribute("data-message-id") === anchorId);
      return {
        mountedCount: rows.length,
        windowStart: Number(list.getAttribute("data-window-start") || 0),
        windowEnd: Number(list.getAttribute("data-window-end") || 0),
        windowTotal: Number(list.getAttribute("data-window-total") || 0),
        anchorFound: Boolean(anchor),
        anchorOffset: anchor ? anchor.getBoundingClientRect().top - listTop : null,
      };
    }, nextAnchorBefore.anchorId);
    maxMountedObserved = Math.max(maxMountedObserved, after.mountedCount);
    assert.ok(after.mountedCount <= 60, `mounted count ${after.mountedCount} exceeded 60 at step ${step}`);
    if (after.anchorFound && after.anchorOffset !== null) {
      const drift = Math.abs(after.anchorOffset - nextAnchorBefore.anchorOffset);
      scrollUpJumpMax = Math.max(scrollUpJumpMax, drift);
      assert.ok(drift <= 4, `scroll-up jump drift ${drift}px exceeded 4px at step ${step}`);
    }
  }
  const topState = await page.evaluate(() => {
    const list = document.getElementById("message-list");
    const card = list.querySelector('[data-broker-frame][data-item-id="tool_setup:broker-probe"]');
    return {
      windowStart: Number(list.getAttribute("data-window-start") || 0),
      windowEnd: Number(list.getAttribute("data-window-end") || 0),
      windowTotal: Number(list.getAttribute("data-window-total") || 0),
      mountedCount: list.querySelectorAll("[data-message-id]").length,
      cardStillAttached: Boolean(card && card.__sameCardNode),
      cardOffWindow: Boolean(card && card.classList.contains("broker-card-offwindow")),
      cardAriaHidden: card ? card.getAttribute("aria-hidden") : null,
      cardDisplay: card ? getComputedStyle(card).display : null,
      pillHidden: document.getElementById("jump-to-latest-button").hidden,
    };
  });
  assert.ok(topState.windowTotal >= 250, `all 250 messages loaded without prepend trim (got ${topState.windowTotal})`);
  assert.equal(topState.windowStart, 0);
  assert.ok(topState.mountedCount <= 60);
  assert.equal(topState.pillHidden, false, "Jump to latest pill shown when scrolled far back");
  // C07(b): broker frame stays attached off-window without reloading.
  assert.equal(topState.cardStillAttached, true, "same broker card node stayed mounted");
  assert.equal(topState.cardOffWindow, true, "off-window broker card marked .broker-card-offwindow");
  assert.equal(topState.cardAriaHidden, "true");
  assert.equal(topState.cardDisplay, "none");
  assert.equal(brokerFrameLoads, 1, "broker iframe must never reload while off-window");

  // 4) Slide down by 30 items smoothly with zero scroll jump.
  const downSlide = await page.evaluate(async () => {
    const list = document.getElementById("message-list");
    list.scrollTop = list.scrollHeight - list.clientHeight - 60;
    const listTop = list.getBoundingClientRect().top;
    const rows = Array.from(list.querySelectorAll("[data-message-id]"));
    const firstVisible = rows.find(r => r.getBoundingClientRect().bottom > listTop);
    const anchorId = firstVisible ? firstVisible.getAttribute("data-message-id") : "";
    const beforeOffset = firstVisible ? firstVisible.getBoundingClientRect().top - listTop : 0;
    list.dispatchEvent(new Event("scroll"));
    await new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)));
    const afterRows = Array.from(list.querySelectorAll("[data-message-id]"));
    const afterAnchor = afterRows.find(r => r.getAttribute("data-message-id") === anchorId);
    return {
      start: Number(list.getAttribute("data-window-start") || 0),
      end: Number(list.getAttribute("data-window-end") || 0),
      mountedCount: afterRows.length,
      drift: afterAnchor ? Math.abs(afterAnchor.getBoundingClientRect().top - listTop - beforeOffset) : 999,
    };
  });
  assert.ok(downSlide.start >= 30, `downward slide advanced start to ${downSlide.start}`);
  assert.ok(downSlide.mountedCount <= 60);
  assert.ok(downSlide.drift <= 4, `downward slide drift ${downSlide.drift}px`);

  // 5) Inject an unread reply while scrolled back -> pill notes unread reply; verify dark & light WCAG AA contrast.
  extraLiveSeq = 251;
  const reply251 = makeServerMessage(extraLiveSeq);
  reply251.role = "assistant";
  reply251.content = "Live reply #251 arrived while you were reading earlier messages.";
  allMessages.push(reply251);
  await page.evaluate(event => {
    const es = window.__probeEventSources.findLast(
      item => String(item.url || "").includes("/api/web-chat/events/stream") && typeof item.onmessage === "function",
    );
    es.onmessage({
      data: JSON.stringify({
        status: "ok",
        messages: [{ ...event, session_key: "website:web-chat:long-250", conversation_id: "conv-long-250" }],
        next_cursor: "evt-251",
        has_more: false,
        transient_actions: [],
        threads_revision: "rev-long-1",
        busy_session_keys: [],
        open_request_session_keys: [],
        working: [],
        coordination: [],
      }),
    });
  }, reply251);
  await page.waitForFunction(() => {
    const pill = document.getElementById("jump-to-latest-button");
    return pill && !pill.hidden && pill.classList.contains("has-unread");
  });

  const pillContrasts = {};
  for (const mode of ["dark", "light"]) {
    await page.evaluate(
      m => window.UAAppearance.preview({ ...window.UAAppearance.current(), mode: m }),
      mode,
    );
    await page.evaluate(() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r))));
    const styleInfo = await page.evaluate(() => {
      const pill = document.getElementById("jump-to-latest-button");
      const s = getComputedStyle(pill);
      return { color: s.color, bg: s.backgroundColor, text: pill.textContent.trim() };
    });
    const ratio = contrast(luminance(parseRgb(styleInfo.color)), luminance(parseRgb(styleInfo.bg)));
    assert.ok(ratio >= 4.5, `${mode} Jump to latest pill contrast ${ratio} < 4.5`);
    assert.match(styleInfo.text, /New reply/);
    pillContrasts[mode] = Math.round(ratio * 100) / 100;
    if (shots) {
      await page.screenshot({ path: path.join(shots, `transcript-window-pill-${mode}.png`) });
    }
  }

  // 6) Activate Jump to latest via keyboard Enter (C17, C19): snaps to newest 60,
  // trims RAM to <= 150+1 messages, hides pill, moves focus to #message-input, and
  // restores the broker frame with typed input & height intact (C07b).
  await page.focus("#jump-to-latest-button");
  await page.keyboard.press("Enter");
  await page.waitForFunction(() => {
    const pill = document.getElementById("jump-to-latest-button");
    return pill && pill.hidden && Boolean(document.querySelector('[data-message-id="msg-251"]'));
  });

  const afterJump = await page.evaluate(() => {
    const list = document.getElementById("message-list");
    const card = list.querySelector('[data-broker-frame][data-item-id="tool_setup:broker-probe"]');
    const iframe = card ? card.querySelector("iframe") : null;
    return {
      mountedCount: list.querySelectorAll("[data-message-id]").length,
      windowEnd: Number(list.getAttribute("data-window-end") || 0),
      windowTotal: Number(list.getAttribute("data-window-total") || 0),
      activeElementId: document.activeElement ? document.activeElement.id : "",
      hasEarlierButton: Boolean(list.querySelector(".history-load-earlier")),
      cardSameNode: Boolean(card && card.__sameCardNode),
      cardOffWindow: Boolean(card && card.classList.contains("broker-card-offwindow")),
      cardAriaHidden: card ? card.getAttribute("aria-hidden") : null,
      iframeHeight: iframe ? iframe.getBoundingClientRect().height : 0,
      iframeTabIndex: iframe ? iframe.tabIndex : -1,
    };
  });
  assert.ok(afterJump.mountedCount <= 60, `mounted count after jump ${afterJump.mountedCount}`);
  assert.ok(afterJump.windowTotal <= 152, `RAM trimmed after jump to ${afterJump.windowTotal}`);
  assert.equal(afterJump.hasEarlierButton, true, "hasMoreHistory restored after trim");
  assert.equal(afterJump.activeElementId, "message-input", "C17: keyboard activation moves focus to #message-input");
  // C07(b): broker frame returned to view without reload, typed value preserved, height valid, tabbable.
  assert.equal(afterJump.cardSameNode, true);
  assert.equal(afterJump.cardOffWindow, false);
  assert.equal(afterJump.cardAriaHidden, null);
  assert.ok(afterJump.iframeHeight >= 64, `restored broker frame height ${afterJump.iframeHeight}`);
  assert.equal(brokerFrameLoads, 1, "broker iframe still loaded exactly once");
  const preservedDraft = await brokerFrameLocator.locator("#draft-field").inputValue();
  assert.equal(preservedDraft, "typed-secret-value", "C07b: typed form draft survived off-window slide");

  // 7) Following latest past 150 messages trims in RAM and stays at bottom with <= 60 mounted items (C19).
  const liveBatch = [];
  for (let i = 0; i < 55; i += 1) {
    extraLiveSeq += 1;
    const liveMsg = makeServerMessage(extraLiveSeq);
    allMessages.push(liveMsg);
    liveBatch.push({ ...liveMsg, session_key: "website:web-chat:long-250", conversation_id: "conv-long-250" });
  }
  const latestSeq = extraLiveSeq;
  await page.evaluate(({ batch, cursor }) => {
    const es = window.__probeEventSources.findLast(
      item => String(item.url || "").includes("/api/web-chat/events/stream") && typeof item.onmessage === "function",
    );
    es.onmessage({
      data: JSON.stringify({
        status: "ok",
        messages: batch,
        next_cursor: cursor,
        has_more: false,
        transient_actions: [],
        threads_revision: "rev-long-1",
        busy_session_keys: [],
        open_request_session_keys: [],
        working: [],
        coordination: [],
      }),
    });
  }, { batch: liveBatch, cursor: `evt-${latestSeq}` });
  await page.waitForSelector(`[data-message-id="msg-${latestSeq}"]`);
  const followCheck = await page.evaluate(() => {
    const list = document.getElementById("message-list");
    return {
      mountedCount: list.querySelectorAll("[data-message-id]").length,
      windowTotal: Number(list.getAttribute("data-window-total") || 0),
      hasEarlierButton: Boolean(list.querySelector(".history-load-earlier")),
      distanceFromBottom: list.scrollHeight - list.scrollTop - list.clientHeight,
      pillHidden: document.getElementById("jump-to-latest-button").hidden,
    };
  });
  assert.ok(followCheck.mountedCount <= 60);
  assert.ok(followCheck.windowTotal <= 152, `C19: live growth past 150 trimmed in RAM (got ${followCheck.windowTotal})`);
  assert.equal(followCheck.hasEarlierButton, true, "C19: hasMoreHistory remains true after live-follow trim");
  assert.ok(followCheck.distanceFromBottom <= 48, `stayed at bottom (${followCheck.distanceFromBottom}px)`);
  assert.equal(followCheck.pillHidden, true);

  // 8) Manually sliding back up then sliding all the way down to the end resumes following latest and hides pill (C19).
  for (let step = 0; step < 3; step += 1) {
    await page.evaluate(async () => {
      const list = document.getElementById("message-list");
      list.scrollTop = 40;
      list.dispatchEvent(new Event("scroll"));
      await new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)));
    });
  }
  const midBack = await page.evaluate(() => ({
    pillHidden: document.getElementById("jump-to-latest-button").hidden,
    windowEnd: Number(document.getElementById("message-list").getAttribute("data-window-end") || 0),
    windowTotal: Number(document.getElementById("message-list").getAttribute("data-window-total") || 0),
  }));
  assert.equal(midBack.pillHidden, false, "pill shown after scrolling back up");
  for (let step = 0; step < 10; step += 1) {
    const done = await page.evaluate(async () => {
      const list = document.getElementById("message-list");
      list.scrollTop = list.scrollHeight;
      list.dispatchEvent(new Event("scroll"));
      await new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)));
      const end = Number(list.getAttribute("data-window-end") || 0);
      const total = Number(list.getAttribute("data-window-total") || 0);
      return end >= total && (list.scrollHeight - list.scrollTop - list.clientHeight) <= 48;
    });
    if (done) break;
  }
  const manualBottom = await page.evaluate(() => {
    const list = document.getElementById("message-list");
    return {
      windowEnd: Number(list.getAttribute("data-window-end") || 0),
      windowTotal: Number(list.getAttribute("data-window-total") || 0),
      mountedCount: list.querySelectorAll("[data-message-id]").length,
      distanceFromBottom: list.scrollHeight - list.scrollTop - list.clientHeight,
      pillHidden: document.getElementById("jump-to-latest-button").hidden,
    };
  });
  assert.equal(manualBottom.windowEnd, manualBottom.windowTotal, "C19: manual slide-down reached end of window");
  assert.ok(manualBottom.mountedCount <= 60);
  assert.ok(manualBottom.distanceFromBottom <= 48);
  assert.equal(manualBottom.pillHidden, true, "C19: reaching bottom manually hides Jump to latest pill");

  assert.deepEqual(errors, []);
  await context.close();
  return {
    ok: true,
    maxMountedObserved,
    scrollUpJumpMax: Math.round(scrollUpJumpMax * 100) / 100,
    downSlideDrift: Math.round(downSlide.drift * 100) / 100,
    brokerFrameLoads,
    preservedDraft,
    pillContrasts,
    sidebarInitial,
    sidebarAfterSlide,
    followCheck,
    manualBottom,
  };
}

async function main() {
  const [baseUrl, shots = ""] = process.argv.slice(2);
  assert.ok(baseUrl, "usage: node web_chat_transcript_window_probe.cjs <base url> [shots dir]");
  const browser = await chromium.launch({
    headless: true,
    ignoreDefaultArgs: ["--hide-scrollbars"],
  });
  try {
    const report = await runTranscriptAndBrokerChecks(browser, baseUrl, shots);
    console.log(JSON.stringify(report));
  } finally {
    await browser.close();
  }
}

main().catch(error => {
  console.error(error);
  process.exit(1);
});
