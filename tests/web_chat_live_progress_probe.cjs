// Browser checks for Web Chat's Live Working Status bubble in headless Chromium (A4, C05, C20):
//   node web_chat_live_progress_probe.cjs <base url> [screenshot folder]
//
// Verifies in both diffuse light and dark metallic themes:
// - Dotted border, limited scrolling height, soft top fade, and WCAG AA contrast
//   (>= 4.5:1 text, >= 3:1 icons and dotted border) against actual rendered pixels.
// - Live steps and delegation progression (0/3 -> 1/3 -> 3/3).
// - C20(a): an interim message arriving while busy keeps the exact same bubble DOM node
//   mounted beneath it inside #message-list.
// - C20(b): 40+ sliding steps past the 30-step window stay auto-scrolled near bottom,
//   and scrolling up yields auto-follow without yanking the user back down.
// - Clean disappearance when the final reply arrives / thread goes idle.
// - Settings -> Appearance 'Live Working Status' toggle stops all /live-progress
//   requests immediately, persists across reload, makes zero PUT /api/web-chat/appearance
//   calls, and resumes immediately when switched back on.
// - Reduced-motion and data-ui-motion="off" stop the indicator pulse animation.
const assert = require("node:assert/strict");
const path = require("node:path");
const { chromium } = require("playwright");

const SESSION_COOKIE = { name: "ua_web_chat_session", value: "dev-preview-session" };
const ROW = key => `.thread-row[data-session-key="website:web-chat:${key}"]`;

const channel = value => {
  const v = value / 255;
  return v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4;
};
const luminance = ([r, g, b]) => 0.2126 * channel(r) + 0.7152 * channel(g) + 0.0722 * channel(b);
const contrast = (a, b) => {
  const [hi, lo] = [a, b].sort((x, y) => y - x);
  return (hi + 0.05) / (lo + 0.05);
};
const blendOver = ([fr, fg, fb, fa], [br, bg, bb]) => [
  fr * fa + br * (1 - fa),
  fg * fa + bg * (1 - fa),
  fb * fa + bb * (1 - fa),
];

function parseRgba(cssColor) {
  const parts = String(cssColor || "").match(/[\d.]+/g);
  assert.ok(parts && parts.length >= 3, `unparseable color: ${cssColor}`);
  return [
    Number(parts[0]),
    Number(parts[1]),
    Number(parts[2]),
    parts.length >= 4 ? Number(parts[3]) : 1,
  ];
}

async function readPixels(page, clip) {
  const png = await page.screenshot({ clip });
  return page.evaluate(async data => {
    const image = new Image();
    image.src = "data:image/png;base64," + data;
    await image.decode();
    const canvas = Object.assign(document.createElement("canvas"), {
      width: image.width,
      height: image.height,
    });
    const ctx = canvas.getContext("2d");
    ctx.drawImage(image, 0, 0);
    const bytes = ctx.getImageData(0, 0, image.width, image.height).data;
    const pixels = [];
    for (let i = 0; i < bytes.length; i += 4) {
      pixels.push([bytes[i], bytes[i + 1], bytes[i + 2]]);
    }
    return pixels;
  }, png.toString("base64"));
}

async function openChat(browser, baseUrl, scheme, options = {}) {
  const context = await browser.newContext({
    viewport: { width: 1280, height: 880 },
    colorScheme: scheme,
    reducedMotion: "reduce",
    ...options,
  });
  await context.addCookies([{ ...SESSION_COOKIE, url: baseUrl }]);
  const page = await context.newPage();
  const errors = [];
  page.on("pageerror", error => errors.push(String(error)));
  await page.goto(baseUrl + "/webchat");
  await page.waitForSelector(".thread-section");
  await page.evaluate(
    mode => window.UAAppearance.preview({ ...window.UAAppearance.current(), mode }),
    scheme,
  );
  await page.waitForSelector(".trail-tri.is-working");
  return { context, page, errors };
}

async function checkThemesAndContrast(browser, baseUrl, shots) {
  const summary = {};
  for (const scheme of ["light", "dark"]) {
    const { context, page, errors } = await openChat(browser, baseUrl, scheme);
    await page.click(ROW("vectors") + " .thread-button");
    await page.waitForSelector("[data-live-progress-bubble]");
    await page.waitForTimeout(250);

    const metrics = await page.evaluate(() => {
      const list = document.getElementById("message-list");
      const bubble = document.querySelector("[data-live-progress-bubble]");
      const viewport = bubble.querySelector("[data-live-progress-viewport]");
      const title = bubble.querySelector(".live-progress-title");
      const meta = bubble.querySelector(".live-progress-meta");
      const thinkingStep = bubble.querySelector(".live-progress-step.is-thinking");
      const normalStep = bubble.querySelector(".live-progress-step.is-step");
      const icon = bubble.querySelector(".live-progress-icon");
      const delRow = bubble.querySelector("[data-live-progress-delegation]");
      const delLabel = bubble.querySelector(".live-progress-delegation-label");
      const delCounter = bubble.querySelector(".live-progress-delegation-counter");
      const waitElapsed = bubble.querySelector("[data-live-progress-wait-elapsed]");
      const stepsList = bubble.querySelector("[data-live-progress-steps]");
      const dot = bubble.querySelector(".live-progress-indicator-dot");
      const bubbleBox = bubble.getBoundingClientRect();
      const delBox = delRow.getBoundingClientRect();
      const counterBox = delCounter.getBoundingClientRect();
      const s = el => getComputedStyle(el);
      return {
        isLastChild: list.lastElementChild === bubble,
        hasDataMessageId: bubble.hasAttribute("data-message-id"),
        borderStyle: s(bubble).borderTopStyle,
        borderColor: s(bubble).borderTopColor,
        bubbleBg: s(bubble).backgroundColor,
        titleColor: s(title).color,
        metaColor: s(meta).color,
        thinkingColor: s(thinkingStep).color,
        normalStepColor: s(normalStep).color,
        iconColor: s(icon).color,
        delLabelColor: s(delLabel).color,
        delCounterColor: s(delCounter).color,
        waitElapsedText: waitElapsed ? waitElapsed.textContent : "",
        waitElapsedColor: waitElapsed ? s(waitElapsed).color : "",
        waitElapsedInAriaOff: Boolean(waitElapsed && stepsList && stepsList.contains(waitElapsed) && stepsList.getAttribute("aria-live") === "off"),
        dotAnimation: s(dot).animationName,
        viewportClientHeight: viewport.clientHeight,
        viewportScrollHeight: viewport.scrollHeight,
        bubbleRect: { x: bubbleBox.x, y: bubbleBox.y, width: bubbleBox.width, height: bubbleBox.height },
        delRect: { x: delBox.x, y: delBox.y, width: delBox.width, height: delBox.height },
        counterRect: { x: counterBox.x, y: counterBox.y, width: counterBox.width, height: counterBox.height },
      };
    });

    assert.equal(metrics.isLastChild, true, `${scheme}: bubble must be last child in #message-list`);
    assert.equal(metrics.hasDataMessageId, false, `${scheme}: bubble must omit data-message-id`);
    assert.equal(metrics.borderStyle, "dotted", `${scheme}: bubble must have dotted border`);
    assert.ok(metrics.bubbleRect.width >= 760, `${scheme}: widened +10% bubble width (${metrics.bubbleRect.width}px)`);
    assert.equal(metrics.waitElapsedText, "< 1m", `${scheme}: active wait step must show elapsed duration`);
    assert.equal(metrics.waitElapsedInAriaOff, true, `${scheme}: elapsed timer must stay inside aria-live=off`);
    assert.ok(metrics.viewportClientHeight <= 210, `${scheme}: viewport height limited (${metrics.viewportClientHeight})`);
    assert.equal(metrics.dotAnimation, "none", `${scheme}: reduced-motion must stop indicator pulse`);

    // Hide inner text/border briefly to sample the rendered bubble surface pixels and
    // canvas pixels immediately outside the bubble for real WCAG contrast checks.
    const bubbleInnerClip = {
      x: Math.round(metrics.bubbleRect.x + 16),
      y: Math.round(metrics.bubbleRect.y + 14),
      width: 36,
      height: 16,
    };
    const outsideClip = {
      x: Math.max(0, Math.round(metrics.bubbleRect.x + metrics.bubbleRect.width + 6)),
      y: Math.round(metrics.bubbleRect.y + 8),
      width: 24,
      height: 16,
    };
    const delBgClip = {
      x: Math.round(metrics.delRect.x + 28),
      y: Math.round(metrics.delRect.y + 4),
      width: 32,
      height: Math.max(4, Math.round(metrics.delRect.height - 8)),
    };
    const counterBgClip = {
      x: Math.round(metrics.counterRect.x + 4),
      y: Math.round(metrics.counterRect.y + 2),
      width: Math.max(4, Math.round(metrics.counterRect.width - 8)),
      height: Math.max(4, Math.round(metrics.counterRect.height - 4)),
    };

    await page.evaluate(() => {
      const style = Object.assign(document.createElement("style"), { id: "probe-hide-live-text" });
      style.textContent = `
        [data-live-progress-bubble] * { visibility: hidden !important; }
        [data-live-progress-bubble] [data-live-progress-delegation] { visibility: visible !important; }
        [data-live-progress-bubble] [data-live-progress-delegation] * { visibility: hidden !important; }
        [data-live-progress-bubble] .live-progress-delegation-counter { visibility: visible !important; color: transparent !important; }
      `;
      document.head.appendChild(style);
    });
    await page.evaluate(() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r))));

    const surfacePixels = await readPixels(page, bubbleInnerClip);
    const outsidePixels = await readPixels(page, outsideClip);
    const delPixels = await readPixels(page, delBgClip);
    const counterPixels = await readPixels(page, counterBgClip);

    await page.evaluate(() => document.getElementById("probe-hide-live-text").remove());
    await page.evaluate(() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r))));

    const avgRgb = pixels => [
      pixels.reduce((a, p) => a + p[0], 0) / pixels.length,
      pixels.reduce((a, p) => a + p[1], 0) / pixels.length,
      pixels.reduce((a, p) => a + p[2], 0) / pixels.length,
    ];
    const surfaceBg = avgRgb(surfacePixels);
    const outsideBg = avgRgb(outsidePixels);
    const delBg = avgRgb(delPixels);
    const counterBg = avgRgb(counterPixels);

    const fgContrast = (css, bgRgb) => {
      const rgba = parseRgba(css);
      const effective = rgba[3] < 1 ? blendOver(rgba, bgRgb) : rgba.slice(0, 3);
      return contrast(luminance(effective), luminance(bgRgb));
    };

    const ratios = {
      title: fgContrast(metrics.titleColor, surfaceBg),
      meta: fgContrast(metrics.metaColor, surfaceBg),
      thinking: fgContrast(metrics.thinkingColor, surfaceBg),
      normalStep: fgContrast(metrics.normalStepColor, surfaceBg),
      icon: fgContrast(metrics.iconColor, surfaceBg),
      delLabel: fgContrast(metrics.delLabelColor, delBg),
      delCounter: fgContrast(metrics.delCounterColor, counterBg),
      waitElapsed: fgContrast(metrics.waitElapsedColor, surfaceBg),
      border: fgContrast(metrics.borderColor, outsideBg),
    };

    assert.ok(ratios.title >= 4.5, `${scheme} title contrast ${ratios.title}`);
    assert.ok(ratios.meta >= 4.5, `${scheme} meta contrast ${ratios.meta}`);
    assert.ok(ratios.thinking >= 4.5, `${scheme} thinking contrast ${ratios.thinking}`);
    assert.ok(ratios.normalStep >= 4.5, `${scheme} step contrast ${ratios.normalStep}`);
    assert.ok(ratios.delLabel >= 4.5, `${scheme} delegation label contrast ${ratios.delLabel}`);
    assert.ok(ratios.delCounter >= 4.5, `${scheme} counter contrast ${ratios.delCounter}`);
    assert.ok(ratios.waitElapsed >= 4.5, `${scheme} wait elapsed contrast ${ratios.waitElapsed}`);
    assert.ok(ratios.icon >= 3.0, `${scheme} icon contrast ${ratios.icon}`);
    assert.ok(ratios.border >= 3.0, `${scheme} border contrast ${ratios.border}`);

    await page.locator("[data-live-progress-bubble]").screenshot({
      path: path.join(shots, `live-progress-bubble-${scheme}.png`),
    });
    assert.deepEqual(errors, []);
    summary[scheme] = Object.fromEntries(
      Object.entries(ratios).map(([k, v]) => [k, Math.round(v * 100) / 100]),
    );
    await context.close();
  }
  return summary;
}

async function checkLifecycleC20AndToggle(browser, baseUrl) {
  const context = await browser.newContext({
    viewport: { width: 1280, height: 880 },
    colorScheme: "dark",
    reducedMotion: "no-preference",
  });
  await context.addCookies([{ ...SESSION_COOKIE, url: baseUrl }]);
  // Expose the live EventSource instance so the probe can push deterministic
  // interim notices and completion pages through the real chat_live_events.mjs path.
  await context.addInitScript(() => {
    const NativeEventSource = window.EventSource;
    window.__probeEventSources = [];
    window.EventSource = function PatchedEventSource(url, config) {
      const es = new NativeEventSource(url, config);
      window.__probeEventSources.push(es);
      return es;
    };
    window.EventSource.prototype = NativeEventSource.prototype;
  });

  const page = await context.newPage();
  const errors = [];
  page.on("pageerror", error => errors.push(String(error)));

  // Drive deterministic live-progress payloads so we verify:
  // 0/3 -> 1/3 -> 3/3, C20(a) interim message preservation, C20(b) 40+ sliding steps,
  // scroll-up yield, Settings -> Appearance toggle OFF/reload/ON, and disappearance on final reply.
  let stage = "phase0";
  let liveProgressCalls = 0;
  let appearancePuts = 0;
  let forceIdle = false;

  const makeSteps = (start, end) => {
    const out = [];
    for (let i = start; i <= end; i += 1) {
      out.push({
        id: `dyn-step-${i}`,
        kind: i % 3 === 0 ? "delegation" : i % 2 === 0 ? "step" : "thinking",
        activity_type: i % 3 === 0 ? "delegated" : i % 2 === 0 ? "tool_phase" : "thinking",
        stage: "running",
        summary: `Step ${i}: reviewing subsystem trace and verifying benchmark numbers.`,
      });
    }
    return out;
  };

  await page.route("**/api/web-chat/appearance", async route => {
    if (route.request().method() === "PUT") {
      appearancePuts += 1;
    }
    await route.continue();
  });

  await page.route("**/api/web-chat/sessions/*/live-progress", async route => {
    const url = route.request().url();
    if (!url.includes("vectors")) {
      await route.continue();
      return;
    }
    liveProgressCalls += 1;
    if (forceIdle) {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        headers: { "Cache-Control": "no-store" },
        body: JSON.stringify({
          status: "ok",
          active: false,
          session_key: "website:web-chat:vectors",
          steps: [],
          delegated_total: 0,
          delegated_responded: 0,
          source: "idle",
        }),
      });
      return;
    }
    let payload;
    if (stage === "phase0") {
      const hourFiveAgo = new Date(Date.now() - 65 * 60 * 1000).toISOString();
      payload = {
        active: true,
        stage: "waiting",
        delegated_total: 3,
        delegated_responded: 0,
        steps: [
          ...makeSteps(1, 4),
          {
            id: "dyn-wait-1",
            kind: "delegation",
            activity_type: "waiting_on_agent",
            stage: "waiting",
            summary: "Waiting on delegated work to complete.",
            created_at: hourFiveAgo,
          },
        ],
        source: "merged",
      };
    } else if (stage === "phase1") {
      payload = { active: true, delegated_total: 3, delegated_responded: 1, steps: makeSteps(1, 18), source: "merged" };
    } else if (stage === "slide30") {
      payload = { active: true, delegated_total: 3, delegated_responded: 2, steps: makeSteps(1, 30), source: "merged" };
    } else if (stage === "slide40") {
      payload = { active: true, delegated_total: 3, delegated_responded: 3, steps: makeSteps(11, 40), source: "merged" };
    } else {
      payload = { active: true, delegated_total: 3, delegated_responded: 3, steps: makeSteps(12, 41), source: "merged" };
    }
    await route.fulfill({
      status: 200,
      contentType: "application/json",
      headers: { "Cache-Control": "no-store" },
      body: JSON.stringify({
        status: "ok",
        session_key: "website:web-chat:vectors",
        conversation_id: "conv-vectors",
        top_level_task_id: "task-vectors-root",
        stage: "running",
        ...payload,
      }),
    });
  });

  await page.goto(baseUrl + "/webchat");
  await page.waitForSelector(".thread-section");
  await page.evaluate(
    () => window.UAAppearance.preview({ ...window.UAAppearance.current(), mode: "dark" }),
  );
  await page.waitForSelector(".trail-tri.is-working");

  // Open the busy vectors thread.
  await page.click(ROW("vectors") + " .thread-button");
  await page.waitForSelector("[data-live-progress-bubble]");
  await page.waitForFunction(() => {
    const el = document.querySelector("[data-live-progress-delegation]");
    const wait = document.querySelector("[data-live-progress-wait-elapsed]");
    return el && el.getAttribute("data-delegated-responded") === "0" && wait && wait.textContent === "1h 05m";
  });

  // Motion check with no-preference + data-ui-motion="on", then "off".
  const motionState = await page.evaluate(() => {
    const dot = document.querySelector(".live-progress-indicator-dot");
    document.documentElement.dataset.uiMotion = "on";
    const onAnim = getComputedStyle(dot).animationName;
    document.documentElement.dataset.uiMotion = "off";
    const offAnim = getComputedStyle(dot).animationName;
    document.documentElement.dataset.uiMotion = "on";
    return { onAnim, offAnim };
  });
  assert.equal(motionState.onAnim, "live-progress-pulse");
  assert.equal(motionState.offAnim, "none");

  // Mark the exact DOM node so we prove C20(a): interim message keeps the same node below it.
  await page.evaluate(() => {
    document.querySelector("[data-live-progress-bubble]").__probeMarker = "same-bubble-node";
  });

  // Advance to phase1 (1/3) and push an interim plan_progress notice through EventSource while still busy.
  stage = "phase1";
  await page.evaluate(() => {
    const es = window.__probeEventSources[window.__probeEventSources.length - 1];
    es.onmessage({
      data: JSON.stringify({
        status: "ok",
        next_cursor: "preview-stream:101",
        threads_revision: "probe-interim",
        busy_session_keys: ["website:web-chat:vectors", "website:web-chat:contracts"],
        open_request_session_keys: ["website:web-chat:vectors", "website:web-chat:contracts"],
        working: [],
        messages: [
          {
            message_id: "interim-plan-notice-1",
            session_key: "website:web-chat:vectors",
            conversation_id: "conv-vectors",
            session_sequence: 900,
            event_sequence: 900,
            role: "system",
            content: "Plan progress: specialist 1 finished indexing comparison.",
            message_type: "plan_progress",
            message_level: "normal",
            attachments: [],
            delivery_status: "presented",
            created_at_utc: new Date().toISOString(),
          },
        ],
        transient_actions: [],
      }),
    });
  });

  await page.waitForFunction(() => {
    const list = document.getElementById("message-list");
    const del = document.querySelector("[data-live-progress-delegation]");
    return (
      list &&
      list.textContent.includes("Plan progress: specialist 1 finished indexing comparison.") &&
      del &&
      del.getAttribute("data-delegated-responded") === "1"
    );
  }, { timeout: 10000 });

  const c20a = await page.evaluate(() => {
    const list = document.getElementById("message-list");
    const bubble = document.querySelector("[data-live-progress-bubble]");
    return {
      sameNode: bubble && bubble.__probeMarker === "same-bubble-node",
      isLastChild: list && list.lastElementChild === bubble,
    };
  });
  assert.deepEqual(c20a, { sameNode: true, isLastChild: true }, "C20(a): same bubble node must stay below interim message");

  // C20(b): slide 30 -> 40 steps (evicting steps 1..10 from top) and verify viewport stays pinned near bottom + top fade active.
  stage = "slide30";
  await page.waitForFunction(() => document.querySelectorAll("[data-step-id]").length === 30, { timeout: 10000 });
  stage = "slide40";
  await page.waitForFunction(() => {
    const last = document.querySelector("[data-step-id='dyn-step-40']");
    const del = document.querySelector("[data-live-progress-delegation]");
    return Boolean(last) && del && del.getAttribute("data-delegated-responded") === "3";
  }, { timeout: 10000 });
  await page.waitForTimeout(400);

  const c20b = await page.evaluate(() => {
    const viewport = document.querySelector("[data-live-progress-viewport]");
    const distance = viewport.scrollHeight - viewport.scrollTop - viewport.clientHeight;
    const title = document.querySelector(".live-progress-title").textContent;
    return {
      distance,
      hasTopFade: viewport.classList.contains("has-top-fade"),
      scrollHeight: viewport.scrollHeight,
      clientHeight: viewport.clientHeight,
      title,
    };
  });
  assert.ok(c20b.scrollHeight > c20b.clientHeight, "viewport must overflow for 30 sliding steps");
  assert.ok(c20b.distance <= 14, `C20(b): viewport must stay near bottom after sliding window (distance=${c20b.distance})`);
  assert.equal(c20b.hasTopFade, true, "soft top fade must be active when scrolled");
  assert.equal(c20b.title, "Synthesizing");

  // User scrolls up: auto-scroll yields and next step does not yank scrollTop back down.
  await page.evaluate(() => {
    const viewport = document.querySelector("[data-live-progress-viewport]");
    viewport.scrollTop = 24;
    viewport.dispatchEvent(new Event("scroll"));
  });
  stage = "slide41";
  await page.waitForFunction(() => Boolean(document.querySelector("[data-step-id='dyn-step-41']")), { timeout: 10000 });
  await page.waitForTimeout(250);
  const afterScrollUpTop = await page.evaluate(() => document.querySelector("[data-live-progress-viewport]").scrollTop);
  assert.ok(afterScrollUpTop <= 40, `user scroll-up must hold position (scrollTop=${afterScrollUpTop})`);

  // Open Settings -> Appearance and toggle Live Working Status OFF.
  await page.click("#settings-button");
  await page.click("#settings-appearance-tab");
  await page.waitForSelector('input[data-setting="live-working-status"]');
  const initialChecked = await page.isChecked('input[data-setting="live-working-status"]');
  assert.equal(initialChecked, true);

  await page.click('label.toggle:has(input[data-setting="live-working-status"])');
  await page.waitForFunction(() => !document.querySelector("[data-live-progress-bubble]"));
  assert.equal(appearancePuts, 0, "Live Working Status toggle must never PUT /api/web-chat/appearance");
  const storedOff = await page.evaluate(() => window.localStorage.getItem("ua.webchat.liveWorkingStatus.v1"));
  assert.equal(storedOff, "false");

  // Wait > 2.4s while busy and assert ZERO /live-progress requests occur while OFF.
  const callsAfterOff = liveProgressCalls;
  await page.waitForTimeout(2400);
  assert.equal(liveProgressCalls, callsAfterOff, "zero /live-progress polls while toggle is OFF");

  // Reload page: toggle stays OFF and clicking the busy thread sends ZERO /live-progress requests.
  await page.reload();
  await page.waitForSelector(".trail-tri.is-working");
  await page.click(ROW("vectors") + " .thread-button");
  await page.waitForTimeout(600);
  assert.equal(liveProgressCalls, callsAfterOff, "zero /live-progress polls after reload while OFF");
  assert.equal(await page.locator("[data-live-progress-bubble]").count(), 0);

  // Turn toggle back ON -> resumes polling and bubble reappears immediately.
  await page.click("#settings-button");
  await page.click("#settings-appearance-tab");
  await page.waitForSelector('input[data-setting="live-working-status"]');
  assert.equal(await page.isChecked('input[data-setting="live-working-status"]'), false);
  await page.click('label.toggle:has(input[data-setting="live-working-status"])');
  await page.waitForSelector("[data-live-progress-bubble]", { timeout: 10000 });
  assert.ok(liveProgressCalls > callsAfterOff, "polling must resume after toggling ON");
  assert.equal(appearancePuts, 0);

  // Close settings modal and finish the request via EventSource -> bubble disappears, final reply stays.
  await page.keyboard.press("Escape");
  forceIdle = true;
  await page.evaluate(() => {
    const es = window.__probeEventSources[window.__probeEventSources.length - 1];
    es.onmessage({
      data: JSON.stringify({
        status: "ok",
        next_cursor: "preview-stream:102",
        threads_revision: "probe-done",
        busy_session_keys: ["website:web-chat:contracts"],
        open_request_session_keys: ["website:web-chat:contracts"],
        working: [],
        messages: [
          {
            message_id: "final-assistant-reply-1",
            session_key: "website:web-chat:vectors",
            conversation_id: "conv-vectors",
            session_sequence: 901,
            event_sequence: 901,
            role: "assistant",
            content: "All three specialists responded. Here is the final vector database recommendation.",
            message_type: "agent_response",
            message_level: "normal",
            attachments: [],
            delivery_status: "presented",
            created_at_utc: new Date().toISOString(),
          },
        ],
        transient_actions: [],
      }),
    });
  });
  await page.waitForFunction(() => {
    const list = document.getElementById("message-list");
    return (
      !document.querySelector("[data-live-progress-bubble]") &&
      list &&
      list.textContent.includes("All three specialists responded.")
    );
  }, { timeout: 10000 });

  assert.deepEqual(errors, []);
  await context.close();
  return { c20a, c20b, motionState, liveProgressCalls, appearancePuts };
}

async function main() {
  const baseUrl = process.argv[2];
  const shots = process.argv[3] || ".";
  const browser = await chromium.launch({
    headless: true,
    ignoreDefaultArgs: ["--hide-scrollbars"],
  });
  try {
    const themes = await checkThemesAndContrast(browser, baseUrl, shots);
    const lifecycle = await checkLifecycleC20AndToggle(browser, baseUrl);
    console.log(JSON.stringify({ ok: true, themes, lifecycle }));
  } finally {
    await browser.close();
  }
}

main().catch(error => {
  console.error(error);
  process.exit(1);
});
