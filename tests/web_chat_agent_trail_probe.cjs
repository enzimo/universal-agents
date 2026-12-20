// Browser checks for Web Chat's agent trail against the Web Chat test fixture:
//   node web_chat_agent_trail_probe.cjs <base url> [screenshot folder]
// The Web Chat test fixture serves rows with trails, two agents working, a busy row nobody has
// reported on, twenty turns, a Needs you row and specialists in blue, violet,
// yellow and lime (tests/web_chat_browser_fixture.py).
// - Contrast: every triangle against the pixels drawn behind it (the trail hidden,
//   the box captured), in normal, hovered, active and Needs you rows, light and
//   dark, with motion off so the mesh holds still. At least 3:1 everywhere.
// - The backgrounds measured there must lie inside the range agent_trail.mjs
//   fits its colours to (TRAIL_BACKGROUNDS), so a later change to the list's
//   backing cannot silently undo the contrast.
// - Motion: the working triangles' glow pulses only with motion allowed and
//   Interface Animation on; otherwise it is steady.
// - The row says who works in words; the hover card's footer has the trail and names.
// Prints the cases it checked, with the measurements, as JSON; throws on a failure.
const assert = require("node:assert/strict");
const path = require("node:path");
const { pathToFileURL } = require("node:url");
const { chromium } = require("playwright");

const SESSION_COOKIE = { name: "ua_web_chat_session", value: "dev-preview-session" };
const ROW = key => `.thread-row[data-session-key="website:web-chat:${key}"]`;

async function openChat(browser, baseUrl, scheme, options = {}) {
  const { beforeGoto = null, ...contextOptions } = options;
  const context = await browser.newContext({ viewport: { width: 1280, height: 880 }, deviceScaleFactor: 2,
    colorScheme: scheme, reducedMotion: "reduce", ...contextOptions });
  await context.addCookies([{ ...SESSION_COOKIE, url: baseUrl }]);
  const page = await context.newPage();
  const errors = [];
  page.on("pageerror", error => errors.push(String(error)));
  if (typeof beforeGoto === "function") await beforeGoto(page);
  await page.goto(baseUrl + "/webchat");
  await page.waitForSelector(".thread-section");
  await page.evaluate(mode => window.UAAppearance.preview({ ...window.UAAppearance.current(), mode }), scheme);
  // The first live read brings who works now and the busy marks.
  await page.waitForSelector(".trail-tri.is-working");
  await page.waitForTimeout(400);
  return { context, page, errors };
}

const channel = value => { const v = value / 255; return v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4; };
const luminance = ([r, g, b]) => 0.2126 * channel(r) + 0.7152 * channel(g) + 0.0722 * channel(b);
const contrast = (a, b) => { const [hi, lo] = [a, b].sort((x, y) => y - x); return (hi + 0.05) / (lo + 0.05); };

// Each triangle of one row against the pixels behind it: the row's trail is
// hidden (its place kept) by a style rule, which a redraw of the list by a
// live read keeps, then each triangle's box is captured and every pixel read.
async function measureRow(page, selector) {
  const triangles = await page.evaluate(sel => {
    const row = document.querySelector(sel);
    // Bring scrolled rows fully inside .thread-list-primary before sampling pixels.
    row.scrollIntoView({ block: "nearest" });
    const found = [...row.querySelectorAll(".trail-tri")].map(svg => {
      const box = svg.getBoundingClientRect();
      return { who: svg.dataset.who, hollow: svg.classList.contains("is-hollow"),
        working: svg.classList.contains("is-working"),
        color: getComputedStyle(svg).color.match(/[\d.]+/g).slice(0, 3).map(Number),
        clip: { x: box.x, y: box.y, width: box.width, height: box.height } };
    });
    const hide = Object.assign(document.createElement("style"), { id: "probe-hide-trail" });
    hide.textContent = sel + " .thread-trail { visibility: hidden !important; }";
    document.head.appendChild(hide);
    return found;
  }, selector);
  // Two frames: the rule is painted before the first capture (review C20).
  await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
  const measured = [];
  for (const triangle of triangles) {
    const pixels = await capture(page, triangle);
    const backgrounds = pixels.map(luminance);
    const own = luminance(triangle.color);
    measured.push({ who: triangle.who, hollow: triangle.hollow, working: triangle.working,
      worst: Math.min(...backgrounds.map(background => contrast(own, background))),
      darkest: Math.min(...backgrounds), brightest: Math.max(...backgrounds) });
  }
  await page.evaluate(() => document.getElementById("probe-hide-trail").remove());
  return measured;
}

// The pixels behind one triangle. A capture holding the triangle's own colour
// means the hidden trail was still drawn: it is captured again after another
// frame, never counted as a measurement (review C20).
async function capture(page, triangle) {
  const same = pixel => pixel.every((value, index) => Math.abs(value - triangle.color[index]) <= 2);
  for (let attempt = 1; ; attempt += 1) {
    const pixels = await readPixels(page, triangle.clip);
    if (!pixels.some(same)) return pixels;
    assert.ok(attempt < 5, `the trail stayed drawn while hidden: ${JSON.stringify(triangle)}`);
    await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
  }
}

async function readPixels(page, clip) {
    const png = await page.screenshot({ clip });
    return page.evaluate(async data => {
      const image = new Image();
      image.src = "data:image/png;base64," + data;
      await image.decode();
      const canvas = Object.assign(document.createElement("canvas"), { width: image.width, height: image.height });
      const context = canvas.getContext("2d");
      context.drawImage(image, 0, 0);
      const bytes = context.getImageData(0, 0, image.width, image.height).data;
      const sample = [];
      for (let index = 0; index < bytes.length; index += 4) sample.push([bytes[index], bytes[index + 1], bytes[index + 2]]);
      return sample;
    }, png.toString("base64"));
}

const round = value => Math.round(value * 1000) / 1000;
const rgbDistance = (a, b) => Math.abs(a[0] - b[0]) + Math.abs(a[1] - b[1]) + Math.abs(a[2] - b[2]);

async function measureApprovalRingContrast(page, selector, ringStroke) {
  const clip = await page.evaluate(sel => {
    const row = document.querySelector(sel);
    row.scrollIntoView({ block: "nearest" });
    const box = row.querySelector(".trail-tri.is-needs-input").getBoundingClientRect();
    const hide = Object.assign(document.createElement("style"), { id: "probe-hide-approval-trail" });
    hide.textContent = sel + " .thread-trail { visibility: hidden !important; }";
    document.head.appendChild(hide);
    return { x: Math.max(0, box.x - 2), y: Math.max(0, box.y - 2), width: box.width + 4, height: box.height + 4 };
  }, selector);
  await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
  const bgPixels = await readPixels(page, clip);
  await page.evaluate(() => {
    const node = document.getElementById("probe-hide-approval-trail");
    if (node) node.remove();
  });
  const ringLum = luminance(ringStroke);
  return Math.min(...bgPixels.map(px => contrast(ringLum, luminance(px))));
}

async function main() {
  const baseUrl = process.argv[2];
  const shots = process.argv[3] || ".";
  const { TRAIL_BACKGROUNDS } = await import(pathToFileURL(path.join(__dirname,
    "../assistant_gateway/onboarding_web/assets/agent_trail.mjs")).href);
  const browser = await chromium.launch({
    headless: true,
    ignoreDefaultArgs: ["--hide-scrollbars"],
  });
  const checked = [];
  const report = {};
  try {
    for (const scheme of ["light", "dark"]) {
      const { context, page, errors } = await openChat(browser, baseUrl, scheme);
      await page.mouse.move(900, 600);
      const states = {};
      states.needsYou = [
        ...await measureRow(page, ROW("approval")),
        ...await measureRow(page, ROW("portainer")),
      ];
      states.normal = [];
      for (const key of ["weekly", "vectors", "onboarding", "backup", "offsite", "contracts"]) {
        states.normal.push(...await measureRow(page, ROW(key)));
      }
      await page.hover(ROW("onboarding") + " .thread-button");
      await page.waitForTimeout(150);
      states.hovered = await measureRow(page, ROW("onboarding"));
      await page.mouse.move(900, 600);
      await page.click(ROW("backup") + " .thread-button");
      await page.mouse.move(900, 600);
      await page.waitForTimeout(300);
      states.active = await measureRow(page, ROW("backup"));
      const all = Object.values(states).flat();
      report[scheme] = {
        worst: round(Math.min(...all.map(item => item.worst))),
        backgrounds: [round(Math.min(...all.map(item => item.darkest))), round(Math.max(...all.map(item => item.brightest)))],
        byState: Object.fromEntries(Object.entries(states).map(([state, items]) => [state,
          round(Math.min(...items.map(item => item.worst)))])),
      };
      for (const [state, items] of Object.entries(states)) {
        assert.ok(items.length > 0, `${scheme} ${state}: triangles measured`);
        for (const item of items) assert.ok(item.worst >= 3, `${scheme} ${state} ${JSON.stringify(item)}`);
      }
      assert.ok(states.normal.some(item => item.hollow) && states.normal.some(item => item.who === "person"));
      // C17: the colours are fitted to the worst background of each theme's range.
      if (scheme === "dark") assert.ok(report.dark.backgrounds[1] <= TRAIL_BACKGROUNDS.dark, JSON.stringify(report.dark));
      else assert.ok(report.light.backgrounds[0] >= TRAIL_BACKGROUNDS.light, JSON.stringify(report.light));

      // Who works, in words, and the busy row nobody has reported on pulses the team lead.
      const said = await page.evaluate(rows => rows.map(sel => document.querySelector(sel + " .sr-only").textContent),
        [ROW("vectors"), ROW("contracts")]);
      assert.deepEqual(said, ["Working: Web Research Agent, Internal Improvement Agent", "Working: team lead"]);
      // Line 2 says who works in words while someone works (lead ruling on C22), cut with its full value as a
      // title; a waiting row keeps its waiting reason, now beside six triangles without being cut (C21).
      const lines = await page.evaluate(rows => rows.map(sel => {
        const line = document.querySelector(sel + " .thread-detail");
        const text = line.querySelector(".thread-detail-text");
        return { kind: line.className, text: text.textContent, title: line.title, hidden: text.getAttribute("aria-hidden"),
          triangles: line.querySelectorAll(".trail-tri").length, cut: text.scrollWidth > text.clientWidth };
      }), [ROW("vectors"), ROW("contracts"), ROW("github"), ROW("approval")]);
      assert.deepEqual(lines.map(line => [line.text, line.title, line.hidden]), [
        ["Web Research Agent and Internal Improvement Agent working",
          "Working: Web Research Agent, Internal Improvement Agent", "true"],
        ["Team lead working", "Working: team lead", "true"],
        ["Finish the setup page", "A setup page in this chat is waiting for you to finish it.", null],
        ["Needs your approval", "A request in this chat is waiting for your approval.", null],
      ]);
      assert.ok(lines[0].kind.includes("is-working") && lines[2].kind.includes("is-waiting") && lines[3].kind.includes("is-waiting"));
      assert.equal(lines[2].triangles, 6);
      assert.equal(lines[2].cut, false, "the longest waiting label fits beside a full trail");
      assert.equal(lines[3].cut, false, "Needs your approval fits beside its trail");

      // A3 + C03: approval row sits in Needs you, never pulses or says Working: team lead,
      // and renders a crisp red-outlined paused triangle with >= 3:1 contrast against rendered pixels.
      const approvalCheck = await page.evaluate(sel => {
        const row = document.querySelector(sel);
        row.scrollIntoView({ block: "nearest" });
        const section = row.closest(".thread-section");
        const srTexts = [...row.querySelectorAll(".sr-only")].map(n => n.textContent).join(" ");
        const workingTris = row.querySelectorAll(".trail-tri.is-working").length;
        const pausedTris = [...row.querySelectorAll(".trail-tri.is-needs-input")];
        const ring = pausedTris[0] && pausedTris[0].querySelector("polygon.trail-tri-ring");
        const gap = pausedTris[0] && pausedTris[0].querySelector("polygon.trail-tri-gap");
        const box = pausedTris[0].getBoundingClientRect();
        const ringStroke = getComputedStyle(ring).stroke.match(/[\d.]+/g).slice(0, 3).map(Number);
        const gapStroke = getComputedStyle(gap).stroke.match(/[\d.]+/g).slice(0, 3).map(Number);
        return {
          inNeedsYou: Boolean(section && section.classList.contains("is-needs-you")),
          srTexts,
          workingTris,
          pausedCount: pausedTris.length,
          pausedWho: pausedTris[0].dataset.who,
          pausedType: pausedTris[0].dataset.agentType,
          ringStroke,
          gapStroke,
          clip: { x: Math.max(0, box.x - 2), y: Math.max(0, box.y - 2), width: box.width + 4, height: box.height + 4 },
        };
      }, ROW("approval"));
      assert.equal(approvalCheck.inNeedsYou, true, `${scheme}: approval row must sit in Needs you`);
      assert.equal(approvalCheck.workingTris, 0, `${scheme}: approval row must not pulse even while busy`);
      assert.equal(approvalCheck.pausedCount, 1, `${scheme}: approval row marks one paused triangle`);
      assert.equal(approvalCheck.pausedWho, "agent");
      assert.equal(approvalCheck.pausedType, "DeployAgent");
      assert.ok(!approvalCheck.srTexts.includes("Working:"), `${scheme}: accessible label must not claim working: ${approvalCheck.srTexts}`);
      // Sample actual rendered visible ring pixels and prove polygon.trail-tri-gap
      // visibly paints the separator gap between the red ring and red-hued DeployAgent fill (F1).
      const visibleRingPixels = await readPixels(page, approvalCheck.clip);
      const ringMatches = visibleRingPixels.filter(px =>
        px.every((value, idx) => Math.abs(value - approvalCheck.ringStroke[idx]) <= 18));
      assert.ok(ringMatches.length >= 10, `${scheme}: red outline ring must render crisply (${ringMatches.length} ring pixels)`);
      await page.evaluate(sel => {
        const hideGap = Object.assign(document.createElement("style"), { id: "probe-hide-approval-gap" });
        hideGap.textContent = sel + " .trail-tri.is-needs-input polygon.trail-tri-gap { visibility: hidden !important; }";
        document.head.appendChild(hideGap);
      }, ROW("approval"));
      await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
      const withoutGapPixels = await readPixels(page, approvalCheck.clip);
      await page.evaluate(() => {
        const node = document.getElementById("probe-hide-approval-gap");
        if (node) node.remove();
      });
      assert.equal(visibleRingPixels.length, withoutGapPixels.length, `${scheme}: gap diff pixel counts match`);
      let gapDeltaPixels = 0;
      for (let i = 0; i < visibleRingPixels.length; i += 1) {
        const withGap = visibleRingPixels[i];
        const withoutGap = withoutGapPixels[i];
        if (
          rgbDistance(withGap, withoutGap) >= 30
          && rgbDistance(withGap, approvalCheck.gapStroke) + 20 < rgbDistance(withoutGap, approvalCheck.gapStroke)
        ) {
          gapDeltaPixels += 1;
        }
      }
      assert.ok(
        gapDeltaPixels >= 6,
        `${scheme}: hiding polygon.trail-tri-gap must visibly change >= 6 separator pixels toward gapStroke (got ${gapDeltaPixels})`,
      );

      // F1: assert >= 3:1 red ring contrast against rendered pixels in resting, hovered, and .is-active row states.
      const restingRingContrast = await measureApprovalRingContrast(page, ROW("approval"), approvalCheck.ringStroke);
      assert.ok(restingRingContrast >= 3, `${scheme}: resting red outline contrast >= 3:1, got ${restingRingContrast}`);

      await page.locator(ROW("approval")).scrollIntoViewIfNeeded();
      await page.hover(ROW("approval") + " .thread-button");
      await page.waitForTimeout(150);
      const hoveredRingContrast = await measureApprovalRingContrast(page, ROW("approval"), approvalCheck.ringStroke);
      assert.ok(hoveredRingContrast >= 3, `${scheme}: hovered red outline contrast >= 3:1, got ${hoveredRingContrast}`);
      await page.mouse.move(900, 600);
      await page.waitForTimeout(50);

      await page.click(ROW("approval") + " .thread-button");
      await page.mouse.move(900, 600);
      await page.waitForSelector(ROW("approval") + ".is-active");
      await page.waitForTimeout(150);
      const activeRingContrast = await measureApprovalRingContrast(page, ROW("approval"), approvalCheck.ringStroke);
      assert.ok(activeRingContrast >= 3, `${scheme}: active red outline contrast >= 3:1, got ${activeRingContrast}`);

      // Restore previous active row so downstream screenshots remain consistent.
      await page.click(ROW("backup") + " .thread-button");
      await page.mouse.move(900, 600);
      await page.waitForTimeout(150);

      report[scheme].approvalRingContrast = {
        resting: round(restingRingContrast),
        hovered: round(hoveredRingContrast),
        active: round(activeRingContrast),
        gapDeltaPixels,
      };

      const pulsing = await page.evaluate(sel => [...document.querySelectorAll(sel + " .trail-tri.is-working")]
        .map(svg => svg.dataset.who), ROW("contracts"));
      assert.deepEqual(pulsing, ["lead"]);
      // Motion off (this context reduces motion): a steady glow, no animation.
      const still = await page.evaluate(() => [...document.querySelectorAll(".trail-tri.is-working")].map(svg => {
        const style = getComputedStyle(svg);
        return [style.animationName, style.filter.includes("drop-shadow")];
      }));
      assert.ok(still.length && still.every(([name, glow]) => name === "none" && glow), JSON.stringify(still));
      // The glow is not cut off by the second line (C17 review note): the line does not clip.
      assert.equal(await page.evaluate(sel => getComputedStyle(document.querySelector(sel + " .thread-detail")).overflow,
        ROW("vectors")), "visible");

      await page.locator(ROW("vectors")).screenshot({ path: path.join(shots, `agent-trail-working-row-${scheme}.png`) });
      await page.screenshot({ path: path.join(shots, `agent-trail-list-${scheme}.png`), clip: { x: 0, y: 0, width: 330, height: 760 } });
      // A7: the hover card's footer shows the trail and who worked in the thread.
      await page.locator(ROW("offsite")).scrollIntoViewIfNeeded();
      await page.waitForTimeout(50);
      await page.hover(ROW("offsite") + " .thread-button");
      await page.waitForSelector(".thread-preview-footer .thread-trail");
      const footer = await page.evaluate(() => {
        const node = document.querySelector(".thread-preview-footer");
        return { triangles: node.querySelectorAll(".trail-tri").length, text: node.querySelector(".thread-preview-count").textContent };
      });
      assert.equal(footer.triangles, 6);
      assert.match(footer.text, /^Team lead, Web Research Agent, Memory Review Agent, Ledger Keeper · \d+ turns?$/);
      await page.screenshot({ path: path.join(shots, `agent-trail-hover-${scheme}.png`), clip: { x: 0, y: 0, width: 760, height: 880 } });
      assert.deepEqual(errors, []);
      await context.close();
    }
    checked.push("contrast (worst pixel, 3:1 or more, backgrounds inside the fitted range): " + JSON.stringify(report));
    checked.push("rows say who works, in words on line 2 and to screen readers; a busy row nobody reported on pulses the team lead; the longest waiting label fits beside six triangles");
    checked.push("motion off: steady glow; the second line does not clip it");
    checked.push("hover card footer: the trail and the agent types that worked");

    // C07 + C05: the pulse runs (with scale transform and glow) only with motion
    // allowed and Interface Animation on, and at its 50% peak does not overlap
    // the title line or push adjacent working label contrast below 4.5:1.
    const peakReport = {};
    for (const scheme of ["light", "dark"]) {
      let approvalDecided = false;
      const { context, page, errors } = await openChat(browser, baseUrl, scheme, {
        reducedMotion: "no-preference",
        beforeGoto: async p => {
          // Serve real SSE pages with retry: 250ms so flipping approvalDecided triggers the live refresh loop without reload.
          await p.route("**/api/web-chat/events/stream*", async route => {
            const sessionsResp = await p.request.get(baseUrl + "/api/web-chat/sessions");
            const sessionsBody = await sessionsResp.json();
            const livePage = {
              status: "ok",
              messages: [],
              next_cursor: sessionsBody.event_cursor || "preview-stream:0",
              has_more: false,
              threads_revision: approvalDecided
                ? "rev-approval-decided-" + scheme
                : sessionsBody.threads_revision,
              busy_session_keys: [
                "website:web-chat:approval",
                "website:web-chat:vectors",
                "website:web-chat:contracts",
              ],
              open_request_session_keys: [
                "website:web-chat:approval",
                "website:web-chat:vectors",
                "website:web-chat:contracts",
              ],
              working: [
                {
                  session_key: "website:web-chat:vectors",
                  agents: [
                    { agent_type: "WebResearchAgent", lead: false, name: "Web Research Agent" },
                    { agent_type: "InternalImprovementAgent", lead: false, name: "Internal Improvement Agent" },
                  ],
                },
              ],
            };
            await route.fulfill({
              status: 200,
              headers: { "Content-Type": "text/event-stream", "Cache-Control": "no-store" },
              body: `retry: 250\ndata: ${JSON.stringify(livePage)}\n\n`,
            });
          });
          await p.route("**/api/web-chat/sessions", async route => {
            if (route.request().method() !== "GET") return route.continue();
            const response = await route.fetch();
            const body = await response.json();
            if (approvalDecided) {
              body.threads_revision = "rev-approval-decided-" + scheme;
              body.sessions = (body.sessions || []).map(item =>
                item.session_key === "website:web-chat:approval"
                  ? { ...item, needs_you: null, needs_you_agent_type: null, needs_you_agent_lead: false, needs_you_agent_name: null }
                  : item,
              );
            }
            await route.fulfill({ response, json: body });
          });
        },
      });
      const pulseState = () => page.evaluate(() => [...document.querySelectorAll(".trail-tri.is-working")].map(svg => {
        const style = getComputedStyle(svg);
        return { name: style.animationName, transform: style.transform, glow: style.filter.includes("drop-shadow") };
      }));
      await page.evaluate(() => { document.documentElement.dataset.uiMotion = "on"; });
      const activePulse = await pulseState();
      assert.ok(activePulse.length && activePulse.every(s => s.name === "trail-pulse" && s.glow), JSON.stringify(activePulse));
      // A3: paused needs-input triangle on approval row has stopped pulse even with motion on.
      const pausedMotion = await page.evaluate(sel => {
        const tri = document.querySelector(sel + " .trail-tri.is-needs-input");
        const style = getComputedStyle(tri);
        return {
          name: style.animationName,
          transform: style.transform,
          animations: tri.getAnimations().length,
          workingCount: document.querySelectorAll(sel + " .trail-tri.is-working").length,
        };
      }, ROW("approval"));
      assert.deepEqual(pausedMotion, { name: "none", transform: "none", animations: 0, workingCount: 0 }, `${scheme} paused motion`);

      // Pin the running animation at its exact 50% peak (800ms of 1600ms: scale 1.12 + gentle single glow) (A3, C05).
      const durations = await page.evaluate(() => {
        const found = [];
        document.querySelectorAll(".trail-tri.is-working").forEach(svg => {
          svg.getAnimations().forEach(anim => {
            const duration = Number(anim.effect?.getTiming().duration || 0);
            found.push(duration);
            anim.pause();
            anim.currentTime = duration / 2;
          });
        });
        return found;
      });
      assert.ok(durations.length > 0 && durations.every(d => d === 1600), `${scheme} pulse duration: ${JSON.stringify(durations)}`);
      await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
      const peakGeometry = await page.evaluate(sel => {
        const row = document.querySelector(sel);
        row.scrollIntoView({ block: "nearest" });
        const titleBox = row.querySelector(".thread-title-line").getBoundingClientRect();
        const tris = [...row.querySelectorAll(".trail-tri.is-working")].map(svg => ({
          transform: getComputedStyle(svg).transform,
          top: svg.getBoundingClientRect().top,
        }));
        const label = row.querySelector(".thread-detail-text");
        const box = label.getBoundingClientRect();
        const color = getComputedStyle(label).color.match(/[\d.]+/g).slice(0, 3).map(Number);
        label.dataset.probeColor = label.style.color;
        label.style.color = "transparent";
        return { titleBottom: titleBox.bottom, tris, labelClip: { x: box.x, y: box.y, width: box.width, height: box.height }, labelColor: color };
      }, ROW("vectors"));
      assert.ok(peakGeometry.tris.every(t => t.transform !== "none" && t.transform.includes("1.12")), `${scheme} peak scale: ${JSON.stringify(peakGeometry.tris)}`);
      assert.ok(peakGeometry.tris.every(t => t.top >= peakGeometry.titleBottom - 1), `${scheme} peak triangle must not overlap title line: ${JSON.stringify(peakGeometry)}`);
      const peakPixels = await readPixels(page, peakGeometry.labelClip);
      const labelLum = luminance(peakGeometry.labelColor);
      const worstPeakLabel = Math.min(...peakPixels.map(pixel => contrast(labelLum, luminance(pixel))));
      await page.evaluate(sel => {
        const label = document.querySelector(sel + " .thread-detail-text");
        label.style.color = label.dataset.probeColor || "";
        document.querySelectorAll(".trail-tri.is-working").forEach(svg => {
          svg.getAnimations().forEach(anim => anim.play());
        });
      }, ROW("vectors"));
      assert.ok(worstPeakLabel >= 4.5, `${scheme} working label contrast at peak glow: ${worstPeakLabel}`);
      peakReport[scheme] = round(worstPeakLabel);

      await page.evaluate(() => { document.documentElement.dataset.uiMotion = "off"; });
      const stoppedPulse = await pulseState();
      assert.ok(stoppedPulse.length && stoppedPulse.every(s => s.name === "none" && s.transform === "none" && s.glow), JSON.stringify(stoppedPulse));

      // A3: resume-to-working transition once the approval decision clears needs_you.
      await page.evaluate(() => { document.documentElement.dataset.uiMotion = "on"; });
      approvalDecided = true;
      await page.waitForSelector(ROW("approval") + " .trail-tri.is-working", { timeout: 6000 });
      const resumedState = await page.evaluate(sel => {
        const row = document.querySelector(sel);
        const section = row.closest(".thread-section");
        const workingTri = row.querySelector(".trail-tri.is-working");
        return {
          inNeedsYou: Boolean(section && section.classList.contains("is-needs-you")),
          pausedCount: row.querySelectorAll(".trail-tri.is-needs-input").length,
          workingWho: workingTri ? workingTri.dataset.who : "",
          animationName: workingTri ? getComputedStyle(workingTri).animationName : "",
          detailText: row.querySelector(".thread-detail-text")?.textContent || "",
        };
      }, ROW("approval"));
      assert.deepEqual(resumedState, {
        inNeedsYou: false,
        pausedCount: 0,
        workingWho: "lead",
        animationName: "trail-pulse",
        detailText: "Team lead working",
      }, `${scheme} resume-to-working transition`);

      assert.deepEqual(errors, []);
      await context.close();
    }
    checked.push("pulse: scale + glow active with motion on, static with motion off; paused approval triangle never pulses and resumes pulsing after decision; peak-pulse working label contrast >= 4.5: " + JSON.stringify(peakReport));
  } finally {
    await browser.close();
  }
  console.log(JSON.stringify(checked));
}

main().catch(error => {
  console.error(error);
  process.exit(1);
});
