// The thread list's sections, rows and snippets (chat_thread_list.mjs): A2, A3.
import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import {
  LIST_STATE,
  NEEDS_YOU_DESCRIPTIONS,
  NEEDS_YOU_LABELS,
  SECTION_ORDER,
  SETTLED_SECTIONS,
  THREAD_MONOGRAM_PALETTE,
  THREAD_SECTION,
  THREAD_SECTION_WINDOW_CHUNK,
  THREAD_SECTION_WINDOW_SIZE,
  THREAD_SECTION_WINDOW_THRESHOLD,
  computeSectionWindowRange,
  createSectionCollapse,
  defaultThread,
  errorTextFromPayload,
  formatLiveClaims,
  formatThreadAge,
  formatThreadAgeWords,
  formatWaitingForAnotherRequest,
  groupThreadSections,
  isOrdinaryMessage,
  isSavedAskThread,
  isSettledSection,
  messageSnippet,
  plainSnippet,
  renderSectionIcon,
  renderThreadMonogram,
  renderThreadSections,
  resetThreadSectionWindows,
  safeSavedKnowledgeUrl,
  slideSectionWindow,
  snoozeChoices,
  threadDetail,
  threadMonogram,
} from "../assistant_gateway/onboarding_web/assets/chat_thread_list.mjs";
import { contrastRatio, relativeLuminance } from "../assistant_gateway/onboarding_web/assets/agent_trail.mjs";
import { byClass, fakeDocument } from "./fake_dom.mjs";

const EXAMPLES = JSON.parse(readFileSync(new URL("./fixtures/web_chat_ordinary_messages.json", import.meta.url), "utf8")).rows;
const MINUTE = 60 * 1000;

const thread = (id, fields = {}) => ({ id, sessionKey: id, title: id, lastActivityAt: 1000, ...fields });

function memoryStorage(initial = {}) {
  const values = new Map(Object.entries(initial));
  return { getItem: key => values.get(key) ?? null, setItem: (key, value) => values.set(key, value), values };
}

test("sections come in the order Needs you, Pinned, Recent, Snoozed, Dismissed, Archived, newest first", () => {
  const threads = [
    thread("archived_ask", { savedKnowledgePage: "personal/ask-20261218-0100-topic", pinned: true, needsYou: "question" }),
    thread("dismissed", { listState: LIST_STATE.DISMISSED }),
    thread("recent_old", { lastActivityAt: 10 }),
    thread("snoozed", { listState: LIST_STATE.SNOOZED }),
    thread("pinned", { pinned: true }),
    thread("waiting", { needsYou: "question", listState: LIST_STATE.SNOOZED }),
    thread("recent_new", { lastActivityAt: 20 }),
    thread("woke", { listState: LIST_STATE.WOKE, lastActivityAt: 15 }),
    thread("pinned_snoozed", { pinned: true, listState: LIST_STATE.SNOOZED }),
  ];
  const groups = groupThreadSections(threads);
  assert.deepEqual(groups.map(group => group.id), SECTION_ORDER);
  assert.deepEqual(groups.map(group => group.threads.map(item => item.id)), [
    ["waiting"],
    ["pinned"],
    ["recent_new", "woke", "recent_old"],
    ["snoozed", "pinned_snoozed"],
    ["dismissed"],
    ["archived_ask"],
  ]);
  assert.equal(isSavedAskThread(threads[0]), true);
  assert.equal(isSavedAskThread(threads[1]), false);
  assert.equal(safeSavedKnowledgeUrl("/knowledge?space=personal&page=ask-1"), "/knowledge?space=personal&page=ask-1");
  assert.equal(safeSavedKnowledgeUrl("/knowledge-other"), "");
  assert.equal(safeSavedKnowledgeUrl("javascript:alert(1)"), "");
  assert.equal(safeSavedKnowledgeUrl("https://evil.example/knowledge"), "");
});

test("only Recent shows when every other section is empty", () => {
  assert.deepEqual(groupThreadSections([]).map(group => group.id), [THREAD_SECTION.RECENT]);
});

test("the default thread is the first visible row, a hidden one only when nothing else exists", () => {
  const hidden = thread("hidden", { listState: LIST_STATE.DISMISSED, lastActivityAt: 99 });
  const pinned = thread("pinned", { pinned: true, lastActivityAt: 1 });
  assert.equal(defaultThread([hidden, thread("recent", { lastActivityAt: 50 }), pinned]), pinned);
  assert.equal(defaultThread([hidden]), hidden);
  assert.equal(defaultThread([]), null);
});

test("sections render with counts, and Snoozed and Dismissed start collapsed and stay as the person left them", () => {
  const document = fakeDocument();
  const container = document.createElement("div");
  const storage = memoryStorage();
  const collapse = createSectionCollapse(storage, "ua.webchat.sections.owner");
  const groups = groupThreadSections([
    thread("a", { needsYou: "setup" }),
    thread("b", { pinned: true }),
    thread("c"),
    thread("d", { listState: LIST_STATE.SNOOZED }),
    thread("e", { listState: LIST_STATE.DISMISSED }),
    thread("f", { listState: LIST_STATE.DISMISSED }),
  ]);
  const toggled = [];
  renderThreadSections({
    document, container, groups, collapse,
    renderRow: item => Object.assign(document.createElement("div"), { className: "thread-row", textContent: item.id }),
    onToggle: (id, collapsed) => toggled.push([id, collapsed]),
  });
  const headers = byClass(container, "thread-section-header");
  assert.deepEqual(headers.map(header => header.textContent), ["Needs you1", "Pinned1", "Recent1", "Snoozed1", "Dismissed2"]);
  assert.deepEqual(headers.map(header => header.getAttribute("aria-expanded")), ["true", "true", "true", "false", "false"]);
  assert.deepEqual(byClass(container, "thread-section-rows").map(rows => rows.hidden), [false, false, false, true, true]);
  assert.equal(headers[4].getAttribute("aria-label"), "Dismissed, 2 chats");

  headers[4].focus();
  headers[4].click();
  assert.deepEqual(toggled, [[THREAD_SECTION.DISMISSED, false]]);
  assert.equal(byClass(container, "thread-section-header")[4], headers[4], "the section opens in place");
  assert.equal(document.activeElement, headers[4], "the header keeps keyboard focus");
  assert.equal(headers[4].getAttribute("aria-expanded"), "true");
  assert.equal(byClass(container, "thread-section-rows")[4].hidden, false);
  // A reload in the same browser keeps the choice.
  const again = createSectionCollapse(storage, "ua.webchat.sections.owner");
  assert.equal(again.isCollapsed(THREAD_SECTION.DISMISSED), false);
  assert.equal(again.isCollapsed(THREAD_SECTION.SNOOZED), true);
});

test("a broken saved choice falls back to the defaults", () => {
  const collapse = createSectionCollapse(memoryStorage({ key: "{not json" }), "key");
  assert.equal(collapse.isCollapsed(THREAD_SECTION.SNOOZED), true);
  assert.equal(collapse.isCollapsed(THREAD_SECTION.RECENT), false);
});

test("the shared example rows are ordinary and give the same snippet the store's text gives", () => {
  for (const row of EXAMPLES) {
    const message = { role: row.role, content: row.content, attachments: (row.attachments || []).map(filename => ({ filename })) };
    assert.equal(isOrdinaryMessage(message), row.ordinary, row.content);
    const live = messageSnippet(message);
    if (!row.ordinary) {
      assert.equal(live, null, row.content);
      continue;
    }
    assert.deepEqual(live, { role: row.role, text: row.snippet }, row.content);
    // The gateway sends the stored text (or the file name) and the page makes the same line from it.
    const stored = row.content.trim() ? row.content : row.attachments[0];
    assert.equal(plainSnippet(stored), row.snippet, row.content);
  }
});

test("long messages are cut to one line", () => {
  const snippet = plainSnippet("word ".repeat(200));
  assert.equal(snippet.length, 160);
  assert.ok(snippet.endsWith("…"));
});

test("a row's second line is the waiting reason, else the latest message with who wrote it", () => {
  assert.deepEqual(threadDetail(thread("a", { needsYou: "credential", lastMessage: { role: "assistant", text: "Hi" } }), "Ava"),
    { kind: "waiting", text: NEEDS_YOU_LABELS.credential, description: NEEDS_YOU_DESCRIPTIONS.credential });
  assert.deepEqual(threadDetail(thread("b", { lastMessage: { role: "assistant", text: "Draft ready" } }), "Ava"),
    { kind: "message", text: "Ava: Draft ready" });
  assert.deepEqual(threadDetail(thread("c", { lastMessage: { role: "user", text: "Thanks" } }), "Ava"),
    { kind: "message", text: "You: Thanks" });
  assert.equal(threadDetail(thread("d"), "Ava"), null);
  for (const reason of ["question", "setup", "credential"]) {
    // Short enough to fit the row's second line beside part 2's agent trail (C24).
    assert.ok(NEEDS_YOU_LABELS[reason].length <= 28, reason);
    assert.ok(NEEDS_YOU_DESCRIPTIONS[reason].endsWith("."), reason);
  }
});

test("ages read now, minutes, hours, days, weeks and years", () => {
  const now = Date.UTC(2026, 10, 19, 12);
  assert.equal(formatThreadAge(now - 20 * 1000, now), "now");
  assert.equal(formatThreadAge(now - 5 * MINUTE, now), "5m");
  assert.equal(formatThreadAge(now - 3 * 60 * MINUTE, now), "3h");
  assert.equal(formatThreadAge(now - 2 * 24 * 60 * MINUTE, now), "2d");
  assert.equal(formatThreadAge(now - 15 * 24 * 60 * MINUTE, now), "2w");
  assert.equal(formatThreadAge(now - 400 * 24 * 60 * MINUTE, now), "1y");
  assert.equal(formatThreadAge(0, now), "");
});

test("the same ages in words, short enough for a row's name (F18)", () => {
  const now = Date.UTC(2026, 10, 19, 12);
  const words = minutes => formatThreadAgeWords(now - minutes * MINUTE, now);
  assert.deepEqual(
    [words(0.3), words(1), words(5), words(60), words(3 * 60), words(24 * 60), words(2 * 24 * 60), words(15 * 24 * 60), words(400 * 24 * 60)],
    ["just now", "1 minute ago", "5 minutes ago", "1 hour ago", "3 hours ago", "1 day ago", "2 days ago", "2 weeks ago", "1 year ago"],
  );
  assert.equal(formatThreadAgeWords(0, now), "");
});

test("snooze choices are worked out in local time; this evening only before 5 PM", () => {
  const hint = until => until.toISOString();
  const thursdayMorning = new Date(2026, 10, 19, 10, 30);
  const choices = snoozeChoices(thursdayMorning, hint);
  assert.deepEqual(choices.map(choice => choice.id), ["hour", "evening", "tomorrow", "next_week"]);
  const byId = Object.fromEntries(choices.map(choice => [choice.id, choice.until]));
  assert.equal(byId.hour.getTime(), thursdayMorning.getTime() + 60 * MINUTE);
  assert.deepEqual([byId.evening.getDate(), byId.evening.getHours()], [19, 18]);
  assert.deepEqual([byId.tomorrow.getDate(), byId.tomorrow.getHours()], [20, 9]);
  assert.deepEqual([byId.next_week.getDay(), byId.next_week.getDate(), byId.next_week.getHours()], [1, 23, 9]);
  assert.equal(choices[0].hint, "");
  assert.equal(choices[1].hint, byId.evening.toISOString());

  const evening = snoozeChoices(new Date(2026, 10, 19, 17, 5), hint);
  assert.deepEqual(evening.map(choice => choice.id), ["hour", "tomorrow", "next_week"]);
  const sunday = snoozeChoices(new Date(2026, 10, 22, 10, 0), hint);
  assert.deepEqual(sunday.map(choice => choice.id), ["hour", "evening", "tomorrow"], "on a Sunday tomorrow is next week");
  const monday = snoozeChoices(new Date(2026, 10, 23, 8, 0), hint).find(choice => choice.id === "next_week");
  assert.equal(monday.until.getDate(), 30, "on a Monday, next week is the following Monday");
});

test("thread status line shows waiting for another request with title and end time, and live claims (§7.8)", () => {
  const fmt = iso => iso.replace("T", " ").replace(".000Z", " UTC");
  const wf = formatWaitingForAnotherRequest(
    { type: "request", title: "Q4 Board Deck", root_task_id: "req_other", ends_by: "2026-12-07T19:45:00.000Z" },
    fmt,
  );
  assert.equal(wf.text, "Waiting for another request: Q4 Board Deck · ends 2026-12-07 19:45:00 UTC");

  const wfRes = formatWaitingForAnotherRequest(
    { type: "resource", resource: "file:team/budget.csv", ends_by: "2026-12-07T19:50:00.000Z" },
    fmt,
  );
  assert.equal(wfRes.text, "Waiting for another request (file:team/budget.csv) · ends 2026-12-07 19:50:00 UTC");

  const claims = formatLiveClaims(
    [
      { claim_id: "clm_1", resources: ["file:team/q4.md"], reason: "Drafting Q4", ends_at: "2026-12-07T19:30:00.000Z" },
      { claim_id: "clm_2", resources: ["record:schedule:s1"], reason: "Updating cadence", ends_at: "2026-12-07T19:35:00.000Z" },
    ],
    3,
    fmt,
  );
  assert.equal(claims.text, "3 live claims: file:team/q4.md, record:schedule:s1 (+1 more)");
  assert.match(claims.description, /Live claims \(3\): file:team\/q4\.md — Drafting Q4/);
  assert.match(claims.description, /\(\+1 more\)/);

  // Priority: needsYou > waitingFor > claims > lastMessage.
  const detailWaiting = threadDetail(
    thread("t1", {
      waitingFor: { type: "request", title: "Q4 Board Deck", ends_by: "2026-12-07T19:45:00.000Z" },
      claims: [{ claim_id: "clm_1", resources: ["file:team/q4.md"], ends_at: "2026-12-07T19:30:00.000Z" }],
      claimsTotal: 1,
      lastMessage: { role: "assistant", text: "Older update" },
    }),
    "Assistant",
    { formatTime: fmt },
  );
  assert.equal(detailWaiting.kind, "waiting_request");
  assert.equal(detailWaiting.text, "Waiting for another request: Q4 Board Deck · ends 2026-12-07 19:45:00 UTC");
  assert.match(detailWaiting.description, /Live claims \(1\): file:team\/q4\.md/);

  const detailNeedsYou = threadDetail(
    thread("t2", {
      needsYou: "question",
      waitingFor: { type: "request", title: "Q4 Board Deck", ends_by: "2026-12-07T19:45:00.000Z" },
    }),
    "Assistant",
    { formatTime: fmt },
  );
  assert.equal(detailNeedsYou.kind, "waiting");
  assert.equal(detailNeedsYou.text, NEEDS_YOU_LABELS.question);

  // Approval waiting copy and Needs you placement (over pinned/snoozed).
  assert.equal(NEEDS_YOU_LABELS.approval, "Needs your approval");
  assert.ok(NEEDS_YOU_DESCRIPTIONS.approval && NEEDS_YOU_DESCRIPTIONS.approval.includes("approval"));
  const approvalThread = thread("t_approval", { needsYou: "approval", pinned: true, listState: LIST_STATE.SNOOZED });
  const detailApproval = threadDetail(approvalThread, "Assistant");
  assert.deepEqual(detailApproval, {
    kind: "waiting",
    text: "Needs your approval",
    description: NEEDS_YOU_DESCRIPTIONS.approval,
  });
  const approvalGroups = groupThreadSections([approvalThread]);
  assert.equal(approvalGroups[0].id, THREAD_SECTION.NEEDS_YOU);
  assert.deepEqual(approvalGroups[0].threads.map(item => item.id), ["t_approval"]);

  const detailClaims = threadDetail(
    thread("t3", {
      claims: [{ claim_id: "clm_1", resources: ["file:team/q4.md"], ends_at: "2026-12-07T19:30:00.000Z" }],
      claimsTotal: 1,
      lastMessage: { role: "assistant", text: "Older update" },
    }),
    "Assistant",
    { formatTime: fmt },
  );
  assert.equal(detailClaims.kind, "claims");
  assert.equal(detailClaims.text, "1 live claim: file:team/q4.md");
});

test("renderThreadSections partitions primary and settled sections and preserves wrappers and scrollTop on redraw (C01)", () => {
  const document = fakeDocument();
  const container = document.createElement("div");
  const collapse = createSectionCollapse(memoryStorage(), "ua.webchat.sections.test");
  const groups = groupThreadSections([
    thread("need", { needsYou: "question" }),
    thread("pin", { pinned: true }),
    thread("rec"),
    thread("snz", { listState: LIST_STATE.SNOOZED }),
    thread("dis", { listState: LIST_STATE.DISMISSED }),
  ]);
  const contexts = [];
  const renderRow = (item, ctx) => {
    contexts.push([item.id, ctx.compact, ctx.sectionId]);
    return Object.assign(document.createElement("div"), { className: "thread-row", textContent: item.id });
  };
  renderThreadSections({ document, container, groups, collapse, renderRow });

  assert.equal(container.children.length, 2);
  const [primary, settled] = container.children;
  assert.equal(primary.className, "thread-list-primary");
  assert.equal(settled.className, "thread-list-settled");
  assert.deepEqual(byClass(primary, "thread-section").map(s => s.dataset.section), ["needs_you", "pinned", "recent"]);
  assert.deepEqual(byClass(settled, "thread-section").map(s => s.dataset.section), ["snoozed", "dismissed"]);
  assert.deepEqual(contexts, [
    ["need", false, "needs_you"],
    ["pin", false, "pinned"],
    ["rec", false, "recent"],
    ["snz", true, "snoozed"],
    ["dis", true, "dismissed"],
  ]);

  // Simulate user scrolling both containers, then redrawing on a live update.
  primary.scrollTop = 180;
  settled.scrollTop = 42;
  renderThreadSections({ document, container, groups, collapse, renderRow });
  assert.equal(container.children[0], primary, "primary wrapper node is reused");
  assert.equal(container.children[1], settled, "settled wrapper node is reused");
  assert.equal(primary.scrollTop, 180, "primary scrollTop is preserved across redraws");
  assert.equal(settled.scrollTop, 42, "settled scrollTop is preserved across redraws");

  // When no settled threads remain, the settled wrapper is removed cleanly.
  const onlyPrimary = groupThreadSections([thread("rec")]);
  renderThreadSections({ document, container, groups: onlyPrimary, collapse, renderRow });
  assert.equal(container.children.length, 1);
  assert.equal(container.children[0], primary);
  assert.equal(primary.scrollTop, 180);

  assert.equal(isSettledSection(THREAD_SECTION.SNOOZED), true);
  assert.equal(isSettledSection(THREAD_SECTION.DISMISSED), true);
  assert.equal(isSettledSection(THREAD_SECTION.ARCHIVED), true);
  assert.equal(isSettledSection(THREAD_SECTION.RECENT), false);
  assert.equal(SETTLED_SECTIONS.size, 3);
});

test("threadMonogram derives deterministic two-letter initials from title and stable colour from thread key (C04)", () => {
  assert.equal(threadMonogram("Plan the team offsite", "k1").initials, "PT");
  assert.equal(threadMonogram("Weekly infrastructure report", "k2").initials, "WI");
  assert.equal(threadMonogram("Updates", "k3").initials, "UP");
  assert.equal(threadMonogram("A", "k4").initials, "A");
  assert.equal(threadMonogram("  ... 🎉  ", "k5").initials, "CH");
  assert.equal(threadMonogram("", "k6").initials, "CH");
  assert.equal(threadMonogram("École publique", "k7").initials, "ÉP");
  // Contractions, NFD combining marks, and uppercase expansions stay clean 2-letter initials (F2).
  assert.equal(threadMonogram("Let's review Q4", "k8").initials, "LR");
  assert.equal(threadMonogram("Alice\u2019s onboarding", "k9").initials, "AO");
  assert.equal(threadMonogram("e\u0301cole publique", "k10").initials, "ÉP");
  assert.equal(threadMonogram("ß foo", "k11").initials, "SF");
  assert.equal(threadMonogram("ﬁle plan", "k12").initials, "FP");
  assert.equal(threadMonogram("O'Brien", "k13").initials, "OB");
  assert.equal(threadMonogram("ß", "k14").initials, "SS");
  assert.equal(threadMonogram("ﬁle", "k15").initials, "FI");
  assert.equal(threadMonogram("ﬃ", "k16").initials, "FF");

  // Renaming a thread updates initials but preserves its per-thread colour.
  const before = threadMonogram("Draft onboarding email", "website:web-chat:onboarding");
  const after = threadMonogram("Final welcome guide", "website:web-chat:onboarding");
  assert.equal(before.initials, "DO");
  assert.equal(after.initials, "FW");
  assert.equal(after.colorIndex, before.colorIndex);
  assert.deepEqual(after.colors, before.colors);

  // Different threads with the same title hash by key and produce distinct colours across keys.
  const indices = new Set(
    Array.from({ length: 24 }, (_, i) => threadMonogram("New Chat", `website:web-chat:new-${i}`).colorIndex),
  );
  assert.ok(indices.size >= 6, "different session keys spread across palette entries");

  // Render helper sets aria-hidden, initials, and both theme CSS variables.
  const document = fakeDocument();
  const badge = renderThreadMonogram(document, "Plan the team offsite", "website:web-chat:offsite");
  assert.equal(badge.className, "thread-monogram");
  assert.equal(badge.getAttribute("aria-hidden"), "true");
  assert.equal(badge.textContent, "PT");
  const style = badge.getAttribute("style");
  assert.match(style, /--badge-bg-light: #[0-9a-f]{6}/);
  assert.match(style, /--badge-fg-dark: #[0-9a-f]{6}/);
});

function hexLab(hex) {
  const linear = offset => {
    const channel = parseInt(hex.slice(offset, offset + 2), 16) / 255;
    return channel <= 0.03928 ? channel / 12.92 : ((channel + 0.055) / 1.055) ** 2.4;
  };
  const [r, g, b] = [1, 3, 5].map(linear);
  const x = (r * 0.4124564 + g * 0.3575761 + b * 0.1804375) / 0.95047;
  const y = (r * 0.2126729 + g * 0.7151522 + b * 0.0721750) / 1.00000;
  const z = (r * 0.0193339 + g * 0.1191920 + b * 0.9503041) / 1.08883;
  const f = t => (t > 0.008856 ? Math.cbrt(t) : 7.787 * t + 16 / 116);
  return [116 * f(y) - 16, 500 * (f(x) - f(y)), 200 * (f(y) - f(z))];
}

function cie76(firstHex, secondHex) {
  const [l1, a1, b1] = hexLab(firstHex);
  const [l2, a2, b2] = hexLab(secondHex);
  return Math.hypot(l1 - l2, a1 - a2, b1 - b2);
}

test("every THREAD_MONOGRAM_PALETTE entry exceeds WCAG AA/AAA contrast and CIE76 >= 10 separation in both themes (C06)", () => {
  assert.ok(THREAD_MONOGRAM_PALETTE.length >= 12);
  for (const theme of ["dark", "light"]) {
    for (let i = 0; i < THREAD_MONOGRAM_PALETTE.length; i += 1) {
      const { bg, fg, border } = THREAD_MONOGRAM_PALETTE[i][theme];
      const fgBg = contrastRatio(relativeLuminance(fg), relativeLuminance(bg));
      const fgBorder = contrastRatio(relativeLuminance(fg), relativeLuminance(border));
      assert.ok(fgBg >= 7.0, `palette[${i}].${theme} fg/bg contrast ${fgBg.toFixed(2)} < 7.0`);
      assert.ok(fgBorder >= 4.5, `palette[${i}].${theme} fg/border contrast ${fgBorder.toFixed(2)} < 4.5`);
      for (let j = i + 1; j < THREAD_MONOGRAM_PALETTE.length; j += 1) {
        const deltaE = cie76(bg, THREAD_MONOGRAM_PALETTE[j][theme].bg);
        assert.ok(deltaE >= 10.0, `palette[${i}] vs [${j}] ${theme} CIE76 ${deltaE.toFixed(2)} < 10.0`);
      }
    }
  }
});

test("styles.css widens desktop Web Chat panes by ~15% proportionally while preserving narrow single-column collapse (A4, C03)", () => {
  const css = readFileSync(new URL("../assistant_gateway/onboarding_web/assets/styles.css", import.meta.url), "utf8");
  assert.match(
    css,
    /\.chat-app\s*\{[^}]*width:\s*min\(1670px,\s*100%\);[^}]*grid-template-columns:\s*clamp\(300px,\s*20\.66%,\s*345px\)\s+minmax\(0,\s*1fr\);/s,
  );
  assert.match(css, /\.message-bubble\s*\{[^}]*max-width:\s*min\(875px,\s*88%\);/s);
  assert.match(css, /\.message-transient-notice\.broker-card\s*\{[^}]*max-width:\s*min\(875px,\s*100%\);/s);
  assert.match(css, /@media\s*\(max-width:\s*900px\)\s*\{[\s\S]*?\.chat-app\s*\{[^}]*grid-template-columns:\s*1fr;/);
});

test("renderSectionIcon and renderThreadSections add aria-hidden SVG icons for every section while keeping accessible labels", () => {
  const document = fakeDocument();
  const container = document.createElement("div");
  const groups = groupThreadSections([
    thread("a", { needsYou: "question" }),
    thread("b", { pinned: true }),
    thread("c"),
    thread("d", { listState: LIST_STATE.SNOOZED }),
    thread("e", { listState: LIST_STATE.DISMISSED }),
  ]);
  const collapse = createSectionCollapse(memoryStorage(), "icons");
  renderThreadSections({
    document, container, groups, collapse,
    renderRow: item => Object.assign(document.createElement("div"), { className: "thread-row", textContent: item.id }),
  });
  const headers = byClass(container, "thread-section-header");
  assert.equal(headers.length, 5);
  headers.forEach((header, idx) => {
    const icon = byClass(header, "thread-section-icon")[0];
    assert.ok(icon, `header[${idx}] renders an icon`);
    assert.equal(icon.getAttribute("aria-hidden"), "true");
    assert.equal(icon.children[0].tagName, "SVG");
  });
  assert.equal(renderSectionIcon(document, "unknown_section"), null);
});

test("styles.css applies paired side rails on system bubbles, slate fill on live progress, blue section headers, and 1.5x hover preview", () => {
  const css = readFileSync(new URL("../assistant_gateway/onboarding_web/assets/styles.css", import.meta.url), "utf8");
  assert.match(css, /\.live-progress-bubble\s*\{[^}]*background:\s*rgba\(235,\s*240,\s*246,\s*0\.92\);/s);
  assert.match(css, /:root\[data-color-mode="dark"\]\s+\.live-progress-bubble\s*\{[^}]*background:\s*rgba\(35,\s*42,\s*52,\s*0\.92\);/s);
  assert.match(css, /\.message-bubble\.is-system\s*\{[^}]*border-left:\s*2\.5px solid[^;]*;[^}]*border-right:\s*2\.5px solid[^;]*;/s);
  assert.match(css, /:root\[data-color-mode="dark"\]\s+\.message-bubble\.is-system\s*\{[^}]*border-left-color:[^;]*;[^}]*border-right-color:[^;]*;/s);
  assert.match(css, /\.thread-preview\s*\{[^}]*width:\s*min\(510px,\s*calc\(100vw - 16px\)\);/s);
  assert.match(css, /\.thread-preview-text\s*\{[^}]*line-clamp:\s*3;/s);
  assert.match(css, /\.thread-section-header\s*\{[^}]*color:\s*var\(--ocean\);/s);
  assert.match(css, /:root\[data-color-mode="dark"\]\s+\.thread-section-header\s*\{[^}]*color:\s*#6bc6ee;/s);
});

test("Feature 3: sections <= 40 rows render unchanged while sections > 40 rows mount <= 50 rows and slide in 25-row chunks", () => {
  assert.equal(THREAD_SECTION_WINDOW_THRESHOLD, 40);
  assert.equal(THREAD_SECTION_WINDOW_SIZE, 50);
  assert.equal(THREAD_SECTION_WINDOW_CHUNK, 25);

  const document = fakeDocument();
  const container = document.createElement("div");
  const collapse = createSectionCollapse(memoryStorage(), "windowing");
  const makeRow = item => {
    const row = document.createElement("div");
    row.className = "thread-row";
    row.dataset.sessionKey = item.sessionKey;
    const btn = document.createElement("button");
    btn.className = "thread-button";
    btn.textContent = item.id;
    btn.focus = () => { document.activeElement = btn; };
    row.appendChild(btn);
    return row;
  };

  // Normal section (exactly 40 rows) renders all 40 rows with no window metadata.
  const normalThreads = Array.from({ length: 40 }, (_, i) =>
    thread(`norm-${i}`, { lastActivityAt: 10000 - i }),
  );
  renderThreadSections({
    document, container, groups: groupThreadSections(normalThreads), collapse, renderRow: makeRow,
  });
  const normalRowsEl = byClass(container, "thread-section-rows")[0];
  assert.equal(normalRowsEl.children.length, 40);
  assert.equal(normalRowsEl.dataset.windowTotal, undefined);

  // Large Recent (120 rows) + large collapsed Dismissed (380 rows).
  const largeRecent = Array.from({ length: 120 }, (_, i) =>
    thread(`rec-${i}`, { lastActivityAt: 20000 - i }),
  );
  const largeDismissed = Array.from({ length: 380 }, (_, i) =>
    thread(`dis-${i}`, { listState: LIST_STATE.DISMISSED, lastActivityAt: 10000 - i }),
  );
  const largeGroups = groupThreadSections([...largeRecent, ...largeDismissed]);
  renderThreadSections({
    document, container, groups: largeGroups, collapse, renderRow: makeRow,
    activeSessionKey: "rec-0",
  });

  const primary = byClass(container, "thread-list-primary")[0];
  const settled = byClass(container, "thread-list-settled")[0];
  const recentRows = byClass(primary, "thread-section-rows")[0];
  const dismissedSection = byClass(settled, "thread-section")[0];
  const dismissedRows = byClass(dismissedSection, "thread-section-rows")[0];
  const dismissedCount = byClass(dismissedSection, "thread-section-count")[0];

  assert.equal(recentRows.children.length, 50);
  assert.equal(recentRows.dataset.windowStart, "0");
  assert.equal(recentRows.dataset.windowEnd, "50");
  assert.equal(recentRows.dataset.windowTotal, "120");
  assert.equal(dismissedCount.textContent, "380", "header always shows full count");
  assert.equal(dismissedRows.hidden, true);
  assert.equal(dismissedRows.children.length, 0, "collapsed large section mounts 0 rows");

  // Expanding Dismissed mounts <= 50 rows in place while keeping header count 380.
  const dismissedHeader = byClass(dismissedSection, "thread-section-header")[0];
  dismissedHeader.dispatchEvent(new Event("click"));
  assert.equal(dismissedRows.hidden, false);
  assert.equal(dismissedRows.children.length, 50);
  assert.equal(dismissedRows.dataset.windowStart, "0");
  assert.equal(dismissedRows.dataset.windowEnd, "50");

  // Scrolling down near bottom inside .thread-list-primary slides Recent by 25 rows.
  primary.clientHeight = 400;
  primary.scrollHeight = 2000;
  primary.scrollTop = 1520; // distance from bottom = 80 <= 180
  primary.dispatchEvent(new Event("scroll"));
  assert.equal(recentRows.children.length, 50);
  assert.equal(recentRows.dataset.windowStart, "25");
  assert.equal(recentRows.dataset.windowEnd, "75");
  assert.equal(recentRows.children[0].dataset.sessionKey, "rec-25");

  // Scroll down once more -> [50, 100).
  primary.scrollTop = 1560;
  primary.dispatchEvent(new Event("scroll"));
  assert.equal(recentRows.dataset.windowStart, "50");
  assert.equal(recentRows.dataset.windowEnd, "100");

  // Scroll up near top -> slides back up by 25 to [25, 75).
  primary.scrollTop = 80;
  primary.dispatchEvent(new Event("scroll"));
  assert.equal(recentRows.dataset.windowStart, "25");
  assert.equal(recentRows.dataset.windowEnd, "75");

  // Selecting an active thread outside the current window brings it into the mounted
  // window and scrolls only the wrapper (never scrollIntoView) so it is visible (C21, C22).
  let scrollIntoViewCalls = 0;
  primary.getBoundingClientRect = () => ({ top: 0, bottom: 400, height: 400 });
  const trackingRow = item => {
    const row = makeRow(item);
    row.scrollIntoView = () => { scrollIntoViewCalls += 1; };
    row.getBoundingClientRect = () => {
      const rowsEl = byClass(primary, "thread-section-rows")[0];
      const idx = rowsEl ? rowsEl.children.indexOf(row) : -1;
      const top = 30 + Math.max(0, idx) * 40 - Number(primary.scrollTop || 0);
      return { top, bottom: top + 40, height: 40 };
    };
    return row;
  };
  renderThreadSections({
    document, container, groups: largeGroups, collapse, renderRow: trackingRow,
    activeSessionKey: "rec-110",
  });
  const updatedRecentRows = byClass(primary, "thread-section-rows")[0];
  assert.equal(updatedRecentRows.children.length, 50);
  const activeRowEl = updatedRecentRows.children.find(row => row.dataset.sessionKey === "rec-110");
  assert.ok(activeRowEl, "newly selected active row is visible inside the mounted window");
  assert.equal(scrollIntoViewCalls, 0, "C22: wrapper scrollTop is adjusted directly without scrollIntoView");
  const activeRect = activeRowEl.getBoundingClientRect();
  assert.ok(activeRect.top >= 0 && activeRect.bottom <= 400, "active row lies inside wrapper viewport");
  const revealedScrollTop = primary.scrollTop;
  assert.ok(revealedScrollTop > 80, "wrapper scrollTop moved down to reveal deep active row");

  // Routine redraw with unchanged activeSessionKey preserves scrollTop without re-scrolling.
  renderThreadSections({
    document, container, groups: largeGroups, collapse, renderRow: trackingRow,
    activeSessionKey: "rec-110",
  });
  assert.equal(scrollIntoViewCalls, 0);
  assert.equal(primary.scrollTop, revealedScrollTop);

  // Pure range and slide helpers check boundary clamping cleanly.
  assert.deepEqual(slideSectionWindow({ start: 0, end: 50 }, 120, "up"), { moved: false, start: 0, end: 50 });
  assert.deepEqual(slideSectionWindow({ start: 70, end: 120 }, 120, "down"), { moved: false, start: 70, end: 120 });
  assert.equal(computeSectionWindowRange(normalThreads).windowed, false);
});

test("C07(d): crossing the 40-row threshold in either direction keeps the focused row mounted", () => {
  const document = fakeDocument();
  const container = document.createElement("div");
  const collapse = createSectionCollapse(memoryStorage(), "threshold-cross");
  const makeRow = item => {
    const row = document.createElement("div");
    row.className = "thread-row";
    row.dataset.sessionKey = item.sessionKey;
    const btn = document.createElement("button");
    btn.className = "thread-button";
    btn.textContent = item.id;
    row.appendChild(btn);
    return row;
  };

  // Start at 40 rows (unwindowed), focus row-35 (near the bottom).
  const forty = Array.from({ length: 40 }, (_, i) => thread(`row-${i}`, { lastActivityAt: 1000 - i }));
  renderThreadSections({
    document, container, groups: groupThreadSections(forty), collapse, renderRow: makeRow,
    focusedSessionKey: "row-35",
  });
  let rowsEl = byClass(container, "thread-section-rows")[0];
  assert.equal(rowsEl.children.length, 40);
  assert.equal(rowsEl.dataset.windowTotal, undefined);

  // Grow to 75 rows (crossing >40 upward) while row-60 is focused -> windowed to 50 rows containing row-60.
  const seventyFive = Array.from({ length: 75 }, (_, i) => thread(`row-${i}`, { lastActivityAt: 1000 - i }));
  renderThreadSections({
    document, container, groups: groupThreadSections(seventyFive), collapse, renderRow: makeRow,
    focusedSessionKey: "row-60",
  });
  rowsEl = byClass(container, "thread-section-rows")[0];
  assert.equal(rowsEl.children.length, 50);
  assert.equal(rowsEl.dataset.windowTotal, "75");
  assert.ok(rowsEl.children.some(row => row.dataset.sessionKey === "row-60"));

  // Shrink back to 38 rows (crossing <=40 downward) while row-20 is focused -> unwindowed, all 38 mounted.
  const thirtyEight = Array.from({ length: 38 }, (_, i) => thread(`row-${i}`, { lastActivityAt: 1000 - i }));
  renderThreadSections({
    document, container, groups: groupThreadSections(thirtyEight), collapse, renderRow: makeRow,
    focusedSessionKey: "row-20",
  });
  rowsEl = byClass(container, "thread-section-rows")[0];
  assert.equal(rowsEl.children.length, 38);
  assert.equal(rowsEl.dataset.windowTotal, undefined);
  assert.ok(rowsEl.children.some(row => row.dataset.sessionKey === "row-20"));
});

test("C20 & C21 layout shim: Home from Dismissed keeps Snoozed visible, scroll-up preserves anchor offset, and first-draw reveals deep active row", () => {
  const ROW_H = 40;
  const HEADER_H = 30;
  const VIEW_H = 400;

  function attachLayout(wrapper) {
    wrapper.clientHeight = VIEW_H;
    wrapper.scrollTop = Number(wrapper.scrollTop || 0);
    wrapper.getBoundingClientRect = () => ({ top: 0, bottom: VIEW_H, height: VIEW_H });

    function computePositions() {
      let y = 0;
      const positions = new Map();
      for (const section of wrapper.children) {
        const header = section.children[0];
        const rowsEl = section.children[1];
        positions.set(header, { top: y, height: HEADER_H });
        y += HEADER_H;
        if (!rowsEl.hidden) {
          const rowsStart = y;
          for (const row of rowsEl.children) {
            positions.set(row, { top: y, height: ROW_H });
            y += ROW_H;
          }
          positions.set(rowsEl, { top: rowsStart, height: y - rowsStart });
        } else {
          positions.set(rowsEl, { top: y, height: 0 });
        }
      }
      wrapper.scrollHeight = y;
      return positions;
    }

    function wireNode(node) {
      node.getBoundingClientRect = () => {
        const pos = computePositions().get(node) || { top: 0, height: 0 };
        const top = pos.top - Number(wrapper.scrollTop || 0);
        return { top, bottom: top + pos.height, height: pos.height };
      };
      node.scrollIntoView = () => {
        const pos = computePositions().get(node);
        if (!pos) return;
        const top = pos.top - Number(wrapper.scrollTop || 0);
        if (top < 0) {
          wrapper.scrollTop = pos.top;
        } else if (top + pos.height > VIEW_H) {
          wrapper.scrollTop = Math.max(0, pos.top + pos.height - VIEW_H);
        }
      };
    }

    return { wireAll() {
      for (const section of wrapper.children) {
        wireNode(section.children[0]);
        wireNode(section.children[1]);
        for (const row of section.children[1].children) wireNode(row);
      }
    } };
  }

  // (a) C20 Home jump: Snoozed (10 rows, 400px) above expanded Dismissed (120 rows at [50, 100)).
  const documentA = fakeDocument();
  const containerA = documentA.createElement("div");
  const storageA = memoryStorage({
    c20: JSON.stringify({ snoozed: false, dismissed: false }),
  });
  const collapseA = createSectionCollapse(storageA, "c20");
  let settledLayout = null;
  const makeRowA = item => {
    const row = documentA.createElement("div");
    row.className = "thread-row";
    row.dataset.sessionKey = item.sessionKey;
    row.textContent = item.id;
    return row;
  };
  const snoozed = Array.from({ length: 10 }, (_, i) =>
    thread(`snz-${i}`, { listState: LIST_STATE.SNOOZED, lastActivityAt: 10000 - i }),
  );
  const dismissed = Array.from({ length: 120 }, (_, i) =>
    thread(`dis-${i}`, { listState: LIST_STATE.DISMISSED, lastActivityAt: 5000 - i }),
  );
  renderThreadSections({
    document: documentA, container: containerA, groups: groupThreadSections([...snoozed, ...dismissed]),
    collapse: collapseA, renderRow: makeRowA,
  });
  const settled = byClass(containerA, "thread-list-settled")[0];
  settledLayout = attachLayout(settled);
  settledLayout.wireAll();

  // Scroll down twice through Dismissed to reach [50, 100).
  settled.scrollTop = 2000;
  settled.dispatchEvent(new Event("scroll"));
  settledLayout.wireAll();
  settled.scrollTop = 2100;
  settled.dispatchEvent(new Event("scroll"));
  settledLayout.wireAll();
  const dismissedRows = byClass(settled, "thread-section-rows")[1];
  assert.equal(dismissedRows.dataset.windowStart, "50");
  assert.equal(dismissedRows.dataset.windowEnd, "100");

  // Press Home (scrollTop = 0): Snoozed stays visible at scrollTop === 0, and
  // off-screen Dismissed resets cleanly to [0, 50) without yanking scrollTop.
  settled.scrollTop = 0;
  settled.dispatchEvent(new Event("scroll"));
  settledLayout.wireAll();
  assert.equal(settled.scrollTop, 0, "Home jump must keep scrollTop at 0 with Snoozed visible");
  assert.equal(dismissedRows.dataset.windowStart, "0");
  assert.equal(dismissedRows.dataset.windowEnd, "50");

  // (b) C20 step-by-step scroll up through Recent preserves visible anchor row's screen offset.
  const documentB = fakeDocument();
  const containerB = documentB.createElement("div");
  const collapseB = createSectionCollapse(memoryStorage(), "c20b");
  const recent = Array.from({ length: 120 }, (_, i) => thread(`rec-${i}`, { lastActivityAt: 20000 - i }));
  let primary = null;
  let primaryLayout = null;
  const makeRowB = item => {
    const row = documentB.createElement("div");
    row.className = "thread-row";
    row.dataset.sessionKey = item.sessionKey;
    row.textContent = item.id;
    row.getBoundingClientRect = () => {
      if (!primary) return { top: 0, bottom: 0, height: 0 };
      const rowsEl = byClass(primary, "thread-section-rows")[0];
      const idx = rowsEl.children.indexOf(row);
      const top = HEADER_H + idx * ROW_H - Number(primary.scrollTop || 0);
      return { top, bottom: top + ROW_H, height: ROW_H };
    };
    return row;
  };
  renderThreadSections({
    document: documentB, container: containerB, groups: groupThreadSections(recent),
    collapse: collapseB, renderRow: makeRowB,
  });
  primary = byClass(containerB, "thread-list-primary")[0];
  primaryLayout = attachLayout(primary);
  primaryLayout.wireAll();

  // Slide down twice to [50, 100).
  primary.scrollTop = 1600;
  primary.dispatchEvent(new Event("scroll"));
  primary.scrollTop = 1650;
  primary.dispatchEvent(new Event("scroll"));
  const recentRows = byClass(primary, "thread-section-rows")[0];
  assert.equal(recentRows.dataset.windowStart, "50");

  // Step up near the top of [50, 100): row rec-52 sits at y = 30 + 2*40 - 100 = 10px before slide.
  primary.scrollTop = 100;
  const beforeRow = recentRows.children.find(r => r.dataset.sessionKey === "rec-52");
  const beforeOffset = beforeRow.getBoundingClientRect().top;
  assert.equal(beforeOffset, 10);
  primary.dispatchEvent(new Event("scroll"));
  assert.equal(recentRows.dataset.windowStart, "25");
  const afterRow = recentRows.children.find(r => r.dataset.sessionKey === "rec-52");
  assert.ok(afterRow, "anchor row stays mounted after upward slide");
  assert.equal(afterRow.getBoundingClientRect().top, beforeOffset, "anchor row keeps exact screen offset");

  // Pressing Home (scrollTop = 0) from [25, 75) resets directly to [0, 50) without bouncing back down.
  primary.scrollTop = 0;
  primary.dispatchEvent(new Event("scroll"));
  assert.equal(primary.scrollTop, 0, "Home jump in Recent keeps scrollTop at 0");
  assert.equal(recentRows.dataset.windowStart, "0");
  assert.equal(recentRows.dataset.windowEnd, "50");

  // (c) C21 + C22 first draw with restored selection at row 110 of 120 brings rec-110 into view
  // by adjusting wrapper.scrollTop directly (never scrollIntoView, so narrow stacked layouts do
  // not scroll the document away from the composer).
  const documentC = fakeDocument();
  const origCreateC = documentC.createElement;
  documentC.createElement = tag => {
    const el = origCreateC(tag);
    el.getBoundingClientRect = () => (
      el.className === "thread-list-primary"
        ? { top: 0, bottom: VIEW_H, height: VIEW_H }
        : { top: 0, bottom: 0, height: 0 }
    );
    return el;
  };
  const containerC = documentC.createElement("div");
  const collapseC = createSectionCollapse(memoryStorage(), "c21");
  let scrollIntoViewCalledC = false;
  const makeRowC = item => {
    const row = documentC.createElement("div");
    row.className = "thread-row";
    row.dataset.sessionKey = item.sessionKey;
    row.textContent = item.id;
    row.scrollIntoView = () => { scrollIntoViewCalledC = true; };
    row.getBoundingClientRect = () => {
      const p = byClass(containerC, "thread-list-primary")[0];
      const rowsEl = p ? byClass(p, "thread-section-rows")[0] : null;
      const idx = rowsEl ? rowsEl.children.indexOf(row) : -1;
      const top = HEADER_H + Math.max(0, idx) * ROW_H - Number((p && p.scrollTop) || 0);
      return { top, bottom: top + ROW_H, height: ROW_H };
    };
    return row;
  };
  renderThreadSections({
    document: documentC, container: containerC, groups: groupThreadSections(recent),
    collapse: collapseC, renderRow: makeRowC, activeSessionKey: "rec-110",
  });
  const primaryC = byClass(containerC, "thread-list-primary")[0];
  const rowsC = byClass(primaryC, "thread-section-rows")[0];
  const activeRowC = rowsC.children.find(r => r.dataset.sessionKey === "rec-110");
  assert.ok(activeRowC, "first draw mounts deep restored active row");
  assert.equal(scrollIntoViewCalledC, false, "C22: first-draw reveal never calls scrollIntoView");
  assert.ok(primaryC.scrollTop > 0, "scrollTop moves past 0 so user can scroll upward to rec-0");
  const activeBoxC = activeRowC.getBoundingClientRect();
  assert.ok(activeBoxC.top >= 0 && activeBoxC.bottom <= VIEW_H, "deep active row is scrolled into wrapper view");

  // Switching from deep rec-110 back to rec-0 at the top shifts window to [0, 50)
  // and scrolls wrapper.scrollTop upward directly without calling scrollIntoView (C22).
  renderThreadSections({
    document: documentC, container: containerC, groups: groupThreadSections(recent),
    collapse: collapseC, renderRow: makeRowC, activeSessionKey: "rec-0",
  });
  const topRowC = byClass(primaryC, "thread-section-rows")[0].children.find(r => r.dataset.sessionKey === "rec-0");
  assert.ok(topRowC, "top active row is mounted after window shift");
  assert.equal(scrollIntoViewCalledC, false, "C22: upward reveal also avoids scrollIntoView");
  const topBoxC = topRowC.getBoundingClientRect();
  assert.ok(topBoxC.top >= 0 && topBoxC.bottom <= VIEW_H, "top active row is visible inside wrapper");
});

test("F2 & F5: collapse/re-expand, wrapper rebuild, sign-out reset, and Home focus preservation", () => {
  const ROW_H = 40;
  const HEADER_H = 30;
  const VIEW_H = 400;

  const document = fakeDocument();
  const origCreate = document.createElement;
  document.createElement = tag => {
    const el = origCreate(tag);
    el.getBoundingClientRect = () => (
      el.className === "thread-list-primary" || el.className === "thread-list-settled"
        ? { top: 0, bottom: VIEW_H, height: VIEW_H }
        : { top: 0, bottom: 0, height: 0 }
    );
    return el;
  };
  const container = document.createElement("div");
  const collapse = createSectionCollapse(memoryStorage({ f2: JSON.stringify({ dismissed: false }) }), "f2");
  let scrollIntoViewCalls = 0;

  const makeRow = item => {
    const row = document.createElement("div");
    row.className = "thread-row";
    row.dataset.sessionKey = item.sessionKey;
    const btn = document.createElement("button");
    btn.className = "thread-button";
    btn.textContent = item.id;
    btn.focus = () => { document.activeElement = btn; };
    row.scrollIntoView = () => { scrollIntoViewCalls += 1; };
    row.getBoundingClientRect = () => {
      const wrapper = byClass(container, "thread-list-primary")[0] || byClass(container, "thread-list-settled")[0];
      const rowsEl = row.parentNode;
      const idx = rowsEl ? rowsEl.children.indexOf(row) : -1;
      const top = HEADER_H + Math.max(0, idx) * ROW_H - Number((wrapper && wrapper.scrollTop) || 0);
      return { top, bottom: top + ROW_H, height: ROW_H };
    };
    row.appendChild(btn);
    return row;
  };

  // (1) F5: Home jump (scrollTop = 0) from [25, 75) preserves keyboard focus on row 30 remaining in [0, 50).
  const recent = Array.from({ length: 120 }, (_, i) => thread(`rec-${i}`, { lastActivityAt: 20000 - i }));
  renderThreadSections({
    document, container, groups: groupThreadSections(recent), collapse, renderRow: makeRow,
  });
  const primary = byClass(container, "thread-list-primary")[0];
  primary.clientHeight = VIEW_H;
  primary.scrollHeight = 2030;
  primary.scrollTop = 1600;
  primary.dispatchEvent(new Event("scroll"));
  const recentRows = byClass(primary, "thread-section-rows")[0];
  assert.equal(recentRows.dataset.windowStart, "25");
  const row30Btn = recentRows.children.find(r => r.dataset.sessionKey === "rec-30").children[0];
  row30Btn.focus();
  assert.equal(document.activeElement, row30Btn);

  primary.scrollTop = 0;
  primary.dispatchEvent(new Event("scroll"));
  assert.equal(recentRows.dataset.windowStart, "0");
  assert.equal(recentRows.dataset.windowEnd, "50");
  const rebuiltRow30Btn = recentRows.children.find(r => r.dataset.sessionKey === "rec-30").children[0];
  assert.equal(document.activeElement, rebuiltRow30Btn, "F5: focus stays on row 30 across silent reset to [0, 50)");

  // (2) F2 collapse/re-expand: scroll Recent to [50, 100), collapse and re-expand -> starts at [0, 50)
  // rather than stranding rows 0..49 above scrollTop=0.
  primary.scrollTop = 1600;
  primary.dispatchEvent(new Event("scroll"));
  primary.scrollTop = 1650;
  primary.dispatchEvent(new Event("scroll"));
  assert.equal(recentRows.dataset.windowStart, "50");
  const header = byClass(primary, "thread-section-header")[0];
  header.dispatchEvent(new Event("click")); // collapse
  assert.equal(recentRows.hidden, true);
  assert.equal(recentRows.children.length, 0);
  primary.scrollTop = 0;
  header.dispatchEvent(new Event("click")); // re-expand
  assert.equal(recentRows.hidden, false);
  assert.equal(recentRows.dataset.windowStart, "0", "F2: re-expanding cleared section starts at 0");
  assert.equal(recentRows.dataset.windowEnd, "50");

  // (2b) F2 collapse/re-expand with a deep activeKey reveals it directly via wrapper.scrollTop (C22).
  renderThreadSections({
    document, container, groups: groupThreadSections(recent), collapse, renderRow: makeRow,
    activeSessionKey: "rec-110",
  });
  const header2 = byClass(primary, "thread-section-header")[0];
  const recentRows2 = byClass(primary, "thread-section-rows")[0];
  header2.dispatchEvent(new Event("click")); // collapse
  primary.scrollTop = 0;
  header2.dispatchEvent(new Event("click")); // re-expand with active rec-110
  assert.ok(Number(recentRows2.dataset.windowStart) > 0);
  assert.ok(primary.scrollTop > 0, "F2: expanding with deep activeKey adjusts wrapper.scrollTop directly");
  assert.equal(scrollIntoViewCalls, 0, "F2/C22: expand reveal does not call scrollIntoView");

  // (3) F2 sign-out / new-user sign-in on same container: resetThreadSectionWindows + fresh wrapper reset.
  primary.scrollTop = 1600;
  primary.dispatchEvent(new Event("scroll"));
  resetThreadSectionWindows(container);
  container.replaceChildren();
  const userBRecent = Array.from({ length: 100 }, (_, i) => thread(`userb-${i}`, { lastActivityAt: 30000 - i }));
  renderThreadSections({
    document, container, groups: groupThreadSections(userBRecent),
    collapse: createSectionCollapse(memoryStorage(), "f2-userb"),
    renderRow: makeRow,
    activeSessionKey: "userb-0",
  });
  const primaryB = byClass(container, "thread-list-primary")[0];
  const rowsB = byClass(primaryB, "thread-section-rows")[0];
  assert.equal(rowsB.dataset.windowStart, "0", "F2: User B starts at windowStart=0 after sign-out reset");
  assert.equal(rowsB.dataset.windowEnd, "50");
  assert.equal(rowsB.children[0].dataset.sessionKey, "userb-0");

  // (4) F2 fresh wrapper rebuild without explicit resetThreadSectionWindows also clears stale non-zero windows.
  primaryB.clientHeight = VIEW_H;
  primaryB.scrollHeight = 2030;
  primaryB.scrollTop = 1600;
  primaryB.dispatchEvent(new Event("scroll"));
  assert.equal(rowsB.dataset.windowStart, "25");
  container.replaceChildren(); // simulates empty list / wrapper teardown
  renderThreadSections({
    document, container, groups: groupThreadSections(userBRecent),
    collapse: createSectionCollapse(memoryStorage(), "f2-rebuild"),
    renderRow: makeRow,
    activeSessionKey: "userb-0",
  });
  const rebuiltRows = byClass(container, "thread-section-rows")[0];
  assert.equal(rebuiltRows.dataset.windowStart, "0", "F2: newly created wrapper clears stale non-zero window");
});

test("errorTextFromPayload extracts string message, nested error.message, and string error cleanly (C36)", () => {
  assert.equal(
    errorTextFromPayload({ message: "  Top-level message.  ", error: { message: "Nested" } }),
    "Top-level message.",
  );
  assert.equal(
    errorTextFromPayload({
      status: "refused",
      code: "thread_saved",
      error: { code: "thread_saved", message: "  Saved conversation is read-only.  " },
    }),
    "Saved conversation is read-only.",
  );
  assert.equal(errorTextFromPayload({ error: "  Plain error text.  " }), "Plain error text.");
  assert.equal(errorTextFromPayload({ message: "   ", error: { code: "thread_saved" } }), "");
  assert.equal(errorTextFromPayload({ error: { code: "x", message: "   " } }), "");
  assert.equal(errorTextFromPayload({}), "");
  assert.equal(errorTextFromPayload(null), "");
  assert.equal(errorTextFromPayload("not an object"), "");
});
