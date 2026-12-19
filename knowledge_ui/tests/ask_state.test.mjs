import test from "node:test";
import assert from "node:assert/strict";
import { JSDOM } from "jsdom";
import createDOMPurify from "dompurify";
import {
  ASK_QUICK_ACTIONS,
  clampFloatingWindowPosition,
  cleanSearchSnippet,
  findNewPageProposals,
  formatSentStamp,
  hasNewTerminalAskReply,
  isDefinitePreAcceptanceRefusal,
  isTerminalAskReply,
  mergeAskTimeline,
  renderAskMessageHtml,
  shouldKeepAskStreamOpen,
} from "../src/workspace/askState.mjs";

const { window } = new JSDOM("");
const dompurify = createDOMPurify(window);

test("ASK_QUICK_ACTIONS provides all five brief quick actions", () => {
  const labels = ASK_QUICK_ACTIONS.map(a => a.label);
  assert.deepEqual(labels, [
    "Explain this",
    "Summarize",
    "Find sources",
    "Suggest an edit",
    "Make a checklist",
  ]);
});

test("shouldKeepAskStreamOpen enforces C09 stream lifecycle strictly", () => {
  assert.equal(
    shouldKeepAskStreamOpen({ askOpen: true, minimized: false, expectingReply: true, pageVisible: true }),
    true,
  );
  assert.equal(
    shouldKeepAskStreamOpen({ askOpen: true, minimized: false, expectingReply: false, pageVisible: true }),
    false,
  );
  assert.equal(
    shouldKeepAskStreamOpen({ askOpen: true, minimized: true, expectingReply: true, pageVisible: true }),
    false,
  );
  assert.equal(
    shouldKeepAskStreamOpen({ askOpen: false, minimized: false, expectingReply: true, pageVisible: true }),
    false,
  );
  assert.equal(
    shouldKeepAskStreamOpen({ askOpen: true, minimized: false, expectingReply: true, pageVisible: false }),
    false,
  );
});

test("formatSentStamp summarizes server-confirmed knowledge_view and returns empty string when absent", () => {
  assert.equal(formatSentStamp(null), "");
  assert.equal(formatSentStamp({}), "");
  assert.equal(
    formatSentStamp({
      page: "team/release-process",
      revision: 7,
      section_heading: "Rollback",
      section_pinned: true,
      blocks_in_view: [
        { id: "b1", label: "First" },
        { id: "b2", label: "Second" },
      ],
      selection: { text: "Stop new changes.", char_count: 17, shortened: false },
    }),
    "Sent with team/release-process r7 · Rollback (pinned) · 2 blocks · selection (17 chars)",
  );
});

test("clampFloatingWindowPosition keeps dragged window within viewport margins", () => {
  assert.deepEqual(
    clampFloatingWindowPosition({
      left: -100,
      top: -50,
      width: 420,
      height: 600,
      viewportWidth: 1280,
      viewportHeight: 800,
    }),
    { left: 12, top: 12 },
  );
  assert.deepEqual(
    clampFloatingWindowPosition({
      left: 2000,
      top: 1500,
      width: 420,
      height: 600,
      viewportWidth: 1280,
      viewportHeight: 800,
    }),
    { left: 848, top: 188 },
  );
});

test("mergeAskTimeline replaces optimistic messages, dedupes by message_id, preserves dividers/proposals, and attaches confirmed stamps", () => {
  const sentViewsByClientId = new Map([
    ["req-1", { page: "team/ops", revision: 3, section_heading: "Rollback" }],
  ]);
  const initial = [
    { kind: "divider", id: "div-1", pageKey: "team/ops", label: "Now looking at Ops" },
    {
      kind: "message",
      id: "client:req-1",
      messageId: "",
      clientRequestId: "req-1",
      role: "user",
      content: "Explain rollback",
      pending: true,
      sentKnowledgeView: null,
    },
  ];

  const afterSend = mergeAskTimeline(
    initial,
    [
      {
        message_id: "m-101",
        client_request_id: "req-1",
        role: "user",
        content: "Explain rollback",
        session_sequence: 1,
        event_sequence: 10,
      },
    ],
    { sentViewsByClientId },
  );
  assert.equal(afterSend.length, 2);
  assert.equal(afterSend[0].kind, "divider");
  assert.equal(afterSend[1].messageId, "m-101");
  assert.equal(afterSend[1].pending, false);
  assert.equal(afterSend[1].sentKnowledgeView.page, "team/ops");

  const afterReply = mergeAskTimeline(
    afterSend,
    [
      {
        message_id: "m-101",
        client_request_id: "req-1",
        role: "user",
        content: "Explain rollback",
      },
      {
        message_id: "m-102",
        role: "assistant",
        content: "See [Rollback](/knowledge?space=team&page=ops#rollback).",
      },
    ],
    { sentViewsByClientId },
  );
  assert.equal(afterReply.length, 3);
  assert.equal(afterReply[1].sentKnowledgeView.revision, 3);
  assert.equal(afterReply[2].role, "assistant");
});

test("findNewPageProposals returns only new pending proposals for the active page", () => {
  const known = new Set(["contrib-old"]);
  const contributions = [
    { contribution_id: "contrib-old", space: "team", page: "ops", status: "pending", title: "Old" },
    { contribution_id: "contrib-other", space: "team", page: "other", status: "pending", title: "Other" },
    { contribution_id: "contrib-closed", space: "team", page: "ops", status: "published", title: "Published" },
    {
      contribution_id: "contrib-new",
      space: "team",
      page: "ops",
      status: "pending",
      title: "Tighten rollback steps",
      summary: "Clarify freeze trigger",
      author_name: "TeamLead",
    },
  ];

  const fresh = findNewPageProposals(known, contributions, { space: "team", pageSlug: "ops" });
  assert.equal(fresh.length, 1);
  assert.equal(fresh[0].id, "contrib-new");
  assert.equal(fresh[0].title, "Tighten rollback steps");
  assert.equal(fresh[0].summary, "Clarify freeze trigger");
});

test("renderAskMessageHtml strips scripts and unsafe links from assistant replies", () => {
  const html = renderAskMessageHtml(
    'See [Rollback](/knowledge?space=team&page=ops#rollback) and [bad](javascript:alert(1)) <script>alert(1)</script>',
    { dompurify },
  );
  const doc = new JSDOM(`<div>${html}</div>`).window.document;
  assert.equal(doc.querySelectorAll("script").length, 0);
  const links = Array.from(doc.querySelectorAll("a"));
  assert.equal(links.length, 1);
  assert.equal(links[0].getAttribute("href"), "/knowledge?space=team&page=ops#rollback");
});

test("cleanSearchSnippet strips complete and truncated leading design front matter (C14)", () => {
  assert.equal(
    cleanSearchSnippet("---\ndesign:\n  style: blueprint\n  accent: cobalt\n---\nRollback gate checklist"),
    "Rollback gate checklist",
  );
  assert.equal(
    cleanSearchSnippet("---\ndesign:\n  style: blueprint\n  accent: cobalt\nRollback gate checklist"),
    "Rollback gate checklist",
  );
  assert.equal(cleanSearchSnippet("Ordinary search snippet text"), "Ordinary search snippet text");
});

test("F1/F3 reply and refusal helpers ignore guidance acks and prior history replies", () => {
  assert.equal(isDefinitePreAcceptanceRefusal({ status: 400 }), true);
  assert.equal(isDefinitePreAcceptanceRefusal({ status: 404 }), true);
  assert.equal(isDefinitePreAcceptanceRefusal({ status: 422 }), true);
  assert.equal(isDefinitePreAcceptanceRefusal({ status: 504 }), false);
  assert.equal(isDefinitePreAcceptanceRefusal({ status: 502 }), false);
  assert.equal(isDefinitePreAcceptanceRefusal(new TypeError("Failed to fetch")), false);

  assert.equal(isTerminalAskReply({ role: "assistant", message_type: "assistant_message" }), true);
  assert.equal(isTerminalAskReply({ role: "system", message_type: "guidance", delivery_status: "delivered" }), false);
  assert.equal(isTerminalAskReply({ role: "assistant", message_type: "guidance" }), false);
  assert.equal(isTerminalAskReply({ role: "user", message_type: "user_message" }), false);

  const known = new Set(["m-old-reply"]);
  assert.equal(
    hasNewTerminalAskReply(
      [
        { message_id: "m-old-reply", role: "assistant", session_sequence: 2 },
        { message_id: "m-guidance-ack", role: "system", message_type: "guidance", delivery_status: "delivered", session_sequence: 4 },
      ],
      { knownMessageIds: known, minSessionSequence: 2 },
    ),
    false,
  );
  assert.equal(
    hasNewTerminalAskReply(
      [{ message_id: "m-new-reply", role: "assistant", session_sequence: 5 }],
      { knownMessageIds: known, minSessionSequence: 2 },
    ),
    true,
  );
});

test("formatSentStamp and mergeAskTimeline preserve stored knowledge_view_summary after reload (A5, #360)", () => {
  const storedSummary = {
    page: "team/release-guide",
    revision: 4,
    title: "Release guide",
    section_heading: "Rollback",
    section_slug: "rollback",
    section_pinned: true,
    block_count: 3,
    selection_char_count: 58,
  };
  assert.equal(
    formatSentStamp(storedSummary),
    "Sent with team/release-guide r4 · Rollback (pinned) · 3 blocks · selection (58 chars)",
  );
  assert.equal(
    formatSentStamp({ page: "team/home", revision: 1, block_count: 1, selection_char_count: 0 }),
    "Sent with team/home r1 · 1 block",
  );

  // Fresh timeline after reload has empty in-memory maps; summary comes from transcript row.
  const reloaded = mergeAskTimeline([], [
    {
      message_id: "m-reloaded-1",
      role: "user",
      content: "Explain this rollback step",
      session_sequence: 1,
      knowledge_view_summary: storedSummary,
    },
    {
      message_id: "m-reloaded-2",
      role: "assistant",
      content: "Follow the freeze gate first.",
      session_sequence: 2,
      knowledge_view_summary: null,
    },
  ]);
  assert.equal(reloaded.length, 2);
  assert.equal(
    formatSentStamp(reloaded[0].sentKnowledgeView),
    "Sent with team/release-guide r4 · Rollback (pinned) · 3 blocks · selection (58 chars)",
  );
  assert.equal(reloaded[1].sentKnowledgeView, null);

  // Partial FTS snippets from saved Ask front matter are stripped too.
  assert.equal(
    cleanSearchSnippet("---\nask_conversation:\n  thread_id: abc123\n  message_count: 4\nHow do we deploy?"),
    "How do we deploy?",
  );
});
