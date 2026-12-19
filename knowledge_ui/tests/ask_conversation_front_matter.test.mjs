import test from "node:test";
import assert from "node:assert/strict";

import {
  ASK_CONVERSATION_PART_TAG,
  ASK_CONVERSATION_TAG,
  isSavedAskConversationBody,
  isSavedAskPage,
  parseAskConversationFrontMatter,
  parseAskWikiLink,
  stripFrontMatter,
} from "../src/visual_language/index.mjs";

test("parseAskConversationFrontMatter parses full split saved Ask metadata and strips front matter cleanly", () => {
  const body = [
    "---",
    "ask_conversation:",
    "  thread_id: 'abc123def456'",
    "  conversation_id: 'conv_99'",
    "  started_at: '2026-12-18T01:00:00Z'",
    "  ended_at: '2026-12-18T01:22:00Z'",
    "  message_count: 14",
    "  thread_name: 'Ask · Knowledge · Alice'",
    "  last_page:",
    "    link: '[[team/release-guide]]'",
    "    revision: 7",
    "    title: 'Release: \"Guide\" #1 - [draft]]'",
    "  pages: ['[[team/home]]', '[[team/release-guide]]', '[[team/home]]']",
    "  pages_omitted: 3",
    "  proposals:",
    "    - id: 'kb_contrib_42'",
    "      page: '[[team/release-guide]]'",
    "      title: 'Clarify: rollback #2'",
    "  proposals_omitted: 1",
    "  part: 2",
    "  part_count: 3",
    "  previous_part: '[[personal/ask-20261218-0100-topic-abc123]]'",
    "  next_part: '[[personal/ask-20261218-0100-topic-abc123-part-3]]'",
    "---",
    "",
    "## You · 2026-12-18 01:00 UTC",
    "",
    "How do we roll back?",
  ].join("\n");

  assert.equal(isSavedAskConversationBody(body), true);
  const parsed = parseAskConversationFrontMatter(body);
  assert.equal(parsed.isSavedAsk, true);
  assert.equal(parsed.error, null);
  assert.ok(parsed.meta);
  assert.equal(parsed.meta.threadId, "abc123def456");
  assert.equal(parsed.meta.conversationId, "conv_99");
  assert.equal(parsed.meta.startedAt, "2026-12-18T01:00:00Z");
  assert.equal(parsed.meta.endedAt, "2026-12-18T01:22:00Z");
  assert.equal(parsed.meta.messageCount, 14);
  assert.equal(parsed.meta.threadName, "Ask · Knowledge · Alice");
  assert.deepEqual(parsed.meta.lastPage, {
    link: "[[team/release-guide]]",
    space: "team",
    page: "release-guide",
    ref: "team/release-guide",
    revision: 7,
    title: 'Release: "Guide" #1 - [draft]]',
  });
  assert.deepEqual(
    parsed.meta.pages.map(item => item.ref),
    ["team/home", "team/release-guide"],
  );
  assert.equal(parsed.meta.pagesOmitted, 3);
  assert.deepEqual(parsed.meta.proposals, [
    {
      id: "kb_contrib_42",
      page: {
        link: "[[team/release-guide]]",
        space: "team",
        page: "release-guide",
        ref: "team/release-guide",
      },
      title: "Clarify: rollback #2",
    },
  ]);
  assert.equal(parsed.meta.proposalsOmitted, 1);
  assert.equal(parsed.meta.part, 2);
  assert.equal(parsed.meta.partCount, 3);
  assert.equal(parsed.meta.previousPart?.ref, "personal/ask-20261218-0100-topic-abc123");
  assert.equal(parsed.meta.nextPart?.ref, "personal/ask-20261218-0100-topic-abc123-part-3");
  assert.equal(stripFrontMatter(body), "## You · 2026-12-18 01:00 UTC\n\nHow do we roll back?");
});

test("malformed or unreadable ask_conversation front matter still marks the page saved/read-only", () => {
  const broken = "---\nask_conversation: [unclosed\n---\n\nBody text";
  assert.equal(isSavedAskConversationBody(broken), true);
  const parsed = parseAskConversationFrontMatter(broken);
  assert.equal(parsed.isSavedAsk, true);
  assert.equal(parsed.meta, null);
  assert.ok(parsed.error);

  const nonMapping = "---\nask_conversation: nope\n---\n\nBody text";
  const parsedNonMapping = parseAskConversationFrontMatter(nonMapping);
  assert.equal(parsedNonMapping.isSavedAsk, true);
  assert.equal(parsedNonMapping.meta, null);
  assert.ok(parsedNonMapping.error);
});

test("ordinary pages and unclosed horizontal rules are not treated as saved Ask pages", () => {
  const hrProse = "---\n\nask_conversation: mentioned in normal prose without closing delimiter";
  assert.equal(isSavedAskConversationBody(hrProse), false);
  assert.deepEqual(parseAskConversationFrontMatter(hrProse), {
    isSavedAsk: false,
    meta: null,
    error: null,
  });

  const designOnly = "---\ndesign:\n  style: atlas\n---\n\nOrdinary page";
  assert.equal(isSavedAskConversationBody(designOnly), false);
  assert.equal(isSavedAskPage({ space: "personal", body: designOnly, tags: ["ops"] }), false);
  // F3/F20: tag-only or key-only or team-space pages are NOT treated as saved Ask pages.
  assert.equal(isSavedAskPage({ space: "personal", body: "Ordinary note", tags: [ASK_CONVERSATION_TAG] }), false);
  assert.equal(isSavedAskPage({ space: "personal", body: "Ordinary note", tags: [ASK_CONVERSATION_PART_TAG] }), false);
  assert.equal(isSavedAskPage({ space: "personal", body: "---\nask_conversation: nope\n---\n\nBody", tags: [] }), false);
  assert.equal(isSavedAskPage({ space: "team", ask_conversation: { message_count: 2 } }), false);
  assert.equal(isSavedAskPage({ space: "personal", ask_conversation: { message_count: 2 } }), true);
});

test("parseAskWikiLink validates spaces, slugs, and personalOnly", () => {
  assert.deepEqual(parseAskWikiLink("[[team/runbook-1]]"), {
    link: "[[team/runbook-1]]",
    space: "team",
    page: "runbook-1",
    ref: "team/runbook-1",
  });
  assert.equal(parseAskWikiLink("[[team/runbook-1]]", { personalOnly: true }), null);
  assert.equal(parseAskWikiLink("[[personal/ask-part-2]]", { personalOnly: true })?.page, "ask-part-2");
  assert.equal(parseAskWikiLink("[[other/slug]]"), null);
  assert.equal(parseAskWikiLink("javascript:alert(1)"), null);
});
