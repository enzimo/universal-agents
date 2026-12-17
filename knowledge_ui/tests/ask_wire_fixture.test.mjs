import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import createDOMPurify from "dompurify";
import { JSDOM } from "jsdom";

import { ASK_THREAD_ENDPOINT, createKnowledgeApiClient } from "../src/api/session.mjs";
import { mergeAskTimeline, renderAskMessageHtml } from "../src/workspace/askState.mjs";
import {
  buildKnowledgeViewPayload,
  parseMessageCitations,
  resolveCitationTarget,
} from "../src/workspace/viewContext.mjs";

const TESTS_DIR = path.dirname(fileURLToPath(import.meta.url));
const REPO_DIR = path.resolve(TESTS_DIR, "../..");
const WIRE_FIXTURE_PATH = path.join(REPO_DIR, "tests/fixtures/knowledge_ask_wire.json");
const WIRE_FIXTURE = JSON.parse(fs.readFileSync(WIRE_FIXTURE_PATH, "utf8"));

const { window: purifyWindow } = new JSDOM("");
const dompurify = createDOMPurify(purifyWindow);

function jsonResponse(payload, status = 200) {
  return new Response(JSON.stringify(payload), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

test("buildKnowledgeViewPayload + sendAskMessage produce exact send_ask_request wire fixture (C11, C50)", async () => {
  const expectedReq = WIRE_FIXTURE.send_ask_request;
  const expectedView = expectedReq.knowledge_view;

  const builtView = buildKnowledgeViewPayload({
    space: "team",
    pageSlug: "release-process",
    revision: 4,
    title: "Release Process",
    shareView: true,
    activeSectionSlug: "rollback-steps",
    sectionTitles: { "rollback-steps": "Rollback steps" },
    sectionPinned: true,
    blocksInView: [
      {
        id: "b-rollback-1",
        label: "Run the rollback playbook before reopening writes.",
      },
    ],
    selection: {
      text: "Run the rollback playbook before reopening writes.",
      blockId: "b-rollback-1",
      charCount: 50,
      shortened: false,
    },
  });
  assert.deepEqual(builtView, expectedView);

  const postedBodies = [];
  const client = createKnowledgeApiClient({
    fetchImpl: async (url, opts = {}) => {
      const method = opts.method || "GET";
      if (url === "/api/web-chat/session") {
        return jsonResponse({
          canonical_user_id: "person_alice",
          display_name: "Alice",
          user_bound: true,
          permission_csrf_token: "csrf-wire-1",
        });
      }
      if (url === "/api/web-chat/knowledge/access") {
        return jsonResponse({ status: "ok", enabled: true });
      }
      if (url === "/api/web-chat/sessions" && method === "GET") {
        return jsonResponse({
          sessions: [{ session_key: "web_chat:general-1" }],
          event_cursor: "11",
        });
      }
      if (url === ASK_THREAD_ENDPOINT && method === "POST") {
        return jsonResponse({
          status: "ok",
          canonical_user_id: "person_alice",
          session: {
            session_key: expectedReq.session_key,
            session_alias: "Ask · Knowledge · Alice",
          },
          created: false,
          reopened: false,
          event_cursor: "11",
        });
      }
      if (url === "/api/web-chat/chat" && method === "POST") {
        const parsed = JSON.parse(opts.body);
        postedBodies.push(parsed);
        return jsonResponse({
          status: "ok",
          session_key: parsed.session_key,
          conversation_id: "conv-ask-1",
          knowledge_view_sent: true,
          knowledge_view: parsed.knowledge_view,
          messages: [
            {
              schema_version: 1,
              message_id: "msg-ask-user-1",
              client_request_id: parsed.client_request_id,
              session_key: parsed.session_key,
              conversation_id: "conv-ask-1",
              session_sequence: 1,
              event_sequence: 11,
              role: "user",
              content: parsed.message,
              message_type: "user_message",
              message_level: "normal",
              delivery_status: "delivered",
              created_at_utc: "2026-04-01T10:14:58Z",
            },
          ],
          event_cursor: "11",
        });
      }
      throw new Error(`Unexpected fetch in wire fixture test: ${method} ${url}`);
    },
  });

  const boot = await client.bootstrap();
  assert.equal(boot.status, "ready");

  await client.sendAskMessage({
    message: expectedReq.message,
    clientRequestId: expectedReq.client_request_id,
    knowledgeView: builtView,
  });

  assert.equal(postedBodies.length, 1);
  assert.deepEqual(postedBodies[0], expectedReq);
});

test("stored_reply_with_citation fixture renders safe HTML and parses current-page and other-page chips (C11, C50)", () => {
  const storedReply = WIRE_FIXTURE.stored_reply_with_citation;

  const citations = parseMessageCitations(storedReply.content, {
    currentSpace: "team",
    currentPage: "release-process",
  });
  assert.deepEqual(citations, [
    {
      kind: "current_page",
      label: "Rollback steps",
      space: "team",
      page: "release-process",
      fragment: "rollback-steps",
      href: "/knowledge?space=team&page=release-process#rollback-steps",
      quoteText: "Run the rollback playbook before reopening writes.",
    },
    {
      kind: "other_page",
      label: "Escalation",
      space: "team",
      page: "oncall-guide",
      fragment: "escalation",
      href: "/knowledge?space=team&page=oncall-guide#escalation",
      quoteText: "",
    },
  ]);

  const safeHtml = renderAskMessageHtml(storedReply.content, { dompurify });
  const doc = new JSDOM(`<body>${safeHtml}</body>`).window.document;
  assert.equal(doc.querySelectorAll("script, style, iframe").length, 0);
  const anchors = Array.from(doc.querySelectorAll("a")).map(a => ({
    text: a.textContent,
    href: a.getAttribute("href"),
  }));
  assert.deepEqual(anchors, [
    {
      text: "Rollback steps",
      href: "/knowledge?space=team&page=release-process#rollback-steps",
    },
    {
      text: "Escalation",
      href: "/knowledge?space=team&page=oncall-guide#escalation",
    },
  ]);

  // Verify the current-page citation resolves both by heading slug and by quote fallback.
  const articleDom = new JSDOM(`
    <article>
      <section data-kb-section="rollback-steps">
        <h2 data-heading-slug="rollback-steps">Rollback steps</h2>
        <p data-kb-block-id="b-rollback-1">Run the rollback playbook before reopening writes.</p>
      </section>
    </article>
  `);
  const articleRoot = articleDom.window.document.querySelector("article");
  assert.equal(
    resolveCitationTarget(articleRoot, citations[0])?.getAttribute("data-heading-slug"),
    "rollback-steps",
  );
  assert.equal(
    resolveCitationTarget(articleRoot, {
      fragment: "",
      quoteText: citations[0].quoteText,
    })?.getAttribute("data-kb-block-id"),
    "b-rollback-1",
  );
});

test("subscribeAskEvents parses event_stream_page fixture and merges the cited reply cleanly (C11, C50)", () => {
  const eventPage = WIRE_FIXTURE.event_stream_page;
  const sources = [];
  const receivedPages = [];
  const statuses = [];

  const client = createKnowledgeApiClient({
    fetchImpl: async () => jsonResponse({ status: "ok" }),
    eventSourceFactory: url => {
      const src = {
        url,
        closed: false,
        onmessage: null,
        onerror: null,
        addEventListener() {},
        close() {
          this.closed = true;
        },
      };
      sources.push(src);
      return src;
    },
  });

  const sub = client.subscribeAskEvents({
    afterCursor: "11",
    onPage: page => receivedPages.push(page),
    onStatus: status => statuses.push(status),
  });
  assert.equal(sources.length, 1);
  assert.equal(sources[0].url, "/api/web-chat/events/stream?after=11");

  sources[0].onmessage({ data: JSON.stringify(eventPage) });
  sub.close();
  assert.equal(sources[0].closed, true);
  assert.deepEqual(statuses, ["connecting", "connected"]);
  assert.equal(receivedPages.length, 1);
  assert.deepEqual(receivedPages[0], eventPage);
  assert.equal(receivedPages[0].next_cursor, "12");
  assert.equal(receivedPages[0].has_more, false);

  const timeline = mergeAskTimeline([], receivedPages[0].messages);
  assert.equal(timeline.length, 1);
  assert.equal(timeline[0].role, "assistant");
  assert.equal(timeline[0].messageId, "msg-ask-reply-1");
  assert.equal(timeline[0].sessionSequence, 2);
  assert.equal(timeline[0].eventSequence, 12);

  const parsedCitations = parseMessageCitations(timeline[0].content, {
    currentSpace: "team",
    currentPage: "release-process",
  });
  assert.equal(parsedCitations.length, 2);
  assert.equal(parsedCitations[0].kind, "current_page");
  assert.equal(parsedCitations[1].kind, "other_page");
});
