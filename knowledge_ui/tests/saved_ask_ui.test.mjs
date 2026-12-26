import assert from "node:assert/strict";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import createDOMPurify from "dompurify";
import { JSDOM } from "jsdom";
import React, { act } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { createServer as createViteServer } from "vite";

import { THREAD_SAVED_NOTICE } from "../src/api/session.mjs";

const TESTS_DIR = path.dirname(fileURLToPath(import.meta.url));
const UI_DIR = path.resolve(TESTS_DIR, "..");

const { window: purifyWindow } = new JSDOM("");
const dompurify = createDOMPurify(purifyWindow);

const SAMPLE_SAVED_ASK_BODY = [
  "---",
  "ask_conversation:",
  "  thread_id: thread_01",
  "  conversation_id: conv_01",
  '  started_at: "2026-12-18T01:00:00Z"',
  '  ended_at: "2026-12-18T01:15:00Z"',
  "  message_count: 4",
  '  thread_name: "Ask · Knowledge · Alice"',
  "  last_page:",
  '    link: "[[team/release-process]]"',
  "    revision: 4",
  '    title: "Release process"',
  '  pages: ["[[team/home]]", "[[team/release-process]]"]',
  "  proposals:",
  '    - { id: "kb_contrib_1", page: "[[team/release-process]]", title: "Release process" }',
  "  part: 1",
  "  part_count: 2",
  '  next_part: "[[personal/ask-20261218-0100-latency-abcdef-part-2]]"',
  "---",
  "",
  "## You · 2026-12-18 01:00 UTC",
  "",
  "What is the release checklist?",
  "",
  "## Team lead · 2026-12-18 01:01 UTC",
  "",
  "See [[team/release-process|Release process]].",
].join("\n");

async function loadUiComponents() {
  const vite = await createViteServer({
    root: UI_DIR,
    logLevel: "silent",
    server: { middlewareMode: true, hmr: false, ws: false },
    appType: "custom",
    optimizeDeps: { noDiscovery: true },
  });
  const [{ ArticleReader }, { AskWindow }, { RevisionDiffView }, { KnowledgeApp }] = await Promise.all([
    vite.ssrLoadModule("/src/components/ArticleReader.jsx"),
    vite.ssrLoadModule("/src/components/AskWindow.jsx"),
    vite.ssrLoadModule("/src/components/RevisionDiffView.jsx"),
    vite.ssrLoadModule("/src/App.jsx"),
  ]);
  return { vite, ArticleReader, AskWindow, RevisionDiffView, KnowledgeApp };
}

function installJsdomGlobals() {
  const dom = new JSDOM("<!doctype html><html><body><div id=\"root\"></div></body></html>", {
    url: "http://127.0.0.1/knowledge",
  });
  const prev = {
    window: globalThis.window,
    document: globalThis.document,
    navigator: globalThis.navigator,
    HTMLElement: globalThis.HTMLElement,
    Node: globalThis.Node,
    Event: globalThis.Event,
    MouseEvent: globalThis.MouseEvent,
    CustomEvent: globalThis.CustomEvent,
    IS_REACT_ACT_ENVIRONMENT: globalThis.IS_REACT_ACT_ENVIRONMENT,
  };
  globalThis.window = dom.window;
  globalThis.document = dom.window.document;
  Object.defineProperty(globalThis, "navigator", {
    value: dom.window.navigator,
    configurable: true,
  });
  globalThis.HTMLElement = dom.window.HTMLElement;
  globalThis.Node = dom.window.Node;
  globalThis.Event = dom.window.Event;
  globalThis.MouseEvent = dom.window.MouseEvent;
  globalThis.CustomEvent = dom.window.CustomEvent;
  globalThis.IS_REACT_ACT_ENVIRONMENT = true;

  return {
    dom,
    cleanup() {
      for (const [k, v] of Object.entries(prev)) {
        if (k === "navigator") {
          Object.defineProperty(globalThis, "navigator", { value: v, configurable: true });
        } else if (v === undefined) {
          delete globalThis[k];
        } else {
          globalThis[k] = v;
        }
      }
      dom.window.close();
    },
  };
}

function describeElement(el) {
  if (!el) return String(el);
  const tag = String(el.tagName || "node").toLowerCase();
  const testId = el.getAttribute?.("data-testid");
  const id = el.id;
  return `${tag}${id ? `#${id}` : ""}${testId ? `[data-testid="${testId}"]` : ""}`;
}

function assertActiveElement(doc, expected, message) {
  assert.ok(
    doc.activeElement === expected,
    `${message} (actual=${describeElement(doc.activeElement)}, expected=${describeElement(expected)})`,
  );
}

function setReactTextareaValue(textarea, value) {
  const proto = textarea.ownerDocument.defaultView.HTMLTextAreaElement.prototype;
  const setter = Object.getOwnPropertyDescriptor(proto, "value").set;
  setter.call(textarea, value);
  textarea.dispatchEvent(new textarea.ownerDocument.defaultView.Event("input", { bubbles: true }));
}

test("ArticleReader renders saved-Ask banner + metadata panel, hides Edit/Design/Revert/notes, and keeps Archive/Restore (A6, C05)", async () => {
  const { vite, ArticleReader, RevisionDiffView } = await loadUiComponents();
  try {
    const activePage = {
      space: "personal",
      page: "ask-20261218-0100-latency-abcdef",
      title: "What is the release checklist?",
      page_type: "reference",
      summary: "Saved Ask conversation (4 messages).",
      tags: ["ask-conversation"],
      status: "active",
      revision: 1,
      body: SAMPLE_SAVED_ASK_BODY,
      updated_at_utc: "2026-12-18T01:15:00Z",
      last_editor: { kind: "person", label: "You" },
      links: [],
      backlinks: [],
      open_notes: [],
    };
    const activeHtml = renderToStaticMarkup(
      React.createElement(ArticleReader, {
        page: activePage,
        apiClient: {},
        previewCacheRef: { current: new Map() },
        onOpenPage: () => {},
        onCreateMissingPage: () => {},
        onEdit: () => {},
        onToggleDesign: () => {},
        onOpenHistory: () => {},
        onArchive: () => {},
        onRestore: () => {},
        onRevertToShown: () => {},
        onRefresh: () => {},
        onOpenProposals: () => {},
        dompurify,
      }),
    );

    assert.match(activeHtml, /data-testid="saved-ask-banner"/);
    assert.match(activeHtml, /Saved Ask conversation/);
    assert.match(activeHtml, /data-testid="saved-ask-meta-panel"/);
    assert.match(activeHtml, /4 messages/);
    assert.match(activeHtml, /data-testid="saved-ask-last-page-link"/);
    assert.match(activeHtml, /Release process/);
    assert.match(activeHtml, /r4/);
    assert.match(activeHtml, /Ask · Knowledge · Alice/);
    assert.match(activeHtml, /Part 1 of 2/);
    assert.match(activeHtml, /data-testid="saved-ask-next-part"/);
    assert.match(activeHtml, /data-testid="saved-ask-proposal-link"/);
    // Raw ISO timestamp must not appear as visible text (kept only in <time dateTime="...">).
    assert.doesNotMatch(activeHtml, />2026-12-18T01:00:00Z</);
    // Edit, Design, and Add-note form must be hidden; Archive and History stay visible.
    assert.doesNotMatch(activeHtml, /data-testid="edit-page-btn"/);
    assert.doesNotMatch(activeHtml, /data-testid="design-panel-btn"/);
    assert.doesNotMatch(activeHtml, /Add an open note/);
    assert.match(activeHtml, /data-testid="archive-page-btn"/);
    assert.match(activeHtml, /data-testid="history-btn"/);

    // Archived saved Ask page keeps Restore with read-only wording and still hides Edit/Design.
    const archivedHtml = renderToStaticMarkup(
      React.createElement(ArticleReader, {
        page: { ...activePage, status: "archived" },
        apiClient: {},
        previewCacheRef: { current: new Map() },
        onOpenPage: () => {},
        onCreateMissingPage: () => {},
        onEdit: () => {},
        onToggleDesign: () => {},
        onOpenHistory: () => {},
        onArchive: () => {},
        onRestore: () => {},
        onRevertToShown: () => {},
        onRefresh: () => {},
        onOpenProposals: () => {},
        dompurify,
      }),
    );
    assert.match(archivedHtml, /data-testid="restore-page-btn"/);
    assert.match(archivedHtml, /stays read-only/);
    assert.doesNotMatch(archivedHtml, /make edits again/);
    assert.doesNotMatch(archivedHtml, /data-testid="edit-page-btn"/);
    assert.doesNotMatch(archivedHtml, /data-testid="design-panel-btn"/);

    // Historical saved Ask page hides Revert to this revision.
    const historicalHtml = renderToStaticMarkup(
      React.createElement(ArticleReader, {
        page: { ...activePage, revision: 2, shown_revision: 1 },
        apiClient: {},
        previewCacheRef: { current: new Map() },
        onOpenPage: () => {},
        onCreateMissingPage: () => {},
        onEdit: () => {},
        onToggleDesign: () => {},
        onOpenHistory: () => {},
        onArchive: () => {},
        onRestore: () => {},
        onRevertToShown: () => {},
        onRefresh: () => {},
        onOpenProposals: () => {},
        dompurify,
      }),
    );
    assert.doesNotMatch(historicalHtml, /Revert to this revision/);

    // RevisionDiffView hides Revert on saved Ask pages.
    const diffHtml = renderToStaticMarkup(
      React.createElement(RevisionDiffView, {
        page: { ...activePage, revision: 2 },
        apiClient: {
          readPage: async () => ({ page: activePage }),
          pageHistory: async () => ({ revisions: [] }),
        },
        onClose: () => {},
        onOpenRevision: () => {},
        onRevert: () => {},
        actionBusy: false,
      }),
    );
    assert.doesNotMatch(diffHtml, />Revert</);
  } finally {
    await vite.close();
  }
});

test("AskWindow New conversation, History list, busy disable, refusal preservation, and C12 thread_saved draft preservation (A6, C12)", async () => {
  const env = installJsdomGlobals();
  const { createRoot } = await import("react-dom/client");
  const { vite, AskWindow } = await loadUiComponents();
  const rootEl = env.dom.window.document.getElementById("root");
  const root = createRoot(rootEl);

  try {
    let askKey = "ask-thread-1";
    let startNewCalls = 0;
    let startNewOutcome = "refuse";
    let openedPages = [];
    let savedNotifications = 0;
    let sendMode = "thread_saved";

    const apiClient = {
      listContributions: async () => ({ contributions: [] }),
      findAskSessionKey: async () => ({ sessionKey: askKey, eventCursor: "cur-1" }),
      ensureAskSessionKey: async () => ({ sessionKey: askKey, eventCursor: "cur-1" }),
      getAskSessionKey: () => askKey,
      getAskMessages: async () => ({
        status: "ok",
        event_cursor: "cur-1",
        messages: [
          {
            message_id: "m1",
            session_sequence: 1,
            role: "user",
            content: "Original question",
            knowledge_view_summary: {
              page: "team/home",
              revision: 1,
              title: "Home",
              section_heading: "Reliability targets",
            },
          },
          {
            message_id: "m2",
            session_sequence: 2,
            role: "assistant",
            content: "Original answer",
          },
        ],
      }),
      getAskLiveProgress: async () => ({ active: false, steps: [] }),
      subscribeAskEvents: () => ({ close() {} }),
      sendAskMessage: async ({ message }) => {
        if (sendMode === "thread_saved") {
          askKey = "ask-thread-fresh-c12";
          const err = new Error(THREAD_SAVED_NOTICE);
          err.status = 409;
          err.code = "thread_saved";
          err.savedKnowledgePage = "personal/ask-20261218-0100-original-abcdef";
          err.freshSession = { sessionKey: askKey };
          throw err;
        }
        return {
          status: "ok",
          session_key: askKey,
          event_cursor: "cur-3",
          messages: [
            { message_id: "m3", session_sequence: 1, role: "user", content: message },
            { message_id: "m4", session_sequence: 2, role: "assistant", content: "Fresh reply" },
          ],
        };
      },
      startNewAskConversation: async () => {
        startNewCalls += 1;
        if (startNewOutcome === "refuse") {
          const err = new Error("Wait for the current answer to finish before starting a new conversation.");
          err.status = 409;
          err.code = "request_open";
          throw err;
        }
        askKey = "ask-thread-2";
        return {
          saved: true,
          alreadySaved: false,
          savedPage: "personal/ask-20261218-0100-original-abcdef",
          savedPageSlug: "ask-20261218-0100-original-abcdef",
          savedPageUrl: "/knowledge?space=personal&page=ask-20261218-0100-original-abcdef",
          previousSessionKey: "ask-thread-1",
          partCount: 1,
          messageCount: 2,
          redactedCount: 0,
          sessionKey: askKey,
          title: "Ask · Knowledge",
          eventCursor: "cur-2",
        };
      },
      listAskHistory: async () => ({
        total: 2,
        items: [
          {
            space: "personal",
            page: "ask-20261218-0100-original-abcdef",
            page_ref: "personal/ask-20261218-0100-original-abcdef",
            url: "/knowledge?space=personal&page=ask-20261218-0100-original-abcdef",
            title: "Original question",
            started_at: "2026-12-18T01:00:00Z",
            ended_at: "2026-12-18T01:02:00Z",
            updated_at_utc: "2026-12-18T01:02:00Z",
            message_count: 2,
            part: null,
            part_count: null,
            last_page_title: "Home",
          },
          {
            space: "personal",
            page: "ask-20261217-2000-long-review-123456",
            page_ref: "personal/ask-20261217-2000-long-review-123456",
            url: "/knowledge?space=personal&page=ask-20261217-2000-long-review-123456",
            title: "Long architecture review (Part 1 of 3)",
            started_at: "2026-12-17T20:00:00Z",
            ended_at: "2026-12-17T20:45:00Z",
            updated_at_utc: "2026-12-17T20:45:00Z",
            message_count: 14,
            part: 1,
            part_count: 3,
            last_page_title: "Reliability targets",
          },
        ],
      }),
    };

    await act(async () => {
      root.render(
        React.createElement(AskWindow, {
          mode: "open",
          page: { space: "team", page: "home", title: "Home", revision: 1 },
          activeArticleRead: true,
          shareView: true,
          apiClient,
          onOpen: () => {},
          onMinimize: () => {},
          onClose: () => {},
          onToggleDock: () => {},
          onToggleShareView: () => {},
          onTogglePinSection: () => {},
          onClearSelection: () => {},
          onNavigateCitation: () => true,
          onOpenPage: (space, slug) => openedPages.push(`${space}/${slug}`),
          onOpenProposals: () => {},
          onSavedConversation: () => {
            savedNotifications += 1;
          },
          dompurify,
        }),
      );
    });

    const doc = env.dom.window.document;
    // Loaded history shows persisted A5 'Sent with' stamp from knowledge_view_summary.
    assert.match(
      doc.querySelector('[data-testid="ask-sent-stamp"]').textContent,
      /Sent with team\/home r1 · Reliability targets/,
    );

    // Refused New conversation keeps the existing messages and shows an inline error.
    await act(async () => {
      doc.querySelector('[data-testid="ask-new-conversation-btn"]').click();
    });
    assert.equal(startNewCalls, 1);
    assert.match(
      doc.querySelector('[data-testid="ask-error"]').textContent,
      /Wait for the current answer to finish/,
    );
    assert.equal(doc.querySelectorAll('[data-testid="ask-msg-user"]').length, 1);

    // Successful New conversation saves, clears timeline, shows saved notice with Open button.
    startNewOutcome = "ok";
    await act(async () => {
      doc.querySelector('[data-testid="ask-new-conversation-btn"]').click();
    });
    assert.equal(startNewCalls, 2);
    assert.equal(savedNotifications, 1);
    assert.equal(doc.querySelectorAll('[data-testid="ask-msg-user"]').length, 0);
    assert.match(
      doc.querySelector('[data-testid="ask-saved-notice"]').textContent,
      /Conversation saved to your personal Knowledge Base/,
    );

    // History button opens saved conversations list; rows stay native buttons inside list items (C37).
    await act(async () => {
      doc.querySelector('[data-testid="ask-history-btn"]').click();
    });
    const historyList = doc.querySelector('[data-testid="ask-history-list"]');
    assert.ok(historyList, "Expected History list element");
    assert.equal(historyList.tagName, "UL", "History list should be a semantic <ul>");
    const listItems = Array.from(historyList.querySelectorAll(":scope > li"));
    assert.equal(listItems.length, 2, "Expected two <li> rows inside the History list");
    const historyButtons = listItems.map(li => li.querySelector('button[type="button"]'));
    assert.equal(historyButtons.filter(Boolean).length, 2, "Each History <li> should contain a button");
    for (const btn of historyButtons) {
      assert.equal(
        btn.getAttribute("role"),
        null,
        "History row button must keep its native button role (no role=listitem override)",
      );
    }

    const [historyItem, splitHistoryItem] = historyButtons;
    assert.match(historyItem.textContent, /Original question/);
    assert.match(historyItem.textContent, /2 messages/);

    // C37: 3-part row strips trailing '(Part 1 of 3)' from title and shows '3 parts' once in meta.
    const splitTitle = splitHistoryItem.querySelector(".kb-ask-history-title").textContent;
    const splitMeta = splitHistoryItem.querySelector(".kb-ask-history-meta").textContent;
    assert.equal(splitTitle, "Long architecture review");
    assert.match(splitMeta, /14 messages/);
    assert.match(splitMeta, /3 parts/);
    assert.doesNotMatch(splitHistoryItem.textContent, /Part 1/i);

    await act(async () => {
      historyItem.click();
    });
    assert.deepEqual(openedPages, ["personal/ask-20261218-0100-original-abcdef"]);
    assert.equal(doc.querySelector('[data-testid="ask-history-panel"]'), null);

    // C12: 409 thread_saved on send displays THREAD_SAVED_NOTICE AND keeps typed text in the box.
    const textarea = doc.querySelector('[data-testid="ask-input"]');
    await act(async () => {
      setReactTextareaValue(textarea, "Please keep this typed question");
    });
    assert.equal(textarea.value, "Please keep this typed question");
    await act(async () => {
      doc.querySelector('[data-testid="ask-send-btn"]').click();
    });
    assert.equal(
      doc.querySelector('[data-testid="ask-error"]').textContent,
      THREAD_SAVED_NOTICE,
    );
    assert.equal(
      doc.querySelector('[data-testid="ask-input"]').value,
      "Please keep this typed question",
      "C12: typed text must stay in the Ask box after THREAD_SAVED_NOTICE refusal",
    );

    // Pressing Send again succeeds on the fresh thread.
    sendMode = "ok";
    await act(async () => {
      doc.querySelector('[data-testid="ask-send-btn"]').click();
    });
    assert.equal(doc.querySelector('[data-testid="ask-input"]').value, "");
    assert.match(doc.querySelector('[data-testid="ask-msg-assistant"]').textContent, /Fresh reply/);

    // New conversation button is disabled while Ask waits for a reply.
    let releaseSlowSend = null;
    apiClient.sendAskMessage = () =>
      new Promise(resolve => {
        releaseSlowSend = resolve;
      });
    await act(async () => {
      setReactTextareaValue(doc.querySelector('[data-testid="ask-input"]'), "Waiting question");
    });
    await act(async () => {
      doc.querySelector('[data-testid="ask-send-btn"]').click();
    });
    assert.equal(
      doc.querySelector('[data-testid="ask-new-conversation-btn"]').disabled,
      true,
      "New conversation must be disabled while Ask waits for a reply",
    );
    await act(async () => {
      releaseSlowSend({
        status: "ok",
        session_key: askKey,
        event_cursor: "cur-4",
        messages: [
          { message_id: "m5", session_sequence: 3, role: "user", content: "Waiting question" },
          { message_id: "m6", session_sequence: 4, role: "assistant", content: "Done waiting" },
        ],
      });
    });
    assert.equal(
      doc.querySelector('[data-testid="ask-new-conversation-btn"]').disabled,
      false,
      "New conversation re-enables once the answer arrives",
    );
  } finally {
    await act(async () => {
      root.unmount();
    });
    env.cleanup();
    await vite.close();
  }
});

test("F4/F5/F11/F12/F16: AskWindow SSE save isolation, network-drop thread_saved recovery, banner placement, focus & History ARIA", async () => {
  const { createKnowledgeApiClient } = await import("../src/api/session.mjs");
  const { createRoot } = await import("react-dom/client");
  const { vite, AskWindow } = await loadUiComponents();
  const env = installJsdomGlobals();
  const doc = env.dom.window.document;
  const host = doc.createElement("div");
  doc.body.appendChild(host);
  const root = createRoot(host);

  try {
    // 1. F4: session.mjs subscribeAskEvents returns early on onThreadSaved without calling onPage with old messages.
    let eventSourceInstance = null;
    class FakeEventSource {
      constructor(url) {
        this.url = url;
        eventSourceInstance = this;
      }
      addEventListener() {}
      close() {
        this.closed = true;
      }
    }
    const fetchStub = async url => {
      const u = String(url);
      if (u.includes("/api/web-chat/knowledge/ask-thread")) {
        return {
          ok: true,
          status: 200,
          headers: new Map([["content-type", "application/json"]]),
          text: async () => JSON.stringify({ session: { session_key: "ask-1" }, event_cursor: "cur-1" }),
        };
      }
      return {
        ok: true,
        status: 200,
        headers: new Map([["content-type", "application/json"]]),
        text: async () => JSON.stringify({}),
      };
    };
    const sseClient = createKnowledgeApiClient({
      fetchImpl: fetchStub,
      eventSourceFactory: url => new FakeEventSource(url),
    });
    await sseClient.findAskSessionKey();
    assert.equal(sseClient.getAskSessionKey(), "ask-1");

    const sseSavedEvents = [];
    const ssePagePayloads = [];
    sseClient.subscribeAskEvents({
      afterCursor: "cur-1",
      onThreadSaved: info => sseSavedEvents.push(info),
      onPage: payload => ssePagePayloads.push(payload),
    });
    eventSourceInstance.onmessage({
      data: JSON.stringify({
        status: "ok",
        saved_ask_sessions: [
          { session_key: "ask-1", saved_knowledge_page: "personal/ask-saved-1" },
        ],
        messages: [
          { message_id: "m-old", session_key: "ask-1", role: "assistant", content: "LEAKED_OLD_ASK_REPLY" },
          { message_id: "m-other", session_key: "webchat-99", role: "assistant", content: "LEAKED_UNRELATED_WEBCHAT" },
        ],
      }),
    });
    assert.equal(sseSavedEvents.length, 1);
    assert.equal(sseSavedEvents[0].sessionKey, "ask-1");
    assert.equal(ssePagePayloads.length, 0, "F4: onPage must NOT run on the stream page that triggered onThreadSaved");

    // 2. F5, F11, F12, F16 on AskWindow.
    let activeKey = "ask-1";
    let failNewConv = true;
    let resolveHistory = null;
    const apiClient = {
      getAskSessionKey: () => activeKey,
      findAskSessionKey: async () => ({ sessionKey: activeKey, eventCursor: "cur-1" }),
      ensureAskSessionKey: async () => ({ sessionKey: activeKey, eventCursor: "cur-1" }),
      getAskMessages: async () => {
        // Simulate Tab A having saved ask-1 -> ask-2 during a dropped POST /chat.
        activeKey = "ask-2";
        return {
          status: "ok",
          thread_saved: true,
          saved_knowledge_page: "personal/ask-20261218-1000-tab-a",
          event_cursor: "cur-2",
          messages: [
            {
              message_id: "m-fresh-a",
              session_key: "ask-2",
              session_sequence: 1,
              role: "user",
              content: "Fresh message from Tab A",
            },
          ],
        };
      },
      getAskLiveProgress: async () => ({ active: false, steps: [] }),
      subscribeAskEvents: () => ({ close() {} }),
      listContributions: async () => ({ contributions: [] }),
      sendAskMessage: async () => {
        const err = new Error("504 Gateway Timeout");
        err.status = 504;
        throw err;
      },
      startNewAskConversation: async () => {
        if (failNewConv) {
          failNewConv = false;
          const err = new Error("Save refused");
          err.status = 409;
          throw err;
        }
        activeKey = "ask-3";
        return {
          saved: true,
          alreadySaved: false,
          savedPage: "personal/ask-20261218-1100-saved-3",
          savedPageSlug: "ask-20261218-1100-saved-3",
          sessionKey: "ask-3",
          partCount: 1,
          messageCount: 2,
          redactedCount: 0,
          eventCursor: "cur-3",
        };
      },
      listAskHistory: () =>
        new Promise(resolve => {
          resolveHistory = resolve;
        }),
    };

    const page = { space: "team", page: "guide", title: "Guide", revision: 1 };
    const opened = [];

    await act(async () => {
      root.render(
        React.createElement(AskWindow, {
          apiClient,
          mode: "open",
          docked: false,
          page,
          activeArticleRead: true,
          onOpenPage: (space, slug) => opened.push(`${space}/${slug}`),
        }),
      );
    });

    // F12: New conversation failure renders in .kb-ask-banners ABOVE .kb-ask-log, not inside .kb-ask-log.
    await act(async () => {
      doc.querySelector('[data-testid="ask-new-conversation-btn"]').click();
    });
    const errorEl = doc.querySelector('[data-testid="ask-error"]');
    assert.ok(errorEl, "F12: error banner should be rendered");
    assert.ok(
      errorEl.closest('[data-testid="ask-banners"]'),
      "F12: error banner must render in the non-scrolling banner slot above .kb-ask-log",
    );
    assert.equal(
      errorEl.closest(".kb-ask-log"),
      null,
      "F12: error banner must NOT render inside scrolling .kb-ask-log",
    );
    // F11: refusal returns focus to New conversation button (not document.body).
    assertActiveElement(
      doc,
      doc.querySelector('[data-testid="ask-new-conversation-btn"]'),
      "F11: focus must return to New conversation button on refusal",
    );

    // F11: success focuses composer input.
    await act(async () => {
      doc.querySelector('[data-testid="ask-new-conversation-btn"]').click();
    });
    assertActiveElement(
      doc,
      doc.querySelector('[data-testid="ask-input"]'),
      "F11: focus must move to ask-input after New conversation succeeds",
    );

    // F5: 504 network drop recovers when history.thread_saved is true, resets to ask-2, keeps draft, shows notice.
    await act(async () => {
      setReactTextareaValue(doc.querySelector('[data-testid="ask-input"]'), "Dropped question text");
    });
    await act(async () => {
      doc.querySelector('[data-testid="ask-send-btn"]').click();
    });
    assert.equal(
      doc.querySelector('[data-testid="ask-input"]').value,
      "Dropped question text",
      "F5: unsent question must be restored into draft when thread was saved in another tab",
    );
    assert.match(
      doc.querySelector('[data-testid="ask-saved-notice"]').textContent,
      /previous Ask conversation was saved/i,
    );
    assert.equal(doc.querySelector('[data-testid="ask-error"]'), null);
    assert.match(doc.querySelector(".kb-ask-log").textContent, /Fresh message from Tab A/);

    // F16: History button uses aria-expanded + aria-controls (NO aria-pressed), heading h2, labelled ul, status loading.
    const historyBtn = doc.querySelector('[data-testid="ask-history-btn"]');
    assert.equal(historyBtn.getAttribute("aria-pressed"), null, "F16: ask-history-btn must not have aria-pressed");
    assert.equal(historyBtn.getAttribute("aria-controls"), "kb-ask-history-panel");
    assert.equal(historyBtn.getAttribute("aria-expanded"), "false");

    await act(async () => {
      historyBtn.click();
    });
    assert.equal(historyBtn.getAttribute("aria-expanded"), "true");
    const panel = doc.querySelector("#kb-ask-history-panel");
    assert.ok(panel);
    const heading = panel.querySelector("h2#kb-ask-history-heading");
    assert.ok(heading, "F16: History panel must use an <h2> heading");
    const loadingEl = panel.querySelector('[role="status"][aria-live="polite"]');
    assert.ok(loadingEl, "F16: Loading indicator must have role='status' aria-live='polite'");

    await act(async () => {
      resolveHistory({
        total: 1,
        items: [
          {
            space: "personal",
            page: "ask-20261218-1000-tab-a",
            title: "Saved history entry",
            ended_at: "2026-12-18T10:00:00Z",
            message_count: 2,
          },
        ],
      });
    });
    const listEl = doc.querySelector('[data-testid="ask-history-list"]');
    assert.equal(listEl.getAttribute("aria-labelledby"), "kb-ask-history-heading");

    // F11: Back button returns focus to History button.
    await act(async () => {
      doc.querySelector('[data-testid="ask-history-close-btn"]').click();
    });
    assert.equal(doc.querySelector('[data-testid="ask-history-panel"]'), null);
    assertActiveElement(
      doc,
      doc.querySelector('[data-testid="ask-history-btn"]'),
      "F11: closing History via Back must return focus to ask-history-btn",
    );

    // F11: Escape while History is open closes History and returns focus to History button.
    apiClient.listAskHistory = async () => ({ total: 0, items: [] });
    await act(async () => {
      doc.querySelector('[data-testid="ask-history-btn"]').click();
    });
    assert.ok(doc.querySelector('[data-testid="ask-history-panel"]'));
    await act(async () => {
      doc
        .querySelector('[data-testid="ask-window"]')
        .dispatchEvent(new env.dom.window.KeyboardEvent("keydown", { key: "Escape", bubbles: true, cancelable: true }));
    });
    assert.equal(doc.querySelector('[data-testid="ask-history-panel"]'), null);
    assertActiveElement(
      doc,
      doc.querySelector('[data-testid="ask-history-btn"]'),
      "F11: Escape in History must close History first and return focus to ask-history-btn",
    );
  } finally {
    await act(async () => {
      root.unmount();
    });
    env.cleanup();
    await vite.close();
  }
});

test("AskWindow Send shortcut, composer auto-resize, quick prompts, and section chip labels/tooltips (A3, A4, A5, A6)", async () => {
  const { createRoot } = await import("react-dom/client");
  const { vite, AskWindow } = await loadUiComponents();

  async function mountWithPlatform(platform, extraProps = {}) {
    const env = installJsdomGlobals();
    Object.defineProperty(env.dom.window.navigator, "platform", {
      value: platform,
      configurable: true,
    });
    const doc = env.dom.window.document;
    const host = doc.createElement("div");
    doc.body.appendChild(host);
    const root = createRoot(host);
    const sentMessages = [];
    let pinToggleCount = 0;

    const apiClient = {
      listContributions: async () => ({ contributions: [] }),
      findAskSessionKey: async () => ({ sessionKey: "ask-ui-test", eventCursor: "cur-1" }),
      ensureAskSessionKey: async () => ({ sessionKey: "ask-ui-test", eventCursor: "cur-1" }),
      getAskSessionKey: () => "ask-ui-test",
      getAskMessages: async () => ({ status: "ok", event_cursor: "cur-1", messages: [] }),
      getAskLiveProgress: async () => ({ active: false, steps: [] }),
      subscribeAskEvents: () => ({ close() {} }),
      sendAskMessage: async ({ message }) => {
        sentMessages.push(message);
        return {
          status: "ok",
          session_key: "ask-ui-test",
          event_cursor: "cur-2",
          messages: [
            { message_id: `u-${sentMessages.length}`, session_sequence: sentMessages.length * 2 - 1, role: "user", content: message },
            { message_id: `a-${sentMessages.length}`, session_sequence: sentMessages.length * 2, role: "assistant", content: "Reply" },
          ],
        };
      },
    };

    const baseProps = {
      mode: "open",
      page: { space: "team", page: "home", title: "Home", revision: 2 },
      activeArticleRead: true,
      shareView: true,
      activeSectionSlug: "overview",
      sectionTitles: { overview: "Overview" },
      sectionPinned: false,
      apiClient,
      onOpen: () => {},
      onMinimize: () => {},
      onClose: () => {},
      onToggleDock: () => {},
      onToggleShareView: () => {},
      onTogglePinSection: () => {
        pinToggleCount += 1;
      },
      onClearSelection: () => {},
      onNavigateCitation: () => true,
      onOpenPage: () => {},
      onOpenProposals: () => {},
      dompurify,
      ...extraProps,
    };

    const renderWith = async overrides => {
      await act(async () => {
        root.render(React.createElement(AskWindow, { ...baseProps, ...overrides }));
      });
    };

    await renderWith({});
    return {
      env,
      doc,
      root,
      sentMessages,
      getPinToggleCount: () => pinToggleCount,
      renderWith,
      async unmount() {
        await act(async () => {
          root.unmount();
        });
        env.cleanup();
      },
    };
  }

  try {
    // 1. Non-Mac platform: Ctrl+Enter sends; Enter, Shift+Enter, Meta+Enter, IME, repeat do not.
    let resizeObserverCallback = null;
    const origResizeObserver = globalThis.ResizeObserver;
    globalThis.ResizeObserver = class MockResizeObserver {
      constructor(cb) {
        resizeObserverCallback = cb;
      }
      observe() {}
      disconnect() {}
    };
    const linux = await mountWithPlatform("Linux x86_64");
    try {
      const { doc, env, sentMessages } = linux;
      const textarea = doc.querySelector('[data-testid="ask-input"]');
      const sendBtn = doc.querySelector('[data-testid="ask-send-btn"]');
      const hint = doc.querySelector('[data-testid="ask-composer-hint"]');

      // A3: checklist quick prompt is gone; four expected prompts remain.
      assert.equal(doc.querySelector('[data-testid="ask-quick-checklist"]'), null);
      const quickLabels = Array.from(
        doc.querySelectorAll('[data-testid="ask-quick-actions"] button'),
      ).map(btn => btn.textContent.trim());
      assert.deepEqual(quickLabels, [
        "Explain this",
        "Summarize",
        "Find sources",
        "Suggest an edit",
      ]);

      // A4 + C06 + C09: Send button badge, tooltip, ARIA, concise single-line placeholder, and sr-only hint.
      assert.equal(sendBtn.disabled, true);
      assert.equal(sendBtn.textContent, "SendCtrl+↵");
      assert.equal(sendBtn.querySelector("kbd.kb-ask-send-shortcut").textContent, "Ctrl+↵");
      assert.equal(sendBtn.getAttribute("title"), "Send (Ctrl+Enter)");
      assert.equal(sendBtn.getAttribute("aria-label"), "Send question (Ctrl+Enter)");
      assert.equal(sendBtn.getAttribute("aria-keyshortcuts"), "Control+Enter");
      assert.equal(textarea.getAttribute("placeholder"), "Ask about what you're reading…");
      assert.equal(textarea.getAttribute("aria-describedby"), "kb-ask-composer-hint");
      assert.ok(hint.classList.contains("kb-sr-only"));
      assert.equal(hint.textContent, "Ctrl+Enter to send. Enter adds a new line.");

      // C02 + F4: textarea auto-sizes to content height up to 110px, recomputes on dock and width changes,
      // and resets when cleared.
      let mockScrollHeight = 68;
      Object.defineProperty(textarea, "scrollHeight", {
        get: () => mockScrollHeight,
        configurable: true,
      });
      await act(async () => {
        setReactTextareaValue(textarea, "Line 1\nLine 2\nLine 3");
      });
      assert.equal(sendBtn.disabled, false);
      assert.equal(textarea.style.height, "68px");

      // F4: Docking recomputes textarea height immediately.
      mockScrollHeight = 92;
      await linux.renderWith({ docked: true });
      assert.equal(textarea.style.height, "92px", "F4: docking must recompute composer height");

      // F4: ResizeObserver fires on width changes (initial observation records baseline width,
      // height-only notification is ignored, width change recomputes height).
      assert.equal(typeof resizeObserverCallback, "function", "F4: AskWindow must observe textarea width");
      await act(async () => {
        resizeObserverCallback([{ contentRect: { width: 245, height: 92 } }]);
      });
      mockScrollHeight = 44;
      await act(async () => {
        resizeObserverCallback([{ contentRect: { width: 245, height: 92 } }]);
      });
      assert.equal(textarea.style.height, "92px", "F4: height-only resize must not trigger recompute loop");
      await act(async () => {
        resizeObserverCallback([{ contentRect: { width: 420, height: 92 } }]);
      });
      assert.equal(textarea.style.height, "44px", "F4: width change must recompute composer height");

      mockScrollHeight = 180;
      await act(async () => {
        setReactTextareaValue(textarea, "Line 1\nLine 2\nLine 3\nLine 4\nLine 5\nLine 6");
      });
      assert.equal(textarea.style.height, "110px");
      await linux.renderWith({ docked: false });

      // A5: plain Enter, Shift+Enter, Meta+Enter, IME composition, and repeat never send.
      const KeyEvent = env.dom.window.KeyboardEvent;
      for (const init of [
        { key: "Enter" },
        { key: "Enter", shiftKey: true },
        { key: "Enter", metaKey: true },
        { key: "Enter", ctrlKey: true, isComposing: true },
        { key: "Enter", ctrlKey: true, repeat: true },
      ]) {
        const ev = new KeyEvent("keydown", { ...init, bubbles: true, cancelable: true });
        await act(async () => {
          textarea.dispatchEvent(ev);
        });
        assert.equal(ev.defaultPrevented, false, `Non-send keydown ${JSON.stringify(init)} must not preventDefault`);
        assert.equal(sentMessages.length, 0, `Non-send keydown ${JSON.stringify(init)} must not send`);
      }

      // Ctrl+Enter sends and resets textarea height when draft clears.
      const sendEv = new KeyEvent("keydown", { key: "Enter", ctrlKey: true, bubbles: true, cancelable: true });
      await act(async () => {
        textarea.dispatchEvent(sendEv);
      });
      assert.equal(sendEv.defaultPrevented, true);
      assert.deepEqual(sentMessages, ["Line 1\nLine 2\nLine 3\nLine 4\nLine 5\nLine 6"]);
      assert.equal(textarea.value, "");
      assert.equal(textarea.style.height, "");

      // F11: Sending from the Send button returns focus to ask-input instead of dropping to body.
      await act(async () => {
        setReactTextareaValue(textarea, "Send via button");
      });
      sendBtn.focus();
      assertActiveElement(doc, sendBtn, "Expected sendBtn to hold focus before click");
      await act(async () => {
        sendBtn.click();
      });
      assert.equal(sentMessages.at(-1), "Send via button");
      assertActiveElement(
        doc,
        textarea,
        "F11: activating Send button must return focus to ask-input",
      );

      // A6 + F3 + #382 (C03): Section chip states (following, from selection, locked with icon, sharing off)
      // use a circular i button + frosted dialog popover rather than a hover-only title tooltip.
      const chip = doc.querySelector('[data-testid="ask-chip-section"]');
      const infoBtn = doc.querySelector('[data-testid="ask-chip-section-info-btn"]');
      assert.equal(chip.textContent, "Section: Overview · Follows scrolling");
      assert.equal(chip.getAttribute("title"), null, "#382: section chip must not rely on native title tooltip");
      assert.equal(chip.getAttribute("aria-pressed"), "false");
      assert.equal(chip.disabled, false);
      assert.equal(doc.querySelector('[data-testid="ask-chip-section-lock-icon"]'), null);
      assert.ok(infoBtn, "#382: expected circular i info button beside section chip");
      assert.equal(infoBtn.getAttribute("aria-label"), "About section context");
      assert.equal(infoBtn.getAttribute("aria-haspopup"), "dialog");
      assert.equal(infoBtn.getAttribute("aria-expanded"), "false");
      assert.equal(infoBtn.getAttribute("aria-controls"), "kb-ask-section-info-popover");
      assert.equal(doc.querySelector('[data-testid="ask-section-info-popover"]'), null);

      // Opening the i popover focuses its Close button and shows the Following explanation.
      await act(async () => {
        infoBtn.click();
      });
      assert.equal(infoBtn.getAttribute("aria-expanded"), "true");
      const popover = doc.querySelector('[data-testid="ask-section-info-popover"]');
      assert.ok(popover);
      assert.equal(popover.getAttribute("role"), "dialog");
      assert.equal(popover.getAttribute("aria-labelledby"), "kb-ask-section-info-title");
      assert.equal(popover.getAttribute("aria-describedby"), "kb-ask-section-info-explanation");
      assert.match(
        doc.querySelector('[data-testid="ask-section-info-explanation"]').textContent,
        /section you're reading/i,
      );
      const closeBtn = doc.querySelector('[data-testid="ask-section-info-close-btn"]');
      assertActiveElement(doc, closeBtn, "#382: opening popover should focus its Close button");

      // C03: pointerdown + click on the open i button must toggle it CLOSED (never reopen).
      await act(async () => {
        infoBtn.dispatchEvent(new env.dom.window.MouseEvent("mousedown", { bubbles: true }));
        infoBtn.click();
      });
      assert.equal(
        doc.querySelector('[data-testid="ask-section-info-popover"]'),
        null,
        "C03: second press on open i button must close the popover",
      );
      assertActiveElement(doc, infoBtn, "C03: toggling i closed keeps focus on i button");

      // Re-open, then dismiss with Escape: closes popover, returns focus to i, and prevents default so Ask does not minimize.
      await act(async () => {
        infoBtn.click();
      });
      assert.ok(doc.querySelector('[data-testid="ask-section-info-popover"]'));
      const escEv = new KeyEvent("keydown", { key: "Escape", bubbles: true, cancelable: true });
      await act(async () => {
        doc.querySelector('[data-testid="ask-section-info-close-btn"]').dispatchEvent(escEv);
      });
      assert.equal(escEv.defaultPrevented, true, "#382: Escape on section popover must prevent Ask minimize");
      assert.equal(doc.querySelector('[data-testid="ask-section-info-popover"]'), null);
      assertActiveElement(doc, infoBtn, "#382: Escape must return focus to i trigger");

      // Close button also returns focus to i trigger.
      await act(async () => {
        infoBtn.click();
      });
      await act(async () => {
        doc.querySelector('[data-testid="ask-section-info-close-btn"]').click();
      });
      assert.equal(doc.querySelector('[data-testid="ask-section-info-popover"]'), null);
      assertActiveElement(doc, infoBtn, "#382: Close button must return focus to i trigger");

      // F3: Active text selection shows 'From your selection' with aria-pressed=false; clicking still locks.
      await linux.renderWith({
        sectionPinned: false,
        selection: {
          text: "Selected quote",
          sectionSlug: "overview",
          blockId: "b-1",
          charCount: 14,
        },
      });
      const selChip = doc.querySelector('[data-testid="ask-chip-section"]');
      assert.equal(selChip.textContent, "Section: Overview · From your selection");
      assert.equal(selChip.getAttribute("title"), null);
      assert.equal(selChip.getAttribute("aria-pressed"), "false");
      assert.equal(doc.querySelector('[data-testid="ask-chip-section-lock-icon"]'), null);
      await act(async () => {
        doc.querySelector('[data-testid="ask-chip-section-info-btn"]').click();
      });
      assert.match(
        doc.querySelector('[data-testid="ask-section-info-explanation"]').textContent,
        /text you selected/i,
      );
      await act(async () => {
        doc.querySelector('[data-testid="ask-section-info-close-btn"]').click();
      });

      await act(async () => {
        selChip.click();
      });
      assert.equal(linux.getPinToggleCount(), 1);

      await linux.renderWith({
        sectionPinned: true,
        selection: {
          text: "Selected quote",
          sectionSlug: "overview",
          blockId: "b-1",
          charCount: 14,
        },
      });
      const lockedChip = doc.querySelector('[data-testid="ask-chip-section"]');
      assert.equal(lockedChip.textContent, "Section: Overview · Locked");
      assert.equal(lockedChip.getAttribute("title"), null);
      assert.equal(lockedChip.getAttribute("aria-pressed"), "true");
      assert.equal(lockedChip.disabled, false);
      const lockIcon = doc.querySelector('[data-testid="ask-chip-section-lock-icon"]');
      assert.ok(lockIcon, "Locked section chip must render lock icon");
      assert.equal(lockIcon.getAttribute("aria-hidden"), "true");
      await act(async () => {
        doc.querySelector('[data-testid="ask-chip-section-info-btn"]').click();
      });
      assert.match(
        doc.querySelector('[data-testid="ask-section-info-explanation"]').textContent,
        /Locked to this section/i,
      );
      await act(async () => {
        doc.querySelector('[data-testid="ask-section-info-close-btn"]').click();
      });

      await linux.renderWith({ sectionPinned: true, shareView: false });
      const offChip = doc.querySelector('[data-testid="ask-chip-section"]');
      const offInfoBtn = doc.querySelector('[data-testid="ask-chip-section-info-btn"]');
      assert.equal(offChip.getAttribute("title"), null);
      assert.equal(offChip.disabled, true);
      assert.equal(offChip.getAttribute("aria-pressed"), "true");
      assert.equal(offInfoBtn.disabled, false, "#382: i button stays enabled when View sharing is off");
      await act(async () => {
        offInfoBtn.click();
      });
      assert.match(
        doc.querySelector('[data-testid="ask-section-info-explanation"]').textContent,
        /View sharing is off/i,
      );

      // C03: If the active section disappears while the popover is open, it closes and falls back focus to composer.
      await linux.renderWith({ activeSectionSlug: "", sectionTitles: {}, shareView: true });
      assert.equal(doc.querySelector('[data-testid="ask-section-info-popover"]'), null);
      assertActiveElement(
        doc,
        doc.querySelector('[data-testid="ask-input"]'),
        "C03: losing section trigger while popover is open must fall back focus to ask-input",
      );

      // C09: Popover has tabIndex=-1; Escape on document closes popover without minimizing Ask; focus moving outside closes popover without stealing focus.
      await linux.renderWith({ activeSectionSlug: "overview", sectionTitles: { overview: "Overview" }, shareView: true });
      await act(async () => {
        doc.querySelector('[data-testid="ask-chip-section-info-btn"]').click();
      });
      const focusablePopover = doc.querySelector('[data-testid="ask-section-info-popover"]');
      assert.equal(focusablePopover.getAttribute("tabindex"), "-1", "C09: popover must have tabIndex=-1");
      focusablePopover.focus();
      assertActiveElement(doc, focusablePopover, "C09: focusable popover should receive focus");
      const docEsc = new KeyEvent("keydown", { key: "Escape", bubbles: true, cancelable: true });
      await act(async () => {
        doc.body.dispatchEvent(docEsc);
      });
      assert.equal(docEsc.defaultPrevented, true, "C09: document-level Escape must intercept while popover is open");
      assert.equal(doc.querySelector('[data-testid="ask-section-info-popover"]'), null);
      assertActiveElement(
        doc,
        doc.querySelector('[data-testid="ask-chip-section-info-btn"]'),
        "C09: document-level Escape must return focus to i trigger",
      );

      await act(async () => {
        doc.querySelector('[data-testid="ask-chip-section-info-btn"]').click();
      });
      assert.ok(doc.querySelector('[data-testid="ask-section-info-popover"]'));
      const inputEl = doc.querySelector('[data-testid="ask-input"]');
      await act(async () => {
        inputEl.focus();
        inputEl.dispatchEvent(new env.dom.window.FocusEvent("focusin", { bubbles: true }));
      });
      assert.equal(
        doc.querySelector('[data-testid="ask-section-info-popover"]'),
        null,
        "C09: moving focus outside popover + trigger must dismiss popover",
      );
      assertActiveElement(doc, inputEl, "C09: dismissing on focus leave must not steal focus back");

      // C18 + PR-2: focusout(null) without Tab keeps popup open; Tab moves focus to next control after i;
      // Shift+Tab returns focus to i; outside tap on non-focusable area inside Ask returns focus to i.
      await act(async () => {
        doc.querySelector('[data-testid="ask-chip-section-info-btn"]').click();
      });
      const closeForBlur = doc.querySelector('[data-testid="ask-section-info-close-btn"]');
      assertActiveElement(doc, closeForBlur, "C18: Close should hold focus");
      await act(async () => {
        closeForBlur.dispatchEvent(
          new env.dom.window.FocusEvent("focusout", { bubbles: true, relatedTarget: null }),
        );
      });
      assert.ok(
        doc.querySelector('[data-testid="ask-section-info-popover"]'),
        "C18: focusout with null relatedTarget and no Tab press must keep section popover open",
      );
      await act(async () => {
        closeForBlur.dispatchEvent(new KeyEvent("keydown", { key: "Tab", bubbles: true, cancelable: true }));
      });
      assert.equal(
        doc.querySelector('[data-testid="ask-section-info-popover"]'),
        null,
        "PR-2: forward Tab must dismiss section popover",
      );
      assert.ok(
        doc.activeElement !== doc.body &&
          doc.activeElement !== doc.querySelector('[data-testid="ask-chip-section-info-btn"]'),
        "PR-2: forward Tab must move focus to next control after i (not BODY or i)",
      );

      await act(async () => {
        doc.querySelector('[data-testid="ask-chip-section-info-btn"]').click();
      });
      await act(async () => {
        doc
          .querySelector('[data-testid="ask-section-info-close-btn"]')
          .dispatchEvent(new KeyEvent("keydown", { key: "Tab", shiftKey: true, bubbles: true, cancelable: true }));
      });
      assert.equal(doc.querySelector('[data-testid="ask-section-info-popover"]'), null);
      assertActiveElement(
        doc,
        doc.querySelector('[data-testid="ask-chip-section-info-btn"]'),
        "PR-2: Shift+Tab from section popover must return focus to i trigger",
      );

      await act(async () => {
        doc.querySelector('[data-testid="ask-chip-section-info-btn"]').click();
      });
      const nonFocusableDown = new env.dom.window.MouseEvent("mousedown", {
        bubbles: true,
        cancelable: true,
      });
      await act(async () => {
        doc.querySelector(".kb-ask-ctx-heading").dispatchEvent(nonFocusableDown);
      });
      assert.equal(
        nonFocusableDown.defaultPrevented,
        true,
        "C20: mousedown on non-focusable area inside Ask must preventDefault so browser does not blur to BODY",
      );
      assert.equal(doc.querySelector('[data-testid="ask-section-info-popover"]'), null);
      assertActiveElement(
        doc,
        doc.querySelector('[data-testid="ask-chip-section-info-btn"]'),
        "PR-2/C20: outside tap on non-focusable area inside Ask must restore focus to i trigger",
      );

      await act(async () => {
        doc.querySelector('[data-testid="ask-chip-section-info-btn"]').click();
      });
      const focusableDown = new env.dom.window.MouseEvent("mousedown", {
        bubbles: true,
        cancelable: true,
      });
      await act(async () => {
        doc.querySelector('[data-testid="ask-input"]').dispatchEvent(focusableDown);
      });
      assert.equal(
        focusableDown.defaultPrevented,
        false,
        "C20: mousedown on focusable ask-input must NOT preventDefault so composer takes focus normally",
      );
      assert.equal(doc.querySelector('[data-testid="ask-section-info-popover"]'), null);

      // C10: Closing Ask while popover is open must NOT queue focus back to i on next reopen.
      await act(async () => {
        doc.querySelector('[data-testid="ask-chip-section-info-btn"]').click();
      });
      assert.ok(doc.querySelector('[data-testid="ask-section-info-popover"]'));
      await linux.renderWith({ mode: "closed" });
      await linux.renderWith({ mode: "open" });
      assert.equal(doc.querySelector('[data-testid="ask-section-info-popover"]'), null);
      assertActiveElement(
        doc,
        doc.querySelector('[data-testid="ask-input"]'),
        "C10: reopening Ask after closing it with popover open must focus ask-input, not i button",
      );
    } finally {
      await linux.unmount();
      globalThis.ResizeObserver = origResizeObserver;
    }

    // 2. Mac platform: Cmd+Enter (⌘↵) sends; Ctrl+Enter does not.
    const mac = await mountWithPlatform("MacIntel");
    try {
      const { doc, env, sentMessages } = mac;
      const textarea = doc.querySelector('[data-testid="ask-input"]');
      const sendBtn = doc.querySelector('[data-testid="ask-send-btn"]');
      const hint = doc.querySelector('[data-testid="ask-composer-hint"]');

      assert.equal(sendBtn.querySelector("kbd.kb-ask-send-shortcut").textContent, "⌘↵");
      assert.equal(sendBtn.getAttribute("title"), "Send (Cmd+Enter)");
      assert.equal(sendBtn.getAttribute("aria-label"), "Send question (Cmd+Enter)");
      assert.equal(sendBtn.getAttribute("aria-keyshortcuts"), "Meta+Enter");
      assert.equal(textarea.getAttribute("placeholder"), "Ask about what you're reading…");
      assert.equal(hint.textContent, "Cmd+Enter to send. Enter adds a new line.");

      await act(async () => {
        setReactTextareaValue(textarea, "Mac shortcut test");
      });

      const KeyEvent = env.dom.window.KeyboardEvent;
      await act(async () => {
        textarea.dispatchEvent(
          new KeyEvent("keydown", { key: "Enter", ctrlKey: true, bubbles: true, cancelable: true }),
        );
      });
      assert.equal(sentMessages.length, 0, "Ctrl+Enter must not send on Mac");

      const macSend = new KeyEvent("keydown", { key: "Enter", metaKey: true, bubbles: true, cancelable: true });
      await act(async () => {
        textarea.dispatchEvent(macSend);
      });
      assert.equal(macSend.defaultPrevented, true);
      assert.deepEqual(sentMessages, ["Mac shortcut test"]);
    } finally {
      await mac.unmount();
    }
  } finally {
    await vite.close();
  }
});

function deferred() {
  let resolve;
  let reject;
  const promise = new Promise((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

test("#374/#368 (C01/C02): KnowledgeApp defers History heading focus across loads, restores Archive/Restore focus, and avoids stealing focus", async () => {
  const env = installJsdomGlobals();
  const { createRoot } = await import("react-dom/client");
  const { vite, KnowledgeApp } = await loadUiComponents();
  const doc = env.dom.window.document;
  const rootEl = doc.getElementById("root");
  const root = createRoot(rootEl);

  const savedSlug = "ask-20261218-0100-latency-abcdef";
  const pagesByKey = {
    "team/home": {
      space: "team",
      page: "home",
      title: "Team Home",
      summary: "Home summary",
      tags: [],
      status: "active",
      revision: 2,
      body: "## Overview\n\nWelcome home.",
      updated_at_utc: "2026-12-18T01:00:00Z",
      last_editor: { kind: "person", label: "Alice" },
      links: [],
      backlinks: [],
      open_notes: [],
    },
    "team/new-guide": {
      space: "team",
      page: "new-guide",
      title: "Canonical Guide",
      summary: "Merged destination page.",
      tags: [],
      status: "active",
      revision: 3,
      body: "## Guide\n\nMerged content.",
      updated_at_utc: "2026-12-18T02:00:00Z",
      last_editor: { kind: "person", label: "Alice" },
      links: [],
      backlinks: [],
      open_notes: [],
    },
    [`personal/${savedSlug}`]: {
      space: "personal",
      page: savedSlug,
      title: "What is the release checklist?",
      summary: "Saved Ask conversation (4 messages).",
      tags: ["ask-conversation"],
      status: "active",
      revision: 2,
      body: SAMPLE_SAVED_ASK_BODY,
      updated_at_utc: "2026-12-18T01:15:00Z",
      last_editor: { kind: "person", label: "Alice" },
      links: [],
      backlinks: [],
      open_notes: [],
    },
  };

  let nextReadDeferred = null;
  let nextArchiveDeferred = null;
  let failNextRead = "";
  let failNextArchive = false;

  const apiClient = {
    bootstrap: async () => ({
      status: "ready",
      session: { displayName: "Alice", assistantName: "Nova" },
    }),
    reset: () => {},
    counts: async () => ({ pending_proposals: 0 }),
    listPages: async ({ space }) => ({
      total: 1,
      pages: [space === "personal" ? pagesByKey[`personal/${savedSlug}`] : pagesByKey["team/home"]],
    }),
    readPage: async (space, slug, { revision = null } = {}) => {
      const key = `${space}/${slug}`;
      if (nextReadDeferred) {
        const d = nextReadDeferred;
        nextReadDeferred = null;
        return d.promise;
      }
      if (failNextRead) {
        const mode = failNextRead;
        failNextRead = "";
        if (mode === "not_found") {
          const err = new Error("Not found");
          err.status = 404;
          err.code = "not_found";
          throw err;
        }
        const err = new Error("Temporary server error");
        err.status = 503;
        throw err;
      }
      if (key === "team/old-guide") {
        const canonical = pagesByKey["team/new-guide"];
        return {
          page: {
            ...canonical,
            redirected_from: "team/old-guide",
            ...(revision ? { shown_revision: revision } : {}),
          },
        };
      }
      const base = pagesByKey[key];
      if (!base) {
        const err = new Error("Not found");
        err.status = 404;
        err.code = "not_found";
        throw err;
      }
      return {
        page: revision ? { ...base, shown_revision: revision } : { ...base },
      };
    },
    archivePage: async (space, slug) => {
      const key = `${space}/${slug}`;
      if (nextArchiveDeferred) {
        const d = nextArchiveDeferred;
        nextArchiveDeferred = null;
        return d.promise;
      }
      if (failNextArchive) {
        failNextArchive = false;
        const err = new Error("Conflict while archiving");
        err.status = 409;
        throw err;
      }
      pagesByKey[key] = { ...pagesByKey[key], status: "archived", revision: pagesByKey[key].revision + 1 };
      return { page: { ...pagesByKey[key] } };
    },
    savePage: async (space, slug, payload = {}) => {
      const key = `${space}/${slug}`;
      pagesByKey[key] = {
        ...pagesByKey[key],
        ...(payload.body !== undefined ? { body: payload.body } : {}),
        status: "active",
        revision: pagesByKey[key].revision + 1,
      };
      return { page: { ...pagesByKey[key] } };
    },
    health: async () => ({
      space: "team",
      broken_links: [],
      orphan_pages: [],
      stale_pages: [],
      frozen_pages: [],
      pages_with_open_notes: [],
      pending_contributions: 0,
    }),
    listContributions: async () => ({ contributions: [] }),
    findAskSessionKey: async () => ({ sessionKey: "ask-focus-1", eventCursor: "cur-1" }),
    ensureAskSessionKey: async () => ({ sessionKey: "ask-focus-1", eventCursor: "cur-1" }),
    getAskSessionKey: () => "ask-focus-1",
    getAskMessages: async () => ({ status: "ok", event_cursor: "cur-1", messages: [] }),
    getAskLiveProgress: async () => ({ active: false, steps: [] }),
    subscribeAskEvents: () => ({ close() {} }),
    listAskHistory: async () => ({
      total: 1,
      items: [
        {
          space: "personal",
          page: savedSlug,
          title: "What is the release checklist?",
          ended_at: "2026-12-18T01:15:00Z",
          message_count: 4,
        },
      ],
    }),
    startNewAskConversation: async () => ({
      saved: true,
      alreadySaved: false,
      savedPage: `personal/${savedSlug}`,
      savedPageSlug: savedSlug,
      partCount: 1,
      messageCount: 4,
      redactedCount: 0,
      sessionKey: "ask-focus-2",
      eventCursor: "cur-2",
    }),
    pageHistory: async () => ({
      revisions: [
        { revision: 2, title: "What is the release checklist?", updated_at_utc: "2026-12-18T01:15:00Z" },
        { revision: 1, title: "What is the release checklist?", updated_at_utc: "2026-12-18T01:00:00Z" },
      ],
    }),
  };

  try {
    await act(async () => {
      root.render(React.createElement(KnowledgeApp, { apiClient, dompurify }));
    });
    assert.equal(doc.querySelector('[data-testid="article-title"]')?.textContent, "Team Home");

    // Always-mounted polite status live region exists before any Archive/Restore runs (#368).
    const statusLive = doc.querySelector('[data-testid="workspace-status-live"]');
    assert.ok(statusLive, "Expected always-mounted workspace-status-live region");
    assert.equal(statusLive.getAttribute("role"), "status");
    assert.equal(statusLive.getAttribute("aria-live"), "polite");
    assert.equal(statusLive.getAttribute("aria-atomic"), "true");

    // 1. #374: Open Ask -> History -> activate saved page across deferred readPage.
    await act(async () => {
      doc.querySelector('[data-testid="ask-topbar-btn"]').click();
    });
    await act(async () => {
      doc.querySelector('[data-testid="ask-history-btn"]').click();
    });

    const load1 = deferred();
    nextReadDeferred = load1;
    await act(async () => {
      const item = doc.querySelector('[data-testid="ask-history-item"]');
      item.focus();
      item.click();
    });
    // C02: While loading, interim focus stays on ask-history-btn (never dropped to body).
    assertActiveElement(
      doc,
      doc.querySelector('[data-testid="ask-history-btn"]'),
      "C02: interim focus must stay on ask-history-btn while saved page loads",
    );

    await act(async () => {
      load1.resolve({ page: { ...pagesByKey[`personal/${savedSlug}`] } });
    });
    const savedHeading = doc.querySelector('[data-testid="article-title"]');
    assert.equal(savedHeading?.textContent, "What is the release checklist?");
    assertActiveElement(
      doc,
      savedHeading,
      "#374: focus must land on newly loaded saved page heading after load completes",
    );

    // 2. C01: Switch to Wiki health view (stale page & selectedSlug stay on saved page),
    // then open the SAME saved page from History -> must wait for reload before focusing.
    await act(async () => {
      doc.querySelector('[data-testid="nav-health"]').click();
    });
    assert.ok(doc.querySelector('[data-testid="wiki-health-view"]'));

    await act(async () => {
      doc.querySelector('[data-testid="ask-history-btn"]').click();
    });
    const loadFromHealth = deferred();
    nextReadDeferred = loadFromHealth;
    await act(async () => {
      doc.querySelector('[data-testid="ask-history-item"]').click();
    });
    // Reload is in flight; ArticleReader is unmounted and focus rests on ask-history-btn.
    assert.equal(doc.querySelector('[data-testid="article-title"]'), null);
    assertActiveElement(
      doc,
      doc.querySelector('[data-testid="ask-history-btn"]'),
      "C01: focus rests on ask-history-btn while returning from Wiki health",
    );

    await act(async () => {
      loadFromHealth.resolve({ page: { ...pagesByKey[`personal/${savedSlug}`] } });
    });
    assertActiveElement(
      doc,
      doc.querySelector('[data-testid="article-title"]'),
      "C01: returning from Wiki health via History to same page must focus new heading after reload",
    );

    // 3. C01: Viewing historical revision r1 of saved page -> open saved page from History -> waits for current r2.
    await act(async () => {
      env.dom.window.history.pushState(null, "", `/knowledge?space=personal&page=${savedSlug}&revision=1`);
      env.dom.window.dispatchEvent(new env.dom.window.Event("popstate"));
    });
    assert.match(
      doc.querySelector('[data-testid="article-reader"]').textContent,
      /Viewing historical revision r1/,
      "Expected historical revision r1 banner before activating History item",
    );
    await act(async () => {
      doc.querySelector('[data-testid="ask-history-btn"]').click();
    });
    const loadCurrentFromOldRev = deferred();
    nextReadDeferred = loadCurrentFromOldRev;
    await act(async () => {
      doc.querySelector('[data-testid="ask-history-item"]').click();
    });
    assertActiveElement(
      doc,
      doc.querySelector('[data-testid="ask-history-btn"]'),
      "C01: focus rests on ask-history-btn while reloading current revision",
    );
    await act(async () => {
      loadCurrentFromOldRev.resolve({ page: { ...pagesByKey[`personal/${savedSlug}`] } });
    });
    assert.doesNotMatch(
      doc.querySelector('[data-testid="article-reader"]').textContent,
      /Viewing historical revision/,
    );
    assertActiveElement(
      doc,
      doc.querySelector('[data-testid="article-title"]'),
      "C01: opening current revision from History while viewing historical revision must focus new heading after reload",
    );

    // 3b. #368: Archive and Restore on a saved Ask page move focus to Restore / Archive and announce via live region.
    const savedArchiveBtn = doc.querySelector('[data-testid="archive-page-btn"]');
    savedArchiveBtn.focus();
    await act(async () => {
      savedArchiveBtn.click();
    });
    await act(async () => {
      doc.querySelector('[data-testid="archive-page-btn"]').click();
    });
    const savedRestoreBtn = doc.querySelector('[data-testid="restore-page-btn"]');
    assertActiveElement(
      doc,
      savedRestoreBtn,
      "#368: archiving a saved Ask page must move focus to Restore",
    );
    assert.match(statusLive.textContent, /Archived "What is the release checklist\?"\./);
    await act(async () => {
      savedRestoreBtn.click();
    });
    assertActiveElement(
      doc,
      doc.querySelector('[data-testid="archive-page-btn"]'),
      "#368: restoring a saved Ask page must move focus to Archive",
    );
    assert.match(statusLive.textContent, /Restored "What is the release checklist\?"\./);

    // 4. Re-selecting the already-loaded current saved page from History focuses its heading immediately.
    await act(async () => {
      doc.querySelector('[data-testid="ask-history-btn"]').click();
    });
    await act(async () => {
      doc.querySelector('[data-testid="ask-history-item"]').click();
    });
    assertActiveElement(
      doc,
      doc.querySelector('[data-testid="article-title"]'),
      "#374: re-selecting the already-loaded saved page must still focus its heading",
    );

    // 5. C02: Moving focus into Ask composer mid-load prevents focus stealing when load completes.
    await act(async () => {
      doc.querySelector('[data-testid="nav-team"]').click();
    });
    await act(async () => {
      doc.querySelector('[data-testid="ask-history-btn"]').click();
    });
    const slowLoad = deferred();
    nextReadDeferred = slowLoad;
    await act(async () => {
      doc.querySelector('[data-testid="ask-history-item"]').click();
    });
    const composer = doc.querySelector('[data-testid="ask-input"]');
    composer.focus();
    assertActiveElement(doc, composer, "C02: composer should hold focus before slow load resolves");
    await act(async () => {
      slowLoad.resolve({ page: { ...pagesByKey[`personal/${savedSlug}`] } });
    });
    assertActiveElement(
      doc,
      composer,
      "C02: completing a slow History load must not steal focus after user moved to composer",
    );

    // 6. C02: Failed History load (404) keeps focus safely on ask-history-btn (not body).
    await act(async () => {
      doc.querySelector('[data-testid="nav-team"]').click();
    });
    await act(async () => {
      doc.querySelector('[data-testid="ask-history-btn"]').click();
    });
    failNextRead = "not_found";
    await act(async () => {
      doc.querySelector('[data-testid="ask-history-item"]').click();
    });
    assert.ok(doc.querySelector('[data-testid="missing-page-card"]'));
    assertActiveElement(
      doc,
      doc.querySelector('[data-testid="ask-history-btn"]'),
      "C02: failed History load must leave focus on ask-history-btn instead of body",
    );

    // 7. #368: Archive and Restore on ordinary page + live region announcement.
    await act(async () => {
      doc.querySelector('[data-testid="nav-team"]').click();
    });
    const archiveBtn = doc.querySelector('[data-testid="archive-page-btn"]');
    archiveBtn.focus();
    await act(async () => {
      archiveBtn.click();
    });
    await act(async () => {
      doc.querySelector('[data-testid="archive-page-btn"]').click();
    });
    const restoreBtn = doc.querySelector('[data-testid="restore-page-btn"]');
    assert.ok(restoreBtn, "Expected Restore button after archiving");
    assertActiveElement(
      doc,
      restoreBtn,
      "#368: archiving must move keyboard focus to Restore button",
    );
    assert.match(statusLive.textContent, /Archived "Team Home"\./);

    await act(async () => {
      restoreBtn.click();
    });
    const restoredArchiveBtn = doc.querySelector('[data-testid="archive-page-btn"]');
    assert.ok(restoredArchiveBtn, "Expected Archive button after restoring");
    assertActiveElement(
      doc,
      restoredArchiveBtn,
      "#368: restoring must move keyboard focus to Archive button",
    );
    assert.match(statusLive.textContent, /Restored "Team Home"\./);

    // 8. C02: Moving focus to composer mid-Archive must not steal focus when Archive finishes.
    await act(async () => {
      doc.querySelector('[data-testid="archive-page-btn"]').click();
    });
    const slowArchive = deferred();
    nextArchiveDeferred = slowArchive;
    await act(async () => {
      doc.querySelector('[data-testid="archive-page-btn"]').click();
    });
    const composerMidArchive = doc.querySelector('[data-testid="ask-input"]');
    composerMidArchive.focus();
    await act(async () => {
      slowArchive.resolve({
        page: { ...pagesByKey["team/home"], status: "archived", revision: pagesByKey["team/home"].revision + 1 },
      });
    });
    assertActiveElement(
      doc,
      composerMidArchive,
      "C02: Archive completion must not steal focus from composer",
    );
    // Restore Team Home so we can test failed Archive next.
    await act(async () => {
      doc.querySelector('[data-testid="restore-page-btn"]').click();
    });

    // 9. C02 + C07: Failed Archive unmounts ArticleReader and focuses Retry; pressing Retry handles both failed and successful reloads.
    const archiveBtnForFail = doc.querySelector('[data-testid="archive-page-btn"]');
    archiveBtnForFail.focus();
    await act(async () => {
      archiveBtnForFail.click();
    });
    failNextArchive = true;
    await act(async () => {
      doc.querySelector('[data-testid="archive-page-btn"]').click();
    });
    const retryBtn = doc.querySelector('[data-testid="page-error-retry-btn"]');
    assert.ok(retryBtn, "Expected Retry button on failed Archive error banner");
    assertActiveElement(
      doc,
      retryBtn,
      "C02: failed Archive must move focus to Retry button instead of body",
    );

    // C07: Pressing Retry when reload fails again keeps focus on Retry.
    failNextRead = "error";
    await act(async () => {
      retryBtn.click();
    });
    const retryBtnAgain = doc.querySelector('[data-testid="page-error-retry-btn"]');
    assert.ok(retryBtnAgain, "Expected Retry button after failed retry reload");
    assertActiveElement(
      doc,
      retryBtnAgain,
      "C07: failed Retry reload must restore focus to Retry button",
    );

    // C11: Pressing Retry when reload returns 404 focuses missing-page-title instead of body.
    failNextRead = "not_found";
    await act(async () => {
      retryBtnAgain.click();
    });
    const missingTitle = doc.querySelector('[data-testid="missing-page-title"]');
    assert.ok(missingTitle, "Expected missing-page-title on 404 retry reload");
    assertActiveElement(
      doc,
      missingTitle,
      "C11: 404 Retry reload must move focus to missing-page-title instead of body",
    );

    // Re-trigger failed Archive and verify successful Retry focuses article-title (C07).
    await act(async () => {
      doc.querySelector('[data-testid="nav-personal"]').click();
    });
    await act(async () => {
      doc.querySelector('[data-testid="nav-team"]').click();
    });
    await act(async () => {
      doc.querySelector('[data-testid="archive-page-btn"]').click();
    });
    failNextArchive = true;
    await act(async () => {
      doc.querySelector('[data-testid="archive-page-btn"]').click();
    });
    const retryBtnForSuccess = doc.querySelector('[data-testid="page-error-retry-btn"]');
    assertActiveElement(doc, retryBtnForSuccess, "C07: Retry button should hold focus before retry click");
    await act(async () => {
      retryBtnForSuccess.click();
    });
    assertActiveElement(
      doc,
      doc.querySelector('[data-testid="article-title"]'),
      "C07: successful Retry reload must move focus to article-title",
    );

    // 10. C06: Archive, Restore, and failed Archive while URL pins &revision=<current>.
    const currentHomeRev = pagesByKey["team/home"].revision;
    await act(async () => {
      env.dom.window.history.pushState(null, "", `/knowledge?space=team&page=home&revision=${currentHomeRev}`);
      env.dom.window.dispatchEvent(new env.dom.window.Event("popstate"));
    });
    assert.doesNotMatch(
      doc.querySelector('[data-testid="article-reader"]').textContent,
      /Viewing historical revision/,
    );
    const revArchiveBtn = doc.querySelector('[data-testid="archive-page-btn"]');
    assert.ok(revArchiveBtn, "Expected Archive button when URL pins current revision");
    revArchiveBtn.focus();
    await act(async () => {
      revArchiveBtn.click();
    });
    await act(async () => {
      doc.querySelector('[data-testid="archive-page-btn"]').click();
    });
    const revRestoreBtn = doc.querySelector('[data-testid="restore-page-btn"]');
    assert.ok(revRestoreBtn, "C06: Archive with &revision=<current> must show Restore button");
    assertActiveElement(
      doc,
      revRestoreBtn,
      "C06: Archive with &revision=<current> must move focus to Restore button",
    );
    assert.match(statusLive.textContent, /Archived "Team Home"\./);
    assert.equal(
      new URL(env.dom.window.location.href).searchParams.get("revision"),
      null,
      "C06: Archive must clear stale revision query parameter from URL",
    );

    // Pin the newly created archived revision in the URL and verify Restore works too.
    const archivedHomeRev = pagesByKey["team/home"].revision;
    await act(async () => {
      env.dom.window.history.pushState(null, "", `/knowledge?space=team&page=home&revision=${archivedHomeRev}`);
      env.dom.window.dispatchEvent(new env.dom.window.Event("popstate"));
    });
    const pinnedRestoreBtn = doc.querySelector('[data-testid="restore-page-btn"]');
    pinnedRestoreBtn.focus();
    await act(async () => {
      pinnedRestoreBtn.click();
    });
    assertActiveElement(
      doc,
      doc.querySelector('[data-testid="archive-page-btn"]'),
      "C06: Restore with &revision=<current> must move focus to Archive button",
    );
    assert.match(statusLive.textContent, /Restored "Team Home"\./);

    // Failed Archive while URL pins &revision=<current> shows error banner, clears stale statusNotice (PR-5), and focuses Retry.
    const nextCurrentRev = pagesByKey["team/home"].revision;
    await act(async () => {
      env.dom.window.history.pushState(null, "", `/knowledge?space=team&page=home&revision=${nextCurrentRev}`);
      env.dom.window.dispatchEvent(new env.dom.window.Event("popstate"));
    });
    const revFailArchiveBtn = doc.querySelector('[data-testid="archive-page-btn"]');
    revFailArchiveBtn.focus();
    await act(async () => {
      revFailArchiveBtn.click();
    });
    failNextArchive = true;
    await act(async () => {
      doc.querySelector('[data-testid="archive-page-btn"]').click();
    });
    assertActiveElement(
      doc,
      doc.querySelector('[data-testid="page-error-retry-btn"]'),
      "C06: failed Archive with &revision=<current> must show error banner and focus Retry",
    );
    assert.equal(statusLive.textContent.trim(), "", "PR-5: failed Archive must clear stale statusNotice");

    // 11. PR-4: Re-selecting the same saved page from History after 404/error retries fetch and focuses article-title;
    // clicking Open saved page in askNotice also loads the saved page and focuses article-title.
    await act(async () => {
      doc.querySelector('[data-testid="nav-team"]').click();
    });
    await act(async () => {
      doc.querySelector('[data-testid="ask-history-btn"]').click();
    });
    failNextRead = "not_found";
    await act(async () => {
      doc.querySelector('[data-testid="ask-history-item"]').click();
    });
    assert.ok(doc.querySelector('[data-testid="missing-page-card"]'));
    assertActiveElement(doc, doc.querySelector('[data-testid="ask-history-btn"]'), "PR-4: 404 leaves focus on History");
    // Re-select the exact SAME savedSlug from History while pageNotFound is true -> retries and focuses heading!
    await act(async () => {
      doc.querySelector('[data-testid="ask-history-btn"]').click();
    });
    await act(async () => {
      doc.querySelector('[data-testid="ask-history-item"]').click();
    });
    assert.equal(doc.querySelector('[data-testid="article-title"]')?.textContent, "What is the release checklist?");
    assertActiveElement(
      doc,
      doc.querySelector('[data-testid="article-title"]'),
      "PR-4: re-selecting same saved page from History after 404 must retry load and focus heading",
    );

    // Open saved page button in Ask saved notice also moves focus to article-title.
    await act(async () => {
      doc.querySelector('[data-testid="nav-team"]').click();
    });
    await act(async () => {
      doc.querySelector('[data-testid="ask-new-conversation-btn"]').click();
    });
    const openSavedBtn = doc.querySelector('[data-testid="ask-open-saved-page-btn"]');
    assert.ok(openSavedBtn, "Expected Open saved page button in ask-saved-notice");
    openSavedBtn.focus();
    await act(async () => {
      openSavedBtn.click();
    });
    assertActiveElement(
      doc,
      doc.querySelector('[data-testid="article-title"]'),
      "PR-4: clicking Open saved page must land focus on loaded saved page heading",
    );

    // 12. PR-3: Merged/redirected page (team/old-guide -> team/new-guide) supports Archive, Restore, and failed Archive -> Retry focus.
    await act(async () => {
      env.dom.window.history.pushState(null, "", "/knowledge?space=team&page=old-guide");
      env.dom.window.dispatchEvent(new env.dom.window.Event("popstate"));
    });
    assert.equal(doc.querySelector('[data-testid="article-title"]')?.textContent, "Canonical Guide");
    const mergedArchiveBtn = doc.querySelector('[data-testid="archive-page-btn"]');
    mergedArchiveBtn.focus();
    await act(async () => {
      mergedArchiveBtn.click();
    });
    await act(async () => {
      doc.querySelector('[data-testid="archive-page-btn"]').click();
    });
    assertActiveElement(
      doc,
      doc.querySelector('[data-testid="restore-page-btn"]'),
      "PR-3: Archive on merged/redirected page must move focus to Restore",
    );
    assert.match(statusLive.textContent, /Archived "Canonical Guide"\./);
    await act(async () => {
      doc.querySelector('[data-testid="restore-page-btn"]').click();
    });
    assertActiveElement(
      doc,
      doc.querySelector('[data-testid="archive-page-btn"]'),
      "PR-3: Restore on merged/redirected page must move focus to Archive",
    );
    assert.match(statusLive.textContent, /Restored "Canonical Guide"\./);
    // PR-5: clicking Refresh clears stale statusNotice before reloading.
    const refreshBtn = Array.from(doc.querySelectorAll("button")).find(
      b => b.textContent?.trim() === "Refresh",
    );
    assert.ok(refreshBtn, "Expected Refresh button in ArticleReader");
    await act(async () => {
      refreshBtn.click();
    });
    assert.equal(statusLive.textContent.trim(), "", "PR-5: Refresh must clear stale statusNotice");
    await act(async () => {
      doc.querySelector('[data-testid="archive-page-btn"]').click();
    });
    failNextArchive = true;
    await act(async () => {
      doc.querySelector('[data-testid="archive-page-btn"]').click();
    });
    const mergedRetry = doc.querySelector('[data-testid="page-error-retry-btn"]');
    assertActiveElement(doc, mergedRetry, "PR-3: failed Archive on redirected page must focus Retry");
    await act(async () => {
      mergedRetry.click();
    });
    assertActiveElement(
      doc,
      doc.querySelector('[data-testid="article-title"]'),
      "PR-3: Retry on merged/redirected page must land focus on Canonical Guide heading",
    );

    // C21: Saving Design on a merged/redirected page updates revision, preserves redirected_from, and shows confirmation toast.
    const revBeforeDesign = pagesByKey["team/new-guide"].revision;
    await act(async () => {
      doc.querySelector('[data-testid="design-panel-btn"]').click();
    });
    assert.ok(doc.querySelector('[data-testid="design-panel"]'), "C21: Design panel must open on merged/redirected page");
    await act(async () => {
      doc.querySelector('[data-testid="design-style-blueprint"]').click();
    });
    await act(async () => {
      doc.querySelector('[data-testid="design-save-btn"]').click();
    });
    assert.equal(
      pagesByKey["team/new-guide"].revision,
      revBeforeDesign + 1,
      "C21: Save design on merged page must persist to canonical page",
    );
    assert.match(
      doc.body.textContent,
      /Saved page design\./,
      "C21: Save design on merged page must display Saved page design toast",
    );
    assert.equal(
      doc.querySelector('[data-testid="design-save-btn"]').disabled,
      true,
      "C21: Save design button must settle back to disabled after saving on merged page",
    );
  } finally {
    await act(async () => {
      root.unmount();
    });
    env.cleanup();
    await vite.close();
  }
});

test("#368: ArticleReader falls back to article-title when no replacement action exists after Archive/Restore", async () => {
  const env = installJsdomGlobals();
  const { createRoot } = await import("react-dom/client");
  const { vite, ArticleReader } = await loadUiComponents();
  const doc = env.dom.window.document;
  const rootEl = doc.getElementById("root");
  const root = createRoot(rootEl);

  const basePage = {
    space: "personal",
    page: "ask-20261218-0100-latency-abcdef",
    title: "Saved Ask Fallback Check",
    summary: "Saved Ask conversation.",
    tags: ["ask-conversation"],
    status: "active",
    revision: 2,
    body: SAMPLE_SAVED_ASK_BODY,
    updated_at_utc: "2026-12-18T01:15:00Z",
    last_editor: { kind: "person", label: "Alice" },
    links: [],
    backlinks: [],
    open_notes: [],
  };

  try {
    const renderPage = async (pageObj, extra = {}) => {
      await act(async () => {
        root.render(
          React.createElement(ArticleReader, {
            page: pageObj,
            apiClient: {},
            previewCacheRef: { current: new Map() },
            onOpenPage: () => {},
            onCreateMissingPage: () => {},
            onEdit: () => {},
            onToggleDesign: () => {},
            onOpenHistory: () => {},
            onArchive: () => {},
            onRestore: () => {},
            onRevertToShown: () => {},
            onRefresh: () => {},
            onOpenProposals: () => {},
            actionBusy: false,
            dompurify,
            ...extra,
          }),
        );
      });
    };

    await renderPage(basePage);
    const archiveBtn = doc.querySelector('[data-testid="archive-page-btn"]');
    archiveBtn.focus();
    await act(async () => {
      archiveBtn.click();
    });
    await act(async () => {
      doc.querySelector('[data-testid="archive-page-btn"]').click();
    });

    // Simulate archived state where no Restore button renders (historical revision view).
    await renderPage({ ...basePage, status: "archived", shown_revision: 1 });
    assert.equal(doc.querySelector('[data-testid="restore-page-btn"]'), null);
    assertActiveElement(
      doc,
      doc.querySelector('[data-testid="article-title"]'),
      "#368: when no replacement Restore button exists, focus must fall back to article-title",
    );
  } finally {
    await act(async () => {
      root.unmount();
    });
    env.cleanup();
    await vite.close();
  }
});
