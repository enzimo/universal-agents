import assert from "node:assert/strict";
import { test } from "node:test";
import {
  DEFAULT_COMPOSER_PLACEHOLDER,
  MAX_THREAD_REFERENCES,
  THREAD_REF_DRAG_MIME,
  buildChatRequestPayload,
  createThreadReferenceState,
  filterPickerThreads,
  findAtThreadTrigger,
  formatThreadReferenceDate,
  isThreadDragEvent,
  parseThreadDragPayload,
  removeAtThreadTrigger,
  renderThreadPicker,
  renderThreadReferenceChips,
  serializeThreadDragPayload,
} from "../assistant_gateway/onboarding_web/assets/chat_thread_references.mjs";

function makeFakeElement(tag) {
  const listeners = new Map();
  const attrs = new Map();
  const el = {
    tagName: tag.toUpperCase(),
    className: "",
    id: "",
    textContent: "",
    title: "",
    type: "",
    disabled: false,
    hidden: false,
    dataset: {},
    children: [],
    setAttribute(name, value) {
      attrs.set(name, String(value));
    },
    getAttribute(name) {
      return attrs.has(name) ? attrs.get(name) : null;
    },
    append(...nodes) {
      this.children.push(...nodes);
    },
    appendChild(node) {
      this.children.push(node);
      return node;
    },
    replaceChildren(...nodes) {
      this.children = [...nodes];
    },
    addEventListener(type, fn) {
      if (!listeners.has(type)) listeners.set(type, []);
      listeners.get(type).push(fn);
    },
    click() {
      (listeners.get("click") || []).forEach((fn) => fn({ preventDefault() {} }));
    },
  };
  return el;
}

const fakeDoc = {
  createElement: makeFakeElement,
};

test("drag payload serializes, parses (including lastActivityAt), and stays distinct from OS file drags", () => {
  const ts = Date.UTC(2026, 11, 20, 12, 0, 0);
  const payload = serializeThreadDragPayload({
    conversationId: "conv_q4_launch",
    sessionKey: "web_chat:s1",
    titleFull: "Q4 Launch Plan",
    lastActivityAt: ts,
  });
  assert.ok(payload.includes("conv_q4_launch"));

  const threadTransfer = {
    types: [THREAD_REF_DRAG_MIME, "text/plain"],
    getData(mime) {
      return mime === THREAD_REF_DRAG_MIME ? payload : "";
    },
  };
  assert.equal(isThreadDragEvent(threadTransfer), true);
  assert.deepEqual(parseThreadDragPayload(threadTransfer), {
    conversationId: "conv_q4_launch",
    sessionKey: "web_chat:s1",
    title: "Q4 Launch Plan",
    lastActivityAt: ts,
  });

  const fileTransfer = {
    types: ["Files"],
    getData() {
      return "";
    },
  };
  assert.equal(isThreadDragEvent(fileTransfer), false);
  assert.equal(parseThreadDragPayload(fileTransfer), null);
});

test("thread reference state enforces 5-cap, deduplication, self-exclusion, removal, pruneSelf, and restore", () => {
  const state = createThreadReferenceState();
  assert.equal(MAX_THREAD_REFERENCES, 5);

  // Self-reference rejected with plain notice
  const selfRes = state.add(
    { conversationId: "conv_cur", title: "Current" },
    { activeConversationId: "conv_cur" },
  );
  assert.equal(selfRes.added, false);
  assert.equal(selfRes.reason, "self");
  assert.match(selfRes.message, /already in this conversation/i);

  // Add 5 unique references
  for (let i = 1; i <= 5; i += 1) {
    const res = state.add(
      { conversationId: `conv_${i}`, title: `Thread ${i}` },
      { activeConversationId: "conv_cur" },
    );
    assert.equal(res.added, true);
  }
  assert.deepEqual(state.ids(), ["conv_1", "conv_2", "conv_3", "conv_4", "conv_5"]);

  // Duplicate rejected
  const dup = state.add({ conversationId: "conv_2", title: "Thread 2" }, { activeConversationId: "conv_cur" });
  assert.equal(dup.added, false);
  assert.equal(dup.reason, "duplicate");

  // 6th rejected at cap
  const over = state.add({ conversationId: "conv_6", title: "Thread 6" }, { activeConversationId: "conv_cur" });
  assert.equal(over.added, false);
  assert.equal(over.reason, "cap");
  assert.match(over.message, /up to 5/i);

  // Remove one and verify we can add another
  assert.equal(state.remove("conv_3"), true);
  assert.equal(state.add({ conversationId: "conv_6", title: "Thread 6" }).added, true);

  // pruneSelf removes chip matching newly selected thread
  assert.equal(state.pruneSelf("conv_2"), true);
  assert.equal(state.ids().includes("conv_2"), false);

  // takeForSend drains and restore brings back deduplicated items after failure
  const taken = state.takeForSend();
  assert.equal(taken.length, 4);
  assert.equal(state.count(), 0);
  state.add({ conversationId: "conv_extra", title: "Added while failing" });
  state.restore(taken, { activeConversationId: "conv_cur" });
  assert.equal(state.count(), 5);
  assert.deepEqual(state.ids().slice(0, 4), ["conv_1", "conv_4", "conv_5", "conv_6"]);
  assert.equal(state.ids()[4], "conv_extra");
});

test("filterPickerThreads spans active, snoozed, dismissed, and archived saved-Ask threads while excluding active and attached", () => {
  const threads = [
    { conversationId: "conv_cur", title: "Current", lastActivityAt: 500 },
    { conversationId: "conv_attached", title: "Already attached", lastActivityAt: 490 },
    { conversationId: "conv_recent", title: "Q4 Rollout", lastActivityAt: 400 },
    { conversationId: "conv_snoozed", title: "Q4 Snoozed Budget", listState: "snoozed", lastActivityAt: 350 },
    { conversationId: "conv_dismissed", title: "Q4 Dismissed Note", listState: "dismissed", lastActivityAt: 300 },
    { conversationId: "conv_archived", title: "Q4 Saved Ask", savedKnowledgePage: "personal/q4", lastActivityAt: 450 },
    { conversationId: "conv_unrelated", title: "Lunch menu", lastActivityAt: 480 },
  ];
  const matches = filterPickerThreads(threads, {
    query: "q4",
    activeConversationId: "conv_cur",
    attachedIds: ["conv_attached"],
  });
  assert.deepEqual(
    matches.map((m) => [m.conversationId, m.sectionBadge]),
    [
      ["conv_archived", "Archived"],
      ["conv_recent", ""],
      ["conv_snoozed", "Snoozed"],
      ["conv_dismissed", "Dismissed"],
    ],
  );
});

test("findAtThreadTrigger and removeAtThreadTrigger handle @, @thread, @query, and ignore email addresses", () => {
  assert.deepEqual(findAtThreadTrigger("Compare with @q4", 16), {
    start: 13,
    end: 16,
    rawQuery: "q4",
    query: "q4",
  });
  assert.deepEqual(findAtThreadTrigger("@thread", 7), {
    start: 0,
    end: 7,
    rawQuery: "thread",
    query: "",
  });
  assert.deepEqual(findAtThreadTrigger("See @thread:launch", 18), {
    start: 4,
    end: 18,
    rawQuery: "thread:launch",
    query: "launch",
  });
  // Email addresses must not trigger the picker
  assert.equal(findAtThreadTrigger("Email alice@example.com", 23), null);

  const trig = findAtThreadTrigger("Compare @q4 with now", 11);
  assert.deepEqual(removeAtThreadTrigger("Compare @q4 with now", trig), {
    text: "Compare  with now",
    cursorPos: 8,
  });
});

test("buildChatRequestPayload wires referenced_conversation_ids for both JSON and multipart FormData", () => {
  // JSON without references omits the key
  const plainJson = buildChatRequestPayload({
    content: "Hello",
    sessionKey: "s1",
    conversationId: "c1",
    clientRequestId: "req1",
  });
  assert.deepEqual(JSON.parse(plainJson.body), {
    message: "Hello",
    session_key: "s1",
    conversation_id: "c1",
    client_request_id: "req1",
  });

  // JSON with references includes referenced_conversation_ids
  const refJson = buildChatRequestPayload({
    content: "Compare",
    sessionKey: "s1",
    conversationId: "c1",
    clientRequestId: "req2",
    referencedConversationIds: ["conv_a", "conv_b"],
  });
  assert.deepEqual(JSON.parse(refJson.body).referenced_conversation_ids, ["conv_a", "conv_b"]);

  // Multipart FormData with attachments + references
  class FakeFormData {
    constructor() {
      this.fields = [];
    }
    append(...args) {
      this.fields.push(args);
    }
  }
  const mp = buildChatRequestPayload({
    content: "Compare file",
    sessionKey: "s1",
    conversationId: "c1",
    clientRequestId: "req3",
    attachments: [{ file: { name: "notes.txt" }, filename: "notes.txt" }],
    referencedConversationIds: ["conv_a"],
    FormDataCtor: FakeFormData,
  });
  assert.deepEqual(mp.headers, {});
  const refField = mp.body.fields.find((entry) => entry[0] === "referenced_conversation_ids");
  assert.ok(refField);
  assert.deepEqual(JSON.parse(refField[1]), ["conv_a"]);
});

test("formatThreadReferenceDate distinguishes same-title threads by relative age or local short date", () => {
  const now = new Date(2026, 11, 22, 18, 0, 0).getTime();
  assert.equal(formatThreadReferenceDate(now - 20 * 1000, now), "now");
  assert.equal(formatThreadReferenceDate(now - 15 * 60 * 1000, now), "15m");
  assert.equal(formatThreadReferenceDate(now - 2 * 3600 * 1000, now), "2h");
  assert.equal(formatThreadReferenceDate(new Date(2026, 11, 15, 22, 30, 0).getTime(), now), "Dec 15");
  assert.equal(formatThreadReferenceDate(new Date(2025, 10, 4, 23, 15, 0).getTime(), now), "Nov 4, 2025");
  assert.equal(formatThreadReferenceDate(0, now), "");
  assert.match(DEFAULT_COMPOSER_PLACEHOLDER, /@/);
});

test("renderThreadReferenceChips and renderThreadPicker show title + date (distinguishing same-title threads), support hidden mode, and wire accessible labels", () => {
  const now = new Date(2026, 11, 22, 18, 0, 0).getTime();
  const dec10 = new Date(2026, 11, 10, 9, 0, 0).getTime();
  const chipContainer = makeFakeElement("div");
  const removed = [];
  const sameTitleItems = [
    { conversationId: "conv_wk_1", title: "Weekly Report", lastActivityAt: now - 3 * 3600 * 1000 },
    { conversationId: "conv_wk_2", title: "Weekly Report", lastActivityAt: dec10 },
  ];
  renderThreadReferenceChips({
    document: fakeDoc,
    container: chipContainer,
    items: sameTitleItems,
    onRemove: (cid) => removed.push(cid),
    now,
  });
  assert.equal(chipContainer.hidden, false);
  assert.equal(chipContainer.children.length, 2);
  const chip1Date = chipContainer.children[0].children[2];
  const chip1Remove = chipContainer.children[0].children[3];
  const chip2Date = chipContainer.children[1].children[2];
  const chip2Remove = chipContainer.children[1].children[3];
  assert.equal(chip1Date.textContent, "3h");
  assert.equal(chip2Date.textContent, "Dec 10");
  assert.match(chip1Remove.getAttribute("aria-label"), /Weekly Report \(3h\)/);
  assert.match(chip2Remove.getAttribute("aria-label"), /Weekly Report \(Dec 10\)/);
  chip1Remove.click();
  assert.deepEqual(removed, ["conv_wk_1"]);

  // Read-only hide keeps container hidden even when items exist
  renderThreadReferenceChips({
    document: fakeDoc,
    container: chipContainer,
    items: sameTitleItems,
    hidden: true,
    disabled: true,
    now,
  });
  assert.equal(chipContainer.hidden, true);

  const listbox = makeFakeElement("div");
  const selected = [];
  renderThreadPicker({
    document: fakeDoc,
    listbox,
    candidates: [
      { conversationId: "conv_wk_1", title: "Weekly Report", lastActivityAt: now - 3 * 3600 * 1000, sectionBadge: "Pinned" },
      { conversationId: "conv_wk_2", title: "Weekly Report", lastActivityAt: dec10, sectionBadge: "Archived" },
    ],
    activeIndex: 1,
    onSelect: (item) => selected.push(item.conversationId),
    now,
  });
  assert.equal(listbox.children.length, 2);
  assert.equal(listbox.children[0].getAttribute("aria-selected"), "false");
  assert.equal(listbox.children[1].getAttribute("aria-selected"), "true");
  assert.equal(listbox.children[1].id, "thread-ref-option-1");
  // Both picker rows display their distinct date labels inside meta container
  assert.equal(listbox.children[0].children[1].children[0].textContent, "3h");
  assert.equal(listbox.children[1].children[1].children[0].textContent, "Dec 10");
  listbox.children[1].click();
  assert.deepEqual(selected, ["conv_wk_2"]);
});
