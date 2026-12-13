import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

import {
  BACKGROUND_HISTORY_LRU_LIMIT,
  JUMP_TO_LATEST_SHOW_PX,
  THREAD_MEMORY_MAX_MESSAGES,
  TRANSCRIPT_SCROLL_EDGE_PX,
  TRANSCRIPT_WINDOW_CHUNK,
  TRANSCRIPT_WINDOW_SIZE,
  canEvictThreadHistory,
  createHydratedThreadLru,
  createTranscriptWindowState,
  evictThreadHistory,
  reconcileTranscriptWindow,
  recordHistoryPageBoundary,
  revealItem,
  selectWindowedTimelineItems,
  shouldShowJumpToLatest,
  slideWindowDown,
  slideWindowUp,
  trimThreadHistoryToBudget,
} from "../assistant_gateway/onboarding_web/assets/chat_transcript_window.mjs";
import { createTranscriptView } from "../assistant_gateway/onboarding_web/assets/chat_transcript_view.mjs";
import { replaceChildrenKeeping } from "../assistant_gateway/onboarding_web/assets/broker_card.mjs";

function makeMessage(seq, extra = {}) {
  return {
    messageId: `m-${seq}`,
    sessionSequence: seq,
    role: seq % 2 === 0 ? "assistant" : "user",
    content: `Message ${seq}`,
    optimistic: false,
    ...extra,
  };
}

function makeTimeline(count, startSeq = 1) {
  return Array.from({ length: count }, (_, idx) => ({
    kind: "message",
    value: makeMessage(startSeq + idx),
  }));
}

function makeThread(id, messageCount, { startSeq = 1, ...extra } = {}) {
  return {
    id,
    sessionKey: `website:web-chat:${id}`,
    messages: Array.from({ length: messageCount }, (_, idx) => makeMessage(startSeq + idx)),
    transientItems: [],
    pendingDeliveries: new Map(),
    pendingReply: false,
    pendingReplyCount: 0,
    historyLoaded: messageCount > 0,
    historyBeforeCursor: "",
    hasMoreHistory: false,
    historyPageBoundaries: [],
    historyRevision: 0,
    historyRequest: null,
    ...extra,
  };
}

test("window constants match approved budgets and module is registered in WEB_CHAT_MODULE_ASSETS", () => {
  assert.equal(TRANSCRIPT_WINDOW_SIZE, 60);
  assert.equal(TRANSCRIPT_WINDOW_CHUNK, 30);
  assert.equal(TRANSCRIPT_SCROLL_EDGE_PX, 240);
  assert.equal(THREAD_MEMORY_MAX_MESSAGES, 150);
  assert.equal(BACKGROUND_HISTORY_LRU_LIMIT, 3);

  const supportPy = readFileSync(
    new URL("../assistant_gateway/interactive_apps/website_support.py", import.meta.url),
    "utf8",
  );
  assert.match(supportPy, /"chat_transcript_window\.mjs"/);
});

test("reconcileTranscriptWindow keeps <= 60 newest items while following latest and slides oldest out on live arrivals", () => {
  const state = createTranscriptWindowState();
  const initial = makeTimeline(120, 1);

  const first = reconcileTranscriptWindow(state, initial, { threadId: "t1", followsLatest: true, scrollToBottom: true });
  assert.equal(first.start, 60);
  assert.equal(first.end, 120);
  assert.equal(first.end - first.start, 60);
  assert.equal(first.hasMoreAbove, true);
  assert.equal(first.hasMoreBelow, false);

  // Two live messages arrive while following latest: oldest two slide past 60.
  const grown = makeTimeline(122, 1);
  const next = reconcileTranscriptWindow(state, grown, { threadId: "t1", followsLatest: true });
  assert.equal(next.start, 62);
  assert.equal(next.end, 122);
  assert.equal(next.end - next.start, 60);
  assert.equal(next.hasMoreBelow, false);
});

test("C13: followsLatest from transcriptView is single source of truth for anchor retention and tail re-follow", () => {
  // (1) 60 items, reader scrolled to top (followsLatest=false, anchor m-1), 1 arrival:
  // m-1 stays mounted and hasMoreBelow becomes true.
  const state1 = createTranscriptWindowState();
  const sixty = makeTimeline(60, 1);
  reconcileTranscriptWindow(state1, sixty, { threadId: "t1", followsLatest: true, scrollToBottom: true });
  const sixtyOne = makeTimeline(61, 1);
  const held = reconcileTranscriptWindow(state1, sixtyOne, {
    threadId: "t1",
    followsLatest: false,
    anchorMessageId: "m-1",
  });
  assert.deepEqual([held.start, held.end], [0, 60]);
  assert.equal(held.hasMoreBelow, true);

  // (2) Slide up twice, slide down to tail, user scrolls to bottom (followsLatest=true),
  // 1 arrival mounts the new item with hasMoreBelow=false.
  const state2 = createTranscriptWindowState();
  const twoHundred = makeTimeline(200, 1);
  reconcileTranscriptWindow(state2, twoHundred, { threadId: "t2", followsLatest: true, scrollToBottom: true });
  slideWindowUp(state2, twoHundred, { anchorMessageId: "m-142" });
  slideWindowUp(state2, twoHundred, { anchorMessageId: "m-112" });
  slideWindowDown(state2, twoHundred, { anchorMessageId: "m-138" });
  const atTail = slideWindowDown(state2, twoHundred, { anchorMessageId: "m-168" });
  assert.equal(atTail.hasMoreBelow, false);

  const twoHundredOne = makeTimeline(201, 1);
  const followed = reconcileTranscriptWindow(state2, twoHundredOne, {
    threadId: "t2",
    followsLatest: true,
  });
  assert.deepEqual([followed.start, followed.end], [141, 201]);
  assert.equal(followed.hasMoreBelow, false);
});

test("slideWindowUp and slideWindowDown move in 30-item chunks while preserving the visible anchor row", () => {
  const state = createTranscriptWindowState();
  const timeline = makeTimeline(200, 1);
  reconcileTranscriptWindow(state, timeline, { threadId: "t1", scrollToBottom: true });
  assert.deepEqual([state.start, state.end], [140, 200]);

  // Scroll up near top (anchor at m-142, index 141): mounts 30 older, unloads 30 newer.
  const up1 = slideWindowUp(state, timeline, { anchorMessageId: "m-142" });
  assert.equal(up1.moved, true);
  assert.deepEqual([up1.start, up1.end], [110, 170]);
  assert.equal(up1.hasMoreAbove, true);
  assert.equal(up1.hasMoreBelow, true);
  assert.ok(up1.start <= 141 && 141 < up1.end, "anchor stays mounted after upward slide");

  // Scroll up again with anchor m-112 (index 111).
  const up2 = slideWindowUp(state, timeline, { anchorMessageId: "m-112" });
  assert.equal(up2.moved, true);
  assert.deepEqual([up2.start, up2.end], [80, 140]);
  assert.ok(up2.start <= 111 && 111 < up2.end);

  // Scroll down near bottom (anchor at m-138, index 137): re-mounts 30 newer, unloads 30 older.
  const down1 = slideWindowDown(state, timeline, { anchorMessageId: "m-138" });
  assert.equal(down1.moved, true);
  assert.deepEqual([down1.start, down1.end], [110, 170]);
  assert.ok(down1.start <= 137 && 137 < down1.end, "anchor stays mounted after downward slide");

  // Scroll down again to reach the tail.
  const down2 = slideWindowDown(state, timeline, { anchorMessageId: "m-168" });
  assert.equal(down2.moved, true);
  assert.deepEqual([down2.start, down2.end], [140, 200]);
  assert.equal(down2.hasMoreBelow, false);

  // Sliding down past tail is a no-op.
  assert.equal(slideWindowDown(state, timeline).moved, false);
});

test("prepend mounts up to 30 newly fetched older items above previous start and keeps anchor mounted", () => {
  const state = createTranscriptWindowState();
  const initial = makeTimeline(60, 51); // seq 51..110
  reconcileTranscriptWindow(state, initial, { threadId: "t1", followsLatest: true, scrollToBottom: true });

  // Server returns older page seq 1..50 -> timeline is now seq 1..110 (length 110).
  const prepended = makeTimeline(110, 1);
  const range = reconcileTranscriptWindow(state, prepended, {
    threadId: "t1",
    followsLatest: false,
    prepend: true,
    anchorMessageId: "m-52", // index 51 in prepended timeline
  });
  assert.equal(range.end - range.start, 60);
  assert.equal(range.start, 20);
  assert.equal(range.end, 80);
  assert.ok(range.start <= 51 && 51 < range.end, "anchor row m-52 stays mounted");
  assert.equal(range.hasMoreAbove, true);
  assert.equal(range.hasMoreBelow, true);
});

test("C07(a): startKey disappearing while scrolled back clamps cleanly instead of jumping", () => {
  const state = createTranscriptWindowState();
  const timeline = [
    ...makeTimeline(50, 1),
    { kind: "transient_item", value: { itemId: "sensitive_command_result:1", sessionSequence: 50 } },
    ...makeTimeline(80, 51),
  ];
  reconcileTranscriptWindow(state, timeline, { threadId: "t1", scrollToBottom: true });
  // Slide so window starts right on the transient item (index 50).
  state.start = 50;
  state.end = 110;
  state.startKey = "transient:sensitive_command_result:1";

  // Dismiss that transient item while reader is looking at m-53 (index 52 -> now index 51).
  const afterDismiss = timeline.filter((item) => item.kind !== "transient_item");
  const range = reconcileTranscriptWindow(state, afterDismiss, {
    threadId: "t1",
    followsLatest: false,
    anchorMessageId: "m-53",
  });
  assert.equal(range.start, 50);
  assert.equal(range.end, 110);
  assert.equal(state.startKey, "msg:m-51");
});

test("C04: revealItem centers the window on an off-window card", () => {
  const state = createTranscriptWindowState();
  const timeline = [
    ...makeTimeline(25, 1),
    { kind: "transient_item", value: { itemId: "account_link:req-9:abc", sessionSequence: 25 } },
    ...makeTimeline(175, 26),
  ];
  reconcileTranscriptWindow(state, timeline, { threadId: "t1", followsLatest: true, scrollToBottom: true });
  assert.equal(state.start, 141);

  const revealed = revealItem(
    state,
    timeline,
    (item) => item.kind === "transient_item" && item.value.itemId.startsWith("account_link:req-9:"),
    { threadId: "t1" },
  );
  assert.equal(revealed.found, true);
  assert.equal(revealed.index, 25);
  assert.equal(revealed.start, 0);
  assert.equal(revealed.end, 60);
  assert.ok(revealed.start <= revealed.index && revealed.index < revealed.end);
});

test("selectWindowedTimelineItems pins active [data-broker-frame] items in chronological order without detaching in replaceChildrenKeeping", () => {
  const timeline = [
    ...makeTimeline(10, 1),
    { kind: "transient_item", value: { itemId: "tool_setup:early", sessionSequence: 10, frameUrl: "https://broker/early" } },
    ...makeTimeline(100, 11),
    { kind: "transient_item", value: { itemId: "tool_setup:late", sessionSequence: 110, frameUrl: "https://broker/late" } },
    ...makeTimeline(20, 111),
  ];
  const activeFrames = new Set(["tool_setup:early", "tool_setup:late"]);
  const isPinned = (item) => item.kind === "transient_item" && activeFrames.has(item.value.itemId);

  const selected = selectWindowedTimelineItems(timeline, { start: 30, end: 90 }, isPinned);
  assert.equal(selected.filter((entry) => !entry.offWindow).length, 60);
  const offWindowEntries = selected.filter((entry) => entry.offWindow);
  assert.deepEqual(
    offWindowEntries.map((entry) => entry.item.value.itemId),
    ["tool_setup:early", "tool_setup:late"],
  );
  // Early pinned frame comes before window; late pinned frame comes after window.
  assert.equal(selected[0].item.value.itemId, "tool_setup:early");
  assert.equal(selected[selected.length - 1].item.value.itemId, "tool_setup:late");

  // Verify replaceChildrenKeeping preserves both frame nodes without detaching when window slides.
  function makeNode(id) {
    return {
      id,
      parentNode: null,
      children: [],
      remove() {
        if (this.parentNode) {
          const idx = this.parentNode.children.indexOf(this);
          if (idx >= 0) this.parentNode.children.splice(idx, 1);
          this.parentNode = null;
        }
      },
      insertBefore(node, ref) {
        if (node.parentNode) node.remove();
        node.parentNode = this;
        const idx = ref ? this.children.indexOf(ref) : -1;
        if (idx >= 0) this.children.splice(idx, 0, node);
        else this.children.push(node);
      },
      replaceChildren(...nodes) {
        this.children.forEach((c) => { c.parentNode = null; });
        this.children = [];
        nodes.forEach((n) => this.insertBefore(n, null));
      },
    };
  }
  const container = makeNode("list");
  const earlyFrameNode = makeNode("tool_setup:early");
  const lateFrameNode = makeNode("tool_setup:late");
  const render = (range) => {
    const entries = selectWindowedTimelineItems(timeline, range, isPinned);
    const nodes = entries.map((entry) => {
      if (entry.item.kind === "transient_item" && entry.item.value.itemId === "tool_setup:early") return earlyFrameNode;
      if (entry.item.kind === "transient_item" && entry.item.value.itemId === "tool_setup:late") return lateFrameNode;
      return makeNode(`row-${entry.index}`);
    });
    const live = new Set(nodes.filter((n) => n.parentNode === container));
    return replaceChildrenKeeping(container, nodes, live);
  };
  assert.equal(render({ start: 70, end: 130 }), true);
  assert.equal(earlyFrameNode.parentNode, container);
  assert.equal(lateFrameNode.parentNode, container);
  // Slide up so lateFrameNode leaves [start, end) while staying pinned -> kept without rebuild.
  assert.equal(render({ start: 30, end: 90 }), true);
  assert.equal(earlyFrameNode.parentNode, container);
  assert.equal(lateFrameNode.parentNode, container);
});

test("shouldShowJumpToLatest activates when newer items are unloaded, scrolled up, or unread reply arrives", () => {
  assert.equal(shouldShowJumpToLatest({ followsLatest: true, hasMoreBelow: false, distanceFromBottom: 0, total: 100 }), false);
  assert.equal(shouldShowJumpToLatest({ followsLatest: false, hasMoreBelow: true, distanceFromBottom: 0, total: 100 }), true);
  assert.equal(shouldShowJumpToLatest({ followsLatest: false, hasMoreBelow: false, distanceFromBottom: JUMP_TO_LATEST_SHOW_PX + 1, total: 100 }), true);
  assert.equal(shouldShowJumpToLatest({ followsLatest: false, hasMoreBelow: false, distanceFromBottom: 100, unreadWhileScrolledBack: true, total: 100 }), true);
  assert.equal(shouldShowJumpToLatest({ followsLatest: false, hasMoreBelow: false, distanceFromBottom: 100, unreadWhileScrolledBack: false, total: 100 }), false);
});

test("Feature 2 + C01 + C02: page-boundary trim restores valid before_cursor, bumps historyRevision, and drops non-pinned old transients", () => {
  const thread = makeThread("t1", 250, { startSeq: 1 });
  // Record 4 server page boundaries (pages 201..250, 151..200, 101..150, 51..100).
  recordHistoryPageBoundary(thread, thread.messages.slice(200, 250), "cursor-before-201", true);
  recordHistoryPageBoundary(thread, thread.messages.slice(150, 200), "cursor-before-151", true);
  recordHistoryPageBoundary(thread, thread.messages.slice(100, 150), "cursor-before-101", true);
  recordHistoryPageBoundary(thread, thread.messages.slice(50, 100), "cursor-before-51", true);
  // User reached the very beginning (seq 1..50 had has_more=false).
  thread.historyBeforeCursor = "";
  thread.hasMoreHistory = false;
  thread.historyRequest = { authGeneration: 1, revision: 0 };
  thread.transientItems = [
    { itemId: "sensitive_command_result:old", kind: "sensitive_command_result", sessionSequence: 40 },
    { itemId: "tool_setup:open-old", kind: "tool_setup", sessionSequence: 45, frameUrl: "https://broker/old" },
    { itemId: "sensitive_command_result:recent", kind: "sensitive_command_result", sessionSequence: 210 },
  ];

  const result = trimThreadHistoryToBudget(thread, {
    openBrokerItemIds: new Set(["tool_setup:open-old"]),
  });
  assert.equal(result.trimmed, true);
  assert.equal(result.droppedCount, 100);
  assert.equal(result.needsTailRehydrate, false);
  assert.equal(thread.messages.length, 150);
  assert.equal(thread.messages[0].sessionSequence, 101);
  assert.equal(thread.messages[149].sessionSequence, 250);
  assert.equal(thread.historyBeforeCursor, "cursor-before-101");
  assert.equal(thread.hasMoreHistory, true);
  // C01: trim increments historyRevision and clears historyRequest so in-flight older fetch is discarded.
  assert.equal(thread.historyRevision, 1);
  assert.equal(thread.historyRequest, null);
  // C02: non-pinned old transient dropped; open broker frame and in-range transient kept.
  assert.deepEqual(
    thread.transientItems.map((item) => item.itemId),
    ["tool_setup:open-old", "sensitive_command_result:recent"],
  );
});

test("C02: trim signals needsTailRehydrate without inventing a cursor when >150 live messages have no internal boundary", () => {
  const thread = makeThread("live-long", 170, { startSeq: 1 });
  // Only a single page boundary at seq 1 (or none at all).
  const result = trimThreadHistoryToBudget(thread);
  assert.equal(result.trimmed, false);
  assert.equal(result.needsTailRehydrate, true);
  assert.equal(thread.messages.length, 170, "never drops messages without a real server cursor");
  assert.equal(thread.historyBeforeCursor, "");
});

test("Feature 2: 3-thread LRU evicts idle background threads while protecting active, pending, optimistic, and broker-frame threads", () => {
  const lru = createHydratedThreadLru({ limit: 3 });
  const t1 = makeThread("t1", 50);
  const t2 = makeThread("t2", 50, { pendingDeliveries: new Map([["req-1", {}]]) });
  const t3 = makeThread("t3", 50, { pendingReply: true });
  const t4 = makeThread("t4", 50);
  t4.messages.push(makeMessage(51, { optimistic: true, messageId: "opt-1" }));
  const t5 = makeThread("t5", 50, {
    transientItems: [{ itemId: "tool_setup:live", kind: "tool_setup", sessionSequence: 50, frameUrl: "https://broker/live" }],
  });
  const t6 = makeThread("t6", 50);
  const t7 = makeThread("t7", 50);
  const t8 = makeThread("t8", 50);
  const active = makeThread("active", 50);

  const threads = [t1, t2, t3, t4, t5, t6, t7, t8, active];
  threads.forEach((t) => lru.touch(t.id));

  assert.equal(canEvictThreadHistory(active, { activeThreadId: "active" }), false);
  assert.equal(canEvictThreadHistory(t2, { activeThreadId: "active" }), false);
  assert.equal(canEvictThreadHistory(t3, { activeThreadId: "active" }), false);
  assert.equal(canEvictThreadHistory(t4, { activeThreadId: "active" }), false);
  assert.equal(canEvictThreadHistory(t5, { activeThreadId: "active" }), false);
  assert.equal(canEvictThreadHistory(t1, { activeThreadId: "active" }), true);

  const evicted = lru.evict({ threads, activeThreadId: "active" });
  // C14: only threads older than the 3 MRU inactive threads (t6, t7, t8) are
  // candidates; t2-t5 are protected, so only t1 is evicted while t6-t8 stay hydrated.
  assert.deepEqual(evicted, ["t1"]);
  assert.deepEqual(t1.messages, []);
  assert.equal(t1.historyLoaded, false);
  assert.equal(t1.historyBeforeCursor, "");
  assert.equal(t1.hasMoreHistory, false);
  assert.equal(t1.historyRevision, 1);
  for (const kept of [t2, t3, t4, t5, t6, t7, t8, active]) {
    assert.equal(kept.historyLoaded, true);
    assert.ok(kept.messages.length >= 50);
  }

  // Once a protected older thread becomes idle, the next evict pass removes it without touching t6-t8.
  t3.pendingReply = false;
  assert.deepEqual(lru.evict({ threads, activeThreadId: "active" }), ["t3"]);
  assert.equal(t3.historyLoaded, false);
  assert.equal(t3.messages.length, 0);
  for (const mru of [t6, t7, t8]) {
    assert.equal(mru.historyLoaded, true);
  }

  // Direct eviction helper resets all history state cleanly.
  assert.equal(evictThreadHistory(t6), true);
  assert.equal(t6.historyLoaded, false);
  assert.equal(t6.messages.length, 0);
});

test("chat_transcript_view keeps followsLatest=false while hasMoreBelow is true", () => {
  const list = {
    scrollTop: 950,
    scrollHeight: 1000,
    clientHeight: 50,
    children: [],
    getBoundingClientRect: () => ({ top: 0, bottom: 50 }),
    querySelectorAll: () => [],
  };
  const lifecycle = { signal: new AbortController().signal };
  const view = createTranscriptView({ list, lifecycle, browser: {} });

  const vp = view.capture();
  view.restore(vp, { threadId: "t1", scrollToBottom: false, hasMoreBelow: true });
  assert.equal(view.hasMoreBelow, true);
  assert.equal(view.followsLatest, false, "cannot follow latest while newer items are unloaded below");

  // Scrolling down reports positive lastScrollDelta and still keeps followsLatest=false.
  list.scrollTop = 955;
  const movingUp = view.noteScroll();
  assert.equal(movingUp, false);
  assert.equal(view.lastScrollDelta, 5);
  assert.equal(view.followsLatest, false);

  // Once hasMoreBelow clears and scrollToBottom is requested, followsLatest becomes true.
  view.restore(view.capture(), { threadId: "t1", scrollToBottom: true, hasMoreBelow: false });
  assert.equal(view.hasMoreBelow, false);
  assert.equal(view.followsLatest, true);
});
