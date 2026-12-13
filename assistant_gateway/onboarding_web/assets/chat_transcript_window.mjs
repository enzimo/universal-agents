/**
 * Dynamic transcript DOM windowing and bounded in-memory history cache for Web Chat.
 *
 * Keeps #message-list bounded to at most 60 mounted timeline items (sliding in
 * 30-item chunks as the person scrolls), preserves active [data-broker-frame]
 * cards in exact chronological order so secure forms never detach or reload,
 * tracks server-returned before_cursor page boundaries to trim active threads
 * back to <= 150 messages without inventing cursors, and maintains a 3-thread
 * LRU cache for inactive hydrated background threads.
 */

export const TRANSCRIPT_WINDOW_SIZE = 60;
export const TRANSCRIPT_WINDOW_CHUNK = 30;
export const TRANSCRIPT_SCROLL_EDGE_PX = 240;
export const JUMP_TO_LATEST_SHOW_PX = 240;
export const THREAD_MEMORY_MAX_MESSAGES = 150;
export const BACKGROUND_HISTORY_LRU_LIMIT = 3;

export function messageSessionSequence(message) {
  if (!message || message.optimistic) {
    return 0;
  }
  const raw = message.sessionSequence !== undefined
    ? message.sessionSequence
    : message.session_sequence;
  const normalized = Number(raw || 0);
  return Number.isInteger(normalized) && normalized > 0 ? normalized : 0;
}

export function timelineItemKey(item) {
  if (!item || typeof item !== "object") {
    return "";
  }
  const value = item.value || {};
  if (item.kind === "transient_item") {
    const id = String(value.itemId || value.item_id || "").trim();
    return id ? `transient:${id}` : "";
  }
  const id = String(value.messageId || value.message_id || value.clientRequestId || "").trim();
  return id ? `msg:${id}` : "";
}

function findTimelineIndexByKey(timeline, key) {
  if (!key || !Array.isArray(timeline)) {
    return -1;
  }
  for (let index = 0; index < timeline.length; index += 1) {
    if (timelineItemKey(timeline[index]) === key) {
      return index;
    }
  }
  return -1;
}

function findAnchorIndex(timeline, anchorMessageId) {
  const target = String(anchorMessageId || "").trim();
  if (!target || !Array.isArray(timeline)) {
    return -1;
  }
  for (let index = 0; index < timeline.length; index += 1) {
    const item = timeline[index];
    if (item && item.kind === "message" && String(item.value && item.value.messageId || "") === target) {
      return index;
    }
  }
  return -1;
}

function clampRangeIncludingAnchor(start, end, total, windowSize, anchorIndex) {
  let nextStart = Math.max(0, Math.min(start, total));
  let nextEnd = Math.max(nextStart, Math.min(end, total));
  if (nextEnd - nextStart > windowSize) {
    nextEnd = nextStart + windowSize;
  }
  if (anchorIndex >= 0 && anchorIndex < total) {
    if (anchorIndex >= nextEnd) {
      nextEnd = anchorIndex + 1;
      nextStart = Math.max(0, nextEnd - windowSize);
    } else if (anchorIndex < nextStart) {
      nextStart = anchorIndex;
      nextEnd = Math.min(total, nextStart + windowSize);
    }
  }
  return { start: nextStart, end: nextEnd };
}

function writeWindowState(state, timeline, threadId, start, end) {
  const total = timeline.length;
  state.threadId = String(threadId || "");
  state.start = start;
  state.end = end;
  state.startKey = total > 0 && start < total ? timelineItemKey(timeline[start]) : "";
  state.endKey = total > 0 && end > 0 && end <= total ? timelineItemKey(timeline[end - 1]) : "";
  return {
    start,
    end,
    total,
    hasMoreAbove: start > 0,
    hasMoreBelow: end < total,
  };
}

export function createTranscriptWindowState() {
  return {
    threadId: "",
    start: 0,
    end: 0,
    unreadWhileScrolledBack: false,
    startKey: "",
    endKey: "",
  };
}

export function reconcileTranscriptWindow(
  state,
  timeline,
  {
    threadId = "",
    followsLatest = true,
    scrollToBottom = false,
    prepend = false,
    anchorMessageId = "",
    windowSize = TRANSCRIPT_WINDOW_SIZE,
    chunkSize = TRANSCRIPT_WINDOW_CHUNK,
  } = {},
) {
  const list = Array.isArray(timeline) ? timeline : [];
  const total = list.length;
  const resolvedThreadId = String(threadId || "");
  if (total === 0) {
    state.unreadWhileScrolledBack = false;
    return writeWindowState(state, list, resolvedThreadId, 0, 0);
  }

  const threadChanged = state.threadId !== resolvedThreadId;
  // Single source of truth for following latest comes from chat_transcript_view (C13).
  if (scrollToBottom || threadChanged || (followsLatest && !prepend)) {
    state.unreadWhileScrolledBack = false;
    const end = total;
    const start = Math.max(0, end - windowSize);
    return writeWindowState(state, list, resolvedThreadId, start, end);
  }

  const anchorIndex = findAnchorIndex(list, anchorMessageId);
  const prevStartIndex = findTimelineIndexByKey(list, state.startKey);

  if (prepend) {
    const baseIndex = prevStartIndex >= 0
      ? prevStartIndex
      : (anchorIndex >= 0 ? anchorIndex : Math.min(state.start, total));
    const rawStart = Math.max(0, baseIndex - chunkSize);
    const rawEnd = Math.min(total, rawStart + windowSize);
    const clamped = clampRangeIncludingAnchor(rawStart, rawEnd, total, windowSize, anchorIndex);
    return writeWindowState(state, list, resolvedThreadId, clamped.start, clamped.end);
  }

  // Scrolled back: keep the reader's slice steady. If startKey disappeared (for
  // example a dismissed transient card or an optimistic row replaced by its
  // durable copy, C07a), clamp cleanly around the previous numeric start or
  // visible anchor instead of jumping to either end.
  let start;
  if (prevStartIndex >= 0) {
    start = prevStartIndex;
  } else {
    const maxStart = Math.max(0, total - Math.min(total, windowSize));
    start = Math.max(0, Math.min(state.start, maxStart));
  }
  const desiredLength = Math.min(total, windowSize);
  let end = Math.min(total, start + desiredLength);
  if (end - start < desiredLength) {
    start = Math.max(0, end - desiredLength);
  }
  const clamped = clampRangeIncludingAnchor(start, end, total, windowSize, anchorIndex);
  return writeWindowState(state, list, resolvedThreadId, clamped.start, clamped.end);
}

export function slideWindowUp(
  state,
  timeline,
  {
    anchorMessageId = "",
    windowSize = TRANSCRIPT_WINDOW_SIZE,
    chunkSize = TRANSCRIPT_WINDOW_CHUNK,
  } = {},
) {
  const list = Array.isArray(timeline) ? timeline : [];
  const total = list.length;
  if (!total || state.start <= 0) {
    return {
      moved: false,
      start: state.start,
      end: Math.min(state.end, total),
      total,
      hasMoreAbove: state.start > 0,
      hasMoreBelow: state.end < total,
    };
  }
  const anchorIndex = findAnchorIndex(list, anchorMessageId);
  const rawStart = Math.max(0, state.start - chunkSize);
  const rawEnd = Math.min(total, rawStart + windowSize);
  const clamped = clampRangeIncludingAnchor(rawStart, rawEnd, total, windowSize, anchorIndex);
  if (clamped.start === state.start && clamped.end === state.end) {
    return {
      moved: false,
      start: state.start,
      end: state.end,
      total,
      hasMoreAbove: state.start > 0,
      hasMoreBelow: state.end < total,
    };
  }
  const next = writeWindowState(state, list, state.threadId, clamped.start, clamped.end);
  return { moved: true, ...next };
}

export function slideWindowDown(
  state,
  timeline,
  {
    anchorMessageId = "",
    windowSize = TRANSCRIPT_WINDOW_SIZE,
    chunkSize = TRANSCRIPT_WINDOW_CHUNK,
  } = {},
) {
  const list = Array.isArray(timeline) ? timeline : [];
  const total = list.length;
  if (!total || state.end >= total) {
    return {
      moved: false,
      start: state.start,
      end: Math.min(state.end, total),
      total,
      hasMoreAbove: state.start > 0,
      hasMoreBelow: state.end < total,
    };
  }
  const anchorIndex = findAnchorIndex(list, anchorMessageId);
  const rawEnd = Math.min(total, state.end + chunkSize);
  const rawStart = Math.max(0, rawEnd - windowSize);
  const clamped = clampRangeIncludingAnchor(rawStart, rawEnd, total, windowSize, anchorIndex);
  if (clamped.start === state.start && clamped.end === state.end) {
    return {
      moved: false,
      start: state.start,
      end: state.end,
      total,
      hasMoreAbove: state.start > 0,
      hasMoreBelow: state.end < total,
    };
  }
  const next = writeWindowState(state, list, state.threadId, clamped.start, clamped.end);
  return { moved: true, ...next };
}

/**
 * Center the mounted window on an item matched by key, id, or predicate so
 * navigation actions such as Inbox "Show in the conversation" can scroll to
 * cards outside the current window (C04).
 */
export function revealItem(
  state,
  timeline,
  matcher,
  { threadId, windowSize = TRANSCRIPT_WINDOW_SIZE } = {},
) {
  const list = Array.isArray(timeline) ? timeline : [];
  const total = list.length;
  const resolvedThreadId = threadId !== undefined ? String(threadId || "") : state.threadId;
  const matches = typeof matcher === "function"
    ? matcher
    : (item) => {
        const needle = String(matcher || "");
        if (!needle || !item) return false;
        const value = item.value || {};
        return timelineItemKey(item) === needle
          || String(value.itemId || "") === needle
          || String(value.messageId || "") === needle;
      };
  const index = list.findIndex((item, idx) => matches(item, idx));
  if (index < 0) {
    return {
      found: false,
      index: -1,
      start: state.start,
      end: Math.min(state.end, total),
      total,
      hasMoreAbove: state.start > 0,
      hasMoreBelow: state.end < total,
    };
  }
  const half = Math.floor(windowSize / 2);
  const maxStart = Math.max(0, total - Math.min(total, windowSize));
  const start = Math.max(0, Math.min(maxStart, index - half));
  const end = Math.min(total, start + windowSize);
  const next = writeWindowState(state, list, resolvedThreadId, start, end);
  return { found: true, index, ...next };
}

/**
 * Select the mounted timeline entries for [range.start, range.end) plus any
 * out-of-window pinned items (such as live [data-broker-frame] cards) in their
 * exact chronological order so replaceChildrenKeeping never detaches or
 * reorders an active iframe.
 */
export function selectWindowedTimelineItems(timeline, range, isPinnedItem = () => false) {
  const list = Array.isArray(timeline) ? timeline : [];
  const start = Math.max(0, Number(range && range.start || 0));
  const end = Math.max(start, Math.min(list.length, Number(range && range.end || 0)));
  const selected = [];
  for (let index = 0; index < list.length; index += 1) {
    const item = list[index];
    if (index >= start && index < end) {
      selected.push({ item, index, offWindow: false });
    } else if (isPinnedItem(item, index)) {
      selected.push({ item, index, offWindow: true });
    }
  }
  return selected;
}

export function shouldShowJumpToLatest({
  followsLatest = true,
  hasMoreBelow = false,
  distanceFromBottom = 0,
  unreadWhileScrolledBack = false,
  total = 0,
} = {}) {
  if (!total) {
    return false;
  }
  if (hasMoreBelow) {
    return true;
  }
  if (followsLatest) {
    return false;
  }
  return Boolean(unreadWhileScrolledBack || Number(distanceFromBottom || 0) > JUMP_TO_LATEST_SHOW_PX);
}

/**
 * Record one server-returned before_cursor page boundary keyed by the oldest
 * durable message's sessionSequence in that page.
 */
export function recordHistoryPageBoundary(thread, pageMessages, beforeCursor, hasMore) {
  if (!thread || !hasMore) {
    return false;
  }
  const cursor = String(beforeCursor || "").trim();
  if (!cursor) {
    return false;
  }
  let oldestSeq = 0;
  (Array.isArray(pageMessages) ? pageMessages : []).forEach((message) => {
    const seq = messageSessionSequence(message);
    if (seq > 0 && (oldestSeq === 0 || seq < oldestSeq)) {
      oldestSeq = seq;
    }
  });
  if (!oldestSeq) {
    return false;
  }
  const existing = Array.isArray(thread.historyPageBoundaries)
    ? thread.historyPageBoundaries.filter((entry) => entry && entry.oldestSessionSequence !== oldestSeq)
    : [];
  existing.push({ oldestSessionSequence: oldestSeq, beforeCursor: cursor, hasMore: true });
  existing.sort((left, right) => left.oldestSessionSequence - right.oldestSessionSequence);
  thread.historyPageBoundaries = existing;
  return true;
}

function isPinnedTransientItem(item, thread, openBrokerItemIds, isTerminalBrokerCard) {
  if (!item || !item.itemId) {
    return false;
  }
  if (openBrokerItemIds && openBrokerItemIds.has(item.itemId)) {
    return true;
  }
  if (item.frameUrl) {
    const terminal = typeof isTerminalBrokerCard === "function"
      ? isTerminalBrokerCard(thread, item)
      : false;
    return !terminal;
  }
  return false;
}

/**
 * Trim an over-budget thread back to a recorded server page boundary with
 * historyBeforeCursor and hasMoreHistory=true restored cleanly (never
 * fabricating a cursor). Increments historyRevision and clears historyRequest
 * whenever messages are dropped so stale in-flight older-page fetches cannot
 * reopen a gap (C01). Signals needsTailRehydrate=true when no recorded
 * boundary keeps the thread <= maxMessages (C02).
 */
export function trimThreadHistoryToBudget(
  thread,
  {
    maxMessages = THREAD_MEMORY_MAX_MESSAGES,
    openBrokerItemIds = new Set(),
    isTerminalBrokerCard = null,
  } = {},
) {
  if (!thread || !Array.isArray(thread.messages) || thread.messages.length <= maxMessages) {
    return { trimmed: false, droppedCount: 0, needsTailRehydrate: false, boundary: null };
  }
  const optimisticCount = thread.messages.filter((message) => Boolean(message && message.optimistic)).length;
  const durableSequences = thread.messages
    .map(messageSessionSequence)
    .filter((seq) => seq > 0)
    .sort((left, right) => left - right);
  const oldestLoadedSeq = durableSequences.length ? durableSequences[0] : 0;

  const boundaries = (Array.isArray(thread.historyPageBoundaries) ? thread.historyPageBoundaries : [])
    .filter((entry) => entry && entry.beforeCursor && entry.oldestSessionSequence > oldestLoadedSeq)
    .sort((left, right) => left.oldestSessionSequence - right.oldestSessionSequence);

  let chosen = null;
  for (const candidate of boundaries) {
    const keptDurable = durableSequences.filter((seq) => seq >= candidate.oldestSessionSequence).length;
    if (keptDurable + optimisticCount <= maxMessages) {
      chosen = candidate;
      break;
    }
  }
  // If even the newest recorded boundary still leaves > maxMessages (for example
  // >150 live SSE messages arrived after the newest loaded page), trim as far
  // as that newest valid boundary and signal a tail rehydrate for a fresh cursor (C02).
  if (!chosen && boundaries.length > 0) {
    chosen = boundaries[boundaries.length - 1];
  }
  if (!chosen) {
    return { trimmed: false, droppedCount: 0, needsTailRehydrate: true, boundary: null };
  }

  const beforeCount = thread.messages.length;
  thread.messages = thread.messages.filter(
    (message) => Boolean(message && message.optimistic) || messageSessionSequence(message) >= chosen.oldestSessionSequence,
  );
  const droppedCount = beforeCount - thread.messages.length;
  if (droppedCount <= 0) {
    return {
      trimmed: false,
      droppedCount: 0,
      needsTailRehydrate: thread.messages.length > maxMessages,
      boundary: null,
    };
  }

  // Drop non-pinned transient items strictly below the kept page boundary while
  // keeping active broker frames intact (C02).
  if (Array.isArray(thread.transientItems) && thread.transientItems.length > 0) {
    thread.transientItems = thread.transientItems.filter((item) => {
      if (isPinnedTransientItem(item, thread, openBrokerItemIds, isTerminalBrokerCard)) {
        return true;
      }
      return Number(item && item.sessionSequence || 0) >= chosen.oldestSessionSequence;
    });
  }

  thread.historyPageBoundaries = (thread.historyPageBoundaries || []).filter(
    (entry) => entry && entry.oldestSessionSequence >= chosen.oldestSessionSequence,
  );
  thread.historyBeforeCursor = chosen.beforeCursor;
  thread.hasMoreHistory = true;
  // Invalidate any in-flight older-page fetch started before the trim (C01).
  thread.historyRevision = (thread.historyRevision || 0) + 1;
  thread.historyRequest = null;

  return {
    trimmed: true,
    droppedCount,
    needsTailRehydrate: thread.messages.length > maxMessages,
    boundary: chosen,
  };
}

export function hasActiveBrokerFrames(thread, { openBrokerItemIds = new Set(), isTerminalBrokerCard = null } = {}) {
  if (!thread || !Array.isArray(thread.transientItems)) {
    return false;
  }
  return thread.transientItems.some((item) => isPinnedTransientItem(item, thread, openBrokerItemIds, isTerminalBrokerCard));
}

export function canEvictThreadHistory(
  thread,
  {
    activeThreadId = "",
    openBrokerItemIds = new Set(),
    isTerminalBrokerCard = null,
  } = {},
) {
  if (!thread || thread.id === activeThreadId) {
    return false;
  }
  const hasLoadedHistory = Boolean(thread.historyLoaded)
    || (Array.isArray(thread.messages) && thread.messages.length > 0);
  if (!hasLoadedHistory) {
    return false;
  }
  if (thread.pendingDeliveries && thread.pendingDeliveries.size > 0) {
    return false;
  }
  if (Array.isArray(thread.messages) && thread.messages.some((message) => Boolean(message && message.optimistic))) {
    return false;
  }
  if (Boolean(thread.pendingReply) || Number(thread.pendingReplyCount || 0) > 0) {
    return false;
  }
  if (hasActiveBrokerFrames(thread, { openBrokerItemIds, isTerminalBrokerCard })) {
    return false;
  }
  return true;
}

export function evictThreadHistory(thread) {
  if (!thread) {
    return false;
  }
  thread.messages = [];
  thread.historyLoaded = false;
  thread.historyBeforeCursor = "";
  thread.hasMoreHistory = false;
  thread.historyPageBoundaries = [];
  thread.historyRequest = null;
  thread.historyRevision = (thread.historyRevision || 0) + 1;
  return true;
}

/**
 * 3-thread LRU cache for inactive hydrated background thread histories.
 * Active thread is exempt; older idle background threads with no pending
 * deliveries, optimistic messages, pending replies, or active broker frames
 * are evicted cleanly.
 */
export function createHydratedThreadLru({ limit = BACKGROUND_HISTORY_LRU_LIMIT } = {}) {
  const maxInactive = Math.max(0, Math.floor(Number(limit) || 0));
  let order = [];

  function touch(threadId) {
    const id = String(threadId || "");
    if (!id) return;
    order = order.filter((entry) => entry !== id);
    order.push(id);
  }

  function remove(threadId) {
    const id = String(threadId || "");
    if (!id) return;
    order = order.filter((entry) => entry !== id);
  }

  function clear() {
    order = [];
  }

  function evict({
    threads = [],
    activeThreadId = "",
    openBrokerItemIds = new Set(),
    isTerminalBrokerCard = null,
  } = {}) {
    const byId = new Map();
    threads.forEach((thread) => {
      if (thread && thread.id) {
        byId.set(thread.id, thread);
      }
    });
    // Prune vanished threads and include any hydrated thread not yet tracked.
    order = order.filter((id) => byId.has(id));
    const tracked = new Set(order);
    threads.forEach((thread) => {
      if (!thread || !thread.id || tracked.has(thread.id)) {
        return;
      }
      if (thread.historyLoaded || (Array.isArray(thread.messages) && thread.messages.length > 0)) {
        order.unshift(thread.id);
        tracked.add(thread.id);
      }
    });

    const inactiveHydrated = order
      .map((id) => byId.get(id))
      .filter((thread) => thread
        && thread.id !== activeThreadId
        && (thread.historyLoaded || (Array.isArray(thread.messages) && thread.messages.length > 0)));

    // Evict only idle threads older than the 3 most recently used inactive
    // hydrated threads; protected older threads stay above the limit until idle
    // without evicting the 3 most recent inactive threads (C14).
    const cutoff = Math.max(0, inactiveHydrated.length - maxInactive);
    if (cutoff <= 0) {
      return [];
    }

    const evictedIds = [];
    for (const candidate of inactiveHydrated.slice(0, cutoff)) {
      if (!canEvictThreadHistory(candidate, { activeThreadId, openBrokerItemIds, isTerminalBrokerCard })) {
        continue;
      }
      evictThreadHistory(candidate);
      remove(candidate.id);
      evictedIds.push(candidate.id);
    }
    return evictedIds;
  }

  return {
    touch,
    remove,
    clear,
    evict,
    ids: () => order.slice(),
  };
}
