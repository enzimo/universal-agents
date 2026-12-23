// Web Chat composer thread references: drag-and-drop payload parsing,
// keyboard-accessible @thread picker filtering/trigger helpers, removable chip
// state (capped at 5, deduplicated, excluding current conversation), and
// request payload serialization (JSON + multipart FormData).

export const MAX_THREAD_REFERENCES = 5;
export const THREAD_REF_DRAG_MIME = "application/x-ua-thread-ref";
export const DEFAULT_COMPOSER_PLACEHOLDER =
  "Type your message here... (drag a chat or type @ to reference a thread)";

const SHORT_MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

function cleanString(value) {
  return String(value || "").replace(/\s+/g, " ").trim();
}

function normalizeActivityTimestamp(value) {
  if (value == null || value === "") return 0;
  if (typeof value === "number") return Number.isFinite(value) && value > 0 ? value : 0;
  const parsed = Date.parse(String(value));
  return Number.isFinite(parsed) && parsed > 0 ? parsed : 0;
}

export function formatThreadReferenceDate(timestamp, now = Date.now()) {
  const ts = normalizeActivityTimestamp(timestamp);
  if (!ts) return "";
  const nowMs = Number.isFinite(Number(now)) ? Number(now) : Date.now();
  const deltaSeconds = Math.max(0, Math.floor((nowMs - ts) / 1000));
  if (deltaSeconds < 60) return "now";
  if (deltaSeconds < 3600) return `${Math.floor(deltaSeconds / 60)}m`;
  if (deltaSeconds < 86400) return `${Math.floor(deltaSeconds / 3600)}h`;
  const date = new Date(ts);
  const nowDate = new Date(nowMs);
  const monthDay = `${SHORT_MONTHS[date.getUTCMonth()]} ${date.getUTCDate()}`;
  return date.getUTCFullYear() === nowDate.getUTCFullYear()
    ? monthDay
    : `${monthDay}, ${date.getUTCFullYear()}`;
}

export function serializeThreadDragPayload(thread) {
  if (!thread || typeof thread !== "object") return "";
  const conversationId = cleanString(thread.conversationId || thread.conversation_id);
  if (!conversationId) return "";
  return JSON.stringify({
    conversationId,
    sessionKey: cleanString(thread.sessionKey || thread.session_key),
    title: cleanString(thread.titleFull || thread.title) || "Chat",
    lastActivityAt: normalizeActivityTimestamp(thread.lastActivityAt || thread.updatedAt),
  });
}

export function isThreadDragEvent(dataTransfer) {
  if (!dataTransfer || !dataTransfer.types) return false;
  try {
    return Array.from(dataTransfer.types).includes(THREAD_REF_DRAG_MIME);
  } catch {
    return false;
  }
}

export function parseThreadDragPayload(dataTransfer) {
  if (!dataTransfer || typeof dataTransfer.getData !== "function") return null;
  let raw = "";
  try {
    raw = dataTransfer.getData(THREAD_REF_DRAG_MIME) || "";
  } catch {
    return null;
  }
  if (!raw) return null;
  try {
    const parsed = JSON.parse(raw);
    if (!parsed || typeof parsed !== "object") return null;
    const conversationId = cleanString(parsed.conversationId || parsed.conversation_id);
    if (!conversationId) return null;
    return {
      conversationId,
      sessionKey: cleanString(parsed.sessionKey || parsed.session_key),
      title: cleanString(parsed.title) || "Chat",
      lastActivityAt: normalizeActivityTimestamp(parsed.lastActivityAt || parsed.updatedAt),
    };
  } catch {
    return null;
  }
}

export function createThreadReferenceState({ maxReferences = MAX_THREAD_REFERENCES } = {}) {
  const cap = Math.max(1, Number(maxReferences) || MAX_THREAD_REFERENCES);
  let entries = [];

  function snapshot() {
    return entries.map((item) => ({ ...item }));
  }

  function add(ref, { activeConversationId = "" } = {}) {
    const conversationId = cleanString(ref && (ref.conversationId || ref.conversation_id));
    if (!conversationId) {
      return { added: false, reason: "invalid", message: "That conversation cannot be referenced yet.", items: snapshot() };
    }
    const activeId = cleanString(activeConversationId);
    if (activeId && conversationId === activeId) {
      return {
        added: false,
        reason: "self",
        message: "You are already in this conversation.",
        items: snapshot(),
      };
    }
    if (entries.some((item) => item.conversationId === conversationId)) {
      return {
        added: false,
        reason: "duplicate",
        message: "That conversation is already attached.",
        items: snapshot(),
      };
    }
    if (entries.length >= cap) {
      return {
        added: false,
        reason: "cap",
        message: `You can attach up to ${cap} referenced conversations per message.`,
        items: snapshot(),
      };
    }
    entries.push({
      conversationId,
      sessionKey: cleanString(ref.sessionKey || ref.session_key),
      title: cleanString(ref.titleFull || ref.title) || "Chat",
      lastActivityAt: normalizeActivityTimestamp(ref.lastActivityAt || ref.activityAt || ref.updatedAt),
    });
    return { added: true, reason: "", message: "", items: snapshot() };
  }

  function remove(conversationId) {
    const target = cleanString(conversationId);
    const before = entries.length;
    entries = entries.filter((item) => item.conversationId !== target);
    return entries.length !== before;
  }

  function pruneSelf(activeConversationId) {
    const activeId = cleanString(activeConversationId);
    if (!activeId) return false;
    return remove(activeId);
  }

  function clear() {
    const had = entries.length > 0;
    entries = [];
    return had;
  }

  function takeForSend() {
    const taken = snapshot();
    entries = [];
    return taken;
  }

  function restore(refs, { activeConversationId = "" } = {}) {
    if (!Array.isArray(refs) || !refs.length) return snapshot();
    const activeId = cleanString(activeConversationId);
    const merged = [];
    const seen = new Set();
    const appendIfValid = (item) => {
      const cid = cleanString(item && (item.conversationId || item.conversation_id));
      if (!cid || seen.has(cid) || (activeId && cid === activeId) || merged.length >= cap) return;
      seen.add(cid);
      merged.push({
        conversationId: cid,
        sessionKey: cleanString(item.sessionKey || item.session_key),
        title: cleanString(item.titleFull || item.title) || "Chat",
        lastActivityAt: normalizeActivityTimestamp(item.lastActivityAt || item.activityAt || item.updatedAt),
      });
    };
    refs.forEach(appendIfValid);
    entries.forEach(appendIfValid);
    entries = merged;
    return snapshot();
  }

  return {
    add,
    remove,
    pruneSelf,
    clear,
    takeForSend,
    restore,
    items: snapshot,
    ids: () => entries.map((item) => item.conversationId),
    count: () => entries.length,
  };
}

export function filterPickerThreads(
  threads,
  { query = "", activeConversationId = "", attachedIds = [], limit = 8 } = {},
) {
  const list = Array.isArray(threads) ? threads : [];
  const activeId = cleanString(activeConversationId);
  const excluded = new Set(Array.isArray(attachedIds) ? attachedIds.map(cleanString) : []);
  const needle = cleanString(query).toLowerCase();
  const maxItems = Math.max(1, Number(limit) || 8);

  const candidates = [];
  for (const thread of list) {
    if (!thread || typeof thread !== "object") continue;
    const cid = cleanString(thread.conversationId || thread.conversation_id);
    if (!cid || cid === activeId || excluded.has(cid)) continue;
    const title = cleanString(thread.titleFull || thread.title) || "Chat";
    const haystack = `${title} ${cid}`.toLowerCase();
    if (needle && !haystack.includes(needle)) continue;
    let sectionBadge = "";
    if (thread.savedKnowledgePage) sectionBadge = "Archived";
    else if (thread.listState === "snoozed") sectionBadge = "Snoozed";
    else if (thread.listState === "dismissed") sectionBadge = "Dismissed";
    else if (thread.needsYou) sectionBadge = "Needs you";
    else if (thread.pinned) sectionBadge = "Pinned";
    const lastActivityAt = normalizeActivityTimestamp(thread.lastActivityAt || thread.updatedAt);
    candidates.push({
      conversationId: cid,
      sessionKey: cleanString(thread.sessionKey || thread.session_key),
      title,
      sectionBadge,
      lastActivityAt,
      activityAt: lastActivityAt,
    });
  }
  candidates.sort((left, right) => right.activityAt - left.activityAt);
  return candidates.slice(0, maxItems);
}

// Detect an active `@query` mention right before the cursor (at start of text
// or preceded by whitespace, never mid-word like an email address).
export function findAtThreadTrigger(text, cursorPos) {
  const source = String(text || "");
  const pos = Number.isInteger(cursorPos) ? Math.max(0, Math.min(cursorPos, source.length)) : source.length;
  const before = source.slice(0, pos);
  const match = before.match(/(^|[\s(])@([^\s@]{0,64})$/);
  if (!match) return null;
  const prefixLen = match[1].length;
  const start = pos - match[0].length + prefixLen;
  const rawQuery = match[2];
  // Support `@thread` prefix naturally: `@thread` or `@thread:foo` searches `foo` (or all threads).
  let query = rawQuery;
  if (/^thread(?::(.*))?$/i.test(rawQuery)) {
    const sub = rawQuery.match(/^thread(?::(.*))?$/i);
    query = sub && sub[1] ? sub[1] : "";
  }
  return { start, end: pos, rawQuery, query };
}

export function removeAtThreadTrigger(text, trigger) {
  if (!trigger || typeof trigger.start !== "number" || typeof trigger.end !== "number") {
    return { text: String(text || ""), cursorPos: String(text || "").length };
  }
  const source = String(text || "");
  const before = source.slice(0, trigger.start);
  const after = source.slice(trigger.end);
  const joined = before && after && !/\s$/.test(before) && !/^\s/.test(after)
    ? `${before} ${after}`
    : `${before}${after}`;
  return { text: joined, cursorPos: before.length };
}

export function buildChatRequestPayload({
  content,
  sessionKey,
  conversationId,
  clientRequestId,
  attachments = [],
  referencedConversationIds = [],
  FormDataCtor = typeof FormData !== "undefined" ? FormData : null,
}) {
  const cleanIds = Array.isArray(referencedConversationIds)
    ? referencedConversationIds.map(cleanString).filter(Boolean)
    : [];
  const files = Array.isArray(attachments) ? attachments : [];
  if (!files.length) {
    const payload = {
      message: content,
      session_key: sessionKey,
      conversation_id: conversationId,
      client_request_id: clientRequestId,
    };
    if (cleanIds.length) {
      payload.referenced_conversation_ids = cleanIds;
    }
    return {
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    };
  }
  if (typeof FormDataCtor !== "function") {
    throw new Error("FormData is required for multipart uploads.");
  }
  const formData = new FormDataCtor();
  formData.append("message", content);
  formData.append("session_key", sessionKey);
  formData.append("conversation_id", conversationId);
  formData.append("client_request_id", clientRequestId);
  if (cleanIds.length) {
    formData.append("referenced_conversation_ids", JSON.stringify(cleanIds));
  }
  files.forEach((item) => {
    formData.append("attachments[]", item.file, item.filename);
  });
  return { headers: {}, body: formData };
}

export function renderThreadReferenceChips({
  document,
  container,
  items,
  onRemove,
  disabled = false,
  hidden = false,
  now = Date.now(),
}) {
  if (!container) return;
  const list = Array.isArray(items) ? items : [];
  container.replaceChildren();
  container.hidden = Boolean(hidden) || list.length === 0;
  list.forEach((item) => {
    const chip = document.createElement("div");
    chip.className = "thread-ref-chip";
    chip.setAttribute("role", "listitem");
    chip.dataset.conversationId = item.conversationId;

    const icon = document.createElement("span");
    icon.className = "thread-ref-chip-icon";
    icon.setAttribute("aria-hidden", "true");
    icon.textContent = "@";

    const label = document.createElement("span");
    label.className = "thread-ref-chip-title";
    label.textContent = item.title || "Chat";
    label.title = item.title || item.conversationId;

    const dateLabel = formatThreadReferenceDate(item.lastActivityAt || item.activityAt, now);
    const removeBtn = document.createElement("button");
    removeBtn.type = "button";
    removeBtn.className = "thread-ref-chip-remove";
    removeBtn.disabled = Boolean(disabled);
    const removeTarget = dateLabel
      ? `${item.title || item.conversationId} (${dateLabel})`
      : (item.title || item.conversationId);
    removeBtn.setAttribute("aria-label", `Remove referenced conversation ${removeTarget}`);
    removeBtn.textContent = "×";
    removeBtn.addEventListener("click", () => {
      if (typeof onRemove === "function") onRemove(item.conversationId);
    });

    if (dateLabel) {
      const dateSpan = document.createElement("span");
      dateSpan.className = "thread-ref-chip-date";
      dateSpan.textContent = dateLabel;
      chip.append(icon, label, dateSpan, removeBtn);
    } else {
      chip.append(icon, label, removeBtn);
    }
    container.appendChild(chip);
  });
}

export function renderThreadPicker({
  document,
  listbox,
  candidates,
  activeIndex = 0,
  onSelect,
  now = Date.now(),
}) {
  if (!listbox) return;
  const list = Array.isArray(candidates) ? candidates : [];
  listbox.replaceChildren();
  if (!list.length) {
    const empty = document.createElement("div");
    empty.className = "thread-reference-empty";
    empty.setAttribute("role", "option");
    empty.setAttribute("aria-disabled", "true");
    empty.textContent = "No matching conversations to reference.";
    listbox.appendChild(empty);
    return;
  }
  const safeIndex = Math.max(0, Math.min(activeIndex, list.length - 1));
  list.forEach((item, index) => {
    const option = document.createElement("button");
    option.type = "button";
    option.id = `thread-ref-option-${index}`;
    option.className = "thread-reference-option" + (index === safeIndex ? " is-active" : "");
    option.setAttribute("role", "option");
    option.setAttribute("aria-selected", index === safeIndex ? "true" : "false");
    option.dataset.conversationId = item.conversationId;

    const titleSpan = document.createElement("span");
    titleSpan.className = "thread-reference-option-title";
    titleSpan.textContent = item.title || "Chat";
    option.appendChild(titleSpan);

    const metaSpan = document.createElement("span");
    metaSpan.className = "thread-reference-option-meta";
    const dateLabel = formatThreadReferenceDate(item.lastActivityAt || item.activityAt, now);
    if (dateLabel) {
      const dateSpan = document.createElement("span");
      dateSpan.className = "thread-reference-option-date";
      dateSpan.textContent = dateLabel;
      metaSpan.appendChild(dateSpan);
    }
    if (item.sectionBadge) {
      const badge = document.createElement("span");
      badge.className = "thread-reference-option-badge";
      badge.textContent = item.sectionBadge;
      metaSpan.appendChild(badge);
    }
    if (metaSpan.children.length) {
      option.appendChild(metaSpan);
    }

    option.addEventListener("mousedown", (event) => {
      // Keep textarea focus while clicking an option.
      event.preventDefault();
    });
    option.addEventListener("click", () => {
      if (typeof onSelect === "function") onSelect(item);
    });
    listbox.appendChild(option);
  });
}
