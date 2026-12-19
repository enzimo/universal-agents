// Web Chat's thread list: sections, two-line rows and what each row says.
//
// The gateway decides where a thread sits (web_chat_threads.py): what it waits
// on from the person (`needs_you`), whether it is pinned, and whether it is
// snoozed, woke from a snooze, or dismissed (`list_state`). This module turns
// those into the sidebar's sections and each row's second line. It also owns
// the one rule for an "ordinary" message (not a system card, not a slash
// command) and its plain-text snippet, used for the gateway's latest message
// and for messages that arrive on the live page, so both give the same line.

export const THREAD_SECTION = Object.freeze({
  NEEDS_YOU: "needs_you",
  PINNED: "pinned",
  RECENT: "recent",
  SNOOZED: "snoozed",
  DISMISSED: "dismissed",
  ARCHIVED: "archived",
});

export const SECTION_ORDER = Object.freeze([
  THREAD_SECTION.NEEDS_YOU,
  THREAD_SECTION.PINNED,
  THREAD_SECTION.RECENT,
  THREAD_SECTION.SNOOZED,
  THREAD_SECTION.DISMISSED,
  THREAD_SECTION.ARCHIVED,
]);

export const SECTION_LABELS = Object.freeze({
  [THREAD_SECTION.NEEDS_YOU]: "Needs you",
  [THREAD_SECTION.PINNED]: "Pinned",
  [THREAD_SECTION.RECENT]: "Recent",
  [THREAD_SECTION.SNOOZED]: "Snoozed",
  [THREAD_SECTION.DISMISSED]: "Dismissed",
  [THREAD_SECTION.ARCHIVED]: "Archived",
});

// The gateway's `list_state` values (web_chat_threads.ThreadListState).
export const LIST_STATE = Object.freeze({ SNOOZED: "snoozed", WOKE: "woke", DISMISSED: "dismissed" });

// The placement the page sends on its own (``WebChatThreadAction.CLEAR_WOKE``):
// when the person opens a woke thread, the gateway clears the mark only if
// the thread is still woke by its own rule, so an old copy of the list here
// cannot undo a newer snooze or dismiss from another device.
export const THREAD_PLACEMENT_ACTION = Object.freeze({ CLEAR_WOKE: "clear_woke" });

// The gateway's `needs_you` values (web_chat_threads.NeedsYouReason) and the
// row's second line for each, short enough to fit the line beside part 2's
// agent trail; the full sentence is the line's title (plan review C24).
export const NEEDS_YOU_LABELS = Object.freeze({
  question: "Waiting for your answer",
  // Fits beside six agent-trail triangles at the usual sidebar width (review C21).
  setup: "Finish the setup page",
  credential: "Needs a sign-in or key",
  approval: "Needs your approval",
});

export const NEEDS_YOU_DESCRIPTIONS = Object.freeze({
  question: "The team asked you a question and is waiting for your answer.",
  setup: "A setup page in this chat is waiting for you to finish it.",
  credential: "A form in this chat is waiting for a sign-in or key you enter.",
  approval: "A request in this chat is waiting for your approval.",
});

// Sections that settle to the bottom of the list, start collapsed, and show
// compact one-line rows.
export const SETTLED_SECTIONS = Object.freeze(
  new Set([THREAD_SECTION.SNOOZED, THREAD_SECTION.DISMISSED, THREAD_SECTION.ARCHIVED]),
);
const COLLAPSED_BY_DEFAULT = SETTLED_SECTIONS;
// Sections shown even when empty: Recent is where new chats appear.
const ALWAYS_SHOWN = new Set([THREAD_SECTION.RECENT]);

export function isSettledSection(sectionId) {
  return SETTLED_SECTIONS.has(sectionId);
}

/**
 * Extracts a plain human-readable error message from a gateway JSON response
 * payload, supporting top-level `message`, nested `error.message`, and string
 * `error` shapes without ever turning an object into `"[object Object]"`.
 */
export function errorTextFromPayload(payload) {
  if (!payload || typeof payload !== "object") return "";
  if (typeof payload.message === "string" && payload.message.trim()) {
    return payload.message.trim();
  }
  if (
    payload.error &&
    typeof payload.error === "object" &&
    typeof payload.error.message === "string" &&
    payload.error.message.trim()
  ) {
    return payload.error.message.trim();
  }
  if (typeof payload.error === "string" && payload.error.trim()) {
    return payload.error.trim();
  }
  return "";
}

// Curated theme-paired monogram badge colours: opaque deep-tinted fills with
// light text in dark mode and soft pastel fills with deep dark text in light
// mode, spread across 12 distinct hues (CIE76 Delta-E >= 10 between every pair
// in both themes; > 7:1 fg/bg and >= 4.5:1 fg/border contrast; plan review C06).
export const THREAD_MONOGRAM_PALETTE = Object.freeze([
  Object.freeze({
    dark: Object.freeze({ bg: "#5c1a22", fg: "#ffe8eb", border: "#993440" }),
    light: Object.freeze({ bg: "#fccdd4", fg: "#59131c", border: "#e6919e" }),
  }),
  Object.freeze({
    dark: Object.freeze({ bg: "#592b0e", fg: "#ffecdf", border: "#964d24" }),
    light: Object.freeze({ bg: "#fdd8b0", fg: "#52250a", border: "#e8a872" }),
  }),
  Object.freeze({
    dark: Object.freeze({ bg: "#4d3c09", fg: "#fff5d4", border: "#85661a" }),
    light: Object.freeze({ bg: "#fced9a", fg: "#4a3304", border: "#dec45d" }),
  }),
  Object.freeze({
    dark: Object.freeze({ bg: "#2d470e", fg: "#eefad8", border: "#507824" }),
    light: Object.freeze({ bg: "#daf2a0", fg: "#263d0b", border: "#a9cf63" }),
  }),
  Object.freeze({
    dark: Object.freeze({ bg: "#0e4a28", fg: "#dffce9", border: "#227a4a" }),
    light: Object.freeze({ bg: "#baf0cf", fg: "#0b4223", border: "#73cf99" }),
  }),
  Object.freeze({
    dark: Object.freeze({ bg: "#0a4352", fg: "#dcf9fc", border: "#1f738a" }),
    light: Object.freeze({ bg: "#b2ebf5", fg: "#083d4a", border: "#6bc6d9" }),
  }),
  Object.freeze({
    dark: Object.freeze({ bg: "#143766", fg: "#e5f2ff", border: "#2d64ab" }),
    light: Object.freeze({ bg: "#c2deff", fg: "#0c325e", border: "#7fb0f0" }),
  }),
  Object.freeze({
    dark: Object.freeze({ bg: "#29266e", fg: "#eaeaff", border: "#4d4aa8" }),
    light: Object.freeze({ bg: "#d2d0ff", fg: "#1e1a61", border: "#9894eb" }),
  }),
  Object.freeze({
    dark: Object.freeze({ bg: "#481c66", fg: "#f4e8ff", border: "#7c3ea6" }),
    light: Object.freeze({ bg: "#e6c4fc", fg: "#3a1659", border: "#bd8ce8" }),
  }),
  Object.freeze({
    dark: Object.freeze({ bg: "#61174d", fg: "#ffe8fa", border: "#9e3380" }),
    light: Object.freeze({ bg: "#fcbee8", fg: "#541348", border: "#e680c7" }),
  }),
  Object.freeze({
    dark: Object.freeze({ bg: "#3f362d", fg: "#f7f0eb", border: "#6e5d52" }),
    light: Object.freeze({ bg: "#e8dfd5", fg: "#382c24", border: "#c2b09f" }),
  }),
  Object.freeze({
    dark: Object.freeze({ bg: "#2b3842", fg: "#ebf3f7", border: "#4d6373" }),
    light: Object.freeze({ bg: "#dde4ea", fg: "#1f3240", border: "#a3b5c4" }),
  }),
]);

const MONOGRAM_FALLBACK = "CH";
// Keep combining marks and internal apostrophes inside words so contractions
// ("Let's", "Alice's") and accented text stay single words.
const MONOGRAM_WORD = /[\p{L}\p{N}][\p{L}\p{N}\p{M}]*(?:['\u2019][\p{L}\p{N}\p{M}]+)*/gu;
const MONOGRAM_LETTER = /[\p{L}\p{N}]\p{M}*/gu;

function hashMonogramSeed(text) {
  let value = 2166136261;
  for (const character of String(text)) {
    value ^= character.codePointAt(0);
    value = Math.imul(value, 16777619);
  }
  return value >>> 0;
}

// Two-letter badge initials from the thread title and a stable colour chosen
// from the thread's own key (`colorSeed`), falling back to the title when the
// row is not saved yet (plan review C04).
export function threadMonogram(title, colorSeed = "") {
  const normalizedTitle = String(title || "").normalize("NFC");
  const words = normalizedTitle.match(MONOGRAM_WORD) || [];
  let initials = MONOGRAM_FALLBACK;
  if (words.length >= 2) {
    const first = (words[0].toUpperCase().match(MONOGRAM_LETTER) || [])[0] || "";
    const second = (words[1].toUpperCase().match(MONOGRAM_LETTER) || [])[0] || "";
    initials = (first + second) || MONOGRAM_FALLBACK;
  } else if (words.length === 1) {
    const letters = words[0].toUpperCase().match(MONOGRAM_LETTER) || [];
    initials = letters.slice(0, 2).join("") || MONOGRAM_FALLBACK;
  }
  const seed = String(colorSeed || "").trim() || normalizedTitle.trim().toLowerCase() || "chat";
  const colorIndex = hashMonogramSeed(seed) % THREAD_MONOGRAM_PALETTE.length;
  return { initials, colorIndex, colors: THREAD_MONOGRAM_PALETTE[colorIndex] };
}

export function renderThreadMonogram(document, title, colorSeed = "") {
  const { initials, colors } = threadMonogram(title, colorSeed);
  const badge = document.createElement("span");
  badge.className = "thread-monogram";
  badge.setAttribute("aria-hidden", "true");
  badge.setAttribute(
    "style",
    "--badge-bg-light: " + colors.light.bg
      + "; --badge-fg-light: " + colors.light.fg
      + "; --badge-border-light: " + colors.light.border
      + "; --badge-bg-dark: " + colors.dark.bg
      + "; --badge-fg-dark: " + colors.dark.fg
      + "; --badge-border-dark: " + colors.dark.border,
  );
  badge.textContent = initials;
  return badge;
}

// How much of a message the snippet reads: the gateway sends this many
// characters of the latest message (LAST_MESSAGE_SQL_CHARACTERS), so live
// messages are cut the same way before their snippet is made.
export const SNIPPET_SOURCE_CHARACTERS = 400;
export const SNIPPET_MAX_CHARACTERS = 160;
// What a message with only a file and no file name shows.
export const ATTACHMENT_SNIPPET = "Attachment";

export function isSavedAskThread(thread) {
  return Boolean(thread && thread.savedKnowledgePage);
}

export function safeSavedKnowledgeUrl(url) {
  const value = String(url || "").trim();
  return value === "/knowledge" || value.startsWith("/knowledge?") ? value : "";
}

export function threadSection(thread) {
  if (isSavedAskThread(thread)) return THREAD_SECTION.ARCHIVED;
  if (thread.needsYou) return THREAD_SECTION.NEEDS_YOU;
  if (thread.listState === LIST_STATE.SNOOZED) return THREAD_SECTION.SNOOZED;
  if (thread.listState === LIST_STATE.DISMISSED) return THREAD_SECTION.DISMISSED;
  if (thread.pinned) return THREAD_SECTION.PINNED;
  return THREAD_SECTION.RECENT;
}

// When anything was last posted in the thread, in milliseconds; threads with
// no message yet use their own update time.
export function lastActivityTime(thread) {
  return Number(thread.lastActivityAt || thread.updatedAt || 0);
}

// Sections in display order with their threads, newest activity first.
// Needs you and Pinned appear only when they hold a thread; Snoozed and
// Dismissed only when they hold one, so their headers show a real count.
export function groupThreadSections(threads) {
  const bySection = new Map(SECTION_ORDER.map(id => [id, []]));
  threads.forEach(thread => bySection.get(threadSection(thread)).push(thread));
  return SECTION_ORDER
    .map(id => ({
      id,
      label: SECTION_LABELS[id],
      threads: bySection.get(id).slice().sort((left, right) => lastActivityTime(right) - lastActivityTime(left)),
    }))
    .filter(group => group.threads.length || ALWAYS_SHOWN.has(group.id));
}

// The thread a page opens when nothing is selected: the first row in section
// order among Needs you, Pinned and Recent; a hidden thread only when nothing
// else exists (plan review C02).
export function defaultThread(threads) {
  const groups = groupThreadSections(threads);
  const visible = groups.find(group => !COLLAPSED_BY_DEFAULT.has(group.id) && group.threads.length);
  if (visible) return visible.threads[0];
  const hidden = groups.find(group => group.threads.length);
  return hidden ? hidden.threads[0] : null;
}

// "now", "5m", "3h", "2d", "3w", "1y": the time since a thread's last message.
export function formatThreadAge(timestamp, now) {
  const seconds = Math.max(0, Math.floor((Number(now) - Number(timestamp)) / 1000));
  if (!Number.isFinite(seconds) || !timestamp) return "";
  const minutes = Math.floor(seconds / 60);
  if (minutes < 1) return "now";
  if (minutes < 60) return minutes + "m";
  const hours = Math.floor(minutes / 60);
  if (hours < 24) return hours + "h";
  const days = Math.floor(hours / 24);
  if (days < 7) return days + "d";
  if (days < 365) return Math.floor(days / 7) + "w";
  return Math.floor(days / 365) + "y";
}

// "just now", "5 minutes ago", "1 hour ago": the same time as formatThreadAge
// in words, short enough to be read as part of a row's name (review F18).
export function formatThreadAgeWords(timestamp, now) {
  const seconds = Math.max(0, Math.floor((Number(now) - Number(timestamp)) / 1000));
  if (!Number.isFinite(seconds) || !timestamp) return "";
  const minutes = Math.floor(seconds / 60);
  const hours = Math.floor(minutes / 60);
  const days = Math.floor(hours / 24);
  const [count, unit] = minutes < 1 ? [0, ""]
    : minutes < 60 ? [minutes, "minute"]
      : hours < 24 ? [hours, "hour"]
        : days < 7 ? [days, "day"]
          : days < 365 ? [Math.floor(days / 7), "week"]
            : [Math.floor(days / 365), "year"];
  if (!unit) return "just now";
  return count + " " + unit + (count === 1 ? "" : "s") + " ago";
}

// The one rule for an ordinary message (gateway: _ordinary_message_sql): not
// a system card or command reply, not a slash command, with text or a file.
export function isOrdinaryMessage(message) {
  const role = String(message.role || "");
  // Trimmed of the same characters the store trims (_MESSAGE_WHITESPACE).
  const content = String(message.content || "").replace(LEADING_MESSAGE_WHITESPACE, "");
  if (role === "system") return false;
  if (role === "user" && content.startsWith("/")) return false;
  return Boolean(content || attachmentsOf(message).length);
}

const LEADING_MESSAGE_WHITESPACE = /^[ \t\n\r]+/;

function attachmentsOf(message) {
  return Array.isArray(message.attachments) ? message.attachments : [];
}

// Markdown reduced to the words a reader sees: no emphasis or code markers,
// heading, list or quote prefixes, or fences; a link shows its text.
export function plainSnippet(text, {
  maxCharacters = SNIPPET_MAX_CHARACTERS,
  sourceCharacters = SNIPPET_SOURCE_CHARACTERS,
} = {}) {
  let plain = String(text || "").slice(0, sourceCharacters);
  // Fences go first; inline code is set aside so the emphasis rules never
  // change what Markdown shows as written (`__init__.py`).
  const code = [];
  plain = plain
    .replace(/```[^\n`]*\n?/g, " ")
    .replace(/`([^`\n]+)`/g, (_match, inner) => CODE_MARK + (code.push(inner) - 1) + CODE_MARK)
    .replace(/!\[([^\]]*)\]\([^)]*\)/g, "$1")
    .replace(/\[([^\]]+)\]\([^)]*\)/g, "$1")
    .replace(/^[ \t]*#{1,6}[ \t]+/gm, "")
    .replace(/^[ \t]*>[ \t]?/gm, "")
    .replace(/^[ \t]*(?:[-*+]|\d+[.)])[ \t]+/gm, "")
    .replace(/(\*\*|__|~~)(?=\S)([\s\S]*?\S)\1/g, "$2")
    .replace(/(^|[^\w*])\*(?=\S)([^*\n]*?\S)\*(?!\w)/g, "$1$2")
    .replace(/(^|[^\w])_(?=\S)([^_\n]*?\S)_(?!\w)/g, "$1$2")
    .replace(/`+/g, "")
    .replace(CODE_PLACEHOLDER, (_match, index) => code[Number(index)]);
  plain = plain.split(/\s+/).filter(Boolean).join(" ");
  // Cut by characters as people see them, so an emoji is never split.
  const characters = Array.from(plain);
  if (characters.length > maxCharacters) {
    plain = characters.slice(0, maxCharacters - 1).join("").trimEnd() + "…";
  }
  return plain;
}

// Marks an inline code span set aside by plainSnippet (a private-use character).
const CODE_MARK = "\uE000";
const CODE_PLACEHOLDER = /\uE000(\d+)\uE000/g;

// The row's snippet for one message, or null when it is not ordinary.
export function messageSnippet(message) {
  if (!isOrdinaryMessage(message)) return null;
  const text = plainSnippet(message.content);
  if (text) return { role: String(message.role), text };
  const first = attachmentsOf(message)[0] || {};
  return { role: String(message.role), text: String(first.filename || "").trim() || ATTACHMENT_SNIPPET };
}

// Format an ISO timestamp for display; falls back to the raw string when unparseable.
function defaultFormatTimestamp(iso) {
  const raw = String(iso || "").trim();
  if (!raw) return "";
  const parsed = new Date(raw);
  if (Number.isNaN(parsed.getTime())) return raw;
  return parsed.toLocaleString();
}

// Format a request's waiting_for state (§7.8): "Waiting for another request",
// with the other request's title (same person) or resource and when the wait ends.
export function formatWaitingForAnotherRequest(waitingFor, formatTime = defaultFormatTimestamp) {
  if (!waitingFor || typeof waitingFor !== "object") return null;
  const title = String(waitingFor.title || "").trim();
  const resource = String(waitingFor.resource || "").trim();
  const endsBy = String(waitingFor.ends_by || waitingFor.endsBy || "").trim();
  const target = title ? ": " + title : resource ? " (" + resource + ")" : "";
  const endsText = endsBy ? " · ends " + formatTime(endsBy) : "";
  const text = "Waiting for another request" + target + endsText;
  return {
    text,
    description: text,
  };
}

// Format a request's live coordination claims (§7.8) for the thread status line or summary.
export function formatLiveClaims(claims, claimsTotal = 0, formatTime = defaultFormatTimestamp) {
  const list = Array.isArray(claims) ? claims.filter(Boolean) : [];
  if (!list.length) return null;
  const total = Math.max(list.length, Number(claimsTotal || 0));
  const firstResources = [];
  const details = [];
  list.forEach(claim => {
    const resList = Array.isArray(claim.resources) ? claim.resources.filter(Boolean) : [];
    resList.forEach(r => {
      if (firstResources.length < 2 && !firstResources.includes(r)) firstResources.push(r);
    });
    const label = resList.join(", ") || String(claim.claim_id || "claim");
    const reason = String(claim.reason || "").trim();
    const endsAt = String(claim.ends_at || claim.endsAt || "").trim();
    let entry = label;
    if (reason) entry += " — " + reason;
    if (endsAt) entry += " (until " + formatTime(endsAt) + ")";
    details.push(entry);
  });
  const noun = total === 1 ? "claim" : "claims";
  const moreCount = Math.max(0, total - firstResources.length);
  const resourceSummary = firstResources.join(", ") + (moreCount > 0 ? " (+" + moreCount + " more)" : "");
  const text = total + " live " + noun + (resourceSummary ? ": " + resourceSummary : "");
  const extraClaims = total > list.length ? " (+" + (total - list.length) + " more)" : "";
  const description = "Live claims (" + total + "): " + details.join("; ") + extraClaims;
  return { text, description };
}

// The row's second line: what the thread waits on from the person, else whether
// it is waiting for another request (§7.8), else live claims, else its latest message.
export function threadDetail(thread, assistantName, { formatTime = defaultFormatTimestamp } = {}) {
  const waiting = thread.needsYou ? NEEDS_YOU_LABELS[thread.needsYou] : "";
  if (waiting) return { kind: "waiting", text: waiting, description: NEEDS_YOU_DESCRIPTIONS[thread.needsYou] };
  const waitingFor = formatWaitingForAnotherRequest(thread.waitingFor, formatTime);
  const claimsSummary = formatLiveClaims(thread.claims, thread.claimsTotal, formatTime);
  if (waitingFor) {
    const description = claimsSummary
      ? waitingFor.description + " · " + claimsSummary.description
      : waitingFor.description;
    return { kind: "waiting_request", text: waitingFor.text, description };
  }
  if (claimsSummary) {
    return { kind: "claims", text: claimsSummary.text, description: claimsSummary.description };
  }
  const message = thread.lastMessage;
  if (!message || !message.text) return null;
  const who = message.role === "user" ? "You" : String(assistantName || "Assistant");
  return { kind: "message", text: who + ": " + message.text };
}

// The snooze choices, worked out in the person's own time. "This evening" is
// offered only before 5 PM, when 6 PM is still more than an hour away.
export function snoozeChoices(now, formatHint) {
  const at = (days, hour) => {
    const date = new Date(now.getFullYear(), now.getMonth(), now.getDate() + days, hour, 0, 0, 0);
    return date;
  };
  const choices = [{ id: "hour", label: "For 1 hour", until: new Date(now.getTime() + 60 * 60 * 1000) }];
  if (now.getHours() < 17) choices.push({ id: "evening", label: "Until this evening", until: at(0, 18) });
  choices.push({ id: "tomorrow", label: "Until tomorrow", until: at(1, 9) });
  // Next Monday, never today; on a Sunday that is tomorrow, offered once.
  const daysToMonday = ((8 - now.getDay()) % 7) || 7;
  if (daysToMonday > 1) choices.push({ id: "next_week", label: "Until next week", until: at(daysToMonday, 9) });
  return choices.map(choice => ({ ...choice, hint: choice.id === "hour" ? "" : formatHint(choice.until, now) }));
}

// Which sections the person collapsed, kept in this browser per person.
export function createSectionCollapse(storage, key) {
  let saved = {};
  try {
    saved = JSON.parse(storage.getItem(key) || "{}") || {};
  } catch {
    saved = {};
  }
  return {
    isCollapsed(id) {
      return typeof saved[id] === "boolean" ? saved[id] : COLLAPSED_BY_DEFAULT.has(id);
    },
    toggle(id) {
      saved = { ...saved, [id]: !this.isCollapsed(id) };
      try {
        storage.setItem(key, JSON.stringify(saved));
      } catch {
        // A full or blocked storage only forgets the choice at the next load.
      }
      return saved[id];
    },
  };
}

function directChildByClass(container, className) {
  return [...container.children].find(
    child => child.classList && child.classList.contains(className),
  ) || null;
}

const SVG_NS = "http://www.w3.org/2000/svg";

// Small geometric outline icons (16x16 viewBox) for each thread-list group so
// Pinned, Recent, Needs you, Snoozed, and Dismissed read at a glance.
const SECTION_ICON_SHAPES = Object.freeze({
  [THREAD_SECTION.NEEDS_YOU]: Object.freeze([
    { tag: "path", attrs: { d: "M8 2.2a4 4 0 0 0-4 4v2.4L2.7 10.6a.6.6 0 0 0 .5.9h9.6a.6.6 0 0 0 .5-.9L12 8.6V6.2a4 4 0 0 0-4-4Z" } },
    { tag: "path", attrs: { d: "M6.5 12.6a1.7 1.7 0 0 0 3 0" } },
  ]),
  [THREAD_SECTION.PINNED]: Object.freeze([
    { tag: "path", attrs: { d: "M9.8 2.4 13.6 6.2 12.1 7.7 11.4 7 9.1 9.3l.6 2.1-1.1 1.1-2.5-2.5L3 13l3-3.1-2.5-2.5 1.1-1.1 2.1.6L9 4.6l-.7-.7 1.5-1.5Z" } },
  ]),
  [THREAD_SECTION.RECENT]: Object.freeze([
    { tag: "circle", attrs: { cx: "8", cy: "8", r: "5.5" } },
    { tag: "path", attrs: { d: "M8 4.8V8l2.2 1.5" } },
  ]),
  [THREAD_SECTION.SNOOZED]: Object.freeze([
    { tag: "path", attrs: { d: "M12.6 9.8A5.2 5.2 0 0 1 6.2 3.4a5.5 5.5 0 1 0 6.4 6.4Z" } },
  ]),
  [THREAD_SECTION.DISMISSED]: Object.freeze([
    { tag: "rect", attrs: { x: "2.3", y: "3", width: "11.4", height: "2.6", rx: "0.7" } },
    { tag: "path", attrs: { d: "M3.4 5.6h9.2v6.6a1 1 0 0 1-1 1H4.4a1 1 0 0 1-1-1V5.6Z" } },
    { tag: "path", attrs: { d: "M6.5 8.8h3" } },
  ]),
  [THREAD_SECTION.ARCHIVED]: Object.freeze([
    { tag: "path", attrs: { d: "M3.5 2.5h7.2l1.8 1.8v9.2a.8.8 0 0 1-.8.8H3.5a.8.8 0 0 1-.8-.8V3.3a.8.8 0 0 1 .8-.8Z" } },
    { tag: "path", attrs: { d: "M5.4 7.2h5.2" } },
    { tag: "path", attrs: { d: "M5.4 10h3.6" } },
  ]),
});

export function renderSectionIcon(document, sectionId) {
  const shapes = SECTION_ICON_SHAPES[sectionId];
  if (!shapes) return null;
  const wrap = document.createElement("span");
  wrap.className = "thread-section-icon";
  wrap.setAttribute("aria-hidden", "true");
  const create = typeof document.createElementNS === "function"
    ? tag => document.createElementNS(SVG_NS, tag)
    : tag => document.createElement(tag);
  const svg = create("svg");
  svg.setAttribute("class", "thread-section-icon-svg");
  svg.setAttribute("viewBox", "0 0 16 16");
  svg.setAttribute("fill", "none");
  svg.setAttribute("stroke", "currentColor");
  svg.setAttribute("stroke-width", "1.45");
  svg.setAttribute("stroke-linecap", "round");
  svg.setAttribute("stroke-linejoin", "round");
  svg.setAttribute("aria-hidden", "true");
  shapes.forEach(shape => {
    const node = create(shape.tag);
    Object.entries(shape.attrs).forEach(([key, value]) => node.setAttribute(key, value));
    svg.appendChild(node);
  });
  wrap.appendChild(svg);
  return wrap;
}

// Sidebar section windowing constants: sections with <= 40 rows render all rows
// unchanged; larger sections (> 40 rows, e.g. Recent or expanded Dismissed with
// 100-380 chats) mount a bounded sliding window of at most 50 rows, sliding in
// 25-row chunks as the person scrolls inside .thread-list-primary / .thread-list-settled.
export const THREAD_SECTION_WINDOW_THRESHOLD = 40;
export const THREAD_SECTION_WINDOW_SIZE = 50;
export const THREAD_SECTION_WINDOW_CHUNK = 25;
export const THREAD_SECTION_SCROLL_EDGE_PX = 180;

const containerWindowStates = new WeakMap();
const wrapperScrollStates = new WeakMap();

function threadKey(thread) {
  return String((thread && (thread.sessionKey || thread.id)) || "");
}

function getContainerWindowState(container) {
  let state = containerWindowStates.get(container);
  if (!state) {
    state = { windows: new Map(), lastActiveKey: "" };
    containerWindowStates.set(container, state);
  }
  return state;
}

/** Reset saved per-section window positions and lastActiveKey for a container (e.g. on sign-out, F2). */
export function resetThreadSectionWindows(container) {
  if (container) {
    containerWindowStates.delete(container);
  }
}

/**
 * Scroll only `wrapper` so `sessionKey`'s row lies inside its visible bounds,
 * without invoking `scrollIntoView` on ancestor containers or the document (C22).
 */
function revealRowInWrapper(wrapper, rowsEl, sessionKey) {
  const activeRow = [...rowsEl.children].find(
    child => String(child.dataset && child.dataset.sessionKey || "") === sessionKey,
  );
  if (
    !activeRow
    || typeof wrapper.getBoundingClientRect !== "function"
    || typeof activeRow.getBoundingClientRect !== "function"
  ) {
    return;
  }
  const wBox = wrapper.getBoundingClientRect();
  const rBox = activeRow.getBoundingClientRect();
  if (!(wBox && wBox.height > 0 && rBox && rBox.height > 0)) {
    return;
  }
  let nextScrollTop = Number(wrapper.scrollTop || 0);
  if (rBox.top < wBox.top) {
    nextScrollTop = Math.max(0, nextScrollTop + (rBox.top - wBox.top));
  } else if (rBox.bottom > wBox.bottom) {
    nextScrollTop = Math.max(0, nextScrollTop + (rBox.bottom - wBox.bottom));
  } else {
    return;
  }
  wrapper.scrollTop = nextScrollTop;
  const ws = wrapperScrollStates.get(wrapper);
  if (ws) {
    ws.lastScrollTop = Number(wrapper.scrollTop || 0);
  }
}

/**
 * Compute the bounded [start, end) slice for one sidebar section.
 * Sections with <= THREAD_SECTION_WINDOW_THRESHOLD threads are not windowed.
 */
export function computeSectionWindowRange(
  threads,
  previousRange = null,
  {
    ensureKeys = [],
    threshold = THREAD_SECTION_WINDOW_THRESHOLD,
    windowSize = THREAD_SECTION_WINDOW_SIZE,
  } = {},
) {
  const list = Array.isArray(threads) ? threads : [];
  const total = list.length;
  if (total <= threshold) {
    return { start: 0, end: total, total, windowed: false };
  }
  const size = Math.min(total, Math.max(1, windowSize));
  const maxStart = Math.max(0, total - size);
  let start = previousRange
    ? Math.max(0, Math.min(Number(previousRange.start || 0), maxStart))
    : 0;
  let end = Math.min(total, start + size);

  const keys = Array.isArray(ensureKeys) ? ensureKeys.filter(Boolean) : [];
  let shiftedForKey = "";
  for (const key of keys) {
    const idx = list.findIndex(item => threadKey(item) === key);
    if (idx < 0) continue;
    if (idx < start || idx >= end) {
      start = Math.max(0, Math.min(maxStart, idx - Math.floor(size / 3)));
      end = Math.min(total, start + size);
      shiftedForKey = key;
    }
    break;
  }
  return { start, end, total, windowed: true, shiftedForKey };
}

/** Slide a large section's [start, end) window up or down by chunkSize rows. */
export function slideSectionWindow(
  range,
  total,
  direction,
  {
    windowSize = THREAD_SECTION_WINDOW_SIZE,
    chunkSize = THREAD_SECTION_WINDOW_CHUNK,
  } = {},
) {
  const size = Math.min(total, Math.max(1, windowSize));
  const curStart = Math.max(0, Math.min(Number(range && range.start || 0), total));
  const curEnd = Math.max(curStart, Math.min(Number(range && range.end || 0), total));
  if (direction === "down") {
    if (curEnd >= total) {
      return { moved: false, start: curStart, end: curEnd };
    }
    const nextEnd = Math.min(total, curEnd + chunkSize);
    const nextStart = Math.max(0, nextEnd - size);
    return { moved: nextStart !== curStart || nextEnd !== curEnd, start: nextStart, end: nextEnd };
  }
  if (direction === "up") {
    if (curStart <= 0) {
      return { moved: false, start: curStart, end: curEnd };
    }
    const nextStart = Math.max(0, curStart - chunkSize);
    const nextEnd = Math.min(total, nextStart + size);
    return { moved: nextStart !== curStart || nextEnd !== curEnd, start: nextStart, end: nextEnd };
  }
  return { moved: false, start: curStart, end: curEnd };
}

function readRowAnchor(wrapper, rowsEl) {
  if (typeof wrapper.getBoundingClientRect !== "function") {
    return null;
  }
  const wrapperBox = wrapper.getBoundingClientRect();
  if (!(wrapperBox && wrapperBox.height > 0)) {
    return null;
  }
  const children = [...rowsEl.children];
  for (const row of children) {
    if (typeof row.getBoundingClientRect !== "function") continue;
    const key = String(row.dataset && row.dataset.sessionKey || "");
    if (!key) continue;
    const box = row.getBoundingClientRect();
    // Only anchor on a row that actually overlaps the visible viewport (C20).
    if (box.bottom > wrapperBox.top && box.top < wrapperBox.bottom) {
      return { sessionKey: key, offset: box.top - wrapperBox.top };
    }
  }
  return null;
}

function restoreRowAnchor(wrapper, rowsEl, anchor) {
  if (!anchor || typeof wrapper.getBoundingClientRect !== "function") {
    return;
  }
  const wrapperBox = wrapper.getBoundingClientRect();
  const row = [...rowsEl.children].find(
    child => String(child.dataset && child.dataset.sessionKey || "") === anchor.sessionKey,
  );
  if (!row || typeof row.getBoundingClientRect !== "function") {
    return;
  }
  const drift = row.getBoundingClientRect().top - wrapperBox.top - anchor.offset;
  if (Math.abs(drift) >= 0.5) {
    wrapper.scrollTop = Number(wrapper.scrollTop || 0) + drift;
  }
}

function captureFocusedKeyInRows(document, rowsEl) {
  const active = document && document.activeElement;
  if (!active || !rowsEl.contains(active)) {
    return "";
  }
  const row = typeof active.closest === "function" ? active.closest(".thread-row") : null;
  return row && row.dataset ? String(row.dataset.sessionKey || "") : "";
}

function restoreFocusedKeyInRows(rowsEl, sessionKey) {
  if (!sessionKey) {
    return;
  }
  const row = [...rowsEl.children].find(
    child => String(child.dataset && child.dataset.sessionKey || "") === sessionKey,
  );
  if (!row) {
    return;
  }
  const target = (typeof row.querySelector === "function" && row.querySelector(".thread-button")) || row;
  if (typeof target.focus === "function") {
    target.focus({ preventScroll: true });
  }
}

function populateSectionRows(rowsEl, group, range, rowContext, renderRow, collapsed) {
  if (range.windowed && collapsed) {
    rowsEl.replaceChildren();
    rowsEl.dataset.windowStart = "0";
    rowsEl.dataset.windowEnd = "0";
    rowsEl.dataset.windowTotal = String(group.threads.length);
    return;
  }
  const slice = range.windowed
    ? group.threads.slice(range.start, range.end)
    : group.threads;
  rowsEl.replaceChildren(...slice.map(thread => renderRow(thread, rowContext)));
  if (range.windowed) {
    rowsEl.dataset.windowStart = String(range.start);
    rowsEl.dataset.windowEnd = String(range.end);
    rowsEl.dataset.windowTotal = String(group.threads.length);
  } else {
    delete rowsEl.dataset.windowStart;
    delete rowsEl.dataset.windowEnd;
    delete rowsEl.dataset.windowTotal;
  }
}

function isSectionCompletelyBelowViewport(wrapper, rowsEl) {
  if (
    typeof wrapper.getBoundingClientRect !== "function"
    || typeof rowsEl.getBoundingClientRect !== "function"
  ) {
    return false;
  }
  const wBox = wrapper.getBoundingClientRect();
  const rBox = rowsEl.getBoundingClientRect();
  return Boolean(wBox && wBox.height > 0 && rBox && rBox.height > 0 && rBox.top > wBox.bottom);
}

function isNearSectionEdge(wrapper, rowsEl, direction, range, total) {
  if (
    typeof wrapper.getBoundingClientRect === "function"
    && typeof rowsEl.getBoundingClientRect === "function"
  ) {
    const wBox = wrapper.getBoundingClientRect();
    const rBox = rowsEl.getBoundingClientRect();
    if (wBox && wBox.height > 0 && rBox && rBox.height > 0) {
      // Never slide a section whose rows lie completely outside the visible viewport (C20).
      if (direction === "down") {
        if (rBox.bottom < wBox.top) return false;
        return range.end < total && (rBox.bottom - wBox.bottom) <= THREAD_SECTION_SCROLL_EDGE_PX;
      }
      if (rBox.top > wBox.bottom) return false;
      return range.start > 0 && (wBox.top - rBox.top) <= THREAD_SECTION_SCROLL_EDGE_PX;
    }
  }
  const scrollTop = Number(wrapper.scrollTop || 0);
  const scrollHeight = Number(wrapper.scrollHeight || 0);
  const clientHeight = Number(wrapper.clientHeight || 0);
  if (direction === "down") {
    return range.end < total && (scrollHeight - scrollTop - clientHeight) <= THREAD_SECTION_SCROLL_EDGE_PX;
  }
  return range.start > 0 && scrollTop <= THREAD_SECTION_SCROLL_EDGE_PX;
}

function attachWrapperScrollWindowing(wrapper, containerState, document, lifecycle) {
  let wrapperState = wrapperScrollStates.get(wrapper);
  if (!wrapperState) {
    wrapperState = {
      sections: new Map(),
      lastScrollTop: Number(wrapper.scrollTop || 0),
      document,
    };
    wrapperScrollStates.set(wrapper, wrapperState);
    const onScroll = () => {
      const currentTop = Number(wrapper.scrollTop || 0);
      const delta = currentTop - wrapperState.lastScrollTop;
      wrapperState.lastScrollTop = currentTop;
      if (delta === 0) {
        return;
      }
      const direction = delta > 0 ? "down" : "up";
      for (const entry of wrapperState.sections.values()) {
        if (entry.collapsed || entry.group.threads.length <= THREAD_SECTION_WINDOW_THRESHOLD) {
          continue;
        }
        const total = entry.group.threads.length;
        const currentRange = containerState.windows.get(entry.group.id)
          || { start: 0, end: Math.min(total, THREAD_SECTION_WINDOW_SIZE) };
        // If the reader jumped to the very top (e.g. Home key / scrollbar drag to 0)
        // or scrolled upward so a windowed section now lies completely below the
        // fold with start > 0, silently reset it to [0, 50) without touching
        // scrollTop so the top of the list stays visible (C20).
        if (
          direction === "up"
          && currentRange.start > 0
          && (currentTop <= 1 || isSectionCompletelyBelowViewport(wrapper, entry.rowsEl))
        ) {
          const focusedKey = captureFocusedKeyInRows(wrapperState.document, entry.rowsEl);
          const resetEnd = Math.min(total, THREAD_SECTION_WINDOW_SIZE);
          const resetRange = { start: 0, end: resetEnd, total, windowed: true };
          containerState.windows.set(entry.group.id, { start: 0, end: resetEnd });
          populateSectionRows(entry.rowsEl, entry.group, resetRange, entry.rowContext, entry.renderRow, false);
          restoreFocusedKeyInRows(entry.rowsEl, focusedKey);
          continue;
        }
        if (!isNearSectionEdge(wrapper, entry.rowsEl, direction, currentRange, total)) {
          continue;
        }
        const next = slideSectionWindow(currentRange, total, direction);
        if (!next.moved) {
          continue;
        }
        const anchor = readRowAnchor(wrapper, entry.rowsEl);
        const focusedKey = captureFocusedKeyInRows(wrapperState.document, entry.rowsEl);
        const updatedRange = { start: next.start, end: next.end, total, windowed: true };
        containerState.windows.set(entry.group.id, { start: next.start, end: next.end });
        populateSectionRows(entry.rowsEl, entry.group, updatedRange, entry.rowContext, entry.renderRow, false);
        restoreRowAnchor(wrapper, entry.rowsEl, anchor);
        wrapperState.lastScrollTop = Number(wrapper.scrollTop || 0);
        restoreFocusedKeyInRows(entry.rowsEl, focusedKey);
        break;
      }
    };
    if (lifecycle && typeof lifecycle.listen === "function") {
      lifecycle.listen(wrapper, "scroll", onScroll, { passive: true });
    } else if (typeof wrapper.addEventListener === "function") {
      wrapper.addEventListener("scroll", onScroll, { passive: true });
    }
  }
  wrapperState.document = document;
  wrapperState.lastScrollTop = Number(wrapper.scrollTop || 0);
  return wrapperState;
}

// Draw the sections into `container`, keeping `.thread-list-primary` (Needs
// you, Pinned, Recent) and `.thread-list-settled` (Snoozed, Dismissed) alive
// across redraws so each scrolling container preserves its scrollTop
// (plan review C01). Sections with <= 40 rows render unchanged; larger sections
// render a bounded sliding window (max 50 rows, sliding in chunks of 25 on
// scroll). `onToggle(id, collapsed)` is optional.
export function renderThreadSections({
  document,
  container,
  groups,
  collapse,
  renderRow,
  onToggle,
  lifecycle = null,
  activeSessionKey = "",
  focusedSessionKey = "",
  editingSessionKey = "",
}) {
  const containerState = getContainerWindowState(container);
  const presentGroupIds = new Set(groups.map(group => group.id));
  for (const savedId of [...containerState.windows.keys()]) {
    if (!presentGroupIds.has(savedId)) {
      containerState.windows.delete(savedId);
    }
  }
  const activeKey = String(activeSessionKey || "");
  const activeChanged = Boolean(activeKey && activeKey !== containerState.lastActiveKey);
  containerState.lastActiveKey = activeKey;
  const ensureKeys = [
    String(editingSessionKey || ""),
    String(focusedSessionKey || ""),
    activeChanged ? activeKey : "",
  ].filter(Boolean);

  const revealTargets = [];

  const buildSection = (group, wrapper, wrapperRegistry) => {
    const compact = isSettledSection(group.id);
    const section = document.createElement("section");
    section.className = "thread-section is-" + group.id.replace(/_/g, "-");
    section.dataset.section = group.id;
    const collapsed = collapse.isCollapsed(group.id);
    const header = document.createElement("button");
    header.type = "button";
    header.className = "thread-section-header";
    header.setAttribute("aria-expanded", collapsed ? "false" : "true");
    const icon = renderSectionIcon(document, group.id);
    const label = document.createElement("span");
    label.className = "thread-section-label";
    label.textContent = group.label;
    const count = document.createElement("span");
    count.className = "thread-section-count";
    count.textContent = String(group.threads.length);
    header.setAttribute("aria-label", group.label + ", " + group.threads.length + (group.threads.length === 1 ? " chat" : " chats"));
    if (icon) header.append(icon, label, count);
    else header.append(label, count);
    const rows = document.createElement("div");
    rows.className = "thread-section-rows";
    rows.hidden = collapsed;
    const rowContext = { compact, sectionId: group.id };

    const previousRange = collapsed ? null : (containerState.windows.get(group.id) || null);
    const range = computeSectionWindowRange(group.threads, previousRange, { ensureKeys });
    if (range.windowed && !collapsed) {
      containerState.windows.set(group.id, { start: range.start, end: range.end });
    } else {
      containerState.windows.delete(group.id);
    }
    populateSectionRows(rows, group, range, rowContext, renderRow, collapsed);
    if (!collapsed && range.windowed && activeChanged && range.shiftedForKey === activeKey) {
      revealTargets.push({ wrapper, rowsEl: rows, sessionKey: activeKey });
    }

    const sectionRecord = { group, rowsEl: rows, rowContext, renderRow, collapsed };
    if (wrapperRegistry) {
      wrapperRegistry.set(group.id, sectionRecord);
    }

    // Opening or closing a section changes nothing else, so it happens in
    // place: the header keeps keyboard focus (plan review C18).
    header.addEventListener("click", () => {
      const nowCollapsed = collapse.toggle(group.id);
      sectionRecord.collapsed = nowCollapsed;
      rows.hidden = nowCollapsed;
      header.setAttribute("aria-expanded", nowCollapsed ? "false" : "true");
      if (range.windowed) {
        if (nowCollapsed) {
          // Drop saved start>0 on collapse so re-expanding starts cleanly at 0
          // (or reveals the active row) instead of stranding 0..start-1 above scrollTop=0 (F2).
          containerState.windows.delete(group.id);
          populateSectionRows(
            rows,
            group,
            { start: 0, end: 0, total: group.threads.length, windowed: true },
            rowContext,
            renderRow,
            true,
          );
        } else {
          const currentRange = computeSectionWindowRange(
            group.threads,
            null,
            { ensureKeys: activeKey ? [activeKey] : [] },
          );
          containerState.windows.set(group.id, { start: currentRange.start, end: currentRange.end });
          populateSectionRows(rows, group, currentRange, rowContext, renderRow, false);
          if (currentRange.start > 0 && currentRange.shiftedForKey === activeKey) {
            revealRowInWrapper(wrapper, rows, activeKey);
          }
        }
      }
      if (onToggle) onToggle(group.id, nowCollapsed);
    });
    section.append(header, rows);
    return section;
  };

  const primaryGroups = groups.filter(group => !isSettledSection(group.id));
  const settledGroups = groups.filter(group => isSettledSection(group.id));

  let primary = directChildByClass(container, "thread-list-primary");
  let settled = directChildByClass(container, "thread-list-settled");
  // Drop any non-wrapper child (such as the unsaved New Chat placeholder).
  [...container.children].forEach(child => {
    if (child !== primary && child !== settled) child.remove();
  });

  if (primaryGroups.length) {
    if (!primary) {
      primary = document.createElement("div");
      primary.className = "thread-list-primary";
      if (settled) container.insertBefore(primary, settled);
      else container.appendChild(primary);
      // Fresh wrapper starts at scrollTop=0; clear any stale non-zero windows (F2).
      primaryGroups.forEach(group => containerState.windows.delete(group.id));
    }
    const primaryState = attachWrapperScrollWindowing(primary, containerState, document, lifecycle);
    primaryState.sections.clear();
    primary.replaceChildren(...primaryGroups.map(group => buildSection(group, primary, primaryState.sections)));
  } else if (primary) {
    primary.remove();
    primary = null;
  }

  if (settledGroups.length) {
    if (!settled) {
      settled = document.createElement("div");
      settled.className = "thread-list-settled";
      container.appendChild(settled);
      // Fresh wrapper starts at scrollTop=0; clear any stale non-zero windows (F2).
      settledGroups.forEach(group => containerState.windows.delete(group.id));
    }
    const settledState = attachWrapperScrollWindowing(settled, containerState, document, lifecycle);
    settledState.sections.clear();
    settled.replaceChildren(...settledGroups.map(group => buildSection(group, settled, settledState.sections)));
  } else if (settled) {
    settled.remove();
  }

  // When a newly active thread shifted a large section's window (e.g. restored
  // selection at row 110 of 120), scroll only the list wrapper itself so the
  // row is visible and upward scrolling reaches row 0, without scrolling
  // ancestor containers or the document on narrow stacked layouts (C21, C22).
  revealTargets.forEach(({ wrapper, rowsEl, sessionKey }) => {
    revealRowInWrapper(wrapper, rowsEl, sessionKey);
  });
}
