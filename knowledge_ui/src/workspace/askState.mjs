/**
 * Pure state, formatting, proposal matching, and lifecycle helpers for the
 * `/knowledge` Ask window (A5, A6, C06, C09, C14).
 */

import { renderMarkdownToSafeHtml } from "../markdown/reader.mjs";
import { stripFrontMatter } from "../visual_language/index.mjs";

export const ASK_QUICK_ACTIONS = Object.freeze([
  Object.freeze({ id: "explain", label: "Explain this", prompt: "Explain this" }),
  Object.freeze({ id: "summarize", label: "Summarize", prompt: "Summarize this section" }),
  Object.freeze({ id: "sources", label: "Find sources", prompt: "Find sources for this" }),
  Object.freeze({ id: "edit", label: "Suggest an edit", prompt: "Suggest an edit here" }),
]);

const APPLE_PLATFORM_RE = /Mac|iPhone|iPad|iPod/;

const ASK_SEND_SHORTCUT_MAC = Object.freeze({
  modifier: "metaKey",
  badgeLabel: "⌘↵",
  textLabel: "Cmd+Enter",
  ariaKeyshortcuts: "Meta+Enter",
});

const ASK_SEND_SHORTCUT_OTHER = Object.freeze({
  modifier: "ctrlKey",
  badgeLabel: "Ctrl+↵",
  textLabel: "Ctrl+Enter",
  ariaKeyshortcuts: "Control+Enter",
});

export const SECTION_CHIP_EXPLANATION_FOLLOWING =
  "The agent gets the section you're reading. Activate the section chip to lock it to this section while you scroll.";
export const SECTION_CHIP_EXPLANATION_LOCKED =
  "Locked to this section while you scroll. Activate the section chip again to follow your scrolling.";
export const SECTION_CHIP_EXPLANATION_SELECTION =
  "The agent gets the section of the text you selected. Clear the selection to follow your scrolling again, or activate the section chip to lock it.";
export const SECTION_CHIP_EXPLANATION_SHARING_OFF =
  "View sharing is off, so no section is sent with your question. Turn on Share my view to send the active section or lock it.";
export const SECTION_CHIP_INFO_SUMMARY =
  "By default, Ask follows the section in view. Selecting text holds that section until cleared, and activating the section chip locks it until unlocked.";

/**
 * Resolves the platform-appropriate send shortcut for the Ask composer,
 * matching Web Chat's `sendModifier` detection (`chat.js`).
 */
export function getAskSendShortcut(platform) {
  const resolvedPlatform =
    platform !== undefined
      ? String(platform || "")
      : typeof navigator !== "undefined" && navigator
        ? String(navigator.platform || "")
        : "";
  return APPLE_PLATFORM_RE.test(resolvedPlatform)
    ? ASK_SEND_SHORTCUT_MAC
    : ASK_SEND_SHORTCUT_OTHER;
}

/**
 * Returns true when a composer keydown event should send the Ask draft:
 * Enter + platform send modifier (Cmd on Mac/iOS, Ctrl elsewhere), never
 * during IME composition and never on key repeat, matching Web Chat.
 * Plain Enter and Shift+Enter return false so the textarea inserts a newline.
 */
export function shouldSendAskOnKeyDown(event, platform) {
  if (!event || typeof event !== "object") return false;
  if (event.key !== "Enter") return false;
  if (event.isComposing || event.nativeEvent?.isComposing) return false;
  if (event.repeat || event.nativeEvent?.repeat) return false;
  const { modifier } = getAskSendShortcut(platform);
  return Boolean(event[modifier]);
}

/**
 * Returns the label parts, lock-icon flag, and non-hover explanation copy
 * for the Ask window's section chip and information popup (#382).
 */
export function getSectionChipPresentation({
  title = "",
  pinned = false,
  fromSelection = false,
  shareView = true,
} = {}) {
  const cleanTitle = String(title || "").trim();
  const isLocked = Boolean(pinned);
  const isFromSelection = !isLocked && Boolean(fromSelection);
  const isSharing = Boolean(shareView);
  const titleText = cleanTitle ? `Section: ${cleanTitle}` : "Section";
  const statusLabel = isLocked
    ? "Locked"
    : isFromSelection
      ? "From your selection"
      : "Follows scrolling";
  const explanation = !isSharing
    ? SECTION_CHIP_EXPLANATION_SHARING_OFF
    : isLocked
      ? SECTION_CHIP_EXPLANATION_LOCKED
      : isFromSelection
        ? SECTION_CHIP_EXPLANATION_SELECTION
        : SECTION_CHIP_EXPLANATION_FOLLOWING;
  return {
    titleText,
    statusLabel,
    fullLabel: `${titleText} · ${statusLabel}`,
    showLockIcon: isLocked,
    explanation,
    summary: SECTION_CHIP_INFO_SUMMARY,
  };
}

const PRE_ACCEPTANCE_REFUSAL_STATUSES = Object.freeze(new Set([400, 401, 403, 404, 409, 422]));

/**
 * Returns true when an error from POST /api/web-chat/chat is a definite
 * pre-acceptance refusal (the gateway did not store or dispatch the message).
 * 5xx timeouts (including 504) and network aborts return false because the
 * gateway may have already accepted and started running the request (F1).
 */
export function isDefinitePreAcceptanceRefusal(err) {
  const status = Number(err?.status || 0);
  return PRE_ACCEPTANCE_REFUSAL_STATUSES.has(status);
}

/**
 * Returns true when a transcript message is a terminal reply that ends waiting
 * for the current Ask turn. Local guidance acknowledgements
 * (`message_type === 'guidance'`) are intentionally ignored so mid-turn
 * steering does not stop live progress or SSE streaming (F1, F3).
 */
export function isTerminalAskReply(msg) {
  if (!msg || typeof msg !== "object") return false;
  const role = String(msg.role || "").trim().toLowerCase();
  const messageType = String(msg.message_type || msg.messageType || "").trim().toLowerCase();
  if (messageType === "guidance") return false;
  if (role === "assistant") return true;
  if (role === "system") {
    const status = String(msg.delivery_status || msg.deliveryStatus || "").trim().toLowerCase();
    return !status || status === "delivered";
  }
  return false;
}

/**
 * Returns true only when `messages` contains at least one newly arrived
 * terminal reply (not already in `knownMessageIds` and newer than
 * `minSessionSequence` when sequence numbers are present) (F1, F3).
 */
export function hasNewTerminalAskReply(
  messages,
  { knownMessageIds = null, minSessionSequence = 0 } = {},
) {
  if (!Array.isArray(messages) || messages.length === 0) return false;
  const known = knownMessageIds instanceof Set ? knownMessageIds : null;
  const minSeq = Number(minSessionSequence || 0) || 0;
  for (const msg of messages) {
    if (!isTerminalAskReply(msg)) continue;
    const msgId = String(msg.message_id || msg.id || "").trim();
    if (known && msgId && known.has(msgId)) continue;
    const seq = Number(msg.session_sequence || msg.sessionSequence || 0) || 0;
    if (minSeq > 0 && seq > 0 && seq <= minSeq) continue;
    return true;
  }
  return false;
}

/**
 * C09 SSE lifecycle rule: keep `/api/web-chat/events/stream` open ONLY while
 * the Ask window is open (not minimized), a reply is expected, and the tab is
 * visible.
 */
export function shouldKeepAskStreamOpen({
  askOpen = false,
  minimized = false,
  expectingReply = false,
  pageVisible = true,
} = {}) {
  return Boolean(askOpen && !minimized && expectingReply && pageVisible);
}

/**
 * Formats the `'Sent with'` stamp displayed under a sent Ask message.
 * Accepts either a live server-confirmed `knowledge_view` or a persisted
 * transcript `knowledge_view_summary` so `'Sent with'` notes survive reload (A5, C06).
 */
export function formatSentStamp(knowledgeView) {
  if (!knowledgeView || typeof knowledgeView !== "object") return "";
  const pageRef = String(knowledgeView.page || "").trim();
  const rev = Number(knowledgeView.revision || 0);
  if (!pageRef || !rev) return "";

  const parts = [`${pageRef} r${rev}`];
  const sectionLabel = String(
    knowledgeView.section_heading || knowledgeView.section_slug || "",
  ).trim();
  if (sectionLabel) {
    parts.push(knowledgeView.section_pinned ? `${sectionLabel} (pinned)` : sectionLabel);
  }
  const blockCount = Array.isArray(knowledgeView.blocks_in_view)
    ? knowledgeView.blocks_in_view.length
    : Math.max(0, Number(knowledgeView.block_count || 0) || 0);
  if (blockCount > 0) {
    parts.push(`${blockCount} ${blockCount === 1 ? "block" : "blocks"}`);
  }
  if (knowledgeView.selection && typeof knowledgeView.selection === "object") {
    const count = Number(knowledgeView.selection.char_count || 0);
    parts.push(count > 0 ? `selection (${count} chars)` : "selection");
  } else {
    const summarySelectionCount = Number(knowledgeView.selection_char_count || 0);
    if (summarySelectionCount > 0) {
      parts.push(`selection (${summarySelectionCount} chars)`);
    }
  }
  return `Sent with ${parts.join(" · ")}`;
}

/**
 * Clamps a dragged floating Ask window inside the current viewport.
 */
export function clampFloatingWindowPosition({
  left,
  top,
  width,
  height,
  viewportWidth,
  viewportHeight,
  margin = 12,
} = {}) {
  const safeMargin = Math.max(0, Number(margin) || 0);
  const maxLeft = Math.max(safeMargin, Number(viewportWidth || 0) - Number(width || 0) - safeMargin);
  const maxTop = Math.max(safeMargin, Number(viewportHeight || 0) - Number(height || 0) - safeMargin);
  return {
    left: Math.round(Math.min(maxLeft, Math.max(safeMargin, Number(left) || 0))),
    top: Math.round(Math.min(maxTop, Math.max(safeMargin, Number(top) || 0))),
  };
}

/**
 * Normalizes a Web Chat transcript message into an Ask timeline entry.
 */
export function normalizeAskMessageEntry(
  raw,
  { sentViewsByMessageId = null, sentViewsByClientId = null } = {},
) {
  if (!raw || typeof raw !== "object") return null;
  const role = String(raw.role || "").trim().toLowerCase();
  if (role !== "user" && role !== "assistant" && role !== "system") return null;
  const messageId = String(raw.message_id || raw.id || "").trim();
  const clientRequestId = String(raw.client_request_id || "").trim();
  const content = String(raw.content ?? "");
  const storedViewSummary =
    raw.knowledge_view_summary && typeof raw.knowledge_view_summary === "object"
      ? raw.knowledge_view_summary
      : null;
  const sentKnowledgeView =
    raw.sentKnowledgeView ||
    storedViewSummary ||
    (messageId && sentViewsByMessageId?.get?.(messageId)) ||
    (clientRequestId && sentViewsByClientId?.get?.(clientRequestId)) ||
    null;

  return {
    kind: "message",
    id: messageId || (clientRequestId ? `client:${clientRequestId}` : `msg:${Date.now()}`),
    messageId,
    clientRequestId,
    role,
    content,
    messageType: String(raw.message_type || ""),
    sessionSequence: Number(raw.session_sequence || 0) || 0,
    eventSequence: Number(raw.event_sequence || 0) || 0,
    createdAtUtc: String(raw.created_at_utc || ""),
    pending: Boolean(raw.pending),
    sentKnowledgeView,
  };
}

/**
 * Merges incoming Web Chat messages into the Ask timeline without duplicating
 * messages or dropping page-change dividers and proposal cards.
 */
export function mergeAskTimeline(
  existingEntries,
  incomingMessages,
  { sentViewsByMessageId = null, sentViewsByClientId = null } = {},
) {
  const next = Array.isArray(existingEntries) ? existingEntries.map(item => ({ ...item })) : [];
  if (!Array.isArray(incomingMessages) || incomingMessages.length === 0) {
    return next;
  }

  for (const raw of incomingMessages) {
    const normalized = normalizeAskMessageEntry(raw, {
      sentViewsByMessageId,
      sentViewsByClientId,
    });
    if (!normalized) continue;

    let matchIdx = -1;
    if (normalized.messageId) {
      matchIdx = next.findIndex(
        entry => entry.kind === "message" && entry.messageId === normalized.messageId,
      );
    }
    if (matchIdx === -1 && normalized.clientRequestId && normalized.role === "user") {
      matchIdx = next.findIndex(
        entry =>
          entry.kind === "message" &&
          entry.role === "user" &&
          entry.clientRequestId === normalized.clientRequestId,
      );
    }

    if (matchIdx >= 0) {
      const prev = next[matchIdx];
      next[matchIdx] = {
        ...prev,
        ...normalized,
        sentKnowledgeView: normalized.sentKnowledgeView || prev.sentKnowledgeView || null,
        pending: false,
      };
    } else {
      next.push(normalized);
    }
  }

  return next;
}

/**
 * Returns pending contributions targeting `space`/`pageSlug` that were not
 * present in `knownContributionIds`, so Ask can surface proposal cards for new
 * edits proposed during the conversation.
 */
export function findNewPageProposals(
  knownContributionIds,
  contributions,
  { space = "", pageSlug = "" } = {},
) {
  if (!Array.isArray(contributions) || !space || !pageSlug) return [];
  const known = knownContributionIds instanceof Set ? knownContributionIds : new Set(knownContributionIds || []);
  const targetSpace = String(space).trim().toLowerCase();
  const targetSlug = String(pageSlug).trim().toLowerCase();
  const matches = [];

  for (const item of contributions) {
    if (!item || typeof item !== "object") continue;
    const id = String(item.contribution_id || item.id || "").trim();
    if (!id || known.has(id)) continue;
    const itemSpace = String(item.space || item.target_space || "team").trim().toLowerCase();
    const itemSlug = String(item.page || item.target_page || item.slug || "").trim().toLowerCase();
    if (itemSpace !== targetSpace || itemSlug !== targetSlug) continue;
    const status = String(item.status || "pending").trim().toLowerCase();
    if (status && status !== "pending" && status !== "open" && status !== "waiting") continue;
    matches.push({
      id,
      space: itemSpace,
      page: itemSlug,
      title: String(item.title || item.proposed_title || itemSlug).trim(),
      summary: String(item.summary || item.note || item.reason || "").trim(),
      author: String(item.author_name || item.proposer || item.created_by || "Agent").trim(),
      createdAtUtc: String(item.created_at_utc || item.updated_at_utc || "").trim(),
    });
  }

  return matches;
}

/**
 * Safely renders an assistant reply in Ask using the project's sanitized
 * Markdown renderer (zero scripts, zero raw HTML, safe links only).
 */
export function renderAskMessageHtml(markdownText, { dompurify } = {}) {
  return renderMarkdownToSafeHtml(String(markdownText || ""), {
    sourceSpace: "team",
    knownLinks: [],
    defaultLinkExists: false,
    dompurify,
  }).html;
}

/**
 * Strips leading YAML front matter (including partial FTS snippet prefixes
 * starting with `---` and `design:`) from displayed search snippets (C14).
 */
export function cleanSearchSnippet(snippet) {
  const raw = String(snippet || "");
  if (!raw.trim()) return "";
  const stripped = stripFrontMatter(raw).trim();
  if (stripped !== raw.trim()) {
    return stripped;
  }
  // FTS snippets can begin mid-document with an unclosed leading `---` design block.
  const trimmed = raw.trimStart();
  if (trimmed.startsWith("---")) {
    const lines = trimmed.split(/\r?\n/);
    let idx = 1;
    let sawDesignKey = false;
    while (idx < lines.length) {
      const line = lines[idx].trim();
      if (line === "---" || line === "...") {
        idx += 1;
        break;
      }
      if (
        /^(design|style|accent|cover|type|layout|ask_conversation|thread_id|conversation_id|started_at|ended_at|message_count|thread_name|last_page|pages|pages_omitted|proposals|proposals_omitted|part|part_count|previous_part|next_part)\s*:/i.test(
          line,
        )
      ) {
        sawDesignKey = true;
        idx += 1;
        continue;
      }
      if (sawDesignKey && (/^\s+/.test(lines[idx]) || line === "")) {
        idx += 1;
        continue;
      }
      break;
    }
    if (sawDesignKey) {
      return lines.slice(idx).join(" ").trim();
    }
  }
  return raw.trim();
}
