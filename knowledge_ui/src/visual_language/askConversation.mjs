/**
 * Browser-side parser and detector for saved Ask conversation (`ask_conversation:`)
 * front matter, mirroring `visual_language/ask_conversation.py`.
 *
 * Uses the same pinned failsafe YAML subset (`parseFrontMatter`) so Python
 * services and the `/knowledge` reader agree on saved conversation pages and
 * never allow a malformed `ask_conversation:` block to slip past read-only UI
 * guards.
 */

import {
  parseFrontMatter,
  rawBlockMentionsTopLevelKey,
  splitLeadingFrontMatterRaw,
} from "./frontMatter.mjs";
import { stripAsciiWhitespace } from "./yamlSubset.mjs";

export const ASK_CONVERSATION_KEY = "ask_conversation";
export const ASK_CONVERSATION_TAG = "ask-conversation";
export const ASK_CONVERSATION_PART_TAG = "ask-conversation-part";
export const SAVED_ASK_CONVERSATION_TAGS = Object.freeze([
  ASK_CONVERSATION_TAG,
  ASK_CONVERSATION_PART_TAG,
]);

const WIKILINK_RE = /^\[\[(team|personal)\/([a-z0-9]+(?:-[a-z0-9]+)*)\]\]$/;
const PERSONAL_WIKILINK_RE = /^\[\[personal\/([a-z0-9]+(?:-[a-z0-9]+)*)\]\]$/;
const PLAIN_INT_RE = /^[0-9]+$/;
const MAX_SLUG_CHARS = 80;
const MAX_SAFE_INT = 9007199254740991;

function isPlainObject(value) {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

function cleanSingleLine(value) {
  if (typeof value !== "string") return "";
  return stripAsciiWhitespace(value);
}

function parseNonNegativeInt(value, { minimum = 0 } = {}) {
  if (typeof value === "boolean" || value === null || value === undefined) return null;
  let num = null;
  if (typeof value === "number" && Number.isInteger(value)) {
    num = value;
  } else if (typeof value === "string") {
    const trimmed = stripAsciiWhitespace(value);
    if (PLAIN_INT_RE.test(trimmed)) {
      num = Number.parseInt(trimmed, 10);
    }
  }
  if (num === null || !Number.isSafeInteger(num) || num < minimum || num > MAX_SAFE_INT) {
    return null;
  }
  return num;
}

/**
 * Parse a `[[team/<slug>]]` or `[[personal/<slug>]]` link into its target.
 * Returns `null` when invalid or when `personalOnly` is true and the space is not `personal`.
 */
export function parseAskWikiLink(value, { personalOnly = false } = {}) {
  const cleaned = cleanSingleLine(value);
  if (!cleaned) return null;
  const match = personalOnly ? PERSONAL_WIKILINK_RE.exec(cleaned) : WIKILINK_RE.exec(cleaned);
  if (!match) return null;
  const space = personalOnly ? "personal" : match[1];
  const page = personalOnly ? match[1] : match[2];
  if (page.length > MAX_SLUG_CHARS) return null;
  return {
    link: cleaned,
    space,
    page,
    ref: `${space}/${page}`,
  };
}

/**
 * Returns true when `body` carries a valid, invalid, or unreadable leading
 * `ask_conversation:` front-matter block (mirrors `is_saved_ask_conversation_body`).
 */
export function isSavedAskConversationBody(body) {
  const source = body == null ? "" : String(body);
  const parsed = parseFrontMatter(source);
  if (parsed.hasFrontMatter) {
    if (parsed.unreadableReason !== null) {
      return rawBlockMentionsTopLevelKey(parsed.rawFrontMatter, ASK_CONVERSATION_KEY);
    }
    return Object.prototype.hasOwnProperty.call(parsed.data, ASK_CONVERSATION_KEY);
  }
  const raw = splitLeadingFrontMatterRaw(source);
  if (raw === null) return false;
  return rawBlockMentionsTopLevelKey(raw.rawBlock, ASK_CONVERSATION_KEY);
}

/**
 * Returns true when a Knowledge page detail or summary object represents a
 * genuine saved Ask conversation (F3, F20): personal space + either a
 * server-validated `ask_conversation` summary OR a strictly valid
 * `ask_conversation:` front-matter block with its matching reserved tag.
 */
export function isSavedAskPage(page) {
  if (!page || typeof page !== "object") return false;
  const space = String(page.space || "").trim().toLowerCase();
  if (space && space !== "personal") return false;
  if (page.ask_conversation && typeof page.ask_conversation === "object") {
    return true;
  }
  if (typeof page.body !== "string") return false;
  const parsed = parseAskConversationFrontMatter(page.body);
  if (!parsed.isSavedAsk || !parsed.meta || parsed.error) {
    return false;
  }
  if (!Array.isArray(page.tags)) return false;
  const tagSet = new Set(
    page.tags.map(tag => String(tag || "").trim().toLowerCase()).filter(Boolean),
  );
  const isContinuation = Number(parsed.meta.part || 0) > 1;
  const expectedTag = isContinuation ? ASK_CONVERSATION_PART_TAG : ASK_CONVERSATION_TAG;
  const forbiddenTag = isContinuation ? ASK_CONVERSATION_TAG : ASK_CONVERSATION_PART_TAG;
  return tagSet.has(expectedTag) && !tagSet.has(forbiddenTag);
}

function parseLastPage(raw) {
  if (!isPlainObject(raw)) return null;
  const target = parseAskWikiLink(raw.link);
  const revision = parseNonNegativeInt(raw.revision, { minimum: 1 });
  const title = cleanSingleLine(raw.title);
  if (!target || revision === null || !title) return null;
  return {
    ...target,
    revision,
    title,
  };
}

function parsePagesList(raw) {
  if (!Array.isArray(raw)) return [];
  const seen = new Set();
  const out = [];
  for (const entry of raw) {
    const target = parseAskWikiLink(entry);
    if (!target || seen.has(target.ref)) continue;
    seen.add(target.ref);
    out.push(target);
  }
  return out;
}

function parseProposalsList(raw) {
  if (!Array.isArray(raw)) return [];
  const out = [];
  for (const entry of raw) {
    if (!isPlainObject(entry)) continue;
    const id = cleanSingleLine(entry.id);
    if (!id) continue;
    const pageTarget = entry.page ? parseAskWikiLink(entry.page) : null;
    const title = cleanSingleLine(entry.title);
    out.push({
      id,
      page: pageTarget,
      title,
    });
  }
  return out;
}

/**
 * Parse `ask_conversation:` front matter for the `/knowledge` reader's
 * metadata panel.
 *
 * Returns `{ isSavedAsk, meta, error }`:
 * - Ordinary pages: `{ isSavedAsk: false, meta: null, error: null }`.
 * - Saved Ask pages with readable metadata: `{ isSavedAsk: true, meta: {...}, error: null }`.
 * - Saved Ask pages with malformed/unreadable front matter:
 *   `{ isSavedAsk: true, meta: null, error: "..." }` so the reader keeps the
 *   page read-only even if the metadata panel cannot display every field.
 */
export function parseAskConversationFrontMatter(body) {
  const source = body == null ? "" : String(body);
  if (!isSavedAskConversationBody(source)) {
    return { isSavedAsk: false, meta: null, error: null };
  }
  const parsed = parseFrontMatter(source);
  if (parsed.unreadableReason !== null) {
    return { isSavedAsk: true, meta: null, error: parsed.unreadableReason };
  }
  const raw = parsed.data?.[ASK_CONVERSATION_KEY];
  if (!isPlainObject(raw)) {
    return {
      isSavedAsk: true,
      meta: null,
      error: "Saved conversation metadata could not be read.",
    };
  }

  const part = parseNonNegativeInt(raw.part, { minimum: 1 });
  const partCount = parseNonNegativeInt(raw.part_count, { minimum: 2 });
  const validParts = part !== null && partCount !== null && part <= partCount;
  const previousPart = validParts && part > 1
    ? parseAskWikiLink(raw.previous_part, { personalOnly: true })
    : null;
  const nextPart = validParts && part < partCount
    ? parseAskWikiLink(raw.next_part, { personalOnly: true })
    : null;

  const meta = {
    threadId: cleanSingleLine(raw.thread_id),
    conversationId: cleanSingleLine(raw.conversation_id),
    startedAt: cleanSingleLine(raw.started_at),
    endedAt: cleanSingleLine(raw.ended_at),
    messageCount: parseNonNegativeInt(raw.message_count, { minimum: 1 }),
    threadName: cleanSingleLine(raw.thread_name),
    lastPage: parseLastPage(raw.last_page),
    pages: parsePagesList(raw.pages),
    pagesOmitted: parseNonNegativeInt(raw.pages_omitted, { minimum: 0 }) || 0,
    proposals: parseProposalsList(raw.proposals),
    proposalsOmitted: parseNonNegativeInt(raw.proposals_omitted, { minimum: 0 }) || 0,
    part: validParts ? part : null,
    partCount: validParts ? partCount : null,
    previousPart,
    nextPart,
  };

  return { isSavedAsk: true, meta, error: null };
}
