/**
 * Protocol 1.4 `knowledge_view` bounds, patterns, and Unicode code-point helpers (C12, C46).
 *
 * Locked by tests against `contracts/messages/v1/schemas/common.schema.json`
 * (which is itself locked against `custom_messages/contracts/knowledge_view_v1.py`)
 * so the reader, Ask window, gateway validator, and wire contract cannot drift.
 */

export const KNOWLEDGE_VIEW_LIMITS = Object.freeze({
  revisionMin: 1,
  revisionMax: 1_000_000_000,
  titleMaxChars: 240,
  sectionHeadingMaxChars: 240,
  sectionSlugMaxChars: 128,
  maxBlocks: 20,
  blockIdMaxChars: 64,
  blockLabelMaxChars: 80,
  selectionMaxChars: 4000,
  selectionCharCountMax: 100_000,
  pagePattern: "^(team|personal)/[a-z0-9][a-z0-9-]{0,79}$",
  sectionSlugPattern: "^[a-z0-9][a-z0-9-]{0,127}$",
  blockIdPattern: "^[A-Za-z0-9][A-Za-z0-9._:-]{0,63}$",
});

export const PAGE_REF_RE = new RegExp(KNOWLEDGE_VIEW_LIMITS.pagePattern);
export const SECTION_SLUG_RE = new RegExp(KNOWLEDGE_VIEW_LIMITS.sectionSlugPattern);
export const BLOCK_ID_RE = new RegExp(KNOWLEDGE_VIEW_LIMITS.blockIdPattern);

/**
 * Removes lone UTF-16 surrogates and disallowed control characters matching
 * `custom_messages/contracts/knowledge_view_v1.py._check_clean_str`.
 */
export function cleanKnowledgeViewText(raw, { allowMultiline = false } = {}) {
  const input = String(raw ?? "");
  let out = "";
  for (let i = 0; i < input.length; ) {
    const unit = input.charCodeAt(i);
    if (unit >= 0xd800 && unit <= 0xdbff) {
      if (i + 1 < input.length) {
        const low = input.charCodeAt(i + 1);
        if (low >= 0xdc00 && low <= 0xdfff) {
          out += input[i] + input[i + 1];
          i += 2;
          continue;
        }
      }
      // Drop unpaired high surrogate.
      i += 1;
      continue;
    }
    if (unit >= 0xdc00 && unit <= 0xdfff) {
      // Drop unpaired low surrogate.
      i += 1;
      continue;
    }
    if (unit <= 0x1f) {
      if (allowMultiline && (unit === 0x09 || unit === 0x0a || unit === 0x0d)) {
        out += input[i];
      } else if (!allowMultiline && (unit === 0x09 || unit === 0x0a || unit === 0x0d)) {
        out += " ";
      }
      i += 1;
      continue;
    }
    if (unit >= 0x7f && unit <= 0x9f) {
      i += 1;
      continue;
    }
    if (!allowMultiline && (unit === 0x2028 || unit === 0x2029)) {
      out += " ";
      i += 1;
      continue;
    }
    out += input[i];
    i += 1;
  }
  return out;
}

/**
 * Counts Unicode code points (matching Python `len(str)` and JSON Schema `maxLength`).
 */
export function countCodePoints(text) {
  const str = String(text ?? "");
  let count = 0;
  for (let i = 0; i < str.length; ) {
    const cp = str.codePointAt(i);
    count += 1;
    i += cp > 0xffff ? 2 : 1;
  }
  return count;
}

/**
 * Slices `text` to at most `maxCodePoints` Unicode code points without ever
 * splitting a UTF-16 surrogate pair (C12).
 */
export function sliceCodePoints(text, maxCodePoints) {
  const str = String(text ?? "");
  const limit = Math.max(0, Math.floor(Number(maxCodePoints) || 0));
  if (limit === 0 || !str) return "";
  let count = 0;
  let i = 0;
  while (i < str.length && count < limit) {
    const cp = str.codePointAt(i);
    count += 1;
    i += cp > 0xffff ? 2 : 1;
  }
  return str.slice(0, i);
}

/**
 * Normalizes a single-line knowledge_view field (block label, section heading,
 * page title) and shortens it by Unicode code points to fit `maxCodePoints`.
 * Preserves punctuation such as colons verbatim (C46).
 */
export function shortenSingleLine(raw, maxCodePoints, fallback = "") {
  const cleaned = cleanKnowledgeViewText(raw, { allowMultiline: false })
    .replace(/\s+/g, " ")
    .trim();
  if (!cleaned) return fallback;
  const limit = Math.max(1, Math.floor(Number(maxCodePoints) || 1));
  if (countCodePoints(cleaned) <= limit) return cleaned;
  if (limit === 1) return "…";
  const prefix = sliceCodePoints(cleaned, limit - 1).trimEnd();
  return prefix ? `${prefix}…` : "…";
}

/**
 * Normalizes and shortens a highlighted selection by Unicode code points (C12).
 * Returns `null` when empty after trimming.
 */
export function normalizeSelectionText(raw, maxCodePoints = KNOWLEDGE_VIEW_LIMITS.selectionMaxChars) {
  const cleaned = cleanKnowledgeViewText(raw, { allowMultiline: true }).trim();
  if (!cleaned) return null;
  const rawCount = countCodePoints(cleaned);
  const limit = Math.max(1, Math.floor(Number(maxCodePoints) || KNOWLEDGE_VIEW_LIMITS.selectionMaxChars));
  const shortened = rawCount > limit;
  const text = shortened ? sliceCodePoints(cleaned, limit) : cleaned;
  const boundedTextCount = countCodePoints(text);
  const charCount = Math.min(
    KNOWLEDGE_VIEW_LIMITS.selectionCharCountMax,
    Math.max(boundedTextCount, rawCount),
  );
  return {
    text,
    charCount,
    shortened,
  };
}
