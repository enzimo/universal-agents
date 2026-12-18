/**
 * Table-of-contents heading extraction with stable deduplicated slugs.
 */

import { slugify } from "./wikilinks.mjs";

/**
 * Extracts plain heading text from a markdown-it inline token's children.
 */
export function inlineTokenPlainText(inlineToken) {
  if (!inlineToken || !Array.isArray(inlineToken.children)) {
    return String(inlineToken?.content ?? "").trim();
  }
  const parts = [];
  for (const child of inlineToken.children) {
    if (child.type === "text" || child.type === "code_inline") {
      parts.push(child.content);
    } else if (child.type === "wikilink") {
      parts.push(child.meta?.label || child.meta?.target || child.content);
    } else if (child.type === "math_inline") {
      parts.push(child.content);
    } else if (child.type === "softbreak" || child.type === "hardbreak") {
      parts.push(" ");
    }
  }
  return parts.join("").replace(/\s+/g, " ").trim();
}

/**
 * Extracts `{ level, text, slug }` entries from a markdown-it token stream and
 * annotates each `heading_open` token's `meta.headingSlug` so the reader and
 * sticky TOC always agree on anchor targets.
 */
export function extractTocFromTokens(tokens) {
  const entries = [];
  const used = new Set();
  for (let idx = 0; idx < tokens.length; idx += 1) {
    const tok = tokens[idx];
    if (tok.type !== "heading_open") continue;
    const level = Number(tok.tag.slice(1)) || 1;
    const next = tokens[idx + 1];
    const headingText = next && next.type === "inline" ? inlineTokenPlainText(next) : "";
    const base = slugify(headingText) || `heading-${entries.length + 1}`;
    let slug = base;
    if (used.has(slug)) {
      let suffix = 2;
      while (used.has(`${base}-${suffix}`)) suffix += 1;
      slug = `${base}-${suffix}`;
    }
    used.add(slug);
    tok.meta = { ...(tok.meta || {}), headingSlug: slug };
    entries.push({ level, text: headingText, slug });
  }
  return entries;
}
