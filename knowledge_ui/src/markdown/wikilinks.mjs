/**
 * Wikilink slugification, target resolution, and table-row pipe protection.
 *
 * Matches knowledge_base/text.py and knowledge_base/export_links.py so Python
 * and JavaScript resolve `[[target]]`, `[[target|label]]`, `[[team/slug]]`,
 * free-text titles, and table-escaped pipes identically (verified against the
 * shared fixture tests/fixtures/knowledge_wikilinks.json).
 */

export const SLUG_MAX_CHARS = 80;
export const VALID_SPACES = Object.freeze(new Set(["team", "personal"]));

// Accepts both `[[target|label]]` and Obsidian's table-escaped `[[target\|label]]`.
export const WIKILINK_RE = /\[\[([^\[\]|\r\n]{1,200}?)(?:(\\?)\|([^\[\]\r\n]{0,200}))?\]\]/g;
const WIKILINK_AT_START_RE = /^\[\[([^\[\]|\r\n]{1,200}?)(?:(\\?)\|([^\[\]\r\n]{0,200}))?\]\]/;
const SLUG_SEPARATORS_RE = /[^a-z0-9]+/g;
const NON_ASCII_RE = /[^\x00-\x7f]/g;
const UNESCAPED_PIPE_RE = /(?<!\\)\|/g;

/**
 * Normalizes a page name or heading into a lowercase ASCII hyphenated slug,
 * matching knowledge_base.text.slugify.
 */
export function slugify(value) {
  const normalized = String(value ?? "")
    .normalize("NFKD")
    .replace(NON_ASCII_RE, "")
    .toLowerCase();
  const slug = normalized.replace(SLUG_SEPARATORS_RE, "-").replace(/^-+|-+$/g, "");
  return slug.slice(0, SLUG_MAX_CHARS).replace(/^-+|-+$/g, "");
}

/**
 * Returns true when `text` has an odd number of immediately preceding `\` chars
 * right before index `pos`.
 */
export function hasOddPrecedingBackslashes(text, pos) {
  let count = 0;
  let idx = pos - 1;
  while (idx >= 0 && text[idx] === "\\") {
    count += 1;
    idx -= 1;
  }
  return (count % 2) === 1;
}

/**
 * Matches a wikilink starting at `pos` in `src` (returning regex match or null).
 */
export function matchWikilinkAt(src, pos) {
  if (src[pos] !== "[" || src[pos + 1] !== "[") return null;
  if (hasOddPrecedingBackslashes(src, pos)) return null;
  return WIKILINK_AT_START_RE.exec(src.slice(pos));
}

/**
 * Resolves one `[[rawTarget|rawLabel]]` using knowledge_base.text space and
 * slug rules. Returns null when the target is invalid or a team page tries to
 * point into personal space.
 */
export function parseWikilinkParts(
  sourceSpace,
  rawTarget,
  rawLabel = null,
  { raw = "", pipeEscaped = false } = {},
) {
  const written = String(rawTarget ?? "").trim();
  if (!written) return null;
  let targetSpace;
  let targetSlug;
  const slashIndex = written.indexOf("/");
  if (slashIndex !== -1) {
    const spacePart = written.slice(0, slashIndex);
    const rest = written.slice(slashIndex + 1);
    const spaceSlug = slugify(spacePart);
    if (!VALID_SPACES.has(spaceSlug)) return null;
    targetSpace = spaceSlug;
    targetSlug = slugify(rest);
  } else {
    targetSpace = sourceSpace;
    targetSlug = slugify(written);
  }
  if (!targetSlug) return null;
  if (targetSpace === "personal" && sourceSpace === "team") return null;
  const cleanedLabel = rawLabel !== null && rawLabel !== undefined
    ? String(rawLabel).replace(/\\\|/g, "|").trim()
    : "";
  const label = cleanedLabel || written;
  const computedRaw = raw || (
    rawLabel !== null && rawLabel !== undefined
      ? `[[${rawTarget}${pipeEscaped ? "\\|" : "|"}${rawLabel}]]`
      : `[[${rawTarget}]]`
  );
  return {
    raw: computedRaw,
    rawTarget: written,
    label,
    targetSpace,
    targetSlug,
    pipeEscaped: Boolean(pipeEscaped),
  };
}

/**
 * Matches Python `knowledge_base/export_links.py:find_inline_math_end`.
 */
export function findInlineMathEnd(src, start, posMax) {
  let end = start;
  while (end < posMax) {
    const ch = src[end];
    if (ch === "\n" || ch === "\r") return -1;
    if (ch === "$" && !hasOddPrecedingBackslashes(src, end)) {
      if (src[end - 1] === " " || src[end - 1] === "\t") return -1;
      // Standard Pandoc/KaTeX guard so currency amounts like "$5-$10" stay plain text.
      if (end + 1 < posMax && src[end + 1] >= "0" && src[end + 1] <= "9") return -1;
      return end;
    }
    end += 1;
  }
  return -1;
}

/**
 * Matches Python `knowledge_base/export_links.py:match_inline_math_end`.
 */
export function matchInlineMathEnd(src, pos, posMax) {
  if (src[pos] !== "$" || hasOddPrecedingBackslashes(src, pos)) return -1;
  if (pos + 1 >= posMax) return -1;
  const nextCh = src[pos + 1];
  if (nextCh === "$" || nextCh === " " || nextCh === "\t" || nextCh === "\n" || nextCh === "\r") {
    return -1;
  }
  const end = findInlineMathEnd(src, pos + 1, posMax);
  if (end === -1 || end === pos + 1) return -1;
  return end;
}

function findExactClosingBackticks(line, start, delimLen) {
  const len = line.length;
  let scan = start;
  while (scan < len) {
    const idx = line.indexOf("`", scan);
    if (idx === -1) return -1;
    let end = idx + 1;
    while (end < len && line[end] === "`") end += 1;
    if (end - idx === delimLen) return idx;
    scan = end;
  }
  return -1;
}

function splitTableRowCells(row) {
  const cells = [];
  let start = 0;
  let pos = 0;
  const len = row.length;
  while (pos < len) {
    const ch = row[pos];
    if (ch === "[" && row[pos + 1] === "[") {
      const match = matchWikilinkAt(row, pos);
      if (match) {
        pos += match[0].length;
        continue;
      }
    }
    // GFM / markdown-it treats '|' in a table row as escaped whenever immediately preceded by '\'.
    if (ch === "|" && (pos === 0 || row[pos - 1] !== "\\")) {
      cells.push(row.slice(start, pos));
      start = pos + 1;
    }
    pos += 1;
  }
  cells.push(row.slice(start));
  return cells;
}

function escapeWikilinkPipesInCell(cell) {
  if (!cell.includes("[[") || !cell.includes("|")) return cell;
  let out = "";
  let pos = 0;
  const len = cell.length;
  while (pos < len) {
    const ch = cell[pos];
    if (ch === "`" && !hasOddPrecedingBackslashes(cell, pos)) {
      let tickEnd = pos;
      while (tickEnd < len && cell[tickEnd] === "`") tickEnd += 1;
      const delimLen = tickEnd - pos;
      const close = findExactClosingBackticks(cell, tickEnd, delimLen);
      if (close !== -1) {
        out += cell.slice(pos, close + delimLen);
        pos = close + delimLen;
        continue;
      }
      out += cell.slice(pos, tickEnd);
      pos = tickEnd;
      continue;
    }
    if (ch === "$") {
      const mathEnd = matchInlineMathEnd(cell, pos, len);
      if (mathEnd !== -1) {
        out += cell.slice(pos, mathEnd + 1);
        pos = mathEnd + 1;
        continue;
      }
    }
    if (ch === "[" && cell[pos + 1] === "[") {
      const match = matchWikilinkAt(cell, pos);
      if (match) {
        const [, target, , label] = match;
        if (label !== undefined) {
          const safeLabel = label.replace(UNESCAPED_PIPE_RE, "\\|");
          out += `[[${target}\\|${safeLabel}]]`;
        } else {
          out += match[0];
        }
        pos += match[0].length;
        continue;
      }
    }
    out += ch;
    pos += 1;
  }
  return out;
}

/**
 * Escapes unescaped `|` inside `[[target|label]]` per GFM table cell
 * (outside inline code and math spans) so stray backticks in one cell never
 * mask wikilinks in another cell and markdown-it keeps each cell intact.
 */
export function escapeWikilinkPipesInLine(line) {
  if (!line.includes("[[") || !line.includes("|")) return line;
  return splitTableRowCells(line).map(escapeWikilinkPipesInCell).join("|");
}
