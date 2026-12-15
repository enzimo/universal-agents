/**
 * Deterministic bidirectional Markdown <-> TipTap/ProseMirror JSON codec,
 * per-block source preservation, and fidelity guard (C01, C02, C03, C55, C56).
 *
 * Uses the single shared `markdown-it` tokenizer from `parser.mjs` and the
 * shared URL allowlist from `urls.mjs`.
 *
 * Key guarantees:
 * - Editor-to-Markdown serialization escapes plain text and block-start
 *   markers, writes inline marks as coalesced runs (moving leading/trailing
 *   whitespace outside emphasis delimiters), formats links and table cells
 *   safely, and throws `CodecSerializationError` instead of silently dropping
 *   unknown nodes/marks or unrepresentable constructs (C55).
 * - Visual editor open/save preserves each untouched top-level block's exact
 *   original lines, inter-block blank lines, and line endings (`\r\n` vs `\n`),
 *   isolates single non-round-tripping blocks into opaque `rawMarkdownBlock`
 *   nodes, and falls back to Raw Markdown for cross-block constructs (reference
 *   definitions, mixed line endings, unsafe links, or 100%-raw pages) (C01, C56).
 */

import {
  MARKDOWN_MAX_NESTING,
  blockContainsDisallowedLink,
  blockContainsRawHtml,
  markdownParser,
  tokenizeMarkdown,
} from "./parser.mjs";
import { isSafeLinkHref } from "./urls.mjs";
import { escapeWikilinkPipesInLine, hasOddPrecedingBackslashes, matchInlineMathEnd } from "./wikilinks.mjs";

const ALIGN_STYLE_RE = /text-align\s*:\s*(left|center|right)/i;
const ASCII_PUNCT_RE = /^[!"#$%&'()*+,\-./:;<=>?@[\\\]^_`{|}~]$/;
const HTML_ENTITY_RE = /&(?:#\d{1,7};|#[xX][0-9a-fA-F]{1,6};|[A-Za-z][A-Za-z0-9]{1,31};)/g;
const AUTOLINK_RE = /<(?:[a-zA-Z][a-zA-Z0-9+.-]{1,31}:[^\s<>]*|[a-zA-Z0-9.!#$%&'*+/=?^_`{|}~-]+@[a-zA-Z0-9-]+(?:\.[a-zA-Z0-9-]+)*)>/g;
const WIKILINK_FORBIDDEN_RE = /[\[\]\r\n]/;

const EMPHASIS_MARKS = new Set(["bold", "italic", "strike"]);
const CANONICAL_MARK_ORDER = Object.freeze({ link: 0, strike: 1, bold: 2, italic: 3 });
const EMPTY_PARAGRAPH_DROPPING_CONTAINERS = Object.freeze(new Set([
  "doc",
  "blockquote",
  "callout",
  "listItem",
  "taskItem",
  "footnoteDefinition",
]));

function trimEndChars(text, includeNewline = false) {
  let end = text.length;
  while (end > 0) {
    const ch = text.charCodeAt(end - 1);
    if (ch === 32 || ch === 9 || (includeNewline && ch === 10)) {
      end -= 1;
    } else {
      break;
    }
  }
  return end === text.length ? text : text.slice(0, end);
}

function trimStartChars(text, includeNewline = false) {
  let start = 0;
  while (start < text.length) {
    const ch = text.charCodeAt(start);
    if (ch === 32 || ch === 9 || (includeNewline && ch === 10)) {
      start += 1;
    } else {
      break;
    }
  }
  return start === 0 ? text : text.slice(start);
}

function isOnlySpacesOrTabs(text) {
  if (!text) return false;
  for (let i = 0; i < text.length; i += 1) {
    const ch = text.charCodeAt(i);
    if (ch !== 32 && ch !== 9) return false;
  }
  return true;
}

function isUnicodeWsCode(code) {
  return markdownParser.utils.isWhiteSpace(code);
}

function isOnlyUnicodeWs(text) {
  if (!text) return false;
  for (let i = 0; i < text.length; i += 1) {
    if (!isUnicodeWsCode(text.charCodeAt(i))) return false;
  }
  return true;
}

function trimStartUnicodeWs(text) {
  let start = 0;
  while (start < text.length && isUnicodeWsCode(text.charCodeAt(start))) {
    start += 1;
  }
  return start === 0 ? text : text.slice(start);
}

function trimEndUnicodeWs(text) {
  let end = text.length;
  while (end > 0 && isUnicodeWsCode(text.charCodeAt(end - 1))) {
    end -= 1;
  }
  return end === text.length ? text : text.slice(0, end);
}

function splitByUnicodeWs(text) {
  const chunks = [];
  let start = 0;
  while (start < text.length) {
    const isWs = isUnicodeWsCode(text.charCodeAt(start));
    let end = start + 1;
    while (end < text.length && isUnicodeWsCode(text.charCodeAt(end)) === isWs) {
      end += 1;
    }
    chunks.push({ text: text.slice(start, end), isWs });
    start = end;
  }
  return chunks;
}

function trimSpacesAroundNewlines(text) {
  const parts = text.split("\n");
  for (let i = 0; i < parts.length; i += 1) {
    if (i > 0) parts[i] = trimStartChars(parts[i], false);
    if (i + 1 < parts.length) parts[i] = trimEndChars(parts[i], false);
  }
  return parts.join("\n");
}

function escapeTrailingHeadingHashes(rendered) {
  let hashEnd = rendered.length;
  while (hashEnd > 0) {
    const ch = rendered.charCodeAt(hashEnd - 1);
    if (ch === 32 || ch === 9) hashEnd -= 1;
    else break;
  }
  let hashStart = hashEnd;
  while (hashStart > 0 && rendered.charCodeAt(hashStart - 1) === 35) {
    hashStart -= 1;
  }
  if (hashStart < hashEnd && hashStart > 0) {
    const before = rendered.charCodeAt(hashStart - 1);
    if (before === 32 || before === 9) {
      return `${rendered.slice(0, hashStart)}\\${rendered.slice(hashStart)}`;
    }
  }
  return rendered;
}

export const KNOWN_BLOCK_TYPES = Object.freeze(new Set([
  "doc",
  "heading",
  "paragraph",
  "horizontalRule",
  "blockquote",
  "callout",
  "bulletList",
  "orderedList",
  "taskList",
  "listItem",
  "taskItem",
  "table",
  "tableRow",
  "tableHeader",
  "tableCell",
  "codeBlock",
  "mermaidBlock",
  "mathBlock",
  "footnoteDefinition",
  "rawMarkdownBlock",
]));

export const KNOWN_INLINE_TYPES = Object.freeze(new Set([
  "text",
  "hardBreak",
  "softBreak",
  "wikilink",
  "mathInline",
  "footnoteRef",
]));

export const KNOWN_MARK_TYPES = Object.freeze(new Set([
  "bold",
  "italic",
  "strike",
  "code",
  "link",
]));

// Canonical serialized attributes per node and mark type (C60).
// Shared with the TipTap editor schema so default/UI-only editor attributes
// (e.g. TipTap's `orderedList.type`, `link.target`/`rel`/`class`, `colwidth`)
// never break untouched-block snapshots or save-time equivalence checks.
export const KNOWN_NODE_ATTRS = Object.freeze({
  doc: Object.freeze([]),
  heading: Object.freeze(["level"]),
  paragraph: Object.freeze([]),
  horizontalRule: Object.freeze([]),
  blockquote: Object.freeze([]),
  callout: Object.freeze(["calloutType", "title"]),
  bulletList: Object.freeze(["tight", "marker"]),
  orderedList: Object.freeze(["start", "tight", "delimiter"]),
  taskList: Object.freeze(["tight", "marker"]),
  listItem: Object.freeze([]),
  taskItem: Object.freeze(["checked"]),
  table: Object.freeze([]),
  tableRow: Object.freeze([]),
  tableHeader: Object.freeze(["align"]),
  tableCell: Object.freeze(["align"]),
  codeBlock: Object.freeze(["language"]),
  mermaidBlock: Object.freeze(["source"]),
  mathBlock: Object.freeze(["tex", "singleLine"]),
  footnoteDefinition: Object.freeze(["id"]),
  rawMarkdownBlock: Object.freeze(["raw"]),
  text: Object.freeze([]),
  hardBreak: Object.freeze([]),
  softBreak: Object.freeze([]),
  wikilink: Object.freeze(["target", "label", "pipeEscaped"]),
  mathInline: Object.freeze(["tex"]),
  footnoteRef: Object.freeze(["id"]),
});

export const KNOWN_MARK_ATTRS = Object.freeze({
  bold: Object.freeze([]),
  italic: Object.freeze([]),
  strike: Object.freeze([]),
  code: Object.freeze([]),
  link: Object.freeze(["href", "title"]),
});

/**
 * Raised when a TipTap/ProseMirror document contains an unknown node/mark or
 * an unrepresentable construct that would otherwise be silently dropped or
 * corrupted on save (C55).
 */
export class CodecSerializationError extends Error {
  constructor(message, { code = "UNSUPPORTED_CONSTRUCT", nodeType = null, markType = null } = {}) {
    super(message);
    this.name = "CodecSerializationError";
    this.code = code;
    this.nodeType = nodeType;
    this.markType = markType;
  }
}

function detectLineEndings(source) {
  let hasCRLF = false;
  let hasLF = false;
  let hasCR = false;
  for (let idx = 0; idx < source.length; idx += 1) {
    const ch = source[idx];
    if (ch === "\r") {
      if (source[idx + 1] === "\n") {
        hasCRLF = true;
        idx += 1;
      } else {
        hasCR = true;
      }
    } else if (ch === "\n") {
      hasLF = true;
    }
  }
  const mixed = hasCR || (hasCRLF && hasLF);
  return {
    lineEnding: hasCRLF && !hasLF && !hasCR ? "\r\n" : "\n",
    mixed,
  };
}

function splitSourceLines(source) {
  return String(source ?? "").replace(/\r\n?/g, "\n").split("\n");
}

function sliceLines(lines, map) {
  if (!Array.isArray(map) || map.length < 2) return "";
  const start = Math.max(0, map[0]);
  const end = Math.min(lines.length, map[1]);
  return lines.slice(start, end).join("\n");
}

function cloneMarks(marks) {
  return marks.map(mark => (mark.attrs ? { type: mark.type, attrs: { ...mark.attrs } } : { type: mark.type }));
}

function pushSoftBreakNode(out, marks) {
  const outerMarks = marks.filter(m => m.type !== "code");
  out.push(outerMarks.length > 0 ? { type: "softBreak", marks: cloneMarks(outerMarks) } : { type: "softBreak" });
}

function pushTextNode(out, text, marks) {
  if (!text) return;
  const hasCode = marks.some(m => m.type === "code");
  if (hasCode) {
    const cleaned = text.replace(/\r?\n/g, " ");
    if (!cleaned) return;
    out.push({ type: "text", text: cleaned, marks: cloneMarks(marks) });
    return;
  }
  if (!/[\r\n]/.test(text)) {
    const node = marks.length > 0 ? { type: "text", text, marks: cloneMarks(marks) } : { type: "text", text };
    out.push(node);
    return;
  }
  // Never emit literal newline characters inside ProseMirror text nodes (C78);
  // represent source line breaks as explicit `softBreak` inline atom nodes.
  const parts = text.split(/\r?\n/);
  for (let i = 0; i < parts.length; i += 1) {
    if (i > 0) pushSoftBreakNode(out, marks);
    if (parts[i]) {
      const node = marks.length > 0 ? { type: "text", text: parts[i], marks: cloneMarks(marks) } : { type: "text", text: parts[i] };
      out.push(node);
    }
  }
}

function parseCellAlign(token) {
  const style = token.attrGet("style") || "";
  const match = ALIGN_STYLE_RE.exec(style);
  return match ? match[1].toLowerCase() : null;
}

function resolvePipeEscapedForLine(sourceLines, lineIndex, meta) {
  if (meta.rawLabel === null || meta.rawLabel === undefined) return false;
  if (lineIndex !== null && lineIndex >= 0 && lineIndex < sourceLines.length) {
    const originalLine = sourceLines[lineIndex] || "";
    if (originalLine.includes(`[[${meta.target}\\|`)) return true;
    if (originalLine.includes(`[[${meta.target}|`)) return false;
  }
  return Boolean(meta.pipeEscaped);
}

function convertInlineChildren(children, ctx, lineIndex) {
  const nodes = [];
  const activeMarks = [];
  const linkOpenStack = [];
  if (!Array.isArray(children)) return nodes;

  for (const child of children) {
    switch (child.type) {
      case "text":
        pushTextNode(nodes, child.content, activeMarks);
        break;
      case "code_inline": {
        const marks = [...activeMarks, { type: "code" }];
        pushTextNode(nodes, child.content, marks);
        break;
      }
      case "softbreak":
        pushSoftBreakNode(nodes, activeMarks);
        break;
      case "hardbreak":
        nodes.push({ type: "hardBreak" });
        break;
      case "strong_open":
        activeMarks.push({ type: "bold" });
        break;
      case "strong_close":
        popMark(activeMarks, "bold");
        break;
      case "em_open":
        activeMarks.push({ type: "italic" });
        break;
      case "em_close":
        popMark(activeMarks, "italic");
        break;
      case "s_open":
        activeMarks.push({ type: "strike" });
        break;
      case "s_close":
        popMark(activeMarks, "strike");
        break;
      case "link_open": {
        const href = child.attrGet("href") || "";
        const title = child.attrGet("title") || null;
        if (isSafeLinkHref(href)) {
          activeMarks.push({ type: "link", attrs: { href, title } });
          linkOpenStack.push(true);
        } else {
          // Unsafe or empty scheme (e.g. javascript:, data:, empty) is never emitted as a mark (C03, C60).
          linkOpenStack.push(false);
          ctx.strippedUnsafeLinks += 1;
        }
        break;
      }
      case "link_close": {
        if (linkOpenStack.pop()) {
          popMark(activeMarks, "link");
        }
        break;
      }
      case "wikilink": {
        const meta = child.meta || {};
        const pipeEscaped = resolvePipeEscapedForLine(
          ctx.sourceLines,
          lineIndex,
          meta,
        );
        nodes.push({
          type: "wikilink",
          attrs: {
            target: meta.target || "",
            label: meta.rawLabel !== null && meta.rawLabel !== undefined ? meta.label : null,
            pipeEscaped,
          },
        });
        break;
      }
      case "math_inline":
        nodes.push({ type: "mathInline", attrs: { tex: child.content } });
        break;
      case "footnote_ref":
        nodes.push({ type: "footnoteRef", attrs: { id: child.meta?.id || child.content } });
        break;
      case "image": {
        ctx.unmodeledConstructs.add("images");
        const alt = child.content || "";
        if (alt) pushTextNode(nodes, alt, activeMarks);
        break;
      }
      case "html_inline": {
        ctx.unmodeledConstructs.add("raw HTML");
        if (child.content) pushTextNode(nodes, child.content, activeMarks);
        break;
      }
      default:
        if (child.content) pushTextNode(nodes, child.content, activeMarks);
        break;
    }
  }
  return nodes;
}

function popMark(stack, type) {
  for (let idx = stack.length - 1; idx >= 0; idx -= 1) {
    if (stack[idx].type === type) {
      stack.splice(idx, 1);
      return;
    }
  }
}

function findCloseIndex(tokens, openIndex, openType, closeType) {
  let depth = 0;
  for (let idx = openIndex; idx < tokens.length; idx += 1) {
    if (tokens[idx].type === openType) depth += 1;
    else if (tokens[idx].type === closeType) {
      depth -= 1;
      if (depth === 0) return idx;
    }
  }
  return tokens.length - 1;
}

function isListTight(tokens, openIndex, closeIndex) {
  let depth = 0;
  for (let idx = openIndex + 1; idx < closeIndex; idx += 1) {
    const tok = tokens[idx];
    if (tok.type === "bullet_list_open" || tok.type === "ordered_list_open") depth += 1;
    else if (tok.type === "bullet_list_close" || tok.type === "ordered_list_close") depth -= 1;
    else if (depth === 0 && tok.type === "paragraph_open") {
      return Boolean(tok.hidden);
    }
  }
  return true;
}

function countTableRowCells(rawLine) {
  let line = escapeWikilinkPipesInLine(String(rawLine ?? "")).trim();
  while (line.startsWith(">")) {
    line = line.slice(1).trimStart();
  }
  const result = [];
  let pos = 0;
  const max = line.length;
  let isEscaped = false;
  let lastPos = 0;
  let current = "";
  while (pos < max) {
    const ch = line.charCodeAt(pos);
    if (ch === 0x7c) {
      if (!isEscaped) {
        result.push(current + line.substring(lastPos, pos));
        current = "";
        lastPos = pos + 1;
      } else {
        current += line.substring(lastPos, pos - 1);
        lastPos = pos;
      }
    }
    isEscaped = ch === 0x5c ? !isEscaped : false;
    pos += 1;
  }
  result.push(current + line.substring(lastPos));
  if (result.length > 0 && result[0] === "") result.shift();
  if (result.length > 0 && result[result.length - 1] === "") result.pop();
  return result.length;
}

function parseTableTokens(tokens, start, end, ctx) {
  const rows = [];
  const rowLines = [];
  let idx = start + 1;
  while (idx < end) {
    const tok = tokens[idx];
    if (tok.type === "tr_open") {
      const trClose = findCloseIndex(tokens, idx, "tr_open", "tr_close");
      const rowLine = tok.map ? tok.map[0] : null;
      const cells = [];
      let cellIdx = idx + 1;
      while (cellIdx < trClose) {
        const cellTok = tokens[cellIdx];
        if (cellTok.type === "th_open" || cellTok.type === "td_open") {
          const closeType = cellTok.type === "th_open" ? "th_close" : "td_close";
          const cellClose = findCloseIndex(tokens, cellIdx, cellTok.type, closeType);
          const inlineTok = tokens[cellIdx + 1];
          const inlineContent = inlineTok && inlineTok.type === "inline"
            ? convertInlineChildren(inlineTok.children, ctx, rowLine)
            : [];
          cells.push({
            type: cellTok.type === "th_open" ? "tableHeader" : "tableCell",
            attrs: { align: parseCellAlign(cellTok) },
            content: [{ type: "paragraph", content: inlineContent }],
          });
          cellIdx = cellClose + 1;
          continue;
        }
        cellIdx += 1;
      }
      rows.push({ type: "tableRow", content: cells });
      rowLines.push(rowLine);
      idx = trClose + 1;
      continue;
    }
    idx += 1;
  }
  const headerColCount = rows[0]?.content.length ?? 0;
  if (headerColCount > 0 && Array.isArray(ctx.sourceLines)) {
    for (const rowLine of rowLines) {
      if (rowLine !== null && rowLine >= 0 && rowLine < ctx.sourceLines.length) {
        const rawCellCount = countTableRowCells(ctx.sourceLines[rowLine]);
        if (rawCellCount !== headerColCount) {
          ctx.unmodeledConstructs.add("jagged table");
          break;
        }
      }
    }
  }
  return { type: "table", content: rows };
}

function parseOneBlock(tokens, idx, ctx) {
  const tok = tokens[idx];
  if (typeof tok.level === "number" && tok.level >= MARKDOWN_MAX_NESTING - 1) {
    ctx.unmodeledConstructs.add("deeply nested blocks");
  }
  switch (tok.type) {
    case "heading_open": {
      const closeIdx = findCloseIndex(tokens, idx, "heading_open", "heading_close");
      const level = Number(tok.tag.slice(1)) || 1;
      const inlineTok = tokens[idx + 1];
      const lineIndex = tok.map ? tok.map[0] : null;
      const content = inlineTok && inlineTok.type === "inline"
        ? convertInlineChildren(inlineTok.children, ctx, lineIndex)
        : [];
      return {
        node: { type: "heading", attrs: { level }, content },
        nextIdx: closeIdx + 1,
        map: tok.map,
      };
    }
    case "paragraph_open": {
      const closeIdx = findCloseIndex(tokens, idx, "paragraph_open", "paragraph_close");
      const inlineTok = tokens[idx + 1];
      const lineIndex = tok.map ? tok.map[0] : null;
      const content = inlineTok && inlineTok.type === "inline"
        ? convertInlineChildren(inlineTok.children, ctx, lineIndex)
        : [];
      return {
        node: { type: "paragraph", content },
        nextIdx: closeIdx + 1,
        map: tok.map,
      };
    }
    case "blockquote_open": {
      const closeIdx = findCloseIndex(tokens, idx, "blockquote_open", "blockquote_close");
      const content = parseBlockRange(tokens, idx + 1, closeIdx, ctx);
      return {
        node: { type: "blockquote", content },
        nextIdx: closeIdx + 1,
        map: tok.map,
      };
    }
    case "callout_open": {
      const closeIdx = findCloseIndex(tokens, idx, "callout_open", "callout_close");
      const content = parseBlockRange(tokens, idx + 1, closeIdx, ctx);
      return {
        node: {
          type: "callout",
          attrs: {
            calloutType: tok.meta?.calloutType || "note",
            title: tok.meta?.title || "",
          },
          content,
        },
        nextIdx: closeIdx + 1,
        map: tok.map,
      };
    }
    case "bullet_list_open": {
      const closeIdx = findCloseIndex(tokens, idx, "bullet_list_open", "bullet_list_close");
      const isTaskList = Boolean(tok.meta?.isTaskList);
      const tight = isListTight(tokens, idx, closeIdx);
      const marker = tok.markup === "*" || tok.markup === "+" ? tok.markup : "-";
      const items = parseListItems(tokens, idx + 1, closeIdx, isTaskList, ctx);
      const attrs = marker === "-" ? { tight } : { tight, marker };
      return {
        node: {
          type: isTaskList ? "taskList" : "bulletList",
          attrs,
          content: items,
        },
        nextIdx: closeIdx + 1,
        map: tok.map,
      };
    }
    case "ordered_list_open": {
      const closeIdx = findCloseIndex(tokens, idx, "ordered_list_open", "ordered_list_close");
      const startAttr = Number(tok.attrGet("start") || 1);
      const tight = isListTight(tokens, idx, closeIdx);
      const delimiter = tok.markup === ")" ? ")" : ".";
      const items = parseListItems(tokens, idx + 1, closeIdx, false, ctx);
      const attrs = {
        start: Number.isFinite(startAttr) ? startAttr : 1,
        tight,
        ...(delimiter === ")" ? { delimiter } : {}),
      };
      return {
        node: {
          type: "orderedList",
          attrs,
          content: items,
        },
        nextIdx: closeIdx + 1,
        map: tok.map,
      };
    }
    case "table_open": {
      const closeIdx = findCloseIndex(tokens, idx, "table_open", "table_close");
      return {
        node: parseTableTokens(tokens, idx, closeIdx, ctx),
        nextIdx: closeIdx + 1,
        map: tok.map,
      };
    }
    case "fence": {
      const info = (tok.info || "").trim();
      const firstWord = info.split(/\s+/)[0] || "";
      const rawCode = tok.content.endsWith("\n") ? tok.content.slice(0, -1) : tok.content;
      if (firstWord.toLowerCase() === "mermaid" && firstWord === info) {
        return {
          node: { type: "mermaidBlock", attrs: { source: rawCode } },
          nextIdx: idx + 1,
          map: tok.map,
        };
      }
      return {
        node: {
          type: "codeBlock",
          attrs: { language: info },
          content: rawCode ? [{ type: "text", text: rawCode }] : [],
        },
        nextIdx: idx + 1,
        map: tok.map,
      };
    }
    case "math_block": {
      return {
        node: {
          type: "mathBlock",
          attrs: { tex: tok.content, singleLine: Boolean(tok.meta?.singleLine) },
        },
        nextIdx: idx + 1,
        map: tok.map,
      };
    }
    case "footnote_def_open": {
      const closeIdx = findCloseIndex(tokens, idx, "footnote_def_open", "footnote_def_close");
      const inlineTok = tokens[idx + 1];
      const lineIndex = tok.map ? tok.map[0] : null;
      const content = inlineTok && inlineTok.type === "inline"
        ? convertInlineChildren(inlineTok.children, ctx, lineIndex)
        : [];
      return {
        node: {
          type: "footnoteDefinition",
          attrs: { id: tok.meta?.id || "1" },
          content: [{ type: "paragraph", content }],
        },
        nextIdx: closeIdx + 1,
        map: tok.map,
      };
    }
    case "hr":
      return { node: { type: "horizontalRule" }, nextIdx: idx + 1, map: tok.map };
    case "code_block":
    case "html_block": {
      // Preserve unmodeled blocks (indented code blocks, raw HTML blocks) verbatim (C01).
      const raw = sliceLines(ctx.sourceLines, tok.map);
      ctx.preservedRawBlocks += 1;
      return { node: { type: "rawMarkdownBlock", attrs: { raw } }, nextIdx: idx + 1, map: tok.map };
    }
    default: {
      if (tok.map) {
        const raw = sliceLines(ctx.sourceLines, tok.map);
        if (raw.trim()) {
          ctx.preservedRawBlocks += 1;
          return { node: { type: "rawMarkdownBlock", attrs: { raw } }, nextIdx: idx + 1, map: tok.map };
        }
      }
      return { node: null, nextIdx: idx + 1, map: tok.map };
    }
  }
}

function parseBlockRange(tokens, start, end, ctx) {
  const blocks = [];
  let idx = start;
  while (idx < end) {
    const parsed = parseOneBlock(tokens, idx, ctx);
    if (parsed.node) blocks.push(parsed.node);
    idx = parsed.nextIdx;
  }
  return blocks;
}

function parseListItems(tokens, start, end, isTaskList, ctx) {
  const items = [];
  let idx = start;
  while (idx < end) {
    const tok = tokens[idx];
    if (tok.type === "list_item_open") {
      const closeIdx = findCloseIndex(tokens, idx, "list_item_open", "list_item_close");
      let content = parseBlockRange(tokens, idx + 1, closeIdx, ctx);
      // Empty list items (`-` or `- [ ]`) map to one empty paragraph so ProseMirror schemas stay valid (C55).
      if (content.length === 0) {
        content = [{ type: "paragraph", content: [] }];
      }
      if (isTaskList) {
        items.push({
          type: "taskItem",
          attrs: { checked: Boolean(tok.meta?.checked) },
          content,
        });
      } else {
        items.push({ type: "listItem", content });
      }
      idx = closeIdx + 1;
      continue;
    }
    idx += 1;
  }
  return items;
}

/**
 * Parses canonical or general UA Markdown into a TipTap/ProseMirror JSON doc.
 */
export function parseMarkdownToDoc(markdown) {
  const source = String(markdown ?? "");
  const env = {};
  const { tokens, protectedLines } = tokenizeMarkdown(source, env);
  const sourceLines = splitSourceLines(source);
  const ctx = {
    sourceLines,
    protectedLines,
    preservedRawBlocks: 0,
    strippedUnsafeLinks: 0,
    unmodeledConstructs: new Set(),
  };
  const content = parseBlockRange(tokens, 0, tokens.length, ctx);
  return { type: "doc", content };
}

/* -------------------------------------------------------------------------- */
/*  Editor-to-Markdown serialization (C55)                                    */
/* -------------------------------------------------------------------------- */

function serializeCodeSpan(text) {
  const runs = text.match(/`+/g) || [];
  let tickCount = 1;
  while (runs.includes("`".repeat(tickCount))) tickCount += 1;
  const delim = "`".repeat(tickCount);
  const needsSpace =
    text.startsWith("`") ||
    text.endsWith("`") ||
    (text.startsWith(" ") && text.endsWith(" ") && text.trim().length > 0);
  return needsSpace ? `${delim} ${text} ${delim}` : `${delim}${text}${delim}`;
}

function escapeTableCellPipes(text) {
  return text.replace(/(?<!\\)\|/g, "\\|");
}

function hasUnbalancedParens(text) {
  let depth = 0;
  for (let idx = 0; idx < text.length; idx += 1) {
    const ch = text[idx];
    if (ch === "(") depth += 1;
    else if (ch === ")") {
      depth -= 1;
      if (depth < 0) return true;
    }
  }
  return depth !== 0;
}

function formatLinkDestination(href) {
  const safeHref = markdownParser.normalizeLink(String(href ?? ""));
  if (/[\s<>]/.test(safeHref) || hasUnbalancedParens(safeHref)) {
    return `<${safeHref}>`;
  }
  return safeHref;
}

function formatLinkTitle(title) {
  const cleaned = String(title).replace(/\r?\n/g, " ");
  return `"${cleaned.replace(/\\/g, "\\\\").replace(/"/g, '\\"')}"`;
}

function escapeBracketsInPlainLine(line, { inLink = false } = {}) {
  if (!line.includes("[") && (!inLink || !line.includes("]"))) return line;
  if (inLink) {
    let out = "";
    for (let idx = 0; idx < line.length; idx += 1) {
      const ch = line[idx];
      if ((ch === "[" || ch === "]") && !hasOddPrecedingBackslashes(line, idx)) {
        out += `\\${ch}`;
      } else {
        out += ch;
      }
    }
    return out;
  }

  // O(n) scan: find the last `](` or `][` on this line once (C62) and never double-escape (C60).
  const lastLinkClose = Math.max(line.lastIndexOf("]("), line.lastIndexOf("]["));
  let out = "";
  for (let idx = 0; idx < line.length; idx += 1) {
    const ch = line[idx];
    if (ch === "[" && !hasOddPrecedingBackslashes(line, idx)) {
      const next = idx + 1 < line.length ? line[idx + 1] : "";
      if (next === "[" || next === "^" || idx < lastLinkClose) {
        out += "\\[";
        continue;
      }
    }
    out += ch;
  }
  return out;
}

function escapePlainTextChunk(text, { inTable = false, inLink = false } = {}) {
  let out = String(text ?? "");
  if (!out) return "";

  // 1. Escape backslashes that precede ASCII punctuation, newline, or chunk end
  //    (so literal `C:\*.txt`, `\[x\]`, or trailing `\` never becomes a Markdown escape or hardBreak).
  let escaped = "";
  for (let idx = 0; idx < out.length; idx += 1) {
    const ch = out[idx];
    if (ch === "\\") {
      const next = idx + 1 < out.length ? out[idx + 1] : "";
      if (!next || next === "\n" || ASCII_PUNCT_RE.test(next)) {
        escaped += "\\\\";
      } else {
        escaped += "\\";
      }
    } else {
      escaped += ch;
    }
  }
  out = escaped;

  // 2. Escape inline formatting triggers without adding noise to harmless prose.
  //    - `*+` run not strictly surrounded by horizontal whitespace on both sides
  //      (so `2 * 3 * 4` and `2 ** 3 ** 4` stay clean without unnecessary backslashes, C88)
  out = out.replace(/\*+/g, (run, offset, full) => {
    const prev = offset > 0 ? full[offset - 1] : "";
    const next = offset + run.length < full.length ? full[offset + run.length] : "";
    if ((prev === " " || prev === "\t") && (next === " " || next === "\t")) return run;
    return "\\*".repeat(run.length);
  });
  //    - `_` not strictly between two ASCII alphanumerics (keeps `snake_case` clean, escapes `_private_` and `__init__`)
  out = out.replace(/(?<![A-Za-z0-9])_|_(?![A-Za-z0-9])/g, "\\_");
  //    - backticks
  out = out.replace(/`/g, "\\`");
  //    - double-tilde strikethrough runs (`~~`)
  out = out.replace(/~{2,}/g, run => "\\~".repeat(run.length));
  //    - HTML character entities (`&amp;`, `&#123;`) so markdown-it doesn't decode literal entity text
  out = out.replace(HTML_ENTITY_RE, match => `\\${match}`);
  //    - HTML-like tags/comments (`<div>`, `</p>`, `<!-- -->`, `<?xml`) and CommonMark autolinks
  //      so Obsidian/GitHub never interpret typed angle-bracket text as raw HTML (C67).
  out = out.replace(/<(?=[A-Za-z/!?])/g, "\\<");
  out = out.replace(AUTOLINK_RE, (match, offset, full) =>
    hasOddPrecedingBackslashes(full, offset) ? match : `\\${match}`,
  );

  // 3. Escape `[` / `]` when they could start a wikilink, footnote, link, or close a link label (C60, C62).
  out = escapeBracketsInPlainLine(out, { inLink });

  if (inTable) {
    out = escapeTableCellPipes(out);
  }
  return out;
}

function escapeBlockStartOnLine(line, { isFirstLine = true } = {}) {
  if (!line) return line;
  // ATX heading: `# `, `##`, etc.
  if (/^[ \t]*#{1,6}(?:[ \t]|$)/.test(line)) {
    return line.replace(/^([ \t]*)#/, "$1\\#");
  }
  // Blockquote / callout: `>`
  if (/^[ \t]*>/.test(line)) {
    return line.replace(/^([ \t]*)>/, "$1\\>");
  }
  // Thematic break (`---`, `***`, `___`) or setext underline (`===`, `---` after line 0)
  if (/^[ \t]*([-*_])(?:[ \t]*\1){2,}[ \t]*$/.test(line)) {
    return line.replace(/^([ \t]*)([-*_])/, "$1\\$2");
  }
  if (!isFirstLine && /^[ \t]*(=+|-+)[ \t]*$/.test(line)) {
    return line.replace(/^([ \t]*)([=-])/, "$1\\$2");
  }
  // Unordered list marker (`- `, `+ `, `* `, or lone `-`/`+`/`*`)
  if (/^[ \t]*[-+*](?:[ \t]|$)/.test(line)) {
    return line.replace(/^([ \t]*)([-+*])/, "$1\\$2");
  }
  // Ordered list marker (`1. `, `1) `)
  if (/^[ \t]*\d{1,9}[.)](?:[ \t]|$)/.test(line)) {
    return line.replace(/^([ \t]*\d{1,9})([.)])/, "$1\\$2");
  }
  // Fenced code block (` ``` ` or `~~~`)
  if (/^[ \t]*(?:`{3,}|~{3,})/.test(line)) {
    return line.replace(/^([ \t]*)([`~])/, "$1\\$2");
  }
  // Math block (`$$`)
  if (/^[ \t]*\$\$/.test(line)) {
    return line.replace(/^([ \t]*)\$/, "$1\\$");
  }
  // Link reference definition (`[label]: url`)
  if (/^[ \t]*\[[^\]\n]+\]:/.test(line)) {
    return line.replace(/^([ \t]*)\[/, "$1\\[");
  }
  return line;
}

function escapeCrossSegmentTriggers(segments) {
  const fullText = segments.map(s => s.text).join("");
  if (
    !fullText.includes("$") &&
    !fullText.includes("[") &&
    !fullText.includes("!") &&
    !fullText.includes("~")
  ) {
    return fullText;
  }

  // Map each character index to whether it belongs to an escapable plain-text segment.
  const escapable = new Uint8Array(fullText.length);
  let cursor = 0;
  for (const seg of segments) {
    if (seg.isPlainText) {
      escapable.fill(1, cursor, cursor + seg.text.length);
    }
    cursor += seg.text.length;
  }

  const toEscape = new Set();
  let lineStart = 0;
  while (lineStart <= fullText.length) {
    const nextNl = fullText.indexOf("\n", lineStart);
    const lineEnd = nextNl === -1 ? fullText.length : nextNl;
    const line = fullText.slice(lineStart, lineEnd);
    const lastLinkClose = Math.max(line.lastIndexOf("]("), line.lastIndexOf("]["));

    let pos = 0;
    while (pos < line.length) {
      const absPos = lineStart + pos;
      const ch = line[pos];
      if (ch === "$" && escapable[absPos]) {
        // Never double-escape a `$` already escaped by escapeBlockStartOnLine (C60).
        if (hasOddPrecedingBackslashes(line, pos)) {
          pos += 1;
          continue;
        }
        if (pos + 1 < line.length && line[pos + 1] === "$") {
          toEscape.add(absPos);
          if (escapable[absPos + 1]) toEscape.add(absPos + 1);
          pos += 2;
          continue;
        }
        const mathEnd = matchInlineMathEnd(line, pos, line.length);
        if (mathEnd !== -1) {
          toEscape.add(absPos);
          if (escapable[lineStart + mathEnd]) toEscape.add(lineStart + mathEnd);
        }
      } else if (ch === "$" && !escapable[absPos]) {
        const mathEnd = matchInlineMathEnd(line, pos, line.length);
        if (mathEnd !== -1) {
          pos = mathEnd + 1;
          continue;
        }
      } else if (ch === "[" && escapable[absPos]) {
        // Guard against split-segment `[[`, `[^`, or `[...](...)` / `[...][...]` triggers in O(n) (C60, C62).
        if (!hasOddPrecedingBackslashes(line, pos)) {
          const next = pos + 1 < line.length ? line[pos + 1] : "";
          if (next === "[" || next === "^" || pos < lastLinkClose) {
            toEscape.add(absPos);
          }
        }
      } else if (ch === "!" && escapable[absPos]) {
        // Prevent plain `wow!` directly before a `[link](url)` from turning into an image (C60).
        if (
          !hasOddPrecedingBackslashes(line, pos) &&
          pos + 1 < line.length &&
          line[pos + 1] === "["
        ) {
          toEscape.add(absPos);
        }
      } else if (ch === "~" && escapable[absPos]) {
        // Prevent a plain `~` adjacent to a `~~` strikethrough delimiter from forming `~~~` (C60).
        if (
          !hasOddPrecedingBackslashes(line, pos) &&
          ((pos > 0 && line[pos - 1] === "~") || (pos + 1 < line.length && line[pos + 1] === "~"))
        ) {
          toEscape.add(absPos);
        }
      }
      pos += 1;
    }

    if (nextNl === -1) break;
    lineStart = nextNl + 1;
  }

  if (toEscape.size === 0) return fullText;
  let result = "";
  for (let idx = 0; idx < fullText.length; idx += 1) {
    if (toEscape.has(idx)) result += `\\${fullText[idx]}`;
    else result += fullText[idx];
  }
  return result;
}

function markKey(mark) {
  if (mark.type === "link") {
    return `link:${String(mark.attrs?.href ?? "")}\0${mark.attrs?.title ?? ""}`;
  }
  return mark.type;
}

function validateAndFilterMarks(rawMarks) {
  if (!Array.isArray(rawMarks) || rawMarks.length === 0) {
    return { hasCode: false, outerMarks: [] };
  }
  let hasCode = false;
  const outerMarks = [];
  const seen = new Set();
  for (const mark of rawMarks) {
    if (!mark || typeof mark.type !== "string" || !KNOWN_MARK_TYPES.has(mark.type)) {
      throw new CodecSerializationError(
        `Cannot serialize unsupported mark type "${mark?.type ?? "unknown"}".`,
        { code: "UNSUPPORTED_MARK", markType: mark?.type ?? null },
      );
    }
    if (mark.type === "code") {
      hasCode = true;
      continue;
    }
    if (mark.type === "link") {
      const href = String(mark.attrs?.href ?? "");
      // Unsafe link schemes are stripped per C03 instead of serialized.
      if (!isSafeLinkHref(href)) continue;
    }
    const key = markKey(mark);
    if (!seen.has(key)) {
      seen.add(key);
      outerMarks.push(mark);
    }
  }
  return { hasCode, outerMarks };
}

/**
 * Splits leading/trailing horizontal whitespace out of emphasis marks (`bold`,
 * `italic`, `strike`) when an emphasis run opens or closes at a text boundary,
 * so CommonMark flanking delimiter rules never turn `**word **next` into raw
 * asterisks (C55).
 */
function preprocessInlineNodesForMarkRuns(nodes) {
  const prepared = [];
  for (const node of nodes) {
    if (!node || typeof node.type !== "string" || !KNOWN_INLINE_TYPES.has(node.type)) {
      throw new CodecSerializationError(
        `Cannot serialize unsupported inline node type "${node?.type ?? "unknown"}".`,
        { code: "UNSUPPORTED_INLINE_NODE", nodeType: node?.type ?? null },
      );
    }
    if (node.type === "text") {
      const { hasCode, outerMarks } = validateAndFilterMarks(node.marks);
      const rawText = String(node.text ?? "");
      if (!hasCode && /[\r\n]/.test(rawText)) {
        const parts = rawText.split(/\r?\n/);
        for (let i = 0; i < parts.length; i += 1) {
          if (i > 0) {
            prepared.push({
              type: "softBreak",
              node: outerMarks.length > 0 ? { type: "softBreak", marks: outerMarks } : { type: "softBreak" },
              hasCode: false,
              outerMarks,
            });
          }
          if (parts[i]) {
            prepared.push({ type: "text", text: parts[i], hasCode: false, outerMarks });
          }
        }
      } else {
        prepared.push({ type: "text", text: rawText, hasCode, outerMarks });
      }
    } else if (node.type === "softBreak") {
      const { outerMarks } = validateAndFilterMarks(node.marks);
      prepared.push({ type: "softBreak", node, hasCode: false, outerMarks });
    } else {
      // Validate any marks ProseMirror attached to non-text inline nodes (rejecting unknown marks),
      // while leaving formatting marks off inline atoms unless bridged between formatted text (C64).
      validateAndFilterMarks(node.marks);
      prepared.push({ type: node.type, node, hasCode: false, outerMarks: [] });
    }
  }

  // Merge adjacent text nodes with identical mark sets before computing run edges.
  const merged = [];
  for (const item of prepared) {
    const prev = merged[merged.length - 1];
    if (
      prev &&
      prev.type === "text" &&
      item.type === "text" &&
      prev.hasCode === item.hasCode &&
      sameMarkSets(prev.outerMarks, item.outerMarks)
    ) {
      prev.text += item.text;
    } else {
      merged.push(item);
    }
  }

  // Keep emphasis (bold/italic/strike) open across non-text inline nodes (wikilink, hardBreak,
  // mathInline, footnoteRef) when non-whitespace text on both sides shares the mark (C64).
  // `softBreak` already carries its own marks so `**a**\n**b**` stays distinct from `**a\nb**`.
  for (let idx = 0; idx < merged.length; idx += 1) {
    if (merged[idx].type === "text" || merged[idx].type === "softBreak") continue;
    let runEnd = idx;
    while (
      runEnd + 1 < merged.length &&
      merged[runEnd + 1].type !== "text" &&
      merged[runEnd + 1].type !== "softBreak"
    ) {
      runEnd += 1;
    }
    const left = idx > 0 ? merged[idx - 1] : null;
    const right = runEnd + 1 < merged.length ? merged[runEnd + 1] : null;
    if (
      left &&
      right &&
      left.type === "text" &&
      right.type === "text" &&
      /\S/.test(left.text) &&
      /\S/.test(right.text)
    ) {
      const sharedEmphasis = left.outerMarks.filter(
        m => EMPHASIS_MARKS.has(m.type) && hasMark(right.outerMarks, m),
      );
      if (sharedEmphasis.length > 0) {
        for (let k = idx; k <= runEnd; k += 1) {
          merged[k].outerMarks = sharedEmphasis;
        }
      }
    }
    idx = runEnd;
  }

  // Split leading/trailing spaces out of emphasis marks at open/close boundaries.
  const out = [];
  for (let idx = 0; idx < merged.length; idx += 1) {
    const item = merged[idx];
    const prevMarks = idx > 0 ? merged[idx - 1].outerMarks : [];
    const nextMarks = idx + 1 < merged.length ? merged[idx + 1].outerMarks : [];
    if (item.type === "softBreak") {
      // Like pure whitespace in CommonMark, a softBreak cannot open or close
      // emphasis; keep emphasis marks only when shared with both sides, while
      // preserving link marks intact.
      const keepMarks = item.outerMarks.filter(
        m => !EMPHASIS_MARKS.has(m.type) || (hasMark(prevMarks, m) && hasMark(nextMarks, m)),
      );
      out.push({ ...item, outerMarks: keepMarks });
      continue;
    }
    if (item.type !== "text" || item.hasCode || item.text.length === 0) {
      out.push(item);
      continue;
    }
    const emphasisHere = item.outerMarks.filter(m => EMPHASIS_MARKS.has(m.type));
    if (emphasisHere.length === 0) {
      out.push(item);
      continue;
    }

    const openingEmphasis = emphasisHere.filter(m => !hasMark(prevMarks, m));
    const closingEmphasis = emphasisHere.filter(m => !hasMark(nextMarks, m));

    if (isOnlyUnicodeWs(item.text)) {
      // Pure Unicode whitespace cannot open or close emphasis in CommonMark; keep only marks shared with both sides (C68).
      const keepMarks = item.outerMarks.filter(
        m => !EMPHASIS_MARKS.has(m.type) || (hasMark(prevMarks, m) && hasMark(nextMarks, m)),
      );
      out.push({ type: "text", text: item.text, hasCode: false, outerMarks: keepMarks });
      continue;
    }

    let body = item.text;
    let leadSpace = "";
    let trailSpace = "";
    if (openingEmphasis.length > 0) {
      const trimmedStart = trimStartUnicodeWs(body);
      if (trimmedStart.length < body.length) {
        leadSpace = body.slice(0, body.length - trimmedStart.length);
        body = trimmedStart;
      }
    }
    if (closingEmphasis.length > 0) {
      const trimmedEnd = trimEndUnicodeWs(body);
      if (trimmedEnd.length < body.length) {
        trailSpace = body.slice(trimmedEnd.length);
        body = trimmedEnd;
      }
    }

    if (leadSpace) {
      const leadMarks = item.outerMarks.filter(
        m => !EMPHASIS_MARKS.has(m.type) || hasMark(prevMarks, m),
      );
      out.push({ type: "text", text: leadSpace, hasCode: false, outerMarks: leadMarks });
    }
    if (body) {
      out.push({ type: "text", text: body, hasCode: false, outerMarks: item.outerMarks });
    }
    if (trailSpace) {
      const trailMarks = item.outerMarks.filter(
        m => !EMPHASIS_MARKS.has(m.type) || hasMark(nextMarks, m),
      );
      out.push({ type: "text", text: trailSpace, hasCode: false, outerMarks: trailMarks });
    }
  }
  return out;
}

function hasMark(marks, target) {
  const key = markKey(target);
  return marks.some(m => markKey(m) === key);
}

function sameMarkSets(a, b) {
  if (a.length !== b.length) return false;
  return a.every(m => hasMark(b, m));
}

function markOpenToken(mark) {
  switch (mark.type) {
    case "bold":
      return "**";
    case "italic":
      return "*";
    case "strike":
      return "~~";
    case "link":
      return "[";
    default:
      throw new CodecSerializationError(`Unsupported mark "${mark.type}".`, {
        code: "UNSUPPORTED_MARK",
        markType: mark.type,
      });
  }
}

function markCloseToken(mark) {
  switch (mark.type) {
    case "bold":
      return "**";
    case "italic":
      return "*";
    case "strike":
      return "~~";
    case "link": {
      const dest = formatLinkDestination(mark.attrs?.href ?? "");
      const title = mark.attrs?.title;
      return title ? `](${dest} ${formatLinkTitle(title)})` : `](${dest})`;
    }
    default:
      throw new CodecSerializationError(`Unsupported mark "${mark.type}".`, {
        code: "UNSUPPORTED_MARK",
        markType: mark.type,
      });
  }
}

function serializeWikilinkNode(node, { inTable = false } = {}) {
  const target = String(node.attrs?.target ?? "").trim();
  const label = node.attrs?.label;
  if (!target || WIKILINK_FORBIDDEN_RE.test(target)) {
    throw new CodecSerializationError(
      `Invalid wikilink target "${target}": targets cannot be empty or contain brackets or line breaks.`,
      { code: "INVALID_WIKILINK", nodeType: "wikilink" },
    );
  }
  if (label !== null && label !== undefined && label !== "" && label !== target) {
    const labelStr = String(label);
    if (WIKILINK_FORBIDDEN_RE.test(labelStr)) {
      throw new CodecSerializationError(
        `Invalid wikilink label "${labelStr}": labels cannot contain brackets or line breaks.`,
        { code: "INVALID_WIKILINK", nodeType: "wikilink" },
      );
    }
    const useEscapedPipe = Boolean(inTable || node.attrs?.pipeEscaped);
    const sep = useEscapedPipe ? "\\|" : "|";
    const safeLabel = useEscapedPipe ? labelStr.replace(/(?<!\\)\|/g, "\\|") : labelStr;
    return `[[${target}${sep}${safeLabel}]]`;
  }
  return `[[${target}]]`;
}

function serializeMathInlineNode(node, nextItem) {
  const rawTex = String(node.attrs?.tex ?? "");
  if (/[\r\n]/.test(rawTex)) {
    throw new CodecSerializationError(
      "Inline math cannot contain line breaks; use a math block instead.",
      { code: "INVALID_INLINE_MATH", nodeType: "mathInline" },
    );
  }
  const trimmed = rawTex.trim();
  if (!trimmed) {
    throw new CodecSerializationError(
      "Inline math expression cannot be empty.",
      { code: "INVALID_INLINE_MATH", nodeType: "mathInline" },
    );
  }
  // Escape bare `$` inside LaTeX math (valid LaTeX requires `\$` for literal currency signs).
  const safeTex = trimmed.replace(/(?<!\\)\$/g, "\\$");
  if (nextItem && nextItem.type === "text" && nextItem.text.length > 0 && /^[0-9]/.test(nextItem.text)) {
    throw new CodecSerializationError(
      "Inline math cannot be placed directly before a digit without a space (for example `$x$ 2` instead of `$x$2`).",
      { code: "INLINE_MATH_FOLLOWED_BY_DIGIT", nodeType: "mathInline" },
    );
  }
  return `$${safeTex}$`;
}

function isEdgeTrimmableText(item) {
  return (
    item.type === "text" &&
    !item.hasCode &&
    !item.outerMarks.some(m => m.type === "link")
  );
}

/**
 * Normalizes inline items for spaces/breaks that CommonMark cannot preserve
 * (leading/trailing spaces at block edges, trailing hard breaks, spaces around
 * soft breaks and after hard breaks, and newlines inside table cells/headings).
 * Shared by both serialization and save-time equivalence comparison (C60).
 */
function trimInlineItems(prepared, { inTable = false, inHeading = false } = {}) {
  const singleLine = inTable || inHeading;
  const out = [];
  for (const item of prepared) {
    if ((item.type === "hardBreak" || item.type === "softBreak") && singleLine) {
      out.push({ type: "text", text: " ", hasCode: false, outerMarks: item.outerMarks || [] });
      continue;
    }
    if (item.type === "text") {
      let text = singleLine ? item.text.replace(/\r?\n/g, " ") : item.text;
      if (!singleLine && isEdgeTrimmableText(item) && text.includes("\n")) {
        text = trimSpacesAroundNewlines(text);
      }
      out.push({ ...item, text });
    } else {
      out.push(item);
    }
  }

  const trimEdges = () => {
    // Drop trailing breaks and trailing edge whitespace that Markdown strips on parse.
    // Table cells match markdown-it's String.prototype.trim() character set (including NBSP/U+3000, C67).
    while (out.length > 0) {
      const last = out[out.length - 1];
      if (last.type === "hardBreak" || last.type === "softBreak") {
        out.pop();
        continue;
      }
      if (isEdgeTrimmableText(last)) {
        const trimmed = inTable ? last.text.trimEnd() : trimEndChars(last.text, true);
        if (trimmed.length === 0) {
          out.pop();
          continue;
        }
        last.text = trimmed;
      }
      break;
    }

    // Drop leading soft breaks and leading edge whitespace that Markdown strips on parse.
    while (out.length > 0) {
      const first = out[0];
      if (first.type === "softBreak") {
        out.shift();
        continue;
      }
      if (isEdgeTrimmableText(first)) {
        const trimmed = inTable ? first.text.trimStart() : trimStartChars(first.text, true);
        if (trimmed.length === 0) {
          out.shift();
          continue;
        }
        first.text = trimmed;
      }
      break;
    }
  };

  trimEdges();

  // Strip spaces immediately after hard/soft breaks or before soft breaks, and collapse
  // consecutive soft breaks (or soft breaks adjacent to hard breaks) so deleting a middle
  // wrapped line never emits `\n\n` inside a paragraph (C65, C78).
  if (!singleLine) {
    for (let idx = 0; idx < out.length; idx += 1) {
      const curr = out[idx];
      if (
        curr.type === "hardBreak" ||
        curr.type === "softBreak" ||
        (curr.type === "text" && curr.text.endsWith("\n"))
      ) {
        while (idx + 1 < out.length && isEdgeTrimmableText(out[idx + 1])) {
          const trimmed = trimStartChars(out[idx + 1].text, false);
          if (trimmed.length === 0) {
            out.splice(idx + 1, 1);
          } else {
            out[idx + 1].text = trimmed;
            break;
          }
        }
      }
      if (
        (curr.type === "softBreak" || (curr.type === "text" && curr.text.startsWith("\n"))) &&
        idx > 0
      ) {
        while (idx > 0 && isEdgeTrimmableText(out[idx - 1])) {
          const trimmed = trimEndChars(out[idx - 1].text, false);
          if (trimmed.length === 0) {
            out.splice(idx - 1, 1);
            idx -= 1;
          } else {
            out[idx - 1].text = trimmed;
            break;
          }
        }
      }
      if (
        curr.type === "softBreak" &&
        idx > 0 &&
        (out[idx - 1].type === "softBreak" || out[idx - 1].type === "hardBreak")
      ) {
        out.splice(idx, 1);
        idx -= 1;
        continue;
      }
      if (curr.type === "hardBreak" && idx > 0 && out[idx - 1].type === "softBreak") {
        out.splice(idx - 1, 1);
        idx -= 1;
      }
    }
    trimEdges();
  }

  return out;
}

function serializeInline(nodes, { inTable = false, inHeading = false, escapeLineStart = true } = {}) {
  if (!Array.isArray(nodes) || nodes.length === 0) return "";
  const items = trimInlineItems(preprocessInlineNodesForMarkRuns(nodes), { inTable, inHeading });
  if (items.length === 0) return "";
  const segments = [];
  const active = []; // Stack of open non-code marks: { mark, key }
  let atLineStart = escapeLineStart && !inTable && !inHeading;
  let lineIndex = 0;

  const pushSyntax = text => {
    if (!text) return;
    segments.push({ text, isPlainText: false });
    if (text.includes("\n")) {
      lineIndex += (text.match(/\n/g) || []).length;
      atLineStart = escapeLineStart && !inTable && !inHeading && text.endsWith("\n");
    } else {
      atLineStart = false;
    }
  };

  const pushPlain = text => {
    if (!text) return;
    const inLink = active.some(entry => entry.mark.type === "link");
    const raw = inTable || inHeading ? text.replace(/\r?\n/g, " ") : text;
    const lines = raw.split("\n");
    for (let i = 0; i < lines.length; i += 1) {
      if (i > 0) {
        segments.push({ text: "\n", isPlainText: false });
        lineIndex += 1;
        atLineStart = escapeLineStart && !inTable && !inHeading;
      }
      let chunk = escapePlainTextChunk(lines[i], { inTable, inLink });
      if (atLineStart && chunk) {
        chunk = escapeBlockStartOnLine(chunk, { isFirstLine: lineIndex === 0 });
      }
      if (chunk) {
        segments.push({ text: chunk, isPlainText: true });
        atLineStart = false;
      }
    }
  };

  const closeDownTo = targetLen => {
    while (active.length > targetLen) {
      const top = active.pop();
      pushSyntax(markCloseToken(top.mark));
    }
  };

  for (let idx = 0; idx < items.length; idx += 1) {
    const item = items[idx];
    const desiredMarks = item.outerMarks;

    // 1. Find the highest prefix of `active` that remains in `desiredMarks`.
    let keepCount = 0;
    while (keepCount < active.length && hasMark(desiredMarks, active[keepCount].mark)) {
      keepCount += 1;
    }
    closeDownTo(keepCount);

    // 2. Open any new marks in `desiredMarks`, longest forward span outermost.
    let toOpen = desiredMarks.filter(m => !active.some(a => a.key === markKey(m)));
    if (toOpen.length > 1) {
      const spanOf = mark => {
        let end = idx;
        while (end + 1 < items.length && hasMark(items[end + 1].outerMarks, mark)) {
          end += 1;
        }
        return end - idx;
      };
      toOpen.sort((a, b) => {
        const spanDiff = spanOf(b) - spanOf(a);
        if (spanDiff !== 0) return spanDiff;
        return (CANONICAL_MARK_ORDER[a.type] ?? 9) - (CANONICAL_MARK_ORDER[b.type] ?? 9);
      });
    }

    // If an emphasis mark had to close and re-open across an outer mark boundary,
    // never open it directly on whitespace (push leading spaces out first, or skip
    // opening emphasis on a pure-whitespace chunk so CommonMark flanking rules hold, C60).
    let itemText = item.type === "text" ? item.text : "";
    if (
      item.type === "text" &&
      !item.hasCode &&
      toOpen.some(m => EMPHASIS_MARKS.has(m.type))
    ) {
      if (isOnlySpacesOrTabs(itemText)) {
        toOpen = toOpen.filter(m => !EMPHASIS_MARKS.has(m.type));
      } else {
        const trimmedStart = trimStartChars(itemText, false);
        if (trimmedStart.length < itemText.length) {
          pushPlain(itemText.slice(0, itemText.length - trimmedStart.length));
          itemText = trimmedStart;
        }
      }
    }

    for (const mark of toOpen) {
      pushSyntax(markOpenToken(mark));
      active.push({ mark, key: markKey(mark) });
    }

    // 3. Emit the item itself.
    if (item.type === "text") {
      if (item.hasCode) {
        const codeText = inTable ? itemText.replace(/\r?\n/g, " ") : itemText;
        const codeSpan = serializeCodeSpan(codeText);
        pushSyntax(inTable ? escapeTableCellPipes(codeSpan) : codeSpan);
      } else {
        pushPlain(itemText);
      }
    } else if (item.type === "hardBreak") {
      if (inTable || inHeading) {
        pushSyntax(" ");
      } else {
        pushSyntax("\\\n");
      }
    } else if (item.type === "softBreak") {
      if (inTable || inHeading) {
        pushSyntax(" ");
      } else {
        pushSyntax("\n");
      }
    } else if (item.type === "wikilink") {
      pushSyntax(serializeWikilinkNode(item.node, { inTable }));
    } else if (item.type === "mathInline") {
      const nextItem = idx + 1 < items.length ? items[idx + 1] : null;
      pushSyntax(serializeMathInlineNode(item.node, nextItem));
    } else if (item.type === "footnoteRef") {
      const id = String(item.node.attrs?.id ?? "").trim();
      if (!/^[A-Za-z0-9_-]{1,64}$/.test(id)) {
        throw new CodecSerializationError(`Invalid footnote reference id "${id}".`, {
          code: "INVALID_FOOTNOTE_ID",
          nodeType: "footnoteRef",
        });
      }
      pushSyntax(`[^${id}]`);
    }
  }

  closeDownTo(0);

  let rendered = escapeCrossSegmentTriggers(segments);
  if (inHeading) {
    // CommonMark strips trailing `#` preceded by whitespace in ATX headings (`## Foo ##`).
    rendered = escapeTrailingHeadingHashes(rendered);
  }
  return rendered;
}

function chooseFence(content) {
  const runs = String(content).match(/`{3,}/g) || [];
  let maxLen = 2;
  for (const run of runs) {
    if (run.length > maxLen) maxLen = run.length;
  }
  return "`".repeat(maxLen + 1);
}

function prefixLines(text, prefix, emptyPrefix = prefix.trimEnd()) {
  return text
    .split("\n")
    .map(line => (line.length > 0 ? `${prefix}${line}` : emptyPrefix))
    .join("\n");
}

function serializeTableCell(cell) {
  if (!cell || !Array.isArray(cell.content) || cell.content.length === 0) return "";
  const parts = [];
  for (const block of cell.content) {
    if (block.type !== "paragraph") {
      throw new CodecSerializationError(
        `Markdown table cells can only contain paragraphs, not "${block.type}".`,
        { code: "UNSUPPORTED_TABLE_CELL_BLOCK", nodeType: block.type },
      );
    }
    const text = serializeInline(block.content, { inTable: true, escapeLineStart: false });
    if (text) parts.push(text);
  }
  return parts.join(" ");
}

function serializeTable(node) {
  const rows = Array.isArray(node.content) ? node.content : [];
  if (rows.length === 0) return "";
  const firstRow = rows[0];
  const headerCells = Array.isArray(firstRow.content) ? firstRow.content : [];
  const colCount = headerCells.length;
  if (colCount === 0) return "";

  const assertNoMergedCells = cells => {
    for (const cell of cells) {
      const colspan = Number(cell?.attrs?.colspan ?? 1);
      const rowspan = Number(cell?.attrs?.rowspan ?? 1);
      if (colspan > 1 || rowspan > 1) {
        throw new CodecSerializationError(
          "Markdown tables do not support merged cells (colspan or rowspan).",
          { code: "UNSUPPORTED_TABLE_SHAPE", nodeType: cell?.type || "tableCell" },
        );
      }
    }
  };

  assertNoMergedCells(headerCells);
  if (!headerCells.every(c => c?.type === "tableHeader")) {
    throw new CodecSerializationError(
      "Markdown tables require a complete header row in the first row.",
      { code: "UNSUPPORTED_TABLE_SHAPE", nodeType: "table" },
    );
  }

  for (let r = 1; r < rows.length; r += 1) {
    const cells = Array.isArray(rows[r].content) ? rows[r].content : [];
    assertNoMergedCells(cells);
    if (cells.length > colCount) {
      throw new CodecSerializationError(
        `Table row ${r + 1} has ${cells.length} cells, which exceeds the ${colCount} header columns.`,
        { code: "UNSUPPORTED_TABLE_SHAPE", nodeType: "tableRow" },
      );
    }
    if (cells.some(c => c?.type === "tableHeader")) {
      throw new CodecSerializationError(
        "Markdown tables do not support header cells in body rows.",
        { code: "UNSUPPORTED_TABLE_SHAPE", nodeType: "tableHeader" },
      );
    }
  }

  const formatRow = row => {
    const cells = Array.isArray(row.content) ? row.content : [];
    const values = [];
    for (let c = 0; c < colCount; c += 1) {
      values.push(serializeTableCell(cells[c]));
    }
    return `| ${values.join(" | ")} |`;
  };

  const alignRow = headerCells.map(cell => {
    const align = cell?.attrs?.align || null;
    if (align === "left") return ":---";
    if (align === "center") return ":---:";
    if (align === "right") return "---:";
    return "---";
  });

  const lines = [formatRow(firstRow), `| ${alignRow.join(" | ")} |`];
  for (let r = 1; r < rows.length; r += 1) {
    lines.push(formatRow(rows[r]));
  }
  return lines.join("\n");
}

function resolveListMarkerChar(node, overrideMarker = null) {
  if (overrideMarker) return overrideMarker;
  if (node.type === "orderedList") {
    return node.attrs?.delimiter === ")" ? ")" : ".";
  }
  const m = node.attrs?.marker;
  return m === "*" || m === "+" ? m : "-";
}

function listHasLooseInternalPair(items) {
  for (const item of items) {
    const blocks = (Array.isArray(item?.content) ? item.content : []).filter(
      b => !isEmptyParagraph(b),
    );
    for (let i = 1; i < blocks.length; i += 1) {
      if (!isTightListContinuationPair(blocks[i - 1], blocks[i])) {
        return true;
      }
    }
  }
  return false;
}

function effectiveListTight(node) {
  const items = Array.isArray(node?.content) ? node.content : [];
  if (listHasLooseInternalPair(items)) return false;
  if (items.length <= 1) return true;
  return node?.attrs?.tight !== false;
}

function serializeList(node, { overrideMarker = null } = {}) {
  const items = Array.isArray(node.content) ? node.content : [];
  const tight = effectiveListTight(node);
  const startNum = Number(node.attrs?.start || 1);
  const markerChar = resolveListMarkerChar(node, overrideMarker);

  const serializedItems = items.map((item, idx) => {
    let marker;
    if (node.type === "orderedList") {
      marker = `${startNum + idx}${markerChar} `;
    } else if (node.type === "taskList") {
      marker = item.attrs?.checked ? `${markerChar} [x] ` : `${markerChar} [ ] `;
    } else {
      marker = `${markerChar} `;
    }
    // CommonMark list item continuation indents by the list marker width (`- ` -> 2 spaces),
    // NOT the task checkbox width (`- [ ] ` -> 6 spaces) so nested lists under tasks parse back cleanly (C60).
    const indent =
      node.type === "taskList" ? " ".repeat(markerChar.length + 1) : " ".repeat(marker.length);
    const childBlocks = (Array.isArray(item.content) ? item.content : []).filter(
      b => !isEmptyParagraph(b),
    );
    if (childBlocks.length === 0) return marker.trimEnd();
    const renderedChildren = serializeBlocks(childBlocks, { tightList: tight, dropEmptyParagraphs: true });
    if (!renderedChildren) return marker.trimEnd();
    const lines = renderedChildren.split("\n");
    // Place non-paragraph first blocks (e.g. nested list under an empty item) on the next indented line (C64).
    if (childBlocks[0].type !== "paragraph") {
      return [
        marker.trimEnd(),
        ...lines.map(line => (line.length > 0 ? `${indent}${line}` : "")),
      ].join("\n");
    }
    return [
      `${marker}${lines[0]}`,
      ...lines.slice(1).map(line => (line.length > 0 ? `${indent}${line}` : "")),
    ].join("\n");
  });
  return serializedItems.join(tight ? "\n" : "\n\n");
}

function isEmptyParagraph(node) {
  if (!node || node.type !== "paragraph") return false;
  if (!Array.isArray(node.content) || node.content.length === 0) return true;
  return node.content.every(child => {
    if (!child || typeof child.type !== "string") return false;
    if (child.type === "hardBreak" || child.type === "softBreak") return true;
    if (child.type !== "text") return false;
    const marks = Array.isArray(child.marks) ? child.marks : [];
    for (const m of marks) {
      if (!m || !KNOWN_MARK_TYPES.has(m.type) || m.type === "code" || m.type === "link") {
        return false;
      }
    }
    return !child.text || /^[ \t\r\n]*$/.test(child.text);
  });
}

function serializeBlock(node, { overrideMarker = null } = {}) {
  if (!node || typeof node.type !== "string" || !KNOWN_BLOCK_TYPES.has(node.type)) {
    throw new CodecSerializationError(
      `Cannot serialize unsupported block node type "${node?.type ?? "unknown"}".`,
      { code: "UNSUPPORTED_BLOCK_NODE", nodeType: node?.type ?? null },
    );
  }
  switch (node.type) {
    case "heading": {
      const level = Math.min(6, Math.max(1, Number(node.attrs?.level || 1)));
      const inner = serializeInline(node.content, { inHeading: true, escapeLineStart: false });
      return inner ? `${"#".repeat(level)} ${inner}` : "#".repeat(level);
    }
    case "paragraph":
      return serializeInline(node.content, { escapeLineStart: true });
    case "horizontalRule":
      return "---";
    case "blockquote": {
      const inner = serializeBlocks(node.content || [], { dropEmptyParagraphs: true });
      return inner ? prefixLines(inner, "> ", ">") : ">";
    }
    case "callout": {
      const kind = String(node.attrs?.calloutType || "note").toUpperCase();
      const title = String(node.attrs?.title || "").trim();
      const header = title ? `> [!${kind}] ${title}` : `> [!${kind}]`;
      const inner = serializeBlocks(node.content || [], { dropEmptyParagraphs: true });
      if (!inner) return header;
      return `${header}\n${prefixLines(inner, "> ", ">")}`;
    }
    case "bulletList":
    case "orderedList":
    case "taskList":
      return serializeList(node, { overrideMarker });
    case "table":
      return serializeTable(node);
    case "codeBlock": {
      const rawLang = String(node.attrs?.language || "").trim();
      const lang = rawLang.replace(/[\r\n`]/g, "");
      const code = Array.isArray(node.content)
        ? node.content.map(c => c.text || "").join("")
        : "";
      const fence = chooseFence(code);
      return code ? `${fence}${lang}\n${code}\n${fence}` : `${fence}${lang}\n${fence}`;
    }
    case "mermaidBlock": {
      const source = String(node.attrs?.source ?? "");
      const fence = chooseFence(source);
      return source ? `${fence}mermaid\n${source}\n${fence}` : `${fence}mermaid\n${fence}`;
    }
    case "mathBlock": {
      const tex = String(node.attrs?.tex ?? "").trim();
      if (/^[ \t]*\$\$[ \t]*$/m.test(tex)) {
        throw new CodecSerializationError(
          "Math block cannot contain a standalone `$$` delimiter line.",
          { code: "INVALID_MATH_BLOCK", nodeType: "mathBlock" },
        );
      }
      if (node.attrs?.singleLine && !tex.includes("\n")) return `$$ ${tex} $$`;
      return tex ? `$$\n${tex}\n$$` : "$$\n$$";
    }
    case "footnoteDefinition": {
      const id = String(node.attrs?.id ?? "1").trim();
      if (!/^[A-Za-z0-9_-]{1,64}$/.test(id)) {
        throw new CodecSerializationError(`Invalid footnote definition id "${id}".`, {
          code: "INVALID_FOOTNOTE_ID",
          nodeType: "footnoteDefinition",
        });
      }
      const childBlocks = (Array.isArray(node.content) ? node.content : []).filter(
        b => !isEmptyParagraph(b),
      );
      if (childBlocks.length > 1 || (childBlocks.length === 1 && childBlocks[0].type !== "paragraph")) {
        throw new CodecSerializationError(
          "Footnote definitions can contain only a single paragraph.",
          { code: "UNSUPPORTED_FOOTNOTE_BLOCK", nodeType: "footnoteDefinition" },
        );
      }
      const inner =
        childBlocks.length === 1
          ? serializeInline(childBlocks[0].content, { escapeLineStart: false })
          : "";
      const lines = inner.split("\n");
      return [
        `[^${id}]: ${lines[0] || ""}`.trimEnd(),
        ...lines.slice(1).map(line => (line.length > 0 ? `  ${line}` : "")),
      ].join("\n");
    }
    case "rawMarkdownBlock":
      return String(node.attrs?.raw ?? "");
    default:
      throw new CodecSerializationError(
        `Cannot serialize unsupported block node type "${node.type}".`,
        { code: "UNSUPPORTED_BLOCK_NODE", nodeType: node.type },
      );
  }
}

function isUnorderedListType(type) {
  return type === "bulletList" || type === "taskList";
}

function listStartsWithEmptyMarkerLine(listNode) {
  if (!listNode || (listNode.type !== "bulletList" && listNode.type !== "orderedList")) {
    return false;
  }
  const items = Array.isArray(listNode.content) ? listNode.content : [];
  if (items.length === 0) return false;
  const firstBlocks = (Array.isArray(items[0]?.content) ? items[0].content : []).filter(
    b => !isEmptyParagraph(b),
  );
  return firstBlocks.length === 0 || firstBlocks[0].type !== "paragraph";
}

function isTightListContinuationPair(prev, curr) {
  if (prev.type !== "paragraph") return false;
  // CommonMark forbids an empty list item from interrupting a paragraph (and `-` after text is a Setext underline) (C68).
  if (
    (curr.type === "bulletList" || curr.type === "orderedList") &&
    listStartsWithEmptyMarkerLine(curr)
  ) {
    return false;
  }
  return (
    curr.type === "bulletList" ||
    curr.type === "orderedList" ||
    curr.type === "taskList" ||
    curr.type === "codeBlock" ||
    curr.type === "mermaidBlock" ||
    curr.type === "mathBlock" ||
    curr.type === "blockquote" ||
    curr.type === "callout"
  );
}

function serializeBlocks(blocks, { tightList = false, dropEmptyParagraphs = true } = {}) {
  if (!Array.isArray(blocks) || blocks.length === 0) return "";
  const effective = dropEmptyParagraphs ? blocks.filter(b => !isEmptyParagraph(b)) : blocks;
  if (effective.length === 0) return "";

  const parts = [];
  let prevRenderedMarker = null;

  for (let idx = 0; idx < effective.length; idx += 1) {
    const curr = effective[idx];
    const prev = idx > 0 ? effective[idx - 1] : null;

    // Prevent CommonMark from merging two consecutive bullet/task lists or two ordered lists (C55).
    let overrideMarker = null;
    if (prev && isUnorderedListType(prev.type) && isUnorderedListType(curr.type)) {
      const currMarker = resolveListMarkerChar(curr);
      if (currMarker === prevRenderedMarker) {
        overrideMarker = prevRenderedMarker === "-" ? "*" : "-";
      }
    } else if (prev && prev.type === "orderedList" && curr.type === "orderedList") {
      const currDelim = resolveListMarkerChar(curr);
      if (currDelim === prevRenderedMarker) {
        overrideMarker = prevRenderedMarker === "." ? ")" : ".";
      }
    }

    const rendered = serializeBlock(curr, { overrideMarker });
    if (isUnorderedListType(curr.type) || curr.type === "orderedList") {
      prevRenderedMarker = resolveListMarkerChar(curr, overrideMarker);
    } else {
      prevRenderedMarker = null;
    }

    if (idx === 0) {
      parts.push(rendered);
      continue;
    }

    const isTightChild = tightList && isTightListContinuationPair(prev, curr);
    const isAdjacentFootnotes =
      prev.type === "footnoteDefinition" && curr.type === "footnoteDefinition";
    parts.push((isTightChild || isAdjacentFootnotes ? "\n" : "\n\n") + rendered);
  }
  return parts.join("");
}

/* -------------------------------------------------------------------------- */
/*  Per-block source preservation and fidelity guard (C01, C56, C59, C61)     */
/* -------------------------------------------------------------------------- */

function canonicalNormalizedSnapshot(node) {
  return JSON.stringify(normalizeNodeForEquivalence(node));
}

function serializeWithSourceMap(doc, sourceMap) {
  const blocks = Array.isArray(doc.content) ? doc.content : [];
  const effective = blocks.filter(b => !isEmptyParagraph(b));

  if (effective.length === 0) {
    return "";
  }

  const usedIds = new Set();
  const renderedEntries = [];
  let prevRenderedMarker = null;

  for (let idx = 0; idx < effective.length; idx += 1) {
    const curr = effective[idx];
    const prev = idx > 0 ? effective[idx - 1] : null;
    const rawId = typeof curr.attrs?.sourceBlockId === "string" ? curr.attrs.sourceBlockId : null;
    const entry = rawId && !usedIds.has(rawId) ? sourceMap.blocks.get(rawId) || null : null;
    if (rawId && entry) usedIds.add(rawId);

    const untouched = Boolean(entry && canonicalNormalizedSnapshot(curr) === entry.snapshot);

    let overrideMarker = null;
    if (!untouched) {
      if (prev && isUnorderedListType(prev.type) && isUnorderedListType(curr.type)) {
        const currMarker = resolveListMarkerChar(curr);
        if (currMarker === prevRenderedMarker) {
          overrideMarker = prevRenderedMarker === "-" ? "*" : "-";
        }
      } else if (prev && prev.type === "orderedList" && curr.type === "orderedList") {
        const currDelim = resolveListMarkerChar(curr);
        if (currDelim === prevRenderedMarker) {
          overrideMarker = prevRenderedMarker === "." ? ")" : ".";
        }
      }
    }

    const text = untouched ? entry.raw : serializeBlock(curr, { overrideMarker });
    if (isUnorderedListType(curr.type) || curr.type === "orderedList") {
      prevRenderedMarker = untouched && entry.marker ? entry.marker : resolveListMarkerChar(curr, overrideMarker);
    } else {
      prevRenderedMarker = null;
    }

    renderedEntries.push({
      id: entry ? rawId : null,
      type: curr.type,
      entry,
      untouched,
      text,
    });
  }

  const parts = [];
  const first = renderedEntries[0];
  if (sourceMap.leadingPrefix && first.id === sourceMap.firstBlockId) {
    parts.push(sourceMap.leadingPrefix);
  }
  parts.push(first.text);

  for (let idx = 1; idx < renderedEntries.length; idx += 1) {
    const prev = renderedEntries[idx - 1];
    const curr = renderedEntries[idx];
    let sep;
    // Reuse a recorded separator only when `prev` is the actual recorded predecessor
    // (`prev.id !== null`, C59). Keep a single-newline tight separator only when both
    // neighbours are untouched; otherwise insert a blank line so block boundaries stay clear.
    if (
      prev.id !== null &&
      curr.entry &&
      curr.entry.prevId === prev.id &&
      (curr.entry.sepFromPrev !== "\n" || (prev.untouched && curr.untouched))
    ) {
      sep = curr.entry.sepFromPrev;
    } else {
      const isAdjacentFootnotes =
        prev.type === "footnoteDefinition" && curr.type === "footnoteDefinition";
      sep = isAdjacentFootnotes ? "\n" : "\n\n";
    }
    parts.push(sep, curr.text);
  }

  const last = renderedEntries[renderedEntries.length - 1];
  if (sourceMap.trailingSuffix) {
    if (last.id === sourceMap.lastBlockId) {
      parts.push(sourceMap.trailingSuffix);
    } else if (sourceMap.trailingSuffix.startsWith("\n") && !last.text.endsWith("\n")) {
      parts.push("\n");
    }
  }

  const joined = parts.join("");
  return sourceMap.lineEnding === "\r\n" ? joined.replace(/\n/g, "\r\n") : joined;
}

/**
 * Serializes a TipTap/ProseMirror JSON document back into canonical UA Markdown,
 * or preserves untouched top-level blocks and line endings verbatim when given
 * a `sourceMap` returned by `checkVisualEditorFidelity` (C55, C56).
 */
export function serializeDocToMarkdown(doc, sourceMap = null) {
  if (!doc || doc.type !== "doc") return "";
  if (sourceMap && sourceMap.blocks instanceof Map) {
    return serializeWithSourceMap(doc, sourceMap);
  }
  return serializeBlocks(doc.content || []);
}

/**
 * Stated fidelity normalization: normalizes CRLF/CR to LF, strips trailing
 * blank lines at EOF, and trims trailing horizontal whitespace except
 * intentional two-space hard line breaks (`  \n`).
 */
export function normalizeForFidelity(markdown) {
  const lines = String(markdown ?? "").replace(/\r\n?/g, "\n").split("\n");
  while (lines.length > 0 && lines[lines.length - 1].trim() === "") {
    lines.pop();
  }
  return lines
    .map((line, idx) => {
      const isLast = idx === lines.length - 1;
      if (!isLast && line.endsWith("  ") && line.trim().length > 0) {
        return `${trimEndChars(line, false)}  `;
      }
      return trimEndChars(line, false);
    })
    .join("\n");
}

function findFirstDiffLine(expected, actual) {
  const aLines = String(expected ?? "").replace(/\r\n?/g, "\n").split("\n");
  const bLines = String(actual ?? "").replace(/\r\n?/g, "\n").split("\n");
  const max = Math.max(aLines.length, bLines.length);
  for (let idx = 0; idx < max; idx += 1) {
    if (aLines[idx] !== bLines[idx]) return idx + 1;
  }
  return null;
}

function findReferenceDefinitionLine(sourceLines) {
  for (let idx = 0; idx < sourceLines.length; idx += 1) {
    if (/^[ \t]{0,3}\[[^\]\n]+\]:[ \t]*\S/.test(sourceLines[idx])) {
      return idx + 1;
    }
  }
  return null;
}

function findFrontMatterEndLine(sourceLines) {
  if (sourceLines.length < 3 || !/^---[ \t]*$/.test(sourceLines[0])) {
    return null;
  }
  const second = sourceLines[1];
  if (
    second.trim() === "" ||
    /^---[ \t]*$/.test(second) ||
    (!second.includes(":") && !second.startsWith("#"))
  ) {
    return null;
  }
  for (let lineIdx = 2; lineIdx < sourceLines.length; lineIdx += 1) {
    const line = sourceLines[lineIdx];
    if (/^---[ \t]*$/.test(line)) {
      return lineIdx + 1;
    }
    if (
      line.trim() !== "" &&
      !line.includes(":") &&
      !/^(?:[ \t]+|-[ \t]?|#)/.test(line)
    ) {
      return null;
    }
  }
  return null;
}

function attachSourceBlockId(node, id) {
  return {
    ...node,
    attrs: { ...(node.attrs || {}), sourceBlockId: id },
  };
}

function blockRoundTripsSemantically(node, originalRaw) {
  let serialized;
  try {
    serialized = serializeBlock(node);
  } catch {
    return false;
  }
  if (normalizeForFidelity(serialized) === normalizeForFidelity(originalRaw)) {
    return true;
  }
  const env = {};
  const { tokens, protectedLines } = tokenizeMarkdown(serialized, env);
  if (env.references && Object.keys(env.references).length > 0) return false;
  const ctx = {
    sourceLines: splitSourceLines(serialized),
    protectedLines,
    preservedRawBlocks: 0,
    strippedUnsafeLinks: 0,
    unmodeledConstructs: new Set(),
  };
  const blocks = parseBlockRange(tokens, 0, tokens.length, ctx);
  if (
    blocks.length !== 1 ||
    blocks[0].type === "rawMarkdownBlock" ||
    ctx.preservedRawBlocks > 0 ||
    ctx.strippedUnsafeLinks > 0 ||
    ctx.unmodeledConstructs.size > 0
  ) {
    return false;
  }
  try {
    return canonicalNormalizedSnapshot(node) === canonicalNormalizedSnapshot(blocks[0]);
  } catch {
    return false;
  }
}

/**
 * Fidelity guard run before opening a page in the visual editor (C01, C56, C61).
 *
 * Isolates each top-level block with its original source lines and inter-block
 * blank lines in `sourceMap`. A block is visually editable when it holds only
 * constructs the editor models and its serialized form reads back as the same
 * block; while untouched, it is written verbatim from its original source lines,
 * and editing it rewrites only that block in canonical layout. Any block with
 * unmodeled content (images, raw HTML, indented code, empty/unsupported links)
 * becomes an opaque `rawMarkdownBlock` so the rest of the page stays visually
 * editable. Pages with cross-block constructs (reference definitions, mixed
 * line endings, or zero visually editable blocks) open in Raw Markdown with a
 * plain notice naming the reason and line number.
 */
export function checkVisualEditorFidelity(markdown) {
  const source = String(markdown ?? "");
  const { lineEnding, mixed: hasMixedLineEndings } = detectLineEndings(source);
  const lfSource = source.replace(/\r\n?/g, "\n");
  const sourceLines = lfSource.split("\n");
  const env = {};
  const { tokens, protectedLines } = tokenizeMarkdown(lfSource, env);

  const wholePageUnmodeled = new Set();
  if (env.references && Object.keys(env.references).length > 0) {
    wholePageUnmodeled.add("reference-style links");
  }

  let totalStrippedUnsafeLinks = 0;
  let totalPreservedRawBlocks = 0;
  let visualBlockCount = 0;
  let firstUnmodeledLine = null;
  let unmappedTopLevel = false;

  const docBlocks = [];
  const blockSourceEntries = new Map();
  let prevEndLine = 0;
  let prevId = null;
  let leadingPrefix = "";
  let firstBlockId = null;
  let lastBlockId = null;
  let blockCounter = 0;

  let idx = 0;

  // Preserve leading YAML front matter (`---\nkey: value\n---`) as one opaque rawMarkdownBlock
  // so it is never split into a rule plus editable Setext heading (C67).
  const frontMatterEndLine = findFrontMatterEndLine(sourceLines);
  if (frontMatterEndLine !== null) {
    let fmIdx = 0;
    let cleanBoundary = false;
    while (fmIdx < tokens.length) {
      const probeCtx = {
        sourceLines,
        protectedLines,
        preservedRawBlocks: 0,
        strippedUnsafeLinks: 0,
        unmodeledConstructs: new Set(),
      };
      const parsed = parseOneBlock(tokens, fmIdx, probeCtx);
      if (!parsed.node) {
        fmIdx = parsed.nextIdx;
        continue;
      }
      if (!Array.isArray(parsed.map) || parsed.map.length < 2) break;
      if (parsed.map[0] >= frontMatterEndLine) {
        cleanBoundary = true;
        break;
      }
      if (parsed.map[1] > frontMatterEndLine) {
        cleanBoundary = false;
        break;
      }
      fmIdx = parsed.nextIdx;
      if (parsed.map[1] === frontMatterEndLine) {
        cleanBoundary = true;
        break;
      }
    }
    if (fmIdx >= tokens.length && frontMatterEndLine <= sourceLines.length) {
      cleanBoundary = true;
    }
    if (cleanBoundary) {
      const originalRaw = sourceLines.slice(0, frontMatterEndLine).join("\n");
      const id = `b${blockCounter}`;
      blockCounter += 1;
      firstBlockId = id;
      lastBlockId = id;
      prevId = id;
      prevEndLine = frontMatterEndLine;
      totalPreservedRawBlocks += 1;
      wholePageUnmodeled.add("YAML front matter");
      if (firstUnmodeledLine === null) firstUnmodeledLine = 1;
      const fmNode = attachSourceBlockId(
        { type: "rawMarkdownBlock", attrs: { raw: originalRaw } },
        id,
      );
      docBlocks.push(fmNode);
      blockSourceEntries.set(id, {
        raw: originalRaw,
        snapshot: canonicalNormalizedSnapshot(fmNode),
        prevId: null,
        sepFromPrev: "",
        marker: null,
      });
      idx = fmIdx;
    }
  }

  while (idx < tokens.length) {
    const blockCtx = {
      sourceLines,
      protectedLines,
      preservedRawBlocks: 0,
      strippedUnsafeLinks: 0,
      unmodeledConstructs: new Set(),
    };
    const parsed = parseOneBlock(tokens, idx, blockCtx);
    idx = parsed.nextIdx;
    totalStrippedUnsafeLinks += blockCtx.strippedUnsafeLinks;
    if (!parsed.node) continue;

    if (
      !Array.isArray(parsed.map) ||
      parsed.map.length < 2 ||
      parsed.map[0] < prevEndLine ||
      parsed.map[1] > sourceLines.length
    ) {
      unmappedTopLevel = true;
      break;
    }

    const [startLine, endLine] = parsed.map;
    const originalRaw = sourceLines.slice(startLine, endLine).join("\n");
    const id = `b${blockCounter}`;
    blockCounter += 1;

    let sepFromPrev = "";
    if (prevId === null) {
      if (startLine > 0) {
        leadingPrefix = `${sourceLines.slice(0, startLine).join("\n")}\n`;
      }
      firstBlockId = id;
    } else {
      const gapLines = sourceLines.slice(prevEndLine, startLine);
      sepFromPrev = `\n${gapLines.map(line => `${line}\n`).join("")}`;
    }

    let finalNode = parsed.node;
    let isRaw = finalNode.type === "rawMarkdownBlock";

    if (!isRaw) {
      if (blockContainsDisallowedLink(originalRaw)) {
        blockCtx.unmodeledConstructs.add("link with an address the editor cannot keep");
      }
      if (blockContainsRawHtml(originalRaw)) {
        blockCtx.unmodeledConstructs.add("raw HTML");
      }
      const hasNestedRaw = blockCtx.preservedRawBlocks > 0;
      const canEditVisually =
        !hasNestedRaw &&
        blockCtx.unmodeledConstructs.size === 0 &&
        blockCtx.strippedUnsafeLinks === 0 &&
        blockRoundTripsSemantically(finalNode, originalRaw);
      if (!canEditVisually) {
        for (const item of blockCtx.unmodeledConstructs) wholePageUnmodeled.add(item);
        if (blockCtx.strippedUnsafeLinks > 0) {
          wholePageUnmodeled.add("links with unsupported or empty addresses");
        }
        if (firstUnmodeledLine === null) firstUnmodeledLine = startLine + 1;
        finalNode = { type: "rawMarkdownBlock", attrs: { raw: originalRaw } };
        isRaw = true;
      }
    } else if (firstUnmodeledLine === null) {
      firstUnmodeledLine = startLine + 1;
    }

    if (isRaw) {
      totalPreservedRawBlocks += 1;
    } else {
      visualBlockCount += 1;
    }

    const nodeWithId = attachSourceBlockId(finalNode, id);
    docBlocks.push(nodeWithId);
    blockSourceEntries.set(id, {
      raw: originalRaw,
      snapshot: canonicalNormalizedSnapshot(nodeWithId),
      prevId,
      sepFromPrev,
      marker:
        isUnorderedListType(finalNode.type) || finalNode.type === "orderedList"
          ? resolveListMarkerChar(finalNode)
          : null,
    });

    prevEndLine = endLine;
    prevId = id;
    lastBlockId = id;
  }

  let trailingSuffix = "";
  if (docBlocks.length > 0 && prevEndLine < sourceLines.length) {
    trailingSuffix = `\n${sourceLines.slice(prevEndLine).join("\n")}`;
  }

  const sourceMap = {
    lineEnding,
    leadingPrefix,
    trailingSuffix,
    firstBlockId,
    lastBlockId,
    blocks: blockSourceEntries,
  };

  const doc = { type: "doc", content: docBlocks };
  let roundTripped = "";
  let exactMatch = false;
  if (!unmappedTopLevel && !hasMixedLineEndings) {
    try {
      roundTripped = serializeDocToMarkdown(doc, sourceMap);
      exactMatch = roundTripped === source;
    } catch {
      exactMatch = false;
    }
  }
  // Empty documents (or whitespace-only documents) normalize cleanly when empty.
  if (docBlocks.length === 0 && source.trim() === "") {
    exactMatch = source === "" || normalizeForFidelity(source) === "";
  }

  const hasCrossBlockRefs = Boolean(env.references && Object.keys(env.references).length > 0);
  const allBlocksRaw = docBlocks.length > 0 && visualBlockCount === 0;
  const safeForVisual =
    !hasMixedLineEndings &&
    !hasCrossBlockRefs &&
    !unmappedTopLevel &&
    !allBlocksRaw &&
    exactMatch;

  let firstDiffLine = null;
  let reason = "";
  if (!safeForVisual) {
    if (hasMixedLineEndings) {
      reason = "This page mixes different line endings. Opened in Raw Markdown to keep every character intact.";
    } else if (hasCrossBlockRefs) {
      firstDiffLine = findReferenceDefinitionLine(sourceLines);
      const lineHint = firstDiffLine ? ` (starting around line ${firstDiffLine})` : "";
      reason = `This page uses reference-style links${lineHint} that span multiple blocks. Opened in Raw Markdown to keep every character intact.`;
    } else if (allBlocksRaw) {
      firstDiffLine = firstUnmodeledLine || 1;
      const list = wholePageUnmodeled.size > 0 ? ` (${[...wholePageUnmodeled].join(", ")})` : "";
      reason = `This page uses Markdown formatting${list} starting at line ${firstDiffLine} that the visual editor cannot edit directly. Opened in Raw Markdown to keep every character intact.`;
    } else {
      firstDiffLine = findFirstDiffLine(source, roundTripped);
      const lineHint = firstDiffLine ? ` (first difference at line ${firstDiffLine})` : "";
      reason = `This page uses Markdown formatting${lineHint} that the visual editor would reformat on save. Opened in Raw Markdown to keep every character intact.`;
    }
  }

  return {
    safeForVisual,
    doc,
    sourceMap,
    roundTripped,
    reason,
    firstDiffLine,
    lineEnding,
    visualBlocks: visualBlockCount,
    preservedRawBlocks: totalPreservedRawBlocks,
    strippedUnsafeLinks: totalStrippedUnsafeLinks,
    unmodeledConstructs: [...wholePageUnmodeled],
  };
}

/* -------------------------------------------------------------------------- */
/*  Save-time round-trip check for the visual editor (C55, C60)               */
/* -------------------------------------------------------------------------- */

function pushNormalizedText(out, text, marks) {
  if (!text) return;
  const norm = marks.length > 0 ? { type: "text", text, marks } : { type: "text", text };
  const prev = out[out.length - 1];
  if (
    prev &&
    prev.type === "text" &&
    JSON.stringify(prev.marks || []) === JSON.stringify(norm.marks || [])
  ) {
    prev.text += norm.text;
  } else {
    out.push(norm);
  }
}

function normalizeInlineListForEquivalence(nodes, { inTable = false, inHeading = false } = {}) {
  const trimmed = trimInlineItems(preprocessInlineNodesForMarkRuns(nodes), { inTable, inHeading });
  const out = [];
  for (const item of trimmed) {
    if (item.type === "text") {
      const allMarks = [];
      for (const m of item.outerMarks) {
        if (m.type === "link") {
          const href = markdownParser.normalizeLink(String(m.attrs?.href ?? ""));
          const title = m.attrs?.title || null;
          allMarks.push(title ? { type: "link", attrs: { href, title } } : { type: "link", attrs: { href } });
        } else {
          allMarks.push({ type: m.type });
        }
      }
      if (item.hasCode) allMarks.push({ type: "code" });
      allMarks.sort((a, b) => a.type.localeCompare(b.type));

      const hasEmphasis = !item.hasCode && allMarks.some(m => EMPHASIS_MARKS.has(m.type));
      if (hasEmphasis) {
        // Ignore bold/italic/strike marks on Unicode whitespace chunks (C60, C68),
        // while keeping code and link marks on spaces exact.
        const spaceMarks = allMarks.filter(m => !EMPHASIS_MARKS.has(m.type));
        for (const chunk of splitByUnicodeWs(item.text)) {
          pushNormalizedText(out, chunk.text, chunk.isWs ? spaceMarks : allMarks);
        }
      } else {
        pushNormalizedText(out, item.text, allMarks);
      }
    } else if (item.type === "softBreak") {
      const linkMarks = item.outerMarks
        .filter(m => m.type === "link")
        .map(m => {
          const href = markdownParser.normalizeLink(String(m.attrs?.href ?? ""));
          const title = m.attrs?.title || null;
          return title ? { type: "link", attrs: { href, title } } : { type: "link", attrs: { href } };
        });
      out.push(linkMarks.length > 0 ? { type: "softBreak", marks: linkMarks } : { type: "softBreak" });
    } else {
      out.push(normalizeNodeForEquivalence(item.node));
    }
  }
  return out;
}

function normalizeTableCellForEquivalence(cell) {
  const inline = [];
  const blocks = Array.isArray(cell.content) ? cell.content : [];
  let first = true;
  for (const blk of blocks) {
    const chunk = normalizeInlineListForEquivalence(blk.content || [], { inTable: true });
    if (chunk.length === 0) continue;
    if (!first) inline.push({ type: "text", text: " " });
    inline.push(...chunk);
    first = false;
  }
  // Merge adjacent plain text spaces created by paragraph joining.
  const merged = [];
  for (const item of inline) {
    if (item.type === "text") {
      pushNormalizedText(merged, item.text, item.marks || []);
    } else {
      merged.push(item);
    }
  }
  const out = { type: cell.type };
  const attrs = {};
  if (cell.attrs?.align) attrs.align = cell.attrs.align;
  // Preserve merged cell spans (>1) so cell merges are never treated as untouched (C60).
  const colspan = Number(cell.attrs?.colspan ?? 1);
  const rowspan = Number(cell.attrs?.rowspan ?? 1);
  if (colspan > 1) attrs.colspan = colspan;
  if (rowspan > 1) attrs.rowspan = rowspan;
  if (Object.keys(attrs).length > 0) out.attrs = attrs;
  out.content = [{ type: "paragraph", ...(merged.length > 0 ? { content: merged } : {}) }];
  return out;
}

function normalizeNodeForEquivalence(node) {
  if (Array.isArray(node)) {
    const out = [];
    for (const item of node) {
      if (isEmptyParagraph(item)) continue;
      out.push(normalizeNodeForEquivalence(item));
    }
    return out;
  }
  if (!node || typeof node !== "object") return node;
  if (typeof node.type !== "string") {
    throw new CodecSerializationError("Cannot serialize node with missing type.", {
      code: "UNSUPPORTED_BLOCK_NODE",
    });
  }
  if (!KNOWN_BLOCK_TYPES.has(node.type) && !KNOWN_INLINE_TYPES.has(node.type) && !KNOWN_MARK_TYPES.has(node.type)) {
    throw new CodecSerializationError(`Cannot serialize unsupported node type "${node.type}".`, {
      code: "UNSUPPORTED_BLOCK_NODE",
      nodeType: node.type,
    });
  }
  if (node.type === "tableCell" || node.type === "tableHeader") {
    return normalizeTableCellForEquivalence(node);
  }
  if (node.type === "rawMarkdownBlock") {
    return { type: "rawMarkdownBlock", attrs: { raw: String(node.attrs?.raw ?? "") } };
  }

  const out = { type: node.type };
  const isListNode = isUnorderedListType(node.type) || node.type === "orderedList";
  if ((node.attrs && typeof node.attrs === "object") || isListNode) {
    const rawAttrs = node.attrs && typeof node.attrs === "object" ? node.attrs : {};
    const allowedKeys = KNOWN_NODE_ATTRS[node.type] || KNOWN_MARK_ATTRS[node.type] || [];
    const a = {};
    for (const key of allowedKeys) {
      const val = rawAttrs[key];
      if (val === null || val === undefined) continue;
      a[key] = val;
    }
    if (isListNode) {
      const tight = effectiveListTight(node);
      if (tight) delete a.tight;
      else a.tight = false;
    } else if (a.tight === true) {
      delete a.tight;
    }
    delete a.marker;
    delete a.delimiter;
    if (a.title === "") delete a.title;
    delete a.pipeEscaped;
    if (a.singleLine === false) delete a.singleLine;
    if (a.start === 1) delete a.start;
    if (node.type === "callout" && typeof a.calloutType === "string") {
      a.calloutType = a.calloutType.toLowerCase();
    }
    if (node.type === "callout" && typeof a.title === "string") {
      a.title = a.title.trim();
      if (!a.title) delete a.title;
    }
    if (node.type === "wikilink") {
      if (typeof a.target === "string") a.target = a.target.trim();
      if (a.label === "" || a.label === a.target) delete a.label;
    }
    if (node.type === "mathInline" && typeof a.tex === "string") {
      a.tex = a.tex.trim().replace(/(?<!\\)\$/g, "\\$");
    }
    if (node.type === "mathBlock" && typeof a.tex === "string") {
      a.tex = a.tex.trim();
    }
    if (node.type === "codeBlock" && typeof a.language === "string") {
      a.language = a.language.trim().replace(/[\r\n`]/g, "");
      if (!a.language) delete a.language;
    }
    if (node.type === "footnoteDefinition" && typeof a.id === "string") {
      a.id = a.id.trim();
    }
    if (node.type === "footnoteRef" && typeof a.id === "string") {
      a.id = a.id.trim();
    }
    if (Object.keys(a).length > 0) out.attrs = a;
  }
  if (node.text !== undefined) out.text = node.text;
  if (Array.isArray(node.marks) && node.marks.length > 0) {
    // Always validate mark types so unknown marks are refused, but ignore known marks on
    // non-text inline atoms (wikilink, hardBreak, mathInline, footnoteRef) since Markdown
    // parsers never set marks on them (C64).
    for (const m of node.marks) {
      if (!m || typeof m.type !== "string" || !KNOWN_MARK_TYPES.has(m.type)) {
        throw new CodecSerializationError(
          `Cannot serialize unsupported mark type "${m?.type ?? "unknown"}".`,
          { code: "UNSUPPORTED_MARK", markType: m?.type ?? null },
        );
      }
    }
    if (node.type === "text") {
      out.marks = node.marks
        .map(m => normalizeNodeForEquivalence(m))
        .sort((x, y) => String(x.type).localeCompare(String(y.type)));
    }
  }
  if (Array.isArray(node.content) && node.content.length > 0) {
    let children;
    if (node.type === "paragraph") {
      children = normalizeInlineListForEquivalence(node.content, { inTable: false, inHeading: false });
    } else if (node.type === "heading") {
      children = normalizeInlineListForEquivalence(node.content, { inTable: false, inHeading: true });
    } else if (EMPTY_PARAGRAPH_DROPPING_CONTAINERS.has(node.type)) {
      children = normalizeNodeForEquivalence(node.content);
    } else {
      children = node.content.map(c => normalizeNodeForEquivalence(c));
    }
    if (children.length > 0) out.content = children;
  }
  return out;
}

function extractNodePreviewText(node, maxChars = 48) {
  const parts = [];
  let len = 0;
  const push = str => {
    if (!str || len >= maxChars) return;
    parts.push(str);
    len += str.length;
  };
  const walk = cur => {
    if (!cur || len >= maxChars) return;
    if (typeof cur.text === "string" && cur.text) {
      push(cur.text);
    } else if (cur.type === "hardBreak" || cur.type === "softBreak") {
      push(" ");
    } else if (cur.type === "wikilink") {
      const label = cur.attrs?.label || cur.attrs?.target || "";
      push(`[[${label}]]`);
    } else if (cur.type === "mathInline" || cur.type === "mathBlock") {
      push(String(cur.attrs?.tex || ""));
    } else if (cur.type === "mermaidBlock") {
      push(String(cur.attrs?.source || ""));
    } else if (cur.type === "rawMarkdownBlock") {
      push(String(cur.attrs?.raw || ""));
    } else if (Array.isArray(cur.content)) {
      const isInlineContainer = cur.type === "paragraph" || cur.type === "heading";
      for (let i = 0; i < cur.content.length; i += 1) {
        if (len >= maxChars) break;
        if (!isInlineContainer && i > 0 && parts.length > 0) push(" ");
        walk(cur.content[i]);
      }
    }
  };
  walk(node);
  const compact = parts.join("").replace(/\s+/g, " ").trim();
  if (compact.length <= maxChars) return compact;
  return `${compact.slice(0, maxChars - 1)}…`;
}

function describeBlockKind(node) {
  if (!node || typeof node.type !== "string") return "block";
  const labels = {
    paragraph: "paragraph",
    heading: "heading",
    bulletList: "bullet list",
    orderedList: "numbered list",
    taskList: "task list",
    table: "table",
    blockquote: "quote",
    callout: "callout",
    codeBlock: "code block",
    mermaidBlock: "diagram",
    mathBlock: "math block",
    footnoteDefinition: "footnote",
    horizontalRule: "divider",
    rawMarkdownBlock: "raw Markdown block",
  };
  return labels[node.type] || node.type;
}

function describeFirstDiffBlock(expectedNorm, actualNorm) {
  const expBlocks = Array.isArray(expectedNorm?.content) ? expectedNorm.content : [];
  const actBlocks = Array.isArray(actualNorm?.content) ? actualNorm.content : [];
  const max = Math.max(expBlocks.length, actBlocks.length);
  for (let idx = 0; idx < max; idx += 1) {
    if (JSON.stringify(expBlocks[idx]) !== JSON.stringify(actBlocks[idx])) {
      const ref = expBlocks[idx] || actBlocks[idx];
      const kind = describeBlockKind(ref);
      const preview = extractNodePreviewText(ref);
      const excerpt = preview ? ` starting with "${preview}"` : "";
      return {
        diffBlockIndex: idx + 1,
        description: `block ${idx + 1} (${kind}${excerpt})`,
      };
    }
  }
  return { diffBlockIndex: null, description: "this page" };
}

function findUnsupportedLinksInDoc(doc) {
  const dropped = [];
  const topBlocks = (Array.isArray(doc?.content) ? doc.content : []).filter(
    b => !isEmptyParagraph(b),
  );
  const walk = (node, blockIndex, kind) => {
    if (!node || typeof node !== "object") return;
    if (node.type === "rawMarkdownBlock") return;
    if (Array.isArray(node.marks)) {
      for (const mark of node.marks) {
        if (mark?.type === "link") {
          const rawHref = String(mark.attrs?.href ?? "").trim();
          if (rawHref && !isSafeLinkHref(rawHref)) {
            dropped.push({ blockIndex, kind, href: rawHref });
          }
        }
      }
    }
    if (Array.isArray(node.content)) {
      for (const child of node.content) {
        walk(child, blockIndex, kind);
      }
    }
  };
  for (let idx = 0; idx < topBlocks.length; idx += 1) {
    walk(topBlocks[idx], idx + 1, describeBlockKind(topBlocks[idx]));
  }
  return dropped;
}

/**
 * Serializes `doc` and immediately verifies that parsing the resulting Markdown
 * reproduces the same document structure and stays safe for the visual editor
 * (C55, C60, C64 save-time safety check). Never throws; returns
 * `{ ok, markdown, error, code, diffBlockIndex }`.
 */
export function serializeDocChecked(doc, sourceMap = null) {
  let markdown = null;
  try {
    markdown = serializeDocToMarkdown(doc, sourceMap);

    // Refuse silently dropping non-empty links whose scheme/address is not allowed (C64).
    const droppedLinks = findUnsupportedLinksInDoc(doc);
    if (droppedLinks.length > 0) {
      const first = droppedLinks[0];
      const shownHref = first.href.length > 80 ? `${first.href.slice(0, 79)}…` : first.href;
      return {
        ok: false,
        markdown,
        error: `Cannot save because block ${first.blockIndex} (${first.kind}) has a link with an unsupported address ("${shownHref}"). Use http://, https://, mailto:, or a relative path, or undo the last change.`,
        code: "UNSUPPORTED_LINK_ADDRESS",
        diffBlockIndex: first.blockIndex,
        droppedLinks,
      };
    }

    // If the doc contains rawMarkdownBlock nodes, verify via checkVisualEditorFidelity
    // (since plain parseMarkdownToDoc re-parses rawMarkdownBlock content as Markdown).
    const hasRawBlocks = Array.isArray(doc?.content) && doc.content.some(n => n.type === "rawMarkdownBlock");
    const expectedNorm = normalizeNodeForEquivalence(doc);
    const actualDoc = hasRawBlocks ? checkVisualEditorFidelity(markdown).doc : parseMarkdownToDoc(markdown);
    const actualNorm = normalizeNodeForEquivalence(actualDoc);

    if (JSON.stringify(expectedNorm) !== JSON.stringify(actualNorm)) {
      const { diffBlockIndex, description } = describeFirstDiffBlock(expectedNorm, actualNorm);
      return {
        ok: false,
        markdown,
        error: `Cannot save this change because it would alter how ${description} reads back in Markdown. Undo your changes to that block (Ctrl+Z) to keep editing.`,
        code: "ROUND_TRIP_MISMATCH",
        diffBlockIndex,
      };
    }
    return {
      ok: true,
      markdown,
      error: "",
      code: null,
      diffBlockIndex: null,
    };
  } catch (err) {
    return {
      ok: false,
      markdown,
      error: err?.message || "Could not convert this document to Markdown safely.",
      code: err?.code || "SERIALIZATION_ERROR",
      diffBlockIndex: null,
    };
  }
}
