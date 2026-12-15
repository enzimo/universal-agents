/**
 * Single shared markdown-it tokenizer for the Knowledge workspace (C02).
 *
 * Both the editorial reader (`reader.mjs`) and the TipTap/ProseMirror codec
 * (`codec.mjs`) consume token streams produced by this module so the reader
 * and editor agree on every Markdown construct (GFM tables, strikethrough,
 * callouts, task lists, inline/block math, wikilinks, footnotes, and safe URLs).
 */

import MarkdownIt from "markdown-it";
import { isSafeImageSrc, isSafeLinkHref } from "./urls.mjs";
import {
  escapeWikilinkPipesInLine,
  findInlineMathEnd,
  hasOddPrecedingBackslashes,
  matchInlineMathEnd,
  matchWikilinkAt,
  parseWikilinkParts,
} from "./wikilinks.mjs";

export { findInlineMathEnd, matchInlineMathEnd };

export const MARKDOWN_MAX_NESTING = 100;
export const CALLOUT_TYPES = Object.freeze(["note", "tip", "important", "warning", "caution"]);
const CALLOUT_HEADER_RE = /^\[!(NOTE|TIP|IMPORTANT|WARNING|CAUTION)\](?:[ \t]+([^\r\n]*))?(?:\r?\n|$)/i;
const TASK_PREFIX_RE = /^\[( |x|X)\](?:[ \t]+|$)/;
const FOOTNOTE_DEF_RE = /^\[\^([A-Za-z0-9_-]{1,64})\]:[ \t]*(.*)$/;
const FOOTNOTE_REF_RE = /\[\^([A-Za-z0-9_-]{1,64})\]/y;
const LINE_SPLIT_RE = /[^\r\n]*(?:\r\n|\r|\n|$)/g;

function mathBlockRule(state, startLine, endLine, silent) {
  const pos = state.bMarks[startLine] + state.tShift[startLine];
  const max = state.eMarks[startLine];
  const first = state.src.slice(pos, max).trim();
  if (!first.startsWith("$$")) return false;
  if (first !== "$$" && first.endsWith("$$") && first.length > 4) {
    if (silent) return true;
    const token = state.push("math_block", "div", 0);
    token.block = true;
    token.content = first.slice(2, -2).trim();
    token.map = [startLine, startLine + 1];
    token.meta = { singleLine: true };
    state.line = startLine + 1;
    return true;
  }
  if (first !== "$$") return false;
  let nextLine = startLine + 1;
  let found = false;
  while (nextLine < endLine) {
    const linePos = state.bMarks[nextLine] + state.tShift[nextLine];
    const lineMax = state.eMarks[nextLine];
    if (state.src.slice(linePos, lineMax).trim() === "$$") {
      found = true;
      break;
    }
    nextLine += 1;
  }
  if (!found) return false;
  if (silent) return true;
  const lines = [];
  for (let idx = startLine + 1; idx < nextLine; idx += 1) {
    lines.push(state.src.slice(state.bMarks[idx], state.eMarks[idx]));
  }
  const token = state.push("math_block", "div", 0);
  token.block = true;
  token.content = lines.join("\n").trim();
  token.map = [startLine, nextLine + 1];
  token.meta = { singleLine: false };
  state.line = nextLine + 1;
  return true;
}

function footnoteDefRule(state, startLine, endLine, silent) {
  if (state.sCount[startLine] - state.blkIndent >= 4) return false;
  const pos = state.bMarks[startLine] + state.tShift[startLine];
  const max = state.eMarks[startLine];
  const firstLine = state.src.slice(pos, max);
  const match = FOOTNOTE_DEF_RE.exec(firstLine);
  if (!match) return false;
  if (silent) return true;

  const id = match[1];
  const contentLines = [match[2]];
  let nextLine = startLine + 1;
  while (nextLine < endLine) {
    const lineStart = state.bMarks[nextLine];
    const lineMax = state.eMarks[nextLine];
    const rawLine = state.src.slice(lineStart, lineMax);
    const trimmed = state.src.slice(lineStart + state.tShift[nextLine], lineMax);
    if (!trimmed.trim()) break;
    if (state.sCount[nextLine] - state.blkIndent >= 2) {
      const contentStart = state.blkIndent > 0
        ? lineStart + state.tShift[nextLine]
        : lineStart;
      const lineBody = state.src.slice(contentStart, lineMax);
      contentLines.push(state.blkIndent > 0 ? lineBody : lineBody.replace(/^ {1,4}|\t/, ""));
      nextLine += 1;
      continue;
    }
    break;
  }

  const open = state.push("footnote_def_open", "div", 1);
  open.block = true;
  open.map = [startLine, nextLine];
  open.meta = { id };

  const inlineTok = state.push("inline", "", 0);
  inlineTok.content = contentLines.join("\n").trim();
  inlineTok.map = [startLine, nextLine];
  inlineTok.children = [];

  const close = state.push("footnote_def_close", "div", -1);
  close.block = true;
  close.meta = { id };

  state.line = nextLine;
  return true;
}

function inlineMathRule(state, silent) {
  const pos = state.pos;
  const end = matchInlineMathEnd(state.src, pos, state.posMax);
  if (end === -1) return false;
  if (!silent) {
    const token = state.push("math_inline", "span", 0);
    token.content = state.src.slice(pos + 1, end);
  }
  state.pos = end + 1;
  return true;
}

function wikilinkInlineRule(state, silent) {
  const match = matchWikilinkAt(state.src, state.pos);
  if (!match) return false;
  if (!silent) {
    const [raw, rawTarget, slash, rawLabel] = match;
    const token = state.push("wikilink", "span", 0);
    token.content = raw;
    token.meta = {
      raw,
      target: rawTarget.trim(),
      label: rawLabel !== undefined ? rawLabel.replace(/\\\|/g, "|").trim() : null,
      rawLabel: rawLabel !== undefined ? rawLabel : null,
      pipeEscaped: slash === "\\",
    };
  }
  state.pos += match[0].length;
  return true;
}

function footnoteRefInlineRule(state, silent) {
  if (state.src[state.pos] !== "[" || state.src[state.pos + 1] !== "^") return false;
  if (hasOddPrecedingBackslashes(state.src, state.pos)) return false;
  FOOTNOTE_REF_RE.lastIndex = state.pos;
  const match = FOOTNOTE_REF_RE.exec(state.src);
  if (!match) return false;
  // Do not match a footnote definition header `[^id]:`.
  if (state.src[state.pos + match[0].length] === ":") return false;
  if (!silent) {
    const token = state.push("footnote_ref", "sup", 0);
    token.content = match[1];
    token.meta = { id: match[1] };
  }
  state.pos += match[0].length;
  return true;
}

function findMatchingClose(tokens, openIndex, openType, closeType) {
  let depth = 0;
  for (let idx = openIndex; idx < tokens.length; idx += 1) {
    if (tokens[idx].type === openType) depth += 1;
    else if (tokens[idx].type === closeType) {
      depth -= 1;
      if (depth === 0) return idx;
    }
  }
  return -1;
}

function dropFirstLineFromInline(inlineToken, headerLen) {
  inlineToken.content = inlineToken.content.slice(headerLen);
  if (!Array.isArray(inlineToken.children)) return;
  const breakIdx = inlineToken.children.findIndex(
    child => child.type === "softbreak" || child.type === "hardbreak",
  );
  if (breakIdx === -1) {
    inlineToken.children = [];
  } else {
    inlineToken.children = inlineToken.children.slice(breakIdx + 1);
  }
}

function calloutCoreRule(state) {
  const tokens = state.tokens;
  for (let idx = 0; idx < tokens.length; idx += 1) {
    if (tokens[idx].type !== "blockquote_open") continue;
    const closeIdx = findMatchingClose(tokens, idx, "blockquote_open", "blockquote_close");
    if (closeIdx === -1) continue;
    const firstParaOpen = tokens[idx + 1];
    const firstInline = tokens[idx + 2];
    const firstParaClose = tokens[idx + 3];
    if (
      !firstParaOpen ||
      firstParaOpen.type !== "paragraph_open" ||
      !firstInline ||
      firstInline.type !== "inline" ||
      !firstParaClose ||
      firstParaClose.type !== "paragraph_close"
    ) {
      continue;
    }
    const match = CALLOUT_HEADER_RE.exec(firstInline.content);
    if (!match) continue;
    const calloutType = match[1].toLowerCase();
    const title = (match[2] || "").trim();
    tokens[idx].type = "callout_open";
    tokens[idx].meta = { ...(tokens[idx].meta || {}), calloutType, title };
    tokens[closeIdx].type = "callout_close";
    tokens[closeIdx].meta = { ...(tokens[closeIdx].meta || {}), calloutType, title };

    dropFirstLineFromInline(firstInline, match[0].length);
    if (!firstInline.content && (!firstInline.children || firstInline.children.length === 0)) {
      tokens.splice(idx + 1, 3);
    }
  }
}

function taskListCoreRule(state) {
  const tokens = state.tokens;
  for (let idx = 0; idx < tokens.length; idx += 1) {
    if (tokens[idx].type !== "bullet_list_open") continue;
    const closeIdx = findMatchingClose(tokens, idx, "bullet_list_open", "bullet_list_close");
    if (closeIdx === -1) continue;

    // Collect direct list_item_open indices inside this bullet_list.
    const itemEntries = [];
    let nestedDepth = 0;
    let allTasks = true;
    for (let j = idx + 1; j < closeIdx; j += 1) {
      const tok = tokens[j];
      if (tok.type === "bullet_list_open" || tok.type === "ordered_list_open") {
        nestedDepth += 1;
        continue;
      }
      if (tok.type === "bullet_list_close" || tok.type === "ordered_list_close") {
        nestedDepth -= 1;
        continue;
      }
      if (nestedDepth !== 0 || tok.type !== "list_item_open") continue;
      const paraOpen = tokens[j + 1];
      const inlineTok = tokens[j + 2];
      const firstChild = inlineTok && Array.isArray(inlineTok.children) ? inlineTok.children[0] : null;
      if (
        !paraOpen ||
        paraOpen.type !== "paragraph_open" ||
        !inlineTok ||
        inlineTok.type !== "inline" ||
        !firstChild ||
        firstChild.type !== "text"
      ) {
        allTasks = false;
        break;
      }
      const match = TASK_PREFIX_RE.exec(firstChild.content);
      if (!match) {
        allTasks = false;
        break;
      }
      itemEntries.push({
        itemOpen: tok,
        inlineTok,
        firstChild,
        checked: match[1].toLowerCase() === "x",
        stripLen: match[0].length,
      });
    }

    if (!allTasks || itemEntries.length === 0) continue;
    tokens[idx].meta = { ...(tokens[idx].meta || {}), isTaskList: true };
    tokens[closeIdx].meta = { ...(tokens[closeIdx].meta || {}), isTaskList: true };
    for (const entry of itemEntries) {
      entry.itemOpen.meta = {
        ...(entry.itemOpen.meta || {}),
        isTask: true,
        checked: entry.checked,
      };
      entry.inlineTok.content = entry.inlineTok.content.slice(entry.stripLen);
      entry.firstChild.content = entry.firstChild.content.slice(entry.stripLen);
      if (!entry.firstChild.content) {
        entry.inlineTok.children.shift();
      }
    }
  }
}

export function createMarkdownParser({ blockOnly = false, permissiveLinks = false, html = false } = {}) {
  const md = new MarkdownIt("commonmark", {
    html: Boolean(html),
    linkify: false,
    typographer: false,
    maxNesting: MARKDOWN_MAX_NESTING,
  }).enable(["table", "strikethrough"]);

  md.validateLink = permissiveLinks ? () => true : url => isSafeLinkHref(url) || isSafeImageSrc(url);
  md.block.ruler.before("fence", "math_block", mathBlockRule, {
    alt: ["paragraph", "reference", "blockquote"],
  });
  md.block.ruler.before("reference", "footnote_def", footnoteDefRule, {
    alt: ["paragraph", "reference", "blockquote"],
  });

  if (blockOnly) {
    md.core.ruler.disable(["inline"]);
    return md;
  }

  md.inline.ruler.after("backticks", "math_inline", inlineMathRule);
  md.inline.ruler.after("math_inline", "wikilink", wikilinkInlineRule);
  md.inline.ruler.after("wikilink", "footnote_ref", footnoteRefInlineRule);
  md.core.ruler.after("inline", "ua_callouts", calloutCoreRule);
  md.core.ruler.after("ua_callouts", "ua_task_lists", taskListCoreRule);
  return md;
}

export const markdownParser = createMarkdownParser();
const blockOnlyParser = createMarkdownParser({ blockOnly: true });
const permissiveLinkParser = createMarkdownParser({ permissiveLinks: true });
const htmlDetectParser = createMarkdownParser({ html: true });

/**
 * Returns true when `blockRaw` contains CommonMark raw HTML or HTML comments
 * (block-level or inline) outside code/math spans so the visual editor keeps
 * the block verbatim as an opaque `rawMarkdownBlock` instead of silently
 * escaping `<tag>` or `<!-- comment -->` on edit (F8).
 */
export function blockContainsRawHtml(blockRaw) {
  const raw = String(blockRaw ?? "");
  if (!raw.includes("<")) return false;
  const tokens = htmlDetectParser.parse(raw, {});
  for (const tok of tokens) {
    if (tok.type === "html_block") return true;
    if (tok.type === "inline" && Array.isArray(tok.children)) {
      for (const child of tok.children) {
        if (child.type === "html_inline") return true;
      }
    }
  }
  return false;
}

/**
 * Returns true when `blockRaw` contains a CommonMark link, autolink, or image
 * whose address `isSafeLinkHref` / `isSafeImageSrc` rejects (e.g. `tel:`, `ftp:`,
 * `obsidian:`, `file:`) so the visual editor preserves the block verbatim
 * instead of escaping or corrupting it (C71, C77.3).
 */
export function blockContainsDisallowedLink(blockRaw) {
  const raw = String(blockRaw ?? "");
  if (!raw.includes("](") && !raw.includes("<")) return false;
  const tokens = permissiveLinkParser.parse(raw, {});
  for (const tok of tokens) {
    if (tok.type !== "inline" || !Array.isArray(tok.children)) continue;
    for (const child of tok.children) {
      if (child.type === "link_open") {
        const href = String(child.attrGet("href") ?? "").trim();
        if (href && !isSafeLinkHref(href)) {
          return true;
        }
      } else if (child.type === "image") {
        const src = String(child.attrGet("src") ?? "").trim();
        if (src && !isSafeImageSrc(src)) {
          return true;
        }
      }
    }
  }
  return false;
}

function splitMarkdownLines(source) {
  const matches = source.match(LINE_SPLIT_RE) || [];
  if (matches.length && matches[matches.length - 1] === "") matches.pop();
  return matches;
}

function extractTableLineSet(tokens) {
  const lines = new Set();
  for (const tok of tokens) {
    if (tok.type === "tr_open" && tok.map) {
      for (let ln = tok.map[0]; ln < tok.map[1]; ln += 1) lines.add(ln);
    }
  }
  return lines;
}

function protectTableWikilinksForParse(source) {
  if (!source.includes("[[") || !source.includes("|")) {
    return { text: source, protectedLines: new Set() };
  }
  const lines = splitMarkdownLines(source);
  const rawTokens = blockOnlyParser.parse(source, {});
  const rawTableLines = extractTableLineSet(rawTokens);
  const verbatimLines = new Set();
  for (const tok of rawTokens) {
    if ((tok.type === "fence" || tok.type === "code_block" || tok.type === "math_block") && tok.map) {
      for (let ln = tok.map[0]; ln < tok.map[1]; ln += 1) verbatimLines.add(ln);
    }
  }
  const protectedLines = new Set();
  const probeLines = lines.map((line, idx) => {
    if (verbatimLines.has(idx) || !line.includes("[[") || !line.includes("|")) return line;
    const escaped = escapeWikilinkPipesInLine(line);
    if (escaped !== line) protectedLines.add(idx);
    return escaped;
  });
  if (protectedLines.size === 0) {
    return { text: source, protectedLines };
  }
  const probeText = probeLines.join("");
  const probeTokens = blockOnlyParser.parse(probeText, {});
  const tableEscapeLines = new Set([...rawTableLines, ...extractTableLineSet(probeTokens)]);
  if (tableEscapeLines.size === 0) {
    return { text: source, protectedLines: new Set() };
  }
  const applied = new Set();
  const finalLines = lines.map((line, idx) => {
    if (tableEscapeLines.has(idx) && protectedLines.has(idx)) {
      applied.add(idx);
      return probeLines[idx];
    }
    return line;
  });
  return { text: finalLines.join(""), protectedLines: applied };
}

/**
 * Tokenizes Markdown through the single shared markdown-it parser while
 * protecting wikilink pipes inside GFM table rows.
 */
export function tokenizeMarkdown(source, env = {}) {
  const normalized = String(source ?? "");
  const { text, protectedLines } = protectTableWikilinksForParse(normalized);
  const tokens = markdownParser.parse(text, env);
  return { tokens, env, source: normalized, parsedText: text, protectedLines };
}

/**
 * Extracts all valid `[[wikilinks]]` outside code and math spans/blocks in
 * order, matching `knowledge_base.export_links.extract_wikilinks`.
 */
export function extractWikilinks(sourceSpace, body) {
  const source = String(body ?? "");
  if (!source.includes("[[")) return [];
  const { tokens } = tokenizeMarkdown(source, {});
  const found = [];
  for (const tok of tokens) {
    if (tok.type !== "inline" || !Array.isArray(tok.children)) continue;
    for (const child of tok.children) {
      if (child.type !== "wikilink") continue;
      const parsed = parseWikilinkParts(
        sourceSpace,
        child.meta.target,
        child.meta.rawLabel,
        { raw: child.meta.raw, pipeEscaped: child.meta.pipeEscaped },
      );
      if (parsed) found.push(parsed);
    }
  }
  return found;
}
