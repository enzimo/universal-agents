/**
 * Deterministic bidirectional Markdown <-> TipTap/ProseMirror JSON codec and
 * fidelity guard (C01, C02, C03).
 *
 * Uses the single shared `markdown-it` tokenizer from `parser.mjs` and the
 * shared URL allowlist from `urls.mjs`. Preserves unmodeled block constructs
 * (indented code blocks, raw HTML blocks) in opaque `rawMarkdownBlock` nodes
 * and provides `checkVisualEditorFidelity()` so pages whose text would be
 * altered on round-trip open in Raw Markdown mode instead of silently rewriting.
 */

import { tokenizeMarkdown } from "./parser.mjs";
import { isSafeLinkHref } from "./urls.mjs";

const ALIGN_STYLE_RE = /text-align\s*:\s*(left|center|right)/i;
const TRAILING_SPACES_RE = /[ \t]+$/;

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

function pushTextNode(out, text, marks) {
  if (!text) return;
  const node = marks.length > 0 ? { type: "text", text, marks: cloneMarks(marks) } : { type: "text", text };
  out.push(node);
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
        pushTextNode(nodes, "\n", activeMarks);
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
        } else {
          // Unsafe scheme (e.g. javascript:, data:) is never turned into a link mark (C03).
          activeMarks.push({ type: "__unsafe_link__" });
          ctx.strippedUnsafeLinks += 1;
        }
        break;
      }
      case "link_close": {
        if (activeMarks.length && activeMarks[activeMarks.length - 1].type === "__unsafe_link__") {
          activeMarks.pop();
        } else {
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

function parseTableTokens(tokens, start, end, ctx) {
  const rows = [];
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
      idx = trClose + 1;
      continue;
    }
    idx += 1;
  }
  return { type: "table", content: rows };
}

function parseBlockRange(tokens, start, end, ctx) {
  const blocks = [];
  let idx = start;
  while (idx < end) {
    const tok = tokens[idx];
    switch (tok.type) {
      case "heading_open": {
        const closeIdx = findCloseIndex(tokens, idx, "heading_open", "heading_close");
        const level = Number(tok.tag.slice(1)) || 1;
        const inlineTok = tokens[idx + 1];
        const lineIndex = tok.map ? tok.map[0] : null;
        const content = inlineTok && inlineTok.type === "inline"
          ? convertInlineChildren(inlineTok.children, ctx, lineIndex)
          : [];
        blocks.push({ type: "heading", attrs: { level }, content });
        idx = closeIdx + 1;
        break;
      }
      case "paragraph_open": {
        const closeIdx = findCloseIndex(tokens, idx, "paragraph_open", "paragraph_close");
        const inlineTok = tokens[idx + 1];
        const lineIndex = tok.map ? tok.map[0] : null;
        const content = inlineTok && inlineTok.type === "inline"
          ? convertInlineChildren(inlineTok.children, ctx, lineIndex)
          : [];
        blocks.push({ type: "paragraph", content });
        idx = closeIdx + 1;
        break;
      }
      case "blockquote_open": {
        const closeIdx = findCloseIndex(tokens, idx, "blockquote_open", "blockquote_close");
        const content = parseBlockRange(tokens, idx + 1, closeIdx, ctx);
        blocks.push({ type: "blockquote", content });
        idx = closeIdx + 1;
        break;
      }
      case "callout_open": {
        const closeIdx = findCloseIndex(tokens, idx, "callout_open", "callout_close");
        const content = parseBlockRange(tokens, idx + 1, closeIdx, ctx);
        blocks.push({
          type: "callout",
          attrs: {
            calloutType: tok.meta?.calloutType || "note",
            title: tok.meta?.title || "",
          },
          content,
        });
        idx = closeIdx + 1;
        break;
      }
      case "bullet_list_open": {
        const closeIdx = findCloseIndex(tokens, idx, "bullet_list_open", "bullet_list_close");
        const isTaskList = Boolean(tok.meta?.isTaskList);
        const tight = isListTight(tokens, idx, closeIdx);
        const items = parseListItems(tokens, idx + 1, closeIdx, isTaskList, ctx);
        blocks.push({
          type: isTaskList ? "taskList" : "bulletList",
          attrs: { tight },
          content: items,
        });
        idx = closeIdx + 1;
        break;
      }
      case "ordered_list_open": {
        const closeIdx = findCloseIndex(tokens, idx, "ordered_list_open", "ordered_list_close");
        const startAttr = Number(tok.attrGet("start") || 1);
        const tight = isListTight(tokens, idx, closeIdx);
        const items = parseListItems(tokens, idx + 1, closeIdx, false, ctx);
        blocks.push({
          type: "orderedList",
          attrs: { start: Number.isFinite(startAttr) ? startAttr : 1, tight },
          content: items,
        });
        idx = closeIdx + 1;
        break;
      }
      case "table_open": {
        const closeIdx = findCloseIndex(tokens, idx, "table_open", "table_close");
        blocks.push(parseTableTokens(tokens, idx, closeIdx, ctx));
        idx = closeIdx + 1;
        break;
      }
      case "fence": {
        const language = (tok.info || "").trim().split(/\s+/)[0] || "";
        const rawCode = tok.content.endsWith("\n") ? tok.content.slice(0, -1) : tok.content;
        if (language.toLowerCase() === "mermaid") {
          blocks.push({ type: "mermaidBlock", attrs: { source: rawCode } });
        } else {
          blocks.push({
            type: "codeBlock",
            attrs: { language },
            content: rawCode ? [{ type: "text", text: rawCode }] : [],
          });
        }
        idx += 1;
        break;
      }
      case "math_block": {
        blocks.push({
          type: "mathBlock",
          attrs: { tex: tok.content, singleLine: Boolean(tok.meta?.singleLine) },
        });
        idx += 1;
        break;
      }
      case "footnote_def_open": {
        const closeIdx = findCloseIndex(tokens, idx, "footnote_def_open", "footnote_def_close");
        const inlineTok = tokens[idx + 1];
        const lineIndex = tok.map ? tok.map[0] : null;
        const content = inlineTok && inlineTok.type === "inline"
          ? convertInlineChildren(inlineTok.children, ctx, lineIndex)
          : [];
        blocks.push({
          type: "footnoteDefinition",
          attrs: { id: tok.meta?.id || "1" },
          content: [{ type: "paragraph", content }],
        });
        idx = closeIdx + 1;
        break;
      }
      case "hr":
        blocks.push({ type: "horizontalRule" });
        idx += 1;
        break;
      case "code_block":
      case "html_block": {
        // Preserve unmodeled blocks (indented code blocks, raw HTML blocks) verbatim (C01).
        const raw = sliceLines(ctx.sourceLines, tok.map);
        blocks.push({ type: "rawMarkdownBlock", attrs: { raw } });
        ctx.preservedRawBlocks += 1;
        idx += 1;
        break;
      }
      default: {
        if (tok.map) {
          const raw = sliceLines(ctx.sourceLines, tok.map);
          if (raw.trim()) {
            blocks.push({ type: "rawMarkdownBlock", attrs: { raw } });
            ctx.preservedRawBlocks += 1;
          }
        }
        idx += 1;
        break;
      }
    }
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
      const content = parseBlockRange(tokens, idx + 1, closeIdx, ctx);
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

function parseWithMetadata(markdown) {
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
  if (env.references && Object.keys(env.references).length > 0) {
    ctx.unmodeledConstructs.add("reference-style links");
  }
  return {
    doc: { type: "doc", content },
    meta: ctx,
  };
}

/**
 * Parses canonical or general UA Markdown into a TipTap/ProseMirror JSON doc.
 */
export function parseMarkdownToDoc(markdown) {
  return parseWithMetadata(markdown).doc;
}

function serializeCodeSpan(text) {
  const runs = text.match(/`+/g) || [];
  let tickCount = 1;
  while (runs.includes("`".repeat(tickCount))) tickCount += 1;
  const delim = "`".repeat(tickCount);
  const needsSpace = text.startsWith("`") || text.endsWith("`") || (text.startsWith(" ") && text.endsWith(" ") && text.trim().length > 0);
  return needsSpace ? `${delim} ${text} ${delim}` : `${delim}${text}${delim}`;
}

function serializeTextWithMarks(node) {
  const rawText = String(node.text ?? "");
  const marks = Array.isArray(node.marks) ? node.marks : [];
  if (marks.length === 0) return rawText;

  const hasCode = marks.some(m => m.type === "code");
  let out = hasCode ? serializeCodeSpan(rawText) : rawText;

  // Apply non-code marks in stable inner-to-outer order so output is deterministic.
  const ordered = [
    ...marks.filter(m => m.type === "italic"),
    ...marks.filter(m => m.type === "bold"),
    ...marks.filter(m => m.type === "strike"),
    ...marks.filter(m => m.type === "link"),
  ];
  for (const mark of ordered) {
    if (mark.type === "italic") out = `*${out}*`;
    else if (mark.type === "bold") out = `**${out}**`;
    else if (mark.type === "strike") out = `~~${out}~~`;
    else if (mark.type === "link") {
      const href = String(mark.attrs?.href ?? "");
      if (!isSafeLinkHref(href)) continue;
      const title = mark.attrs?.title;
      out = title ? `[${out}](${href} "${String(title).replace(/"/g, '\\"')}")` : `[${out}](${href})`;
    }
  }
  return out;
}

function serializeInline(nodes, { inTable = false } = {}) {
  if (!Array.isArray(nodes) || nodes.length === 0) return "";
  const parts = [];
  for (const node of nodes) {
    switch (node.type) {
      case "text": {
        const serialized = serializeTextWithMarks(node);
        parts.push(inTable ? escapeTableCellPipes(serialized) : serialized);
        break;
      }
      case "hardBreak":
        parts.push("\\\n");
        break;
      case "wikilink": {
        const target = String(node.attrs?.target ?? "").trim();
        const label = node.attrs?.label;
        const pipeEscaped = Boolean(node.attrs?.pipeEscaped);
        if (label !== null && label !== undefined && label !== "" && label !== target) {
          const sep = pipeEscaped ? "\\|" : "|";
          const safeLabel = pipeEscaped ? String(label).replace(/(?<!\\)\|/g, "\\|") : String(label);
          parts.push(`[[${target}${sep}${safeLabel}]]`);
        } else {
          parts.push(`[[${target}]]`);
        }
        break;
      }
      case "mathInline":
        parts.push(`$${String(node.attrs?.tex ?? "")}$`);
        break;
      case "footnoteRef":
        parts.push(`[^${String(node.attrs?.id ?? "")}]`);
        break;
      default:
        break;
    }
  }
  return parts.join("");
}

function escapeTableCellPipes(text) {
  return text.replace(/(?<!\\)\|/g, "\\|");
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

function serializeTable(node) {
  const rows = Array.isArray(node.content) ? node.content : [];
  if (rows.length === 0) return "";
  const firstRow = rows[0];
  const headerCells = Array.isArray(firstRow.content) ? firstRow.content : [];
  const colCount = headerCells.length;
  if (colCount === 0) return "";

  const formatRow = row => {
    const cells = Array.isArray(row.content) ? row.content : [];
    const values = [];
    for (let c = 0; c < colCount; c += 1) {
      const cell = cells[c];
      const para = cell && Array.isArray(cell.content) ? cell.content[0] : null;
      const cellText = para ? serializeInline(para.content, { inTable: true }).replace(/\n/g, " ") : "";
      values.push(cellText);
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

function serializeList(node) {
  const items = Array.isArray(node.content) ? node.content : [];
  const tight = node.attrs?.tight !== false;
  const startNum = Number(node.attrs?.start || 1);
  const serializedItems = items.map((item, idx) => {
    let marker;
    if (node.type === "orderedList") {
      marker = `${startNum + idx}. `;
    } else if (node.type === "taskList") {
      marker = item.attrs?.checked ? "- [x] " : "- [ ] ";
    } else {
      marker = "- ";
    }
    const indent = " ".repeat(marker.length);
    const childBlocks = Array.isArray(item.content) ? item.content : [];
    const renderedChildren = serializeBlocks(childBlocks, { tightList: tight });
    if (!renderedChildren) return marker.trimEnd();
    const lines = renderedChildren.split("\n");
    return [
      `${marker}${lines[0]}`,
      ...lines.slice(1).map(line => (line.length > 0 ? `${indent}${line}` : "")),
    ].join("\n");
  });
  return serializedItems.join(tight ? "\n" : "\n\n");
}

function serializeBlock(node) {
  switch (node.type) {
    case "heading": {
      const level = Math.min(6, Math.max(1, Number(node.attrs?.level || 1)));
      return `${"#".repeat(level)} ${serializeInline(node.content)}`.trimEnd();
    }
    case "paragraph":
      return serializeInline(node.content);
    case "horizontalRule":
      return "---";
    case "blockquote": {
      const inner = serializeBlocks(node.content || []);
      return inner ? prefixLines(inner, "> ", ">") : ">";
    }
    case "callout": {
      const kind = String(node.attrs?.calloutType || "note").toUpperCase();
      const title = String(node.attrs?.title || "").trim();
      const header = title ? `> [!${kind}] ${title}` : `> [!${kind}]`;
      const inner = serializeBlocks(node.content || []);
      if (!inner) return header;
      return `${header}\n${prefixLines(inner, "> ", ">")}`;
    }
    case "bulletList":
    case "orderedList":
    case "taskList":
      return serializeList(node);
    case "table":
      return serializeTable(node);
    case "codeBlock": {
      const lang = String(node.attrs?.language || "").trim();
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
      if (node.attrs?.singleLine) return `$$ ${tex} $$`;
      return tex ? `$$\n${tex}\n$$` : "$$\n$$";
    }
    case "footnoteDefinition": {
      const id = String(node.attrs?.id ?? "1");
      const inner = serializeBlocks(node.content || []);
      const lines = inner.split("\n");
      return [
        `[^${id}]: ${lines[0] || ""}`.trimEnd(),
        ...lines.slice(1).map(line => (line.length > 0 ? `  ${line}` : "")),
      ].join("\n");
    }
    case "rawMarkdownBlock":
      return String(node.attrs?.raw ?? "");
    default:
      return "";
  }
}

function serializeBlocks(blocks, { tightList = false } = {}) {
  if (!Array.isArray(blocks) || blocks.length === 0) return "";
  const parts = [];
  for (let idx = 0; idx < blocks.length; idx += 1) {
    const rendered = serializeBlock(blocks[idx]);
    if (idx === 0) {
      parts.push(rendered);
      continue;
    }
    const prev = blocks[idx - 1];
    const curr = blocks[idx];
    const isTightNestedList =
      tightList &&
      prev.type === "paragraph" &&
      (curr.type === "bulletList" || curr.type === "orderedList" || curr.type === "taskList");
    const isAdjacentFootnotes =
      prev.type === "footnoteDefinition" && curr.type === "footnoteDefinition";
    parts.push((isTightNestedList || isAdjacentFootnotes ? "\n" : "\n\n") + rendered);
  }
  return parts.join("");
}

/**
 * Serializes a TipTap/ProseMirror JSON document back into canonical UA Markdown.
 */
export function serializeDocToMarkdown(doc) {
  if (!doc || doc.type !== "doc") return "";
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
        return line.replace(/[ \t]+$/, "  ");
      }
      return line.replace(TRAILING_SPACES_RE, "");
    })
    .join("\n");
}

/**
 * Fidelity guard run before opening a page in the visual editor (C01).
 *
 * Returns `safeForVisual: true` ONLY when `serializeDocToMarkdown(parseMarkdownToDoc(body))`
 * matches `body` under `normalizeForFidelity` and no unsafe links were stripped.
 * Otherwise returns `safeForVisual: false` with a plain-language reason so the
 * workspace opens the page in Raw Markdown mode instead of silently rewriting it.
 */
export function checkVisualEditorFidelity(markdown) {
  const source = String(markdown ?? "");
  const { doc, meta } = parseWithMetadata(source);
  const roundTripped = serializeDocToMarkdown(doc);
  const matches = normalizeForFidelity(source) === normalizeForFidelity(roundTripped);
  const safeForVisual = matches && meta.strippedUnsafeLinks === 0 && meta.unmodeledConstructs.size === 0;

  let reason = "";
  if (!safeForVisual) {
    if (meta.strippedUnsafeLinks > 0) {
      reason = "This page contains a link with an unsupported address scheme. Opened in Raw Markdown so nothing is changed silently.";
    } else if (meta.unmodeledConstructs.size > 0) {
      const list = [...meta.unmodeledConstructs].join(", ");
      reason = `This page uses Markdown syntax (${list}) that the visual editor would rewrite. Opened in Raw Markdown to keep every character intact.`;
    } else {
      reason = "This page uses Markdown formatting that the visual editor would reformat on save. Opened in Raw Markdown to keep every character intact.";
    }
  }

  return {
    safeForVisual,
    doc,
    roundTripped,
    reason,
    preservedRawBlocks: meta.preservedRawBlocks,
    strippedUnsafeLinks: meta.strippedUnsafeLinks,
    unmodeledConstructs: [...meta.unmodeledConstructs],
  };
}
