/**
 * TipTap (ProseMirror) schema and extension factory for the Knowledge Workspace
 * visual Markdown editor (C66.1–C66.4, C71.3).
 *
 * Pure ES module (zero JSX) so `node --test knowledge_ui/tests/editor_schema.test.mjs`
 * validates the exact ProseMirror schema against `codec.mjs` and the repository
 * Markdown corpus directly in Node.
 *
 * Schema invariants:
 * - C66.1: `Code` mark uses `excludes: ""` so bold/italic/strike/link combine
 *   cleanly with inline code (`**\`pytest\`**`, `[\`ls\`](https://example.test)`).
 * - C66.2: `TableHeader` and `TableCell` declare `content: "paragraph"` (one
 *   paragraph per cell), preventing multi-paragraph or nested-block cells that
 *   GFM tables cannot represent.
 * - C66.3: Every node/mark type and attribute in the schema is covered by
 *   `codec.mjs`'s `KNOWN_*_TYPES`/`KNOWN_*_ATTRS` or the explicit short
 *   `TIPTAP_DEFAULT_*_ATTRS` allowlist below.
 * - C66.4: `Link` validates every URL through `isSafeLinkHref`; `CODE_LANGUAGES`
 *   excludes `"mermaid"` (use `mermaidBlock` instead).
 * - C71.3: Inline atoms (`wikilink`, `mathInline`, `footnoteRef`) do not persist
 *   surrounding inline marks on save so Markdown round-trips stay deterministic.
 */

import { Extension, InputRule, Node, markInputRule } from "@tiptap/core";
import { Fragment, Node as PMNode, Slice } from "@tiptap/pm/model";
import { Plugin, PluginKey } from "@tiptap/pm/state";
import StarterKit from "@tiptap/starter-kit";
import Bold from "@tiptap/extension-bold";
import Code from "@tiptap/extension-code";
import Italic from "@tiptap/extension-italic";
import Link from "@tiptap/extension-link";
import { BulletList, OrderedList, TaskItem, TaskList } from "@tiptap/extension-list";
import { Table, TableCell, TableHeader, TableRow } from "@tiptap/extension-table";
import CodeBlockLowlight from "@tiptap/extension-code-block-lowlight";
import { createLowlight } from "lowlight";
import { checkVisualEditorFidelity, serializeDocChecked } from "../markdown/codec.mjs";
import { isSafeLinkHref } from "../markdown/urls.mjs";
import { matchInlineMathEnd } from "../markdown/wikilinks.mjs";

const DEFAULT_EMPTY_LOWLIGHT = createLowlight();
const MAX_TABLE_SPAN = 100;
const WIKILINK_INPUT_RE = /(?<!\\)\[\[([^[\]\r\n|]+?)(?:\|([^[\]\r\n]+?))?\]\]$/;
// C88, C94.3: Wait for a trailing space or punctuation mark after the closing `$`
// so price ranges like `$5-$10`, `$5/$10`, or `US$5 and US$6` (closing `$` followed
// by a digit) stay plain text while prose like `$n$-dimensional`, `$x$'s`, `"$x$"`,
// and `$a$/$b$` convert cleanly. Enter at end-of-line is handled in MathInlineNode's
// `handleKeyDown` plugin so normal Enter splitting runs natively for every block type.
const MATH_INLINE_INPUT_RE = /(?<!\\)(?<!\$)\$([^\s$](?:[^$\r\n]*?[^\s$\\])?)\$([ \t.,;:!?)\]}>'"/-])$/;
const MATH_INLINE_BEFORE_ENTER_RE = /(?<!\\)(?<!\$)\$([^\s$](?:[^$\r\n]*?[^\s$\\])?)\$$/;
// C88, C91.1: Require no whitespace directly inside delimiters (so `2 ** 3 ** 4`
// stays plain text) and use lookbehind instead of consuming leading whitespace
// into match[0] so typing `**bold**` or `_it_` works right after a `softBreak`
// or inline atom (`%leaf%`, e.g. a wikilink).
const BOLD_STAR_INPUT_RE = /(?<=^|\s|%leaf%)(\*\*(?!\s)((?:[^*\s]|[^*\s][^*]*[^*\s]))\*\*)$/;
const BOLD_UNDERSCORE_INPUT_RE = /(?<=^|\s|%leaf%)(__(?!\s)((?:[^_\s]|[^_\s][^_]*[^_\s]))__)$/;
const UNDERSCORE_ITALIC_INPUT_RE = /(?<=^|\s|%leaf%)(_(?!\s)((?:[^_\s]|[^_\s][^_]*[^_\s]))_)$/;
const WIKILINK_FORBIDDEN_RE = /[\[\]\r\n]/;

// C97: Keep TipTap's regex paste rules disabled so pasted HTML (including inline
// `<code>` like `__init__` or ``echo `date` ``) is never rewritten as Markdown;
// plain-text Markdown paste is already parsed through `clipboardTextParser`,
// and `Link`'s `linkOnPaste` plugin runs independently of paste rules.
export const KNOWLEDGE_EDITOR_PASTE_RULES = false;

export const PASTE_PLAIN_TEXT_FALLBACK_NOTICE =
  "Pasted as plain text because this formatting cannot be written as Markdown.";

/**
 * Explicit allowlist of TipTap default attributes that the editor schema
 * declares for built-in ProseMirror/TipTap behavior and `codec.mjs` ignores
 * during equivalence checks (C66.3).
 */
export const TOP_LEVEL_BLOCK_TYPES = Object.freeze([
  "heading",
  "paragraph",
  "horizontalRule",
  "blockquote",
  "callout",
  "bulletList",
  "orderedList",
  "taskList",
  "table",
  "codeBlock",
  "mermaidBlock",
  "mathBlock",
  "footnoteDefinition",
  "rawMarkdownBlock",
]);

export const TIPTAP_DEFAULT_NODE_ATTRS = Object.freeze({
  orderedList: Object.freeze(["type"]),
  tableHeader: Object.freeze(["colspan", "rowspan", "colwidth"]),
  tableCell: Object.freeze(["colspan", "rowspan", "colwidth"]),
});

export const TIPTAP_DEFAULT_MARK_ATTRS = Object.freeze({
  link: Object.freeze(["target", "rel", "class"]),
});

/**
 * Curated fenced-code language choices for the editor UI.
 * Intentionally excludes `"mermaid"` so users create a `mermaidBlock` diagram
 * instead of an ambiguous fenced code block (C66.4).
 */
export const CODE_LANGUAGES = Object.freeze([
  { value: "", label: "Plain text" },
  { value: "bash", label: "Bash / Shell" },
  { value: "python", label: "Python" },
  { value: "javascript", label: "JavaScript" },
  { value: "typescript", label: "TypeScript" },
  { value: "json", label: "JSON" },
  { value: "yaml", label: "YAML" },
  { value: "sql", label: "SQL" },
  { value: "markdown", label: "Markdown" },
  { value: "html", label: "HTML" },
  { value: "css", label: "CSS" },
  { value: "diff", label: "Diff" },
  { value: "go", label: "Go" },
  { value: "rust", label: "Rust" },
]);

export const CALLOUT_OPTIONS = Object.freeze([
  { value: "note", label: "Note" },
  { value: "tip", label: "Tip" },
  { value: "important", label: "Important" },
  { value: "warning", label: "Warning" },
  { value: "caution", label: "Caution" },
]);

export const SLASH_COMMANDS = Object.freeze([
  { id: "h1", label: "Heading 1", hint: "# Big section heading", keywords: "h1 title heading", block: true },
  { id: "h2", label: "Heading 2", hint: "## Section heading", keywords: "h2 heading", block: true },
  { id: "h3", label: "Heading 3", hint: "### Subsection heading", keywords: "h3 heading", block: true },
  { id: "bulletList", label: "Bullet list", hint: "Unordered list", keywords: "ul bullet list", block: true },
  { id: "orderedList", label: "Numbered list", hint: "1. Ordered list", keywords: "ol numbered list", block: true },
  { id: "taskList", label: "Task list", hint: "- [ ] Checklist items", keywords: "todo checklist task", block: true },
  { id: "calloutNote", label: "Callout (Note)", hint: "Highlighted note block", keywords: "callout note info", block: true },
  { id: "calloutWarning", label: "Callout (Warning)", hint: "Highlighted warning block", keywords: "callout warn caution", block: true },
  { id: "blockquote", label: "Quote", hint: "Block quotation", keywords: "quote blockquote", block: true },
  { id: "table", label: "Table", hint: "Header row + 2 data rows", keywords: "table grid gfm", block: true },
  { id: "codeBlock", label: "Code block", hint: "Syntax-highlighted code", keywords: "code fence snippet", block: true },
  { id: "mathBlock", label: "Math block (LaTeX)", hint: "$$ Display equation $$", keywords: "math latex katex equation", block: true },
  { id: "mathInline", label: "Inline math", hint: "$x^2$ inline formula", keywords: "math inline latex formula", block: false },
  { id: "mermaidBlock", label: "Mermaid diagram", hint: "Flowchart, sequence, or state diagram", keywords: "mermaid diagram flowchart chart", block: true },
  { id: "wikilink", label: "Wikilink", hint: "[[page-name]] internal link", keywords: "wikilink link page", block: false },
  { id: "horizontalRule", label: "Divider", hint: "Horizontal rule", keywords: "hr divider line rule", block: true },
]);

export const BLOCK_INSERT_COMMANDS = Object.freeze(
  new Set(SLASH_COMMANDS.filter(cmd => cmd.block).map(cmd => cmd.id)),
);

export function isBlockInsertCommand(cmdId) {
  return BLOCK_INSERT_COMMANDS.has(cmdId);
}

export function isInsideTableCell($pos) {
  if (!$pos) return false;
  for (let depth = $pos.depth; depth >= 0; depth -= 1) {
    const name = $pos.node(depth).type.name;
    if (name === "tableCell" || name === "tableHeader") return true;
  }
  return false;
}

/**
 * Returns true when `$pos` is inside a container that Markdown allows to hold
 * only a single paragraph (`tableCell`, `tableHeader`, or `footnoteDefinition`)
 * (C94.2).
 */
export function isInsideSingleParagraphContainer($pos) {
  if (!$pos) return false;
  for (let depth = $pos.depth; depth >= 0; depth -= 1) {
    const name = $pos.node(depth).type.name;
    if (name === "tableCell" || name === "tableHeader" || name === "footnoteDefinition") {
      return true;
    }
  }
  return false;
}

/**
 * Inspects the plain text immediately before the editor cursor in the current
 * textblock and detects either a `/` slash command trigger or a `[[` wikilink
 * autocomplete trigger.
 *
 * Returns `null` or `{ kind: "slash" | "wikilink", query: string, matchLength: number }`.
 */
export function detectTriggerContext(textBeforeCursor) {
  const raw = String(textBeforeCursor || "");
  if (!raw) return null;

  // Check `[[` wikilink trigger first (does not cross `]` or newlines).
  const wikiMatch = /\[\[([^[\]\r\n]*)$/.exec(raw);
  if (wikiMatch) {
    return {
      kind: "wikilink",
      query: wikiMatch[1],
      matchLength: wikiMatch[0].length,
    };
  }

  // Check `/` slash command trigger at start of block or right after whitespace.
  const slashMatch = /(?:^|[\s])\/([a-zA-Z0-9_-]*)$/.exec(raw);
  if (slashMatch) {
    const query = slashMatch[1];
    return {
      kind: "slash",
      query,
      matchLength: 1 + query.length,
    };
  }

  return null;
}

/**
 * Filters `SLASH_COMMANDS` by a typed query string. When `inTable` or
 * `inSingleParagraph` is true, block-level inserts are hidden so users cannot
 * split GFM tables or footnote definitions (C91.4, C94.2).
 */
export function filterSlashCommands(query, { inTable = false, inSingleParagraph = false } = {}) {
  const q = String(query || "").trim().toLowerCase();
  const restrictBlocks = Boolean(inTable || inSingleParagraph);
  const base = restrictBlocks ? SLASH_COMMANDS.filter(cmd => !cmd.block) : SLASH_COMMANDS;
  if (!q) return [...base];
  return base.filter(
    cmd =>
      cmd.label.toLowerCase().includes(q) ||
      cmd.keywords.includes(q) ||
      cmd.id.toLowerCase().includes(q),
  );
}

/**
 * Executes a toolbar or `/` slash insert command against a TipTap `editor`
 * instance (C90.1). Refuses block inserts inside single-paragraph containers
 * (table cells and footnote definitions) so tables and footnotes never split
 * or gain unsupported blocks (C91.4, C94.2).
 */
export function runEditorInsertCommand(editor, cmdId, rangeToDelete = null) {
  if (!editor || editor.isDestroyed) return false;
  if (
    isBlockInsertCommand(cmdId) &&
    isInsideSingleParagraphContainer(editor.state.selection.$from)
  ) {
    return false;
  }
  let chain = editor.chain().focus();
  if (rangeToDelete) {
    chain = chain.deleteRange(rangeToDelete);
  }
  switch (cmdId) {
    case "h1":
      return chain.toggleHeading({ level: 1 }).run();
    case "h2":
      return chain.toggleHeading({ level: 2 }).run();
    case "h3":
      return chain.toggleHeading({ level: 3 }).run();
    case "bulletList":
      return chain.toggleBulletList().run();
    case "orderedList":
      return chain.toggleOrderedList().run();
    case "taskList":
      return chain.toggleTaskList().run();
    case "blockquote":
      return chain.toggleBlockquote().run();
    case "calloutNote":
      return chain
        .insertContent({
          type: "callout",
          attrs: { calloutType: "note", title: "" },
          content: [{ type: "paragraph" }],
        })
        .run();
    case "calloutWarning":
      return chain
        .insertContent({
          type: "callout",
          attrs: { calloutType: "warning", title: "" },
          content: [{ type: "paragraph" }],
        })
        .run();
    case "table":
      return chain.insertTable({ rows: 3, cols: 3, withHeaderRow: true }).run();
    case "codeBlock":
      return chain.toggleCodeBlock().run();
    case "mathBlock":
      return chain
        .insertContent({
          type: "mathBlock",
          attrs: { tex: "E = mc^2", singleLine: false },
        })
        .run();
    case "mathInline":
      return chain
        .insertContent({
          type: "mathInline",
          attrs: { tex: "x^2" },
        })
        .run();
    case "mermaidBlock":
      return chain
        .insertContent({
          type: "mermaidBlock",
          attrs: { source: "graph TD\n  A[Start] --> B[End]" },
        })
        .run();
    case "wikilink":
      return chain
        .insertContent({
          type: "wikilink",
          attrs: { target: "home", label: null, pipeEscaped: false },
        })
        .run();
    case "horizontalRule":
      return chain.setHorizontalRule().run();
    default:
      return false;
  }
}

function isInsideCodeContext(state) {
  const { $from } = state.selection;
  if ($from.parent.type.spec.code) return true;
  const marks = state.storedMarks || $from.marks();
  return marks.some(m => m.type.name === "code");
}

function docHasMarkdownStructure(doc) {
  const blocks = Array.isArray(doc?.content) ? doc.content : [];
  if (blocks.length === 0) return false;
  if (blocks.length > 1) return true;
  const only = blocks[0];
  if (only.type !== "paragraph") return true;
  const inline = Array.isArray(only.content) ? only.content : [];
  for (const child of inline) {
    // C91.5: Ignore `softBreak` so plain multi-line text without Markdown
    // syntax (e.g. a short list of names or an address) pastes as separate
    // paragraphs instead of flowing into one paragraph.
    if (child.type !== "text" && child.type !== "softBreak") return true;
    if (Array.isArray(child.marks) && child.marks.length > 0) return true;
  }
  return false;
}

/**
 * Parses plain-text Markdown on paste (when no HTML clipboard payload is present)
 * into a ProseMirror Slice if it contains real Markdown structure and opens cleanly
 * in the visual editor without opaque `rawMarkdownBlock` fallbacks (C83).
 */
export function parsePlainTextMarkdownForPaste(
  text,
  schema,
  { isInCodeBlock = false, canInsertBlocks = true } = {},
) {
  if (isInCodeBlock) return null;
  const raw = String(text ?? "");
  if (!raw.trim()) return null;
  const fidelity = checkVisualEditorFidelity(raw);
  if (!fidelity.safeForVisual) return null;
  const blocks = Array.isArray(fidelity.doc?.content) ? fidelity.doc.content : [];
  if (blocks.length === 0) return null;
  if (blocks.some(b => b.type === "rawMarkdownBlock")) return null;
  if (!docHasMarkdownStructure(fidelity.doc)) return null;
  try {
    const pmDoc = PMNode.fromJSON(schema, fidelity.doc);
    pmDoc.check();
    if (pmDoc.childCount === 1 && pmDoc.firstChild.type.name === "paragraph") {
      return new Slice(pmDoc.firstChild.content, 0, 0);
    }
    if (!canInsertBlocks) return null;
    return new Slice(pmDoc.content, 0, 0);
  } catch {
    return null;
  }
}

const CELL_BLOCK_TAGS = new Set([
  "ADDRESS",
  "ARTICLE",
  "ASIDE",
  "BLOCKQUOTE",
  "DD",
  "DETAILS",
  "DIALOG",
  "DIV",
  "DL",
  "DT",
  "FIELDSET",
  "FIGCAPTION",
  "FIGURE",
  "FOOTER",
  "FORM",
  "H1",
  "H2",
  "H3",
  "H4",
  "H5",
  "H6",
  "HEADER",
  "HGROUP",
  "HR",
  "LI",
  "MAIN",
  "NAV",
  "OL",
  "P",
  "PRE",
  "SECTION",
  "TABLE",
  "UL",
]);

const SKIPPED_HTML_TAGS = new Set(["SCRIPT", "STYLE", "NOSCRIPT", "TEMPLATE"]);

function hasBlockDescendant(el) {
  for (let child = el.firstElementChild; child; child = child.nextElementSibling) {
    if (CELL_BLOCK_TAGS.has(child.tagName) || hasBlockDescendant(child)) return true;
  }
  return false;
}

function tableCellNeedsFlattening(cell) {
  const meaningful = [];
  for (const child of cell.childNodes) {
    if (child.nodeType === 8) continue;
    if (child.nodeType === 3 && !String(child.nodeValue || "").trim()) continue;
    meaningful.push(child);
  }
  if (
    meaningful.length === 1 &&
    meaningful[0].nodeType === 1 &&
    meaningful[0].tagName === "P" &&
    !hasBlockDescendant(meaningful[0])
  ) {
    return false;
  }
  return hasBlockDescendant(cell);
}

function segmentHasVisibleContent(nodes) {
  for (const node of nodes) {
    if (node.nodeType === 3) {
      if (String(node.nodeValue || "").trim()) return true;
    } else if (node.nodeType === 1) {
      if (node.tagName === "IMG" || String(node.textContent || "").trim()) return true;
    }
  }
  return false;
}

function joinSegments(segments, separator, doc) {
  const nonEmpty = segments.filter(segmentHasVisibleContent);
  const out = [];
  for (let i = 0; i < nonEmpty.length; i += 1) {
    if (i > 0) {
      const prev = out[out.length - 1];
      if (prev && prev.nodeType === 3) {
        prev.nodeValue = String(prev.nodeValue || "").replace(/[ \t]+$/, "");
      }
      out.push(doc.createTextNode(separator));
    }
    const seg = nonEmpty[i];
    if (i > 0 && seg[0] && seg[0].nodeType === 3) {
      seg[0].nodeValue = String(seg[0].nodeValue || "").replace(/^[ \t]+/, "");
    }
    out.push(...seg);
  }
  return out;
}

function flattenListElement(listEl, doc) {
  const items = [];
  for (const child of listEl.childNodes) {
    if (child.nodeType === 1 && child.tagName === "LI") {
      items.push(flattenContainerChildren(child, doc));
    } else if (child.nodeType === 1 || (child.nodeType === 3 && String(child.nodeValue || "").trim())) {
      items.push(flattenNodeForTableCell(child, doc));
    }
  }
  return joinSegments(items, "; ", doc);
}

function flattenNestedTableElement(tableEl, doc) {
  const rowSegments = [];
  for (const row of tableEl.querySelectorAll("tr")) {
    if (row.closest("table") !== tableEl) continue;
    const cellSegments = [];
    for (const cell of row.children) {
      if (cell.tagName === "TD" || cell.tagName === "TH") {
        cellSegments.push(flattenContainerChildren(cell, doc));
      }
    }
    rowSegments.push(joinSegments(cellSegments, " ", doc));
  }
  return joinSegments(rowSegments, "; ", doc);
}

function flattenNodeForTableCell(node, doc) {
  if (node.nodeType === 3) {
    const text = String(node.nodeValue || "").replace(/[\r\n\t]+/g, " ");
    return text ? [doc.createTextNode(text)] : [];
  }
  if (node.nodeType !== 1) return [];
  const tag = node.tagName;
  if (SKIPPED_HTML_TAGS.has(tag) || tag === "HR") return [];
  if (tag === "BR") return [doc.createTextNode(" ")];
  if (tag === "PRE") {
    const codeText = String(node.textContent || "")
      .replace(/\r\n?/g, "\n")
      .replace(/[ \t]*\n[ \t]*/g, " ")
      .trim();
    if (!codeText) return [];
    const codeEl = doc.createElement("code");
    codeEl.textContent = codeText;
    return [codeEl];
  }
  if (tag === "UL" || tag === "OL") return flattenListElement(node, doc);
  if (tag === "TABLE") return flattenNestedTableElement(node, doc);
  if (CELL_BLOCK_TAGS.has(tag)) return flattenContainerChildren(node, doc);
  if (hasBlockDescendant(node)) return flattenContainerChildren(node, doc);
  const clone = node.cloneNode(false);
  for (const child of node.childNodes) {
    for (const flat of flattenNodeForTableCell(child, doc)) {
      clone.appendChild(flat);
    }
  }
  return [clone];
}

function flattenContainerChildren(container, doc) {
  const segments = [];
  let currentInline = [];
  const flushInline = () => {
    if (currentInline.length > 0) {
      segments.push(currentInline);
      currentInline = [];
    }
  };
  for (const child of container.childNodes) {
    const isBlock =
      child.nodeType === 1 && (CELL_BLOCK_TAGS.has(child.tagName) || hasBlockDescendant(child));
    if (isBlock) {
      flushInline();
      const blockNodes = flattenNodeForTableCell(child, doc);
      if (blockNodes.length > 0) segments.push(blockNodes);
    } else {
      currentInline.push(...flattenNodeForTableCell(child, doc));
    }
  }
  flushInline();
  return joinSegments(segments, " ", doc);
}

/**
 * Flattens multi-block HTML table cells (`<p>` pairs from Docs/Word, `<div>`s,
 * lists, headings, code blocks, nested tables) into a single `<p>` per cell
 * before ProseMirror's DOMParser splits the table into extra columns or broken
 * fragments (C93). Returns `html` unchanged when no cell needs flattening.
 */
export function flattenPastedTableCellBlocksHtml(html) {
  if (typeof html !== "string" || !/<t[dh][\s>]/i.test(html)) return html;
  if (typeof DOMParser === "undefined") return html;
  const wrapped = !/<table[\s>]/i.test(html);
  const source = wrapped ? `<table><tbody>${html}</tbody></table>` : html;
  const doc = new DOMParser().parseFromString(source, "text/html");
  let modified = false;
  for (const cell of doc.querySelectorAll("td, th")) {
    if (!cell.isConnected) continue;
    if (!tableCellNeedsFlattening(cell)) continue;
    const flatNodes = flattenContainerChildren(cell, doc);
    const p = doc.createElement("p");
    for (const node of flatNodes) p.appendChild(node);
    cell.replaceChildren(p);
    modified = true;
  }
  if (!modified) return html;
  if (wrapped) {
    const tbody = doc.querySelector("tbody");
    return tbody ? tbody.innerHTML : html;
  }
  return doc.body.innerHTML;
}

function normalizeTableRowsForMarkdown(rowNodes, schema) {
  if (rowNodes.length === 0) return null;

  const grid = Array.from({ length: rowNodes.length }, () => []);
  for (let r = 0; r < rowNodes.length; r += 1) {
    let col = 0;
    rowNodes[r].forEach(cell => {
      while (grid[r][col] !== undefined) col += 1;
      const colspan = Math.max(1, Math.min(MAX_TABLE_SPAN, Number(cell.attrs?.colspan ?? 1) || 1));
      const rowspan = Math.max(
        1,
        Math.min(rowNodes.length - r, MAX_TABLE_SPAN, Number(cell.attrs?.rowspan ?? 1) || 1),
      );
      grid[r][col] = cell;
      for (let rr = r; rr < r + rowspan; rr += 1) {
        for (let cc = col; cc < col + colspan; cc += 1) {
          if (rr === r && cc === col) continue;
          if (grid[rr][cc] === undefined) {
            grid[rr][cc] = null;
          }
        }
      }
      col += colspan;
    });
  }

  const maxCols = grid.reduce((acc, row) => Math.max(acc, row.length), 0);
  if (maxCols === 0) return null;

  const headerType = schema.nodes.tableHeader;
  const cellType = schema.nodes.tableCell;
  const rowType = schema.nodes.tableRow;
  const paraType = schema.nodes.paragraph;

  const nextRows = [];
  for (let r = 0; r < grid.length; r += 1) {
    const targetType = r === 0 ? headerType : cellType;
    const cells = [];
    for (let c = 0; c < maxCols; c += 1) {
      const sourceCell = grid[r][c];
      if (sourceCell) {
        const nextAttrs = { ...sourceCell.attrs, colspan: 1, rowspan: 1 };
        const content =
          sourceCell.content && sourceCell.content.childCount > 0
            ? sourceCell.content
            : Fragment.from(paraType.create());
        cells.push(targetType.create(nextAttrs, content, sourceCell.marks));
      } else {
        cells.push(targetType.create({ colspan: 1, rowspan: 1 }, paraType.create()));
      }
    }
    nextRows.push(rowType.create(rowNodes[r].attrs, cells));
  }
  return nextRows;
}

function normalizeTableNodeForMarkdown(tableNode, schema) {
  const rowNodes = [];
  tableNode.forEach(child => {
    if (child.type.name === "tableRow") rowNodes.push(child);
  });
  const nextRows = normalizeTableRowsForMarkdown(rowNodes, schema);
  if (!nextRows) return tableNode;
  const rebuilt = tableNode.type.create(tableNode.attrs, nextRows, tableNode.marks);
  return rebuilt.eq(tableNode) ? tableNode : rebuilt;
}

function normalizeFragmentTables(fragment, schema) {
  let changed = false;
  const rawChildren = [];
  fragment.forEach(node => rawChildren.push(node));

  const children = [];
  let idx = 0;
  while (idx < rawChildren.length) {
    const node = rawChildren[idx];
    if (node.type.name === "tableRow") {
      // Clipboard cell slices from `prosemirror-tables` arrive as top-level
      // `tableRow` runs (without a wrapping `table`). Expand spans and pad
      // columns here; `knowledgeDocInvariants` enforces header vs. body cell
      // types on every table after paste (C92, C98.1).
      const run = [];
      while (idx < rawChildren.length && rawChildren[idx].type.name === "tableRow") {
        run.push(rawChildren[idx]);
        idx += 1;
      }
      const nextRows = normalizeTableRowsForMarkdown(run, schema);
      if (nextRows && nextRows.some((r, i) => !r.eq(run[i]))) {
        children.push(...nextRows);
        changed = true;
      } else {
        children.push(...run);
      }
      continue;
    }

    let nextNode = node;
    if (node.type.name === "table") {
      nextNode = normalizeTableNodeForMarkdown(node, schema);
      if (nextNode !== node) changed = true;
    } else if (
      (node.type.name === "tableCell" || node.type.name === "tableHeader") &&
      (Number(node.attrs?.colspan ?? 1) > 1 || Number(node.attrs?.rowspan ?? 1) > 1)
    ) {
      nextNode = node.type.create(
        { ...node.attrs, colspan: 1, rowspan: 1 },
        normalizeFragmentTables(node.content, schema),
        node.marks,
      );
      changed = true;
    } else if (node.content && node.content.childCount > 0) {
      const nextContent = normalizeFragmentTables(node.content, schema);
      if (nextContent !== node.content) {
        nextNode = node.copy(nextContent);
        changed = true;
      }
    }
    children.push(nextNode);
    idx += 1;
  }
  return changed ? Fragment.fromArray(children) : fragment;
}

/**
 * Normalizes pasted HTML tables and copied `tableRow` cell slices so they stay
 * valid GFM Markdown tables (C86, C89, C92, C98.1):
 * - Expands `colspan`/`rowspan` into explicit empty cells so subsequent cells
 *   keep their original columns.
 * - Promotes the first row to `tableHeader` cells and body rows to `tableCell`
 *   (any cells pasted into an existing table are then reconciled by row index
 *   in `knowledgeDocInvariants`).
 * - Pads every row to a uniform column count.
 */
export function normalizePastedSlice(slice, schema) {
  if (!slice || !slice.content || !schema) return slice;
  const nextContent = normalizeFragmentTables(slice.content, schema);
  if (nextContent === slice.content) return slice;
  return new Slice(nextContent, slice.openStart, slice.openEnd);
}

function sliceToPlainText(slice) {
  if (!slice || !slice.content || slice.content.size === 0) return "";
  return slice.content.textBetween(0, slice.content.size, "\n", leaf =>
    leaf.type.name === "softBreak" ? " " : "",
  );
}

function buildPlainTextPasteTransaction(state, rawText) {
  const { schema, selection } = state;
  const $from = selection.$from;
  const normalized = String(rawText ?? "").replace(/\r\n?/g, "\n");
  if ($from.parent.type.spec.code) {
    return state.tr
      .insertText(normalized)
      .scrollIntoView()
      .setMeta("paste", true)
      .setMeta("uiEvent", "paste");
  }
  if (isInsideSingleParagraphContainer($from)) {
    const flat = normalized.replace(/\n+/g, " ").trim();
    return state.tr
      .insertText(flat)
      .scrollIntoView()
      .setMeta("paste", true)
      .setMeta("uiEvent", "paste");
  }
  const lines = normalized
    .split(/\n+/)
    .map(line => line.trimEnd())
    .filter((line, idx, arr) => line.length > 0 || arr.length === 1);
  if (lines.length <= 1) {
    return state.tr
      .insertText(lines[0] || "")
      .scrollIntoView()
      .setMeta("paste", true)
      .setMeta("uiEvent", "paste");
  }
  const paragraphs = lines.map(line =>
    schema.nodes.paragraph.create(null, line ? schema.text(line) : null),
  );
  const plainSlice = new Slice(Fragment.fromArray(paragraphs), 0, 0);
  return state.tr
    .replaceSelection(plainSlice)
    .scrollIntoView()
    .setMeta("paste", true)
    .setMeta("uiEvent", "paste");
}

function buildPasteCandidateTransaction(state, slice) {
  if (!slice || !slice.content) return state.tr;
  const singleNode =
    slice.openStart === 0 && slice.openEnd === 0 && slice.content.childCount === 1
      ? slice.content.firstChild
      : null;
  return singleNode
    ? state.tr.replaceSelectionWith(singleNode, false)
    : state.tr.replaceSelection(slice);
}

function trialPasteProducesValidDoc(state, slice, sourceMap) {
  const trialTr = buildPasteCandidateTransaction(state, slice);
  // C92: Apply the trial through the full editor state so plugin clean-ups
  // (e.g. `prosemirror-tables` `fixTables` removing the empty table before a
  // `<caption>`, and `knowledgeDocInvariants`) are reflected before checking.
  const settledDoc = state.applyTransaction(trialTr).state.doc;
  return serializeDocChecked(settledDoc.toJSON(), sourceMap).ok;
}

/**
 * High-priority VS Code clipboard paste handler (runs before TipTap's
 * CodeBlock handler so VS Code Markdown/plaintext payloads are parsed as
 * Markdown rather than wrapped in a `markdown` fence; C91.6, C92).
 */
export function handleVSCodePaste(view, event, { getSourceMap = null } = {}) {
  const clipboard = event?.clipboardData || null;
  if (!clipboard) return false;
  const vscodeRaw = clipboard.getData("vscode-editor-data") || "";
  if (!vscodeRaw) return false;

  let vscodeMode = "";
  try {
    vscodeMode = String(JSON.parse(vscodeRaw)?.mode || "").toLowerCase();
  } catch {
    vscodeMode = "";
  }
  const plain = clipboard.getData("text/plain") || "";
  if (!plain) return false;

  const { state } = view;
  const $from = state.selection.$from;
  const inSinglePara = isInsideSingleParagraphContainer($from);
  if (
    vscodeMode === "markdown" ||
    vscodeMode === "mdx" ||
    vscodeMode === "plaintext" ||
    inSinglePara
  ) {
    const sourceMap = typeof getSourceMap === "function" ? getSourceMap() : null;
    const mdSlice = parsePlainTextMarkdownForPaste(plain, state.schema, {
      isInCodeBlock: Boolean($from.parent.type.spec.code),
      canInsertBlocks: !inSinglePara,
    });
    if (mdSlice && trialPasteProducesValidDoc(state, mdSlice, sourceMap)) {
      const candidate = buildPasteCandidateTransaction(state, mdSlice);
      view.dispatch(
        candidate.scrollIntoView().setMeta("paste", true).setMeta("uiEvent", "paste"),
      );
      return true;
    }
    view.dispatch(buildPlainTextPasteTransaction(state, plain));
    return true;
  }
  // Non-Markdown VS Code language outside single-paragraph containers: defer to CodeBlock handler.
  return false;
}

/**
 * Low-priority paste safety net (runs after `prosemirror-tables` and
 * `CodeBlock`, C89, C92): checks the settled document that inserting `slice`
 * would produce and falls back to plain text with a notice only if a valid
 * document would become unsaveable.
 */
export function handleKnowledgePasteGuard(
  view,
  event,
  slice,
  { onPasteNotice = null, getSourceMap = null, markNoticeActive = null } = {},
) {
  if (!slice || slice.size === 0) return false;
  const { state } = view;
  const sourceMap = typeof getSourceMap === "function" ? getSourceMap() : null;

  if (trialPasteProducesValidDoc(state, slice, sourceMap)) {
    return false;
  }

  // Only intercept with plain-text fallback when the document was valid prior
  // to the paste (so pre-existing refusal banners aren't masked).
  if (!serializeDocChecked(state.doc.toJSON(), sourceMap).ok) {
    return false;
  }

  const fallbackText = event?.clipboardData?.getData("text/plain") || sliceToPlainText(slice);
  view.dispatch(
    buildPlainTextPasteTransaction(state, fallbackText).setMeta("knowledgePasteFallback", true),
  );
  markNoticeActive?.(true);
  onPasteNotice?.(PASTE_PLAIN_TEXT_FALLBACK_NOTICE);
  return true;
}

/**
 * Builds the exact TipTap extension list shared between the real ProseMirror
 * schema tests and the browser `QuietMarkdownEditor`.
 */
export function createKnowledgeExtensions({
  lowlight = null,
  nodeViews = {},
  onPasteNotice = null,
  getSourceMap = null,
} = {}) {
  const KnowledgeCode = Code.extend({
    // C66.1: allow bold, italic, strike, and link marks alongside inline code.
    excludes: "",
    // C97: never run backtick paste rules over pasted HTML or code spans.
    addPasteRules() {
      return [];
    },
  });

  // C88, C91.1, C97: Require no spaces directly inside bold delimiters so
  // expressions like `2 ** 3 ** 4` stay plain text, allow typing right after
  // softBreak, and disable paste rules so pasted HTML (`__init__`) stays literal.
  const KnowledgeBold = Bold.extend({
    addInputRules() {
      return [
        markInputRule({
          find: BOLD_STAR_INPUT_RE,
          type: this.type,
        }),
        markInputRule({
          find: BOLD_UNDERSCORE_INPUT_RE,
          type: this.type,
        }),
      ];
    },
    addPasteRules() {
      return [];
    },
  });

  // C83.4, C91.1, C91.7, C97: Keep `_italic_` and Ctrl+I while disabling `*...*`
  // input rules and disabling paste rules so pasted HTML (`_private_`) stays literal.
  const KnowledgeItalic = Italic.extend({
    addInputRules() {
      return [
        markInputRule({
          find: UNDERSCORE_ITALIC_INPUT_RE,
          type: this.type,
        }),
      ];
    },
    addPasteRules() {
      return [];
    },
  });

  // C78: Represent wrapped Markdown paragraph line ends as an explicit inline atom
  // rendered as a flowing space so ProseMirror never replaces `\n` with HardBreak.
  const SoftBreakNode = Node.create({
    name: "softBreak",
    group: "inline",
    inline: true,
    atom: true,
    selectable: false,
    parseHTML() {
      return [{ tag: "span[data-soft-break]" }];
    },
    renderHTML() {
      return ["span", { "data-soft-break": "true", class: "kb-ed-soft-break" }, " "];
    },
    renderText() {
      return " ";
    },
  });

  const KnowledgeLink = Link.extend({
    addAttributes() {
      return {
        ...this.parent?.(),
        title: { default: null },
      };
    },
    // C97, C102: Disable Link's regex paste rules inside the extension itself so
    // pasted prose URLs stay literal even if a caller omits `enablePasteRules: false`,
    // while `linkOnPaste: true` (a ProseMirror plugin) still links selected text.
    addPasteRules() {
      return [];
    },
  }).configure({
    openOnClick: false,
    autolink: false,
    linkOnPaste: true,
    isAllowedUri: url => isSafeLinkHref(url),
    validate: url => isSafeLinkHref(url),
  });

  // C102: Also strip Strike's regex paste rule inside StarterKit so `createKnowledgeExtensions`
  // alone prevents `~~...~~` inside pasted HTML code/prose from turning into strikethrough.
  const KnowledgeStarterKit = StarterKit.extend({
    addExtensions() {
      return (this.parent?.() || []).map(ext =>
        ext?.name === "strike"
          ? ext.extend({
              addPasteRules() {
                return [];
              },
            })
          : ext,
      );
    },
  });

  const KnowledgeBulletList = BulletList.extend({
    addAttributes() {
      return {
        ...this.parent?.(),
        tight: { default: true },
        marker: { default: "-" },
      };
    },
  });

  const KnowledgeOrderedList = OrderedList.extend({
    addAttributes() {
      return {
        ...this.parent?.(),
        tight: { default: true },
        delimiter: { default: "." },
      };
    },
  });

  const KnowledgeTaskList = TaskList.extend({
    addAttributes() {
      return {
        ...this.parent?.(),
        tight: { default: true },
        marker: { default: "-" },
      };
    },
  });

  const KnowledgeTaskItem = TaskItem.configure({
    nested: true,
  });

  const KnowledgeTable = Table.configure({
    resizable: false,
  });

  // C66.2: single paragraph per cell so GFM tables stay valid on save.
  const KnowledgeTableHeader = TableHeader.extend({
    content: "paragraph",
    addAttributes() {
      return {
        ...this.parent?.(),
        align: { default: null },
      };
    },
  });

  const KnowledgeTableCell = TableCell.extend({
    content: "paragraph",
    addAttributes() {
      return {
        ...this.parent?.(),
        align: { default: null },
      };
    },
  });

  const effectiveLowlight = lowlight || DEFAULT_EMPTY_LOWLIGHT;
  // C87, C94.1: Allow `softBreak`, `hardBreak`, and inline Markdown atoms
  // (`wikilink`, `mathInline`, `footnoteRef`) inside `codeBlock` content so
  // converting paragraphs/list items or joining into a code block keeps line
  // ends and source text until `appendTransaction` converts them to plain text.
  const baseCodeBlock = CodeBlockLowlight.extend({
    content: "(text | softBreak | hardBreak | wikilink | mathInline | footnoteRef)*",
  }).configure({
    lowlight: effectiveLowlight,
    defaultLanguage: null,
  });

  const KnowledgeCodeBlock = nodeViews.codeBlock
    ? baseCodeBlock.extend({
        addNodeView() {
          return nodeViews.codeBlock;
        },
      })
    : baseCodeBlock;

  const CalloutNode = Node.create({
    name: "callout",
    group: "block",
    content: "block+",
    defining: true,
    addAttributes() {
      return {
        calloutType: { default: "note" },
        title: { default: "" },
      };
    },
    parseHTML() {
      return [{ tag: "blockquote[data-callout]" }];
    },
    renderHTML({ node, HTMLAttributes }) {
      return [
        "blockquote",
        {
          ...HTMLAttributes,
          "data-callout": node.attrs.calloutType || "note",
        },
        0,
      ];
    },
    ...(nodeViews.callout
      ? {
          addNodeView() {
            return nodeViews.callout;
          },
        }
      : {}),
  });

  const MermaidBlockNode = Node.create({
    name: "mermaidBlock",
    group: "block",
    atom: true,
    selectable: true,
    addAttributes() {
      return {
        source: { default: "" },
      };
    },
    parseHTML() {
      return [{ tag: "div[data-mermaid-block]" }];
    },
    renderHTML({ HTMLAttributes }) {
      return ["div", { ...HTMLAttributes, "data-mermaid-block": "true" }];
    },
    ...(nodeViews.mermaidBlock
      ? {
          addNodeView() {
            return nodeViews.mermaidBlock;
          },
        }
      : {}),
  });

  const MathBlockNode = Node.create({
    name: "mathBlock",
    group: "block",
    atom: true,
    selectable: true,
    addAttributes() {
      return {
        tex: { default: "" },
        singleLine: { default: false },
      };
    },
    parseHTML() {
      return [{ tag: "div[data-math-block]" }];
    },
    renderHTML({ HTMLAttributes }) {
      return ["div", { ...HTMLAttributes, "data-math-block": "true" }];
    },
    ...(nodeViews.mathBlock
      ? {
          addNodeView() {
            return nodeViews.mathBlock;
          },
        }
      : {}),
  });

  // C94.2: Single paragraph per footnote definition (matching codec.mjs and table cells).
  const FootnoteDefinitionNode = Node.create({
    name: "footnoteDefinition",
    group: "block",
    content: "paragraph",
    defining: true,
    isolating: true,
    addAttributes() {
      return {
        id: { default: "1" },
      };
    },
    parseHTML() {
      return [{ tag: "div[data-footnote-definition]" }];
    },
    renderHTML({ node, HTMLAttributes }) {
      return [
        "div",
        {
          ...HTMLAttributes,
          "data-footnote-definition": node.attrs.id || "1",
        },
        0,
      ];
    },
    ...(nodeViews.footnoteDefinition
      ? {
          addNodeView() {
            return nodeViews.footnoteDefinition;
          },
        }
      : {}),
  });

  const RawMarkdownBlockNode = Node.create({
    name: "rawMarkdownBlock",
    group: "block",
    atom: true,
    selectable: true,
    addAttributes() {
      return {
        raw: { default: "" },
      };
    },
    parseHTML() {
      return [{ tag: "div[data-raw-markdown-block]" }];
    },
    renderHTML({ HTMLAttributes }) {
      return ["div", { ...HTMLAttributes, "data-raw-markdown-block": "true" }];
    },
    ...(nodeViews.rawMarkdownBlock
      ? {
          addNodeView() {
            return nodeViews.rawMarkdownBlock;
          },
        }
      : {}),
  });

  // Inline atoms (C71.3): surrounding inline marks are not persisted on save
  // so Markdown round-trips stay deterministic.
  const WikilinkNode = Node.create({
    name: "wikilink",
    group: "inline",
    inline: true,
    atom: true,
    selectable: true,
    addAttributes() {
      return {
        target: { default: "" },
        label: { default: null },
        pipeEscaped: { default: false },
      };
    },
    parseHTML() {
      return [{ tag: "span[data-editor-wikilink]" }];
    },
    renderHTML({ node, HTMLAttributes }) {
      const display = node.attrs.label || node.attrs.target || "";
      return [
        "span",
        { ...HTMLAttributes, "data-editor-wikilink": node.attrs.target || "" },
        `[[${display}]]`,
      ];
    },
    addInputRules() {
      return [
        new InputRule({
          find: WIKILINK_INPUT_RE,
          handler: ({ state, range, match }) => {
            if (isInsideCodeContext(state)) return null;
            const target = String(match[1] ?? "").trim();
            const rawLabel = match[2] !== undefined ? String(match[2]).trim() : null;
            if (!target || WIKILINK_FORBIDDEN_RE.test(target)) return null;
            if (rawLabel && WIKILINK_FORBIDDEN_RE.test(rawLabel)) return null;
            const label = rawLabel && rawLabel !== target ? rawLabel : null;
            state.tr.replaceWith(
              range.from,
              range.to,
              this.type.create({ target, label, pipeEscaped: false }),
            );
          },
        }),
      ];
    },
    ...(nodeViews.wikilink
      ? {
          addNodeView() {
            return nodeViews.wikilink;
          },
        }
      : {}),
  });

  const MathInlineNode = Node.create({
    name: "mathInline",
    group: "inline",
    inline: true,
    atom: true,
    selectable: true,
    addAttributes() {
      return {
        tex: { default: "" },
      };
    },
    parseHTML() {
      return [{ tag: "span[data-editor-math-inline]" }];
    },
    renderHTML({ node, HTMLAttributes }) {
      return [
        "span",
        { ...HTMLAttributes, "data-editor-math-inline": node.attrs.tex || "" },
        `$${node.attrs.tex || ""}$`,
      ];
    },
    addInputRules() {
      return [
        new InputRule({
          find: MATH_INLINE_INPUT_RE,
          handler: ({ state, range, match }) => {
            if (isInsideCodeContext(state)) return null;
            const full = match[0];
            if (matchInlineMathEnd(full, 0, full.length) !== full.length - 2) return null;
            const tex = String(match[1] ?? "").trim();
            const trailing = match[2] || "";
            if (!tex || /[\r\n]/.test(tex)) return null;
            const nodes = [this.type.create({ tex })];
            if (trailing) {
              nodes.push(state.schema.text(trailing));
            }
            state.tr.replaceWith(range.from, range.to, nodes);
          },
        }),
      ];
    },
    addProseMirrorPlugins() {
      const mathType = this.type;
      return [
        new Plugin({
          key: new PluginKey("mathInlineEnterConvert"),
          props: {
            handleKeyDown(view, event) {
              if (
                event.defaultPrevented ||
                event.key !== "Enter" ||
                event.altKey ||
                event.ctrlKey ||
                event.metaKey
              ) {
                return false;
              }
              const { state } = view;
              const { $cursor } = state.selection;
              // C95: Skip single-paragraph containers (Enter does not split there),
              // inspect only the contiguous text node directly before the cursor so
              // inline atoms (wikilink, footnoteRef, softBreak, hardBreak) break the
              // match, and leave text alone when a digit immediately follows the cursor.
              if (
                !$cursor ||
                isInsideCodeContext(state) ||
                isInsideSingleParagraphContainer($cursor)
              ) {
                return false;
              }
              const nodeBefore = $cursor.nodeBefore;
              if (!nodeBefore?.isText || !nodeBefore.text) return false;
              const nextChar = $cursor.nodeAfter?.isText ? $cursor.nodeAfter.text[0] || "" : "";
              if (/\d/.test(nextChar)) return false;
              const textBefore = nodeBefore.text;
              const match = MATH_INLINE_BEFORE_ENTER_RE.exec(textBefore);
              if (!match) return false;
              const full = match[0];
              const from = $cursor.pos - full.length;
              const to = $cursor.pos;
              if (match.index === 0 && from > $cursor.start()) {
                const prevChar = state.doc.textBetween(from - 1, from, "\0", "\0");
                if (prevChar === "\\" || prevChar === "$") return false;
              }
              if (matchInlineMathEnd(full, 0, full.length) !== full.length - 1) return false;
              const tex = String(match[1] ?? "").trim();
              if (!tex || /[\r\n]/.test(tex)) return false;
              view.dispatch(state.tr.replaceWith(from, to, mathType.create({ tex })));
              // Return false so ProseMirror's native Enter handler runs on the updated state
              // (splitting paragraphs, list items, task items, headings, etc. cleanly).
              return false;
            },
          },
        }),
      ];
    },
    ...(nodeViews.mathInline
      ? {
          addNodeView() {
            return nodeViews.mathInline;
          },
        }
      : {}),
  });

  const FootnoteRefNode = Node.create({
    name: "footnoteRef",
    group: "inline",
    inline: true,
    atom: true,
    selectable: true,
    addAttributes() {
      return {
        id: { default: "1" },
      };
    },
    parseHTML() {
      return [{ tag: "sup[data-editor-footnote-ref]" }];
    },
    renderHTML({ node, HTMLAttributes }) {
      return [
        "sup",
        { ...HTMLAttributes, "data-editor-footnote-ref": node.attrs.id || "1" },
        `[^${node.attrs.id || "1"}]`,
      ];
    },
    ...(nodeViews.footnoteRef
      ? {
          addNodeView() {
            return nodeViews.footnoteRef;
          },
        }
      : {}),
  });

  const pendingMarkdownSlices = new WeakMap();
  let pasteNoticeActive = false;

  const inlineAtomToCodeText = child => {
    switch (child.type.name) {
      case "softBreak":
      case "hardBreak":
        return "\n";
      case "wikilink": {
        const target = String(child.attrs?.target || "");
        const label = child.attrs?.label;
        if (label !== null && label !== undefined && String(label).length > 0) {
          return `[[${target}${child.attrs?.pipeEscaped ? "\\|" : "|"}${label}]]`;
        }
        return `[[${target}]]`;
      }
      case "mathInline":
        return `$${String(child.attrs?.tex || "")}$`;
      case "footnoteRef":
        return `[^${String(child.attrs?.id || "1")}]`;
      default:
        return child.textContent || "";
    }
  };

  // High-priority paste preprocessing and VS Code handler (C91.6, C92, C93, C94.4):
  // runs before CodeBlock and Table so HTML table cells are flattened, table
  // spans/headers are normalized, stale paste notices are cleared, and VS Code
  // Markdown clipboards are parsed as Markdown before CodeBlock wraps them.
  const KnowledgePasteExtension = Extension.create({
    name: "knowledgePaste",
    priority: 1000,
    addProseMirrorPlugins() {
      return [
        new Plugin({
          key: new PluginKey("knowledgePaste"),
          props: {
            clipboardTextParser(text, $context, _plain, view) {
              const isInCodeBlock = Boolean($context.parent.type.spec.code);
              const inSinglePara = isInsideSingleParagraphContainer($context);
              const mdSlice = parsePlainTextMarkdownForPaste(text, view.state.schema, {
                isInCodeBlock,
                canInsertBlocks: !inSinglePara,
              });
              if (mdSlice) {
                // Preserve exact closed block boundaries against ProseMirror's
                // post-parser `Slice.maxOpen(...)` call (restored in transformPasted).
                pendingMarkdownSlices.set(view, mdSlice);
                return mdSlice;
              }
              if (!isInCodeBlock && inSinglePara && /[\r\n]/.test(String(text ?? ""))) {
                const flat = String(text ?? "")
                  .replace(/\r\n?/g, "\n")
                  .replace(/\n+/g, " ")
                  .trim();
                const flatSlice = new Slice(
                  flat ? Fragment.from(view.state.schema.text(flat)) : Fragment.empty,
                  0,
                  0,
                );
                pendingMarkdownSlices.set(view, flatSlice);
                return flatSlice;
              }
              return null;
            },
            transformPastedHTML(html) {
              return flattenPastedTableCellBlocksHtml(html);
            },
            transformPasted(slice, view) {
              const exactMdSlice = pendingMarkdownSlices.get(view);
              if (exactMdSlice) {
                pendingMarkdownSlices.delete(view);
                return normalizePastedSlice(exactMdSlice, view.state.schema);
              }
              return normalizePastedSlice(slice, view.state.schema);
            },
            handlePaste(view, event) {
              if (pasteNoticeActive) {
                pasteNoticeActive = false;
                onPasteNotice?.("");
              }
              return handleVSCodePaste(view, event, { getSourceMap });
            },
          },
        }),
      ];
    },
  });

  // Low-priority paste safety net (C89, C92): runs after `Table` (`prosemirror-tables`)
  // and `CodeBlock` so cell pastes inside a table are handled by the table plugin
  // first, and only unhandled slices that would still leave the settled document
  // unsaveable fall back to plain text with a notice.
  const KnowledgePasteGuardExtension = Extension.create({
    name: "knowledgePasteGuard",
    priority: 10,
    addProseMirrorPlugins() {
      return [
        new Plugin({
          key: new PluginKey("knowledgePasteGuard"),
          props: {
            handlePaste(view, event, slice) {
              return handleKnowledgePasteGuard(view, event, slice, {
                onPasteNotice,
                getSourceMap,
                markNoticeActive: active => {
                  pasteNoticeActive = Boolean(active);
                },
              });
            },
          },
        }),
      ];
    },
  });

  const SourceBlockIdExtension = Extension.create({
    name: "sourceBlockId",
    addGlobalAttributes() {
      return [
        {
          types: [...TOP_LEVEL_BLOCK_TYPES],
          attributes: {
            sourceBlockId: {
              default: null,
              rendered: false,
              keepOnSplit: false,
            },
          },
        },
      ];
    },
    addProseMirrorPlugins() {
      const key = new PluginKey("knowledgeDocInvariants");
      return [
        new Plugin({
          key,
          filterTransaction(tr, state) {
            if (!tr.docChanged) return true;
            // C94.2: Block typing shortcuts (such as `---` horizontal rule) from
            // splitting a table cell or footnote definition or inserting a
            // non-paragraph block into a single-paragraph container.
            if (tr.getMeta("inputRule") && isInsideSingleParagraphContainer(state.selection.$from)) {
              if (tr.doc.childCount !== state.doc.childCount) return false;
              const nextParent = tr.selection.$from.parent;
              if (nextParent.type.name !== "paragraph") return false;
              if (!isInsideSingleParagraphContainer(tr.selection.$from)) return false;
            }
            return true;
          },
          appendTransaction(transactions, _oldState, newState) {
            if (!transactions.some(tr => tr.docChanged)) return null;
            // 1. Clear duplicated top-level sourceBlockId values (C86.4).
            const seen = new Set();
            const dupOffsets = [];
            newState.doc.forEach((child, offset) => {
              const id = child.attrs?.sourceBlockId;
              if (!id) return;
              if (seen.has(id)) {
                dupOffsets.push({ offset, attrs: child.attrs });
              } else {
                seen.add(id);
              }
            });

            // 2. Enforce code-block, line-end, and table header/body row invariants:
            //    - Inside codeBlock: convert `softBreak`/`hardBreak` to `\n` (C87)
            //      and inline Markdown atoms (`wikilink`, `mathInline`, `footnoteRef`)
            //      to their Markdown source text (C94.1).
            //    - Outside codeBlock/rawMarkdownBlock: convert any raw `\r?\n`
            //      in text nodes to `hardBreak` (C91.2).
            //    - In every table: row 0 cells are `tableHeader` and all later rows
            //      are `tableCell` regardless of paste selection direction (C98.1).
            const replacements = [];
            const cellTypeFixes = [];
            const tableHeaderType = newState.schema.nodes.tableHeader;
            const tableCellType = newState.schema.nodes.tableCell;
            newState.doc.descendants((node, pos) => {
              if (node.type.name === "rawMarkdownBlock") return false;
              if (node.type.name === "table" && tableHeaderType && tableCellType) {
                let rowOffset = pos + 1;
                node.forEach((row, _rowRelOffset, rowIdx) => {
                  const expectedType = rowIdx === 0 ? tableHeaderType : tableCellType;
                  let cellOffset = rowOffset + 1;
                  row.forEach(cell => {
                    if (cell.type !== expectedType) {
                      cellTypeFixes.push({
                        pos: cellOffset,
                        type: expectedType,
                        attrs: cell.attrs,
                      });
                    }
                    cellOffset += cell.nodeSize;
                  });
                  rowOffset += row.nodeSize;
                });
                return true;
              }
              if (node.type.name === "codeBlock") {
                node.forEach((child, childOffset) => {
                  if (!child.isText) {
                    const from = pos + 1 + childOffset;
                    replacements.push({
                      from,
                      to: from + child.nodeSize,
                      kind: "toCodeText",
                      text: inlineAtomToCodeText(child),
                    });
                  }
                });
                return false;
              }
              if (node.isText && typeof node.text === "string" && /[\r\n]/.test(node.text)) {
                const re = /\r?\n/g;
                let m;
                while ((m = re.exec(node.text)) !== null) {
                  replacements.push({
                    from: pos + m.index,
                    to: pos + m.index + m[0].length,
                    kind: "toHardBreak",
                  });
                }
              }
              return true;
            });

            if (dupOffsets.length === 0 && cellTypeFixes.length === 0 && replacements.length === 0) {
              return null;
            }

            const tr = newState.tr;
            for (const { offset, attrs } of dupOffsets) {
              tr.setNodeMarkup(offset, undefined, { ...attrs, sourceBlockId: null });
            }
            for (const fix of cellTypeFixes) {
              tr.setNodeMarkup(fix.pos, fix.type, fix.attrs);
            }
            // Apply structural replacements from highest offset to lowest so
            // earlier offsets stay valid.
            replacements.sort((a, b) => b.from - a.from);
            const hardBreakType = newState.schema.nodes.hardBreak;
            for (const fix of replacements) {
              if (fix.kind === "toCodeText") {
                if (fix.text) {
                  tr.replaceWith(fix.from, fix.to, newState.schema.text(fix.text));
                } else {
                  tr.delete(fix.from, fix.to);
                }
              } else if (hardBreakType) {
                tr.replaceWith(fix.from, fix.to, hardBreakType.create());
              }
            }
            return tr;
          },
        }),
      ];
    },
  });

  return [
    KnowledgeStarterKit.configure({
      // Disable built-ins we replace or intentionally exclude from our codec schema.
      underline: false,
      bold: false,
      italic: false,
      code: false,
      link: false,
      codeBlock: false,
      bulletList: false,
      orderedList: false,
    }),
    SourceBlockIdExtension,
    KnowledgePasteExtension,
    KnowledgePasteGuardExtension,
    SoftBreakNode,
    KnowledgeBold,
    KnowledgeItalic,
    KnowledgeCode,
    KnowledgeLink,
    KnowledgeBulletList,
    KnowledgeOrderedList,
    KnowledgeTaskList,
    KnowledgeTaskItem,
    KnowledgeTable,
    TableRow,
    KnowledgeTableHeader,
    KnowledgeTableCell,
    KnowledgeCodeBlock,
    CalloutNode,
    MermaidBlockNode,
    MathBlockNode,
    FootnoteDefinitionNode,
    RawMarkdownBlockNode,
    WikilinkNode,
    MathInlineNode,
    FootnoteRefNode,
  ];
}
