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

import { Extension, InputRule, Node, markInputRule, markPasteRule } from "@tiptap/core";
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
// C88: Wait for a trailing space or punctuation mark after the closing `$` so
// price ranges like `$5-$10` or `US$5 and US$6` (closing `$` followed by a digit)
// never convert into inline math.
const MATH_INLINE_INPUT_RE = /(?<!\\)(?<!\$)\$([^\s$](?:[^$\r\n]*?[^\s$\\])?)\$([ \t.,;:!?)\]}>])$/;
// C88, C91.1: Require no whitespace directly inside delimiters (so `2 ** 3 ** 4`
// stays plain text) and use lookbehind instead of consuming leading whitespace
// into match[0] so typing `**bold**` or `_it_` works right after a `softBreak`
// or inline atom (`%leaf%`, e.g. a wikilink).
const BOLD_STAR_INPUT_RE = /(?<=^|\s|%leaf%)(\*\*(?!\s)((?:[^*\s]|[^*\s][^*]*[^*\s]))\*\*)$/;
const BOLD_STAR_PASTE_RE = /(?:^|\s)(\*\*(?!\s)((?:[^*\s]|[^*\s][^*]*[^*\s]))\*\*)/g;
const BOLD_UNDERSCORE_INPUT_RE = /(?<=^|\s|%leaf%)(__(?!\s)((?:[^_\s]|[^_\s][^_]*[^_\s]))__)$/;
const BOLD_UNDERSCORE_PASTE_RE = /(?:^|\s)(__(?!\s)((?:[^_\s]|[^_\s][^_]*[^_\s]))__)/g;
const UNDERSCORE_ITALIC_INPUT_RE = /(?<=^|\s|%leaf%)(_(?!\s)((?:[^_\s]|[^_\s][^_]*[^_\s]))_)$/;
const UNDERSCORE_ITALIC_PASTE_RE = /(?:^|\s)(_(?!\s)((?:[^_\s]|[^_\s][^_]*[^_\s]))_)/g;
const WIKILINK_FORBIDDEN_RE = /[\[\]\r\n]/;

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
 * Filters `SLASH_COMMANDS` by a typed query string. When `inTable` is true,
 * block-level inserts are hidden so users cannot split GFM tables (C91.4).
 */
export function filterSlashCommands(query, { inTable = false } = {}) {
  const q = String(query || "").trim().toLowerCase();
  const base = inTable ? SLASH_COMMANDS.filter(cmd => !cmd.block) : SLASH_COMMANDS;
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
 * instance (C90.1). Refuses block inserts inside table cells so tables are
 * never split into headerless fragments (C91.4).
 */
export function runEditorInsertCommand(editor, cmdId, rangeToDelete = null) {
  if (!editor || editor.isDestroyed) return false;
  if (isBlockInsertCommand(cmdId) && isInsideTableCell(editor.state.selection.$from)) {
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

function isInsideTableBodyCell($pos) {
  if (!$pos) return false;
  for (let depth = $pos.depth; depth >= 0; depth -= 1) {
    const name = $pos.node(depth).type.name;
    if (name === "tableCell") return true;
    if (name === "tableHeader") return false;
  }
  return false;
}

function normalizeTableNodeForMarkdown(tableNode, schema, { inBodyRow = false } = {}) {
  const rowNodes = [];
  tableNode.forEach(child => {
    if (child.type.name === "tableRow") rowNodes.push(child);
  });
  if (rowNodes.length === 0) return tableNode;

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
  if (maxCols === 0) return tableNode;

  const headerType = schema.nodes.tableHeader;
  const cellType = schema.nodes.tableCell;
  const rowType = schema.nodes.tableRow;
  const paraType = schema.nodes.paragraph;

  const nextRows = [];
  for (let r = 0; r < grid.length; r += 1) {
    const targetType = !inBodyRow && r === 0 ? headerType : cellType;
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

  const rebuilt = tableNode.type.create(tableNode.attrs, nextRows, tableNode.marks);
  return rebuilt.eq(tableNode) ? tableNode : rebuilt;
}

function normalizeFragmentTables(fragment, schema, options) {
  let changed = false;
  const children = [];
  fragment.forEach(node => {
    let nextNode = node;
    if (node.type.name === "table") {
      nextNode = normalizeTableNodeForMarkdown(node, schema, options);
      if (nextNode !== node) changed = true;
    } else if (
      (node.type.name === "tableCell" || node.type.name === "tableHeader") &&
      (Number(node.attrs?.colspan ?? 1) > 1 || Number(node.attrs?.rowspan ?? 1) > 1)
    ) {
      nextNode = node.type.create(
        { ...node.attrs, colspan: 1, rowspan: 1 },
        normalizeFragmentTables(node.content, schema, options),
        node.marks,
      );
      changed = true;
    } else if (node.content && node.content.childCount > 0) {
      const nextContent = normalizeFragmentTables(node.content, schema, options);
      if (nextContent !== node.content) {
        nextNode = node.copy(nextContent);
        changed = true;
      }
    }
    children.push(nextNode);
  });
  return changed ? Fragment.fromArray(children) : fragment;
}

/**
 * Normalizes pasted HTML tables so they stay valid GFM Markdown tables (C86, C89):
 * - Expands `colspan`/`rowspan` into explicit empty cells so subsequent cells
 *   keep their original columns.
 * - Promotes the first row to `tableHeader` cells (spreadsheets often paste
 *   `<td>` only) and converts any body-row `tableHeader` cells to `tableCell`
 *   (or all cells to `tableCell` when pasting inside a table body cell).
 * - Pads every row to a uniform column count.
 */
export function normalizePastedSlice(slice, schema, { inBodyRow = false } = {}) {
  if (!slice || !slice.content || !schema) return slice;
  const nextContent = normalizeFragmentTables(slice.content, schema, { inBodyRow });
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
  if (isInsideTableCell($from)) {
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

/**
 * Shared paste handler for both the browser editor and jsdom runtime tests
 * (C89, C90, C91.6):
 * - Intercepts VS Code Markdown clipboard payloads (`vscode-editor-data`)
 *   before TipTap's CodeBlock handler can wrap them in a `markdown` fence.
 * - Verifies every pasted slice against `serializeDocChecked`; if inserting it
 *   would put a valid document into a refused state (e.g., a list inside a
 *   table cell splitting a table), falls back to plain text and notifies the UI.
 */
export function handleKnowledgePaste(
  view,
  event,
  slice,
  { onPasteNotice = null, getSourceMap = null } = {},
) {
  const { state } = view;
  const $from = state.selection.$from;
  const sourceMap = typeof getSourceMap === "function" ? getSourceMap() : null;

  const clipboard = event?.clipboardData || null;
  if (clipboard) {
    const vscodeRaw = clipboard.getData("vscode-editor-data") || "";
    if (vscodeRaw) {
      let vscodeMode = "";
      try {
        vscodeMode = String(JSON.parse(vscodeRaw)?.mode || "").toLowerCase();
      } catch {
        vscodeMode = "";
      }
      const plain = clipboard.getData("text/plain") || "";
      if (
        plain &&
        (vscodeMode === "markdown" ||
          vscodeMode === "mdx" ||
          vscodeMode === "plaintext" ||
          isInsideTableCell($from))
      ) {
        const mdSlice = parsePlainTextMarkdownForPaste(plain, state.schema, {
          isInCodeBlock: Boolean($from.parent.type.spec.code),
          canInsertBlocks: !isInsideTableCell($from),
        });
        if (mdSlice) {
          const candidate = buildPasteCandidateTransaction(state, mdSlice);
          if (serializeDocChecked(candidate.doc.toJSON(), sourceMap).ok) {
            view.dispatch(
              candidate.scrollIntoView().setMeta("paste", true).setMeta("uiEvent", "paste"),
            );
            return true;
          }
        }
        view.dispatch(buildPlainTextPasteTransaction(state, plain));
        return true;
      }
      // Non-Markdown VS Code language outside table cells: defer to CodeBlock handler.
      if (plain && vscodeMode) return false;
    }
  }

  if (!slice || slice.size === 0) return false;
  const trialTr = buildPasteCandidateTransaction(state, slice);
  if (serializeDocChecked(trialTr.doc.toJSON(), sourceMap).ok) {
    return false;
  }

  // Only intercept with plain-text fallback when the document was valid prior
  // to the paste (so pre-existing refusal banners aren't masked).
  if (!serializeDocChecked(state.doc.toJSON(), sourceMap).ok) {
    return false;
  }

  const fallbackText = clipboard?.getData("text/plain") || sliceToPlainText(slice);
  view.dispatch(buildPlainTextPasteTransaction(state, fallbackText));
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
  });

  // C88, C91.1: Require no spaces directly inside bold delimiters so expressions
  // like `2 ** 3 ** 4` stay plain text, and allow typing right after softBreak.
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
      return [
        markPasteRule({
          find: BOLD_STAR_PASTE_RE,
          type: this.type,
        }),
        markPasteRule({
          find: BOLD_UNDERSCORE_PASTE_RE,
          type: this.type,
        }),
      ];
    },
  });

  // C83.4, C91.1, C91.7: Extend TipTap's Italic to keep `_italic_` and Ctrl+I
  // while disabling `*...*` so `2 * 3 * 4` never italicizes `3`.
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
      return [
        markPasteRule({
          find: UNDERSCORE_ITALIC_PASTE_RE,
          type: this.type,
        }),
      ];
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
  }).configure({
    openOnClick: false,
    autolink: false,
    linkOnPaste: true,
    isAllowedUri: url => isSafeLinkHref(url),
    validate: url => isSafeLinkHref(url),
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
  // C87: Allow `softBreak` inside `codeBlock` content so converting wrapped
  // paragraphs/list items or joining into a code block keeps line ends until
  // `appendTransaction` converts every `softBreak` inside a code block to `\n`.
  const baseCodeBlock = CodeBlockLowlight.extend({
    content: "(text | softBreak)*",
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

  const FootnoteDefinitionNode = Node.create({
    name: "footnoteDefinition",
    group: "block",
    content: "block+",
    defining: true,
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
            if (trailing) nodes.push(state.schema.text(trailing));
            state.tr.replaceWith(range.from, range.to, nodes);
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

  const KnowledgePasteExtension = Extension.create({
    name: "knowledgePaste",
    // High priority so our paste handler runs before CodeBlock's VS Code handler (C91.6).
    priority: 1000,
    addProseMirrorPlugins() {
      return [
        new Plugin({
          key: new PluginKey("knowledgePaste"),
          props: {
            clipboardTextParser(text, $context, _plain, view) {
              const mdSlice = parsePlainTextMarkdownForPaste(text, view.state.schema, {
                isInCodeBlock: Boolean($context.parent.type.spec.code),
                canInsertBlocks: !isInsideTableCell($context),
              });
              if (mdSlice) {
                // Preserve exact closed block boundaries against ProseMirror's
                // post-parser `Slice.maxOpen(...)` call (restored in transformPasted).
                pendingMarkdownSlices.set(view, mdSlice);
              }
              return mdSlice;
            },
            transformPasted(slice, view) {
              const inBodyRow = isInsideTableBodyCell(view.state.selection.$from);
              const exactMdSlice = pendingMarkdownSlices.get(view);
              if (exactMdSlice) {
                pendingMarkdownSlices.delete(view);
                return normalizePastedSlice(exactMdSlice, view.state.schema, { inBodyRow });
              }
              return normalizePastedSlice(slice, view.state.schema, { inBodyRow });
            },
            handlePaste(view, event, slice) {
              return handleKnowledgePaste(view, event, slice, {
                onPasteNotice,
                getSourceMap,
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

            // 2. Enforce line-end invariants in every settled state:
            //    - Inside codeBlock: convert any `softBreak` to `\n` (C87).
            //    - Outside codeBlock/rawMarkdownBlock: convert any raw `\r?\n`
            //      in text nodes to `hardBreak` (C91.2).
            const replacements = [];
            newState.doc.descendants((node, pos) => {
              if (node.type.name === "rawMarkdownBlock") return false;
              if (node.type.name === "codeBlock") {
                node.forEach((child, childOffset) => {
                  if (child.type.name === "softBreak") {
                    const from = pos + 1 + childOffset;
                    replacements.push({ from, to: from + child.nodeSize, kind: "toNewline" });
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

            if (dupOffsets.length === 0 && replacements.length === 0) return null;

            const tr = newState.tr;
            for (const { offset, attrs } of dupOffsets) {
              tr.setNodeMarkup(offset, undefined, { ...attrs, sourceBlockId: null });
            }
            // Apply structural replacements from highest offset to lowest so
            // earlier offsets stay valid.
            replacements.sort((a, b) => b.from - a.from);
            const hardBreakType = newState.schema.nodes.hardBreak;
            for (const fix of replacements) {
              if (fix.kind === "toNewline") {
                tr.replaceWith(fix.from, fix.to, newState.schema.text("\n"));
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
    StarterKit.configure({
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
