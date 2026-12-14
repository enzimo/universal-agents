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

import { Extension, InputRule, Mark, Node, markInputRule, markPasteRule, mergeAttributes } from "@tiptap/core";
import { Fragment, Node as PMNode, Slice } from "@tiptap/pm/model";
import { Plugin, PluginKey } from "@tiptap/pm/state";
import StarterKit from "@tiptap/starter-kit";
import Code from "@tiptap/extension-code";
import Link from "@tiptap/extension-link";
import { BulletList, OrderedList, TaskItem, TaskList } from "@tiptap/extension-list";
import { Table, TableCell, TableHeader, TableRow } from "@tiptap/extension-table";
import CodeBlockLowlight from "@tiptap/extension-code-block-lowlight";
import { createLowlight } from "lowlight";
import { checkVisualEditorFidelity } from "../markdown/codec.mjs";
import { isSafeLinkHref } from "../markdown/urls.mjs";
import { matchInlineMathEnd } from "../markdown/wikilinks.mjs";

const DEFAULT_EMPTY_LOWLIGHT = createLowlight();
const WIKILINK_INPUT_RE = /(?<!\\)\[\[([^[\]\r\n|]+?)(?:\|([^[\]\r\n]+?))?\]\]$/;
const MATH_INLINE_INPUT_RE = /(?<!\\)(?<!\$)\$([^\s$](?:[^$\r\n]*?[^\s$\\])?)\$$/;
const UNDERSCORE_ITALIC_INPUT_RE = /(?:^|\s)(_(?!\s)((?:[^_\s]|[^_\s][^_]*[^_\s]))_)$/;
const UNDERSCORE_ITALIC_PASTE_RE = /(?:^|\s)(_(?!\s)((?:[^_\s]|[^_\s][^_]*[^_\s]))_)/g;
const WIKILINK_FORBIDDEN_RE = /[\[\]\r\n]/;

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
  { id: "h1", label: "Heading 1", hint: "# Big section heading", keywords: "h1 title heading" },
  { id: "h2", label: "Heading 2", hint: "## Section heading", keywords: "h2 heading" },
  { id: "h3", label: "Heading 3", hint: "### Subsection heading", keywords: "h3 heading" },
  { id: "bulletList", label: "Bullet list", hint: "Unordered list", keywords: "ul bullet list" },
  { id: "orderedList", label: "Numbered list", hint: "1. Ordered list", keywords: "ol numbered list" },
  { id: "taskList", label: "Task list", hint: "- [ ] Checklist items", keywords: "todo checklist task" },
  { id: "calloutNote", label: "Callout (Note)", hint: "Highlighted note block", keywords: "callout note info" },
  { id: "calloutWarning", label: "Callout (Warning)", hint: "Highlighted warning block", keywords: "callout warn caution" },
  { id: "blockquote", label: "Quote", hint: "Block quotation", keywords: "quote blockquote" },
  { id: "table", label: "Table", hint: "Header row + 2 data rows", keywords: "table grid gfm" },
  { id: "codeBlock", label: "Code block", hint: "Syntax-highlighted code", keywords: "code fence snippet" },
  { id: "mathBlock", label: "Math block (LaTeX)", hint: "$$ Display equation $$", keywords: "math latex katex equation" },
  { id: "mathInline", label: "Inline math", hint: "$x^2$ inline formula", keywords: "math inline latex formula" },
  { id: "mermaidBlock", label: "Mermaid diagram", hint: "Flowchart, sequence, or state diagram", keywords: "mermaid diagram flowchart chart" },
  { id: "wikilink", label: "Wikilink", hint: "[[page-name]] internal link", keywords: "wikilink link page" },
  { id: "horizontalRule", label: "Divider", hint: "Horizontal rule", keywords: "hr divider line rule" },
]);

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
 * Filters `SLASH_COMMANDS` by a typed query string.
 */
export function filterSlashCommands(query) {
  const q = String(query || "").trim().toLowerCase();
  if (!q) return [...SLASH_COMMANDS];
  return SLASH_COMMANDS.filter(
    cmd =>
      cmd.label.toLowerCase().includes(q) ||
      cmd.keywords.includes(q) ||
      cmd.id.toLowerCase().includes(q),
  );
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
    if (child.type !== "text") return true;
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

function normalizeFragmentTableSpans(fragment) {
  let changed = false;
  const children = [];
  fragment.forEach(node => {
    let nextNode = node;
    if (
      (node.type.name === "tableCell" || node.type.name === "tableHeader") &&
      (Number(node.attrs?.colspan ?? 1) > 1 || Number(node.attrs?.rowspan ?? 1) > 1)
    ) {
      nextNode = node.type.create(
        { ...node.attrs, colspan: 1, rowspan: 1 },
        normalizeFragmentTableSpans(node.content),
        node.marks,
      );
      changed = true;
    } else if (node.content && node.content.childCount > 0) {
      const nextContent = normalizeFragmentTableSpans(node.content);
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
 * Resets merged table cell spans (`colspan`/`rowspan` > 1) back to 1 on pasted
 * HTML tables so Markdown tables never fail the save check after a paste (C86).
 */
export function stripMergedTableSpansFromSlice(slice) {
  if (!slice || !slice.content) return slice;
  const nextContent = normalizeFragmentTableSpans(slice.content);
  if (nextContent === slice.content) return slice;
  return new Slice(nextContent, slice.openStart, slice.openEnd);
}

/**
 * Builds the exact TipTap extension list shared between the real ProseMirror
 * schema tests and the browser `QuietMarkdownEditor`.
 */
export function createKnowledgeExtensions({ lowlight = null, nodeViews = {} } = {}) {
  const KnowledgeCode = Code.extend({
    // C66.1: allow bold, italic, strike, and link marks alongside inline code.
    excludes: "",
  });

  // C83.4: Keep `_italic_` and Ctrl+I, disable TipTap's `*...*` italic input rule
  // so typing expressions like `2 * 3 * 4` never silently italicizes `3`.
  const KnowledgeItalic = Mark.create({
    name: "italic",
    addOptions() {
      return { HTMLAttributes: {} };
    },
    parseHTML() {
      return [
        { tag: "em" },
        {
          tag: "i",
          getAttrs: node => node.style.fontStyle !== "normal" && null,
        },
        {
          style: "font-style=normal",
          clearMark: mark => mark.type.name === this.name,
        },
        { style: "font-style=italic" },
      ];
    },
    renderHTML({ HTMLAttributes }) {
      return ["em", mergeAttributes(this.options.HTMLAttributes, HTMLAttributes), 0];
    },
    addCommands() {
      return {
        setItalic: () => ({ commands }) => commands.setMark(this.name),
        toggleItalic: () => ({ commands }) => commands.toggleMark(this.name),
        unsetItalic: () => ({ commands }) => commands.unsetMark(this.name),
      };
    },
    addKeyboardShortcuts() {
      return {
        "Mod-i": () => this.editor.commands.toggleItalic(),
        "Mod-I": () => this.editor.commands.toggleItalic(),
      };
    },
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
  const baseCodeBlock = CodeBlockLowlight.configure({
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
            if (matchInlineMathEnd(full, 0, full.length) !== full.length - 1) return null;
            const tex = String(match[1] ?? "").trim();
            if (!tex || /[\r\n]/.test(tex)) return null;
            state.tr.replaceWith(range.from, range.to, this.type.create({ tex }));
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
      const key = new PluginKey("uniqueSourceBlockId");
      return [
        new Plugin({
          key,
          appendTransaction(transactions, _oldState, newState) {
            if (!transactions.some(tr => tr.docChanged)) return null;
            // Clear duplicated top-level sourceBlockId values (e.g. from mid-block
            // Enter splits or block copy/paste, C86.4) so each id stays unique.
            const seen = new Set();
            let tr = null;
            newState.doc.forEach((child, offset) => {
              const id = child.attrs?.sourceBlockId;
              if (!id) return;
              if (seen.has(id)) {
                if (!tr) tr = newState.tr;
                tr.setNodeMarkup(offset, undefined, { ...child.attrs, sourceBlockId: null });
              } else {
                seen.add(id);
              }
            });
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
      italic: false,
      code: false,
      link: false,
      codeBlock: false,
      bulletList: false,
      orderedList: false,
    }),
    SourceBlockIdExtension,
    SoftBreakNode,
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
