import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { EditorContent, ReactNodeViewRenderer, useEditor, useEditorState } from "@tiptap/react";
import { common, createLowlight } from "lowlight";
import {
  CodecSerializationError,
  checkVisualEditorFidelity,
  serializeDocChecked,
} from "../markdown/codec.mjs";
import { isSafeLinkHref } from "../markdown/urls.mjs";
import {
  KNOWLEDGE_EDITOR_PASTE_RULES,
  createKnowledgeExtensions,
  detectTriggerContext,
  filterSlashCommands,
  runEditorInsertCommand,
} from "./extensions.mjs";
import {
  CalloutNodeView,
  CodeBlockNodeView,
  EditorThemeContext,
  FootnoteDefinitionNodeView,
  FootnoteRefNodeView,
  MathBlockNodeView,
  MathInlineNodeView,
  MermaidBlockNodeView,
  RawMarkdownBlockNodeView,
  WikilinkNodeView,
} from "./NodeViews.jsx";

const editorLowlight = createLowlight(common);
const SERIALIZE_DEBOUNCE_MS = 250;
const EMPTY_TOOLBAR_STATE = Object.freeze({
  h1: false,
  h2: false,
  h3: false,
  bold: false,
  italic: false,
  strike: false,
  code: false,
  link: false,
  bulletList: false,
  taskList: false,
  inTable: false,
  inTableHeader: false,
  inSingleParagraph: false,
  canUndo: false,
});

export function QuietMarkdownEditor({
  markdown,
  space = "team",
  theme = "paper",
  apiClient,
  onChangeMarkdown,
  onVisualDirtyChange = null,
  flushRef = null,
}) {
  const initialFidelity = useMemo(() => checkVisualEditorFidelity(markdown || ""), []);
  const [editorMode, setEditorMode] = useState(
    initialFidelity.safeForVisual ? "visual" : "raw",
  ); // "visual" | "raw"
  const [rawText, setRawText] = useState(markdown || "");
  const [codecError, setCodecError] = useState("");
  const [fidelityNotice, setFidelityNotice] = useState(
    initialFidelity.safeForVisual ? "" : initialFidelity.reason || "",
  );
  const [pasteNotice, setPasteNotice] = useState("");

  // Trigger menus (`/` slash command and `[[` wikilink autocomplete)
  const [trigger, setTrigger] = useState(null); // { kind, query, from, to, top, left, openAbove }
  const [triggerIndex, setTriggerIndex] = useState(0);
  const [wikiResults, setWikiResults] = useState([]);
  const [wikiSearching, setWikiSearching] = useState(false);

  // Floating selection BubbleMenu
  const [bubblePos, setBubblePos] = useState(null); // { top, left } | null

  const wrapperRef = useRef(null);
  const initialMarkdownRef = useRef(markdown || "");
  const sourceMapRef = useRef(initialFidelity.sourceMap);
  const lastEmittedRef = useRef(markdown || "");
  const checkTimerRef = useRef(null);
  const onChangeMarkdownRef = useRef(onChangeMarkdown);
  onChangeMarkdownRef.current = onChangeMarkdown;
  const onVisualDirtyChangeRef = useRef(onVisualDirtyChange);
  onVisualDirtyChangeRef.current = onVisualDirtyChange;

  const extensions = useMemo(
    () =>
      createKnowledgeExtensions({
        lowlight: editorLowlight,
        onPasteNotice: message => setPasteNotice(message || ""),
        getSourceMap: () => sourceMapRef.current,
        nodeViews: {
          callout: ReactNodeViewRenderer(CalloutNodeView),
          codeBlock: ReactNodeViewRenderer(CodeBlockNodeView),
          mermaidBlock: ReactNodeViewRenderer(MermaidBlockNodeView),
          mathBlock: ReactNodeViewRenderer(MathBlockNodeView),
          mathInline: ReactNodeViewRenderer(MathInlineNodeView),
          wikilink: ReactNodeViewRenderer(WikilinkNodeView),
          footnoteRef: ReactNodeViewRenderer(FootnoteRefNodeView),
          footnoteDefinition: ReactNodeViewRenderer(FootnoteDefinitionNodeView),
          rawMarkdownBlock: ReactNodeViewRenderer(RawMarkdownBlockNodeView),
        },
      }),
    [],
  );

  const clearPendingCheck = useCallback(() => {
    if (checkTimerRef.current !== null) {
      clearTimeout(checkTimerRef.current);
      checkTimerRef.current = null;
    }
  }, []);

  useEffect(() => clearPendingCheck, [clearPendingCheck]);

  const runSerializationCheck = useCallback(ed => {
    if (!ed || ed.isDestroyed) {
      return { ok: true, markdown: lastEmittedRef.current };
    }
    try {
      const res = serializeDocChecked(ed.getJSON(), sourceMapRef.current);
      if (!res.ok) {
        const message = res.error || "Could not convert this document to Markdown.";
        setCodecError(message);
        onVisualDirtyChangeRef.current?.(true);
        return { ok: false, error: message };
      }
      setCodecError("");
      lastEmittedRef.current = res.markdown;
      setRawText(res.markdown);
      onChangeMarkdownRef.current?.(res.markdown);
      onVisualDirtyChangeRef.current?.(res.markdown !== initialMarkdownRef.current);
      return { ok: true, markdown: res.markdown };
    } catch (err) {
      const message =
        err instanceof CodecSerializationError
          ? err.message
          : String(err?.message || "Could not convert this document to Markdown.");
      setCodecError(message);
      onVisualDirtyChangeRef.current?.(true);
      return { ok: false, error: message };
    }
  }, []);

  const computeRelativeCoords = useCallback((view, pos) => {
    const wrap = wrapperRef.current;
    if (!wrap) return { top: 48, left: 16, openAbove: false };
    try {
      const coords = view.coordsAtPos(pos);
      const rect = wrap.getBoundingClientRect();
      const viewportHeight = typeof window !== "undefined" ? window.innerHeight : 900;
      const spaceBelow = viewportHeight - coords.bottom;
      const openAbove = spaceBelow < 268 && coords.top > spaceBelow;
      return {
        top: openAbove
          ? Math.max(8, coords.top - rect.top - 6)
          : Math.max(8, coords.bottom - rect.top + 6),
        left: Math.max(8, Math.min(rect.width - 280, coords.left - rect.left)),
        openAbove,
      };
    } catch {
      return { top: 48, left: 16, openAbove: false };
    }
  }, []);

  const syncOverlays = useCallback(
    editorInstance => {
      if (!editorInstance || editorInstance.isDestroyed) return;
      const { state, view } = editorInstance;
      const { selection } = state;

      // Floating selection BubbleMenu when text is selected.
      if (!selection.empty && selection.$from.parent.isTextblock) {
        const wrap = wrapperRef.current;
        if (wrap) {
          try {
            const fromCoords = view.coordsAtPos(selection.from);
            const toCoords = view.coordsAtPos(selection.to);
            const rect = wrap.getBoundingClientRect();
            const centerX = (fromCoords.left + toCoords.right) / 2 - rect.left;
            setBubblePos({
              top: Math.max(4, fromCoords.top - rect.top - 42),
              left: Math.max(8, Math.min(rect.width - 240, centerX - 110)),
            });
          } catch {
            setBubblePos(null);
          }
        }
        setTrigger(null);
        return;
      }

      setBubblePos(null);

      // Cursor trigger detection (`/` slash menu and `[[` wikilink autocomplete).
      const $from = selection.$from;
      if ($from.parent.isTextblock && $from.parent.type.name !== "codeBlock") {
        const textBefore = $from.parent.textBetween(
          0,
          $from.parentOffset,
          undefined,
          leaf => (leaf.type.name === "softBreak" ? " " : "\ufffc"),
        );
        const detected = detectTriggerContext(textBefore);
        if (detected) {
          const from = selection.from - detected.matchLength;
          const pos = computeRelativeCoords(view, selection.from);
          setTrigger(prev => {
            if (
              prev &&
              prev.kind === detected.kind &&
              prev.query === detected.query &&
              prev.from === from &&
              prev.openAbove === pos.openAbove
            ) {
              return prev;
            }
            setTriggerIndex(0);
            return {
              kind: detected.kind,
              query: detected.query,
              from,
              to: selection.from,
              top: pos.top,
              left: pos.left,
              openAbove: pos.openAbove,
            };
          });
          return;
        }
      }
      setTrigger(null);
    },
    [computeRelativeCoords],
  );

  const editor = useEditor({
    extensions,
    enablePasteRules: KNOWLEDGE_EDITOR_PASTE_RULES,
    content: initialFidelity.doc,
    editorProps: {
      attributes: {
        class: "kb-tiptap-content",
        "data-testid": "tiptap-editor-content",
        "aria-label": "Visual Markdown editor",
      },
    },
    onUpdate({ editor: ed, transaction }) {
      syncOverlays(ed);
      if (!transaction?.getMeta?.("knowledgePasteFallback")) {
        setPasteNotice("");
      }
      // Notify parent immediately before debounced serialization so refused or
      // pending edits still count as unsaved work (C81, C86.1).
      onVisualDirtyChangeRef.current?.(true);
      clearPendingCheck();
      checkTimerRef.current = setTimeout(() => {
        checkTimerRef.current = null;
        runSerializationCheck(ed);
      }, SERIALIZE_DEBOUNCE_MS);
    },
    onSelectionUpdate({ editor: ed }) {
      syncOverlays(ed);
    },
  });

  // C82: Subscribe only to the flags displayed by the toolbar, table bar, and BubbleMenu
  // so selection moves update active button states without redrawing on every keystroke.
  const toolbarState =
    useEditorState({
      editor,
      selector: ({ editor: ed }) => {
        if (!ed || ed.isDestroyed) return EMPTY_TOOLBAR_STATE;
        return {
          h1: ed.isActive("heading", { level: 1 }),
          h2: ed.isActive("heading", { level: 2 }),
          h3: ed.isActive("heading", { level: 3 }),
          bold: ed.isActive("bold"),
          italic: ed.isActive("italic"),
          strike: ed.isActive("strike"),
          code: ed.isActive("code"),
          link: ed.isActive("link"),
          bulletList: ed.isActive("bulletList"),
          taskList: ed.isActive("taskList"),
          inTable: ed.isActive("table"),
          inTableHeader: ed.isActive("tableHeader"),
          inSingleParagraph: ed.isActive("table") || ed.isActive("footnoteDefinition"),
          canUndo: ed.can().undo(),
        };
      },
    }) || EMPTY_TOOLBAR_STATE;

  // Expose flushRef so PageEditorShell's Save always gets the latest validated Markdown.
  useEffect(() => {
    if (!flushRef) return undefined;
    flushRef.current = () => {
      clearPendingCheck();
      if (editorMode === "raw") {
        return { ok: true, markdown: rawText };
      }
      if (!editor) {
        return { ok: true, markdown: lastEmittedRef.current };
      }
      return runSerializationCheck(editor);
    };
    return () => {
      flushRef.current = null;
    };
  }, [flushRef, editorMode, rawText, editor, clearPendingCheck, runSerializationCheck]);

  // Fetch wikilink autocomplete candidates when `[[` trigger is open.
  useEffect(() => {
    if (!trigger || trigger.kind !== "wikilink" || !apiClient) {
      setWikiResults([]);
      setWikiSearching(false);
      return undefined;
    }
    const ac = new AbortController();
    setWikiSearching(true);
    const timer = setTimeout(() => {
      apiClient
        .listPages({
          space,
          status: "active",
          query: trigger.query.trim(),
          offset: 0,
          signal: ac.signal,
        })
        .then(res => {
          if (!ac.signal.aborted) {
            setWikiResults(Array.isArray(res?.pages) ? res.pages.slice(0, 8) : []);
          }
        })
        .catch(() => {
          if (!ac.signal.aborted) setWikiResults([]);
        })
        .finally(() => {
          if (!ac.signal.aborted) setWikiSearching(false);
        });
    }, 90);
    return () => {
      clearTimeout(timer);
      ac.abort();
    };
  }, [trigger?.kind, trigger?.query, apiClient, space]);

  const slashItems = useMemo(
    () =>
      trigger?.kind === "slash"
        ? filterSlashCommands(trigger.query, { inSingleParagraph: toolbarState.inSingleParagraph })
        : [],
    [trigger, toolbarState.inSingleParagraph],
  );

  const wikiMenuItems = useMemo(() => {
    if (trigger?.kind !== "wikilink") return [];
    const items = wikiResults.map(p => ({
      id: `wiki-${p.space}/${p.page}`,
      target: p.page,
      label: p.title || p.page,
      hint: `${p.space}/${p.page}`,
    }));
    const trimmed = trigger.query.trim();
    if (trimmed && !items.some(i => i.target.toLowerCase() === trimmed.toLowerCase())) {
      items.push({
        id: `wiki-new-${trimmed}`,
        target: trimmed,
        label: `Link to [[${trimmed}]]`,
        hint: "New / red link",
      });
    }
    return items;
  }, [trigger, wikiResults]);

  const runInsertCommand = useCallback(
    (cmdId, rangeToDelete = null) => {
      if (!editor) return;
      runEditorInsertCommand(editor, cmdId, rangeToDelete);
      setTrigger(null);
    },
    [editor],
  );

  const insertWikilinkTarget = useCallback(
    (targetSlug, rangeToDelete = null) => {
      if (!editor || !targetSlug) return;
      let chain = editor.chain().focus();
      if (rangeToDelete) {
        chain = chain.deleteRange(rangeToDelete);
      }
      chain
        .insertContent({
          type: "wikilink",
          attrs: { target: targetSlug, label: null, pipeEscaped: false },
        })
        .run();
      setTrigger(null);
    },
    [editor],
  );

  function promptSetLink() {
    if (!editor) return;
    const prev = editor.getAttributes("link")?.href || "";
    const href = window.prompt("Link URL (https://, http://, mailto:, /path, or #section):", prev);
    if (href === null) return;
    const trimmed = href.trim();
    if (!trimmed) {
      editor.chain().focus().unsetLink().run();
      return;
    }
    if (!isSafeLinkHref(trimmed)) {
      setCodecError(`Unsupported link address "${trimmed.slice(0, 80)}". Use https://, http://, mailto:, /, or #.`);
      return;
    }
    setCodecError("");
    editor.chain().focus().extendMarkRange("link").setLink({ href: trimmed }).run();
  }

  function toggleMode() {
    clearPendingCheck();
    setPasteNotice("");
    if (editorMode === "visual") {
      if (!editor) {
        setEditorMode("raw");
        return;
      }
      const res = runSerializationCheck(editor);
      if (!res.ok) {
        // C81: Never trap the user in a dead-end refused state; allow switching
        // to Raw Markdown with the last valid Markdown after explicit confirmation.
        if (
          typeof window.confirm === "function" &&
          window.confirm(
            "The last visual change could not be converted to Markdown. Switch to Raw Markdown using the last valid text instead? Unconverted changes since then will not be carried over.",
          )
        ) {
          const fallback = lastEmittedRef.current;
          setCodecError("");
          setRawText(fallback);
          onChangeMarkdownRef.current?.(fallback);
          onVisualDirtyChangeRef.current?.(fallback !== initialMarkdownRef.current);
          setFidelityNotice(
            "Switched to Raw Markdown using the last valid text. Changes that could not be converted were not carried over.",
          );
          setTrigger(null);
          setBubblePos(null);
          setEditorMode("raw");
        }
        return;
      }
      setTrigger(null);
      setBubblePos(null);
      setEditorMode("raw");
      return;
    }

    // Raw -> Visual
    const checked = checkVisualEditorFidelity(rawText);
    if (!checked.safeForVisual) {
      setFidelityNotice(
        checked.reason ||
          "This page uses Markdown formatting that must stay in Raw Markdown to keep every character intact.",
      );
      return;
    }
    sourceMapRef.current = checked.sourceMap;
    lastEmittedRef.current = rawText;
    setCodecError("");
    setFidelityNotice("");
    if (editor && !editor.isDestroyed) {
      editor.commands.setContent(checked.doc, { emitUpdate: false });
    }
    setEditorMode("visual");
  }

  function handleWrapperKeyDown(e) {
    if (!trigger) return;
    const items = trigger.kind === "slash" ? slashItems : wikiMenuItems;
    if (e.key === "Escape") {
      e.preventDefault();
      setTrigger(null);
      return;
    }
    if (items.length === 0) return;
    if (e.key === "ArrowDown") {
      e.preventDefault();
      setTriggerIndex(i => (i + 1) % items.length);
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      setTriggerIndex(i => (i - 1 + items.length) % items.length);
    } else if (e.key === "Enter" || e.key === "Tab") {
      e.preventDefault();
      const chosen = items[triggerIndex] || items[0];
      const range = { from: trigger.from, to: trigger.to };
      if (trigger.kind === "slash") {
        runInsertCommand(chosen.id, range);
      } else {
        insertWikilinkTarget(chosen.target, range);
      }
    }
  }

  const inTable = toolbarState.inTable;
  const blockInsertDisabled = toolbarState.inSingleParagraph;
  const singleParagraphPlace = inTable ? "a table cell" : "a footnote definition";

  return (
    <div
      ref={wrapperRef}
      className="kb-card kb-editor-surface"
      onKeyDownCapture={handleWrapperKeyDown}
      data-testid="quiet-markdown-editor"
    >
      <div className="kb-ed-toolbar" role="toolbar" aria-label="Markdown formatting">
        {editorMode === "visual" && editor ? (
          <div className="kb-ed-toolbar-group">
            <button
              type="button"
              className={`kb-btn kb-btn-sm${toolbarState.h1 ? " kb-btn-primary" : ""}`}
              disabled={blockInsertDisabled}
              onClick={() => runInsertCommand("h1")}
              title={
                blockInsertDisabled
                  ? `Headings cannot be placed inside ${singleParagraphPlace}`
                  : "Heading 1"
              }
            >
              H1
            </button>
            <button
              type="button"
              className={`kb-btn kb-btn-sm${toolbarState.h2 ? " kb-btn-primary" : ""}`}
              disabled={blockInsertDisabled}
              onClick={() => runInsertCommand("h2")}
              title={
                blockInsertDisabled
                  ? `Headings cannot be placed inside ${singleParagraphPlace}`
                  : "Heading 2"
              }
            >
              H2
            </button>
            <button
              type="button"
              className={`kb-btn kb-btn-sm${toolbarState.h3 ? " kb-btn-primary" : ""}`}
              disabled={blockInsertDisabled}
              onClick={() => runInsertCommand("h3")}
              title={
                blockInsertDisabled
                  ? `Headings cannot be placed inside ${singleParagraphPlace}`
                  : "Heading 3"
              }
            >
              H3
            </button>
            <button
              type="button"
              className={`kb-btn kb-btn-sm${toolbarState.bold ? " kb-btn-primary" : ""}`}
              onClick={() => editor.chain().focus().toggleBold().run()}
              title="Bold"
            >
              <strong>B</strong>
            </button>
            <button
              type="button"
              className={`kb-btn kb-btn-sm${toolbarState.italic ? " kb-btn-primary" : ""}`}
              onClick={() => editor.chain().focus().toggleItalic().run()}
              title="Italic"
            >
              <em>I</em>
            </button>
            <button
              type="button"
              className={`kb-btn kb-btn-sm${toolbarState.strike ? " kb-btn-primary" : ""}`}
              onClick={() => editor.chain().focus().toggleStrike().run()}
              title="Strikethrough"
            >
              <s>S</s>
            </button>
            <button
              type="button"
              className={`kb-btn kb-btn-sm${toolbarState.code ? " kb-btn-primary" : ""}`}
              onClick={() => editor.chain().focus().toggleCode().run()}
              title="Inline code"
            >
              {"</>"}
            </button>
            <button
              type="button"
              className={`kb-btn kb-btn-sm${toolbarState.link ? " kb-btn-primary" : ""}`}
              onClick={promptSetLink}
              title="Insert or edit link"
            >
              Link
            </button>
            <button
              type="button"
              className={`kb-btn kb-btn-sm${toolbarState.bulletList ? " kb-btn-primary" : ""}`}
              disabled={blockInsertDisabled}
              onClick={() => runInsertCommand("bulletList")}
              title={
                blockInsertDisabled
                  ? `Lists cannot be placed inside ${singleParagraphPlace}`
                  : "Bullet list"
              }
            >
              List
            </button>
            <button
              type="button"
              className={`kb-btn kb-btn-sm${toolbarState.taskList ? " kb-btn-primary" : ""}`}
              disabled={blockInsertDisabled}
              onClick={() => runInsertCommand("taskList")}
              title={
                blockInsertDisabled
                  ? `Task lists cannot be placed inside ${singleParagraphPlace}`
                  : "Task checklist"
              }
            >
              Tasks
            </button>
            <button
              type="button"
              className="kb-btn kb-btn-sm"
              disabled={blockInsertDisabled}
              onClick={() => runInsertCommand("calloutNote")}
              title={
                blockInsertDisabled
                  ? `Callouts cannot be placed inside ${singleParagraphPlace}`
                  : "Insert callout"
              }
            >
              Callout
            </button>
            <button
              type="button"
              className="kb-btn kb-btn-sm"
              disabled={blockInsertDisabled}
              onClick={() => runInsertCommand("table")}
              title={
                blockInsertDisabled
                  ? `Tables cannot be placed inside ${singleParagraphPlace}`
                  : "Insert table"
              }
            >
              Table
            </button>
            <button
              type="button"
              className="kb-btn kb-btn-sm"
              disabled={blockInsertDisabled}
              onClick={() => runInsertCommand("codeBlock")}
              title={
                blockInsertDisabled
                  ? `Code blocks cannot be placed inside ${singleParagraphPlace}`
                  : "Insert code block"
              }
            >
              Code
            </button>
            <button
              type="button"
              className="kb-btn kb-btn-sm"
              disabled={blockInsertDisabled}
              onClick={() => runInsertCommand("mathBlock")}
              title={
                blockInsertDisabled
                  ? `Math blocks cannot be placed inside ${singleParagraphPlace}`
                  : "Insert LaTeX math block"
              }
            >
              Math
            </button>
            <button
              type="button"
              className="kb-btn kb-btn-sm"
              disabled={blockInsertDisabled}
              onClick={() => runInsertCommand("mermaidBlock")}
              title={
                blockInsertDisabled
                  ? `Diagrams cannot be placed inside ${singleParagraphPlace}`
                  : "Insert Mermaid diagram"
              }
            >
              Diagram
            </button>
            <button
              type="button"
              className="kb-btn kb-btn-sm"
              onClick={() => runInsertCommand("wikilink")}
              title="Insert [[wikilink]]"
            >
              [[]]
            </button>
          </div>
        ) : (
          <span className="kb-brand-sub">Raw Markdown source</span>
        )}

        <button
          type="button"
          className="kb-btn kb-btn-sm"
          onClick={toggleMode}
          data-testid="toggle-raw-markdown"
        >
          {editorMode === "visual" ? "Raw Markdown" : "Visual editor"}
        </button>
      </div>

      {editorMode === "visual" && editor ? (
        <div
          className="kb-ed-table-bar"
          role="toolbar"
          aria-label="Table controls"
          data-table-active={inTable ? "true" : "false"}
        >
          <span className="kb-brand-sub">Table:</span>
          <button
            type="button"
            className="kb-btn kb-btn-sm"
            disabled={!inTable}
            aria-describedby={!inTable ? "kb-table-bar-hint" : undefined}
            onClick={() => editor.chain().focus().addRowAfter().run()}
          >
            + Row
          </button>
          <button
            type="button"
            className="kb-btn kb-btn-sm"
            disabled={!inTable || toolbarState.inTableHeader}
            aria-describedby={!inTable || toolbarState.inTableHeader ? "kb-table-bar-hint" : undefined}
            onClick={() => editor.chain().focus().deleteRow().run()}
          >
            - Row
          </button>
          <button
            type="button"
            className="kb-btn kb-btn-sm"
            disabled={!inTable}
            aria-describedby={!inTable ? "kb-table-bar-hint" : undefined}
            onClick={() => editor.chain().focus().addColumnAfter().run()}
          >
            + Column
          </button>
          <button
            type="button"
            className="kb-btn kb-btn-sm"
            disabled={!inTable}
            aria-describedby={!inTable ? "kb-table-bar-hint" : undefined}
            onClick={() => editor.chain().focus().deleteColumn().run()}
          >
            - Column
          </button>
          <button
            type="button"
            className="kb-btn kb-btn-sm kb-btn-danger"
            disabled={!inTable}
            aria-describedby={!inTable ? "kb-table-bar-hint" : undefined}
            onClick={() => editor.chain().focus().deleteTable().run()}
          >
            Delete table
          </button>
          <span
            id="kb-table-bar-hint"
            className={`kb-ed-table-hint${inTable && !toolbarState.inTableHeader ? " is-idle" : ""}`}
            data-testid="table-bar-hint"
          >
            {!inTable
              ? "Place the cursor in a table"
              : toolbarState.inTableHeader
                ? "Header row cannot be removed"
                : "Place the cursor in a table"}
          </span>
        </div>
      ) : null}

      {fidelityNotice || pasteNotice ? (
        <div className="kb-banner kb-banner-warn" role="status" data-testid="fidelity-notice-banner">
          <span>{fidelityNotice || pasteNotice}</span>
        </div>
      ) : null}

      {codecError ? (
        <div className="kb-banner kb-banner-error" role="alert" data-testid="codec-error-banner">
          <span style={{ flex: "1 1 auto" }}>{codecError}</span>
          {editorMode === "visual" && editor && toolbarState.canUndo ? (
            <button
              type="button"
              className="kb-btn kb-btn-sm"
              data-testid="codec-error-undo-btn"
              onClick={() => {
                clearPendingCheck();
                editor.chain().focus().undo().run();
                runSerializationCheck(editor);
              }}
            >
              Undo last change
            </button>
          ) : null}
        </div>
      ) : null}

      {editorMode === "visual" ? (
        <div className="kb-ed-canvas">
          {bubblePos && editor ? (
            <div
              className="kb-ed-bubble"
              style={{ top: bubblePos.top, left: bubblePos.left }}
              role="toolbar"
              aria-label="Selection formatting"
              data-testid="bubble-menu"
              onMouseDown={e => e.preventDefault()}
            >
              <button
                type="button"
                className={`kb-btn kb-btn-sm${toolbarState.bold ? " kb-btn-primary" : ""}`}
                onClick={() => editor.chain().focus().toggleBold().run()}
              >
                B
              </button>
              <button
                type="button"
                className={`kb-btn kb-btn-sm${toolbarState.italic ? " kb-btn-primary" : ""}`}
                onClick={() => editor.chain().focus().toggleItalic().run()}
              >
                I
              </button>
              <button
                type="button"
                className={`kb-btn kb-btn-sm${toolbarState.strike ? " kb-btn-primary" : ""}`}
                onClick={() => editor.chain().focus().toggleStrike().run()}
              >
                S
              </button>
              <button
                type="button"
                className={`kb-btn kb-btn-sm${toolbarState.code ? " kb-btn-primary" : ""}`}
                onClick={() => editor.chain().focus().toggleCode().run()}
              >
                {"</>"}
              </button>
              <button
                type="button"
                className={`kb-btn kb-btn-sm${toolbarState.link ? " kb-btn-primary" : ""}`}
                onClick={promptSetLink}
              >
                Link
              </button>
            </div>
          ) : null}

          {trigger?.kind === "slash" ? (
            <div
              className="kb-ed-popover"
              style={{
                top: trigger.top,
                left: trigger.left,
                transform: trigger.openAbove ? "translateY(-100%)" : undefined,
              }}
              data-placement={trigger.openAbove ? "above" : "below"}
              role="listbox"
              aria-label="Insert block menu"
              data-testid="slash-menu"
              onMouseDown={e => e.preventDefault()}
            >
              {slashItems.length === 0 ? (
                <div className="kb-brand-sub" style={{ padding: "8px 10px" }}>
                  No matching blocks.
                </div>
              ) : (
                slashItems.map((cmd, idx) => (
                  <button
                    key={cmd.id}
                    type="button"
                    role="option"
                    aria-selected={idx === triggerIndex}
                    className={`kb-ed-popover-item${idx === triggerIndex ? " is-active" : ""}`}
                    onMouseEnter={() => setTriggerIndex(idx)}
                    onClick={() => runInsertCommand(cmd.id, { from: trigger.from, to: trigger.to })}
                  >
                    <span>{cmd.label}</span>
                    <span className="kb-brand-sub">{cmd.hint}</span>
                  </button>
                ))
              )}
            </div>
          ) : null}

          {trigger?.kind === "wikilink" ? (
            <div
              className="kb-ed-popover"
              style={{
                top: trigger.top,
                left: trigger.left,
                transform: trigger.openAbove ? "translateY(-100%)" : undefined,
              }}
              data-placement={trigger.openAbove ? "above" : "below"}
              role="listbox"
              aria-label="Wikilink suggestions"
              data-testid="wikilink-menu"
              onMouseDown={e => e.preventDefault()}
            >
              {wikiSearching && wikiMenuItems.length === 0 ? (
                <div className="kb-brand-sub" style={{ padding: "8px 10px" }}>
                  Searching pages…
                </div>
              ) : wikiMenuItems.length === 0 ? (
                <div className="kb-brand-sub" style={{ padding: "8px 10px" }}>
                  Type a page name to create a [[wikilink]].
                </div>
              ) : (
                wikiMenuItems.map((item, idx) => (
                  <button
                    key={item.id}
                    type="button"
                    role="option"
                    aria-selected={idx === triggerIndex}
                    className={`kb-ed-popover-item${idx === triggerIndex ? " is-active" : ""}`}
                    onMouseEnter={() => setTriggerIndex(idx)}
                    onClick={() =>
                      insertWikilinkTarget(item.target, { from: trigger.from, to: trigger.to })
                    }
                  >
                    <span>{item.label}</span>
                    <span className="kb-brand-sub">{item.hint}</span>
                  </button>
                ))
              )}
            </div>
          ) : null}

          <EditorThemeContext.Provider value={theme}>
            <EditorContent editor={editor} />
          </EditorThemeContext.Provider>

          <div className="kb-brand-sub" style={{ marginTop: 8, fontSize: "0.78rem" }}>
            Tip: Type <code>/</code> to insert blocks, <code>[[page]]</code> to link pages, <code>$x^2$</code> followed by a space for inline math (or <code>/math</code> at the end of a line), <code>Ctrl+B</code>/<code>Ctrl+I</code> for bold and italic, or switch to Raw Markdown anytime. Formatting marks around inline wikilinks, math, or footnotes are kept plain on save.
          </div>
        </div>
      ) : (
        <textarea
          className="kb-textarea"
          aria-label="Page Markdown"
          value={rawText}
          onChange={e => {
            const next = e.target.value;
            setRawText(next);
            lastEmittedRef.current = next;
            onChangeMarkdown?.(next);
            onVisualDirtyChange?.(next !== initialMarkdownRef.current);
          }}
          data-testid="raw-markdown-textarea"
        />
      )}
    </div>
  );
}
