import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { EditorContent, ReactNodeViewRenderer, useEditor } from "@tiptap/react";
import { common, createLowlight } from "lowlight";
import {
  CodecSerializationError,
  checkVisualEditorFidelity,
  serializeDocChecked,
} from "../markdown/codec.mjs";
import { isSafeLinkHref } from "../markdown/urls.mjs";
import {
  createKnowledgeExtensions,
  detectTriggerContext,
  filterSlashCommands,
} from "./extensions.mjs";
import {
  CalloutNodeView,
  CodeBlockNodeView,
  FootnoteDefinitionNodeView,
  FootnoteRefNodeView,
  MathBlockNodeView,
  MathInlineNodeView,
  RawMarkdownBlockNodeView,
  WikilinkNodeView,
  createMermaidNodeView,
} from "./NodeViews.jsx";

const editorLowlight = createLowlight(common);

export function QuietMarkdownEditor({
  markdown,
  space = "team",
  theme = "paper",
  apiClient,
  onChangeMarkdown,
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

  // Trigger menus (`/` slash command and `[[` wikilink autocomplete)
  const [trigger, setTrigger] = useState(null); // { kind, query, from, to, top, left }
  const [triggerIndex, setTriggerIndex] = useState(0);
  const [wikiResults, setWikiResults] = useState([]);
  const [wikiSearching, setWikiSearching] = useState(false);

  // Floating selection BubbleMenu
  const [bubblePos, setBubblePos] = useState(null); // { top, left } | null

  const wrapperRef = useRef(null);
  const themeRef = useRef(theme);
  themeRef.current = theme;

  const sourceMapRef = useRef(initialFidelity.sourceMap);
  const lastEmittedRef = useRef(markdown || "");

  const MermaidViewComponent = useMemo(
    () => createMermaidNodeView(() => themeRef.current),
    [],
  );

  const extensions = useMemo(
    () =>
      createKnowledgeExtensions({
        lowlight: editorLowlight,
        nodeViews: {
          callout: ReactNodeViewRenderer(CalloutNodeView),
          codeBlock: ReactNodeViewRenderer(CodeBlockNodeView),
          mermaidBlock: ReactNodeViewRenderer(MermaidViewComponent),
          mathBlock: ReactNodeViewRenderer(MathBlockNodeView),
          mathInline: ReactNodeViewRenderer(MathInlineNodeView),
          wikilink: ReactNodeViewRenderer(WikilinkNodeView),
          footnoteRef: ReactNodeViewRenderer(FootnoteRefNodeView),
          footnoteDefinition: ReactNodeViewRenderer(FootnoteDefinitionNodeView),
          rawMarkdownBlock: ReactNodeViewRenderer(RawMarkdownBlockNodeView),
        },
      }),
    [MermaidViewComponent],
  );

  const computeRelativeCoords = useCallback((view, pos) => {
    const wrap = wrapperRef.current;
    if (!wrap) return { top: 48, left: 16 };
    try {
      const coords = view.coordsAtPos(pos);
      const rect = wrap.getBoundingClientRect();
      return {
        top: Math.max(8, coords.bottom - rect.top + 6),
        left: Math.max(8, Math.min(rect.width - 260, coords.left - rect.left)),
      };
    } catch {
      return { top: 48, left: 16 };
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
        const textBefore = $from.parent.textBetween(0, $from.parentOffset, undefined, "\ufffc");
        const detected = detectTriggerContext(textBefore);
        if (detected) {
          const from = selection.from - detected.matchLength;
          const pos = computeRelativeCoords(view, selection.from);
          setTrigger(prev => {
            if (prev && prev.kind === detected.kind && prev.query === detected.query && prev.from === from) {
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
    content: initialFidelity.doc,
    editorProps: {
      attributes: {
        class: "kb-tiptap-content",
        "data-testid": "tiptap-editor-content",
        "aria-label": "Visual Markdown editor",
      },
    },
    onUpdate({ editor: ed }) {
      syncOverlays(ed);
      try {
        const res = serializeDocChecked(ed.getJSON(), sourceMapRef.current);
        if (!res.ok) {
          setCodecError(res.error || "Could not serialize the document to Markdown.");
          return;
        }
        setCodecError("");
        lastEmittedRef.current = res.markdown;
        setRawText(res.markdown);
        onChangeMarkdown?.(res.markdown);
      } catch (err) {
        if (err instanceof CodecSerializationError) {
          setCodecError(err.message);
        } else {
          setCodecError(String(err?.message || "Could not serialize the document to Markdown."));
        }
      }
    },
    onSelectionUpdate({ editor: ed }) {
      syncOverlays(ed);
    },
  });

  // Expose flushRef so PageEditorShell's Save always gets the latest validated Markdown.
  useEffect(() => {
    if (!flushRef) return undefined;
    flushRef.current = () => {
      if (editorMode === "raw") {
        return { ok: true, markdown: rawText };
      }
      if (!editor) {
        return { ok: true, markdown: lastEmittedRef.current };
      }
      try {
        const res = serializeDocChecked(editor.getJSON(), sourceMapRef.current);
        if (!res.ok) {
          const message = res.error || "Could not convert this document to Markdown.";
          setCodecError(message);
          return { ok: false, error: message };
        }
        setCodecError("");
        lastEmittedRef.current = res.markdown;
        setRawText(res.markdown);
        onChangeMarkdown?.(res.markdown);
        return { ok: true, markdown: res.markdown };
      } catch (err) {
        const message = String(err?.message || "Could not convert this document to Markdown.");
        setCodecError(message);
        return { ok: false, error: message };
      }
    };
    return () => {
      flushRef.current = null;
    };
  }, [flushRef, editorMode, rawText, editor, onChangeMarkdown]);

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
    () => (trigger?.kind === "slash" ? filterSlashCommands(trigger.query) : []),
    [trigger],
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
      let chain = editor.chain().focus();
      if (rangeToDelete) {
        chain = chain.deleteRange(rangeToDelete);
      }
      switch (cmdId) {
        case "h1":
          chain.toggleHeading({ level: 1 }).run();
          break;
        case "h2":
          chain.toggleHeading({ level: 2 }).run();
          break;
        case "h3":
          chain.toggleHeading({ level: 3 }).run();
          break;
        case "bulletList":
          chain.toggleBulletList().run();
          break;
        case "orderedList":
          chain.toggleOrderedList().run();
          break;
        case "taskList":
          chain.toggleTaskList().run();
          break;
        case "blockquote":
          chain.toggleBlockquote().run();
          break;
        case "calloutNote":
          chain
            .insertContent({
              type: "callout",
              attrs: { calloutType: "note", title: "" },
              content: [{ type: "paragraph" }],
            })
            .run();
          break;
        case "calloutWarning":
          chain
            .insertContent({
              type: "callout",
              attrs: { calloutType: "warning", title: "" },
              content: [{ type: "paragraph" }],
            })
            .run();
          break;
        case "table":
          chain.insertTable({ rows: 3, cols: 3, withHeaderRow: true }).run();
          break;
        case "codeBlock":
          chain.toggleCodeBlock().run();
          break;
        case "mathBlock":
          chain
            .insertContent({
              type: "mathBlock",
              attrs: { tex: "E = mc^2", singleLine: false },
            })
            .run();
          break;
        case "mathInline":
          chain
            .insertContent({
              type: "mathInline",
              attrs: { tex: "x^2" },
            })
            .run();
          break;
        case "mermaidBlock":
          chain
            .insertContent({
              type: "mermaidBlock",
              attrs: { source: "graph TD\n  A[Start] --> B[End]" },
            })
            .run();
          break;
        case "wikilink":
          chain
            .insertContent({
              type: "wikilink",
              attrs: { target: "home", label: null, pipeEscaped: false },
            })
            .run();
          break;
        case "horizontalRule":
          chain.setHorizontalRule().run();
          break;
        default:
          break;
      }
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
    if (editorMode === "visual") {
      if (!editor) {
        setEditorMode("raw");
        return;
      }
      try {
        const res = serializeDocChecked(editor.getJSON(), sourceMapRef.current);
        if (!res.ok) {
          setCodecError(res.error || "Could not serialize the visual editor to Markdown.");
          return;
        }
        setCodecError("");
        lastEmittedRef.current = res.markdown;
        setRawText(res.markdown);
        onChangeMarkdown?.(res.markdown);
        setTrigger(null);
        setBubblePos(null);
        setEditorMode("raw");
      } catch (err) {
        setCodecError(String(err?.message || "Could not serialize the visual editor to Markdown."));
      }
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

  const inTable = Boolean(editor?.isActive("table"));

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
              className={`kb-btn kb-btn-sm${editor.isActive("heading", { level: 1 }) ? " kb-btn-primary" : ""}`}
              onClick={() => runInsertCommand("h1")}
              title="Heading 1"
            >
              H1
            </button>
            <button
              type="button"
              className={`kb-btn kb-btn-sm${editor.isActive("heading", { level: 2 }) ? " kb-btn-primary" : ""}`}
              onClick={() => runInsertCommand("h2")}
              title="Heading 2"
            >
              H2
            </button>
            <button
              type="button"
              className={`kb-btn kb-btn-sm${editor.isActive("heading", { level: 3 }) ? " kb-btn-primary" : ""}`}
              onClick={() => runInsertCommand("h3")}
              title="Heading 3"
            >
              H3
            </button>
            <button
              type="button"
              className={`kb-btn kb-btn-sm${editor.isActive("bold") ? " kb-btn-primary" : ""}`}
              onClick={() => editor.chain().focus().toggleBold().run()}
              title="Bold"
            >
              <strong>B</strong>
            </button>
            <button
              type="button"
              className={`kb-btn kb-btn-sm${editor.isActive("italic") ? " kb-btn-primary" : ""}`}
              onClick={() => editor.chain().focus().toggleItalic().run()}
              title="Italic"
            >
              <em>I</em>
            </button>
            <button
              type="button"
              className={`kb-btn kb-btn-sm${editor.isActive("strike") ? " kb-btn-primary" : ""}`}
              onClick={() => editor.chain().focus().toggleStrike().run()}
              title="Strikethrough"
            >
              <s>S</s>
            </button>
            <button
              type="button"
              className={`kb-btn kb-btn-sm${editor.isActive("code") ? " kb-btn-primary" : ""}`}
              onClick={() => editor.chain().focus().toggleCode().run()}
              title="Inline code"
            >
              {"</>"}
            </button>
            <button
              type="button"
              className={`kb-btn kb-btn-sm${editor.isActive("link") ? " kb-btn-primary" : ""}`}
              onClick={promptSetLink}
              title="Insert or edit link"
            >
              Link
            </button>
            <button
              type="button"
              className={`kb-btn kb-btn-sm${editor.isActive("bulletList") ? " kb-btn-primary" : ""}`}
              onClick={() => runInsertCommand("bulletList")}
              title="Bullet list"
            >
              List
            </button>
            <button
              type="button"
              className={`kb-btn kb-btn-sm${editor.isActive("taskList") ? " kb-btn-primary" : ""}`}
              onClick={() => runInsertCommand("taskList")}
              title="Task checklist"
            >
              Tasks
            </button>
            <button
              type="button"
              className="kb-btn kb-btn-sm"
              onClick={() => runInsertCommand("calloutNote")}
              title="Insert callout"
            >
              Callout
            </button>
            <button
              type="button"
              className="kb-btn kb-btn-sm"
              onClick={() => runInsertCommand("table")}
              title="Insert table"
            >
              Table
            </button>
            <button
              type="button"
              className="kb-btn kb-btn-sm"
              onClick={() => runInsertCommand("codeBlock")}
              title="Insert code block"
            >
              Code
            </button>
            <button
              type="button"
              className="kb-btn kb-btn-sm"
              onClick={() => runInsertCommand("mathBlock")}
              title="Insert LaTeX math block"
            >
              Math
            </button>
            <button
              type="button"
              className="kb-btn kb-btn-sm"
              onClick={() => runInsertCommand("mermaidBlock")}
              title="Insert Mermaid diagram"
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

      {editorMode === "visual" && inTable && editor ? (
        <div className="kb-ed-table-bar" role="toolbar" aria-label="Table controls">
          <span className="kb-brand-sub">Table:</span>
          <button
            type="button"
            className="kb-btn kb-btn-sm"
            onClick={() => editor.chain().focus().addRowAfter().run()}
          >
            + Row
          </button>
          <button
            type="button"
            className="kb-btn kb-btn-sm"
            onClick={() => editor.chain().focus().deleteRow().run()}
          >
            - Row
          </button>
          <button
            type="button"
            className="kb-btn kb-btn-sm"
            onClick={() => editor.chain().focus().addColumnAfter().run()}
          >
            + Column
          </button>
          <button
            type="button"
            className="kb-btn kb-btn-sm"
            onClick={() => editor.chain().focus().deleteColumn().run()}
          >
            - Column
          </button>
          <button
            type="button"
            className="kb-btn kb-btn-sm kb-btn-danger"
            onClick={() => editor.chain().focus().deleteTable().run()}
          >
            Delete table
          </button>
        </div>
      ) : null}

      {fidelityNotice ? (
        <div className="kb-banner kb-banner-warn" role="status" data-testid="fidelity-notice-banner">
          <span>{fidelityNotice}</span>
        </div>
      ) : null}

      {codecError ? (
        <div className="kb-banner kb-banner-error" role="alert" data-testid="codec-error-banner">
          <span>{codecError}</span>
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
                className={`kb-btn kb-btn-sm${editor.isActive("bold") ? " kb-btn-primary" : ""}`}
                onClick={() => editor.chain().focus().toggleBold().run()}
              >
                B
              </button>
              <button
                type="button"
                className={`kb-btn kb-btn-sm${editor.isActive("italic") ? " kb-btn-primary" : ""}`}
                onClick={() => editor.chain().focus().toggleItalic().run()}
              >
                I
              </button>
              <button
                type="button"
                className={`kb-btn kb-btn-sm${editor.isActive("strike") ? " kb-btn-primary" : ""}`}
                onClick={() => editor.chain().focus().toggleStrike().run()}
              >
                S
              </button>
              <button
                type="button"
                className={`kb-btn kb-btn-sm${editor.isActive("code") ? " kb-btn-primary" : ""}`}
                onClick={() => editor.chain().focus().toggleCode().run()}
              >
                {"</>"}
              </button>
              <button
                type="button"
                className={`kb-btn kb-btn-sm${editor.isActive("link") ? " kb-btn-primary" : ""}`}
                onClick={promptSetLink}
              >
                Link
              </button>
            </div>
          ) : null}

          {trigger?.kind === "slash" ? (
            <div
              className="kb-ed-popover"
              style={{ top: trigger.top, left: trigger.left }}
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
              style={{ top: trigger.top, left: trigger.left }}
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

          <EditorContent editor={editor} />

          <div className="kb-brand-sub" style={{ marginTop: 8, fontSize: "0.78rem" }}>
            Tip: Type <code>/</code> to insert blocks, <code>[[</code> to link pages, or switch to Raw Markdown anytime. Formatting marks around inline wikilinks, math, or footnotes are kept plain on save.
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
          }}
          data-testid="raw-markdown-textarea"
        />
      )}
    </div>
  );
}
