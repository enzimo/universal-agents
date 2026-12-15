import React, {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { NodeViewContent, NodeViewWrapper } from "@tiptap/react";
import DOMPurify from "dompurify";
import { renderMathToHtml } from "../markdown/sanitizer.mjs";
import { renderSingleMermaidDiagram } from "../workspace/renderRuntime.mjs";
import { CALLOUT_OPTIONS, CODE_LANGUAGES } from "./extensions.mjs";

export const EditorThemeContext = createContext("paper");

/**
 * Renders LaTeX math for the editor's live previews using the same KaTeX
 * helper (`trust: false`, escaped input) as the reader so layout classes and
 * inline styles stay intact (C80).
 */
export function renderEditorMath(tex, displayMode) {
  const source = String(tex || "").trim();
  if (!source) return "";
  try {
    return renderMathToHtml(source, { displayMode });
  } catch {
    return "";
  }
}

/**
 * Keeps local input/textarea text state synchronized with a ProseMirror node
 * attribute without resetting the browser caret on async attribute echoes (C79).
 * External updates (such as Undo/Redo or setContent) still propagate cleanly.
 */
function useNodeAttrField(attrValue, commit) {
  const [localValue, setLocalValue] = useState(attrValue);
  const pendingRef = useRef([]);
  const lastAttrRef = useRef(attrValue);

  useEffect(() => {
    if (attrValue === lastAttrRef.current) return;
    lastAttrRef.current = attrValue;
    const idx = pendingRef.current.indexOf(attrValue);
    if (idx !== -1) {
      pendingRef.current.splice(0, idx + 1);
      return;
    }
    pendingRef.current = [];
    setLocalValue(attrValue);
  }, [attrValue]);

  const onChange = useCallback(
    nextValue => {
      pendingRef.current.push(nextValue);
      if (pendingRef.current.length > 64) {
        pendingRef.current.shift();
      }
      setLocalValue(nextValue);
      commit(nextValue);
    },
    [commit],
  );

  return [localValue, onChange];
}

export function CalloutNodeView({ node, updateAttributes }) {
  const calloutType = String(node.attrs.calloutType || "note").toLowerCase();
  const attrTitle = String(node.attrs.title || "");
  const commitTitle = useCallback(next => updateAttributes({ title: next }), [updateAttributes]);
  const [title, onTitleChange] = useNodeAttrField(attrTitle, commitTitle);

  return (
    <NodeViewWrapper
      className="kb-ed-callout"
      data-callout={calloutType}
      data-testid="editor-callout"
    >
      <div className="kb-ed-block-bar" contentEditable={false}>
        <select
          className="kb-select kb-ed-mini-select"
          aria-label="Callout type"
          value={calloutType}
          onChange={e => updateAttributes({ calloutType: e.target.value })}
        >
          {CALLOUT_OPTIONS.map(opt => (
            <option key={opt.value} value={opt.value}>
              {opt.label}
            </option>
          ))}
        </select>
        <input
          type="text"
          className="kb-input kb-ed-mini-input"
          aria-label="Optional callout heading"
          placeholder="Optional callout title…"
          value={title}
          onChange={e => onTitleChange(e.target.value)}
        />
      </div>
      <NodeViewContent className="kb-ed-callout-content" />
    </NodeViewWrapper>
  );
}

export function CodeBlockNodeView({ node, updateAttributes, editor, getPos }) {
  const currentLang = String(node.attrs.language || "");
  const isCustomLang =
    currentLang && !CODE_LANGUAGES.some(opt => opt.value === currentLang.toLowerCase());

  function convertToMermaid() {
    if (typeof getPos !== "function") return;
    const pos = getPos();
    if (typeof pos !== "number") return;
    const text = node.textContent || "graph TD\n  A[Start] --> B[End]";
    editor
      .chain()
      .focus()
      .deleteRange({ from: pos, to: pos + node.nodeSize })
      .insertContentAt(pos, { type: "mermaidBlock", attrs: { source: text } })
      .run();
  }

  return (
    <NodeViewWrapper className="kb-ed-codeblock" data-testid="editor-code-block">
      <div className="kb-ed-block-bar" contentEditable={false}>
        <select
          className="kb-select kb-ed-mini-select"
          aria-label="Code language"
          value={currentLang}
          onChange={e => {
            const next = e.target.value;
            if (next.toLowerCase() === "mermaid") {
              convertToMermaid();
              return;
            }
            updateAttributes({ language: next || null });
          }}
        >
          {CODE_LANGUAGES.map(opt => (
            <option key={opt.value || "plain"} value={opt.value}>
              {opt.label}
            </option>
          ))}
          {isCustomLang ? <option value={currentLang}>{currentLang}</option> : null}
        </select>
        <button
          type="button"
          className="kb-btn kb-btn-sm"
          onClick={convertToMermaid}
          title="Convert this code block into a Mermaid diagram block"
        >
          Diagram block
        </button>
      </div>
      <pre>
        <NodeViewContent as="code" />
      </pre>
    </NodeViewWrapper>
  );
}

export function MermaidBlockNodeView({ node, updateAttributes, deleteNode }) {
  const attrSource = String(node.attrs.source || "");
  const commitSource = useCallback(next => updateAttributes({ source: next }), [updateAttributes]);
  const [source, onSourceChange] = useNodeAttrField(attrSource, commitSource);
  const [editing, setEditing] = useState(!attrSource.trim());
  const [svgHtml, setSvgHtml] = useState("");
  const [errorText, setErrorText] = useState("");
  const theme = useContext(EditorThemeContext) || "paper";
  const hasRenderedRef = useRef(false);
  const prevThemeRef = useRef(theme);

  useEffect(() => {
    let cancelled = false;
    const immediate = !hasRenderedRef.current || prevThemeRef.current !== theme;
    prevThemeRef.current = theme;

    if (!source.trim()) {
      hasRenderedRef.current = true;
      setSvgHtml("");
      setErrorText("");
      return undefined;
    }

    const runRender = () => {
      hasRenderedRef.current = true;
      renderSingleMermaidDiagram(source, { dompurify: DOMPurify, theme })
        .then(res => {
          if (cancelled) return;
          if (res.ok) {
            setSvgHtml(res.svg);
            setErrorText("");
          } else {
            setSvgHtml("");
            setErrorText(res.error || "");
          }
        })
        .catch(() => {
          if (!cancelled) {
            setSvgHtml("");
            setErrorText("Diagram syntax error — fix the Mermaid source below.");
          }
        });
    };

    if (immediate) {
      runRender();
      return () => {
        cancelled = true;
      };
    }

    const timer = setTimeout(runRender, 250);
    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
  }, [source, theme]);

  return (
    <NodeViewWrapper
      className="kb-ed-atom-card"
      contentEditable={false}
      data-testid="editor-mermaid-block"
    >
      <div className="kb-ed-block-bar">
        <span className="kb-brand-sub" style={{ fontWeight: 600 }}>
          Mermaid diagram
        </span>
        <div style={{ display: "flex", gap: 6 }}>
          <button
            type="button"
            className="kb-btn kb-btn-sm"
            onClick={() => setEditing(e => !e)}
          >
            {editing ? "Hide source" : "Edit source"}
          </button>
          <button type="button" className="kb-btn kb-btn-sm" onClick={deleteNode}>
            Remove
          </button>
        </div>
      </div>
      <div className="kb-ed-mermaid-preview">
        {errorText ? (
          <div className="kb-mermaid-error">{errorText}</div>
        ) : svgHtml ? (
          <div dangerouslySetInnerHTML={{ __html: svgHtml }} />
        ) : (
          <span className="kb-brand-sub">Empty diagram — add Mermaid source below.</span>
        )}
      </div>
      {editing ? (
        <textarea
          className="kb-textarea kb-ed-source-area"
          aria-label="Mermaid diagram source"
          rows={4}
          value={source}
          placeholder={"graph TD\n  A[Draft] --> B[Published]"}
          onChange={e => onSourceChange(e.target.value)}
        />
      ) : null}
    </NodeViewWrapper>
  );
}

export function MathBlockNodeView({ node, updateAttributes, deleteNode }) {
  const attrTex = String(node.attrs.tex || "");
  const commitTex = useCallback(next => updateAttributes({ tex: next }), [updateAttributes]);
  const [tex, onTexChange] = useNodeAttrField(attrTex, commitTex);
  const [editing, setEditing] = useState(!attrTex.trim());
  const html = useMemo(() => renderEditorMath(tex, true), [tex]);

  return (
    <NodeViewWrapper
      className="kb-ed-atom-card"
      contentEditable={false}
      data-testid="editor-math-block"
    >
      <div className="kb-ed-block-bar">
        <span className="kb-brand-sub" style={{ fontWeight: 600 }}>
          LaTeX math block
        </span>
        <div style={{ display: "flex", gap: 6 }}>
          <button
            type="button"
            className="kb-btn kb-btn-sm"
            onClick={() => setEditing(e => !e)}
          >
            {editing ? "Done" : "Edit LaTeX"}
          </button>
          <button type="button" className="kb-btn kb-btn-sm" onClick={deleteNode}>
            Remove
          </button>
        </div>
      </div>
      <div className="kb-ed-math-preview">
        {html ? (
          <div dangerouslySetInnerHTML={{ __html: html }} />
        ) : (
          <span className="kb-brand-sub">Enter a LaTeX expression below (e.g. E = mc^2).</span>
        )}
      </div>
      {editing ? (
        <textarea
          className="kb-textarea kb-ed-source-area"
          aria-label="Block LaTeX source"
          rows={3}
          value={tex}
          placeholder="\\sum_{i=1}^{n} x_i"
          onChange={e => onTexChange(e.target.value)}
        />
      ) : null}
    </NodeViewWrapper>
  );
}

export function MathInlineNodeView({ node, updateAttributes }) {
  const attrTex = String(node.attrs.tex || "");
  const commitTex = useCallback(next => updateAttributes({ tex: next }), [updateAttributes]);
  const [tex, onTexChange] = useNodeAttrField(attrTex, commitTex);
  const [editing, setEditing] = useState(!attrTex.trim());
  const html = useMemo(() => renderEditorMath(tex, false), [tex]);

  if (editing) {
    return (
      <NodeViewWrapper as="span" className="kb-ed-inline-edit" contentEditable={false}>
        <input
          type="text"
          className="kb-input kb-ed-inline-input"
          aria-label="Inline LaTeX formula"
          autoFocus
          value={tex}
          placeholder="x^2"
          onChange={e => onTexChange(e.target.value)}
          onBlur={() => setEditing(false)}
          onKeyDown={e => {
            if (e.key === "Enter" || e.key === "Escape") {
              e.preventDefault();
              setEditing(false);
            }
          }}
        />
      </NodeViewWrapper>
    );
  }

  return (
    <NodeViewWrapper
      as="span"
      className="kb-ed-inline-pill"
      contentEditable={false}
      onClick={() => setEditing(true)}
      title="Click to edit inline math"
      data-testid="editor-math-inline"
    >
      {html ? (
        <span dangerouslySetInnerHTML={{ __html: html }} />
      ) : (
        <span>${tex || "math"}$</span>
      )}
    </NodeViewWrapper>
  );
}

export function WikilinkNodeView({ node, updateAttributes }) {
  const attrTarget = String(node.attrs.target || "");
  const attrLabel = node.attrs.label ? String(node.attrs.label) : "";
  const commitTarget = useCallback(next => updateAttributes({ target: next }), [updateAttributes]);
  const commitLabel = useCallback(
    next => updateAttributes({ label: next || null }),
    [updateAttributes],
  );
  const [target, onTargetChange] = useNodeAttrField(attrTarget, commitTarget);
  const [label, onLabelChange] = useNodeAttrField(attrLabel, commitLabel);
  const [editing, setEditing] = useState(!attrTarget.trim());

  if (editing) {
    return (
      <NodeViewWrapper as="span" className="kb-ed-inline-edit" contentEditable={false}>
        <input
          type="text"
          className="kb-input kb-ed-inline-input"
          aria-label="Wikilink target page"
          autoFocus
          value={target}
          placeholder="page-slug"
          onChange={e => onTargetChange(e.target.value)}
          onKeyDown={e => {
            if (e.key === "Enter" || e.key === "Escape") {
              e.preventDefault();
              setEditing(false);
            }
          }}
        />
        <input
          type="text"
          className="kb-input kb-ed-inline-input"
          aria-label="Optional display label"
          value={label}
          placeholder="label (optional)"
          onChange={e => onLabelChange(e.target.value)}
          onBlur={() => setEditing(false)}
          onKeyDown={e => {
            if (e.key === "Enter" || e.key === "Escape") {
              e.preventDefault();
              setEditing(false);
            }
          }}
        />
      </NodeViewWrapper>
    );
  }

  return (
    <NodeViewWrapper
      as="span"
      className="kb-ed-wikilink-pill"
      contentEditable={false}
      onClick={() => setEditing(true)}
      title={`Wikilink to [[${target}]] — click to edit`}
      data-testid="editor-wikilink"
    >
      [[{label ? `${target}|${label}` : target || "page"}]]
    </NodeViewWrapper>
  );
}

export function FootnoteRefNodeView({ node, updateAttributes }) {
  const id = String(node.attrs.id || "1");
  return (
    <NodeViewWrapper
      as="sup"
      className="kb-ed-inline-pill"
      contentEditable={false}
      onClick={() => {
        const next = window.prompt("Footnote identifier:", id);
        if (next !== null && next.trim()) {
          updateAttributes({ id: next.trim() });
        }
      }}
      title="Click to edit footnote ID"
    >
      [^{id}]
    </NodeViewWrapper>
  );
}

export function FootnoteDefinitionNodeView({ node }) {
  const id = String(node.attrs.id || "1");
  return (
    <NodeViewWrapper className="kb-ed-footnote-def">
      <div className="kb-brand-sub" contentEditable={false} style={{ marginBottom: 4 }}>
        Footnote [^{id}]
      </div>
      <NodeViewContent />
    </NodeViewWrapper>
  );
}

export function RawMarkdownBlockNodeView({ node, updateAttributes, deleteNode }) {
  const attrRaw = String(node.attrs.raw || "");
  const commitRaw = useCallback(next => updateAttributes({ raw: next }), [updateAttributes]);
  const [raw, onRawChange] = useNodeAttrField(attrRaw, commitRaw);
  return (
    <NodeViewWrapper
      className="kb-ed-atom-card"
      contentEditable={false}
      data-testid="editor-raw-block"
    >
      <div className="kb-ed-block-bar">
        <span className="kb-brand-sub">
          Preserved Markdown block (kept verbatim for syntax fidelity)
        </span>
        <button type="button" className="kb-btn kb-btn-sm" onClick={deleteNode}>
          Remove
        </button>
      </div>
      <textarea
        className="kb-textarea kb-ed-source-area"
        aria-label="Preserved raw Markdown block"
        rows={Math.min(10, Math.max(2, raw.split("\n").length))}
        value={raw}
        onChange={e => onRawChange(e.target.value)}
      />
    </NodeViewWrapper>
  );
}
