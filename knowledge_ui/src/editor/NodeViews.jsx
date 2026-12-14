import React, { useEffect, useMemo, useState } from "react";
import { NodeViewContent, NodeViewWrapper } from "@tiptap/react";
import DOMPurify from "dompurify";
import katex from "katex";
import { sanitizeHtml } from "../markdown/sanitizer.mjs";
import { renderSingleMermaidDiagram } from "../workspace/renderRuntime.mjs";
import { CALLOUT_OPTIONS, CODE_LANGUAGES } from "./extensions.mjs";

function renderSafeKatex(tex, displayMode) {
  const source = String(tex || "").trim();
  if (!source) return "";
  try {
    const html = katex.renderToString(source, {
      displayMode,
      trust: false,
      throwOnError: false,
      strict: "ignore",
    });
    return sanitizeHtml(html, DOMPurify);
  } catch {
    return "";
  }
}

export function CalloutNodeView({ node, updateAttributes }) {
  const calloutType = String(node.attrs.calloutType || "note").toLowerCase();
  const title = String(node.attrs.title || "");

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
          onChange={e => updateAttributes({ title: e.target.value })}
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

export function createMermaidNodeView(getTheme) {
  return function MermaidBlockNodeView({ node, updateAttributes, deleteNode }) {
    const source = String(node.attrs.source || "");
    const [editing, setEditing] = useState(!source.trim());
    const [svgHtml, setSvgHtml] = useState("");
    const [errorText, setErrorText] = useState("");
    const theme = typeof getTheme === "function" ? getTheme() : "paper";

    useEffect(() => {
      let cancelled = false;
      if (!source.trim()) {
        setSvgHtml("");
        setErrorText("");
        return undefined;
      }
      renderSingleMermaidDiagram(source, { dompurify: DOMPurify, theme })
        .then(res => {
          if (cancelled) return;
          if (res.ok) {
            setSvgHtml(res.svg);
            setErrorText("");
          } else {
            setSvgHtml("");
            setErrorText("");
          }
        })
        .catch(() => {
          if (!cancelled) {
            setSvgHtml("");
            setErrorText("Diagram syntax error — fix the Mermaid source below.");
          }
        });
      return () => {
        cancelled = true;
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
            onChange={e => updateAttributes({ source: e.target.value })}
          />
        ) : null}
      </NodeViewWrapper>
    );
  };
}

export function MathBlockNodeView({ node, updateAttributes, deleteNode }) {
  const tex = String(node.attrs.tex || "");
  const [editing, setEditing] = useState(!tex.trim());
  const html = useMemo(() => renderSafeKatex(tex, true), [tex]);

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
          onChange={e => updateAttributes({ tex: e.target.value })}
        />
      ) : null}
    </NodeViewWrapper>
  );
}

export function MathInlineNodeView({ node, updateAttributes }) {
  const tex = String(node.attrs.tex || "");
  const [editing, setEditing] = useState(!tex.trim());
  const html = useMemo(() => renderSafeKatex(tex, false), [tex]);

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
          onChange={e => updateAttributes({ tex: e.target.value })}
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
  const target = String(node.attrs.target || "");
  const label = node.attrs.label ? String(node.attrs.label) : "";
  const [editing, setEditing] = useState(!target.trim());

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
          onChange={e => updateAttributes({ target: e.target.value })}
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
          onChange={e => updateAttributes({ label: e.target.value || null })}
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
  const raw = String(node.attrs.raw || "");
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
        onChange={e => updateAttributes({ raw: e.target.value })}
      />
    </NodeViewWrapper>
  );
}
