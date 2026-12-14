/**
 * Local-only DOM enhancement runtime for the editorial article reader:
 * - Syntax highlighting via `lowlight` on `<pre><code data-code-lang="...">` (DOM-constructed, no innerHTML)
 * - Strict Mermaid diagram rendering on `<div data-mermaid-source="<index>">` using `reader.mjs`'s
 *   pre-cleaned `mermaidBlocks` list, `MERMAID_CONFIG`, and `sanitizeSvg`
 * - Footnote reference click navigation prioritized ahead of heading-slug scroll (C66.5)
 */

import { common, createLowlight } from "lowlight";
import {
  MERMAID_CONFIG,
  prepareMermaidSource,
  sanitizeSvg,
} from "../markdown/sanitizer.mjs";

const lowlight = createLowlight(common);
let mermaidInitialized = false;
let mermaidCounter = 0;

function appendHastNode(parent, node, doc) {
  if (!node) return;
  if (node.type === "text") {
    parent.appendChild(doc.createTextNode(String(node.value ?? "")));
    return;
  }
  if (node.type === "element") {
    const el = doc.createElement("span");
    const classes = node.properties?.className;
    if (Array.isArray(classes) && classes.length > 0) {
      const safeClasses = classes
        .map(c => String(c))
        .filter(c => /^[a-zA-Z0-9_-]+$/.test(c));
      if (safeClasses.length > 0) {
        el.className = safeClasses.join(" ");
      }
    }
    if (Array.isArray(node.children)) {
      for (const child of node.children) {
        appendHastNode(el, child, doc);
      }
    }
    parent.appendChild(el);
    return;
  }
  if (node.type === "root" && Array.isArray(node.children)) {
    for (const child of node.children) {
      appendHastNode(parent, child, doc);
    }
  }
}

/**
 * Syntax-highlights every fenced code block (`pre > code[data-code-lang]`)
 * inside `container` using `lowlight`'s local common grammar set.
 */
export function highlightCodeBlocks(container, doc = container?.ownerDocument) {
  if (!container || !doc) return 0;
  let highlightedCount = 0;
  const blocks = container.querySelectorAll("pre > code");
  for (const codeEl of blocks) {
    let rawLang = String(codeEl.getAttribute("data-code-lang") || "").trim().toLowerCase();
    if (!rawLang) {
      const langClass = Array.from(codeEl.classList || []).find(cls => cls.startsWith("language-"));
      if (langClass) rawLang = langClass.slice("language-".length).trim().toLowerCase();
    }
    if (!rawLang || rawLang === "mermaid" || rawLang === "text" || rawLang === "plain") continue;
    if (!lowlight.registered(rawLang)) continue;
    const source = codeEl.textContent || "";
    if (!source || source.length > 100000) continue;
    try {
      const tree = lowlight.highlight(rawLang, source);
      const frag = doc.createDocumentFragment();
      appendHastNode(frag, tree, doc);
      codeEl.textContent = "";
      codeEl.appendChild(frag);
      codeEl.setAttribute("data-highlighted", "true");
      highlightedCount += 1;
    } catch {
      // Leave plain code text intact if highlighting fails.
    }
  }
  return highlightedCount;
}

/**
 * Adds keyboard accessibility attributes (`role="link"`, `tabIndex=0`) to
 * wikilink spans emitted by `reader.mjs`.
 */
export function enhanceWikilinkSpans(container) {
  if (!container) return 0;
  const spans = container.querySelectorAll("span[data-wikilink-slug]");
  for (const span of spans) {
    span.setAttribute("role", "link");
    span.setAttribute("tabindex", "0");
    if (span.getAttribute("data-wikilink-exists") === "false") {
      span.setAttribute("title", "Page does not exist yet — click to create");
    }
  }
  return spans.length;
}

/**
 * Renders every `div[data-mermaid-source]` inside `container` using `mermaidBlocks`
 * returned by `renderMarkdownToSafeHtml` through Mermaid (`securityLevel: "strict"`)
 * and `sanitizeSvg`.
 */
export async function renderMermaidBlocks(
  container,
  mermaidBlocks = [],
  { mermaidLib, dompurify, signal } = {},
) {
  if (!container) return 0;
  const nodes = Array.from(container.querySelectorAll("div[data-mermaid-source]"));
  if (nodes.length === 0) return 0;

  let mermaid = mermaidLib;
  if (!mermaid) {
    const mod = await import("mermaid");
    mermaid = mod.default || mod;
  }
  if (signal?.aborted) return 0;

  if (!mermaidInitialized && typeof mermaid.initialize === "function") {
    mermaid.initialize({ ...MERMAID_CONFIG });
    mermaidInitialized = true;
  }

  let rendered = 0;
  for (const node of nodes) {
    if (signal?.aborted) break;
    const idxAttr = node.getAttribute("data-mermaid-source");
    const entry = Array.isArray(mermaidBlocks) ? mermaidBlocks[Number(idxAttr)] : null;
    const cleaned = entry
      ? String(entry.renderSource ?? prepareMermaidSource(entry.source || ""))
      : prepareMermaidSource(idxAttr || "");
    const doc = node.ownerDocument;
    if (!cleaned) {
      node.textContent = "Empty diagram.";
      node.setAttribute("data-mermaid-state", "empty");
      continue;
    }
    try {
      mermaidCounter += 1;
      const renderId = `ua-kb-mmd-${mermaidCounter}`;
      const result = await mermaid.render(renderId, cleaned);
      if (signal?.aborted) break;
      const svgText = typeof result === "string" ? result : String(result?.svg || "");
      const safeSvg = sanitizeSvg(svgText, dompurify);
      node.innerHTML = safeSvg;
      node.setAttribute("data-mermaid-state", "rendered");
      rendered += 1;
    } catch {
      if (signal?.aborted) break;
      node.textContent = "";
      const errNote = doc.createElement("div");
      errNote.className = "kb-mermaid-error";
      errNote.textContent = "Diagram could not be rendered. Showing source:";
      const pre = doc.createElement("pre");
      const code = doc.createElement("code");
      code.textContent = cleaned;
      pre.appendChild(code);
      node.appendChild(errNote);
      node.appendChild(pre);
      node.setAttribute("data-mermaid-state", "error");
    }
  }
  return rendered;
}

/**
 * Resolves an in-page link click (`#...`) inside the article reader.
 *
 * Footnote references (`sup[data-footnote-ref] a`) are handled FIRST by matching
 * `li[data-footnote-def="<id>"]` so a heading like "fn src" (`data-heading-slug="fn-src"`)
 * can never hijack footnote `[^src]` (C66.5).
 */
export function resolveArticleHashTarget(container, anchor) {
  if (!container || !anchor) return null;
  const footnoteSup =
    typeof anchor.closest === "function" ? anchor.closest("sup[data-footnote-ref]") : null;
  if (footnoteSup) {
    const fnId = footnoteSup.getAttribute("data-footnote-ref") || "";
    if (fnId) {
      const defs = container.querySelectorAll("li[data-footnote-def]");
      for (const def of defs) {
        if (def.getAttribute("data-footnote-def") === fnId) {
          return { kind: "footnote", id: fnId, element: def };
        }
      }
    }
    return null;
  }

  const href = String(anchor.getAttribute("href") || "");
  if (!href.startsWith("#") || href.length <= 1) return null;
  let slug;
  try {
    slug = decodeURIComponent(href.slice(1));
  } catch {
    slug = href.slice(1);
  }
  const headings = container.querySelectorAll("[data-heading-slug]");
  for (const h of headings) {
    if (h.getAttribute("data-heading-slug") === slug) {
      return { kind: "heading", id: slug, element: h };
    }
  }
  return null;
}
