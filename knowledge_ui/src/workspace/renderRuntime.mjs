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
let lastMermaidTheme = null;
let mermaidCounter = 0;

/**
 * Returns theme-matched Mermaid configuration so arrows, edge labels,
 * lifelines, and text stay high-contrast on dark themes (Ink, High Contrast)
 * as well as light themes (Paper, Warm Sepia) (C04, C74).
 */
export function getMermaidThemeConfig(theme = "paper") {
  const normalized = String(theme || "paper").trim().toLowerCase();
  if (normalized === "contrast") {
    return {
      theme: "dark",
      themeVariables: {
        darkMode: true,
        background: "#000000",
        primaryColor: "#141414",
        primaryTextColor: "#ffffff",
        primaryBorderColor: "#ffffff",
        secondaryColor: "#1c1c1c",
        tertiaryColor: "#0e0e0e",
        lineColor: "#ffffff",
        textColor: "#ffffff",
        mainBkg: "#141414",
        nodeBorder: "#ffffff",
        clusterBkg: "#0a0a0a",
        clusterBorder: "#ffffff",
        edgeLabelBackground: "#000000",
        actorBkg: "#141414",
        actorBorder: "#ffffff",
        actorTextColor: "#ffffff",
        actorLineColor: "#ffffff",
        signalColor: "#ffffff",
        signalTextColor: "#ffffff",
      },
    };
  }
  if (normalized === "ink") {
    return {
      theme: "dark",
      themeVariables: {
        darkMode: true,
        background: "#1b1d22",
        primaryColor: "#262b35",
        primaryTextColor: "#eceff5",
        primaryBorderColor: "#7892c2",
        secondaryColor: "#21252e",
        tertiaryColor: "#1d2128",
        lineColor: "#d6dce6",
        textColor: "#eceff5",
        mainBkg: "#262b35",
        nodeBorder: "#7892c2",
        clusterBkg: "#20242c",
        clusterBorder: "#5b6982",
        edgeLabelBackground: "#1b1d22",
        actorBkg: "#262b35",
        actorBorder: "#7892c2",
        actorTextColor: "#eceff5",
        actorLineColor: "#c5cddb",
        signalColor: "#d6dce6",
        signalTextColor: "#eceff5",
      },
    };
  }
  if (normalized === "sepia") {
    return {
      theme: "default",
      themeVariables: {
        darkMode: false,
        background: "#f4ecd8",
        primaryColor: "#ebe0c5",
        primaryTextColor: "#31281d",
        primaryBorderColor: "#8b6f47",
        lineColor: "#3d3020",
        textColor: "#31281d",
        edgeLabelBackground: "#f4ecd8",
      },
    };
  }
  return {
    theme: "default",
    themeVariables: {
      darkMode: false,
      background: "#ffffff",
      primaryColor: "#f1f4f9",
      primaryTextColor: "#1a1d24",
      primaryBorderColor: "#506a94",
      lineColor: "#2a3342",
      textColor: "#1a1d24",
      edgeLabelBackground: "#ffffff",
    },
  };
}

function ensureMermaidInitialized(mermaid, theme) {
  const normalized = String(theme || "paper").trim().toLowerCase();
  if (typeof mermaid.initialize === "function" && lastMermaidTheme !== normalized) {
    mermaid.initialize({
      ...MERMAID_CONFIG,
      ...getMermaidThemeConfig(normalized),
    });
    lastMermaidTheme = normalized;
  }
}

/**
 * Renders a single Mermaid source string through strict Mermaid + `sanitizeSvg`
 * using the active workspace theme. Shared by `ArticleReader` and the editor's
 * Mermaid diagram preview node view.
 */
export async function renderSingleMermaidDiagram(
  source,
  { mermaidLib, dompurify, theme = "paper" } = {},
) {
  const rawSource = String(source || "");
  if (rawSource.length > MERMAID_CONFIG.maxTextSize) {
    return {
      ok: false,
      empty: false,
      tooLarge: true,
      cleaned: "",
      svg: "",
      error: `Diagram exceeds the ${MERMAID_CONFIG.maxTextSize.toLocaleString("en-US")}-character rendering limit.`,
    };
  }
  const cleaned = prepareMermaidSource(rawSource);
  if (!cleaned) {
    return { ok: false, empty: true, tooLarge: false, cleaned: "", svg: "" };
  }
  let mermaid = mermaidLib;
  if (!mermaid) {
    const mod = await import("mermaid");
    mermaid = mod.default || mod;
  }
  ensureMermaidInitialized(mermaid, theme);
  mermaidCounter += 1;
  const renderId = `ua-kb-mmd-${mermaidCounter}`;
  const result = await mermaid.render(renderId, cleaned);
  const svgText = typeof result === "string" ? result : String(result?.svg || "");
  const safeSvg = sanitizeSvg(svgText, dompurify);
  return { ok: true, empty: false, cleaned, svg: safeSvg };
}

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

function renderMermaidErrorFallback(node, doc, sourceText, message) {
  node.textContent = "";
  const errNote = doc.createElement("div");
  errNote.className = "kb-mermaid-error";
  errNote.textContent = message;
  const pre = doc.createElement("pre");
  const code = doc.createElement("code");
  code.textContent = sourceText;
  pre.appendChild(code);
  node.appendChild(errNote);
  node.appendChild(pre);
  node.setAttribute("data-mermaid-state", "error");
}

/**
 * Renders every `div[data-mermaid-source]` inside `container` using `mermaidBlocks`
 * returned by `renderMarkdownToSafeHtml` through Mermaid (`securityLevel: "strict"`)
 * and `sanitizeSvg`. Oversized blocks (`> MERMAID_CONFIG.maxTextSize`) fall back
 * immediately without running Mermaid cleanup or rendering (C113).
 */
export async function renderMermaidBlocks(
  container,
  mermaidBlocks = [],
  { mermaidLib, dompurify, signal, theme = "paper" } = {},
) {
  if (!container) return 0;
  const nodes = Array.from(container.querySelectorAll("div[data-mermaid-source]"));
  if (nodes.length === 0) return 0;

  let mermaid = mermaidLib || null;
  let initialized = false;
  let rendered = 0;

  for (const node of nodes) {
    if (signal?.aborted) break;
    const idxAttr = node.getAttribute("data-mermaid-source");
    const entry = Array.isArray(mermaidBlocks) ? mermaidBlocks[Number(idxAttr)] : null;
    const rawSource = entry ? String(entry.source || "") : String(idxAttr || "");
    const doc = node.ownerDocument;

    if (Boolean(entry?.tooLarge) || rawSource.length > MERMAID_CONFIG.maxTextSize) {
      renderMermaidErrorFallback(
        node,
        doc,
        rawSource,
        `Diagram could not be rendered (exceeds ${MERMAID_CONFIG.maxTextSize.toLocaleString("en-US")} characters). Showing source:`,
      );
      continue;
    }

    const cleaned = entry
      ? String(entry.renderSource ?? prepareMermaidSource(rawSource))
      : prepareMermaidSource(rawSource);
    if (!cleaned) {
      node.textContent = "Empty diagram.";
      node.setAttribute("data-mermaid-state", "empty");
      continue;
    }

    if (!mermaid) {
      const mod = await import("mermaid");
      mermaid = mod.default || mod;
      if (signal?.aborted) break;
    }
    if (!initialized) {
      ensureMermaidInitialized(mermaid, theme);
      initialized = true;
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
      node.setAttribute("data-mermaid-theme", String(theme || "paper"));
      rendered += 1;
    } catch {
      if (signal?.aborted) break;
      renderMermaidErrorFallback(
        node,
        doc,
        cleaned,
        "Diagram could not be rendered. Showing source:",
      );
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
