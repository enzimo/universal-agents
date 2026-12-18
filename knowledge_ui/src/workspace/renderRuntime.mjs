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
let lastMermaidInstance = null;
let lastMermaidTheme = null;
let mermaidCounter = 0;
let mermaidWorkQueue = Promise.resolve();

const BLOCKED_MERMAID_IMAGE_MESSAGE =
  "Diagram could not be rendered (embedded images are disabled). Showing source:";

/**
 * Returns appearance-matched Mermaid configuration so arrows, edge labels,
 * lifelines, and text stay high-contrast in Light, Dark, High-Contrast Light,
 * and High-Contrast Dark modes (C04, C74).
 */
export function getMermaidThemeConfig(theme = "light") {
  const normalized = String(theme || "light").trim().toLowerCase();
  if (normalized === "high-contrast-dark") {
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
  if (normalized === "high-contrast-light") {
    return {
      theme: "default",
      themeVariables: {
        darkMode: false,
        background: "#ffffff",
        primaryColor: "#ffffff",
        primaryTextColor: "#000000",
        primaryBorderColor: "#000000",
        secondaryColor: "#f3f4f6",
        tertiaryColor: "#ffffff",
        lineColor: "#000000",
        textColor: "#000000",
        mainBkg: "#ffffff",
        nodeBorder: "#000000",
        clusterBkg: "#ffffff",
        clusterBorder: "#000000",
        edgeLabelBackground: "#ffffff",
        actorBkg: "#ffffff",
        actorBorder: "#000000",
        actorTextColor: "#000000",
        actorLineColor: "#000000",
        signalColor: "#000000",
        signalTextColor: "#000000",
      },
    };
  }
  if (normalized === "dark") {
    return {
      theme: "dark",
      themeVariables: {
        darkMode: true,
        background: "#181a1e",
        primaryColor: "#262b35",
        primaryTextColor: "#eceae4",
        primaryBorderColor: "#7892c2",
        secondaryColor: "#21252e",
        tertiaryColor: "#1d2128",
        lineColor: "#d6dce6",
        textColor: "#eceae4",
        mainBkg: "#262b35",
        nodeBorder: "#7892c2",
        clusterBkg: "#20242c",
        clusterBorder: "#5b6982",
        edgeLabelBackground: "#181a1e",
        actorBkg: "#262b35",
        actorBorder: "#7892c2",
        actorTextColor: "#eceae4",
        actorLineColor: "#c5cddb",
        signalColor: "#d6dce6",
        signalTextColor: "#eceae4",
      },
    };
  }
  return {
    theme: "default",
    themeVariables: {
      darkMode: false,
      background: "#ffffff",
      primaryColor: "#f1f4f9",
      primaryTextColor: "#1b1a17",
      primaryBorderColor: "#506a94",
      lineColor: "#2a3342",
      textColor: "#1b1a17",
      edgeLabelBackground: "#ffffff",
    },
  };
}

function ensureMermaidInitialized(mermaid, theme) {
  const normalized = String(theme || "light").trim().toLowerCase();
  if (
    typeof mermaid.initialize === "function" &&
    (lastMermaidInstance !== mermaid || lastMermaidTheme !== normalized)
  ) {
    mermaid.initialize({
      ...MERMAID_CONFIG,
      ...getMermaidThemeConfig(normalized),
    });
    lastMermaidInstance = mermaid;
    lastMermaidTheme = normalized;
  }
}

function enqueueMermaidWork(task) {
  const next = mermaidWorkQueue.then(task, task);
  mermaidWorkQueue = next.then(
    () => {},
    () => {},
  );
  return next;
}

function collectionValues(collection) {
  if (!collection) return [];
  if (typeof collection.values === "function") return Array.from(collection.values());
  if (Array.isArray(collection)) return collection;
  if (typeof collection === "object") return Object.values(collection);
  return [];
}

/**
 * Inspects Mermaid's own parsed diagram object before `mermaid.render` runs so
 * every spelling of image-bearing nodes (including preprocessor-rewritten quotes,
 * comments, YAML escapes, and sequence actor icon URLs) is caught without
 * duplicating Mermaid's lexer (C114).
 */
export function diagramHasBlockedImage(diagram) {
  const db = diagram?.db;
  if (!db) return false;

  if (typeof db.getVertices === "function") {
    for (const vertex of collectionValues(db.getVertices())) {
      if (vertex && (vertex.img || vertex.type === "imageSquare" || vertex.type === "image")) {
        return true;
      }
    }
  }

  if (typeof db.getActors === "function") {
    for (const actor of collectionValues(db.getActors())) {
      const icon = typeof actor?.properties?.icon === "string" ? actor.properties.icon.trim() : "";
      if (icon && !icon.startsWith("@")) {
        return true;
      }
    }
  }

  return false;
}

/**
 * Shared serialized Mermaid parse-check + render + SVG sanitization pipeline
 * used by both `renderSingleMermaidDiagram` and `renderMermaidBlocks` (C114).
 *
 * Fails closed if `mermaidAPI.getDiagramFromText` is unavailable, and refuses
 * to call `mermaid.render` when Mermaid's own parser finds any image node.
 */
async function renderPreparedMermaid(mermaid, cleaned, { dompurify, theme = "light", signal } = {}) {
  return enqueueMermaidWork(async () => {
    if (signal?.aborted) {
      return { ok: false, aborted: true, blockedImage: false, svg: "" };
    }
    ensureMermaidInitialized(mermaid, theme);
    const getDiagram = mermaid?.mermaidAPI?.getDiagramFromText;
    if (typeof getDiagram !== "function") {
      throw new Error("Mermaid parser API (mermaidAPI.getDiagramFromText) is unavailable.");
    }
    const diagram = await getDiagram(cleaned);
    if (signal?.aborted) {
      return { ok: false, aborted: true, blockedImage: false, svg: "" };
    }
    if (diagramHasBlockedImage(diagram)) {
      return {
        ok: false,
        aborted: false,
        blockedImage: true,
        svg: "",
        error: BLOCKED_MERMAID_IMAGE_MESSAGE,
      };
    }
    mermaidCounter += 1;
    const renderId = `ua-kb-mmd-${mermaidCounter}`;
    const result = await mermaid.render(renderId, cleaned);
    if (signal?.aborted) {
      return { ok: false, aborted: true, blockedImage: false, svg: "" };
    }
    const svgText = typeof result === "string" ? result : String(result?.svg || "");
    const safeSvg = sanitizeSvg(svgText, dompurify);
    return { ok: true, aborted: false, blockedImage: false, svg: safeSvg };
  });
}

/**
 * Renders a single Mermaid source string through strict Mermaid + parser-level
 * image guard + `sanitizeSvg` using the active workspace theme. Shared by
 * `ArticleReader` and the editor's Mermaid diagram preview node view.
 */
export async function renderSingleMermaidDiagram(
  source,
  { mermaidLib, dompurify, theme = "light" } = {},
) {
  const rawSource = String(source || "");
  if (rawSource.length > MERMAID_CONFIG.maxTextSize) {
    return {
      ok: false,
      empty: false,
      tooLarge: true,
      blockedImage: false,
      cleaned: "",
      svg: "",
      error: `Diagram exceeds the ${MERMAID_CONFIG.maxTextSize.toLocaleString("en-US")}-character rendering limit.`,
    };
  }
  const cleaned = prepareMermaidSource(rawSource);
  if (!cleaned) {
    return { ok: false, empty: true, tooLarge: false, blockedImage: false, cleaned: "", svg: "" };
  }
  let mermaid = mermaidLib;
  if (!mermaid) {
    const mod = await import("mermaid");
    mermaid = mod.default || mod;
  }
  const rendered = await renderPreparedMermaid(mermaid, cleaned, { dompurify, theme });
  if (!rendered.ok) {
    return {
      ok: false,
      empty: false,
      tooLarge: false,
      blockedImage: Boolean(rendered.blockedImage),
      cleaned,
      svg: "",
      error: rendered.error || "Diagram could not be rendered.",
    };
  }
  return { ok: true, empty: false, tooLarge: false, blockedImage: false, cleaned, svg: rendered.svg };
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
  { mermaidLib, dompurify, signal, theme = "light" } = {},
) {
  if (!container) return 0;
  const nodes = Array.from(container.querySelectorAll("div[data-mermaid-source]"));
  if (nodes.length === 0) return 0;

  let mermaid = mermaidLib || null;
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

    try {
      const outcome = await renderPreparedMermaid(mermaid, cleaned, {
        dompurify,
        theme,
        signal,
      });
      if (outcome.aborted || signal?.aborted) break;
      if (!outcome.ok) {
        renderMermaidErrorFallback(
          node,
          doc,
          cleaned,
          outcome.error || "Diagram could not be rendered. Showing source:",
        );
        continue;
      }
      node.innerHTML = outcome.svg;
      node.setAttribute("data-mermaid-state", "rendered");
      node.setAttribute("data-mermaid-theme", String(theme || "light"));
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
