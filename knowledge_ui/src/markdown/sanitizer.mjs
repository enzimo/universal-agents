/**
 * Strict XSS sanitization for rendered Markdown HTML, KaTeX math, and Mermaid SVGs (C03, C04).
 *
 * Defense-in-depth rules:
 * 1. User Markdown is parsed with raw HTML disabled (`html: false`) and sanitized
 *    through DOMPurify with an explicit `ALLOWED_TAGS` / `ALLOWED_ATTR` allowlist
 *    that omits `style`, `class`, `id`, form controls, scripts, frames, and
 *    external/SVG images.
 * 2. KaTeX (`trust: false`) and sanitized Mermaid SVGs are inserted into
 *    app-controlled containers AFTER Markdown sanitization, so untrusted page
 *    text never needs `style` or `class` allowances.
 * 3. Mermaid uses `securityLevel: 'strict'`, `htmlLabels: false`, and
 *    `suppressErrorRendering: true`; leading config directives are stripped only
 *    from the render copy (never mutating stored Markdown), and SVG output is
 *    sanitized with DOMPurify's SVG profile.
 */

import DOMPurify from "dompurify";
import katex from "katex";
import { LINK_REL, isExternalHttpHref, isSafeImageSrc, isSafeLinkHref } from "./urls.mjs";

export const ALLOWED_HTML_TAGS = Object.freeze([
  "h1", "h2", "h3", "h4", "h5", "h6",
  "p", "br", "hr", "blockquote", "pre",
  "ul", "ol", "li", "dl", "dt", "dd",
  "section", "aside", "div", "span",
  "strong", "b", "em", "i", "s", "del", "code", "kbd", "mark", "sub", "sup", "a",
  "table", "thead", "tbody", "tfoot", "tr", "th", "td",
  "img",
]);

export const FORBIDDEN_HTML_TAGS = Object.freeze([
  "script", "style", "iframe", "object", "embed", "noscript", "template",
  "svg", "math", "foreignObject",
  "form", "input", "button", "textarea", "select", "option", "label",
  "link", "meta", "base",
]);

// Plain HTML allowlist: intentionally omits `style`, `class`, `id`, and all `on*` / `data-*`.
export const ALLOWED_HTML_ATTRS = Object.freeze([
  "href", "title", "rel", "src", "alt", "start", "colspan", "rowspan",
]);

// Structural `data-*` attributes emitted exclusively by our own Markdown reader
// (never present in untrusted raw HTML because `markdown-it` runs with `html: false`).
export const ALLOWED_READER_DATA_ATTRS = Object.freeze([
  "data-callout",
  "data-callout-title",
  "data-task-list",
  "data-task-checked",
  "data-wikilink-raw",
  "data-wikilink-space",
  "data-wikilink-slug",
  "data-wikilink-exists",
  "data-code-lang",
  "data-math-mode",
  "data-math-tex",
  "data-mermaid-source",
  "data-footnote-ref",
  "data-footnote-def",
  "data-footnotes",
  "data-heading-slug",
  "data-align",
]);

export const MERMAID_CONFIG = Object.freeze({
  startOnLoad: false,
  securityLevel: "strict",
  htmlLabels: false,
  flowchart: Object.freeze({ htmlLabels: false }),
  suppressErrorRendering: true,
  maxTextSize: 50000,
  secure: Object.freeze([
    "secure",
    "securityLevel",
    "startOnLoad",
    "maxTextSize",
    "htmlLabels",
    "theme",
    "themeVariables",
    "themeCSS",
    "fontFamily",
    "altFontFamily",
    "flowchart",
  ]),
});

const CALLOUT_VALUE_SET = Object.freeze(new Set(["note", "tip", "important", "warning", "caution"]));
const ALIGN_VALUE_SET = Object.freeze(new Set(["left", "center", "right"]));
const SVG_FORBIDDEN_TAGS = Object.freeze([
  "script",
  "foreignObject",
  "iframe",
  "object",
  "embed",
  "animate",
  "set",
  "handler",
  "image",
  "feImage",
]);
const SVG_EVENT_ATTR_RE = /^on/i;

function resolvePurifier(dompurify) {
  const purifier = dompurify || DOMPurify;
  if (!purifier || typeof purifier.sanitize !== "function") {
    throw new Error("A DOMPurify instance with .sanitize() is required in non-browser environments.");
  }
  return purifier;
}

function sanitizeHtmlAttributesHook(node) {
  if (!node || typeof node.tagName !== "string") return;
  const tag = node.tagName.toLowerCase();

  if (tag === "a") {
    const href = node.getAttribute("href");
    if (href !== null && !isSafeLinkHref(href)) {
      node.removeAttribute("href");
      node.removeAttribute("rel");
    } else if (href !== null && isExternalHttpHref(href)) {
      node.setAttribute("rel", LINK_REL);
    } else {
      node.removeAttribute("rel");
    }
  }

  if (tag === "img") {
    const src = node.getAttribute("src");
    if (!src || !isSafeImageSrc(src)) {
      node.removeAttribute("src");
      if (node.parentNode) node.parentNode.removeChild(node);
    }
  }

  if (node.hasAttribute("data-callout")) {
    const kind = String(node.getAttribute("data-callout") || "").toLowerCase();
    if (!CALLOUT_VALUE_SET.has(kind)) node.removeAttribute("data-callout");
  }
  if (node.hasAttribute("data-align")) {
    const align = String(node.getAttribute("data-align") || "").toLowerCase();
    if (!ALIGN_VALUE_SET.has(align)) node.removeAttribute("data-align");
  }
  if (node.hasAttribute("data-task-checked")) {
    const checked = node.getAttribute("data-task-checked");
    if (checked !== "true" && checked !== "false") node.removeAttribute("data-task-checked");
  }
}

function runHtmlSanitize(dirtyHtml, { dompurify = null, allowReaderDataAttrs = false } = {}) {
  const purifier = resolvePurifier(dompurify);
  const allowedAttrs = allowReaderDataAttrs
    ? [...ALLOWED_HTML_ATTRS, ...ALLOWED_READER_DATA_ATTRS]
    : [...ALLOWED_HTML_ATTRS];
  const hook = node => sanitizeHtmlAttributesHook(node);
  purifier.addHook("afterSanitizeAttributes", hook);
  try {
    return purifier.sanitize(String(dirtyHtml ?? ""), {
      ALLOWED_TAGS: [...ALLOWED_HTML_TAGS],
      FORBID_TAGS: [...FORBIDDEN_HTML_TAGS],
      ALLOWED_ATTR: allowedAttrs,
      ALLOW_DATA_ATTR: false,
      ALLOW_ARIA_ATTR: false,
      ALLOW_UNKNOWN_PROTOCOLS: false,
    });
  } finally {
    purifier.removeHook("afterSanitizeAttributes", hook);
  }
}

/**
 * Sanitizes untrusted HTML with an explicit allowlist omitting `style`,
 * `class`, `id`, form controls, scripts, frames, and unsafe links/images.
 */
export function sanitizeHtml(dirtyHtml, dompurify = null) {
  return runHtmlSanitize(dirtyHtml, { dompurify, allowReaderDataAttrs: false });
}

/**
 * Second-line DOMPurify pass for HTML emitted by `renderMarkdownToSafeHtml`.
 * Enforces the same strict tag/URL/style/class/id restrictions while preserving
 * the reader's structural `data-*` markers.
 */
export function sanitizeMarkdownHtml(renderedHtml, dompurify = null) {
  return runHtmlSanitize(renderedHtml, { dompurify, allowReaderDataAttrs: true });
}

const FRONT_MATTER_CONFIG_KEY_RE = /^([ \t]*)(?:config|"config"|'config')[ \t]*:(.*)$/;
const FLOW_MAPPING_CONFIG_KEY_RE = /(?:^|[{,\s])(?:config|"config"|'config')[ \t]*:/;

function stripConfigFromFrontMatter(blockBody) {
  const trimmedBody = blockBody.trim();
  if (trimmedBody.startsWith("{")) {
    // Flow-style YAML mapping front matter (`{title: T, config: {...}}`): drop if it carries a config key (C63).
    return FLOW_MAPPING_CONFIG_KEY_RE.test(trimmedBody) ? "" : trimmedBody;
  }

  const lines = blockBody.split("\n");
  const kept = [];
  let skippingConfig = false;
  let configIndent = 0;

  for (const line of lines) {
    if (skippingConfig) {
      if (!line.trim()) continue;
      const indent = line.match(/^[ \t]*/)[0].length;
      if (indent > configIndent) continue;
      skippingConfig = false;
    }
    const configMatch = FRONT_MATTER_CONFIG_KEY_RE.exec(line);
    if (configMatch) {
      skippingConfig = true;
      configIndent = configMatch[1].length;
      continue;
    }
    kept.push(line);
  }
  let firstIdx = 0;
  let lastIdx = kept.length - 1;
  while (firstIdx <= lastIdx && !kept[firstIdx].trim()) firstIdx += 1;
  while (lastIdx >= firstIdx && !kept[lastIdx].trim()) lastIdx -= 1;
  return firstIdx > lastIdx ? "" : kept.slice(firstIdx, lastIdx + 1).join("\n");
}

function stripLeadingBlankLines(text) {
  let idx = 0;
  const len = text.length;
  while (idx < len) {
    let lineEnd = idx;
    while (lineEnd < len && (text[lineEnd] === " " || text[lineEnd] === "\t")) {
      lineEnd += 1;
    }
    if (lineEnd < len && text[lineEnd] === "\n") {
      idx = lineEnd + 1;
      continue;
    }
    break;
  }
  return idx === 0 ? text : text.slice(idx);
}

// Bound node-metadata cleanup passes so adversarial multi-layer nesting cannot cause
// quadratic work; if unsafe `@{...}` blocks still survive after 4 linear passes, strip
// all remaining `@{` markers in one linear sweep (C112, C113).
const MAX_NODE_META_PASSES = 4;

function stripAllNodeMetaMarkers(source) {
  let out = "";
  let cursor = 0;
  while (cursor < source.length) {
    const start = source.indexOf("@{", cursor);
    if (start === -1) {
      out += source.slice(cursor);
      break;
    }
    let atStart = start;
    while (atStart > cursor && source.charCodeAt(atStart - 1) === 64) {
      atStart -= 1;
    }
    out += source.slice(cursor, atStart);
    out += "{";
    cursor = start + 2;
  }
  return out;
}

/**
 * Single O(n) pass over `source` that inspects EVERY `@{` independently using Mermaid's
 * exact flowchart lexer rule (a `"` opens a string ended by the next `"` with no backslash
 * escapes, and the block ends at the first `}` outside quotes — no brace depth counting).
 * Never stops at an unclosed `@{` and never skips nested `@{` inside kept ranges (C112).
 *
 * A `@{...}` block is unsafe if its body contains `img` (any case), a backslash escape
 * (e.g. `"\x69mg"`), or a YAML explicit-key `?` marker (F7, C109).
 */
function stripMermaidNodeImagesPass(source, { dropPrecedingAt = false } = {}) {
  if (!source.includes("@{")) return { text: source, changed: false };
  const n = source.length;
  let explicitQStart = null;
  if (source.includes("?")) {
    explicitQStart = new Uint8Array(n);
    let atExplicitQPos = true;
    for (let i = 0; i < n; i += 1) {
      const ch = source[i];
      if (ch === "?" && atExplicitQPos) {
        explicitQStart[i] = 1;
      }
      if (ch === "\n" || ch === "," || ch === "{" || ch === ";") {
        atExplicitQPos = true;
      } else if (ch !== " " && ch !== "\t") {
        atExplicitQPos = false;
      }
    }
  }

  let nextClose0 = -1;
  let nextClose1 = -1;
  let nextImgEnd = Infinity;
  let nextBackslash = Infinity;
  let nextExplicitQSpace = Infinity;
  const unsafeRangesRev = [];

  for (let i = n - 1; i >= 0; i -= 1) {
    const code = source.charCodeAt(i);
    if (code === 34) {
      // '"' flips Mermaid's double-quoted string state with no backslash escaping.
      const tmp = nextClose0;
      nextClose0 = nextClose1;
      nextClose1 = tmp;
    } else if (code === 125) {
      // '}' closes any `@{...}` block immediately when outside a double-quoted string.
      nextClose0 = i;
    } else if (code === 92) {
      nextBackslash = i;
    } else if (
      (code === 105 || code === 73) &&
      i + 2 < n &&
      (source.charCodeAt(i + 1) === 109 || source.charCodeAt(i + 1) === 77) &&
      (source.charCodeAt(i + 2) === 103 || source.charCodeAt(i + 2) === 71)
    ) {
      nextImgEnd = i + 3;
    }
    if (
      explicitQStart !== null &&
      explicitQStart[i] === 1 &&
      i + 1 < n &&
      /\s/.test(source[i + 1])
    ) {
      nextExplicitQSpace = i;
    }

    if (i >= 2 && source.charCodeAt(i - 2) === 64 && source.charCodeAt(i - 1) === 123) {
      const end = nextClose0;
      if (end !== -1) {
        const isUnsafe =
          nextImgEnd <= end ||
          nextBackslash < end ||
          nextExplicitQSpace < end ||
          (explicitQStart !== null && end > i && explicitQStart[end - 1] === 1);
        if (isUnsafe) {
          let extStart = i - 2;
          if (dropPrecedingAt) {
            while (extStart > 0 && source.charCodeAt(extStart - 1) === 64) {
              extStart -= 1;
            }
          }
          unsafeRangesRev.push([extStart, end + 1]);
        }
      }
    }
  }

  if (unsafeRangesRev.length === 0) return { text: source, changed: false };

  unsafeRangesRev.reverse();
  const parts = [];
  let cursor = 0;
  for (const [rangeStart, rangeEnd] of unsafeRangesRev) {
    if (rangeStart > cursor) {
      parts.push(source.slice(cursor, rangeStart));
    }
    if (rangeEnd > cursor) {
      cursor = rangeEnd;
    }
  }
  if (cursor < n) {
    parts.push(source.slice(cursor));
  }
  return { text: parts.join(""), changed: true };
}

function stripMermaidNodeImages(source) {
  let current = source;
  for (let pass = 0; pass < MAX_NODE_META_PASSES; pass += 1) {
    const { text, changed } = stripMermaidNodeImagesPass(current, {
      dropPrecedingAt: pass > 0,
    });
    if (!changed || text === current) return text;
    current = text;
  }
  const finalCheck = stripMermaidNodeImagesPass(current, { dropPrecedingAt: true });
  if (!finalCheck.changed) return current;
  return stripAllNodeMetaMarkers(finalCheck.text);
}

/**
 * Strips all `%%{...}%%` directives and any unclosed trailing `%%{...` (which Mermaid's
 * `directiveRegex` still applies) in a single O(n) pass, preventing nested markers such
 * as `%%%%{x}%%{init: ...}%%` from reassembling across removal boundaries (C109, C112, C113).
 */
function stripMermaidDirectives(source) {
  if (!source.includes("%%{")) return source;
  const chunks = [];
  let lineNonSpaceCount = 0;

  const pushChunk = seg => {
    if (!seg) return;
    chunks.push({ text: seg, len: seg.length });
    const nl = seg.lastIndexOf("\n");
    if (nl !== -1) {
      lineNonSpaceCount = 0;
      for (let k = nl + 1; k < seg.length; k += 1) {
        const ch = seg[k];
        if (ch !== " " && ch !== "\t") lineNonSpaceCount += 1;
      }
    } else {
      for (let k = 0; k < seg.length; k += 1) {
        const ch = seg[k];
        if (ch !== " " && ch !== "\t") lineNonSpaceCount += 1;
      }
    }
  };

  const getTail = count => {
    let tail = "";
    for (let idx = chunks.length - 1; idx >= 0 && tail.length < count; idx -= 1) {
      const entry = chunks[idx];
      const needed = count - tail.length;
      const start = Math.max(0, entry.len - needed);
      tail = entry.text.slice(start, entry.len) + tail;
    }
    return tail;
  };

  const popChars = count => {
    let remaining = count;
    while (remaining > 0 && chunks.length > 0) {
      const entry = chunks[chunks.length - 1];
      if (entry.len <= remaining) {
        remaining -= entry.len;
        chunks.pop();
      } else {
        entry.len -= remaining;
        remaining = 0;
      }
    }
  };

  const popTrailingHorizontalSpaces = () => {
    while (chunks.length > 0) {
      const entry = chunks[chunks.length - 1];
      while (entry.len > 0) {
        const ch = entry.text[entry.len - 1];
        if (ch !== " " && ch !== "\t") break;
        entry.len -= 1;
      }
      if (entry.len === 0) {
        chunks.pop();
      } else {
        break;
      }
    }
  };

  const n = source.length;
  let i = 0;
  while (i < n) {
    const start = source.indexOf("%%{", i);
    if (start === -1) {
      pushChunk(source.slice(i));
      break;
    }
    pushChunk(source.slice(i, start));
    i = start;

    while (i < n) {
      let matched = false;
      if (source.startsWith("%%{", i)) {
        i += 3;
        matched = true;
      } else if (source.startsWith("%{", i) && getTail(1) === "%") {
        popChars(1);
        lineNonSpaceCount -= 1;
        i += 2;
        matched = true;
      } else if (source[i] === "{" && getTail(2) === "%%") {
        popChars(2);
        lineNonSpaceCount -= 2;
        i += 1;
        matched = true;
      }
      if (!matched) break;
      const closeIdx = source.indexOf("}%%", i);
      if (closeIdx === -1) {
        i = n;
        break;
      }
      i = closeIdx + 3;
    }

    if (lineNonSpaceCount === 0) {
      let look = i;
      while (look < n && (source[look] === " " || source[look] === "\t")) {
        look += 1;
      }
      if (look === n || source[look] === "\n") {
        popTrailingHorizontalSpaces();
        i = look === n ? n : look + 1;
      }
    }
  }

  return chunks
    .map(entry => (entry.len === entry.text.length ? entry.text : entry.text.slice(0, entry.len)))
    .join("");
}

/**
 * Prepares a render-only copy of a Mermaid diagram by stripping `%%{...}%%`
 * and unclosed `%%{...` directives anywhere in the diagram in linear time,
 * stripping the `config:` section (unquoted, quoted, or flow-style) from a
 * leading YAML front-matter block (keeping `title:` and other metadata), and
 * dropping Mermaid v11 `@{...}` node metadata blocks that may carry `img`
 * while leaving safe single-line and multi-line `@{...}` blocks untouched byte
 * for byte (C04, C58, C63, F7, C109, C112, C113). Never modifies stored Markdown.
 */
export function prepareMermaidSource(source) {
  let rest = stripMermaidDirectives(String(source ?? "").replace(/\r\n?/g, "\n"));
  let preservedFrontMatter = "";

  for (;;) {
    const trimmedStart = stripLeadingBlankLines(rest);
    if (trimmedStart !== rest) {
      rest = trimmedStart;
      continue;
    }
    if (!preservedFrontMatter && /^---[ \t]*\n/.test(rest)) {
      const firstNewline = rest.indexOf("\n");
      const endMatch = /\n---[ \t]*(?:\n|$)/.exec(rest);
      if (endMatch) {
        const body = rest.slice(firstNewline + 1, endMatch.index);
        const kept = stripConfigFromFrontMatter(body);
        if (kept) {
          preservedFrontMatter = `---\n${kept}\n---\n`;
        }
        rest = rest.slice(endMatch.index + endMatch[0].length);
        continue;
      }
    }
    break;
  }
  rest = stripMermaidNodeImages(rest);
  return `${preservedFrontMatter}${rest.trim()}`.trim();
}

function sanitizeSvgAttributesHook(node) {
  if (!node || !node.attributes) return;
  const tag = typeof node.tagName === "string" ? node.tagName.toLowerCase() : "";
  let hasExternalHref = false;
  for (const attr of Array.from(node.attributes)) {
    const name = attr.name.toLowerCase();
    if (SVG_EVENT_ATTR_RE.test(name)) {
      node.removeAttribute(attr.name);
      continue;
    }
    if (name === "href" || name === "xlink:href") {
      const value = String(attr.value || "").trim();
      const isInternalFragment = value.startsWith("#") && !/[\s"'<>]/.test(value);
      if (!isInternalFragment && !isSafeLinkHref(value)) {
        node.removeAttribute(attr.name);
      } else if (isExternalHttpHref(value)) {
        hasExternalHref = true;
      }
    }
  }
  if (tag === "a") {
    if (hasExternalHref) {
      node.setAttribute("rel", LINK_REL);
    } else {
      node.removeAttribute("rel");
    }
  }
}

/**
 * Sanitizes rendered Mermaid SVG output using DOMPurify's SVG profile while
 * forbidding scripts, `foreignObject`, embedded frames, animation script hooks,
 * event attributes, and unsafe `href` / `xlink:href` protocols (C04).
 */
export function sanitizeSvg(svgMarkup, dompurify = null) {
  const purifier = resolvePurifier(dompurify);
  const hook = node => sanitizeSvgAttributesHook(node);
  purifier.addHook("afterSanitizeAttributes", hook);
  try {
    return purifier.sanitize(String(svgMarkup ?? ""), {
      USE_PROFILES: { svg: true, svgFilters: true },
      FORBID_TAGS: [...SVG_FORBIDDEN_TAGS],
      ALLOW_UNKNOWN_PROTOCOLS: false,
    });
  } finally {
    purifier.removeHook("afterSanitizeAttributes", hook);
  }
}

/**
 * Renders LaTeX math locally via KaTeX with `trust: false` and `throwOnError: false`
 * so `\href{javascript:...}`, `\htmlStyle`, `\htmlClass`, and `\htmlId` are refused.
 */
export function renderMathToHtml(tex, { displayMode = false } = {}) {
  return katex.renderToString(String(tex ?? ""), {
    displayMode: Boolean(displayMode),
    throwOnError: false,
    strict: "ignore",
    trust: false,
    maxSize: 10,
    maxExpand: 1000,
  });
}
