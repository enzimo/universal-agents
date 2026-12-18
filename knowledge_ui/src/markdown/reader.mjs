/**
 * Editorial reader HTML renderer using the single shared markdown-it tokenizer (C02, C03, C04).
 *
 * Security order of operations (C03):
 * 1. Tokenize Markdown with raw HTML disabled (`html: false`).
 * 2. Emit structural HTML with zero `style`, `class`, `id`, or form controls,
 *    using numeric placeholders for math expressions and raw Mermaid blocks.
 * 3. Run DOMPurify (`sanitizeMarkdownHtml`) over the rendered Markdown HTML.
 * 4. Hydrate KaTeX (`trust: false`) into the sanitized placeholders AFTER
 *    DOMPurify so untrusted page text never needs a `style` allowance.
 */

import {
  ComponentValidationError,
  VISUAL_LANGUAGE_REGISTRY,
  YamlSubsetError,
  parseComponentYaml,
  renderComponentHtml,
  stripFrontMatter,
} from "../visual_language/index.mjs";
import {
  KNOWLEDGE_VIEW_LIMITS,
  SECTION_SLUG_RE,
  shortenSingleLine,
} from "../workspace/knowledgeViewLimits.mjs";
import { tokenizeMarkdown } from "./parser.mjs";
import {
  MERMAID_CONFIG,
  prepareMermaidSource,
  renderMathToHtml,
  sanitizeMarkdownHtml,
} from "./sanitizer.mjs";
import { extractTocFromTokens, inlineTokenPlainText } from "./toc.mjs";
import { LINK_REL, isExternalHttpHref, isSafeImageSrc, isSafeLinkHref } from "./urls.mjs";
import { parseWikilinkParts } from "./wikilinks.mjs";

const ALIGN_STYLE_RE = /text-align\s*:\s*(left|center|right)/i;
const MATH_PLACEHOLDER_RE = /<(span|div) data-math-mode="(inline|block)" data-math-tex="(\d+)"><\/\1>/g;
const PARAGRAPH_LABEL_MAX_CHARS = Math.min(56, KNOWLEDGE_VIEW_LIMITS.blockLabelMaxChars);

const COMPONENT_LABEL_NAMES = Object.freeze({
  callout: "Callout",
  infobox: "Info box",
  figure: "Figure",
  pullquote: "Pull quote",
  stats: "Stat tiles",
  cards: "Cards",
  steps: "Steps",
  timeline: "Timeline",
  comparison: "Comparison table",
  checklist: "Checklist",
});

function formatBlockLabel(raw) {
  return shortenSingleLine(raw, KNOWLEDGE_VIEW_LIMITS.blockLabelMaxChars, "Block");
}

function formatSectionTitle(raw, fallback = "Overview") {
  return shortenSingleLine(raw, KNOWLEDGE_VIEW_LIMITS.sectionHeadingMaxChars, fallback);
}

function formatSectionSlug(slug, fallbackIndex) {
  const candidate = String(slug || "").trim().toLowerCase();
  if (candidate && SECTION_SLUG_RE.test(candidate)) {
    return candidate;
  }
  const trimmed = candidate
    .slice(0, KNOWLEDGE_VIEW_LIMITS.sectionSlugMaxChars)
    .replace(/[^a-z0-9-]+/g, "-")
    .replace(/^-+|-+$/g, "");
  if (trimmed && SECTION_SLUG_RE.test(trimmed)) {
    return trimmed;
  }
  return fallbackIndex === 0 ? "overview" : `section-${fallbackIndex}`;
}

function componentBlockLabel(kind, data) {
  const base = COMPONENT_LABEL_NAMES[kind] || kind;
  const detail = data?.title || data?.caption || data?.quote || "";
  if (detail) return formatBlockLabel(`${base} — ${detail}`);
  return formatBlockLabel(base);
}

const INLINE_MATH_SYMBOLS = Object.freeze({
  le: "≤",
  leq: "≤",
  ge: "≥",
  geq: "≥",
  ne: "≠",
  neq: "≠",
  approx: "≈",
  equiv: "≡",
  sim: "~",
  times: "×",
  cdot: "·",
  pm: "±",
  mp: "∓",
  to: "→",
  rightarrow: "→",
  leftarrow: "←",
  Rightarrow: "⇒",
  Leftarrow: "⇐",
  infty: "∞",
  sum: "∑",
  prod: "∏",
  alpha: "α",
  beta: "β",
  gamma: "γ",
  delta: "δ",
  epsilon: "ε",
  theta: "θ",
  lambda: "λ",
  mu: "μ",
  pi: "π",
  sigma: "σ",
  tau: "τ",
  phi: "φ",
  omega: "ω",
  Delta: "Δ",
  Sigma: "Σ",
  Omega: "Ω",
});

function humanizeInlineMathForLabel(rawTex) {
  let text = String(rawTex ?? "");
  for (let pass = 0; pass < 2; pass += 1) {
    text = text.replace(/\\frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}/g, "$1/$2");
  }
  for (let pass = 0; pass < 2; pass += 1) {
    text = text.replace(
      /\\(?:text|textrm|textbf|textit|mathrm|mathbf|mathit|mathsf|mathtt|operatorname)\s*\{([^{}]*)\}/g,
      "$1",
    );
  }
  text = text.replace(/\\[,;:! ]/g, " ");
  text = text.replace(/\\([A-Za-z]+)/g, (_full, name) =>
    Object.prototype.hasOwnProperty.call(INLINE_MATH_SYMBOLS, name)
      ? ` ${INLINE_MATH_SYMBOLS[name]} `
      : " ",
  );
  text = text.replace(/[_^{}\\]/g, "");
  text = text.replace(/\s+/g, " ").trim();
  return text || "formula";
}

function isStandaloneImageInline(inlineTok) {
  if (!inlineTok || inlineTok.type !== "inline" || !Array.isArray(inlineTok.children)) {
    return false;
  }
  let imageCount = 0;
  for (const child of inlineTok.children) {
    if (child.type === "image") {
      imageCount += 1;
    } else if (
      (child.type === "text" && !child.content.trim()) ||
      child.type === "softbreak" ||
      child.type === "hardbreak"
    ) {
      continue;
    } else {
      return false;
    }
  }
  return imageCount === 1;
}

function inlineTokenBlockLabelText(inlineTok) {
  if (!inlineTok || !Array.isArray(inlineTok.children)) {
    return String(inlineTok?.content ?? "").trim();
  }
  const parts = [];
  for (const child of inlineTok.children) {
    if (child.type === "text" || child.type === "code_inline") {
      parts.push(child.content);
    } else if (child.type === "wikilink") {
      parts.push(child.meta?.label || child.meta?.target || child.content);
    } else if (child.type === "math_inline") {
      parts.push(humanizeInlineMathForLabel(child.content));
    } else if (child.type === "softbreak" || child.type === "hardbreak") {
      parts.push(" ");
    }
  }
  return parts.join("").replace(/\s+/g, " ").trim();
}

function paragraphBlockLabel(inlineTok) {
  const text = inlineTok && inlineTok.type === "inline" ? inlineTokenBlockLabelText(inlineTok) : "";
  if (!text) return "Paragraph";
  return shortenSingleLine(text, PARAGRAPH_LABEL_MAX_CHARS, "Paragraph");
}

function formatRejectedComponentNotice(kind, error) {
  const label = COMPONENT_LABEL_NAMES[kind] || (kind ? `ua-${kind}` : "ua-");
  return `This ${label} block could not be shown: ${error}`;
}

function tryRenderVisualComponentFence(lang, code) {
  const lower = lang.toLowerCase();
  if (!lower.startsWith("ua-")) return null;
  const kind = lower.slice(3);
  if (!Object.prototype.hasOwnProperty.call(VISUAL_LANGUAGE_REGISTRY.components, kind)) {
    const allowed = Object.keys(VISUAL_LANGUAGE_REGISTRY.components).sort().join(", ");
    return {
      ok: false,
      kind,
      error: `Unknown component '${kind}'. Choose one of: ${allowed}.`,
    };
  }
  try {
    const validated = parseComponentYaml(kind, code);
    const html = renderComponentHtml(kind, validated);
    return {
      ok: true,
      kind,
      html,
      label: componentBlockLabel(kind, validated),
    };
  } catch (err) {
    if (err instanceof ComponentValidationError || err instanceof YamlSubsetError) {
      return { ok: false, kind, error: err.message };
    }
    throw err;
  }
}

function escapeHtml(value) {
  return String(value ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function parseAlignAttr(token) {
  const style = token.attrGet("style") || "";
  const match = ALIGN_STYLE_RE.exec(style);
  return match ? ` data-align="${match[1].toLowerCase()}"` : "";
}

function buildKnownLinksMap(knownLinks) {
  const map = new Map();
  if (!Array.isArray(knownLinks)) return map;
  for (const item of knownLinks) {
    if (!item || typeof item !== "object") continue;
    const written = String(item.written || "").trim();
    if (written) map.set(written, item);
    if (item.space && item.page) {
      map.set(`${item.space}/${item.page}`, item);
    }
  }
  return map;
}

function renderInlineTokens(children, ctx) {
  if (!Array.isArray(children) || children.length === 0) return "";
  const parts = [];
  const openLinks = [];

  for (const child of children) {
    switch (child.type) {
      case "text":
        parts.push(escapeHtml(child.content));
        break;
      case "code_inline":
        parts.push(`<code>${escapeHtml(child.content)}</code>`);
        break;
      case "softbreak":
        parts.push("\n");
        break;
      case "hardbreak":
        parts.push("<br>");
        break;
      case "strong_open":
        parts.push("<strong>");
        break;
      case "strong_close":
        parts.push("</strong>");
        break;
      case "em_open":
        parts.push("<em>");
        break;
      case "em_close":
        parts.push("</em>");
        break;
      case "s_open":
        parts.push("<del>");
        break;
      case "s_close":
        parts.push("</del>");
        break;
      case "link_open": {
        const href = child.attrGet("href") || "";
        const title = child.attrGet("title") || "";
        if (isSafeLinkHref(href)) {
          const titleAttr = title ? ` title="${escapeHtml(title)}"` : "";
          const relAttr = isExternalHttpHref(href) ? ` rel="${LINK_REL}"` : "";
          parts.push(`<a href="${escapeHtml(href)}"${titleAttr}${relAttr}>`);
          openLinks.push(true);
        } else {
          openLinks.push(false);
        }
        break;
      }
      case "link_close": {
        if (openLinks.pop()) parts.push("</a>");
        break;
      }
      case "image": {
        const src = child.attrGet("src") || "";
        const alt = child.content || "";
        const title = child.attrGet("title") || "";
        // Render `[Image: alt]` placeholder for blob: URLs (DOMPurify strips blob: srcs) and unsafe URLs (C63).
        if (isSafeImageSrc(src) && !/^blob:/i.test(src.trim())) {
          const titleAttr = title ? ` title="${escapeHtml(title)}"` : "";
          parts.push(`<img src="${escapeHtml(src)}" alt="${escapeHtml(alt)}"${titleAttr}>`);
        } else {
          parts.push(`<span>${escapeHtml(alt ? `[Image: ${alt}]` : "[Image]")}</span>`);
        }
        break;
      }
      case "wikilink": {
        const meta = child.meta || {};
        const parsed = parseWikilinkParts(ctx.sourceSpace, meta.target, meta.rawLabel, {
          raw: meta.raw,
          pipeEscaped: meta.pipeEscaped,
        });
        if (!parsed) {
          parts.push(escapeHtml(meta.raw || child.content));
          break;
        }
        const serverLink =
          ctx.knownLinksMap.get(parsed.rawTarget) ||
          ctx.knownLinksMap.get(`${parsed.targetSpace}/${parsed.targetSlug}`) ||
          null;
        const resolvedSpace = serverLink?.space || parsed.targetSpace;
        const resolvedSlug = serverLink?.page || parsed.targetSlug;
        const exists = serverLink ? Boolean(serverLink.exists) : ctx.defaultLinkExists;
        ctx.wikilinks.push({
          ...parsed,
          resolvedSpace,
          resolvedSlug,
          exists,
        });
        parts.push(
          `<span data-wikilink-raw="${escapeHtml(parsed.rawTarget)}" ` +
          `data-wikilink-space="${escapeHtml(resolvedSpace)}" ` +
          `data-wikilink-slug="${escapeHtml(resolvedSlug)}" ` +
          `data-wikilink-exists="${exists ? "true" : "false"}">` +
          `${escapeHtml(parsed.label)}</span>`,
        );
        break;
      }
      case "math_inline": {
        const idx = ctx.mathItems.length;
        ctx.mathItems.push({ mode: "inline", tex: child.content });
        parts.push(`<span data-math-mode="inline" data-math-tex="${idx}"></span>`);
        break;
      }
      case "footnote_ref": {
        const id = child.meta?.id || child.content;
        const safeId = escapeHtml(id);
        if (ctx.definedFootnotes && ctx.definedFootnotes.has(id)) {
          parts.push(`<sup data-footnote-ref="${safeId}"><a href="#fn-${safeId}">[${safeId}]</a></sup>`);
        } else {
          parts.push(`<sup data-footnote-ref="${safeId}">[${safeId}]</sup>`);
        }
        break;
      }
      case "html_inline":
      default:
        parts.push(escapeHtml(child.content));
        break;
    }
  }
  return parts.join("");
}

function collectDefinedFootnoteIds(tokens) {
  const defined = new Set();
  for (const tok of tokens) {
    if (tok.type === "footnote_def_open") {
      defined.add(tok.meta?.id || "1");
    }
  }
  return defined;
}

function renderTokensToHtml(tokens, ctx) {
  const parts = [];
  const footnotes = [];
  const seenFootnoteIds = new Set();
  ctx.definedFootnotes = collectDefinedFootnoteIds(tokens);
  let currentSection = null;
  let blockSeq = 0;
  let equationCount = 0;
  let figureCount = 0;
  let tableCount = 0;
  const codeBlockIds = [];
  const diagramBlockIds = [];

  function openSection(slug, title) {
    if (currentSection !== null) {
      parts.push("</section>\n");
    }
    const cleanSlug = formatSectionSlug(slug, ctx.sections.length);
    const cleanTitle = formatSectionTitle(title, cleanSlug === "overview" ? "Overview" : "Section");
    currentSection = { slug: cleanSlug, title: cleanTitle };
    ctx.sections.push(currentSection);
    ctx.sectionTitles[cleanSlug] = cleanTitle;
    parts.push(`<section data-kb-section="${escapeHtml(cleanSlug)}">\n`);
  }

  function ensureSectionOpen() {
    if (currentSection === null) {
      openSection("overview", "Overview");
    }
  }

  function allocateBlock(label) {
    blockSeq += 1;
    const id = `b-${blockSeq}`;
    ctx.blockLabels[id] = formatBlockLabel(label);
    return { id, attrs: ` data-kb-block-id="${id}"` };
  }

  function allocateBlockAttrs(label) {
    return allocateBlock(label).attrs;
  }

  function nextEquationAttrs() {
    equationCount += 1;
    return allocateBlockAttrs(`Equation (${equationCount})`);
  }

  function nextFigureAttrs() {
    figureCount += 1;
    return allocateBlockAttrs(`Figure ${figureCount}`);
  }

  function nextTableAttrs() {
    tableCount += 1;
    return allocateBlockAttrs(`Table ${tableCount}`);
  }

  function nextCodeAttrs() {
    const { id, attrs } = allocateBlock("Code");
    codeBlockIds.push(id);
    return attrs;
  }

  function nextDiagramAttrs() {
    const { id, attrs } = allocateBlock("Diagram");
    diagramBlockIds.push(id);
    return attrs;
  }

  let idx = 0;

  while (idx < tokens.length) {
    const tok = tokens[idx];
    const isTopLevel = tok.level === 0;
    switch (tok.type) {
      case "heading_open": {
        const slug = tok.meta?.headingSlug || "";
        if (isTopLevel && tok.tag === "h2") {
          const next = tokens[idx + 1];
          const headingText = next && next.type === "inline" ? inlineTokenPlainText(next) : "";
          openSection(slug || `section-${ctx.sections.length + 1}`, headingText || "Section");
        } else if (isTopLevel) {
          ensureSectionOpen();
        }
        const slugAttr = slug ? ` data-heading-slug="${escapeHtml(slug)}"` : "";
        parts.push(`<${tok.tag}${slugAttr}>`);
        break;
      }
      case "heading_close":
        parts.push(`</${tok.tag}>\n`);
        break;
      case "paragraph_open":
        if (!tok.hidden) {
          if (isTopLevel) {
            ensureSectionOpen();
            const nextInline = tokens[idx + 1];
            const blockAttrs = isStandaloneImageInline(nextInline)
              ? nextFigureAttrs()
              : allocateBlockAttrs(paragraphBlockLabel(nextInline));
            parts.push(`<p${blockAttrs}>`);
          } else {
            parts.push("<p>");
          }
        }
        break;
      case "paragraph_close":
        parts.push(tok.hidden ? "\n" : "</p>\n");
        break;
      case "blockquote_open":
        if (isTopLevel) {
          ensureSectionOpen();
          parts.push(`<blockquote${allocateBlockAttrs("Quote")}>\n`);
        } else {
          parts.push("<blockquote>\n");
        }
        break;
      case "blockquote_close":
        parts.push("</blockquote>\n");
        break;
      case "callout_open": {
        const kind = escapeHtml(tok.meta?.calloutType || "note");
        const title = tok.meta?.title ? ` data-callout-title="${escapeHtml(tok.meta.title)}"` : "";
        const label = tok.meta?.title
          ? `Callout: ${tok.meta.title}`
          : `Callout (${tok.meta?.calloutType || "note"})`;
        let blockAttrs = "";
        if (isTopLevel) {
          ensureSectionOpen();
          blockAttrs = allocateBlockAttrs(label);
        }
        parts.push(`<blockquote data-callout="${kind}"${title}${blockAttrs}>\n`);
        break;
      }
      case "callout_close":
        parts.push("</blockquote>\n");
        break;
      case "bullet_list_open": {
        let blockAttrs = "";
        if (isTopLevel) {
          ensureSectionOpen();
          blockAttrs = allocateBlockAttrs(tok.meta?.isTaskList ? "Checklist" : "List");
        }
        parts.push(
          tok.meta?.isTaskList
            ? `<ul data-task-list="true"${blockAttrs}>\n`
            : `<ul${blockAttrs}>\n`,
        );
        break;
      }
      case "bullet_list_close":
        parts.push("</ul>\n");
        break;
      case "ordered_list_open": {
        const start = Number(tok.attrGet("start") || 1);
        let blockAttrs = "";
        if (isTopLevel) {
          ensureSectionOpen();
          blockAttrs = allocateBlockAttrs("Numbered list");
        }
        parts.push(
          start !== 1 && Number.isFinite(start)
            ? `<ol start="${start}"${blockAttrs}>\n`
            : `<ol${blockAttrs}>\n`,
        );
        break;
      }
      case "ordered_list_close":
        parts.push("</ol>\n");
        break;
      case "list_item_open":
        if (tok.meta?.isTask) {
          parts.push(`<li data-task-checked="${tok.meta.checked ? "true" : "false"}">`);
        } else {
          parts.push("<li>");
        }
        break;
      case "list_item_close":
        parts.push("</li>\n");
        break;
      case "table_open": {
        let blockAttrs = "";
        if (isTopLevel) {
          ensureSectionOpen();
          blockAttrs = nextTableAttrs();
        }
        parts.push(`<table${blockAttrs}>\n`);
        break;
      }
      case "table_close":
        parts.push("</table>\n");
        break;
      case "thead_open":
        parts.push("<thead>\n");
        break;
      case "thead_close":
        parts.push("</thead>\n");
        break;
      case "tbody_open":
        parts.push("<tbody>\n");
        break;
      case "tbody_close":
        parts.push("</tbody>\n");
        break;
      case "tr_open":
        parts.push("<tr>");
        break;
      case "tr_close":
        parts.push("</tr>\n");
        break;
      case "th_open":
        parts.push(`<th${parseAlignAttr(tok)}>`);
        break;
      case "th_close":
        parts.push("</th>");
        break;
      case "td_open":
        parts.push(`<td${parseAlignAttr(tok)}>`);
        break;
      case "td_close":
        parts.push("</td>");
        break;
      case "hr":
        if (isTopLevel) ensureSectionOpen();
        parts.push("<hr>\n");
        break;
      case "fence": {
        const lang = (tok.info || "").trim().split(/\s+/)[0] || "";
        const code = tok.content.endsWith("\n") ? tok.content.slice(0, -1) : tok.content;
        if (isTopLevel) ensureSectionOpen();
        if (lang.toLowerCase() === "mermaid") {
          const blockIndex = ctx.mermaidBlocks.length;
          const tooLarge = code.length > MERMAID_CONFIG.maxTextSize;
          ctx.mermaidBlocks.push({
            index: blockIndex,
            source: code,
            renderSource: tooLarge ? "" : prepareMermaidSource(code),
            tooLarge,
          });
          const blockAttrs = isTopLevel ? nextDiagramAttrs() : "";
          parts.push(`<div data-mermaid-source="${blockIndex}"${blockAttrs}></div>\n`);
        } else {
          const componentResult = tryRenderVisualComponentFence(lang, code);
          if (componentResult?.ok) {
            ctx.componentsRendered.push(componentResult.kind);
            if (isTopLevel) {
              let blockAttrs;
              if (componentResult.kind === "figure") {
                blockAttrs = nextFigureAttrs();
              } else if (componentResult.kind === "comparison") {
                blockAttrs = nextTableAttrs();
              } else {
                blockAttrs = allocateBlockAttrs(componentResult.label);
              }
              parts.push(`<div${blockAttrs}>${componentResult.html}</div>\n`);
            } else {
              parts.push(`${componentResult.html}\n`);
            }
          } else if (componentResult) {
            const notice = formatRejectedComponentNotice(componentResult.kind, componentResult.error);
            ctx.componentsRejected.push({
              kind: componentResult.kind,
              error: componentResult.error,
              notice,
            });
            const langAttr = lang ? ` data-code-lang="${escapeHtml(lang)}"` : "";
            const blockAttrs = isTopLevel ? nextCodeAttrs() : "";
            parts.push(
              `<div data-vl-component-error="true"${blockAttrs}>` +
                `<p data-vl-part="notice">${escapeHtml(notice)}</p>` +
                `<pre${langAttr}><code${langAttr}>${escapeHtml(code)}</code></pre>` +
                `</div>\n`,
            );
          } else {
            const langAttr = lang ? ` data-code-lang="${escapeHtml(lang)}"` : "";
            const blockAttrs = isTopLevel ? nextCodeAttrs() : "";
            parts.push(`<pre${langAttr}${blockAttrs}><code${langAttr}>${escapeHtml(code)}</code></pre>\n`);
          }
        }
        break;
      }
      case "code_block": {
        const code = tok.content.endsWith("\n") ? tok.content.slice(0, -1) : tok.content;
        let blockAttrs = "";
        if (isTopLevel) {
          ensureSectionOpen();
          blockAttrs = nextCodeAttrs();
        }
        parts.push(`<pre${blockAttrs}><code>${escapeHtml(code)}</code></pre>\n`);
        break;
      }
      case "math_block": {
        const mathIdx = ctx.mathItems.length;
        ctx.mathItems.push({ mode: "block", tex: tok.content });
        if (isTopLevel) {
          ensureSectionOpen();
          parts.push(
            `<div${nextEquationAttrs()}><div data-math-mode="block" data-math-tex="${mathIdx}"></div></div>\n`,
          );
        } else {
          parts.push(`<div data-math-mode="block" data-math-tex="${mathIdx}"></div>\n`);
        }
        break;
      }
      case "footnote_def_open": {
        const id = tok.meta?.id || "1";
        const inlineTok = tokens[idx + 1];
        if (!seenFootnoteIds.has(id)) {
          seenFootnoteIds.add(id);
          const bodyHtml = inlineTok && inlineTok.type === "inline"
            ? renderInlineTokens(inlineTok.children, ctx)
            : "";
          footnotes.push({ id, bodyHtml });
        }
        idx += 2; // Skip inline + footnote_def_close on next increment.
        break;
      }
      case "inline":
        parts.push(renderInlineTokens(tok.children, ctx));
        break;
      case "html_block": {
        let blockAttrs = "";
        if (isTopLevel) {
          ensureSectionOpen();
          blockAttrs = allocateBlockAttrs("Text block");
        }
        parts.push(`<p${blockAttrs}>${escapeHtml(tok.content)}</p>\n`);
        break;
      }
      default:
        break;
    }
    idx += 1;
  }

  if (currentSection !== null) {
    parts.push("</section>\n");
  }

  if (codeBlockIds.length > 1) {
    codeBlockIds.forEach((id, i) => {
      ctx.blockLabels[id] = formatBlockLabel(`Code ${i + 1}`);
    });
  }
  if (diagramBlockIds.length > 1) {
    diagramBlockIds.forEach((id, i) => {
      ctx.blockLabels[id] = formatBlockLabel(`Diagram ${i + 1}`);
    });
  }

  if (footnotes.length > 0) {
    parts.push('<section data-footnotes="true"><ul>\n');
    for (const fn of footnotes) {
      const safeId = escapeHtml(fn.id);
      parts.push(`<li data-footnote-def="${safeId}"><span>[${safeId}]</span> ${fn.bodyHtml}</li>\n`);
    }
    parts.push("</ul></section>\n");
  }

  return parts.join("");
}

/**
 * Renders Markdown to strictly sanitized reader HTML, stripping leading YAML
 * front matter, grouping H2 sections with deterministic block markers, rendering
 * validated `ua-<component>` fences with trusted HTML, extracting TOC entries,
 * resolved wikilinks, Mermaid blocks, and hydrating KaTeX math (`trust: false`)
 * AFTER DOMPurify sanitization (C03, A2, A3).
 */
export function renderMarkdownToSafeHtml(
  markdown,
  {
    sourceSpace = "team",
    knownLinks = [],
    defaultLinkExists = true,
    dompurify = null,
    renderMath = true,
  } = {},
) {
  const bodyMarkdown = stripFrontMatter(markdown);
  const { tokens } = tokenizeMarkdown(bodyMarkdown, {});
  const toc = extractTocFromTokens(tokens);
  const ctx = {
    sourceSpace,
    knownLinksMap: buildKnownLinksMap(knownLinks),
    defaultLinkExists,
    wikilinks: [],
    mathItems: [],
    mermaidBlocks: [],
    sections: [],
    sectionTitles: Object.create(null),
    blockLabels: Object.create(null),
    componentsRendered: [],
    componentsRejected: [],
  };

  const unsanitizedHtml = renderTokensToHtml(tokens, ctx);
  let safeHtml = sanitizeMarkdownHtml(unsanitizedHtml, dompurify);

  if (renderMath && ctx.mathItems.length > 0) {
    safeHtml = safeHtml.replace(MATH_PLACEHOLDER_RE, (full, tag, mode, indexStr) => {
      const item = ctx.mathItems[Number(indexStr)];
      if (!item) return full;
      const katexHtml = renderMathToHtml(item.tex, { displayMode: mode === "block" });
      return `<${tag} data-math-mode="${mode}">${katexHtml}</${tag}>`;
    });
  }

  return {
    html: safeHtml,
    toc,
    sections: ctx.sections,
    sectionTitles: { ...ctx.sectionTitles },
    blockLabels: { ...ctx.blockLabels },
    wikilinks: ctx.wikilinks,
    mermaidBlocks: ctx.mermaidBlocks,
    mathBlocks: ctx.mathItems,
    componentsRendered: ctx.componentsRendered,
    componentsRejected: ctx.componentsRejected,
  };
}
