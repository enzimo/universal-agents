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

import { tokenizeMarkdown } from "./parser.mjs";
import {
  MERMAID_CONFIG,
  prepareMermaidSource,
  renderMathToHtml,
  sanitizeMarkdownHtml,
} from "./sanitizer.mjs";
import { extractTocFromTokens } from "./toc.mjs";
import { LINK_REL, isExternalHttpHref, isSafeImageSrc, isSafeLinkHref } from "./urls.mjs";
import { parseWikilinkParts } from "./wikilinks.mjs";

const ALIGN_STYLE_RE = /text-align\s*:\s*(left|center|right)/i;
const MATH_PLACEHOLDER_RE = /<(span|div) data-math-mode="(inline|block)" data-math-tex="(\d+)"><\/\1>/g;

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
  let idx = 0;

  while (idx < tokens.length) {
    const tok = tokens[idx];
    switch (tok.type) {
      case "heading_open": {
        const slug = tok.meta?.headingSlug || "";
        const slugAttr = slug ? ` data-heading-slug="${escapeHtml(slug)}"` : "";
        parts.push(`<${tok.tag}${slugAttr}>`);
        break;
      }
      case "heading_close":
        parts.push(`</${tok.tag}>\n`);
        break;
      case "paragraph_open":
        if (!tok.hidden) parts.push("<p>");
        break;
      case "paragraph_close":
        parts.push(tok.hidden ? "\n" : "</p>\n");
        break;
      case "blockquote_open":
        parts.push("<blockquote>\n");
        break;
      case "blockquote_close":
        parts.push("</blockquote>\n");
        break;
      case "callout_open": {
        const kind = escapeHtml(tok.meta?.calloutType || "note");
        const title = tok.meta?.title ? ` data-callout-title="${escapeHtml(tok.meta.title)}"` : "";
        parts.push(`<blockquote data-callout="${kind}"${title}>\n`);
        break;
      }
      case "callout_close":
        parts.push("</blockquote>\n");
        break;
      case "bullet_list_open":
        parts.push(tok.meta?.isTaskList ? '<ul data-task-list="true">\n' : "<ul>\n");
        break;
      case "bullet_list_close":
        parts.push("</ul>\n");
        break;
      case "ordered_list_open": {
        const start = Number(tok.attrGet("start") || 1);
        parts.push(start !== 1 && Number.isFinite(start) ? `<ol start="${start}">\n` : "<ol>\n");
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
      case "table_open":
        parts.push("<table>\n");
        break;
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
        parts.push("<hr>\n");
        break;
      case "fence": {
        const lang = (tok.info || "").trim().split(/\s+/)[0] || "";
        const code = tok.content.endsWith("\n") ? tok.content.slice(0, -1) : tok.content;
        if (lang.toLowerCase() === "mermaid") {
          const blockIndex = ctx.mermaidBlocks.length;
          const tooLarge = code.length > MERMAID_CONFIG.maxTextSize;
          ctx.mermaidBlocks.push({
            index: blockIndex,
            source: code,
            renderSource: tooLarge ? "" : prepareMermaidSource(code),
            tooLarge,
          });
          parts.push(`<div data-mermaid-source="${blockIndex}"></div>\n`);
        } else {
          const langAttr = lang ? ` data-code-lang="${escapeHtml(lang)}"` : "";
          parts.push(`<pre${langAttr}><code${langAttr}>${escapeHtml(code)}</code></pre>\n`);
        }
        break;
      }
      case "code_block": {
        const code = tok.content.endsWith("\n") ? tok.content.slice(0, -1) : tok.content;
        parts.push(`<pre><code>${escapeHtml(code)}</code></pre>\n`);
        break;
      }
      case "math_block": {
        const mathIdx = ctx.mathItems.length;
        ctx.mathItems.push({ mode: "block", tex: tok.content });
        parts.push(`<div data-math-mode="block" data-math-tex="${mathIdx}"></div>\n`);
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
      case "html_block":
        parts.push(`<p>${escapeHtml(tok.content)}</p>\n`);
        break;
      default:
        break;
    }
    idx += 1;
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
 * Renders Markdown to strictly sanitized reader HTML, extracting TOC entries,
 * resolved wikilinks, Mermaid blocks (with safe render copies), and hydrated
 * KaTeX math (`trust: false`) inserted AFTER DOMPurify sanitization (C03).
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
  const { tokens } = tokenizeMarkdown(markdown, {});
  const toc = extractTocFromTokens(tokens);
  const ctx = {
    sourceSpace,
    knownLinksMap: buildKnownLinksMap(knownLinks),
    defaultLinkExists,
    wikilinks: [],
    mathItems: [],
    mermaidBlocks: [],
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
    wikilinks: ctx.wikilinks,
    mermaidBlocks: ctx.mermaidBlocks,
    mathBlocks: ctx.mathItems,
  };
}
