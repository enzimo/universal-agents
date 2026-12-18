/**
 * Public exports for the Knowledge UI Markdown engine (codec, reader,
 * sanitizer, wikilinks, TOC, and visual diff).
 */

export {
  ALLOWED_LINK_SCHEMES,
  LINK_REL,
  isExternalHttpHref,
  isSafeImageSrc,
  isSafeLinkHref,
} from "./urls.mjs";

export {
  SLUG_MAX_CHARS,
  VALID_SPACES,
  WIKILINK_RE,
  escapeWikilinkPipesInLine,
  hasOddPrecedingBackslashes,
  matchWikilinkAt,
  parseWikilinkParts,
  slugify,
} from "./wikilinks.mjs";

export {
  CALLOUT_TYPES,
  MARKDOWN_MAX_NESTING,
  createMarkdownParser,
  extractWikilinks,
  findInlineMathEnd,
  markdownParser,
  matchInlineMathEnd,
  tokenizeMarkdown,
} from "./parser.mjs";

export {
  extractTocFromTokens,
  inlineTokenPlainText,
} from "./toc.mjs";

export {
  ALLOWED_HTML_ATTRS,
  ALLOWED_HTML_TAGS,
  ALLOWED_READER_DATA_ATTRS,
  FORBIDDEN_HTML_TAGS,
  MERMAID_CONFIG,
  prepareMermaidSource,
  renderMathToHtml,
  sanitizeHtml,
  sanitizeMarkdownHtml,
  sanitizeSvg,
} from "./sanitizer.mjs";

export {
  CodecSerializationError,
  KNOWN_BLOCK_TYPES,
  KNOWN_INLINE_TYPES,
  KNOWN_MARK_ATTRS,
  KNOWN_MARK_TYPES,
  KNOWN_NODE_ATTRS,
  checkVisualEditorFidelity,
  normalizeForFidelity,
  parseMarkdownToDoc,
  serializeDocChecked,
  serializeDocToMarkdown,
} from "./codec.mjs";

export {
  renderMarkdownToSafeHtml,
} from "./reader.mjs";

export {
  DIFF_LIMIT,
  WORD_DIFF_LIMIT,
  lineDiff,
  visualLineDiff,
  wordDiff,
} from "./diff.mjs";

import { stripFrontMatter } from "../visual_language/frontMatter.mjs";
import { tokenizeMarkdown } from "./parser.mjs";
import { extractTocFromTokens } from "./toc.mjs";

/**
 * Convenience helper extracting TOC entries directly from Markdown text,
 * stripping leading YAML front matter so `---` blocks never become headings.
 */
export function extractToc(markdown) {
  const { tokens } = tokenizeMarkdown(stripFrontMatter(markdown), {});
  return extractTocFromTokens(tokens);
}
