/**
 * `/knowledge` Ask view-context tracking, Protocol 1.4 `knowledge_view` payload
 * assembly, CSS Custom Highlight API management, and current-page citation
 * resolution (A4, A5, A6, C12, C46).
 */

import {
  BLOCK_ID_RE,
  KNOWLEDGE_VIEW_LIMITS,
  PAGE_REF_RE,
  SECTION_SLUG_RE,
  countCodePoints,
  normalizeSelectionText,
  shortenSingleLine,
} from "./knowledgeViewLimits.mjs";

export const ASK_HIGHLIGHT_NAME = "askctx";
const ACTIVE_SECTION_OFFSET_PX = 140;
const SCROLL_BOTTOM_EPSILON_PX = 4;
const MIN_QUOTE_FALLBACK_CHARS = 12;
const DEFAULT_VIEWPORT_HEIGHT_PX = 800;

/**
 * Returns true when a scrollable container (window or inner scroll box) has
 * actually scrolled (`scrollTop > 0` and `scrollHeight > clientHeight`) and
 * sits at or within `epsilonPx` of its bottom edge. Non-scrollable pages stay
 * false so the top section remains active on initial load.
 */
export function isScrolledToBottom({
  scrollTop = 0,
  clientHeight = 0,
  scrollHeight = 0,
  epsilonPx = SCROLL_BOTTOM_EPSILON_PX,
} = {}) {
  const top = Number(scrollTop);
  const height = Number(clientHeight);
  const total = Number(scrollHeight);
  const eps = Math.max(0, Number(epsilonPx) || 0);
  if (!Number.isFinite(top) || !Number.isFinite(height) || !Number.isFinite(total)) {
    return false;
  }
  if (height <= 0 || total <= height || top <= 0) {
    return false;
  }
  return top + height >= total - eps;
}

/**
 * Intersects a container element's viewport-relative bounding rect with the
 * visible browser viewport `[0, viewportHeight]`.
 *
 * `.kb-canvas` grows with the document rather than scrolling internally, so
 * its raw `getBoundingClientRect()` moves upward with `window.scrollY` right
 * alongside its child `<section>` elements. Clamping to `[0, viewportHeight]`
 * keeps section and visible-block measurements anchored to what is actually
 * on screen while preserving any inner scroll container that fits inside the
 * viewport.
 */
export function resolveVisibleContainerRect(
  containerRect,
  viewportHeight = DEFAULT_VIEWPORT_HEIGHT_PX,
) {
  const numericVh = Number(viewportHeight);
  const vh =
    Number.isFinite(numericVh) && numericVh > 0
      ? numericVh
      : DEFAULT_VIEWPORT_HEIGHT_PX;
  if (!containerRect || typeof containerRect !== "object") {
    return { top: 0, bottom: vh };
  }
  const rawTop = Number(containerRect.top);
  const rawBottom = Number(containerRect.bottom);
  if (!Number.isFinite(rawTop) || !Number.isFinite(rawBottom)) {
    return { top: 0, bottom: vh };
  }
  const top = Math.min(vh, Math.max(0, rawTop));
  const bottom = Math.max(top, Math.min(vh, rawBottom));
  return { top, bottom };
}

/**
 * Resolves the active section slug using the approved demo precedence:
 * 1. Explicitly pinned section (if still on the page)
 * 2. Section containing the active selection (if still on the page)
 * 3. Section at the top of the reading viewport
 * 4. First section on the page ("overview" fallback)
 */
export function computeActiveSection({
  sections = [],
  sectionElements = [],
  containerRect = null,
  pinnedSlug = "",
  selectionSectionSlug = "",
  offsetPx = ACTIVE_SECTION_OFFSET_PX,
  atScrollBottom = false,
} = {}) {
  const knownSlugs = new Set();
  for (const sec of sections) {
    if (sec?.slug) knownSlugs.add(sec.slug);
  }
  for (const el of sectionElements) {
    const slug = el?.getAttribute?.("data-kb-section") || "";
    if (slug) knownSlugs.add(slug);
  }

  if (pinnedSlug && knownSlugs.has(pinnedSlug)) {
    return pinnedSlug;
  }
  if (selectionSectionSlug && knownSlugs.has(selectionSectionSlug)) {
    return selectionSectionSlug;
  }

  if (sectionElements.length > 0 && containerRect) {
    const topBound = Number(containerRect.top || 0);
    const bottomBound = Number(containerRect.bottom || 0);
    const threshold = topBound + offsetPx;
    let active = sectionElements[0]?.getAttribute?.("data-kb-section") || "";
    let lastInViewport = "";
    for (const el of sectionElements) {
      const slug = el?.getAttribute?.("data-kb-section") || "";
      if (!slug || typeof el.getBoundingClientRect !== "function") continue;
      const rect = el.getBoundingClientRect();
      if (rect.top <= threshold) {
        active = slug;
      }
      if (atScrollBottom && rect.top >= topBound && rect.top < bottomBound) {
        lastInViewport = slug;
      }
    }
    if (atScrollBottom && lastInViewport) return lastInViewport;
    if (active) return active;
  }

  return sections[0]?.slug || "overview";
}

/**
 * Collects up to `KNOWLEDGE_VIEW_LIMITS.maxBlocks` (20) readable blocks inside
 * `sectionElement` that currently intersect `containerRect`, looking up exact
 * unrewritten plain-text labels from `blockLabels` (C46).
 */
export function collectVisibleBlocksInSection({
  sectionElement,
  containerRect,
  blockLabels = {},
  maxBlocks = KNOWLEDGE_VIEW_LIMITS.maxBlocks,
} = {}) {
  if (!sectionElement || !containerRect || typeof sectionElement.querySelectorAll !== "function") {
    return [];
  }
  const limit = Math.min(
    KNOWLEDGE_VIEW_LIMITS.maxBlocks,
    Math.max(1, Math.floor(Number(maxBlocks) || KNOWLEDGE_VIEW_LIMITS.maxBlocks)),
  );
  const topBound = Number(containerRect.top ?? 0);
  const bottomBound = Number(containerRect.bottom ?? 0);
  if (bottomBound <= topBound) {
    return [];
  }
  const nodes = sectionElement.querySelectorAll("[data-kb-block-id]");
  const results = [];
  const seen = new Set();

  for (const el of nodes) {
    if (results.length >= limit) break;
    const id = String(el.getAttribute?.("data-kb-block-id") || "").trim();
    if (!id || seen.has(id) || !BLOCK_ID_RE.test(id)) continue;
    if (typeof el.getBoundingClientRect !== "function") continue;
    const rect = el.getBoundingClientRect();
    const hasArea = (rect.height || 0) > 0 || (rect.width || 0) > 0;
    if (!hasArea) continue;
    if (rect.bottom <= topBound || rect.top >= bottomBound) continue;

    seen.add(id);
    const mappedLabel = Object.prototype.hasOwnProperty.call(blockLabels, id)
      ? blockLabels[id]
      : "";
    const label = shortenSingleLine(
      mappedLabel || el.textContent || "",
      KNOWLEDGE_VIEW_LIMITS.blockLabelMaxChars,
      "Block",
    );
    results.push({ id, label });
  }

  return results;
}

function closestElement(node) {
  if (!node) return null;
  if (node.nodeType === 1) return node;
  return node.parentElement || null;
}

/**
 * Extracts and bounds a browser `Selection` inside `articleRoot`, preserving
 * its cloned `Range` for the CSS Custom Highlight API.
 */
export function extractArticleSelection({ selection, articleRoot } = {}) {
  if (!selection || !articleRoot || selection.isCollapsed || !selection.rangeCount) {
    return null;
  }
  const range = selection.getRangeAt(0);
  if (!range) return null;
  const startNode = range.startContainer;
  const endNode = range.endContainer;
  if (
    typeof articleRoot.contains === "function" &&
    (!articleRoot.contains(startNode) || !articleRoot.contains(endNode))
  ) {
    return null;
  }

  const normalized = normalizeSelectionText(selection.toString());
  if (!normalized) return null;

  const startEl = closestElement(startNode);
  const rawBlockId = startEl?.closest?.("[data-kb-block-id]")?.getAttribute?.("data-kb-block-id") || "";
  const rawSectionSlug =
    startEl?.closest?.("section[data-kb-section]")?.getAttribute?.("data-kb-section") || "";

  const blockId = rawBlockId && BLOCK_ID_RE.test(rawBlockId) ? rawBlockId : null;
  const sectionSlug =
    rawSectionSlug && SECTION_SLUG_RE.test(rawSectionSlug) ? rawSectionSlug : null;

  return {
    text: normalized.text,
    charCount: normalized.charCount,
    shortened: normalized.shortened,
    blockId,
    sectionSlug,
    range: typeof range.cloneRange === "function" ? range.cloneRange() : range,
  };
}

/**
 * Registers or clears the CSS Custom Highlight (`::highlight(askctx)`) for the
 * captured selection range so the passage remains visibly highlighted while the
 * person types in the Ask window.
 */
export function syncSelectionHighlight(
  range,
  { cssApi = globalThis.CSS, HighlightCtor = globalThis.Highlight } = {},
) {
  if (!cssApi || !cssApi.highlights) return false;
  if (!range) {
    try {
      cssApi.highlights.delete(ASK_HIGHLIGHT_NAME);
    } catch {
      // Ignore host implementations that throw on absent keys.
    }
    return false;
  }
  if (typeof HighlightCtor !== "function") return false;
  try {
    cssApi.highlights.set(ASK_HIGHLIGHT_NAME, new HighlightCtor(range));
    return true;
  } catch {
    return false;
  }
}

/**
 * Builds a Protocol 1.4 `knowledge_view` payload strictly conforming to
 * `contracts/messages/v1/schemas/common.schema.json#/$defs/knowledge_view` and
 * `custom_messages/contracts/knowledge_view_v1.py`.
 *
 * Returns `null` when sharing is turned off or the page reference/revision is
 * not valid.
 */
export function buildKnowledgeViewPayload({
  space,
  pageSlug,
  revision,
  title = "",
  shareView = true,
  activeSectionSlug = "",
  sectionTitles = {},
  sectionPinned = false,
  blocksInView = [],
  selection = null,
} = {}) {
  if (!shareView) return null;
  const normalizedSpace = String(space || "").trim().toLowerCase();
  const normalizedSlug = String(pageSlug || "").trim().toLowerCase();
  const pageRef = `${normalizedSpace}/${normalizedSlug}`;
  if (!PAGE_REF_RE.test(pageRef)) return null;

  const rev = Number(revision);
  if (
    !Number.isInteger(rev) ||
    rev < KNOWLEDGE_VIEW_LIMITS.revisionMin ||
    rev > KNOWLEDGE_VIEW_LIMITS.revisionMax
  ) {
    return null;
  }

  const payload = {
    page: pageRef,
    revision: rev,
  };

  const cleanTitle = shortenSingleLine(title, KNOWLEDGE_VIEW_LIMITS.titleMaxChars, "");
  if (cleanTitle) {
    payload.title = cleanTitle;
  }

  const cleanSectionSlug = String(activeSectionSlug || "").trim().toLowerCase();
  if (cleanSectionSlug && SECTION_SLUG_RE.test(cleanSectionSlug)) {
    payload.section_slug = cleanSectionSlug;
    const rawHeading =
      sectionTitles && Object.prototype.hasOwnProperty.call(sectionTitles, cleanSectionSlug)
        ? sectionTitles[cleanSectionSlug]
        : "";
    const cleanHeading = shortenSingleLine(
      rawHeading,
      KNOWLEDGE_VIEW_LIMITS.sectionHeadingMaxChars,
      "",
    );
    if (cleanHeading) {
      payload.section_heading = cleanHeading;
    }
    if (sectionPinned) {
      payload.section_pinned = true;
    }
  }

  if (Array.isArray(blocksInView) && blocksInView.length > 0) {
    const cleanBlocks = [];
    const seenIds = new Set();
    for (const block of blocksInView) {
      if (cleanBlocks.length >= KNOWLEDGE_VIEW_LIMITS.maxBlocks) break;
      if (!block || typeof block !== "object") continue;
      const id = String(block.id || "").trim();
      if (!id || seenIds.has(id) || !BLOCK_ID_RE.test(id)) continue;
      const label = shortenSingleLine(
        block.label,
        KNOWLEDGE_VIEW_LIMITS.blockLabelMaxChars,
        "",
      );
      if (!label) continue;
      seenIds.add(id);
      cleanBlocks.push({ id, label });
    }
    if (cleanBlocks.length > 0) {
      payload.blocks_in_view = cleanBlocks;
    }
  }

  if (selection && typeof selection === "object" && selection.text) {
    const normalized = normalizeSelectionText(selection.text);
    if (normalized) {
      const providedCount = Number(selection.charCount ?? selection.char_count ?? 0);
      const textCount = countCodePoints(normalized.text);
      const rawCharCount = Number.isInteger(providedCount) && providedCount >= textCount
        ? providedCount
        : normalized.charCount;
      const charCount = Math.min(
        KNOWLEDGE_VIEW_LIMITS.selectionCharCountMax,
        Math.max(textCount, rawCharCount),
      );
      const selPayload = {
        text: normalized.text,
        char_count: charCount,
        shortened: Boolean(selection.shortened || normalized.shortened || charCount > textCount),
      };
      const blockId = String(selection.blockId ?? selection.block_id ?? "").trim();
      if (blockId && BLOCK_ID_RE.test(blockId)) {
        selPayload.block_id = blockId;
      }
      payload.selection = selPayload;
    }
  }

  return payload;
}

function stripCodeForCitationScan(markdown) {
  return String(markdown ?? "")
    .replace(/```[\s\S]*?```/g, " ")
    .replace(/~~~[\s\S]*?~~~/g, " ")
    .replace(/`[^`\n]*`/g, " ");
}

function extractNearbyQuote(textAfterLink) {
  const snippet = String(textAfterLink || "").slice(0, 260);
  const match = /(?:^|[\s:(,—–-])["“]([^"”\n]{12,200})["”]/.exec(snippet);
  return match ? match[1].trim() : "";
}

const MARKDOWN_LINK_RE = /\[([^\]\n]{1,160})\]\(([^)\s]+)\)/g;

/**
 * Extracts knowledge-page citations from an agent reply:
 * - `/knowledge?space=<space>&page=<slug>#<fragment>` (matching TeamLead guidance)
 * - `#<fragment>` relative anchor links for the current page
 */
export function parseMessageCitations(
  markdownText,
  { currentSpace = "", currentPage = "" } = {},
) {
  const cleaned = stripCodeForCitationScan(markdownText);
  const activeSpace = String(currentSpace || "").trim().toLowerCase();
  const activePage = String(currentPage || "").trim().toLowerCase();
  const citations = [];
  const seen = new Set();

  MARKDOWN_LINK_RE.lastIndex = 0;
  let match;
  while ((match = MARKDOWN_LINK_RE.exec(cleaned)) !== null) {
    const label = match[1].trim();
    const rawHref = match[2].trim();
    if (!label || !rawHref) continue;
    const afterLink = cleaned.slice(match.index + match[0].length);
    const quoteText = extractNearbyQuote(afterLink);

    if (rawHref.startsWith("#") && rawHref.length > 1) {
      const fragment = decodeURIComponentSafe(rawHref.slice(1)).trim();
      if (!fragment) continue;
      const key = `current::${fragment}::${label}`;
      if (seen.has(key)) continue;
      seen.add(key);
      citations.push({
        kind: "current_page",
        label,
        space: activeSpace,
        page: activePage,
        fragment,
        href: rawHref,
        quoteText,
      });
      continue;
    }

    if (rawHref.startsWith("/knowledge")) {
      let parsedUrl;
      try {
        parsedUrl = new URL(rawHref, "https://local.invalid");
      } catch {
        continue;
      }
      if (parsedUrl.pathname !== "/knowledge") continue;
      const space = (parsedUrl.searchParams.get("space") || "").trim().toLowerCase();
      const page = (parsedUrl.searchParams.get("page") || "").trim().toLowerCase();
      const fragment = decodeURIComponentSafe((parsedUrl.hash || "").replace(/^#/, "")).trim();
      if (!space || !page) continue;
      const isCurrent = Boolean(activeSpace && activePage && space === activeSpace && page === activePage);
      if (isCurrent && !fragment && !quoteText) continue;
      const kind = isCurrent ? "current_page" : "other_page";
      const key = `${kind}:${space}/${page}#${fragment}::${label}`;
      if (seen.has(key)) continue;
      seen.add(key);
      citations.push({
        kind,
        label,
        space,
        page,
        fragment,
        href: rawHref,
        quoteText,
      });
    }
  }

  return citations;
}

function decodeURIComponentSafe(value) {
  try {
    return decodeURIComponent(value);
  } catch {
    return value;
  }
}

function normalizeForQuoteMatch(text) {
  return String(text ?? "")
    .replace(/\s+/g, " ")
    .trim()
    .toLowerCase();
}

/**
 * Resolves a current-page citation to a DOM element inside `articleRoot` using
 * safe attribute comparisons (never interpolating untrusted fragments into CSS
 * selectors).
 */
export function resolveCitationTarget(articleRoot, { fragment = "", quoteText = "" } = {}) {
  if (!articleRoot || typeof articleRoot.querySelectorAll !== "function") return null;
  const cleanFragment = String(fragment || "").trim();
  const cleanQuote = normalizeForQuoteMatch(quoteText);

  if (cleanFragment) {
    for (const el of articleRoot.querySelectorAll("[data-kb-block-id]")) {
      if (el.getAttribute("data-kb-block-id") === cleanFragment) {
        return el;
      }
    }
    const lowerFrag = cleanFragment.toLowerCase();
    for (const el of articleRoot.querySelectorAll("[data-heading-slug]")) {
      if (String(el.getAttribute("data-heading-slug") || "").toLowerCase() === lowerFrag) {
        return el;
      }
    }
    for (const el of articleRoot.querySelectorAll("section[data-kb-section]")) {
      if (String(el.getAttribute("data-kb-section") || "").toLowerCase() === lowerFrag) {
        return el;
      }
    }
  }

  if (cleanQuote.length >= MIN_QUOTE_FALLBACK_CHARS) {
    for (const el of articleRoot.querySelectorAll("[data-kb-block-id]")) {
      const blockText = normalizeForQuoteMatch(el.textContent || "");
      if (blockText && blockText.includes(cleanQuote)) {
        return el;
      }
    }
  }

  return null;
}
