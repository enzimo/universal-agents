import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import DOMPurify from "dompurify";
import { renderMarkdownToSafeHtml } from "../markdown/reader.mjs";
import {
  isSavedAskPage,
  parseAskConversationFrontMatter,
  renderCoverSvg,
  stripFrontMatter,
} from "../visual_language/index.mjs";
import { formatEditorName, formatLocalTime } from "../workspace/preferences.mjs";
import {
  enhanceWikilinkSpans,
  highlightCodeBlocks,
  renderMermaidBlocks,
  resolveArticleHashTarget,
} from "../workspace/renderRuntime.mjs";
import { formatRefusalMessage } from "../workspace/proposals.mjs";
import { pageMark } from "../../../assistant_gateway/onboarding_web/assets/knowledge_page.mjs";
import { canMoveFocusFrom } from "../workspace/focus.mjs";
import { extractArticleSelection } from "../workspace/viewContext.mjs";
import { ReviewFlagList } from "./DiffBlock.jsx";

export function ArticleReader({
  page,
  titleRef = null,
  theme = "light",
  colorMode = "light",
  effectiveDesign = null,
  designOpen = false,
  askOpen = false,
  inContextSectionSlug = "",
  apiClient,
  previewCacheRef,
  onOpenPage,
  onCreateMissingPage,
  onEdit,
  onToggleDesign,
  onAskSection,
  onAskSelection,
  onSelectionCaptured,
  onBodyElementChange,
  onRenderedMeta,
  onOpenHistory,
  onArchive,
  onRestore,
  onRevertToShown,
  onMark,
  onRefresh,
  onOpenProposals,
  onNoteAdded,
  actionBusy,
  dompurify = DOMPurify,
}) {
  const bodyRef = useRef(null);
  const localTitleRef = useRef(null);
  const archiveBtnRef = useRef(null);
  const restoreBtnRef = useRef(null);
  const pendingStatusFocusRef = useRef(null);
  const [confirmArchive, setConfirmArchive] = useState(false);

  const setTitleNode = useCallback(
    node => {
      localTitleRef.current = node;
      if (typeof titleRef === "function") {
        titleRef(node);
      } else if (titleRef && typeof titleRef === "object") {
        titleRef.current = node;
      }
    },
    [titleRef],
  );
  const [confirmRevert, setConfirmRevert] = useState(false);
  const [selectionBar, setSelectionBar] = useState(null);

  // Add-note form state
  const [noteText, setNoteText] = useState("");
  const [noteBusy, setNoteBusy] = useState(false);
  const [noteError, setNoteError] = useState("");
  const [noteFlags, setNoteFlags] = useState([]);
  const [noteNeedsConfirm, setNoteNeedsConfirm] = useState(false);

  // Hover link preview state
  const [hoverCard, setHoverCard] = useState(null);
  const hoverAbortRef = useRef(null);
  const hoverTimerRef = useRef(null);
  const activePageKeyRef = useRef("");
  const mountedRef = useRef(true);
  activePageKeyRef.current = page ? `${page.space}/${page.page}` : "";

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  useEffect(() => {
    setConfirmArchive(false);
    setConfirmRevert(false);
    setNoteText("");
    setNoteBusy(false);
    setNoteError("");
    setNoteFlags([]);
    setNoteNeedsConfirm(false);
    setHoverCard(null);
    setSelectionBar(null);
  }, [page?.space, page?.page, page?.revision, page?.shown_revision]);

  // Restore keyboard focus to the replacement action button after Archive or Restore (#368, C02),
  // falling back to the article heading when no replacement button is rendered.
  useEffect(() => {
    const pending = pendingStatusFocusRef.current;
    if (!pending) return;
    const currentKey = page ? `${page.space}/${page.page}` : "";
    if (!currentKey || pending.pageKey !== currentKey) {
      pendingStatusFocusRef.current = null;
      return;
    }
    if (actionBusy) {
      pending.sawBusy = true;
      return;
    }
    if (page.status === pending.expectedStatus) {
      pendingStatusFocusRef.current = null;
      if (canMoveFocusFrom([archiveBtnRef.current, restoreBtnRef.current])) {
        const replacement =
          pending.expectedStatus === "archived"
            ? restoreBtnRef.current
            : archiveBtnRef.current;
        const target =
          replacement && replacement.isConnected && !replacement.disabled
            ? replacement
            : localTitleRef.current;
        target?.focus?.();
      }
      return;
    }
    if (pending.sawBusy) {
      pendingStatusFocusRef.current = null;
    }
  }, [page?.space, page?.page, page?.status, page?.revision, page?.shown_revision, actionBusy]);

  const isSavedAsk = Boolean(page && isSavedAskPage(page));
  const parsedAsk = useMemo(
    () =>
      isSavedAsk && page
        ? parseAskConversationFrontMatter(page.body || "")
        : { isSavedAsk: false, meta: null, error: null },
    [isSavedAsk, page],
  );

  const rendered = useMemo(() => {
    if (!page) {
      return { html: "", mermaidBlocks: [], sections: [], sectionTitles: {}, blockLabels: {} };
    }
    return renderMarkdownToSafeHtml(page.body || "", {
      sourceSpace: page.space || "team",
      knownLinks: Array.isArray(page.links) ? page.links : [],
      defaultLinkExists: true,
      dompurify,
    });
  }, [page, dompurify]);

  useEffect(() => {
    onRenderedMeta?.({
      sections: Array.isArray(rendered.sections) ? rendered.sections : [],
      sectionTitles: rendered.sectionTitles || {},
      blockLabels: rendered.blockLabels || {},
    });
  }, [rendered, onRenderedMeta]);

  useEffect(() => {
    onBodyElementChange?.(bodyRef.current);
    return () => onBodyElementChange?.(null);
  }, [onBodyElementChange, page?.space, page?.page, page?.revision, page?.shown_revision]);

  const coverSvg = useMemo(() => {
    if (!page || !effectiveDesign || !effectiveDesign.cover || effectiveDesign.cover === "none") {
      return "";
    }
    return renderCoverSvg(
      effectiveDesign.cover,
      effectiveDesign.accent,
      `${page.space || "team"}/${page.page || "home"}`,
      { dark: colorMode === "dark", width: 1200, height: 260 },
    );
  }, [page?.space, page?.page, effectiveDesign, colorMode]);

  useEffect(() => {
    const el = bodyRef.current;
    if (!el) return undefined;
    const ac = new AbortController();
    enhanceWikilinkSpans(el);
    highlightCodeBlocks(el, el.ownerDocument);
    renderMermaidBlocks(el, rendered.mermaidBlocks, {
      dompurify,
      signal: ac.signal,
      theme,
    }).catch(() => {});

    // Attach trusted Ask buttons as siblings next to section <h2> headings (F13:
    // never append inside <h2>, which would corrupt every heading's accessible name).
    const doc = el.ownerDocument;
    if (doc && typeof doc.createElement === "function") {
      for (const sec of el.querySelectorAll("section[data-kb-section]")) {
        const slug = sec.getAttribute("data-kb-section") || "";
        const heading = sec.querySelector(":scope > h2");
        if (
          !slug ||
          !heading ||
          sec.querySelector(":scope > .kb-section-heading-row .kb-section-ask-btn")
        ) {
          continue;
        }
        const headingText = heading.textContent?.trim() || slug;
        const row = doc.createElement("div");
        row.className = "kb-section-heading-row";
        heading.parentNode?.insertBefore(row, heading);
        row.appendChild(heading);
        const btn = doc.createElement("button");
        btn.type = "button";
        btn.className = "kb-section-ask-btn";
        btn.setAttribute("data-kb-section-ask", slug);
        btn.setAttribute("data-testid", `section-ask-btn-${slug}`);
        btn.setAttribute("aria-label", `Ask about ${headingText}`);
        btn.textContent = "Ask";
        row.appendChild(btn);
      }
    }

    return () => ac.abort();
  }, [rendered, theme, dompurify]);

  // Mark the section currently in context for the Ask window.
  useEffect(() => {
    const el = bodyRef.current;
    if (!el) return;
    for (const sec of el.querySelectorAll("section[data-kb-section]")) {
      const slug = sec.getAttribute("data-kb-section") || "";
      if (inContextSectionSlug && slug === inContextSectionSlug) {
        sec.setAttribute("data-kb-in-context", "true");
      } else {
        sec.removeAttribute("data-kb-in-context");
      }
    }
  }, [rendered, inContextSectionSlug]);

  useEffect(() => {
    if (askOpen) {
      setSelectionBar(null);
    }
  }, [askOpen]);

  function handleSelectionCheck() {
    const el = bodyRef.current;
    if (!el || typeof window === "undefined" || typeof window.getSelection !== "function") {
      return;
    }
    const sel = window.getSelection();
    const extracted = extractArticleSelection({ selection: sel, articleRoot: el });
    if (!extracted) {
      setSelectionBar(null);
      return;
    }
    if (askOpen) {
      onSelectionCaptured?.(extracted);
      setSelectionBar(null);
      return;
    }
    const rect = extracted.range?.getBoundingClientRect?.();
    if (!rect || (rect.width === 0 && rect.height === 0)) {
      setSelectionBar(null);
      return;
    }
    const left = Math.min(
      Math.max(12, rect.left + rect.width / 2),
      Math.max(12, window.innerWidth - 110),
    );
    const top = Math.max(12, rect.top - 44);
    setSelectionBar({ top, left, extracted });
  }

  useEffect(() => {
    return () => {
      if (hoverTimerRef.current) clearTimeout(hoverTimerRef.current);
      hoverAbortRef.current?.abort();
    };
  }, []);

  if (!page) return null;

  const isArchived = page.status === "archived";
  const mark = pageMark(page);
  const isHistorical = Number(page.shown_revision || 0) > 0 && Number(page.shown_revision) !== Number(page.revision);

  function cancelHover() {
    if (hoverTimerRef.current) {
      clearTimeout(hoverTimerRef.current);
      hoverTimerRef.current = null;
    }
    hoverAbortRef.current?.abort();
    hoverAbortRef.current = null;
  }

  function startHoverPreview(el) {
    const targetSpace = el.getAttribute("data-wikilink-space") || page.space || "team";
    const targetSlug = el.getAttribute("data-wikilink-slug") || "";
    const exists = el.getAttribute("data-wikilink-exists") !== "false";
    if (!targetSlug || !exists) return;

    const rect = el.getBoundingClientRect();
    const pos = {
      top: Math.min(window.innerHeight - 180, Math.max(12, rect.bottom + 8)),
      left: Math.min(window.innerWidth - 340, Math.max(12, rect.left)),
    };

    cancelHover();
    const cacheKey = `${targetSpace}/${targetSlug}`;
    const cached = previewCacheRef.current?.get(cacheKey);
    if (cached) {
      setHoverCard({ ...pos, loading: false, page: cached });
      return;
    }

    hoverTimerRef.current = setTimeout(async () => {
      setHoverCard({ ...pos, loading: true, slug: targetSlug });
      const ac = new AbortController();
      hoverAbortRef.current = ac;
      try {
        const res = await apiClient.readPage(targetSpace, targetSlug, { signal: ac.signal });
        if (ac.signal.aborted) return;
        const previewPage = res?.page || null;
        if (previewPage) {
          previewCacheRef.current?.set(cacheKey, previewPage);
          setHoverCard({ ...pos, loading: false, page: previewPage });
        } else {
          setHoverCard(null);
        }
      } catch {
        if (!ac.signal.aborted) setHoverCard(null);
      }
    }, 180);
  }

  function activateWikilink(wikiEl) {
    cancelHover();
    setHoverCard(null);
    const targetSpace = wikiEl.getAttribute("data-wikilink-space") || page.space || "team";
    const targetSlug = wikiEl.getAttribute("data-wikilink-slug") || "";
    const exists = wikiEl.getAttribute("data-wikilink-exists") !== "false";
    if (!targetSlug) return;
    if (exists) {
      onOpenPage(targetSpace, targetSlug);
    } else {
      onCreateMissingPage(targetSpace, targetSlug);
    }
  }

  function handleBodyClick(event) {
    if (!bodyRef.current) return;
    const askBtn = event.target?.closest?.("[data-kb-section-ask]");
    if (askBtn) {
      event.preventDefault();
      event.stopPropagation();
      const slug = askBtn.getAttribute("data-kb-section-ask") || "";
      if (slug) onAskSection?.(slug);
      return;
    }

    const wikiEl = event.target?.closest?.("[data-wikilink-slug]");
    if (wikiEl) {
      event.preventDefault();
      activateWikilink(wikiEl);
      return;
    }

    const anchor = event.target?.closest?.("a");
    if (!anchor) return;
    const resolved = resolveArticleHashTarget(bodyRef.current, anchor);
    if (resolved?.element) {
      event.preventDefault();
      resolved.element.scrollIntoView({ behavior: "smooth", block: "start" });
    }
  }

  function handleBodyKeyDown(event) {
    if (event.key !== "Enter" && event.key !== " ") return;
    const wikiEl = event.target?.closest?.("[data-wikilink-slug]");
    if (wikiEl) {
      event.preventDefault();
      activateWikilink(wikiEl);
    }
  }

  function handleBodyMouseOver(event) {
    const wikiEl = event.target?.closest?.("[data-wikilink-slug]");
    if (!wikiEl) return;
    if (wikiEl.getAttribute("data-wikilink-exists") === "true") {
      startHoverPreview(wikiEl);
    }
  }

  function handleBodyMouseOut(event) {
    const wikiEl = event.target?.closest?.("[data-wikilink-slug]");
    if (!wikiEl) return;
    cancelHover();
    setHoverCard(null);
  }

  async function submitNote(confirmReview = false) {
    const trimmed = noteText.trim();
    if (!trimmed) return;
    const submittedKey = `${page.space}/${page.page}`;
    setNoteBusy(true);
    setNoteError("");
    try {
      const res = await apiClient.addNote(page.space, page.page, {
        note: trimmed,
        confirm_review: confirmReview,
      });
      if (!mountedRef.current || activePageKeyRef.current !== submittedKey) return;
      setNoteText("");
      setNoteFlags([]);
      setNoteNeedsConfirm(false);
      if (res?.page) onNoteAdded?.(res.page);
    } catch (err) {
      if (!mountedRef.current || activePageKeyRef.current !== submittedKey) return;
      const code = err?.code || "";
      const flags = err?.payload?.review_flags || err?.payload?.sensitive_flags || [];
      setNoteError(formatRefusalMessage(err, "The note was not added."));
      setNoteFlags(Array.isArray(flags) ? flags : []);
      setNoteNeedsConfirm(code === "review_required");
    } finally {
      if (mountedRef.current && activePageKeyRef.current === submittedKey) {
        setNoteBusy(false);
      }
    }
  }

  return (
    <article className="kb-article" data-testid="article-reader">
      {coverSvg ? (
        <div
          className="kb-article-cover"
          data-vl-cover={effectiveDesign.cover}
          data-testid="article-cover"
          aria-hidden="true"
          dangerouslySetInnerHTML={{ __html: coverSvg }}
        />
      ) : null}

      {page.redirected_from ? (
        <div className="kb-banner" role="status">
          <span>{page.redirected_from} was merged into this page.</span>
        </div>
      ) : null}

      {isSavedAsk ? (
        <div className="kb-banner kb-banner-saved-ask" role="status" data-testid="saved-ask-banner">
          <span>
            <strong>Saved Ask conversation</strong> — Read-only personal record. You can archive it or start a new Ask conversation about it.
          </span>
        </div>
      ) : null}

      {isArchived ? (
        <div className="kb-banner kb-banner-warn" role="status">
          <span>
            {isSavedAsk
              ? isHistorical
                ? "This saved Ask conversation is archived. View the current revision to restore it."
                : "This saved Ask conversation is archived. Restore it to return it to your active saved conversations (it stays read-only)."
              : isHistorical
                ? "This page is archived. View the current revision to restore it."
                : "This page is archived. Restore it to make edits again."}
          </span>
          {!isHistorical ? (
            <button
              ref={restoreBtnRef}
              type="button"
              className="kb-btn kb-btn-primary kb-btn-sm"
              disabled={actionBusy}
              aria-busy={actionBusy ? "true" : undefined}
              onClick={() => {
                pendingStatusFocusRef.current = {
                  expectedStatus: "active",
                  pageKey: `${page.space}/${page.page}`,
                  sawBusy: false,
                };
                onRestore();
              }}
              data-testid="restore-page-btn"
            >
              {actionBusy ? "Restoring…" : "Restore"}
            </button>
          ) : null}
        </div>
      ) : null}

      {isHistorical ? (
        <div className="kb-banner kb-banner-warn" role="status">
          <span>
            Viewing historical revision r{page.shown_revision} (current is r{page.revision}).
          </span>
          <div style={{ display: "flex", gap: 8 }}>
            <button
              type="button"
              className="kb-btn kb-btn-sm"
              onClick={() => onOpenPage(page.space, page.page, null)}
            >
              View current
            </button>
            {!isSavedAsk ? (
              <button
                type="button"
                className="kb-btn kb-btn-danger kb-btn-sm"
                disabled={actionBusy}
                onClick={() => {
                  if (!confirmRevert) {
                    setConfirmRevert(true);
                    return;
                  }
                  setConfirmRevert(false);
                  onRevertToShown(page.shown_revision);
                }}
              >
                {confirmRevert ? "Click again to revert" : "Revert to this revision"}
              </button>
            ) : null}
          </div>
        </div>
      ) : null}

      {page.frozen_until_utc ? (
        <div className="kb-banner kb-banner-warn" role="status">
          <span>
            Editing by agents is paused until {formatLocalTime(page.frozen_until_utc)}.
          </span>
        </div>
      ) : null}

      {Number(page.pending_contributions || 0) > 0 ? (
        <div className="kb-banner" role="status">
          <span>
            {page.pending_contributions} waiting proposal
            {page.pending_contributions === 1 ? "" : "s"} for this page.
          </span>
          <button type="button" className="kb-btn kb-btn-sm" onClick={onOpenProposals}>
            Review proposals
          </button>
        </div>
      ) : null}

      <header className="kb-article-header">
        <div className="kb-article-title-row">
          <h1 ref={setTitleNode} className="kb-article-title" tabIndex={-1} data-testid="article-title">
            {page.title || page.page}
          </h1>
          <div style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
            {!isSavedAsk && !isArchived && !isHistorical ? (
              <button
                type="button"
                className="kb-btn kb-btn-primary kb-btn-sm"
                onClick={onEdit}
                data-testid="edit-page-btn"
              >
                Edit
              </button>
            ) : null}
            {!isSavedAsk ? (
              <button
                type="button"
                className={`kb-btn kb-btn-sm${designOpen ? " is-active" : ""}`}
                aria-pressed={designOpen}
                onClick={onToggleDesign}
                data-testid="design-panel-btn"
              >
                Design
              </button>
            ) : null}
            <button
              type="button"
              className="kb-btn kb-btn-sm"
              onClick={onOpenHistory}
              data-testid="history-btn"
            >
              History & Diff
            </button>
            {!isArchived && !isHistorical ? (
              <button
                ref={archiveBtnRef}
                type="button"
                className={`kb-btn kb-btn-sm${confirmArchive ? " kb-btn-danger" : ""}`}
                disabled={actionBusy}
                aria-busy={actionBusy ? "true" : undefined}
                onClick={() => {
                  if (!confirmArchive) {
                    setConfirmArchive(true);
                    return;
                  }
                  setConfirmArchive(false);
                  pendingStatusFocusRef.current = {
                    expectedStatus: "archived",
                    pageKey: `${page.space}/${page.page}`,
                    sawBusy: false,
                  };
                  onArchive();
                }}
                data-testid="archive-page-btn"
              >
                {actionBusy ? "Archiving…" : confirmArchive ? "Confirm archive" : "Archive"}
              </button>
            ) : null}
            <button type="button" className="kb-btn kb-btn-sm" onClick={onRefresh}>
              Refresh
            </button>
          </div>
        </div>

        {page.summary ? (
          <p className="kb-brand-sub" style={{ margin: "8px 0 0", fontSize: "0.96rem" }}>
            {page.summary}
          </p>
        ) : null}

        <div className="kb-article-meta">
          <span>{page.space === "personal" ? "Personal" : "Team"}</span>
          {page.topic_path ? (
            <>
              <span>·</span>
              <span data-testid="article-topic-path">{page.topic_path}</span>
            </>
          ) : null}
          <span>·</span>
          <span>{page.page_type || "reference"}</span>
          <span>·</span>
          <span>r{page.shown_revision || page.revision}</span>
          <span>·</span>
          <span>Updated by {formatEditorName(page.last_editor)}</span>
          <span>·</span>
          <span>{formatLocalTime(page.updated_at_utc)}</span>
        </div>

        {mark ? (
          <div className="kb-mark-row" data-testid="page-mark">
            <span className={`kb-mark${mark.sensitive ? " is-sensitive" : ""}`}>{mark.label}</span>
            {!isArchived && !isHistorical
              ? mark.choices.map(choice => (
                  <button
                    key={choice.sensitivity}
                    type="button"
                    className="kb-btn kb-btn-sm"
                    disabled={actionBusy}
                    onClick={() => onMark(choice)}
                    data-testid={`mark-${choice.sensitivity}-btn`}
                  >
                    {choice.label}
                  </button>
                ))
              : null}
          </div>
        ) : null}

        {Array.isArray(page.tags) && page.tags.length > 0 ? (
          <div className="kb-tag-list">
            {page.tags.map(tag => (
              <span key={tag} className="kb-tag">
                #{tag}
              </span>
            ))}
          </div>
        ) : null}
      </header>

      {isSavedAsk ? (
        <section
          className="kb-saved-ask-panel"
          aria-label="Saved Ask conversation details"
          data-testid="saved-ask-meta-panel"
        >
          {parsedAsk.meta ? (
            <dl className="kb-saved-ask-meta-grid">
              {(parsedAsk.meta.startedAt || parsedAsk.meta.endedAt) ? (
                <div className="kb-saved-ask-meta-row">
                  <dt>Conversation time</dt>
                  <dd>
                    {parsedAsk.meta.startedAt ? (
                      <time dateTime={parsedAsk.meta.startedAt}>
                        {formatLocalTime(parsedAsk.meta.startedAt)}
                      </time>
                    ) : null}
                    {parsedAsk.meta.startedAt &&
                    parsedAsk.meta.endedAt &&
                    formatLocalTime(parsedAsk.meta.startedAt) !==
                      formatLocalTime(parsedAsk.meta.endedAt) ? (
                      <>
                        {" — "}
                        <time dateTime={parsedAsk.meta.endedAt}>
                          {formatLocalTime(parsedAsk.meta.endedAt)}
                        </time>
                      </>
                    ) : !parsedAsk.meta.startedAt && parsedAsk.meta.endedAt ? (
                      <time dateTime={parsedAsk.meta.endedAt}>
                        {formatLocalTime(parsedAsk.meta.endedAt)}
                      </time>
                    ) : null}
                  </dd>
                </div>
              ) : null}

              {parsedAsk.meta.messageCount ? (
                <div className="kb-saved-ask-meta-row">
                  <dt>Messages</dt>
                  <dd>
                    {parsedAsk.meta.messageCount}{" "}
                    {parsedAsk.meta.messageCount === 1 ? "message" : "messages"}
                  </dd>
                </div>
              ) : null}

              {parsedAsk.meta.lastPage ? (
                <div className="kb-saved-ask-meta-row">
                  <dt>Most recent page</dt>
                  <dd>
                    <button
                      type="button"
                      className="kb-saved-ask-link-chip"
                      data-testid="saved-ask-last-page-link"
                      onClick={() =>
                        onOpenPage(parsedAsk.meta.lastPage.space, parsedAsk.meta.lastPage.page)
                      }
                    >
                      {parsedAsk.meta.lastPage.title}
                      <span className="kb-saved-ask-link-rev">
                        r{parsedAsk.meta.lastPage.revision}
                      </span>
                    </button>
                  </dd>
                </div>
              ) : null}

              {parsedAsk.meta.pages.length > 0 ? (
                <div className="kb-saved-ask-meta-row">
                  <dt>Pages asked from</dt>
                  <dd className="kb-saved-ask-chip-list">
                    {parsedAsk.meta.pages.map(item => (
                      <button
                        key={item.ref}
                        type="button"
                        className="kb-saved-ask-link-chip"
                        data-testid="saved-ask-page-link"
                        onClick={() => onOpenPage(item.space, item.page)}
                      >
                        {item.ref}
                      </button>
                    ))}
                    {parsedAsk.meta.pagesOmitted > 0 ? (
                      <span className="kb-brand-sub">
                        +{parsedAsk.meta.pagesOmitted} more
                      </span>
                    ) : null}
                  </dd>
                </div>
              ) : null}

              {parsedAsk.meta.proposals.length > 0 ? (
                <div className="kb-saved-ask-meta-row">
                  <dt>Proposals created</dt>
                  <dd className="kb-saved-ask-chip-list">
                    {parsedAsk.meta.proposals.map(prop => (
                      <button
                        key={prop.id}
                        type="button"
                        className="kb-saved-ask-link-chip"
                        data-testid="saved-ask-proposal-link"
                        onClick={() =>
                          prop.page
                            ? onOpenPage(prop.page.space, prop.page.page)
                            : onOpenProposals?.()
                        }
                      >
                        {prop.title || prop.id}
                        {prop.page ? (
                          <span className="kb-saved-ask-link-rev">{prop.page.ref}</span>
                        ) : null}
                      </button>
                    ))}
                    {parsedAsk.meta.proposalsOmitted > 0 ? (
                      <span className="kb-brand-sub">
                        +{parsedAsk.meta.proposalsOmitted} more
                      </span>
                    ) : null}
                  </dd>
                </div>
              ) : null}

              {parsedAsk.meta.threadName ? (
                <div className="kb-saved-ask-meta-row">
                  <dt>Web Chat thread</dt>
                  <dd>{parsedAsk.meta.threadName}</dd>
                </div>
              ) : null}

              {parsedAsk.meta.part && parsedAsk.meta.partCount ? (
                <div className="kb-saved-ask-meta-row">
                  <dt>Parts</dt>
                  <dd className="kb-saved-ask-chip-list">
                    <span data-testid="saved-ask-part-label">
                      Part {parsedAsk.meta.part} of {parsedAsk.meta.partCount}
                    </span>
                    {parsedAsk.meta.previousPart ? (
                      <button
                        type="button"
                        className="kb-btn kb-btn-sm"
                        data-testid="saved-ask-prev-part"
                        onClick={() =>
                          onOpenPage(
                            parsedAsk.meta.previousPart.space,
                            parsedAsk.meta.previousPart.page,
                          )
                        }
                      >
                        ← Previous part
                      </button>
                    ) : null}
                    {parsedAsk.meta.nextPart ? (
                      <button
                        type="button"
                        className="kb-btn kb-btn-sm"
                        data-testid="saved-ask-next-part"
                        onClick={() =>
                          onOpenPage(parsedAsk.meta.nextPart.space, parsedAsk.meta.nextPart.page)
                        }
                      >
                        Next part →
                      </button>
                    ) : null}
                  </dd>
                </div>
              ) : null}
            </dl>
          ) : (
            <p className="kb-brand-sub" style={{ margin: 0 }}>
              Some conversation details could not be read; this saved conversation remains read-only.
            </p>
          )}
        </section>
      ) : null}

      <div
        ref={bodyRef}
        className="kb-article-body"
        data-testid="article-body"
        onClick={handleBodyClick}
        onKeyDown={handleBodyKeyDown}
        onKeyUp={handleSelectionCheck}
        onMouseUp={handleSelectionCheck}
        onMouseOver={handleBodyMouseOver}
        onMouseOut={handleBodyMouseOut}
        dangerouslySetInnerHTML={{ __html: rendered.html }}
      />

      {selectionBar ? (
        <div
          className="kb-sel-bar"
          style={{ top: selectionBar.top, left: selectionBar.left }}
          role="toolbar"
          aria-label="Selection actions"
          data-testid="selection-ask-bar"
        >
          <button
            type="button"
            className="kb-sel-ask-btn"
            data-testid="selection-ask-btn"
            onMouseDown={e => e.preventDefault()}
            onClick={() => {
              const captured = selectionBar.extracted;
              setSelectionBar(null);
              onAskSelection?.(captured);
            }}
          >
            Ask about this <kbd>⌘J</kbd>
          </button>
        </div>
      ) : null}

      {hoverCard ? (
        <div
          className="kb-hover-card"
          style={{ top: hoverCard.top, left: hoverCard.left }}
          role="tooltip"
          data-testid="hover-preview-card"
        >
          {hoverCard.loading ? (
            <div className="kb-brand-sub">Loading preview…</div>
          ) : (
            <>
              <div className="kb-hover-title">{hoverCard.page.title}</div>
              {hoverCard.page.summary ? (
                <div className="kb-hover-summary">{hoverCard.page.summary}</div>
              ) : null}
              <div className="kb-brand-sub">
                {(() => {
                  const previewBody = stripFrontMatter(hoverCard.page.body || "").trim();
                  return `${previewBody.slice(0, 160)}${previewBody.length > 160 ? "…" : ""}`;
                })()}
              </div>
            </>
          )}
        </div>
      ) : null}

      <section className="kb-section" aria-label="Backlinks">
        <h2 style={{ fontSize: "1.05rem", margin: "0 0 10px" }}>
          Linked from ({Array.isArray(page.backlinks) ? page.backlinks.length : 0})
        </h2>
        {Array.isArray(page.backlinks) && page.backlinks.length > 0 ? (
          <div style={{ display: "flex", flexWrap: "wrap", gap: 8 }}>
            {page.backlinks.map(bl => (
              <button
                key={`${bl.space}/${bl.page}`}
                type="button"
                className="kb-btn kb-btn-sm"
                onClick={() => onOpenPage(bl.space, bl.page)}
              >
                {bl.title || bl.page}
              </button>
            ))}
          </div>
        ) : (
          <p className="kb-brand-sub">No other pages link here yet.</p>
        )}
      </section>

      {(!isSavedAsk || (Array.isArray(page.open_notes) && page.open_notes.length > 0)) ? (
      <section className="kb-section" aria-label="Open notes">
        <h2 style={{ fontSize: "1.05rem", margin: "0 0 10px" }}>
          Open notes ({Array.isArray(page.open_notes) ? page.open_notes.length : 0})
        </h2>
        {Array.isArray(page.open_notes) && page.open_notes.length > 0 ? (
          page.open_notes.map(note => (
            <div key={note.note_id} className="kb-card">
              <div style={{ whiteSpace: "pre-wrap" }}>{note.body}</div>
              <div className="kb-brand-sub" style={{ marginTop: 6 }}>
                {formatEditorName(note.editor)} · {formatLocalTime(note.created_at_utc)}
              </div>
            </div>
          ))
        ) : (
          <p className="kb-brand-sub">No open notes on this page.</p>
        )}

        {!isSavedAsk && !isArchived && !isHistorical ? (
          <form
            style={{ marginTop: 12, display: "flex", flexDirection: "column", gap: 8 }}
            onSubmit={e => {
              e.preventDefault();
              submitNote(false);
            }}
          >
            {noteError ? (
              <div className="kb-banner kb-banner-error" role="alert">
                <div>
                  <div>{noteError}</div>
                  <ReviewFlagList flags={noteFlags} />
                </div>
                {noteNeedsConfirm ? (
                  <button
                    type="button"
                    className="kb-btn kb-btn-danger kb-btn-sm"
                    disabled={noteBusy}
                    onClick={() => submitNote(true)}
                  >
                    Save note anyway
                  </button>
                ) : null}
              </div>
            ) : null}
            <label htmlFor="kb-add-note-input" className="kb-brand-sub">
              Add an open note
            </label>
            <input
              id="kb-add-note-input"
              type="text"
              className="kb-input"
              placeholder="Leave a follow-up note for the team or agents…"
              value={noteText}
              onChange={e => setNoteText(e.target.value)}
            />
            <div>
              <button
                type="submit"
                className="kb-btn kb-btn-sm"
                disabled={noteBusy || !noteText.trim()}
              >
                {noteBusy ? "Adding…" : "Add note"}
              </button>
            </div>
          </form>
        ) : null}
      </section>
      ) : null}
    </article>
  );
}
