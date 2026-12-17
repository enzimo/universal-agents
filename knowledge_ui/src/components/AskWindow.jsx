import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import DOMPurify from "dompurify";
import { formatFailureMessage } from "../api/session.mjs";
import {
  ASK_QUICK_ACTIONS,
  clampFloatingWindowPosition,
  findNewPageProposals,
  formatSentStamp,
  mergeAskTimeline,
  renderAskMessageHtml,
  shouldKeepAskStreamOpen,
} from "../workspace/askState.mjs";
import { parseMessageCitations } from "../workspace/viewContext.mjs";

function generateRequestId() {
  if (typeof globalThis.crypto?.randomUUID === "function") {
    return `kb-ask-${globalThis.crypto.randomUUID()}`;
  }
  return `kb-ask-${Date.now()}-${Math.random().toString(36).slice(2, 10)}`;
}

function safeDecode(value) {
  try {
    return decodeURIComponent(value);
  } catch {
    return value;
  }
}

function getDocumentVisible() {
  if (typeof document === "undefined") return true;
  return document.visibilityState !== "hidden";
}

function AssistantMessageBody({
  content,
  currentSpace,
  currentPage,
  dompurify,
  onNavigateCitation,
  onOpenPage,
}) {
  const [missingNote, setMissingNote] = useState("");
  const html = useMemo(
    () => renderAskMessageHtml(content, { dompurify }),
    [content, dompurify],
  );
  const citations = useMemo(
    () => parseMessageCitations(content, { currentSpace, currentPage }),
    [content, currentSpace, currentPage],
  );

  function handleCitationClick(citation) {
    setMissingNote("");
    if (citation.kind === "current_page") {
      const found = onNavigateCitation?.(citation);
      if (found === false) {
        setMissingNote(`"${citation.label}" is not in this revision.`);
      }
      return;
    }
    onOpenPage?.(citation.space, citation.page, null, citation.fragment || "");
  }

  function handleRenderedLinkClick(event) {
    const anchor = event.target?.closest?.("a");
    if (!anchor) return;
    const href = String(anchor.getAttribute("href") || "").trim();
    if (!href) return;
    if (href.startsWith("#") && href.length > 1) {
      event.preventDefault();
      handleCitationClick({
        kind: "current_page",
        label: anchor.textContent?.trim() || href.slice(1),
        space: currentSpace,
        page: currentPage,
        fragment: safeDecode(href.slice(1)),
        href,
        quoteText: "",
      });
      return;
    }
    if (href.startsWith("/knowledge")) {
      try {
        const parsed = new URL(href, window.location.origin);
        const space = (parsed.searchParams.get("space") || "").trim().toLowerCase();
        const slug = (parsed.searchParams.get("page") || "").trim().toLowerCase();
        const fragment = (parsed.hash || "").replace(/^#/, "");
        if (space && slug) {
          event.preventDefault();
          const isCurrent = space === currentSpace && slug === currentPage;
          handleCitationClick({
            kind: isCurrent ? "current_page" : "other_page",
            label: anchor.textContent?.trim() || slug,
            space,
            page: slug,
            fragment: fragment ? safeDecode(fragment) : "",
            href,
            quoteText: "",
          });
        }
      } catch {
        // Leave normal anchor handling intact for malformed URLs.
      }
    }
  }

  return (
    <>
      <div
        className="kb-ask-msg-html"
        onClick={handleRenderedLinkClick}
        dangerouslySetInnerHTML={{ __html: html }}
      />
      {citations.length > 0 ? (
        <div className="kb-ask-cites" data-testid="ask-citations">
          <span className="kb-ask-cites-label">Referenced:</span>
          {citations.map((cite, idx) => (
            <button
              key={`${cite.kind}:${cite.space}/${cite.page}#${cite.fragment}:${idx}`}
              type="button"
              className="kb-ask-cite-chip"
              data-testid="ask-citation-chip"
              data-citation-kind={cite.kind}
              data-citation-fragment={cite.fragment || ""}
              onClick={() => handleCitationClick(cite)}
            >
              {cite.kind === "other_page" ? `${cite.label} ↗` : cite.label}
            </button>
          ))}
        </div>
      ) : null}
      {missingNote ? (
        <div className="kb-ask-inline-note" role="status" data-testid="ask-citation-missing">
          {missingNote}
        </div>
      ) : null}
    </>
  );
}

export function AskWindow({
  mode = "closed", // "closed" | "open" | "minimized"
  docked = false,
  page = null,
  activeArticleRead = false,
  shareView = true,
  activeSectionSlug = "",
  sectionTitles = {},
  sectionPinned = false,
  blocksInView = [],
  selection = null,
  knowledgeView = null,
  apiClient,
  onOpen,
  onMinimize,
  onClose,
  onToggleDock,
  onToggleShareView,
  onTogglePinSection,
  onClearSelection,
  onNavigateCitation,
  onOpenPage,
  onOpenProposals,
  onProposalsCountChanged,
  dompurify = DOMPurify,
}) {
  const [timeline, setTimeline] = useState([]);
  const [draft, setDraft] = useState("");
  const [sending, setSending] = useState(false);
  const [expectingReply, setExpectingReply] = useState(false);
  const [askError, setAskError] = useState("");
  const [showSentPreview, setShowSentPreview] = useState(false);
  const [liveProgress, setLiveProgress] = useState(null);
  const [pageVisible, setPageVisible] = useState(getDocumentVisible);
  const [floatingPos, setFloatingPos] = useState(null);
  const [dragging, setDragging] = useState(false);

  const windowRef = useRef(null);
  const logRef = useRef(null);
  const inputRef = useRef(null);
  const dragStateRef = useRef(null);
  const cursorRef = useRef("");
  const askSessionKeyRef = useRef("");
  const historyLoadedRef = useRef(false);
  const lastPageKeyRef = useRef("");
  const knownProposalIdsRef = useRef(new Set());
  const sentViewsByClientIdRef = useRef(new Map());
  const sentViewsByMessageIdRef = useRef(new Map());
  const activePageRef = useRef(page);
  activePageRef.current = page;

  const isOpen = mode === "open";
  const isMinimized = mode === "minimized";

  const activeSectionTitle = useMemo(() => {
    if (!activeSectionSlug) return "";
    if (sectionTitles && Object.prototype.hasOwnProperty.call(sectionTitles, activeSectionSlug)) {
      return sectionTitles[activeSectionSlug] || activeSectionSlug;
    }
    return activeSectionSlug;
  }, [activeSectionSlug, sectionTitles]);

  const currentPageKey =
    activeArticleRead && page ? `${page.space}/${page.page}` : "";
  const currentRev = page ? Number(page.shown_revision || page.revision || 0) : 0;

  // Track browser tab visibility so SSE closes when the tab is hidden (C09).
  useEffect(() => {
    if (typeof document === "undefined") return undefined;
    const onVisibilityChange = () => {
      setPageVisible(getDocumentVisible());
    };
    document.addEventListener("visibilitychange", onVisibilityChange);
    return () => document.removeEventListener("visibilitychange", onVisibilityChange);
  }, []);

  // Capture existing pending contribution IDs for the current page so Ask only
  // adds proposal cards for new proposals created during this conversation.
  const captureBaselineProposals = useCallback(async () => {
    try {
      const res = await apiClient.listContributions({ offset: 0 });
      const items = Array.isArray(res?.contributions) ? res.contributions : [];
      for (const item of items) {
        const id = String(item?.contribution_id || item?.id || "").trim();
        if (id) knownProposalIdsRef.current.add(id);
      }
    } catch {
      // Non-fatal: proposal card detection simply skips if listing fails.
    }
  }, [apiClient]);

  const checkForNewProposals = useCallback(async () => {
    const activePage = activePageRef.current;
    if (!activePage?.space || !activePage?.page) return;
    try {
      const res = await apiClient.listContributions({ offset: 0 });
      const items = Array.isArray(res?.contributions) ? res.contributions : [];
      const fresh = findNewPageProposals(knownProposalIdsRef.current, items, {
        space: activePage.space,
        pageSlug: activePage.page,
      });
      if (fresh.length === 0) return;
      for (const prop of fresh) {
        knownProposalIdsRef.current.add(prop.id);
      }
      setTimeline(prev => [
        ...prev,
        ...fresh.map(prop => ({
          kind: "proposal",
          id: `proposal:${prop.id}`,
          proposal: prop,
        })),
      ]);
      onProposalsCountChanged?.();
    } catch {
      // Non-fatal.
    }
  }, [apiClient, onProposalsCountChanged]);

  // On open (including after closing and reopening), look up an existing
  // 'Ask · Knowledge' thread without creating one (C09, C48) and merge any
  // messages posted from Web Chat.
  useEffect(() => {
    if (mode === "closed") {
      historyLoadedRef.current = false;
      return undefined;
    }
    if (!isOpen) return undefined;
    if (historyLoadedRef.current) return undefined;
    let cancelled = false;
    (async () => {
      await captureBaselineProposals();
      try {
        const found = await apiClient.findAskSessionKey();
        if (cancelled) return;
        historyLoadedRef.current = true;
        if (found?.eventCursor) {
          cursorRef.current = found.eventCursor;
        }
        if (found?.sessionKey) {
          askSessionKeyRef.current = found.sessionKey;
          const history = await apiClient.getAskMessages({ limit: 50, createIfMissing: false });
          if (cancelled) return;
          if (history?.event_cursor) {
            cursorRef.current = history.event_cursor;
          }
          if (Array.isArray(history?.messages) && history.messages.length > 0) {
            setTimeline(prev =>
              mergeAskTimeline(prev, history.messages, {
                sentViewsByClientId: sentViewsByClientIdRef.current,
                sentViewsByMessageId: sentViewsByMessageIdRef.current,
              }),
            );
          }
        }
      } catch (err) {
        if (!cancelled) {
          setAskError(formatFailureMessage(err, "Could not load your Ask thread."));
        }
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [isOpen, apiClient, captureBaselineProposals]);

  // Focus composer when opening Ask.
  useEffect(() => {
    if (isOpen) {
      inputRef.current?.focus?.();
    }
  }, [isOpen]);

  // Insert a 'Now looking at <Page>' divider when navigating to another page
  // while the Ask conversation already has messages.
  useEffect(() => {
    if (!currentPageKey || !page) return;
    const previousKey = lastPageKeyRef.current;
    lastPageKeyRef.current = currentPageKey;
    if (!previousKey || previousKey === currentPageKey) return;
    if (mode === "closed") return;
    captureBaselineProposals();
    setTimeline(prev => {
      if (prev.length === 0) return prev;
      const last = prev[prev.length - 1];
      if (last?.kind === "divider" && last.pageKey === currentPageKey) return prev;
      return [
        ...prev,
        {
          kind: "divider",
          id: `divider:${currentPageKey}:${Date.now()}`,
          pageKey: currentPageKey,
          label: `Now looking at ${page.title || page.page}`,
        },
      ];
    });
  }, [currentPageKey, page, mode, captureBaselineProposals]);

  // Auto-scroll conversation log to the latest message/progress step.
  useEffect(() => {
    if (!isOpen || !logRef.current) return;
    logRef.current.scrollTop = logRef.current.scrollHeight;
  }, [timeline, liveProgress, isOpen]);

  const applyIncomingMessages = useCallback(
    incoming => {
      if (!Array.isArray(incoming) || incoming.length === 0) return;
      const activeKey = askSessionKeyRef.current || apiClient.getAskSessionKey();
      const matching = activeKey
        ? incoming.filter(msg => !msg.session_key || msg.session_key === activeKey)
        : incoming;
      if (matching.length === 0) return;

      setTimeline(prev =>
        mergeAskTimeline(prev, matching, {
          sentViewsByClientId: sentViewsByClientIdRef.current,
          sentViewsByMessageId: sentViewsByMessageIdRef.current,
        }),
      );

      const hasReply = matching.some(
        msg => msg.role === "assistant" || (msg.role === "system" && msg.delivery_status === "delivered"),
      );
      if (hasReply) {
        setExpectingReply(false);
        setLiveProgress(null);
        checkForNewProposals();
      }
    },
    [apiClient, checkForNewProposals],
  );

  // Strict C09 SSE & live-progress lifecycle: open ONLY while Ask is open (not
  // minimized), a reply is expected, and the tab is visible. Close immediately
  // otherwise, and catch up from cursorRef on reopen.
  const streamShouldBeOpen = shouldKeepAskStreamOpen({
    askOpen: isOpen,
    minimized: isMinimized,
    expectingReply,
    pageVisible,
  });

  useEffect(() => {
    if (!streamShouldBeOpen) {
      return undefined;
    }
    let active = true;

    const catchUpMessages = async () => {
      try {
        const res = await apiClient.getAskMessages({ limit: 50, createIfMissing: false });
        if (!active) return;
        if (res?.event_cursor) {
          cursorRef.current = res.event_cursor;
        }
        if (Array.isArray(res?.messages) && res.messages.length > 0) {
          applyIncomingMessages(res.messages);
        }
      } catch {
        // Non-fatal: SSE stream will still deliver upcoming events.
      }
    };

    const subscription = apiClient.subscribeAskEvents({
      afterCursor: cursorRef.current,
      onPage: payload => {
        if (!active) return;
        if (payload?.next_cursor) {
          cursorRef.current = String(payload.next_cursor);
        }
        if (Array.isArray(payload?.messages)) {
          applyIncomingMessages(payload.messages);
        }
      },
      onCursorReset: payload => {
        if (!active) return;
        if (payload?.event_cursor) {
          cursorRef.current = String(payload.event_cursor);
        }
        catchUpMessages();
      },
    });

    const pollProgress = async () => {
      try {
        const snap = await apiClient.getAskLiveProgress({ createIfMissing: false });
        if (!active) return;
        if (snap?.active) {
          setLiveProgress(snap);
        } else {
          setLiveProgress(null);
        }
      } catch {
        // Ignore transient progress poll errors.
      }
    };
    pollProgress();
    const progressTimer = setInterval(pollProgress, 2000);

    return () => {
      active = false;
      clearInterval(progressTimer);
      subscription?.close?.();
    };
  }, [streamShouldBeOpen, apiClient, applyIncomingMessages]);

  async function handleSend(rawText) {
    const text = String(rawText ?? "").trim();
    if (!text || sending) return;
    setAskError("");
    setSending(true);
    setDraft("");

    if (knownProposalIdsRef.current.size === 0) {
      await captureBaselineProposals();
    }

    const clientRequestId = generateRequestId();
    const outgoingView = shareView && knowledgeView ? knowledgeView : null;
    const cursorBeforeSend = cursorRef.current;

    setTimeline(prev => [
      ...prev,
      {
        kind: "message",
        id: `client:${clientRequestId}`,
        messageId: "",
        clientRequestId,
        role: "user",
        content: text,
        pending: true,
        sentKnowledgeView: null,
      },
    ]);

    try {
      const res = await apiClient.sendAskMessage({
        message: text,
        clientRequestId,
        knowledgeView: outgoingView,
      });
      if (res?.session_key) {
        askSessionKeyRef.current = res.session_key;
      } else if (apiClient.getAskSessionKey()) {
        askSessionKeyRef.current = apiClient.getAskSessionKey();
      }

      // C06: drive 'Sent with' stamp strictly from server knowledge_view_sent.
      const confirmedView =
        res?.knowledge_view_sent === true ? res.knowledge_view || outgoingView : null;
      if (confirmedView) {
        sentViewsByClientIdRef.current.set(clientRequestId, confirmedView);
      }

      const returnedMessages = Array.isArray(res?.messages) ? res.messages : [];
      if (confirmedView) {
        for (const msg of returnedMessages) {
          if (msg?.role === "user" && msg?.message_id) {
            sentViewsByMessageIdRef.current.set(String(msg.message_id), confirmedView);
          }
        }
      }

      if (returnedMessages.length > 0) {
        setTimeline(prev =>
          mergeAskTimeline(prev, returnedMessages, {
            sentViewsByClientId: sentViewsByClientIdRef.current,
            sentViewsByMessageId: sentViewsByMessageIdRef.current,
          }),
        );
      } else {
        setTimeline(prev =>
          prev.map(entry =>
            entry.kind === "message" && entry.clientRequestId === clientRequestId
              ? { ...entry, pending: false, sentKnowledgeView: confirmedView }
              : entry,
          ),
        );
      }

      const repliedImmediately = returnedMessages.some(
        msg => msg.role === "assistant" || msg.role === "system",
      );
      if (repliedImmediately) {
        if (res?.event_cursor) {
          cursorRef.current = String(res.event_cursor);
        }
        setExpectingReply(false);
        setLiveProgress(null);
        checkForNewProposals();
      } else {
        // Keep the pre-send cursor if we have one so an immediate server reply
        // between POST and SSE open is never skipped; mergeAskTimeline dedupes.
        cursorRef.current = cursorBeforeSend || String(res?.event_cursor || "");
        setExpectingReply(true);
      }
    } catch (err) {
      setExpectingReply(false);
      setLiveProgress(null);
      setTimeline(prev =>
        prev.filter(
          entry => !(entry.kind === "message" && entry.clientRequestId === clientRequestId && entry.pending),
        ),
      );
      setDraft(prev => (prev ? prev : text));
      setAskError(formatFailureMessage(err, "Could not send your question."));
    } finally {
      setSending(false);
    }
  }

  // Header pointer drag (disabled while docked or clicking header buttons)
  function handleHeaderPointerDown(event) {
    if (docked) return;
    if (event.target?.closest?.("button")) return;
    const winEl = windowRef.current;
    if (!winEl) return;
    const rect = winEl.getBoundingClientRect();
    dragStateRef.current = {
      pointerId: event.pointerId,
      startX: event.clientX,
      startY: event.clientY,
      originLeft: rect.left,
      originTop: rect.top,
      width: rect.width,
      height: rect.height,
    };
    setDragging(true);
    event.currentTarget.setPointerCapture?.(event.pointerId);
  }

  function handleHeaderPointerMove(event) {
    const drag = dragStateRef.current;
    if (!drag) return;
    const next = clampFloatingWindowPosition({
      left: drag.originLeft + (event.clientX - drag.startX),
      top: drag.originTop + (event.clientY - drag.startY),
      width: drag.width,
      height: drag.height,
      viewportWidth: window.innerWidth,
      viewportHeight: window.innerHeight,
    });
    setFloatingPos(next);
  }

  function handleHeaderPointerUp(event) {
    if (!dragStateRef.current) return;
    dragStateRef.current = null;
    setDragging(false);
    event.currentTarget.releasePointerCapture?.(event.pointerId);
  }

  if (mode === "closed") {
    return null;
  }

  if (isMinimized) {
    const pillContext = activeArticleRead
      ? activeSectionTitle || page?.title || page?.page || ""
      : "Knowledge";
    return (
      <button
        type="button"
        className="kb-ask-pill"
        data-testid="ask-pill"
        onClick={onOpen}
        aria-label={`Open Ask window (${pillContext})`}
      >
        <span className="kb-ask-avatar kb-ask-avatar-sm" aria-hidden="true">
          TL
        </span>
        <span>
          <strong>Ask</strong>
          {pillContext ? <span className="kb-ask-pill-sec"> · {pillContext}</span> : null}
          {expectingReply ? <span className="kb-ask-pill-busy"> · Working…</span> : null}
        </span>
      </button>
    );
  }

  const floatingStyle =
    !docked && floatingPos
      ? { left: floatingPos.left, top: floatingPos.top, right: "auto", bottom: "auto" }
      : undefined;

  const progressSteps = Array.isArray(liveProgress?.steps) ? liveProgress.steps : [];

  return (
    <section
      ref={windowRef}
      className={`kb-ask-window${docked ? " is-docked" : ""}${dragging ? " is-dragging" : ""}`}
      style={floatingStyle}
      aria-label="Ask Team lead"
      data-ask-window=""
      data-ask-docked={docked ? "true" : "false"}
      data-testid="ask-window"
    >
      <header
        className="kb-ask-header"
        data-testid="ask-drag-header"
        onPointerDown={handleHeaderPointerDown}
        onPointerMove={handleHeaderPointerMove}
        onPointerUp={handleHeaderPointerUp}
        onPointerCancel={handleHeaderPointerUp}
      >
        <span className="kb-ask-avatar" aria-hidden="true">
          TL
        </span>
        <div className="kb-ask-who">
          <strong>Team lead</strong>
          <small>{expectingReply ? "Working on your question…" : "Ask · Knowledge"}</small>
        </div>
        <div className="kb-ask-header-actions">
          <button
            type="button"
            className={`kb-ask-icon-btn${docked ? " is-active" : ""}`}
            aria-pressed={docked}
            title={docked ? "Float as a window" : "Dock to the side"}
            aria-label={docked ? "Float as a window" : "Dock to the side"}
            data-testid="ask-dock-btn"
            onClick={onToggleDock}
          >
            {docked ? "Float" : "Dock"}
          </button>
          <button
            type="button"
            className="kb-ask-icon-btn"
            title="Minimize (Esc)"
            aria-label="Minimize Ask window"
            data-testid="ask-minimize-btn"
            onClick={onMinimize}
          >
            —
          </button>
          <button
            type="button"
            className="kb-ask-icon-btn"
            title="Close"
            aria-label="Close Ask window"
            data-testid="ask-close-btn"
            onClick={onClose}
          >
            ×
          </button>
        </div>
      </header>

      <div
        className={`kb-ask-ctx${shareView ? "" : " is-off"}`}
        data-testid="ask-context-strip"
      >
        <div className="kb-ask-ctx-row">
          <span className="kb-ask-ctx-heading">The agent sees</span>
          <span className="kb-ask-ctx-spacer" />
          <button
            type="button"
            className={`kb-ask-ctx-link${showSentPreview ? " is-active" : ""}`}
            aria-expanded={showSentPreview}
            data-testid="ask-whats-sent-btn"
            onClick={() => setShowSentPreview(v => !v)}
          >
            What&apos;s sent
          </button>
          <button
            type="button"
            role="switch"
            aria-checked={shareView}
            className={`kb-ask-share-switch${shareView ? " is-on" : ""}`}
            data-testid="ask-share-toggle"
            onClick={onToggleShareView}
          >
            <span className="kb-ask-switch-track" aria-hidden="true" />
            <span>Share my view</span>
          </button>
        </div>

        <div className="kb-ask-chips">
          {activeArticleRead && page ? (
            <>
              <span className="kb-ask-chip" data-testid="ask-chip-page">
                <span className="kb-ask-chip-text">{page.title || page.page}</span>
                {currentRev > 0 ? <span className="kb-ask-chip-meta">r{currentRev}</span> : null}
              </span>

              {activeSectionTitle ? (
                <button
                  type="button"
                  className={`kb-ask-chip kb-ask-chip-btn${sectionPinned ? " is-pinned" : ""}`}
                  aria-pressed={sectionPinned}
                  title={
                    sectionPinned
                      ? "Pinned — click to follow your scrolling again"
                      : "Follows your scrolling — click to pin"
                  }
                  data-testid="ask-chip-section"
                  onClick={onTogglePinSection}
                >
                  <span className="kb-ask-chip-text">{activeSectionTitle}</span>
                  <span className="kb-ask-chip-meta">{sectionPinned ? "Pinned" : "Pin"}</span>
                </button>
              ) : null}

              {blocksInView.length > 0 ? (
                <span className="kb-ask-chip" data-testid="ask-chip-blocks">
                  <span className="kb-ask-chip-text">
                    In view: {blocksInView.slice(0, 3).map(b => b.label).join(", ")}
                    {blocksInView.length > 3 ? ` (+${blocksInView.length - 3})` : ""}
                  </span>
                </span>
              ) : null}

              {selection?.text ? (
                <span className="kb-ask-chip kb-ask-chip-sel" data-testid="ask-chip-selection">
                  <span className="kb-ask-chip-text">
                    “{selection.text.length > 140 ? `${selection.text.slice(0, 139)}…` : selection.text}”
                    {selection.shortened ? " (shortened)" : ""}
                  </span>
                  <button
                    type="button"
                    className="kb-ask-chip-remove"
                    aria-label="Remove selected passage"
                    title="Remove selection"
                    data-testid="ask-clear-selection-btn"
                    onClick={onClearSelection}
                  >
                    ×
                  </button>
                </span>
              ) : null}
            </>
          ) : (
            <span className="kb-ask-chip" data-testid="ask-chip-page">
              <span className="kb-ask-chip-text">No article open</span>
            </span>
          )}
        </div>

        {!shareView ? (
          <div className="kb-ask-offnote" data-testid="ask-offnote">
            View sharing is off: only your question is sent.
          </div>
        ) : null}

        {showSentPreview ? (
          <pre className="kb-ask-sent-preview" data-testid="ask-whats-sent-preview">
            {shareView && knowledgeView
              ? JSON.stringify(knowledgeView, null, 2)
              : "// View sharing is off (no knowledge_view will be sent)"}
          </pre>
        ) : null}
      </div>

      <div ref={logRef} className="kb-ask-log" data-testid="ask-log">
        {timeline.length === 0 ? (
          <div className="kb-ask-empty">
            Ask a question about{" "}
            <strong>
              {activeArticleRead && page ? page.title || page.page : "your Knowledge Base"}
            </strong>
            . Replies appear in your <strong>Ask · Knowledge</strong> Web Chat thread.
          </div>
        ) : null}

        {timeline.map(entry => {
          if (entry.kind === "divider") {
            return (
              <div key={entry.id} className="kb-ask-divider" data-testid="ask-page-divider">
                <span>{entry.label}</span>
              </div>
            );
          }

          if (entry.kind === "proposal") {
            const prop = entry.proposal;
            return (
              <div key={entry.id} className="kb-ask-proposal-card" data-testid="ask-proposal-card">
                <div className="kb-ask-proposal-head">
                  <strong>Proposed edit: {prop.title}</strong>
                  <span>{prop.author}</span>
                </div>
                {prop.summary ? <p className="kb-ask-proposal-summary">{prop.summary}</p> : null}
                <div className="kb-ask-proposal-actions">
                  <button
                    type="button"
                    className="kb-btn kb-btn-primary kb-btn-sm"
                    data-testid="ask-review-proposal-btn"
                    onClick={() => onOpenProposals?.(prop.id)}
                  >
                    Review proposal
                  </button>
                </div>
              </div>
            );
          }

          if (entry.role === "user") {
            const stamp = formatSentStamp(entry.sentKnowledgeView);
            return (
              <div key={entry.id} className="kb-ask-msg is-user" data-testid="ask-msg-user">
                <div className="kb-ask-msg-col">
                  <div className="kb-ask-bubble">{entry.content}</div>
                  {stamp ? (
                    <div className="kb-ask-stamp" data-testid="ask-sent-stamp">
                      {stamp}
                    </div>
                  ) : null}
                </div>
              </div>
            );
          }

          return (
            <div key={entry.id} className="kb-ask-msg is-agent" data-testid="ask-msg-assistant">
              <span className="kb-ask-avatar kb-ask-avatar-sm" aria-hidden="true">
                TL
              </span>
              <div className="kb-ask-msg-body">
                <div className="kb-ask-msg-name">Team lead</div>
                <AssistantMessageBody
                  content={entry.content}
                  currentSpace={page?.space || ""}
                  currentPage={page?.page || ""}
                  dompurify={dompurify}
                  onNavigateCitation={onNavigateCitation}
                  onOpenPage={onOpenPage}
                />
              </div>
            </div>
          );
        })}

        {expectingReply ? (
          <div className="kb-ask-progress" role="status" data-testid="ask-live-progress">
            {progressSteps.length > 0 ? (
              <ul className="kb-ask-steps">
                {progressSteps.map((step, idx) => (
                  <li
                    key={step.id || `step-${idx}`}
                    className={idx < progressSteps.length - 1 ? "is-done" : "is-running"}
                  >
                    <span className="kb-ask-step-dot" aria-hidden="true" />
                    <span>{step.summary || step.stage || "Working…"}</span>
                  </li>
                ))}
              </ul>
            ) : (
              <div className="kb-ask-thinking">Waiting for Team lead…</div>
            )}
          </div>
        ) : null}

        {askError ? (
          <div className="kb-banner kb-banner-error" role="alert" data-testid="ask-error">
            <span>{askError}</span>
          </div>
        ) : null}
      </div>

      <div className="kb-ask-quick" data-testid="ask-quick-actions">
        {ASK_QUICK_ACTIONS.map(action => (
          <button
            key={action.id}
            type="button"
            className="kb-ask-quick-btn"
            disabled={sending}
            data-testid={`ask-quick-${action.id}`}
            onClick={() => handleSend(action.prompt)}
          >
            {action.label}
          </button>
        ))}
      </div>

      <form
        className="kb-ask-form"
        onSubmit={e => {
          e.preventDefault();
          handleSend(draft);
        }}
      >
        <textarea
          ref={inputRef}
          rows={1}
          className="kb-ask-input"
          placeholder="Ask about what you're reading…"
          aria-label="Ask a question"
          data-testid="ask-input"
          value={draft}
          onChange={e => setDraft(e.target.value)}
          onKeyDown={e => {
            if (e.key === "Enter" && !e.shiftKey) {
              e.preventDefault();
              handleSend(draft);
            }
          }}
        />
        <button
          type="submit"
          className="kb-ask-send-btn"
          disabled={sending || !draft.trim()}
          title="Send"
          aria-label="Send question"
          data-testid="ask-send-btn"
        >
          Send
        </button>
      </form>
    </section>
  );
}
