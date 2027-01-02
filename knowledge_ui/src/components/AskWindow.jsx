import React, {
  useCallback,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import DOMPurify from "dompurify";
import { THREAD_SAVED_NOTICE, formatFailureMessage } from "../api/session.mjs";
import { formatLocalTime } from "../workspace/preferences.mjs";
import {
  ASK_QUICK_ACTIONS,
  clampFloatingWindowPosition,
  findNewPageProposals,
  formatSentStamp,
  getAskSendShortcut,
  getSectionChipPresentation,
  hasNewTerminalAskReply,
  isDefinitePreAcceptanceRefusal,
  mergeAskTimeline,
  renderAskMessageHtml,
  shouldKeepAskStreamOpen,
  shouldSendAskOnKeyDown,
} from "../workspace/askState.mjs";
import { parseMessageCitations } from "../workspace/viewContext.mjs";
import { canMoveFocusFrom } from "../workspace/focus.mjs";

const ASK_INPUT_MAX_HEIGHT_PX = 110;
const FOCUSABLE_ELEMENT_SELECTOR =
  'a[href], button:not([disabled]), input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])';
const useIsomorphicLayoutEffect =
  typeof window !== "undefined" ? useLayoutEffect : useEffect;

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

function extractPersonalPageSlug(pageRef) {
  const cleaned = String(pageRef || "").trim();
  if (!cleaned) return "";
  if (cleaned.startsWith("personal/")) {
    return cleaned.slice("personal/".length).trim();
  }
  return "";
}

const HISTORY_PART_TITLE_SUFFIX_RE = /\s*\(Part\s+\d+\s+of\s+\d+\)\s*$/i;

function formatMessageCountLabel(count) {
  const num = Number(count || 0);
  if (!Number.isFinite(num) || num <= 0) return "";
  return `${num} ${num === 1 ? "message" : "messages"}`;
}

function formatHistoryTitle(item) {
  const raw = String(item?.title || item?.page || "").trim();
  if (!raw) return "";
  if (Number(item?.part_count || 0) > 1) {
    const stripped = raw.replace(HISTORY_PART_TITLE_SUFFIX_RE, "").trim();
    if (stripped) return stripped;
  }
  return raw;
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
  const [citationStatus, setCitationStatus] = useState("");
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
        setCitationStatus("");
      } else {
        setCitationStatus(`Jumped to ${citation.label}.`);
      }
      return;
    }
    setCitationStatus(`Opened ${citation.label}.`);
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
      <div
        className="kb-sr-only"
        role="status"
        aria-live="polite"
        data-testid="ask-citation-status"
      >
        {citationStatus}
      </div>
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
  onSavedConversation,
  dompurify = DOMPurify,
}) {
  const [timeline, setTimeline] = useState([]);
  const [draft, setDraft] = useState("");
  const [preparingSend, setPreparingSend] = useState(false);
  const [expectingReply, setExpectingReply] = useState(false);
  const [startingNewConversation, setStartingNewConversation] = useState(false);
  const [streamReconnectNonce, setStreamReconnectNonce] = useState(0);
  const [askError, setAskError] = useState("");
  const [askNotice, setAskNotice] = useState(null); // { message, savedPageSlug }
  const [historyOpen, setHistoryOpen] = useState(false);
  const [historyLoading, setHistoryLoading] = useState(false);
  const [historyError, setHistoryError] = useState("");
  const [historyItems, setHistoryItems] = useState([]);
  const [historyTotal, setHistoryTotal] = useState(0);
  const [showSentPreview, setShowSentPreview] = useState(false);
  const [sectionInfoOpen, setSectionInfoOpen] = useState(false);
  const [sectionInfoLayout, setSectionInfoLayout] = useState(null);
  const [liveProgress, setLiveProgress] = useState(null);
  const [pageVisible, setPageVisible] = useState(getDocumentVisible);
  const [floatingPos, setFloatingPos] = useState(null);
  const [dragging, setDragging] = useState(false);

  const windowRef = useRef(null);
  const pillRef = useRef(null);
  const logRef = useRef(null);
  const inputRef = useRef(null);
  const dragStateRef = useRef(null);
  const newConvBtnRef = useRef(null);
  const historyBtnRef = useRef(null);
  const historyCloseBtnRef = useRef(null);
  const sectionInfoBtnRef = useRef(null);
  const sectionInfoCloseBtnRef = useRef(null);
  const sectionInfoPopoverRef = useRef(null);
  const pendingFocusRef = useRef(null);
  const historyAbortRef = useRef(null);
  const mountedRef = useRef(true);
  const cursorRef = useRef("");
  const askSessionKeyRef = useRef("");
  const historyLoadedRef = useRef(false);
  const lastPageKeyRef = useRef("");
  const prevModeRef = useRef(mode);
  const knownProposalIdsRef = useRef(new Set());
  const knownMessageIdsRef = useRef(new Set());
  const maxSeenSeqRef = useRef(0);
  const waitingAfterSequenceRef = useRef(0);
  const expectingReplyRef = useRef(false);
  const liveProgressRef = useRef(null);
  const inFlightRequestsRef = useRef(0);
  const sentViewsByClientIdRef = useRef(new Map());
  const sentViewsByMessageIdRef = useRef(new Map());
  const activePageRef = useRef(page);
  activePageRef.current = page;
  expectingReplyRef.current = expectingReply;
  liveProgressRef.current = liveProgress;

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      historyAbortRef.current?.abort();
    };
  }, []);

  const recordSeenMessages = useCallback(messages => {
    if (!Array.isArray(messages)) return;
    for (const msg of messages) {
      if (!msg || typeof msg !== "object") continue;
      const msgId = String(msg.message_id || msg.id || "").trim();
      if (msgId) knownMessageIdsRef.current.add(msgId);
      const seq = Number(msg.session_sequence || msg.sessionSequence || 0) || 0;
      if (seq > maxSeenSeqRef.current) {
        maxSeenSeqRef.current = seq;
      }
    }
  }, []);

  const resetToFreshConversation = useCallback(
    ({ nextSessionKey = "", messages = [], notice = null } = {}) => {
      askSessionKeyRef.current = String(nextSessionKey || "").trim();
      knownMessageIdsRef.current.clear();
      maxSeenSeqRef.current = 0;
      waitingAfterSequenceRef.current = 0;
      sentViewsByClientIdRef.current.clear();
      sentViewsByMessageIdRef.current.clear();
      setExpectingReply(false);
      setLiveProgress(null);
      if (Array.isArray(messages) && messages.length > 0) {
        recordSeenMessages(messages);
        setTimeline(
          mergeAskTimeline([], messages, {
            sentViewsByClientId: sentViewsByClientIdRef.current,
            sentViewsByMessageId: sentViewsByMessageIdRef.current,
          }),
        );
      } else {
        setTimeline([]);
      }
      setAskNotice(notice);
    },
    [recordSeenMessages],
  );

  const loadAskHistory = useCallback(async () => {
    historyAbortRef.current?.abort();
    const ac = new AbortController();
    historyAbortRef.current = ac;
    setHistoryLoading(true);
    setHistoryError("");
    try {
      const res = await apiClient.listAskHistory({ signal: ac.signal });
      if (ac.signal.aborted || !mountedRef.current) return;
      const items = Array.isArray(res?.items) ? res.items.slice(0, 25) : [];
      setHistoryItems(items);
      setHistoryTotal(Number(res?.total ?? items.length) || 0);
    } catch (err) {
      if (ac.signal.aborted || err?.name === "AbortError" || !mountedRef.current) return;
      setHistoryError(formatFailureMessage(err, "Could not load saved Ask conversations."));
    } finally {
      if (!ac.signal.aborted && mountedRef.current) {
        setHistoryLoading(false);
      }
    }
  }, [apiClient]);

  const handleToggleHistory = useCallback(() => {
    setHistoryOpen(prev => {
      const next = !prev;
      if (next) {
        loadAskHistory();
      } else {
        historyAbortRef.current?.abort();
      }
      return next;
    });
  }, [loadAskHistory]);

  const handleNewConversation = useCallback(async () => {
    if (preparingSend || expectingReply || startingNewConversation) return;
    setHistoryOpen(false);
    historyAbortRef.current?.abort();
    setStartingNewConversation(true);
    setAskError("");
    setAskNotice(null);
    try {
      const currentKey = askSessionKeyRef.current || apiClient.getAskSessionKey() || "";
      const res = await apiClient.startNewAskConversation({ sessionKey: currentKey });
      if (!mountedRef.current) return;
      if (res?.eventCursor) {
        cursorRef.current = String(res.eventCursor);
      }
      const savedSlug =
        String(res?.savedPageSlug || "").trim() || extractPersonalPageSlug(res?.savedPage);
      let notice;
      if (res?.saved) {
        const partsNote = res.partCount > 1 ? ` (${res.partCount} parts)` : "";
        const redactedNote =
          res.redactedCount > 0
            ? ` ${res.redactedCount} sensitive ${res.redactedCount === 1 ? "message was" : "messages were"} replaced by a note.`
            : "";
        notice = {
          message: `Conversation saved to your personal Knowledge Base${partsNote}.${redactedNote}`,
          savedPageSlug: savedSlug,
        };
      } else {
        notice = {
          message: "Started a fresh Ask conversation.",
          savedPageSlug: "",
        };
      }
      resetToFreshConversation({
        nextSessionKey: res?.sessionKey || apiClient.getAskSessionKey() || "",
        messages: [],
        notice,
      });
      pendingFocusRef.current = "input";
      onSavedConversation?.(res);
      if (historyOpen) {
        loadAskHistory();
      }
    } catch (err) {
      if (!mountedRef.current) return;
      pendingFocusRef.current = "new-conv";
      setAskError(formatFailureMessage(err, "Could not start a new Ask conversation."));
    } finally {
      if (mountedRef.current) {
        setStartingNewConversation(false);
      }
    }
  }, [
    preparingSend,
    expectingReply,
    startingNewConversation,
    apiClient,
    resetToFreshConversation,
    onSavedConversation,
    historyOpen,
    loadAskHistory,
  ]);

  const isOpen = mode === "open";
  const isMinimized = mode === "minimized";
  const sendShortcut = useMemo(() => getAskSendShortcut(), []);

  const activeSectionTitle = useMemo(() => {
    if (!activeSectionSlug) return "";
    if (sectionTitles && Object.prototype.hasOwnProperty.call(sectionTitles, activeSectionSlug)) {
      return sectionTitles[activeSectionSlug] || activeSectionSlug;
    }
    return activeSectionSlug;
  }, [activeSectionSlug, sectionTitles]);

  const sectionFromSelection = Boolean(
    !sectionPinned &&
      selection?.sectionSlug &&
      selection.sectionSlug === activeSectionSlug,
  );

  const sectionChip = useMemo(
    () =>
      getSectionChipPresentation({
        title: activeSectionTitle,
        pinned: sectionPinned,
        fromSelection: sectionFromSelection,
        shareView,
      }),
    [activeSectionTitle, sectionPinned, sectionFromSelection, shareView],
  );

  // Grow the single-row composer with multiline drafts up to max-height (110px)
  // so Enter-inserted newlines stay visible while overflow-y scrolls above the cap.
  const syncComposerHeight = useCallback(() => {
    const el = inputRef.current;
    if (!el) return;
    if (!el.value) {
      el.style.height = "";
      return;
    }
    el.style.height = "auto";
    if (el.scrollHeight > 0) {
      el.style.height = `${Math.min(el.scrollHeight, ASK_INPUT_MAX_HEIGHT_PX)}px`;
    } else {
      el.style.height = "";
    }
  }, []);

  useIsomorphicLayoutEffect(() => {
    syncComposerHeight();
  }, [draft, isOpen, historyOpen, docked, syncComposerHeight]);

  // Recompute composer height whenever docking, drag-resizing, or viewport changes
  // alter the textarea's inline width, ignoring height-only notifications.
  useEffect(() => {
    if (!isOpen || historyOpen) return undefined;
    const el = inputRef.current;
    if (!el || typeof ResizeObserver !== "function") return undefined;
    let lastWidth = null;
    const observer = new ResizeObserver(entries => {
      const entry = entries[entries.length - 1];
      const nextWidth = entry?.contentRect?.width ?? el.clientWidth;
      if (lastWidth === null) {
        lastWidth = nextWidth;
        return;
      }
      if (Math.abs(nextWidth - lastWidth) <= 0.5) return;
      lastWidth = nextWidth;
      syncComposerHeight();
    });
    observer.observe(el);
    return () => observer.disconnect();
  }, [isOpen, historyOpen, syncComposerHeight]);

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

  // On open (including after closing and reopening or page reload), look up an
  // existing 'Ask · Knowledge' thread without creating one (C09, C48), merge
  // messages posted from Web Chat, and resume waiting if live progress is
  // currently active (F1).
  useEffect(() => {
    if (mode === "closed") {
      historyLoadedRef.current = false;
      setHistoryOpen(false);
      historyAbortRef.current?.abort();
      return undefined;
    }
    if (mode === "minimized") {
      setHistoryOpen(false);
      historyAbortRef.current?.abort();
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
          const [history, progressSnap] = await Promise.all([
            apiClient.getAskMessages({ limit: 50, createIfMissing: false }),
            apiClient
              .getAskLiveProgress({ createIfMissing: false })
              .catch(() => ({ active: false, steps: [] })),
          ]);
          if (cancelled) return;
          if (history?.event_cursor) {
            cursorRef.current = history.event_cursor;
          }
          if (history?.thread_saved) {
            const savedSlug = extractPersonalPageSlug(history.saved_knowledge_page);
            resetToFreshConversation({
              nextSessionKey: apiClient.getAskSessionKey() || "",
              messages: Array.isArray(history.messages) ? history.messages : [],
              notice: {
                message:
                  "Your previous Ask conversation was saved. You are now in a fresh conversation.",
                savedPageSlug: savedSlug,
              },
            });
            onSavedConversation?.();
            return;
          }
          if (Array.isArray(history?.messages) && history.messages.length > 0) {
            recordSeenMessages(history.messages);
            setTimeline(prev =>
              mergeAskTimeline(prev, history.messages, {
                sentViewsByClientId: sentViewsByClientIdRef.current,
                sentViewsByMessageId: sentViewsByMessageIdRef.current,
              }),
            );
          }
          if (progressSnap?.active) {
            waitingAfterSequenceRef.current = maxSeenSeqRef.current;
            setLiveProgress(progressSnap);
            setExpectingReply(true);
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
  }, [
    isOpen,
    mode,
    apiClient,
    captureBaselineProposals,
    recordSeenMessages,
    resetToFreshConversation,
    onSavedConversation,
  ]);

  // Focus composer when opening Ask, and focus the minimized pill when minimizing (F10, F11).
  useEffect(() => {
    const prev = prevModeRef.current;
    prevModeRef.current = mode;
    if (mode === "open") {
      (inputRef.current || historyCloseBtnRef.current)?.focus?.();
    } else if (mode === "minimized" && prev === "open") {
      pillRef.current?.focus?.();
    }
  }, [mode]);

  // Restore focus deterministically after async button actions or History panel transitions (F11).
  useEffect(() => {
    if (!isOpen || startingNewConversation) return;
    const target = pendingFocusRef.current;
    if (!target) return;
    pendingFocusRef.current = null;
    if (target === "input") {
      inputRef.current?.focus?.();
    } else if (target === "new-conv") {
      newConvBtnRef.current?.focus?.();
    } else if (target === "history-btn") {
      historyBtnRef.current?.focus?.();
    } else if (target === "section-info-btn") {
      const returnTarget =
        sectionInfoBtnRef.current && sectionInfoBtnRef.current.isConnected
          ? sectionInfoBtnRef.current
          : inputRef.current || historyBtnRef.current;
      returnTarget?.focus?.();
    }
  }, [isOpen, startingNewConversation, historyOpen, sectionInfoOpen]);

  // Manage section-context info popup focus, layout, Escape, outside/focus dismissal, and teardown (#382, C03, C09, C10).
  const canShowSectionInfo = Boolean(
    isOpen && !historyOpen && activeArticleRead && page && activeSectionTitle,
  );

  // Position the popup below the i trigger when there is room so the i button stays uncovered
  // for a second click/tap, clamping inside the Ask window so it never clips at 380px height (C03, C09).
  const syncSectionInfoLayout = useCallback(() => {
    const winEl = windowRef.current;
    const btnEl = sectionInfoBtnRef.current;
    if (!winEl || !btnEl) {
      setSectionInfoLayout(null);
      return;
    }
    const winRect = winEl.getBoundingClientRect?.();
    const btnRect = btnEl.getBoundingClientRect?.();
    if (!winRect || !btnRect || winRect.height <= 0 || btnRect.height <= 0) {
      setSectionInfoLayout(null);
      return;
    }
    const margin = 12;
    const preferredTop = Math.round(btnRect.bottom - winRect.top + 8);
    const remainingBelow = winRect.height - preferredTop - margin;
    if (remainingBelow >= 160) {
      setSectionInfoLayout({ top: preferredTop, maxHeight: Math.floor(remainingBelow) });
      return;
    }
    const clampedTop = Math.max(margin, Math.round(winRect.height - Math.min(200, winRect.height - margin * 2) - margin));
    setSectionInfoLayout({
      top: clampedTop,
      maxHeight: Math.max(120, Math.floor(winRect.height - clampedTop - margin)),
    });
  }, []);

  useIsomorphicLayoutEffect(() => {
    if (!sectionInfoOpen || !canShowSectionInfo) {
      setSectionInfoLayout(null);
      return undefined;
    }
    syncSectionInfoLayout();
    if (typeof window === "undefined") return undefined;
    window.addEventListener("resize", syncSectionInfoLayout);
    return () => window.removeEventListener("resize", syncSectionInfoLayout);
  }, [
    sectionInfoOpen,
    canShowSectionInfo,
    docked,
    showSentPreview,
    shareView,
    activeSectionTitle,
    sectionPinned,
    blocksInView.length,
    Boolean(selection?.text),
    syncSectionInfoLayout,
  ]);

  useEffect(() => {
    if (!sectionInfoOpen) {
      if (!isOpen && pendingFocusRef.current === "section-info-btn") {
        pendingFocusRef.current = null;
      }
      return;
    }
    if (!canShowSectionInfo) {
      const shouldRestore =
        isOpen &&
        canMoveFocusFrom([sectionInfoPopoverRef.current, sectionInfoBtnRef.current]);
      setSectionInfoOpen(false);
      if (shouldRestore) {
        pendingFocusRef.current = "section-info-btn";
      } else if (!isOpen && pendingFocusRef.current === "section-info-btn") {
        pendingFocusRef.current = null;
      }
      return;
    }
    sectionInfoCloseBtnRef.current?.focus?.();
  }, [sectionInfoOpen, canShowSectionInfo, isOpen]);

  useEffect(() => {
    if (!sectionInfoOpen || !canShowSectionInfo || typeof document === "undefined") {
      return undefined;
    }
    let tabLeaving = false;
    function isInsidePopupOrTrigger(target) {
      return Boolean(
        sectionInfoPopoverRef.current?.contains(target) ||
          sectionInfoBtnRef.current?.contains(target),
      );
    }
    function findNextFocusableAfterTrigger() {
      const container = windowRef.current;
      const trigger = sectionInfoBtnRef.current;
      if (!container || !trigger) return null;
      const all = Array.from(container.querySelectorAll(FOCUSABLE_ELEMENT_SELECTOR)).filter(el => {
        if (sectionInfoPopoverRef.current?.contains(el)) return false;
        if (el.getAttribute("aria-hidden") === "true") return false;
        if (trigger.getClientRects?.().length > 0 && el.getClientRects?.().length === 0) {
          return false;
        }
        return true;
      });
      const idx = all.indexOf(trigger);
      if (idx >= 0 && idx + 1 < all.length) {
        return all[idx + 1];
      }
      return inputRef.current && inputRef.current.isConnected ? inputRef.current : null;
    }
    function handleOutsideDismiss(event) {
      tabLeaving = false;
      if (isInsidePopupOrTrigger(event.target)) {
        return;
      }
      const targetEl = event.target?.nodeType === 1 ? event.target : event.target?.parentElement;
      const insideAsk = Boolean(windowRef.current?.contains(targetEl));
      const isFocusableTarget = Boolean(targetEl?.closest?.(FOCUSABLE_ELEMENT_SELECTOR));
      if (insideAsk && !isFocusableTarget) {
        // Cancel mousedown default blur so real mouse clicks and touch taps on non-focusable
        // Ask areas keep focus on the i trigger instead of dropping to document.body (C20).
        event.preventDefault();
        pendingFocusRef.current = "section-info-btn";
      }
      setSectionInfoOpen(false);
    }
    function handleFocusIn(event) {
      tabLeaving = false;
      if (isInsidePopupOrTrigger(event.target)) {
        return;
      }
      setSectionInfoOpen(false);
    }
    function handlePopoverFocusOut(event) {
      if (!event.relatedTarget && !tabLeaving) {
        return;
      }
      tabLeaving = false;
      if (isInsidePopupOrTrigger(event.relatedTarget)) {
        return;
      }
      setSectionInfoOpen(false);
    }
    function handleDocumentKeyDown(event) {
      const isPlainTab =
        event.key === "Tab" && !event.ctrlKey && !event.metaKey && !event.altKey;
      if (isPlainTab && sectionInfoPopoverRef.current?.contains(document.activeElement)) {
        event.preventDefault();
        event.stopPropagation();
        tabLeaving = false;
        if (event.shiftKey) {
          pendingFocusRef.current = "section-info-btn";
          setSectionInfoOpen(false);
          return;
        }
        const nextEl = findNextFocusableAfterTrigger();
        setSectionInfoOpen(false);
        if (nextEl && typeof nextEl.focus === "function") {
          nextEl.focus();
        } else {
          pendingFocusRef.current = "section-info-btn";
        }
        return;
      }
      tabLeaving = isPlainTab;
      if (event.key !== "Escape") return;
      event.preventDefault();
      event.stopPropagation();
      pendingFocusRef.current = "section-info-btn";
      setSectionInfoOpen(false);
    }
    const popoverEl = sectionInfoPopoverRef.current;
    document.addEventListener("mousedown", handleOutsideDismiss);
    document.addEventListener("focusin", handleFocusIn);
    popoverEl?.addEventListener("focusout", handlePopoverFocusOut);
    document.addEventListener("keydown", handleDocumentKeyDown, true);
    return () => {
      document.removeEventListener("mousedown", handleOutsideDismiss);
      document.removeEventListener("focusin", handleFocusIn);
      popoverEl?.removeEventListener("focusout", handlePopoverFocusOut);
      document.removeEventListener("keydown", handleDocumentKeyDown, true);
    };
  }, [sectionInfoOpen, canShowSectionInfo]);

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
      if (!Array.isArray(incoming) || incoming.length === 0) return false;
      const activeKey = askSessionKeyRef.current || apiClient.getAskSessionKey();
      const matching = activeKey
        ? incoming.filter(msg => !msg.session_key || msg.session_key === activeKey)
        : incoming.filter(msg => !msg.session_key);
      if (matching.length === 0) return false;

      // F3: compute hasReply strictly from NEW terminal replies (excluding prior
      // history and local guidance acknowledgements) before recording their IDs.
      const hasReply = hasNewTerminalAskReply(matching, {
        knownMessageIds: knownMessageIdsRef.current,
        minSessionSequence: waitingAfterSequenceRef.current,
      });
      recordSeenMessages(matching);

      setTimeline(prev =>
        mergeAskTimeline(prev, matching, {
          sentViewsByClientId: sentViewsByClientIdRef.current,
          sentViewsByMessageId: sentViewsByMessageIdRef.current,
        }),
      );

      if (hasReply) {
        setExpectingReply(false);
        setLiveProgress(null);
        checkForNewProposals();
      }
      return hasReply;
    },
    [apiClient, checkForNewProposals, recordSeenMessages],
  );

  // Strict C09 SSE & live-progress lifecycle: open ONLY while Ask is open (not
  // minimized), a reply is expected, and the tab is visible. Close immediately
  // otherwise, and catch up from cursorRef on reopen or cursor_reset_required (F1, F3).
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
    let sawActiveProgress = false;

    const catchUpMessages = async () => {
      try {
        const res = await apiClient.getAskMessages({ limit: 50, createIfMissing: false });
        if (!active) return false;
        if (res?.event_cursor) {
          cursorRef.current = String(res.event_cursor);
        }
        if (res?.thread_saved) {
          const savedSlug = extractPersonalPageSlug(res.saved_knowledge_page);
          resetToFreshConversation({
            nextSessionKey: apiClient.getAskSessionKey() || "",
            messages: Array.isArray(res.messages) ? res.messages : [],
            notice: {
              message:
                "Your previous Ask conversation was saved. You are now in a fresh conversation.",
              savedPageSlug: savedSlug,
            },
          });
          onSavedConversation?.();
          return true;
        }
        if (Array.isArray(res?.messages) && res.messages.length > 0) {
          return applyIncomingMessages(res.messages);
        }
      } catch {
        // Non-fatal: SSE stream will still deliver upcoming events.
      }
      return false;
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
      onThreadSaved: info => {
        if (!active) return;
        const savedSlug = extractPersonalPageSlug(info?.savedKnowledgePage);
        resetToFreshConversation({
          nextSessionKey: "",
          messages: [],
          notice: {
            message:
              "This Ask conversation was saved in another tab. You are now in a fresh conversation.",
            savedPageSlug: savedSlug,
          },
        });
        onSavedConversation?.();
        apiClient
          .findAskSessionKey()
          .then(found => {
            if (active && found?.sessionKey) {
              askSessionKeyRef.current = found.sessionKey;
            }
          })
          .catch(() => {});
      },
      onCursorReset: async payload => {
        if (!active) return;
        if (payload?.event_cursor) {
          cursorRef.current = String(payload.event_cursor);
        }
        const gotReply = await catchUpMessages();
        if (!active || gotReply || !expectingReplyRef.current) return;
        // F3: resubscribe with the refreshed cursor after the old EventSource closed.
        setStreamReconnectNonce(n => n + 1);
      },
    });

    const pollProgress = async () => {
      try {
        const snap = await apiClient.getAskLiveProgress({ createIfMissing: false });
        if (!active) return;
        if (snap?.active) {
          sawActiveProgress = true;
          setLiveProgress(snap);
        } else {
          setLiveProgress(null);
          if (sawActiveProgress && expectingReplyRef.current) {
            sawActiveProgress = false;
            await catchUpMessages();
          }
        }
      } catch {
        // Ignore transient progress poll errors.
      }
    };
    pollProgress();
    const quickPollTimer = setTimeout(pollProgress, 200);
    const progressTimer = setInterval(pollProgress, 2000);

    return () => {
      active = false;
      clearTimeout(quickPollTimer);
      clearInterval(progressTimer);
      subscription?.close?.();
    };
  }, [
    streamShouldBeOpen,
    streamReconnectNonce,
    apiClient,
    applyIncomingMessages,
    resetToFreshConversation,
    onSavedConversation,
  ]);

  async function handleSend(
    rawText,
    {
      reuseClientRequestId = "",
      reuseKnowledgeView = undefined,
      returnFocusToInput = false,
    } = {},
  ) {
    const text = String(rawText ?? "").trim();
    if (!text || preparingSend || startingNewConversation) return;
    if (returnFocusToInput && inputRef.current && typeof inputRef.current.focus === "function") {
      inputRef.current.focus();
    }
    setAskError("");
    setAskNotice(null);
    setPreparingSend(true);
    if (!reuseClientRequestId) {
      setDraft("");
    }

    if (knownProposalIdsRef.current.size === 0) {
      await captureBaselineProposals();
    }

    const clientRequestId = reuseClientRequestId || generateRequestId();
    const outgoingView =
      reuseKnowledgeView !== undefined
        ? reuseKnowledgeView
        : shareView && knowledgeView
          ? knowledgeView
          : null;

    // F1: Resolve the Ask thread BEFORE dispatching POST /api/web-chat/chat so
    // askSessionKeyRef is known immediately and live-progress + SSE can start
    // while the real gateway holds the POST open until the final answer.
    try {
      const ensured = await apiClient.ensureAskSessionKey({ createIfMissing: true });
      if (ensured?.sessionKey) {
        askSessionKeyRef.current = ensured.sessionKey;
      }
      if (ensured?.eventCursor && !cursorRef.current) {
        cursorRef.current = String(ensured.eventCursor);
      }
    } catch (err) {
      setPreparingSend(false);
      if (!reuseClientRequestId) {
        setDraft(prev => (prev ? prev : text));
      }
      setAskError(formatFailureMessage(err, "Could not start your Ask thread."));
      return;
    }

    if (!expectingReplyRef.current) {
      waitingAfterSequenceRef.current = maxSeenSeqRef.current;
    }

    setTimeline(prev => {
      const existingIdx = prev.findIndex(
        entry => entry.kind === "message" && entry.clientRequestId === clientRequestId,
      );
      if (existingIdx >= 0) {
        return prev.map((entry, idx) =>
          idx === existingIdx
            ? { ...entry, pending: true, uncertain: false, retryKnowledgeView: outgoingView }
            : entry,
        );
      }
      return [
        ...prev,
        {
          kind: "message",
          id: `client:${clientRequestId}`,
          messageId: "",
          clientRequestId,
          role: "user",
          content: text,
          pending: true,
          uncertain: false,
          retryKnowledgeView: outgoingView,
          sentKnowledgeView: null,
        },
      ];
    });

    // F1: Start live progress + SSE immediately and release the composer so
    // follow-up guidance can be sent while the blocking chat POST is in flight.
    setExpectingReply(true);
    setPreparingSend(false);
    inFlightRequestsRef.current += 1;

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

      const repliedImmediately = hasNewTerminalAskReply(returnedMessages, {
        knownMessageIds: knownMessageIdsRef.current,
        minSessionSequence: waitingAfterSequenceRef.current,
      });
      recordSeenMessages(returnedMessages);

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
              ? { ...entry, pending: false, uncertain: false, sentKnowledgeView: confirmedView }
              : entry,
          ),
        );
      }

      if (repliedImmediately) {
        if (res?.event_cursor) {
          cursorRef.current = String(res.event_cursor);
        }
        setExpectingReply(false);
        setLiveProgress(null);
        checkForNewProposals();
      } else {
        // Keep waiting (for example after mid-turn guidance ack or async gateway).
        setExpectingReply(true);
      }
    } catch (err) {
      const errCode = String(err?.code || err?.payload?.code || "").trim();
      if (err?.status === 409 && errCode === "thread_saved") {
        // C12: Switch to the fresh thread, show the plain notice, and always
        // keep the typed question in the composer so the person can resend.
        const savedSlug = extractPersonalPageSlug(
          err?.savedKnowledgePage || err?.payload?.saved_knowledge_page,
        );
        resetToFreshConversation({
          nextSessionKey: err?.freshSession?.sessionKey || apiClient.getAskSessionKey() || "",
          messages: [],
          notice: savedSlug
            ? {
                message: "Your previous Ask conversation was saved.",
                savedPageSlug: savedSlug,
              }
            : null,
        });
        setDraft(prev => (prev ? prev : text));
        setAskError(err?.message || THREAD_SAVED_NOTICE);
        onSavedConversation?.();
        if (historyOpen) {
          loadAskHistory();
        }
      } else if (isDefinitePreAcceptanceRefusal(err)) {
        setTimeline(prev =>
          prev.filter(
            entry =>
              !(
                entry.kind === "message" &&
                entry.clientRequestId === clientRequestId &&
                entry.pending
              ),
          ),
        );
        if (!reuseClientRequestId) {
          setDraft(prev => (prev ? prev : text));
        }
        setAskError(formatFailureMessage(err, "Could not send your question."));
        if (inFlightRequestsRef.current <= 1 && !liveProgressRef.current?.active) {
          setExpectingReply(false);
          setLiveProgress(null);
        }
      } else {
        // F1: 504 timeout or network interruption after possible acceptance.
        // Keep the user's message in the timeline (never drop it or put it back
        // into the draft), catch up via messages + live-progress, and keep SSE
        // open if the turn is active or accepted.
        let acceptedOrActive = false;
        try {
          const [history, progressSnap] = await Promise.all([
            apiClient
              .getAskMessages({ limit: 50, createIfMissing: false })
              .catch(() => null),
            apiClient
              .getAskLiveProgress({ createIfMissing: false })
              .catch(() => null),
          ]);
          if (history?.event_cursor) {
            cursorRef.current = String(history.event_cursor);
          }
          if (history?.thread_saved) {
            const savedSlug = extractPersonalPageSlug(history.saved_knowledge_page);
            const freshMessages = Array.isArray(history.messages) ? history.messages : [];
            const alreadyAcceptedInFresh = freshMessages.some(
              msg => String(msg?.client_request_id || "") === clientRequestId,
            );
            resetToFreshConversation({
              nextSessionKey: apiClient.getAskSessionKey() || "",
              messages: freshMessages,
              notice: {
                message: alreadyAcceptedInFresh
                  ? "Your previous Ask conversation was saved. Your question is continuing in this fresh conversation."
                  : "Your previous Ask conversation was saved. Your unsent question is back in the input box for this fresh conversation.",
                savedPageSlug: savedSlug,
              },
            });
            if (!alreadyAcceptedInFresh) {
              setDraft(prev => (prev ? prev : text));
            } else if (progressSnap?.active) {
              setLiveProgress(progressSnap);
              setExpectingReply(true);
              setStreamReconnectNonce(n => n + 1);
            }
            onSavedConversation?.();
            if (historyOpen) {
              loadAskHistory();
            }
            return;
          }
          const historyMessages = Array.isArray(history?.messages) ? history.messages : [];
          const gotReply =
            historyMessages.length > 0 ? applyIncomingMessages(historyMessages) : false;
          if (gotReply) {
            acceptedOrActive = true;
          } else {
            const acceptedInHistory = historyMessages.some(
              msg => String(msg?.client_request_id || "") === clientRequestId,
            );
            if (progressSnap?.active) {
              setLiveProgress(progressSnap);
              acceptedOrActive = true;
            }
            if (acceptedInHistory || progressSnap?.active) {
              acceptedOrActive = true;
              setExpectingReply(true);
              setStreamReconnectNonce(n => n + 1);
            }
          }
        } catch {
          // Fall through to uncertain-delivery retry state below.
        }
        if (!acceptedOrActive) {
          setTimeline(prev =>
            prev.map(entry =>
              entry.kind === "message" && entry.clientRequestId === clientRequestId
                ? { ...entry, pending: false, uncertain: true, retryKnowledgeView: outgoingView }
                : entry,
            ),
          );
          setAskError(
            "Connection dropped before confirmation. Retry to resend without duplicating an accepted question.",
          );
          if (inFlightRequestsRef.current <= 1) {
            setExpectingReply(false);
            setLiveProgress(null);
          }
        }
      }
    } finally {
      inFlightRequestsRef.current = Math.max(0, inFlightRequestsRef.current - 1);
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

  // Re-clamp dragged floating Ask window inside the viewport when the window resizes.
  useEffect(() => {
    if (!isOpen || docked || !floatingPos || typeof window === "undefined") return undefined;
    function handleViewportResize() {
      const winEl = windowRef.current;
      if (!winEl) return;
      const rect = winEl.getBoundingClientRect();
      setFloatingPos(prev => {
        if (!prev) return prev;
        const clamped = clampFloatingWindowPosition({
          left: prev.left,
          top: prev.top,
          width: rect.width,
          height: rect.height,
          viewportWidth: window.innerWidth,
          viewportHeight: window.innerHeight,
        });
        if (clamped.left === prev.left && clamped.top === prev.top) return prev;
        return clamped;
      });
    }
    window.addEventListener("resize", handleViewportResize);
    return () => window.removeEventListener("resize", handleViewportResize);
  }, [isOpen, docked, floatingPos]);

  if (mode === "closed") {
    return null;
  }

  if (isMinimized) {
    const pillContext = activeArticleRead
      ? activeSectionTitle || page?.title || page?.page || ""
      : "Knowledge";
    return (
      <button
        ref={pillRef}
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
      onKeyDown={e => {
        if (e.key === "Escape" && sectionInfoOpen) {
          e.preventDefault();
          e.stopPropagation();
          pendingFocusRef.current = "section-info-btn";
          setSectionInfoOpen(false);
          return;
        }
        if (e.key === "Escape" && historyOpen) {
          e.preventDefault();
          e.stopPropagation();
          historyAbortRef.current?.abort();
          pendingFocusRef.current = "history-btn";
          setHistoryOpen(false);
        }
      }}
    >
      <header
        className="kb-ask-header"
        data-testid="ask-drag-header"
        onPointerDown={handleHeaderPointerDown}
        onPointerMove={handleHeaderPointerMove}
        onPointerUp={handleHeaderPointerUp}
        onPointerCancel={handleHeaderPointerUp}
      >
        <div className="kb-ask-header-top">
          <span className="kb-ask-avatar" aria-hidden="true">
            TL
          </span>
          <div className="kb-ask-who">
            <strong>Team lead</strong>
            <small>
              {startingNewConversation
                ? "Saving conversation…"
                : expectingReply
                  ? "Working on your question…"
                  : "Ask · Knowledge"}
            </small>
          </div>
          <div className="kb-ask-header-actions">
            <button
              type="button"
              className={`kb-ask-icon-btn${docked ? " is-active" : ""}`}
              aria-pressed={docked}
              title={docked ? "Docked to the side — click to float" : "Dock to the side"}
              aria-label="Dock to the side"
              data-testid="ask-dock-btn"
              onClick={onToggleDock}
            >
              Dock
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
        </div>
        <div className="kb-ask-header-bar">
          <button
            ref={newConvBtnRef}
            type="button"
            className="kb-ask-header-btn"
            disabled={preparingSend || expectingReply || startingNewConversation}
            aria-busy={startingNewConversation ? "true" : undefined}
            data-testid="ask-new-conversation-btn"
            onClick={handleNewConversation}
          >
            {startingNewConversation ? "Saving…" : "New conversation"}
          </button>
          <button
            ref={historyBtnRef}
            type="button"
            className={`kb-ask-header-btn${historyOpen ? " is-active" : ""}`}
            aria-expanded={historyOpen}
            aria-controls="kb-ask-history-panel"
            data-testid="ask-history-btn"
            onClick={handleToggleHistory}
          >
            History
          </button>
        </div>
      </header>

      {askNotice || askError ? (
        <div className="kb-ask-banners" data-testid="ask-banners">
          {askNotice ? (
            <div className="kb-banner kb-banner-ok" role="status" data-testid="ask-saved-notice">
              <span>{askNotice.message}</span>
              {askNotice.savedPageSlug ? (
                <button
                  type="button"
                  className="kb-btn kb-btn-sm"
                  data-testid="ask-open-saved-page-btn"
                  onClick={event =>
                    onOpenPage?.("personal", askNotice.savedPageSlug, null, "", {
                      focusTitle: true,
                      focusOrigin: event.currentTarget,
                    })
                  }
                >
                  Open saved page
                </button>
              ) : null}
            </div>
          ) : null}
          {askError ? (
            <div className="kb-banner kb-banner-error" role="alert" data-testid="ask-error">
              <span>{askError}</span>
            </div>
          ) : null}
        </div>
      ) : null}

      {historyOpen ? (
        <div id="kb-ask-history-panel" className="kb-ask-history" data-testid="ask-history-panel">
          <div className="kb-ask-history-head">
            <div>
              <h2 id="kb-ask-history-heading" className="kb-ask-history-heading">
                Saved conversations
              </h2>
              <small>
                {historyTotal > 25
                  ? `Showing newest 25 of ${historyTotal}`
                  : "Newest saved Ask conversations (up to 25)"}
              </small>
            </div>
            <button
              ref={historyCloseBtnRef}
              type="button"
              className="kb-ask-icon-btn"
              onClick={() => {
                historyAbortRef.current?.abort();
                pendingFocusRef.current = "history-btn";
                setHistoryOpen(false);
              }}
              data-testid="ask-history-close-btn"
            >
              Back
            </button>
          </div>
          {historyError ? (
            <div className="kb-banner kb-banner-error" role="alert" data-testid="ask-history-error">
              <span>{historyError}</span>
              <button
                type="button"
                className="kb-btn kb-btn-sm"
                onClick={loadAskHistory}
              >
                Retry
              </button>
            </div>
          ) : null}
          {historyLoading ? (
            <div className="kb-ask-empty" role="status" aria-live="polite">
              Loading saved conversations…
            </div>
          ) : historyItems.length === 0 ? (
            <div className="kb-ask-empty" data-testid="ask-history-empty">
              No saved Ask conversations yet. Press <strong>New conversation</strong> after a chat to save it as a read-only personal page.
            </div>
          ) : (
            <ul
              className="kb-ask-history-list"
              aria-labelledby="kb-ask-history-heading"
              data-testid="ask-history-list"
            >
              {historyItems.map(item => {
                const whenIso = item.ended_at || item.updated_at_utc || item.started_at || "";
                const whenLabel = whenIso ? formatLocalTime(whenIso) : "";
                const countLabel = formatMessageCountLabel(item.message_count);
                const partCount = Number(item.part_count || 0);
                const partLabel = partCount > 1 ? `${partCount} parts` : "";
                const titleLabel = formatHistoryTitle(item);
                const trailingMeta = [countLabel, partLabel, item.last_page_title].filter(Boolean);
                return (
                  <li key={`${item.space || "personal"}/${item.page}`}>
                    <button
                      type="button"
                      className="kb-ask-history-item"
                      data-testid="ask-history-item"
                      data-page-slug={item.page}
                      onClick={() => {
                        pendingFocusRef.current = "history-btn";
                        setHistoryOpen(false);
                        onOpenPage?.(item.space || "personal", item.page, null, "", {
                          focusTitle: true,
                          focusOrigin: historyBtnRef.current,
                        });
                      }}
                    >
                      <span className="kb-ask-history-title">{titleLabel}</span>
                      <span className="kb-ask-history-meta">
                        {whenLabel ? <time dateTime={whenIso}>{whenLabel}</time> : null}
                        {whenLabel && trailingMeta.length > 0 ? " · " : ""}
                        {trailingMeta.join(" · ")}
                      </span>
                    </button>
                  </li>
                );
              })}
            </ul>
          )}
        </div>
      ) : (
        <>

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
                <span className="kb-ask-section-chip-group" data-testid="ask-section-chip-group">
                  <button
                    type="button"
                    className={`kb-ask-chip kb-ask-chip-btn${sectionPinned ? " is-pinned" : ""}`}
                    disabled={!shareView}
                    aria-pressed={sectionPinned}
                    data-testid="ask-chip-section"
                    onClick={onTogglePinSection}
                  >
                    <span className="kb-ask-chip-text">{sectionChip.titleText}</span>
                    <span className="kb-ask-chip-meta">
                      <span className="kb-ask-chip-sep" aria-hidden="true">{" · "}</span>
                      {sectionChip.showLockIcon ? (
                        <svg
                          className="kb-ask-chip-lock"
                          viewBox="0 0 16 16"
                          fill="none"
                          stroke="currentColor"
                          strokeWidth="1.6"
                          strokeLinecap="round"
                          strokeLinejoin="round"
                          aria-hidden="true"
                          data-testid="ask-chip-section-lock-icon"
                        >
                          <rect x="3" y="7" width="10" height="7" rx="1.5" />
                          <path d="M5 7V5a3 3 0 0 1 6 0v2" />
                        </svg>
                      ) : null}
                      <span>{sectionChip.statusLabel}</span>
                    </span>
                  </button>
                  <button
                    ref={sectionInfoBtnRef}
                    type="button"
                    className={`kb-ask-info-btn${sectionInfoOpen ? " is-active" : ""}`}
                    aria-label="About section context"
                    aria-haspopup="dialog"
                    aria-expanded={sectionInfoOpen}
                    aria-controls="kb-ask-section-info-popover"
                    data-testid="ask-chip-section-info-btn"
                    onClick={() => {
                      setSectionInfoOpen(prev => {
                        if (prev) {
                          pendingFocusRef.current = "section-info-btn";
                          return false;
                        }
                        return true;
                      });
                    }}
                  >
                    <span aria-hidden="true">i</span>
                  </button>
                </span>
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
                    disabled={!shareView}
                    aria-label="Remove selected passage"
                    title="Remove selection"
                    data-testid="ask-clear-selection-btn"
                    onClick={() => {
                      onClearSelection?.();
                      inputRef.current?.focus?.();
                    }}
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

      <div
        ref={logRef}
        className="kb-ask-log"
        role="log"
        aria-live="polite"
        aria-relevant="additions"
        data-testid="ask-log"
      >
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
                  {entry.uncertain ? (
                    <div className="kb-ask-retry-row" data-testid="ask-retry-row">
                      <span>Not confirmed</span>
                      <button
                        type="button"
                        className="kb-ask-retry-btn"
                        data-testid="ask-retry-btn"
                        onClick={() =>
                          handleSend(entry.content, {
                            reuseClientRequestId: entry.clientRequestId,
                            reuseKnowledgeView: entry.retryKnowledgeView ?? null,
                          })
                        }
                      >
                        Retry
                      </button>
                    </div>
                  ) : null}
                </div>
              </div>
            );
          }

          if (entry.role === "system" && entry.messageType === "guidance") {
            return (
              <div key={entry.id} className="kb-ask-divider" data-testid="ask-msg-guidance">
                <span>{entry.content}</span>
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

        <div
          className={`kb-ask-progress${expectingReply ? "" : " is-idle"}`}
          role="status"
          aria-live="polite"
          data-testid="ask-live-progress"
        >
          {expectingReply ? (
            progressSteps.length > 0 ? (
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
            )
          ) : null}
        </div>
      </div>

      <div className="kb-ask-quick" data-testid="ask-quick-actions">
        {ASK_QUICK_ACTIONS.map(action => (
          <button
            key={action.id}
            type="button"
            className="kb-ask-quick-btn"
            disabled={preparingSend || startingNewConversation}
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
          handleSend(draft, { returnFocusToInput: true });
        }}
      >
        <textarea
          ref={inputRef}
          rows={1}
          className="kb-ask-input"
          placeholder={
            expectingReply
              ? "Send follow-up guidance…"
              : "Ask about what you're reading…"
          }
          aria-label="Ask a question"
          aria-describedby="kb-ask-composer-hint"
          data-testid="ask-input"
          value={draft}
          onChange={e => setDraft(e.target.value)}
          onKeyDown={e => {
            if (shouldSendAskOnKeyDown(e)) {
              e.preventDefault();
              handleSend(draft);
            }
          }}
        />
        <span
          id="kb-ask-composer-hint"
          className="kb-sr-only"
          data-testid="ask-composer-hint"
        >
          {sendShortcut.textLabel} to send. Enter adds a new line.
        </span>
        <button
          type="submit"
          className="kb-ask-send-btn"
          disabled={preparingSend || startingNewConversation || !draft.trim()}
          title={`Send (${sendShortcut.textLabel})`}
          aria-label={`Send question (${sendShortcut.textLabel})`}
          aria-keyshortcuts={sendShortcut.ariaKeyshortcuts}
          data-testid="ask-send-btn"
        >
          <span>Send</span>
          <kbd className="kb-ask-send-shortcut" aria-hidden="true">
            {sendShortcut.badgeLabel}
          </kbd>
        </button>
      </form>
        </>
      )}

      {sectionInfoOpen && canShowSectionInfo ? (
        <div
          ref={sectionInfoPopoverRef}
          id="kb-ask-section-info-popover"
          className="kb-ask-section-info-popover"
          style={
            sectionInfoLayout
              ? { top: `${sectionInfoLayout.top}px`, maxHeight: `${sectionInfoLayout.maxHeight}px` }
              : undefined
          }
          tabIndex={-1}
          role="dialog"
          aria-modal="false"
          aria-labelledby="kb-ask-section-info-title"
          aria-describedby="kb-ask-section-info-explanation"
          data-testid="ask-section-info-popover"
        >
          <div className="kb-ask-section-info-head">
            <h2 id="kb-ask-section-info-title" className="kb-ask-section-info-title">
              Section context
            </h2>
            <button
              ref={sectionInfoCloseBtnRef}
              type="button"
              className="kb-ask-icon-btn kb-ask-section-info-close"
              aria-label="Close section context explanation"
              data-testid="ask-section-info-close-btn"
              onClick={() => {
                pendingFocusRef.current = "section-info-btn";
                setSectionInfoOpen(false);
              }}
            >
              Close
            </button>
          </div>
          <p
            id="kb-ask-section-info-explanation"
            className="kb-ask-section-info-copy"
            data-testid="ask-section-info-explanation"
          >
            {sectionChip.explanation}
          </p>
          <p className="kb-ask-section-info-summary">
            {sectionChip.summary}
          </p>
        </div>
      ) : null}
    </section>
  );
}
