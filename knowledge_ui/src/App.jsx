import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import DOMPurify from "dompurify";
import {
  NOT_REGISTERED_MESSAGE,
  PERSON_CHANGED_MESSAGE,
  SIGN_IN_REDIRECT_URL,
  createKnowledgeApiClient,
  formatFailureMessage,
} from "./api/session.mjs";
import { extractToc } from "./markdown/index.mjs";
import {
  DesignValidationError,
  VISUAL_LANGUAGE_REGISTRY,
  isSavedAskPage,
  resolvePageDesignLenient,
  rewriteDesignFrontMatter,
} from "./visual_language/index.mjs";
import {
  applyPreferencesToDocument,
  cycleReadingWidth,
  NARROW_LAYOUT_MEDIA_QUERY,
  formatLocationUrl,
  isNarrowLayout,
  loadPreferences,
  parseLocationState,
  prefersSystemHighContrast,
  resolveColorMode,
  resolveMermaidTheme,
  savePreferences,
  spaceLabel,
  titleFromSlug,
} from "./workspace/preferences.mjs";
import { SHORTCUT_KEYS, formatShortcut, handleWorkspaceKeydown } from "./workspace/shortcuts.mjs";
import { formatRefusalMessage } from "./workspace/proposals.mjs";
import { canMoveFocusFrom } from "./workspace/focus.mjs";
import {
  buildKnowledgeViewPayload,
  collectVisibleBlocksInSection,
  computeActiveSection,
  extractArticleSelection,
  isScrolledToBottom,
  resolveCitationTarget,
  resolveVisibleContainerRect,
  syncSelectionHighlight,
} from "./workspace/viewContext.mjs";
import { Sidebar } from "./components/Sidebar.jsx";
import { TocRail } from "./components/TocRail.jsx";
import { ArticleReader } from "./components/ArticleReader.jsx";
import { AskWindow } from "./components/AskWindow.jsx";
import { DesignPanel, defaultDesignForStyle } from "./components/DesignPanel.jsx";
import { RevisionDiffView } from "./components/RevisionDiffView.jsx";
import { WikiHealthView } from "./components/WikiHealthView.jsx";
import { ProposalsView } from "./components/ProposalsView.jsx";
import { CommandPalette } from "./components/CommandPalette.jsx";
import { PageEditorShell } from "./components/PageEditorShell.jsx";
import { PreferencesPopover } from "./components/PreferencesPopover.jsx";
import { ShortcutsDialog } from "./components/ShortcutsDialog.jsx";
import { QuietMarkdownEditor } from "./editor/QuietMarkdownEditor.jsx";

function pageMatchesSlug(pageObj, expectedSpace, expectedSlug) {
  if (!pageObj || pageObj.space !== expectedSpace) return false;
  if (pageObj.page === expectedSlug) return true;
  const redirectedFrom = String(pageObj.redirected_from || "").trim();
  return Boolean(
    redirectedFrom &&
      (redirectedFrom === expectedSlug || redirectedFrom === `${expectedSpace}/${expectedSlug}`),
  );
}

function preserveRedirectedFrom(nextPage, previousPage) {
  if (!nextPage) return nextPage;
  if (!nextPage.redirected_from && previousPage?.redirected_from) {
    return { ...nextPage, redirected_from: previousPage.redirected_from };
  }
  return nextPage;
}

export function KnowledgeApp({
  VisualEditorComponent = QuietMarkdownEditor,
  apiClient: providedApiClient = null,
  dompurify = DOMPurify,
} = {}) {
  const [prefs, setPrefs] = useState(() => applyPreferencesToDocument(loadPreferences()));
  const [bootState, setBootState] = useState({ status: "loading", session: null, error: "" });
  const [sessionBanner, setSessionBanner] = useState(null);

  const initialLoc = useMemo(() => parseLocationState(window.location.search), []);
  const [view, setView] = useState(initialLoc.view); // "article" | "proposals" | "health"
  const [space, setSpace] = useState(initialLoc.space);
  const [selectedSlug, setSelectedSlug] = useState(initialLoc.page);
  const [selectedRevision, setSelectedRevision] = useState(initialLoc.revision);

  // Directory state
  const [dirStatus, setDirStatus] = useState("active");
  const [dirQuery, setDirQuery] = useState("");
  const [dirOffset, setDirOffset] = useState(0);
  const [dirPages, setDirPages] = useState([]);
  const [dirTotal, setDirTotal] = useState(0);
  const [loadingList, setLoadingList] = useState(false);
  const [listError, setListError] = useState("");
  const [listTick, setListTick] = useState(0);

  // Active article & mode state
  const [page, setPage] = useState(null);
  const [loadingPage, setLoadingPage] = useState(false);
  const [pageError, setPageError] = useState("");
  const [pageNotFound, setPageNotFound] = useState(false);
  const [pageTick, setPageTick] = useState(0);

  const [subMode, setSubMode] = useState("read"); // "read" | "history" | "edit" | "create"
  const [createSeed, setCreateSeed] = useState(null);
  const [createSeedSeq, setCreateSeedSeq] = useState(0);
  const [actionBusy, setActionBusy] = useState(false);
  const [statusNotice, setStatusNotice] = useState("");

  // Proposals badge, palette, preferences popover, design panel, toast, export, TOC active slug
  const [pendingProposals, setPendingProposals] = useState(0);
  const [paletteOpen, setPaletteOpen] = useState(false);
  const [shortcutsOpen, setShortcutsOpen] = useState(false);
  const [prefsOpen, setPrefsOpen] = useState(false);
  // On narrow screens the sidebar is a drawer opened from the top bar. It is
  // closed by default and separate from the saved sidebar preference, which
  // only applies when the sidebar sits beside the article.
  const [narrowLayout, setNarrowLayout] = useState(() => isNarrowLayout(window));
  const [navDrawerOpen, setNavDrawerOpen] = useState(false);
  const [designOpen, setDesignOpen] = useState(false);
  const [designDraft, setDesignDraft] = useState(null);
  const [previewDesignsOff, setPreviewDesignsOff] = useState(false);
  const [designSaving, setDesignSaving] = useState(false);
  const [designError, setDesignError] = useState("");
  const [designErrorCode, setDesignErrorCode] = useState("");
  const [designFlags, setDesignFlags] = useState([]);
  const [designPendingAction, setDesignPendingAction] = useState("save");
  const [toastMessage, setToastMessage] = useState("");
  const [mediaTick, setMediaTick] = useState(0);
  const [exportBusy, setExportBusy] = useState(false);
  const [exportNotice, setExportNotice] = useState("");
  const [activeHeadingSlug, setActiveHeadingSlug] = useState("");

  // Ask window & live view-context state
  const [askMode, setAskMode] = useState("closed"); // "closed" | "open" | "minimized"
  const [askDocked, setAskDocked] = useState(false);
  const [askShareView, setAskShareView] = useState(true);
  const [askPinnedSection, setAskPinnedSection] = useState("");
  const [askActiveSection, setAskActiveSection] = useState("");
  const [askBlocksInView, setAskBlocksInView] = useState([]);
  const [askSelection, setAskSelection] = useState(null);
  const [renderedMeta, setRenderedMeta] = useState({
    sections: [],
    sectionTitles: {},
    blockLabels: {},
  });

  const previewCacheRef = useRef(new Map());
  const canvasRef = useRef(null);
  const articleBodyRef = useRef(null);
  const articleTitleRef = useRef(null);
  const missingPageTitleRef = useRef(null);
  const pageErrorRetryRef = useRef(null);
  const loadInFlightRef = useRef(false);
  const skipNextArticleLoadKeyRef = useRef("");
  const pendingTitleFocusTargetRef = useRef(null);
  const pendingStatusErrorFocusRef = useRef(null);
  const [titleFocusTick, setTitleFocusTick] = useState(0);
  const pendingFragmentRef = useRef("");
  const flashTimerRef = useRef(null);
  const flashTargetRef = useRef(null);
  const editorDirtyRef = useRef(false);
  const toastTimerRef = useRef(null);
  const prefsRef = useRef(prefs);
  prefsRef.current = prefs;
  const narrowLayoutRef = useRef(narrowLayout);
  narrowLayoutRef.current = narrowLayout;
  const navToggleBtnRef = useRef(null);
  const currentUrlRef = useRef(formatLocationUrl(initialLoc));
  const subModeRef = useRef(subMode);
  subModeRef.current = subMode;
  const activeNavRef = useRef({
    view: initialLoc.view,
    space: initialLoc.space,
    slug: initialLoc.page,
    revision: initialLoc.revision,
  });
  activeNavRef.current = { view, space, slug: selectedSlug, revision: selectedRevision };
  const articleStateRef = useRef({ page: null, pageError: "", pageNotFound: false });
  articleStateRef.current = { page, pageError, pageNotFound };
  const latestActionRef = useRef(0);

  const markNavigation = useCallback(nextNav => {
    latestActionRef.current += 1;
    activeNavRef.current = nextNav;
    skipNextArticleLoadKeyRef.current = "";
    pendingTitleFocusTargetRef.current = null;
    pendingStatusErrorFocusRef.current = null;
    setActionBusy(false);
    // Going somewhere closes the narrow-screen drawer so the destination is visible.
    setNavDrawerOpen(false);
  }, []);

  const isSameActiveArticle = useCallback((targetSpace, targetSlug, expectedRevision = null) => {
    if (activeNavRef.current.view !== "article") return false;
    if (activeNavRef.current.space !== targetSpace) return false;
    if (activeNavRef.current.slug !== targetSlug) return false;
    if (subModeRef.current === "create" || subModeRef.current === "edit") return false;
    const currentRev = activeNavRef.current.revision ?? null;
    return currentRev === null || (expectedRevision !== null && currentRev === expectedRevision);
  }, []);

  const handleEditorDirtyChange = useCallback(dirty => {
    editorDirtyRef.current = Boolean(dirty);
  }, []);

  const confirmDiscardDraft = useCallback(() => {
    if (!editorDirtyRef.current) return true;
    if (typeof window.confirm !== "function") return true;
    const ok = window.confirm("You have unsaved changes. Discard your draft?");
    if (ok) editorDirtyRef.current = false;
    return ok;
  }, []);

  const handleUnauthorized = useCallback(info => {
    if (info?.reason === "person_changed") {
      // Unmount the entire workspace immediately so no views, topbar name,
      // proposal lists, or background timers survive an account switch (C69, C72).
      latestActionRef.current += 1;
      activeNavRef.current = { view: "none", space: "", slug: "", revision: null };
      pendingTitleFocusTargetRef.current = null;
      pendingStatusErrorFocusRef.current = null;
      loadInFlightRef.current = false;
      subModeRef.current = "read";
      previewCacheRef.current.clear();
      editorDirtyRef.current = false;
      setActionBusy(false);
      setSessionBanner(null);
      setPage(null);
      setDirPages([]);
      setDirTotal(0);
      setPendingProposals(0);
      setPrefsOpen(false);
      setShortcutsOpen(false);
      setNavDrawerOpen(false);
      setDesignOpen(false);
      setDesignDraft(null);
      setPreviewDesignsOff(false);
      setDesignError("");
      setDesignErrorCode("");
      setDesignFlags([]);
      setToastMessage("");
      setAskMode("closed");
      setAskDocked(false);
      setAskPinnedSection("");
      setAskActiveSection("");
      setAskBlocksInView([]);
      setAskSelection(null);
      syncSelectionHighlight(null);
      setSubMode("read");
      setCreateSeed(null);
      setBootState({
        status: "person_changed",
        session: null,
        error: PERSON_CHANGED_MESSAGE,
      });
      return;
    }
    setSessionBanner({
      kind: "expired",
      message:
        "Your sign-in session expired. Sign in again in Web Chat, then retry saving — your open draft is still here.",
    });
  }, []);

  const handleSessionRestored = useCallback(() => {
    setSessionBanner(prev => (prev?.kind === "expired" ? null : prev));
  }, []);

  const apiClient = useMemo(
    () =>
      providedApiClient ||
      createKnowledgeApiClient({
        onUnauthorized: handleUnauthorized,
        onSessionRestored: handleSessionRestored,
      }),
    [providedApiClient, handleUnauthorized, handleSessionRestored],
  );

  // Sync preferences to DOM + localStorage
  const updatePrefs = useCallback(nextPrefs => {
    const saved = savePreferences(nextPrefs);
    applyPreferencesToDocument(saved);
    setPrefs(saved);
  }, []);

  const showToast = useCallback(message => {
    setToastMessage(String(message || ""));
    if (toastTimerRef.current) clearTimeout(toastTimerRef.current);
    toastTimerRef.current = setTimeout(() => {
      setToastMessage("");
      toastTimerRef.current = null;
    }, 2400);
  }, []);

  useEffect(() => {
    return () => {
      if (toastTimerRef.current) clearTimeout(toastTimerRef.current);
      if (flashTimerRef.current) clearTimeout(flashTimerRef.current);
      syncSelectionHighlight(null);
    };
  }, []);

  // Re-apply System appearance and OS high-contrast changes live.
  useEffect(() => {
    if (typeof window.matchMedia !== "function") return undefined;
    const darkMq = window.matchMedia("(prefers-color-scheme: dark)");
    const contrastMq = window.matchMedia("(prefers-contrast: more)");
    const onMediaChange = () => {
      applyPreferencesToDocument(prefsRef.current);
      setMediaTick(t => t + 1);
    };
    const narrowMq = window.matchMedia(NARROW_LAYOUT_MEDIA_QUERY);
    const onNarrowChange = () => {
      setNarrowLayout(Boolean(narrowMq.matches));
      if (!narrowMq.matches) setNavDrawerOpen(false);
    };
    darkMq.addEventListener?.("change", onMediaChange);
    contrastMq.addEventListener?.("change", onMediaChange);
    narrowMq.addEventListener?.("change", onNarrowChange);
    return () => {
      darkMq.removeEventListener?.("change", onMediaChange);
      contrastMq.removeEventListener?.("change", onMediaChange);
      narrowMq.removeEventListener?.("change", onNarrowChange);
    };
  }, []);

  const colorMode = useMemo(
    () => resolveColorMode(prefs.mode, typeof window !== "undefined" ? window : undefined),
    [prefs.mode, mediaTick],
  );

  const systemHighContrast = useMemo(
    () => prefersSystemHighContrast(typeof window !== "undefined" ? window : undefined),
    [mediaTick],
  );

  const mermaidTheme = useMemo(
    () => resolveMermaidTheme(prefs, typeof window !== "undefined" ? window : undefined),
    [prefs, mediaTick],
  );

  const savedPageDesign = useMemo(
    () => (page?.body ? resolvePageDesignLenient(page.body) : null),
    [page?.body],
  );
  const pageIsSavedAsk = useMemo(() => Boolean(page && isSavedAskPage(page)), [page]);

  useEffect(() => {
    if (pageIsSavedAsk) {
      setDesignOpen(false);
      setPreviewDesignsOff(false);
    }
  }, [pageIsSavedAsk]);

  useEffect(() => {
    setDesignDraft(savedPageDesign || defaultDesignForStyle(VISUAL_LANGUAGE_REGISTRY.default_style));
    setPreviewDesignsOff(false);
    setDesignError("");
    setDesignErrorCode("");
    setDesignFlags([]);
    setAskPinnedSection("");
    setAskSelection(null);
    syncSelectionHighlight(null);
  }, [page?.space, page?.page, page?.revision, page?.shown_revision, savedPageDesign]);

  // Keep CSS Custom Highlight (`::highlight(askctx)`) in sync with Ask selection.
  useEffect(() => {
    if (askMode === "open" && askSelection?.range) {
      syncSelectionHighlight(askSelection.range);
    } else {
      syncSelectionHighlight(null);
    }
  }, [askMode, askSelection]);

  const recomputeAskContext = useCallback(() => {
    const bodyEl = articleBodyRef.current;
    if (!bodyEl || view !== "article" || subMode !== "read" || !page) {
      setAskActiveSection("");
      setAskBlocksInView([]);
      return;
    }
    const sectionElements = Array.from(bodyEl.querySelectorAll("section[data-kb-section]"));
    const canvasEl = canvasRef.current;
    const rawContainerRect =
      canvasEl && typeof canvasEl.getBoundingClientRect === "function"
        ? canvasEl.getBoundingClientRect()
        : null;
    const viewportHeight = typeof window !== "undefined" ? window.innerHeight : 800;
    const containerRect = resolveVisibleContainerRect(rawContainerRect, viewportHeight);
    const docEl = typeof document !== "undefined" ? document.documentElement : null;
    const bodyScrollHeight =
      typeof document !== "undefined" ? document.body?.scrollHeight || 0 : 0;
    const windowScrollHeight = Math.max(docEl?.scrollHeight || 0, bodyScrollHeight);
    const windowScrollTop =
      typeof window !== "undefined"
        ? window.scrollY ?? window.pageYOffset ?? docEl?.scrollTop ?? 0
        : 0;
    const atScrollBottom =
      isScrolledToBottom({
        scrollTop: windowScrollTop,
        clientHeight: viewportHeight,
        scrollHeight: windowScrollHeight,
      }) ||
      isScrolledToBottom({
        scrollTop: canvasEl?.scrollTop || 0,
        clientHeight: canvasEl?.clientHeight || 0,
        scrollHeight: canvasEl?.scrollHeight || 0,
      });

    const nextSection = computeActiveSection({
      sections: renderedMeta.sections,
      sectionElements,
      containerRect,
      pinnedSlug: askPinnedSection,
      selectionSectionSlug: askSelection?.sectionSlug || "",
      atScrollBottom,
    });
    setAskActiveSection(prev => (prev === nextSection ? prev : nextSection));

    const activeEl = sectionElements.find(
      el => el.getAttribute("data-kb-section") === nextSection,
    );
    const nextBlocks = activeEl
      ? collectVisibleBlocksInSection({
          sectionElement: activeEl,
          containerRect,
          blockLabels: renderedMeta.blockLabels,
        })
      : [];
    setAskBlocksInView(prev => {
      if (
        prev.length === nextBlocks.length &&
        prev.every((b, idx) => b.id === nextBlocks[idx].id && b.label === nextBlocks[idx].label)
      ) {
        return prev;
      }
      return nextBlocks;
    });
  }, [view, subMode, page, renderedMeta, askPinnedSection, askSelection]);

  useEffect(() => {
    if (askMode === "closed") return undefined;
    recomputeAskContext();
    let rafId = 0;
    const schedule = () => {
      if (rafId) return;
      rafId = window.requestAnimationFrame(() => {
        rafId = 0;
        recomputeAskContext();
      });
    };
    const canvasEl = canvasRef.current;
    canvasEl?.addEventListener?.("scroll", schedule, { passive: true });
    window.addEventListener("scroll", schedule, { passive: true });
    window.addEventListener("resize", schedule, { passive: true });
    return () => {
      if (rafId) window.cancelAnimationFrame(rafId);
      canvasEl?.removeEventListener?.("scroll", schedule);
      window.removeEventListener("scroll", schedule);
      window.removeEventListener("resize", schedule);
    };
  }, [askMode, askDocked, recomputeAskContext]);

  const designReturnFocusRef = useRef(null);
  const askReturnFocusRef = useRef(null);

  const restoreFocusTo = useCallback((el, fallbackSelector) => {
    if (typeof document === "undefined") return;
    const focusTarget = () => {
      if (el && el.isConnected && typeof el.focus === "function") {
        el.focus();
        return;
      }
      if (fallbackSelector) {
        const fallback = document.querySelector(fallbackSelector);
        fallback?.focus?.();
      }
    };
    if (typeof window !== "undefined" && typeof window.requestAnimationFrame === "function") {
      window.requestAnimationFrame(focusTarget);
    } else {
      setTimeout(focusTarget, 0);
    }
  }, []);

  // One toggle for the top-bar button and the `[` key: the drawer on narrow
  // screens, the saved sidebar preference everywhere else.
  const handleToggleSidebar = useCallback(() => {
    if (narrowLayoutRef.current) {
      setNavDrawerOpen(open => !open);
      return;
    }
    const current = prefsRef.current;
    updatePrefs({ ...current, sidebar: !current.sidebar });
  }, [updatePrefs]);

  const handleCloseNavDrawer = useCallback(() => {
    setNavDrawerOpen(false);
    restoreFocusTo(navToggleBtnRef.current, '[data-testid="toggle-sidebar-btn"]');
  }, [restoreFocusTo]);

  // `/` shows the sidebar first when it is hidden, then puts the cursor in its search box.
  const handleFocusSearch = useCallback(() => {
    if (narrowLayoutRef.current) {
      setNavDrawerOpen(true);
    } else if (!prefsRef.current.sidebar) {
      updatePrefs({ ...prefsRef.current, sidebar: true });
    }
    restoreFocusTo(null, '[data-testid="sidebar-search"]');
  }, [updatePrefs, restoreFocusTo]);

  // Opening the drawer moves keyboard focus into it, unless a control inside
  // (the search box after `/`) is already taking it.
  useEffect(() => {
    if (!narrowLayout || !navDrawerOpen || typeof document === "undefined") return;
    const sidebarEl = document.getElementById("kb-sidebar");
    if (sidebarEl && !sidebarEl.contains(document.activeElement)) sidebarEl.focus?.();
  }, [narrowLayout, navDrawerOpen]);

  const handleOpenAsk = useCallback(
    ({ pinSection = "", selection: nextSel = undefined } = {}) => {
      if (typeof document !== "undefined" && askMode === "closed") {
        const active = document.activeElement;
        if (active && active !== document.body && active !== document.documentElement) {
          askReturnFocusRef.current = active;
        }
      }
      if (nextSel !== undefined) {
        setAskSelection(nextSel);
      } else if (
        articleBodyRef.current &&
        typeof window !== "undefined" &&
        typeof window.getSelection === "function"
      ) {
        const extracted = extractArticleSelection({
          selection: window.getSelection(),
          articleRoot: articleBodyRef.current,
        });
        if (extracted) {
          setAskSelection(extracted);
        }
      }
      if (pinSection) {
        setAskPinnedSection(pinSection);
      }
      setAskMode("open");
    },
    [askMode],
  );

  const handleMinimizeAsk = useCallback(() => {
    setAskMode("minimized");
    setAskDocked(false);
  }, []);

  const handleCloseAsk = useCallback(() => {
    const returnEl = askReturnFocusRef.current;
    askReturnFocusRef.current = null;
    setAskMode("closed");
    setAskDocked(false);
    setAskPinnedSection("");
    setAskSelection(null);
    syncSelectionHighlight(null);
    restoreFocusTo(returnEl, '[data-testid="ask-topbar-btn"]');
  }, [restoreFocusTo]);

  const handleToggleAsk = useCallback(() => {
    if (askMode === "open") {
      handleMinimizeAsk();
    } else {
      handleOpenAsk();
    }
  }, [askMode, handleMinimizeAsk, handleOpenAsk]);

  const handleToggleAskDock = useCallback(() => {
    setAskDocked(prev => {
      const next = !prev;
      if (next) {
        setDesignOpen(false);
        setPreviewDesignsOff(false);
      }
      return next;
    });
  }, []);

  const handleNavigateCitation = useCallback(citation => {
    const bodyEl = articleBodyRef.current;
    if (!bodyEl) return false;
    const target = resolveCitationTarget(bodyEl, {
      fragment: citation?.fragment || "",
      quoteText: citation?.quoteText || "",
    });
    if (!target) return false;
    if (flashTargetRef.current && flashTargetRef.current !== target) {
      flashTargetRef.current.classList.remove("kb-citation-flash");
    }
    if (flashTimerRef.current) {
      clearTimeout(flashTimerRef.current);
      flashTimerRef.current = null;
    }
    target.scrollIntoView?.({ behavior: "smooth", block: "center" });
    target.classList.remove("kb-citation-flash");
    // Trigger reflow so repeated clicks on the same citation replay the flash.
    void target.offsetWidth;
    target.classList.add("kb-citation-flash");
    flashTargetRef.current = target;
    flashTimerRef.current = setTimeout(() => {
      target.classList.remove("kb-citation-flash");
      flashTimerRef.current = null;
    }, 1800);
    return true;
  }, []);

  // Scroll to a deferred citation fragment after navigating to another page (C14).
  useEffect(() => {
    const frag = pendingFragmentRef.current;
    if (!frag || !articleBodyRef.current || view !== "article" || subMode !== "read") return;
    pendingFragmentRef.current = "";
    handleNavigateCitation({ fragment: frag, quoteText: "" });
  }, [renderedMeta, view, subMode, handleNavigateCitation]);

  useEffect(() => {
    if (view !== "article" || subMode !== "read") {
      setDesignOpen(false);
      setPreviewDesignsOff(false);
    }
  }, [view, subMode]);

  // Bootstrap session on mount
  useEffect(() => {
    let cancelled = false;
    apiClient
      .bootstrap()
      .then(res => {
        if (cancelled) return;
        setBootState({ status: res.status, session: res.session || null, error: "" });
      })
      .catch(err => {
        if (cancelled) return;
        setBootState({
          status: "error",
          session: null,
          error: formatFailureMessage(err, "Could not start the Knowledge workspace."),
        });
      });
    return () => {
      cancelled = true;
      apiClient.reset();
    };
  }, [apiClient]);

  // Global workspace shortcuts (Cmd/Ctrl+K, Esc, W, [, /, ?, Cmd/Ctrl+J)
  useEffect(() => {
    function onKeyDown(e) {
      handleWorkspaceKeydown(e, {
        paletteOpen,
        shortcutsOpen,
        prefsOpen,
        navDrawerOpen: narrowLayout && navDrawerOpen,
        designOpen,
        askOpen: askMode === "open",
        singleKeyShortcuts: prefsRef.current.singleKeyShortcuts !== false,
        onTogglePalette: () => {
          setShortcutsOpen(false);
          setPaletteOpen(o => {
            if (!o) setPrefsOpen(false);
            return !o;
          });
        },
        onClosePrefs: () => setPrefsOpen(false),
        onCloseNavDrawer: handleCloseNavDrawer,
        onFocusSearch: handleFocusSearch,
        onShowShortcuts: () => setShortcutsOpen(true),
        onCloseShortcuts: () => setShortcutsOpen(false),
        onCloseDesign: () => {
          const returnEl = designReturnFocusRef.current;
          designReturnFocusRef.current = null;
          setDesignOpen(false);
          setPreviewDesignsOff(false);
          restoreFocusTo(returnEl, '[data-testid="design-panel-btn"]');
        },
        onToggleAsk: handleToggleAsk,
        onMinimizeAsk: handleMinimizeAsk,
        onCycleWidth: () => {
          const current = prefsRef.current;
          const next = cycleReadingWidth(current.width);
          updatePrefs({ ...current, width: next.width });
          showToast(`Reading width: ${next.label}`);
        },
        onToggleSidebar: handleToggleSidebar,
      });
    }
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [
    paletteOpen,
    shortcutsOpen,
    prefsOpen,
    narrowLayout,
    navDrawerOpen,
    designOpen,
    askMode,
    handleToggleAsk,
    handleMinimizeAsk,
    handleToggleSidebar,
    handleCloseNavDrawer,
    handleFocusSearch,
    restoreFocusTo,
    updatePrefs,
    showToast,
  ]);

  // Warn before closing or refreshing the tab while a draft has unsaved changes (C77.2).
  useEffect(() => {
    function onBeforeUnload(e) {
      if (!editorDirtyRef.current) return undefined;
      e.preventDefault();
      e.returnValue = "";
      return "";
    }
    window.addEventListener("beforeunload", onBeforeUnload);
    return () => window.removeEventListener("beforeunload", onBeforeUnload);
  }, []);

  // Browser Back/Forward support
  useEffect(() => {
    function onPopState() {
      if (!confirmDiscardDraft()) {
        window.history.pushState(null, "", currentUrlRef.current);
        return;
      }
      const next = parseLocationState(window.location.search);
      currentUrlRef.current = formatLocationUrl(next);
      const wasCreate = subModeRef.current === "create";
      subModeRef.current = "read";
      markNavigation({
        view: next.view,
        space: next.space,
        slug: next.page,
        revision: next.revision,
      });
      setView(next.view);
      setSpace(next.space);
      setSelectedSlug(next.page);
      setSelectedRevision(next.revision);
      setSubMode("read");
      if (wasCreate) setPageTick(t => t + 1);
    }
    window.addEventListener("popstate", onPopState);
    return () => window.removeEventListener("popstate", onPopState);
  }, [confirmDiscardDraft, markNavigation]);

  const pushUrl = useCallback((next, { replace = false } = {}) => {
    const url = formatLocationUrl(next);
    currentUrlRef.current = url;
    if (window.location.pathname + window.location.search === url) return;
    if (replace) window.history.replaceState(null, "", url);
    else window.history.pushState(null, "", url);
  }, []);

  // Load proposal counts gently once ready
  useEffect(() => {
    if (bootState.status !== "ready") return undefined;
    const ac = new AbortController();
    const fetchCounts = () => {
      apiClient
        .counts({ signal: ac.signal })
        .then(res => {
          if (!ac.signal.aborted && typeof res?.pending_proposals === "number") {
            setPendingProposals(res.pending_proposals);
          }
        })
        .catch(() => {});
    };
    fetchCounts();
    const timer = setInterval(fetchCounts, 30000);
    return () => {
      clearInterval(timer);
      ac.abort();
    };
  }, [bootState.status, apiClient]);

  // Load sidebar directory (abortable on query/space/status change)
  useEffect(() => {
    if (bootState.status !== "ready") return undefined;
    const ac = new AbortController();
    const timer = setTimeout(() => {
      setLoadingList(true);
      setListError("");
      apiClient
        .listPages({
          space,
          status: dirStatus,
          query: dirQuery.trim(),
          offset: dirOffset,
          signal: ac.signal,
        })
        .then(res => {
          if (ac.signal.aborted) return;
          setDirPages(Array.isArray(res?.pages) ? res.pages : []);
          setDirTotal(Number(res?.total ?? 0));
          setListError("");
        })
        .catch(err => {
          if (ac.signal.aborted) return;
          setDirPages([]);
          setDirTotal(0);
          setListError(formatFailureMessage(err, "Could not load pages."));
        })
        .finally(() => {
          if (!ac.signal.aborted) setLoadingList(false);
        });
    }, dirQuery ? 120 : 0);
    return () => {
      clearTimeout(timer);
      ac.abort();
    };
  }, [bootState.status, apiClient, space, dirStatus, dirQuery, dirOffset, listTick]);

  // Load current article (subMode intentionally excluded so entering Edit never refetches and flips isDirty, F6).
  useEffect(() => {
    if (bootState.status !== "ready" || view !== "article") {
      loadInFlightRef.current = false;
      return undefined;
    }
    if (subModeRef.current === "create") {
      loadInFlightRef.current = false;
      return undefined;
    }
    const loadKey = `${space}/${selectedSlug}/${selectedRevision ?? "null"}`;
    if (skipNextArticleLoadKeyRef.current === loadKey) {
      skipNextArticleLoadKeyRef.current = "";
      loadInFlightRef.current = false;
      setLoadingPage(false);
      return undefined;
    }
    const ac = new AbortController();
    loadInFlightRef.current = true;
    setLoadingPage(true);
    setPageError("");
    setPageNotFound(false);
    apiClient
      .readPage(space, selectedSlug, { revision: selectedRevision, signal: ac.signal })
      .then(res => {
        if (ac.signal.aborted) return;
        const loaded = res?.page || null;
        setPage(loaded);
        if (loaded) {
          previewCacheRef.current.set(`${loaded.space}/${loaded.page}`, loaded);
        }
      })
      .catch(err => {
        if (ac.signal.aborted) return;
        setPage(null);
        if (err?.status === 404 || err?.code === "not_found") {
          setPageNotFound(true);
        } else {
          setPageError(formatFailureMessage(err, "Could not load this page."));
        }
      })
      .finally(() => {
        if (!ac.signal.aborted) {
          loadInFlightRef.current = false;
          setLoadingPage(false);
        }
      });
    return () => {
      ac.abort();
      loadInFlightRef.current = false;
    };
  }, [bootState.status, apiClient, view, space, selectedSlug, selectedRevision, pageTick]);

  // Deferred post-load keyboard focus onto the newly loaded article heading (#374, C01, C02).
  // Declared after the article-load effect so loadInFlightRef is already set synchronously
  // whenever this commit starts a fetch (e.g., returning from Wiki health or switching revisions).
  useEffect(() => {
    const pending = pendingTitleFocusTargetRef.current;
    if (!pending) return;
    if (pending.navId !== latestActionRef.current) {
      pendingTitleFocusTargetRef.current = null;
      return;
    }
    if (loadInFlightRef.current || loadingPage) {
      return;
    }
    if (pageNotFound) {
      pendingTitleFocusTargetRef.current = null;
      if (pending.focusMissingOnNotFound && canMoveFocusFrom(pending.allowedOrigins)) {
        missingPageTitleRef.current?.focus?.();
      }
      return;
    }
    if (pageError || view !== "article" || subMode !== "read") {
      pendingTitleFocusTargetRef.current = null;
      return;
    }
    if (!pageMatchesSlug(page, pending.space, pending.slug)) {
      return;
    }
    const shownRev = Number(page.shown_revision || page.revision || 0);
    const currentRev = Number(page.revision || 0);
    const revisionMatches =
      pending.revision === null
        ? shownRev === currentRev
        : shownRev === Number(pending.revision);
    if (!revisionMatches) {
      return;
    }
    pendingTitleFocusTargetRef.current = null;
    if (canMoveFocusFrom(pending.allowedOrigins)) {
      articleTitleRef.current?.focus?.();
    }
  }, [
    view,
    subMode,
    loadingPage,
    pageError,
    pageNotFound,
    page?.space,
    page?.page,
    page?.redirected_from,
    page?.revision,
    page?.shown_revision,
    titleFocusTick,
  ]);

  // Move focus to the error banner's Retry button when Archive/Restore or Retry fails (#368, C02, C07).
  useEffect(() => {
    const pending = pendingStatusErrorFocusRef.current;
    if (!pending) return;
    if (loadInFlightRef.current || loadingPage || actionBusy) return;
    if (pending.actionId !== latestActionRef.current || !pageError) {
      pendingStatusErrorFocusRef.current = null;
      return;
    }
    pendingStatusErrorFocusRef.current = null;
    if (canMoveFocusFrom()) {
      pageErrorRetryRef.current?.focus?.();
    }
  }, [pageError, loadingPage, actionBusy, pageTick]);

  const headings = useMemo(() => {
    if (view !== "article" || subMode !== "read" || !page?.body) return [];
    return extractToc(page.body);
  }, [view, subMode, page?.body]);

  useEffect(() => {
    if (headings.length === 0 || typeof IntersectionObserver !== "function") {
      setActiveHeadingSlug("");
      return undefined;
    }
    setActiveHeadingSlug(headings[0]?.slug || "");
    const root = articleBodyRef.current;
    const els = root ? Array.from(root.querySelectorAll("[data-heading-slug]")) : [];
    if (els.length === 0) return undefined;
    const observer = new IntersectionObserver(
      entries => {
        const visible = entries.find(e => e.isIntersecting);
        if (visible?.target) {
          const slug = visible.target.getAttribute("data-heading-slug") || "";
          if (slug) setActiveHeadingSlug(slug);
        }
      },
      { rootMargin: "0px 0px -70% 0px", threshold: 0.1 },
    );
    for (const el of els) observer.observe(el);
    return () => observer.disconnect();
  }, [headings, page?.space, page?.page, page?.revision, page?.shown_revision]);

  const openPage = useCallback(
    (targetSpace, targetSlug, revision = null, { focusTitle = false, focusOrigin = null } = {}) => {
      if (!confirmDiscardDraft()) return;
      const nextSpace = targetSpace === "personal" ? "personal" : "team";
      const nextSlug = String(targetSlug || "home").trim() || "home";
      const wasCreate = subModeRef.current === "create";
      const prevNav = activeNavRef.current;
      const sameTarget =
        prevNav.view === "article" &&
        prevNav.space === nextSpace &&
        prevNav.slug === nextSlug &&
        (prevNav.revision ?? null) === (revision ?? null);
      const needsRetryAfterFailure =
        sameTarget &&
        Boolean(
          articleStateRef.current.pageError ||
            articleStateRef.current.pageNotFound ||
            !articleStateRef.current.page,
        );
      subModeRef.current = "read";
      markNavigation({ view: "article", space: nextSpace, slug: nextSlug, revision });
      if (focusTitle) {
        pendingTitleFocusTargetRef.current = {
          space: nextSpace,
          slug: nextSlug,
          revision,
          navId: latestActionRef.current,
          allowedOrigins: focusOrigin ? [focusOrigin] : [],
        };
        setTitleFocusTick(t => t + 1);
      }
      setView("article");
      setSpace(nextSpace);
      setSelectedSlug(nextSlug);
      setSelectedRevision(revision);
      setSubMode("read");
      setStatusNotice("");
      if (wasCreate || needsRetryAfterFailure) setPageTick(t => t + 1);
      pushUrl({ view: "article", space: nextSpace, page: nextSlug, revision });
    },
    [pushUrl, confirmDiscardDraft, markNavigation],
  );

  // `title` seeds the Title field when the page is created from typed text
  // (the quick switcher) instead of from a link's page name.
  const openCreateMissingPage = useCallback(
    (targetSpace, targetSlug, { title: seedTitle = "" } = {}) => {
      if (!confirmDiscardDraft()) return;
      const nextSpace = targetSpace === "personal" ? "personal" : "team";
      const cleanSlug = String(targetSlug || "").trim();
      subModeRef.current = "create";
      markNavigation({ view: "article", space: nextSpace, slug: cleanSlug, revision: null });
      setView("article");
      setSpace(nextSpace);
      setCreateSeed({
        slug: cleanSlug,
        title:
          cleanSlug === "home" ? "Home" : String(seedTitle || "").trim() || titleFromSlug(cleanSlug),
        body: "",
      });
      setCreateSeedSeq(s => s + 1);
      setSubMode("create");
      setStatusNotice("");
    },
    [confirmDiscardDraft, markNavigation],
  );

  const handleSelectSpace = useCallback(
    nextSpace => {
      if (!confirmDiscardDraft()) return;
      // The directory keeps its rows while it reloads; drop them when the space
      // changes so one space's pages never show under the other's name.
      if (nextSpace !== space) setDirPages([]);
      setDirOffset(0);
      setDirQuery("");
      setDirStatus("active");
      openPage(nextSpace, "home", null);
    },
    [openPage, confirmDiscardDraft, space],
  );

  const handleSelectView = useCallback(
    nextView => {
      if (!confirmDiscardDraft()) return;
      const wasCreate = subModeRef.current === "create";
      subModeRef.current = "read";
      markNavigation({ view: nextView, space, slug: selectedSlug, revision: null });
      setView(nextView);
      setSubMode("read");
      setStatusNotice("");
      if (wasCreate && nextView === "article") setPageTick(t => t + 1);
      pushUrl({ view: nextView, space, page: selectedSlug, revision: null });
    },
    [pushUrl, space, selectedSlug, confirmDiscardDraft, markNavigation],
  );

  const handleArchive = useCallback(async () => {
    if (!page) return;
    const targetSpace = page.space;
    const targetSlug = page.page;
    const requestedSlug = activeNavRef.current.slug;
    const targetTitle = page.title;
    const startedRevision = activeNavRef.current.revision ?? null;
    const actionId = ++latestActionRef.current;
    setActionBusy(true);
    setPageError("");
    setStatusNotice("");
    try {
      const res = await apiClient.archivePage(targetSpace, targetSlug, {
        base_revision: page.revision,
      });
      setListTick(t => t + 1);
      if (!isSameActiveArticle(targetSpace, requestedSlug, startedRevision)) return;
      if (res?.page) {
        setPage(preserveRedirectedFrom(res.page, page));
      }
      if (startedRevision !== null && (activeNavRef.current.revision ?? null) !== null) {
        skipNextArticleLoadKeyRef.current = `${targetSpace}/${requestedSlug}/null`;
        setSelectedRevision(null);
        pushUrl(
          { view: "article", space: targetSpace, page: requestedSlug, revision: null },
          { replace: true },
        );
      }
      setStatusNotice(`Archived "${targetTitle}".`);
    } catch (err) {
      if (isSameActiveArticle(targetSpace, requestedSlug, startedRevision)) {
        pendingStatusErrorFocusRef.current = { actionId };
        setPageError(formatRefusalMessage(err, "The page was not archived."));
      }
    } finally {
      if (latestActionRef.current === actionId) setActionBusy(false);
    }
  }, [apiClient, page, pushUrl, isSameActiveArticle]);

  const handleRestore = useCallback(async () => {
    if (!page) return;
    const isHistorical =
      Number(page.shown_revision || 0) > 0 && Number(page.shown_revision) !== Number(page.revision);
    if (isHistorical) return;
    const targetSpace = page.space;
    const targetSlug = page.page;
    const requestedSlug = activeNavRef.current.slug;
    const targetTitle = page.title;
    const startedRevision = activeNavRef.current.revision ?? null;
    const actionId = ++latestActionRef.current;
    setActionBusy(true);
    setPageError("");
    setStatusNotice("");
    try {
      const res = await apiClient.savePage(targetSpace, targetSlug, {
        title: page.title,
        summary: page.summary || "",
        tags: page.tags || [],
        body: page.body || "",
        base_revision: page.revision,
      });
      setListTick(t => t + 1);
      if (!isSameActiveArticle(targetSpace, requestedSlug, startedRevision)) return;
      if (res?.page) {
        setPage(preserveRedirectedFrom(res.page, page));
      }
      if (startedRevision !== null && (activeNavRef.current.revision ?? null) !== null) {
        skipNextArticleLoadKeyRef.current = `${targetSpace}/${requestedSlug}/null`;
        setSelectedRevision(null);
        pushUrl(
          { view: "article", space: targetSpace, page: requestedSlug, revision: null },
          { replace: true },
        );
      }
      setDirStatus("active");
      setStatusNotice(`Restored "${targetTitle}".`);
    } catch (err) {
      if (isSameActiveArticle(targetSpace, requestedSlug, startedRevision)) {
        pendingStatusErrorFocusRef.current = { actionId };
        setPageError(formatRefusalMessage(err, "The page was not restored."));
      }
    } finally {
      if (latestActionRef.current === actionId) setActionBusy(false);
    }
  }, [apiClient, page, pushUrl, isSameActiveArticle]);

  const handleRevert = useCallback(
    async targetRevision => {
      if (!page) return;
      const targetSpace = page.space;
      const targetSlug = page.page;
      const requestedSlug = activeNavRef.current.slug;
      const startedRevision = activeNavRef.current.revision ?? null;
      const actionId = ++latestActionRef.current;
      setActionBusy(true);
      setPageError("");
      setStatusNotice("");
      try {
        const res = await apiClient.revertPage(targetSpace, targetSlug, {
          revision: targetRevision,
          base_revision: page.revision,
        });
        setListTick(t => t + 1);
        if (!isSameActiveArticle(targetSpace, requestedSlug, startedRevision)) return;
        const nextPage = preserveRedirectedFrom(res?.page || page, page);
        setPage(nextPage);
        if (startedRevision !== null && (activeNavRef.current.revision ?? null) !== null) {
          skipNextArticleLoadKeyRef.current = `${targetSpace}/${requestedSlug}/null`;
        }
        setSelectedRevision(null);
        subModeRef.current = "read";
        setSubMode("read");
        pushUrl(
          { view: "article", space: targetSpace, page: requestedSlug, revision: null },
          { replace: true },
        );
        setStatusNotice(`Reverted "${nextPage.title}" to revision r${targetRevision}.`);
      } catch (err) {
        if (isSameActiveArticle(targetSpace, requestedSlug, startedRevision)) {
          setPageError(formatRefusalMessage(err, "The page was not reverted."));
        }
      } finally {
        if (latestActionRef.current === actionId) setActionBusy(false);
      }
    },
    [apiClient, page, pushUrl, isSameActiveArticle],
  );

  const handleDownloadExport = useCallback(
    async ({ format, space: exportSpace }) => {
      setExportBusy(true);
      setExportNotice("");
      try {
        const result = await apiClient.downloadExport({
          format,
          space: exportSpace,
          includeArchived: false,
          includeNotes: true,
        });
        const objectUrl = URL.createObjectURL(result.blob);
        try {
          const link = document.createElement("a");
          link.href = objectUrl;
          link.download = result.filename || `knowledge-${exportSpace}-${format}.zip`;
          document.body.appendChild(link);
          link.click();
          link.remove();
        } finally {
          setTimeout(() => URL.revokeObjectURL(objectUrl), 1000);
        }
        const notes = [`Exported ${result.pageCount} page(s) as ${result.filename}.`];
        if (result.truncated) {
          notes.push(`Truncated to ${result.pageLimit} of ${result.totalAvailable} pages.`);
        }
        if (result.incomplete || result.failedReads > 0) {
          notes.push(
            result.failedReads > 0
              ? `Some pages changed while exporting (${result.failedReads} could not be read).`
              : "Some pages changed while exporting.",
          );
        }
        setExportNotice(notes.join(" "));
      } catch (err) {
        setExportNotice(formatFailureMessage(err, "Could not build the Knowledge Base export."));
      } finally {
        setExportBusy(false);
      }
    },
    [apiClient],
  );

  const handleToggleDesign = useCallback(() => {
    setDesignOpen(open => {
      if (open) {
        const returnEl = designReturnFocusRef.current;
        designReturnFocusRef.current = null;
        setPreviewDesignsOff(false);
        setDesignError("");
        setDesignErrorCode("");
        setDesignFlags([]);
        restoreFocusTo(returnEl, '[data-testid="design-panel-btn"]');
        return false;
      }
      if (typeof document !== "undefined") {
        const active = document.activeElement;
        if (active && active !== document.body && active !== document.documentElement) {
          designReturnFocusRef.current = active;
        }
      }
      setPrefsOpen(false);
      setDesignError("");
      setDesignErrorCode("");
      setDesignFlags([]);
      setDesignDraft(savedPageDesign || defaultDesignForStyle(VISUAL_LANGUAGE_REGISTRY.default_style));
      return true;
    });
  }, [savedPageDesign, restoreFocusTo]);

  const handlePersistDesign = useCallback(
    async (nextDesignOrNull, { confirmReview = false } = {}) => {
      if (!page) return;
      const isHistorical =
        Number(page.shown_revision || 0) > 0 && Number(page.shown_revision) !== Number(page.revision);
      if (page.status === "archived" || isHistorical) return;

      const targetSpace = page.space;
      const targetSlug = page.page;
      const requestedSlug = activeNavRef.current.slug;
      let updatedBody;
      try {
        updatedBody = rewriteDesignFrontMatter(page.body || "", nextDesignOrNull);
      } catch (err) {
        const msg =
          err instanceof DesignValidationError
            ? err.message
            : "Could not update the page's design front matter.";
        setDesignError(msg);
        setDesignErrorCode("invalid_design");
        setDesignFlags([]);
        return;
      }

      const actionId = ++latestActionRef.current;
      setDesignSaving(true);
      setDesignError("");
      setDesignErrorCode("");
      setDesignFlags([]);
      setDesignPendingAction(nextDesignOrNull ? "save" : "remove");
      try {
        const res = await apiClient.savePage(targetSpace, targetSlug, {
          title: page.title,
          summary: page.summary || "",
          tags: Array.isArray(page.tags) ? page.tags : [],
          body: updatedBody,
          base_revision: page.revision,
          confirm_review: confirmReview,
        });
        setListTick(t => t + 1);
        if (!isSameActiveArticle(targetSpace, requestedSlug)) return;
        if (res?.page) {
          const nextPage = preserveRedirectedFrom(res.page, page);
          setPage(nextPage);
          previewCacheRef.current.set(`${nextPage.space}/${nextPage.page}`, nextPage);
        }
        if (nextDesignOrNull === null) {
          setDesignOpen(false);
          setPreviewDesignsOff(false);
        }
        showToast(nextDesignOrNull ? "Saved page design." : "Cleared page design.");
      } catch (err) {
        if (!isSameActiveArticle(targetSpace, requestedSlug)) return;
        const code = String(err?.code || "");
        const flags = err?.payload?.review_flags || err?.payload?.sensitive_flags || [];
        setDesignError(formatRefusalMessage(err, "The page design was not saved."));
        setDesignErrorCode(code);
        setDesignFlags(Array.isArray(flags) ? flags : []);
      } finally {
        if (latestActionRef.current === actionId) {
          setDesignSaving(false);
        }
      }
    },
    [apiClient, page, isSameActiveArticle, showToast],
  );

  const jumpToHeading = useCallback(slug => {
    setActiveHeadingSlug(slug);
    const root = articleBodyRef.current;
    if (!root) return;
    const els = root.querySelectorAll("[data-heading-slug]");
    for (const el of els) {
      if (el.getAttribute("data-heading-slug") === slug) {
        el.scrollIntoView({ behavior: "smooth", block: "start" });
        break;
      }
    }
  }, []);

  const activeArticleRead =
    view === "article" &&
    subMode === "read" &&
    !loadingPage &&
    !pageError &&
    !pageNotFound &&
    pageMatchesSlug(page, space, selectedSlug);
  const designPanelOpen = activeArticleRead && designOpen && !pageIsSavedAsk;
  const askIsOpen = askMode === "open";
  const askIsDocked = askIsOpen && askDocked;
  const navDrawerShown = narrowLayout && navDrawerOpen;
  const knowledgeView = useMemo(() => {
    if (!activeArticleRead || !page) return null;
    return buildKnowledgeViewPayload({
      space: page.space,
      pageSlug: page.page,
      revision: page.shown_revision || page.revision,
      title: page.title || "",
      shareView: askShareView,
      activeSectionSlug: askActiveSection,
      sectionTitles: renderedMeta.sectionTitles,
      sectionPinned: Boolean(askPinnedSection && askPinnedSection === askActiveSection),
      blocksInView: askBlocksInView,
      selection: askSelection,
    });
  }, [
    activeArticleRead,
    page,
    askShareView,
    askActiveSection,
    renderedMeta.sectionTitles,
    askPinnedSection,
    askBlocksInView,
    askSelection,
  ]);

  if (bootState.status !== "ready") {
    const messages = {
      loading: "Loading Knowledge Workspace…",
      unauthenticated: "Sign in through Web Chat to open the Knowledge Workspace.",
      enrollment_required: "Finish setting up your permanent sign-in token in Web Chat first.",
      not_registered: NOT_REGISTERED_MESSAGE,
      person_changed: PERSON_CHANGED_MESSAGE,
      knowledge_disabled: "The Knowledge Base is currently turned off for this assistant.",
      error: bootState.error || "Could not open the Knowledge Workspace.",
    };
    return (
      <main style={{ maxWidth: 560, margin: "12vh auto", padding: 24 }}>
        <div className="kb-card" data-testid="boot-gate" data-boot-status={bootState.status}>
          <h1 style={{ marginTop: 0, fontSize: "1.4rem" }}>Knowledge Workspace</h1>
          <p>{messages[bootState.status] || "Loading…"}</p>
          {bootState.status === "person_changed" ? (
            <div style={{ display: "flex", gap: 10 }}>
              <button
                type="button"
                className="kb-btn kb-btn-primary"
                onClick={() => window.location.reload()}
                data-testid="reload-account-btn"
              >
                Reload
              </button>
            </div>
          ) : bootState.status !== "loading" ? (
            <div style={{ display: "flex", gap: 10 }}>
              <a href={SIGN_IN_REDIRECT_URL} className="kb-btn kb-btn-primary">
                Open Web Chat
              </a>
              <button type="button" className="kb-btn" onClick={() => window.location.reload()}>
                Retry
              </button>
            </div>
          ) : null}
        </div>
      </main>
    );
  }

  const pageIsReadOnly =
    Boolean(page) &&
    (pageIsSavedAsk ||
      page.status === "archived" ||
      (Number(page.shown_revision || 0) > 0 && Number(page.shown_revision) !== Number(page.revision)));
  const effectiveDesign =
    activeArticleRead && prefs.designs && !previewDesignsOff
      ? designPanelOpen
        ? designDraft || defaultDesignForStyle(VISUAL_LANGUAGE_REGISTRY.default_style)
        : savedPageDesign
      : null;
  const canvasDesignAttrs = effectiveDesign
    ? {
        "data-vl-style": effectiveDesign.style,
        "data-vl-accent": effectiveDesign.accent,
        "data-vl-cover": effectiveDesign.cover,
        "data-vl-type": effectiveDesign.type,
        "data-vl-layout": effectiveDesign.layout,
      }
    : {};

  return (
    <div
      className="kb-shell"
      data-testid="knowledge-workspace"
      data-design-panel={designPanelOpen ? "open" : "closed"}
      data-ask-docked={askIsDocked ? "true" : "false"}
      data-nav-drawer={navDrawerShown ? "open" : "closed"}
    >
      {navDrawerShown ? (
        <div
          className="kb-nav-backdrop"
          data-testid="nav-drawer-backdrop"
          onClick={handleCloseNavDrawer}
        />
      ) : null}
      <Sidebar
        assistantName={bootState.session?.assistantName}
        view={view}
        space={space}
        status={dirStatus}
        query={dirQuery}
        pages={dirPages}
        total={dirTotal}
        offset={dirOffset}
        loadingList={loadingList}
        listError={listError}
        selectedSlug={selectedSlug}
        pendingProposals={pendingProposals}
        exportBusy={exportBusy}
        exportNotice={exportNotice}
        onSelectView={handleSelectView}
        onSelectSpace={handleSelectSpace}
        onChangeStatus={next => {
          setDirStatus(next);
          setDirOffset(0);
        }}
        onChangeQuery={next => {
          setDirQuery(next);
          setDirOffset(0);
        }}
        onChangeOffset={setDirOffset}
        onRetryList={() => setListTick(t => t + 1)}
        onSelectPage={(s, slug) => openPage(s, slug, null)}
        onNewPage={() => openCreateMissingPage(space, "")}
        onOpenPalette={() => {
          setPrefsOpen(false);
          setNavDrawerOpen(false);
          setPaletteOpen(true);
        }}
        onDownloadExport={handleDownloadExport}
        onCloseDrawer={navDrawerShown ? handleCloseNavDrawer : null}
      />

      <main className="kb-main">
        <div className="kb-topbar" role="region" aria-label="Reading controls">
          <div className="kb-topbar-left">
            {narrowLayout ? (
              <button
                ref={navToggleBtnRef}
                type="button"
                className="kb-btn kb-btn-sm"
                aria-expanded={navDrawerOpen}
                aria-controls="kb-sidebar"
                onClick={handleToggleSidebar}
                data-testid="toggle-sidebar-btn"
              >
                {navDrawerOpen ? "Close menu" : "Menu"}
              </button>
            ) : (
              <button
                ref={navToggleBtnRef}
                type="button"
                className="kb-btn kb-btn-sm"
                aria-label={prefs.sidebar ? "Hide sidebar" : "Show sidebar"}
                title={`Toggle sidebar (${formatShortcut(SHORTCUT_KEYS.sidebar)})`}
                aria-pressed={prefs.sidebar}
                onClick={handleToggleSidebar}
                data-testid="toggle-sidebar-btn"
              >
                {prefs.sidebar ? "Hide sidebar" : "Show sidebar"}
              </button>
            )}
            <div className="kb-brand-sub">
              {bootState.session?.displayName ? `Signed in as ${bootState.session.displayName}` : "Knowledge Workspace"}
            </div>
          </div>
          <div className="kb-pref-group">
            <button
              type="button"
              className={`kb-btn kb-btn-sm kb-ask-topbar-btn${askIsOpen ? " is-active" : ""}`}
              aria-pressed={askIsOpen}
              title={`Ask about this page (${formatShortcut(SHORTCUT_KEYS.ask)})`}
              data-testid="ask-topbar-btn"
              onClick={handleToggleAsk}
            >
              Ask <kbd>{formatShortcut(SHORTCUT_KEYS.ask)}</kbd>
            </button>
            <button
              type="button"
              className="kb-btn kb-btn-sm kb-shortcuts-btn"
              aria-label="Keyboard shortcuts"
              aria-haspopup="dialog"
              data-testid="shortcuts-help-btn"
              onClick={() => {
                setPrefsOpen(false);
                setShortcutsOpen(true);
              }}
            >
              <span aria-hidden="true">?</span>
            </button>
            <PreferencesPopover
              open={prefsOpen}
              prefs={prefs}
              systemHighContrast={systemHighContrast}
              onToggleOpen={() => setPrefsOpen(o => !o)}
              onClose={() => setPrefsOpen(false)}
              onUpdatePrefs={updatePrefs}
            />
          </div>
        </div>

        <div ref={canvasRef} className="kb-canvas" data-testid="article-canvas" {...canvasDesignAttrs}>
        <div className="kb-main-inner">
          {sessionBanner ? (
            <div className="kb-banner kb-banner-error" role="alert" data-testid="session-banner">
              <span>{sessionBanner.message}</span>
              <div style={{ display: "flex", gap: 8 }}>
                {sessionBanner.kind === "person_changed" ? (
                  <button
                    type="button"
                    className="kb-btn kb-btn-primary kb-btn-sm"
                    onClick={() => window.location.reload()}
                  >
                    Reload
                  </button>
                ) : (
                  <a
                    href={SIGN_IN_REDIRECT_URL}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="kb-btn kb-btn-primary kb-btn-sm"
                  >
                    Sign in (new tab)
                  </a>
                )}
              </div>
            </div>
          ) : null}

          <div
            className="kb-status-live"
            role="status"
            aria-live="polite"
            aria-atomic="true"
            data-testid="workspace-status-live"
          >
            {statusNotice ? (
              <div className="kb-banner kb-banner-ok" data-testid="status-notice-banner">
                <span>{statusNotice}</span>
              </div>
            ) : null}
          </div>

          {view === "health" ? (
            <WikiHealthView
              apiClient={apiClient}
              initialSpace={space}
              onOpenPage={(s, slug) => openPage(s, slug, null)}
              onCreateMissingPage={openCreateMissingPage}
            />
          ) : view === "proposals" ? (
            <ProposalsView
              apiClient={apiClient}
              onCountsChanged={setPendingProposals}
              onOpenPage={(s, slug) => openPage(s, slug, null)}
            />
          ) : subMode === "create" || subMode === "edit" ? (
            <PageEditorShell
              key={
                subMode === "create"
                  ? `create:${space}:${createSeed?.slug || ""}:${createSeedSeq}`
                  : `edit:${page?.space || space}:${page?.page || selectedSlug}:${page?.revision ?? 0}`
              }
              mode={subMode}
              space={space}
              theme={mermaidTheme}
              initialPage={subMode === "create" ? createSeed : page}
              apiClient={apiClient}
              VisualEditorComponent={VisualEditorComponent}
              onDirtyChange={handleEditorDirtyChange}
              onSaved={(savedPage, { detached = false } = {}) => {
                setListTick(t => t + 1);
                const nextSpace = savedPage.space || space;
                if (detached || (subModeRef.current !== "edit" && subModeRef.current !== "create")) {
                  if (isSameActiveArticle(nextSpace, savedPage.page)) {
                    setPage(savedPage);
                  }
                  return;
                }
                const wasEdit = subModeRef.current === "edit";
                subModeRef.current = "read";
                markNavigation({
                  view: "article",
                  space: nextSpace,
                  slug: savedPage.page,
                  revision: null,
                });
                setSessionBanner(null);
                setPage(savedPage);
                setSpace(nextSpace);
                setSelectedSlug(savedPage.page);
                setSelectedRevision(null);
                setSubMode("read");
                setStatusNotice(`Saved "${savedPage.title}".`);
                pushUrl(
                  { view: "article", space: nextSpace, page: savedPage.page, revision: null },
                  { replace: wasEdit },
                );
              }}
              onCancel={() => {
                const wasCreate = subModeRef.current === "create";
                subModeRef.current = "read";
                setSubMode("read");
                setCreateSeed(null);
                if (wasCreate) setPageTick(t => t + 1);
              }}
            />
          ) : subMode === "history" && page ? (
            <RevisionDiffView
              page={page}
              apiClient={apiClient}
              onClose={() => {
                subModeRef.current = "read";
                setSubMode("read");
              }}
              onOpenRevision={rev =>
                openPage(
                  page.space,
                  page.page,
                  Number(rev) === Number(page.revision) ? null : rev,
                )
              }
              onRevert={handleRevert}
              actionBusy={actionBusy}
            />
          ) : loadingPage ? (
            <p className="kb-brand-sub" role="status">
              Loading article…
            </p>
          ) : pageError ? (
            <div className="kb-banner kb-banner-error" role="alert" data-testid="page-error-banner">
              <span>{pageError}</span>
              <button
                ref={pageErrorRetryRef}
                type="button"
                className="kb-btn kb-btn-sm"
                data-testid="page-error-retry-btn"
                onClick={() => {
                  const navId = latestActionRef.current;
                  pendingTitleFocusTargetRef.current = {
                    space,
                    slug: selectedSlug,
                    revision: selectedRevision,
                    navId,
                    focusMissingOnNotFound: true,
                    allowedOrigins: pageErrorRetryRef.current ? [pageErrorRetryRef.current] : [],
                  };
                  pendingStatusErrorFocusRef.current = { actionId: navId };
                  setPageTick(t => t + 1);
                }}
              >
                Retry
              </button>
            </div>
          ) : pageNotFound ? (
            <div className="kb-card" data-testid="missing-page-card">
              <h1
                ref={missingPageTitleRef}
                tabIndex={-1}
                data-testid="missing-page-title"
                style={{ marginTop: 0, fontSize: "1.45rem" }}
              >
                {selectedSlug === "home"
                  ? `No ${spaceLabel(space)} Home page yet`
                  : `Page "${selectedSlug}" does not exist yet`}
              </h1>
              <p className="kb-brand-sub">
                {selectedSlug === "home"
                  ? "Create a Home page as the starting point for this space, or pick another page from the sidebar."
                  : "You can create this page now or choose an existing page from the directory."}
              </p>
              <button
                type="button"
                className="kb-btn kb-btn-primary"
                onClick={() => openCreateMissingPage(space, selectedSlug)}
                data-testid="create-missing-page-btn"
              >
                {selectedSlug === "home" ? "Create Home page" : `Create "${titleFromSlug(selectedSlug)}"`}
              </button>
            </div>
          ) : (
            <ArticleReader
              page={page}
              titleRef={articleTitleRef}
              theme={mermaidTheme}
              dompurify={dompurify}
              colorMode={colorMode}
              effectiveDesign={effectiveDesign}
              designOpen={designPanelOpen}
              askOpen={askIsOpen}
              inContextSectionSlug={askIsOpen && askShareView ? askActiveSection : ""}
              apiClient={apiClient}
              previewCacheRef={previewCacheRef}
              onOpenPage={(s, slug, rev = null) => openPage(s, slug, rev)}
              onCreateMissingPage={openCreateMissingPage}
              onEdit={() => {
                if (pageIsSavedAsk) return;
                setDesignOpen(false);
                subModeRef.current = "edit";
                setSubMode("edit");
              }}
              onToggleDesign={() => {
                if (pageIsSavedAsk) return;
                setAskDocked(false);
                handleToggleDesign();
              }}
              onAskSection={slug => handleOpenAsk({ pinSection: slug })}
              onAskSelection={sel => handleOpenAsk({ selection: sel })}
              onSelectionCaptured={sel => setAskSelection(sel)}
              onBodyElementChange={el => {
                articleBodyRef.current = el;
              }}
              onRenderedMeta={setRenderedMeta}
              onOpenHistory={() => {
                if (selectedRevision !== null) {
                  setSelectedRevision(null);
                  pushUrl(
                    { view: "article", space, page: selectedSlug, revision: null },
                    { replace: true },
                  );
                }
                subModeRef.current = "history";
                setSubMode("history");
              }}
              onArchive={handleArchive}
              onRestore={handleRestore}
              onRevertToShown={handleRevert}
              onRefresh={() => {
                setStatusNotice("");
                setPageTick(t => t + 1);
              }}
              onOpenProposals={() => handleSelectView("proposals")}
              onNoteAdded={updated => {
                if (!updated || activeNavRef.current.view !== "article") return;
                const navSpace = activeNavRef.current.space;
                const navSlug = activeNavRef.current.slug;
                setPage(prev => {
                  const nextPage = preserveRedirectedFrom(updated, prev);
                  return pageMatchesSlug(nextPage, navSpace, navSlug) ? nextPage : prev;
                });
              }}
              actionBusy={actionBusy}
            />
          )}
        </div>
        </div>
      </main>

      <TocRail
        headings={headings}
        activeSlug={activeHeadingSlug}
        page={activeArticleRead ? page : null}
        onJumpHeading={jumpToHeading}
      />

      <DesignPanel
        open={designPanelOpen}
        page={page}
        savedDesign={savedPageDesign}
        draftDesign={designDraft || defaultDesignForStyle(VISUAL_LANGUAGE_REGISTRY.default_style)}
        colorMode={colorMode}
        readerDesignsEnabled={prefs.designs}
        previewDesignsOff={previewDesignsOff}
        readOnly={pageIsReadOnly}
        saving={designSaving}
        errorMessage={designError}
        errorCode={designErrorCode}
        reviewFlags={designFlags}
        onChangeDraft={next => {
          setDesignError("");
          setDesignErrorCode("");
          setDesignFlags([]);
          setDesignDraft(next);
        }}
        onChangeColorMode={nextMode => updatePrefs({ ...prefs, mode: nextMode })}
        onTogglePreviewDesignsOff={() => setPreviewDesignsOff(v => !v)}
        onSave={({ confirmReview = false } = {}) =>
          handlePersistDesign(
            designDraft || defaultDesignForStyle(VISUAL_LANGUAGE_REGISTRY.default_style),
            { confirmReview },
          )
        }
        onReset={() => {
          setDesignError("");
          setDesignErrorCode("");
          setDesignFlags([]);
          setDesignDraft(savedPageDesign || defaultDesignForStyle(VISUAL_LANGUAGE_REGISTRY.default_style));
        }}
        onRemoveDesign={({ confirmReview = false } = {}) =>
          handlePersistDesign(null, { confirmReview })
        }
        onConfirmReview={() =>
          handlePersistDesign(
            designPendingAction === "remove"
              ? null
              : designDraft || defaultDesignForStyle(VISUAL_LANGUAGE_REGISTRY.default_style),
            { confirmReview: true },
          )
        }
        onClose={() => {
          const returnEl = designReturnFocusRef.current;
          designReturnFocusRef.current = null;
          setDesignOpen(false);
          setPreviewDesignsOff(false);
          restoreFocusTo(returnEl, '[data-testid="design-panel-btn"]');
        }}
      />

      <CommandPalette
        open={paletteOpen}
        space={space}
        prefs={prefs}
        systemHighContrast={systemHighContrast}
        apiClient={apiClient}
        onClose={() => setPaletteOpen(false)}
        onOpenPage={(s, slug) => openPage(s, slug, null)}
        onNewPage={(title = "") => openCreateMissingPage(space, "", { title })}
        onSelectView={handleSelectView}
        onUpdatePrefs={updatePrefs}
        onDownloadExport={handleDownloadExport}
        onShowShortcuts={() => setShortcutsOpen(true)}
      />

      <ShortcutsDialog
        open={shortcutsOpen}
        singleKeyShortcuts={prefs.singleKeyShortcuts !== false}
        onClose={() => setShortcutsOpen(false)}
      />

      <AskWindow
        mode={askMode}
        docked={askDocked}
        page={page}
        activeArticleRead={activeArticleRead}
        shareView={askShareView}
        activeSectionSlug={askActiveSection}
        sectionTitles={renderedMeta.sectionTitles}
        sectionPinned={Boolean(askPinnedSection && askPinnedSection === askActiveSection)}
        blocksInView={askBlocksInView}
        selection={askSelection}
        knowledgeView={knowledgeView}
        apiClient={apiClient}
        onOpen={() => handleOpenAsk()}
        onMinimize={handleMinimizeAsk}
        onClose={handleCloseAsk}
        onToggleDock={handleToggleAskDock}
        onToggleShareView={() => setAskShareView(v => !v)}
        onTogglePinSection={() =>
          setAskPinnedSection(prev => (prev ? "" : askActiveSection))
        }
        onClearSelection={() => {
          setAskSelection(null);
          syncSelectionHighlight(null);
        }}
        onNavigateCitation={handleNavigateCitation}
        onOpenPage={(s, slug, rev = null, fragment = "", options = {}) => {
          pendingFragmentRef.current = fragment || "";
          openPage(s, slug, rev, options);
        }}
        onOpenProposals={() => handleSelectView("proposals")}
        onSavedConversation={() => setListTick(t => t + 1)}
        onProposalsCountChanged={() => {
          apiClient
            .counts()
            .then(res => {
              if (typeof res?.pending_proposals === "number") {
                setPendingProposals(res.pending_proposals);
              }
            })
            .catch(() => {});
        }}
        dompurify={dompurify}
      />

      {toastMessage ? (
        <div className="kb-toast" role="status" aria-live="polite" data-testid="kb-toast">
          {toastMessage}
        </div>
      ) : null}
    </div>
  );
}
