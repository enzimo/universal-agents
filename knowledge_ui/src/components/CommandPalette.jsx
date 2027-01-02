import React, { useEffect, useMemo, useRef, useState } from "react";
import { formatFailureMessage } from "../api/session.mjs";
import { APPEARANCE_MODES, READING_WIDTHS } from "../workspace/preferences.mjs";

export function CommandPalette({
  open,
  space,
  prefs,
  systemHighContrast = false,
  apiClient,
  onClose,
  onOpenPage,
  onNewPage,
  onSelectView,
  onUpdatePrefs,
  onDownloadExport,
}) {
  const [query, setQuery] = useState("");
  const [results, setResults] = useState([]);
  const [searching, setSearching] = useState(false);
  const [searchError, setSearchError] = useState("");
  const [activeIndex, setActiveIndex] = useState(0);
  const inputRef = useRef(null);
  const optionRefs = useRef([]);
  const openerRef = useRef(null);
  const wasOpenRef = useRef(open);

  useEffect(() => {
    const wasOpen = wasOpenRef.current;
    wasOpenRef.current = open;
    if (open) {
      if (!wasOpen && typeof document !== "undefined") {
        const active = document.activeElement;
        openerRef.current =
          active && active !== document.body && active !== document.documentElement ? active : null;
      }
      setQuery("");
      setResults([]);
      setSearchError("");
      setSearching(true);
      setActiveIndex(0);
      const timer = setTimeout(() => inputRef.current?.focus(), 0);
      return () => clearTimeout(timer);
    }
    if (wasOpen && typeof document !== "undefined") {
      const returnEl = openerRef.current;
      openerRef.current = null;
      const active = document.activeElement;
      if (!active || active === document.body || active === document.documentElement) {
        if (returnEl && returnEl.isConnected && typeof returnEl.focus === "function") {
          returnEl.focus();
        } else {
          document.querySelector('[data-testid="open-palette-btn"]')?.focus?.();
        }
      }
    }
    return undefined;
  }, [open]);

  useEffect(() => {
    if (!open) return undefined;
    const ac = new AbortController();
    // Clear stale results immediately when query changes so pressing Enter
    // before the new search resolves never opens the previous query's page (C77.5).
    setResults([]);
    setSearchError("");
    setSearching(true);
    const spacesToSearch = space === "personal" ? ["personal", "team"] : ["team", "personal"];
    const trimmed = query.trim();
    const timer = setTimeout(() => {
      Promise.allSettled(
        spacesToSearch.map(targetSpace =>
          apiClient.listPages({
            space: targetSpace,
            status: "active",
            query: trimmed,
            offset: 0,
            signal: ac.signal,
          }),
        ),
      )
        .then(settled => {
          if (ac.signal.aborted) return;
          const combined = [];
          const seen = new Set();
          let fulfilledCount = 0;
          let firstError = null;
          for (const outcome of settled) {
            if (outcome.status !== "fulfilled") {
              if (!firstError) firstError = outcome.reason;
              continue;
            }
            fulfilledCount += 1;
            const list = Array.isArray(outcome.value?.pages) ? outcome.value.pages : [];
            for (const p of list) {
              const key = `${p.space}/${p.page}`;
              if (seen.has(key)) continue;
              seen.add(key);
              combined.push(p);
            }
          }
          setResults(combined);
          if (fulfilledCount === 0 && firstError) {
            setSearchError(formatFailureMessage(firstError, "Could not search Knowledge pages."));
          } else {
            setSearchError("");
          }
        })
        .finally(() => {
          if (!ac.signal.aborted) setSearching(false);
        });
    }, 100);
    return () => {
      clearTimeout(timer);
      ac.abort();
    };
  }, [open, apiClient, space, query]);

  const actions = useMemo(() => {
    const q = query.trim().toLowerCase();
    const base = [
      { id: "new-page", label: "New page", hint: "Create", run: () => onNewPage() },
      { id: "view-health", label: "Open Wiki Health", hint: "View", run: () => onSelectView("health") },
      { id: "view-proposals", label: "Open My Proposals", hint: "View", run: () => onSelectView("proposals") },
      ...APPEARANCE_MODES.map(m => ({
        id: `mode-${m.id}`,
        label: `Appearance: ${m.label}`,
        hint: prefs.mode === m.id ? "Active" : "Appearance",
        run: () => onUpdatePrefs({ ...prefs, mode: m.id }),
      })),
      ...READING_WIDTHS.map(w => ({
        id: `width-${w.id}`,
        label: `Reading width: ${w.label}`,
        hint: prefs.width === w.id ? "Active" : "Width",
        run: () => onUpdatePrefs({ ...prefs, width: w.id }),
      })),
      {
        id: "toggle-sidebar",
        label: prefs.sidebar ? "Hide sidebar" : "Show sidebar",
        hint: "[",
        run: () => onUpdatePrefs({ ...prefs, sidebar: !prefs.sidebar }),
      },
      {
        id: "toggle-rail",
        label: prefs.rail ? "Hide contents & margin notes" : "Show contents & margin notes",
        hint: "Layout",
        run: () => onUpdatePrefs({ ...prefs, rail: !prefs.rail }),
      },
      {
        id: "toggle-designs",
        label: prefs.designs ? "Turn page designs off" : "Turn page designs on",
        hint: "Reading",
        run: () => onUpdatePrefs({ ...prefs, designs: !prefs.designs }),
      },
      ...(systemHighContrast
        ? []
        : [
            {
              id: "toggle-high-contrast",
              label: prefs.highContrast ? "Turn high contrast off" : "Turn high contrast on",
              hint: "Accessibility",
              run: () => onUpdatePrefs({ ...prefs, highContrast: !prefs.highContrast }),
            },
          ]),
      {
        id: "export-md",
        label: "Export Markdown Vault (.zip)",
        hint: "Export",
        run: () => onDownloadExport({ format: "markdown", space }),
      },
      {
        id: "export-html",
        label: "Export Offline HTML Wiki (.zip)",
        hint: "Export",
        run: () => onDownloadExport({ format: "html", space }),
      },
    ];
    return q ? base.filter(a => a.label.toLowerCase().includes(q)) : base;
  }, [query, prefs, systemHighContrast, space, onNewPage, onSelectView, onUpdatePrefs, onDownloadExport]);

  const entries = useMemo(() => {
    const pageItems = results.map(p => ({
      id: `page-${p.space}/${p.page}`,
      label: p.title || p.page,
      hint: `${p.space}/${p.page}`,
      run: () => onOpenPage(p.space, p.page),
    }));
    return [...pageItems, ...actions];
  }, [results, actions, onOpenPage]);

  useEffect(() => {
    if (activeIndex >= entries.length) setActiveIndex(0);
  }, [entries.length, activeIndex]);

  useEffect(() => {
    if (!open || entries.length === 0) return;
    const activeEl = optionRefs.current[activeIndex];
    activeEl?.scrollIntoView?.({ block: "nearest" });
  }, [open, activeIndex, entries.length]);

  if (!open) return null;

  const activeOptionId =
    entries.length > 0 && activeIndex >= 0 && activeIndex < entries.length
      ? `kb-palette-opt-${activeIndex}`
      : undefined;

  function handleKeyDown(e) {
    if (e.key === "Escape") {
      e.preventDefault();
      onClose();
    } else if (e.key === "Tab") {
      // Keep keyboard focus inside the modal combobox rather than escaping to the background page.
      e.preventDefault();
      inputRef.current?.focus();
    } else if (e.key === "ArrowDown") {
      e.preventDefault();
      setActiveIndex(i => (entries.length ? (i + 1) % entries.length : 0));
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      setActiveIndex(i => (entries.length ? (i - 1 + entries.length) % entries.length : 0));
    } else if (e.key === "Enter" && entries[activeIndex]) {
      e.preventDefault();
      const chosen = entries[activeIndex];
      onClose();
      chosen.run();
    }
  }

  return (
    <div
      className="kb-modal-backdrop"
      role="dialog"
      aria-modal="true"
      aria-label="Quick switcher"
      data-testid="command-palette"
      onClick={e => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="kb-palette" onKeyDown={handleKeyDown}>
        <input
          ref={inputRef}
          type="text"
          role="combobox"
          aria-autocomplete="list"
          aria-expanded="true"
          aria-controls="kb-palette-listbox"
          aria-activedescendant={activeOptionId}
          className="kb-palette-input"
          placeholder="Search Team & Personal pages or run an action…"
          aria-label="Quick switcher search"
          value={query}
          onChange={e => {
            setQuery(e.target.value);
            setResults([]);
            setSearchError("");
            setSearching(true);
            setActiveIndex(0);
          }}
          data-testid="palette-input"
        />
        {searchError ? (
          <div
            className="kb-banner kb-banner-error kb-palette-alert"
            role="alert"
            data-testid="palette-error"
          >
            <span>{searchError}</span>
          </div>
        ) : null}
        <div
          id="kb-palette-listbox"
          className="kb-palette-list"
          role="listbox"
          aria-label="Matching pages and actions"
        >
          {searching && results.length === 0 ? (
            <div className="kb-brand-sub" role="status" aria-live="polite" style={{ padding: "8px 14px" }}>
              Searching Team & Personal pages…
            </div>
          ) : null}
          {entries.length === 0 && !searching ? (
            <div className="kb-brand-sub" role="status" aria-live="polite" style={{ padding: "12px 14px" }}>
              No matching pages or actions.
            </div>
          ) : (
            entries.map((item, idx) => (
              <button
                key={item.id}
                id={`kb-palette-opt-${idx}`}
                ref={el => {
                  optionRefs.current[idx] = el;
                }}
                type="button"
                role="option"
                tabIndex={-1}
                aria-selected={idx === activeIndex}
                className={`kb-palette-item${idx === activeIndex ? " is-active" : ""}`}
                onMouseEnter={() => setActiveIndex(idx)}
                onClick={() => {
                  onClose();
                  item.run();
                }}
              >
                <span>{item.label}</span>
                <span className="kb-brand-sub">{item.hint}</span>
              </button>
            ))
          )}
        </div>
      </div>
    </div>
  );
}
