import React, { useRef, useState } from "react";
import { cleanSearchSnippet } from "../workspace/askState.mjs";
import { formatLocalTime, spaceLabel } from "../workspace/preferences.mjs";
import { SHORTCUT_KEYS, formatShortcut } from "../workspace/shortcuts.mjs";

const PAGE_SIZE = 20;

/**
 * What to show when the directory has no rows. Each case names why the list
 * is empty and offers the one action that gets the person out of it, so an
 * empty list is never a dead end.
 */
function describeEmptyDirectory({ space, status, query }) {
  const trimmed = query.trim();
  const kind = status === "active" ? "current" : "archived";
  if (trimmed) {
    return {
      message: `No ${kind} ${spaceLabel(space)} pages match “${trimmed}”.`,
      actionLabel: "Clear search",
      action: "clear-search",
    };
  }
  if (status !== "active") {
    return {
      message: `No archived pages in ${spaceLabel(space)}.`,
      actionLabel: "Show current pages",
      action: "show-current",
    };
  }
  return {
    message: `No pages in ${spaceLabel(space)} yet.`,
    actionLabel: "Create the first page",
    action: "new-page",
  };
}

function describeDirectoryCount({ total, offset, shown, query }) {
  if (total <= PAGE_SIZE && offset === 0) {
    const noun = query.trim() ? (total === 1 ? "match" : "matches") : total === 1 ? "page" : "pages";
    return `${total} ${noun}`;
  }
  return `${offset + 1}–${Math.min(total, offset + shown)} of ${total}`;
}

export function Sidebar({
  assistantName,
  view,
  space,
  status,
  query,
  pages,
  total,
  offset,
  loadingList,
  listError = "",
  selectedSlug,
  pendingProposals,
  exportBusy,
  exportNotice,
  onSelectView,
  onSelectSpace,
  onChangeStatus,
  onChangeQuery,
  onChangeOffset,
  onRetryList = null,
  onSelectPage,
  onNewPage,
  onOpenPalette,
  onDownloadExport,
  onCloseDrawer = null,
}) {
  const [exportOpen, setExportOpen] = useState(false);
  const exportBtnRef = useRef(null);
  const searchInputRef = useRef(null);

  // Keep the rows already on screen while a search or page change loads, so
  // typing does not blank the list on every keystroke.
  const refreshing = loadingList && pages.length > 0;
  const needsPager = total > PAGE_SIZE || offset > 0;
  const empty = describeEmptyDirectory({ space, status, query });

  function clearSearch() {
    onChangeQuery("");
    searchInputRef.current?.focus?.();
  }

  function runEmptyAction() {
    if (empty.action === "clear-search") clearSearch();
    else if (empty.action === "show-current") onChangeStatus("active");
    else onNewPage();
  }

  return (
    <aside className="kb-sidebar" id="kb-sidebar" tabIndex={-1} aria-label="Knowledge navigation">
      <div className="kb-sidebar-top">
        <div className="kb-brand-row">
          <div>
            <div className="kb-brand">Knowledge</div>
            <div className="kb-brand-sub">{assistantName || "Universal Agents"}</div>
          </div>
          <div className="kb-brand-actions">
            <button
              type="button"
              className="kb-btn kb-btn-primary kb-btn-sm"
              onClick={onNewPage}
              data-testid="new-page-btn"
            >
              New page
            </button>
            {onCloseDrawer ? (
              <button
                type="button"
                className="kb-btn kb-btn-sm kb-drawer-close"
                onClick={onCloseDrawer}
                data-testid="nav-drawer-close-btn"
              >
                Close menu
              </button>
            ) : null}
          </div>
        </div>

        <button
          type="button"
          className="kb-btn"
          style={{ justifyContent: "space-between", width: "100%" }}
          onClick={onOpenPalette}
          data-testid="open-palette-btn"
        >
          <span>Quick switcher…</span>
          <kbd className="kb-brand-sub kb-key-hint">{formatShortcut(SHORTCUT_KEYS.palette)}</kbd>
        </button>

        <nav className="kb-nav-tabs" aria-label="Workspace sections">
          <button
            type="button"
            className={`kb-nav-btn${view === "article" && space === "team" ? " is-active" : ""}`}
            aria-current={view === "article" && space === "team" ? "page" : undefined}
            onClick={() => onSelectSpace("team")}
            data-testid="nav-team"
          >
            <span>Team</span>
          </button>
          <button
            type="button"
            className={`kb-nav-btn${view === "article" && space === "personal" ? " is-active" : ""}`}
            aria-current={view === "article" && space === "personal" ? "page" : undefined}
            onClick={() => onSelectSpace("personal")}
            data-testid="nav-personal"
          >
            <span>Personal</span>
          </button>
          <button
            type="button"
            className={`kb-nav-btn${view === "proposals" ? " is-active" : ""}`}
            aria-current={view === "proposals" ? "page" : undefined}
            onClick={() => onSelectView("proposals")}
            data-testid="nav-proposals"
          >
            <span>My proposals</span>
            {pendingProposals > 0 ? <span className="kb-badge">{pendingProposals}</span> : null}
          </button>
          <button
            type="button"
            className={`kb-nav-btn${view === "health" ? " is-active" : ""}`}
            aria-current={view === "health" ? "page" : undefined}
            onClick={() => onSelectView("health")}
            data-testid="nav-health"
          >
            <span>Wiki Health</span>
          </button>
        </nav>
      </div>

      <div className="kb-search-box">
        <div className="kb-search-field">
          <input
            ref={searchInputRef}
            type="search"
            className="kb-input"
            placeholder={`Search ${spaceLabel(space)} pages…`}
            aria-label={`Search ${spaceLabel(space)} pages`}
            aria-keyshortcuts="/"
            value={query}
            onChange={e => onChangeQuery(e.target.value)}
            onKeyDown={e => {
              // Escape clears a typed search first; an empty box lets Escape reach the workspace.
              if (e.key === "Escape" && query) {
                e.preventDefault();
                onChangeQuery("");
              }
            }}
            data-testid="sidebar-search"
          />
          {query ? (
            <button
              type="button"
              className="kb-search-clear"
              aria-label="Clear search"
              onClick={clearSearch}
              data-testid="sidebar-search-clear"
            >
              <span aria-hidden="true">×</span>
            </button>
          ) : (
            <kbd className="kb-search-key" aria-hidden="true">
              {formatShortcut(SHORTCUT_KEYS.search)}
            </kbd>
          )}
        </div>
        <select
          className="kb-select"
          aria-label="Page status filter"
          value={status}
          onChange={e => onChangeStatus(e.target.value)}
          data-testid="sidebar-status"
        >
          <option value="active">Current pages</option>
          <option value="archived">Archived pages</option>
        </select>
      </div>

      <div
        className={`kb-dir-list${refreshing ? " is-refreshing" : ""}`}
        role="navigation"
        aria-label="Page directory"
        aria-busy={loadingList ? "true" : undefined}
      >
        {loadingList && !refreshing ? (
          <p className="kb-brand-sub" role="status" style={{ padding: "8px 10px" }}>
            Loading pages…
          </p>
        ) : listError ? (
          <div
            className="kb-banner kb-banner-error"
            role="alert"
            data-testid="sidebar-list-error"
            style={{ margin: "6px 4px" }}
          >
            <span>{listError}</span>
            {onRetryList ? (
              <button type="button" className="kb-btn kb-btn-sm" onClick={onRetryList}>
                Retry
              </button>
            ) : null}
          </div>
        ) : pages.length === 0 ? (
          <div className="kb-dir-empty" data-testid="sidebar-empty">
            <p className="kb-brand-sub">{empty.message}</p>
            <button
              type="button"
              className="kb-btn kb-btn-sm"
              onClick={runEmptyAction}
              data-testid="sidebar-empty-action"
            >
              {empty.actionLabel}
            </button>
          </div>
        ) : (
          pages.map(item => {
            const isSelected = view === "article" && item.space === space && item.page === selectedSlug;
            return (
              <button
                key={`${item.space}/${item.page}`}
                type="button"
                className={`kb-dir-item${isSelected ? " is-selected" : ""}`}
                aria-current={isSelected ? "page" : undefined}
                onClick={() => onSelectPage(item.space, item.page)}
              >
                <span className="kb-dir-title">{item.title || item.page}</span>
                <span className="kb-dir-meta">
                  {cleanSearchSnippet(item.snippet) || item.summary || formatLocalTime(item.updated_at_utc)}
                </span>
              </button>
            );
          })
        )}
      </div>

      {total > 0 ? (
        <div className="kb-dir-pager">
          <span role="status" data-testid="sidebar-count">
            {describeDirectoryCount({ total, offset, shown: pages.length, query })}
          </span>
          {needsPager ? (
            <div style={{ display: "flex", gap: 4 }}>
              <button
                type="button"
                className="kb-btn kb-btn-sm"
                aria-label="Previous pages"
                disabled={offset <= 0 || loadingList}
                onClick={() => onChangeOffset(Math.max(0, offset - PAGE_SIZE))}
              >
                Prev
              </button>
              <button
                type="button"
                className="kb-btn kb-btn-sm"
                aria-label="Next pages"
                disabled={offset + PAGE_SIZE >= total || loadingList}
                onClick={() => onChangeOffset(offset + PAGE_SIZE)}
              >
                Next
              </button>
            </div>
          ) : null}
        </div>
      ) : null}

      <div className="kb-sidebar-footer">
        <div
          onKeyDown={e => {
            if (e.key === "Escape" && exportOpen) {
              e.preventDefault();
              e.stopPropagation();
              setExportOpen(false);
              exportBtnRef.current?.focus?.();
            }
          }}
        >
          <button
            ref={exportBtnRef}
            type="button"
            className="kb-btn"
            style={{ width: "100%", justifyContent: "space-between" }}
            disabled={exportBusy}
            aria-expanded={exportOpen}
            aria-controls="kb-export-menu"
            aria-busy={exportBusy ? "true" : undefined}
            onClick={() => setExportOpen(o => !o)}
            data-testid="export-menu-btn"
          >
            <span>{exportBusy ? "Building export…" : "Export ZIP"}</span>
            <span aria-hidden="true">{exportOpen ? "▴" : "▾"}</span>
          </button>
          {exportOpen ? (
            <div
              id="kb-export-menu"
              style={{ display: "flex", flexDirection: "column", gap: 6, marginTop: 6 }}
            >
              <button
                type="button"
                className="kb-btn kb-btn-sm"
                disabled={exportBusy}
                data-testid="export-markdown-btn"
                onClick={() => {
                  setExportOpen(false);
                  onDownloadExport({ format: "markdown", space });
                }}
              >
                Markdown Vault (.zip)
              </button>
              <button
                type="button"
                className="kb-btn kb-btn-sm"
                disabled={exportBusy}
                data-testid="export-html-btn"
                onClick={() => {
                  setExportOpen(false);
                  onDownloadExport({ format: "html", space });
                }}
              >
                Offline HTML Wiki (.zip)
              </button>
            </div>
          ) : null}
          {exportNotice ? (
            <div className="kb-brand-sub" style={{ marginTop: 6 }} role="status">
              {exportNotice}
            </div>
          ) : null}
        </div>
        <div className="kb-footer-links">
          <a href="/webchat">Web Chat</a>
          <a href="/webchat?view=knowledge">Classic view</a>
        </div>
      </div>
    </aside>
  );
}
