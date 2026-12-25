import React, { useRef, useState } from "react";
import { cleanSearchSnippet } from "../workspace/askState.mjs";
import { formatLocalTime } from "../workspace/preferences.mjs";

const PAGE_SIZE = 20;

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
}) {
  const [exportOpen, setExportOpen] = useState(false);
  const exportBtnRef = useRef(null);

  const rangeStart = total === 0 ? 0 : offset + 1;
  const rangeEnd = Math.min(total, offset + pages.length);

  return (
    <aside className="kb-sidebar" aria-label="Knowledge navigation">
      <div className="kb-sidebar-top">
        <div className="kb-brand-row">
          <div>
            <div className="kb-brand">Knowledge</div>
            <div className="kb-brand-sub">{assistantName || "Universal Agents"}</div>
          </div>
          <button
            type="button"
            className="kb-btn kb-btn-primary kb-btn-sm"
            onClick={onNewPage}
            data-testid="new-page-btn"
          >
            New page
          </button>
        </div>

        <button
          type="button"
          className="kb-btn"
          style={{ justifyContent: "space-between", width: "100%" }}
          onClick={onOpenPalette}
          data-testid="open-palette-btn"
        >
          <span>Quick switcher…</span>
          <kbd className="kb-brand-sub">Ctrl+K</kbd>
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
        <input
          type="search"
          className="kb-input"
          placeholder={`Search ${space} pages…`}
          aria-label="Search pages"
          value={query}
          onChange={e => onChangeQuery(e.target.value)}
          data-testid="sidebar-search"
        />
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

      <div className="kb-dir-list" role="navigation" aria-label="Page directory">
        {loadingList ? (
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
          <p className="kb-brand-sub" style={{ padding: "8px 10px" }}>
            No {status === "active" ? "current" : "archived"} pages match this filter.
          </p>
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

      <div className="kb-dir-pager">
        <span>
          {rangeStart}–{rangeEnd} of {total}
        </span>
        <div style={{ display: "flex", gap: 4 }}>
          <button
            type="button"
            className="kb-btn kb-btn-sm"
            disabled={offset <= 0 || loadingList}
            onClick={() => onChangeOffset(Math.max(0, offset - PAGE_SIZE))}
          >
            Prev
          </button>
          <button
            type="button"
            className="kb-btn kb-btn-sm"
            disabled={offset + PAGE_SIZE >= total || loadingList}
            onClick={() => onChangeOffset(offset + PAGE_SIZE)}
          >
            Next
          </button>
        </div>
      </div>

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
