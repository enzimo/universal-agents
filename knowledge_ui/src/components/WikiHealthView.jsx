import React, { useEffect, useState } from "react";
import { formatLocalTime } from "../workspace/preferences.mjs";
import { formatFailureMessage } from "../api/session.mjs";

export function WikiHealthView({
  apiClient,
  initialSpace = "team",
  onOpenPage,
  onCreateMissingPage,
}) {
  const [scope, setScope] = useState(initialSpace);
  const [report, setReport] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [refreshTick, setRefreshTick] = useState(0);

  useEffect(() => {
    const ac = new AbortController();
    setLoading(true);
    setError("");
    apiClient
      .health({ space: scope, refresh: refreshTick > 0, signal: ac.signal })
      .then(data => {
        if (!ac.signal.aborted) setReport(data);
      })
      .catch(err => {
        if (!ac.signal.aborted) setError(formatFailureMessage(err, "Could not load Wiki Health."));
      })
      .finally(() => {
        if (!ac.signal.aborted) setLoading(false);
      });
    return () => ac.abort();
  }, [apiClient, scope, refreshTick]);

  const counts = report?.counts || {};
  const truncated = report?.findings_truncated || {};

  function renderTruncatedHint(key, shownCount) {
    if (!truncated[key]) return null;
    const totalCount = Number(counts[key] ?? shownCount);
    return (
      <p className="kb-brand-sub" style={{ margin: "8px 0 0" }} data-testid={`truncated-${key}`}>
        Showing the first {shownCount} of {totalCount}.
      </p>
    );
  }

  return (
    <section data-testid="wiki-health-view">
      <div className="kb-article-title-row" style={{ marginBottom: 14 }}>
        <div>
          <h1 className="kb-article-title" style={{ fontSize: "1.8rem" }}>
            Wiki Health
          </h1>
          <div className="kb-brand-sub">
            Broken links, orphan pages, stale guides, open notes, and frozen pages.
          </div>
        </div>
        <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
          <select
            className="kb-select"
            style={{ width: "auto" }}
            aria-label="Wiki Health scope"
            value={scope}
            onChange={e => setScope(e.target.value)}
          >
            <option value="team">Team pages</option>
            <option value="personal">Personal pages</option>
            <option value="all">All spaces</option>
          </select>
          <button
            type="button"
            className="kb-btn kb-btn-sm"
            disabled={loading}
            onClick={() => setRefreshTick(t => t + 1)}
          >
            {loading ? "Scanning…" : "Refresh"}
          </button>
        </div>
      </div>

      {error ? (
        <div className="kb-banner kb-banner-error" role="alert" data-testid="health-error">
          <span>{error}</span>
          <button
            type="button"
            className="kb-btn kb-btn-sm"
            disabled={loading}
            onClick={() => setRefreshTick(t => t + 1)}
            data-testid="health-retry-btn"
          >
            Retry
          </button>
        </div>
      ) : null}

      {loading && !report ? (
        <p className="kb-brand-sub" role="status">
          Scanning knowledge pages…
        </p>
      ) : report ? (
        <>
          {report.cached ? (
            <div className="kb-banner" role="status" data-testid="health-cached-notice">
              <span>
                Showing a cached snapshot from {formatLocalTime(report.generated_at_utc)}. Select Refresh to scan again.
              </span>
            </div>
          ) : null}

          {report.truncated || report.partial ? (
            <div className="kb-banner kb-banner-warn" role="status">
              <span>
                Scanned {report.scanned_pages} of {report.total_pages} pages
                {report.failed_reads > 0 ? ` (${report.failed_reads} could not be read)` : ""}.
              </span>
            </div>
          ) : null}

          <div className="kb-health-grid">
            <div className="kb-stat-card">
              <div className="kb-stat-value">{counts.broken_links ?? 0}</div>
              <div className="kb-stat-label">Broken links</div>
            </div>
            <div className="kb-stat-card">
              <div className="kb-stat-value">{counts.orphans ?? 0}</div>
              <div className="kb-stat-label">Orphan pages</div>
            </div>
            <div className="kb-stat-card">
              <div className="kb-stat-value">{counts.stale_pages ?? 0}</div>
              <div className="kb-stat-label">Stale ({report.stale_days || 180}+ days)</div>
            </div>
            <div className="kb-stat-card">
              <div className="kb-stat-value">{counts.open_notes ?? 0}</div>
              <div className="kb-stat-label">Pages with notes</div>
            </div>
            <div className="kb-stat-card">
              <div className="kb-stat-value">{counts.frozen_pages ?? 0}</div>
              <div className="kb-stat-label">Frozen pages</div>
            </div>
          </div>

          <div className="kb-card">
            <h2 style={{ fontSize: "1.02rem", margin: "0 0 10px" }}>Broken links</h2>
            {Array.isArray(report.broken_links) && report.broken_links.length > 0 ? (
              <>
                {report.broken_links.map((item, idx) => (
                  <div
                    key={`${item.source_space}/${item.source_page}->${item.target_space}/${item.target_page}-${idx}`}
                    style={{
                      display: "flex",
                      flexWrap: "wrap",
                      justifyContent: "space-between",
                      alignItems: "center",
                      gap: 8,
                      padding: "8px 0",
                      borderBottom: "1px solid var(--kb-border)",
                    }}
                  >
                    <div>
                      <span className="kb-wikilink-missing">[[{item.written || item.target_page}]]</span>{" "}
                      <span className="kb-brand-sub">
                        referenced in{" "}
                        <button
                          type="button"
                          className="kb-btn kb-btn-sm"
                          onClick={() => onOpenPage(item.source_space, item.source_page)}
                        >
                          {item.source_title || item.source_page}
                        </button>
                      </span>
                    </div>
                    <button
                      type="button"
                      className="kb-btn kb-btn-primary kb-btn-sm"
                      onClick={() => onCreateMissingPage(item.target_space, item.target_page)}
                    >
                      Create page
                    </button>
                  </div>
                ))}
                {renderTruncatedHint("broken_links", report.broken_links.length)}
              </>
            ) : (
              <p className="kb-brand-sub">No broken wikilinks found.</p>
            )}
          </div>

          <div className="kb-card">
            <h2 style={{ fontSize: "1.02rem", margin: "0 0 10px" }}>Orphan pages</h2>
            {Array.isArray(report.orphans) && report.orphans.length > 0 ? (
              <>
                <div style={{ display: "flex", flexWrap: "wrap", gap: 8 }}>
                  {report.orphans.map(item => (
                    <button
                      key={`${item.space}/${item.page}`}
                      type="button"
                      className="kb-btn kb-btn-sm"
                      onClick={() => onOpenPage(item.space, item.page)}
                    >
                      {item.title || item.page}
                    </button>
                  ))}
                </div>
                {renderTruncatedHint("orphans", report.orphans.length)}
              </>
            ) : (
              <p className="kb-brand-sub">Every active page has at least one incoming link.</p>
            )}
          </div>

          <div className="kb-card">
            <h2 style={{ fontSize: "1.02rem", margin: "0 0 10px" }}>Stale pages</h2>
            {Array.isArray(report.stale_pages) && report.stale_pages.length > 0 ? (
              <>
                {report.stale_pages.map(item => (
                  <div
                    key={`${item.space}/${item.page}`}
                    className="kb-health-row"
                  >
                    <button
                      type="button"
                      className="kb-btn kb-btn-sm"
                      onClick={() => onOpenPage(item.space, item.page)}
                    >
                      {item.title || item.page}
                    </button>
                    <span className="kb-brand-sub">
                      {item.age_days} days old · {formatLocalTime(item.updated_at_utc)}
                    </span>
                  </div>
                ))}
                {renderTruncatedHint("stale_pages", report.stale_pages.length)}
              </>
            ) : (
              <p className="kb-brand-sub">No stale pages found.</p>
            )}
          </div>

          <div className="kb-card">
            <h2 style={{ fontSize: "1.02rem", margin: "0 0 10px" }}>Open notes & Frozen pages</h2>
            {Array.isArray(report.open_notes) && report.open_notes.length > 0 ? (
              <>
                {report.open_notes.map(item => (
                  <div
                    key={`note-${item.space}/${item.page}`}
                    className="kb-health-row"
                  >
                    <button
                      type="button"
                      className="kb-btn kb-btn-sm"
                      onClick={() => onOpenPage(item.space, item.page)}
                    >
                      {item.title || item.page}
                    </button>
                    <span className="kb-brand-sub">{item.open_note_count} open note(s)</span>
                  </div>
                ))}
                {renderTruncatedHint("open_notes", report.open_notes.length)}
              </>
            ) : (
              <p className="kb-brand-sub">No open notes.</p>
            )}

            {Array.isArray(report.frozen_pages) && report.frozen_pages.length > 0 ? (
              <div style={{ marginTop: 12 }}>
                {report.frozen_pages.map(item => (
                  <div
                    key={`frozen-${item.space}/${item.page}`}
                    className="kb-health-row"
                  >
                    <button
                      type="button"
                      className="kb-btn kb-btn-sm"
                      onClick={() => onOpenPage(item.space, item.page)}
                    >
                      {item.title || item.page}
                    </button>
                    <span className="kb-brand-sub">
                      Frozen until {formatLocalTime(item.frozen_until_utc)}
                    </span>
                  </div>
                ))}
                {renderTruncatedHint("frozen_pages", report.frozen_pages.length)}
              </div>
            ) : null}
          </div>
        </>
      ) : null}
    </section>
  );
}
